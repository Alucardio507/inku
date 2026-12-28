//! GTK/GDK presentation resources for document tiles.
//!
//! This cache is intentionally disposable: it owns textures derived from read-only document
//! pixels, while the document engine knows only tile contents, identity and revisions.
//!
//! Zooming and panning must never wait for a filter. The rules that keep them smooth (the same
//! ones a GPU canvas such as Krita's follows) are:
//!
//! * A zoom level's Lanczos3 mips are built on a worker thread, in small batches, never on the
//!   GTK thread. The UI only picks up finished results.
//! * The next zoom level (in the direction the zoom is heading) and a ring of tiles around the
//!   window are built ahead of time, so crossing a level or panning a tile further finds
//!   everything ready: the picture is exactly the one that would have been built on demand.
//! * Textures of other levels and of tiles that scrolled away are kept (bounded, least recently
//!   used first). While a level is still being built, a tile is drawn from the closest level
//!   that holds the *same pixels* (same revision): never a stale picture, never a hole.
//! * Only what must follow the pen (a tile edited in view) or has nothing at all to show
//!   (a handful of cold tiles) is still built right away.
//! * GPU canvas: what is shown is the *projection*, the visible layers merged per tile position
//!   at full resolution and only then reduced (`projection`): zoomed out, translucent copies of
//!   reduced layers would stack where the merged canvas has one line. What the merge reads are
//!   the layers' *sources* (`sources`): their own tiles without a border, a one-colour tile as
//!   just its colour; only a live layer (under a floating transform, an effect's preview) has
//!   its own pictures and levels meanwhile. Every level of each layer is left to the GSK tile
//!   path.
//! * GPU canvas, full residency: when the whole document fits a share of video memory
//!   (`resident_budget`), every layer's sources are kept in the atlas (filled in idle passes),
//!   and every zoom level of every tile is merged and reduced GPU to GPU in the pass
//!   that wants it, smooth or hard: nothing waits for the CPU. Bigger documents keep the tiled
//!   residency above (`INKU_FULL_RESIDENCY=0` forces it).
//!
//! Files: the cache and its core here; `visible` (each frame's tiles, layer by layer),
//! `projection` (each frame's tiles, merged), `worker` (the mip thread), `mip` (CPU mip maths),
//! `gpu`, `sources` and `residency` (the GPU canvas path), `preview` (effect previews made on
//! the GPU), `verify` (GPU-vs-CPU checks), `scene`
//! (the document drawn from them, through a camera).

use inku_doc::{self as doc, LayerStack, TileRenderMetadata};
use inku_core::raster::IRect;
use gtk4::{cairo, gdk, glib};
use gtk4::glib::object::Cast;
// FxHash: the keys are the renderer's own integers (tile ids, revisions), so a DoS-resistant
// hasher buys nothing, and a big view looks up tens of thousands of them per frame.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use inku_core::compute::par_map;



mod mip;
mod worker;
mod residency;
mod gpu;
mod verify;
mod visible;
mod projection;
mod sources;
mod preview;
mod pressure;
pub mod scene;
#[cfg(test)]
mod tests;

pub use self::mip::*;
pub use self::projection::PROJECTION;
use self::{projection::*, residency::*, sources::*, visible::*, worker::*};

/// Keep the upload cache at its original budget (about 316 MiB for 1,024 288 × 288 RGBA8 tiles).
/// Wider source gutters reduce the full-resolution tile count slightly; zoomed-out mip textures
/// use substantially more visible tiles while staying inside the same memory budget.
const MAX_TILE_CACHE_BYTES: usize = 1024 * (doc::TILE as usize + 32) * (doc::TILE as usize + 32) * 4;
/// Bound GSK node count independently from texture memory. Mips make individual textures
/// smaller, but thousands of tiny texture nodes still overwhelm scene construction/compositing.
const MAX_VISIBLE_TILE_NODES: usize = 8192;
/// The GPU canvas keeps tile pictures in video memory: the visible set may use this much (a
/// fullscreen view of many layers at 1:1 needs ~1 GB; the GSK budget above would force the
/// slow fallback, and its churn showed as flickering layers).
const GPU_VISIBLE_BYTES: usize = 3 << 30;
/// And this much for pictures out of view (other levels, tiles panned away).
const GPU_RETAINED_BYTES: usize = 768 << 20;

/// Textures that are not part of the current view (other zoom levels kept as stand-ins, tiles
/// that scrolled away) are kept up to this many bytes, least recently used going first.
const RETAINED_TEXTURE_BYTES: usize = 192 << 20;
/// Same bound for finished-but-not-yet-uploaded mips (prefetched levels wait here as plain bytes).
const RETAINED_PREPARED_BYTES: usize = 96 << 20;
/// Tiles with nothing to show at all are built on the spot up to this many per pass (a pan
/// reveals a few); a bigger jump (loading, "fit") is built by the worker and fills in at once.
const SYNC_COLD_TILES: usize = 24;
/// Cached pictures added since the last trim that trigger another one even if the view holds still.
const TRIM_EVERY: usize = 512;
/// Edited tiles in view rebuilt on the spot per pass; more than this is a mass edit (see
/// `prepare_visible_tiles`).
const REFRESH_SYNC_TILES: usize = 64;
/// The same for the GPU canvas (about 50 MB of full-resolution uploads at most).
const GPU_SYNC_COLD_TILES: usize = 96;
/// Never queue more than this many jobs for the worker.
const MAX_QUEUED_JOBS: usize = 768;
/// Tiles per worker batch: small enough that urgent work never waits long behind prefetching.
const WORKER_BATCH: usize = 16;
/// The prefetch ring around the window covers about this many logical pixels.
const RING_LOGICAL_PX: f64 = 200.0;
/// All mip factors, as powers of two (index = log2).
const MAX_MIP_EXP: i32 = 4;

type TileId = (u64, usize);

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct TileKey {
    document_id: u64,
    layer_id: u64,
    tile_index: usize,
    mip_factor: u8,
    smooth: bool,
    gpu_mips: bool,
}

/// A tile picture ready to draw: a GDK texture (GSK tile path) or a slot in the GPU canvas
/// atlas (see gpu_canvas.rs). Cheap to clone.
#[derive(Clone)]
pub enum TileTex {
    Gdk(gdk::Texture),
    Gpu(std::rc::Rc<inku_compositor::GpuSlot>),
}

struct CachedTexture {
    revision: u64,
    /// The tile's take serial when this texture was built (see `TileTextureCache::take_serial`).
    serial: u64,
    /// Last tick this texture was drawn or built; the eviction order.
    used: u64,
    texture: TileTex,
}

struct PreparedTile {
    revision: u64,
    serial: u64,
    damage: IRect,
    used: u64,
    bytes: glib::Bytes,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewSignature {
    document_id: u64,
    structure_stamp: u64,
    tx0: i32,
    ty0: i32,
    tx1: i32,
    ty1: i32,
    mip_factor: u8,
    smooth: bool,
    gpu_mips: bool,
    projection: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VisibleSignature {
    document_id: u64,
    composite_stamp: u64,
    tx0: i32,
    ty0: i32,
    tx1: i32,
    ty1: i32,
    ring: i32,
    prefetch: u8,
    mip_factor: u8,
    smooth: bool,
    gpu_mips: bool,
    projection: bool,
}

// ---- the cache ------------------------------------------------------------------------------

#[derive(Default)]
pub struct TileTextureCache {
    // Revision is stored in each value instead of the hash key. A tile edit therefore replaces
    // one slot in O(1), rather than scanning every cached texture to find its old revision.
    textures: HashMap<TileKey, CachedTexture>,
    prepared: HashMap<TileKey, PreparedTile>,
    /// A frame with the same document content and visible tile bounds needs no cache walk.
    /// A separate view signature avoids pruning cache maps on every content edit.
    signature: Option<VisibleSignature>,
    view_signature: Option<ViewSignature>,
    tile_mode: bool,
    mip_factor: u8,
    smooth: bool,
    gpu_mips: bool,
    /// Whether the GPU Lanczos3 path is usable (asked once per pass, not per tile).
    gpu_ok: bool,
    /// Counts passes; stamps textures for the least-recently-used order.
    tick: u64,
    /// Bumped by `clear`: results of work started before it are thrown away.
    epoch: u64,
    worker: MipWorker,
    /// Jobs handed to the worker whose results have not come back: key -> revision.
    inflight: HashMap<TileKey, u64>,
    /// Tiles in view that are shown from another level (or not at all) until their own level
    /// arrives: while any is outstanding the canvas keeps drawing so the swap happens at once.
    required_keys: HashSet<TileKey>,
    /// The content stamp of the previous pass: prefetching waits until the content holds still
    /// (while a stroke is running it would only compete with the brush for the GPU).
    last_stamp: Option<u64>,
    /// How many times the document's damage for a tile has been consumed. A texture may be
    /// patched with the consumed damage only if nobody else consumed any since it was built.
    take_serial: HashMap<TileId, u64>,
    /// Keys of the permanent coarsest-level stand-in textures (see `STANDIN_FACTOR`).
    standins: HashSet<TileKey>,
    /// Content/structure stamp (and filter) for which every stand-in was found complete: no
    /// rescan until the document changes.
    standin_scan: Option<(u64, u64, bool)>,
    /// Stand-ins are still being built: the canvas keeps drawing so the scan carries on.
    standin_busy: bool,
    /// The GPU compositor, once the device is ready (None: GSK tile path).
    gpu: Option<inku_compositor::GpuCanvas>,
    /// The compositor was tried (once per run; a failure at draw time also ends it).
    gpu_tried: bool,
    /// Counts pictures put into `prepared` (they become textures when next drawn).
    prepared_inserts: u64,
    /// A GPU stroke's direct path into the resident tiles (see `gpu_apply_brush`).
    ahead: GpuAhead,
    /// The layers' sources on the GPU canvas, by (layer id, tile index) (see `sources`).
    sources: HashMap<(u64, usize), Source>,
    /// By layer id, the whole-layer maps its sources have followed (see `map_sources`).
    mapped: HashMap<u64, u64>,
    /// Effect previews made on the GPU, by layer id, and the newest's number (see `preview`).
    previews: HashMap<u64, preview::GpuPreview>,
    hidden_previews: HashMap<u64, preview::GpuPreview>,
    preview_epoch: u64,
    /// The live layers (see `set_live_layers`), whether the projection is shown (the GPU canvas
    /// is on), in these segments.
    live_layers: Vec<usize>,
    projection_on: bool,
    segments: Vec<Segment>,
    /// The segments drawn: the last ones until every picture in view of `segments` is built
    /// (from the tick `switch_from`), so a change of live layers never shows holes.
    shown: Vec<Segment>,
    switch_from: u64,
    /// Full residency of the document on the GPU (see `RESIDENT_SHARE`).
    residency: Residency,
    /// Whether memory is short, on the card or in the machine (see `pressure`).
    short: pressure::Short,
    /// Residency is still being filled, or resident pictures wait for a pass: draw again.
    residency_busy: bool,
    /// Edited tiles whose rebuild was deferred (a mass edit): until their picture arrives they
    /// show the previous one, rather than nothing.
    stale_ok: HashSet<TileKey>,
    /// How many textures were cached right after the last trim (see `TRIM_EVERY`).
    trimmed_len: usize,
    /// The pass of the last frame that was drawn tile by tile (`tile_texture`), and of the one
    /// before it. A picture whose `used` is at least the last one was on screen a moment ago
    /// (frames redrawn from the finished image in between change nothing).
    walk_tick: u64,
    prev_walk_tick: u64,
    /// Frame verification only: the CPU's pictures by (layer, tx, ty, exp) -> (revision, pixels).
    verify_cache: HashMap<(usize, i32, i32, u8), (u64, Vec<u32>)>,
    /// The filter `verify_cache`'s pictures were made with (smooth or hard).
    verify_cache_smooth: Option<bool>,
    verify_bad: u64,
    verify_stale: HashMap<TileKey, u64>,
    pub verify_frame_stale: usize,
    verify_last_rev: HashMap<(usize, i32, i32), u64>,
    pub verify_ancient: u64,
    pub verify_stale_max: u64,
    pub(crate) verify_stale_shown: u64,
}

/// Resident full-resolution tiles that a GPU stroke paints into directly (stage 2 of the GPU
/// document): their atlas copy is *ahead* of the document until the stroke's readbacks land.
///
/// The rule that keeps this consistent: while a tile is ahead, nothing overwrites its resident
/// copy from the document's pixels (they are older); only the bookkeeping (revision, damage
/// serial) follows the document. When the stroke ends every readback has landed, the document
/// and the GPU agree again, and the set is cleared.
#[derive(Default)]
struct GpuAhead {
    /// (layer id, tile index) of the sources a running stroke paints on the GPU.
    sources: HashSet<(u64, usize)>,
    /// (layer id, tile index) of the positions whose pictures show what it paints (its sources'
    /// and their neighbours', by the gutter).
    tiles: HashSet<(u64, usize)>,
    /// Live layers' full-resolution pictures merged again from the painted sources (they are
    /// shown on their own, see `projection`): ahead of the document too.
    live: HashSet<(u64, usize)>,
    /// Ahead tiles painted since the last pass: their zoomed-out pictures need reducing again.
    painted: HashSet<(u64, usize)>,
    /// Ahead tiles whose zoomed-out picture at this mip factor was reduced from the resident
    /// copy after its last paint (`reduce_painted`). It already shows what the readback brings,
    /// so when the readback lands only its bookkeeping follows the document: reducing it again
    /// cost a large brush up to a millisecond of the UI thread per frame.
    /// (The mip factor and filter, smooth or hard, it was reduced with.)
    reduced: HashMap<(u64, usize), (u8, bool)>,
    /// Groups (their layer id) and tile positions with an ahead tile in them: merged from the
    /// resident copies after each paint (`merge_painted`), so ahead of the document too.
    positions: HashSet<(u64, usize)>,
    /// Ahead group pictures reduced at this level and filter after their last paint (as
    /// `reduced`).
    projection_reduced: HashMap<(u64, usize), (u8, bool)>,
    /// What the stroke painted at each position since the last pass (picture coordinates): only
    /// that is merged again, where the projection was current before (`projection_merged`).
    painted_region: HashMap<usize, IRect>,
    /// Ahead group pictures merged during the stroke.
    projection_merged: HashSet<(u64, usize)>,
    /// A tile the stroke painted could not be painted here (no atlas room): it shows only once
    /// the document has the stroke's pixels (`gpu_stroke_missed`).
    missed: bool,
    /// The layer the stroke paints (index, id): the groups that merge it show its paint where
    /// it painted, ahead of the document (`group_painted`).
    layer: Option<(usize, u64)>,
}

/// Revision recorded for a resident copy of a tile the document does not have yet (a GPU stroke
/// painted where the layer was empty; the document's tile appears when the readback lands).
const NO_REVISION: u64 = u64::MAX;

impl TileTextureCache {
    /// Cached GPU textures and prepared (mip / upload) tiles, for the diagnostic log.
    pub fn memory_split(&self) -> String {
        let textures: usize = self.textures.keys().map(key_bytes).sum();
        let prepared: usize = self.prepared.keys().map(key_bytes).sum();
        let gpu = self
            .gpu
            .as_ref()
            .map_or(String::new(), |g| format!(", GPU canvas {}", inku_diag::perf::format_bytes(g.memory_bytes())));
        let residency = if self.gpu.is_none() {
            String::new()
        } else {
            format!(
                ", full residency {} ({} tiles = {} of a {} budget)",
                if self.residency.on { "on" } else { "off" },
                self.residency.tiles,
                inku_diag::perf::format_bytes(self.residency.tiles as u64 * self.residency.tile_bytes),
                inku_diag::perf::format_bytes(self.residency.budget),
            )
        };
        format!(
            "texture cache {} tiles ({}), prepared {} tiles ({}){gpu}{residency}",
            self.textures.len(),
            inku_diag::perf::format_bytes(textures as u64),
            self.prepared.len(),
            inku_diag::perf::format_bytes(prepared as u64),
        )
    }

    /// Changes whenever what `tile_texture` would hand out may have changed: a picture was
    /// prepared, uploaded, allocated or evicted. With an unchanged document and view, an equal
    /// stamp means the last frame's picture is still exact.
    pub fn content_stamp(&self) -> (u64, u64, usize) {
        (self.prepared_inserts, self.gpu.as_ref().map_or(0, |g| g.generation()), self.textures.len())
    }

    pub fn clear(&mut self) {
        self.ahead = GpuAhead::default();
        self.sources.clear();
        self.previews.clear();
        self.hidden_previews.clear();
        self.stale_ok.clear();
        self.trimmed_len = 0;
        self.textures.clear();
        self.prepared.clear();
        self.reset_async();
        self.take_serial.clear();
        self.standins.clear();
        self.standin_scan = None;
        self.standin_busy = false;
        self.last_stamp = None;
        self.signature = None;
        self.view_signature = None;
        self.tile_mode = false;
        self.mip_factor = 1;
        // (`smooth` is kept: it is the canvas's filter, not per document. The resident tiles a
        // GPU stroke paints are keyed with it; a stroke begun before the next pass set it back
        // stored them under the other value, the frame after could not find them, and their
        // dabs never reached the resident copies: tiles left wrong until the stroke ended.)
        self.gpu_mips = false;
        // (Counted again, and filled again, for the next document.)
        self.residency = Residency { device_local_override: self.residency.device_local_override, ..Residency::default() };
        self.residency_busy = false;
    }

    /// Forget all queued and running work (its results will be ignored).
    fn reset_async(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.inflight.clear();
        self.required_keys.clear();
        if let Some(shared) = &self.worker.shared {
            shared.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// True while a tile in view waits for its own mip level: the canvas should draw again soon.
    pub fn pending_required(&self) -> bool {
        !self.required_keys.is_empty() || self.standin_busy || self.residency_busy
    }
}
