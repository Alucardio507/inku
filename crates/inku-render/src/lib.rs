//! From a document to the screen: the tile pictures the GPU canvas shows, and the `scene` drawn from them.
//!
//! This cache is intentionally disposable: it owns pictures derived from read-only document
//! pixels, while the document engine knows only tile contents, identity and revisions.
//!
//! There is one way a picture is made (`build`), all of it on the GPU: the layers' own tiles
//! (`sources`) are merged at full resolution, and that is reduced to the zoom level shown. One
//! picture per tile position instead of one per layer, so a frame costs the same whatever the
//! layer count. (Merged first, reduced second: zoomed out, translucent copies of reduced layers
//! would stack where the merged canvas has one line.)
//!
//! Zooming and panning never wait for it. The rules that keep them smooth:
//!
//! * A pass (`visible`) builds what fits its budgets, what follows the pen first; the rest waits
//!   for the next one. Meanwhile a tile is drawn from the closest level that holds the *same
//!   pixels* (same revision): never a stale picture, never a hole.
//! * The next zoom level (in the direction the zoom is heading), a ring of tiles around the window
//!   and the whole drawing at its coarsest level are built ahead, once the content holds still.
//! * Pictures of other levels and of tiles that scrolled away are kept (bounded, least recently
//!   used first).
//! * Full residency (`residency`): when the whole document fits a share of video memory, every
//!   layer's sources are kept there (filled in idle passes), and nothing waits for an upload.
//!
//! Without the GPU canvas (no dmabufs, a lost device) `scene` samples the document itself.
//!
//! Files: the cache and its core here; `visible` (each frame's tiles), `segments` (what is merged
//! with what), `build`, `sources`, `stroke` (a brush painting on the GPU, ahead of the document),
//! `residency`, `preview` (effect previews), `pressure` (short memory), `levels` (which zoom level
//! a view wants), `verify` (checks against the CPU), `scene` (the document through a camera).

use inku_doc::{self as doc, LayerStack, TileRenderMetadata};
use inku_core::raster::IRect;
use gtk4::gdk;
use inku_compositor::{GpuCanvas, GpuSlot};
// FxHash: the keys are the renderer's own integers (tile ids, revisions), so a DoS-resistant
// hasher buys nothing, and a big view looks up tens of thousands of them per frame.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::rc::Rc;
use inku_core::compute::par_map;

mod levels;
mod residency;
mod build;
mod stroke;
mod verify;
mod visible;
mod segments;
mod sources;
mod preview;
mod pressure;
pub mod scene;
#[cfg(test)]
mod tests;

pub use self::levels::*;
use self::{build::*, pressure::vram_low, residency::*, segments::*, sources::*, stroke::*, visible::*};

/// The visible pictures may use this much video memory (a coarser level is shown beyond it).
const GPU_VISIBLE_BYTES: usize = 3 << 30;
/// And this much those out of view (other levels, tiles panned away), least recently used going first.
const GPU_RETAINED_BYTES: usize = 768 << 20;
/// Cached pictures added since the last trim that trigger another one even if the view holds still.
const TRIM_EVERY: usize = 512;
/// More edited tiles in view than this is a mass edit: tiles with nothing to show go first.
const REFRESH_SYNC_TILES: usize = 64;
/// The prefetch ring around the window covers about this many logical pixels.
const RING_LOGICAL_PX: f64 = 200.0;
/// All mip factors, as powers of two (index = log2).
const MAX_MIP_EXP: i32 = 4;

/// Tiles of the grid: x0, y0, x1, y1, inclusive.
pub type TileRect = (i32, i32, i32, i32);

/// A picture: a tile position of a layer (or of a merged group, see `segments`) at a zoom level.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct TileKey {
    document_id: u64,
    layer_id: u64,
    tile_index: usize,
    mip_factor: u8,
    smooth: bool,
}

impl TileKey {
    /// The same tile at another zoom level.
    fn at(self, mip_factor: u8) -> TileKey {
        TileKey { mip_factor, ..self }
    }
}

struct CachedTexture {
    revision: u64,
    /// Last tick this picture was drawn or built; the eviction order.
    used: u64,
    slot: Rc<GpuSlot>,
}

/// What decides which pictures are kept.
#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewSignature {
    document_id: u64,
    structure_stamp: u64,
    view: TileRect,
    mip_factor: u8,
    smooth: bool,
}

/// What decides which pictures a pass wants.
#[derive(Clone, Copy, PartialEq, Eq)]
struct VisibleSignature {
    view: ViewSignature,
    composite_stamp: u64,
    ring: i32,
    prefetch: u8,
}

// ---- the cache ------------------------------------------------------------------------------

#[derive(Default)]
pub struct TileTextureCache {
    // The revision is in each value, not the key: an edit replaces one entry in O(1).
    textures: HashMap<TileKey, CachedTexture>,
    /// The last pass, if it left nothing to do: an equal one needs no walk.
    signature: Option<VisibleSignature>,
    view_signature: Option<ViewSignature>,
    mip_factor: u8,
    smooth: bool,
    /// Counts passes; stamps pictures for the least-recently-used order.
    tick: u64,
    /// Tiles in view are shown from another level (or not at all) until their own is built.
    waiting: bool,
    /// Other work is left for the next pass (stand-ins, residency, what is built ahead).
    busy: bool,
    /// The content stamp of the previous pass: building ahead waits until the content holds still
    /// (while a stroke is running it would only compete with the brush for the GPU).
    last_stamp: Option<u64>,
    /// The content for which every stand-in was found complete (see `STANDIN_FACTOR`).
    standin_scan: Option<ContentStamp>,
    /// The GPU compositor, once the device is ready.
    gpu: Option<GpuCanvas>,
    /// The compositor was tried (once per run; a failure at draw time also ends it).
    gpu_tried: bool,
    /// What a GPU stroke painted that the document does not have yet.
    ahead: GpuAhead,
    /// The layers' sources, by (tile index, source revision).
    sources: HashMap<(usize, u64), Source>,
    /// By layer id, the whole-layer maps its sources have followed (see `map_sources`).
    mapped: HashMap<u64, u64>,
    /// Effect previews, by layer id, and the newest's number (see `preview`).
    previews: HashMap<u64, preview::GpuPreview>,
    preview_epoch: u64,
    /// The live layers (see `set_live_layers`) and the segments they split the stack into.
    live_layers: Vec<usize>,
    segments: Vec<Segment>,
    /// The segments drawn: the last ones until every picture in view of `segments` is built
    /// (from the tick `switch_from`), so a change of live layers never shows holes.
    shown: Vec<Segment>,
    switch_from: u64,
    residency: Residency,
    /// Whether memory is short, on the card or in the machine (see `pressure`).
    short: pressure::Short,
    /// How many pictures were cached right after the last trim (see `TRIM_EVERY`).
    trimmed_len: usize,
    /// And sources.
    trimmed_sources: usize,
    /// The pass of the last frame that was drawn tile by tile (`tile_texture`), and of the one
    /// before it. A picture whose `used` is at least the last one was on screen a moment ago
    /// (frames redrawn from the finished image in between change nothing).
    walk_tick: u64,
    prev_walk_tick: u64,
    pub verify: verify::Findings,
}

/// The document, its content, its structure, and the filter: what a scan of all of it was done for.
type ContentStamp = (u64, u64, u64, bool);

fn content_stamp_of(stack: &LayerStack, smooth: bool) -> ContentStamp {
    (stack.document_id(), stack.composite_stamp(), stack.render_structure_stamp(), smooth)
}

/// Revision of a picture of a tile the document does not have yet (a GPU stroke painted where the
/// layer was empty; the document's tile appears when the readback lands).
const NO_REVISION: u64 = u64::MAX;

impl TileTextureCache {
    /// Whether the GPU canvas draws (else the document is sampled, see `scene::sampled`).
    pub fn gpu_active(&self) -> bool {
        self.gpu.is_some() && !inku_gpu::device_lost()
    }

    /// The level the visible tiles were last prepared at (see `prepare_visible_tiles`).
    pub fn mip_factor(&self) -> u8 {
        self.mip_factor.max(1)
    }

    /// Start the GPU compositor once the device is ready; let it go when the device is lost.
    fn try_start_gpu(&mut self) {
        if self.gpu.is_some() && inku_gpu::device_lost() {
            self.drop_gpu("the GPU device was lost");
        }
        if self.gpu_tried || !inku_gpu::initialization_finished() {
            return;
        }
        self.gpu_tried = true;
        // (It shows the layers merged: no merge, no GPU canvas.)
        self.gpu = GpuCanvas::new().and_then(|mut gpu| gpu.can_merge().then_some(gpu));
        let renderer = if self.gpu.is_some() { "GPU compositor (wgpu, one dmabuf texture per frame)" } else { "sampled on the CPU" };
        inku_diag::log::fact("canvas_renderer", renderer.into());
    }

    fn drop_gpu(&mut self, why: &str) {
        self.clear();
        self.gpu = None;
        (self.segments, self.shown) = Default::default();
        inku_diag::log::fact("canvas_renderer", format!("sampled on the CPU ({why})"));
    }

    /// Composite a frame. On failure the compositor is switched off for good.
    pub fn gpu_render(&mut self, view: inku_compositor::FrameView, frame: &inku_compositor::Frame) -> Option<gdk::Texture> {
        let result = self.gpu.as_mut()?.render(view, frame);
        if result.is_none() {
            self.drop_gpu("the GPU compositor failed and switched itself off");
        }
        result
    }

    /// The floating transform picture for the GPU canvas (uploaded once per `id`).
    pub fn gpu_set_float(&mut self, id: u64, texture: &gdk::Texture) -> bool {
        self.gpu.as_mut().is_some_and(|g| g.set_float(id, texture))
    }

    /// No transform floats any more: let its picture go.
    pub fn gpu_clear_float(&mut self) {
        if let Some(g) = self.gpu.as_mut() {
            g.clear_float();
        }
    }

    /// The GPU selection overlay, while the GPU canvas is on and the overlay works.
    pub fn gpu_selection_overlay(&mut self) -> Option<&mut inku_compositor::SelectionOverlay> {
        self.gpu.as_mut()?.selection_overlay()
    }

    pub fn gpu_drop_selection_overlay(&mut self) {
        if let Some(g) = self.gpu.as_mut() {
            g.drop_selection_overlay();
        }
    }

    /// What the cache holds, for the diagnostic log.
    pub fn memory_split(&self) -> String {
        let bytes = |n: u64| inku_diag::perf::format_bytes(n);
        let pictures: usize = self.textures.keys().map(key_bytes).sum();
        let mut out = format!("tile pictures {} ({})", self.textures.len(), bytes(pictures as u64));
        if let Some(gpu) = &self.gpu {
            let r = &self.residency;
            out += &format!(
                ", GPU canvas {}, full residency {} ({} tiles = {} of a {} budget)",
                bytes(gpu.memory_bytes()),
                if r.on { "on" } else { "off" },
                r.tiles,
                bytes(r.tiles as u64 * r.tile_bytes),
                bytes(r.budget),
            );
        }
        out
    }

    /// Changes whenever what `tile_texture` would hand out may have changed. With an unchanged
    /// document and view, an equal stamp means the last frame's picture is still exact.
    pub fn content_stamp(&self) -> [u64; 2] {
        [self.gpu.as_ref().map_or(0, |g| g.generation()), self.textures.len() as u64]
    }

    /// Another document: every picture and source goes. (`smooth` is kept: it is the canvas's
    /// filter, not per document, and a stroke may begin before the next pass.)
    pub fn clear(&mut self) {
        self.ahead = GpuAhead::default();
        self.textures.clear();
        self.sources.clear();
        self.previews.clear();
        (self.trimmed_len, self.trimmed_sources) = (0, 0);
        (self.waiting, self.busy) = (false, false);
        self.standin_scan = None;
        self.last_stamp = None;
        self.signature = None;
        self.view_signature = None;
        self.mip_factor = 1;
        self.residency = Residency { device_local_override: self.residency.device_local_override, ..Residency::default() };
    }

    /// True while a tile in view waits for its own level, or other work is left: draw again soon.
    pub fn pending_required(&self) -> bool {
        self.waiting || self.busy
    }
}
