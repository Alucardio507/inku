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
//! * GPU canvas, full residency: when the whole document fits a share of video memory
//!   (`resident_budget`), every tile's full-resolution picture is kept in the atlas (filled in
//!   idle passes), and every zoom level of every tile is reduced from it GPU to GPU in the pass
//!   that wants it, smooth or hard: nothing waits for the CPU. Bigger documents keep the tiled
//!   residency above (`INKU_FULL_RESIDENCY=0` forces it).

use crate::doc::{self, LayerStack, TileRenderMetadata};
use crate::raster::IRect;
use gtk4::{cairo, gdk, glib};
use gtk4::glib::object::Cast;
// FxHash: the keys are the renderer's own integers (tile ids, revisions), so a DoS-resistant
// hasher buys nothing, and a big view looks up tens of thousands of them per frame.
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::rc::Rc;
use std::sync::{Arc, Condvar, Mutex, mpsc};

use crate::compute::par_map;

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

/// The mip factor the GPU canvas draws `tiles` visible tiles at: `wanted`, or coarser if their
/// pictures would not fit `GPU_VISIBLE_BYTES` (a softer picture instead of a missing one).
pub(crate) fn gpu_fit_mip(wanted: u8, tiles: usize) -> u8 {
    let mut factor = wanted.clamp(1, 16);
    while factor < 16 {
        let side = doc::BUF as usize / factor as usize;
        if tiles.saturating_mul(side * side * 4) <= GPU_VISIBLE_BYTES {
            break;
        }
        factor *= 2;
    }
    factor
}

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
/// Every tile of the document also keeps a permanent coarsest-level (1/16) texture: a 24 x 24
/// picture of 2.3 KB. It is the stand-in that guarantees a tile is never a hole, however fast the
/// zoom outruns the level being built (tiles that were off screen a moment ago have no other
/// texture at all). Built by the worker once the content holds still, exempt from eviction.
const STANDIN_FACTOR: u8 = 16;
/// Most stand-ins queued per pass (the scan continues on the next pass as results land).
const STANDIN_BATCH: usize = 256;
/// Upper bound on kept stand-ins (about 28 MB): bigger documents simply keep the nearest ones.
const MAX_STANDINS: usize = 12_000;

/// Full residency (GPU canvas): the whole document's full-resolution tiles are kept in the atlas,
/// so every zoom level of every tile is reduced GPU to GPU, never built on the CPU. It takes this
/// share of the device's video memory at most...
const RESIDENT_SHARE: f64 = 0.5;
/// ...less this, always left for the rest: the brush engine's resident tiles, effect previews,
/// the visible zoomed-out pictures and the compositor's images. (The other half of video memory
/// is the desktop's and other programs'.)
const RESIDENT_HEADROOM: u64 = 1536 << 20;
/// Once on, full residency is left only when the document outgrows the budget by this factor,
/// so a drawing right at the limit does not flip between the two modes stroke by stroke.
const RESIDENT_LEAVE: f64 = 1.05;
/// The uploads that make tiles resident take at most this much of the UI thread per pass.
/// (Measured at 240 Hz on zoom sweeps right after opening 16384 px drawings: 250 and 500 us left
/// tiles on the slower path for longer and showed more holes; 2000 us cost frames.)
const RESIDENT_FILL_US: u128 = 1000;
/// The fill waits until the content has held still for this many passes: a whole-layer edit or
/// an effect preview makes every resident copy stale, and the next preview often replaces it
/// before a refill would be worth its uploads.
const RESIDENT_SETTLE_PASSES: u32 = 8;
/// At most this many tile positions are looked at per pass while filling (bounds the scan).
const RESIDENT_SCAN: usize = 8192;
/// Zoomed-out pictures reduced from resident tiles per pass: in view, and ahead (ring,
/// neighbouring level, stand-ins). More waits a pass, shown meanwhile from another level.
/// The work lands on the GPU before the frame's composite, so it is sized in GPU time: about a
/// millisecond on an RX 9070 XT (smooth: 64 tiles ~0.6-1 ms, 256 tiles 2-8 ms, which missed
/// frames; hard mips are copies, 512 well under a millisecond).
const RESIDENT_REDUCE_SMOOTH: (usize, usize) = (64, 16);
const RESIDENT_REDUCE_HARD: (usize, usize) = (512, 128);

/// The video memory full residency may use on a device with `device_local` bytes of it.
pub(crate) fn resident_budget(device_local: u64) -> u64 {
    ((device_local as f64 * RESIDENT_SHARE) as u64).saturating_sub(RESIDENT_HEADROOM)
}

/// Whether a document of `tiles` tiles (`tile_bytes` each at full resolution) is kept fully
/// resident with `budget` bytes; `on`: it is now (it then stays so up to `RESIDENT_LEAVE`).
pub(crate) fn resident_fits(tiles: usize, tile_bytes: u64, budget: u64, on: bool) -> bool {
    let need = tiles as u64 * tile_bytes;
    if on { need as f64 <= budget as f64 * RESIDENT_LEAVE } else { need <= budget }
}

/// The state of full residency (see `RESIDENT_SHARE`).
#[derive(Default)]
struct Residency {
    on: bool,
    budget: u64,
    /// What one resident tile takes in video memory (see `GpuCanvas::level0_tile_bytes`).
    tile_bytes: u64,
    /// The document's tile count, and for which (document, content, structure) it was counted.
    tiles: usize,
    counted: Option<(u64, u64, u64)>,
    /// Video memory to assume instead of the device's (tests).
    device_local_override: Option<u64>,
    /// The fill's scan: next position in (layer, tile) order, positions found current in a row,
    /// the stamp they were found for, and the stamp for which every tile was found resident.
    cursor: usize,
    clean_run: usize,
    /// Passes in a row the content held still (see `RESIDENT_SETTLE_PASSES`).
    still: u32,
    scan_stamp: Option<(u64, u64, u64, bool)>,
    complete: Option<(u64, u64, u64, bool)>,
}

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
pub(crate) enum TileTex {
    Gdk(gdk::Texture),
    Gpu(std::rc::Rc<crate::gpu_canvas::GpuSlot>),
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
}

/// Pick a power-of-two source reduction that leaves roughly one texture pixel per device pixel.
/// The factor is capped at 16; the 64-pixel gutters provide one output-texel safety margin plus
/// the full Lanczos3 support radius at that smallest mip level, aligned at every reduction.
pub(crate) fn texture_mip_factor(zoom: f64, dpi: f64) -> u8 {
    let device_scale = zoom * dpi;
    if !device_scale.is_finite() || device_scale >= 1.0 {
        return 1;
    }
    if device_scale <= 0.0 {
        return 16;
    }
    let exponent = (-device_scale.log2()).floor().clamp(0.0, MAX_MIP_EXP as f64) as u32;
    1u8 << exponent
}

/// The mip level the zoom is about to need, if it is close to a level boundary: the next coarser
/// level once the zoom is in the last part of its octave going out, the next finer one in the
/// first part going in. Building it ahead of time is what makes crossing the boundary free.
/// Never changes which level is *shown*: that stays `texture_mip_factor`.
pub(crate) fn prefetch_mip_factor(zoom: f64, dpi: f64) -> Option<u8> {
    let device_scale = zoom * dpi;
    if !device_scale.is_finite() || device_scale <= 0.0 || device_scale >= 1.0 {
        return None;
    }
    let octave = -device_scale.log2();
    // Beyond the coarsest level (plus the lead) there is nothing left to cross.
    if octave > MAX_MIP_EXP as f64 + 0.4 {
        return None;
    }
    let current = texture_mip_factor(zoom, dpi);
    let phase = octave - octave.floor();
    if phase >= 0.6 && current < 16 {
        Some(current << 1)
    } else if phase <= 0.4 && current > 1 {
        Some(current >> 1)
    } else {
        None
    }
}

/// How many tiles around the window are built ahead for panning: about `RING_LOGICAL_PX` of
/// picture, whatever the zoom (more tiles when they are small on screen), between 1 and 4.
pub(crate) fn prefetch_ring(zoom: f64, _dpi: f64) -> i32 {
    let tile_px = (doc::TILE as f64 * zoom).max(1e-6);
    ((RING_LOGICAL_PX / tile_px).ceil() as i32).clamp(1, 4)
}

/// Renderer-owned upload storage. Do not retain the document's Arc in a GBytes texture: doing so
/// makes every visible tile permanently shared and forces copy-on-write to clone the full tile
/// on the next brush edit. Upload bytes are prepared off the GTK thread and are disposable.
struct OwnedTilePixels(Vec<u32>);

impl AsRef<[u8]> for OwnedTilePixels {
    fn as_ref(&self) -> &[u8] {
        doc::as_bytes(self.0.as_slice())
    }
}

// ---- the mip worker -------------------------------------------------------------------------

/// One tile to turn into upload pixels. Holds the document's pixel Arcs (the tile and its
/// neighbours, whose pixels make the picture's border) only until it is built.
struct Job {
    epoch: u64,
    key: TileKey,
    revision: u64,
    serial: u64,
    damage: IRect,
    /// The document's damage was consumed for this job: the tile was edited (see `make_job`).
    edited: bool,
    pixels: doc::TileWindow,
    tx: i32,
    ty: i32,
    tw: i32,
    th: i32,
    cw: i32,
    ch: i32,
}

impl Job {
    fn on_border(&self) -> bool {
        self.tx == 0 || self.ty == 0 || self.tx == self.tw - 1 || self.ty == self.th - 1
    }

    /// The tile's full-resolution picture (BUF x BUF): the tile, the border its neighbours
    /// show, and on the canvas edge the edge pixels repeated outward.
    fn picture(&self) -> Vec<u32> {
        let mut pixels = self.pixels.to_vec();
        if self.on_border() {
            clamp_outside(&mut pixels, self.tx, self.ty, self.tw, self.th, self.cw, self.ch);
        }
        pixels
    }
}

struct Finished {
    epoch: u64,
    key: TileKey,
    revision: u64,
    serial: u64,
    damage: IRect,
    pixels: Vec<u32>,
}

struct WorkerShared {
    queue: Mutex<VecDeque<Job>>,
    wake: Condvar,
    closed: AtomicBool,
}

#[derive(Default)]
struct MipWorker {
    shared: Option<Arc<WorkerShared>>,
    results: Option<mpsc::Receiver<Finished>>,
    /// The thread could not be started or died: everything is then built on the spot, as before.
    failed: bool,
}

impl MipWorker {
    /// The worker's queue, starting the thread on first use. None if there is no worker.
    fn shared(&mut self) -> Option<Arc<WorkerShared>> {
        if self.shared.is_none() && !self.failed {
            let shared = Arc::new(WorkerShared {
                queue: Mutex::new(VecDeque::new()),
                wake: Condvar::new(),
                closed: AtomicBool::new(false),
            });
            let (sender, receiver) = mpsc::channel();
            let for_thread = shared.clone();
            match std::thread::Builder::new()
                .name("inku-mip".into())
                .spawn(move || worker_loop(for_thread, sender))
            {
                Ok(_) => {
                    self.shared = Some(shared);
                    self.results = Some(receiver);
                }
                Err(_) => self.failed = true,
            }
        }
        self.shared.clone()
    }
}

impl Drop for MipWorker {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            shared.closed.store(true, Ordering::Release);
            shared.wake.notify_all();
        }
    }
}

fn worker_loop(shared: Arc<WorkerShared>, results: mpsc::Sender<Finished>) {
    loop {
        let batch: Vec<Job> = {
            let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if shared.closed.load(Ordering::Acquire) {
                    return;
                }
                if !queue.is_empty() {
                    break;
                }
                queue = shared.wake.wait(queue).unwrap_or_else(|e| e.into_inner());
            }
            let Some(first) = queue.pop_front() else { continue };
            let (factor, smooth, gpu) = (first.key.mip_factor, first.key.smooth, first.key.gpu_mips);
            let mut batch = vec![first];
            while batch.len() < WORKER_BATCH {
                let same = queue.front().is_some_and(|job| {
                    job.key.mip_factor == factor && job.key.smooth == smooth && job.key.gpu_mips == gpu
                });
                if !same {
                    break;
                }
                if let Some(job) = queue.pop_front() {
                    batch.push(job);
                }
            }
            batch
        };
        let outputs = build_tiles(&batch);
        for (job, pixels) in batch.iter().zip(outputs) {
            let done = Finished {
                epoch: job.epoch,
                key: job.key,
                revision: job.revision,
                serial: job.serial,
                damage: job.damage,
                pixels,
            };
            if results.send(done).is_err() {
                return;
            }
        }
    }
}

/// Upload pixels for a batch of jobs that share one mip factor and filter. The GPU path hands
/// each tile's picture to the device; the CPU path runs the same kernel on all cores.
fn build_tiles(jobs: &[Job]) -> Vec<Vec<u32>> {
    let started = std::time::Instant::now();
    let (tiles, on_gpu) = build_tiles_inner(jobs);
    // (Full-resolution jobs are plain copies: only real reductions count as "mip" work.)
    if jobs.first().is_some_and(|job| job.key.mip_factor > 1) {
        crate::perf::mip_batch(tiles.len() as u64, started.elapsed().as_micros() as u64, on_gpu);
    }
    tiles
}

/// The reduced tiles, and whether the GPU produced them (false = CPU kernel, either because the
/// GPU path is off for this view or because it declined/failed this batch).
fn build_tiles_inner(jobs: &[Job]) -> (Vec<Vec<u32>>, bool) {
    let Some(first) = jobs.first() else { return (Vec::new(), false) };
    let factor = first.key.mip_factor.max(1) as usize;
    let smooth = first.key.smooth;
    if smooth && first.key.gpu_mips && factor > 1 {
        // Interior tiles' pictures are put together straight in the GPU's upload memory; only
        // canvas-edge tiles (their outside repeats the edge pixels) are built here first.
        let edges: Vec<Option<Vec<u32>>> = jobs.iter().map(|job| job.on_border().then(|| job.picture())).collect();
        let inputs: Vec<crate::gpu_mip::TileSource> = jobs
            .iter()
            .zip(&edges)
            .map(|(job, edge)| match edge {
                Some(p) => crate::gpu_mip::TileSource::Pixels(p),
                None => crate::gpu_mip::TileSource::Window(&job.pixels),
            })
            .collect();
        if let Some(outputs) = crate::gpu_mip::lanczos3_downsample_tiles(&inputs, factor as u32) {
            if outputs.len() == jobs.len() {
                return (outputs, true);
            }
        }
        // The GPU declined or failed this batch (readback error, device busy / lost): CPU kernel.
        if crate::log::enabled() {
            crate::log::note(format!("GPU mip batch fell back to the CPU kernel (1/{factor} scale, {} tiles)", jobs.len()));
        }
    }
    let outputs = par_map(jobs, |job| prepare_tile_pixels(job.picture(), factor, smooth));
    (outputs, false)
}

// ---- the cache ------------------------------------------------------------------------------

/// A tile the scan decided something has to be done for.
#[derive(Clone, Copy)]
struct Want {
    layer_index: usize,
    tx: i32,
    ty: i32,
    key: TileKey,
    revision: u64,
}

fn key_bytes(key: &TileKey) -> usize {
    let side = doc::BUF as usize / key.mip_factor.max(1) as usize;
    side * side * 4
}

/// Drop least recently used entries that are not `protected` until the unprotected ones fit in
/// `budget` bytes. Once over budget it trims to `TRIM_TO` of it, so the calls that follow (one per
/// tile crossed while panning) find room and return after one allocation-free pass, instead of
/// sorting every cached tile each time.
/// Coarsest-level entries are never evicted: the permanent stand-ins are exactly these (see
/// `STANDIN_FACTOR`), and the few view textures of that level are the same pictures. Neither
/// are the entries `keep` says so of (the resident document under full residency).
fn trim_lru<V>(
    map: &mut HashMap<TileKey, V>,
    protected: &HashSet<TileKey>,
    budget: usize,
    used: impl Fn(&V) -> u64,
    keep: impl Fn(&TileKey) -> bool,
) {
    const TRIM_TO: f64 = 0.85;
    let protected = |key: &TileKey| key.mip_factor == STANDIN_FACTOR || protected.contains(key) || keep(key);
    let total: usize = map.keys().filter(|key| !protected(key)).map(key_bytes).sum();
    if total <= budget {
        return;
    }
    let mut candidates: Vec<(u64, TileKey, usize)> = map
        .iter()
        .filter(|(key, _)| !protected(key))
        .map(|(key, value)| (used(value), *key, key_bytes(key)))
        .collect();
    candidates.sort_unstable_by_key(|candidate| candidate.0);
    let target = (budget as f64 * TRIM_TO) as usize;
    let mut total = total;
    for (_, key, bytes) in candidates {
        if total <= target {
            break;
        }
        map.remove(&key);
        total -= bytes;
    }
}

#[derive(Default)]
pub(crate) struct TileTextureCache {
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
    gpu: Option<crate::gpu_canvas::GpuCanvas>,
    /// The compositor was tried (once per run; a failure at draw time also ends it).
    gpu_tried: bool,
    /// Counts pictures put into `prepared` (they become textures when next drawn).
    prepared_inserts: u64,
    /// A GPU stroke's direct path into the resident tiles (see `gpu_apply_brush`).
    ahead: GpuAhead,
    /// Full residency of the document on the GPU (see `RESIDENT_SHARE`).
    residency: Residency,
    /// Residency is still being filled, or resident pictures wait for a pass: draw again.
    residency_busy: bool,
    /// Edited tiles whose rebuild was deferred (a mass edit): until their picture arrives they
    /// show the previous one, rather than nothing.
    stale_ok: HashSet<TileKey>,
    /// This pass refreshes more tiles than `REFRESH_SYNC_TILES`: edited tiles get no resident
    /// full-resolution copy (worth it for a brush, not for a whole layer).
    mass_edit: bool,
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
    pub(crate) verify_frame_stale: usize,
    verify_last_rev: HashMap<(usize, i32, i32), u64>,
    pub(crate) verify_ancient: u64,
    pub(crate) verify_stale_max: u64,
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
    /// (layer id, tile index) of the tiles a running stroke paints on the GPU.
    tiles: HashSet<(u64, usize)>,
    /// Ahead tiles painted since the last pass: their zoomed-out pictures need reducing again.
    painted: HashSet<(u64, usize)>,
    /// Ahead tiles whose zoomed-out picture at this mip factor was reduced from the resident
    /// copy after its last paint (`reduce_painted`). It already shows what the readback brings,
    /// so when the readback lands only its bookkeeping follows the document: reducing it again
    /// cost a large brush up to a millisecond of the UI thread per frame.
    /// (The mip factor and filter, smooth or hard, it was reduced with.)
    reduced: HashMap<(u64, usize), (u8, bool)>,
}

/// Revision recorded for a resident copy of a tile the document does not have yet (a GPU stroke
/// painted where the layer was empty; the document's tile appears when the readback lands).
const NO_REVISION: u64 = u64::MAX;

impl TileTextureCache {
    /// Cached GPU textures and prepared (mip / upload) tiles, for the diagnostic log.
    pub(crate) fn memory_split(&self) -> String {
        let textures: usize = self.textures.keys().map(key_bytes).sum();
        let prepared: usize = self.prepared.keys().map(key_bytes).sum();
        let gpu = self
            .gpu
            .as_ref()
            .map_or(String::new(), |g| format!(", GPU canvas {}", crate::perf::format_bytes(g.memory_bytes())));
        let residency = if self.gpu.is_none() {
            String::new()
        } else {
            format!(
                ", full residency {} ({} tiles = {} of a {} budget)",
                if self.residency.on { "on" } else { "off" },
                self.residency.tiles,
                crate::perf::format_bytes(self.residency.tiles as u64 * self.residency.tile_bytes),
                crate::perf::format_bytes(self.residency.budget),
            )
        };
        format!(
            "texture cache {} tiles ({}), prepared {} tiles ({}){gpu}{residency}",
            self.textures.len(),
            crate::perf::format_bytes(textures as u64),
            self.prepared.len(),
            crate::perf::format_bytes(prepared as u64),
        )
    }

    /// Changes whenever what `tile_texture` would hand out may have changed: a picture was
    /// prepared, uploaded, allocated or evicted. With an unchanged document and view, an equal
    /// stamp means the last frame's picture is still exact.
    pub(crate) fn content_stamp(&self) -> (u64, u64, usize) {
        (self.prepared_inserts, self.gpu.as_ref().map_or(0, |g| g.generation()), self.textures.len())
    }

    /// Tiles are pictures in the GPU canvas atlas: the canvas must draw them with `gpu_render`.
    pub(crate) fn gpu_active(&self) -> bool {
        self.gpu.is_some()
    }

    /// Start the GPU compositor once the device is ready. Cached GDK textures are dropped: from
    /// now on every tile picture lives in the GPU atlas.
    fn try_start_gpu(&mut self) {
        if self.gpu_tried || !crate::gpu::initialization_finished() {
            return;
        }
        self.gpu_tried = true;
        if let Some(gpu) = crate::gpu_canvas::GpuCanvas::new() {
            self.clear();
            self.gpu = Some(gpu);
            crate::log::fact("canvas_renderer", "GPU compositor (wgpu, one dmabuf texture per frame)".into());
        } else {
            crate::log::fact("canvas_renderer", "GSK tiles (one texture node per tile and layer)".into());
        }
    }

    /// Whether a GPU stroke's results can go straight into the resident tiles
    /// (`gpu_apply_brush`); if not, strokes show through the readback as before.
    /// `INKU_GPU_STROKES=0` switches the direct path off (strokes then show after the readback).
    pub(crate) fn gpu_takes_strokes(&self) -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| !matches!(std::env::var("INKU_GPU_STROKES").as_deref(), Ok("0") | Ok("off") | Ok("false")));
        enabled && self.gpu.as_ref().is_some_and(|g| g.can_scatter())
    }

    fn is_ahead(&self, key: &TileKey) -> bool {
        !self.ahead.tiles.is_empty() && self.ahead.tiles.contains(&(key.layer_id, key.tile_index))
    }

    /// Write a GPU stroke's results (layer `layer_index`) straight into the resident tiles, so
    /// they show this frame instead of after the readback. Tiles touched for the first time are
    /// made resident from the document first (they hold everything before this stroke: earlier
    /// dabs of it are already in tiles that are ahead). Canvas-border tiles are left to the
    /// readback (their gutters are clamped copies of the edge, which the CPU path rebuilds).
    /// `smooth`: the canvas's filter now. Tiles are keyed with it, as the next pass will look for
    /// them, even if the last pass still ran with the other filter (it just changed).
    pub(crate) fn gpu_apply_brush(&mut self, stack: &mut LayerStack, layer_index: usize, outputs: Vec<crate::brush::gpu_ink::BrushOutput>, smooth: bool) {
        let Some(layer_id) = stack.layer_id(layer_index) else { return };
        if outputs.is_empty() || self.gpu.as_ref().is_none_or(|g| !g.can_scatter()) {
            return;
        }
        self.smooth = smooth;
        let (tw, th) = stack.tile_grid();
        let (t, g) = (doc::TILE, doc::GUTTER);
        let fdiv = |a: i32, b: i32| a.div_euclid(b);
        let mut touched: Vec<(i32, i32)> = Vec::new();
        for output in &outputs {
            for chunk in &output.chunks {
                let r = chunk.rect;
                for ty in fdiv(r.y0 - g, t).max(1)..=fdiv(r.y1 - 1 + g, t).min(th - 2) {
                    for tx in fdiv(r.x0 - g, t).max(1)..=fdiv(r.x1 - 1 + g, t).min(tw - 2) {
                        touched.push((tx, ty));
                    }
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        let document_id = stack.document_id();
        let mut table = vec![crate::gpu_canvas::NO_SLOT; (tw * th).max(0) as usize];
        for (tx, ty) in touched {
            let tile_index = (ty * tw + tx) as usize;
            let key0 = TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            if !self.ahead.tiles.contains(&(layer_id, tile_index)) {
                // First touch: the resident copy must hold the document's picture of the tile.
                let meta = stack.tile_render_metadata(layer_index, tx, ty);
                let current = match (&meta, self.textures.get(&key0)) {
                    (Some(meta), Some(entry)) => entry.revision == meta.revision && matches!(entry.texture, TileTex::Gpu(_)),
                    _ => false,
                };
                if !current {
                    let Some(gpu) = self.gpu.as_mut() else { return };
                    let slot = match self.textures.get(&key0).map(|entry| &entry.texture) {
                        Some(TileTex::Gpu(slot)) => slot.clone(),
                        _ => match gpu.alloc(0) {
                            Some(slot) => slot,
                            None => continue,
                        },
                    };
                    let serial = *self.take_serial.entry((layer_id, tile_index)).or_insert(0);
                    let revision = match stack.tile_render_data(layer_index, tx, ty) {
                        Some(data) => {
                            gpu.upload_window(&slot, &data.pixels, None);
                            data.revision
                        }
                        None => {
                            gpu.upload(&slot, doc::as_bytes(&vec![0u32; (doc::BUF * doc::BUF) as usize]), None);
                            NO_REVISION
                        }
                    };
                    self.prepared.remove(&key0);
                    self.textures.insert(key0, CachedTexture { revision, serial, used: self.tick, texture: TileTex::Gpu(slot) });
                }
                self.ahead.tiles.insert((layer_id, tile_index));
            }
            if let Some(CachedTexture { texture: TileTex::Gpu(slot), .. }) = self.textures.get_mut(&key0) {
                if let Some(code) = crate::gpu_canvas::GpuCanvas::slot_code(slot) {
                    table[tile_index] = code;
                    self.ahead.painted.insert((layer_id, tile_index));
                    self.ahead.reduced.remove(&(layer_id, tile_index));
                }
            }
            if let Some(entry) = self.textures.get_mut(&key0) {
                entry.used = self.tick;
            }
        }
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.scatter_brush(&outputs, &table, (tw as u32, th as u32));
        }
        // Draw again: what changed is on the GPU only, the document's stamps do not show it.
        self.signature = None;
    }

    /// Verification: compare every ahead tile's resident copy (read back from the GPU) with the
    /// picture built from the document's pixels, border included. Returns (tiles compared, pixels that differ). Call
    /// after the stroke's readbacks are in the document and before `gpu_stroke_ended`.
    pub(crate) fn gpu_verify_ahead(&mut self, stack: &LayerStack) -> (u64, u64) {
        let (mut tiles, mut differing) = (0u64, 0u64);
        let ahead: Vec<(u64, usize)> = self.ahead.tiles.iter().copied().collect();
        let (tw, _) = stack.tile_grid();
        for (layer_id, tile_index) in ahead {
            let Some(layer_index) = (0..stack.layer_count()).find(|&i| stack.layer_id(i) == Some(layer_id)) else { continue };
            let (tx, ty) = ((tile_index as i32) % tw, (tile_index as i32) / tw);
            let key0 = TileKey { document_id: stack.document_id(), layer_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let Some(CachedTexture { texture: TileTex::Gpu(slot), .. }) = self.textures.get(&key0) else { continue };
            let slot = slot.clone();
            let Some(gpu) = self.gpu.as_mut() else { break };
            let Some(resident) = gpu.read_slot(&slot) else { continue };
            let expected: Vec<u32> = match stack.tile_render_data(layer_index, tx, ty) {
                Some(data) => data.pixels.to_vec(),
                None => vec![0; (doc::BUF * doc::BUF) as usize],
            };
            tiles += 1;
            let (want, _) = doc::as_bytes(&expected).as_chunks::<4>();
            let (got, _) = resident.as_chunks::<4>();
            differing += want.iter().zip(got).filter(|(a, b)| a != b).count() as u64;
        }
        (tiles, differing)
    }

    /// Verification: compare resident full-resolution copies (read back from the GPU) with the
    /// pictures built from the document's pixels, gutters included: every copy whose revision is
    /// the document's (ahead tiles are `gpu_verify_ahead`'s), at most `limit` of them spread over
    /// the document. Returns (tiles compared, pixels that differ).
    pub(crate) fn gpu_verify_resident(&mut self, stack: &LayerStack, limit: usize) -> (u64, u64) {
        let (tw, th) = stack.tile_grid();
        let mut todo: Vec<(usize, i32, i32, Rc<crate::gpu_canvas::GpuSlot>)> = Vec::new();
        for layer_index in 0..stack.layer_count() {
            for ty in 0..th {
                for tx in 0..tw {
                    let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else { continue };
                    let key0 = TileKey { document_id: meta.document_id, layer_id: meta.layer_id, tile_index: meta.tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
                    if self.is_ahead(&key0) {
                        continue;
                    }
                    if let Some(CachedTexture { texture: TileTex::Gpu(slot), revision, .. }) = self.textures.get(&key0) {
                        if *revision == meta.revision {
                            todo.push((layer_index, tx, ty, slot.clone()));
                        }
                    }
                }
            }
        }
        let step = todo.len().div_ceil(limit.max(1)).max(1);
        let todo: Vec<_> = todo.into_iter().step_by(step).collect();
        let (mut tiles, mut differing) = (0u64, 0u64);
        for chunk in todo.chunks(64) {
            let slots: Vec<&crate::gpu_canvas::GpuSlot> = chunk.iter().map(|t| &*t.3).collect();
            let Some(got) = self.gpu.as_mut().and_then(|gpu| gpu.read_slots(&slots)) else { break };
            for ((layer_index, tx, ty, _), got) in chunk.iter().zip(&got) {
                let Some(data) = stack.tile_render_data(*layer_index, *tx, *ty) else { continue };
                let mut want = data.pixels.to_vec();
                if *tx == 0 || *ty == 0 || *tx == tw - 1 || *ty == th - 1 {
                    clamp_outside(&mut want, *tx, *ty, data.tile_grid.0, data.tile_grid.1, data.canvas_size.0, data.canvas_size.1);
                }
                tiles += 1;
                let (want, _) = doc::as_bytes(&want).as_chunks::<4>();
                let (got, _) = got.as_chunks::<4>();
                differing += want.iter().zip(got).filter(|(a, b)| a != b).count() as u64;
            }
        }
        (tiles, differing)
    }

    /// Verification: compare the atlas slot every drawn tile of a frame was given with the
    /// picture the CPU builds for that tile from the document (at the slot's own level). Tiles
    /// that legitimately show something else (a deferred refresh's previous picture, a GPU
    /// stroke's resident copy) are skipped. Returns (tiles compared, tiles that differ), and logs
    /// the first few that differ, with the tile whose picture the slot holds instead if found.
    pub(crate) fn gpu_verify_frame(&mut self, stack: &LayerStack, drawn: &[(usize, i32, i32, Rc<crate::gpu_canvas::GpuSlot>)]) -> (u64, u64) {
        let (tw, th) = stack.tile_grid();
        let smooth = self.smooth;
        let differs = |want: &[u32], got: &[u8]| -> (usize, u32) {
            let (got, _) = got.as_chunks::<4>();
            let mut n = 0usize;
            let mut worst = 0u32;
            for (w, g) in want.iter().zip(got) {
                let w = w.to_ne_bytes();
                let d = (0..4).map(|c| (w[c] as i32 - g[c] as i32).unsigned_abs()).max().unwrap_or(0);
                worst = worst.max(d);
                if d > 6 {
                    n += 1;
                }
            }
            (n, worst)
        };
        // Which tiles to compare (and what they should hold).
        let mut todo: Vec<(usize, i32, i32, &Rc<crate::gpu_canvas::GpuSlot>, u64)> = Vec::new();
        for (layer_index, tx, ty, slot) in drawn {
            let Some(meta) = stack.tile_render_metadata(*layer_index, *tx, *ty) else { continue };
            let key = TileKey {
                document_id: meta.document_id,
                layer_id: meta.layer_id,
                tile_index: meta.tile_index,
                mip_factor: self.mip_factor.max(1),
                smooth: self.smooth,
                gpu_mips: self.gpu_mips,
            };
            if self.is_ahead(&key) {
                continue;
            }
            let shown_rev = self.textures.get(&key).map(|e| e.revision);
            if self.stale_ok.contains(&key) && shown_rev.is_some_and(|r| r != meta.revision) {
                // A deferred refresh showing an older picture: how long does it last, and is it
                // the picture that was on screen before (not one many edits old)?
                let frames = self.verify_stale.entry(key).or_insert(0);
                *frames += 1;
                self.verify_stale_max = self.verify_stale_max.max(*frames);
                self.verify_stale_shown += 1;
                let last = self.verify_last_rev.get(&(*layer_index, *tx, *ty)).copied();
                if last.is_some() && last != shown_rev {
                    self.verify_ancient += 1;
                    if self.verify_ancient <= 6 {
                        eprintln!("frame verify: layer {layer_index} tile ({tx},{ty}) shows an old picture (rev {shown_rev:?}; on screen before: {last:?}; now {})", meta.revision);
                    }
                }
                continue;
            }
            self.verify_stale.remove(&key);
            self.verify_last_rev.insert((*layer_index, *tx, *ty), meta.revision);
            todo.push((*layer_index, *tx, *ty, slot, meta.revision));
        }
        // The CPU's pictures, built on all cores and kept while the tile's revision holds (and the
        // filter: the same revision pictured with the other filter is another picture).
        let mut cache = std::mem::take(&mut self.verify_cache);
        if self.verify_cache_smooth != Some(smooth) {
            cache.clear();
            self.verify_cache_smooth = Some(smooth);
        }
        let missing: Vec<(usize, i32, i32, u8, u64)> = {
            let mut m: Vec<_> = todo
                .iter()
                .map(|&(l, x, y, slot, rev)| (l, x, y, slot.exp(), rev))
                .filter(|&(l, x, y, e, rev)| cache.get(&(l, x, y, e)).is_none_or(|(r, _)| *r != rev))
                .collect();
            m.sort_unstable();
            m.dedup();
            m
        };
        let build = |&(l, x, y, e, _): &(usize, i32, i32, u8, u64)| -> Option<Vec<u32>> {
            let data = stack.tile_render_data(l, x, y)?;
            let mut pixels = data.pixels.to_vec();
            if x == 0 || y == 0 || x == tw - 1 || y == th - 1 {
                clamp_outside(&mut pixels, x, y, data.tile_grid.0, data.tile_grid.1, data.canvas_size.0, data.canvas_size.1);
            }
            Some(prepare_tile_pixels(pixels, 1usize << e, smooth))
        };
        let built = par_map(&missing, build);
        for (m, b) in missing.iter().zip(built) {
            if let Some(b) = b {
                cache.insert((m.0, m.1, m.2, m.3), (m.4, b));
            }
        }
        let slots: Vec<&crate::gpu_canvas::GpuSlot> = todo.iter().map(|t| &**t.3).collect();
        let Some(got) = self.gpu.as_mut().and_then(|gpu| gpu.read_slots(&slots)) else {
            self.verify_cache = cache;
            return (0, 0);
        };
        let (mut checked, mut bad) = (0u64, 0u64);
        self.verify_frame_stale = drawn.len() - todo.len();
        for (&(layer_index, tx, ty, slot, _), got) in todo.iter().zip(&got) {
            let exp = slot.exp();
            let Some((_, want)) = cache.get(&(layer_index, tx, ty, exp)) else { continue };
            checked += 1;
            let (n, worst) = differs(want, got);
            // (GPU and CPU Lanczos3 round differently by a step or two; a wrong picture differs a lot.)
            if n * 200 > want.len() {
                bad += 1;
                self.verify_bad += 1;
                if self.verify_bad <= 12 {
                    // Whose picture is it? Look for a tile (any layer, same level) that matches.
                    let found = cache
                        .iter()
                        .filter(|((_, _, _, e), _)| *e == exp)
                        .find(|(_, (_, other))| differs(other, got).0 * 200 <= other.len())
                        .map(|(k, _)| (k.0, k.1, k.2));
                    let msg = format!(
                        "frame verify: layer {layer_index} tile ({tx},{ty}) slot exp {exp} (shown level {}) differs: {n} px, worst {worst}; holds the picture of {found:?}",
                        self.mip_factor,
                    );
                    eprintln!("{msg}");
                    crate::log::warn(msg);
                }
            }
        }
        self.verify_cache = cache;
        (checked, bad)
    }

    /// Verification: the last composited frame (see `GpuCanvas::read_last_frame`).
    pub(crate) fn gpu_read_last_frame(&self) -> Option<(Vec<u8>, u32, u32)> {
        self.gpu.as_ref()?.read_last_frame()
    }

    /// The GPU stroke ended and all its readbacks are in the document: the resident copies and
    /// the document agree again.
    pub(crate) fn gpu_stroke_ended(&mut self) {
        self.ahead.tiles.clear();
        self.ahead.reduced.clear();
    }

    /// Reduce the zoomed-out pictures of tiles a GPU stroke painted since the last pass, from
    /// their resident copies (GPU to GPU), at the level the view shows.
    fn reduce_painted(&mut self, document_id: u64, mip_factor: u8, smooth: bool) {
        if self.ahead.painted.is_empty() {
            return;
        }
        let painted: Vec<(u64, usize)> = self.ahead.painted.drain().collect();
        let gpu_mips = self.gpu_flag(smooth, mip_factor);
        let Some(gpu) = self.gpu.as_mut() else { return };
        if mip_factor <= 1 || !gpu.can_reduce(smooth) {
            return; // (full resolution: the resident copy is what is shown)
        }
        let mut sources = Vec::new();
        let mut targets = Vec::new();
        let mut keys = Vec::new();
        for (layer_id, tile_index) in painted {
            let key0 = TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth, gpu_mips: false };
            let Some(CachedTexture { texture: TileTex::Gpu(source), revision, serial, .. }) = self.textures.get(&key0) else { continue };
            let key = TileKey { mip_factor, gpu_mips, ..key0 };
            let target = match self.textures.get(&key).map(|entry| &entry.texture) {
                Some(TileTex::Gpu(slot)) => slot.clone(),
                _ => match gpu.alloc(mip_factor.trailing_zeros() as u8) {
                    Some(slot) => slot,
                    None => continue,
                },
            };
            sources.push(source.clone());
            targets.push(target);
            keys.push((key, *revision, *serial));
        }
        if !targets.is_empty() && gpu.reduce_resident(&targets, &sources, mip_factor as u32, smooth) {
            for ((key, revision, serial), slot) in keys.into_iter().zip(targets) {
                self.ahead.reduced.insert((key.layer_id, key.tile_index), (mip_factor, smooth));
                self.textures.insert(key, CachedTexture { revision, serial, used: self.tick, texture: TileTex::Gpu(slot) });
            }
        }
    }

    /// The floating transform picture for the GPU canvas (uploaded once per `id`).
    pub(crate) fn gpu_set_float(&mut self, id: u64, texture: &gdk::Texture) -> bool {
        self.gpu.as_mut().is_some_and(|g| g.set_float(id, texture))
    }

    /// The GPU selection overlay, while the GPU canvas is on and the overlay works.
    pub(crate) fn gpu_selection_overlay(&mut self) -> Option<&mut crate::gpu_canvas::SelectionOverlay> {
        self.gpu.as_mut()?.selection_overlay()
    }

    pub(crate) fn gpu_drop_selection_overlay(&mut self) {
        if let Some(g) = self.gpu.as_mut() {
            g.drop_selection_overlay();
        }
    }

    /// No transform floats any more: let its picture go.
    pub(crate) fn gpu_clear_float(&mut self) {
        if let Some(g) = self.gpu.as_mut() {
            g.clear_float();
        }
    }

    /// Composite a frame on the GPU. On failure the compositor is switched off for good and the
    /// cache is emptied, so the next frame is drawn by the GSK tile path.
    pub(crate) fn gpu_render(
        &mut self,
        view: crate::gpu_canvas::FrameView,
        frame: &crate::gpu_canvas::Frame,
    ) -> Option<gdk::Texture> {
        let result = self.gpu.as_mut()?.render(view, frame);
        if result.is_none() {
            self.clear();
            self.gpu = None;
            crate::log::fact("canvas_renderer", "GSK tiles (the GPU compositor failed and switched itself off)".into());
        }
        result
    }

    pub(crate) fn clear(&mut self) {
        self.ahead = GpuAhead::default();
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
    pub(crate) fn pending_required(&self) -> bool {
        !self.required_keys.is_empty() || self.standin_busy || self.residency_busy
    }

    fn gpu_flag(&self, smooth: bool, factor: u8) -> bool {
        smooth && factor > 1 && self.gpu_ok
    }

    /// Move finished worker output into `prepared`.
    fn drain_finished(&mut self) {
        let mut received_required = false;
        let mut received_standin = false;
        let mut standins_done: Vec<Finished> = Vec::new();
        let mut dead = false;
        if let Some(results) = self.worker.results.as_ref() {
            loop {
                match results.try_recv() {
                    Ok(done) => {
                        if done.epoch != self.epoch {
                            continue;
                        }
                        if self.inflight.get(&done.key) == Some(&done.revision) {
                            self.inflight.remove(&done.key);
                        }
                        if self.required_keys.remove(&done.key) {
                            received_required = true;
                        }
                        let built = self.textures.get(&done.key).is_some_and(|entry| entry.revision == done.revision);
                        if built {
                            continue;
                        }
                        if done.key.mip_factor == STANDIN_FACTOR {
                            // Tiny: turned into a texture right after this loop, so it can
                            // stand in at once.
                            standins_done.push(done);
                            continue;
                        }
                        let bytes = glib::Bytes::from_owned(OwnedTilePixels(done.pixels));
                        self.prepared_inserts = self.prepared_inserts.wrapping_add(1);
                        self.prepared.insert(
                            done.key,
                            PreparedTile { revision: done.revision, serial: done.serial, damage: done.damage, used: self.tick, bytes },
                        );
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        dead = true;
                        break;
                    }
                }
            }
        }
        for done in standins_done {
            let Some(texture) = self.standin_texture(done.pixels) else { continue };
            self.textures.insert(done.key, CachedTexture { revision: done.revision, serial: done.serial, used: self.tick, texture });
            self.standins.insert(done.key);
            received_standin = true;
        }
        if dead {
            let mut worker = MipWorker::default();
            worker.failed = true;
            self.worker = worker;
            self.inflight.clear();
            self.required_keys.clear();
            self.standin_busy = false;
            self.signature = None;
        }
        if received_required || received_standin {
            // Look again: what arrived can be shown now, and anything that arrived stale
            // (its tile was edited meanwhile) has to be asked for again.
            self.signature = None;
        }
    }

    /// Is the tile's picture (this revision) already held at some other mip level?
    fn has_fallback(&self, key: &TileKey, revision: u64) -> bool {
        (0..=MAX_MIP_EXP).any(|exp| {
            let factor = 1u8 << exp;
            if factor == key.mip_factor {
                return false;
            }
            let other = TileKey { mip_factor: factor, gpu_mips: self.gpu_flag(key.smooth, factor), ..*key };
            self.textures.get(&other).is_some_and(|entry| entry.revision == revision)
        })
    }

    /// A job for the tile. `take` consumes the document's damage for it (only for a refresh of a
    /// texture that already exists: it can then be patched instead of re-uploaded).
    fn make_job(&mut self, stack: &mut LayerStack, want: &Want, take: bool) -> Option<Job> {
        let data = if take {
            stack.take_tile_render_data(want.layer_index, want.tx, want.ty)?
        } else {
            stack.tile_render_data(want.layer_index, want.tx, want.ty)?
        };
        let serial = {
            let counter = self.take_serial.entry((want.key.layer_id, want.key.tile_index)).or_insert(0);
            if take {
                *counter += 1;
            }
            *counter
        };
        Some(Job {
            epoch: self.epoch,
            key: want.key,
            revision: data.revision,
            serial,
            damage: if take { data.damage } else { IRect::EMPTY },
            edited: take,
            pixels: data.pixels,
            tx: want.tx,
            ty: want.ty,
            tw: data.tile_grid.0,
            th: data.tile_grid.1,
            cw: data.canvas_size.0,
            ch: data.canvas_size.1,
        })
    }

    /// Build jobs right now, on this thread (edited tiles, cold tiles, or no worker).
    fn build_sync(&mut self, jobs: Vec<Job>) {
        let jobs = self.build_sync_on_gpu(jobs);
        if jobs.is_empty() {
            return;
        }
        let outputs = build_tiles(&jobs);
        for (job, pixels) in jobs.iter().zip(outputs) {
            let bytes = glib::Bytes::from_owned(OwnedTilePixels(pixels));
            self.prepared_inserts = self.prepared_inserts.wrapping_add(1);
            self.prepared.insert(
                job.key,
                PreparedTile { revision: job.revision, serial: job.serial, damage: job.damage, used: self.tick, bytes },
            );
        }
    }

    /// GPU canvas: build tile pictures on the GPU, without the worker and without reading
    /// anything back. Returns the jobs it did not take (no GPU path for their filter, smooth mips
    /// keyed as CPU-filtered), to be built as usual. Hard mips are the centre sample on both
    /// sides, bit-identical, so their keys do not tell the two apart.
    ///
    /// * An *edited* tile keeps a full-resolution copy in the atlas: the resident document. The
    ///   edit uploads only the rectangle that changed into it, and a zoomed-out view's picture is
    ///   reduced from it GPU to GPU. (A stroke used to upload every touched tile whole, every
    ///   frame, only for the GPU to shrink it.)
    /// * A tile shown for the first time at full resolution is uploaded straight from the
    ///   document's pixels; zoomed out, it is uploaded and reduced into its level only (keeping
    ///   whole huge documents resident would not fit video memory).
    fn build_sync_on_gpu(&mut self, jobs: Vec<Job>) -> Vec<Job> {
        let Some(gpu) = self.gpu.as_mut() else { return jobs };
        if jobs.is_empty() {
            return jobs;
        }
        let (gpu_smooth, gpu_hard) = (gpu.can_reduce(true), gpu.can_reduce(false));
        let mut rest = Vec::new();
        let mut from_cpu: Vec<Job> = Vec::new();
        // (job, its resident full-resolution slot) to reduce GPU to GPU.
        let mut from_resident: Vec<(Job, Rc<crate::gpu_canvas::GpuSlot>)> = Vec::new();
        for job in jobs {
            let factor = job.key.mip_factor;
            let on_gpu = if job.key.smooth { job.key.gpu_mips && gpu_smooth } else { gpu_hard };
            if factor > 1 && !on_gpu {
                rest.push(job);
                continue;
            }
            let key0 = TileKey { mip_factor: 1, gpu_mips: false, ..job.key };
            let old = match self.textures.get(&key0) {
                Some(CachedTexture { texture: TileTex::Gpu(slot), serial, .. }) => Some((slot.clone(), *serial)),
                _ => None,
            };
            // A tile a GPU stroke paints into: its resident copy is newer than the document's
            // pixels. Only the bookkeeping follows the document; nothing is uploaded.
            if let (true, Some((slot, _))) = (self.ahead.tiles.contains(&(key0.layer_id, key0.tile_index)), old.as_ref()) {
                let slot = slot.clone();
                self.prepared.remove(&key0);
                self.textures.insert(
                    key0,
                    CachedTexture { revision: job.revision, serial: job.serial, used: self.tick, texture: TileTex::Gpu(slot.clone()) },
                );
                if factor > 1 {
                    // Already reduced from this very copy since its last paint: the picture is
                    // current, only its bookkeeping follows the document.
                    let current = self.ahead.reduced.get(&(key0.layer_id, key0.tile_index)) == Some(&(factor, job.key.smooth));
                    match self.textures.get_mut(&job.key) {
                        Some(entry) if current && matches!(entry.texture, TileTex::Gpu(_)) => {
                            entry.revision = job.revision;
                            entry.serial = job.serial;
                            entry.used = self.tick;
                            self.prepared.remove(&job.key);
                        }
                        _ => from_resident.push((job, slot)),
                    }
                }
                continue;
            }
            // A zoomed-out tile seen for the first time, or edited by a mass edit without a
            // resident copy yet: built into its level only.
            if factor > 1 && (!job.edited || (self.mass_edit && old.is_none())) {
                from_cpu.push(job);
                continue;
            }
            // Full resolution, or an edit: bring the resident full-resolution copy up to date.
            // Only the changed rectangle, if this copy holds exactly the picture from before the
            // damage was taken (see `take_serial`); border tiles are clamped, so whole.
            let patch = match &old {
                Some((_, serial)) if job.edited && !job.on_border() && serial.checked_add(1) == Some(job.serial) => {
                    mip_region_bounds(job.damage, 1)
                }
                _ => None,
            };
            let slot = match (old, patch) {
                (Some((slot, _)), Some(_)) => slot,
                (Some((slot, _)), None) => slot,
                (None, _) => match gpu.alloc(0) {
                    Some(slot) => slot,
                    None => {
                        rest.push(job);
                        continue;
                    }
                },
            };
            if job.on_border() {
                gpu.upload(&slot, doc::as_bytes(&job.picture()), None);
            } else {
                gpu.upload_window(&slot, &job.pixels, patch);
            }
            self.prepared.remove(&key0);
            self.textures.insert(
                key0,
                CachedTexture { revision: job.revision, serial: job.serial, used: self.tick, texture: TileTex::Gpu(slot.clone()) },
            );
            if factor > 1 {
                from_resident.push((job, slot));
            }
        }

        // Edited tiles of a zoomed-out view: reduced from their resident copies.
        let mut factors: Vec<(u8, bool)> = from_resident.iter().map(|(job, _)| (job.key.mip_factor, job.key.smooth)).collect();
        factors.sort_unstable();
        factors.dedup();
        for (factor, smooth) in factors {
            let group: Vec<&(Job, Rc<crate::gpu_canvas::GpuSlot>)> =
                from_resident.iter().filter(|(job, _)| (job.key.mip_factor, job.key.smooth) == (factor, smooth)).collect();
            let exp = factor.trailing_zeros() as u8;
            let mut targets = Vec::with_capacity(group.len());
            for (job, _) in &group {
                let reuse = match self.textures.get(&job.key).map(|entry| &entry.texture) {
                    Some(TileTex::Gpu(slot)) => Some(slot.clone()),
                    _ => None,
                };
                match reuse.or_else(|| gpu.alloc(exp)) {
                    Some(slot) => targets.push(slot),
                    None => break,
                }
            }
            let sources: Vec<_> = group.iter().map(|(_, slot)| slot.clone()).collect();
            if targets.len() != group.len() || !gpu.reduce_resident(&targets, &sources, factor as u32, smooth) {
                // (Not expected; the next pass simply tries again.)
                continue;
            }
            for ((job, _), slot) in group.iter().zip(targets) {
                self.prepared.remove(&job.key);
                self.textures.insert(
                    job.key,
                    CachedTexture { revision: job.revision, serial: job.serial, used: self.tick, texture: TileTex::Gpu(slot) },
                );
            }
        }

        // Tiles seen for the first time at a zoomed-out level: uploaded and reduced into that
        // level only.
        let mut factors: Vec<(u8, bool)> = from_cpu.iter().map(|job| (job.key.mip_factor, job.key.smooth)).collect();
        factors.sort_unstable();
        factors.dedup();
        let mut direct = from_cpu;
        for (factor, smooth) in factors {
            let group: Vec<Job>;
            (group, direct) = direct.into_iter().partition(|job| (job.key.mip_factor, job.key.smooth) == (factor, smooth));
            let exp = factor.trailing_zeros() as u8;
            let mut slots = Vec::with_capacity(group.len());
            for job in &group {
                let reuse = match self.textures.get(&job.key).map(|entry| &entry.texture) {
                    Some(TileTex::Gpu(slot)) => Some(slot.clone()),
                    _ => None,
                };
                match reuse.or_else(|| gpu.alloc(exp)) {
                    Some(slot) => slots.push(slot),
                    None => break,
                }
            }
            if slots.len() != group.len() {
                rest.extend(group);
                continue;
            }
            // Interior tiles' pictures are put together in the GPU's upload memory; canvas-edge
            // tiles repeat their edge pixels into the gutter first (as on the CPU path).
            let edges: Vec<Option<Vec<u32>>> = group.iter().map(|job| job.on_border().then(|| job.picture())).collect();
            let tiles: Vec<crate::gpu_mip::TileSource> = group
                .iter()
                .zip(&edges)
                .map(|(job, edge)| match edge {
                    Some(p) => crate::gpu_mip::TileSource::Pixels(p),
                    None => crate::gpu_mip::TileSource::Window(&job.pixels),
                })
                .collect();
            if !gpu.reduce_into(&slots, &tiles, factor as u32, smooth) {
                rest.extend(group);
                continue;
            }
            for (job, slot) in group.iter().zip(slots) {
                self.prepared.remove(&job.key);
                self.textures.insert(
                    job.key,
                    CachedTexture { revision: job.revision, serial: job.serial, used: self.tick, texture: TileTex::Gpu(slot) },
                );
            }
        }
        rest
    }

    /// Decide whether the document is kept fully resident (GPU canvas, a GPU mip pass for this
    /// filter, and the whole document within `resident_budget` of the device's video memory).
    /// `INKU_FULL_RESIDENCY=0` keeps the tiled residency whatever the budget.
    fn update_residency(&mut self, stack: &LayerStack, smooth: bool) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| !matches!(std::env::var("INKU_FULL_RESIDENCY").as_deref(), Ok("0") | Ok("off") | Ok("false")));
        let Some(gpu) = self.gpu.as_ref().filter(|_| enabled || self.residency.device_local_override.is_some()) else {
            self.residency.on = false;
            return;
        };
        let stamp = (stack.document_id(), stack.composite_stamp(), stack.render_structure_stamp());
        if self.residency.counted != Some(stamp) {
            self.residency.counted = Some(stamp);
            self.residency.tiles = stack.tile_count();
        }
        let device_local = self.residency.device_local_override.unwrap_or_else(|| gpu.device_local_bytes());
        self.residency.budget = resident_budget(device_local);
        let tile_bytes = gpu.level0_tile_bytes();
        self.residency.tile_bytes = tile_bytes;
        let on = gpu.can_reduce(smooth) && resident_fits(self.residency.tiles, tile_bytes, self.residency.budget, self.residency.on);
        if on != self.residency.on {
            self.residency.on = on;
            self.residency.complete = None;
            self.residency.scan_stamp = None;
            self.signature = None;
            crate::log::fact(
                "full_residency",
                format!(
                    "{} ({} tiles, {} of a {} budget)",
                    if on { "on" } else { "off" },
                    self.residency.tiles,
                    crate::perf::format_bytes(self.residency.tiles as u64 * tile_bytes),
                    crate::perf::format_bytes(self.residency.budget),
                ),
            );
        }
    }

    /// Make the document's tiles resident (their full-resolution pictures uploaded and current),
    /// the view first, for at most `budget_us` of this pass. True once every tile is.
    fn fill_residency(&mut self, stack: &mut LayerStack, smooth: bool, view: (i32, i32, i32, i32), budget_us: u128) -> bool {
        let stamp = (stack.document_id(), stack.composite_stamp(), stack.render_structure_stamp(), smooth);
        if self.residency.complete == Some(stamp) {
            return true;
        }
        if self.residency.scan_stamp != Some(stamp) {
            self.residency.scan_stamp = Some(stamp);
            self.residency.clean_run = 0;
        }
        let started = std::time::Instant::now();
        let (gw, gh) = stack.tile_grid();
        let per_layer = (gw.max(0) * gh.max(0)) as usize;
        let total = per_layer * stack.layer_count();
        if total == 0 {
            self.residency.complete = Some(stamp);
            return true;
        }
        // Does this tile need uploading? (Ahead tiles are newer on the GPU than the document.)
        let need = |this: &Self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32| -> Option<Want> {
            let meta = stack.tile_render_metadata(layer_index, tx, ty)?;
            let key = TileKey { document_id: meta.document_id, layer_id: meta.layer_id, tile_index: meta.tile_index, mip_factor: 1, smooth, gpu_mips: false };
            let current = this.is_ahead(&key)
                || this.textures.get(&key).is_some_and(|entry| entry.revision == meta.revision && matches!(entry.texture, TileTex::Gpu(_)));
            (!current).then_some(Want { layer_index, tx, ty, key, revision: meta.revision })
        };
        let mut view_done = false;
        let mut scanned = 0usize;
        loop {
            // A small batch: the view's tiles first, then the next ones of the whole document.
            let mut batch: Vec<Want> = Vec::new();
            if !view_done {
                let (tx0, ty0, tx1, ty1) = view;
                'view: for layer_index in 0..stack.layer_count() {
                    for ty in ty0.max(0)..=ty1.min(gh - 1) {
                        for tx in tx0.max(0)..=tx1.min(gw - 1) {
                            if let Some(want) = need(self, stack, layer_index, tx, ty) {
                                batch.push(want);
                                if batch.len() >= 8 {
                                    break 'view;
                                }
                            }
                        }
                    }
                }
                view_done = batch.is_empty();
            }
            while batch.is_empty() && scanned < RESIDENT_SCAN {
                let at = self.residency.cursor % total;
                self.residency.cursor = (at + 1) % total;
                scanned += 1;
                let (layer_index, tile) = (at / per_layer, (at % per_layer) as i32);
                match need(self, stack, layer_index, tile % gw, tile / gw) {
                    Some(want) => {
                        self.residency.clean_run = 0;
                        batch.push(want);
                    }
                    None => {
                        self.residency.clean_run += 1;
                        if self.residency.clean_run >= total {
                            self.residency.complete = Some(stamp);
                            crate::log::note(format!("full residency complete: {} tiles", self.residency.tiles));
                            return true;
                        }
                    }
                }
            }
            if batch.is_empty() {
                return false; // (scan budget used up: carry on next pass)
            }
            let jobs: Vec<Job> = batch.iter().filter_map(|want| self.make_job(stack, want, false)).collect();
            if !self.build_sync_on_gpu(jobs).is_empty() {
                return false; // (no atlas room: try again next pass)
            }
            if started.elapsed().as_micros() >= budget_us {
                return false;
            }
        }
    }

    /// Split `wants` into those that can be reduced from a resident, current full-resolution
    /// copy with a GPU pass of their filter (zoomed-out levels only), and the rest. A tile a GPU
    /// stroke paints (ahead) counts as current: its resident copy is the newest picture there is.
    fn split_resident(&self, wants: Vec<Want>) -> (Vec<Want>, Vec<Want>) {
        let Some(gpu) = self.gpu.as_ref() else { return (Vec::new(), wants) };
        let (smooth_ok, hard_ok) = (gpu.can_reduce(true), gpu.can_reduce(false));
        wants.into_iter().partition(|want| {
            let key = want.key;
            let filter_ok = if key.smooth { key.gpu_mips && smooth_ok } else { hard_ok };
            let key0 = TileKey { mip_factor: 1, gpu_mips: false, ..key };
            let ahead = self.is_ahead(&key);
            key.mip_factor > 1
                && filter_ok
                && self.textures.get(&key0).is_some_and(|entry| (ahead || entry.revision == want.revision) && matches!(entry.texture, TileTex::Gpu(_)))
        })
    }

    /// Reduce up to `cap` of `wants` (all from `split_resident`) from their resident copies, GPU
    /// to GPU. Returns the ones over the cap (or that found no atlas room).
    fn reduce_from_resident(&mut self, mut wants: Vec<Want>, cap: usize) -> Vec<Want> {
        let later = if wants.len() > cap { wants.split_off(cap) } else { Vec::new() };
        let mut left = later;
        let mut groups: Vec<(u8, bool)> = wants.iter().map(|want| (want.key.mip_factor, want.key.smooth)).collect();
        groups.sort_unstable();
        groups.dedup();
        for (factor, smooth) in groups {
            let group: Vec<Want>;
            (group, wants) = wants.into_iter().partition(|want| (want.key.mip_factor, want.key.smooth) == (factor, smooth));
            let Some(gpu) = self.gpu.as_mut() else { return left };
            let mut sources = Vec::with_capacity(group.len());
            let mut targets = Vec::with_capacity(group.len());
            for want in &group {
                let key0 = TileKey { mip_factor: 1, gpu_mips: false, ..want.key };
                let Some(CachedTexture { texture: TileTex::Gpu(source), .. }) = self.textures.get(&key0) else { break };
                let reuse = match self.textures.get(&want.key).map(|entry| &entry.texture) {
                    Some(TileTex::Gpu(slot)) => Some(slot.clone()),
                    _ => None,
                };
                let Some(target) = reuse.or_else(|| gpu.alloc(factor.trailing_zeros() as u8)) else { break };
                sources.push(source.clone());
                targets.push(target);
            }
            if targets.len() != group.len() || !gpu.reduce_resident(&targets, &sources, factor as u32, smooth) {
                left.extend(group);
                continue;
            }
            for (want, slot) in group.iter().zip(targets) {
                let serial = self.take_serial.get(&(want.key.layer_id, want.key.tile_index)).copied().unwrap_or(0);
                self.prepared.remove(&want.key);
                self.textures.insert(want.key, CachedTexture { revision: want.revision, serial, used: self.tick, texture: TileTex::Gpu(slot) });
                if factor == STANDIN_FACTOR {
                    self.standins.insert(want.key);
                }
            }
        }
        left
    }

    /// Find tiles of the whole document that still lack a current stand-in and queue up to
    /// `STANDIN_BATCH` of them (in `out`). Stand-ins already on their way are added to `wanted`
    /// so `submit` keeps them. Returns true while stand-ins remain to be built or are in flight.
    /// When nothing is left the scan is remembered and skipped until the document changes.
    fn collect_standins(
        &mut self,
        stack: &LayerStack,
        smooth: bool,
        scan_stamp: (u64, u64, bool),
        wanted: &mut HashMap<TileKey, u64>,
        out: &mut Vec<Want>,
    ) -> bool {
        let (grid_w, grid_h) = stack.tile_grid();
        let gpu_mips = self.gpu_flag(smooth, STANDIN_FACTOR);
        let mut waiting = false;
        let mut truncated = false;
        'scan: for layer_index in 0..stack.layer_count() {
            for ty in 0..grid_h {
                for tx in 0..grid_w {
                    let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else { continue };
                    let key = TileKey {
                        document_id: meta.document_id,
                        layer_id: meta.layer_id,
                        tile_index: meta.tile_index,
                        mip_factor: STANDIN_FACTOR,
                        smooth,
                        gpu_mips,
                    };
                    if self.textures.get(&key).is_some_and(|entry| entry.revision == meta.revision) {
                        continue;
                    }
                    if self.inflight.get(&key) == Some(&meta.revision) {
                        wanted.insert(key, meta.revision);
                        waiting = true;
                        continue;
                    }
                    if out.len() >= STANDIN_BATCH || self.standins.len() + out.len() >= MAX_STANDINS {
                        truncated = out.len() >= STANDIN_BATCH;
                        break 'scan;
                    }
                    wanted.insert(key, meta.revision);
                    out.push(Want { layer_index, tx, ty, key, revision: meta.revision });
                }
            }
        }
        let busy = waiting || truncated || !out.is_empty();
        if !busy {
            // Complete (or the cap was reached): nothing more to do until the document changes.
            self.standin_scan = Some(scan_stamp);
        }
        busy
    }

    /// Replace the worker's queue: keep the jobs still wanted (urgent ones first), drop the rest,
    /// add the new ones.
    fn submit(&mut self, shared: &WorkerShared, urgent: Vec<Job>, mut background: Vec<Job>, wanted: &HashMap<TileKey, u64>) {
        let mut queue = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut kept_urgent = Vec::new();
        let mut kept_background = Vec::new();
        for job in queue.drain(..) {
            if wanted.get(&job.key) == Some(&job.revision) {
                if self.required_keys.contains(&job.key) {
                    kept_urgent.push(job);
                } else {
                    kept_background.push(job);
                }
            } else if self.inflight.get(&job.key) == Some(&job.revision) {
                self.inflight.remove(&job.key);
            }
        }
        let room = MAX_QUEUED_JOBS.saturating_sub(kept_urgent.len() + urgent.len() + kept_background.len());
        background.truncate(room);
        for job in urgent.iter().chain(background.iter()) {
            self.inflight.insert(job.key, job.revision);
        }
        queue.extend(kept_urgent);
        queue.extend(urgent);
        queue.extend(kept_background);
        queue.extend(background);
        drop(queue);
        shared.wake.notify_one();
    }

    /// Prepare all visible tiles for the upcoming draw. Returns false only if the visible set
    /// exceeds the byte budget even after mip selection; the caller then uses its cached viewport
    /// compositor. Texture bytes stay within a 1,024-full-tile payload budget and the scene keeps
    /// a separate maximum of 8,192 visible tile nodes.
    ///
    /// Besides the tiles in view (`tx0..=tx1`, `ty0..=ty1`) this schedules, in the background,
    /// a ring of `ring` tiles around them and, if `prefetch_mip` is not 0, that neighbouring mip
    /// level for the tiles in view.
    pub(crate) fn prepare_visible_tiles(
        &mut self,
        stack: &mut LayerStack,
        tx0: i32,
        ty0: i32,
        tx1: i32,
        ty1: i32,
        mip_factor: u8,
        smooth: bool,
        ring: i32,
        prefetch_mip: u8,
    ) -> bool {
        self.tick = self.tick.wrapping_add(1);
        self.try_start_gpu();
        self.drain_finished();
        // (Before the early return below: a GPU stroke changes pixels the document's stamps do
        // not know about yet.)
        if mip_factor.is_power_of_two() && mip_factor <= 16 {
            self.reduce_painted(stack.document_id(), mip_factor, smooth);
        }
        let mip_factor = if mip_factor.is_power_of_two() && mip_factor <= 16 { mip_factor } else { 1 };
        let prefetch_mip = if prefetch_mip != mip_factor && prefetch_mip.is_power_of_two() && prefetch_mip <= 16 {
            prefetch_mip
        } else {
            0
        };
        let ring = ring.clamp(0, 8);
        self.gpu_ok = smooth && crate::gpu_mip::supports_lanczos3();
        let gpu_mips = self.gpu_flag(smooth, mip_factor);
        self.update_residency(stack, smooth);
        let signature = VisibleSignature {
            document_id: stack.document_id(),
            composite_stamp: stack.composite_stamp(),
            tx0,
            ty0,
            tx1,
            ty1,
            ring,
            prefetch: prefetch_mip,
            mip_factor,
            smooth,
            gpu_mips,
        };
        let view_signature = ViewSignature {
            document_id: stack.document_id(),
            structure_stamp: stack.render_structure_stamp(),
            tx0,
            ty0,
            tx1,
            ty1,
            mip_factor,
            smooth,
            gpu_mips,
        };
        // Trim when the view changes, and also when many pictures were added since the last
        // trim (painting a lot without moving the view used to let them pile up for good).
        let view_moved = self.view_signature != Some(view_signature);
        let prune_view_cache = view_moved || self.textures.len() > self.trimmed_len + TRIM_EVERY;
        if self.signature == Some(signature) {
            return self.tile_mode;
        }
        self.mip_factor = mip_factor;
        self.smooth = smooth;
        self.gpu_mips = gpu_mips;

        let side = doc::BUF as usize / mip_factor as usize;
        let bytes_per_tile = side.saturating_mul(side).saturating_mul(4);
        // (The node limit is GSK's: the GPU compositor draws any number of tiles in a few calls.)
        let max_visible_tiles = if self.gpu.is_some() {
            GPU_VISIBLE_BYTES / bytes_per_tile.max(1)
        } else {
            (MAX_TILE_CACHE_BYTES / bytes_per_tile.max(1)).min(MAX_VISIBLE_TILE_NODES)
        };

        let (grid_w, grid_h) = stack.tile_grid();
        let has_view = tx0 <= tx1 && ty0 <= ty1;
        let (rx0, ry0, rx1, ry1) = if has_view {
            ((tx0 - ring).max(0), (ty0 - ring).max(0), (tx1 + ring).min(grid_w - 1), (ty1 + ring).min(grid_h - 1))
        } else {
            (tx0, ty0, tx1, ty1)
        };
        let ahead_gpu = prefetch_mip != 0 && self.gpu_flag(smooth, prefetch_mip);

        let mut visible = prune_view_cache.then(HashSet::default);
        // Everything that should exist eventually (so queued work that is still wanted stays).
        let mut wanted: HashMap<TileKey, u64> = HashMap::default();
        // In-view tiles that are drawn from another level (or not at all) until theirs is built.
        let mut required_set: HashSet<TileKey> = HashSet::default();
        let mut refresh: Vec<Want> = Vec::new(); // edited, in view: must follow the pen
        let mut cold: Vec<Want> = Vec::new(); // in view, nothing at all to show
        let mut urgent_wants: Vec<Want> = Vec::new(); // in view, shown from another level meanwhile
        let mut background_wants: Vec<Want> = Vec::new(); // ring and neighbouring level
        let mut visible_count = 0usize;

        for layer_index in 0..stack.layer_count() {
            for ty in ry0..=ry1 {
                for tx in rx0..=rx1 {
                    let in_view = (tx0..=tx1).contains(&tx) && (ty0..=ty1).contains(&ty);
                    let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else { continue };
                    let key = TileKey {
                        document_id: meta.document_id,
                        layer_id: meta.layer_id,
                        tile_index: meta.tile_index,
                        mip_factor,
                        smooth,
                        gpu_mips,
                    };
                    if in_view {
                        visible_count += 1;
                        if visible_count > max_visible_tiles {
                            // The cause of "canvas draw on CPU" hitches on huge canvases: logged once.
                            if crate::log::enabled() {
                                let needed = stack.layer_count()
                                    * (tx1 - tx0 + 1).max(0) as usize
                                    * (ty1 - ty0 + 1).max(0) as usize;
                                crate::log::note(format!(
                                    "tile view over its node limit (needs {needed}, limit {max_visible_tiles} tiles at 1/{mip_factor} scale, {} layers): canvas drawing falls back to the slower path",
                                    stack.layer_count()
                                ));
                            }
                            self.textures.clear();
                            self.prepared.clear();
                            self.standins.clear();
                            self.standin_scan = None;
                            self.standin_busy = false;
                            self.reset_async();
                            self.signature = Some(signature);
                            self.view_signature = Some(view_signature);
                            self.tile_mode = false;
                            return false;
                        }
                    }
                    if let Some(keys) = visible.as_mut() {
                        keys.insert(key); // the ring is kept too: it is about to scroll in
                    }
                    let want = Want { layer_index, tx, ty, key, revision: meta.revision };
                    let texture_revision = self.textures.get(&key).map(|entry| entry.revision);
                    // Was this level's picture of the tile on screen a moment ago? Only then is it
                    // "the previous picture" a deferred refresh may keep showing. A picture this
                    // level kept from an earlier visit can be many edits old (from before an
                    // effect, or an earlier preview of it): shown next to current tiles it put
                    // old content back on the canvas, as if the picture repeated.
                    let on_screen = self.textures.get(&key).is_some_and(|entry| entry.used >= self.walk_tick);
                    let ready = texture_revision == Some(meta.revision)
                        || self.prepared.get(&key).is_some_and(|entry| entry.revision == meta.revision);
                    if !ready {
                        if !in_view {
                            // Out of view: built (or brought up to date) in the background, so
                            // a pan or zoom finds current pictures instead of old ones.
                            wanted.insert(key, meta.revision);
                            background_wants.push(want);
                        } else if texture_revision.is_some() && on_screen {
                            refresh.push(want);
                        } else if self.has_fallback(&key, meta.revision) {
                            wanted.insert(key, meta.revision);
                            required_set.insert(key);
                            urgent_wants.push(want);
                        } else {
                            cold.push(want);
                        }
                    }

                    if in_view && prefetch_mip != 0 {
                        let ahead = TileKey { mip_factor: prefetch_mip, gpu_mips: ahead_gpu, ..key };
                        let have = self.textures.get(&ahead).is_some_and(|entry| entry.revision == meta.revision)
                            || self.prepared.get(&ahead).is_some_and(|entry| entry.revision == meta.revision);
                        if let Some(keys) = visible.as_mut() {
                            keys.insert(ahead);
                        }
                        if !have {
                            wanted.insert(ahead, meta.revision);
                            background_wants.push(Want { key: ahead, ..want });
                        }
                    }
                }
            }
        }

        // Keep what is in or next to the view; trim everything else to the retained budgets.
        if let Some(mut protected) = visible {
            // The resident copies a GPU stroke paints into are the only up-to-date picture of
            // those tiles until its readbacks land: never evicted meanwhile.
            for &(layer_id, tile_index) in &self.ahead.tiles {
                protected.insert(TileKey { document_id: stack.document_id(), layer_id, tile_index, mip_factor: 1, smooth, gpu_mips: false });
            }
            // (The stand-ins are never evicted: `trim_lru` exempts their level.)
            // Under full residency the document's full-resolution copies are never evicted either.
            let retained = if self.gpu.is_some() { GPU_RETAINED_BYTES } else { RETAINED_TEXTURE_BYTES };
            let (resident, document_id) = (self.residency.on, stack.document_id());
            let keep = |key: &TileKey| resident && key.mip_factor == 1 && key.smooth == smooth && key.document_id == document_id;
            trim_lru(&mut self.textures, &protected, retained, |entry| entry.used, keep);
            trim_lru(&mut self.prepared, &protected, RETAINED_PREPARED_BYTES, |entry| entry.used, |_| false);
        }
        self.view_signature = Some(view_signature);
        if prune_view_cache {
            self.trimmed_len = self.textures.len();
        }

        // Prefetching only runs once the content has held still for a pass. If it was held back,
        // look again on the next draw (the signature is dropped at the end of this pass).
        let quiet = self.last_stamp == Some(signature.composite_stamp);
        self.last_stamp = Some(signature.composite_stamp);
        // The stand-ins of the whole document (not only the view and its ring) are built in the
        // same quiet moments: they are what a tile falls back on when the zoom outruns its level.
        let scan_stamp = (signature.composite_stamp, stack.render_structure_stamp(), smooth);
        let standins_stale = !self.worker.failed && self.standin_scan != Some(scan_stamp);
        let mut standin_wants: Vec<Want> = Vec::new();
        let mut standins_busy = false;
        if quiet && standins_stale {
            standins_busy = self.collect_standins(stack, smooth, scan_stamp, &mut wanted, &mut standin_wants);
        }
        let deferred = !quiet && (!background_wants.is_empty() || standins_stale);
        if !quiet {
            background_wants.clear();
        }
        if !standin_wants.is_empty() {
            // Cheap and valuable: ahead of the ring and the neighbouring level.
            standin_wants.append(&mut background_wants);
            background_wants = standin_wants;
        }

        // Full residency: a zoomed-out picture wanted of a tile whose full-resolution copy is
        // resident and current is reduced from it on the GPU right now (up to a cap per pass),
        // never by the worker. Quiet passes fill in the rest of the residency.
        let mut resident_waiting: Vec<TileKey> = Vec::new();
        let mut resident_busy = false;
        if self.residency.on {
            // The fill only uses idle passes: content settled, the view holding still and nothing
            // else built this pass or waited for from the worker. (Filling during a zoom right after opening, or between the
            // previews of an effect, cost those frames more than it later saved them.)
            self.residency.still = if quiet { self.residency.still.saturating_add(1) } else { 0 };
            let idle = !view_moved && refresh.is_empty() && cold.is_empty() && urgent_wants.is_empty() && self.required_keys.is_empty();
            if self.residency.still >= RESIDENT_SETTLE_PASSES && idle {
                resident_busy |= !self.fill_residency(stack, smooth, (tx0, ty0, tx1, ty1), RESIDENT_FILL_US);
            } else {
                // (Not filled for this content yet: look again next pass, once it is idle.)
                let stamp = (stack.document_id(), signature.composite_stamp, stack.render_structure_stamp(), smooth);
                resident_busy |= self.residency.complete != Some(stamp);
            }
            let (mut in_view, rest) = self.split_resident(std::mem::take(&mut cold));
            cold = rest;
            let (urgent_now, rest) = self.split_resident(std::mem::take(&mut urgent_wants));
            urgent_wants = rest;
            in_view.extend(urgent_now);
            // Ahead work for tiles not resident yet is left to the fill, which reaches them soon
            // (the worker would build pictures the GPU is about to make anyway), except stand-ins
            // until the fill is complete: zooming out before then must find them, or tiles show
            // nothing. (Sending all of it to the worker meanwhile cost a zoom right after opening
            // a big drawing 5% of its frames on time.)
            let (ahead_now, rest) = self.split_resident(std::mem::take(&mut background_wants));
            let filled = self.residency.complete
                == Some((stack.document_id(), signature.composite_stamp, stack.render_structure_stamp(), smooth));
            if !filled {
                background_wants = rest.into_iter().filter(|want| want.key.mip_factor == STANDIN_FACTOR).collect();
            }
            let (view_cap, ahead_cap) = if smooth { RESIDENT_REDUCE_SMOOTH } else { RESIDENT_REDUCE_HARD };
            resident_waiting = self.reduce_from_resident(in_view, view_cap).into_iter().map(|want| want.key).collect();
            resident_busy |= !resident_waiting.is_empty();
            resident_busy |= !self.reduce_from_resident(ahead_now, ahead_cap).is_empty();
            // (Stand-ins made here never come back from the worker, which is what would drop the
            // signature for the next scan: drop it now, while any remain.)
            resident_busy |= standins_busy;
        }

        // Work that cannot wait: tiles edited in view, and tiles with nothing to show (up to a
        // few; a big cold set is left to the worker and fills in as it lands).
        // The GPU canvas builds a missing tile with one upload (and a GPU reduction): it can
        // afford more of them per frame than the GSK path, and every one built now is a hole
        // (a layer showing what is under it) that never appears.
        let sync_cold = if self.gpu.is_some() { GPU_SYNC_COLD_TILES } else { SYNC_COLD_TILES };
        let need_async = !urgent_wants.is_empty()
            || cold.len() > sync_cold
            || !background_wants.is_empty()
            || refresh.len() > REFRESH_SYNC_TILES;
        let shared = if need_async { self.worker.shared() } else { self.worker.shared.clone() };
        let mut sync_jobs: Vec<Job> = Vec::new();
        // Edited tiles follow the pen right away, up to a budget: a brush touches a handful per
        // frame. An edit of a whole layer (fill, invert, undo of a transform) touches every tile
        // in view at once; building them all in one frame froze a 16k view for half a second.
        // The rest go to the worker and keep their previous picture until theirs arrives.
        self.mass_edit = refresh.len() > REFRESH_SYNC_TILES;
        let mut deferred_refresh: Vec<Want> = Vec::new();
        for (index, want) in refresh.iter().enumerate() {
            if index >= REFRESH_SYNC_TILES {
                deferred_refresh.push(*want);
                continue;
            }
            if let Some(job) = self.make_job(stack, want, true) {
                sync_jobs.push(job);
            }
        }
        for want in deferred_refresh {
            wanted.insert(want.key, want.revision);
            required_set.insert(want.key);
            self.stale_ok.insert(want.key);
            urgent_wants.push(want);
        }
        for (index, want) in cold.iter().enumerate() {
            if index < sync_cold || shared.is_none() {
                if let Some(job) = self.make_job(stack, want, false) {
                    sync_jobs.push(job);
                }
            } else {
                wanted.insert(want.key, want.revision);
                required_set.insert(want.key);
                urgent_wants.push(*want);
            }
        }

        match shared {
            Some(shared) => {
                let mut urgent_jobs = Vec::new();
                for want in &urgent_wants {
                    if self.inflight.get(&want.key) != Some(&want.revision) {
                        if let Some(job) = self.make_job(stack, want, false) {
                            urgent_jobs.push(job);
                        }
                    }
                }
                let mut background_jobs = Vec::new();
                for want in &background_wants {
                    if background_jobs.len() >= MAX_QUEUED_JOBS {
                        break;
                    }
                    if self.inflight.get(&want.key) != Some(&want.revision) {
                        if let Some(job) = self.make_job(stack, want, false) {
                            background_jobs.push(job);
                        }
                    }
                }
                self.required_keys = required_set;
                self.standin_busy = standins_busy;
                self.submit(&shared, urgent_jobs, background_jobs, &wanted);
                let inflight = &self.inflight;
                self.required_keys.retain(|key| inflight.contains_key(key));
            }
            None => {
                // No worker: everything that is needed is built here, as it always was.
                for want in &urgent_wants {
                    if let Some(job) = self.make_job(stack, want, false) {
                        sync_jobs.push(job);
                    }
                }
                self.required_keys.clear();
                self.inflight.clear();
                self.standin_busy = false;
            }
        }
        self.build_sync(sync_jobs);
        // (Resident tiles over this pass's cap: drawn from another level until the next pass.)
        self.required_keys.extend(resident_waiting);
        self.residency_busy = resident_busy;

        self.signature = if deferred || resident_busy { None } else { Some(signature) };
        self.tile_mode = true;
        true
    }

    /// Retrieve the texture for a visible tile. Its own level is used once built; until then the
    /// closest other level holding the same pixels stands in, so there is never a hole or an old
    /// picture. All GTK texture resources remain owned by this renderer.
    pub(crate) fn tile_texture(
        &mut self,
        stack: &LayerStack,
        layer_index: usize,
        tx: i32,
        ty: i32,
    ) -> Option<TileTex> {
        if self.walk_tick != self.tick {
            // The first tile of a frame that is drawn tile by tile.
            self.prev_walk_tick = self.walk_tick;
            self.walk_tick = self.tick;
        }
        // Check the cheap identity/revision metadata before asking the document for its Arc.
        // A cache hit is the common case during pointer motion and repeated draws; cloning the
        // pixel Arc here would add refcount traffic for every visible tile on every frame.
        let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else {
            return self.ahead_texture(stack, layer_index, tx, ty);
        };
        let key = TileKey {
            document_id: meta.document_id,
            layer_id: meta.layer_id,
            tile_index: meta.tile_index,
            mip_factor: self.mip_factor.max(1),
            smooth: self.smooth,
            gpu_mips: self.gpu_mips,
        };
        let ahead = self.is_ahead(&key);
        if let Some(entry) = self.textures.get_mut(&key) {
            // (An ahead tile's picture is newer than the document's revision says.)
            if entry.revision == meta.revision || ahead {
                entry.used = self.tick;
                let texture = entry.texture.clone();
                if !self.stale_ok.is_empty() {
                    self.stale_ok.remove(&key); // (current again)
                }
                return Some(texture);
            }
        }
        if ahead {
            // Never a picture built from the document's older pixels: the resident copy stands in.
            return self.ahead_texture(stack, layer_index, tx, ty);
        }
        if self.prepared.get(&key).is_some_and(|entry| entry.revision == meta.revision) {
            let prepared = self.prepared.remove(&key)?;
            let old = self.textures.remove(&key);
            self.stale_ok.remove(&key);
            return self.build_texture(key, &meta, tx, ty, prepared, old);
        }
        if let Some(fallback) = self.fallback_texture(&key, meta.revision) {
            return Some(fallback);
        }
        // A deferred refresh: the previous picture until the new one arrives, as long as it is
        // the picture that was on screen (it stays so while it is drawn every frame). One kept
        // from an earlier visit to this level may be many edits old: never shown.
        if self.stale_ok.contains(&key) {
            let (tick, shown) = (self.tick, self.prev_walk_tick);
            if let Some(entry) = self.textures.get_mut(&key).filter(|entry| entry.used >= shown) {
                entry.used = tick;
                return Some(entry.texture.clone());
            }
            self.stale_ok.remove(&key);
        }
        None
    }

    /// A tile a GPU stroke is painting (possibly one the document does not have yet): its
    /// picture at the shown level if reduced, else its resident full-resolution copy.
    fn ahead_texture(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileTex> {
        if self.ahead.tiles.is_empty() {
            return None;
        }
        let layer_id = stack.layer_id(layer_index)?;
        let (tw, _) = stack.tile_grid();
        let tile_index = (ty * tw + tx) as usize;
        if !self.ahead.tiles.contains(&(layer_id, tile_index)) {
            return None;
        }
        let key = TileKey {
            document_id: stack.document_id(),
            layer_id,
            tile_index,
            mip_factor: self.mip_factor.max(1),
            smooth: self.smooth,
            gpu_mips: self.gpu_mips,
        };
        let key0 = TileKey { mip_factor: 1, gpu_mips: false, ..key };
        for key in [key, key0] {
            if let Some(entry) = self.textures.get_mut(&key) {
                entry.used = self.tick;
                return Some(entry.texture.clone());
            }
        }
        None
    }

    fn build_texture(
        &mut self,
        key: TileKey,
        meta: &TileRenderMetadata,
        tx: i32,
        ty: i32,
        prepared: PreparedTile,
        old: Option<CachedTexture>,
    ) -> Option<TileTex> {
        let side = doc::BUF / key.mip_factor as i32;
        let on_border = tx == 0 || ty == 0 || tx == meta.tile_grid.0 - 1 || ty == meta.tile_grid.1 - 1;
        // The damage is only trusted if this texture's pixels were the last ones built from the
        // tile: any other consumer of the document's damage (another level) makes it incomplete.
        // Border tiles are uploaded whole because edge-clamping affects their gutters.
        let patch = if on_border {
            None
        } else {
            old.as_ref()
                .filter(|old| old.serial.checked_add(1) == Some(prepared.serial))
                .and_then(|_| mip_region_bounds(prepared.damage, key.mip_factor))
        };

        let texture = if let Some(gpu) = self.gpu.as_mut() {
            // GPU canvas: the picture goes into an atlas slot; an edit patches the old slot in
            // place with just the rectangle that changed.
            let (slot, region) = match old.map(|o| o.texture) {
                Some(TileTex::Gpu(slot)) if patch.is_some() => (slot, patch),
                _ => (gpu.alloc(key.mip_factor.trailing_zeros() as u8)?, None),
            };
            gpu.upload(&slot, &prepared.bytes, region);
            TileTex::Gpu(slot)
        } else {
            let mut builder = gdk::MemoryTextureBuilder::new()
                .set_bytes(Some(&prepared.bytes))
                .set_width(side)
                .set_height(side)
                .set_stride((side * 4) as usize)
                .set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);
            // GTK 4.16 can retain the previous texture and limit redraw/upload to the region
            // that changed.
            if let (Some((x, y, width, height)), Some(TileTex::Gdk(old_texture))) = (patch, old.as_ref().map(|o| &o.texture)) {
                let region = cairo::Region::create_rectangle(&cairo::RectangleInt::new(x, y, width, height));
                builder = builder.set_update_texture(Some(old_texture)).set_update_region(Some(&region));
            }
            crate::perf::texture_upload(side as u64 * side as u64 * 4);
            TileTex::Gdk(builder.build().upcast::<gdk::Texture>())
        };
        // The revision was checked against the document's before this was called, and prepared
        // bytes are only accepted for that same revision.
        self.textures.insert(
            key,
            CachedTexture { revision: prepared.revision, serial: prepared.serial, used: self.tick, texture: texture.clone() },
        );
        Some(texture)
    }

    /// The texture of the nearest other mip level that holds this revision of the tile; finer
    /// levels first at equal distance (sharper rather than blurrier). The same tile area is
    /// covered by every level, so it is drawn into the same rectangle.
    fn fallback_texture(&mut self, key: &TileKey, revision: u64) -> Option<TileTex> {
        let target = key.mip_factor.max(1).trailing_zeros() as i32;
        for distance in 1..=MAX_MIP_EXP {
            for exp in [target - distance, target + distance] {
                if !(0..=MAX_MIP_EXP).contains(&exp) {
                    continue;
                }
                let factor = 1u8 << exp;
                let other = TileKey { mip_factor: factor, gpu_mips: self.gpu_flag(key.smooth, factor), ..*key };
                if let Some(entry) = self.textures.get_mut(&other) {
                    if entry.revision == revision {
                        entry.used = self.tick;
                        return Some(entry.texture.clone());
                    }
                }
            }
        }
        None
    }
}

impl TileTextureCache {
    /// A finished coarsest-level mip as a texture (the same pixels `build_texture` would upload).
    fn standin_texture(&mut self, pixels: Vec<u32>) -> Option<TileTex> {
        let side = doc::BUF / STANDIN_FACTOR as i32;
        if let Some(gpu) = self.gpu.as_mut() {
            let slot = gpu.alloc(STANDIN_FACTOR.trailing_zeros() as u8)?;
            gpu.upload(&slot, doc::as_bytes(&pixels), None);
            return Some(TileTex::Gpu(slot));
        }
        let bytes = glib::Bytes::from_owned(OwnedTilePixels(pixels));
        Some(TileTex::Gdk(
            gdk::MemoryTexture::new(side, side, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, (side * 4) as usize)
                .upcast::<gdk::Texture>(),
        ))
    }
}

/// Convert source-buffer damage to mip-texel coordinates, rounding outward so every texel
/// whose filter footprint can include a changed source pixel is updated. None means unknown/full.
fn mip_region_bounds(damage: IRect, mip_factor: u8) -> Option<(i32, i32, i32, i32)> {
    if damage.x1 <= damage.x0 || damage.y1 <= damage.y0 {
        return None;
    }
    let factor = mip_factor.max(1) as i32;
    let side = doc::BUF / factor;
    let support = if factor > 1 { 3 * factor } else { 0 };
    let x0 = damage.x0.saturating_sub(support).div_euclid(factor).clamp(0, side);
    let y0 = damage.y0.saturating_sub(support).div_euclid(factor).clamp(0, side);
    let x1 = damage.x1.saturating_add(support).saturating_add(factor - 1).div_euclid(factor).clamp(0, side);
    let y1 = damage.y1.saturating_add(support).saturating_add(factor - 1).div_euclid(factor).clamp(0, side);
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
}

/// Prepare renderer-owned pixels from a tile's full-resolution picture (see `Job::picture`):
/// as it is at full resolution, otherwise reduced to a mip image before its bytes reach GDK.
fn prepare_tile_pixels(picture: Vec<u32>, factor: usize, smooth: bool) -> Vec<u32> {
    if factor == 1 {
        return picture;
    }
    downsample_tile(&picture, doc::BUF as usize, factor, smooth)
}

/// Lanczos3 reconstruction weights for one reduced texel. The picture's border of neighbour
/// pixels supplies the complete support on every visible tile edge; clamping here only affects
/// hidden gutter texels.
fn lanczos_weights(dst: usize, source_side: usize, factor: usize) -> Vec<(usize, f32)> {
    let scale = factor as f32;
    let centre = (dst as f32 + 0.5) * scale - 0.5;
    let radius = 3.0 * scale;
    let first = (centre - radius).floor() as isize;
    let last = (centre + radius).ceil() as isize;
    let mut weights = Vec::with_capacity((factor * 6 + 2).min(source_side + 1));
    let mut total = 0.0f32;
    for sample in first..=last {
        let x = (sample as f32 - centre) / scale;
        if x.abs() >= 3.0 {
            continue;
        }
        let sinc = |v: f32| {
            if v.abs() < 1e-6 { 1.0 } else {
                let p = std::f32::consts::PI * v;
                p.sin() / p
            }
        };
        let weight = sinc(x) * sinc(x / 3.0);
        let source = sample.clamp(0, source_side as isize - 1) as usize;
        weights.push((source, weight));
        total += weight;
    }
    if total.abs() > 1e-6 {
        for (_, weight) in &mut weights {
            *weight /= total;
        }
    }
    weights
}

fn pack_premultiplied(rgba: [f32; 4]) -> u32 {
    let channel = |value: f32| value.round().clamp(0.0, 255.0) as u8;
    let a = channel(rgba[3]);
    let r = channel(rgba[0]).min(a);
    let g = channel(rgba[1]).min(a);
    let b = channel(rgba[2]).min(a);
    u32::from_ne_bytes([r, g, b, a])
}

/// Downsample premultiplied RGBA words. Smooth mode uses a separable Lanczos3 windowed-sinc
/// filter; the GPU compute path uses the same kernel by default. Nearest remains available for
/// deliberately hard pixel previews and as a diagnostic fallback.
pub(crate) fn downsample_tile(source: &[u32], side: usize, factor: usize, smooth: bool) -> Vec<u32> {
    debug_assert!(factor > 1 && side % factor == 0);
    debug_assert_eq!(source.len(), side * side);
    let out_side = side / factor;
    let mut out = vec![0u32; out_side * out_side];
    if !smooth {
        let centre = factor / 2;
        for y in 0..out_side {
            for x in 0..out_side {
                out[y * out_side + x] = source[(y * factor + centre) * side + x * factor + centre];
            }
        }
        return out;
    }

    let weights: Vec<Vec<(usize, f32)>> = (0..out_side)
        .map(|i| lanczos_weights(i, side, factor))
        .collect();
    let mut horizontal = vec![[0.0f32; 4]; side * out_side];
    for y in 0..side {
        for x in 0..out_side {
            let mut sum = [0.0f32; 4];
            for &(sx, weight) in &weights[x] {
                let rgba = source[y * side + sx].to_ne_bytes();
                for c in 0..4 {
                    sum[c] += rgba[c] as f32 * weight;
                }
            }
            horizontal[y * out_side + x] = sum;
        }
    }
    for y in 0..out_side {
        for x in 0..out_side {
            let mut sum = [0.0f32; 4];
            for &(sy, weight) in &weights[y] {
                let rgba = horizontal[sy * out_side + x];
                for c in 0..4 {
                    sum[c] += rgba[c] * weight;
                }
            }
            out[y * out_side + x] = pack_premultiplied(sum);
        }
    }
    out
}

/// Outside-canvas storage is transparent, but the texture repeats the nearest real edge pixel
/// so fractional sampling cannot expose a bright/dark fringe around the canvas boundary.
fn clamp_outside(buf: &mut [u32], tx: i32, ty: i32, tw: i32, th: i32, cw: i32, ch: i32) {
    let (b, g) = (doc::BUF as usize, doc::GUTTER as usize);
    let x_lo = if tx == 0 { g } else { 0 };
    let x_hi = if tx == tw - 1 { g + (cw - tx * doc::TILE).clamp(1, doc::TILE) as usize } else { b };
    let y_lo = if ty == 0 { g } else { 0 };
    let y_hi = if ty == th - 1 { g + (ch - ty * doc::TILE).clamp(1, doc::TILE) as usize } else { b };
    for y in 0..b {
        let row = &mut buf[y * b..(y + 1) * b];
        let (first, last) = (row[x_lo], row[x_hi - 1]);
        row[..x_lo].fill(first);
        row[x_hi..].fill(last);
    }
    for y in 0..y_lo {
        buf.copy_within(y_lo * b..(y_lo + 1) * b, y * b);
    }
    for y in y_hi..b {
        buf.copy_within((y_hi - 1) * b..y_hi * b, y * b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_the_canvas_repeats_the_edge_pixels() {
        let at = |x: i32, y: i32| (y * doc::BUF + x) as usize;
        // Canvas 300 x 260 = 2 x 2 tiles; tile (1,1) holds canvas x 256..300 and y 256..260.
        let (rx, ry) = (doc::GUTTER + 44, doc::GUTTER + 4);
        let mut b = vec![0u32; (doc::BUF * doc::BUF) as usize];
        for y in 0..ry {
            for x in 0..rx {
                b[at(x, y)] = 1 + (y * 1000 + x) as u32;
            }
        }
        clamp_outside(&mut b, 1, 1, 2, 2, 300, 260);
        assert_eq!(b[at(rx, 5)], b[at(rx - 1, 5)]);
        assert_eq!(b[at(doc::BUF - 1, 5)], b[at(rx - 1, 5)]);
        assert_eq!(b[at(7, ry)], b[at(7, ry - 1)]);
        assert_eq!(b[at(7, doc::BUF - 1)], b[at(7, ry - 1)]);
        assert_eq!(b[at(doc::BUF - 1, doc::BUF - 1)], b[at(rx - 1, ry - 1)]);
        assert_eq!(b[at(0, 0)], 1);
        assert_eq!(b[at(3, 3)], 1 + (3 * 1000 + 3) as u32);

        let mut t = vec![0u32; (doc::BUF * doc::BUF) as usize];
        for y in doc::GUTTER..doc::BUF {
            for x in doc::GUTTER..doc::BUF {
                t[at(x, y)] = 1 + (y * 1000 + x) as u32;
            }
        }
        let keep = t[at(doc::BUF - 1, doc::BUF - 1)];
        clamp_outside(&mut t, 0, 0, 2, 2, 300, 260);
        assert_eq!(t[at(0, 40)], t[at(doc::GUTTER, 40)]);
        assert_eq!(t[at(40, 0)], t[at(40, doc::GUTTER)]);
        assert_eq!(t[at(0, 0)], t[at(doc::GUTTER, doc::GUTTER)]);
        assert_eq!(t[at(doc::BUF - 1, doc::BUF - 1)], keep);
    }

    #[test]
    fn mip_factor_tracks_device_pixel_scale_in_power_of_two_steps() {
        assert_eq!(texture_mip_factor(1.0, 1.0), 1);
        assert_eq!(texture_mip_factor(0.5, 1.0), 2);
        assert_eq!(texture_mip_factor(0.25, 1.0), 4);
        assert_eq!(texture_mip_factor(0.125, 1.0), 8);
        assert_eq!(texture_mip_factor(0.25, 2.0), 2);
        assert_eq!(texture_mip_factor(0.01, 1.0), 16);
    }

    #[test]
    fn mip_damage_rounds_outward_to_cover_filter_footprints() {
        let damage = IRect { x0: 3, y0: 5, x1: 9, y1: 10 };
        assert_eq!(mip_region_bounds(damage, 4), Some((0, 0, 6, 6)));
        assert_eq!(mip_region_bounds(IRect::EMPTY, 4), None);
        assert_eq!(mip_region_bounds(IRect { x0: 383, y0: 383, x1: 384, y1: 384 }, 16), Some((20, 20, 4, 4)));
    }

    #[test]
    fn lanczos3_mip_preserves_constant_premultiplied_colours() {
        let colour = u32::from_ne_bytes([48, 32, 16, 128]);
        let source = vec![colour; 16 * 16];
        let reduced = downsample_tile(&source, 16, 2, true);
        assert!(reduced.iter().all(|&pixel| pixel == colour));
        assert!(reduced.iter().all(|&pixel| {
            let [r, g, b, a] = pixel.to_ne_bytes();
            r <= a && g <= a && b <= a
        }));
    }

    #[test]
    fn hard_mip_uses_the_centre_sample_without_blending() {
        let source = vec![
            u32::from_ne_bytes([1, 2, 3, 4]),
            u32::from_ne_bytes([5, 6, 7, 8]),
            u32::from_ne_bytes([9, 10, 11, 12]),
            u32::from_ne_bytes([13, 14, 15, 16]),
        ];
        let reduced = downsample_tile(&source, 2, 2, false);
        assert_eq!(reduced, vec![source[3]]);
    }

    #[test]
    fn prefetch_targets_the_level_the_zoom_is_heading_for() {
        // Going out, late in the octave: the next coarser level.
        assert_eq!(prefetch_mip_factor(0.55, 1.0), Some(2));
        assert_eq!(prefetch_mip_factor(0.3, 1.0), Some(4));
        // Going in, early in the octave: the next finer level.
        assert_eq!(prefetch_mip_factor(0.45, 1.0), Some(1));
        assert_eq!(prefetch_mip_factor(0.2, 1.0), Some(2));
        // Mid-octave, at or above 1:1, and far beyond the coarsest level: nothing to cross.
        assert_eq!(prefetch_mip_factor(0.7, 1.0), None);
        assert_eq!(prefetch_mip_factor(1.5, 1.0), None);
        assert_eq!(prefetch_mip_factor(0.01, 1.0), None);
        // It never changes the level that is shown.
        assert_eq!(texture_mip_factor(0.55, 1.0), 1);
        assert_eq!(texture_mip_factor(0.3, 1.0), 2);
    }

    #[test]
    fn prefetch_ring_grows_as_tiles_shrink_on_screen() {
        assert_eq!(prefetch_ring(1.0, 1.0), 1);
        assert_eq!(prefetch_ring(0.25, 1.0), 4);
        assert_eq!(prefetch_ring(0.01, 1.0), 4);
    }

    #[test]
    fn eviction_keeps_protected_and_recent_entries() {
        let key = |i: usize| TileKey { document_id: 1, layer_id: 1, tile_index: i, mip_factor: 8, smooth: true, gpu_mips: false };
        let standin = TileKey { mip_factor: STANDIN_FACTOR, ..key(99) };
        let mut map: HashMap<TileKey, u64> = HashMap::default();
        for i in 0..4 {
            map.insert(key(i), i as u64); // used stamp = index: 0 is the oldest
        }
        map.insert(standin, 0); // the oldest of all, but a stand-in
        let protected: HashSet<TileKey> = [key(0)].into_iter().collect();
        // Room for two unprotected entries, trimmed with headroom (to 85%: 1.7 entries): of 1, 2
        // and 3 the two oldest go and the newest stays; 0 is protected.
        trim_lru(&mut map, &protected, key_bytes(&key(0)) * 2, |used| *used, |_| false);
        assert!(map.contains_key(&key(0)));
        assert!(!map.contains_key(&key(1)) && !map.contains_key(&key(2)));
        assert!(map.contains_key(&key(3)));
        assert!(map.contains_key(&standin));
        // Under budget: nothing is touched.
        let before = map.len();
        trim_lru(&mut map, &protected, key_bytes(&key(0)) * 2, |used| *used, |_| false);
        assert_eq!(map.len(), before);
    }

    // ---- the cache end to end, on the GPU canvas ------------------------------------------

    /// A tile cache drawing into a GPU canvas, or None where this machine has none (skips).
    fn gpu_cache() -> Option<(TileTextureCache, std::sync::MutexGuard<'static, ()>)> {
        let (canvas, guard) = crate::gpu_canvas::tests::test_canvas()?;
        let mut cache = TileTextureCache::default();
        cache.gpu = Some(canvas);
        cache.gpu_tried = true;
        Some((cache, guard))
    }

    /// A busy document: every pixel different, alpha over its whole range, a second layer that
    /// covers only part of the canvas (so some tiles are missing).
    fn busy_stack(w: i32, h: i32, seed: u32) -> LayerStack {
        let layer = |name: &str, part: bool| {
            let rgba: Vec<u8> = (0..(w * h) as u32)
                .flat_map(|i| {
                    let (x, y) = (i % w as u32, i / w as u32);
                    if part && (x > 500 || y > 400) {
                        return [0, 0, 0, 0];
                    }
                    let a = ((x * 13 + y * 7 + seed) % 256) as u8;
                    let c = |k: u32| (((x * k) ^ (y * (k + 2)) ^ seed) % 256) as u8;
                    [c(5).min(a), c(11).min(a), c(17).min(a), a]
                })
                .collect();
            doc::LayerData { name: name.into(), visible: true, locked: false, opacity: 1.0, pixels: doc::data_from_pixels(w, h, 4, &rgba) }
        };
        LayerStack::from_data(doc::StackData { w, h, layers: vec![layer("base", false), layer("part", true)], active: 0 })
    }

    /// Passes over the whole canvas at `factor` until nothing in view waits for its level.
    fn settle(cache: &mut TileTextureCache, stack: &mut LayerStack, factor: u8, smooth: bool) {
        let (tw, th) = stack.tile_grid();
        for _ in 0..4000 {
            cache.prepare_visible_tiles(stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
            for layer in 0..stack.layer_count() {
                for ty in 0..th {
                    for tx in 0..tw {
                        let _ = cache.tile_texture(stack, layer, tx, ty);
                    }
                }
            }
            if !cache.pending_required() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        panic!(
            "tiles never settled at 1/{factor} (smooth {smooth}): resident {} (complete {}), busy {}, required {}, stand-ins busy {}, in flight {}",
            cache.residency.on,
            cache.residency.complete.is_some(),
            cache.residency_busy,
            cache.required_keys.len(),
            cache.standin_busy,
            cache.inflight.len()
        );
    }

    /// Every tile the cache hands out is a slot of its own level whose texels are the CPU
    /// reference picture (`prepare_tile_pixels`). Hard mips and full resolution: exact. Smooth:
    /// the GPU and CPU Lanczos3 round apart by at most `SMOOTH_TOLERANCE` per channel.
    fn check(cache: &mut TileTextureCache, stack: &mut LayerStack, factor: u8, smooth: bool, what: &str) {
        const SMOOTH_TOLERANCE: u32 = 2;
        let tolerance = if smooth && factor > 1 { SMOOTH_TOLERANCE } else { 0 };
        let (tw, th) = stack.tile_grid();
        let mut tiles = 0;
        for layer in 0..stack.layer_count() {
            for ty in 0..th {
                for tx in 0..tw {
                    let Some(data) = stack.tile_render_data(layer, tx, ty) else { continue };
                    let Some(TileTex::Gpu(slot)) = cache.tile_texture(stack, layer, tx, ty) else {
                        panic!("{what}: layer {layer} tile ({tx},{ty}) has no GPU picture at 1/{factor}");
                    };
                    assert_eq!(1u8 << slot.exp(), factor, "{what}: layer {layer} tile ({tx},{ty}) shown from another level");
                    let mut picture = data.pixels.to_vec();
                    if tx == 0 || ty == 0 || tx == tw - 1 || ty == th - 1 {
                        clamp_outside(&mut picture, tx, ty, data.tile_grid.0, data.tile_grid.1, data.canvas_size.0, data.canvas_size.1);
                    }
                    let want = prepare_tile_pixels(picture, factor as usize, smooth);
                    let got = cache.gpu.as_mut().unwrap().read_slot(&slot).expect("read back");
                    let worst = want
                        .iter()
                        .zip(got.as_chunks::<4>().0)
                        .flat_map(|(w, g)| (0..4).map(move |c| (w.to_ne_bytes()[c] as i32 - g[c] as i32).unsigned_abs()))
                        .max()
                        .unwrap_or(0);
                    assert!(
                        worst <= tolerance,
                        "{what} (smooth {smooth}): layer {layer} tile ({tx},{ty}) at 1/{factor} differs from the CPU by {worst} (tolerance {tolerance})"
                    );
                    tiles += 1;
                }
            }
        }
        assert!(tiles > 0, "{what}: nothing was checked");
    }

    /// A GPU stroke's output: `colour` over every pixel of `rect` (one chunk, full spans).
    fn brush_output(rect: IRect, colour: u32) -> crate::brush::gpu_ink::BrushOutput {
        let context = crate::gpu::shared_context().expect("a GPU");
        let (w, h) = (rect.x1 - rect.x0, rect.y1 - rect.y0);
        let mut words = vec![colour; (w * h) as usize];
        let span_word = words.len() as u32;
        for _ in 0..h {
            words.extend([!0u32, w as u32]);
        }
        let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test brush output"),
            size: (words.len() * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        context.queue.write_buffer(&buffer, 0, doc::as_bytes(&words));
        crate::brush::gpu_ink::BrushOutput {
            buffer,
            chunks: vec![crate::brush::gpu_ink::OutputChunk { rect, painted_word: 0, span_word, span_x0: rect.x0 }],
        }
    }

    /// A GPU stroke as the canvas runs one: results into the resident tiles first, a pass at the
    /// view's level, then the readback lands in the document, the ahead tiles are verified, the
    /// stroke ends and the view settles.
    fn gpu_stroke(cache: &mut TileTextureCache, stack: &mut LayerStack, factor: u8, smooth: bool, rect: IRect, what: &str) {
        let colour = u32::from_ne_bytes([200, 40, 90, 255]);
        let (tw, th) = stack.tile_grid();
        let active = stack.active_index();
        cache.gpu_apply_brush(stack, active, vec![brush_output(rect, colour)], smooth);
        cache.prepare_visible_tiles(stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
        stack.begin_stroke();
        stack.fill_rect(rect, crate::tool::Ink::solid(colour));
        stack.end_stroke();
        cache.prepare_visible_tiles(stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
        let (compared, differing) = cache.gpu_verify_ahead(stack);
        assert!(compared > 0, "{what}: the stroke made no tile resident");
        assert_eq!(differing, 0, "{what}: resident tiles differ from the document");
        // While the stroke runs, the view's picture of a painted tile is the one reduced from
        // its resident copy: it must already be what the document now holds.
        settle(cache, stack, factor, smooth);
        check(cache, stack, factor, smooth, &format!("{what}, during the stroke"));
        cache.gpu_stroke_ended();
        settle(cache, stack, factor, smooth);
        check(cache, stack, factor, smooth, &format!("{what}, after the stroke"));
    }

    /// Every level, in both filters, through the paths that pick tile keys: first view, zooming
    /// through every level, opening another drawing, creating a blank one and painting into it
    /// with a GPU stroke at once (before any pass: the path where a reset filter once filed
    /// strokes under the wrong key), and an edit while zoomed out.
    #[test]
    fn gpu_cache_matches_the_cpu_through_open_create_and_strokes() {
        // A budget of plenty, and of 10 tiles (the busy drawings have ~40 tiles; the blank one
        // with a stroke a handful, so it is resident in both).
        for (budget_tiles, resident) in [(1u64 << 20, true), (10, false)] {
            for smooth in [false, true] {
                open_create_and_strokes(smooth, budget_tiles, resident);
            }
        }
    }

    /// Video memory that gives a residency budget of `tiles` tiles on this cache's device.
    fn vram_for(cache: &TileTextureCache, tiles: u64) -> u64 {
        let tile_bytes = cache.gpu.as_ref().map_or(0, |g| g.level0_tile_bytes());
        2 * (tiles * tile_bytes + RESIDENT_HEADROOM) + 2
    }

    fn open_create_and_strokes(smooth: bool, budget_tiles: u64, resident: bool) {
        {
            let Some((mut cache, _gtk)) = gpu_cache() else { return };
            let vram = vram_for(&cache, budget_tiles);
            cache.residency.device_local_override = Some(vram);
            let mut stack = busy_stack(1000, 900, 0);
            settle(&mut cache, &mut stack, 1, smooth);
            assert_eq!(cache.residency.on, resident, "residency with {vram} bytes of video memory");
            for factor in [1u8, 2, 4, 8, 16, 4, 1] {
                settle(&mut cache, &mut stack, factor, smooth);
                check(&mut cache, &mut stack, factor, smooth, "zooming");
            }
            // Opening another drawing.
            cache.clear();
            let mut stack = busy_stack(1100, 800, 77);
            for factor in [4u8, 1, 8] {
                settle(&mut cache, &mut stack, factor, smooth);
                check(&mut cache, &mut stack, factor, smooth, "opened");
            }
            gpu_stroke(&mut cache, &mut stack, 8, smooth, IRect { x0: 300, y0: 280, x1: 620, y1: 330 }, "opened, stroke at 1/8");
            // Creating a blank drawing and painting at once.
            cache.clear();
            let mut stack = LayerStack::new(1000, 900);
            gpu_stroke(&mut cache, &mut stack, 4, smooth, IRect { x0: 260, y0: 300, x1: 700, y1: 340 }, "created, stroke at 1/4");
            for factor in [2u8, 16, 1] {
                settle(&mut cache, &mut stack, factor, smooth);
                check(&mut cache, &mut stack, factor, smooth, "created, zooming");
            }
            // A CPU edit while zoomed out (the resident copy is patched and reduced again).
            settle(&mut cache, &mut stack, 2, smooth);
            stack.begin_stroke();
            stack.fill_rect(IRect { x0: 400, y0: 500, x1: 450, y1: 700 }, crate::tool::Ink::solid(u32::from_ne_bytes([10, 20, 30, 255])));
            stack.end_stroke();
            settle(&mut cache, &mut stack, 2, smooth);
            check(&mut cache, &mut stack, 2, smooth, "edited at 1/2");
            // The filter switched, and a stroke begins before any pass has run with it, while
            // full-resolution copies under both filters exist (the view was shown 1:1 in each).
            settle(&mut cache, &mut stack, 1, !smooth);
            settle(&mut cache, &mut stack, 1, smooth);
            gpu_stroke(&mut cache, &mut stack, 4, !smooth, IRect { x0: 300, y0: 600, x1: 640, y1: 650 }, "filter switched, stroke at once");
        }
    }

    /// The budget follows the device's video memory, leaves headroom, and does not flap.
    #[test]
    fn residency_budget_follows_device_memory() {
        let gib = 1u64 << 30;
        assert_eq!(resident_budget(16 * gib), 8 * gib - RESIDENT_HEADROOM);
        assert_eq!(resident_budget(8 * gib), 4 * gib - RESIDENT_HEADROOM);
        assert_eq!(resident_budget(2 * gib), 0, "small cards keep the tiled residency");
        assert_eq!(resident_budget(0), 0, "unknown memory: never fully resident");
        let tile = 1000u64;
        assert!(resident_fits(100, tile, 100_000, false));
        assert!(!resident_fits(101, tile, 100_000, false), "over budget: not entered");
        assert!(resident_fits(104, tile, 100_000, true), "a little over: kept");
        assert!(!resident_fits(106, tile, 100_000, true), "well over: left");
        assert!(resident_fits(0, tile, 0, false), "an empty drawing fits anything");
    }

    /// Fully resident: once filled, every zoomed-out level of every tile is built in one pass on
    /// the GPU (no worker job) and is the CPU reference picture. Over budget: the tiled path,
    /// which builds them on the worker, still gives the same pictures.
    #[test]
    fn full_residency_builds_every_level_on_the_gpu_in_one_pass() {
        for smooth in [false, true] {
            for (budget_tiles, resident) in [(1u64 << 20, true), (10, false)] {
                let Some((mut cache, _gtk)) = gpu_cache() else { return };
                cache.residency.device_local_override = Some(vram_for(&cache, budget_tiles));
                let mut stack = busy_stack(1000, 900, 5);
                // A view of one corner only: the fill must make the rest resident by itself.
                for _ in 0..4000 {
                    cache.prepare_visible_tiles(&mut stack, 0, 0, 0, 0, 1, smooth, 0, 0);
                    let _ = cache.tile_texture(&stack, 0, 0, 0);
                    if !cache.pending_required() {
                        break;
                    }
                }
                assert_eq!(cache.residency.on, resident);
                let tile_bytes = cache.gpu.as_ref().map_or(0, |g| g.level0_tile_bytes());
                assert!(tile_bytes >= crate::gpu_canvas::level0_texel_bytes(), "a resident tile costs at least its texels");
                let level0 = cache.textures.keys().filter(|key| key.mip_factor == 1).count();
                if resident {
                    assert_eq!(level0, stack.tile_count(), "every tile resident");
                } else {
                    assert!(level0 < stack.tile_count(), "over budget: not filled ({level0} of {})", stack.tile_count());
                }
                let (tw, th) = stack.tile_grid();
                for factor in [2u8, 4, 8, 16] {
                    cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
                    if resident {
                        // (Stand-ins asked for while the fill ran may still be on their way.)
                        assert!(cache.inflight.keys().all(|key| key.mip_factor == STANDIN_FACTOR && factor != STANDIN_FACTOR), "1/{factor}: nothing for the worker");
                        assert!(cache.required_keys.is_empty(), "1/{factor}: every tile at its own level at once");
                    } else {
                        settle(&mut cache, &mut stack, factor, smooth);
                    }
                    check(&mut cache, &mut stack, factor, smooth, if resident { "resident" } else { "over budget" });
                }
            }
        }
    }
}
