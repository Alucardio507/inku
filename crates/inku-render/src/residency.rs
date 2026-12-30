//! Full residency on the GPU canvas: when the whole document fits a share of video memory,
//! every layer's sources (see `sources`) live in the atlas, so no picture waits for an upload.

use super::*;

/// Full residency (GPU canvas): the whole document's full-resolution tiles are kept in the atlas,
/// so every zoom level of every tile is reduced GPU to GPU, never built on the CPU. It takes this
/// share of the device's video memory at most (most of the card: a drawing app is what the
/// card is for while it runs; the rest is the desktop's and other programs')...
pub(super) const RESIDENT_SHARE: f64 = 0.85;

/// ...less this, always left for the rest: the brush engine's resident tiles, effect previews,
/// the visible zoomed-out pictures and the compositor's images. (Where the kernel reports video
/// memory, `measured_budget` caps this by what is really there.)
pub(super) const RESIDENT_HEADROOM: u64 = 1536 << 20;

/// Once on, full residency is left only when the document outgrows the budget by this factor,
/// so a drawing right at the limit does not flip between the two modes stroke by stroke.
pub(super) const RESIDENT_LEAVE: f64 = 1.05;

/// Tiles made resident per pass, at most: about a millisecond of the UI thread. (Counted, not
/// timed: an upload costs when it is sent, after the fill. Measured at 240 Hz on zoom sweeps right
/// after opening 16384 px drawings: half as many left tiles on the slower path for longer and
/// showed more holes; twice as many cost frames.)
pub(super) const RESIDENT_FILL: usize = 24;

/// The fill waits until the content has held still for this many passes: a whole-layer edit or
/// an effect preview makes every resident copy stale, and the next preview often replaces it
/// before a refill would be worth its uploads.
pub(super) const RESIDENT_SETTLE_PASSES: u32 = 8;

/// At most this many tile positions are looked at per pass while filling (bounds the scan).
pub(super) const RESIDENT_SCAN: usize = 8192;

/// The video memory full residency may use on a device with `device_local` bytes of it.
pub(crate) fn resident_budget(device_local: u64) -> u64 {
    ((device_local as f64 * RESIDENT_SHARE) as u64).saturating_sub(RESIDENT_HEADROOM)
}

/// Measured (`measured_budget`): video memory left free above where it counts as short
/// (`pressure::vram_low`), for whatever the rest of the system grows into meanwhile, and what
/// is not counted here (the merge's and the compositor's own images, half-empty pages). (Without
/// the first part a drawing that just fitted was given back whole, 10 GB, by the next stroke.)
pub(super) const MEASURED_HEADROOM: u64 = 1 << 30;

/// What one stroke may take on top of the canvas: the brush engine's stroke alpha and
/// pre-stroke copy of every tile of a layer of `grid_tiles` (a stroke over all of it), half again
/// while its buffers grow (the old ones live until copied).
pub(crate) fn stroke_reserve(grid_tiles: u64) -> u64 {
    grid_tiles * inku_brush::gpu_ink::STROKE_TILE_BYTES * 3 / 2
}

/// The full-resolution tiles' budget from the video memory really there: the card's, less what
/// the rest of the system uses (`others`), what must stay free (`MEASURED_HEADROOM`) and a stroke (`stroke_reserve`);
/// a quarter of what is left goes to the zoomed-out levels reduced from them (1/4 + 1/16 + ...
/// = 1/3 of the full-resolution tiles). (The 12 GB of the share alone on a 16 GB card left a
/// 16384 px drawing and a stroke over it 3-5 GB short: spilled to system memory, every pass
/// touching those pages took seconds.)
pub(crate) fn measured_budget(total: u64, others: u64, grid_tiles: u64) -> u64 {
    total.saturating_sub(others).saturating_sub(vram_low(total) + MEASURED_HEADROOM).saturating_sub(stroke_reserve(grid_tiles)) / 4 * 3
}

/// Whether a document of `tiles` tiles (`tile_bytes` each at full resolution) is kept fully
/// resident with `budget` bytes; `on`: it is now (it then stays so up to `RESIDENT_LEAVE`).
pub(crate) fn resident_fits(tiles: usize, tile_bytes: u64, budget: u64, on: bool) -> bool {
    let need = tiles as u64 * tile_bytes;
    if on { need as f64 <= budget as f64 * RESIDENT_LEAVE } else { need <= budget }
}

/// The state of full residency (see `RESIDENT_SHARE`).
#[derive(Default)]
pub(super) struct Residency {
    pub(super) on: bool,
    pub(super) budget: u64,
    /// What one resident source takes in video memory (see `GpuCanvas::source_tile_bytes`).
    pub(super) tile_bytes: u64,
    /// The document's sources kept in slots (`LayerStack::source_tile_count`), and for which
    /// (document, content, structure) they were counted.
    pub(super) tiles: usize,
    /// Sources no layer shows that may be kept besides (see `SPARE_SOURCE_BYTES`).
    pub(super) spare: usize,
    pub(super) counted: Option<ContentStamp>,
    /// Video memory to assume instead of the device's (tests).
    pub(super) device_local_override: Option<u64>,
    /// The fill's scan: next position in (layer, tile) order, positions found current in a row,
    /// the stamp they were found for, and the stamp for which every tile was found resident.
    pub(super) cursor: usize,
    pub(super) clean_run: usize,
    /// Passes in a row the content held still (see `RESIDENT_SETTLE_PASSES`).
    pub(super) still: u32,
    pub(super) scan_stamp: Option<ContentStamp>,
    pub(super) complete: Option<ContentStamp>,
}

impl TileTextureCache {
    /// Decide whether the document is kept fully resident (the whole document within `resident_budget` of the device's video memory).
    pub(super) fn update_residency(&mut self, stack: &LayerStack, smooth: bool) {
        let _part = inku_diag::part("tiles: decide the residency");
        let Some(gpu) = self.gpu.as_mut() else {
            self.residency.on = false;
            return;
        };
        let stamp = content_stamp_of(stack, smooth);
        if self.residency.counted != Some(stamp) {
            self.residency.counted = Some(stamp);
            self.residency.tiles = stack.source_tile_count();
        }
        let (tw, th) = stack.tile_grid();
        let device_local = self.residency.device_local_override.unwrap_or_else(|| gpu.device_local_bytes());
        let mut budget = resident_budget(device_local);
        if self.residency.device_local_override.is_none() && let Some(vram) = inku_gpu::video_memory_lately() {
            budget = budget.min(measured_budget(vram.total, vram.others, (tw.max(0) * th.max(0)) as u64));
        }
        self.residency.budget = budget;
        gpu.keep_pages = budget;
        // (The full-resolution pictures take their share too, one per position and segment at most:
        // a picture has a border, so it is counted in sources.)
        let (tile_bytes, picture_bytes) = (gpu.source_tile_bytes(), gpu.level0_tile_bytes());
        self.residency.tile_bytes = tile_bytes;
        let pictures = self.segments.len() * ((tw.max(0) * th.max(0)) as usize).min(self.residency.tiles);
        let units = self.residency.tiles + (pictures as u64 * picture_bytes).div_ceil(tile_bytes.max(1)) as usize;
        self.residency.spare = (self.residency.budget.min(units as u64 * tile_bytes + SPARE_SOURCE_BYTES) / tile_bytes.max(1)).saturating_sub(units as u64) as usize;
        let on = !self.short.is_short() && resident_fits(units, tile_bytes, self.residency.budget, self.residency.on);
        if on != self.residency.on {
            self.residency.on = on;
            self.residency.complete = None;
            self.residency.scan_stamp = None;
            self.signature = None;
            inku_diag::log::fact(
                "full_residency",
                format!(
                    "{} ({} tiles, {} of a {} budget{})",
                    if on { "on" } else { "off" },
                    self.residency.tiles,
                    inku_diag::perf::format_bytes(self.residency.tiles as u64 * tile_bytes),
                    inku_diag::perf::format_bytes(self.residency.budget),
                    match inku_gpu::video_memory_lately() {
                        Some(vram) => format!(
                            "; card {}, others use {}, a stroke over a layer may take {}",
                            inku_diag::perf::format_bytes(vram.total),
                            inku_diag::perf::format_bytes(vram.others),
                            inku_diag::perf::format_bytes(stroke_reserve((tw.max(0) * th.max(0)) as u64))
                        ),
                        None => String::new(),
                    },
                ),
            );
        }
    }

    /// Bring the document's sources up to date, the view's first, `RESIDENT_FILL` of
    /// them in this pass at most and only once the content held still a while (`quiet`: it did since the last
    /// pass) and the pass is `idle`. True once every one is.
    pub(super) fn fill_residency(&mut self, stack: &LayerStack, view: TileRect, quiet: bool, idle: bool) -> bool {
        let _part = inku_diag::part("tiles: fill the residency");
        self.residency.still = if quiet { self.residency.still.saturating_add(1) } else { 0 };
        let stamp = content_stamp_of(stack, self.smooth);
        if self.residency.complete == Some(stamp) {
            return true;
        }
        if self.residency.still < RESIDENT_SETTLE_PASSES || !idle {
            return false;
        }
        if self.residency.scan_stamp.replace(stamp) != Some(stamp) {
            self.residency.clean_run = 0;
        }
        let mut uploads = RESIDENT_FILL;
        let (gw, gh) = stack.tile_grid();
        let per_layer = (gw.max(0) * gh.max(0)) as usize;
        let total = per_layer * stack.layer_count();
        let missing = |this: &Self, &(layer_index, tx, ty): &(usize, i32, i32)| !stack.layer_hidden(layer_index) && !this.source_current(stack, layer_index, tx, ty);
        let (tx0, ty0, tx1, ty1) = view;
        let in_view: Vec<(usize, i32, i32)> = (0..stack.layer_count())
            .flat_map(|i| (ty0.max(0)..=ty1.min(gh - 1)).flat_map(move |ty| (tx0.max(0)..=tx1.min(gw - 1)).map(move |tx| (i, tx, ty))))
            .filter(|at| missing(self, at))
            .collect();
        let mut in_view = in_view.into_iter();
        let mut scanned = 0usize;
        while self.residency.clean_run < total {
            let at = in_view.next().or_else(|| {
                while scanned < RESIDENT_SCAN && self.residency.clean_run < total {
                    let at = self.residency.cursor % total;
                    self.residency.cursor = (at + 1) % total;
                    scanned += 1;
                    let (layer_index, tile) = (at / per_layer, (at % per_layer) as i32);
                    let at = (layer_index, tile % gw, tile / gw);
                    if missing(self, &at) {
                        self.residency.clean_run = 0;
                        return Some(at);
                    }
                    self.residency.clean_run += 1;
                }
                None
            });
            let Some(at) = at else {
                if self.residency.clean_run >= total {
                    break;
                }
                return false; // (scan budget used up: carry on next pass)
            };
            // (Enough for this pass, or no atlas room: go on in the next.)
            if !self.update_sources(stack, &[at], &mut uploads) {
                return false;
            }
        }
        self.residency.complete = Some(stamp);
        inku_diag::log::note(format!("full residency complete: {} tiles", self.residency.tiles));
        true
    }
}
