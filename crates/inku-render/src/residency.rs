//! Full residency on the GPU canvas: when the whole document fits a share of video memory,
//! every layer's sources (see `sources`) live in the atlas (a live layer's pictures too), the
//! projection is merged from them and every zoom level is reduced GPU to GPU.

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

/// The uploads that make tiles resident take at most this much of the UI thread per pass.
/// (Measured at 240 Hz on zoom sweeps right after opening 16384 px drawings: 250 and 500 us left
/// tiles on the slower path for longer and showed more holes; 2000 us cost frames.)
pub(super) const RESIDENT_FILL_US: u128 = 1000;

/// The fill waits until the content has held still for this many passes: a whole-layer edit or
/// an effect preview makes every resident copy stale, and the next preview often replaces it
/// before a refill would be worth its uploads.
pub(super) const RESIDENT_SETTLE_PASSES: u32 = 8;

/// At most this many tile positions are looked at per pass while filling (bounds the scan).
pub(super) const RESIDENT_SCAN: usize = 8192;

/// Zoomed-out pictures reduced from resident tiles per pass: in view, and ahead (ring,
/// neighbouring level, stand-ins). More waits a pass, shown meanwhile from another level.
/// The work lands on the GPU before the frame's composite, so it is sized in GPU time: about a
/// millisecond on an RX 9070 XT (smooth: 64 tiles ~0.6-1 ms, 256 tiles 2-8 ms, which missed
/// frames; hard mips are copies, 512 well under a millisecond).
pub(super) const RESIDENT_REDUCE_SMOOTH: (usize, usize) = (64, 16);

pub(super) const RESIDENT_REDUCE_HARD: (usize, usize) = (512, 128);

/// Stand-ins (the whole drawing at its coarsest level) merged and reduced on the GPU per pass,
/// smooth and hard: after what is in view, about a millisecond of GPU time (each reads its
/// position's full-resolution picture, as a level in view does).
pub(super) const STANDINS_PER_PASS: (usize, usize) = (64, 256);

/// The video memory full residency may use on a device with `device_local` bytes of it.
pub(crate) fn resident_budget(device_local: u64) -> u64 {
    ((device_local as f64 * RESIDENT_SHARE) as u64).saturating_sub(RESIDENT_HEADROOM)
}

/// Measured (`measured_budget`): video memory left free, for whatever the rest of the system
/// grows into meanwhile.
pub(super) const MEASURED_HEADROOM: u64 = 1 << 30;

/// How often the measurement is taken again (it reads the kernel's figures).
pub(super) const MEASURE_EVERY: std::time::Duration = std::time::Duration::from_secs(2);

/// What one stroke may take on top of the canvas: the brush engine's stroke alpha and
/// pre-stroke copy of every tile of a layer of `grid_tiles` (a stroke over all of it), half again
/// while its buffers grow (the old ones live until copied).
pub(crate) fn stroke_reserve(grid_tiles: u64) -> u64 {
    grid_tiles * inku_brush::gpu_ink::STROKE_TILE_BYTES * 3 / 2
}

/// The full-resolution tiles' budget from the video memory really there: the card's, less what
/// the rest of the system uses (`others`), `MEASURED_HEADROOM` and a stroke (`stroke_reserve`);
/// a quarter of what is left goes to the zoomed-out levels reduced from them (1/4 + 1/16 + ...
/// = 1/3 of the full-resolution tiles). (The 12 GB of the share alone on a 16 GB card left a
/// 16384 px drawing and a stroke over it 3-5 GB short: spilled to system memory, every pass
/// touching those pages took seconds.)
pub(crate) fn measured_budget(total: u64, others: u64, grid_tiles: u64) -> u64 {
    total.saturating_sub(others).saturating_sub(MEASURED_HEADROOM).saturating_sub(stroke_reserve(grid_tiles)) / 4 * 3
}

/// Whether a document of `tiles` tiles (`tile_bytes` each at full resolution) is kept fully
/// resident with `budget` bytes; `on`: it is now (it then stays so up to `RESIDENT_LEAVE`).
pub(crate) fn resident_fits(tiles: usize, tile_bytes: u64, budget: u64, on: bool) -> bool {
    let need = tiles as u64 * tile_bytes;
    if on { need as f64 <= budget as f64 * RESIDENT_LEAVE } else { need <= budget }
}

/// What `fill_residency` brings up to date: a layer source (layer index, tx, ty), or a live
/// layer's full-resolution picture.
pub(super) enum Fill {
    Source((usize, i32, i32)),
    Picture(Want),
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
    pub(super) counted: Option<(u64, u64, u64)>,
    /// Video memory to assume instead of the device's (tests).
    pub(super) device_local_override: Option<u64>,
    /// The kernel's figures (`inku_gpu::vram_used_by_others`: the card's video memory, what the
    /// rest of the system uses) and when they were read.
    pub(super) vram: Option<(u64, u64)>,
    pub(super) measured_at: Option<std::time::Instant>,
    /// The fill's scan: next position in (layer, tile) order, positions found current in a row,
    /// the stamp they were found for, and the stamp for which every tile was found resident.
    pub(super) cursor: usize,
    pub(super) clean_run: usize,
    /// Passes in a row the content held still (see `RESIDENT_SETTLE_PASSES`).
    pub(super) still: u32,
    pub(super) scan_stamp: Option<(u64, u64, u64, bool)>,
    pub(super) complete: Option<(u64, u64, u64, bool)>,
}

impl TileTextureCache {
    /// Reduce the zoomed-out pictures of live layers' tiles a GPU stroke painted since the last
    /// pass (see `merge_painted`), from their resident copies (GPU to GPU), at the level the
    /// view shows.
    pub(super) fn reduce_painted(&mut self, document_id: u64, mip_factor: u8, smooth: bool) {
        if self.ahead.painted.is_empty() {
            return;
        }
        let painted: Vec<(u64, usize)> = self.ahead.painted.drain().collect();
        self.ahead.painted_region.clear(); // (only the projection merges by region)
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

    /// Decide whether the document is kept fully resident (GPU canvas, a GPU mip pass for this
    /// filter, and the whole document within `resident_budget` of the device's video memory).
    /// `INKU_FULL_RESIDENCY=0` keeps the tiled residency whatever the budget.
    pub(super) fn update_residency(&mut self, stack: &LayerStack, smooth: bool) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| !matches!(std::env::var("INKU_FULL_RESIDENCY").as_deref(), Ok("0") | Ok("off") | Ok("false")));
        let Some(gpu) = self.gpu.as_ref().filter(|_| enabled || self.residency.device_local_override.is_some()) else {
            self.residency.on = false;
            return;
        };
        let stamp = (stack.document_id(), stack.composite_stamp(), stack.render_structure_stamp());
        if self.residency.counted != Some(stamp) {
            self.residency.counted = Some(stamp);
            self.residency.tiles = stack.source_tile_count();
        }
        // (The projection's full-resolution pictures take their share too: one per position and
        // shown group.)
        let (tw, th) = stack.tile_grid();
        let groups = self.segments.iter().filter(|s| matches!(s, Segment::Group { .. })).count();
        let positions = if self.projection_on { ((tw.max(0) * th.max(0)) as usize).min(self.residency.tiles) * groups } else { 0 };
        let device_local = self.residency.device_local_override.unwrap_or_else(|| gpu.device_local_bytes());
        let mut budget = resident_budget(device_local);
        if self.residency.device_local_override.is_none() {
            if self.residency.measured_at.is_none_or(|t| t.elapsed() >= MEASURE_EVERY) {
                self.residency.measured_at = Some(std::time::Instant::now());
                self.residency.vram = inku_gpu::vram_used_by_others();
            }
            if let Some((total, others)) = self.residency.vram {
                budget = budget.min(measured_budget(total, others, (tw.max(0) * th.max(0)) as u64));
            }
        }
        self.residency.budget = budget;
        // (Sources are a tile each, the projection's pictures a bordered one: counted in sources.)
        let (source_bytes, picture_bytes) = (gpu.source_tile_bytes(), gpu.level0_tile_bytes());
        let tile_bytes = source_bytes;
        self.residency.tile_bytes = tile_bytes;
        // (A live layer's own full-resolution pictures too: one per position at most.)
        let live = self.segments.iter().filter(|s| matches!(s, Segment::Layer(_))).count();
        let pictures = positions + live * ((tw.max(0) * th.max(0)) as usize).min(self.residency.tiles);
        let units = self.residency.tiles + (pictures as u64 * picture_bytes).div_ceil(source_bytes.max(1)) as usize;
        let on = gpu.can_reduce(smooth) && resident_fits(units, tile_bytes, self.residency.budget, self.residency.on);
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
                    match self.residency.vram {
                        Some((total, others)) => format!(
                            "; card {}, others use {}, a stroke over a layer may take {}",
                            inku_diag::perf::format_bytes(total),
                            inku_diag::perf::format_bytes(others),
                            inku_diag::perf::format_bytes(stroke_reserve((tw.max(0) * th.max(0)) as u64))
                        ),
                        None => String::new(),
                    },
                ),
            );
        }
    }

    /// Make the document's tiles resident (their sources current), the view first, for at most
    /// `budget_us` of this pass. True once every tile is.
    pub(super) fn fill_residency(&mut self, stack: &mut LayerStack, smooth: bool, view: (i32, i32, i32, i32), budget_us: u128) -> bool {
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
        // Does this tile's source need updating? (Ahead sources are newer than the document.)
        // What a tile needs: its source updated, or, of a live layer (shown from its own
        // pictures, its sources wait until it is merged again), its full-resolution picture
        // uploaded, so its levels are reduced GPU to GPU like the projection's. (Ahead ones are
        // newer than the document.)
        let need = |this: &Self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32| -> Option<Fill> {
            // (A layer showing an effect preview is built from it as it is shown, never filled
            // from the document.)
            if stack.layer_hidden(layer_index) || this.previewed(stack, layer_index) {
                return None;
            }
            if !this.segments.contains(&Segment::Layer(layer_index)) {
                return (!this.source_current(stack, layer_index, tx, ty)).then_some(Fill::Source((layer_index, tx, ty)));
            }
            let meta = stack.tile_render_metadata(layer_index, tx, ty)?;
            let key = TileKey { document_id: meta.document_id, layer_id: meta.layer_id, tile_index: meta.tile_index, mip_factor: 1, smooth, gpu_mips: false };
            let current = this.is_ahead(&key)
                || this.textures.get(&key).is_some_and(|entry| entry.revision == meta.revision && matches!(entry.texture, TileTex::Gpu(_)));
            (!current).then_some(Fill::Picture(Want { layer_index, tx, ty, key, revision: meta.revision }))
        };
        let mut view_done = false;
        let mut scanned = 0usize;
        loop {
            // A small batch: the view's tiles first, then the next ones of the whole document.
            let mut batch: Vec<Fill> = Vec::new();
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
                            inku_diag::log::note(format!("full residency complete: {} tiles", self.residency.tiles));
                            return true;
                        }
                    }
                }
            }
            if batch.is_empty() {
                return false; // (scan budget used up: carry on next pass)
            }
            let (mut sources, mut pictures) = (Vec::new(), Vec::new());
            for fill in batch {
                match fill {
                    Fill::Source(at) => sources.push(at),
                    Fill::Picture(want) => pictures.push(want),
                }
            }
            let mut uploads = usize::MAX;
            let jobs: Vec<Job> = pictures.iter().filter_map(|want| self.make_job(stack, want, false)).collect();
            if !self.update_sources(stack, &sources, &mut uploads) || !self.build_sync_on_gpu(jobs).is_empty() {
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
    pub(super) fn split_resident(&self, wants: Vec<Want>) -> (Vec<Want>, Vec<Want>) {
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
    pub(super) fn reduce_from_resident(&mut self, mut wants: Vec<Want>, cap: usize) -> Vec<Want> {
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
                // (Reduced from a painted copy: current until it is painted again.)
                if self.is_ahead(&want.key) {
                    let reduced = if is_group_layer(want.key.layer_id) { &mut self.ahead.projection_reduced } else { &mut self.ahead.reduced };
                    reduced.insert((want.key.layer_id, want.key.tile_index), (factor, smooth));
                }
                if factor == STANDIN_FACTOR {
                    self.standins.insert(want.key);
                }
            }
        }
        left
    }
}
