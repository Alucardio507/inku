//! The projection on the GPU canvas: the visible layers merged per tile position, at full
//! resolution, and only then reduced to the zoom level shown. One picture per position instead
//! of one per layer, so a frame costs the same whatever the layer count.
//!
//! Why merged first: a zoomed-out picture of a single layer turns the share of a screen pixel a
//! line covers into translucency, and translucent layers stack. Two copies of an opaque 1 px
//! line at 1/2 showed at 75% (darker, thicker) where the canvas has one 50% line. Reduced from
//! the merged picture, the copies are one line at every zoom (and any future way of stacking
//! layers is right at every zoom by being written once, in the merge).
//!
//! The projection is one more layer to the cache (`PROJECTION_LAYER` in its keys), so the rules
//! of `visible` hold for it unchanged: levels built ahead, stand-ins, the nearest level of the
//! same picture while one is built, never a stale picture, never a hole. Its revision at a
//! position (`projection_meta`) changes with any visible layer's picture there, a layer shown,
//! hidden, moved or given another opacity.
//!
//! How a projection picture is made:
//!
//! * On the GPU (`merge_projection`): from the layers' full-resolution pictures in the atlas,
//!   uploaded first where they are not resident (they then stay, like any edited tile's), with
//!   `GpuCanvas::merge_layers`; zoomed out, the merged picture is reduced like a resident tile.
//!   Everything in view goes this way, up to a budget per pass.
//! * On the CPU (the worker; `JobPixels::Stack`): merged with `doc::layer_over` and reduced, for
//!   what is built ahead (ring, the next level, stand-ins) when the document is not all
//!   resident, and what is over the pass's budget. The two are byte for byte the same merge
//!   (the compositor's tests compare them).
//! * A GPU stroke paints the layers' resident pictures (ahead of the document); the projection
//!   of each position it touched is merged again from them right away (`merge_painted`).

use super::*;

/// The projection's layer id in the cache's keys (no layer has it).
pub(super) const PROJECTION_LAYER: u64 = u64::MAX;

/// The projection as a layer index, for `tile_texture` and `coarser_slot`.
pub const PROJECTION: usize = usize::MAX;

/// Layer pictures merged on the GPU per pass, at most (a position costs its layer count): about
/// a millisecond of GPU time on an RX 9070 XT (64 whole tiles of 16 layers measured 2.4 ms).
/// More waits for the next pass, shown meanwhile from another level.
pub(super) const MERGE_LAYERS_PER_PASS: usize = 512;

/// Layer pictures uploaded per pass for the merge, at most (as `GPU_SYNC_COLD_TILES`).
pub(super) const INPUT_UPLOADS_PER_PASS: usize = GPU_SYNC_COLD_TILES;

/// The projection's metadata at a tile position: None where no visible layer shows anything.
pub(super) fn projection_meta(stack: &LayerStack, tx: i32, ty: i32) -> Option<TileRenderMetadata> {
    let mut found: Option<TileRenderMetadata> = None;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for i in 0..stack.layer_count() {
        let Some(meta) = stack.tile_render_metadata(i, tx, ty) else { continue };
        for v in [meta.layer_id, meta.revision, stack.layer_opacity(i).to_bits()] {
            h = (h ^ v).wrapping_mul(0x0000_0100_0000_01B3);
            h ^= h >> 29;
        }
        found.get_or_insert(meta);
    }
    let meta = found?;
    // (Never 0, never `NO_REVISION`: both mean something else.)
    let revision = h.clamp(1, NO_REVISION - 1);
    Some(TileRenderMetadata { layer_id: PROJECTION_LAYER, revision, ..meta })
}

/// A layer's metadata, or the projection's (`PROJECTION`).
pub(super) fn render_meta(stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileRenderMetadata> {
    if layer_index == PROJECTION { projection_meta(stack, tx, ty) } else { stack.tile_render_metadata(layer_index, tx, ty) }
}

/// The full-resolution picture the CPU makes of a tile position (a layer's, or the projection),
/// the canvas edge repeated outward (verification).
pub(super) fn cpu_picture(stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<Vec<u32>> {
    let (mut pixels, grid, canvas) = if layer_index == PROJECTION {
        let layers: Vec<(f64, doc::TileRenderData)> = (0..stack.layer_count())
            .filter_map(|i| Some((stack.layer_opacity(i), stack.tile_render_data(i, tx, ty)?)))
            .collect();
        let (grid, canvas) = (layers.first()?.1.tile_grid, layers.first()?.1.canvas_size);
        let windows: Vec<(f64, doc::TileWindow)> = layers.into_iter().map(|(o, data)| (o, data.pixels)).collect();
        (merged_picture(&windows), grid, canvas)
    } else {
        let data = stack.tile_render_data(layer_index, tx, ty)?;
        (data.pixels.to_vec(), data.tile_grid, data.canvas_size)
    };
    if tx == 0 || ty == 0 || tx == grid.0 - 1 || ty == grid.1 - 1 {
        clamp_outside(&mut pixels, tx, ty, grid.0, grid.1, canvas.0, canvas.1);
    }
    Some(pixels)
}

/// Layers' tile windows (bottom to top, with their opacities) merged into one BUF x BUF picture
/// with the stack's byte maths (`doc::layer_over`): the CPU's projection picture.
pub(super) fn merged_picture(layers: &[(f64, doc::TileWindow)]) -> Vec<u32> {
    let n = (doc::BUF * doc::BUF) as usize;
    let mut out = vec![[0u32; 4]; n];
    let mut picture = vec![0u32; n];
    for (opacity, window) in layers {
        let opacity = if opacity.is_finite() { opacity.clamp(0.0, 1.0) } else { 1.0 };
        if opacity <= 0.0 {
            continue;
        }
        window.write_into(&mut picture);
        for (o, &p) in out.iter_mut().zip(&picture) {
            doc::layer_over(o, p, opacity);
        }
    }
    out.into_iter().map(|c| u32::from_ne_bytes(c.map(|c| c as u8))).collect()
}

impl TileTextureCache {
    /// Whether the canvas would show the projection: not while something is drawn between the
    /// layers (a floating transform), which needs them apart.
    pub fn set_projection(&mut self, wanted: bool) {
        self.projection_wanted = wanted;
    }

    /// Whether the last pass prepared the projection (draw `PROJECTION` alone), or the layers.
    pub fn projection_shown(&self) -> bool {
        self.projection_on
    }

    /// Whether a tile position of a layer (or of the projection) has a picture: false means
    /// nothing is there, not a hole.
    pub fn has_picture(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> bool {
        render_meta(stack, layer_index, tx, ty).is_some()
    }

    /// Decide for this pass whether the projection is shown (see `set_projection`).
    pub(super) fn update_projection(&mut self) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| !matches!(std::env::var("INKU_PROJECTION").as_deref(), Ok("0") | Ok("off") | Ok("false")));
        let on = enabled && self.projection_wanted && self.gpu.as_mut().is_some_and(|gpu| gpu.can_merge());
        if on != self.projection_on {
            self.projection_on = on;
            self.signature = None;
            self.view_signature = None;
            self.required_keys.clear();
            self.stale_ok.clear();
            self.standin_scan = None;
        }
    }

    /// The layer pictures the projection of a position is merged from: (layer index, opacity,
    /// its full-resolution key, its revision; None for a tile only a GPU stroke has painted yet).
    fn projection_inputs(&self, stack: &LayerStack, tx: i32, ty: i32) -> Vec<(usize, f64, TileKey, Option<u64>)> {
        let (tw, _) = stack.tile_grid();
        let tile_index = (ty * tw + tx) as usize;
        let document_id = stack.document_id();
        let mut inputs = Vec::new();
        for i in 0..stack.layer_count() {
            let opacity = stack.layer_opacity(i);
            if stack.layer_hidden(i) || opacity <= 0.0 {
                continue;
            }
            let Some(layer_id) = stack.layer_id(i) else { continue };
            let key0 = TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let meta = stack.tile_render_metadata(i, tx, ty);
            if meta.is_none() && !self.is_ahead(&key0) {
                continue;
            }
            inputs.push((i, opacity, key0, meta.map(|m| m.revision)));
        }
        inputs
    }

    /// The resident slot of a layer picture if it is current (or ahead of the document).
    fn current_input(&self, key0: &TileKey, revision: Option<u64>) -> Option<Rc<inku_compositor::GpuSlot>> {
        match self.textures.get(key0) {
            Some(CachedTexture { texture: TileTex::Gpu(slot), revision: have, .. }) if self.is_ahead(key0) || Some(*have) == revision => {
                Some(slot.clone())
            }
            _ => None,
        }
    }

    /// Merge the projection of `positions` at full resolution on the GPU, uploading the layer
    /// pictures that are not resident first. Stops once `budget` (layer pictures merged) or
    /// `uploads` runs out, after at least one position. Returns the positions merged; their
    /// full-resolution projection is then current. `painted`: a GPU stroke's positions with
    /// what it painted there; only that part is merged where the projection was current before.
    pub(super) fn merge_projection(
        &mut self,
        stack: &mut LayerStack,
        positions: &[(i32, i32)],
        budget: &mut usize,
        uploads: &mut usize,
        painted: Option<&HashMap<usize, IRect>>,
    ) -> Vec<(i32, i32)> {
        let document_id = stack.document_id();
        let (tw, _) = stack.tile_grid();
        // Each position's inputs, and the uploads they need.
        let mut planned: Vec<((i32, i32), Vec<(usize, f64, TileKey, Option<u64>)>)> = Vec::new();
        let mut jobs: Vec<Job> = Vec::new();
        for &(tx, ty) in positions {
            let inputs = self.projection_inputs(stack, tx, ty);
            let missing: Vec<&(usize, f64, TileKey, Option<u64>)> =
                inputs.iter().filter(|(_, _, key0, revision)| self.current_input(key0, *revision).is_none()).collect();
            let cost = inputs.len().max(1);
            if !planned.is_empty() && (cost > *budget || missing.len() > *uploads) {
                break;
            }
            *budget = budget.saturating_sub(cost);
            *uploads = uploads.saturating_sub(missing.len());
            let missing: Vec<(usize, TileKey, u64)> = missing.iter().filter_map(|&&(i, _, key0, revision)| Some((i, key0, revision?))).collect();
            for (layer_index, key0, revision) in missing {
                // (An existing copy is patched with just what changed; see `take_serial`.)
                let take = self.textures.contains_key(&key0);
                let want = Want { layer_index, tx, ty, key: key0, revision };
                if let Some(job) = self.make_job(stack, &want, take) {
                    jobs.push(job);
                }
            }
            planned.push(((tx, ty), inputs));
        }
        let _ = self.build_sync_on_gpu(jobs);
        // The merge, for every position whose inputs are all current now.
        let full = IRect { x0: 0, y0: 0, x1: doc::BUF, y1: doc::BUF };
        type Layers = Vec<(f64, Rc<inku_compositor::GpuSlot>)>;
        let mut ready: Vec<((i32, i32), Option<Rc<inku_compositor::GpuSlot>>, IRect, Layers)> = Vec::new();
        for ((tx, ty), inputs) in planned {
            let layers: Option<Layers> = inputs.iter().map(|(_, opacity, key0, revision)| Some((*opacity, self.current_input(key0, *revision)?))).collect();
            let Some(layers) = layers else { continue };
            let tile_index = (ty * tw + tx) as usize;
            let key0 = TileKey { document_id, layer_id: PROJECTION_LAYER, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let (target, was_current) = match self.textures.get(&key0) {
                Some(CachedTexture { texture: TileTex::Gpu(slot), revision, .. }) => (
                    Some(slot.clone()),
                    self.ahead.projection_merged.contains(&tile_index) || projection_meta(stack, tx, ty).is_some_and(|m| m.revision == *revision),
                ),
                _ => (None, false),
            };
            let region = match painted.and_then(|p| p.get(&tile_index)) {
                Some(&r) if was_current && r.x1 > r.x0 && r.y1 > r.y0 => r,
                _ => full,
            };
            ready.push(((tx, ty), target, region, layers));
        }
        let Some(gpu) = self.gpu.as_mut() else { return Vec::new() };
        let mut done: Vec<((i32, i32), Rc<inku_compositor::GpuSlot>, IRect, Layers)> = Vec::new();
        for (at, target, region, layers) in ready {
            let (target, region) = match target {
                Some(target) => (target, region),
                None => match gpu.alloc(0) {
                    Some(target) => (target, full),
                    None => break,
                },
            };
            done.push((at, target, region, layers));
        }
        let merges: Vec<inku_compositor::MergeJob<'_>> = done
            .iter()
            .map(|(_, target, region, layers)| inku_compositor::MergeJob {
                target,
                region: *region,
                layers: layers.iter().map(|(opacity, slot)| inku_compositor::MergeLayer { opacity: *opacity, picture: slot }).collect(),
            })
            .collect();
        if merges.is_empty() || !gpu.merge_layers(&merges) {
            return Vec::new();
        }
        drop(merges);
        let mut merged = Vec::with_capacity(done.len());
        for ((tx, ty), slot, _, _) in done {
            let tile_index = (ty * tw + tx) as usize;
            if painted.is_some() {
                self.ahead.projection_merged.insert(tile_index);
            }
            let key0 = TileKey { document_id, layer_id: PROJECTION_LAYER, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let revision = projection_meta(stack, tx, ty).map_or(NO_REVISION, |meta| meta.revision);
            self.prepared.remove(&key0);
            self.textures.insert(key0, CachedTexture { revision, serial: 0, used: self.tick, texture: TileTex::Gpu(slot) });
            merged.push((tx, ty));
        }
        merged
    }

    /// Build projection pictures (`wants`, all `PROJECTION`) on the GPU: merged where their
    /// full-resolution projection is not current, then reduced to their level. Returns those
    /// not built (over the budgets, no atlas room, or a filter the GPU does not reduce with).
    pub(super) fn build_projection(&mut self, stack: &mut LayerStack, wants: Vec<Want>, budget: &mut usize, uploads: &mut usize, reduce_cap: usize) -> Vec<Want> {
        if wants.is_empty() {
            return wants;
        }
        let key0_of = |want: &Want| TileKey { mip_factor: 1, gpu_mips: false, ..want.key };
        let current = |this: &Self, want: &Want| {
            let key0 = key0_of(want);
            this.is_ahead(&key0) || this.textures.get(&key0).is_some_and(|entry| entry.revision == want.revision && matches!(entry.texture, TileTex::Gpu(_)))
        };
        let mut seen = HashSet::default();
        let positions: Vec<(i32, i32)> =
            wants.iter().filter(|want| !current(self, want)).map(|want| (want.tx, want.ty)).filter(|at| seen.insert(*at)).collect();
        if !positions.is_empty() {
            self.merge_projection(stack, &positions, budget, uploads, None);
        }
        let mut left = Vec::new();
        let mut reduce = Vec::new();
        for want in wants {
            if !current(self, &want) {
                left.push(want);
            } else if want.key.mip_factor > 1 {
                reduce.push(want);
            } else {
                // (The full-resolution projection is the picture itself.)
                self.prepared.remove(&want.key);
            }
        }
        let (reducible, other) = self.split_resident(reduce);
        left.extend(other);
        left.extend(self.reduce_from_resident(reducible, reduce_cap));
        left
    }

    /// A worker job for a projection tile: every visible layer's window at the position.
    pub(super) fn make_projection_job(&self, stack: &LayerStack, want: &Want) -> Option<Job> {
        let layers: Vec<(f64, doc::TileRenderData)> = (0..stack.layer_count())
            .filter_map(|i| Some((stack.layer_opacity(i), stack.tile_render_data(i, want.tx, want.ty)?)))
            .collect();
        let (grid, canvas) = (layers.first()?.1.tile_grid, layers.first()?.1.canvas_size);
        Some(Job {
            epoch: self.epoch,
            key: want.key,
            revision: want.revision,
            serial: 0,
            damage: IRect::EMPTY,
            edited: false,
            pixels: JobPixels::Stack(layers.into_iter().map(|(o, data)| (o, data.pixels)).collect()),
            tx: want.tx,
            ty: want.ty,
            tw: grid.0,
            th: grid.1,
            cw: canvas.0,
            ch: canvas.1,
        })
    }

    /// A GPU stroke painted resident layer pictures since the last pass: merge the projection of
    /// every position it touched again, and reduce it to the level shown. It is then ahead of the
    /// document, like the pictures it was merged from.
    pub(super) fn merge_painted(&mut self, stack: &mut LayerStack, mip_factor: u8, smooth: bool) {
        if self.ahead.painted.is_empty() {
            return;
        }
        let (tw, _) = stack.tile_grid();
        let mut positions: Vec<usize> = self.ahead.painted.drain().map(|(_, tile_index)| tile_index).collect();
        positions.sort_unstable();
        positions.dedup();
        let positions: Vec<(i32, i32)> = positions.into_iter().map(|i| (i as i32 % tw, i as i32 / tw)).collect();
        // (What follows the pen is never held back by the budgets.)
        let (mut budget, mut uploads) = (usize::MAX, usize::MAX);
        let mut painted = std::mem::take(&mut self.ahead.painted_region);
        let merged = self.merge_projection(stack, &positions, &mut budget, &mut uploads, Some(&painted));
        // What was not merged now still needs it, with whatever is painted there next.
        for &(tx, ty) in &merged {
            painted.remove(&((ty * tw + tx) as usize));
        }
        self.ahead.painted_region = painted;
        let gpu_mips = self.gpu_flag(smooth, mip_factor);
        if mip_factor <= 1 || self.gpu.as_ref().is_none_or(|gpu| !gpu.can_reduce(smooth)) {
            return;
        }
        let document_id = stack.document_id();
        let wants: Vec<Want> = merged
            .into_iter()
            .filter_map(|(tx, ty)| {
                let tile_index = (ty * tw + tx) as usize;
                let key0 = TileKey { document_id, layer_id: PROJECTION_LAYER, tile_index, mip_factor: 1, smooth, gpu_mips: false };
                let revision = self.textures.get(&key0)?.revision;
                Some(Want { layer_index: PROJECTION, tx, ty, key: TileKey { mip_factor, gpu_mips, ..key0 }, revision })
            })
            .collect();
        let reduced: Vec<usize> = wants.iter().map(|want| want.key.tile_index).collect();
        let left: HashSet<usize> = self.reduce_from_resident(wants, usize::MAX).into_iter().map(|want| want.key.tile_index).collect();
        for tile_index in reduced {
            if !left.contains(&tile_index) {
                self.ahead.projection_reduced.insert(tile_index, (mip_factor, smooth));
            }
        }
    }

    /// The GPU stroke ended (see `gpu_stroke_ended`): the projection it kept merging is the
    /// document's now, so its pictures take the document's revision as they are.
    pub(super) fn projection_stroke_ended(&mut self, stack: &LayerStack) {
        let document_id = stack.document_id();
        let (tw, _) = stack.tile_grid();
        for tile_index in self.ahead.positions.drain().collect::<Vec<_>>() {
            let (tx, ty) = (tile_index as i32 % tw, tile_index as i32 / tw);
            let Some(meta) = projection_meta(stack, tx, ty) else { continue };
            let key0 = TileKey { document_id, layer_id: PROJECTION_LAYER, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let mut keys = vec![key0];
            if let Some(&(factor, smooth)) = self.ahead.projection_reduced.get(&tile_index) {
                keys.push(TileKey { mip_factor: factor, smooth, gpu_mips: self.gpu_flag(smooth, factor), ..key0 });
            }
            for key in keys {
                if let Some(entry) = self.textures.get_mut(&key) {
                    entry.revision = meta.revision;
                    self.prepared.remove(&key);
                }
            }
        }
        self.ahead.projection_reduced.clear();
        self.ahead.projection_merged.clear();
        self.ahead.painted_region.clear();
    }

    /// `prepare_visible_tiles` while the projection is shown: the same rules, for the one
    /// picture per position (see the module notes).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_projection(
        &mut self,
        stack: &mut LayerStack,
        (tx0, ty0, tx1, ty1): (i32, i32, i32, i32),
        mip_factor: u8,
        smooth: bool,
        ring: i32,
        prefetch_mip: u8,
        signature: VisibleSignature,
        view_signature: ViewSignature,
    ) -> bool {
        let view_moved = self.view_signature != Some(view_signature);
        let prune_view_cache = view_moved || self.textures.len() > self.trimmed_len + TRIM_EVERY;
        let gpu_mips = signature.gpu_mips;
        self.mip_factor = mip_factor;
        self.smooth = smooth;
        self.gpu_mips = gpu_mips;
        let document_id = stack.document_id();
        let (grid_w, grid_h) = stack.tile_grid();
        let has_view = tx0 <= tx1 && ty0 <= ty1;
        let (rx0, ry0, rx1, ry1) = if has_view {
            ((tx0 - ring).max(0), (ty0 - ring).max(0), (tx1 + ring).min(grid_w - 1), (ty1 + ring).min(grid_h - 1))
        } else {
            (tx0, ty0, tx1, ty1)
        };
        let ahead_gpu = prefetch_mip != 0 && self.gpu_flag(smooth, prefetch_mip);

        let mut visible = prune_view_cache.then(HashSet::default);
        let mut wanted: HashMap<TileKey, u64> = HashMap::default();
        let mut required_set: HashSet<TileKey> = HashSet::default();
        let mut refresh: Vec<Want> = Vec::new();
        let mut cold: Vec<Want> = Vec::new();
        let mut urgent_wants: Vec<Want> = Vec::new();
        let mut background_wants: Vec<Want> = Vec::new();
        for ty in ry0..=ry1 {
            for tx in rx0..=rx1 {
                let in_view = (tx0..=tx1).contains(&tx) && (ty0..=ty1).contains(&ty);
                let Some(meta) = projection_meta(stack, tx, ty) else { continue };
                let key = TileKey { document_id, layer_id: PROJECTION_LAYER, tile_index: meta.tile_index, mip_factor, smooth, gpu_mips };
                if let Some(keys) = visible.as_mut() {
                    keys.insert(key);
                    // At full resolution, what it is merged from too. (Zoomed out, the
                    // full-resolution pictures of a whole view could be gigabytes: kept only as
                    // the retained budget allows, unless the document is resident anyway.)
                    if mip_factor == 1 {
                        for layer in 0..stack.layer_count() {
                            if let Some(layer_id) = stack.layer_id(layer) {
                                keys.insert(TileKey { layer_id, ..key });
                            }
                        }
                    }
                }
                let want = Want { layer_index: PROJECTION, tx, ty, key, revision: meta.revision };
                let ahead = self.is_ahead(&key);
                let texture_revision = self.textures.get(&key).map(|entry| entry.revision);
                let on_screen = self.textures.get(&key).is_some_and(|entry| entry.used >= self.walk_tick);
                let ready = ahead
                    || texture_revision == Some(meta.revision)
                    || self.prepared.get(&key).is_some_and(|entry| entry.revision == meta.revision);
                if !ready {
                    if !in_view {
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
                if in_view && prefetch_mip != 0 && !ahead {
                    let next = TileKey { mip_factor: prefetch_mip, gpu_mips: ahead_gpu, ..key };
                    let have = self.textures.get(&next).is_some_and(|entry| entry.revision == meta.revision)
                        || self.prepared.get(&next).is_some_and(|entry| entry.revision == meta.revision);
                    if let Some(keys) = visible.as_mut() {
                        keys.insert(next);
                    }
                    if !have {
                        wanted.insert(next, meta.revision);
                        background_wants.push(Want { key: next, ..want });
                    }
                }
            }
        }

        if let Some(mut protected) = visible {
            for &(layer_id, tile_index) in &self.ahead.tiles {
                protected.insert(TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth, gpu_mips: false });
            }
            for &tile_index in &self.ahead.positions {
                let key0 = TileKey { document_id, layer_id: PROJECTION_LAYER, tile_index, mip_factor: 1, smooth, gpu_mips: false };
                protected.insert(key0);
                protected.insert(TileKey { mip_factor, gpu_mips, ..key0 });
            }
            let resident = self.residency.on;
            let keep = |key: &TileKey| resident && key.mip_factor == 1 && key.smooth == smooth && key.document_id == document_id;
            trim_lru(&mut self.textures, &protected, GPU_RETAINED_BYTES, |entry| entry.used, keep);
            trim_lru(&mut self.prepared, &protected, RETAINED_PREPARED_BYTES, |entry| entry.used, |_| false);
        }
        self.view_signature = Some(view_signature);
        if prune_view_cache {
            self.trimmed_len = self.textures.len();
        }

        // Prefetching and stand-ins wait until the content holds still for a pass (as layer by layer).
        let quiet = self.last_stamp == Some(signature.composite_stamp);
        self.last_stamp = Some(signature.composite_stamp);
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
            standin_wants.append(&mut background_wants);
            background_wants = standin_wants;
        }

        // Full residency: the layers' pictures are filled in idle passes (they are what the merge
        // reads), as layer by layer.
        let mut busy = standins_busy;
        if self.residency.on {
            self.residency.still = if quiet { self.residency.still.saturating_add(1) } else { 0 };
            let idle = !view_moved && refresh.is_empty() && cold.is_empty() && urgent_wants.is_empty() && self.required_keys.is_empty();
            if self.residency.still >= RESIDENT_SETTLE_PASSES && idle {
                busy |= !self.fill_residency(stack, smooth, (tx0, ty0, tx1, ty1), RESIDENT_FILL_US);
            } else {
                let stamp = (stack.document_id(), signature.composite_stamp, stack.render_structure_stamp(), smooth);
                busy |= self.residency.complete != Some(stamp);
            }
        }

        // In view, on the GPU: edited first (they follow the pen), then those with nothing to
        // show, then those shown from another level meanwhile.
        let (view_cap, ahead_cap) = if smooth { RESIDENT_REDUCE_SMOOTH } else { RESIDENT_REDUCE_HARD };
        let mut budget = MERGE_LAYERS_PER_PASS;
        let mut uploads = INPUT_UPLOADS_PER_PASS;
        let in_view: Vec<Want> = refresh.iter().chain(&cold).chain(&urgent_wants).copied().collect();
        let refreshed: HashSet<TileKey> = refresh.iter().map(|want| want.key).collect();
        let left = self.build_projection(stack, in_view, &mut budget, &mut uploads, view_cap);
        // What waits: shown from another level (or its previous picture) until it is built.
        let mut later_urgent: Vec<Want> = Vec::new();
        for want in left {
            wanted.insert(want.key, want.revision);
            required_set.insert(want.key);
            if refreshed.contains(&want.key) {
                self.stale_ok.insert(want.key);
            }
            later_urgent.push(want);
        }
        // Ahead of the view: on the GPU too when the document is all resident (the merge only
        // reads), else the worker builds it from the document.
        if self.residency.on && !background_wants.is_empty() {
            background_wants = self.build_projection(stack, std::mem::take(&mut background_wants), &mut budget, &mut uploads, ahead_cap);
            busy |= !background_wants.is_empty();
            // (Left for the next passes rather than the worker: the GPU reaches them soon.)
            let standins: Vec<Want> = background_wants.drain(..).filter(|want| want.key.mip_factor == STANDIN_FACTOR).collect();
            background_wants = standins;
        }
        // Under full residency what is in view waits for the GPU (the next pass), unless the GPU
        // cannot reduce it with this filter; otherwise the worker merges it on the CPU meanwhile.
        let to_worker_urgent: Vec<Want> = if self.residency.on {
            let (smooth_ok, hard_ok) = self.gpu.as_ref().map_or((false, false), |gpu| (gpu.can_reduce(true), gpu.can_reduce(false)));
            let (wait, worker): (Vec<Want>, Vec<Want>) = later_urgent.into_iter().partition(|want| {
                want.key.mip_factor == 1 || if want.key.smooth { want.key.gpu_mips && smooth_ok } else { hard_ok }
            });
            busy |= !wait.is_empty();
            worker
        } else {
            later_urgent
        };
        self.required_keys = required_set;
        if !to_worker_urgent.is_empty() || !background_wants.is_empty() {
            if let Some(shared) = self.worker.shared() {
                let urgent_jobs: Vec<Job> = to_worker_urgent
                    .iter()
                    .filter(|want| self.inflight.get(&want.key) != Some(&want.revision))
                    .filter_map(|want| self.make_projection_job(stack, want))
                    .collect();
                let background_jobs: Vec<Job> = background_wants
                    .iter()
                    .filter(|want| self.inflight.get(&want.key) != Some(&want.revision))
                    .take(MAX_QUEUED_JOBS)
                    .filter_map(|want| self.make_projection_job(stack, want))
                    .collect();
                self.submit(&shared, urgent_jobs, background_jobs, &wanted);
            } else {
                // No worker: what is in view is built here, on the CPU.
                let jobs: Vec<Job> = to_worker_urgent.iter().filter_map(|want| self.make_projection_job(stack, want)).collect();
                self.build_sync(jobs);
            }
        }
        // (Built this pass after all: not waited for. Waiting on the worker: only what it still
        // has to bring.)
        let (textures, inflight, resident) = (&self.textures, &self.inflight, self.residency.on);
        self.required_keys.retain(|key| {
            let built = textures.get(key).is_some_and(|entry| wanted.get(key) == Some(&entry.revision));
            !built && (resident || inflight.contains_key(key))
        });
        self.standin_busy = standins_busy;
        self.residency_busy = busy;
        self.signature = if deferred || busy { None } else { Some(signature) };
        self.tile_mode = true;
        true
    }
}

