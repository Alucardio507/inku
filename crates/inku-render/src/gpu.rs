//! The cache on the GPU canvas: starting it, brush strokes applied to the layers' sources, the
//! floating transform and selection overlay, rendering, and building tiles on the GPU.

use super::*;

impl TileTextureCache {
    /// Tiles are pictures in the GPU canvas atlas: the canvas must draw them with `gpu_render`.
    pub fn gpu_active(&self) -> bool {
        self.gpu.is_some() && !inku_gpu::device_lost()
    }

    /// The level the visible tiles were last prepared at (see `prepare_visible_tiles`).
    pub fn mip_factor(&self) -> u8 {
        self.mip_factor.max(1)
    }

    /// Start the GPU compositor once the device is ready. Cached GDK textures are dropped: from
    /// now on every tile picture lives in the GPU atlas.
    pub(super) fn try_start_gpu(&mut self) {
        // A lost device: the compositor goes, its pictures with it, and the GSK tile path draws
        // from the document from now on.
        if self.gpu.is_some() && inku_gpu::device_lost() {
            self.clear();
            self.gpu = None;
            inku_diag::log::fact("canvas_renderer", "GSK tiles (the GPU device was lost)".into());
        }
        if self.gpu_tried || !inku_gpu::initialization_finished() {
            return;
        }
        self.gpu_tried = true;
        // (It shows the layers merged: no merge, no GPU canvas.)
        if let Some(gpu) = inku_compositor::GpuCanvas::new().and_then(|mut gpu| gpu.can_merge().then_some(gpu)) {
            self.clear();
            self.gpu = Some(gpu);
            inku_diag::log::fact("canvas_renderer", "GPU compositor (wgpu, one dmabuf texture per frame)".into());
        } else {
            inku_diag::log::fact("canvas_renderer", "GSK tiles (one texture node per tile and layer)".into());
        }
    }

    /// Whether a GPU stroke's results can go straight into the resident tiles
    /// (`gpu_apply_brush`); if not, strokes show through the readback as before.
    /// `INKU_GPU_STROKES=0` switches the direct path off (strokes then show after the readback).
    pub fn gpu_takes_strokes(&self) -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| !matches!(std::env::var("INKU_GPU_STROKES").as_deref(), Ok("0") | Ok("off") | Ok("false")));
        enabled && self.gpu.as_ref().is_some_and(|g| g.can_scatter())
    }

    /// Whether a group's picture at `key` merges the running stroke's layer where the stroke
    /// painted: it may show paint the document does not have yet, even when the group was
    /// formed after the stroke began (so not in `ahead.positions`). For checks only.
    pub(super) fn group_painted(&self, key: &TileKey) -> bool {
        let Some((index, id)) = self.ahead.layer.filter(|_| is_group_layer(key.layer_id)) else { return false };
        let k = (u64::MAX - key.layer_id) as usize;
        self.ahead.tiles.contains(&(id, key.tile_index)) && self.group_layers(k).is_some_and(|layers| layers.contains(&index))
    }

    /// Whether an ahead picture (`is_ahead`) shows everything painted there: at full resolution
    /// it is the painted copy itself; zoomed out only if it was reduced at its level and filter
    /// after the last paint (a picture of another level is older: from before the stroke, built
    /// ahead of the zoom, or reduced before the paint since). Zooming out while drawing showed
    /// those, the stroke in pieces until the pen was lifted.
    pub(super) fn ahead_current(&self, key: &TileKey) -> bool {
        if key.mip_factor <= 1 {
            return true;
        }
        let reduced = if is_group_layer(key.layer_id) { &self.ahead.projection_reduced } else { &self.ahead.reduced };
        reduced.get(&(key.layer_id, key.tile_index)) == Some(&(key.mip_factor, key.smooth))
    }

    pub(super) fn is_ahead(&self, key: &TileKey) -> bool {
        if is_group_layer(key.layer_id) {
            return !self.ahead.positions.is_empty() && self.ahead.positions.contains(&(key.layer_id, key.tile_index));
        }
        !self.ahead.live.is_empty() && self.ahead.live.contains(&(key.layer_id, key.tile_index))
    }

    /// Write a GPU stroke's results (layer `layer_index`) straight into the layer's sources on
    /// the GPU, so they show this frame instead of after the readback. Sources touched for the
    /// first time are brought up to date from the document first (they hold everything before
    /// this stroke: earlier dabs of it are already in sources that are ahead). The positions
    /// whose pictures show what was painted (by the gutter, its neighbours too) are merged again
    /// in the next pass (`merge_painted`). `smooth`: the canvas's filter now (see `clear`).
    pub fn gpu_apply_brush(&mut self, stack: &mut LayerStack, layer_index: usize, outputs: Vec<inku_brush::gpu_ink::BrushOutput>, smooth: bool) {
        let Some(layer_id) = stack.layer_id(layer_index) else { return };
        if outputs.is_empty() || self.gpu.as_ref().is_none_or(|g| !g.can_scatter()) {
            return;
        }
        self.smooth = smooth;
        self.ahead.layer = Some((layer_index, layer_id));
        let (tw, th) = stack.tile_grid();
        let canvas = (stack.width(), stack.height());
        let (t, g) = (doc::TILE, doc::GUTTER);
        let fdiv = |a: i32, b: i32| a.div_euclid(b);
        let mut owners: Vec<(i32, i32)> = Vec::new();
        for output in &outputs {
            for chunk in &output.chunks {
                let r = chunk.rect;
                if r.x1 <= r.x0 || r.y1 <= r.y0 {
                    continue;
                }
                for ty in fdiv(r.y0, t).max(0)..=fdiv(r.y1 - 1, t).min(th - 1) {
                    for tx in fdiv(r.x0, t).max(0)..=fdiv(r.x1 - 1, t).min(tw - 1) {
                        owners.push((tx, ty));
                    }
                }
                for ty in fdiv(r.y0 - g, t).max(0)..=fdiv(r.y1 - 1 + g, t).min(th - 1) {
                    for tx in fdiv(r.x0 - g, t).max(0)..=fdiv(r.x1 - 1 + g, t).min(tw - 1) {
                        // (In the picture of (tx, ty), gutter included; on the canvas edge also
                        // where the picture repeats it.)
                        let (ox, oy) = (tx * t - g, ty * t - g);
                        let mut local = IRect { x0: (r.x0 - ox).max(0), y0: (r.y0 - oy).max(0), x1: (r.x1 - ox).min(doc::BUF), y1: (r.y1 - oy).min(doc::BUF) };
                        let clamp = doc::picture_clamp(tx, ty, (tw, th), canvas);
                        if local.x0 <= clamp.x0 {
                            local.x0 = 0;
                        }
                        if local.y0 <= clamp.y0 {
                            local.y0 = 0;
                        }
                        if local.x1 >= clamp.x1 {
                            local.x1 = doc::BUF;
                        }
                        if local.y1 >= clamp.y1 {
                            local.y1 = doc::BUF;
                        }
                        let tile_index = (ty * tw + tx) as usize;
                        let region = self.ahead.painted_region.entry(tile_index).or_insert(IRect::EMPTY);
                        *region = if region.x1 <= region.x0 { local } else { region.union(local) };
                        if self.ahead.tiles.insert((layer_id, tile_index)) {
                            // (The shown groups with this layer are merged from it: ahead too.)
                            for segment in &self.segments {
                                if let Segment::Group { k, layers } = segment
                                    && layers.contains(&layer_index) {
                                        self.ahead.positions.insert((group_layer_id(*k), tile_index));
                                    }
                            }
                        }
                        self.ahead.painted.insert((layer_id, tile_index));
                        self.ahead.reduced.remove(&(layer_id, tile_index));
                    }
                }
            }
        }
        owners.sort_unstable();
        owners.dedup();
        let mut table = vec![inku_compositor::NO_SLOT; (tw * th).max(0) as usize];
        for (tx, ty) in owners {
            let tile_index = (ty * tw + tx) as usize;
            if !self.ahead.sources.contains(&(layer_id, tile_index)) {
                // First touch: the source must hold the document's tile.
                let mut uploads = usize::MAX;
                self.update_sources(stack, &[(layer_index, tx, ty)], &mut uploads);
                if !self.source_current(stack, layer_index, tx, ty) {
                    self.ahead.missed = true;
                    continue; // (no atlas room: the readback brings it)
                }
            }
            let Some(slot) = self.paintable_source(stack, layer_index, tx, ty) else {
                self.ahead.missed = true;
                continue;
            };
            self.ahead.sources.insert((layer_id, tile_index));
            if let Some(source) = self.sources.get_mut(&(layer_id, tile_index)) {
                source.used = self.tick;
            }
            if let Some(code) = inku_compositor::GpuCanvas::slot_code(&slot) {
                table[tile_index] = code;
            }
        }
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.scatter_brush(&outputs, &table, (tw as u32, th as u32));
        }
        // Draw again: what changed is on the GPU only, the document's stamps do not show it.
        self.signature = None;
    }

    /// The GPU stroke ended and all its readbacks are in the document: the resident copies and
    /// the document agree again. So they take the document's revision as they are, the way a
    /// rebuild would (its damage consumed, the take serial moved on), without being built again
    /// from the document and uploaded: that redid every painted tile in full (with its zoomed
    /// levels) on the frame after each stroke, about 2 ms of CPU per stroke on a 4K picture.
    pub fn gpu_stroke_ended(&mut self, stack: &mut LayerStack) {
        // The last dabs were applied with no pass since (the canvas ends the stroke at once):
        // merged now, before what is merged takes the document's revision. (Left for the next
        // pass, they were merged with the stroke's bookkeeping gone, which a later stroke then
        // took for current: it merged only its own dabs over pictures from before an undo.)
        if self.projection_on {
            let (factor, smooth) = (self.mip_factor.max(1), self.smooth);
            self.merge_painted(stack, factor, smooth);
        }
        let document_id = stack.document_id();
        let (tw, _) = stack.tile_grid();
        let ids: Vec<Option<u64>> = (0..stack.layer_count()).map(|i| stack.layer_id(i)).collect();
        let index_of = |layer_id: u64| ids.iter().position(|&id| id == Some(layer_id));
        // The sources it painted hold the document's tiles now.
        for (layer_id, tile_index) in std::mem::take(&mut self.ahead.sources) {
            let Some(layer_index) = index_of(layer_id) else { continue };
            let (tx, ty) = ((tile_index as i32) % tw, (tile_index as i32) / tw);
            let Some(own) = stack.tile_source_revision(layer_index, tx, ty) else { continue };
            if let Some(source) = self.sources.get_mut(&(layer_id, tile_index)) {
                source.revision = own;
            }
        }
        // So do the live layers' pictures merged from them.
        for (layer_id, tile_index) in std::mem::take(&mut self.ahead.live) {
            let Some(layer_index) = index_of(layer_id) else { continue };
            let key0 = TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let Some(entry) = self.textures.get_mut(&key0) else { continue };
            if !matches!(entry.texture, TileTex::Gpu(_)) {
                continue;
            }
            let (tx, ty) = ((tile_index as i32) % tw, (tile_index as i32) / tw);
            let Some(revision) = stack.take_tile_damage(layer_index, tx, ty) else { continue };
            let serial = self.take_serial.entry((layer_id, tile_index)).or_insert(0);
            *serial += 1;
            let serial = *serial;
            entry.revision = revision;
            entry.serial = serial;
            self.prepared.remove(&key0);
            // Its zoomed-out picture, reduced from the resident copy since the last paint, is
            // current too. (A stroke's readbacks all land at its end now: without this, every
            // tile it painted was reduced again on the frame after.)
            if let Some(&(factor, smooth)) = self.ahead.reduced.get(&(layer_id, tile_index)) {
                let key = TileKey { mip_factor: factor, smooth, gpu_mips: self.gpu_flag(smooth, factor), ..key0 };
                if let Some(entry) = self.textures.get_mut(&key).filter(|e| matches!(e.texture, TileTex::Gpu(_))) {
                    entry.revision = revision;
                    entry.serial = serial;
                    self.prepared.remove(&key);
                }
            }
        }
        self.ahead.tiles.clear();
        self.ahead.reduced.clear();
        self.ahead.missed = false;
        self.ahead.layer = None;
        self.projection_stroke_ended(stack);
    }

    /// Whether the running stroke painted a tile the GPU canvas could not take (no atlas room):
    /// it shows only through the document, which must then get the stroke's pixels as they come
    /// back, not at its end.
    pub fn gpu_stroke_missed(&self) -> bool {
        self.ahead.missed
    }

    /// The floating transform picture for the GPU canvas (uploaded once per `id`).
    pub fn gpu_set_float(&mut self, id: u64, texture: &gdk::Texture) -> bool {
        self.gpu.as_mut().is_some_and(|g| g.set_float(id, texture))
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

    /// No transform floats any more: let its picture go.
    pub fn gpu_clear_float(&mut self) {
        if let Some(g) = self.gpu.as_mut() {
            g.clear_float();
        }
    }

    /// Composite a frame on the GPU. On failure the compositor is switched off for good and the
    /// cache is emptied, so the next frame is drawn by the GSK tile path.
    pub fn gpu_render(
        &mut self,
        view: inku_compositor::FrameView,
        frame: &inku_compositor::Frame,
    ) -> Option<gdk::Texture> {
        let result = self.gpu.as_mut()?.render(view, frame);
        if result.is_none() {
            self.clear();
            self.gpu = None;
            inku_diag::log::fact("canvas_renderer", "GSK tiles (the GPU compositor failed and switched itself off)".into());
        }
        result
    }

    pub(super) fn gpu_flag(&self, smooth: bool, factor: u8) -> bool {
        smooth && factor > 1 && self.gpu_ok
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
    pub(super) fn build_sync_on_gpu(&mut self, jobs: Vec<Job>) -> Vec<Job> {
        let Some(gpu) = self.gpu.as_mut() else { return jobs };
        if jobs.is_empty() {
            return jobs;
        }
        let (gpu_smooth, gpu_hard) = (gpu.can_reduce(true), gpu.can_reduce(false));
        let mut rest = Vec::new();
        let mut from_cpu: Vec<Job> = Vec::new();
        // (job, its resident full-resolution slot) to reduce GPU to GPU.
        let mut from_resident: Vec<(Job, Rc<inku_compositor::GpuSlot>)> = Vec::new();
        for job in jobs {
            // (A projection tile from the document's pixels: merged on the CPU, see `projection`.)
            let Some(window) = job.window() else {
                rest.push(job);
                continue;
            };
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
            if let (true, Some((slot, _))) = (self.ahead.live.contains(&(key0.layer_id, key0.tile_index)), old.as_ref()) {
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
            // A zoomed-out tile seen for the first time: built into its level only.
            if factor > 1 && !job.edited {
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
                gpu.upload_window(&slot, window, patch);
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
            let group: Vec<&(Job, Rc<inku_compositor::GpuSlot>)> =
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
            let tiles: Vec<inku_mip::TileSource> = group
                .iter()
                .zip(&edges)
                .map(|(job, edge)| match (edge, job.window()) {
                    (Some(p), _) => inku_mip::TileSource::Pixels(p),
                    (None, Some(window)) => inku_mip::TileSource::Window(window),
                    (None, None) => unreachable!("projection jobs are left to the CPU"),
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
}
