//! Checks for the benchmark and tests: read the GPU's tiles and frames back and compare
//! them with what the CPU builds from the document (slow, testing only).

use super::*;

impl TileTextureCache {
    /// Verification: compare every ahead tile's resident copy (read back from the GPU) with the
    /// picture built from the document's pixels, border included. Returns (tiles compared, pixels that differ). Call
    /// after the stroke's readbacks are in the document and before `gpu_stroke_ended`.
    pub fn gpu_verify_ahead(&mut self, stack: &LayerStack) -> (u64, u64) {
        let (mut tiles, mut differing) = (0u64, 0u64);
        let ahead: Vec<(u64, usize)> = self.ahead.tiles.iter().copied().collect();
        let (tw, th) = stack.tile_grid();
        for (layer_id, tile_index) in ahead {
            let Some(layer_index) = (0..stack.layer_count()).find(|&i| stack.layer_id(i) == Some(layer_id)) else { continue };
            let (tx, ty) = ((tile_index as i32) % tw, (tile_index as i32) / tw);
            let key0 = TileKey { document_id: stack.document_id(), layer_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let Some(CachedTexture { texture: TileTex::Gpu(slot), .. }) = self.textures.get(&key0) else { continue };
            let slot = slot.clone();
            let Some(gpu) = self.gpu.as_mut() else { break };
            let Some(resident) = gpu.read_slot(&slot) else { continue };
            let expected: Vec<u32> = match stack.tile_render_data(layer_index, tx, ty) {
                Some(data) => {
                    let mut want = data.pixels.to_vec();
                    if tx == 0 || ty == 0 || tx == tw - 1 || ty == th - 1 {
                        clamp_outside(&mut want, tx, ty, tw, th, data.canvas_size.0, data.canvas_size.1);
                    }
                    want
                }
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
    pub fn gpu_verify_resident(&mut self, stack: &LayerStack, limit: usize) -> (u64, u64) {
        let (tw, th) = stack.tile_grid();
        let mut todo: Vec<(usize, i32, i32, Rc<inku_compositor::GpuSlot>)> = Vec::new();
        for layer_index in 0..stack.layer_count() {
            for ty in 0..th {
                for tx in 0..tw {
                    let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else { continue };
                    let key0 = TileKey { document_id: meta.document_id, layer_id: meta.layer_id, tile_index: meta.tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
                    if self.is_ahead(&key0) {
                        continue;
                    }
                    if let Some(CachedTexture { texture: TileTex::Gpu(slot), revision, .. }) = self.textures.get(&key0)
                        && *revision == meta.revision {
                            todo.push((layer_index, tx, ty, slot.clone()));
                        }
                }
            }
        }
        let step = todo.len().div_ceil(limit.max(1)).max(1);
        let todo: Vec<_> = todo.into_iter().step_by(step).collect();
        let (mut tiles, mut differing) = (0u64, 0u64);
        for chunk in todo.chunks(64) {
            let slots: Vec<&inku_compositor::GpuSlot> = chunk.iter().map(|t| &*t.3).collect();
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
    pub fn gpu_verify_frame(&mut self, stack: &LayerStack, drawn: &[(usize, i32, i32, Rc<inku_compositor::GpuSlot>)]) -> (u64, u64) {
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
        let mut todo: Vec<(usize, i32, i32, &Rc<inku_compositor::GpuSlot>, u64)> = Vec::new();
        for (layer_index, tx, ty, slot) in drawn {
            // (A segment held while the next ones are built shows its last pictures.)
            if self.is_held(*layer_index) {
                continue;
            }
            let Some(meta) = self.render_meta(stack, *layer_index, *tx, *ty) else { continue };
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
        // (The layers each group merges, worked out here: the closure runs on other threads.)
        let groups: HashMap<usize, std::ops::Range<usize>> =
            missing.iter().filter_map(|m| Some((m.0, self.group_layers(group_of_index(m.0)?)?))).collect();
        let build = |&(l, x, y, e, _): &(usize, i32, i32, u8, u64)| -> Option<Vec<u32>> {
            let merged = match group_of_index(l) {
                Some(_) => Some(groups.get(&l)?.clone()),
                None => None,
            };
            Some(prepare_tile_pixels(cpu_picture_of(stack, l, merged, x, y)?, 1usize << e, smooth))
        };
        let built = par_map(&missing, build);
        for (m, b) in missing.iter().zip(built) {
            if let Some(b) = b {
                cache.insert((m.0, m.1, m.2, m.3), (m.4, b));
            }
        }
        let slots: Vec<&inku_compositor::GpuSlot> = todo.iter().map(|t| &**t.3).collect();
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
                    inku_diag::log::warn(msg);
                }
            }
        }
        self.verify_cache = cache;
        (checked, bad)
    }

    /// Verification: the last composited frame (see `GpuCanvas::read_last_frame`).
    pub fn gpu_read_last_frame(&self) -> Option<(Vec<u8>, u32, u32)> {
        self.gpu.as_ref()?.read_last_frame()
    }
}
