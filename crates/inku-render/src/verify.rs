//! Checks for the benchmark and tests: read the GPU's sources, tiles and frames back and
//! compare them with the document and what the CPU builds from it (slow, testing only).

use super::*;

/// What verifying frames found so far (frame verification only).
#[derive(Default)]
pub struct Findings {
    /// The CPU's pictures by (layer, tx, ty, exp) -> (revision, pixels), and their filter.
    cache: HashMap<(usize, i32, i32, u8), (u64, Vec<u32>)>,
    smooth: Option<bool>,
    bad: u64,
    stale: HashMap<TileKey, u64>,
    last_rev: HashMap<(usize, i32, i32), u64>,
    /// Tiles of the last frame shown with their previous picture, the most frames one was, and
    /// how many pictures older than that were shown.
    pub frame_stale: usize,
    pub stale_max: u64,
    pub ancient: u64,
}

/// The picture the CPU makes of a tile position: `layers` (bottom to top, each with its opacity)
/// merged at full resolution with the stack's byte maths, the canvas edge repeated outward,
/// reduced by `factor`. None where none of them has anything.
pub(super) fn cpu_picture(stack: &LayerStack, layers: &[(usize, f64)], tx: i32, ty: i32, factor: u8, smooth: bool) -> Option<Vec<u32>> {
    let b = doc::BUF as usize;
    let pictures: Vec<(f64, Vec<u32>)> = layers.iter().filter_map(|&(i, opacity)| Some((opacity, stack.tile_picture(i, tx, ty)?))).collect();
    if pictures.is_empty() {
        return None;
    }
    let mut out = vec![[0u32; 4]; b * b];
    for (opacity, picture) in pictures.iter().filter(|(opacity, _)| *opacity > 0.0) {
        for (o, p) in out.iter_mut().zip(picture) {
            doc::layer_over(o, *p, *opacity);
        }
    }
    let mut out: Vec<u32> = out.into_iter().map(|c| u32::from_ne_bytes(c.map(|c| c as u8))).collect();
    clamp_outside(&mut out, doc::picture_clamp(tx, ty, stack.tile_grid(), (stack.width(), stack.height())));
    Some(if factor == 1 { out } else { inku_mip::cpu::downsample_tile(&out, b, factor as usize, smooth) })
}

/// Repeat the edge of `r` outward over a picture (see `doc::picture_clamp`).
pub(super) fn clamp_outside(picture: &mut [u32], r: IRect) {
    let b = doc::BUF as usize;
    let (x0, x1, y0, y1) = (r.x0 as usize, r.x1 as usize, r.y0 as usize, r.y1 as usize);
    for row in picture.chunks_exact_mut(b) {
        let (first, last) = (row[x0], row[x1 - 1]);
        row[..x0].fill(first);
        row[x1..].fill(last);
    }
    for y in (0..y0).chain(y1..b) {
        let from = y.clamp(y0, y1 - 1) * b;
        picture.copy_within(from..from + b, y * b);
    }
}

impl TileTextureCache {
    /// Verification: compare every source a GPU stroke painted (read back from the GPU) with the
    /// document's tile. Returns (tiles compared, pixels that differ). Call after the stroke's
    /// readbacks are in the document and before `gpu_stroke_ended`.
    pub fn gpu_verify_ahead(&mut self, stack: &LayerStack) -> (u64, u64) {
        let ahead: Vec<(u64, usize)> = self.ahead.sources.iter().copied().collect();
        let tw = stack.tile_grid().0;
        let mut todo: Vec<(usize, i32, i32, Rc<GpuSlot>)> = Vec::new();
        for (layer_id, tile_index) in ahead {
            let Some(layer_index) = (0..stack.layer_count()).find(|&i| stack.layer_id(i) == Some(layer_id)) else { continue };
            let Some(slot) = self.source_slot(layer_id, tile_index) else { continue };
            todo.push((layer_index, (tile_index as i32) % tw, (tile_index as i32) / tw, slot));
        }
        self.compare_sources(stack, &todo)
    }

    /// Verification: compare the sources kept in slots (read back from the GPU) with the
    /// document's tiles: every current one (ahead ones are `gpu_verify_ahead`'s), at most
    /// `limit` of them spread over the document. Returns (tiles compared, pixels that differ).
    pub fn gpu_verify_resident(&mut self, stack: &LayerStack, limit: usize) -> (u64, u64) {
        let (tw, th) = stack.tile_grid();
        let mut todo: Vec<(usize, i32, i32, Rc<GpuSlot>)> = Vec::new();
        for layer_index in 0..stack.layer_count() {
            let Some(layer_id) = stack.layer_id(layer_index) else { continue };
            for ty in 0..th {
                for tx in 0..tw {
                    let tile_index = (ty * tw + tx) as usize;
                    if self.ahead.sources.contains(&(layer_id, tile_index)) || !self.source_current(stack, layer_index, tx, ty) {
                        continue;
                    }
                    if let Some(slot) = self.source_slot(layer_id, tile_index) {
                        todo.push((layer_index, tx, ty, slot));
                    }
                }
            }
        }
        let step = todo.len().div_ceil(limit.max(1)).max(1);
        let todo: Vec<_> = todo.into_iter().step_by(step).collect();
        self.compare_sources(stack, &todo)
    }

    /// Read back the source slots of `todo` (layer index, tx, ty, slot) and count the pixels
    /// that differ from the document's tiles.
    fn compare_sources(&mut self, stack: &LayerStack, todo: &[(usize, i32, i32, Rc<GpuSlot>)]) -> (u64, u64) {
        let (mut tiles, mut differing) = (0u64, 0u64);
        for chunk in todo.chunks(64) {
            let slots: Vec<&GpuSlot> = chunk.iter().map(|t| &*t.3).collect();
            let Some(got) = self.gpu.as_mut().and_then(|gpu| gpu.read_slots(&slots)) else { break };
            for ((layer_index, tx, ty, _), got) in chunk.iter().zip(&got) {
                let want: Vec<u32> = match stack.tile_source(*layer_index, *tx, *ty) {
                    Some((_, doc::LayerSource::Pixels(pix))) => pix.to_vec(),
                    Some((_, doc::LayerSource::Colour(colour))) => vec![colour; (doc::TILE * doc::TILE) as usize],
                    _ => vec![0; (doc::TILE * doc::TILE) as usize],
                };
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
    /// `strict`: the view has held still (a check at rest): a deferred refresh's previous
    /// picture is wrong too by then.
    pub fn gpu_verify_frame(&mut self, stack: &LayerStack, drawn: &[(usize, i32, i32, Rc<GpuSlot>)], strict: bool) -> (u64, u64) {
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
        let mut todo: Vec<(usize, i32, i32, &Rc<GpuSlot>, u64)> = Vec::new();
        for (layer_index, tx, ty, slot) in drawn {
            // (A segment held while the next ones are built shows its last pictures; a layer
            // showing an effect preview, what the document does not hold.)
            if self.is_held(*layer_index) || self.previewed(stack, *layer_index) {
                continue;
            }
            let Some(meta) = self.render_meta(stack, *layer_index, *tx, *ty) else { continue };
            let Some(key) = self.shown_key(stack, *layer_index, *tx, *ty) else { continue };
            // (A group formed after a stroke began shows its paint without being marked ahead.)
            let painted = self.merged_layers(stack, *layer_index).iter().any(|&(i, _)| stack.layer_id(i).is_some_and(|id| self.ahead.tiles.contains(&(id, key.tile_index))));
            if self.is_ahead(&key) || painted {
                continue;
            }
            let shown_rev = self.textures.get(&key.at(1 << slot.exp())).map(|e| e.revision);
            if !strict && shown_rev.is_some_and(|r| r != meta.revision) {
                // A deferred refresh showing an older picture: how long does it last, and is it
                // the picture that was on screen before (not one many edits old)?
                let frames = self.verify.stale.entry(key).or_insert(0);
                *frames += 1;
                self.verify.stale_max = self.verify.stale_max.max(*frames);
                let last = self.verify.last_rev.get(&(*layer_index, *tx, *ty)).copied();
                if last.is_some() && last != shown_rev {
                    self.verify.ancient += 1;
                    if self.verify.ancient <= 6 {
                        eprintln!("frame verify: layer {layer_index} tile ({tx},{ty}) shows an old picture (rev {shown_rev:?}; on screen before: {last:?}; now {})", meta.revision);
                    }
                }
                continue;
            }
            self.verify.stale.remove(&key);
            self.verify.last_rev.insert((*layer_index, *tx, *ty), meta.revision);
            todo.push((*layer_index, *tx, *ty, slot, meta.revision));
        }
        // The CPU's pictures, built on all cores and kept while the tile's revision holds (and the
        // filter: the same revision pictured with the other filter is another picture).
        let mut cache = std::mem::take(&mut self.verify.cache);
        if self.verify.smooth != Some(smooth) {
            cache.clear();
            self.verify.smooth = Some(smooth);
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
        // (The layers each merges, worked out here: the closure runs on other threads.)
        let layers: HashMap<usize, Vec<(usize, f64)>> = missing.iter().map(|m| (m.0, self.merged_layers(stack, m.0))).collect();
        let build = |&(l, x, y, e, _): &(usize, i32, i32, u8, u64)| cpu_picture(stack, &layers[&l], x, y, 1 << e, smooth);
        let built = par_map(&missing, build);
        for (m, b) in missing.iter().zip(built) {
            if let Some(b) = b {
                cache.insert((m.0, m.1, m.2, m.3), (m.4, b));
            }
        }
        let slots: Vec<&GpuSlot> = todo.iter().map(|t| &**t.3).collect();
        let Some(got) = self.gpu.as_mut().and_then(|gpu| gpu.read_slots(&slots)) else {
            self.verify.cache = cache;
            return (0, 0);
        };
        let (mut checked, mut bad) = (0u64, 0u64);
        self.verify.frame_stale = drawn.len() - todo.len();
        for (&(layer_index, tx, ty, slot, _), got) in todo.iter().zip(&got) {
            let exp = slot.exp();
            let Some((_, want)) = cache.get(&(layer_index, tx, ty, exp)) else { continue };
            checked += 1;
            let (n, worst) = differs(want, got);
            // (GPU and CPU Lanczos3 round differently by a step or two; a wrong picture differs a
            // lot: in many pixels, or in a few by far, as a thin line missing from a zoomed-out
            // tile.)
            if n * 200 > want.len() || worst > 48 {
                bad += 1;
                self.verify.bad += 1;
                if self.verify.bad <= 12 {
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
        self.verify.cache = cache;
        (checked, bad)
    }

    /// Verification: the last composited frame (see `GpuCanvas::read_last_frame`).
    pub fn gpu_read_last_frame(&self) -> Option<(Vec<u8>, u32, u32)> {
        self.gpu.as_ref()?.read_last_frame()
    }
}
