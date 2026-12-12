//! The ink engine on the GPU: handing a stroke's stamps and sweeps to `gpu_ink`, writing the
//! pixels that come back into the document, and falling back to the CPU when the device fails.

use super::*;

impl Dabs {
    /// The device failed: bring the stroke alpha home into the CPU accumulator and stay on the
    /// CPU kernels for the rest of the stroke.
    pub(super) fn abandon_gpu(&mut self, doc: &mut Doc, mut engine: crate::brush::gpu_ink::GpuBrushEngine) {
        // Results that did come back are older than anything the CPU stamps from here on: put
        // them in the picture first, so they can never overwrite newer rows afterwards.
        let _ = engine.collect(crate::gpu_readback::Collect::All, &mut |rect: &IRect, painted: &[u32], spans: &[u32]| {
            write_back_spans(doc, rect, painted, spans);
        });
        let tile_px = (TILE * TILE) as usize;
        if let Ok(tiles) = engine.download_alpha() {
            for (tile, words) in tiles {
                let acc = self.acc[tile].get_or_insert_with(|| vec![0u16; tile_px].into_boxed_slice());
                for (slot, &v) in acc.iter_mut().zip(&words) {
                    *slot = (*slot).max(v.min(65535) as u16);
                }
            }
        }
        self.gpu_failed = true;
    }

    /// The GPU path. Returns false (with the engine dropped and the stroke alpha recovered into
    /// the CPU accumulator) if anything on the device failed; the caller then stamps on the CPU.
    ///
    /// Per call the CPU does work proportional to what is new: it uploads the tiles this stroke
    /// has not touched yet (once each), plans compact chunks, queues them on the device and
    /// writes back only the spans of pixels whose alpha rose. No per-pixel CPU loop over the
    /// brush footprint remains, and no wait for the device: the pixels of a submit are written
    /// when its readback completes (a later call, `Stroke::poll`, or `Stroke::finish`).
    pub(super) fn stamp_gpu(&mut self, doc: &mut Doc, st: &BrushProgram, dabs: &[Footprint]) -> bool {
        let Some(mut engine) = self.gpu.take() else { return false };

        // Footprints (clipped to the canvas) and the mask each dab needs. The GPU generates and
        // caches masks itself; only the bucket (resolution) matters here.
        let (w, h) = (self.w, self.h);
        self.gpu_kept.clear();
        let (mut ox, mut oy) = (i32::MAX, i32::MAX);
        for f in dabs {
            let (rect, mask) = match f {
                Footprint::Stamp(d) if d.strength > 0.0 => {
                    let size = brush_px(d.size);
                    let Some(rect) = dab_rect(d, size, w, h) else { continue };
                    (rect, if st.contour_smoothing && st.roundness < 1.0 && st.plain_tip() && d.angle == 0.0 && size <= MASK_MAX { mask_dim(size) } else { 0 })
                }
                Footprint::Stamp(_) => continue,
                Footprint::Sweep { rect, .. } => (*rect, 0),
            };
            ox = ox.min(rect.x0);
            oy = oy.min(rect.y0);
            self.gpu_kept.push((rect, mask, *f));
        }
        if self.gpu_kept.is_empty() {
            self.gpu = Some(engine);
            return true;
        }
        self.gpu_dabs.clear();
        self.gpu_rows.clear();
        for (_, _, f) in &self.gpu_kept {
            self.gpu_dabs.push(match *f {
                Footprint::Stamp(d) => {
                    crate::brush::gpu_ink::GpuDab::new(d.x - ox as f64, d.y - oy as f64, brush_px(d.size), d.angle, d.strength, d.flow)
                }
                Footprint::Sweep { rect, first, .. } => {
                    let rows = &self.sweep_rows[first..first + (rect.y1 - rect.y0) as usize];
                    let at = self.gpu_rows.len();
                    self.gpu_rows.extend(rows.iter().map(|r| [r[0] - ox, r[1] - ox, r[2] - ox, r[3] - ox]));
                    crate::brush::gpu_ink::GpuDab::sweep(rect.y0 - oy, at, rows.len())
                }
            });
        }

        // Group consecutive dabs into compact chunks. A long pointer jump would otherwise be one
        // huge, mostly empty bounding box; a chunk may not mix mask resolutions; a chunk holds at
        // most MAX_GPU_DABS dabs; and a chunk taller than the pixel budget is cut into bands.
        self.gpu_chunks.clear();
        let mut start = 0;
        while start < self.gpu_kept.len() {
            let (mut rect, mut mask, _) = self.gpu_kept[start];
            let mut biggest = rect_area(&rect);
            let mut end = start + 1;
            while end < self.gpu_kept.len() && end - start < crate::brush::gpu_ink::MAX_GPU_DABS {
                let (next, next_mask, _) = self.gpu_kept[end];
                if mask != 0 && next_mask != 0 && mask != next_mask {
                    break;
                }
                let single = rect_area(&next).max(biggest);
                let merged = IRect {
                    x0: rect.x0.min(next.x0),
                    y0: rect.y0.min(next.y0),
                    x1: rect.x1.max(next.x1),
                    y1: rect.y1.max(next.y1),
                };
                if rect_area(&merged) > single * 2 + 4096 {
                    break;
                }
                rect = merged;
                biggest = single;
                if mask == 0 {
                    mask = next_mask;
                }
                end += 1;
            }
            let width = (rect.x1 - rect.x0).max(1) as usize;
            let rows = (crate::brush::gpu_ink::MAX_GPU_PIXELS / width).max(1) as i32;
            let mut y = rect.y0;
            while y < rect.y1 {
                let y1 = y.saturating_add(rows).min(rect.y1);
                self.gpu_chunks.push(crate::brush::gpu_ink::Chunk {
                    rect: IRect { x0: rect.x0, y0: y, x1: rect.x1, y1 },
                    dabs: start..end,
                    mask_dim: mask,
                });
                y = y1;
            }
            start = end;
        }

        // Make every tile under the chunks resident. A tile is uploaded once per stroke: its
        // pre-stroke pixels, and the stroke alpha if an earlier CPU stamp already built some.
        let tw = self.tw;
        let tile_px = (TILE * TILE) as usize;
        let mut failed = false;
        'resident: for chunk in &self.gpu_chunks {
            let r = chunk.rect;
            for ty in r.y0 / TILE..=(r.y1 - 1) / TILE {
                for tx in r.x0 / TILE..=(r.x1 - 1) / TILE {
                    let tile = (ty * tw + tx) as usize;
                    if engine.is_resident(tile) {
                        continue;
                    }
                    self.gpu_tile.resize(tile_px, 0);
                    for ly in 0..TILE {
                        let from = (ly * TILE) as usize;
                        doc.read_row(ty * TILE + ly, tx * TILE, &mut self.gpu_tile[from..from + TILE as usize], true);
                    }
                    let seed = self.acc[tile].as_deref();
                    if engine.upload_tile(tile, &self.gpu_tile, seed).is_err() {
                        failed = true;
                        break 'resident;
                    }
                }
            }
        }

        let result = if failed {
            Err(())
        } else {
            // Queues the work. Whatever earlier submits have finished meanwhile is written back
            // too (oldest first); the rest arrives through `collect`.
            let round_seed = doc.stroke_seed();
            let mut visit = |rect: &IRect, painted: &[u32], spans: &[u32]| {
                write_back_spans(doc, rect, painted, spans);
            };
            engine.run((ox, oy), &self.gpu_dabs, &self.gpu_rows, &self.gpu_chunks, st, &self.flow_lut, round_seed, &mut visit)
        };

        match result {
            Ok(()) => {
                self.gpu = Some(engine);
                true
            }
            Err(()) => {
                // Bring the stroke alpha home so the CPU kernels continue seamlessly, then give
                // up on the device for the rest of this stroke.
                self.abandon_gpu(doc, engine);
                false
            }
        }
    }
}

/// Write the rows one GPU chunk changed back into the document. `spans` holds, per row of `rect`,
/// `[~min_x, max_x + 1]` relative to the rectangle (0 = nothing changed there). Returns true if
/// any row was written.
pub(super) fn write_back_spans(doc: &mut Doc, rect: &IRect, painted: &[u32], spans: &[u32]) -> bool {
    let bw = (rect.x1 - rect.x0) as usize;
    let mut wrote = false;
    for ry in 0..(rect.y1 - rect.y0) as usize {
        let (lo, hi) = (spans[ry * 2], spans[ry * 2 + 1]);
        if lo == 0 || hi == 0 {
            continue;
        }
        let xa = rect.x0 + (u32::MAX - lo) as i32;
        let xb = rect.x0 + hi as i32;
        if xb <= xa {
            continue;
        }
        let from = ry * bw + (xa - rect.x0) as usize;
        doc.write_row(rect.y0 + ry as i32, xa, &painted[from..from + (xb - xa) as usize]);
        wrote = true;
    }
    wrote
}
