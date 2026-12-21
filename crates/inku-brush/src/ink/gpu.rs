//! The ink engine on the GPU: handing a stroke's stamps and sweeps to `gpu_ink`, writing the
//! pixels that come back into the document, and ending the stroke if the device fails.

use super::*;

impl Dabs {
    /// The device failed: write what did come back into the document and end the stroke there
    /// (later dabs draw nothing).
    pub(super) fn abandon_gpu(&mut self, doc: &mut Doc, mut engine: crate::gpu_ink::GpuBrushEngine) {
        let _ = engine.collect(crate::readback::Collect::All, &mut |rect: &IRect, painted: &[u32], spans: &[u32]| {
            write_back_spans(doc, rect, painted, spans);
        });
        inku_diag::log::warn("GPU brush failed; the stroke ends here");
        self.gpu_failed = true;
    }

    /// The GPU path. If anything on the device fails the engine is dropped and the stroke ends.
    ///
    /// Per call the CPU does work proportional to what is new: it uploads the tiles this stroke
    /// has not touched yet (once each), plans compact chunks, queues them on the device and
    /// writes back only the spans of pixels whose alpha rose (or, past the readback budget, the
    /// changed tiles once for many events: `gpu_ink`). No per-pixel CPU loop over the brush
    /// footprint remains, and no wait for the device: the pixels are written when their
    /// readback completes (a later call, `Stroke::poll`, or `Stroke::finish`).
    pub(super) fn stamp_gpu(&mut self, doc: &mut Doc, st: &BrushProgram, dabs: &[Footprint]) {
        let Some(mut engine) = self.gpu.take() else { return };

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
            return;
        }
        self.gpu_dabs.clear();
        self.gpu_rows.clear();
        for (_, _, f) in &self.gpu_kept {
            self.gpu_dabs.push(match *f {
                Footprint::Stamp(d) => {
                    crate::gpu_ink::GpuDab::new(d.x - ox as f64, d.y - oy as f64, brush_px(d.size), d.angle, d.strength, d.flow)
                }
                Footprint::Sweep { rect, first, .. } => {
                    let rows = &self.sweep_rows[first..first + (rect.y1 - rect.y0) as usize];
                    let at = self.gpu_rows.len();
                    self.gpu_rows.extend(rows.iter().map(|r| [r[0] - ox, r[1] - ox, r[2] - ox, r[3] - ox]));
                    crate::gpu_ink::GpuDab::sweep(rect.y0 - oy, at, rows.len())
                }
            });
        }

        // Group consecutive stamps into compact chunks. A long pointer jump would otherwise be one
        // huge, mostly empty bounding box; a chunk may not mix mask resolutions; a chunk holds at
        // most MAX_GPU_DABS dabs; and a chunk taller than the pixel budget is cut into bands.
        // (Sweeps are cut to size already, `queue_sweeps`: a chunk each.)
        self.gpu_chunks.clear();
        let mut start = 0;
        while start < self.gpu_kept.len() {
            let (mut rect, mut mask, first) = self.gpu_kept[start];
            let stamp = matches!(first, Footprint::Stamp(_));
            let mut biggest = rect_area(&rect);
            let mut end = start + 1;
            while stamp && end < self.gpu_kept.len() && end - start < crate::gpu_ink::MAX_GPU_DABS {
                let (next, next_mask, footprint) = self.gpu_kept[end];
                if matches!(footprint, Footprint::Sweep { .. }) {
                    break;
                }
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
            let rows = (crate::gpu_ink::MAX_GPU_PIXELS / width).max(1) as i32;
            let mut y = rect.y0;
            while y < rect.y1 {
                let y1 = y.saturating_add(rows).min(rect.y1);
                self.gpu_chunks.push(crate::gpu_ink::Chunk {
                    rect: IRect { x0: rect.x0, y0: y, x1: rect.x1, y1 },
                    dabs: start..end,
                    mask_dim: mask,
                });
                y = y1;
            }
            start = end;
        }

        // Make every tile under the chunks resident. A tile is uploaded once per stroke: its
        // pre-stroke pixels.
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
                    if engine.upload_tile(tile, &self.gpu_tile).is_err() {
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
            Ok(()) => self.gpu = Some(engine),
            Err(()) => self.abandon_gpu(doc, engine),
        }
    }
}

/// Write the rows one GPU chunk changed back into the document. `spans` holds, per row of `rect`,
/// `[~min_x, max_x + 1]` relative to the rectangle (0 = nothing changed there). Returns true if
/// any row was written.
pub(super) fn write_back_spans(doc: &mut dyn inku_doc::PixelSink, rect: &IRect, painted: &[u32], spans: &[u32]) -> bool {
    let bw = (rect.x1 - rect.x0) as usize;
    // Whole rows (a readback of changed tiles, `GpuBrushEngine::resolve`): one write.
    if bw > 0 && spans.as_chunks::<2>().0.iter().all(|&[lo, hi]| lo == u32::MAX && hi as usize == bw) {
        doc.write_rect(*rect, painted);
        return true;
    }
    let rows: Vec<(i32, i32)> = spans
        .as_chunks::<2>()
        .0
        .iter()
        .take((rect.y1 - rect.y0).max(0) as usize)
        .map(|&[lo, hi]| if lo == 0 || hi == 0 { (0, 0) } else { (rect.x0 + (u32::MAX - lo) as i32, rect.x0 + hi as i32) })
        .collect();
    let wrote = rows.iter().any(|&(xa, xb)| xa < xb);
    if wrote {
        doc.write_spans(*rect, painted, &rows);
    }
    wrote
}
