//! The ink engine: every brush but the Blend tool, on one raster path.
//!
//! What a step of the stroke covers comes in two kinds of footprint (`Footprint`), chosen by what
//! the brush is (`BrushProgram::sweeps`), never by its size or the device:
//!   * Sweeps: a hard, plain brush covers exactly the shape swept between two samples (`raster`:
//!     the convex hull of the two footprints), computed on the CPU as row spans of only the
//!     pixels the step adds. Gap-free and the same however the stroke is sampled.
//!   * Stamps: every other brush is stamped along the path (see "The stamps" below).
//! Both raise the same stroke alpha and are repainted the same way, by the GPU kernel or by its
//! CPU reference twin, so a stroke may move to the GPU mid-way without a seam.
//!
//! GPU strokes keep their stroke alpha and pre-stroke pixels resident on the device (see `gpu_ink.rs`):
//! a pointer event's dabs are planned into compact chunks, tiles are uploaded once per stroke, and
//! only the spans of pixels whose alpha rose are written back into the document. The write-back is
//! asynchronous: a pointer event queues its work and returns, and the pixels land when the device
//! has finished (in `add`/`end_batch` of a later event, in `Stroke::poll` once per frame, or in
//! `Stroke::finish`, which the owner must call before the stroke is committed to history).
//!
//! The stamps
//!   * Stamps are placed at an exact distance along the path (carried across pointer events), so
//!     the line looks the same however fast the pen moves or however often it is sampled.
//!   * Each stamp's coverage is computed analytically for circles (exact at any subpixel
//!     position) or from a cached supersampled mask for other shapes.
//!   * A stroke keeps one 16-bit "stroke alpha" per pixel (`Dabs::acc`): with flow 100% a stamp
//!     can only raise it to its own coverage (an even stroke, like Procreate); with less flow
//!     stamps add up (airbrush build-up). The stroke is then *repainted from the pixels it began
//!     on*, at that alpha and in the brush's blend mode. Repainting from a fixed start is what
//!     makes blend modes (multiply, overlay...) safe: a pixel is never multiplied twice.

use super::engine::{gpu_allowed, Engine, MAX_STAMPS_PER_SEGMENT};
use super::dynamics::Sample;
use super::tip::*;
use crate::{
    blend::{pack_at, threshold, Paint},
    brush::preset::{BrushDirection, DEFAULT_SPACING},
    brush::program::BrushProgram,
    doc::{Doc, TILE},
    raster::{square_sweep, IRect, RoundBrush},
};

/// What one queued step covers (see the module notes).
#[derive(Clone, Copy)]
pub(super) enum Footprint {
    Stamp(Dab),
    /// A swept step: rows `first..` of `Dabs::sweep_rows`, one per row of `rect` (the bounds of
    /// its spans), fully covered in their spans. `size` is the brush's.
    Sweep { rect: IRect, first: usize, size: i32 },
}

impl Footprint {
    /// Big enough to be worth the GPU?
    fn big(&self) -> bool {
        let min = crate::brush::gpu_ink::min_gpu_brush_size();
        match self {
            Footprint::Stamp(d) => d.strength > 0.0 && brush_px(d.size) >= min,
            Footprint::Sweep { size, .. } => *size >= min,
        }
    }
}



// ---- the dab engine ---------------------------------------------------------------------------

/// The dab engine (see the module notes).
pub(super) struct Dabs {
    w: i32,
    h: i32,
    /// Canvas size in tiles.
    tw: i32,
    /// The stroke alpha (0..=65535) of every pixel, in tiles of `TILE` x `TILE`, allocated where
    /// the stroke goes.
    acc: Vec<Option<Box<[u16]>>>,
    last: Option<Dab>,
    /// Distance along the path from the last stamp to where the next one goes.
    remain: f64,
    mask: Option<Mask>,
    /// Per-stamp build-up table: `1 - (1 - a)^k` for `a` in 0..=1 (1024 steps).
    flow_lut: Vec<f32>,
    /// Bits of the spacing `flow_lut` was made for.
    lut_key: u64,
    /// Which way the footprint points (follow the stroke, or random).
    turning: Turning,
    // Scratch, reused so a stamp allocates nothing.
    cov: Vec<f32>,
    alpha: Vec<f32>,
    row_span: Vec<(i32, i32)>,
    base: Vec<u32>,
    out: Vec<u32>,
    /// Canvas height in tiles.
    th: i32,
    /// Per-stroke GPU engine (device and masks are shared process-wide; stroke alpha lives here).
    pub(super) gpu: Option<crate::brush::gpu_ink::GpuBrushEngine>,
    /// Hand GPU results to the canvas on the GPU too (see `Stroke::set_gpu_capture`).
    gpu_capture: bool,
    /// Set after a GPU failure: the rest of the stroke stays on the CPU kernels.
    gpu_failed: bool,
    /// Footprints generated so far and not yet stamped, and the rows of their sweeps.
    batch: Vec<Footprint>,
    sweep_rows: Vec<[i32; 4]>,
    /// Sweeps: the last footprint square, the round shape's outline cache, scratch spans.
    sweep_last: Option<IRect>,
    round: Option<RoundBrush>,
    sweep_spans: Vec<(i32, i32, i32)>,
    /// While true, `add` only queues dabs; `flush` stamps them (see `Stroke::begin_batch`).
    defer: bool,
    /// Reused planning/upload scratch for the GPU path.
    gpu_kept: Vec<(IRect, i32, Footprint)>,
    gpu_dabs: Vec<crate::brush::gpu_ink::GpuDab>,
    gpu_rows: Vec<[i32; 4]>,
    gpu_chunks: Vec<crate::brush::gpu_ink::Chunk>,
    gpu_tile: Vec<u32>,
}

/// Distance between stamps (px).
fn spacing_px(st: &BrushProgram, size: f64) -> f64 {
    (st.spacing * size).max(0.5)
}

impl Dabs {
    pub(super) fn new(w: i32, h: i32) -> Self {
        let tw = (w + TILE - 1) / TILE;
        let th = (h + TILE - 1) / TILE;
        Dabs {
            w,
            h,
            tw,
            acc: (0..(tw.max(0) * th.max(0))).map(|_| None).collect(),
            last: None,
            remain: 0.0,
            mask: None,
            flow_lut: Vec::new(),
            lut_key: 0,
            turning: Turning::new(),
            cov: Vec::new(),
            alpha: Vec::new(),
            row_span: Vec::new(),
            base: Vec::new(),
            out: Vec::new(),
            th,
            gpu: None,
            gpu_capture: false,
            gpu_failed: false,
            batch: Vec::new(),
            sweep_rows: Vec::new(),
            sweep_last: None,
            round: None,
            sweep_spans: Vec::new(),
            defer: false,
            gpu_kept: Vec::new(),
            gpu_dabs: Vec::new(),
            gpu_rows: Vec::new(),
            gpu_chunks: Vec::new(),
            gpu_tile: Vec::new(),
        }
    }

    pub(super) fn add(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample) {
        if st.sweeps() {
            self.sweep(doc, st, x, y, s);
            return;
        }
        let turns = st.turns();
        // What the pen turns the footprint by (its lean or barrel, through the dynamics).
        let offset = if turns { st.angle_at(s) } else { 0.0 };
        let cur = Dab { x, y, size: st.width(s).max(1.0), strength: st.opacity_factor(s), angle: 0.0, flow: st.flow_at(s) };
        let Some(prev) = self.last else {
            // (The very first stamp has no direction to follow yet: it is upright, or random.)
            let angle = offset + if turns && st.direction == BrushDirection::Random { self.turning.random() } else { 0.0 };
            let cur = Dab { angle, ..cur };
            self.batch.push(Footprint::Stamp(cur));
            self.last = Some(cur);
            self.remain = spacing_px(st, cur.size);
            if !self.defer {
                self.flush(doc, st);
            }
            return;
        };
        let dist = (cur.x - prev.x).hypot(cur.y - prev.y);
        if dist < 1e-3 {
            // No movement. The brush may still have grown (more pressure, a resize mid-stroke):
            // stamp it again where it is, at once. A smaller or lighter brush changes nothing
            // (it lies inside what is already down); the next real move starts from `prev`.
            let grew = brush_px(cur.size) > brush_px(prev.size) || cur.strength > prev.strength + 1e-3 || cur.flow > prev.flow + 1e-3;
            if grew {
                let dab = Dab { size: cur.size.max(prev.size), strength: cur.strength.max(prev.strength), flow: cur.flow.max(prev.flow), ..prev };
                self.batch.push(Footprint::Stamp(dab));
                self.last = Some(dab);
                if !self.defer {
                    self.flush(doc, st);
                }
            }
            return;
        }
        if turns && st.direction == BrushDirection::Follow {
            self.turning.follow(cur.x - prev.x, cur.y - prev.y);
        }
        // Stamps go at exact distances along the path: `at` is how far along this segment the
        // next one is, and what is left over carries into the next segment.
        let mut at = self.remain;
        let mut count = 0;
        while at <= dist && count < MAX_STAMPS_PER_SEGMENT {
            let t = at / dist;
            let lerp = |a: f64, b: f64| a + (b - a) * t;
            let size = lerp(prev.size, cur.size);
            let angle = offset
                + match (turns, st.direction) {
                    (true, BrushDirection::Random) => self.turning.random(),
                    (true, BrushDirection::Follow) => self.turning.heading(),
                    _ => 0.0,
                };
            let dab = Dab {
                x: lerp(prev.x, cur.x),
                y: lerp(prev.y, cur.y),
                size,
                strength: lerp(prev.strength, cur.strength),
                angle,
                flow: lerp(prev.flow, cur.flow),
            };
            self.batch.push(Footprint::Stamp(dab));
            at += spacing_px(st, size);
            count += 1;
        }
        self.remain = if count >= MAX_STAMPS_PER_SEGMENT { spacing_px(st, cur.size) } else { at - dist };
        self.last = Some(cur);
        if !self.defer {
            self.flush(doc, st);
        }
    }

    /// A step of a brush that `sweeps`: the pixels the footprint adds moving here, exactly.
    fn sweep(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample) {
        let r = IRect::square(x, y, brush_px(st.width(s)));
        if self.sweep_last == Some(r) {
            return; // would change nothing
        }
        let mut spans = std::mem::take(&mut self.sweep_spans);
        spans.clear();
        if st.roundness > 0.0 {
            if self.round.as_ref().is_none_or(|b| b.roundness() != st.roundness) {
                self.round = Some(RoundBrush::new(st.roundness));
            }
            if let Some(round) = self.round.as_mut() {
                round.sweep(self.sweep_last, r, self.w, self.h, &mut spans);
            }
        } else {
            square_sweep(self.sweep_last, r, self.w, self.h, &mut spans);
        }
        self.sweep_last = Some(r);
        self.queue_sweep(&spans, r.x1 - r.x0);
        self.sweep_spans = spans;
        if !self.defer {
            self.flush(doc, st);
        }
    }

    /// Queue `spans` ((row, x0, x1), sorted by row, at most two per row) as sweeps: bands of
    /// consecutive rows, cut where a band's bounds would grow much bigger than what it covers.
    /// (A diagonal step adds an L of a right and a bottom edge: one box around both would be the
    /// whole brush, for the GPU to evaluate and read back at every sample.)
    fn queue_sweep(&mut self, spans: &[(i32, i32, i32)], size: i32) {
        let mut i = 0;
        while i < spans.len() {
            let y0 = spans[i].0;
            let first = self.sweep_rows.len();
            let (mut x0, mut x1, mut y1, mut covered) = (i32::MAX, i32::MIN, y0, 0i64);
            while i < spans.len() {
                // The spans of the next row.
                let y = spans[i].0;
                let mut j = i;
                let (mut rx0, mut rx1, mut len) = (i32::MAX, i32::MIN, 0i64);
                while j < spans.len() && spans[j].0 == y {
                    rx0 = rx0.min(spans[j].1);
                    rx1 = rx1.max(spans[j].2);
                    len += (spans[j].2 - spans[j].1) as i64;
                    j += 1;
                }
                let (nx0, nx1) = (x0.min(rx0), x1.max(rx1));
                let area = (nx1 - nx0) as i64 * (y + 1 - y0) as i64;
                if y > y0 && (y != y1 || area > 2 * (covered + len) + 4096) {
                    break; // (a gap in the rows, or the band would be mostly empty)
                }
                let mut row = [0; 4];
                for (k, &(_, a, b)) in spans[i..j].iter().enumerate() {
                    debug_assert!(k < 2, "a sweep has at most two spans a row");
                    if k < 2 {
                        row[2 * k] = a;
                        row[2 * k + 1] = b;
                    }
                }
                self.sweep_rows.push(row);
                (x0, x1, y1, covered) = (nx0, nx1, y + 1, covered + len);
                i = j;
            }
            self.batch.push(Footprint::Sweep { rect: IRect { x0, y0, x1, y1 }, first, size });
        }
    }

    /// Stamp the queued dabs (nothing happens when none are queued).
    pub(super) fn flush(&mut self, doc: &mut Doc, st: &BrushProgram) {
        if self.batch.is_empty() {
            return;
        }
        let mut batch = std::mem::take(&mut self.batch);
        self.stamp_batch(doc, st, &batch);
        batch.clear();
        self.batch = batch;
        self.sweep_rows.clear();
    }

    /// Stamp a run of dabs: on the GPU when a device is ready and the brush is large, otherwise
    /// (or if the device fails) with the reference CPU kernel.
    ///
    /// Once a stroke owns a GPU engine, every later dab goes to it whatever its size: the stroke
    /// alpha then lives on the GPU only, so mixing in CPU stamps would let the two diverge. A
    /// stroke that starts small and grows is seeded from the CPU alpha tile by tile.
    fn stamp_batch(&mut self, doc: &mut Doc, st: &BrushProgram, dabs: &[Footprint]) {
        if dabs.is_empty() {
            return;
        }
        self.ensure_flow_lut(st);
        if self.gpu.is_none() && !self.gpu_failed && gpu_allowed() && dabs.iter().any(Footprint::big) {
            self.gpu = crate::brush::gpu_ink::GpuBrushEngine::try_new(self.tw as u32, self.th as u32);
            if let Some(engine) = self.gpu.as_mut() {
                engine.set_capture(self.gpu_capture);
            }
        }
        if self.gpu.is_some() && self.stamp_gpu(doc, st, dabs) {
            return;
        }
        // Compatibility path (small brushes, no device, or a GPU failure): the reference kernel
        // with all existing shape, flow, blend and dithering behaviour.
        for &f in dabs {
            match f {
                Footprint::Stamp(dab) => self.stamp_cpu(doc, st, dab),
                Footprint::Sweep { rect, first, .. } => self.sweep_cpu(doc, st, rect, first),
            }
        }
    }

    /// The per-stamp build-up table for this spacing (see `flow_lut`).
    fn ensure_flow_lut(&mut self, st: &BrushProgram) {
        if self.lut_key != st.spacing.to_bits() || self.flow_lut.is_empty() {
            // Closer stamps overlap more, so each is scaled to keep the build-up per distance
            // the same whatever the spacing.
            let k = (st.spacing / DEFAULT_SPACING).clamp(0.25, 25.0);
            self.flow_lut = (0..1024).map(|i| (1.0 - (1.0 - i as f64 / 1023.0).powf(k)) as f32).collect();
            self.lut_key = st.spacing.to_bits();
        }
    }


    /// The device failed: bring the stroke alpha home into the CPU accumulator and stay on the
    /// CPU kernels for the rest of the stroke.
    fn abandon_gpu(&mut self, doc: &mut Doc, mut engine: crate::brush::gpu_ink::GpuBrushEngine) {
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
    fn stamp_gpu(&mut self, doc: &mut Doc, st: &BrushProgram, dabs: &[Footprint]) -> bool {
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

    fn stamp_cpu(&mut self, doc: &mut Doc, st: &BrushProgram, d: Dab) {
        let size = brush_px(d.size);
        let half = size as f64 * 0.5;
        let strength = d.strength.clamp(0.0, 1.0) as f32;
        if strength <= 0.0 {
            return;
        }
        let (sin, cos) = d.angle.sin_cos();
        // The pixel bounds include fractional edge pixels. A turned square extends further by
        // half * (|cos| + |sin|); its individual coverage is sampled in the brush's own axes.
        let (bx0, by0, bx1, by1) = if d.angle != 0.0 {
            let e = half * (cos.abs() + sin.abs());
            ((d.x - e).floor() as i32, (d.y - e).floor() as i32, (d.x + e).ceil() as i32, (d.y + e).ceil() as i32)
        } else {
            let (left, top) = (d.x - half, d.y - half);
            (left.floor() as i32, top.floor() as i32, (left + size as f64).ceil() as i32, (top + size as f64).ceil() as i32)
        };
        let r = IRect { x0: bx0.max(0), y0: by0.max(0), x1: bx1.min(self.w), y1: by1.min(self.h) };
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return;
        }
        let bw = (r.x1 - r.x0) as usize;
        let bh = (r.y1 - r.y0) as usize;

        let mut cov = std::mem::take(&mut self.cov);
        coverage(st, &d, size, r, &mut self.mask, &mut cov);
        if st.grain.strength > 0.0 {
            // The paper's grain, fixed to the canvas (see `texture`).
            let (strength, inv) = (st.grain.strength as f32, (1.0 / st.grain.scale) as f32);
            for y in r.y0..r.y1 {
                let row = &mut cov[(y - r.y0) as usize * bw..][..bw];
                for (i, c) in row.iter_mut().enumerate() {
                    *c *= crate::brush::texture::grain_factor(r.x0 + i as i32, y, strength, inv);
                }
            }
        }

        // Raise the stroke alpha under the stamp, remembering what changed on each row.
        let flow = d.flow.clamp(0.01, 1.0) as f32;
        let mut alpha = std::mem::take(&mut self.alpha);
        alpha.clear();
        alpha.resize(bw * bh, 0.0);
        let mut spans = std::mem::take(&mut self.row_span);
        spans.clear();
        spans.resize(bh, (i32::MAX, i32::MIN));
        let inv = 1.0 / 65535.0;
        let tw = self.tw;
        for y in r.y0..r.y1 {
            let ry = (y - r.y0) as usize;
            let mut x = r.x0;
            while x < r.x1 {
                let tx = x / TILE;
                let seg_end = r.x1.min((tx + 1) * TILE);
                let tile = self.acc[((y / TILE) * tw + tx) as usize]
                    .get_or_insert_with(|| vec![0u16; (TILE * TILE) as usize].into_boxed_slice());
                let row0 = ((y % TILE) * TILE) as usize;
                for xx in x..seg_end {
                    let i = ry * bw + (xx - r.x0) as usize;
                    let slot = &mut tile[row0 + (xx % TILE) as usize];
                    let old = *slot as f32 * inv;
                    let c = cov[i];
                    let mut now = old;
                    if c > 0.0 {
                        let af = (c * strength).min(1.0) * flow;
                        let amax = old.max(af);
                        let raised = if flow >= 1.0 {
                            amax
                        } else {
                            let ak = self.flow_lut[(af * 1023.0 + 0.5) as usize];
                            let built = old + ak * (1.0 - old);
                            amax + (built - amax) * (1.0 - flow)
                        };
                        let q = (raised.min(1.0) * 65535.0 + 0.5) as u16;
                        if q > *slot {
                            *slot = q;
                            now = q as f32 * inv;
                            let s = &mut spans[ry];
                            s.0 = s.0.min(xx);
                            s.1 = s.1.max(xx + 1);
                        }
                    }
                    alpha[i] = now;
                }
                x = seg_end;
            }
        }

        // Repaint what changed, from the pixels the stroke started on.
        let paint = Paint::new(st.paint_mode, st.pixel, st.direct);
        let opacity = st.alpha as f32 / 255.0;
        let seed = doc.stroke_seed();
        let mut base = std::mem::take(&mut self.base);
        let mut out = std::mem::take(&mut self.out);
        for y in r.y0..r.y1 {
            let ry = (y - r.y0) as usize;
            let (xa, xb) = spans[ry];
            if xa >= xb {
                continue;
            }
            let n = (xb - xa) as usize;
            base.clear();
            base.resize(n, 0);
            doc.read_row(y, xa, &mut base, true);
            let from = ry * bw + (xa - r.x0) as usize;
            out.clear();
            for i in 0..n {
                let a = alpha[from + i] * opacity;
                let t = threshold(xa + i as i32, y, seed);
                out.push(if a < 0.001 { base[i] } else { pack_at(paint.over(base[i], a), t) });
            }
            doc.write_row(y, xa, &out);
        }
        self.cov = cov;
        self.alpha = alpha;
        self.row_span = spans;
        self.base = base;
        self.out = out;
    }
}

impl Engine for Dabs {
    fn draw(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample, batching: bool) {
        self.defer = batching;
        self.add(doc, st, x, y, s);
    }

    fn end_batch(&mut self, doc: &mut Doc, st: &BrushProgram) {
        self.defer = false;
        self.flush(doc, st);
    }

    /// Write finished GPU results into the document. If the device fails while collecting, the
    /// stroke carries on on the CPU.
    fn collect(&mut self, doc: &mut Doc, mode: crate::gpu_readback::Collect) -> bool {
        let Some(mut engine) = self.gpu.take() else { return false };
        let mut wrote = false;
        let result = engine.collect(mode, &mut |rect: &IRect, painted: &[u32], spans: &[u32]| {
            wrote |= write_back_spans(doc, rect, painted, spans);
        });
        match result {
            Ok(()) => self.gpu = Some(engine),
            Err(()) => self.abandon_gpu(doc, engine),
        }
        wrote
    }

    fn has_pending(&self) -> bool {
        self.gpu.as_ref().is_some_and(|g| g.in_flight() > 0)
    }

    fn set_capture(&mut self, on: bool) {
        self.gpu_capture = on;
        if let Some(engine) = self.gpu.as_mut() {
            engine.set_capture(on);
        }
    }

    fn take_outputs(&mut self) -> Vec<crate::brush::gpu_ink::BrushOutput> {
        self.gpu.as_mut().map_or_else(Vec::new, |g| g.take_outputs())
    }

    #[cfg(test)]
    fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    fn is_wet(&self) -> bool {
        false
    }
}

impl Dabs {
    /// The CPU twin of a sweep on the GPU: raise the stroke alpha to full on its spans and
    /// repaint the pixels that rose, from the pixels the stroke began on. Touches only the
    /// pixels of the spans (the new ones), so a huge brush costs a thin strip per step.
    fn sweep_cpu(&mut self, doc: &mut Doc, st: &BrushProgram, rect: IRect, first: usize) {
        const FULL: u16 = 65535;
        let paint = Paint::new(st.paint_mode, st.pixel, st.direct);
        let opacity = st.alpha as f32 / 255.0;
        let seed = doc.stroke_seed();
        let mut base = std::mem::take(&mut self.base);
        let mut out = std::mem::take(&mut self.out);
        for y in rect.y0..rect.y1 {
            let row = self.sweep_rows[first + (y - rect.y0) as usize];
            for (a, b) in [(row[0], row[1]), (row[2], row[3])] {
                if a >= b {
                    continue;
                }
                let (mut lo, mut hi) = (i32::MAX, i32::MIN);
                let mut x = a;
                while x < b {
                    let tx = x / TILE;
                    let seg_end = b.min((tx + 1) * TILE);
                    let tile = self.acc[((y / TILE) * self.tw + tx) as usize]
                        .get_or_insert_with(|| vec![0u16; (TILE * TILE) as usize].into_boxed_slice());
                    let row0 = ((y % TILE) * TILE) as usize;
                    for xx in x..seg_end {
                        let slot = &mut tile[row0 + (xx % TILE) as usize];
                        if *slot < FULL {
                            *slot = FULL;
                            lo = lo.min(xx);
                            hi = hi.max(xx + 1);
                        }
                    }
                    x = seg_end;
                }
                if lo >= hi {
                    continue;
                }
                // Full stroke alpha: the same repaint as a stamp's (`stamp_cpu`).
                let n = (hi - lo) as usize;
                base.clear();
                base.resize(n, 0);
                doc.read_row(y, lo, &mut base, true);
                out.clear();
                out.extend(base.iter().enumerate().map(|(i, &p)| {
                    if opacity < 0.001 { p } else { pack_at(paint.over(p, opacity), threshold(lo + i as i32, y, seed)) }
                }));
                doc.write_row(y, lo, &out);
            }
        }
        self.base = base;
        self.out = out;
    }
}

/// Write the rows one GPU chunk changed back into the document. `spans` holds, per row of `rect`,
/// `[~min_x, max_x + 1]` relative to the rectangle (0 = nothing changed there). Returns true if
/// any row was written.
fn write_back_spans(doc: &mut Doc, rect: &IRect, painted: &[u32], spans: &[u32]) -> bool {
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


#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::dynamics::Sample;
    use crate::blend::BlendMode;
    use crate::tool::Tool;
    use crate::brush::preset::{BrushDirection, BrushPreset};
    use super::super::engine::force_gpu_for_tests;
    use super::super::stroke::Stroke;

    fn stroke_of(opts: BrushPreset) -> (Doc, Stroke) {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        (d, Stroke::new(Tool::Pen.style().with_preset(&opts)))
    }

    #[test]
    fn a_round_dab_leaves_the_corners_of_its_square_alone() {
        let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| o.tip.roundness = 1.0));
        s.add(&mut d, 100.0, 100.0, 1.0); // full pressure: 20 px, from (90, 90) to (110, 110)
        let ink = s.style().pixel;
        assert_eq!(d.pixel_at(100, 100), ink);
        assert_eq!(d.pixel_at(90, 100), ink, "the middle of an edge is in");
        assert_eq!(d.pixel_at(90, 90), 0, "the corner is not");
        assert_eq!(d.pixel_at(109, 109), 0);
    }

    #[test]
    fn changing_brush_size_during_a_stroke_updates_the_next_segment() {
        let (mut d, mut s) = stroke_of(BrushPreset::default());
        s.add(&mut d, 40.0, 40.0, 1.0);
        let widened = s.style().scaled(2.0);
        s.set_style(widened);
        s.add(&mut d, 80.0, 40.0, 1.0);

        let ink = s.style().pixel;
        // The second sample uses a 40px brush rather than the original 20px brush.
        assert_eq!(d.pixel_at(80, 25), ink);
        assert_eq!(d.pixel_at(80, 15), 0);
    }

    #[test]
    fn a_soft_dab_fades_towards_its_edge() {
        let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.0 }));
        s.add(&mut d, 100.0, 100.0, 1.0);
        let a = |x: i32| d.pixel_at(x, 100).to_ne_bytes()[3];
        assert!(a(100) > a(104) && a(104) > a(107) && a(107) > a(109), "{} {} {} {}", a(100), a(104), a(107), a(109));
        assert!(a(100) >= 250);
    }


    #[test]
    fn a_soft_brush_keeps_fractional_position_at_its_edge() {
        let opts = BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.0 });
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 100.25, 100.5, 1.0);
        let alpha = |x: i32| d.pixel_at(x, 100).to_ne_bytes()[3];
        assert_eq!(alpha(90), 0, "the fractional edge should not snap outwards");
        assert!(alpha(91) > 0 && alpha(91) < 255, "the first covered pixel should be antialiased");
        assert!(alpha(100) >= 254, "the core is (all but) solid: {}", alpha(100));
    }

    #[test]
    fn disabling_contour_smoothing_keeps_hard_edge_coverage_binary() {
        let dab = Dab { x: 10.55, y: 10.5, size: 10.0, strength: 1.0, angle: 0.0, flow: 1.0 };
        let rect = IRect { x0: 10, y0: 10, x1: 16, y1: 11 };
        for roundness in [0.5, 1.0] {
            let coverage_at_edge = |contour_smoothing| {
                let style = Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = roundness; o.tip.hardness = 1.0; o.tip.contour_smoothing = contour_smoothing; o.dynamics.size.enabled = false }));
                let mut mask = None;
                let mut out = Vec::new();
                coverage(&style, &dab, 10, rect, &mut mask, &mut out);
                out[5]
            };

            let smoothed = coverage_at_edge(true);
            let crisp = coverage_at_edge(false);
            assert!(smoothed > 0.0 && smoothed < 1.0, "roundness {roundness}: {smoothed}");
            assert_eq!(crisp, 1.0, "roundness {roundness}: a covered pixel must remain fully opaque");
        }
    }

    #[test]
    fn opacity_follows_the_pressure() {
        let opts = BrushPreset::default().with(|o| { o.dynamics.opacity.enabled = true; o.dynamics.opacity.range = Some((0.0, 1.0)) });
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 50.0, 50.0, 0.5); // half the pressure: half the opacity
        // (Rounding is dithered, so 127.5 may land on either side.)
        let a = d.pixel_at(50, 50).to_ne_bytes()[3];
        assert!((a as i32 - 128).abs() <= 1, "{a}");
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 50.0, 50.0, 1.0);
        assert_eq!(d.pixel_at(50, 50).to_ne_bytes()[3], 255);
    }

    #[test]
    fn a_still_brush_that_grows_is_stamped_at_once() {
        // Pressing harder without moving (or resizing mid-stroke) shows the bigger brush right
        // away, not on the next movement.
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().scaled(3.0).with_preset(&BrushPreset::default().with(|o| o.tip.hardness = 0.5));
        let (small, big) = (style.width(&Sample::at(0.1)), style.width(&Sample::at(1.0)));
        assert!(big > small + 8.0, "{small} {big}");
        let probe = (100.0 + (small + big) * 0.25) as i32; // between the two edges
        let mut s = Stroke::new(style);
        s.add(&mut d, 100.0, 100.0, 0.1);
        s.finish(&mut d);
        assert_eq!(d.pixel_at(probe, 100).to_ne_bytes()[3], 0);
        s.add(&mut d, 100.0, 100.0, 1.0);
        s.finish(&mut d);
        assert!(d.pixel_at(probe, 100).to_ne_bytes()[3] > 0);
        // A resize mid-stroke, with the pointer still: `restamp` shows it.
        let bigger = Tool::Pen.style().scaled(5.0).with_preset(&BrushPreset::default().with(|o| o.tip.hardness = 0.5));
        let far = (100.0 + (big + bigger.width(&Sample::at(1.0))) * 0.25) as i32;
        assert_eq!(d.pixel_at(far, 100).to_ne_bytes()[3], 0);
        s.set_style(bigger);
        s.restamp(&mut d);
        s.finish(&mut d);
        assert!(d.pixel_at(far, 100).to_ne_bytes()[3] > 0);
    }

    #[test]
    fn overlapping_dabs_do_not_build_up() {
        // A stroke at 50% opacity is 50% everywhere, however many dabs overlap.
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let mut s = Stroke::new(Tool::Pen.style().with_opacity(0.5).with_preset(&BrushPreset::default().with(|o| o.tip.roundness = 1.0)));
        for i in 0..40 {
            s.add(&mut d, 60.0 + i as f64, 100.0, 1.0);
        }
        let a = d.pixel_at(80, 100).to_ne_bytes()[3];
        assert!((a as i32 - 128).abs() <= 2, "{a}");
    }

    #[test]
    fn a_square_that_follows_the_stroke_turns_with_it() {
        let opts = BrushPreset::default().with(|o| { o.dynamics.size.enabled = false; o.tip.direction = BrushDirection::Follow });
        // Moving along a 45 degree diagonal, the 8 px square turns with it, so its sides run
        // along the line and the band it paints is 8 px wide instead of the upright square's
        // 8 * sqrt(2).
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 40.0, 40.0, 1.0);
        for i in 1..=40 {
            s.add(&mut d, 40.0 + i as f64, 40.0 + i as f64, 1.0);
        }
        let ink = s.style().pixel;
        assert_eq!(d.pixel_at(60, 60), ink, "the line itself is painted");
        // Upright, the same stroke paints a wider band along the diagonal.
        let (mut u, mut us) = stroke_of(BrushPreset::default().with(|o| o.dynamics.size.enabled = false));
        us.add(&mut u, 40.0, 40.0, 1.0);
        for i in 1..=40 {
            us.add(&mut u, 40.0 + i as f64, 40.0 + i as f64, 1.0);
        }
        let count = |doc: &Doc| (0..200).flat_map(|y| (0..200).map(move |x| (x, y))).filter(|&(x, y)| doc.pixel_at(x, y) != 0).count();
        assert!(count(&d) < count(&u), "{} vs {}", count(&d), count(&u));
    }

    #[test]
    fn a_random_direction_still_paints_a_gapless_line() {
        let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.dynamics.size.enabled = false; o.tip.direction = BrushDirection::Random }));
        s.add(&mut d, 20.0, 100.0, 1.0);
        s.add(&mut d, 180.0, 100.0, 1.0);
        assert!((20..=180).all(|x| d.pixel_at(x, 100) != 0));
    }

    #[test]
    fn a_round_brush_ignores_the_direction() {
        let paint = |direction| {
            let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.direction = direction }));
            s.add(&mut d, 30.0, 30.0, 1.0);
            s.add(&mut d, 90.0, 70.0, 1.0);
            (0..200).flat_map(|y| (0..200).map(move |x| (x, y))).map(|(x, y)| d.pixel_at(x, y)).collect::<Vec<_>>()
        };
        let upright = paint(BrushDirection::Fixed);
        assert_eq!(upright, paint(BrushDirection::Random));
        assert_eq!(upright, paint(BrushDirection::Follow));
    }

    #[test]
    fn a_line_has_no_gaps() {
        let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.dynamics.size.enabled = false }));
        s.add(&mut d, 20.0, 100.0, 1.0);
        s.add(&mut d, 180.0, 100.0, 1.0); // one long jump
        assert!((20..=180).all(|x| d.pixel_at(x, 100) != 0));
    }

    fn alpha_at(d: &Doc, x: i32, y: i32) -> u8 {
        d.pixel_at(x, y).to_ne_bytes()[3]
    }

    fn round(opts: BrushPreset) -> BrushPreset {
        opts.with(|o| { o.tip.roundness = 1.0; o.dynamics.size.enabled = false })
    }

    #[test]
    fn flow_below_one_builds_up_and_lower_flow_is_lighter() {
        let paint = |flow: f64| {
            let (mut d, mut s) = stroke_of(round(BrushPreset::default().with(|o| o.ink.flow = flow)));
            for i in 0..60 {
                s.add(&mut d, 60.0 + i as f64, 100.0, 1.0);
            }
            alpha_at(&d, 90, 100)
        };
        let (full, mid, low) = (paint(1.0), paint(0.3), paint(0.1));
        assert_eq!(full, 255);
        assert!(mid > 100 && mid < 255, "{mid}");
        assert!(low < mid, "{low} {mid}");
    }

    #[test]
    fn opacity_caps_a_stroke_whatever_the_flow() {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().with_opacity(0.4).with_preset(&round(BrushPreset::default().with(|o| o.ink.flow = 0.2)));
        let mut s = Stroke::new(style);
        for i in 0..200 {
            s.add(&mut d, 20.0 + i as f64 * 0.5, 100.0, 1.0);
            s.add(&mut d, 20.0 + i as f64 * 0.5, 101.0, 1.0);
        }
        let a = alpha_at(&d, 70, 100) as i32;
        assert!(a <= 103, "40% of 255 is 102; got {a}");
        assert!(a > 60, "{a}");
    }

    #[test]
    fn multiply_does_not_multiply_twice_where_a_stroke_overlaps_itself() {
        let mut d = Doc::white(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().with_color((128, 128, 128)).with_preset(&round(BrushPreset::default().with(|o| o.ink.mode = BlendMode::Multiply)));
        let mut s = Stroke::new(style);
        for i in 0..80 {
            s.add(&mut d, 50.0 + i as f64 * 0.5, 100.0, 1.0);
            s.add(&mut d, 90.0 - i as f64 * 0.5, 100.0, 1.0);
        }
        let [r, g, b, a] = d.pixel_at(70, 100).to_ne_bytes();
        // White times grey is the grey, once: not 64.
        assert!(a == 255 && (r as i32 - 128).abs() <= 1 && (g as i32 - 128).abs() <= 1 && (b as i32 - 128).abs() <= 1, "{r} {g} {b} {a}");
        assert_eq!(d.pixel_at(5, 5), crate::tool::pixel(255, 255, 255, 255), "elsewhere is untouched");
    }

    #[test]
    fn lock_alpha_never_paints_on_blank_paper_and_behind_never_covers() {
        let red = crate::tool::pixel(220, 30, 30, 255);
        let blue = (20u8, 40u8, 220u8);
        let run = |mode: BlendMode| {
            let mut d = Doc::new(200, 100);
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 100, y1: 100 }, red);
            d.begin_stroke();
            let mut s = Stroke::new(Tool::Pen.style().with_color(blue).with_preset(&round(BrushPreset::default().with(|o| o.ink.mode = mode))));
            s.add(&mut d, 60.0, 50.0, 1.0);
            s.add(&mut d, 140.0, 50.0, 1.0);
            d
        };
        let lock = run(BlendMode::LockAlpha);
        assert_eq!(lock.pixel_at(80, 50).to_ne_bytes()[3], 255);
        assert_ne!(lock.pixel_at(80, 50), red, "paint went onto the paint");
        assert_eq!(lock.pixel_at(130, 50), 0, "and none onto the empty paper");
        let behind = run(BlendMode::Behind);
        assert_eq!(behind.pixel_at(80, 50), red, "behind leaves what is there");
        assert_eq!(behind.pixel_at(130, 50), crate::tool::pixel(20, 40, 220, 255), "and fills what is empty");
    }

    #[test]
    fn a_wide_spacing_leaves_gaps_and_a_default_spacing_does_not() {
        let line = |spacing: f64| {
            let (mut d, mut s) = stroke_of(round(BrushPreset::default().with(|o| o.tip.spacing = spacing)));
            s.add(&mut d, 20.0, 100.0, 1.0);
            s.add(&mut d, 180.0, 100.0, 1.0);
            d
        };
        let dotted = line(1.5);
        assert_ne!(dotted.pixel_at(20, 100), 0);
        assert_eq!(dotted.pixel_at(26, 100), 0, "between two dots");
        assert_ne!(dotted.pixel_at(32, 100), 0);
        let solid = line(0.3);
        assert!((20..=180).all(|x| solid.pixel_at(x, 100) != 0));
    }

    #[test]
    fn the_line_does_not_depend_on_how_often_the_pointer_was_sampled() {
        let opts = round(BrushPreset::default().with(|o| { o.tip.hardness = 0.3; o.ink.flow = 0.5 }));
        let (mut a, mut sa) = stroke_of(opts);
        sa.add(&mut a, 30.0, 100.0, 1.0);
        sa.add(&mut a, 130.0, 100.0, 1.0);
        let (mut b, mut sb) = stroke_of(opts);
        for i in 0..=100 {
            sb.add(&mut b, 30.0 + i as f64, 100.0, 1.0);
        }
        let worst = (80..120)
            .flat_map(|y| (20..140).map(move |x| (x, y)))
            .map(|(x, y)| (alpha_at(&a, x, y) as i32 - alpha_at(&b, x, y) as i32).abs())
            .max()
            .unwrap();
        assert!(worst <= 2, "stamps at exact distances: {worst}");
    }

    #[test]
    fn a_soft_low_opacity_stroke_has_no_rings() {
        // At 10% opacity there are only 26 alpha levels; dithering must still make the falloff
        // smooth, with neighbouring pixels never jumping by more than a couple of levels.
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().with_opacity(0.1).scaled(8.0).with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.0; o.dynamics.size.enabled = false }));
        let mut s = Stroke::new(style);
        s.add(&mut d, 100.0, 100.0, 1.0);
        // (With a compute device ready, which another test may have started, this brush is on
        // the GPU and its pixels arrive asynchronously.)
        s.finish(&mut d);
        let row: Vec<i32> = (40..=100).map(|x| alpha_at(&d, x, 100) as i32).collect();
        assert!(row.windows(2).all(|w| (w[1] - w[0]).abs() <= 3), "{row:?}");
        assert!(*row.last().unwrap() >= 24 && row[0] <= 1, "{row:?}");
    }

    #[test]
    fn gpu_brush_readback_may_lag_without_changing_the_picture() {
        crate::gpu::initialize_async();
        for _ in 0..100 {
            if crate::gpu::is_ready() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !crate::gpu::is_ready() {
            eprintln!("no compute device: skipping the GPU brush readback comparison");
            return;
        }
        let paint = |wait_every_event: bool| {
            force_gpu_for_tests(Some(true));
            let mut d = Doc::new(640, 240);
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 640, y1: 240 }, crate::tool::pixel(30, 160, 90, 255));
            let mut style = Tool::Pen.style().with_preset(&BrushPreset::default());
            style.dynamics.size.enabled = false;
            style.default_width = 96.0; // well over the GPU threshold
            let mut s = Stroke::new(style);
            d.begin_stroke();
            s.add(&mut d, 60.0, 120.0, 0.4);
            // A weaving path that overlaps itself, so rows are repainted by several submits and
            // the order the results are applied in matters.
            for i in 1..=120 {
                let t = i as f64 / 120.0;
                s.begin_batch();
                s.add(&mut d, 60.0 + 520.0 * t, 120.0 + 70.0 * (t * 9.0).sin(), 0.4 + 0.6 * t);
                s.end_batch(&mut d);
                if wait_every_event {
                    s.finish(&mut d);
                }
            }
            s.finish(&mut d);
            assert!(!s.has_pending(), "finish leaves nothing in flight");
            d.end_stroke();
            force_gpu_for_tests(None);
            d
        };
        let (lagging, waited) = (paint(false), paint(true));
        for y in 0..240 {
            for x in 0..640 {
                assert_eq!(lagging.pixel_at(x, y), waited.pixel_at(x, y), "pixel ({x}, {y})");
            }
        }
    }

    /// Black glazed over white `n` times at `opacity`, on the GPU or the CPU: the middle pixel.
    fn glaze(opacity: f64, n: i32, gpu: bool) -> u8 {
        force_gpu_for_tests(Some(gpu));
        let mut d = Doc::white(160, 120);
        let mut style = Tool::Pen.style().with_color((0, 0, 0)).with_opacity(opacity)
            .with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.dynamics.size.enabled = false; o.dynamics.opacity.enabled = false }));
        style.default_width = 96.0; // over the GPU threshold
        for _ in 0..n {
            d.begin_stroke();
            let mut s = Stroke::new(style.clone());
            for i in 0..20 {
                s.add(&mut d, 70.0 + i as f64, 60.0, 1.0);
            }
            s.finish(&mut d);
            d.end_stroke();
        }
        force_gpu_for_tests(None);
        d.pixel_at(80, 60).to_ne_bytes()[0]
    }

    #[test]
    fn a_faint_glaze_reaches_its_colour() {
        // Rounding to nearest in every stroke stalled this at 25: a 2% step under half a level
        // was dropped every time. The moving threshold makes the strokes add up as they would
        // exactly (`blend::threshold`).
        let exact = 255.0 * 0.98f64.powi(150);
        let got = glaze(0.02, 150, false) as f64;
        assert!((got - exact).abs() <= 2.0, "got {got}, exact {exact:.1}");
        crate::gpu::initialize_async();
        for _ in 0..100 {
            if crate::gpu::is_ready() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if crate::gpu::is_ready() {
            assert_eq!(glaze(0.02, 150, true) as f64, got, "the GPU rounds where the CPU does");
        }
    }
}
