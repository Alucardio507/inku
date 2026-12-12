//! The ink engine: every brush but the Blend tool, on one raster path.
//!
//! What a step of the stroke covers comes in two kinds of footprint (`Footprint`), chosen by what
//! the brush is (`BrushProgram::sweeps`), never by its size or the device:
//!   * Sweeps: a hard, plain brush covers exactly the shape swept between two samples (`raster`:
//!     the convex hull of the two footprints), computed on the CPU as row spans of only the
//!     pixels the step adds. Gap-free and the same however the stroke is sampled.
//!   * Stamps: every other brush is stamped along the path (see "The stamps" below).
//!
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
//!
//! Here: the footprints, queueing and the `Engine`; `gpu` the GPU path and write-back, `cpu` the
//! reference kernels, `tests`.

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
            wrote |= gpu::write_back_spans(doc, rect, painted, spans);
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

mod cpu;
mod gpu;
#[cfg(test)]
mod tests;
