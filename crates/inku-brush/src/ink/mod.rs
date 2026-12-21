//! The ink engine: every brush but the Blend tool, on one raster path.
//!
//! What a step of the stroke covers comes in two kinds of footprint (`Footprint`), chosen by what
//! the brush is (`BrushProgram::sweeps`), never by its size or the device:
//!   * Sweeps: a hard, plain brush covers exactly the shape swept between two samples (`raster`:
//!     the convex hull of the two footprints), computed on the CPU as row spans of only the
//!     pixels the step adds. Gap-free and the same however the stroke is sampled.
//!   * Stamps: every other brush is stamped along the path (see "The stamps" below).
//!
//! Both raise the same stroke alpha and are repainted the same way by the GPU kernel.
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
//! Here: the footprints, queueing and the `Engine`; `gpu` the GPU path and write-back, `tests`.

use super::engine::{gpu_allowed, Engine, MAX_STAMPS_PER_SEGMENT};
use super::dynamics::Sample;
use super::tip::*;
use crate::{
    preset::{BrushDirection, DEFAULT_SPACING},
    program::BrushProgram,
};
use inku_doc::{Doc, TILE};
use inku_core::raster::{square_sweep, IRect, RoundBrush};

/// What one queued step covers (see the module notes).
#[derive(Clone, Copy)]
pub(super) enum Footprint {
    Stamp(Dab),
    /// What swept steps add: rows `first..` of `Dabs::sweep_rows`, one per row of `rect` (the bounds of
    /// its spans), fully covered in their spans.
    Sweep { rect: IRect, first: usize },
}

impl Footprint {
    /// Does it paint anything (a stamp of no strength does not)?
    fn paints(&self) -> bool {
        match self {
            Footprint::Stamp(d) => d.strength > 0.0,
            Footprint::Sweep { .. } => true,
        }
    }
}



/// What one more chunk costs the device and the CPU (bindings, parameters, a dispatch), in pixels
/// evaluated and copied: a sweep is cut in two where that saves more than this.
const CHUNK_COST: i64 = 8_192;

/// A sweep being put together by `Dabs::queue_sweeps`.
struct Band {
    rect: IRect,
    /// Pixels its spans cover.
    covered: i64,
    /// One per row of `rect`: up to two spans.
    rows: Vec<[i32; 4]>,
}

impl Band {
    /// How far span `a..b` of row `y` is from its last row (0 = it overlaps or touches). None if
    /// the span cannot be added: a row was skipped, or this one has its two spans already.
    fn distance(&self, y: i32, a: i32, b: i32) -> Option<i64> {
        let last = self.rows.last()?;
        let two = last[2] < last[3];
        if y != self.rect.y1 && (y + 1 != self.rect.y1 || two) {
            return None;
        }
        let to = |x0: i32, x1: i32| (a - x1).max(x0 - b).max(0) as i64;
        Some(if two { to(last[0], last[1]).min(to(last[2], last[3])) } else { to(last[0], last[1]) })
    }

    /// The pixels of its bounds it would leave uncovered with that span added.
    fn waste_with(&self, y: i32, a: i32, b: i32) -> i64 {
        let bounds = self.rect.union(IRect { x0: a, y0: y, x1: b, y1: y + 1 });
        rect_area(&bounds) - self.covered - (b - a) as i64
    }

    fn push(&mut self, y: i32, a: i32, b: i32) {
        match self.rows.last_mut() {
            Some(row) if y + 1 == self.rect.y1 => (row[2], row[3]) = (a, b),
            _ => self.rows.push([a, b, 0, 0]),
        }
        self.rect = self.rect.union(IRect { x0: a, y0: y, x1: b, y1: y + 1 });
        self.covered += (b - a) as i64;
    }
}

// ---- the dab engine ---------------------------------------------------------------------------

/// The dab engine (see the module notes).
pub(super) struct Dabs {
    w: i32,
    h: i32,
    /// Canvas size in tiles.
    tw: i32,
    last: Option<Dab>,
    /// Distance along the path from the last stamp to where the next one goes.
    remain: f64,
    /// Per-stamp build-up table: `1 - (1 - a)^k` for `a` in 0..=1 (1024 steps).
    flow_lut: Vec<f32>,
    /// Bits of the spacing `flow_lut` was made for.
    lut_key: u64,
    /// Which way the footprint points (follow the stroke, or random).
    turning: Turning,
    /// Canvas height in tiles.
    th: i32,
    /// Per-stroke GPU engine (device and masks are shared process-wide; stroke alpha lives here).
    pub(super) gpu: Option<crate::gpu_ink::GpuBrushEngine>,
    /// Hand GPU results to the canvas on the GPU too (see `Stroke::set_gpu_capture`).
    gpu_capture: bool,
    /// Keep the results that come back for `take_held` (see `Engine::hold`).
    hold: bool,
    /// Set when there is no GPU engine or it failed: the rest of the stroke draws nothing.
    gpu_failed: bool,
    /// Footprints generated so far and not yet stamped, and the rows of their sweeps.
    batch: Vec<Footprint>,
    sweep_rows: Vec<[i32; 4]>,
    /// Sweeps: the last footprint square, the round shape's outline cache, and the spans
    /// (row, x0, x1) added since the last flush.
    sweep_last: Option<IRect>,
    round: Option<RoundBrush>,
    sweep_spans: Vec<(i32, i32, i32)>,
    /// The bands being put together (`queue_sweeps`), and row lists of finished ones, for reuse.
    bands: Vec<Band>,
    spare_rows: Vec<Vec<[i32; 4]>>,
    /// While true, `add` only queues dabs; `flush` stamps them (see `Stroke::begin_batch`).
    defer: bool,
    /// Reused planning/upload scratch for the GPU path.
    gpu_kept: Vec<(IRect, i32, Footprint)>,
    gpu_dabs: Vec<crate::gpu_ink::GpuDab>,
    gpu_rows: Vec<[i32; 4]>,
    gpu_chunks: Vec<crate::gpu_ink::Chunk>,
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
            last: None,
            remain: 0.0,
            flow_lut: Vec::new(),
            lut_key: 0,
            turning: Turning::new(),
            th,
            gpu: None,
            hold: false,
            gpu_capture: false,
            gpu_failed: false,
            batch: Vec::new(),
            sweep_rows: Vec::new(),
            sweep_last: None,
            round: None,
            sweep_spans: Vec::new(),
            bands: Vec::new(),
            spare_rows: Vec::new(),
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
        let spans = &mut self.sweep_spans;
        if st.roundness > 0.0 {
            if self.round.as_ref().is_none_or(|b| b.roundness() != st.roundness) {
                self.round = Some(RoundBrush::new(st.roundness));
            }
            if let Some(round) = self.round.as_mut() {
                round.sweep(self.sweep_last, r, self.w, self.h, spans);
            }
        } else {
            square_sweep(self.sweep_last, r, self.w, self.h, spans);
        }
        self.sweep_last = Some(r);
        if !self.defer {
            self.flush(doc, st);
        }
    }

    /// Queue what the steps since the last flush add (`sweep_spans`) as sweeps, as few and as
    /// tight as pays off. The steps are first joined row by row: they cover fully, so neither
    /// their order nor their overlaps matter, and together they are one thin shape along the
    /// brush's edge. That is then cut into bands of consecutive rows, each ending once its bounds
    /// hold `CHUNK_COST` pixels it does not cover. A band follows one edge of the brush: a round
    /// step adds a crescent on both sides, and one box around the two would be the whole brush,
    /// for the GPU to evaluate and read back.
    fn queue_sweeps(&mut self) {
        let mut spans = std::mem::take(&mut self.sweep_spans);
        spans.sort(); // (stable: made for runs already in order, one per step)
        spans.dedup_by(|next, last| {
            let joins = next.0 == last.0 && next.1 <= last.2;
            if joins {
                last.2 = last.2.max(next.2);
            }
            joins
        });
        // The two sides of the brush share a box only if the gap between them, all the way down,
        // costs less than a second box.
        let rows = spans.last().map_or(0, |l| l.0) - spans.first().map_or(0, |f| f.0) + 1;
        let max_gap = CHUNK_COST / rows as i64;
        let mut open = std::mem::take(&mut self.bands);
        for &(y, a, b) in &spans {
            // (Bands that ended rows ago take nothing more.)
            while let Some(k) = open.iter().position(|band| band.rect.y1 < y) {
                self.close_band(open.swap_remove(k));
            }
            // The band whose last row it continues, or a new one; also once that one is full.
            let near = (0..open.len()).filter_map(|k| Some((open[k].distance(y, a, b)?, k))).filter(|&(d, _)| d <= max_gap).min();
            let k = near.map_or(open.len(), |(_, k)| k);
            if k == open.len() || open[k].waste_with(y, a, b) > CHUNK_COST {
                let fresh = Band { rect: IRect::EMPTY, covered: 0, rows: self.spare_rows.pop().unwrap_or_default() };
                if k == open.len() {
                    open.push(fresh);
                } else {
                    self.close_band(std::mem::replace(&mut open[k], fresh));
                }
            }
            open[k].push(y, a, b);
        }
        open.drain(..).for_each(|band| self.close_band(band));
        self.bands = open;
        spans.clear();
        self.sweep_spans = spans;
    }

    /// Queue `band` as a sweep.
    fn close_band(&mut self, mut band: Band) {
        self.batch.push(Footprint::Sweep { rect: band.rect, first: self.sweep_rows.len() });
        self.sweep_rows.append(&mut band.rows);
        self.spare_rows.push(band.rows);
    }

    /// Stamp the queued dabs (nothing happens when none are queued).
    pub(super) fn flush(&mut self, doc: &mut Doc, st: &BrushProgram) {
        if !self.sweep_spans.is_empty() {
            self.queue_sweeps();
        }
        if self.batch.is_empty() {
            return;
        }
        let mut batch = std::mem::take(&mut self.batch);
        self.stamp_batch(doc, st, &batch);
        batch.clear();
        self.batch = batch;
        self.sweep_rows.clear();
    }

    /// Stamp a run of dabs on the GPU. Without a device (or after it failed) nothing is drawn.
    fn stamp_batch(&mut self, doc: &mut Doc, st: &BrushProgram, dabs: &[Footprint]) {
        if dabs.is_empty() || self.gpu_failed {
            return;
        }
        self.ensure_flow_lut(st);
        if self.gpu.is_none() && dabs.iter().any(Footprint::paints) {
            if gpu_allowed() {
                self.gpu = crate::gpu_ink::GpuBrushEngine::try_new(self.tw as u32, self.th as u32);
            }
            match self.gpu.as_mut() {
                Some(engine) => {
                    engine.set_capture(self.gpu_capture);
                    engine.hold(self.hold);
                }
                None => {
                    inku_diag::log::warn("no GPU brush engine; the stroke draws nothing");
                    self.gpu_failed = true;
                    return;
                }
            }
        }
        if self.gpu.is_some() {
            self.stamp_gpu(doc, st, dabs);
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
    /// stroke ends there.
    fn collect(&mut self, doc: &mut Doc, mode: crate::readback::Collect) -> bool {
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

    fn detach(&mut self) -> Option<crate::readback::Detached> {
        let Some(engine) = self.gpu.as_mut() else { return Some(Box::new(|_| {})) };
        let visits = engine.detach().ok()?;
        Some(Box::new(move |sink: &mut dyn inku_doc::PixelSink| {
            visits(&mut |rect, painted, spans| {
                gpu::write_back_spans(sink, rect, painted, spans);
            })
        }))
    }

    fn hold(&mut self, on: bool) {
        self.hold = on;
        if let Some(engine) = self.gpu.as_mut() {
            engine.hold(on);
        }
    }

    fn take_held(&mut self) -> Option<crate::readback::Detached> {
        let visits = self.gpu.as_mut()?.take_held()?;
        Some(Box::new(move |sink: &mut dyn inku_doc::PixelSink| {
            visits(&mut |rect, painted, spans| {
                gpu::write_back_spans(sink, rect, painted, spans);
            })
        }))
    }

    fn set_capture(&mut self, on: bool) {
        self.gpu_capture = on;
        if let Some(engine) = self.gpu.as_mut() {
            engine.set_capture(on);
        }
    }

    fn take_outputs(&mut self) -> Vec<crate::gpu_ink::BrushOutput> {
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

mod gpu;
#[cfg(test)]
pub(crate) mod tests;
