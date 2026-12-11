//! A stroke in progress: the one object the canvas talks to (`add`, `begin_batch`/`end_batch`,
//! `poll`, `finish`). It picks the engine and feeds it: small hard square and round brushes use
//! swept integer shapes (`raster`), where the area between consecutive samples is filled exactly,
//! with no gaps, and only newly swept pixels are written; everything else goes to the dab engine
//! (`ink`), and the Blend tool to its own (`wet`).

use super::gpu_wet::SmudgeGpu;
use super::ink::Dabs;
use super::tip::brush_px;
use super::wet::{Smudge, SMUDGE_MAX_GPU};
use super::wet::smear_step;
use super::dynamics::Sample;
use crate::{
    doc::Doc,
    raster::{IRect, RoundBrush},
    brush::preset::SmudgeKind,
    brush::program::BrushProgram,
};

pub struct Stroke {
    style: BrushProgram,
    last: Option<IRect>,
    dabs: Option<Dabs>,
    round: Option<RoundBrush>,
    /// Scratch for the spans one sample paints (reused, so a sample allocates nothing).
    spans: Vec<(i32, i32, i32)>,
    /// The blend tool's engine (None until the stroke has picked something up).
    smudge: Option<Smudge>,
    /// Inside `begin_batch`..`end_batch` GPU dabs are queued instead of stamped one by one.
    batching: bool,
    /// See `set_gpu_capture`.
    gpu_capture: bool,
    /// The last sample (canvas x, y, pressure), so a size change can be stamped at once.
    sample: Option<(f64, f64, f64)>,
    /// Distance travelled along the stroke so far (canvas px), for the dynamics' distance sensor.
    distance: f64,
}

impl Stroke {
    /// `style` is the tool's style when the stroke begins; the dock/scroll wheel may update it
    /// while the pointer is down.
    pub fn new(style: BrushProgram) -> Self {
        Self {
            style,
            last: None,
            dabs: None,
            round: None,
            spans: Vec::new(),
            smudge: None,
            batching: false,
            gpu_capture: false,
            sample: None,
            distance: 0.0,
        }
    }

    /// Start collecting the samples of one pointer event. The dabs they produce are evaluated
    /// together (one GPU submit, read back asynchronously) when `end_batch` is called, instead
    /// of paying a GPU round trip per coalesced sample.
    pub fn begin_batch(&mut self) {
        self.batching = true;
    }

    /// Stamp everything queued since `begin_batch`. Cheap when nothing is queued.
    pub fn end_batch(&mut self, doc: &mut Doc) {
        self.batching = false;
        let st = self.style;
        if let Some(dabs) = self.dabs.as_mut() {
            dabs.defer = false;
            dabs.flush(doc, &st);
        }
    }

    /// Bring home the GPU brush results that have finished since the last call, without waiting
    /// for the device. Returns true if pixels were written (the canvas needs a redraw).
    ///
    /// GPU strokes read their painted pixels back asynchronously, so a pointer event returns as
    /// soon as its work is queued. Call this about once per frame while a stroke is down, so the
    /// last dabs before a pause show up without needing another pointer event.
    pub fn poll(&mut self, doc: &mut Doc) -> bool {
        let brush = self.dabs.as_mut().is_some_and(|d| d.collect(doc, crate::gpu_readback::Collect::Ready));
        let blend = self.smudge.as_mut().is_some_and(|s| s.collect_gpu(doc, crate::gpu_readback::Collect::Ready));
        brush || blend
    }

    /// Ask the GPU brush (now and for the rest of the stroke) to keep a GPU-side copy of its
    /// results for `take_gpu_outputs` (see `crate::brush::gpu_ink::BrushOutput`).
    pub fn set_gpu_capture(&mut self, on: bool) {
        self.gpu_capture = on;
        if let Some(dabs) = self.dabs.as_mut() {
            dabs.gpu_capture = on;
            if let Some(engine) = dabs.gpu.as_mut() {
                engine.set_capture(on);
            }
        }
        if let Some(engine) = self.smudge.as_mut().and_then(|s| s.gpu.as_mut()) {
            engine.set_capture(on);
        }
    }

    /// The GPU brush results captured since the last call (empty unless `set_gpu_capture`).
    pub fn take_gpu_outputs(&mut self) -> Vec<crate::brush::gpu_ink::BrushOutput> {
        let mut out = self.dabs.as_mut().and_then(|d| d.gpu.as_mut()).map_or_else(Vec::new, |g| g.take_outputs());
        if let Some(engine) = self.smudge.as_mut().and_then(|s| s.gpu.as_mut()) {
            out.append(&mut engine.take_outputs());
        }
        out
    }

    /// Whether GPU results are still on their way to the document.
    pub fn has_pending(&self) -> bool {
        self.dabs.as_ref().is_some_and(Dabs::has_pending)
            || self.smudge.as_ref().and_then(|s| s.gpu.as_ref()).is_some_and(SmudgeGpu::has_pending)
    }

    /// Wait for every GPU result still on its way and write it into the document. Must be called
    /// when the stroke ends, before the document commits it to history; a stroke that is dropped
    /// without it loses the pixels of its last few submits.
    pub fn finish(&mut self, doc: &mut Doc) {
        if let Some(d) = self.dabs.as_mut() {
            d.collect(doc, crate::gpu_readback::Collect::All);
        }
        if let Some(s) = self.smudge.as_mut() {
            s.collect_gpu(doc, crate::gpu_readback::Collect::All);
        }
    }

    fn add_dab(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample) {
        let defer = self.batching;
        let capture = self.gpu_capture;
        let dabs = self.dabs.get_or_insert_with(|| Dabs::new(doc.width(), doc.height()));
        dabs.defer = defer;
        dabs.gpu_capture = capture;
        dabs.add(doc, st, x, y, s);
    }

    pub fn style(&self) -> BrushProgram {
        self.style
    }

    /// Update the active stroke's style. The existing last dab/square is retained so the
    /// transition is swept continuously; call `restamp` to show a new size without waiting for
    /// the pointer to move.
    pub fn set_style(&mut self, style: BrushProgram) {
        if self.style.roundness != style.roundness {
            self.round = None;
        }
        self.style = style;
    }

    /// The brush diameter at the last sample (what the cursor shows while drawing).
    pub fn width_now(&self) -> Option<f64> {
        let (_, _, pressure) = self.sample?;
        Some(self.style.width(&Sample { pressure, distance: self.distance }))
    }

    /// Feed the last sample again (after `set_style`), so a bigger brush is stamped where the
    /// pointer is right away instead of on the next movement.
    pub fn restamp(&mut self, doc: &mut Doc) {
        if let Some((x, y, pressure)) = self.sample {
            self.add(doc, x, y, pressure);
        }
    }

    /// Add one sample (canvas-space position, raw pressure 0..1).
    pub fn add(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        if let Some((px, py, _)) = self.sample {
            self.distance += (x - px).hypot(y - py);
        }
        self.sample = Some((x, y, pressure));
        let sample = Sample { pressure, distance: self.distance };
        let st = self.style;
        if st.blend {
            self.add_blend(doc, x, y, &sample);
            return;
        }
        // Select the GPU dab engine once at stroke start. Keeping the choice stable avoids
        // switching raster semantics halfway through a pressure ramp.
        let stamp_size = brush_px(st.width(&sample));
        let gpu_stroke = self.dabs.is_some()
            || (self.last.is_none()
                && self.round.is_none()
                && stamp_size >= crate::brush::gpu_ink::min_gpu_brush_size()
                && gpu_allowed());
        if gpu_stroke {
            self.add_dab(doc, &st, x, y, &sample);
            return;
        }
        if st.is_hard_round() {
            let r = IRect::square(x, y, stamp_size);
            if self.last == Some(r) {
                return; // would change nothing
            }
            let (w, h) = (doc.width(), doc.height());
            let brush = self.round.get_or_insert_with(|| RoundBrush::new(st.roundness));
            self.spans.clear();
            brush.sweep(self.last, r, w, h, &mut self.spans);
            doc.paint_alpha(&self.spans, st.ink());
            self.last = Some(r);
            return;
        }
        if !st.is_plain_square() {
            self.add_dab(doc, &st, x, y, &sample);
            return;
        }
        let ink = st.ink();
        let r = IRect::square(x, y, brush_px(st.width(&sample)));
        match self.last {
            None => doc.fill_rect(r, ink),
            Some(prev) if prev == r => return, // would change nothing
            Some(prev) => doc.extend_hull(prev, r, ink), // `prev` is already on the canvas
        }
        self.last = Some(r);
    }

    /// The Blend tool. On pointer-down the brush picks up the pixels under it (nothing is
    /// painted, so a click changes nothing). Moving it then stamps along the path at an exact
    /// spacing; the stamps of one movement are laid down together (see `Smudge`).
    fn add_blend(&mut self, doc: &mut Doc, x: f64, y: f64, sample: &Sample) {
        // Pickup, length and colour load at this sample (they may follow the pen too).
        let st = self.style.wet_at(sample);
        let size = brush_px(st.width(sample)).clamp(1, SMUDGE_MAX_GPU);
        let strength = (st.alpha as f64 * st.opacity_factor(sample) / 255.0).clamp(0.0, 1.0);

        let Some(mut smudge) = self.smudge.take() else {
            let mut smudge = Smudge::new(doc, x, y, size, &st);
            if let Some(engine) = smudge.gpu.as_mut() {
                engine.set_capture(self.gpu_capture);
            }
            self.smudge = Some(smudge);
            return;
        };
        // The CPU engine has a lower cap than the GPU one (its working region is in host memory).
        let size = size.min(smudge.max_size());
        smudge.retune(size, &st);
        let (last_x, last_y) = smudge.pos;
        let dist = (x - last_x).hypot(y - last_y);
        if dist < 1e-3 {
            self.smudge = Some(smudge);
            return;
        }
        if strength > 0.002 {
            let mut step = (size as f64 * st.spacing).max(1.0);
            if st.smudge == SmudgeKind::Smear {
                // A smear moves the paint by one step per stamp: steps wider than a pixel or two
                // leave a comb of copies of every edge it drags. (The per-stamp amounts scale
                // with the step, so a finer step changes nothing else.)
                step = step.min(smear_step(size));
            }
            // Per-stamp amounts are scaled by the spacing, so the result does not depend on how
            // finely the path happens to be sampled.
            let e = (step / size as f64).max(0.01);
            let mut pts = std::mem::take(&mut smudge.pts);
            pts.clear();
            let mut at = smudge.remain;
            while at <= dist && pts.len() < MAX_STAMPS_PER_SEGMENT {
                let t = at / dist;
                pts.push((last_x + (x - last_x) * t, last_y + (y - last_y) * t));
                at += step;
            }
            smudge.remain = if pts.len() >= MAX_STAMPS_PER_SEGMENT { step } else { at - dist };
            smudge.run(doc, &st, &pts, strength as f32, e);
            smudge.pts = pts;
        }
        smudge.pos = (x, y);
        self.smudge = Some(smudge);
    }
}

/// A pointer jump this long is cut short rather than stamped end to end (a runaway guard).
pub(super) const MAX_STAMPS_PER_SEGMENT: usize = 4096;

thread_local! {
    /// Tests pick the engine explicitly (`Some(true)` = GPU if a device exists, `Some(false)` = CPU);
    /// otherwise tests always run the CPU reference and the app uses the GPU when it can. Covers
    /// both engines (dabs and Blend): another test starting the device must not move a test's
    /// strokes onto the GPU behind its back.
    static GPU_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Choose the engine for this thread's strokes (tests only; `None` = the default, CPU in tests).
#[cfg(test)]
pub(crate) fn force_gpu_for_tests(gpu: Option<bool>) {
    GPU_FORCED.with(|c| c.set(gpu));
}

/// Has this thread chosen its engine (tests only)?
pub(super) fn gpu_forced() -> bool {
    GPU_FORCED.with(|c| c.get()).is_some()
}

/// May strokes use the GPU at all (a device is ready, and tests asked for it)?
pub(super) fn gpu_allowed() -> bool {
    match GPU_FORCED.with(|c| c.get()) {
        Some(forced) => forced && crate::gpu::is_ready(),
        None => !cfg!(test) && crate::gpu::is_ready(),
    }
}
