//! The wet engine (`Smudge`): the Blend tool's, and the pen's with wet ink.
//!
//!   * The Blend tool and a wet pen are the same engine: the Blend tool's brush starts with
//!     nothing but what it picks up (`charge` 0) and loads no colour (`colour` 0); a wet pen is
//!     charged with the current colour when it touches down, keeps loading it as it moves, and
//!     can run dry after `run_out` brush-widths. All of that is decided here, per stamp, for the
//!     CPU and the GPU engine alike.
//!   * The brush carries paint, like a finger in wet paint: a small float picture of what is on
//!     it (`carry`, in brush space, at a resolution that drops as the brush grows). Two things
//!     happen to that paint at every stamp:
//!       - it *slides back along the brush* as the brush moves, so what was picked up at the
//!         front flows through the brush and is left behind at the back. The paint that is laid
//!         down is therefore always what the brush picked up recently along its path, never a
//!         frozen copy of what was under it at pointer-down. (`length` makes it slide slower, so
//!         it is dragged further);
//!       - it *exchanges paint with the canvas* under it. `pickup` sets the exchange rate per
//!         brush-width of travel, independently of `length` and stamp spacing. Feather cells get
//!         a small response boost without bypassing the pickup control, avoiding abrupt colour
//!         resets at the edge.
//!         The paint is then laid down through the soft brush edge. Because the carried paint is
//!         smooth and moves, two crossing strokes blend into each other instead of leaving seams.
//!   * Mix carries one colour instead (a palette knife), picked mostly from the canvas ahead of the
//!     brush; Soften blurs what is under it.
//!   * Pickup rate and brush length are independent: pickup controls how quickly fresh canvas
//!     colour enters the carried paint, while length controls how far that paint travels through
//!     the brush before it slides out. Pickup is expressed per brush-width of travel, so changing
//!     spacing does not change the total amount of colour exchanged.
//!   * It mixes in a chosen colour space (`brush::mix::MixSpace`). The canvas only holds whole 8-bit
//!     levels, so each pixel it writes remembers how far the exact value was from the byte
//!     (`Leftovers`) and starts the next stamp from the exact value. A weak smudge therefore
//!     builds up smoothly instead of rounding away to nothing, with no random noise at all; and
//!     each stroke rounds at its own threshold (`blend::threshold`), so strokes add up too.
//!   * The engine runs on the GPU (`gpu_wet.rs`): the touched tiles and the carried paint stay
//!     resident for the stroke, every stamp of a pointer event is one compute pass, and only the
//!     changed rows come back. This module decides everything that depends on geometry alone
//!     (stamp positions, pickup shares, slide); the CPU engine is the tests' reference.
//!   * Everything scales with the brush: pickup and Mix exchange are rates per brush-width of
//!     travel, the slide is relative to the brush, Soften's blur radius is a fraction of the brush,
//!     and the GPU engine carries a fine (up to 384 cells) grid and takes brushes up to
//!     `SMUDGE_MAX_GPU` px, so a big blend brush looks like a small one scaled up.
//!
//! Files: the engine and its grid here; `paint` (the paint exchange and helpers the plans use),
//! `gpu` (planning and batching for `gpu_wet`), `kernels` (the CPU reference, tests only).

use bytemuck::Zeroable;

use super::gpu_wet::{
    GpuStamp, Job, SmudgeGpu, CARRY_HALF, FLAG_ALPHA_LOCK, FLAG_INIT, FLAG_ROTATE, FLAG_TURNED, OP_LAY, OP_MIX, OP_RESAMPLE, OP_SMEAR_UPDATE, OP_SOFTEN,
};
use super::mix::MixSpace;
use super::source::PickupSource;
use super::preset::BrushDirection;
use std::sync::Arc;
use crate::blend::AlphaLock;
use super::dynamics::Sample;
use super::engine::{gpu_allowed, Engine, MAX_STAMPS_PER_SEGMENT};
use super::tip::*;
use crate::compute::par_chunks;
use crate::{
    doc::Doc,
    raster::IRect,
    brush::preset::SmudgeKind,
    brush::program::BrushProgram,
};

#[cfg(test)]
mod kernels;
mod paint;
mod gpu;
#[cfg(test)]
mod tests;

#[cfg(test)]
use self::kernels::*;
use self::paint::*;

// ---- the Blend tool ---------------------------------------------------------------------------

/// Biggest blend brush (px) on the CPU reference. Its working region is a few floats per pixel
/// (16 MB per megapixel), so this stays bounded.
const SMUDGE_MAX_CPU: i32 = 1024;
/// Biggest blend brush (px) on the GPU engine: everything stays resident on the device, so the
/// blend tool scales with the brush like the other tools do.
pub(super) const SMUDGE_MAX_GPU: i32 = 4096;

/// Rows below this many pixels are processed on one thread: waking the pool would cost more.
const PARALLEL_MIN_AREA: usize = 24 * 1024;

/// The carried paint is kept on a grid of at most about this many cells across, however big the
/// brush: small brushes keep every pixel, big ones carry a coarser picture, fine enough that they
/// keep their detail when smearing (like Krita's full-resolution smudge) instead of turning into
/// a blurry, blocky copy. The same on the CPU and the GPU, so they carry the same paint.
const GRID_TARGET: i32 = 384;
const _: () = assert!((GRID_TARGET + 2) as u32 <= crate::brush::gpu_wet::MAX_G);

/// Canvas pixels per cell of the carried paint.
fn cell_for(size: i32, target: i32) -> i32 {
    ((size + target - 1) / target).max(1)
}

/// Soften's Gaussian for a brush of `size` px whose blur is `blur` brush sizes: its sigma (px)
/// and how many pixels its taps reach either side (3 sigma). Proportional to the brush, so a big
/// soften brush blurs as much (relative to its size) as a small one.
fn soften_kernel(size: i32, blur: f64) -> (f32, usize) {
    let sigma = (size as f64 * blur).clamp(SOFTEN_SIGMA_MIN, SOFTEN_SIGMA_MAX) as f32;
    (sigma, (sigma * 3.0).ceil() as usize)
}
const SOFTEN_SIGMA_MIN: f64 = 0.8;
const SOFTEN_SIGMA_MAX: f64 = 24.0;

/// Cells across the carried paint (one spare so a brush between cells is still covered).
fn grid_dim(size: i32, cell: i32) -> usize {
    (size as usize).div_ceil(cell as usize) + 1
}

/// The top-left corner of the carried grid of a brush centred on (x, y), snapped to whole cells
/// of the canvas. The paint on the brush moves with it in whole cells (whole pixels for every
/// brush up to the grid target): what is dragged is moved, never resampled, so it stays as sharp
/// as it was however long the stroke. (Resampling the carried picture at fractional offsets every
/// stamp blurred it a little more each time: the muddy smear of the old engine.) The brush's own
/// outline still sits at the exact sub-pixel position.
fn grid_origin(x: f64, y: f64, g: usize, cell: i32) -> (f64, f64) {
    let c = cell as f64;
    let half = g as f64 * c * 0.5;
    (((x - half) / c).round() * c, ((y - half) / c).round() * c)
}

/// Longest stamp step (px) of a Smear brush of `size` px (see `add_blend`).
pub(super) fn smear_step(size: i32) -> f64 {
    (size as f64 * 0.035).max(1.0)
}

/// The blend brush's hand (see the module notes).
pub(super) struct Smudge {
    kind: SmudgeKind,
    space: MixSpace,
    size: i32,
    /// Canvas pixels per cell of the carried paint, and cells across it.
    cell: i32,
    g: usize,
    /// What the brush carries, premultiplied in the mixing space: `g * g` cells for Smear (the
    /// paint on the finger, in brush space), one colour for Mix, nothing for Soften.
    carry: Vec<[f32; 4]>,
    /// The carried paint is stale (the kind or the mixing space changed): pick up again.
    needs_pickup: bool,
    /// Brush-widths travelled since the last canvas colour sample. Large, long smears can sample
    /// less often while applying the accumulated exchange in one smooth update.
    pickup_travel: f64,
    /// Soften: the blur's sigma in brush sizes, and whether it blurs only along the stroke.
    blur: f64,
    motion: bool,
    /// Brush-widths travelled since the stroke began (how much of its colour a brush that runs
    /// out has used up).
    travelled: f64,
    canvas: (i32, i32),
    /// Where the last pointer sample was, and how far along the path the next stamp goes.
    pos: (f64, f64),
    remain: f64,
    /// Where the last stamp was: Smear takes fresh paint from there.
    last: (f64, f64),
    /// Which way the footprint points (`footprint_turns`), and the angle of the current stamp.
    turning: Turning,
    angle: f64,
    /// The angle the carried grid is turned by (Smear following the stroke: the paint turns with
    /// the brush; otherwise 0, the grid square to the canvas), and at the previous stamp.
    carry_angle: f64,
    prev_carry_angle: f64,
    /// A GPU job that has to run just before the stamp being planned (turning the carried grid).
    pre_job: Option<Job>,
    /// Stamps are being planned for the GPU engine (taken out of `gpu` meanwhile).
    planning_gpu: bool,
    // Scratch, reused so a pointer movement allocates (almost) nothing.
    pts: Vec<(f64, f64)>,
    /// The stroke's number, which moves where it rounds (`blend::threshold`).
    seed: u32,
    /// The resident GPU engine (None = no device: the CPU reference in tests, nothing in the app).
    gpu: Option<SmudgeGpu>,
    /// Where the stroke began, until the GPU has picked the paint up there.
    gpu_init: Option<(f64, f64)>,
    /// Which half of the GPU's double-buffered carried grid is current (0 or 1).
    gpu_half: u32,
    /// Pressure resized the brush: the (cell, cells across) the carried grid still has on the GPU.
    gpu_resample: Option<(i32, usize)>,
    /// Scratch for the jobs of one pointer event.
    jobs: Vec<Job>,
    /// There is no GPU engine or it failed: the rest of the stroke draws nothing.
    failed: bool,
    /// The CPU reference engine's state (tests that did not ask for the GPU).
    #[cfg(test)]
    cpu: Scratch,
}

impl Smudge {
    /// Pick up the picture under a brush centred on (x, y). Nothing is painted.
    pub(super) fn new(doc: &Doc, x: f64, y: f64, size: i32, st: &BrushProgram, source: Option<Arc<PickupSource>>) -> Smudge {
        let gpu = if gpu_allowed() { SmudgeGpu::try_new(doc, source.clone(), st.shape) } else { None };
        let size = if gpu.is_some() { size.min(SMUDGE_MAX_GPU) } else { size.min(SMUDGE_MAX_CPU) };
        let cell = cell_for(size, GRID_TARGET);
        let mut s = Smudge {
            kind: st.smudge,
            space: st.mix_space,
            size,
            cell,
            g: grid_dim(size, cell),
            carry: Vec::new(),
            needs_pickup: false,
            pickup_travel: 0.0,
            travelled: 0.0,
            blur: st.blur,
            motion: st.motion_blur,
            canvas: (doc.width(), doc.height()),
            pos: (x, y),
            remain: (size as f64 * st.spacing).max(1.0),
            last: (x, y),
            turning: Turning::new(),
            angle: 0.0,
            carry_angle: 0.0,
            prev_carry_angle: 0.0,
            pre_job: None,
            planning_gpu: false,
            pts: Vec::new(),
            seed: doc.stroke_seed(),
            gpu,
            gpu_init: None,
            gpu_half: 0,
            gpu_resample: None,
            jobs: Vec::new(),
            failed: false,
            #[cfg(test)]
            cpu: Scratch::new(doc, source),
        };
        s.reset_carry();
        if s.gpu.is_some() {
            s.gpu_init = Some((x, y)); // the GPU picks up with the first stamps it is given
        } else {
            // Tests that did not ask for the GPU run the CPU reference; the app draws nothing.
            #[cfg(test)]
            {
                s.ensure_cell_mask(st);
                s.pick_up(doc, st, x, y);
            }
            #[cfg(not(test))]
            {
                crate::log::warn("no GPU blend engine; the stroke draws nothing");
                s.failed = true;
            }
        }
        s
    }

    /// The biggest brush the engine this stroke runs on can take.
    pub(super) fn max_size(&self) -> i32 {
        #[cfg(test)]
        if self.gpu.is_none() {
            return SMUDGE_MAX_CPU;
        }
        SMUDGE_MAX_GPU
    }

    fn reset_carry(&mut self) {
        let n = match self.kind {
            SmudgeKind::Smear => self.g * self.g,
            SmudgeKind::Mix => 1,
            SmudgeKind::Soften => 0,
        };
        self.carry.clear();
        self.carry.resize(n, [0.0; 4]);
    }

    /// The brush changed (pressure resized it, or the editor changed something): keep what is
    /// carried where that still makes sense.
    pub(super) fn retune(&mut self, size: i32, st: &BrushProgram) {
        (self.blur, self.motion) = (st.blur, st.motion_blur);
        if st.smudge != self.kind || st.mix_space != self.space {
            self.kind = st.smudge;
            self.space = st.mix_space;
            self.size = size;
            self.cell = cell_for(size, GRID_TARGET);
            self.g = grid_dim(size, self.cell);
            self.reset_carry();
            self.needs_pickup = true;
            self.pickup_travel = 0.0;
            return;
        }
        if size == self.size {
            return;
        }
        let new_cell = cell_for(size, GRID_TARGET);
        let new_g = grid_dim(size, new_cell);
        if self.kind == SmudgeKind::Smear && !self.needs_pickup && self.gpu.is_some() {
            // The carried paint is on the device: remember what grid it has (the oldest one, if
            // the brush is resized several times before the next stamp) and resample it there.
            if self.gpu_resample.is_none() {
                self.gpu_resample = Some((self.cell, self.g));
            }
        } else if self.kind == SmudgeKind::Smear && !self.needs_pickup {
            // Resample the carried paint onto the new grid, both centred on the brush.
            let (old_g, old_cell) = (self.g, self.cell as f64);
            let mut carry = vec![[0.0f32; 4]; new_g * new_g];
            let old = &self.carry;
            let row = |j: usize, out: &mut [[f32; 4]]| {
                let oy = (j as f64 + 0.5 - new_g as f64 * 0.5) * new_cell as f64;
                let v = oy / old_cell + old_g as f64 * 0.5 - 0.5;
                for (i, c) in out.iter_mut().enumerate() {
                    let ox = (i as f64 + 0.5 - new_g as f64 * 0.5) * new_cell as f64;
                    let u = ox / old_cell + old_g as f64 * 0.5 - 0.5;
                    *c = sample_img(old, old_g, old_g, u, v);
                }
            };
            if new_g * new_g >= PARALLEL_MIN_AREA {
                par_chunks(&mut carry, new_g, row);
            } else {
                for (j, out) in carry.chunks_mut(new_g).enumerate() {
                    row(j, out);
                }
            }
            self.carry = carry;
        }
        self.size = size;
        self.cell = new_cell;
        self.g = new_g;
        if self.kind == SmudgeKind::Smear && self.carry.len() != new_g * new_g {
            self.reset_carry(); // a pick-up was pending: the old picture has the wrong shape
        }
    }

    /// The pixels the brush at (x, y) touches, clipped to the canvas.
    fn footprint(&self, x: f64, y: f64) -> Option<IRect> {
        let half = self.size as f64 * 0.5;
        let (w, h) = self.canvas;
        let fp = IRect {
            x0: ((x - half).floor() as i32).max(0),
            y0: ((y - half).floor() as i32).max(0),
            x1: ((x - half + self.size as f64).ceil() as i32).min(w),
            y1: ((y - half + self.size as f64).ceil() as i32).min(h),
        };
        if fp.x0 >= fp.x1 || fp.y0 >= fp.y1 {
            None
        } else {
            Some(fp)
        }
    }

    /// The Gaussian of a soften stamp (sigma, taps either side): bigger brushes blur wider.
    fn soften_kernel(&self) -> (f32, usize) {
        soften_kernel(self.size, self.blur)
    }

    /// Lay down the stamps `pts` (canvas positions, in order). `strength` is the opacity setting
    /// (0..=1) and `e` the stamp spacing in brush sizes.
    pub(super) fn run(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], strength: f32, e: f64) {
        if self.failed {
            return;
        }
        if self.gpu.is_some() {
            self.run_gpu(doc, st, pts, strength, e);
        } else {
            #[cfg(test)]
            self.run_cpu(doc, st, pts, strength, e);
        }
    }

}

/// The size and strength of the wet brush at a sample, and its program there (pick-up, length
/// and colour load may follow the pen too).
fn wet_at(st: &BrushProgram, s: &Sample) -> (BrushProgram, i32, f64) {
    let st = st.wet_at(s);
    let size = brush_px(st.width(s)).clamp(1, SMUDGE_MAX_GPU);
    let strength = (st.alpha as f64 * st.opacity_factor(s) / 255.0).clamp(0.0, 1.0);
    (st, size, strength)
}

/// The wet engine's stamp step (px) for a brush of `size` px.
fn wet_step(st: &BrushProgram, size: i32) -> f64 {
    let step = (size as f64 * st.spacing).max(1.0);
    if st.smudge == SmudgeKind::Smear {
        // A smear moves the paint by one step per stamp: steps wider than a pixel or two leave a
        // comb of copies of every edge it drags. (The per-stamp amounts scale with the step, so a
        // finer step changes nothing else.)
        step.min(smear_step(size))
    } else {
        step
    }
}

impl Smudge {
    /// The brush touches down: it picks up the pixels under it (nothing is painted, so a click
    /// with the Blend tool changes nothing), and a brush dipped in paint (`charge`) leaves some
    /// where it touched (`tap`, following the pen's pressure by default).
    pub(super) fn start(doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample, capture: bool, source: Option<Arc<PickupSource>>) -> Smudge {
        let (st, size, strength) = wet_at(st, s);
        let mut smudge = Smudge::new(doc, x, y, size, &st, source);
        if let Some(engine) = smudge.gpu.as_mut() {
            engine.set_capture(capture);
        }
        if st.charge > 0.0 && st.tap > 0.0 && strength > 0.002 {
            // The Blend tool's touch-down, carrying only what it picked up there, would change
            // nothing; a charged brush lays one stamp of `tap` brush-widths' worth (the moving
            // stamps that follow add their own half brush-width over the start).
            smudge.run(doc, &st, &[(x, y)], strength as f32, st.tap.clamp(0.01, 1.0));
        }
        smudge
    }
}

/// Moving the brush stamps along the path at an exact spacing; the stamps of one movement are
/// laid down together (see `Smudge`).
impl Engine for Smudge {
    fn draw(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample, _batching: bool) {
        let (st, size, strength) = wet_at(st, s);
        // The CPU reference has a lower cap than the GPU engine (its working region is in host memory).
        let size = size.min(self.max_size());
        self.retune(size, &st);
        let (last_x, last_y) = self.pos;
        let dist = (x - last_x).hypot(y - last_y);
        if dist < 1e-3 {
            return;
        }
        if strength > 0.002 {
            let step = wet_step(&st, size);
            // Per-stamp amounts are scaled by the spacing, so the result does not depend on how
            // finely the path happens to be sampled.
            let e = (step / size as f64).max(0.01);
            let mut pts = std::mem::take(&mut self.pts);
            pts.clear();
            let mut at = self.remain;
            while at <= dist && pts.len() < MAX_STAMPS_PER_SEGMENT {
                let t = at / dist;
                pts.push((last_x + (x - last_x) * t, last_y + (y - last_y) * t));
                at += step;
            }
            self.remain = if pts.len() >= MAX_STAMPS_PER_SEGMENT { step } else { at - dist };
            self.run(doc, &st, &pts, strength as f32, e);
            self.pts = pts;
        }
        self.pos = (x, y);
    }

    fn collect(&mut self, doc: &mut Doc, mode: crate::gpu_readback::Collect) -> bool {
        self.collect_gpu(doc, mode)
    }

    fn has_pending(&self) -> bool {
        self.gpu.as_ref().is_some_and(SmudgeGpu::has_pending)
    }

    fn set_capture(&mut self, on: bool) {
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
        true
    }
}
