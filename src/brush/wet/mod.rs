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
//!   * With a ready GPU and a brush of at least `MIN_GPU_BRUSH_SIZE` px the whole engine runs on the
//!     device instead (`gpu_wet.rs`): the touched tiles and the carried paint stay resident for
//!     the stroke, every stamp of a pointer event is one compute pass, and only the changed rows
//!     come back. This module still decides everything that depends on geometry alone (stamp
//!     positions, pickup shares, slide) and keeps the CPU engine as reference and fallback.
//!   * Everything scales with the brush: pickup and Mix exchange are rates per brush-width of
//!     travel, the slide is relative to the brush, Soften's blur radius is a fraction of the brush,
//!     and the GPU engine carries a fine (up to 384 cells) grid and takes brushes up to
//!     `SMUDGE_MAX_GPU` px, so a big blend brush looks like a small one scaled up.
//!   * Stamps are batched over a bounded region. Large brushes get a larger batch budget, so
//!     overlapping stamps share one canvas read/convert and one byte write instead of repeatedly
//!     loading and flushing nearly the same megapixel footprint.
//!
//! Files: the engine and its grid here; `paint` (carrying paint on the CPU), `kernels` (the
//! CPU reference kernels), `gpu` (planning and batching for `gpu_wet`).

use bytemuck::Zeroable;

use super::gpu_wet::{
    GpuStamp, Job, SmudgeGpu, CARRY_HALF, FLAG_ALPHA_LOCK, FLAG_INIT, FLAG_ROTATE, FLAG_TURNED, OP_LAY, OP_MIX, OP_RESAMPLE, OP_SMEAR_UPDATE, OP_SOFTEN,
};
use super::mix::MixSpace;
use super::source::{self, PickupSource};
use super::preset::BrushDirection;
use super::texture::grain_factor;
use std::sync::Arc;
use crate::blend::{threshold, AlphaLock};
use super::dynamics::Sample;
use super::engine::{gpu_allowed, gpu_forced, Engine, MAX_STAMPS_PER_SEGMENT};
use super::tip::*;
use crate::compute::par_chunks;
use crate::{
    doc::{Doc, TILE},
    raster::IRect,
    brush::preset::SmudgeKind,
    brush::program::BrushProgram,
};

mod kernels;
mod paint;
mod gpu;
#[cfg(test)]
mod tests;

use self::{gpu::*, kernels::*, paint::*};

// ---- the Blend tool ---------------------------------------------------------------------------

/// Biggest blend brush (px) on the CPU engine. Its working region is a few floats per pixel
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

/// Canvas position of the centre of carried cell (`i`, `j`), for a grid of `g` cells of `cell` px
/// whose (snapped) corner is `org`, turned by `turn` = (sin, cos) about its centre. Unturned, the
/// plain sum (bit for bit what it always was). The GPU's `cell_centre`.
#[inline]
fn cell_at(org: (f64, f64), g: usize, cell: f64, i: usize, j: usize, turn: (f64, f64)) -> (f64, f64) {
    let (lx, ly) = ((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell);
    if turn == (0.0, 1.0) {
        return (org.0 + lx, org.1 + ly);
    }
    let h = g as f64 * cell * 0.5;
    let (dx, dy) = (lx - h, ly - h);
    let (s, c) = turn;
    (org.0 + h + dx * c - dy * s, org.1 + h + dx * s + dy * c)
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
    /// The rounding error of every pixel written so far (see `Leftovers`).
    left: Leftovers,
    mask: Option<Mask>,
    /// Coverage of the brush at the centre of every grid cell (the grid never moves relative to
    /// the brush), and what it was made for.
    cell_mask: Vec<f32>,
    cell_key: (i32, i32, [u64; 4], u32),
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
    cov: Vec<f32>,
    rows: Vec<u32>,
    work: Vec<[f32; 4]>,
    /// Picking up from the layers around the one painted (`PickFrom::Below` / `All`): them,
    /// flattened, and for the working region the flattened pictures below and above (in the
    /// mixing space) and `seen`, what the brush sees: `source::seen` of the three. Every pick-up
    /// reads `seen` then; paint is laid on `work` alone.
    source: Option<Arc<PickupSource>>,
    below: Vec<[f32; 4]>,
    above: Vec<[f32; 4]>,
    seen: Vec<[f32; 4]>,
    src_rows: (Vec<u32>, Vec<u32>),
    tmp: Vec<[f32; 4]>,
    tmp2: Vec<[f32; 4]>,
    blurred: Vec<[f32; 4]>,
    /// What each written pixel left over, row by row (copied into `left` after the rounding).
    lefts: Vec<Left>,
    /// The stroke's number, which moves where it rounds (`blend::threshold`).
    seed: u32,
    out: Vec<u32>,
    /// The resident GPU engine (None = this stroke runs on the CPU).
    gpu: Option<SmudgeGpu>,
    /// Where the stroke began, until the GPU has picked the paint up there.
    gpu_init: Option<(f64, f64)>,
    /// Which half of the GPU's double-buffered carried grid is current (0 or 1).
    gpu_half: u32,
    /// Pressure resized the brush: the (cell, cells across) the carried grid still has on the GPU.
    gpu_resample: Option<(i32, usize)>,
    /// Scratch for the jobs of one pointer event.
    jobs: Vec<Job>,
}

impl Smudge {
    /// Pick up the picture under a brush centred on (x, y). Nothing is painted.
    pub(super) fn new(doc: &Doc, x: f64, y: f64, size: i32, st: &BrushProgram, source: Option<Arc<PickupSource>>) -> Smudge {
        let gpu = if gpu_blend_wanted(size) { SmudgeGpu::try_new(doc, source.clone(), st.shape) } else { None };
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
            left: Leftovers::new(doc.width(), doc.height()),
            mask: None,
            cell_mask: Vec::new(),
            cell_key: (0, 0, [0; 4], 0),
            turning: Turning::new(),
            angle: 0.0,
            carry_angle: 0.0,
            prev_carry_angle: 0.0,
            pre_job: None,
            planning_gpu: false,
            pts: Vec::new(),
            cov: Vec::new(),
            rows: Vec::new(),
            work: Vec::new(),
            source,
            below: Vec::new(),
            above: Vec::new(),
            seen: Vec::new(),
            src_rows: (Vec::new(), Vec::new()),
            tmp: Vec::new(),
            tmp2: Vec::new(),
            blurred: Vec::new(),
            lefts: Vec::new(),
            seed: doc.stroke_seed(),
            out: Vec::new(),
            gpu,
            gpu_init: None,
            gpu_half: 0,
            gpu_resample: None,
            jobs: Vec::new(),
        };
        s.reset_carry();
        if s.gpu.is_some() {
            s.gpu_init = Some((x, y)); // the GPU picks up with the first stamps it is given
        } else {
            s.ensure_cell_mask(st);
            s.pick_up(doc, st, x, y);
        }
        s
    }

    /// The biggest brush the engine this stroke runs on can take.
    pub(super) fn max_size(&self) -> i32 {
        if self.gpu.is_some() { SMUDGE_MAX_GPU } else { SMUDGE_MAX_CPU }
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

    /// How far beyond the footprint the canvas is read: the carried grid reaches a cell past the
    /// brush (and each cell averages taps half a cell either side), the blur reaches its radius.
    fn margin(&self) -> i32 {
        match self.kind {
            SmudgeKind::Soften => self.soften_kernel().1 as i32 + 1,
            _ => self.cell + 2,
        }
    }

    /// The region read for a footprint (or the union of several).
    fn region_for(&self, fp: IRect) -> IRect {
        let m = self.margin();
        let (w, h) = self.canvas;
        IRect { x0: (fp.x0 - m).max(0), y0: (fp.y0 - m).max(0), x1: (fp.x1 + m).min(w), y1: (fp.y1 + m).min(h) }
    }

    /// The Gaussian of a soften stamp (sigma, taps either side): bigger brushes blur wider.
    fn soften_kernel(&self) -> (f32, usize) {
        soften_kernel(self.size, self.blur)
    }

    /// How much of each cell of the carried grid the footprint covers (as the stamp now turns):
    /// how much paint a cell exchanges. The GPU's `cell_coverage`.
    fn ensure_cell_mask(&mut self, st: &BrushProgram) {
        // (In the grid's own frame: turned with it, the footprint is turned by what is left.)
        let angle = self.angle - self.carry_angle;
        let bits = [st.roundness.to_bits(), st.hardness.to_bits(), st.aspect.to_bits(), angle.to_bits()];
        let key = (self.size, self.cell, bits, st.shape.index());
        if self.cell_key == key && self.cell_mask.len() == self.g * self.g {
            return;
        }
        let (g, cellf, half) = (self.g, self.cell as f64, self.size as f64 * 0.5);
        let (sin, cos) = angle.sin_cos();
        self.cell_mask.clear();
        for j in 0..g {
            let ry = ((j as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
            for i in 0..g {
                let rx = ((i as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
                let (u, v) = (rx * cos + ry * sin, -rx * sin + ry * cos);
                self.cell_mask.push(tip_at(st, u, v) as f32);
            }
        }
        self.cell_key = key;
    }

    /// Lay down the stamps `pts` (canvas positions, in order). `strength` is the opacity setting
    /// (0..=1) and `e` the stamp spacing in brush sizes.
    pub(super) fn run(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], strength: f32, e: f64) {
        if self.gpu.is_some() {
            self.run_gpu(doc, st, pts, strength, e);
            return;
        }
        let mut start = 0;
        if self.needs_pickup {
            let Some(&(x, y)) = pts.first() else { return };
            self.ensure_cell_mask(st);
            self.pick_up(&*doc, st, x, y);
            start = 1;
        }
        self.ensure_cell_mask(st);
        // Keep memory bounded, but let a large brush batch several overlapping stamps together.
        // The work buffers are proportional to the union area; a size-scaled budget prevents a
        // 1024px brush from forcing one full read/flush for every stamp.
        let brush_area = (self.size as i64).saturating_mul(self.size as i64);
        let batch_area_limit = (brush_area.saturating_mul(3) / 2)
            .clamp(BATCH_MIN_AREA, BATCH_MAX_AREA);
        let mut i = start;
        while i < pts.len() {
            // Grow a batch while its region stays a sensible size.
            let mut end = i;
            let mut union = IRect::EMPTY;
            while end < pts.len() && end - i < BATCH_MAX_STAMPS {
                if let Some(fp) = self.footprint(pts[end].0, pts[end].1) {
                    let u = union.union(fp);
                    let area = (u.x1 - u.x0) as i64 * (u.y1 - u.y0) as i64;
                    if end > i && area > batch_area_limit {
                        break;
                    }
                    union = u;
                }
                end += 1;
            }
            self.batch(doc, st, &pts[i..end], union, strength, e);
            i = end;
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
        // The CPU engine has a lower cap than the GPU one (its working region is in host memory).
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
