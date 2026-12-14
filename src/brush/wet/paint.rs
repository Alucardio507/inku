//! The paint the brush carries, the parts decided on the CPU for the GPU engine: how much is
//! exchanged per stamp, turning it with the stroke, writing results back, and the sampling and
//! Gaussian helpers the plans use.

use super::*;

/// Does the wet brush keep the layer's alpha (alpha lock On)? Reverse has no wet version: it
/// would block the stroke's own wet paint after its first stamp. The eraser never locks.
pub(super) fn locks_alpha(st: &BrushProgram) -> bool {
    st.alpha_lock == AlphaLock::On && !st.erases()
}

/// The Gaussian's weight `k` px from the centre (not normalised; the GPU computes the same).
#[inline]
pub(super) fn gauss(k: f32, sigma: f32) -> f32 {
    (-(k * k) / (2.0 * sigma * sigma)).exp()
}

/// Bilinear sample of a `w` x `h` picture; `u`, `v` are cell indices (cell i has its centre at
/// i), clamped to the picture.
pub(super) fn sample_img(img: &[[f32; 4]], w: usize, h: usize, u: f64, v: f64) -> [f32; 4] {
    let u = u.clamp(0.0, (w - 1) as f64);
    let v = v.clamp(0.0, (h - 1) as f64);
    let (x0, y0) = (u as usize, v as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = ((u - x0 as f64) as f32, (v - y0 as f64) as f32);
    let (a, b, c, d) = (img[y0 * w + x0], img[y0 * w + x1], img[y1 * w + x0], img[y1 * w + x1]);
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bottom = c[k] + (d[k] - c[k]) * tx;
        out[k] = top + (bottom - top) * ty;
    }
    out
}

/// The sum of the soften Gaussian's `2r + 1` weights.
pub(super) fn gauss_total(sigma: f32, r: usize) -> f32 {
    gauss(0.0, sigma) + 2.0 * (1..=r).map(|k| gauss(k as f32, sigma)).sum::<f32>()
}


/// How far the carried paint moves towards fresh paint (Smear: what is under the brush where it
/// has just been; Mix: the colour ahead of it) over `travel` brush-widths. `pickup` is the rate per
/// brush-width and `length` makes the paint last longer. Full pickup and no length replace the
/// paint at every stamp: a finger tip pushing the picture along. Exponential in the travel, so
/// it depends neither on stamp spacing nor on how often the pointer is sampled.
#[inline]
pub(super) fn carry_share(pickup: f64, length: f64, travel: f64) -> f32 {
    let rate = pickup.clamp(0.0, 1.0) * (1.0 - 0.9 * length.clamp(0.0, 1.0));
    (1.0 - (1.0 - rate).powf(travel.max(0.0))) as f32
}

/// How much of the brush colour is loaded into the carried paint over `travel` brush-widths.
#[inline]
pub(super) fn colour_share(colour: f64, travel: f64) -> f32 {
    (1.0 - (1.0 - colour.clamp(0.0, 1.0)).powf(travel.max(0.0))) as f32
}

/// How far the brush travels between canvas samples. Small brushes keep the smooth per-stamp
/// sampling; large brushes with a long carry interval can skip redundant reads. The accumulated
/// travel is converted back into one equivalent pickup share, so spacing does not change the rate.
#[inline]
pub(super) fn pickup_interval(size: i32, length: f64, spacing: f64) -> f64 {
    let spacing = spacing.max(0.01);
    let size_factor = ((size.max(1) as f64) / 256.0).sqrt().clamp(1.0, 2.0);
    let stride = 1.0 + (size_factor - 1.0) * (1.0 + length.clamp(0.0, 1.0));
    (spacing * stride).min(spacing.max(0.32))
}

/// Write the GPU Blend results of one gathered rectangle into the document: per row, the span
/// `[~min_x, max_x + 1]` (canvas x; 0 = nothing changed) of the row-major pixels `px`.
pub(super) fn write_spans(doc: &mut Doc, rect: &IRect, px: &[u32], spans: &[u32]) {
    let bw = (rect.x1 - rect.x0) as usize;
    for ry in 0..(rect.y1 - rect.y0) as usize {
        let (lo, hi) = (spans[ry * 2], spans[ry * 2 + 1]);
        if lo == 0 || hi == 0 {
            continue;
        }
        // (Clipped: a readback's rows can have changed in other tiles of that row too.)
        let (xa, xb) = (((u32::MAX - lo) as i32).max(rect.x0), (hi as i32).min(rect.x1));
        if xb <= xa {
            continue;
        }
        let from = ry * bw + (xa - rect.x0) as usize;
        doc.write_row(rect.y0 + ry as i32, xa, &px[from..from + (xb - xa) as usize]);
    }
}

impl Smudge {
    /// The angle of the next stamp after the brush moved by (`mdx`, `mdy`): upright, following
    /// the stroke or random (`BrushDirection`), as the ink turns. Kept in `angle`.
    ///
    /// A smear that follows the stroke turns its carried paint with it (`carry_angle`): the grid
    /// stays in the brush's own frame, so nothing is resampled as it turns. Its paint was picked
    /// up before the stroke had a direction, so when the heading first appears the grid is turned
    /// into it once (`turn_carry`), keeping the paint where it was on the canvas.
    pub(super) fn turn(&mut self, st: &BrushProgram, mdx: f64, mdy: f64) -> f64 {
        let had_heading = self.turning.has_heading();
        self.angle = if !st.footprint_turns() {
            0.0
        } else if st.direction == BrushDirection::Random {
            self.turning.random()
        } else {
            self.turning.follow(mdx, mdy);
            self.turning.heading()
        };
        self.prev_carry_angle = self.carry_angle;
        if self.kind == SmudgeKind::Smear && st.footprint_turns() && st.direction == BrushDirection::Follow {
            if !had_heading && self.turning.has_heading() {
                self.turn_carry(self.angle - self.carry_angle);
                self.prev_carry_angle = self.angle;
            }
            self.carry_angle = self.angle;
        } else {
            (self.carry_angle, self.prev_carry_angle) = (0.0, 0.0);
        }
        self.angle
    }

    /// Turn the carried grid's frame by `delta` keeping its paint where it is on the canvas (a
    /// resample, done once per stroke: see `turn`). On the GPU, a job just before the stamp.
    pub(super) fn turn_carry(&mut self, delta: f64) {
        if self.needs_pickup || delta == 0.0 {
            return;
        }
        if self.planning_gpu {
            let mut stamp = GpuStamp::zeroed();
            stamp.grid = [self.cell as u32, self.g as u32, 0, 0];
            stamp.fp = [self.cell, self.g as i32, 0, 0];
            stamp.misc[1] = FLAG_ROTATE;
            stamp.extra = [delta.cos() as f32, delta.sin() as f32, 0.0, 0.0];
            stamp.misc[2] = self.gpu_half * CARRY_HALF;
            self.gpu_half ^= 1;
            stamp.misc[3] = self.gpu_half * CARRY_HALF;
            self.pre_job = Some(Job { stamp, ops: OP_RESAMPLE, read: IRect::EMPTY });
            return;
        }
        let (g, cell) = (self.g, self.cell as f64);
        if self.carry.len() != g * g {
            return;
        }
        let (s, c) = delta.sin_cos();
        let h = g as f64 * 0.5;
        let mut carry = vec![[0.0f32; 4]; g * g];
        for j in 0..g {
            let ly = (j as f64 + 0.5 - h) * cell;
            for i in 0..g {
                let lx = (i as f64 + 0.5 - h) * cell;
                let (ox, oy) = (lx * c - ly * s, lx * s + ly * c);
                carry[j * g + i] = sample_img(&self.carry, g, g, ox / cell + h - 0.5, oy / cell + h - 0.5);
            }
        }
        self.carry = carry;
    }

    /// The paint exchange of a stamp after the brush moved by `(mdx, mdy)`: the direction of
    /// travel, and the shares of the carried paint (`carry_share`) and of the brush colour
    /// (`colour_share`) this stamp exchanges. The CPU `stamp` and the GPU `plan_stamp` both use it.
    ///
    /// Sampling at every stamp is wasteful for a large brush: its footprint has barely moved. The
    /// skipped travel is accumulated and makes one equivalent colour exchange at the next sample.
    pub(super) fn exchange(&mut self, st: &BrushProgram, mdx: f64, mdy: f64, e: f64) -> ((f64, f64), f32, f32) {
        let travelled = mdx.hypot(mdy);
        let dir = if travelled > 1e-9 { (mdx / travelled, mdy / travelled) } else { (0.0, 0.0) };
        let pickup_travel = if self.kind == SmudgeKind::Soften {
            self.pickup_travel = 0.0;
            0.0
        } else {
            self.pickup_travel += travelled / self.size.max(1) as f64;
            // Mix's one colour is cheap to sample, and sampling it in coarse steps leaves bands.
            let sample_every = if self.kind == SmudgeKind::Mix { 0.0 } else { pickup_interval(self.size, st.length, e) };
            if self.pickup_travel + 1e-12 >= sample_every {
                let accumulated = self.pickup_travel;
                self.pickup_travel = 0.0;
                accumulated
            } else {
                0.0
            }
        };
        // A brush that runs out loads less and less colour (none after `run_out` brush-widths).
        self.travelled += travelled / self.size.max(1) as f64;
        let left = if st.run_out > 0.0 { (1.0 - self.travelled / st.run_out).max(0.0) } else { 1.0 };
        let share = carry_share(st.pickup, st.length, pickup_travel);
        let colour = colour_share(st.colour * left, pickup_travel);
        (dir, share, colour)
    }

}
