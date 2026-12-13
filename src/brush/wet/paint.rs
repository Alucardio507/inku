//! The paint the brush carries on the CPU: picking it up, turning it with the stroke,
//! exchanging it with the canvas at each stamp, and the leftovers that keep repeated rounding
//! exact.

use super::*;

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

/// What the Blend tool remembers about a pixel it wrote: the byte pixel it stored, and how far
/// the exact value it meant to store was from it (in 1/16384 of a level, per channel: the GPU
/// engine's precision, so even the faintest smudge keeps building up on both).
#[derive(Clone, Copy, Default)]
pub(super) struct Left {
    pub(super) px: u32,
    pub(super) err: [i16; 4],
}

/// Scale of `Left::err`: 16384 is a whole level (the GPU's `ERR_SCALE`).
pub(super) const ERR_SCALE: f32 = 16384.0;

/// The most `Left::err` holds (the GPU's clamp).
pub(super) const ERR_MAX: f32 = 32767.0;

/// `Left` for every pixel a blend stroke has written, in tiles allocated where it goes.
/// Rounding the result of every stamp to bytes would lose (or randomise) every change smaller
/// than one level, and a smudge is made of exactly such changes. Instead the error is kept and
/// added back when the pixel is next read, so the stroke works on the exact values and the bytes
/// are only ever the rounded view of them. The error only counts while the canvas still holds
/// the byte it belongs to (an undo, a selection that stopped a write, ... all reset it).
pub(super) struct Leftovers {
    pub(super) tw: i32,
    pub(super) tiles: Vec<Option<Box<[Left]>>>,
}

impl Leftovers {
    pub(super) fn new(w: i32, h: i32) -> Self {
        let tw = (w + TILE - 1) / TILE;
        let th = (h + TILE - 1) / TILE;
        Leftovers { tw, tiles: (0..(tw.max(0) * th.max(0))).map(|_| None).collect() }
    }

    pub(super) fn tile(&self, tx: i32, ty: i32) -> Option<&[Left]> {
        self.tiles.get((ty * self.tw + tx) as usize).and_then(|t| t.as_deref())
    }

    pub(super) fn tile_mut(&mut self, tx: i32, ty: i32) -> &mut [Left] {
        self.tiles[(ty * self.tw + tx) as usize]
            .get_or_insert_with(|| vec![Left::default(); (TILE * TILE) as usize].into_boxed_slice())
    }
}

/// The exact premultiplied value (0..=255 floats) behind the byte pixel `p`, given what was left
/// over when it was written.
#[inline]
pub(super) fn exact_pixel(p: u32, left: Left) -> [f32; 4] {
    let [r, g, b, a] = p.to_ne_bytes();
    let mut v = [r as f32, g as f32, b as f32, a as f32];
    if left.px == p {
        for k in 0..4 {
            v[k] += left.err[k] as f32 * (1.0 / ERR_SCALE);
        }
    }
    v
}

/// Round an exact premultiplied value to a byte pixel at threshold `t` (`blend::pack_at`) and
/// report what the rounding left over. Colour is never above alpha.
#[inline]
pub(super) fn quantize(v: [f32; 4], t: f32) -> Left {
    let a = (v[3] + t).floor().clamp(0.0, 255.0);
    let mut px = [0u8; 4];
    let mut err = [0i16; 4];
    for k in 0..3 {
        let c = (v[k] + t).floor().clamp(0.0, a);
        px[k] = c as u8;
        err[k] = ((v[k] - c) * ERR_SCALE).round().clamp(-ERR_MAX, ERR_MAX) as i16;
    }
    px[3] = a as u8;
    err[3] = ((v[3] - a) * ERR_SCALE).round().clamp(-ERR_MAX, ERR_MAX) as i16;
    Left { px: u32::from_ne_bytes(px), err }
}

/// `1 - (1 - x)^e`: the share of the way to the carried colour that one stamp of spacing `e` (in
/// brush sizes) goes where the brush covers a pixel with `x`. Computed exactly, like the GPU does:
/// the curve is vertical at x = 1, so any evenly spaced table badly overshoots near full coverage.
/// `x` is scaled by `DEPOSIT_MAX` first: at exactly 1 the share would jump to a full replacement
/// while 0.99 gives about a third, which left a hard-edged disc inside soft brushes (and made the
/// result hinge on float rounding at its rim).
#[inline]
pub(super) fn deposit(x: f32, e: f32) -> f32 {
    let rem = 1.0 - x.clamp(0.0, 1.0) * DEPOSIT_MAX;
    1.0 - rem.powf(e)
}

/// The most of the way to the carried colour the brush goes per brush-width of travel (must
/// match `DEPOSIT_MAX` in the GPU shader).
pub(super) const DEPOSIT_MAX: f32 = 0.985;

/// Partial-coverage cells get a little extra exchange so colour flows through the feather.
/// Untouched cells do not sample at all: that avoids contaminating the carried paint with colour
/// from outside the brush footprint. The user's pickup rate still caps the amount.
#[inline]
pub(super) fn grid_pickup_share(coverage: f32, pickup: f32) -> f32 {
    let m = coverage.clamp(0.0, 1.0);
    let feather_boost = m.sqrt() * (1.0 - m);
    pickup.clamp(0.0, 1.0) * (m + 0.35 * feather_boost)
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
        let (xa, xb) = ((u32::MAX - lo) as i32, hi as i32);
        if xb <= xa || xa < rect.x0 || xb > rect.x1 {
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

    /// Read the region into `rows` (as stored) and `work` (the exact values, in the mixing space).
    pub(super) fn load(&mut self, doc: &Doc, rg: IRect) {
        let rw = (rg.x1 - rg.x0) as usize;
        let rh = (rg.y1 - rg.y0) as usize;
        self.rows.clear();
        self.rows.resize(rw * rh, 0);
        for (j, y) in (rg.y0..rg.y1).enumerate() {
            doc.read_row(y, rg.x0, &mut self.rows[j * rw..(j + 1) * rw], false);
        }
        self.work.clear();
        self.work.resize(rw * rh, [0.0; 4]);
        let (rows, left, space) = (&self.rows, &self.left, self.space);
        let conv = |j: usize, out: &mut [[f32; 4]]| {
            let y = rg.y0 + j as i32;
            let ty = y / TILE;
            let row0 = ((y % TILE) * TILE) as usize;
            let src = &rows[j * rw..(j + 1) * rw];
            let mut x = rg.x0;
            while x < rg.x1 {
                let tx = x / TILE;
                let seg_end = rg.x1.min((tx + 1) * TILE);
                let tile = left.tile(tx, ty);
                for xx in x..seg_end {
                    let i = (xx - rg.x0) as usize;
                    let l = tile.map_or_else(Left::default, |t| t[row0 + (xx % TILE) as usize]);
                    out[i] = space.to_work_f(exact_pixel(src[i], l));
                }
                x = seg_end;
            }
        };
        if rw * rh >= PARALLEL_MIN_AREA {
            par_chunks(&mut self.work, rw, conv);
        } else {
            for (j, out) in self.work.chunks_mut(rw).enumerate() {
                conv(j, out);
            }
        }
        self.load_source(rg);
    }

    /// `load` for the layers around (when picking up from them): the two flattened pictures for
    /// region `rg`, and `seen` over all of it.
    pub(super) fn load_source(&mut self, rg: IRect) {
        let Some(src) = self.source.clone() else { return };
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let space = self.space;
        self.below.clear();
        self.above.clear();
        let (b, a) = &mut self.src_rows;
        b.resize(rw, 0);
        a.resize(rw, 0);
        for y in rg.y0..rg.y1 {
            src.read_row(y, rg.x0, b, a);
            self.below.extend(b.iter().map(|&p| space.to_work(p)));
            self.above.extend(a.iter().map(|&p| space.to_work(p)));
        }
        self.seen.clear();
        self.seen.resize(rw * rh, [0.0; 4]);
        self.refresh_seen(rg, rg);
    }

    /// Recompute `seen` over `area` (inside the working region `rg`) after paint was laid there.
    pub(super) fn refresh_seen(&mut self, rg: IRect, area: IRect) {
        let Some(src) = self.source.as_ref() else { return };
        let rw = (rg.x1 - rg.x0) as usize;
        let opacity = src.opacity;
        for y in area.y0..area.y1 {
            let row = (y - rg.y0) as usize * rw;
            for i in row + (area.x0 - rg.x0) as usize..row + (area.x1 - rg.x0) as usize {
                self.seen[i] = source::seen(self.work[i], opacity, self.below[i], self.above[i]);
            }
        }
    }

    /// The colour a Mix brush wants to carry: the mean of the canvas under the brush, weighted
    /// by the brush's coverage and by how far ahead (along `dir`) each cell is. Weighting the
    /// leading side matters: the trailing side has just been painted with the carried colour
    /// itself, and averaging that in would make the brush hold on to the colour it started with.
    pub(super) fn mix_target(&self, rg: IRect, x: f64, y: f64, dir: (f64, f64)) -> Option<[f32; 4]> {
        let (g, cellf, half) = (self.g, self.cell as f64, self.size as f64 * 0.5);
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let (gl, gt) = grid_origin(x, y, g, self.cell);
        // Two area samples keep coarse large-brush cells antialiased without the 3x3 sampling
        // cost on every stamp. The carried grid is denser at large sizes than the old engine.
        let taps = cell_taps(self.cell);
        let mut sum = [0.0f32; 4];
        let mut total = 0.0f32;
        for j in 0..g {
            let cy = gt + (j as f64 + 0.5) * cellf;
            for i in 0..g {
                let m = self.cell_mask[j * g + i];
                if m <= 0.0 {
                    continue;
                }
                let cx = gl + (i as f64 + 0.5) * cellf;
                let t = (((cx - x) * dir.0 + (cy - y) * dir.1) / half).clamp(-1.0, 1.0);
                let lead = (0.5 + 0.5 * t) as f32;
                let w = m * (lead * lead + 0.02);
                let under = tap_avg(if self.source.is_some() { &self.seen } else { &self.work }, rw, rh, rg, cx, cy, cellf, taps);
                for k in 0..4 {
                    sum[k] += under[k] * w;
                }
                total += w;
            }
        }
        if total <= 0.0 {
            return None;
        }
        for k in 0..4 {
            sum[k] /= total;
        }
        Some(sum)
    }

    /// Fill the carried paint from the canvas under the brush (the start of a stroke, or after the
    /// settings it depends on changed). Nothing is painted.
    pub(super) fn pick_up(&mut self, doc: &Doc, st: &BrushProgram, x: f64, y: f64) {
        self.needs_pickup = false;
        self.pickup_travel = 0.0;
        self.last = (x, y);
        if self.kind == SmudgeKind::Soften {
            return;
        }
        let Some(fp) = self.footprint(x, y) else {
            self.needs_pickup = true; // not on the canvas yet: try again at the next stamp
            return;
        };
        let rg = self.region_for(fp);
        self.load(doc, rg);
        if self.kind == SmudgeKind::Mix {
            self.carry[0] = self.mix_target(rg, x, y, (0.0, 0.0)).unwrap_or([0.0; 4]);
            self.charge(st);
            return;
        }
        let (g, cellf) = (self.g, self.cell as f64);
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let org = grid_origin(x, y, g, self.cell);
        let taps = cell_taps(self.cell);
        let turn = self.carry_angle.sin_cos();
        for j in 0..g {
            for i in 0..g {
                let (cx, cy) = cell_at(org, g, cellf, i, j, turn);
                self.carry[j * g + i] = tap_avg(if self.source.is_some() { &self.seen } else { &self.work }, rw, rh, rg, cx, cy, cellf, taps);
            }
        }
        self.charge(st);
    }

    /// Load the brush with the current colour as it touches down (`BrushProgram::charge`; the GPU
    /// does the same in its pick-up).
    pub(super) fn charge(&mut self, st: &BrushProgram) {
        let a = st.charge.clamp(0.0, 1.0) as f32;
        if a <= 0.0 {
            return;
        }
        let (space, ink) = (self.space, self.space.to_work(st.pixel));
        for c in self.carry.iter_mut() {
            *c = space.mix(*c, ink, a);
        }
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

    /// The paint on the brush moves with it. Where the brush touches the canvas, it takes fresh
    /// paint from where it has just been (`prev`, the grid origin of the previous stamp) by the
    /// share `share`: what the brush passes keeps flowing into it, and what it lays down is the
    /// picture from a step back, moved forward (with `share` 1, exactly: a finger tip). More at the
    /// rim, where contact is light. Then `colour` of the brush colour `ink` is loaded in.
    pub(super) fn update_grid(&mut self, rg: IRect, prev: (f64, f64), share: f32, colour: f32, ink: [f32; 4]) {
        let g = self.g;
        let cellf = self.cell as f64;
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let taps = cell_taps(self.cell);
        let turn = self.prev_carry_angle.sin_cos();
        let img: &[[f32; 4]] = if self.source.is_some() { &self.seen } else { &self.work };
        let mask = &self.cell_mask;
        let space = self.space;
        // Every cell takes paint from the canvas and keeps its own: rows of cells run in parallel.
        let update = |j: usize, row: &mut [[f32; 4]]| {
            for (i, c) in row.iter_mut().enumerate() {
                let m = mask[j * g + i];
                if m <= 0.0 {
                    continue;
                }
                let a = grid_pickup_share(m, share);
                if a > 0.0 {
                    let (cx, cy) = cell_at(prev, g, cellf, i, j, turn);
                    let under = tap_avg(img, rw, rh, rg, cx, cy, cellf, taps);
                    *c = space.mix(*c, under, a);
                }
                if colour > 0.0 {
                    *c = space.mix(*c, ink, colour * m);
                }
            }
        };
        if g * g >= PARALLEL_MIN_AREA {
            par_chunks(&mut self.carry[..g * g], g, update);
        } else {
            for (j, row) in self.carry[..g * g].chunks_mut(g).enumerate() {
                update(j, row);
            }
        }
    }

    /// One stamp centred on (x, y), on the working region `rg`: update what is carried from the
    /// canvas, then lay it down through the brush edge.
    pub(super) fn stamp(&mut self, st: &BrushProgram, rg: IRect, x: f64, y: f64, strength: f32, e: f64) {
        let Some(fp) = self.footprint(x, y) else {
            self.last = (x, y);
            return;
        };
        let (mdx, mdy) = (x - self.last.0, y - self.last.1);
        let prev = grid_origin(self.last.0, self.last.1, self.g, self.cell);
        self.last = (x, y);
        let rw = (rg.x1 - rg.x0) as usize;
        let (fw, fh) = ((fp.x1 - fp.x0) as usize, (fp.y1 - fp.y0) as usize);
        let half = self.size as f64 * 0.5;
        let angle = self.turn(st, mdx, mdy);
        self.ensure_cell_mask(st);
        let circle = st.roundness >= 1.0 && st.plain_tip();
        if !circle {
            let d = Dab { x, y, size: self.size as f64, strength: 1.0, angle, flow: 1.0 };
            coverage(st, &d, self.size, fp, &mut self.mask, &mut self.cov);
        }

        let (dir, share, colour) = self.exchange(st, mdx, mdy, e);
        let ink = self.space.to_work(st.pixel);
        let kind = self.kind;
        let mut sb = fp; // the part of the region the soften blur was made for
        let mut sw = 0usize;
        match kind {
            SmudgeKind::Smear => {
                if share > 0.0 || colour > 0.0 {
                    self.update_grid(rg, prev, share, colour, ink);
                }
            }
            SmudgeKind::Mix => {
                if share > 0.0
                    && let Some(target) = self.mix_target(rg, x, y, dir) {
                        self.carry[0] = self.space.mix(self.carry[0], target, share);
                    }
                if colour > 0.0 {
                    self.carry[0] = self.space.mix(self.carry[0], ink, colour);
                }
            }
            SmudgeKind::Soften => {
                let (sigma, r) = self.soften_kernel();
                let ri = r as i32;
                sb = IRect { x0: (fp.x0 - ri).max(rg.x0), y0: (fp.y0 - ri).max(rg.y0), x1: (fp.x1 + ri).min(rg.x1), y1: (fp.y1 + ri).min(rg.y1) };
                sw = (sb.x1 - sb.x0) as usize;
                let sh = (sb.y1 - sb.y0) as usize;
                self.tmp.clear();
                for yy in sb.y0..sb.y1 {
                    let s = ((yy - rg.y0) as usize) * rw + (sb.x0 - rg.x0) as usize;
                    let img = if self.source.is_some() { &self.seen } else { &self.work };
                    self.tmp.extend_from_slice(&img[s..s + sw]);
                }
                if self.motion {
                    // Along the stroke only: a directional smear (no movement, no blur).
                    motion_pass(&self.tmp, sw, sh, sigma, r, (dir.0 as f32, dir.1 as f32), &mut self.blurred);
                } else if r > IIR_MIN_TAPS {
                    gauss_iir_pass(&self.tmp, sw, sh, sigma, true, &mut self.tmp2);
                    gauss_iir_pass(&self.tmp2, sw, sh, sigma, false, &mut self.blurred);
                } else {
                    gauss_pass(&self.tmp, sw, sh, sigma, r, true, &mut self.tmp2);
                    gauss_pass(&self.tmp2, sw, sh, sigma, r, false, &mut self.blurred);
                }
            }
        }

        // Lay it down: each pixel moves towards the carried colour by the stamp's share.
        let g = self.g;
        let cellf = self.cell as f64;
        let (gl, gt) = grid_origin(x, y, g, self.cell);
        let inv_cell = 1.0 / cellf;
        // A turned grid (see `turn`): pixels are found in it through its frame.
        let turned = self.carry_angle != 0.0;
        let (tsin, tcos) = self.carry_angle.sin_cos();
        let gh = g as f64 * cellf * 0.5;
        let hard = st.hardness >= 0.999;
        let soft = 1.0 / (1.0 - st.hardness.clamp(0.0, 0.999));
        let inv_half = 1.0 / half;
        let xoff = (fp.x0 - rg.x0) as usize;
        let rows_start = (fp.y0 - rg.y0) as usize;
        let (cov, carry, blurred) = (&self.cov, &self.carry, &self.blurred);
        let space = self.space;
        let ef = e as f32;
        // Paper grain: the paint takes less in the grain's hollows (texture::grain_factor).
        let (grain, grain_inv) = (st.grain.strength as f32, (1.0 / st.grain.scale) as f32);
        let lock = locks_alpha(st);
        let lay = |ri: usize, row: &mut [[f32; 4]]| {
            let py = fp.y0 + ri as i32;
            let dy = py as f64 + 0.5 - y;
            // The two rows of the carried grid this pixel row sits between.
            let (r0, r1, ty) = if kind == SmudgeKind::Smear && !turned {
                let v = ((py as f64 + 0.5 - gt) * inv_cell - 0.5).clamp(0.0, (g - 1) as f64);
                let y0 = (v as usize).min(g - 1);
                let y1 = (y0 + 1).min(g - 1);
                (&carry[y0 * g..y0 * g + g], &carry[y1 * g..y1 * g + g], (v - y0 as f64) as f32)
            } else {
                (&carry[..0], &carry[..0], 0.0f32)
            };
            for i in 0..fw {
                let px = fp.x0 + i as i32;
                let mut c = if circle { circle_cov(px as f64 + 0.5 - x, dy, half, hard, soft, inv_half) } else { cov[ri * fw + i] };
                if c <= 0.0 {
                    continue;
                }
                if grain > 0.0 {
                    c *= grain_factor(px, py, grain, grain_inv);
                }
                let share = deposit(strength * c, ef);
                if share <= 0.0 {
                    continue;
                }
                let under = row[xoff + i];
                let carried = match kind {
                    SmudgeKind::Smear if turned => {
                        let (dx, dy) = (px as f64 + 0.5 - gl - gh, py as f64 + 0.5 - gt - gh);
                        let (lx, ly) = (dx * tcos + dy * tsin, -dx * tsin + dy * tcos);
                        sample_img(carry, g, g, (lx + gh) * inv_cell - 0.5, (ly + gh) * inv_cell - 0.5)
                    }
                    SmudgeKind::Smear => {
                        let u = ((px as f64 + 0.5 - gl) * inv_cell - 0.5).clamp(0.0, (g - 1) as f64);
                        let x0 = (u as usize).min(g - 1);
                        let x1 = (x0 + 1).min(g - 1);
                        let tx = (u - x0 as f64) as f32;
                        let mut v = [0.0f32; 4];
                        for k in 0..4 {
                            let top = r0[x0][k] + (r0[x1][k] - r0[x0][k]) * tx;
                            let bottom = r1[x0][k] + (r1[x1][k] - r1[x0][k]) * tx;
                            v[k] = top + (bottom - top) * ty;
                        }
                        v
                    }
                    SmudgeKind::Mix => carry[0],
                    SmudgeKind::Soften => blurred[((py - sb.y0) as usize) * sw + (px - sb.x0) as usize],
                };
                // Soften spreads the canvas's own paint (an average); the others lay paint on it.
                let now = if kind == SmudgeKind::Soften {
                    std::array::from_fn(|k| under[k] + (carried[k] - under[k]) * share)
                } else {
                    space.mix(under, carried, share)
                };
                row[xoff + i] = if lock { lock_alpha(under, now) } else { now };
            }
        };
        let rows = &mut self.work[rows_start * rw..(rows_start + fh) * rw];
        if fw * fh >= PARALLEL_MIN_AREA {
            par_chunks(rows, rw, lay);
        } else {
            for (ri, row) in rows.chunks_mut(rw).enumerate() {
                lay(ri, row);
            }
        }
        self.refresh_seen(rg, fp);
    }

    /// Round the working region's footprint to bytes (remembering what the rounding left over)
    /// and write back the rows that changed.
    pub(super) fn flush(&mut self, doc: &mut Doc, fp: IRect, rg: IRect) {
        let rw = (rg.x1 - rg.x0) as usize;
        let (fw, fh) = ((fp.x1 - fp.x0) as usize, (fp.y1 - fp.y0) as usize);
        let (space, seed) = (self.space, self.seed);
        // The exact values back in pixel space, rounded to bytes (and what that left over): every
        // row on its own, so rows run in parallel.
        self.lefts.clear();
        self.lefts.resize(fw * fh, Left::default());
        {
            let work = &self.work;
            let round = |ri: usize, row: &mut [Left]| {
                let base = ((fp.y0 - rg.y0) as usize + ri) * rw + (fp.x0 - rg.x0) as usize;
                let y = fp.y0 + ri as i32;
                for (i, l) in row.iter_mut().enumerate() {
                    *l = quantize(space.from_work(work[base + i]), threshold(fp.x0 + i as i32, y, seed));
                }
            };
            if fw * fh >= PARALLEL_MIN_AREA {
                par_chunks(&mut self.lefts, fw, round);
            } else {
                for (ri, row) in self.lefts.chunks_mut(fw).enumerate() {
                    round(ri, row);
                }
            }
        }
        self.out.clear();
        self.out.extend(self.lefts.iter().map(|l| l.px));
        for j in 0..fh {
            let py = fp.y0 + j as i32;
            let ty = py / TILE;
            let row0 = ((py % TILE) * TILE) as usize;
            let mut x = fp.x0;
            while x < fp.x1 {
                let tx = x / TILE;
                let seg_end = fp.x1.min((tx + 1) * TILE);
                let tile = self.left.tile_mut(tx, ty);
                let (i0, i1) = (j * fw + (x - fp.x0) as usize, j * fw + (seg_end - fp.x0) as usize);
                let t0 = row0 + (x % TILE) as usize;
                tile[t0..t0 + (i1 - i0)].copy_from_slice(&self.lefts[i0..i1]);
                x = seg_end;
            }
        }
        for ri in 0..fh {
            let py = fp.y0 + ri as i32;
            let src = ((py - rg.y0) as usize) * rw + (fp.x0 - rg.x0) as usize;
            let row = &self.out[ri * fw..(ri + 1) * fw];
            if row != &self.rows[src..src + fw] {
                doc.write_row(py, fp.x0, row);
            }
        }
    }
}
