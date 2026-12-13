//! The wet engine's CPU reference (tests only; the GPU engine must match it): its state
//! (`Scratch`), the leftovers that keep repeated rounding exact, picking paint up, exchanging it
//! with the canvas at each stamp, the Gaussian soften (direct and IIR), motion blur, the round
//! footprint's coverage and the alpha lock.

use super::*;
use crate::brush::source;
use crate::brush::texture::grain_factor;
use crate::blend::threshold;
use crate::doc::TILE;

/// The CPU reference engine's state for one stroke (see `Smudge`).
pub(super) struct Scratch {
    /// The rounding error of every pixel written so far (see `Leftovers`).
    pub(super) left: Leftovers,
    pub(super) mask: Option<Mask>,
    /// Coverage of the brush at the centre of every grid cell (the grid never moves relative to
    /// the brush), and what it was made for.
    pub(super) cell_mask: Vec<f32>,
    pub(super) cell_key: (i32, i32, [u64; 4], u32),
    pub(super) cov: Vec<f32>,
    pub(super) rows: Vec<u32>,
    pub(super) work: Vec<[f32; 4]>,
    /// Picking up from the layers around the one painted (`PickFrom::Below` / `All`): them,
    /// flattened, and for the working region the flattened pictures below and above (in the
    /// mixing space) and `seen`, what the brush sees: `source::seen` of the three. Every pick-up
    /// reads `seen` then; paint is laid on `work` alone.
    pub(super) source: Option<Arc<PickupSource>>,
    pub(super) below: Vec<[f32; 4]>,
    pub(super) above: Vec<[f32; 4]>,
    pub(super) seen: Vec<[f32; 4]>,
    pub(super) src_rows: (Vec<u32>, Vec<u32>),
    pub(super) tmp: Vec<[f32; 4]>,
    pub(super) tmp2: Vec<[f32; 4]>,
    pub(super) blurred: Vec<[f32; 4]>,
    /// What each written pixel left over, row by row (copied into `left` after the rounding).
    pub(super) lefts: Vec<Left>,
    pub(super) out: Vec<u32>,
}

impl Scratch {
    pub(super) fn new(doc: &Doc, source: Option<Arc<PickupSource>>) -> Self {
        Scratch {
            left: Leftovers::new(doc.width(), doc.height()),
            mask: None,
            cell_mask: Vec::new(),
            cell_key: (0, 0, [0; 4], 0),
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
            out: Vec::new(),
        }
    }
}

/// Alpha lock for a working colour (premultiplied, alpha 0..=1): `now`, what the lay-down made
/// of `under`, rescaled to `under`'s alpha, so the colour changes and the layer's shape never
/// does. The WGSL `lock_alpha` in `gpu_wet/smudge.wgsl` must match.
#[inline]
pub(super) fn lock_alpha(under: [f32; 4], now: [f32; 4]) -> [f32; 4] {
    if now[3] <= 1e-6 {
        return under;
    }
    let k = under[3] / now[3];
    [now[0] * k, now[1] * k, now[2] * k, under[3]]
}

/// How many taps across a cell of `cell` px averages when it reads the canvas (the GPU's
/// `clamp(cell, 1, 3)`).
pub(super) fn cell_taps(cell: i32) -> usize {
    cell.clamp(1, 3) as usize
}

/// The working picture under one grid cell: the mean of `n` x `n` bilinear taps spread over the
/// cell (a cheap box filter, so a coarse grid is not aliased). `(cx, cy)` is the cell's centre in
/// canvas pixels, `rg` the region `work` holds (`rw` x `rh`); taps beyond it clamp to its edge.
pub(super) fn tap_avg(work: &[[f32; 4]], rw: usize, rh: usize, rg: IRect, cx: f64, cy: f64, cell: f64, n: usize) -> [f32; 4] {
    let (ox, oy) = (rg.x0 as f64 + 0.5, rg.y0 as f64 + 0.5);
    let nf = n as f64;
    let mut sum = [0.0f32; 4];
    for b in 0..n {
        let v = cy + ((b as f64 + 0.5) / nf - 0.5) * cell - oy;
        for a in 0..n {
            let u = cx + ((a as f64 + 0.5) / nf - 0.5) * cell - ox;
            let s = sample_img(work, rw, rh, u, v);
            for k in 0..4 {
                sum[k] += s[k];
            }
        }
    }
    let inv = 1.0 / (n * n) as f32;
    for k in 0..4 {
        sum[k] *= inv;
    }
    sum
}

/// Gaussian blur of a `w` x `h` picture along its rows (`horizontal`) or columns, `r` taps either
/// side, clamped at the edges; the GPU's `soften_h` / `soften_v`.
pub(super) fn gauss_pass(src: &[[f32; 4]], w: usize, h: usize, sigma: f32, r: usize, horizontal: bool, dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let taps = gauss_taps(sigma, r);
    // Both directions run through memory in order (no per-tap clamping): rows are padded with
    // their edge pixels, columns are summed a whole row at a time. Bands of rows run in parallel.
    crate::compute::par_chunks(dst, blur_band(w), |band, out| {
        let y0 = band * blur_band(w) / w;
        let mut padded = if horizontal { vec![[0.0f32; 4]; w + 2 * r] } else { Vec::new() };
        for (dy, out) in out.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            if horizontal {
                let row = &src[y * w..(y + 1) * w];
                padded[..r].fill(row[0]);
                padded[r..r + w].copy_from_slice(row);
                padded[r + w..].fill(row[w - 1]);
                for (x, o) in out.iter_mut().enumerate() {
                    let mut sum = [0.0f32; 4];
                    for (p, wk) in padded[x..x + 2 * r + 1].iter().zip(&taps) {
                        for c in 0..4 {
                            sum[c] += p[c] * wk;
                        }
                    }
                    *o = sum;
                }
            } else {
                for (i, wk) in taps.iter().enumerate() {
                    let sy = (y as isize + i as isize - r as isize).clamp(0, h as isize - 1) as usize;
                    for (o, p) in out.iter_mut().zip(&src[sy * w..(sy + 1) * w]) {
                        for c in 0..4 {
                            o[c] += p[c] * wk;
                        }
                    }
                }
            }
        }
    });
}

/// Beyond this many taps either side the CPU blurs recursively (`gauss_iir_pass`): the same
/// Gaussian at a cost that does not grow with its width. (The GPU always takes the taps.)
pub(super) const IIR_MIN_TAPS: usize = 24;

/// `gauss_pass` as a recursive filter (Young & van Vliet, 1995: three poles, forward then
/// backward), edges clamped: a constant cost per pixel whatever the sigma, within 3 levels of the
/// taps right beside a hard edge (its known error at a step) and far closer elsewhere. Rows run in parallel; the vertical pass walks down all columns at once.
pub(super) fn gauss_iir_pass(src: &[[f32; 4]], w: usize, h: usize, sigma: f32, horizontal: bool, dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let s = sigma as f64;
    let q = if s >= 2.5 { 0.98711 * s - 0.96330 } else { 3.97156 - 4.14554 * (1.0 - 0.26891 * s).sqrt() };
    let (q2, q3) = (q * q, q * q * q);
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let b = [(2.44413 * q + 2.85619 * q2 + 1.26661 * q3) / b0, -(1.4281 * q2 + 1.26661 * q3) / b0, 0.422205 * q3 / b0];
    let big_b = (1.0 - (b[0] + b[1] + b[2])) as f32;
    let b = b.map(|v| v as f32);
    // One line of `n` pixels (`at(i)` its i-th) filtered into `out`.
    let line = |n: usize, at: &dyn Fn(usize) -> [f32; 4], out: &mut dyn FnMut(usize, [f32; 4])| {
        let mut fwd = vec![[0.0f32; 4]; n];
        let first = at(0);
        let (mut w1, mut w2, mut w3) = (first, first, first);
        for i in 0..n {
            let x = at(i);
            let mut v = [0.0f32; 4];
            for k in 0..4 {
                v[k] = big_b * x[k] + b[0] * w1[k] + b[1] * w2[k] + b[2] * w3[k];
            }
            (w3, w2, w1) = (w2, w1, v);
            fwd[i] = v;
        }
        let last = fwd[n - 1];
        let (mut y1, mut y2, mut y3) = (last, last, last);
        for i in (0..n).rev() {
            let mut v = [0.0f32; 4];
            for k in 0..4 {
                v[k] = big_b * fwd[i][k] + b[0] * y1[k] + b[1] * y2[k] + b[2] * y3[k];
            }
            (y3, y2, y1) = (y2, y1, v);
            out(i, v);
        }
    };
    if horizontal {
        par_chunks(dst, w, |y, row| line(w, &|i| src[y * w + i], &mut |i, v| row[i] = v));
    } else {
        // Columns in bands of 64, each walked down and back up.
        let bands: Vec<usize> = (0..w).step_by(64).collect();
        let done = crate::compute::par_map(&bands, |&x0| {
            let x1 = (x0 + 64).min(w);
            let mut out = vec![[0.0f32; 4]; (x1 - x0) * h];
            for x in x0..x1 {
                line(h, &|i| src[i * w + x], &mut |i, v| out[(x - x0) * h + i] = v);
            }
            (x0, x1, out)
        });
        for (x0, x1, out) in done {
            for x in x0..x1 {
                for y in 0..h {
                    dst[y * w + x] = out[(x - x0) * h + y];
                }
            }
        }
    }
}

/// The soften Gaussian's `2r + 1` taps, normalised (the GPU normalises the same sum at the end).
pub(super) fn gauss_taps(sigma: f32, r: usize) -> Vec<f32> {
    let inv = 1.0 / gauss_total(sigma, r);
    (0..=2 * r).map(|i| gauss(i.abs_diff(r) as f32, sigma) * inv).collect()
}

/// Pixels per parallel band of a blur pass: whole rows, about 16k pixels.
pub(super) fn blur_band(w: usize) -> usize {
    w * (16_384 / w.max(1)).max(1)
}

/// Bilinear sample of a `w` x `h` picture at (x, y) (pixel centres at whole numbers), clamped to it.
#[inline]
pub(super) fn bilinear(src: &[[f32; 4]], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let mut v = [0.0f32; 4];
    for c in 0..4 {
        let top = src[y0 * w + x0][c] + (src[y0 * w + x1][c] - src[y0 * w + x0][c]) * tx;
        let bottom = src[y1 * w + x0][c] + (src[y1 * w + x1][c] - src[y1 * w + x0][c]) * tx;
        v[c] = top + (bottom - top) * ty;
    }
    v
}

/// Gaussian blur along the direction `dir` only (a unit vector: the way the brush moves): the
/// directional smear of `motion_blur`; the GPU's `soften_h` in motion mode.
pub(super) fn motion_pass(src: &[[f32; 4]], w: usize, h: usize, sigma: f32, r: usize, dir: (f32, f32), dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let taps = gauss_taps(sigma, r);
    let ri = r as isize;
    crate::compute::par_chunks(dst, blur_band(w), |band, out| {
        let y0 = band * blur_band(w) / w;
        for (i, o) in out.iter_mut().enumerate() {
            let (x, y) = (i % w, y0 + i / w);
            let mut sum = [0.0f32; 4];
            for (k, wk) in (-ri..=ri).zip(&taps) {
                let p = bilinear(src, w, h, x as f32 + dir.0 * k as f32, y as f32 + dir.1 * k as f32);
                for c in 0..4 {
                    sum[c] += p[c] * wk;
                }
            }
            *o = sum;
        }
    });
}

/// Coverage of a round brush at an offset (`dx`, `dy`) from its centre: exact at any subpixel
/// position (the same maths as the circle case of `coverage`, but cheap enough to evaluate inside
/// the parallel laying loop).
#[inline]
pub(super) fn circle_cov(dx: f64, dy: f64, half: f64, hard: bool, soft: f64, inv_half: f64) -> f32 {
    let dist = (dx * dx + dy * dy).sqrt();
    if hard {
        (half - dist + 0.5).clamp(0.0, 1.0) as f32
    } else {
        soft_edge((1.0 - dist * inv_half) * soft) as f32
    }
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

/// The stamps of one pointer movement are laid down together on one float working region (read
/// from the canvas once, rounded and written back once). A batch ends before its region would
/// cover more than this many pixels, or hold more than `BATCH_MAX_STAMPS` stamps.
pub(super) const BATCH_MIN_AREA: i64 = 400_000;

pub(super) const BATCH_MAX_AREA: i64 = 2_000_000;

pub(super) const BATCH_MAX_STAMPS: usize = 48;

impl Smudge {
    /// Read the region into `rows` (as stored) and `work` (the exact values, in the mixing space).
    pub(super) fn load(&mut self, doc: &Doc, rg: IRect) {
        let rw = (rg.x1 - rg.x0) as usize;
        let rh = (rg.y1 - rg.y0) as usize;
        self.cpu.rows.clear();
        self.cpu.rows.resize(rw * rh, 0);
        for (j, y) in (rg.y0..rg.y1).enumerate() {
            doc.read_row(y, rg.x0, &mut self.cpu.rows[j * rw..(j + 1) * rw], false);
        }
        self.cpu.work.clear();
        self.cpu.work.resize(rw * rh, [0.0; 4]);
        let (rows, left, space) = (&self.cpu.rows, &self.cpu.left, self.space);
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
            par_chunks(&mut self.cpu.work, rw, conv);
        } else {
            for (j, out) in self.cpu.work.chunks_mut(rw).enumerate() {
                conv(j, out);
            }
        }
        self.load_source(rg);
    }

    /// `load` for the layers around (when picking up from them): the two flattened pictures for
    /// region `rg`, and `seen` over all of it.
    pub(super) fn load_source(&mut self, rg: IRect) {
        let Some(src) = self.cpu.source.clone() else { return };
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let space = self.space;
        self.cpu.below.clear();
        self.cpu.above.clear();
        let (b, a) = &mut self.cpu.src_rows;
        b.resize(rw, 0);
        a.resize(rw, 0);
        for y in rg.y0..rg.y1 {
            src.read_row(y, rg.x0, b, a);
            self.cpu.below.extend(b.iter().map(|&p| space.to_work(p)));
            self.cpu.above.extend(a.iter().map(|&p| space.to_work(p)));
        }
        self.cpu.seen.clear();
        self.cpu.seen.resize(rw * rh, [0.0; 4]);
        self.refresh_seen(rg, rg);
    }

    /// Recompute `seen` over `area` (inside the working region `rg`) after paint was laid there.
    pub(super) fn refresh_seen(&mut self, rg: IRect, area: IRect) {
        let Some(src) = self.cpu.source.as_ref() else { return };
        let rw = (rg.x1 - rg.x0) as usize;
        let opacity = src.opacity;
        for y in area.y0..area.y1 {
            let row = (y - rg.y0) as usize * rw;
            for i in row + (area.x0 - rg.x0) as usize..row + (area.x1 - rg.x0) as usize {
                self.cpu.seen[i] = source::seen(self.cpu.work[i], opacity, self.cpu.below[i], self.cpu.above[i]);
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
                let m = self.cpu.cell_mask[j * g + i];
                if m <= 0.0 {
                    continue;
                }
                let cx = gl + (i as f64 + 0.5) * cellf;
                let t = (((cx - x) * dir.0 + (cy - y) * dir.1) / half).clamp(-1.0, 1.0);
                let lead = (0.5 + 0.5 * t) as f32;
                let w = m * (lead * lead + 0.02);
                let under = tap_avg(if self.cpu.source.is_some() { &self.cpu.seen } else { &self.cpu.work }, rw, rh, rg, cx, cy, cellf, taps);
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
                self.carry[j * g + i] = tap_avg(if self.cpu.source.is_some() { &self.cpu.seen } else { &self.cpu.work }, rw, rh, rg, cx, cy, cellf, taps);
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
        let img: &[[f32; 4]] = if self.cpu.source.is_some() { &self.cpu.seen } else { &self.cpu.work };
        let mask = &self.cpu.cell_mask;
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
            coverage(st, &d, self.size, fp, &mut self.cpu.mask, &mut self.cpu.cov);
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
                self.cpu.tmp.clear();
                for yy in sb.y0..sb.y1 {
                    let s = ((yy - rg.y0) as usize) * rw + (sb.x0 - rg.x0) as usize;
                    let img = if self.cpu.source.is_some() { &self.cpu.seen } else { &self.cpu.work };
                    self.cpu.tmp.extend_from_slice(&img[s..s + sw]);
                }
                if self.motion {
                    // Along the stroke only: a directional smear (no movement, no blur).
                    motion_pass(&self.cpu.tmp, sw, sh, sigma, r, (dir.0 as f32, dir.1 as f32), &mut self.cpu.blurred);
                } else if r > IIR_MIN_TAPS {
                    gauss_iir_pass(&self.cpu.tmp, sw, sh, sigma, true, &mut self.cpu.tmp2);
                    gauss_iir_pass(&self.cpu.tmp2, sw, sh, sigma, false, &mut self.cpu.blurred);
                } else {
                    gauss_pass(&self.cpu.tmp, sw, sh, sigma, r, true, &mut self.cpu.tmp2);
                    gauss_pass(&self.cpu.tmp2, sw, sh, sigma, r, false, &mut self.cpu.blurred);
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
        let (cov, carry, blurred) = (&self.cpu.cov, &self.carry, &self.cpu.blurred);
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
        let rows = &mut self.cpu.work[rows_start * rw..(rows_start + fh) * rw];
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
        self.cpu.lefts.clear();
        self.cpu.lefts.resize(fw * fh, Left::default());
        {
            let work = &self.cpu.work;
            let round = |ri: usize, row: &mut [Left]| {
                let base = ((fp.y0 - rg.y0) as usize + ri) * rw + (fp.x0 - rg.x0) as usize;
                let y = fp.y0 + ri as i32;
                for (i, l) in row.iter_mut().enumerate() {
                    *l = quantize(space.from_work(work[base + i]), threshold(fp.x0 + i as i32, y, seed));
                }
            };
            if fw * fh >= PARALLEL_MIN_AREA {
                par_chunks(&mut self.cpu.lefts, fw, round);
            } else {
                for (ri, row) in self.cpu.lefts.chunks_mut(fw).enumerate() {
                    round(ri, row);
                }
            }
        }
        self.cpu.out.clear();
        self.cpu.out.extend(self.cpu.lefts.iter().map(|l| l.px));
        for j in 0..fh {
            let py = fp.y0 + j as i32;
            let ty = py / TILE;
            let row0 = ((py % TILE) * TILE) as usize;
            let mut x = fp.x0;
            while x < fp.x1 {
                let tx = x / TILE;
                let seg_end = fp.x1.min((tx + 1) * TILE);
                let tile = self.cpu.left.tile_mut(tx, ty);
                let (i0, i1) = (j * fw + (x - fp.x0) as usize, j * fw + (seg_end - fp.x0) as usize);
                let t0 = row0 + (x % TILE) as usize;
                tile[t0..t0 + (i1 - i0)].copy_from_slice(&self.cpu.lefts[i0..i1]);
                x = seg_end;
            }
        }
        for ri in 0..fh {
            let py = fp.y0 + ri as i32;
            let src = ((py - rg.y0) as usize) * rw + (fp.x0 - rg.x0) as usize;
            let row = &self.cpu.out[ri * fw..(ri + 1) * fw];
            if row != &self.cpu.rows[src..src + fw] {
                doc.write_row(py, fp.x0, row);
            }
        }
    }
    /// How far beyond the footprint the canvas is read: the carried grid reaches a cell past the
    /// brush (and each cell averages taps half a cell either side), the blur reaches its radius.
    pub(super) fn margin(&self) -> i32 {
        match self.kind {
            SmudgeKind::Soften => self.soften_kernel().1 as i32 + 1,
            _ => self.cell + 2,
        }
    }

    /// The region read for a footprint (or the union of several).
    pub(super) fn region_for(&self, fp: IRect) -> IRect {
        let m = self.margin();
        let (w, h) = self.canvas;
        IRect { x0: (fp.x0 - m).max(0), y0: (fp.y0 - m).max(0), x1: (fp.x1 + m).min(w), y1: (fp.y1 + m).min(h) }
    }

    /// How much of each cell of the carried grid the footprint covers (as the stamp now turns):
    /// how much paint a cell exchanges. The GPU's `cell_coverage`.
    pub(super) fn ensure_cell_mask(&mut self, st: &BrushProgram) {
        // (In the grid's own frame: turned with it, the footprint is turned by what is left.)
        let angle = self.angle - self.carry_angle;
        let bits = [st.roundness.to_bits(), st.hardness.to_bits(), st.aspect.to_bits(), angle.to_bits()];
        let key = (self.size, self.cell, bits, st.shape.index());
        if self.cpu.cell_key == key && self.cpu.cell_mask.len() == self.g * self.g {
            return;
        }
        let (g, cellf, half) = (self.g, self.cell as f64, self.size as f64 * 0.5);
        let (sin, cos) = angle.sin_cos();
        self.cpu.cell_mask.clear();
        for j in 0..g {
            let ry = ((j as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
            for i in 0..g {
                let rx = ((i as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
                let (u, v) = (rx * cos + ry * sin, -rx * sin + ry * cos);
                self.cpu.cell_mask.push(tip_at(st, u, v) as f32);
            }
        }
        self.cpu.cell_key = key;
    }

    /// The CPU reference (tests that did not ask for the GPU): stamps in batches over a bounded
    /// region, each read once and written back once.
    pub(super) fn run_cpu(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], strength: f32, e: f64) {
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
    /// One batch: read the region once, stamp every position on the float copy, write back once.
    pub(super) fn batch(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], union: IRect, strength: f32, e: f64) {
        if union.x0 >= union.x1 || union.y0 >= union.y1 {
            if let Some(&p) = pts.last() {
                self.last = p; // off the canvas: nothing to read or write
            }
            return;
        }
        let rg = self.region_for(union);
        self.load(&*doc, rg);
        for &(x, y) in pts {
            self.stamp(st, rg, x, y, strength, e);
        }
        self.flush(doc, union, rg);
    }
}
