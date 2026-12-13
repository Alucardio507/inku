//! The wet engine's CPU reference kernels: sampling, the Gaussian soften (direct and IIR),
//! motion blur along the stroke, the round footprint's coverage, and the alpha lock.

use super::*;

/// Does the wet brush keep the layer's alpha (alpha lock On)? Reverse has no wet version: it
/// would block the stroke's own wet paint after its first stamp. The eraser never locks.
pub(super) fn locks_alpha(st: &BrushProgram) -> bool {
    st.alpha_lock == AlphaLock::On && !st.erases()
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

/// The sum of the soften Gaussian's `2r + 1` weights.
pub(super) fn gauss_total(sigma: f32, r: usize) -> f32 {
    gauss(0.0, sigma) + 2.0 * (1..=r).map(|k| gauss(k as f32, sigma)).sum::<f32>()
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
