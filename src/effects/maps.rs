//! Float maps shared by the effects: pixels to and from floats, per-pixel and separable
//! passes, box and Gaussian blurs of a map, and a running maximum.

use super::*;

pub(super) fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Straight colour (0..1 each) and opacity (0..1) of a premultiplied pixel.
pub(super) fn to_f(p: u32) -> ([f32; 3], f32) {
    let s = straight(p);
    ([s[0] as f32 / 255.0, s[1] as f32 / 255.0, s[2] as f32 / 255.0], s[3] as f32 / 255.0)
}

pub(super) fn from_f(c: [f32; 3], a: f32) -> u32 {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    premultiply([b(c[0]), b(c[1]), b(c[2])], b(a))
}

pub(super) fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

pub(super) fn rgb_f(c: [u8; 3]) -> [f32; 3] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
}

pub(super) fn luma_f(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Every pixel on its own, on all cores.
pub(super) fn each_pixel(mut px: Vec<u32>, w: usize, f: impl Fn(u32) -> u32 + Sync) -> Vec<u32> {
    par_chunks(&mut px, w.max(1), |_, row| {
        for v in row.iter_mut() {
            *v = f(*v);
        }
    });
    px
}

/// The pixels as numbers, one per pixel, for effects that work on a height or brightness map.
pub(super) fn to_map(px: &[u32], w: usize, f: impl Fn(u32) -> f32 + Sync) -> Vec<f32> {
    let mut out = vec![0f32; px.len()];
    par_chunks(&mut out, w.max(1), |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = f(px[y * w + x]);
        }
    });
    out
}

pub(super) fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[x * h + y] = src[y * w + x];
        }
    }
    out
}

/// `f(row in, row out)` on every row of a map.
pub(super) fn rows_f32(src: &[f32], w: usize, h: usize, f: impl Fn(&[f32], &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    par_chunks(&mut out, w.max(1), |y, row| f(&src[y * w..(y + 1) * w], row));
    out
}

/// `f` along every row, then along every column.
pub(super) fn separable(src: &[f32], w: usize, h: usize, f: impl Fn(&[f32], &mut [f32]) + Sync) -> Vec<f32> {
    let a = rows_f32(src, w, h, &f);
    let t = transpose(&a, w, h);
    let b = rows_f32(&t, h, w, &f);
    transpose(&b, h, w)
}

/// A running average `r` either side, the edge value repeating outward.
pub(super) fn box_row(inp: &[f32], out: &mut [f32], r: usize) {
    let n = inp.len();
    if n == 0 {
        return;
    }
    let mut pre = vec![0f32; n + 1];
    for i in 0..n {
        pre[i + 1] = pre[i] + inp[i];
    }
    let win = (2 * r + 1) as f32;
    let last = n as isize - 1;
    for i in 0..n {
        let (lo, hi) = (i as isize - r as isize, i as isize + r as isize);
        let (lo_c, hi_c) = (lo.max(0) as usize, hi.min(last) as usize);
        let mut sum = pre[hi_c + 1] - pre[lo_c];
        if lo < 0 {
            sum += inp[0] * (-lo) as f32;
        }
        if hi > last {
            sum += inp[n - 1] * (hi - last) as f32;
        }
        out[i] = sum / win;
    }
}

#[cfg(test)]
pub(crate) fn tests_gauss_f32(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    gauss_f32(src, w, h, sigma)
}

/// A gaussian-ish blur of a map (three box blurs).
pub(super) fn gauss_f32(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let mut img = src.to_vec();
    for r in gaussian_boxes(sigma) {
        if r > 0 {
            img = separable(&img, w, h, |i, o| box_row(i, o, r));
        }
    }
    img
}

/// The biggest value within `r` pixels (a square), for thickening lines.
pub(super) fn max_row(inp: &[f32], out: &mut [f32], r: usize) {
    let n = inp.len();
    for i in 0..n {
        let (lo, hi) = (i.saturating_sub(r), (i + r).min(n - 1));
        let mut m = 0f32;
        for v in &inp[lo..=hi] {
            m = m.max(*v);
        }
        out[i] = m;
    }
}
