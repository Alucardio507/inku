//! Lens blurs: bokeh (a disc or polygon aperture with highlight boost), zoom and spin.

use super::*;
use std::f32::consts::{PI, TAU};

/// Bokeh: every pixel is the average of a shape (a disc, or a polygon) of samples around it, the
/// bright ones counting for more, so highlights bloom into the shape.
pub fn bokeh(src: &[u32], w: usize, h: usize, radius: f64, shape: usize, boost: f64) -> Vec<u32> {
    let offsets = bokeh_offsets(radius, shape);
    let boost = bokeh_boost(boost);
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut sum = [0f32; 4];
            let mut total = 0f32;
            for &(ox, oy) in &offsets {
                let s = sample(src, w, h, x as f32 + ox, y as f32 + oy);
                let lum = (0.3 * s[0] + 0.59 * s[1] + 0.11 * s[2]) / 255.0;
                let wt = 1.0 + boost * lum.powi(4);
                for c in 0..4 {
                    sum[c] += s[c] * wt;
                }
                total += wt;
            }
            let k = 1.0 / total;
            *o = pack([sum[0] * k, sum[1] * k, sum[2] * k, sum[3] * k]);
        }
    });
    out
}

/// How much brighter samples count in `bokeh` (shared with the GPU path).
pub(crate) fn bokeh_boost(boost: f64) -> f32 {
    (boost / 100.0) as f32 * 8.0
}

/// Where `bokeh` samples around a pixel: a disc or polygon of points (shared with the GPU path,
/// so both use the very same offsets).
pub(crate) fn bokeh_offsets(radius: f64, shape: usize) -> Vec<(f32, f32)> {
    let radius = radius as f32;
    let n = (radius * 4.0).clamp(12.0, 96.0) as usize;
    let sides = match shape {
        1 => 6.0f32,
        2 => 5.0,
        _ => 0.0,
    };
    let golden = 2.399_963_f32;
    (0..n)
        .map(|i| {
            let r = ((i as f32 + 0.5) / n as f32).sqrt();
            let a = i as f32 * golden;
            let mut r2 = r;
            if sides > 0.0 {
                let sector = TAU / sides;
                let am = a.rem_euclid(sector) - sector / 2.0;
                r2 = r * (PI / sides).cos() / am.cos();
            }
            (r2 * a.cos() * radius, r2 * a.sin() * radius)
        })
        .collect()
}

/// Zoom blur (`spin` false: streaks toward the centre) or spin blur (`spin` true: streaks around it).
pub fn radial_blur(src: &[u32], w: usize, h: usize, amount: f64, spin: bool, cx: f64, cy: f64) -> Vec<u32> {
    let (cx, cy) = radial_centre(w, h, cx, cy);
    let steps = radial_steps(w, h, amount, spin);
    let norm = 1.0 / steps.len() as f32;
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (vx, vy) = (x as f32 - cx, y as f32 - cy);
            let mut sum = [0f32; 4];
            for &(s, c) in &steps {
                let (sx, sy) = if spin { (cx + vx * c - vy * s, cy + vx * s + vy * c) } else { (cx + vx * s, cy + vy * s) };
                let s = sample(src, w, h, sx, sy);
                for c in 0..4 {
                    sum[c] += s[c];
                }
            }
            *o = pack([sum[0] * norm, sum[1] * norm, sum[2] * norm, sum[3] * norm]);
        }
    });
    out
}

/// The centre of `radial_blur` in pixels (shared with the GPU path).
pub(crate) fn radial_centre(w: usize, h: usize, cx: f64, cy: f64) -> (f32, f32) {
    (cx as f32 / 100.0 * w as f32, cy as f32 / 100.0 * h as f32)
}

/// The 33 steps of `radial_blur` (shared with the GPU path): spin, the (sine, cosine) of each
/// step's turn; zoom, (scale, unused).
pub(crate) fn radial_steps(w: usize, h: usize, amount: f64, spin: bool) -> Vec<(f32, f32)> {
    let min_side = w.min(h) as f64;
    let span = if spin {
        ((amount * 0.5).to_radians()).min(1.5) as f32
    } else {
        (amount / min_side).clamp(0.0, 0.5) as f32
    };
    let steps = 16i32;
    (-steps..=steps)
        .map(|t| {
            let f = t as f32 / steps as f32;
            if spin { (f * span).sin_cos() } else { (1.0 - f * span, 0.0) }
        })
        .collect()
}
