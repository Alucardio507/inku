//! Lens blurs: bokeh (a disc or polygon aperture with highlight boost), zoom and spin.

use std::f32::consts::{PI, TAU};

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
