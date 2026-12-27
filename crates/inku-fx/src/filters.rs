//! Filters: sharpen, noise, vignette, emboss, glow, RGB shift, glitch, normal map,
//! line art and distortions.

use super::*;

pub const SHARPEN: &[ParamDef] = &[
    slider("amount", "Amount", 0.0, 300.0, 1.0, 100.0, "%"),
    slider("radius", "Radius", 0.5, 20.0, 0.5, 1.5, " px"),
];

pub const NOISE: &[ParamDef] = &[
    slider("amount", "Amount", 0.0, 100.0, 1.0, 20.0, "%"),
    slider("size", "Grain size", 1.0, 16.0, 1.0, 1.0, " px"),
    toggle("mono", "Monochrome", true),
    slider("seed", "Seed", 0.0, 999.0, 1.0, 1.0, ""),
];

pub const VIGNETTE: &[ParamDef] = &[
    slider("amount", "Strength", 0.0, 100.0, 1.0, 50.0, "%"),
    slider("size", "Size", 10.0, 100.0, 1.0, 60.0, "%"),
    slider("softness", "Softness", 0.0, 100.0, 1.0, 50.0, "%"),
    colour("colour", "Colour", [0, 0, 0]),
    place("cx", "Centre X"),
    place("cy", "Centre Y"),
];

pub const EMBOSS: &[ParamDef] = &[
    angle("light", "Light from", 135.0),
    slider("depth", "Depth", 0.5, 20.0, 0.5, 4.0, ""),
    choice("colours", "Colours", &["Grey relief", "Keep colours"], 0),
];

pub const GLOW: &[ParamDef] = &[
    slider_c("radius", "Radius", 1.0, 100.0, 1.0, 12.0, " px", 0.1),
    slider("threshold", "Threshold", 0.0, 100.0, 1.0, 60.0, "%"),
    slider("intensity", "Intensity", 0.0, 200.0, 1.0, 80.0, "%"),
];

pub const RGBSHIFT: &[ParamDef] = &[
    choice("mode", "Split", &["Linear", "Radial (lens)"], 0),
    slider_c("amount", "Amount", 0.0, 60.0, 0.5, 6.0, " px", 0.08),
    shown_for(angle("angle", "Direction", 0.0), "mode", &[0]),
    shown_for(place("cx", "Centre X"), "mode", &[1]),
    shown_for(place("cy", "Centre Y"), "mode", &[1]),
];

pub const GLITCH: &[ParamDef] = &[
    slider("intensity", "Intensity", 0.0, 100.0, 1.0, 40.0, "%"),
    slider_c("slice", "Slice height", 1.0, 200.0, 1.0, 40.0, " px", 0.2),
    slider_c("shift", "Max shift", 0.0, 400.0, 1.0, 60.0, " px", 0.3),
    slider("split", "RGB split", 0.0, 40.0, 1.0, 4.0, " px"),
    choice("direction", "Slices run", &["Horizontally", "Vertically"], 0),
    slider("seed", "Seed", 0.0, 999.0, 1.0, 1.0, ""),
];

pub const NORMAL: &[ParamDef] = &[
    choice("source", "Height from", &["Brightness", "Red", "Green", "Blue", "Opacity"], 0),
    slider("strength", "Strength", 0.5, 40.0, 0.5, 8.0, ""),
    slider("smooth", "Smoothing", 0.0, 12.0, 0.5, 0.0, " px"),
    toggle("invert", "Invert height", false),
    toggle("flip", "Flip green (DirectX)", false),
];

pub const LINEART: &[ParamDef] = &[
    choice("method", "Method", &["Edges (Sobel)", "Sketch (DoG)"], 0),
    slider("sensitivity", "Sensitivity", 0.0, 100.0, 1.0, 50.0, "%"),
    slider("smooth", "Smoothing", 0.0, 10.0, 0.5, 1.0, " px"),
    slider("thickness", "Thickness", 1.0, 8.0, 1.0, 1.0, " px"),
    slider("softness", "Softness", 0.0, 100.0, 1.0, 20.0, "%"),
    colour("ink", "Line colour", [0, 0, 0]),
    colour("paper", "Paper colour", [255, 255, 255]),
    toggle("clear", "Transparent paper", false),
];

pub const DISTORT: &[ParamDef] = &[
    choice("kind", "Distortion", &["Wave", "Ripple", "Twirl", "Bulge / pinch", "Turbulence", "Black hole", "Broken mirror"], 0),
    slider("strength", "Strength", -100.0, 100.0, 1.0, 40.0, "%"),
    slider_c("size", "Size", 4.0, 1000.0, 1.0, 120.0, " px", 0.8),
    shown_for(angle("angle", "Direction", 0.0), "kind", &[0]),
    shown_for(place("cx", "Centre X"), "kind", &[1, 2, 3, 5]),
    shown_for(place("cy", "Centre Y"), "kind", &[1, 2, 3, 5]),
    shown_for(slider("detail", "Detail", 1.0, 8.0, 1.0, 4.0, ""), "kind", &[4]),
    shown_for(slider("swirl", "Drag round", -100.0, 100.0, 1.0, 30.0, "%"), "kind", &[5]),
    shown_for(slider("seed", "Seed", 0.0, 999.0, 1.0, 1.0, ""), "kind", &[4, 6]),
];

/// Vignette's centre in pixels (its "cx" / "cy", 50% when unset), and the half sizes its
/// distances are measured in (shared with the GPU path).
pub(crate) fn vignette_centre(p: &Params, w: usize, h: usize) -> (f32, f32, f32, f32) {
    let (half_w, half_h) = ((w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0);
    let (u, v) = centre_share(p);
    (u * (w as f32 - 1.0), v * (h as f32 - 1.0), half_w.max(1.0), half_h.max(1.0))
}

/// RGB shift's lens centre in pixels, and the shift per pixel from it at `amount` (shared with
/// the GPU path): the same shift wherever the centre is.
pub(crate) fn rgbshift_centre(p: &Params, w: usize, h: usize, amount: f32) -> (f32, f32, f32) {
    let (half_w, half_h) = (w as f32 / 2.0, h as f32 / 2.0);
    let (u, v) = centre_share(p);
    (u * w as f32, v * h as f32, amount / (half_w * half_w + half_h * half_h).sqrt().max(1.0))
}

/// An effect's "cx" / "cy" as shares of the canvas (the middle when unset).
fn centre_share(p: &Params) -> (f32, f32) {
    let share = |key| p.get(key).map_or(0.5, |_| (p.num(key) / 100.0) as f32);
    (share("cx"), share("cy"))
}

pub fn run_glitch(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let vertical = p.index("direction") == 1;
    let lines = if vertical { w } else { h };
    let intensity = (p.num("intensity") / 100.0) as f32;
    let max_h = p.num("slice").max(1.0) as f32;
    let max_shift = p.num("shift") as f32;
    let split = p.num("split") as f32;
    let seed = p.num("seed") as u32;
    let mut shift = vec![0i32; lines];
    let mut apart = vec![0i32; lines];
    let (mut at, mut band) = (0usize, 0u32);
    while at < lines {
        let len = 1 + (unit(hash3(seed, band, 1)) * max_h) as usize;
        let on = unit(hash3(seed, band, 2)) < intensity;
        let s = if on { ((unit(hash3(seed, band, 3)) * 2.0 - 1.0) * max_shift) as i32 } else { 0 };
        let t = if on { ((unit(hash3(seed, band, 4)) * 2.0 - 1.0) * split) as i32 } else { 0 };
        for l in at..(at + len).min(lines) {
            shift[l] = s;
            apart[l] = t;
        }
        at += len;
        band += 1;
    }
    run_along(&px, w, h, if vertical { 270.0 } else { 0.0 }, |line, inp, out| {
        let n = inp.len() as i32;
        let (s, t) = (shift[line], apart[line]);
        if s == 0 && t == 0 {
            out.copy_from_slice(inp);
            return;
        }
        for x in 0..n {
            let at = |i: i32| inp[i.rem_euclid(n) as usize].to_ne_bytes();
            let (c, r, b) = (at(x - s), at(x - s + t), at(x - s - t));
            let a = c[3].max(r[3]).max(b[3]);
            out[x as usize] = u32::from_ne_bytes([r[0].min(a), c[1].min(a), b[2].min(a), a]);
        }
    })
}
