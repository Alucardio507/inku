//! Filters: sharpen, pixelate, noise, vignette, emboss, glow, RGB shift, glitch, normal map,
//! line art and distortions.

use super::*;
use std::f32::consts::TAU;

pub const SHARPEN: &[ParamDef] = &[
    slider("amount", "Amount", 0.0, 300.0, 1.0, 100.0, "%"),
    slider("radius", "Radius", 0.5, 20.0, 0.5, 1.5, " px"),
];

pub const PIXELATE: &[ParamDef] = &[
    slider_c("size", "Pixel size", 2.0, 128.0, 1.0, 8.0, " px", 0.25),
    choice("mode", "Take the", &["Average", "Centre pixel"], 0),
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
    slider("cx", "Centre X", 0.0, 100.0, 1.0, 50.0, "%"),
    slider("cy", "Centre Y", 0.0, 100.0, 1.0, 50.0, "%"),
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
    shown_for(slider("cx", "Centre X", 0.0, 100.0, 1.0, 50.0, "%"), "mode", &[1]),
    shown_for(slider("cy", "Centre Y", 0.0, 100.0, 1.0, 50.0, "%"), "mode", &[1]),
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
    choice("kind", "Distortion", &["Wave", "Ripple", "Twirl", "Bulge / pinch"], 0),
    slider("strength", "Strength", -100.0, 100.0, 1.0, 40.0, "%"),
    slider_c("size", "Size", 4.0, 1000.0, 1.0, 120.0, " px", 0.8),
    shown_for(angle("angle", "Direction", 0.0), "kind", &[0]),
    shown_for(slider("cx", "Centre X", 0.0, 100.0, 1.0, 50.0, "%"), "kind", &[1, 2, 3]),
    shown_for(slider("cy", "Centre Y", 0.0, 100.0, 1.0, 50.0, "%"), "kind", &[1, 2, 3]),
];

pub fn run_sharpen(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let amount = (p.num("amount") / 100.0) as f32;
    let radii = gaussian_boxes(p.num("radius")).to_vec();
    let rows = map_rows(&px, w, h, |_, i, o| blur_line(i, o, &radii));
    let soft = map_columns(&rows, w, h, |_, i, o| blur_line(i, o, &radii));
    let mut out = px.clone();
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (a, b) = (px[y * w + x].to_ne_bytes(), soft[y * w + x].to_ne_bytes());
            let mut v = [0u8; 4];
            v[3] = a[3];
            for c in 0..3 {
                let d = a[c] as f32 + (a[c] as f32 - b[c] as f32) * amount;
                v[c] = d.round().clamp(0.0, a[3] as f32) as u8;
            }
            *o = u32::from_ne_bytes(v);
        }
    });
    out
}

pub fn run_pixelate(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let b = p.num("size").round().max(1.0) as usize;
    if p.index("mode") == 0 {
        let (small, sw, _) = downscale(&px, w, h, b);
        return upscale(&small, sw, w, h, b);
    }
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        let cy = ((y / b) * b + b / 2).min(h - 1);
        for (x, o) in row.iter_mut().enumerate() {
            let cx = ((x / b) * b + b / 2).min(w - 1);
            *o = px[cy * w + cx];
        }
    });
    out
}

pub fn run_noise(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let amount = (p.num("amount") / 100.0) as f32 * 255.0;
    let size = p.num("size").round().max(1.0) as usize;
    let mono = p.flag("mono");
    let seed = p.num("seed") as u32;
    let mut out = px.clone();
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let b = px[y * w + x].to_ne_bytes();
            if b[3] == 0 {
                continue;
            }
            let (gx, gy) = ((x / size) as u32, (y / size) as u32);
            let n = |ch: u32| (unit(hash3(gx, gy, seed.wrapping_mul(7).wrapping_add(ch))) * 2.0 - 1.0) * amount;
            let a = b[3] as f32;
            let mut v = [0u8; 4];
            v[3] = b[3];
            for c in 0..3 {
                let d = if mono { n(0) } else { n(c as u32) };
                v[c] = (b[c] as f32 + d * a / 255.0).round().clamp(0.0, a) as u8;
            }
            *o = u32::from_ne_bytes(v);
        }
    });
    out
}

pub fn run_vignette(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let amount = (p.num("amount") / 100.0) as f32;
    let inner = (p.num("size") / 100.0) as f32;
    let width = 0.05 + 0.5 * (p.num("softness") / 100.0) as f32;
    let colour = p.colour("colour");
    let (cx, cy, half_w, half_h) = vignette_centre(p, w, h);
    let mut out = px.clone();
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let src = px[y * w + x];
            let a = src.to_ne_bytes()[3];
            if a == 0 {
                continue;
            }
            let (dx, dy) = ((x as f32 - cx) / half_w, (y as f32 - cy) / half_h);
            let d = (dx * dx + dy * dy).sqrt() / std::f32::consts::SQRT_2;
            let t = smoothstep(inner - width, inner + width, d) * amount;
            *o = lerp_pixel(src, premultiply(colour, a), t);
        }
    });
    out
}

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

pub fn run_emboss(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let a = p.num("light").to_radians();
    let (lx, ly) = (a.cos() as f32, -(a.sin() as f32));
    let depth = p.num("depth") as f32 * 2.0;
    let keep = p.index("colours") == 1;
    let height = to_map(&px, w, |v| luma8(v.to_ne_bytes()) as f32 / 255.0);
    let mut out = px.clone();
    par_chunks(&mut out, w, |y, row| {
        let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for (x, o) in row.iter_mut().enumerate() {
            let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let gx = (height[y * w + xp] - height[y * w + xm]) / 2.0;
            let gy = (height[yp * w + x] - height[ym * w + x]) / 2.0;
            let lit = 0.5 - (gx * lx + gy * ly) * depth;
            let src = px[y * w + x];
            let al = src.to_ne_bytes()[3];
            if al == 0 {
                continue;
            }
            if keep {
                let (c, a) = to_f(src);
                let k = lit.clamp(0.0, 1.0) * 2.0;
                *o = from_f([c[0] * k, c[1] * k, c[2] * k], a);
            } else {
                let g = lit.clamp(0.0, 1.0);
                *o = from_f([g, g, g], al as f32 / 255.0);
            }
        }
    });
    out
}

pub fn run_glow(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let threshold = (p.num("threshold") / 100.0) as f32;
    let intensity = (p.num("intensity") / 100.0) as f32;
    let radii = gaussian_boxes(p.num("radius")).to_vec();
    let bright = each_pixel(px.clone(), w, |v| {
        let l = luma8(straight(v)) as f32 / 255.0;
        let k = ((l - threshold) / (1.0 - threshold + 1e-3)).clamp(0.0, 1.0);
        let b = v.to_ne_bytes();
        u32::from_ne_bytes([(b[0] as f32 * k) as u8, (b[1] as f32 * k) as u8, (b[2] as f32 * k) as u8, (b[3] as f32 * k) as u8])
    });
    let rows = map_rows(&bright, w, h, |_, i, o| blur_line(i, o, &radii));
    let glow = map_columns(&rows, w, h, |_, i, o| blur_line(i, o, &radii));
    let mut out = px.clone();
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (a, g) = (unpack(px[y * w + x]), unpack(glow[y * w + x]));
            let alpha = a[3] + g[3] * intensity * (1.0 - a[3] / 255.0);
            *o = pack([a[0] + g[0] * intensity, a[1] + g[1] * intensity, a[2] + g[2] * intensity, alpha]);
        }
    });
    out
}

pub fn run_rgbshift(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let amount = p.num("amount") as f32;
    let a = p.num("angle").to_radians();
    let (dx, dy) = (a.cos() as f32 * amount, -(a.sin() as f32) * amount);
    let radial = p.index("mode") == 1;
    let (cx, cy, k) = rgbshift_centre(p, w, h, amount);
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (ox, oy) = if radial { ((x as f32 - cx) * k, (y as f32 - cy) * k) } else { (dx, dy) };
            let r = sample(&px, w, h, x as f32 + ox, y as f32 + oy);
            let g = unpack(px[y * w + x]);
            let b = sample(&px, w, h, x as f32 - ox, y as f32 - oy);
            *o = pack([r[0], g[1], b[2], r[3].max(g[3]).max(b[3])]);
        }
    });
    out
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

pub fn run_normal(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let source = p.index("source");
    let mut height = to_map(&px, w, |v| {
        let b = v.to_ne_bytes();
        (match source {
            0 => luma8(b) as f32,
            1 => b[0] as f32,
            2 => b[1] as f32,
            3 => b[2] as f32,
            _ => b[3] as f32,
        }) / 255.0
    });
    let smooth = p.num("smooth");
    if smooth > 0.0 {
        height = gauss_f32(&height, w, h, smooth);
    }
    if p.flag("invert") {
        for v in height.iter_mut() {
            *v = 1.0 - *v;
        }
    }
    let k = p.num("strength") as f32 / 8.0;
    let flip = if p.flag("flip") { -1.0 } else { 1.0 };
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for (x, o) in row.iter_mut().enumerate() {
            let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let g = |xx: usize, yy: usize| height[yy * w + xx];
            let dx = (g(xp, ym) + 2.0 * g(xp, y) + g(xp, yp)) - (g(xm, ym) + 2.0 * g(xm, y) + g(xm, yp));
            let dy = (g(xm, yp) + 2.0 * g(x, yp) + g(xp, yp)) - (g(xm, ym) + 2.0 * g(x, ym) + g(xp, ym));
            let (nx, ny) = (-dx * k, dy * k * flip);
            let len = (nx * nx + ny * ny + 1.0).sqrt();
            let enc = |v: f32| ((v / len * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            *o = u32::from_ne_bytes([enc(nx), enc(ny), enc(1.0), 255]);
        }
    });
    out
}

pub fn run_lineart(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    // How light each pixel looks on white paper (so transparent counts as white).
    let lum = to_map(&px, w, |v| {
        let b = v.to_ne_bytes();
        ((luma8(b) as f32 + (255.0 - b[3] as f32)) / 255.0).min(1.0)
    });
    let smooth = p.num("smooth");
    let sensitivity = (p.num("sensitivity") / 100.0) as f32;
    let edge: Vec<f32> = if p.index("method") == 0 {
        let base = if smooth > 0.0 { gauss_f32(&lum, w, h, smooth) } else { lum };
        let mut e = vec![0f32; w * h];
        par_chunks(&mut e, w, |y, row| {
            let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for (x, o) in row.iter_mut().enumerate() {
                let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let g = |xx: usize, yy: usize| base[yy * w + xx];
                let dx = (g(xp, ym) + 2.0 * g(xp, y) + g(xp, yp)) - (g(xm, ym) + 2.0 * g(xm, y) + g(xm, yp));
                let dy = (g(xm, yp) + 2.0 * g(x, yp) + g(xp, yp)) - (g(xm, ym) + 2.0 * g(x, ym) + g(xp, ym));
                *o = (dx * dx + dy * dy).sqrt() / 4.0;
            }
        });
        e
    } else {
        let s1 = 0.8 + smooth * 0.5;
        let (a, b) = (gauss_f32(&lum, w, h, s1), gauss_f32(&lum, w, h, s1 * 1.6));
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs() * 3.0).collect()
    };
    let threshold = 0.5 * (1.0 - sensitivity) + 0.02;
    let band = ((p.num("softness") / 100.0) as f32 * threshold).max(1e-4);
    let mut strength: Vec<f32> = edge.iter().map(|e| ((e - (threshold - band)) / (2.0 * band)).clamp(0.0, 1.0)).collect();
    let thick = p.num("thickness").round().max(1.0) as usize - 1;
    if thick > 0 {
        strength = separable(&strength, w, h, |i, o| max_row(i, o, thick));
    }
    let (ink, paper) = (rgb_f(p.colour("ink")), rgb_f(p.colour("paper")));
    let clear = p.flag("clear");
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let s = strength[y * w + x];
            *o = if clear { from_f(ink, s) } else { from_f(mix3(paper, ink, s), 1.0) };
        }
    });
    out
}

pub fn run_distort(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let kind = p.index("kind");
    let strength = (p.num("strength") / 100.0) as f32;
    let size = p.num("size").max(1.0) as f32;
    let a = p.num("angle").to_radians();
    let (dir, perp) = ((a.cos() as f32, -(a.sin() as f32)), (a.sin() as f32, a.cos() as f32));
    let (cx, cy) = (p.num("cx") as f32 / 100.0 * w as f32, p.num("cy") as f32 / 100.0 * h as f32);
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (fx, fy) = (x as f32, y as f32);
            let (vx, vy) = (fx - cx, fy - cy);
            let r = (vx * vx + vy * vy).sqrt();
            let (sx, sy) = match kind {
                0 => {
                    let u = fx * perp.0 + fy * perp.1;
                    let d = strength * size * 0.5 * (TAU * u / size).sin();
                    (fx + dir.0 * d, fy + dir.1 * d)
                }
                1 => {
                    if r < 1e-3 {
                        (fx, fy)
                    } else {
                        let d = strength * size * 0.5 * (TAU * r / size).sin();
                        (fx + vx / r * d, fy + vy / r * d)
                    }
                }
                2 => {
                    let t = (1.0 - r / size).max(0.0);
                    let ang = strength * TAU * t * t;
                    let (s, c) = ang.sin_cos();
                    (cx + vx * c - vy * s, cy + vx * s + vy * c)
                }
                _ => {
                    let t = (r / size).min(1.0);
                    let k = 1.0 - strength.clamp(-0.95, 0.95) * (1.0 - t) * (1.0 - t);
                    (cx + vx * k, cy + vy * k)
                }
            };
            let s = sample(&px, w, h, sx, sy);
            *o = pack(s);
        }
    });
    out
}
