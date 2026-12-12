//! Colour adjustments: hue/saturation, brightness/contrast, invert, threshold, alpha
//! threshold, posterise, gradient map, and mapping to a palette (fixed or adaptive).

use super::*;

pub const HUESAT: &[ParamDef] = &[
    slider("hue", "Hue shift", -180.0, 180.0, 1.0, 0.0, "°"),
    slider("saturation", "Saturation", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("lightness", "Lightness", -100.0, 100.0, 1.0, 0.0, "%"),
];

pub const BRIGHT: &[ParamDef] = &[
    slider("brightness", "Brightness", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("contrast", "Contrast", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("gamma", "Gamma", 0.2, 3.0, 0.05, 1.0, ""),
];

pub const INVERT: &[ParamDef] = &[
    slider("amount", "Amount", 0.0, 100.0, 1.0, 100.0, "%"),
    toggle("red", "Red", true),
    toggle("green", "Green", true),
    toggle("blue", "Blue", true),
];

pub const THRESHOLD: &[ParamDef] = &[
    slider("level", "Level", 0.0, 100.0, 1.0, 50.0, "%"),
    slider("softness", "Softness", 0.0, 50.0, 1.0, 0.0, "%"),
    colour("dark", "Below", [0, 0, 0]),
    colour("light", "Above", [255, 255, 255]),
];

pub const ALPHA_THRESHOLD: &[ParamDef] = &[
    slider("level", "Level", 0.0, 100.0, 1.0, 50.0, "%"),
    choice("remove", "Remove", &["Below the level", "Above the level"], 0),
    toggle("solid", "Make the rest solid", false),
];

pub const POSTER: &[ParamDef] = &[slider("levels", "Levels", 2.0, 32.0, 1.0, 4.0, "")];

pub const GRADIENT: &[ParamDef] = &[
    colour("shadows", "Shadows", [26, 16, 51]),
    colour("mids", "Midtones", [214, 69, 107]),
    colour("lights", "Highlights", [255, 230, 168]),
    slider("amount", "Amount", 0.0, 100.0, 1.0, 100.0, "%"),
];

pub(super) const PALETTES: &[&str] =
    &["Adaptive", "Game Boy", "CGA", "PICO-8", "EGA", "Commodore 64", "Sweetie 16", "Black & white"];

pub const PALETTE: &[ParamDef] = &[
    choice("palette", "Palette", PALETTES, 0),
    shown_for(slider("count", "Colours", 2.0, 32.0, 1.0, 8.0, ""), "palette", &[0]),
    slider("dither", "Dithering", 0.0, 100.0, 1.0, 0.0, "%"),
];

pub(super) fn rgb_to_hsl(c: [f32; 3]) -> (f32, f32, f32) {
    let (r, g, b) = (c[0], c[1], c[2]);
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    let l = (mx + mn) / 2.0;
    let d = mx - mn;
    if d <= 1e-6 {
        return (0.0, 0.0, l);
    }
    let s = (d / (1.0 - (2.0 * l - 1.0).abs()).max(1e-6)).min(1.0);
    let h = if mx == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if mx == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h * 60.0, s, l)
}

pub(super) fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let hp = h.rem_euclid(360.0) / 60.0;
    let x = c * (1.0 - (hp % 2.0 - 1.0).abs());
    let (r, g, b) = match hp as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    let m = l - c / 2.0;
    [r + m, g + m, b + m]
}

pub fn run_huesat(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let hue = p.num("hue") as f32;
    let sat = (p.num("saturation") / 100.0) as f32;
    let light = (p.num("lightness") / 100.0) as f32;
    each_pixel(px, w, |v| {
        let (c, a) = to_f(v);
        if a == 0.0 {
            return v;
        }
        let (h0, s0, l0) = rgb_to_hsl(c);
        let s1 = (s0 * (1.0 + sat)).clamp(0.0, 1.0);
        let l1 = if light >= 0.0 { l0 + (1.0 - l0) * light } else { l0 * (1.0 + light) };
        from_f(hsl_to_rgb(h0 + hue, s1, l1), a)
    })
}

pub fn run_bright(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let b = (p.num("brightness") / 100.0) as f32;
    let c = ((p.num("contrast") / 100.0) as f32).clamp(-0.99, 0.99);
    let inv_gamma = 1.0 / (p.num("gamma") as f32).max(0.05);
    let factor = ((c + 1.0) * std::f32::consts::FRAC_PI_4).tan();
    let mut lut = [0f32; 256];
    for (i, v) in lut.iter_mut().enumerate() {
        let x = (i as f32 / 255.0).powf(inv_gamma);
        *v = ((x - 0.5) * factor + 0.5 + b).clamp(0.0, 1.0);
    }
    each_pixel(px, w, |v| {
        let s = straight(v);
        if s[3] == 0 {
            return v;
        }
        premultiply([(lut[s[0] as usize] * 255.0).round() as u8, (lut[s[1] as usize] * 255.0).round() as u8, (lut[s[2] as usize] * 255.0).round() as u8], s[3])
    })
}

pub fn run_invert(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let amount = (p.num("amount") / 100.0) as f32;
    let on = [p.flag("red"), p.flag("green"), p.flag("blue")];
    // Straight "255 - c" is `alpha - c` on premultiplied bytes: exact, and its own inverse, so
    // inverting twice at 100% restores the picture bit for bit. (GPU twin: `gpu_fx` mode 1.)
    each_pixel(px, w, |v| {
        let mut bytes = v.to_ne_bytes();
        let a = bytes[3] as f32;
        for i in 0..3 {
            if on[i] {
                let c = bytes[i] as f32;
                bytes[i] = (c + (a - 2.0 * c) * amount).round().clamp(0.0, a) as u8;
            }
        }
        u32::from_ne_bytes(bytes)
    })
}

pub fn run_threshold(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let level = (p.num("level") / 100.0) as f32;
    let soft = (p.num("softness") / 100.0) as f32 * 0.5;
    let (dark, light) = (rgb_f(p.colour("dark")), rgb_f(p.colour("light")));
    each_pixel(px, w, |v| {
        let (c, a) = to_f(v);
        let l = luma_f(c);
        let t = if soft <= 0.0 { if l >= level { 1.0 } else { 0.0 } } else { smoothstep(level - soft, level + soft, l) };
        from_f(mix3(dark, light, t), a)
    })
}

/// The alpha byte an alpha threshold compares against, and whether pixels above it go (`true`)
/// rather than those below. A pixel exactly at the level stays.
pub(crate) fn alpha_threshold(p: &Params) -> (u8, bool) {
    ((p.num("level") * 2.55).round().clamp(0.0, 255.0) as u8, p.index("remove") == 1)
}

/// Clears every pixel whose alpha is below (or above) the level; with `solid` the pixels kept
/// become fully opaque in their own colour.
pub fn run_alpha_threshold(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let (level, above) = alpha_threshold(p);
    let solid = p.flag("solid");
    each_pixel(px, w, |v| {
        let a = (v >> 24) as u8;
        let gone = if above { a > level } else { a < level };
        if gone {
            0
        } else if solid && a != 0 {
            let s = straight(v);
            u32::from_ne_bytes([s[0], s[1], s[2], 255])
        } else {
            v
        }
    })
}

pub fn run_poster(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let n = (p.num("levels").round() as f32).max(2.0) - 1.0;
    each_pixel(px, w, |v| {
        let (c, a) = to_f(v);
        from_f([(c[0] * n).round() / n, (c[1] * n).round() / n, (c[2] * n).round() / n], a)
    })
}

pub fn run_gradient(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let (sh, mid, hi) = (rgb_f(p.colour("shadows")), rgb_f(p.colour("mids")), rgb_f(p.colour("lights")));
    let amount = (p.num("amount") / 100.0) as f32;
    each_pixel(px, w, |v| {
        let (c, a) = to_f(v);
        let l = luma_f(c);
        let g = if l < 0.5 { mix3(sh, mid, l * 2.0) } else { mix3(mid, hi, (l - 0.5) * 2.0) };
        from_f(mix3(c, g, amount), a)
    })
}

pub(super) const EGA: &[[u8; 3]] = &[
    [0, 0, 0], [0, 0, 170], [0, 170, 0], [0, 170, 170], [170, 0, 0], [170, 0, 170], [170, 85, 0], [170, 170, 170],
    [85, 85, 85], [85, 85, 255], [85, 255, 85], [85, 255, 255], [255, 85, 85], [255, 85, 255], [255, 255, 85], [255, 255, 255],
];

pub(super) const C64: &[[u8; 3]] = &[
    [0, 0, 0], [255, 255, 255], [104, 55, 43], [112, 164, 178], [111, 61, 134], [88, 141, 67], [53, 40, 121], [184, 199, 111],
    [111, 79, 37], [67, 57, 0], [154, 103, 89], [68, 68, 68], [108, 108, 108], [154, 210, 132], [108, 94, 181], [149, 149, 149],
];

pub(super) const SWEETIE: &[[u8; 3]] = &[
    [26, 28, 44], [93, 39, 93], [177, 62, 83], [239, 125, 87], [255, 205, 117], [167, 240, 112], [56, 183, 100], [37, 113, 121],
    [41, 54, 111], [59, 93, 201], [65, 166, 246], [115, 239, 247], [244, 244, 244], [148, 176, 194], [86, 108, 134], [51, 60, 87],
];

pub(super) const BLACK_WHITE: &[[u8; 3]] = &[[0, 0, 0], [255, 255, 255]];

/// `k` colours that stand for the image: k-means over a sample of its colours, starting from
/// colours spread evenly by brightness.
pub(super) fn adaptive_palette(px: &[u32], k: usize) -> Vec<[f32; 3]> {
    let stride = (px.len() / 16_384).max(1);
    let mut samples: Vec<[f32; 3]> = Vec::new();
    for &p in px.iter().step_by(stride) {
        let s = straight(p);
        if s[3] > 0 {
            samples.push([s[0] as f32, s[1] as f32, s[2] as f32]);
        }
    }
    if samples.is_empty() {
        return vec![[0.0; 3]; k.max(1)];
    }
    samples.sort_by(|a, b| (0.3 * a[0] + 0.59 * a[1] + 0.11 * a[2]).total_cmp(&(0.3 * b[0] + 0.59 * b[1] + 0.11 * b[2])));
    let k = k.min(samples.len()).max(1);
    let mut centres: Vec<[f32; 3]> = (0..k).map(|i| samples[(i * 2 + 1) * samples.len() / (2 * k)]).collect();
    for _ in 0..8 {
        let mut sums = vec![[0f32; 4]; k];
        for s in &samples {
            let c = nearest(&centres, *s);
            for i in 0..3 {
                sums[c][i] += s[i];
            }
            sums[c][3] += 1.0;
        }
        for (c, sum) in centres.iter_mut().zip(sums.iter()) {
            if sum[3] > 0.0 {
                *c = [sum[0] / sum[3], sum[1] / sum[3], sum[2] / sum[3]];
            }
        }
    }
    centres
}

/// The palette colour nearest to `c` (weighted, as the eye sees differences).
pub(super) fn nearest(palette: &[[f32; 3]], c: [f32; 3]) -> usize {
    let mut best = (0usize, f32::MAX);
    for (i, q) in palette.iter().enumerate() {
        let d = 2.0 * (q[0] - c[0]).powi(2) + 4.0 * (q[1] - c[1]).powi(2) + 3.0 * (q[2] - c[2]).powi(2);
        if d < best.1 {
            best = (i, d);
        }
    }
    best.0
}

/// The colours the Palette effect maps to (0..255 each): a fixed palette, or `count` colours
/// picked from the image. (Shared with the GPU path, which only does the per-pixel part.)
pub(crate) fn palette_colours(p: &Params, px: &[u32]) -> Vec<[f32; 3]> {
    let fixed = |list: &[[u8; 3]]| -> Vec<[f32; 3]> { list.iter().map(|c| [c[0] as f32, c[1] as f32, c[2] as f32]).collect() };
    match p.index("palette") {
        1 => fixed(GAME_BOY),
        2 => fixed(CGA),
        3 => fixed(PICO8),
        4 => fixed(EGA),
        5 => fixed(C64),
        6 => fixed(SWEETIE),
        7 => fixed(BLACK_WHITE),
        _ => adaptive_palette(px, p.num("count").round().max(2.0) as usize),
    }
}

pub fn run_palette(p: &Params, w: usize, _h: usize, px: Vec<u32>) -> Vec<u32> {
    let palette = palette_colours(p, &px);
    let spread = (p.num("dither") / 100.0) as f32 * 64.0;
    let bayer = bayer_matrix(4);
    let mut out = px.clone();
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let s = straight(px[y * w + x]);
            if s[3] == 0 {
                continue;
            }
            let bias = (bayer[(y % 4) * 4 + x % 4] - 0.5) * spread;
            let c = [s[0] as f32 + bias, s[1] as f32 + bias, s[2] as f32 + bias];
            let q = palette[nearest(&palette, c)];
            *o = premultiply([q[0].round() as u8, q[1].round() as u8, q[2].round() as u8], s[3]);
        }
    });
    out
}
