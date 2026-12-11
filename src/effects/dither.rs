//! Dithering: quantising to levels or a palette, error diffusion (Floyd-Steinberg and
//! friends) and ordered patterns (Bayer, noise), at any pixel scale.

use super::*;

pub(super) const DITHER: &[ParamDef] = &[
    ParamDef {
        key: "method",
        label: "Dithering",
        kind: Kind::Choice {
            options: &[
                "Floyd–Steinberg",
                "Atkinson",
                "Jarvis–Judice–Ninke",
                "Stucki",
                "Burkes",
                "Sierra",
                "Sierra two-row",
                "Sierra Lite",
                "Bayer (ordered)",
                "Halftone dots",
                "White noise",
                "Gradient noise",
            ],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "serpentine",
        label: "Serpentine scan",
        kind: Kind::Toggle { default: true },
        when: only("method", &[0, 1, 2, 3, 4, 5, 6, 7]),
    },
    ParamDef {
        key: "diffusion",
        label: "Error diffusion",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: only("method", &[0, 1, 2, 3, 4, 5, 6, 7]),
    },
    ParamDef {
        key: "bayer",
        label: "Matrix size",
        kind: Kind::Choice { options: &["2 × 2", "4 × 4", "8 × 8", "16 × 16"], default: 2 },
        when: only("method", &[8]),
    },
    ParamDef {
        key: "cell",
        label: "Dot size",
        kind: Kind::Slider { min: 2.0, max: 64.0, step: 1.0, default: 8.0, unit: " px", canvas_max: None },
        when: only("method", &[9]),
    },
    ParamDef {
        key: "angle",
        label: "Dot angle",
        kind: Kind::Angle { default: 45.0 },
        when: only("method", &[9]),
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: only("method", &[10]),
    },
    ParamDef {
        key: "strength",
        label: "Pattern strength",
        kind: Kind::Slider { min: 0.0, max: 200.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: only("method", &[8, 9, 10, 11]),
    },
    ParamDef {
        key: "pixel",
        label: "Pixel size",
        kind: Kind::Slider { min: 1.0, max: 32.0, step: 1.0, default: 1.0, unit: " px", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "palette",
        label: "Colours",
        kind: Kind::Choice {
            options: &["Greyscale / duotone", "Colour levels (RGB)", "Game Boy", "CGA", "PICO-8"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "tones",
        label: "Tones",
        kind: Kind::Slider { min: 2.0, max: 16.0, step: 1.0, default: 2.0, unit: "", canvas_max: None },
        when: only("palette", &[0]),
    },
    ParamDef {
        key: "dark",
        label: "Darkest colour",
        kind: Kind::Colour { default: [0, 0, 0] },
        when: only("palette", &[0]),
    },
    ParamDef {
        key: "light",
        label: "Lightest colour",
        kind: Kind::Colour { default: [255, 255, 255] },
        when: only("palette", &[0]),
    },
    ParamDef {
        key: "levels",
        label: "Levels per channel",
        kind: Kind::Slider { min: 2.0, max: 16.0, step: 1.0, default: 2.0, unit: "", canvas_max: None },
        when: only("palette", &[1]),
    },
    ParamDef {
        key: "brightness",
        label: "Brightness",
        kind: Kind::Slider { min: -100.0, max: 100.0, step: 1.0, default: 0.0, unit: "", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "contrast",
        label: "Contrast",
        kind: Kind::Slider { min: -100.0, max: 100.0, step: 1.0, default: 0.0, unit: "", canvas_max: None },
        when: None,
    },
    ParamDef { key: "gamma", label: "Linear light", kind: Kind::Toggle { default: false }, when: None },
    ParamDef {
        key: "dither_alpha",
        label: "Dither alpha",
        kind: Kind::Toggle { default: false },
        when: None,
    },
];

/// sRGB (0..255) to linear light (0..255).
pub(super) fn srgb_to_linear(v: f32) -> f32 {
    let c = v / 255.0;
    let l = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    l * 255.0
}

/// What a pixel's channel is worth while dithering, per input byte: brightness and contrast
/// applied, then (optionally) converted to linear light.
pub(super) fn build_lut(gamma: bool, brightness: f32, contrast: f32) -> [f32; 256] {
    let k = (1.0 + contrast / 100.0).max(0.0);
    let mut lut = [0f32; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        let a = ((v as f32 - 127.5) * k + 127.5 + brightness * 2.55).clamp(0.0, 255.0);
        *slot = if gamma { srgb_to_linear(a) } else { a };
    }
    lut
}

/// The pixel's colour in dithering space, or None for a fully transparent pixel (left alone).
pub(super) fn prep(p: u32, lut: &[f32; 256], grey: bool) -> Option<[f32; 3]> {
    let s = straight(p);
    if s[3] == 0 {
        return None;
    }
    let (r, g, b) = (lut[s[0] as usize], lut[s[1] as usize], lut[s[2] as usize]);
    Some(if grey {
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        [y, y, y]
    } else {
        [r, g, b]
    })
}

pub(super) enum QKind {
    /// A run of tones from one colour to another, picked by the pixel's brightness.
    Tone { work: Vec<f32>, out: Vec<[u8; 3]> },
    /// The same evenly spaced levels in each of red, green and blue.
    Channels { work: Vec<f32>, out: Vec<u8> },
    /// A fixed list of colours; `spread` is how far an ordered pattern may push a pixel.
    Palette { work: Vec<[f32; 3]>, out: Vec<[u8; 3]>, spread: f32 },
}

/// Turns a colour in dithering space into one of the colours the result may use.
pub(super) struct Quantiser {
    pub(super) kind: QKind,
}

/// The index of the level closest to `v` (`levels` ascending).
pub(super) fn nearest_level(levels: &[f32], v: f32) -> usize {
    let mut best = 0;
    let mut dist = f32::MAX;
    for (i, &l) in levels.iter().enumerate() {
        let d = (l - v).abs();
        if d < dist {
            dist = d;
            best = i;
        }
    }
    best
}

/// Ordered dithering between the two levels around `v`: the upper one when `v` is further up
/// between them than the threshold `t` (0..1).
pub(super) fn bracket_level(levels: &[f32], v: f32, t: f32) -> usize {
    let n = levels.len();
    if v <= levels[0] {
        return 0;
    }
    if v >= levels[n - 1] {
        return n - 1;
    }
    let mut hi = 1;
    while levels[hi] < v {
        hi += 1;
    }
    let lo = hi - 1;
    let frac = (v - levels[lo]) / (levels[hi] - levels[lo]);
    if frac > t { hi } else { lo }
}

impl Quantiser {
    /// Black to white (or any two colours) in `n` even steps.
    pub(super) fn tones(n: usize, dark: [u8; 3], light: [u8; 3], gamma: bool) -> Quantiser {
        let n = n.max(2);
        let lin = |v: f32| if gamma { srgb_to_linear(v) } else { v };
        let t = |k: usize| k as f32 / (n - 1) as f32;
        let work = (0..n).map(|k| lin(255.0 * t(k))).collect();
        let mix = |a: u8, b: u8, k: usize| (a as f32 + (b as f32 - a as f32) * t(k)).round().clamp(0.0, 255.0) as u8;
        let out = (0..n).map(|k| [mix(dark[0], light[0], k), mix(dark[1], light[1], k), mix(dark[2], light[2], k)]).collect();
        Quantiser { kind: QKind::Tone { work, out } }
    }

    pub(super) fn channels(n: usize, gamma: bool) -> Quantiser {
        let n = n.max(2);
        let lin = |v: f32| if gamma { srgb_to_linear(v) } else { v };
        let out: Vec<u8> = (0..n).map(|k| (255.0 * k as f32 / (n - 1) as f32).round() as u8).collect();
        let work = out.iter().map(|&v| lin(v as f32)).collect();
        Quantiser { kind: QKind::Channels { work, out } }
    }

    pub(super) fn palette(colours: &[[u8; 3]], gamma: bool) -> Quantiser {
        let lin = |v: u8| if gamma { srgb_to_linear(v as f32) } else { v as f32 };
        let work: Vec<[f32; 3]> = colours.iter().map(|c| [lin(c[0]), lin(c[1]), lin(c[2])]).collect();
        // How far apart neighbouring colours are, on average: the push an ordered pattern needs.
        let mut total = 0.0f32;
        for (i, a) in work.iter().enumerate() {
            let mut nearest = f32::MAX;
            for (j, b) in work.iter().enumerate() {
                if i != j {
                    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                    nearest = nearest.min(d);
                }
            }
            if nearest.is_finite() && nearest < f32::MAX {
                total += nearest;
            }
        }
        let spread = total / work.len().max(1) as f32 / 3f32.sqrt();
        Quantiser { kind: QKind::Palette { work, out: colours.to_vec(), spread } }
    }

    /// Dither on brightness only (the pixels become grey before they are dithered).
    pub(super) fn grey(&self) -> bool {
        matches!(self.kind, QKind::Tone { .. })
    }

    /// The closest allowed colour: in dithering space (to measure the error) and as bytes.
    pub(super) fn nearest(&self, c: [f32; 3]) -> ([f32; 3], [u8; 3]) {
        match &self.kind {
            QKind::Tone { work, out } => {
                let k = nearest_level(work, c[0]);
                ([work[k]; 3], out[k])
            }
            QKind::Channels { work, out } => {
                let (a, b, d) = (nearest_level(work, c[0]), nearest_level(work, c[1]), nearest_level(work, c[2]));
                ([work[a], work[b], work[d]], [out[a], out[b], out[d]])
            }
            QKind::Palette { work, out, .. } => {
                let mut best = 0;
                let mut dist = f32::MAX;
                for (i, p) in work.iter().enumerate() {
                    let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                    if d < dist {
                        dist = d;
                        best = i;
                    }
                }
                (work[best], out[best])
            }
        }
    }

    /// Ordered dithering: `t` (0..1) is the pattern's threshold at this pixel.
    pub(super) fn ordered(&self, c: [f32; 3], t: f32, strength: f32) -> [u8; 3] {
        let t = 0.5 + (t - 0.5) * strength;
        match &self.kind {
            QKind::Tone { work, out } => out[bracket_level(work, c[0], t)],
            QKind::Channels { work, out } => {
                [out[bracket_level(work, c[0], t)], out[bracket_level(work, c[1], t)], out[bracket_level(work, c[2], t)]]
            }
            QKind::Palette { spread, .. } => {
                let push = (t - 0.5) * spread;
                self.nearest([c[0] + push, c[1] + push, c[2] + push]).1
            }
        }
    }
}

pub(super) const GAME_BOY: &[[u8; 3]] = &[[15, 56, 15], [48, 98, 48], [139, 172, 15], [155, 188, 15]];

pub(super) const CGA: &[[u8; 3]] = &[[0, 0, 0], [85, 255, 255], [255, 85, 255], [255, 255, 255]];

pub(super) const PICO8: &[[u8; 3]] = &[
    [0, 0, 0],
    [29, 43, 83],
    [126, 37, 83],
    [0, 135, 81],
    [171, 82, 54],
    [95, 87, 79],
    [194, 195, 199],
    [255, 241, 232],
    [255, 0, 77],
    [255, 163, 0],
    [255, 236, 39],
    [0, 228, 54],
    [41, 173, 255],
    [131, 118, 156],
    [255, 119, 168],
    [255, 204, 170],
];

pub(super) fn build_quantiser(p: &Params, gamma: bool) -> Quantiser {
    match p.index("palette") {
        0 => Quantiser::tones(p.num("tones").round() as usize, p.colour("dark"), p.colour("light"), gamma),
        1 => Quantiser::channels(p.num("levels").round() as usize, gamma),
        2 => Quantiser::palette(GAME_BOY, gamma),
        3 => Quantiser::palette(CGA, gamma),
        _ => Quantiser::palette(PICO8, gamma),
    }
}

/// Where an error goes: `(dx, dy, weight)`, each weight over `div`.
pub(super) struct Kernel {
    pub(super) div: f32,
    pub(super) taps: &'static [(i32, i32, f32)],
}

pub(super) const KERNELS: [Kernel; 8] = [
    // Floyd–Steinberg
    Kernel { div: 16.0, taps: &[(1, 0, 7.0), (-1, 1, 3.0), (0, 1, 5.0), (1, 1, 1.0)] },
    // Atkinson (only three quarters of the error is passed on, so flat areas stay crisp)
    Kernel { div: 8.0, taps: &[(1, 0, 1.0), (2, 0, 1.0), (-1, 1, 1.0), (0, 1, 1.0), (1, 1, 1.0), (0, 2, 1.0)] },
    // Jarvis–Judice–Ninke
    Kernel {
        div: 48.0,
        taps: &[
            (1, 0, 7.0), (2, 0, 5.0),
            (-2, 1, 3.0), (-1, 1, 5.0), (0, 1, 7.0), (1, 1, 5.0), (2, 1, 3.0),
            (-2, 2, 1.0), (-1, 2, 3.0), (0, 2, 5.0), (1, 2, 3.0), (2, 2, 1.0),
        ],
    },
    // Stucki
    Kernel {
        div: 42.0,
        taps: &[
            (1, 0, 8.0), (2, 0, 4.0),
            (-2, 1, 2.0), (-1, 1, 4.0), (0, 1, 8.0), (1, 1, 4.0), (2, 1, 2.0),
            (-2, 2, 1.0), (-1, 2, 2.0), (0, 2, 4.0), (1, 2, 2.0), (2, 2, 1.0),
        ],
    },
    // Burkes
    Kernel {
        div: 32.0,
        taps: &[(1, 0, 8.0), (2, 0, 4.0), (-2, 1, 2.0), (-1, 1, 4.0), (0, 1, 8.0), (1, 1, 4.0), (2, 1, 2.0)],
    },
    // Sierra
    Kernel {
        div: 32.0,
        taps: &[
            (1, 0, 5.0), (2, 0, 3.0),
            (-2, 1, 2.0), (-1, 1, 4.0), (0, 1, 5.0), (1, 1, 4.0), (2, 1, 2.0),
            (-1, 2, 2.0), (0, 2, 3.0), (1, 2, 2.0),
        ],
    },
    // Sierra two-row
    Kernel {
        div: 16.0,
        taps: &[(1, 0, 4.0), (2, 0, 3.0), (-2, 1, 1.0), (-1, 1, 2.0), (0, 1, 3.0), (1, 1, 2.0), (2, 1, 1.0)],
    },
    // Sierra Lite
    Kernel { div: 4.0, taps: &[(1, 0, 2.0), (-1, 1, 1.0), (0, 1, 1.0)] },
];

/// Error-diffusion dithering. Sequential (each pixel needs the error of the ones before it),
/// but it only keeps a few rows of error around, never a copy of the image.
pub(super) fn diffuse(
    src: &[u32],
    w: usize,
    h: usize,
    kernel: &Kernel,
    serpentine: bool,
    amount: f32,
    lut: &[f32; 256],
    q: &Quantiser,
) -> Vec<u32> {
    let reach = kernel.taps.iter().map(|t| t.1).max().unwrap_or(0) as usize;
    let pad = 2usize;
    let rows = reach + 1;
    let stride = w + 2 * pad;
    let mut errs: Vec<Vec<[f32; 3]>> = (0..rows).map(|_| vec![[0.0; 3]; stride]).collect();
    let mut out = vec![0u32; w * h];
    let grey = q.grey();
    for y in 0..h {
        let rtl = serpentine && y % 2 == 1;
        let cur = y % rows;
        for i in 0..w {
            let x = if rtl { w - 1 - i } else { i };
            let Some(c0) = prep(src[y * w + x], lut, grey) else { continue };
            let e = errs[cur][x + pad];
            let c = [
                (c0[0] + e[0]).clamp(0.0, 255.0),
                (c0[1] + e[1]).clamp(0.0, 255.0),
                (c0[2] + e[2]).clamp(0.0, 255.0),
            ];
            let (work, bytes) = q.nearest(c);
            out[y * w + x] = pack_rgb(bytes);
            let err = [(c[0] - work[0]) * amount, (c[1] - work[1]) * amount, (c[2] - work[2]) * amount];
            for &(dx, dy, weight) in kernel.taps {
                let dx = if rtl { -dx } else { dx };
                let xx = (x as i32 + dx + pad as i32) as usize;
                let row = (y + dy as usize) % rows;
                let f = weight / kernel.div;
                let t = &mut errs[row][xx];
                t[0] += err[0] * f;
                t[1] += err[1] * f;
                t[2] += err[2] * f;
            }
        }
        // This row's error is spent: clear it, so row y + rows can use the slot.
        for e in errs[cur].iter_mut() {
            *e = [0.0; 3];
        }
    }
    out
}

/// A threshold pattern for ordered dithering: a number in 0..1 for every pixel.
pub(super) enum Pattern {
    Bayer { n: usize, mat: Vec<f32> },
    Halftone { cell: f32, cos: f32, sin: f32 },
    White { seed: u32 },
    Gradient,
}

/// Bayer's matrix of size `n` (a power of two), as thresholds strictly between 0 and 1.
pub(crate) fn bayer_matrix(n: usize) -> Vec<f32> {
    let mut m = vec![0u32; 1];
    let mut size = 1;
    while size < n {
        let ns = size * 2;
        let mut nm = vec![0u32; ns * ns];
        for y in 0..size {
            for x in 0..size {
                let v = m[y * size + x] * 4;
                nm[y * ns + x] = v;
                nm[y * ns + x + size] = v + 2;
                nm[(y + size) * ns + x] = v + 3;
                nm[(y + size) * ns + x + size] = v + 1;
            }
        }
        m = nm;
        size = ns;
    }
    m.iter().map(|&v| (v as f32 + 0.5) / (n * n) as f32).collect()
}

impl Pattern {
    pub(super) fn at(&self, x: usize, y: usize) -> f32 {
        match self {
            Pattern::Bayer { n, mat } => mat[(y % n) * n + x % n],
            Pattern::Halftone { cell, cos, sin } => {
                let (xf, yf) = (x as f32 + 0.5, y as f32 + 0.5);
                let u = (xf * cos + yf * sin) / cell;
                let v = (-xf * sin + yf * cos) / cell;
                let (fu, fv) = (u - u.round(), v - v.round());
                let tau = std::f32::consts::TAU;
                0.5 + 0.25 * ((tau * fu).cos() + (tau * fv).cos())
            }
            Pattern::White { seed } => unit(hash3(x as u32, y as u32, *seed)),
            Pattern::Gradient => {
                // Interleaved gradient noise.
                let v = 0.067_110_56 * x as f32 + 0.005_837_15 * y as f32;
                let f = (52.982_918 * (v - v.floor())).fract();
                f.abs()
            }
        }
    }
}

/// Dithers `src` (whatever the pixel size) and returns opaque colours; pixels that were fully
/// transparent stay 0.
pub(super) fn dither_core(src: &[u32], w: usize, h: usize, p: &Params, q: &Quantiser, lut: &[f32; 256]) -> Vec<u32> {
    let method = p.index("method");
    if method < KERNELS.len() {
        return diffuse(src, w, h, &KERNELS[method], p.flag("serpentine"), (p.num("diffusion") / 100.0) as f32, lut, q);
    }
    let pattern = match method {
        8 => {
            let n = 2usize << p.index("bayer").min(3);
            Pattern::Bayer { n, mat: bayer_matrix(n) }
        }
        9 => {
            let a = (p.num("angle") as f32).to_radians();
            Pattern::Halftone { cell: p.num("cell").max(2.0) as f32, cos: a.cos(), sin: a.sin() }
        }
        10 => Pattern::White { seed: p.num("seed") as u32 },
        _ => Pattern::Gradient,
    };
    let strength = (p.num("strength") / 100.0) as f32;
    let grey = q.grey();
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            if let Some(c) = prep(src[y * w + x], lut, grey) {
                *o = pack_rgb(q.ordered(c, pattern.at(x, y), strength));
            }
        }
    });
    out
}

/// Each `b` x `b` block of pixels averaged into one (premultiplied, so edges stay right).
pub(super) fn downscale(src: &[u32], w: usize, h: usize, b: usize) -> (Vec<u32>, usize, usize) {
    let (sw, sh) = (w.div_ceil(b), h.div_ceil(b));
    let mut out = vec![0u32; sw * sh];
    par_chunks(&mut out, sw, |sy, row| {
        let (y0, y1) = (sy * b, (sy * b + b).min(h));
        for (sx, o) in row.iter_mut().enumerate() {
            let (x0, x1) = (sx * b, (sx * b + b).min(w));
            let mut s = [0u32; 4];
            for y in y0..y1 {
                for &p in &src[y * w + x0..y * w + x1] {
                    let v = p.to_ne_bytes();
                    for c in 0..4 {
                        s[c] += v[c] as u32;
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            let m = |c: u32| ((c + n / 2) / n) as u8;
            *o = u32::from_ne_bytes([m(s[0]), m(s[1]), m(s[2]), m(s[3])]);
        }
    });
    (out, sw, sh)
}

/// The reverse of `downscale`: every pixel becomes a `b` x `b` block.
pub(super) fn upscale(small: &[u32], sw: usize, w: usize, h: usize, b: usize) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        let srow = &small[(y / b) * sw..(y / b + 1) * sw];
        for (x, o) in row.iter_mut().enumerate() {
            *o = srow[x / b];
        }
    });
    out
}

/// Ordered dithering for the GPU (`gpu_fx`), from the same tables the CPU uses. Only the
/// patterns whose thresholds the GPU can reproduce exactly (Bayer, white noise, gradient noise),
/// one pixel per pixel and no dithered transparency; otherwise `None` (the CPU does it).
pub(crate) struct OrderedPlan {
    /// 0 = Bayer, 1 = white noise, 2 = gradient noise.
    pub pattern: u32,
    /// Bayer: the matrix side, and its thresholds; white noise: the seed.
    pub bayer: (u32, Vec<f32>),
    pub seed: u32,
    pub strength: f32,
    pub lut: [f32; 256],
    /// 0 = tones (grey), 1 = channels, 2 = palette.
    pub quantiser: u32,
    /// Tones / channels: one value per level; palette: three per colour.
    pub work: Vec<f32>,
    /// Per level or colour: its bytes (r, g, b).
    pub out: Vec<[u8; 3]>,
    pub spread: f32,
}

pub(crate) fn ordered_plan(p: &Params) -> Option<OrderedPlan> {
    let method = p.index("method");
    let pattern = match method {
        8 => 0,
        10 => 1,
        11 => 2,
        _ => return None,
    };
    if (p.num("pixel").round() as usize).max(1) > 1 || p.flag("dither_alpha") {
        return None;
    }
    let gamma = p.flag("gamma");
    let q = build_quantiser(p, gamma);
    let n = 2usize << p.index("bayer").min(3);
    let (quantiser, work, out, spread) = match q.kind {
        QKind::Tone { work, out } => (0, work, out, 0.0),
        QKind::Channels { work, out } => (1, work, out.iter().map(|&v| [v, v, v]).collect(), 0.0),
        QKind::Palette { work, out, spread } => (2, work.iter().flatten().copied().collect(), out, spread),
    };
    Some(OrderedPlan {
        pattern,
        bayer: (n as u32, bayer_matrix(n)),
        seed: p.num("seed") as u32,
        strength: (p.num("strength") / 100.0) as f32,
        lut: build_lut(gamma, p.num("brightness") as f32, p.num("contrast") as f32),
        quantiser,
        work,
        out,
        spread,
    })
}

pub(super) fn run_dither(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let gamma = p.flag("gamma");
    let q = build_quantiser(p, gamma);
    let lut = build_lut(gamma, p.num("brightness") as f32, p.num("contrast") as f32);
    let b = (p.num("pixel").round() as usize).max(1);
    let small: (Vec<u32>, usize, usize);
    let (src, sw, sh): (&[u32], usize, usize) = if b > 1 {
        small = downscale(&px, w, h, b);
        (small.0.as_slice(), small.1, small.2)
    } else {
        (px.as_slice(), w, h)
    };

    let mut colour = dither_core(src, sw, sh, p, &q, &lut);
    // Transparency can be dithered too: every pixel becomes fully there or fully gone.
    let mut plane = if p.flag("dither_alpha") {
        let grey: Vec<u32> = src
            .iter()
            .map(|&v| {
                let a = v.to_ne_bytes()[3];
                u32::from_ne_bytes([a, a, a, 255])
            })
            .collect();
        let q2 = Quantiser::tones(2, [0, 0, 0], [255, 255, 255], false);
        Some(dither_core(&grey, sw, sh, p, &q2, &build_lut(false, 0.0, 0.0)))
    } else {
        None
    };
    if b > 1 {
        colour = upscale(&colour, sw, w, h, b);
        plane = plane.map(|pl| upscale(&pl, sw, w, h, b));
    }

    // The colours are straight and opaque so far: give them back their alpha.
    let (px_ref, plane_ref) = (&px, &plane);
    par_chunks(&mut colour, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let a = match plane_ref {
                Some(pl) => {
                    if pl[i].to_ne_bytes()[0] > 127 { 255 } else { 0 }
                }
                None => px_ref[i].to_ne_bytes()[3],
            };
            *o = if a == 0 || *o == 0 {
                0
            } else {
                let c = o.to_ne_bytes();
                premultiply([c[0], c[1], c[2]], a)
            };
        }
    });
    colour
}
