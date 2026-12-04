//! The rest of the effects: colour adjustments, a palette, RGB shift, glitch, normal maps, line
//! art, sharpen, pixelate, noise, vignette, emboss, glow and distortions, plus bokeh / zoom / spin
//! blurs and the walker that runs a line-by-line effect at any angle.
//!
//! Same rules as `effects`: pure functions of premultiplied RGBA `u32` pixels, `w * h` of them.

use super::*;
use std::f32::consts::{PI, TAU};

// ---- short ways to write a setting ---------------------------------------------------------------

pub const fn slider(
    key: &'static str,
    label: &'static str,
    min: f64,
    max: f64,
    step: f64,
    default: f64,
    unit: &'static str,
) -> ParamDef {
    ParamDef { key, label, kind: Kind::Slider { min, max, step, default, unit, canvas_max: None }, when: None }
}

/// A slider whose top is a share of the canvas's shorter side.
pub const fn slider_c(
    key: &'static str,
    label: &'static str,
    min: f64,
    max: f64,
    step: f64,
    default: f64,
    unit: &'static str,
    share: f64,
) -> ParamDef {
    ParamDef { key, label, kind: Kind::Slider { min, max, step, default, unit, canvas_max: Some(share) }, when: None }
}

pub const fn choice(
    key: &'static str,
    label: &'static str,
    options: &'static [&'static str],
    default: usize,
) -> ParamDef {
    ParamDef { key, label, kind: Kind::Choice { options, default }, when: None }
}

pub const fn toggle(key: &'static str, label: &'static str, default: bool) -> ParamDef {
    ParamDef { key, label, kind: Kind::Toggle { default }, when: None }
}

pub const fn colour(key: &'static str, label: &'static str, default: [u8; 3]) -> ParamDef {
    ParamDef { key, label, kind: Kind::Colour { default }, when: None }
}

pub const fn angle(key: &'static str, label: &'static str, default: f64) -> ParamDef {
    ParamDef { key, label, kind: Kind::Angle { default }, when: None }
}

/// The same setting, shown only while the choice `key` is one of `entries`.
pub const fn shown_for(def: ParamDef, key: &'static str, entries: &'static [usize]) -> ParamDef {
    ParamDef { key: def.key, label: def.label, kind: def.kind, when: Some((key, entries)) }
}

// ---- the settings of each effect -------------------------------------------------------------------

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

pub const POSTER: &[ParamDef] = &[slider("levels", "Levels", 2.0, 32.0, 1.0, 4.0, "")];

pub const GRADIENT: &[ParamDef] = &[
    colour("shadows", "Shadows", [26, 16, 51]),
    colour("mids", "Midtones", [214, 69, 107]),
    colour("lights", "Highlights", [255, 230, 168]),
    slider("amount", "Amount", 0.0, 100.0, 1.0, 100.0, "%"),
];

const PALETTES: &[&str] =
    &["Adaptive", "Game Boy", "CGA", "PICO-8", "EGA", "Commodore 64", "Sweetie 16", "Black & white"];

pub const PALETTE: &[ParamDef] = &[
    choice("palette", "Palette", PALETTES, 0),
    shown_for(slider("count", "Colours", 2.0, 32.0, 1.0, 8.0, ""), "palette", &[0]),
    slider("dither", "Dithering", 0.0, 100.0, 1.0, 0.0, "%"),
];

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

// ---- small helpers -----------------------------------------------------------------------------------

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Straight colour (0..1 each) and opacity (0..1) of a premultiplied pixel.
fn to_f(p: u32) -> ([f32; 3], f32) {
    let s = straight(p);
    ([s[0] as f32 / 255.0, s[1] as f32 / 255.0, s[2] as f32 / 255.0], s[3] as f32 / 255.0)
}

fn from_f(c: [f32; 3], a: f32) -> u32 {
    let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    premultiply([b(c[0]), b(c[1]), b(c[2])], b(a))
}

fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

fn rgb_f(c: [u8; 3]) -> [f32; 3] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0]
}

fn luma_f(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Every pixel on its own, on all cores.
fn each_pixel(mut px: Vec<u32>, w: usize, f: impl Fn(u32) -> u32 + Sync) -> Vec<u32> {
    par_chunks(&mut px, w.max(1), |_, row| {
        for v in row.iter_mut() {
            *v = f(*v);
        }
    });
    px
}

/// The pixels as numbers, one per pixel, for effects that work on a height or brightness map.
fn to_map(px: &[u32], w: usize, f: impl Fn(u32) -> f32 + Sync) -> Vec<f32> {
    let mut out = vec![0f32; px.len()];
    par_chunks(&mut out, w.max(1), |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = f(px[y * w + x]);
        }
    });
    out
}

fn transpose(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[x * h + y] = src[y * w + x];
        }
    }
    out
}

/// `f(row in, row out)` on every row of a map.
fn rows_f32(src: &[f32], w: usize, h: usize, f: impl Fn(&[f32], &mut [f32]) + Sync) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    par_chunks(&mut out, w.max(1), |y, row| f(&src[y * w..(y + 1) * w], row));
    out
}

/// `f` along every row, then along every column.
fn separable(src: &[f32], w: usize, h: usize, f: impl Fn(&[f32], &mut [f32]) + Sync) -> Vec<f32> {
    let a = rows_f32(src, w, h, &f);
    let t = transpose(&a, w, h);
    let b = rows_f32(&t, h, w, &f);
    transpose(&b, h, w)
}

/// A running average `r` either side, the edge value repeating outward.
fn box_row(inp: &[f32], out: &mut [f32], r: usize) {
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
fn gauss_f32(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let mut img = src.to_vec();
    for r in gaussian_boxes(sigma) {
        if r > 0 {
            img = separable(&img, w, h, |i, o| box_row(i, o, r));
        }
    }
    img
}

/// The biggest value within `r` pixels (a square), for thickening lines.
fn max_row(inp: &[f32], out: &mut [f32], r: usize) {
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

// ---- running a line-by-line effect at any angle -----------------------------------------------------

/// The image cut into digital lines running at an angle: every pixel is on exactly one line, and
/// nothing is resampled. (Along the longer of the two axes each line takes one pixel per step.)
struct Lines {
    w: usize,
    h: usize,
    along_x: bool,
    slope: f64,
    forward: bool,
    kmin: i32,
    count: usize,
}

impl Lines {
    fn new(w: usize, h: usize, angle_deg: f64) -> Lines {
        let a = angle_deg.to_radians();
        let (dx, dy) = (a.cos(), -a.sin()); // (screen y points down)
        let along_x = dx.abs() >= dy.abs();
        let (slope, forward) = if along_x { (dy / dx, dx > 0.0) } else { (dx / dy, dy > 0.0) };
        let (steps, cross) = if along_x { (w, h) } else { (h, w) };
        let mut l = Lines { w, h, along_x, slope, forward, kmin: 0, count: 0 };
        let (o0, o1) = (l.offset(0), l.offset(steps.saturating_sub(1)));
        l.kmin = o0.min(o1);
        let kmax = cross as i32 - 1 + o0.max(o1);
        l.count = (kmax - l.kmin + 1).max(1) as usize;
        l
    }

    /// How far the line index runs ahead of the cross position, `i` steps along.
    fn offset(&self, i: usize) -> i32 {
        (-self.slope * i as f64 + 0.5).floor() as i32
    }

    /// The flat indices of the pixels of line number `n`, in the order they are travelled.
    fn cells(&self, n: usize, out: &mut Vec<usize>) {
        out.clear();
        let k = self.kmin + n as i32;
        let (steps, cross) = if self.along_x { (self.w, self.h) } else { (self.h, self.w) };
        for s in 0..steps {
            let i = if self.forward { s } else { steps - 1 - s };
            let c = k - self.offset(i);
            if c >= 0 && (c as usize) < cross {
                let (x, y) = if self.along_x { (i, c as usize) } else { (c as usize, i) };
                out.push(y * self.w + x);
            }
        }
    }
}

/// The lines `run_along` cuts the image into, for the GPU (`gpu_fx`): the very same pixels in the
/// same order. Line `n`'s `v`-th pixel: `s = start + v`, `i = forward ? s : steps - 1 - s`,
/// `c = kmin + n - offsets[i]`, at (i, c) along x, else (c, i).
pub(crate) struct LineLayout {
    pub along_x: bool,
    pub forward: bool,
    pub steps: usize,
    pub kmin: i32,
    pub offsets: Vec<i32>,
    /// Per line: its first step and its length (every line has at least one pixel).
    pub lines: Vec<(u32, u32)>,
}

pub(crate) fn line_layout(w: usize, h: usize, angle_deg: f64) -> LineLayout {
    let lines = Lines::new(w, h, angle_deg.rem_euclid(360.0));
    let (steps, cross) = if lines.along_x { (w, h) } else { (h, w) };
    let offsets: Vec<i32> = (0..steps).map(|i| lines.offset(i)).collect();
    let at = |s: usize| if lines.forward { s } else { steps - 1 - s };
    // The first step in 0..steps where `pred` turns true (`pred` false, then true).
    let first_true = |pred: &dyn Fn(usize) -> bool| {
        let (mut lo, mut hi) = (0usize, steps);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if pred(mid) { hi = mid } else { lo = mid + 1 }
        }
        lo
    };
    let cross = cross as i32;
    let ranges = (0..lines.count)
        .map(|n| {
            let k = lines.kmin + n as i32;
            let c = |s: usize| k - offsets[at(s)];
            // (Along a line the cross position only ever moves one way, so its pixels are one
            // run of steps: where it enters 0..cross, and where it leaves.)
            let rising = steps == 0 || c(steps - 1) >= c(0);
            let (start, end) = if rising {
                (first_true(&|s| c(s) >= 0), first_true(&|s| c(s) >= cross))
            } else {
                (first_true(&|s| c(s) < cross), first_true(&|s| c(s) < 0))
            };
            (start as u32, end.saturating_sub(start) as u32)
        })
        .collect();
    LineLayout { along_x: lines.along_x, forward: lines.forward, steps, kmin: lines.kmin, offsets, lines: ranges }
}

/// Runs `f(line number, line in, line out)` along every line of the image at `angle_deg`
/// (0 = rightwards, 90 = upwards, counter-clockwise), each line read in the direction it points.
/// Straight along the rows or columns it is the fast path; at other angles the pixels keep their
/// exact values and only move along their line.
pub fn run_along(
    src: &[u32],
    w: usize,
    h: usize,
    angle_deg: f64,
    f: impl Fn(usize, &[u32], &mut [u32]) + Sync,
) -> Vec<u32> {
    let a = angle_deg.rem_euclid(360.0);
    let reversed = |line: usize, i: &[u32], o: &mut [u32]| {
        let r: Vec<u32> = i.iter().rev().copied().collect();
        let mut t = vec![0u32; i.len()];
        f(line, &r, &mut t);
        for (d, s) in o.iter_mut().zip(t.iter().rev()) {
            *d = *s;
        }
    };
    if a == 0.0 {
        return map_rows(src, w, h, |y, i, o| f(y, i, o));
    }
    if a == 270.0 {
        return map_columns(src, w, h, |x, i, o| f(x, i, o));
    }
    if a == 180.0 {
        return map_rows(src, w, h, &reversed);
    }
    if a == 90.0 {
        return map_columns(src, w, h, &reversed);
    }
    let lines = Lines::new(w, h, a);
    let mut results: Vec<Vec<u32>> = vec![Vec::new(); lines.count];
    par_chunks(&mut results, 1, |n, slot| {
        let mut cells = Vec::new();
        lines.cells(n, &mut cells);
        let inp: Vec<u32> = cells.iter().map(|&i| src[i]).collect();
        let mut out = vec![0u32; inp.len()];
        if !inp.is_empty() {
            f(n, &inp, &mut out);
        }
        slot[0] = out;
    });
    let mut out = vec![0u32; w * h];
    let mut cells = Vec::new();
    for (n, line) in results.iter().enumerate() {
        lines.cells(n, &mut cells);
        for (&i, &v) in cells.iter().zip(line.iter()) {
            out[i] = v;
        }
    }
    out
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// `line_layout` names the very pixels `Lines::cells` travels, in order, at any angle.
    #[test]
    fn line_layout_matches_the_lines() {
        for &(w, h) in &[(37usize, 23usize), (64, 64), (5, 90)] {
            for angle in [0.0, 12.0, 33.0, 45.0, 90.0, 133.0, 180.0, 211.0, 270.0, 300.5, 359.0] {
                let lines = Lines::new(w, h, angle);
                let layout = line_layout(w, h, angle);
                assert_eq!(layout.lines.len(), lines.count);
                let mut cells = Vec::new();
                for n in 0..lines.count {
                    lines.cells(n, &mut cells);
                    let (start, len) = layout.lines[n];
                    let mine: Vec<usize> = (0..len as usize)
                        .map(|v| {
                            let s = start as usize + v;
                            let i = if layout.forward { s } else { layout.steps - 1 - s };
                            let c = (layout.kmin + n as i32 - layout.offsets[i]) as usize;
                            let (x, y) = if layout.along_x { (i, c) } else { (c, i) };
                            y * w + x
                        })
                        .collect();
                    assert_eq!(mine, cells, "{w}x{h} at {angle}: line {n}");
                }
            }
        }
    }
}

// ---- more blurs ---------------------------------------------------------------------------------------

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

// ---- colour ---------------------------------------------------------------------------------------------

fn rgb_to_hsl(c: [f32; 3]) -> (f32, f32, f32) {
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

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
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

// ---- palette ----------------------------------------------------------------------------------------------

const EGA: &[[u8; 3]] = &[
    [0, 0, 0], [0, 0, 170], [0, 170, 0], [0, 170, 170], [170, 0, 0], [170, 0, 170], [170, 85, 0], [170, 170, 170],
    [85, 85, 85], [85, 85, 255], [85, 255, 85], [85, 255, 255], [255, 85, 85], [255, 85, 255], [255, 255, 85], [255, 255, 255],
];
const C64: &[[u8; 3]] = &[
    [0, 0, 0], [255, 255, 255], [104, 55, 43], [112, 164, 178], [111, 61, 134], [88, 141, 67], [53, 40, 121], [184, 199, 111],
    [111, 79, 37], [67, 57, 0], [154, 103, 89], [68, 68, 68], [108, 108, 108], [154, 210, 132], [108, 94, 181], [149, 149, 149],
];
const SWEETIE: &[[u8; 3]] = &[
    [26, 28, 44], [93, 39, 93], [177, 62, 83], [239, 125, 87], [255, 205, 117], [167, 240, 112], [56, 183, 100], [37, 113, 121],
    [41, 54, 111], [59, 93, 201], [65, 166, 246], [115, 239, 247], [244, 244, 244], [148, 176, 194], [86, 108, 134], [51, 60, 87],
];
const BLACK_WHITE: &[[u8; 3]] = &[[0, 0, 0], [255, 255, 255]];

/// `k` colours that stand for the image: k-means over a sample of its colours, starting from
/// colours spread evenly by brightness.
fn adaptive_palette(px: &[u32], k: usize) -> Vec<[f32; 3]> {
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
fn nearest(palette: &[[f32; 3]], c: [f32; 3]) -> usize {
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

// ---- sharpen, pixelate, noise, vignette -------------------------------------------------------------------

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
    let (cx, cy) = ((w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0);
    let mut out = px.clone();
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let src = px[y * w + x];
            let a = src.to_ne_bytes()[3];
            if a == 0 {
                continue;
            }
            let (dx, dy) = ((x as f32 - cx) / cx.max(1.0), (y as f32 - cy) / cy.max(1.0));
            let d = (dx * dx + dy * dy).sqrt() / std::f32::consts::SQRT_2;
            let t = smoothstep(inner - width, inner + width, d) * amount;
            *o = lerp_pixel(src, premultiply(colour, a), t);
        }
    });
    out
}

// ---- emboss, glow ---------------------------------------------------------------------------------------------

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

// ---- RGB shift, glitch -----------------------------------------------------------------------------------------

pub fn run_rgbshift(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let amount = p.num("amount") as f32;
    let a = p.num("angle").to_radians();
    let (dx, dy) = (a.cos() as f32 * amount, -(a.sin() as f32) * amount);
    let radial = p.index("mode") == 1;
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let k = amount / (cx * cx + cy * cy).sqrt().max(1.0);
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

// ---- normal map, line art ------------------------------------------------------------------------------------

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

// ---- distort -------------------------------------------------------------------------------------------------------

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
