//! Tests of the GPU effects: each against its CPU reference in `crate::effects`, and the
//! GPU-only ones (`only`) by what they must do.

use super::*;
use crate::effects::Value;

/// The shared GPU device, or None (no GPU on this machine: the tests skip).
pub(super) fn device_ready() -> bool {
    gpu::initialize_async();
    let started = std::time::Instant::now();
    while !gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    let ready = gpu::shared_context().is_some_and(|c| pipelines(&c).is_some());
    if !ready {
        eprintln!("no GPU effects on this machine: skipping");
    }
    ready
}

/// A test picture: smooth colour ramps, hard edges, and every kind of alpha (0, 255 and in
/// between), premultiplied.
pub(super) fn picture(w: usize, h: usize) -> Vec<u32> {
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let n = crate::effects::tests_hash(x as u32, y as u32);
            let a = match (x / 37 + y / 23) % 4 {
                0 => 255,
                1 => 0,
                2 => (n & 255) as u8,
                _ => ((x * 255) / w) as u8,
            };
            let c = [((x * 255) / w) as u8, ((y * 255) / h) as u8, (n >> 8) as u8];
            let m = |v: u8| ((v as u32 * a as u32 + 127) / 255) as u8;
            px.push(u32::from_ne_bytes([m(c[0]), m(c[1]), m(c[2]), a]));
        }
    }
    px
}

/// GPU and CPU results agree: no channel more than `step` apart, and at most `share` of the
/// pixels differing at all (float maths may round a value at .5 the other way now and then).
fn agree(kind: EffectKind, p: &Params, step: u8, share: f64) {
    agree_at(kind, p, step, share, 701, 503); // (odd sizes: rows that do not fill a workgroup)
}

fn agree_at(kind: EffectKind, p: &Params, step: u8, share: f64, w: usize, h: usize) {
    let px = picture(w, h);
    let Ok(gpu) = try_run(kind, p, w, h, px.clone()) else { panic!("{kind:?}: the GPU path declined") };
    let cpu = kind.run_cpu(p, w, h, px);
    let mut differing = 0usize;
    let mut worst = 0u8;
    for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
        if g == c {
            continue;
        }
        differing += 1;
        let d = g.to_ne_bytes().iter().zip(c.to_ne_bytes()).map(|(a, b)| a.abs_diff(b)).max().unwrap_or(0);
        if d > worst {
            worst = d;
            if d > step {
                eprintln!("{kind:?}: pixel ({}, {}) GPU {:08x} CPU {:08x}", i % w, i / w, g, c);
            }
        }
    }
    let allowed = (share * cpu.len() as f64).ceil() as usize;
    assert!(worst <= step, "{kind:?}: a channel differs by {worst} (allowed {step})");
    if std::env::var("INKU_FX_TEST_VERBOSE").is_ok() {
        eprintln!("{kind:?}: {differing} differ, worst {worst}");
    }
    assert!(differing <= allowed, "{kind:?}: {differing} pixels differ (allowed {allowed})");
}

pub(super) fn params(kind: EffectKind, set: &[(&'static str, Value)]) -> Params {
    let mut p = Params::defaults(kind.params());
    for &(key, value) in set {
        p.set(key, value);
    }
    p
}

#[test]
fn pointwise_colour_effects_match_the_cpu() {
    if !device_ready() {
        return;
    }
    agree(EffectKind::Invert, &params(EffectKind::Invert, &[("amount", Value::Num(63.0))]), 1, 0.001);
    agree(EffectKind::Brightness, &params(EffectKind::Brightness, &[("brightness", Value::Num(12.0)), ("contrast", Value::Num(30.0)), ("gamma", Value::Num(1.4))]), 1, 0.001);
    agree(EffectKind::Posterise, &params(EffectKind::Posterise, &[("levels", Value::Num(5.0))]), 1, 0.001);
    agree(EffectKind::Threshold, &params(EffectKind::Threshold, &[("softness", Value::Num(20.0))]), 1, 0.001);
    agree(EffectKind::AlphaThreshold, &params(EffectKind::AlphaThreshold, &[]), 0, 0.0);
    agree(EffectKind::AlphaThreshold, &params(EffectKind::AlphaThreshold, &[("remove", Value::Index(1)), ("level", Value::Num(70.0)), ("solid", Value::Flag(true))]), 0, 0.0);
}

#[test]
fn vignette_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    agree(EffectKind::Vignette, &params(EffectKind::Vignette, &[]), 1, 0.001);
    agree(EffectKind::Vignette, &params(EffectKind::Vignette, &[("colour", Value::Colour([200, 40, 90])), ("softness", Value::Num(0.0)), ("size", Value::Num(35.0))]), 1, 0.001);
    agree(EffectKind::Vignette, &params(EffectKind::Vignette, &[("cx", Value::Num(15.0)), ("cy", Value::Num(80.0))]), 1, 0.001);
}

/// A GPU-only effect's result (it must not be declined).
pub(super) fn gpu_only(kind: EffectKind, p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    match try_run(kind, p, w, h, px) {
        Ok(out) => out,
        Err(_) => panic!("{kind:?}: the GPU path declined"),
    }
}

pub(super) fn alpha(v: u32) -> u8 {
    v.to_ne_bytes()[3]
}

pub(super) fn worst_difference(a: &[u32], b: &[u32]) -> u8 {
    a.iter()
        .zip(b)
        .map(|(x, y)| x.to_ne_bytes().iter().zip(y.to_ne_bytes()).map(|(p, q)| p.abs_diff(q)).max().unwrap_or(0))
        .max()
        .unwrap_or(0)
}

#[test]
fn fractals_paint_over_the_layer_or_only_where_painted() {
    if !device_ready() {
        return;
    }
    let (w, h) = (97, 61);
    let empty = vec![0u32; w * h];
    let kind = EffectKind::Fractal;
    for set in 0..4 {
        let out = gpu_only(kind, &params(kind, &[("set", Value::Index(set))]), w, h, empty.clone());
        assert!(out.iter().all(|&v| alpha(v) == 255), "set {set}: the default covers the canvas");
        let first = out[0];
        assert!(out.iter().any(|&v| v != first), "set {set}: the picture is not flat");
    }
    // Only where painted: the layer's opacity stays as it was.
    let px = picture(w, h);
    let clipped = gpu_only(kind, &params(kind, &[("clip", Value::Flag(true)), ("blend", Value::Index(3))]), w, h, px.clone());
    assert!(clipped.iter().zip(&px).all(|(a, b)| alpha(*a) == alpha(*b)));
    // No opacity: nothing changes.
    let none = gpu_only(kind, &params(kind, &[("opacity", Value::Num(0.0))]), w, h, px.clone());
    assert!(worst_difference(&none, &px) <= 1);
    // Clear inside: the set (around the plane's origin at the centre) is cut out of the layer.
    let solid = vec![u32::from_ne_bytes([200, 100, 50, 255]); w * h];
    let cut = gpu_only(kind, &params(kind, &[("inside", Value::Index(2)), ("re", Value::Num(0.0))]), w, h, solid);
    assert_eq!(alpha(cut[(h / 2) * w + w / 2]), 0);
    // A Julia set of every power, rotated and zoomed, with the user's gradient, sharp.
    let julia = params(kind, &[("set", Value::Index(1)), ("power", Value::Num(3.0)), ("zoom", Value::Num(1.5)), ("angle", Value::Num(30.0)), ("colours", Value::Index(5)), ("aa", Value::Index(0))]);
    let out = gpu_only(kind, &julia, w, h, empty);
    assert!(out.iter().all(|&v| alpha(v) == 255));
}

#[test]
fn depth_of_field_keeps_the_focus_sharp_and_blurs_beyond() {
    if !device_ready() {
        return;
    }
    let (w, h) = (160, 120);
    let px = picture(w, h);
    let kind = EffectKind::DepthOfField;
    let at = |x: usize, y: usize| y * w + x;
    // The blur map: black at the focus, white far from it.
    let map = gpu_only(kind, &params(kind, &[("map", Value::Flag(true)), ("cx", Value::Num(25.0)), ("cy", Value::Num(25.0))]), w, h, px.clone());
    let grey = |v: u32| v.to_ne_bytes()[0];
    assert_eq!(grey(map[at(w / 4, h / 4)]), 0);
    assert_eq!(grey(map[at(w - 1, h - 1)]), 255);
    for (focus, shape) in [(0, 0), (1, 1), (2, 0)] {
        let p = params(kind, &[("focus", Value::Index(focus)), ("shape", Value::Index(shape)), ("fringe", Value::Num(40.0)), ("radius", Value::Num(10.0))]);
        let out = gpu_only(kind, &p, w, h, px.clone());
        assert_ne!(out, px, "focus {focus}");
        if focus == 0 {
            assert_eq!(out[at(w / 2, h / 2)], px[at(w / 2, h / 2)], "the focus stays sharp");
            assert_ne!(out[at(3, 3)..at(3, 3) + 20], px[at(3, 3)..at(3, 3) + 20], "the corner is blurred");
        }
    }
    // Blurring a flat colour changes it (almost) nowhere.
    let flat = vec![u32::from_ne_bytes([30, 120, 90, 200]); w * h];
    let out = gpu_only(kind, &params(kind, &[("radius", Value::Num(30.0))]), w, h, flat.clone());
    assert!(worst_difference(&out, &flat) <= 2);
}

#[test]
fn frost_scatters_and_keeps_its_spot() {
    if !device_ready() {
        return;
    }
    let (w, h) = (150, 110);
    let px = picture(w, h);
    let kind = EffectKind::Frost;
    for pattern in 0..3 {
        let p = params(kind, &[("pattern", Value::Index(pattern)), ("cell", Value::Num(6.0)), ("haze", Value::Num(3.0)), ("sparkle", Value::Num(50.0))]);
        assert_ne!(gpu_only(kind, &p, w, h, px.clone()), px, "pattern {pattern}");
    }
    // Only in a spot: the corners stay as they were; around a clear spot: its middle does.
    let spot = |area: usize| params(kind, &[("area", Value::Index(area)), ("spot", Value::Num(20.0)), ("edge", Value::Num(5.0)), ("amount", Value::Num(8.0))]);
    let inside = gpu_only(kind, &spot(2), w, h, px.clone());
    assert_eq!(inside[0], px[0]);
    assert_eq!(inside[w * h - 1], px[w * h - 1]);
    let around = gpu_only(kind, &spot(1), w, h, px.clone());
    let middle = (h / 2) * w + w / 2;
    assert_eq!(around[middle], px[middle]);
    // A flat colour stays flat without frost or sparkle.
    let flat = vec![u32::from_ne_bytes([60, 20, 90, 255]); w * h];
    let out = gpu_only(kind, &params(kind, &[("frost", Value::Num(0.0)), ("haze", Value::Num(8.0))]), w, h, flat.clone());
    assert!(worst_difference(&out, &flat) <= 1);
}

#[test]
fn palette_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    // Fixed palettes with whole-number colours: the distances are exact on both sides.
    for (palette, dither) in [(1, 0.0), (3, 40.0), (6, 100.0), (7, 0.0)] {
        agree(EffectKind::Palette, &params(EffectKind::Palette, &[("palette", Value::Index(palette)), ("dither", Value::Num(dither))]), 0, 0.0);
    }
    // Adaptive colours are fractions: a near tie may go the other way for the odd pixel.
    agree(EffectKind::Palette, &params(EffectKind::Palette, &[("count", Value::Num(12.0)), ("dither", Value::Num(30.0))]), 255, 0.0005);
}

#[test]
fn noise_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    agree(EffectKind::Noise, &params(EffectKind::Noise, &[]), 1, 0.001);
    agree(EffectKind::Noise, &params(EffectKind::Noise, &[("mono", Value::Flag(false)), ("size", Value::Num(3.0)), ("seed", Value::Num(417.0)), ("amount", Value::Num(80.0))]), 1, 0.001);
}

#[test]
fn blur_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    // (Box 150: wider than the row tile, through the sliding-window kernel.)
    for (technique, radius) in [(0, 3.0), (0, 11.5), (1, 6.0), (2, 9.0), (1, 150.0)] {
        agree(EffectKind::Blur, &params(EffectKind::Blur, &[("technique", Value::Index(technique)), ("radius", Value::Num(radius))]), 1, 0.001);
    }
}

#[test]
fn tiny_and_thin_images_match_the_cpu() {
    if !device_ready() {
        return;
    }
    // Every size goes to the GPU: a side shorter than a row tile or a segment (once a panic).
    for (w, h) in [(1, 1), (7, 3), (300, 20), (20, 300)] {
        for (technique, radius) in [(0, 3.0), (1, 150.0)] {
            let p = params(EffectKind::Blur, &[("technique", Value::Index(technique)), ("radius", Value::Num(radius))]);
            agree_at(EffectKind::Blur, &p, 1, 0.001, w, h);
        }
        agree_at(EffectKind::Invert, &Params::defaults(EffectKind::Invert.params()), 1, 0.01, w, h);
    }
}

#[test]
fn sharpen_glow_and_emboss_match_the_cpu() {
    if !device_ready() {
        return;
    }
    agree(EffectKind::Sharpen, &params(EffectKind::Sharpen, &[]), 1, 0.001);
    agree(EffectKind::Sharpen, &params(EffectKind::Sharpen, &[("amount", Value::Num(250.0)), ("radius", Value::Num(6.0))]), 1, 0.001);
    agree(EffectKind::Glow, &params(EffectKind::Glow, &[]), 1, 0.001);
    agree(EffectKind::Glow, &params(EffectKind::Glow, &[("radius", Value::Num(40.0)), ("threshold", Value::Num(20.0)), ("intensity", Value::Num(180.0))]), 2, 0.001);
    agree(EffectKind::Emboss, &params(EffectKind::Emboss, &[]), 1, 0.001);
    agree(EffectKind::Emboss, &params(EffectKind::Emboss, &[("light", Value::Num(20.0)), ("depth", Value::Num(13.0)), ("colours", Value::Index(1))]), 1, 0.001);
}

#[test]
fn sampling_effects_match_the_cpu() {
    if !device_ready() {
        return;
    }
    let blur = |set: &[(&'static str, Value)]| params(EffectKind::Blur, set);
    agree(EffectKind::Blur, &blur(&[("technique", Value::Index(3)), ("angle", Value::Num(33.0)), ("radius", Value::Num(9.0))]), 1, 0.001);
    agree(EffectKind::Blur, &blur(&[("technique", Value::Index(4))]), 1, 0.001);
    agree(EffectKind::Blur, &blur(&[("technique", Value::Index(4)), ("shape", Value::Index(1)), ("boost", Value::Num(80.0))]), 1, 0.001);
    agree(EffectKind::Blur, &blur(&[("technique", Value::Index(5)), ("radius", Value::Num(40.0))]), 1, 0.001);
    agree(EffectKind::Blur, &blur(&[("technique", Value::Index(6)), ("radius", Value::Num(40.0)), ("cx", Value::Num(30.0))]), 1, 0.001);
    agree(EffectKind::RgbShift, &params(EffectKind::RgbShift, &[("angle", Value::Num(20.0))]), 1, 0.001);
    agree(EffectKind::RgbShift, &params(EffectKind::RgbShift, &[("mode", Value::Index(1)), ("amount", Value::Num(25.0))]), 1, 0.001);
    agree(EffectKind::RgbShift, &params(EffectKind::RgbShift, &[("mode", Value::Index(1)), ("amount", Value::Num(25.0)), ("cx", Value::Num(20.0)), ("cy", Value::Num(75.0))]), 1, 0.001);
    for kind in 0..4 {
        agree(EffectKind::Distort, &params(EffectKind::Distort, &[("kind", Value::Index(kind)), ("angle", Value::Num(25.0))]), 1, 0.001);
    }
}

#[test]
fn pixel_sort_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    let s = |set: &[(&'static str, Value)]| params(EffectKind::PixelSort, set);
    // (Exact: the pixels only move.)
    for by in 0..7 {
        agree(EffectKind::PixelSort, &s(&[("by", Value::Index(by)), ("direction", Value::Num(11.0))]), 0, 0.0);
    }
    for mode in 0..4 {
        agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(mode)), ("direction", Value::Num(33.0)), ("order", Value::Index(1))]), 0, 0.0);
    }
    agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(1)), ("invert", Value::Flag(true)), ("direction", Value::Num(260.0))]), 0, 0.0);
    agree(EffectKind::PixelSort, &s(&[("length", Value::Num(40.0)), ("skip_clear", Value::Flag(false)), ("direction", Value::Num(181.0))]), 0, 0.0);
    // (Straight along rows or columns: the CPU's, which is faster there.)
    for direction in [0.0, 90.0, 180.0, 270.0] {
        assert!(try_run(EffectKind::PixelSort, &s(&[("direction", Value::Num(direction))]), 701, 503, picture(701, 503)).is_err());
    }
    agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(3)), ("length", Value::Num(17.0)), ("direction", Value::Num(123.0)), ("seed", Value::Num(55.0))]), 0, 0.0);
}

#[test]
fn ascii_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    let a = |set: &[(&'static str, Value)]| params(EffectKind::Ascii, set);
    for charset in 0..5 {
        agree(EffectKind::Ascii, &a(&[("charset", Value::Index(charset))]), 0, 0.0);
    }
    agree(EffectKind::Ascii, &a(&[("edges", Value::Index(1)), ("ink", Value::Index(1)), ("background", Value::Index(2)), ("size", Value::Num(7.0)), ("bold", Value::Flag(true))]), 0, 0.0);
    agree(EffectKind::Ascii, &a(&[("edges", Value::Index(2)), ("ink", Value::Index(2)), ("background", Value::Index(1)), ("dense", Value::Index(1)), ("height", Value::Num(235.0))]), 0, 0.0);
    agree(EffectKind::Ascii, &a(&[("size", Value::Num(64.0)), ("contrast", Value::Num(250.0)), ("brightness", Value::Num(-30.0))]), 0, 0.0);
}

#[test]
fn ordered_dither_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    let d = |set: &[(&'static str, Value)]| params(EffectKind::Dither, set);
    for method in [8usize, 10, 11] {
        for palette in 0..5 {
            agree(EffectKind::Dither, &d(&[("method", Value::Index(method)), ("palette", Value::Index(palette))]), 0, 0.0);
        }
        agree(
            EffectKind::Dither,
            &d(&[
                ("method", Value::Index(method)),
                ("palette", Value::Index(1)),
                ("levels", Value::Num(5.0)),
                ("gamma", Value::Flag(true)),
                ("brightness", Value::Num(12.0)),
                ("contrast", Value::Num(-20.0)),
                ("strength", Value::Num(140.0)),
            ]),
            0,
            0.0,
        );
        agree(EffectKind::Dither, &d(&[("method", Value::Index(method)), ("tones", Value::Num(6.0)), ("dark", Value::Colour([30, 10, 80])), ("bayer", Value::Index(3))]), 0, 0.0);
    }
    // (Halftone, error diffusion, big pixels and dithered transparency stay on the CPU.)
    for set in [&[("method", Value::Index(9))][..], &[("method", Value::Index(0))], &[("method", Value::Index(8)), ("pixel", Value::Num(3.0))]] {
        assert!(try_run(EffectKind::Dither, &d(set), 701, 503, picture(701, 503)).is_err());
    }
}

#[test]
fn erosion_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    let e = |set: &[(&'static str, Value)]| params(EffectKind::Erosion, set);
    for object in 0..3 {
        for operation in 0..4 {
            agree(EffectKind::Erosion, &e(&[("object", Value::Index(object)), ("operation", Value::Index(operation))]), 0, 0.0);
        }
    }
    for shape in 0..5 {
        agree(EffectKind::Erosion, &e(&[("shape", Value::Index(shape)), ("radius", Value::Num(4.0)), ("roughness", Value::Num(30.0))]), 0, 0.0);
    }
    // (The partial strength mixes in floats: the odd channel a step off.)
    agree(EffectKind::Erosion, &e(&[("strength", Value::Num(45.0))]), 1, 0.001);
}

#[test]
fn gravity_matches_the_cpu() {
    if !device_ready() {
        return;
    }
    let g = |set: &[(&'static str, Value)]| params(EffectKind::Gravity, set);
    // (Exact: the pixels only move, and land where the CPU puts them.)
    for direction in [270.0, 0.0, 90.0, 180.0, 67.0, 134.0, 333.0] {
        agree(EffectKind::Gravity, &g(&[("direction", Value::Num(direction)), ("amount", Value::Num(53.0)), ("variation", Value::Num(40.0))]), 0, 0.0);
    }
    agree(EffectKind::Gravity, &g(&[("empty", Value::Index(1)), ("tolerance", Value::Num(35.0)), ("direction", Value::Num(201.0))]), 0, 0.0);
    agree(EffectKind::Gravity, &g(&[("empty", Value::Index(2)), ("threshold", Value::Num(40.0))]), 0, 0.0);
    agree(EffectKind::Gravity, &g(&[("empty", Value::Index(3)), ("threshold", Value::Num(60.0)), ("direction", Value::Num(45.0))]), 0, 0.0);
}

#[test]
fn normal_map_and_line_art_match_the_cpu() {
    if !device_ready() {
        return;
    }
    let normal = |set: &[(&'static str, Value)]| params(EffectKind::NormalMap, set);
    agree(EffectKind::NormalMap, &normal(&[]), 1, 0.001);
    agree(EffectKind::NormalMap, &normal(&[("smooth", Value::Num(4.0)), ("source", Value::Index(4)), ("invert", Value::Flag(true)), ("flip", Value::Flag(true))]), 1, 0.001);
    let line = |set: &[(&'static str, Value)]| params(EffectKind::LineArt, set);
    agree(EffectKind::LineArt, &line(&[]), 1, 0.001);
    agree(EffectKind::LineArt, &line(&[("smooth", Value::Num(0.0)), ("thickness", Value::Num(3.0)), ("clear", Value::Flag(true))]), 1, 0.001);
    agree(EffectKind::LineArt, &line(&[("method", Value::Index(1)), ("ink", Value::Colour([20, 40, 160]))]), 1, 0.001);
}

/// The map blur is the CPU's `gauss_f32` to the last bit (its float prefix sums and divisions
/// in the same order and rounding), which Normal Map's flat slopes need (see `over255`).
#[test]
fn map_blur_is_the_cpus_to_the_bit() {
    if !device_ready() {
        return;
    }
    let (w, h) = (701usize, 503usize);
    let map: Vec<f32> = (0..w * h).map(|i| (crate::effects::tests_hash(i as u32, 7) & 255) as f32 / 255.0).collect();
    // (One box of radius 1 per axis: gaussian_boxes(1.0) is [0, 0, 1].)
    assert_eq!(crate::effects::gaussian_boxes(1.0), [0, 0, 1]);
    let cpu = crate::effects::tests_gauss_f32(&map, w, h, 1.0);
    let context = gpu::shared_context().unwrap();
    let pipelines = pipelines(&context).unwrap();
    let pl = &*pipelines;
    let device = &context.device;
    let bytes = (w * h * 4) as u64;
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let buf = |label| buffer(device, label, bytes, usage);
    let (a, tmp, b, prefix) = (buf("a"), buf("t"), buf("b"), buf("prefix"));
    context.queue.write_buffer(&a, 0, bytemuck::cast_slice(&map));
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut keep = Vec::new();
    for (from, to, g, lines) in [(&a, &tmp, [1u32, 0, 0, 0], h), (&tmp, &b, [1, 1, 0, 0], w)] {
        let mp = MapParams { head: [w as u32, h as u32, (w * h) as u32, 0], g, f0: [0.0; 4], f1: [0.0; 4], f2: [0.0; 4] };
        let params = uniform(&context, "p", bytemuck::bytes_of(&mp));
        let scan = bind(&context, &pl.map_scan, &[from, &prefix, &params]);
        dispatch(&mut encoder, "scan", &pl.map_scan, &scan, (lines.div_ceil(64) as u32, 1));
        let window = bind(&context, &pl.map_window, &[from, &prefix, to, &params]);
        dispatch(&mut encoder, "window", &pl.map_window, &window, grid(w * h, 256));
        keep.push((params, scan, window));
    }
    let rb = buffer(device, "rb", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let rb = read_back(&context, encoder, &b, bytes, rb).unwrap();
    let view = rb.slice(..).get_mapped_range().unwrap();
    let gpu: &[f32] = bytemuck::cast_slice(&view);
    let differ = (0..w * h).filter(|&i| gpu[i].to_bits() != cpu[i].to_bits()).count();
    assert_eq!(differ, 0, "{differ} of {} map values differ", w * h);
}

/// Times the GPU path against the CPU kernel at 4096 x 4096 (median of 5 each):
/// `cargo test --release effect_timings -- --ignored --nocapture`.
#[test]
#[ignore]
fn effect_timings() {
    if !device_ready() {
        return;
    }
    let (w, h) = (4096, 4096);
    let px = picture(w, h);
    let median = |f: &mut dyn FnMut()| {
        let mut t: Vec<f64> = (0..5)
            .map(|_| {
                let s = std::time::Instant::now();
                f();
                s.elapsed().as_secs_f64() * 1000.0
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[2]
    };
    let cases: Vec<(EffectKind, Params)> = vec![
        (EffectKind::Invert, params(EffectKind::Invert, &[])),
        (EffectKind::Blur, params(EffectKind::Blur, &[])),
        (EffectKind::Sharpen, params(EffectKind::Sharpen, &[])),
        (EffectKind::Glow, params(EffectKind::Glow, &[])),
        (EffectKind::Emboss, params(EffectKind::Emboss, &[])),
        (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(3)), ("angle", Value::Num(33.0))])),
        (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(4))])),
        (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(5))])),
        (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(6))])),
        (EffectKind::RgbShift, params(EffectKind::RgbShift, &[])),
        (EffectKind::Distort, params(EffectKind::Distort, &[])),
        (EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8))])),
        (EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8)), ("palette", Value::Index(4))])),
        (EffectKind::PixelSort, params(EffectKind::PixelSort, &[("direction", Value::Num(33.0))])),
        (EffectKind::PixelSort, params(EffectKind::PixelSort, &[("direction", Value::Num(33.0)), ("by", Value::Index(1))])),
        (EffectKind::Erosion, params(EffectKind::Erosion, &[])),
        (EffectKind::Erosion, params(EffectKind::Erosion, &[("radius", Value::Num(12.0)), ("operation", Value::Index(2))])),
        (EffectKind::Gravity, params(EffectKind::Gravity, &[])),
        (EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(67.0)), ("amount", Value::Num(53.0))])),
        (EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(134.0)), ("empty", Value::Index(1))])),
        (EffectKind::NormalMap, params(EffectKind::NormalMap, &[])),
        (EffectKind::NormalMap, params(EffectKind::NormalMap, &[("smooth", Value::Num(4.0))])),
        (EffectKind::LineArt, params(EffectKind::LineArt, &[])),
        (EffectKind::LineArt, params(EffectKind::LineArt, &[("method", Value::Index(1))])),
    ];
    // (GPU-only: their time alone.)
    let only: Vec<(EffectKind, Params)> = vec![
        (EffectKind::HueSat, params(EffectKind::HueSat, &[("hue", Value::Num(90.0)), ("saturation", Value::Num(30.0))])),
        (EffectKind::Selective, params(EffectKind::Selective, &[("rest", Value::Index(1))])),
        (EffectKind::Balance, params(EffectKind::Balance, &[("temperature", Value::Num(40.0))])),
        (EffectKind::Levels, params(EffectKind::Levels, &[("range", Value::Index(1))])),
        (EffectKind::GradientMap, params(EffectKind::GradientMap, &[("space", Value::Index(1))])),
        (EffectKind::Mono, params(EffectKind::Mono, &[])),
        (EffectKind::Pixelate, params(EffectKind::Pixelate, &[])),
        (EffectKind::Pixelate, params(EffectKind::Pixelate, &[("shape", Value::Index(1)), ("size", Value::Num(64.0)), ("angle", Value::Num(20.0))])),
        (EffectKind::Pixelate, params(EffectKind::Pixelate, &[("size", Value::Num(2.0)), ("angle", Value::Num(45.0))])),
    ];
    for (kind, p) in only {
        let gpu = median(&mut || crate::effects::recycle(try_run(kind, &p, w, h, crate::effects::pooled_copy(&px)).expect("GPU path")));
        eprintln!("{kind:?} {:?}: GPU {gpu:6.1} ms (GPU only)", p.get(kind.params()[0].key));
    }
    for (kind, p) in cases {
        // (Both get a copy of the input from the pool and hand the output back, as the effect
        // bar does.)
        let gpu = median(&mut || crate::effects::recycle(try_run(kind, &p, w, h, crate::effects::pooled_copy(&px)).expect("GPU path")));
        let cpu = median(&mut || crate::effects::recycle(kind.run_cpu(&p, w, h, crate::effects::pooled_copy(&px))));
        eprintln!("{kind:?} {:?}: GPU {gpu:6.1} ms  CPU {cpu:6.1} ms  ({:.1}x)", p.get(kind.params()[0].key), cpu / gpu);
    }
}

#[test]
#[ignore]
fn cpu_timings_of_the_rest() {
    let (w, h) = (4096, 4096);
    let px = picture(w, h);
    let cases: Vec<(&str, EffectKind, Params)> = vec![
        ("dither bayer", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8))])),
        ("dither bayer pico", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8)), ("palette", Value::Index(4))])),
        ("dither halftone", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(9))])),
        ("dither white", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(10))])),
        ("dither floyd", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(0))])),
        ("gravity", EffectKind::Gravity, params(EffectKind::Gravity, &[])),
        ("gravity 67deg", EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(67.0)), ("amount", Value::Num(53.0))])),
        ("gravity 134 white", EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(134.0)), ("empty", Value::Index(1))])),
        ("pixel sort", EffectKind::PixelSort, params(EffectKind::PixelSort, &[])),
        ("pixel sort 33deg", EffectKind::PixelSort, params(EffectKind::PixelSort, &[("direction", Value::Num(33.0))])),
        ("pixel sort hue", EffectKind::PixelSort, params(EffectKind::PixelSort, &[("by", Value::Index(1))])),
        ("erosion", EffectKind::Erosion, params(EffectKind::Erosion, &[])),
        ("rgb shift", EffectKind::RgbShift, params(EffectKind::RgbShift, &[])),
        ("rgb shift radial", EffectKind::RgbShift, params(EffectKind::RgbShift, &[("mode", Value::Index(1))])),
        ("distort wave", EffectKind::Distort, params(EffectKind::Distort, &[])),
        ("distort twirl", EffectKind::Distort, params(EffectKind::Distort, &[("kind", Value::Index(2))])),
        ("motion 33deg", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(3)), ("angle", Value::Num(33.0))])),
        ("bokeh", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(4))])),
        ("zoom", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(5))])),
        ("spin", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(6))])),
        ("normal map", EffectKind::NormalMap, params(EffectKind::NormalMap, &[])),
        ("normal smooth 4", EffectKind::NormalMap, params(EffectKind::NormalMap, &[("smooth", Value::Num(4.0))])),
        ("line art sobel", EffectKind::LineArt, params(EffectKind::LineArt, &[])),
        ("line art dog", EffectKind::LineArt, params(EffectKind::LineArt, &[("method", Value::Index(1))])),
    ];
    for (name, kind, p) in cases {
        let mut t: Vec<f64> = (0..3)
            .map(|_| {
                let input = crate::effects::pooled_copy(&px);
                let s = std::time::Instant::now();
                let out = kind.run_cpu(&p, w, h, input);
                let ms = s.elapsed().as_secs_f64() * 1000.0;
                crate::effects::recycle(out);
                ms
            })
            .collect();
        t.sort_by(f64::total_cmp);
        eprintln!("{name:<18} CPU {:7.1} ms", t[1]);
    }
}

