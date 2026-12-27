//! Tests of the GPU effects beyond their reference hashes (`golden`): the GPU-only ones (`only`) by
//! what they must do, and the two that also have a CPU kernel for the settings the GPU does not
//! do (ordered dither, pixel sort) against it, so changing a setting never changes the look.

use super::*;
use crate::Value;

/// The shared GPU device, or None (no GPU on this machine: the tests skip).
pub(crate) fn device_ready() -> bool {
    gpu::wait_until_ready();
    let ready = gpu::shared_context().is_some_and(|c| pipelines(&c).is_some());
    if !ready {
        inku_diag::skip_test("no GPU effects on this machine");
    }
    ready
}

/// A test picture: smooth colour ramps, hard edges, and every kind of alpha (0, 255 and in
/// between), premultiplied.
pub(super) fn picture(w: usize, h: usize) -> Vec<u32> {
    let mut px = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            let n = crate::tests_hash(x as u32, y as u32);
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

pub(super) fn params(kind: EffectKind, set: &[(&'static str, Value)]) -> Params {
    let mut p = Params::defaults(kind.params());
    for &(key, value) in set {
        p.set(key, value);
    }
    p
}

/// GPU and CPU results are the same pixels (both are integer work).
fn agree(kind: EffectKind, p: &Params) {
    let (w, h) = (701, 503); // (odd sizes: rows that do not fill a workgroup)
    let px = picture(w, h);
    let Ok(gpu) = try_run(kind, p, w, h, px.clone()) else { panic!("{kind:?}: the GPU path declined") };
    let Ok(cpu) = kind.run_cpu(p, w, h, px) else { panic!("{kind:?}: no CPU kernel") };
    let differing = gpu.iter().zip(&cpu).filter(|(g, c)| g != c).count();
    assert_eq!(differing, 0, "{kind:?}: {differing} pixels differ between the GPU and the CPU");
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
fn a_centre_off_the_canvas_counts_from_where_it_is() {
    if !device_ready() {
        return;
    }
    let (w, h) = (301, 203);
    let mut tried = 0;
    for kind in EffectKind::ALL {
        let Some(def) = kind.params().iter().find(|d| d.key == "cx") else { continue };
        for &option in def.when.map_or(&[0][..], |(_, options)| options) {
            let out = |at: f64| {
                let mut p = params(kind, &[("cx", Value::Num(at)), ("cy", Value::Num(at)), ("radius", Value::Num(40.0))]);
                if let Some((key, _)) = def.when {
                    p.set(key, Value::Index(option));
                }
                gpu_only(kind, &p, w, h, picture(w, h))
            };
            assert!(out(-60.0) != out(0.0), "{kind:?}, option {option}: before the canvas");
            assert!(out(160.0) != out(100.0), "{kind:?}, option {option}: past it");
            tried += 1;
        }
    }
    assert!(tried >= 15, "only {tried} effects have a centre");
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
fn pixel_sort_matches_its_cpu_kernel() {
    if !device_ready() {
        return;
    }
    let s = |set: &[(&'static str, Value)]| params(EffectKind::PixelSort, set);
    // (Exact: the pixels only move.)
    for by in 0..7 {
        agree(EffectKind::PixelSort, &s(&[("by", Value::Index(by)), ("direction", Value::Num(11.0))]));
    }
    for mode in 0..4 {
        agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(mode)), ("direction", Value::Num(33.0)), ("order", Value::Index(1))]));
    }
    agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(1)), ("invert", Value::Flag(true)), ("direction", Value::Num(260.0))]));
    agree(EffectKind::PixelSort, &s(&[("length", Value::Num(40.0)), ("skip_clear", Value::Flag(false)), ("direction", Value::Num(181.0))]));
    // (Straight along rows or columns: the CPU's, which is faster there.)
    for direction in [0.0, 90.0, 180.0, 270.0] {
        assert!(try_run(EffectKind::PixelSort, &s(&[("direction", Value::Num(direction))]), 701, 503, picture(701, 503)).is_err());
    }
    agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(3)), ("length", Value::Num(17.0)), ("direction", Value::Num(123.0)), ("seed", Value::Num(55.0))]));
}

#[test]
fn ordered_dither_matches_its_cpu_kernel() {
    if !device_ready() {
        return;
    }
    let d = |set: &[(&'static str, Value)]| params(EffectKind::Dither, set);
    for method in [8usize, 10, 11] {
        for palette in 0..5 {
            agree(EffectKind::Dither, &d(&[("method", Value::Index(method)), ("palette", Value::Index(palette))]));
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
        );
        agree(EffectKind::Dither, &d(&[("method", Value::Index(method)), ("tones", Value::Num(6.0)), ("dark", Value::Colour([30, 10, 80])), ("bayer", Value::Index(3))]));
    }
    // (Halftone, error diffusion, big pixels and dithered transparency stay on the CPU.)
    for set in [&[("method", Value::Index(9))][..], &[("method", Value::Index(0))], &[("method", Value::Index(8)), ("pixel", Value::Num(3.0))]] {
        assert!(try_run(EffectKind::Dither, &d(set), 701, 503, picture(701, 503)).is_err());
    }
}

/// Times the GPU path at 4096 x 4096 (median of 5 each):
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
    for (kind, p) in cases.into_iter().chain(only) {
        // (A copy of the input from the pool, the output handed back, as the effect bar does.)
        let gpu = median(&mut || crate::recycle(try_run(kind, &p, w, h, crate::pooled_copy(&px)).expect("GPU path")));
        eprintln!("{kind:?} {:?}: GPU {gpu:6.1} ms", p.get(kind.params()[0].key));
    }
}

#[test]
#[ignore]
fn cpu_kernel_timings() {
    let (w, h) = (4096, 4096);
    let px = picture(w, h);
    let cases: Vec<(&str, EffectKind, Params)> = vec![
        ("dither bayer", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8))])),
        ("dither bayer pico", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8)), ("palette", Value::Index(4))])),
        ("dither halftone", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(9))])),
        ("dither white", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(10))])),
        ("dither floyd", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(0))])),
        ("pixel sort", EffectKind::PixelSort, params(EffectKind::PixelSort, &[])),
        ("pixel sort 33deg", EffectKind::PixelSort, params(EffectKind::PixelSort, &[("direction", Value::Num(33.0))])),
        ("pixel sort hue", EffectKind::PixelSort, params(EffectKind::PixelSort, &[("by", Value::Index(1))])),
    ];
    for (name, kind, p) in cases {
        let mut t: Vec<f64> = (0..3)
            .map(|_| {
                let input = crate::pooled_copy(&px);
                let s = std::time::Instant::now();
                let out = kind.run_cpu(&p, w, h, input).expect("a CPU kernel");
                let ms = s.elapsed().as_secs_f64() * 1000.0;
                crate::recycle(out);
                ms
            })
            .collect();
        t.sort_by(f64::total_cmp);
        eprintln!("{name:<18} CPU {:7.1} ms", t[1]);
    }
}

