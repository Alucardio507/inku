//! Tests of the GPU-only colour effects (`colour.wgsl`) and Pixelate (`pixel_*.wgsl`), by what
//! they must do: they have no CPU twin to compare with.

use super::tests::{device_ready, gpu_only, params, picture, worst_difference};
use super::*;
use crate::effects::{Value, oklab_u8};

fn opaque(r: u8, g: u8, b: u8) -> u32 {
    u32::from_ne_bytes([r, g, b, 255])
}

fn rgb(v: u32) -> [u8; 3] {
    let b = v.to_ne_bytes();
    [b[0], b[1], b[2]]
}

/// A row of vivid and dull opaque colours, a few greys, and some see-through pixels.
fn swatches() -> Vec<u32> {
    let mut px = Vec::new();
    for h in 0..24 {
        let c = crate::color_math::oklch_to_rgb(0.65, 0.12, h as f64 / 24.0);
        px.push(opaque(c.0, c.1, c.2));
        let c = crate::color_math::oklch_to_rgb(0.45, 0.05, h as f64 / 24.0);
        px.push(opaque(c.0, c.1, c.2));
    }
    for g in [0u8, 40, 128, 200, 255] {
        px.push(opaque(g, g, g));
    }
    px.push(u32::from_ne_bytes([60, 20, 10, 128]));
    px.push(0);
    px
}

/// The other tests skip without a device, and a shader that fails to build makes it look as if
/// there were none: with a device, every effect pipeline must build.
#[test]
fn the_effect_shaders_build_wherever_there_is_a_device() {
    gpu::initialize_async();
    let started = std::time::Instant::now();
    while !gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if let Some(context) = gpu::shared_context() {
        assert!(pipelines(&context).is_some(), "an effect shader failed to build (see the [inku] warning)");
    }
}

#[test]
fn neutral_settings_leave_the_layer_as_it_was() {
    if !device_ready() {
        return;
    }
    let (w, h) = (97, 61);
    let px = picture(w, h);
    let cases = [
        (EffectKind::HueSat, params(EffectKind::HueSat, &[])),
        (EffectKind::HueSat, params(EffectKind::HueSat, &[("model", Value::Index(1))])),
        (EffectKind::Selective, params(EffectKind::Selective, &[])),
        (EffectKind::Balance, params(EffectKind::Balance, &[])),
        (EffectKind::Levels, params(EffectKind::Levels, &[])),
        (EffectKind::Levels, params(EffectKind::Levels, &[("channel", Value::Index(1))])),
        (EffectKind::Levels, params(EffectKind::Levels, &[("channel", Value::Index(3))])),
        (EffectKind::Mono, params(EffectKind::Mono, &[("amount", Value::Num(0.0))])),
        (EffectKind::GradientMap, params(EffectKind::GradientMap, &[("amount", Value::Num(0.0))])),
    ];
    for (kind, p) in cases {
        let out = gpu_only(kind, &p, w, h, px.clone());
        assert!(worst_difference(&out, &px) <= 1, "{kind:?} {:?}: {}", p.get(kind.params()[0].key), worst_difference(&out, &px));
    }
}

#[test]
fn a_perceptual_hue_turn_keeps_lightness_and_classic_does_not() {
    if !device_ready() {
        return;
    }
    let px = swatches();
    let n = px.len();
    let turned = |model: usize| gpu_only(EffectKind::HueSat, &params(EffectKind::HueSat, &[("model", Value::Index(model)), ("hue", Value::Num(120.0))]), n, 1, px.clone());
    let lightness_drift = |out: &[u32]| {
        px.iter().zip(out).filter(|(a, _)| a.to_ne_bytes()[3] == 255).map(|(a, b)| (oklab_u8(rgb(*a))[0] - oklab_u8(rgb(*b))[0]).abs()).fold(0f32, f32::max)
    };
    let perceptual = turned(0);
    assert!(lightness_drift(&perceptual) < 0.01, "OKLCH drift {}", lightness_drift(&perceptual));
    assert!(lightness_drift(&turned(1)) > 0.05, "HSL keeps lightness? {}", lightness_drift(&turned(1)));
    // The hues did turn (by about 120°).
    let hue = |v: u32| oklab_u8(rgb(v))[2].atan2(oklab_u8(rgb(v))[1]);
    let turn = (hue(perceptual[0]) - hue(px[0])).to_degrees().rem_euclid(360.0);
    assert!((turn - 120.0).abs() < 4.0, "turned by {turn}");
    // See-through pixels keep their opacity; clear ones stay clear.
    assert_eq!(perceptual[n - 2].to_ne_bytes()[3], 128);
    assert_eq!(perceptual[n - 1], 0);
}

#[test]
fn more_saturation_never_shifts_the_hue() {
    if !device_ready() {
        return;
    }
    let px = swatches();
    let n = px.len();
    let out = gpu_only(EffectKind::HueSat, &params(EffectKind::HueSat, &[("saturation", Value::Num(100.0)), ("vibrance", Value::Num(100.0))]), n, 1, px.clone());
    for (a, b) in px.iter().zip(&out).take(48) {
        let (p, q) = (oklab_u8(rgb(*a)), oklab_u8(rgb(*b)));
        let d = (q[2].atan2(q[1]) - p[2].atan2(p[1])).to_degrees();
        let d = (d + 180.0).rem_euclid(360.0) - 180.0;
        assert!(d.abs() < 5.0, "{:?} -> {:?}: hue moved {d}°", rgb(*a), rgb(*b));
        assert!(q[1].hypot(q[2]) >= p[1].hypot(p[2]) - 0.004, "{:?} lost chroma", rgb(*a));
    }
}

#[test]
fn colourise_gives_every_pixel_one_hue() {
    if !device_ready() {
        return;
    }
    let px = swatches();
    let n = px.len();
    let out = gpu_only(EffectKind::HueSat, &params(EffectKind::HueSat, &[("model", Value::Index(2)), ("tint", Value::Colour([40, 90, 220]))]), n, 1, px.clone());
    let target = crate::effects::hue_of([40, 90, 220]);
    for v in out.iter().take(48) {
        let q = oklab_u8(rgb(*v));
        if q[1].hypot(q[2]) > 0.03 {
            let d = (q[2].atan2(q[1]) - target).to_degrees();
            assert!(((d + 180.0).rem_euclid(360.0) - 180.0).abs() < 8.0, "{:?}", rgb(*v));
        }
    }
}

#[test]
fn selective_colour_changes_only_its_colour() {
    if !device_ready() {
        return;
    }
    let red = opaque(220, 40, 40);
    let blue = opaque(40, 70, 220);
    let px = vec![red, blue, opaque(128, 128, 128)];
    let p = params(EffectKind::Selective, &[("target", Value::Colour([230, 30, 30])), ("hue", Value::Num(90.0))]);
    let out = gpu_only(EffectKind::Selective, &p, 3, 1, px.clone());
    assert!(worst_difference(&out[..1], &px[..1]) > 30, "red was not changed: {:?}", rgb(out[0]));
    assert!(worst_difference(&out[1..], &px[1..]) <= 1, "blue or grey changed: {:?}", &out[1..]);
    // The rest turned grey: blue loses its colour, red keeps it.
    let p = params(EffectKind::Selective, &[("target", Value::Colour([230, 30, 30])), ("rest", Value::Index(1))]);
    let out = gpu_only(EffectKind::Selective, &p, 3, 1, px.clone());
    let [r, g, b] = rgb(out[1]);
    assert!(r.abs_diff(g) <= 2 && g.abs_diff(b) <= 2, "blue is not grey: {:?}", rgb(out[1]));
    assert!(worst_difference(&out[..1], &px[..1]) <= 1);
    // The selection shown: white where picked, black elsewhere.
    let out = gpu_only(EffectKind::Selective, &params(EffectKind::Selective, &[("mask", Value::Flag(true))]), 3, 1, px);
    assert_eq!(rgb(out[0]), [255; 3]);
    assert_eq!(rgb(out[1]), [0; 3]);
}

#[test]
fn colour_balance_warms_and_tints_by_tone() {
    if !device_ready() {
        return;
    }
    let px = vec![opaque(128, 128, 128), opaque(30, 30, 30), opaque(235, 235, 235)];
    let warm = gpu_only(EffectKind::Balance, &params(EffectKind::Balance, &[("temperature", Value::Num(80.0))]), 3, 1, px.clone());
    let [r, _, b] = rgb(warm[0]);
    assert!(r > b + 10, "not warmer: {:?}", rgb(warm[0]));
    let cool = gpu_only(EffectKind::Balance, &params(EffectKind::Balance, &[("temperature", Value::Num(-80.0))]), 3, 1, px.clone());
    let [r, _, b] = rgb(cool[0]);
    assert!(b > r + 10, "not cooler: {:?}", rgb(cool[0]));
    // Blue shadows: the dark grey turns blue, the light one hardly moves.
    let p = params(EffectKind::Balance, &[("shadows", Value::Colour([30, 60, 230]))]);
    let out = gpu_only(EffectKind::Balance, &p, 3, 1, px.clone());
    let [r, _, b] = rgb(out[1]);
    assert!(b > r + 8, "shadows not blue: {:?}", rgb(out[1]));
    assert!(worst_difference(&out[2..], &px[2..]) <= 3, "highlights moved: {:?}", rgb(out[2]));
}

#[test]
fn levels_set_and_find_the_black_and_white_points() {
    if !device_ready() {
        return;
    }
    let px: Vec<u32> = (0..=64).map(|i| opaque(64 + i * 2, 64 + i * 2, 64 + i * 2)).collect();
    let n = px.len();
    for channel in [0, 1] {
        let auto = params(EffectKind::Levels, &[("channel", Value::Index(channel)), ("range", Value::Index(1)), ("clip", Value::Num(0.0))]);
        let out = gpu_only(EffectKind::Levels, &auto, n, 1, px.clone());
        assert!(rgb(out[0])[0] <= 2 && rgb(out[n - 1])[0] >= 253, "channel {channel}: {:?} .. {:?}", rgb(out[0]), rgb(out[n - 1]));
    }
    // Output black lifts the darks; a single channel leaves the others.
    let black = vec![opaque(0, 0, 0)];
    let out = gpu_only(EffectKind::Levels, &params(EffectKind::Levels, &[("channel", Value::Index(1)), ("out_black", Value::Num(20.0))]), 1, 1, black.clone());
    assert_eq!(rgb(out[0]), [51; 3]);
    let out = gpu_only(EffectKind::Levels, &params(EffectKind::Levels, &[("channel", Value::Index(2)), ("out_black", Value::Num(20.0))]), 1, 1, black);
    assert_eq!(rgb(out[0]), [51, 0, 0]);
}

#[test]
fn a_gradient_map_runs_from_darks_to_lights() {
    if !device_ready() {
        return;
    }
    let (dark, light) = ([20, 30, 90], [250, 220, 120]);
    let px = vec![opaque(0, 0, 0), opaque(255, 255, 255)];
    for space in 0..3 {
        for middle in 0..4 {
            let p = params(
                EffectKind::GradientMap,
                &[("shadows", Value::Colour(dark)), ("lights", Value::Colour(light)), ("space", Value::Index(space)), ("middle", Value::Index(middle))],
            );
            let out = gpu_only(EffectKind::GradientMap, &p, 2, 1, px.clone());
            assert!(worst_difference(&out, &[opaque(dark[0], dark[1], dark[2]), opaque(light[0], light[1], light[2])]) <= 2, "space {space}, {middle} between: {:?}", out.iter().map(|&v| rgb(v)).collect::<Vec<_>>());
            let mut p = p;
            p.set("reverse", Value::Flag(true));
            let out = gpu_only(EffectKind::GradientMap, &p, 2, 1, px.clone());
            assert!(worst_difference(&out, &[opaque(light[0], light[1], light[2]), opaque(dark[0], dark[1], dark[2])]) <= 2, "reversed");
        }
    }
}

#[test]
fn black_and_white_is_grey_and_its_filters_lighten_their_hue() {
    if !device_ready() {
        return;
    }
    let px = swatches();
    let n = px.len();
    let out = gpu_only(EffectKind::Mono, &params(EffectKind::Mono, &[]), n, 1, px.clone());
    for v in &out[..n - 1] {
        let [r, g, b] = rgb(*v);
        assert!(r.abs_diff(g) <= 1 && g.abs_diff(b) <= 1, "not grey: {:?}", [r, g, b]);
    }
    let red = vec![opaque(220, 40, 40)];
    let lit = gpu_only(EffectKind::Mono, &params(EffectKind::Mono, &[("reds", Value::Num(100.0))]), 1, 1, red.clone());
    let dim = gpu_only(EffectKind::Mono, &params(EffectKind::Mono, &[("reds", Value::Num(-100.0))]), 1, 1, red);
    assert!(rgb(lit[0])[0] > rgb(dim[0])[0] + 60, "{:?} vs {:?}", rgb(lit[0]), rgb(dim[0]));
}

#[test]
fn pixelate_averages_cells_in_linear_light() {
    if !device_ready() {
        return;
    }
    // A fine black and white checker: each 4 x 4 cell averages to the grey of half the light.
    let (w, h) = (64, 48);
    let px: Vec<u32> = (0..w * h).map(|i| if (i % w + i / w) % 2 == 0 { opaque(0, 0, 0) } else { opaque(255, 255, 255) }).collect();
    let out = gpu_only(EffectKind::Pixelate, &params(EffectKind::Pixelate, &[("size", Value::Num(4.0))]), w, h, px.clone());
    let grey = (crate::color_math::linear_to_srgb_f32(0.5) * 255.0).round() as u8;
    for v in &out {
        let [r, g, b] = rgb(*v);
        assert!(r.abs_diff(grey) <= 1 && r == g && g == b, "{:?}, wanted {grey}", [r, g, b]);
    }
    // The centre pixel instead: every 4 x 4 block (the grid is centred) is one of its pixels.
    let p = params(EffectKind::Pixelate, &[("size", Value::Num(4.0)), ("mode", Value::Index(1))]);
    let pic = picture(w, h);
    let out = gpu_only(EffectKind::Pixelate, &p, w, h, pic.clone());
    for by in 0..h / 4 {
        for bx in 0..w / 4 {
            let first = out[by * 4 * w + bx * 4];
            let block: Vec<u32> = (0..16).map(|k| out[(by * 4 + k / 4) * w + bx * 4 + k % 4]).collect();
            assert!(block.iter().all(|&v| v == first), "block {bx}, {by}");
            assert!((0..16).any(|k| pic[(by * 4 + k / 4) * w + bx * 4 + k % 4] == first), "block {bx}, {by} took a pixel from elsewhere");
        }
    }
}

#[test]
fn every_pixelate_shape_keeps_a_flat_colour_and_dots_leave_gaps() {
    if !device_ready() {
        return;
    }
    let (w, h) = (90, 70);
    let flat = vec![opaque(200, 120, 40); w * h];
    for shape in 0..4 {
        let p = params(EffectKind::Pixelate, &[("shape", Value::Index(shape)), ("size", Value::Num(9.0)), ("angle", Value::Num(30.0))]);
        let out = gpu_only(EffectKind::Pixelate, &p, w, h, flat.clone());
        assert!(worst_difference(&out, &flat) <= 1, "shape {shape}");
        let pic = picture(w, h);
        assert_ne!(gpu_only(EffectKind::Pixelate, &p, w, h, pic.clone()), pic, "shape {shape} changed nothing");
    }
    // Dots on a clear background: the corners of each cell are clear.
    let p = params(EffectKind::Pixelate, &[("shape", Value::Index(4)), ("size", Value::Num(10.0)), ("dot", Value::Num(80.0))]);
    let out = gpu_only(EffectKind::Pixelate, &p, w, h, flat.clone());
    let clear = out.iter().filter(|&&v| v == 0).count();
    assert!(clear > w * h / 5 && clear < w * h / 2, "{clear} clear pixels");
    // Gaps filled with a colour.
    let p = params(EffectKind::Pixelate, &[("size", Value::Num(10.0)), ("gap", Value::Num(30.0)), ("behind", Value::Index(2)), ("gap_colour", Value::Colour([0, 0, 255]))]);
    let out = gpu_only(EffectKind::Pixelate, &p, w, h, flat);
    assert!(out.contains(&opaque(0, 0, 255)) && out.contains(&opaque(200, 120, 40)));
}
