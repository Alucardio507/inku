//! The layer effects' reference: what the GPU drew, kept as one hash per case in
//! `testdata/fx_golden.tsv` (no pictures). Every effect that runs on the GPU, in its main
//! settings, over the test picture (`tests::picture`), at 701 x 503 (odd sizes: rows that do not
//! fill a workgroup) unless the size is the point of the case. (Ordered dither and pixel sort
//! also have a CPU kernel, for the settings the GPU does not do: `tests` checks them against it.)
//!
//!   * On the device that recorded the hashes (named in the .tsv) every case must match: a
//!     refactor that changes one pixel fails, naming the case.
//!   * On another device only the integer cases must (pixels only move or are picked:
//!     gravity, ASCII, erosion, fixed palettes); drivers round floats a little
//!     differently, so the float cases are skipped there.
//!   * After an intended change: `INKU_BLESS=1 cargo test gpu_fx::golden` re-records.

use super::tests::{device_ready, params, picture};
use super::*;
use crate::Value;

const SIZE: (usize, usize) = (701, 503);
const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/fx_golden.tsv");

/// A case: effect, settings, whether it is integer work (the same on every device), and a size
/// when it is the point of the case.
struct Spec {
    kind: EffectKind,
    set: Vec<(&'static str, Value)>,
    exact: bool,
    size: Option<(usize, usize)>,
}

fn exact(kind: EffectKind, set: &[(&'static str, Value)]) -> Spec {
    Spec { kind, set: set.to_vec(), exact: true, size: None }
}

fn float(kind: EffectKind, set: &[(&'static str, Value)]) -> Spec {
    Spec { kind, set: set.to_vec(), exact: false, size: None }
}

fn specs() -> Vec<Spec> {
    use EffectKind as E;
    use Value::{Colour, Flag, Index as I, Num as N};
    let mut v = vec![
        // Pointwise colour.
        float(E::Invert, &[("amount", N(63.0))]),
        float(E::Brightness, &[("brightness", N(12.0)), ("contrast", N(30.0)), ("gamma", N(1.4))]),
        float(E::Posterise, &[("levels", N(5.0))]),
        float(E::Threshold, &[("softness", N(20.0))]),
        exact(E::AlphaThreshold, &[]),
        exact(E::AlphaThreshold, &[("remove", I(1)), ("level", N(70.0)), ("solid", Flag(true))]),
        float(E::Vignette, &[]),
        float(E::Vignette, &[("colour", Colour([200, 40, 90])), ("softness", N(0.0)), ("size", N(35.0))]),
        float(E::Vignette, &[("cx", N(15.0)), ("cy", N(80.0))]),
        float(E::Noise, &[]),
        float(E::Noise, &[("mono", Flag(false)), ("size", N(3.0)), ("seed", N(417.0)), ("amount", N(80.0))]),
        // Adaptive palette colours are fractions: a near tie may go the other way for the odd pixel.
        float(E::Palette, &[("count", N(12.0)), ("dither", N(30.0))]),
        // Neighbourhoods.
        float(E::Sharpen, &[]),
        float(E::Sharpen, &[("amount", N(250.0)), ("radius", N(6.0))]),
        float(E::Glow, &[]),
        float(E::Glow, &[("radius", N(40.0)), ("threshold", N(20.0)), ("intensity", N(180.0))]),
        float(E::Emboss, &[]),
        float(E::Emboss, &[("light", N(20.0)), ("depth", N(13.0)), ("colours", I(1))]),
        float(E::NormalMap, &[]),
        float(E::NormalMap, &[("smooth", N(4.0)), ("source", I(4)), ("invert", Flag(true)), ("flip", Flag(true))]),
        float(E::LineArt, &[]),
        float(E::LineArt, &[("smooth", N(0.0)), ("thickness", N(3.0)), ("clear", Flag(true))]),
        float(E::LineArt, &[("method", I(1)), ("ink", Colour([20, 40, 160]))]),
        // Sampling.
        float(E::Blur, &[("technique", I(3)), ("angle", N(33.0)), ("radius", N(9.0))]),
        float(E::Blur, &[("technique", I(4))]),
        float(E::Blur, &[("technique", I(4)), ("shape", I(1)), ("boost", N(80.0))]),
        float(E::Blur, &[("technique", I(5)), ("radius", N(40.0))]),
        float(E::Blur, &[("technique", I(6)), ("radius", N(40.0)), ("cx", N(30.0))]),
        float(E::RgbShift, &[("angle", N(20.0))]),
        float(E::RgbShift, &[("mode", I(1)), ("amount", N(25.0))]),
        float(E::RgbShift, &[("mode", I(1)), ("amount", N(25.0)), ("cx", N(20.0)), ("cy", N(75.0))]),
        // The partial strength mixes in floats.
        float(E::Erosion, &[("strength", N(45.0))]),
        exact(E::Ascii, &[("edges", I(1)), ("ink", I(1)), ("background", I(2)), ("size", N(7.0)), ("bold", Flag(true))]),
        exact(E::Ascii, &[("edges", I(2)), ("ink", I(2)), ("background", I(1)), ("dense", I(1)), ("height", N(235.0))]),
        exact(E::Ascii, &[("size", N(64.0)), ("contrast", N(250.0)), ("brightness", N(-30.0))]),
        exact(E::Gravity, &[("empty", I(1)), ("tolerance", N(35.0)), ("direction", N(201.0))]),
        exact(E::Gravity, &[("empty", I(2)), ("threshold", N(40.0))]),
        exact(E::Gravity, &[("empty", I(3)), ("threshold", N(60.0)), ("direction", N(45.0))]),
    ];
    // Box 150: wider than the row tile, through the sliding-window kernel.
    for (technique, radius) in [(0, 3.0), (0, 11.5), (1, 6.0), (2, 9.0), (1, 150.0)] {
        v.push(float(E::Blur, &[("technique", I(technique)), ("radius", N(radius))]));
    }
    // Every size goes to the GPU: a side shorter than a row tile or a segment (once a panic).
    for size in [(1, 1), (7, 3), (300, 20), (20, 300)] {
        for (technique, radius) in [(0, 3.0), (1, 150.0)] {
            v.push(Spec { size: Some(size), ..float(E::Blur, &[("technique", I(technique)), ("radius", N(radius))]) });
        }
        v.push(Spec { size: Some(size), ..float(E::Invert, &[]) });
    }
    for kind in 0..4 {
        v.push(float(E::Distort, &[("kind", I(kind)), ("angle", N(25.0))]));
    }
    // The maths effects, and none of them minds a picture of one pixel.
    for (_, kind, set) in super::gallery::cases() {
        v.push(float(kind, &set));
        v.push(Spec { size: Some((1, 1)), ..float(kind, &set) });
    }
    // Fixed palettes with whole-number colours: the distances are exact.
    for (palette, dither) in [(1, 0.0), (3, 40.0), (6, 100.0), (7, 0.0)] {
        v.push(exact(E::Palette, &[("palette", I(palette)), ("dither", N(dither))]));
    }
    for charset in 0..5 {
        v.push(exact(E::Ascii, &[("charset", I(charset))]));
    }
    for object in 0..3 {
        for operation in 0..4 {
            v.push(exact(E::Erosion, &[("object", I(object)), ("operation", I(operation))]));
        }
    }
    for shape in 0..5 {
        v.push(exact(E::Erosion, &[("shape", I(shape)), ("radius", N(4.0)), ("roughness", N(30.0))]));
    }
    for direction in [270.0, 0.0, 90.0, 180.0, 67.0, 134.0, 333.0] {
        v.push(exact(E::Gravity, &[("direction", N(direction)), ("amount", N(53.0)), ("variation", N(40.0))]));
    }
    v
}

/// A case's name: the effect, its settings and (when not the usual) its size.
fn name(s: &Spec, (w, h): (usize, usize)) -> String {
    let value = |v: &Value| match v {
        Value::Num(n) => format!("{n}"),
        Value::Index(i) => format!("#{i}"),
        Value::Flag(f) => format!("{f}"),
        Value::Colour([r, g, b]) => format!("{r:02x}{g:02x}{b:02x}"),
    };
    let mut n = format!("{:?}", s.kind);
    for (key, v) in &s.set {
        n.push_str(&format!(" {key}={}", value(v)));
    }
    if s.size.is_some() {
        n.push_str(&format!(" {w}x{h}"));
    }
    n
}

/// FNV-1a over the pixels' bytes, in row order.
fn hash(px: &[u32]) -> u64 {
    px.iter().flat_map(|p| p.to_ne_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

#[test]
fn golden_hashes_are_unchanged() {
    if !device_ready() {
        return;
    }
    let device = gpu::shared_context().map(|c| c.adapter.clone()).unwrap_or_default();
    // (name, hash, exact)
    let got: Vec<(String, String, bool)> = specs()
        .iter()
        .map(|s| {
            let (w, h) = s.size.unwrap_or(SIZE);
            let name = name(s, (w, h));
            let p = params(s.kind, &s.set);
            let Ok(px) = try_run(s.kind, &p, w, h, picture(w, h)) else { panic!("{name}: the GPU path declined") };
            (name, format!("{:016x}", hash(&px)), s.exact)
        })
        .collect();
    let mut names = std::collections::HashSet::new();
    for (name, ..) in &got {
        assert!(names.insert(name.as_str()), "two cases are named {name}");
    }
    if std::env::var_os("INKU_BLESS").is_some_and(|v| v != "0") {
        let mut tsv = format!("# Layer effect hashes (see src/gpu_fx/golden.rs), recorded on: {device}\n# Re-record: INKU_BLESS=1 cargo test gpu_fx::golden\n");
        for (name, hash, exact) in &got {
            tsv.push_str(&format!("{name}\t{hash}\t{}\n", if *exact { "exact" } else { "float" }));
        }
        std::fs::write(GOLDEN, tsv).unwrap();
        return;
    }
    let text = std::fs::read_to_string(GOLDEN).expect("testdata/fx_golden.tsv missing: record it with INKU_BLESS=1");
    let recorded_on = text.lines().next().and_then(|l| l.split_once("recorded on: ")).map(|(_, d)| d.trim().to_string()).unwrap_or_default();
    let same_device = recorded_on == device;
    let want: std::collections::HashMap<&str, &str> =
        text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).filter_map(|l| l.split('\t').next().zip(l.split('\t').nth(1))).collect();
    let mut bad = Vec::new();
    let mut skipped = 0;
    for (name, hash, exact) in &got {
        match want.get(name.as_str()) {
            None => bad.push(format!("  {name}: not recorded")),
            Some(w) if w == hash => {}
            Some(_) if !same_device && !exact => skipped += 1,
            Some(w) => bad.push(format!("  {name}: hash {hash}, recorded {w}")),
        }
    }
    for name in want.keys() {
        if !got.iter().any(|(n, ..)| n == name) {
            bad.push(format!("  {name}: recorded but no longer a case"));
        }
    }
    if skipped > 0 {
        eprintln!("gpu_fx::golden: {skipped} float cases differ on this device ({device:?}; recorded on {recorded_on:?}): not checked here");
    }
    assert!(bad.is_empty(), "layer effect pictures changed (to accept: INKU_BLESS=1 cargo test gpu_fx::golden):\n{}", bad.join("\n"));
}

/// Every case run from a device buffer (`run_on_device`, the canvas's previews) gives the very
/// pixels the run from the CPU does (on the same device: the same passes). Only the effects
/// planned from the pixels on the CPU decline (an adaptive palette; auto levels, not a case).
#[test]
fn a_device_input_gives_the_same_pixels() {
    if !device_ready() {
        return;
    }
    let Some(context) = gpu::shared_context() else { return };
    let device = &context.device;
    let mut declined = Vec::new();
    for s in specs() {
        let (w, h) = s.size.unwrap_or(SIZE);
        let name = name(&s, (w, h));
        let p = params(s.kind, &s.set);
        let px = picture(w, h);
        let bytes = (w * h * 4) as u64;
        let input = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test input"),
            size: bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        context.queue.write_buffer(&input, 0, bytemuck::cast_slice(&px));
        let Some(result) = run_on_device(s.kind, &p, w, h, &input) else {
            declined.push(name);
            continue;
        };
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test readback"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&result, 0, &readback, 0, bytes);
        context.submit("test", [encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        assert!(context.wait(None, None));
        let on_device: Vec<u32> = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
        // (The input is left as it was.)
        let Ok(from_cpu) = try_run(s.kind, &p, w, h, px) else { panic!("{name}: the GPU path declined") };
        assert!(on_device == from_cpu, "{name}: the device input gives other pixels");
    }
    assert_eq!(declined, ["Palette count=12 dither=30"], "only the adaptive palette is planned from the pixels");
}
