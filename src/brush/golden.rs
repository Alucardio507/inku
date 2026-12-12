//! Brush reference pictures: the safety net for reworking the brush engines (tests only).
//!
//! Every case paints the same two strokes (a wavy pressure ramp and a coarsely sampled diagonal that
//! crosses it) over the same test picture (colour bands, thin lines, a translucent block and bare
//! paper), with one brush: pen, eraser and Blend in their main configurations. Only the public
//! `Stroke` API is used, so the cases survive any reshuffle of the engines behind it.
//!
//!   * `golden_pictures_are_unchanged`: the CPU reference, hashed and compared with
//!     `testdata/brush_golden.tsv`. Exact: a refactor that changes one pixel fails, naming the case.
//!     A change that is meant to change pictures is re-recorded with
//!     `INKU_BLESS=1 cargo test brush::golden` (review the PNGs first, see below).
//!   * `gpu_matches_the_cpu_reference`: each case on the GPU engines too (skipped without a device),
//!     compared with the CPU with a tolerance per case. Prints a table of the differences.
//!   * `INKU_GOLDEN_PNG=dir`: both tests also write each picture (`<case>.cpu.png`, `<case>.gpu.png`)
//!     there, to look at.

use super::dynamics::{Curve, Input, Inputs, Points, Sensor};
use super::mix::MixSpace;
use crate::blend::{AlphaLock, BlendMode};
use crate::doc::Doc;
use crate::raster::IRect;
use super::{force_gpu_for_tests, Stroke};
use crate::tool::{default_settings, pixel, Tool};
use super::preset::{BrushDirection, BrushPreset, Grain, SmudgeKind, Wet};
use super::texture::TipShape;

const W: i32 = 320;
const H: i32 = 200;
const GOLDEN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/brush_golden.tsv");

struct Case {
    name: &'static str,
    tool: Tool,
    opts: BrushPreset,
    /// The brush's default (mouse) width in px; pressure moves it over the tool's range around it.
    width: f64,
    opacity: f64,
    /// Largest per-channel difference the GPU may show against the CPU, and the largest mean.
    gpu_worst: i32,
    gpu_mean: f64,
}

fn cases() -> Vec<Case> {
    let pen = BrushPreset::default();
    let round = pen.with(|o| o.tip.roundness = 1.0);
    let blend = default_settings()[Tool::Blend.index()].brush;
    // Pressure times a 60 px taper-in, and a drawn S-curve.
    let taper = Inputs::new(&[
        Input { sensor: Sensor::Pressure, curve: Curve::Default },
        Input { sensor: Sensor::Distance { span: 60.0 }, curve: Curve::Linear },
    ]);
    let s_curve = Inputs::new(&[Input {
        sensor: Sensor::Pressure,
        curve: Curve::Points(Points::new(&[(0.0, 0.0), (0.35, 0.1), (0.65, 0.9), (1.0, 1.0)])),
    }]);
    // The footprint turning as the stroke goes: a quarter turn per 100 px, one full turn at most.
    let turning = Inputs::new(&[Input { sensor: Sensor::Distance { span: 400.0 }, curve: Curve::Linear }]);
    let c = |name, tool, opts, width, opacity| Case { name, tool, opts, width, opacity, gpu_worst: 3, gpu_mean: 0.05 };
    // The GPU Blend engine rounds after every stamp and uses exact transcendentals where the CPU
    // uses tables (the Paint space's logarithm most of all): a few levels apart, never more.
    let b = |name, opts, width| Case { name, tool: Tool::Blend, opts, width, opacity: 0.7, gpu_worst: 20, gpu_mean: 0.05 };
    // The pen with wet ink is drawn by the same engine (and held to the same tolerance).
    let w = |name, opts| Case { name, tool: Tool::Pen, opts, width: 24.0, opacity: 1.0, gpu_worst: 20, gpu_mean: 0.05 };
    let wet = round.with(|o| {
        o.tip.hardness = 0.5;
        o.ink.wet = true;
        o.wet = Wet { kind: SmudgeKind::Smear, length: 0.4, pickup: 0.6, mix_space: MixSpace::Light, colour: 0.35, charge: 1.0, run_out: 0.0, ..Wet::default() };
    });
    vec![
        c("pen-square-s", Tool::Pen, pen, 8.0, 1.0),
        c("pen-square-l", Tool::Pen, pen, 24.0, 1.0),
        c("pen-square-xl", Tool::Pen, pen, 80.0, 0.6),
        c("pen-square-smooth", Tool::Pen, pen.with(|o| o.tip.contour_smoothing = true), 16.0, 1.0),
        c("pen-round-hard-s", Tool::Pen, round, 8.0, 1.0),
        c("pen-round-hard-l", Tool::Pen, round, 24.0, 1.0),
        c("pen-round-hard-xl", Tool::Pen, round, 80.0, 1.0),
        c("pen-round-smooth", Tool::Pen, round.with(|o| o.tip.contour_smoothing = true), 16.0, 1.0),
        c("pen-rounded-soft", Tool::Pen, pen.with(|o| { o.tip.roundness = 0.5; o.tip.hardness = 0.4 }), 16.0, 1.0),
        c("pen-round-soft-flow", Tool::Pen, round.with(|o| { o.tip.hardness = 0.2; o.ink.flow = 0.25 }), 16.0, 1.0),
        c("pen-wide-spacing", Tool::Pen, round.with(|o| o.tip.spacing = 0.6), 14.0, 1.0),
        c("pen-opacity-pressure", Tool::Pen, round.with(|o| { o.tip.hardness = 0.7; o.dynamics.opacity.enabled = true }), 16.0, 0.8),
        c("pen-size-range", Tool::Pen, round.with(|o| o.dynamics.size.range = Some((0.2, 0.6))), 16.0, 1.0),
        c("pen-multiply", Tool::Pen, round.with(|o| { o.tip.hardness = 0.6; o.ink.mode = BlendMode::Multiply }), 16.0, 0.8),
        c("pen-overlay", Tool::Pen, round.with(|o| { o.tip.hardness = 0.6; o.ink.mode = BlendMode::Overlay }), 16.0, 0.8),
        c("pen-color-mode", Tool::Pen, round.with(|o| { o.tip.hardness = 0.6; o.ink.mode = BlendMode::Color }), 16.0, 0.8),
        c("pen-behind", Tool::Pen, round.with(|o| o.ink.mode = BlendMode::Behind), 16.0, 1.0),
        c("pen-lock-alpha", Tool::Pen, round.with(|o| o.ink.alpha_lock = AlphaLock::On), 16.0, 1.0),
        c("pen-reverse-lock", Tool::Pen, round.with(|o| o.ink.alpha_lock = AlphaLock::Inverse), 16.0, 1.0),
        c("pen-direct", Tool::Pen, round.with(|o| { o.tip.hardness = 0.5; o.ink.direct = true }), 16.0, 0.5),
        c("pen-follow", Tool::Pen, pen.with(|o| { o.tip.direction = BrushDirection::Follow; o.tip.hardness = 0.8 }), 16.0, 1.0),
        c("pen-taper-in", Tool::Pen, round.with(|o| o.dynamics.size.inputs = taper), 16.0, 1.0),
        c("pen-curve-opacity", Tool::Pen, round.with(|o| { o.dynamics.opacity.enabled = true; o.dynamics.opacity.inputs = s_curve }), 16.0, 1.0),
        c("pen-flow-pressure", Tool::Pen, round.with(|o| { o.tip.hardness = 0.5; o.ink.flow = 0.6; o.dynamics.flow.enabled = true }), 24.0, 1.0),
        c("pen-chalk", Tool::Pen, pen.with(|o| { o.tip.shape = TipShape::Chalk; o.tip.direction = BrushDirection::Random; o.tip.spacing = 0.25 }), 24.0, 1.0),
        c("pen-bristles", Tool::Pen, pen.with(|o| { o.tip.shape = TipShape::Bristles; o.tip.direction = BrushDirection::Follow; o.tip.spacing = 0.04 }), 28.0, 0.9),
        c("pen-spatter", Tool::Pen, pen.with(|o| { o.tip.shape = TipShape::Spatter; o.tip.direction = BrushDirection::Random; o.tip.spacing = 0.7 }), 32.0, 1.0),
        c("pen-flat-nib", Tool::Pen, round.with(|o| { o.tip.aspect = 0.2; o.tip.hardness = 0.9 }), 24.0, 1.0),
        c("pen-grain", Tool::Pen, round.with(|o| { o.tip.hardness = 0.8; o.tip.grain = Grain { strength: 0.85, scale: 1.0 } }), 24.0, 1.0),
        c("pen-grain-coarse", Tool::Pen, round.with(|o| { o.tip.hardness = 0.6; o.ink.flow = 0.5; o.tip.grain = Grain { strength: 1.0, scale: 3.0 } }), 24.0, 1.0),
        c("pen-curve-path", Tool::Pen, round.with(|o| o.stroke.curve = true), 16.0, 1.0),
        c("pen-stabilised", Tool::Pen, round.with(|o| { o.stroke.stabilise = 30.0; o.stroke.curve = true }), 16.0, 1.0),
        c("pen-square-turning", Tool::Pen, pen.with(|o| { o.tip.hardness = 0.9; o.dynamics.angle.enabled = true; o.dynamics.angle.inputs = turning }), 20.0, 1.0),
        c("eraser-default", Tool::Eraser, pen, 16.0, 1.0),
        c("eraser-soft", Tool::Eraser, round.with(|o| o.tip.hardness = 0.3), 16.0, 0.6),
        c("eraser-direct", Tool::Eraser, round.with(|o| { o.tip.hardness = 0.6; o.ink.direct = true }), 16.0, 0.5),
        b("blend-smear-standard", blend.with(|o| o.wet.mix_space = MixSpace::Standard), 24.0),
        b("blend-smear-light", blend, 24.0),
        // Paint mixes are steep in the darks and a smear feeds on its own results: a few pixels
        // where the stroke starts drift apart (the mix itself agrees: pigment.rs, its GPU test).
        Case { gpu_worst: 32, ..b("blend-smear-paint", blend.with(|o| o.wet.mix_space = MixSpace::Paint), 24.0) },
        b("blend-smear-s", blend, 10.0),
        b("blend-smear-finger", blend.with(|o| { o.wet.length = 0.0; o.wet.pickup = 1.0 }), 24.0),
        b("blend-smear-long", blend.with(|o| { o.wet.length = 0.9; o.wet.pickup = 0.4 }), 24.0),
        b("blend-smear-colour", blend.with(|o| o.wet.colour = 0.3), 24.0),
        b("blend-smear-square", blend.with(|o| { o.tip.roundness = 0.0; o.tip.hardness = 0.5 }), 24.0),
        b("blend-mix", blend.with(|o| o.wet.kind = SmudgeKind::Mix), 24.0),
        b("blend-mix-colour", blend.with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.colour = 0.3 }), 24.0),
        b("blend-pressure-pickup", blend.with(|o| { o.dynamics.pickup.enabled = true; o.dynamics.length.enabled = true }), 24.0),
        b("blend-stabilised", blend.with(|o| o.stroke.stabilise = 30.0), 24.0),
        w("wet-pen", wet),
        w("wet-pen-runs-out", wet.with(|o| o.wet.run_out = 5.0)),
        w("wet-pen-mix", wet.with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.colour = 0.2 })),
        w("wet-pen-bristles", wet.with(|o| { o.tip.shape = TipShape::Bristles; o.tip.direction = BrushDirection::Follow })),
        w("wet-pen-grain", wet.with(|o| o.tip.grain = Grain { strength: 0.85, scale: 1.0 })),
        // (A smear carries small CPU/GPU differences along; the chalk's broken edge seeds more of
        // them than a smooth one: a few pixels reach 27 levels, the mean stays tiny.)
        Case { gpu_worst: 32, ..b("blend-chalk", blend.with(|o| o.tip.shape = TipShape::Chalk), 24.0) },
        b("blend-flat-follow", blend.with(|o| { o.tip.aspect = 0.25; o.tip.direction = BrushDirection::Follow }), 24.0),
        b("blend-soften", blend.with(|o| o.wet.kind = SmudgeKind::Soften), 24.0),
        b("blend-soften-wide", blend.with(|o| { o.wet.kind = SmudgeKind::Soften; o.wet.blur = 0.12 }), 24.0),
        b("blend-motion-blur", blend.with(|o| { o.wet.kind = SmudgeKind::Soften; o.wet.blur = 0.15; o.wet.motion_blur = true }), 24.0),
        b("blend-mix-paint", blend.with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.mix_space = MixSpace::Paint }), 24.0),
        w("wet-pen-paint", wet.with(|o| o.wet.mix_space = MixSpace::Paint)),
    ]
}

/// The picture every case paints over.
fn backdrop() -> Doc {
    let mut d = Doc::new(W, H);
    let bands = [(230, 40, 40), (245, 200, 40), (50, 170, 80), (40, 90, 220), (240, 240, 235)];
    let bw = 44;
    for (i, &(r, g, b)) in bands.iter().enumerate() {
        let x0 = i as i32 * bw;
        d.fill_rect(IRect { x0, y0: 0, x1: x0 + bw, y1: H }, pixel(r, g, b, 255));
    }
    // Thin dark lines and a light rule: detail for the Blend tool to drag.
    for k in 0..5 {
        let x0 = 14 + k * 44;
        d.fill_rect(IRect { x0, y0: 0, x1: x0 + 2, y1: H }, pixel(15, 15, 20, 255));
    }
    d.fill_rect(IRect { x0: 0, y0: 70, x1: 220, y1: 72 }, pixel(250, 250, 250, 255));
    // A translucent block (premultiplied: dark red at half opacity), then bare paper to the right.
    d.fill_rect(IRect { x0: 220, y0: 0, x1: 260, y1: H }, pixel(100, 20, 20, 128));
    d
}

/// One case's picture, on the GPU engines or the CPU reference.
fn paint(case: &Case, gpu: bool) -> Doc {
    force_gpu_for_tests(Some(gpu));
    let base = case.tool.style();
    let mut style = base.scaled(case.width / base.default_width).with_opacity(case.opacity).with_preset(&case.opts);
    if case.tool != Tool::Eraser {
        style = style.with_color((40, 30, 160));
    }
    let mut d = backdrop();

    // A wavy left-to-right stroke whose pressure rises then falls, a few samples per pointer event.
    let mut s = Stroke::new(style);
    d.begin_stroke();
    let n = 150;
    let at = |i: i32| {
        let t = i as f64 / n as f64;
        let pressure = 0.15 + 0.85 * (t * std::f64::consts::PI).sin();
        (20.0 + 280.0 * t, 110.0 + 45.0 * (t * 7.0).sin(), pressure)
    };
    let (x, y, p) = at(0);
    s.add(&mut d, x, y, p);
    for chunk in (1..=n).collect::<Vec<_>>().chunks(3) {
        s.begin_batch();
        for &i in chunk {
            let (x, y, p) = at(i);
            s.add(&mut d, x, y, p);
        }
        s.end_batch(&mut d);
    }
    s.finish(&mut d);
    d.end_stroke();

    // A coarsely sampled diagonal across it at a steady touch (long segments between samples).
    let mut s = Stroke::new(style);
    d.begin_stroke();
    s.add(&mut d, 30.0, 20.0, 0.7);
    for i in 1..=12 {
        let t = i as f64 / 12.0;
        s.begin_batch();
        s.add(&mut d, 30.0 + 260.0 * t, 20.0 + 160.0 * t, 0.7);
        s.end_batch(&mut d);
    }
    s.finish(&mut d);
    d.end_stroke();
    force_gpu_for_tests(None);
    d
}

fn pixels(d: &Doc) -> Vec<u32> {
    (0..H).flat_map(|y| (0..W).map(move |x| (x, y))).map(|(x, y)| d.pixel_at(x, y)).collect()
}

/// FNV-1a over the pixels' bytes, in row order.
fn hash(px: &[u32]) -> u64 {
    px.iter().flat_map(|p| p.to_ne_bytes()).fold(0xcbf2_9ce4_8422_2325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

fn save_png(px: &[u32], name: &str, engine: &str) {
    let Ok(dir) = std::env::var("INKU_GOLDEN_PNG") else { return };
    let _ = std::fs::create_dir_all(&dir);
    let bytes: Vec<u8> = px.iter().flat_map(|p| p.to_ne_bytes()).collect();
    let bytes = gtk4::glib::Bytes::from(&bytes);
    let tex = gtk4::gdk::MemoryTexture::new(W, H, gtk4::gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, W as usize * 4);
    use gtk4::prelude::TextureExt;
    tex.save_to_png(format!("{dir}/{name}.{engine}.png")).expect("write golden PNG");
}

/// One line of the golden file: case, hash, and (to help read a failure) how many pixels the
/// strokes changed in the backdrop.
fn record(case: &Case, px: &[u32], back: &[u32]) -> String {
    let changed = px.iter().zip(back).filter(|(a, b)| a != b).count();
    format!("{}\t{:016x}\t{}", case.name, hash(px), changed)
}

#[test]
fn golden_pictures_are_unchanged() {
    let back = pixels(&backdrop());
    let lines: Vec<String> = cases()
        .iter()
        .map(|case| {
            let px = pixels(&paint(case, false));
            save_png(&px, case.name, "cpu");
            record(case, &px, &back)
        })
        .collect();
    if std::env::var_os("INKU_BLESS").is_some_and(|v| v != "0") {
        let header = "# Brush reference pictures (see src/brush/golden.rs). Re-record: INKU_BLESS=1 cargo test brush::golden\n";
        std::fs::create_dir_all(std::path::Path::new(GOLDEN).parent().unwrap()).unwrap();
        std::fs::write(GOLDEN, format!("{header}{}\n", lines.join("\n"))).unwrap();
        return;
    }
    let want = std::fs::read_to_string(GOLDEN).expect("testdata/brush_golden.tsv missing: record it with INKU_BLESS=1");
    let want: Vec<&str> = want.lines().filter(|l| !l.starts_with('#') && !l.is_empty()).collect();
    let mut bad = Vec::new();
    for line in &lines {
        let name = line.split('\t').next().unwrap();
        match want.iter().find(|w| w.split('\t').next() == Some(name)) {
            Some(w) if w == line => {}
            Some(w) => bad.push(format!("  {name}: want {w:?}, got {line:?}")),
            None => bad.push(format!("  {name}: not recorded")),
        }
    }
    for w in &want {
        let name = w.split('\t').next().unwrap();
        if !lines.iter().any(|l| l.split('\t').next() == Some(name)) {
            bad.push(format!("  {name}: recorded but no longer a case"));
        }
    }
    assert!(bad.is_empty(), "brush pictures changed (INKU_GOLDEN_PNG=dir to look, INKU_BLESS=1 to accept):\n{}", bad.join("\n"));
}

#[test]
fn gpu_matches_the_cpu_reference() {
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::initialization_finished() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !crate::gpu::is_ready() {
        eprintln!("no compute device: skipping the GPU brush comparison");
        return;
    }
    let mut report = vec![format!("{:<24} {:>5} {:>8} {:>8}", "case", "worst", "mean", ">2 px")];
    let mut bad = Vec::new();
    for case in cases() {
        let cpu = pixels(&paint(&case, false));
        let gpu = pixels(&paint(&case, true));
        save_png(&gpu, case.name, "gpu");
        let (mut worst, mut total, mut off) = (0i32, 0i64, 0usize);
        for (a, b) in cpu.iter().zip(&gpu) {
            let (a, b) = (a.to_ne_bytes(), b.to_ne_bytes());
            let d = (0..4).map(|k| (a[k] as i32 - b[k] as i32).abs()).max().unwrap();
            worst = worst.max(d);
            total += (0..4).map(|k| (a[k] as i32 - b[k] as i32).abs() as i64).sum::<i64>();
            off += (d > 2) as usize;
        }
        let mean = total as f64 / (cpu.len() * 4) as f64;
        report.push(format!("{:<24} {:>5} {:>8.4} {:>8}", case.name, worst, mean, off));
        if worst > case.gpu_worst || mean > case.gpu_mean {
            bad.push(format!("  {}: worst {worst} (allowed {}), mean {mean:.4} (allowed {})", case.name, case.gpu_worst, case.gpu_mean));
        }
    }
    eprintln!("GPU vs CPU brush reference:\n{}", report.join("\n"));
    assert!(bad.is_empty(), "GPU brush engines drifted from the CPU reference:\n{}", bad.join("\n"));
}

/// Hard brushes are swept shapes on the GPU too (not stamps, not a silent CPU fallback): the
/// picture must be the CPU's to the pixel.
#[test]
fn hard_brushes_sweep_on_the_gpu() {
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::initialization_finished() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !crate::gpu::is_ready() {
        eprintln!("no compute device: skipping");
        return;
    }
    for roundness in [0.0, 1.0] {
        let style = Tool::Pen.style().scaled(4.0).with_preset(&BrushPreset::default().with(|o| o.tip.roundness = roundness));
        assert!(style.sweeps());
        let draw = |gpu: bool| {
            force_gpu_for_tests(Some(gpu));
            let mut d = backdrop();
            d.begin_stroke();
            let mut s = Stroke::new(style);
            for i in 0..=20 {
                let t = i as f64 / 20.0;
                s.add(&mut d, 40.0 + 240.0 * t, 60.0 + 80.0 * (t * 5.0).sin(), 0.4 + 0.6 * t);
            }
            let on_gpu = s.on_gpu();
            s.finish(&mut d);
            d.end_stroke();
            force_gpu_for_tests(None);
            (pixels(&d), on_gpu)
        };
        let (cpu, was_gpu) = draw(false);
        assert!(!was_gpu);
        let (gpu, on_gpu) = draw(true);
        assert!(on_gpu, "roundness {roundness}: the stroke stayed on the CPU");
        let differing = cpu.iter().zip(&gpu).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "roundness {roundness}: {differing} pixels differ");
    }
}
