//! Tests of the wet engine: the CPU kernels, paint carrying and its exactness, and the GPU
//! against the CPU.

use super::*;
use crate::tool::Tool;
use crate::brush::preset::{BrushDirection, BrushPreset, PickFrom, SmudgeKind};
use super::super::engine::force_gpu_for_tests;
use super::super::stroke::Stroke;

#[test]
fn pickup_rate_is_independent_of_stamp_spacing() {
    let one_wide = carry_share(0.72, 0.3, 1.0);
    let four_tight = carry_share(0.72, 0.3, 0.25);
    let accumulated = 1.0 - (1.0 - four_tight).powi(4);
    assert!((one_wide - accumulated).abs() < 1e-6);
    assert_eq!(carry_share(0.0, 0.0, 1.0), 0.0);
    assert_eq!(carry_share(1.0, 0.0, 0.08), 1.0, "full pickup, no length: a finger tip");
    assert!(carry_share(0.8, 0.3, 0.08) > carry_share(0.3, 0.3, 0.08));
    assert_eq!(colour_share(0.0, 1.0), 0.0);
    assert!((colour_share(0.5, 1.0) - 0.5).abs() < 1e-6);
}

#[test]
fn pickup_setting_limits_the_feathered_rim_too() {
    assert_eq!(grid_pickup_share(0.0, 0.0), 0.0);
    assert_eq!(grid_pickup_share(0.5, 0.0), 0.0);
    assert_eq!(grid_pickup_share(1.0, 0.0), 0.0);
    let pickup = 0.25;
    assert_eq!(grid_pickup_share(0.0, pickup), 0.0);
    assert!(grid_pickup_share(0.5, pickup) > pickup * 0.5);
    assert!(grid_pickup_share(0.5, pickup) < grid_pickup_share(1.0, pickup));
    assert!((grid_pickup_share(1.0, pickup) - pickup).abs() < f32::EPSILON);
}

#[test]
fn large_long_brushes_sample_canvas_less_often() {
    let small = pickup_interval(128, 0.8, 0.08);
    let large = pickup_interval(1024, 0.8, 0.08);
    let large_short = pickup_interval(1024, 0.0, 0.08);
    assert_eq!(small, 0.08);
    assert!(large > large_short);
    assert!(large > small);
    assert_eq!(pickup_interval(1024, 1.0, 0.5), 0.5);
}

#[test]
fn blend_tool_smears_colour_from_the_active_layer() {
    let mut d = Doc::new(120, 80);
    let red = crate::tool::pixel(240, 30, 20, 255);
    let blue = crate::tool::pixel(20, 40, 240, 255);
    let green = crate::tool::pixel(20, 220, 50, 255);
    d.fill_rect(IRect { x0: 10, y0: 10, x1: 48, y1: 70 }, red);
    d.fill_rect(IRect { x0: 48, y0: 10, x1: 110, y1: 70 }, blue);
    // Preserve detail inside the first brush footprint: picking up colour must not itself
    // repaint the whole initial circle with the centre pixel.
    d.fill_rect(IRect { x0: 34, y0: 36, x1: 38, y1: 44 }, green);
    let mut s = Stroke::new(Tool::Blend.style());
    d.begin_stroke();
    s.add(&mut d, 30.0, 40.0, 1.0);
    assert_eq!(d.pixel_at(35, 40), green, "the initial pickup should not stamp over nearby detail");
    s.add(&mut d, 78.0, 40.0, 1.0);
    let has_mixed_pixel = (48..100).any(|x| {
        let [r, _, b, a] = d.pixel_at(x, 40).to_ne_bytes();
        a != 0 && r > 20 && b < 240
    });
    assert!(has_mixed_pixel, "expected the stroke to carry a mixed colour across the boundary");
    assert!(d.end_stroke());
}

#[test]
fn blend_drags_the_picked_up_picture_along() {
    let mut d = Doc::new(200, 80);
    let red = crate::tool::pixel(240, 30, 20, 255);
    d.fill_rect(IRect { x0: 20, y0: 10, x1: 70, y1: 70 }, red);
    let mut s = Stroke::new(Tool::Blend.style());
    d.begin_stroke();
    s.add(&mut d, 45.0, 40.0, 1.0);
    s.add(&mut d, 125.0, 40.0, 1.0);
    assert!(d.end_stroke());
    // Paint reached well past the edge of the block it started in, still red-ish.
    let [r, g, b, a] = d.pixel_at(100, 40).to_ne_bytes();
    assert!(a > 0 && r > g && r > b, "{r} {g} {b} {a}");
    // Nothing is dragged against the direction of travel, far behind the start.
    assert_eq!(d.pixel_at(2, 40), 0);
}

#[test]
fn a_weaker_blend_moves_less_paint() {
    let alpha_at_100 = |strength: f64| {
        let mut d = Doc::new(200, 80);
        d.fill_rect(IRect { x0: 20, y0: 10, x1: 70, y1: 70 }, crate::tool::pixel(240, 30, 20, 255));
        let mut s = Stroke::new(Tool::Blend.style().with_opacity(strength));
        d.begin_stroke();
        s.add(&mut d, 45.0, 40.0, 1.0);
        s.add(&mut d, 125.0, 40.0, 1.0);
        d.end_stroke();
        d.pixel_at(100, 40).to_ne_bytes()[3]
    };
    assert!(alpha_at_100(1.0) > alpha_at_100(0.3));
}

#[test]
fn a_blend_click_without_moving_changes_nothing() {
    let mut d = Doc::new(100, 60);
    d.fill_rect(IRect { x0: 10, y0: 10, x1: 50, y1: 50 }, crate::tool::pixel(10, 200, 30, 255));
    let before: Vec<u32> = (0..100).map(|x| d.pixel_at(x, 30)).collect();
    let mut s = Stroke::new(Tool::Blend.style());
    d.begin_stroke();
    s.add(&mut d, 30.0, 30.0, 1.0);
    s.add(&mut d, 30.0, 30.0, 1.0);
    assert!(!d.end_stroke(), "no pixel changed, so there is no history step");
    let after: Vec<u32> = (0..100).map(|x| d.pixel_at(x, 30)).collect();
    assert_eq!(before, after);
}

#[test]
fn blend_moves_its_carried_picture_at_fractional_positions() {
    let mut d = Doc::new(200, 80);
    let red = crate::tool::pixel(240, 30, 20, 255);
    let blue = crate::tool::pixel(20, 40, 240, 255);
    d.fill_rect(IRect { x0: 20, y0: 10, x1: 70, y1: 70 }, red);
    d.fill_rect(IRect { x0: 70, y0: 10, x1: 180, y1: 70 }, blue);
    let mut s = Stroke::new(Tool::Blend.style());
    d.begin_stroke();
    s.add(&mut d, 45.25, 40.5, 1.0);
    s.add(&mut d, 125.75, 40.5, 1.0);
    assert!(d.end_stroke());
    let mixed = (70..150).any(|x| {
        let [r, _, b, a] = d.pixel_at(x, 40).to_ne_bytes();
        a > 0 && r > 20 && b < 240
    });
    assert!(mixed, "fractional blend movement should mix and carry colour");
}

/// The pen with wet ink, charged with green, on a white canvas.
fn wet_pen(f: impl Fn(&mut BrushPreset)) -> BrushProgram {
    let preset = BrushPreset::default().with(|o| {
        o.tip.roundness = 1.0;
        o.tip.hardness = 0.6;
        o.dynamics.size.enabled = false;
        o.ink.wet = true;
        o.wet.colour = 0.4;
        o.wet.charge = 1.0;
        f(o);
    });
    Tool::Pen.style().scaled(2.0).with_preset(&preset).with_color((10, 200, 30))
}

fn white(w: i32, h: i32) -> Doc {
    let mut d = Doc::new(w, h);
    d.fill_rect(IRect { x0: 0, y0: 0, x1: w, y1: h }, crate::tool::pixel(255, 255, 255, 255));
    d
}

#[test]
fn a_wet_pen_paints_where_it_touches_down() {
    let mut d = white(60, 60);
    let mut s = Stroke::new(wet_pen(|_| {}));
    d.begin_stroke();
    s.add(&mut d, 30.0, 30.0, 1.0);
    s.finish(&mut d);
    assert!(d.end_stroke(), "a tap with a charged brush leaves paint");
    let [r, g, _, _] = d.pixel_at(30, 30).to_ne_bytes();
    assert!(g as i32 > r as i32 + 100, "green at the tap: {:?}", d.pixel_at(30, 30).to_ne_bytes());
}

#[test]
fn a_wet_eraser_thins_and_smears_paint() {
    // Black on the left half of a white layer; a wet eraser dragged from black into white.
    let mut d = white(200, 60);
    d.fill_rect(IRect { x0: 0, y0: 0, x1: 100, y1: 60 }, crate::tool::pixel(0, 0, 0, 255));
    let preset = BrushPreset::for_tool(Tool::Eraser).with(|o| {
        o.tip.roundness = 1.0;
        o.tip.hardness = 0.6;
        o.dynamics.size.enabled = false;
        o.ink.wet = true;
    });
    let st = Tool::Eraser.style().scaled(1.0).with_preset(&preset);
    assert!(st.blend && !st.erases(), "drawn by the wet engine");
    let mut s = Stroke::new(st);
    d.begin_stroke();
    for i in 0..=30 {
        s.add(&mut d, 60.0 + i as f64 * 3.0, 30.0, 1.0);
    }
    s.finish(&mut d);
    assert!(d.end_stroke());
    let a = |x| d.pixel_at(x, 30).to_ne_bytes()[3];
    assert!(a(60) < 200, "erased where it touched down: {:?}", d.pixel_at(60, 30).to_ne_bytes());
    let [r, _, _, _] = d.pixel_at(120, 30).to_ne_bytes();
    assert!(r < 250 || a(120) < 255, "black carried (or blank) into the white: {:?}", d.pixel_at(120, 30).to_ne_bytes());
    assert_eq!(d.pixel_at(190, 30), crate::tool::pixel(255, 255, 255, 255), "untouched beyond the stroke");
}

#[test]
fn a_brush_that_runs_out_lays_less_and_less_colour() {
    // Uncharged, so all its colour comes from loading as it moves.
    let paint = |run_out: f64| {
        let mut d = white(400, 40);
        let mut s = Stroke::new(wet_pen(|o| {
            o.wet.charge = 0.0;
            o.wet.run_out = run_out;
        }));
        d.begin_stroke();
        for i in 0..=60 {
            s.add(&mut d, 10.0 + i as f64 * 6.0, 20.0, 1.0);
        }
        s.finish(&mut d);
        d.end_stroke();
        // How far from white the far end is (the brush is 16 px: 360 px is many widths).
        let [r, g, b, _] = d.pixel_at(350, 20).to_ne_bytes();
        (255 - r as i32) + (255 - g as i32) + (255 - b as i32)
    };
    let (full, dry) = (paint(0.0), paint(3.0));
    assert!(full > 100, "never running out, the far end is painted: {full}");
    assert!(dry < full / 4, "run dry after 3 widths, the far end is nearly white: {dry} vs {full}");
}

#[test]
fn motion_blur_smears_only_along_the_stroke() {
    // A thin horizontal line, softened by a stroke along it: the plain blur spreads it up
    // and down, the motion blur keeps it a line.
    let spread = |motion: bool| {
        let mut d = white(200, 80);
        d.fill_rect(IRect { x0: 0, y0: 39, x1: 200, y1: 41 }, crate::tool::pixel(0, 0, 0, 255));
        let st = blend_style(BrushPreset::default().with(|o| {
            o.wet.kind = SmudgeKind::Soften;
            o.wet.blur = 0.15;
            o.wet.motion_blur = motion;
        }))
        .scaled(2.0);
        let mut s = Stroke::new(st);
        d.begin_stroke();
        for i in 0..=40 {
            s.add(&mut d, 40.0 + i as f64 * 3.0, 40.0, 1.0);
        }
        s.finish(&mut d);
        d.end_stroke();
        // How dark the canvas is 4 px off the line.
        let [r, _, _, _] = d.pixel_at(100, 44).to_ne_bytes();
        255 - r as i32
    };
    let (plain, motion) = (spread(false), spread(true));
    assert!(plain > 8, "the plain blur spreads the line: {plain}");
    assert!(motion < plain / 4, "the motion blur keeps it: {motion} vs {plain}");
}

/// A picture on the bottom layer, an empty layer over it (selected) and, with `top`, a
/// translucent green layer over that.
fn layered(top: bool) -> crate::doc::LayerStack {
    let mut stack = crate::doc::LayerStack::new(400, 120);
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 200, y1: 120 }, crate::tool::pixel(240, 30, 20, 255));
    stack.fill_rect(IRect { x0: 200, y0: 0, x1: 400, y1: 120 }, crate::tool::pixel(20, 40, 240, 255));
    stack.fill_rect(IRect { x0: 120, y0: 30, x1: 150, y1: 80 }, crate::tool::pixel(240, 220, 30, 255));
    stack.add_layer();
    if top {
        stack.add_layer();
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 400, y1: 60 }, u32::from_ne_bytes([0, 90, 0, 90]));
        stack.select_layer(1);
    }
    stack
}

/// One wavy stroke across `layered(top)` with the brush picking up `from`; the stack after.
fn blend_layered(top: bool, from: PickFrom, kind: SmudgeKind, space: MixSpace, gpu: Option<bool>) -> crate::doc::LayerStack {
    force_gpu_for_tests(gpu);
    let mut stack = layered(top);
    let mut style = blend_style(BrushPreset::default().with(|o| {
        o.wet.kind = kind;
        o.wet.mix_space = space;
        o.wet.length = 0.6;
        o.wet.pick_from = from;
    }));
    style.default_width = 48.0;
    let mut s = Stroke::new(style);
    s.set_pickup_source(PickupSource::for_stack(&stack, from));
    let d: &mut Doc = &mut stack;
    d.begin_stroke();
    s.add(d, 60.0, 60.0, 1.0);
    for i in 1..=90 {
        let t = i as f64 / 90.0;
        s.begin_batch();
        s.add(d, 60.0 + 280.0 * t, 60.0 + 12.0 * (t * 6.0).sin(), 1.0);
        s.end_batch(d);
    }
    s.finish(d);
    d.end_stroke();
    force_gpu_for_tests(None);
    stack
}

#[test]
fn blending_on_an_empty_layer_picks_up_the_layers_below() {
    // (`Doc::pixel_at`: the selected layer alone; the stack's own `pixel_at` is the picture.)
    let alpha_at = |st: &crate::doc::LayerStack, x: i32| Doc::pixel_at(st, x, 60).to_ne_bytes()[3];
    // Only this layer: there is nothing on it to blend.
    let alone = blend_layered(false, PickFrom::Layer, SmudgeKind::Smear, MixSpace::Standard, Some(false));
    assert!((0..400).all(|x| alpha_at(&alone, x) == 0), "an empty layer stays empty");
    // From the layers below: the picture is smeared onto the empty layer.
    let below = blend_layered(false, PickFrom::Below, SmudgeKind::Smear, MixSpace::Standard, Some(false));
    assert!(alpha_at(&below, 150) > 150, "paint was laid on the selected layer: {}", alpha_at(&below, 150));
    // What is seen is what blending the picture itself gives (in the Standard space, where
    // laying paint on a layer above and mixing it in are the same sum).
    let mut flat = layered(false);
    flat.select_layer(0);
    let mut style = blend_style(BrushPreset::default().with(|o| o.wet.length = 0.6));
    style.default_width = 48.0;
    let mut s = Stroke::new(style);
    force_gpu_for_tests(Some(false));
    let d: &mut Doc = &mut flat;
    d.begin_stroke();
    s.add(d, 60.0, 60.0, 1.0);
    for i in 1..=90 {
        let t = i as f64 / 90.0;
        s.begin_batch();
        s.add(d, 60.0 + 280.0 * t, 60.0 + 12.0 * (t * 6.0).sin(), 1.0);
        s.end_batch(d);
    }
    s.finish(d);
    d.end_stroke();
    force_gpu_for_tests(None);
    let mut worst = 0;
    for y in 0..120 {
        for x in 0..400 {
            let (a, b) = (below.pixel_at(x, y).to_ne_bytes(), flat.pixel_at(x, y).to_ne_bytes());
            worst = worst.max((0..4).map(|k| (a[k] as i32 - b[k] as i32).abs()).max().unwrap());
        }
    }
    assert!(worst <= 3, "blending on a layer above looks like blending the picture: worst {worst}");
    // ...and the layer below is as it was.
    let mut untouched = below;
    untouched.select_layer(0);
    assert_eq!(Doc::pixel_at(&untouched, 215, 60), crate::tool::pixel(20, 40, 240, 255));
    // Every kind picks up from below (Soften blurs what is seen).
    for kind in [SmudgeKind::Mix, SmudgeKind::Soften] {
        let st = blend_layered(false, PickFrom::Below, kind, MixSpace::Standard, Some(false));
        assert!(alpha_at(&st, 150) > 100, "{kind:?}: {}", alpha_at(&st, 150));
    }
}

#[test]
fn a_big_blend_matches_on_both_engines() {
    // A brush far past the grid's size (cells of 3 px): both engines carry the same grid and
    // read the canvas with the same taps.
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::is_ready() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !crate::gpu::is_ready() {
        eprintln!("no compute device: skipping");
        return;
    }
    let paint = |gpu: bool| {
        force_gpu_for_tests(Some(gpu));
        let mut d = red_and_blue(1400, 700);
        d.fill_rect(IRect { x0: 500, y0: 0, x1: 560, y1: 80 }, crate::tool::pixel(240, 220, 30, 255));
        let mut style = blend_style(BrushPreset::default().with(|o| o.wet.length = 0.6));
        (style.default_width, style.min_width, style.max_width) = (1000.0, 1000.0, 1000.0);
        let mut s = Stroke::new(style);
        d.begin_stroke();
        s.add(&mut d, 400.0, 40.0, 1.0);
        for i in 1..=40 {
            s.begin_batch();
            s.add(&mut d, 400.0 + 15.0 * i as f64, 40.0, 1.0);
            s.end_batch(&mut d);
        }
        s.finish(&mut d);
        d.end_stroke();
        force_gpu_for_tests(None);
        d
    };
    let (cpu, gpu) = (paint(false), paint(true));
    let (mut worst, mut total, mut n) = (0i32, 0i64, 0i64);
    for y in 0..80 {
        for x in 0..1400 {
            let (a, b) = (cpu.pixel_at(x, y).to_ne_bytes(), gpu.pixel_at(x, y).to_ne_bytes());
            for k in 0..4 {
                let diff = (a[k] as i32 - b[k] as i32).abs();
                worst = worst.max(diff);
                total += diff as i64;
                n += 1;
            }
        }
    }
    let mean = total as f64 / n as f64;
    // (Averaging 2 taps across a cell where the GPU takes 3: mean 0.011.)
    assert!(worst <= 3 && mean < 0.005, "worst {worst}, mean {mean:.4}");
    let changed = (0..1400).filter(|&x| cpu.pixel_at(x, 40) != red_and_blue(1400, 700).pixel_at(x, 40)).count();
    assert!(changed > 300, "the stroke smeared the picture ({changed} pixels changed on its row)");
}

#[test]
fn gpu_pickup_from_other_layers_matches_the_cpu() {
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::is_ready() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !crate::gpu::is_ready() {
        eprintln!("no compute device: skipping");
        return;
    }
    for (from, top) in [(PickFrom::Below, false), (PickFrom::All, true)] {
        for kind in SmudgeKind::ALL {
            for space in MixSpace::ALL {
                let cpu = blend_layered(top, from, kind, space, Some(false));
                let gpu = blend_layered(top, from, kind, space, Some(true));
                let (mut worst, mut total) = (0i32, 0i64);
                for y in 0..120 {
                    for x in 0..400 {
                        let (a, b) = (Doc::pixel_at(&cpu, x, y).to_ne_bytes(), Doc::pixel_at(&gpu, x, y).to_ne_bytes());
                        for k in 0..4 {
                            let diff = (a[k] as i32 - b[k] as i32).abs();
                            worst = worst.max(diff);
                            total += diff as i64;
                        }
                    }
                }
                let mean = total as f64 / (400.0 * 120.0 * 4.0);
                assert!(worst <= 12 && mean < 1.0, "{from:?} {kind:?} in {space:?}: worst {worst}, mean {mean:.3}");
            }
        }
    }
}

#[test]
fn a_smear_that_turns_keeps_its_paint_where_it_was() {
    // Touch down on a red/blue edge, then move a few pixels along it: the stroke now has a
    // heading (down, a quarter turn), and its carried paint turns with it. It must turn into
    // that frame once, keeping the paint where it was: else the edge it picked up would be
    // laid across the stroke.
    for gpu in [false, true] {
        if gpu && !crate::gpu::is_ready() {
            crate::gpu::initialize_async();
            for _ in 0..100 {
                if crate::gpu::is_ready() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            if !crate::gpu::is_ready() {
                continue;
            }
        }
        force_gpu_for_tests(Some(gpu));
        let mut d = red_and_blue(200, 100);
        let before: Vec<u32> = (0..200).map(|x| d.pixel_at(x, 44)).collect();
        let mut st = blend_style(BrushPreset::default().with(|o| {
            o.tip.roundness = 0.0;
            o.tip.aspect = 0.5;
            o.tip.direction = BrushDirection::Follow;
            o.wet.pickup = 1.0;
            o.wet.length = 0.9;
        }));
        st.default_width = 40.0;
        let mut s = Stroke::new(st);
        d.begin_stroke();
        s.add(&mut d, 100.0, 40.0, 1.0);
        for i in 1..=4 {
            s.add(&mut d, 100.0, 40.0 + i as f64, 1.0);
        }
        s.finish(&mut d);
        d.end_stroke();
        force_gpu_for_tests(None);
        let worst = (0..200)
            .map(|x| {
                let (a, b) = (before[x as usize].to_ne_bytes(), d.pixel_at(x, 44).to_ne_bytes());
                (0..4).map(|k| (a[k] as i32 - b[k] as i32).abs()).max().unwrap()
            })
            .max()
            .unwrap();
        // (Smeared along itself, a straight edge stays as it is; turned the wrong way it
        // changes by about 30 levels here.)
        assert!(worst <= 2, "gpu {gpu}: the edge stays where it was (worst change {worst})");
    }
}

fn red_and_blue(w: i32, edge: i32) -> Doc {
    let mut d = Doc::new(w, 80);
    d.fill_rect(IRect { x0: 0, y0: 0, x1: edge, y1: 80 }, crate::tool::pixel(240, 30, 20, 255));
    d.fill_rect(IRect { x0: edge, y0: 0, x1: w, y1: 80 }, crate::tool::pixel(20, 40, 240, 255));
    d
}

fn blend_style(opts: BrushPreset) -> BrushProgram {
    Tool::Blend.style().with_preset(&opts.with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.4; o.dynamics.size.enabled = false }))
}

#[test]
fn a_smear_wears_off_into_what_it_passes() {
    // The old tool painted a tube of the colour it picked up, forever.
    let mut d = red_and_blue(300, 100);
    let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| o.wet.length = 0.8)));
    d.begin_stroke();
    s.add(&mut d, 60.0, 40.0, 1.0);
    for i in 1..=100 {
        s.add(&mut d, 60.0 + i as f64 * 2.0, 40.0, 1.0);
    }
    d.end_stroke();
    let red_at = |x: i32| d.pixel_at(x, 40).to_ne_bytes()[0] as i32;
    assert!(red_at(110) > red_at(250), "{} vs {}", red_at(110), red_at(250));
    assert!(red_at(250) < 200, "it has mixed into the blue: {}", red_at(250));
    assert!(red_at(110) > 60, "but it did drag red across the edge: {}", red_at(110));
}

#[test]
fn mix_carries_one_smooth_colour() {
    let mut d = red_and_blue(300, 100);
    let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.length = 0.6 })));
    d.begin_stroke();
    s.add(&mut d, 60.0, 40.0, 1.0);
    for i in 1..=100 {
        s.add(&mut d, 60.0 + i as f64 * 2.0, 40.0, 1.0);
    }
    assert!(d.end_stroke());
    // Along the stroke the colour moves smoothly from red towards blue: no pixel jumps.
    let reds: Vec<i32> = (70..250).map(|x| d.pixel_at(x, 40).to_ne_bytes()[0] as i32).collect();
    assert!(reds.windows(2).all(|w| (w[1] - w[0]).abs() < 80), "{reds:?}");
}

#[test]
fn a_weak_smudge_still_moves_paint() {
    // Per-stamp changes far below one 8-bit level used to round away to nothing.
    let mut d = red_and_blue(200, 100);
    let mut s = Stroke::new(blend_style(BrushPreset::default()).with_opacity(MIN_OPACITY_FOR_TEST));
    d.begin_stroke();
    s.add(&mut d, 70.0, 40.0, 1.0);
    for i in 1..=120 {
        s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
    }
    assert!(d.end_stroke(), "something changed");
}

const MIN_OPACITY_FOR_TEST: f64 = 0.05;

#[test]
fn soften_blurs_a_hard_edge() {
    let mut d = Doc::new(200, 80);
    d.fill_rect(IRect { x0: 0, y0: 0, x1: 200, y1: 80 }, crate::tool::pixel(255, 255, 255, 255));
    d.fill_rect(IRect { x0: 0, y0: 0, x1: 100, y1: 80 }, crate::tool::pixel(0, 0, 0, 255));
    let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| o.wet.kind = SmudgeKind::Soften)));
    d.begin_stroke();
    s.add(&mut d, 70.0, 40.0, 1.0);
    for i in 1..=60 {
        s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
    }
    d.end_stroke();
    let grey = |x: i32| d.pixel_at(x, 40).to_ne_bytes()[0] as i32;
    assert!(grey(98) > 10, "the dark side got lighter: {}", grey(98));
    assert!(grey(102) < 245, "the light side got darker: {}", grey(102));
    assert_eq!(grey(10), 0, "far away is untouched");
}

/// The same stroke on a picture scaled up `k` times, with a brush `k` times bigger, blends the
/// same relative distance: the blend tool scales with its size instead of topping out.
#[test]
fn a_blend_scales_with_the_brush_size() {
    // A dark/light edge at x = 300k; one horizontal stroke across it. Returns the width (in
    // units of k) of the band on the row through the stroke that is visibly neither colour.
    let blended_width = |kind: SmudgeKind, k: i32| -> f64 {
        let (w, h) = (600 * k, 160 * k);
        let mut d = Doc::new(w, h);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: w, y1: h }, crate::tool::pixel(255, 255, 255, 255));
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 300 * k, y1: h }, crate::tool::pixel(0, 0, 0, 255));
        let mut style = blend_style(BrushPreset::default().with(|o| o.wet.kind = kind));
        style.default_width = 100.0 * k as f64;
        style.min_width = style.default_width;
        style.max_width = style.default_width;
        let mut s = Stroke::new(style);
        let (y, kf) = (80.0 * k as f64, k as f64);
        d.begin_stroke();
        s.add(&mut d, 200.0 * kf, y, 1.0);
        for i in 1..=100 {
            s.begin_batch();
            s.add(&mut d, (200.0 + 2.0 * i as f64) * kf, y, 1.0);
            s.end_batch(&mut d);
        }
        d.end_stroke();
        let mid = (0..w).filter(|&x| (20..=235).contains(&d.pixel_at(x, y as i32).to_ne_bytes()[0])).count();
        mid as f64 / kf
    };
    for kind in [SmudgeKind::Smear, SmudgeKind::Mix, SmudgeKind::Soften] {
        let (small, big) = (blended_width(kind, 1), blended_width(kind, 8));
        assert!(small > 2.0, "{kind:?}: a small brush blends ({small})");
        let ratio = big / small;
        assert!((0.6..1.6).contains(&ratio), "{kind:?}: 1x blends {small:.1}, 8x blends {big:.1} (per unit)");
    }
}

#[test]
fn mix_rate_is_independent_of_stamp_spacing() {
    let one = 1.0 - carry_share(0.72, 0.6, 1.0) as f64;
    let ten = (1.0 - carry_share(0.72, 0.6, 0.1) as f64).powi(10);
    assert!((one - ten).abs() < 1e-5, "{one} vs {ten}");
    assert!(carry_share(0.72, 0.6, 1.0) > 0.2, "a Mix brush picks up a useful amount per width");
    assert!(carry_share(0.72, 1.0, 1.0) < carry_share(0.72, 0.0, 1.0), "length holds the colour longer");
}

#[test]
fn the_recursive_blur_is_the_tapped_one() {
    // A hard-edged, noisy picture: the two blurs agree within a few levels right beside the
    // edge (the recursive filter's known error at a step), far less elsewhere.
    let (w, h) = (400usize, 300usize);
    let mut x = 0x1234_5678u32;
    let img: Vec<[f32; 4]> = (0..w * h)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let v = if (i % w) < 200 { 0.9 } else { 0.1 } + (x % 100) as f32 * 0.001;
            [v, 1.0 - v, v * 0.5, 1.0]
        })
        .collect();
    for sigma in [4.5f32, 8.0, 16.0, 24.0] {
        let r = (sigma * 3.0).ceil() as usize;
        let (mut a, mut b, mut t) = (Vec::new(), Vec::new(), Vec::new());
        gauss_pass(&img, w, h, sigma, r, true, &mut t);
        gauss_pass(&t, w, h, sigma, r, false, &mut a);
        gauss_iir_pass(&img, w, h, sigma, true, &mut t);
        gauss_iir_pass(&t, w, h, sigma, false, &mut b);
        // Away from the picture's edges (where the two clamp a little differently).
        let mut worst = 0.0f32;
        for y in r..h - r {
            for x in r..w - r {
                for k in 0..4 {
                    worst = worst.max((a[y * w + x][k] - b[y * w + x][k]).abs());
                }
            }
        }
        assert!(worst * 255.0 < 3.0, "sigma {sigma}: {:.2} levels apart", worst * 255.0);
    }
}

#[test]
fn the_soften_blur_grows_with_the_brush_and_its_setting() {
    assert!((soften_kernel(10, 0.04).0 as f64 - SOFTEN_SIGMA_MIN).abs() < 1e-6);
    assert!(soften_kernel(400, 0.04).0 > soften_kernel(200, 0.04).0);
    assert!(soften_kernel(400, 0.08).0 > soften_kernel(400, 0.04).0);
    assert_eq!(soften_kernel(100_000, 0.04), (SOFTEN_SIGMA_MAX as f32, 72));
    // Three sigma either side: the taps reach where the weight has fallen to about 1%.
    let (sigma, r) = soften_kernel(300, 0.04);
    assert!(gauss(r as f32, sigma) < 0.012);
}

#[test]
fn mixing_space_changes_the_blend() {
    let run = |space: MixSpace| {
        let mut d = red_and_blue(300, 100);
        let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.mix_space = space; o.wet.length = 0.3 })));
        d.begin_stroke();
        s.add(&mut d, 70.0, 40.0, 1.0);
        for i in 1..=60 {
            s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
        }
        d.end_stroke();
        d.pixel_at(100, 40)
    };
    let (standard, light) = (run(MixSpace::Standard), run(MixSpace::Light));
    assert_ne!(standard, light);
}

#[test]
fn a_smudge_stays_inside_the_selection() {
    let mut d = red_and_blue(200, 100);
    assert!(d.add_lasso(&[(0.0, 0.0), (120.0, 0.0), (120.0, 80.0), (0.0, 80.0)]));
    let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| o.wet.length = 0.9)));
    d.begin_stroke();
    s.add(&mut d, 70.0, 40.0, 1.0);
    for i in 1..=100 {
        s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
    }
    d.end_stroke();
    assert_eq!(d.pixel_at(150, 40), crate::tool::pixel(20, 40, 240, 255), "outside the selection nothing moved");
}

#[test]
fn rounding_keeps_the_exact_value() {
    for v in [[10.4, 20.5, 30.6, 40.7], [0.0, 0.0, 0.0, 0.3], [255.0, 255.0, 255.0, 255.0], [12.3, 4.9, 0.2, 13.0]] {
        let left = quantize(v, 0.5);
        let back = exact_pixel(left.px, left);
        for k in 0..4 {
            assert!((back[k] - v[k]).abs() < 0.01, "{v:?} -> {back:?}");
        }
        let [r, g, b, a] = left.px.to_ne_bytes();
        assert!(r <= a && g <= a && b <= a, "colour above alpha for {v:?}");
    }
    // The remembered error only counts while the canvas still holds the byte it belongs to.
    let left = quantize([10.4, 10.4, 10.4, 255.0], 0.5);
    let other = crate::tool::pixel(11, 10, 10, 255);
    assert_eq!(exact_pixel(other, left), [11.0, 10.0, 10.0, 255.0]);
}

#[test]
fn blending_a_flat_colour_changes_nothing() {
    // No rounding noise: smudging a flat area must leave every pixel exactly as it was.
    for kind in [SmudgeKind::Smear, SmudgeKind::Mix, SmudgeKind::Soften] {
        for space in MixSpace::ALL {
            let mut d = Doc::new(160, 80);
            let c = crate::tool::pixel(100, 150, 200, 255);
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 160, y1: 80 }, c);
            let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| { o.wet.kind = kind; o.wet.mix_space = space })).with_opacity(0.3));
            d.begin_stroke();
            s.add(&mut d, 40.0, 40.0, 1.0);
            for i in 1..=60 {
                s.add(&mut d, 40.0 + i as f64, 40.0, 1.0);
            }
            assert!(!d.end_stroke(), "a flat colour changed in {space:?}");
            for x in (0..160).step_by(7) {
                assert_eq!(d.pixel_at(x, 40), c, "x = {x} in {space:?}");
            }
        }
    }
}
#[test]
fn a_smear_follows_what_it_passes_not_only_where_it_started() {
    // Three bands. A brush that keeps the colour it started on would still be painting red at
    // the far end; this one has long since picked up the green it has been moving through.
    let mut d = Doc::new(320, 80);
    let bands = [(0, 100, crate::tool::pixel(240, 30, 20, 255)), (100, 200, crate::tool::pixel(20, 40, 240, 255)), (200, 320, crate::tool::pixel(20, 220, 50, 255))];
    for (x0, x1, c) in bands {
        d.fill_rect(IRect { x0, y0: 0, x1, y1: 80 }, c);
    }
    let mut s = Stroke::new(blend_style(BrushPreset::default()));
    d.begin_stroke();
    s.add(&mut d, 40.0, 40.0, 1.0);
    for i in 1..=130 {
        s.add(&mut d, 40.0 + i as f64 * 2.0, 40.0, 1.0);
    }
    d.end_stroke();
    let [r, g, b, _] = d.pixel_at(285, 40).to_ne_bytes();
    assert!(g > r && g > b, "green by the end: {r} {g} {b}");
    // And it did drag colour across the first boundary on the way.
    let [r, _, b, _] = d.pixel_at(115, 40).to_ne_bytes();
    assert!(r > 20 && b < 240, "red was carried into the blue: {r} {b}");
}

#[test]
fn a_blend_does_not_depend_on_how_often_the_pointer_was_sampled() {
    let run = |steps: i32| {
        let mut d = red_and_blue(260, 100);
        let mut s = Stroke::new(blend_style(BrushPreset::default()).with_opacity(0.7));
        d.begin_stroke();
        s.add(&mut d, 50.0, 40.0, 1.0);
        for i in 1..=steps {
            s.add(&mut d, 50.0 + 160.0 * i as f64 / steps as f64, 40.0, 1.0);
        }
        d.end_stroke();
        (40..220).map(|x| d.pixel_at(x, 40).to_ne_bytes()).collect::<Vec<_>>()
    };
    let (coarse, fine) = (run(4), run(160));
    for (x, (a, b)) in coarse.iter().zip(&fine).enumerate() {
        for k in 0..4 {
            assert!((a[k] as i32 - b[k] as i32).abs() <= 4, "x = {}: {a:?} vs {b:?}", x + 40);
        }
    }
}

#[test]
fn gpu_blend_matches_the_cpu_reference() {
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::is_ready() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !crate::gpu::is_ready() {
        eprintln!("no compute device: skipping the GPU blend comparison");
        return;
    }
    let picture = || {
        let mut d = Doc::new(400, 120);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 200, y1: 120 }, crate::tool::pixel(240, 30, 20, 255));
        d.fill_rect(IRect { x0: 200, y0: 0, x1: 400, y1: 120 }, crate::tool::pixel(20, 40, 240, 255));
        d.fill_rect(IRect { x0: 120, y0: 30, x1: 150, y1: 80 }, crate::tool::pixel(30, 200, 60, 255));
        d.fill_rect(IRect { x0: 250, y0: 40, x1: 270, y1: 90 }, crate::tool::pixel(240, 220, 30, 255));
        d
    };
    let paint = |gpu: bool, kind: SmudgeKind, space: MixSpace, colour: f64| {
        force_gpu_for_tests(Some(gpu));
        let mut d = picture();
        let mut style = blend_style(BrushPreset::default().with(|o| { o.wet.kind = kind; o.wet.mix_space = space; o.wet.length = 0.6; o.wet.colour = colour }))
            .with_color((250, 240, 40));
        style.default_width = 48.0;
        let mut s = Stroke::new(style);
        d.begin_stroke();
        s.add(&mut d, 60.0, 60.0, 1.0);
        for i in 1..=90 {
            let t = i as f64 / 90.0;
            s.begin_batch();
            s.add(&mut d, 60.0 + 280.0 * t, 60.0 + 12.0 * (t * 6.0).sin(), 1.0);
            s.end_batch(&mut d);
        }
        s.finish(&mut d); // (GPU results arrive asynchronously)
        d.end_stroke();
        force_gpu_for_tests(None);
        d
    };
    for (kind, extras) in [
        (SmudgeKind::Smear, 0.0),
        (SmudgeKind::Smear, 0.35),
        (SmudgeKind::Mix, 0.0),
        (SmudgeKind::Mix, 0.35),
        (SmudgeKind::Soften, 0.0),
    ] {
        for space in MixSpace::ALL {
            let (cpu, gpu) = (paint(false, kind, space, extras), paint(true, kind, space, extras));
            let (mut worst, mut total, mut n) = (0i32, 0i64, 0i64);
            for y in 0..120 {
                for x in 0..400 {
                    let (a, b) = (cpu.pixel_at(x, y).to_ne_bytes(), gpu.pixel_at(x, y).to_ne_bytes());
                    for k in 0..4 {
                        let diff = (a[k] as i32 - b[k] as i32).abs();
                        worst = worst.max(diff);
                        total += diff as i64;
                        n += 1;
                    }
                }
            }
            let mean = total as f64 / n as f64;
            assert!(worst <= 12 && mean < 1.0, "{kind:?} {extras:?} in {space:?}: worst {worst}, mean {mean:.3}");
        }
    }
}

fn showcase_rows() -> Vec<BrushPreset> {
    let b = crate::tool::default_settings()[Tool::Blend.index()].brush;
    vec![
        b,
        b.with(|o| { o.wet.pickup = 1.0; o.wet.length = 0.0 }),
        b.with(|o| { o.wet.pickup = 0.5; o.wet.length = 0.8 }),
        b.with(|o| o.wet.colour = 0.25),
        b.with(|o| o.wet.kind = SmudgeKind::Mix),
        b.with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.colour = 0.15 }),
    ]
}

/// Renders sample blend strokes to `INKU_SHOWCASE` (a PNG path), for judging the look.
#[test]
#[ignore]
fn blend_showcase() {
    let Ok(out) = std::env::var("INKU_SHOWCASE") else { return };
    let (w, h) = (1000, 760);
    let mut d = Doc::new(w, h);
    let bands = [(230, 40, 40), (245, 150, 30), (250, 225, 50), (60, 180, 80), (40, 90, 220), (140, 60, 190), (245, 245, 240), (25, 25, 30)];
    let bw = w / bands.len() as i32;
    for (i, &(r, g, b)) in bands.iter().enumerate() {
        d.fill_rect(IRect { x0: i as i32 * bw, y0: 0, x1: (i as i32 + 1) * bw, y1: h }, crate::tool::pixel(r, g, b, 255));
    }
    // Fine detail: thin dark lines and small light dots.
    for k in 0..(w / 62) {
        d.fill_rect(IRect { x0: k * 62 + 30, y0: 0, x1: k * 62 + 33, y1: h }, crate::tool::pixel(15, 15, 20, 255));
    }
    for k in 0..(h / 95) {
        d.fill_rect(IRect { x0: 0, y0: k * 95 + 20, x1: w, y1: k * 95 + 22 }, crate::tool::pixel(250, 250, 250, 255));
    }
    let rows: Vec<BrushPreset> = showcase_rows();
    for (row, opts) in rows.iter().enumerate() {
        let mut style = Tool::Blend.style().with_preset(&(*opts).with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.5; o.dynamics.size.enabled = false })).with_color((250, 250, 245)).with_opacity(0.7);
        style.default_width = 56.0;
        let mut s = Stroke::new(style);
        d.begin_stroke();
        let y0 = 60.0 + row as f64 * (h as f64 - 100.0) / rows.len().max(1) as f64;
        s.add(&mut d, 30.0, y0, 1.0);
        for i in 1..=300 {
            let t = i as f64 / 300.0;
            s.begin_batch();
            s.add(&mut d, 30.0 + (w as f64 - 60.0) * t, y0 + 22.0 * (t * 9.0).sin(), 1.0);
            s.end_batch(&mut d);
        }
        s.finish(&mut d);
        d.end_stroke();
    }
    let mut px = vec![0u8; (w * h * 4) as usize];
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            px[i..i + 4].copy_from_slice(&d.pixel_at(x, y).to_ne_bytes());
        }
    }
    let bytes = gtk4::glib::Bytes::from(&px);
    let tex = gtk4::gdk::MemoryTexture::new(w, h, gtk4::gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, w as usize * 4);
    use gtk4::prelude::TextureExt;
    tex.save_to_png(&out).unwrap();
}

#[test]
fn alpha_lock_keeps_the_layer_shape_wet() {
    // Opaque red, a half-transparent band and an empty part; a locked wet pen and a locked Blend
    // stroke across all three change colours but never an alpha, on both engines.
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::is_ready() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let start = || {
        let mut d = Doc::new(240, 60);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 100, y1: 60 }, crate::tool::pixel(240, 30, 20, 255));
        d.fill_rect(IRect { x0: 100, y0: 0, x1: 160, y1: 60 }, crate::blend::pack_at([10.0, 20.0, 60.0, 128.0], 0.5));
        d
    };
    let lock = |o: &mut BrushPreset| o.ink.alpha_lock = crate::blend::AlphaLock::On;
    let styles = [wet_pen(lock), blend_style(BrushPreset::default().with(lock))];
    let engines: &[bool] = if crate::gpu::is_ready() { &[false, true] } else { &[false] };
    for &gpu in engines {
        for (which, style) in ["wet pen", "blend"].iter().zip(&styles) {
            force_gpu_for_tests(Some(gpu));
            let mut d = start();
            let mut s = Stroke::new(*style);
            d.begin_stroke();
            for i in 0..=44 {
                s.add(&mut d, 10.0 + 5.0 * i as f64, 30.0, 1.0);
            }
            s.finish(&mut d);
            d.end_stroke();
            force_gpu_for_tests(None);
            let before = start();
            let mut changed = 0;
            for y in 0..60 {
                for x in 0..240 {
                    let (a, b) = (before.pixel_at(x, y).to_ne_bytes(), d.pixel_at(x, y).to_ne_bytes());
                    assert_eq!(a[3], b[3], "alpha at ({x}, {y}) changed (gpu {gpu}, {which})");
                    changed += (a != b) as i32;
                }
            }
            assert!(changed > 500, "the stroke painted (gpu {gpu}, {which}): {changed} pixels");
        }
    }
}
