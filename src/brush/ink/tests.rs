//! Tests of the ink engine: coverage, flow and opacity, blend modes, gaps, and the GPU path
//! against the CPU.

use super::*;
use crate::brush::dynamics::Sample;
use crate::blend::{AlphaLock, BlendMode};
use crate::tool::Tool;
use crate::brush::preset::{BrushDirection, BrushPreset};
use super::super::engine::force_gpu_for_tests;
use super::super::stroke::Stroke;

fn stroke_of(opts: BrushPreset) -> (Doc, Stroke) {
    let mut d = Doc::new(200, 200);
    d.begin_stroke();
    (d, Stroke::new(Tool::Pen.style().with_preset(&opts)))
}

#[test]
fn a_round_dab_leaves_the_corners_of_its_square_alone() {
    let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| o.tip.roundness = 1.0));
    s.add(&mut d, 100.0, 100.0, 1.0); // full pressure: 20 px, from (90, 90) to (110, 110)
    let ink = s.style().pixel;
    assert_eq!(d.pixel_at(100, 100), ink);
    assert_eq!(d.pixel_at(90, 100), ink, "the middle of an edge is in");
    assert_eq!(d.pixel_at(90, 90), 0, "the corner is not");
    assert_eq!(d.pixel_at(109, 109), 0);
}

#[test]
fn changing_brush_size_during_a_stroke_updates_the_next_segment() {
    let (mut d, mut s) = stroke_of(BrushPreset::default());
    s.add(&mut d, 40.0, 40.0, 1.0);
    let widened = s.style().scaled(2.0);
    s.set_style(widened);
    s.add(&mut d, 80.0, 40.0, 1.0);

    let ink = s.style().pixel;
    // The second sample uses a 40px brush rather than the original 20px brush.
    assert_eq!(d.pixel_at(80, 25), ink);
    assert_eq!(d.pixel_at(80, 15), 0);
}

#[test]
fn a_soft_dab_fades_towards_its_edge() {
    let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.0 }));
    s.add(&mut d, 100.0, 100.0, 1.0);
    let a = |x: i32| d.pixel_at(x, 100).to_ne_bytes()[3];
    assert!(a(100) > a(104) && a(104) > a(107) && a(107) > a(109), "{} {} {} {}", a(100), a(104), a(107), a(109));
    assert!(a(100) >= 250);
}


#[test]
fn a_soft_brush_keeps_fractional_position_at_its_edge() {
    let opts = BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.0 });
    let (mut d, mut s) = stroke_of(opts);
    s.add(&mut d, 100.25, 100.5, 1.0);
    let alpha = |x: i32| d.pixel_at(x, 100).to_ne_bytes()[3];
    assert_eq!(alpha(90), 0, "the fractional edge should not snap outwards");
    assert!(alpha(91) > 0 && alpha(91) < 255, "the first covered pixel should be antialiased");
    assert!(alpha(100) >= 254, "the core is (all but) solid: {}", alpha(100));
}

#[test]
fn disabling_contour_smoothing_keeps_hard_edge_coverage_binary() {
    let dab = Dab { x: 10.55, y: 10.5, size: 10.0, strength: 1.0, angle: 0.0, flow: 1.0 };
    let rect = IRect { x0: 10, y0: 10, x1: 16, y1: 11 };
    for roundness in [0.5, 1.0] {
        let coverage_at_edge = |contour_smoothing| {
            let style = Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = roundness; o.tip.hardness = 1.0; o.tip.contour_smoothing = contour_smoothing; o.dynamics.size.enabled = false }));
            let mut mask = None;
            let mut out = Vec::new();
            coverage(&style, &dab, 10, rect, &mut mask, &mut out);
            out[5]
        };

        let smoothed = coverage_at_edge(true);
        let crisp = coverage_at_edge(false);
        assert!(smoothed > 0.0 && smoothed < 1.0, "roundness {roundness}: {smoothed}");
        assert_eq!(crisp, 1.0, "roundness {roundness}: a covered pixel must remain fully opaque");
    }
}

#[test]
fn opacity_follows_the_pressure() {
    let opts = BrushPreset::default().with(|o| { o.dynamics.opacity.enabled = true; o.dynamics.opacity.range = Some((0.0, 1.0)) });
    let (mut d, mut s) = stroke_of(opts);
    s.add(&mut d, 50.0, 50.0, 0.5); // half the pressure: half the opacity
    // (Rounding is dithered, so 127.5 may land on either side.)
    let a = d.pixel_at(50, 50).to_ne_bytes()[3];
    assert!((a as i32 - 128).abs() <= 1, "{a}");
    let (mut d, mut s) = stroke_of(opts);
    s.add(&mut d, 50.0, 50.0, 1.0);
    assert_eq!(d.pixel_at(50, 50).to_ne_bytes()[3], 255);
}

#[test]
fn a_still_brush_that_grows_is_stamped_at_once() {
    // Pressing harder without moving (or resizing mid-stroke) shows the bigger brush right
    // away, not on the next movement.
    let mut d = Doc::new(200, 200);
    d.begin_stroke();
    let style = Tool::Pen.style().scaled(3.0).with_preset(&BrushPreset::default().with(|o| o.tip.hardness = 0.5));
    let (small, big) = (style.width(&Sample::at(0.1)), style.width(&Sample::at(1.0)));
    assert!(big > small + 8.0, "{small} {big}");
    let probe = (100.0 + (small + big) * 0.25) as i32; // between the two edges
    let mut s = Stroke::new(style);
    s.add(&mut d, 100.0, 100.0, 0.1);
    s.finish(&mut d);
    assert_eq!(d.pixel_at(probe, 100).to_ne_bytes()[3], 0);
    s.add(&mut d, 100.0, 100.0, 1.0);
    s.finish(&mut d);
    assert!(d.pixel_at(probe, 100).to_ne_bytes()[3] > 0);
    // A resize mid-stroke, with the pointer still: `restamp` shows it.
    let bigger = Tool::Pen.style().scaled(5.0).with_preset(&BrushPreset::default().with(|o| o.tip.hardness = 0.5));
    let far = (100.0 + (big + bigger.width(&Sample::at(1.0))) * 0.25) as i32;
    assert_eq!(d.pixel_at(far, 100).to_ne_bytes()[3], 0);
    s.set_style(bigger);
    s.restamp(&mut d);
    s.finish(&mut d);
    assert!(d.pixel_at(far, 100).to_ne_bytes()[3] > 0);
}

#[test]
fn overlapping_dabs_do_not_build_up() {
    // A stroke at 50% opacity is 50% everywhere, however many dabs overlap.
    let mut d = Doc::new(200, 200);
    d.begin_stroke();
    let mut s = Stroke::new(Tool::Pen.style().with_opacity(0.5).with_preset(&BrushPreset::default().with(|o| o.tip.roundness = 1.0)));
    for i in 0..40 {
        s.add(&mut d, 60.0 + i as f64, 100.0, 1.0);
    }
    let a = d.pixel_at(80, 100).to_ne_bytes()[3];
    assert!((a as i32 - 128).abs() <= 2, "{a}");
}

#[test]
fn a_square_that_follows_the_stroke_turns_with_it() {
    let opts = BrushPreset::default().with(|o| { o.dynamics.size.enabled = false; o.tip.direction = BrushDirection::Follow });
    // Moving along a 45 degree diagonal, the 8 px square turns with it, so its sides run
    // along the line and the band it paints is 8 px wide instead of the upright square's
    // 8 * sqrt(2).
    let (mut d, mut s) = stroke_of(opts);
    s.add(&mut d, 40.0, 40.0, 1.0);
    for i in 1..=40 {
        s.add(&mut d, 40.0 + i as f64, 40.0 + i as f64, 1.0);
    }
    let ink = s.style().pixel;
    assert_eq!(d.pixel_at(60, 60), ink, "the line itself is painted");
    // Upright, the same stroke paints a wider band along the diagonal.
    let (mut u, mut us) = stroke_of(BrushPreset::default().with(|o| o.dynamics.size.enabled = false));
    us.add(&mut u, 40.0, 40.0, 1.0);
    for i in 1..=40 {
        us.add(&mut u, 40.0 + i as f64, 40.0 + i as f64, 1.0);
    }
    let count = |doc: &Doc| (0..200).flat_map(|y| (0..200).map(move |x| (x, y))).filter(|&(x, y)| doc.pixel_at(x, y) != 0).count();
    assert!(count(&d) < count(&u), "{} vs {}", count(&d), count(&u));
}

#[test]
fn a_random_direction_still_paints_a_gapless_line() {
    let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.dynamics.size.enabled = false; o.tip.direction = BrushDirection::Random }));
    s.add(&mut d, 20.0, 100.0, 1.0);
    s.add(&mut d, 180.0, 100.0, 1.0);
    assert!((20..=180).all(|x| d.pixel_at(x, 100) != 0));
}

#[test]
fn a_round_brush_ignores_the_direction() {
    let paint = |direction| {
        let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.direction = direction }));
        s.add(&mut d, 30.0, 30.0, 1.0);
        s.add(&mut d, 90.0, 70.0, 1.0);
        (0..200).flat_map(|y| (0..200).map(move |x| (x, y))).map(|(x, y)| d.pixel_at(x, y)).collect::<Vec<_>>()
    };
    let upright = paint(BrushDirection::Fixed);
    assert_eq!(upright, paint(BrushDirection::Random));
    assert_eq!(upright, paint(BrushDirection::Follow));
}

#[test]
fn a_line_has_no_gaps() {
    let (mut d, mut s) = stroke_of(BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.dynamics.size.enabled = false }));
    s.add(&mut d, 20.0, 100.0, 1.0);
    s.add(&mut d, 180.0, 100.0, 1.0); // one long jump
    assert!((20..=180).all(|x| d.pixel_at(x, 100) != 0));
}

fn alpha_at(d: &Doc, x: i32, y: i32) -> u8 {
    d.pixel_at(x, y).to_ne_bytes()[3]
}

fn round(opts: BrushPreset) -> BrushPreset {
    opts.with(|o| { o.tip.roundness = 1.0; o.dynamics.size.enabled = false })
}

#[test]
fn flow_below_one_builds_up_and_lower_flow_is_lighter() {
    let paint = |flow: f64| {
        let (mut d, mut s) = stroke_of(round(BrushPreset::default().with(|o| o.ink.flow = flow)));
        for i in 0..60 {
            s.add(&mut d, 60.0 + i as f64, 100.0, 1.0);
        }
        alpha_at(&d, 90, 100)
    };
    let (full, mid, low) = (paint(1.0), paint(0.3), paint(0.1));
    assert_eq!(full, 255);
    assert!(mid > 100 && mid < 255, "{mid}");
    assert!(low < mid, "{low} {mid}");
}

#[test]
fn opacity_caps_a_stroke_whatever_the_flow() {
    let mut d = Doc::new(200, 200);
    d.begin_stroke();
    let style = Tool::Pen.style().with_opacity(0.4).with_preset(&round(BrushPreset::default().with(|o| o.ink.flow = 0.2)));
    let mut s = Stroke::new(style);
    for i in 0..200 {
        s.add(&mut d, 20.0 + i as f64 * 0.5, 100.0, 1.0);
        s.add(&mut d, 20.0 + i as f64 * 0.5, 101.0, 1.0);
    }
    let a = alpha_at(&d, 70, 100) as i32;
    assert!(a <= 103, "40% of 255 is 102; got {a}");
    assert!(a > 60, "{a}");
}

#[test]
fn multiply_does_not_multiply_twice_where_a_stroke_overlaps_itself() {
    let mut d = Doc::white(200, 200);
    d.begin_stroke();
    let style = Tool::Pen.style().with_color((128, 128, 128)).with_preset(&round(BrushPreset::default().with(|o| o.ink.mode = BlendMode::Multiply)));
    let mut s = Stroke::new(style);
    for i in 0..80 {
        s.add(&mut d, 50.0 + i as f64 * 0.5, 100.0, 1.0);
        s.add(&mut d, 90.0 - i as f64 * 0.5, 100.0, 1.0);
    }
    let [r, g, b, a] = d.pixel_at(70, 100).to_ne_bytes();
    // White times grey is the grey, once: not 64.
    assert!(a == 255 && (r as i32 - 128).abs() <= 1 && (g as i32 - 128).abs() <= 1 && (b as i32 - 128).abs() <= 1, "{r} {g} {b} {a}");
    assert_eq!(d.pixel_at(5, 5), crate::tool::pixel(255, 255, 255, 255), "elsewhere is untouched");
}

#[test]
fn lock_alpha_never_paints_on_blank_paper_and_behind_never_covers() {
    let red = crate::tool::pixel(220, 30, 30, 255);
    let blue = (20u8, 40u8, 220u8);
    let run = |mode: BlendMode, lock: AlphaLock| {
        let mut d = Doc::new(200, 100);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 100, y1: 100 }, red);
        d.begin_stroke();
        let mut s = Stroke::new(Tool::Pen.style().with_color(blue).with_preset(&round(BrushPreset::default().with(|o| (o.ink.mode, o.ink.alpha_lock) = (mode, lock)))));
        s.add(&mut d, 60.0, 50.0, 1.0);
        s.add(&mut d, 140.0, 50.0, 1.0);
        d
    };
    let lock = run(BlendMode::Normal, AlphaLock::On);
    assert_eq!(lock.pixel_at(80, 50).to_ne_bytes()[3], 255);
    assert_ne!(lock.pixel_at(80, 50), red, "paint went onto the paint");
    assert_eq!(lock.pixel_at(130, 50), 0, "and none onto the empty paper");
    let reverse = run(BlendMode::Normal, AlphaLock::Inverse);
    assert_eq!(reverse.pixel_at(80, 50), red, "reverse lock leaves the paint alone");
    assert_eq!(reverse.pixel_at(130, 50), crate::tool::pixel(20, 40, 220, 255), "and paints the empty paper");
    let behind = run(BlendMode::Behind, AlphaLock::Off);
    assert_eq!(behind.pixel_at(80, 50), red, "behind leaves what is there");
    assert_eq!(behind.pixel_at(130, 50), crate::tool::pixel(20, 40, 220, 255), "and fills what is empty");
}

#[test]
fn a_wide_spacing_leaves_gaps_and_a_default_spacing_does_not() {
    let line = |spacing: f64| {
        let (mut d, mut s) = stroke_of(round(BrushPreset::default().with(|o| o.tip.spacing = spacing)));
        s.add(&mut d, 20.0, 100.0, 1.0);
        s.add(&mut d, 180.0, 100.0, 1.0);
        d
    };
    let dotted = line(1.5);
    assert_ne!(dotted.pixel_at(20, 100), 0);
    assert_eq!(dotted.pixel_at(26, 100), 0, "between two dots");
    assert_ne!(dotted.pixel_at(32, 100), 0);
    let solid = line(0.3);
    assert!((20..=180).all(|x| solid.pixel_at(x, 100) != 0));
}

#[test]
fn the_line_does_not_depend_on_how_often_the_pointer_was_sampled() {
    let opts = round(BrushPreset::default().with(|o| { o.tip.hardness = 0.3; o.ink.flow = 0.5 }));
    let (mut a, mut sa) = stroke_of(opts);
    sa.add(&mut a, 30.0, 100.0, 1.0);
    sa.add(&mut a, 130.0, 100.0, 1.0);
    let (mut b, mut sb) = stroke_of(opts);
    for i in 0..=100 {
        sb.add(&mut b, 30.0 + i as f64, 100.0, 1.0);
    }
    let worst = (80..120)
        .flat_map(|y| (20..140).map(move |x| (x, y)))
        .map(|(x, y)| (alpha_at(&a, x, y) as i32 - alpha_at(&b, x, y) as i32).abs())
        .max()
        .unwrap();
    assert!(worst <= 2, "stamps at exact distances: {worst}");
}

#[test]
fn a_soft_low_opacity_stroke_has_no_rings() {
    // At 10% opacity there are only 26 alpha levels; dithering must still make the falloff
    // smooth, with neighbouring pixels never jumping by more than a couple of levels.
    let mut d = Doc::new(200, 200);
    d.begin_stroke();
    let style = Tool::Pen.style().with_opacity(0.1).scaled(8.0).with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.0; o.dynamics.size.enabled = false }));
    let mut s = Stroke::new(style);
    s.add(&mut d, 100.0, 100.0, 1.0);
    // (With a compute device ready, which another test may have started, this brush is on
    // the GPU and its pixels arrive asynchronously.)
    s.finish(&mut d);
    let row: Vec<i32> = (40..=100).map(|x| alpha_at(&d, x, 100) as i32).collect();
    assert!(row.windows(2).all(|w| (w[1] - w[0]).abs() <= 3), "{row:?}");
    assert!(*row.last().unwrap() >= 24 && row[0] <= 1, "{row:?}");
}

#[test]
fn gpu_brush_readback_may_lag_without_changing_the_picture() {
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::is_ready() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if !crate::gpu::is_ready() {
        eprintln!("no compute device: skipping the GPU brush readback comparison");
        return;
    }
    let paint = |wait_every_event: bool| {
        force_gpu_for_tests(Some(true));
        let mut d = Doc::new(640, 240);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 640, y1: 240 }, crate::tool::pixel(30, 160, 90, 255));
        let mut style = Tool::Pen.style().with_preset(&BrushPreset::default());
        style.dynamics.size.enabled = false;
        style.default_width = 96.0; // well over the GPU threshold
        let mut s = Stroke::new(style);
        d.begin_stroke();
        s.add(&mut d, 60.0, 120.0, 0.4);
        // A weaving path that overlaps itself, so rows are repainted by several submits and
        // the order the results are applied in matters.
        for i in 1..=120 {
            let t = i as f64 / 120.0;
            s.begin_batch();
            s.add(&mut d, 60.0 + 520.0 * t, 120.0 + 70.0 * (t * 9.0).sin(), 0.4 + 0.6 * t);
            s.end_batch(&mut d);
            if wait_every_event {
                s.finish(&mut d);
            }
        }
        s.finish(&mut d);
        assert!(!s.has_pending(), "finish leaves nothing in flight");
        d.end_stroke();
        force_gpu_for_tests(None);
        d
    };
    let (lagging, waited) = (paint(false), paint(true));
    for y in 0..240 {
        for x in 0..640 {
            assert_eq!(lagging.pixel_at(x, y), waited.pixel_at(x, y), "pixel ({x}, {y})");
        }
    }
}

/// Black glazed over white `n` times at `opacity`, on the GPU or the CPU: the middle pixel.
fn glaze(opacity: f64, n: i32, gpu: bool) -> u8 {
    force_gpu_for_tests(Some(gpu));
    let mut d = Doc::white(160, 120);
    let mut style = Tool::Pen.style().with_color((0, 0, 0)).with_opacity(opacity)
        .with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.dynamics.size.enabled = false; o.dynamics.opacity.enabled = false }));
    style.default_width = 96.0; // over the GPU threshold
    for _ in 0..n {
        d.begin_stroke();
        let mut s = Stroke::new(style);
        for i in 0..20 {
            s.add(&mut d, 70.0 + i as f64, 60.0, 1.0);
        }
        s.finish(&mut d);
        d.end_stroke();
    }
    force_gpu_for_tests(None);
    d.pixel_at(80, 60).to_ne_bytes()[0]
}

#[test]
fn a_faint_glaze_reaches_its_colour() {
    // Rounding to nearest in every stroke stalled this at 25: a 2% step under half a level
    // was dropped every time. The moving threshold makes the strokes add up as they would
    // exactly (`blend::threshold`).
    let exact = 255.0 * 0.98f64.powi(150);
    let got = glaze(0.02, 150, false) as f64;
    assert!((got - exact).abs() <= 2.0, "got {got}, exact {exact:.1}");
    crate::gpu::initialize_async();
    for _ in 0..100 {
        if crate::gpu::is_ready() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    if crate::gpu::is_ready() {
        assert_eq!(glaze(0.02, 150, true) as f64, got, "the GPU rounds where the CPU does");
    }
}
