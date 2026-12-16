//! Tests of colour parsing, the wheel geometry and the gamut.

use super::*;

/// A wheel of the size the picker started with, and a big one.
fn wheels() -> [Geo; 2] {
    [Geo::new(WHEEL_DEFAULT, WHEEL_DEFAULT * RING_FRAC), Geo::new(560.0, 560.0 * RING_FRAC)]
}

#[test]
fn ring_hits_and_hue_from_angle() {
    for geo in wheels() {
        let c = geo.size / 2.0;
        assert!(geo.on_ring((c + (geo.ring_in + geo.ring_out) / 2.0, c)));
        assert!(!geo.on_ring((c, c)));
        assert!(geo.hue_at((c + 50.0, c)).abs() < 1e-9); // east = red
        assert!((geo.hue_at((c, c + 50.0)) - 0.25).abs() < 1e-9); // south, clockwise on screen
        assert!((geo.hue_at((c - 50.0, c)) - 0.5).abs() < 1e-9);
        // The hue marker sits where that hue is read back.
        for hue in [0.0, 0.2, 0.7] {
            assert!((geo.hue_at(geo.ring_point(hue)) - hue).abs() < 1e-9);
        }
    }
}

#[test]
fn oklch_roundtrips_and_knows_its_landmarks() {
    for r in (0..=255).step_by(15) {
        for g in (0..=255).step_by(15) {
            for b in (0..=255).step_by(15) {
                let rgb = (r as u8, g as u8, b as u8);
                let (l, c, h) = rgb_to_oklch(rgb);
                assert_eq!(oklch_to_rgb(l, c, h), rgb, "{rgb:?}");
            }
        }
    }
    let (l, c, h) = rgb_to_oklch((255, 0, 0));
    assert!((l - 0.628).abs() < 1e-3 && (c - 0.2577).abs() < 1e-3 && (h * 360.0 - 29.23).abs() < 0.05);
    let (l, c, _) = rgb_to_oklch((255, 255, 255));
    assert!((l - 1.0).abs() < 1e-3 && c < 1e-3);
    assert_eq!(oklch_to_rgb(0.0, 0.0, 0.3), (0, 0, 0));
}

#[test]
fn max_chroma_is_the_gamut_edge() {
    for l in [0.1, 0.3, 0.5, 0.75, 0.9] {
        for h in [0.0, 0.1, 0.35, 0.6, 0.85] {
            let m = max_chroma(l, h);
            assert!((0.0..=CMAX).contains(&m));
            assert!(in_gamut(oklch_to_linear(l, m, h)), "{l} {h}");
            if m < CMAX {
                assert!(!in_gamut(oklch_to_linear(l, m + 0.01, h)), "{l} {h}");
            }
        }
    }
}

#[test]
fn square_maps_lightness_and_chroma_to_points_and_back() {
    for geo in wheels() {
        for cmax in [0.1, 0.2, CMAX] {
            for (l, c) in [(0.0, 0.0), (1.0, 0.0), (0.5, 0.05), (0.9, cmax), (0.3, 0.02)] {
                let (l2, c2) = geo.lc_at(geo.lc_point(l, c, cmax), cmax);
                assert!((l - l2).abs() < 1e-9 && (c - c2).abs() < 1e-9);
            }
        }
        // The square sits inside the ring.
        let (left, top, side) = geo.square();
        let m = geo.size / 2.0;
        for (x, y) in [(left, top), (left + side, top), (left, top + side), (left + side, top + side)] {
            assert!((x - m).hypot(y - m) < geo.ring_in);
        }
        // Dragging far outside still gives a valid lightness and chroma.
        let (l, c) = geo.lc_at((-900.0, 900.0), 0.2);
        assert!((0.0..=1.0).contains(&l) && (0.0..=0.2).contains(&c));
    }
}

#[test]
fn dragging_far_out_snaps_to_the_most_saturated_colour() {
    for geo in wheels() {
        let (left, top, side) = geo.square();
        for i in 0..24 {
            let hue = i as f64 / 24.0;
            let cusp = cusp_chroma(hue);
            let cmax = plane_range(hue);
            // Far out to the right, at the cusp's height give or take a wobble: the cusp.
            let (cl, _) = gamut_outline(hue).into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
            let y = top + (1.0 - cl) * side;
            for wobble in [-30.0, -5.0, 0.0, 5.0, 30.0] {
                let (l, c) = geo.pick_lc((left + side * 4.0, y + wobble), hue);
                let shown = c.min(max_chroma(l, hue));
                assert!((l - cl).abs() < 1e-6, "hue {hue} wobble {wobble}: l {l} vs {cl}");
                assert!(shown >= cusp - 1e-3, "hue {hue}: {shown} < {cusp}");
            }
            // Inside the gamut nothing changes.
            let p = geo.lc_point(0.5, max_chroma(0.5, hue) * 0.5, cmax);
            let (l, c) = geo.pick_lc(p, hue);
            assert!((l - 0.5).abs() < 1e-9 && (c - max_chroma(0.5, hue) * 0.5).abs() < 1e-9);
            // Far left: grey, at the pointer's lightness.
            let (l, c) = geo.pick_lc((left - 200.0, top + 0.25 * side), hue);
            assert!((l - 0.75).abs() < 1e-6 && c == 0.0, "hue {hue}: {l} {c} {:?}", gamut_outline(hue).last());
        }
    }
}

#[test]
fn the_square_always_holds_the_whole_gamut_of_its_hue() {
    for i in 0..72 {
        let hue = i as f64 / 72.0;
        let range = plane_range(hue);
        assert!((0.05..=CMAX).contains(&range));
        for j in 0..=40 {
            let l = j as f64 / 40.0;
            assert!(max_chroma(l, hue) <= range + 1e-9, "hue {hue} l {l}");
        }
        // ...and is not a much bigger square than it needs to be (unless it is a grey-ish hue).
        assert!(range <= cusp_chroma(hue) * 1.06 + 1e-9);
    }
}

#[test]
fn parallel_rows_match_a_plain_loop() {
    let (stride, rows) = (64usize, 300usize);
    let paint = |y: usize, row: &mut [u8]| {
        for (x, b) in row.iter_mut().enumerate() {
            *b = (y * 31 + x * 7) as u8;
        }
    };
    let mut a = vec![0u8; stride * rows];
    let mut b = vec![0u8; stride * rows];
    fill_rows(&mut a, stride, 20..rows - 5, paint);
    for y in 20..rows - 5 {
        paint(y, &mut b[y * stride..(y + 1) * stride]);
    }
    assert_eq!(a, b);
    // Rows outside the range stay as they were, and an empty or too-big range does nothing.
    assert!(a[..20 * stride].iter().all(|&v| v == 0));
    fill_rows(&mut a, stride, 5..5, paint);
    fill_rows(&mut a, stride, 0..rows + 10, |_, _| panic!("out of range"));
}

#[test]
fn typed_and_pasted_colours_are_understood() {
    let rgb = |r, g, b| Some(Parsed::Rgb((r, g, b)));
    assert_eq!(parse_color("#FF8000"), rgb(255, 128, 0));
    assert_eq!(parse_color("  ff8000 "), rgb(255, 128, 0));
    assert_eq!(parse_color("#f80"), rgb(255, 136, 0));
    assert_eq!(parse_color("#ff8000cc"), rgb(255, 128, 0)); // alpha ignored
    for bad in ["", "#", "#ff80", "#gg0000", "red", "#1234567", "oklch()", "oklch(1 2)"] {
        assert_eq!(parse_color(bad), None, "{bad:?}");
    }
    let ok = |text: &str| match parse_color(text) {
        Some(Parsed::Oklch(l, c, h)) => (l, c, h * 360.0),
        other => panic!("{text:?} -> {other:?}"),
    };
    let near = |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9 && (a.2 - b.2).abs() < 1e-6;
    assert!(near(ok("oklch(0.7 0.15 150)"), (0.7, 0.15, 150.0)));
    assert!(near(ok("OKLCH(70% 0.15 150deg)"), (0.7, 0.15, 150.0)));
    assert!(near(ok("oklch(0.7, 0.15, 150)"), (0.7, 0.15, 150.0)));
    assert!(near(ok("oklch(0.7 0.15 150 / 0.5)"), (0.7, 0.15, 150.0)));
    assert!(near(ok("0.7 0.15 150"), (0.7, 0.15, 150.0)));
    assert!(near(ok("oklch(0.7 37.5% 0.25turn)"), (0.7, 0.15, 90.0)));
    assert!(near(ok("oklch(0.7 0.15 -30)"), (0.7, 0.15, 330.0)));
    assert!(near(ok("oklch(0.7 0.15 100grad)"), (0.7, 0.15, 90.0)));
    // What we show is what we read back.
    let text = format_oklch(0.628, 0.258, 29.2 / 360.0);
    assert!(near(ok(&text), (0.628, 0.258, 29.2)));
}
