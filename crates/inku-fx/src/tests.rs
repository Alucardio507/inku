//! Tests of the effects: what each does to known pictures, and its edge cases.

use super::*;

fn opaque(r: u8, g: u8, b: u8) -> u32 {
    u32::from_ne_bytes([r, g, b, 255])
}

fn params(kind: EffectKind, set: &[(&'static str, Value)]) -> Params {
    let mut p = Params::defaults(kind.params());
    for &(k, v) in set {
        p.set(k, v);
    }
    p
}

#[test]
fn every_when_names_a_real_choice() {
    for kind in EffectKind::ALL {
        for def in kind.params() {
            if let Some((key, _)) = def.when {
                let other = kind.params().iter().find(|d| d.key == key).expect("the choice exists");
                assert!(matches!(other.kind, Kind::Choice { .. }), "{} depends on a choice", def.key);
            }
        }
    }
}

#[test]
fn the_menu_lists_every_group_in_one_run() {
    let mut met: Vec<&Group> = EffectKind::ALL.iter().map(|k| k.group()).collect();
    met.dedup();
    assert_eq!(met, GROUPS.iter().collect::<Vec<_>>());
}

#[test]
fn a_search_finds_effects_by_other_words() {
    let best = |query: &str| {
        let found = EffectKind::ALL.into_iter().filter_map(|k| k.find(query).map(|rank| (rank, k)));
        found.min_by_key(|(rank, _)| *rank).map(|(_, k)| k)
    };
    for (query, kind) in [
        ("blur", EffectKind::Blur),
        ("Motion", EffectKind::Blur),
        ("grayscale", EffectKind::Mono),
        ("posterize", EffectKind::Posterise),
        ("selective color", EffectKind::Selective),
        ("chromatic aberration", EffectKind::RgbShift),
        ("rgb shi", EffectKind::RgbShift),
    ] {
        assert_eq!(best(query), Some(kind), "{query}");
    }
    assert_eq!(best("zzz"), None);
    assert_eq!(EffectKind::ALL.into_iter().filter(|k| k.find("").is_some()).count(), EffectKind::ALL.len());
}

#[test]
fn blurring_flat_colour_changes_nothing() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let px = vec![opaque(200, 100, 50); 40 * 30];
    for technique in 0..4 {
        let p = params(
            EffectKind::Blur,
            &[("technique", Value::Index(technique)), ("radius", Value::Num(5.0)), ("angle", Value::Num(33.0))],
        );
        assert_eq!(EffectKind::Blur.run(&p, 40, 30, px.clone()), px, "technique {technique}");
    }
}

#[test]
fn a_blur_spreads_a_dot_and_keeps_its_total() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (31, 31);
    let mut px = vec![0u32; w * h];
    px[15 * w + 15] = opaque(255, 255, 255);
    let p = params(EffectKind::Blur, &[("technique", Value::Index(1)), ("radius", Value::Num(2.0))]);
    let out = EffectKind::Blur.run(&p, w, h, px);
    assert_eq!(out[15 * w + 15].to_ne_bytes()[3], (255.0f32 / 25.0).round() as u8);
    assert!(out[13 * w + 13].to_ne_bytes()[3] > 0 && out[12 * w + 12] == 0);
}

#[test]
fn gaussian_boxes_are_odd_widths_near_the_deviation() {
    let r = gaussian_boxes(10.0);
    let var: f64 = r.iter().map(|&r| ((2 * r + 1) as f64).powi(2).mul_add(1.0, -1.0) / 12.0).sum();
    assert!((var.sqrt() - 10.0).abs() < 0.5, "got {}", var.sqrt());
}

#[test]
fn black_and_white_dithering_only_makes_black_and_white() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (32, 32);
    let px: Vec<u32> = (0..w * h).map(|i| { let v = (i % w * 255 / (w - 1)) as u8; opaque(v, v, v) }).collect();
    for method in 0..12 {
        let p = params(EffectKind::Dither, &[("method", Value::Index(method))]);
        let out = EffectKind::Dither.run(&p, w, h, px.clone());
        assert!(out.iter().all(|&v| v == opaque(0, 0, 0) || v == opaque(255, 255, 255)), "method {method}");
    }
}

#[test]
fn dithering_leaves_transparent_pixels_transparent() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let px = vec![0u32; 16 * 16];
    let p = params(EffectKind::Dither, &[]);
    assert_eq!(EffectKind::Dither.run(&p, 16, 16, px.clone()), px);
}

#[test]
fn sorting_a_whole_row_orders_it() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let px: Vec<u32> = [90u8, 10, 200, 50].iter().map(|&v| opaque(v, v, v)).collect();
    let p = params(EffectKind::PixelSort, &[("mode", Value::Index(0))]);
    let out = EffectKind::PixelSort.run(&p, 4, 1, px);
    let v: Vec<u8> = out.iter().map(|p| p.to_ne_bytes()[0]).collect();
    assert_eq!(v, vec![10, 50, 90, 200]);
}

#[test]
fn gravity_piles_pixels_at_the_bottom_in_order() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (1, 6);
    let mut px = vec![0u32; h];
    px[0] = opaque(1, 1, 1);
    px[2] = opaque(2, 2, 2);
    let p = params(EffectKind::Gravity, &[("direction", Value::Num(270.0))]);
    let out = EffectKind::Gravity.run(&p, w, h, px);
    assert_eq!(out, vec![0, 0, 0, 0, opaque(1, 1, 1), opaque(2, 2, 2)]);
    let p = params(EffectKind::Gravity, &[("direction", Value::Num(90.0))]);
    let mut px = vec![0u32; h];
    px[5] = opaque(9, 9, 9);
    assert_eq!(EffectKind::Gravity.run(&p, w, h, px)[0], opaque(9, 9, 9));
}

#[test]
fn partial_gravity_never_overlaps_pixels() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let h = 40;
    let px: Vec<u32> = (0..h).map(|i| if i % 3 == 0 { opaque(i as u8 + 1, 0, 0) } else { 0 }).collect();
    let count = px.iter().filter(|&&v| v != 0).count();
    for amount in [10.0, 33.0, 50.0, 77.0, 100.0] {
        let p = params(EffectKind::Gravity, &[("amount", Value::Num(amount))]);
        let out = EffectKind::Gravity.run(&p, 1, h, px.clone());
        assert_eq!(out.iter().filter(|&&v| v != 0).count(), count, "amount {amount}");
    }
}

#[test]
fn erosion_shrinks_an_opaque_block_and_dilation_grows_it() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (11, 11);
    let mut px = vec![0u32; w * h];
    for y in 3..8 {
        for x in 3..8 {
            px[y * w + x] = opaque(255, 255, 255);
        }
    }
    let set = [("object", Value::Index(2)), ("shape", Value::Index(1)), ("radius", Value::Num(1.0))];
    let mut eroded = params(EffectKind::Erosion, &set);
    eroded.set("operation", Value::Index(0));
    let out = EffectKind::Erosion.run(&eroded, w, h, px.clone());
    assert_eq!(out.iter().filter(|&&v| v != 0).count(), 9);
    let mut grown = params(EffectKind::Erosion, &set);
    grown.set("operation", Value::Index(1));
    let out = EffectKind::Erosion.run(&grown, w, h, px);
    assert_eq!(out.iter().filter(|&&v| v != 0).count(), 49);
}

#[test]
fn every_effect_runs_with_its_defaults() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (23, 17);
    let px: Vec<u32> = (0..w * h)
        .map(|i| if i % 7 == 0 { 0 } else { opaque((i * 5 % 256) as u8, (i * 11 % 256) as u8, (i * 3 % 256) as u8) })
        .collect();
    for kind in EffectKind::ALL {
        let out = kind.run(&params(kind, &[]), w, h, px.clone());
        assert_eq!(out.len(), w * h, "{}", kind.name());
    }
}

#[test]
fn any_angle_moves_every_pixel_exactly_once() {
    let (w, h) = (13, 9);
    let px: Vec<u32> = (0..w * h).map(|i| opaque((i % 250) as u8 + 1, (i / 250) as u8, 0)).collect();
    for angle in [0.0, 17.0, 45.0, 90.0, 123.0, 180.0, 270.0, 333.0] {
        let same = run_along(&px, w, h, angle, |_, i, o| o.copy_from_slice(i));
        assert_eq!(same, px, "angle {angle}");
        let mut flipped = run_along(&px, w, h, angle, |_, i, o| {
            for (d, s) in o.iter_mut().zip(i.iter().rev()) {
                *d = *s;
            }
        });
        let mut sorted = px.clone();
        sorted.sort();
        flipped.sort();
        assert_eq!(sorted, flipped, "angle {angle}");
    }
}

#[test]
fn cancelled_effect_does_not_return_a_partial_output() {
    let token = inku_core::compute::CancellationToken::new();
    token.cancel();
    let source = vec![0x0101_0101; 16 * 16];
    let result = EffectKind::Invert.run_cancellable(&Params::default(), 16, 16, source, &token);
    assert!(result.is_err());
    assert_eq!(result.unwrap_err(), "cancelled");
}

#[test]
fn alpha_threshold_clears_by_opacity() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let px = vec![
        u32::from_ne_bytes([10, 20, 30, 40]),
        u32::from_ne_bytes([64, 32, 0, 128]),
        u32::from_ne_bytes([200, 100, 50, 255]),
    ];
    let below = params(EffectKind::AlphaThreshold, &[("level", Value::Num(50.0))]);
    assert_eq!(EffectKind::AlphaThreshold.run(&below, 3, 1, px.clone()), vec![0, px[1], px[2]]);
    let above = params(EffectKind::AlphaThreshold, &[("level", Value::Num(50.0)), ("remove", Value::Index(1))]);
    assert_eq!(EffectKind::AlphaThreshold.run(&above, 3, 1, px.clone()), vec![px[0], 0, 0]);
    let solid = params(EffectKind::AlphaThreshold, &[("level", Value::Num(50.0)), ("solid", Value::Flag(true))]);
    let out = EffectKind::AlphaThreshold.run(&solid, 3, 1, px.clone());
    assert_eq!(out, vec![0, u32::from_ne_bytes([128, 64, 0, 255]), px[2]]);
    // Level 0 removing below keeps everything.
    let none = params(EffectKind::AlphaThreshold, &[("level", Value::Num(0.0))]);
    assert_eq!(EffectKind::AlphaThreshold.run(&none, 3, 1, px.clone()), px);
}

/// A soft diagonal gradient with sharp-edged squares: something for a codec to get wrong.
fn busy_picture(w: usize, h: usize) -> Vec<u32> {
    (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let square = (x / 6 + y / 6) % 2 == 0;
            let v = ((x + y) * 255 / (w + h)) as u8;
            if square { opaque(v, 255 - v, 40) } else { opaque(230, 30, v) }
        })
        .collect()
}

#[test]
fn jxl_damage_grows_with_the_distance() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (64, 48);
    let px = busy_picture(w, h);
    let error = |out: &[u32]| -> u64 {
        out.iter()
            .zip(&px)
            .map(|(a, b)| a.to_ne_bytes().iter().zip(b.to_ne_bytes()).map(|(&a, b)| a.abs_diff(b) as u64).sum::<u64>())
            .sum()
    };
    let at = |d: f64| error(&EffectKind::Jxl.run(&params(EffectKind::Jxl, &[("distance", Value::Num(d))]), w, h, px.clone()));
    let (light, heavy) = (at(0.5), at(20.0));
    assert!(light > 0, "a lossy pass changes something");
    assert!(heavy > light * 2, "light {light}, heavy {heavy}");
}

#[test]
fn jxl_keeps_the_opacity_and_nothing_shows_through_it() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (40, 32);
    let mut px = busy_picture(w, h);
    for (i, v) in px.iter_mut().enumerate() {
        let a = [0u8, 90, 255][i % 3];
        let c = v.to_ne_bytes();
        *v = u32::from_ne_bytes([c[0].min(a), c[1].min(a), c[2].min(a), a]);
    }
    for crush in [false, true] {
        let p = params(
            EffectKind::Jxl,
            &[("distance", Value::Num(12.0)), ("passes", Value::Num(3.0)), ("alpha", Value::Flag(crush))],
        );
        let out = EffectKind::Jxl.run(&p, w, h, px.clone());
        for (o, s) in out.iter().zip(&px) {
            let (o, s) = (o.to_ne_bytes(), s.to_ne_bytes());
            assert!(o[..3].iter().all(|&c| c <= o[3]), "premultiplied: {o:?}");
            if !crush {
                assert_eq!(o[3], s[3]);
            }
        }
    }
}

#[test]
fn jxl_generations_with_a_drifting_grid_add_up() {
    if !crate::gpu_fx::device_ready() {
        return; // no GPU: effects leave the layer as it was
    }
    let (w, h) = (48, 48);
    let px = busy_picture(w, h);
    let run = |passes: f64| {
        let p = params(EffectKind::Jxl, &[("distance", Value::Num(4.0)), ("passes", Value::Num(passes)), ("drift", Value::Num(3.0))]);
        EffectKind::Jxl.run(&p, w, h, px.clone())
    };
    assert_ne!(run(1.0), run(6.0));
    let empty = vec![0u32; w * h];
    assert_eq!(EffectKind::Jxl.run(&params(EffectKind::Jxl, &[]), w, h, empty.clone()), empty);
}
