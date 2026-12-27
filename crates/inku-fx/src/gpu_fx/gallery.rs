//! The maths effects drawn to look at, on a small landscape (not a check: how they look is a
//! matter of taste): `INKU_FX_GALLERY=dir cargo test -p inku-fx gallery -- --ignored --nocapture`
//! writes `<case>.ppm` there and prints how long each takes on a 4096 px canvas.

use super::tests::{device_ready, params};
use super::*;
use crate::Value::{self, Colour, Flag, Index as I, Num as N};

/// Sky, sun, hills and a flower: flat areas, edges, gradients and strong colours.
fn landscape(w: usize, h: usize) -> Vec<u32> {
    let mut px = Vec::with_capacity(w * h);
    for i in 0..w * h {
        let (x, y) = ((i % w) as f32 / w as f32, (i / w) as f32 / h as f32);
        let mut c = [0.98 - 0.75 * (1.0 - y), 0.55 + 0.1 * y, 0.75 - 0.45 * y];
        if (x - 0.72).hypot((y - 0.27) * h as f32 / w as f32) < 0.09 {
            c = [1.0, 0.93, 0.6];
        }
        for (k, hill) in [[0.36, 0.3, 0.52], [0.16, 0.42, 0.42], [0.1, 0.26, 0.2]].into_iter().enumerate() {
            let k = k as f32;
            if y > 0.52 + 0.14 * k + 0.07 * (x * (7.0 - k) + k * 2.0).sin() {
                c = hill;
            }
        }
        let (fx, fy) = (x - 0.33, (y - 0.5) * h as f32 / w as f32);
        let (r, a) = (fx.hypot(fy), fy.atan2(fx));
        if r < 0.11 + 0.05 * (a * 7.0).cos() {
            c = [0.92, 0.2 + r * 2.0, 0.35];
        }
        if r < 0.035 {
            c = [1.0, 0.85, 0.2];
        }
        let [r, g, b] = c.map(|v| (v.clamp(0.0, 1.0) * 255.0) as u8);
        px.push(u32::from_ne_bytes([r, g, b, 255]));
    }
    px
}

/// Every maths effect in its main settings (also `golden`'s).
pub(super) fn cases() -> Vec<(&'static str, EffectKind, Vec<(&'static str, Value)>)> {
    use EffectKind as E;
    vec![
        ("kaleido-wedge", E::Kaleidoscope, vec![("kind", I(0)), ("shade", N(12.0))]),
        ("kaleido-square", E::Kaleidoscope, vec![("kind", I(1)), ("tile", N(200.0)), ("piece", N(100.0)), ("turn", N(20.0))]),
        ("kaleido-hex", E::Kaleidoscope, vec![("kind", I(2)), ("tile", N(260.0)), ("line", N(3.0))]),
        ("kaleido-escher", E::Kaleidoscope, vec![]),
        ("kaleido-escher-73", E::Kaleidoscope, vec![("sides", N(7.0)), ("corner", N(3.0)), ("line", N(3.0)), ("shade", N(25.0)), ("turn", N(40.0))]),
        ("kaleido-band", E::Kaleidoscope, vec![("view", I(1)), ("shade", N(20.0))]),
        ("kaleido-half", E::Kaleidoscope, vec![("view", I(2)), ("sides", N(5.0)), ("corner", N(4.0)), ("walk_x", N(30.0))]),
        ("conformal-droste", E::Conformal, vec![]),
        ("conformal-droste-3", E::Conformal, vec![("arms", N(3.0)), ("depth", N(2.5))]),
        ("conformal-droste-hard", E::Conformal, vec![("mirrored", Flag(false)), ("depth", N(3.0))]),
        ("conformal-tunnel", E::Conformal, vec![("map", I(1))]),
        ("conformal-power", E::Conformal, vec![("map", I(2))]),
        ("conformal-inverse", E::Conformal, vec![("map", I(2)), ("power", N(-2.0)), ("piece", N(40.0))]),
        ("conformal-mobius", E::Conformal, vec![("map", I(3))]),
        ("conformal-sine", E::Conformal, vec![("map", I(4))]),
        ("conformal-cylinder", E::Conformal, vec![("map", I(5))]),
        ("turing-coral", E::Reaction, vec![("size", N(20.0))]),
        ("turing-maze", E::Reaction, vec![("size", N(20.0)), ("pattern", I(1)), ("drawn", I(0))]),
        ("turing-finger", E::Reaction, vec![("size", N(20.0)), ("pattern", I(2)), ("stretch", N(70.0)), ("angle", N(30.0)), ("drawn", I(0))]),
        ("turing-spots", E::Reaction, vec![("size", N(20.0)), ("pattern", I(3))]),
        ("turing-holes", E::Reaction, vec![("size", N(20.0)), ("pattern", I(4)), ("drawn", I(3))]),
        ("turing-waves", E::Reaction, vec![("size", N(20.0)), ("pattern", I(5)), ("drawn", I(2))]),
        ("flow-shapes", E::Flow, vec![]),
        ("flow-currents", E::Flow, vec![("field", I(1)), ("length", N(90.0)), ("bristle", N(70.0))]),
        ("flow-circles", E::Flow, vec![("field", I(2)), ("length", N(70.0)), ("turn", N(40.0))]),
        ("flow-vortices", E::Flow, vec![("field", I(3)), ("length", N(100.0)), ("bristle", N(60.0))]),
        ("engrave-straight", E::Engrave, vec![]),
        ("engrave-hatch", E::Engrave, vec![("layers", N(3.0)), ("bend", N(0.0))]),
        ("engrave-spiral", E::Engrave, vec![("lines", I(2)), ("gap", N(8.0)), ("ink_from", I(1))]),
        ("engrave-waves", E::Engrave, vec![("lines", I(3)), ("bend", N(5.0))]),
        ("engrave-chladni", E::Engrave, vec![("lines", I(4)), ("angle", N(0.0))]),
        ("engrave-rosette", E::Engrave, vec![("lines", I(5)), ("negative", Flag(true)), ("ink", Colour([240, 220, 160])), ("paper", Colour([20, 24, 50]))]),
        ("engrave-contours", E::Engrave, vec![("lines", I(6)), ("ink_from", I(1))]),
        ("fractal-celtic", E::Fractal, vec![("set", I(4))]),
        ("fractal-phoenix", E::Fractal, vec![("set", I(5)), ("re", N(0.0)), ("zoom", N(0.3))]),
        ("fractal-newton", E::Fractal, vec![("set", I(6)), ("re", N(0.0)), ("power", N(5.0)), ("colours", I(3))]),
        ("fractal-cross", E::Fractal, vec![("paint", I(1)), ("colours", I(1))]),
        ("fractal-ring", E::Fractal, vec![("set", I(1)), ("re", N(0.0)), ("paint", I(2)), ("colours", I(2))]),
        ("fractal-layer", E::Fractal, vec![("set", I(1)), ("re", N(0.0)), ("paint", I(3)), ("tsize", N(0.6)), ("colours", I(3))]),
        ("distort-turbulence", E::Distort, vec![("kind", I(4)), ("size", N(260.0))]),
        ("distort-hole", E::Distort, vec![("kind", I(5)), ("size", N(160.0)), ("cx", N(40.0))]),
        ("distort-shards", E::Distort, vec![("kind", I(6))]),
    ]
}

#[test]
#[ignore]
fn gallery() {
    let (Some(dir), true) = (std::env::var_os("INKU_FX_GALLERY"), device_ready()) else { return };
    std::fs::create_dir_all(&dir).unwrap();
    let (w, h) = (900, 640);
    let (small, big) = (landscape(w, h), landscape(4096, 4096));
    for (name, kind, set) in cases() {
        let mut p = params(kind, &set);
        if kind == EffectKind::Kaleidoscope {
            p.set("cx", N(33.0));
        }
        let Ok(out) = try_run(kind, &p, w, h, small.clone()) else { panic!("{name}: the GPU path declined") };
        let mut ppm = format!("P6 {w} {h} 255\n").into_bytes();
        // (On a grey, for what is clear.)
        ppm.extend(out.iter().flat_map(|v| {
            let [r, g, b, a] = v.to_ne_bytes();
            [r, g, b].map(|c| c.saturating_add(((255 - a as u32) * 150 / 255) as u8))
        }));
        std::fs::write(std::path::Path::new(&dir).join(format!("{name}.ppm")), ppm).unwrap();
        let started = std::time::Instant::now();
        assert!(try_run(kind, &p, 4096, 4096, big.clone()).is_ok(), "{name} at 4096 px");
        println!("{name}: {:.0} ms", started.elapsed().as_secs_f64() * 1000.0);
    }
}
