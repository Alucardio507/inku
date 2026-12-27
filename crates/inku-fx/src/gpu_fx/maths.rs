//! The maths effects (`effects::gpu_only`'s Kaleidoscope, Conformal map, Turing patterns, Flow
//! paint and Engraving, and Distort's later kinds): what their shaders are told, and their passes.
//! Heavy ones go to the GPU in pieces, so the canvas's frames get their turn between them.

use super::*;

/// A cell of Turing patterns' or Flow paint's grid (four floats).
pub(super) const CELL_BYTES: u64 = 16;

/// The most cells Turing patterns grows on: a bigger picture gets bigger cells.
const MOST_CELLS: f64 = (1 << 20) as f64;

/// The wavelength of its patterns, in cells.
const WAVE_CELLS: f64 = 12.0;

/// How far apart Flow paint's directions are kept, in pixels.
const FLOW_CELL: usize = 4;

/// Pixels (or a grid's cells, times steps) one submission works on.
const PIECE: usize = 1 << 21;
const PIECE_CELLS: usize = 1 << 25;

fn turn(degrees: f64) -> [f32; 2] {
    let a = degrees.to_radians();
    [a.cos() as f32, a.sin() as f32]
}

/// What Kaleidoscope and Conformal map share: the view of the plane, and the piece it shows.
fn view(p: &Params, w: usize, h: usize, unit: f32, map: u32) -> OnlyParams {
    let middle = |key: &str, size: usize| share(p, key) * (size as f32 - 1.0);
    let ([c, s], [pc, ps]) = (turn(-p.num("angle")), turn(p.num("turn")));
    let mut op = OnlyParams::zeroed();
    op.g = [map, p.index("edge").min(3) as u32, 0, 0];
    op.f[0] = [middle("mx", w), middle("my", h), unit, share(p, "zoom").max(0.01)];
    let (cx, cy) = centre(p, w, h);
    op.f[5] = [cx, cy, 0.0, 0.0];
    op.f[1] = [c, s, pc, ps];
    op.f[2] = [share(p, "piece"), 0.0, 0.0, 0.0];
    op
}

pub(super) fn kaleidoscope(p: &Params, w: usize, h: usize, unit: f32) -> OnlyPlan {
    let kind = p.index("kind").min(3);
    let mut op = view(p, w, h, unit, kind as u32);
    op.f[2][1] = p.num("line") as f32;
    op.f[2][2] = share(p, "shade");
    op.c[0] = rgb(p.colour("line_colour"));
    let whole = |key: &str| p.num(key).round().max(1.0);
    match kind {
        0 => op.g[2] = whole("mirrors") as u32,
        3 => {
            let sides = whole("sides").max(3.0);
            // (Fewer tiles at a corner than this lie flat, or close up into a ball.)
            let corner = whole("corner").max((2.0 * sides / (sides - 2.0)).floor() + 1.0);
            let (a, b) = ((std::f64::consts::PI / sides).sin(), (std::f64::consts::PI / corner).cos());
            let root = (b * b - a * a).sqrt();
            // The walk, up to 3 hyperbolic units, as a point of the disc.
            let (x, y) = (p.num("walk_x") * 0.03, p.num("walk_y") * 0.03);
            let far = x.hypot(y).max(1e-9);
            let step = (far / 2.0).tanh() / far;
            op.g[2] = sides as u32;
            op.f[3] = [corner as f32, p.index("view").min(2) as f32, (x * step) as f32, (y * step) as f32];
            op.f[4] = [(b / root) as f32, (a / root) as f32, 0.0, 0.0];
        }
        _ => op.f[3][0] = (p.num("tile").max(2.0) * 0.5) as f32 / unit,
    }
    OnlyPlan { pass: Pass::Warp, op }
}

pub(super) fn conformal(p: &Params, w: usize, h: usize, unit: f32) -> OnlyPlan {
    let map = p.index("map").min(5);
    let mut op = view(p, w, h, unit, 10 + map as u32);
    let whole = |key: &str| p.num(key).round() as f32;
    let inwards = share(p, "inwards");
    op.f[3] = match map {
        0 => [0.0, whole("arms"), (p.num("depth").max(1.01) as f32).ln(), inwards],
        1 => {
            // (Whole pictures round, and in a lap, so it closes on itself.)
            let px = unit * op.f[2][0].max(0.01);
            [0.0, whole("copies").max(1.0) * w as f32 / px, 2.0 * h as f32 / px, inwards]
        }
        2 => [share(p, "amount"), if whole("power") == 0.0 { 1.0 } else { whole("power") }, 0.0, 0.0],
        3 => [share(p, "amount"), share(p, "apart"), share(p, "stretch"), (p.num("spin") as f32).to_radians()],
        4 => [share(p, "amount"), p.num("waves") as f32, 0.0, 0.0],
        _ => [share(p, "amount"), share(p, "radius"), 0.0, 0.0],
    };
    op.f[4][0] = if map == 0 && p.flag("mirrored") { 1.0 } else { 0.0 };
    OnlyPlan { pass: Pass::Warp, op }
}

/// Distort's kinds from 4 on.
pub(super) fn bend(p: &Params, w: usize, h: usize, unit: f32) -> OnlyPlan {
    let (cx, cy) = centre(p, w, h);
    let mut op = OnlyParams::zeroed();
    op.g = [16 + p.index("kind").clamp(4, 6) as u32, 3, 0, p.num("seed").max(0.0) as u32];
    op.f[0] = [cx, cy, unit, 1.0];
    op.f[3] = [share(p, "strength"), p.num("size").max(1.0) as f32, p.num("detail").round() as f32, share(p, "swirl")];
    OnlyPlan { pass: Pass::Warp, op }
}

pub(super) fn engrave(p: &Params, w: usize, h: usize, unit: f32) -> OnlyPlan {
    let (cx, cy) = centre(p, w, h);
    let [c, s] = turn(p.num("angle"));
    let mut op = OnlyParams::zeroed();
    let on = p.index("on");
    let bits = u32::from(p.index("ink_from") == 1) | u32::from(on == 1) << 1 | u32::from(on == 2) << 2 | u32::from(p.flag("negative")) << 3;
    op.g = [p.index("lines").min(6) as u32, p.num("layers").round().clamp(1.0, 4.0) as u32, bits, 1];
    op.f[0] = [cx, cy, p.num("gap").max(1.0) as f32, p.num("bend") as f32];
    op.f[1] = [c, s, share(p, "contrast"), share(p, "thickness")];
    op.f[2] = [(1.0 + p.num("smooth").max(0.0)).log2() as f32, p.num("m") as f32, p.num("n") as f32, unit];
    op.c[0] = rgb(p.colour("ink"));
    op.c[1] = rgb(p.colour("paper"));
    OnlyPlan { pass: Pass::Engrave, op }
}

pub(super) fn reaction(p: &Params, w: usize, h: usize) -> OnlyPlan {
    let cell = (p.num("size") / WAVE_CELLS).max(1.0).max(((w * h) as f64 / MOST_CELLS).sqrt());
    let (gw, gh) = ((w as f64 / cell).ceil().max(1.0) as usize, (h as f64 / cell).ceil().max(1.0) as usize);
    let steps = (p.num("growth") / 2.0).round().clamp(1.0, 10_000.0) as u32 * 2;
    let (feed, kill, pull) = crate::REACTIONS[p.index("pattern").min(5)];
    let ([c, s], [lx, ly], stretch) = (turn(p.num("angle")), turn(p.num("light")), share(p, "stretch"));
    let mut op = OnlyParams::zeroed();
    op.g = [p.index("drawn").min(3) as u32, 0, 0, p.num("seed").max(0.0) as u32];
    op.f[0] = [feed, kill, share(p, "guide") * pull, 0.0];
    // (More spreading along the direction, less across it.)
    op.f[1] = [stretch * (c * c - s * s), stretch * (s * s - c * c), stretch * -2.0 * c * s, 0.0];
    op.f[2] = [0.2 - share(p, "balance") * 0.12, share(p, "softness"), -lx, ly];
    op.f[5] = [gw as f32, gh as f32, cell as f32, 0.0];
    op.c[0] = rgb(p.colour("ink"));
    op.c[1] = rgb(p.colour("paper"));
    OnlyPlan { pass: Pass::React((gw * gh) as u32, steps), op }
}

pub(super) fn flow(p: &Params, w: usize, h: usize, unit: f32) -> OnlyPlan {
    let (cx, cy) = centre(p, w, h);
    let [c, s] = turn(-p.num("turn"));
    let (gw, gh) = (w.div_ceil(FLOW_CELL), h.div_ceil(FLOW_CELL));
    // Steps a pixel or more long, at most 20 to each side.
    let side = (p.num("length") / 2.0).max(0.5);
    let steps = side.ceil().min(20.0);
    let mut op = OnlyParams::zeroed();
    op.g = [p.index("field").min(3) as u32, (p.num("smooth") / FLOW_CELL as f64).round().clamp(1.0, 40.0) as u32, 0, p.num("seed").max(0.0) as u32];
    op.f[0] = [cx, cy, p.num("swirl").max(1.0) as f32, share(p, "turbulence")];
    op.f[1] = [c, s, unit, 0.0];
    op.f[2] = [steps as f32, (side / steps) as f32, share(p, "bristle"), p.num("width").max(0.5) as f32];
    op.f[3] = [share(p, "rich"), 0.0, 0.0, 0.0];
    op.f[5] = [gw as f32, gh as f32, FLOW_CELL as f32, 0.0];
    OnlyPlan { pass: Pass::Flow((gw * gh) as u32), op }
}

/// The passes of `pass`: `op` with its head filled in, and the layer with its mip levels, the
/// result, and the table of the levels.
pub(super) fn encode(context: &GpuContext, pl: &Pipelines, encoder: &mut wgpu::CommandEncoder, pass: Pass, op: OnlyParams, [mips, result, table]: [&wgpu::Buffer; 3]) {
    let one = |encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, op: &OnlyParams, buffers: [&wgpu::Buffer; 2], more: &[&wgpu::Buffer], items: usize| {
        let params = uniform(context, "inku fx maths params", bytemuck::bytes_of(op));
        let group = bind(context, pipeline, &[&buffers[..], &[&params], more].concat());
        dispatch(encoder, "inku fx maths", pipeline, &group, grid(items, 256));
    };
    let (w, h) = (op.head[1] as usize, op.head[2] as usize);
    // The whole picture, some rows at a time.
    let draw = |encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, more: &[&wgpu::Buffer]| {
        let rows = (PIECE / w).max(1);
        for row in (0..h).step_by(rows) {
            let end = (row + rows).min(h);
            let mut op = op;
            op.head[3] = (end * w) as u32;
            op.f[5][3] = row as f32;
            one(encoder, pipeline, &op, [mips, result], more, (end - row) * w);
            yield_to_frames(encoder);
        }
    };
    let cells = |label: &str, n: u32| buffer(&context.device, label, u64::from(n) * CELL_BYTES, wgpu::BufferUsages::STORAGE);
    match pass {
        Pass::Engrave => draw(encoder, &pl.engrave, &[table]),
        Pass::React(n, steps) => {
            let (a, b) = (cells("inku fx dish a", n), cells("inku fx dish b", n));
            let mut each = op;
            each.head[3] = n;
            one(encoder, &pl.react_seed, &each, [mips, &a], &[table], n as usize);
            let params = uniform(context, "inku fx dish params", bytemuck::bytes_of(&each));
            let there = bind(context, &pl.react_step, &[&a, &b, &params]);
            let back = bind(context, &pl.react_step, &[&b, &a, &params]);
            let breath = (PIECE_CELLS / n as usize).clamp(1, 256);
            for step in 0..steps {
                let group = if step % 2 == 0 { &there } else { &back };
                dispatch(encoder, "inku fx turing step", &pl.react_step, group, grid(n as usize, 256));
                if (step as usize + 1).is_multiple_of(breath) {
                    yield_to_frames(encoder);
                }
            }
            one(encoder, &pl.react_draw, &op, [mips, result], &[&a], w * h);
        }
        Pass::Flow(n) => {
            let (a, b) = (cells("inku fx flow a", n), cells("inku fx flow b", n));
            let mut each = op;
            each.head[3] = n;
            one(encoder, &pl.flow_field, &each, [mips, &a], &[table], n as usize);
            for (axis, buffers) in [[&a, &b], [&b, &a]].into_iter().enumerate() {
                each.g[0] = axis as u32;
                one(encoder, &pl.flow_smooth, &each, buffers, &[], n as usize);
            }
            draw(encoder, &pl.flow_draw, &[table, &a]);
        }
        _ => draw(encoder, &pl.warp, &[table]),
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{alpha, device_ready, gpu_only, params, picture, worst_difference};
    use super::*;
    use crate::Value::{Flag, Index as I, Num as N};

    const SIDE: usize = 301;

    fn opaque(at: impl Fn(f32, f32) -> [f32; 3]) -> Vec<u32> {
        let px = |i: usize| at((i % SIDE) as f32 / 300.0, (i / SIDE) as f32 / 300.0);
        (0..SIDE * SIDE).map(|i| px(i).map(|v| (v * 255.0).round() as u8)).map(|[r, g, b]| u32::from_ne_bytes([r, g, b, 255])).collect()
    }

    /// Smooth enough that a bilinear look at a neighbouring place gives nearly the same.
    fn ramp() -> Vec<u32> {
        opaque(|x, y| [x, y, 0.5 + 0.5 * (x * 6.0).sin() * y])
    }

    fn grey(v: f32) -> Vec<u32> {
        opaque(|_, _| [v; 3])
    }

    fn mean(px: &[u32]) -> f64 {
        px.iter().map(|v| f64::from(v.to_ne_bytes()[1])).sum::<f64>() / px.len() as f64
    }

    #[test]
    fn a_kaleidoscope_is_its_own_mirror_image() {
        if !device_ready() {
            return;
        }
        for (name, set) in [
            ("around a point", vec![("kind", I(0)), ("mirrors", N(4.0))]),
            ("squares", vec![("kind", I(1)), ("tile", N(60.0))]),
            ("hexagons", vec![("kind", I(2)), ("tile", N(70.0))]),
            ("hyperbolic", vec![("sides", N(4.0)), ("corner", N(5.0))]),
            ("too few at a corner to be hyperbolic", vec![("sides", N(4.0)), ("corner", N(3.0))]),
        ] {
            let out = gpu_only(EffectKind::Kaleidoscope, &params(EffectKind::Kaleidoscope, &set), SIDE, SIDE, ramp());
            let mirrored: Vec<u32> = out.chunks(SIDE).flat_map(|row| row.iter().rev().copied()).collect();
            // (Not the rim of the hyperbolic disc: its tiles are smaller than a pixel there.)
            let from_middle = |i: usize| ((i % SIDE) as f32 - 150.0).hypot((i / SIDE) as f32 - 150.0);
            let seen = |i: usize| set[0].0 != "sides" || from_middle(i) < 138.0;
            let off = (0..out.len()).filter(|&i| seen(i) && worst_difference(&out[i..=i], &mirrored[i..=i]) > 6).count();
            assert_eq!(off, 0, "{name}: so many pixels are not mirrored");
            assert!(out.iter().any(|&v| worst_difference(&[v], &[out[out.len() / 2]]) > 20), "{name}: it shows the picture");
        }
    }

    #[test]
    fn a_droste_picture_holds_itself() {
        if !device_ready() {
            return;
        }
        let kind = EffectKind::Conformal;
        let set = [("arms", N(0.0)), ("depth", N(2.0)), ("mirrored", Flag(false))];
        let out = gpu_only(kind, &params(kind, &set), SIDE, SIDE, ramp());
        let at = |x: i32, y: i32| out[(150 + y) as usize * SIDE + (150 + x) as usize];
        let mut same = 0;
        for a in 0..64 {
            let (s, c) = (a as f32 * 0.0982).sin_cos();
            let (x, y) = ((c * 50.0).round() as i32, (s * 50.0).round() as i32);
            same += u32::from(worst_difference(&[at(x, y)], &[at(2 * x, 2 * y)]) <= 8);
        }
        assert!(same > 58, "twice as far out is the same picture ({same} of 64)");
    }

    #[test]
    fn no_strength_leaves_the_layer_as_it_was() {
        if !device_ready() {
            return;
        }
        let px = ramp();
        let maps = [2, 3, 4, 5].map(|m| (EffectKind::Conformal, vec![("map", I(m)), ("amount", N(0.0))]));
        let bends = [4, 6].map(|k| (EffectKind::Distort, vec![("kind", I(k)), ("strength", N(0.0))]));
        for (kind, set) in maps.into_iter().chain(bends) {
            let worst = worst_difference(&gpu_only(kind, &params(kind, &set), SIDE, SIDE, px.clone()), &px);
            assert!(worst <= 2, "{kind:?} {set:?}: {worst}");
        }
    }

    #[test]
    fn every_turing_pattern_grows_and_the_seed_decides_it() {
        if !device_ready() {
            return;
        }
        let kind = EffectKind::Reaction;
        let grown = |pattern: usize, seed: f64, guide: f64, v: f32| {
            let set = [("pattern", I(pattern)), ("size", N(15.0)), ("drawn", I(0)), ("seed", N(seed)), ("guide", N(guide))];
            gpu_only(kind, &params(kind, &set), SIDE, SIDE, grey(v))
        };
        for pattern in 0..6 {
            // On the lightest and the darkest picture, steering as hard as it goes, either way.
            for (v, guide) in [(0.0, 100.0), (1.0, 100.0), (0.5, 0.0), (0.0, -100.0), (1.0, -100.0)] {
                let out = grown(pattern, 1.0, guide, v);
                let ink = out.iter().filter(|v| v.to_ne_bytes()[1] < 128).count() * 100 / out.len();
                assert!((3..=97).contains(&ink), "pattern {pattern} on {v}, steered {guide}: {ink}% ink");
            }
        }
        assert_eq!(grown(0, 1.0, 0.0, 0.5), grown(0, 1.0, 0.0, 0.5));
        assert_ne!(grown(0, 1.0, 0.0, 0.5), grown(0, 2.0, 0.0, 0.5));
    }

    #[test]
    fn flow_paint_keeps_a_flat_colour_and_the_layers_shape() {
        if !device_ready() {
            return;
        }
        let kind = EffectKind::Flow;
        for field in 0..4 {
            let plain = params(kind, &[("field", I(field)), ("bristle", N(0.0)), ("rich", N(0.0))]);
            let flat = grey(0.4);
            assert!(worst_difference(&gpu_only(kind, &plain, SIDE, SIDE, flat.clone()), &flat) <= 1, "field {field}");
            let empty = vec![0; SIDE * SIDE];
            assert!(gpu_only(kind, &params(kind, &[("field", I(field))]), SIDE, SIDE, empty).iter().all(|&v| alpha(v) == 0));
        }
        assert!(gpu_only(kind, &params(kind, &[]), 701, 503, picture(701, 503)).iter().all(|v| {
            let [r, g, b, a] = v.to_ne_bytes();
            r.max(g).max(b) <= a
        }));
    }

    #[test]
    fn engraving_puts_more_ink_where_it_is_darker() {
        if !device_ready() {
            return;
        }
        let kind = EffectKind::Engrave;
        for lines in 0..7 {
            for layers in [1.0, 3.0] {
                let p = params(kind, &[("lines", I(lines)), ("layers", N(layers))]);
                let tones = [0.05, 0.35, 0.65, 1.0].map(|v| mean(&gpu_only(kind, &p, SIDE, SIDE, grey(v))));
                // (Contours of a flat picture are one line, wherever it falls.)
                if lines != 6 {
                    assert!(tones.windows(2).all(|t| t[0] + 5.0 < t[1]), "lines {lines}, {layers} layers: {tones:?}");
                }
            }
        }
    }
}
