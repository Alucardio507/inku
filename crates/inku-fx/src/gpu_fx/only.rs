//! The effects written for the GPU alone (`EffectKind::gpu_only`; their
//! settings are in `effects::gpu_only` and `effects::perceptual`): Fractal, Depth of field,
//! Frost blur, Pixelate, the maths effects (`maths`) and the perceptual colour effects (`colour.wgsl`: Hue / saturation,
//! Selective colour, Colour balance, Levels, Gradient map, Black & white). Each is one compute
//! pass over the layer, but Pixelate, which first works out every cell's colour
//! (`pixel_cells.wgsl`) and then draws the cells (`pixel_draw.wgsl`). Depth of field and Frost
//! first build mip levels of it (`mip_down.wgsl`), so a wide blur reads few samples from a
//! smaller level (`mips.wgsl`). Fractal runs in bands of rows, one submission each, so deep
//! settings never hold the GPU long enough for the driver to give up on it.

use super::*;

/// The uniforms every GPU-only shader reads (`only_common.wgsl`'s `Op`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct OnlyParams {
    pub(super) head: [u32; 4],
    pub(super) g: [u32; 4],
    pub(super) f: [[f32; 4]; 6],
    pub(super) c: [[f32; 4]; 8],
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Pass {
    Fractal,
    Depth,
    Frost,
    /// `colour.wgsl` (its `g.x` says which effect).
    Colour,
    /// Pixelate, with this many cells in its grid.
    Pixelate(u32),
    /// Kaleidoscope, Conformal map and Distort's later kinds (`warp.wgsl`).
    Warp,
    Engrave,
    /// Turing patterns: this many cells, for this many steps (an even number).
    React(u32, u32),
    /// Flow paint, its directions on this many cells.
    Flow(u32),
}

impl Pass {
    fn mipped(self) -> bool {
        !matches!(self, Pass::Fractal | Pass::Colour | Pass::Pixelate(_))
    }
}

pub(super) struct OnlyPlan {
    pub(super) pass: Pass,
    pub(super) op: OnlyParams,
}

/// The most mip levels built (the layer itself included): 256x smaller is blurrier than any
/// setting asks for.
const MIP_LEVELS: usize = 9;

/// Roughly how many fractal iterations one submission may run.
const FRACTAL_BUDGET: u64 = 1 << 28;

pub(super) fn rgb(c: [u8; 3]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.0]
}

/// An effect's centre ("cx" / "cy", in % of the canvas) in pixels.
pub(super) fn centre(p: &Params, w: usize, h: usize) -> (f32, f32) {
    ((p.num("cx") / 100.0 * (w as f64 - 1.0)) as f32, (p.num("cy") / 100.0 * (h as f64 - 1.0)) as f32)
}

/// An sRGB colour as OKLab, for the colour shader.
fn lab(c: [u8; 3]) -> [f32; 4] {
    let [l, a, b] = crate::oklab_u8(c);
    [l, a, b, 0.0]
}

/// A percentage setting as a share (100% = 1).
pub(super) fn share(p: &Params, key: &str) -> f32 {
    (p.num(key) / 100.0) as f32
}

pub(super) fn plan(kind: EffectKind, p: &Params, w: usize, h: usize, px: &[u32]) -> Option<OnlyPlan> {
    let zero = OnlyParams::zeroed();
    // Distances in the settings are shares of half the canvas's shorter side.
    let unit = (w.min(h) as f32 / 2.0).max(1.0);
    match kind {
        EffectKind::Fractal => {
            let (cx, cy) = centre(p, w, h);
            let step = 3.0 / w.min(h).max(1) as f64 / 2f64.powf(p.num("zoom").clamp(0.0, 30.0));
            let a = p.num("angle").to_radians();
            let scheme = p.index("colours");
            let colours: Vec<[u8; 3]> = match crate::FRACTAL_SCHEMES.get(scheme) {
                Some(list) => list.to_vec(),
                None => vec![p.colour("low"), p.colour("mid"), p.colour("high"), p.colour("mid")],
            };
            let mut op = zero;
            op.g = [
                p.index("set").min(6) as u32,
                p.num("power").round().clamp(2.0, 8.0) as u32,
                p.num("iterations").round().clamp(1.0, 10_000.0) as u32,
                p.index("aa").min(3) as u32 + 1,
            ];
            op.f[0] = [cx, cy, p.num("re") as f32, p.num("im") as f32];
            op.f[1] = [(step * a.cos()) as f32, (step * a.sin()) as f32, 0.0, 0.0];
            op.f[2] = [p.num("jre") as f32, p.num("jim") as f32, (p.num("bands") / 32.0) as f32, (p.num("shift") / 100.0) as f32];
            op.f[3] = [(p.num("opacity") / 100.0) as f32, colours.len() as f32, p.index("inside").min(2) as f32, p.index("blend").min(5) as f32];
            op.f[4] = [if p.flag("clip") { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0];
            let set = op.g[0];
            if set == 5 || set == 6 {
                let keys = if set == 5 { ["pre", "pim"] } else { ["nre", "nim"] };
                (op.f[2][0], op.f[2][1]) = (p.num(keys[0]) as f32, p.num(keys[1]) as f32);
            }
            if set == 6 {
                op.g[1] = op.g[1].max(3); // (two roots only halve the plane)
            }
            let trap = p.num("tangle").to_radians();
            op.f[4] = [op.f[4][0], p.index("paint").min(3) as f32, p.num("tsize").max(0.01) as f32, 0.0];
            op.f[5] = [p.num("tx") as f32, p.num("ty") as f32, trap.cos() as f32, trap.sin() as f32];
            for (slot, &c) in op.c.iter_mut().zip(colours.iter().take(7)) {
                *slot = rgb(c);
            }
            op.c[7] = rgb(p.colour("inside_colour"));
            Some(OnlyPlan { pass: Pass::Fractal, op })
        }
        EffectKind::DepthOfField => {
            let (cx, cy) = centre(p, w, h);
            let focus = p.index("focus").min(2);
            let band = p.num("angle").to_radians();
            let falloff = (p.num("falloff") / 100.0).max(0.001) as f32;
            let sharp = if focus == 2 { p.num("range") } else { p.num("sharp") } / 100.0;
            let blades = if p.index("shape") == 1 { p.num("blades").round().clamp(3.0, 12.0) as u32 } else { 0 };
            let mut op = zero;
            op.g = [focus as u32, p.num("samples").round().clamp(12.0, 1024.0) as u32, blades, u32::from(p.flag("map"))];
            op.f[0] = [cx, cy, band.sin() as f32, band.cos() as f32];
            op.f[1] = [unit, sharp as f32, falloff, p.num("radius").max(0.0) as f32];
            op.f[2] = [
                (p.num("level") / 100.0) as f32,
                crate::bokeh_boost(p.num("boost")),
                (p.num("fringe") / 100.0 * 0.3) as f32,
                -(p.num("rotation").to_radians() as f32),
            ];
            Some(OnlyPlan { pass: Pass::Depth, op })
        }
        EffectKind::Frost => {
            let (cx, cy) = centre(p, w, h);
            let mut op = zero;
            op.g = [
                p.index("pattern").min(2) as u32,
                p.num("samples").round().clamp(1.0, 16.0) as u32,
                p.index("area").min(2) as u32,
                p.num("seed").max(0.0) as u32,
            ];
            op.f[0] = [
                p.num("amount").max(0.0) as f32,
                p.num("cell").max(1.0) as f32,
                (1.0 + p.num("haze").max(0.0)).log2() as f32,
                (p.num("frost") / 100.0) as f32,
            ];
            op.f[1] = [cx, cy, unit, (p.num("sparkle") / 100.0) as f32];
            op.f[2] = [(p.num("spot") / 100.0) as f32, (p.num("edge") / 100.0).max(0.001) as f32, 0.0, 0.0];
            op.c[0] = rgb(p.colour("tint"));
            Some(OnlyPlan { pass: Pass::Frost, op })
        }
        EffectKind::HueSat => {
            let mut op = colour_op(0);
            op.g[1] = p.index("model").min(2) as u32;
            op.f[0] = [(p.num("hue") as f32).to_radians(), share(p, "saturation"), share(p, "lightness"), share(p, "vibrance")];
            op.c[0] = lab(p.colour("tint"));
            Some(OnlyPlan { pass: Pass::Colour, op })
        }
        EffectKind::Selective => {
            let mut op = colour_op(1);
            op.g[1] = u32::from(p.flag("mask"));
            op.g[2] = u32::from(p.index("rest") == 1);
            let half = (p.num("range") as f32).to_radians() * 0.5;
            op.f[0] = [crate::hue_of(p.colour("target")), half, (p.num("softness") as f32).to_radians(), share(p, "grey")];
            op.f[1] = [(p.num("hue") as f32).to_radians(), share(p, "saturation"), share(p, "lightness"), 0.0];
            Some(OnlyPlan { pass: Pass::Colour, op })
        }
        EffectKind::Balance => {
            let mut op = colour_op(2);
            // (Strength halved: a fully saturated tint at 100% is plenty.)
            op.f[0] = [share(p, "strength") * 0.5, 2f32.powf(-share(p, "balance")), 0.0, 0.0];
            op.c[0] = lab(p.colour("shadows"));
            op.c[1] = lab(p.colour("mids"));
            op.c[2] = lab(p.colour("lights"));
            let [r, g, b] = crate::white_balance(p.num("temperature"), p.num("tint"));
            op.c[3] = [r, g, b, 0.0];
            Some(OnlyPlan { pass: Pass::Colour, op })
        }
        EffectKind::Levels => {
            let mut op = colour_op(3);
            let channel = p.index("channel").min(4);
            op.g[1] = channel as u32;
            let (lo, hi) = if p.index("range") == 1 {
                if px.is_empty() {
                    return None; // (the range is measured on the pixels, on the CPU)
                }
                crate::auto_levels(px, channel == 0, p.num("clip"))
            } else {
                let (lo, hi) = (share(p, "black"), share(p, "white"));
                ([lo; 3], [hi.max(lo + 1.0 / 255.0); 3])
            };
            // (Slot k holds channel k's range: red, green, blue, or the lightness in slot 0.)
            op.f[0] = [lo[0], lo[1], lo[2], 0.0];
            op.f[1] = [hi[0], hi[1], hi[2], 0.0];
            op.f[2] = [1.0 / (p.num("gamma") as f32).max(0.01), share(p, "out_black"), share(p, "out_white"), 0.0];
            Some(OnlyPlan { pass: Pass::Colour, op })
        }
        EffectKind::GradientMap => {
            let mut op = colour_op(4);
            let middle = p.index("middle").min(3);
            let keys = ["m1", "m2", "m3"];
            let mut colours = vec![p.colour("shadows")];
            colours.extend(keys[..middle].iter().map(|k| p.colour(k)));
            colours.push(p.colour("lights"));
            let space = p.index("space").min(2);
            for (slot, &c) in op.c.iter_mut().zip(&colours) {
                *slot = if space == 2 { rgb(c) } else { lab(c) };
            }
            op.g[1] = colours.len() as u32;
            op.g[2] = space as u32;
            op.g[3] = u32::from(p.index("by") == 1) | (u32::from(p.flag("reverse")) << 1) | (u32::from(p.flag("keep")) << 2);
            op.f[0] = [share(p, "amount"), share(p, "shift"), 0.0, 0.0];
            Some(OnlyPlan { pass: Pass::Colour, op })
        }
        EffectKind::Mono => {
            let mut op = colour_op(5);
            let tone = lab(p.colour("tone"));
            // (The toning colour's direction, at a gentle chroma whatever colour was picked.)
            let chroma = tone[1].hypot(tone[2]).max(1e-6);
            op.c[0] = [0.0, tone[1] / chroma * 0.08, tone[2] / chroma * 0.08, 0.0];
            op.f[0] = [share(p, "amount"), share(p, "toning"), 0.0, 0.0];
            op.f[1] = [share(p, "reds"), share(p, "yellows"), share(p, "greens"), share(p, "cyans")];
            op.f[2] = [share(p, "blues"), share(p, "magentas"), 0.0, 0.0];
            Some(OnlyPlan { pass: Pass::Colour, op })
        }
        EffectKind::Pixelate => pixelate_plan(p, w, h),
        EffectKind::Kaleidoscope => Some(maths::kaleidoscope(p, w, h, unit)),
        EffectKind::Conformal => Some(maths::conformal(p, w, h, unit)),
        EffectKind::Distort => Some(maths::bend(p, w, h, unit)),
        EffectKind::Engrave => Some(maths::engrave(p, w, h, unit)),
        EffectKind::Reaction => Some(maths::reaction(p, w, h)),
        EffectKind::Flow => Some(maths::flow(p, w, h, unit)),
        _ => None,
    }
}

fn colour_op(effect: u32) -> OnlyParams {
    let mut op = OnlyParams::zeroed();
    op.g[0] = effect;
    op
}

/// Pixelate's grid (`pixel_common.wgsl`): the cells it needs to cover the picture at its angle.
fn pixelate_plan(p: &Params, w: usize, h: usize) -> Option<OnlyPlan> {
    let shape = p.index("shape").min(4) as u32;
    let size = p.num("size").max(1.0) as f32;
    let a = -(p.num("angle") as f32).to_radians();
    let (cos, sin) = (a.cos(), a.sin());
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    const SQRT3: f32 = 1.732_050_8;
    // Each corner of the picture in the grid's (unrounded) cell coordinates: they are linear in
    // the position, so the corners bound every pixel's.
    let lattice = |x: f32, y: f32| -> (f32, f32) {
        let (dx, dy) = (x - cx, y - cy);
        let (u, v) = (cos * dx + sin * dy, -sin * dx + cos * dy);
        match shape {
            1 => {
                let r = size / SQRT3;
                ((SQRT3 / 3.0 * u - v / 3.0) / r, (2.0 / 3.0 * v) / r)
            }
            2 => ((u - v) * std::f32::consts::FRAC_1_SQRT_2 / size, (u + v) * std::f32::consts::FRAC_1_SQRT_2 / size),
            3 => (u / (2.0 * size), v / size),
            _ => (u / size, v / size),
        }
    };
    let corners = [lattice(0.0, 0.0), lattice(w as f32, 0.0), lattice(0.0, h as f32), lattice(w as f32, h as f32)];
    let lo = |f: fn(&(f32, f32)) -> f32| corners.iter().map(f).fold(f32::MAX, f32::min).floor() - 2.0;
    let hi = |f: fn(&(f32, f32)) -> f32| corners.iter().map(f).fold(f32::MIN, f32::max).floor() + 2.0;
    let (i0, i1, j0, j1) = (lo(|c| c.0), hi(|c| c.0), lo(|c| c.1), hi(|c| c.1));
    let (across, down) = ((i1 - i0 + 1.0) as u64, (j1 - j0 + 1.0) as u64);
    let cells = across.checked_mul(down).filter(|&n| n <= 1 << 26)? as u32;
    let reach = match shape {
        1 => size / SQRT3,
        3 => size * 1.118_034,
        _ => size * std::f32::consts::FRAC_1_SQRT_2,
    } + 1.5;
    let edge = if shape == 4 { share(p, "dot") * size * 0.5 } else { share(p, "gap") * size * 0.5 };
    let mut op = OnlyParams::zeroed();
    op.g = [shape, p.index("mode").min(1) as u32, p.index("behind").min(2) as u32, across as u32];
    op.f[0] = [cos, sin, size, edge];
    op.f[1] = [cx, cy, i0, j0];
    op.f[2] = [down as f32, reach, 0.0, 0.0];
    op.c[0] = rgb(p.colour("gap_colour"));
    Some(OnlyPlan { pass: Pass::Pixelate(cells), op })
}

/// The mip levels of a `w` x `h` picture: (offset in pixels, width, height, 0), the picture
/// itself first.
fn mip_levels(w: usize, h: usize, wanted: usize) -> Vec<[u32; 4]> {
    let mut levels = vec![[0, w as u32, h as u32, 0]];
    let (mut lw, mut lh, mut offset) = (w, h, w * h);
    while levels.len() < wanted && (lw > 1 || lh > 1) {
        (lw, lh) = (lw.div_ceil(2), lh.div_ceil(2));
        levels.push([offset as u32, lw as u32, lh as u32, 0]);
        offset += lw * lh;
    }
    levels
}

/// Everything a run allocates on the device, in bytes (staging buffers included).
pub(super) fn device_bytes(pass: Pass, w: usize, h: usize) -> u64 {
    let pixels = (w * h) as u64 * 4;
    let mips: u64 = if pass.mipped() {
        mip_levels(w, h, MIP_LEVELS).iter().map(|l| l[1] as u64 * l[2] as u64 * 4).sum()
    } else {
        pixels
    };
    let cells = match pass {
        Pass::Pixelate(n) => u64::from(n) * 4,
        Pass::React(n, _) | Pass::Flow(n) => u64::from(n) * 2 * maths::CELL_BYTES,
        _ => 0,
    };
    mips + pixels * 3 + cells
}

pub(super) fn run_only(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, io: &Io<'_>, plan: &OnlyPlan) -> Option<wgpu::Buffer> {
    let count = w * h;
    let pixel_bytes = count as u64 * 4;
    let device = &context.device;
    let levels = mip_levels(w, h, if plan.pass.mipped() { MIP_LEVELS } else { 1 });
    let mip_bytes: u64 = levels.iter().map(|l| l[1] as u64 * l[2] as u64 * 4).sum();
    let storage = wgpu::BufferUsages::STORAGE;
    let mips = buffer(device, "inku fx mips", mip_bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", pixel_bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx gpu-only encoder") });
    io.load(context, &mut encoder, &mips)?;
    let mut keep: Vec<(wgpu::Buffer, wgpu::BindGroup)> = Vec::new();
    for pair in levels.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let dims = BoxDims { v: [a[0], a[1], a[2], 0], s: [b[0], b[1], b[2], b[1] * b[2]] };
        let params = uniform(context, "inku fx mip params", bytemuck::bytes_of(&dims));
        let group = bind(context, &pl.mip_down, &[&mips, &params]);
        dispatch(&mut encoder, "inku fx mip down", &pl.mip_down, &group, grid((b[1] * b[2]) as usize, 256));
        keep.push((params, group));
    }
    let mut op = plan.op;
    let mut held = None;
    match plan.pass {
        Pass::Fractal => {
            let work = (w as u64) * u64::from(op.g[2].max(1)) * u64::from(op.g[3] * op.g[3]);
            let band = (FRACTAL_BUDGET / work.max(1)).clamp(1, h as u64) as usize;
            let mut row = 0;
            loop {
                let end = (row + band).min(h);
                op.head = [row as u32, w as u32, h as u32, (end * w) as u32];
                let params = uniform(context, "inku fx fractal params", bytemuck::bytes_of(&op));
                let group = bind(context, &pl.fractal, &[&mips, &result, &params]);
                dispatch(&mut encoder, "inku fx fractal", &pl.fractal, &group, grid((end - row) * w, 256));
                keep.push((params, group));
                row = end;
                if row >= h {
                    break;
                }
                let next = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx fractal encoder") });
                context.submit("fx fractal band", [std::mem::replace(&mut encoder, next).finish()]);
            }
        }
        Pass::Colour => {
            op.head = [1, w as u32, h as u32, count as u32];
            let params = uniform(context, "inku fx colour params", bytemuck::bytes_of(&op));
            let group = bind(context, &pl.colour, &[&mips, &result, &params]);
            dispatch(&mut encoder, "inku fx colour", &pl.colour, &group, grid(count, 256));
            keep.push((params, group));
        }
        Pass::Pixelate(cells) => {
            op.head = [1, w as u32, h as u32, count as u32];
            let params = uniform(context, "inku fx pixelate params", bytemuck::bytes_of(&op));
            let colours = buffer(device, "inku fx pixelate cells", u64::from(cells) * 4, storage);
            let group = bind(context, &pl.pixel_cells, &[&mips, &colours, &params]);
            dispatch(&mut encoder, "inku fx pixelate cells", &pl.pixel_cells, &group, grid(cells as usize, 64));
            keep.push((params.clone(), group));
            let group = bind(context, &pl.pixel_draw, &[&mips, &result, &params, &colours]);
            dispatch(&mut encoder, "inku fx pixelate draw", &pl.pixel_draw, &group, grid(count, 256));
            keep.push((params, group));
            held = Some(colours);
        }
        Pass::Warp | Pass::Engrave | Pass::React(..) | Pass::Flow(_) => {
            op.head = [levels.len() as u32, w as u32, h as u32, count as u32];
            let table = buffer(device, "inku fx mip levels", (levels.len() * 16) as u64, storage | wgpu::BufferUsages::COPY_DST);
            context.queue.write_buffer(&table, 0, bytemuck::cast_slice(&levels));
            maths::encode(context, pl, &mut encoder, plan.pass, op, [&mips, &result, &table]);
            held = Some(table);
        }
        Pass::Depth | Pass::Frost => {
            op.head = [levels.len() as u32, w as u32, h as u32, count as u32];
            let table = buffer(device, "inku fx mip levels", (levels.len() * 16) as u64, storage | wgpu::BufferUsages::COPY_DST);
            context.queue.write_buffer(&table, 0, bytemuck::cast_slice(&levels));
            let params = uniform(context, "inku fx gpu-only params", bytemuck::bytes_of(&op));
            let pipeline = if plan.pass == Pass::Depth { &pl.depth } else { &pl.frost };
            let group = bind(context, pipeline, &[&mips, &result, &params, &table]);
            dispatch(&mut encoder, "inku fx gpu-only", pipeline, &group, grid(count, 256));
            keep.push((params, group));
            held = Some(table);
        }
    }
    let out = io.finish(context, encoder, &result, pixel_bytes);
    drop((keep, held));
    out
}
