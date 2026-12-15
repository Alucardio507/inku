//! The effects that exist only on the GPU, with no CPU twin (`EffectKind::gpu_only`; their
//! settings are in `effects::gpu_only`): Fractal, Depth of field and Frost blur. Each is one
//! compute pass over the layer. Depth of field and Frost first build mip levels of it
//! (`mip_down.wgsl`), so a wide blur reads few samples from a smaller level (`mips.wgsl`).
//! Fractal runs in bands of rows, one submission each, so deep settings never hold the GPU
//! long enough for the driver to give up on it.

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

fn rgb(c: [u8; 3]) -> [f32; 4] {
    [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.0]
}

/// An effect's centre ("cx" / "cy", in % of the canvas) in pixels.
fn centre(p: &Params, w: usize, h: usize) -> (f32, f32) {
    ((p.num("cx") / 100.0 * (w as f64 - 1.0)) as f32, (p.num("cy") / 100.0 * (h as f64 - 1.0)) as f32)
}

pub(super) fn plan(kind: EffectKind, p: &Params, w: usize, h: usize) -> Option<OnlyPlan> {
    let zero = OnlyParams::zeroed();
    // Distances in the settings are shares of half the canvas's shorter side.
    let unit = (w.min(h) as f32 / 2.0).max(1.0);
    match kind {
        EffectKind::Fractal => {
            let (cx, cy) = centre(p, w, h);
            let step = 3.0 / w.min(h).max(1) as f64 / 2f64.powf(p.num("zoom").clamp(0.0, 30.0));
            let a = p.num("angle").to_radians();
            let scheme = p.index("colours");
            let colours: Vec<[u8; 3]> = match crate::effects::FRACTAL_SCHEMES.get(scheme) {
                Some(list) => list.to_vec(),
                None => vec![p.colour("low"), p.colour("mid"), p.colour("high"), p.colour("mid")],
            };
            let mut op = zero;
            op.g = [
                p.index("set").min(3) as u32,
                p.num("power").round().clamp(2.0, 8.0) as u32,
                p.num("iterations").round().clamp(1.0, 10_000.0) as u32,
                p.index("aa").min(3) as u32 + 1,
            ];
            op.f[0] = [cx, cy, p.num("re") as f32, p.num("im") as f32];
            op.f[1] = [(step * a.cos()) as f32, (step * a.sin()) as f32, 0.0, 0.0];
            op.f[2] = [p.num("jre") as f32, p.num("jim") as f32, (p.num("bands") / 32.0) as f32, (p.num("shift") / 100.0) as f32];
            op.f[3] = [(p.num("opacity") / 100.0) as f32, colours.len() as f32, p.index("inside").min(2) as f32, p.index("blend").min(5) as f32];
            op.f[4] = [if p.flag("clip") { 1.0 } else { 0.0 }, 0.0, 0.0, 0.0];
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
                crate::effects::bokeh_boost(p.num("boost")),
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
        _ => None,
    }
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
    let mips: u64 = if pass == Pass::Fractal {
        pixels
    } else {
        mip_levels(w, h, MIP_LEVELS).iter().map(|l| l[1] as u64 * l[2] as u64 * 4).sum()
    };
    mips + pixels * 3
}

pub(super) fn run_only(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &OnlyPlan) -> Option<wgpu::Buffer> {
    let count = w * h;
    let pixel_bytes = count as u64 * 4;
    let device = &context.device;
    let levels = mip_levels(w, h, if plan.pass == Pass::Fractal { 1 } else { MIP_LEVELS });
    let mip_bytes: u64 = levels.iter().map(|l| l[1] as u64 * l[2] as u64 * 4).sum();
    let storage = wgpu::BufferUsages::STORAGE;
    let mips = buffer(device, "inku fx mips", mip_bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", pixel_bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx gpu-only encoder") });
    upload(context, st, px, &mut encoder, &mips)?;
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
                context.queue.submit([std::mem::replace(&mut encoder, next).finish()]);
            }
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
    let out = read_back(context, encoder, &result, pixel_bytes, st.readback.clone());
    drop((keep, held));
    out
}
