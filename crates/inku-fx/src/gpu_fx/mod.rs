//! Layer effects on the GPU: where every effect runs, except the few that only the CPU does
//! (`effects::EffectKind::run_cpu`). Pixels are premultiplied RGBA, one `u32` each.
//!
//!   * Blur (Gaussian, Box, Triangle, and straight horizontal/vertical Motion): a chain of box
//!     blurs. Rows: a workgroup per 256 pixels, its window in shared memory; columns (and very
//!     wide rows): a thread per column segment with a sliding window. Between boxes the pixels
//!     stay on the device as 32-bit floats (16 bytes per pixel) and are rounded back to bytes
//!     after each axis, so a chain of three boxes per axis costs one upload and one readback.
//!   * Sharpen and Glow (that blur chain with a per-pixel step before and/or after) and Emboss
//!     (3 x 3): one neighbourhood kernel. Its divisions by 255 come from a table worked out on
//!     the CPU, since the shader's own division rounds differently now and then.
//!   * Invert, Brightness/Contrast/Gamma, Posterise, Threshold, Alpha Threshold, Vignette,
//!     Palette (its colours are chosen on the CPU) and Noise (an integer hash per pixel): one
//!     pointwise kernel, straight/premultiplied conversion in integer maths.
//!   * Fractal, Depth of field, Frost blur, Pixelate and the perceptual colour effects (Hue /
//!     saturation, Selective colour, Colour balance, Levels, Gradient map, Black & white): `only`.
//!   * ASCII art: a thread per cell averages it, then a thread per pixel picks the cell's glyph
//!     and draws it, in integer maths.
//!   * Ordered dither and pixel sort at an angle: the same pixels as their CPU kernels, which do
//!     the settings the GPU does not (the tests compare the two).
//!
//! `try_run` hands the pixels back (`Err`) whenever the GPU cannot or should not do the job (not
//! ready, a setting only the CPU does, buffer limits, out of memory, any validation problem).
//! `run_on_device` runs the same passes on pixels already on the device (the GPU canvas's
//! previews) and leaves the result there; the few effects planned from the pixels decline.
//! Nothing here ever panics on a device error: every submission sits inside error scopes. The
//! reference for what each effect draws is `golden` (hashes of the GPU's pictures).
//!
//! Files: planning and running an effect here (`try_run`, `plan_for`); `pipelines` (shaders and
//! pipelines), `passes` (each family's GPU passes), `only` (the effects written for the GPU alone).

use std::sync::{Mutex, mpsc};

use bytemuck::{Pod, Zeroable};

use crate::{EffectKind, Params};
use inku_gpu::{self as gpu, GpuContext};

/// Upper bound for everything one effect allocates on the device.
const MAX_TOTAL_BYTES: u64 = 1 << 31;

mod pipelines;
mod passes;
mod only;
#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) use tests::device_ready;
#[cfg(test)]
mod golden;
#[cfg(test)]
mod colour_tests;

use self::{only::*, passes::*, pipelines::*};
pub use self::pipelines::warm_up;

// ---- shaders -----------------------------------------------------------------------------------

// Shared WGSL helpers, each the GPU twin of the CPU helper it names. A shader lists the ones it
// uses in `build_pipelines`; they are prepended to its source.

// ---- entry point -------------------------------------------------------------------------------

enum Plan {
    Blur { radii: Vec<u32>, rows: bool, columns: bool },
    Point { fx: PointParams, lut: Option<Vec<f32>> },
    /// Optionally a per-pixel step before (`pre`, NEIGH mode), a Gaussian of `radii` per axis
    /// (rounded to bytes after each axis, as the CPU does), then `post` combining the original
    /// with the blurred picture. No radii and no `pre`: `post` alone, on the original.
    Neigh { pre: Option<u32>, pre_f: [f32; 4], radii: Option<Vec<u32>>, post: NeighParams },
    /// Bilinear sampling (`GATHER_WGSL`), with its offsets / per-step turns.
    Gather { ga: GatherParams, table: Vec<(f32, f32)> },
    /// Normal Map or Line Art on float maps (`MAP_*_WGSL`).
    Map(MapPlan),
    Gravity(crate::GravityPlan),
    Dither(crate::OrderedPlan),
    Sort(crate::SortPlan),
    Ascii(crate::AsciiPlan),
    /// Erosion: its passes (`effects::erosion_passes`), roughness, strength.
    Erosion(Vec<(u32, bool, u32, u32)>, f32, f32),
    /// A GPU-only effect (`only`).
    Only(OnlyPlan),
}

/// What `run_map` does: the map taken from the pixels, the Gaussians (box radii) applied to it,
/// then Normal Map's encoding or Line Art's edges, thickening and colours.
struct MapPlan {
    /// `MAP_FROM_PX_WGSL` mode.
    source: u32,
    /// Normal Map: smoothing; Line Art (Sobel): smoothing before the edges; Line Art (DoG): the
    /// first of the two Gaussians.
    boxes_a: Vec<u32>,
    /// Line Art (DoG): the second Gaussian (`None`: not DoG).
    boxes_b: Option<Vec<u32>>,
    /// Line Art: the edge strength step (threshold - band, 2 * band); `None` = Normal Map.
    edge: Option<[f32; 2]>,
    /// Line Art: thickening radius.
    thick: u32,
    /// The last step (`MAP_TO_PX_WGSL`).
    out: MapParams,
}

/// Run `kind` on the GPU if it is supported and worthwhile; `Err` hands the pixels back.
///
/// The result is written over `px` itself (its pages are already in memory: a fresh 64 MB
/// vector cost more page faults than the whole GPU run). `Err` hands `px` back unchanged.
pub(crate) fn try_run(kind: EffectKind, p: &Params, w: usize, h: usize, mut px: Vec<u32>) -> Result<Vec<u32>, Vec<u32>> {
    let Some((Io::Cpu { st: staging, .. }, readback)) = run_mapped(kind, p, w, h, Src::Pixels(&px)) else { return Err(px) };
    let copied = match readback.slice(..staging.bytes).get_mapped_range() {
        Ok(view) => {
            px.copy_from_slice(bytemuck::cast_slice(&view));
            true
        }
        Err(_) => false,
    };
    readback.unmap();
    if copied {
        keep_staging(staging);
        Ok(px)
    } else {
        Err(px)
    }
}

/// The host-visible buffers a run moves the pixels through, kept for the next run of the same
/// size (a slider being dragged): new ones cost page faults on every run, a few ms per 64 MB.
pub(super) struct Staging {
    upload: wgpu::Buffer,
    readback: wgpu::Buffer,
    bytes: u64,
}

static STAGING: Mutex<Option<Staging>> = Mutex::new(None);

fn staging(device: &wgpu::Device, bytes: u64) -> Staging {
    let kept = STAGING.lock().unwrap_or_else(|e| e.into_inner()).take();
    match kept {
        Some(s) if s.bytes == bytes => s,
        _ => Staging {
            upload: buffer(device, "inku fx upload", bytes, wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC),
            readback: buffer(device, "inku fx readback", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST),
            bytes,
        },
    }
}

fn keep_staging(s: Staging) {
    *STAGING.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
}

/// Let go of the kept transfer buffers (the effect bar closed).
pub fn release_staging() {
    STAGING.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// Where an effect's pixels come from: the CPU (uploaded through staging buffers, the result
/// read back) or a device buffer of `w * h` pixels (left as it is; the result stays on the
/// device: `run_on_device`).
#[derive(Clone, Copy)]
enum Src<'a> {
    Pixels(&'a [u32]),
    Device(&'a wgpu::Buffer),
}

impl<'a> Src<'a> {
    fn io(self, device: &wgpu::Device, bytes: u64) -> Io<'a> {
        match self {
            Src::Pixels(px) => Io::Cpu { px, st: staging(device, bytes) },
            Src::Device(input) => Io::Device { input },
        }
    }
}

/// A run's input and output (see `Src`): each family's runner loads its first buffer with
/// `load` and ends with `finish`.
pub(super) enum Io<'a> {
    Cpu { px: &'a [u32], st: Staging },
    Device { input: &'a wgpu::Buffer },
}

impl Io<'_> {
    /// Encode the input's copy into `target` (from offset 0, the layer's bytes).
    pub(super) fn load(&self, context: &GpuContext, encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) -> Option<()> {
        match self {
            Io::Cpu { px, st } => upload(context, st, px, encoder, target),
            Io::Device { input } => {
                copy_in_pieces(encoder, input, target, input.size().min(target.size()));
                Some(())
            }
        }
    }

    /// Submit the run, the result in `source` (`bytes` of it): read back into the mapped
    /// staging buffer, or (a device input) left where it is and returned.
    pub(super) fn finish(&self, context: &GpuContext, encoder: wgpu::CommandEncoder, source: &wgpu::Buffer, bytes: u64) -> Option<wgpu::Buffer> {
        match self {
            Io::Cpu { st, .. } => read_back(context, encoder, source, bytes, st.readback.clone()),
            Io::Device { .. } => {
                context.submit("fx on device", [encoder.finish()]);
                Some(source.clone())
            }
        }
    }
}

/// Run `kind` on the `w * h` premultiplied pixels in `input` (a device buffer of the shared
/// context, `STORAGE | COPY_SRC`, left unchanged) and return the buffer holding the result, on
/// the device: nothing goes through the CPU. Waits until the GPU has finished it (call it off
/// the UI thread). `None` when the GPU does not do it here (a setting only the CPU does, one
/// planned from the pixels, limits, a device error): run it on pixels instead.
pub fn run_on_device(kind: EffectKind, p: &Params, w: usize, h: usize, input: &wgpu::Buffer) -> Option<wgpu::Buffer> {
    let (_, result) = run_mapped(kind, p, w, h, Src::Device(input))?;
    let context = gpu::shared_context()?;
    context.wait(None, None).then_some(result)
}

/// Copy `px` into the staging upload buffer (mapping it waits for nothing: the run that used it
/// last has finished) and encode its copy into `target`.
fn upload(context: &GpuContext, st: &Staging, px: &[u32], encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) -> Option<()> {
    let slice = st.upload.slice(..st.bytes);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Write, move |result| {
        let _ = tx.send(result);
    });
    if !context.wait(None, None) {
        return None;
    }
    rx.recv_timeout(std::time::Duration::from_secs(1)).ok()?.ok()?;
    slice.get_mapped_range_mut().ok()?.copy_from_slice(bytemuck::cast_slice(px));
    st.upload.unmap();
    copy_in_pieces(encoder, &st.upload, target, st.bytes);
    Some(())
}

/// Run the GPU path from `src` up to the buffer holding the result (checked for device errors
/// before anything is read from it): a mapped readback buffer for pixels from the CPU, a device
/// buffer for a device input. `None`: the GPU does not do it.
fn run_mapped<'a>(kind: EffectKind, p: &Params, w: usize, h: usize, src: Src<'a>) -> Option<(Io<'a>, wgpu::Buffer)> {
    let count = w.checked_mul(h)?;
    if count == 0 || u32::try_from(w).is_err() || u32::try_from(h).is_err() {
        return None;
    }
    let px = match src {
        Src::Pixels(px) if px.len() == count => px,
        Src::Pixels(_) => return None,
        Src::Device(input) if input.size() >= count as u64 * 4 => &[],
        Src::Device(_) => return None,
    };
    let plan = plan_for(kind, p, w, h, px)?;
    let context = gpu::shared_context()?;
    let pipelines = pipelines(&context)?;
    let pl = &*pipelines;
    let limits = context.device.limits();
    let binding_limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
    match plan {
        Plan::Blur { radii, rows, columns } => {
            let float_bytes = (count as u64).checked_mul(16)?;
            let total = (count as u64).checked_mul(40)?;
            if float_bytes > binding_limit || total > MAX_TOTAL_BYTES {
                return None;
            }
            {
                let io = src.io(&context.device, (count * 4) as u64);
                let readback = guarded(&context.device, || run_blur(&context, pl, w, h, &io, &radii, rows, columns))?;
                Some((io, readback))
            }
        }
        Plan::Point { fx, lut } => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(2)? > MAX_TOTAL_BYTES {
                return None;
            }
            {
                let io = src.io(&context.device, (count * 4) as u64);
                let readback = guarded(&context.device, || run_point(&context, pl, w, h, &io, fx, lut.as_deref()))?;
                Some((io, readback))
            }
        }
        Plan::Neigh { pre, pre_f, radii, post } => {
            let float_bytes = (count as u64).checked_mul(16)?;
            let total = (count as u64).checked_mul(48)?;
            if float_bytes > binding_limit || total > MAX_TOTAL_BYTES {
                return None;
            }
            {
                let io = src.io(&context.device, (count * 4) as u64);
                let readback = guarded(&context.device, || run_neigh(&context, pl, w, h, &io, pre, pre_f, radii.as_deref(), post))?;
                Some((io, readback))
            }
        }
        Plan::Erosion(passes, rough, strength) => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES || passes.len() > 4096 {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_erosion(&context, pl, w, h, &io, &passes, rough, strength))?;
            Some((io, readback))
        }
        Plan::Sort(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            let longest = plan.layout.lines.iter().map(|l| l.1 as usize).max().unwrap_or(0);
            if pl.sort.is_none()
                || longest > SORT_MAX
                || plan.layout.lines.len() > 65_535
                || bytes > binding_limit
                || bytes.checked_mul(4)? > MAX_TOTAL_BYTES
            {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_sort(&context, pl, w, h, &io, &plan))?;
            Some((io, readback))
        }
        Plan::Dither(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_dither(&context, pl, w, h, &io, &plan))?;
            Some((io, readback))
        }
        Plan::Gravity(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            if plan.layout.lines.len() > 65_535 || bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_gravity(&context, pl, w, h, &io, &plan))?;
            Some((io, readback))
        }
        Plan::Map(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            let longest = w.max(h);
            if longest.div_ceil(64) > 65_535 || bytes > binding_limit
                || bytes.checked_mul(8)? > MAX_TOTAL_BYTES
            {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_map(&context, pl, w, h, &io, &plan))?;
            Some((io, readback))
        }
        Plan::Ascii(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(3)? > MAX_TOTAL_BYTES {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_ascii(&context, pl, w, h, &io, &plan))?;
            Some((io, readback))
        }
        Plan::Only(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            let mips = bytes.checked_mul(2)?; // (all the mip levels: under 4/3 of the layer)
            let cells = if let Pass::Pixelate(n) = plan.pass { u64::from(n) * 4 } else { 0 };
            if mips > binding_limit || cells > binding_limit || device_bytes(plan.pass, w, h) > MAX_TOTAL_BYTES {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_only(&context, pl, w, h, &io, &plan))?;
            Some((io, readback))
        }
        Plan::Gather { ga, table } => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES {
                return None;
            }
            let io = src.io(&context.device, bytes);
            let readback = guarded(&context.device, || run_gather(&context, pl, w, h, &io, ga, &table))?;
            Some((io, readback))
        }
    }
}

/// Decide what the GPU does for this effect and its settings (`None`: not this, see `try_run`).
fn plan_for(kind: EffectKind, p: &Params, w: usize, h: usize, px: &[u32]) -> Option<Plan> {
    let rgb = |c: [u8; 3]| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.0];
    match kind {
        EffectKind::Blur => {
            let radius = p.num("radius").max(0.0);
            let technique = p.index("technique");
            let axis = p.index("axis");
            let (radii, rows, columns): (Vec<usize>, bool, bool) = match technique {
                0 => (crate::gaussian_boxes(radius).to_vec(), axis != 2, axis != 1),
                1 => (vec![radius.round() as usize], axis != 2, axis != 1),
                2 => {
                    let half = (radius / 2.0).ceil() as usize;
                    (vec![half, half], axis != 2, axis != 1)
                }
                3 => {
                    let angle = p.num("angle").rem_euclid(180.0);
                    if angle == 0.0 {
                        (vec![radius.round() as usize], true, false)
                    } else if angle == 90.0 {
                        (vec![radius.round() as usize], false, true)
                    } else {
                        // (`effects::motion_blur`.)
                        let a = angle.to_radians();
                        let steps = radius.ceil().max(1.0) as i32;
                        if steps > 1 << 16 {
                            return None;
                        }
                        let ga = GatherParams {
                            head: [3, 0, 0, 0],
                            g: [steps as u32, 0, 0, 0],
                            f0: [a.cos() as f32, -(a.sin() as f32), 1.0 / (2 * steps + 1) as f32, 0.0],
                            f1: [0.0; 4],
                        };
                        return Some(Plan::Gather { ga, table: Vec::new() });
                    }
                }
                4 => {
                    let table = crate::bokeh_offsets(radius, p.index("shape"));
                    let boost = crate::bokeh_boost(p.num("boost"));
                    let ga = GatherParams { head: [4, 0, 0, 0], g: [table.len() as u32, 0, 0, 0], f0: [boost, 0.0, 0.0, 0.0], f1: [0.0; 4] };
                    return Some(Plan::Gather { ga, table });
                }
                5 | 6 => {
                    let spin = technique == 6;
                    let (cx, cy) = crate::radial_centre(w, h, p.num("cx"), p.num("cy"));
                    let table = crate::radial_steps(w, h, radius, spin);
                    let ga = GatherParams {
                        head: [5, 0, 0, 0],
                        g: [table.len() as u32, u32::from(spin), 0, 0],
                        f0: [cx, cy, 1.0 / table.len() as f32, 0.0],
                        f1: [0.0; 4],
                    };
                    return Some(Plan::Gather { ga, table });
                }
                _ => return None,
            };
            let radii: Vec<u32> = radii.into_iter().filter(|&r| r > 0).map(|r| r.min(1 << 20) as u32).collect();
            if radii.is_empty() || (!rows && !columns) {
                return None;
            }
            Some(Plan::Blur { radii, rows, columns })
        }
        EffectKind::Invert => {
            let flag = |key: &str| if p.flag(key) { 1.0 } else { 0.0 };
            Some(Plan::Point {
                fx: PointParams {
                    head: [1, 0, 0, 0],
                    f0: [(p.num("amount") / 100.0) as f32, flag("red"), flag("green"), flag("blue")],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: None,
            })
        }
        EffectKind::Brightness => {
            let b = (p.num("brightness") / 100.0) as f32;
            let c = ((p.num("contrast") / 100.0) as f32).clamp(-0.99, 0.99);
            let inv_gamma = 1.0 / (p.num("gamma") as f32).max(0.05);
            let factor = ((c + 1.0) * std::f32::consts::FRAC_PI_4).tan();
            let mut lut = vec![0f32; 256];
            for (i, v) in lut.iter_mut().enumerate() {
                let x = (i as f32 / 255.0).powf(inv_gamma);
                *v = ((x - 0.5) * factor + 0.5 + b).clamp(0.0, 1.0);
            }
            Some(Plan::Point {
                fx: PointParams { head: [2, 0, 0, 0], f0: [0.0; 4], f1: [0.0; 4], c0: [0.0; 4], c1: [0.0; 4] },
                lut: Some(lut),
            })
        }
        EffectKind::Posterise => {
            let n = (p.num("levels").round() as f32).max(2.0) - 1.0;
            Some(Plan::Point {
                fx: PointParams { head: [3, 0, 0, 0], f0: [n, 0.0, 0.0, 0.0], f1: [0.0; 4], c0: [0.0; 4], c1: [0.0; 4] },
                lut: None,
            })
        }
        EffectKind::Threshold => {
            let level = (p.num("level") / 100.0) as f32;
            let soft = (p.num("softness") / 100.0) as f32 * 0.5;
            Some(Plan::Point {
                fx: PointParams {
                    head: [4, 0, 0, 0],
                    f0: [level, soft, 0.0, 0.0],
                    f1: [0.0; 4],
                    c0: rgb(p.colour("dark")),
                    c1: rgb(p.colour("light")),
                },
                lut: None,
            })
        }
        EffectKind::AlphaThreshold => {
            let (level, above) = crate::alpha_threshold(p);
            let solid = u32::from(p.flag("solid"));
            Some(Plan::Point {
                fx: PointParams { head: [10, 0, 0, u32::from(level) | (u32::from(above) << 8) | (solid << 9)], f0: [0.0; 4], f1: [0.0; 4], c0: [0.0; 4], c1: [0.0; 4] },
                lut: None,
            })
        }
        EffectKind::Vignette => {
            let [r, g, b] = p.colour("colour");
            let (cx, cy, half_w, half_h) = crate::vignette_centre(p, w, h);
            Some(Plan::Point {
                fx: PointParams {
                    head: [7, 0, 0, u32::from_le_bytes([r, g, b, 0])],
                    f0: [
                        (p.num("amount") / 100.0) as f32,
                        (p.num("size") / 100.0) as f32,
                        0.05 + 0.5 * (p.num("softness") / 100.0) as f32,
                        0.0,
                    ],
                    f1: [cx, cy, half_w, half_h],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: None,
            })
        }
        EffectKind::Palette => {
            if px.is_empty() && !(1..=7).contains(&p.index("palette")) {
                return None; // (an adaptive palette's colours are picked from the pixels, on the CPU)
            }
            let colours = crate::palette_colours(p, px);
            let mut lut = crate::bayer_matrix(4);
            lut.extend(colours.iter().flatten());
            Some(Plan::Point {
                fx: PointParams {
                    head: [8, 0, 0, colours.len() as u32],
                    f0: [(p.num("dither") / 100.0) as f32 * 64.0, 0.0, 0.0, 0.0],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: Some(lut),
            })
        }
        EffectKind::Noise => {
            let seed = p.num("seed") as u32;
            let size = p.num("size").round().max(1.0) as u32;
            // (Carried as floats: both are small whole numbers, exact in an f32.)
            if seed > 1 << 24 || size > 1 << 24 {
                return None;
            }
            Some(Plan::Point {
                fx: PointParams {
                    head: [9, 0, 0, 0],
                    f0: [(p.num("amount") / 100.0) as f32 * 255.0, if p.flag("mono") { 1.0 } else { 0.0 }, size as f32, seed as f32],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: None,
            })
        }
        EffectKind::RgbShift => {
            // (`effects::run_rgbshift`.)
            let amount = p.num("amount") as f32;
            let a = p.num("angle").to_radians();
            let (cx, cy, k) = crate::rgbshift_centre(p, w, h, amount);
            let ga = GatherParams {
                head: [1, 0, 0, 0],
                g: [0; 4],
                f0: [a.cos() as f32 * amount, -(a.sin() as f32) * amount, k, if p.index("mode") == 1 { 1.0 } else { 0.0 }],
                f1: [cx, cy, 0.0, 0.0],
            };
            Some(Plan::Gather { ga, table: Vec::new() })
        }
        EffectKind::Distort => {
            // (`effects::run_distort`; the centre needs the image size: see `run_gather`.)
            let a = p.num("angle").to_radians();
            let ga = GatherParams {
                head: [2, 0, 0, 0],
                g: [p.index("kind").min(3) as u32, 0, 0, 0],
                f0: [(p.num("strength") / 100.0) as f32, p.num("size").max(1.0) as f32, p.num("cx") as f32, p.num("cy") as f32],
                f1: [a.cos() as f32, -(a.sin() as f32), a.sin() as f32, a.cos() as f32],
            };
            Some(Plan::Gather { ga, table: Vec::new() })
        }
        _ if kind.gpu_only() => only::plan(kind, p, w, h, px).map(Plan::Only),
        EffectKind::Erosion => {
            let (passes, rough, strength) = crate::erosion_passes(p);
            Some(Plan::Erosion(passes, rough, strength))
        }
        EffectKind::Dither => crate::ordered_plan(p).map(Plan::Dither),
        EffectKind::Ascii => Some(Plan::Ascii(crate::ascii_plan(p))),
        EffectKind::PixelSort => {
            // (Straight along rows or columns the CPU sorts contiguous lines faster than this
            // does: 37 against 53 ms at 4096 px. At any other angle the GPU is ~3x faster.)
            if p.num("direction").rem_euclid(90.0) == 0.0 {
                return None;
            }
            Some(Plan::Sort(crate::sort_plan(p, w, h)))
        }
        EffectKind::Gravity => Some(Plan::Gravity(crate::gravity_plan(p, w, h))),
        EffectKind::NormalMap => {
            // (`effects::run_normal`.)
            let smooth = p.num("smooth");
            let boxes_a = if smooth > 0.0 { gaussian_radii_raw(smooth) } else { Vec::new() };
            Some(Plan::Map(MapPlan {
                source: p.index("source").min(4) as u32,
                boxes_a,
                boxes_b: None,
                edge: None,
                thick: 0,
                out: MapParams {
                    head: [0; 4],
                    g: [u32::from(p.flag("invert")), 0, 0, 0],
                    f0: [p.num("strength") as f32 / 8.0, if p.flag("flip") { -1.0 } else { 1.0 }, 0.0, 0.0],
                    f1: [0.0; 4],
                    f2: [0.0; 4],
                },
            }))
        }
        EffectKind::LineArt => {
            // (`effects::run_lineart`.)
            let smooth = p.num("smooth");
            let sensitivity = (p.num("sensitivity") / 100.0) as f32;
            let (boxes_a, boxes_b) = if p.index("method") == 0 {
                (if smooth > 0.0 { gaussian_radii_raw(smooth) } else { Vec::new() }, None)
            } else {
                let s1 = 0.8 + smooth * 0.5;
                (gaussian_radii_raw(s1), Some(gaussian_radii_raw(s1 * 1.6)))
            };
            let threshold = 0.5 * (1.0 - sensitivity) + 0.02;
            let band = ((p.num("softness") / 100.0) as f32 * threshold).max(1e-4);
            let rgb = |c: [u8; 3]| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.0];
            Some(Plan::Map(MapPlan {
                source: 5,
                boxes_a,
                boxes_b,
                edge: Some([threshold - band, 2.0 * band]),
                thick: (p.num("thickness").round().max(1.0) as u32 - 1).min(64),
                out: MapParams {
                    head: [0, 0, 0, 1],
                    g: [u32::from(p.flag("clear")), 0, 0, 0],
                    f0: [0.0; 4],
                    f1: rgb(p.colour("ink")),
                    f2: rgb(p.colour("paper")),
                },
            }))
        }
        EffectKind::Sharpen => Some(Plan::Neigh {
            pre: None,
            pre_f: [0.0; 4],
            radii: Some(gaussian_radii(p.num("radius"))),
            post: NeighParams::new(2, [(p.num("amount") / 100.0) as f32, 0.0, 0.0, 0.0], [0; 4]),
        }),
        EffectKind::Glow => Some(Plan::Neigh {
            pre: Some(1),
            pre_f: [(p.num("threshold") / 100.0) as f32, 0.0, 0.0, 0.0],
            radii: Some(gaussian_radii(p.num("radius"))),
            post: NeighParams::new(3, [(p.num("intensity") / 100.0) as f32, 0.0, 0.0, 0.0], [0; 4]),
        }),
        EffectKind::Emboss => {
            let a = p.num("light").to_radians();
            Some(Plan::Neigh {
                pre: None,
                pre_f: [0.0; 4],
                radii: None,
                post: NeighParams::new(
                    4,
                    [a.cos() as f32, -(a.sin() as f32), p.num("depth") as f32 * 2.0, 0.0],
                    [u32::from(p.index("colours") == 1), 0, 0, 0],
                ),
            })
        }
        _ => None,
    }
}

/// Run `f` with validation and out-of-memory error scopes open, so a device problem becomes a
/// `None` (the layer is left as it was) instead of an uncaptured-error panic.
fn guarded<T>(device: &wgpu::Device, f: impl FnOnce() -> Option<T>) -> Option<T> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let result = f();
    let out_of_memory = pollster::block_on(memory.pop()).is_some();
    let invalid = pollster::block_on(validation.pop()).is_some();
    if out_of_memory || invalid { None } else { result }
}
