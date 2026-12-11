//! Layer effects on the GPU.
//!
//! `effects::EffectKind::run` is the reference implementation of every effect (premultiplied RGBA,
//! one `u32` per pixel). This module is an optional fast path in front of it for the effects that
//! map well onto a GPU:
//!
//!   * Blur (Gaussian, Box, Triangle, and straight horizontal/vertical Motion): the same chain of
//!     box blurs as the CPU code. Rows: a workgroup per 256 pixels, its window in shared memory;
//!     columns (and very wide rows): a thread per column segment with a sliding window. Between
//!     boxes the pixels stay on the device as 32-bit floats (16 bytes per pixel) and are rounded
//!     back to bytes after each axis, exactly where `blur_line` rounds, so a chain of three boxes
//!     per axis costs one upload and one readback in total.
//!   * Sharpen and Glow (that blur chain with a per-pixel step before and/or after) and Emboss
//!     (3 x 3): one neighbourhood kernel. Its divisions by 255 come from a table the CPU worked
//!     out, since the shader's own division rounds differently now and then.
//!   * Invert, Brightness/Contrast/Gamma, Posterise, Threshold, Hue/Saturation/Lightness, Gradient
//!     Map, Vignette, Palette (its colours are still chosen on the CPU) and Noise (the same integer
//!     hash per pixel, so the grain is identical): one pointwise kernel that reproduces the CPU
//!     rounding steps (straight/premultiplied conversion in integer maths). Its float maths may
//!     round a channel one step differently now and then; the tests bound that.
//!
//!   * ASCII art: a thread per cell averages it, then a thread per pixel picks the cell's glyph and
//!     draws it, in the same integer maths as `effects::ascii` (so the bytes are identical).
//!
//! `try_run` returns `None` whenever the GPU cannot or should not do the job (not ready, small
//! image, unsupported setting, buffer limits, out of memory, any validation problem); the caller
//! then simply runs the CPU kernel. Nothing here ever panics on a device error: every submission
//! sits inside error scopes.

use std::sync::{Mutex, OnceLock, mpsc};

use bytemuck::{Pod, Zeroable};

use crate::{
    effects::{EffectKind, Params},
    gpu::{self, GpuContext},
};

/// Below this many pixels the upload/readback round trip is not worth it.
const MIN_PIXELS: usize = 1 << 18;
/// Upper bound for everything one effect allocates on the device.
const MAX_TOTAL_BYTES: u64 = 1 << 31;

// ---- shaders -----------------------------------------------------------------------------------

// Shared WGSL helpers, each the GPU twin of the CPU helper it names. A shader lists the ones it
// uses in `build_pipelines`; they are prepended to its source.

/// `effects::straight`: a premultiplied pixel as straight bytes (r, g, b, a).
const STRAIGHT_WGSL: &str = include_str!("gpu_fx/straight.wgsl");

/// `effects::premultiply` and `more::from_f`: straight colour back to a premultiplied pixel.
const PREMUL_WGSL: &str = include_str!("gpu_fx/premul.wgsl");

/// `effects::hash32` / `hash3`.
const HASH_WGSL: &str = include_str!("gpu_fx/hash.wgsl");

/// `effects::unit`: a hash as a number in [0, 1).
const UNIT_WGSL: &str = include_str!("gpu_fx/unit.wgsl");

/// `a / b` correctly rounded, as on the CPU (the shader's own division may be a reciprocal
/// multiplication, a unit in the last place off): of the shader's quotient and its two
/// neighbours, the one whose exact remainder (`fma`) is smallest (a tie goes to the even one).
const DIV_WGSL: &str = include_str!("gpu_fx/div.wgsl");

/// `effects::luma8`, of straight bytes.
const LUMA8_WGSL: &str = include_str!("gpu_fx/luma8.wgsl");

/// A pixel's bytes as floats, and `effects::pack` (rounded, clamped, kept premultiplied) back.
const PACK_WGSL: &str = include_str!("gpu_fx/pack.wgsl");

const TO_F_WGSL: &str = include_str!("gpu_fx/to_f.wgsl");

const FROM_F_WGSL: &str = include_str!("gpu_fx/from_f.wgsl");

/// One box blur along every row (`dims.w == 0`) or every column (`dims.w == 1`); each thread
/// walks one segment of a line with a sliding window, the line's ends repeating outward (as
/// `box_line` does). Segments (`s.x` long, the second dispatch dimension) keep thousands of
/// threads busy and every dispatch short: one thread per whole line held the GPU long enough
/// for the canvas's frames to queue behind it.
const BOX_WGSL: &str = include_str!("gpu_fx/box.wgsl");

/// The largest radius `BOX_ROWS_WGSL` takes (its workgroup tile holds 256 pixels and the window
/// either side); wider boxes go through `BOX_WGSL`.
const ROW_TILE_RADIUS: u32 = 64;

/// One box blur along every row, for radii up to `ROW_TILE_RADIUS`: a workgroup reads 256
/// pixels of one row and the window either side into shared memory (neighbouring threads,
/// neighbouring pixels: the reads combine), then each thread sums its own window from there.
const BOX_ROWS_WGSL: &str = include_str!("gpu_fx/box_rows.wgsl");

/// Pointwise colour effects, in place. Mirrors `effects::more` (including its integer
/// straight/premultiplied conversions and rounding).
const POINT_WGSL: &str = include_str!("gpu_fx/point.wgsl");

/// The per-pixel steps around a blur (Sharpen, Glow) and the 3 x 3 Emboss. Mirrors
/// `effects::more::run_sharpen` / `run_glow` / `run_emboss`, roundings included.
const NEIGH_WGSL: &str = include_str!("gpu_fx/neigh.wgsl");

/// Effects that move or mix pixels by bilinear samples: RGB Shift, Distort, and the angled
/// Motion, Bokeh, Zoom and Spin blurs. Mirrors `effects::sample` / `pack` and the loops in
/// `effects::motion_blur` and `effects::more` (same sample order, same sums); bokeh offsets and
/// zoom/spin steps come from the CPU in `table` (`more::bokeh_offsets`, `more::radial_steps`).
const GATHER_WGSL: &str = include_str!("gpu_fx/gather.wgsl");

/// The float-map effects (Normal Map, Line Art): a height or brightness map per pixel, blurred
/// and differentiated, then turned back into pixels. Mirrors `effects::more::run_normal` /
/// `run_lineart` and their helpers (`gauss_f32`, `box_row`, `max_row`). Every shader below starts
/// with `DIV_WGSL` and `MAP_COMMON`.
const MAP_COMMON: &str = include_str!("gpu_fx/map_common.wgsl");

/// Pixels to a map. mode 0 = luma, 1..4 = red, green, blue, opacity (Normal Map's sources, of
/// the premultiplied bytes); 5 = Line Art's brightness on white paper.
const MAP_FROM_PX_WGSL: &str = include_str!("gpu_fx/map_from_px.wgsl");

/// `more::box_row`, step 1: the running sum of every row (g.y = 0) or column (g.y = 1), one
/// thread per line, added in the CPU's order (the CPU differences a float prefix sum, and its
/// rounding is part of the result). `pre` at a pixel holds the sum up to and including it. The
/// loads come sixteen at a time (`MAP_SCAN_BODY`, unrolled) so they do not wait on the sums.
const MAP_SCAN_WGSL: &str = include_str!("gpu_fx/map_scan.wgsl");

/// `more::box_row`, step 2: every pixel's window, radius g.x, from the running sums.
const MAP_WINDOW_WGSL: &str = include_str!("gpu_fx/map_window.wgsl");

/// `MAP_SCAN_WGSL` with its loop body unrolled: sixteen loads, then their sums.
fn map_scan_source() -> String {
    let mut body = String::new();
    for k in 0..16 {
        body.push_str(&format!("        let v{k} = src[at + {k}u * step];\n"));
    }
    for k in 0..16 {
        body.push_str(&format!("        acc = acc + v{k};\n        pre[at + {k}u * step] = acc;\n"));
    }
    format!("{DIV_WGSL}{MAP_COMMON}{}", MAP_SCAN_WGSL.replace("MAP_SCAN_BODY\n", &body))
}

/// `more::max_row` along every row (g.y = 0) or column (g.y = 1), radius g.x.
const MAP_MAX_WGSL: &str = include_str!("gpu_fx/map_max.wgsl");

/// Line Art's edge strength: mode 0 = Sobel of `a`, 1 = difference of the two Gaussians `a`, `b`;
/// then `((e - f0.x) / f0.y).clamp(0, 1)` (f0 = threshold - band, 2 * band).
const MAP_EDGE_WGSL: &str = include_str!("gpu_fx/map_edge.wgsl");

/// Maps back to pixels. mode 0 = Normal Map (the height in `src`, g.x = invert; f0 = (strength,
/// flip)); 1 = Line Art (the line strength in `src`, g.x = transparent paper; f1 = ink,
/// f2 = paper).
const MAP_TO_PX_WGSL: &str = include_str!("gpu_fx/map_to_px.wgsl");

/// Gravity (`effects::fall_line` along `more::run_along`'s lines): one workgroup per line. Its
/// solid pixels are counted per thread, ranked across the workgroup, and each lands where the
/// CPU puts it; the line's other pixels take the fill. The line layout and every line's share of
/// the fall come from the CPU (`effects::gravity_plan`); the share is an f64 there, here a pair
/// of floats whose product with a whole number is rounded as the f64 one is.
const GRAVITY_WGSL: &str = include_str!("gpu_fx/gravity.wgsl");

/// Erosion: one `effects::morph_step` per dispatch (mode 0), or the final mix with the original
/// at `strength` (mode 1, `effects::lerp_pixel`). Integer maths throughout but that mix.
const MORPH_WGSL: &str = include_str!("gpu_fx/morph.wgsl");

/// Ordered dithering (Bayer, white noise, gradient noise), mirroring `effects::dither_core`'s
/// ordered branch and `Quantiser::ordered`: a pixel's level hangs on `frac > t`, so every
/// product is rounded on its own (`mul`) and every division exactly (`div`), as on the CPU, and
/// all tables come from the CPU (`effects::ordered_plan`). `tab`: the 256-entry tone table, the
/// Bayer matrix, the levels (or palette colours), then each level's bytes.
const DITHER_WGSL: &str = include_str!("gpu_fx/dither.wgsl");

/// Pixel Sort (`effects::sort_line` along `more::run_along`'s lines): one workgroup per line,
/// at most `SORT_MAX` pixels long. Every pixel's sort key and run test go to shared memory; one
/// thread then finds the runs exactly as the CPU walks them (its random lengths, edges, limits);
/// a bitonic sort by (run, key, place) orders each run as a stable sort does, and pixels outside
/// runs stay where they are. The pixels move by their old place.
const SORT_WGSL: &str = include_str!("gpu_fx/sort.wgsl");

/// The longest line `SORT_WGSL` sorts, and the workgroup memory it needs for that.
const SORT_MAX: usize = 4096;
const SORT_SHARED: u32 = 2 * 4096 * 4;

/// ASCII art (`effects::ascii`), first pass: a thread per cell sums its pixels
/// (`ascii::cell_stats`).
const ASCII_COMMON_WGSL: &str = include_str!("gpu_fx/ascii_common.wgsl");

const ASCII_CELLS_WGSL: &str = include_str!("gpu_fx/ascii_cells.wgsl");

/// Second pass: a thread per pixel picks its cell's glyph (`ascii::cell_glyph`) and draws it
/// (`ascii::draw_pixel`).
const ASCII_DRAW_WGSL: &str = include_str!("gpu_fx/ascii_draw.wgsl");

// ---- uniforms ----------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    v: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BoxDims {
    v: [u32; 4],
    s: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointParams {
    head: [u32; 4],
    f0: [f32; 4],
    f1: [f32; 4],
    c0: [f32; 4],
    c1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MapParams {
    head: [u32; 4],
    g: [u32; 4],
    f0: [f32; 4],
    f1: [f32; 4],
    f2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GatherParams {
    head: [u32; 4],
    g: [u32; 4],
    f0: [f32; 4],
    f1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct NeighParams {
    head: [u32; 4],
    f: [f32; 4],
    g: [u32; 4],
    /// i / 255 for every byte i (the shader's own division may round differently).
    div: [f32; 256],
}

impl NeighParams {
    fn new(mode: u32, f: [f32; 4], g: [u32; 4]) -> Self {
        let mut div = [0f32; 256];
        for (i, v) in div.iter_mut().enumerate() {
            *v = i as f32 / 255.0;
        }
        NeighParams { head: [mode, 0, 0, 0], f, g, div }
    }
}

// ---- pipelines ---------------------------------------------------------------------------------

struct Pipelines {
    to_f: wgpu::ComputePipeline,
    from_f: wgpu::ComputePipeline,
    boxed: wgpu::ComputePipeline,
    box_rows: wgpu::ComputePipeline,
    point: wgpu::ComputePipeline,
    neigh: wgpu::ComputePipeline,
    gather: wgpu::ComputePipeline,
    gravity: wgpu::ComputePipeline,
    morph: wgpu::ComputePipeline,
    dither: wgpu::ComputePipeline,
    /// (`None` on devices with less than `SORT_SHARED` of workgroup memory: Pixel Sort then
    /// stays on the CPU.)
    sort: Option<wgpu::ComputePipeline>,
    map_from_px: wgpu::ComputePipeline,
    map_scan: wgpu::ComputePipeline,
    map_window: wgpu::ComputePipeline,
    map_max: wgpu::ComputePipeline,
    map_edge: wgpu::ComputePipeline,
    map_to_px: wgpu::ComputePipeline,
    ascii_cells: wgpu::ComputePipeline,
    ascii_draw: wgpu::ComputePipeline,
}

static PIPELINES: OnceLock<Option<Pipelines>> = OnceLock::new();

fn build_pipelines(device: &wgpu::Device) -> Option<Pipelines> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let make = |label: &str, source: &str| crate::gpu_util::compute_pipeline(device, label, source, "main");
    let pipelines = Pipelines {
        to_f: make("inku fx to-float", TO_F_WGSL),
        from_f: make("inku fx from-float", FROM_F_WGSL),
        boxed: make("inku fx box blur", BOX_WGSL),
        box_rows: make("inku fx box blur rows", BOX_ROWS_WGSL),
        point: make("inku fx pointwise", &[STRAIGHT_WGSL, PREMUL_WGSL, HASH_WGSL, UNIT_WGSL, POINT_WGSL].concat()),
        neigh: make("inku fx neighbourhood", &[STRAIGHT_WGSL, PREMUL_WGSL, LUMA8_WGSL, PACK_WGSL, NEIGH_WGSL].concat()),
        gather: make("inku fx gather", &[DIV_WGSL, PACK_WGSL, GATHER_WGSL].concat()),
        gravity: make("inku fx gravity", &[STRAIGHT_WGSL, GRAVITY_WGSL].concat()),
        morph: make("inku fx erosion", &[HASH_WGSL, UNIT_WGSL, MORPH_WGSL].concat()),
        dither: make("inku fx ordered dither", &[STRAIGHT_WGSL, HASH_WGSL, DIV_WGSL, DITHER_WGSL].concat()),
        sort: (device.limits().max_compute_workgroup_storage_size >= SORT_SHARED).then(|| make("inku fx pixel sort", &[STRAIGHT_WGSL, LUMA8_WGSL, HASH_WGSL, DIV_WGSL, SORT_WGSL].concat())),
        map_from_px: make("inku fx map from pixels", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_FROM_PX_WGSL}")),
        map_scan: make("inku fx map scan", &map_scan_source()),
        map_window: make("inku fx map window", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_WINDOW_WGSL}")),
        map_max: make("inku fx map max", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_MAX_WGSL}")),
        map_edge: make("inku fx map edge", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_EDGE_WGSL}")),
        map_to_px: make("inku fx map to pixels", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_TO_PX_WGSL}")),
        ascii_cells: make("inku fx ascii cells", &[ASCII_COMMON_WGSL, ASCII_CELLS_WGSL].concat()),
        ascii_draw: make("inku fx ascii draw", &[ASCII_COMMON_WGSL, ASCII_DRAW_WGSL].concat()),
    };
    if pollster::block_on(scope.pop()).is_some() {
        crate::log::warn("GPU layer effects unavailable (shader validation failed); using the CPU effects");
        return None;
    }
    Some(pipelines)
}

fn pipelines(context: &GpuContext) -> Option<&'static Pipelines> {
    PIPELINES.get_or_init(|| build_pipelines(&context.device)).as_ref()
}

/// Build the effect pipelines on the GPU init thread so the first effect never waits for a shader
/// compile. Safe to call when the device is not ready (it does nothing).
pub(crate) fn warm_up() {
    if let Some(context) = gpu::shared_context() {
        let _ = pipelines(&context);
    }
}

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
    Gravity(crate::effects::GravityPlan),
    Dither(crate::effects::OrderedPlan),
    Sort(crate::effects::SortPlan),
    Ascii(crate::effects::AsciiPlan),
    /// Erosion: its passes (`effects::erosion_passes`), roughness, strength.
    Erosion(Vec<(u32, bool, u32, u32)>, f32, f32),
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

/// Run `kind` on the GPU if it is supported and worthwhile; `None` means "use the CPU kernel".
///
/// The result is written over `px` itself (its pages are already in memory: a fresh 64 MB
/// vector cost more page faults than the whole GPU run). `Err` hands `px` back unchanged.
pub(crate) fn try_run(kind: EffectKind, p: &Params, w: usize, h: usize, mut px: Vec<u32>) -> Result<Vec<u32>, Vec<u32>> {
    let Some((staging, readback)) = run_mapped(kind, p, w, h, &px) else { return Err(px) };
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
struct Staging {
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
pub(crate) fn release_staging() {
    STAGING.lock().unwrap_or_else(|e| e.into_inner()).take();
}

/// Copy `px` into the staging upload buffer (mapping it waits for nothing: the run that used it
/// last has finished) and encode its copy into `target`.
fn upload(context: &GpuContext, st: &Staging, px: &[u32], encoder: &mut wgpu::CommandEncoder, target: &wgpu::Buffer) -> Option<()> {
    let slice = st.upload.slice(..st.bytes);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Write, move |result| {
        let _ = tx.send(result);
    });
    context.instance.poll_all(true);
    rx.recv().ok()?.ok()?;
    slice.get_mapped_range_mut().ok()?.copy_from_slice(bytemuck::cast_slice(px));
    st.upload.unmap();
    encoder.copy_buffer_to_buffer(&st.upload, 0, target, 0, st.bytes);
    Some(())
}

/// Run the GPU path up to a mapped readback buffer holding the result (checked for device
/// errors before anything is copied out of it); `None`: use the CPU kernel.
fn run_mapped(kind: EffectKind, p: &Params, w: usize, h: usize, px: &[u32]) -> Option<(Staging, wgpu::Buffer)> {
    let count = w.checked_mul(h)?;
    if count < MIN_PIXELS || px.len() != count || u32::try_from(w).is_err() || u32::try_from(h).is_err() {
        return None;
    }
    if cpu_only() {
        return None;
    }
    let plan = plan_for(kind, p, w, h, px)?;
    let context = gpu::shared_context()?;
    let pl = pipelines(&context)?;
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
                let st = staging(&context.device, (count * 4) as u64);
                let readback = guarded(&context.device, || run_blur(&context, pl, w, h, px, &st, &radii, rows, columns))?;
                Some((st, readback))
            }
        }
        Plan::Point { fx, lut } => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(2)? > MAX_TOTAL_BYTES {
                return None;
            }
            {
                let st = staging(&context.device, (count * 4) as u64);
                let readback = guarded(&context.device, || run_point(&context, pl, w, h, px, &st, fx, lut.as_deref()))?;
                Some((st, readback))
            }
        }
        Plan::Neigh { pre, pre_f, radii, post } => {
            let float_bytes = (count as u64).checked_mul(16)?;
            let total = (count as u64).checked_mul(48)?;
            if float_bytes > binding_limit || total > MAX_TOTAL_BYTES {
                return None;
            }
            {
                let st = staging(&context.device, (count * 4) as u64);
                let readback = guarded(&context.device, || run_neigh(&context, pl, w, h, px, &st, pre, pre_f, radii.as_deref(), post))?;
                Some((st, readback))
            }
        }
        Plan::Erosion(passes, rough, strength) => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES || passes.len() > 4096 {
                return None;
            }
            let st = staging(&context.device, bytes);
            let readback = guarded(&context.device, || run_erosion(&context, pl, w, h, px, &st, &passes, rough, strength))?;
            Some((st, readback))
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
            let st = staging(&context.device, bytes);
            let readback = guarded(&context.device, || run_sort(&context, pl, w, h, px, &st, &plan))?;
            Some((st, readback))
        }
        Plan::Dither(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES {
                return None;
            }
            let st = staging(&context.device, bytes);
            let readback = guarded(&context.device, || run_dither(&context, pl, w, h, px, &st, &plan))?;
            Some((st, readback))
        }
        Plan::Gravity(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            if plan.layout.lines.len() > 65_535 || bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES {
                return None;
            }
            let st = staging(&context.device, bytes);
            let readback = guarded(&context.device, || run_gravity(&context, pl, w, h, px, &st, &plan))?;
            Some((st, readback))
        }
        Plan::Map(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            let longest = w.max(h);
            if longest.div_ceil(64) > 65_535 || bytes > binding_limit
                || bytes.checked_mul(8)? > MAX_TOTAL_BYTES
            {
                return None;
            }
            let st = staging(&context.device, bytes);
            let readback = guarded(&context.device, || run_map(&context, pl, w, h, px, &st, &plan))?;
            Some((st, readback))
        }
        Plan::Ascii(plan) => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(3)? > MAX_TOTAL_BYTES {
                return None;
            }
            let st = staging(&context.device, bytes);
            let readback = guarded(&context.device, || run_ascii(&context, pl, w, h, px, &st, &plan))?;
            Some((st, readback))
        }
        Plan::Gather { ga, table } => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(4)? > MAX_TOTAL_BYTES {
                return None;
            }
            let st = staging(&context.device, bytes);
            let readback = guarded(&context.device, || run_gather(&context, pl, w, h, px, &st, ga, &table))?;
            Some((st, readback))
        }
    }
}

/// `INKU_FX_CPU=1`: every effect on the CPU (for before/after measurements).
fn cpu_only() -> bool {
    static CPU: OnceLock<bool> = OnceLock::new();
    *CPU.get_or_init(|| std::env::var("INKU_FX_CPU").is_ok_and(|v| v == "1"))
}

/// Decide what the GPU would do for this effect and its settings, mirroring the CPU code's own
/// decisions (`effects::run_blur`, `effects::more::run_*`).
fn plan_for(kind: EffectKind, p: &Params, w: usize, h: usize, px: &[u32]) -> Option<Plan> {
    let rgb = |c: [u8; 3]| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.0];
    match kind {
        EffectKind::Blur => {
            let radius = p.num("radius").max(0.0);
            let technique = p.index("technique");
            let axis = p.index("axis");
            let (radii, rows, columns): (Vec<usize>, bool, bool) = match technique {
                0 => (crate::effects::gaussian_boxes(radius).to_vec(), axis != 2, axis != 1),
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
                    let table = crate::effects::bokeh_offsets(radius, p.index("shape"));
                    let boost = crate::effects::bokeh_boost(p.num("boost"));
                    let ga = GatherParams { head: [4, 0, 0, 0], g: [table.len() as u32, 0, 0, 0], f0: [boost, 0.0, 0.0, 0.0], f1: [0.0; 4] };
                    return Some(Plan::Gather { ga, table });
                }
                5 | 6 => {
                    let spin = technique == 6;
                    let (cx, cy) = crate::effects::radial_centre(w, h, p.num("cx"), p.num("cy"));
                    let table = crate::effects::radial_steps(w, h, radius, spin);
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
        EffectKind::HueSat => Some(Plan::Point {
            fx: PointParams {
                head: [5, 0, 0, 0],
                f0: [p.num("hue") as f32, (p.num("saturation") / 100.0) as f32, (p.num("lightness") / 100.0) as f32, 0.0],
                f1: [0.0; 4],
                c0: [0.0; 4],
                c1: [0.0; 4],
            },
            lut: None,
        }),
        EffectKind::GradientMap => Some(Plan::Point {
            fx: PointParams {
                head: [6, 0, 0, 0],
                f0: [(p.num("amount") / 100.0) as f32, 0.0, 0.0, 0.0],
                f1: rgb(p.colour("lights")),
                c0: rgb(p.colour("shadows")),
                c1: rgb(p.colour("mids")),
            },
            lut: None,
        }),
        // (Its centre needs the image size: filled in by `try_run`.)
        EffectKind::Vignette => {
            let [r, g, b] = p.colour("colour");
            Some(Plan::Point {
                fx: PointParams {
                    head: [7, 0, 0, u32::from_le_bytes([r, g, b, 0])],
                    f0: [
                        (p.num("amount") / 100.0) as f32,
                        (p.num("size") / 100.0) as f32,
                        0.05 + 0.5 * (p.num("softness") / 100.0) as f32,
                        0.0,
                    ],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: None,
            })
        }
        EffectKind::Palette => {
            let colours = crate::effects::palette_colours(p, px);
            let mut lut = crate::effects::bayer_matrix(4);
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
            // (`more::run_rgbshift`; the radial centre needs the image size: see `run_gather`.)
            let amount = p.num("amount") as f32;
            let a = p.num("angle").to_radians();
            let ga = GatherParams {
                head: [1, 0, 0, 0],
                g: [0; 4],
                f0: [a.cos() as f32 * amount, -(a.sin() as f32) * amount, amount, if p.index("mode") == 1 { 1.0 } else { 0.0 }],
                f1: [0.0; 4],
            };
            Some(Plan::Gather { ga, table: Vec::new() })
        }
        EffectKind::Distort => {
            // (`more::run_distort`; the centre needs the image size: see `run_gather`.)
            let a = p.num("angle").to_radians();
            let ga = GatherParams {
                head: [2, 0, 0, 0],
                g: [p.index("kind").min(3) as u32, 0, 0, 0],
                f0: [(p.num("strength") / 100.0) as f32, p.num("size").max(1.0) as f32, p.num("cx") as f32, p.num("cy") as f32],
                f1: [a.cos() as f32, -(a.sin() as f32), a.sin() as f32, a.cos() as f32],
            };
            Some(Plan::Gather { ga, table: Vec::new() })
        }
        EffectKind::Erosion => {
            let (passes, rough, strength) = crate::effects::erosion_passes(p);
            Some(Plan::Erosion(passes, rough, strength))
        }
        EffectKind::Dither => crate::effects::ordered_plan(p).map(Plan::Dither),
        EffectKind::Ascii => Some(Plan::Ascii(crate::effects::ascii_plan(p))),
        EffectKind::PixelSort => {
            // (Straight along rows or columns the CPU sorts contiguous lines faster than this
            // does: 37 against 53 ms at 4096 px. At any other angle the GPU is ~3x faster.)
            if p.num("direction").rem_euclid(90.0) == 0.0 {
                return None;
            }
            Some(Plan::Sort(crate::effects::sort_plan(p, w, h)))
        }
        EffectKind::Gravity => Some(Plan::Gravity(crate::effects::gravity_plan(p, w, h))),
        EffectKind::NormalMap => {
            // (`more::run_normal`.)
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
            // (`more::run_lineart`.)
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

/// The box radii of `effects::gaussian_boxes`, without the empty ones (a radius 0 box changes
/// nothing).
fn gaussian_radii(sigma: f64) -> Vec<u32> {
    crate::effects::gaussian_boxes(sigma).into_iter().filter(|&r| r > 0).map(|r| r.min(1 << 20) as u32).collect()
}

/// The box radii of `more::gauss_f32` (zero ones included: it skips them itself, and so does
/// `run_map`).
fn gaussian_radii_raw(sigma: f64) -> Vec<u32> {
    crate::effects::gaussian_boxes(sigma).into_iter().map(|r| r.min(1 << 20) as u32).collect()
}

/// Run `f` with validation and out-of-memory error scopes open, so a device problem becomes a
/// `None` (CPU fallback) instead of an uncaptured-error panic.
fn guarded<T>(device: &wgpu::Device, f: impl FnOnce() -> Option<T>) -> Option<T> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let result = f();
    let out_of_memory = pollster::block_on(memory.pop()).is_some();
    let invalid = pollster::block_on(validation.pop()).is_some();
    if out_of_memory || invalid { None } else { result }
}

// ---- helpers -----------------------------------------------------------------------------------

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage, mapped_at_creation: false })
}

fn uniform(context: &GpuContext, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let buf = buffer(&context.device, label, bytes.len() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&buf, 0, bytes);
    buf
}

fn bind(context: &GpuContext, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(index, buf)| wgpu::BindGroupEntry { binding: index as u32, resource: buf.as_entire_binding() })
        .collect();
    context.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("inku fx bindings"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// Workgroup grid for `count` items at `group` items per workgroup (kept 2-D so huge images do not
/// exceed the per-dimension dispatch limit; the shaders rebuild the linear index from it).
fn grid(count: usize, group: usize) -> (u32, u32) {
    let total = count.div_ceil(group).max(1) as u32;
    let x = total.min(4096);
    (x, total.div_ceil(x))
}

fn dispatch(encoder: &mut wgpu::CommandEncoder, label: &str, pipeline: &wgpu::ComputePipeline, bind_group: &wgpu::BindGroup, groups: (u32, u32)) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, 1);
}

/// Copy `source` into the mappable `readback`, wait for the GPU, and return `readback` mapped.
fn read_back(context: &GpuContext, mut encoder: wgpu::CommandEncoder, source: &wgpu::Buffer, bytes: u64, readback: wgpu::Buffer) -> Option<wgpu::Buffer> {
    encoder.copy_buffer_to_buffer(source, 0, &readback, 0, bytes);
    context.queue.submit([encoder.finish()]);
    let slice = readback.slice(..bytes);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    context.instance.poll_all(true);
    rx.recv().ok()?.ok()?;
    Some(readback)
}

// ---- kernels -----------------------------------------------------------------------------------

/// Everything a blur chain needs on the device: two float pictures (16 bytes per pixel each).
struct BlurChain<'a> {
    context: &'a GpuContext,
    pl: &'a Pipelines,
    w: usize,
    h: usize,
    float_a: wgpu::Buffer,
    float_b: wgpu::Buffer,
    whole: wgpu::Buffer,
    /// Uniforms and bind groups the encoded passes use, alive until submission.
    keep: Vec<(Option<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl<'a> BlurChain<'a> {
    fn new(context: &'a GpuContext, pl: &'a Pipelines, w: usize, h: usize) -> Self {
        let float_bytes = (w * h) as u64 * 16;
        let device = &context.device;
        let whole = Dims { v: [w as u32, h as u32, (w * h) as u32, 0] };
        BlurChain {
            context,
            pl,
            w,
            h,
            float_a: buffer(device, "inku fx float A", float_bytes, wgpu::BufferUsages::STORAGE),
            float_b: buffer(device, "inku fx float B", float_bytes, wgpu::BufferUsages::STORAGE),
            whole: uniform(context, "inku fx dims", bytemuck::bytes_of(&whole)),
            keep: Vec::new(),
        }
    }

    /// Encode the boxes of `radii` along rows or columns, from the bytes in `input` to the bytes
    /// in `output` (which may be the same buffer). Like `effects::blur_line`: floats in between
    /// the boxes, rounded back to premultiplied bytes at the end of the axis.
    fn axis(&mut self, encoder: &mut wgpu::CommandEncoder, input: &wgpu::Buffer, output: &wgpu::Buffer, radii: &[u32], vertical: bool) {
        let (context, pl, w, h) = (self.context, self.pl, self.w, self.h);
        let groups = grid(w * h, 256);
        let to_f = bind(context, &pl.to_f, &[input, &self.float_a, &self.whole]);
        dispatch(encoder, "inku fx to-float", &pl.to_f, &to_f, groups);
        self.keep.push((None, to_f));
        let mut in_a = true;
        for &radius in radii {
            let (lines, n) = if vertical { (w, h) } else { (h, w) };
            // (Each segment first sums its window: segments a few windows long keep that small.)
            let segment = (4 * (2 * radius as usize + 1)).clamp(128, n.max(1));
            let dims = BoxDims { v: [w as u32, h as u32, radius, u32::from(vertical)], s: [segment as u32, 0, 0, 0] };
            let params = uniform(context, "inku fx box params", bytemuck::bytes_of(&dims));
            let (from, to) = if in_a { (&self.float_a, &self.float_b) } else { (&self.float_b, &self.float_a) };
            if !vertical && radius <= ROW_TILE_RADIUS {
                let group = bind(context, &pl.box_rows, &[from, to, &params]);
                dispatch(encoder, "inku fx box rows", &pl.box_rows, &group, (w.div_ceil(256) as u32, h as u32));
                self.keep.push((Some(params), group));
                in_a = !in_a;
                continue;
            }
            let group = bind(context, &pl.boxed, &[from, to, &params]);
            dispatch(encoder, "inku fx box", &pl.boxed, &group, (lines.div_ceil(64) as u32, n.div_ceil(segment) as u32));
            in_a = !in_a;
            self.keep.push((Some(params), group));
        }
        let current = if in_a { &self.float_a } else { &self.float_b };
        let from_f = bind(context, &pl.from_f, &[current, output, &self.whole]);
        dispatch(encoder, "inku fx from-float", &pl.from_f, &from_f, groups);
        self.keep.push((None, from_f));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_blur(
    context: &GpuContext,
    pl: &Pipelines,
    w: usize,
    h: usize,
    px: &[u32],
    st: &Staging,
    radii: &[u32],
    rows: bool,
    columns: bool,
) -> Option<wgpu::Buffer> {
    let pixel_bytes = (w * h) as u64 * 4;
    // (Dispatch limits: column workgroups across, one row per workgroup down.)
    if w.div_ceil(64) > 65_535 || h > 65_535 {
        return None;
    }
    let device = &context.device;
    let pixels = buffer(
        device,
        "inku fx pixels",
        pixel_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx blur encoder") });
    upload(context, st, px, &mut encoder, &pixels)?;
    let mut chain = BlurChain::new(context, pl, w, h);
    if rows {
        chain.axis(&mut encoder, &pixels, &pixels, radii, false);
    }
    if columns {
        chain.axis(&mut encoder, &pixels, &pixels, radii, true);
    }
    read_back(context, encoder, &pixels, pixel_bytes, st.readback.clone())
}

fn run_point(
    context: &GpuContext,
    pl: &Pipelines,
    w: usize,
    h: usize,
    px: &[u32],
    st: &Staging,
    mut fx: PointParams,
    lut: Option<&[f32]>,
) -> Option<wgpu::Buffer> {
    let count = w * h;
    let pixel_bytes = count as u64 * 4;
    fx.head[1] = w as u32;
    fx.head[2] = count as u32;
    if fx.head[0] == 7 {
        // Vignette: the image's centre, and the distances that reach its edges.
        let (cx, cy) = ((w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0);
        fx.f1 = [cx, cy, cx.max(1.0), cy.max(1.0)];
    }

    let device = &context.device;
    let pixels = buffer(
        device,
        "inku fx pixels",
        pixel_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let table_len = lut.map_or(1, <[f32]>::len).max(1);
    let table = buffer(device, "inku fx lookup table", table_len as u64 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    if let Some(lut) = lut {
        context.queue.write_buffer(&table, 0, bytemuck::cast_slice(lut));
    }
    let params = uniform(context, "inku fx point params", bytemuck::bytes_of(&fx));
    let group = bind(context, &pl.point, &[&pixels, &params, &table]);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx point encoder") });
    upload(context, st, px, &mut encoder, &pixels)?;
    dispatch(&mut encoder, "inku fx pointwise", &pl.point, &group, grid(count, 256));
    read_back(context, encoder, &pixels, pixel_bytes, st.readback.clone())
}

#[allow(clippy::too_many_arguments)]
fn run_neigh(
    context: &GpuContext,
    pl: &Pipelines,
    w: usize,
    h: usize,
    px: &[u32],
    st: &Staging,
    pre: Option<u32>,
    pre_f: [f32; 4],
    radii: Option<&[u32]>,
    mut post: NeighParams,
) -> Option<wgpu::Buffer> {
    let count = w * h;
    let pixel_bytes = count as u64 * 4;
    if w.div_ceil(64) > 65_535 || h > 65_535 {
        return None;
    }
    let head = [0, w as u32, h as u32, count as u32];
    post.head[1..].copy_from_slice(&head[1..]);

    let device = &context.device;
    let storage = wgpu::BufferUsages::STORAGE;
    let original = buffer(device, "inku fx original", pixel_bytes, storage | wgpu::BufferUsages::COPY_DST);
    // The result (and, before that, the picture being blurred between steps).
    let work = buffer(device, "inku fx work", pixel_bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let soft = buffer(device, "inku fx blurred", if radii.is_some() { pixel_bytes } else { 4 }, storage);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx neighbourhood encoder") });
    upload(context, st, px, &mut encoder, &original)?;
    let mut keep: Vec<(wgpu::Buffer, wgpu::BindGroup)> = Vec::new();
    let groups = grid(count, 256);

    let mut chain = BlurChain::new(context, pl, if radii.is_some() { w } else { 0 }, h);
    if let Some(radii) = radii {
        // What gets blurred: the original, or the `pre` step's picture (in `work`).
        let mut input = &original;
        if let Some(mode) = pre {
            let mut params = NeighParams::new(mode, pre_f, [0; 4]);
            params.head[1..].copy_from_slice(&head[1..]);
            let params = uniform(context, "inku fx neighbourhood params", bytemuck::bytes_of(&params));
            let group = bind(context, &pl.neigh, &[&original, &soft, &work, &params]);
            dispatch(&mut encoder, "inku fx neighbourhood pre", &pl.neigh, &group, groups);
            keep.push((params, group));
            input = &work;
        }
        chain.axis(&mut encoder, input, &soft, radii, false);
        chain.axis(&mut encoder, &soft, &soft, radii, true);
    }

    let params = uniform(context, "inku fx neighbourhood params", bytemuck::bytes_of(&post));
    let group = bind(context, &pl.neigh, &[&original, &soft, &work, &params]);
    dispatch(&mut encoder, "inku fx neighbourhood", &pl.neigh, &group, groups);
    read_back(context, encoder, &work, pixel_bytes, st.readback.clone())
}

fn run_gather(
    context: &GpuContext,
    pl: &Pipelines,
    w: usize,
    h: usize,
    px: &[u32],
    st: &Staging,
    mut ga: GatherParams,
    table: &[(f32, f32)],
) -> Option<wgpu::Buffer> {
    let count = w * h;
    let pixel_bytes = count as u64 * 4;
    ga.head[1..].copy_from_slice(&[w as u32, h as u32, count as u32]);
    match ga.head[0] {
        // RGB shift: the lens centre, and the shift per pixel from it.
        1 => {
            let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
            ga.f0[2] /= (cx * cx + cy * cy).sqrt().max(1.0);
            ga.f1 = [cx, cy, 0.0, 0.0];
        }
        // Distort: the centre in pixels.
        2 => {
            ga.f0[2] = ga.f0[2] / 100.0 * w as f32;
            ga.f0[3] = ga.f0[3] / 100.0 * h as f32;
        }
        _ => {}
    }
    let device = &context.device;
    let storage = wgpu::BufferUsages::STORAGE;
    let source = buffer(device, "inku fx source", pixel_bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", pixel_bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let flat: Vec<f32> = table.iter().flat_map(|&(a, b)| [a, b]).collect();
    let table_buf = buffer(device, "inku fx gather table", (flat.len().max(2) * 4) as u64, storage | wgpu::BufferUsages::COPY_DST);
    if !flat.is_empty() {
        context.queue.write_buffer(&table_buf, 0, bytemuck::cast_slice(&flat));
    }
    let params = uniform(context, "inku fx gather params", bytemuck::bytes_of(&ga));
    let group = bind(context, &pl.gather, &[&source, &result, &params, &table_buf]);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx gather encoder") });
    upload(context, st, px, &mut encoder, &source)?;
    dispatch(&mut encoder, "inku fx gather", &pl.gather, &group, grid(count, 256));
    read_back(context, encoder, &result, pixel_bytes, st.readback.clone())
}

fn run_sort(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::effects::SortPlan) -> Option<wgpu::Buffer> {
    let bytes = (w * h) as u64 * 4;
    let layout = &plan.layout;
    let c = plan.words;
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct So {
        a: [u32; 4],
        b: [u32; 4],
        c: [u32; 4],
        d: [u32; 4],
        e: [u32; 4],
    }
    let so = So {
        a: [w as u32, h as u32, c[0], c[1]],
        b: [u32::from(layout.along_x), u32::from(layout.forward), layout.steps as u32, layout.kmin as u32],
        c: [c[2], c[3], c[4], c[5]],
        d: [c[6], c[7], c[8], c[9]],
        e: [layout.lines.len() as u32, 0, 0, 0],
    };
    let lines: Vec<[u32; 4]> = layout.lines.iter().map(|&(start, len)| [start, len, 0, 0]).collect();
    let device = &context.device;
    let storage = wgpu::BufferUsages::STORAGE;
    let source = buffer(device, "inku fx source", bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let offsets = buffer(device, "inku fx line offsets", (layout.offsets.len().max(1) * 4) as u64, storage | wgpu::BufferUsages::COPY_DST);
    let line_buf = buffer(device, "inku fx lines", (lines.len().max(1) * 16) as u64, storage | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&offsets, 0, bytemuck::cast_slice(&layout.offsets));
    context.queue.write_buffer(&line_buf, 0, bytemuck::cast_slice(&lines));
    let pipeline = pl.sort.as_ref()?;
    let params = uniform(context, "inku fx sort params", bytemuck::bytes_of(&so));
    let group = bind(context, pipeline, &[&source, &result, &params, &offsets, &line_buf]);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx sort encoder") });
    upload(context, st, px, &mut encoder, &source)?;
    dispatch(&mut encoder, "inku fx pixel sort", pipeline, &group, (lines.len() as u32, 1));
    read_back(context, encoder, &result, bytes, st.readback.clone())
}

fn run_dither(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::effects::OrderedPlan) -> Option<wgpu::Buffer> {
    let count = w * h;
    let bytes = count as u64 * 4;
    let mut tab: Vec<u32> = plan.lut.iter().map(|v| v.to_bits()).collect();
    tab.extend(plan.bayer.1.iter().map(|v| v.to_bits()));
    let work_at = tab.len() as u32;
    tab.extend(plan.work.iter().map(|v| v.to_bits()));
    let out_at = tab.len() as u32;
    tab.extend(plan.out.iter().map(|&[r, g, b]| u32::from_le_bytes([r, g, b, 0])));
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct Dt {
        a: [u32; 4],
        b: [u32; 4],
        c: [u32; 4],
        f: [f32; 4],
    }
    let dt = Dt {
        a: [w as u32, count as u32, plan.pattern, plan.quantiser],
        b: [plan.bayer.0, plan.seed, plan.out.len() as u32, work_at],
        c: [out_at, 0, 0, 0],
        f: [plan.strength, plan.spread, 0.0, 0.0],
    };
    let device = &context.device;
    let storage = wgpu::BufferUsages::STORAGE;
    let source = buffer(device, "inku fx source", bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let table = buffer(device, "inku fx dither tables", tab.len() as u64 * 4, storage | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&table, 0, bytemuck::cast_slice(&tab));
    let params = uniform(context, "inku fx dither params", bytemuck::bytes_of(&dt));
    let group = bind(context, &pl.dither, &[&source, &result, &params, &table]);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx dither encoder") });
    upload(context, st, px, &mut encoder, &source)?;
    dispatch(&mut encoder, "inku fx ordered dither", &pl.dither, &group, grid(count, 256));
    read_back(context, encoder, &result, bytes, st.readback.clone())
}

fn run_ascii(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::effects::AsciiPlan) -> Option<wgpu::Buffer> {
    let count = w * h;
    let bytes = count as u64 * 4;
    let (cols, rows) = (w.div_ceil(plan.cw as usize), h.div_ceil(plan.ch as usize));
    let rgb = |c: [u8; 3]| u32::from_le_bytes([c[0], c[1], c[2], 0]);
    let us = [
        [w as u32, h as u32, plan.cw, plan.ch],
        [cols as u32, rows as u32, plan.edge2, plan.bold as u32],
        [plan.ink_mode, rgb(plan.ink), plan.bg_mode, rgb(plan.paper)],
        [plan.dim, crate::effects::FONT_AT as u32, count as u32, 0],
    ];
    let device = &context.device;
    let storage = wgpu::BufferUsages::STORAGE;
    let source = buffer(device, "inku fx source", bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let cells = buffer(device, "inku fx ascii cells", (cols * rows) as u64 * 4, storage);
    let table = buffer(device, "inku fx ascii tables", plan.table.len() as u64 * 4, storage | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&table, 0, bytemuck::cast_slice(&plan.table));
    let params = uniform(context, "inku fx ascii params", bytemuck::cast_slice(&us));
    let first = bind(context, &pl.ascii_cells, &[&source, &cells, &params]);
    let second = bind(context, &pl.ascii_draw, &[&source, &result, &cells, &params, &table]);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx ascii encoder") });
    upload(context, st, px, &mut encoder, &source)?;
    dispatch(&mut encoder, "inku fx ascii cells", &pl.ascii_cells, &first, grid(cols * rows, 64));
    dispatch(&mut encoder, "inku fx ascii draw", &pl.ascii_draw, &second, grid(count, 256));
    read_back(context, encoder, &result, bytes, st.readback.clone())
}

#[allow(clippy::too_many_arguments)]
fn run_erosion(
    context: &GpuContext,
    pl: &Pipelines,
    w: usize,
    h: usize,
    px: &[u32],
    st: &Staging,
    passes: &[(u32, bool, u32, u32)],
    rough: f32,
    strength: f32,
) -> Option<wgpu::Buffer> {
    let count = w * h;
    let bytes = count as u64 * 4;
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct Mo {
        a: [u32; 4],
        b: [u32; 4],
        f: [f32; 4],
    }
    let device = &context.device;
    let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
    let original = buffer(device, "inku fx original", bytes, usage);
    let ping = buffer(device, "inku fx erosion A", bytes, usage);
    let pong = buffer(device, "inku fx erosion B", bytes, usage);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx erosion encoder") });
    upload(context, st, px, &mut encoder, &original)?;
    let groups = grid(count, 256);
    let mut keep = Vec::new();
    let mut current = &original;
    let mut pass = |encoder: &mut wgpu::CommandEncoder, from: &wgpu::Buffer, to: &wgpu::Buffer, mo: Mo| {
        let params = uniform(context, "inku fx erosion params", bytemuck::bytes_of(&mo));
        let group = bind(context, &pl.morph, &[from, &original, to, &params]);
        dispatch(encoder, "inku fx erosion", &pl.morph, &group, groups);
        keep.push((params, group));
    };
    for (k, &(step, take_min, key, seed)) in passes.iter().enumerate() {
        let to = if k % 2 == 0 { &ping } else { &pong };
        let mo = Mo { a: [w as u32, h as u32, 0, step], b: [u32::from(take_min), key, seed, 0], f: [rough, strength, 0.0, 0.0] };
        pass(&mut encoder, current, to, mo);
        current = to;
    }
    if strength < 1.0 {
        let to = if std::ptr::eq(current, &ping) { &pong } else { &ping };
        pass(&mut encoder, current, to, Mo { a: [w as u32, h as u32, 1, 0], b: [0; 4], f: [rough, strength, 0.0, 0.0] });
        current = to;
    }
    drop(pass);
    read_back(context, encoder, current, bytes, st.readback.clone())
}

fn run_gravity(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::effects::GravityPlan) -> Option<wgpu::Buffer> {
    let bytes = (w * h) as u64 * 4;
    let layout = &plan.layout;
    let [r, g, b] = plan.colour;
    #[repr(C)]
    #[derive(Clone, Copy, Pod, Zeroable)]
    struct Gv {
        a: [u32; 4],
        b: [u32; 4],
        c: [u32; 4],
    }
    let gv = Gv {
        a: [w as u32, h as u32, plan.mode, plan.fill],
        b: [u32::from(layout.along_x), u32::from(layout.forward), layout.steps as u32, layout.kmin as u32],
        c: [plan.near, plan.threshold as u32, u32::from_le_bytes([r, g, b, 0]), layout.lines.len() as u32],
    };
    let lines: Vec<[u32; 4]> = layout
        .lines
        .iter()
        .zip(&plan.shares)
        .map(|(&(start, len), &share)| {
            let hi = share as f32;
            let lo = (share - hi as f64) as f32;
            [start, len, hi.to_bits(), lo.to_bits()]
        })
        .collect();
    let device = &context.device;
    let storage = wgpu::BufferUsages::STORAGE;
    let source = buffer(device, "inku fx source", bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let offsets = buffer(device, "inku fx line offsets", (layout.offsets.len().max(1) * 4) as u64, storage | wgpu::BufferUsages::COPY_DST);
    let line_buf = buffer(device, "inku fx lines", (lines.len().max(1) * 16) as u64, storage | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&offsets, 0, bytemuck::cast_slice(&layout.offsets));
    context.queue.write_buffer(&line_buf, 0, bytemuck::cast_slice(&lines));
    let params = uniform(context, "inku fx gravity params", bytemuck::bytes_of(&gv));
    let group = bind(context, &pl.gravity, &[&source, &result, &params, &offsets, &line_buf]);
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx gravity encoder") });
    upload(context, st, px, &mut encoder, &source)?;
    dispatch(&mut encoder, "inku fx gravity", &pl.gravity, &group, (lines.len() as u32, 1));
    read_back(context, encoder, &result, bytes, st.readback.clone())
}

/// Normal Map / Line Art: see `MapPlan`.
fn run_map(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &MapPlan) -> Option<wgpu::Buffer> {
    let count = w * h;
    let bytes = count as u64 * 4;
    let device = &context.device;
    let storage = wgpu::BufferUsages::STORAGE;
    let source = buffer(device, "inku fx source", bytes, storage | wgpu::BufferUsages::COPY_DST);
    let result = buffer(device, "inku fx result", bytes, storage | wgpu::BufferUsages::COPY_SRC);
    let map = |label: &str| buffer(device, label, bytes, storage | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
    let (a, b, c, tmp) = (map("inku fx map A"), map("inku fx map B"), map("inku fx map C"), map("inku fx map tmp"));
    let mut keep: Vec<(wgpu::Buffer, wgpu::BindGroup)> = Vec::new();
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx map encoder") });
    upload(context, st, px, &mut encoder, &source)?;
    let groups = grid(count, 256);
    let head = |mode: u32| [w as u32, h as u32, count as u32, mode];
    let over255: Vec<f32> = (0..=510).map(|i| i as f32 / 255.0).collect();
    let table = buffer(device, "inku fx map table", over255.len() as u64 * 4, storage | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&table, 0, bytemuck::cast_slice(&over255));
    {
        let params = uniform(context, "inku fx map params", bytemuck::bytes_of(&MapParams { head: head(plan.source), g: [0; 4], f0: [0.0; 4], f1: [0.0; 4], f2: [0.0; 4] }));
        let group = bind(context, &pl.map_from_px, &[&source, &a, &params, &table]);
        dispatch(&mut encoder, "inku fx map from pixels", &pl.map_from_px, &group, groups);
        keep.push((params, group));
    }
    let mut stage = |encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer], mp: MapParams, groups: (u32, u32)| {
        let params = uniform(context, "inku fx map params", bytemuck::bytes_of(&mp));
        let mut all: Vec<&wgpu::Buffer> = buffers.to_vec();
        all.push(&params);
        let group = bind(context, pipeline, &all);
        dispatch(encoder, "inku fx map", pipeline, &group, groups);
        keep.push((params, group));
    };
    let plain = |mode: u32, g: [u32; 4]| MapParams { head: head(mode), g, f0: [0.0; 4], f1: [0.0; 4], f2: [0.0; 4] };

    // `gauss_f32` of `from` into `to` (through `tmp`): per box, rows then columns.
    let prefix = map("inku fx map prefix");
    let mut gauss = |encoder: &mut wgpu::CommandEncoder, from: &wgpu::Buffer, to: &wgpu::Buffer, boxes: &[u32]| {
        let mut current = from;
        for &radius in boxes.iter().filter(|&&r| r > 0) {
            stage(encoder, &pl.map_scan, &[current, &prefix], plain(0, [radius, 0, 0, 0]), (h.div_ceil(64) as u32, 1));
            stage(encoder, &pl.map_window, &[current, &prefix, &tmp], plain(0, [radius, 0, 0, 0]), groups);
            stage(encoder, &pl.map_scan, &[&tmp, &prefix], plain(0, [radius, 1, 0, 0]), (w.div_ceil(64) as u32, 1));
            stage(encoder, &pl.map_window, &[&tmp, &prefix, to], plain(0, [radius, 1, 0, 0]), groups);
            current = to;
        }
        if !std::ptr::eq(current, to) {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, bytes);
        }
    };
    // The map to finish from (Normal Map: the smoothed height; Line Art: the line strength).
    let finished = match (plan.edge, &plan.boxes_b) {
        (None, _) => {
            gauss(&mut encoder, &a, &b, &plan.boxes_a);
            &b
        }
        (Some(edge), boxes_b) => {
            gauss(&mut encoder, &a, &b, &plan.boxes_a);
            let mode = match boxes_b {
                Some(boxes_b) => {
                    gauss(&mut encoder, &a, &c, boxes_b);
                    1
                }
                None => 0,
            };
            let mp = MapParams { head: head(mode), g: [0; 4], f0: [edge[0], edge[1], 0.0, 0.0], f1: [0.0; 4], f2: [0.0; 4] };
            stage(&mut encoder, &pl.map_edge, &[&b, &c, &a], mp, groups);
            if plan.thick > 0 {
                stage(&mut encoder, &pl.map_max, &[&a, &tmp], plain(0, [plan.thick, 0, 0, 0]), groups);
                stage(&mut encoder, &pl.map_max, &[&tmp, &a], plain(0, [plan.thick, 1, 0, 0]), groups);
            }
            &a
        }
    };
    let mut out = plan.out;
    out.head = head(out.head[3]);
    stage(&mut encoder, &pl.map_to_px, &[finished, &result], out, groups);
    drop(stage);
    read_back(context, encoder, &result, bytes, st.readback.clone())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::Value;

    /// The shared GPU device, or None (no GPU on this machine: the tests skip).
    fn device_ready() -> bool {
        gpu::initialize_async();
        let started = std::time::Instant::now();
        while !gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let ready = gpu::shared_context().is_some_and(|c| pipelines(&c).is_some());
        if !ready {
            eprintln!("no GPU effects on this machine: skipping");
        }
        ready
    }

    /// A test picture: smooth colour ramps, hard edges, and every kind of alpha (0, 255 and in
    /// between), premultiplied. Big enough to take the GPU path (`MIN_PIXELS`).
    fn picture(w: usize, h: usize) -> Vec<u32> {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let n = crate::effects::tests_hash(x as u32, y as u32);
                let a = match (x / 37 + y / 23) % 4 {
                    0 => 255,
                    1 => 0,
                    2 => (n & 255) as u8,
                    _ => ((x * 255) / w) as u8,
                };
                let c = [((x * 255) / w) as u8, ((y * 255) / h) as u8, (n >> 8) as u8];
                let m = |v: u8| ((v as u32 * a as u32 + 127) / 255) as u8;
                px.push(u32::from_ne_bytes([m(c[0]), m(c[1]), m(c[2]), a]));
            }
        }
        px
    }

    /// GPU and CPU results agree: no channel more than `step` apart, and at most `share` of the
    /// pixels differing at all (float maths may round a value at .5 the other way now and then).
    fn agree(kind: EffectKind, p: &Params, step: u8, share: f64) {
        let (w, h) = (701, 503); // (odd sizes: rows that do not fill a workgroup)
        let px = picture(w, h);
        let Ok(gpu) = try_run(kind, p, w, h, px.clone()) else { panic!("{kind:?}: the GPU path declined") };
        let cpu = kind.run_cpu(p, w, h, px);
        let mut differing = 0usize;
        let mut worst = 0u8;
        for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            if g == c {
                continue;
            }
            differing += 1;
            let d = g.to_ne_bytes().iter().zip(c.to_ne_bytes()).map(|(a, b)| a.abs_diff(b)).max().unwrap_or(0);
            if d > worst {
                worst = d;
                if d > step {
                    eprintln!("{kind:?}: pixel ({}, {}) GPU {:08x} CPU {:08x}", i % w, i / w, g, c);
                }
            }
        }
        let allowed = (share * cpu.len() as f64).ceil() as usize;
        assert!(worst <= step, "{kind:?}: a channel differs by {worst} (allowed {step})");
        if std::env::var("INKU_FX_TEST_VERBOSE").is_ok() {
            eprintln!("{kind:?}: {differing} differ, worst {worst}");
        }
        assert!(differing <= allowed, "{kind:?}: {differing} pixels differ (allowed {allowed})");
    }

    fn params(kind: EffectKind, set: &[(&'static str, Value)]) -> Params {
        let mut p = Params::defaults(kind.params());
        for &(key, value) in set {
            p.set(key, value);
        }
        p
    }

    #[test]
    fn pointwise_colour_effects_match_the_cpu() {
        if !device_ready() {
            return;
        }
        agree(EffectKind::Invert, &params(EffectKind::Invert, &[("amount", Value::Num(63.0))]), 1, 0.001);
        agree(EffectKind::Brightness, &params(EffectKind::Brightness, &[("brightness", Value::Num(12.0)), ("contrast", Value::Num(30.0)), ("gamma", Value::Num(1.4))]), 1, 0.001);
        agree(EffectKind::Posterise, &params(EffectKind::Posterise, &[("levels", Value::Num(5.0))]), 1, 0.001);
        agree(EffectKind::Threshold, &params(EffectKind::Threshold, &[("softness", Value::Num(20.0))]), 1, 0.001);
        agree(EffectKind::HueSat, &params(EffectKind::HueSat, &[("hue", Value::Num(40.0)), ("saturation", Value::Num(-30.0)), ("lightness", Value::Num(15.0))]), 1, 0.001);
    }

    #[test]
    fn gradient_map_and_vignette_match_the_cpu() {
        if !device_ready() {
            return;
        }
        agree(EffectKind::GradientMap, &params(EffectKind::GradientMap, &[]), 1, 0.001);
        agree(EffectKind::GradientMap, &params(EffectKind::GradientMap, &[("amount", Value::Num(45.0))]), 1, 0.001);
        agree(EffectKind::Vignette, &params(EffectKind::Vignette, &[]), 1, 0.001);
        agree(EffectKind::Vignette, &params(EffectKind::Vignette, &[("colour", Value::Colour([200, 40, 90])), ("softness", Value::Num(0.0)), ("size", Value::Num(35.0))]), 1, 0.001);
    }

    #[test]
    fn palette_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        // Fixed palettes with whole-number colours: the distances are exact on both sides.
        for (palette, dither) in [(1, 0.0), (3, 40.0), (6, 100.0), (7, 0.0)] {
            agree(EffectKind::Palette, &params(EffectKind::Palette, &[("palette", Value::Index(palette)), ("dither", Value::Num(dither))]), 0, 0.0);
        }
        // Adaptive colours are fractions: a near tie may go the other way for the odd pixel.
        agree(EffectKind::Palette, &params(EffectKind::Palette, &[("count", Value::Num(12.0)), ("dither", Value::Num(30.0))]), 255, 0.0005);
    }

    #[test]
    fn noise_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        agree(EffectKind::Noise, &params(EffectKind::Noise, &[]), 1, 0.001);
        agree(EffectKind::Noise, &params(EffectKind::Noise, &[("mono", Value::Flag(false)), ("size", Value::Num(3.0)), ("seed", Value::Num(417.0)), ("amount", Value::Num(80.0))]), 1, 0.001);
    }

    #[test]
    fn blur_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        // (Box 150: wider than the row tile, through the sliding-window kernel.)
        for (technique, radius) in [(0, 3.0), (0, 11.5), (1, 6.0), (2, 9.0), (1, 150.0)] {
            agree(EffectKind::Blur, &params(EffectKind::Blur, &[("technique", Value::Index(technique)), ("radius", Value::Num(radius))]), 1, 0.001);
        }
    }

    #[test]
    fn sharpen_glow_and_emboss_match_the_cpu() {
        if !device_ready() {
            return;
        }
        agree(EffectKind::Sharpen, &params(EffectKind::Sharpen, &[]), 1, 0.001);
        agree(EffectKind::Sharpen, &params(EffectKind::Sharpen, &[("amount", Value::Num(250.0)), ("radius", Value::Num(6.0))]), 1, 0.001);
        agree(EffectKind::Glow, &params(EffectKind::Glow, &[]), 1, 0.001);
        agree(EffectKind::Glow, &params(EffectKind::Glow, &[("radius", Value::Num(40.0)), ("threshold", Value::Num(20.0)), ("intensity", Value::Num(180.0))]), 2, 0.001);
        agree(EffectKind::Emboss, &params(EffectKind::Emboss, &[]), 1, 0.001);
        agree(EffectKind::Emboss, &params(EffectKind::Emboss, &[("light", Value::Num(20.0)), ("depth", Value::Num(13.0)), ("colours", Value::Index(1))]), 1, 0.001);
    }

    #[test]
    fn sampling_effects_match_the_cpu() {
        if !device_ready() {
            return;
        }
        let blur = |set: &[(&'static str, Value)]| params(EffectKind::Blur, set);
        agree(EffectKind::Blur, &blur(&[("technique", Value::Index(3)), ("angle", Value::Num(33.0)), ("radius", Value::Num(9.0))]), 1, 0.001);
        agree(EffectKind::Blur, &blur(&[("technique", Value::Index(4))]), 1, 0.001);
        agree(EffectKind::Blur, &blur(&[("technique", Value::Index(4)), ("shape", Value::Index(1)), ("boost", Value::Num(80.0))]), 1, 0.001);
        agree(EffectKind::Blur, &blur(&[("technique", Value::Index(5)), ("radius", Value::Num(40.0))]), 1, 0.001);
        agree(EffectKind::Blur, &blur(&[("technique", Value::Index(6)), ("radius", Value::Num(40.0)), ("cx", Value::Num(30.0))]), 1, 0.001);
        agree(EffectKind::RgbShift, &params(EffectKind::RgbShift, &[("angle", Value::Num(20.0))]), 1, 0.001);
        agree(EffectKind::RgbShift, &params(EffectKind::RgbShift, &[("mode", Value::Index(1)), ("amount", Value::Num(25.0))]), 1, 0.001);
        for kind in 0..4 {
            agree(EffectKind::Distort, &params(EffectKind::Distort, &[("kind", Value::Index(kind)), ("angle", Value::Num(25.0))]), 1, 0.001);
        }
    }

    #[test]
    fn pixel_sort_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        let s = |set: &[(&'static str, Value)]| params(EffectKind::PixelSort, set);
        // (Exact: the pixels only move.)
        for by in 0..7 {
            agree(EffectKind::PixelSort, &s(&[("by", Value::Index(by)), ("direction", Value::Num(11.0))]), 0, 0.0);
        }
        for mode in 0..4 {
            agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(mode)), ("direction", Value::Num(33.0)), ("order", Value::Index(1))]), 0, 0.0);
        }
        agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(1)), ("invert", Value::Flag(true)), ("direction", Value::Num(260.0))]), 0, 0.0);
        agree(EffectKind::PixelSort, &s(&[("length", Value::Num(40.0)), ("skip_clear", Value::Flag(false)), ("direction", Value::Num(181.0))]), 0, 0.0);
        // (Straight along rows or columns: the CPU's, which is faster there.)
        for direction in [0.0, 90.0, 180.0, 270.0] {
            assert!(try_run(EffectKind::PixelSort, &s(&[("direction", Value::Num(direction))]), 701, 503, picture(701, 503)).is_err());
        }
        agree(EffectKind::PixelSort, &s(&[("mode", Value::Index(3)), ("length", Value::Num(17.0)), ("direction", Value::Num(123.0)), ("seed", Value::Num(55.0))]), 0, 0.0);
    }

    #[test]
    fn ascii_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        let a = |set: &[(&'static str, Value)]| params(EffectKind::Ascii, set);
        for charset in 0..5 {
            agree(EffectKind::Ascii, &a(&[("charset", Value::Index(charset))]), 0, 0.0);
        }
        agree(EffectKind::Ascii, &a(&[("edges", Value::Index(1)), ("ink", Value::Index(1)), ("background", Value::Index(2)), ("size", Value::Num(7.0)), ("bold", Value::Flag(true))]), 0, 0.0);
        agree(EffectKind::Ascii, &a(&[("edges", Value::Index(2)), ("ink", Value::Index(2)), ("background", Value::Index(1)), ("dense", Value::Index(1)), ("height", Value::Num(235.0))]), 0, 0.0);
        agree(EffectKind::Ascii, &a(&[("size", Value::Num(64.0)), ("contrast", Value::Num(250.0)), ("brightness", Value::Num(-30.0))]), 0, 0.0);
    }

    #[test]
    fn ordered_dither_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        let d = |set: &[(&'static str, Value)]| params(EffectKind::Dither, set);
        for method in [8usize, 10, 11] {
            for palette in 0..5 {
                agree(EffectKind::Dither, &d(&[("method", Value::Index(method)), ("palette", Value::Index(palette))]), 0, 0.0);
            }
            agree(
                EffectKind::Dither,
                &d(&[
                    ("method", Value::Index(method)),
                    ("palette", Value::Index(1)),
                    ("levels", Value::Num(5.0)),
                    ("gamma", Value::Flag(true)),
                    ("brightness", Value::Num(12.0)),
                    ("contrast", Value::Num(-20.0)),
                    ("strength", Value::Num(140.0)),
                ]),
                0,
                0.0,
            );
            agree(EffectKind::Dither, &d(&[("method", Value::Index(method)), ("tones", Value::Num(6.0)), ("dark", Value::Colour([30, 10, 80])), ("bayer", Value::Index(3))]), 0, 0.0);
        }
        // (Halftone, error diffusion, big pixels and dithered transparency stay on the CPU.)
        for set in [&[("method", Value::Index(9))][..], &[("method", Value::Index(0))], &[("method", Value::Index(8)), ("pixel", Value::Num(3.0))]] {
            assert!(try_run(EffectKind::Dither, &d(set), 701, 503, picture(701, 503)).is_err());
        }
    }

    #[test]
    fn erosion_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        let e = |set: &[(&'static str, Value)]| params(EffectKind::Erosion, set);
        for object in 0..3 {
            for operation in 0..4 {
                agree(EffectKind::Erosion, &e(&[("object", Value::Index(object)), ("operation", Value::Index(operation))]), 0, 0.0);
            }
        }
        for shape in 0..5 {
            agree(EffectKind::Erosion, &e(&[("shape", Value::Index(shape)), ("radius", Value::Num(4.0)), ("roughness", Value::Num(30.0))]), 0, 0.0);
        }
        // (The partial strength mixes in floats: the odd channel a step off.)
        agree(EffectKind::Erosion, &e(&[("strength", Value::Num(45.0))]), 1, 0.001);
    }

    #[test]
    fn gravity_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        let g = |set: &[(&'static str, Value)]| params(EffectKind::Gravity, set);
        // (Exact: the pixels only move, and land where the CPU puts them.)
        for direction in [270.0, 0.0, 90.0, 180.0, 67.0, 134.0, 333.0] {
            agree(EffectKind::Gravity, &g(&[("direction", Value::Num(direction)), ("amount", Value::Num(53.0)), ("variation", Value::Num(40.0))]), 0, 0.0);
        }
        agree(EffectKind::Gravity, &g(&[("empty", Value::Index(1)), ("tolerance", Value::Num(35.0)), ("direction", Value::Num(201.0))]), 0, 0.0);
        agree(EffectKind::Gravity, &g(&[("empty", Value::Index(2)), ("threshold", Value::Num(40.0))]), 0, 0.0);
        agree(EffectKind::Gravity, &g(&[("empty", Value::Index(3)), ("threshold", Value::Num(60.0)), ("direction", Value::Num(45.0))]), 0, 0.0);
    }

    #[test]
    fn normal_map_and_line_art_match_the_cpu() {
        if !device_ready() {
            return;
        }
        let normal = |set: &[(&'static str, Value)]| params(EffectKind::NormalMap, set);
        agree(EffectKind::NormalMap, &normal(&[]), 1, 0.001);
        agree(EffectKind::NormalMap, &normal(&[("smooth", Value::Num(4.0)), ("source", Value::Index(4)), ("invert", Value::Flag(true)), ("flip", Value::Flag(true))]), 1, 0.001);
        let line = |set: &[(&'static str, Value)]| params(EffectKind::LineArt, set);
        agree(EffectKind::LineArt, &line(&[]), 1, 0.001);
        agree(EffectKind::LineArt, &line(&[("smooth", Value::Num(0.0)), ("thickness", Value::Num(3.0)), ("clear", Value::Flag(true))]), 1, 0.001);
        agree(EffectKind::LineArt, &line(&[("method", Value::Index(1)), ("ink", Value::Colour([20, 40, 160]))]), 1, 0.001);
    }

    /// The map blur is the CPU's `gauss_f32` to the last bit (its float prefix sums and divisions
    /// in the same order and rounding), which Normal Map's flat slopes need (see `over255`).
    #[test]
    fn map_blur_is_the_cpus_to_the_bit() {
        if !device_ready() {
            return;
        }
        let (w, h) = (701usize, 503usize);
        let map: Vec<f32> = (0..w * h).map(|i| (crate::effects::tests_hash(i as u32, 7) & 255) as f32 / 255.0).collect();
        // (One box of radius 1 per axis: gaussian_boxes(1.0) is [0, 0, 1].)
        assert_eq!(crate::effects::gaussian_boxes(1.0), [0, 0, 1]);
        let cpu = crate::effects::tests_gauss_f32(&map, w, h, 1.0);
        let context = gpu::shared_context().unwrap();
        let pl = pipelines(&context).unwrap();
        let device = &context.device;
        let bytes = (w * h * 4) as u64;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let buf = |label| buffer(device, label, bytes, usage);
        let (a, tmp, b, prefix) = (buf("a"), buf("t"), buf("b"), buf("prefix"));
        context.queue.write_buffer(&a, 0, bytemuck::cast_slice(&map));
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut keep = Vec::new();
        for (from, to, g, lines) in [(&a, &tmp, [1u32, 0, 0, 0], h), (&tmp, &b, [1, 1, 0, 0], w)] {
            let mp = MapParams { head: [w as u32, h as u32, (w * h) as u32, 0], g, f0: [0.0; 4], f1: [0.0; 4], f2: [0.0; 4] };
            let params = uniform(&context, "p", bytemuck::bytes_of(&mp));
            let scan = bind(&context, &pl.map_scan, &[from, &prefix, &params]);
            dispatch(&mut encoder, "scan", &pl.map_scan, &scan, (lines.div_ceil(64) as u32, 1));
            let window = bind(&context, &pl.map_window, &[from, &prefix, to, &params]);
            dispatch(&mut encoder, "window", &pl.map_window, &window, grid(w * h, 256));
            keep.push((params, scan, window));
        }
        let rb = buffer(device, "rb", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let rb = read_back(&context, encoder, &b, bytes, rb).unwrap();
        let view = rb.slice(..).get_mapped_range().unwrap();
        let gpu: &[f32] = bytemuck::cast_slice(&view);
        let differ = (0..w * h).filter(|&i| gpu[i].to_bits() != cpu[i].to_bits()).count();
        assert_eq!(differ, 0, "{differ} of {} map values differ", w * h);
    }

    /// Times the GPU path against the CPU kernel at 4096 x 4096 (median of 5 each):
    /// `cargo test --release effect_timings -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn effect_timings() {
        if !device_ready() {
            return;
        }
        let (w, h) = (4096, 4096);
        let px = picture(w, h);
        let median = |f: &mut dyn FnMut()| {
            let mut t: Vec<f64> = (0..5)
                .map(|_| {
                    let s = std::time::Instant::now();
                    f();
                    s.elapsed().as_secs_f64() * 1000.0
                })
                .collect();
            t.sort_by(f64::total_cmp);
            t[2]
        };
        let cases: Vec<(EffectKind, Params)> = vec![
            (EffectKind::Invert, params(EffectKind::Invert, &[])),
            (EffectKind::Blur, params(EffectKind::Blur, &[])),
            (EffectKind::Sharpen, params(EffectKind::Sharpen, &[])),
            (EffectKind::Glow, params(EffectKind::Glow, &[])),
            (EffectKind::Emboss, params(EffectKind::Emboss, &[])),
            (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(3)), ("angle", Value::Num(33.0))])),
            (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(4))])),
            (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(5))])),
            (EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(6))])),
            (EffectKind::RgbShift, params(EffectKind::RgbShift, &[])),
            (EffectKind::Distort, params(EffectKind::Distort, &[])),
            (EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8))])),
            (EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8)), ("palette", Value::Index(4))])),
            (EffectKind::PixelSort, params(EffectKind::PixelSort, &[("direction", Value::Num(33.0))])),
            (EffectKind::PixelSort, params(EffectKind::PixelSort, &[("direction", Value::Num(33.0)), ("by", Value::Index(1))])),
            (EffectKind::Erosion, params(EffectKind::Erosion, &[])),
            (EffectKind::Erosion, params(EffectKind::Erosion, &[("radius", Value::Num(12.0)), ("operation", Value::Index(2))])),
            (EffectKind::Gravity, params(EffectKind::Gravity, &[])),
            (EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(67.0)), ("amount", Value::Num(53.0))])),
            (EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(134.0)), ("empty", Value::Index(1))])),
            (EffectKind::NormalMap, params(EffectKind::NormalMap, &[])),
            (EffectKind::NormalMap, params(EffectKind::NormalMap, &[("smooth", Value::Num(4.0))])),
            (EffectKind::LineArt, params(EffectKind::LineArt, &[])),
            (EffectKind::LineArt, params(EffectKind::LineArt, &[("method", Value::Index(1))])),
        ];
        for (kind, p) in cases {
            // (Both get a copy of the input from the pool and hand the output back, as the effect
            // bar does.)
            let gpu = median(&mut || crate::effects::recycle(try_run(kind, &p, w, h, crate::effects::pooled_copy(&px)).expect("GPU path")));
            let cpu = median(&mut || crate::effects::recycle(kind.run_cpu(&p, w, h, crate::effects::pooled_copy(&px))));
            eprintln!("{kind:?} {:?}: GPU {gpu:6.1} ms  CPU {cpu:6.1} ms  ({:.1}x)", p.get(kind.params()[0].key), cpu / gpu);
        }
    }

    #[test]
    #[ignore]
    fn cpu_timings_of_the_rest() {
        let (w, h) = (4096, 4096);
        let px = picture(w, h);
        let cases: Vec<(&str, EffectKind, Params)> = vec![
            ("dither bayer", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8))])),
            ("dither bayer pico", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(8)), ("palette", Value::Index(4))])),
            ("dither halftone", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(9))])),
            ("dither white", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(10))])),
            ("dither floyd", EffectKind::Dither, params(EffectKind::Dither, &[("method", Value::Index(0))])),
            ("gravity", EffectKind::Gravity, params(EffectKind::Gravity, &[])),
            ("gravity 67deg", EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(67.0)), ("amount", Value::Num(53.0))])),
            ("gravity 134 white", EffectKind::Gravity, params(EffectKind::Gravity, &[("direction", Value::Num(134.0)), ("empty", Value::Index(1))])),
            ("pixel sort", EffectKind::PixelSort, params(EffectKind::PixelSort, &[])),
            ("pixel sort 33deg", EffectKind::PixelSort, params(EffectKind::PixelSort, &[("direction", Value::Num(33.0))])),
            ("pixel sort hue", EffectKind::PixelSort, params(EffectKind::PixelSort, &[("by", Value::Index(1))])),
            ("erosion", EffectKind::Erosion, params(EffectKind::Erosion, &[])),
            ("pixelate avg", EffectKind::Pixelate, params(EffectKind::Pixelate, &[])),
            ("pixelate centre", EffectKind::Pixelate, params(EffectKind::Pixelate, &[("mode", Value::Index(1))])),
            ("rgb shift", EffectKind::RgbShift, params(EffectKind::RgbShift, &[])),
            ("rgb shift radial", EffectKind::RgbShift, params(EffectKind::RgbShift, &[("mode", Value::Index(1))])),
            ("distort wave", EffectKind::Distort, params(EffectKind::Distort, &[])),
            ("distort twirl", EffectKind::Distort, params(EffectKind::Distort, &[("kind", Value::Index(2))])),
            ("motion 33deg", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(3)), ("angle", Value::Num(33.0))])),
            ("bokeh", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(4))])),
            ("zoom", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(5))])),
            ("spin", EffectKind::Blur, params(EffectKind::Blur, &[("technique", Value::Index(6))])),
            ("normal map", EffectKind::NormalMap, params(EffectKind::NormalMap, &[])),
            ("normal smooth 4", EffectKind::NormalMap, params(EffectKind::NormalMap, &[("smooth", Value::Num(4.0))])),
            ("line art sobel", EffectKind::LineArt, params(EffectKind::LineArt, &[])),
            ("line art dog", EffectKind::LineArt, params(EffectKind::LineArt, &[("method", Value::Index(1))])),
        ];
        for (name, kind, p) in cases {
            let mut t: Vec<f64> = (0..3)
                .map(|_| {
                    let input = crate::effects::pooled_copy(&px);
                    let s = std::time::Instant::now();
                    let out = kind.run_cpu(&p, w, h, input);
                    let ms = s.elapsed().as_secs_f64() * 1000.0;
                    crate::effects::recycle(out);
                    ms
                })
                .collect();
            t.sort_by(f64::total_cmp);
            eprintln!("{name:<18} CPU {:7.1} ms", t[1]);
        }
    }
}
