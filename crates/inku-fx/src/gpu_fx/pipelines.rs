//! The effect shaders assembled from their WGSL fragments, their compute pipelines (built
//! once per device), and the uniform structs they read.

use super::*;

/// `effects::straight`: a premultiplied pixel as straight bytes (r, g, b, a).
pub(super) const STRAIGHT_WGSL: &str = include_str!("straight.wgsl");

/// `effects::premultiply` and `more::from_f`: straight colour back to a premultiplied pixel.
pub(super) const PREMUL_WGSL: &str = include_str!("premul.wgsl");

/// `effects::hash32` / `hash3`.
pub(super) const HASH_WGSL: &str = include_str!("hash.wgsl");

/// `effects::unit`: a hash as a number in [0, 1).
pub(super) const UNIT_WGSL: &str = include_str!("unit.wgsl");

/// `a / b` correctly rounded, as on the CPU (the shader's own division may be a reciprocal
/// multiplication, a unit in the last place off): of the shader's quotient and its two
/// neighbours, the one whose exact remainder (`fma`) is smallest (a tie goes to the even one).
pub(super) const DIV_WGSL: &str = include_str!("div.wgsl");

/// `effects::luma8`, of straight bytes.
pub(super) const LUMA8_WGSL: &str = include_str!("luma8.wgsl");

/// A pixel's bytes as floats, and `effects::pack` (rounded, clamped, kept premultiplied) back.
pub(super) const PACK_WGSL: &str = include_str!("pack.wgsl");

pub(super) const TO_F_WGSL: &str = include_str!("to_f.wgsl");

pub(super) const FROM_F_WGSL: &str = include_str!("from_f.wgsl");

/// One box blur along every row (`dims.w == 0`) or every column (`dims.w == 1`); each thread
/// walks one segment of a line with a sliding window, the line's ends repeating outward (as
/// `box_line` does). Segments (`s.x` long, the second dispatch dimension) keep thousands of
/// threads busy and every dispatch short: one thread per whole line held the GPU long enough
/// for the canvas's frames to queue behind it.
pub(super) const BOX_WGSL: &str = include_str!("box.wgsl");

/// The largest radius `BOX_ROWS_WGSL` takes (its workgroup tile holds 256 pixels and the window
/// either side); wider boxes go through `BOX_WGSL`.
pub(super) const ROW_TILE_RADIUS: u32 = 64;

/// One box blur along every row, for radii up to `ROW_TILE_RADIUS`: a workgroup reads 256
/// pixels of one row and the window either side into shared memory (neighbouring threads,
/// neighbouring pixels: the reads combine), then each thread sums its own window from there.
pub(super) const BOX_ROWS_WGSL: &str = include_str!("box_rows.wgsl");

/// Pointwise colour effects, in place. Mirrors `effects::more` (including its integer
/// straight/premultiplied conversions and rounding).
pub(super) const POINT_WGSL: &str = include_str!("point.wgsl");

/// The per-pixel steps around a blur (Sharpen, Glow) and the 3 x 3 Emboss. Mirrors
/// `effects::more::run_sharpen` / `run_glow` / `run_emboss`, roundings included.
pub(super) const NEIGH_WGSL: &str = include_str!("neigh.wgsl");

/// Effects that move or mix pixels by bilinear samples: RGB Shift, Distort, and the angled
/// Motion, Bokeh, Zoom and Spin blurs. Mirrors `effects::sample` / `pack` and the loops in
/// `effects::motion_blur` and `effects::more` (same sample order, same sums); bokeh offsets and
/// zoom/spin steps come from the CPU in `table` (`effects::bokeh_offsets`, `more::radial_steps`).
pub(super) const GATHER_WGSL: &str = include_str!("gather.wgsl");

/// The float-map effects (Normal Map, Line Art): a height or brightness map per pixel, blurred
/// and differentiated, then turned back into pixels. Mirrors `effects::more::run_normal` /
/// `run_lineart` and their helpers (`gauss_f32`, `box_row`, `max_row`). Every shader below starts
/// with `DIV_WGSL` and `MAP_COMMON`.
pub(super) const MAP_COMMON: &str = include_str!("map_common.wgsl");

/// Pixels to a map. mode 0 = luma, 1..4 = red, green, blue, opacity (Normal Map's sources, of
/// the premultiplied bytes); 5 = Line Art's brightness on white paper.
pub(super) const MAP_FROM_PX_WGSL: &str = include_str!("map_from_px.wgsl");

/// `more::box_row`, step 1: the running sum of every row (g.y = 0, a workgroup per 64 rows,
/// read through a shared tile) or column (g.y = 1, a thread per column), one thread per line,
/// added in the CPU's order (the CPU differences a float prefix sum, and its rounding is part of
/// the result). `pre` at a pixel holds the sum up to and including it. Loads are written out
/// sixteen at a time so they are in flight together.
pub(super) const MAP_SCAN_WGSL: &str = include_str!("map_scan.wgsl");

/// `more::box_row`, step 2: every pixel's window, radius g.x, from the running sums.
pub(super) const MAP_WINDOW_WGSL: &str = include_str!("map_window.wgsl");

/// `more::max_row` along every row (g.y = 0) or column (g.y = 1), radius g.x.
pub(super) const MAP_MAX_WGSL: &str = include_str!("map_max.wgsl");

/// Line Art's edge strength: mode 0 = Sobel of `a`, 1 = difference of the two Gaussians `a`, `b`;
/// then `((e - f0.x) / f0.y).clamp(0, 1)` (f0 = threshold - band, 2 * band).
pub(super) const MAP_EDGE_WGSL: &str = include_str!("map_edge.wgsl");

/// Maps back to pixels. mode 0 = Normal Map (the height in `src`, g.x = invert; f0 = (strength,
/// flip)); 1 = Line Art (the line strength in `src`, g.x = transparent paper; f1 = ink,
/// f2 = paper).
pub(super) const MAP_TO_PX_WGSL: &str = include_str!("map_to_px.wgsl");

/// Gravity (`effects::fall_line` along `more::run_along`'s lines): one workgroup per line. Its
/// solid pixels are counted per thread, ranked across the workgroup, and each lands where the
/// CPU puts it; the line's other pixels take the fill. The line layout and every line's share of
/// the fall come from the CPU (`effects::gravity_plan`); the share is an f64 there, here a pair
/// of floats whose product with a whole number is rounded as the f64 one is.
pub(super) const GRAVITY_WGSL: &str = include_str!("gravity.wgsl");

/// Erosion: one `effects::morph_step` per dispatch (mode 0), or the final mix with the original
/// at `strength` (mode 1, `effects::lerp_pixel`). Integer maths throughout but that mix.
pub(super) const MORPH_WGSL: &str = include_str!("morph.wgsl");

/// Ordered dithering (Bayer, white noise, gradient noise), mirroring `effects::dither_core`'s
/// ordered branch and `Quantiser::ordered`: a pixel's level hangs on `frac > t`, so every
/// product is rounded on its own (`mul`) and every division exactly (`div`), as on the CPU, and
/// all tables come from the CPU (`effects::ordered_plan`). `tab`: the 256-entry tone table, the
/// Bayer matrix, the levels (or palette colours), then each level's bytes.
pub(super) const DITHER_WGSL: &str = include_str!("dither.wgsl");

/// Pixel Sort (`effects::sort_line` along `more::run_along`'s lines): one workgroup per line,
/// at most `SORT_MAX` pixels long. Every pixel's sort key and run test go to shared memory; one
/// thread then finds the runs exactly as the CPU walks them (its random lengths, edges, limits);
/// a bitonic sort by (run, key, place) orders each run as a stable sort does, and pixels outside
/// runs stay where they are. The pixels move by their old place.
pub(super) const SORT_WGSL: &str = include_str!("sort.wgsl");

/// The longest line `SORT_WGSL` sorts, and the workgroup memory it needs for that.
pub(super) const SORT_MAX: usize = 4096;

pub(super) const SORT_SHARED: u32 = 2 * 4096 * 4;

/// ASCII art (`effects::ascii`), first pass: a thread per cell sums its pixels
/// (`ascii::cell_stats`).
pub(super) const ASCII_COMMON_WGSL: &str = include_str!("ascii_common.wgsl");

pub(super) const ASCII_CELLS_WGSL: &str = include_str!("ascii_cells.wgsl");

/// Second pass: a thread per pixel picks its cell's glyph (`ascii::cell_glyph`) and draws it
/// (`ascii::draw_pixel`).
pub(super) const ASCII_DRAW_WGSL: &str = include_str!("ascii_draw.wgsl");

/// The GPU-only effects (`only`): their shared uniforms and bindings, then the mip sampling
/// Depth of field and Frost read through, the pass that builds each mip level, and each
/// effect's own pass.
pub(super) const ONLY_COMMON_WGSL: &str = include_str!("only_common.wgsl");
pub(super) const MIPS_WGSL: &str = include_str!("mips.wgsl");
pub(super) const MIP_DOWN_WGSL: &str = include_str!("mip_down.wgsl");
pub(super) const FRACTAL_WGSL: &str = include_str!("fractal.wgsl");
pub(super) const DEPTH_WGSL: &str = include_str!("depth.wgsl");
pub(super) const FROST_WGSL: &str = include_str!("frost.wgsl");
/// The maths effects: the noise they share, then Kaleidoscope / Conformal map / Distort's later
/// kinds, Engraving, and the passes of Turing patterns and Flow paint.
pub(super) const ONLY_NOISE_WGSL: &str = include_str!("only_noise.wgsl");
pub(super) const WARP_WGSL: &str = include_str!("warp.wgsl");
pub(super) const ENGRAVE_WGSL: &str = include_str!("engrave.wgsl");
pub(super) const REACT_SEED_WGSL: &str = include_str!("react_seed.wgsl");
pub(super) const REACT_STEP_WGSL: &str = include_str!("react_step.wgsl");
pub(super) const REACT_DRAW_WGSL: &str = include_str!("react_draw.wgsl");
pub(super) const FLOW_FIELD_WGSL: &str = include_str!("flow_field.wgsl");
pub(super) const FLOW_SMOOTH_WGSL: &str = include_str!("flow_smooth.wgsl");
pub(super) const FLOW_DRAW_WGSL: &str = include_str!("flow_draw.wgsl");
/// OKLab maths, then the perceptual colour effects' pass.
pub(super) const OKLAB_WGSL: &str = include_str!("oklab.wgsl");
pub(super) const COLOUR_WGSL: &str = include_str!("colour.wgsl");
/// Pixelate: the grid, then its two passes (cells, drawing).
pub(super) const PIXEL_COMMON_WGSL: &str = include_str!("pixel_common.wgsl");
pub(super) const PIXEL_CELLS_WGSL: &str = include_str!("pixel_cells.wgsl");
pub(super) const PIXEL_DRAW_WGSL: &str = include_str!("pixel_draw.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Dims {
    pub(super) v: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct BoxDims {
    pub(super) v: [u32; 4],
    pub(super) s: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct PointParams {
    pub(super) head: [u32; 4],
    pub(super) f0: [f32; 4],
    pub(super) f1: [f32; 4],
    pub(super) c0: [f32; 4],
    pub(super) c1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct MapParams {
    pub(super) head: [u32; 4],
    pub(super) g: [u32; 4],
    pub(super) f0: [f32; 4],
    pub(super) f1: [f32; 4],
    pub(super) f2: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct GatherParams {
    pub(super) head: [u32; 4],
    pub(super) g: [u32; 4],
    pub(super) f0: [f32; 4],
    pub(super) f1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct NeighParams {
    pub(super) head: [u32; 4],
    pub(super) f: [f32; 4],
    pub(super) g: [u32; 4],
    /// i / 255 for every byte i (the shader's own division may round differently).
    pub(super) div: [f32; 256],
}

impl NeighParams {
    pub(super) fn new(mode: u32, f: [f32; 4], g: [u32; 4]) -> Self {
        let mut div = [0f32; 256];
        for (i, v) in div.iter_mut().enumerate() {
            *v = i as f32 / 255.0;
        }
        NeighParams { head: [mode, 0, 0, 0], f, g, div }
    }
}

pub(super) struct Pipelines {
    pub(super) to_f: wgpu::ComputePipeline,
    pub(super) from_f: wgpu::ComputePipeline,
    pub(super) boxed: wgpu::ComputePipeline,
    pub(super) box_rows: wgpu::ComputePipeline,
    pub(super) point: wgpu::ComputePipeline,
    pub(super) neigh: wgpu::ComputePipeline,
    pub(super) gather: wgpu::ComputePipeline,
    pub(super) gravity: wgpu::ComputePipeline,
    pub(super) morph: wgpu::ComputePipeline,
    pub(super) dither: wgpu::ComputePipeline,
    /// (`None` on devices with less than `SORT_SHARED` of workgroup memory: Pixel Sort then
    /// stays on the CPU.)
    pub(super) sort: Option<wgpu::ComputePipeline>,
    pub(super) map_from_px: wgpu::ComputePipeline,
    pub(super) map_scan: wgpu::ComputePipeline,
    pub(super) map_window: wgpu::ComputePipeline,
    pub(super) map_max: wgpu::ComputePipeline,
    pub(super) map_edge: wgpu::ComputePipeline,
    pub(super) map_to_px: wgpu::ComputePipeline,
    pub(super) ascii_cells: wgpu::ComputePipeline,
    pub(super) ascii_draw: wgpu::ComputePipeline,
    pub(super) mip_down: wgpu::ComputePipeline,
    pub(super) fractal: wgpu::ComputePipeline,
    pub(super) depth: wgpu::ComputePipeline,
    pub(super) frost: wgpu::ComputePipeline,
    pub(super) warp: wgpu::ComputePipeline,
    pub(super) engrave: wgpu::ComputePipeline,
    pub(super) react_seed: wgpu::ComputePipeline,
    pub(super) react_step: wgpu::ComputePipeline,
    pub(super) react_draw: wgpu::ComputePipeline,
    pub(super) flow_field: wgpu::ComputePipeline,
    pub(super) flow_smooth: wgpu::ComputePipeline,
    pub(super) flow_draw: wgpu::ComputePipeline,
    pub(super) colour: wgpu::ComputePipeline,
    pub(super) pixel_cells: wgpu::ComputePipeline,
    pub(super) pixel_draw: wgpu::ComputePipeline,
}

pub(super) fn build_pipelines(device: &wgpu::Device) -> Option<Pipelines> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let make = |label: &str, source: &str| inku_gpu::util::compute_pipeline(device, label, source, "main");
    let maths = |label: &str, source: &str| make(label, &[HASH_WGSL, UNIT_WGSL, PACK_WGSL, ONLY_COMMON_WGSL, MIPS_WGSL, ONLY_NOISE_WGSL, source].concat());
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
        map_scan: make("inku fx map scan", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_SCAN_WGSL}")),
        map_window: make("inku fx map window", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_WINDOW_WGSL}")),
        map_max: make("inku fx map max", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_MAX_WGSL}")),
        map_edge: make("inku fx map edge", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_EDGE_WGSL}")),
        map_to_px: make("inku fx map to pixels", &format!("{DIV_WGSL}{MAP_COMMON}{MAP_TO_PX_WGSL}")),
        ascii_cells: make("inku fx ascii cells", &[ASCII_COMMON_WGSL, ASCII_CELLS_WGSL].concat()),
        ascii_draw: make("inku fx ascii draw", &[ASCII_COMMON_WGSL, ASCII_DRAW_WGSL].concat()),
        mip_down: make("inku fx mip down", &[PACK_WGSL, MIP_DOWN_WGSL].concat()),
        fractal: make("inku fx fractal", &[HASH_WGSL, UNIT_WGSL, PACK_WGSL, ONLY_COMMON_WGSL, FRACTAL_WGSL].concat()),
        depth: make("inku fx depth of field", &[HASH_WGSL, UNIT_WGSL, PACK_WGSL, ONLY_COMMON_WGSL, MIPS_WGSL, DEPTH_WGSL].concat()),
        frost: make("inku fx frost", &[HASH_WGSL, UNIT_WGSL, PACK_WGSL, ONLY_COMMON_WGSL, MIPS_WGSL, FROST_WGSL].concat()),
        warp: maths("inku fx warp", WARP_WGSL),
        engrave: maths("inku fx engrave", ENGRAVE_WGSL),
        react_seed: maths("inku fx turing seed", REACT_SEED_WGSL),
        react_step: maths("inku fx turing step", REACT_STEP_WGSL),
        react_draw: maths("inku fx turing draw", REACT_DRAW_WGSL),
        flow_field: maths("inku fx flow field", FLOW_FIELD_WGSL),
        flow_smooth: maths("inku fx flow smooth", FLOW_SMOOTH_WGSL),
        flow_draw: maths("inku fx flow draw", FLOW_DRAW_WGSL),
        colour: make("inku fx colour", &[HASH_WGSL, UNIT_WGSL, PACK_WGSL, ONLY_COMMON_WGSL, OKLAB_WGSL, COLOUR_WGSL].concat()),
        pixel_cells: make("inku fx pixelate cells", &[PACK_WGSL, OKLAB_WGSL, PIXEL_COMMON_WGSL, PIXEL_CELLS_WGSL].concat()),
        pixel_draw: make("inku fx pixelate draw", &[PACK_WGSL, OKLAB_WGSL, PIXEL_COMMON_WGSL, PIXEL_DRAW_WGSL].concat()),
    };
    if let Some(error) = pollster::block_on(scope.pop()) {
        inku_diag::log::warn(format!("GPU layer effects unavailable (shader validation failed: {error}); using the CPU effects"));
        return None;
    }
    Some(pipelines)
}

/// This device's effect pipelines (built by the warm-up or on first use), None if they failed.
pub(super) fn pipelines(context: &GpuContext) -> Option<std::sync::Arc<Pipelines>> {
    context.part(|c| build_pipelines(&c.device))
}

/// Build the effect pipelines on the GPU init thread (`gpu::on_ready`), so the first effect
/// never waits for a shader compile.
pub fn warm_up(context: &GpuContext) {
    pipelines(context);
}
