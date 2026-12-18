//! The GPU passes of each effect family (blur chains, pointwise, neighbourhood, gather,
//! sort, dither, ASCII, erosion, gravity, distance maps) and the small wgpu helpers they share.

use super::*;

/// The box radii of `effects::gaussian_boxes`, without the empty ones (a radius 0 box changes
/// nothing).
pub(super) fn gaussian_radii(sigma: f64) -> Vec<u32> {
    crate::gaussian_boxes(sigma).into_iter().filter(|&r| r > 0).map(|r| r.min(1 << 20) as u32).collect()
}

/// The box radii of `more::gauss_f32` (zero ones included: it skips them itself, and so does
/// `run_map`).
pub(super) fn gaussian_radii_raw(sigma: f64) -> Vec<u32> {
    crate::gaussian_boxes(sigma).into_iter().map(|r| r.min(1 << 20) as u32).collect()
}

pub(super) fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage, mapped_at_creation: false })
}

pub(super) fn uniform(context: &GpuContext, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let buf = buffer(&context.device, label, bytes.len() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&buf, 0, bytes);
    buf
}

pub(super) fn bind(context: &GpuContext, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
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
pub(super) fn grid(count: usize, group: usize) -> (u32, u32) {
    let total = count.div_ceil(group).max(1) as u32;
    let x = total.min(4096);
    (x, total.div_ceil(x))
}

pub(super) fn dispatch(encoder: &mut wgpu::CommandEncoder, label: &str, pipeline: &wgpu::ComputePipeline, bind_group: &wgpu::BindGroup, groups: (u32, u32)) {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
    }
    if u64::from(groups.0) * u64::from(groups.1) >= YIELD_GROUPS {
        yield_to_frames(encoder);
    }
}

/// Workgroups from which a pass is submitted on its own (`yield_to_frames`): about 4 million
/// items, a millisecond or more of a big picture's pass.
const YIELD_GROUPS: u64 = 1 << 14;

thread_local! {
    /// The chunks of an effect submitted by `yield_to_frames` on this thread, oldest first.
    static IN_FLIGHT: std::cell::RefCell<std::collections::VecDeque<wgpu::SubmissionIndex>> = const { std::cell::RefCell::new(std::collections::VecDeque::new()) };
}

/// Chunks of an effect in the queue at once: two keep the GPU busy while the next is encoded;
/// a canvas frame waits behind two at most.
const CHUNKS_AHEAD: usize = 2;

/// Copy `bytes` of `from` into `to` (both from offset 0) a piece at a time, each submitted on
/// its own (`yield_to_frames`): a whole picture's copy (64 MB for a 4096 px layer) held the
/// canvas's frames behind it for milliseconds.
pub(super) fn copy_in_pieces(encoder: &mut wgpu::CommandEncoder, from: &wgpu::Buffer, to: &wgpu::Buffer, bytes: u64) {
    const PIECE: u64 = 8 << 20;
    let mut at = 0;
    while at < bytes {
        let n = PIECE.min(bytes - at);
        encoder.copy_buffer_to_buffer(from, at, to, at, n);
        at += n;
        if at < bytes {
            yield_to_frames(encoder);
        }
    }
}

/// Submit what `encoder` holds so far, with at most `CHUNKS_AHEAD` chunks in the queue. The
/// canvas shares the queue: an effect sent in one submit held every frame behind all of it (a
/// blur of a big layer: ~10 ms of the UI thread, waiting for its last frame, at each preview);
/// sent a big pass at a time, a frame waits for a pass or two at most.
pub(super) fn yield_to_frames(encoder: &mut wgpu::CommandEncoder) {
    let Some(context) = gpu::shared_context() else { return };
    let next = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx encoder") });
    let commands = std::mem::replace(encoder, next).finish();
    let oldest = IN_FLIGHT.with_borrow_mut(|q| if q.len() >= CHUNKS_AHEAD { q.pop_front() } else { None });
    if let Some(oldest) = oldest {
        context.wait(Some(oldest), None);
    }
    let index = context.submit("fx pass", [commands]);
    IN_FLIGHT.with_borrow_mut(|q| q.push_back(index));
}

/// Copy `source` into the mappable `readback`, wait for the GPU, and return `readback` mapped.
pub(super) fn read_back(context: &GpuContext, mut encoder: wgpu::CommandEncoder, source: &wgpu::Buffer, bytes: u64, readback: wgpu::Buffer) -> Option<wgpu::Buffer> {
    copy_in_pieces(&mut encoder, source, &readback, bytes);
    context.submit_with("fx read back", format!("{} MB", bytes >> 20), [encoder.finish()]);
    IN_FLIGHT.with_borrow_mut(std::collections::VecDeque::clear); // (all finished, below)
    let slice = readback.slice(..bytes);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    if !context.wait(None, None) {
        return None;
    }
    rx.recv_timeout(std::time::Duration::from_secs(1)).ok()?.ok()?;
    Some(readback)
}

/// Everything a blur chain needs on the device: two float pictures (16 bytes per pixel each).
pub(super) struct BlurChain<'a> {
    pub(super) context: &'a GpuContext,
    pub(super) pl: &'a Pipelines,
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) float_a: wgpu::Buffer,
    pub(super) float_b: wgpu::Buffer,
    pub(super) whole: wgpu::Buffer,
    /// Uniforms and bind groups the encoded passes use, alive until submission.
    pub(super) keep: Vec<(Option<wgpu::Buffer>, wgpu::BindGroup)>,
}

impl<'a> BlurChain<'a> {
    pub(super) fn new(context: &'a GpuContext, pl: &'a Pipelines, w: usize, h: usize) -> Self {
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
    pub(super) fn axis(&mut self, encoder: &mut wgpu::CommandEncoder, input: &wgpu::Buffer, output: &wgpu::Buffer, radii: &[u32], vertical: bool) {
        let (context, pl, w, h) = (self.context, self.pl, self.w, self.h);
        let groups = grid(w * h, 256);
        let to_f = bind(context, &pl.to_f, &[input, &self.float_a, &self.whole]);
        dispatch(encoder, "inku fx to-float", &pl.to_f, &to_f, groups);
        self.keep.push((None, to_f));
        let mut in_a = true;
        for &radius in radii {
            let (lines, n) = if vertical { (w, h) } else { (h, w) };
            // (Each segment first sums its window: segments a few windows long keep that small.)
            let segment = (4 * (2 * radius as usize + 1)).max(128).min(n.max(1));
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
pub(super) fn run_blur(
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

pub(super) fn run_point(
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
pub(super) fn run_neigh(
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

pub(super) fn run_gather(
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
    if ga.head[0] == 2 {
        // Distort: the centre in pixels.
        ga.f0[2] = ga.f0[2] / 100.0 * w as f32;
        ga.f0[3] = ga.f0[3] / 100.0 * h as f32;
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

pub(super) fn run_sort(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::SortPlan) -> Option<wgpu::Buffer> {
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

pub(super) fn run_dither(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::OrderedPlan) -> Option<wgpu::Buffer> {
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

pub(super) fn run_ascii(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::AsciiPlan) -> Option<wgpu::Buffer> {
    let count = w * h;
    let bytes = count as u64 * 4;
    let (cols, rows) = (w.div_ceil(plan.cw as usize), h.div_ceil(plan.ch as usize));
    let rgb = |c: [u8; 3]| u32::from_le_bytes([c[0], c[1], c[2], 0]);
    let us = [
        [w as u32, h as u32, plan.cw, plan.ch],
        [cols as u32, rows as u32, plan.edge2, plan.bold as u32],
        [plan.ink_mode, rgb(plan.ink), plan.bg_mode, rgb(plan.paper)],
        [plan.dim, crate::FONT_AT as u32, count as u32, 0],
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
pub(super) fn run_erosion(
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

pub(super) fn run_gravity(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &crate::GravityPlan) -> Option<wgpu::Buffer> {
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
pub(super) fn run_map(context: &GpuContext, pl: &Pipelines, w: usize, h: usize, px: &[u32], st: &Staging, plan: &MapPlan) -> Option<wgpu::Buffer> {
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
