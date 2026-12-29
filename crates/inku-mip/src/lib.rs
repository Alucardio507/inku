//! The canvas mip filters: zoomed-out tiles reduced by a separable Lanczos3 filter (smooth) or by
//! centre samples (hard), on the GPU, from one of the GPU canvas's atlas pages into another. The
//! kernels live on the shared device (`kernels`: an `inku_gpu::GpuContext::part`). `cpu` is the
//! same filter on the CPU, their exact reference.

pub mod cpu;

use std::sync::{Arc, Mutex};

use bytemuck::{Pod, Zeroable};

use inku_gpu::{make_buffer, GpuContext};
use inku_gpu::util::compute_pipeline;

// Every mip shader starts with `COMMON`; the Lanczos3 ones also with `LANCZOS`, whose two separable
// passes keep the number of taps linear in the source footprint. (It is the filter along one axis:
// each shader using it defines `tap(tile, along, across)`, its source texel.)
const COMMON: &str = include_str!("mip_common.wgsl");
const LANCZOS: &str = include_str!("lanczos.wgsl");
/// A full-resolution page to a float buffer of `dst_side x src_side` per tile.
const HORIZONTAL: &str = include_str!("mip_horizontal.wgsl");
/// That buffer into the reduced page, rounded as `cpu::pack_premultiplied` does.
const VERTICAL: &str = include_str!("mip_vertical.wgsl");
/// Each reduced texel is the source's centre sample, as `cpu::downsample_tile`: bit-identical.
const NEAREST: &str = include_str!("mip_nearest.wgsl");

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MipParams {
    src_side: u32,
    dst_side: u32,
    factor: u32,
    tile_count: u32,
}

/// Buffers of `mip_atlas_to_atlas`, kept between calls.
struct Scratch {
    horizontal: wgpu::Buffer,
    params: wgpu::Buffer,
    src_layers: wgpu::Buffer,
    dst_layers: wgpu::Buffer,
}

/// The mip filter kernels.
pub struct Pipelines {
    horizontal: wgpu::ComputePipeline,
    vertical: wgpu::ComputePipeline,
    nearest: wgpu::ComputePipeline,
    scratch: Mutex<Option<Scratch>>,
}

/// This device's mip filters, built on first use: `gpu::on_ready` does so on the GPU init thread, so
/// the first zoom out never waits for a shader compile. None if they do not validate.
pub fn kernels(ctx: &GpuContext) -> Option<Arc<Pipelines>> {
    ctx.part(|c| {
        let scope = c.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let build = |label: &str, parts: &[&str]| compute_pipeline(&c.device, label, &parts.concat(), "main");
        let pipelines = Pipelines {
            horizontal: build("inku mip horizontal", &[COMMON, LANCZOS, HORIZONTAL]),
            vertical: build("inku mip vertical", &[COMMON, LANCZOS, VERTICAL]),
            nearest: build("inku mip nearest", &[COMMON, NEAREST]),
            scratch: Mutex::new(None),
        };
        match pollster::block_on(scope.pop()) {
            None => Some(pipelines),
            Some(error) => {
                inku_diag::log::warn(format!("GPU mip filters unavailable ({error}): no GPU canvas"));
                None
            }
        }
    })
}

impl Pipelines {
    /// Reduce full-resolution tiles that already live on the GPU (layers `src_layers` of atlas
    /// page `src`) by `factor` (Lanczos3 if `smooth`, else the hard centre sample), into layers
    /// `dst_layers` of page `dst`. Nothing crosses the bus but the layer numbers. Only queues the
    /// work, as ONE submission whatever the tile count (the canvas asks for hundreds of tiles in
    /// a frame when every level is reduced from resident tiles; a submit per small batch cost
    /// the UI thread more than the GPU work). `before`: commands to go first in that submit
    /// (taken once sent; left there when nothing is). False if nothing was queued.
    pub fn mip_atlas_to_atlas(
        &self,
        ctx: &GpuContext,
        before: &mut Vec<wgpu::CommandBuffer>,
        src: &wgpu::Texture,
        src_layers: &[u32],
        factor: u32,
        dst: &wgpu::Texture,
        dst_layers: &[u32],
        smooth: bool,
    ) -> bool {
        if src_layers.is_empty() || src_layers.len() != dst_layers.len() || factor <= 1 || factor > 16 || !factor.is_power_of_two() {
            return false;
        }
        let src_side = inku_doc::BUF as usize;
        let dst_side = src_side / factor as usize;
        // Tiles per batch: the Lanczos3 horizontal intermediate holds 16 tiles at 1/2, more at
        // coarser levels (it shrinks with the factor); hard mips need none. A batch's layer
        // numbers sit in their own slot of `SLOT` entries (storage offsets align to 256 bytes).
        const SLOT: usize = 64;
        const MAX_BATCHES: usize = 64;
        const INTERMEDIATE_TILES: usize = 16;
        let horizontal_per_tile = (src_side * (src_side / 2) * 16) as u64;
        let per_batch = if smooth { (INTERMEDIATE_TILES * factor as usize / 2).min(SLOT) } else { SLOT };
        let params_stride = (std::mem::size_of::<MipParams>() as u64).next_multiple_of(ctx.device.limits().min_uniform_buffer_offset_alignment as u64);
        let layer_stride = (SLOT * 4) as u64;
        if !layer_stride.is_multiple_of(ctx.device.limits().min_storage_buffer_offset_alignment as u64) {
            return false;
        }
        let mut guard = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = guard.get_or_insert_with(|| Scratch {
            horizontal: make_buffer(&ctx.device, "inku atlas-to-atlas mip horizontal", horizontal_per_tile * INTERMEDIATE_TILES as u64, wgpu::BufferUsages::STORAGE),
            params: make_buffer(&ctx.device, "inku atlas-to-atlas mip parameters", params_stride * MAX_BATCHES as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            src_layers: make_buffer(&ctx.device, "inku atlas-to-atlas source layers", layer_stride * MAX_BATCHES as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            dst_layers: make_buffer(&ctx.device, "inku atlas-to-atlas destination layers", layer_stride * MAX_BATCHES as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
        });
        let array_view = |texture: &wgpu::Texture| {
            texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
        };
        let (src_view, dst_view) = (array_view(src), array_view(dst));
        let started = std::time::Instant::now();
        let batches: Vec<(&[u32], &[u32])> = src_layers.chunks(per_batch).zip(dst_layers.chunks(per_batch)).collect();
        for submission in batches.chunks(MAX_BATCHES) {
            // Every batch's parameters and layer numbers, written at once into their slots.
            let mut params = vec![0u8; params_stride as usize * submission.len()];
            let mut src_slots = vec![0u32; SLOT * submission.len()];
            let mut dst_slots = vec![0u32; SLOT * submission.len()];
            for (i, (batch_src, batch_dst)) in submission.iter().enumerate() {
                let p = MipParams { src_side: src_side as u32, dst_side: dst_side as u32, factor, tile_count: batch_src.len() as u32 };
                let at = i * params_stride as usize;
                params[at..at + std::mem::size_of::<MipParams>()].copy_from_slice(bytemuck::bytes_of(&p));
                src_slots[i * SLOT..i * SLOT + batch_src.len()].copy_from_slice(batch_src);
                dst_slots[i * SLOT..i * SLOT + batch_dst.len()].copy_from_slice(batch_dst);
            }
            ctx.queue.write_buffer(&scratch.params, 0, &params);
            ctx.queue.write_buffer(&scratch.src_layers, 0, bytemuck::cast_slice(&src_slots));
            ctx.queue.write_buffer(&scratch.dst_layers, 0, bytemuck::cast_slice(&dst_slots));
            fn slot_of(buffer: &wgpu::Buffer, i: usize, stride: u64, size: u64) -> wgpu::BindingResource<'_> {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: i as u64 * stride, size: wgpu::BufferSize::new(size) })
            }
            let params_size = std::mem::size_of::<MipParams>() as u64;
            let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku atlas-to-atlas mip") });
            for (i, (batch_src, _)) in submission.iter().enumerate() {
                let count = batch_src.len() as u32;
                if smooth {
                    let (horizontal, vertical) = (&self.horizontal, &self.vertical);
                    let horizontal_bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku atlas-to-atlas horizontal bindings"),
                        layout: &horizontal.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_view) },
                            wgpu::BindGroupEntry { binding: 1, resource: scratch.horizontal.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: slot_of(&scratch.params, i, params_stride, params_size) },
                            wgpu::BindGroupEntry { binding: 3, resource: slot_of(&scratch.src_layers, i, layer_stride, layer_stride) },
                        ],
                    });
                    let vertical_bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku atlas-to-atlas vertical bindings"),
                        layout: &vertical.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: scratch.horizontal.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dst_view) },
                            wgpu::BindGroupEntry { binding: 2, resource: slot_of(&scratch.params, i, params_stride, params_size) },
                            wgpu::BindGroupEntry { binding: 3, resource: slot_of(&scratch.dst_layers, i, layer_stride, layer_stride) },
                        ],
                    });
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku atlas-to-atlas horizontal"), timestamp_writes: None });
                        pass.set_pipeline(horizontal);
                        pass.set_bind_group(0, &horizontal_bindings, &[]);
                        pass.dispatch_workgroups((dst_side as u32).div_ceil(8), (src_side as u32).div_ceil(8), count);
                    }
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku atlas-to-atlas vertical"), timestamp_writes: None });
                    pass.set_pipeline(vertical);
                    pass.set_bind_group(0, &vertical_bindings, &[]);
                    pass.dispatch_workgroups((dst_side as u32).div_ceil(8), (dst_side as u32).div_ceil(8), count);
                } else {
                    let nearest = &self.nearest;
                    let bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku atlas-to-atlas nearest bindings"),
                        layout: &nearest.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_view) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&dst_view) },
                            wgpu::BindGroupEntry { binding: 2, resource: slot_of(&scratch.params, i, params_stride, params_size) },
                            wgpu::BindGroupEntry { binding: 3, resource: slot_of(&scratch.src_layers, i, layer_stride, layer_stride) },
                            wgpu::BindGroupEntry { binding: 4, resource: slot_of(&scratch.dst_layers, i, layer_stride, layer_stride) },
                        ],
                    });
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku atlas-to-atlas nearest"), timestamp_writes: None });
                    pass.set_pipeline(nearest);
                    pass.set_bind_group(0, &bindings, &[]);
                    pass.dispatch_workgroups((dst_side as u32).div_ceil(8), (dst_side as u32).div_ceil(8), count);
                }
            }
            let detail = format!(
                "{} tiles in {} batches, 1/{factor}, smooth {smooth}, with {} commands queued before (merges)",
                submission.iter().map(|(s, _)| s.len()).sum::<usize>(),
                submission.len(),
                before.len()
            );
            ctx.submit_with("mip reduce atlas to atlas", detail, before.drain(..).chain([encoder.finish()]));
        }
        inku_diag::perf::mip_batch(src_layers.len() as u64, started.elapsed().as_micros() as u64);
        true
    }
}
