//! The canvas mip filters on the GPU: zoomed-out tiles reduced by a separable Lanczos3 filter
//! (smooth) or by centre samples (hard), into plain buffers or straight into the GPU canvas's
//! atlas pages. The kernels live on the shared device (`gpu::GpuContext::mips`).

use std::sync::{mpsc, Mutex};

use bytemuck::{Pod, Zeroable};

use crate::{
    gpu::{make_buffer, shared_context, GpuContext},
    gpu_util::compute_pipeline,
};

// Mip generation for zoomed-out canvas tiles. Every mip shader starts with `MIP_COMMON_WGSL`; the
// Lanczos3 ones also with `LANCZOS_WGSL`, whose two separable passes keep the number of taps
// linear in the source footprint instead of doing a large 2D convolution.
const MIP_COMMON_WGSL: &str = r#"
struct MipParams {
    src_side: u32,
    dst_side: u32,
    factor: u32,
    tile_count: u32,
};

fn texel(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 255u),
        f32((packed >> 8u) & 255u),
        f32((packed >> 16u) & 255u),
        f32((packed >> 24u) & 255u)
    );
}
"#;

/// The Lanczos3 filter along one axis. Each shader using it defines `tap(tile, along, across)`:
/// its source texel (0..255 floats) at `along` on the filtered axis (already clamped to the
/// tile) and `across` on the other.
const LANCZOS_WGSL: &str = r#"
fn sinc(x: f32) -> f32 {
    if abs(x) < 1.0e-6 { return 1.0; }
    let p = 3.141592653589793 * x;
    return sin(p) / p;
}

fn lanczos3(x: f32) -> f32 {
    if abs(x) >= 3.0 { return 0.0; }
    return sinc(x) * sinc(x / 3.0);
}

// The filtered value of reduced texel `along` (on the filtered axis), `across` the other.
fn lanczos(tile: u32, along: u32, across: u32) -> vec4<f32> {
    let scale = f32(mp.factor);
    let centre = (f32(along) + 0.5) * scale - 0.5;
    let radius = 3.0 * scale;
    let first = i32(floor(centre - radius));
    let last = i32(ceil(centre + radius));
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var s = first; s <= last; s = s + 1) {
        let weight = lanczos3((f32(s) - centre) / scale);
        if weight == 0.0 { continue; }
        let clamped = u32(clamp(s, 0, i32(mp.src_side) - 1));
        sum += tap(tile, clamped, across) * weight;
        total += weight;
    }
    return select(sum, sum / total, abs(total) > 1.0e-6);
}
"#;

/// Horizontal pass: uploaded tile pictures to a float buffer of `dst_side x src_side` per tile.
const MIP_HORIZONTAL_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> source_pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> horizontal_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> mp: MipParams;

fn tap(tile: u32, x: u32, y: u32) -> vec4<f32> {
    return texel(source_pixels[tile * mp.src_side * mp.src_side + y * mp.src_side + x]);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.src_side || tile >= mp.tile_count { return; }
    horizontal_pixels[tile * mp.src_side * mp.dst_side + y * mp.dst_side + x] = lanczos(tile, x, y);
}
"#;

/// Vertical pass: the horizontal pass's buffer to packed premultiplied pixels (read back).
const MIP_VERTICAL_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> horizontal_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> reduced_pixels: array<u32>;
@group(0) @binding(2) var<uniform> mp: MipParams;

fn tap(tile: u32, y: u32, x: u32) -> vec4<f32> {
    return horizontal_pixels[tile * mp.src_side * mp.dst_side + y * mp.dst_side + x];
}

fn pack_premultiplied(value: vec4<f32>) -> u32 {
    let c = clamp(value, vec4<f32>(0.0), vec4<f32>(255.0));
    let a = u32(round(c.a));
    let r = min(u32(round(c.r)), a);
    let g = min(u32(round(c.g)), a);
    let b = min(u32(round(c.b)), a);
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    reduced_pixels[tile * mp.dst_side * mp.dst_side + y * mp.dst_side + x] = pack_premultiplied(lanczos(tile, y, x));
}
"#;

/// The vertical Lanczos3 pass for the GPU canvas: the same filter, but the reduced tile is
/// written straight into its slot of a canvas atlas page (a 2D array texture) instead of a
/// buffer that would have to be read back. Same rounding as `pack_premultiplied`, so the stored
/// texels are bit-identical to the read-back path.
const MIP_VERTICAL_ATLAS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> horizontal_pixels: array<vec4<f32>>;
@group(0) @binding(1) var atlas: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> layers: array<u32>;

fn tap(tile: u32, y: u32, x: u32) -> vec4<f32> {
    return horizontal_pixels[tile * mp.src_side * mp.dst_side + y * mp.dst_side + x];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    let value = clamp(lanczos(tile, y, x), vec4<f32>(0.0), vec4<f32>(255.0));
    let a = round(value.a);
    let rgb = min(round(value.rgb), vec3<f32>(a));
    textureStore(atlas, vec2<i32>(i32(x), i32(y)), i32(layers[tile]), vec4<f32>(rgb, a) / 255.0);
}
"#;

/// The horizontal Lanczos3 pass reading a full-resolution tile straight from a GPU canvas atlas
/// page (the resident document copy) instead of an uploaded buffer: zoomed-out pictures of an
/// edited tile are rebuilt entirely on the GPU. Texels are turned back into the exact 0..255
/// integers the buffer path reads, so both paths filter the same numbers.
const MIP_HORIZONTAL_FROM_ATLAS_WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> horizontal_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> source_layers: array<u32>;

fn tap(tile: u32, x: u32, y: u32) -> vec4<f32> {
    return round(textureLoad(source, vec2<i32>(i32(x), i32(y)), i32(source_layers[tile]), 0) * 255.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.src_side || tile >= mp.tile_count { return; }
    horizontal_pixels[tile * mp.src_side * mp.dst_side + y * mp.dst_side + x] = lanczos(tile, x, y);
}
"#;

/// Hard (nearest) mips for the GPU canvas: each reduced texel is the source's centre sample,
/// `(x * factor + factor / 2, y * factor + factor / 2)`, as `render::downsample_tile` does on the
/// CPU. Nothing is filtered, so the stored texels are bit-identical to the CPU reference. This
/// variant reads uploaded tile pictures (the same source buffer layout as the Lanczos3 passes).
const NEAREST_INTO_ATLAS_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read> source_pixels: array<u32>;
@group(0) @binding(1) var atlas: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> layers: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    let c = mp.factor / 2u;
    let packed = source_pixels[tile * mp.src_side * mp.src_side + (y * mp.factor + c) * mp.src_side + x * mp.factor + c];
    textureStore(atlas, vec2<i32>(i32(x), i32(y)), i32(layers[tile]), texel(packed) / 255.0);
}
"#;

/// Hard mips reduced GPU to GPU: the centre sample of a resident full-resolution tile (an atlas
/// level-0 page) stored into a slot of the reduced level. Texels go through the same exact
/// 0..255 integers as `NEAREST_INTO_ATLAS_WGSL`.
const NEAREST_ATLAS_TO_ATLAS_WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var atlas: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> source_layers: array<u32>;
@group(0) @binding(4) var<storage, read> layers: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    let c = i32(mp.factor / 2u);
    let f = i32(mp.factor);
    let texel = textureLoad(source, vec2<i32>(i32(x) * f + c, i32(y) * f + c), i32(source_layers[tile]), 0);
    textureStore(atlas, vec2<i32>(i32(x), i32(y)), i32(layers[tile]), round(texel * 255.0) / 255.0);
}
"#;

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MipParams {
    src_side: u32,
    dst_side: u32,
    factor: u32,
    tile_count: u32,
}

/// The view filter runs on the shared high-performance compute adapter whenever its pipelines exist.
pub(crate) fn supports_lanczos3() -> bool {
    shared_context().is_some_and(|context| context.supports_lanczos3())
}

/// A full-resolution tile picture (BUF x BUF, premultiplied) on its way to the GPU: plain
/// pixels, or a document tile window, whose bordered picture is then put together straight in
/// the upload memory (the document keeps no bordered copy; see `doc::TileWindow`).
#[derive(Clone, Copy)]
pub(crate) enum TileSource<'a> {
    Pixels(&'a [u32]),
    Window(&'a crate::doc::TileWindow),
}

impl TileSource<'_> {
    fn is_complete(&self) -> bool {
        match self {
            TileSource::Pixels(p) => p.len() == (crate::doc::BUF * crate::doc::BUF) as usize,
            TileSource::Window(_) => true,
        }
    }

    /// Write the picture into a queued buffer write of exactly its size.
    pub(crate) fn write_to(&self, view: &mut wgpu::QueueWriteBufferView) {
        match self {
            TileSource::Pixels(p) => view.copy_from_slice(bytemuck::cast_slice(p)),
            TileSource::Window(w) => {
                let all = crate::raster::IRect { x0: 0, y0: 0, x1: crate::doc::BUF, y1: crate::doc::BUF };
                w.runs(all, |at, run| match run {
                    Ok(px) => view.slice(at * 4..(at + px.len()) * 4).copy_from_slice(bytemuck::cast_slice(px)),
                    Err(n) => view.slice(at * 4..(at + n) * 4).fill(0),
                });
            }
        }
    }
}

/// Prepare mip tiles with the GPU Lanczos3 compute path, if the device and pipelines are ready.
pub(crate) fn lanczos3_downsample_tiles(tiles: &[TileSource<'_>], factor: u32) -> Option<Vec<Vec<u32>>> {
    shared_context()?.lanczos3_downsample_tiles(tiles, factor)
}

/// Scratch buffers and bindings of the GPU mip filter. Zooming asks for batches of 16 tiles many
/// times a second; creating five buffers and two bind groups for each of them was pure churn.
/// The scratch is rebuilt only when the geometry changes or a bigger batch is needed.
struct MipScratch {
    src_side: usize,
    dst_side: usize,
    /// Tiles the buffers can hold.
    capacity: usize,
    source: wgpu::Buffer,
    reduced: wgpu::Buffer,
    readback: wgpu::Buffer,
    params: wgpu::Buffer,
    horizontal_bindings: wgpu::BindGroup,
    vertical_bindings: wgpu::BindGroup,
}

/// Buffers of `mip_atlas_to_atlas`.
struct AtlasToAtlas {
    horizontal: wgpu::Buffer,
    params: wgpu::Buffer,
    src_layers: wgpu::Buffer,
    dst_layers: wgpu::Buffer,
}

/// Buffers of the GPU canvas's direct mip path: tile sources, the horizontal intermediate, the
/// parameters and the destination layer of each tile.
struct AtlasScratch {
    capacity: usize,
    source: wgpu::Buffer,
    horizontal: wgpu::Buffer,
    params: wgpu::Buffer,
    layers: wgpu::Buffer,
    /// (None if the Lanczos3 passes are unavailable: only hard mips use the scratch then.)
    horizontal_bindings: Option<wgpu::BindGroup>,
}

/// The mip filter kernels (each optional: a missing one sends that filter back to the CPU)
/// and the scratch buffers kept between calls.
pub(crate) struct Pipelines {
    /// Separable GPU Lanczos3 downsampler used by the canvas mip cache when available.
    horizontal: Option<wgpu::ComputePipeline>,
    vertical: Option<wgpu::ComputePipeline>,
    /// The vertical pass writing into a GPU canvas atlas page (see `mip_into_atlas`).
    vertical_atlas: Option<wgpu::ComputePipeline>,
    /// The horizontal pass reading from an atlas page (see `mip_atlas_to_atlas`).
    horizontal_atlas: Option<wgpu::ComputePipeline>,
    /// Hard (centre-sample) mips written into an atlas page, from uploaded pictures and from
    /// resident level-0 tiles (see `mip_into_atlas`, `mip_atlas_to_atlas`).
    nearest_into_atlas: Option<wgpu::ComputePipeline>,
    nearest_atlas_to_atlas: Option<wgpu::ComputePipeline>,
    /// Buffers of `mip_into_atlas` (the UI thread's own, apart from the mip worker's).
    atlas_scratch: Mutex<Option<AtlasScratch>>,
    atlas_to_atlas_scratch: Mutex<Option<AtlasToAtlas>>,
    /// Buffers of the Lanczos3 mip filter, kept from one call to the next (see `MipScratch`).
    scratch: Mutex<Option<MipScratch>>,
}

impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        // A separate validation scope keeps a shader/compiler issue in the optional view filter
        // from disabling the already-working GPU brush engine.
        let mip_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mip = |label: &str, main: &str| compute_pipeline(device, label, &[MIP_COMMON_WGSL, LANCZOS_WGSL, main].concat(), "main");
        let mip_horizontal = mip("inku Lanczos3 mip horizontal pass", MIP_HORIZONTAL_WGSL);
        let mip_vertical = mip("inku Lanczos3 mip vertical pass", MIP_VERTICAL_WGSL);
        let mip_error = pollster::block_on(mip_scope.pop()).is_some();
        let (mip_horizontal, mip_vertical) = if mip_error {
            crate::log::warn("GPU Lanczos3 view filter unavailable; using the matching CPU filter");
            (None, None)
        } else {
            (Some(mip_horizontal), Some(mip_vertical))
        };
        // The atlas-writing variant is optional on top (the GPU canvas reduces edited tiles with it).
        let atlas_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mip_vertical_atlas = mip("inku Lanczos3 mip vertical-to-atlas pass", MIP_VERTICAL_ATLAS_WGSL);
        let mip_horizontal_atlas = mip("inku Lanczos3 mip horizontal-from-atlas pass", MIP_HORIZONTAL_FROM_ATLAS_WGSL);
        let atlas_ok = pollster::block_on(atlas_scope.pop()).is_none() && !mip_error;
        let mip_vertical_atlas = atlas_ok.then_some(mip_vertical_atlas);
        let mip_horizontal_atlas = atlas_ok.then_some(mip_horizontal_atlas);
        // Hard mips into the atlas: independent of the Lanczos3 passes (a failure here only sends
        // hard mips back to the CPU, as before).
        let nearest_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let nearest = |label: &str, main: &str| compute_pipeline(device, label, &[MIP_COMMON_WGSL, main].concat(), "main");
        let nearest_into_atlas = nearest("inku nearest mip into atlas", NEAREST_INTO_ATLAS_WGSL);
        let nearest_atlas_to_atlas = nearest("inku nearest mip atlas-to-atlas", NEAREST_ATLAS_TO_ATLAS_WGSL);
        let nearest_ok = pollster::block_on(nearest_scope.pop()).is_none();
        if !nearest_ok {
            crate::log::warn("GPU nearest mip passes unavailable; hard mips stay on the CPU");
        }
        let nearest_into_atlas = nearest_ok.then_some(nearest_into_atlas);
        let nearest_atlas_to_atlas = nearest_ok.then_some(nearest_atlas_to_atlas);
        Self {
            horizontal: mip_horizontal,
            vertical: mip_vertical,
            vertical_atlas: mip_vertical_atlas,
            horizontal_atlas: mip_horizontal_atlas,
            nearest_into_atlas,
            nearest_atlas_to_atlas,
            atlas_scratch: Mutex::new(None),
            atlas_to_atlas_scratch: Mutex::new(None),
            scratch: Mutex::new(None),
        }
    }
}

impl GpuContext {
    /// Whether both passes of the canvas Lanczos3 filter were validated on this device.
    pub(crate) fn supports_lanczos3(&self) -> bool {
        self.mips.horizontal.is_some() && self.mips.vertical.is_some()
    }

    /// Downsample a batch of equally-sized tile buffers on the GPU. The two compute passes are
    /// submitted together and copied back once per bounded batch; GDK then owns the resulting bytes.
    pub(crate) fn lanczos3_downsample_tiles(&self, tiles: &[TileSource<'_>], factor: u32) -> Option<Vec<Vec<u32>>> {
        let horizontal = self.mips.horizontal.as_ref()?;
        let vertical = self.mips.vertical.as_ref()?;
        if tiles.is_empty() || factor <= 1 || factor > 16 || !factor.is_power_of_two() {
            return None;
        }
        let src_side = crate::doc::BUF as usize;
        if !src_side.is_multiple_of(factor as usize) {
            return None;
        }
        let dst_side = src_side / factor as usize;
        let source_pixels = src_side.checked_mul(src_side)?;
        let output_pixels = dst_side.checked_mul(dst_side)?;
        if source_pixels != (crate::doc::BUF * crate::doc::BUF) as usize || tiles.iter().any(|tile| !tile.is_complete()) {
            return None;
        }
        let input_per_tile = source_pixels.checked_mul(4)? as u64;
        let horizontal_per_tile = src_side.checked_mul(dst_side)?.checked_mul(16)? as u64;
        let output_per_tile = output_pixels.checked_mul(4)? as u64;
        let limits = self.device.limits();
        let binding_limit = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let largest_per_tile = input_per_tile.max(horizontal_per_tile).max(output_per_tile);
        // Larger batches reduce map/readback synchronisations during wide zoomed-out views;
        // the adapter's actual storage binding limit still caps memory on smaller GPUs.
        let batch_size = ((binding_limit / largest_per_tile).min(32)) as usize;
        if batch_size == 0 {
            return None;
        }

        // Reuse the previous call's buffers when they fit (zooming repeats the same batch shape
        // many times a second); otherwise build a set big enough for this call's largest batch.
        let largest_batch = tiles.len().min(batch_size);
        let mut scratch = self.mips.scratch.lock().unwrap_or_else(|e| e.into_inner()).take();
        if !scratch.as_ref().is_some_and(|s| s.src_side == src_side && s.dst_side == dst_side && s.capacity >= largest_batch) {
            let capacity = largest_batch.next_power_of_two().min(batch_size).max(largest_batch);
            scratch = Some(self.new_mip_scratch(horizontal, vertical, src_side, dst_side, capacity, input_per_tile, horizontal_per_tile, output_per_tile));
        }
        let scratch = scratch?;

        let mut results = Vec::with_capacity(tiles.len());
        for batch in tiles.chunks(batch_size) {
            let count = batch.len();
            let output_bytes = output_per_tile.checked_mul(count as u64)?;
            // Each tile goes straight to its slot: no intermediate concatenated copy.
            for (index, tile) in batch.iter().enumerate() {
                let mut view = self.queue.write_buffer_with(&scratch.source, index as u64 * input_per_tile, wgpu::BufferSize::new(input_per_tile)?)?;
                tile.write_to(&mut view);
            }
            self.queue.write_buffer(&scratch.params, 0, bytemuck::bytes_of(&MipParams {
                src_side: src_side as u32,
                dst_side: dst_side as u32,
                factor,
                tile_count: count as u32,
            }));

            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inku Lanczos3 mip encoder"),
            });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inku Lanczos3 horizontal pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(horizontal);
                pass.set_bind_group(0, &scratch.horizontal_bindings, &[]);
                pass.dispatch_workgroups((dst_side as u32).div_ceil(8), (src_side as u32).div_ceil(8), count as u32);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("inku Lanczos3 vertical pass"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(vertical);
                pass.set_bind_group(0, &scratch.vertical_bindings, &[]);
                pass.dispatch_workgroups((dst_side as u32).div_ceil(8), (dst_side as u32).div_ceil(8), count as u32);
            }
            encoder.copy_buffer_to_buffer(&scratch.reduced, 0, &scratch.readback, 0, output_bytes);
            self.queue.submit([encoder.finish()]);

            let slice = scratch.readback.slice(..output_bytes);
            let (tx, rx) = mpsc::sync_channel(1);
            slice.map_async(wgpu::MapMode::Read, move |result| { let _ = tx.send(result); });
            self.instance.poll_all(true);
            rx.recv().ok()?.ok()?;
            let view = slice.get_mapped_range().ok()?;
            let words: &[u32] = bytemuck::cast_slice(&view);
            for tile in words.chunks_exact(output_pixels) {
                results.push(tile.to_vec());
            }
            drop(view);
            scratch.readback.unmap();
        }
        // Keep the bigger of this and any scratch another thread stored meanwhile.
        let mut slot = self.mips.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_none_or(|other| other.capacity < scratch.capacity) {
            *slot = Some(scratch);
        }
        Some(results)
    }

    /// Whether `mip_into_atlas` can run on this device for this filter (smooth = Lanczos3,
    /// otherwise the hard centre sample).
    pub(crate) fn supports_atlas_mips(&self, smooth: bool) -> bool {
        if smooth {
            self.mips.horizontal.is_some() && self.mips.vertical_atlas.is_some()
        } else {
            self.mips.nearest_into_atlas.is_some()
        }
    }

    /// Whether `mip_atlas_to_atlas` can run on this device for this filter.
    pub(crate) fn supports_atlas_to_atlas(&self, smooth: bool) -> bool {
        if smooth {
            self.mips.horizontal_atlas.is_some() && self.mips.vertical_atlas.is_some()
        } else {
            self.mips.nearest_atlas_to_atlas.is_some()
        }
    }

    /// Reduce full-resolution tiles by `factor` (Lanczos3 if `smooth`, else the hard centre
    /// sample) and write each result straight into layer `layers[i]` of `atlas` (a 2D array
    /// texture with storage binding, side BUF / factor). Only queues the work: nothing is read
    /// back and nothing waits, so a canvas frame submitted afterwards sees the new texels. False
    /// if the device cannot do it (nothing was queued).
    pub(crate) fn mip_into_atlas(&self, tiles: &[TileSource<'_>], factor: u32, atlas: &wgpu::Texture, layers: &[u32], smooth: bool) -> bool {
        if !self.supports_atlas_mips(smooth) {
            return false;
        }
        let src_side = crate::doc::BUF as usize;
        if tiles.is_empty() || tiles.len() != layers.len() || factor <= 1 || factor > 16 || !factor.is_power_of_two() {
            return false;
        }
        let dst_side = src_side / factor as usize;
        if tiles.iter().any(|tile| !tile.is_complete()) {
            return false;
        }
        const BATCH: usize = 16;
        let input_per_tile = (src_side * src_side * 4) as u64;
        let horizontal_per_tile = (src_side * (src_side / 2) * 16) as u64; // the widest (factor 2) case
        let mut guard = self.mips.atlas_scratch.lock().unwrap_or_else(|e| e.into_inner());
        if guard.is_none() {
            let source = make_buffer(&self.device, "inku atlas mip source", input_per_tile * BATCH as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
            let horizontal_buf = make_buffer(&self.device, "inku atlas mip horizontal", horizontal_per_tile * BATCH as u64, wgpu::BufferUsages::STORAGE);
            let params = make_buffer(&self.device, "inku atlas mip parameters", std::mem::size_of::<MipParams>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            let layers_buf = make_buffer(&self.device, "inku atlas mip layers", 4 * BATCH as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
            let horizontal_bindings = self.mips.horizontal.as_ref().map(|horizontal| {
                self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inku atlas mip horizontal bindings"),
                    layout: &horizontal.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: source.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: horizontal_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
                    ],
                })
            });
            *guard = Some(AtlasScratch { capacity: BATCH, source, horizontal: horizontal_buf, params, layers: layers_buf, horizontal_bindings });
        }
        let Some(scratch) = guard.as_ref() else { return false };
        let atlas_view = atlas.create_view(&wgpu::TextureViewDescriptor {
            label: Some("inku atlas page (storage)"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        // Smooth: the horizontal pass into the scratch, then the vertical pass into the atlas.
        // Hard: one pass, source buffer to atlas.
        let (first, second) = if smooth {
            let (Some(horizontal), Some(vertical), Some(horizontal_bindings)) =
                (self.mips.horizontal.as_ref(), self.mips.vertical_atlas.as_ref(), scratch.horizontal_bindings.as_ref())
            else {
                return false;
            };
            let vertical_bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku atlas mip vertical bindings"),
                layout: &vertical.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scratch.horizontal.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&atlas_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: scratch.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: scratch.layers.as_entire_binding() },
                ],
            });
            (Some((horizontal, horizontal_bindings.clone())), (vertical, vertical_bindings))
        } else {
            let Some(nearest) = self.mips.nearest_into_atlas.as_ref() else { return false };
            let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku atlas nearest mip bindings"),
                layout: &nearest.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: scratch.source.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&atlas_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: scratch.params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: scratch.layers.as_entire_binding() },
                ],
            });
            (None, (nearest, bindings))
        };
        let started = std::time::Instant::now();
        for (batch, batch_layers) in tiles.chunks(scratch.capacity).zip(layers.chunks(scratch.capacity)) {
            let count = batch.len();
            for (index, tile) in batch.iter().enumerate() {
                let Some(size) = wgpu::BufferSize::new(input_per_tile) else { return false };
                let Some(mut view) = self.queue.write_buffer_with(&scratch.source, index as u64 * input_per_tile, size) else { return false };
                tile.write_to(&mut view);
            }
            self.queue.write_buffer(&scratch.layers, 0, bytemuck::cast_slice(batch_layers));
            self.queue.write_buffer(&scratch.params, 0, bytemuck::bytes_of(&MipParams {
                src_side: src_side as u32,
                dst_side: dst_side as u32,
                factor,
                tile_count: count as u32,
            }));
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku atlas mip encoder") });
            if let Some((horizontal, horizontal_bindings)) = &first {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku atlas mip horizontal"), timestamp_writes: None });
                pass.set_pipeline(horizontal);
                pass.set_bind_group(0, horizontal_bindings, &[]);
                pass.dispatch_workgroups((dst_side as u32).div_ceil(8), (src_side as u32).div_ceil(8), count as u32);
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku atlas mip vertical"), timestamp_writes: None });
                pass.set_pipeline(second.0);
                pass.set_bind_group(0, &second.1, &[]);
                pass.dispatch_workgroups((dst_side as u32).div_ceil(8), (dst_side as u32).div_ceil(8), count as u32);
            }
            // Submitted per batch: the next batch rewrites the same scratch buffers, and queue
            // writes land before the submit that follows them.
            self.queue.submit([encoder.finish()]);
        }
        crate::perf::mip_batch(tiles.len() as u64, started.elapsed().as_micros() as u64, true);
        true
    }

    /// Reduce full-resolution tiles that already live on the GPU (layers `src_layers` of atlas
    /// page `src`) by `factor` (Lanczos3 if `smooth`, else the hard centre sample), into layers
    /// `dst_layers` of page `dst`. Nothing crosses the bus but the layer numbers. Only queues the
    /// work, as ONE submission whatever the tile count (the canvas asks for hundreds of tiles in
    /// a frame when every level is reduced from resident tiles; a submit per small batch cost
    /// the UI thread more than the GPU work). False if the device cannot do it.
    pub(crate) fn mip_atlas_to_atlas(
        &self,
        src: &wgpu::Texture,
        src_layers: &[u32],
        factor: u32,
        dst: &wgpu::Texture,
        dst_layers: &[u32],
        smooth: bool,
    ) -> bool {
        if !self.supports_atlas_to_atlas(smooth) {
            return false;
        }
        if src_layers.is_empty() || src_layers.len() != dst_layers.len() || factor <= 1 || factor > 16 || !factor.is_power_of_two() {
            return false;
        }
        let src_side = crate::doc::BUF as usize;
        let dst_side = src_side / factor as usize;
        // Tiles per batch: the Lanczos3 horizontal intermediate holds 16 tiles at 1/2, more at
        // coarser levels (it shrinks with the factor); hard mips need none. A batch's layer
        // numbers sit in their own slot of `SLOT` entries (storage offsets align to 256 bytes).
        const SLOT: usize = 64;
        const MAX_BATCHES: usize = 64;
        const INTERMEDIATE_TILES: usize = 16;
        let horizontal_per_tile = (src_side * (src_side / 2) * 16) as u64;
        let per_batch = if smooth { (INTERMEDIATE_TILES * factor as usize / 2).min(SLOT) } else { SLOT };
        let params_stride = (std::mem::size_of::<MipParams>() as u64).next_multiple_of(self.device.limits().min_uniform_buffer_offset_alignment as u64);
        let layer_stride = (SLOT * 4) as u64;
        if !layer_stride.is_multiple_of(self.device.limits().min_storage_buffer_offset_alignment as u64) {
            return false;
        }
        let mut guard = self.mips.atlas_to_atlas_scratch.lock().unwrap_or_else(|e| e.into_inner());
        let scratch = guard.get_or_insert_with(|| AtlasToAtlas {
            horizontal: make_buffer(&self.device, "inku atlas-to-atlas mip horizontal", horizontal_per_tile * INTERMEDIATE_TILES as u64, wgpu::BufferUsages::STORAGE),
            params: make_buffer(&self.device, "inku atlas-to-atlas mip parameters", params_stride * MAX_BATCHES as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            src_layers: make_buffer(&self.device, "inku atlas-to-atlas source layers", layer_stride * MAX_BATCHES as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            dst_layers: make_buffer(&self.device, "inku atlas-to-atlas destination layers", layer_stride * MAX_BATCHES as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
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
            self.queue.write_buffer(&scratch.params, 0, &params);
            self.queue.write_buffer(&scratch.src_layers, 0, bytemuck::cast_slice(&src_slots));
            self.queue.write_buffer(&scratch.dst_layers, 0, bytemuck::cast_slice(&dst_slots));
            fn slot_of(buffer: &wgpu::Buffer, i: usize, stride: u64, size: u64) -> wgpu::BindingResource<'_> {
                wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer, offset: i as u64 * stride, size: wgpu::BufferSize::new(size) })
            }
            let params_size = std::mem::size_of::<MipParams>() as u64;
            let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku atlas-to-atlas mip") });
            for (i, (batch_src, _)) in submission.iter().enumerate() {
                let count = batch_src.len() as u32;
                if smooth {
                    let (Some(horizontal), Some(vertical)) = (self.mips.horizontal_atlas.as_ref(), self.mips.vertical_atlas.as_ref()) else {
                        return false;
                    };
                    let horizontal_bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku atlas-to-atlas horizontal bindings"),
                        layout: &horizontal.get_bind_group_layout(0),
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&src_view) },
                            wgpu::BindGroupEntry { binding: 1, resource: scratch.horizontal.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 2, resource: slot_of(&scratch.params, i, params_stride, params_size) },
                            wgpu::BindGroupEntry { binding: 3, resource: slot_of(&scratch.src_layers, i, layer_stride, layer_stride) },
                        ],
                    });
                    let vertical_bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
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
                    let Some(nearest) = self.mips.nearest_atlas_to_atlas.as_ref() else { return false };
                    let bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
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
            self.queue.submit([encoder.finish()]);
        }
        crate::perf::mip_batch(src_layers.len() as u64, started.elapsed().as_micros() as u64, true);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn new_mip_scratch(
        &self,
        horizontal: &wgpu::ComputePipeline,
        vertical: &wgpu::ComputePipeline,
        src_side: usize,
        dst_side: usize,
        capacity: usize,
        input_per_tile: u64,
        horizontal_per_tile: u64,
        output_per_tile: u64,
    ) -> MipScratch {
        let n = capacity as u64;
        let source = make_buffer(&self.device, "inku Lanczos3 tile source", input_per_tile * n, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let horizontal_pixels = make_buffer(&self.device, "inku Lanczos3 horizontal intermediate", horizontal_per_tile * n, wgpu::BufferUsages::STORAGE);
        let reduced = make_buffer(&self.device, "inku Lanczos3 reduced tiles", output_per_tile * n, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let readback = make_buffer(&self.device, "inku Lanczos3 tile readback", output_per_tile * n, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let params = make_buffer(&self.device, "inku Lanczos3 parameters", std::mem::size_of::<MipParams>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let horizontal_bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku Lanczos3 horizontal bindings"),
            layout: &horizontal.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: source.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: horizontal_pixels.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            ],
        });
        let vertical_bindings = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku Lanczos3 vertical bindings"),
            layout: &vertical.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: horizontal_pixels.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: reduced.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params.as_entire_binding() },
            ],
        });
        // (The intermediate buffer lives on inside the bind groups; the scratch need not name it.)
        MipScratch { src_side, dst_side, capacity, source, reduced, readback, params, horizontal_bindings, vertical_bindings }
    }
}
