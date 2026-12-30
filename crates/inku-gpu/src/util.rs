//! Small wgpu builders shared by every GPU module, each saying only what differs between uses:
//! buffers, textures, samplers, shaders, bind groups and their layouts, pipelines. And the way big
//! pictures get to the GPU: written on all cores straight into memory it copies from.

use std::borrow::Cow;

use wgpu::{BindGroupLayout, BindGroupLayoutEntry, BindingType, BufferBindingType, Device, PipelineLayout, ShaderStages, TextureFormat, TextureViewDimension};

/// A buffer (nothing in it yet).
pub fn buffer(device: &Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

/// A 2D texture of one level: `size` is its width, height and layers.
pub fn texture(device: &Device, label: &str, size: (u32, u32, u32), format: TextureFormat, usage: wgpu::TextureUsages) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: size.0, height: size.1, depth_or_array_layers: size.2 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// A sampler that blends neighbouring pixels (and levels), and repeats the edge outside.
pub fn linear_sampler(device: &Device, label: &str) -> wgpu::Sampler {
    device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some(label),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    })
}

/// A shader module from WGSL.
pub fn shader<'a>(device: &Device, label: &str, source: impl Into<Cow<'a, str>>) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) })
}

/// A bind group layout.
pub fn bind_layout(device: &Device, label: &str, entries: &[BindGroupLayoutEntry]) -> BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
}

/// A bind group: `resources` at bindings 0, 1, 2...
pub fn bind(device: &Device, label: &str, layout: &BindGroupLayout, resources: &[wgpu::BindingResource]) -> wgpu::BindGroup {
    let entries: Vec<_> = resources.iter().zip(0..).map(|(resource, binding)| wgpu::BindGroupEntry { binding, resource: resource.clone() }).collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

/// A pipeline layout: the bind groups' layouts in order.
pub fn pipeline_layout(device: &Device, label: &str, groups: &[Option<&BindGroupLayout>]) -> PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some(label), bind_group_layouts: groups, immediate_size: 0 })
}

/// A compute pipeline of `module`'s `entry` (`layout` None: the one the shader implies).
pub fn compute(device: &Device, label: &str, layout: Option<&PipelineLayout>, module: &wgpu::ShaderModule, entry: &str) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// A compute pipeline (with the layout the shader implies) straight from WGSL source.
pub fn compute_pipeline(device: &Device, label: &str, source: &str, entry: &str) -> wgpu::ComputePipeline {
    compute(device, label, None, &shader(device, label, source), entry)
}

/// A render pipeline of `module`'s entries `[vertex, fragment]` that makes its own vertices, into
/// `targets` (each a format and how it blends over what is there; None: replaces it).
pub fn draw_pipeline(
    device: &Device,
    label: &str,
    layout: &PipelineLayout,
    module: &wgpu::ShaderModule,
    [vertex, fragment]: [&str; 2],
    targets: &[(TextureFormat, Option<wgpu::BlendState>)],
) -> wgpu::RenderPipeline {
    let targets: Vec<_> = targets.iter().map(|&(format, blend)| Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })).collect();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState { module, entry_point: Some(vertex), compilation_options: Default::default(), buffers: &[] },
        fragment: Some(wgpu::FragmentState { module, entry_point: Some(fragment), compilation_options: Default::default(), targets: &targets }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn buffer_entry(binding: u32, visibility: ShaderStages, ty: BufferBindingType) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}

/// A uniform buffer.
pub fn uniform_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    buffer_entry(binding, visibility, BufferBindingType::Uniform)
}

/// A storage buffer.
pub fn storage_entry(binding: u32, visibility: ShaderStages, read_only: bool) -> BindGroupLayoutEntry {
    buffer_entry(binding, visibility, BufferBindingType::Storage { read_only })
}

/// A sampled float texture (not multisampled).
pub fn texture_entry(binding: u32, visibility: ShaderStages, view_dimension: TextureViewDimension, filterable: bool) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry {
        binding,
        visibility,
        ty: BindingType::Texture { sample_type: wgpu::TextureSampleType::Float { filterable }, view_dimension, multisampled: false },
        count: None,
    }
}

/// A filtering sampler.
pub fn sampler_entry(binding: u32, visibility: ShaderStages) -> BindGroupLayoutEntry {
    BindGroupLayoutEntry { binding, visibility, ty: BindingType::Sampler(wgpu::SamplerBindingType::Filtering), count: None }
}

/// A buffer of `context`'s device read back (it needs `COPY_SRC`), waiting for the GPU. None on
/// a device problem.
pub fn read_buffer(context: &crate::GpuContext, buffer: &wgpu::Buffer) -> Option<Vec<u8>> {
    let readback = self::buffer(&context.device, "inku read back", buffer.size(), wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku read back") });
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    context.submit_with("read back", format!("{} MB", buffer.size() >> 20), [encoder.finish()]);
    context.map(readback.slice(..), wgpu::MapMode::Read)?;
    let bytes = readback.slice(..).get_mapped_range().ok()?.to_vec();
    Some(bytes)
}

/// Bytes a core writes at a time for the GPU. (Fewer than four such shares are written by one core:
/// waking the others for a few costs the frame more than it saves.)
const FILL_SHARE: usize = 4 << 20;
/// Cores that write at once: more of them mostly wait for the memory (measured per tile sent: 8 were
/// 3 % faster than 4 for an eighth more of the processor's time, 1 took 1.6 times as long).
const FILL_WRITERS: u64 = 4;

/// Write into `buffer` from `offset` on, before the next submit: `parts` lie one after the other,
/// each with its length in bytes, and `fill` writes one (all of it: what was there is undefined).
/// On several cores when it is much. False: no memory for it, or no device. (Through the queue's
/// staging memory: a buffer mapped by hand is zeroed first, on one core, and lies in video memory.)
pub fn fill_buffer<T: Send>(context: &crate::GpuContext, buffer: &wgpu::Buffer, offset: u64, parts: impl IntoIterator<Item = (usize, T)>, fill: impl Fn(T, wgpu::WriteOnly<[u8]>) + Send + Sync) -> bool {
    let parts: Vec<(usize, T)> = parts.into_iter().collect();
    let Some(size) = wgpu::BufferSize::new(parts.iter().map(|p| p.0 as u64).sum()) else { return true };
    let Some(mut view) = context.queue.write_buffer_with(buffer, offset, size) else { return false };
    let share = FILL_SHARE.max(size.get().div_ceil(FILL_WRITERS) as usize);
    let mut rest = view.slice(..);
    let mut shares: Vec<Vec<(T, wgpu::WriteOnly<[u8]>)>> = Vec::new();
    let mut full = share;
    for (bytes, part) in parts {
        let (memory, after) = rest.split_at(bytes);
        rest = after;
        if full >= share {
            shares.push(Vec::new());
            full = 0;
        }
        full += bytes;
        if let Some(share) = shares.last_mut() {
            share.push((part, memory));
        }
    }
    inku_core::compute::par_each(&mut shares, |share| share.drain(..).for_each(|(part, memory)| fill(part, memory)));
    true
}

/// Bytes of a picture sent at a time (`fill_texture`): the whole of a big one at once needed as
/// much video memory again for a moment (268 MB), and more of those than one could be waiting.
const FILL_BAND: u32 = 32 << 20;

/// Write all of `texture` (one layer of `pixel` bytes a pixel): `fill` writes the row it is given
/// the number of. False: it could not (see `fill_buffer`).
pub fn fill_texture(context: &crate::GpuContext, texture: &wgpu::Texture, pixel: u32, fill: impl Fn(usize, wgpu::WriteOnly<[u8]>) + Send + Sync) -> bool {
    let (row, height) = (texture.width() * pixel, texture.height());
    let stride = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let band = (FILL_BAND / stride).clamp(1, height);
    let buffer = self::buffer(&context.device, "inku picture upload", stride as u64 * band as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
    (0..height).step_by(band as usize).all(|top| {
        let rows = band.min(height - top);
        if !fill_buffer(context, &buffer, 0, (top..top + rows).map(|y| (stride as usize, y as usize)), |y, line| fill(y, line.into_slice(..row as usize))) {
            return false;
        }
        let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku picture upload") });
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(rows) } },
            wgpu::TexelCopyTextureInfo { origin: wgpu::Origin3d { x: 0, y: top, z: 0 }, ..texture.as_image_copy() },
            wgpu::Extent3d { width: texture.width(), height: rows, depth_or_array_layers: 1 },
        );
        context.submit_with("picture upload", format!("{rows} rows of {height}"), [encoder.finish()]).is_some()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Rows of a width the GPU has to pad, enough of them for several cores and two bands: each
    /// lands in its place.
    #[test]
    fn a_big_texture_is_filled_row_by_row() {
        let Some(context) = crate::test_context() else { return };
        let (w, h) = (5003u32, 8011u32);
        let texture = texture(&context.device, "test fill", (w, h, 1), TextureFormat::R8Unorm, wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC);
        assert!(fill_texture(&context, &texture, 1, |y, mut line| {
            line.fill((y % 251) as u8);
            line.slice(y % 5003..y % 5003 + 1).fill(255);
        }));
        let stride = w.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let read = buffer(&context.device, "test fill", (stride * h) as u64, wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let mut encoder = context.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &read, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(h) } },
            texture.size(),
        );
        context.submit("test fill", [encoder.finish()]);
        let bytes = read_buffer(&context, &read).expect("read back");
        for (y, line) in bytes.chunks(stride as usize).enumerate() {
            for (x, &b) in line[..w as usize].iter().enumerate() {
                assert_eq!(b, if x == y % 5003 { 255 } else { (y % 251) as u8 }, "at {x}, {y}");
            }
        }
    }
}
