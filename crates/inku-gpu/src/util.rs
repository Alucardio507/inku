//! Small wgpu builders shared by every GPU module, each saying only what differs between uses:
//! buffers, textures, samplers, shaders, bind groups and their layouts, pipelines.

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
