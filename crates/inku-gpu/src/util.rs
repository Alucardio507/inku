//! Small wgpu builders shared by every GPU module: a compute pipeline straight from WGSL, and
//! the few kinds of bind group layout entries the shaders use.

use std::borrow::Cow;

use wgpu::{BindGroupLayoutEntry, BindingType, BufferBindingType, ShaderStages, TextureViewDimension};

/// A compute pipeline (with the layout the shader implies) straight from WGSL source.
pub fn compute_pipeline(device: &wgpu::Device, label: &str, source: &str, entry: &str) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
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
    let readback = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("inku read back"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku read back") });
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    context.submit_with("read back", format!("{} MB", buffer.size() >> 20), [encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    if !context.wait(None, None) {
        return None;
    }
    rx.recv_timeout(std::time::Duration::from_secs(1)).ok()?.ok()?;
    let bytes = readback.slice(..).get_mapped_range().ok()?.to_vec();
    Some(bytes)
}
