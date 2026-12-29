//! The background's shader passes. Plain, it is one (`fs`). Moving to sound it is two: what is
//! smooth and costly (the background itself, the slopes of the fluid, the ripples) is drawn small first (`fs_coarse`, `fs_panes`, `fs_soft`),
//! and the picture at full size then looks it up, bent, once per colour: fine lines at the price
//! of a small picture. Then come the passes over it (lens.rs), unless that is switched off.

use super::fluid::Fluid;
use super::lens::Lens;
use super::{FORMAT, Uniforms};

/// Px per px of the small pictures, and how far they reach past the window on each side
/// (a share of it: the glass bends in what is outside). Keep in step with `OVER` and `small_place` in sound.wgsl.
const COARSE: f32 = 2.0;
const PANES: f32 = 4.0;
const OVER: f32 = 0.1;
const COARSE_MOST: u32 = 1920;

pub(super) struct Passes {
    device: wgpu::Device,
    whole: wgpu::RenderPipeline,
    coarse: wgpu::RenderPipeline,
    panes: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
    small_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    small: Small,
    lens: Lens,
    fluid: Fluid,
}

/// The small pictures (sound.wgsl says what is in them): those of `fs_coarse`, and the two smaller ones of `fs_panes`.
struct Small {
    size: (u32, u32),
    views: [wgpu::TextureView; 3],
    panes: [wgpu::TextureView; 2],
    bind: wgpu::BindGroup,
}

impl Small {
    fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, [size, less]: [(u32, u32); 2]) -> Small {
        let views = ["inku backdrop coarse", "inku backdrop light at the border", "inku backdrop ripples"].map(|label| super::lens::texture(device, label, size));
        let panes = ["inku backdrop glass", "inku backdrop deeper glass"].map(|label| super::lens::texture(device, label, less));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku backdrop coarse"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[1]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[2]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&panes[0]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&panes[1]) },
            ],
        });
        Small { size, views, panes, bind }
    }
}

impl Passes {
    pub(super) fn new(device: &wgpu::Device, source: &str, uniforms: &wgpu::Buffer) -> Passes {
        use inku_gpu::util::{sampler_entry, texture_entry};
        let label = Some("inku backdrop");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label, source: wgpu::ShaderSource::Wgsl(source.into()) });
        let one = wgpu::BufferSize::new(std::mem::size_of::<Uniforms>() as u64);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            // (One frame's uniforms out of `AHEAD`, picked by a dynamic offset.)
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: one },
                count: None,
            }],
        });
        let stage = wgpu::ShaderStages::FRAGMENT;
        let small_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[
                texture_entry(0, stage, wgpu::TextureViewDimension::D2, true),
                texture_entry(1, stage, wgpu::TextureViewDimension::D2, true),
                sampler_entry(2, stage),
                texture_entry(3, stage, wgpu::TextureViewDimension::D2, true),
                texture_entry(4, stage, wgpu::TextureViewDimension::D2, true),
                texture_entry(5, stage, wgpu::TextureViewDimension::D2, true),
            ],
        });
        let fluid_layout = Fluid::layout(device);
        let pipeline = |groups: &[Option<&wgpu::BindGroupLayout>], entry: &str, targets: usize| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label, bind_group_layouts: groups, immediate_size: 0 });
            let target = Some(wgpu::ColorTargetState { format: FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL });
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label,
                layout: Some(&layout),
                vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState { module: &shader, entry_point: Some(entry), compilation_options: Default::default(), targets: &vec![target; targets] }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let whole = pipeline(&[Some(&layout), Some(&small_layout), None, Some(&fluid_layout)], "fs", 1);
        let coarse = pipeline(&[Some(&layout), None, None, Some(&fluid_layout)], "fs_coarse", 3);
        let panes = pipeline(&[Some(&layout), None, None, Some(&fluid_layout)], "fs_panes", 2);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: uniforms, offset: 0, size: one }) }],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor { label, mag_filter: wgpu::FilterMode::Linear, min_filter: wgpu::FilterMode::Linear, ..Default::default() });
        let lens = Lens::new(device, [&layout, &small_layout, &fluid_layout], pipeline);
        let soft = pipeline(&[Some(&layout), Some(&small_layout), None, Some(&fluid_layout)], "fs_soft", 2);
        let fluid = Fluid::new(device, fluid_layout.clone(), sampler.clone(), soft, |entry| pipeline(&[Some(&layout), None, None, Some(&fluid_layout)], entry, 1));
        // (As good as none until there is sound.)
        let small = Small::new(device, &small_layout, &sampler, [(1, 1); 2]);
        Passes { device: device.clone(), whole, coarse, panes, bind, small_layout, sampler, small, lens, fluid }
    }

    /// Draw the picture of `u`, whose uniforms are at `offset`, into `view`.
    pub(super) fn draw(&mut self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, u: &Uniforms, offset: u64) {
        let sounding = u.sounding();
        if sounding {
            // (In the picture's own px: as fine as the screen asks for.)
            let side = |px: f32, less: f32| ((px * (1.0 + 2.0 * OVER) / less).ceil() as u32).clamp(2, COARSE_MOST);
            let [size, less] = [COARSE, PANES].map(|n| (side(u.a[0], n), side(u.a[1], n)));
            if self.small.size != size {
                self.small = Small::new(&self.device, &self.small_layout, &self.sampler, [size, less]);
            }
            if inku_diag::flags::BACKDROP_FLUID.on() {
                self.fluid.step(&self.device, (u.a[0] as u32, u.a[1] as u32), 1.0 + 2.0 * OVER, self.lens.light(), |view, pipeline, seen| {
                    let mut pass = begin(encoder, &[view]);
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, &self.bind, &[offset as u32]);
                    pass.set_bind_group(3, seen, &[]);
                    pass.draw(0..3, 0..1);
                });
            } else {
                self.fluid.rest(&self.device);
            }
            let mut pass = begin(encoder, &self.small.views.each_ref());
            pass.set_pipeline(&self.coarse);
            pass.set_bind_group(0, &self.bind, &[offset as u32]);
            pass.set_bind_group(3, &self.fluid.bind, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            let mut pass = begin(encoder, &self.small.panes.each_ref());
            pass.set_pipeline(&self.panes);
            pass.set_bind_group(0, &self.bind, &[offset as u32]);
            pass.set_bind_group(3, &self.fluid.bind, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            self.fluid.soften(|views, pipeline, seen| {
                let mut pass = begin(encoder, views);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind, &[offset as u32]);
                pass.set_bind_group(1, &self.small.bind, &[]);
                pass.set_bind_group(3, seen, &[]);
                pass.draw(0..3, 0..1);
            });
        }
        if sounding && inku_diag::flags::BACKDROP_LENS.on() {
            self.lens.draw(&self.device, (u.a[0] as u32, u.a[1] as u32), view, |views, pipeline, seen| {
                let mut pass = begin(encoder, views);
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &self.bind, &[offset as u32]);
                pass.set_bind_group(1, &self.small.bind, &[]);
                pass.set_bind_group(3, &self.fluid.bind, &[]);
                if let Some(seen) = seen {
                    pass.set_bind_group(2, seen, &[]);
                }
                pass.draw(0..3, 0..1);
            });
            return;
        }
        self.lens.rest();
        if !sounding {
            self.fluid.rest(&self.device);
        }
        let mut pass = begin(encoder, &[view]);
        pass.set_pipeline(&self.whole);
        pass.set_bind_group(0, &self.bind, &[offset as u32]);
        pass.set_bind_group(1, &self.small.bind, &[]);
        pass.set_bind_group(3, &self.fluid.bind, &[]);
        pass.draw(0..3, 0..1);
    }
}

fn begin<'a>(encoder: &'a mut wgpu::CommandEncoder, views: &[&wgpu::TextureView]) -> wgpu::RenderPass<'a> {
    let attachments: Vec<_> = views
        .iter()
        .map(|view| {
            let ops = wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store };
            Some(wgpu::RenderPassColorAttachment { view, depth_slice: None, resolve_target: None, ops })
        })
        .collect();
    #[cfg(test)]
    let timed = TIMED.with_borrow_mut(|t| t.as_mut().map(|(set, n)| { *n += 1; (set.clone(), *n - 1) }));
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("inku backdrop"),
        color_attachments: &attachments,
        depth_stencil_attachment: None,
        #[cfg(not(test))]
        timestamp_writes: None,
        #[cfg(test)]
        timestamp_writes: timed.as_ref().map(|(set, i)| wgpu::RenderPassTimestampWrites { query_set: set, beginning_of_pass_write_index: Some(2 * i), end_of_pass_write_index: Some(2 * i + 1) }),
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

// While a test times them: every pass writes when it begins and ends in here; and how many have.
#[cfg(test)]
thread_local! {
    pub(super) static TIMED: std::cell::RefCell<Option<(wgpu::QuerySet, u32)>> = const { std::cell::RefCell::new(None) };
}
