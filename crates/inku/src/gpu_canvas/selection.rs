//! The selection overlay, drawn by a shader: the glint over what is selected, a soft glow just
//! outside it, the marching ants round it, and the lasso being dragged. The GSK path built the
//! ants and the lasso from stroked paths, which GSK rasterises on the CPU over their whole
//! bounding box (a big lasso cost milliseconds a frame, and a new rasterisation at every zoom).
//! Here:
//!
//! * The selection goes to the GPU once per change, as a coverage mask (R8, canvas-sized, or
//!   halved until it fits the device). One full-window pass samples it bilinearly; the sampled
//!   value and its screen-space derivatives give the signed distance to the edge in screen
//!   pixels, so the ants are one crisp, anti-aliased line at any zoom and any roll, with
//!   nothing rebuilt when the view changes.
//! * The lasso being dragged is one instanced quad per segment, its fragments shaded by their
//!   distance to the segment (round joins come free) with dashes running along its length.
//!
//! * The undo / redo ripple: each step's changed pixels come as a small signed-distance field
//!   (made once, on the CPU, when the step is undone), drawn as one quad over its part of the
//!   canvas. Every frame the shader turns the distance into the ring running out from the
//!   outline, its echo, the flash and the sheen over what changed: a continuous animation at the
//!   display's rate, not a few pre-drawn frames cross-faded. What a step changed out of sight
//!   lights the window's edges facing it instead (`EdgeDraw`: a strength per bin round the
//!   window, worked out on the CPU each frame; GPU only, no GSK twin).
//!
//! The result is its own shared dmabuf image (a separate pool from the canvas composite, which
//! stays cached while the overlay animates). Any failure turns the overlay off for good; the
//! canvas then draws the selection the GSK way again.

use super::{Affine, MAX_TARGETS, SharedFormat, Target};
use crate::gpu::GpuContext;
use crate::gpu_util::{sampler_entry, storage_entry, texture_entry, uniform_entry};
use gtk4::gdk;
use std::sync::Arc;

const SHADER: &str = include_str!("selection.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SelUniform {
    size: [f32; 2],
    canvas: [f32; 2],
    m: [f32; 4],
    t: [f32; 2],
    time: f32,
    fade: f32,
    tint: [f32; 4],
    g0: [f32; 4],
    g0c: [f32; 4],
    g1: [f32; 4],
    g1c: [f32; 4],
    origin: [f32; 2],
    scale: f32,
    mode: f32,
    segs: f32,
    pad: [f32; 3],
    accent: [f32; 4],
    glow: [f32; 4],
    hint0: [f32; 4],
    hint1: [f32; 4],
    mm: [f32; 4],
    mt: [f32; 2],
    mext: [f32; 2],
    edge0: [f32; 4],
    edge1: [f32; 4],
    edge: [[f32; 4]; EDGE_BINS],
}

/// Bins along each side of the window for the off-screen undo light (`EdgeDraw`).
pub(crate) const EDGE_BINS: usize = 32;

/// Light at the window's edges where an undo / redo changed pixels out of sight: per bin, how
/// strong it is now, round the window clockwise from the top-left corner (top, right, bottom,
/// left, `EDGE_BINS` each); its colour at the edge and further in; how far in it reaches
/// (screen px).
#[derive(Clone, Copy)]
pub(crate) struct EdgeDraw {
    pub(crate) bins: [f32; 4 * EDGE_BINS],
    pub(crate) near: [f32; 3],
    pub(crate) far: [f32; 3],
    pub(crate) spread: f32,
}

impl EdgeDraw {
    pub(crate) const OFF: EdgeDraw = EdgeDraw { bins: [0.0; 4 * EDGE_BINS], near: [0.0; 3], far: [0.0; 3], spread: 0.0 };

    pub(crate) fn on(&self) -> bool {
        self.spread > 0.0 && self.bins.iter().any(|&b| b > 0.002)
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PulseUniform {
    rect: [f32; 4],
    geo: [f32; 4],
    c0: [f32; 4],
    c1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSeg {
    a: [f32; 2],
    b: [f32; 2],
    l0: f32,
    kind: f32,
    pad: [f32; 2],
}

/// One band of the glint (see `canvas::GlintLayer`), already in screen terms.
#[derive(Clone, Copy)]
pub(crate) struct Band {
    /// Unit direction of travel on screen.
    pub(crate) dir: (f32, f32),
    pub(crate) period: f32,
    pub(crate) speed: f32,
    pub(crate) rgb: (f32, f32, f32),
    pub(crate) peak: f32,
}

/// One undo / redo ripple, as the canvas made it (see `canvas::Pulse`).
#[derive(Clone)]
pub(crate) struct PulseDraw {
    /// Names the field: it is uploaded once, the first time this id is drawn.
    pub(crate) id: u64,
    /// The signed-distance field (`size` bytes, see the shader's `PULSE_IN` / `PULSE_OUT`).
    pub(crate) field: Arc<Vec<u8>>,
    pub(crate) size: (u32, u32),
    /// Its place on the canvas: x, y, width, height.
    pub(crate) rect: (f32, f32, f32, f32),
    /// The margin round the changed area and the area's span, in texels.
    pub(crate) margin: f32,
    pub(crate) span: f32,
    /// 0..1 through the ripple, and its fade-in.
    pub(crate) t: f32,
    pub(crate) fade: f32,
    pub(crate) near: (f32, f32, f32),
    pub(crate) far: (f32, f32, f32),
}

/// A ripple's field on the GPU.
struct PulseGpu {
    id: u64,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

/// What is selected.
pub(crate) enum Coverage {
    Nothing,
    All,
    /// The mask uploaded with `SelectionOverlay::set_mask` (its version).
    Mask(u64),
}

/// One frame of the overlay.
pub(crate) struct Overlay {
    /// The window (logical px) and device px per logical px.
    pub(crate) size: (f32, f32),
    pub(crate) scale: f32,
    /// Screen (logical px) -> canvas.
    pub(crate) to_canvas: Affine,
    pub(crate) canvas: (f32, f32),
    /// Screen (logical px) -> the mask's space, and the mask's extent there: the canvas itself
    /// (= `to_canvas`, `canvas`), or while a transform floats, the picked-up area, carried
    /// along by the box. (`Coverage::All` is this whole extent.)
    pub(crate) to_mask: Affine,
    pub(crate) mask_extent: (f32, f32),
    pub(crate) coverage: Coverage,
    pub(crate) time: f32,
    pub(crate) fade: f32,
    pub(crate) tint: (f32, f32, f32, f32),
    pub(crate) bands: [Band; 2],
    pub(crate) origin: (f32, f32),
    pub(crate) accent: (f32, f32, f32),
    /// The light from under an out-of-sight canvas: strength (0 = none), the canvas's gap to the
    /// window and how far the light reaches into it (screen px), the canvas corners' radius.
    pub(crate) glow: (f32, f32, f32, f32),
    /// Its colours: (at the source, further out) as sRGB, 0 = a light .. 1 = a shadow, and the
    /// background's mean lightness (OKLab).
    pub(crate) glow_colours: ([f32; 3], [f32; 3], f32, f32),
    /// The lasso being dragged, in screen coordinates (empty: none).
    pub(crate) lasso: Vec<(f32, f32)>,
    /// Undo / redo ripples still running, oldest first.
    pub(crate) pulses: Vec<PulseDraw>,
    /// The light at the window's edges towards undo / redo changes out of sight.
    pub(crate) edge: EdgeDraw,
}

pub(crate) struct SelectionOverlay {
    context: Arc<GpuContext>,
    display: gdk::Display,
    full: wgpu::RenderPipeline,
    seg: wgpu::RenderPipeline,
    pulse: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    pulse_layout: wgpu::BindGroupLayout,
    /// The ripples' fields, kept while their ripple runs.
    pulses: Vec<PulseGpu>,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    segs: wgpu::Buffer,
    seg_capacity: u64,
    /// The selection's coverage (version, view), or a blank 1x1 one.
    mask: (Option<u64>, wgpu::TextureView),
    targets: Vec<Target>,
    fence: super::FrameFence,
    tick: u64,
}

impl SelectionOverlay {
    pub(crate) fn new(context: Arc<GpuContext>, display: gdk::Display) -> Result<Self, String> {
        let device = &context.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku selection overlay"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku selection overlay"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                texture_entry(1, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2, true),
                sampler_entry(2, wgpu::ShaderStages::FRAGMENT),
                storage_entry(3, wgpu::ShaderStages::VERTEX_FRAGMENT, true),
            ],
        });
        let pulse_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku undo ripple"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                texture_entry(1, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2, true),
                sampler_entry(2, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku selection overlay"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pulse_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku undo ripple"),
            bind_group_layouts: &[Some(&layout), Some(&pulse_layout)],
            immediate_size: 0,
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        // The lasso's segments overlap at their joins: the brighter of the two wins, so a join
        // is never darker or more opaque than the line on either side of it.
        let max = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Max };
        let pipeline = |label: &str, vs: &str, fs: &str, blend: wgpu::BlendComponent, layout: &wgpu::PipelineLayout| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState { color: blend, alpha: blend }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let full = pipeline("inku selection overlay", "vs_full", "fs_sel", over, &pipeline_layout);
        let seg = pipeline("inku lasso", "vs_seg", "fs_seg", max, &pipeline_layout);
        let pulse = pipeline("inku undo ripple", "vs_pulse", "fs_pulse", over, &pulse_pipeline_layout);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("inku selection mask"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku selection overlay uniform"),
            size: std::mem::size_of::<SelUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seg_capacity = 64 * std::mem::size_of::<GpuSeg>() as u64;
        let segs = Self::seg_buffer(device, seg_capacity);
        let blank = Self::mask_texture(&context, 1, 1, &[0]);
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("selection overlay pipeline failed ({error})"));
        }
        Ok(SelectionOverlay {
            fence: super::FrameFence::new(context.clone()),
            context,
            display,
            full,
            seg,
            pulse,
            layout,
            pulse_layout,
            pulses: Vec::new(),
            sampler,
            uniform,
            segs,
            seg_capacity,
            mask: (None, blank),
            targets: Vec::new(),
            tick: 0,
        })
    }

    fn seg_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku lasso segments"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn mask_texture(context: &GpuContext, w: u32, h: u32, bytes: &[u8]) -> wgpu::TextureView {
        let texture = context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku selection mask"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        context.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// The largest mask side the device takes: a bigger canvas is sampled at 1/2, 1/4...
    pub(crate) fn max_side(&self) -> u32 {
        self.context.device.limits().max_texture_dimension_2d
    }

    /// The version of the mask on the GPU, if any.
    pub(crate) fn mask_version(&self) -> Option<u64> {
        self.mask.0
    }

    /// Upload the selection's coverage (`w` x `h` bytes, 255 = selected).
    pub(crate) fn set_mask(&mut self, version: u64, w: u32, h: u32, bytes: &[u8]) {
        let view = Self::mask_texture(&self.context, w.max(1), h.max(1), bytes);
        self.mask = (Some(version), view);
    }

    /// Draw one frame. None: the GPU refused (the caller turns the overlay off).
    pub(crate) fn render(&mut self, o: &Overlay) -> Option<gdk::Texture> {
        self.tick += 1;
        let (lw, lh) = o.size;
        let width = (lw * o.scale).ceil().max(1.0) as u32;
        let height = (lh * o.scale).ceil().max(1.0) as u32;
        let device = &self.context.device;
        let queue = &self.context.queue;

        // The lasso: one segment per pair of points (and the closing line), with the length run
        // so far, so the dashes and the running light stay put on the line as it grows.
        let mut segs: Vec<GpuSeg> = Vec::with_capacity(o.lasso.len() + 1);
        let mut run = 0.0f32;
        for w in o.lasso.windows(2) {
            let (a, b) = (w[0], w[1]);
            segs.push(GpuSeg { a: [a.0, a.1], b: [b.0, b.1], l0: run, kind: 0.0, pad: [0.0; 2] });
            run += (b.0 - a.0).hypot(b.1 - a.1);
        }
        if o.lasso.len() >= 3 {
            let (a, b) = (o.lasso[o.lasso.len() - 1], o.lasso[0]);
            segs.push(GpuSeg { a: [a.0, a.1], b: [b.0, b.1], l0: 0.0, kind: 1.0, pad: [0.0; 2] });
        }
        let needed = (segs.len().max(1) * std::mem::size_of::<GpuSeg>()) as u64;
        if needed > self.seg_capacity {
            self.seg_capacity = needed.next_power_of_two();
            self.segs = Self::seg_buffer(device, self.seg_capacity);
        }
        if !segs.is_empty() {
            queue.write_buffer(&self.segs, 0, bytemuck::cast_slice(&segs));
        }

        let mode = match o.coverage {
            Coverage::Nothing => 0.0,
            // (A mask that is not the one on the GPU would show the wrong selection: none.)
            Coverage::Mask(version) if self.mask.0 != Some(version) => 0.0,
            Coverage::Mask(_) => 1.0,
            Coverage::All => 2.0,
        };
        let band = |b: &Band| ([b.dir.0, b.dir.1, b.period.max(1.0), b.speed], [b.rgb.0, b.rgb.1, b.rgb.2, b.peak]);
        let ((g0, g0c), (g1, g1c)) = (band(&o.bands[0]), band(&o.bands[1]));
        let uniform = SelUniform {
            size: [lw, lh],
            canvas: [o.canvas.0, o.canvas.1],
            m: o.to_canvas.m,
            t: o.to_canvas.t,
            time: o.time,
            fade: o.fade,
            tint: [o.tint.0, o.tint.1, o.tint.2, o.tint.3],
            g0,
            g0c,
            g1,
            g1c,
            origin: [o.origin.0, o.origin.1],
            scale: o.scale,
            mode,
            segs: segs.len() as f32,
            pad: [0.0; 3],
            accent: [o.accent.0, o.accent.1, o.accent.2, 0.0],
            glow: [o.glow.0, o.glow.1, o.glow.2.max(1.0), o.glow.3],
            hint0: [o.glow_colours.0[0], o.glow_colours.0[1], o.glow_colours.0[2], o.glow_colours.2],
            hint1: [o.glow_colours.1[0], o.glow_colours.1[1], o.glow_colours.1[2], o.glow_colours.3],
            mm: o.to_mask.m,
            mt: o.to_mask.t,
            mext: [o.mask_extent.0.max(1e-3), o.mask_extent.1.max(1e-3)],
            edge0: [o.edge.near[0], o.edge.near[1], o.edge.near[2], if o.edge.on() { 1.0 } else { 0.0 }],
            edge1: [o.edge.far[0], o.edge.far[1], o.edge.far[2], o.edge.spread.max(1.0)],
            edge: std::array::from_fn(|i| std::array::from_fn(|k| o.edge.bins[i * 4 + k])),
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku selection overlay"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.mask.1) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.segs.as_entire_binding() },
            ],
        });

        self.prepare_pulses(&o.pulses);

        let index = self.acquire_target(width, height)?;
        let device = &self.context.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku selection overlay") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("inku selection overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets[index].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
            pass.set_bind_group(0, &bind, &[]);
            if mode > 0.0 || o.glow.0 > 0.0 || o.edge.on() {
                pass.set_pipeline(&self.full);
                pass.draw(0..3, 0..1);
            }
            if !self.pulses.is_empty() {
                pass.set_pipeline(&self.pulse);
                for p in &self.pulses {
                    pass.set_bind_group(1, &p.bind, &[]);
                    pass.draw(0..6, 0..1);
                }
            }
            if !segs.is_empty() {
                pass.set_pipeline(&self.seg);
                pass.draw(0..6, 0..segs.len() as u32);
            }
        }
        let commands = encoder.finish();
        if let Some(error) = pollster::block_on(scope.pop()) {
            inku_diag::log::warn(format!("GPU selection overlay failed ({error}); back to the GSK overlay"));
            return None;
        }
        if let Err(why) = self.fence.submit(commands, &self.targets[index]) {
            inku_diag::log::warn(format!("GPU selection overlay {why}; back to the GSK overlay"));
            return None;
        }

        let target = &mut self.targets[index];
        // (As for the canvas composite: not drawn into or dropped until GTK releases it.)
        match target.hand_to_gtk(&self.display, self.tick) {
            Ok(texture) => Some(texture),
            Err(error) => {
                inku_diag::log::warn(format!("GTK refused the selection overlay image ({error}); back to the GSK overlay"));
                None
            }
        }
    }

    /// The ripples to draw this frame: fields seen for the first time go up to the GPU, those
    /// of finished ripples are let go, and every one gets this frame's moment.
    fn prepare_pulses(&mut self, pulses: &[PulseDraw]) {
        self.pulses.retain(|g| pulses.iter().any(|p| p.id == g.id));
        let (device, queue) = (&self.context.device, &self.context.queue);
        let mut ordered = Vec::with_capacity(pulses.len());
        for p in pulses {
            let found = self.pulses.iter().position(|g| g.id == p.id);
            let g = match found {
                Some(i) => self.pulses.swap_remove(i),
                None => {
                    let (w, h) = (p.size.0.max(1), p.size.1.max(1));
                    if p.field.len() < (w * h) as usize {
                        continue;
                    }
                    let view = Self::mask_texture(&self.context, w, h, &p.field);
                    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("inku undo ripple"),
                        size: std::mem::size_of::<PulseUniform>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku undo ripple"),
                        layout: &self.pulse_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        ],
                    });
                    PulseGpu { id: p.id, uniform, bind }
                }
            };
            let u = PulseUniform {
                rect: [p.rect.0, p.rect.1, p.rect.2, p.rect.3],
                geo: [p.size.0 as f32, p.size.1 as f32, p.margin, p.span],
                c0: [p.near.0, p.near.1, p.near.2, p.t],
                c1: [p.far.0, p.far.1, p.far.2, p.fade],
            };
            queue.write_buffer(&g.uniform, 0, bytemuck::bytes_of(&u));
            ordered.push(g);
        }
        self.pulses = ordered;
    }

    /// The image drawn last (tests).
    #[cfg(test)]
    pub(crate) fn read_newest(&self) -> Vec<u8> {
        let newest = self.targets.iter().max_by_key(|t| t.age).expect("an image was drawn");
        super::read_image(&self.context, &newest.texture, newest.width, newest.height)
    }

    /// An output image of this size that GTK is done with (see `gpu_canvas::acquire_target`).
    fn acquire_target(&mut self, width: u32, height: u32) -> Option<usize> {
        super::acquire_target(&mut self.targets, &self.context.device, width, height, SharedFormat::RGBA8, MAX_TARGETS)
    }
}

#[cfg(test)]
mod tests {
    use super::SHADER;

    /// The overlay's shader must validate (derivatives in uniform control flow, struct layout):
    /// a failure would only show at run time, as the GSK overlay quietly coming back.
    #[test]
    fn the_overlay_shader_validates() {
        crate::gpu::initialize_async();
        let started = std::time::Instant::now();
        while !crate::gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let Some(context) = crate::gpu::shared_context() else { return }; // (no GPU here)
        let device = &context.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test selection overlay"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        if let Some(e) = pollster::block_on(scope.pop()) { panic!("the selection overlay shader does not validate: {e}"); }
    }

    #[test]
    fn uniform_layout_matches_the_shader() {
        assert_eq!(std::mem::size_of::<super::SelUniform>(), 800);
        assert_eq!(std::mem::size_of::<super::GpuSeg>(), 32);
        assert_eq!(std::mem::size_of::<super::PulseUniform>(), 64);
    }
}
