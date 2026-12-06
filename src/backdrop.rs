//! The living background behind the canvas: soft blobs in the drawing's own colours, slowly
//! drifting, with a glow (dark backgrounds) or a shadow (light ones) around the canvas so it
//! stays obvious. Ported from `inkubackgroundlab.html`. Settings > "Living background".
//!
//! Kept cheap and out of the way on purpose:
//! * Rendered by wgpu at 1/10 of the window (about 256 x 144 px), glow included (any view,
//!   rolled ones too). GSK's linear upscale is the blur: there is no blur pass.
//! * One render per displayed frame, into a half-float image shared with GTK (a dmabuf, as the
//!   GPU canvas does): drawn for the very frame that shows it. Where GTK cannot import that,
//!   pictures are read back through a small ring of buffers instead (a frame or more late;
//!   during a gesture at most one in flight). The drawing is not sampled during a gesture.
//! * The palette is a coverage-weighted k-means over a 32 x 32 sample of the drawing, redone at
//!   most once a second while idle and only when the picture changed. Everything glides (colours
//!   in OKLab, the per-drawing layout as a continuous phase), so switching files never jumps.
//! * No GPU, a failed pipeline or the setting off: `texture()` is None and the canvas draws its
//!   old flat backdrop. Removing this feature = deleting this file and its few call sites.

use crate::doc::LayerStack;
use crate::gpu::GpuContext;
use gtk4::prelude::*;
use gtk4::{gdk, glib};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

/// Window pixels per background pixel.
const DIV: f64 = 10.0;
const MAX_SIDE: u32 = 400;
/// Shared images kept (GTK holds a few recent frames; one is drawn per frame).
const SHARED_IMAGES: usize = 16;
/// Readbacks kept in flight at most (1 during a gesture).
const RING: usize = 3;
/// The palette is looked at again at most this often.
const PALETTE_US: i64 = 1_000_000;
const SAMPLE: usize = 32;
/// The picture's format: half floats, so neither it nor GSK's upscale of it bands or needs
/// dither noise (8 bits at 1/10 scale band in the dark, and noise there shows as blotches).
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes per texel of `FORMAT`.
const TEXEL: u32 = 8;
/// Blobs in the shader (keep in step with `array<vec4<f32>, 8>` and the loop there).
const BLOBS: usize = 8;
/// How far the background's lightness is pushed away from the canvas's (0..1).
const CONTRAST_PULL: f32 = 0.35;
/// The darkest a blob gets (OKLab L): next to black; the blobs' light and colour keep it
/// from being flat.
const L_FLOOR: f32 = 0.065;
/// The lightest a blob gets (OKLab L).
const L_CAP: f32 = 0.86;
/// Shown while the drawing has no colour yet (the lab's "Dark ink").
const DEFAULT_PALETTE: [u32; 5] = [0x1a1a2e, 0x16213e, 0x0f3460, 0x2b2d42, 0x3d1e6d];

const SHADER: &str = r#"
struct U {
    a: vec4<f32>,      // background size (px), time, layout phase
    b: vec4<f32>,      // blob size, warp, edge glow, depth
    c: vec4<f32>,      // widget px per background px (x, y), screen px per canvas px, corner radius (canvas px)
    m: vec4<f32>,      // screen -> canvas: linear part
    d: vec4<f32>,      // screen -> canvas: offset (x, y); canvas half size (x, y)
    glow: vec4<f32>,   // 0 glow .. 1 shadow, zoomed-out boost, theme hue A (OKLab a, b)
    e: vec4<f32>,      // glow y offset, hue B a, sigma (screen px), hue B b
    base: vec4<f32>,   // OKLab
    pal: array<vec4<f32>, 8>, // OKLab
};
@group(0) @binding(0) var<uniform> u: U;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

fn h(n: f32) -> f32 { return fract(sin(n * 127.1 + 31.7) * 43758.5453); }

// Signed distance (screen px) from a screen point to the canvas's rounded rectangle.
fn canvas_distance(s: vec2<f32>) -> f32 {
    let c = vec2<f32>(u.m.x * s.x + u.m.z * s.y, u.m.y * s.x + u.m.w * s.y) + u.d.xy;
    let r = u.c.w;
    let q = abs(c - u.d.zw) - u.d.zw + r;
    return (length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r) * u.c.z;
}

// OKLab -> sRGB-encoded (linear channels clamped: the palette is already in gamut).
fn srgb(lab: vec3<f32>) -> vec3<f32> {
    let l = pow(lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z, 3.0);
    let m = pow(lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z, 3.0);
    let s = pow(lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z, 3.0);
    let c = clamp(vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s), vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let res = u.a.xy; let t = u.a.z; let seed = u.a.w;
    let size = u.b.x; let warp = u.b.y; let rim_k = u.b.z; let depth = u.b.w;
    let aspect = res.x / res.y;
    let p = (pos.xy / res - 0.5) * vec2<f32>(aspect, 1.0);
    // Warp the space: every shape wobbles like wax in a lamp.
    var q = p;
    for (var i = 0; i < 3; i++) {
        let k = f32(i) + 1.0;
        q += warp * 0.1 / k * vec2<f32>(
            sin(q.y * 3.1 * k + t * 0.31 + h(k) * 6.28 + seed * 0.7),
            sin(q.x * 2.7 * k - t * 0.27 + h(k + 9.0) * 6.28 + seed * 0.9));
    }
    // Metaballs: big blobs whose slow sine paths span the whole window. The layout phase
    // (`seed`) moves continuously, so a new drawing makes them travel, never jump.
    // Colours are mixed in OKLab: two colours meet in a clean blend, never a muddy grey.
    var acc = vec3<f32>(0.0);
    var tot = 0.0;
    for (var i = 0; i < 8; i++) {
        let f = f32(i);
        let c = vec2<f32>(
            sin(t * (0.11 + 0.08 * h(f)) + h(f + 1.0) * 6.28 + seed * (0.6 + h(f + 5.0))) * 0.48 * aspect,
            sin(t * (0.09 + 0.07 * h(f + 2.0)) + h(f + 3.0) * 6.28 + seed * (0.6 + h(f + 6.0))) * 0.5);
        let r = size * (0.6 + h(f + 4.0) * 0.5);
        let w = pow(r / (length(q - c) + 0.02), 3.0);
        acc += u.pal[i].xyz * w;
        tot += w;
    }
    var lab = mix(u.base.xyz, acc / tot, smoothstep(0.3, 2.0, tot));
    // Light from the field, on perceptual lightness: lit cores, shaded valleys, and a soft
    // brighter, slightly richer seam where blobs merge.
    let core = smoothstep(0.5, 8.0, tot);
    lab.x *= 1.0 + depth * 0.3 * (core - 0.45);
    let l = log(tot / 1.3) * 2.6;
    let rim = rim_k * exp(-(l * l)) * 0.5;
    lab = vec3<f32>(lab.x + rim * 0.1, lab.yz * (1.0 + rim * 0.3));
    // Calm corners.
    lab.x *= 1.0 - 0.18 * dot(p, p);
    // The canvas's glow / shadow outside its rounded rectangle, as a lightness step sized to
    // the background under it, so it reads the same everywhere: a light glow stays faint on
    // near-black (a little light shows a lot there), a shadow deepens the brighter the
    // background gets. Its profile is a light's, not a band's: a soft core plus a long halo
    // that thins out like scattered light (~1/x^3) instead of stopping, so it never has an edge.
    let screen = pos.xy * u.c.xy - vec2<f32>(0.0, u.e.x);
    let x = max(canvas_distance(screen), 0.0) / u.e.z;
    let halo = pow(1.0 + x * x * 0.2, -1.5);
    // (and it breathes a little along the edge, so it is not one even ring)
    let breathe = 0.88 + 0.12 * sin(dot(screen, vec2<f32>(0.0029, -0.0021)) - t * 1.3 + seed * 2.0);
    let g = (0.4 * exp(-1.1 * x * x) + 0.6 * halo) * breathe * u.glow.y;
    let k = u.glow.x;
    let lift = mix(0.05, 0.12, smoothstep(0.08, 0.45, lab.x));
    let sink = mix(0.07, 0.2, smoothstep(0.5, 0.85, lab.x));
    lab.x = clamp(lab.x + g * mix(lift, -sink, k), 0.0, 1.0);
    // Its colour is not uniform: two theme hues slide along it, slowly.
    let gg = min(g, 1.0);
    let wob = 0.5 + 0.5 * sin(dot(screen, vec2<f32>(0.0042, 0.0031)) + t * 1.7 + seed);
    let hue = mix(u.glow.zw, u.e.yw, wob);
    lab = vec3<f32>(lab.x, mix(lab.yz * (1.0 - gg * mix(0.3, 0.05, k)), hue, gg * 0.45));
    // (No dither noise: the picture is half floats, so GSK's upscale interpolates exact values
    // and only the screen's own last rounding is left. Noise at 1/10 scale would be blotches.)
    return vec4<f32>(srgb(lab), 1.0);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    a: [f32; 4],
    b: [f32; 4],
    c: [f32; 4],
    m: [f32; 4],
    d: [f32; 4],
    glow: [f32; 4],
    e: [f32; 4],
    base: [f32; 4],
    pal: [[f32; 4]; BLOBS],
}

/// Where the canvas is on screen, for its glow.
pub(crate) struct Placement {
    /// Widget size (logical px).
    pub(crate) size: (f32, f32),
    /// Screen -> canvas: canvas = (m0 x + m2 y + t0, m1 x + m3 y + t1).
    pub(crate) to_canvas: ([f32; 4], [f32; 2]),
    /// Screen px per canvas px.
    pub(crate) zoom: f32,
    pub(crate) canvas: (f32, f32),
    /// Corner radius (screen px).
    pub(crate) radius: f32,
}

const IDLE: u8 = 0;
const WAITING: u8 = 1;
const MAPPED: u8 = 2;
const FAILED: u8 = 3;

struct Slot {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    serial: u64,
}

struct Gpu {
    ctx: Arc<GpuContext>,
    pipeline: wgpu::RenderPipeline,
    uniforms: wgpu::Buffer,
    bind: wgpu::BindGroup,
    /// The render target, its size and row pitch, and the readback ring for that size.
    target: Option<(wgpu::Texture, u32, u32, u32)>,
    slots: Vec<Slot>,
    serial: u64,
    /// Images shared with GTK (dmabufs), drawn for the frame that shows them. None: GTK cannot
    /// import half-float dmabufs here, and pictures are read back instead (a frame or more late).
    shared: Option<Shared>,
}

struct Shared {
    display: gdk::Display,
    targets: Vec<crate::gpu_canvas::Target>,
    fence: crate::gpu_canvas::FrameFence,
    tick: u64,
}

impl Gpu {
    fn new(ctx: Arc<GpuContext>) -> Option<Gpu> {
        let device = &ctx.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("inku backdrop"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku backdrop"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("inku backdrop"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inku backdrop"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &shader, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku backdrop"),
            size: std::mem::size_of::<Uniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku backdrop"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() }],
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            crate::log::warn(format!("living background off: {error}"));
            return None;
        }
        let shared = Shared::new(&ctx);
        Some(Gpu { ctx, pipeline, uniforms, bind, target: None, slots: Vec::new(), serial: 0, shared })
    }

    /// Draw the picture into a free shared image and hand it to GTK once the GPU has finished it
    /// (a few µs of GPU work: it only waits on what was queued before it). None on failure.
    fn render_shared(&mut self, w: u32, h: u32, uniforms: &Uniforms) -> Option<gdk::Texture> {
        use crate::gpu_canvas::{SharedFormat, acquire_target};
        let device = &self.ctx.device;
        let shared = self.shared.as_mut()?;
        shared.tick += 1;
        let index = acquire_target(&mut shared.targets, device, w, h, SharedFormat::RGBA16F, SHARED_IMAGES)?;
        let target = &mut shared.targets[index];
        self.ctx.queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(uniforms));
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku backdrop") });
        draw_pass(&mut encoder, &target.view, &self.pipeline, &self.bind);
        // GTK reads the image as soon as it has the texture: it must be finished (fenced on the
        // GPU, or waited for: `FrameFence`).
        shared.fence.submit(encoder.finish(), target).ok()?;
        target.hand_to_gtk(&shared.display, shared.tick).ok()
    }

    /// The newest finished picture (tightly packed RGBA half floats), if a new one landed. Never waits;
    /// older finished ones are dropped.
    fn collect(&mut self) -> Result<Option<(u32, u32, Vec<u8>)>, ()> {
        if self.slots.iter().any(|s| s.state.load(Ordering::Acquire) == WAITING) {
            let _ = self.ctx.device.poll(wgpu::PollType::Poll);
        }
        if self.slots.iter().any(|s| s.state.load(Ordering::Acquire) == FAILED) {
            return Err(());
        }
        let Some((_, w, h, row)) = self.target else { return Ok(None) };
        let newest = self.slots.iter().filter(|s| s.state.load(Ordering::Acquire) == MAPPED).max_by_key(|s| s.serial).map(|s| s.serial);
        let Some(newest) = newest else { return Ok(None) };
        let mut out = None;
        for s in self.slots.iter().filter(|s| s.state.load(Ordering::Acquire) == MAPPED) {
            if s.serial == newest {
                let mut px = Vec::with_capacity((w * h * TEXEL) as usize);
                let data = s.buffer.slice(..).get_mapped_range().map_err(|_| ())?;
                for y in 0..h as usize {
                    let start = y * row as usize;
                    px.extend_from_slice(&data[start..start + (w * TEXEL) as usize]);
                }
                drop(data);
                out = Some((w, h, px));
            }
            s.buffer.unmap();
            s.state.store(IDLE, Ordering::Release);
        }
        Ok(out)
    }

    /// Start one render + readback into a free slot. `yielding`: only if nothing is in flight.
    fn submit(&mut self, w: u32, h: u32, uniforms: &Uniforms, yielding: bool) {
        let in_flight = self.slots.iter().filter(|s| s.state.load(Ordering::Acquire) == WAITING).count();
        if in_flight >= if yielding { 1 } else { RING } {
            return;
        }
        let device = &self.ctx.device;
        if self.target.as_ref().map_or(true, |t| (t.1, t.2) != (w, h)) {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("inku backdrop"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let row = (w * TEXEL).next_multiple_of(256);
            self.target = Some((texture, w, h, row));
            // (Buffers of the old size still on their way are simply dropped.)
            self.slots = (0..RING)
                .map(|_| Slot {
                    buffer: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("inku backdrop readback"),
                        size: row as u64 * h as u64,
                        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                        mapped_at_creation: false,
                    }),
                    state: Arc::new(AtomicU8::new(IDLE)),
                    serial: 0,
                })
                .collect();
        }
        let Some(slot) = self.slots.iter_mut().find(|s| s.state.load(Ordering::Acquire) == IDLE) else { return };
        let (texture, _, _, row) = self.target.as_ref().expect("made above");
        self.ctx.queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(uniforms));
        let view = texture.create_view(&Default::default());
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku backdrop") });
        draw_pass(&mut encoder, &view, &self.pipeline, &self.bind);
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &slot.buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*row), rows_per_image: None } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.ctx.queue.submit(Some(encoder.finish()));
        self.serial += 1;
        slot.serial = self.serial;
        slot.state.store(WAITING, Ordering::Release);
        let state = slot.state.clone();
        slot.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| state.store(if r.is_ok() { MAPPED } else { FAILED }, Ordering::Release));
    }
}

impl Shared {
    /// Shared images, if GTK can import linear half-float dmabufs and the device can make them.
    fn new(ctx: &Arc<GpuContext>) -> Option<Shared> {
        let device = &ctx.device;
        use crate::gpu_canvas::{SharedFormat, create_target};
        if std::env::var_os("INKU_GPU_CANVAS").is_some_and(|v| v == "0") {
            return None;
        }
        // GDK may only be asked from GTK's own thread. (The app builds this there; a test on
        // another thread, with GTK started elsewhere, would get NULL dmabuf formats back.)
        if !gtk4::is_initialized_main_thread() {
            return None;
        }
        let display = gdk::Display::default()?;
        if !SharedFormat::RGBA16F.importable(&display) {
            crate::log::note("living background: GTK cannot import half-float dmabufs; reading pictures back");
            return None;
        }
        match create_target(device, 16, 16, SharedFormat::RGBA16F) {
            Ok(probe) => Some(Shared { display, targets: vec![probe], fence: crate::gpu_canvas::FrameFence::new(ctx.clone()), tick: 0 }),
            Err(e) => {
                crate::log::note(format!("living background: no shared images ({e}); reading pictures back"));
                None
            }
        }
    }
}

/// The background's one render pass into `view`.
fn draw_pass(encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView, pipeline: &wgpu::RenderPipeline, bind: &wgpu::BindGroup) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("inku backdrop"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind, &[]);
    pass.draw(0..3, 0..1);
}

/// The background's state, owned by the canvas.
pub(crate) struct Backdrop {
    gpu: Option<Gpu>,
    /// The GPU path failed for good: stay flat.
    broken: bool,
    shown: Option<gdk::Texture>,
    /// Animation clock (seconds); it only runs while the background is drawn.
    clock: f64,
    last_us: i64,
    /// Per-blob colours and the base colour: wanted (from the drawing) and shown, in OKLab.
    goal: [[f32; 3]; BLOBS + 1],
    cur: [[f32; 3]; BLOBS + 1],
    stamp: u64,
    palette_us: i64,
    /// The per-drawing layout phase: wanted and shown (it glides).
    seed_goal: f32,
    seed: f32,
    /// 0 = white glow (dark background) .. 1 = dark shadow (light background), gliding.
    light: f32,
    light_goal: bool,
    /// 0 = the drawing has an accent .. 1 = colourless (then faint hues drift in and out), gliding.
    colourless: f32,
    colourless_goal: bool,
    /// 0 = canvas big on screen .. 1 = zoomed far out (the background dims and calms), gliding.
    dim: f32,
    /// How fast `dim` moves (per second): it follows the zoom as a damped spring.
    dim_speed: f32,
    /// `dim` and the zoomed-out glow boost as the *picture* gets them, gliding slowly (see `step`).
    calm: f32,
    small: f32,
    /// The way-back light's colours (see `hint_colours`).
    hint: ([f32; 3], [f32; 3], f32, f32),
}

impl Backdrop {
    pub(crate) fn new() -> Self {
        let lab = DEFAULT_PALETTE.map(|c| oklab([(c >> 16) as u8, (c >> 8) as u8, c as u8]));
        let goal = blob_colours(&Palette { colours: lab, weights: [0.2; 5] });
        Backdrop {
            gpu: None,
            broken: false,
            shown: None,
            clock: 0.0,
            last_us: 0,
            goal,
            cur: goal,
            stamp: 0,
            palette_us: 0,
            seed_goal: 0.0,
            seed: 0.0,
            light: 0.0,
            light_goal: false,
            colourless: 0.0,
            colourless_goal: false,
            dim: 0.0,
            dim_speed: 0.0,
            calm: 0.0,
            small: 0.0,
            hint: ([0.86, 0.91, 1.0], [0.2, 0.55, 1.0], 0.0, 0.3),
        }
    }

    /// Is it on (the canvas then redraws every frame while the window is active)?
    pub(crate) fn running(&self) -> bool {
        !self.broken && crate::settings::living_backdrop()
    }

    /// Called once per canvas frame, `now_us` being the frame clock's time. `busy`: a stroke or
    /// another gesture is running (the background then yields to it).
    pub(crate) fn step(&mut self, now_us: i64, place: &Placement, busy: bool, doc: &LayerStack) {
        if !self.running() {
            self.shown = None;
            return;
        }
        if now_us == self.last_us {
            return; // (another snapshot of the same frame)
        }
        let dt = if self.last_us == 0 { 0.0 } else { ((now_us - self.last_us) as f64 / 1e6).clamp(0.0, 0.1) as f32 };
        self.last_us = now_us;

        if self.gpu.is_none() {
            let Some(ctx) = crate::gpu::shared_context() else { return }; // (not ready yet)
            self.gpu = Gpu::new(ctx);
            if self.gpu.is_none() {
                self.broken = true;
                return;
            }
        }
        if !busy && now_us - self.palette_us >= PALETTE_US {
            self.palette_us = now_us;
            let stamp = doc.composite_stamp();
            if stamp != self.stamp {
                self.stamp = stamp;
                if let Some(p) = palette_of(doc) {
                    self.goal = blob_colours(&p);
                    self.colourless_goal = accent_of(&p).is_none();
                }
                self.seed_goal = (unit(doc.document_id() as f64 * 0.618) * 12.566) as f32;
            }
        }

        self.clock += dt as f64;
        let sec = self.clock;
        let glide = |tau: f32| 1.0 - (-dt / tau).exp();
        self.seed += (self.seed_goal - self.seed) * glide(1.5);
        let seed = self.seed as f64;
        // Each look parameter wanders slowly inside its range, on its own pace (50-170 s).
        let wander = |k: f64, lo: f32, hi: f32| {
            let (a, b) = (unit(k * 1.37), unit(k * 2.71));
            let v = ((sec * std::f64::consts::TAU / (50.0 + 60.0 * a) + unit(k * 3.1) * 6.283 + seed * 0.9).sin()
                + (sec * std::f64::consts::TAU / (80.0 + 90.0 * b) + unit(k * 4.9) * 6.283 + seed * 1.3).sin())
                / 4.0
                + 0.5;
            lo + (hi - lo) * v as f32
        };
        let g = glide(wander(5.0, 3.0, 6.0));
        for (c, goal) in self.cur.iter_mut().zip(&self.goal) {
            for j in 0..3 {
                c[j] += (goal[j] - c[j]) * g;
            }
        }
        // A colourless drawing stays mostly neutral: now and then a few blobs take a faint colour
        // (each on its own slow breath), all close to one slowly turning theme hue, and a touch
        // lighter than the neutral ones so they read even on near-black.
        self.colourless += ((self.colourless_goal as u8 as f32) - self.colourless) * glide(2.0);
        let mut shown = self.cur;
        if self.colourless > 1e-3 {
            use std::f64::consts::TAU;
            let theme = seed * 1.7 + sec * TAU / 300.0 + 0.8 * (sec * TAU / 170.0).sin();
            for (i, c) in shown.iter_mut().enumerate() {
                let f = i as f64 + 1.0;
                let hue = theme + (unit(f * 3.7) - 0.5) * 0.7 + 0.15 * (sec * TAU / (60.0 + 50.0 * unit(f * 2.3))).sin();
                let breath = 0.5 + 0.5 * (sec * TAU / (35.0 + 40.0 * unit(f * 5.3)) + unit(f * 1.9) * TAU).sin();
                // On only near the top of its breath: a few blobs at a time, the base never.
                let on = if i == BLOBS { 0.0 } else { smoothstep(0.6, 0.95, breath as f32) };
                let amp = 0.006 + 0.04 * on;
                let (a, b) = (hue.cos() as f32 * amp, hue.sin() as f32 * amp);
                c[0] += 0.05 * on * self.colourless;
                c[1] += (a - c[1]) * self.colourless;
                c[2] += (b - c[2]) * self.colourless;
            }
        }
        // Zoomed far out the canvas is small: the background dims and quietens, so it is easy
        // to find (gliding, so a zoom never makes it jump).
        let zoom = place.zoom.max(1e-6);
        let span = (place.canvas.0 * zoom / place.size.0.max(1.0)).max(place.canvas.1 * zoom / place.size.1.max(1.0));
        // `dim` is laid over the picture every frame (`append`), so it must be smooth frame to frame:
        // a critically damped spring (no kink when the zoom turns around), stepped by the real
        // frame time like everything else on screen.
        {
            let goal = 1.0 - smoothstep(0.04, 0.22, span);
            let (omega, step) = (1.0 / 0.18, dt);
            let x = self.dim - goal;
            let e = (-omega * step).exp();
            let t = (self.dim_speed + omega * x) * step;
            self.dim = (goal + (x + t) * e).clamp(0.0, 1.0);
            self.dim_speed = (self.dim_speed - omega * t) * e;
        }
        // Whatever the zoom changes *inside* the picture (calmer lighting, the glow's boost): drawn
        // for this frame with shared images, it simply follows. Read back, the picture arrives a
        // frame or more late and unevenly while the GPU is busy, so a fast change in it shows as
        // steps in its brightness: then it goes in slowly.
        let lagging = self.gpu.as_ref().is_some_and(|g| g.shared.is_none());
        let small_goal = 1.0 - smoothstep(0.06, 0.4, span);
        if lagging {
            self.calm += (self.dim - self.calm) * glide(1.2);
            self.small += (small_goal - self.small) * glide(1.2);
        } else {
            (self.calm, self.small) = (self.dim, small_goal);
        }
        let (dim, calm) = (self.dim, self.calm);
        // (The shader gets the colours undimmed: `append` dims the picture per frame. The dimmed
        // ones still decide the glow/shadow choice and the way-back light, as before.)
        let undimmed = shown;
        for c in shown.iter_mut() {
            let chroma = 1.0 - 0.3 * dim;
            *c = [0.04 + (c[0] - 0.04) * (1.0 - 0.35 * dim), c[1] * chroma, c[2] * chroma];
        }
        // Contrast rule, with hysteresis: a white glow on dark backgrounds, a dark shadow on light.
        let mean_l = shown[..BLOBS].iter().map(|c| c[0]).sum::<f32>() / BLOBS as f32;
        let l = mean_l * 0.85;
        self.light_goal = if self.light_goal { l > 0.52 } else { l > 0.62 };
        self.light += ((self.light_goal as u8 as f32) - self.light) * glide(0.4);

        let (w, h) = (((place.size.0 as f64 / DIV).ceil() as u32).clamp(2, MAX_SIDE), ((place.size.1 as f64 / DIV).ceil() as u32).clamp(2, MAX_SIDE));
        let k = self.light;
        let lab = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
        // Two theme hues for the lights, sliding slowly through the blobs' colours.
        let hue_at = |phase: f64| {
            let i = phase.rem_euclid(BLOBS as f64);
            let (a, t) = (i.floor() as usize, (i.fract() as f32).powi(2) * (3.0 - 2.0 * i.fract() as f32));
            let (p, q) = (shown[a], shown[(a + 1) % BLOBS]);
            let (x, y) = (p[1] + (q[1] - p[1]) * t, p[2] + (q[2] - p[2]) * t);
            let c = x.hypot(y);
            let cap = c.min(0.07) / c.max(1e-4);
            [x * cap, y * cap]
        };
        let (hue_a, hue_b) = (hue_at(sec / 23.0 + seed), hue_at(sec / 31.0 + seed + 3.5));
        // The way-back light (window edge): pale tints of them as a light, deep shades as a shadow.
        let tone = |light: f32, dark: f32, h: [f32; 2], cl: f32, cd: f32| {
            let lab = [light + (dark - light) * k, h[0] * (cl + (cd - cl) * k), h[1] * (cl + (cd - cl) * k)];
            srgb_of(lab)
        };
        self.hint = (tone(0.93, 0.13, hue_a, 0.6, 0.7), tone(0.8, 0.22, hue_b, 1.2, 0.9), k, mean_l);
        // Zoomed out, the canvas is a small thing to find: its glow grows wider and a bit
        // stronger as it shrinks on screen.
        let small = self.small;
        let mut u = Uniforms {
            a: [w as f32, h as f32, (sec * 0.3) as f32, self.seed],
            b: [
                wander(1.0, 0.55, 0.85),
                wander(2.0, 0.5, 1.6) * (1.0 - 0.5 * calm),
                wander(3.0, 0.15, 0.85) * (1.0 - 0.4 * calm),
                wander(4.0, 0.2, 1.15) * (1.0 - 0.6 * calm),
            ],
            c: [place.size.0 / w as f32, place.size.1 / h as f32, zoom, place.radius / zoom],
            m: place.to_canvas.0,
            d: [place.to_canvas.1[0], place.to_canvas.1[1], place.canvas.0 * 0.5, place.canvas.1 * 0.5],
            // (Boosted against the dimming laid over the picture, so the glow keeps its strength.)
            glow: [k, (1.0 + 0.3 * small) / (1.0 - 0.35 * calm), hue_a[0], hue_a[1]],
            e: [8.0 * k, hue_b[0], (28.0 + 4.0 * k) * (1.0 + 0.6 * small), hue_b[1]],
            base: lab(undimmed[BLOBS]),
            pal: [[0.0; 4]; BLOBS],
        };
        for (p, c) in u.pal.iter_mut().zip(&undimmed) {
            *p = lab(*c);
        }
        let gpu = self.gpu.as_mut().expect("made above");
        if gpu.shared.is_some() {
            // Drawn for this very frame, into an image GTK shows as it is: no readback, no lag.
            match gpu.render_shared(w, h, &u) {
                Some(tex) => {
                    self.shown = Some(tex);
                    return;
                }
                None => {
                    crate::log::warn("living background: shared image failed; reading pictures back from now on");
                    gpu.shared = None;
                }
            }
        }
        match gpu.collect() {
            Ok(Some((w, h, px))) => {
                let bytes = glib::Bytes::from(&px[..]);
                let tex = gdk::MemoryTexture::new(w as i32, h as i32, gdk::MemoryFormat::R16g16b16a16Float, &bytes, (w * TEXEL) as usize);
                self.shown = Some(tex.upcast());
            }
            Ok(None) => {}
            Err(()) => {
                crate::log::warn("living background readback failed; flat backdrop from now on");
                self.broken = true;
                self.gpu = None;
                self.shown = None;
                return;
            }
        }
        gpu.submit(w, h, &u, busy);
    }

    /// The way-back light's colours, themed on the background: (at the source, further out) as
    /// sRGB 0..1, 0 = a light .. 1 = a shadow, and the background's mean lightness (OKLab).
    /// None while the background is off.
    pub(crate) fn hint_colours(&self) -> Option<([f32; 3], [f32; 3], f32, f32)> {
        (self.running() && self.shown.is_some()).then_some(self.hint)
    }

    /// The picture to stretch over the whole widget (linear filter), if the background is on.
    pub(crate) fn texture(&self) -> Option<&gdk::Texture> {
        self.shown.as_ref()
    }

    /// Zoomed far out, the background dims and loses some colour: applied here, over the
    /// picture, every frame, and not baked into it. The picture arrives a frame or two late and
    /// not at an even pace while the GPU is busy (a zoom), so a fade baked into it stuttered.
    /// It mirrors what was done in OKLab: L towards ~0 by 35%, chroma down 30% (sRGB-encoded
    /// values go as about L^1.36). GSK's layout: row i says where input channel i goes.
    fn dim_matrix(&self) -> [f32; 16] {
        const W: [f32; 3] = [0.299, 0.587, 0.114];
        let (f, k) = (dim_gain(self.dim), 0.3 * self.dim);
        let mut m = [0.0f32; 16];
        for i in 0..3 {
            for j in 0..3 {
                let identity = if i == j { 1.0 } else { 0.0 };
                m[i * 4 + j] = f * (identity + (W[i] - identity) * k);
            }
        }
        m[15] = 1.0;
        m
    }

    /// Draws the background over `rect` (dimmed as the zoom asks); false if it is off.
    pub(crate) fn append(&self, snap: &gtk4::Snapshot, rect: &gtk4::graphene::Rect) -> bool {
        let Some(tex) = self.texture() else { return false };
        let dimmed = self.dim > 1e-4;
        if dimmed {
            snap.push_color_matrix(&gtk4::graphene::Matrix::from_float(self.dim_matrix()), &gtk4::graphene::Vec4::zero());
        }
        snap.append_scaled_texture(tex, gtk4::gsk::ScalingFilter::Linear, rect);
        if dimmed {
            snap.pop();
        }
        true
    }
}

/// What the zoomed-out dimming multiplies sRGB-encoded values by (see `dim_matrix`).
fn dim_gain(dim: f32) -> f32 {
    (1.0 - 0.35 * dim).powf(1.36)
}

/// IEEE half -> f32 (the readback's texels).
#[cfg(test)]
fn f16_to_f32(h: u16) -> f32 {
    let (sign, exp, man) = ((h >> 15) as u32, ((h >> 10) & 0x1f) as u32, (h & 0x3ff) as u32);
    let bits = match exp {
        0 if man == 0 => sign << 31,
        0 => {
            // Subnormal: renormalise.
            let shift = man.leading_zeros() - 21;
            (sign << 31) | ((113 - shift) << 23) | (((man << shift) & 0x3ff) << 13)
        }
        31 => (sign << 31) | (0xff << 23) | (man << 13),
        _ => (sign << 31) | ((exp + 112) << 23) | (man << 13),
    };
    f32::from_bits(bits)
}

/// A repeatable 0..1 value for `x`.
fn smoothstep(lo: f32, hi: f32, x: f32) -> f32 {
    let t = ((x - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn unit(x: f64) -> f64 {
    let mut h = (x * 1e4) as i64 as u64;
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn lin(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

fn unlin(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
}

fn oklab(rgb: [u8; 3]) -> [f32; 3] {
    let [r, g, b] = rgb.map(|c| lin(c as f32 / 255.0));
    let l = (0.412_221_47 * r + 0.536_332_55 * g + 0.051_445_99 * b).cbrt();
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
    let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// OKLab -> linear sRGB (may be out of 0..1).
fn linear_of([l, a, b]: [f32; 3]) -> [f32; 3] {
    let l_ = (l + 0.396_337_78 * a + 0.215_803_76 * b).powi(3);
    let m_ = (l - 0.105_561_346 * a - 0.063_854_17 * b).powi(3);
    let s_ = (l - 0.089_484_18 * a - 1.291_485_5 * b).powi(3);
    [
        4.076_741_7 * l_ - 3.307_711_6 * m_ + 0.230_969_94 * s_,
        -1.268_438 * l_ + 2.609_757_4 * m_ - 0.341_319_38 * s_,
        -0.004_196_086_3 * l_ - 0.703_418_6 * m_ + 1.707_614_7 * s_,
    ]
}

/// OKLab -> sRGB-encoded 0..1 (clamped).
fn srgb_of(lab: [f32; 3]) -> [f32; 3] {
    linear_of(lab).map(unlin)
}

/// The drawing's main colours (OKLab) and the share of the canvas each covers.
struct Palette {
    colours: [[f32; 3]; 5],
    weights: [f32; 5],
}

/// None while there is (almost) nothing painted.
fn palette_of(doc: &LayerStack) -> Option<Palette> {
    let (cw, ch) = (doc.width().max(1) as f64, doc.height().max(1) as f64);
    let n = SAMPLE as f64;
    let px = doc.sample_area(SAMPLE, SAMPLE, 1, move |x, y| ((x + 0.5) * cw / n, (y + 0.5) * ch / n));
    palette_from_rgba(&px)
}

/// A small k-means in OKLab over premultiplied RGBA8 pixels; near-duplicate clusters merged.
fn palette_from_rgba(px: &[u8]) -> Option<Palette> {
    let points: Vec<[f32; 3]> = px
        .chunks_exact(4)
        .filter(|p| p[3] >= 64)
        .map(|p| {
            let un = |c: u8| ((c as u32 * 255 + p[3] as u32 / 2) / p[3] as u32).min(255) as u8;
            oklab([un(p[0]), un(p[1]), un(p[2])])
        })
        .collect();
    if points.len() < 8 {
        return None;
    }
    let d2 = |a: &[f32; 3], b: &[f32; 3]| (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>();
    // Seeds: the first point, then each time the point farthest from every seed so far, so a
    // small accent colour gets its own cluster instead of being averaged away.
    let mut centres = [points[0]; 5];
    for k in 1..5 {
        let far = points.iter().max_by(|a, b| {
            let da = centres[..k].iter().map(|c| d2(a, c)).fold(f32::MAX, f32::min);
            let db = centres[..k].iter().map(|c| d2(b, c)).fold(f32::MAX, f32::min);
            da.total_cmp(&db)
        });
        centres[k] = *far.expect("not empty");
    }
    let mut counts = [0.0f32; 5];
    for _ in 0..8 {
        let mut sum = [[0.0f32; 3]; 5];
        counts = [0.0; 5];
        for p in &points {
            let k = (0..5).min_by(|&i, &j| d2(p, &centres[i]).total_cmp(&d2(p, &centres[j]))).expect("five");
            for i in 0..3 {
                sum[k][i] += p[i];
            }
            counts[k] += 1.0;
        }
        for k in 0..5 {
            if counts[k] > 0.0 {
                centres[k] = sum[k].map(|s| s / counts[k]);
            }
        }
    }
    // Clusters of (nearly) one colour count as one.
    for i in 0..5 {
        for j in i + 1..5 {
            if counts[i] > 0.0 && counts[j] > 0.0 && d2(&centres[i], &centres[j]) < 0.03 * 0.03 {
                let (a, b) = if counts[i] >= counts[j] { (i, j) } else { (j, i) };
                counts[a] += counts[b];
                counts[b] = 0.0;
            }
        }
    }
    let total = counts.iter().sum::<f32>();
    Some(Palette { colours: centres, weights: counts.map(|c| c / total) })
}

/// The accent hue: the most colourful colour that covers a noticeable share (None: colourless).
fn accent_of(p: &Palette) -> Option<(f32, f32)> {
    (0..5)
        .filter(|&i| p.weights[i] >= 0.02)
        .map(|i| (p.colours[i][1], p.colours[i][2]))
        .max_by(|a, b| a.0.hypot(a.1).total_cmp(&b.0.hypot(b.1)))
        .filter(|(a, b)| a.hypot(*b) > 0.03)
}

/// Each blob's colour, plus the base colour (last), from the palette, all in OKLab:
/// * blobs per colour follow its coverage, softened (share^0.6) so a small accent still shows;
/// * `harmonise` keeps every colour pleasant (see there).
fn blob_colours(p: &Palette) -> [[f32; 3]; BLOBS + 1] {
    let mean_l: f32 = (0..5).map(|i| p.colours[i][0] * p.weights[i]).sum();
    // A drawing without an accent gets a cool slate here (`step` then lets colours drift in).
    let accent = accent_of(p).unwrap_or((-0.01, -0.03));
    let fix = |c| harmonise(c, mean_l, accent);
    let mut order: Vec<usize> = (0..5).filter(|&i| p.weights[i] > 0.0).collect();
    order.sort_by(|&a, &b| p.weights[b].total_cmp(&p.weights[a]));
    // (A vivid colour also counts a little more: a drawing's bright colours are what make
    // the background interesting.)
    let soft: Vec<f32> = order.iter().map(|&i| p.weights[i].powf(0.6) * (1.0 + 2.0 * p.colours[i][1].hypot(p.colours[i][2]))).collect();
    let total: f32 = soft.iter().sum();
    let mut out = [[0.0; 3]; BLOBS + 1];
    for (blob, colour) in out[..BLOBS].iter_mut().enumerate() {
        let q = (blob as f32 + 0.5) / BLOBS as f32 * total;
        let mut cum = 0.0;
        let pick = order.iter().zip(&soft).find(|(_, w)| {
            cum += **w;
            cum >= q
        });
        *colour = fix(p.colours[*pick.map_or(order.last().expect("one colour at least"), |(i, _)| i)]);
    }
    let mut base = [0.0; 3];
    for i in 0..5 {
        for j in 0..3 {
            base[j] += p.colours[i][j] * p.weights[i];
        }
    }
    // The base (what shows between blobs) is a deeper, quieter version of the mean (on dark
    // drawings it stays a touch above black, so the valleys keep some depth).
    let base = fix(base);
    out[BLOBS] = [base[0] * 0.62 + 0.012, base[1] * 0.7, base[2] * 0.7];
    out
}

/// Colour rules that keep the background good-looking whatever the drawing:
/// * a light drawing pushes the lightness down (the canvas stands out); a dark one does not push
///   it up, so a dark drawing gets a dark background (the glow finds the canvas). Then dark
///   tones are compressed above `L_FLOOR` rather than clipped (never flat black) and the top is
///   capped (never glaring white);
/// * greys pick up a breath of the accent hue (an analogous, unified scheme instead of flat grey);
/// * chroma capped, higher for vivid sources (colour, but no neon glare), and out-of-gamut
///   colours brought in by lowering chroma only, so the hue never shifts.
fn harmonise([l, a, b]: [f32; 3], canvas_l: f32, (ha, hb): (f32, f32)) -> [f32; 3] {
    let l = l + ((1.0 - canvas_l) - l) * CONTRAST_PULL * smoothstep(0.25, 0.6, canvas_l);
    const KNEE: f32 = 0.45;
    let l = if l < KNEE { L_FLOOR + (KNEE - L_FLOOR) * (l.max(0.0) / KNEE).powf(1.8) } else { l.min(L_CAP) };
    let mut c = a.hypot(b);
    let (mut da, mut db) = if c > 1e-4 { (a / c, b / c) } else { (0.0, 0.0) };
    const GREY: f32 = 0.04;
    if c < GREY {
        let hc = ha.hypot(hb).max(1e-4);
        let t = 1.0 - c / GREY; // how grey it is
        let (ma, mb) = (da * c + ha / hc * 0.035 * t, db * c + hb / hc * 0.035 * t);
        c = ma.hypot(mb);
        (da, db) = if c > 1e-4 { (ma / c, mb / c) } else { (0.0, 0.0) };
    }
    // A vivid source keeps much of its colour (up to 0.22); a calm one stays calm.
    c = c.min(0.17 + 0.05 * smoothstep(0.15, 0.25, c));
    let in_gamut = |c: f32| linear_of([l, da * c, db * c]).iter().all(|v| (-1e-3..=1.0 + 1e-3).contains(v));
    if !in_gamut(c) {
        let (mut lo, mut hi) = (0.0, c);
        for _ in 0..12 {
            let mid = (lo + hi) * 0.5;
            if in_gamut(mid) { lo = mid } else { hi = mid }
        }
        c = lo;
    }
    [l, da * c, db * c]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves_decode() {
        for (h, f) in [(0x0000u16, 0.0f32), (0x3c00, 1.0), (0x3800, 0.5), (0xc000, -2.0), (0x0001, 5.960_464_5e-8), (0x03ff, 6.097_555e-5), (0x3555, 0.333_251_95)] {
            assert_eq!(f16_to_f32(h), f, "{h:#06x}");
        }
    }

    #[test]
    fn oklab_round_trips() {
        for c in [[255u8, 94, 91], [0, 229, 255], [26, 26, 46], [255, 255, 255]] {
            let back = srgb_of(oklab(c));
            for i in 0..3 {
                assert!((back[i] * 255.0 - c[i] as f32).abs() < 1.0, "{c:?} -> {back:?}");
            }
        }
    }

    /// The shader builds and renders come back through the async readback, in colour.
    #[test]
    fn renders_and_reads_back() {
        crate::gpu::initialize_async();
        let started = std::time::Instant::now();
        while !crate::gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let Some(ctx) = crate::gpu::shared_context() else {
            eprintln!("no GPU: skipping");
            return;
        };
        let mut gpu = Gpu::new(ctx).expect("pipeline builds");
        let red = oklab([255, 94, 91]);
        let mut u: Uniforms = bytemuck::Zeroable::zeroed();
        u.a = [32.0, 18.0, 3.0, 1.0];
        u.b = [0.55, 1.0, 0.5, 0.5];
        u.c = [1.0, 1.0, 1.0, 0.0];
        u.m = [1.0, 0.0, 0.0, 1.0];
        u.e = [0.0, 0.0, 1.0, 0.0];
        u.base = [red[0] * 0.6, red[1] * 0.6, red[2] * 0.6, 1.0];
        u.pal = [[red[0], red[1], red[2], 1.0]; BLOBS];
        for _ in 0..RING + 1 {
            gpu.submit(32, 18, &u, false); // (the ring is full after RING: the last is skipped)
        }
        let px = loop {
            if let Some((w, h, px)) = gpu.collect().expect("no readback failure") {
                assert_eq!((w, h, px.len()), (32, 18, 32 * 18 * TEXEL as usize));
                break px;
            }
            assert!(started.elapsed().as_secs() < 30, "readback never landed");
            std::thread::sleep(std::time::Duration::from_millis(2));
        };
        let ch = |p: &[u8], c: usize| (f16_to_f32(u16::from_le_bytes([p[2 * c], p[2 * c + 1]])) * 255.0) as u64;
        let (r, g) = px.chunks_exact(8).fold((0u64, 0u64), |(r, g), p| (r + ch(p, 0), g + ch(p, 1)));
        assert!(r > g * 3 / 2, "a red palette paints red: r {r} g {g}");
    }

    fn paper_with_red(red_every: usize) -> Vec<u8> {
        let mut px = Vec::new();
        for i in 0..1000 {
            px.extend_from_slice(if i % red_every == 0 { &[220, 30, 40, 255] } else { &[250, 250, 250, 255] });
        }
        px
    }

    #[test]
    fn blobs_follow_coverage_yet_keep_an_accent() {
        let red = oklab([220, 30, 40]);
        let is_red = |c: &[f32; 3]| c[1] > 0.1; // (lightness is pulled, the hue is not)
        // 10% red on white paper: most blobs paper, at least one red.
        let blobs = blob_colours(&palette_from_rgba(&paper_with_red(10)).expect("painted"));
        let reds = blobs[..BLOBS].iter().filter(|c| is_red(c)).count();
        assert!((1..=3).contains(&reds), "{reds} red blobs of {BLOBS}");
        assert!(red[1] > 0.1);
        // Half red: about half the blobs.
        let blobs = blob_colours(&palette_from_rgba(&paper_with_red(2)).expect("painted"));
        let reds = blobs[..BLOBS].iter().filter(|c| is_red(c)).count();
        assert!((3..=5).contains(&reds), "{reds} red blobs of {BLOBS}");
        // White paper makes a darker background than the paper itself.
        assert!(blobs.iter().all(|c| c[0] < 0.9));
        assert!(palette_from_rgba(&[0; 400 * 4]).is_none()); // nothing painted
    }

    #[test]
    fn dark_drawings_get_a_dark_background() {
        let black: Vec<u8> = [10u8, 10, 12, 255].repeat(1000);
        let blobs = blob_colours(&palette_from_rgba(&black).expect("painted"));
        assert!(blobs[..BLOBS].iter().all(|c| c[0] < 0.2), "{blobs:?}");
        assert!(blobs[BLOBS][0] > 0.05, "never flat black: {:?}", blobs[BLOBS]);
    }

    #[test]
    fn harmonised_colours_are_calm_in_gamut_and_tinted() {
        let accent = (0.15, 0.06); // a red
        for c in [[255u8, 0, 0], [0, 255, 0], [0, 0, 255], [255, 0, 255], [255, 255, 255], [0, 0, 0], [128, 128, 128]] {
            for canvas_l in [0.0, 0.5, 1.0] {
                let h = harmonise(oklab(c), canvas_l, accent);
                assert!((L_FLOOR..=L_CAP).contains(&h[0]), "{c:?}: L {}", h[0]);
                assert!(h[1].hypot(h[2]) <= 0.22 + 1e-4, "{c:?}: chroma");
                assert!(linear_of(h).iter().all(|v| (-2e-3..=1.002).contains(v)), "{c:?} out of gamut: {h:?}");
            }
        }
        // Pure grey takes the accent's hue, faintly.
        let g = harmonise(oklab([128, 128, 128]), 0.5, accent);
        let c = g[1].hypot(g[2]);
        assert!(c > 0.02 && c < 0.05 && g[1] > 0.0, "{g:?}");
        // A saturated colour keeps its hue while its chroma is capped.
        let blue = oklab([0, 0, 255]);
        let h = harmonise(blue, 0.5, accent);
        let angle = |c: [f32; 3]| c[2].atan2(c[1]);
        assert!((angle(h) - angle(blue)).abs() < 1e-3);
    }
}
