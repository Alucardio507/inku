//! The living background behind the canvas: soft blobs in the drawing's own colours, slowly
//! drifting, as light or dark as the drawing is. Next to the canvas they take the colours of the
//! drawing's own edges, so it seems to go on past them; a light shadow (a soft glow where it is
//! dark) keeps the border visible. Ported from `inkubackgroundlab.html`. Settings > "Living background".
//!
//! Kept cheap and out of the way on purpose:
//! * Rendered by wgpu at 1/2 of the screen's pixels (fine enough for the border's shadow), glow included (any view,
//!   rolled ones too). GSK's linear upscale is the blur: there is no blur pass.
//! * One picture per displayed frame, made for that frame's time, in a half-float image shared
//!   with GTK (a dmabuf, as the GPU canvas does). A submit and its fence cost far more CPU than
//!   the drawing, so there are few: while the view holds still the next `AHEAD` frames are drawn
//!   in one go, and the commands go with the canvas's own fenced frame when there is one
//!   (`gpu_canvas::ride_along`; `flush` sends them otherwise). Whatever is the same for every
//!   pixel (the blobs' paths, the warp's phases) is worked out once per frame here, not in the
//!   shader. Where GTK cannot import that,
//!   pictures are read back through a small ring of buffers instead (a frame or more late;
//!   during a gesture at most one in flight). The drawing is not sampled during a gesture.
//! * The pointer stirs what is under it (`wake`); music shapes it (`sound`), drawn a pixel for a pixel then, in
//!   two passes (`passes`).
//! * The palette is a coverage-weighted k-means over a 32 x 32 sample of the drawing, redone at
//!   most once a second while idle and only when the picture changed. Everything glides (colours
//!   in OKLab, the per-drawing layout as a continuous phase), so switching files never jumps.
//! * No GPU, a failed pipeline or the setting off: `texture()` is None and the canvas draws its
//!   old flat backdrop. Removing this feature = deleting this folder and its few call sites.
//! * It can move to what the computer plays (`sound`). Then nothing can be drawn ahead.

mod fluid;
mod lens;
mod passes;
mod sound;
pub mod stage;
pub mod tune;
mod wake;

use inku_doc::LayerStack;
use inku_gpu::GpuContext;
use std::collections::VecDeque;
use gtk4::prelude::*;
use gtk4::{gdk, glib};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};
use self::passes::Passes;
use self::sound::{Ear, Pulse};
use self::stage::Stage;
use self::wake::Wake;
use inku_audio::Sound;

/// The screen's own pixels per background pixel (coarser, and the border's shadow shows its pixels).
const DIV: f64 = 2.0;
/// The same while it moves to sound: that has fine lines and edges, which only a pixel for a pixel shows sharp.
const FINE_DIV: f64 = 1.0;
const MAX_SIDE: u32 = 1920;
const FINE_MAX_SIDE: u32 = 3840;
/// Shared images kept (GTK holds a few recent frames, a released one rests a while before it is
/// drawn into again, and up to `AHEAD` wait their turn).
const SHARED_IMAGES: usize = 24;
/// Frames drawn in one go while the view holds still (see `Backdrop::step`).
const AHEAD: usize = 6;
/// Frame gaps looked at for the display's rhythm (see `Backdrop::interval_us`).
const GAPS: usize = 8;
/// Frames the view must hold still before frames are drawn ahead.
const STILL_FRAMES: u32 = 3;
/// Bytes between two frames' uniforms in the uniform buffer (a multiple of every device's
/// dynamic offset alignment, which is at most 256).
const STRIDE: u64 = 61440;
const _: () = assert!(std::mem::size_of::<Uniforms>() as u64 <= STRIDE);
/// Readbacks kept in flight at most (1 during a gesture).
const RING: usize = 3;
/// The palette is looked at again at most this often.
const PALETTE_US: i64 = 1_000_000;
const SAMPLE: usize = 32;
/// The picture's format: half floats, so neither it nor GSK's upscale of it bands or needs
/// dither noise (8 bits at a fraction of the scale band in the dark, and noise there shows as blotches).
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes per texel of `FORMAT`.
const TEXEL: u32 = 8;
/// Blobs in the shader (keep in step with `array<vec4<f32>, 8>` and the loop there).
const BLOBS: usize = 8;
/// Places around the canvas's border whose colours go on into the background: 5 a side, corners
/// shared, clockwise from the top left (keep in step with the shader's `array<vec4<f32>, 16>`).
const EDGES: usize = 16;
/// The darkest a blob gets (OKLab L): dark, yet light enough that its colour shows.
const L_FLOOR: f32 = 0.09;
/// The lightest a blob gets (OKLab L): nearly paper white.
const L_CAP: f32 = 0.985;
/// Shown while the drawing has no colour yet (the lab's "Dark ink").
const DEFAULT_PALETTE: [u32; 5] = [0x1a1a2e, 0x16213e, 0x0f3460, 0x2b2d42, 0x3d1e6d];

/// (After `tune::wgsl`.)
const SHADER: &str = concat!(include_str!("backdrop.wgsl"), include_str!("wake.wgsl"), include_str!("sound/print.wgsl"), include_str!("sound/sound.wgsl"), include_str!("sound/ripples.wgsl"),
    include_str!("sound/scope.wgsl"), include_str!("sound/notes.wgsl"), include_str!("sound/scenes.wgsl"), include_str!("sound/fluid.wgsl"), include_str!("sound/living.wgsl"), include_str!("sound/lens.wgsl"));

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
    blob: [[f32; 4]; BLOBS],
    warp: [[f32; 4]; 2],
    edge: [[f32; 4]; EDGES],
    wake: [[f32; 4]; wake::DRAWN],
    was: [f32; 4],
    was_m: [f32; 4],
    sound: sound::Heard,
}

/// Where the canvas is on screen, for its glow.
pub struct Placement {
    /// Widget size (logical px).
    pub size: (f32, f32),
    /// The screen's own pixels per logical one.
    pub scale: f64,
    /// Screen -> canvas: canvas = (m0 x + m2 y + t0, m1 x + m3 y + t1).
    pub to_canvas: ([f32; 4], [f32; 2]),
    /// Screen px per canvas px.
    pub zoom: f32,
    pub canvas: (f32, f32),
    /// Corner radius (screen px).
    pub radius: f32,
    /// The pointer (screen px), unless it is away: it stirs what is under it, and more while pressed.
    pub pointer: Option<(f32, f32)>,
    pub pressed: bool,
    /// Presses on the picture so far (`wake::Pointer`).
    pub presses: u32,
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
    passes: Passes,
    uniforms: wgpu::Buffer,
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
    targets: Vec<inku_compositor::Target>,
    fence: inku_compositor::FrameFence,
    tick: u64,
}

/// The passes, being made on a thread; None in it: they cannot be.
type Making = std::sync::mpsc::Receiver<Option<(Arc<GpuContext>, (Passes, wgpu::Buffer))>>;

fn shader() -> String {
    tune::wgsl() + &fluid::wgsl() + SHADER
}

impl Gpu {
    #[cfg(test)]
    fn new(ctx: Arc<GpuContext>) -> Option<Gpu> {
        let made = Gpu::make(&ctx, &shader())?;
        Some(Gpu::with(ctx, made))
    }

    /// Everything that can be made on any thread: the driver compiles the shaders here, up to a second of work.
    fn make(ctx: &GpuContext, shader: &str) -> Option<(Passes, wgpu::Buffer)> {
        let device = &ctx.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let uniforms = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku backdrop"),
            size: STRIDE * AHEAD as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let passes = Passes::new(device, shader, &uniforms);
        if let Some(error) = pollster::block_on(scope.pop()) {
            inku_diag::log::warn(format!("living background off: {error}"));
            return None;
        }
        Some((passes, uniforms))
    }

    /// `make` on a thread of its own (drawing never waits for it).
    fn start(ctx: Arc<GpuContext>) -> Option<Making> {
        let (done, made) = std::sync::mpsc::channel();
        let shader = shader();
        let make = move || {
            let passes = Gpu::make(&ctx, &shader);
            let _ = done.send(passes.map(|p| (ctx, p))); // (nobody waits any more: the window is gone)
        };
        match std::thread::Builder::new().name("inku-backdrop".into()).spawn(make) {
            Ok(_) => Some(made),
            Err(e) => {
                inku_diag::log::warn(format!("living background off: no thread to make it on ({e})"));
                None
            }
        }
    }

    /// The rest, on GTK's thread.
    fn with(ctx: Arc<GpuContext>, (passes, uniforms): (Passes, wgpu::Buffer)) -> Gpu {
        let shared = Shared::new(&ctx);
        Gpu { ctx, passes, uniforms, target: None, slots: Vec::new(), serial: 0, shared }
    }

    /// Draw one picture per entry of `frames` (at most `AHEAD`), each into its own free shared
    /// image, and hand them to GTK. The commands go with the canvas's next fenced frame, or on
    /// their own in `flush` (a few µs of GPU work: it only waits on what was queued before it).
    /// None on failure.
    fn render_shared(&mut self, w: u32, h: u32, frames: &[Uniforms]) -> Option<Vec<gdk::Texture>> {
        use inku_compositor::{SharedFormat, acquire_targets};
        debug_assert!((1..=AHEAD).contains(&frames.len()));
        let device = &self.ctx.device;
        let shared = self.shared.as_mut()?;
        let indices = acquire_targets(&mut shared.targets, device, w, h, SharedFormat::RGBA16F, SHARED_IMAGES, frames.len())?;
        let mut bytes = vec![0u8; STRIDE as usize * (frames.len() - 1) + std::mem::size_of::<Uniforms>()];
        for (i, u) in frames.iter().enumerate() {
            let at = i * STRIDE as usize;
            bytes[at..at + std::mem::size_of::<Uniforms>()].copy_from_slice(bytemuck::bytes_of(u));
        }
        self.ctx.queue.write_buffer(&self.uniforms, 0, &bytes);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku backdrop") });
        for (i, &index) in indices.iter().enumerate() {
            self.passes.draw(&mut encoder, &shared.targets[index].view, &frames[i], i as u64 * STRIDE);
        }
        // GTK reads an image when it draws the frame: by then it must be finished (fenced on the
        // GPU, or waited for: `FrameFence`), which `flush` makes sure of.
        let targets: Vec<&inku_compositor::Target> = indices.iter().map(|&i| &shared.targets[i]).collect();
        if let Err(commands) = inku_compositor::ride_along(encoder.finish(), &targets) {
            shared.fence.submit_all(commands, &targets).ok()?;
        }
        let mut textures = Vec::with_capacity(indices.len());
        for index in indices {
            shared.tick += 1;
            textures.push(shared.targets[index].hand_to_gtk(&shared.display, shared.tick).ok()?);
        }
        Some(textures)
    }

    /// The newest finished picture (tightly packed RGBA half floats), if a new one landed. Never waits;
    /// older finished ones are dropped.
    fn collect(&mut self) -> Result<Option<(u32, u32, Vec<u8>)>, ()> {
        if self.slots.iter().any(|s| s.state.load(Ordering::Acquire) == WAITING) {
            self.ctx.poll();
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
        if self.target.as_ref().is_none_or(|t| (t.1, t.2) != (w, h)) {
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
        self.passes.draw(&mut encoder, &view, uniforms, 0);
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &slot.buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(*row), rows_per_image: None } },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.ctx.submit("backdrop", Some(encoder.finish()));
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
        use inku_compositor::{SharedFormat, create_target};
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
            inku_diag::log::note("living background: GTK cannot import half-float dmabufs; reading pictures back");
            return None;
        }
        match create_target(device, 16, 16, SharedFormat::RGBA16F) {
            // (Not counted as a canvas composite in the performance readouts.)
            Ok(probe) => Some(Shared { display, targets: vec![probe], fence: inku_compositor::FrameFence::new(ctx.clone()).uncounted(), tick: 0 }),
            Err(e) => {
                inku_diag::log::note(format!("living background: no shared images ({e}); reading pictures back"));
                None
            }
        }
    }
}

#[cfg(test)]
impl Gpu {
    /// What drawing the last picture takes the GPU, over many of them.
    fn cost_ms(&mut self, u: &Uniforms) -> f64 {
        const MANY: usize = 200;
        let view = self.target.as_ref().expect("drawn before").0.create_view(&Default::default());
        let mut run = || {
            let mut encoder = self.ctx.device.create_command_encoder(&Default::default());
            (0..MANY).for_each(|_| self.passes.draw(&mut encoder, &view, u, 0));
            let from = std::time::Instant::now();
            let sent = self.ctx.submit("backdrop cost", Some(encoder.finish()));
            assert!(self.ctx.wait(Some(sent), None));
            from.elapsed().as_secs_f64() * 1000.0 / MANY as f64
        };
        run(); // (the GPU wakes up)
        run()
    }

    /// What each pass of the last picture takes the GPU (ms), in the order they are drawn: the middle one of many.
    fn costs_ms(&mut self, u: &Uniforms) -> Vec<f64> {
        const MANY: usize = 60;
        let device = self.ctx.device.clone();
        let view = self.target.as_ref().expect("drawn before").0.create_view(&Default::default());
        let mut all: Vec<Vec<f64>> = Vec::new();
        for _ in 0..MANY {
            let set = device.create_query_set(&wgpu::QuerySetDescriptor { label: None, ty: wgpu::QueryType::Timestamp, count: 128 });
            let buffer = |usage| device.create_buffer(&wgpu::BufferDescriptor { label: None, size: 1024, usage, mapped_at_creation: false });
            let (to, read) = (buffer(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC), buffer(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ));
            passes::TIMED.set(Some((set.clone(), 0)));
            let mut encoder = device.create_command_encoder(&Default::default());
            self.passes.draw(&mut encoder, &view, u, 0);
            let many = passes::TIMED.take().expect("set above").1;
            encoder.resolve_query_set(&set, 0..2 * many, &to, 0);
            encoder.copy_buffer_to_buffer(&to, 0, &read, 0, 1024);
            let sent = self.ctx.submit("backdrop cost", Some(encoder.finish()));
            read.slice(..).map_async(wgpu::MapMode::Read, |_| ());
            assert!(self.ctx.wait(Some(sent), None));
            let bytes = read.slice(..).get_mapped_range().expect("mapped").to_vec();
            let at: Vec<u64> = bytes.as_chunks::<8>().0.iter().map(|b| u64::from_le_bytes(*b)).collect();
            let tick = self.ctx.queue.get_timestamp_period() as f64 / 1e6;
            all.resize(many as usize, Vec::new());
            all.iter_mut().enumerate().for_each(|(i, a)| a.push(at[2 * i + 1].wrapping_sub(at[2 * i]) as f64 * tick));
        }
        all.iter_mut().map(|a| { a.sort_by(f64::total_cmp); a[MANY / 2] }).collect()
    }
}

impl Uniforms {
    /// Does the sound do anything to this picture?
    fn sounding(&self) -> bool {
        self.sound.strength() > 0.0
    }
}

/// The way-back light's colours (see `Backdrop::hint_colours`).
type Hint = ([f32; 3], [f32; 3], f32, f32);

impl Placement {
    /// How the canvas is turned (and mirrored) on screen, its size left out: screen -> world, the
    /// screen as it would be if it were not (`world` in backdrop.wgsl).
    fn turned(&self) -> [f32; 4] {
        self.to_canvas.0.map(|v| v * self.zoom)
    }

    /// Where the world's corner is on the canvas. (canvas = world / zoom + this.)
    fn world_at(&self) -> [f32; 2] {
        let mid = [self.size.0 * 0.5, self.size.1 * 0.5];
        let on = self.on_canvas(mid);
        std::array::from_fn(|i| on[i] - mid[i] / self.zoom.max(1e-6))
    }

    fn on_canvas(&self, [x, y]: [f32; 2]) -> [f32; 2] {
        let ([a, b, c, d], [e, f]) = self.to_canvas;
        [a * x + c * y + e, b * x + d * y + f]
    }

    /// Which ways out from under the canvas lead to where the background shows (`sound::WAYS`), a bit each.
    fn ways(&self) -> u8 {
        let ([a, b, c, d], [e, f]) = self.to_canvas;
        let det = a * d - b * c;
        if det.abs() < 1e-12 || self.zoom < 1e-6 {
            return 0;
        }
        let half = [self.canvas.0 * 0.5, self.canvas.1 * 0.5];
        let past = 0.05 * self.size.0.max(self.size.1) / self.zoom;
        let seen = |[x, y]: [f32; 2]| {
            let way = [x * half[0], y * half[1]];
            let long = way[0].hypot(way[1]).max(1e-6);
            let out = 1.0 / x.abs().max(y.abs()) + past / long;
            let (u, v) = (half[0] + way[0] * out - e, half[1] + way[1] * out - f);
            let (sx, sy) = ((d * u - c * v) / det, (a * v - b * u) / det);
            (0.0..self.size.0).contains(&sx) && (0.0..self.size.1).contains(&sy)
        };
        sound::WAYS.iter().enumerate().fold(0, |all, (i, &way)| all | (seen(way) as u8) << i)
    }

    /// The pointer, and whether the background shows there (what it stirs well inside the canvas
    /// is not seen).
    fn stirring(&self) -> Option<wake::Pointer> {
        let (x, y) = self.pointer?;
        let at = self.on_canvas([x, y]);
        let deep = |at: f32, size: f32| at.min(size - at) * self.zoom > 60.0;
        Some(wake::Pointer { at, screen: [x, y], seen: !(deep(at[0], self.canvas.0) && deep(at[1], self.canvas.1)), pressed: self.pressed, presses: self.presses })
    }
}

/// Everything about the background that moves, stepped frame by frame (`advance`). Cloned to
/// work out frames ahead: with the view and the drawing unchanged, its future is known.
#[derive(Clone)]
struct Anim {
    /// Animation clock (seconds); it only runs while the background is drawn.
    clock: f64,
    /// Per-blob colours and the base colour: wanted (from the drawing) and shown, in OKLab.
    goal: [[f32; 3]; BLOBS + 1],
    /// The drawing's colours as they are, and those of the cover of what is playing.
    canvas: Vec<sound::Swatch>,
    cover: Vec<sound::Swatch>,
    /// The cover's colours come before the drawing's (a setting).
    cover_first: bool,
    cur: [[f32; 3]; BLOBS + 1],
    /// The drawing's colours along its border (OKLab, and how opaque it is there): wanted and shown.
    edge_goal: [[f32; 4]; EDGES],
    edge: [[f32; 4]; EDGES],
    /// 0 = the way-back light is a light (dark background) .. 1 = a shadow (light one), gliding.
    light: f32,
    light_goal: bool,
    /// The per-drawing layout phase: wanted and shown (it glides).
    seed_goal: f32,
    seed: f32,
    /// 0 = the drawing has an accent .. 1 = colourless (then faint hues drift in and out), gliding.
    colourless: f32,
    colourless_goal: bool,
    /// 0 = the canvas fills the window .. 1 = zoomed far out: the background's light evens out and
    /// the border's shadow and glow fit the small canvas.
    small: f32,
    /// Where the canvas was in the last frame, as `Uniforms::was` and `was_m` have it (all 0: there was none).
    was: [[f32; 4]; 2],
    /// What the sound does to it.
    pulse: Pulse,
    /// What the pointer does to it.
    wake: Wake,
}

/// One frame of the background: what the shader gets, the picture's size, the way-back light.
struct Look {
    u: Uniforms,
    w: u32,
    h: u32,
    hint: Hint,
}

/// The background's state, owned by the canvas.
pub struct Backdrop {
    gpu: Option<Gpu>,
    making: Option<Making>,
    /// The GPU path failed for good: stay flat.
    broken: bool,
    shown: Option<gdk::Texture>,
    last_us: i64,
    anim: Anim,
    ear: Ear,
    /// What it is given to hear by hand instead.
    stage: Stage,
    stamp: u64,
    palette_us: i64,
    /// The way-back light's colours (see `hint_colours`).
    hint: Hint,
    /// The display's frame interval (µs), learned from the frame clock: frames ahead are drawn
    /// for the times it predicts. 0 = not steady (then nothing is drawn ahead).
    interval_us: f64,
    /// The last frame gaps (µs), for `interval_us`.
    gaps: VecDeque<i64>,
    /// What decides the picture besides time (the canvas's place, the colours wanted; see
    /// `still_key`) as of the last frame, and for how many frames in a row it held.
    key: Vec<u32>,
    still: u32,
    /// Frames drawn ahead for that key, each with the frame time it was drawn for, oldest first.
    ahead: VecDeque<(i64, gdk::Texture)>,
}

impl Backdrop {
    pub fn new() -> Self {
        let lab = DEFAULT_PALETTE.map(|c| oklab([(c >> 16) as u8, (c >> 8) as u8, c as u8]));
        let goal = blob_colours(&Palette { colours: lab, weights: [0.2; 5] });
        Backdrop {
            gpu: None,
            making: None,
            broken: false,
            shown: None,
            last_us: 0,
            anim: Anim {
                clock: 0.0,
                goal,
                canvas: Vec::new(),
                cover: Vec::new(),
                cover_first: false,
                cur: goal,
                edge_goal: [[0.0; 4]; EDGES],
                edge: [[0.0; 4]; EDGES],
                light: 0.0,
                light_goal: false,
                seed_goal: 0.0,
                seed: 0.0,
                colourless: 0.0,
                colourless_goal: false,
                small: 0.0,
                was: [[0.0; 4]; 2],
                pulse: Pulse::default(),
                wake: Wake::default(),
            },
            ear: Ear::new(),
            stage: Stage::new(),
            stamp: 0,
            palette_us: 0,
            hint: ([0.86, 0.91, 1.0], [0.2, 0.55, 1.0], 0.0, 0.3),
            interval_us: 0.0,
            gaps: VecDeque::with_capacity(GAPS),
            key: Vec::new(),
            still: 0,
            ahead: VecDeque::new(),
        }
    }

    /// Is it on (the canvas then redraws every frame while the window is active)?
    pub fn running(&self) -> bool {
        !self.broken && inku_settings::living_backdrop()
    }

    /// Called once per canvas frame, `now_us` being the frame clock's time. `busy`: a stroke or
    /// another gesture is running (the background then yields to it).
    ///
    /// Every displayed frame shows a picture made for its own time. While the view holds still
    /// (no pan, zoom or resize, the same colours wanted), the next `AHEAD` frames are drawn in
    /// one submit, each for the frame time the display's rhythm predicts, and shown one per frame:
    /// a submit and its fence cost far more CPU than the drawing itself. Anything that changes
    /// the picture other than time throws them away, and then each frame is drawn as it comes.
    pub fn step(&mut self, now_us: i64, place: &Placement, busy: bool, doc: &LayerStack) {
        if !self.running() {
            self.shown = None;
            self.ahead.clear();
            self.ear.stop();
            return;
        }
        if now_us == self.last_us {
            return; // (another snapshot of the same frame)
        }
        let gap_us = now_us - self.last_us;
        let dt = if self.last_us == 0 { 0.0 } else { (gap_us as f64 / 1e6).clamp(0.0, 0.1) as f32 };
        if self.last_us != 0 {
            if self.gaps.len() == GAPS {
                self.gaps.pop_front();
            }
            self.gaps.push_back(gap_us);
            // The display's rhythm: the median of the last gaps, and only while every one of them
            // is close to it (not while starting up, nor while frames come unevenly).
            let mut sorted: Vec<i64> = self.gaps.iter().copied().collect();
            sorted.sort_unstable();
            let median = sorted[sorted.len() / 2] as f64;
            let steady = self.gaps.len() == GAPS && self.gaps.iter().all(|&g| (g as f64 - median).abs() <= median * 0.1);
            self.interval_us = if steady { median } else { 0.0 };
        }
        self.last_us = now_us;

        if self.gpu.is_none() {
            use std::sync::mpsc::TryRecvError;
            let made = match &self.making {
                Some(making) => making.try_recv(),
                None => {
                    let Some(ctx) = inku_gpu::shared_context() else { return }; // (not ready yet)
                    self.making = Gpu::start(ctx);
                    if self.making.is_some() { Err(TryRecvError::Empty) } else { Ok(None) }
                }
            };
            if let Err(TryRecvError::Empty) = made {
                return; // (plain until then)
            }
            self.making = None;
            if let Err(TryRecvError::Disconnected) = made {
                inku_diag::log::warn("living background off: making it panicked");
            }
            let Some((ctx, made)) = made.ok().flatten() else {
                self.broken = true;
                return;
            };
            self.gpu = Some(Gpu::with(ctx, made));
        }
        if !busy && now_us - self.palette_us >= PALETTE_US {
            self.palette_us = now_us;
            let stamp = doc.composite_stamp();
            if stamp != self.stamp {
                self.stamp = stamp;
                self.anim.take_colours(&sample_of(doc));
                self.anim.seed_goal = (unit(doc.document_id() as f64 * 0.618) * 12.566) as f32;
            }
        }

        let lagging = self.gpu.as_ref().is_some_and(|g| g.shared.is_none());
        let live = self.ear.hear(now_us, &self.anim.pulse);
        self.anim.cover = self.ear.cover();
        self.anim.cover_first = inku_settings::cover_colours_first();
        let (goes, sound) = self.stage.frame(dt, &live, &mut self.anim.pulse);
        self.anim.pulse.named(if self.stage.made() { 0 } else { self.ear.song() });
        let look = self.anim.advance((dt, goes), place, lagging, &sound, busy);
        self.hint = look.hint;
        tune::tell(|| self.anim.pulse.told(&sound));
        let (w, h) = (look.w, look.h);
        let gpu = self.gpu.as_mut().expect("made above");
        if gpu.shared.is_some() {
            // Drawn for this very frame, into an image GTK shows as it is: no readback, no lag.
            let key = still_key(place, &self.anim);
            self.still = if key == self.key && self.stage.plain() && !self.anim.pulse.live() && !self.anim.wake.live() { self.still + 1 } else { 0 };
            if self.still > 0 {
                // A frame drawn ahead for this time (within half a frame), if there is one.
                let half = (self.interval_us * 0.5) as i64;
                while self.ahead.front().is_some_and(|&(t, _)| t < now_us - half) {
                    self.ahead.pop_front();
                }
                if self.ahead.front().is_some_and(|&(t, _)| t <= now_us + half) {
                    self.shown = self.ahead.pop_front().map(|(_, tex)| tex);
                    return;
                }
            } else {
                self.key = key;
            }
            self.ahead.clear();
            let mut frames = vec![look.u];
            if self.still >= STILL_FRAMES && self.interval_us > 0.0 {
                let mut future = self.anim.clone();
                let step = (self.interval_us / 1e6) as f32;
                frames.extend((1..AHEAD).map(|_| future.advance((step, step), place, false, &Sound::default(), busy).u));
            }
            match gpu.render_shared(w, h, &frames) {
                Some(textures) => {
                    let mut textures = textures.into_iter();
                    self.shown = textures.next();
                    self.ahead.extend(textures.enumerate().map(|(i, tex)| (now_us + ((i + 1) as f64 * self.interval_us) as i64, tex)));
                    return;
                }
                None => {
                    inku_diag::log::warn("living background: shared image failed; reading pictures back from now on");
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
                inku_diag::log::warn("living background readback failed; flat backdrop from now on");
                self.broken = true;
                self.gpu = None;
                self.shown = None;
                return;
            }
        }
        gpu.submit(w, h, &look.u, busy);
    }

    /// Called every frame of the display, drawn or not: lets go of what only a background being
    /// drawn needs.
    pub fn rest(&mut self, now_us: i64) {
        if self.running() {
            self.ear.rest(now_us);
        } else {
            self.ear.stop();
        }
    }

    /// Called once the canvas has drawn its frame, before GTK draws it: the pictures handed out in
    /// `step` go to the GPU now if no canvas frame took them along.
    pub fn flush(&mut self) {
        let Some(shared) = self.gpu.as_mut().and_then(|g| g.shared.as_mut()) else { return };
        if let Err(why) = shared.fence.flush_rider() {
            inku_diag::log::warn(format!("living background: {why}; flat backdrop from now on"));
            self.broken = true;
            self.gpu = None;
            self.shown = None;
            self.ahead.clear();
        }
    }

    /// The way-back light's colours, themed on the background: (at the source, further out) as
    /// sRGB 0..1, 0 = a light .. 1 = a shadow, and the background's mean lightness (OKLab).
    /// None while the background is off.
    pub fn hint_colours(&self) -> Option<([f32; 3], [f32; 3], f32, f32)> {
        (self.running() && self.shown.is_some()).then_some(self.hint)
    }

    /// The colours the interface takes over (`crate::theme`). None while the background is off.
    pub fn theme(&self) -> Option<crate::Source> {
        (self.running() && self.shown.is_some()).then(|| self.anim.pulse.theme())
    }

    /// The picture to stretch over the whole widget (linear filter), if the background is on.
    pub fn texture(&self) -> Option<&gdk::Texture> {
        self.shown.as_ref()
    }

    /// Draws the background over `rect`; false if it is off.
    pub fn append(&self, snap: &gtk4::Snapshot, rect: &gtk4::graphene::Rect) -> bool {
        let Some(tex) = self.texture() else { return false };
        snap.append_scaled_texture(tex, gtk4::gsk::ScalingFilter::Linear, rect);
        true
    }
}

impl Anim {
    /// The colours to glide to, from a `SAMPLE` x `SAMPLE` picture of the drawing.
    fn take_colours(&mut self, px: &[u8]) {
        if let Some(p) = palette_from_rgba(px) {
            self.goal = blob_colours(&p);
            self.canvas = swatches(px);
            self.colourless_goal = accent_of(&p).is_none();
        }
        self.edge_goal = edge_colours(px);
    }

    /// Move on by `dt` seconds (`goes`: by so many for all that moves by itself) and say what the frame looks like. `lagging`: pictures are read
    /// back (they arrive a frame or more late), so what the zoom changes in them goes in slowly.
    /// `sound`: what is heard now; `busy`: a gesture is running.
    fn advance(&mut self, (dt, goes): (f32, f32), place: &Placement, lagging: bool, sound: &Sound, busy: bool) -> Look {
        self.clock += goes as f64;
        self.pulse.ways = place.ways();
        self.pulse.view = sound::View { half: [0.5 * place.canvas.0 * place.zoom, 0.5 * place.canvas.1 * place.zoom], window: [place.size.0, place.size.1] };
        // (From the canvas's middle, in the world's px.)
        self.pulse.finger = place.stirring().filter(|p| p.seen).map(|p| ([(p.at[0] - 0.5 * place.canvas.0) * place.zoom, (p.at[1] - 0.5 * place.canvas.1) * place.zoom], p.pressed));
        self.pulse.advance(goes, sound, busy);
        self.pulse.tint(dt, (&self.canvas, &self.cover, self.cover_first));
        self.wake.advance(dt, place.zoom, place.stirring());
        let sec = self.clock;
        let glide = |tau: f32| 1.0 - (-dt / tau).exp();
        self.seed += (self.seed_goal - self.seed) * glide(1.5);
        let seed = self.seed as f64;
        // Each look parameter wanders slowly inside its range, on its own pace (50-170 s).
        let wander = |k: f64, lo: f32, hi: f32| {
            let (a, b) = (unit(k * 1.37), unit(k * 2.71));
            let v = ((sec * std::f64::consts::TAU / (50.0 + 60.0 * a) + unit(k * 3.1) * std::f64::consts::TAU + seed * 0.9).sin()
                + (sec * std::f64::consts::TAU / (80.0 + 90.0 * b) + unit(k * 4.9) * std::f64::consts::TAU + seed * 1.3).sin())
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
        for (e, goal) in self.edge.iter_mut().zip(&self.edge_goal) {
            // (Where nothing was painted there is no colour to come from: only the weight glides.)
            let bare = e[3] < 1e-3;
            for j in 0..3 {
                e[j] = if bare { goal[j] } else { e[j] + (goal[j] - e[j]) * g };
            }
            e[3] += (goal[3] - e[3]) * g;
        }
        // A colourless drawing gets muted colours of its own: neighbours of one slowly turning
        // theme hue, and now and then a few blobs (each on its own slow breath) turn richer and a
        // touch lighter.
        self.colourless += ((self.colourless_goal as u8 as f32) - self.colourless) * glide(2.0);
        let mut shown = self.cur;
        if self.colourless > 1e-3 {
            use std::f64::consts::TAU;
            let theme = seed * 1.7 + sec * TAU / 300.0 + 0.8 * (sec * TAU / 170.0).sin();
            for (i, c) in shown.iter_mut().enumerate() {
                let f = i as f64 + 1.0;
                let hue = theme + (unit(f * 3.7) - 0.5) * 1.8 + 0.15 * (sec * TAU / (60.0 + 50.0 * unit(f * 2.3))).sin();
                let breath = 0.5 + 0.5 * (sec * TAU / (35.0 + 40.0 * unit(f * 5.3)) + unit(f * 1.9) * TAU).sin();
                // On only near the top of its breath: a few blobs at a time, the base never.
                let on = if i == BLOBS { 0.0 } else { smoothstep(0.6, 0.95, breath as f32) };
                let amp = (0.04 + 0.045 * on) * tint_share(c[0]);
                let (a, b) = (hue.cos() as f32 * amp, hue.sin() as f32 * amp);
                c[0] += 0.04 * on * self.colourless;
                c[1] += (a - c[1]) * self.colourless;
                c[2] += (b - c[2]) * self.colourless;
            }
        }
        let zoom = place.zoom.max(1e-6);
        let span = (place.canvas.0 * zoom / place.size.0.max(1.0)).max(place.canvas.1 * zoom / place.size.1.max(1.0));
        // What the zoom changes in the picture, spread over the whole way out so none of it is abrupt;
        // never darker (a darkened light background is dingy).
        // Drawn for this frame with shared images, it simply follows. Read back, the picture arrives
        // a frame or more late and unevenly while the GPU is busy, so a fast change in it shows as
        // steps: then it goes in slowly.
        // (Half of what it could be: the background stays much the same however far one zooms.)
        let small_goal = 0.5 * (1.0 - smoothstep(0.05, 0.95, span));
        self.small = if lagging { self.small + (small_goal - self.small) * glide(1.2) } else { small_goal };
        let small = self.small;
        // (With much of the background in view, its light and dark parts come closer together.)
        let mean_l = shown[..BLOBS].iter().map(|c| c[0]).sum::<f32>() / BLOBS as f32;
        for c in shown.iter_mut() {
            c[0] += (mean_l - c[0]) * 0.5 * small;
        }

        // The way-back light is a shadow on a light background (with hysteresis).
        self.light_goal = if self.light_goal { mean_l > 0.6 } else { mean_l > 0.7 };
        self.light += ((self.light_goal as u8 as f32) - self.light) * glide(0.4);

        let (div, most) = if self.pulse.fine() { (FINE_DIV, FINE_MAX_SIDE) } else { (DIV, MAX_SIDE) };
        let side = |px: f32| ((px as f64 * place.scale / div).round() as u32).clamp(2, most);
        let (w, h) = (side(place.size.0), side(place.size.1));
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
        let k = self.light;
        let tone = |light: f32, dark: f32, h: [f32; 2], cl: f32, cd: f32| {
            let c = cl + (cd - cl) * k;
            srgb_of([light + (dark - light) * k, h[0] * c, h[1] * c])
        };
        let hint = (tone(0.93, 0.13, hue_a, 0.6, 0.7), tone(0.8, 0.22, hue_b, 1.2, 0.9), k, mean_l);
        // Zoomed out, the canvas is a small thing to find: its glow grows wider and a bit
        // stronger as it shrinks on screen, and its shadow draws in with it.
        let size = wander(1.0, 0.55, 0.85);
        let t = sec * 0.3 + self.pulse.flow();
        let (blob, mut warp) = paths(t, self.seed, size, w as f32 / h as f32);
        warp[1][2] = small;
        warp[1][3] = self.wake.live() as u8 as f32;
        let mut u = Uniforms {
            a: [w as f32, h as f32, t as f32, self.seed],
            b: [
                size,
                wander(2.0, 0.5, 1.6) * (1.0 - 0.4 * small),
                wander(3.0, 0.15, 0.85) * (1.0 - 0.5 * small),
                wander(4.0, 0.2, 1.15) * (1.0 - 0.7 * small),
            ],
            c: [place.size.0 / w as f32, place.size.1 / h as f32, zoom, place.radius / zoom],
            m: place.turned(),
            d: [place.world_at()[0], place.world_at()[1], place.canvas.0 * 0.5, place.canvas.1 * 0.5],
            glow: [1.0 - 0.15 * small, 1.0 + 0.3 * small, hue_a[0], hue_a[1]],
            e: [0.9 - 0.25 * small, hue_b[0], 28.0 * (1.0 + 0.6 * small), hue_b[1]],
            base: lab(shown[BLOBS]),
            pal: [[0.0; 4]; BLOBS],
            blob,
            warp,
            edge: self.edge,
            wake: self.wake.drawn(|on| std::array::from_fn(|i| (on[i] - place.world_at()[i]) * zoom)),
            was: self.was[0],
            was_m: self.was[1],
            sound: bytemuck::Zeroable::zeroed(),
        };
        for (p, c) in u.pal.iter_mut().zip(&shown) {
            *p = lab(*c);
        }
        self.was = [[u.d[0], u.d[1], zoom, 0.0], u.m];
        self.pulse.apply(&mut u);
        Look { u, w, h, hint }
    }
}

/// What the shader would otherwise work out again for every pixel, though it is the same for
/// all of them: each blob's centre and radius, and the warp's phases (see backdrop.wgsl). `t`
/// is the shader's time, `seed` the layout phase, `size` the blob size, `aspect` width / height.
/// Angles are taken modulo a turn in f64, so they keep their precision however long it runs.
fn paths(t: f64, seed: f32, size: f32, aspect: f32) -> ([[f32; 4]; BLOBS], [[f32; 4]; 2]) {
    use std::f64::consts::TAU;
    // A fixed pseudo-random number per `n` (the shader's old per-pixel hash, in f32 as there).
    let h = |n: f32| {
        let v = (n * 127.1 + 31.7).sin() * 43_758.547;
        (v - v.floor()) as f64
    };
    let seed = seed as f64;
    let wave = |phase: f64| phase.rem_euclid(TAU).sin() as f32;
    let mut blob = [[0.0; 4]; BLOBS];
    for (i, b) in blob.iter_mut().enumerate() {
        let f = i as f32;
        let x = wave(t * (0.11 + 0.08 * h(f)) + h(f + 1.0) * TAU + seed * (0.6 + h(f + 5.0))) * 0.48 * aspect;
        let y = wave(t * (0.09 + 0.07 * h(f + 2.0)) + h(f + 3.0) * TAU + seed * (0.6 + h(f + 6.0))) * 0.5;
        *b = [x, y, size * (0.6 + h(f + 4.0) as f32 * 0.5), 0.0];
    }
    let phase = |k: f32| {
        let x = (t * 0.31 + h(k) * TAU + seed * 0.7).rem_euclid(TAU) as f32;
        let y = (-t * 0.27 + h(k + 9.0) * TAU + seed * 0.9).rem_euclid(TAU) as f32;
        (x, y)
    };
    let ((x1, y1), (x2, y2), (x3, y3)) = (phase(1.0), phase(2.0), phase(3.0));
    (blob, [[x1, y1, x2, y2], [x3, y3, 0.0, 0.0]])
}

/// Everything besides time that decides the picture: where the canvas is and how big the window
/// is, and the colours and layout wanted. Frames drawn ahead hold only while it stays the same.
fn still_key(place: &Placement, anim: &Anim) -> Vec<u32> {
    let mut key: Vec<u32> = [place.size.0, place.size.1, place.scale as f32, place.zoom, place.canvas.0, place.canvas.1, place.radius, anim.seed_goal]
        .iter()
        .chain(&place.to_canvas.0)
        .chain(&place.to_canvas.1)
        .chain(anim.goal.iter().flatten())
        .chain(anim.edge_goal.iter().flatten())
        .map(|x| x.to_bits())
        .collect();
    key.push(anim.colourless_goal as u32);
    key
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

pub use inku_core::color_math::{oklab_to_lin as linear_of, oklab_to_srgb as srgb_of, oklab_u8 as oklab, Source};

/// The drawing's main colours (OKLab) and the share of the canvas each covers.
struct Palette {
    colours: [[f32; 3]; 5],
    weights: [f32; 5],
}

/// The drawing as a `SAMPLE` x `SAMPLE` picture (premultiplied RGBA8).
fn sample_of(doc: &LayerStack) -> Vec<u8> {
    let (cw, ch) = (doc.width().max(1) as f64, doc.height().max(1) as f64);
    let n = SAMPLE as f64;
    doc.sample_area(SAMPLE, SAMPLE, 1, move |x, y| ((x + 0.5) * cw / n, (y + 0.5) * ch / n))
}

/// Where the `i`th of the `EDGES` places is, on a canvas of 1 x 1.
fn edge_place(i: usize) -> (f32, f32) {
    let t = (i % 4) as f32 / 4.0;
    match i / 4 {
        0 => (t, 0.0),
        1 => (1.0, t),
        2 => (1.0 - t, 1.0),
        _ => (0.0, 1.0 - t),
    }
}

/// The drawing's colours around its border, each averaged over the picture near its place
/// with how opaque the drawing is there. Its own colours, not `harmonise`d: a tint would show as a
/// halo right beside them (only the lightness keeps off the very ends).
fn edge_colours(px: &[u8]) -> [[f32; 4]; EDGES] {
    const REACH: f32 = 0.08;
    std::array::from_fn(|i| {
        let (ex, ey) = edge_place(i);
        let (mut sum, mut painted, mut all) = ([0.0f32; 3], 0.0, 0.0);
        for (n, p) in px.as_chunks::<4>().0.iter().enumerate() {
            let at = |v: usize| (v as f32 + 0.5) / SAMPLE as f32;
            let (dx, dy) = (at(n % SAMPLE) - ex, at(n / SAMPLE) - ey);
            let w = (-(dx * dx + dy * dy) / (REACH * REACH)).exp();
            all += w;
            if p[3] > 0 {
                let un = |c: u8| (c as u32 * 255 / p[3] as u32).min(255) as u8;
                let (lab, w) = (oklab([un(p[0]), un(p[1]), un(p[2])]), w * p[3] as f32 / 255.0);
                painted += w;
                for j in 0..3 {
                    sum[j] += lab[j] * w;
                }
            }
        }
        if painted < 1e-3 * all || all == 0.0 {
            return [0.0; 4];
        }
        let [l, a, b] = sum.map(|c| c / painted);
        [L_FLOOR + (0.975 - L_FLOOR) * l.clamp(0.0, 1.0), a, b, painted / all]
    })
}

/// None while there is (almost) nothing painted.
/// A small k-means in OKLab over premultiplied RGBA8 pixels; near-duplicate clusters merged.
fn palette_from_rgba(px: &[u8]) -> Option<Palette> {
    let points: Vec<[f32; 3]> = px
        .as_chunks::<4>().0.iter()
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

/// The colours of a picture (premultiplied RGBA8) with how much each covers, none if it is empty. Each as it
/// really is in the picture: of a group of like colours the strongest that there is some of, not their mean, which is always duller.
fn swatches(px: &[u8]) -> Vec<sound::Swatch> {
    let Some(p) = palette_from_rgba(px) else { return Vec::new() };
    let mut groups: [Vec<[f32; 3]>; 5] = Default::default();
    for px in px.as_chunks::<4>().0.iter().filter(|p| p[3] >= 64) {
        let c = oklab([px[0], px[1], px[2]].map(|c| (c as u32 * 255 / px[3] as u32).min(255) as u8));
        let far = |i: usize| (0..3).map(|j| (p.colours[i][j] - c[j]).powi(2)).sum::<f32>();
        let near = (0..5).filter(|&i| p.weights[i] > 0.0).min_by(|&a, &b| far(a).total_cmp(&far(b))).expect("painted");
        groups[near].push(c);
    }
    let rich = |c: &[f32; 3]| c[1].hypot(c[2]);
    groups
        .into_iter()
        .zip(p.weights)
        .zip(p.colours)
        .filter(|((group, _), _)| !group.is_empty())
        .map(|((mut group, weight), mean)| {
            // (A tenth of the way down from the strongest: not a stray pixel. Greys: their mean.)
            group.sort_by(|a, b| rich(b).total_cmp(&rich(a)));
            let strongest = group[group.len() / 10];
            sound::Swatch { lab: if rich(&strongest) > 0.045 { strongest } else { mean }, weight }
        })
        .collect()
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
/// * each blob is its own shade of its colour (a little lighter or darker, the hue a little to one side), so
///   a drawing of one colour still has shapes behind it;
/// * `harmonise` keeps every colour pleasant (see there).
fn blob_colours(p: &Palette) -> [[f32; 3]; BLOBS + 1] {
    // A drawing without an accent gets a cool slate here (`step` then lets colours drift in).
    let accent = accent_of(p).unwrap_or((-0.01, -0.03));
    let fix = |[l, a, b]: [f32; 3], shade: f32, turn: f32| {
        let (sin, cos) = turn.sin_cos();
        let rot = |a: f32, b: f32| (a * cos - b * sin, a * sin + b * cos);
        let ((a, b), (ha, hb)) = (rot(a, b), rot(accent.0, accent.1));
        harmonise([l + shade * (0.03 + 0.28 * l * (1.0 - l).max(0.0)), a, b], (ha, hb))
    };
    let mut order: Vec<usize> = (0..5).filter(|&i| p.weights[i] > 0.0).collect();
    order.sort_by(|&a, &b| p.weights[b].total_cmp(&p.weights[a]));
    // The lightness of what covers most of the canvas.
    let main_l = p.colours[order[0]][0];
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
        // (Neighbouring blobs mostly share a colour: these steps spread their shades apart.)
        let (shade, turn) = (2.0 * unit(blob as f64 * 0.618) as f32 - 1.0, 0.7 * (unit(blob as f64 * 0.382 + 0.3) as f32 - 0.5));
        let pick = *pick.map_or(order.last().expect("one colour at least"), |(i, _)| i);
        let [l, a, b] = p.colours[pick];
        // A little black on white paper (or white in a night scene) is lines, not a colour of the
        // drawing: its blob comes close to the lightness of what covers most of it, or it shows as a smudge.
        let grey = 1.0 - smoothstep(0.03, 0.12, a.hypot(b));
        let pull = (0.15 + 0.85 * grey) * (1.0 - p.weights[pick].powi(2));
        // On white paper the background stays about as light: its colours are pastels there, and the
        // strong ones are left to what the music draws.
        let airy = smoothstep(0.80, 0.95, main_l);
        let pull = pull.max(0.72 * airy);
        let pale = 1.0 - 0.45 * airy;
        *colour = fix([l + (main_l - l) * pull, a * pale, b * pale], shade, turn);
    }
    let mut base = [0.0; 3];
    for i in 0..5 {
        for j in 0..3 {
            base[j] += p.colours[i][j] * p.weights[i];
        }
    }
    base[0] += (main_l - base[0]) * 0.5;
    // The base (what shows between blobs) is a deeper, quieter version of the mean (on dark
    // drawings it stays a touch above black, so the valleys keep some depth).
    let base = fix(base, 0.0, 0.0);
    // (Less deep the lighter it is: paper goes on as paper, not as grey.)
    out[BLOBS] = [base[0] * (0.62 + 0.36 * smoothstep(0.3, 0.85, base[0])) + 0.012, base[1] * 0.7, base[2] * 0.7];
    out
}

/// Colour rules that keep the background good-looking whatever the drawing:
/// * the lightness stays about the drawing's own, so paper goes on nearly white and a night scene
///   dark, only never flat black nor glaring white (`L_FLOOR` .. `L_CAP`);
/// * greys pick up some of the accent hue (an analogous, unified scheme instead of flat grey),
///   near-whites only a breath of it;
/// * chroma capped, higher for vivid sources (colour, but no neon glare), and out-of-gamut
///   colours brought in by lowering chroma only, so the hue never shifts.
fn harmonise([l, a, b]: [f32; 3], (ha, hb): (f32, f32)) -> [f32; 3] {
    let l = L_FLOOR + (L_CAP - L_FLOOR) * l.clamp(0.0, 1.0).powf(1.15);
    let mut c = a.hypot(b);
    let (mut da, mut db) = if c > 1e-4 { (a / c, b / c) } else { (0.0, 0.0) };
    const GREY: f32 = 0.06;
    let tint = 0.055 * tint_share(l);
    if c < GREY {
        let hc = ha.hypot(hb).max(1e-4);
        let t = 1.0 - c / GREY; // how grey it is
        let (ma, mb) = (da * c + ha / hc * tint * t, db * c + hb / hc * tint * t);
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

/// How much of a tint a grey of lightness `l` takes: near-whites little, or they look dyed.
fn tint_share(l: f32) -> f32 {
    1.0 - 0.7 * smoothstep(0.6, 0.92, l)
}

impl Default for Backdrop {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod show;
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
        let Some(ctx) = inku_gpu::test_context() else { return };
        let started = std::time::Instant::now();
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
        (u.blob, u.warp) = paths(3.0, 1.0, 0.55, 32.0 / 18.0);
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
        let (r, g) = px.as_chunks::<8>().0.iter().fold((0u64, 0u64), |(r, g), p| (r + ch(p, 0), g + ch(p, 1)));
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
        let is_red = |c: &[f32; 3]| c[1] > 0.04; // (a pastel on white paper: lighter and paler, the hue is the same)
        // 10% red on white paper: most blobs paper, at least one red.
        let blobs = blob_colours(&palette_from_rgba(&paper_with_red(10)).expect("painted"));
        let reds = blobs[..BLOBS].iter().filter(|c| is_red(c)).count();
        assert!((1..=3).contains(&reds), "{reds} red blobs of {BLOBS}");
        assert!(red[1] > 0.1);
        // Half red: about half the blobs.
        let blobs = blob_colours(&palette_from_rgba(&paper_with_red(2)).expect("painted"));
        let reds = blobs[..BLOBS].iter().filter(|c| c[1] > 0.1).count();
        assert!((3..=5).contains(&reds), "{reds} red blobs of {BLOBS}");
        assert!(palette_from_rgba(&[0; 400 * 4]).is_none()); // nothing painted
    }

    #[test]
    fn white_paper_gets_a_light_background() {
        let blobs = blob_colours(&palette_from_rgba(&[255; 400 * 4]).expect("painted"));
        assert!(blobs.iter().all(|c| c[0] > 0.7), "{blobs:?}");
    }

    /// Left half red, right half unpainted: the border's colours are where the drawing has them.
    #[test]
    fn edges_take_the_colours_beside_them() {
        let px: Vec<u8> = (0..SAMPLE * SAMPLE).flat_map(|i| if i % SAMPLE < SAMPLE / 2 { [220, 30, 40, 255] } else { [0; 4] }).collect();
        for (i, e) in edge_colours(&px).iter().enumerate() {
            let (x, _) = edge_place(i);
            if x < 0.3 {
                assert!(e[3] > 0.95 && e[1] > 0.1, "{i}: {e:?}");
            } else if x > 0.7 {
                assert!(e[3] < 0.05, "{i}: {e:?}");
            }
        }
    }

    #[test]
    fn dark_drawings_get_a_dark_background() {
        let black: Vec<u8> = [10u8, 10, 12, 255].repeat(1000);
        let blobs = blob_colours(&palette_from_rgba(&black).expect("painted"));
        assert!(blobs[..BLOBS].iter().all(|c| c[0] < 0.25), "{blobs:?}");
        assert!(blobs[BLOBS][0] > 0.05, "never flat black: {:?}", blobs[BLOBS]);
    }

    #[test]
    fn harmonised_colours_are_calm_in_gamut_and_tinted() {
        let accent = (0.15, 0.06); // a red
        for c in [[255u8, 0, 0], [0, 255, 0], [0, 0, 255], [255, 0, 255], [255, 255, 255], [0, 0, 0], [128, 128, 128]] {
            let h = harmonise(oklab(c), accent);
            assert!((L_FLOOR..=L_CAP + 1e-4).contains(&h[0]), "{c:?}: L {}", h[0]);
            assert!(h[1].hypot(h[2]) <= 0.22 + 1e-4, "{c:?}: chroma");
            assert!(linear_of(h).iter().all(|v| (-2e-3..=1.002).contains(v)), "{c:?} out of gamut: {h:?}");
        }
        // Pure grey takes the accent's hue, faintly.
        let g = harmonise(oklab([128, 128, 128]), accent);
        let c = g[1].hypot(g[2]);
        assert!(c > 0.02 && c < 0.08 && g[1] > 0.0, "{g:?}");
        // A saturated colour keeps its hue while its chroma is capped.
        let blue = oklab([0, 0, 255]);
        let h = harmonise(blue, accent);
        let angle = |c: [f32; 3]| c[2].atan2(c[1]);
        assert!((angle(h) - angle(blue)).abs() < 1e-3);
    }
}
