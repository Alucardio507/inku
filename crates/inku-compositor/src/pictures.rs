//! Hundreds of small pictures drawn at once: the references window's wall. As with the canvas's tiles, a GSK node
//! each cost GTK milliseconds a frame. Here they live in texture arrays (a slot each, with its mip levels, in a
//! family by size) and go into one shared image with a draw call per page; the camera is one uniform.
//!
//! The image is its own (as the selection overlay's): drawn before the canvas's frame, its commands ride along
//! with that (`ride_along`), so it costs no submit of its own. A frame like the last one hands out the same texture.

use super::{Affine, MAX_TARGETS, OFFSCREEN_FRAMES, SharedFormat, Target};
use gtk4::gdk;
use inku_gpu::GpuContext;
use inku_gpu::util::{sampler_entry, storage_entry, texture_entry, uniform_entry};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

const SHADER: &str = concat!(include_str!("dither.wgsl"), include_str!("pictures.wgsl"));

/// A family's slots are squares of this side; its mip levels go down to `LAST`.
pub const PICTURE_SIDES: [u32; 5] = [96, 192, 384, 768, 1536];
const LAST: u32 = 24;
/// Slots in a page of the smallest family; every page takes about as much memory (38 MB).
const PAGE_SLOTS: u32 = 768;

/// Mip levels of a slot in family `family`.
fn levels(family: usize) -> u32 {
    (PICTURE_SIDES[family] / LAST).ilog2() + 1
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
struct WallUniform {
    m: [f32; 4],
    t: [f32; 2],
    size: [f32; 2],
    blank: [f32; 4],
    px: f32,
    top: f32,
    bottom: f32,
    above: f32,
    below: f32,
    seam: f32,
    pad: [f32; 2],
    hole: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
struct PictureInst {
    rect: [f32; 4],
    colour: [f32; 4],
    uv: [f32; 4],
    p: [f32; 4],
    q: [f32; 4],
}

/// Free slots (family, page, slot), and a count of all handed out (one used again has another picture).
#[derive(Default)]
struct Slots {
    free: std::collections::BTreeSet<(usize, usize, u32)>,
    handed_out: u64,
}

/// A picture's place on the GPU. Dropping it gives the place back.
pub struct PictureSlot {
    at: (usize, usize, u32),
    /// The part of the slot it covers.
    part: [f32; 2],
    slots: Rc<RefCell<Slots>>,
}

impl PictureSlot {
    /// The video memory it takes.
    pub fn bytes(&self) -> usize {
        (PICTURE_SIDES[self.at.0] as usize).pow(2) * 4 * 4 / 3
    }
}

impl Drop for PictureSlot {
    fn drop(&mut self) {
        self.slots.borrow_mut().free.insert(self.at);
    }
}

/// One size of a picture: opaque R, G, B, any; `stride` bytes a row.
pub struct PictureLevel<'a> {
    pub w: u32,
    pub h: u32,
    pub stride: u32,
    pub pixels: &'a [u8],
}

/// A picture to draw.
pub struct PictureDraw<'a> {
    /// x, y, w, h on the wall.
    pub rect: [f32; 4],
    /// None: only its blank place.
    pub slot: Option<&'a PictureSlot>,
    /// The part of its width and of its height that is shown, from the middle (1: all).
    pub part: [f32; 2],
    /// How much of it shows over the blank place (0..1).
    pub shown: f32,
    pub opacity: f32,
    /// How much of its colour is gone (0..1), and what lies over it then: a colour, and how much of that.
    pub grey: f32,
    pub veil: [f32; 4],
}

/// What one frame of the wall looks like.
pub struct PictureFrame<'a> {
    /// The window in logical pixels, and device pixels per logical one.
    pub size: (f32, f32),
    pub scale: f32,
    /// Wall -> window (logical px): turned, scaled evenly, moved.
    pub to_screen: Affine,
    /// From where to where it is drawn (y on the wall), and over how much of that it fades at the top and the bottom.
    pub sight: (f32, f32),
    pub fades: (f32, f32),
    /// Nothing is drawn from (x, y) to (x, y) here (none: all 0); and over how much it goes out towards the top and bottom of that.
    pub hole: [f32; 4],
    pub seam: f32,
    /// The corners' radius (wall pixels).
    pub round: f32,
    /// Each picture mirrored in its place: left-right, top-bottom.
    pub mirror: (bool, bool),
    /// The colour of a place without its picture (premultiplied).
    pub blank: [f32; 4],
    pub pictures: Vec<PictureDraw<'a>>,
    /// Over the pictures.
    pub marks: Vec<PictureMark>,
}

/// A frame inside the edges of a rectangle (x, y, w, h on the wall), or all of it filled by a wide enough one.
pub struct PictureMark {
    pub rect: [f32; 4],
    pub line: f32,
    pub round: f32,
    /// (Premultiplied.)
    pub colour: [f32; 4],
    /// It fades with the pictures at the top and the bottom.
    pub fades: bool,
    /// Not a frame but a tick, its lines as wide as `line`.
    pub tick: bool,
}

/// The last frame: what it was drawn from, and its texture.
struct Last {
    key: (u32, u32, WallUniform, u64),
    insts: Vec<PictureInst>,
    texture: gdk::Texture,
    unshown: Arc<AtomicBool>,
}

struct Page {
    texture: wgpu::Texture,
    bind: wgpu::BindGroup,
    slots: u32,
}

pub struct Pictures {
    context: Arc<GpuContext>,
    display: gdk::Display,
    pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    page_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    insts: wgpu::Buffer,
    pages: [Vec<Option<Page>>; PICTURE_SIDES.len()],
    /// Bound where nothing is sampled.
    nothing: wgpu::BindGroup,
    slots: Rc<RefCell<Slots>>,
    targets: Vec<Target>,
    fence: super::FrameFence,
    tick: u64,
    last: Option<Last>,
}

impl Pictures {
    /// None if the GPU, the driver and GTK cannot all do it, or it is switched off (`INKU_GPU_CANVAS=0`); the log
    /// says why.
    pub fn new() -> Option<Pictures> {
        Self::try_new().map_err(|why| inku_diag::log::note(format!("GPU wall off: {why}; GTK draws its pictures one by one"))).ok()
    }

    pub(crate) fn try_new() -> Result<Pictures, String> {
        let (context, display) = super::shared_device()?;
        let device = &context.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("inku wall"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku wall"),
            entries: &[uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT), storage_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT, true)],
        });
        let page_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku wall page"),
            entries: &[texture_entry(0, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2Array, true), sampler_entry(1, wgpu::ShaderStages::FRAGMENT)],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku wall"),
            bind_group_layouts: &[Some(&layout), Some(&page_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inku wall"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState { module: &module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("inku wall"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku wall uniform"),
            size: std::mem::size_of::<WallUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let insts = Self::inst_buffer(device, 1 << 16);
        let nothing = Self::page(&context, &page_layout, &sampler, 1, 1, 1).bind;
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("its pipeline failed ({error})"));
        }
        Ok(Pictures {
            fence: super::FrameFence::new(context.clone()).uncounted(),
            context,
            display,
            pipeline,
            layout,
            page_layout,
            sampler,
            uniform,
            insts,
            pages: Default::default(),
            nothing,
            slots: Rc::default(),
            targets: Vec::new(),
            tick: 0,
            last: None,
        })
    }

    fn inst_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku wall pictures"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn page(context: &GpuContext, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, side: u32, slots: u32, levels: u32) -> Page {
        let texture = context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku wall page"),
            size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: slots },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        let bind = context.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku wall page"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
            ],
        });
        Page { texture, bind, slots }
    }

    /// Put a picture on the GPU: its sizes, each half the one before (rounded), the largest first. None: too large,
    /// or no memory for it.
    pub fn upload(&mut self, sizes: &[PictureLevel]) -> Option<PictureSlot> {
        let first = sizes.first()?;
        let family = PICTURE_SIDES.iter().position(|&s| s >= first.w.max(first.h))?;
        let at = self.free_slot(family)?;
        let (page, side) = (self.pages[family][at.1].as_ref()?, PICTURE_SIDES[family]);
        let mut smaller: Vec<u8> = Vec::new(); // (a small picture's own sizes end before the slot's do)
        let mut from = (first.w, first.h);
        for level in 0..levels(family) {
            let (pixels, stride, w, h) = match sizes.get(level as usize) {
                Some(l) => (l.pixels, l.stride, l.w, l.h),
                None => {
                    let last = sizes.last()?;
                    let (w, h) = (from.0.div_ceil(2), from.1.div_ceil(2));
                    let pick = |x: u32, of: u32, len: u32| (x * of / len).min(of - 1);
                    smaller.clear();
                    for y in 0..h {
                        for x in 0..w {
                            let i = (pick(y, last.h, h) * last.stride + pick(x, last.w, w) * 4) as usize;
                            smaller.extend_from_slice(&last.pixels[i..i + 4]);
                        }
                    }
                    (&smaller[..], w * 4, w, h)
                }
            };
            from = (w, h);
            self.context.queue.write_texture(
                wgpu::TexelCopyTextureInfo { texture: &page.texture, mip_level: level, origin: wgpu::Origin3d { x: 0, y: 0, z: at.2 }, aspect: wgpu::TextureAspect::All },
                pixels,
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: None },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        }
        Some(PictureSlot { at, part: [first.w as f32 / side as f32, first.h as f32 / side as f32], slots: self.slots.clone() })
    }

    fn free_slot(&mut self, family: usize) -> Option<(usize, usize, u32)> {
        let find = |slots: &Slots| slots.free.range((family, 0, 0)..(family + 1, 0, 0)).next().copied();
        let mut found = find(&self.slots.borrow());
        if found.is_none() {
            let device = &self.context.device;
            let side = PICTURE_SIDES[family];
            let slots = (PAGE_SLOTS * PICTURE_SIDES[0] * PICTURE_SIDES[0] / (side * side)).min(device.limits().max_texture_array_layers);
            let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let page = Self::page(&self.context, &self.page_layout, &self.sampler, side, slots, levels(family));
            if pollster::block_on(scope.pop()).is_some() {
                inku_diag::log::note("no video memory for more pictures of the wall: their places stay empty");
                return None;
            }
            let pages = &mut self.pages[family];
            let index = pages.iter().position(Option::is_none).unwrap_or(pages.len());
            if index == pages.len() {
                pages.push(None);
            }
            pages[index] = Some(page);
            self.slots.borrow_mut().free.extend((0..slots).map(|slot| (family, index, slot)));
            found = Some((family, index, 0));
        }
        let mut slots = self.slots.borrow_mut();
        slots.free.remove(&found?);
        slots.handed_out += 1;
        found
    }

    /// Give back the pages without a picture.
    pub fn release_empty_pages(&mut self) {
        let mut slots = self.slots.borrow_mut();
        for (family, pages) in self.pages.iter_mut().enumerate() {
            for (index, page) in pages.iter_mut().enumerate() {
                let here = (family, index, 0)..(family, index + 1, 0);
                if page.as_ref().is_some_and(|p| slots.free.range(here.clone()).count() == p.slots as usize) {
                    *page = None;
                    slots.free.retain(|at| !here.contains(at));
                }
            }
        }
    }

    /// Draw a frame. Its commands wait for the canvas's next frame on this thread: call `flush` after that. None: the
    /// GPU refused (the caller draws without it from now on).
    pub fn render(&mut self, f: &PictureFrame) -> Option<gdk::Texture> {
        self.tick += 1;
        let (width, height) = ((f.size.0 * f.scale).ceil().max(1.0) as u32, (f.size.1 * f.scale).ceil().max(1.0) as u32);
        let px = f.to_screen.m[0].hypot(f.to_screen.m[1]) * f.scale;
        let uniform = WallUniform { m: f.to_screen.m, t: f.to_screen.t, size: [f.size.0, f.size.1], blank: f.blank, px, top: f.sight.0, bottom: f.sight.1, above: f.fades.0, below: f.fades.1, seam: f.seam, pad: [0.0; 2], hole: f.hole };
        // Page by page (pictures do not lie over each other, so their order does not matter); the marks last.
        let mut order: Vec<&PictureDraw> = f.pictures.iter().collect();
        let page_of = |p: &PictureDraw| p.slot.map(|s| (s.at.0, s.at.1));
        order.sort_by_key(|p| page_of(p));
        let mut insts = Vec::with_capacity(order.len() + f.marks.len());
        let mut draws: Vec<(Option<(usize, usize)>, std::ops::Range<u32>)> = Vec::new();
        for p in order {
            let whole = p.slot.map_or([1.0; 2], |s| s.part);
            let [w, h] = [whole[0] * p.part[0], whole[1] * p.part[1]];
            let (x, y) = ((whole[0] - w) * 0.5, (whole[1] - h) * 0.5);
            let (x, w) = if f.mirror.0 { (x + w, -w) } else { (x, w) };
            let (y, h) = if f.mirror.1 { (y + h, -h) } else { (y, h) };
            let shown = if p.slot.is_some() { p.shown } else { 0.0 };
            let at = insts.len() as u32;
            insts.push(PictureInst { rect: p.rect, colour: p.veil, uv: [x, y, w, h], p: [p.slot.map_or(0.0, |s| s.at.2 as f32), p.opacity, shown, 0.0], q: [f.round, 0.0, p.grey, 0.0] });
            match draws.last_mut() {
                Some((page, range)) if *page == page_of(p) => range.end = at + 1,
                _ => draws.push((page_of(p), at..at + 1)),
            }
        }
        for m in &f.marks {
            let at = insts.len() as u32;
            insts.push(PictureInst { rect: m.rect, colour: m.colour, uv: [0.0, 0.0, 1.0, 1.0], p: [0.0, 1.0, 0.0, m.line], q: [m.round, if m.fades { 0.0 } else { 1.0 }, 0.0, if m.tick { 1.0 } else { 0.0 }] });
            draws.push((None, at..at + 1));
        }
        let key = (width, height, uniform, self.slots.borrow().handed_out);
        if let Some(last) = self.last.as_ref().filter(|l| l.key == key && l.insts == insts) {
            if !OFFSCREEN_FRAMES.load(Ordering::Relaxed) {
                last.unshown.store(false, Ordering::Release); // (on screen now, as in `GpuCanvas::render`)
            }
            return Some(last.texture.clone());
        }

        let failed = |why: String| inku_diag::log::warn(format!("the GPU wall stopped ({why}); GTK draws its pictures one by one"));
        let Some(index) = super::acquire_target(&mut self.targets, &self.context.device, width, height, SharedFormat::RGBA8, MAX_TARGETS) else {
            failed(format!("no image of {width} x {height} to draw it in"));
            return None;
        };
        let (device, queue) = (&self.context.device, &self.context.queue);
        let bytes: &[u8] = bytemuck::cast_slice(&insts);
        if bytes.len() as u64 > self.insts.size() {
            self.insts = Self::inst_buffer(device, (bytes.len() as u64).next_power_of_two());
        }
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        queue.write_buffer(&self.insts, 0, bytes);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku wall"),
            layout: &self.layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: self.insts.as_entire_binding() }],
        });
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku wall") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("inku wall"),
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
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            for (page, range) in draws {
                let page = page.and_then(|(family, index)| self.pages[family][index].as_ref());
                pass.set_bind_group(1, page.map_or(&self.nothing, |p| &p.bind), &[]);
                pass.draw(0..6, range);
            }
        }
        let commands = encoder.finish();
        if let Some(error) = pollster::block_on(scope.pop()) {
            failed(error.to_string());
            return None;
        }
        if let Err(commands) = super::ride_along(commands, &[&self.targets[index]])
            && let Err(why) = self.fence.submit(commands, &self.targets[index])
        {
            failed(format!("a frame {why}"));
            return None;
        }
        let target = &mut self.targets[index];
        let unshown = target.unshown.clone();
        let texture = target.hand_to_gtk(&self.display, self.tick).map_err(|e| failed(format!("GTK refused its image: {e}"))).ok()?;
        self.last = Some(Last { key, insts, texture: texture.clone(), unshown });
        Some(texture)
    }

    /// Send the last frame's commands if no canvas frame took them along; before GTK draws the image. False: the GPU
    /// refused.
    pub fn flush(&mut self) -> bool {
        self.fence.flush_rider().map_err(|why| inku_diag::log::warn(format!("the GPU wall stopped (a frame {why})"))).is_ok()
    }

    #[cfg(test)]
    fn read_newest(&self) -> Vec<u8> {
        let newest = self.targets.iter().max_by_key(|t| t.age).expect("an image was drawn");
        super::read_image(&self.context, &newest.texture, newest.width, newest.height)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `w` x `h` pixels, the left half red and the right half blue, and its smaller sizes.
    fn halves(w: u32, h: u32) -> Vec<(u32, u32, Vec<u8>)> {
        let mut sizes = Vec::new();
        let (mut w, mut h) = (w, h);
        loop {
            sizes.push((w, h, (0..w * h).flat_map(|i| if i % w < w / 2 { [255, 0, 0, 255] } else { [0, 0, 255, 255] }).collect()));
            if w.max(h) <= 24 {
                return sizes;
            }
            (w, h) = (w.div_ceil(2), h.div_ceil(2));
        }
    }

    fn put(wall: &mut Pictures, sizes: &[(u32, u32, Vec<u8>)]) -> PictureSlot {
        let sizes: Vec<PictureLevel> = sizes.iter().map(|(w, h, p)| PictureLevel { w: *w, h: *h, stride: w * 4, pixels: p }).collect();
        wall.upload(&sizes).unwrap()
    }

    #[test]
    fn pictures_are_drawn_in_their_places_framed_mirrored_and_faded() {
        let Some((_canvas, _guard)) = crate::testing::test_canvas() else { return };
        let mut wall = Pictures::try_new().unwrap();
        let (large, small) = (put(&mut wall, &halves(300, 150)), put(&mut wall, &halves(40, 20)));
        let draw_grey = |wall: &mut Pictures, mirror: bool, zoom: f32, sight: (f32, f32), fades: (f32, f32), grey: f32, (hole, seam): ([f32; 4], f32)| {
            let frame = PictureFrame {
                size: (200.0, 100.0),
                scale: 1.0,
                to_screen: Affine { m: [zoom, 0.0, 0.0, zoom], t: [0.0; 2] },
                sight,
                fades,
                hole,
                seam,
                round: 6.0,
                mirror: (mirror, false),
                blank: [0.0, 0.5, 0.0, 0.5],
                pictures: vec![
                    PictureDraw { rect: [0.0, 0.0, 100.0, 50.0], slot: Some(&large), part: [1.0; 2], shown: 1.0, opacity: 1.0, grey: 0.0, veil: [0.0; 4] },
                    PictureDraw { rect: [100.0, 0.0, 100.0, 50.0], slot: Some(&small), part: [1.0; 2], shown: 1.0, opacity: 0.5, grey, veil: [0.0; 4] },
                    PictureDraw { rect: [0.0, 50.0, 100.0, 50.0], slot: None, part: [1.0; 2], shown: 1.0, opacity: 1.0, grey: 0.0, veil: [0.0, 0.0, 1.0, 0.5] },
                ],
                marks: vec![
                    PictureMark { rect: [100.0, 50.0, 100.0, 50.0], line: 3.0, round: 6.0, colour: [1.0; 4], fades: true, tick: false },
                    PictureMark { rect: [190.0, 60.0, 6.0, 30.0], line: 6.0, round: 3.0, colour: [1.0; 4], fades: false, tick: false },
                    PictureMark { rect: [10.0, 55.0, 40.0, 40.0], line: 4.0, round: 0.0, colour: [1.0; 4], fades: true, tick: true },
                ],
            };
            let texture = wall.render(&frame).unwrap();
            assert!(wall.flush());
            let pixels = wall.read_newest();
            (texture, move |x: usize, y: usize| <[u8; 4]>::try_from(&pixels[(y * 200 + x) * 4..][..4]).unwrap())
        };
        let draw = |wall: &mut Pictures, mirror: bool, zoom: f32, sight: (f32, f32), fades: (f32, f32)| draw_grey(wall, mirror, zoom, sight, fades, 0.0, ([0.0; 4], 0.0));
        let all = (0.0, 100.0);
        let (red, blue, clear) = ([255, 0, 0, 255], [0, 0, 255, 255], [0; 4]);
        let near = |a: [u8; 4], b: [u8; 4]| assert!(a.iter().zip(b).all(|(a, b)| a.abs_diff(b) < 3), "{a:?} is not {b:?}");
        let (first, at) = draw(&mut wall, false, 1.0, all, (0.0, 0.0));
        near(at(20, 25), red);
        near(at(80, 25), blue);
        near(at(99, 25), blue); // (whole up to its edge)
        near(at(20, 49), red);
        near(at(0, 0), clear); // (a round corner)
        near(at(120, 25), [128, 0, 0, 128]);
        near(at(80, 75), [0, 64, 64, 128]); // (half blue, and no less see-through)
        near(at(150, 51), [255; 4]);
        near(at(150, 75), clear);
        near(at(27, 81), [255; 4]); // (the tick, at its lowest)
        near(at(27, 65), [0, 64, 64, 128]); // (and nothing above that)
        assert_eq!(draw(&mut wall, false, 1.0, all, (0.0, 0.0)).0, first, "nothing changed: the same texture");
        let (_, at) = draw(&mut wall, true, 1.0, (10.0, 100.0), (0.0, 0.0));
        near(at(20, 25), blue);
        near(at(80, 25), red);
        near(at(20, 8), clear); // (scrolled past)
        let (_, at) = draw(&mut wall, false, 1.0, (0.0, 80.0), (0.0, 60.0));
        near(at(20, 10), red);
        near(at(20, 34), [217, 0, 0, 217]); // (going out)
        near(at(50, 82), clear);
        near(at(193, 75), [255; 4]); // (a mark that stays)
        let (_, at) = draw(&mut wall, false, 0.1, all, (0.0, 0.0));
        near(at(2, 2), red);
        near(at(7, 2), blue);
        let (_, at) = draw_grey(&mut wall, false, 1.0, all, (0.0, 0.0), 1.0, ([0.0; 4], 0.0));
        near(at(120, 25), [38, 38, 38, 128]); // (red, without its colour)
        near(at(20, 25), red);
        let hole = [15.0, 20.0, 45.0, 80.0];
        let (_, at) = draw_grey(&mut wall, false, 1.0, all, (0.0, 0.0), 0.0, (hole, 0.0));
        near(at(30, 30), clear); // (nothing is ever drawn in the hole)
        near(at(30, 18), red); // (and all is there up to its edge)
        near(at(10, 30), red);
        let (_, at) = draw_grey(&mut wall, false, 1.0, all, (0.0, 0.0), 0.0, (hole, 19.0));
        near(at(30, 30), clear);
        near(at(30, 10), [128, 0, 0, 128]); // (halfway to it)
        near(at(10, 10), red); // (and not beside it)
        drop((large, small));
        wall.release_empty_pages();
        assert!(wall.pages.iter().flatten().all(Option::is_none));
    }
}
