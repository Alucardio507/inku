//! A frame: the tiles, the floating transform and the canvas shape composited into one
//! image in one render pass, then finished (backdrop, corners, selection overlay).

use super::*;

pub(super) const SHADER: &str = include_str!("composite.wgsl");

/// The canvas's shape on screen, shared by the compositor and the finish pass. Everything about
/// the outline lives here: a new shape is a new `kind` in `shape_distance`, nothing else.
pub(super) const SHAPE_WGSL: &str = include_str!("shape.wgsl");

/// The finish pass: the composited layers (`content`) laid over the canvas's own look (its
/// transparent-canvas fill and the fading checker), cut to the canvas's shape with one
/// antialiased edge. One cheap full-window pass: the composite itself is only redone when the
/// layers change, while this runs whenever the checker fades or the view moves.
pub(super) const FINISH_WGSL: &str = include_str!("finish.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct FrameUniform {
    pub(super) size: [f32; 2],
    pub(super) scale: f32,
    pub(super) pad0: f32,
    pub(super) uv0: [f32; 2],
    pub(super) uvdx: [f32; 2],
    pub(super) uvdy: [f32; 2],
    pub(super) pad1: [f32; 2],
    pub(super) xf: [XformUniform; 2],
    pub(super) shape: ShapeUniform,
}

/// `Shape` in `SHAPE_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq, Debug)]
pub(super) struct ShapeUniform {
    pub(super) m: [f32; 4],
    pub(super) t: [f32; 4],
    pub(super) rect: [f32; 4],
    pub(super) kind: [f32; 4],
}

impl ShapeUniform {
    pub(super) const NONE: ShapeUniform = ShapeUniform { m: [1.0, 0.0, 0.0, 1.0], t: [0.0; 4], rect: [0.0; 4], kind: [-1.0, 0.0, 0.0, 0.0] };
}

/// `Finish` in `FINISH_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq, Debug)]
pub(super) struct FinishUniform {
    pub(super) shape: ShapeUniform,
    pub(super) fill: [f32; 4],
    pub(super) checker: [f32; 4],
}

/// One drawn rectangle (64 bytes: a 16k view of six layers draws ~25 000 of them).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
pub(super) struct GpuInst {
    pub(super) rect: [f32; 4],
    pub(super) tex: [f32; 4],
    /// Atlas layer, opacity, transform index (`XFORM_*`), clip mode.
    pub(super) p: [f32; 4],
    /// The next coarser level's atlas layer and how much of it is mixed in (see `FrameTile`).
    pub(super) q: [f32; 4],
}

/// The transforms instances refer to (see the shader's `Xform`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
pub(super) struct XformUniform {
    pub(super) m: [f32; 4],
    pub(super) t_uv: [f32; 4],
    pub(super) cm: [f32; 4],
    pub(super) ct: [f32; 4],
    pub(super) clip: [f32; 4],
}

pub(super) const XFORM_TILES: f32 = 0.0;

pub(super) const XFORM_FLOAT: f32 = 1.0;

/// An affine map: `p' = (m[0], m[1]) * p.x + (m[2], m[3]) * p.y + t`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Affine {
    pub(crate) m: [f32; 4],
    pub(crate) t: [f32; 2],
}

impl Affine {
    pub(crate) const IDENTITY: Affine = Affine { m: [1.0, 0.0, 0.0, 1.0], t: [0.0, 0.0] };

    /// The map that sends (0,0), (1,0) and (0,1) where `f` does (exact for any affine `f`).
    pub(crate) fn from_fn(f: impl Fn(f64, f64) -> (f64, f64)) -> Affine {
        let o = f(0.0, 0.0);
        let x = f(1.0, 0.0);
        let y = f(0.0, 1.0);
        Affine {
            m: [(x.0 - o.0) as f32, (x.1 - o.1) as f32, (y.0 - o.0) as f32, (y.1 - o.1) as f32],
            t: [o.0 as f32, o.1 as f32],
        }
    }
}

/// One tile of a frame: its picture, the rectangle drawn (x0, y0, x1, y1) and where its whole
/// texture lies (x, y, w, h), both in the frame's tile space (see `Frame::space`), and the same
/// tile's picture at the next coarser level with its share (0..1) of the mix: close to a level
/// switch the two are cross-faded, so the switch never shows as a jump.
pub(crate) type FrameTile = (Rc<GpuSlot>, [f32; 4], [f32; 4], Option<(Rc<GpuSlot>, f32)>);

/// The floating picture of a running transform, drawn between the layers.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct FloatDraw {
    /// Identity of the picture's texture (see `GpuCanvas::set_float`).
    pub(crate) id: u64,
    /// Its rectangle in its own space (x0, y0, x1, y1): the texture covers exactly this.
    pub(crate) rect: [f32; 4],
    /// Own space -> screen, and own space -> canvas.
    pub(crate) to_screen: Affine,
    pub(crate) to_canvas: Affine,
    /// Inside the canvas it is drawn at full strength, outside at this opacity.
    pub(crate) outside_opacity: f32,
    pub(crate) canvas: [f32; 2],
    pub(crate) linear: bool,
}

/// What one frame asks for.
pub(crate) struct Frame {
    /// Per layer (bottom first), its opacity and its tiles.
    pub(crate) layers: Vec<(f32, Vec<FrameTile>)>,
    /// None: tile rectangles are screen pixels, the textures oriented by the view's quarter turn
    /// and mirror (`FrameView::uv_basis`). Some: they are canvas pixels, mapped to the screen by
    /// this (a freely rolled view).
    pub(crate) space: Option<Affine>,
    /// The floating transform, drawn after the first `float_after` layers.
    pub(crate) float: Option<(usize, FloatDraw)>,
    /// The canvas's own look and outline. None: only the layers, on transparent (the tests).
    pub(crate) finish: Option<Finish>,
}

/// The canvas's outline. Distances are worked out in the shader (`SHAPE_WGSL`), so any shape
/// with a signed distance function can join: add a variant here and a `kind` there.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum CanvasShape {
    /// x0, y0, x1, y1 and the corners' radius (shape space).
    RoundedRect { rect: [f32; 4], radius: f32 },
}

/// How the composited layers are finished into the canvas seen on screen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Finish {
    /// The frame's points (logical px from its top left) -> the shape's space (screen px for an
    /// upright snapped view, canvas px otherwise: the shape then turns and scales with it).
    pub(crate) to_shape: Affine,
    /// Device px per shape unit.
    pub(crate) px: f32,
    pub(crate) shape: CanvasShape,
    /// True: the outline sits on whole pixels (snapped view), antialiased about its line. False:
    /// it moves freely, antialiased just inside it, so every pixel it touches has its layers drawn
    /// (tiles are drawn where pixel centres are inside the canvas).
    pub(crate) snapped: bool,
    /// The transparent canvas's colour (sRGB-encoded).
    pub(crate) fill: [f32; 3],
    /// The checker over it: cell size (shape units), white alpha on even cells, black on odd ones.
    pub(crate) checker: (f32, f32, f32),
}

impl Finish {
    pub(super) fn shape_uniform(&self) -> ShapeUniform {
        let CanvasShape::RoundedRect { rect, radius } = self.shape;
        ShapeUniform {
            m: self.to_shape.m,
            t: [self.to_shape.t[0], self.to_shape.t[1], self.px, if self.snapped { 0.5 } else { 0.0 }],
            rect,
            kind: [0.0, radius, 0.0, 0.0],
        }
    }

    pub(super) fn uniform(&self, scale: f32) -> FinishUniform {
        FinishUniform {
            shape: self.shape_uniform(),
            fill: [self.fill[0], self.fill[1], self.fill[2], scale],
            checker: [self.checker.0, self.checker.1, self.checker.2, 0.0],
        }
    }
}

/// A draw call: what it samples (atlas page of a mip exponent, and the page the coarser level
/// mixed in comes from; or the floating picture), whether with the linear sampler, first
/// instance and instance count.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Source {
    Atlas(u8, u16, Option<(u8, u16)>),
    Float,
}

pub(super) type Draw = (Source, bool, u32, u32);

/// What the last composite drew, and the texture GTK got for it.
pub(super) struct LastFrame {
    pub(super) view: FrameView,
    pub(super) xf: [XformUniform; 2],
    pub(super) insts: Vec<GpuInst>,
    pub(super) draws: Vec<Draw>,
    pub(super) generation: u64,
    /// The finish it got (None: the layers went straight into the shared image).
    pub(super) finish: Option<FinishUniform>,
    pub(super) texture: gdk::Texture,
    /// The image's `Target::unshown` (cleared when a shown frame hands this texture out again).
    pub(super) unshown: Arc<AtomicBool>,
}

/// The view parameters a frame is drawn with (all tiles share them).
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct FrameView {
    /// Widget size in logical pixels, and device pixels per logical pixel.
    pub(crate) size: (f32, f32),
    pub(crate) scale: f32,
    /// Quarter turns (cos, sin, each -1, 0 or 1) and mirror signs of the view.
    pub(crate) turn: (f32, f32),
    pub(crate) flip: (f32, f32),
    pub(crate) linear: bool,
}

impl FrameView {
    /// Texture coordinates at the quad's corners (0,0), and their steps along x and y.
    /// The texture is drawn turned by the view's angle and mirrored about its own centre.
    pub(super) fn uv_basis(&self) -> ([f32; 2], [f32; 2], [f32; 2]) {
        let (c, s) = self.turn;
        let (fx, fy) = self.flip;
        let at = |a: f32, b: f32| {
            let (dx, dy) = (a - 0.5, b - 0.5);
            [(dx * c + dy * s) / fx + 0.5, (-dx * s + dy * c) / fy + 0.5]
        };
        let (o, x, y) = (at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0));
        (o, [x[0] - o[0], x[1] - o[1]], [y[0] - o[0], y[1] - o[1]])
    }
}

impl GpuCanvas {
    /// The selection overlay renderer (see `selection.rs`), made on first use.
    pub(crate) fn selection_overlay(&mut self) -> Option<&mut SelectionOverlay> {
        if self.overlay.is_none() && !self.overlay_failed {
            match SelectionOverlay::new(self.context.clone(), self.display.clone()) {
                Ok(overlay) => self.overlay = Some(overlay),
                Err(reason) => {
                    inku_diag::log::warn(format!("GPU selection overlay off: {reason}; using the GSK overlay"));
                    self.overlay_failed = true;
                }
            }
        }
        self.overlay.as_mut()
    }

    /// The overlay failed: off for good (the GSK overlay draws the selection from now on).
    pub(crate) fn drop_selection_overlay(&mut self) {
        self.overlay = None;
        self.overlay_failed = true;
    }

    /// Composite `frame` and hand it to GTK as one texture. None if the GPU path failed (the
    /// caller then switches back to the GSK tile path).
    pub(crate) fn render(&mut self, view: FrameView, frame: &Frame) -> Option<gdk::Texture> {
        self.tick += 1;
        self.flush_uploads();
        let (lw, lh) = view.size;
        let width = (lw * view.scale).ceil().max(1.0) as u32;
        let height = (lh * view.scale).ceil().max(1.0) as u32;

        // Instances in draw order: layer by layer, and within a layer grouped by atlas page
        // (tiles of one layer never overlap, so their order does not matter). The floating
        // transform goes in between the layers it belongs between.
        let mut insts: Vec<GpuInst> = Vec::new();
        let mut draws: Vec<Draw> = Vec::new();
        let push = |insts: &mut Vec<GpuInst>, draws: &mut Vec<Draw>, inst: GpuInst, source: Source, linear: bool| {
            let start = insts.len() as u32;
            insts.push(inst);
            match draws.last_mut() {
                Some(d) if d.0 == source && d.1 == linear && d.2 + d.3 == start => d.3 += 1,
                _ => draws.push((source, linear, start, 1)),
            }
        };
        let (space, uv_mode) = match frame.space {
            Some(affine) => (affine, 1.0),
            None => (Affine::IDENTITY, 0.0),
        };
        let mut xf = [XformUniform::zeroed(); 2];
        xf[0] = XformUniform {
            m: space.m,
            t_uv: [space.t[0], space.t[1], uv_mode, 0.0],
            cm: [1.0, 0.0, 0.0, 1.0],
            ct: [0.0; 4],
            clip: [0.0; 4],
        };
        if let Some((_, f)) = frame.float {
            xf[1] = XformUniform {
                m: f.to_screen.m,
                t_uv: [f.to_screen.t[0], f.to_screen.t[1], 1.0, 0.0],
                cm: f.to_canvas.m,
                ct: [f.to_canvas.t[0], f.to_canvas.t[1], 0.0, 0.0],
                clip: [0.0, 0.0, f.canvas[0], f.canvas[1]],
            };
        }
        let mut float_done = false;
        // (Finished frames draw the floating picture's part outside the canvas over the finished
        // canvas, in `outside`: the finish cuts everything under it to the canvas's shape.)
        let mut outside: Vec<Draw> = Vec::new();
        let finished = frame.finish.is_some();
        let draw_float = |insts: &mut Vec<GpuInst>, draws: &mut Vec<Draw>, outside: &mut Vec<Draw>| {
            let Some((_, f)) = frame.float else { return };
            let [x0, y0, x1, y1] = f.rect;
            for (mode, opacity) in [(1.0, 1.0), (2.0, f.outside_opacity)] {
                if opacity <= 0.0 {
                    continue;
                }
                let into = if mode > 1.5 && finished { &mut *outside } else { &mut *draws };
                let mode = mode + if f.linear { 4.0 } else { 0.0 };
                let inst = GpuInst { rect: f.rect, tex: [x0, y0, x1 - x0, y1 - y0], p: [0.0, opacity, XFORM_FLOAT, mode], q: [0.0; 4] };
                push(insts, into, inst, Source::Float, f.linear);
            }
        };
        let smooth_flag = if view.linear { 4.0 } else { 0.0 };
        for (index, (opacity, tiles)) in frame.layers.iter().enumerate() {
            if !float_done && frame.float.is_some_and(|(after, _)| after == index) {
                draw_float(&mut insts, &mut draws, &mut outside);
                float_done = true;
            }
            if tiles.is_empty() || *opacity <= 0.0 {
                continue;
            }
            let page_of = |i: usize| (tiles[i].0.exp, tiles[i].0.page, tiles[i].3.as_ref().map(|(c, _)| (c.exp, c.page)));
            let mut order: Vec<usize> = (0..tiles.len()).collect();
            // (Usually every tile of a layer is on one page: then there is nothing to sort.)
            if (1..tiles.len()).any(|i| page_of(i) != page_of(0)) {
                order.sort_by_key(|&i| page_of(i));
            }
            for i in order {
                let (slot, rect, tex, coarser) = &tiles[i];
                let q = match coarser {
                    Some((c, share)) if view.linear && *share > 0.0 => [c.layer as f32, share.min(1.0), 0.0, 0.0],
                    _ => [0.0; 4],
                };
                let partner = coarser.as_ref().filter(|_| q[1] > 0.0).map(|(c, _)| (c.exp, c.page));
                let inst = GpuInst { rect: *rect, tex: *tex, p: [slot.layer as f32, *opacity, XFORM_TILES, smooth_flag], q };
                push(&mut insts, &mut draws, inst, Source::Atlas(slot.exp, slot.page, partner), view.linear);
            }
        }
        if !float_done {
            draw_float(&mut insts, &mut draws, &mut outside);
        }
        let finish = frame.finish.map(|f| f.uniform(view.scale));
        let shape = frame.finish.map_or(ShapeUniform::NONE, |f| f.shape_uniform());

        // Nothing changed since the last frame: GTK gets the same texture (no damage, no work).
        let generation = self.lists.borrow().generation;
        let same_layers = self.last.as_ref().is_some_and(|last| {
            last.view == view && last.xf == xf && last.generation == generation && last.insts == insts && last.draws == draws
        });
        if same_layers && let Some(last) = &self.last && last.finish == finish {
            if !OFFSCREEN_FRAMES.load(Ordering::Relaxed) {
                last.unshown.store(false, Ordering::Release); // on screen now: it rests again
            }
            return Some(last.texture.clone());
        }
        // Finished, the layers are composited into a private image that is kept: when only the
        // finish changed (the checker fading), that composite is not redone.
        let mut recomposite = true;
        if finished {
            let fits = self.content.as_ref().is_some_and(|c| (c.2, c.3) == (width, height));
            if !fits {
                let texture = self.context.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("inku canvas layers"),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                self.content = Some((texture, view, width, height));
            }
            recomposite = !(fits && same_layers && self.last.as_ref().is_some_and(|l| l.finish.is_some()));
        }

        let target_index = self.acquire_target(width, height)?;
        let device = &self.context.device;
        let queue = &self.context.queue;

        let (uv0, uvdx, uvdy) = view.uv_basis();
        let uniform = FrameUniform { size: [lw, lh], scale: view.scale, pad0: 0.0, uv0, uvdx, uvdy, pad1: [0.0; 2], xf, shape };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let needed = (insts.len().max(1) * std::mem::size_of::<GpuInst>()) as u64;
        if self.instances.is_none() || self.instance_capacity < needed {
            let capacity = needed.next_power_of_two().max(64 * 1024);
            self.instances = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku canvas instances"),
                size: capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.instance_capacity = capacity;
        }
        let instances = self.instances.as_ref()?;
        if !insts.is_empty() {
            queue.write_buffer(instances, 0, bytemuck::cast_slice(&insts));
        }
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku canvas frame"),
            layout: &self.frame_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instances.as_entire_binding() },
            ],
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku canvas frame") });
        // Every draw of `list`, in order, with the compositor.
        let composite = |pass: &mut wgpu::RenderPass<'_>, list: &[Draw]| {
            pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &frame_bind, &[]);
            // Always the linear sampler: the shader picks the filter itself (`fs`).
            for &(source, _, first, count) in list {
                let (bind, coarser) = match source {
                    Source::Atlas(exp, page, partner) => {
                        let Some(page) = self.pages[exp as usize].get(page as usize) else { continue };
                        let coarser = match partner {
                            Some((exp, page)) => {
                                let Some(page) = self.pages[exp as usize].get(page as usize) else { continue };
                                &page.linear
                            }
                            None => &page.linear, // (bound, never sampled)
                        };
                        (&page.linear, coarser)
                    }
                    Source::Float => {
                        let Some((_, _, linear_bind)) = self.float.as_ref() else { continue };
                        (linear_bind, linear_bind)
                    }
                };
                pass.set_bind_group(1, bind, &[]);
                pass.set_bind_group(2, coarser, &[]);
                pass.draw(0..6, first..first + count);
            }
        };
        let begin = |encoder: &'_ mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &'static str| {
            encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime()
        };
        let target_view = &self.targets[target_index].view;
        match (&finish, &self.content) {
            (Some(finish), Some((_, content_view, _, _))) => {
                if recomposite {
                    let mut pass = begin(&mut encoder, content_view, "inku canvas composite");
                    composite(&mut pass, &draws);
                }
                queue.write_buffer(&self.finish_uniform, 0, bytemuck::bytes_of(finish));
                let finish_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inku canvas finish"),
                    layout: &self.finish_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.finish_uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(content_view) },
                    ],
                });
                let mut pass = begin(&mut encoder, target_view, "inku canvas finish");
                pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
                pass.set_pipeline(&self.finish_pipeline);
                pass.set_bind_group(0, &finish_bind, &[]);
                pass.draw(0..3, 0..1);
                composite(&mut pass, &outside);
            }
            _ => {
                let mut pass = begin(&mut encoder, target_view, "inku canvas composite");
                composite(&mut pass, &draws);
            }
        }
        let commands = encoder.finish();
        if let Some(error) = pollster::block_on(scope.pop()) {
            inku_diag::log::warn(format!("GPU canvas frame failed ({error}); back to the GSK tile path"));
            return None;
        }
        // GTK reads the image as soon as it has the texture: the composite must be finished
        // first (fenced on the GPU, or waited for here: `FrameFence`).
        if let Err(why) = self.fence.submit(commands, &self.targets[target_index]) {
            inku_diag::log::warn(format!("GPU canvas frame {why}; back to the GSK tile path"));
            return None;
        }

        let target = &mut self.targets[target_index];
        match target.hand_to_gtk(&self.display, self.tick) {
            Ok(texture) => {
                let unshown = target.unshown.clone();
                self.last = Some(LastFrame { view, xf, insts, draws, generation, finish, texture: texture.clone(), unshown });
                Some(texture)
            }
            Err(error) => {
                inku_diag::log::warn(format!("GTK refused the GPU canvas image ({error}); back to the GSK tile path"));
                None
            }
        }
    }

    /// Show `texture` as the floating transform picture from now on (uploaded once per picture:
    /// `id` names it, and the same id again does nothing).
    pub(crate) fn set_float(&mut self, id: u64, texture: &gdk::Texture) -> bool {
        if self.float.as_ref().is_some_and(|f| f.0 == id) {
            return true;
        }
        let (w, h) = (texture.width().max(1) as u32, texture.height().max(1) as u32);
        let limit = self.context.device.limits().max_texture_dimension_2d;
        if w > limit || h > limit {
            return false;
        }
        let mut downloader = gdk::TextureDownloader::new(texture);
        downloader.set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);
        let (bytes, stride) = downloader.download_bytes();
        let device = &self.context.device;
        let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku floating transform picture"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.context.queue.write_texture(
            gpu_texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride as u32), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let view = gpu_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let bind = |sampler: &wgpu::Sampler| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku floating picture"),
                layout: &self.atlas_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                ],
            })
        };
        let linear = bind(&self.linear);
        self.float = Some((id, gpu_texture, linear));
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Forget the floating picture (the transform ended).
    pub(crate) fn clear_float(&mut self) {
        self.float = None;
    }

    /// The image the last composite drew (RGBA, width, height): verification only.
    /// The layers as last composited (before any finish: what the document should look like).
    pub(crate) fn read_last_frame(&self) -> Option<(Vec<u8>, u32, u32)> {
        if self.last.as_ref().is_some_and(|l| l.finish.is_some())
            && let Some((texture, _, w, h)) = &self.content
        {
            return Some((read_image(&self.context, texture, *w, *h), *w, *h));
        }
        let index = self.targets.iter().enumerate().max_by_key(|(_, t)| t.age)?.0;
        let t = &self.targets[index];
        Some((self.read_target(index), t.width, t.height))
    }
}
