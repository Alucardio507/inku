//! The GPU canvas compositor: every visible tile of every layer is drawn by wgpu into ONE image,
//! which GTK shows as a single zero-copy texture (a dmabuf shared between the two).
//!
//! Why: GTK's scene graph (GSK) re-walks and re-renders every node on every frame. A canvas drawn
//! as one textured node per tile per layer costs GTK several milliseconds per frame on big
//! canvases (thousands of nodes), and every tile edited by the brush became a brand-new GDK
//! texture that GSK had to import again. At 240 Hz the whole frame has 4.2 ms. Here:
//!
//! * Tile pictures live in GPU texture atlases (2D array textures, one family per mip level),
//!   uploaded once and then patched in place with only the rectangle a stroke changed.
//! * One render pass composites the layers (premultiplied "over", with layer opacity) into a
//!   window-sized image. GTK gets one `GdkDmabufTexture` node instead of thousands of nodes.
//! * A frame whose picture did not change hands GTK the very same texture again, so GTK's
//!   damage tracking sees nothing new and the compositor has nothing to do.
//! * The canvas's own look is finished here too (`FINISH_WGSL`): the transparent-canvas fill,
//!   the fading checker and the outline (`CanvasShape`, a signed distance in `SHAPE_WGSL`, so
//!   any shape can be added), with one antialiased edge. The layers are composited into a kept
//!   image only when they change; the finish is one cheap pass over it.
//!
//! The shared image is allocated by Vulkan itself (linear, exportable as a dmabuf) on the
//! same device as the brush engine. If anything needed is missing (not Vulkan, no dmabuf export,
//! GTK cannot import the format) the canvas keeps using the GSK tile path, unchanged.
//! `INKU_GPU_CANVAS=0` switches the compositor off.
//!
//! ## The GPU side of the document
//!
//! Layers: `doc.rs` owns the pixels (authoritative, undoable, saved); `render.rs`
//! (`TileTextureCache`) decides which pictures must exist and keeps their bookkeeping
//! (revisions, damage serials); this module owns the GPU memory and the GPU work. It knows
//! nothing about documents, only slots, frames and brush outputs.
//!
//! * Level 0 of the atlas holds *resident* full-resolution copies of the tiles being edited (of
//!   every tile, under full residency: see `render.rs`), gutters included. Edits patch them with
//!   only the changed rectangle; zoomed-out pictures are reduced from them GPU to GPU
//!   (`reduce_resident`; Lanczos3 or the hard centre sample).
//! * A GPU stroke's results are written straight into those copies (`scatter_brush`), so a dab
//!   shows in the frame it was painted; the readback still writes the same pixels into the
//!   document. While that is pending the tiles are *ahead* of the document, and the cache never
//!   overwrites them from the document's older pixels (see `render::GpuAhead`).
//!
//! Invariants that keep it correct (each has a test or a verification mode):
//!
//! * An image GTK may still be reading is never drawn into (`acquire_target`: dmabuf fences
//!   plus a rest period).
//! * A slot with an upload on its way cannot be freed and reused (`StagedCopy` holds it).
//! * Uploads land before any GPU work that reads them (`flush_uploads` runs first in
//!   `render`, `reduce_*` and `scatter_brush`; big uploads flush the staged ones before going).
//! * Ahead tiles match the document once their stroke's readbacks are in: `INKU_BENCH_VERIFY=1`
//!   checks every one, gutters included, at the end of every GPU stroke, and the other resident
//!   copies (a sample of up to 2048) at the end of every scenario.
//!
//! Files: the compositor and its setup here; `target` (the shared images and their fences),
//! `atlas` (tile slots, uploads, readback), `frame` (compositing a frame), `reduce` (GPU-to-GPU
//! work on resident tiles), `merge` (the layers of a tile position stacked into one picture),
//! `flat` (a layer as one flat picture, for the effects), `selection` (the selection overlay
//! shader), `pictures` (the references window's wall of pictures).

use inku_gpu::GpuContext;
use inku_gpu::util::{sampler_entry, storage_entry, texture_entry, uniform_entry};
use ash::vk;
use bytemuck::Zeroable;
use gtk4::{gdk, glib};
use gtk4::prelude::*;
use std::cell::RefCell;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

mod target;
mod atlas;
mod reduce;
mod merge;
mod flat;
mod frame;
mod selection;
mod pictures;
#[cfg(test)]
mod tests;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

pub use self::{atlas::*, frame::*, reduce::*, target::*};
pub use self::merge::{MergeJob, MergeLayer, MergeSource};
pub use self::pictures::{PictureDraw, PictureFrame, PictureLevel, PictureMark, PictureSlot, Pictures, PICTURE_SIDES};
pub use self::selection::{Band, Coverage, EDGE_BINS, EdgeDraw, Overlay, PulseDraw, SelectionOverlay};

/// The device and the display whose GTK can show its images, unless that is switched off.
fn shared_device() -> Result<(Arc<GpuContext>, gdk::Display), String> {
    if matches!(std::env::var("INKU_GPU_CANVAS").as_deref(), Ok("0") | Ok("off") | Ok("false")) {
        return Err("switched off by INKU_GPU_CANVAS".into());
    }
    let context = inku_gpu::shared_context().ok_or("no GPU device")?;
    let display = gdk::Display::default().ok_or("no display")?;
    if !display.dmabuf_formats().contains(DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR) {
        return Err("GTK cannot import linear RGBA dmabufs on this display".into());
    }
    Ok((context, display))
}

// ---- the compositor ---------------------------------------------------------------------------

pub struct GpuCanvas {
    context: Arc<GpuContext>,
    /// The device's mip filters (`gpu_mip::kernels`), kept: the reductions ask on every call.
    mips: Arc<inku_mip::Pipelines>,
    display: gdk::Display,
    pipeline: wgpu::RenderPipeline,
    frame_layout: wgpu::BindGroupLayout,
    atlas_layout: wgpu::BindGroupLayout,
    linear: wgpu::Sampler,
    uniform: wgpu::Buffer,
    instances: Option<wgpu::Buffer>,
    instance_capacity: u64,
    /// Atlas pages per family (mip exponent, side = BUF >> exp; or `SOURCE`).
    pages: [Pages; FAMILIES],
    lists: Rc<RefCell<FreeLists>>,
    targets: Vec<Target>,
    /// What the last frame drew, and the GTK texture it produced (reused while nothing changes).
    last: Option<LastFrame>,
    /// The finish pass (see `FINISH_WGSL`), its uniform, and the private image the layers are
    /// composited into when a frame is finished (kept: the finish alone redoes only that pass).
    finish_pipeline: wgpu::RenderPipeline,
    finish_layout: wgpu::BindGroupLayout,
    finish_uniform: wgpu::Buffer,
    content: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    page_layers: u32,
    /// Size of the device's largest device-local memory heap (video memory), 0 if unknown.
    device_local: u64,
    /// What one layer of a level-0 atlas page costs in video memory (see `level0_tile_bytes`).
    level0_layer_bytes: u64,
    /// The same for a layer source (see `source_tile_bytes`).
    source_layer_bytes: u64,
    tick: u64,
    /// Uploads waiting for `flush_uploads`: their bytes (rows padded for the copy) and where
    /// each goes.
    staged: Vec<u8>,
    /// Reused for `upload_window`: the part of a tile picture being built.
    window_scratch: Vec<u32>,
    copies: Vec<StagedCopy>,
    staging: Option<wgpu::Buffer>,
    /// Big tile pictures are put together straight in queued writes to this buffer (see
    /// `upload_window`); `window_used` bytes of it are waiting for `flush_uploads`.
    window_buf: Option<wgpu::Buffer>,
    window_used: u64,
    /// The floating transform picture: its identity and its bind group.
    float: Option<(u64, wgpu::Texture, wgpu::BindGroup)>,
    /// Writes brush results into resident tiles (None: unsupported on this device).
    scatter: Option<wgpu::ComputePipeline>,
    /// The shader-drawn selection overlay, made on first use (`overlay_failed`: it cannot be).
    overlay: Option<SelectionOverlay>,
    overlay_failed: bool,
    /// The layer merge (see `merge`), made on first use (`merge_failed`: it cannot be).
    merge: Option<merge::Merge>,
    merge_failed: bool,
    /// Layers as flat pictures for the effects (see `flat`), made on first use.
    flat: Option<flat::Flat>,
    flat_failed: bool,
    /// Commands recorded but not sent yet (the layer merge's, `merge_pending`): they go first in
    /// the canvas's next submit (`submit`, the reduce's, the frame's), so a merge costs no submit
    /// of its own (each is about 0.1 ms of the UI thread). A queue write (`write_texture`,
    /// `write_buffer`) lands before every command buffer of the submit it goes with, so writing
    /// into atlas pages directly, or into the merge's buffers again, sends them first
    /// (`flush_pending`).
    pending: Vec<wgpu::CommandBuffer>,
    merge_pending: bool,
    /// Makes each frame's image safe for GTK to read (see `FrameFence`).
    fence: FrameFence,
}

impl GpuCanvas {
    /// The commands waiting to be sent (see `pending`), taken to go first in a submit.
    pub(crate) fn take_pending(&mut self) -> Vec<wgpu::CommandBuffer> {
        self.merge_pending = false;
        std::mem::take(&mut self.pending)
    }

    /// Submit `commands` after the ones waiting (see `pending`).
    pub(crate) fn submit(&mut self, label: &'static str, detail: String, commands: wgpu::CommandBuffer) -> wgpu::SubmissionIndex {
        let mut all = self.take_pending();
        let detail = if all.is_empty() { detail } else { format!("{detail}, with {} queued commands (merges) first", all.len()) };
        all.push(commands);
        self.context.submit_with(label, detail, all)
    }

    /// Send the commands waiting (see `pending`), if any.
    pub(crate) fn flush_pending(&mut self) {
        if !self.pending.is_empty() {
            let all = self.take_pending();
            self.context.submit("canvas queued merges", all);
        }
    }

    /// The compositor, if the GPU, the driver and GTK can all do it (the reason goes to the log
    /// otherwise).
    pub fn new() -> Option<GpuCanvas> {
        match Self::try_new() {
            Ok(canvas) => {
                inku_diag::log::info(format!(
                    "GPU canvas compositor on: tiles composited by wgpu, shown as one dmabuf texture ({})",
                    if canvas.fence.on() { "frames fenced on the GPU" } else { "the CPU waits for each frame" }
                ));
                Some(canvas)
            }
            Err(reason) => {
                inku_diag::log::note(format!("GPU canvas off: {reason}; using the GSK tile path"));
                None
            }
        }
    }

    fn try_new() -> Result<GpuCanvas, String> {
        let (context, display) = shared_device()?;
        let device = &context.device;
        // Probe: one small exportable image must work before anything is switched over.
        let probe = create_target(device, 64, 64, SharedFormat::RGBA8).map_err(|e| format!("the Vulkan device cannot export a dmabuf image: {e}"))?;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku canvas compositor"),
            source: wgpu::ShaderSource::Wgsl(format!("{SHAPE_WGSL}{SHADER}").into()),
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas frame"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                // (The fragment stage reads its instance too: clip mode and atlas layer.)
                storage_entry(1, wgpu::ShaderStages::VERTEX_FRAGMENT, true),
            ],
        });
        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas atlas"),
            entries: &[
                texture_entry(0, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2Array, true),
                sampler_entry(1, wgpu::ShaderStages::FRAGMENT),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku canvas compositor"),
            bind_group_layouts: &[Some(&frame_layout), Some(&atlas_layout), Some(&atlas_layout)],
            immediate_size: 0,
        });
        let premultiplied_over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inku canvas compositor"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState { color: premultiplied_over, alpha: premultiplied_over }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let finish_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku canvas finish"),
            source: wgpu::ShaderSource::Wgsl(format!("{SHAPE_WGSL}{FINISH_WGSL}").into()),
        });
        let finish_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas finish"),
            entries: &[
                uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                texture_entry(1, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2, false),
            ],
        });
        let finish_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku canvas finish"),
            bind_group_layouts: &[Some(&finish_layout)],
            immediate_size: 0,
        });
        let finish_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inku canvas finish"),
            layout: Some(&finish_pipeline_layout),
            vertex: wgpu::VertexState { module: &finish_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &finish_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                // (It writes every pixel: no blending.)
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let finish_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku canvas finish uniform"),
            size: std::mem::size_of::<FinishUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = |filter: wgpu::FilterMode, label: &str| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            })
        };
        let linear = sampler(wgpu::FilterMode::Linear, "inku canvas linear");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku canvas frame uniform"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("compositor pipeline failed ({error})"));
        }
        // Optional: without it, brush results reach the screen through the readback only.
        let scatter_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let scatter_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku brush scatter into resident tiles"),
            source: wgpu::ShaderSource::Wgsl(SCATTER_SHADER.into()),
        });
        let scatter = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("inku brush scatter into resident tiles"),
            layout: None,
            module: &scatter_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let scatter = match pollster::block_on(scatter_scope.pop()) {
            None => Some(scatter),
            Some(error) => {
                inku_diag::log::warn(format!("GPU brush-to-canvas path unavailable ({error}); strokes show through the readback"));
                None
            }
        };
        let page_layers = PAGE_LAYERS.min(device.limits().max_texture_array_layers).max(1);
        let device_local = device_local_bytes(device).unwrap_or(0);
        let level0_layer_bytes = page_layer_bytes(device, inku_doc::BUF as u32, page_layers).unwrap_or_else(level0_texel_bytes);
        let source_layer_bytes = page_layer_bytes(device, inku_doc::TILE as u32, page_layers).unwrap_or_else(source_texel_bytes);
        inku_diag::log::fact(
            "gpu_device_local_memory",
            format!("{}; a full-resolution atlas tile takes {} KiB", inku_diag::perf::format_bytes(device_local), level0_layer_bytes >> 10),
        );
        Ok(GpuCanvas {
            fence: FrameFence::new(context.clone()),
            mips: inku_mip::kernels(&context),
            context,
            display,
            pipeline,
            frame_layout,
            atlas_layout,
            linear,
            uniform,
            instances: None,
            instance_capacity: 0,
            pages: Default::default(),
            lists: Rc::new(RefCell::new(FreeLists::default())),
            targets: vec![probe],
            last: None,
            finish_pipeline,
            finish_layout,
            finish_uniform,
            content: None,
            page_layers,
            device_local,
            level0_layer_bytes,
            source_layer_bytes,
            tick: 0,
            staged: Vec::new(),
            window_scratch: Vec::new(),
            copies: Vec::new(),
            staging: None,
            window_buf: None,
            window_used: 0,
            float: None,
            scatter,
            overlay: None,
            overlay_failed: false,
            merge: None,
            merge_failed: false,
            flat: None,
            flat_failed: false,
            pending: Vec::new(),
            merge_pending: false,
        })
    }

    /// Bumped by every slot allocation, release and upload.
    pub fn generation(&self) -> u64 {
        self.lists.borrow().generation
    }

    /// GPU memory held by the atlases and output images, for the diagnostic log.
    pub fn memory_bytes(&self) -> u64 {
        let pages: u64 = (0..FAMILIES)
            .map(|exp| {
                let side = slot_side(exp as u8) as u64;
                self.pages[exp].held() as u64 * side * side * 4 * self.page_layers as u64
            })
            .sum();
        let targets: u64 = self.targets.iter().map(|t| t.stride as u64 * t.height as u64).sum();
        pages + targets
    }
}
