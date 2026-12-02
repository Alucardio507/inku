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
//!
//! The shared image is allocated by Vulkan itself (linear, exportable as a dmabuf) on the
//! same device as the brush engine. If anything needed is missing (not Vulkan, no dmabuf export,
//! GTK cannot import the format) the canvas keeps using the GSK tile path, unchanged.
//! `INKU_GPU_CANVAS=0` switches the compositor off.

use crate::gpu::GpuContext;
use ash::vk;
use gtk4::{gdk, glib};
use gtk4::prelude::*;
use std::cell::RefCell;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// DRM fourcc "AB24": bytes R, G, B, A in memory, i.e. `Rgba8Unorm`.
const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
const DRM_FORMAT_MOD_LINEAR: u64 = 0;
/// Uploads at least this big skip the staging batch (see `GpuCanvas::upload`).
const DIRECT_UPLOAD_BYTES: u32 = 64 * 1024;
/// Array layers per atlas page.
const PAGE_LAYERS: u32 = 256;
/// Shared output images kept normally (GTK may still be drawing with several recent ones).
const MAX_TARGETS: usize = 12;
/// An image GTK released is not drawn into again for this long (µs): GTK's own GPU work with
/// it may still be in flight (GSK keeps a few frames queued).
const REUSE_AFTER_US: i64 = 40_000;
/// How long a frame may wait for its own composite before giving up on the GPU path.
const WAIT_LIMIT: std::time::Duration = std::time::Duration::from_millis(250);

const SHADER: &str = r#"
struct Frame {
    size: vec2<f32>,
    scale: f32,
    pad0: f32,
    uv0: vec2<f32>,
    uvdx: vec2<f32>,
    uvdy: vec2<f32>,
    pad1: vec2<f32>,
};

// Every instance is a rectangle of its own "source space" (screen pixels for upright tiles,
// canvas pixels for tiles of a freely rolled view, the picture's own pixels for the floating
// transform), drawn through its own affine map onto the screen.
struct Inst {
    rect: vec4<f32>,    // x0, y0, x1, y1 (source space): what is drawn
    tex: vec4<f32>,     // x, y, w, h (source space): where the whole texture lies
    m: vec4<f32>,       // source -> screen, linear part: (m.x, m.y) = image of x, (m.z, m.w) = of y
    t_mode: vec4<f32>,  // screen translation (x, y); clip mode (0 none, 1 inside, 2 outside); uv mode (0 frame basis, 1 straight)
    cm: vec4<f32>,      // source -> canvas, linear part (for the clip)
    ct_lo: vec4<f32>,   // canvas translation (x, y); atlas layer; opacity
    clip: vec4<f32>,    // canvas-space clip rectangle x0, y0, x1, y1
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(1) @binding(0) var atlas: texture_2d_array<f32>;
@group(1) @binding(1) var samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) canvas: vec2<f32>,
    @location(2) @interpolate(flat) index: u32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let inst = insts[ii];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let c = corners[vi];
    let p = mix(inst.rect.xy, inst.rect.zw, c);
    let local = (p - inst.tex.xy) / inst.tex.zw;
    var out: VOut;
    if inst.t_mode.w > 0.5 {
        out.uv = local;
    } else {
        out.uv = frame.uv0 + local.x * frame.uvdx + local.y * frame.uvdy;
    }
    let screen = inst.m.xy * p.x + inst.m.zw * p.y + inst.t_mode.xy;
    out.canvas = inst.cm.xy * p.x + inst.cm.zw * p.y + inst.ct_lo.xy;
    out.pos = vec4<f32>(screen.x / frame.size.x * 2.0 - 1.0, 1.0 - screen.y / frame.size.y * 2.0, 0.0, 1.0);
    out.index = ii;
    return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let inst = insts[in.index];
    let mode = inst.t_mode.z;
    if mode > 0.5 {
        let inside = all(in.canvas >= inst.clip.xy) && all(in.canvas < inst.clip.zw);
        if (mode < 1.5 && !inside) || (mode > 1.5 && inside) {
            discard;
        }
    }
    return textureSampleLevel(atlas, samp, in.uv, i32(inst.ct_lo.z), 0.0) * inst.ct_lo.w;
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    size: [f32; 2],
    scale: f32,
    pad0: f32,
    uv0: [f32; 2],
    uvdx: [f32; 2],
    uvdy: [f32; 2],
    pad1: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
struct GpuInst {
    rect: [f32; 4],
    tex: [f32; 4],
    m: [f32; 4],
    t_mode: [f32; 4],
    cm: [f32; 4],
    ct_lo: [f32; 4],
    clip: [f32; 4],
}

// ---- atlas slots ------------------------------------------------------------------------------

/// Free slots per (mip exponent): (page, layer).
#[derive(Default)]
struct FreeLists {
    free: [Vec<(u16, u16)>; 5],
    /// Slots handed out or returned since the last composite: the picture may have changed.
    generation: u64,
}

/// One tile picture's home in an atlas. Dropping it returns the slot.
pub(crate) struct GpuSlot {
    exp: u8,
    page: u16,
    layer: u16,
    lists: Rc<RefCell<FreeLists>>,
}

impl Drop for GpuSlot {
    fn drop(&mut self) {
        if let Ok(mut lists) = self.lists.try_borrow_mut() {
            lists.free[self.exp as usize].push((self.page, self.layer));
            lists.generation = lists.generation.wrapping_add(1);
        }
    }
}

struct Page {
    texture: wgpu::Texture,
    /// Bind groups with the nearest and the linear sampler.
    nearest: wgpu::BindGroup,
    linear: wgpu::BindGroup,
}

// ---- shared output images ---------------------------------------------------------------------

struct Target {
    /// Kept alive with the view; read back directly only by the tests.
    #[cfg_attr(not(test), allow(dead_code))]
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    fd: OwnedFd,
    stride: u32,
    offset: u32,
    width: u32,
    height: u32,
    /// GTK still holds a texture made from this image.
    busy: Arc<AtomicBool>,
    /// When GTK released it (monotonic µs; 0 = never handed out).
    released: Arc<AtomicU64>,
    /// Frames since it was last used (the oldest is recycled first).
    age: u64,
}

impl Target {
    /// GTK released it and it has rested long enough for GTK's last frame with it to finish.
    fn reusable(&self, now: i64) -> bool {
        if self.busy.load(Ordering::Acquire) {
            return false;
        }
        let released = self.released.load(Ordering::Acquire) as i64;
        released == 0 || now - released >= REUSE_AFTER_US
    }
}

/// Wait up to `timeout_ms` until every fence on the dmabuf has signalled (readers and writers:
/// what a writer must wait for). True when it is idle. Drivers that attach no implicit fences
/// make this a no-op (then `REUSE_AFTER_US` is what protects the image).
fn wait_dmabuf_idle(fd: &OwnedFd, timeout_ms: i32) -> bool {
    #[repr(C)]
    struct ExportSyncFile {
        flags: u32,
        fd: i32,
    }
    const DMA_BUF_SYNC_WRITE: u32 = 2;
    // _IOWR('b', 2, struct dma_buf_export_sync_file)
    const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::c_ulong = 0xC008_6202;
    let mut request = ExportSyncFile { flags: DMA_BUF_SYNC_WRITE, fd: -1 };
    // SAFETY: a valid dmabuf fd and a correctly laid out request; the kernel fills `fd`.
    let result = unsafe { libc::ioctl(fd.as_raw_fd(), DMA_BUF_IOCTL_EXPORT_SYNC_FILE as _, &mut request) };
    if result != 0 || request.fd < 0 {
        return true; // (an old kernel: nothing to wait on here)
    }
    // SAFETY: the kernel handed us this new fd; we own it from here.
    let sync = unsafe { OwnedFd::from_raw_fd(request.fd) };
    let mut poll = libc::pollfd { fd: sync.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    // SAFETY: one valid pollfd.
    let ready = unsafe { libc::poll(&mut poll, 1, timeout_ms) };
    ready > 0
}

/// Allocate a linear, dmabuf-exportable RGBA8 image on wgpu's own Vulkan device and wrap it as a
/// wgpu texture. Returns None if the driver cannot do it.
fn create_target(device: &wgpu::Device, width: u32, height: u32) -> Result<Target, &'static str> {
    use wgpu::hal::api::Vulkan;
    // SAFETY: everything below uses the raw Vulkan device wgpu created, following the Vulkan
    // spec; the image and memory are handed to wgpu-hal, which owns and frees them.
    unsafe {
        let hal_device = device.as_hal::<Vulkan>().ok_or("not a Vulkan device")?;
        let raw = hal_device.raw_device();
        let instance = hal_device.shared_instance().raw_instance();
        let physical = hal_device.raw_physical_device();
        if !hal_device.enabled_device_extensions().contains(&ash::khr::external_memory_fd::NAME)
            || !hal_device.enabled_device_extensions().contains(&ash::ext::external_memory_dma_buf::NAME)
        {
            return Err("dmabuf export extensions missing");
        }

        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        // Can this image be made exportable as a dmabuf at all?
        // (dmabuf images are made with an explicit DRM format modifier: LINEAR, which every GPU
        // and every compositor can read.)
        let mut external_query = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut modifier_query = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(DRM_FORMAT_MOD_LINEAR)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(vk::Format::R8G8B8A8_UNORM)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .push_next(&mut external_query)
            .push_next(&mut modifier_query);
        let mut external_props = vk::ExternalImageFormatProperties::default();
        let extent = {
            let mut props = vk::ImageFormatProperties2::default().push_next(&mut external_props);
            if let Err(e) = instance.get_physical_device_image_format_properties2(physical, &query, &mut props) {
                crate::log::note(format!("GPU canvas: linear RGBA8 exportable image unsupported ({e:?})"));
                return Err("linear exportable RGBA8 images are not supported");
            }
            props.image_format_properties.max_extent
        };
        let features = external_props.external_memory_properties.external_memory_features;
        if !features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE) {
            return Err("images cannot be exported as dmabufs");
        }
        if width > extent.width || height > extent.height {
            return Err("image too large");
        }

        let mut external_info =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let modifiers = [DRM_FORMAT_MOD_LINEAR];
        let mut modifier_list = vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&modifiers);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_info)
            .push_next(&mut modifier_list);
        let image = raw.create_image(&info, None).map_err(|_| "vkCreateImage failed")?;
        let requirements = raw.get_image_memory_requirements(image);
        let memory_props = instance.get_physical_device_memory_properties(physical);
        let type_index = (0..memory_props.memory_type_count).find(|&i| {
            requirements.memory_type_bits & (1 << i) != 0
                && memory_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        let Some(type_index) = type_index else {
            raw.destroy_image(image, None);
            return Err("no device-local memory type");
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index)
            .push_next(&mut export)
            .push_next(&mut dedicated);
        let memory = match raw.allocate_memory(&alloc, None) {
            Ok(memory) => memory,
            Err(_) => {
                raw.destroy_image(image, None);
                return Err("vkAllocateMemory (exportable) failed");
            }
        };
        if raw.bind_image_memory(image, memory, 0).is_err() {
            raw.free_memory(memory, None);
            raw.destroy_image(image, None);
            return Err("vkBindImageMemory failed");
        }
        let fd_fns = ash::khr::external_memory_fd::Device::new(instance, raw);
        let fd = match fd_fns.get_memory_fd(
            &vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
        ) {
            Ok(fd) if fd >= 0 => OwnedFd::from_raw_fd(fd),
            _ => {
                raw.free_memory(memory, None);
                raw.destroy_image(image, None);
                return Err("vkGetMemoryFdKHR failed");
            }
        };
        let layout = raw.get_image_subresource_layout(
            image,
            vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT, mip_level: 0, array_layer: 0 },
        );
        let (Ok(stride), Ok(offset)) = (u32::try_from(layout.row_pitch), u32::try_from(layout.offset)) else {
            raw.free_memory(memory, None);
            raw.destroy_image(image, None);
            return Err("odd image layout");
        };

        let hal_desc = wgpu::hal::TextureDescriptor {
            label: Some("inku canvas output (dmabuf)"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUses::COLOR_TARGET | wgpu::TextureUses::COPY_SRC,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
        };
        let hal_texture =
            hal_device.texture_from_raw(image, &hal_desc, None, wgpu::hal::vulkan::TextureMemory::Dedicated(memory));
        drop(hal_device);
        let texture = device.create_texture_from_hal::<Vulkan>(
            hal_texture,
            &wgpu::TextureDescriptor {
                label: Some("inku canvas output (dmabuf)"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
            wgpu::TextureUses::UNINITIALIZED,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Target { texture, view, fd, stride, offset, width, height, busy: Arc::new(AtomicBool::new(false)), released: Arc::new(AtomicU64::new(0)), age: 0 })
    }
}

// ---- the compositor ---------------------------------------------------------------------------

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
/// texture lies (x, y, w, h), both in the frame's tile space (see `Frame::space`).
pub(crate) type FrameTile = (Rc<GpuSlot>, [f32; 4], [f32; 4]);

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
}

/// A draw call: what it samples (atlas page of a mip exponent, or the floating picture), whether
/// with the linear sampler, first instance and instance count.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    Atlas(u8, u16),
    Float,
}
type Draw = (Source, bool, u32, u32);

/// What the last composite drew, and the texture GTK got for it.
struct LastFrame {
    view: FrameView,
    insts: Vec<GpuInst>,
    draws: Vec<Draw>,
    generation: u64,
    texture: gdk::Texture,
}

impl Frame {
    pub(crate) fn is_empty(&self) -> bool {
        self.float.is_none() && self.layers.iter().all(|(_, tiles)| tiles.is_empty())
    }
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
    fn uv_basis(&self) -> ([f32; 2], [f32; 2], [f32; 2]) {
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

pub(crate) struct GpuCanvas {
    context: Arc<GpuContext>,
    display: gdk::Display,
    pipeline: wgpu::RenderPipeline,
    frame_layout: wgpu::BindGroupLayout,
    atlas_layout: wgpu::BindGroupLayout,
    nearest: wgpu::Sampler,
    linear: wgpu::Sampler,
    uniform: wgpu::Buffer,
    instances: Option<wgpu::Buffer>,
    instance_capacity: u64,
    /// Atlas pages per mip exponent (side = BUF >> exp).
    pages: [Vec<Page>; 5],
    lists: Rc<RefCell<FreeLists>>,
    targets: Vec<Target>,
    /// What the last frame drew, and the GTK texture it produced (reused while nothing changes).
    last: Option<LastFrame>,
    page_layers: u32,
    tick: u64,
    /// Uploads waiting for `flush_uploads`: their bytes (rows padded for the copy) and where
    /// each goes.
    staged: Vec<u8>,
    copies: Vec<StagedCopy>,
    staging: Option<wgpu::Buffer>,
    /// The floating transform picture: its identity and its bind groups (nearest, linear).
    float: Option<(u64, wgpu::Texture, wgpu::BindGroup, wgpu::BindGroup)>,
}

/// One staged upload: the rectangle (x, y, w, h) of slot (exp, page, layer), whose rows start at
/// `offset` in the staging bytes, `row` bytes apart.
struct StagedCopy {
    exp: u8,
    page: u16,
    layer: u16,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    offset: u64,
    row: u32,
}

impl GpuCanvas {
    /// The compositor, if the GPU, the driver and GTK can all do it (the reason goes to the log
    /// otherwise).
    pub(crate) fn new() -> Option<GpuCanvas> {
        match Self::try_new() {
            Ok(canvas) => {
                crate::log::info("GPU canvas compositor on: tiles composited by wgpu, shown as one dmabuf texture");
                Some(canvas)
            }
            Err(reason) => {
                crate::log::note(format!("GPU canvas off: {reason}; using the GSK tile path"));
                None
            }
        }
    }

    fn try_new() -> Result<GpuCanvas, String> {
        if matches!(std::env::var("INKU_GPU_CANVAS").as_deref(), Ok("0") | Ok("off") | Ok("false")) {
            return Err("switched off by INKU_GPU_CANVAS".into());
        }
        let context = crate::gpu::shared_context().ok_or("no GPU device")?;
        let display = gdk::Display::default().ok_or("no display")?;
        if !display.dmabuf_formats().contains(DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR) {
            return Err("GTK cannot import linear RGBA dmabufs on this display".into());
        }
        let device = &context.device;
        // Probe: one small exportable image must work before anything is switched over.
        let probe = create_target(device, 64, 64).map_err(|e| format!("the Vulkan device cannot export a dmabuf image: {e}"))?;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku canvas compositor"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    // (The fragment stage reads its instance too: clip mode and atlas layer.)
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas atlas"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku canvas compositor"),
            bind_group_layouts: &[Some(&frame_layout), Some(&atlas_layout)],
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
        let nearest = sampler(wgpu::FilterMode::Nearest, "inku canvas nearest");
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
        let page_layers = PAGE_LAYERS.min(device.limits().max_texture_array_layers).max(1);
        Ok(GpuCanvas {
            context,
            display,
            pipeline,
            frame_layout,
            atlas_layout,
            nearest,
            linear,
            uniform,
            instances: None,
            instance_capacity: 0,
            pages: Default::default(),
            lists: Rc::new(RefCell::new(FreeLists::default())),
            targets: vec![probe],
            last: None,
            page_layers,
            tick: 0,
            staged: Vec::new(),
            copies: Vec::new(),
            staging: None,
            float: None,
        })
    }

    /// A free slot for a tile picture of `side` x `side` texels (side = BUF >> exp).
    pub(crate) fn alloc(&mut self, exp: u8) -> Option<Rc<GpuSlot>> {
        let exp = exp.min(4);
        let free = self.lists.borrow_mut().free[exp as usize].pop();
        let (page, layer) = match free {
            Some(slot) => slot,
            None => {
                // A new page: its first layer is handed out, the rest go to the free list.
                let side = (crate::doc::BUF as u32) >> exp;
                let device = &self.context.device;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("inku canvas tile atlas"),
                    size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: self.page_layers },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    // (Storage: reduced tiles are written straight in by the GPU mip pass.)
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
                let bind = |sampler: &wgpu::Sampler| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku canvas atlas page"),
                        layout: &self.atlas_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                        ],
                    })
                };
                let (nearest, linear) = (bind(&self.nearest), bind(&self.linear));
                let pages = &mut self.pages[exp as usize];
                let page = u16::try_from(pages.len()).ok()?;
                pages.push(Page { texture, nearest, linear });
                let mut lists = self.lists.borrow_mut();
                // Hand out low layers first (pop takes from the back).
                lists.free[exp as usize].extend((1..self.page_layers as u16).rev().map(|l| (page, l)));
                (page, 0)
            }
        };
        self.lists.borrow_mut().generation += 1;
        Some(Rc::new(GpuSlot { exp, page, layer, lists: self.lists.clone() }))
    }

    /// Write `region` (x, y, w, h in texels; None = all) of a tile picture into its slot.
    pub(crate) fn upload(&mut self, slot: &GpuSlot, pixels: &[u8], region: Option<(i32, i32, i32, i32)>) {
        let side = (crate::doc::BUF as u32) >> slot.exp;
        let (x, y, w, h) = match region {
            Some((x, y, w, h)) => (x.max(0) as u32, y.max(0) as u32, w.max(0) as u32, h.max(0) as u32),
            None => (0, 0, side, side),
        };
        let (w, h) = (w.min(side.saturating_sub(x)), h.min(side.saturating_sub(y)));
        if w == 0 || h == 0 || pixels.len() < (side * side * 4) as usize {
            return;
        }
        // A big upload (a whole tile) goes straight to wgpu: one copy of its bytes. Small ones
        // (patches, stand-ins) are staged: all of a frame's go to the GPU in one buffer write
        // and one submit (`flush_uploads`); hundreds of small `write_texture` calls cost far more,
        // and copying big ones twice costs more than the call.
        if w * h * 4 >= DIRECT_UPLOAD_BYTES {
            // Staged copies were queued first: they must land first (a queue write runs before
            // the command buffers of the submit it rides with).
            self.flush_uploads();
            let Some(page) = self.pages[slot.exp as usize].get(slot.page as usize) else { return };
            let start = ((y * side + x) * 4) as usize;
            self.context.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels[start..],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(side * 4), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            crate::perf::texture_upload(w as u64 * h as u64 * 4);
            self.lists.borrow_mut().generation += 1;
            return;
        }
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let offset = self.staged.len() as u64;
        self.staged.resize(self.staged.len() + (row * h) as usize, 0);
        for r in 0..h {
            let src = (((y + r) * side + x) * 4) as usize;
            let dst = offset as usize + (r * row) as usize;
            self.staged[dst..dst + (w * 4) as usize].copy_from_slice(&pixels[src..src + (w * 4) as usize]);
        }
        self.copies.push(StagedCopy { exp: slot.exp, page: slot.page, layer: slot.layer, x, y, w, h, offset, row });
        crate::perf::texture_upload(w as u64 * h as u64 * 4);
        self.lists.borrow_mut().generation += 1;
    }

    /// Send the staged uploads to the GPU: one buffer write, one copy per tile, one submit.
    fn flush_uploads(&mut self) {
        if self.copies.is_empty() {
            return;
        }
        let device = &self.context.device;
        let bytes = (self.staged.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        if self.staging.as_ref().is_none_or(|b| b.size() < bytes) {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku canvas upload staging"),
                size: bytes.next_power_of_two().max(1 << 20),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let Some(staging) = self.staging.as_ref() else { return };
        self.staged.resize(bytes as usize, 0);
        self.context.queue.write_buffer(staging, 0, &self.staged);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku canvas uploads") });
        for copy in &self.copies {
            let Some(page) = self.pages[copy.exp as usize].get(copy.page as usize) else { continue };
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: staging,
                    layout: wgpu::TexelCopyBufferLayout { offset: copy.offset, bytes_per_row: Some(copy.row), rows_per_image: Some(copy.h) },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: copy.x, y: copy.y, z: copy.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: copy.w, height: copy.h, depth_or_array_layers: 1 },
            );
        }
        self.context.queue.submit(Some(encoder.finish()));
        self.staged.clear();
        self.copies.clear();
    }

    /// Whether `reduce_into` can be used (the device has the atlas mip pass).
    pub(crate) fn can_reduce(&self) -> bool {
        self.context.supports_atlas_mips()
    }

    /// Reduce full-resolution tile pixels by `factor` (Lanczos3) straight into `slots`, on the
    /// GPU, without reading anything back. All slots must be of the matching mip level. False if
    /// nothing was done (the caller then prepares the pixels itself).
    pub(crate) fn reduce_into(&mut self, slots: &[Rc<GpuSlot>], tiles: &[&[u32]], factor: u32) -> bool {
        if slots.is_empty() || slots.len() != tiles.len() {
            return false;
        }
        // Staged uploads into these slots are older than this: they must land first.
        self.flush_uploads();
        let exp = factor.trailing_zeros() as u8;
        if slots.iter().any(|slot| slot.exp != exp) {
            return false;
        }
        // One call per atlas page (they are separate textures).
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_by_key(|&i| slots[i].page);
        let mut start = 0;
        while start < order.len() {
            let page_index = slots[order[start]].page;
            let mut end = start;
            while end < order.len() && slots[order[end]].page == page_index {
                end += 1;
            }
            let Some(page) = self.pages[exp as usize].get(page_index as usize) else { return false };
            let group_tiles: Vec<&[u32]> = order[start..end].iter().map(|&i| tiles[i]).collect();
            let group_layers: Vec<u32> = order[start..end].iter().map(|&i| slots[i].layer as u32).collect();
            if !self.context.lanczos3_into_atlas(&group_tiles, factor, &page.texture, &group_layers) {
                return false;
            }
            start = end;
        }
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Reduce full-resolution tiles already in the atlas (`sources`, level 0) by `factor` into
    /// `targets` (of that level), GPU to GPU. False if nothing was done.
    pub(crate) fn reduce_resident(&mut self, targets: &[Rc<GpuSlot>], sources: &[Rc<GpuSlot>], factor: u32) -> bool {
        let exp = factor.trailing_zeros() as u8;
        if targets.is_empty()
            || targets.len() != sources.len()
            || targets.iter().any(|t| t.exp != exp)
            || sources.iter().any(|s| s.exp != 0)
        {
            return false;
        }
        // Pending uploads into the sources (the patch of this very edit) must land first.
        self.flush_uploads();
        let mut order: Vec<usize> = (0..targets.len()).collect();
        order.sort_by_key(|&i| (sources[i].page, targets[i].page));
        let mut start = 0;
        while start < order.len() {
            let (sp, tp) = (sources[order[start]].page, targets[order[start]].page);
            let mut end = start;
            while end < order.len() && sources[order[end]].page == sp && targets[order[end]].page == tp {
                end += 1;
            }
            let (Some(src), Some(dst)) = (self.pages[0].get(sp as usize), self.pages[exp as usize].get(tp as usize)) else {
                return false;
            };
            let src_layers: Vec<u32> = order[start..end].iter().map(|&i| sources[i].layer as u32).collect();
            let dst_layers: Vec<u32> = order[start..end].iter().map(|&i| targets[i].layer as u32).collect();
            if !self.context.lanczos3_atlas_to_atlas(&src.texture, &src_layers, factor, &dst.texture, &dst_layers) {
                return false;
            }
            start = end;
        }
        self.lists.borrow_mut().generation += 1;
        true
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
        let mut float_done = false;
        let draw_float = |insts: &mut Vec<GpuInst>, draws: &mut Vec<Draw>| {
            let Some((_, f)) = frame.float else { return };
            let [x0, y0, x1, y1] = f.rect;
            for (mode, opacity) in [(1.0, 1.0), (2.0, f.outside_opacity)] {
                if opacity <= 0.0 {
                    continue;
                }
                let inst = GpuInst {
                    rect: f.rect,
                    tex: [x0, y0, x1 - x0, y1 - y0],
                    m: f.to_screen.m,
                    t_mode: [f.to_screen.t[0], f.to_screen.t[1], mode, 1.0],
                    cm: f.to_canvas.m,
                    ct_lo: [f.to_canvas.t[0], f.to_canvas.t[1], 0.0, opacity],
                    clip: [0.0, 0.0, f.canvas[0], f.canvas[1]],
                };
                push(insts, draws, inst, Source::Float, f.linear);
            }
        };
        for (index, (opacity, tiles)) in frame.layers.iter().enumerate() {
            if !float_done && frame.float.is_some_and(|(after, _)| after == index) {
                draw_float(&mut insts, &mut draws);
                float_done = true;
            }
            if tiles.is_empty() || *opacity <= 0.0 {
                continue;
            }
            let mut order: Vec<usize> = (0..tiles.len()).collect();
            order.sort_by_key(|&i| (tiles[i].0.exp, tiles[i].0.page));
            for i in order {
                let (slot, rect, tex) = &tiles[i];
                let inst = GpuInst {
                    rect: *rect,
                    tex: *tex,
                    m: space.m,
                    t_mode: [space.t[0], space.t[1], 0.0, uv_mode],
                    cm: [1.0, 0.0, 0.0, 1.0],
                    ct_lo: [0.0, 0.0, slot.layer as f32, *opacity],
                    clip: [0.0; 4],
                };
                push(&mut insts, &mut draws, inst, Source::Atlas(slot.exp, slot.page), view.linear);
            }
        }
        if !float_done {
            draw_float(&mut insts, &mut draws);
        }

        // Nothing changed since the last frame: GTK gets the same texture (no damage, no work).
        let generation = self.lists.borrow().generation;
        if let Some(last) = &self.last
            && last.view == view
            && last.generation == generation
            && last.insts == insts
            && last.draws == draws
        {
            return Some(last.texture.clone());
        }

        let target_index = self.acquire_target(width, height)?;
        let device = &self.context.device;
        let queue = &self.context.queue;

        let (uv0, uvdx, uvdy) = view.uv_basis();
        let uniform = FrameUniform { size: [lw, lh], scale: view.scale, pad0: 0.0, uv0, uvdx, uvdy, pad1: [0.0; 2] };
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
        {
            let target = &self.targets[target_index];
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("inku canvas composite"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target.view,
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
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &frame_bind, &[]);
            for &(source, linear, first, count) in &draws {
                let bind = match source {
                    Source::Atlas(exp, page) => {
                        let Some(page) = self.pages[exp as usize].get(page as usize) else { continue };
                        if linear { &page.linear } else { &page.nearest }
                    }
                    Source::Float => {
                        let Some((_, _, nearest, linear_bind)) = self.float.as_ref() else { continue };
                        if linear { linear_bind } else { nearest }
                    }
                };
                pass.set_bind_group(1, bind, &[]);
                pass.draw(0..6, first..first + count);
            }
        }
        let submission = queue.submit(Some(encoder.finish()));
        if let Some(error) = pollster::block_on(scope.pop()) {
            crate::log::warn(format!("GPU canvas frame failed ({error}); back to the GSK tile path"));
            return None;
        }
        // GTK reads the image as soon as it has the texture: the composite must be finished.
        let waited = std::time::Instant::now();
        if device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(WAIT_LIMIT) }).is_err() {
            crate::log::warn("GPU canvas frame did not finish in time; back to the GSK tile path");
            return None;
        }
        crate::perf::canvas_composite(waited.elapsed().as_micros() as u64);

        let target = &mut self.targets[target_index];
        target.busy.store(true, Ordering::Release);
        target.age = self.tick;
        let busy = target.busy.clone();
        let released = target.released.clone();
        let builder = gdk::DmabufTextureBuilder::new()
            .set_display(&self.display)
            .set_width(target.width)
            .set_height(target.height)
            .set_fourcc(DRM_FORMAT_ABGR8888)
            .set_modifier(DRM_FORMAT_MOD_LINEAR)
            .set_premultiplied(true)
            .set_n_planes(1)
            .set_stride(0, target.stride)
            .set_offset(0, target.offset);
        // SAFETY: the fd stays open (owned by `target`) for as long as the target exists, and the
        // target is not reused or dropped while `busy` is set, i.e. until GTK releases the texture.
        let texture = unsafe { builder.set_fd(0, target.fd.as_raw_fd()).build_with_release_func(move || {
            released.store(glib::monotonic_time().max(1) as u64, Ordering::Release);
            busy.store(false, Ordering::Release);
        }) };
        match texture {
            Ok(texture) => {
                self.last = Some(LastFrame { view, insts, draws, generation, texture: texture.clone() });
                Some(texture)
            }
            Err(error) => {
                target.busy.store(false, Ordering::Release);
                crate::log::warn(format!("GTK refused the GPU canvas image ({error}); back to the GSK tile path"));
                None
            }
        }
    }

    /// Index of an output image of this size that GTK is done with (made if needed).
    ///
    /// GTK lets go of a texture when it has *submitted* its last frame that uses it, which may
    /// still be running on the GPU. Drawing into the image then would let GTK show a half-drawn
    /// canvas (cleared, upper layers missing): the flicker seen in big windows. So an image is
    /// only reused once (a) GTK released it, (b) it rested `REUSE_AFTER_US`, and (c) every
    /// fence attached to its dmabuf (GTK's reads, where the driver tracks them) has signalled.
    fn acquire_target(&mut self, width: u32, height: u32) -> Option<usize> {
        let now = glib::monotonic_time();
        // Images of another size are dropped once GTK lets go of them (the window was resized).
        self.targets.retain(|t| (t.width, t.height) == (width, height) || !t.reusable(now));
        let mut candidates: Vec<usize> = (0..self.targets.len())
            .filter(|&i| {
                let t = &self.targets[i];
                (t.width, t.height) == (width, height) && t.reusable(now)
            })
            .collect();
        candidates.sort_by_key(|&i| self.targets[i].age);
        for &index in &candidates {
            if wait_dmabuf_idle(&self.targets[index].fd, 0) {
                return Some(index);
            }
        }
        if self.targets.len() < MAX_TARGETS {
            let target = create_target(&self.context.device, width, height).ok()?;
            self.targets.push(target);
            return Some(self.targets.len() - 1);
        }
        // Every image is still in use: wait (briefly) for the oldest released one.
        if let Some(&index) = candidates.first() {
            wait_dmabuf_idle(&self.targets[index].fd, 20);
            return Some(index);
        }
        // GTK holds all of them: a new one, beyond the usual count, rather than a torn frame.
        let target = create_target(&self.context.device, width, height).ok()?;
        self.targets.push(target);
        Some(self.targets.len() - 1)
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
        let (nearest, linear) = (bind(&self.nearest), bind(&self.linear));
        self.float = Some((id, gpu_texture, nearest, linear));
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Forget the floating picture (the transform ended).
    pub(crate) fn clear_float(&mut self) {
        self.float = None;
    }

    /// Bumped by every slot allocation, release and upload.
    pub(crate) fn generation(&self) -> u64 {
        self.lists.borrow().generation
    }

    /// GPU memory held by the atlases and output images, for the diagnostic log.
    pub(crate) fn memory_bytes(&self) -> u64 {
        let pages: u64 = (0..5)
            .map(|exp| {
                let side = (crate::doc::BUF as u64) >> exp;
                self.pages[exp].len() as u64 * side * side * 4 * self.page_layers as u64
            })
            .sum();
        let targets: u64 = self.targets.iter().map(|t| t.stride as u64 * t.height as u64).sum();
        pages + targets
    }

    /// Read the last output image back (tests only).
    #[cfg(test)]
    fn read_target(&self, index: usize) -> Vec<u8> {
        let target = &self.targets[index];
        let device = &self.context.device;
        let row = (target.width * 4).next_multiple_of(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: row as u64 * target.height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: target.width, height: target.height, depth_or_array_layers: 1 },
        );
        self.context.queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = buffer.slice(..).get_mapped_range().expect("mapped");
        let mut out = Vec::with_capacity((target.width * target.height * 4) as usize);
        for y in 0..target.height {
            let start = (y * row) as usize;
            out.extend_from_slice(&data[start..start + (target.width * 4) as usize]);
        }
        out
    }
}

/// A plain glib handle type check (keeps `glib` used when tests are off).
#[allow(dead_code)]
fn _assert_types(_: glib::Bytes) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upright_view_maps_the_quad_straight_onto_the_texture() {
        let v = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        assert_eq!(v.uv_basis(), ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]));
    }

    #[test]
    fn mirrored_and_turned_views_map_corners_like_gsk() {
        // Mirrored left-right: the quad's left edge shows the texture's right edge.
        let m = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (1.0, 0.0), flip: (-1.0, 1.0), linear: false };
        assert_eq!(m.uv_basis(), ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]));
        // A quarter turn clockwise (GSK rotate 90): the quad's top-left shows the texture's bottom-left.
        let q = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (0.0, 1.0), flip: (1.0, 1.0), linear: false };
        assert_eq!(q.uv_basis(), ([0.0, 1.0], [0.0, -1.0], [1.0, 0.0]));
    }

    /// A GPU canvas on this machine, or None (no display / GPU / dmabuf export: the test skips).
    /// GTK may only be used from one thread, so the GTK-using tests run one at a time.
    fn test_canvas() -> Option<(GpuCanvas, std::sync::MutexGuard<'static, ()>)> {
        static GTK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let guard = GTK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::gpu::initialize_async();
        let started = std::time::Instant::now();
        while !crate::gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if !gtk4::is_initialized() && gtk4::init().is_err() {
            eprintln!("no display: skipping");
            return None;
        }
        match GpuCanvas::try_new() {
            Ok(canvas) => Some((canvas, guard)),
            // Skip only where the machine lacks what is needed; anything else is a real failure.
            Err(reason)
                if ["no GPU device", "no display", "cannot import", "cannot export"].iter().any(|r| reason.contains(r)) =>
            {
                eprintln!("no GPU canvas on this machine ({reason}): skipping");
                None
            }
            Err(reason) => panic!("the GPU canvas failed to start: {reason}"),
        }
    }

    /// Mips reduced straight into the atlas are the very texels the read-back GPU path makes.
    #[test]
    fn atlas_mips_match_the_read_back_gpu_filter() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        if !canvas.can_reduce() {
            eprintln!("no atlas mip pass: skipping");
            return;
        }
        let side = crate::doc::BUF as usize;
        // A busy, premultiplied test picture.
        let tile: Vec<u32> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as u32, (i / side) as u32);
                let a = ((x * 7 + y * 3) % 256) as u8;
                let c = |k: u32| (((x ^ y) * k) % 256) as u8;
                u32::from_ne_bytes([c(5).min(a), c(11).min(a), c(17).min(a), a])
            })
            .collect();
        for factor in [2u32, 4, 16] {
            let expected = crate::gpu::lanczos3_downsample_tiles(&[std::borrow::Cow::Borrowed(&tile[..])], factor)
                .expect("read-back path")
                .remove(0);
            // From uploaded pixels, and from a resident full-resolution copy: the same texels.
            let resident = canvas.alloc(0).unwrap();
            canvas.upload(&resident, crate::doc::as_bytes(&tile), None);
            let from_resident = canvas.alloc(factor.trailing_zeros() as u8).unwrap();
            assert!(canvas.reduce_resident(&[from_resident.clone()], &[resident.clone()], factor));
            let slot = canvas.alloc(factor.trailing_zeros() as u8).unwrap();
            assert!(canvas.reduce_into(&[slot.clone()], &[&tile[..]], factor));
            let dst = side / factor as usize;
            let edge = dst as f32;
            let frame = Frame {
                layers: vec![(1.0, vec![(slot.clone(), [0.0, 0.0, edge, edge], [0.0, 0.0, edge, edge])])],
                space: None,
                float: None,
            };
            let view = FrameView { size: (edge, edge), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
            canvas.render(view, &frame).expect("composite");
            let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
            let got = canvas.read_target(index);
            let want: Vec<u8> = expected.iter().flat_map(|p| p.to_ne_bytes()).collect();
            assert_eq!(got.len(), want.len());
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(differing, 0, "factor {factor}: {differing} bytes differ");
            let frame = Frame {
                layers: vec![(1.0, vec![(from_resident.clone(), [0.0, 0.0, edge, edge], [0.0, 0.0, edge, edge])])],
                space: None,
                float: None,
            };
            canvas.render(view, &frame).expect("composite");
            let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
            let got = canvas.read_target(index);
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(differing, 0, "factor {factor}, from the resident copy: {differing} bytes differ");
        }
    }

    /// The floating picture is full strength inside the canvas and faded outside it; tiles in
    /// canvas space go through the frame's affine map (here: a quarter turn).
    #[test]
    fn floating_picture_and_rolled_tiles() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let side = crate::doc::BUF as usize;
        // A tile whose left half is red and right half blue (opaque).
        let tile: Vec<u8> = (0..side * side)
            .flat_map(|i| if i % side < side / 2 { [255, 0, 0, 255] } else { [0, 0, 255, 255] })
            .collect();
        let slot = canvas.alloc(0).unwrap();
        canvas.upload(&slot, &tile, None);
        let s = side as f32;
        // Canvas space = the tile's own pixels; screen = turned a quarter clockwise, then moved
        // right by the tile's height: canvas (x, y) -> screen (s - y, x).
        let space = Affine { m: [0.0, 1.0, -1.0, 0.0], t: [s, 0.0] };
        let frame = Frame { layers: vec![(1.0, vec![(slot.clone(), [0.0, 0.0, s, s], [0.0, 0.0, s, s])])], space: Some(space), float: None };
        let view = FrameView { size: (s, s), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let px = canvas.read_target(index);
        let at = |x: usize, y: usize| px[(y * side + x) * 4..(y * side + x) * 4 + 4].to_vec();
        // The red left half of the tile is now the top half of the screen.
        assert_eq!(at(side / 2, 10), vec![255, 0, 0, 255]);
        assert_eq!(at(side / 2, side - 10), vec![0, 0, 255, 255]);

        // A white 40 x 20 floating picture centred at screen (32, 24), canvas 32 x 48 wide.
        let white = gdk::MemoryTexture::new(
            40,
            20,
            gdk::MemoryFormat::R8g8b8a8Premultiplied,
            &glib::Bytes::from_owned(vec![255u8; 40 * 20 * 4]),
            160,
        )
        .upcast::<gdk::Texture>();
        assert!(canvas.set_float(7, &white));
        let place = Affine { m: [1.0, 0.0, 0.0, 1.0], t: [32.0, 24.0] };
        let float = FloatDraw {
            id: 7,
            rect: [-20.0, -10.0, 20.0, 10.0],
            to_screen: place,
            to_canvas: place,
            outside_opacity: 0.4,
            canvas: [32.0, 48.0],
            linear: false,
        };
        let frame = Frame { layers: Vec::new(), space: None, float: Some((0, float)) };
        let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let px = canvas.read_target(index);
        let at = |x: usize, y: usize| px[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4].to_vec();
        assert_eq!(at(20, 24), vec![255, 255, 255, 255]); // inside the canvas: full strength
        let faded = at(40, 24);
        assert!((faded[3] as i32 - 102).abs() <= 1, "{faded:?}"); // outside: 0.4
        assert_eq!(at(2, 2), vec![0, 0, 0, 0]); // outside the picture
    }

    /// The composite matches premultiplied "over" with layer opacity, pixel for pixel.
    #[test]
    fn composite_matches_the_cpu_over_operator() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let side = crate::doc::BUF as usize;
        let solid = |rgba: [u8; 4]| -> Vec<u8> { (0..side * side).flat_map(|_| rgba).collect() };
        let bottom = canvas.alloc(0).unwrap();
        let top = canvas.alloc(0).unwrap();
        canvas.upload(&bottom, &solid([200, 40, 20, 255]), None);
        canvas.upload(&top, &solid([0, 60, 100, 128]), None); // premultiplied: half-transparent
        let quad = [0.0, 0.0, side as f32, side as f32];
        let clip = [10.0, 10.0, 50.0, 40.0];
        let frame = Frame {
            layers: vec![(1.0, vec![(bottom.clone(), clip, quad)]), (0.5, vec![(top.clone(), clip, quad)])],
            space: None,
            float: None,
        };
        let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        let texture = canvas.render(view, &frame).expect("composite");
        assert_eq!((texture.width(), texture.height()), (64, 48));
        let index = canvas.targets.iter().position(|t| t.busy.load(Ordering::Acquire)).unwrap();
        let pixels = canvas.read_target(index);
        let at = |x: usize, y: usize| &pixels[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
        // Outside the clip: transparent. Inside: top (x0.5 opacity) over bottom.
        assert_eq!(at(2, 2), &[0, 0, 0, 0]);
        let expect = |b: f32, t: f32| (t * 0.5 + b * (1.0 - 128.0 / 255.0 * 0.5)).round();
        let got = at(30, 20);
        for (c, (&b, &t)) in [200u8, 40, 20].iter().zip(&[0u8, 60, 100]).enumerate() {
            assert!((got[c] as f32 - expect(b as f32, t as f32)).abs() <= 1.0, "channel {c}: {got:?}");
        }
        assert_eq!(got[3], 255);
        // Nothing changed: the same texture comes back without drawing again.
        let again = canvas.render(view, &frame).unwrap();
        assert_eq!(again, texture);
    }
}
