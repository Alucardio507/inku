//! The images GTK shows: dmabuf-exportable Vulkan images allocated on wgpu's device, handed
//! to GTK as one texture each, and the fences that say when GTK is done reading one.

use super::*;

/// DRM fourcc "AB24": bytes R, G, B, A in memory, i.e. `Rgba8Unorm`.
pub(super) const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");

pub(super) const DRM_FORMAT_MOD_LINEAR: u64 = 0;

/// DRM fourcc "AB4H": half floats R, G, B, A in memory, i.e. `Rgba16Float`.
pub(super) const DRM_FORMAT_ABGR16161616F: u32 = u32::from_le_bytes(*b"AB4H");

/// The pixel format of a shared output image (see `create_target`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct SharedFormat {
    pub(super) vk: vk::Format,
    pub(super) wgpu: wgpu::TextureFormat,
    pub(super) fourcc: u32,
}

impl SharedFormat {
    /// 8-bit RGBA: the canvas.
    pub(crate) const RGBA8: SharedFormat =
        SharedFormat { vk: vk::Format::R8G8B8A8_UNORM, wgpu: wgpu::TextureFormat::Rgba8Unorm, fourcc: DRM_FORMAT_ABGR8888 };
    /// Half-float RGBA: smooth gradients that never band (the living background).
    pub const RGBA16F: SharedFormat = SharedFormat {
        vk: vk::Format::R16G16B16A16_SFLOAT,
        wgpu: wgpu::TextureFormat::Rgba16Float,
        fourcc: DRM_FORMAT_ABGR16161616F,
    };

    /// Can GTK import linear images of this format on `display`?
    pub fn importable(self, display: &gdk::Display) -> bool {
        display.dmabuf_formats().contains(self.fourcc, DRM_FORMAT_MOD_LINEAR)
    }
}

/// Shared output images kept normally (GTK may still be drawing with several recent ones).
pub(super) const MAX_TARGETS: usize = 12;

/// An image GTK released is not drawn into again for this long (µs): GTK's own GPU work with
/// it may still be in flight (GSK keeps a few frames queued).
pub(super) const REUSE_AFTER_US: i64 = 40_000;

/// Set while the uncapped benchmark renders frames that are never shown (`InkCanvas::
/// bench_frame_offscreen`): images handed out meanwhile skip `REUSE_AFTER_US`, which only
/// protects GTK's reads, so a burst of thousands of frames does not pile up images.
pub static OFFSCREEN_FRAMES: AtomicBool = AtomicBool::new(false);

/// How long a frame may wait for its own composite before giving up on the GPU path.
pub(super) const WAIT_LIMIT: std::time::Duration = std::time::Duration::from_millis(250);

pub struct Target {
    /// Kept alive with the view; read back directly only by the tests (and the background).
    pub(crate) texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    pub(super) format: SharedFormat,
    pub(super) fd: OwnedFd,
    pub(super) stride: u32,
    pub(super) offset: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    /// GTK still holds a texture made from this image.
    pub(super) busy: Arc<AtomicBool>,
    /// When GTK released it (monotonic µs; 0 = never handed out).
    pub(super) released: Arc<AtomicU64>,
    /// Handed out during `OFFSCREEN_FRAMES` and never put on screen since: GTK never read it.
    pub(super) unshown: Arc<AtomicBool>,
    /// What was still to be done with it when it was first looked at after GTK's release (see `settled`).
    pub(super) reads: Option<Option<OwnedFd>>,
    /// Frames since it was last used (the oldest is recycled first).
    pub(super) age: u64,
}

impl Target {
    /// Wrap the (finished) image as a GDK texture, marked busy until GTK lets go of it.
    pub fn hand_to_gtk(&mut self, display: &gdk::Display, age: u64) -> Result<gdk::Texture, glib::Error> {
        self.busy.store(true, Ordering::Release);
        self.unshown.store(OFFSCREEN_FRAMES.load(Ordering::Relaxed), Ordering::Release);
        self.age = age;
        self.reads = None;
        let busy = self.busy.clone();
        let released = self.released.clone();
        let builder = gdk::DmabufTextureBuilder::new()
            .set_display(display)
            .set_width(self.width)
            .set_height(self.height)
            .set_fourcc(self.format.fourcc)
            .set_modifier(DRM_FORMAT_MOD_LINEAR)
            .set_premultiplied(true)
            .set_n_planes(1)
            .set_stride(0, self.stride)
            .set_offset(0, self.offset);
        // SAFETY: the fd stays open (owned by the target) for as long as the target exists, and the
        // target is not reused or dropped while `busy` is set, i.e. until GTK releases the texture.
        let texture = unsafe {
            builder.set_fd(0, self.fd.as_raw_fd()).build_with_release_func(move || {
                released.store(glib::monotonic_time().max(1) as u64, Ordering::Release);
                busy.store(false, Ordering::Release);
            })
        };
        if texture.is_err() {
            self.busy.store(false, Ordering::Release);
        }
        texture
    }

    /// GTK released it and it has rested long enough for GTK's last frame with it to finish.
    pub(super) fn reusable(&self, now: i64) -> bool {
        if self.busy.load(Ordering::Acquire) {
            return false;
        }
        let released = self.released.load(Ordering::Acquire) as i64;
        released == 0 || self.unshown.load(Ordering::Acquire) || now - released >= REUSE_AFTER_US
    }

    /// Wait up to `timeout_ms` until GTK's reads of a `reusable` image are done. They were all submitted by then, so the fence is
    /// asked for once and kept: drivers note every later submit on every shared image, whatever it draws, and asked again
    /// an image would never be free while the GPU has anything to do.
    pub(super) fn settled(&mut self, timeout_ms: i32) -> bool {
        self.reads.get_or_insert_with(|| dmabuf_fence(&self.fd)).as_ref().is_none_or(|fence| fired(fence, timeout_ms))
    }
}

/// All that readers and writers still have to do with the dmabuf now: what a writer must wait for. None: drivers that attach
/// no implicit fences, or an old kernel (then `REUSE_AFTER_US` is what protects the image).
pub(super) fn dmabuf_fence(fd: &OwnedFd) -> Option<OwnedFd> {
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
        return None;
    }
    // SAFETY: the kernel handed us this new fd; we own it from here.
    Some(unsafe { OwnedFd::from_raw_fd(request.fd) })
}

/// Wait up to `timeout_ms` for a fence: true once it has fired.
pub(super) fn fired(sync: &OwnedFd, timeout_ms: i32) -> bool {
    let mut poll = libc::pollfd { fd: sync.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    // SAFETY: one valid pollfd.
    unsafe { libc::poll(&mut poll, 1, timeout_ms) > 0 }
}

/// Allocate a linear, dmabuf-exportable RGBA8 image on wgpu's own Vulkan device and wrap it as a
/// wgpu texture. Returns None if the driver cannot do it.
pub fn create_target(device: &wgpu::Device, width: u32, height: u32, format: SharedFormat) -> Result<Target, &'static str> {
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
            .format(format.vk)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .push_next(&mut external_query)
            .push_next(&mut modifier_query);
        let mut external_props = vk::ExternalImageFormatProperties::default();
        let extent = {
            let mut props = vk::ImageFormatProperties2::default().push_next(&mut external_props);
            if let Err(e) = instance.get_physical_device_image_format_properties2(physical, &query, &mut props) {
                inku_diag::log::note(format!("GPU canvas: linear {:?} exportable image unsupported ({e:?})", format.vk));
                return Err("linear exportable images of this format are not supported");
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
            .format(format.vk)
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
            format: format.wgpu,
            usage: wgpu::TextureUses::COLOR_TARGET | wgpu::TextureUses::COPY_SRC,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
            texture_binding_view_dimension: None,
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
                format: format.wgpu,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            },
            wgpu::TextureUses::UNINITIALIZED,
            false, // (nothing in it yet)
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Target { texture, view, format, fd, stride, offset, width, height, busy: Arc::new(AtomicBool::new(false)), released: Arc::new(AtomicU64::new(0)), unshown: Arc::new(AtomicBool::new(false)), reads: None, age: 0 })
    }
}

/// Index of an output image of this size that GTK is done with (made if needed).
///
/// GTK lets go of a texture when it has *submitted* its last frame that uses it, which may
/// still be running on the GPU. Drawing into the image then would let GTK show a half-drawn
/// canvas (cleared, upper layers missing): the flicker seen in big windows. So an image is
/// only reused once (a) GTK released it, (b) it rested `REUSE_AFTER_US`, and (c) the
/// fences then attached to its dmabuf (GTK's reads, where the driver tracks them) have signalled.
pub(crate) fn acquire_target(
targets: &mut Vec<Target>,
device: &wgpu::Device,
width: u32,
height: u32,
format: SharedFormat,
max: usize,
) -> Option<usize> {
    let now = glib::monotonic_time();
    prune_targets(targets, width, height, now);
    pick_target(targets, device, width, height, format, max, now)
}

/// `n` different images for frames drawn in one go (see `acquire_target`); None if any fails.
pub fn acquire_targets(
    targets: &mut Vec<Target>,
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: SharedFormat,
    max: usize,
    n: usize,
) -> Option<Vec<usize>> {
    let now = glib::monotonic_time();
    prune_targets(targets, width, height, now);
    let mut picked = Vec::with_capacity(n);
    for _ in 0..n {
        let Some(index) = pick_target(targets, device, width, height, format, max, now) else { break };
        // (Marked busy meanwhile, so the next pick passes it over; `hand_to_gtk` marks it again.)
        targets[index].busy.store(true, Ordering::Release);
        picked.push(index);
    }
    for &index in &picked {
        targets[index].busy.store(false, Ordering::Release);
    }
    (picked.len() == n).then_some(picked)
}

/// Images of another size are dropped once GTK lets go of them (the window was resized). Only
/// those go, so the indices of the images of this size stay as they were.
fn prune_targets(targets: &mut Vec<Target>, width: u32, height: u32, now: i64) {
    targets.retain(|t| (t.width, t.height) == (width, height) || !t.reusable(now));
}

fn pick_target(targets: &mut Vec<Target>, device: &wgpu::Device, width: u32, height: u32, format: SharedFormat, max: usize, now: i64) -> Option<usize> {
    let mut candidates: Vec<usize> = (0..targets.len())
        .filter(|&i| {
            let t = &targets[i];
            (t.width, t.height) == (width, height) && t.reusable(now)
        })
        .collect();
    candidates.sort_by_key(|&i| targets[i].age);
    // (Every one is looked at, so that those behind the first are settled by the time it is their turn.)
    let settled: Vec<usize> = candidates.iter().copied().filter(|&index| targets[index].settled(0)).collect();
    if let Some(&index) = settled.first() {
        return Some(index);
    }
    if targets.len() < max {
        let target = create_target(device, width, height, format).ok()?;
        targets.push(target);
        return Some(targets.len() - 1);
    }
    // Every image is still in use: wait (briefly) for the oldest released one.
    if let Some(&index) = candidates.first() {
        let began = std::time::Instant::now();
        targets[index].settled(20);
        inku_diag::log::timed("UI thread waiting for a free shared image > 1 ms (none was done with: fewer frames)", began, 1.0);
        return Some(index);
    }
    // GTK holds all of them: a new one, beyond the usual count, rather than a torn frame.
    let target = create_target(device, width, height, format).ok()?;
    targets.push(target);
    Some(targets.len() - 1)
}

/// How a frame's shared image is made safe for GTK to read without the CPU waiting for the GPU:
/// the end of the frame's GPU work is exported as a sync_file and attached to the image's dmabuf
/// as a write fence (`DMA_BUF_IOCTL_IMPORT_SYNC_FILE`). GTK's renderer waits for the image's
/// fences before reading it (GSK Vulkan imports them as a semaphore; GL drivers sync
/// implicitly), so the wait moves from this thread to the GPU.
///
/// Ordering: the semaphore is armed *after* the frame's own submit and carried by an empty
/// submit, because the hal signal list is queue-wide and another thread (a stroke, an
/// effect) may submit in between. wgpu serialises submits, so whichever submit picks it up is
/// ordered after the frame's commands, and the fence never fires before they are done.
///
/// Riders (`ride_along`): commands for other shared images (the living background's) may wait
/// for the next frame fenced on this thread and go with it, in the same submit and under the same
/// fence: a submit and its fence cost far more CPU than a small pass. Whoever drew them sends
/// them itself (`flush_rider`) before GTK draws, if no frame took them.
///
/// Safety net: the previous fenced submission is waited for (normally long finished) at the
/// next frame, so a hung or lost GPU is still caught, one frame late, and the caller falls back
/// as before. Without the extension, or once anything in the chain fails (logged once), the CPU
/// waits for each frame as it used to. `INKU_GPU_FENCE=0` forces that.
pub struct FrameFence {
    pub(super) context: Arc<GpuContext>,
    pub(super) semaphore: Option<(vk::Semaphore, ash::khr::external_semaphore_fd::Device)>,
    pub(super) previous: Option<wgpu::SubmissionIndex>,
    /// Each frame counts as a canvas composite in the performance readouts (`perf`).
    pub(super) counted: bool,
}

impl FrameFence {
    pub fn new(context: Arc<GpuContext>) -> Self {
        let semaphore = if context.sync_fd { Self::make_semaphore(&context.device) } else { None };
        FrameFence { context, semaphore, previous: None, counted: true }
    }

    /// Frames fenced here are not canvas composites (the living background's).
    pub fn uncounted(mut self) -> Self {
        self.counted = false;
        self
    }

    /// Whether frames are fenced on the GPU (false: the CPU waits for each one).
    pub(crate) fn on(&self) -> bool {
        self.semaphore.is_some()
    }

    pub(super) fn make_semaphore(device: &wgpu::Device) -> Option<(vk::Semaphore, ash::khr::external_semaphore_fd::Device)> {
        use wgpu::hal::api::Vulkan;
        // SAFETY: a semaphore is created on wgpu's own raw device, which the context keeps alive
        // for as long as this fence (it holds the context); it is destroyed in `Drop`.
        unsafe {
            let hal_device = device.as_hal::<Vulkan>()?;
            if !hal_device.enabled_device_extensions().contains(&ash::khr::external_semaphore_fd::NAME) {
                return None;
            }
            let instance = hal_device.shared_instance().raw_instance();
            let raw = hal_device.raw_device();
            let props = {
                let mut props = vk::ExternalSemaphoreProperties::default();
                let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
                instance.get_physical_device_external_semaphore_properties(hal_device.raw_physical_device(), &info, &mut props);
                props
            };
            if !props.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE) {
                return None;
            }
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
            let semaphore = raw.create_semaphore(&info, None).ok()?;
            let fns = ash::khr::external_semaphore_fd::Device::new(instance, raw);
            Some((semaphore, fns))
        }
    }

    /// Submit `commands` (which draw into `target`) so that GTK may read the image as soon as
    /// it is handed over, with the riders waiting (`ride_along`). Err: the GPU path must be given
    /// up (as the CPU wait's timeout did).
    pub(crate) fn submit(&mut self, commands: wgpu::CommandBuffer, target: &Target) -> Result<(), &'static str> {
        self.send(vec![commands], &[target.fd.as_fd()])
    }

    /// `submit` with `before` going first in the same submit.
    pub(crate) fn submit_after(&mut self, mut before: Vec<wgpu::CommandBuffer>, commands: wgpu::CommandBuffer, target: &Target) -> Result<(), &'static str> {
        before.push(commands);
        self.send(before, &[target.fd.as_fd()])
    }

    /// `submit` for commands that draw into several images: one fence for all of them.
    pub fn submit_all(&mut self, commands: wgpu::CommandBuffer, targets: &[&Target]) -> Result<(), &'static str> {
        let dmabufs: Vec<BorrowedFd<'_>> = targets.iter().map(|t| t.fd.as_fd()).collect();
        self.send(vec![commands], &dmabufs)
    }

    /// Send the riders waiting (`ride_along`), if no frame took them: on their own, under this
    /// fence.
    pub fn flush_rider(&mut self) -> Result<(), &'static str> {
        self.send(Vec::new(), &[])
    }

    fn send(&mut self, mut commands: Vec<wgpu::CommandBuffer>, dmabufs: &[BorrowedFd<'_>]) -> Result<(), &'static str> {
        let context = self.context.clone();
        if inku_gpu::device_lost() {
            RIDER.take();
            return Err("has no GPU to go to");
        }
        if commands.is_empty() && RIDER.with_borrow(|r| r.is_none()) {
            return Ok(());
        }
        if let Some(previous) = self.previous.take()
            && !context.wait(Some(previous), Some(WAIT_LIMIT))
        {
            return Err("an earlier frame did not finish in time");
        }
        // (Taken only now: had the wait above failed, the riders would go with a later frame.)
        let rider = RIDER.with_borrow_mut(Option::take).unwrap_or_default();
        let carried = !commands.is_empty();
        let rider_count = rider.commands.len();
        commands.splice(0..0, rider.commands);
        let dmabufs: Vec<BorrowedFd<'_>> = dmabufs.iter().copied().chain(rider.dmabufs.iter().map(|fd| fd.as_fd())).collect();
        let detail = format!("{} commands, {} riders", commands.len(), rider_count);
        let Some(submission) = context.submit_with("canvas frame", detail, commands) else {
            return Err("was not taken by the GPU");
        };
        if let Some((semaphore, fns)) = self.semaphore.as_ref() {
            let waited = std::time::Instant::now();
            match Self::fence(&context, *semaphore, fns).filter(|sync| dmabufs.iter().all(|fd| attach_write_fence(*fd, sync))) {
                Some(_) => {
                    if self.counted && carried {
                        inku_diag::perf::canvas_composite(waited.elapsed().as_micros() as u64);
                    }
                    self.previous = Some(submission);
                    return Ok(());
                }
                None => {
                    inku_diag::log::warn("GPU frame fences failed (sync_file export or dmabuf import); the CPU waits for each frame from now on");
                    context.wait(None, None);
                    self.drop_semaphore();
                }
            }
        }
        let waited = std::time::Instant::now();
        if !context.wait(Some(submission), Some(WAIT_LIMIT)) {
            return Err("did not finish in time");
        }
        if self.counted && carried {
            inku_diag::perf::canvas_composite(waited.elapsed().as_micros() as u64);
        }
        Ok(())
    }

    /// Arm the semaphore, carry it with an empty submit, export it as a sync_file.
    pub(super) fn fence(context: &GpuContext, semaphore: vk::Semaphore, fns: &ash::khr::external_semaphore_fd::Device) -> Option<OwnedFd> {
        use wgpu::hal::api::Vulkan;
        // SAFETY: the semaphore belongs to this device, has no pending signal (each one is
        // exported, which with SYNC_FD's copy transference resets it), and is signalled by the
        // very next submit on the queue, which the submit below guarantees.
        unsafe {
            context.queue.as_hal::<Vulkan>()?.add_signal_semaphore(semaphore, None);
        }
        // (A submit not taken, as on a lost device: nothing would ever signal, and the export below waits for that without end.)
        if context.submit("canvas frame fence", std::iter::empty()).is_none() || inku_gpu::device_lost() {
            // SAFETY: only takes it off the list again, so that no later submit signals it once it is gone.
            unsafe { context.queue.as_hal::<Vulkan>()? }.remove_signal_semaphore(semaphore);
            return None;
        }
        let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(semaphore).handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: the semaphore has a submitted signal operation (the submit above returned, on a device still there).
        let fd = unsafe { fns.get_semaphore_fd(&info) }.ok()?;
        if fd < 0 {
            // (-1: already signalled. Nothing to wait for; a dmabuf import needs a real fd.)
            return None;
        }
        // SAFETY: the driver handed us a new fd, ours from here.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    pub(super) fn drop_semaphore(&mut self) {
        use wgpu::hal::api::Vulkan;
        if let Some((semaphore, _)) = self.semaphore.take() {
            // SAFETY: the device is idle for it (callers waited, or every export consumed its signal).
            unsafe {
                if let Some(hal_device) = self.context.device.as_hal::<Vulkan>() {
                    hal_device.raw_device().destroy_semaphore(semaphore, None);
                }
            }
        }
    }
}

impl Drop for FrameFence {
    fn drop(&mut self) {
        self.context.wait(None, None);
        self.drop_semaphore();
    }
}

/// Attach `sync` to the dmabuf as a write fence: readers that sync implicitly (GTK) wait for it.
/// Commands waiting to go with the next fenced frame (`FrameFence`), and the images they draw
/// into (their dmabufs, kept open here).
#[derive(Default)]
struct Rider {
    commands: Vec<wgpu::CommandBuffer>,
    dmabufs: Vec<OwnedFd>,
}

thread_local! {
    static RIDER: std::cell::RefCell<Option<Rider>> = const { std::cell::RefCell::new(None) };
}

/// Let `commands`, which draw into `targets`, go with the next frame fenced on this thread
/// (see `FrameFence`). The caller must call `FrameFence::flush_rider` before GTK draws the
/// images. Err (nothing queued, the commands handed back): submit them yourself.
pub fn ride_along(commands: wgpu::CommandBuffer, targets: &[&Target]) -> Result<(), wgpu::CommandBuffer> {
    let Ok(dmabufs) = targets.iter().map(|t| t.fd.try_clone()).collect::<Result<Vec<_>, _>>() else { return Err(commands) };
    RIDER.with_borrow_mut(|r| {
        let rider = r.get_or_insert_with(Rider::default);
        rider.commands.push(commands);
        rider.dmabufs.extend(dmabufs);
    });
    Ok(())
}

pub(super) fn attach_write_fence(dmabuf: BorrowedFd<'_>, sync: &OwnedFd) -> bool {
    #[repr(C)]
    struct ImportSyncFile {
        flags: u32,
        fd: i32,
    }
    const DMA_BUF_SYNC_WRITE: u32 = 2;
    // _IOW('b', 3, struct dma_buf_import_sync_file)
    const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: libc::c_ulong = 0x4008_6203;
    let request = ImportSyncFile { flags: DMA_BUF_SYNC_WRITE, fd: sync.as_raw_fd() };
    // SAFETY: a valid dmabuf fd and a correctly laid out request; the kernel only reads it.
    unsafe { libc::ioctl(dmabuf.as_raw_fd(), DMA_BUF_IOCTL_IMPORT_SYNC_FILE as _, &request) == 0 }
}

impl GpuCanvas {
    pub(super) fn acquire_target(&mut self, width: u32, height: u32) -> Option<usize> {
        let _part = inku_diag::part("canvas: take a free image");
        acquire_target(&mut self.targets, &self.context.device, width, height, SharedFormat::RGBA8, MAX_TARGETS)
    }

    /// Read an output image back (tests and verification only).
    pub(super) fn read_target(&self, index: usize) -> Vec<u8> {
        let t = &self.targets[index];
        read_image(&self.context, &t.texture, t.width, t.height)
    }
}
