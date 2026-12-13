//! The shared compute device: one wgpu device and queue for the whole app, opened on a worker
//! thread at start-up (`initialize_async`), with every subsystem's kernels built there too so no
//! stroke or zoom ever waits for a shader compile: the brush (`brush::gpu_ink`), the Blend tool
//! (`brush::gpu_wet`) and the canvas mip filters (`gpu_mip`). The GPU canvas and the layer effects
//! use the same device.

use std::{
    sync::{Arc, Mutex, OnceLock},
    thread,
};

// ---- device -------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum InitState {
    NotStarted,
    Pending,
    Ready,
    Failed,
}

static GPU_STATE: OnceLock<Mutex<InitState>> = OnceLock::new();
static GPU_CONTEXT: OnceLock<Mutex<Option<Arc<GpuContext>>>> = OnceLock::new();

fn state() -> &'static Mutex<InitState> {
    GPU_STATE.get_or_init(|| Mutex::new(InitState::NotStarted))
}

fn context_slot() -> &'static Mutex<Option<Arc<GpuContext>>> {
    GPU_CONTEXT.get_or_init(|| Mutex::new(None))
}

/// Start adapter/device creation on a worker thread. Safe to call more than once.
pub(crate) fn initialize_async() {
    let should_start = {
        let mut current = state().lock().unwrap_or_else(|e| e.into_inner());
        if *current == InitState::NotStarted {
            *current = InitState::Pending;
            true
        } else {
            false
        }
    };
    if !should_start {
        return;
    }

    let spawned = thread::Builder::new()
        .name("inku-gpu-init".into())
        .spawn(|| {
            let created = GpuContext::create().map(Arc::new);
            if let Some(context) = created {
                *context_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(context);
                *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Ready;
                // Compile the layer-effect shaders now, off the UI thread.
                crate::gpu_fx::warm_up();
            } else {
                *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Failed;
            }
        });
    if spawned.is_err() {
        *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Failed;
    }
}

/// The shared compute device, once it has finished initialising.
pub(crate) fn shared_context() -> Option<Arc<GpuContext>> {
    context_slot().lock().unwrap_or_else(|e| e.into_inner()).clone()
}


/// Whether a compute device has finished initialising.
pub(crate) fn is_ready() -> bool {
    *state().lock().unwrap_or_else(|e| e.into_inner()) == InitState::Ready
}

/// Wait (if it is still opening) for the device, then whether it is ready. The window shows
/// before the device is open; the first stroke drawn that early waits for it here instead of
/// running on a CPU engine.
pub(crate) fn wait_until_ready() -> bool {
    initialize_async();
    while !initialization_finished() {
        thread::sleep(std::time::Duration::from_millis(2));
    }
    is_ready()
}

/// Whether asynchronous GPU initialisation reached either a ready or failed terminal state.
pub(crate) fn initialization_finished() -> bool {
    matches!(*state().lock().unwrap_or_else(|e| e.into_inner()), InitState::Ready | InitState::Failed)
}

pub(crate) fn make_buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

pub(crate) struct GpuContext {
    pub(crate) instance: wgpu::Instance,
    pub(crate) device: wgpu::Device,
    pub(crate) queue: wgpu::Queue,
    /// The brush kernels and what strokes share (see `brush::gpu_ink`).
    pub(crate) brush: crate::brush::gpu_ink::Pipelines,
    /// The Blend tool's compute pipelines (None if they failed to build: Blend strokes draw nothing).
    pub(crate) smudge: Option<crate::brush::gpu_wet::Pipelines>,
    /// The canvas mip filters (see `gpu_mip`).
    pub(crate) mips: crate::gpu_mip::Pipelines,
    /// The adapter and its backend ("AMD Radeon ... (Vulkan)"): the brush tests' golden pictures
    /// are exact on the device that recorded them.
    #[cfg(test)]
    pub(crate) adapter: String,
    /// The device was opened with timestamp queries: brush submits report their GPU time.
    pub(crate) timestamps: bool,
    /// The device was opened with `VK_KHR_external_semaphore_fd`: a submission's end can be
    /// exported as a sync_file (the GPU canvas fences its shared images with it).
    pub(crate) sync_fd: bool,
}

/// Open the device on Vulkan with `VK_KHR_external_semaphore_fd` added to what wgpu enables
/// (wgpu has no switch for it). None if not Vulkan, the extension is missing, `INKU_GPU_FENCE=0`,
/// or the device could not be opened this way: the caller opens it the usual way.
fn open_with_sync_fd(adapter: &wgpu::Adapter, descriptor: &wgpu::DeviceDescriptor<'_>) -> Option<(wgpu::Device, wgpu::Queue)> {
    use wgpu::hal::api::Vulkan;
    if matches!(std::env::var("INKU_GPU_FENCE").as_deref(), Ok("0")) {
        return None;
    }
    // SAFETY: the hal adapter is only used to open a device with wgpu's own extension list plus
    // one more, which wgpu then wraps (`create_device_from_hal`) with the same descriptor.
    unsafe {
        let open = {
            let hal_adapter = adapter.as_hal::<Vulkan>()?;
            if !hal_adapter.physical_device_capabilities().supports_extension(ash::khr::external_semaphore_fd::NAME) {
                return None;
            }
            hal_adapter
                .open_with_callback(
                    descriptor.required_features,
                    &descriptor.required_limits,
                    &descriptor.memory_hints,
                    Some(Box::new(|args: wgpu::hal::vulkan::CreateDeviceCallbackArgs<'_, '_, '_>| {
                        if !args.extensions.contains(&ash::khr::external_semaphore_fd::NAME) {
                            args.extensions.push(ash::khr::external_semaphore_fd::NAME);
                        }
                    })),
                )
                .ok()?
        };
        adapter.create_device_from_hal::<Vulkan>(open, descriptor).ok()
    }
}

impl GpuContext {
    fn create() -> Option<Self> {
        if !cfg!(target_endian = "little") {
            crate::log::warn("GPU brush disabled: packed document pixels require little-endian storage");
            return None;
        }

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            // This is a trusted native application; retain the adapter's actual limits for compute sizing.
            apply_limit_buckets: false,
        })) {
            Ok(adapter) => adapter,
            Err(error) => {
                crate::log::warn(format!("GPU brush unavailable ({error}); using CPU brush engine"));
                return None;
            }
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            // No GPU: a software adapter (lavapipe) runs the same kernels, slower.
            crate::log::warn(format!("no hardware GPU; using the software adapter {}", info.name));
        }
        // Ask for everything the adapter offers: resident stroke tiles want big storage bindings.
        let adapter_limits = adapter.limits();
        let max_binding = (adapter_limits.max_storage_buffer_binding_size as u64).min(adapter_limits.max_buffer_size as u64);
        let max_slots = (max_binding / crate::brush::gpu_ink::SLOT_BYTES).min(1 << 20) as u32;
        if max_slots < 4 {
            crate::log::warn(format!("GPU brush storage limits too small ({max_binding} bytes); using CPU brush engine"));
            return None;
        }
        // Timestamp queries are optional: they only feed the performance overlay's "exec" figure.
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("inku brush compute device"),
            required_features: if timestamps { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
            required_limits: adapter_limits,
            ..Default::default()
        };
        let opened = match open_with_sync_fd(&adapter, &descriptor) {
            Some(device_queue) => Ok((device_queue, true)),
            None => pollster::block_on(adapter.request_device(&descriptor)).map(|dq| (dq, false)),
        };
        let ((device, queue), sync_fd) = match opened {
            Ok(opened) => opened,
            Err(error) => {
                crate::log::warn(format!("GPU brush device request failed ({error}); using CPU brush engine"));
                return None;
            }
        };

        // wgpu's default for an error no scope caught is to panic, which would take the whole
        // app and the unsaved drawing down for a GPU-side bug. Log it instead: the affected path
        // fails its own checks (scopes, readbacks) and falls back.
        device.on_uncaptured_error(Arc::new(|error: wgpu::Error| {
            crate::log::error(format!("GPU error outside any check (the app carries on): {error}"));
        }));
        let brush = crate::brush::gpu_ink::Pipelines::new(&device, max_slots)?;
        let mips = crate::gpu_mip::Pipelines::new(&device);
        // Built here, on the init thread, so the first Blend stroke never waits for a shader compile.
        let smudge = crate::brush::gpu_wet::Pipelines::new(&device);
        crate::log::info(format!("GPU brush compute ready: {} ({:?}, {:?}), driver {} {}, max storage binding {} MB, up to {} resident tiles, GPU timing {}",
            info.name,
            info.device_type,
            info.backend,
            info.driver,
            info.driver_info,
            max_binding >> 20,
            max_slots,
            if timestamps { "on" } else { "unavailable" }
        ));
        crate::perf::set_gpu_info(format!("{} · {:?}", info.name, info.backend));
        Some(Self {
            instance,
            device,
            queue,
            brush,
            smudge,
            mips,
            #[cfg(test)]
            adapter: format!("{} ({:?})", info.name, info.backend),
            timestamps,
            sync_fd,
        })
    }
}
