//! The shared compute device: one wgpu device and queue for the whole app, opened on a worker
//! thread at start-up (`initialize_async`). It knows nothing of what runs on it: each subsystem
//! keeps its kernels on the context (`GpuContext::part`, built on first use), and the app
//! registers their warm-ups (`on_ready`) so they compile on the init thread, before any stroke or
//! zoom needs them.

mod flight;
mod lost;
pub mod util;

pub use flight::{memory_line, note_next_submit, video_memory, video_memory_lately, VideoMemory};
pub use lost::{declare_lost, device_lost};

use std::{
    any::{Any, TypeId},
    collections::HashMap,
    sync::{Arc, Mutex, OnceLock, RwLock},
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
/// Warm-ups waiting for the device (`on_ready`); `None` once it opened and they ran.
static READY_HOOKS: Mutex<Option<Vec<fn(&GpuContext)>>> = Mutex::new(Some(Vec::new()));
static GPU_CONTEXT: OnceLock<Mutex<Option<Arc<GpuContext>>>> = OnceLock::new();

fn state() -> &'static Mutex<InitState> {
    GPU_STATE.get_or_init(|| Mutex::new(InitState::NotStarted))
}

fn context_slot() -> &'static Mutex<Option<Arc<GpuContext>>> {
    GPU_CONTEXT.get_or_init(|| Mutex::new(None))
}

/// Start adapter/device creation on a worker thread. Safe to call more than once.
pub fn initialize_async() {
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
                flight::install(&context);
                lost::lose_later_if_asked(&context);
                *context_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(context);
                // The warm-ups run before the device is announced ready: nothing waiting for it
                // starts until its kernels are built (no shader compile under the first frames).
                let hooks = READY_HOOKS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
                if let Some(context) = shared_context() {
                    for hook in hooks {
                        hook(&context);
                    }
                }
                *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Ready;
            } else {
                *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Failed;
            }
        });
    if spawned.is_err() {
        *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Failed;
    }
}

/// Run `hook` with the device once it is open: on the init thread before the device counts as
/// ready, or on this one if it already does. For warm-ups (building a subsystem's `part` early);
/// never needed for correctness.
pub fn on_ready(hook: fn(&GpuContext)) {
    {
        let mut hooks = READY_HOOKS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(waiting) = hooks.as_mut() {
            waiting.push(hook);
            return;
        }
    }
    if let Some(context) = shared_context() {
        hook(&context);
    }
}

/// The shared compute device, once it has finished initialising; none once it is lost
/// (`device_lost`: new work takes the no-device path).
pub fn shared_context() -> Option<Arc<GpuContext>> {
    if device_lost() {
        return None;
    }
    context_slot().lock().unwrap_or_else(|e| e.into_inner()).clone()
}


/// Whether a compute device has finished initialising.
pub(crate) fn is_ready() -> bool {
    *state().lock().unwrap_or_else(|e| e.into_inner()) == InitState::Ready
}

/// Wait (if it is still opening) for the device, then whether it is ready. The window shows
/// before the device is open; the first stroke drawn that early waits for it here instead of
/// running on a CPU engine.
pub fn wait_until_ready() -> bool {
    initialize_async();
    while !initialization_finished() {
        thread::sleep(std::time::Duration::from_millis(2));
    }
    is_ready()
}

/// For tests that need the device: it, or None after saying that the test skips.
pub fn test_context() -> Option<Arc<GpuContext>> {
    wait_until_ready();
    let context = shared_context();
    if context.is_none() {
        inku_diag::skip_test("no GPU device (a software adapter will do)");
    }
    context
}

/// Whether asynchronous GPU initialisation reached either a ready or failed terminal state.
pub fn initialization_finished() -> bool {
    matches!(*state().lock().unwrap_or_else(|e| e.into_inner()), InitState::Ready | InitState::Failed)
}

pub fn make_buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage, mapped_at_creation: false })
}

/// Video memory is taken in blocks this big (the first ones of a kind smaller), what is bigger
/// on its own. (With wgpu's usual 256 MiB one small texture left in a block kept all of it:
/// 3.3 GB stayed taken for 0.8 GB in use after the canvas gave its pages back.)
const MEMORY_BLOCKS: std::ops::Range<u64> = 32 << 20..64 << 20;

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Each subsystem's kernels on this device, by type (see `part`).
    parts: RwLock<HashMap<TypeId, Arc<dyn Any + Send + Sync>>>,
    /// The adapter and its backend ("AMD Radeon ... (Vulkan)"): the GPU references (brush and
    /// effect tests) are exact on the device that recorded them.
    pub adapter: String,
    /// The device was opened with timestamp queries: brush submits report their GPU time.
    pub timestamps: bool,
    /// The device was opened with `VK_KHR_external_semaphore_fd`: a submission's end can be
    /// exported as a sync_file (the GPU canvas fences its shared images with it).
    pub sync_fd: bool,
    /// The CPU stands in for a GPU (lavapipe): the same kernels, far slower.
    pub(crate) software: bool,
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
    /// A subsystem's state on this device (its pipelines and caches), one per type `T`: made by
    /// `make` on first use (other threads asking meanwhile wait for it), then shared. `None` if
    /// `make` gave none (shaders that failed to validate): asked again, it stays `None`.
    pub fn part<T: Send + Sync + 'static>(&self, make: impl FnOnce(&GpuContext) -> Option<T>) -> Option<Arc<T>> {
        let known = self.parts.read().unwrap_or_else(|e| e.into_inner()).get(&TypeId::of::<T>()).cloned();
        let slot = known.unwrap_or_else(|| {
            let mut parts = self.parts.write().unwrap_or_else(|e| e.into_inner());
            parts.entry(TypeId::of::<T>()).or_insert_with(|| Arc::new(OnceLock::<Option<Arc<T>>>::new())).clone()
        });
        let slot = slot.downcast::<OnceLock<Option<Arc<T>>>>().expect("a part slot holds its own type");
        slot.get_or_init(|| make(self).map(Arc::new)).clone()
    }

    fn create() -> Option<Self> {
        if !cfg!(target_endian = "little") {
            inku_diag::log::warn("GPU disabled: packed document pixels require little-endian storage (strokes draw nothing)");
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
                inku_diag::log::warn(format!("no GPU adapter ({error}): strokes draw nothing"));
                return None;
            }
        };
        let info = adapter.get_info();
        let software = info.device_type == wgpu::DeviceType::Cpu;
        if software {
            // No GPU: a software adapter (lavapipe) runs the same kernels, slower.
            inku_diag::log::warn(format!("no hardware GPU; using the software adapter {}", info.name));
        }
        // Ask for everything the adapter offers: resident stroke tiles want big storage bindings.
        let adapter_limits = adapter.limits();
        let max_binding = adapter_limits.max_storage_buffer_binding_size.min(adapter_limits.max_buffer_size);
        // Timestamp queries are optional: they only feed the performance overlay's "exec" figure.
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let descriptor = wgpu::DeviceDescriptor {
            label: Some("inku compute device"),
            required_features: if timestamps { wgpu::Features::TIMESTAMP_QUERY } else { wgpu::Features::empty() },
            required_limits: adapter_limits,
            memory_hints: wgpu::MemoryHints::Manual { suballocated_device_memory_block_size: MEMORY_BLOCKS },
            ..Default::default()
        };
        let opened = match open_with_sync_fd(&adapter, &descriptor) {
            Some(device_queue) => Ok((device_queue, true)),
            None => pollster::block_on(adapter.request_device(&descriptor)).map(|dq| (dq, false)),
        };
        let ((device, queue), sync_fd) = match opened {
            Ok(opened) => opened,
            Err(error) => {
                inku_diag::log::warn(format!("GPU device request failed ({error}): strokes draw nothing"));
                return None;
            }
        };

        // wgpu's default for an error no scope caught is to panic, which would take the whole
        // app and the unsaved drawing down for a GPU-side bug. Log it instead: the affected path
        // fails its own checks (scopes, readbacks) and falls back.
        device.on_uncaptured_error(Arc::new(|error: wgpu::Error| {
            inku_diag::log::error(format!("GPU error outside any check (the app carries on): {error}"));
        }));
        inku_diag::log::info(format!("GPU compute ready: {} ({:?}, {:?}), driver {} {}, max storage binding {} MB, GPU timing {}",
            info.name,
            info.device_type,
            info.backend,
            info.driver,
            info.driver_info,
            max_binding >> 20,
            if timestamps { "on" } else { "unavailable" }
        ));
        inku_diag::perf::set_gpu_info(format!("{} · {:?}", info.name, info.backend));
        inku_diag::log::info(format!("GPU memory at start: {}", flight::memory_line()));
        Some(Self {
            instance,
            device,
            queue,
            parts: RwLock::new(HashMap::new()),
            adapter: format!("{} ({:?})", info.name, info.backend),
            timestamps,
            sync_fd,
            software,
        })
    }
}
