//! A lost device, and waiting on the GPU without hanging. The driver resets the GPU when a job
//! runs too long (amdgpu after a few seconds) and the device is then lost for good: wgpu panics
//! on some calls after that (`Device::poll`), and a fence may never signal.
//! - `device_lost` says so; `declare_lost` marks it once (wgpu's device-lost callback, a wait
//!   that panicked or made no progress for `STALLED_AFTER`), logs it and writes the flight
//!   recorder's report. From then on `shared_context` gives no device: new work takes the
//!   no-device path (strokes draw nothing, effects leave the layer as it was), and the app,
//!   which watches `device_lost`, falls back to drawing without the GPU and saves a copy.
//! - Every wait goes through `GpuContext::wait` (bounded steps, a lost device ends it, no panic
//!   gets out) and every non-blocking poll through `GpuContext::poll`.
//! - `INKU_GPU_LOSE=<seconds>` destroys the device that long after it opened: a real loss (wgpu
//!   treats a destroyed device as lost), to try the recovery without hanging the GPU.

use std::{
    sync::atomic::{AtomicBool, Ordering::Relaxed},
    time::{Duration, Instant},
};

use crate::GpuContext;

static LOST: AtomicBool = AtomicBool::new(false);

/// A wait in which no submit finished for this long means a GPU that is gone (the kernel resets
/// a job far sooner): the device is declared lost rather than the app hanging.
const STALLED_AFTER: Duration = Duration::from_secs(10);
/// The same for a software adapter: it cannot hang as a GPU does, and a heavy pass on a few busy
/// cores takes it longer than that.
const STALLED_AFTER_SOFTWARE: Duration = Duration::from_secs(120);

/// A wait this long says what the GPU was at (`flight::waited_for`).
const NAMED_AFTER: Duration = Duration::from_millis(4);

/// A wait polls in steps of at most this, to notice a lost device.
const STEP: Duration = Duration::from_millis(250);
/// Polls that panic one after another before the device counts as lost. One alone means nothing: when a
/// step runs out just as another thread sees the work finish, wgpu-core (30.0) fails its own assertion
/// ("If the queue is empty, ..."), on a healthy device. Asked again, it answers.
const PANICS: u32 = 3;

/// Whether the device was lost (see the module notes).
pub fn device_lost() -> bool {
    LOST.load(Relaxed)
}

/// Mark the device lost (once: later calls do nothing): log `why` and write the report.
pub fn declare_lost(why: &str) {
    if LOST.swap(true, Relaxed) {
        return;
    }
    let path = crate::flight::write_report(&format!("GPU device lost: {why}"));
    inku_diag::log::error(format!(
        "GPU device lost ({why}): no GPU work from now on; report: {}",
        crate::flight::beside_log(path)
    ));
}

/// `INKU_GPU_LOSE=<seconds>`: lose the device that long from now (see the module notes).
pub(crate) fn lose_later_if_asked(context: &std::sync::Arc<GpuContext>) {
    let Some(secs) = std::env::var("INKU_GPU_LOSE").ok().and_then(|v| v.parse::<f64>().ok()).filter(|s| *s >= 0.0) else { return };
    let weak = std::sync::Arc::downgrade(context);
    let _ = std::thread::Builder::new().name("inku-gpu-lose".into()).spawn(move || {
        std::thread::sleep(Duration::from_secs_f64(secs));
        if let Some(context) = weak.upgrade() {
            // (Said first, as the driver's own word of it comes with the call that fails.)
            declare_lost("destroyed on purpose (INKU_GPU_LOSE)");
            context.device.destroy();
        }
    });
}

impl GpuContext {
    /// Wait for the submit `index` (None: everything submitted) for at most `limit` (None: as
    /// long as the GPU makes progress). True once it finished; false on the limit or a lost
    /// device (then declared lost). Callbacks of finished work run here, as with a device poll.
    pub fn wait(&self, index: Option<wgpu::SubmissionIndex>, limit: Option<Duration>) -> bool {
        let mut part = inku_diag::part("wait for the GPU");
        let started = Instant::now();
        let mut panics = 0;
        let stalled_after = if self.software { STALLED_AFTER_SOFTWARE } else { STALLED_AFTER };
        loop {
            if device_lost() {
                return false;
            }
            let left = limit.map(|l| l.saturating_sub(started.elapsed()));
            let step = left.map_or(STEP, |l| l.min(STEP));
            let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.device.poll(wgpu::PollType::Wait { submission_index: index.clone(), timeout: Some(step) })
            }));
            match polled {
                Ok(Ok(_)) => {
                    if started.elapsed() >= NAMED_AFTER
                        && let Some(name) = crate::flight::waited_for(started)
                    {
                        part.turned_out(name);
                    }
                    return true;
                }
                Ok(Err(wgpu::PollError::Timeout)) => {
                    panics = 0;
                    if left.is_some_and(|l| l <= step) {
                        return false;
                    }
                    if crate::flight::stalled_for() >= stalled_after {
                        declare_lost(&format!("no GPU work finished for {} s", stalled_after.as_secs()));
                        return false;
                    }
                }
                Ok(Err(_)) => return false,
                Err(_) => {
                    panics += 1;
                    if panics >= PANICS {
                        declare_lost("a wait on the GPU failed");
                        return false;
                    }
                    inku_diag::log::note("a wait on the GPU panicked and is tried again (harmless if the GPU goes on)");
                }
            }
        }
    }

    /// Map `slice` for the CPU, waiting for the GPU to be done with it. None on a device problem.
    pub fn map(&self, slice: wgpu::BufferSlice<'_>, mode: wgpu::MapMode) -> Option<()> {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(mode, move |result| {
            let _ = tx.send(result);
        });
        if !self.wait(None, None) {
            return None;
        }
        rx.recv_timeout(Duration::from_secs(1)).ok()?.ok()
    }

    /// Run the callbacks of finished work, without waiting. False if the device is lost.
    pub fn poll(&self) -> bool {
        if device_lost() {
            return false;
        }
        let polled = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = self.device.poll(wgpu::PollType::Poll);
        }));
        if polled.is_err() {
            declare_lost("a poll of the GPU failed");
            return false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_wait_for_finished_work_returns_true() {
        let Some(context) = crate::test_context() else { return };
        let encoder = context.device.create_command_encoder(&Default::default());
        let index = context.submit("test wait", [encoder.finish()]);
        assert!(context.wait(index, None));
        assert!(context.wait(None, Some(std::time::Duration::from_secs(5))));
        assert!(context.poll());
    }
}
