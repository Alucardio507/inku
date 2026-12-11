//! Results of GPU submits coming back to the CPU without stalling it: each submit copies its
//! results into a staging buffer of its own, which is mapped straight away; `collect` hands the
//! finished ones over in submit order and recycles their buffers. Shared by the brush engine
//! (`brush::gpu_ink`) and the Blend tool (`brush::gpu_wet`); `P` is what each keeps about a submit to read its
//! results.

use std::{
    collections::VecDeque,
    sync::{
        Arc,
        OnceLock,
        atomic::{AtomicU8, Ordering},
    },
};

/// Brush submits whose readback may still be on its way before the CPU blocks on the GPU. The
/// stroke alpha never leaves the device, so nothing a later submit computes depends on an
/// earlier readback: the results are only the *output* path, and can lag behind safely.
pub(crate) const MAX_IN_FLIGHT: usize = 3;

/// Whether brush readbacks are pipelined (the default). `INKU_BRUSH_SYNC=1` makes every pointer
/// event wait for its own results again, for comparing latency or debugging a driver.
pub(crate) fn async_readback_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("INKU_BRUSH_SYNC").is_ok_and(|v| {
            let v = v.trim();
            !v.is_empty() && v != "0"
        })
    })
}

/// How hard [`GpuBrushEngine::collect`] works to bring finished brush results home.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Collect {
    /// Apply what has already finished, in submit order. Never waits.
    Ready,
    /// Like `Ready`, but wait for the device if more than `MAX_IN_FLIGHT` submits are
    /// outstanding (back-pressure, so a slow GPU cannot queue unbounded work and memory).
    Throttle,
    /// Wait for everything outstanding. The end of a stroke, and failure recovery.
    All,
}


/// Give up on a readback that has not completed after this many 100 us sleeps (about 2 s).
const STALL_LIMIT: u32 = 20_000;

/// `Mapping::state` values, written by the `map_async` callback (which may run on any thread
/// that polls the device).
const MAP_WAITING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_FAILED: u8 = 2;

/// One submit whose staging buffer is being mapped.
struct Mapping<P> {
    staging: wgpu::Buffer,
    /// `MAP_WAITING` until the `map_async` callback has run, then `MAP_OK` or `MAP_FAILED`.
    state: Arc<AtomicU8>,
    /// Bytes of `staging` that are mapped.
    bytes: u64,
    info: P,
}

pub(crate) struct Readbacks<P> {
    label: &'static str,
    /// Idle staging buffers. Every submit in flight owns one of its own, because a buffer that
    /// is mapped cannot be copied into by the next submit.
    free: Vec<wgpu::Buffer>,
    /// Submits whose results have not been handed over yet, oldest first.
    pending: VecDeque<Mapping<P>>,
}

impl<P> Readbacks<P> {
    pub(crate) fn new(label: &'static str) -> Self {
        Self { label, free: Vec::new(), pending: VecDeque::new() }
    }

    /// Submits in flight, i.e. results not handed over yet.
    pub(crate) fn len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// A staging buffer of at least `bytes` for the next submit, recycled when one is free.
    pub(crate) fn staging(&mut self, device: &wgpu::Device, bytes: u64) -> wgpu::Buffer {
        if let Some(i) = self.free.iter().position(|b| b.size() >= bytes) {
            return self.free.swap_remove(i);
        }
        // Nothing big enough: retire a too-small spare instead of letting the pool grow.
        self.free.pop();
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(self.label),
            size: bytes.next_power_of_two().max(8192),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Track a submit (already queued) whose results are in the first `bytes` of `staging`. The
    /// results are asked for now but not waited for: the callback runs from whichever poll first
    /// sees the submit finished, and only flips a flag.
    pub(crate) fn push(&mut self, staging: wgpu::Buffer, bytes: u64, info: P) {
        let state = Arc::new(AtomicU8::new(MAP_WAITING));
        let flag = state.clone();
        staging.slice(..bytes).map_async(wgpu::MapMode::Read, move |result| {
            flag.store(if result.is_ok() { MAP_OK } else { MAP_FAILED }, Ordering::Release);
        });
        self.pending.push_back(Mapping { staging, state, bytes, info });
    }

    /// Hand finished submits to `apply`, oldest first: their mapped bytes and their `P`. Applying
    /// them in submit order gives the same result as waiting for each submit in turn. `mode` says
    /// whether to wait for the device at all. On any error the remaining results are dropped.
    pub(crate) fn collect(
        &mut self,
        instance: &wgpu::Instance,
        mode: Collect,
        mut apply: impl FnMut(&[u8], &P) -> Result<(), ()>,
    ) -> Result<(), ()> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let keep = match mode {
            Collect::Ready => usize::MAX,
            Collect::Throttle => MAX_IN_FLIGHT,
            Collect::All => 0,
        };
        // Cheap and non-blocking: runs the callbacks of everything that has finished.
        instance.poll_all(false);
        let (mut blocked_us, mut stalls, mut waited) = (0u64, 0u32, false);
        loop {
            let mut applied = 0usize;
            while self.pending.front().is_some_and(|p| p.state.load(Ordering::Acquire) != MAP_WAITING) {
                let Some(entry) = self.pending.pop_front() else { break };
                // The time spent blocked is charged to the first result it let through.
                if self.hand_over(entry, std::mem::take(&mut blocked_us), &mut apply).is_err() {
                    self.pending.clear();
                    return Err(());
                }
                applied += 1;
            }
            if self.pending.len() <= keep {
                return Ok(());
            }
            if applied > 0 {
                stalls = 0;
            } else if waited {
                // A finished device poll that still left the oldest map unresolved: give the
                // driver a moment, and give up rather than hang the UI forever.
                stalls += 1;
                if stalls > STALL_LIMIT {
                    self.pending.clear();
                    return Err(());
                }
                std::thread::sleep(std::time::Duration::from_micros(100));
            }
            let waiting = std::time::Instant::now();
            instance.poll_all(true);
            blocked_us += waiting.elapsed().as_micros() as u64;
            waited = true;
        }
    }

    /// One finished submit to `apply`, then its staging buffer back to the pool.
    fn hand_over(&mut self, entry: Mapping<P>, blocked_us: u64, apply: &mut impl FnMut(&[u8], &P) -> Result<(), ()>) -> Result<(), ()> {
        if entry.state.load(Ordering::Acquire) != MAP_OK {
            return Err(());
        }
        {
            let view = entry.staging.slice(..entry.bytes).get_mapped_range().map_err(|_| ())?;
            apply(&view, &entry.info)?;
        }
        entry.staging.unmap();
        // `blocked_us` is how long the CPU really stood still for this result: ~0 when the
        // pipeline works, which the overlay's "wait" figure shows.
        crate::perf::gpu_submit(blocked_us, entry.bytes);
        if self.free.len() <= MAX_IN_FLIGHT {
            self.free.push(entry.staging);
        }
        Ok(())
    }
}
