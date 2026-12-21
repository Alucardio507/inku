//! Results of GPU submits coming back to the CPU without stalling it: each submit copies its
//! results into a staging buffer of its own, which is mapped straight away; `collect` hands the
//! finished ones over in submit order and recycles their buffers. Shared by the brush engine
//! (`brush::gpu_ink`) and the Blend tool (`brush::gpu_wet`); `P` is what each keeps about a submit to read its
//! results. `Dirty` decides when a stroke's changed tiles come back at all (a bandwidth budget).
//! Held (`set_hold`), the finished ones are kept instead, to be handed over on another thread
//! (`take_held`, `Held::apply`), which sends their buffers back.

use inku_core::raster::IRect;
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

/// A stroke's results still on their way, taken from its engine when the pen lifts
/// (`Stroke::detach`): run on any thread, it waits for them and writes them into the sink.
pub type Detached = Box<dyn FnOnce(&mut dyn inku_doc::PixelSink) + Send>;

/// An engine's readbacks taken out of it, with what decodes them: waits for each and hands its
/// rectangles to `visit` in submit order (`collect(All)`).
pub(crate) type Visits = Box<dyn FnOnce(&mut dyn FnMut(&IRect, &[u32], &[u32])) + Send>;

/// What decodes one submit's mapped bytes and hands its rectangles to a `Visits`' `visit`.
pub(crate) type Home<P> = Box<dyn Fn(&[u8], &P, &mut dyn FnMut(&IRect, &[u32], &[u32])) -> Result<(), ()> + Send>;

fn lost(what: &str) {
    inku_diag::log::warn(format!("GPU {what} results were lost; part of this stroke may be missing"));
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
    /// Held (`set_hold`): the finished submits not handed over, oldest first, for `take_held`.
    held: Option<Vec<Mapping<P>>>,
    /// Staging buffers coming back from `Held::apply` on other threads.
    back: (std::sync::mpsc::Sender<wgpu::Buffer>, std::sync::mpsc::Receiver<wgpu::Buffer>),
}

/// Finished submits taken out of `Readbacks` (`take_held`), to be read on any thread.
pub(crate) struct Held<P> {
    entries: Vec<Mapping<P>>,
    back: std::sync::mpsc::Sender<wgpu::Buffer>,
}

impl<P> Held<P> {
    /// Hand each submit's mapped bytes and its `P` to `apply`, oldest first, then send its
    /// buffer back for reuse. On error the rest is dropped.
    pub(crate) fn apply(self, mut apply: impl FnMut(&[u8], &P) -> Result<(), ()>) -> Result<(), ()> {
        for entry in self.entries {
            {
                let view = entry.staging.slice(..entry.bytes).get_mapped_range().map_err(|_| ())?;
                apply(&view, &entry.info)?;
            }
            entry.staging.unmap();
            let _ = self.back.send(entry.staging);
        }
        Ok(())
    }
}

impl<P> Readbacks<P> {
    pub(crate) fn new(label: &'static str) -> Self {
        Self { label, free: Vec::new(), pending: VecDeque::new(), held: None, back: std::sync::mpsc::channel() }
    }

    /// Hold the finished submits (`take_held` takes them) instead of handing them to `collect`'s
    /// `apply`; or (false) hand them over again, what is held first.
    pub(crate) fn set_hold(&mut self, on: bool) {
        if on && self.held.is_none() {
            self.held = Some(Vec::new());
        } else if !on {
            debug_assert!(self.held.as_ref().is_none_or(Vec::is_empty), "held readbacks dropped: take_held first");
            self.held = None;
        }
    }

    /// The finished submits held since the last call (None: none, or not holding).
    pub(crate) fn take_held(&mut self) -> Option<Held<P>> {
        let held = self.held.as_mut().filter(|h| !h.is_empty())?;
        Some(Held { entries: std::mem::take(held), back: self.back.0.clone() })
    }

    /// The stroke ended: everything held and in flight is taken out, to be waited for and visited
    /// elsewhere, each submit through `home`. `what` names the results in the log if they are lost.
    pub(crate) fn detach(&mut self, context: &std::sync::Arc<inku_gpu::GpuContext>, what: &'static str, home: Home<P>) -> Visits
    where
        P: Send + 'static,
    {
        let context = context.clone();
        let held = self.take_held();
        let mut readbacks = std::mem::replace(self, Readbacks::new(self.label));
        readbacks.set_hold(false);
        Box::new(move |visit| {
            let held_ok = held.is_none_or(|h| h.apply(|view, info| home(view, info, visit)).is_ok());
            if !held_ok || readbacks.collect(&context, Collect::All, |view, info| home(view, info, visit)).is_err() {
                lost(what);
            }
        })
    }

    /// The results held since the last call, to be visited on any thread (as `detach`'s).
    pub(crate) fn held_visits(&mut self, what: &'static str, home: Home<P>) -> Option<Visits>
    where
        P: Send + 'static,
    {
        let held = self.take_held()?;
        Some(Box::new(move |visit| {
            if held.apply(|view, info| home(view, info, visit)).is_err() {
                lost(what);
            }
        }))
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
        while let Ok(buffer) = self.back.1.try_recv() {
            if self.free.len() <= MAX_IN_FLIGHT {
                self.free.push(buffer);
            }
        }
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
        context: &inku_gpu::GpuContext,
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
        if !context.poll() {
            self.pending.clear();
            return Err(());
        }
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
            if !context.wait(None, None) {
                self.pending.clear();
                return Err(());
            }
            blocked_us += waiting.elapsed().as_micros() as u64;
            waited = true;
        }
    }

    /// One finished submit to `apply`, then its staging buffer back to the pool.
    fn hand_over(&mut self, entry: Mapping<P>, blocked_us: u64, apply: &mut impl FnMut(&[u8], &P) -> Result<(), ()>) -> Result<(), ()> {
        if entry.state.load(Ordering::Acquire) != MAP_OK {
            return Err(());
        }
        if let Some(held) = self.held.as_mut() {
            inku_diag::perf::gpu_submit(blocked_us, entry.bytes);
            held.push(entry);
            return Ok(());
        }
        {
            let view = entry.staging.slice(..entry.bytes).get_mapped_range().map_err(|_| ())?;
            apply(&view, &entry.info)?;
        }
        entry.staging.unmap();
        // `blocked_us` is how long the CPU really stood still for this result: ~0 when the
        // pipeline works, which the overlay's "wait" figure shows.
        inku_diag::perf::gpu_submit(blocked_us, entry.bytes);
        if self.free.len() <= MAX_IN_FLIGHT {
            self.free.push(entry.staging);
        }
        Ok(())
    }
}

/// How many bytes a second a stroke's results may come back at while it is drawn (its end
/// always brings everything home). Strokes under it are read back after every pointer event,
/// as before; a brush that repaints much of the canvas at every event (a huge brush, zoomed
/// out) is read back less often, each tile once for all the events since its last readback,
/// instead of once per event.
pub(crate) const READBACK_BYTES_PER_SEC: f64 = 512e6;
/// What may come back at once before the budget applies.
const READBACK_BURST: f64 = 32e6;

#[cfg(test)]
thread_local! {
    /// Tests: no readback until one is forced (the end of a stroke), so a whole stroke comes
    /// back at once, however small; or (false) the budget as usual.
    pub(crate) static HOLD_READBACKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The pixels a GPU stroke changed that the document has not received yet, by canvas tile,
/// and when to fetch them (a bandwidth budget, `READBACK_BYTES_PER_SEC`). The engines compute
/// and show every event on the device at once; only the copy back into the document waits.
pub(crate) struct Dirty {
    tiles_w: usize,
    /// Per tile: the changed rectangle (canvas coordinates), `IRect::EMPTY` when clean.
    rects: Vec<IRect>,
    /// The tiles with a rectangle, in no order.
    list: Vec<usize>,
    tokens: f64,
    refilled: std::time::Instant,
}


impl Dirty {
    pub(crate) fn new(tiles_w: usize, tiles_h: usize) -> Self {
        Self {
            tiles_w,
            rects: vec![IRect::EMPTY; tiles_w * tiles_h],
            list: Vec::new(),
            tokens: READBACK_BURST,
            refilled: std::time::Instant::now(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.list.is_empty()
    }

    /// Mark `r` (canvas coordinates, clipped to the canvas) as changed on the device.
    pub(crate) fn add(&mut self, r: IRect) {
        if r.x0 >= r.x1 || r.y0 >= r.y1 || r.x0 < 0 || r.y0 < 0 {
            return;
        }
        let t = inku_doc::TILE;
        for ty in r.y0 / t..=(r.y1 - 1) / t {
            for tx in r.x0 / t..=(r.x1 - 1) / t {
                let i = ty as usize * self.tiles_w + tx as usize;
                let Some(cur) = self.rects.get_mut(i) else { continue };
                let part = IRect { x0: r.x0.max(tx * t), y0: r.y0.max(ty * t), x1: r.x1.min((tx + 1) * t), y1: r.y1.min((ty + 1) * t) };
                if cur.x0 > cur.x1 {
                    self.list.push(i);
                }
                *cur = cur.union(part);
            }
        }
    }

    /// Whether the budget allows a readback now (`force`: always, at the end of a stroke).
    pub(crate) fn due(&mut self, force: bool) -> bool {
        if self.list.is_empty() {
            return false;
        }
        #[cfg(test)]
        if !force && HOLD_READBACKS.get() {
            return false;
        }
        self.refill();
        force || self.tokens > 0.0
    }

    /// Whether a submit's own results (`bytes` of them) may come back with it, as a stroke
    /// within the budget does at every event: nothing is held back and the budget has room
    /// (it is spent). Otherwise the submit only marks what it changed (`add`).
    pub(crate) fn direct(&mut self, bytes: u64) -> bool {
        if !self.list.is_empty() {
            return false;
        }
        #[cfg(test)]
        if HOLD_READBACKS.get() {
            return false;
        }
        self.refill();
        if self.tokens <= 0.0 {
            return false;
        }
        self.tokens -= bytes as f64;
        true
    }

    fn refill(&mut self) {
        let now = std::time::Instant::now();
        let dt = now.duration_since(self.refilled).as_secs_f64();
        self.refilled = now;
        self.tokens = (self.tokens + dt * READBACK_BYTES_PER_SEC).min(READBACK_BURST);
    }

    /// Everything changed, as rectangles to read back, and the tracker emptied. Each rectangle
    /// covers a run of side-by-side changed tiles of one tile row (so every pixel in it lies in
    /// a tile the stroke made resident), from the first changed column to the last and the
    /// first changed row to the last. The bytes count against the budget.
    pub(crate) fn take(&mut self) -> Vec<IRect> {
        let mut tiles = std::mem::take(&mut self.list);
        tiles.sort_unstable();
        let mut out: Vec<IRect> = Vec::new();
        let mut prev: Option<usize> = None;
        for &i in &tiles {
            let r = std::mem::replace(&mut self.rects[i], IRect::EMPTY);
            match (prev, out.last_mut()) {
                (Some(p), Some(last)) if p + 1 == i && i % self.tiles_w != 0 => *last = last.union(r),
                _ => out.push(r),
            }
            prev = Some(i);
        }
        let bytes: f64 = out.iter().map(|r| 4.0 * (r.x1 - r.x0) as f64 * (r.y1 - r.y0) as f64).sum();
        self.tokens -= bytes;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_tiles_come_back_as_runs_of_one_tile_row() {
        let t = inku_doc::TILE;
        let mut d = Dirty::new(4, 2);
        d.add(IRect { x0: 10, y0: 20, x1: 2 * t + 5, y1: 30 });
        d.add(IRect { x0: 3 * t + 1, y0: t + 2, x1: 3 * t + 9, y1: t + 4 });
        d.add(IRect { x0: 0, y0: t - 1, x1: 3, y1: t + 1 }); // crosses into the second tile row
        assert!(d.due(true));
        let mut runs = d.take();
        runs.sort_by_key(|r| (r.y0, r.x0));
        assert_eq!(
            runs,
            vec![
                IRect { x0: 0, y0: 20, x1: 2 * t + 5, y1: t },
                IRect { x0: 0, y0: t, x1: 3, y1: t + 1 },
                IRect { x0: 3 * t + 1, y0: t + 2, x1: 3 * t + 9, y1: t + 4 },
            ]
        );
        assert!(d.is_empty() && !d.due(true));
    }
}
