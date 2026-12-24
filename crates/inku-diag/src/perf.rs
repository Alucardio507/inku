//! The performance readout for the title bar: raw per-frame numbers, nothing averaged.
//!
//! What is shown
//!   * "fps" is the rate of the last frame alone (1 / the time since the frame before it), so a
//!     hitch shows up the moment it happens instead of being smeared over a second.
//!   * "worst" is the longest single frame of the last second (a peak hold, so a hitch stays
//!     readable for a moment). It is a maximum, not a mean.
//!   * "draw" is the CPU time of the canvas's last frame (building the scene and uploading
//!     changed tiles), unsmoothed.
//!   * Frames are counted when GTK has actually painted one (`FrameClock::after-paint`). An idle
//!     window paints nothing, so the readout says "idle" rather than pretending.
//!   * Memory is the resident set of the process (`VmRSS`).
//!   * Frames are counted per window (`Frames`, one per canvas): a second window (a second launch
//!     opens one in the same process) must not interleave its frames with the first's.
//!
//! Nothing here is written to a file by itself. Switched on by default; `INKU_PERF=0` turns it off.
//! When the diagnostic log (log.rs) is on, anything slower than the SLOW_* limits below is also
//! reported to it, merged per kind, so a hitch comes with its context but costs nothing otherwise.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::time::Instant;

/// A pause between two frames longer than this is the app resting, not a slow frame.
const REST_US: i64 = 250_000;
/// How long the "worst" frame is held.
const HOLD_US: i64 = 1_000_000;
/// Frame intervals kept for the overlay's graph and percentiles.
pub const HISTORY_LEN: usize = 240;

// Past these, a measurement is worth a line in the diagnostic log.
const SLOW_FRAME_US: i64 = 50_000;
const SLOW_DRAW_MS: f64 = 33.0;
const SLOW_INPUT_US: u64 = 33_000;
const SLOW_GPU_WAIT_US: u64 = 30_000;
const SLOW_MIP_US: u64 = 50_000;

#[derive(Default)]
struct Stats {
    /// When the last frame was painted (microseconds, the frame clock's own timeline).
    last: Option<i64>,
    /// Recent frame intervals as (when painted, interval), for the peak hold.
    gaps: VecDeque<(i64, i64)>,
    /// CPU time of the canvas's last frame, in milliseconds.
    draw_ms: f64,
    /// Longest canvas draw since the readout last asked (peak hold for the overlay).
    draw_peak_ms: f64,
    /// The last `HISTORY_LEN` frame intervals in milliseconds, oldest first (the graph).
    history: VecDeque<f32>,
    /// Canvas CPU draw time of each frame in `history` (ms, the same frames; 0 = not redrawn).
    draw_history: VecDeque<f32>,
    /// Canvas draw time since the last painted frame, summed (ms).
    draw_pending_ms: f32,
    /// When the canvas's last draw started and ended (wall clock).
    draw_span: Option<(Instant, Instant)>,
    /// The counters at the last frame: what a slow one did beyond it.
    at_last: Totals,
}

/// One window's frames: the title bar readout, the overlay's graph and the benchmark read it.
/// Cheap to clone (shared); main thread only.
#[derive(Clone, Default)]
pub struct Frames(Rc<RefCell<Stats>>);

pub fn enabled() -> bool {
    !matches!(std::env::var("INKU_PERF").as_deref(), Ok("0") | Ok("off") | Ok("false"))
}

impl Frames {
    /// A frame of this window was painted at `now_us` (its frame clock's time).
    pub fn frame(&self, now_us: i64) {
        let mut s = self.0.borrow_mut();
        if let Some(prev) = s.last {
            let gap = now_us - prev;
            if gap > 0 && gap < REST_US {
                // A hitch inside a stream of frames (the one before was quick too), or a
                // sustained crawl. A lone slow repaint after a pause is just the app waking up.
                let after_stream = s.gaps.back().is_some_and(|&(_, g)| g < 2 * SLOW_FRAME_US);
                if gap >= SLOW_FRAME_US && after_stream {
                    slow_frame(gap as f64 / 1000.0, s.draw_pending_ms as f64, &s.at_last);
                }
                s.gaps.push_back((now_us, gap));
                s.history.push_back(gap as f32 / 1000.0);
                let draw = s.draw_pending_ms;
                s.draw_history.push_back(draw);
                while s.history.len() > HISTORY_LEN {
                    s.history.pop_front();
                }
                while s.draw_history.len() > HISTORY_LEN {
                    s.draw_history.pop_front();
                }
            } else if gap >= REST_US {
                // The window rested: the graph starts again instead of drawing a fake spike.
                s.history.clear();
                s.draw_history.clear();
            }
        }
        s.draw_pending_ms = 0.0;
        if crate::log::enabled() {
            s.at_last = totals();
        }
        s.last = Some(now_us);
        while s.gaps.front().is_some_and(|&(t, _)| t < now_us - HOLD_US) {
            s.gaps.pop_front();
        }
    }

    /// Times a stretch of this window's canvas drawing: hold it for the draw, let it drop at
    /// the end.
    pub fn draw_timer(&self) -> DrawTimer {
        DrawTimer(Instant::now(), self.clone())
    }

    /// The text for the title bar. `now_us` is the frame clock's present time and `refresh_hz`
    /// the refresh rate of the screen the window is on, if known.
    pub fn summary(&self, now_us: i64, refresh_hz: Option<f64>) -> String {
        let (last, gaps, draw_ms) = {
            let s = self.0.borrow();
            (s.last, s.gaps.iter().copied().collect::<Vec<_>>(), s.draw_ms)
        };
        let mut parts = Vec::new();
        match readout(last, &gaps, now_us) {
            Some((fps, worst_ms)) => {
                let hz = refresh_hz.map_or(String::new(), |hz| format!("/{hz:.0}"));
                parts.push(format!("{fps:.0}{hz} fps"));
                parts.push(format!("worst {worst_ms:.1} ms"));
                parts.push(format!("draw {draw_ms:.1} ms"));
            }
            None => parts.push("idle".to_string()),
        }
        if let Some(rss) = rss_bytes() {
            parts.push(format_bytes(rss));
        }
        parts.join(" · ")
    }

    /// The longest canvas draw since the last call, in milliseconds (peak hold, then reset).
    pub fn take_draw_peak_ms(&self) -> f64 {
        std::mem::take(&mut self.0.borrow_mut().draw_peak_ms)
    }

    /// When the canvas's last draw started and ended.
    pub fn last_draw_span(&self) -> Option<(Instant, Instant)> {
        self.0.borrow().draw_span
    }

    /// CPU time of the canvas's last frame, in milliseconds.
    pub fn last_draw_ms(&self) -> f64 {
        self.0.borrow().draw_ms
    }

    /// The recent frame intervals in milliseconds, oldest first (empty while the window rests).
    pub fn history(&self) -> Vec<f32> {
        self.0.borrow().history.iter().copied().collect()
    }

    /// The canvas's CPU draw time of each frame in `history` (ms, same length and order).
    pub fn draw_history(&self) -> Vec<f32> {
        self.0.borrow().draw_history.iter().copied().collect()
    }
}

/// The UI thread had nothing to do for this long: what tells a stall from a pause.
pub fn ui_rested(time: std::time::Duration) {
    UI_REST_US.fetch_add(time.as_micros() as u64, Relaxed);
}

/// Log a slow frame under what took most of it, with all that is known of it.
fn slow_frame(gap_ms: f64, draw_ms: f64, before: &Totals) {
    if !crate::log::enabled() {
        return;
    }
    let now = totals();
    let ms = |now: u64, before: u64| now.saturating_sub(before) as f64 / 1000.0;
    let input_ms = ms(now.input_total_us, before.input_total_us);
    let rest_ms = ms(now.ui_rest_us, before.ui_rest_us);
    let label = if rest_ms > gap_ms * 0.6 {
        "gap between frames (> 50 ms) with the UI thread at rest: nothing asked for a frame, or the desktop held it back (a hitch only if something was moving)"
    } else if draw_ms.max(input_ms) < gap_ms * 0.4 {
        "slow frame (> 50 ms between paints), mostly other work on the UI thread (not canvas drawing, not pen input: GTK, panels, layers, files)"
    } else if draw_ms >= input_ms {
        "slow frame (> 50 ms between paints), mostly canvas drawing"
    } else {
        "slow frame (> 50 ms between paints), mostly pen input (the stroke engine)"
    };
    let why = format!(
        "UI thread at rest {rest_ms:.0} ms, canvas drawing {draw_ms:.0} ms (waiting for the GPU {:.0}), pen input {input_ms:.0} ms, brush waits {:.0} ms, {} tiles uploaded, {} zoomed-out tiles built in {:.0} ms, last action: {}",
        ms(now.composite_wait_us, before.composite_wait_us),
        ms(now.gpu_wait_us, before.gpu_wait_us),
        now.gpu_tile_uploads.saturating_sub(before.gpu_tile_uploads) + now.tex_uploads.saturating_sub(before.tex_uploads),
        now.mip_tiles.saturating_sub(before.mip_tiles),
        ms(now.mip_us, before.mip_us),
        crate::actions::last().unwrap_or_else(|| "none".into()),
    );
    crate::log::metric_because(label, gap_ms, "ms", &why);
}

/// Times a stretch of canvas drawing (`Frames::draw_timer`).
pub struct DrawTimer(Instant, Frames);

impl Drop for DrawTimer {
    fn drop(&mut self) {
        let end = Instant::now();
        let ms = (end - self.0).as_secs_f64() * 1000.0;
        if ms >= SLOW_DRAW_MS {
            crate::log::metric("canvas draw on CPU > 33 ms", ms, "ms");
        }
        let mut s = self.1.0.borrow_mut();
        s.draw_ms = ms;
        s.draw_pending_ms += ms as f32;
        s.draw_span = Some((self.0, end));
        if ms > s.draw_peak_ms {
            s.draw_peak_ms = ms;
        }
    }
}

/// The last frame's rate and the longest frame interval (ms) held since `now_us - HOLD_US`,
/// from the paint time of the last frame, the recent (time, interval) pairs and the present
/// time. None when the window is resting.
fn readout(last: Option<i64>, gaps: &[(i64, i64)], now_us: i64) -> Option<(f64, f64)> {
    let last = last?;
    if now_us - last > REST_US {
        return None;
    }
    let (_, last_gap) = *gaps.last().filter(|&&(t, _)| t == last)?;
    let worst = gaps.iter().filter(|&&(t, _)| t >= now_us - HOLD_US).map(|&(_, g)| g).max().unwrap_or(last_gap);
    Some((1e6 / last_gap as f64, worst as f64 / 1000.0))
}

/// Hands freed memory back to the OS. Dropping a huge drawing frees thousands of 330 KB tile
/// buffers, but glibc keeps freed blocks in its arenas (one per worker thread too, and the
/// parallel code allocates from several threads), so the process size would stay at its peak.
/// `malloc_trim` returns every free page of every arena. No-op where it does not exist.
pub fn trim_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // Edition 2024: foreign blocks are `unsafe extern`.
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's malloc_trim takes no pointers and is safe to call at any time.
        unsafe {
            malloc_trim(0);
        }
    }
}

/// The machine's memory in bytes: what is available now, and all of it (Linux).
pub fn system_memory() -> Option<(u64, u64)> {
    let bytes = |field| crate::log::read_meminfo_kb(field).map(|kb| kb << 10);
    Some((bytes("MemAvailable")?, bytes("MemTotal")?))
}

/// Resident memory of this process, in bytes (Linux).
pub fn rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status.lines().find_map(|l| l.strip_prefix("VmRSS:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

pub fn format_bytes(b: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    let mb = b as f64 / MB;
    if mb >= 1024.0 { format!("{:.1} GB", mb / 1024.0) } else { format!("{mb:.0} MB") }
}


// ---- detailed counters (the performance overlay) ---------------------------------------------
//
// Everything below is lock-free and costs a few nanoseconds per call, so the instrumentation is
// always compiled in and always on: only the *display* is switched by the setting. The counters
// are cumulative; the overlay turns them into per-second rates by differencing two readings.
// They may be bumped from any thread (the GPU init thread, the mip worker, the UI thread).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static GPU_SUBMITS: AtomicU64 = AtomicU64::new(0);
static GPU_WAIT_US: AtomicU64 = AtomicU64::new(0);
static GPU_READBACK_BYTES: AtomicU64 = AtomicU64::new(0);
static GPU_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static GPU_TILE_UPLOADS: AtomicU64 = AtomicU64::new(0);
/// Last brush submit's pure GPU execution time (timestamp queries), in nanoseconds; 0 = unknown.
static GPU_EXEC_NS: AtomicU64 = AtomicU64::new(0);
/// Sum and count of every GPU-timed brush submit (the benchmark reports their total).
static GPU_EXEC_TOTAL_NS: AtomicU64 = AtomicU64::new(0);
static GPU_EXEC_COUNT: AtomicU64 = AtomicU64::new(0);
static MIP_TILES: AtomicU64 = AtomicU64::new(0);
static MIP_US: AtomicU64 = AtomicU64::new(0);
static TEX_UPLOADS: AtomicU64 = AtomicU64::new(0);
static TEX_BYTES: AtomicU64 = AtomicU64::new(0);
/// Time the last pointer-motion batch took to apply (stroke engine included), microseconds.
static INPUT_US: AtomicU64 = AtomicU64::new(0);
static INPUT_TOTAL_US: AtomicU64 = AtomicU64::new(0);
static INPUT_PEAK_US: AtomicU64 = AtomicU64::new(0);
static INPUT_EVENTS: AtomicU64 = AtomicU64::new(0);
static UI_REST_US: AtomicU64 = AtomicU64::new(0);
/// Canvas frames composited on the GPU, and the time spent waiting for them to finish.
static COMPOSITES: AtomicU64 = AtomicU64::new(0);
static COMPOSITE_WAIT_US: AtomicU64 = AtomicU64::new(0);
/// Frames in which visible tiles with content had no picture at any level (a hole: the layers
/// under them showed through), and how many tiles that was in all.
static HOLE_FRAMES: AtomicU64 = AtomicU64::new(0);
static HOLE_TILES: AtomicU64 = AtomicU64::new(0);
/// Verified GPU strokes: resident tiles compared with the document, and pixels that differed.
static VERIFIED_TILES: AtomicU64 = AtomicU64::new(0);
static VERIFY_MISMATCHES: AtomicU64 = AtomicU64::new(0);
static FRAME_TILES_VERIFIED: AtomicU64 = AtomicU64::new(0);
static FRAME_TILES_WRONG: AtomicU64 = AtomicU64::new(0);
/// Frames drawn from the CPU-sampled picture instead of tile textures.
static CPU_PICTURES: AtomicU64 = AtomicU64::new(0);
static ADAPTER: Mutex<String> = Mutex::new(String::new());

/// One brush submit finished: how long the CPU waited for the GPU, and what came back.
pub fn gpu_submit(wait_us: u64, readback_bytes: u64) {
    if wait_us >= SLOW_GPU_WAIT_US {
        crate::log::metric("CPU waiting on GPU brush submit > 30 ms", wait_us as f64 / 1000.0, "ms");
    }
    GPU_SUBMITS.fetch_add(1, Relaxed);
    GPU_WAIT_US.fetch_add(wait_us, Relaxed);
    GPU_READBACK_BYTES.fetch_add(readback_bytes, Relaxed);
}

/// A tile went to the GPU (bytes written to its buffers).
pub fn gpu_tile_upload(bytes: u64) {
    GPU_TILE_UPLOADS.fetch_add(1, Relaxed);
    GPU_UPLOAD_BYTES.fetch_add(bytes, Relaxed);
}

/// The GPU's own measurement of the last brush submit (nanoseconds).
pub fn gpu_exec_ns(ns: u64) {
    GPU_EXEC_NS.store(ns, Relaxed);
    GPU_EXEC_TOTAL_NS.fetch_add(ns, Relaxed);
    GPU_EXEC_COUNT.fetch_add(1, Relaxed);
}

/// A batch of zoomed-out tiles was reduced (on the GPU or the CPU).
pub fn mip_batch(tiles: u64, us: u64, on_gpu: bool) {
    if us >= SLOW_MIP_US {
        // Separate labels so the log shows whether the slow batches ran on the GPU or the CPU.
        let label = if on_gpu {
            "zoomed-out tile reduction batch (GPU Lanczos) > 50 ms"
        } else {
            "zoomed-out tile reduction batch (CPU) > 50 ms"
        };
        crate::log::metric(label, us as f64 / 1000.0, "ms");
    }
    MIP_TILES.fetch_add(tiles, Relaxed);
    MIP_US.fetch_add(us, Relaxed);
    if !on_gpu {
        MIP_CPU_TILES.fetch_add(tiles, Relaxed);
    }
}

/// Zoomed-out tiles reduced on the CPU (a subset of the `mip_batch` tiles).
static MIP_CPU_TILES: AtomicU64 = AtomicU64::new(0);

/// Video memory this process holds right now, as the kernel's DRM fdinfo reports it (Linux;
/// `drm-total-vram` summed over this process's DRM clients, each counted once). None where the
/// driver does not report it. Reads a few small /proc files: for benchmarks and logs, not per frame.
pub fn process_vram_bytes() -> Option<u64> {
    let mut clients: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for entry in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
        let (mut client, mut vram) = (None, None);
        for line in text.lines() {
            let Some((key, value)) = line.split_once(':') else { continue };
            match key.trim() {
                "drm-client-id" => client = Some(value.trim().to_string()),
                "drm-total-vram" => {
                    let mut parts = value.split_whitespace();
                    let n: u64 = parts.next().and_then(|v| v.parse().ok()).unwrap_or(0);
                    let unit = match parts.next() {
                        Some("KiB") => 1 << 10,
                        Some("MiB") => 1 << 20,
                        Some("GiB") => 1 << 30,
                        _ => 1,
                    };
                    vram = Some(n * unit);
                }
                _ => {}
            }
        }
        if let (Some(client), Some(vram)) = (client, vram) {
            clients.insert(client, vram);
        }
    }
    (!clients.is_empty()).then(|| clients.values().sum())
}

/// A tile texture was handed to GDK.
pub fn texture_upload(bytes: u64) {
    TEX_UPLOADS.fetch_add(1, Relaxed);
    TEX_BYTES.fetch_add(bytes, Relaxed);
}

/// Applying one pointer-motion batch took `us` microseconds.
pub fn input_event(us: u64) {
    if us >= SLOW_INPUT_US {
        crate::log::metric("pointer batch (stroke engine) > 33 ms", us as f64 / 1000.0, "ms");
    }
    INPUT_US.store(us, Relaxed);
    INPUT_TOTAL_US.fetch_add(us, Relaxed);
    INPUT_PEAK_US.fetch_max(us, Relaxed);
    INPUT_EVENTS.fetch_add(1, Relaxed);
}

/// The GPU canvas composited a frame; `wait_us` is how long the UI thread waited for it.
pub fn canvas_composite(wait_us: u64) {
    COMPOSITES.fetch_add(1, Relaxed);
    COMPOSITE_WAIT_US.fetch_add(wait_us, Relaxed);
}

/// A frame was drawn with `n` visible tiles missing their picture (only call with n > 0).
pub fn tile_holes(n: u64) {
    HOLE_FRAMES.fetch_add(1, Relaxed);
    HOLE_TILES.fetch_add(n, Relaxed);
}

/// A GPU stroke's resident tiles were checked against the document (see `VERIFY_GPU_STROKES`).
pub fn gpu_stroke_verified(tiles: u64, differing_pixels: u64) {
    VERIFIED_TILES.fetch_add(tiles, Relaxed);
    VERIFY_MISMATCHES.fetch_add(differing_pixels, Relaxed);
}

/// Frame verification (see `TileTextureCache::gpu_verify_frame`): tiles compared, and wrong.
pub fn frame_tiles_verified(tiles: u64, wrong: u64) {
    FRAME_TILES_VERIFIED.fetch_add(tiles, Relaxed);
    FRAME_TILES_WRONG.fetch_add(wrong, Relaxed);
}

/// A frame was drawn from the CPU-sampled picture (the slow fallback path).
pub fn cpu_picture() {
    CPU_PICTURES.fetch_add(1, Relaxed);
}

/// Names the compute adapter for the overlay ("" while there is none).
pub fn set_gpu_info(text: String) {
    *ADAPTER.lock().unwrap_or_else(|e| e.into_inner()) = text;
}

pub fn gpu_info() -> String {
    ADAPTER.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Cumulative counters at one moment.
#[derive(Clone, Copy, Default)]
pub struct Totals {
    pub gpu_submits: u64,
    pub gpu_wait_us: u64,
    pub gpu_readback_bytes: u64,
    pub gpu_upload_bytes: u64,
    pub gpu_tile_uploads: u64,
    pub gpu_exec_ns: u64,
    pub gpu_exec_total_ns: u64,
    pub gpu_exec_count: u64,
    pub mip_tiles: u64,
    pub mip_us: u64,
    pub mip_cpu_tiles: u64,
    pub tex_uploads: u64,
    pub tex_bytes: u64,
    pub input_us: u64,
    pub input_total_us: u64,
    pub input_events: u64,
    /// The UI thread waiting for something to do.
    pub ui_rest_us: u64,
    pub composites: u64,
    pub composite_wait_us: u64,
    pub hole_frames: u64,
    pub hole_tiles: u64,
    pub cpu_pictures: u64,
    pub verified_tiles: u64,
    pub verify_mismatches: u64,
    pub frame_tiles_verified: u64,
    pub frame_tiles_wrong: u64,
}

pub fn totals() -> Totals {
    Totals {
        gpu_submits: GPU_SUBMITS.load(Relaxed),
        gpu_wait_us: GPU_WAIT_US.load(Relaxed),
        gpu_readback_bytes: GPU_READBACK_BYTES.load(Relaxed),
        gpu_upload_bytes: GPU_UPLOAD_BYTES.load(Relaxed),
        gpu_tile_uploads: GPU_TILE_UPLOADS.load(Relaxed),
        gpu_exec_ns: GPU_EXEC_NS.load(Relaxed),
        gpu_exec_total_ns: GPU_EXEC_TOTAL_NS.load(Relaxed),
        gpu_exec_count: GPU_EXEC_COUNT.load(Relaxed),
        mip_tiles: MIP_TILES.load(Relaxed),
        mip_us: MIP_US.load(Relaxed),
        mip_cpu_tiles: MIP_CPU_TILES.load(Relaxed),
        tex_uploads: TEX_UPLOADS.load(Relaxed),
        tex_bytes: TEX_BYTES.load(Relaxed),
        input_us: INPUT_US.load(Relaxed),
        input_total_us: INPUT_TOTAL_US.load(Relaxed),
        input_events: INPUT_EVENTS.load(Relaxed),
        ui_rest_us: UI_REST_US.load(Relaxed),
        composites: COMPOSITES.load(Relaxed),
        composite_wait_us: COMPOSITE_WAIT_US.load(Relaxed),
        hole_frames: HOLE_FRAMES.load(Relaxed),
        hole_tiles: HOLE_TILES.load(Relaxed),
        cpu_pictures: CPU_PICTURES.load(Relaxed),
        verified_tiles: VERIFIED_TILES.load(Relaxed),
        verify_mismatches: VERIFY_MISMATCHES.load(Relaxed),
        frame_tiles_verified: FRAME_TILES_VERIFIED.load(Relaxed),
        frame_tiles_wrong: FRAME_TILES_WRONG.load(Relaxed),
    }
}

/// The longest pointer batch since the last call, in microseconds (peak hold, then reset).
pub fn take_input_peak_us() -> u64 {
    INPUT_PEAK_US.swap(0, Relaxed)
}

/// Frame-time statistics of a window of intervals (milliseconds).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct FrameStats {
    pub avg_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
}

/// Mean, 95th / 99th percentile and maximum of `frames`. None when there are none.
pub fn frame_stats(frames: &[f32]) -> Option<FrameStats> {
    if frames.is_empty() {
        return None;
    }
    let mut sorted = frames.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f32| -> f32 {
        let i = ((sorted.len() as f32 - 1.0) * q).round() as usize;
        sorted[i.min(sorted.len() - 1)]
    };
    Some(FrameStats {
        avg_ms: sorted.iter().sum::<f32>() / sorted.len() as f32,
        p95_ms: at(0.95),
        p99_ms: at(0.99),
        max_ms: *sorted.last().unwrap_or(&0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames `interval_us` apart, ending at `end`, as (time, interval) pairs.
    fn steady(n: usize, interval_us: i64, end: i64) -> Vec<(i64, i64)> {
        (0..n as i64).map(|i| (end - (n as i64 - 1 - i) * interval_us, interval_us)).collect()
    }

    #[test]
    fn steady_240hz_reads_240() {
        let end = 10_000_000;
        let gaps = steady(300, 4167, end);
        let (fps, worst) = readout(Some(end), &gaps, end).unwrap();
        assert!((fps - 240.0).abs() < 1.0, "{fps}");
        assert!((worst - 4.167).abs() < 0.01, "{worst}");
    }

    #[test]
    fn one_slow_frame_shows_at_once_and_is_held() {
        let end = 10_000_000;
        let mut gaps = steady(300, 4167, end);
        gaps.last_mut().unwrap().1 = 25_000; // the latest frame took 25 ms
        let (fps, worst) = readout(Some(end), &gaps, end).unwrap();
        assert!((fps - 40.0).abs() < 0.1, "{fps}"); // not averaged with the fast ones
        assert!((worst - 25.0).abs() < 0.01, "{worst}");
        // A later fast frame: the rate is back up at once, the hitch is still held.
        gaps.push((end + 4167, 4167));
        let (fps, worst) = readout(Some(end + 4167), &gaps, end + 4167).unwrap();
        assert!((fps - 240.0).abs() < 1.0 && (worst - 25.0).abs() < 0.01, "{fps} {worst}");
    }

    #[test]
    fn resting_is_idle() {
        let gaps = steady(120, 16_667, 2_000_000);
        assert_eq!(readout(Some(2_000_000), &gaps, 6_000_000), None);
    }

    #[test]
    fn sizes_read_naturally() {
        assert_eq!(format_bytes(412 * 1024 * 1024), "412 MB");
        assert_eq!(format_bytes(1536 * 1024 * 1024), "1.5 GB");
    }

    #[test]
    fn frame_stats_percentiles() {
        let mut frames = vec![4.0f32; 99];
        frames.push(40.0);
        let st = frame_stats(&frames).unwrap();
        assert_eq!(st.max_ms, 40.0);
        assert_eq!(st.p95_ms, 4.0);
        assert!((st.avg_ms - 4.36).abs() < 0.01, "{}", st.avg_ms);
        assert!(frame_stats(&[]).is_none());
    }
}

