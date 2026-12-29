//! What the app costs, measured: for the title bar and the overlay (`inku_ui::perf_hud`), the log and the benchmark.
//!
//!   * A frame is a turn of the window's frame clock in which GTK painted. It lasts until the next one begins; what was worked
//!     in it belongs to that time (`Frame`), so a slow frame and what made it slow are one entry.
//!   * "work" is all of a frame on the UI thread, from the clock's first signal to its last (GTK's own layout and drawing of
//!     the window too); "draw" is the part of it that builds the canvas.
//!   * "fps" is frames over the time they took, of the last second; "worst" is the longest of them, so a hitch stays
//!     readable for a moment. An idle window paints nothing, and the readout says "idle" rather than pretending.
//!   * What the kernel counts (`Used`): time on the processor and the GPU, memory.
//!   * All in real time, so a processor or GPU that has clocked down makes the same work look longer: compare two builds with
//!     `scripts/bench.sh`, not by eye.
//!   * Frames are counted per window (`Frames`, one per canvas): a second window (a second launch
//!     opens one in the same process) must not interleave its frames with the first's.
//!
//! Nothing here is written to a file by itself. Switched on by default; `INKU_PERF=0` turns it off.
//! When the diagnostic log (log.rs) is on, anything slower than the SLOW_* limits below is also
//! reported to it, merged per kind, so a hitch comes with its context but costs nothing otherwise.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::rc::Rc;
use std::time::{Duration, Instant};

/// A pause between two frames longer than this is the app resting, not a slow frame.
const REST_US: i64 = 250_000;
const SECOND_US: i64 = 1_000_000;
/// Frame intervals kept for the overlay's graph and percentiles.
pub const HISTORY_LEN: usize = 240;

// Past these, a measurement is worth a line in the diagnostic log.
const SLOW_FRAME_US: i64 = 50_000;
const SLOW_DRAW_MS: f64 = 33.0;
const SLOW_INPUT_US: u64 = 33_000;
const SLOW_GPU_WAIT_US: u64 = 30_000;
const SLOW_MIP_US: u64 = 50_000;

/// One frame, in ms: how long until the next began, and in that time the work on the UI thread and the part of it that built the canvas.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Frame {
    pub gap: f32,
    pub work: f32,
    pub draw: f32,
}

#[derive(Default)]
struct Stats {
    /// When the last frame began (microseconds, the clock of `glib::monotonic_time`), and the counters then.
    last: Option<(i64, Totals)>,
    /// The turn of the clock under way: when it began, the counters then, and whether GTK painted in it.
    turn: (i64, Totals),
    painted: bool,
    /// The next painting is only for the numbers (`aside`).
    aside: bool,
    /// Worked since the last frame began, before this turn; and in this turn.
    before: Frame,
    now: Frame,
    /// The last `HISTORY_LEN` frames, oldest first, with when each was over.
    history: VecDeque<(i64, Frame)>,
    /// Frames ever.
    count: u64,
    /// CPU time of the canvas's last draw, in milliseconds; when it started and ended (wall clock).
    draw_ms: f64,
    draw_span: Option<(Instant, Instant)>,
}

/// One window's frames: the title bar readout, the overlay's graph and the benchmark read it.
/// Cheap to clone (shared); main thread only.
#[derive(Clone, Default)]
pub struct Frames(Rc<RefCell<Stats>>);

pub fn enabled() -> bool {
    !matches!(std::env::var("INKU_PERF").as_deref(), Ok("0") | Ok("off") | Ok("false"))
}

impl Frames {
    /// The window's frame clock begins a turn (`now_us`: the time of `glib::monotonic_time`).
    pub fn began(&self, now_us: i64) {
        let s = &mut *self.0.borrow_mut();
        let done = std::mem::take(&mut s.now);
        s.before.work += done.work;
        s.before.draw += done.draw;
        s.turn = (now_us, if crate::log::enabled() { totals() } else { Totals::default() });
        s.painted = false;
    }

    /// In this turn GTK paints.
    pub fn painted(&self) {
        self.0.borrow_mut().painted = true;
    }

    /// The turn is over; it took this long on the UI thread.
    pub fn ended(&self, work: std::time::Duration) {
        let s = &mut *self.0.borrow_mut();
        s.now.work = work.as_secs_f32() * 1e3;
        if !s.painted {
            return;
        }
        if std::mem::take(&mut s.aside) {
            (s.last, s.before, s.now) = Default::default();
            s.history.clear();
            return;
        }
        // The frame before this one is over since this one began.
        let mut frame = std::mem::take(&mut s.before);
        if let Some((last, counted)) = s.last.replace(s.turn) {
            let gap = s.turn.0 - last;
            if gap >= REST_US {
                s.history.clear(); // The window rested: the graph starts again instead of drawing a fake spike.
            } else if gap > 0 {
                frame.gap = gap as f32 / 1e3;
                // A hitch inside a stream of frames (the one before was quick too), or a
                // sustained crawl. A lone slow repaint after a pause is just the app waking up.
                let streams = s.history.back().is_some_and(|(_, f)| f.gap < 2e-3 * SLOW_FRAME_US as f32);
                if gap >= SLOW_FRAME_US && streams {
                    slow_frame(frame, &counted, &s.turn.1);
                }
                s.history.push_back((s.turn.0, frame));
                if s.history.len() > HISTORY_LEN {
                    s.history.pop_front();
                }
            }
        }
        s.count += 1;
    }

    /// The window rests, and is painted once more only to show these numbers: that is no frame (or a window at rest would be
    /// told to crawl).
    pub fn aside(&self) {
        self.0.borrow_mut().aside = true;
    }

    /// How long ago the last turn began.
    pub fn since(&self, now_us: i64) -> Duration {
        Duration::from_micros((now_us - self.0.borrow().turn.0).max(0) as u64)
    }

    /// Times a stretch of this window's canvas drawing: hold it for the draw, let it drop at
    /// the end.
    pub fn draw_timer(&self) -> DrawTimer {
        DrawTimer(Instant::now(), self.clone())
    }

    /// The text for the title bar. `refresh_hz`: of the screen the window is on, if known.
    pub fn summary(&self, now_us: i64, refresh_hz: Option<f64>) -> String {
        let mut parts = match self.lately(now_us).as_deref().and_then(frame_stats) {
            Some(st) => {
                let hz = refresh_hz.map_or(String::new(), |hz| format!("/{hz:.0}"));
                vec![format!("{:.0}{hz} fps", 1e3 / st.avg_ms), format!("worst {:.1} ms", st.max_ms), format!("work {:.1} ms", st.work_ms)]
            }
            None => vec!["idle".to_string()],
        };
        parts.extend(rss_bytes().map(format_bytes));
        parts.join(" · ")
    }

    /// The frames of the last second. None while the window rests.
    pub fn lately(&self, now_us: i64) -> Option<Vec<Frame>> {
        let s = self.0.borrow();
        let last = s.last?.0;
        (now_us - last <= REST_US && !s.history.is_empty()).then(|| s.history.iter().filter(|(over, _)| last - over < SECOND_US).map(|(_, f)| *f).collect())
    }

    /// When the canvas's last draw started and ended.
    pub fn last_draw_span(&self) -> Option<(Instant, Instant)> {
        self.0.borrow().draw_span
    }

    /// CPU time of the canvas's last frame, in milliseconds.
    pub fn last_draw_ms(&self) -> f64 {
        self.0.borrow().draw_ms
    }

    /// The last frames, oldest first (none while the window rests).
    pub fn history(&self, now_us: i64) -> Vec<Frame> {
        self.lately(now_us).map_or(Vec::new(), |_| self.0.borrow().history.iter().map(|(_, f)| *f).collect())
    }

    /// How many there ever were.
    pub fn count(&self) -> u64 {
        self.0.borrow().count
    }
}

/// The UI thread had nothing to do for this long: what tells a stall from a pause.
pub fn ui_rested(time: std::time::Duration) {
    UI_REST_US.fetch_add(time.as_micros() as u64, Relaxed);
}

/// Log a slow frame under what took most of it, with all that is known of it.
fn slow_frame(frame: Frame, before: &Totals, now: &Totals) {
    if !crate::log::enabled() {
        return;
    }
    let (gap_ms, draw_ms) = (frame.gap as f64, frame.draw as f64);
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
        "UI thread at rest {rest_ms:.0} ms, frame work {:.0} ms, of it canvas drawing {draw_ms:.0} ms (waiting for the GPU {:.0}), pen input {input_ms:.0} ms, brush waits {:.0} ms, {} tiles uploaded, {} zoomed-out tiles built in {:.0} ms, last action: {}",
        frame.work,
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
        s.now.draw += ms as f32;
        s.draw_span = Some((self.0, end));
    }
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

/// Call early in `main`. Blocks of 8 MiB and more (whole pictures) come from the OS and go
/// straight back when freed; not smaller ones, which brushes make and free all the time (at 1 MiB
/// a wet stroke took a fifth more CPU). Left alone, glibc keeps every block up to the size of
/// the biggest one freed so far (32 MiB at most): one picture dropped, and the process stayed
/// 200 MB bigger from then on.
pub fn tune_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        const M_TRIM_THRESHOLD: i32 = -1;
        const M_MMAP_THRESHOLD: i32 = -3;
        unsafe extern "C" {
            fn mallopt(param: i32, value: i32) -> i32;
        }
        // SAFETY: mallopt takes plain numbers.
        unsafe {
            mallopt(M_MMAP_THRESHOLD, 8 << 20);
            // (Twice that, as glibc does by itself.)
            mallopt(M_TRIM_THRESHOLD, 16 << 20);
        }
    }
}

/// The heap in bytes: what is in use, and what is free (handed back to the OS or not, see
/// `trim_memory`): whether a big process holds much or was only big once. It walks the whole
/// heap: not while drawing.
pub fn heap_bytes() -> Option<(u64, u64)> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        /// glibc's `struct mallinfo2`, all `size_t`: [1] is unused, [4] in `mmap`ed blocks, [7] in
        /// use, [8] free.
        #[repr(C)]
        struct Info([usize; 10]);
        unsafe extern "C" {
            fn mallinfo2() -> Info;
        }
        // SAFETY: mallinfo2 takes nothing, returns plain numbers and is safe to call at any time.
        let Info(n) = unsafe { mallinfo2() };
        Some(((n[4] + n[7]) as u64, n[8] as u64))
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    None
}

/// The machine's memory in bytes: what is available now, and all of it (Linux).
pub fn system_memory() -> Option<(u64, u64)> {
    let bytes = |field| crate::log::read_meminfo_kb(field).map(|kb| kb << 10);
    Some((bytes("MemAvailable")?, bytes("MemTotal")?))
}

/// Resident memory of this process, in bytes (Linux).
pub fn rss_bytes() -> Option<u64> {
    status_bytes("VmRSS:")
}

/// The most it ever was, also between two looks at it.
pub fn peak_rss_bytes() -> Option<u64> {
    status_bytes("VmHWM:")
}

fn status_bytes(field: &str) -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status.lines().find_map(|l| l.strip_prefix(field))?.split_whitespace().next()?.parse().ok()?;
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
// They may be bumped from any thread (the GPU init thread, a worker, the UI thread).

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

/// A batch of zoomed-out tiles was handed to the GPU to reduce.
pub fn mip_batch(tiles: u64, us: u64) {
    if us >= SLOW_MIP_US {
        crate::log::metric("zoomed-out tile reduction batch > 50 ms", us as f64 / 1000.0, "ms");
    }
    MIP_TILES.fetch_add(tiles, Relaxed);
    MIP_US.fetch_add(us, Relaxed);
}

/// What the kernel says this process has used so far, and when that was read. None where it does not say.
#[derive(Clone, Copy, Debug)]
pub struct Used {
    pub at: Instant,
    /// Time on a processor: the UI thread's, and every thread's (that one in steps of 10 ms).
    pub ui: Option<Duration>,
    pub all: Option<Duration>,
    /// Time the GPU worked for it, GTK's drawing too.
    pub gpu: Option<Duration>,
    pub ram: Option<u64>,
    pub vram: Option<u64>,
}

/// Reads many small files of the kernel's: on a worker, now and then.
pub fn used() -> Used {
    let read = |path: String| std::fs::read_to_string(path).ok();
    // (The UI thread is the first one: its number is the process's.)
    let ui = read(format!("/proc/self/task/{}/schedstat", std::process::id())).and_then(|t| t.split_whitespace().next()?.parse().ok()).map(Duration::from_nanos);
    // (After the name, which may have spaces in it: user and system time are the 12th and 13th, in 1/100 s.)
    let all = read("/proc/self/stat".into()).and_then(|t| {
        let mut rest = t.rsplit_once(')')?.1.split_whitespace().skip(11).map(|v| v.parse::<u64>().ok());
        Some(Duration::from_millis((rest.next()?? + rest.next()??) * 10))
    });
    let (vram, gpu) = process_gpu().unzip();
    Used { at: Instant::now(), ui, all, gpu, ram: rss_bytes(), vram }
}

/// Video memory this process holds right now, as the kernel's DRM fdinfo reports it: for benchmarks and logs, not per frame.
pub fn process_vram_bytes() -> Option<u64> {
    process_gpu().map(|(vram, _)| vram)
}

/// Video memory (`drm-total-vram`) and time the GPU worked (`drm-engine-gfx` and `-compute`), summed over this process's DRM
/// clients, each counted once. None where the driver does not report it.
fn process_gpu() -> Option<(u64, Duration)> {
    let mut clients: std::collections::HashMap<u64, (u64, u64)> = std::collections::HashMap::new();
    for entry in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
        let field = |key: &str| {
            let mut parts = text.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix(':'))?.split_whitespace();
            let unit = |u: Option<&str>| match u {
                Some("KiB") => 1 << 10,
                Some("MiB") => 1 << 20,
                Some("GiB") => 1 << 30,
                _ => 1,
            };
            Some(parts.next()?.parse::<u64>().ok()? * unit(parts.next()))
        };
        if let (Some(client), Some(vram)) = (field("drm-client-id"), field("drm-total-vram")) {
            clients.insert(client, (vram, field("drm-engine-gfx").unwrap_or(0) + field("drm-engine-compute").unwrap_or(0)));
        }
    }
    (!clients.is_empty()).then(|| clients.values().fold((0, Duration::ZERO), |(vram, busy), c| (vram + c.0, busy + Duration::from_nanos(c.1))))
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

/// Of some frames: how long they were (mean, 95th / 99th percentile, longest), and the mean of what was worked in each (ms).
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct FrameStats {
    pub avg_ms: f32,
    pub p95_ms: f32,
    pub p99_ms: f32,
    pub max_ms: f32,
    pub work_ms: f32,
    pub draw_ms: f32,
}

/// None when there are none.
pub fn frame_stats(frames: &[Frame]) -> Option<FrameStats> {
    let mut sorted: Vec<f32> = frames.iter().map(|f| f.gap).collect();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f32| sorted[((sorted.len() as f32 - 1.0) * q).round() as usize];
    let mean = |of: fn(&Frame) -> f32| frames.iter().map(of).sum::<f32>() / frames.len() as f32;
    (!frames.is_empty()).then(|| FrameStats { avg_ms: mean(|f| f.gap), p95_ms: at(0.95), p99_ms: at(0.99), max_ms: at(1.0), work_ms: mean(|f| f.work), draw_ms: mean(|f| f.draw) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window's frames, each so many ms after the one before (its work, whether it painted), the first at 0.
    fn play(turns: &[(i64, u64, bool)]) -> (Frames, i64) {
        let (frames, mut now) = (Frames::default(), 0);
        for &(after, work, paints) in turns {
            now += after * 1000;
            frames.began(now);
            if paints {
                frames.painted();
            }
            frames.ended(Duration::from_millis(work));
        }
        (frames, now)
    }

    #[test]
    fn a_slow_frame_and_its_work_are_one_entry() {
        // The third works for 28 ms, so the next begins 30 ms after it.
        let (frames, now) = play(&[(0, 1, true), (4, 2, true), (4, 28, true), (30, 3, true), (4, 1, true)]);
        let all: Vec<_> = frames.history(now).iter().map(|f| (f.gap, f.work)).collect();
        assert_eq!(all, [(4.0, 1.0), (4.0, 2.0), (30.0, 28.0), (4.0, 3.0)]);
        assert_eq!(frames.count(), 5);
    }

    #[test]
    fn a_turn_without_a_picture_is_no_frame_but_its_work_counts() {
        let (frames, now) = play(&[(0, 1, true), (4, 2, false), (4, 1, true)]);
        assert_eq!(frames.history(now), [Frame { gap: 8.0, work: 3.0, draw: 0.0 }]);
    }

    #[test]
    fn painting_the_numbers_of_a_resting_window_is_no_frame() {
        let (frames, mut now) = play(&[(4, 1, true); 10]);
        for _ in 0..5 {
            now += 200_000; // (less than a rest: without `aside`, five frames a second)
            frames.aside();
            frames.began(now);
            frames.painted();
            frames.ended(Duration::from_millis(3));
            assert!(frames.lately(now).is_none() && frames.count() == 10);
        }
        // What moves next is counted from its first frame on.
        for _ in 0..3 {
            now += 4_000;
            frames.began(now);
            frames.painted();
            frames.ended(Duration::from_millis(1));
        }
        assert_eq!(frames.history(now), [Frame { gap: 4.0, work: 1.0, draw: 0.0 }; 2]);
    }

    #[test]
    fn the_rate_is_that_of_the_last_second_and_resting_is_idle() {
        // Two seconds at 20 ms, then one at 10 ms with one frame of 40 in it.
        let mut turns = vec![(20, 1, true); 100];
        turns.extend(vec![(10, 1, true); 96]);
        turns.push((40, 1, true));
        let (frames, now) = play(&turns);
        let lately = frames.lately(now).unwrap();
        let st = frame_stats(&lately).unwrap();
        assert_eq!((lately.len(), st.max_ms), (97, 40.0), "nothing from before it");
        assert!((1e3 / st.avg_ms - 97.0).abs() < 0.1, "97 frames in 1000 ms: {st:?}");
        assert!(frames.summary(now, Some(100.0)).starts_with("97/100 fps · worst 40.0 ms · work 1.0 ms"), "{}", frames.summary(now, None));
        assert!(frames.lately(now + REST_US + 1).is_none() && frames.summary(now + REST_US + 1, None).starts_with("idle"));
    }

    #[test]
    fn the_kernel_counts_what_is_worked() {
        // (Worked, not waited: on a busy computer this thread gets only some of the time.)
        let mine = || Some(Duration::from_nanos(std::fs::read_to_string("/proc/thread-self/schedstat").ok()?.split_whitespace().next()?.parse().ok()?));
        let before = used();
        let (Some(all), Some(from)) = (before.all, mine()) else { return crate::skip_test("no /proc") };
        while mine().unwrap() - from < Duration::from_millis(120) {
            std::hint::black_box(from);
        }
        let after = used();
        // (Counted in 1/100 s; other tests work beside this one: at least that long.)
        assert!(after.all.unwrap() - all >= Duration::from_millis(100), "{before:?} {after:?}");
        assert!(after.at - before.at >= Duration::from_millis(120) && after.ram > Some(1 << 20));
    }

    #[test]
    fn sizes_read_naturally() {
        assert_eq!(format_bytes(412 * 1024 * 1024), "412 MB");
        assert_eq!(format_bytes(1536 * 1024 * 1024), "1.5 GB");
    }

    #[test]
    fn frame_stats_percentiles() {
        let mut frames = vec![Frame { gap: 4.0, work: 1.0, draw: 0.5 }; 99];
        frames.push(Frame { gap: 40.0, work: 11.0, draw: 0.5 });
        let st = frame_stats(&frames).unwrap();
        assert_eq!((st.max_ms, st.p95_ms), (40.0, 4.0));
        assert!((st.avg_ms - 4.36).abs() < 0.01 && (st.work_ms - 1.1).abs() < 0.01 && st.draw_ms == 0.5, "{st:?}");
        assert!(frame_stats(&[]).is_none());
    }
}
