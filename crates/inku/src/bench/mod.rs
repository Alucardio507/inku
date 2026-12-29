//! Scripted benchmark: drives the real canvas on the real frame clock and writes a report.
//!
//! Start here: `scripts/bench.sh` (builds, pins to the fast cores, runs N times, interleaves
//! A/B against a commit or env, prints only the verdict; `-h` for options). Underneath:
//!
//!   INKU_BENCH=quick cargo run --release     (about 25 s: 4096 px scenarios)
//!   INKU_BENCH=full  cargo run --release     (about 60 s: adds 16384 px scenarios)
//!   INKU_BENCH=pan,stroke-*,fx ...           (groups, names and prefix* patterns, mixed)
//!   INKU_BENCH=list                          (print every scenario and group with what it tests, quit)
//!   INKU_BENCH=ui                            (UI probes: dock panels driven by script, screenshotted)
//!   INKU_BENCH_PLAN=1                        (what would run and about how long, quit)
//!   INKU_BENCH_COMPARE=[base,]new            (compare result dirs, no window; see `inku-bench-stats`)
//! An unknown scenario name exits 2 with a suggestion (never a silent normal start).
//!
//! Groups: `quick`, `full`, `evil` (past what anyone does; `evil.rs`), `io` (file save/open), `fx` (one effect's preview per scenario),
//! `shots` (canvas pixels to `INKU_BENCH_SHOTS`
//! to compare renderers), `ui` (popovers opened/closed by script; each step is captured from the
//! real compositor with `spectacle` into `INKU_BENCH_SHOTS`, default `~/.cache/inku/shots`, so
//! surface/compositing bugs a widget snapshot cannot see show up; the report lists the files).
//!
//! Scenarios whose name contains `-hard` show zoomed-out pictures with hard (centre-sample) mips
//! instead of the default smooth ones. Each screenshot gets a `<name>.canvas` file beside it: the
//! canvas's four corners on screen, so comparisons can leave out the living background (it moves
//! on its own and differs from run to run).
//!
//! Output. `INKU_BENCH_DIR=dir` puts everything in one place: `report.txt` (for people),
//! `results.tsv` (every number, one per line, with the run's context and warnings as `#meta`;
//! format in `inku-bench-stats`), `shots/`, and with `INKU_BENCH_FRAMES=1` `frames/<scenario>.tsv`
//! (every frame: time, interval, CPU and its parts, input). Without it: `INKU_BENCH_OUT` (default
//! `~/.cache/inku/bench-<time>.txt`) with `.tsv` beside it. Both are rewritten after every scenario,
//! so a crash or hang leaves what was measured. stdout gets the report, or with
//! `INKU_BENCH_BRIEF=1` only the warnings and one line per scenario.
//!
//! Context and warnings: the commit (`-dirty` included), CPU pinning, governor, load, monitors
//! and the one the window is on, GPU, INKU_*/GSK_*/GDK_* env are recorded; a debug build, a
//! window on a slower monitor than the fastest, unpinned hybrid CPU, a busy machine, an unknown
//! INKU_* variable (typo) and a compositor holding frames back are warned about.
//!
//! Exit codes: 0 ok; 1 a check failed (screenshot, file I/O, wrong pixels under the verify
//! flags); 2 bad `INKU_BENCH`; 3 timed out (`INKU_BENCH_TIMEOUT` s, default twice the plan plus a
//! minute; 0 = off); 4 no frames for 5 s while idle (screens off / DPMS, locked, window hidden).
//! The run holds an idle inhibitor so the screens do not blank while it runs.
//!
//! `INKU_BENCH_HZ=N` (bench.sh `-c N`, which always sets it): capped runs paced by the app at N
//! Hz, whatever monitor the window is on. Each frame is the scripted step plus a full render of
//! the canvas (GPU composite included and finished), never presented, started at the next tick
//! of an N Hz clock once the previous one is done: the frame interval is a whole number of ticks
//! as under vsync, and between frames the app idles as it would waiting for the display (worker
//! threads and the GPU get that time). The canvas has a fixed size (`INKU_BENCH_SIZE=WxH` device
//! pixels, default 2560x1440): fullscreen on a monitor of exactly that size, else a window of
//! it on a monitor big enough (a warning when the desktop would not give it). GTK's own
//! compositing and presentation are not in it. Screenshots, UI probes and file I/O run on the
//! display clock. Unset: frames come at the display refresh (the monitor decides).
//! `INKU_BENCH_IMAGE=path` (bench.sh `-i`): a picture (JPEG XL, PNG, JPEG) or a folder of them;
//! scenarios start from it (at its size, as the bottom layer) instead of the synthetic drawing,
//! each the next picture of a folder in name order. `open-zoom` opens the next one mid-run.
//!
//! `INKU_BENCH_UNCAPPED=1`: no display refresh limit. Each frame is the scripted step plus a
//! full render of the canvas (GPU composite included and finished), done back to back and never
//! presented, so the numbers are the app's own cost per frame and the fps is what it could
//! reach. The script runs on a virtual 240 Hz clock (one step per frame, whatever monitor the
//! window is on); view animation still steps by real elapsed time. GTK's compositing
//! and presentation are not in it (the normal run measures those). Shots, UI probes and file
//! I/O always run normally.
//!
//! Isolation: the run uses the default settings (tools, brushes, preferences) in memory and
//! never writes them, so your own settings neither bias the numbers nor get changed; set
//! `INKU_BENCH_SETTINGS=user` to measure with yours. Pointer, keyboard and scroll input to the
//! window are ignored while it runs (closing the window still quits).
//! The app quits when the run is over; nothing is saved and no setting is changed.
//!
//! What is measured, per scenario, every frame:
//!   * frame interval: the time between two consecutive paints on the frame clock. At 240 Hz a
//!     perfect run is 4.17 ms every frame; "on time" counts frames under 1.5 refresh intervals,
//!     "missed" frames over 2 (at least one vblank skipped).
//!   * presented interval: the same from the compositor's presentation feedback, when GDK has it
//!     (what actually reached the screen). When inku paces the frames (`inku_ui::pacing`, the
//!     default; `INKU_FREE_FRAMES=0` leaves it to the compositor), frame intervals are on the
//!     monotonic clock, presentations come from inku's own feedback, and a `shown` line adds the
//!     refreshes a second with a new frame and the frames replaced before they were shown.
//!   * snapshot: CPU time of the canvas's scene build (`perf::DrawTimer`).
//!   * input: CPU time of the scripted pointer event (stroke engine, GPU submit and readback), or
//!     of showing an effect preview (the effect itself runs on a worker thread, as in the app).
//!   * release: CPU time of finishing a stroke (final readback and undo step).
//!   * worst frames: the five longest, when they fell (seconds into the scenario) and their parts.
//!   * counters over the scenario: tile holes, GPU submits / wait / execution time, uploads,
//!     mips, textures, composites, memory and VRAM.
//!
//! The scenario drives input from a tick callback, i.e. once per frame, with several pen samples
//! per event like a 1 kHz tablet delivers on a 240 Hz display.
//!
//! Files: the run and its frame loop here (`start`); `scenarios` (what each does, choosing
//! them), `drive` (each step's input), `report` (results, report, compare), `env` (the machine,
//! paths, the context block).

use inku_bench_stats as stats;
use crate::canvas::InkCanvas;
use inku_brush::tool::Tool;
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

mod scenarios;
mod drive;
mod report;
mod env;
mod evil;

pub use self::{env::*, report::*, scenarios::*};
use self::drive::*;

/// Pen samples per scripted pointer event (1 kHz tablet / 240 Hz display ≈ 4).
const SAMPLES_PER_EVENT: usize = 4;
/// Seconds at the start of a scenario that are reported separately (caches warm up there).
const WARMUP_S: f64 = 0.5;
/// Uncapped runs: how long one burst of frames may hold the main loop before GTK gets a turn
/// (to paint a progress frame and handle the window).
const BURST: std::time::Duration = std::time::Duration::from_millis(150);
/// Uncapped runs step the script at this many frames per (virtual) second, whatever display the
/// window is on, so their numbers compare across machines and monitors.
const UNCAPPED_HZ: f64 = 240.0;

use inku_fx::{EffectKind, Value};

#[derive(Default)]
struct Samples {
    frame_ms: Vec<f32>,
    snapshot_ms: Vec<f32>,
    input_ms: Vec<f32>,
    release_ms: Vec<f32>,
    /// Worker time of each effect preview (the effect alone, not showing it).
    effect_ms: Vec<f32>,
    presented_ms: Vec<f32>,
    /// When inku paces the frames (`inku_ui::pacing`): refreshes a second that showed a new frame,
    /// and the frames replaced before they were shown.
    shown_fps: Option<f32>,
    discarded: u64,
    /// Main-thread time of the whole frame (before-paint to after-paint).
    cpu_ms: Vec<f32>,
    /// From the start of the frame to the canvas snapshot: tick callbacks (scripted input,
    /// stroke pump), layout, and the widgets snapshotted before the canvas.
    before_ms: Vec<f32>,
    /// From the end of the canvas snapshot to after-paint: the overlays' snapshots, GSK render
    /// and the frame's submission.
    after_ms: Vec<f32>,
    warmup_worst_ms: f32,
    /// Frame counters of this scenario, for presentation feedback at the end.
    counters: Vec<i64>,
    /// Steps taken (VRAM is sampled every few of them) and the most VRAM seen (bytes).
    steps: u64,
    vram_peak: Option<u64>,
    /// Every measured frame, its parts lined up (for the worst frames and `INKU_BENCH_FRAMES`).
    frames: Vec<FrameRec>,
}

/// One measured frame (ms; NaN where that part was not measured). Uncapped: `frame` and `cpu`
/// are the frame's work, `before` the script step, `canvas` the render.
#[derive(Clone, Copy)]
struct FrameRec {
    /// Seconds into the scenario (warm-up included).
    t: f32,
    frame: f32,
    cpu: f32,
    before: f32,
    canvas: f32,
    after: f32,
    input: f32,
}

/// One finished scenario: name, fps, % of frames on time, p99 frame interval and p99 frame
/// CPU time (ms).
type RunResult = (&'static str, f32, f32, f32, f32);

struct Run {
    scenarios: Vec<&'static Scenario>,
    index: usize,
    /// Frame time (µs) at which the current scenario started; None until its first tick.
    started: Option<i64>,
    last_paint: Option<i64>,
    samples: Samples,
    report: String,
    /// Stroke state: whether the pen is down, and the scripted path parameter.
    pen_down: bool,
    /// The canvas has the selection `Action::Ants` or `Action::Transform(true)` made (dropped
    /// before any other scenario).
    selected: bool,
    /// A preset a scenario changed, to put back before the next one (`bench_preset`).
    restore_preset: Option<(Tool, inku_brush::preset::BrushPreset)>,
    stroke_t: f64,
    stroke_no: u32,
    pending_input_ms: Option<f32>,
    /// Wall-clock mark of the frame being processed: before-paint.
    frame_begin: Option<std::time::Instant>,
    /// The same on the monotonic clock (µs): frame intervals when inku paces the frames, as
    /// GTK's frame time is then only snapped to the refresh grid.
    frame_begin_us: Option<i64>,
    totals_before: inku_diag::perf::Totals,
    /// The process's CPU time when the scenario began (`process_cpu_ms`).
    cpu_before: Option<f64>,
    /// The refresh rate this scenario is measured against: the pace (`INKU_BENCH_HZ`) or the
    /// display's (`display_hz`).
    refresh_hz: f64,
    display_hz: f64,
    /// This scenario is paced (`INKU_BENCH_HZ`): when its clock started (moved on by the time
    /// GTK had between bursts) and when the last burst ended.
    paced: bool,
    pace_start: Option<std::time::Instant>,
    pace_away: Option<std::time::Instant>,
    /// The canvas size and layer count the content was last seeded for.
    seeded: Option<(i32, usize)>,
    /// `INKU_BENCH_IMAGE`: pictures opened so far (the next one to take), and the scenario's.
    image_no: usize,
    image: Option<String>,
    /// `Action::OpenZoom`: the drawings still to open, decoded ahead.
    opens: Vec<inku_doc::StackData>,
    window: gtk::ApplicationWindow,
    /// Frames stepped in this scenario (frame-counted scripts).
    frame_no: u64,
    /// Per finished scenario (see `RunResult`).
    results: Vec<RunResult>,
    /// A running effect preview (layer id, the layer's pixels when it began).
    effect: Option<(u64, (usize, usize, std::sync::Arc<Vec<u32>>))>,
    /// The preview being worked out on a worker thread, as the effect bar does it: the UI thread
    /// only pays for showing the result (timed as the scenario's input event).
    effect_job: Option<std::sync::mpsc::Receiver<EffectOut>>,
    /// The running effect's layer on the device (`InkCanvas::effect_gpu_input`), once its first
    /// preview asked (`None` inside: worked out on the pixels).
    effect_input: Option<Option<wgpu::Buffer>>,
    /// No preview starts before this (previews on the device are paced as the effect bar's).
    effect_next_at: Option<std::time::Instant>,
    /// This scenario runs uncapped (`INKU_BENCH_UNCAPPED`), and the frames it has stepped.
    burst: bool,
    vframe: u64,
    /// Uncapped: an effect result already waited for (outside the timed frames), to be shown.
    effect_ready: Option<EffectOut>,
    /// Previews started (`EffectPreview`).
    effect_no: u32,
    ui: Rc<Ui>,
    /// UI probe: the script step reached (each step runs once).
    ui_step: usize,
    /// `StrokeUnzoom`: the canvas drawn with the pen still down.
    held_pixels: Option<Vec<u8>>,
    monkey: evil::Monkey,
    /// Everything measured, as data (`results.tsv`), with the run's context in its meta.
    res: stats::Results,
    /// One line per scenario (`INKU_BENCH_BRIEF`), and the run's warnings.
    brief: String,
    warnings: Vec<String>,
    /// Finished runs per scenario name (repeats are numbered from 1).
    runs_done: std::collections::HashMap<&'static str, u32>,
}

/// Something failed (a screenshot, a file, a correctness check): the process exits 1.
static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The run finished (the watchdog stands down).
static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The scenario running now, for the watchdog's message.
static CURRENT: std::sync::Mutex<&'static str> = std::sync::Mutex::new("(starting)");
/// Milliseconds since `EPOCH` of the last frame tick and of the main loop's last heartbeat: the
/// watchdog tells "no frames while the app sits idle" (the compositor is not drawing the
/// window) from "the main thread is busy" (a big setup, a slow save).
static LAST_TICK_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HEARTBEAT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Milliseconds uncapped runs spent waiting for effect previews: not charged to the timeout
/// (it is the effects' time, not the frame loop's; a CPU blur of 4096 px takes 0.1 s, and
/// an effect scenario waits for one preview per frame). Each wait has its own limit instead.
static EFFECT_WAIT_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// One effect preview not finished after this long: the effect hung.
const EFFECT_HANG: std::time::Duration = std::time::Duration::from_secs(120);
static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
/// No frame for this long while the main loop is idle: nothing will ever come.
const NO_FRAMES_S: f64 = 5.0;

fn now_ms() -> u64 {
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Whether a benchmark check failed (main exits 1).
/// Whether this run paces its own frames (capped or uncapped): the display's pacing stays
/// GTK's (`inku_ui::pacing`).
pub fn paces_itself() -> bool {
    requested().is_some() && (env::uncapped() || env::cap_hz().is_some())
}

pub fn failed() -> bool {
    FAILED.load(std::sync::atomic::Ordering::Relaxed)
}

fn describe(label: &str, values: &[f32]) -> String {
    let Some(d) = stats::dist(values) else { return format!("  {label:<18} -\n") };
    format!("  {label:<18} avg {:7.2}  p50 {:7.2}  p95 {:7.2}  p99 {:7.2}  max {:7.2} ms  (n={})\n", d.avg, d.p50, d.p95, d.p99, d.max, d.n)
}

/// A distribution as result rows: `<name>_avg_ms`, `_p50_ms`, `_p95_ms`, `_p99_ms`, `_max_ms`, `_n`.
fn add_dist(res: &mut stats::Results, scenario: &str, run: u32, name: &str, values: &[f32]) {
    let Some(d) = stats::dist(values) else { return };
    for (stat, v) in [("avg", d.avg), ("p50", d.p50), ("p95", d.p95), ("p99", d.p99), ("max", d.max)] {
        res.add(scenario, run, &format!("{name}_{stat}_ms"), v as f64);
    }
    res.add(scenario, run, &format!("{name}_n"), d.n as f64);
}

impl Run {
    fn scenario(&self) -> Option<&'static Scenario> {
        self.scenarios.get(self.index).copied()
    }

    /// Records a failure: the process exits 1 and the reports say what failed.
    fn fail(&mut self, scenario: &str, run: u32, what: &str) {
        FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
        self.res.add(scenario, run, "failed", 1.0);
        self.res.add_meta("failure", format!("{scenario}: {what}"));
        let _ = writeln!(self.brief, "{scenario:<26} FAILED: {what}");
    }

    /// A warning about the run: top of the brief output, report and results.
    fn warn(&mut self, text: String) {
        let _ = writeln!(self.report, "  ! {text}");
        self.res.add_meta("warning", &text);
        self.warnings.push(text);
    }
}

/// Ends a run that has hung (a stuck GPU, a lost window) instead of blocking whoever started
/// it: after `INKU_BENCH_TIMEOUT` seconds (default: twice the plan plus a minute; 0 = never;
/// uncapped waits for effect previews not counted) it exits 3, leaving the results written so far.
fn watchdog(scenarios: &[&'static Scenario]) {
    let limit = match std::env::var("INKU_BENCH_TIMEOUT").ok().and_then(|v| v.trim().parse::<f64>().ok()) {
        Some(s) if s <= 0.0 => return,
        Some(s) => s,
        None => scenarios.iter().map(|s| estimate_s(s)).sum::<f64>() * 2.0 + 60.0,
    };
    LAST_TICK_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
    HEARTBEAT_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
    glib::timeout_add_local(std::time::Duration::from_millis(200), || {
        HEARTBEAT_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
        glib::ControlFlow::Continue
    });
    std::thread::spawn(move || {
        let start = std::time::Instant::now();
        let charged = || start.elapsed().as_secs_f64() - EFFECT_WAIT_MS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1000.0;
        while charged() < limit {
            if DONE.load(std::sync::atomic::Ordering::Relaxed) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(250));
            let now = now_ms();
            let idle = now.saturating_sub(HEARTBEAT_MS.load(std::sync::atomic::Ordering::Relaxed)) < 1000;
            let frameless = now.saturating_sub(LAST_TICK_MS.load(std::sync::atomic::Ordering::Relaxed)) as f64 / 1000.0;
            if idle && frameless > NO_FRAMES_S {
                let current = *CURRENT.lock().unwrap_or_else(|e| e.into_inner());
                eprintln!(
                    "inku bench: NO FRAMES for {frameless:.0} s in scenario {current} while the app was idle: the compositor is not drawing the window. \
                     The screens are off (DPMS; on KDE wake them with `kscreen-doctor --dpms on`), locked, or the window is minimised / on a hidden desktop. Results so far: {}",
                    tsv_path().display()
                );
                std::process::exit(4);
            }
        }
        let current = *CURRENT.lock().unwrap_or_else(|e| e.into_inner());
        eprintln!(
            "inku bench: TIMED OUT after {limit:.0} s in scenario {current} (INKU_BENCH_TIMEOUT); results so far: {}",
            tsv_path().display()
        );
        std::process::exit(3);
    });
}

/// Start the scripted run once the window is mapped; quits the application at the end.
pub fn start(app: &gtk::Application, window: &gtk::ApplicationWindow, canvas: &InkCanvas, scenarios: Vec<&'static Scenario>, ui: Ui) {
    let run = Rc::new(RefCell::new(Run {
        scenarios,
        index: 0,
        started: None,
        last_paint: None,
        samples: Samples::default(),
        report: String::new(),
        pen_down: false,
        stroke_t: 0.0,
        stroke_no: 0,
        selected: false,
        restore_preset: None,
        pending_input_ms: None,
        frame_begin: None,
        frame_begin_us: None,
        totals_before: inku_diag::perf::totals(),
        cpu_before: None,
        refresh_hz: 60.0,
        display_hz: 60.0,
        paced: false,
        pace_start: None,
        pace_away: None,
        seeded: None,
        image_no: 0,
        image: None,
        opens: Vec::new(),
        window: window.clone(),
        frame_no: 0,
        results: Vec::new(),
        effect: None,
        effect_job: None,
        effect_input: None,
        effect_next_at: None,
        burst: false,
        vframe: 0,
        effect_ready: None,
        effect_no: 0,
        ui: Rc::new(ui),
        ui_step: 0,
        held_pixels: None,
        monkey: Default::default(),
        res: stats::Results::default(),
        brief: String::new(),
        warnings: Vec::new(),
        runs_done: Default::default(),
    }));
    watchdog(&run.borrow().scenarios);
    // Keep the screens on while it runs: with them off (DPMS) the compositor draws no frames
    // and nothing can be measured. (Held until the process quits.)
    let _ = app.inhibit(Some(window), gtk::ApplicationInhibitFlags::IDLE, Some("inku benchmark running"));
    let (app, window, canvas) = (app.clone(), window.clone(), canvas.clone());
    canvas.bench_take_input();
    lock_input(&window); // (the second copy; see `lock_input`)
    if std::env::var("INKU_BENCH_VERIFY").is_ok_and(|v| v != "0") {
        crate::canvas::VERIFY_GPU_STROKES.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::var("INKU_BENCH_VERIFY_FRAMES").is_ok_and(|v| v != "0") {
        crate::canvas::VERIFY_FRAMES.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // Paced runs (`INKU_BENCH_HZ`): the same size on every screen. Fullscreen on a monitor of
    // exactly that size; else a window of it, on a monitor big enough (put there by going
    // fullscreen on it first: the desktop places a new window where it likes).
    let size = cap_hz().map(|_| {
        let (w, h) = bench_size();
        window.unmaximize();
        match bench_monitor(&WidgetExt::display(&window), (w, h)) {
            Some((m, true)) => window.fullscreen_on_monitor(&m),
            found => {
                if let Some((m, _)) = found {
                    window.fullscreen_on_monitor(&m);
                }
                let window = window.clone();
                glib::timeout_add_local_once(std::time::Duration::from_millis(400), move || {
                    window.unfullscreen();
                    // (Once it has left fullscreen: a size set before that is not kept.)
                    glib::timeout_add_local_once(std::time::Duration::from_millis(300), move || {
                        let scale = window.scale_factor().max(1);
                        window.set_default_size(w / scale, h / scale);
                    });
                });
            }
        }
        (w, h)
    });
    // Give the window a moment to reach its final size before measuring anything.
    let settle = if size.is_some() { 1800 } else { 600 };
    glib::timeout_add_local_once(std::time::Duration::from_millis(settle), move || {
        let Some(clock) = window.frame_clock() else {
            eprintln!("inku bench: the window has no frame clock");
            app.quit();
            return;
        };
        {
            let mut r = run.borrow_mut();
            r.display_hz = crate::app::refresh_hz(&window).unwrap_or(60.0);
            r.refresh_hz = r.display_hz;
            let hz = r.display_hz;
            let (meta, mut warnings) = context(&window, &canvas, hz);
            if let Some((w, h)) = size {
                let scale = window.scale_factor().max(1);
                let (ww, wh) = (window.width() * scale, window.height() * scale);
                if (ww, wh) != (w, h) {
                    warnings.push(format!("the window is {ww}x{wh} px, not the {w}x{h} asked (INKU_BENCH_SIZE): numbers only compare with runs at that size"));
                }
            }
            for (k, v) in meta {
                r.res.add_meta(k, v);
            }
            let names: Vec<&str> = r.scenarios.iter().map(|s| s.name).collect();
            r.res.add_meta("scenarios", names.join(","));
            let _ = writeln!(
                &mut r.report,
                "inku {} benchmark — {}\nrenderer {} (GSK_RENDERER={}), gtk {}.{}.{}, display {:.0} Hz, window {}x{}\ngpu: {}\nsettings: {}; frames: {}; input from the window: ignored",
                env!("CARGO_PKG_VERSION"),
                if cfg!(debug_assertions) { "debug build" } else { "release build" },
                renderer_name(window.upcast_ref()),
                std::env::var("GSK_RENDERER").unwrap_or_else(|_| "default".into()),
                gtk::major_version(),
                gtk::minor_version(),
                gtk::micro_version(),
                hz,
                canvas.width(),
                canvas.height(),
                inku_diag::perf::gpu_info(),
                if user_settings() { "yours (INKU_BENCH_SETTINGS=user)" } else { "defaults (yours ignored, nothing saved)" },
                if uncapped() {
                    "uncapped (INKU_BENCH_UNCAPPED=1: offscreen, never presented)".to_string()
                } else if let Some(hz) = cap_hz() {
                    format!("paced at {hz:.0} Hz (INKU_BENCH_HZ: offscreen, never presented; screenshots, UI and file I/O at the display refresh)")
                } else {
                    if inku_ui::pacing::free() {
                    "at the display refresh, paced by inku (GDK no-vsync)".to_string()
                } else {
                    "at the display refresh, paced by the compositor".to_string()
                }
                },
            );
            let cpus = r.res.meta("cpus_allowed").unwrap_or("?").to_string();
            let _ = writeln!(&mut r.report, "commit {}; cpus {cpus}", env!("INKU_GIT"));
            for w in warnings {
                r.warn(w);
            }
            r.begin(&canvas);
        }

        // Phase marks for the main thread's share of each frame.
        {
            let run = run.clone();
            clock.connect_before_paint(move |_| {
                let mut r = run.borrow_mut();
                r.frame_begin = Some(std::time::Instant::now());
                r.frame_begin_us = Some(glib::monotonic_time());
            });
        }
        // Paint side: frame intervals and the snapshot's CPU time.
        {
            let run = run.clone();
            let frames = canvas.frames();
            clock.connect_after_paint(move |clock| {
                let mut r = run.borrow_mut();
                if r.burst || r.paced {
                    return; // (uncapped or paced: the bursts record their own frames)
                }
                let Some(started) = r.started else { return };
                let now = match r.frame_begin_us {
                    Some(us) if inku_ui::pacing::free() => us,
                    _ => inku_ui::pacing::frame_time(clock),
                };
                if let Some(prev) = r.last_paint {
                    let ms = (now - prev) as f32 / 1000.0;
                    if (now - started) as f64 / 1e6 < WARMUP_S {
                        r.samples.warmup_worst_ms = r.samples.warmup_worst_ms.max(ms);
                    } else {
                        r.samples.frame_ms.push(ms);
                        let snapshot = frames.last_draw_ms() as f32;
                        r.samples.snapshot_ms.push(snapshot);
                        // (Not the wait for the next refresh: `inku_ui::pacing` ran first.)
                        let end = std::time::Instant::now();
                        let end = end.checked_sub(inku_ui::pacing::last_wait()).unwrap_or(end);
                        let mut rec = FrameRec { t: ((now - started) as f64 / 1e6) as f32, frame: ms, cpu: f32::NAN, before: f32::NAN, canvas: snapshot, after: f32::NAN, input: f32::NAN };
                        if let (Some(begin), Some((draw_start, draw_end))) = (r.frame_begin, frames.last_draw_span()) {
                            let ms = |d: std::time::Duration| d.as_secs_f32() * 1000.0;
                            rec.cpu = ms(end - begin);
                            r.samples.cpu_ms.push(rec.cpu);
                            // (Only frames that drew the canvas split around it.)
                            if draw_start >= begin {
                                rec.before = ms(draw_start - begin);
                                rec.after = ms(end - draw_end);
                                r.samples.before_ms.push(rec.before);
                                r.samples.after_ms.push(rec.after);
                            } else {
                                rec.canvas = f32::NAN; // (the canvas did not draw this frame)
                            }
                        }
                        if let Some(input) = r.pending_input_ms.take() {
                            rec.input = input;
                            r.samples.input_ms.push(input);
                        }
                        r.samples.frames.push(rec);
                        r.samples.counters.push(clock.frame_counter());
                    }
                }
                r.last_paint = Some(now);
            });
        }

        // Update side: the scripted input, once per frame.
        let (app2, window2) = (app.clone(), window.clone());
        canvas.add_tick_callback(move |canvas, clock| {
            LAST_TICK_MS.store(now_ms(), std::sync::atomic::Ordering::Relaxed);
            let now = inku_ui::pacing::frame_time(clock);
            let mut r = run.borrow_mut();
            let Some(sc) = r.scenario() else { return glib::ControlFlow::Break };
            if r.started.is_none() {
                let _ = inku_ui::pacing::take_discarded(&r.window); // (counted per scenario)
            }
            let started = *r.started.get_or_insert(now);
            let mut t = (now - started) as f64 / 1e6;
            if r.paced {
                t = r.paced_burst(canvas, sc);
                if t < sc.seconds * stretch() + WARMUP_S {
                    return glib::ControlFlow::Continue;
                }
            } else if r.burst {
                // Uncapped: frames back to back on a virtual clock, for up to `BURST` of wall
                // time, then GTK gets a turn.
                let burst = std::time::Instant::now();
                loop {
                    t = r.vframe as f64 / UNCAPPED_HZ;
                    if t >= sc.seconds * stretch() + WARMUP_S || burst.elapsed() >= BURST {
                        break;
                    }
                    r.vframe += 1;
                    // An effect preview being worked out is waited for here, untimed: at
                    // thousands of frames a second the script would otherwise outrun it.
                    if let Some(rx) = r.effect_job.take() {
                        let waited = std::time::Instant::now();
                        r.effect_ready = match rx.recv_timeout(EFFECT_HANG) {
                            Ok(out) => Some(out),
                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                eprintln!("inku bench: TIMED OUT: an effect preview in scenario {} took over {} s", sc.name, EFFECT_HANG.as_secs());
                                std::process::exit(3);
                            }
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => None,
                        };
                        EFFECT_WAIT_MS.fetch_add(waited.elapsed().as_millis() as u64, std::sync::atomic::Ordering::Relaxed);
                    }
                    let a = std::time::Instant::now();
                    r.step(canvas, sc, t);
                    let b = std::time::Instant::now();
                    canvas.bench_frame_offscreen();
                    let c = std::time::Instant::now();
                    let ms = |d: std::time::Duration| d.as_secs_f32() * 1000.0;
                    let input = r.pending_input_ms.take();
                    if t < WARMUP_S {
                        r.samples.warmup_worst_ms = r.samples.warmup_worst_ms.max(ms(c - a));
                        continue;
                    }
                    let s = &mut r.samples;
                    s.frame_ms.push(ms(c - a));
                    s.cpu_ms.push(ms(c - a));
                    s.before_ms.push(ms(b - a));
                    s.snapshot_ms.push(ms(c - b));
                    s.input_ms.extend(input);
                    s.frames.push(FrameRec { t: t as f32, frame: ms(c - a), cpu: ms(c - a), before: ms(b - a), canvas: ms(c - b), after: f32::NAN, input: input.unwrap_or(f32::NAN) });
                }
                if t < sc.seconds * stretch() + WARMUP_S {
                    canvas.queue_draw(); // (a progress frame)
                    return glib::ControlFlow::Continue;
                }
            }
            if t >= sc.seconds * stretch() + WARMUP_S {
                r.finish_scenario(canvas, clock);
                r.index += 1;
                r.started = None;
                r.last_paint = None;
                if r.scenario().is_none() {
                    r.summarise();
                    DONE.store(true, std::sync::atomic::Ordering::Relaxed);
                    let written = r.write_files();
                    let report = std::mem::take(&mut r.report);
                    if env_on("INKU_BENCH_BRIEF") {
                        let mut out = String::new();
                        for w in &r.warnings {
                            let _ = writeln!(out, "! {w}");
                        }
                        out.push_str(&r.brief);
                        print!("{out}");
                    } else {
                        println!("{report}");
                    }
                    drop(r);
                    match written {
                        Ok((report, tsv)) => eprintln!("inku bench: report {} ; results {}", report.display(), tsv.display()),
                        Err(e) => {
                            FAILED.store(true, std::sync::atomic::Ordering::Relaxed);
                            eprintln!("inku bench: could not write the results: {e}");
                        }
                    }
                    window2.set_visible(false);
                    app2.quit();
                    return glib::ControlFlow::Break;
                }
                // (Written after every scenario too: a crash or a hang leaves what was measured.)
                let _ = r.write_files();
                r.begin(canvas);
                canvas.queue_draw();
                return glib::ControlFlow::Continue;
            }
            if !r.burst && !r.paced {
                r.step(canvas, sc, t);
            }
            glib::ControlFlow::Continue
        });
    });
}
