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
//!   INKU_BENCH_COMPARE=[base,]new            (compare result dirs, no window; see bench_stats.rs)
//! An unknown scenario name exits 2 with a suggestion (never a silent normal start).
//!
//! Groups: `quick`, `full`, `io` (file save/open), `fx` (one effect's preview per scenario;
//! `INKU_FX_CPU=1` runs the effects on the CPU, for a before/after), `shots` (canvas pixels to `INKU_BENCH_SHOTS`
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
//! format in bench_stats.rs), `shots/`, and with `INKU_BENCH_FRAMES=1` `frames/<scenario>.tsv`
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
//!     (what actually reached the screen).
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

use crate::bench_stats as stats;
use crate::canvas::InkCanvas;
use crate::tool::Tool;
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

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

/// `INKU_BENCH_UNCAPPED=1`: frames are rendered back to back, never presented (see the header).
fn uncapped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKU_BENCH_UNCAPPED").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0"))
}

/// While a benchmark runs, the window ignores the person at the computer: pointer, pen, touch,
/// scroll and keyboard input never reach a widget (the scripted run drives the canvas and the
/// panels directly, not through events). Closing the window (the compositor's close) still quits.
///
/// A capture-phase controller on the window sees every event before any widget inside it. Other
/// controllers on the window itself may run before or after it, so this is installed both
/// before the window gets any (right after it is made) and after it has all of them.
pub fn lock_input(window: &impl IsA<gtk::Widget>) {
    use gdk::EventType as E;
    let block = gtk::EventControllerLegacy::new();
    block.set_propagation_phase(gtk::PropagationPhase::Capture);
    block.connect_event(|_, ev| match ev.event_type() {
        E::ButtonPress
        | E::ButtonRelease
        | E::MotionNotify
        | E::Scroll
        | E::KeyPress
        | E::KeyRelease
        | E::TouchBegin
        | E::TouchUpdate
        | E::TouchEnd
        | E::TouchCancel
        | E::TouchpadSwipe
        | E::TouchpadPinch
        | E::TouchpadHold
        | E::PadButtonPress
        | E::PadButtonRelease
        | E::PadRing
        | E::PadStrip
        | E::PadGroupMode
        | E::ProximityIn
        | E::ProximityOut => glib::Propagation::Stop,
        _ => glib::Propagation::Proceed,
    });
    window.add_controller(block);
}

/// Whether the run keeps the user's settings (`INKU_BENCH_SETTINGS=user`); otherwise defaults.
pub fn user_settings() -> bool {
    std::env::var("INKU_BENCH_SETTINGS").is_ok_and(|v| v.trim() == "user")
}

#[derive(Clone, Copy)]
enum Action {
    /// Redraw every frame without changing anything (the floor of what a frame costs).
    Static,
    /// Move the cursor around (nothing else changes).
    Hover,
    /// Pan in a circle.
    Pan,
    /// Zoom in and out around the middle (crosses every mip level).
    Zoom,
    /// Sweep the zoom through every mip level and back, in absolute terms whatever the canvas
    /// size (device scale 1.5 down to 1/24: past the coarsest level), while drifting sideways.
    /// (Starts from a fresh drawing: no level is cached yet.)
    ZoomLevels,
    /// `ZoomLevels` over a drawing whose every layer is painted edge to edge first: every tile
    /// exists, so its size in video memory is known (to put it just under or over the GPU
    /// canvas's full-residency budget. On a 16 GB card (6.5 GiB budget, 577 KiB per resident
    /// tile) 12288 px x 5 layers, 11520 tiles, is ~98% of it; 6 layers ~117%).
    ZoomLevelsFull,
    /// `ZoomLevels` again over the drawing the previous scenario left (not a fresh one): the
    /// steady state, every level visited once already.
    ZoomLevelsWarm,
    /// Fast wheel zooming in and out off-centre, through the real glide: the view moves freely
    /// (unsnapped), the canvas's outline is antialiased on the move, the living background dims
    /// and brightens. True: stop mid-glide and save a screenshot (edges, corners) like `Shot`.
    Wheel(bool),
    /// Draw strokes of `size` px with `tool`.
    Stroke(Tool, f64),
    /// One stroke of `size` px held down for the whole scenario, let go at the very end: the
    /// steady per-frame cost of a long stroke, and one big release.
    StrokeLong(Tool, f64),
    /// `Stroke` with the view on the canvas's left edge: the strokes cross it, painting the
    /// border tiles (whose clamped gutters the GPU stroke path leaves to the readback).
    StrokeEdge(Tool, f64),
    /// The whole canvas selected, holding still: the marching ants (the shader-drawn selection
    /// overlay, a shared image of its own every frame) over a static canvas.
    Ants,
    /// Hold still in this orientation (degrees, mirror x, mirror y) and save a screenshot of the
    /// canvas at the end (to `INKU_BENCH_SHOTS`, a directory), to compare renderers pixel by pixel.
    Shot(f64, bool, bool),
    /// Pan with the window fullscreen (a big view: many tiles of many layers in sight).
    PanFullscreen,
    /// Drag a transform of the active layer around in a circle (true: of a big lasso selection,
    /// its glint and marching ants carried along).
    Transform(bool),
    /// Roll the view continuously (free angles, not quarter turns) while panning a little.
    Roll,
    /// Paint a fixed set of strokes of this size, one sample batch per frame (so the result does
    /// not depend on the frame rate), then save a screenshot like `Shot`.
    StrokeShot(f64),
    /// Change a whole layer (invert it), then undo and redo it, over and over: what every tile
    /// of a big view refreshing at once costs (one step every 0.4 s).
    BigEdit,
    /// A layer effect (gravity) previewed and re-previewed with changing settings, then kept,
    /// while the view wheel-zooms out and in and pans: every tile refreshes while levels change.
    EffectZoom,
    /// An effect preview shown at "fit", changed while zoomed in close, then the view jumps
    /// back out to "fit", over and over (pictures cached per level go out of date).
    EffectLevels,
    /// One effect previewed over and over at "fit" on the whole 4096 px layer, a new preview as
    /// soon as the last is shown (a slider being dragged): what the effect itself costs on its
    /// worker ("effect compute") and what showing it costs the UI thread.
    /// (With these settings over the defaults.)
    EffectPreview(crate::effects::EffectKind, &'static [(&'static str, crate::effects::Value)]),
    /// UI probe: open and close the layer panel (and a row's right-click menu) in the ways a
    /// user does, screenshotting the whole monitor after each step (see the header).
    LayerMenu,
    /// Save and open a synthetic drawing of `canvas` px and `layers` layers through the real file
    /// code (temporary file), timing each step and its peak memory.
    FileIo,
}

pub struct Scenario {
    name: &'static str,
    canvas: i32,
    layers: usize,
    seconds: f64,
    zoom_rel: f64,
    action: Action,
}

const SCENARIOS: &[Scenario] = &[
    Scenario { name: "static", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Static },
    Scenario { name: "hover", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Hover },
    Scenario { name: "pan", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 2.5, action: Action::Pan },
    Scenario { name: "zoom", canvas: 4096, layers: 2, seconds: 4.0, zoom_rel: 1.0, action: Action::Zoom },
    Scenario { name: "zoom-levels", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "zoom-levels-hard", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "wheel", canvas: 4096, layers: 2, seconds: 4.0, zoom_rel: 0.8, action: Action::Wheel(false) },
    Scenario { name: "stroke-small", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 12.0) },
    Scenario { name: "stroke-large", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 320.0) },
    Scenario { name: "stroke-far", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.45, action: Action::Stroke(Tool::Pen, 140.0) },
    Scenario { name: "stroke-far-hard", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.45, action: Action::Stroke(Tool::Pen, 140.0) },
    Scenario { name: "stroke-zoomed", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 4.0, action: Action::Stroke(Tool::Pen, 60.0) },
    Scenario { name: "eraser-large", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Eraser, 400.0) },
    Scenario { name: "blend", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Blend, 160.0) },
    Scenario { name: "blend-soften", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Blend, 160.0) },
    Scenario { name: "stroke-long", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::StrokeLong(Tool::Pen, 320.0) },
    Scenario { name: "stroke-edge", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::StrokeEdge(Tool::Pen, 320.0) },
    Scenario { name: "ants", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Ants },
    Scenario { name: "fullscreen-6", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 2.6, action: Action::PanFullscreen },
    Scenario { name: "transform", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Transform(false) },
    Scenario { name: "transform-lasso", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Transform(true) },
    Scenario { name: "roll", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.4, action: Action::Roll },
    Scenario { name: "shot-wheel", canvas: 4096, layers: 2, seconds: 1.03, zoom_rel: 0.8, action: Action::Wheel(true) },
    Scenario { name: "shot-roll", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 2.4, action: Action::Shot(33.0, false, false) },
    Scenario { name: "shot-roll-far", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.6, action: Action::Shot(-71.0, true, false) },
    Scenario { name: "effect-zoom", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 6.0, action: Action::EffectZoom },
    Scenario { name: "effect-levels", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::EffectLevels },
    Scenario { name: "huge-effect-zoom", canvas: 16384, layers: 2, seconds: 8.0, zoom_rel: 1.0, action: Action::EffectZoom },
    Scenario { name: "ui-layer-menu", canvas: 4096, layers: 4, seconds: 9.0, zoom_rel: 1.0, action: Action::LayerMenu },
    Scenario { name: "file-io", canvas: 4096, layers: 6, seconds: 2.0, zoom_rel: 1.0, action: Action::FileIo },
    Scenario { name: "file-io-huge", canvas: 16384, layers: 3, seconds: 2.5, zoom_rel: 1.0, action: Action::FileIo },
    Scenario { name: "shot-strokes-far", canvas: 4096, layers: 2, seconds: 1.6, zoom_rel: 0.45, action: Action::StrokeShot(140.0) },
    Scenario { name: "shot-strokes-near", canvas: 4096, layers: 2, seconds: 1.6, zoom_rel: 3.0, action: Action::StrokeShot(40.0) },
    Scenario { name: "shot-strokes-far-hard", canvas: 4096, layers: 2, seconds: 1.6, zoom_rel: 0.45, action: Action::StrokeShot(140.0) },
    Scenario { name: "shot-far-hard", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.31, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-fit", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 1.0, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-close", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 7.3, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-far", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.31, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-mirror", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 2.2, action: Action::Shot(0.0, true, false) },
    Scenario { name: "shot-turn90", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 1.7, action: Action::Shot(90.0, false, false) },
    Scenario { name: "shot-turn270-flip", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 3.1, action: Action::Shot(270.0, false, true) },
    Scenario { name: "shot-turn180-both", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.7, action: Action::Shot(180.0, true, true) },
    Scenario { name: "huge-static", canvas: 16384, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Static },
    Scenario { name: "huge-zoom", canvas: 16384, layers: 2, seconds: 5.0, zoom_rel: 1.0, action: Action::Zoom },
    Scenario { name: "huge-zoom-levels", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "huge-zoom-levels-warm", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevelsWarm },
    Scenario { name: "huge-zoom-levels-hard", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "huge-zoom-levels-hard-warm", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevelsWarm },
    Scenario { name: "huge6-zoom-levels", canvas: 16384, layers: 6, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "budget-zoom-levels", canvas: 12288, layers: 5, seconds: 8.0, zoom_rel: 1.0, action: Action::ZoomLevelsFull },
    Scenario { name: "over-budget-zoom-levels", canvas: 12288, layers: 6, seconds: 8.0, zoom_rel: 1.0, action: Action::ZoomLevelsFull },
    Scenario { name: "huge-pan", canvas: 16384, layers: 2, seconds: 3.0, zoom_rel: 3.0, action: Action::Pan },
    Scenario { name: "huge6-static", canvas: 16384, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Static },
    Scenario { name: "huge6-zoom", canvas: 16384, layers: 6, seconds: 4.0, zoom_rel: 1.0, action: Action::Zoom },
    Scenario { name: "huge6-stroke", canvas: 16384, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 900.0) },
    Scenario { name: "big-edit", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::BigEdit },
    Scenario { name: "huge6-big-edit", canvas: 16384, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::BigEdit },
    Scenario { name: "huge-stroke", canvas: 16384, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 900.0) },
    Scenario { name: "fx-blur", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[]) },
    Scenario { name: "fx-sharpen", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Sharpen, &[]) },
    Scenario { name: "fx-glow", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Glow, &[]) },
    Scenario { name: "fx-emboss", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Emboss, &[]) },
    Scenario { name: "fx-gradient-map", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::GradientMap, &[]) },
    Scenario { name: "fx-vignette", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Vignette, &[]) },
    Scenario { name: "fx-palette", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Palette, &[]) },
    Scenario { name: "fx-noise", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Noise, &[]) },
    Scenario { name: "fx-motion", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(3)), ("angle", Value::Num(33.0))]) },
    Scenario { name: "fx-bokeh", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(4))]) },
    Scenario { name: "fx-zoom", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(5))]) },
    Scenario { name: "fx-spin", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(6))]) },
    Scenario { name: "fx-rgb-shift", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::RgbShift, &[]) },
    Scenario { name: "fx-normal-map", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::NormalMap, &[("smooth", Value::Num(4.0))]) },
    Scenario { name: "fx-line-art", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::LineArt, &[]) },
    Scenario { name: "fx-line-art-dog", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::LineArt, &[("method", Value::Index(1))]) },
    Scenario { name: "fx-erosion", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Erosion, &[("radius", Value::Num(8.0))]) },
    Scenario { name: "fx-gravity", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Gravity, &[("direction", Value::Num(67.0))]) },
    Scenario { name: "fx-dither-bayer", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Dither, &[("method", Value::Index(8)), ("palette", Value::Index(4))]) },
    Scenario { name: "fx-pixel-sort", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::PixelSort, &[("direction", Value::Num(33.0))]) },
    Scenario { name: "fx-distort", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Distort, &[]) },
    Scenario { name: "fx-ascii", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Ascii, &[("edges", Value::Index(1))]) },
];

use crate::effects::{EffectKind, Value};

impl Scenario {
    fn is_shot(&self) -> bool {
        matches!(self.action, Action::Shot(..) | Action::StrokeShot(..) | Action::Wheel(true))
    }
    fn is_ui(&self) -> bool {
        matches!(self.action, Action::LayerMenu)
    }
    fn is_fx(&self) -> bool {
        matches!(self.action, Action::EffectPreview(..))
    }
    /// Can run uncapped: not a screenshot, UI probe or file test (those need real frames).
    fn can_burst(&self) -> bool {
        !self.is_shot() && !self.is_ui() && !matches!(self.action, Action::FileIo)
    }
}

/// What the UI probes can do to the app's widgets outside the canvas (given by main.rs).
pub struct Ui {
    /// Open the layer panel as a click on its dock button does.
    pub open_layers: Box<dyn Fn()>,
    /// Open layer row `n`'s right-click menu (0 = top row); false when there is no such row.
    pub open_layer_menu: Box<dyn Fn(usize) -> bool>,
    /// Close the layer panel the way the pointer leaving it does (its own popdown).
    pub close_layers: Box<dyn Fn()>,
    /// Close every dock panel (Escape / a click outside).
    pub dismiss: Box<dyn Fn()>,
}

/// The scenarios of a group name, or None when it is not one.
fn group(name: &str) -> Option<Vec<&'static Scenario>> {
    let all = SCENARIOS.iter();
    Some(match name {
        "full" | "1" | "all" => all.filter(|s| !s.is_shot() && !s.is_ui()).collect(),
        "quick" => all.filter(|s| s.canvas <= 4096 && !s.is_shot() && !s.is_ui() && !s.is_fx()).collect(),
        "fx" => all.filter(|s| s.is_fx()).collect(),
        "io" => all.filter(|s| matches!(s.action, Action::FileIo)).collect(),
        "shots" => all.filter(|s| matches!(s.action, Action::Shot(..) | Action::StrokeShot(..))).collect(),
        "ui" => all.filter(|s| s.is_ui()).collect(),
        _ => return None,
    })
}

const GROUPS: &str = "quick (<= 4096 px, no shots/ui/fx), full (all but shots/ui), io, shots, ui, fx (effect previews)";

/// `INKU_BENCH`'s scenarios: comma-separated groups, names and `prefix*` patterns, in order,
/// each scenario once. An unknown word is an error (exit 2), never a silent normal start.
fn resolve(spec: &str) -> Result<Vec<&'static Scenario>, String> {
    let mut picked: Vec<&'static Scenario> = Vec::new();
    let mut unknown = Vec::new();
    for word in spec.split(',').map(str::trim).filter(|w| !w.is_empty()) {
        let found: Vec<&'static Scenario> = if let Some(g) = group(word) {
            g
        } else if let Some(prefix) = word.strip_suffix('*') {
            SCENARIOS.iter().filter(|s| s.name.starts_with(prefix)).collect()
        } else {
            SCENARIOS.iter().filter(|s| s.name == word).collect()
        };
        if found.is_empty() {
            unknown.push(word);
        }
        for s in found {
            if !picked.iter().any(|p| std::ptr::eq(*p, s)) {
                picked.push(s);
            }
        }
    }
    if !unknown.is_empty() {
        let near: Vec<&str> = unknown
            .iter()
            .flat_map(|u| SCENARIOS.iter().filter(move |s| s.name.contains(u) || edit_distance(u, s.name) <= 2).map(|s| s.name))
            .take(8)
            .collect();
        return Err(format!(
            "unknown scenario or group: {}{}\n(`INKU_BENCH=list` lists them; groups: {GROUPS})",
            unknown.join(", "),
            if near.is_empty() { String::new() } else { format!("; did you mean {}?", near.join(", ")) }
        ));
    }
    if picked.is_empty() {
        return Err("INKU_BENCH names no scenario".into());
    }
    Ok(picked)
}

/// Levenshtein distance (for "did you mean").
fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + (ca != *cb) as usize).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Rough wall time of a scenario, setup included (seconds): for the plan and the watchdog.
fn estimate_s(s: &Scenario) -> f64 {
    let px = (s.canvas as f64 / 4096.0).powi(2) * s.layers as f64 / 2.0;
    let io = if matches!(s.action, Action::FileIo) { 4.0 * px } else { 0.0 };
    s.seconds * stretch() + WARMUP_S + 0.6 + 0.4 * px + io
}

/// The scenarios asked for by `INKU_BENCH`, if any.
pub fn requested() -> Option<Vec<&'static Scenario>> {
    let spec = std::env::var("INKU_BENCH").ok()?;
    let spec = spec.trim();
    if spec.is_empty() || spec == "0" {
        return None;
    }
    if spec == "list" {
        println!("groups: {GROUPS}\nscenarios (name, canvas, layers, seconds, zoom, what it does):");
        for s in SCENARIOS {
            println!("  {:<26} {:>5} px, {} layers, {:>4.1} s, zoom x{:<4}  {:?}", s.name, s.canvas, s.layers, s.seconds, s.zoom_rel, ActionName(s.action));
        }
        std::process::exit(0);
    }
    let picked = match resolve(spec) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("inku bench: {e}");
            std::process::exit(2);
        }
    };
    // INKU_BENCH_REPEAT=N: the whole list N times over (interleaved, so a slow patch of the
    // machine hits every scenario alike); the report ends with each scenario's median.
    let repeat = std::env::var("INKU_BENCH_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 20);
    let picked: Vec<&Scenario> = (0..repeat).flat_map(|_| picked.iter().copied()).collect();
    if env_on("INKU_BENCH_PLAN") {
        let total: f64 = picked.iter().map(|s| estimate_s(s)).sum();
        println!("{} scenario runs, about {:.0} s (x{repeat} repeat):", picked.len(), total);
        for s in picked.iter().take(picked.len() / repeat) {
            println!("  {:<26} ~{:>4.0} s  {:?}", s.name, estimate_s(s), ActionName(s.action));
        }
        std::process::exit(0);
    }
    Some(picked)
}

/// A flag variable that is set, not empty and not "0".
fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

#[derive(Default)]
struct Samples {
    frame_ms: Vec<f32>,
    snapshot_ms: Vec<f32>,
    input_ms: Vec<f32>,
    release_ms: Vec<f32>,
    /// Worker time of each effect preview (the effect alone, not showing it).
    effect_ms: Vec<f32>,
    presented_ms: Vec<f32>,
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
    stroke_t: f64,
    stroke_no: u32,
    pending_input_ms: Option<f32>,
    /// Wall-clock mark of the frame being processed: before-paint.
    frame_begin: Option<std::time::Instant>,
    totals_before: crate::perf::Totals,
    refresh_hz: f64,
    /// The canvas size and layer count the content was last seeded for.
    seeded: Option<(i32, usize)>,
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
static EPOCH: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
/// No frame for this long while the main loop is idle: nothing will ever come.
const NO_FRAMES_S: f64 = 5.0;

fn now_ms() -> u64 {
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// Whether a benchmark check failed (main exits 1).
pub fn failed() -> bool {
    FAILED.load(std::sync::atomic::Ordering::Relaxed)
}

/// An effect's pixels, the tiles they give the layer (see `doc::PreviewBase::prepare`), and
/// the worker's time for the effect itself (ms).
type EffectOut = (Vec<u32>, Option<crate::doc::PreparedPixels>, f32);

/// Works out an effect on a worker thread, as the effect bar does (`effects_ui::run_preview`).
fn start_effect(
    kind: crate::effects::EffectKind,
    p: crate::effects::Params,
    w: usize,
    h: usize,
    px: std::sync::Arc<Vec<u32>>,
    base: Option<std::sync::Arc<crate::doc::PreviewBase>>,
) -> std::sync::mpsc::Receiver<EffectOut> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let started = std::time::Instant::now();
        let out = kind.run(&p, w, h, crate::effects::pooled_copy(&px));
        let effect_ms = started.elapsed().as_secs_f32() * 1000.0;
        let prepared = base.and_then(|b| b.prepare(&out));
        let _ = tx.send((out, prepared, effect_ms));
    });
    rx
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

/// Draw a few big strokes on every layer (layer 0 is the white paper a new canvas starts
/// with), so the scenarios have real, partly transparent content to show and mix.
fn seed_content(canvas: &InkCanvas, layers: usize) {
    while canvas.layers().len() < layers {
        canvas.add_layer();
    }
    let (w, h) = (canvas.width() as f64, canvas.height() as f64);
    for layer in 0..layers {
        canvas.select_layer(layer);
        canvas.set_color([(220, 80, 60), (60, 120, 220), (80, 200, 120)][layer % 3]);
        canvas.bench_tool(Tool::Pen, 220.0);
        for k in 0..3 {
            let y = h * (0.25 + 0.25 * k as f64) + layer as f64 * 30.0;
            canvas.bench_press(w * 0.1, y, 0.8);
            let samples: Vec<_> = (0..=40)
                .map(|i| {
                    let x = w * (0.1 + 0.8 * i as f64 / 40.0);
                    (x, y + (i as f64 * 0.4 + layer as f64).sin() * h * 0.08, Some(0.4 + 0.5 * (i as f64 * 0.3).sin().abs()))
                })
                .collect();
            canvas.bench_motion(&samples);
            canvas.bench_release();
        }
    }
    canvas.set_color((30, 30, 30));
}

impl Run {
    fn scenario(&self) -> Option<&'static Scenario> {
        self.scenarios.get(self.index).copied()
    }

    fn begin(&mut self, canvas: &InkCanvas) {
        let Some(sc) = self.scenario() else { return };
        *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = sc.name;
        if matches!(sc.action, Action::FileIo) {
            let (text, rows, failure) = file_io(canvas, sc.canvas, sc.layers);
            let _ = writeln!(self.report, "\n[{}] {}x{} px, {} layers, save + open\n{text}", sc.name, sc.canvas, sc.canvas, sc.layers);
            // (Numbered like the frame rows `finish_scenario` adds for this run.)
            let run = self.runs_done.get(sc.name).copied().unwrap_or(0) + 1;
            for (metric, v) in rows {
                self.res.add(sc.name, run, metric, v);
            }
            let line: Vec<String> = text.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect();
            let _ = writeln!(self.brief, "{:<26} {}", sc.name, line.join("; "));
            if let Some(e) = failure {
                self.fail(sc.name, run, &e);
            }
            self.seeded = None; // (the canvas holds the synthetic drawing now)
        }
        // (The effect scenarios need a layer with both paint and empty pixels: an earlier
        // scenario may have kept an effect that left none, so they always start from fresh content.)
        let fresh = matches!(sc.action, Action::EffectZoom | Action::EffectLevels | Action::EffectPreview(..) | Action::ZoomLevels | Action::ZoomLevelsFull);
        let need_new = fresh || self.seeded != Some((sc.canvas, sc.layers));
        if need_new {
            self.seeded = Some((sc.canvas, sc.layers));
            canvas.new_blank(sc.canvas, sc.canvas, false);
            canvas.bench_view(1.0, 0.5, 0.5);
            if matches!(sc.action, Action::ZoomLevelsFull) {
                while canvas.layers().len() < sc.layers {
                    canvas.add_layer();
                }
                canvas.bench_fill_layers();
            }
            seed_content(canvas, sc.layers);
            if matches!(sc.action, Action::ZoomLevelsFull) {
                self.seeded = None; // (not the usual drawing: the next scenario starts afresh)
            }
        }
        let shot = matches!(sc.action, Action::Shot(..) | Action::StrokeShot(..));
        self.frame_no = 0;
        self.ui_step = 0;
        crate::canvas::FROZEN_CLOCK.store(shot, std::sync::atomic::Ordering::Relaxed);
        match sc.action {
            // (Off-centre, so mirroring and turning really move the picture.)
            Action::Shot(angle, fx, fy) => {
                canvas.bench_orient(angle, fx, fy);
                canvas.bench_view(sc.zoom_rel, 0.37, 0.43);
            }
            Action::StrokeEdge(..) => {
                canvas.bench_orient(0.0, false, false);
                canvas.bench_view(sc.zoom_rel, 0.02, 0.5);
            }
            _ => {
                canvas.bench_orient(0.0, false, false);
                canvas.bench_view(sc.zoom_rel, 0.5, 0.5);
            }
        }
        // (A selection blocks the GPU stroke path: only `Ants` has one.)
        if matches!(sc.action, Action::Ants) {
            canvas.select_all();
            self.selected = true;
        } else if matches!(sc.action, Action::Transform(true)) {
            canvas.bench_select_blob();
            self.selected = true;
        } else if self.selected {
            canvas.deselect();
            self.selected = false;
        }
        if let Action::StrokeShot(size) = sc.action {
            canvas.bench_tool(Tool::Pen, size);
            canvas.set_color((240, 170, 30));
        } else if let Action::Stroke(tool, size) | Action::StrokeLong(tool, size) | Action::StrokeEdge(tool, size) = sc.action {
            canvas.bench_tool(tool, size);
            if tool == Tool::Blend {
                // Scenarios named "blend-soften..." soften; the others smear.
                use crate::brush::preset::SmudgeKind;
                canvas.bench_blend_kind(if sc.name.starts_with("blend-soften") { SmudgeKind::Soften } else { SmudgeKind::Smear });
            }
        } else {
            canvas.bench_tool(Tool::Pen, 24.0);
        }
        // Scenarios named "...-hard..." show zoomed-out pictures with hard (centre-sample) mips.
        canvas.bench_filter(!sc.name.contains("-hard"));
        if matches!(sc.action, Action::PanFullscreen) {
            self.window.fullscreen();
        } else if self.window.is_fullscreen() {
            self.window.unfullscreen();
        }
        if matches!(sc.action, Action::Transform(_)) {
            canvas.begin_transform();
        }
        self.samples = Samples::default();
        self.burst = uncapped() && sc.can_burst();
        self.vframe = 0;
        self.pen_down = false;
        self.stroke_t = 0.0;
        self.pending_input_ms = None;
        self.totals_before = crate::perf::totals();
    }

    /// Advance the scripted action to time `t` seconds into the scenario.
    fn step(&mut self, canvas: &InkCanvas, sc: &Scenario, t: f64) {
        if self.samples.steps.is_multiple_of(16)
            && let Some(now) = crate::perf::process_vram_bytes() {
                self.samples.vram_peak = Some(self.samples.vram_peak.unwrap_or(0).max(now));
            }
        self.samples.steps += 1;
        let (w, h) = (canvas.width() as f64, canvas.height() as f64);
        let (cx, cy) = (w * 0.5, h * 0.5);
        match sc.action {
            Action::Static | Action::Shot(..) | Action::FileIo | Action::Ants => canvas.queue_draw(),
            Action::LayerMenu => {
                canvas.queue_draw();
                // (time, what to do, label of the screenshot taken just before the next step)
                const SCRIPT: &[(f64, &str)] = &[
                    (0.3, "open"),
                    (1.2, "shot:1-open"),
                    (1.6, "row-menu"),
                    (2.5, "shot:2-row-menu"),
                    (2.9, "close"),
                    (3.6, "open"),
                    (4.5, "shot:3-reopened-after-close-with-menu"),
                    (4.9, "dismiss"),
                    (5.4, "open"),
                    (6.3, "shot:4-reopened-after-dismiss"),
                    (6.6, "close"),
                    (7.0, "open"),
                    (7.9, "shot:5-reopened-again"),
                    (8.3, "dismiss"),
                ];
                while let Some(&(at, what)) = SCRIPT.get(self.ui_step) {
                    if t < at {
                        break;
                    }
                    self.ui_step += 1;
                    let ui = self.ui.clone();
                    match what {
                        "open" => (ui.open_layers)(),
                        "row-menu" => {
                            if !(ui.open_layer_menu)(0) {
                                let _ = writeln!(self.report, "  (no layer row to open a menu on)");
                            }
                        }
                        "close" => (ui.close_layers)(),
                        "dismiss" => (ui.dismiss)(),
                        shot => {
                            let label = shot.trim_start_matches("shot:");
                            let line = match screen_shot(&format!("{}-{label}", sc.name)) {
                                Ok(path) => format!("  {label}: {}", path.display()),
                                Err(e) => {
                                    let run = self.runs_done.get(sc.name).copied().unwrap_or(0) + 1;
                                    self.fail(sc.name, run, &format!("screenshot {label}: {e}"));
                                    format!("  {label}: screenshot failed: {e}")
                                }
                            };
                            let _ = writeln!(self.brief, "{:<26} {}", sc.name, line.trim());
                            let _ = writeln!(self.report, "{line}");
                        }
                    }
                }
            }
            Action::PanFullscreen => {
                let a = t * 1.6;
                canvas.bench_view(sc.zoom_rel, 0.5 + 0.18 * a.cos(), 0.5 + 0.18 * a.sin());
            }
            Action::Transform(_) => {
                // Grab the middle of the box and carry it round a circle (one drag per second).
                let a = t * 2.0;
                let (x, y) = (cx + a.cos() * w * 0.15, cy + a.sin() * h * 0.15);
                if t % 1.0 < 0.9 {
                    if !self.pen_down {
                        canvas.bench_press(x, y, 1.0);
                        self.pen_down = true;
                    } else {
                        let us = canvas.bench_motion(&[(x, y, Some(1.0))]);
                        self.pending_input_ms = Some(us as f32 / 1000.0);
                    }
                } else if self.pen_down {
                    let us = canvas.bench_release();
                    self.samples.release_ms.push(us as f32 / 1000.0);
                    self.pen_down = false;
                }
            }
            Action::StrokeShot(_) => {
                // 4 strokes of 48 frames (3 samples each), then nothing: counted in frames.
                let k = self.frame_no;
                self.frame_no += 1;
                let (stroke, at) = (k / 56, k % 56);
                if stroke < 4 && at < 48 {
                    let path = |u: f64| {
                        let a = stroke as f64 * 1.3;
                        (cx + (u * 3.0 + a).sin() * w * 0.3, cy + (u * 2.0 + a * 0.7).cos() * h * 0.3, 0.3 + 0.6 * (u * 4.0).sin().abs())
                    };
                    if at == 0 {
                        let (x, y, p) = path(0.0);
                        canvas.bench_press(x, y, p);
                        self.pen_down = true;
                    } else {
                        let samples: Vec<_> = (1..=3)
                            .map(|i| {
                                let (x, y, p) = path((at as f64 - 1.0 + i as f64 / 3.0) / 48.0);
                                (x, y, Some(p))
                            })
                            .collect();
                        canvas.bench_motion(&samples);
                    }
                } else if self.pen_down {
                    canvas.bench_release();
                    self.pen_down = false;
                } else {
                    canvas.queue_draw();
                }
            }
            Action::BigEdit => {
                // Step k: invert, undo, redo, undo, redo...
                let k = (t / 0.4) as u64;
                if k != self.frame_no {
                    self.frame_no = k;
                    match k % 4 {
                        0 => canvas.invert_layer(0),
                        1 | 3 => canvas.undo(),
                        _ => canvas.redo(),
                    }
                } else {
                    canvas.queue_draw();
                }
            }
            Action::EffectPreview(kind, settings) => {
                if self.frame_no == 0 {
                    self.frame_no = 1;
                    self.effect_no = 0;
                    self.effect = self.begin_effect_on_painted_layer(canvas);
                }
                self.show_finished_effect(canvas);
                if let Some((id, (w, h, px))) = self.effect.as_ref()
                    && self.effect_job.is_none()
                    && self.effect_ready.is_none()
                {
                    // (Defaults, with the first slider nudged each time: a slider being dragged.)
                    let mut p = crate::effects::Params::defaults(kind.params());
                    for &(key, value) in settings {
                        p.set(key, value);
                    }
                    if let Some(def) = kind.params().iter().find(|d| matches!(d.default_value(), crate::effects::Value::Num(_))) {
                        let crate::effects::Value::Num(v) = def.default_value() else { unreachable!() };
                        let step = [0.0, 0.1, 0.2, 0.1][self.effect_no as usize % 4];
                        p.set(def.key, crate::effects::Value::Num(v * (1.0 + step)));
                    }
                    self.effect_no += 1;
                    self.effect_job = Some(start_effect(kind, p, *w, *h, px.clone(), canvas.effect_base(*id)));
                }
                canvas.queue_draw();
            }
            Action::EffectLevels => {
                let k = self.frame_no;
                self.frame_no += 1;
                if k == 0 {
                    for id in canvas.layers().iter().map(|l| l.id) {
                        match canvas.effect_begin(id) {
                            Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.contains(&0) => {
                                self.effect = Some((id, (snap.0, snap.1, std::sync::Arc::new(snap.2))));
                                break;
                            }
                            Some(_) => {
                                canvas.effect_finish(id, false);
                            }
                            None => {}
                        }
                    }
                }
                // Every 60 frames: at "fit" for 20 frames, then close up (a new preview there),
                // then back at "fit".
                let phase = k % 60;
                if phase == 0 {
                    canvas.bench_view(1.0, 0.5, 0.5);
                } else if phase == 20 {
                    canvas.bench_view(4.0 + (k / 60 % 3) as f64, 0.3 + 0.2 * (k / 60 % 3) as f64, 0.5);
                } else if phase == 30 {
                    if let Some((id, (w, h, px))) = self.effect.as_ref() {
                        let kind = crate::effects::EffectKind::Gravity;
                        let mut p = crate::effects::Params::defaults(kind.params());
                        let n = (k / 60) as f64;
                        p.set("direction", crate::effects::Value::Num((n * 67.0) % 360.0));
                        p.set("amount", crate::effects::Value::Num(30.0 + (n * 23.0) % 70.0));
                        if self.effect_job.is_none() {
                            self.effect_job = Some(start_effect(kind, p, *w, *h, px.clone(), canvas.effect_base(*id)));
                        }
                    }
                } else {
                    canvas.queue_draw();
                }
                self.show_finished_effect(canvas);
            }
            Action::EffectZoom => {
                let k = self.frame_no;
                self.frame_no += 1;
                if k == 0 {
                    // (On the first layer that has something drawn on it.)
                    for id in canvas.layers().iter().map(|l| l.id) {
                        match canvas.effect_begin(id) {
                            Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.contains(&0) => {
                                self.effect = Some((id, (snap.0, snap.1, std::sync::Arc::new(snap.2))));
                                break;
                            }
                            Some(_) => {
                                canvas.effect_finish(id, false);
                            }
                            None => {}
                        }
                    }
                }
                // A new preview every 20 frames for the first 2/3 of the run (like a slider being
                // dragged), then the result is kept.
                let total = (sc.seconds * if self.burst { UNCAPPED_HZ } else { self.refresh_hz }) as u64;
                if let Some((id, (w, h, px))) = self.effect.as_ref() {
                    if k.is_multiple_of(20) && k < total * 2 / 3 {
                        let kind = crate::effects::EffectKind::Gravity;
                        let mut p = crate::effects::Params::defaults(kind.params());
                        let n = (k / 20) as f64;
                        p.set("direction", crate::effects::Value::Num((n * 67.0) % 360.0));
                        p.set("amount", crate::effects::Value::Num(30.0 + (n * 23.0) % 70.0));
                        // (Every third preview treats white as empty: the whole layer turns opaque.)
                        if (k / 20) % 3 == 2 {
                            p.set("empty", crate::effects::Value::Index(1));
                        }
                        if self.effect_job.is_none() {
                            self.effect_job = Some(start_effect(kind, p, *w, *h, px.clone(), canvas.effect_base(*id)));
                        }
                    } else if k == total * 2 / 3 {
                        self.effect_job = None;
                        canvas.effect_finish(*id, true);
                        self.effect = None;
                    }
                }
                self.show_finished_effect(canvas);
                // Wheel bursts out and back in at moving points, with pans in between.
                let (vw, vh) = (canvas.width() as f64, canvas.height() as f64);
                let phase = k % 150;
                let at = ((k / 150) as f64 * 1.7).sin() * 0.35 + 0.5;
                if phase < 60 && phase.is_multiple_of(3) {
                    canvas.bench_wheel(1.0, vw * at, vh * (1.0 - at));
                } else if (60..90).contains(&phase) {
                    let a = k as f64 * 0.21 + (k / 150) as f64;
                    canvas.bench_pan_by(a.cos() * 37.0, a.sin() * 23.0);
                } else if (90..150).contains(&phase) && phase.is_multiple_of(3) {
                    canvas.bench_wheel(-1.0, vw * (1.0 - at), vh * at);
                } else {
                    canvas.queue_draw();
                }
            }
            Action::Roll => {
                canvas.bench_orient(t * 23.0, false, false);
                canvas.bench_view(sc.zoom_rel, 0.5 + 0.1 * (t * 0.9).cos(), 0.5 + 0.1 * (t * 0.9).sin());
            }
            Action::Hover => {
                let a = t * 3.0;
                canvas.bench_hover(cx + a.cos() * w * 0.3, cy + (a * 1.3).sin() * h * 0.3);
            }
            Action::Pan => {
                let a = t * 1.6;
                canvas.bench_view(sc.zoom_rel, 0.5 + 0.18 * a.cos(), 0.5 + 0.18 * a.sin());
            }
            Action::Wheel(_) => {
                // Bursts of wheel notches, out then back in (down to a small canvas: the
                // background dims), every 0.12 s, around points that wander.
                let k = (t / 0.12) as u64;
                if k + 1 != self.frame_no {
                    self.frame_no = k + 1; // (0 = none yet)
                    let (vw, vh) = (canvas.width() as f64, canvas.height() as f64);
                    let at = (k as f64 * 0.9).sin() * 0.25 + 0.5;
                    let notches = if (k / 4).is_multiple_of(2) { -1.5 } else { 1.5 };
                    canvas.bench_wheel(notches, vw * at, vh * (1.0 - at));
                } else {
                    canvas.queue_draw();
                }
            }
            Action::ZoomLevels | Action::ZoomLevelsFull | Action::ZoomLevelsWarm => {
                // Device scale 2^0.6 .. 2^-4.6 and back (a triangle in octaves), every 3 s:
                // about 3.5 octaves a second, every level crossed twice per cycle.
                let phase = (t / 3.0).fract();
                let tri = 1.0 - (2.0 * phase - 1.0).abs(); // 0 -> 1 -> 0
                let octave = 0.6 - 5.2 * tri;
                let dpi = canvas.scale_factor().max(1) as f64;
                let zoom = 2f64.powf(octave) / dpi;
                canvas.bench_view(zoom / canvas.bench_fit().max(1e-9), 0.5 + 0.15 * (t * 0.9).sin(), 0.5 + 0.1 * (t * 0.6).cos());
            }
            Action::Zoom => {
                // 1/4 .. 6x of fit, exponentially, a full cycle every 2 s.
                let phase = (t * std::f64::consts::PI).sin();
                let zoom = (phase * 1.6).exp() * sc.zoom_rel;
                canvas.bench_view(zoom, 0.5 + 0.05 * (t * 0.7).sin(), 0.5);
            }
            Action::Stroke(..) | Action::StrokeEdge(..) | Action::StrokeLong(..) => {
                // Strokes of 0.8 s with a short lift between them (a long one: all but the end).
                let long = matches!(sc.action, Action::StrokeLong(..));
                let len = if long { (sc.seconds * stretch() - 0.15).max(0.2) } else { 0.8 };
                let cycle = if long { t } else { t % (len + 0.1) };
                let path = |s: f64| {
                    let k = self.stroke_no as f64 * 0.7;
                    (
                        cx + (s * 2.1 + k).sin() * w * 0.35,
                        cy + (s * 3.3 + k * 1.3).cos() * h * 0.3,
                        0.35 + 0.6 * (s * 5.0).sin().abs(),
                    )
                };
                if cycle < len {
                    if !self.pen_down {
                        let (x, y, p) = path(t);
                        canvas.bench_press(x, y, p);
                        self.pen_down = true;
                    } else {
                        // The samples a tablet would have delivered since the last frame.
                        let from = self.stroke_t;
                        let mut samples = Vec::with_capacity(SAMPLES_PER_EVENT);
                        for i in 1..=SAMPLES_PER_EVENT {
                            let (x, y, p) = path(from + (t - from) * i as f64 / SAMPLES_PER_EVENT as f64);
                            samples.push((x, y, Some(p)));
                        }
                        let us = canvas.bench_motion(&samples);
                        self.pending_input_ms = Some(us as f32 / 1000.0);
                    }
                    self.stroke_t = t;
                } else if self.pen_down {
                    let us = canvas.bench_release();
                    self.samples.release_ms.push(us as f32 / 1000.0);
                    self.pen_down = false;
                    self.stroke_no += 1;
                }
            }
        }
    }

    /// With repeats: each scenario's median and range, so one noisy run cannot mislead.
    fn summarise(&mut self) {
        let mut names: Vec<&str> = self.results.iter().map(|r| r.0).collect();
        names.dedup();
        let mut seen = std::collections::HashSet::new();
        names.retain(|n| seen.insert(*n));
        if self.results.len() <= names.len() {
            return;
        }
        let _ = writeln!(self.report, "\nsummary: median over repeats [min .. max]");
        let _ = writeln!(self.report, "  {:<16} {:>22} {:>22} {:>22} {:>22}", "scenario", "fps", "% on time", "p99 frame ms", "p99 frame CPU ms");
        for name in names {
            let runs: Vec<_> = self.results.iter().filter(|r| r.0 == name).collect();
            let column = |f: &dyn Fn(&RunResult) -> f32| {
                let mut v: Vec<f32> = runs.iter().map(|r| f(r)).collect();
                v.sort_by(|a, b| a.total_cmp(b));
                // (An even count averages the middle two: never the better of two runs.)
                let n = v.len();
                let median = if n.is_multiple_of(2) { (v[n / 2 - 1] + v[n / 2]) * 0.5 } else { v[n / 2] };
                format!("{median:7.1} [{:6.1} ..{:6.1}]", v[0], v[n - 1])
            };
            let _ = writeln!(
                self.report,
                "  {name:<16} {} {} {} {}",
                column(&|r| r.1),
                column(&|r| r.2),
                column(&|r| r.3),
                column(&|r| r.4)
            );
        }
    }

    /// Begins an effect preview on the first layer with both paint and empty pixels.
    fn begin_effect_on_painted_layer(&self, canvas: &InkCanvas) -> Option<(u64, (usize, usize, std::sync::Arc<Vec<u32>>))> {
        for id in canvas.layers().iter().map(|l| l.id) {
            match canvas.effect_begin(id) {
                Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.contains(&0) => {
                    return Some((id, (snap.0, snap.1, std::sync::Arc::new(snap.2))));
                }
                Some(_) => {
                    canvas.effect_finish(id, false);
                }
                None => {}
            }
        }
        None
    }

    /// Shows a preview the worker has finished; the UI thread's cost of that is the scenario's
    /// "input event" time.
    fn show_finished_effect(&mut self, canvas: &InkCanvas) {
        let ready = self.effect_ready.take().or_else(|| self.effect_job.as_ref().and_then(|rx| rx.try_recv().ok()));
        let Some((out, prepared, effect_ms)) = ready else { return };
        self.effect_job = None;
        self.samples.effect_ms.push(effect_ms);
        let Some((id, _)) = self.effect.as_ref() else { return };
        let started = std::time::Instant::now();
        match prepared {
            Some(prep) => canvas.effect_show_prepared(*id, prep, &out),
            None => canvas.effect_show(*id, &out),
        }
        crate::effects::recycle(out);
        self.pending_input_ms = Some(started.elapsed().as_secs_f32() * 1000.0);
    }

    fn finish_scenario(&mut self, canvas: &InkCanvas, clock: &gdk::FrameClock) {
        let Some(sc) = self.scenario() else { return };
        if self.pen_down {
            let us = canvas.bench_release();
            self.samples.release_ms.push(us as f32 / 1000.0);
            self.pen_down = false;
        }
        if matches!(sc.action, Action::Transform(_)) {
            canvas.cancel_transform();
        }
        self.effect_job = None;
        self.effect_ready = None;
        if let Some((id, _)) = self.effect.take() {
            canvas.effect_finish(id, false);
        }
        // (As the effect bar's teardown does.)
        crate::gpu_fx::release_staging();
        crate::effects::clear_pool();
        // Presentation feedback: intervals between consecutive presented frames.
        let mut last_presented: Option<i64> = None;
        for &counter in &self.samples.counters {
            let Some(timings) = clock.timings(counter) else {
                last_presented = None;
                continue;
            };
            let presented = timings.presentation_time();
            if !timings.is_complete() || presented == 0 {
                last_presented = None;
                continue;
            }
            if let Some(prev) = last_presented {
                self.samples.presented_ms.push((presented - prev) as f32 / 1000.0);
            }
            last_presented = Some(presented);
        }

        let run = {
            let n = self.runs_done.entry(sc.name).or_insert(0);
            *n += 1;
            *n
        };
        if sc.is_shot() {
            if let Some(dir) = shots_dir() {
                let path = dir.join(format!("{}.png", sc.name));
                match screenshot(canvas, &path) {
                    Ok(()) => {
                        // Beside it: the canvas's corners on screen, so a comparison can leave out
                        // the living background (it moves on its own, differently every run).
                        let corners = canvas.bench_canvas_corners();
                        let text: String = corners.iter().map(|(x, y)| format!("{x:.2} {y:.2}\n")).collect();
                        let _ = std::fs::write(path.with_extension("canvas"), text);
                        let _ = writeln!(self.report, "\n[{}] screenshot saved to {}", sc.name, path.display());
                        let _ = writeln!(self.brief, "{:<26} screenshot {}", sc.name, path.display());
                        self.res.add(sc.name, run, "failed", 0.0);
                    }
                    Err(e) => {
                        let _ = writeln!(self.report, "\n[{}] screenshot failed: {e}", sc.name);
                        self.fail(sc.name, run, &format!("screenshot failed: {e}"));
                    }
                }
            }
            return;
        }
        let s = &self.samples;
        let hz = if self.burst { UNCAPPED_HZ } else { self.refresh_hz };
        let refresh_ms = 1000.0 / hz as f32;
        let frames = s.frame_ms.len().max(1) as f32;
        // (Uncapped: frame_ms is each frame's work, and "on time" is the share that fits in one
        // display refresh.)
        let on_time_limit = if self.burst { refresh_ms } else { refresh_ms * 1.5 };
        let on_time = s.frame_ms.iter().filter(|&&f| f < on_time_limit).count() as f32 / frames * 100.0;
        let missed = s.frame_ms.iter().filter(|&&f| f > refresh_ms * 2.0 + 0.5).count();
        let total_s = s.frame_ms.iter().sum::<f32>() / 1000.0;
        let fps = if total_s > 0.0 { s.frame_ms.len() as f32 / total_s } else { 0.0 };
        let after = crate::perf::totals();
        let before = self.totals_before;
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let holes = (after.hole_frames - before.hole_frames, after.hole_tiles - before.hole_tiles, after.cpu_pictures - before.cpu_pictures);
        let _ = writeln!(
            self.report,
            "\n[{}] {}x{} px, {} layers, zoom {:.2}x fit, {:?}",
            sc.name,
            sc.canvas,
            sc.canvas,
            sc.layers,
            sc.zoom_rel,
            ActionName(sc.action)
        );
        if self.burst {
            let _ = writeln!(
                self.report,
                "  fps {fps:6.1} UNCAPPED (offscreen: script + canvas render, never presented)   fits {hz:.0} Hz {on_time:5.1}%   over 2 refreshes {missed}   warm-up worst {:.1} ms",
                s.warmup_worst_ms
            );
        } else {
            let _ = writeln!(
                self.report,
                "  fps {fps:6.1} / {:.0} Hz   on time {on_time:5.1}%   missed vblank {missed}   warm-up worst {:.1} ms",
                self.refresh_hz, s.warmup_worst_ms
            );
        }
        let p99 = |v: &[f32]| stats::dist(v).map_or(0.0, |d| d.p99);
        self.results.push((sc.name, fps, on_time, p99(&s.frame_ms), p99(&s.cpu_ms)));
        if self.burst {
            self.report.push_str(&describe("frame work", &s.frame_ms));
            self.report.push_str(&describe("  script step", &s.before_ms));
            self.report.push_str(&describe("  canvas render", &s.snapshot_ms));
        } else {
            self.report.push_str(&describe("frame interval", &s.frame_ms));
            self.report.push_str(&describe("presented", &s.presented_ms));
            self.report.push_str(&describe("frame CPU", &s.cpu_ms));
            self.report.push_str(&describe("  before canvas", &s.before_ms));
            self.report.push_str(&describe("  canvas snapshot", &s.snapshot_ms));
            self.report.push_str(&describe("  after (GSK)", &s.after_ms));
        }
        self.report.push_str(&describe("input event", &s.input_ms));
        self.report.push_str(&describe("stroke release", &s.release_ms));
        if !s.effect_ms.is_empty() {
            self.report.push_str(&describe("effect compute", &s.effect_ms));
        }
        // The worst frames, when they fell and what took the time: hitches have a place.
        let mut worst: Vec<FrameRec> = s.frames.clone();
        worst.sort_by(|a, b| b.frame.total_cmp(&a.frame));
        worst.truncate(5);
        // (In the text only the frames that were late; results.tsv keeps all five.)
        let late: Vec<FrameRec> = worst.iter().copied().filter(|f| f.frame >= on_time_limit).collect();
        if late.is_empty() && !worst.is_empty() {
            let _ = writeln!(self.report, "  worst frames: none late (all under {on_time_limit:.2} ms)");
        }
        if !late.is_empty() {
            let part = |label: &str, v: f32| if v.is_finite() && v >= 0.05 { format!(" {label} {v:.1}") } else { String::new() };
            let list: Vec<String> = late
                .iter()
                .map(|f| {
                    let parts = if self.burst {
                        format!("{}{}{}", part("script", f.before), part("render", f.canvas), part("input", f.input))
                    } else {
                        format!("{}{}{}{}{}", part("cpu", f.cpu), part("before", f.before), part("canvas", f.canvas), part("after", f.after), part("input", f.input))
                    };
                    format!("{:.1} ms @{:.2}s ({})", f.frame, f.t, parts.trim())
                })
                .collect();
            let _ = writeln!(self.report, "  worst frames: {}", list.join("; "));
        }
        let gpu_exec_ms = (after.gpu_exec_total_ns - before.gpu_exec_total_ns) as f64 / 1e6;
        let gpu_exec_n = after.gpu_exec_count - before.gpu_exec_count;
        let _ = writeln!(
            self.report,
            "  holes: {} frames had visible tiles with nothing to show ({} tiles); {} frames fell back to the CPU picture\n  GPU strokes verified: {} resident tiles, {} pixels differ from the document; frames verified: {} tiles, {} wrong\n  gpu: {} submits, wait {:.1} ms, exec {:.1} ms over {} timed submits, readback {:.1} MB, tile uploads {} ({:.1} MB); mips {} tiles ({} on the CPU) in {:.1} ms; textures {} ({:.1} MB); canvas composites {} (wait avg {:.2} ms)",
            holes.0,
            holes.1,
            holes.2,
            after.verified_tiles - before.verified_tiles,
            after.verify_mismatches - before.verify_mismatches,
            after.frame_tiles_verified - before.frame_tiles_verified,
            after.frame_tiles_wrong - before.frame_tiles_wrong,
            after.gpu_submits - before.gpu_submits,
            (after.gpu_wait_us - before.gpu_wait_us) as f64 / 1000.0,
            gpu_exec_ms,
            gpu_exec_n,
            mb(after.gpu_readback_bytes - before.gpu_readback_bytes),
            after.gpu_tile_uploads - before.gpu_tile_uploads,
            mb(after.gpu_upload_bytes - before.gpu_upload_bytes),
            after.mip_tiles - before.mip_tiles,
            after.mip_cpu_tiles - before.mip_cpu_tiles,
            (after.mip_us - before.mip_us) as f64 / 1000.0,
            after.tex_uploads - before.tex_uploads,
            mb(after.tex_bytes - before.tex_bytes),
            after.composites - before.composites,
            (after.composite_wait_us - before.composite_wait_us) as f64 / 1000.0 / (after.composites - before.composites).max(1) as f64,
        );
        let mut resident = None;
        if crate::canvas::VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            // (A spread-out sample on big drawings: reading every tile back takes long.)
            let (tiles, differing) = canvas.bench_verify_resident(2048);
            let _ = writeln!(self.report, "  resident tiles verified: {tiles} tiles, {differing} pixels differ from the document");
            resident = Some((tiles, differing));
        }
        let (rss, vram_now) = (crate::perf::rss_bytes(), crate::perf::process_vram_bytes());
        let _ = writeln!(
            self.report,
            "  memory: process {}; VRAM peak {} (now {}); {}",
            rss.map_or("?".into(), crate::perf::format_bytes),
            s.vram_peak.map_or("?".into(), crate::perf::format_bytes),
            vram_now.map_or("?".into(), crate::perf::format_bytes),
            canvas.bench_memory()
        );

        // The same as data (results.tsv), one number per row.
        let res = &mut self.res;
        let name = sc.name;
        res.add(name, run, "fps", fps as f64);
        res.add(name, run, "on_time_pct", on_time as f64);
        res.add(name, run, "missed_vblank", missed as f64);
        res.add(name, run, "warmup_worst_ms", s.warmup_worst_ms as f64);
        add_dist(res, name, run, "frame", &s.frame_ms);
        if !self.burst {
            add_dist(res, name, run, "presented", &s.presented_ms);
            add_dist(res, name, run, "cpu", &s.cpu_ms);
            add_dist(res, name, run, "after", &s.after_ms);
        }
        add_dist(res, name, run, "before", &s.before_ms);
        add_dist(res, name, run, "canvas", &s.snapshot_ms);
        add_dist(res, name, run, "input", &s.input_ms);
        add_dist(res, name, run, "release", &s.release_ms);
        add_dist(res, name, run, "effect", &s.effect_ms);
        for (i, f) in worst.iter().enumerate() {
            res.add(name, run, &format!("worst{}_ms", i + 1), f.frame as f64);
            res.add(name, run, &format!("worst{}_at_s", i + 1), f.t as f64);
        }
        let counters: [(&str, f64); 22] = [
            ("holes_frames", holes.0 as f64),
            ("holes_tiles", holes.1 as f64),
            ("cpu_pictures", holes.2 as f64),
            ("verify_tiles", (after.verified_tiles - before.verified_tiles) as f64),
            ("verify_mismatch_px", (after.verify_mismatches - before.verify_mismatches) as f64 + resident.map_or(0.0, |r| r.1 as f64)),
            ("frame_verify_tiles", (after.frame_tiles_verified - before.frame_tiles_verified) as f64),
            ("frame_wrong_tiles", (after.frame_tiles_wrong - before.frame_tiles_wrong) as f64),
            ("gpu_submits", (after.gpu_submits - before.gpu_submits) as f64),
            ("gpu_wait_total_ms", (after.gpu_wait_us - before.gpu_wait_us) as f64 / 1000.0),
            ("gpu_exec_total_ms", gpu_exec_ms),
            ("gpu_exec_count", gpu_exec_n as f64),
            ("readback_total_mb", mb(after.gpu_readback_bytes - before.gpu_readback_bytes)),
            ("tile_uploads", (after.gpu_tile_uploads - before.gpu_tile_uploads) as f64),
            ("upload_total_mb", mb(after.gpu_upload_bytes - before.gpu_upload_bytes)),
            ("mip_tiles", (after.mip_tiles - before.mip_tiles) as f64),
            ("mip_cpu_tiles", (after.mip_cpu_tiles - before.mip_cpu_tiles) as f64),
            ("mip_total_ms", (after.mip_us - before.mip_us) as f64 / 1000.0),
            ("tex_uploads", (after.tex_uploads - before.tex_uploads) as f64),
            ("tex_total_mb", mb(after.tex_bytes - before.tex_bytes)),
            ("composites", (after.composites - before.composites) as f64),
            ("composite_wait_avg_ms", (after.composite_wait_us - before.composite_wait_us) as f64 / 1000.0 / (after.composites - before.composites).max(1) as f64),
            ("uncapped", self.burst as u8 as f64),
        ];
        for (metric, v) in counters {
            res.add(name, run, metric, v);
        }
        for (metric, bytes) in [("rss_mb", rss), ("vram_peak_mb", s.vram_peak), ("vram_mb", vram_now)] {
            if let Some(b) = bytes {
                res.add(name, run, metric, mb(b));
            }
        }

        // One line for the terminal (`INKU_BENCH_BRIEF`).
        let d = |v: &[f32]| stats::dist(v);
        let ms = |x: Option<stats::Dist>, f: fn(&stats::Dist) -> f32| x.map_or("-".into(), |d| format!("{:.2}", f(&d)));
        let mut line = if self.burst {
            format!(
                "{:<26} fps {fps:7.1}  work p50 {} p99 {} ms  render p99 {} ms",
                name,
                ms(d(&s.frame_ms), |d| d.p50),
                ms(d(&s.frame_ms), |d| d.p99),
                ms(d(&s.snapshot_ms), |d| d.p99)
            )
        } else {
            format!(
                "{:<26} on time {on_time:5.1}%  fps {fps:6.1}  frame p99 {} ms  cpu p99 {} ms",
                name,
                ms(d(&s.frame_ms), |d| d.p99),
                ms(d(&s.cpu_ms), |d| d.p99)
            )
        };
        if !s.input_ms.is_empty() {
            let _ = write!(line, "  input p99 {} ms", ms(d(&s.input_ms), |d| d.p99));
        }
        if !s.effect_ms.is_empty() {
            let _ = write!(line, "  effect p50 {} ms", ms(d(&s.effect_ms), |d| d.p50));
        }
        if holes.1 > 0 {
            let _ = write!(line, "  holes {}", holes.1);
        }
        let wrong = after.frame_tiles_wrong - before.frame_tiles_wrong;
        let mismatched = after.verify_mismatches - before.verify_mismatches + resident.map_or(0, |r| r.1);
        if wrong > 0 || mismatched > 0 {
            let _ = write!(line, "  WRONG: {wrong} frame tiles, {mismatched} stroke px");
        }
        let _ = writeln!(self.brief, "{line}");

        // A capped run that gets far fewer frames than the display rate while the frames cost
        // little was held back by the compositor, not by the app: its numbers mean nothing.
        if !self.burst
            && let (Some(fr), Some(cpu)) = (d(&s.frame_ms), d(&s.cpu_ms))
            && fr.p50 > refresh_ms * 1.9
            && cpu.p50 < refresh_ms * 0.5
        {
            self.warn(format!(
                "{name}: frames came at {:.0} fps while costing {:.1} ms: the compositor held them back (window covered, minimised or on another output?)",
                1000.0 / fr.p50,
                cpu.p50
            ));
        }
        if wrong > 0 || mismatched > 0 {
            self.fail(name, run, &format!("{wrong} wrong frame tiles, {mismatched} stroke pixels differ"));
        }
        self.dump_frames(name, run);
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

    /// `INKU_BENCH_FRAMES=1`: every frame of the scenario to `frames/<name>[-r<run>].tsv`.
    fn dump_frames(&self, name: &str, run: u32) {
        let Some(dir) = frames_dir() else { return };
        let _ = std::fs::create_dir_all(&dir);
        let file = if run > 1 { format!("{name}-r{run}.tsv") } else { format!("{name}.tsv") };
        let mut text = String::from(if self.burst { "t_s\twork_ms\twork_ms\tscript_ms\trender_ms\t-\tinput_ms\n" } else { "t_s\tframe_ms\tcpu_ms\tbefore_ms\tcanvas_ms\tafter_ms\tinput_ms\n" });
        for f in &self.samples.frames {
            let _ = writeln!(
                text,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                stats::num(f.t as f64),
                stats::num(f.frame as f64),
                stats::num(f.cpu as f64),
                stats::num(f.before as f64),
                stats::num(f.canvas as f64),
                stats::num(f.after as f64),
                stats::num(f.input as f64)
            );
        }
        let _ = std::fs::write(dir.join(file), text);
    }
}

impl Run {
    /// Writes the report and results.tsv (returns their paths).
    fn write_files(&self) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
        let (report, tsv) = (out_path(), tsv_path());
        for p in [&report, &tsv] {
            if let Some(dir) = p.parent() {
                std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            }
        }
        std::fs::write(&report, &self.report).map_err(|e| format!("{}: {e}", report.display()))?;
        std::fs::write(&tsv, self.res.to_tsv()).map_err(|e| format!("{}: {e}", tsv.display()))?;
        Ok((report, tsv))
    }
}

/// `INKU_BENCH_COMPARE=[base,]new`: compare result directories (or results.tsv files) and
/// quit, without opening a window. Prints only what matters (context warnings, changes beyond
/// noise, failures, screenshot differences); writes everything to `<new>/compare.tsv` and diff
/// pictures to `<new>/diff/`. Exit code: 0, 1 if anything FAILED or got WORSE, 2 on bad input.
pub fn compare_from_env() -> Option<glib::ExitCode> {
    let spec = std::env::var("INKU_BENCH_COMPARE").ok().filter(|v| !v.trim().is_empty())?;
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    let (base, new) = match parts.as_slice() {
        [new] => (None, *new),
        [base, new] => (Some(*base), *new),
        _ => {
            eprintln!("inku bench: INKU_BENCH_COMPARE takes `new` or `base,new` (directories or results.tsv files)");
            return Some(glib::ExitCode::from(2));
        }
    };
    let load = |p: &str| stats::Side::load(std::path::Path::new(p));
    let (base, new) = match (base.map(load).transpose(), load(new)) {
        (Ok(b), Ok(n)) => (b, n),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("inku bench: {e}");
            return Some(glib::ExitCode::from(2));
        }
    };
    let out_dir = if new.path.is_dir() { new.path.clone() } else { new.path.parent().map_or_else(|| ".".into(), |p| p.to_path_buf()) };
    let max_lines = std::env::var("INKU_BENCH_COMPARE_LINES").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let lines = stats::compare(base.as_ref(), &new);
    let (mut short, full) = stats::report(base.as_ref(), &new, &lines, max_lines);
    if let Some(b) = &base {
        short.push_str(&stats::compare_shots(b, &new, &out_dir.join("diff"), &load_png, &save_png));
    }
    let tsv = out_dir.join("compare.tsv");
    match std::fs::write(&tsv, full) {
        Ok(()) => {
            let _ = writeln!(short, "all metrics: {}", tsv.display());
        }
        Err(e) => eprintln!("inku bench: could not write {}: {e}", tsv.display()),
    }
    print!("{short}");
    let bad = lines.iter().any(|l| matches!(l.verdict, stats::Verdict::Fail | stats::Verdict::Worse)) || short.contains(" DIFFER ");
    Some(if bad { glib::ExitCode::FAILURE } else { glib::ExitCode::SUCCESS })
}

fn load_png(path: &std::path::Path) -> Result<stats::Shot, String> {
    let tex = gdk::Texture::from_filename(path).map_err(|e| e.to_string())?;
    let (w, h) = (tex.width() as usize, tex.height() as usize);
    let mut dl = gdk::TextureDownloader::new(&tex);
    dl.set_format(gdk::MemoryFormat::R8g8b8a8);
    let (bytes, stride) = dl.download_bytes();
    let mut rgba = Vec::with_capacity(w * h * 4);
    for row in bytes.chunks(stride).take(h) {
        rgba.extend_from_slice(&row[..w * 4]);
    }
    Ok(stats::Shot { w, h, rgba })
}

fn save_png(path: &std::path::Path, shot: &stats::Shot) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let bytes = glib::Bytes::from(&shot.rgba);
    let tex = gdk::MemoryTexture::new(shot.w as i32, shot.h as i32, gdk::MemoryFormat::R8g8b8a8, &bytes, shot.w * 4);
    tex.save_to_png(path).map_err(|e| e.to_string())
}

/// Ends a run that has hung (a stuck GPU, a lost window) instead of blocking whoever started
/// it: after `INKU_BENCH_TIMEOUT` seconds (default: twice the plan plus a minute; 0 = never)
/// it exits 3, leaving the results written so far.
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
        while start.elapsed().as_secs_f64() < limit {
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

struct ActionName(Action);

impl std::fmt::Debug for ActionName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Action::Static => write!(f, "static redraw"),
            Action::Hover => write!(f, "cursor hover"),
            Action::Pan => write!(f, "pan"),
            Action::Zoom => write!(f, "zoom sweep"),
            Action::ZoomLevels => write!(f, "zoom through every level"),
            Action::ZoomLevelsFull => write!(f, "zoom through every level, every tile painted"),
            Action::ZoomLevelsWarm => write!(f, "zoom through every level again (warm)"),
            Action::Wheel(false) => write!(f, "wheel zoom bursts, gliding"),
            Action::Wheel(true) => write!(f, "wheel zoom bursts, screenshot mid-glide"),
            Action::Stroke(tool, size) => write!(f, "{} strokes, {size:.0} px", tool.label()),
            Action::StrokeLong(tool, size) => write!(f, "{} one long stroke, {size:.0} px", tool.label()),
            Action::StrokeEdge(tool, size) => write!(f, "{} strokes across the canvas edge, {size:.0} px", tool.label()),
            Action::Ants => write!(f, "whole canvas selected: marching ants"),
            Action::Shot(angle, fx, fy) => write!(f, "screenshot, turned {angle:.0}°, mirrored {fx}/{fy}"),
            Action::PanFullscreen => write!(f, "pan, fullscreen"),
            Action::Transform(false) => write!(f, "transform drag"),
            Action::Transform(true) => write!(f, "transform drag of a lasso selection"),
            Action::Roll => write!(f, "free roll + pan"),
            Action::StrokeShot(size) => write!(f, "fixed strokes, {size:.0} px, then a screenshot"),
            Action::FileIo => write!(f, "frames right after the open"),
            Action::BigEdit => write!(f, "invert a whole layer, undo, redo"),
            Action::EffectZoom => write!(f, "gravity previews while wheel-zooming and panning"),
            Action::EffectLevels => write!(f, "gravity previews changed at another zoom level"),
            Action::EffectPreview(kind, settings) => write!(f, "{} previews back to back at fit {settings:?}", kind.name()),
            Action::LayerMenu => write!(f, "UI: layer panel + row menu opened/closed, monitor screenshots"),
        }
    }
}

/// `INKU_BENCH_STRETCH`: scenarios run this many times longer (for slow verification runs).
fn stretch() -> f64 {
    std::env::var("INKU_BENCH_STRETCH").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v > 0.0).unwrap_or(1.0)
}

/// Peak resident memory since the last `reset_peak` (Linux `VmHWM`), in bytes.
fn peak_rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

/// Start measuring peak memory afresh (writing 5 to clear_refs resets `VmHWM`).
fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// A synthetic drawing that compresses like real artwork: smooth gradients, hatching, some
/// noise; the bottom layer opaque, the others partly transparent with soft edges.
fn synthetic_drawing(size: i32, layers: usize) -> crate::doc::StackData {
    use rayon::prelude::*;
    let n = size as usize;
    let layers = (0..layers)
        .map(|l| {
            let mut px = vec![0u8; n * n * 4];
            px.par_chunks_mut(n * 4).enumerate().for_each(|(y, row)| {
                for x in 0..n {
                    let (fx, fy) = (x as f32 / n as f32, y as f32 / n as f32);
                    let k = l as f32 * 1.7;
                    let wave = ((fx * 9.0 + k).sin() * (fy * 7.0 - k).cos()) * 0.5 + 0.5;
                    let hatch = (((x + y * 3 + l * 11) / 7) % 5 == 0) as u8 as f32 * 0.15;
                    let h = (x as u32).wrapping_mul(0x9E37_79B9) ^ (y as u32).wrapping_mul(0x85EB_CA6B) ^ (l as u32 * 0xC2B2_AE35);
                    let grain = ((h >> 24) as f32 / 255.0 - 0.5) * 0.06;
                    let v = (wave + hatch + grain).clamp(0.0, 1.0);
                    let alpha = if l == 0 {
                        255.0
                    } else {
                        // Soft blobs: about half of each upper layer is painted.
                        let blob = ((fx * 5.0 + k).sin() + (fy * 4.0 + k * 0.5).cos()) * 0.5;
                        ((blob * 2.0).clamp(0.0, 1.0) * 255.0).round()
                    };
                    let o = x * 4;
                    row[o] = (v * 230.0) as u8;
                    row[o + 1] = ((1.0 - v) * 180.0 + l as f32 * 10.0) as u8;
                    row[o + 2] = (fx * 200.0 + l as f32 * 7.0) as u8;
                    row[o + 3] = alpha as u8;
                }
            });
            crate::doc::LayerData {
                name: format!("Layer {}", l + 1),
                visible: true,
                locked: false,
                opacity: 1.0,
                pixels: crate::doc::data_from_pixels(size, size, 4, &px),
            }
        })
        .collect();
    crate::doc::StackData { w: size, h: size, layers, active: 0 }
}

/// Save the canvas's drawing (replaced by a synthetic one) and open it again, through the real
/// file code; report time, file size and the peak memory of each step (text, result rows, and
/// what failed if anything did).
fn file_io(canvas: &InkCanvas, size: i32, layers: usize) -> (String, Vec<(&'static str, f64)>, Option<String>) {
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut out = String::new();
    let mut rows = Vec::new();
    let mut failure = None;
    canvas.replace(synthetic_drawing(size, layers));
    let base = crate::perf::rss_bytes().unwrap_or(0);
    let dir = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("inku");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("bench-io-{}.jxl", std::process::id()));

    reset_peak();
    let started = std::time::Instant::now();
    let export = canvas.export();
    let saved = crate::io::save_jxl_shared_with_ticket(crate::io::begin_save(&path), export.image, &crate::io::Progress::default());
    let save_ms = started.elapsed().as_secs_f64() * 1000.0;
    let save_peak = peak_rss().unwrap_or(0);
    let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    rows.extend([("save_ms", save_ms), ("file_mb", bytes as f64 / 1e6), ("save_peak_gb", gb(save_peak.saturating_sub(base)))]);
    if let Err(e) = &saved {
        failure = Some(format!("save: {e}"));
    }
    let _ = writeln!(
        out,
        "  save   {save_ms:8.0} ms   file {:.1} MB   peak memory +{:.2} GB{}",
        bytes as f64 / 1e6,
        gb(save_peak.saturating_sub(base)),
        saved.err().map_or(String::new(), |e| format!("   FAILED: {e}"))
    );

    crate::perf::trim_memory();
    let base = crate::perf::rss_bytes().unwrap_or(0);
    reset_peak();
    let started = std::time::Instant::now();
    let loaded = crate::io::load_jxl(&path);
    let open_ms = started.elapsed().as_secs_f64() * 1000.0;
    let open_peak = peak_rss().unwrap_or(0);
    rows.extend([("open_ms", open_ms), ("open_peak_gb", gb(open_peak.saturating_sub(base)))]);
    if let Err(e) = &loaded {
        failure = Some(format!("open: {e}"));
    }
    let _ = writeln!(
        out,
        "  open   {open_ms:8.0} ms   peak memory +{:.2} GB{}",
        gb(open_peak.saturating_sub(base)),
        loaded.as_ref().err().map_or(String::new(), |e| format!("   FAILED: {e}"))
    );
    if let Ok(loaded) = loaded {
        let started = std::time::Instant::now();
        canvas.replace(loaded.data);
        let replace_ms = started.elapsed().as_secs_f64() * 1000.0;
        rows.push(("replace_ms", replace_ms));
        let _ = writeln!(out, "  replace {replace_ms:7.0} ms (the opened drawing becomes the canvas)");
    }
    let _ = std::fs::remove_file(&path);
    (out, rows, failure)
}

/// Render the canvas widget exactly as it is on screen (with the window's own renderer) and
/// save it as a PNG.
fn screenshot(canvas: &InkCanvas, path: &std::path::Path) -> Result<(), String> {
    let (w, h) = (canvas.width() as f64, canvas.height() as f64);
    let paintable = gtk::WidgetPaintable::new(Some(canvas));
    let snapshot = gtk::Snapshot::new();
    paintable.snapshot(&snapshot, w, h);
    let node = snapshot.to_node().ok_or("the canvas drew nothing")?;
    let renderer = canvas.native().and_then(|n| n.renderer()).ok_or("no renderer")?;
    let texture = renderer.render_texture(&node, Some(&gtk::graphene::Rect::new(0.0, 0.0, w as f32, h as f32)));
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    texture.save_to_png(path).map_err(|e| e.to_string())
}

/// Capture the whole current monitor as the compositor shows it (popups included) with KDE's
/// `spectacle`, in the background; returns where the picture will be.
fn screen_shot(name: &str) -> Result<std::path::PathBuf, String> {
    let dir = shots_dir().unwrap_or_else(|| glib::user_cache_dir().join("inku").join("shots"));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{name}.png"));
    std::process::Command::new("spectacle")
        .args(["-b", "-n", "-m", "-o"])
        .arg(&path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("spectacle: {e}"))?;
    Ok(path)
}

fn renderer_name(window: &gtk::Window) -> String {
    window
        .renderer()
        .map_or_else(|| "unknown".to_string(), |r| r.type_().name().to_string())
}

fn path_var(name: &str) -> Option<std::path::PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(std::path::PathBuf::from)
}

/// `INKU_BENCH_DIR`: one directory for everything a run writes (report.txt, results.tsv,
/// shots/, frames/).
fn bench_dir() -> Option<std::path::PathBuf> {
    path_var("INKU_BENCH_DIR")
}

/// Where screenshots go: `INKU_BENCH_SHOTS`, else `INKU_BENCH_DIR/shots`; None = not taken.
fn shots_dir() -> Option<std::path::PathBuf> {
    path_var("INKU_BENCH_SHOTS").or_else(|| bench_dir().map(|d| d.join("shots")))
}

/// `INKU_BENCH_FRAMES=1`: per-frame tables, beside the report.
fn frames_dir() -> Option<std::path::PathBuf> {
    if !env_on("INKU_BENCH_FRAMES") {
        return None;
    }
    let out = out_path();
    Some(bench_dir().map_or_else(|| out.with_extension("frames"), |d| d.join("frames")))
}

/// The text report: `INKU_BENCH_OUT`, else `INKU_BENCH_DIR/report.txt`, else
/// `~/.cache/inku/bench-<unix time>.txt` (the time fixed once per process).
fn out_path() -> std::path::PathBuf {
    static STAMP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(p) = path_var("INKU_BENCH_OUT") {
        return p;
    }
    if let Some(d) = bench_dir() {
        return d.join("report.txt");
    }
    let secs = *STAMP.get_or_init(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
    glib::user_cache_dir().join("inku").join(format!("bench-{secs}.txt"))
}

/// The results as data: `INKU_BENCH_DIR/results.tsv`, else the report's name with `.tsv`.
fn tsv_path() -> std::path::PathBuf {
    bench_dir().map_or_else(|| out_path().with_extension("tsv"), |d| d.join("results.tsv"))
}

/// Every environment variable the app or the benchmark reads; others named INKU_* are typos.
const KNOWN_VARS: &[&str] = &[
    "INKU_BENCH",
    "INKU_BENCH_BRIEF",
    "INKU_BENCH_COMPARE",
    "INKU_BENCH_DIR",
    "INKU_BENCH_FRAMES",
    "INKU_BENCH_OUT",
    "INKU_BENCH_PLAN",
    "INKU_BENCH_REPEAT",
    "INKU_BENCH_SETTINGS",
    "INKU_BENCH_SHOTS",
    "INKU_BENCH_STRETCH",
    "INKU_BENCH_TIMEOUT",
    "INKU_BENCH_UNCAPPED",
    "INKU_BENCH_VERIFY",
    "INKU_BENCH_VERIFY_FRAMES",
    "INKU_BLEND_CPU",
    "INKU_BRUSH_SYNC",
    "INKU_FULL_RESIDENCY",
    "INKU_FX_CPU",
    "INKU_FX_TEST_VERBOSE",
    "INKU_GPU",
    "INKU_GPU_CANVAS",
    "INKU_GPU_FENCE",
    "INKU_GPU_MIN_BRUSH",
    "INKU_GPU_STROKES",
    "INKU_SHOWCASE",
];

/// "0-3,8,10-11" -> [0, 1, 2, 3, 8, 10, 11] (Linux CPU lists).
fn parse_cpu_list(s: &str) -> Vec<usize> {
    s.trim()
        .split(',')
        .filter_map(|part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            Some(a.trim().parse::<usize>().ok()?..=b.trim().parse::<usize>().ok()?)
        })
        .flatten()
        .collect()
}

/// [0, 1, 2, 3, 8] -> "0-3,8".
fn cpu_list(cpus: &[usize]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cpus.len() {
        let mut j = i;
        while j + 1 < cpus.len() && cpus[j + 1] == cpus[j] + 1 {
            j += 1;
        }
        out.push(if i == j { cpus[i].to_string() } else { format!("{}-{}", cpus[i], cpus[j]) });
        i = j + 1;
    }
    out.join(",")
}

fn read_trim(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// The run's context as meta (build, machine, display, environment) and what in it makes the
/// numbers less trustworthy (warnings).
fn context(window: &gtk::ApplicationWindow, canvas: &InkCanvas, hz: f64) -> (Vec<(&'static str, String)>, Vec<String>) {
    let mut meta: Vec<(&'static str, String)> = Vec::new();
    let mut warn: Vec<String> = Vec::new();
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    meta.push(("version", env!("CARGO_PKG_VERSION").into()));
    meta.push(("commit", env!("INKU_GIT").into()));
    meta.push(("build", if cfg!(debug_assertions) { "debug" } else { "release" }.into()));
    meta.push(("started_unix", secs.to_string()));
    meta.push(("mode", if uncapped() { "uncapped" } else { "capped" }.into()));
    meta.push(("settings", if user_settings() { "user" } else { "defaults" }.into()));
    meta.push(("stretch", stats::num(stretch())));
    meta.push(("verify", format!("strokes={} frames={}", env_on("INKU_BENCH_VERIFY") as u8, env_on("INKU_BENCH_VERIFY_FRAMES") as u8)));
    if cfg!(debug_assertions) {
        warn.push("debug build: numbers are not comparable with release builds (use --release)".into());
    }

    // Machine.
    if let Some(model) = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("model name")).map(|m| m.trim_start_matches([' ', '\t', ':']).to_string())) {
        meta.push(("cpu", model));
    }
    meta.push(("kernel", read_trim("/proc/sys/kernel/osrelease").unwrap_or_else(|| "?".into())));
    let allowed = std::fs::read_to_string("/proc/self/status").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).map(parse_cpu_list)).unwrap_or_default();
    meta.push(("cpus_allowed", cpu_list(&allowed)));
    // Hybrid CPUs (performance + efficiency cores): capped runs on the slow cores are noise.
    let max_freq: Vec<(usize, u64)> = (0..1024)
        .map_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists().then_some(c))
        .filter_map(|c| Some((c, read_trim(&format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"))?.parse().ok()?)))
        .collect();
    if let Some(top) = max_freq.iter().map(|f| f.1).max() {
        let fast: Vec<usize> = max_freq.iter().filter(|f| f.1 == top).map(|f| f.0).collect();
        if fast.len() < max_freq.len() {
            meta.push(("fast_cpus", cpu_list(&fast)));
            if allowed.iter().any(|c| !fast.contains(c)) {
                warn.push(format!("not pinned to the fastest cores: capped numbers swing with scheduling (run under `taskset -c {}`)", cpu_list(&fast)));
            }
        }
    }
    if let Some(g) = read_trim("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") {
        meta.push(("governor", g));
    }
    if let Some(p) = read_trim("/sys/firmware/acpi/platform_profile") {
        meta.push(("platform_profile", p));
    }
    if let Some(load) = read_trim("/proc/loadavg").and_then(|l| l.split_whitespace().next().and_then(|v| v.parse::<f64>().ok())) {
        meta.push(("load1", stats::num(load)));
        let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as f64;
        if load > (n * 0.25).max(2.0) {
            warn.push(format!("busy machine at the start (load {load:.1}): other work skews the numbers"));
        }
    }
    meta.push(("gpu", crate::perf::gpu_info()));

    // Display.
    meta.push(("display_hz", format!("{hz:.0}")));
    meta.push(("renderer", renderer_name(window.upcast_ref())));
    meta.push(("gtk", format!("{}.{}.{}", gtk::major_version(), gtk::minor_version(), gtk::micro_version())));
    meta.push(("window", format!("{}x{}", window.width(), window.height())));
    meta.push(("canvas_widget", format!("{}x{}", canvas.width(), canvas.height())));
    meta.push(("scale", canvas.scale_factor().to_string()));
    let display = WidgetExt::display(window);
    let monitors = display.monitors();
    let mut fastest: Option<(f64, String)> = None;
    let mut list = Vec::new();
    for m in (0..monitors.n_items()).filter_map(|i| monitors.item(i)?.downcast::<gdk::Monitor>().ok()) {
        let mhz = m.refresh_rate() as f64 / 1000.0;
        let name = m.connector().map_or("?".to_string(), |c| c.to_string());
        list.push(format!("{name} {mhz:.0} Hz"));
        if fastest.as_ref().is_none_or(|f| mhz > f.0) {
            fastest = Some((mhz, name));
        }
    }
    meta.push(("monitors", list.join(", ")));
    if !uncapped()
        && let Some((top, name)) = fastest
        && top > hz + 1.0
    {
        warn.push(format!("the window is on a {hz:.0} Hz monitor, not the fastest ({name}, {top:.0} Hz): capped numbers only compare with runs on the same monitor"));
    }

    // Environment that changes what runs.
    let mut env: Vec<String> = std::env::vars()
        // (Not GDK_PIXBUF_*: Nix store paths that differ between shells and change nothing measured.)
        .filter(|(k, _)| (k.starts_with("INKU_") && !k.starts_with("INKU_BENCH")) || k.starts_with("GSK_") || (k.starts_with("GDK_") && !k.starts_with("GDK_PIXBUF")) || k == "INK_PERF")
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    env.sort();
    meta.push(("env", if env.is_empty() { "none".into() } else { env.join(" ") }));
    for (k, _) in std::env::vars() {
        if k.starts_with("INKU_") && !KNOWN_VARS.contains(&k.as_str()) {
            warn.push(format!("unknown variable {k} (a typo? it changes nothing)"));
        }
    }
    if user_settings() {
        warn.push("INKU_BENCH_SETTINGS=user: measured with your own settings, not the defaults".into());
    }
    if let Some(d) = shots_dir() {
        meta.push(("shots_dir", d.display().to_string()));
    }
    (meta, warn)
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
        pending_input_ms: None,
        frame_begin: None,
        totals_before: crate::perf::totals(),
        refresh_hz: 60.0,
        seeded: None,
        window: window.clone(),
        frame_no: 0,
        results: Vec::new(),
        effect: None,
        effect_job: None,
        burst: false,
        vframe: 0,
        effect_ready: None,
        effect_no: 0,
        ui: Rc::new(ui),
        ui_step: 0,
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
    // Give the window a moment to reach its final size before measuring anything.
    glib::timeout_add_local_once(std::time::Duration::from_millis(600), move || {
        let Some(clock) = window.frame_clock() else {
            eprintln!("inku bench: the window has no frame clock");
            app.quit();
            return;
        };
        {
            let mut r = run.borrow_mut();
            r.refresh_hz = crate::app::refresh_hz(&window).unwrap_or(60.0);
            let hz = r.refresh_hz;
            let (meta, warnings) = context(&window, &canvas, hz);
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
                crate::perf::gpu_info(),
                if user_settings() { "yours (INKU_BENCH_SETTINGS=user)" } else { "defaults (yours ignored, nothing saved)" },
                if uncapped() { "uncapped (INKU_BENCH_UNCAPPED=1: offscreen, never presented)" } else { "at the display refresh" },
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
            clock.connect_before_paint(move |_| run.borrow_mut().frame_begin = Some(std::time::Instant::now()));
        }
        // Paint side: frame intervals and the snapshot's CPU time.
        {
            let run = run.clone();
            clock.connect_after_paint(move |clock| {
                let mut r = run.borrow_mut();
                if r.burst {
                    return; // (uncapped: the bursts record their own frames)
                }
                let Some(started) = r.started else { return };
                let now = clock.frame_time();
                if let Some(prev) = r.last_paint {
                    let ms = (now - prev) as f32 / 1000.0;
                    if (now - started) as f64 / 1e6 < WARMUP_S {
                        r.samples.warmup_worst_ms = r.samples.warmup_worst_ms.max(ms);
                    } else {
                        r.samples.frame_ms.push(ms);
                        let snapshot = crate::perf::last_draw_ms() as f32;
                        r.samples.snapshot_ms.push(snapshot);
                        let end = std::time::Instant::now();
                        let mut rec = FrameRec { t: ((now - started) as f64 / 1e6) as f32, frame: ms, cpu: f32::NAN, before: f32::NAN, canvas: snapshot, after: f32::NAN, input: f32::NAN };
                        if let (Some(begin), Some((draw_start, draw_end))) = (r.frame_begin, crate::perf::last_draw_span()) {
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
            let now = clock.frame_time();
            let mut r = run.borrow_mut();
            let Some(sc) = r.scenario() else { return glib::ControlFlow::Break };
            let started = *r.started.get_or_insert(now);
            let mut t = (now - started) as f64 / 1e6;
            if r.burst {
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
                        r.effect_ready = rx.recv().ok();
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
            if !r.burst {
                r.step(canvas, sc, t);
            }
            glib::ControlFlow::Continue
        });
    });
}
