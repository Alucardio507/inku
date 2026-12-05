//! Scripted benchmark: drives the real canvas on the real frame clock and writes a report.
//!
//!   INKU_BENCH=quick cargo run --release     (about 25 s: 4096 px scenarios)
//!   INKU_BENCH=full  cargo run --release     (about 60 s: adds 16384 px scenarios)
//!   INKU_BENCH=pan,stroke-large ...          (only the named scenarios; see `SCENARIOS`)
//!   INKU_BENCH=list                          (print every scenario and group with what it tests, quit)
//!   INKU_BENCH=ui                            (UI probes: dock panels driven by script, screenshotted)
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
//! The report goes to stdout and to `INKU_BENCH_OUT` (default `~/.cache/inku/bench-<time>.txt`).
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
//!
//! The scenario drives input from a tick callback, i.e. once per frame, with several pen samples
//! per event like a 1 kHz tablet delivers on a 240 Hz display.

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
    /// Hold still in this orientation (degrees, mirror x, mirror y) and save a screenshot of the
    /// canvas at the end (to `INKU_BENCH_SHOTS`, a directory), to compare renderers pixel by pixel.
    Shot(f64, bool, bool),
    /// Pan with the window fullscreen (a big view: many tiles of many layers in sight).
    PanFullscreen,
    /// Drag a transform of the active layer around in a circle.
    Transform,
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
    Scenario { name: "fullscreen-6", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 2.6, action: Action::PanFullscreen },
    Scenario { name: "transform", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Transform },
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

/// The scenarios asked for by `INKU_BENCH`, if any.
pub fn requested() -> Option<Vec<&'static Scenario>> {
    let spec = std::env::var("INKU_BENCH").ok()?;
    let spec = spec.trim();
    if spec.is_empty() || spec == "0" {
        return None;
    }
    let picked: Vec<&Scenario> = match spec {
        "full" | "1" | "all" => SCENARIOS.iter().filter(|s| !s.is_shot() && !s.is_ui()).collect(),
        "quick" => SCENARIOS.iter().filter(|s| s.canvas <= 4096 && !s.is_shot() && !s.is_ui() && !s.is_fx()).collect(),
        "fx" => SCENARIOS.iter().filter(|s| s.is_fx()).collect(),
        "io" => SCENARIOS.iter().filter(|s| matches!(s.action, Action::FileIo)).collect(),
        "shots" => SCENARIOS.iter().filter(|s| matches!(s.action, Action::Shot(..) | Action::StrokeShot(..))).collect(),
        "ui" => SCENARIOS.iter().filter(|s| s.is_ui()).collect(),
        "list" => {
            println!("groups: quick (<= 4096 px, no shots/ui/fx), full (all but shots/ui), io, shots, ui, fx (effect previews)\nscenarios:");
            for s in SCENARIOS {
                println!("  {:<20} {:>5} px, {} layers, {:>4.1} s, zoom x{:<4}  {:?}", s.name, s.canvas, s.layers, s.seconds, s.zoom_rel, ActionName(s.action));
            }
            std::process::exit(0);
        }
        list => {
            let names: Vec<&str> = list.split(',').map(str::trim).collect();
            SCENARIOS.iter().filter(|s| names.contains(&s.name)).collect()
        }
    };
    // INKU_BENCH_REPEAT=N: the whole list N times over (interleaved, so a slow patch of the
    // machine hits every scenario alike); the report ends with each scenario's median.
    let repeat = std::env::var("INKU_BENCH_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 20);
    let picked: Vec<&Scenario> = (0..repeat).flat_map(|_| picked.iter().copied()).collect();
    (!picked.is_empty()).then_some(picked)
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

fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() as f32 - 1.0) * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

fn describe(label: &str, values: &[f32]) -> String {
    if values.is_empty() {
        return format!("  {label:<18} -\n");
    }
    let mut v = values.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    let avg = v.iter().sum::<f32>() / v.len() as f32;
    format!(
        "  {label:<18} avg {avg:7.2}  p50 {:7.2}  p95 {:7.2}  p99 {:7.2}  max {:7.2} ms  (n={})\n",
        percentile(&v, 0.5),
        percentile(&v, 0.95),
        percentile(&v, 0.99),
        v[v.len() - 1],
        v.len()
    )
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
        if matches!(sc.action, Action::FileIo) {
            let text = file_io(canvas, sc.canvas, sc.layers);
            let _ = writeln!(self.report, "\n[{}] {}x{} px, {} layers, save + open\n{text}", sc.name, sc.canvas, sc.canvas, sc.layers);
            self.seeded = None; // (the canvas holds the synthetic drawing now)
        }
        // (The effect scenarios need a layer with both paint and empty pixels: an earlier
        // scenario may have kept an effect that left none, so they always start from fresh content.)
        let fresh = matches!(sc.action, Action::EffectZoom | Action::EffectLevels | Action::EffectPreview(..) | Action::ZoomLevels | Action::ZoomLevelsFull);
        let need_new = fresh || self.seeded != Some((sc.canvas, sc.layers));
        if need_new {
            self.seeded = Some((sc.canvas, sc.layers));
            canvas.new_blank(sc.canvas, sc.canvas);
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
            _ => {
                canvas.bench_orient(0.0, false, false);
                canvas.bench_view(sc.zoom_rel, 0.5, 0.5);
            }
        }
        if let Action::StrokeShot(size) = sc.action {
            canvas.bench_tool(Tool::Pen, size);
            canvas.set_color((240, 170, 30));
        } else if let Action::Stroke(tool, size) = sc.action {
            canvas.bench_tool(tool, size);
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
        if matches!(sc.action, Action::Transform) {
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
        if self.samples.steps % 16 == 0 {
            if let Some(now) = crate::perf::process_vram_bytes() {
                self.samples.vram_peak = Some(self.samples.vram_peak.unwrap_or(0).max(now));
            }
        }
        self.samples.steps += 1;
        let (w, h) = (canvas.width() as f64, canvas.height() as f64);
        let (cx, cy) = (w * 0.5, h * 0.5);
        match sc.action {
            Action::Static | Action::Shot(..) | Action::FileIo => canvas.queue_draw(),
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
                                Err(e) => format!("  {label}: screenshot failed: {e}"),
                            };
                            let _ = writeln!(self.report, "{line}");
                        }
                    }
                }
            }
            Action::PanFullscreen => {
                let a = t * 1.6;
                canvas.bench_view(sc.zoom_rel, 0.5 + 0.18 * a.cos(), 0.5 + 0.18 * a.sin());
            }
            Action::Transform => {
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
                            Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.iter().any(|&p| p == 0) => {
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
                            Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.iter().any(|&p| p == 0) => {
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
                let total = (sc.seconds * self.refresh_hz) as u64;
                if let Some((id, (w, h, px))) = self.effect.as_ref() {
                    if k % 20 == 0 && k < total * 2 / 3 {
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
                if phase < 60 && phase % 3 == 0 {
                    canvas.bench_wheel(1.0, vw * at, vh * (1.0 - at));
                } else if (60..90).contains(&phase) {
                    let a = k as f64 * 0.21 + (k / 150) as f64;
                    canvas.bench_pan_by(a.cos() * 37.0, a.sin() * 23.0);
                } else if (90..150).contains(&phase) && phase % 3 == 0 {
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
                    let notches = if (k / 4) % 2 == 0 { -1.5 } else { 1.5 };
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
            Action::Stroke(..) => {
                // Strokes of 0.8 s with a short lift between them.
                const LEN: f64 = 0.8;
                let cycle = t % (LEN + 0.1);
                let path = |s: f64| {
                    let k = self.stroke_no as f64 * 0.7;
                    (
                        cx + (s * 2.1 + k).sin() * w * 0.35,
                        cy + (s * 3.3 + k * 1.3).cos() * h * 0.3,
                        0.35 + 0.6 * (s * 5.0).sin().abs(),
                    )
                };
                if cycle < LEN {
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
                let median = if n % 2 == 0 { (v[n / 2 - 1] + v[n / 2]) * 0.5 } else { v[n / 2] };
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
                Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.iter().any(|&p| p == 0) => {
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
        if matches!(sc.action, Action::Transform) {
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

        if sc.is_shot() {
            if let Some(dir) = std::env::var_os("INKU_BENCH_SHOTS") {
                let path = std::path::PathBuf::from(dir).join(format!("{}.png", sc.name));
                match screenshot(canvas, &path) {
                    Ok(()) => {
                        // Beside it: the canvas's corners on screen, so a comparison can leave out
                        // the living background (it moves on its own, differently every run).
                        let corners = canvas.bench_canvas_corners();
                        let text: String = corners.iter().map(|(x, y)| format!("{x:.2} {y:.2}\n")).collect();
                        let _ = std::fs::write(path.with_extension("canvas"), text);
                        let _ = writeln!(self.report, "\n[{}] screenshot saved to {}", sc.name, path.display());
                    }
                    Err(e) => {
                        let _ = writeln!(self.report, "\n[{}] screenshot failed: {e}", sc.name);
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
        let p99 = |v: &[f32]| {
            let mut v = v.to_vec();
            v.sort_by(|a, b| a.total_cmp(b));
            percentile(&v, 0.99)
        };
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
        let _ = writeln!(
            self.report,
            "  holes: {} frames had visible tiles with nothing to show ({} tiles); {} frames fell back to the CPU picture\n  GPU strokes verified: {} resident tiles, {} pixels differ from the document; frames verified: {} tiles, {} wrong\n  gpu: {} submits, wait {:.1} ms, readback {:.1} MB, tile uploads {} ({:.1} MB); mips {} tiles ({} on the CPU) in {:.1} ms; textures {} ({:.1} MB); canvas composites {} (wait avg {:.2} ms)",
            holes.0,
            holes.1,
            holes.2,
            after.verified_tiles - before.verified_tiles,
            after.verify_mismatches - before.verify_mismatches,
            after.frame_tiles_verified - before.frame_tiles_verified,
            after.frame_tiles_wrong - before.frame_tiles_wrong,
            after.gpu_submits - before.gpu_submits,
            (after.gpu_wait_us - before.gpu_wait_us) as f64 / 1000.0,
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
        if crate::canvas::VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            // (A spread-out sample on big drawings: reading every tile back takes long.)
            let (tiles, differing) = canvas.bench_verify_resident(2048);
            let _ = writeln!(self.report, "  resident tiles verified: {tiles} tiles, {differing} pixels differ from the document");
        }
        let _ = writeln!(
            self.report,
            "  memory: process {}; VRAM peak {} (now {}); {}",
            crate::perf::rss_bytes().map_or("?".into(), crate::perf::format_bytes),
            s.vram_peak.map_or("?".into(), crate::perf::format_bytes),
            crate::perf::process_vram_bytes().map_or("?".into(), crate::perf::format_bytes),
            canvas.bench_memory()
        );
    }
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
            Action::Shot(angle, fx, fy) => write!(f, "screenshot, turned {angle:.0}°, mirrored {fx}/{fy}"),
            Action::PanFullscreen => write!(f, "pan, fullscreen"),
            Action::Transform => write!(f, "transform drag"),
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
/// file code; report time, file size and the peak memory of each step.
fn file_io(canvas: &InkCanvas, size: i32, layers: usize) -> String {
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut out = String::new();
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
    let saved = crate::io::save_jxl_shared_with_ticket(crate::io::begin_save(&path), export.image);
    let save_ms = started.elapsed().as_secs_f64() * 1000.0;
    let save_peak = peak_rss().unwrap_or(0);
    let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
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
    let _ = writeln!(
        out,
        "  open   {open_ms:8.0} ms   peak memory +{:.2} GB{}",
        gb(open_peak.saturating_sub(base)),
        loaded.as_ref().err().map_or(String::new(), |e| format!("   FAILED: {e}"))
    );
    if let Ok(loaded) = loaded {
        let started = std::time::Instant::now();
        canvas.replace(loaded.data);
        let _ = writeln!(out, "  replace {:7.0} ms (the opened drawing becomes the canvas)", started.elapsed().as_secs_f64() * 1000.0);
    }
    let _ = std::fs::remove_file(&path);
    out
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
    let dir = std::env::var_os("INKU_BENCH_SHOTS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| glib::user_cache_dir().join("inku").join("shots"));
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

fn out_path() -> std::path::PathBuf {
    if let Some(p) = std::env::var_os("INKU_BENCH_OUT") {
        return p.into();
    }
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    base.join("inku").join(format!("bench-{secs}.txt"))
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
    }));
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
            r.refresh_hz = crate::refresh_hz(&window).unwrap_or(60.0);
            let hz = r.refresh_hz;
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
                        if let (Some(begin), Some((draw_start, draw_end))) = (r.frame_begin, crate::perf::last_draw_span()) {
                            let ms = |d: std::time::Duration| d.as_secs_f32() * 1000.0;
                            r.samples.cpu_ms.push(ms(end - begin));
                            // (Only frames that drew the canvas split around it.)
                            if draw_start >= begin {
                                r.samples.before_ms.push(ms(draw_start - begin));
                                r.samples.after_ms.push(ms(end - draw_end));
                            }
                        }
                        if let Some(input) = r.pending_input_ms.take() {
                            r.samples.input_ms.push(input);
                        }
                        r.samples.counters.push(clock.frame_counter());
                    }
                }
                r.last_paint = Some(now);
            });
        }

        // Update side: the scripted input, once per frame.
        let (app2, window2) = (app.clone(), window.clone());
        canvas.add_tick_callback(move |canvas, clock| {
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
                    let report = std::mem::take(&mut r.report);
                    drop(r);
                    println!("{report}");
                    let path = out_path();
                    if let Some(dir) = path.parent() {
                        let _ = std::fs::create_dir_all(dir);
                    }
                    match std::fs::write(&path, &report) {
                        Ok(()) => eprintln!("inku bench: report written to {}", path.display()),
                        Err(e) => eprintln!("inku bench: could not write {}: {e}", path.display()),
                    }
                    window2.set_visible(false);
                    app2.quit();
                    return glib::ControlFlow::Break;
                }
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
