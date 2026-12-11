//! The canvas widget: GPU rendering + all pointer input.
//!
//! Rendering
//!   Each visible tile is prefiltered with a GPU Lanczos3 mip pass when zoomed out, then sampled
//!   linearly by GSK. At 100% zoom and above pixels stay hard, never blurred. The view can be rolled; at the cardinal directions the
//!   tiles are snapped to whole device pixels, in between they are drawn in canvas space and
//!   rotated by GSK. Only tiles that changed since the last frame are re-uploaded. Nothing is redrawn while
//!   idle, and a redraw is requested at most once per frame by GTK's frame clock,
//!   so the display runs at the monitor's refresh rate.
//!
//! Input (the zig-zag fix)
//!   GTK compresses pointer/pen motion: if the hardware reports 5 samples in one
//!   frame, a normal handler sees only the last one and the stroke becomes a
//!   polyline of frame-sized segments. This widget uses an EventControllerLegacy
//!   and reads `Event::history()` (the samples compressed away, with their own
//!   pressure) so every hardware sample reaches the stroke, in order.
//!   Pen, mouse and middle-button pan share this one path. A gesture belongs to the device
//!   (and pen end) that started it: other pointers cannot move, end or restart it.

use crate::{
    doc::{self, Clip, LayerInfo, LayerStack, LiftError},
    raster::{round_outline, IRect},
    select::Selection,
    brush::{preset::BrushPreset, program::BrushProgram, tip::brush_px, Stroke},
    tool::{Settings, Tool, MIN_OPACITY},
    transform::{Drag, Handle, Hit, Transform, Xf},
    view::{View, MAX_ZOOM},
};
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*, subclass::prelude::*};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

/// A mouse is ignored (while idle) for this long after the pen last moved or hovered.
pub(crate) const PEN_PRIORITY_US: i64 = 800_000;
const ZOOM_SPEED: f64 = 0.2; // per wheel notch, exponential
const BRUSH_SPEED: f64 = 0.1; // Ctrl+wheel, per notch, exponential
const ROLL_STEP: f64 = 5.0; // Ctrl+Shift+wheel, degrees per notch
/// Ctrl+Alt+drag brush resize: how far (screen px) the pointer travels from the brush's centre
/// to go from the smallest to the biggest brush. A share of the window, within these bounds.
const RESIZE_SPAN_MIN: f64 = 140.0;
const RESIZE_SPAN_MAX: f64 = 360.0;
const RESIZE_FADE_IN: f32 = 0.14; // seconds, the guide fades in
/// Samples averaged per side for a rolled, zoomed-out view (the axis-aligned view uses GPU Lanczos3).
const ROLL_MAX_SAMPLES: usize = 8;
const FIT_MARGIN: f64 = 12.0; // screen px kept free around the canvas when fitting
const BACKDROP: (f32, f32, f32) = (0.13, 0.13, 0.14);
/// The notice when something would change a hidden layer: its pixels are never touched, since
/// what was done to them could not be seen.
const HIDDEN_LAYER: &str = "This layer is hidden: show it to change it";

/// What transparent canvas looks like (just above the backdrop, so the canvas stays visible).
pub(crate) const TRANSPARENT: (f32, f32, f32) = (0.20, 0.20, 0.215);
/// How long (ms) the right button must be held before the temporary eyedropper arms. A plain
/// right-click (which opens the colour wheel on release) is well under this.
const RIGHT_HOLD_MS: u64 = 300;
/// The eyedropper's label and ring fade in over this long (seconds) once it arms.
const PICKER_FADE_IN: f32 = 0.14;
/// The checkerboard shown on transparent canvas: the size of a square (screen pixels), how
/// strongly the light and the dark squares show at the brightest moment (opacity of white / of
/// black), and how long one full breath (in and out) takes. It never stops: it swells and
/// ebbs in one slow, even motion, and at the dimmest moment it is gone, so the canvas can be
/// seen as it will render.
const CHECKER_CELL: f32 = 14.0;
pub(crate) const CHECKER_LIGHT: f32 = 0.045;
pub(crate) const CHECKER_DARK: f32 = 0.12;
const CHECKER_PERIOD_S: f64 = 12.0;
/// Set by the benchmark: at the end of every GPU stroke, check its resident tiles against the
/// document (see `TileTextureCache::gpu_verify_ahead`; slow, testing only).
pub(crate) static VERIFY_GPU_STROKES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by the benchmark: every GPU frame's tile slots are read back and compared with the
/// pictures the CPU builds from the document (see `TileTextureCache::gpu_verify_frame`; very
/// slow, testing only).
pub(crate) static VERIFY_FRAMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(crate) static VERIFY_COMPOSITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static VERIFY_BAD_COMPOSITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set by the benchmark's screenshot scenarios: time-driven decoration holds still.
pub(crate) static FROZEN_CLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// 0 (checkerboard invisible) .. 1 (fully shown) at time `now_us`: a plain cosine, so it is
/// always moving, eases at both turning points and has no flat stretch anywhere. The dock's
/// thumbnails (thumb.rs) breathe on the same clock.
pub(crate) fn checker_fade(now_us: i64) -> f32 {
    // (A benchmark's screenshots must not depend on when they were taken.)
    let now_us = if FROZEN_CLOCK.load(std::sync::atomic::Ordering::Relaxed) { 0 } else { now_us };
    let t = now_us as f64 / 1_000_000.0 / CHECKER_PERIOD_S;
    (0.5 - 0.5 * (std::f64::consts::TAU * t).cos()) as f32
}

/// The checker is drawn at one of this many fade levels, and redrawn only when the level
/// changes (at most ~67 times a second, far less near its ends): the frames in between would
/// be the same picture. With the dither (gpu_canvas's finish pass, thumb.rs) each level step
/// moves only a few pixels by one 8-bit level, so it still reads as continuous.
pub(crate) const CHECKER_LEVELS: u32 = 256;

/// The fade level (0..CHECKER_LEVELS) at time `now_us`.
pub(crate) fn checker_level(now_us: i64) -> u32 {
    (checker_fade(now_us) * (CHECKER_LEVELS - 1) as f32).round() as u32
}

/// The fade (0..1) a level is drawn at.
pub(crate) fn level_fade(level: u32) -> f32 {
    level.min(CHECKER_LEVELS - 1) as f32 / (CHECKER_LEVELS - 1) as f32
}

/// Paint the checkerboard over `rect` (anchored at its top-left corner) with squares `cell` wide.
fn draw_checker(snap: &gtk::Snapshot, rect: &graphene::Rect, cell: f32, fade: f32) {
    if fade < 0.004 || cell <= 0.0 {
        return;
    }
    let (x, y) = (rect.x(), rect.y());
    let light = gdk::RGBA::new(1.0, 1.0, 1.0, CHECKER_LIGHT * fade);
    let dark = gdk::RGBA::new(0.0, 0.0, 0.0, CHECKER_DARK * fade);
    // One 2x2 tile, repeated by the GPU over the whole rectangle.
    let tile = graphene::Rect::new(x, y, 2.0 * cell, 2.0 * cell);
    snap.push_repeat(rect, Some(&tile));
    snap.append_color(&light, &graphene::Rect::new(x, y, cell, cell));
    snap.append_color(&light, &graphene::Rect::new(x + cell, y + cell, cell, cell));
    snap.append_color(&dark, &graphene::Rect::new(x + cell, y, cell, cell));
    snap.append_color(&dark, &graphene::Rect::new(x, y + cell, cell, cell));
    snap.pop();
}
/// The selection glint, always on while something is selected: a faint tint plus soft diagonal
/// bands drifting from the top-left towards the bottom-right of the *screen* (also when the
/// view is mirrored), in the spirit of Minecraft's enchantment shimmer. Several layers of
/// slightly different angle, spacing and speed slide over each other, so the pattern keeps
/// changing instead of repeating like a single moving bar. Sizes are screen pixels.
struct GlintLayer {
    tint: (f32, f32, f32),
    /// Opacity at the brightest point of a band.
    peak: f32,
    /// Distance between two bands.
    period: f32,
    /// Drift speed, px/s.
    speed: f32,
    /// Direction of travel, degrees clockwise from "right" on the screen (45 = down-right).
    angle: f32,
}
const GLINT_LAYERS: [GlintLayer; 2] = [
    GlintLayer { tint: (0.56, 0.36, 1.00), peak: 0.20, period: 280.0, speed: 34.0, angle: 40.0 },
    GlintLayer { tint: (0.30, 0.80, 1.00), peak: 0.12, period: 180.0, speed: 52.0, angle: 58.0 },
];
/// Colour of the faint tint that shows the whole selected area between the bands, and its opacity.
const GLINT_BASE: (f32, f32, f32, f32) = (0.55, 0.65, 1.0, 0.05);
/// While transforming, the selection's glint is warm (amber and coral) instead of violet and cyan,
/// so what is floating is told apart at a glance from a selection at rest.
const TRANSFORM_LAYERS: [GlintLayer; 2] = [
    GlintLayer { tint: (1.00, 0.62, 0.18), peak: 0.22, period: 280.0, speed: 34.0, angle: 40.0 },
    GlintLayer { tint: (1.00, 0.38, 0.52), peak: 0.13, period: 180.0, speed: 52.0, angle: 58.0 },
];
const TRANSFORM_BASE: (f32, f32, f32, f32) = (1.0, 0.72, 0.42, 0.06);
/// The glint fades in over this long when the selection changes.
const GLINT_FADE_IN: f32 = 0.35;
/// Stops per band: the band profile is a smooth curve, this many straight pieces approximate
/// it (enough that no kink is visible).
const GLINT_STOPS: usize = 32;
/// Marching-ants speed, screen pixels per second.
const ANTS_SPEED: f64 = 24.0;
/// Transform tool: how close (screen pixels) the pointer must be to a handle to take it, how big
/// a handle is drawn, and the shortest box edge (on screen) that still gets a handle in its middle.
const HANDLE_GRAB: f64 = 14.0;
const HANDLE_SIZE: f32 = 9.0;
const EDGE_HANDLE_MIN: f64 = 28.0;
/// How long a short message stays on screen, in microseconds.
const NOTICE_US: i64 = 2_200_000;
/// The last part of that time is a slow fade-out (and it fades in over a moment).
const NOTICE_FADE_US: i64 = 800_000;
const NOTICE_IN_US: i64 = 110_000;
/// Saying the same message again makes it hop this high (screen pixels) for this long.
const NOTICE_HOP_PX: f32 = 7.0;
const NOTICE_HOP_US: i64 = 160_000;
/// Undo / redo ripple: how long it lasts, how many are kept at once (holding Ctrl+Z only adds
/// more, each on its own clock), and its colours (below).
const PULSE_US: i64 = 560_000;
const MAX_PULSES: usize = 32;
/// Without the GPU overlay, the ripple is pre-drawn as this many frames (cross-faded while it plays).
const PULSE_FRAMES: usize = 6;
/// Size of one texel of the ripple's field on screen, and how far the ring travels, in screen
/// pixels. (The shader's `PULSE_REACH`.)
const PULSE_CELL_PX: f64 = 1.5;
const PULSE_REACH_PX: f32 = 18.0;
/// The field's signed distance (screen px) as bytes: -IN..OUT -> 0..255. (The shader's
/// `PULSE_IN` / `PULSE_OUT`.)
const PULSE_FIELD_IN: f32 = 12.0;
const PULSE_FIELD_OUT: f32 = 40.0;
/// Names each ripple's field for the GPU overlay (uploaded once, on its first frame).
static PULSE_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
/// The most texels across (before the margin) one ripple's texture gets.
const PULSE_MAX_CELLS: f64 = 192.0;
/// Each ripple is a gradient between two hues: near the changed pixels to far from them (and a
/// little across the picture). Undo runs from gold to coral pink, redo from cyan to violet.
type Rgb = (f32, f32, f32);
const UNDO_GRAD: (Rgb, Rgb) = ((1.0, 0.82, 0.28), (1.0, 0.36, 0.50));
const REDO_GRAD: (Rgb, Rgb) = ((0.28, 0.86, 1.0), (0.60, 0.42, 1.0));

/// Ease in-out, 0..1 to 0..1.
fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The inverse of `smoothstep`.
fn unsmooth(y: f32) -> f32 {
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if smoothstep(mid) < y { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

/// How opaque a notice is: `since` = microseconds since it appeared, `idle` = since it was last said.
fn notice_alpha(since: i64, idle: i64) -> f32 {
    let appear = smoothstep(since as f32 / NOTICE_IN_US as f32);
    let vanish = 1.0 - smoothstep((idle - (NOTICE_US - NOTICE_FADE_US)) as f32 / NOTICE_FADE_US as f32);
    appear * vanish
}

fn mix_rgb(a: Rgb, b: Rgb, m: f32) -> Rgb {
    (a.0 + (b.0 - a.0) * m, a.1 + (b.1 - a.1) * m, a.2 + (b.2 - a.2) * m)
}
/// The round apply / cancel buttons next to the transform box: size, gap, and padding of their pill.
const BTN: f32 = 34.0;
const BTN_GAP: f32 = 8.0;
const BTN_PAD: f32 = 6.0;
/// The accent colour of the transform tool's overlay.
const ACCENT: (f32, f32, f32) = (0.2, 0.55, 1.0);

/// The pen's colour at start-up: the near-black the pen always had.
const DEFAULT_COLOR: (u8, u8, u8) = (18, 18, 20);

/// How tile textures are reconstructed on screen. Zoomed-out textures already contain
/// GPU-generated Lanczos3 mip images, so the final GSK sampling step is linear.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum FilterMode {
    /// Lanczos3 prefiltering below 100% zoom; hard pixels at 100% and above.
    Smooth,
    /// Hard pixels at every zoom (a future setting; the benchmark measures it already).
    Nearest,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Idle,
    Draw,
    Pan,
    /// Dragging a lasso (selection tool).
    Lasso,
    /// Moving or scaling the floating picture (transform tool).
    Xform,
    /// Ctrl+Alt + press and drag: the pointer is locked in place and its movement sets the
    /// brush size (see `Resize`).
    Resize,
    /// Dragging the centre handle of an effect that has one (zoom / spin blur, twirl...).
    Centre,
    /// N held + dragging a canvas edge or corner: resizing the canvas (see `Frame`).
    Frame,
}

/// A brush resize by dragging (Ctrl+Alt + press). The brush stays put at `anchor`; the pointer's
/// movement drives a virtual knob `v` (screen px from the anchor) and the knob's distance from
/// the anchor sets the size on a logarithmic scale, from the smallest brush at the centre to
/// the biggest at `span`: away from the centre grows, towards it shrinks. The knob starts where
/// the current size says it should be, so nothing jumps when the gesture begins.
#[derive(Clone, Copy)]
struct Resize {
    tool: Tool,
    anchor: (f64, f64),
    /// Where the real pointer was at the last event (the knob moves by the difference).
    last: (f64, f64),
    v: (f64, f64),
    /// Unit vector of the knob, kept when it passes through the centre (length 0).
    dir: (f64, f64),
    span: f64,
    /// Brush size in pixels at the centre and at `span`, and the tool's base width.
    min_px: f64,
    max_px: f64,
    base: f64,
    /// `glib::monotonic_time` at the start: the guide fades in from here.
    started: i64,
    /// A pen drives it: a pen cannot be held still, so the dial (and the brush) ride under the
    /// tip instead of staying where the press was, and lifting the pen never moves the brush.
    ride: bool,
}

impl Resize {
    /// Brush size (px) for a knob distance.
    fn px_at(&self, len: f64) -> f64 {
        self.min_px * (self.max_px / self.min_px).powf((len / self.span).clamp(0.0, 1.0))
    }

    /// Knob distance for a brush size (px).
    fn len_of(&self, px: f64) -> f64 {
        self.span * ((px / self.min_px).ln() / (self.max_px / self.min_px).ln()).clamp(0.0, 1.0)
    }

    fn len(&self) -> f64 {
        self.v.0.hypot(self.v.1)
    }
}

/// Everything mutable lives here, behind one RefCell.
pub(crate) struct State {
    doc: LayerStack,
    /// Disposable GTK textures derived from the document's renderer-neutral tile storage.
    tile_cache: crate::render::TileTextureCache,
    view: View,
    view_ready: bool,
    /// The view is still the automatic "fit the window" one (until the user zooms or pans).
    fit: bool,
    last_size: (i32, i32),
    /// Tool used when the pen's eraser end isn't active. A toolbar sets this.
    tool: Tool,
    /// Size and opacity per tool (dock, Ctrl+scroll, [ and ]), indexed by `Tool::index`.
    settings: [Settings; 3],
    /// The pen's colour (the eraser has none).
    color: (u8, u8, u8),
    /// The one-shot colour picker is armed, or the right mouse button is held past its delay.
    picking: bool,
    /// A right-button press which may become either a short-click colour wheel or a held picker.
    right_down: bool,
    /// True only when the temporary picker was armed by a right-button hold (not the wheel button).
    right_picking: bool,
    /// When the eyedropper's overlay first drew (`glib::monotonic_time`), 0 while it is not up:
    /// the overlay fades in from here.
    picking_since: i64,
    /// Invalidates delayed right-hold callbacks after release/cancel/new press.
    right_generation: u64,
    /// How the canvas is scaled on screen. Smooth by default. A future setting.
    filter: FilterMode,
    /// The selection (lasso) tool is active instead of a drawing tool.
    selecting: bool,
    /// The lasso being dragged, canvas coordinates.
    lasso: Vec<(f64, f64)>,
    /// Vector paths of the selection, rebuilt when it changes.
    sel_cache: Option<SelCache>,
    /// The lasso being dragged was drawn by the GPU overlay this frame (the GSK cursor overlay
    /// then draws only the dot and the label).
    lasso_on_gpu: bool,
    /// The transform's warm glint was drawn by the GPU selection overlay this frame.
    xform_glint_on_gpu: bool,
    /// The undo / redo ripples were drawn by the GPU overlay this frame (with the selection).
    pulses_on_gpu: bool,
    /// The rolled view, resampled once and then only slid about while the view is panned
    /// (see `draw_rolled`).
    rot_cache: Option<RollBuf>,
    /// The brush cursor's outline as a node, for (size, roundness, zoom, drawing) (see `draw_cursor_round`).
    cursor_node: RefCell<Option<((i32, u64, u64, bool), gsk::RenderNode)>>,
    /// The GPU canvas's last frame: what it showed (see `gpu_frame_key`) and its texture. A frame
    /// with the same key re-uses the texture without walking the tiles at all.
    gpu_frame: Option<(Vec<u64>, gdk::Texture)>,
    hint: Hint,
    /// Hold M: the canvas is shown as values only (brightness), see `draw_scene_valued`.
    value_view: ValueView,
    /// Hold N: rule-of-thirds guides fade in over the canvas, and its edges can be dragged
    /// (see `draw_frame`). `level` is how much of the guides shows.
    frame_view: ValueView,
    /// The canvas resize being dragged (N held + an edge or corner).
    frame: Option<Frame>,
    /// The edges under the pointer while N is held (as `Frame::hx`, `hy`).
    frame_hover: Option<(i32, i32)>,
    /// The canvas changed size: the dock (largest brush) and the title want to know.
    canvas_resized: bool,
    /// The living background (backdrop.rs): None of its work runs during a gesture.
    backdrop: crate::backdrop::Backdrop,
    /// The frame clock's time of the frame being drawn (µs).
    frame_us: i64,
    /// The glint of the floating picture's outline, rebuilt only when the transform moves.
    xform_glint: RefCell<Option<((Xf, usize, usize), SelCache)>>,
    /// The transform tool (Ctrl+T) is running: the picked-up pixels float over the canvas.
    transform: Option<Transform>,
    /// An effect's pop-up is open (its preview is an open edit of one layer): nothing may draw.
    effect_active: bool,
    /// The layer as the running effect found it: what its previews are put together against
    /// (`doc::PreviewBase`), on the effect's worker thread.
    effect_base: Option<std::sync::Arc<crate::doc::PreviewBase>>,
    /// The centre of the effect being set up, as fractions (0..=1) of the canvas's width and
    /// height, for effects that have one: a handle shows there and the pen or mouse moves it.
    effect_centre: Option<(f64, f64)>,
    /// The handle was dragged here: the effect bar is told (outside the state borrow).
    centre_moved: Option<(f64, f64)>,
    /// What Ctrl+C / Ctrl+X kept (it outlives the drawing: it can be pasted into another one).
    clip: Option<Clip>,
    /// Shift is held (free, non-uniform scaling).
    shift: bool,
    /// A press on one of the round buttons (`Hit::Apply` / `Hit::Cancel`), for the widget to carry out.
    xform_action: Option<Hit>,
    /// A short message for the user: its text, when it first appeared (drives the fade-in),
    /// when it was last said (drives how long it stays) and when it was last said *again* while
    /// up (it hops, to show it heard; `glib::monotonic_time`).
    notice: Option<(String, i64, i64, i64)>,
    /// Undo / redo flashes still fading (see `Pulse`).
    pulses: Vec<Pulse>,
    mode: Mode,
    /// The Ctrl+Alt+drag brush resize in progress (`Some` exactly while `mode` is `Resize`).
    resize: Option<Resize>,
    /// The mouse pointer is locked where a resize began (Wayland), so it is still there after it.
    pointer_lock: Option<crate::pointer_lock::PointerLock>,
    button: u32, // button that started the current Draw/Pan
    space: bool,
    pan_anchor: (f64, f64), // canvas point that was under the pointer when the pan began
    pointer: (f64, f64),
    inside: bool,
    hover_eraser: bool,
    /// When a pen last said anything (`glib::monotonic_time`), 0 if never: a mouse that moves
    /// just after is not allowed to drag the cursor away from the pen.
    pen_seen: i64,
    /// The device (and pen end) that started the running gesture: while it runs, nothing else
    /// may move, end or restart it (a touchpad brushed by the palm, a mouse nudged beside the
    /// tablet, the pointer events some drivers send next to the pen's own). None while idle.
    owner: Option<Source>,
    /// When the owner last said anything (`glib::monotonic_time`). An owner silent for longer than
    /// `PEN_PRIORITY_US` has lost its release somewhere: another device's press may take over.
    owner_seen: i64,
    /// Time stamp (ms) of the newest sample given to the gesture, so a sample delivered twice or
    /// out of order (it happens with coalesced history) never sends the stroke back in time.
    last_sample_ms: u32,
    stroke: Option<Stroke>,
    pressure: f64,
    saved_id: u64,
}

/// One input sample in widget coordinates; pressure None = no pressure info (mouse).
type Sample = (f64, f64, Option<f64>, Axes);

/// What a sample says besides position and pressure: the pen's tilt and barrel rotation (GDK's
/// axes, in degrees as Wayland's tablet protocol reports them; `None` when the device has none)
/// and when it was taken (the event time, ms).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Axes {
    tilt: Option<(f64, f64)>,
    twist: Option<f64>,
    time: Option<f64>,
}

/// A canvas-space pen sample for the stroke.
fn pen_sample(x: f64, y: f64, pressure: f64, a: Axes) -> crate::brush::path::PenSample {
    crate::brush::path::PenSample { x, y, pressure, tilt: a.tilt, twist: a.twist, time: a.time }
}

/// Where an event comes from: a mouse-like pointer, or one end of one pen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Source {
    pen: bool,
    serial: u64,
    eraser: bool,
}

/// The selection as GSK paths (canvas coordinates), so drawing it costs no tracing per frame.
struct SelCache {
    version: u64,
    contour: gsk::Path,
    /// One closed path per lasso. Each is filled with the even-odd rule, exactly the rule that
    /// picked its pixels, so a lasso that crosses itself leaves the same holes in the glint as
    /// in the selection. (One shared path with the non-zero rule would fill those loops.)
    fills: Vec<gsk::Path>,
    /// Everything is selected (`fills` is empty then).
    all: bool,
    /// Bounding box of the selection (x0, y0, x1, y1); inverted (x0 > x1) when empty.
    bounds: (f32, f32, f32, f32),
    /// Render nodes built once and appended again every frame. GSK keeps what it rasterised for a
    /// node it sees again, while a fresh node (new fills, new strokes) is rasterised from scratch
    /// on the CPU each frame: with a selection that was most of the frame time.
    nodes: RefCell<SelNodes>,
}

/// A ripple around what one undo or redo just changed: a bright flash and a sheen on the changed
/// pixels, and a ring (and its echo) that leaves their outline, travels outwards and fades, over
/// a faint halo. All the tiles of a step are one shape, so a stroke across tiles gets one outline
/// and no seams. The signed distance to that outline is worked out once, when the step is
/// undone; the GPU overlay's shader animates it every frame (`gpu_canvas/selection.rs`).
/// Without it, the frames are drawn once into one small texture (side by side) the first time
/// it is shown and cross-faded. Each ripple has its own clock.
struct Pulse {
    id: u64,
    /// Signed distance, screen px (positive outside), per texel, and as bytes for the GPU.
    sd: Vec<f32>,
    field: Arc<Vec<u8>>,
    /// Texels across and down, the margin round the changed area, the area's span (texels).
    size: (usize, usize),
    margin: usize,
    span: f32,
    /// Screen px per texel when it was made.
    cs: f32,
    grad: (Rgb, Rgb),
    /// The field's place on the canvas: x, y, width, height.
    r: (f32, f32, f32, f32),
    /// `glib::monotonic_time` when it started.
    at: i64,
    /// The pre-drawn frames, for the GSK path (made the first time they are needed).
    baked: std::cell::OnceCell<gdk::Texture>,
}

/// `#rrggbb` of a colour, for Pango markup.
fn hex((r, g, b): (f32, f32, f32)) -> String {
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(r), c(g), c(b))
}

/// The notice's text as Pango markup, with the word "undo" or "redo" in the colour of its glint.
fn notice_markup(text: &str) -> String {
    let esc = glib::markup_escape_text(text).to_string();
    let found = [("undo", mix_rgb(UNDO_GRAD.0, UNDO_GRAD.1, 0.3)), ("redo", mix_rgb(REDO_GRAD.0, REDO_GRAD.1, 0.3))]
        .into_iter()
        .filter_map(|(w, c)| esc.find(w).map(|i| (i, w, c)))
        .min_by_key(|&(i, _, _)| i);
    match found {
        Some((i, w, c)) => format!(
            "{}<span foreground=\"{}\" weight=\"bold\">{}</span>{}",
            &esc[..i],
            hex(c),
            w,
            &esc[i + w.len()..]
        ),
        None => esc,
    }
}

/// "No source here" for `edt` (a squared distance bigger than any in a ripple's texture).
const EDT_FAR: f32 = 1.0e6;

/// Squared Euclidean distance from every cell of a `w` x `h` grid to the nearest cell that holds
/// 0 (`f` is 0 at sources, `EDT_FAR` elsewhere): the exact linear-time transform of Felzenszwalb
/// and Huttenlocher, one sweep down the columns and one along the rows.
fn edt(f: &[f32], w: usize, h: usize) -> Vec<f32> {
    fn line(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
        let n = f.len();
        let mut k = 0usize;
        v[0] = 0;
        z[0] = f32::NEG_INFINITY;
        z[1] = f32::INFINITY;
        for q in 1..n {
            loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
                if k > 0 && s <= z[k] {
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        k = 0;
        for (q, o) in out.iter_mut().enumerate() {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let dq = q as f32 - v[k] as f32;
            *o = dq * dq + f[v[k]];
        }
    }
    let n = w.max(h);
    let (mut v, mut z) = (vec![0usize; n], vec![0f32; n + 1]);
    let mut tmp = vec![0f32; n];
    let mut col = vec![0f32; h];
    let mut res = f.to_vec();
    for x in 0..w {
        for y in 0..h {
            col[y] = res[y * w + x];
        }
        line(&col, &mut tmp[..h], &mut v, &mut z);
        for y in 0..h {
            res[y * w + x] = tmp[y];
        }
    }
    for y in 0..h {
        let row: Vec<f32> = res[y * w..(y + 1) * w].to_vec();
        line(&row, &mut tmp[..w], &mut v, &mut z);
        res[y * w..(y + 1) * w].copy_from_slice(&tmp[..w]);
    }
    res
}

/// Draws the ripple of one step (see `Pulse`). `vis` is the part of the canvas on screen: only that
/// is drawn, so undoing a stroke much bigger than the window still gets fine detail where you
/// look. The changed pixels are put on a grid of small cells (finer than a canvas pixel when
/// zoomed in, never much under `PULSE_CELL_PX` on screen), every cell gets its distance to the
/// nearest changed one, and each frame turns that distance into the flash, the ring and the halo.
fn make_pulse(changes: &[doc::Change], zoom: f64, vis: (f64, f64, f64, f64), grad: (Rgb, Rgb)) -> Option<Pulse> {
    // The area to draw: what changed, cut to what is on screen.
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for ch in changes {
        x0 = x0.min(ch.r.x0);
        y0 = y0.min(ch.r.y0);
        x1 = x1.max(ch.r.x1);
        y1 = y1.max(ch.r.y1);
    }
    let (x0, y0) = (x0.max(vis.0.floor() as i32), y0.max(vis.1.floor() as i32));
    let (x1, y1) = (x1.min(vis.2.ceil() as i32), y1.min(vis.3.ceil() as i32));
    if x1 <= x0 || y1 <= y0 {
        return None; // off screen: nothing to show
    }
    let (rw, rh) = ((x1 - x0) as f64, (y1 - y0) as f64);
    let c = (PULSE_CELL_PX / zoom.max(1e-6)).max(rw.max(rh) / PULSE_MAX_CELLS) as f32; // canvas px per texel
    let cs = c * zoom as f32; // screen px per texel
    let (gw, gh) = ((rw as f32 / c).ceil() as usize, (rh as f32 / c).ceil() as usize);
    let reach = (((PULSE_REACH_PX + 10.0) / cs).ceil() as usize).clamp(1, 24); // margin for the ring and its tail
    let (tw, th) = (gw + 2 * reach, gh + 2 * reach);

    // 1. Which texels hold changed pixels.
    let mut inside = vec![false; tw * th];
    let mut any = false;
    for ch in changes {
        let (cx0, cy0, cx1, cy1) = (ch.r.x0.max(x0), ch.r.y0.max(y0), ch.r.x1.min(x1), ch.r.y1.min(y1));
        if cx1 <= cx0 || cy1 <= cy0 {
            continue;
        }
        let cw = (ch.r.x1 - ch.r.x0) as usize;
        if c <= 1.0 {
            // Finer than pixels: each texel looks at the pixel under its middle.
            let gx0 = (((cx0 - x0) as f32 / c).floor() as usize).min(gw);
            let gx1 = (((cx1 - x0) as f32 / c).ceil() as usize).min(gw);
            let gy0 = (((cy0 - y0) as f32 / c).floor() as usize).min(gh);
            let gy1 = (((cy1 - y0) as f32 / c).ceil() as usize).min(gh);
            for gy in gy0..gy1 {
                let py = y0 + ((gy as f32 + 0.5) * c) as i32;
                if py < cy0 || py >= cy1 {
                    continue;
                }
                let row = (py - ch.r.y0) as usize * cw;
                for gx in gx0..gx1 {
                    let px = x0 + ((gx as f32 + 0.5) * c) as i32;
                    if px >= cx0 && px < cx1 && ch.mask[row + (px - ch.r.x0) as usize] != 0 {
                        inside[(gy + reach) * tw + gx + reach] = true;
                        any = true;
                    }
                }
            }
        } else {
            // Coarser than pixels: a texel is lit if any pixel in it changed.
            for y in cy0..cy1 {
                let gy = (((y - y0) as f32 / c) as usize).min(gh - 1) + reach;
                let row = (y - ch.r.y0) as usize * cw;
                for x in cx0..cx1 {
                    if ch.mask[row + (x - ch.r.x0) as usize] != 0 {
                        inside[gy * tw + (((x - x0) as f32 / c) as usize).min(gw - 1) + reach] = true;
                        any = true;
                    }
                }
            }
        }
    }
    if !any {
        return None;
    }

    // 2. Signed distance to the edge of the changed shape, in texels (positive outside): the
    // exact Euclidean distance to the nearest changed texel outside, to the nearest unchanged
    // one inside. Unlike a chamfer sweep it gives perfectly round rings with no octagon corners.
    let outside_d = edt(&inside.iter().map(|&i| if i { 0.0 } else { EDT_FAR }).collect::<Vec<_>>(), tw, th);
    let inside_d = edt(&inside.iter().map(|&i| if i { EDT_FAR } else { 0.0 }).collect::<Vec<_>>(), tw, th);
    let sd: Vec<f32> = (0..tw * th)
        .map(|i| if inside[i] { 0.5 - inside_d[i].sqrt() } else { outside_d[i].sqrt() - 0.5 })
        .collect();

    // In screen px from here on, and as bytes for the GPU's field.
    let sd: Vec<f32> = sd.into_iter().map(|d| d * cs).collect();
    let field: Vec<u8> = sd
        .iter()
        .map(|&d| (((d + PULSE_FIELD_IN) / (PULSE_FIELD_IN + PULSE_FIELD_OUT)).clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let r = (x0 as f32 - reach as f32 * c, y0 as f32 - reach as f32 * c, tw as f32 * c, th as f32 * c);
    Some(Pulse {
        id: PULSE_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        sd,
        field: Arc::new(field),
        size: (tw, th),
        margin: reach,
        span: (gw + gh).max(1) as f32,
        cs,
        grad,
        r,
        at: glib::monotonic_time(),
        baked: std::cell::OnceCell::new(),
    })
}

impl Pulse {
    /// The frames side by side, for the GSK path. Everything is a smooth function of the signed
    /// distance in screen pixels, so the texture holds no hard edges for the stretching to show.
    fn bake(&self) -> gdk::Texture {
        let (tw, th) = self.size;
        let (reach, cs, grad) = (self.margin, self.cs, self.grad);
        let sigma = 1.4_f32.max(0.7 * cs); // ring half-thickness
        let feather = 1.2_f32.max(0.8 * cs); // softness of the flash's edge
        let aw = tw * PULSE_FRAMES;
        let mut bytes = vec![0u8; aw * th * 4];
        let span = self.span;
        for k in 0..PULSE_FRAMES {
            let u = k as f32 / (PULSE_FRAMES - 1) as f32;
            let rho = 1.2 + (PULSE_REACH_PX - 1.2) * (1.0 - (1.0 - u).powi(3)); // the ring travels out, easing off
            let ring_amp = 0.9 * (1.0 - u).powf(1.6);
            let core_amp = 0.5 * (1.0 - u / 0.35).max(0.0).powi(2); // the flash is gone in a third of the time
            let halo_amp = 0.16 * (1.0 - u) * (1.0 - u);
            for y in 0..th {
                for x in 0..tw {
                    let ds = self.sd[y * tw + x];
                    let t = (ds - rho) / sigma;
                    let f = (0.5 - ds / (2.0 * feather)).clamp(0.0, 1.0);
                    let core = core_amp * f * f * (3.0 - 2.0 * f);
                    let ring = ring_amp * (-0.5 * t * t).exp() + halo_amp * (-ds.max(0.0) / 7.0).exp();
                    // Hue: near -> far colour with the distance from the shape, shifted a little
                    // along the picture's diagonal.
                    let diag = ((x as f32 - reach as f32) + (y as f32 - reach as f32)) / span;
                    let m = (0.65 * (ds / (PULSE_REACH_PX + 4.0)).clamp(0.0, 1.0) + 0.35 * diag.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let base = mix_rgb(grad.0, grad.1, m);
                    let (rc, cc) = (mix_rgb(base, (1.0, 1.0, 1.0), 0.2), mix_rgb(base, (1.0, 1.0, 1.0), 0.55));
                    let a = (core + ring).min(1.0);
                    let o = (y * aw + k * tw + x) * 4;
                    if a > 0.0 {
                        let w = core / (core + ring); // share of the flash in this texel's colour
                        let col = mix_rgb(rc, cc, w);
                        bytes[o] = (col.0 * a * 255.0 + 0.5) as u8;
                        bytes[o + 1] = (col.1 * a * 255.0 + 0.5) as u8;
                        bytes[o + 2] = (col.2 * a * 255.0 + 0.5) as u8;
                        bytes[o + 3] = (a * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
        gdk::MemoryTexture::new(
            aw as i32,
            th as i32,
            gdk::MemoryFormat::R8g8b8a8Premultiplied,
            &glib::Bytes::from_owned(bytes),
            aw * 4,
        )
        .upcast::<gdk::Texture>()
    }

    /// 0..1 through the ripple, and its fade-in (it appears at once, without a pop).
    fn moment(&self, now: i64) -> (f32, f32) {
        let age = now - self.at;
        ((age as f32 / PULSE_US as f32).clamp(0.0, 1.0), (age as f32 / 25_000.0).clamp(0.0, 1.0))
    }
}

/// The bytes of a rolled picture, shared between the cache (which slides them to the next
/// picture when the view is panned) and the texture GTK uploads: no copy of either.
struct SharedBytes(Arc<Vec<u8>>);

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

/// One resampled picture of a rolled view (premultiplied RGBA, 1 texel = 1 device pixel).
struct RollPart {
    bytes: Arc<Vec<u8>>,
    tex: gdk::Texture,
}

/// What `draw_rolled` keeps: a picture a little bigger than the window, sampled for one view.
/// Panning only moves it (by whole device pixels, so it stays exact); it is resampled when the
/// roll, zoom, mirror, window or drawing change, and only its newly exposed strips are sampled
/// when the pan has carried it to the edge of what it covers.
struct RollBuf {
    /// What it was made from: `composite_stamp`, then everything about the view except the pan.
    key: (u64, [f64; 8]),
    /// The view's offset (ox, oy) the picture is "at"; the real offset can be up to half a
    /// device pixel away from it, and is followed by sliding the picture to the nearest pixel.
    anchor: (f64, f64),
    /// Where the picture's top-left lies on screen at that offset (a whole device pixel), and
    /// its size in device pixels.
    origin: (f64, f64),
    size: (usize, usize),
    /// The layers (up to the selected one while a transform floats, else all of them).
    lower: RollPart,
    /// While a transform floats: the layers above the selected one.
    above: Option<RollPart>,
}

/// The held-M value view: how much of it shows (eased in and out) and whether M is down.
/// Purely a way of looking: nothing in the document changes.
#[derive(Clone, Copy, Default)]
struct ValueView {
    held: bool,
    /// 0 (colour) .. 1 (values only).
    level: f32,
    /// When it was last stepped (`glib::monotonic_time`); 0 while at rest.
    last: i64,
}

impl ValueView {
    /// Seconds for the fade in (and out).
    const FADE: f32 = 0.16;

    /// Moves `level` towards where M wants it; true while it is still on its way.
    fn step(&mut self, now: i64) -> bool {
        let target = if self.held { 1.0 } else { 0.0 };
        if self.level == target {
            self.last = 0;
            return false;
        }
        let dt = if self.last == 0 { 1.0 / 240.0 } else { ((now - self.last) as f32 / 1_000_000.0).min(0.1) };
        self.last = now;
        let step = dt / Self::FADE;
        self.level = if self.held { (self.level + step).min(1.0) } else { (self.level - step).max(0.0) };
        true
    }

    /// Fading in or out: the frame clock should keep redrawing.
    fn moving(&self) -> bool {
        self.level != if self.held { 1.0 } else { 0.0 }
    }
}

/// A canvas resize in progress (N held, an edge or corner dragged). Nothing changes until it is
/// let go; then every layer is cut or extended to `rect` as one undo step.
#[derive(Clone, Copy)]
struct Frame {
    /// The edges that move: -1 the left / top one, 1 the right / bottom one, 0 neither.
    hx: i32,
    hy: i32,
    /// The canvas point grabbed.
    grab: (f64, f64),
    /// The canvas as it will be (x0, y0, x1, y1), in the current canvas's coordinates.
    rect: (i32, i32, i32, i32),
    /// The ratio it snapped to ("original": the canvas's own), if it did.
    snapped: Option<&'static str>,
    /// When the drag began (`glib::monotonic_time`): the popup fades in from here.
    born: i64,
}

/// Screen pixels from a canvas edge that still grab it while N is held.
const FRAME_GRAB: f64 = 12.0;
/// Screen pixels within which a dragged size snaps to a ratio, or an edge back to where it was.
const FRAME_SNAP: f64 = 10.0;
/// The ratios a canvas resize snaps to (besides the canvas's own).
const FRAME_RATIOS: [(&str, f64); 15] = [
    ("1:1", 1.0),
    ("4:3", 4.0 / 3.0),
    ("3:4", 3.0 / 4.0),
    ("3:2", 3.0 / 2.0),
    ("2:3", 2.0 / 3.0),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
    ("16:10", 16.0 / 10.0),
    ("10:16", 10.0 / 16.0),
    ("5:4", 5.0 / 4.0),
    ("4:5", 4.0 / 5.0),
    ("2:1", 2.0),
    ("1:2", 0.5),
    ("21:9", 21.0 / 9.0),
    ("9:21", 9.0 / 21.0),
];

/// Snap a dragged canvas rect (only the moving edges, `hx` / `hy` as in `Frame`): an edge near
/// where it was goes back there, and a size near a common ratio, or the canvas's own (`old`),
/// takes it exactly. `tol` is in canvas pixels. Returns the rect and the ratio it took.
fn snap_frame(rect: (i32, i32, i32, i32), hx: i32, hy: i32, old: (i32, i32), tol: f64) -> ((i32, i32, i32, i32), Option<&'static str>) {
    let (mut x0, mut y0, mut x1, mut y1) = rect;
    let (ow, oh) = old;
    let near = |a: i32, b: i32| ((a - b) as f64).abs() <= tol;
    match hx {
        -1 if near(x0, 0) => x0 = 0,
        1 if near(x1, ow) => x1 = ow,
        _ => {}
    }
    match hy {
        -1 if near(y0, 0) => y0 = 0,
        1 if near(y1, oh) => y1 = oh,
        _ => {}
    }
    let (w, h) = ((x1 - x0) as f64, (y1 - y0) as f64);
    let own = ("original", ow as f64 / oh.max(1) as f64);
    // (distance, ratio, width, height); the canvas's own ratio comes first and wins a tie.
    let mut best: Option<(f64, &'static str, i32, i32)> = None;
    for &(name, r) in std::iter::once(&own).chain(FRAME_RATIOS.iter()) {
        let mut consider = |nw: f64, nh: f64| {
            let (nw, nh) = (nw.round().max(1.0), nh.round().max(1.0));
            let d = (nw - w).abs() + (nh - h).abs();
            if d <= tol && best.map_or(true, |b| d < b.0 - 1e-9) {
                best = Some((d, name, nw as i32, nh as i32));
            }
        };
        if hx != 0 {
            consider(h * r, h); // the width moves to fit the height
        }
        if hy != 0 {
            consider(w, w / r); // the height moves to fit the width
        }
    }
    let Some((_, name, nw, nh)) = best else { return ((x0, y0, x1, y1), None) };
    match hx {
        -1 => x0 = x1 - nw,
        1 => x1 = x0 + nw,
        _ => {}
    }
    match hy {
        -1 => y0 = y1 - nh,
        1 => y1 = y0 + nh,
        _ => {}
    }
    ((x0, y0, x1, y1), Some(name))
}

/// Keep the moving edges of `rect` so the canvas is 1 to `io::MAX_DIM` pixels each way.
fn clamp_frame(rect: (i32, i32, i32, i32), hx: i32, hy: i32) -> (i32, i32, i32, i32) {
    let max = crate::io::MAX_DIM as i32;
    let (mut x0, mut y0, mut x1, mut y1) = rect;
    match hx {
        -1 => x0 = x0.clamp(x1 - max, x1 - 1),
        1 => x1 = x1.clamp(x0 + 1, x0 + max),
        _ => {}
    }
    match hy {
        -1 => y0 = y0.clamp(y1 - max, y1 - 1),
        1 => y1 = y1.clamp(y0 + 1, y0 + max),
        _ => {}
    }
    (x0, y0, x1, y1)
}

/// `a` with `b` taken out, as up to four rectangles (x0, y0, x1, y1).
fn rect_minus(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> Vec<(f64, f64, f64, f64)> {
    let mut out = Vec::new();
    let mut push = |r: (f64, f64, f64, f64)| {
        if r.2 > r.0 && r.3 > r.1 {
            out.push(r);
        }
    };
    let (iy0, iy1) = (a.1.max(b.1), a.3.min(b.3));
    push((a.0, a.1, a.2, b.1.min(a.3))); // above
    push((a.0, b.3.max(a.1), a.2, a.3)); // below
    if iy1 > iy0 {
        push((a.0, iy0, b.0.min(a.2), iy1)); // left
        push((b.2.max(a.0), iy0, a.2, iy1)); // right
    }
    out
}

/// A size's ratio in words: "16:9" when it reduces to small numbers, else "1.78:1".
fn ratio_words(w: i32, h: i32) -> String {
    fn gcd(a: i32, b: i32) -> i32 {
        if b == 0 { a.max(1) } else { gcd(b, a % b) }
    }
    let g = gcd(w, h);
    if w / g <= 32 && h / g <= 32 {
        format!("{}:{}", w / g, h / g)
    } else {
        format!("{:.2}:1", w as f64 / h.max(1) as f64)
    }
}

/// The system cursor for dragging something along screen direction (dx, dy).
fn arrow_cursor(dx: f64, dy: f64) -> &'static str {
    let deg = dy.atan2(dx).to_degrees().rem_euclid(180.0);
    if deg < 22.5 || deg >= 157.5 {
        "ew-resize"
    } else if deg < 67.5 {
        "nwse-resize"
    } else if deg < 112.5 {
        "ns-resize"
    } else {
        "nesw-resize"
    }
}

/// One straight line between screen points `width` px wide (as an edge of `line_loop`).
fn line(snap: &gtk::Snapshot, a: (f64, f64), b: (f64, f64), width: f32, color: &gdk::RGBA) {
    let (dx, dy) = ((b.0 - a.0) as f32, (b.1 - a.1) as f32);
    let len = dx.hypot(dy);
    if len < 0.5 {
        return;
    }
    snap.save();
    snap.translate(&graphene::Point::new(a.0 as f32, a.1 as f32));
    snap.rotate(dy.atan2(dx).to_degrees());
    let h = width * 0.5;
    snap.append_color(color, &graphene::Rect::new(-h, -h, len + width, width));
    snap.restore();
}

/// The off-screen direction hint's state (see `draw_offscreen_hint`).
#[derive(Clone, Copy, Default)]
struct Hint {
    /// How much of it shows now, 0..1 (eased towards what the distance asks for).
    level: f32,
    /// When it was last drawn (`glib::monotonic_time`); 0 while it is not showing.
    last: i64,
    /// 0 = just out of view .. 1 = very far.
    far: f32,
    /// How far the canvas is from the window now (screen px; 0 while any of it is in).
    gap: f32,
    /// Showing or fading: the frame clock should keep redrawing.
    live: bool,
    /// This frame's light went out with the GPU overlay (else the GSK fallback draws it).
    on_gpu: bool,
}

impl Hint {
    /// Peak strength of the light now (its slow breath included).
    fn strength(&self, now: i64) -> f32 {
        // A very slow breath, like the glint's: it never quite holds still, never draws the eye.
        let breath = 0.92 + 0.08 * ((now as f64 / 1_000_000.0) * std::f64::consts::TAU / 3.5).sin() as f32;
        0.26 * self.level * (0.65 + 0.35 * self.far) * breath
    }

    /// How far into the window the light reaches (screen px): a little further when far away.
    fn spread(&self) -> f32 {
        220.0 + 80.0 * self.far
    }
}

#[derive(Default)]
struct SelNodes {
    /// Every lasso filled, opaque: the glint's mask.
    mask: Option<gsk::RenderNode>,
    /// The zoom the ants nodes were built for (the line widths and dashes are in screen pixels).
    zoom: f32,
    /// The marching ants (white line + black dashes), one node per step of the animation.
    ants: Vec<Option<gsk::RenderNode>>,
}

/// The marching ants repeat every `ANTS_PERIOD` screen pixels; the animation is cut into this
/// many steps (half a pixel each: still smooth, and each step is rasterised only once).
const ANTS_PERIOD: f64 = 12.0;
const ANTS_STEPS: usize = 24;

impl SelCache {
    fn new(version: u64, contour: gsk::Path, fills: Vec<gsk::Path>, all: bool, bounds: (f32, f32, f32, f32)) -> Self {
        SelCache { version, contour, fills, all, bounds, nodes: RefCell::new(SelNodes::default()) }
    }

    /// The glint's mask (all lassos, even-odd each), built on first use.
    fn mask_node(&self) -> Option<gsk::RenderNode> {
        let mut n = self.nodes.borrow_mut();
        if n.mask.is_none() {
            let s = gtk::Snapshot::new();
            let opaque = gdk::RGBA::new(1.0, 1.0, 1.0, 1.0);
            for path in &self.fills {
                s.append_fill(path, gsk::FillRule::EvenOdd, &opaque);
            }
            n.mask = s.to_node();
        }
        n.mask.clone()
    }

    /// The marching ants at animation step `step` for zoom `z`, built on first use.
    fn ants_node(&self, z: f32, step: usize) -> Option<gsk::RenderNode> {
        let mut n = self.nodes.borrow_mut();
        if n.zoom != z || n.ants.len() != ANTS_STEPS {
            n.zoom = z;
            n.ants = vec![None; ANTS_STEPS];
        }
        let step = step % ANTS_STEPS;
        if n.ants[step].is_none() {
            let s = gtk::Snapshot::new();
            let width = 1.5 / z;
            s.append_stroke(&self.contour, &gsk::Stroke::new(width), &gdk::RGBA::new(1.0, 1.0, 1.0, 0.95));
            let black = gsk::Stroke::new(width);
            let dash = 6.0 / z;
            black.set_dash(&[dash, dash]);
            black.set_dash_offset((step as f64 * ANTS_PERIOD / ANTS_STEPS as f64) as f32 / z);
            s.append_stroke(&self.contour, &black, &gdk::RGBA::new(0.0, 0.0, 0.0, 0.95));
            n.ants[step] = s.to_node();
        }
        n.ants[step].clone()
    }
}

fn build_sel_cache(sel: &Selection, cw: i32, ch: i32) -> SelCache {
    let contour = gsk::PathBuilder::new();
    for poly in sel.contour() {
        if let Some(&(x0, y0)) = poly.first() {
            contour.move_to(x0, y0);
            for &(x, y) in &poly[1..] {
                contour.line_to(x, y);
            }
        }
    }
    let mut fills = Vec::new();
    let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    if sel.is_all() {
        b = (0.0, 0.0, cw as f32, ch as f32);
    } else {
        for poly in sel.shapes() {
            let Some(&(x0, y0)) = poly.first() else { continue };
            let fill = gsk::PathBuilder::new();
            fill.move_to(x0, y0);
            for &(x, y) in poly {
                fill.line_to(x, y);
                b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
            }
            fill.close();
            fills.push(fill.to_path());
        }
    }
    SelCache::new(sel.version(), contour.to_path(), fills, sel.is_all(), b)
}

/// Enter canvas coordinates: until the matching `snap.restore()`, (x, y) is canvas pixel (x, y)
/// (rolled, mirrored and zoomed the way the view says).
/// The brush cursor's lines: a white line with a dark halo just outside it, so at least one of
/// the two stands out on any colour. The halo is translucent: it separates without looking heavy.
const CURSOR_LINE: gdk::RGBA = gdk::RGBA::new(1.0, 1.0, 1.0, 0.95);
const CURSOR_HALO: gdk::RGBA = gdk::RGBA::new(0.0, 0.0, 0.0, 0.55);
/// The same lines while a stroke is down: the accent, over a stronger halo, so every press shows
/// it registered even when the stroke changes nothing visible (white on white, say).
const CURSOR_LINE_DRAWING: gdk::RGBA = gdk::RGBA::new(ACCENT.0, ACCENT.1, ACCENT.2, 1.0);
const CURSOR_HALO_DRAWING: gdk::RGBA = gdk::RGBA::new(0.0, 0.0, 0.0, 0.8);
/// From this zoom (screen pixels per canvas pixel) the pixel under the pointer is drawn filled
/// and outlined; below it, a dot stands in for it.
const CURSOR_PIXEL_ZOOM: f64 = 4.0;
/// The centre marker drawn below that zoom (see `draw_cursor_dot`): its size as a share of the
/// footprint on screen, its largest size, and the size below which it is left out (logical px).
const CURSOR_MARK_SHARE: f64 = 0.3;
const CURSOR_MARK_MAX: f64 = 9.0;
const CURSOR_MARK_MIN: f64 = 6.0;

/// How the brush cursor fills the pixel under the pointer (see `cursor_fill`).
enum CursorFill {
    Color(gdk::RGBA),
    Checker,
    Empty,
}

fn enter_canvas_space(snap: &gtk::Snapshot, v: &View) {
    snap.save();
    snap.translate(&graphene::Point::new(v.ox as f32, v.oy as f32));
    snap.rotate(v.angle as f32);
    snap.scale(v.sx() as f32, v.sy() as f32);
}

/// A filled rounded rectangle.
/// A closed polygon outline (screen points) `width` px wide, optionally dashed (on, off), made of
/// turned rectangles: GSK draws those on the GPU, where a stroked path is rasterised on the CPU
/// over its whole bounding box. Each edge reaches half the width past its ends, so corners close.
fn line_loop(snap: &gtk::Snapshot, pts: &[(f64, f64)], width: f32, dash: Option<(f32, f32)>, color: &gdk::RGBA) {
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        let (dx, dy) = ((b.0 - a.0) as f32, (b.1 - a.1) as f32);
        let len = dx.hypot(dy);
        if len < 0.5 {
            continue;
        }
        snap.save();
        snap.translate(&graphene::Point::new(a.0 as f32, a.1 as f32));
        snap.rotate(dy.atan2(dx).to_degrees());
        let h = width * 0.5;
        match dash {
            None => snap.append_color(color, &graphene::Rect::new(-h, -h, len + width, width)),
            Some((on, off)) => {
                let mut x = 0.0;
                while x < len {
                    snap.append_color(color, &graphene::Rect::new(x, -h, on.min(len - x), width));
                    x += on + off;
                }
            }
        }
        snap.restore();
    }
}

fn rounded(snap: &gtk::Snapshot, r: graphene::Rect, radius: f32, fill: &gdk::RGBA) {
    snap.push_rounded_clip(&gsk::RoundedRect::from_rect(r, radius));
    snap.append_color(fill, &r);
    snap.pop();
}

/// The look of every floating panel: dark, rounded, a soft shadow and a hairline edge.
fn card(snap: &gtk::Snapshot, r: graphene::Rect, radius: f32) {
    let rr = gsk::RoundedRect::from_rect(r, radius);
    snap.append_outset_shadow(&rr, &gdk::RGBA::new(0.0, 0.0, 0.0, 0.35), 0.0, 4.0, 0.0, 14.0);
    rounded(snap, r, radius, &gdk::RGBA::new(0.11, 0.12, 0.14, 0.92));
    let edge = || gdk::RGBA::new(1.0, 1.0, 1.0, 0.10);
    snap.append_border(&rr, &[1.0; 4], &[edge(), edge(), edge(), edge()]);
}

/// Does handle `h` exist on a box whose edges look `across` (horizontal) and `down` (vertical)
/// pixels long on screen? The middle handle of a very short edge would sit on its corners.
fn handle_shown(h: Handle, across: f64, down: f64) -> bool {
    h.is_corner() || (h.hx == 0 && across >= EDGE_HANDLE_MIN) || (h.hy == 0 && down >= EDGE_HANDLE_MIN)
}

impl State {
    fn new() -> Self {
        // The start-up canvas is a new drawing as Settings make it (size and paper colour).
        let (dw, dh) = crate::settings::canvas_size();
        let doc = LayerStack::with_paper(dw, dh, crate::settings::paper_colour());
        let saved_id = doc.state_id();
        let settings = crate::tool::default_settings();
        State {
            doc,
            tile_cache: crate::render::TileTextureCache::default(),
            view: View::new(dw as f64, dh as f64),
            view_ready: false,
            fit: true,
            last_size: (0, 0),
            tool: Tool::Pen,
            settings,
            color: DEFAULT_COLOR,
            picking: false,
            right_down: false,
            right_picking: false,
            right_generation: 0,
            picking_since: 0,
            filter: FilterMode::Smooth,
            selecting: false,
            lasso: Vec::new(),
            sel_cache: None,
            lasso_on_gpu: false,
            xform_glint_on_gpu: false,
            pulses_on_gpu: false,
            hint: Hint::default(),
            value_view: ValueView::default(),
            frame_view: ValueView::default(),
            frame: None,
            frame_hover: None,
            canvas_resized: false,
            backdrop: crate::backdrop::Backdrop::new(),
            frame_us: 0,
            xform_glint: RefCell::new(None),
            rot_cache: None,
            gpu_frame: None,
            cursor_node: RefCell::new(None),
            transform: None,
            effect_active: false,
            effect_base: None,
            effect_centre: None,
            centre_moved: None,
            clip: None,
            shift: false,
            xform_action: None,
            notice: None,
            pulses: Vec::new(),
            mode: Mode::Idle,
            resize: None,
            pointer_lock: None,
            button: 0,
            space: false,
            pan_anchor: (0.0, 0.0),
            pointer: (0.0, 0.0),
            inside: false,
            hover_eraser: false,
            pen_seen: 0,
            owner: None,
            owner_seen: 0,
            last_sample_ms: 0,
            stroke: None,
            pressure: 0.0,
            saved_id,
        }
    }

    /// Smallest and largest brush-size multiplier for a tool: from a 1px brush up to one that
    /// covers the whole canvas with some margin (and no further, that would be pointless).
    /// "Brush size" is the tool's default width, i.e. what the mouse draws with. The cap is set by
    /// the canvas's diagonal, not its longest side: a round brush's diameter must span the
    /// diagonal for one dab in the middle to reach all four corners.
    fn scale_range(&self, tool: Tool) -> (f64, f64) {
        let base = tool.style().default_width;
        let diagonal = (self.doc.width() as f64).hypot(self.doc.height() as f64);
        let limit = (diagonal * 1.1 + 32.0).max(base);
        (1.0 / base, limit / base)
    }

    fn set_scale(&mut self, tool: Tool, k: f64) {
        let (lo, hi) = self.scale_range(tool);
        let next = k.clamp(lo, hi);
        if self.settings[tool.index()].scale != next {
            self.settings[tool.index()].scale = next;
            crate::settings::save_tool_settings(self.settings);
        }
    }

    /// The tool's style at its current brush size and opacity.
    fn style(&self, tool: Tool) -> BrushProgram {
        let (lo, hi) = self.scale_range(tool); // a smaller canvas may have lowered the cap
        let s = self.settings[tool.index()];
        let style = tool.style().scaled(s.scale.clamp(lo, hi)).with_opacity(s.opacity).with_preset(&s.brush);
        // (The Blend tool can load the colour into its paint too: `BrushPreset::colour`.)
        if matches!(tool, Tool::Pen | Tool::Blend) { style.with_color(self.color) } else { style }
    }

    /// Colour picker: take the colour *and the opacity* under screen point (x, y). Picking means
    /// "paint with this", so the pen comes back, with the picked colour and opacity. Off the
    /// canvas it does nothing.
    fn pick_at(&mut self, x: f64, y: f64) -> bool {
        let Some((rgb, alpha)) = self.rgba_at(x, y) else { return false };
        self.color = rgb;
        let opacity = (alpha as f64 / 255.0).clamp(MIN_OPACITY, 1.0);
        if self.settings[Tool::Pen.index()].opacity != opacity {
            self.settings[Tool::Pen.index()].opacity = opacity;
            crate::settings::save_tool_settings(self.settings);
        }
        self.picking = false;
        self.right_picking = false;
        self.tool = Tool::Pen;
        self.selecting = false;
        true
    }

    /// The canvas pixel under screen point (x, y) as a straight (not premultiplied) colour and
    /// its opacity 0..=255; None off the canvas. This is exactly what the picker would take. A
    /// fully transparent pixel has no colour of its own: it picks as opaque white, which is
    /// what it becomes when the drawing is saved.
    fn rgba_at(&self, x: f64, y: f64) -> Option<((u8, u8, u8), u8)> {
        let (cx, cy) = self.view.to_canvas(x, y);
        let (ix, iy) = (cx.floor() as i32, cy.floor() as i32);
        if ix < 0 || iy < 0 || ix >= self.doc.width() || iy >= self.doc.height() {
            return None;
        }
        let [r, g, b, a] = self.doc.pixel_at(ix, iy).to_ne_bytes(); // premultiplied layer composite
        match a {
            0 => Some(((255, 255, 255), 255)),
            255 => Some(((r, g, b), 255)),
            _ => {
                let straight = |c: u8| ((c as u32 * 255 + a as u32 / 2) / a as u32).min(255) as u8;
                Some(((straight(r), straight(g), straight(b)), a))
            }
        }
    }

    /// While the picker is armed: a small card next to the pointer with a swatch of the colour a
    /// click would take and its hex code (just the name when off the canvas), and a ring round
    /// the exact pixel.
    fn draw_picker_overlay(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        if !self.inside || self.space || self.mode == Mode::Pan {
            return;
        }
        let (x, y) = (self.pointer.0.round() as f32, self.pointer.1.round() as f32);
        let colour = self.rgba_at(self.pointer.0, self.pointer.1);
        label.set_markup(&match colour {
            Some(((r, g, b), a)) => {
                let opacity = if a < 255 {
                    format!(" <span size=\"small\" foreground=\"#9aa0a6\">{}%</span>", (a as f32 * 100.0 / 255.0).round() as u32)
                } else {
                    String::new()
                };
                format!("<span size=\"small\" foreground=\"#9aa0a6\">Picker</span>\n<tt><b>#{r:02X}{g:02X}{b:02X}</b></tt>{opacity}")
            }
            None => "<span foreground=\"#9aa0a6\">Picker</span>".to_string(),
        });
        let (tw, th) = label.pixel_size();
        let (tw, th) = (tw as f32, th as f32);
        let (swatch, pad, gap) = (30.0_f32, 8.0_f32, 10.0_f32);
        let sw = if colour.is_some() { swatch + gap } else { 0.0 };
        let (w, h) = (pad + sw + tw + pad + 2.0, 2.0 * pad + th.max(swatch));
        // Below and to the right of the pointer; flipped to the other side near the window's edge.
        let px = if x + 18.0 + w > widget.0 as f32 { x - 18.0 - w } else { x + 18.0 };
        let py = if y + 18.0 + h > widget.1 as f32 { y - 18.0 - h } else { y + 18.0 };
        card(snap, graphene::Rect::new(px, py, w, h), 12.0);
        let mut tx = px + pad;
        if let Some(((r, g, b), a)) = colour {
            let sy = py + (h - swatch) * 0.5;
            let sq = graphene::Rect::new(tx, sy, swatch, swatch);
            let c = gdk::RGBA::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0);
            if a < 255 {
                // Translucent: show it over a little checkerboard, so the opacity can be seen.
                snap.push_rounded_clip(&gsk::RoundedRect::from_rect(sq, 8.0));
                snap.append_color(&gdk::RGBA::new(0.80, 0.80, 0.80, 1.0), &sq);
                let cell = swatch / 4.0;
                for i in 0..4 {
                    for j in 0..4 {
                        if (i + j) % 2 == 1 {
                            let r = graphene::Rect::new(tx + i as f32 * cell, sy + j as f32 * cell, cell, cell);
                            snap.append_color(&gdk::RGBA::new(0.55, 0.55, 0.55, 1.0), &r);
                        }
                    }
                }
                snap.append_color(&c, &sq);
                snap.pop();
            } else {
                rounded(snap, sq, 8.0, &c);
            }
            let edge = || gdk::RGBA::new(1.0, 1.0, 1.0, 0.35);
            snap.append_border(&gsk::RoundedRect::from_rect(sq, 8.0), &[1.0; 4], &[edge(), edge(), edge(), edge()]);
            tx += swatch + gap;
        }
        snap.save();
        snap.translate(&graphene::Point::new(tx, py + (h - th) * 0.5));
        snap.append_layout(label, &gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
        snap.restore();
        // A ring (dark outside, light inside) around the pixel the click would take.
        let ring = |r: f32, c: gdk::RGBA| {
            let rr = gsk::RoundedRect::from_rect(graphene::Rect::new(x - r, y - r, 2.0 * r, 2.0 * r), r);
            snap.append_border(&rr, &[1.5; 4], &[c.clone(), c.clone(), c.clone(), c]);
        };
        ring(6.0, gdk::RGBA::new(0.0, 0.0, 0.0, 0.75));
        ring(4.5, gdk::RGBA::new(1.0, 1.0, 1.0, 0.95));
    }

    /// The tool the next touch would use: the pen's eraser end if it hovers, else the selected tool.
    fn hover_tool(&self) -> Tool {
        if let Some(r) = self.resize.as_ref() {
            return r.tool; // a resize keeps the tool it began with, whatever the pen does meanwhile
        }
        if self.hover_eraser { Tool::Eraser } else { self.tool }
    }

    /// Tool whose settings the dock currently edits: the one drawing now, otherwise the selected one.
    fn panel_tool(&self) -> Tool {
        // (Hovering with the pen's eraser end counts: the sliders then edit the eraser.)
        if self.mode == Mode::Draw { self.cursor_tool() } else { self.hover_tool() }
    }

    /// Zoom and centre so the whole canvas is visible: exact fit for big drawings, the largest
    /// whole-number zoom (>= 1) for small ones. Not applied until the widget has a size.
    /// The zoom at which the whole canvas just fits a `w` x `h` window (with its margin), as the
    /// window sees it now: a rolled canvas counts by its bounding box. This is "100%" in the title.
    fn exact_fit(&self, w: i32, h: i32) -> f64 {
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        let (c, sn) = self.view.target().cos_sin();
        let (ew, eh) = (cw * c.abs() + ch * sn.abs(), cw * sn.abs() + ch * c.abs());
        ((w as f64 - 2.0 * FIT_MARGIN) / ew).min((h as f64 - 2.0 * FIT_MARGIN) / eh)
    }

    fn fit_view(&mut self, w: i32, h: i32) {
        if w <= 0 || h <= 0 {
            self.view_ready = false; // the first snapshot will do it
            return;
        }
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        self.view.settle();
        let fit = self.exact_fit(w, h);
        let z = if fit >= 1.0 { fit.floor() } else { fit };
        self.view.zoom = z.clamp(self.view.min_zoom, MAX_ZOOM);
        self.view.center(w as f64, h as f64, cw, ch);
        self.fit = true;
        self.view_ready = true;
        self.last_size = (w, h);
    }

    /// Called with the widget size on every frame: first-time fit, and window resizes.
    /// An untouched (fitted) view is re-fitted; a view the user moved keeps looking at the
    /// same centre instead of sliding towards the top-left corner.
    fn sync_size(&mut self, w: i32, h: i32) {
        if w <= 0 || h <= 0 {
            return;
        }
        if !self.view_ready {
            self.fit_view(w, h);
        } else if (w, h) != self.last_size {
            if self.fit {
                self.fit_view(w, h);
            } else {
                self.view.settle();
                let (lw, lh) = self.last_size;
                let (ox, oy) = (self.view.ox + (w - lw) as f64 * 0.5, self.view.oy + (h - lh) as f64 * 0.5);
                self.view.set_offset(ox, oy);
            }
        }
        self.last_size = (w, h);
    }

    // ---- input -------------------------------------------------------------

    /// Can a Ctrl+Alt press start a brush resize right now? Only where a brush is what a plain
    /// press would use (not while selecting, transforming, picking a colour or panning).
    fn can_start_resize(&self) -> bool {
        self.mode == Mode::Idle && self.transform.is_none() && !self.picking && !self.selecting && !self.space && !self.effect_active
    }

    /// Start a brush resize at screen point (x, y): lock the brush there and put the knob where
    /// the current size is. The knob points the way with the most room for the pointer to go
    /// both ways (bigger further along it, smaller back towards the centre).
    fn begin_resize(&mut self, x: f64, y: f64, eraser: bool, ride: bool) {
        let tool = if eraser { Tool::Eraser } else { self.tool };
        let base = tool.style().default_width;
        let (lo, hi) = self.scale_range(tool);
        let (w, h) = (self.last_size.0 as f64, self.last_size.1 as f64);
        let span = (0.42 * w.min(h)).clamp(RESIZE_SPAN_MIN, RESIZE_SPAN_MAX);
        let mut r = Resize {
            tool,
            anchor: (x, y),
            last: (x, y),
            v: (0.0, 0.0),
            dir: (1.0, 0.0),
            span,
            min_px: lo * base,
            max_px: hi * base,
            base,
            started: glib::monotonic_time(),
            ride,
        };
        let len = r.len_of(self.settings[tool.index()].scale * base);
        // How far a ray from (x, y) along (dx, dy) runs before it leaves the window.
        let room = |dx: f64, dy: f64| {
            let axis = |p: f64, d: f64, size: f64| {
                if d > 1e-9 {
                    (size - p).max(0.0) / d
                } else if d < -1e-9 {
                    p.max(0.0) / -d
                } else {
                    f64::INFINITY
                }
            };
            axis(x, dx, w).min(axis(y, dy, h))
        };
        let (grow, shrink) = ((span - len).max(1.0), len.max(1.0));
        let mut best = (f64::NEG_INFINITY, (1.0, 0.0));
        for i in 0..16 {
            let a = i as f64 * std::f64::consts::TAU / 16.0;
            let d = (a.cos(), a.sin());
            let score = (room(d.0, d.1) / grow).min(room(-d.0, -d.1) / shrink);
            if score > best.0 + 1e-6 {
                best = (score, d); // (on a tie the earlier direction stays: right, then clockwise)
            }
        }
        r.dir = best.1;
        r.v = (r.dir.0 * len, r.dir.1 * len);
        self.pointer = (x, y);
        self.inside = true;
        self.resize = Some(r);
        self.mode = Mode::Resize;
        self.button = 1;
    }

    /// A locked pointer's movement during a resize (polled once per frame). True if the size may
    /// have changed.
    fn pump_resize(&mut self) -> bool {
        let (Some(lock), Some(r)) = (self.pointer_lock.as_ref(), self.resize) else { return false };
        let (dx, dy) = lock.take_motion();
        if dx == 0.0 && dy == 0.0 {
            return false;
        }
        self.resize_drag(r.last.0 + dx, r.last.1 + dy);
        true
    }

    /// The pointer moved during a resize: the knob moves with it (it stops at the biggest size
    /// but follows the pointer back at once), and the brush takes the size the knob stands for.
    fn resize_drag(&mut self, x: f64, y: f64) {
        let Some(mut r) = self.resize else { return };
        let mut v = (r.v.0 + x - r.last.0, r.v.1 + y - r.last.1);
        r.last = (x, y);
        let len = v.0.hypot(v.1);
        if len > r.span {
            v = (v.0 * r.span / len, v.1 * r.span / len);
        }
        r.v = v;
        let len = r.len();
        if len > 1e-3 {
            r.dir = (v.0 / len, v.1 / len);
        }
        let (tool, px, base) = (r.tool, r.px_at(len), r.base);
        self.resize = Some(r);
        self.set_scale(tool, px / base);
    }

    /// The effect's centre handle follows the pointer (kept on the canvas).
    fn centre_drag(&mut self, x: f64, y: f64) {
        let (cx, cy) = self.view.to_canvas(x, y);
        let (w, h) = (self.doc.width().max(1) as f64, self.doc.height().max(1) as f64);
        let c = ((cx / w).clamp(0.0, 1.0), (cy / h).clamp(0.0, 1.0));
        if self.effect_centre != Some(c) {
            self.effect_centre = Some(c);
            self.centre_moved = Some(c);
        }
    }

    /// The effect's centre handle: a ring with a dot and four short arms, dark-edged so it reads
    /// on any picture. Brighter while it is being dragged.
    fn draw_effect_centre(&self, snap: &gtk::Snapshot) {
        let Some((u, v)) = self.effect_centre else { return };
        if !self.effect_active {
            return;
        }
        let (w, h) = (self.doc.width() as f64, self.doc.height() as f64);
        let (x, y) = self.view.to_screen(u * w, v * h);
        let (x, y) = (x as f32, y as f32);
        let active = self.mode == Mode::Centre;
        let white = gdk::RGBA::new(1.0, 1.0, 1.0, if active { 1.0 } else { 0.9 });
        let dark = gdk::RGBA::new(0.0, 0.0, 0.0, 0.55);
        let accent = gdk::RGBA::new(ACCENT.0, ACCENT.1, ACCENT.2, 1.0);
        let ring = |rad: f32, width: f32, c: &gdk::RGBA| {
            let outer = rad + width * 0.5;
            let r = graphene::Rect::new(x - outer, y - outer, 2.0 * outer, 2.0 * outer);
            snap.append_border(&gsk::RoundedRect::from_rect(r, outer), &[width; 4], &[*c, *c, *c, *c]);
        };
        let rad = if active { 12.0 } else { 10.0 };
        ring(rad, 4.0, &dark);
        ring(rad, 2.0, if active { &accent } else { &white });
        // Arms: from just outside the ring, outwards (dark under, light on top).
        let (a0, a1) = (rad + 3.0, rad + 11.0);
        for (dx, dy) in [(1.0f32, 0.0f32), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let arm = |thick: f32, c: &gdk::RGBA| {
                let (x0, x1) = (x + dx * a0, x + dx * a1);
                let (y0, y1) = (y + dy * a0, y + dy * a1);
                let r = graphene::Rect::new(
                    x0.min(x1) - thick * 0.5,
                    y0.min(y1) - thick * 0.5,
                    (x1 - x0).abs() + thick,
                    (y1 - y0).abs() + thick,
                );
                snap.append_color(c, &r);
            };
            arm(4.0, &dark);
            arm(2.0, &white);
        }
        rounded(snap, graphene::Rect::new(x - 3.0, y - 3.0, 6.0, 6.0), 3.0, &dark);
        rounded(snap, graphene::Rect::new(x - 2.0, y - 2.0, 4.0, 4.0), 2.0, &white);
    }

    /// The brush changed size mid-stroke: the stroke takes the new style and shows it where
    /// the pointer is now, without waiting for the next movement.
    fn restyle_stroke(&mut self, tool: Tool) {
        let style = self.style(tool);
        let State { doc, stroke, .. } = self;
        if let Some(s) = stroke.as_mut() {
            s.set_style(style);
            s.restamp(doc);
        }
        self.apply_gpu_stroke();
    }

    /// Hand the GPU brush results of the running stroke to the canvas's resident tiles (stage 2 of
    /// the GPU document: they show this frame; the readback still writes them into the document).
    fn apply_gpu_stroke(&mut self) {
        // (The canvas's filter, not the one of the cache's last pass: a stroke begun right after
        // the filter changed must key its tiles as the next pass will look for them.)
        let smooth = self.filter == FilterMode::Smooth;
        let State { doc, stroke, tile_cache, .. } = self;
        let Some(s) = stroke.as_mut() else { return };
        let outputs = s.take_gpu_outputs();
        if !outputs.is_empty() {
            let layer = doc.active_index();
            tile_cache.gpu_apply_brush(doc, layer, outputs, smooth);
        }
    }

    /// Bring home GPU brush results that finished since the last look, without waiting for the
    /// device. True if the picture changed and needs a redraw. (Strokes read their pixels back
    /// asynchronously, so the last dabs before a pause arrive here, not in a pointer event.)
    fn pump_stroke(&mut self) -> bool {
        let State { doc, stroke, .. } = self;
        match stroke.as_mut() {
            Some(s) if s.has_pending() => s.poll(doc),
            _ => false,
        }
    }

    fn press(&mut self, button: u32, x: f64, y: f64, pressure: Option<f64>, axes: Axes, eraser: bool) {
        self.pointer = (x, y);
        self.inside = true;
        if self.mode != Mode::Idle {
            return;
        }
        match button {
            // An effect is being set up: the picture can be moved about, never drawn on.
            // An effect with a centre: the left button (pen tip) puts the centre where it
            // touches, and drags it from there.
            1 if self.effect_active && self.effect_centre.is_some() && !self.space => {
                self.mode = Mode::Centre;
                self.button = button;
                self.centre_drag(x, y);
            }
            1 | 2 if self.effect_active => {
                self.view.settle(); // (a glide would fight the hand)
                self.pan_anchor = self.view.to_canvas(x, y);
                self.mode = Mode::Pan;
                self.button = button;
            }
            1 if !self.space && self.transform.is_some() => self.begin_xform_drag(x, y),
            1 if self.picking && !self.space => { self.pick_at(x, y); },
            // N held: an edge or corner resizes the canvas; elsewhere a press does nothing (it is
            // a way of looking, not of drawing).
            1 if self.frame_view.held && !self.space => {
                if let Some((hx, hy)) = self.frame_hit(x, y) {
                    self.view.settle();
                    let (w, h) = (self.doc.width(), self.doc.height());
                    let born = glib::monotonic_time();
                    self.frame = Some(Frame { hx, hy, grab: self.view.to_canvas(x, y), rect: (0, 0, w, h), snapped: None, born });
                    self.mode = Mode::Frame;
                    self.button = button;
                    self.frame_drag(x, y);
                }
            }
            1 if !self.space && self.selecting => {
                self.lasso.clear();
                self.lasso.push(self.view.to_canvas(x, y));
                self.mode = Mode::Lasso;
                self.button = button;
            }
            // A hidden layer is never drawn on: the marks could not be seen.
            1 if !self.space && self.doc.active_hidden() => self.say(HIDDEN_LAYER),
            1 if !self.space => {
                let tool = if eraser { Tool::Eraser } else { self.tool };
                let style = self.style(tool);
                let p = pressure.unwrap_or_else(|| style.default_pressure());
                self.doc.ensure_layer(); // painting with no layer makes one (the dock notices)
                self.doc.begin_stroke();
                let mut s = Stroke::new(style);
                // GPU brush results also go straight into the canvas's resident tiles (shown
                // this frame, not after the readback). Not with a selection: it is applied when
                // the results are written into the document, on the CPU.
                s.set_gpu_capture(self.tile_cache.gpu_takes_strokes() && !self.doc.selection().is_active());
                if style.blend {
                    // Picking paint up from the layers around the selected one (see `PickFrom`).
                    s.set_pickup_source(crate::brush::source::PickupSource::for_stack(&self.doc, style.pick_from));
                }
                let (cx, cy) = self.view.to_canvas(x, y);
                s.add_pen(&mut self.doc, pen_sample(cx, cy, p, axes));
                self.stroke = Some(s);
                self.apply_gpu_stroke();
                self.pressure = p;
                self.mode = Mode::Draw;
                self.button = button;
            }
            // Space+left, middle button (also a pen barrel button mapped to middle click): pan.
            1 | 2 => {
                self.view.settle(); // (a glide would fight the hand)
                self.pan_anchor = self.view.to_canvas(x, y);
                self.mode = Mode::Pan;
                self.button = button;
            }
            _ => {}
        }
    }

    /// `samples` are oldest -> newest; the last one is the event's own position.
    fn motion(&mut self, samples: &[Sample]) {
        let Some(&(x, y, _, _)) = samples.last() else { return };
        if self.mode == Mode::Resize {
            // The brush stays where the gesture began (a pen carries it along); the knob follows. (A
            // locked pointer reports its movement as relative motion instead: see `pump_resize`.)
            if self.pointer_lock.is_none() {
                self.resize_drag(x, y);
                if let Some(r) = self.resize.as_mut().filter(|r| r.ride) {
                    r.anchor = (x, y); // (a pen: the dial rides under the tip)
                    self.pointer = (x, y);
                }
            }
            return;
        }
        self.pointer = (x, y);
        self.inside = true;
        match self.mode {
            Mode::Idle | Mode::Resize => {}
            Mode::Centre => self.centre_drag(x, y),
            Mode::Frame => self.frame_drag(x, y),
            Mode::Draw => {
                let State { doc, view, stroke, pressure, .. } = self;
                if let Some(s) = stroke.as_mut() {
                    let default_p = s.style().default_pressure();
                    // One pointer event can carry many coalesced samples: collect their dabs and
                    // evaluate them together (one GPU submit, whose results arrive asynchronously).
                    s.begin_batch();
                    for &(sx, sy, p, ax) in samples {
                        let p = p.unwrap_or(default_p);
                        let (cx, cy) = view.to_canvas(sx, sy);
                        s.add_pen(doc, pen_sample(cx, cy, p, ax));
                        *pressure = p;
                    }
                    s.end_batch(doc);
                }
                self.apply_gpu_stroke();
            }
            Mode::Xform => self.xform_drag(x, y),
            Mode::Lasso => {
                // Keep a point only when it is at least 2 screen pixels from the last one.
                let min = 2.0 / self.view.zoom;
                for &(sx, sy, _, _) in samples {
                    let p = self.view.to_canvas(sx, sy);
                    let far = self.lasso.last().map_or(true, |l| (p.0 - l.0).powi(2) + (p.1 - l.1).powi(2) >= min * min);
                    if far {
                        self.lasso.push(p);
                    }
                }
            }
            Mode::Pan => {
                // Keep the grabbed canvas point under the pointer. (Offsetting by the mouse
                // delta instead would teleport the view if the wheel zoomed mid-pan.)
                let (ax, ay) = self.pan_anchor;
                let (lx, ly) = self.view.lin(ax, ay);
                let (ox, oy) = (x - lx, y - ly);
                if (ox.round(), oy.round()) != (self.view.ox, self.view.oy) {
                    self.view.set_offset(ox, oy);
                    self.fit = false;
                }
            }
        }
    }

    /// Returns true if a stroke was committed to history.
    fn release(&mut self, button: u32) -> bool {
        if self.mode == Mode::Idle || button != self.button {
            return false;
        }
        let (was_draw, was_lasso, was_xform) = (self.mode == Mode::Draw, self.mode == Mode::Lasso, self.mode == Mode::Xform);
        let was_resize = self.mode == Mode::Resize;
        let was_centre = self.mode == Mode::Centre;
        let was_frame = self.mode == Mode::Frame;
        self.mode = Mode::Idle;
        if was_centre {
            return false; // (the handle stays where it was let go)
        }
        if was_frame {
            return self.apply_frame();
        }
        // GPU brush results are read back asynchronously: write the last ones into the document
        // before `end_stroke` turns what changed into a history step. (The path's last pieces
        // first: a stabilised or curved stroke draws them only now.)
        if let Some(s) = self.stroke.as_mut() {
            s.end_path(&mut self.doc);
        }
        self.apply_gpu_stroke();
        if let Some(mut stroke) = self.stroke.take() {
            stroke.finish(&mut self.doc);
        }
        // Every readback is in the document now: it and the resident tiles agree again.
        if VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            let (tiles, differing) = self.tile_cache.gpu_verify_ahead(&self.doc);
            crate::perf::gpu_stroke_verified(tiles, differing);
        }
        self.tile_cache.gpu_stroke_ended();
        if was_resize {
            // The size stays; the brush goes back to following the pointer, which is let go
            // right where the resize began (a locked pointer never left it).
            if let Some(r) = self.resize.take() {
                if self.pointer_lock.take().is_some() {
                    self.pointer = r.anchor;
                }
            }
            return false;
        }
        if was_xform {
            // The pen / mouse let go: this is a place worth coming back to (an undo step).
            if let Some(t) = self.transform.as_mut() {
                t.drag = None;
                t.checkpoint();
            }
            self.update_hover();
            return false; // the document itself is untouched until Enter
        }
        if was_lasso {
            // Let go: everything inside the lasso joins the selection.
            let pts: Vec<(f32, f32)> = self.lasso.drain(..).map(|(x, y)| (x as f32, y as f32)).collect();
            self.doc.add_lasso(&pts); // one undo step (none if it selected nothing new)
            return false;
        }
        was_draw && self.doc.end_stroke()
    }

    /// A press whose release never reached us (pen lifted or button let go outside the
    /// window) must not leave the gesture running: returning to the window would keep
    /// drawing/panning with nothing pressed. `pressure` is the current pen pressure (None for
    /// a mouse); `held` is whether the gesture's button is still down according to the event.
    /// Returns true if a stroke was committed.
    fn drop_stale_gesture(&mut self, pressure: Option<f64>, held: bool) -> bool {
        let stale = match (self.mode, pressure) {
            (Mode::Idle, _) => false,
            // Pen: no pressure and no button = the tip is not touching. Pressure alone is not
            // enough: a light stroke can read 0 for a sample or two while the tip is down, and
            // ending the stroke there would cut it (the rest of the line never drawn). Some
            // drivers never set the button mask for a pen: then pressure decides, as before.
            (Mode::Draw | Mode::Lasso | Mode::Xform | Mode::Resize | Mode::Centre | Mode::Frame, Some(p)) => p <= 0.0 && !held,
            (Mode::Pan, Some(_)) => false,     // pen barrel-button pan: pressure says nothing
            (_, None) => !held,                // mouse: the button mask is reliable
        };
        if !stale {
            return false;
        }
        let b = self.button;
        self.release(b)
    }

    // ---- transform tool -----------------------------------------------------

    // ---- canvas frame (hold N) -------------------------------------------------

    /// The canvas edges near screen point (x, y), as `Frame::hx`, `hy`; None if neither.
    fn frame_hit(&self, x: f64, y: f64) -> Option<(i32, i32)> {
        let (cx, cy) = self.view.to_canvas(x, y);
        let (w, h) = (self.doc.width() as f64, self.doc.height() as f64);
        let tol = FRAME_GRAB / self.view.zoom.max(1e-6);
        if cx < -tol || cy < -tol || cx > w + tol || cy > h + tol {
            return None;
        }
        let pick = |c: f64, size: f64| {
            let (a, b) = (c.abs(), (c - size).abs());
            if a <= tol && a <= b {
                -1
            } else if b <= tol {
                1
            } else {
                0
            }
        };
        let (hx, hy) = (pick(cx, w), pick(cy, h));
        (hx != 0 || hy != 0).then_some((hx, hy))
    }

    /// The arrows for dragging edges (hx, hy), the way they move on screen (a rolled or mirrored
    /// view gets the right ones).
    fn frame_cursor(&self, hx: i32, hy: i32) -> &'static str {
        let (w, h) = (self.doc.width() as f64, self.doc.height() as f64);
        let (dx, dy) = self.view.lin(hx as f64 * w.max(1.0), hy as f64 * h.max(1.0));
        arrow_cursor(dx, dy)
    }

    /// The pointer moved while an edge is dragged: the new canvas follows it, snapping (unless
    /// Shift is held) to common ratios, the canvas's own, and the edges where they were.
    fn frame_drag(&mut self, x: f64, y: f64) {
        let Some(mut f) = self.frame else { return };
        let (cx, cy) = self.view.to_canvas(x, y);
        let (dx, dy) = ((cx - f.grab.0).round() as i32, (cy - f.grab.1).round() as i32);
        let (w, h) = (self.doc.width(), self.doc.height());
        let mut r = (0, 0, w, h);
        match f.hx {
            -1 => r.0 += dx,
            1 => r.2 += dx,
            _ => {}
        }
        match f.hy {
            -1 => r.1 += dy,
            1 => r.3 += dy,
            _ => {}
        }
        let r = clamp_frame(r, f.hx, f.hy);
        let (r, snapped) = if self.shift { (r, None) } else { snap_frame(r, f.hx, f.hy, (w, h), FRAME_SNAP / self.view.zoom.max(1e-6)) };
        f.rect = clamp_frame(r, f.hx, f.hy);
        f.snapped = snapped;
        self.frame = Some(f);
    }

    /// The drag was let go: resize the canvas to it (one undo step). True if it changed.
    fn apply_frame(&mut self) -> bool {
        let Some(f) = self.frame.take() else { return false };
        let (x0, y0, x1, y1) = f.rect;
        if !self.doc.resize_canvas(x0, y0, x1 - x0, y1 - y0) {
            return false;
        }
        self.after_canvas_resize();
        self.update_hover();
        let (w, h) = (x1 - x0, y1 - y0);
        self.say(&format!("Canvas {w} × {h} ({})", ratio_words(w, h)));
        true
    }

    /// After the canvas changed size (a resize, or its undo / redo): the view moves so the
    /// picture stays where it was on screen, and what belonged to the old size is dropped.
    /// Does nothing if the last step did not move the canvas.
    fn after_canvas_resize(&mut self) {
        let Some((dx, dy)) = self.doc.take_canvas_shift() else { return };
        // An old canvas point p is p + (dx, dy) now: offset' + lin(p + d) = offset + lin(p).
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        self.view.set_canvas(cw, ch); // (zoom limits follow the canvas size)
        let (lx, ly) = self.view.lin(dx as f64, dy as f64);
        let (ox, oy) = (self.view.ox - lx, self.view.oy - ly);
        self.view.set_offset(ox, oy);
        self.fit = false;
        self.tile_cache.clear();
        self.sel_cache = None;
        self.pulses.clear();
        self.lasso.clear();
        self.frame = None;
        self.canvas_resized = true;
    }

    /// Hold N: thirds over the canvas (or over the canvas a drag is making), the edge a press
    /// would grab lit, and while dragging, the parts cut off dimmed, the new room tinted, and a
    /// card by the pointer with the size and ratio.
    fn draw_frame(&mut self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        self.frame_view.step(glib::monotonic_time());
        let t = if self.frame.is_some() { 1.0 } else { smoothstep(self.frame_view.level) };
        if t <= 0.0 {
            return;
        }
        let rgba = |(r, g, b): (f32, f32, f32), a: f32| gdk::RGBA::new(r, g, b, a);
        let (black, white) = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0));
        let v = self.view;
        let (ow, oh) = (self.doc.width(), self.doc.height());
        let rect = self.frame.map_or((0, 0, ow, oh), |f| f.rect);
        let (x0, y0, x1, y1) = (rect.0 as f64, rect.1 as f64, rect.2 as f64, rect.3 as f64);
        snap.push_opacity(t as f64);

        if self.frame.is_some() {
            // In canvas coordinates: the camera's own transform (screen = offset + R * S * canvas).
            snap.save();
            snap.translate(&graphene::Point::new(v.ox as f32, v.oy as f32));
            snap.rotate(v.angle as f32);
            snap.scale(v.sx() as f32, v.sy() as f32);
            let (old, new) = ((0.0, 0.0, ow as f64, oh as f64), (x0, y0, x1, y1));
            let fill = |r: (f64, f64, f64, f64), c: &gdk::RGBA| {
                snap.append_color(c, &graphene::Rect::new(r.0 as f32, r.1 as f32, (r.2 - r.0) as f32, (r.3 - r.1) as f32));
            };
            for r in rect_minus(old, new) {
                fill(r, &rgba(black, 0.6)); // cut off
            }
            for r in rect_minus(new, old) {
                fill(r, &rgba(ACCENT, 0.22)); // new, blank room
            }
            snap.restore();
        }

        let p = |x: f64, y: f64| v.to_screen(x, y);
        // The thirds: a dark line under a light one, so they read on any picture.
        for i in 1..=2 {
            let f = i as f64 / 3.0;
            let (gx, gy) = (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f);
            for (wid, c) in [(3.0, rgba(black, 0.35)), (1.0, rgba(white, 0.85))] {
                line(snap, p(gx, y0), p(gx, y1), wid, &c);
                line(snap, p(x0, gy), p(x1, gy), wid, &c);
            }
        }
        let outline = [p(x0, y0), p(x1, y0), p(x1, y1), p(x0, y1)];
        line_loop(snap, &outline, 3.0, None, &rgba(black, 0.6));
        line_loop(snap, &outline, 1.0, None, &rgba(white, 0.95));
        // The edges a press grabs (or is dragging), lit.
        if let Some((hx, hy)) = self.frame.map(|f| (f.hx, f.hy)).or(self.frame_hover) {
            let lit = rgba(ACCENT, 1.0);
            match hx {
                -1 => line(snap, outline[0], outline[3], 3.0, &lit),
                1 => line(snap, outline[1], outline[2], 3.0, &lit),
                _ => {}
            }
            match hy {
                -1 => line(snap, outline[0], outline[1], 3.0, &lit),
                1 => line(snap, outline[3], outline[2], 3.0, &lit),
                _ => {}
            }
        }

        // The card: by the pointer while dragging, else a hint at the bottom.
        let dim = "#9aa0a6";
        let accent = hex(ACCENT);
        let markup = match self.frame {
            Some(f) => {
                let (w, h) = (rect.2 - rect.0, rect.3 - rect.1);
                let ratio = match f.snapped {
                    Some("original") => format!("<span foreground=\"{accent}\">{} · original</span>", ratio_words(w, h)),
                    Some(name) => format!("<span foreground=\"{accent}\">{name}</span>"),
                    None => ratio_words(w, h),
                };
                let delta = |d: i32| if d == 0 { "±0".to_string() } else { format!("{d:+}") };
                format!(
                    "<b>{w} × {h}</b>   {ratio}\n<span size=\"small\" foreground=\"{dim}\">was {ow} × {oh} ({}, {}) · Shift: no snap · Esc: cancel</span>",
                    delta(w - ow),
                    delta(h - oh),
                )
            }
            None => format!(
                "<b>{ow} × {oh}</b>   {}\n<span size=\"small\" foreground=\"{dim}\">drag an edge or corner to resize the canvas</span>",
                ratio_words(ow, oh)
            ),
        };
        label.set_markup(&markup);
        let (tw, th) = label.pixel_size();
        let pad = 10.0_f32;
        let (cw, ch) = (tw as f32 + 2.0 * pad, th as f32 + 2.0 * pad);
        let (ww, wh) = (widget.0 as f32, widget.1 as f32);
        let (bx, by, appear) = match self.frame {
            Some(f) => {
                let (px, py) = (self.pointer.0 as f32, self.pointer.1 as f32);
                let mut bx = px + 18.0;
                if bx + cw > ww - 4.0 {
                    bx = px - 18.0 - cw; // (flipped to the other side near the window's edge)
                }
                let mut by = py + 18.0;
                if by + ch > wh - 4.0 {
                    by = py - 18.0 - ch;
                }
                let appear = smoothstep((glib::monotonic_time() - f.born) as f32 / NOTICE_IN_US as f32);
                (bx.clamp(4.0, (ww - cw - 4.0).max(4.0)), by.clamp(4.0, (wh - ch - 4.0).max(4.0)), appear)
            }
            None => (((ww - cw) * 0.5).max(4.0), wh - ch - 28.0 + (1.0 - t) * 8.0, 1.0),
        };
        snap.push_opacity(appear as f64);
        let r = graphene::Rect::new(bx.round(), by.round(), cw, ch);
        card(snap, r, 10.0);
        snap.save();
        snap.translate(&graphene::Point::new(r.x() + pad, r.y() + pad));
        snap.append_layout(label, &rgba(white, 1.0));
        snap.restore();
        snap.pop();
        snap.pop();
    }

    /// Shows `text` for a moment, in a small panel near the top of the window.
    fn say(&mut self, text: &str) {
        let now = glib::monotonic_time();
        // The same message again while it is still up (holding Ctrl+Z at the end of the history):
        // it stays, and keeps its opacity, instead of starting its fade-in over every time.
        if let Some((t, since, last, hop)) = self.notice.as_mut() {
            if t.as_str() == text && now - *last <= NOTICE_US {
                let shown = notice_alpha(now - *since, now - *last);
                *since = now - (NOTICE_IN_US as f32 * unsmooth(shown)) as i64; // carry on from where it is
                *last = now;
                *hop = now;
                return;
            }
        }
        self.notice = Some((text.to_string(), now, now, i64::MIN / 2));
    }

    /// Did the layer stack change shape since `stamp` (an undo / redo added or removed layers)?
    /// If so, the per-layer selection cache is stale.
    fn restacked(&mut self, stamp: u64) -> bool {
        let moved = self.doc.render_structure_stamp() != stamp;
        if moved {
            self.sel_cache = None;
            self.picking = false;
        }
        moved
    }

    /// Ripple over what the last undo / redo changed.
    fn pulse_changes(&mut self, redo: bool) {
        let changes = self.doc.changes();
        if changes.is_empty() {
            return;
        }
        // The part of the canvas on screen, with a little room for the ring.
        let (w, h) = (self.last_size.0 as f64, self.last_size.1 as f64);
        let m = 20.0;
        let (mut ax, mut ay, mut bx, mut by) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (sx, sy) in [(-m, -m), (w + m, -m), (-m, h + m), (w + m, h + m)] {
            let (x, y) = self.view.to_canvas(sx, sy);
            (ax, ay, bx, by) = (ax.min(x), ay.min(y), bx.max(x), by.max(y));
        }
        let grad = if redo { REDO_GRAD } else { UNDO_GRAD };
        if let Some(p) = make_pulse(changes, self.view.zoom, (ax, ay, bx, by), grad) {
            self.pulses.push(p);
            if self.pulses.len() > MAX_PULSES {
                self.pulses.remove(0);
            }
        }
    }

    fn expire_pulses(&mut self, now: i64) {
        if !self.pulses.is_empty() {
            self.pulses.retain(|p| now - p.at < PULSE_US);
        }
    }

    /// The ripples the GSK way (when the GPU overlay did not draw them with the selection).
    fn draw_pulses(&self, snap: &gtk::Snapshot) {
        if self.pulses.is_empty() || self.pulses_on_gpu {
            return;
        }
        let now = glib::monotonic_time();
        enter_canvas_space(snap, &self.view);
        for p in &self.pulses {
            let (t, fade_in) = p.moment(now);
            let tex = p.baked.get_or_init(|| p.bake());
            let pos = t * (PULSE_FRAMES - 1) as f32;
            let k = (pos.floor() as usize).min(PULSE_FRAMES - 1);
            let f = pos - k as f32;
            let (x, y, w, h) = p.r;
            // The two frames around this moment, cross-faded.
            for (frame, weight) in [(k, 1.0 - f), (k + 1, f)] {
                if frame >= PULSE_FRAMES || weight * fade_in < 0.01 {
                    continue;
                }
                snap.push_opacity((weight * fade_in) as f64);
                snap.push_clip(&graphene::Rect::new(x, y, w, h));
                snap.append_scaled_texture(
                    tex,
                    gsk::ScalingFilter::Linear,
                    &graphene::Rect::new(x - frame as f32 * w, y, w * PULSE_FRAMES as f32, h),
                );
                snap.pop();
                snap.pop();
            }
        }
        snap.restore();
    }

    /// The message for "no more undo steps" (history ran out, or its oldest part was dropped).
    fn undo_limit_text(&self) -> &'static str {
        if self.doc.history_trimmed() {
            "Reached the oldest undo step (older history was dropped)"
        } else {
            "Nothing more to undo"
        }
    }

    fn expire_notice(&mut self) {
        if self.notice.as_ref().is_some_and(|(_, _, last, _)| glib::monotonic_time() - *last > NOTICE_US) {
            self.notice = None;
        }
    }

    /// Ctrl+T: pick up the selection (or, with none, everything drawn) and let it float.
    fn begin_transform(&mut self) {
        if self.transform.is_some() || self.mode != Mode::Idle {
            return;
        }
        if self.doc.active_hidden() {
            self.say(HIDDEN_LAYER);
            return;
        }
        match self.doc.lift() {
            Ok(lifted) => {
                self.picking = false; // (the lasso stays selected underneath: it is back after Enter / Esc)
                self.notice = None;
                self.transform = Some(Transform::new(lifted));
                self.update_hover();
            }
            Err(LiftError::Empty) => self.say("Nothing to transform: nothing is drawn or selected"),
            Err(LiftError::TooLarge) => self.say("Too large to transform: not enough free memory"),
        }
    }

    /// How long a horizontal and a vertical edge of the box look on screen.
    fn edge_lengths(&self, xf: &crate::geometry::Xf) -> (f64, f64) {
        let v = self.view;
        let len = |a: (f64, f64), b: (f64, f64)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
        let corners = xf.corners().map(|p| v.to_screen(p.0, p.1));
        (len(corners[0], corners[1]), len(corners[0], corners[3]))
    }

    /// What is under screen point (x, y): the nearest handle within reach, else the picture
    /// (dragging anywhere that is not a handle moves it, which is easy to hit with a pen).
    fn hit_test(&self, x: f64, y: f64) -> Hit {
        let Some(t) = self.transform.as_ref() else { return Hit::Body };
        let v = self.view;
        if let Some(pos) = self.xform_buttons() {
            for (i, (bx, by)) in pos.into_iter().enumerate() {
                let (bx, by) = (bx as f64, by as f64);
                if x >= bx && x <= bx + BTN as f64 && y >= by && y <= by + BTN as f64 {
                    return if i == 0 { Hit::Cancel } else { Hit::Apply };
                }
            }
        }
        let rotate = t.xf.rotation_handle_point(26.0 / v.zoom);
        let rotate_screen = v.to_screen(rotate.0, rotate.1);
        let rotate_distance = ((rotate_screen.0 - x).powi(2) + (rotate_screen.1 - y).powi(2)).sqrt();
        if rotate_distance <= HANDLE_GRAB {
            return Hit::Rotate;
        }
        let (across, down) = self.edge_lengths(&t.xf);
        let mut best: Option<(f64, Handle)> = None;
        for h in Handle::ALL {
            if !handle_shown(h, across, down) {
                continue;
            }
            let p = t.xf.handle_point(h);
            let (sx, sy) = v.to_screen(p.0, p.1);
            let d = ((sx - x).powi(2) + (sy - y).powi(2)).sqrt();
            if d <= HANDLE_GRAB && best.map_or(true, |(b, _)| d < b) {
                best = Some((d, h));
            }
        }
        best.map_or(Hit::Body, |(_, h)| Hit::Handle(h))
    }

    /// Looks again at what the pointer is over. True if that changed (the cursor follows it).
    fn update_hover(&mut self) -> bool {
        let frame = if self.frame_view.held && self.inside && self.transform.is_none() && !self.effect_active {
            self.frame_hit(self.pointer.0, self.pointer.1)
        } else {
            None
        };
        let frame_changed = frame != self.frame_hover;
        self.frame_hover = frame;
        if self.transform.is_none() {
            return frame_changed;
        }
        let hit = if self.inside { self.hit_test(self.pointer.0, self.pointer.1) } else { Hit::Body };
        let Some(t) = self.transform.as_mut() else { return false };
        let changed = t.hover != hit;
        t.hover = hit;
        changed
    }

    /// The system cursor for the transform tool: arrows along the way the handle under the
    /// pointer moves on screen (so a rolled or mirrored view gets the right ones), a hand over
    /// the picture.
    fn transform_cursor(&self) -> &'static str {
        let Some(t) = self.transform.as_ref() else { return "none" };
        let hit = t.drag.map_or(t.hover, |d| d.hit);
        let h = match hit {
            Hit::Handle(h) => h,
            Hit::Apply | Hit::Cancel => return "pointer",
            Hit::Rotate => return if t.drag.is_some() { "grabbing" } else { "crosshair" },
            Hit::Body => return if t.drag.is_some() { "grabbing" } else { "move" },
        };
        let (v, xf) = (self.view, t.xf);
        let c = v.to_screen((xf.l + xf.r) as f64 * 0.5, (xf.t + xf.b) as f64 * 0.5);
        let p = xf.handle_point(h);
        let p = v.to_screen(p.0, p.1);
        let deg = (p.1 - c.1).atan2(p.0 - c.0).to_degrees().rem_euclid(180.0);
        if deg < 22.5 || deg >= 157.5 {
            "ew-resize"
        } else if deg < 67.5 {
            "nwse-resize"
        } else if deg < 112.5 {
            "ns-resize"
        } else {
            "nesw-resize"
        }
    }

    /// Left button / pen tip went down while transforming: grab a handle, or the picture.
    fn begin_xform_drag(&mut self, x: f64, y: f64) {
        let hit = self.hit_test(x, y);
        if matches!(hit, Hit::Apply | Hit::Cancel) {
            self.xform_action = Some(hit); // carried out by the widget, which can reach the document
            return;
        }
        let start = self.view.to_canvas(x, y);
        let Some(t) = self.transform.as_mut() else { return };
        t.drag = Some(Drag { hit, start, xf0: t.xf });
        self.mode = Mode::Xform;
        self.button = 1;
    }

    /// The pointer is at screen (x, y) with a drag going: move or scale from where it began.
    /// Shift (held right now, not when the drag began) lets a scale ignore the proportions.
    fn xform_drag(&mut self, x: f64, y: f64) {
        let (cx, cy) = self.view.to_canvas(x, y);
        let free = self.shift;
        let Some(t) = self.transform.as_mut() else { return };
        let Some(d) = t.drag else { return };
        let (dx, dy) = (cx - d.start.0, cy - d.start.1);
        t.xf = match d.hit {
            Hit::Handle(h) => {
                let (lx, ly) = d.xf0.vector_to_local((dx, dy));
                d.xf0.scaled(h, lx, ly, free)
            }
            Hit::Rotate => {
                let (ox, oy) = d.xf0.center();
                let a0 = (d.start.1 - oy).atan2(d.start.0 - ox);
                let a1 = (cy - oy).atan2(cx - ox);
                let mut delta = a1 - a0;
                while delta > std::f64::consts::PI { delta -= std::f64::consts::TAU; }
                while delta < -std::f64::consts::PI { delta += std::f64::consts::TAU; }
                if free {
                    let target = ((d.xf0.angle_degrees() + delta.to_degrees()) / 15.0).round() * 15.0;
                    delta = (target - d.xf0.angle_degrees()).to_radians();
                }
                d.xf0.rotated_by(delta)
            }
            _ => d.xf0.moved(dx.round() as i32, dy.round() as i32),
        };
    }

    /// The selection's overlay while transforming: the same glint, but warm, following the
    /// picture as it moves and scales. (No selection, no overlay.)
    fn draw_transform_glint(&self, snap: &gtk::Snapshot) {
        let Some(t) = self.transform.as_ref() else {
            *self.xform_glint.borrow_mut() = None;
            return;
        };
        if self.xform_glint_on_gpu {
            *self.xform_glint.borrow_mut() = None;
            return;
        }
        let Some(shapes) = t.src.shapes.as_ref() else { return };
        let (xf, from) = (t.xf, t.src.bounds);
        let key = (xf, shapes.as_ptr() as usize, shapes.len());
        let mut slot = self.xform_glint.borrow_mut();
        if slot.as_ref().map_or(true, |(k, _)| *k != key) {
            let contour = gsk::PathBuilder::new();
            let mut fills = Vec::new();
            let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            // Even Select All is represented by a four-corner polygon while transforming. Keeping it
            // as a polygon here means the warm glint follows rotation instead of filling its AABB.
            for poly in shapes {
                let mut pts = poly.iter().map(|&p| xf.map_point(from, p));
                let Some(first) = pts.next() else { continue };
                let (fill, ring) = (gsk::PathBuilder::new(), &contour);
                fill.move_to(first.0, first.1);
                ring.move_to(first.0, first.1);
                b = (b.0.min(first.0), b.1.min(first.1), b.2.max(first.0), b.3.max(first.1));
                for (x, y) in pts {
                    fill.line_to(x, y);
                    ring.line_to(x, y);
                    b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
                }
                fill.close();
                ring.close();
                fills.push(fill.to_path());
            }
            *slot = Some((key, SelCache::new(0, contour.to_path(), fills, false, b)));
        }
        let Some((_, cache)) = slot.as_ref() else { return };
        self.draw_glint(snap, cache, 10.0, (&TRANSFORM_BASE, &TRANSFORM_LAYERS));
    }

    /// The picked-up pixels over the canvas, where the transform has put them. The part that
    /// hangs over the canvas edge is dimmed: applying cuts it off.
    fn draw_floating(&self, snap: &gtk::Snapshot) {
        let Some(t) = self.transform.as_ref() else { return };
        let (xf, v) = (t.xf, self.view);
        // The tiles' rule (hard pixels up close, linear reconstruction when shrunk), judged by the size the
        // picture's own pixels really have on screen: the view's zoom times how much the box
        // stretches the picture. (Zoom alone got it backwards for a picture scaled up or down.)
        let filter = self.floating_filter(t.src.size(), &xf);
        let paint = |snap: &gtk::Snapshot| {
            let (w, h) = (xf.w() as f32, xf.h() as f32);
            snap.save();
            let (cx, cy) = xf.center();
            snap.translate(&graphene::Point::new(cx as f32, cy as f32));
            snap.rotate(xf.angle_degrees() as f32);
            snap.scale(if xf.flip_x { -1.0 } else { 1.0 }, if xf.flip_y { -1.0 } else { 1.0 });
            snap.append_scaled_texture(&t.tex, filter, &graphene::Rect::new(-w * 0.5, -h * 0.5, w, h));
            snap.restore();
        };
        // The picture, cut to a canvas-space rectangle (x0, y0, x1, y1), at some opacity.
        let clipped = |snap: &gtk::Snapshot, r: (f32, f32, f32, f32), opacity: f64| {
            if r.2 <= r.0 || r.3 <= r.1 {
                return;
            }
            snap.push_clip(&graphene::Rect::new(r.0, r.1, r.2 - r.0, r.3 - r.1));
            if opacity < 1.0 {
                snap.push_opacity(opacity);
            }
            paint(snap);
            if opacity < 1.0 {
                snap.pop();
            }
            snap.pop();
        };
        let (cw, ch) = (self.doc.width() as f32, self.doc.height() as f32);
        let bounds = xf.bounds();
        let (bx0, by0, bx1, by1) = (bounds.x0 as f32, bounds.y0 as f32, bounds.x1 as f32, bounds.y1 as f32);
        enter_canvas_space(snap, &v);
        clipped(snap, (bx0.max(0.0), by0.max(0.0), bx1.min(cw), by1.min(ch)), 1.0);
        for outside in [
            (bx0, by0, bx1, by1.min(0.0)),            // above the canvas
            (bx0, by0.max(ch), bx1, by1),             // below
            (bx0, by0.max(0.0), bx1.min(0.0), by1.min(ch)), // left
            (bx0.max(cw), by0.max(0.0), bx1, by1.min(ch)),  // right
        ] {
            clipped(snap, outside, 0.4);
        }
        snap.restore();
    }

    /// The transform tool's overlay: where the picture came from, the selection's outline, the
    /// box and its handles, the fixed point of a scale, and the information panel.
    fn draw_transform(&self, snap: &gtk::Snapshot, hud: &gtk::pango::Layout, widget: (i32, i32)) {
        let Some(t) = self.transform.as_ref() else { return };
        let (v, xf) = (self.view, t.xf);
        let from = t.src.bounds;
        let rgba = |(r, g, b): (f32, f32, f32), a: f32| gdk::RGBA::new(r, g, b, a);
        let (black, white, accent) = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ACCENT);
        // Long outlines are drawn as thin turned rectangles, not stroked paths: GTK rasterises a
        // stroke over its whole bounding box on the CPU, and these span the screen and change on
        // every frame of a drag (that alone held a transform drag to about 100 fps).
        let screen = |(x, y): (f64, f64)| v.to_screen(x, y);
        let (fx0, fy0, fx1, fy1) = (from.x0 as f64, from.y0 as f64, from.x1 as f64, from.y1 as f64);
        let origin = [(fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)].map(screen);

        // Where it came from: a faint dashed outline, so a move can be judged against the start.
        line_loop(snap, &origin, 1.0, None, &rgba(white, 0.55));
        line_loop(snap, &origin, 1.0, Some((4.0, 4.0)), &rgba(black, 0.55));

        // The box.
        let outline = xf.corners().map(screen);
        line_loop(snap, &outline, 3.0, None, &rgba(black, 0.7));
        line_loop(snap, &outline, 1.0, None, &rgba(white, 1.0));

        // The fixed point of a scale in progress.
        if let Some(Drag { hit: Hit::Handle(h), xf0, .. }) = t.drag {
            let a = xf0.anchor_point(h);
            let (sx, sy) = v.to_screen(a.0, a.1);
            let (sx, sy) = (sx.round() as f32, sy.round() as f32);
            for (c, grow) in [(rgba(black, 0.9), 1.0_f32), (rgba(white, 1.0), 0.0)] {
                snap.append_color(&c, &graphene::Rect::new(sx - 6.0 - grow, sy - 0.5 - grow, 12.0 + 2.0 * grow, 1.0 + 2.0 * grow));
                snap.append_color(&c, &graphene::Rect::new(sx - 0.5 - grow, sy - 6.0 - grow, 1.0 + 2.0 * grow, 12.0 + 2.0 * grow));
            }
        }

        // The handles; the one under the pointer (or being dragged) is lit.
        let (across, down) = self.edge_lengths(&xf);
        let lit = match t.drag.map_or(t.hover, |d| d.hit) {
            Hit::Handle(h) => Some(h),
            _ => None,
        };
        let half = HANDLE_SIZE * 0.5;
        for h in Handle::ALL {
            if !handle_shown(h, across, down) {
                continue;
            }
            let p = xf.handle_point(h);
            let (sx, sy) = v.to_screen(p.0, p.1);
            let (sx, sy) = (sx.round() as f32, sy.round() as f32);
            let r = half + 1.5;
            rounded(snap, graphene::Rect::new(sx - r, sy - r, 2.0 * r, 2.0 * r), r, &rgba(black, 0.55));
            let fill = if Some(h) == lit { rgba(accent, 1.0) } else { rgba(white, 1.0) };
            rounded(snap, graphene::Rect::new(sx - half, sy - half, HANDLE_SIZE, HANDLE_SIZE), half, &fill);
        }

        // A separate stem-and-arrow handle above the top edge rotates the whole transform.
        let top = xf.handle_point(Handle { hx: 0, hy: -1 });
        let rotate = xf.rotation_handle_point(26.0 / v.zoom);
        let (tx, ty) = v.to_screen(top.0, top.1);
        // GTK's graphene/GSK drawing APIs use f32 coordinates; convert the
        // view's f64 screen coordinates once before using them below.
        let (rx, ry) = v.to_screen(rotate.0, rotate.1);
        let (rx, ry) = (rx as f32, ry as f32);
        let stem = gsk::PathBuilder::new();
        stem.move_to(tx as f32, ty as f32);
        stem.line_to(rx, ry);
        snap.append_stroke(&stem.to_path(), &gsk::Stroke::new(1.8), &rgba(white, 0.95));
        let rotate_lit = t.drag.map_or(t.hover == Hit::Rotate, |d| d.hit == Hit::Rotate);
        let rr = 7.0_f32;
        rounded(snap, graphene::Rect::new(rx - rr - 1.5, ry - rr - 1.5, 2.0 * (rr + 1.5), 2.0 * (rr + 1.5)), rr + 1.5, &rgba(black, 0.65));
        rounded(snap, graphene::Rect::new(rx - rr, ry - rr, 2.0 * rr, 2.0 * rr), rr, &rgba(if rotate_lit { accent } else { white }, 1.0));
        let glyph = gsk::PathBuilder::new();
        glyph.move_to(rx - 3.2, ry - 1.5);
        glyph.line_to(rx - 2.0, ry - 4.0);
        glyph.line_to(rx + 1.0, ry - 4.3);
        glyph.move_to(rx + 3.2, ry + 1.5);
        glyph.line_to(rx + 2.0, ry + 4.0);
        glyph.line_to(rx - 1.0, ry + 4.3);
        let glyph_stroke = gsk::Stroke::new(1.6);
        glyph_stroke.set_line_cap(gsk::LineCap::Round);
        glyph_stroke.set_line_join(gsk::LineJoin::Round);
        snap.append_stroke(&glyph.to_path(), &glyph_stroke, &rgba(black, 0.9));

        // The round buttons next to the box.
        if let Some(pos) = self.xform_buttons() {
            let (x0, y0) = pos[0];
            let pill = graphene::Rect::new(x0 - BTN_PAD, y0 - BTN_PAD, 2.0 * BTN + BTN_GAP + 2.0 * BTN_PAD, BTN + 2.0 * BTN_PAD);
            card(snap, pill, pill.height() * 0.5);
            let hovered = t.drag.is_none().then_some(t.hover);
            for (i, (bx, by)) in pos.into_iter().enumerate() {
                let apply = i == 1;
                let lit = hovered == Some(if apply { Hit::Apply } else { Hit::Cancel });
                let fill = match (apply, lit) {
                    (true, false) => rgba(accent, 1.0),
                    (true, true) => rgba((0.4, 0.68, 1.0), 1.0),
                    (false, false) => rgba(white, 0.10),
                    (false, true) => rgba(white, 0.24),
                };
                rounded(snap, graphene::Rect::new(bx, by, BTN, BTN), BTN * 0.5, &fill);
                // The glyph, drawn as lines so it does not depend on a font.
                let (cx, cy) = (bx + BTN * 0.5, by + BTN * 0.5);
                let b = gsk::PathBuilder::new();
                if apply {
                    b.move_to(cx - 6.5, cy + 0.5);
                    b.line_to(cx - 2.0, cy + 5.0);
                    b.line_to(cx + 6.5, cy - 5.0);
                } else {
                    b.move_to(cx - 5.0, cy - 5.0);
                    b.line_to(cx + 5.0, cy + 5.0);
                    b.move_to(cx + 5.0, cy - 5.0);
                    b.line_to(cx - 5.0, cy + 5.0);
                }
                let stroke = gsk::Stroke::new(2.4);
                stroke.set_line_cap(gsk::LineCap::Round);
                stroke.set_line_join(gsk::LineJoin::Round);
                snap.append_stroke(&b.to_path(), &stroke, &rgba(white, 1.0));
            }
        }

        // The information panel, bottom left.
        hud.set_width(((widget.0 - 48).max(240) * gtk::pango::SCALE).min(420 * gtk::pango::SCALE));
        hud.set_wrap(gtk::pango::WrapMode::WordChar);
        hud.set_markup(&t.hud(self.shift));
        let (tw, th) = hud.pixel_size();
        let (tw, th, pad) = (tw as f32, th as f32, 14.0_f32);
        // It comes in the way the short messages do: a quick ease-in fade while rising a few pixels.
        let appear = smoothstep((glib::monotonic_time() - t.born) as f32 / NOTICE_IN_US as f32);
        let r = graphene::Rect::new(16.0, (widget.1 as f32 - th - 2.0 * pad - 16.0).max(4.0) + (1.0 - appear) * 8.0, tw + 2.0 * pad, th + 2.0 * pad);
        snap.push_opacity(appear as f64);
        card(snap, r, 12.0);
        snap.save();
        snap.translate(&graphene::Point::new(r.x() + pad, r.y() + pad));
        snap.append_layout(hud, &rgba(white, 1.0));
        snap.restore();
        snap.pop();
    }

    /// Where the cancel and apply buttons go (top-left of each, screen pixels): centred under
    /// the box, or above it, or beside it, or in it: the first spot that fits the window and keeps
    /// clear of the rotate handle and its stem (they used to overlap, so the press went to the
    /// button instead of the rotation).
    fn xform_buttons(&self) -> Option<[(f32, f32); 2]> {
        let t = self.transform.as_ref()?;
        let (v, xf) = (self.view, t.xf);
        let pts = xf.corners().map(|(x, y)| v.to_screen(x, y));
        let min = |f: fn(&(f64, f64)) -> f64| pts.iter().map(f).fold(f64::MAX, f64::min) as f32;
        let max = |f: fn(&(f64, f64)) -> f64| pts.iter().map(f).fold(f64::MIN, f64::max) as f32;
        let (x0, x1, y0, y1) = (min(|p| p.0), max(|p| p.0), min(|p| p.1), max(|p| p.1));
        let (w, h) = (self.last_size.0 as f32, self.last_size.1 as f32);
        let total = 2.0 * BTN + BTN_GAP;
        let (pill_w, pill_h) = (total + 2.0 * BTN_PAD, BTN + 2.0 * BTN_PAD);
        let (lo_x, hi_x) = (BTN_PAD + 4.0, (w - total - BTN_PAD - 4.0).max(BTN_PAD + 4.0));
        let mid_x = ((x0 + x1) * 0.5 - total * 0.5).clamp(lo_x, hi_x);
        let reach = 24.0 + BTN_PAD; // clear of the box's own handles
        // The rotate handle sits ROTATE_GAP above the top edge (in the box's own axes), so a row
        // above the box has to clear it too.
        let rotate_gap = 26.0 + HANDLE_GRAB as f32 + BTN_PAD;
        let below = y1 + reach;
        let above = y0 - rotate_gap - BTN;
        let inside = ((y0 + y1) * 0.5 - BTN * 0.5).clamp(44.0, (h - BTN - BTN_PAD - 4.0).max(44.0));

        // The rotate handle's grab circle and its stem, in screen pixels.
        let top = xf.handle_point(Handle { hx: 0, hy: -1 });
        let rot = xf.rotation_handle_point(26.0 / v.zoom);
        let (top, rot) = (v.to_screen(top.0, top.1), v.to_screen(rot.0, rot.1));
        // How far a point is from a rectangle (0 inside it).
        let dist_to = |rx: f32, ry: f32, px: f64, py: f64| -> f64 {
            let dx = (rx as f64 - px).max(0.0).max(px - (rx + pill_w) as f64);
            let dy = (ry as f64 - py).max(0.0).max(py - (ry + pill_h) as f64);
            (dx * dx + dy * dy).sqrt()
        };
        let clear = |x: f32, y: f32| -> bool {
            let (rx, ry) = (x - BTN_PAD, y - BTN_PAD);
            if dist_to(rx, ry, rot.0, rot.1) < HANDLE_GRAB + 4.0 {
                return false;
            }
            (0..=6).all(|i| {
                let f = i as f64 / 6.0;
                dist_to(rx, ry, top.0 + (rot.0 - top.0) * f, top.1 + (rot.1 - top.1) * f) > 6.0
            })
        };
        let fits_y = |y: f32| y >= 44.0 && y + BTN + BTN_PAD <= h;
        let shift = total + 2.0 * BTN_PAD + 8.0;
        let mut spots: Vec<(f32, f32)> = vec![(mid_x, below), (mid_x, above)];
        for dx in [-shift, shift] {
            spots.push(((mid_x + dx).clamp(lo_x, hi_x), below));
            spots.push(((mid_x + dx).clamp(lo_x, hi_x), above));
        }
        spots.push((mid_x, inside));
        for dx in [-shift, shift] {
            spots.push(((mid_x + dx).clamp(lo_x, hi_x), inside));
        }
        let (x, y) = spots
            .iter()
            .copied()
            .find(|&(x, y)| fits_y(y) && clear(x, y))
            // Nothing fits (a tiny window): fall back to the old order, wherever it lands.
            .unwrap_or(if fits_y(below) { (mid_x, below) } else if fits_y(above) { (mid_x, above) } else { (mid_x, inside) });
        Some([(x, y), (x + BTN + BTN_GAP, y)])
    }

    /// A short message (see `say`), bottom centre. It rises in quickly and fades out slowly.
    fn draw_notice(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        let Some((text, since, last, hop)) = self.notice.as_ref() else { return };
        let now = glib::monotonic_time();
        let appear = smoothstep((now - *since) as f32 / NOTICE_IN_US as f32);
        let alpha = notice_alpha(now - *since, now - *last);
        if alpha <= 0.003 {
            return;
        }
        label.set_markup(&notice_markup(text));
        let (tw, th) = label.pixel_size();
        let (tw, th, pad) = (tw as f32, th as f32, 12.0_f32);
        // Slides up a few pixels as it appears; each repeat of the message hops it up and back
        // (opacity is left alone: the hop alone shows that the input was taken).
        let u = ((now - *hop) as f32 / NOTICE_HOP_US as f32).clamp(0.0, 1.0);
        let rise = (1.0 - appear) * 8.0 - 4.0 * NOTICE_HOP_PX * u * (1.0 - u);
        let r = graphene::Rect::new(
            ((widget.0 as f32 - tw - 2.0 * pad) * 0.5).max(4.0),
            widget.1 as f32 - (th + 2.0 * pad) - 28.0 + rise,
            tw + 2.0 * pad,
            th + 2.0 * pad,
        );
        snap.push_opacity(alpha as f64);
        card(snap, r, r.height() * 0.5);
        snap.save();
        snap.translate(&graphene::Point::new(r.x() + pad, r.y() + pad));
        snap.append_layout(label, &gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
        snap.restore();
        snap.pop();
    }

    // ---- cursor ------------------------------------------------------------

    /// Brush cursor: (screen x, screen y, size in canvas pixels, roundness 0..=1). None = hidden.
    fn cursor_spec(&self) -> Option<(f64, f64, i32, f64)> {
        if !self.inside || self.space || self.picking || self.mode == Mode::Pan || self.transform.is_some() {
            return None;
        }
        if self.frame_view.held || self.mode == Mode::Frame {
            return None; // (the system cursor shows what a press would grab)
        }
        if self.effect_active && self.effect_centre.is_some() {
            return None; // (the system crosshair points at where the centre would go)
        }
        let (st, pressure) = if self.mode == Mode::Draw {
            let st = self.stroke.as_ref().map_or_else(|| self.style(self.tool), |s| s.style());
            (st, Some(self.pressure))
        } else {
            (self.style(self.hover_tool()), None)
        };
        // Hovering (no pressure) shows the default size; touching follows pressure.
        let width = pressure.map_or(st.default_width, |p| {
            self.stroke.as_ref().and_then(Stroke::width_now).unwrap_or_else(|| st.width(&crate::brush::dynamics::Sample::at(p)))
        });
        let (x, y) = self.resize.map_or(self.pointer, |r| r.anchor); // locked while resizing
        Some((x, y, brush_px(width), st.roundness))
    }

    /// The tool the cursor is showing: the one drawing right now, else the one a touch would use.
    fn cursor_tool(&self) -> Tool {
        if self.mode == Mode::Draw {
            if let Some(s) = self.stroke.as_ref() {
                // Only the eraser writes the blank pixel.
                return if s.style().blend {
                    Tool::Blend
                } else if s.style().pixel == 0 {
                    Tool::Eraser
                } else {
                    Tool::Pen
                };
            }
        }
        self.hover_tool()
    }

    /// True while a stroke is down (the cursor shows it: see `cursor_lines`).
    fn drawing(&self) -> bool {
        self.mode == Mode::Draw && self.stroke.is_some()
    }

    /// The brush cursor's (line, halo) colours: white over a dark halo, the accent while drawing.
    fn cursor_lines(&self) -> (gdk::RGBA, gdk::RGBA) {
        if self.drawing() { (CURSOR_LINE_DRAWING, CURSOR_HALO_DRAWING) } else { (CURSOR_LINE, CURSOR_HALO) }
    }

    /// A small card with the tool's name next to the brush cursor (like the colour picker's),
    /// beside the footprint and flipped to the other side near the window's edge.
    fn draw_tool_tag(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32), cur: (f64, f64, i32, f64), text: &str) {
        label.set_markup(&format!("<span foreground=\"#e8eaed\">{text}</span>"));
        let (tw, th) = label.pixel_size();
        let pad = 8.0_f32;
        let (w, h) = (tw as f32 + 2.0 * pad, th as f32 + 2.0 * pad);
        let (x, y) = (self.pointer.0.round() as f32, self.pointer.1.round() as f32);
        // Clear of the footprint, but never far away when the brush is huge.
        let reach = (cur.2 as f64 * self.view.zoom * 0.5).min(120.0) as f32 + 12.0;
        let px = if x + reach + w > widget.0 as f32 { x - reach - w } else { x + reach };
        let py = if y + reach + h > widget.1 as f32 { y - reach - h } else { y + reach };
        let (px, py) = (px.max(4.0), py.max(4.0));
        card(snap, graphene::Rect::new(px, py, w, h), 10.0);
        snap.save();
        snap.translate(&graphene::Point::new(px + pad, py + pad));
        snap.append_layout(label, &gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
        snap.restore();
    }

    // ---- drawing -----------------------------------------------------------

    /// The final sampling step for tiles. Lanczos3 is already baked into zoomed-out mip textures.
    fn scaling_filter(&self) -> gsk::ScalingFilter {
        match self.filter {
            FilterMode::Smooth if self.view.zoom < 1.0 => gsk::ScalingFilter::Linear,
            _ => gsk::ScalingFilter::Nearest,
        }
    }

    /// The floating transform uses linear reconstruction when reduced; the regular canvas uses
    /// the GPU Lanczos3 mip path above.
    /// `own` is the picture's real size (its texture may be a reduced preview of it).
    fn floating_filter(&self, own: (i32, i32), xf: &Xf) -> gsk::ScalingFilter {
        let stretch = |shown: i32, own: i32| shown.abs().max(1) as f64 / own.max(1) as f64;
        let (sx, sy) = (stretch(xf.w(), own.0), stretch(xf.h(), own.1));
        match self.filter {
            FilterMode::Smooth if self.view.zoom * sx.min(sy) < 1.0 => gsk::ScalingFilter::Linear,
            _ => gsk::ScalingFilter::Nearest,
        }
    }

    /// With the canvas out of the window, light spills into it from under the canvas, from where
    /// the canvas really is: it fades in as the canvas leaves, reaches a little further with the
    /// distance, and as the canvas comes back it settles round the canvas's edge and goes. This
    /// steps it (once per frame, before the scene, whose GPU overlay draws it).
    fn step_hint(&mut self, (w, h): (i32, i32)) {
        let (wf, hf) = (w as f64, h as f64);
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (cx, cy) in [(0.0, 0.0), (cw, 0.0), (0.0, ch), (cw, ch)] {
            let (x, y) = self.view.to_screen(cx, cy);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        let gap = (x0 - wf).max(-x1).max(0.0).hypot((y0 - hf).max(-y1).max(0.0));
        self.hint.gap = gap as f32;
        let now = glib::monotonic_time();
        let dt = if self.hint.last == 0 { 0.0 } else { ((now - self.hint.last) as f32 / 1_000_000.0).min(0.1) };
        self.hint.last = now;
        // Wanted strength: none while it is in view, rising smoothly over the first 160 px of gap.
        let target = {
            let t = (gap / 160.0).clamp(0.0, 1.0) as f32;
            t * t * (3.0 - 2.0 * t)
        };
        if target > 0.0 {
            self.hint.far = (1.0 - (-gap / 2000.0).exp()) as f32;
        }
        // Ease towards it: gently up, quickly down (back in view, it should get out of the way).
        let tau = if target > self.hint.level { 0.30 } else { 0.09 };
        self.hint.level += (target - self.hint.level) * (1.0 - (-dt / tau).exp());
        self.hint.live = target > 0.0 || self.hint.level > 0.004;
        if !self.hint.live {
            self.hint.level = 0.0;
            self.hint.last = 0;
        }
    }

    /// The way-back light for the GPU overlay: (strength, gap, spread, corner radius), all off
    /// while it is not showing.
    fn hint_glow(&self) -> (f32, f32, f32, f32) {
        if !self.hint.live {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let now = glib::monotonic_time();
        (self.hint.strength(now), self.hint.gap, self.hint.spread(), self.canvas_corner_radius() as f32)
    }

    /// The way-back light's colours: themed on the living background, else cool white and the
    /// accent.
    fn hint_colours(&self) -> ([f32; 3], [f32; 3], f32, f32) {
        self.backdrop.hint_colours().unwrap_or(([0.86, 0.91, 1.0], [ACCENT.0, ACCENT.1, ACCENT.2], 0.0, 0.3))
    }

    /// Without the GPU overlay: a soft glow from the window's edge, where the line from the
    /// window's middle to the canvas's leaves it (worked out afresh every frame).
    fn draw_offscreen_hint(&mut self, snap: &gtk::Snapshot, (w, h): (i32, i32)) {
        if !self.hint.live || self.hint.on_gpu {
            return;
        }
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        let (mx, my) = self.view.to_screen(cw * 0.5, ch * 0.5);
        let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
        let (dx, dy) = (mx as f32 - cx, my as f32 - cy);
        let len = dx.hypot(dy);
        if len < 1.0 {
            return;
        }
        let (dx, dy) = (dx / len, dy / len);
        let tx = if dx.abs() > 1e-4 { cx / dx.abs() } else { f32::MAX };
        let ty = if dy.abs() > 1e-4 { cy / dy.abs() } else { f32::MAX };
        // (Back in view, the canvas's middle is nearer than the edge: the glow sits there.)
        let t = tx.min(ty).min(len);
        let (px, py) = (cx + dx * t, cy + dy * t);
        let radius = self.hint.spread();
        let (near, _, k, _) = self.hint_colours();
        let peak = self.hint.strength(glib::monotonic_time()) * 0.9 * (1.0 + 0.4 * k);
        let [r, g, b] = near;
        let stops = [
            gsk::ColorStop::new(0.0, gdk::RGBA::new(r, g, b, peak)),
            gsk::ColorStop::new(0.2, gdk::RGBA::new(r, g, b, peak * 0.72)),
            gsk::ColorStop::new(0.4, gdk::RGBA::new(r, g, b, peak * 0.40)),
            gsk::ColorStop::new(0.6, gdk::RGBA::new(r, g, b, peak * 0.17)),
            gsk::ColorStop::new(0.8, gdk::RGBA::new(r, g, b, peak * 0.045)),
            gsk::ColorStop::new(1.0, gdk::RGBA::new(r, g, b, 0.0)),
        ];
        snap.append_radial_gradient(
            &graphene::Rect::new(px - radius, py - radius, 2.0 * radius, 2.0 * radius),
            &graphene::Point::new(px, py),
            radius,
            radius,
            0.0,
            1.0,
            &stops,
        );
    }

    /// The picture for a view rolled by some angle (not a quarter turn). Drawing the tiles
    /// through a rotated transform with rotated clips is something GSK can only do by drawing
    /// every tile off-screen first and then turning *that* image: slow with many tiles, blurred
    /// by the filter, and the anti-aliased edges of neighbouring clips leave seams (which show
    /// most where pixels are translucent, since overlapping the tiles to hide them blends the
    /// overlap twice). So the screen's pixels are looked up here instead (on all cores, once per
    /// change of the view or the drawing, not per frame) and drawn as one image 1:1 with the
    /// screen: no tiles, no clips, nothing turned or scaled afterwards, so no seam is possible.
    /// Where a canvas pixel is a screen pixel or more, the lookup is nearest neighbour (hard
    /// pixels); zoomed out it averages a few points per screen pixel instead of skipping most
    /// canvas pixels.
    fn draw_rolled(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        crate::perf::cpu_picture();
        let (rx0, ry0, rx1, ry1) = (region.0 as f64, region.1 as f64, region.2 as f64, region.3 as f64);
        let v = self.view;
        let dpi = v.dpi.max(1.0);
        // How many canvas pixels one device pixel spans (per side): that many points are averaged
        // per side when smoothing is on and the canvas is shown smaller than it is.
        let span = 1.0 / (v.zoom * dpi).max(1e-9);
        let n = match self.filter {
            FilterMode::Smooth if span > 1.0 => (span.ceil() as usize).min(ROLL_MAX_SAMPLES),
            _ => 1,
        };
        // While a transform floats, the stack is drawn in two parts so the floating picture can sit
        // between them: the layers up to the one it came from, then the layers above that.
        let split = self.transform.is_some();
        let stamp = self.doc.composite_stamp().wrapping_mul(31).wrapping_add(split as u64);
        let upper_wanted = split && self.doc.has_visible_above_active();
        // The pan (ox, oy) is NOT part of the key: moving the view only slides the picture.
        let key = (
            stamp,
            [v.zoom, v.angle, v.dpi, v.flip_x as u8 as f64, v.flip_y as u8 as f64, n as f64, rx1 - rx0, ry1 - ry0],
        );
        let old = self.rot_cache.take();
        let fresh = old.filter(|c| c.key == key && (!upper_wanted || c.above.is_some()));
        // How far the pan has carried the picture, in whole device pixels.
        let slide = |a: f64, anchor: f64| ((a - anchor) * dpi).round() / dpi;
        let covers = fresh.as_ref().is_some_and(|c| {
            let (x0, y0) = (c.origin.0 + slide(v.ox, c.anchor.0), c.origin.1 + slide(v.oy, c.anchor.1));
            let eps = 1e-6;
            x0 <= rx0 + eps && y0 <= ry0 + eps && x0 + c.size.0 as f64 / dpi >= rx1 - eps && y0 + c.size.1 as f64 / dpi >= ry1 - eps
        });
        let buf = match fresh {
            Some(c) if covers => c,
            fresh => {
                // A new picture, centred on what is on screen now, with some room all round so
                // that panning a while does not need another one.
                let (mx, my) = (((rx1 - rx0) * dpi * 0.15).max(64.0).ceil(), ((ry1 - ry0) * dpi * 0.15).max(64.0).ceil());
                let (dx0, dy0) = ((rx0 * dpi - mx).floor(), (ry0 * dpi - my).floor());
                let (dx1, dy1) = ((rx1 * dpi + mx).ceil(), (ry1 * dpi + my).ceil());
                let (nbw, nbh) = ((dx1 - dx0).max(1.0) as usize, (dy1 - dy0).max(1.0) as usize);
                let origin = (dx0 / dpi, dy0 / dpi);
                // The new picture is sampled for the offset the old one has been slid to, so
                // the pixels it keeps and the ones it samples agree exactly.
                let anchor = fresh
                    .as_ref()
                    .map_or((v.ox, v.oy), |c| (c.anchor.0 + slide(v.ox, c.anchor.0), c.anchor.1 + slide(v.oy, c.anchor.1)));
                let mut va = v;
                (va.ox, va.oy) = anchor;
                // The canvas point under the middle of new device pixel (i, j), and how it moves per pixel.
                let mid = |i: f64, j: f64| va.to_canvas(origin.0 + (i + 0.5) / dpi, origin.1 + (j + 0.5) / dpi);
                let (c0x, c0y) = mid(0.0, 0.0);
                let (ax, ay) = mid(1.0, 0.0);
                let (bx, by) = mid(0.0, 1.0);
                let (ux, uy, vx, vy) = (ax - c0x, ay - c0y, bx - c0x, by - c0y);
                // Where the old picture lies in the new one (whole device pixels), if there is one.
                let kept = fresh.as_ref().map(|c| {
                    let sx = ((c.origin.0 + (anchor.0 - c.anchor.0) - origin.0) * dpi).round() as i64;
                    let sy = ((c.origin.1 + (anchor.1 - c.anchor.1) - origin.1) * dpi).round() as i64;
                    (sx, sy, c.size.0 as i64, c.size.1 as i64)
                });
                let (w, h) = (nbw as i64, nbh as i64);
                let (kx0, kx1, ky0, ky1) = match kept {
                    Some((sx, sy, ow, oh)) => (sx.max(0), (sx + ow).min(w), sy.max(0), (sy + oh).min(h)),
                    None => (0, 0, 0, 0),
                };
                let has_kept = kx0 < kx1 && ky0 < ky1;
                // What still has to be sampled: everything, or the strips round what is kept.
                let mut strips: Vec<(usize, usize, usize, usize)> = Vec::new();
                if !has_kept {
                    strips.push((0, 0, nbw, nbh));
                } else {
                    let r = |x: i64, y: i64, w: i64, h: i64| (x as usize, y as usize, w as usize, h as usize);
                    if ky0 > 0 {
                        strips.push(r(0, 0, w, ky0));
                    }
                    if ky1 < h {
                        strips.push(r(0, ky1, w, h - ky1));
                    }
                    if kx0 > 0 {
                        strips.push(r(0, ky0, kx0, ky1 - ky0));
                    }
                    if kx1 < w {
                        strips.push(r(kx1, ky0, w - kx1, ky1 - ky0));
                    }
                }
                let make = |old_part: Option<&RollPart>, part: &dyn Fn() -> doc::LayerPart| -> RollPart {
                    let mut out = vec![0u8; nbw * nbh * 4];
                    if let (Some(old_part), Some((sx, sy, ow, _))) = (old_part, kept) {
                        if has_kept {
                            let len = (kx1 - kx0) as usize * 4;
                            for j in ky0..ky1 {
                                let src = (((j - sy) * ow + (kx0 - sx)) * 4) as usize;
                                let dst = ((j * w + kx0) * 4) as usize;
                                out[dst..dst + len].copy_from_slice(&old_part.bytes[src..src + len]);
                            }
                        }
                    }
                    for &(sx, sy, sw, sh) in &strips {
                        let (sxf, syf) = (sx as f64, sy as f64);
                        let bytes = self.doc.sample_area_part(sw, sh, n, part(), |i, j| {
                            let (i, j) = (i + sxf, j + syf);
                            (c0x + i * ux + j * vx, c0y + i * uy + j * vy)
                        });
                        for row in 0..sh {
                            let src = row * sw * 4;
                            let dst = ((sy + row) * nbw + sx) * 4;
                            out[dst..dst + sw * 4].copy_from_slice(&bytes[src..src + sw * 4]);
                        }
                    }
                    let bytes = Arc::new(out);
                    let tex = gdk::MemoryTexture::new(
                        nbw as i32,
                        nbh as i32,
                        gdk::MemoryFormat::R8g8b8a8Premultiplied,
                        &glib::Bytes::from_owned(SharedBytes(bytes.clone())),
                        nbw * 4,
                    )
                    .upcast::<gdk::Texture>();
                    RollPart { bytes, tex }
                };
                let lower_part = || if split { doc::LayerPart::UpToActive } else { doc::LayerPart::All };
                let lower = make(fresh.as_ref().map(|c| &c.lower), &lower_part);
                let above = if upper_wanted {
                    Some(make(fresh.as_ref().and_then(|c| c.above.as_ref()), &|| doc::LayerPart::AboveActive))
                } else {
                    None
                };
                RollBuf { key, anchor, origin, size: (nbw, nbh), lower, above }
            }
        };
        let (dx, dy) = (slide(v.ox, buf.anchor.0), slide(v.oy, buf.anchor.1));
        let rect = graphene::Rect::new(
            (buf.origin.0 + dx) as f32,
            (buf.origin.1 + dy) as f32,
            (buf.size.0 as f64 / dpi) as f32,
            (buf.size.1 as f64 / dpi) as f32,
        );
        // (The picture is a bit bigger than the window: keep it from drawing outside it.)
        let window = graphene::Rect::new(region.0, region.1, region.2 - region.0, region.3 - region.1);
        snap.push_clip(&window);
        snap.append_scaled_texture(&buf.lower.tex, gsk::ScalingFilter::Nearest, &rect);
        snap.pop();
        if split {
            self.draw_floating(snap);
            if let Some(above) = buf.above.as_ref().filter(|_| upper_wanted) {
                snap.push_clip(&window);
                snap.append_scaled_texture(&above.tex, gsk::ScalingFilter::Nearest, &rect);
                snap.pop();
            }
        }
        self.rot_cache = Some(buf);
    }

    /// The tiles of the region drawn by the GPU canvas compositor (see gpu_canvas.rs): every tile
    /// of every visible layer composited into one texture, appended as a single node. A running
    /// transform's floating picture is drawn in the same pass, between the layers it belongs
    /// between. Upright views (quarter turns and mirrors included) place tiles on whole device
    /// pixels like the GSK path; a freely rolled view draws them in canvas space through the
    /// view's matrix (shared tile edges, gutters under the filter: no seams). False if the
    /// compositor failed (it has switched itself off).
    #[allow(clippy::too_many_arguments)]
    fn draw_tiles_gpu(
        &mut self,
        snap: &gtk::Snapshot,
        region: (f32, f32, f32, f32),
        (tx0, ty0, tx1, ty1): (i32, i32, i32, i32),
        layer_order: &[usize],
        active_layer: usize,
        rolled: bool,
    ) -> bool {
        use crate::gpu_canvas::{Affine, CanvasShape, Finish, FloatDraw, Frame, FrameView};
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let (buf, gut) = (doc::BUF as f64, doc::GUTTER as f64);
        let (rx0, ry0, rx1, ry1) = region;
        let rect = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);

        // The floating transform: its picture goes to the GPU once per session.
        if self.transform.is_none() {
            self.tile_cache.gpu_clear_float();
        }
        let float = match self.transform.as_ref() {
            Some(t) => {
                let id = t.tex.as_ptr() as usize as u64;
                if !self.tile_cache.gpu_set_float(id, &t.tex) {
                    return false;
                }
                let xf = t.xf;
                let (w, h) = (xf.w() as f64, xf.h() as f64);
                let (cx, cy) = xf.center();
                let (sn, cs) = xf.angle_rad().sin_cos();
                let (fx, fy) = (if xf.flip_x { -1.0 } else { 1.0 }, if xf.flip_y { -1.0 } else { 1.0 });
                // Own space: the picture centred on the origin, unturned and unmirrored.
                let to_canvas = move |x: f64, y: f64| {
                    let (x, y) = (x * fx, y * fy);
                    (cx + x * cs - y * sn, cy + x * sn + y * cs)
                };
                let to_screen = |x: f64, y: f64| {
                    let (px, py) = to_canvas(x, y);
                    let (sx, sy) = v.to_screen(px, py);
                    (sx - rx0 as f64, sy - ry0 as f64)
                };
                let after = layer_order.iter().filter(|&&i| i <= active_layer).count();
                Some((
                    after,
                    FloatDraw {
                        id,
                        rect: [(-w * 0.5) as f32, (-h * 0.5) as f32, (w * 0.5) as f32, (h * 0.5) as f32],
                        to_screen: Affine::from_fn(to_screen),
                        to_canvas: Affine::from_fn(to_canvas),
                        outside_opacity: 0.4,
                        canvas: [cw as f32, ch as f32],
                        linear: self.floating_filter(t.src.size(), &xf) == gsk::ScalingFilter::Linear,
                    },
                ))
            }
            None => None,
        };

        // The canvas's own look (fill, fading checker) and outline, finished by the GPU too: one
        // antialiased edge for everything, in any shape, nothing of it left to GSK.
        let finish = {
            let fade = level_fade(checker_level(self.checker_clock()));
            let (light, dark) = if fade < 0.004 { (0.0, 0.0) } else { (CHECKER_LIGHT * fade, CHECKER_DARK * fade) };
            let radius = self.canvas_corner_radius() as f32;
            let fill = [TRANSPARENT.0, TRANSPARENT.1, TRANSPARENT.2];
            let scale = v.dpi.max(1.0) as f32;
            if rolled {
                // Moving freely (or rolled): the outline is the canvas's, in canvas pixels.
                let zoom = v.zoom.max(1e-6) as f32;
                Finish {
                    to_shape: Affine::from_fn(|x, y| v.to_canvas(x + rx0 as f64, y + ry0 as f64)),
                    px: zoom * scale,
                    shape: CanvasShape::RoundedRect { rect: [0.0, 0.0, cw as f32, ch as f32], radius: radius / zoom },
                    snapped: false,
                    fill,
                    checker: (CHECKER_CELL / zoom, light, dark),
                }
            } else {
                // Snapped: the outline is the canvas's whole-pixel rectangle on screen.
                let (px0, py0, px1, py1) = v.screen_rect(0.0, 0.0, cw as f64, ch as f64);
                let rect = [px0 as f32 - rx0, py0 as f32 - ry0, px1 as f32 - rx0, py1 as f32 - ry0];
                Finish {
                    to_shape: Affine::IDENTITY,
                    px: scale,
                    shape: CanvasShape::RoundedRect { rect, radius },
                    snapped: true,
                    fill,
                    checker: (CHECKER_CELL, light, dark),
                }
            }
        };

        // Nothing that shapes the picture changed since the last frame (the cursor moved, an
        // overlay animates...): show the same texture again. On a huge canvas this skips walking
        // thousands of tiles every frame.
        let key = {
            let (stamp_a, stamp_b, stamp_c) = self.tile_cache.content_stamp();
            let mut key = vec![
                self.doc.document_id(),
                self.doc.composite_stamp(),
                self.doc.render_structure_stamp(),
                stamp_a,
                stamp_b,
                stamp_c as u64,
                ((tx0 as u64) << 48) ^ ((ty0 as u64) << 32) ^ ((tx1 as u64) << 16) ^ ty1 as u64,
                (self.scaling_filter() == gsk::ScalingFilter::Linear) as u64,
                rolled as u64,
            ];
            key.extend(
                [v.zoom, v.ox, v.oy, v.angle, v.dpi, v.sx(), v.sy(), rx0 as f64, ry0 as f64, rx1 as f64, ry1 as f64]
                    .map(f64::to_bits),
            );
            for &layer in layer_order {
                key.push(layer as u64);
                key.push(self.doc.layer_opacity(layer).to_bits());
            }
            key.extend([finish.checker.1, finish.checker.2, finish.px].map(|x| x.to_bits() as u64));
            let CanvasShape::RoundedRect { rect, radius } = finish.shape;
            key.extend(rect.iter().chain([&radius]).map(|x| x.to_bits() as u64));
            if let Some((after, f)) = &float {
                key.push(*after as u64);
                key.push(f.id);
                key.push(f.linear as u64);
                key.extend(f.to_screen.m.iter().chain(&f.to_screen.t).map(|x| x.to_bits() as u64));
            }
            key
        };
        if let Some((last_key, texture)) = self.gpu_frame.as_ref()
            && *last_key == key
        {
            snap.append_texture(texture, &rect);
            return true;
        }

        // What each tile position draws: in screen space (upright views) the tile's own snapped
        // rectangle and where its whole texture, gutter included, goes; in canvas space (rolled)
        // simply the tile's canvas rectangle and its texture's.
        let mut places: Vec<(i32, i32, [f32; 4], [f32; 4])> = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let (c0x, c0y) = ((tx * doc::TILE) as f64, (ty * doc::TILE) as f64);
                let (c1x, c1y) = (((tx + 1) * doc::TILE).min(cw) as f64, ((ty + 1) * doc::TILE).min(ch) as f64);
                if rolled {
                    let r = [c0x as f32, c0y as f32, c1x as f32, c1y as f32];
                    let q = [(c0x - gut) as f32, (c0y - gut) as f32, buf as f32, buf as f32];
                    places.push((tx, ty, r, q));
                    continue;
                }
                let Some(([sx0, sy0, sx1, sy1], [qx0, qy0, qx1, qy1])) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else {
                    continue;
                };
                let clip = [(sx0 as f32 - rx0), (sy0 as f32 - ry0), (sx1 as f32 - rx0), (sy1 as f32 - ry0)];
                let quad = [(qx0 as f32 - rx0), (qy0 as f32 - ry0), (qx1 - qx0) as f32, (qy1 - qy0) as f32];
                places.push((tx, ty, clip, quad));
            }
        }

        let mut holes = 0u64;
        let mut frame = Frame {
            layers: Vec::with_capacity(layer_order.len()),
            space: rolled.then(|| {
                Affine::from_fn(|x, y| {
                    let (sx, sy) = v.to_screen(x, y);
                    (sx - rx0 as f64, sy - ry0 as f64)
                })
            }),
            float,
            finish: Some(finish),
        };
        let verify = VERIFY_FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let mut drawn = Vec::new();
        for &layer_index in layer_order {
            let opacity = self.doc.layer_opacity(layer_index) as f32;
            let mut tiles = Vec::with_capacity(places.len());
            for &(tx, ty, clip, quad) in &places {
                match self.tile_cache.tile_texture(&self.doc, layer_index, tx, ty) {
                    Some(crate::render::TileTex::Gpu(slot)) => {
                        if verify {
                            drawn.push((layer_index, tx, ty, slot.clone()));
                        }
                        tiles.push((slot, clip, quad))
                    }
                    // (No metadata = an empty tile: nothing to show, not a hole.)
                    _ if self.doc.tile_render_metadata(layer_index, tx, ty).is_some() => holes += 1,
                    _ => {}
                }
            }
            frame.layers.push((opacity, tiles));
        }
        if holes > 0 {
            crate::perf::tile_holes(holes);
        }
        if verify && !drawn.is_empty() {
            let (checked, bad) = self.tile_cache.gpu_verify_frame(&self.doc, &drawn);
            crate::perf::frame_tiles_verified(checked, bad);
        }
        let (c, s) = v.cos_sin();
        let view = FrameView {
            size: (rx1 - rx0, ry1 - ry0),
            scale: v.dpi.max(1.0) as f32,
            turn: (c.round() as f32, s.round() as f32),
            flip: (v.sx().signum() as f32, v.sy().signum() as f32),
            linear: self.scaling_filter() == gsk::ScalingFilter::Linear,
        };
        self.gpu_frame = None;
        let Some(texture) = self.tile_cache.gpu_render(view, &frame) else { return false };
        snap.append_texture(&texture, &rect);
        if verify && self.transform.is_none() {
            self.verify_composite(v, rx0, ry0);
        }
        // (Keyed after the tiles were walked: drawing may have uploaded prepared pictures.)
        let mut key = key;
        let (stamp_a, stamp_b, stamp_c) = self.tile_cache.content_stamp();
        key[3] = stamp_a;
        key[4] = stamp_b;
        key[5] = stamp_c as u64;
        self.gpu_frame = Some((key, texture));
        true
    }

    /// Verification: compare the composited frame with the document sampled on the CPU at the
    /// same view, in 8 x 8 device-pixel blocks (filters differ in detail; a misplaced or wrong
    /// tile differs everywhere it lies). Logs frames where blocks disagree.
    fn verify_composite(&mut self, v: View, rx0: f32, ry0: f32) {
        let Some((got, w, h)) = self.tile_cache.gpu_read_last_frame() else { return };
        let scale = v.dpi.max(1.0);
        let at = |x: f64, y: f64| v.to_canvas(rx0 as f64 + x / scale, ry0 as f64 + y / scale);
        let want = self.doc.sample_area(w as usize, h as usize, 2, at);
        let (bw, bh) = (w as usize / 8, h as usize / 8);
        let mut bad = 0usize;
        let mut first = None;
        for by in 0..bh {
            for bx in 0..bw {
                let mut d = [0i64; 4];
                for y in by * 8..by * 8 + 8 {
                    for x in bx * 8..bx * 8 + 8 {
                        let i = (y * w as usize + x) * 4;
                        for c in 0..4 {
                            d[c] += got[i + c] as i64 - want[i + c] as i64;
                        }
                    }
                }
                if d.iter().any(|d| d.abs() / 64 > 40) {
                    bad += 1;
                    first.get_or_insert((bx * 8, by * 8));
                }
            }
        }
        VERIFY_COMPOSITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if bad * 100 > bw * bh {
            let n = VERIFY_BAD_COMPOSITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "composite verify: {bad} of {} blocks differ (first at {first:?}); zoom {:.4} off ({:.1},{:.1}) gliding {} angle {} mip {}; stale tiles this frame {} (longest run {}, old pictures so far {})",
                bw * bh, v.zoom, v.ox, v.oy, v.gliding(), v.angle, crate::render::texture_mip_factor(v.zoom, v.dpi),
                self.tile_cache.verify_frame_stale, self.tile_cache.verify_stale_max, self.tile_cache.verify_ancient
            );
            if n < 4 {
                let dir = std::env::var("INKU_BENCH_SHOTS").unwrap_or_else(|_| "/tmp".into());
                let save = |name: &str, px: &[u8]| {
                    let bytes = glib::Bytes::from(px);
                    let tex = gdk::MemoryTexture::new(w as i32, h as i32, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, w as usize * 4);
                    let _ = tex.save_to_png(format!("{dir}/verify-{n}-{name}.png"));
                };
                save("gpu", &got);
                save("cpu", &want);
            }
        }
    }

    /// `draw_scene`, seen through the held-M value view: a colour matrix that keeps only the
    /// brightness, faded in and out by `ValueView::level`. Only what is shown changes.
    /// The canvas corners' radius on screen: 9 px at 100%, a little bigger zoomed out, smaller
    /// zoomed in; never more than a sixth of the canvas's shorter side on screen.
    fn canvas_corner_radius(&self) -> f64 {
        let zoom = self.view.zoom.max(1e-6);
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        (9.0 / zoom.sqrt()).min(12.0).min(cw.min(ch) * zoom / 6.0)
    }

    fn draw_scene_valued(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        self.value_view.step(glib::monotonic_time());
        let t = self.value_view.level;
        if t <= 0.0 {
            self.draw_scene(snap, region);
            return;
        }
        // Luma weights (as a "luminosity" check in other paint programs), on the shown colours.
        // GSK's layout: row i says where input channel i goes (as its CSS `grayscale()` does).
        const W: [f32; 3] = [0.299, 0.587, 0.114];
        let mut m = [0.0f32; 16];
        for i in 0..3 {
            for j in 0..3 {
                let identity = if i == j { 1.0 } else { 0.0 };
                m[i * 4 + j] = identity + (W[i] - identity) * t;
            }
        }
        m[15] = 1.0;
        snap.push_color_matrix(&graphene::Matrix::from_float(m), &graphene::Vec4::zero());
        self.draw_scene(snap, region);
        snap.pop();
    }

    /// Rounded canvas corners: the backdrop covers a quarter circle's outside at each corner.
    /// The radius is a fixed-ish size on screen, so the corners always read as rounded, yet the
    /// canvas pixels it hides shrink as you zoom in (about 9 px at 100%, under one at 300%+).
    fn draw_canvas_corners(&self, snap: &gtk::Snapshot, area: &graphene::Rect) {
        let v = self.view;
        let zoom = v.zoom.max(1e-6);
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        let screen = self.canvas_corner_radius();
        if screen < 0.5 {
            return;
        }
        let r = (screen / zoom) as f32; // in canvas pixels
        let e = (1.5 / zoom) as f32; // a little past the canvas edge, over its antialiasing
        // The ring between the corner's circle and one big enough to reach past the corner,
        // clipped to the corner's square: exactly the square minus the quarter disc.
        let big = (r + e) * 1.5;
        let (w, h) = (cw as f32, ch as f32);
        enter_canvas_space(snap, &v);
        let living = self.backdrop.texture().is_some();
        let flat = gdk::RGBA::new(BACKDROP.0, BACKDROP.1, BACKDROP.2, 1.0);
        for (cx, cy, sx, sy) in [(0.0, 0.0, 1.0, 1.0), (w, 0.0, -1.0, 1.0), (0.0, h, 1.0, -1.0), (w, h, -1.0, -1.0)] {
            // The circle's centre, r in from both edges, and the corner square (plus the slack).
            let (ox, oy) = (cx + sx * r, cy + sy * r);
            let (ax, bx) = (cx - sx * e, ox);
            let (ay, by) = (cy - sy * e, oy);
            snap.push_clip(&graphene::Rect::new(ax.min(bx), ay.min(by), (ax - bx).abs(), (ay - by).abs()));
            let outline = gsk::RoundedRect::from_rect(graphene::Rect::new(ox - big, oy - big, 2.0 * big, 2.0 * big), big);
            let width = big - r;
            if living {
                // The living background itself, through the corner's shape: exactly the pixels
                // around it, this very frame.
                // (GSK records a mask node's mask first, then its source.)
                snap.push_mask(gsk::MaskMode::Alpha);
                snap.append_border(&outline, &[width; 4], &[gdk::RGBA::WHITE; 4]);
                snap.pop();
                snap.save();
                // (Back to screen space: `enter_canvas_space` undone.)
                snap.scale(1.0 / v.sx() as f32, 1.0 / v.sy() as f32);
                snap.rotate(-v.angle as f32);
                snap.translate(&graphene::Point::new(-v.ox as f32, -v.oy as f32));
                self.backdrop.append(snap, area);
                snap.restore();
                snap.pop();
            } else {
                snap.append_border(&outline, &[width; 4], &[flat; 4]);
            }
            snap.pop();
        }
        snap.restore();
    }

    /// The time the checker's breath is drawn at: the frame clock's for this frame.
    fn checker_clock(&self) -> i64 {
        if self.frame_us != 0 { self.frame_us } else { glib::monotonic_time() }
    }

    /// The canvas under its layers, drawn by GSK (when the GPU canvas does not draw: it finishes
    /// its own). No layer is special and none is required: an empty canvas is simply
    /// transparent, drawn as a slightly lighter tone than the backdrop so its extent stays visible.
    fn draw_canvas_base(&self, snap: &gtk::Snapshot) {
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let aligned = v.is_axis_aligned();
        let clear = gdk::RGBA::new(TRANSPARENT.0, TRANSPARENT.1, TRANSPARENT.2, 1.0);
        let fade = level_fade(checker_level(self.checker_clock()));
        // (Snapped to whole pixels only when the picture on it is: not while gliding.)
        if aligned && !v.gliding() {
            let (px0, py0, px1, py1) = v.screen_rect(0.0, 0.0, cw as f64, ch as f64);
            let rect = graphene::Rect::new(px0 as f32, py0 as f32, (px1 - px0) as f32, (py1 - py0) as f32);
            snap.append_color(&clear, &rect);
            draw_checker(snap, &rect, CHECKER_CELL, fade);
        } else {
            enter_canvas_space(snap, &v);
            let rect = graphene::Rect::new(0.0, 0.0, cw as f32, ch as f32);
            snap.append_color(&clear, &rect);
            // (In canvas space a square is `cell / zoom` canvas pixels, so it keeps its size on screen.)
            draw_checker(snap, &rect, CHECKER_CELL / (v.zoom as f32).max(1e-6), fade);
            snap.restore();
        }
    }

    fn draw_scene(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        let (rx0, ry0, rx1, ry1) = region;
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let aligned = v.is_axis_aligned();

        let screen = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);
        {
            // (The glow around the canvas is part of the background: it needs the canvas's place.)
            let (o, x, y) = (v.to_canvas(0.0, 0.0), v.to_canvas(1.0, 0.0), v.to_canvas(0.0, 1.0));
            let (a, b) = (v.to_screen(0.0, 0.0), v.to_screen(1.0, 0.0));
            let place = crate::backdrop::Placement {
                size: (rx1, ry1),
                to_canvas: ([(x.0 - o.0) as f32, (x.1 - o.1) as f32, (y.0 - o.0) as f32, (y.1 - o.1) as f32], [o.0 as f32, o.1 as f32]),
                zoom: (b.0 - a.0).hypot(b.1 - a.1) as f32,
                canvas: (cw as f32, ch as f32),
                radius: self.canvas_corner_radius() as f32,
            };
            self.backdrop.step(self.frame_us, &place, self.mode != Mode::Idle, &self.doc);
        }
        if !self.backdrop.append(snap, &screen) {
            snap.append_color(&gdk::RGBA::new(BACKDROP.0, BACKDROP.1, BACKDROP.2, 1.0), &screen);
        }
        // Tiles that intersect the region (1px of slack: snapped tile rects can poke out). Once
        // the view is rolled, the region is a rotated rectangle on the canvas: take its corners.
        let (mut ax, mut ay, mut bx, mut by) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (sx, sy) in [
            (rx0 as f64 - 1.0, ry0 as f64 - 1.0),
            (rx1 as f64 + 1.0, ry0 as f64 - 1.0),
            (rx0 as f64 - 1.0, ry1 as f64 + 1.0),
            (rx1 as f64 + 1.0, ry1 as f64 + 1.0),
        ] {
            let (x, y) = v.to_canvas(sx, sy);
            (ax, ay, bx, by) = (ax.min(x), ay.min(y), bx.max(x), by.max(y));
        }
        let t = doc::TILE as f64;
        let (tw, th) = self.doc.tile_grid();
        let tx0 = ((ax / t).floor() as i32).max(0);
        let tx1 = ((bx / t).floor() as i32).min(tw - 1);
        let ty0 = ((ay / t).floor() as i32).max(0);
        let ty1 = ((by / t).floor() as i32).min(th - 1);

        // Presentation resources are cached here, outside the document's authoritative data.
        let layer_order = self.doc.visible_layer_indices();
        let active_layer = self.doc.active_index();
        // Mip textures keep zoomed-out views within the bounded per-tile byte budget. Only if the
        // visible set still exceeds that budget do we use the cached viewport compositor.
        let tile_mip = crate::render::texture_mip_factor(v.zoom, v.dpi);
        let tile_smooth = self.filter == FilterMode::Smooth;
        // Build ahead, off the UI thread: the mip level the zoom is heading for, and a ring of
        // tiles around the window for panning. (Only ever extra work for the worker: what is
        // shown is still decided by `tile_mip`, so the picture is the same as without it.)
        let tile_ring = crate::render::prefetch_ring(v.zoom, v.dpi);
        let tile_ahead = crate::render::prefetch_mip_factor(v.zoom, v.dpi).unwrap_or(0);
        // The GPU canvas draws any view (rolled ones too), and its texture budget is video
        // memory: when even that is short, the view is drawn from a coarser level, never dropped.
        let gpu = self.tile_cache.gpu_active();
        let tile_mip = if gpu {
            let positions = ((tx1 - tx0 + 1).max(0) * (ty1 - ty0 + 1).max(0)) as usize;
            crate::render::gpu_fit_mip(tile_mip, positions * layer_order.len())
        } else {
            tile_mip
        };
        let mut tile_aligned = (aligned || gpu)
            && self.tile_cache.prepare_visible_tiles(&mut self.doc, tx0, ty0, tx1, ty1, tile_mip, tile_smooth, tile_ring, tile_ahead);

        let filter = self.scaling_filter();
        let (buf, gut) = (doc::BUF as f64, doc::GUTTER as f64);

        // The GPU canvas: all tiles of all layers composited by wgpu into one texture, finished
        // with the canvas's fill, checker and outline. Otherwise GSK draws those first.
        let mut gpu_drawn = false;
        if !(tile_aligned && gpu) {
            self.draw_canvas_base(snap);
        }
        if tile_aligned && gpu {
            // While the camera glides, the tiles are placed by one continuous canvas -> screen
            // map (as for a rolled view), not snapped one by one to whole pixels: snapped tiles
            // each round differently every frame and would shimmer against each other.
            let continuous = !aligned || v.gliding();
            gpu_drawn = self.draw_tiles_gpu(snap, region, (tx0, ty0, tx1, ty1), &layer_order, active_layer, continuous);
            if !gpu_drawn {
                self.draw_canvas_base(snap);
                // The compositor gave up (and switched itself off): this frame, and every later
                // one, is drawn by the GSK tile path.
                tile_aligned = aligned && self.tile_cache.prepare_visible_tiles(
                    &mut self.doc,
                    tx0,
                    ty0,
                    tx1,
                    ty1,
                    tile_mip,
                    tile_smooth,
                    tile_ring,
                    tile_ahead,
                );
            }
        }

        if gpu_drawn {
            // (Drawn above, floating transform included.)
        } else if tile_aligned {
            // Rolled by a multiple of 90 degrees (or not at all): tile edges are snapped to whole
            // device pixels, and each texture is turned and mirrored about its own centre.
            let turned_or_mirrored = v.angle != 0.0 || v.flip_x || v.flip_y;
            let (fx, fy) = (v.sx().signum() as f32, v.sy().signum() as f32);
            let swapped = v.cos_sin().0 == 0.0; // a quarter or three quarters: x and y trade places
            // One tile position: its textures (with their opacities, bottom first) in its snapped
            // screen rectangle (see `View::snap_with_texture`).
            let draw_tile = |snap: &gtk::Snapshot, ([sx0, sy0, sx1, sy1], [qx0, qy0, qx1, qy1]): ([f64; 4], [f64; 4]), textures: &[(f64, gdk::Texture)]| {
                let (qw, qh) = (qx1 - qx0, qy1 - qy0);
                snap.push_clip(&graphene::Rect::new(sx0 as f32, sy0 as f32, (sx1 - sx0) as f32, (sy1 - sy0) as f32));
                let dest = if turned_or_mirrored {
                    snap.save();
                    snap.translate(&graphene::Point::new((qx0 + qw * 0.5) as f32, (qy0 + qh * 0.5) as f32));
                    snap.rotate(v.angle as f32);
                    snap.scale(fx, fy);
                    // The texture's own width and height: on screen they trade places when the
                    // picture lies on its side.
                    let (lw, lh) = if swapped { (qh, qw) } else { (qw, qh) };
                    graphene::Rect::new((-lw * 0.5) as f32, (-lh * 0.5) as f32, lw as f32, lh as f32)
                } else {
                    graphene::Rect::new(qx0 as f32, qy0 as f32, qw as f32, qh as f32)
                };
                for (opacity, tex) in textures {
                    if *opacity < 1.0 {
                        snap.push_opacity(*opacity);
                    }
                    snap.append_scaled_texture(tex, filter, &dest);
                    if *opacity < 1.0 {
                        snap.pop();
                    }
                }
                if turned_or_mirrored {
                    snap.restore();
                }
                snap.pop();
            };
            // Composite one complete layer at a time. This matters for rolled views where
            // neighbouring tile clips overlap slightly to hide seams.
            // The floating transform belongs to the selected layer: it is drawn right after the last
            // visible layer at or below it (before everything if there is none), so layers above
            // it still cover it. (A hidden selected layer is skipped by `layer_order`, hence `<=`.)
            let float_after = self.transform.is_some().then(|| layer_order.iter().copied().filter(|&i| i <= active_layer).last()).flatten();
            if self.transform.is_some() && float_after.is_none() {
                self.draw_floating(snap);
            }
            // Nothing floats between the layers: draw tile position by position, every layer of a
            // position inside ONE clip, with the geometry worked out once. Snapped tile rects never
            // overlap in these views, so this is the same picture as layer by layer, with a
            // fraction of the scene nodes (a 4096 px canvas of 5 layers at 1/2 zoom is ~1,300
            // tile textures: 1 clip per position instead of 5 halves what GTK has to walk and
            // draw every frame).
            let grouped = float_after.is_none() && self.transform.is_none();
            if grouped {
                let opacities: Vec<f64> = layer_order.iter().map(|&i| self.doc.layer_opacity(i)).collect();
                let mut layers_here: Vec<(f64, gdk::Texture)> = Vec::with_capacity(layer_order.len());
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        layers_here.clear();
                        for (slot, &layer_index) in layer_order.iter().enumerate() {
                            if let Some(crate::render::TileTex::Gdk(tex)) = self.tile_cache.tile_texture(&self.doc, layer_index, tx, ty) {
                                layers_here.push((opacities[slot], tex));
                            }
                        }
                        if layers_here.is_empty() {
                            continue;
                        }
                        let (c0x, c0y) = ((tx * doc::TILE) as f64, (ty * doc::TILE) as f64);
                        let (c1x, c1y) = (((tx + 1) * doc::TILE).min(cw) as f64, ((ty + 1) * doc::TILE).min(ch) as f64);
                        let Some(place) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else { continue };
                        draw_tile(snap, place, &layers_here);
                    }
                }
            } else {
            for &layer_index in &layer_order {
                let layer_opacity = self.doc.layer_opacity(layer_index);
                if layer_opacity < 1.0 {
                    snap.push_opacity(layer_opacity);
                }
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let Some(crate::render::TileTex::Gdk(tex)) = self.tile_cache.tile_texture(&self.doc, layer_index, tx, ty) else { continue };
                        // The tile's canvas rect, and where it lands on screen (snapped to whole
                        // *device* pixels, which on a 125% screen are not whole logical ones;
                        // neighbours share the exact same snapped edge: no gaps, no overlap, no seam).
                        let (c0x, c0y) = ((tx * doc::TILE) as f64, (ty * doc::TILE) as f64);
                        let (c1x, c1y) = (((tx + 1) * doc::TILE).min(cw) as f64, ((ty + 1) * doc::TILE).min(ch) as f64);
                        let Some(place) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else { continue };
                        draw_tile(snap, place, &[(1.0, tex)]);
                    }
                }
                if layer_opacity < 1.0 {
                    snap.pop();
                }
                if float_after == Some(layer_index) {
                    self.draw_floating(snap);
                }
            }
            }
        } else {
            // Used for arbitrary rotations and, as a last resort, when even reduced visible tile
            // textures exceed the bounded byte budget. The cached viewport image avoids tile churn.
            self.draw_rolled(snap, region);
        }
        // (The floating transform was drawn above, between the layers it belongs between.)
        if !gpu_drawn {
            self.draw_canvas_corners(snap, &screen);
        }
        self.draw_selection(snap);
        self.draw_transform_glint(snap);
    }

    /// The selection: a constant, soft diagonal glint over it, and marching ants around it.
    fn draw_selection(&mut self, snap: &gtk::Snapshot) {
        self.lasso_on_gpu = false;
        self.xform_glint_on_gpu = false;
        self.pulses_on_gpu = false;
        self.hint.on_gpu = false;
        // (While it floats, the transform's selection is drawn instead, warm, carried by the box.)
        let floating = self.transform.as_ref().is_some_and(|t| t.src.shapes.is_some());
        let shown = self.doc.selection().is_active() && self.transform.is_none();
        let lasso = self.mode == Mode::Lasso && self.lasso.len() >= 2;
        // The undo / redo ripples and the way-back light are drawn in the same GPU pass (see
        // `draw_pulses` and `draw_offscreen_hint` otherwise).
        if !shown && !floating && !lasso && self.pulses.is_empty() && !self.hint.live {
            return;
        }
        if self.draw_selection_gpu(snap, shown, lasso) {
            self.xform_glint_on_gpu = floating;
            self.lasso_on_gpu = lasso;
            self.pulses_on_gpu = true;
            self.hint.on_gpu = true;
            return;
        }
        if !shown {
            return;
        }
        let sel = self.doc.selection();
        let age = sel.changed_age().as_secs_f32();
        if self.sel_cache.as_ref().map_or(true, |c| c.version != sel.version()) {
            self.sel_cache = Some(build_sel_cache(sel, self.doc.width(), self.doc.height()));
        }
        let Some(cache) = self.sel_cache.as_ref() else { return };
        self.draw_glint(snap, cache, age, (&GLINT_BASE, &GLINT_LAYERS));
    }

    /// The selection (and the lasso being dragged) drawn by a shader into one texture over the
    /// window: see `gpu_canvas/selection.rs`. False if the GPU overlay is not available (the GSK
    /// overlay is drawn instead).
    fn draw_selection_gpu(&mut self, snap: &gtk::Snapshot, shown: bool, lasso: bool) -> bool {
        use crate::gpu_canvas::{Affine, Band, Coverage, Overlay};
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let (ww, wh) = (self.last_size.0 as f32, self.last_size.1 as f32);
        if ww <= 0.0 || wh <= 0.0 {
            return false;
        }
        let sel = self.doc.selection();
        let glow = self.hint_glow();
        let glow_colours = self.hint_colours();
        let Some(overlay) = self.tile_cache.gpu_selection_overlay() else { return false };
        // Coverage, one byte per pixel (halved until the device takes it), filled from a
        // selection's runs, rows on all cores.
        let upload = |overlay: &mut crate::gpu_canvas::SelectionOverlay, key: u64, sel: &crate::select::Selection, w: i32, h: i32| {
            let max = overlay.max_side().max(1) as i32;
            let mut k = 1i32;
            while (w + k - 1) / k > max || (h + k - 1) / k > max {
                k *= 2;
            }
            let (mw, mh) = ((w + k - 1) / k, (h + k - 1) / k);
            let mut bytes = vec![0u8; (mw * mh) as usize];
            {
                use rayon::prelude::*;
                bytes.par_chunks_mut(mw as usize).enumerate().for_each(|(my, row)| {
                    let sy = (my as i32 * k + k / 2).min(h - 1);
                    sel.runs(sy, 0, w, &mut |a, b| {
                        // Mask texel x covers k*x..k*x+k: on if its middle pixel is.
                        let x0 = ((a - k / 2 + k - 1) / k).max(0);
                        let x1 = ((b - 1 - k / 2) / k + 1).min(mw);
                        if x1 > x0 {
                            row[x0 as usize..x1 as usize].fill(255);
                        }
                    });
                });
            }
            overlay.set_mask(key, mw as u32, mh as u32, &bytes);
        };
        let hash = |xs: &[u64]| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &x in xs {
                h = (h ^ x).wrapping_mul(0x100_0000_01b3);
            }
            h
        };
        let floating = self.transform.as_ref().and_then(|t| t.src.shapes.as_ref().map(|shapes| (t, shapes)));
        let (coverage, to_mask, extent, age, look, origin) = if let Some((t, shapes)) = floating {
            // A transform floats a selection: its own mask, in the picked-up area's space, made
            // once per session; the box only changes the map from the screen to it.
            let from = t.src.bounds;
            let (sw, sh) = t.src.size();
            let key = hash(&[0x7f_0a7, t.born as u64, shapes.as_ptr() as usize as u64, shapes.len() as u64]);
            if overlay.mask_version() != Some(key) && sw > 0 && sh > 0 {
                let mut local = crate::select::Selection::new(sw, sh);
                let (ox, oy) = (from.x0 as f32, from.y0 as f32);
                for poly in shapes {
                    let moved: Vec<(f32, f32)> = poly.iter().map(|&(x, y)| (x - ox, y - oy)).collect();
                    local.add_polygon(&moved);
                }
                upload(overlay, key, &local, sw, sh);
            }
            let xf = t.xf;
            let to_mask = Affine::from_fn(|x, y| {
                let (sx, sy) = xf.unmap_point(from, v.to_canvas(x, y));
                (sx - from.x0 as f64, sy - from.y0 as f64)
            });
            let origin = xf
                .corners()
                .into_iter()
                .map(|(x, y)| v.to_screen(x, y))
                .min_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)))
                .unwrap_or((0.0, 0.0));
            (Coverage::Mask(key), to_mask, (sw as f32, sh as f32), 10.0, (&TRANSFORM_BASE, &TRANSFORM_LAYERS), origin)
        } else {
            // One selection for the whole drawing (it moves with the selected layer): the mask is
            // named by document and version.
            let key = hash(&[self.doc.document_id(), sel.version()]);
            let coverage = if !shown {
                Coverage::Nothing
            } else if sel.is_all() {
                Coverage::All
            } else {
                Coverage::Mask(key)
            };
            if matches!(coverage, Coverage::Mask(_)) && overlay.mask_version() != Some(key) {
                upload(overlay, key, sel, cw, ch);
            }
            // The bands start from the selection's corner that is top-left as seen on screen.
            let origin = sel
                .bounds()
                .map(|b| {
                    [(b.x0, b.y0), (b.x1, b.y0), (b.x0, b.y1), (b.x1, b.y1)]
                        .into_iter()
                        .map(|(x, y)| v.to_screen(x as f64, y as f64))
                        .min_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)))
                        .unwrap_or((0.0, 0.0))
                })
                .unwrap_or((0.0, 0.0));
            let to_canvas = Affine::from_fn(|x, y| v.to_canvas(x, y));
            (coverage, to_canvas, (cw as f32, ch as f32), sel.changed_age().as_secs_f32(), (&GLINT_BASE, &GLINT_LAYERS), origin)
        };

        let fade = {
            let a = (age / GLINT_FADE_IN).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        };
        let band = |l: &GlintLayer| {
            let a = l.angle.to_radians();
            Band { dir: (a.cos(), a.sin()), period: l.period, speed: l.speed, rgb: l.tint, peak: l.peak }
        };
        let o = Overlay {
            size: (ww, wh),
            scale: v.dpi.max(1.0) as f32,
            to_canvas: Affine::from_fn(|x, y| v.to_canvas(x, y)),
            canvas: (cw as f32, ch as f32),
            to_mask,
            mask_extent: extent,
            coverage,
            time: ((glib::monotonic_time() % 3_600_000_000) as f64 / 1_000_000.0) as f32,
            fade,
            tint: *look.0,
            bands: [band(&look.1[0]), band(&look.1[1])],
            origin: (origin.0 as f32, origin.1 as f32),
            accent: ACCENT,
            glow,
            glow_colours,
            lasso: if lasso {
                self.lasso.iter().map(|&(x, y)| {
                    let (sx, sy) = v.to_screen(x, y);
                    (sx as f32, sy as f32)
                }).collect()
            } else {
                Vec::new()
            },
            pulses: {
                let now = glib::monotonic_time();
                self.pulses
                    .iter()
                    .map(|p| {
                        let (t, fade) = p.moment(now);
                        crate::gpu_canvas::PulseDraw {
                            id: p.id,
                            field: p.field.clone(),
                            size: (p.size.0 as u32, p.size.1 as u32),
                            rect: p.r,
                            margin: p.margin as f32,
                            span: p.span,
                            t,
                            fade,
                            near: p.grad.0,
                            far: p.grad.1,
                        }
                    })
                    .collect()
            },
        };
        match overlay.render(&o) {
            Some(texture) => {
                snap.append_texture(&texture, &graphene::Rect::new(0.0, 0.0, ww, wh));
                true
            }
            None => {
                self.tile_cache.gpu_drop_selection_overlay();
                false
            }
        }
    }

    /// The selection's overlay: a faint tint, bands of light drifting across it, and marching
    /// ants round it. `look` is the tint's colour and the bands (see `GLINT_*`, `TRANSFORM_*`).
    fn draw_glint(&self, snap: &gtk::Snapshot, cache: &SelCache, age: f32, look: (&(f32, f32, f32, f32), &[GlintLayer; 2])) {
        let now_us = glib::monotonic_time();
        let v = self.view;
        let z = v.zoom as f32;

        enter_canvas_space(snap, &v); // from here on: canvas coordinates

        // The glint: always there, so it never stops saying what is selected. Only the part of
        // the selection that is on screen is drawn (and nothing if none is), so no node is
        // ever empty, huge or off-screen.
        let (bx0, by0, bx1, by1) = cache.bounds;
        let (ww, wh) = (self.last_size.0 as f64, self.last_size.1 as f64);
        let (mut ax, mut ay, mut cx, mut cy) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (sx, sy) in [(0.0, 0.0), (ww, 0.0), (0.0, wh), (ww, wh)] {
            let (x, y) = v.to_canvas(sx, sy); // the window's corners: a rotated box once rolled
            (ax, ay, cx, cy) = (ax.min(x), ay.min(y), cx.max(x), cy.max(y));
        }
        let (rx0, ry0) = (bx0.max(ax as f32), by0.max(ay as f32));
        let (rx1, ry1) = (bx1.min(cx as f32), by1.min(cy as f32));
        if rx1 - rx0 > 0.0 && ry1 - ry0 > 0.0 && (cache.all || !cache.fills.is_empty()) {
            let fade = {
                let a = (age / GLINT_FADE_IN).clamp(0.0, 1.0);
                a * a * (3.0 - 2.0 * a)
            };
            let rect = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);
            let t = now_us as f64 / 1_000_000.0;
            // A direction on screen -> the same direction in canvas axes: undo the roll, then the mirror.
            let (rc, rs) = v.cos_sin();
            let (fx, fy) = (v.sx().signum(), v.sy().signum());
            // The bands start from the selection's corner that is top-left *as seen on screen*.
            let screen_sum = |p: &(f32, f32)| {
                let (x, y) = v.to_screen(p.0 as f64, p.1 as f64);
                x + y
            };
            let (ox, oy) = [(bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)]
                .into_iter()
                .min_by(|a, b| screen_sum(a).total_cmp(&screen_sum(b)))
                .unwrap_or((bx0, by0));
            let (br, bg, bb, ba) = *look.0;

            // The glint is masked by the selection: first the mask (every lasso filled on its
            // own, opaque, so overlaps just stay opaque = the union), then what is masked.
            snap.push_mask(gsk::MaskMode::Alpha);
            if cache.all {
                snap.append_color(&gdk::RGBA::new(1.0, 1.0, 1.0, 1.0), &rect);
            } else if let Some(mask) = cache.mask_node() {
                snap.append_node(&mask); // the same node every frame: GSK reuses what it drew
            }
            snap.pop();
            snap.append_color(&gdk::RGBA::new(br, bg, bb, ba * fade), &rect);
            for layer in look.1 {
                // Soft band profile, 0 -> peak -> 0: a raised cosine (smooth at both ends and
                // at the repeat), slightly narrowed so there are calm gaps between the bands.
                let stops: Vec<gsk::ColorStop> = (0..=GLINT_STOPS)
                    .map(|i| {
                        let u = i as f32 / GLINT_STOPS as f32;
                        let w = (0.5 - 0.5 * (std::f32::consts::TAU * u).cos()).powf(1.5);
                        let (r, g, b) = layer.tint;
                        gsk::ColorStop::new(u, gdk::RGBA::new(r, g, b, layer.peak * w * fade))
                    })
                    .collect();
                let a = layer.angle.to_radians();
                let (sdx, sdy) = (a.cos() as f64, a.sin() as f64); // direction of travel on screen
                let (ux, uy) = (rc * sdx + rs * sdy, -rs * sdx + rc * sdy);
                let (dx, dy) = ((ux * fx) as f32, (uy * fy) as f32); // unit direction, canvas axes
                let period = layer.period / z; // screen px -> canvas px
                let phase = ((t * layer.speed as f64) % layer.period as f64) as f32 / z;
                let start = graphene::Point::new(ox + dx * phase, oy + dy * phase);
                let end = graphene::Point::new(start.x() + dx * period, start.y() + dy * period);
                snap.append_repeating_linear_gradient(&rect, &start, &end, &stops);
            }
            snap.pop();
        }

        // Marching ants: a white line with black dashes sliding along it. Cut into steps, each
        // built once (see `SelCache::ants_node`), instead of new strokes every frame.
        let phase = (now_us as f64 / 1_000_000.0 * ANTS_SPEED) % ANTS_PERIOD;
        let step = (phase / ANTS_PERIOD * ANTS_STEPS as f64) as usize;
        if let Some(ants) = cache.ants_node(z, step) {
            snap.append_node(&ants);
        }
        snap.restore();
    }

    /// The guide of a Ctrl+Alt+drag resize: a dial round the locked brush. The brush size is
    /// the distance from the centre (on a logarithmic scale, so small sizes get as much room as
    /// big ones): drag away from the centre, in any direction, to grow it, back towards it to
    /// shrink it. Faint concentric rings mark 1, 10, 100... px; a bright ring with a knob on it
    /// is where the pointer stands; an arc round the rim fills clockwise from the top with the
    /// size; a card above names the size. All of it amber at either end of the range.
    ///
    /// Only circles (GSK border nodes), gradients and masks: GSK draws those on the GPU, where
    /// stroked paths are rasterised on the CPU.
    fn draw_resize_guide(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        let Some(r) = self.resize else { return };
        let now = glib::monotonic_time();
        let t = ((now - r.started) as f32 / 1_000_000.0 / RESIZE_FADE_IN).clamp(0.0, 1.0);
        let ease = t * t * (3.0 - 2.0 * t);
        let (ax, ay) = (r.anchor.0 as f32, r.anchor.1 as f32);
        let (len, span) = (r.len() as f32, r.span as f32);
        let frac = (len / span).clamp(0.0, 1.0);
        let at_limit = len >= span - 0.5 || len <= 0.5;
        let rgba = |c: (f32, f32, f32), a: f32| gdk::RGBA::new(c.0, c.1, c.2, a);
        let (white, black, amber) = ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 0.72, 0.42));
        let tint = if at_limit { amber } else { ACCENT };
        let light = if at_limit { (1.0, 0.85, 0.65) } else { (0.62, 0.82, 1.0) };
        let square = |rad: f32| graphene::Rect::new(ax - rad, ay - rad, 2.0 * rad, 2.0 * rad);
        // A ring of radius `rad` (its middle) and width `w`.
        let ring = |rad: f32, w: f32, c: gdk::RGBA| {
            let outer = rad + w * 0.5;
            let rr = gsk::RoundedRect::from_rect(square(outer), outer);
            snap.append_border(&rr, &[w; 4], &[c, c, c, c]);
        };
        let disc = |cx: f32, cy: f32, rad: f32, c: &gdk::RGBA| {
            rounded(snap, graphene::Rect::new(cx - rad, cy - rad, 2.0 * rad, 2.0 * rad), rad, c);
        };

        snap.push_opacity(ease as f64);
        // A small grow-in about the centre as it appears.
        let grow = 0.9 + 0.1 * ease;
        snap.save();
        snap.translate(&graphene::Point::new(ax, ay));
        snap.scale(grow, grow);
        snap.translate(&graphene::Point::new(-ax, -ay));

        // A soft dark well under the dial, so it reads on any picture.
        let well = span + 26.0;
        snap.append_radial_gradient(
            &square(well),
            &graphene::Point::new(ax, ay),
            well,
            well,
            0.0,
            1.0,
            &[
                gsk::ColorStop::new(0.0, rgba(black, 0.10)),
                gsk::ColorStop::new(0.75, rgba(black, 0.26)),
                gsk::ColorStop::new(1.0, rgba(black, 0.0)),
            ],
        );

        // The scale: a faint ring at every power of ten, labelled on the side of the dial that
        // faces the middle of the window (so the labels stay on screen).
        let up = if ay - span - 70.0 > 0.0 || ay * 2.0 > widget.1 as f32 { -1.0 } else { 1.0 };
        let mut decade = 1.0_f64;
        while decade <= r.max_px {
            if decade >= r.min_px {
                let d = r.len_of(decade) as f32;
                if d > 6.0 {
                    ring(d, 1.0, rgba(white, 0.13));
                    let name = if decade >= 1000.0 { format!("{}k", (decade / 1000.0) as i64) } else { format!("{}", decade as i64) };
                    label.set_markup(&format!("<span size=\"x-small\" foreground=\"#c4c9d0\">{name}</span>"));
                    let (tw, th) = label.pixel_size();
                    let (tw, th) = (tw as f32, th as f32);
                    let cy = ay + up * d;
                    rounded(snap, graphene::Rect::new(ax - tw * 0.5 - 4.0, cy - th * 0.5, tw + 8.0, th), th * 0.5, &rgba((0.08, 0.09, 0.11), 0.75));
                    snap.save();
                    snap.translate(&graphene::Point::new(ax - tw * 0.5, cy - th * 0.5));
                    snap.append_layout(label, &rgba(white, 0.85));
                    snap.restore();
                }
            }
            decade *= 10.0;
        }

        // The rim, and the size as an arc filling it clockwise from the top.
        ring(span, 9.0, rgba(black, 0.30));
        ring(span, 5.0, rgba(white, 0.10));
        if frac > 0.002 {
            let rim = |w: f32| {
                let outer = span + w * 0.5;
                gsk::RoundedRect::from_rect(square(outer), outer)
            };
            let opaque = rgba(white, 1.0);
            snap.push_mask(gsk::MaskMode::Alpha);
            snap.append_border(&rim(5.0), &[5.0; 4], &[opaque, opaque, opaque, opaque]);
            snap.pop();
            let end = frac.min(0.9995);
            snap.append_conic_gradient(
                &square(span + 4.0),
                &graphene::Point::new(ax, ay),
                0.0,
                &[
                    gsk::ColorStop::new(0.0, rgba(tint, 0.85)),
                    gsk::ColorStop::new(end, rgba(light, 1.0)),
                    gsk::ColorStop::new(end, rgba(light, 0.0)),
                    gsk::ColorStop::new(1.0, rgba(light, 0.0)),
                ],
            );
            snap.pop();
        }

        // Where the pointer stands: a soft glow inside a bright ring, and the knob on it.
        if len > 2.0 {
            snap.append_radial_gradient(
                &square(len + 10.0),
                &graphene::Point::new(ax, ay),
                len + 10.0,
                len + 10.0,
                0.0,
                1.0,
                &[
                    gsk::ColorStop::new(0.0, rgba(tint, 0.0)),
                    gsk::ColorStop::new((len / (len + 10.0) - 0.08).max(0.0), rgba(tint, 0.10)),
                    gsk::ColorStop::new(len / (len + 10.0), rgba(tint, 0.22)),
                    gsk::ColorStop::new(1.0, rgba(tint, 0.0)),
                ],
            );
            ring(len, 4.0, rgba(black, 0.40));
            ring(len, 1.8, rgba(white, 0.92));
        }
        disc(ax, ay, 3.0, &rgba(black, 0.5));
        disc(ax, ay, 1.8, &rgba(white, 0.9));
        let (kx, ky) = (ax + r.dir.0 as f32 * len, ay + r.dir.1 as f32 * len);
        let glow = 26.0_f32;
        snap.append_radial_gradient(
            &graphene::Rect::new(kx - glow, ky - glow, 2.0 * glow, 2.0 * glow),
            &graphene::Point::new(kx, ky),
            glow,
            glow,
            0.0,
            1.0,
            &[
                gsk::ColorStop::new(0.0, rgba(tint, 0.55)),
                gsk::ColorStop::new(0.5, rgba(tint, 0.16)),
                gsk::ColorStop::new(1.0, rgba(tint, 0.0)),
            ],
        );
        disc(kx, ky, 9.0, &rgba(black, 0.5));
        disc(kx, ky, 7.5, &rgba(white, 1.0));
        disc(kx, ky, 4.5, &rgba(tint, 1.0));
        snap.restore();

        // The size, in a card just outside the rim (above, or below near the top of the window).
        let px = brush_px(self.style(r.tool).default_width);
        let mut markup = String::new();
        if r.tool != Tool::Pen {
            markup += &format!("<span size=\"small\" foreground=\"#9aa0a6\">{}</span>\n", r.tool.label());
        }
        markup += &format!("<span size=\"large\" foreground=\"#ffffff\"><b>{px}</b></span><span foreground=\"#9aa0a6\"> px</span>");
        if at_limit {
            let word = if len <= 0.5 { "smallest" } else { "largest" };
            markup += &format!("\n<span size=\"small\" foreground=\"#ffb86b\">{word}</span>");
        } else {
            markup += "\n<span size=\"x-small\" foreground=\"#8a9099\">outward = bigger</span>";
        }
        label.set_markup(&markup);
        label.set_alignment(gtk::pango::Alignment::Center);
        let (tw, th) = label.pixel_size();
        let (pad, w, h) = (9.0_f32, tw as f32 + 18.0, th as f32 + 18.0);
        let gap = span * grow + 14.0;
        let below = ay - gap - h < 6.0;
        let cy = if below { ay + gap + h * 0.5 } else { ay - gap - h * 0.5 };
        let rx = (ax - w * 0.5).min(widget.0 as f32 - w - 6.0).max(6.0);
        let ry = (cy - h * 0.5).min(widget.1 as f32 - h - 6.0).max(6.0);
        card(snap, graphene::Rect::new(rx, ry, w, h), 12.0);
        snap.save();
        snap.translate(&graphene::Point::new(rx + pad, ry + pad));
        snap.append_layout(label, &rgba(white, 1.0));
        snap.restore();
        label.set_alignment(gtk::pango::Alignment::Left);

        snap.pop();
    }

    /// The selection tool's cursor: a dot (changes while pressed), its name, and the lasso
    /// being dragged.
    fn draw_lasso_overlay(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        let v = self.view;
        let z = v.zoom as f32;
        if self.mode == Mode::Lasso && self.lasso.len() >= 2 && !self.lasso_on_gpu {
            let b = gsk::PathBuilder::new();
            b.move_to(self.lasso[0].0 as f32, self.lasso[0].1 as f32);
            for p in &self.lasso[1..] {
                b.line_to(p.0 as f32, p.1 as f32);
            }
            let open = b.to_path();
            let closing = gsk::PathBuilder::new();
            let (first, last) = (self.lasso[0], self.lasso[self.lasso.len() - 1]);
            closing.move_to(last.0 as f32, last.1 as f32);
            closing.line_to(first.0 as f32, first.1 as f32);
            let closing = closing.to_path();
            enter_canvas_space(snap, &v);
            snap.append_stroke(&open, &gsk::Stroke::new(3.0 / z), &gdk::RGBA::new(0.0, 0.0, 0.0, 0.8));
            snap.append_stroke(&open, &gsk::Stroke::new(1.2 / z), &gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
            let dashed = gsk::Stroke::new(1.0 / z);
            dashed.set_dash(&[4.0 / z, 4.0 / z]);
            snap.append_stroke(&closing, &dashed, &gdk::RGBA::new(1.0, 1.0, 1.0, 0.8));
            snap.restore();
        }
        if !self.inside || self.space || self.mode == Mode::Pan {
            return;
        }
        let (x, y) = (self.pointer.0.round() as f32, self.pointer.1.round() as f32);
        let square = |half: f32, c: gdk::RGBA| snap.append_color(&c, &graphene::Rect::new(x - half, y - half, 2.0 * half, 2.0 * half));
        if self.mode == Mode::Lasso {
            square(4.0, gdk::RGBA::new(0.0, 0.0, 0.0, 1.0)); // pressed: a bigger, coloured dot
            square(3.0, gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
            square(2.0, gdk::RGBA::new(0.2, 0.55, 1.0, 1.0));
        } else {
            square(3.0, gdk::RGBA::new(0.0, 0.0, 0.0, 1.0)); // idle: a small white dot
            square(2.0, gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
        }
        // Use the same floating tool-name card as the eraser so labels stay consistent.
        self.draw_tool_tag(snap, label, widget, (self.pointer.0, self.pointer.1, 0, 0.0), "Lasso");
    }

    /// The cursor is the exact footprint of the next stamp, outlined just outside it, plus the
    /// pixel under the pointer. Every line is a white line with a black line just outside it:
    /// on any colour at least one of the two stands out. (An inverting "difference" cursor
    /// disappears on mid-grey: the inverse of 50% grey is 50% grey.) Lines are one device
    /// pixel wide or a little more, on whole device pixels, so they stay crisp at any screen scale.
    fn draw_cursor(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        let v = self.view;
        if cur.3 > 0.0 {
            self.draw_cursor_round(snap, cur); // a round brush: its footprint is round too
            return;
        }
        if !v.is_axis_aligned() {
            self.draw_cursor_rolled(snap, cur);
            return;
        }
        let (x, y, size, _) = cur;
        let (cx, cy) = v.to_canvas(x, y);
        let s = size as f64;
        let (rx, ry) = ((cx - s * 0.5).round(), (cy - s * 0.5).round());
        let footprint = v.screen_rect(rx, ry, rx + s, ry + s);
        let (px, py) = (cx.floor(), cy.floor());
        let pixel = v.screen_rect(px, py, px + 1.0, py + 1.0);

        let t = (v.dpi.round().max(1.0) / v.dpi) as f32; // one line: whole device pixels, about one logical pixel
        let (white, black) = self.cursor_lines();
        // A frame `t` thick whose inner edge lies `gap` outside rectangle `r`.
        let frame = |r: (f64, f64, f64, f64), gap: f32, c: &gdk::RGBA| {
            let (x0, y0) = (r.0 as f32 - gap - t, r.1 as f32 - gap - t);
            let (w, h) = ((r.2 - r.0) as f32 + 2.0 * (gap + t), (r.3 - r.1) as f32 + 2.0 * (gap + t));
            for rect in [
                graphene::Rect::new(x0, y0, w, t),             // top
                graphene::Rect::new(x0, y0 + h - t, w, t),     // bottom
                graphene::Rect::new(x0, y0 + t, t, h - 2.0 * t), // left
                graphene::Rect::new(x0 + w - t, y0 + t, t, h - 2.0 * t), // right
            ] {
                snap.append_color(c, &rect);
            }
        };
        let outline = |r: (f64, f64, f64, f64)| {
            frame(r, t, &black); // outer
            frame(r, 0.0, &white); // inner, touching the footprint
        };
        outline(footprint);
        if v.zoom >= CURSOR_PIXEL_ZOOM {
            // Zoomed in: the pixel the stroke would start on, filled with what it would get.
            let r = graphene::Rect::new(pixel.0 as f32, pixel.1 as f32, (pixel.2 - pixel.0) as f32, (pixel.3 - pixel.1) as f32);
            self.fill_cursor_pixel(snap, &r);
            outline(pixel);
        } else {
            self.draw_cursor_dot(snap, cur);
        }
    }

    /// What the pixel under the pointer is filled with: the colour the pen would put there, a
    /// checkerboard (transparency) for the eraser, nothing for Blend (it carries what is there).
    fn cursor_fill(&self) -> CursorFill {
        match self.cursor_tool() {
            Tool::Pen => {
                let (r, g, b) = self.color;
                CursorFill::Color(gdk::RGBA::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0))
            }
            Tool::Eraser => CursorFill::Checker,
            _ => CursorFill::Empty,
        }
    }

    /// Fills rectangle `r` (in the snapshot's current space: screen, or canvas for a rolled or
    /// round cursor) as `cursor_fill` says. Plain colour nodes: GSK draws them on the GPU.
    fn fill_cursor_pixel(&self, snap: &gtk::Snapshot, r: &graphene::Rect) {
        match self.cursor_fill() {
            CursorFill::Color(c) => snap.append_color(&c, r),
            CursorFill::Checker => {
                let (w, h) = (r.width() * 0.5, r.height() * 0.5);
                let light = gdk::RGBA::new(0.92, 0.92, 0.94, 1.0);
                let dark = gdk::RGBA::new(0.62, 0.62, 0.66, 1.0);
                for (i, (dx, dy)) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].into_iter().enumerate() {
                    let c = if i == 0 || i == 3 { &light } else { &dark };
                    snap.append_color(c, &graphene::Rect::new(r.x() + dx, r.y() + dy, w, h));
                }
            }
            CursorFill::Empty => {}
        }
    }

    /// Zoomed out, the pixel under the pointer is smaller than its own outline: a small marker
    /// (dark halo, white ring, the fill in the middle) sits at the footprint's centre instead.
    /// It has the brush's shape (square, rounded or round, turned with the view) and scales with
    /// the footprint on screen, never covering more than about a third of it; once the footprint
    /// is too small for that, only the outline is drawn, so nothing hides what is being drawn
    /// on. Rounded clips over colour nodes: anti-aliased by GSK's shaders, nothing rasterised
    /// on the CPU.
    fn draw_cursor_dot(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        let v = self.view;
        let (x, y, size, round) = cur;
        let d = (size as f64 * v.zoom * CURSOR_MARK_SHARE).min(CURSOR_MARK_MAX);
        if d < CURSOR_MARK_MIN {
            return;
        }
        // Centred on the footprint (snapped to whole canvas pixels), so it sits in the outline.
        let (cx, cy) = v.to_canvas(x, y);
        let f = IRect::square(cx, cy, size);
        let (a, b) = v.to_screen((f.x0 + f.x1) as f64 * 0.5, (f.y0 + f.y1) as f64 * 0.5);
        snap.save();
        snap.translate(&graphene::Point::new(a as f32, b as f32));
        snap.rotate(v.angle as f32); // a square brush's marker turns with the canvas
        let disc = |r: f32, fill: &dyn Fn(&graphene::Rect)| {
            let rect = graphene::Rect::new(-r, -r, 2.0 * r, 2.0 * r);
            snap.push_rounded_clip(&gsk::RoundedRect::from_rect(rect, r * round as f32));
            fill(&rect);
            snap.pop();
        };
        let r = (d * 0.5) as f32;
        let (line, halo) = self.cursor_lines();
        disc(r, &|q| snap.append_color(&halo, q));
        disc(r - 1.0, &|q| snap.append_color(&line, q));
        match self.cursor_fill() {
            CursorFill::Empty => disc(((r - 1.0) * 0.3).max(0.75), &|q| snap.append_color(&halo, q)),
            _ => disc((r - 2.0).max(0.75), &|q| self.fill_cursor_pixel(snap, q)),
        }
        snap.restore();
    }

    /// `draw_cursor` for a round (or rounded-square) brush: the outline of the very shape the
    /// stroke paints (`raster::round_outline`), stroked in canvas space, white line with a black
    /// one round it, plus the pixel under the pointer as in the other cursors.
    fn draw_cursor_round(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        let v = self.view;
        let (x, y, size, round) = cur;
        let (cx, cy) = v.to_canvas(x, y);
        let t = (1.0 / v.zoom) as f32; // one screen pixel, in canvas units
        let (white, black) = self.cursor_lines();
        // The outline only depends on the brush size, its roundness and the zoom; where it is
        // is a translation. So it is built once (as a node at the footprint's own origin) and
        // moved: a big brush's outline has hundreds of points, and stroking a new path on every
        // frame of a stroke cost GTK about a millisecond of CPU per frame.
        let footprint = IRect::square(cx, cy, size);
        let key = (size, round.to_bits(), v.zoom.to_bits(), self.drawing());
        let node = {
            let mut cache = self.cursor_node.borrow_mut();
            if cache.as_ref().is_none_or(|(k, _)| *k != key) {
                let pts = round_outline(round, IRect { x0: 0, y0: 0, x1: size, y1: size });
                let path = gsk::PathBuilder::new();
                for (i, p) in pts.iter().enumerate() {
                    if i == 0 {
                        path.move_to(p.0 as f32, p.1 as f32);
                    } else {
                        path.line_to(p.0 as f32, p.1 as f32);
                    }
                }
                path.close();
                let path = path.to_path();
                let local = gtk::Snapshot::new();
                local.append_stroke(&path, &gsk::Stroke::new(3.0 * t), &black);
                local.append_stroke(&path, &gsk::Stroke::new(t), &white);
                *cache = local.to_node().map(|node| (key, node));
            }
            cache.as_ref().map(|(_, node)| node.clone())
        };
        let (px, py) = (cx.floor() as f32, cy.floor() as f32);
        let outline_pixel = v.zoom >= CURSOR_PIXEL_ZOOM;
        enter_canvas_space(snap, &v);
        if let Some(node) = node {
            snap.save();
            snap.translate(&graphene::Point::new(footprint.x0 as f32, footprint.y0 as f32));
            snap.append_node(&node);
            snap.restore();
        }
        if outline_pixel {
            self.fill_cursor_pixel(snap, &graphene::Rect::new(px, py, 1.0, 1.0));
            let square = gsk::PathBuilder::new();
            square.move_to(px, py);
            square.line_to(px + 1.0, py);
            square.line_to(px + 1.0, py + 1.0);
            square.line_to(px, py + 1.0);
            square.close();
            let square = square.to_path();
            snap.append_stroke(&square, &gsk::Stroke::new(3.0 * t), &black);
            snap.append_stroke(&square, &gsk::Stroke::new(t), &white);
        }
        snap.restore();
        if !outline_pixel {
            self.draw_cursor_dot(snap, cur);
        }
    }

    /// `draw_cursor` for a view rolled by some other angle: the footprint and the pixel are
    /// turned squares, so they are stroked in canvas space (white line inside, black just
    /// outside, each about one screen pixel wide). The dot for a pixel too small to outline
    /// is drawn on the screen as usual.
    fn draw_cursor_rolled(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        let v = self.view;
        let (x, y, size, _) = cur;
        let (cx, cy) = v.to_canvas(x, y);
        let s = size as f64;
        let (rx, ry) = ((cx - s * 0.5).round(), (cy - s * 0.5).round());
        let (px, py) = (cx.floor(), cy.floor());
        let t = (1.0 / v.zoom) as f32; // one screen pixel, in canvas units
        let (white, black) = self.cursor_lines();
        // A square outline `t` wide whose inner edge lies `gap` outside the square (x0, y0, side).
        let ring = |x0: f64, y0: f64, side: f64, gap: f32, c: &gdk::RGBA| {
            let grow = gap + t * 0.5; // the stroke is centred on its path
            let (a, b) = (x0 as f32 - grow, y0 as f32 - grow);
            let e = side as f32 + 2.0 * grow;
            let path = gsk::PathBuilder::new();
            path.move_to(a, b);
            path.line_to(a + e, b);
            path.line_to(a + e, b + e);
            path.line_to(a, b + e);
            path.close();
            snap.append_stroke(&path.to_path(), &gsk::Stroke::new(t), c);
        };
        enter_canvas_space(snap, &v);
        ring(rx, ry, s, t, &black);
        ring(rx, ry, s, 0.0, &white);
        let outline_pixel = v.zoom >= CURSOR_PIXEL_ZOOM;
        if outline_pixel {
            self.fill_cursor_pixel(snap, &graphene::Rect::new(px as f32, py as f32, 1.0, 1.0));
            ring(px, py, 1.0, t, &black);
            ring(px, py, 1.0, 0.0, &white);
        }
        snap.restore();
        if !outline_pixel {
            self.draw_cursor_dot(snap, cur);
        }
    }
}

mod imp {
    use super::*;

    pub struct InkCanvas {
        pub(crate) state: RefCell<State>,
        pub(crate) on_change: RefCell<Option<Rc<dyn Fn()>>>,
        /// Called when the active tool or a tool's size/opacity changes (the dock listens).
        pub(crate) on_tool: RefCell<Vec<Rc<dyn Fn()>>>,
        /// Called when the camera moves, zooms, rolls or mirrors (the dock navigator listens).
        pub(crate) on_view: RefCell<Vec<Rc<dyn Fn()>>>,
        /// Called while pixels are changing, so visible layer/navigator previews can refresh.
        pub(crate) on_preview: RefCell<Vec<Rc<dyn Fn()>>>,
        /// Called (from an idle, after the frame) when the canvas, i.e. the window, changed size.
        pub(crate) on_resize: RefCell<Vec<Rc<dyn Fn()>>>,
        /// A resize notification is already scheduled.
        pub(crate) resize_pending: std::cell::Cell<bool>,
        /// Called with the pointer position (widget coordinates) on a right click.
        pub(crate) on_color: RefCell<Option<Rc<dyn Fn(f64, f64)>>>,
        /// Called with the new centre (fractions of the canvas) when the effect handle is dragged.
        pub(crate) on_effect_centre: RefCell<Option<Rc<dyn Fn(f64, f64)>>>,
        /// A coalesced title refresh is already scheduled (see `notify_title_soon`).
        pub(crate) title_pending: std::cell::Cell<bool>,
        /// A scripted benchmark drives the canvas: real pointer events are ignored.
        pub(crate) scripted: std::cell::Cell<bool>,
    }

    impl Default for InkCanvas {
        fn default() -> Self {
            Self { state: RefCell::new(State::new()), on_change: RefCell::new(None), on_tool: RefCell::new(Vec::new()), on_view: RefCell::new(Vec::new()), on_preview: RefCell::new(Vec::new()), on_resize: RefCell::new(Vec::new()), resize_pending: std::cell::Cell::new(false), on_color: RefCell::new(None), on_effect_centre: RefCell::new(None), title_pending: std::cell::Cell::new(false), scripted: std::cell::Cell::new(false) }
        }
    }

    #[glib::object_subclass]
    impl ObjectSubclass for InkCanvas {
        const NAME: &'static str = "InkCanvas";
        type Type = super::InkCanvas;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for InkCanvas {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();
            obj.set_hexpand(true);
            obj.set_vexpand(true);
            obj.set_focusable(true);
            obj.set_overflow(gtk::Overflow::Hidden);
            obj.set_cursor_from_name(Some("none"));

            // Everything pointer-related goes through one controller so pen,
            // mouse and pan can never disagree.
            let legacy = gtk::EventControllerLegacy::new();
            let weak = obj.downgrade();
            legacy.connect_event(move |_, ev| match weak.upgrade() {
                Some(w) => w.imp().handle_event(ev),
                None => glib::Propagation::Proceed,
            });
            obj.add_controller(legacy);

            // The dock, the colour wheel and the other panels float over the canvas, and the
            // pointer's events go to them while it is over one: the canvas hears nothing more,
            // and the brush cursor would stay frozen under the panel. Crossing tells it: the
            // brush disappears when the pointer goes onto a panel, and comes back exactly where
            // the pointer comes back onto the canvas.
            let crossing = gtk::EventControllerMotion::new();
            let weak = obj.downgrade();
            crossing.connect_leave(move |c| {
                if let Some(w) = weak.upgrade() {
                    let pen = c.current_event().and_then(|e| e.device_tool()).is_some();
                    w.imp().crossed(None, pen);
                }
            });
            let weak = obj.downgrade();
            crossing.connect_enter(move |c, x, y| {
                if let Some(w) = weak.upgrade() {
                    let pen = c.current_event().and_then(|e| e.device_tool()).is_some();
                    w.imp().crossed(Some((x, y)), pen);
                }
            });
            obj.add_controller(crossing);

            // The marching ants and the glint animate: redraw once per frame of the display (the
            // frame clock keeps it smooth), but only while there is a selection, so nothing is
            // redrawn while idle.
            // The checkerboard on transparent canvas breathes too: redrawn on the first displayed
            // frame of each new fade level (see `CHECKER_LEVELS`; on the GPU canvas only its
            // cheap finishing pass runs again, the layers' composite is kept) while the window
            // is in front or the pointer is over the canvas.
            let checker_shown = std::cell::Cell::new(u32::MAX);
            obj.add_tick_callback(move |w, clock| {
                // (the transform's marching ants and the short messages animate too)
                let now = glib::monotonic_time();
                let (animate, pumped, resized, inside, backdrop) = {
                    let mut st = w.imp().state.borrow_mut();
                    let pumped = st.pump_stroke();
                    let resized = st.pump_resize();
                    // Wheel zoom / roll gliding to its destination (see `View::step`).
                    let reach = (w.width() as f64).hypot(w.height() as f64);
                    let gliding = st.view.step(clock.frame_time(), reach);
                    st.expire_notice();
                    st.expire_pulses(now);
                    // (the eyedropper's overlay fades in over its first moments)
                    let fading = st.picking && (st.picking_since == 0 || (now - st.picking_since) as f32 / 1_000_000.0 < PICKER_FADE_IN + 0.05);
                    let animate = st.doc.selection().is_active() || st.transform.is_some() || st.notice.is_some() || !st.pulses.is_empty() || fading || st.hint.live || st.value_view.moving() || st.frame_view.moving() || matches!(st.mode, Mode::Resize | Mode::Frame);
                    (animate || gliding, pumped, resized, st.inside, st.backdrop.running())
                };
                if resized {
                    w.notify_tool_changed(); // the dock's size slider follows
                }
                let level = checker_level(clock.frame_time());
                if animate || pumped {
                    checker_shown.set(level);
                    w.queue_draw();
                } else {
                    let active = w
                        .root()
                        .and_then(|r| r.dynamic_cast::<gtk::Window>().ok())
                        .map_or(true, |win| win.is_active());
                    // (The living background animates at the display's rate; the checker when its
                    // level changes.)
                    if (active || inside) && (backdrop || level != checker_shown.get()) {
                        checker_shown.set(level);
                        w.queue_draw();
                    }
                }
                glib::ControlFlow::Continue
            });

            // Scroll wheel / touchpad: zoom around the pointer.
            // (Both axes: with Shift held some systems turn the wheel into a horizontal scroll.)
            let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::BOTH_AXES);
            let weak = obj.downgrade();
            scroll.connect_scroll(move |c, dx, dy| {
                let state = c.current_event_state();
                let (ctrl, shift) = (state.contains(gdk::ModifierType::CONTROL_MASK), state.contains(gdk::ModifierType::SHIFT_MASK));
                let dy = if dy != 0.0 { dy } else if shift { dx } else { 0.0 };
                if dy == 0.0 {
                    return glib::Propagation::Proceed; // sideways scrolling does nothing here
                }
                if let Some(w) = weak.upgrade() {
                    if ctrl && shift {
                        // Ctrl + Shift + wheel: roll the canvas around the pointer (see `roll`)
                        let at = c.current_event().and_then(|e| e.position()).map(|(sx, sy)| w.imp().to_widget(sx, sy));
                        w.roll(dy, at);
                    } else if ctrl {
                        w.resize_brush(dy); // Ctrl + wheel: brush size
                    } else {
                        // Zoom around where the wheel event happened, not where some earlier
                        // motion event (possibly from another device) last left the pointer.
                        let at = c.current_event().and_then(|e| e.position()).map(|(sx, sy)| w.imp().to_widget(sx, sy));
                        w.zoom(dy, at);
                    }
                }
                glib::Propagation::Stop
            });
            obj.add_controller(scroll);
        }
    }

    impl WidgetImpl for InkCanvas {
        fn snapshot(&self, snapshot: &gtk::Snapshot) {
            let _timer = crate::perf::DrawTimer::start(); // for the title bar's "draw" time
            let obj = self.obj();
            let (w, h) = (obj.width(), obj.height());
            if w <= 0 || h <= 0 {
                return;
            }
            // Device pixels per logical pixel of the screen this window is on right now (it
            // changes when the window is dragged to another monitor): tile edges snap to these.
            let dpi = obj.native().and_then(|n| n.surface()).map_or(1.0, |s| s.scale()).max(1.0);
            let mut st = self.state.borrow_mut();
            let size_changed = st.last_size != (w, h);
            st.view.dpi = dpi;
            st.sync_size(w, h);
            let cursor = st.cursor_spec();
            if !st.picking {
                st.picking_since = 0;
            }
            st.step_hint((w, h));
            st.frame_us = obj.frame_clock().map_or_else(glib::monotonic_time, |c| c.frame_time());
            st.draw_scene_valued(snapshot, (0.0, 0.0, w as f32, h as f32));
            st.draw_pulses(snapshot);
            st.draw_offscreen_hint(snapshot, (w, h));
            st.draw_effect_centre(snapshot);
            if st.frame_view.held || st.frame_view.moving() || st.frame.is_some() {
                let label = obj.create_pango_layout(None);
                st.draw_frame(snapshot, &label, (w, h));
            }
            if st.transform.is_some() {
                let hud = obj.create_pango_layout(None);
                st.draw_transform(snapshot, &hud, (w, h));
            } else if st.picking {
                // Fades in (ease in-out) instead of popping up.
                let now = glib::monotonic_time();
                if st.picking_since == 0 {
                    st.picking_since = now;
                }
                let t = ((now - st.picking_since) as f32 / 1_000_000.0 / PICKER_FADE_IN).clamp(0.0, 1.0);
                let label = obj.create_pango_layout(None);
                snapshot.push_opacity((t * t * (3.0 - 2.0 * t)) as f64);
                st.draw_picker_overlay(snapshot, &label, (w, h));
                snapshot.pop();
            } else if st.selecting {
                let label = obj.create_pango_layout(Some("Lasso"));
                st.draw_lasso_overlay(snapshot, &label, (w, h));
            } else if let Some(c) = cursor {
                st.draw_cursor(snapshot, c);
                if st.mode == Mode::Resize {
                    let label = obj.create_pango_layout(None);
                    st.draw_resize_guide(snapshot, &label, (w, h)); // (it names the tool itself)
                } else {
                    let cursor_tool = st.cursor_tool();
                    if cursor_tool != Tool::Pen {
                        let label = obj.create_pango_layout(None);
                        st.draw_tool_tag(snapshot, &label, (w, h), c, cursor_tool.label());
                    }
                }
            }
            if st.notice.is_some() {
                let label = obj.create_pango_layout(None);
                st.draw_notice(snapshot, &label, (w, h));
            }
            // A tile in view is still being built for this zoom level (another level stands in
            // for it): draw again as soon as it lands so the swap is not left waiting for input.
            let tiles_pending = st.tile_cache.pending_required();
            drop(st);
            if tiles_pending {
                obj.queue_draw();
            }
            if size_changed {
                // The title (zoom %) and panels sized or placed for the old window follow it.
                // Not from here: a widget changed during a snapshot ("snapshot ... without a
                // current allocation") only takes effect a frame later, with a GTK warning.
                if !self.resize_pending.replace(true) {
                    let weak = obj.downgrade();
                    glib::idle_add_local_once(move || {
                        let Some(obj) = weak.upgrade() else { return };
                        obj.imp().resize_pending.set(false);
                        obj.notify_view_changed();
                        let listeners = obj.imp().on_resize.borrow().clone();
                        for f in listeners {
                            f();
                        }
                    });
                }
            }
        }
    }

    impl InkCanvas {
        /// Surface coordinates (what GdkEvent reports) -> this widget's coordinates.
        #[allow(deprecated)] // translate_coordinates: deprecated in 4.12, still correct
        fn to_widget(&self, sx: f64, sy: f64) -> (f64, f64) {
            let obj = self.obj();
            let Some(native) = obj.native() else { return (sx, sy) };
            let (nx, ny) = native.surface_transform();
            let nw: &gtk::Widget = native.upcast_ref();
            nw.translate_coordinates(&*obj, sx - nx, sy - ny).unwrap_or((sx, sy))
        }

        /// The pointer went off the canvas onto a panel over it (`None`), or came back at `at`.
        /// Only while no gesture runs: a stroke keeps its cursor wherever the pointer goes.
        fn crossed(&self, at: Option<(f64, f64)>, pen: bool) {
            if self.scripted.get() {
                return;
            }
            {
                let mut st = self.state.borrow_mut();
                if st.mode != Mode::Idle {
                    return;
                }
                // A mouse beside the pen (see `handle_event`) must not move the pen's cursor.
                if !pen && st.pen_seen != 0 && glib::monotonic_time() - st.pen_seen < PEN_PRIORITY_US {
                    return;
                }
                match at {
                    None => st.inside = false,
                    Some(p) => {
                        st.pointer = p;
                        st.inside = true;
                    }
                }
            }
            self.obj().queue_draw();
        }

        fn handle_event(&self, ev: &gdk::Event) -> glib::Propagation {
            use gdk::EventType as E;
            let ty = ev.event_type();
            if !matches!(
                ty,
                E::ButtonPress | E::ButtonRelease | E::MotionNotify | E::EnterNotify | E::LeaveNotify | E::ProximityIn | E::ProximityOut
            ) || self.scripted.get()
            {
                return glib::Propagation::Proceed;
            }

            // Which end of which device is this?
            let tool = ev.device_tool();
            let pen = tool.is_some();
            let eraser = tool.as_ref().map_or(false, |t| t.tool_type() == gdk::DeviceToolType::Eraser);
            let source = Source { pen, serial: tool.as_ref().map_or(0, |t| t.serial()), eraser };

            // Surface -> widget offset, computed once per event and applied to the history too.
            let pos = ev.position().map(|(sx, sy)| {
                let (wx, wy) = self.to_widget(sx, sy);
                (sx, sy, wx, wy)
            });
            let pressure_now = || if pen { Some(ev.axis(gdk::AxisUse::Pressure).unwrap_or(0.5)) } else { None };
            let axes_now = || Axes {
                tilt: match (ev.axis(gdk::AxisUse::Xtilt), ev.axis(gdk::AxisUse::Ytilt)) {
                    (Some(tx), Some(ty)) if pen && tx.is_finite() && ty.is_finite() => Some((tx, ty)),
                    _ => None,
                },
                twist: ev.axis(gdk::AxisUse::Rotation).filter(|r| pen && r.is_finite()),
                time: Some(ev.time() as f64),
            };

            let mut committed = false;
            let mut cursor_changed = false;
            let mut view_changed = false;
            let mut tool_changed;
            let mut color_request = None;
            let mut right_hold_generation = None;
            let mut finish_right_pick = false;
            let resized;
            let centre_moved;
            {
                let mut st = self.state.borrow_mut();
                let now = glib::monotonic_time();
                if st.mode == Mode::Idle {
                    st.owner = None;
                }
                // A gesture belongs to the device that started it. Events from anything else (a
                // touchpad touched by the palm, a mouse beside the tablet, the plain pointer events
                // some tablet drivers send alongside the pen's) would make the stroke jump to
                // that other pointer's position and back: a straight line across the canvas.
                if st.owner.is_some_and(|o| o != source) {
                    let owner_alive = now - st.owner_seen < PEN_PRIORITY_US;
                    if ty != E::ButtonPress || owner_alive {
                        return glib::Propagation::Proceed;
                    }
                    // The owner has gone quiet and someone else presses: its release was lost.
                    // End its gesture so the new press works (the canvas would stay stuck).
                    let b = st.button;
                    if st.release(b) {
                        committed = true;
                    }
                    st.owner = None;
                }
                if st.owner.is_some() {
                    st.owner_seen = now;
                }
                if pen {
                    st.pen_seen = now;
                } else if matches!(ty, E::MotionNotify | E::EnterNotify | E::LeaveNotify)
                    && st.mode == Mode::Idle
                    && st.pen_seen != 0
                    && now - st.pen_seen < PEN_PRIORITY_US
                {
                    // A mouse (or touchpad) sharing the window with the pen, say the hand that holds
                    // Ctrl and turns the wheel: its position, enter and leave must not move the
                    // brush cursor away from the pen, nor switch the eraser end off.
                    return glib::Propagation::Proceed;
                }
                st.hover_eraser = eraser;
                st.shift = ev.modifier_state().contains(gdk::ModifierType::SHIFT_MASK);
                let resize_keys = ev.modifier_state().contains(gdk::ModifierType::CONTROL_MASK | gdk::ModifierType::ALT_MASK);
                let was_resizing = st.mode == Mode::Resize;
                let before = (st.color, st.picking, st.tool, st.selecting, st.doc.layer_count(), st.hover_eraser);

                // Ctrl or Alt let go while the button is still down (or the release never reached
                // us): the resize is over. Further movement then does nothing until the next press.
                if st.mode == Mode::Resize && !resize_keys && matches!(ty, E::MotionNotify | E::EnterNotify | E::ButtonPress) {
                    let b = st.button;
                    st.release(b);
                    cursor_changed = true;
                }
                // Pen/button released while outside the window (or lost): end the gesture now,
                // before this event can draw anything, so hovering back in leaves no mark.
                if matches!(ty, E::MotionNotify | E::EnterNotify | E::ButtonPress) && st.mode != Mode::Idle {
                    let mask = if st.button == 2 { gdk::ModifierType::BUTTON2_MASK } else { gdk::ModifierType::BUTTON1_MASK };
                    let held = ev.modifier_state().contains(mask);
                    if st.drop_stale_gesture(pressure_now(), held) {
                        committed = true;
                    }
                    if st.mode == Mode::Idle {
                        cursor_changed = true;
                    }
                }
                // Pen left the tablet's range: it is certainly not drawing any more.
                if ty == E::ProximityOut && st.mode != Mode::Idle {
                    let b = st.button;
                    if st.release(b) {
                        committed = true;
                    }
                    cursor_changed = true;
                }

                match ty {
                    E::EnterNotify => {
                        // Come back at the pointer's real position, not where it was last seen
                        // (the cursor would flash at the old spot until the first motion).
                        st.inside = true;
                        cursor_changed = true; // re-apply the hidden/custom system cursor on re-entry
                        if let Some((_, _, wx, wy)) = pos {
                            st.pointer = (wx, wy);
                        }
                    }
                    E::LeaveNotify | E::ProximityOut => {
                        // A draw/pan may keep running until the matching release is observed, but
                        // the brush preview belongs only under the pointer. Leaving for a popup
                        // must not strand a second, painted cursor on the canvas under the real one.
                        st.inside = false;
                        cursor_changed = true;
                        // A right-hold is a canvas gesture. Leaving the canvas cancels it so a
                        // delayed timer cannot arm the picker after the button is released over
                        // the dock or another widget. A picker armed from the wheel is unaffected.
                        if st.right_down {
                            st.right_down = false;
                            st.right_generation = st.right_generation.wrapping_add(1);
                            if st.right_picking {
                                st.right_picking = false;
                                st.picking = false;
                                cursor_changed = true;
                            }
                        }
                        if ty == E::ProximityOut {
                            st.hover_eraser = false;
                        }
                    }
                    E::ProximityIn => {
                        cursor_changed = true;
                        if let Some((_, _, wx, wy)) = pos {
                            st.pointer = (wx, wy);
                            st.inside = true;
                        } else {
                            // The event has no position: hide the cursor until the first motion
                            // says where the pen really is, instead of showing it at the spot
                            // the pen was last seen.
                            st.inside = false;
                        }
                    }
                    E::MotionNotify => {
                        if let Some((sx, sy, wx, wy)) = pos {
                            // Motion over the canvas means the pointer is in it, even if the
                            // Enter that should have said so never came (focus changes can eat it).
                            let was_inside = st.inside;
                            st.inside = true;
                            if !was_inside {
                                cursor_changed = true; // restore the hidden cursor after a missed Enter
                            }
                            let (dx, dy) = (wx - sx, wy - sy);
                            let mut samples: Vec<Sample> = Vec::new();
                            let gesture = matches!(st.mode, Mode::Draw | Mode::Lasso);
                            if gesture {
                                // GDK's axis array is indexed by `AxisUse`: [1] = x, [2] = y,
                                // [5] = pressure, [6]/[7] = x/y tilt, [10] = rotation (surface coords). Only the axes named in `flags`
                                // hold anything: the rest are 0, and reading them as a position
                                // would put a sample in the canvas's corner (a jump there and back).
                                let xy = gdk::AxisFlags::X | gdk::AxisFlags::Y;
                                for tc in ev.history() {
                                    let flags = tc.flags();
                                    if !flags.contains(xy) || tc.time() < st.last_sample_ms {
                                        continue;
                                    }
                                    let a = tc.axes();
                                    if !(a[1].is_finite() && a[2].is_finite()) {
                                        continue;
                                    }
                                    let p = pen.then(|| {
                                        if flags.contains(gdk::AxisFlags::PRESSURE) && a[5].is_finite() {
                                            a[5].clamp(0.0, 1.0)
                                        } else {
                                            pressure_now().unwrap_or(0.5)
                                        }
                                    });
                                    let tilt = (pen && flags.contains(gdk::AxisFlags::XTILT | gdk::AxisFlags::YTILT) && a[6].is_finite() && a[7].is_finite())
                                        .then(|| (a[6], a[7]))
                                        .or_else(|| axes_now().tilt);
                                    let twist = (pen && flags.contains(gdk::AxisFlags::ROTATION) && a[10].is_finite())
                                        .then(|| a[10])
                                        .or_else(|| axes_now().twist);
                                    st.last_sample_ms = tc.time();
                                    samples.push((a[1] + dx, a[2] + dy, p, Axes { tilt, twist, time: Some(tc.time() as f64) }));
                                }
                            }
                            if gesture {
                                st.last_sample_ms = st.last_sample_ms.max(ev.time());
                            }
                            samples.push((wx, wy, pressure_now(), axes_now()));
                            let was_panning = st.mode == Mode::Pan;
                            let applying = std::time::Instant::now();
                            st.motion(&samples);
                            // Stroke latency as the overlay shows it: the whole pen batch,
                            // GPU wait included.
                            crate::perf::input_event(applying.elapsed().as_micros() as u64);
                            view_changed |= was_panning;
                        }
                    }
                    E::ButtonPress => {
                        if let (Some((_, _, wx, wy)), Some(b)) = (pos, ev.downcast_ref::<gdk::ButtonEvent>()) {
                            // The button that runs the gesture going down again means its release was
                            // lost (the window lost the focus, say): end the old gesture first, or
                            // `press` would ignore this click and the canvas would stay stuck.
                            if st.mode != Mode::Idle && b.button() == st.button {
                                let held_button = st.button;
                                if st.release(held_button) {
                                    committed = true;
                                }
                            }
                            if b.button() == 1 && resize_keys && st.can_start_resize() {
                                st.begin_resize(wx, wy, eraser, pen); // Ctrl+Alt+press: lock the brush, drag to resize
                                if !pen {
                                    // The mouse pointer stays put too, so it is still here after.
                                    st.pointer_lock = crate::pointer_lock::PointerLock::lock(&*self.obj(), wx, wy);
                                }
                            } else {
                                st.press(b.button(), wx, wy, pressure_now(), axes_now(), eraser);
                            }
                            if st.mode != Mode::Idle && st.owner.is_none() {
                                st.owner = Some(source);
                                st.owner_seen = now;
                                st.last_sample_ms = ev.time();
                            }
                            cursor_changed = true;
                            // A short right-click opens the colour wheel on release. Holding it
                            // for the safety delay arms the temporary eyedropper instead.
                            if b.button() == 3 && st.mode == Mode::Idle && st.transform.is_none() {
                                st.right_down = true;
                                st.right_generation = st.right_generation.wrapping_add(1);
                                right_hold_generation = Some(st.right_generation);
                            }
                        }
                    }
                    E::ButtonRelease => {
                        if let Some(b) = ev.downcast_ref::<gdk::ButtonEvent>() {
                            if let Some((_, _, wx, wy)) = pos {
                                st.pointer = (wx, wy); // the cursor stays where the pen was lifted
                                st.inside = true; // (a release over the canvas: it is in)
                            }
                            if b.button() == 3 && st.right_down {
                                st.right_down = false;
                                st.right_generation = st.right_generation.wrapping_add(1);
                                if st.picking {
                                    finish_right_pick = true;
                                } else if st.inside && st.mode == Mode::Idle && st.transform.is_none() {
                                    color_request = Some(st.pointer);
                                }
                            }
                            committed = st.release(b.button());
                            cursor_changed = true;
                        }
                    }
                    _ => {}
                }
                // Over a handle the cursor shows its arrows; over the picture, a hand.
                if st.mode == Mode::Idle
                    && matches!(ty, E::MotionNotify | E::EnterNotify | E::ProximityIn)
                    && st.update_hover()
                {
                    cursor_changed = true;
                }
                tool_changed = before != (st.color, st.picking, st.tool, st.selecting, st.doc.layer_count(), st.hover_eraser);
                if std::mem::take(&mut st.canvas_resized) {
                    tool_changed = true; // (the largest brush follows the canvas size)
                    view_changed = true; // (the zoom, as a share of "fit", too)
                }
                resized = was_resizing || st.mode == Mode::Resize; // the size may have changed
                centre_moved = st.centre_moved.take();
            }
            let obj = self.obj();
            if let Some((u, v)) = centre_moved {
                let f = self.on_effect_centre.borrow().clone();
                if let Some(f) = f {
                    f(u, v);
                }
            }
            if let Some(generation) = right_hold_generation {
                let weak = obj.downgrade();
                glib::timeout_add_local_once(std::time::Duration::from_millis(RIGHT_HOLD_MS), move || {
                    if let Some(canvas) = weak.upgrade() {
                        canvas.arm_right_picker(generation);
                    }
                });
            }
            if finish_right_pick {
                obj.pick_on_release();
            }
            if cursor_changed {
                obj.refresh_cursor();
            }
            obj.queue_draw();
            if committed {
                obj.notify_changed();
            }
            if view_changed {
                obj.notify_view_changed();
            }
            if tool_changed {
                obj.notify_changed(); // the title shows the tool
                obj.notify_tool_changed();
            } else if resized {
                obj.notify_tool_changed(); // the dock's size slider follows
            }
            let action = self.state.borrow_mut().xform_action.take();
            match action {
                Some(Hit::Apply) => {
                    obj.commit_transform();
                }
                Some(Hit::Cancel) => {
                    obj.cancel_transform();
                }
                _ => {}
            }
            if let Some((x, y)) = color_request {
                obj.request_color(x, y);
            }
            glib::Propagation::Proceed
        }
    }
}

/// What the brush editor shows (see `InkCanvas::brush_editor_state`).
pub struct BrushEditorState {
    pub tool: Tool,
    pub opts: BrushPreset,
    /// The smallest and largest size the tool has by itself, as fractions of its biggest size.
    pub default_size_range: (f64, f64),
}

/// What the tool dock shows: the tool its sliders edit, and that tool's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToolPanel {
    /// The selected drawing tool (while the lasso is out, the one it will go back to).
    pub tool: Tool,
    /// The lasso is the active tool, so the size/opacity of `tool` don't apply right now.
    pub lasso: bool,
    /// Brush size in pixels (what the mouse draws with) and the range this canvas allows.
    pub size: f64,
    pub size_min: f64,
    pub size_max: f64,
    /// 0..=1
    pub opacity: f64,
    /// The pen's colour.
    pub color: (u8, u8, u8),
    /// The colour picker is armed.
    pub picking: bool,
    /// The transform tool is running (Ctrl+T).
    pub transform: bool,
}

glib::wrapper! {
    pub struct InkCanvas(ObjectSubclass<imp::InkCanvas>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

/// A copy of the drawing (the picture and every layer), ready to hand to a worker thread.
pub struct Export {
    /// Immutable shared tile snapshot. Preparing full-resolution buffers is deferred to the save worker.
    pub image: doc::SnapshotSource,
    pub state_id: u64,
    pub document_id: u64,
}

impl InkCanvas {
    pub fn new() -> Self {
        // Enumerate and initialise the compute device away from GTK's event thread. The brush
        // engine starts using it as soon as the adapter is ready; small brushes remain on the
        // low-latency CPU path.
        crate::gpu::initialize_async();
        glib::Object::new()
    }

    /// Called whenever the document content changes (stroke, undo, redo, open, save).
    pub fn connect_changed<F: Fn() + 'static>(&self, f: F) {
        *self.imp().on_change.borrow_mut() = Some(Rc::new(f));
    }

    fn notify_changed(&self) {
        let cb = self.imp().on_change.borrow().clone();
        if let Some(cb) = cb {
            cb();
        }
        self.notify_preview_changed();
    }

    /// Subscribe to pixel/layer content changes so disposable UI previews can be refreshed
    /// when a document edit is committed or its layer structure changes.
    pub fn connect_preview_changed<F: Fn() + 'static>(&self, f: F) {
        self.imp().on_preview.borrow_mut().push(Rc::new(f));
    }

    fn notify_preview_changed(&self) {
        let listeners = self.imp().on_preview.borrow().clone();
        for f in listeners {
            f();
        }
    }

    /// Be told whenever the active tool, or the size or opacity of a tool, changes.
    pub fn connect_tool_changed<F: Fn() + 'static>(&self, f: F) {
        self.imp().on_tool.borrow_mut().push(Rc::new(f));
    }

    fn notify_tool_changed(&self) {
        let listeners = self.imp().on_tool.borrow().clone(); // no borrow held while they run
        for f in listeners {
            f();
        }
    }

    /// Subscribe to camera movement without forcing the dock to rebuild its tool controls.
    /// `f` runs after a frame in which the canvas (the whole window) changed size: a resize,
    /// (un)maximising, (un)fullscreening.
    pub fn connect_resized<F: Fn() + 'static>(&self, f: F) {
        self.imp().on_resize.borrow_mut().push(Rc::new(f));
    }

    pub fn connect_view_changed<F: Fn() + 'static>(&self, f: F) {
        self.imp().on_view.borrow_mut().push(Rc::new(f));
    }

    fn notify_view_changed(&self) {
        let listeners = self.imp().on_view.borrow().clone();
        for f in listeners {
            f();
        }
    }

    /// Everything the dock displays, in one snapshot.
    pub fn tool_panel(&self) -> ToolPanel {
        let st = self.imp().state.borrow();
        let tool = st.panel_tool();
        let base = tool.style().default_width;
        let (lo, hi) = st.scale_range(tool);
        ToolPanel {
            tool,
            lasso: st.selecting,
            size: st.style(tool).default_width,
            size_min: lo * base,
            size_max: hi * base,
            opacity: st.settings[tool.index()].opacity,
            color: st.color,
            picking: st.picking,
            transform: st.transform.is_some(),
        }
    }

    /// Be told when the user right-clicks the canvas (the colour wheel opens there).
    pub fn connect_color_request<F: Fn(f64, f64) + 'static>(&self, f: F) {
        *self.imp().on_color.borrow_mut() = Some(Rc::new(f));
    }

    fn request_color(&self, x: f64, y: f64) {
        let cb = self.imp().on_color.borrow().clone();
        if let Some(f) = cb {
            f(x, y);
        }
    }

    /// Choose the pen's colour (wheel). Choosing a colour means painting with it: the pen returns.
    pub fn set_color(&self, rgb: (u8, u8, u8)) {
        self.set_pen(Some(rgb), None);
    }

    /// The pen's opacity (0..=1), whichever tool is selected now: it belongs to the colour.
    pub fn pen_opacity(&self) -> f64 {
        self.imp().state.borrow().settings[Tool::Pen.index()].opacity
    }

    /// Restore the persisted tool settings before the first frame is drawn.
    pub fn set_tool_settings(&self, settings: [Settings; 3]) {
        self.imp().state.borrow_mut().settings = settings;
        self.queue_draw();
        self.notify_tool_changed();
    }

    /// A snapshot of the current brush, eraser and blend settings for persistence.
    pub fn tool_settings(&self) -> [Settings; 3] {
        self.imp().state.borrow().settings
    }

    /// Choose the pen's colour and / or opacity (the wheel). Like choosing a colour, choosing an
    /// opacity there means painting with it: the pen returns.
    pub fn set_pen(&self, rgb: Option<(u8, u8, u8)>, opacity: Option<f64>) {
        let tool_switched;
        let settings_changed;
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            let pen = Tool::Pen.index();
            let rgb = rgb.unwrap_or(st.color);
            let opacity = opacity.map_or(st.settings[pen].opacity, |o| o.clamp(MIN_OPACITY, 1.0));
            let on_pen = st.tool == Tool::Pen && !st.selecting;
            if on_pen && st.color == rgb && st.settings[pen].opacity == opacity {
                return;
            }
            tool_switched = !on_pen;
            settings_changed = st.settings[pen].opacity != opacity;
            st.color = rgb;
            st.settings[pen].opacity = opacity;
            st.tool = Tool::Pen;
            st.selecting = false;
        }
        if settings_changed {
            crate::settings::save_tool_settings(self.tool_settings());
        }
        // Dragging the wheel calls this over and over: only a change of tool needs the cursor and
        // the title (which shows the tool) touched; a new colour alone changes nothing on the canvas.
        if tool_switched {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_changed();
        }
        self.notify_tool_changed();
    }

    /// Activate the temporary picker only if this is still the same right-button hold.
    fn arm_right_picker(&self, generation: u64) {
        let activated = {
            let mut st = self.imp().state.borrow_mut();
            if st.right_down && st.right_generation == generation && st.mode == Mode::Idle && st.transform.is_none() && !st.picking {
                st.picking = true;
                st.right_picking = true;
                true
            } else {
                false
            }
        };
        if activated {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_tool_changed();
        }
    }

    /// Finish a hold-to-pick gesture: take the colour currently under the pointer, then return
    /// to the previous tool. If the pointer is outside the canvas, simply cancel the picker.
    pub fn pick_on_release(&self) {
        let (was_picking, picked) = {
            let mut st = self.imp().state.borrow_mut();
            if !st.picking { return; }
            // Copy pointer state before the mutable `pick_at` call to avoid overlapping borrows.
            let inside = st.inside;
            let (px, py) = st.pointer;
            let picked = if inside { st.pick_at(px, py) } else { false };
            if !picked { st.picking = false; }
            st.right_picking = false;
            (true, picked)
        };
        if was_picking {
            self.refresh_cursor();
            self.queue_draw();
            if picked { self.notify_changed(); }
            self.notify_tool_changed();
        }
    }

    /// The wheel's button arms a one-shot colour picker. While armed, clicking the canvas takes
    /// the colour under it; on the canvas, holding right-click also temporarily arms the picker.
    pub fn toggle_picking(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.picking = !st.picking;
            st.right_picking = false;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_tool_changed();
    }

    /// Arm the colour picker (the wheel's button); no effect if it already is.
    pub fn start_picking(&self) {
        if !self.imp().state.borrow().picking {
            self.toggle_picking();
        }
    }

    /// The pen's eraser end (or its tip) is hovering somewhere the canvas does not see, over the
    /// dock, say: the dock's sliders follow it all the same.
    pub fn set_pen_eraser(&self, eraser: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.hover_eraser == eraser {
                return;
            }
            st.hover_eraser = eraser;
        }
        self.queue_draw();
        self.notify_changed(); // the title shows the tool
        self.notify_tool_changed();
    }

    /// Dock: set the brush size (pixels) of the active tool.
    pub fn set_brush_size(&self, px: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            let tool = st.panel_tool();
            let base = tool.style().default_width;
            st.set_scale(tool, px / base);
            if st.mode == Mode::Draw {
                st.restyle_stroke(tool);
            }
        }
        self.queue_draw(); // the cursor and active stroke show the new size
        self.notify_tool_changed();
    }

    /// Dock: set the opacity (0..=1) of the active tool. Applies to the next stroke.
    pub fn set_opacity(&self, opacity: f64) {
        let mut st = self.imp().state.borrow_mut();
        let tool = st.panel_tool();
        let next = opacity.clamp(MIN_OPACITY, 1.0);
        let changed = st.settings[tool.index()].opacity != next;
        st.settings[tool.index()].opacity = next;
        let settings = st.settings;
        drop(st);
        if changed {
            crate::settings::save_tool_settings(settings);
        }
        self.notify_tool_changed();
    }

    /// The pointer is over a panel floating on the canvas (the dock), at canvas widget point
    /// (x, y): the brush cursor stays hidden, but its place follows, so it comes back exactly
    /// under the pointer instead of flashing at where it was last seen on the canvas.
    pub fn track_hidden_pointer(&self, x: f64, y: f64) {
        let mut st = self.imp().state.borrow_mut();
        if !st.inside && st.mode == Mode::Idle {
            st.pointer = (x, y);
        }
    }

    /// A press, drag or lasso is under way (the dock keeps out of the way meanwhile).
    pub fn is_busy(&self) -> bool {
        self.imp().state.borrow().mode != Mode::Idle
    }

    fn refresh_cursor(&self) {
        let name = {
            let st = self.imp().state.borrow();
            match (st.mode, st.space) {
                (Mode::Pan, _) => "grabbing",
                (_, true) => "grab",
                _ if st.picking => "crosshair",
                _ if st.effect_active && st.effect_centre.is_some() => "crosshair",
                _ if st.transform.is_some() => st.transform_cursor(),
                (Mode::Frame, _) => st.frame.map_or("default", |f| st.frame_cursor(f.hx, f.hy)),
                _ if st.frame_view.held => st.frame_hover.map_or("default", |(hx, hy)| st.frame_cursor(hx, hy)),
                _ => "none",
            }
        };
        self.set_cursor_from_name(Some(name));
    }

    pub fn undo(&self) {
        if self.step_transform(false) {
            return;
        }
        let (changed, restacked) = {
            let mut st = self.imp().state.borrow_mut();
            let idle = st.mode == Mode::Idle; // (mid-stroke the history is locked: not "the end")
            let stamp = st.doc.render_structure_stamp();
            let changed = st.doc.undo();
            st.after_canvas_resize();
            let restacked = st.restacked(stamp);
            // The message comes as soon as the last step is undone, not on the next press.
            if changed {
                st.pulse_changes(false);
            }
            if (changed || idle) && !st.doc.can_undo() {
                let text = st.undo_limit_text();
                st.say(text);
            }
            (changed, restacked)
        };
        self.after_history_step(changed, restacked);
    }

    /// After an undo / redo: redraw, and when it added or removed layers, let the layer list and
    /// the cursor know.
    fn after_history_step(&self, changed: bool, restacked: bool) {
        if restacked {
            self.refresh_cursor();
        }
        if std::mem::take(&mut self.imp().state.borrow_mut().canvas_resized) {
            self.notify_view_changed();
        }
        self.queue_draw();
        if changed {
            self.notify_changed();
        }
        if restacked {
            self.notify_tool_changed();
        }
    }

    pub fn redo(&self) {
        if self.step_transform(true) {
            return;
        }
        let (changed, restacked) = {
            let mut st = self.imp().state.borrow_mut();
            let idle = st.mode == Mode::Idle;
            let stamp = st.doc.render_structure_stamp();
            let changed = st.doc.redo();
            st.after_canvas_resize();
            let restacked = st.restacked(stamp);
            if changed {
                st.pulse_changes(true);
            } else if idle {
                st.say("Nothing more to redo");
            }
            (changed, restacked)
        };
        self.after_history_step(changed, restacked);
    }

    /// M held (or let go): show the canvas as values only, fading in (or out). A way of looking only.
    pub fn set_value_view(&self, held: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.value_view.held == held {
                return;
            }
            st.value_view.held = held;
        }
        self.queue_draw();
    }

    /// N held (or let go): rule-of-thirds guides over the canvas, whose edges can then be
    /// dragged to resize it. A resize being dragged carries on until it is let go.
    pub fn set_frame_view(&self, held: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.frame_view.held == held {
                return;
            }
            st.frame_view.held = held;
            st.update_hover();
        }
        self.refresh_cursor();
        self.queue_draw();
    }

    /// Esc during a canvas resize drag: the canvas stays as it was. False if none is running.
    pub fn cancel_frame(&self) -> bool {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Frame {
                return false;
            }
            st.mode = Mode::Idle;
            st.frame = None;
            st.owner = None;
            st.update_hover();
        }
        self.refresh_cursor();
        self.queue_draw();
        true
    }

    pub fn set_space(&self, held: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.space == held {
                return;
            }
            st.space = held;
        }
        self.refresh_cursor();
        self.queue_draw();
    }

    /// Ctrl or Alt went up: a brush resize in progress ends (the button may still be down).
    pub fn end_resize(&self) {
        let ended = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Resize {
                false
            } else {
                let b = st.button;
                st.release(b);
                true
            }
        };
        if ended {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_tool_changed();
        }
    }

    /// Home: roll back to upright and fit the whole canvas in the window.
    pub fn reset_view(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            let shown = st.view;
            st.view.set_angle(0.0);
            st.fit_view(self.width(), self.height());
            st.view.glide_from(shown);
        }
        self.queue_draw();
        self.notify_title_soon(); // (the zoom is in the title)
        self.notify_view_changed();
    }

    /// Refresh the window title shortly, at most about 30 times a second. A wheel burst can
    /// deliver hundreds of events a second, and every title change costs string building, a label
    /// relayout and a round trip to the compositor on the same thread that draws the frame. The
    /// last change of a burst always lands. (Zooming changes no pixels, so the navigator and the
    /// layer list are not refreshed here, unlike `notify_changed`.)
    fn notify_title_soon(&self) {
        if self.imp().title_pending.replace(true) {
            return;
        }
        let weak = self.downgrade();
        glib::timeout_add_local_once(std::time::Duration::from_millis(33), move || {
            let Some(canvas) = weak.upgrade() else { return };
            canvas.imp().title_pending.set(false);
            let cb = canvas.imp().on_change.borrow().clone();
            if let Some(cb) = cb {
                cb();
            }
        });
    }

    /// Ctrl+Shift+wheel: roll the view around the pointer when it is over the canvas, else
    /// around the canvas's own middle, so it turns on itself and stays where it is (scrolling
    /// down turns it clockwise). It sticks to the cardinal directions (see `view::snap_angle`).
    fn roll(&self, notches: f64, at: Option<(f64, f64)>) {
        {
            let mut st = self.imp().state.borrow_mut();
            if let Some(p) = at {
                st.pointer = p;
            }
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            let (inside, pointer) = (st.inside || at.is_some(), st.pointer);
            // The pivot is picked on the camera the glide is heading to (that is the one the
            // roll is applied to), so successive notches mid-glide keep the same canvas point.
            let roll = |v: &mut View| {
                let (x, y) = v.to_canvas(pointer.0, pointer.1);
                let over_canvas = inside && (0.0..cw).contains(&x) && (0.0..ch).contains(&y);
                let (px, py) = if over_canvas { pointer } else { v.to_screen(cw * 0.5, ch * 0.5) };
                v.roll_by(notches * ROLL_STEP, px, py);
            };
            // (mid-pan the hand holds the camera: no glide to fight it)
            if st.mode == Mode::Pan { roll(&mut st.view) } else { st.view.glide(roll) }
            st.fit = false;
        }
        self.queue_draw();
        self.notify_view_changed();
    }

    /// Mirror the view: horizontally (H) or vertically (Shift+H), around the cursor when it is over
    /// the canvas, else around the canvas's own middle. Ignored mid-gesture.
    pub fn flip(&self, horizontal: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            // Over the canvas: fold the picture over the cursor. Anywhere else (blank space, off
            // the window): fold it over its own middle, so it stays exactly where it is.
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            let over_canvas = st.inside && {
                let (x, y) = st.view.to_canvas(st.pointer.0, st.pointer.1);
                (0.0..cw).contains(&x) && (0.0..ch).contains(&y)
            };
            let (px, py) = if over_canvas { st.pointer } else { st.view.to_screen(cw * 0.5, ch * 0.5) };
            st.view.toggle_flip(horizontal, px, py);
        }
        self.queue_draw();
        self.notify_changed(); // (the mirror state is in the title)
        self.notify_view_changed();
    }

    /// Wheel zoom around `at` (the wheel event's own position), else the last known pointer.
    fn zoom(&self, notches: f64, at: Option<(f64, f64)>) {
        {
            let mut st = self.imp().state.borrow_mut();
            if let Some(p) = at {
                st.pointer = p;
            }
            let (px, py) = st.pointer;
            let zoom = |v: &mut View| v.zoom_at(px, py, (-notches * ZOOM_SPEED).exp());
            if st.mode == Mode::Pan { zoom(&mut st.view) } else { st.view.glide(zoom) }
            st.fit = false;
        }
        self.queue_draw();
        self.notify_changed(); // (the zoom is in the title)
        self.notify_view_changed();
    }

    /// Ctrl+wheel: scale the active brush, including while drawing. The in-progress stroke
    /// receives the updated style; Stroke sweeps from its previous dab to the new size so there
    /// is no gap or discontinuity at the point where the wheel was used.
    fn resize_brush(&self, notches: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.transform.is_some() || !matches!(st.mode, Mode::Idle | Mode::Draw) {
                return;
            }
            let tool = if st.mode == Mode::Draw { st.cursor_tool() } else { st.hover_tool() };
            let k = st.settings[tool.index()].scale * (-notches * BRUSH_SPEED).exp();
            st.set_scale(tool, k);
            if st.mode == Mode::Draw {
                st.restyle_stroke(tool);
            }
        }
        self.queue_draw(); // the cursor and active stroke show the new size
        self.notify_tool_changed();
    }

    /// `[` / `]` (hold to keep going): one step smaller / bigger, at least one pixel.
    pub fn nudge_brush(&self, bigger: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode == Mode::Draw {
                return;
            }
            let tool = st.hover_tool();
            let base = tool.style().default_width;
            let w = st.style(tool).default_width;
            let mut nw = if bigger { w * 1.1 } else { w / 1.1 };
            if bigger && nw.round() <= w.round() {
                nw = w.round() + 1.0; // small brushes move in whole pixels
            } else if !bigger && nw.round() >= w.round() {
                nw = w.round() - 1.0;
            }
            st.set_scale(tool, nw / base);
        }
        self.queue_draw();
        self.notify_tool_changed();
    }

    /// F: flood-fill the area under the pointer with the active brush's ink
    /// (the eraser end / eraser tool fills with blank paper). One undo step.
    pub fn fill(&self) {
        let committed = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() || !st.inside || st.space {
                return;
            }
            if st.doc.active_hidden() {
                st.say(HIDDEN_LAYER);
                drop(st);
                self.queue_draw();
                return;
            }
            let (cx, cy) = st.view.to_canvas(st.pointer.0, st.pointer.1);
            // The brush's opacity applies to fills too. A colour is *set* at that opacity (the area
            // gets exactly the picked colour and opacity, whatever was there); the eraser still
            // fades what it covers.
            let mut ink = st.style(st.hover_tool()).ink();
            if ink.pixel != 0 {
                ink.set = true;
            }
            let made_layer = st.doc.ensure_layer();
            let done = st.doc.flood_fill(cx.floor() as i32, cy.floor() as i32, ink);
            (done, made_layer)
        };
        let (committed, made_layer) = committed;
        self.queue_draw();
        if committed || made_layer {
            self.notify_changed();
        }
        if made_layer {
            self.notify_tool_changed(); // the layer list gains the new layer
        }
    }

    pub fn is_dirty(&self) -> bool {
        let st = self.imp().state.borrow();
        st.doc.state_id() != st.saved_id
    }

    /// A stroke is being drawn, or the transform tool holds part of the drawing in the air:
    /// not a moment to save, open or replace the drawing.
    /// The pen (or mouse) is down painting a stroke right now.
    pub fn is_stroking(&self) -> bool {
        self.imp().state.borrow().mode == Mode::Draw
    }

    pub fn is_drawing(&self) -> bool {
        let st = self.imp().state.borrow();
        st.mode == Mode::Draw || st.transform.is_some()
    }

    /// Flatten the drawing onto white paper (for saving).
    pub fn export(&self) -> Export {
        let st = self.imp().state.borrow();
        let image = st.doc.snapshot_shared();
        let state_id = image.state_id();
        let document_id = image.document_id();
        Export { image, state_id, document_id }
    }

    pub fn mark_saved(&self, document_id: u64, state_id: u64) -> bool {
        let mut st = self.imp().state.borrow_mut();
        if st.doc.document_id() != document_id {
            return false; // a late save from a document that has since been replaced
        }
        st.saved_id = state_id;
        drop(st);
        self.notify_changed();
        crate::perf::trim_memory_soon(); // the flattened copy used for saving is gone now
        true
    }

    /// Replace the whole document. History starts fresh; the view is re-centred and upright.
    pub fn replace(&self, data: doc::StackData) {
        self.replace_doc(LayerStack::from_data(data), false);
    }

    /// Open a document (Ctrl+E): like `replace`, but the camera carries over: the roll and the
    /// mirrors stay as they were, and the new drawing is framed like the old one was (the same
    /// relative spot of the canvas in the middle of the window, at the same size relative to
    /// "fit"). A fitted view stays fitted.
    pub fn open_document(&self, data: doc::StackData) {
        self.replace_doc(LayerStack::from_data(data), true);
    }

    /// Ctrl+N / Ctrl+Shift+N: a clean, blank canvas, on paper of the colour set in Settings.
    /// Brush sizes are kept. With `keep_view` the camera carries over as in `open_document`
    /// (roll, mirrors, framing); without it the new canvas is upright and fitted (the
    /// benchmark, so no scenario inherits the last view).
    pub fn new_blank(&self, w: i32, h: i32, keep_view: bool) {
        self.replace_doc(LayerStack::with_paper(w, h, crate::settings::paper_colour()), keep_view);
    }

    /// E: switch between the pen and eraser. From Blend, E selects the eraser. Not mid-stroke.
    pub fn toggle_tool(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            if st.picking {
                st.picking = false; // choosing a tool ends the picker
            } else if st.selecting {
                st.selecting = false; // back to whichever drawing tool was selected
            } else {
                st.tool = match st.tool {
                    Tool::Eraser => Tool::Pen,
                    Tool::Pen | Tool::Blend => Tool::Eraser,
                };
            }
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed(); // the title shows which tool is active
        self.notify_tool_changed();
    }

    /// C: return to the pen brush, whatever tool was active (eraser, blend and lasso included).
    pub fn select_pen(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() || (st.tool == Tool::Pen && !st.selecting && !st.picking) {
                return;
            }
            st.tool = Tool::Pen;
            st.selecting = false;
            st.picking = false;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed(); // the title shows which tool is active
        self.notify_tool_changed();
    }

    /// B: activate the smudge/blend brush, which carries colour along the active layer.
    pub fn select_blend(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some()
                || (st.tool == Tool::Blend && !st.selecting && !st.picking)
            {
                return;
            }
            st.tool = Tool::Blend;
            st.selecting = false;
            st.picking = false;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    /// G: switch to the selection (lasso) tool, or back to drawing.
    pub fn toggle_lasso(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.selecting = !st.selecting;
            st.picking = false;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    /// Ctrl+A (any tool): select the whole canvas.
    pub fn select_all(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.doc.select_all(); // an undo step
        }
        self.queue_draw();
    }

    /// Ctrl+D (any tool): drop the selection; painting works everywhere again.
    pub fn deselect(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.doc.deselect(); // an undo step
        }
        self.queue_draw();
    }

    // ---- brush editor ---------------------------------------------------------

    /// What the brush editor shows: the tool in hand (brush, eraser or blend), its options, and the size
    /// range its own defaults have (as fractions of its biggest size).
    pub fn brush_editor_state(&self) -> BrushEditorState {
        let st = self.imp().state.borrow();
        let tool = st.panel_tool();
        let style = tool.style();
        BrushEditorState {
            tool,
            opts: st.settings[tool.index()].brush,
            default_size_range: (style.min_width / style.max_width, 1.0),
        }
    }

    /// Set the options of the tool the editor is showing. The strokes that follow use them.
    pub fn set_brush_options(&self, tool: Tool, opts: BrushPreset) {
        let settings = {
            let mut st = self.imp().state.borrow_mut();
            if st.settings[tool.index()].brush == opts {
                return;
            }
            st.settings[tool.index()].brush = opts;
            st.settings
        };
        crate::settings::save_tool_settings(settings);
        self.queue_draw();
    }

    // ---- clipboard (Ctrl+C / Ctrl+X / Ctrl+V) ---------------------------------

    /// Ctrl+C (or Ctrl+X with `cut`): keep the selection, or with none everything drawn.
    /// A cut also takes it off the canvas (one undo step).
    pub fn copy_selection(&self, cut: bool) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            if st.transform.is_some() {
                st.say("Apply or cancel the transform first: Enter or Esc");
                return;
            }
            if cut && st.doc.active_hidden() {
                st.say(HIDDEN_LAYER);
                drop(st);
                self.queue_draw();
                return;
            }
            match st.doc.lift() {
                Ok(lifted) => {
                    let (w, h) = lifted.size();
                    st.clip = Some(lifted.to_clip());
                    let verb = if cut { "Cut" } else { "Copied" };
                    st.say(&format!("{verb} {w} × {h} px  ·  Ctrl+V pastes it"));
                    if cut {
                        st.doc.end_stroke() // the lift is the cut: one history step
                    } else {
                        st.doc.abort_stroke(); // a copy leaves the drawing as it was
                        false
                    }
                }
                Err(LiftError::Empty) => {
                    st.say("Nothing to copy: nothing is drawn or selected");
                    false
                }
                Err(LiftError::TooLarge) => {
                    st.say("Too large to copy: not enough free memory");
                    false
                }
            }
        };
        self.queue_draw();
        if changed {
            self.notify_changed();
        }
    }

    /// Ctrl+V: the clipboard's picture appears where it was copied from, as a transform, to be
    /// moved and scaled, then applied (Enter) or dropped (Esc).
    pub fn paste(&self) {
        if self.is_transforming() {
            self.commit_transform(); // finish the one in hand first
        }
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            if st.doc.active_hidden() {
                st.say(HIDDEN_LAYER);
                drop(st);
                self.queue_draw();
                return;
            }
            let Some(clip) = st.clip.clone() else {
                st.say("Nothing to paste yet: copy (Ctrl+C) or cut (Ctrl+X) something first");
                drop(st);
                self.queue_draw();
                return;
            };
            st.doc.ensure_layer();
            st.sel_cache = None;
            let lifted = st.doc.paste(&clip, clip.x, clip.y); // right where it was copied from
            st.picking = false;
            st.notice = None;
            st.transform = Some(Transform::new(lifted));
            st.update_hover();
        }
        self.after_transform(false);
    }

    /// The window lost (or got back) the focus: whatever the pointer or pen was in the middle of
    /// will never be finished, because the button release goes to another window. End any stroke,
    /// pan, lasso or transform drag, and forget a right-button hold, so the canvas is idle and the
    /// colour wheel can be opened again the moment the window is back.
    pub fn reset_input(&self) {
        if self.imp().scripted.get() {
            return; // (a benchmark's scripted gesture does not depend on window focus)
        }
        let committed = {
            let mut st = self.imp().state.borrow_mut();
            st.right_down = false;
            st.right_picking = false;
            st.right_generation = st.right_generation.wrapping_add(1);
            // Focus changes can happen while GTK is transferring a popover grab. Do not leave
            // the custom brush preview painted at its old position when the pointer is elsewhere.
            st.inside = false;
            let button = st.button;
            st.release(button) // (does nothing when idle)
        };
        self.refresh_cursor();
        self.queue_draw();
        if committed {
            self.notify_changed();
        }
        self.notify_tool_changed();
    }

    /// Esc (or window deactivation) cancels an armed picker and any right-button hold still
    /// waiting for its safety delay. The tool that was in use is left unchanged.
    pub fn cancel_picking(&self) -> bool {
        let cancelled = {
            let mut st = self.imp().state.borrow_mut();
            let changed = st.picking || st.right_down;
            st.picking = false;
            st.right_down = false;
            st.right_picking = false;
            st.right_generation = st.right_generation.wrapping_add(1);
            changed
        };
        if cancelled {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_tool_changed();
        }
        cancelled
    }

    // ---- transform tool (Ctrl+T) ---------------------------------------------

    /// Ctrl+T: pick up the selection, or with none everything drawn, and start transforming it.
    pub fn begin_transform(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.begin_transform();
        }
        self.after_transform(false);
    }

    /// Enter: apply it (resample into the canvas; one undo step). False if the tool was not
    /// running, so the key is not ours.
    pub fn commit_transform(&self) -> bool {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.transform.is_none() {
                return false;
            }
            if st.mode == Mode::Xform {
                let b = st.button;
                st.release(b); // finish the drag first
            }
            let Some(t) = st.transform.take() else { return false };
            if t.is_noop() {
                st.doc.abort_stroke(); // nothing moved: nothing to apply, no history step
                false
            } else {
                let Transform { src, xf, .. } = t;
                st.doc.commit_lifted(src, xf)
            }
        };
        self.after_transform(changed);
        true
    }

    /// Escape: throw the transform away; the drawing is exactly as it was before Ctrl+T.
    pub fn cancel_transform(&self) -> bool {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.transform.is_none() {
                return false;
            }
            if st.mode == Mode::Xform {
                st.mode = Mode::Idle;
            }
            st.transform = None;
            st.doc.abort_stroke();
        }
        self.after_transform(false);
        true
    }

    pub fn is_transforming(&self) -> bool {
        self.imp().state.borrow().transform.is_some()
    }

    /// Shift went down or up (free scaling). The scale in progress follows at once.
    pub fn set_shift(&self, held: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.shift == held {
                return;
            }
            st.shift = held;
            if st.mode == Mode::Xform {
                let (x, y) = st.pointer;
                st.xform_drag(x, y);
            }
            if st.mode == Mode::Frame {
                let (x, y) = st.pointer;
                st.frame_drag(x, y); // Shift: no snapping
            }
        }
        if self.is_transforming() || self.imp().state.borrow().mode == Mode::Frame {
            self.queue_draw();
        }
    }

    /// Canvas facts for the diagnostic log (size, layer count, zoom). Cheap; skipped while busy.
    pub fn log_snapshot(&self) {
        if let Ok(st) = self.imp().state.try_borrow() {
            crate::log::fact(
                "canvas",
                format!("{}x{} px, {} layers, zoom {:.2}", st.doc.width(), st.doc.height(), st.doc.layer_count(), st.view.zoom),
            );
            crate::log::fact("memory_split", format!("{}; {}", st.doc.memory_split(), st.tile_cache.memory_split()));
        }
    }

    /// Show a short message on the canvas.
    /// A panel just opened under the pointer: hide the brush cursor until the pointer is back
    /// on the canvas (its next movement there shows it again, right where it is).
    pub fn cursor_covered(&self) {
        self.imp().state.borrow_mut().inside = false;
        self.queue_draw();
    }

    pub fn notice(&self, text: &str) {
        self.imp().state.borrow_mut().say(text);
        self.queue_draw();
    }

    /// Undo / redo while transforming walk the saved positions. True if the tool is running
    /// (then the document's own history is not touched).
    fn step_transform(&self, forward: bool) -> bool {
        {
            let mut guard = self.imp().state.borrow_mut();
            let st: &mut State = &mut guard;
            let Some(t) = st.transform.as_mut() else { return false };
            if st.mode == Mode::Xform {
                return true; // mid-drag: the let-go makes the step
            }
            let moved = if forward { t.redo() } else { t.undo() };
            let at_start = !forward && !t.can_undo(); // announced on arrival, as for the document
            if !moved && forward {
                st.say("Nothing more to redo in this transform");
            } else if at_start {
                st.say("Nothing more to undo in this transform (Esc cancels it)");
            }
        }
        self.queue_draw();
        true
    }

    /// The title, dock and cursor follow the tool coming and going.
    fn after_transform(&self, _changed: bool) {
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed(); // dirty mark and the tool's name in the title
        self.notify_tool_changed();
    }

    /// Current layer stack, in bottom-to-top order.
    pub fn layers(&self) -> Vec<LayerInfo> {
        self.imp().state.borrow().doc.layers()
    }

    /// Cheap revision token for an individual cropped layer preview.
    pub fn layer_preview_stamp(&self, index: usize) -> Option<u64> {
        self.imp().state.borrow().doc.layer_preview_stamp(index)
    }

    /// Premultiplied RGBA thumbnail cropped to the non-transparent bounds of one layer.
    pub fn layer_preview(&self, index: usize, max_w: u32, max_h: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.imp().state.borrow().doc.layer_thumbnail(index, max_w, max_h)
    }

    /// Revision token for the whole-canvas navigator thumbnail.
    pub fn navigator_preview_stamp(&self) -> u64 {
        self.imp().state.borrow().doc.composite_stamp()
    }

    /// The visible composite, sampled into a small image while preserving the document's aspect ratio.
    /// Pixels are premultiplied RGBA8 and can be drawn directly by the dock's thumbnail helper.
    pub fn navigator_preview(&self, max_w: u32, max_h: u32) -> Option<(u64, u32, u32, Vec<u8>)> {
        if max_w == 0 || max_h == 0 {
            return None;
        }
        let st = self.imp().state.borrow();
        let (cw, ch) = (st.doc.width().max(1) as f64, st.doc.height().max(1) as f64);
        let scale = (max_w as f64 / cw).min(max_h as f64 / ch);
        let out_w = ((cw * scale).round() as u32).clamp(1, max_w);
        let out_h = ((ch * scale).round() as u32).clamp(1, max_h);
        let sample = st.doc.sample_area(out_w as usize, out_h as usize, 2, move |x, y| {
            ((x + 0.5) * cw / out_w as f64, (y + 0.5) * ch / out_h as f64)
        });
        Some((st.doc.composite_stamp(), out_w, out_h, sample))
    }

    /// The visible portion of the canvas in normalized document coordinates. A rotated or
    /// mirrored view is represented by its clipped axis-aligned bounds, which is enough to show
    /// where the viewport sits in the navigator.
    pub fn navigator_viewport(&self) -> Option<(f64, f64, f64, f64)> {
        let st = self.imp().state.borrow();
        let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
        if cw <= 0.0 || ch <= 0.0 {
            return None;
        }
        let (vw, vh) = (self.width().max(1) as f64, self.height().max(1) as f64);
        let v = st.view.target(); // (where a glide is going: the navigator is not redrawn per frame)
        let corners = [
            v.to_canvas(0.0, 0.0),
            v.to_canvas(vw, 0.0),
            v.to_canvas(0.0, vh),
            v.to_canvas(vw, vh),
        ];
        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (x, y) in corners {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        x0 = x0.clamp(0.0, cw);
        y0 = y0.clamp(0.0, ch);
        x1 = x1.clamp(0.0, cw);
        y1 = y1.clamp(0.0, ch);
        (x1 > x0 && y1 > y0).then_some((x0 / cw, y0 / ch, (x1 - x0) / cw, (y1 - y0) / ch))
    }

    pub fn add_layer(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return; // the layer being drawn on must not change under a stroke or a transform
            }
            st.doc.add_layer();
            st.sel_cache = None; // selections are stored per layer
            st.picking = false;
        }
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    /// A copy of a layer, right above it, selected.
    pub fn duplicate_layer(&self, index: usize) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return; // the layer being drawn on must not change under a stroke or a transform
            }
            if !st.doc.duplicate_layer(index) {
                return;
            }
            st.sel_cache = None; // selections are stored per layer
            st.picking = false;
        }
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    pub fn select_layer(&self, index: usize) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                false
            } else if st.doc.select_layer(index) {
                st.sel_cache = None; // selections are stored per layer
                st.picking = false;
                true
            } else {
                false
            }
        };
        if changed {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_changed(); // (the layer's name is in the title)
            self.notify_tool_changed();
        }
    }

    pub fn set_layer_visible(&self, index: usize, visible: bool) {
        if self.imp().state.borrow_mut().doc.set_layer_visible(index, visible) {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    pub fn move_layer(&self, from: usize, to: usize) {
        if self.imp().state.borrow_mut().doc.move_layer(from, to) {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    pub fn delete_layer(&self, index: usize) {
        let deleted = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                false
            } else if st.doc.delete_layer(index) {
                st.sel_cache = None; // the selected layer may have changed
                true
            } else {
                false
            }
        };
        if deleted {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Merge a layer into the one below it (see `LayerStack::merge_down`), or with `all`, it
    /// and every layer below it into one (`LayerStack::merge_all_down`).
    pub fn merge_layer_down(&self, index: usize, all: bool) {
        let merged = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return; // the layer being drawn on must not change under a stroke or a transform
            }
            let result = if all { st.doc.merge_all_down(index) } else { st.doc.merge_down(index) };
            match result {
                Ok(()) => {
                    st.sel_cache = None; // selections are stored per layer
                    st.picking = false;
                    true
                }
                Err(why) => {
                    st.say(why);
                    false
                }
            }
        };
        self.queue_draw();
        if merged {
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    pub fn rename_layer(&self, index: usize, name: &str) {
        if self.imp().state.borrow_mut().doc.rename_layer(index, name) {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    pub fn invert_layer(&self, index: usize) {
        if self.refuse_hidden(index) {
            return;
        }
        if self.imp().state.borrow_mut().doc.invert_layer(index) {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// True (with a notice) if layer `index` is hidden, so it must not be changed.
    fn refuse_hidden(&self, index: usize) -> bool {
        let mut st = self.imp().state.borrow_mut();
        if !st.doc.layer_hidden(index) {
            return false;
        }
        st.say(HIDDEN_LAYER);
        drop(st);
        self.queue_draw();
        true
    }

    /// Paint the whole layer in the current colour, each pixel keeping its own opacity.
    pub fn recolor_layer(&self, index: usize) {
        if self.refuse_hidden(index) {
            return;
        }
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            let rgb = st.color;
            st.doc.recolor_layer(index, rgb)
        };
        if changed {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// An effect starts on the layer with this id: returns a copy of its pixels (width, height,
    /// premultiplied) to work on elsewhere, and locks the canvas against drawing until
    /// `effect_finish`. `None`, with a short notice, while a stroke or transform is going on, or
    /// if the layer is gone or locked, or another effect is already running.
    pub fn effect_begin(&self, layer_id: u64) -> Option<(usize, usize, Vec<u32>)> {
        let mut st = self.imp().state.borrow_mut();
        if st.effect_active {
            return None;
        }
        if st.mode != Mode::Idle || st.transform.is_some() {
            st.say("Finish what you are doing first");
            return None;
        }
        let Some(index) = st.doc.index_of(layer_id) else {
            st.say("That layer is gone");
            return None;
        };
        let snapshot = match st.doc.layer_pixels(index) {
            Ok(snapshot) => snapshot,
            Err(why) => {
                st.say(why);
                return None;
            }
        };
        if st.doc.select_layer(index) {
            st.sel_cache = None; // selections are stored per layer
            st.picking = false;
        }
        st.effect_active = true;
        st.effect_base = st.doc.layer_preview_base(index).map(std::sync::Arc::new);
        drop(st);
        self.notify_changed();
        self.notify_tool_changed();
        Some(snapshot)
    }

    /// Shows an effect's result on the layer (a preview: nothing is kept until `effect_finish`).
    pub fn effect_show(&self, layer_id: u64, pixels: &[u32]) {
        let prepared = self.effect_base(layer_id).and_then(|base| base.prepare(pixels));
        let shown = {
            let mut st = self.imp().state.borrow_mut();
            let Some(index) = st.doc.index_of(layer_id) else { return };
            if !st.effect_active {
                return;
            }
            let fast = match (prepared, st.effect_base.clone()) {
                (Some(prep), Some(base)) => st.doc.preview_layer_prepared(index, &base, prep),
                _ => false,
            };
            fast || st.doc.preview_layer_pixels(index, pixels)
        };
        if shown {
            self.queue_draw();
            self.notify_preview_changed();
        }
    }

    /// What the running effect's previews of this layer are put together against, so a worker
    /// thread can do it (`PreviewBase::prepare`, then `effect_show_prepared`).
    pub fn effect_base(&self, layer_id: u64) -> Option<std::sync::Arc<crate::doc::PreviewBase>> {
        let st = self.imp().state.borrow();
        st.doc.index_of(layer_id)?;
        st.effect_base.clone()
    }

    /// `effect_show` for a preview already put together against `effect_base`: the UI thread only
    /// swaps tiles. Falls back to writing `pixels` if the layer is no longer what the base was.
    pub fn effect_show_prepared(&self, layer_id: u64, prep: crate::doc::PreparedPixels, pixels: &[u32]) {
        let shown = {
            let mut st = self.imp().state.borrow_mut();
            let Some(index) = st.doc.index_of(layer_id) else { return };
            let Some(base) = st.effect_base.clone().filter(|_| st.effect_active) else { return };
            st.doc.preview_layer_prepared(index, &base, prep) || st.doc.preview_layer_pixels(index, pixels)
        };
        if shown {
            self.queue_draw();
            self.notify_preview_changed();
        }
    }

    /// Shows the layer as it was before the effect.
    pub fn effect_restore(&self, layer_id: u64) {
        {
            let mut st = self.imp().state.borrow_mut();
            let Some(index) = st.doc.index_of(layer_id) else { return };
            st.doc.finish_layer_preview(index, false);
        }
        self.queue_draw();
        self.notify_preview_changed();
    }

    /// The effect is over. With `keep` what is shown becomes one undo step (true if the picture
    /// changed); otherwise the layer goes back to how it was. The canvas can be drawn on again.
    pub fn effect_finish(&self, layer_id: u64, keep: bool) -> bool {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            let changed = match st.doc.index_of(layer_id) {
                Some(index) => st.doc.finish_layer_preview(index, keep),
                None => false,
            };
            st.effect_active = false;
            st.effect_base = None;
            st.effect_centre = None;
            if keep && !changed {
                st.say("The effect changed nothing");
            }
            changed
        };
        self.refresh_cursor();
        self.queue_draw();
        if changed {
            self.notify_changed();
        }
        self.notify_tool_changed();
        changed
    }

    /// The effect being set up has a centre at (u, v), fractions of the canvas (`None`: it has
    /// none, or the setting that uses it is not picked). A handle shows there for the pen or mouse.
    pub fn set_effect_centre(&self, centre: Option<(f64, f64)>) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            let centre = centre.filter(|_| st.effect_active);
            let changed = st.effect_centre != centre;
            if st.mode != Mode::Centre {
                st.effect_centre = centre; // (mid-drag, the handle is the source of truth)
            }
            changed
        };
        if changed {
            self.refresh_cursor();
            self.queue_draw();
        }
    }

    /// Be told when the effect's centre handle is dragged (fractions of the canvas). One listener.
    pub fn connect_effect_centre(&self, f: Option<Rc<dyn Fn(f64, f64)>>) {
        *self.imp().on_effect_centre.borrow_mut() = f;
    }

    /// An effect is being set up: the drawing is locked until it is applied or cancelled.
    pub fn is_effect_active(&self) -> bool {
        self.imp().state.borrow().effect_active
    }

    pub fn layer_alpha_to_selection(&self, index: usize) {
        let changed = self.imp().state.borrow_mut().doc.layer_alpha_to_selection(index);
        if changed {
            self.imp().state.borrow_mut().sel_cache = None;
            self.queue_draw();
            self.notify_tool_changed();
        }
    }

    /// The canvas size in pixels (width, height).
    pub fn canvas_size(&self) -> (i32, i32) {
        let st = self.imp().state.borrow();
        (st.doc.width(), st.doc.height())
    }

    /// The zoom as a percentage of the canvas just fitting the window (100 = it fits), for the
    /// title bar. None while the window has no size yet.
    pub fn zoom_percent(&self) -> Option<f64> {
        let st = self.imp().state.borrow();
        let fit = st.exact_fit(self.width(), self.height());
        (self.width() > 0 && self.height() > 0 && fit.is_finite() && fit > 0.0).then(|| st.view.target().zoom / fit * 100.0)
    }

    /// The view's roll in degrees, clockwise, 0..360 (for the title bar's north arrow).
    pub fn view_angle(&self) -> f64 {
        self.imp().state.borrow().view.target().angle
    }

    /// Is the view mirrored left-right / top-bottom (for the title bar)?
    pub fn mirrored(&self) -> (bool, bool) {
        let st = self.imp().state.borrow();
        (st.view.flip_x, st.view.flip_y)
    }

    /// Name of the selected layer, if there is one (for the title bar).
    pub fn active_layer_name(&self) -> Option<String> {
        self.layers().into_iter().find(|l| l.selected).map(|l| l.name).filter(|n| !n.trim().is_empty())
    }

    /// Name of the active tool when it isn't the plain pen (for the title bar).
    pub fn tool_label(&self) -> Option<&'static str> {
        let st = self.imp().state.borrow();
        if st.transform.is_some() {
            Some("transform")
        } else if st.picking {
            Some("picker")
        } else if st.selecting {
            Some("lasso")
        } else if st.tool == Tool::Eraser {
            Some("eraser")
        } else if st.tool == Tool::Blend {
            Some("blend")
        } else {
            None
        }
    }

    // ---- scripted benchmark (bench.rs) ------------------------------------
    //
    // These drive the same state the pointer handlers drive, so a benchmark measures the real
    // stroke engine, tile cache and scene building, on the real frame clock.

    /// From now on only the script moves the pointer: real pointer events are ignored (a mouse
    /// resting over the window would otherwise end every scripted stroke).
    pub fn bench_take_input(&self) {
        self.imp().scripted.set(true);
    }

    /// Uncapped benchmark: one frame of the canvas's own work, as fast as the app can go. The
    /// per-frame update its tick callback does (GPU stroke results, the view's glide, stepped by
    /// real elapsed time) and a full render of the canvas, GPU composite finished, into a
    /// snapshot that is thrown away: nothing is presented, so no display refresh limits it.
    pub fn bench_frame_offscreen(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.pump_stroke();
            st.pump_resize();
            let reach = (self.width() as f64).hypot(self.height() as f64);
            st.view.step(glib::monotonic_time(), reach);
        }
        self.imp().state.borrow_mut().apply_gpu_stroke();
        crate::gpu_canvas::OFFSCREEN_FRAMES.store(true, std::sync::atomic::Ordering::Relaxed);
        let snapshot = gtk::Snapshot::new();
        self.imp().snapshot(&snapshot);
        drop(snapshot.to_node());
        crate::gpu_canvas::OFFSCREEN_FRAMES.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// Zoom (relative to "fit") centred on canvas point (fx, fy), given as fractions of the canvas.
    pub fn bench_view(&self, zoom_rel: f64, fx: f64, fy: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            let (w, h) = (self.width(), self.height());
            if w <= 0 || h <= 0 {
                return;
            }
            let fit = st.exact_fit(w, h);
            let z = (fit * zoom_rel).clamp(st.view.min_zoom, MAX_ZOOM);
            st.view.settle();
            st.view.zoom = z;
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            st.view.pin(cw * fx, ch * fy, w as f64 * 0.5, h as f64 * 0.5);
            st.fit = false;
            st.view_ready = true;
            st.last_size = (w, h);
        }
        self.queue_draw();
    }

    /// Verification: resident full-resolution tiles against the document (see
    /// `TileTextureCache::gpu_verify_resident`). (tiles compared, pixels that differ).
    pub fn bench_verify_resident(&self, limit: usize) -> (u64, u64) {
        let mut st = self.imp().state.borrow_mut();
        let State { doc, tile_cache, .. } = &mut *st;
        tile_cache.gpu_verify_resident(doc, limit)
    }

    /// The zoom that fits the canvas in the window (what `bench_view`'s zoom is relative to).
    pub fn bench_fit(&self) -> f64 {
        let st = self.imp().state.borrow();
        st.exact_fit(self.width(), self.height())
    }

    /// The canvas's four corners on screen (widget pixels): where a screenshot shows the drawing
    /// (the living background around it moves on its own and differs from run to run).
    pub fn bench_canvas_corners(&self) -> [(f64, f64); 4] {
        let st = self.imp().state.borrow();
        let (w, h) = (st.doc.width() as f64, st.doc.height() as f64);
        [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].map(|(x, y)| st.view.to_screen(x, y))
    }

    /// Paint every layer edge to edge with a flat colour (one undo step each), so every tile of
    /// the drawing exists: its size in video memory is then known exactly.
    pub fn bench_fill_layers(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            let (w, h) = (st.doc.width(), st.doc.height());
            let active = st.doc.active_index();
            for layer in 0..st.doc.layer_count() {
                st.doc.select_layer(layer);
                let shade = 40 + (layer as u32 * 37) % 160;
                let colour = u32::from_ne_bytes([shade as u8, (255 - shade) as u8, 128, 255]);
                st.doc.begin_stroke();
                st.doc.fill_rect(crate::raster::IRect { x0: 0, y0: 0, x1: w, y1: h }, crate::tool::Ink::solid(colour));
                st.doc.end_stroke();
            }
            st.doc.select_layer(active);
        }
        self.queue_draw();
    }

    /// Select a big wobbly lasso round the middle of the canvas (2000 points), as one undo step.
    pub fn bench_select_blob(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            let (w, h) = (st.doc.width() as f32, st.doc.height() as f32);
            let n = 2000;
            let pts: Vec<(f32, f32)> = (0..n)
                .map(|i| {
                    let a = i as f32 / n as f32 * std::f32::consts::TAU;
                    let r = 0.28 + 0.05 * (5.0 * a).sin() + 0.02 * (23.0 * a).cos();
                    (w * (0.5 + r * a.cos()), h * (0.5 + r * a.sin()))
                })
                .collect();
            st.doc.add_lasso(&pts);
        }
        self.queue_draw();
    }

    /// Zoomed-out pictures smoothed (Lanczos3 mips, the default) or hard (centre sample).
    pub fn bench_filter(&self, smooth: bool) {
        self.imp().state.borrow_mut().filter = if smooth { FilterMode::Smooth } else { FilterMode::Nearest };
        self.queue_draw();
    }

    /// A wheel zoom of `notches` around screen point (x, y), gliding like the real wheel.
    pub fn bench_wheel(&self, notches: f64, x: f64, y: f64) {
        self.zoom(notches, Some((x, y)));
    }

    /// Drag the view by (dx, dy) screen pixels (a pan: any glide settles first).
    pub fn bench_pan_by(&self, dx: f64, dy: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.view.settle();
            let (ox, oy) = (st.view.ox + dx, st.view.oy + dy);
            st.view.set_offset(ox, oy);
            st.fit = false;
        }
        self.queue_draw();
    }

    /// Turn and mirror the view (call before `bench_view`, which centres it). The pointer leaves
    /// the canvas so no brush cursor is drawn.
    pub fn bench_orient(&self, angle: f64, flip_x: bool, flip_y: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.view.set_angle(angle);
            st.view.flip_x = flip_x;
            st.view.flip_y = flip_y;
            st.inside = false;
        }
        self.queue_draw();
    }

    /// The pointer hovers at widget point (x, y) (the brush cursor follows it).
    pub fn bench_hover(&self, x: f64, y: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.pointer = (x, y);
            st.inside = true;
        }
        self.queue_draw();
    }

    /// Select a drawing tool and its size in canvas pixels.
    pub fn bench_tool(&self, tool: Tool, size_px: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.tool = tool;
            st.selecting = false;
            st.picking = false;
            let base = tool.style().default_width;
            st.set_scale(tool, size_px / base.max(1e-6));
        }
        self.queue_draw();
    }

    /// What the Blend tool does in a benchmark (not saved).
    pub fn bench_blend_kind(&self, kind: crate::brush::preset::SmudgeKind) {
        self.imp().state.borrow_mut().settings[Tool::Blend.index()].brush.wet.kind = kind;
    }

    /// Pen down at widget point (x, y).
    pub fn bench_press(&self, x: f64, y: f64, pressure: f64) {
        self.imp().state.borrow_mut().press(1, x, y, Some(pressure), Axes::default(), false);
        self.queue_draw();
    }

    /// One pointer event carrying `samples` (oldest first). Returns the microseconds it took.
    pub fn bench_motion(&self, samples: &[(f64, f64, Option<f64>)]) -> u64 {
        let samples: Vec<Sample> = samples.iter().map(|&(x, y, p)| (x, y, p, Axes::default())).collect();
        let started = std::time::Instant::now();
        self.imp().state.borrow_mut().motion(&samples);
        let us = started.elapsed().as_micros() as u64;
        crate::perf::input_event(us);
        self.queue_draw();
        us
    }

    /// Pen up. Returns the microseconds the release (final readback + history step) took.
    pub fn bench_release(&self) -> u64 {
        let started = std::time::Instant::now();
        let committed = self.imp().state.borrow_mut().release(1);
        let us = started.elapsed().as_micros() as u64;
        self.queue_draw();
        if committed {
            self.notify_changed();
        }
        us
    }

    /// One-line summary of document and cache memory, for the benchmark report.
    pub fn bench_memory(&self) -> String {
        let st = self.imp().state.borrow();
        format!("{}; {}", st.doc.memory_split(), st.tile_cache.memory_split())
    }

    fn replace_doc(&self, doc: LayerStack, keep_view: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            let (w, h) = (self.width(), self.height());
            // How the old drawing was framed, as fractions of the canvas and of "fit", so the new
            // one can be framed alike whatever its size (`None`: fitted, or nothing to keep).
            st.view.settle();
            let framing = (keep_view && !st.fit && st.view_ready && w > 0 && h > 0).then(|| {
                let (ow, oh) = (st.doc.width() as f64, st.doc.height() as f64);
                let (cx, cy) = st.view.to_canvas(w as f64 * 0.5, h as f64 * 0.5);
                (cx / ow, cy / oh, st.view.zoom / st.exact_fit(w, h))
            });
            // The old drawing (every tile, texture and undo patch) is freed right here.
            st.doc = doc;
            st.tile_cache.clear();
            st.transform = None; // (its lifted pixels belonged to the old drawing)
            st.notice = None;
            st.pulses.clear();
            st.lasso.clear();
            st.sel_cache = None;
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            st.view.set_canvas(cw, ch); // zoom limits follow the canvas size
            if !keep_view {
                st.view.set_angle(0.0); // a new drawing opens upright
            }
            st.saved_id = st.doc.state_id();
            st.mode = Mode::Idle;
            st.stroke = None;
            match framing {
                Some((u, v, rel)) => {
                    let fit = st.exact_fit(w, h);
                    st.view.zoom = (rel * fit).clamp(st.view.min_zoom, MAX_ZOOM);
                    st.view.pin(u * cw, v * ch, w as f64 * 0.5, h as f64 * 0.5);
                    st.fit = false;
                    st.view_ready = true;
                    st.last_size = (w, h);
                }
                None => st.fit_view(w, h), // fitted (keeping any roll and mirror when opening)
            }
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed(); // the largest brush follows the canvas size
        crate::perf::trim_memory_soon(); // give the old drawing's memory back to the OS
    }
}

#[cfg(test)]
mod frame_tests {
    use super::{clamp_frame, ratio_words, rect_minus, snap_frame};

    #[test]
    fn a_dragged_edge_snaps_to_common_ratios_and_the_canvas_own() {
        // Right edge of a 1000 x 1000 canvas dragged to 1772: 16:9 is 1778 wide.
        assert_eq!(snap_frame((0, 0, 1772, 1000), 1, 0, (1000, 1000), 10.0), ((0, 0, 1778, 1000), Some("16:9")));
        // Far from any ratio: left alone.
        assert_eq!(snap_frame((0, 0, 1700, 1000), 1, 0, (1000, 1000), 10.0), ((0, 0, 1700, 1000), None));
        // The top edge of a 1600 x 900 canvas: back to its own ratio (it wins over 16:9, the same).
        assert_eq!(snap_frame((0, 5, 1600, 900), 0, -1, (1600, 900), 10.0), ((0, 0, 1600, 900), Some("original")));
        // A corner: whichever side moves less.
        assert_eq!(snap_frame((-3, 0, 1000, 1004), -1, 1, (800, 600), 10.0).1, Some("1:1"));
    }

    #[test]
    fn frames_stay_at_least_one_pixel_and_rects_subtract() {
        assert_eq!(clamp_frame((50, 0, 40, 10), -1, 0), (39, 0, 40, 10));
        assert_eq!(rect_minus((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)), vec![]);
        let parts = rect_minus((0.0, 0.0, 10.0, 10.0), (2.0, 2.0, 8.0, 8.0));
        assert_eq!(parts.iter().map(|r| (r.2 - r.0) * (r.3 - r.1)).sum::<f64>(), 64.0);
        assert_eq!(ratio_words(1920, 1080), "16:9");
        assert_eq!(ratio_words(1921, 1080), "1.78:1");
    }
}

#[cfg(test)]
mod checker_tests {
    use super::{checker_fade, CHECKER_PERIOD_S};

    #[test]
    fn checkerboard_breathes_smoothly_between_hidden_and_shown() {
        let period_us = (CHECKER_PERIOD_S * 1_000_000.0) as i64;
        let step = 10_000; // 10 ms
        let (mut lo, mut hi, mut prev) = (1.0_f32, 0.0_f32, checker_fade(0));
        let mut t = 0;
        while t <= 2 * period_us {
            let f = checker_fade(t);
            assert!((0.0..=1.0).contains(&f), "fade {f} out of range at {t}");
            assert!((f - prev).abs() < 0.005, "fade jumps from {prev} to {f} at {t}");
            lo = lo.min(f);
            hi = hi.max(f);
            prev = f;
            t += step;
        }
        assert!(lo < 0.001, "at its dimmest it is gone, so the canvas shows as it renders (got {lo})");
        assert!(hi > 0.999, "and at its brightest the squares are easy to see (got {hi})");
    }

    #[test]
    fn checkerboard_never_rests_at_either_end() {
        let period_us = (CHECKER_PERIOD_S * 1_000_000.0) as i64;
        let n = 1000;
        let near_end = (0..n)
            .map(|i| checker_fade(i * period_us / n))
            .filter(|f| *f < 0.02 || *f > 0.98)
            .count();
        // A cosine spends about 18% of its time within 2% of its two ends; a flat stretch at
        // each end (the old shape) was about 45%.
        assert!(near_end < 250, "{near_end} of {n} samples sit at an end");
    }
}
