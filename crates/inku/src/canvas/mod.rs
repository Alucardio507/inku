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
//!
//! Files: this one holds the widget's `State` and its small core; `imp` is the GObject side
//! (snapshot, events). The rest is one concern each: `input`, `cursor`, `resize`, `frame`,
//! `transform`, `clipboard` (paste and dropped pictures), `selection`, `scene` (the document's pixels), `effect`, `notice`, `pulse`,
//! `layers`, `document`, `camera`, `tools`, `draw` (shared drawing helpers), `bench_hooks`.

use crate::transform::{Drag, Handle, Hit, Transform, Xf};
use inku_brush::{preset::BrushPreset, program::BrushProgram, tip::brush_px, Stroke};
use inku_brush::tool::{Settings, Tool, MIN_OPACITY};
use inku_doc::{self as doc, Clip, LayerInfo, LayerStack, LiftError};
use inku_doc::select::Selection;
use inku_core::raster::{round_outline, round_outline_scaled, IRect};
use inku_core::view::{View, MAX_ZOOM};
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*, subclass::prelude::*};
use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

mod draw;
mod input;
mod cursor;
mod resize;
mod frame;
mod notice;
mod pulse;
mod transform;
mod clipboard;
mod selection;
mod scene;
mod effect;
pub use self::effect::EffectAside;
mod layers;
mod document;
mod camera;
mod tools;
mod bench_hooks;
mod imp;

use self::{cursor::*, draw::*, clipboard::*, frame::*, input::*, notice::*, pulse::*, resize::*, scene::*, selection::*, transform::*};
pub(crate) use self::draw::{checker_level, level_fade, CHECKER_DARK, CHECKER_LEVELS, CHECKER_LIGHT};

/// A mouse is ignored (while idle) for this long after the pen last moved or hovered.
pub(crate) const PEN_PRIORITY_US: i64 = 800_000;
const ZOOM_SPEED: f64 = 0.2; // per wheel notch, exponential
const BRUSH_SPEED: f64 = 0.1; // Ctrl+wheel, per notch, exponential
const ROLL_STEP: f64 = 5.0; // Ctrl+Shift+wheel, degrees per notch
const DRAG_ZOOM_DOUBLING: f64 = 160.0; // Space+Ctrl+drag: screen px of travel per doubling of the zoom
const DRAG_ROLL: f64 = 0.4; // Space+Shift+drag: degrees per screen px of travel
const FIT_MARGIN: f64 = 12.0; // screen px kept free around the canvas when fitting
const BACKDROP: (f32, f32, f32) = (0.13, 0.13, 0.14);

/// What transparent canvas looks like (just above the backdrop, so the canvas stays visible).
pub(crate) const TRANSPARENT: (f32, f32, f32) = (0.20, 0.20, 0.215);
/// Set by the benchmark: at the end of every GPU stroke, check its resident tiles against the
/// document (see `TileTextureCache::gpu_verify_ahead`; slow, testing only).
pub(crate) static VERIFY_GPU_STROKES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set by the benchmark: every GPU frame's tile slots are read back and compared with the
/// pictures the CPU builds from the document (see `TileTextureCache::gpu_verify_frame`; very
/// slow, testing only).
pub(crate) static VERIFY_FRAMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The benchmark's check at rest (`bench::drive`, `huge6-push`): the next frame is verified
/// strictly (see `State::check_at_rest`) and what it found left in `REST_FINDINGS`.
pub(crate) static VERIFY_REST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(crate) static REST_FINDINGS: std::sync::Mutex<Option<RestFindings>> = std::sync::Mutex::new(None);

/// What a check at rest found in a frame drawn after the view and the drawing held still.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RestFindings {
    /// Tiles compared, and wrong (another picture than the document's at their level).
    pub checked: u64,
    pub wrong: u64,
    /// Tiles with something to show that showed nothing.
    pub holes: u64,
    /// Tiles shown from another zoom level than the view's.
    pub other_level: u64,
}

pub(crate) static VERIFY_COMPOSITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static VERIFY_BAD_COMPOSITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set by the benchmark's screenshot scenarios: time-driven decoration holds still.
pub(crate) static FROZEN_CLOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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

/// What a view drag (`Mode::Pan`: Space+left or the middle button) does, chosen by the keys held
/// (at the press, and again whenever Ctrl or Shift changes mid-drag):
/// plain moves the picture, with Ctrl zooms it, with Shift rolls it. Zoom and roll stay
/// anchored on the screen point pressed (`start`); `last` is the pointer at the previous event.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum ViewDrag {
    Move,
    /// Right or up zooms in, left or down out, exponentially from `zoom` (the zoom at the press).
    Zoom { start: (f64, f64), zoom: f64 },
    /// Right turns clockwise, left anticlockwise; sticks to the cardinal directions like the wheel.
    Roll { start: (f64, f64), last: f64 },
}

/// Everything mutable lives here, behind one RefCell.
pub(crate) struct State {
    doc: LayerStack,
    /// Disposable GTK textures derived from the document's renderer-neutral tile storage.
    tile_cache: inku_render::TileTextureCache,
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
    /// The picker is armed for someone else's colour (`pick_once`: an effect's colour from the
    /// wheel): a click takes the colour for them, not the pen, even while an effect is set up.
    pick_once: bool,
    /// What that click found, for the widget to hand over once the state is let go (`Some(None)`:
    /// the pick ended with no colour).
    picked_once: Option<Option<(u8, u8, u8)>>,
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
    /// The brush cursor's outline as a node, for (size, roundness, zoom, drawing), when too big for
    /// a picture (see `cursor_outline_node`).
    cursor_node: RefCell<Option<((i32, u64, u64, bool), gsk::RenderNode)>>,
    /// The round cursor's outline pictures for the current brush and view, one per sub-pixel
    /// offset (see `cursor_outline_texture`).
    cursor_textures: RefCell<Vec<(CursorKey, gdk::Texture)>>,
    /// The GPU canvas's last frame: what it showed (see `gpu_frame_key`) and its texture. A frame
    /// with the same key re-uses the texture without walking the tiles at all.
    gpu_frame: Option<(Vec<u64>, gdk::Texture)>,
    /// The cross-fade into the next coarser level (`render::coarser_fade`), per visible layer:
    /// the layer, that level, and where its fade started (None: not yet, its tiles are missing
    /// coarser pictures).
    fade_from: Vec<(usize, u8, Option<f64>)>,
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
    /// Each layer as the running effect found it (by layer id; several when picked layers take
    /// it together): what its previews are put together against (`doc::PreviewBase`), on the
    /// effect's worker thread.
    effect_bases: Vec<(u64, std::sync::Arc<inku_doc::PreviewBase>)>,
    /// The newest effect result shown from the GPU per layer (see `effect_show_gpu`): read back
    /// if it is kept without a result on the CPU.
    effect_gpu: Vec<(u64, wgpu::Buffer)>,
    /// The centre of the effect being set up, as fractions (0..=1) of the canvas's width and
    /// height, for effects that have one: a handle shows there and the pen or mouse moves it.
    effect_centre: Option<(f64, f64)>,
    /// The handle was dragged here: the effect bar is told (outside the state borrow).
    centre_moved: Option<(f64, f64)>,
    /// What Ctrl+C / Ctrl+X kept (it outlives the drawing: it can be pasted into another one).
    clip: Option<Clip>,
    /// Shift is held (free, non-uniform scaling).
    shift: bool,
    /// Alt is held (a canvas resize leaves all new room blank, see `apply_frame`).
    alt: bool,
    /// Ctrl is held (a pan press becomes a zoom drag, see `ViewDrag`).
    ctrl: bool,
    /// A press on one of the round buttons (`Hit::Apply` / `Hit::Cancel`), for the widget to carry out.
    xform_action: Option<Hit>,
    /// A short message for the user: its text, when it first appeared (drives the fade-in),
    /// when it was last said (drives how long it stays) and when it was last said *again* while
    /// up (it hops, to show it heard; `glib::monotonic_time`).
    notice: Option<(String, i64, i64, i64)>,
    /// Undo / redo flashes still fading (see `Pulse`).
    pulses: Vec<Pulse>,
    /// The edge light towards what recent undo / redo steps changed out of sight.
    edges: Vec<EdgeFlash>,
    mode: Mode,
    /// The Ctrl+Alt+drag brush resize in progress (`Some` exactly while `mode` is `Resize`).
    resize: Option<Resize>,
    /// The mouse pointer is locked where a resize began (Wayland), so it is still there after it.
    pointer_lock: Option<crate::pointer_lock::PointerLock>,
    button: u32, // button that started the current Draw/Pan
    presses: u32, // presses so far that did something to the picture (not the view): the living background counts them
    space: bool,
    pan_anchor: (f64, f64), // canvas point that was under the pointer when the pan began
    /// What a `Mode::Pan` drag does to the view: move it, zoom it or roll it.
    view_drag: ViewDrag,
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
    /// A stroke whose end is being written on another thread (see `input::Finishing`): the
    /// document is settled (`settle`) before anything else touches it.
    finishing: Option<input::Finishing>,
    /// The layer's tiles the running stroke's results are written into on another thread
    /// (`Stroke::write_elsewhere`); None when they go into the document.
    stroke_writes: Option<input::SharedWrites>,
    /// A stroke ended outside a pointer event (`pump_finishing`, `settle`): the change is
    /// announced on the next frame.
    announce: bool,
    pressure: f64,
    saved_id: u64,
}

impl State {
    fn new() -> Self {
        // The start-up canvas is a new drawing as Settings make it (size and paper colour).
        let (dw, dh) = crate::settings::canvas_size();
        let doc = LayerStack::with_paper(dw, dh, crate::settings::paper_colour());
        let saved_id = doc.state_id();
        let settings = inku_brush::tool::default_settings();
        State {
            doc,
            tile_cache: inku_render::TileTextureCache::default(),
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
            pick_once: false,
            picked_once: None,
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
            fade_from: Vec::new(),
            cursor_node: RefCell::new(None),
            cursor_textures: RefCell::new(Vec::new()),
            transform: None,
            effect_active: false,
            effect_bases: Vec::new(),
            effect_gpu: Vec::new(),
            effect_centre: None,
            centre_moved: None,
            clip: None,
            shift: false,
            alt: false,
            ctrl: false,
            xform_action: None,
            notice: None,
            pulses: Vec::new(),
            edges: Vec::new(),
            mode: Mode::Idle,
            resize: None,
            pointer_lock: None,
            button: 0,
            presses: 0,
            space: false,
            pan_anchor: (0.0, 0.0),
            view_drag: ViewDrag::Move,
            pointer: (0.0, 0.0),
            inside: false,
            hover_eraser: false,
            pen_seen: 0,
            owner: None,
            owner_seen: 0,
            last_sample_ms: 0,
            stroke: None,
            finishing: None,
            stroke_writes: None,
            announce: false,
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

    /// Zoom and centre so the whole canvas is visible: exact fit for big drawings, the largest
    /// whole-number zoom (>= 1) for small ones. Not applied until the widget has a size.
    /// The zoom at which the whole canvas just fits a `w` x `h` window (with its margin), as the
    /// window sees it now: a rolled canvas counts by its bounding box.
    fn exact_fit(&self, w: i32, h: i32) -> f64 {
        self.fit_at(w, h, self.view.target().cos_sin())
    }

    /// The same fit with the canvas unrolled: "100%" in the title, so rolling the view does
    /// not change the zoom readout.
    fn upright_fit(&self, w: i32, h: i32) -> f64 {
        self.fit_at(w, h, (1.0, 0.0))
    }

    fn fit_at(&self, w: i32, h: i32, (c, sn): (f64, f64)) -> f64 {
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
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

    // ---- canvas frame (hold N) -------------------------------------------------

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

    // ---- drawing -----------------------------------------------------------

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
    /// The canvas's state, the document settled first (`State::settle`: a stroke whose end is
    /// still being written is taken in). Everything but a frame (its tick and its drawing) and
    /// the pointer's own events goes through here.
    #[track_caller]
    fn state(&self) -> std::cell::RefMut<'_, State> {
        let mut st = self.imp().state.borrow_mut();
        st.settle_for(std::panic::Location::caller());
        st
    }

    /// `state` for reading.
    #[track_caller]
    fn state_ref(&self) -> std::cell::Ref<'_, State> {
        if self.imp().state.borrow().finishing.is_some() {
            self.imp().state.borrow_mut().settle_for(std::panic::Location::caller());
        }
        self.imp().state.borrow()
    }

    pub fn new() -> Self {
        // Enumerate and initialise the compute device away from GTK's event thread (a stroke
        // begun before it is ready waits for it: `gpu::wait_until_ready`).
        inku_gpu::initialize_async();
        glib::Object::new()
    }

    /// This window's frame log (each window counts its own frames: `perf::Frames`).
    pub fn frames(&self) -> inku_diag::perf::Frames {
        self.imp().frames.clone()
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
        // (Whatever switched the picker off also ended a one-shot pick: tell its owner.)
        let stale = {
            let mut st = self.state();
            let stale = st.pick_once && !st.picking;
            if stale {
                st.pick_once = false;
            }
            stale
        };
        if stale {
            self.end_pick_once(None);
        }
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

    /// A press, drag or lasso is under way (the dock keeps out of the way meanwhile).
    pub fn is_busy(&self) -> bool {
        self.state_ref().mode != Mode::Idle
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

    /// A stroke is being drawn, or the transform tool holds part of the drawing in the air:
    /// not a moment to save, open or replace the drawing.
    /// The pen (or mouse) is down painting a stroke right now.
    pub fn is_stroking(&self) -> bool {
        self.state_ref().mode == Mode::Draw
    }

    pub fn is_drawing(&self) -> bool {
        let st = self.state_ref();
        st.mode == Mode::Draw || st.transform.is_some()
    }

    // ---- transform tool (Ctrl+T) ---------------------------------------------

    /// Give memory back when the card or the machine runs short of it, whatever took it (see
    /// `TileTextureCache::relieve_memory`). Called once a second, also while nothing is drawn;
    /// not in the middle of a stroke or a transform.
    pub fn relieve_memory(&self) {
        let Ok(mut st) = self.imp().state.try_borrow_mut() else { return };
        if st.mode == Mode::Draw || st.transform.is_some() {
            return;
        }
        let st = &mut *st;
        if st.tile_cache.relieve_memory(&st.doc) {
            self.queue_draw();
        }
    }

    /// Canvas facts for the diagnostic log (size, layer count, zoom). Cheap; skipped while busy.
    pub fn log_snapshot(&self) {
        if let Ok(st) = self.imp().state.try_borrow() {
            inku_diag::log::fact(
                "canvas",
                format!("{}x{} px, {} layers, zoom {:.2}", st.doc.width(), st.doc.height(), st.doc.layer_count(), st.view.zoom),
            );
            if inku_diag::log::enabled() {
                inku_diag::log::fact("memory_split", format!("{}; {}", st.doc.memory_split(), st.tile_cache.memory_split()));
            }
        }
    }

    // ---- scripted benchmark (bench.rs) ------------------------------------
    //
    // These drive the same state the pointer handlers drive, so a benchmark measures the real
    // stroke engine, tile cache and scene building, on the real frame clock.
}
