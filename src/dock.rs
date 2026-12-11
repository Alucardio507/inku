//! The tool dock: a small panel at one edge of the window that stays out of sight until the
//! pointer or pen goes near it. Top to bottom: brush size, the tool button (shows the tool in
//! use; click to switch), the colour button (opens the wheel), opacity. Size and opacity belong
//! to the tool shown, so the brush, eraser and blend tool each keep their own.
//!
//! How it is built (so it can grow)
//!   * One way data flows. The canvas owns every setting. The sliders and buttons only call
//!     `InkCanvas::set_brush_size` / `set_opacity` / `toggle_tool` / `set_color`; the canvas tells
//!     the dock when anything changed (also when the change came from the keyboard: `[`, `]`, `E`,
//!     Ctrl+scroll, the right-click wheel / hold picker), and `Inner::sync` repaints the widgets from
//!     `InkCanvas::tool_panel()`. The dock never keeps a copy of a setting. A new knob = a field in
//!     `tool::Settings`, a field in `ToolPanel`, one more row in `build_panel`, one more line in `sync`.
//!   * Layout is computed, not guessed. `dock_rect` uses the dock's natural content height when
//!     placing it. It preserves `MIN_GAP` above and below whenever the controls fit; on a shorter
//!     window it borrows that empty edge space before clipping anything, and never leaves the
//!     content area. It lives in an `Overlay` over the canvas.
//!   * Coming and going. The dock has one number, how far out it is (0 = away, 1 = fully out),
//!     and eases towards a target. Getting near the window edge, at the height of the dock,
//!     raises the target gradually (`approach`): the dock first peeks out, faint, and is fully out
//!     once the pointer is close. Over the dock, or holding a slider, it is fully out; a moment
//!     after the pointer leaves it goes. It never comes out while drawing, panning or lassoing.
//!     When fully away it is not drawn at all (an empty clip region makes GSK warn).
//!   * It never takes keyboard focus, so every shortcut keeps working after using it.
//!   * Which edge is `Edge`; only the layout and the slide direction depend on it.

use crate::brushmenu::BrushMenu;
use crate::calc;
use crate::canvas::InkCanvas;
use crate::color::{self, ColorPopover};
use crate::doc::LayerInfo;
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

/// The window edge the dock sits on.
#[allow(dead_code)] // `Left` is laid out and tested, but no setting picks it yet
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Edge {
    Left,
    Right,
}

/// Where it is by default.
const DEFAULT_EDGE: Edge = Edge::Right;

// All sizes are logical pixels (GTK scales them on high-DPI screens).
use crate::canvas::PEN_PRIORITY_US;
/// Gap between the dock and the window edge it sits on.
const MARGIN: f64 = 12.0;
/// The dock stays at least this far from the top and bottom of the window.
const MIN_GAP: f64 = 48.0;
/// Preferred height as a share of the window height. `MAX_H` caps discretionary space, but
/// the dock may exceed it when GTK reports that its controls need more room.
const HEIGHT_FRAC: f64 = 0.72;
const MAX_H: f64 = 620.0;
/// Closer to the window edge than this, the dock is fully out.
const FULL_W: f64 = 44.0;
/// Between `FULL_W` and this far from the edge it peeks out, more the closer the pointer is.
const APPROACH_W: f64 = 180.0;
/// How far out the peek gets (of the full way) just before it opens completely.
const PEEK_MAX: f64 = 0.55;
/// The approach is felt this far above and below the dock's own height.
const BAND_PAD: f64 = 120.0;
/// Once out, the pointer may be this far from the dock before it counts as having left.
const KEEP_PAD: f64 = 36.0;
const HIDE_DELAY_MS: u64 = 600;
/// A hover panel (layers, brush editor) closes this long after the pointer left it.
const POPUP_CLOSE_MS: u64 = 220;
/// Popovers from the dock open this far clear of it.
const POPUP_GAP: f32 = 10.0;
/// Below this "how far out", the dock is not drawn at all (a few pixels would be all there is).
const MIN_SHOW: f64 = 0.04;
/// How fast it eases (per second): coming out is brisker than going away.
const RATE_IN: f64 = 16.0;
const RATE_OUT: f64 = 10.0;

const CSS: &str = "
/* The window: rounded on all four corners (the theme only rounds the top two),
   square again when maximised, fullscreen or tiled. (Its content is clipped to the
   corners by `set_overflow` in main.rs: CSS has no overflow property.) */
popover.ink-brush > contents {
    background-color: alpha(#1c1c1f, 0.97);
    border: 1px solid alpha(white, 0.12);
    border-radius: 18px;
    padding: 0;
    color: #ececef;
}
.ink-brush-body {
    padding: 14px 16px 16px 16px;
    color: #ececef;
}
.ink-brush-body label {
    font-size: 12px;
    font-weight: 600;
}
.ink-brush-body label.brush-title {
    font-size: 14px;
    font-weight: 700;
}
.ink-brush-body label.dim, .ink-brush-body label.range-value {
    font-size: 11px;
    font-weight: 500;
    opacity: 0.65;
    font-variant-numeric: tabular-nums;
}
.ink-brush-body button {
    background: alpha(white, 0.10);
    color: inherit;
    border: none;
    border-radius: 10px;
    box-shadow: none;
    min-height: 26px;
    padding: 0 12px;
}
.ink-brush-body button:hover {
    background: alpha(white, 0.18);
}
/* Switches (effect bar, brush menu, settings): a clear outline and a pale knob, blue when on
   (grey on grey was hard to see). */
.ink-fx switch, .ink-brush switch {
    min-width: 44px;
    min-height: 24px;
    background: alpha(white, 0.22);
    border: 1px solid alpha(white, 0.45);
    border-radius: 99px;
    box-shadow: none;
    outline: none;
}
.ink-fx switch:checked, .ink-brush switch:checked {
    background: #4c9aff;
    border-color: #4c9aff;
}
.ink-fx switch slider, .ink-brush switch slider {
    background: #f4f4f6;
    border: none;
    border-radius: 99px;
    min-width: 20px;
    min-height: 20px;
    margin: 1px;
    box-shadow: 0 1px 2px alpha(black, 0.45);
}
.ink-brush switch:disabled {
    opacity: 0.45;
}
/* The three-way direction switch: joined buttons, the chosen one lit. */
.ink-brush-body .ink-segmented button {
    border-radius: 0;
    padding: 0 8px;
    font-size: 11px;
}
.ink-brush-body .ink-segmented button:first-child {
    border-radius: 10px 0 0 10px;
}
.ink-brush-body .ink-segmented button:last-child {
    border-radius: 0 10px 10px 0;
}
.ink-brush-body .ink-segmented button:checked {
    background: #4c9aff;
    color: #14161a;
}
/* The blend-mode button (opens the list) and the list: chips, the chosen one lit. */
.ink-brush-body button.ink-choice {
    padding: 0 10px;
}
.ink-mode-list {
    padding: 12px;
}
.ink-mode-list button.ink-mode {
    min-height: 28px;
    padding: 0 6px;
    font-size: 11px;
    border-radius: 8px;
}
.ink-mode-list button.ink-mode:checked {
    background: #4c9aff;
    color: #14161a;
}
.ink-brush-body scale trough {
    background: alpha(white, 0.16);
    border-radius: 99px;
    min-height: 6px;
}
.ink-brush-body scale highlight {
    background: #4c9aff;
    border-radius: 99px;
}
.ink-brush-body scale slider {
    background: #f4f4f6;
    border: none;
    border-radius: 99px;
    min-width: 18px;
    min-height: 18px;
    box-shadow: 0 1px 3px alpha(black, 0.4);
}
.ink-brush-body scale marks label {
    font-size: 10px;
    opacity: 0.55;
}
/* Breeze's scrollbar thumb is 6px + 2*5px border with -9px margins: -2px across, which GTK
   warns about ('GtkGizmo (slider) reported min width -2') for every scrolled list. 8px makes
   it exactly 0, what GTK clamped it to anyway, so nothing moves. */
scrollbar.vertical slider { min-width: 8px; }
scrollbar.horizontal slider { min-height: 8px; }
/* No theme (Breeze) accent borders on sliders: the fill, track and knob stay borderless in
   every state, focused, hovered, dragged or backdrop. */
scale, scale:focus, scale:focus-visible, scale:focus-within,
scale trough, scale trough:backdrop, scale trough:disabled,
scale highlight, scale highlight:backdrop, scale highlight:disabled,
scale slider, scale slider:hover, scale slider:active, scale slider:focus,
scale slider:backdrop, scale slider:hover:backdrop, scale slider:active:backdrop,
scale slider:disabled, scale:focus-within slider, scale:focus-within slider:backdrop {
    border: none;
    outline: none;
}
/* Nor on switch knobs when hovered or focused. */
switch slider, switch:hover slider, switch:focus slider, switch:disabled slider {
    border: none;
    outline: none;
}
switch:focus, switch:focus-visible { outline: none; }
/* Keep thumb sizing local to each control below. Do not globally override GtkRange thumb
   margins: GTK uses its styled slider/trough geometry for pointer-to-value mapping. */
window.csd {
    /* Let GTK's native CSD/theme own the corner shape. Only replace the default white
       surface behind the clipped canvas with the canvas backdrop. */
    background-color: #212123;
}
/* Settings: section titles, buttons and the window-shape chips as in the brush editor. */
.ink-settings label.ink-section {
    font-size: 11px;
    font-weight: 600;
    opacity: 0.55;
    margin-top: 4px;
    margin-bottom: -4px;
}
.ink-settings button {
    background: alpha(white, 0.10);
    color: inherit;
    border: none;
    border-radius: 10px;
    box-shadow: none;
    min-height: 26px;
    padding: 0 10px;
}
.ink-settings button:hover {
    background: alpha(white, 0.18);
}
.ink-settings button.ink-mode {
    padding: 0 4px;
    font-size: 11px;
    border-radius: 8px;
    font-variant-numeric: tabular-nums;
}
.ink-settings button.ink-mode:checked {
    background: #4c9aff;
    color: #14161a;
}
/* A colour setting's swatch button (Settings, the effect bar): the colour wheel opens from it. */
button.ink-colour-button, .ink-settings button.ink-colour-button {
    padding: 3px;
    min-height: 0;
    min-width: 0;
    border-radius: 8px;
}
.ink-wheel {
    background-color: alpha(#1c1c1f, 0.96);
    border: 1px solid alpha(white, 0.12);
    border-radius: 16px;
    color: #ececef;
}
.ink-wheel button {
    background: alpha(white, 0.10);
    color: inherit;
    border: none;
    border-radius: 10px;
    box-shadow: none;
    min-height: 32px;
}
.ink-wheel button:hover {
    background: alpha(white, 0.18);
}
.ink-dock {
    background-color: alpha(#1c1c1f, 0.92);
    border: 1px solid alpha(white, 0.12);
    border-radius: 22px;
    padding: 14px 8px;
    color: #ececef;
}
.ink-dock entry.dock-edit {
    min-height: 0;
    padding: 2px 4px;
    border-radius: 8px;
}
.ink-dock label {
    font-size: 11px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    opacity: 0.8;
}
.ink-dock scale.ink-dock-slider {
    min-width: 40px;
    min-height: 160px;
    padding: 0;
}
.ink-dock scale.ink-dock-slider trough {
    background: alpha(white, 0.14);
    border: none;
    border-radius: 99px;
    min-width: 12px;
    min-height: 8px;
    margin: 6px 0;
}
.ink-dock scale.ink-dock-slider highlight {
    background: #4c9aff;
    border-radius: 99px;
}
.ink-dock scale.ink-dock-slider slider {
    background: #f4f4f6;
    border: none;
    border-radius: 99px;
    min-width: 20px;
    min-height: 20px;
    box-shadow: 0 1px 3px alpha(black, 0.35);
}
.ink-dock scale:disabled {
    opacity: 0.35;
}
.ink-dock button.dock-tool {
    background: alpha(white, 0.10);
    color: inherit;
    border: none;
    border-radius: 12px;
    box-shadow: none;
    min-height: 40px;
    padding: 0 4px;
    font-size: 12px;
    font-weight: 600;
}
.ink-dock button.ink-navigator {
    background: alpha(white, 0.10);
    color: inherit;
    border: 1px solid alpha(white, 0.12);
    border-radius: 10px;
    box-shadow: none;
    min-width: 0;
    min-height: 40px;
    padding: 2px 4px;
}
.ink-dock button.ink-navigator:hover {
    background: alpha(white, 0.18);
    border-color: alpha(#4c9aff, 0.65);
}
.ink-layers-body {
    padding: 12px;
    color: #ececef;
}
.ink-layers-body label {
    font-size: 12px;
    font-weight: 600;
}
.ink-layers-body button {
    background: alpha(white, 0.10);
    color: inherit;
    border: none;
    border-radius: 8px;
    box-shadow: none;
    min-height: 28px;
    padding: 0 8px;
}
.ink-layers-body button:hover {
    background: alpha(white, 0.18);
}
.ink-layer-row {
    padding: 3px;
    border-radius: 9px;
    background: alpha(white, 0.035);
}
/* The selected layer: a clearly stronger fill, an accent bar down its left edge and a thin
   outline, and its name in bold white; the other names are dimmed a little so the
   difference reads at a glance. */
.ink-layer-row.selected {
    background: alpha(#4c9aff, 0.40);
    box-shadow: inset 4px 0 0 #4c9aff, inset 0 0 0 1px alpha(#4c9aff, 0.85);
}
.ink-layer-row button.layer-name {
    background: transparent;
    min-height: 30px;
}
.ink-layer-row button.layer-name label {
    opacity: 0.70;
}
.ink-layer-row.selected button.layer-name label {
    opacity: 1;
    color: white;
    font-weight: 800;
}
.ink-layer-row button.layer-name:disabled {
    opacity: 0.8;
}
.ink-layer-row.dragging {
    background: alpha(#4c9aff, 0.32);
    box-shadow: 0 4px 14px alpha(black, 0.55);
}
/* A big, forgiving hit area: the box is easy to land on and toggles on the first click. */
.ink-layer-row checkbutton {
    padding: 0 6px;
    min-width: 30px;
    min-height: 30px;
}
.ink-layer-row checkbutton check {
    min-width: 18px;
    min-height: 18px;
}
.ink-layer-scroll {
    min-width: 258px;
    min-height: 220px;
}
.ink-layer-scroll > viewport {
    padding-right: 4px;
}
.ink-layer-row button.layer-delete {
    min-width: 30px;
    min-height: 30px;
    padding: 0;
    margin-left: 2px;
    font-size: 16px;
}
.ink-layer-menu {
    padding: 8px;
}
.ink-layer-menu entry {
    min-height: 30px;
    padding: 0 8px;
}
.ink-winbar {
    padding: 0 6px 0 12px;
    color: #ececef;
}
/* No background: a dark halo keeps the text readable on white paper and on the dark backdrop. */
.ink-winbar label.ink-wintitle {
    font-size: 12px;
    font-weight: 500;
    font-variant-numeric: tabular-nums;
    text-shadow: 0 0 3px alpha(black, 0.95), 0 1px 2px alpha(black, 0.9);
}
.ink-winbar windowcontrols button {
    background: transparent;
    color: inherit;
    border: none;
    box-shadow: none;
    min-width: 24px;
    min-height: 24px;
    padding: 0;
    -gtk-icon-shadow: 0 0 3px alpha(black, 0.95), 0 1px 2px alpha(black, 0.9);
}
.ink-winbar windowcontrols button:hover {
    background: alpha(white, 0.16);
}
.ink-wheel entry.ink-hex, .ink-wheel entry.ink-num {
    background: alpha(white, 0.08);
    color: inherit;
    border: none;
    border-radius: 10px;
    box-shadow: none;
    min-height: 32px;
    padding: 0 10px;
    font-family: monospace;
    font-variant-numeric: tabular-nums;
}
.ink-wheel entry.ink-num {
    min-height: 28px;
    padding: 0 8px;
    font-size: 12px;
}
.ink-wheel entry.ink-hex:focus-within, .ink-wheel entry.ink-num:focus-within {
    background: alpha(white, 0.14);
}
.ink-wheel entry.ink-hex.error, .ink-wheel entry.ink-num.error {
    background: alpha(#e5484d, 0.35);
}
.ink-wheel label.ink-axis {
    font-size: 12px;
    font-weight: 700;
    opacity: 0.75;
    min-width: 14px;
}
.ink-wheel button.ink-model {
    min-width: 64px;
    font-weight: 600;
    font-size: 12px;
}
/* Recent colours: small round swatches, the one in use ringed. */
.ink-wheel button.ink-swatch {
    background: transparent;
    min-height: 0;
    min-width: 0;
    padding: 3px;
    border-radius: 99px;
}
.ink-wheel button.ink-swatch:hover {
    background: alpha(white, 0.14);
}
.ink-wheel button.ink-swatch.current {
    box-shadow: inset 0 0 0 2px #4c9aff;
}
.ink-dock button.dock-color {
    background: alpha(white, 0.10);
    border: none;
    border-radius: 99px;
    box-shadow: none;
    min-width: 46px;
    min-height: 46px;
    padding: 0;
}
.ink-dock button.dock-color:hover {
    background: alpha(white, 0.18);
}
.ink-dock button.dock-tool:hover {
    background: alpha(white, 0.18);
}
.ink-dock button.dock-tool:active {
    background: alpha(#4c9aff, 0.28);
}
";

// ---- layout and slider maths (pure, tested) ----------------------------------------------

/// Where the dock sits in a window area of `w` x `h`: (x, y, width, height). `dw` is its
/// width (less than the full width while it slides), `natural_h` its preferred content height.
fn dock_rect(edge: Edge, w: f64, h: f64, dw: f64, natural_h: f64) -> (f64, f64, f64, f64) {
    let safe_room = (h - 2.0 * MIN_GAP).max(0.0);
    // MAX_H limits discretionary height, not the space GTK says the controls require. The
    // previous unconditional `.min(MAX_H)` could allocate 620px to a box whose minimum was
    // 633px (the two dock sliders plus the controls), producing a GTK critical on every layout.
    // Keep at least the natural content height whenever the window can fit it; only borrow the
    // top/bottom breathing room when necessary. If the window itself is shorter than the content,
    // use all available height rather than positioning the dock outside the window.
    let content_min = natural_h.min(h.max(0.0));
    let preferred = (h * HEIGHT_FRAC).max(natural_h).min(MAX_H).max(content_min);
    let dh = if preferred <= safe_room { preferred } else { preferred.min(h.max(0.0)) };
    let y = ((h - dh) * 0.5).max(0.0).round();
    let x = match edge {
        Edge::Right => w - MARGIN - dw,
        Edge::Left => MARGIN,
    };
    (x.round(), y, dw, dh)
}

/// How far out the dock should be when the pointer is `dist` pixels from the window edge:
/// 0 when far, rising smoothly to `PEEK_MAX` as it closes in, and 1 (fully out) when close.
fn approach(dist: f64) -> f64 {
    if dist <= FULL_W {
        1.0
    } else if dist >= APPROACH_W {
        0.0
    } else {
        let t = 1.0 - (dist - FULL_W) / (APPROACH_W - FULL_W);
        PEEK_MAX * t * t * (3.0 - 2.0 * t)
    }
}

/// Brush size runs from 1px to the whole canvas, so the slider is logarithmic: the same
/// distance on the slider is the same *relative* change at every size (as Ctrl+scroll already is).
fn size_to_t(px: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    ((px.max(lo).ln() - lo.ln()) / (hi.ln() - lo.ln())).clamp(0.0, 1.0)
}

fn t_to_size(t: f64, lo: f64, hi: f64) -> f64 {
    (lo.ln() + t.clamp(0.0, 1.0) * (hi.ln() - lo.ln())).exp()
}

// ---- the dock ------------------------------------------------------------------------------

pub struct Dock {
    root: gtk::Overlay,
    inner: Rc<Inner>,
}

struct Inner {
    canvas: InkCanvas,
    overlay: gtk::Overlay,
    /// The panel's widgets (see `build_panel`).
    ui: Widgets,
    layers_open: Cell<bool>,
    /// Invalidates pending close timers whenever the pointer enters any layer UI surface.
    layer_hover_gen: Cell<u64>,
    /// Number of layer UI surfaces currently under the pointer (button, list, rows, context menu).
    layer_hover_count: Cell<u32>,
    settings_hovered: Cell<bool>,
    settings_btn_hovered: Cell<bool>,
    settings_open: Cell<bool>,
    /// When a pen last moved over the window (monotonic us): a mouse is ignored meanwhile.
    pen_seen: Cell<i64>,
    settings_changed: RefCell<Option<Rc<dyn Fn()>>>,
    /// Settings > New canvas size was clicked: the app shows the size card.
    canvas_size_request: RefCell<Option<Rc<dyn Fn()>>>,
    /// One row per layer, kept for the layer's whole life and updated in place.
    layer_rows: Rc<RefCell<Vec<LayerRow>>>,
    /// The row being dragged, if any.
    layer_drag: Rc<RefCell<Option<LayerDrag>>>,
    /// A glide animation is running.
    layer_ticking: Rc<Cell<bool>>,
    /// A number is being typed into one of the two fields: the dock stays out.
    editing: Cell<bool>,
    /// The brush editor (right-click the brush button), and whether it is open: the dock stays out.
    brush_menu: Rc<BrushMenu>,
    brush_open: Cell<bool>,
    /// Like `layer_hover_*`, for the brush editor and the brush button.
    brush_hover_gen: Cell<u64>,
    brush_hover_count: Cell<u32>,
    /// Counts the times a field was opened, so a timer from an earlier opening can tell it is stale.
    edit_gen: Cell<u64>,
    colors: Rc<ColorPopover>,
    /// Shared with the overlay's layout callback.
    edge: Rc<Cell<Edge>>,
    /// How far out the dock is now (0..=1), and where it is heading.
    anim: Rc<Cell<f64>>,
    target: Cell<f64>,
    ticking: Cell<bool>,
    /// The panel's natural (width, height), measured while it is drawn; it is not
    /// measurable while hidden.
    dims: Rc<Cell<(f64, f64)>>,
    /// The pointer in overlay coordinates; None when it is not over the window.
    pointer: Cell<Option<(f64, f64)>>,
    /// A button went down on the dock and is not up yet (a slider is being dragged).
    held: Cell<bool>,
    /// The colour wheel was opened from the dock's button and is still open.
    wheel_open: Cell<bool>,
    /// The dock is committed to being fully out (it waits `HIDE_DELAY_MS` before leaving).
    out: Cell<bool>,
    /// True while `sync` moves the sliders: their change signals must not reach the canvas.
    syncing: Cell<bool>,
    /// The pending "leave" timer.
    timer: RefCell<Option<glib::SourceId>>,
}

/// The widgets of the panel, top to bottom.
struct Widgets {
    panel: gtk::Box,
    size: gtk::Scale,
    size_label: gtk::Label,
    size_stack: gtk::Stack,
    size_entry: gtk::Entry,
    tool: gtk::Button,
    color_btn: gtk::Button,
    color_redraw: Box<dyn Fn()>,
    layers_btn: gtk::Button,
    navigator_preview: crate::thumb::Thumb,
    layers_popover: gtk::Popover,
    settings_btn: gtk::Button,
    settings_popover: gtk::Popover,
    performance_title: gtk::Switch,
    performance_overlay: gtk::Switch,
    version_title: gtk::Switch,
    diagnostic_log: gtk::Switch,
    focus_hover: gtk::Switch,
    /// The window's shape at launch: one chip per `settings::WINDOW_RATIOS`.
    window_ratio: Vec<gtk::ToggleButton>,
    /// The size new canvases get (opens the size card), and the label on it.
    canvas_size: gtk::Button,
    canvas_size_label: gtk::Label,
    /// The paper colour of new drawings (opens the colour wheel on it).
    paper: color::ColourButton,
    layer_list: gtk::Fixed,
    layer_hint: gtk::Label,
    layer_add: gtk::Button,
    opacity: gtk::Scale,
    opacity_label: gtk::Label,
    opacity_stack: gtk::Stack,
    opacity_entry: gtk::Entry,
}

impl Dock {
    /// Wraps `canvas` in an overlay that carries the dock. Put `widget()` in the window.
    pub fn new(canvas: &InkCanvas) -> Dock {
        install_css();
        let w = build_panel(canvas);
        let panel = w.panel.clone();

        let overlay = gtk::Overlay::new();
        overlay.set_child(Some(canvas));
        overlay.add_overlay(&panel);
        overlay.set_clip_overlay(&panel, true);

        // What the layout callback needs, shared with the dock proper.
        let edge = Rc::new(Cell::new(DEFAULT_EDGE));
        let anim = Rc::new(Cell::new(0.0));
        let (_, nat_w, _, _) = panel.measure(gtk::Orientation::Horizontal, -1);
        let (_, nat_h, _, _) = panel.measure(gtk::Orientation::Vertical, nat_w);
        let dims = Rc::new(Cell::new((nat_w as f64, nat_h as f64)));

        // Placement: the dock's rectangle when fully out, shifted towards the edge by how far
        // it is still to come (it slides in from beyond the edge, and is clipped by the window).
        {
            let (edge, anim, dims, panel) = (edge.clone(), anim.clone(), dims.clone(), panel.clone());
            overlay.connect_get_child_position(move |ov, child| {
                if child != panel.upcast_ref::<gtk::Widget>() {
                    return None;
                }
                if panel.is_visible() {
                    let (_, nat_w, _, _) = panel.measure(gtk::Orientation::Horizontal, -1);
                    let (_, nat_h, _, _) = panel.measure(gtk::Orientation::Vertical, nat_w);
                    dims.set((nat_w as f64, nat_h as f64));
                }
                let (nat_w, natural_h) = dims.get();
                let (x, y, w, h) = dock_rect(edge.get(), ov.width() as f64, ov.height() as f64, nat_w, natural_h);
                let away = (1.0 - anim.get()) * (nat_w + MARGIN);
                let x = match edge.get() {
                    Edge::Right => x + away,
                    Edge::Left => x - away,
                };
                Some(gdk::Rectangle::new(x.round() as i32, y as i32, w as i32, h as i32))
            });
        }
        panel.set_overflow(gtk::Overflow::Hidden);
        panel.set_visible(false); // away until the pointer comes

        let brush_menu = BrushMenu::new(canvas, &w.tool);
        let inner = Rc::new(Inner {
            canvas: canvas.clone(),
            overlay: overlay.clone(),
            ui: w,
            layers_open: Cell::new(false),
            layer_hover_gen: Cell::new(0),
            layer_hover_count: Cell::new(0),
            settings_hovered: Cell::new(false),
            settings_btn_hovered: Cell::new(false),
            settings_open: Cell::new(false),
            pen_seen: Cell::new(0),
            settings_changed: RefCell::new(None),
            canvas_size_request: RefCell::new(None),
            layer_rows: Rc::new(RefCell::new(Vec::new())),
            layer_drag: Rc::new(RefCell::new(None)),
            layer_ticking: Rc::new(Cell::new(false)),
            editing: Cell::new(false),
            edit_gen: Cell::new(0),
            brush_menu,
            brush_open: Cell::new(false),
            brush_hover_gen: Cell::new(0),
            brush_hover_count: Cell::new(0),
            colors: ColorPopover::new(canvas, &overlay),
            edge,
            anim,
            target: Cell::new(0.0),
            ticking: Cell::new(false),
            dims,
            pointer: Cell::new(None),
            held: Cell::new(false),
            wheel_open: Cell::new(false),
            out: Cell::new(false),
            syncing: Cell::new(false),
            timer: RefCell::new(None),
        });
        // The window changed size (resize, maximise, fullscreen): an open popover hangs on a dock
        // button that has moved with the dock, and a plain button does not re-place the popovers
        // parented to it. Present them again so they follow.
        {
            let weak = Rc::downgrade(&inner);
            canvas.connect_resized(move || {
                let Some(me) = weak.upgrade() else { return };
                for popover in [&me.ui.layers_popover, &me.ui.settings_popover, me.brush_menu.popover()] {
                    if popover.is_visible() {
                        popover.present();
                    }
                }
            });
        }
        inner.connect_controls();
        inner.connect_layer_drag();
        inner.connect_pointer();
        // GTK may deliver an initial motion-enter while the window is still being mapped,
        // without a matching leave until focus changes. Start with clean hover bookkeeping;
        // subsequent enter events will establish the actual pointer state.
        {
            let weak = Rc::downgrade(&inner);
            inner.overlay.connect_map(move |_| {
                if let Some(me) = weak.upgrade() {
                    me.layer_hover_count.set(0);
                    me.layer_hover_gen.set(me.layer_hover_gen.get().wrapping_add(1));
                    me.brush_hover_count.set(0);
                    me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                    me.settings_hovered.set(false);
                    me.settings_btn_hovered.set(false);
                }
            });
        }
        {
            let weak = Rc::downgrade(&inner);
            canvas.connect_tool_changed(move || {
                if let Some(i) = weak.upgrade() {
                    i.sync();
                }
            });
            let weak = Rc::downgrade(&inner);
            canvas.connect_view_changed(move || {
                if let Some(i) = weak.upgrade() {
                    i.ui.navigator_preview.queue_draw();
                }
            });
            let weak = Rc::downgrade(&inner);
            canvas.connect_preview_changed(move || {
                if let Some(i) = weak.upgrade() {
                    i.ui.navigator_preview.queue_draw();
                    if i.layers_open.get() {
                        i.refresh_layers();
                    }
                }
            });
            let weak = Rc::downgrade(&inner);
            // Right click on the canvas: the colour wheel, right where the pointer is.
            canvas.connect_color_request(move |x, y| {
                if let Some(i) = weak.upgrade() {
                    i.wheel_open.set(false);
                    i.colors.open(&i.overlay, gtk::PositionType::Bottom, Some((x, y)));
                }
            });
        }
        inner.sync();
        Dock { root: overlay, inner }
    }

    /// The widget to put in the window: the canvas with the dock over it.
    pub fn widget(&self) -> &gtk::Overlay {
        &self.root
    }

    /// Notify the application when one of the user-facing settings switches changes.
    pub fn connect_settings_changed(&self, f: impl Fn() + 'static) {
        *self.inner.settings_changed.borrow_mut() = Some(Rc::new(f));
    }

    /// Settings > New canvas size: `f` shows the size card (it lives with the app's dialogs).
    pub fn connect_canvas_size_request(&self, f: impl Fn() + 'static) {
        *self.inner.canvas_size_request.borrow_mut() = Some(Rc::new(f));
    }

    /// A setting changed elsewhere (the size card): show it.
    pub fn sync_settings(&self) {
        let (w, h) = crate::settings::canvas_size();
        self.inner.ui.canvas_size_label.set_text(&format!("{w} × {h} px"));
    }

    /// Move the dock to another window edge. (No setting uses this yet.)
    #[allow(dead_code)]
    pub fn set_edge(&self, edge: Edge) {
        self.inner.edge.set(edge);
        self.root.queue_allocate();
    }

    /// Before the window goes: the wheel panel comes out of the overlay.
    pub fn teardown(&self) {
        self.inner.colors.teardown();
    }

    /// The window lost or regained the keyboard focus (alt-tab, another window on top...). Releases
    /// and clicks that happen meanwhile go to other windows, so anything the dock was waiting for
    /// (a slider in hand, the wheel hanging open) would wait for ever. Put it all back to rest:
    /// close the wheel (like a popover would on losing focus), and let the dock follow the pointer again.
    pub fn reset_transient(&self) {
        let me = &self.inner;
        me.held.set(false);
        me.forget_pointer();
        me.sync(); // reconcile a slider if focus was lost before its release event arrived
        me.colors.close(); // (tells `wheel_open` through `connect_closed` when it was open)
        me.wheel_open.set(false);
        me.settings_btn_hovered.set(false); // crossing-window leave events are not guaranteed
        // A popup must never survive a focus transition: GTK can otherwise retain a stale
        // pointer/keyboard grab and leave the app feeling modal after it has visually closed.
        me.dismiss_popovers();
        me.evaluate();
    }

    /// The window came back to the front: where the pointer was before the focus changed means
    /// nothing now (the leave may never have come, and a mouse parked by the dock's edge would
    /// slide it out under a pen on the other side). Forget it, so the dock does not come out at
    /// a stale spot; the next real motion over the window places it again. A slider grabbed by
    /// the very click that activated the window keeps its grab.
    pub fn window_activated(&self) {
        let me = &self.inner;
        if !me.held.get() {
            me.forget_pointer();
        }
    }

    /// Close every panel popover. Returns true when something was open.
    pub fn dismiss_popovers(&self) -> bool {
        self.inner.dismiss_popovers()
    }

    /// The dock actions the benchmark's UI probes drive.
    pub fn bench_ui(&self) -> crate::bench::Ui {
        let weak = Rc::downgrade(&self.inner);
        let (w1, w2, w3, w4) = (weak.clone(), weak.clone(), weak.clone(), weak);
        crate::bench::Ui {
            open_layers: Box::new(move || {
                if let Some(me) = w1.upgrade() {
                    me.open_layers();
                }
            }),
            open_layer_menu: Box::new(move |n| {
                let Some(me) = w2.upgrade() else { return false };
                let rows = me.layer_rows.borrow();
                let mut rows: Vec<_> = rows.iter().collect();
                rows.sort_by(|a, b| a.target.get().total_cmp(&b.target.get()));
                let Some(row) = rows.get(n) else { return false };
                me.layer_hover_count.set(me.layer_hover_count.get().max(1));
                me.layer_hover_gen.set(me.layer_hover_gen.get().wrapping_add(1));
                row.menu.set_pointing_to(Some(&gdk::Rectangle::new(40, 10, 1, 1)));
                row.menu.popup();
                true
            }),
            close_layers: Box::new(move || {
                if let Some(me) = w3.upgrade() {
                    me.ui.layers_popover.popdown();
                }
            }),
            dismiss: Box::new(move || {
                if let Some(me) = w4.upgrade() {
                    me.dismiss_popovers();
                }
            }),
        }
    }
}

#[allow(deprecated)] // the display-wide CSS hook is the usual way for an app-wide stylesheet
fn install_css() {
    let Some(display) = gdk::Display::default() else { return };
    let css = gtk::CssProvider::new();
    css.load_from_string(&format!("{CSS}{}", crate::brushmenu::CSS));
    // Keep application thumb dimensions stable without overriding GtkRange's native margins,
    // which participate in the same geometry GTK uses to map pointer positions to values.
    gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION + 1);
}

/// A line `width` wide centred on the edge of `rect` (as a cairo stroke of it would be).
fn append_outline(snap: &gtk::Snapshot, rect: &graphene::Rect, width: f32, color: gdk::RGBA) {
    let half = width * 0.5;
    let outer = graphene::Rect::new(rect.x() - half, rect.y() - half, rect.width() + width, rect.height() + width);
    let rounded = gsk::RoundedRect::from_rect(outer, 0.0);
    snap.append_border(&rounded, &[width; 4], &[color; 4]);
}

/// The dock's thumbnails remake their picture at most this often while the drawing changes
/// (a stroke changes it every frame); their checker still breathes every displayed frame.
const PREVIEW_REFRESH_US: i64 = 40_000;

/// The widgets, top to bottom: size label and slider, tool and colour buttons, layers, then
/// opacity label and slider. Nothing in here can take keyboard focus (the canvas keeps it).
fn build_panel(canvas: &InkCanvas) -> Widgets {
    // GTK ranges normally increase from top to bottom when vertical; invert explicitly so
    // both dock sliders increase from bottom to top (up = more).
    let slider = |max: f64, step: f64, tip: &str| {
        let s = gtk::Scale::with_range(gtk::Orientation::Vertical, 0.0, max, step);
        s.set_draw_value(false);
        s.set_inverted(true);
        s.set_vexpand(false);
        s.set_halign(gtk::Align::Center);
        s.set_valign(gtk::Align::Center);
        s.set_size_request(40, 160);
        s.add_css_class("ink-dock-slider");
        s.set_focusable(false);
        s.set_focus_on_click(false);
        s.set_tooltip_text(Some(tip));
        s
    };
    // Size: position along the slider 0..1, shown on a logarithmic scale (see `size_to_t`).
    let size = slider(1.0, 0.001, "Brush size   ( [  ]  or  Ctrl + scroll, also while drawing )");
    // Opacity: whole percent.
    let opacity = slider(100.0, 1.0, "Opacity");
    opacity.set_range(1.0, 100.0); // never 0: a stroke you can't see is never wanted

    let size_label = gtk::Label::new(None);
    let opacity_label = gtk::Label::new(None);
    for l in [&size_label, &opacity_label] {
        l.set_width_chars(5);
    }

    // The two numbers turn into a field when clicked (see `Inner::wire_edit`).
    let (size_stack, size_entry) = editable(&size_label, "Click to type a size in pixels. Math works: 24*2, or *2 to double");
    let (opacity_stack, opacity_entry) = editable(&opacity_label, "Click to type an opacity in %. Math works: 100/4, or /2 to halve");
    size_stack.set_halign(gtk::Align::Center);
    opacity_stack.set_halign(gtk::Align::Center);

    let tool = gtk::Button::with_label("Brush");
    tool.add_css_class("dock-tool");
    tool.set_focusable(false);
    tool.set_focus_on_click(false);
    tool.set_tooltip_text(Some("Switch brush / eraser (E) · brush (C) · blend (B) · right-click for brush settings"));

    // Round colour button: the wheel, with the current colour in its triangle.
    let (icon, color_redraw) = color::icon(canvas);
    let color_btn = gtk::Button::new();
    color_btn.set_child(Some(&icon));
    color_btn.add_css_class("dock-color");
    color_btn.set_halign(gtk::Align::Center);
    color_btn.set_focusable(false);
    color_btn.set_focus_on_click(false);
    color_btn.set_tooltip_text(Some("Colour wheel   ( short right-click opens · hold 0.6s, then release to sample )"));

    let panel = gtk::Box::new(gtk::Orientation::Vertical, 9);
    panel.add_css_class("ink-dock");
    panel.append(&size_stack);
    panel.append(&size);
    panel.append(&tool);
    panel.append(&color_btn);

    // The navigator button is a live miniature of the whole canvas. Its outlined rectangle is
    // the current viewport; clicking it (or simply hovering) opens the individual layer list.
    let layers_btn = gtk::Button::new();
    layers_btn.add_css_class("ink-navigator");
    layers_btn.set_focusable(false);
    layers_btn.set_focus_on_click(false);
    layers_btn.set_tooltip_text(Some("Canvas navigator · hover or click to inspect layers"));
    // Keep the navigator at the same 40px control height as the old dock button. The
    // thumbnail itself is a wide, shallow area and fits the canvas aspect ratio inside it.
    // As wide as the colour button and a little taller than the old 34px, so the navigator no
    // longer sets the dock's width (at 72px it made the dock ~20px wider than everything else).
    // Drawn by GSK (thumb.rs): the picture is a texture remade only when the drawing changed,
    // at most every `PREVIEW_REFRESH_US` (a stroke changes it every frame); the checker under
    // it breathes every displayed frame.
    let navigator_preview = crate::thumb::Thumb::new(50, 38, {
        let canvas = canvas.clone();
        // (stamp, when made, size, picture)
        let cache: RefCell<Option<(u64, i64, u32, u32, gdk::Texture)>> = RefCell::new(None);
        move |thumb, snap, w, h| {
            snap.append_color(&gdk::RGBA::new(0.10, 0.10, 0.11, 1.0), &graphene::Rect::new(0.0, 0.0, w, h));
            let stamp = canvas.navigator_preview_stamp();
            let now = glib::monotonic_time();
            let (changed, stale) = cache.borrow().as_ref().map_or((true, true), |c| (c.0 != stamp, c.0 != stamp && now - c.1 >= PREVIEW_REFRESH_US));
            if changed && !stale {
                thumb.redraw_soon(); // too soon to remake it: look again next frame
            }
            if stale {
                *cache.borrow_mut() = canvas
                    .navigator_preview(64, 64)
                    .and_then(|(stamp, iw, ih, rgba)| crate::thumb::texture(iw, ih, &rgba).map(|t| (stamp, now, iw, ih, t)));
            }
            let cache = cache.borrow();
            let Some((_, _, iw, ih, texture)) = cache.as_ref() else { return };
            let pad = 3.0;
            let (area_w, area_h) = ((w - pad * 2.0).max(1.0), (h - pad * 2.0).max(1.0));
            let scale = (area_w / *iw as f32).min(area_h / *ih as f32);
            let (dw, dh) = (*iw as f32 * scale, *ih as f32 * scale);
            let (x, y) = ((w - dw) * 0.5, (h - dh) * 0.5);
            let rect = graphene::Rect::new(x, y, dw, dh);
            crate::thumb::append_checker(snap, &rect, 5, thumb.scale_factor(), thumb.checker_level());
            crate::thumb::append_picture(snap, texture, &rect);
            if let Some((vx, vy, vw, vh)) = canvas.navigator_viewport() {
                let view = graphene::Rect::new(x + vx as f32 * dw, y + vy as f32 * dh, (vw as f32 * dw).max(1.0), (vh as f32 * dh).max(1.0));
                snap.append_color(&gdk::RGBA::new(0.46, 0.68, 1.0, 0.15), &view);
                // A 1.5 px line centred on the rectangle's edge, as the cairo stroke was.
                append_outline(snap, &view, 1.5, gdk::RGBA::new(0.55, 0.74, 1.0, 0.98));
            }
            append_outline(snap, &graphene::Rect::new(x + 0.5, y + 0.5, (dw - 1.0).max(0.0), (dh - 1.0).max(0.0)), 1.0, gdk::RGBA::new(1.0, 1.0, 1.0, 0.24));
        }
    });
    navigator_preview.set_hexpand(false);
    navigator_preview.set_vexpand(false);
    navigator_preview.set_halign(gtk::Align::Center);
    navigator_preview.set_valign(gtk::Align::Center);
    layers_btn.set_child(Some(&navigator_preview));
    let layer_popover = gtk::Popover::new();
    layer_popover.set_parent(&layers_btn);
    layer_popover.set_position(gtk::PositionType::Left);
    layer_popover.set_has_arrow(false);
    // The navigator is a non-modal hover panel. Its lifetime is managed by explicit
    // hover/click/Escape handling so nested per-layer menus cannot dismiss it accidentally.
    layer_popover.set_autohide(false);
    // A row's right-click menu is a child popover. Closing that child (including its normal
    // outside-click dismissal) must not cascade into closing the whole layer navigator.
    layer_popover.set_cascade_popdown(false);
    layer_popover.add_css_class("ink-brush");
    let layer_title = gtk::Label::new(Some("Layers"));
    layer_title.set_xalign(0.0);
    layer_title.add_css_class("brush-title");
    let layer_add = gtk::Button::with_label("+ Layer");
    layer_add.set_focusable(false);
    let layer_head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    layer_head.append(&layer_title);
    layer_head.append(&layer_add);
    // The rows are placed by hand (not by a Box) so they can follow the pointer and glide.
    let layer_list = gtk::Fixed::new();
    let layer_hint = gtk::Label::new(Some("No layers. Painting makes one."));
    layer_hint.set_xalign(0.0);
    layer_hint.set_wrap(true);
    layer_hint.set_opacity(0.65);
    layer_hint.set_size_request(ROW_W - 12, -1);
    layer_hint.set_visible(false);
    layer_list.put(&layer_hint, 6.0, 6.0);
    let layer_scroll = gtk::ScrolledWindow::new();
    layer_scroll.add_css_class("ink-layer-scroll");
    layer_scroll.set_policy(gtk::PolicyType::Never, gtk::PolicyType::Automatic);
    // Reserve real layout width for the scrollbar: overlay scrollbars can otherwise sit on top
    // of the delete buttons at the right edge of each layer row.
    layer_scroll.set_overlay_scrolling(false);
    layer_list.set_margin_end(8);
    layer_list.set_size_request(ROW_W, 0);
    layer_scroll.set_child(Some(&layer_list));
    let layer_body = gtk::Box::new(gtk::Orientation::Vertical, 10);
    layer_body.add_css_class("ink-layers-body");
    layer_body.append(&layer_head);
    layer_body.append(&layer_scroll);
    layer_popover.set_child(Some(&layer_body));

    panel.append(&layers_btn);

    // A compact preferences popover is attached to the dock itself. The values live in the
    // shared settings store, not in the widgets, and are written only when a switch changes.
    let settings_btn = gtk::Button::with_label("Settings");
    settings_btn.add_css_class("dock-tool");
    settings_btn.set_focusable(false);
    settings_btn.set_focus_on_click(false);
    settings_btn.set_tooltip_text(Some("Application settings"));

    let settings_popover = gtk::Popover::new();
    settings_popover.set_parent(&settings_btn);
    settings_popover.set_position(gtk::PositionType::Left);
    settings_popover.set_has_arrow(false);
    // Keep settings non-modal: canvas input (including middle-button panning) remains live.
    // Outside clicks and Escape dismiss it explicitly.
    settings_popover.set_autohide(false);
    settings_popover.add_css_class("ink-brush");

    let settings_title = gtk::Label::new(Some("Settings"));
    settings_title.set_xalign(0.0);
    settings_title.add_css_class("brush-title");
    let performance_title = gtk::Switch::new();
    performance_title.set_active(crate::settings::performance_in_title());
    performance_title.set_valign(gtk::Align::Center);
    let performance_overlay = gtk::Switch::new();
    performance_overlay.set_active(crate::settings::performance_overlay());
    performance_overlay.set_valign(gtk::Align::Center);
    performance_overlay.set_tooltip_text(Some("Frame graph, percentiles and GPU / mip / upload rates over the canvas"));
    let version_title = gtk::Switch::new();
    version_title.set_active(crate::settings::show_version_in_title());
    version_title.set_valign(gtk::Align::Center);
    let diagnostic_log = gtk::Switch::new();
    diagnostic_log.set_active(crate::settings::diagnostic_log());
    diagnostic_log.set_valign(gtk::Align::Center);
    diagnostic_log.set_tooltip_text(Some(
        "Writes errors, warnings and performance trouble (sizes, counts, timings, hardware; no file or layer names) to one small file, replaced at every launch: ~/.cache/inku/inku.log",
    ));
    let focus_hover = gtk::Switch::new();
    focus_hover.set_active(crate::settings::focus_on_hover());
    focus_hover.set_valign(gtk::Align::Center);
    focus_hover.set_tooltip_text(Some(
        "Pen or mouse over the window takes the keyboard focus, so shortcuts work right after switching back from another app",
    ));
    let living_backdrop = gtk::Switch::new();
    living_backdrop.set_active(crate::settings::living_backdrop());
    living_backdrop.set_valign(gtk::Align::Center);
    living_backdrop.set_tooltip_text(Some("Soft, slowly drifting shapes in the drawing's colours behind the canvas (paused while you draw)"));
    living_backdrop.connect_active_notify(|s| crate::settings::set_living_backdrop(s.is_active()));
    // What new drawings and the window start as.
    let ratio_grid = gtk::Grid::builder().row_spacing(4).column_spacing(4).column_homogeneous(true).build();
    let current_ratio = crate::settings::window_ratio();
    let mut window_ratio: Vec<gtk::ToggleButton> = Vec::new();
    for (i, &(a, b)) in crate::settings::WINDOW_RATIOS.iter().enumerate() {
        let chip = gtk::ToggleButton::with_label(&format!("{a}:{b}"));
        chip.add_css_class("ink-mode");
        chip.set_focusable(false);
        chip.set_tooltip_text(Some(if a < b { "Portrait" } else if a == b { "Square" } else { "Landscape" }));
        if let Some(first) = window_ratio.first() {
            chip.set_group(Some(first));
        }
        chip.set_active((a, b) == current_ratio);
        ratio_grid.attach(&chip, (i % 4) as i32, (i / 4) as i32, 1, 1);
        window_ratio.push(chip);
    }
    let canvas_size_label = gtk::Label::new(None);
    let (cw, ch) = crate::settings::canvas_size();
    canvas_size_label.set_text(&format!("{cw} × {ch} px"));
    let canvas_size = gtk::Button::new();
    canvas_size.set_child(Some(&canvas_size_label));
    canvas_size.set_focusable(false);
    canvas_size.set_tooltip_text(Some("The size of a new canvas (Ctrl+N, and at start). Ctrl+Shift+N asks each time"));
    let paper = color::ColourButton::new(crate::settings::paper_colour(), gtk::PositionType::Left);
    paper.widget().set_tooltip_text(Some("The colour of the paper layer new drawings start with"));
    paper.set_anchor(&settings_popover); // the wheel opens beside the panel, not over it
    let section = |title: &str| {
        let l = gtk::Label::new(Some(title));
        l.set_xalign(0.0);
        l.add_css_class("ink-section");
        l
    };
    let settings_row = |label: &str, control: &gtk::Widget| {
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 16);
        let text = gtk::Label::new(Some(label));
        text.set_xalign(0.0);
        text.set_hexpand(true);
        row.append(&text);
        row.append(control);
        row
    };
    let settings_body = gtk::Box::new(gtk::Orientation::Vertical, 12);
    settings_body.set_margin_top(12);
    settings_body.set_margin_bottom(12);
    settings_body.set_margin_start(14);
    settings_body.set_margin_end(14);
    settings_body.set_size_request(250, -1);
    settings_body.add_css_class("ink-settings");
    settings_body.append(&settings_title);
    settings_body.append(&section("New drawings"));
    settings_body.append(&settings_row("Canvas size", canvas_size.upcast_ref()));
    settings_body.append(&settings_row("Paper colour", paper.widget().upcast_ref()));
    settings_body.append(&section("Window shape"));
    settings_body.append(&ratio_grid);
    settings_body.append(&section("App"));
    settings_body.append(&settings_row("Performance in title", performance_title.upcast_ref()));
    settings_body.append(&settings_row("Performance overlay", performance_overlay.upcast_ref()));
    settings_body.append(&settings_row("App version in title", version_title.upcast_ref()));
    settings_body.append(&settings_row("Living background", living_backdrop.upcast_ref()));
    settings_body.append(&settings_row("Focus on hover", focus_hover.upcast_ref()));
    settings_body.append(&settings_row("Diagnostic log", diagnostic_log.upcast_ref()));
    settings_popover.set_child(Some(&settings_body));

    panel.append(&opacity_stack);
    panel.append(&opacity);
    panel.append(&settings_btn);
    Widgets {
        panel,
        size,
        size_label,
        size_stack,
        size_entry,
        tool,
        color_btn,
        color_redraw: Box::new(color_redraw),
        layers_btn,
        navigator_preview,
        layers_popover: layer_popover,
        settings_btn,
        settings_popover,
        performance_title,
        performance_overlay,
        version_title,
        diagnostic_log,
        focus_hover,
        window_ratio,
        canvas_size,
        canvas_size_label,
        paper,
        layer_list,
        layer_hint,
        layer_add,
        opacity,
        opacity_label,
        opacity_stack,
        opacity_entry,
    }
}

/// A number shown as a label that becomes a small text field (the second page of the stack)
/// when clicked. Returns the stack to put in the panel and the field.
fn editable(label: &gtk::Label, tip: &str) -> (gtk::Stack, gtk::Entry) {
    let entry = gtk::Entry::new();
    entry.add_css_class("dock-edit");
    entry.set_width_chars(4);
    entry.set_max_width_chars(6);
    gtk::prelude::EditableExt::set_alignment(&entry, 0.5);
    label.set_tooltip_text(Some(tip));
    label.set_cursor_from_name(Some("text"));
    let stack = gtk::Stack::new();
    stack.add_named(label, Some("label"));
    stack.add_named(&entry, Some("entry"));
    stack.set_visible_child_name("label");
    (stack, entry)
}

impl Inner {
    // ---- controls -> canvas ----

    fn connect_controls(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        self.ui.size.connect_value_changed(move |s| {
            let Some(me) = weak.upgrade() else { return };
            if me.syncing.get() {
                return;
            }
            me.close_edits(); // the slider is in hand: a field left open would show a stale number
            let p = me.canvas.tool_panel();
            me.canvas.set_brush_size(t_to_size(s.value(), p.size_min, p.size_max));
        });
        let weak = Rc::downgrade(self);
        self.ui.opacity.connect_value_changed(move |s| {
            let Some(me) = weak.upgrade() else { return };
            if !me.syncing.get() {
                me.close_edits();
                me.canvas.set_opacity((s.value() / 100.0).clamp(0.0, 1.0));
            }
        });
        // Size: pixels, within what the canvas allows. Opacity: percent, 1 to 100.
        self.wire_edit(
            &self.ui.size_stack,
            &self.ui.size_label,
            &self.ui.size_entry,
            |me| me.canvas.tool_panel().size,
            |me, v| {
                let p = me.canvas.tool_panel();
                me.canvas.set_brush_size(v.clamp(p.size_min, p.size_max));
            },
        );
        self.wire_edit(
            &self.ui.opacity_stack,
            &self.ui.opacity_label,
            &self.ui.opacity_entry,
            |me| (me.canvas.tool_panel().opacity * 100.0).round(),
            // Anything typed is clamped to 0..100 % (the canvas keeps a stroke at least barely visible).
            |me, v| me.canvas.set_opacity(v.clamp(0.0, 100.0) / 100.0),
        );
        let canvas = self.canvas.clone();
        self.ui.tool.connect_clicked(move |_| canvas.toggle_tool());
        // Right-click the brush button: the brush editor.
        {
            let weak = Rc::downgrade(self);
            let right = gtk::GestureClick::new();
            right.set_button(gdk::BUTTON_SECONDARY);
            right.connect_pressed(move |g, _, _, _| {
                let Some(me) = weak.upgrade() else { return };
                g.set_state(gtk::EventSequenceState::Claimed);
                me.close_edits();
                me.dismiss_popovers();
                me.brush_open.set(true);
                me.brush_hover_count.set(1); // the pointer is on the brush button
                me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                me.brush_menu.popup(me.beside_dock(me.ui.tool.upcast_ref()));
                me.evaluate();
            });
            self.ui.tool.add_controller(right);
            // Development: `INKU_SHOW_BRUSH_EDITOR=<pen|eraser|blend>[:<page>]` opens the brush
            // editor on that tool and page once the window is up (screenshots of the editor).
            if let Ok(spec) = std::env::var("INKU_SHOW_BRUSH_EDITOR") {
                use crate::tool::Tool;
                let (tool, page) = spec.split_once(':').unwrap_or((spec.as_str(), "tip"));
                let tool = match tool {
                    "eraser" => Tool::Eraser,
                    "blend" => Tool::Blend,
                    _ => Tool::Pen,
                };
                let (weak, page) = (Rc::downgrade(self), page.to_string());
                glib::timeout_add_local_once(Duration::from_millis(1200), move || {
                    let Some(me) = weak.upgrade() else { return };
                    me.canvas.bench_tool(tool, tool.style().default_width);
                    me.brush_open.set(true);
                    me.brush_hover_count.set(1);
                    me.brush_menu.show_page(&page);
                    me.brush_menu.popup(me.beside_dock(me.ui.tool.upcast_ref()));
                    me.evaluate();
                });
            }
            let weak = Rc::downgrade(self);
            self.brush_menu.connect_closed(move || {
                if let Some(me) = weak.upgrade() {
                    me.brush_open.set(false);
                    me.brush_hover_count.set(0);
                    me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                    me.canvas.grab_focus(); // the shortcuts work again
                    me.evaluate();
                }
            });
            // Like the layer list: it stays while the pointer is over it or the brush button,
            // and goes a moment after the pointer left both.
            for widget in [self.ui.tool.upcast_ref::<gtk::Widget>(), self.brush_menu.popover().upcast_ref()] {
                let hover = gtk::EventControllerMotion::new();
                let weak = Rc::downgrade(self);
                hover.connect_enter(move |_, _, _| {
                    if let Some(me) = weak.upgrade() {
                        me.brush_hover_count.set(me.brush_hover_count.get().saturating_add(1));
                        me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                    }
                });
                let weak = Rc::downgrade(self);
                hover.connect_leave(move |_| {
                    if let Some(me) = weak.upgrade() {
                        let count = me.brush_hover_count.get().saturating_sub(1);
                        me.brush_hover_count.set(count);
                        if count == 0 {
                            me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                            me.close_brush_later(me.brush_hover_gen.get());
                        }
                    }
                });
                widget.add_controller(hover);
            }
        }

        // The colour button opens the wheel, growing out of the button, on the side facing the window.
        let weak = Rc::downgrade(self);
        self.ui.color_btn.connect_clicked(move |b| {
            let Some(me) = weak.upgrade() else { return };
            let side = match me.edge.get() {
                Edge::Right => gtk::PositionType::Left,
                Edge::Left => gtk::PositionType::Right,
            };
            me.dismiss_popovers();
            me.wheel_open.set(true); // keeps the dock out while the wheel is open
            me.colors.open(b, side, None);
            me.evaluate();
        });
        let weak = Rc::downgrade(self);
        self.colors.connect_closed(move || {
            if let Some(me) = weak.upgrade() {
                me.wheel_open.set(false);
                me.evaluate();
            }
        });

        let canvas = self.canvas.clone();
        self.ui.layer_add.connect_clicked(move |_| canvas.add_layer());
        let weak = Rc::downgrade(self);
        self.ui.layers_btn.connect_clicked(move |_| {
            if let Some(me) = weak.upgrade() {
                me.open_layers();
            }
        });
        // Hovering the navigator, layer list, or an individual right-click layer menu keeps
        // the hierarchy open. A short delayed close lets the pointer cross small gaps.
        let hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() { me.layer_hover_enter(); }
        });
        let weak = Rc::downgrade(self);
        hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() { me.layer_hover_leave(); }
        });
        self.ui.layers_btn.add_controller(hover);
        let popover_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        popover_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() { me.layer_hover_enter(); }
        });
        let weak = Rc::downgrade(self);
        popover_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() { me.layer_hover_leave(); }
        });
        self.ui.layers_popover.add_controller(popover_hover);
        // A context menu is intentionally non-modal (otherwise the mouse-button release that
        // opened it can be treated as an outside click). Clicking anywhere else in the layer list
        // dismisses the child menu without dismissing this parent popover. Events in a child
        // context-menu surface do not propagate through this controller.
        let close_child_menus = gtk::GestureClick::new();
        close_child_menus.set_button(0);
        close_child_menus.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        close_child_menus.connect_pressed(move |_, _, _, _| {
            if let Some(me) = weak.upgrade() {
                for row in me.layer_rows.borrow().iter() {
                    if row.menu.is_visible() {
                        row.menu.popdown();
                    }
                }
            }
        });
        self.ui.layers_popover.add_controller(close_child_menus);
        // Right-click opens the layer menu as well, like the click does.
        let right = gtk::GestureClick::new();
        right.set_button(gdk::BUTTON_SECONDARY);
        right.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        right.connect_pressed(move |gesture, _, _, _| {
            gesture.set_state(gtk::EventSequenceState::Claimed);
            if let Some(me) = weak.upgrade() {
                me.open_layers();
            }
        });
        self.ui.layers_btn.add_controller(right);
        let weak = Rc::downgrade(self);
        self.ui.layers_popover.connect_closed(move |_| {
            if let Some(me) = weak.upgrade() {
                // A row's menu left "visible" here would come back with the panel, unplaced
                // (an empty square behind it), until something redrew it: close it with the panel.
                me.close_layer_menus();
                me.layers_open.set(false);
                me.layer_hover_count.set(0);
                me.layer_hover_gen.set(me.layer_hover_gen.get().wrapping_add(1));
                me.canvas.grab_focus();
                me.evaluate();
            }
        });

        let weak = Rc::downgrade(self);
        self.ui.settings_btn.connect_clicked(move |_| {
            if let Some(me) = weak.upgrade() {
                me.close_edits();
                if me.ui.settings_popover.is_visible() {
                    me.ui.settings_popover.popdown();
                } else {
                    me.dismiss_popovers();
                    me.settings_open.set(true);
                    me.ui.settings_popover.set_pointing_to(me.beside_dock(me.ui.settings_btn.upcast_ref()).as_ref());
                    me.ui.settings_popover.popup();
                }
                me.evaluate();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.settings_popover.connect_closed(move |_| {
            if let Some(me) = weak.upgrade() {
                me.settings_open.set(false);
                me.settings_hovered.set(false);
                me.canvas.grab_focus();
                me.evaluate();
            }
        });
        let settings_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        settings_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.settings_hovered.set(true);
            }
        });
        let weak = Rc::downgrade(self);
        settings_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.settings_hovered.set(false);
            }
        });
        self.ui.settings_popover.add_controller(settings_hover);
        // Treat the settings trigger as part of the panel so clicking it toggles the popup
        // instead of the overlay's outside-click handler dismissing it first.
        let settings_anchor_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        settings_anchor_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.settings_btn_hovered.set(true);
            }
        });
        let weak = Rc::downgrade(self);
        settings_anchor_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.settings_btn_hovered.set(false);
            }
        });
        self.ui.settings_btn.add_controller(settings_anchor_hover);
        let weak = Rc::downgrade(self);
        self.ui.performance_title.connect_active_notify(move |s| {
            crate::settings::set_performance_in_title(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.performance_overlay.connect_active_notify(move |s| {
            crate::settings::set_performance_overlay(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.version_title.connect_active_notify(move |s| {
            crate::settings::set_show_version_in_title(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.focus_hover.connect_active_notify(move |s| {
            crate::settings::set_focus_on_hover(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        for (chip, &ratio) in self.ui.window_ratio.iter().zip(crate::settings::WINDOW_RATIOS.iter()) {
            let weak = Rc::downgrade(self);
            chip.connect_toggled(move |b| {
                if b.is_active() {
                    crate::settings::set_window_ratio(ratio);
                    if let Some(me) = weak.upgrade() {
                        me.notify_settings_changed(); // (the window takes the new shape at once)
                    }
                }
            });
        }
        self.ui.paper.connect_changed(crate::settings::set_paper_colour);
        let weak = Rc::downgrade(self);
        self.ui.canvas_size.connect_clicked(move |_| {
            let Some(me) = weak.upgrade() else { return };
            let request = me.canvas_size_request.borrow().clone();
            me.dismiss_popovers(); // (the card is a window of its own: Settings would close anyway)
            if let Some(f) = request {
                f();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.diagnostic_log.connect_active_notify(move |s| {
            crate::settings::set_diagnostic_log(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
    }

    fn notify_settings_changed(&self) {
        if let Some(callback) = self.settings_changed.borrow().as_ref() {
            callback();
        }
    }

    /// Whether an event happened in a popup over the window (the layer navigator, a row's
    /// context menu, the brush editor or a list it opened) rather than in the window itself.
    /// GTK popovers own separate native surfaces, so pointer counters on the main window are not
    /// a reliable way to decide whether an event is an outside click.
    fn is_popup_surface(&self, surface: &gdk::Surface) -> bool {
        self.overlay.native().is_some_and(|window| window.surface().as_ref() != Some(surface))
    }

    /// Close non-modal panels explicitly for clicks outside their native popup surfaces and for
    /// Escape. Layer context menus are non-modal too; clicks in the layer list close the child
    /// menu without closing the parent navigator.
    fn dismiss_popovers(self: &Rc<Self>) -> bool {
        let mut was_open = self.ui.layers_popover.is_visible() || self.ui.settings_popover.is_visible();
        if self.brush_menu.popover().is_visible() {
            was_open = true;
            self.brush_menu.popover().popdown();
        }
        for row in self.layer_rows.borrow().iter() {
            if row.menu.is_visible() {
                was_open = true;
                row.menu.popdown();
            }
        }
        if self.ui.layers_popover.is_visible() {
            self.ui.layers_popover.popdown();
        }
        if self.ui.settings_popover.is_visible() {
            self.ui.settings_popover.popdown();
        }
        self.layers_open.set(false);
        self.settings_open.set(false);
        self.layer_hover_count.set(0);
        self.settings_hovered.set(false);
        self.layer_hover_gen.set(self.layer_hover_gen.get().wrapping_add(1));
        if was_open {
            self.canvas.grab_focus();
            self.evaluate();
        }
        was_open
    }

    /// Show the layer menu (from the layers button, by a click of either kind).
    fn open_layers(self: &Rc<Self>) {
        self.ui.settings_popover.popdown();
        self.settings_open.set(false);
        if !self.ui.layers_popover.is_visible() {
            self.close_layer_menus();
        }
        self.refresh_layers();
        self.layers_open.set(true);
        self.ui.layers_popover.set_pointing_to(self.beside_dock(self.ui.layers_btn.upcast_ref()).as_ref());
        self.ui.layers_popover.popup();
        self.evaluate();
    }

    /// Close every layer row's right-click menu.
    fn close_layer_menus(&self) {
        for row in self.layer_rows.borrow().iter() {
            if row.menu.is_visible() {
                row.menu.popdown();
            }
        }
    }

    fn layer_hover_enter(self: &Rc<Self>) {
        self.layer_hover_count.set(self.layer_hover_count.get().saturating_add(1));
        self.layer_hover_gen.set(self.layer_hover_gen.get().wrapping_add(1));
        if !self.ui.layers_popover.is_visible() {
            self.open_layers();
        }
    }

    fn layer_hover_leave(self: &Rc<Self>) {
        let count = self.layer_hover_count.get().saturating_sub(1);
        self.layer_hover_count.set(count);
        if count > 0 {
            return;
        }
        let generation = self.layer_hover_gen.get().wrapping_add(1);
        self.layer_hover_gen.set(generation);
        let weak = Rc::downgrade(self);
        glib::timeout_add_local_once(Duration::from_millis(POPUP_CLOSE_MS), move || {
            let Some(me) = weak.upgrade() else { return };
            // Entering either widget increments the generation, cancelling this
            // close. This avoids GTK APIs that are not available in all supported
            // gtk4-rs versions (such as Widget::contains_pointer).
            if me.layer_hover_gen.get() != generation {
                return;
            }
            // A non-modal row context menu may briefly have no pointer motion over either
            // surface while GTK transfers the pointer between the row and its popup. Never hide
            // the parent while one of those child menus is still visible.
            if me.layer_rows.borrow().iter().any(|row| row.menu.is_visible()) {
                return;
            }
            me.ui.layers_popover.popdown();
        });
    }

    /// The brush editor closes `POPUP_CLOSE_MS` after the pointer left it and the brush
    /// button, unless it came back meanwhile (`generation` moved on). A button still held (a
    /// slider dragged out of the panel) or the pointer still over a popup postpones it.
    fn close_brush_later(self: &Rc<Self>, generation: u64) {
        let weak = Rc::downgrade(self);
        glib::timeout_add_local_once(Duration::from_millis(POPUP_CLOSE_MS), move || {
            let Some(me) = weak.upgrade() else { return };
            if me.brush_hover_gen.get() != generation || !me.brush_menu.popover().is_visible() {
                return;
            }
            let pointer = me.overlay.display().default_seat().and_then(|seat| seat.pointer());
            let held = pointer.as_ref().is_some_and(|p| {
                p.modifier_state().intersects(gdk::ModifierType::BUTTON1_MASK | gdk::ModifierType::BUTTON3_MASK)
            });
            // Still over a popup (the editor itself, or a list one of its drop-downs opened):
            // the leave was GTK handing the pointer between surfaces.
            let over_popup = pointer.as_ref().and_then(|p| p.surface_at_position().0).is_some_and(|s| me.is_popup_surface(&s));
            if held || over_popup {
                me.close_brush_later(generation);
                return;
            }
            me.brush_menu.popover().popdown();
        });
    }

    /// Where a popover from `anchor` (a widget in the dock) should point so that it opens fully
    /// clear of the dock: a thin rectangle `POPUP_GAP` beyond the dock's inner edge, level with
    /// the anchor, in the anchor's coordinates.
    fn beside_dock(&self, anchor: &gtk::Widget) -> Option<gdk::Rectangle> {
        let dock = self.ui.panel.compute_bounds(anchor)?;
        let x = match self.edge.get() {
            Edge::Right => dock.x() - POPUP_GAP,
            Edge::Left => dock.x() + dock.width() + POPUP_GAP,
        };
        Some(gdk::Rectangle::new(x.round() as i32, 0, 1, anchor.height().max(1)))
    }

    // ---- canvas -> controls ----

    /// Show what the canvas says: the one place the widgets are updated from the model.
    fn sync(self: &Rc<Self>) {
        let p = self.canvas.tool_panel();
        self.syncing.set(true);
        // External model notifications arrive during a native Scale drag too. Writing the model
        // value back here steals the thumb from the pointer (and is especially visible on the
        // logarithmic size control). Let the active pointer interaction finish first.
        if !self.held.get() {
            set_if_moved(&self.ui.size, size_to_t(p.size, p.size_min, p.size_max));
            set_if_moved(&self.ui.opacity, (p.opacity * 100.0).round());
        }
        self.syncing.set(false);

        self.ui.size_label.set_text(&format!("{}", p.size.round() as i64));
        self.ui.opacity_label.set_text(&format!("{}%", (p.opacity * 100.0).round() as i64));
        self.ui.tool.set_label(if p.transform {
            "Transform"
        } else if p.picking {
            "Picker"
        } else if p.lasso {
            "Lasso"
        } else {
            p.tool.label()
        });
        // The sliders always edit the selected drawing tool: with the lasso, picker or transform
        // out they set it up for when it is back (nothing is locked).
        (self.ui.color_redraw)();
        self.colors.sync();
        self.ui.navigator_preview.queue_draw();
        if self.layers_open.get() {
            self.refresh_layers();
        }
    }

    /// Bring the layer list up to date with the canvas model. The model stays authoritative and
    /// the rows never keep their own copy of layer state. Rows are *kept*, one per layer, and
    /// updated in place: tearing the list down and rebuilding it on every change (which is what
    /// this used to do) destroyed the very checkbox being clicked, so clicks were lost.
    fn refresh_layers(self: &Rc<Self>) {
        let mut infos = self.canvas.layers();
        infos.reverse(); // frontmost layer first, as in common painting applications
        let mut rows = self.layer_rows.borrow_mut();

        // Layers that are gone lose their row.
        rows.retain(|r| {
            let alive = infos.iter().any(|i| i.id == r.id);
            if !alive {
                r.menu.popdown();
                r.menu.unparent();
                self.ui.layer_list.remove(&r.row);
            }
            alive
        });
        {
            let mut drag = self.layer_drag.borrow_mut();
            if drag.as_ref().is_some_and(|d| rows.iter().all(|r| r.id != d.id)) {
                *drag = None;
            }
        }
        // New layers get one, already in place.
        for (pos, info) in infos.iter().enumerate() {
            if rows.iter().all(|r| r.id != info.id) {
                let row = self.build_layer_row(info);
                let y = pos as f64 * ROW_PITCH;
                row.y.set(y);
                row.target.set(y);
                self.ui.layer_list.put(&row.row, 0.0, y);
                rows.push(row);
            }
        }
        // Everything else is updated where it stands.
        for (pos, info) in infos.iter().enumerate() {
            let Some(r) = rows.iter().find(|r| r.id == info.id) else { continue };
            r.index.set(info.index);
            let preview_stamp = self.canvas.layer_preview_stamp(info.index).unwrap_or(0);
            if r.preview_stamp.get() != preview_stamp {
                *r.preview_data.borrow_mut() = self
                    .canvas
                    .layer_preview(info.index, PREVIEW_W as u32 * 2, PREVIEW_H as u32 * 2)
                    .and_then(|(iw, ih, rgba)| crate::thumb::texture(iw, ih, &rgba).map(|t| (iw, ih, t)));
                r.preview.set_visible(r.preview_data.borrow().is_some());
                r.preview_stamp.set(preview_stamp);
                r.preview.queue_draw();
            }
            let number = (info.index + 1).to_string();
            if r.number.text().as_str() != number {
                r.number.set_text(&number);
            }
            r.target.set(pos as f64 * ROW_PITCH);
            if r.check.is_active() != info.visible {
                r.check.set_active(info.visible);
            }
            r.check.set_tooltip_text(Some(if info.visible { "Hide layer" } else { "Show layer" }));
            if *r.name.borrow() != info.name {
                r.label.set_text(&info.name);
                // (While it is being typed the field already holds the name: leave it alone, or
                // the cursor would jump.)
                if r.rename_entry.text().trim() != info.name {
                    r.rename_entry.set_text(&info.name);
                }
                *r.name.borrow_mut() = info.name.clone();
            }
            if info.selected {
                r.row.add_css_class("selected");
            } else {
                r.row.remove_css_class("selected");
            }
            r.name_button.set_tooltip_text(Some(if info.selected { "Selected layer" } else { "Select layer" }));
        }
        let height = (infos.len() as f64 * ROW_PITCH - ROW_GAP).max(0.0);
        self.ui.layer_list.set_size_request(ROW_W, height as i32);
        self.ui.layer_hint.set_visible(infos.is_empty());
        drop(rows);
        glide_layers(&self.ui.layer_list, &self.layer_rows, &self.layer_drag, &self.layer_ticking);
    }

    /// The row of one layer: a visibility box, its name (click to select) and a delete button,
    /// with the right-click menu attached. The callbacks look the layer's index up when they
    /// run, so the row stays valid when layers are reordered.
    fn build_layer_row(self: &Rc<Self>, info: &LayerInfo) -> LayerRow {
        let index = Rc::new(Cell::new(info.index));
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 5);
        row.add_css_class("ink-layer-row");
        row.set_size_request(ROW_W, ROW_H as i32);

        let check = gtk::CheckButton::new();
        check.set_active(info.visible);
        check.set_focusable(false);
        check.set_valign(gtk::Align::Center);
        {
            let canvas = self.canvas.clone();
            let index = index.clone();
            check.connect_toggled(move |button| canvas.set_layer_visible(index.get(), button.is_active()));
        }

        let number = gtk::Label::new(Some(&(info.index + 1).to_string()));
        number.set_width_chars(2);
        number.set_xalign(1.0);
        number.set_opacity(0.55);
        number.set_valign(gtk::Align::Center);
        number.set_tooltip_text(Some("Place in the stack (1 = bottom)"));

        // This thumbnail is cropped to the pixels that actually exist in this layer. It does not
        // reserve empty space for the rest of the canvas, so small marks remain easy to recognize.
        // It fills the row's whole inner height (no frame), and an empty layer has none at all
        // (hidden), so an empty row reads as empty at a glance.
        // Drawn by GSK (thumb.rs): the picture is a texture made when the layer changes.
        let preview_data: Rc<RefCell<Option<(u32, u32, gdk::Texture)>>> = Rc::new(RefCell::new(None));
        let preview = crate::thumb::Thumb::new(PREVIEW_W, PREVIEW_H, {
            let data = preview_data.clone();
            move |thumb, snap, w, h| {
                if let Some((iw, ih, texture)) = data.borrow().as_ref() {
                    let scale = (w / *iw as f32).min(h / *ih as f32);
                    let (dw, dh) = (*iw as f32 * scale, *ih as f32 * scale);
                    let rect = graphene::Rect::new((w - dw) * 0.5, (h - dh) * 0.5, dw, dh);
                    crate::thumb::append_checker(snap, &rect, 4, thumb.scale_factor(), thumb.checker_level());
                    crate::thumb::append_picture(snap, texture, &rect);
                }
            }
        });
        preview.set_visible(false);
        preview.set_valign(gtk::Align::Center);

        let name_button = gtk::Button::new();
        let label = gtk::Label::new(Some(&info.name));
        label.set_xalign(0.0);
        label.set_hexpand(true);
        label.set_ellipsize(gtk::pango::EllipsizeMode::End);
        name_button.set_child(Some(&label));
        name_button.add_css_class("layer-name");
        name_button.set_hexpand(true);
        name_button.set_halign(gtk::Align::Fill);
        name_button.set_focusable(false);
        name_button.set_focus_on_click(false);
        {
            let canvas = self.canvas.clone();
            let index = index.clone();
            name_button.connect_clicked(move |_| canvas.select_layer(index.get()));
        }

        let delete = gtk::Button::with_label("×");
        delete.set_focusable(false);
        delete.set_focus_on_click(false);
        delete.add_css_class("layer-delete");
        delete.set_size_request(30, 30);
        delete.set_tooltip_text(Some("Delete layer"));
        {
            let canvas = self.canvas.clone();
            let index = index.clone();
            delete.connect_clicked(move |_| canvas.delete_layer(index.get()));
        }
        row.append(&check);
        row.append(&number);
        row.append(&preview);
        row.append(&name_button);
        row.append(&delete);

        // Right-click operations stay attached to the row.
        let menu = gtk::Popover::new();
        menu.set_parent(&row);
        menu.set_position(gtk::PositionType::Left);
        menu.set_has_arrow(false);
        // This is a child of the layer navigator. Keep it non-modal: a modal popover grabs the
        // pointer, so the release of the right-click that opened it can count as an outside click
        // and immediately dismiss both menus. Outside clicks are handled by the dock/list owners.
        menu.set_autohide(false);
        menu.set_cascade_popdown(false);
        menu.add_css_class("ink-brush");
        let menu_body = gtk::Box::new(gtk::Orientation::Vertical, 6);
        menu_body.add_css_class("ink-layer-menu");
        let duplicate = gtk::Button::with_label("Duplicate layer");
        duplicate.set_focusable(false);
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            duplicate.connect_clicked(move |_| {
                menu.popdown();
                canvas.duplicate_layer(index.get());
            });
        }
        let alpha = gtk::Button::with_label("Use alpha as selection");
        alpha.set_focusable(false);
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            alpha.connect_clicked(move |_| {
                menu.popdown();
                canvas.layer_alpha_to_selection(index.get());
            });
        }
        let invert = gtk::Button::with_label("Invert layer colours");
        invert.set_focusable(false);
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            invert.connect_clicked(move |_| {
                menu.popdown();
                canvas.invert_layer(index.get());
            });
        }
        // Recolour: every pixel takes the current colour at its own opacity. The swatch shows
        // which colour that is (drawn when the menu opens, so it is always the current one).
        let recolor = gtk::Button::new();
        recolor.set_focusable(false);
        recolor.set_tooltip_text(Some("Paint every pixel of the layer in the current colour, keeping its opacity"));
        {
            let content = gtk::Box::new(gtk::Orientation::Horizontal, 8);
            content.set_halign(gtk::Align::Center);
            let swatch = gtk::DrawingArea::new();
            swatch.set_content_width(14);
            swatch.set_content_height(14);
            swatch.set_valign(gtk::Align::Center);
            let canvas = self.canvas.clone();
            swatch.set_draw_func(move |_, cr, w, h| {
                let (r, g, b) = canvas.tool_panel().color;
                let (w, h) = (w as f64, h as f64);
                let radius = 3.0;
                cr.new_sub_path();
                cr.arc(w - radius - 0.5, radius + 0.5, radius, -std::f64::consts::FRAC_PI_2, 0.0);
                cr.arc(w - radius - 0.5, h - radius - 0.5, radius, 0.0, std::f64::consts::FRAC_PI_2);
                cr.arc(radius + 0.5, h - radius - 0.5, radius, std::f64::consts::FRAC_PI_2, std::f64::consts::PI);
                cr.arc(radius + 0.5, radius + 0.5, radius, std::f64::consts::PI, 1.5 * std::f64::consts::PI);
                cr.close_path();
                cr.set_source_rgb(r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
                let _ = cr.fill_preserve();
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.35);
                cr.set_line_width(1.0);
                let _ = cr.stroke();
            });
            {
                let swatch = swatch.clone();
                menu.connect_show(move |_| swatch.queue_draw());
            }
            let text = gtk::Label::new(Some("Recolour with current colour"));
            text.set_xalign(0.0);
            content.append(&swatch);
            content.append(&text);
            recolor.set_child(Some(&content));
        }
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            recolor.connect_clicked(move |_| {
                menu.popdown();
                canvas.recolor_layer(index.get());
            });
        }
        // Merge: this layer into the one below, or it and every layer below it into one.
        let merge_row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        merge_row.set_homogeneous(true);
        for (label, tip, all) in [
            ("Merge down", "Combine this layer with the one below it", false),
            ("Merge all down", "Combine this layer and every layer below it into one", true),
        ] {
            let button = gtk::Button::with_label(label);
            button.set_focusable(false);
            button.set_tooltip_text(Some(tip));
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            button.connect_clicked(move |_| {
                menu.popdown();
                canvas.merge_layer_down(index.get(), all);
            });
            merge_row.append(&button);
        }
        // The name is changed as it is typed: no button to press.
        let rename_entry = gtk::Entry::new();
        rename_entry.set_placeholder_text(Some("Layer name"));
        rename_entry.set_max_length(48); // (the longest name a layer can have)
        rename_entry.set_text(&info.name);
        {
            let (canvas, index) = (self.canvas.clone(), index.clone());
            rename_entry.connect_changed(move |entry| {
                // (An empty name is ignored, so the layer keeps its last one until something is typed.)
                canvas.rename_layer(index.get(), entry.text().as_str());
            });
        }
        {
            let menu = menu.clone();
            rename_entry.connect_activate(move |_| menu.popdown());
        }
        // "Effects": straight to the effect bar (see effects_ui), on the effect last used (Blur
        // at first), with the settings it was last applied with this session; the bar's name button
        // swaps it for any other effect. No second menu page to go through.
        let effects_open = gtk::Button::with_label("Effects");
        effects_open.set_focusable(false);
        effects_open.set_tooltip_text(Some("Blur, dithering, pixel sorting and more"));
        {
            let (canvas, menu, row, layer_id) = (self.canvas.clone(), menu.clone(), row.clone(), info.id);
            effects_open.connect_clicked(move |_| {
                menu.popdown();
                crate::effects_ui::open_last(&row, &canvas, layer_id);
            });
        }

        menu_body.append(&duplicate);
        menu_body.append(&merge_row);
        menu_body.append(&alpha);
        menu_body.append(&invert);
        menu_body.append(&recolor);
        menu_body.append(&effects_open);
        menu_body.append(&rename_entry);
        menu.set_child(Some(&menu_body));
        let menu_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        menu_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_enter();
            }
        });
        let weak = Rc::downgrade(self);
        menu_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_leave();
            }
        });
        menu.add_controller(menu_hover);
        let weak = Rc::downgrade(self);
        menu.connect_closed(move |_| {
            if let Some(me) = weak.upgrade() {
                if me.layer_hover_count.get() == 0 {
                    // The menu no longer protects the parent; resume the normal hover timeout.
                    me.layer_hover_leave();
                }
            }
        });
        // When the context menu closes under the pointer, it is now effectively over this row.
        // Tracking the row too cancels the pending close even on GTK versions that do not emit
        // a fresh enter on the parent popover after its child popup disappears.
        let row_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        row_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_enter();
            }
        });
        let weak = Rc::downgrade(self);
        row_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_leave();
            }
        });
        row.add_controller(row_hover);
        let right = gtk::GestureClick::new();
        right.set_button(gdk::BUTTON_SECONDARY);
        right.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let (menu, weak) = (menu.clone(), Rc::downgrade(self));
            right.connect_pressed(move |gesture, _, x, y| {
                gesture.set_state(gtk::EventSequenceState::Claimed);
                if let Some(me) = weak.upgrade() {
                    // The click itself is a reason to keep the layer navigator alive. This also
                    // invalidates a delayed hover-close queued during a GTK surface transition.
                    me.layer_hover_count.set(me.layer_hover_count.get().max(1));
                    me.layer_hover_gen.set(me.layer_hover_gen.get().wrapping_add(1));
                }
                let point = gdk::Rectangle::new(x.round() as i32, y.round() as i32, 1, 1);
                menu.set_pointing_to(Some(&point));
                menu.popup();
            });
        }
        row.add_controller(right);

        LayerRow {
            id: info.id,
            row,
            check,
            delete,
            label,
            number,
            preview,
            preview_data,
            preview_stamp: Cell::new(0),
            name_button,
            rename_entry,
            menu,
            index,
            y: Cell::new(0.0),
            target: Cell::new(0.0),
            name: RefCell::new(info.name.clone()),
        }
    }

    /// Dragging layers: a row follows the pointer exactly and the others glide out of its way,
    /// reordering the stack live as it passes them (not a file-style drag and drop that only
    /// acts on release). One gesture on the whole list, in the capture phase, so the row under
    /// the pointer keeps its own controls: only once the pointer has moved a few pixels does
    /// the drag claim the touch and cancel the click.
    fn connect_layer_drag(self: &Rc<Self>) {
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        drag.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        drag.connect_drag_begin(move |_, x, y| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_begin(x, y);
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_update(move |gesture, _, dy| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_update(gesture, dy);
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_end(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_end();
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_cancel(move |_, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_end();
            }
        });
        self.ui.layer_list.add_controller(drag);
    }

    /// The pointer went down on the list: remember which row, and select it right away (on
    /// press, not on release, so choosing a layer feels instant).
    fn layer_drag_begin(&self, x: f64, y: f64) {
        let hit = {
            let rows = self.layer_rows.borrow();
            rows.iter()
                .find(|r| y >= r.y.get() && y < r.y.get() + ROW_H)
                .map(|r| (r.id, r.y.get(), r.index.get(), r.check.clone(), r.delete.clone()))
        };
        let Some((id, row_y, index, check, delete)) = hit else {
            *self.layer_drag.borrow_mut() = None;
            return;
        };
        // The checkbox and the delete button do their own thing and never start a drag.
        let on_control = self.ui.layer_list.pick(x, y, gtk::PickFlags::DEFAULT).is_some_and(|w| {
            let (c, d) = (check.upcast_ref::<gtk::Widget>(), delete.upcast_ref::<gtk::Widget>());
            w == *c || w.is_ancestor(c) || w == *d || w.is_ancestor(d)
        });
        if on_control {
            *self.layer_drag.borrow_mut() = None;
            return;
        }
        *self.layer_drag.borrow_mut() = Some(LayerDrag { id, grab: y - row_y, start: y, moving: false });
        self.canvas.select_layer(index);
    }

    fn layer_drag_update(&self, gesture: &gtk::GestureDrag, dy: f64) {
        let (id, grab, start, moving) = match self.layer_drag.borrow().as_ref() {
            Some(d) => (d.id, d.grab, d.start, d.moving),
            None => return,
        };
        if !moving {
            if dy.abs() < DRAG_SLOP {
                return; // still a click
            }
            gesture.set_state(gtk::EventSequenceState::Claimed); // the buttons under it get no click
            if let Some(d) = self.layer_drag.borrow_mut().as_mut() {
                d.moving = true;
            }
            {
                // Lift the row above the others: it is drawn last.
                let rows = self.layer_rows.borrow();
                if let Some(r) = rows.iter().find(|r| r.id == id) {
                    r.row.add_css_class("dragging");
                    self.ui.layer_list.remove(&r.row);
                    self.ui.layer_list.put(&r.row, 0.0, r.y.get());
                }
            }
            glide_layers(&self.ui.layer_list, &self.layer_rows, &self.layer_drag, &self.layer_ticking);
        }
        let (index, count) = {
            let rows = self.layer_rows.borrow();
            let Some(r) = rows.iter().find(|r| r.id == id) else { return };
            let top = (rows.len().saturating_sub(1)) as f64 * ROW_PITCH;
            let y = (start + dy - grab).clamp(0.0, top);
            r.y.set(y);
            self.ui.layer_list.move_(&r.row, 0.0, y);
            (r.index.get(), rows.len())
        };
        // Which place is the row over now? (The list is front-to-back, the model back-to-front.)
        let y = {
            let rows = self.layer_rows.borrow();
            rows.iter().find(|r| r.id == id).map_or(0.0, |r| r.y.get())
        };
        let slot = (((y + ROW_H * 0.5) / ROW_PITCH).floor().max(0.0) as usize).min(count - 1);
        let wanted = count - 1 - slot;
        if wanted != index {
            self.canvas.move_layer(index, wanted); // the model changes; `refresh_layers` re-targets the rest
        }
    }

    fn layer_drag_end(&self) {
        let Some(d) = self.layer_drag.borrow_mut().take() else { return };
        if !d.moving {
            return;
        }
        if let Some(r) = self.layer_rows.borrow().iter().find(|r| r.id == d.id) {
            r.row.remove_css_class("dragging");
        }
        // Let go: the row glides from where the pointer left it into its place.
        glide_layers(&self.ui.layer_list, &self.layer_rows, &self.layer_drag, &self.layer_ticking);
    }

    // ---- coming and going ----

    fn connect_pointer(self: &Rc<Self>) {
        // Where the pointer is (mouse, or a pen hovering). Capture phase: the dock sees every
        // motion over the window, whatever widget it is over, without taking anything from it.
        let motion = gtk::EventControllerMotion::new();
        motion.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        motion.connect_enter(move |c, x, y| {
            if let Some(me) = weak.upgrade() {
                if me.accept_pointer(c) {
                    me.moved(x, y);
                }
            }
        });
        let weak = Rc::downgrade(self);
        motion.connect_motion(move |c, x, y| {
            if let Some(me) = weak.upgrade() {
                if me.accept_pointer(c) {
                    me.moved(x, y);
                }
            }
        });
        let weak = Rc::downgrade(self);
        motion.connect_leave(move |c| {
            // Moving onto the dock is also a "leave" for the overlay's own area in some
            // GTK versions: only believe it when the pointer is really gone.
            if c.contains_pointer() {
                return;
            }
            if let Some(me) = weak.upgrade() {
                if !me.accept_pointer(c) {
                    return; // a mouse leaving while the pen is in use says nothing about the pen
                }
                me.pointer.set(None);
                me.evaluate();
            }
        });
        self.overlay.add_controller(motion);

        // Buttons and the pen. Only observed (always `Proceed`): a slider drag is not disturbed.
        let legacy = gtk::EventControllerLegacy::new();
        legacy.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        legacy.connect_event(move |_, ev| {
            use gdk::EventType as E;
            let Some(me) = weak.upgrade() else { return glib::Propagation::Proceed };
            // Which end of the pen is near: over the dock the canvas never hears of it, but the
            // sliders must edit the eraser while the eraser end is the one in use.
            if matches!(ev.event_type(), E::MotionNotify | E::EnterNotify | E::ProximityIn | E::ButtonPress) {
                if let Some(tool) = ev.device_tool() {
                    me.canvas.set_pen_eraser(tool.tool_type() == gdk::DeviceToolType::Eraser);
                }
            }
            match ev.event_type() {
                E::ButtonPress | E::TouchBegin => {
                    let on_panel = me.pointer.get().is_some_and(|p| me.over_panel(p));
                    // Hover counters are only hints for delayed hover-closing. GTK can miss
                    // a leave event during initial map / native-surface transitions, leaving
                    // layer_hover_count stale until the next focus change. Never let that stale
                    // counter veto an outside click: native popover surfaces are checked below,
                    // while the actual settings trigger keeps its own click-toggle behavior.
                    // The colour wheel (open on the pen, or on a colour in Settings) is not
                    // "outside" either: picking a colour must not close the panel it is for.
                    let on_popup = me.settings_hovered.get()
                        || me.settings_btn_hovered.get()
                        || me.colors.contains_event(ev);
                    // Popovers are separate GDK surfaces. Do not interpret events originating
                    // inside the layer navigator or one of its child context menus as outside
                    // clicks, even if a motion leave/enter pair was missed by the window surface.
                    let on_layer_surface = ev.surface().as_ref()
                        .is_some_and(|surface| me.is_popup_surface(surface));
                    // Dismiss when the press is outside the actual popup surfaces, including
                    // clicks on other dock controls. The trigger is tracked separately so clicking
                    // Settings itself remains a proper toggle.
                    if !on_popup && !on_layer_surface {
                        me.dismiss_popovers();
                    }
                    if on_panel {
                        me.held.set(true);
                        me.cancel_timer();
                        // A drag starts at the dock's current position. Do not keep sliding the
                        // panel underneath the pointer while GTK owns the pointer grab.
                        me.set_target(me.anim.get());
                    } else if !on_popup && me.editing.get() {
                        me.canvas.grab_focus(); // a click elsewhere applies the typed value
                    }
                }
                E::ButtonRelease | E::TouchEnd | E::TouchCancel => {
                    if me.held.replace(false) {
                        // Let GtkRange finish its release handling before reconciling the model.
                        // The model stayed authoritative while the pointer owned the slider.
                        let weak = Rc::downgrade(&me);
                        glib::idle_add_local_once(move || {
                            if let Some(me) = weak.upgrade() {
                                me.sync();
                                me.evaluate();
                            }
                        });
                    }
                }
                // A pen lifted out of the tablet's range sends no more motion: it is gone.
                E::ProximityOut => {
                    me.canvas.set_pen_eraser(false);
                    me.pointer.set(None);
                    me.evaluate();
                }
                _ => {}
            }
            glib::Propagation::Proceed
        });
        self.overlay.add_controller(legacy);
    }

    /// Should the event the motion controller is handling move the dock's idea of the pointer?
    /// A pen always does. A mouse (or touchpad) does not while a pen was in use a moment ago:
    /// the mouse may be parked by the dock's edge while the pen hovers on the other side, and its
    /// jitter, or the synthetic enter it gets when the window comes back, would slide the dock
    /// out under the pen and make the cursor flicker between the dock's and the canvas's. The
    /// same rule as the canvas's (see `PEN_PRIORITY_US` there).
    fn accept_pointer(&self, c: &gtk::EventControllerMotion) -> bool {
        let now = glib::monotonic_time();
        let pen = c.current_event().is_some_and(|ev| ev.device_tool().is_some());
        if pen {
            self.pen_seen.set(now);
            return true;
        }
        if self.held.get() {
            return true; // a slider in the mouse's hand follows the mouse
        }
        let seen = self.pen_seen.get();
        seen == 0 || now - seen >= PEN_PRIORITY_US
    }

    fn forget_pointer(self: &Rc<Self>) {
        self.pointer.set(None);
        self.pen_seen.set(0);
        self.out.set(false);
        self.cancel_timer();
        self.evaluate();
    }

    fn moved(self: &Rc<Self>, x: f64, y: f64) {
        self.pointer.set(Some((x, y)));
        // Over the dock the canvas hears nothing: keep its (hidden) brush cursor in step.
        if let Some(p) = self.overlay.compute_point(&self.canvas, &gtk::graphene::Point::new(x as f32, y as f32)) {
            self.canvas.track_hidden_pointer(p.x() as f64, p.y() as f64);
        }
        self.evaluate();
    }

    /// The dock's rectangle when fully out (x, y, w, h), in overlay coordinates.
    fn full_box(&self) -> (f64, f64, f64, f64) {
        let (nat_w, natural_h) = self.dims.get();
        dock_rect(self.edge.get(), self.overlay.width() as f64, self.overlay.height() as f64, nat_w, natural_h)
    }

    /// Is `p` over the part of the dock that is on screen right now?
    fn over_panel(&self, (px, py): (f64, f64)) -> bool {
        let a = self.anim.get();
        if a <= MIN_SHOW {
            return false;
        }
        let (x, y, w, h) = self.full_box();
        let away = (1.0 - a) * (w + MARGIN);
        let x = match self.edge.get() {
            Edge::Right => x + away,
            Edge::Left => x - away,
        };
        px >= x && px <= x + w && py >= y && py <= y + h
    }

    /// Is `p` within `pad` pixels of the fully-out dock?
    fn near_dock(&self, (px, py): (f64, f64), pad: f64) -> bool {
        let (x, y, w, h) = self.full_box();
        px >= x - pad && px <= x + w + pad && py >= y - pad && py <= y + h + pad
    }

    /// How far out the dock should be, from where the pointer is.
    fn want(&self) -> f64 {
        if self.held.get()
            || self.wheel_open.get()
            || self.layers_open.get()
            || self.settings_open.get()
            || self.editing.get()
            || self.brush_open.get()
        {
            return 1.0; // a slider is in hand, or the wheel hangs on the dock: never pull it away
        }
        let Some(p) = self.pointer.get() else { return 0.0 };
        if self.canvas.is_busy() {
            return 0.0; // drawing, panning or lassoing: keep out of the way
        }
        if self.over_panel(p) || (self.out.get() && self.near_dock(p, KEEP_PAD)) {
            return 1.0;
        }
        let (_, y, _, h) = self.full_box();
        if p.1 < y - BAND_PAD || p.1 > y + h + BAND_PAD {
            return 0.0;
        }
        let w = self.overlay.width() as f64;
        approach(match self.edge.get() {
            Edge::Right => w - p.0,
            Edge::Left => p.0,
        })
    }

    fn evaluate(self: &Rc<Self>) {
        if self.held.get() {
            self.cancel_timer();
            self.set_target(self.anim.get());
            return;
        }
        let want = self.want();
        if want >= 1.0 {
            self.cancel_timer();
            self.out.set(true);
            self.set_target(1.0);
        } else if self.out.get() {
            self.arm_leave(); // leaving a fully open dock: wait a moment, it may be a slip
        } else {
            self.cancel_timer();
            self.set_target(want); // a peek follows the pointer without delay
        }
    }

    fn arm_leave(self: &Rc<Self>) {
        if self.timer.borrow().is_some() {
            return;
        }
        let weak = Rc::downgrade(self);
        let id = glib::timeout_add_local_once(Duration::from_millis(HIDE_DELAY_MS), move || {
            if let Some(me) = weak.upgrade() {
                me.timer.borrow_mut().take(); // this timer is over; nothing left to cancel
                me.out.set(false);
                me.evaluate();
            }
        });
        *self.timer.borrow_mut() = Some(id);
    }

    fn cancel_timer(&self) {
        let pending = self.timer.borrow_mut().take();
        if let Some(id) = pending {
            id.remove();
        }
    }

    fn set_target(self: &Rc<Self>, t: f64) {
        self.target.set(t);
        if (self.anim.get() - t).abs() > 1e-3 {
            self.start_anim();
        }
    }

    /// Ease `anim` towards `target`, one step per frame, and stop when it gets there.
    fn start_anim(self: &Rc<Self>) {
        if self.ticking.replace(true) {
            return;
        }
        let weak = Rc::downgrade(self);
        let last: Cell<Option<i64>> = Cell::new(None);
        let _ = self.overlay.add_tick_callback(move |_, clock| {
            let Some(me) = weak.upgrade() else { return glib::ControlFlow::Break };
            let now = clock.frame_time();
            let dt = last.replace(Some(now)).map_or(0.016, |prev| ((now - prev) as f64 / 1e6).clamp(0.0, 0.1));
            let (a, t) = (me.anim.get(), me.target.get());
            let rate = if t > a { RATE_IN } else { RATE_OUT };
            let mut next = a + (t - a) * (1.0 - (-rate * dt).exp());
            if (t - next).abs() < 0.004 {
                next = t;
            }
            me.anim.set(next);
            me.apply_anim();
            if next == t {
                me.ticking.set(false);
                glib::ControlFlow::Break
            } else {
                glib::ControlFlow::Continue
            }
        });
    }

    /// Click the number to type a new one. Enter, or clicking anywhere else, applies it when it
    /// is a number (math works; a leading `*`, `/` or `+` works on the current value; the result
    /// is clamped to what the control allows). Esc keeps the old value. Not a number: the field
    /// turns red and waits.
    ///
    /// Made so that it cannot get stuck: the field opens when the click is *over* (a press can be
    /// followed by a focus change from the click itself), asks for the keyboard again once if it
    /// did not get it and closes by itself if it still has not got it after a moment, and any
    /// slider press or move closes it.
    fn wire_edit(
        self: &Rc<Self>,
        stack: &gtk::Stack,
        label: &gtk::Label,
        entry: &gtk::Entry,
        current: fn(&Inner) -> f64,
        apply: fn(&Inner, f64),
    ) {
        // The field has really had the keyboard since it opened.
        let armed = Rc::new(Cell::new(false));

        let click = gtk::GestureClick::new();
        click.set_button(gdk::BUTTON_PRIMARY);
        {
            let (weak, stack, label, entry, armed) =
                (Rc::downgrade(self), stack.clone(), label.clone(), entry.clone(), armed.clone());
            click.connect_released(move |_, _, _, _| {
                let Some(me) = weak.upgrade() else { return };
                if me.editing.get() {
                    me.canvas.grab_focus(); // the field that is open applies what was typed
                    me.close_edits();
                }
                let generation = me.edit_gen.get() + 1;
                me.edit_gen.set(generation);
                me.editing.set(true);
                armed.set(false);
                entry.remove_css_class("error");
                entry.set_text(label.text().trim_end_matches('%'));
                stack.set_visible_child_name("entry");
                entry.grab_focus();
                entry.select_region(0, -1);
                me.evaluate();
                // The focus may not have landed yet: ask again once the click is over...
                {
                    let (weak, entry, armed) = (weak.clone(), entry.clone(), armed.clone());
                    glib::idle_add_local_once(move || {
                        let Some(me) = weak.upgrade() else { return };
                        if me.edit_gen.get() == generation && me.editing.get() && !armed.get() {
                            entry.grab_focus();
                            entry.select_region(0, -1);
                        }
                    });
                }
                // ...and if it never does, do not leave a dead field in the dock.
                let weak = weak.clone();
                let armed = armed.clone();
                glib::timeout_add_local_once(Duration::from_millis(700), move || {
                    let Some(me) = weak.upgrade() else { return };
                    if me.edit_gen.get() == generation && me.editing.get() && !armed.get() {
                        me.close_edits();
                    }
                });
            });
        }
        label.add_controller(click);

        // The typed text as a value: false if it is not a number.
        fn take(
            me: &Rc<Inner>,
            e: &gtk::Entry,
            current: fn(&Inner) -> f64,
            apply: fn(&Inner, f64),
        ) -> bool {
            let text = e.text();
            let text = text.trim().trim_end_matches('%').trim();
            match calc::eval_from(text, current(me)).filter(|v| v.is_finite()) {
                Some(v) => {
                    apply(me, v);
                    me.sync(); // shows the value that was really set (it may have been clamped)
                    true
                }
                None => false,
            }
        }

        {
            let weak = Rc::downgrade(self);
            entry.connect_activate(move |e| {
                let Some(me) = weak.upgrade() else { return };
                if take(&me, e, current, apply) {
                    me.close_edits();
                } else {
                    e.add_css_class("error"); // not a number: stay, and say so
                }
            });
        }
        entry.connect_changed(|e| e.remove_css_class("error"));

        let keys = gtk::EventControllerKey::new();
        keys.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let weak = Rc::downgrade(self);
            keys.connect_key_pressed(move |_, key, _, _| {
                if key == gdk::Key::Escape {
                    if let Some(me) = weak.upgrade() {
                        me.close_edits(); // (the old value stays)
                    }
                    glib::Propagation::Stop
                } else {
                    glib::Propagation::Proceed
                }
            });
        }
        entry.add_controller(keys);

        // Clicking elsewhere keeps what was typed, if it is a number.
        let focus = gtk::EventControllerFocus::new();
        {
            let armed = armed.clone();
            focus.connect_enter(move |_| armed.set(true));
        }
        {
            let (weak, entry) = (Rc::downgrade(self), entry.clone());
            focus.connect_leave(move |_| {
                let Some(me) = weak.upgrade() else { return };
                if me.editing.get() && armed.get() {
                    take(&me, &entry, current, apply);
                    me.close_edits();
                }
            });
        }
        entry.add_controller(focus);
    }

    /// Close whichever number field is open (without applying it) and give the keyboard back to
    /// the canvas. Safe to call at any time, any number of times.
    fn close_edits(self: &Rc<Self>) {
        if !self.editing.replace(false) {
            return;
        }
        self.ui.size_stack.set_visible_child_name("label");
        self.ui.opacity_stack.set_visible_child_name("label");
        self.canvas.grab_focus();
        self.evaluate();
    }

    /// Put the panel where `anim` says: drawn (and fading in) when enough of it shows, else not at all.
    fn apply_anim(&self) {
        let a = self.anim.get();
        let show = a > MIN_SHOW;
        if self.ui.panel.is_visible() != show {
            self.ui.panel.set_visible(show);
        }
        self.ui.panel.set_opacity(a.clamp(0.0, 1.0).sqrt());
        self.overlay.queue_allocate();
    }
}

/// Layer rows are placed by hand: this is their size and spacing.
const ROW_H: f64 = 44.0;
const ROW_GAP: f64 = 5.0;
const ROW_PITCH: f64 = ROW_H + ROW_GAP;
const ROW_W: i32 = 248;
/// A layer row's thumbnail: as tall as the row inside its 3px padding.
const PREVIEW_W: i32 = 56;
const PREVIEW_H: i32 = ROW_H as i32 - 6;
/// How much room the dock takes up beside the canvas (its width, its padding and its gap to the
/// window's edge): other bars over the canvas stop this far from the window's sides.
pub const DOCK_RESERVE: i32 = ROW_W + 56;
/// How far (px) the pointer must move before a press on a row becomes a drag.
const DRAG_SLOP: f64 = 5.0;

/// One layer's row in the list.
struct LayerRow {
    id: u64,
    row: gtk::Box,
    check: gtk::CheckButton,
    delete: gtk::Button,
    label: gtk::Label,
    /// The layer's place in the stack: 1 at the bottom, counting up to the top.
    number: gtk::Label,
    preview: crate::thumb::Thumb,
    preview_data: Rc<RefCell<Option<(u32, u32, gdk::Texture)>>>,
    preview_stamp: Cell<u64>,
    name_button: gtk::Button,
    rename_entry: gtk::Entry,
    menu: gtk::Popover,
    /// The layer's index in the canvas' bottom-to-top order, kept current by `refresh_layers`.
    index: Rc<Cell<usize>>,
    /// Where the row is drawn (top edge, px) and where it is gliding to.
    y: Cell<f64>,
    target: Cell<f64>,
    /// The name the row shows.
    name: RefCell<String>,
}

/// A row held by the pointer.
struct LayerDrag {
    id: u64,
    /// Pointer y minus the row's top edge when it was picked up.
    grab: f64,
    /// Pointer y when the button went down.
    start: f64,
    /// Has the pointer moved far enough for this to be a drag rather than a click?
    moving: bool,
}

/// Ease every row (except the one in the pointer's hand) towards its place. Runs on the frame
/// clock and stops by itself when everything has arrived.
fn glide_layers(
    list: &gtk::Fixed,
    rows: &Rc<RefCell<Vec<LayerRow>>>,
    drag: &Rc<RefCell<Option<LayerDrag>>>,
    ticking: &Rc<Cell<bool>>,
) {
    if ticking.replace(true) {
        return;
    }
    let (rows, drag, ticking) = (rows.clone(), drag.clone(), ticking.clone());
    let last = Cell::new(0i64);
    list.add_tick_callback(move |list, clock| {
        let now = clock.frame_time();
        let dt = if last.get() == 0 { 1.0 / 60.0 } else { ((now - last.get()) as f64 / 1e6).clamp(0.0, 0.1) };
        last.set(now);
        let held = drag.borrow().as_ref().filter(|d| d.moving).map(|d| d.id);
        let k = 1.0 - (-dt * 26.0).exp(); // frame-rate independent easing
        let mut settled = true;
        for r in rows.borrow().iter() {
            if Some(r.id) == held {
                continue;
            }
            let (y, target) = (r.y.get(), r.target.get());
            if (target - y).abs() < 0.5 {
                if y != target {
                    r.y.set(target);
                    list.move_(&r.row, 0.0, target);
                }
                continue;
            }
            let next = y + (target - y) * k;
            r.y.set(next);
            list.move_(&r.row, 0.0, next);
            settled = false;
        }
        if settled && held.is_none() {
            ticking.set(false);
            glib::ControlFlow::Break
        } else {
            glib::ControlFlow::Continue
        }
    });
}

/// Move a slider only if it is really somewhere else (a slider being dragged is left alone).
fn set_if_moved(scale: &gtk::Scale, v: f64) {
    if (scale.value() - v).abs() > 1e-6 {
        scale.set_value(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approach_grows_smoothly_towards_the_edge() {
        assert_eq!(approach(APPROACH_W + 1.0), 0.0);
        assert_eq!(approach(FULL_W), 1.0);
        assert_eq!(approach(0.0), 1.0);
        // Never decreases as the pointer gets closer, and peeks without opening just before FULL_W.
        let mut last = 0.0;
        let mut d = APPROACH_W;
        while d > FULL_W {
            let a = approach(d);
            assert!(a >= last - 1e-12 && a <= PEEK_MAX + 1e-12, "{d}: {a}");
            last = a;
            d -= 0.5;
        }
        assert!(approach(FULL_W + 0.01) > 0.5 * PEEK_MAX);
        // Easy to trigger: it already shows something well before the edge.
        assert!(approach(120.0) > 0.05);
    }

    #[test]
    fn size_slider_roundtrips_and_hits_both_ends() {
        let (lo, hi) = (1.0, 2252.8);
        assert!((t_to_size(0.0, lo, hi) - lo).abs() < 1e-9);
        assert!((t_to_size(1.0, lo, hi) - hi).abs() < 1e-6);
        for px in [1.0, 2.0, 8.0, 64.0, 500.0, 2252.8] {
            let t = size_to_t(px, lo, hi);
            assert!((t_to_size(t, lo, hi) - px).abs() < 1e-6 * px, "{px}");
        }
        // Logarithmic: the middle of the slider is the geometric middle of the range.
        assert!((t_to_size(0.5, lo, hi) - (lo * hi).sqrt()).abs() < 1e-6);
        // Degenerate ranges don't blow up.
        assert_eq!(size_to_t(5.0, 3.0, 3.0), 0.0);
    }

    /// Whatever the window size, the dock stays inside it, keeps its distance from the top and
    /// bottom edges whenever there is room, is centred, and never grows past its maximum.
    #[test]
    fn dock_always_fits_the_window() {
        for edge in [Edge::Left, Edge::Right] {
            for w in [300.0, 800.0, 1280.0, 3840.0] {
                for h in [260.0, 400.0, 600.0, 800.0, 1080.0, 2160.0] {
                    let (x, y, dw, dh) = dock_rect(edge, w, h, 68.0, 220.0);
                    assert!(x >= 0.0 && x + dw <= w, "{edge:?} {w}x{h}: x");
                    assert!(dh <= MAX_H.max(220.0));
                    assert!(y + dh <= h + 0.5, "{edge:?} {w}x{h}: dock height escapes window");
                    if h >= 2.0 * MIN_GAP + 220.0 {
                        assert!(y >= MIN_GAP && y + dh <= h - MIN_GAP, "{edge:?} {w}x{h}: gap y={y} dh={dh}");
                        assert!((y - (h - y - dh)).abs() <= 1.0, "{edge:?} {w}x{h}: centred");
                    }
                    assert!(y >= 0.0);
                }
            }
        }
        // Right edge: its far side is MARGIN from the window edge; left edge: its near side.
        let (x, _, dw, _) = dock_rect(Edge::Right, 1000.0, 800.0, 68.0, 220.0);
        assert_eq!(x + dw, 1000.0 - MARGIN);
        assert_eq!(dock_rect(Edge::Left, 1000.0, 800.0, 68.0, 220.0).0, MARGIN);
        // While it slides in (narrower), the far side stays put.
        let (x2, _, dw2, _) = dock_rect(Edge::Right, 1000.0, 800.0, 20.0, 220.0);
        assert_eq!(x2 + dw2, 1000.0 - MARGIN);
        // If natural content is taller than the preferred safe area, borrow the edge gap
        // rather than clipping the sliders/buttons while the whole dock still fits.
        let (_, y_tall, _, h_tall) = dock_rect(Edge::Right, 1000.0, 600.0, 84.0, 560.0);
        assert_eq!(h_tall, 560.0);
        assert_eq!(y_tall, 20.0);
        let (_, _, _, capped) = dock_rect(Edge::Right, 1000.0, 900.0, 84.0, MAX_H + 40.0);
        assert_eq!(capped, MAX_H + 40.0);
        // Regression: a 633px GTK minimum must not be squeezed into the old 620px cap.
        let (_, y_minimum, _, minimum_fit) = dock_rect(Edge::Right, 1280.0, 800.0, 104.0, 633.0);
        assert_eq!(minimum_fit, 633.0);
        assert!(y_minimum >= 0.0 && y_minimum + minimum_fit <= 800.0);
    }
}
