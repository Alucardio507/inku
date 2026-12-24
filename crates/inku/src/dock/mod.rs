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
use inku_core::calc;
use crate::canvas::InkCanvas;
use crate::color::{self, ColorPopover};
use inku_doc::LayerInfo;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, graphene, gsk, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Duration;

mod layout;
mod panel;
mod layers;
mod debug;
mod sound;
mod bench;
mod tuning;

use self::{layers::*, layout::*, panel::*};
pub(crate) use self::layers::DOCK_RESERVE;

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

const CSS: &str = include_str!("dock.css");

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
    report_request: RefCell<Option<Rc<dyn Fn()>>>,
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
    /// Moves on at every enter or leave of the brush editor or the brush button, so a pending
    /// close can tell the pointer came back (`close_brush_later`).
    brush_hover_gen: Cell<u64>,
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
    report: gtk::Button,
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
            report_request: RefCell::new(None),
            layer_rows: Rc::new(RefCell::new(Vec::new())),
            layer_drag: Rc::new(RefCell::new(None)),
            layer_ticking: Rc::new(Cell::new(false)),
            editing: Cell::new(false),
            edit_gen: Cell::new(0),
            brush_menu,
            brush_open: Cell::new(false),
            brush_hover_gen: Cell::new(0),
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

    /// Settings > Report a problem: `f` shows the card.
    pub fn connect_report_request(&self, f: impl Fn() + 'static) {
        *self.inner.report_request.borrow_mut() = Some(Rc::new(f));
    }

    /// Settings > New canvas size: `f` shows the size card (it lives with the app's dialogs).
    pub fn connect_canvas_size_request(&self, f: impl Fn() + 'static) {
        *self.inner.canvas_size_request.borrow_mut() = Some(Rc::new(f));
    }

    /// A setting changed elsewhere (the size card): show it.
    pub fn sync_settings(&self) {
        let (w, h) = crate::settings::canvas_size();
        self.inner.ui.canvas_size_label.set_text(&format!("{w} × {h} px"));
        self.inner.ui.paper.set_colour(crate::settings::paper_colour());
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

impl Inner {
}
