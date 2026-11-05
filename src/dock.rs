//! The tool dock: a small panel at one edge of the window that stays out of sight until the
//! pointer or pen goes near it. Top to bottom: brush size, the tool button (shows the tool in
//! use; click to switch), opacity. Size and opacity belong to the tool shown, so the brush and
//! the eraser each keep their own.
//!
//! How it is built (so it can grow)
//!   * One way data flows. The canvas owns every setting. The sliders and the button only call
//!     `InkCanvas::set_brush_size` / `set_opacity` / `toggle_tool`; the canvas tells the dock
//!     when anything changed (also when the change came from the keyboard: `[`, `]`, `E`, Ctrl+scroll),
//!     and `Inner::sync` repaints the widgets from `InkCanvas::tool_panel()`. The dock never
//!     keeps a copy of a setting. A new knob = a field in `tool::Settings`, a field in `ToolPanel`,
//!     one more row in `build_panel`, one more line in `sync`.
//!   * Layout is computed, not guessed. `dock_rect` places the dock from the window size only:
//!     it is centred along its edge, never taller than the window leaves room for, and never
//!     closer than `MIN_GAP` to the top or bottom, so it cannot run under the title bar or a
//!     taskbar, in a window or fullscreen. It lives in an `Overlay` over the canvas, inside the
//!     content area, so it can't leave the window either.
//!   * Coming and going. The pointer (mouse or pen hovering) near the window edge, at the height
//!     of the dock, brings it out after a short dwell, so brushing past by accident does nothing.
//!     It stays while the pointer is near it or a slider is held, and leaves a moment after the
//!     pointer goes. It never comes out while drawing, panning or dragging a lasso.
//!   * It never takes keyboard focus, so every shortcut keeps working after using it.
//!   * Which edge is `Edge`; only the layout and the slide direction depend on it.

use crate::canvas::InkCanvas;
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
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
/// Gap between the dock and the window edge it sits on.
const MARGIN: f64 = 12.0;
/// The dock stays at least this far from the top and bottom of the window.
const MIN_GAP: f64 = 48.0;
/// Preferred height as a share of the window height, and the most it ever gets.
const HEIGHT_FRAC: f64 = 0.62;
const MAX_H: f64 = 460.0;
/// The invisible strip along the window edge that wakes the dock: this wide, and as tall as
/// the dock plus `HOT_PAD` above and below.
const HOT_W: f64 = 14.0;
const HOT_PAD: f64 = 56.0;
/// Once out, the pointer may be this far from the dock before it counts as having left.
const KEEP_PAD: f64 = 32.0;
const SHOW_DELAY_MS: u64 = 140;
const HIDE_DELAY_MS: u64 = 650;
const SLIDE_MS: u32 = 170;

const CSS: &str = "
.ink-dock {
    background-color: alpha(#1c1c1f, 0.88);
    border: 1px solid alpha(white, 0.10);
    border-radius: 20px;
    padding: 12px 8px;
    color: #ececef;
}
.ink-dock label {
    font-size: 11px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    opacity: 0.8;
}
.ink-dock scale trough {
    background: alpha(white, 0.16);
    border-radius: 99px;
    min-width: 6px;
    min-height: 6px;
}
.ink-dock scale highlight {
    background: alpha(white, 0.78);
    border-radius: 99px;
}
.ink-dock scale slider {
    background: #f4f4f6;
    border: none;
    border-radius: 99px;
    min-width: 26px;
    min-height: 26px;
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
.ink-dock button.dock-tool:hover {
    background: alpha(white, 0.18);
}
.ink-dock button.dock-tool:active {
    background: alpha(white, 0.26);
}
";

// ---- layout and slider maths (pure, tested) ----------------------------------------------

/// Where the dock sits in a window area of `w` x `h`: (x, y, width, height). `dw` is its
/// width (less than the full width while it slides), `min_h` the least height its content needs.
fn dock_rect(edge: Edge, w: f64, h: f64, dw: f64, min_h: f64) -> (f64, f64, f64, f64) {
    let room = (h - 2.0 * MIN_GAP).max(0.0);
    let dh = (h * HEIGHT_FRAC).min(MAX_H).min(room).max(min_h);
    let y = ((h - dh) * 0.5).max(0.0).round();
    let x = match edge {
        Edge::Right => w - MARGIN - dw,
        Edge::Left => MARGIN,
    };
    (x.round(), y, dw, dh)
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
    revealer: gtk::Revealer,
    panel: gtk::Box,
    size: gtk::Scale,
    size_label: gtk::Label,
    tool: gtk::Button,
    opacity: gtk::Scale,
    opacity_label: gtk::Label,
    /// Shared with the overlay's layout callback.
    edge: Rc<Cell<Edge>>,
    /// The pointer in overlay coordinates; None when it is not over the window.
    pointer: Cell<Option<(f64, f64)>>,
    /// A button went down on the dock and is not up yet (a slider is being dragged).
    held: Cell<bool>,
    /// True while `sync` moves the sliders: their change signals must not reach the canvas.
    syncing: Cell<bool>,
    /// A pending show/hide: (what it will do, its timer).
    timer: RefCell<Option<(bool, glib::SourceId)>>,
}

impl Dock {
    /// Wraps `canvas` in an overlay that carries the dock. Put `widget()` in the window.
    pub fn new(canvas: &InkCanvas) -> Dock {
        install_css();

        let size_label = gtk::Label::new(None);
        let opacity_label = gtk::Label::new(None);
        let (size, tool, opacity, panel) = build_panel(&size_label, &opacity_label);

        let edge = Rc::new(Cell::new(DEFAULT_EDGE));
        let revealer = gtk::Revealer::builder()
            .transition_type(slide_for(DEFAULT_EDGE))
            .transition_duration(SLIDE_MS)
            .reveal_child(false)
            .child(&panel)
            .build();

        let overlay = gtk::Overlay::new();
        overlay.set_child(Some(canvas));
        overlay.add_overlay(&revealer);
        overlay.set_clip_overlay(&revealer, true);

        // Placement. The revealer reports its animated width, so while it slides it simply
        // occupies less room, and when hidden it occupies none (it can't block the canvas).
        {
            let (edge, revealer, panel) = (edge.clone(), revealer.clone(), panel.clone());
            overlay.connect_get_child_position(move |ov, child| {
                if child != revealer.upcast_ref::<gtk::Widget>() {
                    return None;
                }
                let (_, now_w, _, _) = revealer.measure(gtk::Orientation::Horizontal, -1);
                let (_, nat_w, _, _) = panel.measure(gtk::Orientation::Horizontal, -1);
                let (min_h, _, _, _) = panel.measure(gtk::Orientation::Vertical, nat_w);
                let (x, y, w, h) = dock_rect(edge.get(), ov.width() as f64, ov.height() as f64, now_w as f64, min_h as f64);
                Some(gdk::Rectangle::new(x as i32, y as i32, w as i32, h as i32))
            });
        }

        let inner = Rc::new(Inner {
            canvas: canvas.clone(),
            overlay: overlay.clone(),
            revealer,
            panel,
            size,
            size_label,
            tool,
            opacity,
            opacity_label,
            edge,
            pointer: Cell::new(None),
            held: Cell::new(false),
            syncing: Cell::new(false),
            timer: RefCell::new(None),
        });
        inner.connect_controls();
        inner.connect_pointer();
        {
            let weak = Rc::downgrade(&inner);
            canvas.connect_tool_changed(move || {
                if let Some(i) = weak.upgrade() {
                    i.sync();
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

    /// Move the dock to another window edge. (No setting uses this yet.)
    #[allow(dead_code)]
    pub fn set_edge(&self, edge: Edge) {
        self.inner.edge.set(edge);
        self.inner.revealer.set_transition_type(slide_for(edge));
        self.root.queue_allocate();
    }
}

fn slide_for(edge: Edge) -> gtk::RevealerTransitionType {
    match edge {
        Edge::Right => gtk::RevealerTransitionType::SlideLeft, // comes in from the right
        Edge::Left => gtk::RevealerTransitionType::SlideRight,
    }
}

#[allow(deprecated)] // the display-wide CSS hook is the usual way for an app-wide stylesheet
fn install_css() {
    let Some(display) = gdk::Display::default() else { return };
    let css = gtk::CssProvider::new();
    css.load_from_string(CSS);
    gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
}

/// The widgets, top to bottom: size label, size slider, tool button, opacity slider, opacity label.
/// Nothing in here can take keyboard focus (the canvas keeps it).
fn build_panel(size_label: &gtk::Label, opacity_label: &gtk::Label) -> (gtk::Scale, gtk::Button, gtk::Scale, gtk::Box) {
    // Vertical sliders, `inverted` so that up = more.
    let slider = |max: f64, step: f64, tip: &str| {
        let s = gtk::Scale::with_range(gtk::Orientation::Vertical, 0.0, max, step);
        s.set_inverted(true);
        s.set_draw_value(false);
        s.set_vexpand(true);
        s.set_size_request(-1, 56);
        s.set_focusable(false);
        s.set_focus_on_click(false);
        s.set_tooltip_text(Some(tip));
        s
    };
    // Size: position along the slider 0..1, shown on a logarithmic scale (see `size_to_t`).
    let size = slider(1.0, 0.001, "Brush size   ( [  ]  or  Ctrl + scroll )");
    // Opacity: whole percent.
    let opacity = slider(100.0, 1.0, "Opacity");
    opacity.set_range(1.0, 100.0); // never 0: a stroke you can't see is never wanted

    for l in [size_label, opacity_label] {
        l.set_width_chars(5);
    }

    let tool = gtk::Button::with_label("Brush");
    tool.add_css_class("dock-tool");
    tool.set_focusable(false);
    tool.set_focus_on_click(false);
    tool.set_tooltip_text(Some("Switch tool   ( E )"));

    let panel = gtk::Box::new(gtk::Orientation::Vertical, 8);
    panel.add_css_class("ink-dock");
    panel.set_size_request(68, -1);
    panel.append(size_label);
    panel.append(&size);
    panel.append(&tool);
    panel.append(&opacity);
    panel.append(opacity_label);
    (size, tool, opacity, panel)
}

impl Inner {
    // ---- controls -> canvas ----

    fn connect_controls(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        self.size.connect_value_changed(move |s| {
            let Some(me) = weak.upgrade() else { return };
            if me.syncing.get() {
                return;
            }
            let p = me.canvas.tool_panel();
            me.canvas.set_brush_size(t_to_size(s.value(), p.size_min, p.size_max));
        });
        let weak = Rc::downgrade(self);
        self.opacity.connect_value_changed(move |s| {
            let Some(me) = weak.upgrade() else { return };
            if !me.syncing.get() {
                me.canvas.set_opacity(s.value() / 100.0);
            }
        });
        let canvas = self.canvas.clone();
        self.tool.connect_clicked(move |_| canvas.toggle_tool());
    }

    // ---- canvas -> controls ----

    /// Show what the canvas says: the one place the widgets are updated from the model.
    fn sync(&self) {
        let p = self.canvas.tool_panel();
        self.syncing.set(true);
        set_if_moved(&self.size, size_to_t(p.size, p.size_min, p.size_max));
        set_if_moved(&self.opacity, (p.opacity * 100.0).round());
        self.syncing.set(false);

        self.size_label.set_text(&format!("{}", p.size.round() as i64));
        self.opacity_label.set_text(&format!("{}%", (p.opacity * 100.0).round() as i64));
        self.tool.set_label(if p.lasso { "Lasso" } else { p.tool.label() });
        // The sliders edit the pen or eraser; while the lasso is out they don't apply.
        self.size.set_sensitive(!p.lasso);
        self.opacity.set_sensitive(!p.lasso);
    }

    // ---- showing and hiding ----

    fn connect_pointer(self: &Rc<Self>) {
        // Where the pointer is (mouse, or a pen hovering). Capture phase: the dock sees every
        // motion over the window, whatever widget it is over, without taking anything from it.
        let motion = gtk::EventControllerMotion::new();
        motion.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        motion.connect_enter(move |_, x, y| {
            if let Some(me) = weak.upgrade() {
                me.moved(x, y);
            }
        });
        let weak = Rc::downgrade(self);
        motion.connect_motion(move |_, x, y| {
            if let Some(me) = weak.upgrade() {
                me.moved(x, y);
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
            match ev.event_type() {
                E::ButtonPress | E::TouchBegin => {
                    if let Some((x, y)) = me.pointer.get() {
                        if me.revealer.reveals_child() && me.near_dock(x, y, 0.0) {
                            me.held.set(true);
                        }
                    }
                }
                E::ButtonRelease | E::TouchEnd | E::TouchCancel => {
                    if me.held.replace(false) {
                        me.evaluate();
                    }
                }
                // A pen lifted out of the tablet's range sends no more motion: it is gone.
                E::ProximityOut => {
                    me.pointer.set(None);
                    me.evaluate();
                }
                _ => {}
            }
            glib::Propagation::Proceed
        });
        self.overlay.add_controller(legacy);
    }

    fn moved(self: &Rc<Self>, x: f64, y: f64) {
        self.pointer.set(Some((x, y)));
        self.evaluate();
    }

    /// The dock's rectangle when fully out (x, y, w, h), in overlay coordinates.
    fn dock_box(&self) -> (f64, f64, f64, f64) {
        let (_, nat_w, _, _) = self.panel.measure(gtk::Orientation::Horizontal, -1);
        let (min_h, _, _, _) = self.panel.measure(gtk::Orientation::Vertical, nat_w);
        dock_rect(
            self.edge.get(),
            self.overlay.width() as f64,
            self.overlay.height() as f64,
            nat_w as f64,
            min_h as f64,
        )
    }

    /// Is (px, py) over the dock or within `pad` pixels of it?
    fn near_dock(&self, px: f64, py: f64, pad: f64) -> bool {
        let (x, y, w, h) = self.dock_box();
        px >= x - pad && px <= x + w + pad && py >= y - pad && py <= y + h + pad
    }

    /// Is (px, py) in the strip along the window edge that wakes the dock?
    fn in_hot_zone(&self, px: f64, py: f64) -> bool {
        let (_, y, _, h) = self.dock_box();
        let at_edge = match self.edge.get() {
            Edge::Right => px >= self.overlay.width() as f64 - HOT_W,
            Edge::Left => px <= HOT_W,
        };
        at_edge && py >= y - HOT_PAD && py <= y + h + HOT_PAD
    }

    /// Decide, from where the pointer is, whether the dock should be out.
    fn evaluate(self: &Rc<Self>) {
        let out = self.revealer.reveals_child();
        let want = if self.held.get() {
            true // a slider is in hand: never pull it away
        } else if let Some((x, y)) = self.pointer.get() {
            if self.canvas.is_busy() {
                false // drawing, panning or lassoing: keep out of the way
            } else if out {
                self.near_dock(x, y, KEEP_PAD) || self.in_hot_zone(x, y)
            } else {
                self.in_hot_zone(x, y)
            }
        } else {
            false
        };
        self.aim(want);
    }

    /// Head for "out" (`want`) or "away", after a delay; one pending change at a time.
    fn aim(self: &Rc<Self>, want: bool) {
        if want == self.revealer.reveals_child() {
            self.cancel_timer(); // already as wanted: whatever was pending is moot
            return;
        }
        if matches!(&*self.timer.borrow(), Some((pending, _)) if *pending == want) {
            return; // that very change is already on its way
        }
        self.cancel_timer();
        let weak = Rc::downgrade(self);
        let delay = Duration::from_millis(if want { SHOW_DELAY_MS } else { HIDE_DELAY_MS });
        let id = glib::timeout_add_local_once(delay, move || {
            if let Some(me) = weak.upgrade() {
                me.timer.borrow_mut().take(); // this timer is over; nothing left to cancel
                me.revealer.set_reveal_child(want);
            }
        });
        *self.timer.borrow_mut() = Some((want, id));
    }

    fn cancel_timer(&self) {
        let pending = self.timer.borrow_mut().take();
        if let Some((_, id)) = pending {
            id.remove();
        }
    }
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
    }
}
