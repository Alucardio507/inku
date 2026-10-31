//! The canvas widget: GPU rendering + all pointer input.
//!
//! Rendering
//!   Each visible tile's texture is drawn by GSK (GPU) with nearest-neighbour
//!   filtering when magnified and mipmapped trilinear when zoomed out. Only tiles
//!   that changed since the last frame are re-uploaded. Nothing is redrawn while
//!   idle, and a redraw is requested at most once per frame by GTK's frame clock,
//!   so the display runs at the monitor's refresh rate.
//!
//! Input (the zig-zag fix)
//!   GTK compresses pointer/pen motion: if the hardware reports 5 samples in one
//!   frame, a normal handler sees only the last one and the stroke becomes a
//!   polyline of frame-sized segments. This widget uses an EventControllerLegacy
//!   and reads `Event::history()` (the samples compressed away, with their own
//!   pressure) so every hardware sample reaches the stroke, in order.
//!   Pen, mouse and middle-button pan share this one path.

use crate::{
    doc::{self, Doc, DocData},
    stroke::Stroke,
    tool::{brush_px, Tool},
    view::View,
};
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*, subclass::prelude::*};
use std::cell::RefCell;
use std::rc::Rc;

const ZOOM_SPEED: f64 = 0.2; // per wheel notch, exponential
const DEFAULT_W: i32 = 2048;
const DEFAULT_H: i32 = 2048;
const BACKDROP: (f32, f32, f32) = (0.13, 0.13, 0.14);

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Mode {
    Idle,
    Draw,
    Pan,
}

/// Everything mutable lives here, behind one RefCell.
pub(crate) struct State {
    doc: Doc,
    view: View,
    view_ready: bool,
    /// Tool used when the pen's eraser end isn't active. A toolbar sets this.
    tool: Tool,
    mode: Mode,
    button: u32, // button that started the current Draw/Pan
    space: bool,
    pan_from: (f64, f64, f64, f64), // pointer x,y + view offset x,y at pan start
    pointer: (f64, f64),
    inside: bool,
    hover_eraser: bool,
    stroke: Option<Stroke>,
    pressure: f64,
    saved_id: u64,
}

/// One input sample in widget coordinates; pressure None = no pressure info (mouse).
type Sample = (f64, f64, Option<f64>);

impl State {
    fn new() -> Self {
        let doc = Doc::new(DEFAULT_W, DEFAULT_H);
        let saved_id = doc.state_id();
        State {
            doc,
            view: View::new(),
            view_ready: false,
            tool: Tool::Pen,
            mode: Mode::Idle,
            button: 0,
            space: false,
            pan_from: (0.0, 0.0, 0.0, 0.0),
            pointer: (0.0, 0.0),
            inside: false,
            hover_eraser: false,
            stroke: None,
            pressure: 0.0,
            saved_id,
        }
    }

    fn reset_view(&mut self, w: i32, h: i32) {
        self.view.zoom = 1.0;
        self.view
            .center(w as f64, h as f64, self.doc.width() as f64, self.doc.height() as f64);
    }

    fn ensure_view(&mut self, w: i32, h: i32) {
        if !self.view_ready && w > 0 && h > 0 {
            self.reset_view(w, h);
            self.view_ready = true;
        }
    }

    // ---- input -------------------------------------------------------------

    fn press(&mut self, button: u32, x: f64, y: f64, pressure: Option<f64>, eraser: bool) {
        self.pointer = (x, y);
        self.inside = true;
        if self.mode != Mode::Idle {
            return;
        }
        match button {
            1 if !self.space => {
                let tool = if eraser { Tool::Eraser } else { self.tool };
                let p = pressure.unwrap_or_else(|| tool.style().default_pressure());
                self.doc.begin_stroke();
                let mut s = Stroke::new(tool);
                let (cx, cy) = self.view.to_canvas(x, y);
                s.add(&mut self.doc, cx, cy, p);
                self.stroke = Some(s);
                self.pressure = p;
                self.mode = Mode::Draw;
                self.button = button;
            }
            // Space+left, middle button (also a pen barrel button mapped to middle click): pan.
            1 | 2 => {
                self.pan_from = (x, y, self.view.ox, self.view.oy);
                self.mode = Mode::Pan;
                self.button = button;
            }
            _ => {}
        }
    }

    /// `samples` are oldest -> newest; the last one is the event's own position.
    fn motion(&mut self, samples: &[Sample]) {
        let Some(&(x, y, _)) = samples.last() else { return };
        self.pointer = (x, y);
        self.inside = true;
        match self.mode {
            Mode::Idle => {}
            Mode::Draw => {
                let State { doc, view, stroke, pressure, .. } = self;
                if let Some(s) = stroke.as_mut() {
                    let default_p = s.tool().style().default_pressure();
                    for &(sx, sy, p) in samples {
                        let p = p.unwrap_or(default_p);
                        let (cx, cy) = view.to_canvas(sx, sy);
                        s.add(doc, cx, cy, p);
                        *pressure = p;
                    }
                }
            }
            Mode::Pan => {
                let (px, py, ox, oy) = self.pan_from;
                self.view.set_offset(ox + x - px, oy + y - py);
            }
        }
    }

    /// Returns true if a stroke was committed to history.
    fn release(&mut self, button: u32) -> bool {
        if self.mode == Mode::Idle || button != self.button {
            return false;
        }
        let was_draw = self.mode == Mode::Draw;
        self.mode = Mode::Idle;
        self.stroke = None;
        was_draw && self.doc.end_stroke()
    }

    // ---- cursor ------------------------------------------------------------

    /// Brush cursor: (screen x, screen y, size in canvas pixels). None = hidden.
    fn cursor_spec(&self) -> Option<(f64, f64, i32)> {
        if !self.inside || self.space || self.mode == Mode::Pan {
            return None;
        }
        let (tool, pressure) = if self.mode == Mode::Draw {
            (self.stroke.as_ref().map_or(self.tool, |s| s.tool()), Some(self.pressure))
        } else if self.hover_eraser {
            (Tool::Eraser, None)
        } else {
            (self.tool, None)
        };
        let st = tool.style();
        // Hovering (no pressure) shows the default size; touching follows pressure.
        let width = pressure.map_or(st.default_width, |p| st.width(p));
        Some((self.pointer.0, self.pointer.1, brush_px(width)))
    }

    // ---- drawing -----------------------------------------------------------

    /// Backdrop, paper and tiles for the screen region (x0, y0, x1, y1).
    fn draw_scene(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        let (rx0, ry0, rx1, ry1) = region;
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());

        snap.append_color(
            &gdk::RGBA::new(BACKDROP.0, BACKDROP.1, BACKDROP.2, 1.0),
            &graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0),
        );
        let (px0, py0, px1, py1) = v.screen_rect(0.0, 0.0, cw as f64, ch as f64);
        snap.append_color(
            &gdk::RGBA::new(1.0, 1.0, 1.0, 1.0),
            &graphene::Rect::new(px0 as f32, py0 as f32, (px1 - px0) as f32, (py1 - py0) as f32),
        );

        // Tiles that intersect the region.
        let (ax, ay) = v.to_canvas(rx0 as f64, ry0 as f64);
        let (bx, by) = v.to_canvas(rx1 as f64, ry1 as f64);
        let t = doc::TILE as f64;
        let (tw, th) = self.doc.tile_grid();
        let tx0 = ((ax.min(bx) / t).floor() as i32).max(0);
        let tx1 = ((ax.max(bx) / t).floor() as i32).min(tw - 1);
        let ty0 = ((ay.min(by) / t).floor() as i32).max(0);
        let ty1 = ((ay.max(by) / t).floor() as i32).min(th - 1);

        let filter = if v.zoom >= 1.0 { gsk::ScalingFilter::Nearest } else { gsk::ScalingFilter::Trilinear };
        let (fx, fy) = (v.sx().signum() as f32, v.sy().signum() as f32);
        let size = (doc::BUF as f64 * v.zoom) as f32;

        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let Some(tex) = self.doc.tile_texture(tx, ty) else { continue };
                // The tile's own rectangle, snapped to whole pixels (shared edges: no gaps).
                let (sx0, sy0, sx1, sy1) = v.screen_rect(
                    (tx * doc::TILE) as f64,
                    (ty * doc::TILE) as f64,
                    ((tx + 1) * doc::TILE).min(cw) as f64,
                    ((ty + 1) * doc::TILE).min(ch) as f64,
                );
                // The texture (tile + gutter) at its exact, unsnapped place, so the pixel
                // mapping is identical in every tile; the clip hides the gutter.
                let (ox, oy) = v.to_screen((tx * doc::TILE - doc::GUTTER) as f64, (ty * doc::TILE - doc::GUTTER) as f64);
                snap.push_clip(&graphene::Rect::new(sx0 as f32, sy0 as f32, (sx1 - sx0) as f32, (sy1 - sy0) as f32));
                snap.save();
                snap.translate(&graphene::Point::new(ox as f32, oy as f32));
                snap.scale(fx, fy); // mirrored views flip the texture
                snap.append_scaled_texture(&tex, filter, &graphene::Rect::new(0.0, 0.0, size, size));
                snap.restore();
                snap.pop();
            }
        }
    }

    /// The cursor is the exact footprint of the next stamp, outlined just outside
    /// it, plus the centre pixel, colour-inverted against whatever is behind it
    /// (a Difference blend against white, over just the cursor's small region).
    fn draw_cursor(&mut self, snap: &gtk::Snapshot, cur: (f64, f64, i32), widget: (i32, i32)) {
        let v = self.view;
        let (x, y, size) = cur;
        let (cx, cy) = v.to_canvas(x, y);
        let s = size as f64;
        let (rx, ry) = ((cx - s * 0.5).round(), (cy - s * 0.5).round());
        let (x0, y0, x1, y1) = v.screen_rect(rx, ry, rx + s, ry + s);

        let (px, py) = (cx.floor(), cy.floor());
        let (c0x, c0y, c1x, c1y) = v.screen_rect(px, py, px + 1.0, py + 1.0);
        // Centre pixel, at least 2 screen px so it stays visible when zoomed out.
        let centre = if c1x - c0x >= 2.0 && c1y - c0y >= 2.0 {
            (c0x, c0y, c1x, c1y)
        } else {
            let (a, b) = (x.round(), y.round());
            (a - 1.0, b - 1.0, a + 1.0, b + 1.0)
        };

        let pad = 3.0;
        let region = (
            (x0.min(centre.0) - pad).max(0.0) as f32,
            (y0.min(centre.1) - pad).max(0.0) as f32,
            (x1.max(centre.2) + pad).min(widget.0 as f64) as f32,
            (y1.max(centre.3) + pad).min(widget.1 as f64) as f32,
        );
        if region.2 <= region.0 || region.3 <= region.1 {
            return;
        }

        let white = gdk::RGBA::new(1.0, 1.0, 1.0, 1.0);
        let rect = |a: f64, b: f64, w: f64, h: f64| graphene::Rect::new(a as f32, b as f32, w as f32, h as f32);

        snap.push_clip(&graphene::Rect::new(region.0, region.1, region.2 - region.0, region.3 - region.1));
        snap.push_blend(gsk::BlendMode::Difference);
        self.draw_scene(snap, region); // bottom: what is behind the cursor
        snap.pop();
        // top: white shapes, transparent elsewhere
        let (w, h) = (x1 - x0, y1 - y0);
        snap.append_color(&white, &rect(x0 - 1.0, y0 - 1.0, w + 2.0, 1.0)); // ring: top
        snap.append_color(&white, &rect(x0 - 1.0, y1, w + 2.0, 1.0)); //        bottom
        snap.append_color(&white, &rect(x0 - 1.0, y0, 1.0, h)); //              left
        snap.append_color(&white, &rect(x1, y0, 1.0, h)); //                    right
        snap.append_color(&white, &rect(centre.0, centre.1, centre.2 - centre.0, centre.3 - centre.1));
        snap.pop(); // blend
        snap.pop(); // clip
    }
}

mod imp {
    use super::*;

    pub struct InkCanvas {
        pub(crate) state: RefCell<State>,
        pub(crate) on_change: RefCell<Option<Rc<dyn Fn()>>>,
    }

    impl Default for InkCanvas {
        fn default() -> Self {
            Self { state: RefCell::new(State::new()), on_change: RefCell::new(None) }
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

            // Scroll wheel / touchpad: zoom around the pointer.
            let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
            let weak = obj.downgrade();
            scroll.connect_scroll(move |_, _dx, dy| {
                if let Some(w) = weak.upgrade() {
                    w.zoom(dy);
                }
                glib::Propagation::Stop
            });
            obj.add_controller(scroll);
        }
    }

    impl WidgetImpl for InkCanvas {
        fn snapshot(&self, snapshot: &gtk::Snapshot) {
            let obj = self.obj();
            let (w, h) = (obj.width(), obj.height());
            if w <= 0 || h <= 0 {
                return;
            }
            let mut st = self.state.borrow_mut();
            st.ensure_view(w, h);
            let cursor = st.cursor_spec();
            st.draw_scene(snapshot, (0.0, 0.0, w as f32, h as f32));
            if let Some(c) = cursor {
                st.draw_cursor(snapshot, c, (w, h));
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

        fn handle_event(&self, ev: &gdk::Event) -> glib::Propagation {
            use gdk::EventType as E;
            let ty = ev.event_type();
            if !matches!(
                ty,
                E::ButtonPress | E::ButtonRelease | E::MotionNotify | E::EnterNotify | E::LeaveNotify | E::ProximityIn | E::ProximityOut
            ) {
                return glib::Propagation::Proceed;
            }

            // Which end of which device is this?
            let tool = ev.device_tool();
            let pen = tool.is_some();
            let eraser = tool.as_ref().map_or(false, |t| t.tool_type() == gdk::DeviceToolType::Eraser);

            // Surface -> widget offset, computed once per event and applied to the history too.
            let pos = ev.position().map(|(sx, sy)| {
                let (wx, wy) = self.to_widget(sx, sy);
                (sx, sy, wx, wy)
            });
            let pressure_now = || if pen { Some(ev.axis(gdk::AxisUse::Pressure).unwrap_or(0.5)) } else { None };

            let mut committed = false;
            let mut cursor_changed = false;
            {
                let mut st = self.state.borrow_mut();
                st.hover_eraser = eraser;
                match ty {
                    E::EnterNotify => st.inside = true,
                    E::LeaveNotify | E::ProximityOut => {
                        if st.mode == Mode::Idle {
                            st.inside = false;
                        }
                        if ty == E::ProximityOut {
                            st.hover_eraser = false;
                        }
                    }
                    E::ProximityIn => {
                        if let Some((_, _, wx, wy)) = pos {
                            st.pointer = (wx, wy);
                            st.inside = true;
                        }
                    }
                    E::MotionNotify => {
                        if let Some((sx, sy, wx, wy)) = pos {
                            let (dx, dy) = (wx - sx, wy - sy);
                            let mut samples: Vec<Sample> = Vec::new();
                            if st.mode == Mode::Draw {
                                // GDK's axis array: [1] = x, [2] = y, [5] = pressure (surface coords).
                                for tc in ev.history() {
                                    let a = tc.axes();
                                    samples.push((a[1] + dx, a[2] + dy, pen.then(|| a[5])));
                                }
                            }
                            samples.push((wx, wy, pressure_now()));
                            st.motion(&samples);
                        }
                    }
                    E::ButtonPress => {
                        if let (Some((_, _, wx, wy)), Some(b)) = (pos, ev.downcast_ref::<gdk::ButtonEvent>()) {
                            st.press(b.button(), wx, wy, pressure_now(), eraser);
                            cursor_changed = true;
                        }
                    }
                    E::ButtonRelease => {
                        if let Some(b) = ev.downcast_ref::<gdk::ButtonEvent>() {
                            committed = st.release(b.button());
                            cursor_changed = true;
                        }
                    }
                    _ => {}
                }
            }
            let obj = self.obj();
            if cursor_changed {
                obj.refresh_cursor();
            }
            obj.queue_draw();
            if committed {
                obj.notify_changed();
            }
            glib::Propagation::Proceed
        }
    }
}

glib::wrapper! {
    pub struct InkCanvas(ObjectSubclass<imp::InkCanvas>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

/// A flattened copy of the drawing, ready to hand to a worker thread.
pub struct Export {
    pub rgb: Vec<u8>,
    pub w: u32,
    pub h: u32,
    pub state_id: u64,
}

impl InkCanvas {
    pub fn new() -> Self {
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
    }

    fn refresh_cursor(&self) {
        let name = {
            let st = self.imp().state.borrow();
            match (st.mode, st.space) {
                (Mode::Pan, _) => "grabbing",
                (_, true) => "grab",
                _ => "none",
            }
        };
        self.set_cursor_from_name(Some(name));
    }

    pub fn undo(&self) {
        let changed = self.imp().state.borrow_mut().doc.undo();
        if changed {
            self.queue_draw();
            self.notify_changed();
        }
    }

    pub fn redo(&self) {
        let changed = self.imp().state.borrow_mut().doc.redo();
        if changed {
            self.queue_draw();
            self.notify_changed();
        }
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

    pub fn reset_view(&self) {
        self.imp().state.borrow_mut().reset_view(self.width(), self.height());
        self.queue_draw();
    }

    /// Mirror the view: horizontally (M) or vertically (Shift+M). Ignored mid-gesture.
    pub fn flip(&self, horizontal: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            st.view.toggle_flip(horizontal, self.width() as f64, self.height() as f64);
        }
        self.queue_draw();
    }

    fn zoom(&self, notches: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            let (px, py) = st.pointer;
            st.view.zoom_at(px, py, (-notches * ZOOM_SPEED).exp());
        }
        self.queue_draw();
    }

    pub fn is_dirty(&self) -> bool {
        let st = self.imp().state.borrow();
        st.doc.state_id() != st.saved_id
    }

    pub fn is_drawing(&self) -> bool {
        self.imp().state.borrow().mode == Mode::Draw
    }

    /// Flatten the drawing onto white paper (for saving).
    pub fn export(&self) -> Export {
        let st = self.imp().state.borrow();
        Export {
            rgb: st.doc.flatten_rgb(),
            w: st.doc.width() as u32,
            h: st.doc.height() as u32,
            state_id: st.doc.state_id(),
        }
    }

    pub fn mark_saved(&self, state_id: u64) {
        self.imp().state.borrow_mut().saved_id = state_id;
        self.notify_changed();
    }

    /// Replace the whole document (open). History starts fresh; the view is re-centred.
    pub fn replace(&self, data: DocData) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.doc = Doc::from_data(data);
            st.saved_id = st.doc.state_id();
            st.mode = Mode::Idle;
            st.stroke = None;
            st.reset_view(self.width(), self.height());
            st.view_ready = true;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
    }
}
