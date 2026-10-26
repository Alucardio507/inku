//! ink: the most barebones pressure-sensitive canvas.
//!
//! Pen / tablet: GestureStylus (pressure + eraser end). Mouse: GestureDrag.
//!
//! Draw ............ pen tip / left mouse button (square brush)
//! Erase ........... flip the pen
//! Pan ............. middle mouse button drag, or hold Space + drag
//! Zoom ............ scroll wheel (around the cursor)
//! Reset view ...... Home
//! Undo / redo ..... Ctrl+Z / Ctrl+Shift+Z or Ctrl+Y   (200 steps)

mod canvas;
mod stroke;
mod tool;
mod view;

use canvas::{Canvas, Cursor};
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use tool::{brush_px, Tool};

const ZOOM_SPEED: f64 = 0.2; // per wheel notch, exponential

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Idle,
    Draw,
    Pan,
}

/// All input state in one place; pen and mouse both feed the same few
/// methods, so they can never disagree.
struct Input {
    canvas: RefCell<Canvas>,
    area: gtk::DrawingArea,
    mode: Cell<Mode>,
    space: Cell<bool>,
    pan_from: Cell<(f64, f64, f64, f64)>, // pointer x,y + view offset x,y at pan start

    // cursor state
    pointer: Cell<(f64, f64)>,
    inside: Cell<bool>,
    hover_eraser: Cell<bool>, // flipped pen is hovering
    stroke_tool: Cell<Tool>,  // tool of the stroke in progress
    pressure: Cell<f64>,      // pressure of the stroke in progress
}

impl Input {
    /// `pressure: None` means "no pressure info" (mouse): the tool's default size.
    fn down(&self, x: f64, y: f64, pressure: Option<f64>, eraser: bool) {
        self.pointer.set((x, y));
        self.inside.set(true);
        if self.space.get() {
            self.start_pan(x, y);
        } else {
            let mut c = self.canvas.borrow_mut();
            let (cx, cy) = c.view.to_canvas(x, y);
            let tool = if eraser { Tool::Eraser } else { c.tool };
            let p = pressure.unwrap_or_else(|| tool.style().default_pressure());
            self.stroke_tool.set(tool);
            self.pressure.set(p);
            c.begin(tool, cx, cy, p);
            self.mode.set(Mode::Draw);
        }
        self.refresh_cursor();
    }

    fn motion(&self, x: f64, y: f64, pressure: Option<f64>) {
        self.pointer.set((x, y));
        match self.mode.get() {
            Mode::Idle => return,
            Mode::Draw => {
                let p = pressure
                    .unwrap_or_else(|| self.stroke_tool.get().style().default_pressure());
                self.pressure.set(p);
                let mut c = self.canvas.borrow_mut();
                let (cx, cy) = c.view.to_canvas(x, y);
                c.extend(cx, cy, p);
            }
            Mode::Pan => {
                let (sx, sy, ox, oy) = self.pan_from.get();
                self.canvas.borrow_mut().view.set_offset(ox + x - sx, oy + y - sy);
            }
        }
        self.area.queue_draw();
    }

    fn up(&self) {
        if self.mode.replace(Mode::Idle) == Mode::Draw {
            self.canvas.borrow_mut().end();
        }
        self.refresh_cursor();
    }

    /// Middle-button pan. Returns false if something else already owns the pointer.
    fn pan_down(&self, x: f64, y: f64) -> bool {
        if self.mode.get() != Mode::Idle {
            return false;
        }
        self.pointer.set((x, y));
        self.inside.set(true);
        self.start_pan(x, y);
        self.refresh_cursor();
        true
    }

    fn start_pan(&self, x: f64, y: f64) {
        let c = self.canvas.borrow();
        self.pan_from.set((x, y, c.view.ox, c.view.oy));
        self.mode.set(Mode::Pan);
    }

    fn hover(&self, x: f64, y: f64) {
        self.pointer.set((x, y));
        self.inside.set(true);
        self.area.queue_draw();
    }

    fn leave(&self) {
        self.inside.set(false);
        self.area.queue_draw();
    }

    fn zoom(&self, notches: f64) {
        let (px, py) = self.pointer.get();
        self.canvas
            .borrow_mut()
            .view
            .zoom_at(px, py, (-notches * ZOOM_SPEED).exp());
        self.area.queue_draw();
    }

    fn reset_view(&self) {
        self.canvas
            .borrow_mut()
            .reset_view(self.area.width(), self.area.height());
        self.area.queue_draw();
    }

    fn history(&self, redo: bool) {
        let mut c = self.canvas.borrow_mut();
        let changed = if redo { c.redo() } else { c.undo() };
        if changed {
            self.area.queue_draw();
        }
    }

    /// While panning we show a system hand; otherwise the system cursor is
    /// hidden and we draw our own brush cursor.
    fn refresh_cursor(&self) {
        let name = match (self.mode.get(), self.space.get()) {
            (Mode::Pan, _) => "grabbing",
            (_, true) => "grab",
            _ => "none",
        };
        self.area.set_cursor_from_name(Some(name));
        self.area.queue_draw();
    }

    /// What the brush cursor should look like right now (None = hidden).
    /// Takes the canvas by reference because it's called from inside draw.
    fn cursor(&self, c: &Canvas) -> Option<Cursor> {
        if !self.inside.get() || self.space.get() || self.mode.get() == Mode::Pan {
            return None;
        }
        let (tool, pressure) = if self.mode.get() == Mode::Draw {
            (self.stroke_tool.get(), Some(self.pressure.get()))
        } else if self.hover_eraser.get() {
            (Tool::Eraser, None)
        } else {
            (c.tool, None)
        };
        let st = tool.style();
        // Hovering (no pressure) shows the default size; touching follows pressure.
        let width = pressure.map_or(st.default_width, |p| st.width(p));
        let (x, y) = self.pointer.get();
        Some(Cursor { x, y, size: brush_px(width) })
    }
}

fn pen_pressure(g: &gtk::GestureStylus) -> f64 {
    g.axis(gdk::AxisUse::Pressure).unwrap_or(0.5)
}

/// The flipped end of the pen reports itself as an eraser tool.
fn pen_is_eraser(g: &gtk::GestureStylus) -> bool {
    g.device_tool().map(|t| t.tool_type()) == Some(gdk::DeviceToolType::Eraser)
}

fn is_pen_device(d: &gdk::Device) -> bool {
    d.source() == gdk::InputSource::Pen
}

fn build_ui(app: &gtk::Application) {
    let area = gtk::DrawingArea::new();
    area.set_hexpand(true);
    area.set_vexpand(true);

    let input = Rc::new(Input {
        canvas: RefCell::new(Canvas::new()),
        area: area.clone(),
        mode: Cell::new(Mode::Idle),
        space: Cell::new(false),
        pan_from: Cell::new((0.0, 0.0, 0.0, 0.0)),
        pointer: Cell::new((0.0, 0.0)),
        inside: Cell::new(false),
        hover_eraser: Cell::new(false),
        stroke_tool: Cell::new(Tool::Pen),
        pressure: Cell::new(0.0),
    });
    input.refresh_cursor();

    {
        let input = input.clone();
        area.set_draw_func(move |_, cr, w, h| {
            let mut c = input.canvas.borrow_mut();
            c.ensure_view(w, h);
            let cursor = input.cursor(&c);
            c.render(cr, cursor);
        });
    }

    // ---- Pen / tablet ------------------------------------------------------
    let stylus = gtk::GestureStylus::new();
    {
        let input = input.clone();
        stylus.connect_proximity(move |g, x, y| {
            input.hover_eraser.set(pen_is_eraser(g));
            input.hover(x, y);
        });
    }
    {
        let input = input.clone();
        stylus.connect_down(move |g, x, y| {
            let eraser = pen_is_eraser(g);
            input.hover_eraser.set(eraser);
            input.down(x, y, Some(pen_pressure(g)), eraser);
        });
    }
    {
        let input = input.clone();
        stylus.connect_motion(move |g, x, y| input.motion(x, y, Some(pen_pressure(g))));
    }
    {
        let input = input.clone();
        stylus.connect_up(move |_, _, _| input.up());
    }
    area.add_controller(stylus);

    // ---- Mouse, left button: draw (pens skipped so strokes never double up) --
    let drag = gtk::GestureDrag::new();
    drag.set_button(gdk::BUTTON_PRIMARY);
    let origin = Rc::new(Cell::new((0.0_f64, 0.0_f64)));
    let active = Rc::new(Cell::new(false));
    {
        let (input, origin, active) = (input.clone(), origin.clone(), active.clone());
        drag.connect_drag_begin(move |g, x, y| {
            if g.device().map_or(false, |d| is_pen_device(&d)) {
                active.set(false);
                return;
            }
            active.set(true);
            origin.set((x, y));
            input.hover_eraser.set(false);
            input.down(x, y, None, false);
        });
    }
    {
        let (input, origin, active) = (input.clone(), origin.clone(), active.clone());
        drag.connect_drag_update(move |_, dx, dy| {
            if active.get() {
                let (ox, oy) = origin.get();
                input.motion(ox + dx, oy + dy, None);
            }
        });
    }
    {
        let (input, active) = (input.clone(), active.clone());
        drag.connect_drag_end(move |_, _, _| {
            if active.replace(false) {
                input.up();
            }
        });
    }
    area.add_controller(drag);

    // ---- Mouse, middle button (wheel click): pan ------------------------------
    // Also catches a pen's barrel button if your driver maps it to middle click.
    let mid = gtk::GestureDrag::new();
    mid.set_button(gdk::BUTTON_MIDDLE);
    let mid_origin = Rc::new(Cell::new((0.0_f64, 0.0_f64)));
    let mid_active = Rc::new(Cell::new(false));
    {
        let (input, origin, active) = (input.clone(), mid_origin.clone(), mid_active.clone());
        mid.connect_drag_begin(move |_, x, y| {
            origin.set((x, y));
            active.set(input.pan_down(x, y));
        });
    }
    {
        let (input, origin, active) = (input.clone(), mid_origin.clone(), mid_active.clone());
        mid.connect_drag_update(move |_, dx, dy| {
            if active.get() {
                let (ox, oy) = origin.get();
                input.motion(ox + dx, oy + dy, None);
            }
        });
    }
    {
        let (input, active) = (input.clone(), mid_active.clone());
        mid.connect_drag_end(move |_, _, _| {
            if active.replace(false) {
                input.up();
            }
        });
    }
    area.add_controller(mid);

    // ---- Hover tracking (brush cursor + zoom anchor) + scroll wheel zoom ----
    let motion = gtk::EventControllerMotion::new();
    {
        let input = input.clone();
        motion.connect_motion(move |ctrl, x, y| {
            // A mouse moving over the canvas clears a stale "flipped pen" hover.
            if ctrl.current_event_device().map_or(false, |d| !is_pen_device(&d)) {
                input.hover_eraser.set(false);
            }
            input.hover(x, y);
        });
    }
    {
        let input = input.clone();
        motion.connect_leave(move |_| input.leave());
    }
    area.add_controller(motion);

    let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
    {
        let input = input.clone();
        scroll.connect_scroll(move |_, _dx, dy| {
            input.zoom(dy);
            glib::Propagation::Stop
        });
    }
    area.add_controller(scroll);

    // ---- Keyboard: space-pan, view reset, undo / redo ------------------------
    let keys = gtk::EventControllerKey::new();
    {
        let input = input.clone();
        keys.connect_key_pressed(move |_, key, _, mods| {
            let ctrl = mods.contains(gdk::ModifierType::CONTROL_MASK);
            let shift = mods.contains(gdk::ModifierType::SHIFT_MASK);

            if !ctrl {
                if key == gdk::Key::space {
                    input.space.set(true);
                    input.refresh_cursor();
                    return glib::Propagation::Stop;
                }
                if key == gdk::Key::Home {
                    input.reset_view();
                    return glib::Propagation::Stop;
                }
                return glib::Propagation::Proceed;
            }

            match key.to_lower() {
                gdk::Key::z if shift => input.history(true),
                gdk::Key::z => input.history(false),
                gdk::Key::y => input.history(true),
                _ => return glib::Propagation::Proceed,
            }
            glib::Propagation::Stop
        });
    }
    {
        let input = input.clone();
        keys.connect_key_released(move |_, key, _, _| {
            if key == gdk::Key::space {
                input.space.set(false);
                input.refresh_cursor();
            }
        });
    }

    let window = gtk::ApplicationWindow::builder()
        .application(app)
        .title("ink")
        .default_width(1280)
        .default_height(800)
        .child(&area)
        .build();
    window.add_controller(keys);
    window.present();
}

fn main() -> glib::ExitCode {
    let app = gtk::Application::builder()
        .application_id("dev.barebones.ink")
        .build();
    app.connect_activate(build_ui);
    app.run()
}
