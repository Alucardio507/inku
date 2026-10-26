//! Canvas model:
//!
//!   base    - pixels of every stroke older than the undo window (flattened)
//!   history - the last HISTORY_LIMIT strokes, as vector data (undoable)
//!   redo    - strokes that were undone
//!   live    - base + history replayed (+ the stroke in progress)
//!   view    - zoom / pan camera
//!
//! The document is a fixed-size pixel grid (CANVAS_W x CANVAS_H), drawn to
//! the screen with nearest-neighbour filtering.

use crate::{stroke::Stroke, tool::Tool, view::View};
use gtk4::cairo::{self, Antialias, Context, ImageSurface, Operator};
use std::collections::VecDeque;

// Cairo picks up trait-based pattern methods (set_filter) through this glob
// regardless of the cairo-rs version's trait layout.
#[allow(unused_imports)]
use gtk4::cairo::*;

pub const CANVAS_W: i32 = 2048;
pub const CANVAS_H: i32 = 2048;
pub const HISTORY_LIMIT: usize = 200;

/// Brush cursor to draw: screen position + brush side length in canvas pixels.
#[derive(Clone, Copy)]
pub struct Cursor {
    pub x: f64,
    pub y: f64,
    pub size: f64,
}

pub struct Canvas {
    /// The tool used when the pen's eraser end isn't active. A toolbar sets this.
    pub tool: Tool,
    pub view: View,
    view_ready: bool,
    base: ImageSurface,
    live: ImageSurface,
    history: VecDeque<Stroke>,
    redo: Vec<Stroke>,
    current: Option<Stroke>,
}

fn blank() -> ImageSurface {
    // New image surfaces start fully transparent.
    ImageSurface::create(cairo::Format::ARgb32, CANVAS_W, CANVAS_H).expect("create surface")
}

impl Canvas {
    pub fn new() -> Self {
        Self {
            tool: Tool::Pen,
            view: View::new(),
            view_ready: false,
            base: blank(),
            live: blank(),
            history: VecDeque::new(),
            redo: Vec::new(),
            current: None,
        }
    }

    /// Centre the canvas the first time we know the widget size.
    pub fn ensure_view(&mut self, w: i32, h: i32) {
        if !self.view_ready && w > 0 && h > 0 {
            self.reset_view(w, h);
            self.view_ready = true;
        }
    }

    pub fn reset_view(&mut self, w: i32, h: i32) {
        self.view.zoom = 1.0;
        self.view.center(w as f64, h as f64, CANVAS_W as f64, CANVAS_H as f64);
    }

    /// Backdrop + paper + ink (transformed by the view), then the brush cursor.
    pub fn render(&self, cr: &Context, cursor: Option<Cursor>) {
        cr.set_source_rgb(0.13, 0.13, 0.14);
        let _ = cr.paint();

        let v = &self.view;
        let _ = cr.save();
        cr.translate(v.ox, v.oy);
        cr.scale(v.zoom, v.zoom);
        cr.set_antialias(Antialias::None); // crisp canvas edges

        let (cw, ch) = (CANVAS_W as f64, CANVAS_H as f64);
        cr.set_source_rgb(1.0, 1.0, 1.0);
        cr.rectangle(0.0, 0.0, cw, ch);
        let _ = cr.fill();

        let _ = cr.set_source_surface(&self.live, 0.0, 0.0);
        // Nearest neighbour when magnifying; smooth when zoomed out so the
        // overview doesn't shimmer.
        let filter = if v.zoom >= 1.0 { Filter::Nearest } else { Filter::Good };
        cr.source().set_filter(filter);
        cr.rectangle(0.0, 0.0, cw, ch);
        let _ = cr.fill();
        let _ = cr.restore();

        if let Some(c) = cursor {
            self.draw_cursor(cr, c);
        }
    }

    /// The cursor is the exact footprint of the next stamp, outlined just
    /// outside the brush, plus the centre pixel. Drawn with the Difference
    /// operator against white, i.e. the colour inverse of whatever is behind it.
    fn draw_cursor(&self, cr: &Context, c: Cursor) {
        let v = &self.view;
        let (cx, cy) = v.to_canvas(c.x, c.y);

        // Same snapping as Stroke::paint_from, so the outline is pixel-true.
        let rx = (cx - c.size * 0.5).round();
        let ry = (cy - c.size * 0.5).round();
        let x0 = (v.ox + rx * v.zoom).round();
        let y0 = (v.oy + ry * v.zoom).round();
        let x1 = (v.ox + (rx + c.size) * v.zoom).round();
        let y1 = (v.oy + (ry + c.size) * v.zoom).round();

        cr.set_antialias(Antialias::None);
        cr.set_operator(Operator::Difference);
        cr.set_source_rgb(1.0, 1.0, 1.0);

        // Outline in the 1px ring just outside the footprint.
        cr.set_line_width(1.0);
        cr.rectangle(x0 - 0.5, y0 - 0.5, (x1 - x0) + 1.0, (y1 - y0) + 1.0);
        let _ = cr.stroke();

        // Centre pixel (at least 2 screen px so it stays visible when zoomed out).
        let (px, py) = (cx.floor(), cy.floor());
        let cx0 = (v.ox + px * v.zoom).round();
        let cy0 = (v.oy + py * v.zoom).round();
        let cx1 = (v.ox + (px + 1.0) * v.zoom).round();
        let cy1 = (v.oy + (py + 1.0) * v.zoom).round();
        if cx1 - cx0 >= 2.0 && cy1 - cy0 >= 2.0 {
            cr.rectangle(cx0, cy0, cx1 - cx0, cy1 - cy0);
        } else {
            cr.rectangle(c.x.round() - 1.0, c.y.round() - 1.0, 2.0, 2.0);
        }
        let _ = cr.fill();
    }

    // ---- stroking (canvas-space coordinates) -------------------------------

    pub fn begin(&mut self, tool: Tool, x: f64, y: f64, pressure: f64) {
        self.end(); // commit any stroke left dangling
        let mut s = Stroke::new(tool);
        if let Some(i) = s.push(x, y, pressure) {
            self.paint_live(&s, i);
        }
        self.current = Some(s);
    }

    pub fn extend(&mut self, x: f64, y: f64, pressure: f64) {
        let Some(mut s) = self.current.take() else { return };
        if let Some(i) = s.push(x, y, pressure) {
            self.paint_live(&s, i);
        }
        self.current = Some(s);
    }

    pub fn end(&mut self) {
        let Some(s) = self.current.take() else { return };
        self.redo.clear(); // a new stroke invalidates the redo branch
        self.history.push_back(s);
        while self.history.len() > HISTORY_LIMIT {
            if let Some(old) = self.history.pop_front() {
                self.bake(&old);
            }
        }
    }

    // ---- history ----------------------------------------------------------

    pub fn undo(&mut self) -> bool {
        if self.current.is_some() {
            return false;
        }
        match self.history.pop_back() {
            Some(s) => {
                self.redo.push(s);
                self.rebuild();
                true
            }
            None => false,
        }
    }

    pub fn redo(&mut self) -> bool {
        if self.current.is_some() {
            return false;
        }
        match self.redo.pop() {
            Some(s) => {
                self.paint_live(&s, 0); // cheap: just draw it on top
                self.history.push_back(s);
                true
            }
            None => false,
        }
    }

    // ---- internals --------------------------------------------------------

    fn paint_live(&self, s: &Stroke, from: usize) {
        let cr = Context::new(&self.live).expect("cairo context");
        s.paint_from(&cr, from);
    }

    /// Flatten a stroke that fell out of the undo window into the base layer.
    fn bake(&self, s: &Stroke) {
        let cr = Context::new(&self.base).expect("cairo context");
        s.paint_from(&cr, 0);
    }

    /// live = base + all strokes in history.
    fn rebuild(&self) {
        let cr = Context::new(&self.live).expect("cairo context");
        cr.set_operator(Operator::Source); // replaces everything, no clear needed
        let _ = cr.set_source_surface(&self.base, 0.0, 0.0);
        let _ = cr.paint();
        for s in &self.history {
            s.paint_from(&cr, 0);
        }
    }
}
