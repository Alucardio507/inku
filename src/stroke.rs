//! A stroke is recorded as data (canvas-space points + tool), never as pixels.
//! Live drawing and undo/redo replay share this exact drawing code.
//!
//! The brush is a hard square: no antialiasing, integer size, snapped to the
//! pixel grid, so strokes look the same at any zoom and replay identically.

use crate::tool::{brush_px, Tool};
use gtk4::cairo::{Antialias, Context};

#[derive(Clone, Copy)]
pub struct Point {
    pub x: f64,
    pub y: f64,
    pub p: f64, // smoothed pressure, 0..1
}

pub struct Stroke {
    pub tool: Tool,
    pts: Vec<Point>,
}

impl Stroke {
    pub fn new(tool: Tool) -> Self {
        Self { tool, pts: Vec::with_capacity(256) }
    }

    /// Records a sample. Returns its index, or None if it was a near-duplicate.
    pub fn push(&mut self, x: f64, y: f64, raw_pressure: f64) -> Option<usize> {
        let p = match self.pts.last() {
            Some(last) => {
                let (dx, dy) = (x - last.x, y - last.y);
                if dx * dx + dy * dy < 0.01 {
                    return None;
                }
                last.p * 0.5 + raw_pressure * 0.5
            }
            None => raw_pressure,
        };
        self.pts.push(Point { x, y, p });
        Some(self.pts.len() - 1)
    }

    /// Paints points `from..`: a square for point 0, then squares stamped
    /// along each segment densely enough to leave no gaps.
    pub fn paint_from(&self, cr: &Context, from: usize) {
        let st = self.tool.style();
        cr.set_antialias(Antialias::None);
        cr.set_operator(st.operator);
        cr.set_source_rgb(st.color.0, st.color.1, st.color.2);

        for i in from..self.pts.len() {
            let b = self.pts[i];
            if i == 0 {
                square(cr, b.x, b.y, st.width(b.p));
            } else {
                let a = self.pts[i - 1];
                let (dx, dy) = (b.x - a.x, b.y - a.y);
                let len = (dx * dx + dy * dy).sqrt();
                let (wa, wb) = (st.width(a.p), st.width(b.p));
                let step = (wa.min(wb) * 0.25).max(1.0);
                let n = (len / step).ceil().max(1.0) as usize;
                for k in 1..=n {
                    let t = k as f64 / n as f64;
                    square(cr, a.x + dx * t, a.y + dy * t, wa + (wb - wa) * t);
                }
            }
            let _ = cr.fill(); // one fill per segment: overlaps are free
        }
    }
}

fn square(cr: &Context, x: f64, y: f64, width: f64) {
    let s = brush_px(width);
    cr.rectangle((x - s * 0.5).round(), (y - s * 0.5).round(), s, s);
}
