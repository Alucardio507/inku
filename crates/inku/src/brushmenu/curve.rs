//! A response-curve editor: the curve a sensor goes through (`dynamics::Curve`), drawn as the
//! engine evaluates it, with its points to drag. A click on empty space adds a point there (a
//! curve that was a formula becomes points first, sampled from it), a double-click or right-click
//! on a point removes it (two always stay), and a point is dragged no further than its
//! neighbours, so the curve keeps rising left to right.

use inku_brush::dynamics::{Curve, Points, MAX_POINTS};
use gtk4 as gtk;
use gtk::{cairo, gdk, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Room around the graph (px), so the points at its edges can be grabbed.
const PAD: f64 = 9.0;
/// How near (px) a press must be to grab a point.
const GRAB: f64 = 11.0;
/// Nearest two points may come in x.
const MIN_DX: f64 = 0.01;

pub(super) struct CurveEditor {
    pub(super) area: gtk::DrawingArea,
    curve: Cell<Curve>,
    /// What `Curve::Default` stands for here (the size target's gamma, else 1).
    gamma: Cell<f64>,
    on_change: RefCell<Option<Box<dyn Fn(Curve)>>>,
}

/// The points of `curve`, as points (a formula sampled at five places).
fn as_points(curve: Curve, gamma: f64) -> Vec<(f64, f64)> {
    match curve {
        Curve::Points(p) => p.points().iter().map(|p| (p[0], p[1])).collect(),
        Curve::Linear => vec![(0.0, 0.0), (1.0, 1.0)],
        other => (0..5).map(|i| i as f64 / 4.0).map(|x| (x, other.eval(x, gamma))).collect(),
    }
}

/// `pts` with a point added at (x, y), keeping them in order; None if full or too close to one.
fn with_point(pts: &[(f64, f64)], x: f64, y: f64) -> Option<(Vec<(f64, f64)>, usize)> {
    if pts.len() >= MAX_POINTS || pts.iter().any(|p| (p.0 - x).abs() < MIN_DX) {
        return None;
    }
    let at = pts.iter().position(|p| p.0 > x).unwrap_or(pts.len());
    let mut v = pts.to_vec();
    v.insert(at, (x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)));
    Some((v, at))
}

/// `pts` with point `i` moved towards (x, y): no further than its neighbours in x.
fn moved(pts: &[(f64, f64)], i: usize, x: f64, y: f64) -> Vec<(f64, f64)> {
    let lo = if i == 0 { 0.0 } else { pts[i - 1].0 + MIN_DX };
    let hi = if i + 1 == pts.len() { 1.0 } else { pts[i + 1].0 - MIN_DX };
    let mut v = pts.to_vec();
    v[i] = (x.clamp(lo, hi.max(lo)), y.clamp(0.0, 1.0));
    v
}

impl CurveEditor {
    pub(super) fn new() -> Rc<CurveEditor> {
        let area = gtk::DrawingArea::new();
        area.set_content_height(132);
        area.set_hexpand(true);
        let me = Rc::new(CurveEditor { area, curve: Cell::new(Curve::Linear), gamma: Cell::new(1.0), on_change: RefCell::new(None) });
        let weak = Rc::downgrade(&me);
        crate::theme::redraw_with(&me.area);
        me.area.set_draw_func(move |a, cr, w, h| {
            if let Some(me) = weak.upgrade() {
                me.draw(cr, w as f64, h as f64, a.is_sensitive());
            }
        });

        // The point being dragged and where the drag began (GTK reports offsets from the press).
        let grab: Rc<Cell<Option<usize>>> = Rc::new(Cell::new(None));
        let start = Rc::new(Cell::new((0.0, 0.0)));
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        {
            let (weak, grab, start) = (Rc::downgrade(&me), grab.clone(), start.clone());
            drag.connect_drag_begin(move |_, x, y| {
                let Some(me) = weak.upgrade() else { return };
                start.set((x, y));
                let pts = as_points(me.curve.get(), me.gamma.get());
                if let Some(i) = me.nearest(&pts, x, y) {
                    grab.set(Some(i));
                    return;
                }
                // Empty space: a new point there, held for dragging.
                let (u, v) = me.to_unit(x, y);
                grab.set(None);
                if let Some((pts, i)) = with_point(&pts, u, v) {
                    grab.set(Some(i));
                    me.change(&pts);
                }
            });
        }
        {
            let (weak, grab, start) = (Rc::downgrade(&me), grab.clone(), start.clone());
            drag.connect_drag_update(move |_, dx, dy| {
                let (Some(me), Some(i)) = (weak.upgrade(), grab.get()) else { return };
                let (x0, y0) = start.get();
                let (u, v) = me.to_unit(x0 + dx, y0 + dy);
                let pts = as_points(me.curve.get(), me.gamma.get());
                if i < pts.len() {
                    me.change(&moved(&pts, i, u, v));
                }
            });
        }
        drag.connect_drag_end(move |_, _, _| grab.set(None));
        me.area.add_controller(drag);

        let click = gtk::GestureClick::new();
        click.set_button(0);
        {
            let weak = Rc::downgrade(&me);
            click.connect_pressed(move |g, n, x, y| {
                let Some(me) = weak.upgrade() else { return };
                let remove = n == 2 || g.current_button() == gdk::BUTTON_SECONDARY;
                if !remove {
                    return;
                }
                let pts = as_points(me.curve.get(), me.gamma.get());
                if let Some(i) = me.nearest(&pts, x, y)
                    && pts.len() > 2 {
                        let mut v = pts;
                        v.remove(i);
                        me.change(&v);
                    }
            });
        }
        me.area.add_controller(click);
        me
    }

    pub(super) fn connect(&self, f: impl Fn(Curve) + 'static) {
        *self.on_change.borrow_mut() = Some(Box::new(f));
    }

    /// Show this curve (does not call the change handler).
    pub(super) fn set(&self, curve: Curve, gamma: f64) {
        self.curve.set(curve);
        self.gamma.set(gamma);
        self.area.queue_draw();
    }

    fn change(&self, pts: &[(f64, f64)]) {
        let curve = Curve::Points(Points::new(pts));
        self.curve.set(curve);
        self.area.queue_draw();
        if let Some(f) = self.on_change.borrow().as_ref() {
            f(curve);
        }
    }

    fn graph(&self) -> (f64, f64, f64, f64) {
        let (w, h) = (self.area.width() as f64, self.area.height() as f64);
        (PAD, PAD, (w - 2.0 * PAD).max(1.0), (h - 2.0 * PAD).max(1.0))
    }

    fn to_unit(&self, x: f64, y: f64) -> (f64, f64) {
        let (gx, gy, gw, gh) = self.graph();
        (((x - gx) / gw).clamp(0.0, 1.0), (1.0 - (y - gy) / gh).clamp(0.0, 1.0))
    }

    fn to_px(&self, u: f64, v: f64) -> (f64, f64) {
        let (gx, gy, gw, gh) = self.graph();
        (gx + u * gw, gy + (1.0 - v) * gh)
    }

    /// The point within grabbing distance of (x, y), the nearest one (only a drawn curve has
    /// points to grab).
    fn nearest(&self, pts: &[(f64, f64)], x: f64, y: f64) -> Option<usize> {
        if !matches!(self.curve.get(), Curve::Points(_)) {
            return None;
        }
        pts.iter()
            .enumerate()
            .map(|(i, p)| {
                let (px, py) = self.to_px(p.0, p.1);
                (i, (px - x).hypot(py - y))
            })
            .filter(|(_, d)| *d <= GRAB)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    }

    fn draw(&self, cr: &cairo::Context, _w: f64, _h: f64, enabled: bool) {
        let theme = crate::theme::now();
        let dim = if enabled { 1.0 } else { 0.35 };
        let (gx, gy, gw, gh) = self.graph();
        crate::theme::set_source(cr, theme.text, 0.06 * dim);
        cr.rectangle(gx, gy, gw, gh);
        let _ = cr.fill();
        cr.set_line_width(1.0);
        crate::theme::set_source(cr, theme.text, 0.08 * dim);
        for k in 1..4 {
            let t = k as f64 / 4.0;
            cr.move_to(gx + t * gw, gy);
            cr.line_to(gx + t * gw, gy + gh);
            cr.move_to(gx, gy + t * gh);
            cr.line_to(gx + gw, gy + t * gh);
        }
        let _ = cr.stroke();
        crate::theme::set_source(cr, theme.text, 0.12 * dim);
        cr.set_dash(&[3.0, 3.0], 0.0);
        cr.move_to(gx, gy + gh);
        cr.line_to(gx + gw, gy);
        let _ = cr.stroke();
        cr.set_dash(&[], 0.0);

        let (curve, gamma) = (self.curve.get(), self.gamma.get());
        crate::theme::set_source(cr, theme.accent, dim);
        cr.set_line_width(2.0);
        cr.set_line_join(cairo::LineJoin::Round);
        let n = (gw as usize).max(2);
        for i in 0..=n {
            let u = i as f64 / n as f64;
            let (x, y) = self.to_px(u, curve.eval(u, gamma));
            if i == 0 { cr.move_to(x, y) } else { cr.line_to(x, y) }
        }
        let _ = cr.stroke();
        if let Curve::Points(p) = curve {
            for pt in p.points() {
                let (x, y) = self.to_px(pt[0], pt[1]);
                cr.set_source_rgba(0.0, 0.0, 0.0, 0.35 * dim);
                cr.arc(x, y + 1.0, 5.5, 0.0, std::f64::consts::TAU);
                let _ = cr.fill();
                crate::theme::set_source(cr, theme.knob, dim);
                cr.arc(x, y, 5.0, 0.0, std::f64::consts::TAU);
                let _ = cr.fill();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formulas_become_points_on_the_same_curve() {
        for curve in [Curve::Linear, Curve::Default, Curve::Power(2.0), Curve::Power(0.5)] {
            let pts = as_points(curve, 1.4);
            let drawn = Curve::Points(Points::new(&pts));
            for &(x, y) in &pts {
                assert!((curve.eval(x, 1.4) - y).abs() < 1e-12);
                assert!((drawn.eval(x, 1.4) - y).abs() < 1e-12, "{curve:?} passes through its samples");
            }
        }
    }

    #[test]
    fn points_stay_in_order_and_within_the_limit() {
        let pts = vec![(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)];
        let (v, i) = with_point(&pts, 0.25, 0.7).unwrap();
        assert_eq!((v[i], i), ((0.25, 0.7), 1));
        assert!(with_point(&pts, 0.505, 0.1).is_none(), "too close to a point");
        let full: Vec<(f64, f64)> = (0..MAX_POINTS).map(|k| (k as f64 / (MAX_POINTS - 1) as f64, 0.5)).collect();
        assert!(with_point(&full, 0.07, 0.2).is_none(), "full");
        // A point dragged past its neighbour stops short of it.
        let m = moved(&pts, 1, 1.4, -2.0);
        assert!(m[1].0 < 1.0 && m[1].0 >= 0.98 && m[1].1 == 0.0, "{m:?}");
        let m = moved(&pts, 0, 0.8, 0.3);
        assert!(m[0].0 < 0.5, "{m:?}");
    }
}
