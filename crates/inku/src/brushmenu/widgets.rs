//! The brush editor's own widgets: a slider with two thumbs (`Range`), titled sliders and
//! switches, and joined radio buttons (`segmented`). They follow the editor's rule that setting a
//! control from the options never fights a drag in progress (`set_scale`, `set_switch`).

use crate::slider::{self, Drag, Track};
use gtk4 as gtk;
use gtk::{cairo, gdk, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

// ---- a slider with two thumbs ------------------------------------------------------------

/// Room at both ends of the track for the thumbs.
const PAD: f64 = 11.0;
const THUMB_RADIUS: f64 = 8.0;
/// The thumbs never get closer than this (fraction of the whole range).
const MIN_GAP: f64 = 0.01;

/// The one track geometry used by drawing, hit testing and dragging. Keeping these calculations
/// together prevents the pointer mapping from drifting away from the centres drawn on screen.
fn track_geometry(width: f64) -> (f64, f64) {
    // Keep a non-zero mapping even when the popover is squeezed narrower than the thumb padding.
    let half = (width.max(1.0) - 1.0) * 0.5;
    let start = PAD.min(half);
    (start, (width - 2.0 * start).max(1.0))
}

fn value_at_x(x: f64, width: f64) -> f64 {
    let (start, span) = track_geometry(width);
    ((x - start) / span).clamp(0.0, 1.0)
}

fn x_at_value(value: f64, width: f64) -> f64 {
    let (start, span) = track_geometry(width);
    start + value.clamp(0.0, 1.0) * span
}

/// Pick the closest thumb. At an exact tie, use the side of the midpoint that was clicked.
fn choose_thumb(value: f64, lo: f64, hi: f64) -> u8 {
    let left = (value - lo).abs();
    let right = (value - hi).abs();
    if (left - right).abs() <= 1e-9 {
        if value <= (lo + hi) * 0.5 { 1 } else { 2 }
    } else if left < right {
        1
    } else {
        2
    }
}

/// `[ 20% ]  ----o=======o----  [ 80% ]`: two values between 0 and 1, the smaller on the left.
pub(super) struct Range {
    pub(super) row: gtk::Box,
    area: gtk::DrawingArea,
    lo_label: gtk::Label,
    hi_label: gtk::Label,
    lo: Cell<f64>,
    hi: Cell<f64>,
    /// What 1 is written as, and its unit (100% unless `set_unit` says otherwise).
    unit: Cell<(f64, &'static str)>,
    on_change: RefCell<Option<Box<dyn Fn(f64, f64)>>>,
}

/// `v` of `full` with its unit, to a tenth when it is not whole.
fn written(v: f64, (full, unit): (f64, &str)) -> String {
    format!("{}{unit}", (v * full * 10.0).round() / 10.0)
}

pub(super) fn percent(v: f64) -> String {
    written(v, (100.0, "%"))
}

impl Range {
    pub(super) fn new() -> Rc<Range> {
        let area = gtk::DrawingArea::new();
        area.set_content_height(26);
        area.set_content_width(120);
        area.set_hexpand(true);
        let label = |align: f32| {
            let l = gtk::Label::new(None);
            l.set_width_chars(4);
            l.set_xalign(align);
            l.add_css_class("range-value");
            l
        };
        let (lo_label, hi_label) = (label(0.0), label(1.0));
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        let me = Rc::new(Range {
            row,
            area,
            lo_label,
            hi_label,
            lo: Cell::new(0.0),
            hi: Cell::new(1.0),
            unit: Cell::new((100.0, "%")),
            on_change: RefCell::new(None),
        });
        me.set(0.0, 1.0);
        let number = |label: &gtk::Label, which: u8| {
            let weak = Rc::downgrade(&me);
            slider::typed(label, move |v| {
                if let Some(me) = weak.upgrade() {
                    me.drag_to(which, v / me.unit.get().0);
                }
            })
        };
        me.row.append(&number(&me.lo_label, 1)); // the left value on the left...
        me.row.append(&me.area);
        me.row.append(&number(&me.hi_label, 2)); // ...the right value on the right

        let weak = Rc::downgrade(&me);
        crate::theme::redraw_with(&me.area);
        me.area.set_draw_func(move |a, cr, w, h| {
            if let Some(me) = weak.upgrade() {
                me.draw(cr, w as f64, h as f64, a.is_sensitive());
            }
        });

        // Which thumb is being dragged (1: left, 2: right), and its drag.
        let held: Rc<Cell<Option<(u8, Drag)>>> = Rc::default();
        // A drag moves in whole units; any number can be typed.
        let whole = |me: &Range, v: f64| (v * me.unit.get().0).round() / me.unit.get().0;
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        {
            let (weak, held) = (Rc::downgrade(&me), held.clone());
            drag.connect_drag_begin(move |g, x, _| {
                let Some(me) = weak.upgrade() else { return };
                let width = me.area.width() as f64;
                let (lo, hi) = (me.lo.get(), me.hi.get());
                let which = choose_thumb(value_at_x(x, width), lo, hi);
                let (start, len) = track_geometry(width);
                let now = if which == 1 { lo } else { hi };
                let d = Drag::press(Track { start, len }, now, x, slider::shift(g));
                held.set(Some((which, d)));
                if d.value() != now {
                    me.drag_to(which, whole(&me, d.value()));
                }
            });
        }
        {
            let (weak, held) = (Rc::downgrade(&me), held.clone());
            drag.connect_drag_update(move |g, dx, dy| {
                let (Some(me), Some((which, mut d)), Some((x, y))) = (weak.upgrade(), held.get(), g.start_point()) else { return };
                d.move_to(x + dx, (y + dy - me.area.height() as f64 * 0.5).abs(), slider::shift(g));
                held.set(Some((which, d)));
                me.drag_to(which, whole(&me, d.value()));
            });
        }
        drag.connect_drag_end(move |_, _, _| held.set(None));
        me.area.add_controller(drag);
        me
    }

    pub(super) fn connect(&self, f: impl Fn(f64, f64) + 'static) {
        *self.on_change.borrow_mut() = Some(Box::new(f));
    }

    /// Show these values (does not call the change handler).
    pub(super) fn set(&self, lo: f64, hi: f64) {
        let (lo, hi) = (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0));
        self.lo.set(lo);
        self.hi.set(hi.max(lo));
        self.lo_label.set_text(&written(lo, self.unit.get()));
        self.hi_label.set_text(&written(hi.max(lo), self.unit.get()));
        self.area.queue_draw();
    }

    /// Write the values as shares of `full`, with `unit`, from now on (percentages by default).
    pub(super) fn set_unit(&self, full: f64, unit: &'static str) {
        self.unit.set((full, unit));
        self.set(self.lo.get(), self.hi.get());
    }

    /// Move thumb `which` to `v` (it stops at the other one) and tell whoever listens.
    fn drag_to(&self, which: u8, v: f64) {
        let (mut lo, mut hi) = (self.lo.get(), self.hi.get());
        match which {
            1 => lo = v.min(hi - MIN_GAP).max(0.0),
            2 => hi = v.max(lo + MIN_GAP).min(1.0),
            _ => return,
        }
        self.set(lo, hi);
        if let Some(f) = self.on_change.borrow().as_ref() {
            f(self.lo.get(), self.hi.get());
        }
    }

    fn draw(&self, cr: &cairo::Context, w: f64, h: f64, enabled: bool) {
        let theme = crate::theme::now();
        let dim = if enabled { 1.0 } else { 0.35 };
        let y = h * 0.5;
        let (x_lo, x_hi) = (x_at_value(self.lo.get(), w), x_at_value(self.hi.get(), w));
        let (track_start, track_span) = track_geometry(w);
        cr.set_line_cap(cairo::LineCap::Round);
        cr.set_line_width(6.0);
        crate::theme::set_source(cr, theme.well, 0.24 * dim); // the track
        cr.move_to(track_start, y);
        cr.line_to(track_start + track_span, y);
        let _ = cr.stroke();
        crate::theme::set_source(cr, theme.accent, dim); // the chosen part
        cr.move_to(x_lo, y);
        cr.line_to(x_hi, y);
        let _ = cr.stroke();
        for x in [x_lo, x_hi] {
            cr.set_source_rgba(0.0, 0.0, 0.0, 0.35 * dim); // a little shadow
            cr.arc(x, y + 1.0, THUMB_RADIUS + 0.5, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
            crate::theme::set_source(cr, theme.knob, dim);
            cr.arc(x, y, THUMB_RADIUS, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
        }
    }
}

/// A title over a row of joined buttons of which exactly one is on (radio buttons that look like
/// one switch with several positions), one per (label, tooltip).
pub(super) fn segmented(title: &str, items: &[(&str, &str)]) -> (gtk::Box, Vec<gtk::ToggleButton>) {
    let name = gtk::Label::new(Some(title));
    name.set_xalign(0.0);
    let segments = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    segments.add_css_class("ink-segmented");
    segments.set_homogeneous(true);
    let mut buttons: Vec<gtk::ToggleButton> = Vec::new();
    for (label, tip) in items {
        let b = gtk::ToggleButton::with_label(label);
        b.set_focusable(false);
        b.set_tooltip_text(Some(tip));
        if let Some(first) = buttons.first() {
            b.set_group(Some(first));
        }
        segments.append(&b);
        buttons.push(b);
    }
    let col = gtk::Box::new(gtk::Orientation::Vertical, 4);
    col.append(&name);
    col.append(&segments);
    (col, buttons)
}

/// The step of a slider whose value is not simply its position: fine enough for every number shown.
pub(super) const CURVED: f64 = 0.1;

/// A title with its value on the right, over a 0-100 slider (moving in `step`s) whose ends are
/// named. The value can be typed: `place` is where on the slider the number shown belongs.
pub(super) fn slider_row(title: &str, low: &str, high: &str, step: f64, place: impl Fn(f64) -> f64 + 'static) -> (gtk::Box, gtk::Scale, gtk::Label) {
    let head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let name = gtk::Label::new(Some(title));
    name.set_xalign(0.0);
    name.set_hexpand(true);
    let value = gtk::Label::new(None);
    value.add_css_class("dim");
    head.append(&name);
    value.set_xalign(1.0);
    let scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, 0.0, 100.0, step);
    scale.set_draw_value(false);
    head.append(&slider::typed(&value, {
        let scale = scale.downgrade();
        move |v| {
            if let Some(scale) = scale.upgrade() {
                scale.set_value(place(v));
            }
        }
    }));
    scale.add_css_class("ink-brush-slider");
    scale.set_focusable(false);
    slider::precise(&scale, step, Vec::new(), 0.0);
    scale.add_mark(0.0, gtk::PositionType::Bottom, Some(low));
    scale.add_mark(100.0, gtk::PositionType::Bottom, Some(high));
    let col = gtk::Box::new(gtk::Orientation::Vertical, 2);
    col.append(&head);
    col.append(&scale);
    (col, scale, value)
}

/// Move a slider only if it is really somewhere else. Writing the value back while it is being
/// dragged made the thumb fight the pointer.
pub(super) fn set_scale(scale: &gtk::Scale, v: f64) {
    if (scale.value() - v).abs() > 1e-6 {
        scale.set_value(v);
    }
}

/// Flip a switch only if it is not already in that position (setting it to what it shows
/// would still interrupt a click that is in progress).
pub(super) fn set_switch(sw: &gtk::Switch, on: bool) {
    if sw.is_active() != on {
        sw.set_active(on);
    }
}

/// A title with a switch on the right.
pub(super) fn switch_row(title: &str) -> (gtk::Box, gtk::Switch) {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let name = gtk::Label::new(Some(title));
    name.set_xalign(0.0);
    name.set_hexpand(true);
    let sw = gtk::Switch::new();
    sw.set_valign(gtk::Align::Center);
    sw.set_focusable(false);
    row.append(&name);
    row.append(&sw);
    (row, sw)
}

/// Two captions under a range, one at each end ("light touch" ... "hard touch"); the labels are
/// returned so they can say what the ends mean for the input at hand.
pub(super) fn captions(lo: &str, hi: &str) -> (gtk::Box, gtk::Label, gtk::Label) {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    let (a, b) = (gtk::Label::new(Some(lo)), gtk::Label::new(Some(hi)));
    for l in [&a, &b] {
        l.add_css_class("dim");
    }
    a.set_xalign(0.0);
    a.set_hexpand(true);
    b.set_xalign(1.0);
    row.append(&a);
    row.append(&b);
    row.set_margin_start(71); // lined up with the track, not with the numbers
    row.set_margin_end(71);
    (row, a, b)
}

/// A small heading over a group of rows.
pub(super) fn section(title: &str) -> gtk::Label {
    let l = gtk::Label::new(Some(title));
    l.set_xalign(0.0);
    l.add_css_class("ink-section");
    l
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_mapping_uses_the_same_track_geometry_in_both_directions() {
        for width in [1.0, 10.0, 24.0, 120.0, 240.0, 512.0] {
            assert!((value_at_x(x_at_value(0.0, width), width)).abs() < 1e-12);
            assert!((value_at_x(x_at_value(1.0, width), width) - 1.0).abs() < 1e-12);
            for value in [0.0, 0.01, 0.125, 0.5, 0.875, 0.99, 1.0] {
                let roundtrip = value_at_x(x_at_value(value, width), width);
                assert!((roundtrip - value).abs() < 1e-12, "width={width}, value={value}, got={roundtrip}");
            }
        }
    }

    #[test]
    fn a_value_is_written_to_a_tenth_only_when_it_is_not_whole() {
        assert_eq!([0.29, 0.125, 1.0].map(percent), ["29%", "12.5%", "100%"]);
        assert_eq!(written(0.25, (360.0, "°")), "90°");
    }

    #[test]
    fn close_handles_choose_the_nearest_side_consistently() {
        assert_eq!(choose_thumb(0.200, 0.20, 0.21), 1);
        assert_eq!(choose_thumb(0.210, 0.20, 0.21), 2);
        assert_eq!(choose_thumb(0.205, 0.20, 0.21), 1); // exact tie resolves left
        assert_eq!(choose_thumb(0.75, 0.20, 0.80), 2);
        assert_eq!(choose_thumb(0.25, 0.20, 0.80), 1);
    }
}
