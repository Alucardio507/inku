//! The brush editor's own widgets: a slider with two thumbs (`Range`), titled sliders and
//! switches, and joined radio buttons (`segmented`). They follow the editor's rule that setting a
//! control from the options never fights a drag in progress (`set_scale`, `set_switch`).

use gtk4 as gtk;
use gtk::{cairo, gdk, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

// ---- a slider with two thumbs ------------------------------------------------------------

/// Room at both ends of the track for the thumbs.
const PAD: f64 = 11.0;
/// Visible thumb radius and the slightly larger area that counts as grabbing a thumb.
const THUMB_RADIUS: f64 = 8.0;
const THUMB_HIT_RADIUS: f64 = 12.0;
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
    /// How the two values are written (a percentage unless `set_format` says otherwise).
    format: Cell<fn(f64) -> String>,
    on_change: RefCell<Option<Box<dyn Fn(f64, f64)>>>,
}

fn percent(v: f64) -> String {
    format!("{}%", (v * 100.0).round() as i64)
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
        row.append(&lo_label); // the left value on the left...
        row.append(&area);
        row.append(&hi_label); // ...the right value on the right
        let me = Rc::new(Range {
            row,
            area,
            lo_label,
            hi_label,
            lo: Cell::new(0.0),
            hi: Cell::new(1.0),
            format: Cell::new(percent),
            on_change: RefCell::new(None),
        });
        me.set(0.0, 1.0);

        let weak = Rc::downgrade(&me);
        crate::theme::redraw_with(&me.area);
        me.area.set_draw_func(move |a, cr, w, h| {
            if let Some(me) = weak.upgrade() {
                me.draw(cr, w as f64, h as f64, a.is_sensitive());
            }
        });

        // Which thumb is being dragged (0: none, 1: left, 2: right), and where the drag began.
        // GTK reports drag updates as offsets from the original press. Keep the pointer-to-thumb
        // offset when the press landed on a thumb; otherwise a click on the track centres the
        // nearest thumb on the pointer and dragging continues from that point.
        let (grab, from, grab_offset) = (Rc::new(Cell::new(0u8)), Rc::new(Cell::new(0.0)), Rc::new(Cell::new(0.0)));
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        {
            let (weak, grab, from, grab_offset) = (Rc::downgrade(&me), grab.clone(), from.clone(), grab_offset.clone());
            drag.connect_drag_begin(move |_, x, _| {
                let Some(me) = weak.upgrade() else { return };
                let width = me.area.width() as f64;
                let v = me.value_at(x);
                let (lo, hi) = (me.lo.get(), me.hi.get());
                let which = choose_thumb(v, lo, hi);
                let thumb_x = x_at_value(if which == 1 { lo } else { hi }, width);
                grab.set(which);
                from.set(x);
                let offset = x - thumb_x;
                if offset.abs() <= THUMB_HIT_RADIUS {
                    grab_offset.set(offset);
                } else {
                    grab_offset.set(0.0);
                    me.drag_to(which, v); // track press: click-to-set
                }
            });
        }
        {
            let (weak, grab, from, grab_offset) = (Rc::downgrade(&me), grab.clone(), from.clone(), grab_offset.clone());
            drag.connect_drag_update(move |_, dx, _| {
                if let Some(me) = weak.upgrade() {
                    let pointer_x = from.get() + dx - grab_offset.get();
                    me.drag_to(grab.get(), value_at_x(pointer_x, me.area.width() as f64));
                }
            });
        }
        {
            let grab = grab.clone();
            drag.connect_drag_end(move |_, _, _| grab.set(0));
        }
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
        let format = self.format.get();
        self.lo_label.set_text(&format(lo));
        self.hi_label.set_text(&format(hi.max(lo)));
        self.area.queue_draw();
    }

    /// Write the values with `f` from now on (a percentage by default).
    pub(super) fn set_format(&self, f: fn(f64) -> String) {
        self.format.set(f);
        self.set(self.lo.get(), self.hi.get());
    }

    /// The value (0..1) under x pixels from the left of the track area.
    fn value_at(&self, x: f64) -> f64 {
        value_at_x(x, self.area.width() as f64)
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
        crate::theme::set_source(cr, theme.text, 0.16 * dim); // the track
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

/// A title with its value on the right, over a 0-100 slider whose ends are named.
pub(super) fn slider_row(title: &str, low: &str, high: &str) -> (gtk::Box, gtk::Scale, gtk::Label) {
    let head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let name = gtk::Label::new(Some(title));
    name.set_xalign(0.0);
    name.set_hexpand(true);
    let value = gtk::Label::new(None);
    value.add_css_class("dim");
    head.append(&name);
    head.append(&value);
    let scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, 0.0, 100.0, 1.0);
    scale.set_draw_value(false);
    scale.set_round_digits(0);
    scale.add_css_class("ink-brush-slider");
    scale.set_focusable(false);
    crate::no_wheel::ignore_wheel(&scale);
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
    row.set_margin_start(44); // lined up with the track, not with the numbers
    row.set_margin_end(44);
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
    fn dragging_a_thumb_preserves_the_original_pointer_offset() {
        for width in [120.0, 240.0, 512.0] {
            let thumb = x_at_value(0.37, width);
            for pointer_offset in [-7.0, -2.0, 0.0, 3.0, 7.0] {
                let pointer_at_press = thumb + pointer_offset;
                let pointer_after = pointer_at_press + 18.0;
                let thumb_after = pointer_after - pointer_offset;
                let value = value_at_x(thumb_after, width);
                assert!((value - value_at_x(thumb + 18.0, width)).abs() < 1e-12);
            }
        }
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
