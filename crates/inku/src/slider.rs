//! Exact sliders, one behaviour for all of them: the drag every slider uses (`Drag`; `precise` puts
//! it on a `gtk::Scale`), and numbers beside a slider that can be clicked and typed (`typed`).
//!
//! * Press on the knob and it stays under the pointer where it was grabbed (no jump); press on the
//!   track and the knob's middle goes to the pointer.
//! * Fine values: hold Shift, or pull the pointer away from the track (which a pen can do too). The
//!   knob then moves up to ten times slower, from where it is.

use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use inku_core::calc;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// The slowest a knob moves, as a share of the pointer's speed.
pub const FINE: f64 = 0.1;

/// A drag slows down from this far beside the track (px; nearer is an ordinary unsteady hand)...
const PULL_FROM: f64 = 40.0;
/// ...and is at its slowest from here.
const PULL_TO: f64 = 160.0;

/// A press this close to the knob's middle takes hold of the knob (px).
const GRAB: f64 = 10.0;

/// How fast the knob moves (share of the pointer's speed), `away` px beside the track.
fn speed(shift: bool, away: f64) -> f64 {
    if shift {
        return FINE;
    }
    FINE.powf(((away - PULL_FROM) / (PULL_TO - PULL_FROM)).clamp(0.0, 1.0))
}

/// Is Shift down in the event `g` is handling?
pub fn shift(g: &gtk::GestureDrag) -> bool {
    g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK)
}

/// Where the knob's middle can go: the position of the low end along the slider, and the distance
/// from there to the high end (px; negative when the slider grows up or to the left).
#[derive(Clone, Copy)]
pub struct Track {
    pub start: f64,
    pub len: f64,
}

/// A knob in hand. Values are shares of the whole range (0..1).
#[derive(Clone, Copy)]
pub struct Drag {
    track: Track,
    /// Where the knob would be if the track had no ends.
    raw: f64,
    /// The pointer's last position along the track.
    at: f64,
}

impl Drag {
    /// The pointer goes down at `at`, with the knob at `value`.
    pub fn press(track: Track, value: f64, at: f64, shift: bool) -> Drag {
        let on_knob = (at - (track.start + value * track.len)).abs() <= GRAB;
        let raw = if on_knob || shift { value } else { (at - track.start) / track.len };
        Drag { track, raw, at }
    }

    /// The value the knob is at.
    pub fn value(&self) -> f64 {
        self.raw.clamp(0.0, 1.0)
    }

    /// The pointer moves to `at`, `away` px beside the track. True when it is a fine move.
    pub fn move_to(&mut self, at: f64, away: f64, shift: bool) -> bool {
        let speed = speed(shift, away);
        let fine = speed < 1.0;
        if fine {
            self.raw = self.value(); // (or an overshot end would take ten times as long to come back from)
        }
        self.raw += (at - self.at) / self.track.len * speed;
        self.at = at;
        fine
    }
}

/// The scale's own track, in its coordinates. GTK keeps the whole knob inside the trough.
fn track(scale: &gtk::Scale) -> Option<Track> {
    fn find(w: &gtk::Widget, name: &str) -> Option<gtk::Widget> {
        let mut child = w.first_child();
        while let Some(c) = child {
            if c.css_name() == name {
                return Some(c);
            }
            if let Some(found) = find(&c, name) {
                return Some(found);
            }
            child = c.next_sibling();
        }
        None
    }
    let trough = find(scale.upcast_ref(), "trough")?;
    let bounds = trough.compute_bounds(scale)?;
    let knob = find(&trough, "slider");
    let (from, whole, knob) = if vertical(scale) {
        (bounds.y(), bounds.height(), knob.map_or(18, |k| k.height()))
    } else {
        (bounds.x(), bounds.width(), knob.map_or(18, |k| k.width()))
    };
    let (start, len) = (from as f64 + knob as f64 * 0.5, whole as f64 - knob as f64);
    if len <= 1.0 {
        return None;
    }
    Some(if scale.is_inverted() { Track { start: start + len, len: -len } } else { Track { start, len } })
}

fn vertical(scale: &gtk::Scale) -> bool {
    scale.orientation() == gtk::Orientation::Vertical
}

/// GTK's own drag and wheel on `scale` replaced by the exact ones (see the top of the file).
/// Values land on `step`; an ordinary drag sticks to `points` when within `reach` of one, a fine
/// one does not. The wheel changes nothing (`no_wheel`).
pub fn precise(scale: &gtk::Scale, step: f64, points: Vec<f64>, reach: f64) {
    let put = move |scale: &gtk::Scale, share: f64, fine: bool| {
        let adj = scale.adjustment();
        let (lo, hi) = (adj.lower(), adj.upper());
        let v = (lo + (share * (hi - lo) / step).round() * step).clamp(lo, hi);
        let v = if fine { v } else { points.iter().copied().find(|p| (v - p).abs() <= reach).unwrap_or(v) };
        if adj.value() != v {
            adj.set_value(v);
        }
    };
    let put = Rc::new(put);
    let drag: Rc<Cell<Option<Drag>>> = Rc::new(Cell::new(None));
    let gesture = gtk::GestureDrag::new();
    gesture.set_button(gdk::BUTTON_PRIMARY);
    // (Capture: it runs before GTK's own range gestures, and claiming the press keeps them out.)
    gesture.set_propagation_phase(gtk::PropagationPhase::Capture);
    {
        let (drag, scale, put) = (drag.clone(), scale.downgrade(), put.clone());
        gesture.connect_drag_begin(move |g, x, y| {
            let Some(scale) = scale.upgrade() else { return };
            let Some(track) = track(&scale) else { return };
            g.set_state(gtk::EventSequenceState::Claimed);
            scale.grab_focus();
            let adj = scale.adjustment();
            let now = (adj.value() - adj.lower()) / (adj.upper() - adj.lower()).max(f64::MIN_POSITIVE);
            let d = Drag::press(track, now, if vertical(&scale) { y } else { x }, shift(g));
            if d.value() != now {
                put(&scale, d.value(), false);
            }
            drag.set(Some(d));
        });
    }
    {
        let (drag, scale) = (drag.clone(), scale.downgrade());
        gesture.connect_drag_update(move |g, dx, dy| {
            let (Some(scale), Some(mut d), Some((x, y))) = (scale.upgrade(), drag.get(), g.start_point()) else { return };
            let (x, y) = (x + dx, y + dy);
            let (at, away) = if vertical(&scale) { (y, x - scale.width() as f64 * 0.5) } else { (x, y - scale.height() as f64 * 0.5) };
            let fine = d.move_to(at, away.abs(), shift(g));
            drag.set(Some(d));
            put(&scale, d.value(), fine);
        });
    }
    gesture.connect_drag_end(move |_, _, _| drag.set(None));
    scale.add_controller(gesture);

    crate::no_wheel::ignore_wheel(scale);
}

/// The number in a text that may carry its unit ("12.5 px"). A decimal comma is a point: GTK writes
/// a box's first text the locale's way ("6,0" under fr_FR) before `connect_output` formats it, and
/// dropping the comma read that as 60 (every slider with a fractional step opened at its top).
pub fn number(text: &str) -> Option<f64> {
    let t: String = text
        .chars()
        .map(|c| if c == ',' { '.' } else { c })
        .filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-')
        .collect();
    t.parse().ok()
}

/// What was typed over `shown`: maths (`calc`) with or without the unit at its end.
fn typed_number(text: &str, shown: &str) -> Option<f64> {
    let sum = text.trim().trim_end_matches(|c: char| !c.is_ascii_digit() && c != ')' && c != '.');
    calc::eval_from(sum, number(shown).unwrap_or(0.0)).filter(|v| v.is_finite())
}

/// `label` (a number, perhaps with a unit) becomes a field when clicked; the stack to show in its
/// place. Enter or leaving the field hands the number typed to `set`, Esc keeps the old one.
pub fn typed(label: &gtk::Label, set: impl Fn(f64) + 'static) -> gtk::Stack {
    let entry = gtk::Entry::new();
    entry.add_css_class("ink-typed");
    entry.set_width_chars(4);
    entry.set_max_width_chars(6);
    gtk::prelude::EditableExt::set_alignment(&entry, label.xalign());
    label.set_tooltip_text(Some("Click to type a value. Math works: 24*2, or *2 to double"));
    label.set_cursor_from_name(Some("text"));
    let stack = gtk::Stack::new();
    stack.add_child(label);
    stack.add_child(&entry);
    stack.set_visible_child(label);

    // Back to the label (true if the field was open), and the keyboard to whoever had it.
    let before: Rc<RefCell<Option<glib::WeakRef<gtk::Widget>>>> = Rc::default();
    let close = {
        let (stack, label, before) = (stack.downgrade(), label.downgrade(), before.clone());
        move || {
            let (Some(stack), Some(label)) = (stack.upgrade(), label.upgrade()) else { return false };
            if stack.visible_child().as_ref() == Some(label.upcast_ref()) {
                return false;
            }
            let before = before.take().and_then(|w| w.upgrade());
            stack.set_visible_child(&label);
            if let Some(w) = before {
                w.grab_focus();
            }
            true
        }
    };

    let click = gtk::GestureClick::new();
    click.set_button(gdk::BUTTON_PRIMARY);
    click.connect_released({
        let (stack, entry) = (stack.downgrade(), entry.downgrade());
        move |g, _, _, _| {
            let (Some(stack), Some(entry), Some(label)) = (stack.upgrade(), entry.upgrade(), g.widget().and_downcast::<gtk::Label>()) else { return };
            *before.borrow_mut() = stack.root().and_then(|r| r.focus()).map(|w| w.downgrade());
            entry.set_text(&number(&label.text()).unwrap_or(0.0).to_string());
            stack.set_visible_child(&entry);
            entry.grab_focus();
            entry.select_region(0, -1);
        }
    });
    label.add_controller(click);

    let take = {
        let (label, entry, close) = (label.downgrade(), entry.downgrade(), close.clone());
        // `insist`: what is not a number stays, in red.
        move |insist: bool| {
            let (Some(label), Some(entry)) = (label.upgrade(), entry.upgrade()) else { return };
            // (Opened and left alone, it changes nothing: the label may be rounded.)
            let shown = number(&label.text()).unwrap_or(0.0);
            let v = typed_number(&entry.text(), &label.text());
            if v.is_none() && insist {
                entry.add_css_class("error");
            } else if close()
                && let Some(v) = v
                && v != shown {
                    set(v);
                }
        }
    };
    let take = Rc::new(take);
    entry.connect_changed(|e| e.remove_css_class("error"));
    entry.connect_activate({
        let take = take.clone();
        move |_| take(true)
    });
    let focus = gtk::EventControllerFocus::new();
    focus.connect_leave(move |_| take(false));
    entry.add_controller(focus);
    let keys = gtk::EventControllerKey::new();
    keys.set_propagation_phase(gtk::PropagationPhase::Capture);
    keys.connect_key_pressed(move |_, key, _, _| {
        if key == gdk::Key::Escape && close() { glib::Propagation::Stop } else { glib::Propagation::Proceed }
    });
    entry.add_controller(keys);
    stack
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRACK: Track = Track { start: 10.0, len: 100.0 };

    #[test]
    fn a_grabbed_knob_does_not_jump_and_the_track_takes_it_to_the_pointer() {
        let mut d = Drag::press(TRACK, 0.5, 66.0, false);
        assert_eq!(d.value(), 0.5);
        assert!(!d.move_to(86.0, 5.0, false));
        assert!((d.value() - 0.7).abs() < 1e-12);
        assert!((Drag::press(TRACK, 0.5, 90.0, false).value() - 0.8).abs() < 1e-12);
        assert_eq!(Drag::press(TRACK, 0.5, 90.0, true).value(), 0.5, "Shift: from where it is");
    }

    #[test]
    fn shift_or_pulling_away_is_ten_times_finer_without_a_jump() {
        for (away, shift) in [(0.0, true), (500.0, false)] {
            let mut d = Drag::press(TRACK, 0.5, 60.0, false);
            d.move_to(70.0, 0.0, false);
            assert!(d.move_to(70.0, away, shift));
            assert!((d.value() - 0.6).abs() < 1e-12);
            d.move_to(80.0, away, shift);
            assert!((d.value() - 0.61).abs() < 1e-12);
        }
        assert_eq!(speed(false, PULL_FROM), 1.0);
    }

    #[test]
    fn an_overshot_end_follows_the_pointer_back_and_is_left_at_once_when_fine() {
        let mut d = Drag::press(TRACK, 0.5, 60.0, false);
        d.move_to(300.0, 0.0, false);
        assert_eq!(d.value(), 1.0);
        let mut fine = d;
        d.move_to(100.0, 0.0, false);
        assert!((d.value() - 0.9).abs() < 1e-12);
        fine.move_to(290.0, 0.0, true);
        assert!((fine.value() - 0.99).abs() < 1e-12);
    }

    #[test]
    fn a_slider_that_grows_upwards_follows_the_pointer_up() {
        let mut d = Drag::press(Track { start: 110.0, len: -100.0 }, 0.25, 85.0, false);
        d.move_to(60.0, 0.0, false);
        assert!((d.value() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn numbers_read_a_decimal_comma_and_a_unit() {
        assert_eq!(number("6,0 px"), Some(6.0));
        assert_eq!(number("-12.5%"), Some(-12.5));
        assert_eq!(number("Off"), None);
    }

    #[test]
    fn typed_numbers_take_maths_and_the_unit() {
        assert_eq!(typed_number("12,5 %", "40%"), Some(12.5));
        assert_eq!(typed_number("*2", "40 px"), Some(80.0));
        assert_eq!(typed_number("2000 px/s", "40 px/s"), Some(2000.0));
        assert_eq!(typed_number("7", "Off"), Some(7.0));
        assert_eq!(typed_number("soft", "40%"), None);
    }
}
