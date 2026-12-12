//! The effect bar's settings: one widget per setting (`Field`), built from its `ParamDef`,
//! and the sliders' fine control and the middles they stick to.

use super::*;

/// The widget that holds one setting.
pub(super) enum Input {
    Slider(gtk::Scale),
    Choice(gtk::DropDown),
    Toggle(gtk::Switch),
    /// A swatch that opens the app's colour wheel on the setting (not the desktop's colour dialog).
    Colour(crate::color::ColourButton),
    /// A direction in degrees (0..=360, 360 = 0): a slider that sticks to the four cardinal directions.
    Angle(gtk::Scale),
}

impl Input {
    pub(super) fn value(&self) -> Value {
        match self {
            Input::Slider(s) => Value::Num(s.value()),
            Input::Choice(d) => Value::Index(d.selected() as usize),
            Input::Toggle(t) => Value::Flag(t.is_active()),
            Input::Angle(s) => Value::Num(s.value().rem_euclid(360.0)),
            Input::Colour(b) => {
                let (r, g, b) = b.colour();
                Value::Colour([r, g, b])
            }
        }
    }

    pub(super) fn set(&self, v: Value) {
        match (self, v) {
            (Input::Slider(s), Value::Num(n)) => s.set_value(n),
            (Input::Choice(d), Value::Index(i)) => d.set_selected(i as u32),
            (Input::Toggle(t), Value::Flag(f)) => t.set_active(f),
            (Input::Angle(s), Value::Num(n)) => s.set_value(n.rem_euclid(360.0).round()),
            (Input::Colour(b), Value::Colour(c)) => b.set_colour((c[0], c[1], c[2])),
            _ => {}
        }
    }
}

/// One setting: its description, the cell it sits in, and the widget that holds its value.
pub(super) struct Field {
    pub(super) def: &'static ParamDef,
    pub(super) row: gtk::Box,
    pub(super) input: Input,
}

pub(super) fn format_number(v: f64, step: f64, unit: &str) -> String {
    let digits = if step >= 1.0 { 0 } else if step >= 0.1 { 1 } else { 2 };
    format!("{:.*}{}", digits, v, unit)
}

pub(super) fn name_label(text: &str) -> gtk::Label {
    let l = gtk::Label::new(Some(text));
    l.set_xalign(0.0);
    l.set_hexpand(true);
    l.set_ellipsize(gtk::pango::EllipsizeMode::End);
    l.set_max_width_chars(12);
    l.add_css_class("ink-fx-name");
    l.set_tooltip_text(Some(text));
    l
}

/// A cell of the bar: the name on top, the control under it.
pub(super) fn cell(name: &gtk::Label, control: &impl IsA<gtk::Widget>) -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Vertical, 2);
    row.set_size_request(CELL_W, -1);
    row.set_valign(gtk::Align::Start);
    name.set_height_request(24);
    row.append(name);
    row.append(control);
    row
}

/// A one-line cell: the name on the left, a small control on the right (so every cell's first
/// line, the name and its number or switch, sits at the same height).
pub(super) fn one_line(name: &gtk::Label, control: &impl IsA<gtk::Widget>) -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    row.set_size_request(CELL_W, 24);
    row.set_valign(gtk::Align::Start);
    control.set_halign(gtk::Align::End);
    control.set_valign(gtk::Align::Center);
    row.append(name);
    row.append(control);
    row
}

/// The cell of a slider and its number: the name and the number share a line, the slider has the
/// cell's whole width under it. `spin` shares the slider's adjustment, its text formatting
/// (`connect_output` / `connect_input`) already connected.
pub(super) fn slider_cell(label: &str, scale: &gtk::Scale, spin: &gtk::SpinButton) -> gtk::Box {
    spin.set_width_chars(5);
    gtk::prelude::EditableExt::set_alignment(spin, 0.5); // the number centred in its box
    spin.set_valign(gtk::Align::Center);
    // Enter in the box takes the number, and hands the keyboard back (so the next Enter applies).
    spin.connect_activate(|s| {
        if let Some(root) = s.root() {
            root.set_focus(None::<&gtk::Widget>);
        }
    });
    spin.update();
    // No arrows (the slider does that job): hide the buttons themselves. (Shrinking their icons
    // to 0px in CSS makes GTK complain about every icon lookup.)
    let mut child = spin.first_child();
    while let Some(w) = child {
        child = w.next_sibling();
        if !w.is::<gtk::Text>() {
            w.set_visible(false);
        }
    }
    spin.set_halign(gtk::Align::End);
    let head = gtk::Box::new(gtk::Orientation::Horizontal, 4);
    head.set_size_request(-1, 24);
    head.append(&name_label(label));
    head.append(spin);
    let row = gtk::Box::new(gtk::Orientation::Vertical, 2);
    row.set_size_request(CELL_W, -1);
    row.set_valign(gtk::Align::Start);
    row.append(&head);
    row.append(scale);
    row
}

pub(super) fn build_field(def: &'static ParamDef, start: Value, min_side: f64) -> Field {
    match def.kind {
        Kind::Slider { min, max, step, unit, canvas_max, .. } => {
            let top = match canvas_max {
                Some(f) => (min_side * f).max(min + step).min(max),
                None => max,
            };
            let scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, min, top, step);
            scale.set_draw_value(false);
            scale.set_round_digits(if step >= 1.0 { 0 } else { 2 });
            scale.set_hexpand(true);
            scale.add_css_class("ink-brush-slider");
            if let Value::Num(v) = start {
                scale.set_value(v);
            }
            // A slider with a neutral middle (no hue change, -% / +%, the canvas's centre) shows
            // a bar there, and a drag sticks to it when it comes near.
            let points = snap_points(def.key, min, top);
            if !points.is_empty() {
                scale.add_css_class("ink-fx-snap");
                for &p in &points {
                    scale.add_mark(p, gtk::PositionType::Bottom, None);
                }
            }
            precise(&scale, step, points, (top - min) * SLIDER_SNAP);
            // The number next to it shares the slider's adjustment: type a value, or drag.
            let digits: u32 = if step >= 1.0 { 0 } else if step >= 0.1 { 1 } else { 2 };
            let spin = gtk::SpinButton::new(Some(&scale.adjustment()), step, digits);
            spin.connect_output(move |s| {
                s.set_text(&format_number(s.value(), step, unit));
                glib::Propagation::Stop
            });
            // (What is typed may carry the unit: take the number out of it.)
            spin.connect_input(|s| {
                let t: String = s.text().chars().filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
                Some(t.parse::<f64>().map_err(|_| ()))
            });
            let row = slider_cell(def.label, &scale, &spin);
            Field { def, row, input: Input::Slider(scale) }
        }
        Kind::Choice { options, .. } => {
            let dd = gtk::DropDown::from_strings(options);
            if let Value::Index(i) = start {
                dd.set_selected(i.min(options.len().saturating_sub(1)) as u32);
            }
            dd.set_hexpand(true);
            let row = cell(&name_label(def.label), &dd);
            Field { def, row, input: Input::Choice(dd) }
        }
        Kind::Toggle { .. } => {
            let sw = gtk::Switch::new();
            if let Value::Flag(f) = start {
                sw.set_active(f);
            }
            let row = one_line(&name_label(def.label), &sw);
            Field { def, row, input: Input::Toggle(sw) }
        }
        Kind::Angle { .. } => {
            // A slider like the number ones, 0..360, with a notch at each cardinal direction that
            // it sticks to when it is let near one (0° is right, 90° is up).
            let scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, 0.0, 360.0, 1.0);
            scale.set_draw_value(false);
            scale.set_round_digits(0);
            scale.set_hexpand(true);
            scale.add_css_class("ink-brush-slider");
            scale.set_tooltip_text(Some("Sticks to right, up, left and down (0° is right, 90° is up). Hold Shift for fine steps"));
            let marks = vec![0.0, 90.0, 180.0, 270.0, 360.0];
            for &mark in &marks {
                scale.add_mark(mark, gtk::PositionType::Bottom, None);
            }
            if let Value::Num(v) = start {
                scale.set_value(v.rem_euclid(360.0).round());
            }
            precise(&scale, 1.0, marks, ANGLE_SNAP);
            // The number shares the slider's adjustment: type a value, or drag.
            let spin = gtk::SpinButton::new(Some(&scale.adjustment()), 1.0, 0);
            spin.connect_output(|s| {
                s.set_text(&format!("{}°", (s.value().round() as i32).rem_euclid(360)));
                glib::Propagation::Stop
            });
            spin.connect_input(|s| {
                let t: String = s.text().chars().filter(|c| c.is_ascii_digit() || *c == '-').collect();
                Some(t.parse::<f64>().map(|v| v.rem_euclid(360.0)).map_err(|_| ()))
            });
            let row = slider_cell(def.label, &scale, &spin);
            Field { def, row, input: Input::Angle(scale) }
        }
        Kind::Colour { .. } => {
            // The wheel opens above it (the bar sits at the bottom of the window).
            let button = crate::color::ColourButton::new((255, 255, 255), gtk::PositionType::Top);
            let row = one_line(&name_label(def.label), button.widget());
            let field = Field { def, row, input: Input::Colour(button) };
            field.input.set(start);
            field
        }
    }
}

/// While Shift is held, a slider drag moves this much slower (for fine values).
const FINE: f64 = 0.1;

/// The slider's own track: where the knob's middle can go, in the scale's coordinates
/// (x of the low end, length). GTK keeps the whole knob inside the trough.
pub(super) fn track(scale: &gtk::Scale) -> Option<(f64, f64)> {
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
    let knob = find(&trough, "slider").map_or(18.0, |k| k.width() as f64);
    let len = bounds.width() as f64 - knob;
    (len > 1.0).then(|| (bounds.x() as f64 + knob * 0.5, len))
}

/// GTK's own slider drag and wheel replaced by more exact ones, for the effect bar:
///
/// * Press on the knob and it stays under the pointer where it was grabbed (no jump); press on
///   the track and the knob's middle goes to the pointer. Values always land on the step.
/// * Hold Shift (at any time during the drag) and the knob moves ten times slower, from where it
///   is, for fine values; the sticky points (`points`, within `reach`) do not stick then.
/// * The wheel moves 1% of the range per notch (at least one step); with Shift, exactly one step.
pub(super) fn precise(scale: &gtk::Scale, step: f64, points: Vec<f64>, reach: f64) {
    let adj = scale.adjustment();
    let quantise = {
        let adj = adj.clone();
        move |v: f64| {
            let (lo, hi) = (adj.lower(), adj.upper());
            let q = lo + ((v - lo) / step).round() * step;
            q.clamp(lo, hi)
        }
    };
    let stick = {
        move |v: f64| points.iter().copied().find(|p| (v - p).abs() <= reach).unwrap_or(v)
    };

    // (value at the anchor, pointer x at the anchor, fine?) and the scale's track.
    #[derive(Clone, Copy)]
    struct Drag {
        value: f64,
        x: f64,
        fine: bool,
        track: (f64, f64),
    }
    let drag: Rc<Cell<Option<Drag>>> = Rc::new(Cell::new(None));
    let gesture = gtk::GestureDrag::new();
    gesture.set_button(gdk::BUTTON_PRIMARY);
    // (Capture: it runs before GTK's own range gestures, and claiming the press keeps them out.)
    gesture.set_propagation_phase(gtk::PropagationPhase::Capture);
    {
        let (drag, scale_w, quantise) = (drag.clone(), scale.downgrade(), quantise.clone());
        let stick = stick.clone();
        gesture.connect_drag_begin(move |g, x, _| {
            let Some(scale) = scale_w.upgrade() else { return };
            let Some(track @ (x0, len)) = track(&scale) else { return };
            g.set_state(gtk::EventSequenceState::Claimed);
            scale.grab_focus();
            let adj = scale.adjustment();
            let range = adj.upper() - adj.lower();
            let fine = g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK);
            // Where the knob's middle is now, on screen.
            let knob_x = x0 + (adj.value() - adj.lower()) / range.max(f64::MIN_POSITIVE) * len;
            let on_knob = (x - knob_x).abs() <= 10.0;
            let value = if on_knob || fine {
                adj.value()
            } else {
                let v = quantise(adj.lower() + (x - x0) / len * range);
                let v = stick(v);
                adj.set_value(v);
                v
            };
            drag.set(Some(Drag { value, x, fine, track }));
        });
    }
    {
        let (drag, scale_w, quantise, stick) = (drag.clone(), scale.downgrade(), quantise.clone(), stick.clone());
        gesture.connect_drag_update(move |g, dx, _| {
            let (Some(scale), Some(mut d)) = (scale_w.upgrade(), drag.get()) else { return };
            let Some((sx, _)) = g.start_point() else { return };
            let x = sx + dx;
            let adj = scale.adjustment();
            let range = adj.upper() - adj.lower();
            let fine = g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK);
            if fine != d.fine {
                // Shift went down or up: carry on from here (the knob does not jump).
                let speed = if d.fine { FINE } else { 1.0 };
                d.value += (x - d.x) / d.track.1 * range * speed;
                d.x = x;
                d.fine = fine;
                drag.set(Some(d));
            }
            let speed = if fine { FINE } else { 1.0 };
            let raw = d.value + (x - d.x) / d.track.1 * range * speed;
            let v = quantise(raw);
            let v = if fine { v } else { stick(v) };
            if adj.value() != v {
                adj.set_value(v);
            }
        });
    }
    {
        let drag = drag.clone();
        gesture.connect_drag_end(move |_, _, _| drag.set(None));
    }
    scale.add_controller(gesture);

    let wheel = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::BOTH_AXES);
    wheel.set_propagation_phase(gtk::PropagationPhase::Capture);
    let pending = Rc::new(Cell::new(0.0f64));
    {
        let adj = adj.clone();
        wheel.connect_scroll(move |c, dx, dy| {
            // Up / right = more. Smooth (touchpad) deltas add up to whole notches.
            let fine = c.current_event_state().contains(gdk::ModifierType::SHIFT_MASK);
            let smooth = c.unit() == gdk::ScrollUnit::Surface;
            let delta = if dy != 0.0 { -dy } else { dx };
            let total = pending.get() + if smooth { delta / 20.0 } else { delta };
            let notches = total.trunc();
            pending.set(total - notches);
            if notches != 0.0 {
                let range = adj.upper() - adj.lower();
                let unit = if fine { step } else { (range * 0.01 / step).round().max(1.0) * step };
                let v = quantise(adj.value() + notches * unit);
                if adj.value() != v {
                    adj.set_value(v);
                }
            }
            glib::Propagation::Stop
        });
    }
    scale.add_controller(wheel);
}

/// How close (degrees) an angle slider must be to a cardinal direction to stick to it.
const ANGLE_SNAP: f64 = 5.0;

/// How close a number slider must be to its middle (as a share of its range) to stick to it.
const SLIDER_SNAP: f64 = 0.025;

/// Where a number slider has a neutral middle it sticks to: zero when it runs from negative to
/// positive (a hue shift, -% / +%), 50% for a centre, 1 for a gamma.
pub(super) fn snap_points(key: &str, min: f64, max: f64) -> Vec<f64> {
    let middle = match key {
        "cx" | "cy" => Some(50.0),
        "gamma" => Some(1.0),
        _ if min < 0.0 && max > 0.0 => Some(0.0),
        _ => None,
    };
    middle.filter(|m| (min..=max).contains(m)).into_iter().collect()
}

/// The effect's centre, if it has one showing (its "cx" and "cy" settings, in % of the canvas).
pub(super) fn centre_of(fields: &[Field]) -> Option<(f64, f64)> {
    let get = |key: &str| {
        fields.iter().find(|f| f.def.key == key && is_shown(fields, f)).and_then(|f| match f.input.value() {
            Value::Num(n) => Some(n / 100.0),
            _ => None,
        })
    };
    Some((get("cx")?, get("cy")?))
}
