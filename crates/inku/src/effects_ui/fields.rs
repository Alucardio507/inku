//! The effect bar's settings: one widget per setting (`Field`), built from its `ParamDef`,
//! and the middles its sliders stick to.

use super::*;
use crate::slider;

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

/// Settings the die leaves alone: where it is looked at, how strongly it covers the layer, and how
/// much work it is.
const NOT_ROLLED: [&str; 13] =
    ["cx", "cy", "mx", "my", "re", "im", "zoom", "opacity", "iterations", "samples", "aa", "blend", "clip"];

impl Field {
    /// Sets it at random: numbers more often near their default than far from it (the ends of a
    /// range are rarely what one wants).
    pub(super) fn roll(&self) {
        if NOT_ROLLED.contains(&self.def.key) {
            return;
        }
        let below = |n: usize| glib::random_int_range(0, n.max(1) as i32) as usize;
        let value = match (self.def.kind, &self.input) {
            (Kind::Slider { default, .. }, Input::Slider(scale)) => {
                let (min, max) = (scale.adjustment().lower(), scale.adjustment().upper());
                let r = glib::random_double_range(-1.0, 1.0);
                let r = if self.def.key == "seed" { r } else { r * r.abs() };
                let from = default.clamp(min, max);
                Value::Num(from + if r < 0.0 { r * (from - min) } else { r * (max - from) })
            }
            (Kind::Angle { .. }, _) => Value::Num(glib::random_double_range(0.0, 360.0)),
            (Kind::Choice { options, .. }, _) => Value::Index(below(options.len())),
            (Kind::Toggle { .. }, _) => Value::Flag(below(2) == 1),
            (Kind::Colour { .. }, _) => Value::Colour([below(256) as u8, below(256) as u8, below(256) as u8]),
            _ => return,
        };
        self.input.set(value);
    }
}

pub(super) fn format_number(v: f64, step: f64, unit: &str) -> String {
    format!("{:.*}{}", step_digits(step) as usize, v, unit)
}

/// How many decimals a slider with this step shows (0.25 shows 2, 0.0001 shows 4).
fn step_digits(step: f64) -> u32 {
    if step >= 1.0 { 0 } else { (-step.log10()).ceil().clamp(1.0, 6.0) as u32 }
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
    row.set_height_request(24);
    row.set_valign(gtk::Align::Start);
    control.set_halign(gtk::Align::End);
    control.set_valign(gtk::Align::Center);
    row.append(name);
    row.append(control);
    // (In a box of its own, so it stays at the top of a taller cell.)
    let cell = gtk::Box::new(gtk::Orientation::Vertical, 0);
    cell.append(&row);
    cell
}

/// The cell of a slider and its number: the name and the number share a line, the slider has the
/// cell's whole width under it. `spin` shares the slider's adjustment, its text formatting
/// (`connect_output` / `connect_input`) already connected.
/// `longest`: its longest text.
pub(super) fn slider_cell(label: &str, longest: usize, scale: &gtk::Scale, spin: &gtk::SpinButton) -> gtk::Box {
    spin.set_width_chars(longest.max(5) as i32);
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
            scale.set_round_digits(step_digits(step) as i32);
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
            slider::precise(&scale, step, points, (top - min) * SLIDER_SNAP);
            // The number next to it shares the slider's adjustment: type a value, or drag.
            let spin = gtk::SpinButton::new(Some(&scale.adjustment()), step, step_digits(step));
            crate::no_wheel::ignore_wheel(&spin);
            spin.connect_output(move |s| {
                s.set_text(&format_number(s.value(), step, unit));
                glib::Propagation::Stop
            });
            spin.connect_input(|s| Some(slider::number(&s.text()).ok_or(())));
            let longest = [min, top].map(|v| format_number(v, step, unit).chars().count()).into_iter().max().unwrap_or(0);
            let row = slider_cell(def.label, longest, &scale, &spin);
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
            scale.set_tooltip_text(Some("Sticks to right, up, left and down (0° is right, 90° is up). Hold Shift, or pull away from the slider, for fine steps"));
            let marks = vec![0.0, 90.0, 180.0, 270.0, 360.0];
            for &mark in &marks {
                scale.add_mark(mark, gtk::PositionType::Bottom, None);
            }
            if let Value::Num(v) = start {
                scale.set_value(v.rem_euclid(360.0).round());
            }
            slider::precise(&scale, 1.0, marks, ANGLE_SNAP);
            // The number shares the slider's adjustment: type a value, or drag.
            let spin = gtk::SpinButton::new(Some(&scale.adjustment()), 1.0, 0);
            crate::no_wheel::ignore_wheel(&spin);
            spin.connect_output(|s| {
                s.set_text(&format!("{}°", (s.value().round() as i32).rem_euclid(360)));
                glib::Propagation::Stop
            });
            spin.connect_input(|s| {
                let t: String = s.text().chars().filter(|c| c.is_ascii_digit() || *c == '-').collect();
                Some(t.parse::<f64>().map(|v| v.rem_euclid(360.0)).map_err(|_| ()))
            });
            let row = slider_cell(def.label, 4, &scale, &spin);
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

/// How close (degrees) an angle slider must be to a cardinal direction to stick to it.
const ANGLE_SNAP: f64 = 3.0;

/// How close a number slider must be to its middle (as a share of its range) to stick to it:
/// a pixel or two of its travel, or the values beside the middle could not be reached.
const SLIDER_SNAP: f64 = 0.0125;

/// Where a number slider has a neutral middle it sticks to: zero when it runs from negative to
/// positive (a hue shift, -% / +%), 50% for a centre, 1 for a gamma.
pub(super) fn snap_points(key: &str, min: f64, max: f64) -> Vec<f64> {
    let middle = match key {
        "cx" | "cy" | "mx" | "my" => Some(50.0),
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
