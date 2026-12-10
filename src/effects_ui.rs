//! The effect bar: where an effect's settings are set, over the canvas.
//!
//! Every effect gets the same bar, built from its list of settings (`effects::ParamDef`): a
//! slider for a number, a drop-down for a choice, a switch, a colour button, in equal cells side by
//! side. Every setting keeps its spot: the settings that only matter for one choice (say the angle
//! of a motion blur) share a few spots kept for them, so picking another choice only changes what is
//! in those spots, and the bar never changes size nor moves the rest. Only when the window is too
//! narrow for them all do they go onto a second row.
//!
//! A small notch sits on top of the settings: the effect's name, the preview switch, Reset, the
//! round buttons (tick = keep it as ONE undo step, cross = put the layer back exactly as it was)
//! and a fold button that slides the settings away so the picture can be looked at; the notch
//! stays to bring them back (and to apply or cancel).
//!
//! The effect is previewed live on the layer: the result is worked out on a worker thread a
//! moment after the last change and shown as an open edit of the layer. While the bar is up the
//! dock's panels are locked, so nothing else can touch the layer (the view, and F11, still work).
//! The last settings of each effect (applied, cancelled or swapped away from) are remembered for the session.

use crate::canvas::InkCanvas;
use crate::compute::CancellationToken;
use crate::effects::{EffectKind, Kind, ParamDef, Params, Value};
use crate::dock::DOCK_RESERVE;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::time::Duration;

/// The width of every setting's cell when there is room (it never changes as values change)...
const CELL_W: i32 = 200;
/// ...and the least it shrinks to before settings go onto another row.
const MIN_CELL: i32 = 150;
/// The gaps between cells.
const COL_GAP: u32 = 12;
const ROW_GAP: u32 = 6;
/// The bar stays this far from each side of the window (half of what the dock takes, as the
/// dock only slides out over the bar's ends when asked, and the bar sits low).
const SIDE: i32 = DOCK_RESERVE / 2;
/// What the settings' box adds around its cells (padding and border, both sides).
const BODY_PAD: i32 = 28;
/// How long the bar takes to slide in and out, and the settings to fold away.
const SLIDE_MS: u32 = 220;

const CSS: &str = "
.ink-fx {
    color: #ececef;
}
.ink-fx scale.ink-fx-snap marks mark indicator {
    min-height: 7px;
    min-width: 2px;
    color: alpha(white, 0.75);
    background-color: alpha(white, 0.75);
}
.ink-fx-notch, .ink-fx-body {
    background-color: #26262b;
    border: 1px solid alpha(white, 0.09);
}
.ink-fx-notch {
    border-bottom: none;
    border-radius: 14px 14px 0 0;
    padding: 4px 6px 4px 6px;
}
.ink-fx-notch.collapsed {
    border-bottom: 1px solid alpha(white, 0.09);
    border-radius: 14px;
    box-shadow: 0 4px 18px alpha(black, 0.40);
}
.ink-fx-body {
    border-radius: 16px;
    padding: 8px 12px 10px 12px;
    box-shadow: 0 4px 18px alpha(black, 0.40);
}
.ink-fx label {
    font-size: 13px;
    color: alpha(#ececef, 0.85);
}
.ink-fx label.ink-fx-name {
    font-weight: 500;
}
.ink-fx button {
    min-height: 24px;
    padding: 0 10px;
    border: none;
    border-radius: 8px;
    box-shadow: none;
    background: alpha(white, 0.10);
    color: #f1f1f4;
    font-size: 13px;
    transition: background 120ms ease;
}
.ink-fx button:hover {
    background: alpha(white, 0.18);
}
/* The effect's name: a button that opens the list of effects. */
.ink-fx menubutton.ink-fx-titlebtn > button {
    padding: 0 10px;
    min-height: 28px;
    background: alpha(white, 0.08);
}
.ink-fx menubutton.ink-fx-titlebtn > button:hover {
    background: alpha(white, 0.16);
}
.ink-fx menubutton.ink-fx-titlebtn label {
    font-size: 14.5px;
    font-weight: 700;
    color: #f7f7fa;
}
.ink-fx button.ink-fx-item {
    min-height: 30px;
    padding: 0 12px;
    border-radius: 8px;
    background: transparent;
}
.ink-fx button.ink-fx-item:hover {
    background: alpha(white, 0.10);
}
.ink-fx button.ink-fx-item.current {
    background: alpha(#8ab4f8, 0.28);
}
.ink-fx button.ink-fx-item.current label {
    font-weight: 700;
    color: white;
}
/* Preview: lit blue when on, an empty outline when off, so the state reads at a glance. */
.ink-fx togglebutton.ink-fx-preview {
    background: transparent;
    border: 1px solid alpha(white, 0.38);
    color: alpha(#ececef, 0.75);
    padding: 0 11px;
}
.ink-fx togglebutton.ink-fx-preview:hover {
    background: alpha(white, 0.10);
}
.ink-fx togglebutton.ink-fx-preview:checked {
    background: #8ab4f8;
    border-color: #8ab4f8;
    color: #14161a;
    font-weight: 700;
}
.ink-fx togglebutton.ink-fx-preview:checked:hover {
    background: #a5c6fa;
}
.ink-fx button.ink-fx-round {
    min-width: 32px;
    min-height: 32px;
    padding: 0;
    border-radius: 99px;
    font-size: 17px;
}
.ink-fx button.ink-fx-ok {
    background: #8ab4f8;
    color: #14161a;
    font-weight: 700;
}
.ink-fx button.ink-fx-ok:hover {
    background: #a5c6fa;
}
.ink-fx button.ink-fx-fold {
    min-width: 28px;
    min-height: 28px;
    padding: 0;
    border-radius: 99px;
    background: transparent;
    font-size: 14px;
}
.ink-fx button.ink-fx-fold:hover {
    background: alpha(white, 0.14);
}
.ink-fx dropdown button,
.ink-fx colorbutton button {
    min-height: 26px;
    padding: 0 8px;
    background: alpha(white, 0.13);
    border: 1px solid alpha(white, 0.20);
}
.ink-fx dropdown button:hover,
.ink-fx colorbutton button:hover {
    background: alpha(white, 0.20);
}
/* A colour setting: a swatch that opens the colour wheel (color.rs `ColourButton`). */
.ink-fx button.ink-colour-button {
    padding: 3px;
    min-height: 0;
}
.ink-fx popover > contents {
    background-color: #1c1c1f;
    border: 1px solid alpha(white, 0.12);
    border-radius: 12px;
    padding: 4px;
}
.ink-fx popover listview {
    background: transparent;
    color: #ececef;
}
.ink-fx popover listview row {
    border-radius: 8px;
    padding: 2px 6px;
}
.ink-fx popover listview row:hover {
    background: alpha(white, 0.08);
}
.ink-fx popover listview row:selected {
    background: alpha(#8ab4f8, 0.30);
}
.ink-fx popover label {
    font-size: 13px;
    color: #ececef;
}
.ink-fx scale {
    min-width: 60px;
}
.ink-fx scale trough {
    background: alpha(white, 0.16);
    border: 1px solid alpha(white, 0.08);
    border-radius: 99px;
    min-height: 6px;
    margin: 5px 0;
}
.ink-fx scale highlight {
    background: #8ab4f8;
    border-radius: 99px;
}
.ink-fx scale slider,
.ink-fx scale trough slider {
    background: #f4f4f6;
    border: 1px solid alpha(black, 0.20);
    border-radius: 99px;
    min-width: 18px;
    min-height: 18px;
    padding: 0;
    box-shadow: 0 1px 3px alpha(black, 0.35);
}
.ink-fx spinbutton {
    background: transparent;
    color: #f7f7fa;
    border: none;
    box-shadow: none;
    min-height: 20px;
    padding: 0;
}
.ink-fx spinbutton text {
    color: #f7f7fa;
    font-size: 13px;
    font-weight: 600;
    min-height: 0;
    padding: 0 2px;
}
/* Switches: styled app-wide in dock.rs (`.ink-fx switch, .ink-brush switch`). */
.ink-chips label.ink-chip-group {
    font-size: 11px;
    font-weight: 700;
    color: alpha(#ececef, 0.55);
    margin: 6px 2px 1px 2px;
}
.ink-chips button.ink-chip {
    min-height: 26px;
    padding: 0 6px;
    border: none;
    border-radius: 8px;
    box-shadow: none;
    background: alpha(white, 0.08);
    color: #ececef;
    transition: background 120ms ease;
}
.ink-chips button.ink-chip label {
    font-size: 12.5px;
    color: #ececef;
}
.ink-chips button.ink-chip:hover {
    background: alpha(white, 0.17);
}
.ink-chips button.ink-chip.current {
    background: alpha(#8ab4f8, 0.32);
}
.ink-chips button.ink-chip.current label {
    font-weight: 700;
    color: white;
}
";

thread_local! {
    /// This session's last applied settings of each effect (in memory only: a new session
    /// starts every effect at its defaults).
    static REMEMBERED: RefCell<Vec<(EffectKind, Params)>> = const { RefCell::new(Vec::new()) };
    static STYLED: Cell<bool> = const { Cell::new(false) };
    /// The effect being set up (the widgets only hold it weakly, so it is not a loop).
    static ACTIVE: RefCell<Option<Rc<Session>>> = const { RefCell::new(None) };
    /// The effect last opened this session: "Effects" comes back to it.
    static LAST: Cell<Option<EffectKind>> = const { Cell::new(None) };
}

fn remembered(kind: EffectKind) -> Option<Params> {
    REMEMBERED.with(|r| r.borrow().iter().find(|(k, _)| *k == kind).map(|(_, p)| p.clone()))
}

fn remember(kind: EffectKind, params: Params) {
    REMEMBERED.with(|r| {
        let mut r = r.borrow_mut();
        r.retain(|(k, _)| *k != kind);
        r.push((kind, params));
    });
}

fn add_style() {
    if STYLED.with(|s| s.replace(true)) {
        return;
    }
    if let Some(display) = gdk::Display::default() {
        let css = gtk::CssProvider::new();
        css.load_from_string(CSS);
        gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION + 2);
    }
}

/// The widget that holds one setting.
enum Input {
    Slider(gtk::Scale),
    Choice(gtk::DropDown),
    Toggle(gtk::Switch),
    /// A swatch that opens the app's colour wheel on the setting (not the desktop's colour dialog).
    Colour(crate::color::ColourButton),
    /// A direction in degrees (0..=360, 360 = 0): a slider that sticks to the four cardinal directions.
    Angle(gtk::Scale),
}

impl Input {
    fn value(&self) -> Value {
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

    fn set(&self, v: Value) {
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
struct Field {
    def: &'static ParamDef,
    row: gtk::Box,
    input: Input,
}

fn format_number(v: f64, step: f64, unit: &str) -> String {
    let digits = if step >= 1.0 { 0 } else if step >= 0.1 { 1 } else { 2 };
    format!("{:.*}{}", digits, v, unit)
}

fn name_label(text: &str) -> gtk::Label {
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
fn cell(name: &gtk::Label, control: &impl IsA<gtk::Widget>) -> gtk::Box {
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
fn one_line(name: &gtk::Label, control: &impl IsA<gtk::Widget>) -> gtk::Box {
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
fn slider_cell(label: &str, scale: &gtk::Scale, spin: &gtk::SpinButton) -> gtk::Box {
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

fn build_field(def: &'static ParamDef, start: Value, min_side: f64) -> Field {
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
fn track(scale: &gtk::Scale) -> Option<(f64, f64)> {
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
fn precise(scale: &gtk::Scale, step: f64, points: Vec<f64>, reach: f64) {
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
fn snap_points(key: &str, min: f64, max: f64) -> Vec<f64> {
    let middle = match key {
        "cx" | "cy" => Some(50.0),
        "gamma" => Some(1.0),
        _ if min < 0.0 && max > 0.0 => Some(0.0),
        _ => None,
    };
    middle.filter(|m| (min..=max).contains(m)).into_iter().collect()
}

/// The effect's centre, if it has one showing (its "cx" and "cy" settings, in % of the canvas).
fn centre_of(fields: &[Field]) -> Option<(f64, f64)> {
    let get = |key: &str| {
        fields.iter().find(|f| f.def.key == key && is_shown(fields, f)).and_then(|f| match f.input.value() {
            Value::Num(n) => Some(n / 100.0),
            _ => None,
        })
    };
    Some((get("cx")?, get("cy")?))
}

/// The list of effects as compact chips under their headings, `per_line` to a row. `on_pick` is
/// called with the chip clicked and its effect; `current` (if any) is lit. Used by the bar's name
/// button (to swap the effect for another).
pub fn picker(
    current: Option<EffectKind>,
    per_line: u32,
    on_pick: Rc<dyn Fn(&gtk::Button, EffectKind)>,
) -> gtk::Box {
    add_style();
    let root = gtk::Box::new(gtk::Orientation::Vertical, 2);
    root.add_css_class("ink-chips");
    for group in crate::effects::GROUPS {
        let heading = gtk::Label::new(Some(group));
        heading.set_xalign(0.0);
        heading.add_css_class("ink-chip-group");
        root.append(&heading);
        let flow = gtk::FlowBox::new();
        flow.set_selection_mode(gtk::SelectionMode::None);
        flow.set_homogeneous(true);
        flow.set_min_children_per_line(per_line);
        flow.set_max_children_per_line(per_line);
        flow.set_column_spacing(4);
        flow.set_row_spacing(4);
        for kind in EffectKind::ALL.into_iter().filter(|k| k.group() == group) {
            let label = gtk::Label::new(Some(kind.name()));
            label.set_ellipsize(gtk::pango::EllipsizeMode::End);
            label.set_max_width_chars(14);
            let chip = gtk::Button::new();
            chip.set_child(Some(&label));
            chip.add_css_class("ink-chip");
            chip.set_tooltip_text(Some(&format!("{}: {}", kind.name(), kind.summary())));
            if current == Some(kind) {
                chip.add_css_class("current");
            }
            let on_pick = on_pick.clone();
            chip.connect_clicked(move |b| on_pick(b, kind));
            flow.append(&chip);
        }
        root.append(&flow);
    }
    root
}

/// How many spots the settings that hang on the choice `key` share: the most of them any one
/// option shows.
fn group_spots<'a>(defs: impl Iterator<Item = &'a ParamDef> + Clone, key: &str) -> usize {
    let options = match defs.clone().find(|d| d.key == key).map(|d| d.kind) {
        Some(Kind::Choice { options, .. }) => options.len(),
        _ => 0,
    };
    (0..options)
        .map(|v| defs.clone().filter(|d| matches!(d.when, Some((k, a)) if k == key && a.contains(&v))).count())
        .max()
        .unwrap_or(0)
}

/// The most settings that can show at once, over every way of picking the choices (= the number
/// of spots of the bar).
fn most_visible(defs: &[ParamDef]) -> usize {
    let always = defs.iter().filter(|d| d.when.is_none()).count();
    let mut keys: Vec<&str> = defs.iter().filter_map(|d| d.when.map(|w| w.0)).collect();
    keys.sort_unstable();
    keys.dedup();
    always + keys.into_iter().map(|k| group_spots(defs.iter(), k)).sum::<usize>()
}

/// The width of a cell and how many sit across, for a window this wide and an effect whose
/// settings are at most `most` at a time. Cells keep their width while there is room; in a narrower
/// window they shrink a little first and only then do settings go onto another row (so the bar
/// stays as flat as it can). It depends on the window alone, never on the values.
fn geometry(window_w: i32, most: usize) -> (i32, usize) {
    let gap = COL_GAP as i32;
    let avail = window_w - 2 * SIDE - BODY_PAD + gap;
    let most = most.max(1);
    for rows in 1..=most {
        let across = most.div_ceil(rows);
        let w = avail / across as i32 - gap;
        if w >= MIN_CELL {
            return (w.min(CELL_W), across);
        }
    }
    (MIN_CELL, 1)
}

/// Gives every cell (and every empty spot) this width.
fn set_cell_width(fields: &[Field], spots: &[gtk::Box], w: i32) {
    for f in fields {
        f.row.set_size_request(w, -1);
    }
    for b in spots {
        b.set_size_request(w, b.height_request());
    }
}

/// Whether a setting shows: one that belongs to one choice only shows while it is picked.
fn is_shown(fields: &[Field], f: &Field) -> bool {
    let Some((key, allowed)) = f.def.when else { return true };
    let chosen = fields
        .iter()
        .find(|g| g.def.key == key)
        .and_then(|g| match &g.input {
            Input::Choice(d) => Some(d.selected() as usize),
            _ => None,
        })
        .unwrap_or(0);
    allowed.contains(&chosen)
}

/// Moves a cell to a spot of the grid (without taking it out of it).
fn place(grid: &gtk::Grid, cell: &gtk::Box, col: i32, row: i32) {
    if let Some(child) = grid
        .layout_manager()
        .and_then(|m| m.downcast::<gtk::GridLayout>().ok())
        .and_then(|m| m.layout_child(cell).downcast::<gtk::GridLayoutChild>().ok())
    {
        child.set_column(col);
        child.set_row(row);
    }
}

/// Shows the settings that apply, each in its spot. The spots never move: a setting shown for every
/// choice has its own, and the settings that hang on a choice share a run of spots (as many as its
/// busiest option needs, kept where the first of them is listed), filled from the left. An empty
/// spot keeps its room (`spots` holds one blank cell per spot), so changing a choice changes only
/// what is inside that run. Spots go onto extra rows (spread evenly) only when there are more than
/// fit across (`max_per_line`).
fn layout(fields: &[Field], spots: &[gtk::Box], grid: &gtk::Grid, max_per_line: usize) {
    let count = spots.len().max(1);
    let rows = count.div_ceil(max_per_line.max(1));
    let per_line = count.div_ceil(rows);
    let at = |i: usize| ((i % per_line) as i32, (i / per_line) as i32);
    for (i, b) in spots.iter().enumerate() {
        let (c, r) = at(i);
        place(grid, b, c, r);
    }
    let mut next = 0;
    // Per choice: where its run starts, and how much of it is used.
    let mut runs: Vec<(&str, usize, usize)> = Vec::new();
    for f in fields {
        let spot = match f.def.when {
            None => {
                next += 1;
                Some(next - 1)
            }
            Some((key, _)) => {
                let i = match runs.iter().position(|r| r.0 == key) {
                    Some(i) => i,
                    None => {
                        runs.push((key, next, 0));
                        next += group_spots(fields.iter().map(|f| f.def), key);
                        runs.len() - 1
                    }
                };
                is_shown(fields, f).then(|| {
                    runs[i].2 += 1;
                    runs[i].1 + runs[i].2 - 1
                })
            }
        };
        f.row.set_visible(spot.is_some());
        if let Some(spot) = spot {
            let (c, r) = at(spot);
            place(grid, &f.row, c, r);
        }
    }
}

/// One effect being set up.
struct Session {
    canvas: InkCanvas,
    layer_id: u64,
    kind: EffectKind,
    w: usize,
    h: usize,
    /// The layer as it was when the effect started.
    source: Arc<Vec<u32>>,
    fields: Rc<Vec<Field>>,
    /// Bumped by every change of the settings.
    revision: Cell<u64>,
    /// The settings (their `revision`) the picture on the canvas shows; `u64::MAX` = none (the original).
    shown: Cell<u64>,
    running: Cell<bool>,
    /// The active preview/final kernel; parameter changes and teardown cooperatively cancel it.
    cancel_token: RefCell<Option<CancellationToken>>,
    pending_finish: Cell<bool>,
    pending_keep: Cell<bool>,
    finishing: Cell<bool>,
    preview: gtk::ToggleButton,
    spinner: gtk::Spinner,
    // The window around it all.
    overlay: gtk::Overlay,
    window: gtk::Window,
    /// What is added to the overlay (it slides in and out), and the notch + settings inside it.
    shell: gtk::Revealer,
    bar: gtk::Box,
    /// Where the settings sit, and how many fit across before a second row starts.
    grid: gtk::Grid,
    /// One blank cell per spot, under whatever setting is in it (so an empty spot keeps its room).
    spots: Vec<gtk::Box>,
    max_per_line: Cell<usize>,
    cell_w: Cell<i32>,
    /// The most settings that can show at once (the window's width sets rows and cell width by it).
    most: usize,
    /// The dock's panels, locked while the bar is up (the canvas itself can still be moved).
    locked: Vec<gtk::Widget>,
    keys: RefCell<Option<gtk::EventControllerKey>>,
}

impl Session {
    fn params(&self) -> Params {
        Params(self.fields.iter().map(|f| (f.def.key, f.input.value())).collect())
    }

    /// The bar goes away and the rest of the window wakes up.
    fn teardown(&self, slide: bool) {
        if let Some(token) = self.cancel_token.borrow_mut().take() {
            token.cancel();
        }
        // (The GPU effects keep their transfer buffers between previews; not past the session.)
        crate::gpu_fx::release_staging();
        crate::effects::clear_pool();
        self.canvas.connect_effect_centre(None);
        self.canvas.set_effect_centre(None);
        // The bar slides away (and is taken out once it has), while everything else wakes at once.
        if slide {
            self.shell.set_sensitive(false);
            self.shell.set_reveal_child(false);
            let (overlay, shell) = (self.overlay.clone(), self.shell.clone());
            glib::timeout_add_local_once(Duration::from_millis(SLIDE_MS as u64 + 60), move || {
                overlay.remove_overlay(&shell);
            });
        } else {
            self.overlay.remove_overlay(&self.shell); // (swapping effects: no slide)
        }
        for w in &self.locked {
            w.set_sensitive(true);
        }
        if let Some(keys) = self.keys.take() {
            self.window.remove_controller(&keys);
        }
        self.canvas.grab_focus();
        ACTIVE.with(|a| a.borrow_mut().take());
    }
}

/// The settings changed: show the effect with them at once. (While one is being worked out the
/// changes pile up and the next run takes the latest, so dragging a slider never queues work.)
fn changed(s: &Rc<Session>) {
    s.canvas.set_effect_centre(centre_of(&s.fields));
    s.revision.set(s.revision.get() + 1);
    if let Some(token) = s.cancel_token.borrow().as_ref() {
        token.cancel();
    }
    run_preview(s);
}

/// A closure for a widget's change signal (it holds the session only weakly).
fn on_change(s: &Rc<Session>) -> impl Fn() + 'static {
    let weak: Weak<Session> = Rc::downgrade(s);
    move || {
        if let Some(s) = weak.upgrade() {
            changed(&s);
        }
    }
}

/// Works out the effect with the current settings on a worker thread and shows it on the layer.
fn run_preview(s: &Rc<Session>) {
    if !s.preview.is_active() || s.finishing.get() || s.running.get() {
        return;
    }
    let g = s.revision.get();
    if s.shown.get() == g {
        return;
    }
    s.running.set(true);
    s.spinner.start();
    let params = s.params();
    let (source, kind, w, h) = (s.source.clone(), s.kind, s.w, s.h);
    let base = s.canvas.effect_base(s.layer_id);
    let token = CancellationToken::new();
    *s.cancel_token.borrow_mut() = Some(token.clone());
    let s = s.clone();
    glib::spawn_future_local(async move {
        let worker_token = token.clone();
        let result = gio::spawn_blocking(move || {
            kind.run_cancellable(&params, w, h, crate::effects::pooled_copy(&source), &worker_token).map(|out| prepare(base, out))
        }).await;
        s.running.set(false);
        s.cancel_token.borrow_mut().take();
        s.spinner.stop();

        // A click on Apply/Cancel during a preview waits for the current chunk to stop before
        // starting a final-quality run or closing the session. This avoids duplicate full-image jobs.
        if s.pending_finish.replace(false) {
            let keep = s.pending_keep.get();
            end(&s, keep);
            return;
        }
        match result {
            Ok(Ok(out)) => {
                // A result for settings that have changed since is thrown away.
                if !s.finishing.get() && s.preview.is_active() && s.revision.get() == g {
                    show(&s, out);
                    s.shown.set(g);
                }
            }
            Ok(Err(message)) if message != "cancelled" => {
                if !s.finishing.get() { s.canvas.notice("The effect failed; nothing was changed"); }
            }
            Err(_) => {
                if !s.finishing.get() { s.canvas.notice("The effect worker failed; nothing was changed"); }
            }
            _ => {}
        }
        run_preview(&s); // settings changed while it was working: go again
    });
}

/// An effect's result, with the tiles it gives the layer when they could be put together on the
/// worker thread (then the UI thread only swaps tiles in).
struct Shown {
    pixels: Vec<u32>,
    prepared: Option<crate::doc::PreparedPixels>,
}

/// Runs on the worker, after the effect.
fn prepare(base: Option<Arc<crate::doc::PreviewBase>>, pixels: Vec<u32>) -> Shown {
    let prepared = base.and_then(|b| b.prepare(&pixels));
    Shown { pixels, prepared }
}

fn show(s: &Rc<Session>, out: Shown) {
    match out.prepared {
        Some(prep) => s.canvas.effect_show_prepared(s.layer_id, prep, &out.pixels),
        None => s.canvas.effect_show(s.layer_id, &out.pixels),
    }
    // (Not dropped here: unmapping 64 MB would cost the UI thread. The next preview reuses it.)
    crate::effects::recycle(out.pixels);
}

/// The tick (`keep`) or the cross.
fn end(s: &Rc<Session>, keep: bool) {
    if s.finishing.get() {
        return;
    }
    if s.running.get() {
        s.pending_keep.set(keep);
        s.pending_finish.set(true);
        s.bar.set_sensitive(false);
        if let Some(token) = s.cancel_token.borrow().as_ref() {
            token.cancel();
        }
        return;
    }
    if s.finishing.replace(true) {
        return;
    }
    // (Cancelled or not, the settings are what the effect starts with next time this session.)
    remember(s.kind, s.params());
    if !keep {
        s.canvas.effect_finish(s.layer_id, false);
        s.teardown(true);
        return;
    }
    if s.shown.get() == s.revision.get() {
        // The picture on the canvas already is this one.
        s.canvas.effect_finish(s.layer_id, true);
        s.teardown(true);
        return;
    }
    // Settings changed since the last preview (or there was none): work it out now.
    s.bar.set_sensitive(false);
    s.spinner.start();
    let params = s.params();
    let (source, kind, w, h) = (s.source.clone(), s.kind, s.w, s.h);
    let base = s.canvas.effect_base(s.layer_id);
    let token = CancellationToken::new();
    *s.cancel_token.borrow_mut() = Some(token.clone());
    let s = s.clone();
    glib::spawn_future_local(async move {
        let worker_token = token.clone();
        let result = gio::spawn_blocking(move || {
            kind.run_cancellable(&params, w, h, crate::effects::pooled_copy(&source), &worker_token).map(|out| prepare(base, out))
        }).await;
        s.cancel_token.borrow_mut().take();
        let keep = match result {
            Ok(Ok(out)) => {
                show(&s, out);
                true
            }
            Ok(Err(message)) if message == "cancelled" => false,
            _ => {
                s.canvas.notice("The effect failed; nothing was changed");
                false
            }
        };
        s.canvas.effect_finish(s.layer_id, keep);
        s.teardown(true);
    });
}

/// Swaps the effect being set up for another one on the same layer: the first is cancelled (the
/// layer is as it was) and the second starts at once, with its bar already in place.
fn swap(s: &Rc<Session>, kind: EffectKind) {
    if kind == s.kind || s.finishing.replace(true) {
        return;
    }
    remember(s.kind, s.params());
    if let Some(token) = s.cancel_token.borrow().as_ref() { token.cancel(); }
    s.canvas.effect_finish(s.layer_id, false);
    s.teardown(false);
    open_inner(&s.window, &s.canvas, s.layer_id, kind, false);
}

/// Starts the effect `kind` on the layer with this id: the bar comes up over the canvas.
/// `anchor` is any widget in the window it belongs to.
pub fn open(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64, kind: EffectKind) {
    open_inner(anchor, canvas, layer_id, kind, true);
}

/// Like `open`, on the effect last used this session (Blur the first time).
pub fn open_last(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64) {
    let kind = LAST.with(Cell::get).unwrap_or(EffectKind::Blur);
    open(anchor, canvas, layer_id, kind);
}

/// (`slide`: whether the bar slides up from the bottom, or is simply there.)
fn open_inner(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64, kind: EffectKind, slide: bool) {
    let Some(window) = anchor.root().and_then(|r| r.dynamic_cast::<gtk::Window>().ok()) else { return };
    let Some(overlay) = window.child().and_then(|c| c.downcast::<gtk::Overlay>().ok()) else { return };
    let Some((w, h, pixels)) = canvas.effect_begin(layer_id) else { return };
    add_style();
    LAST.with(|l| l.set(Some(kind)));

    let (cw, ch) = canvas.canvas_size();
    let min_side = cw.min(ch).max(1) as f64;
    let defs = kind.params();
    let start = remembered(kind).unwrap_or_else(|| Params::defaults(defs));
    let fields: Rc<Vec<Field>> = Rc::new(
        defs.iter()
            .map(|d| build_field(d, start.get(d.key).unwrap_or_else(|| d.default_value()), min_side))
            .collect(),
    );

    // The settings sit side by side in equal cells of a fixed width, each in a spot of its own
    // (see `layout`): the bar's size never depends on the choices, and only starts a second row
    // when there is no more room across.
    let window_w = if window.width() > 0 { window.width() } else { 1400 };
    let most = most_visible(defs).max(1);
    let (cell_w, max_per_line) = geometry(window_w, most);
    let grid = gtk::Grid::new();
    grid.set_column_spacing(COL_GAP);
    grid.set_row_spacing(ROW_GAP);
    grid.set_column_homogeneous(true);
    grid.set_halign(gtk::Align::Center);
    grid.set_valign(gtk::Align::Start);
    let spots: Vec<gtk::Box> = (0..most).map(|_| gtk::Box::new(gtk::Orientation::Vertical, 0)).collect();
    for b in &spots {
        b.set_can_target(false);
        grid.attach(b, 0, 0, 1, 1);
    }
    for f in fields.iter() {
        grid.attach(&f.row, 0, 0, 1, 1);
    }
    set_cell_width(&fields, &spots, cell_w);
    layout(&fields, &spots, &grid, max_per_line);
    // Every spot is as tall as the tallest setting the effect has (shown or not, measured once the
    // styles apply), so a row never grows or shrinks when a choice changes what is in it.
    grid.connect_realize({
        let (fields, spots) = (fields.clone(), spots.clone());
        move |_| {
            // (GTK measures a hidden widget as nothing: show each one for a moment to measure it.)
            let tallest = fields
                .iter()
                .map(|f| {
                    let shown = f.row.is_visible();
                    f.row.set_visible(true);
                    let h = f.row.measure(gtk::Orientation::Vertical, -1).1;
                    f.row.set_visible(shown);
                    h
                })
                .max()
                .unwrap_or(0);
            for b in &spots {
                b.set_size_request(b.width_request(), tallest);
            }
        }
    });

    // The notch: the name, then the little controls. Nothing in here ever changes size.
    // The name is a button: it opens the list of effects, to swap this one for another.
    let title = gtk::MenuButton::new();
    title.add_css_class("ink-fx-titlebtn");
    title.set_focusable(false);
    title.set_direction(gtk::ArrowType::Up);
    title.set_tooltip_text(Some("Switch to another effect"));
    title.set_child(Some(&gtk::Label::new(Some(&format!("{}  ▾", kind.name())))));
    let menu = gtk::Popover::new();
    menu.set_has_arrow(false);
    // (The session does not exist yet: the list finds it through this once it does.)
    let slot: Rc<RefCell<Weak<Session>>> = Rc::new(RefCell::new(Weak::new()));
    let menu_list = picker(Some(kind), 3, {
        let slot = slot.clone();
        Rc::new(move |b: &gtk::Button, k: EffectKind| {
            if let Some(p) = b.ancestor(gtk::Popover::static_type()).and_then(|w| w.downcast::<gtk::Popover>().ok()) {
                p.popdown();
            }
            let session = slot.borrow().upgrade();
            if let Some(s) = session {
                glib::idle_add_local_once(move || swap(&s, k));
            }
        })
    });
    menu.set_child(Some(&menu_list));
    title.set_popover(Some(&menu));
    let spinner = gtk::Spinner::new(); // (always there, so showing it moves nothing)
    spinner.set_size_request(14, 14);
    spinner.set_valign(gtk::Align::Center);

    let preview = gtk::ToggleButton::with_label("●  Preview");
    preview.add_css_class("ink-fx-preview");
    preview.set_active(true);
    preview.set_focusable(false);
    preview.set_tooltip_text(Some("Show the effect live (off: the original)"));
    let reset = gtk::Button::with_label("Reset");
    reset.set_focusable(false);
    reset.set_tooltip_text(Some("Back to the default settings"));
    let cancel = gtk::Button::with_label("✕");
    cancel.add_css_class("ink-fx-round");
    cancel.set_focusable(false);
    cancel.set_margin_start(6);
    cancel.set_tooltip_text(Some("Cancel (Esc)"));
    let ok = gtk::Button::with_label("✓");
    ok.add_css_class("ink-fx-round");
    ok.add_css_class("ink-fx-ok");
    ok.set_focusable(false);
    ok.set_tooltip_text(Some("Apply (Enter)"));
    let fold = gtk::Button::with_label("▾");
    fold.add_css_class("ink-fx-fold");
    fold.set_focusable(false);
    fold.set_tooltip_text(Some("Hide the settings to look at the picture"));

    let notch = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    notch.add_css_class("ink-fx-notch");
    notch.set_halign(gtk::Align::Center);
    for w in [
        title.upcast_ref::<gtk::Widget>(),
        spinner.upcast_ref(),
        preview.upcast_ref(),
        reset.upcast_ref(),
        cancel.upcast_ref(),
        ok.upcast_ref(),
        fold.upcast_ref(),
    ] {
        notch.append(w);
    }
    spinner.set_margin_end(2);

    // The settings under it (never narrower than the notch, so it reads as a tab on top).
    let body = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    body.add_css_class("ink-fx-body");
    body.set_halign(gtk::Align::Fill);
    body.set_size_request(notch.measure(gtk::Orientation::Horizontal, -1).1 + 40, -1);
    body.append(&grid);
    grid.set_hexpand(true);
    let body_rev = gtk::Revealer::new();
    body_rev.set_transition_type(gtk::RevealerTransitionType::SlideUp);
    body_rev.set_transition_duration(SLIDE_MS);
    body_rev.set_reveal_child(true);
    body_rev.set_child(Some(&body));
    // Once folded away it takes no room at all (so the bar shrinks to the notch, which stays put
    // in the middle and lets clicks through everywhere else).
    body_rev.connect_child_revealed_notify(|r| {
        if !r.reveals_child() && !r.is_child_revealed() {
            r.set_visible(false);
        }
    });
    {
        let (body_rev, notch) = (body_rev.clone(), notch.clone());
        fold.connect_clicked(move |b| {
            if body_rev.reveals_child() {
                body_rev.set_reveal_child(false);
                notch.add_css_class("collapsed");
                b.set_label("▴");
                b.set_tooltip_text(Some("Show the settings"));
            } else {
                body_rev.set_visible(true);
                body_rev.set_reveal_child(true);
                notch.remove_css_class("collapsed");
                b.set_label("▾");
                b.set_tooltip_text(Some("Hide the settings to look at the picture"));
            }
        });
    }

    let bar = gtk::Box::new(gtk::Orientation::Vertical, 0);
    bar.add_css_class("ink-fx");
    bar.append(&notch);
    bar.append(&body_rev);

    // It slides up from the bottom edge, and back down when done.
    let shell = gtk::Revealer::new();
    shell.set_transition_type(gtk::RevealerTransitionType::SlideUp);
    shell.set_transition_duration(SLIDE_MS);
    shell.set_halign(gtk::Align::Center);
    shell.set_valign(gtk::Align::End);
    shell.set_margin_bottom(10);
    shell.set_child(Some(&bar));

    // The dock's panels (layers, brush...) are locked until it is done; the canvas is not, so the
    // picture can still be panned, zoomed and turned to look at the preview.
    let mut locked = Vec::new();
    if let Some(dock) = overlay.child().and_then(|c| c.downcast::<gtk::Overlay>().ok()) {
        let canvas_widget: &gtk::Widget = canvas.upcast_ref();
        let mut child = dock.first_child();
        while let Some(w) = child {
            // (Not the colour wheel: the bar's own colour settings open it.)
            if &w != canvas_widget && !w.has_css_class("ink-wheel") {
                w.set_sensitive(false);
                locked.push(w.clone());
            }
            child = w.next_sibling();
        }
    }
    if !slide {
        shell.set_reveal_child(true); // (already there: set before it is shown, nothing to animate)
    }
    overlay.add_overlay(&shell);

    let s = Rc::new(Session {
        canvas: canvas.clone(),
        layer_id,
        kind,
        w,
        h,
        source: Arc::new(pixels),
        fields: fields.clone(),
        revision: Cell::new(0),
        shown: Cell::new(u64::MAX),
        running: Cell::new(false),
        cancel_token: RefCell::new(None),
        pending_finish: Cell::new(false),
        pending_keep: Cell::new(false),
        finishing: Cell::new(false),
        preview: preview.clone(),
        spinner,
        overlay,
        window: window.clone(),
        shell: shell.clone(),
        bar: bar.clone(),
        grid: grid.clone(),
        spots,
        max_per_line: Cell::new(max_per_line),
        cell_w: Cell::new(cell_w),
        most,
        locked,
        keys: RefCell::new(None),
    });

    for f in fields.iter() {
        match &f.input {
            Input::Slider(scale) => {
                let c = on_change(&s);
                scale.connect_value_changed(move |_| c());
            }
            Input::Choice(dd) => {
                let c = on_change(&s);
                let weak: Weak<Session> = Rc::downgrade(&s);
                dd.connect_selected_notify(move |_| {
                    if let Some(s) = weak.upgrade() {
                        layout(&s.fields, &s.spots, &s.grid, s.max_per_line.get());
                    }
                    c();
                });
            }
            Input::Toggle(sw) => {
                let c = on_change(&s);
                sw.connect_active_notify(move |_| c());
            }
            Input::Colour(button) => {
                let c = on_change(&s);
                button.connect_changed(move |_| c());
            }
            Input::Angle(scale) => {
                let c = on_change(&s);
                scale.connect_value_changed(move |_| c());
            }
        }
    }
    {
        let weak: Weak<Session> = Rc::downgrade(&s);
        preview.connect_toggled(move |sw| {
            sw.set_label(if sw.is_active() { "●  Preview" } else { "○  Preview" });
            let Some(s) = weak.upgrade() else { return };
            if sw.is_active() {
                run_preview(&s);
            } else if !s.finishing.get() {
                if let Some(token) = s.cancel_token.borrow().as_ref() { token.cancel(); }
                s.shown.set(u64::MAX); // the original is back on the canvas
                s.canvas.effect_restore(s.layer_id);
            }
        });
    }
    {
        let weak: Weak<Session> = Rc::downgrade(&s);
        reset.connect_clicked(move |_| {
            let Some(s) = weak.upgrade() else { return };
            for f in s.fields.iter() {
                f.input.set(f.def.default_value());
            }
            layout(&s.fields, &s.spots, &s.grid, s.max_per_line.get());
            changed(&s);
        });
    }
    for (button, keep) in [(&ok, true), (&cancel, false)] {
        let weak: Weak<Session> = Rc::downgrade(&s);
        button.connect_clicked(move |_| {
            if let Some(s) = weak.upgrade() {
                end(&s, keep);
            }
        });
    }
    {
        // Enter applies it, Esc cancels it, wherever the focus is in the window.
        let keys = gtk::EventControllerKey::new();
        keys.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak: Weak<Session> = Rc::downgrade(&s);
        keys.connect_key_pressed(move |_, key, _, _| {
            let Some(s) = weak.upgrade() else { return glib::Propagation::Proceed };
            // (While the effect list is open, its keys are its own.)
            let in_menu = gtk::prelude::GtkWindowExt::focus(&s.window)
                .map_or(false, |f| f.ancestor(gtk::Popover::static_type()).is_some());
            if in_menu {
                return glib::Propagation::Proceed;
            }
            match key {
                gdk::Key::Escape => {
                    end(&s, false);
                    glib::Propagation::Stop
                }
                gdk::Key::Return | gdk::Key::KP_Enter | gdk::Key::ISO_Enter => {
                    // Enter in a number box confirms the number, not the effect.
                    if gtk::prelude::GtkWindowExt::focus(&s.window).map_or(false, |f| f.is::<gtk::Text>()) {
                        return glib::Propagation::Proceed;
                    }
                    end(&s, true);
                    glib::Propagation::Stop
                }
                _ => glib::Propagation::Proceed,
            }
        });
        window.add_controller(keys.clone());
        *s.keys.borrow_mut() = Some(keys);
    }

    {
        // The window may change size under it (fullscreen, a resize): fit the rows to it again.
        let weak: Weak<Session> = Rc::downgrade(&s);
        let last = Cell::new(window_w);
        let _ = shell.add_tick_callback(move |_, _| {
            let Some(s) = weak.upgrade() else { return glib::ControlFlow::Break };
            if s.finishing.get() {
                return glib::ControlFlow::Break;
            }
            let w = s.overlay.width();
            if w > 0 && w != last.replace(w) {
                let (cell_w, n) = geometry(w, s.most);
                if cell_w != s.cell_w.get() {
                    s.cell_w.set(cell_w);
                    set_cell_width(&s.fields, &s.spots, cell_w);
                }
                if n != s.max_per_line.get() {
                    s.max_per_line.set(n);
                    layout(&s.fields, &s.spots, &s.grid, n);
                }
            }
            glib::ControlFlow::Continue
        });
    }
    *slot.borrow_mut() = Rc::downgrade(&s);
    {
        // (Revealed once it is on screen, or there would be nothing to see slide.)
        let shell = shell.clone();
        if slide {
            glib::idle_add_local_once(move || shell.set_reveal_child(true));
        }
    }

    {
        // Effects with a centre: a handle on the canvas shows it, and dragging it (pen or mouse)
        // moves the "Centre X / Y" sliders with it.
        let weak: Weak<Session> = Rc::downgrade(&s);
        canvas.connect_effect_centre(Some(Rc::new(move |u, v| {
            let Some(s) = weak.upgrade() else { return };
            for f in s.fields.iter() {
                let n = match f.def.key {
                    "cx" => u,
                    "cy" => v,
                    _ => continue,
                };
                f.input.set(Value::Num(n * 100.0));
            }
        })));
        canvas.set_effect_centre(centre_of(&s.fields));
    }

    ACTIVE.with(|a| *a.borrow_mut() = Some(s.clone()));
    run_preview(&s);
}
