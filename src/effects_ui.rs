//! The effect bar: where an effect's settings are set, over the canvas.
//!
//! Every effect gets the same bar, built from its list of settings (`effects::ParamDef`): a
//! slider for a number, a drop-down for a choice, a switch, a colour button, in equal cells side by
//! side. The bar is exactly as wide as what shows (a setting that only matters for one choice, say
//! the angle of a motion blur, takes no room while that choice is not picked); only when the window
//! is too narrow for them all do they go onto a second row.
//!
//! A small notch sits on top of the settings: the effect's name, the preview switch, Reset, the
//! round buttons (tick = keep it as ONE undo step, cross = put the layer back exactly as it was)
//! and a fold button that slides the settings away so the picture can be looked at; the notch
//! stays to bring them back (and to apply or cancel).
//!
//! The effect is previewed live on the layer: the result is worked out on a worker thread a
//! moment after the last change and shown as an open edit of the layer. While the bar is up the
//! dock's panels are locked, so nothing else can touch the layer (the view, and F11, still work).
//! The settings of each effect are remembered until the app closes.

use crate::canvas::InkCanvas;
use crate::effects::{EffectKind, Kind, ParamDef, Params, Value};
use crate::dock::DOCK_RESERVE;
use gtk4 as gtk;
use gtk::{cairo, gdk, gio, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::Arc;
use std::time::Duration;

/// The width of every setting's cell when there is room (it never changes as values change)...
const CELL_W: i32 = 144;
/// ...and the least it shrinks to before settings go onto another row.
const MIN_CELL: i32 = 112;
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
.ink-fx colorbutton button {
    padding: 2px 4px;
}
.ink-fx colorbutton colorswatch {
    border-radius: 6px;
    border: 1px solid alpha(white, 0.55);
    min-width: 34px;
    min-height: 16px;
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
    margin: 0;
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
/* Switches: a clear outline and a pale knob, blue when on (grey on grey was hard to see). */
.ink-fx switch {
    min-width: 44px;
    min-height: 24px;
    background: alpha(white, 0.22);
    border: 1px solid alpha(white, 0.45);
    border-radius: 99px;
    box-shadow: none;
    outline: none;
}
.ink-fx switch:checked {
    background: #8ab4f8;
    border-color: #8ab4f8;
}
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
.ink-fx switch slider {
    background: #f4f4f6;
    border: none;
    border-radius: 99px;
    min-width: 20px;
    min-height: 20px;
    margin: 1px;
    box-shadow: 0 1px 2px alpha(black, 0.45);
}
";

thread_local! {
    static REMEMBERED: RefCell<Vec<(EffectKind, Params)>> = const { RefCell::new(Vec::new()) };
    static STYLED: Cell<bool> = const { Cell::new(false) };
    /// The effect being set up (the widgets only hold it weakly, so it is not a loop).
    static ACTIVE: RefCell<Option<Rc<Session>>> = const { RefCell::new(None) };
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
    Colour(gtk::ColorDialogButton),
    /// The number of a direction wheel, in degrees (the wheel next to it draws and sets it).
    Angle(gtk::SpinButton),
}

impl Input {
    fn value(&self) -> Value {
        match self {
            Input::Slider(s) => Value::Num(s.value()),
            Input::Choice(d) => Value::Index(d.selected() as usize),
            Input::Toggle(t) => Value::Flag(t.is_active()),
            Input::Angle(s) => Value::Num(s.value()),
            Input::Colour(b) => {
                let c = b.rgba();
                let byte = |v: f32| (v * 255.0).round().clamp(0.0, 255.0) as u8;
                Value::Colour([byte(c.red()), byte(c.green()), byte(c.blue())])
            }
        }
    }

    fn set(&self, v: Value) {
        match (self, v) {
            (Input::Slider(s), Value::Num(n)) => s.set_value(n),
            (Input::Choice(d), Value::Index(i)) => d.set_selected(i as u32),
            (Input::Toggle(t), Value::Flag(f)) => t.set_active(f),
            (Input::Angle(s), Value::Num(n)) => s.set_value(n.rem_euclid(360.0).round()),
            (Input::Colour(b), Value::Colour(c)) => {
                b.set_rgba(&gdk::RGBA::new(c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 1.0))
            }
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
            // The number next to it shares the slider's adjustment: type a value, or drag.
            let digits: u32 = if step >= 1.0 { 0 } else if step >= 0.1 { 1 } else { 2 };
            let spin = gtk::SpinButton::new(Some(&scale.adjustment()), step, digits);
            spin.set_width_chars(5);
            spin.set_valign(gtk::Align::Center);
            spin.connect_output(move |s| {
                s.set_text(&format_number(s.value(), step, unit));
                glib::Propagation::Stop
            });
            // (What is typed may carry the unit: take the number out of it.)
            spin.connect_input(|s| {
                let t: String = s.text().chars().filter(|c| c.is_ascii_digit() || *c == '.' || *c == '-').collect();
                Some(t.parse::<f64>().map_err(|_| ()))
            });
            // Enter in the box takes the number, and hands the keyboard back (so the next Enter applies).
            spin.connect_activate(|s| {
                if let Some(root) = s.root() {
                    root.set_focus(None::<&gtk::Widget>);
                }
            });
            spin.update();
            // No arrows (the slider does that job): hide the buttons themselves. (Shrinking their
            // icons to 0px in CSS makes GTK complain about every icon lookup.)
            let mut child = spin.first_child();
            while let Some(w) = child {
                child = w.next_sibling();
                if !w.is::<gtk::Text>() {
                    w.set_visible(false);
                }
            }
            spin.set_halign(gtk::Align::End);
            // The name and the number share a line, the slider has the cell's whole width under it.
            let head = gtk::Box::new(gtk::Orientation::Horizontal, 4);
            head.set_size_request(-1, 24);
            head.append(&name_label(def.label));
            head.append(&spin);
            let row = gtk::Box::new(gtk::Orientation::Vertical, 2);
            row.set_size_request(CELL_W, -1);
            row.set_valign(gtk::Align::Start);
            row.append(&head);
            row.append(&scale);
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
            let spin = gtk::SpinButton::with_range(0.0, 359.0, 1.0);
            spin.set_wrap(true);
            spin.set_digits(0);
            spin.set_width_chars(4);
            spin.set_valign(gtk::Align::Center);
            spin.connect_output(|s| {
                s.set_text(&format!("{}°", s.value().round() as i32));
                glib::Propagation::Stop
            });
            spin.connect_input(|s| {
                let t: String = s.text().chars().filter(|c| c.is_ascii_digit() || *c == '-').collect();
                Some(t.parse::<f64>().map(|v| v.rem_euclid(360.0)).map_err(|_| ()))
            });
            spin.connect_activate(|s| {
                if let Some(root) = s.root() {
                    root.set_focus(None::<&gtk::Widget>);
                }
            });
            if let Value::Num(v) = start {
                spin.set_value(v.rem_euclid(360.0).round());
            }
            spin.update();
            let mut child = spin.first_child();
            while let Some(w) = child {
                child = w.next_sibling();
                if !w.is::<gtk::Text>() {
                    w.set_visible(false);
                }
            }
            // The wheel: drag anywhere on it, the pointer turns to where you are (and snaps near
            // the 45° marks); the number next to it is the same value, typed.
            let dial = gtk::DrawingArea::new();
            dial.set_content_width(DIAL as i32);
            dial.set_content_height(DIAL as i32);
            dial.set_valign(gtk::Align::Center);
            dial.set_cursor_from_name(Some("pointer"));
            dial.set_tooltip_text(Some("Drag to turn (0° is right, 90° is up)"));
            let spin_w = spin.downgrade();
            dial.set_draw_func(move |_, cr, w, h| {
                let Some(spin) = spin_w.upgrade() else { return };
                draw_dial(cr, w as f64, h as f64, spin.value());
            });
            let drag = gtk::GestureDrag::new();
            let start_at = Rc::new(Cell::new((0.0f64, 0.0f64)));
            {
                let (spin_w, start_at) = (spin.downgrade(), start_at.clone());
                drag.connect_drag_begin(move |_, x, y| {
                    start_at.set((x, y));
                    dial_drag(&spin_w, x, y);
                });
            }
            {
                let spin_w = spin.downgrade();
                drag.connect_drag_update(move |_, ox, oy| {
                    let (sx, sy) = start_at.get();
                    dial_drag(&spin_w, sx + ox, sy + oy);
                });
            }
            dial.add_controller(drag);
            let dial_w = dial.downgrade();
            spin.connect_value_changed(move |_| {
                if let Some(d) = dial_w.upgrade() {
                    d.queue_draw();
                }
            });
            let row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
            row.set_size_request(CELL_W, 32);
            row.set_valign(gtk::Align::Start);
            let name = name_label(def.label);
            name.set_valign(gtk::Align::Center);
            row.append(&name);
            row.append(&spin);
            row.append(&dial);
            Field { def, row, input: Input::Angle(spin) }
        }
        Kind::Colour { .. } => {
            let dialog = gtk::ColorDialog::new();
            dialog.set_with_alpha(false);
            let button = gtk::ColorDialogButton::new(Some(dialog));
            let row = one_line(&name_label(def.label), &button);
            let field = Field { def, row, input: Input::Colour(button) };
            field.input.set(start);
            field
        }
    }
}

/// The size of a direction wheel.
const DIAL: f64 = 30.0;

/// The wheel: a disc with ticks at the four directions and a pointer at `degrees`.
fn draw_dial(cr: &cairo::Context, w: f64, h: f64, degrees: f64) {
    let (cx, cy) = (w / 2.0, h / 2.0);
    let r = w.min(h) / 2.0 - 2.0;
    cr.arc(cx, cy, r, 0.0, std::f64::consts::TAU);
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.12);
    let _ = cr.fill_preserve();
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.55);
    cr.set_line_width(1.3);
    let _ = cr.stroke();
    cr.set_line_width(1.0);
    for i in 0..4 {
        let a = i as f64 * std::f64::consts::FRAC_PI_2;
        cr.move_to(cx + (r - 3.0) * a.cos(), cy - (r - 3.0) * a.sin());
        cr.line_to(cx + r * a.cos(), cy - r * a.sin());
    }
    let _ = cr.stroke();
    let a = degrees.to_radians();
    let (px, py) = (cx + (r - 4.0) * a.cos(), cy - (r - 4.0) * a.sin());
    cr.set_source_rgb(0.54, 0.71, 0.97);
    cr.set_line_width(2.4);
    cr.set_line_cap(cairo::LineCap::Round);
    cr.move_to(cx, cy);
    cr.line_to(px, py);
    let _ = cr.stroke();
    cr.arc(px, py, 3.0, 0.0, std::f64::consts::TAU);
    let _ = cr.fill();
}

/// Points the wheel's number at the pointer: the angle from the wheel's centre to (x, y), snapped
/// to the 45° marks when close to one.
fn dial_drag(spin: &glib::WeakRef<gtk::SpinButton>, x: f64, y: f64) {
    let Some(spin) = spin.upgrade() else { return };
    let a = (-(y - DIAL / 2.0)).atan2(x - DIAL / 2.0).to_degrees().rem_euclid(360.0);
    let mark = (a / 45.0).round() * 45.0;
    let v = if (a - mark).abs() < 4.0 { mark } else { a.round() };
    spin.set_value(v.rem_euclid(360.0));
}

/// The list of effects as compact chips under their headings, `per_line` to a row. `on_pick` is
/// called with the chip clicked and its effect; `current` (if any) is lit. Used by the dock's
/// effects page and by the bar's name button.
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

/// The most settings that can show at once, over every way of picking the choices.
fn most_visible(defs: &[ParamDef]) -> usize {
    let always = defs.iter().filter(|d| d.when.is_none()).count();
    let mut keys: Vec<&str> = defs.iter().filter_map(|d| d.when.map(|w| w.0)).collect();
    keys.sort_unstable();
    keys.dedup();
    let mut extra = 0;
    for key in keys {
        let options = match defs.iter().find(|d| d.key == key).map(|d| d.kind) {
            Some(Kind::Choice { options, .. }) => options.len(),
            _ => 0,
        };
        extra += (0..options)
            .map(|v| defs.iter().filter(|d| matches!(d.when, Some((k, a)) if k == key && a.contains(&v))).count())
            .max()
            .unwrap_or(0);
    }
    always + extra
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

/// Gives every cell this width.
fn set_cell_width(fields: &[Field], w: i32) {
    for f in fields {
        f.row.set_size_request(w, -1);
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

/// Shows the settings that apply and packs them side by side, left to right: a hidden setting
/// takes no room at all, so the bar is exactly as wide as what is showing. Only when more settings
/// show than fit across (`max_per_line`) do they go onto extra rows, spread evenly.
fn layout(fields: &[Field], grid: &gtk::Grid, max_per_line: usize) {
    let mut shown = Vec::new();
    for f in fields {
        let show = is_shown(fields, f);
        f.row.set_visible(show);
        if show {
            shown.push(f);
        }
    }
    let count = shown.len().max(1);
    let rows = count.div_ceil(max_per_line.max(1));
    let per_line = count.div_ceil(rows);
    for (i, f) in shown.into_iter().enumerate() {
        place(grid, &f.row, (i % per_line) as i32, (i / per_line) as i32);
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
    s.revision.set(s.revision.get() + 1);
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
    let s = s.clone();
    glib::spawn_future_local(async move {
        let result = gio::spawn_blocking(move || kind.run(&params, w, h, (*source).clone())).await;
        s.running.set(false);
        s.spinner.stop();
        match result {
            Ok(out) => {
                // (A result for settings that have changed since is thrown away.)
                if !s.finishing.get() && s.preview.is_active() && s.revision.get() == g {
                    s.canvas.effect_show(s.layer_id, &out);
                    s.shown.set(g);
                }
                run_preview(&s); // settings changed while it was working: go again
            }
            Err(_) => s.canvas.notice("The effect failed; nothing was changed"),
        }
    });
}

/// The tick (`keep`) or the cross.
fn end(s: &Rc<Session>, keep: bool) {
    if s.finishing.replace(true) {
        return;
    }
    if !keep {
        s.canvas.effect_finish(s.layer_id, false);
        s.teardown(true);
        return;
    }
    remember(s.kind, s.params());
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
    let s = s.clone();
    glib::spawn_future_local(async move {
        let result = gio::spawn_blocking(move || kind.run(&params, w, h, (*source).clone())).await;
        let keep = match result {
            Ok(out) => {
                s.canvas.effect_show(s.layer_id, &out);
                true
            }
            Err(_) => {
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
    s.canvas.effect_finish(s.layer_id, false);
    s.teardown(false);
    open_inner(&s.window, &s.canvas, s.layer_id, kind, false);
}

/// Starts the effect `kind` on the layer with this id: the bar comes up over the canvas.
/// `anchor` is any widget in the window it belongs to.
pub fn open(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64, kind: EffectKind) {
    open_inner(anchor, canvas, layer_id, kind, true);
}

/// (`slide`: whether the bar slides up from the bottom, or is simply there.)
fn open_inner(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64, kind: EffectKind, slide: bool) {
    let Some(window) = anchor.root().and_then(|r| r.dynamic_cast::<gtk::Window>().ok()) else { return };
    let Some(overlay) = window.child().and_then(|c| c.downcast::<gtk::Overlay>().ok()) else { return };
    let Some((w, h, pixels)) = canvas.effect_begin(layer_id) else { return };
    add_style();

    let (cw, ch) = canvas.canvas_size();
    let min_side = cw.min(ch).max(1) as f64;
    let defs = kind.params();
    let start = remembered(kind).unwrap_or_else(|| Params::defaults(defs));
    let fields: Rc<Vec<Field>> = Rc::new(
        defs.iter()
            .map(|d| build_field(d, start.get(d.key).unwrap_or_else(|| d.default_value()), min_side))
            .collect(),
    );

    // The settings sit side by side in equal cells of a fixed width. The bar is as wide as the
    // settings that show (a hidden one takes no room), and only starts a second row when there
    // is no more room across.
    let window_w = if window.width() > 0 { window.width() } else { 1400 };
    let most = most_visible(defs).max(1);
    let (cell_w, max_per_line) = geometry(window_w, most);
    let grid = gtk::Grid::new();
    grid.set_column_spacing(COL_GAP);
    grid.set_row_spacing(ROW_GAP);
    grid.set_column_homogeneous(true);
    grid.set_halign(gtk::Align::Center);
    grid.set_valign(gtk::Align::Start);
    for f in fields.iter() {
        grid.attach(&f.row, 0, 0, 1, 1);
    }
    set_cell_width(&fields, cell_w);
    layout(&fields, &grid, max_per_line);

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
            if &w != canvas_widget {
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
        finishing: Cell::new(false),
        preview: preview.clone(),
        spinner,
        overlay,
        window: window.clone(),
        shell: shell.clone(),
        bar: bar.clone(),
        grid: grid.clone(),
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
                        layout(&s.fields, &s.grid, s.max_per_line.get());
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
                button.connect_rgba_notify(move |_| c());
            }
            Input::Angle(spin) => {
                let c = on_change(&s);
                spin.connect_value_changed(move |_| c());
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
            layout(&s.fields, &s.grid, s.max_per_line.get());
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
                    set_cell_width(&s.fields, cell_w);
                }
                if n != s.max_per_line.get() {
                    s.max_per_line.set(n);
                    layout(&s.fields, &s.grid, n);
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

    ACTIVE.with(|a| *a.borrow_mut() = Some(s.clone()));
    run_preview(&s);
}
