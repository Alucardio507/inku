//! The Dynamics page: what follows the pen (`brush::dynamics`). One target at a time (size,
//! opacity, flow, the footprint's turn, and the wet paint's pickup, length, colour and touch-down): whether it
//! follows the pen at all, the values at the two ends of its response, the sensors it reads (up
//! to `MAX_INPUTS`, multiplied together), and for the chosen sensor what it reads over and the
//! curve it goes through (`curve::CurveEditor`).

use super::curve::CurveEditor;
use super::widgets::*;
use super::{Ctx, Edit};
use inku_brush::dynamics::{Binding, Curve, Dynamics, Input, Inputs, Sensor, MAX_INPUTS};
use inku_brush::preset::BrushPreset;
use inku_brush::tool::Tool;
use inku_ui::icon::{self, Icon};
use gtk4 as gtk;
use gtk::prelude::*;
use std::cell::Cell;
use std::rc::Rc;

/// What a binding drives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    Size,
    Opacity,
    Flow,
    Angle,
    Pickup,
    Length,
    Colour,
    Tap,
}

/// The targets in the chooser's order: name, tooltip.
const TARGETS: [(Target, &str, &str); 8] = [
    (Target::Size, "Size", "The brush's size, between the two values (fractions of its biggest size)."),
    (Target::Opacity, "Opacity", "The stroke's opacity, as a fraction of the opacity setting."),
    (Target::Flow, "Flow", "How much each stamp builds up, as a fraction of the flow setting."),
    (Target::Angle, "Angle", "Turns the footprint (a full turn is 100%), on top of its direction."),
    (Target::Pickup, "Pickup", "Wet paint: how much fresh paint the brush takes, as a fraction of the setting."),
    (Target::Length, "Length", "Wet paint: how far its paint travels, as a fraction of the setting."),
    (Target::Colour, "Colour", "Wet paint: how much of the current colour it loads, as a fraction of the setting."),
    (Target::Tap, "Touch-down", "Wet paint: how much the dab where the pen touches down lays, as a fraction of the setting (on: a light touch leaves a light mark)."),
];

/// The sensors in the chooser's order: name, tooltip.
const SENSORS: [(Sensor, &str, &str); 7] = [
    (Sensor::Pressure, "Pressure", "How hard the pen presses."),
    (Sensor::Tilt { max: 60.0 }, "Tilt", "How far the pen leans from upright."),
    (Sensor::Azimuth, "Direction", "Which way the pen leans, as a fraction of a turn."),
    (Sensor::Rotation, "Rotation", "The pen's barrel rotation (pens that report it)."),
    (Sensor::Speed { max: 2000.0 }, "Speed", "How fast the pen moves."),
    (Sensor::Distance { span: 400.0 }, "Distance", "How far along the stroke: a taper-in or fade-in."),
    (Sensor::Time { span: 800.0 }, "Time", "How long since the stroke began."),
];

/// Which of `SENSORS` this sensor is (whatever its numbers).
fn sensor_index(s: Sensor) -> usize {
    SENSORS.iter().position(|(k, _, _)| std::mem::discriminant(k) == std::mem::discriminant(&s)).unwrap_or(0)
}

/// What the two ends of a sensor's reading mean, for the captions under the range.
fn sensor_ends(s: Sensor) -> (&'static str, &'static str) {
    match s {
        Sensor::Pressure => ("light touch", "hard touch"),
        Sensor::Tilt { .. } => ("upright", "leaning"),
        Sensor::Azimuth | Sensor::Rotation => ("0°", "full turn"),
        Sensor::Speed { .. } => ("still", "fast"),
        Sensor::Distance { .. } | Sensor::Time { .. } => ("start", "later"),
    }
}

/// A sensor's own number on its slider (0..=100): what it is called, and the conversions.
struct Param {
    title: &'static str,
    max: f64,
    unit: &'static str,
}

fn param(s: Sensor) -> Option<(Param, f64)> {
    match s {
        Sensor::Tilt { max } => Some((Param { title: "Full at a lean of", max: 90.0, unit: "°" }, max)),
        Sensor::Speed { max } => Some((Param { title: "Full at a speed of", max: 6000.0, unit: " px/s" }, max)),
        Sensor::Distance { span } => Some((Param { title: "Full after", max: 4000.0, unit: " px" }, span)),
        Sensor::Time { span } => Some((Param { title: "Full after", max: 5000.0, unit: " ms" }, span)),
        _ => None,
    }
}

/// Sensor numbers are quadratic on their slider, so the small values get most of its travel.
fn param_from_slider(v: f64, max: f64) -> f64 {
    let t = (v / 100.0).clamp(0.0, 1.0);
    (max * t * t).max(1.0)
}

fn slider_from_param(p: f64, max: f64) -> f64 {
    (p / max).clamp(0.0, 1.0).sqrt() * 100.0
}

fn with_param(s: Sensor, v: f64) -> Sensor {
    match s {
        Sensor::Tilt { .. } => Sensor::Tilt { max: v },
        Sensor::Speed { .. } => Sensor::Speed { max: v },
        Sensor::Distance { .. } => Sensor::Distance { span: v },
        Sensor::Time { .. } => Sensor::Time { span: v },
        other => other,
    }
}

fn binding(d: &Dynamics, t: Target) -> Binding {
    match t {
        Target::Size => d.size,
        Target::Opacity => d.opacity,
        Target::Flow => d.flow,
        Target::Angle => d.angle,
        Target::Pickup => d.pickup,
        Target::Length => d.length,
        Target::Colour => d.colour,
        Target::Tap => d.tap,
    }
}

fn binding_mut(d: &mut Dynamics, t: Target) -> &mut Binding {
    match t {
        Target::Size => &mut d.size,
        Target::Opacity => &mut d.opacity,
        Target::Flow => &mut d.flow,
        Target::Angle => &mut d.angle,
        Target::Pickup => &mut d.pickup,
        Target::Length => &mut d.length,
        Target::Colour => &mut d.colour,
        Target::Tap => &mut d.tap,
    }
}

/// The values a binding without a range of its own uses (as `brush::program` does).
fn default_range(t: Target, ctx: &Ctx) -> (f64, f64) {
    match t {
        Target::Size => ctx.default_range,
        Target::Opacity | Target::Flow => (0.1, 1.0),
        _ => (0.0, 1.0),
    }
}

/// Does the target mean anything for this tool (shown), and for this preset (not dimmed)?
fn applies(t: Target, tool: Tool, o: &BrushPreset) -> (bool, bool) {
    let wet = tool == Tool::Blend || o.ink.wet;
    match t {
        Target::Size | Target::Opacity => (true, true),
        Target::Flow | Target::Angle => (tool != Tool::Blend, !wet),
        Target::Pickup | Target::Length | Target::Colour => (true, wet),
        Target::Tap => (true, wet && o.wet.charge > 0.0),
    }
}

/// Curve shortcuts: name, tooltip, curve (`None`: the target's own).
const SHAPES: [(&str, &str, Curve); 4] = [
    ("Default", "The target's own response (for size, the tool's).", Curve::Default),
    ("Linear", "The response is the reading.", Curve::Linear),
    ("Soft", "A light touch already does a lot.", Curve::Power(0.5)),
    ("Firm", "It takes a firm touch to do much.", Curve::Power(2.0)),
];

pub(super) struct DynamicsPage {
    pub(super) root: gtk::Box,
    edit: Edit,
    /// The target and the input (of its inputs) being edited.
    target: Cell<Target>,
    input: Cell<usize>,
    /// What the page last showed (handlers work from it).
    shown: Cell<(BrushPreset, Ctx)>,
    /// The page is setting its widgets (`show`): their handlers must not edit. (The editor has
    /// the same guard, but the page also shows itself again when another target or input is
    /// chosen, and a slider set to its rounded position would otherwise write that back.)
    syncing: Cell<bool>,
    targets: Vec<gtk::ToggleButton>,
    on_label: gtk::Label,
    on: gtk::Switch,
    detail: gtk::Box,
    range: Rc<Range>,
    lo_caption: gtk::Label,
    hi_caption: gtk::Label,
    inputs: Vec<gtk::ToggleButton>,
    add: gtk::Button,
    remove: gtk::Button,
    sensors: Vec<gtk::ToggleButton>,
    param_row: gtk::Box,
    param_title: gtk::Label,
    param: gtk::Scale,
    /// The number at the slider's right end (each sensor has its own).
    param_max: Rc<Cell<f64>>,
    param_val: gtk::Label,
    shapes: Vec<gtk::ToggleButton>,
    curve: Rc<CurveEditor>,
}

impl DynamicsPage {
    pub(super) fn new(edit: Edit) -> Rc<DynamicsPage> {
        let chip = |label: &str, tip: &str| {
            let b = gtk::ToggleButton::with_label(label);
            b.add_css_class("ink-chip");
            b.set_focusable(false);
            b.set_tooltip_text(Some(tip));
            b
        };
        let row = || {
            let r = gtk::Box::new(gtk::Orientation::Horizontal, 4);
            r.set_homogeneous(true);
            r
        };
        let (pen_targets, wet_targets) = (row(), row());
        let mut targets: Vec<gtk::ToggleButton> = Vec::new();
        for (t, label, tip) in TARGETS {
            let b = chip(label, tip);
            if let Some(first) = targets.first() {
                b.set_group(Some(first));
            }
            if matches!(t, Target::Pickup | Target::Length | Target::Colour | Target::Tap) { &wet_targets } else { &pen_targets }.append(&b);
            targets.push(b);
        }
        // The wet row keeps the same chip width as the first.
        wet_targets.append(&gtk::Box::new(gtk::Orientation::Horizontal, 0));

        let on_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        let on_label = gtk::Label::new(None);
        on_label.set_xalign(0.0);
        on_label.set_hexpand(true);
        let on = gtk::Switch::new();
        on.set_valign(gtk::Align::Center);
        on.set_focusable(false);
        on_row.append(&on_label);
        on_row.append(&on);

        let range = Range::new();
        let (caption_row, lo_caption, hi_caption) = captions("", "");

        let inputs_row = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        let inputs_title = gtk::Label::new(Some("Follows"));
        inputs_title.set_xalign(0.0);
        inputs_row.append(&inputs_title);
        // One slot per possible input, always there (an unused one is blank), so the row never
        // changes width with the sensors' names.
        let slots = row();
        slots.set_hexpand(true);
        let mut inputs: Vec<gtk::ToggleButton> = Vec::new();
        for _ in 0..MAX_INPUTS {
            let b = chip("", "Edit this sensor's curve. Several sensors multiply: each one's response scales the others'.");
            if let Some(label) = b.child().and_downcast::<gtk::Label>() {
                label.set_ellipsize(gtk::pango::EllipsizeMode::End);
            }
            if let Some(first) = inputs.first() {
                b.set_group(Some(first));
            }
            slots.append(&b);
            inputs.push(b);
        }
        inputs_row.append(&slots);
        let add = gtk::Button::builder().child(&Icon::new(icon::PLUS)).build();
        add.add_css_class("ink-chip");
        add.set_focusable(false);
        add.set_tooltip_text(Some("Add a sensor: the response is the product of every sensor's."));
        let remove = gtk::Button::builder().child(&Icon::new(icon::MINUS)).build();
        remove.add_css_class("ink-chip");
        remove.set_focusable(false);
        remove.set_tooltip_text(Some("Remove this sensor."));
        inputs_row.append(&add);
        inputs_row.append(&remove);

        let (sensor_a, sensor_b) = (row(), row());
        let mut sensors: Vec<gtk::ToggleButton> = Vec::new();
        for (k, (_, label, tip)) in SENSORS.iter().enumerate() {
            let b = chip(label, tip);
            if let Some(first) = sensors.first() {
                b.set_group(Some(first));
            }
            if k < 4 { &sensor_a } else { &sensor_b }.append(&b);
            sensors.push(b);
        }
        sensor_b.append(&gtk::Box::new(gtk::Orientation::Horizontal, 0));

        let param_max = Rc::new(Cell::new(1.0));
        let (param_row, param, param_val) = slider_row("", "", "", CURVED, {
            let full = param_max.clone();
            move |v| slider_from_param(v, full.get())
        });
        let param_title = param_row
            .first_child()
            .and_then(|head| head.first_child())
            .and_then(|w| w.downcast::<gtk::Label>().ok())
            .expect("a slider row starts with its title");

        let shapes_row = row();
        let mut shapes: Vec<gtk::ToggleButton> = Vec::new();
        for (label, tip, _) in SHAPES {
            let b = chip(label, tip);
            shapes_row.append(&b);
            shapes.push(b);
        }
        let curve = CurveEditor::new();
        curve.area.set_tooltip_text(Some("The response (up) to the sensor's reading (across). Drag a point; click to add one; double-click or right-click one to remove it."));

        let detail = gtk::Box::new(gtk::Orientation::Vertical, 8);
        for w in [
            range.row.upcast_ref::<gtk::Widget>(),
            caption_row.upcast_ref(),
            inputs_row.upcast_ref(),
            sensor_a.upcast_ref(),
            sensor_b.upcast_ref(),
            param_row.upcast_ref(),
            shapes_row.upcast_ref(),
            curve.area.upcast_ref(),
        ] {
            detail.append(w);
        }
        let root = gtk::Box::new(gtk::Orientation::Vertical, 8);
        root.append(&pen_targets);
        root.append(&wet_targets);
        root.append(&on_row);
        root.append(&detail);

        let me = Rc::new(DynamicsPage {
            root,
            edit,
            target: Cell::new(Target::Size),
            input: Cell::new(0),
            shown: Cell::new((BrushPreset::default(), Ctx { tool: Tool::Pen, default_range: (0.05, 1.0), gamma: 1.0 })),
            syncing: Cell::new(false),
            targets,
            on_label,
            on,
            detail,
            range,
            lo_caption,
            hi_caption,
            inputs,
            add,
            remove,
            sensors,
            param_row,
            param_title,
            param,
            param_max,
            param_val,
            shapes,
            curve,
        });
        me.wire();
        me
    }

    /// Change the binding being edited.
    fn change(&self, f: &dyn Fn(&mut Binding, usize)) {
        if self.syncing.get() {
            return;
        }
        let (t, i) = (self.target.get(), self.input.get());
        (self.edit)(&|o| f(binding_mut(&mut o.dynamics, t), i));
    }

    /// Change the input being edited.
    fn change_input(&self, f: &dyn Fn(&mut Input)) {
        self.change(&|b, i| {
            let mut list = b.inputs.as_slice().to_vec();
            if let Some(input) = list.get_mut(i) {
                f(input);
                b.inputs = Inputs::new(&list);
            }
        });
    }

    /// Show the page again as it last was (after choosing what to edit).
    fn refresh(&self) {
        let (o, ctx) = self.shown.get();
        self.show(&o, &ctx);
    }

    fn wire(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        for (b, (t, _, _)) in self.targets.iter().zip(TARGETS) {
            let weak = weak.clone();
            b.connect_toggled(move |b| {
                let Some(me) = weak.upgrade() else { return };
                if b.is_active() && me.target.get() != t {
                    me.target.set(t);
                    me.input.set(0);
                    me.refresh();
                }
            });
        }
        for (k, b) in self.inputs.iter().enumerate() {
            let weak = weak.clone();
            b.connect_toggled(move |b| {
                let Some(me) = weak.upgrade() else { return };
                if b.is_active() && me.input.get() != k {
                    me.input.set(k);
                    me.refresh();
                }
            });
        }
        self.on.connect_active_notify({
            let weak = weak.clone();
            move |s| {
                let on = s.is_active();
                if let Some(me) = weak.upgrade() {
                    me.change(&|b, _| b.enabled = on);
                }
            }
        });
        self.range.connect({
            let weak = weak.clone();
            move |lo, hi| {
                if let Some(me) = weak.upgrade() {
                    me.change(&|b, _| b.range = Some((lo, hi)));
                }
            }
        });
        self.add.connect_clicked({
            let weak = weak.clone();
            move |_| {
                let Some(me) = weak.upgrade() else { return };
                let (o, _) = me.shown.get();
                let list = binding(&o.dynamics, me.target.get()).inputs.as_slice().to_vec();
                // The first sensor not yet read.
                let Some(&(sensor, _, _)) = SENSORS.iter().find(|(s, _, _)| !list.iter().any(|i| sensor_index(i.sensor) == sensor_index(*s))) else { return };
                if list.len() >= MAX_INPUTS {
                    return;
                }
                me.input.set(list.len());
                me.change(&|b, _| {
                    let mut list = b.inputs.as_slice().to_vec();
                    list.push(Input { sensor, curve: Curve::Linear });
                    b.inputs = Inputs::new(&list);
                });
                me.refresh();
            }
        });
        self.remove.connect_clicked({
            let weak = weak.clone();
            move |_| {
                let Some(me) = weak.upgrade() else { return };
                me.change(&|b, i| {
                    let mut list = b.inputs.as_slice().to_vec();
                    if list.len() > 1 && i < list.len() {
                        list.remove(i);
                        b.inputs = Inputs::new(&list);
                    }
                });
                me.input.set(me.input.get().saturating_sub(1));
                me.refresh();
            }
        });
        for (b, (sensor, _, _)) in self.sensors.iter().zip(SENSORS) {
            let weak = weak.clone();
            b.connect_toggled(move |b| {
                let Some(me) = weak.upgrade() else { return };
                if b.is_active() {
                    me.change_input(&|i| {
                        if sensor_index(i.sensor) != sensor_index(sensor) {
                            i.sensor = sensor;
                        }
                    });
                }
            });
        }
        self.param.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                let Some(me) = weak.upgrade() else { return };
                let v = s.value();
                me.change_input(&|i| {
                    if let Some((p, _)) = param(i.sensor) {
                        i.sensor = with_param(i.sensor, param_from_slider(v, p.max));
                    }
                });
            }
        });
        for (b, (_, _, curve)) in self.shapes.iter().zip(SHAPES) {
            let weak = weak.clone();
            b.connect_clicked(move |_| {
                if let Some(me) = weak.upgrade() {
                    me.change_input(&|i| i.curve = curve);
                }
            });
        }
        self.curve.connect(move |curve| {
            if let Some(me) = weak.upgrade() {
                me.change_input(&|i| i.curve = curve);
            }
        });
    }

    pub(super) fn show(&self, o: &BrushPreset, ctx: &Ctx) {
        self.syncing.set(true);
        self.show_widgets(o, ctx);
        self.syncing.set(false);
    }

    fn show_widgets(&self, o: &BrushPreset, ctx: &Ctx) {
        self.shown.set((*o, *ctx));
        // Targets this tool has (always the same while the editor is open).
        let mut target = self.target.get();
        for (b, (t, _, _)) in self.targets.iter().zip(TARGETS) {
            let (shown, _) = applies(t, ctx.tool, o);
            b.set_visible(shown);
            // A target that follows the pen is lit (its text; the chosen one is filled).
            if binding(&o.dynamics, t).enabled { b.add_css_class("ink-on") } else { b.remove_css_class("ink-on") }
            if !shown && t == target {
                target = Target::Size;
            }
        }
        self.target.set(target);
        if let Some(b) = self.targets.get(TARGETS.iter().position(|(t, _, _)| *t == target).unwrap_or(0))
            && !b.is_active() {
                b.set_active(true);
            }
        let (_, applies_now) = applies(target, ctx.tool, o);
        let b = binding(&o.dynamics, target);
        let name = TARGETS.iter().find(|(t, _, _)| *t == target).map_or("", |(_, l, _)| l);
        self.on_label.set_text(&format!("{name} follows the pen"));
        set_switch(&self.on, b.enabled);
        self.on.set_sensitive(applies_now);
        self.detail.set_sensitive(applies_now && b.enabled);

        let (lo, hi) = b.range.unwrap_or(default_range(target, ctx));
        if target == Target::Angle { self.range.set_unit(360.0, "°") } else { self.range.set_unit(100.0, "%") }
        self.range.set(lo, hi);

        let list = b.inputs.as_slice();
        let i = self.input.get().min(list.len().saturating_sub(1));
        self.input.set(i);
        for (k, chip) in self.inputs.iter().enumerate() {
            let used = k < list.len();
            chip.set_opacity(if used { 1.0 } else { 0.0 });
            chip.set_can_target(used);
            if let Some(input) = list.get(k) {
                chip.set_label(SENSORS[sensor_index(input.sensor)].1);
            }
            if k == i && !chip.is_active() {
                chip.set_active(true);
            }
        }
        self.add.set_sensitive(list.len() < MAX_INPUTS);
        self.remove.set_sensitive(list.len() > 1);
        let (ends, input) = match list.get(i) {
            Some(input) if list.len() == 1 => (sensor_ends(input.sensor), Some(*input)),
            Some(input) => (("none", "full"), Some(*input)),
            None => (("", ""), None),
        };
        self.lo_caption.set_text(ends.0);
        self.hi_caption.set_text(ends.1);
        let Some(input) = input else { return };
        let k = sensor_index(input.sensor);
        if let Some(b) = self.sensors.get(k)
            && !b.is_active() {
                b.set_active(true);
            }
        match param(input.sensor) {
            Some((p, v)) => {
                self.param_row.set_sensitive(true);
                self.param_title.set_text(p.title);
                self.param_max.set(p.max);
                set_scale(&self.param, slider_from_param(v, p.max));
                self.param_val.set_text(&format!("{:.0}{}", v, p.unit));
            }
            None => {
                self.param_row.set_sensitive(false);
                self.param_title.set_text("Full at");
                self.param_val.set_text(match input.sensor {
                    Sensor::Pressure => "full pressure",
                    _ => "a full turn",
                });
            }
        }
        let gamma = if target == Target::Size { ctx.gamma } else { 1.0 };
        self.curve.set(input.curve, gamma);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_sensor_has_a_chip_and_round_trips_its_number() {
        for (s, _, _) in SENSORS {
            assert_eq!(SENSORS[sensor_index(s)].0, s);
            if let Some((p, v)) = param(s) {
                let back = param_from_slider(slider_from_param(v, p.max), p.max);
                assert!((back - v).abs() < 1e-9, "{s:?}");
                assert!(v <= p.max, "the default is on the slider");
            }
        }
        assert_eq!(sensor_index(Sensor::Speed { max: 17.0 }), sensor_index(Sensor::Speed { max: 2000.0 }), "numbers do not matter");
    }

    #[test]
    fn the_page_edits_each_target_it_shows() {
        let mut d = Dynamics::default();
        for (t, _, _) in TARGETS {
            binding_mut(&mut d, t).enabled = true;
            assert!(binding(&d, t).enabled, "{t:?}");
        }
        assert_eq!(d.size.range, None, "untouched: the tool's own range");
        let ctx = Ctx { tool: Tool::Pen, default_range: (0.2, 1.0), gamma: 1.4 };
        assert_eq!(default_range(Target::Size, &ctx), (0.2, 1.0));
        let pen = BrushPreset::for_tool(Tool::Pen);
        assert_eq!(applies(Target::Pickup, Tool::Pen, &pen), (true, false), "dimmed until wet ink is on");
        assert_eq!(applies(Target::Pickup, Tool::Pen, &pen.with(|p| p.ink.wet = true)), (true, true));
        let eraser = BrushPreset::for_tool(Tool::Eraser);
        assert_eq!(applies(Target::Pickup, Tool::Eraser, &eraser.with(|p| p.ink.wet = true)), (true, true), "the eraser can be wet too");
        assert_eq!(applies(Target::Flow, Tool::Blend, &pen), (false, false));
    }
}
