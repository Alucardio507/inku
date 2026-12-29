//! The Paint page: how paint lands. The pen's blend mode, alpha lock (also the Blend tool's), flow and "opacity sets pixels
//! directly"; wet ink (pen and eraser); and the wet paint's settings, the Blend tool's and wet
//! ink's (what it does, how far paint travels, how much it picks up and from which layers, its colour,
//! charge, touch-down and running dry, Soften's blur).

use super::widgets::*;
use super::{Ctx, Edit};
use inku_brush::blend::{AlphaLock, BlendMode};
use inku_brush::mix::MixSpace;
use inku_brush::preset::{BrushPreset, PickFrom, SmudgeKind};
use inku_brush::tool::Tool;
use inku_ui::icon::{self, Icon};
use gtk4 as gtk;
use gtk::prelude::*;
use std::rc::Rc;

/// The "runs dry" slider: 0 is never, then quadratic up to `RUN_OUT_MAX` brush-widths.
const RUN_OUT_MAX: f64 = 100.0;
fn run_out_from_slider(v: f64) -> f64 {
    let t = (v / 100.0).clamp(0.0, 1.0);
    RUN_OUT_MAX * t * t
}

fn slider_from_run_out(widths: f64) -> f64 {
    (widths / RUN_OUT_MAX).clamp(0.0, 1.0).sqrt() * 100.0
}

/// The blur slider: 0..=100 is a sigma of 0..=`BLUR_MAX` brush sizes.
const BLUR_MAX: f64 = 0.25;

/// The blend modes as the chooser groups them: a heading and its modes.
const MODE_GROUPS: [(&str, &[BlendMode]); 6] = [
    ("Basic", &[BlendMode::Normal, BlendMode::Behind]),
    ("Darken", &[BlendMode::Multiply, BlendMode::Darken, BlendMode::ColorBurn, BlendMode::LinearBurn]),
    ("Lighten", &[BlendMode::Screen, BlendMode::Lighten, BlendMode::ColorDodge, BlendMode::Add]),
    ("Contrast", &[BlendMode::Overlay, BlendMode::SoftLight, BlendMode::HardLight]),
    ("Difference", &[BlendMode::Difference, BlendMode::Exclusion]),
    ("Colour", &[BlendMode::Hue, BlendMode::Saturation, BlendMode::Color, BlendMode::Luminosity]),
];

/// "Blend mode  [ Normal  ▾ ]" and the grouped list it opens, one button per mode (in
/// `BlendMode::ALL` order in the returned vector, so `index()` finds a mode's button). The list
/// is a non-grabbing child popover: a `DropDown`'s grabbing list under the non-grabbing editor
/// made the compositor dismiss the whole chain, closing the editor on every click.
fn mode_chooser() -> (gtk::Box, gtk::Button, gtk::Label, gtk::Popover, Vec<gtk::ToggleButton>) {
    let name = gtk::Label::new(Some("Blend mode"));
    name.set_xalign(0.0);
    name.set_hexpand(true);
    let current = gtk::Label::new(Some(BlendMode::Normal.label()));
    current.set_xalign(0.0);
    current.set_hexpand(true);
    let arrow = Icon::new(icon::DOWN);
    arrow.add_css_class("dim");
    let inside = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    inside.append(&current);
    inside.append(&arrow);
    let button = gtk::Button::new();
    button.set_child(Some(&inside));
    button.add_css_class("ink-choice");
    button.set_focusable(false);
    button.set_size_request(150, -1);
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    row.append(&name);
    row.append(&button);

    let list = gtk::Box::new(gtk::Orientation::Vertical, 8);
    list.add_css_class("ink-brush-body");
    list.add_css_class("ink-mode-list");
    let mut slots: Vec<Option<gtk::ToggleButton>> = vec![None; BlendMode::ALL.len()];
    let mut first: Option<gtk::ToggleButton> = None;
    for (heading, modes) in MODE_GROUPS {
        let head = gtk::Label::new(Some(heading));
        head.set_xalign(0.0);
        head.add_css_class("dim");
        let line = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        line.set_homogeneous(true);
        for &mode in modes {
            let b = gtk::ToggleButton::with_label(mode.label());
            b.set_focusable(false);
            b.set_tooltip_text(Some(mode.tip()));
            b.add_css_class("ink-mode");
            match &first {
                Some(f) => b.set_group(Some(f)),
                None => first = Some(b.clone()),
            }
            line.append(&b);
            slots[mode.index()] = Some(b);
        }
        // Short groups keep the same button width as the long ones.
        for _ in modes.len()..4 {
            line.append(&gtk::Box::new(gtk::Orientation::Horizontal, 0));
        }
        let group = gtk::Box::new(gtk::Orientation::Vertical, 3);
        group.append(&head);
        group.append(&line);
        list.append(&group);
    }
    let items: Vec<gtk::ToggleButton> = slots.into_iter().map(|b| b.expect("every blend mode is in a group")).collect();

    let menu = gtk::Popover::new();
    inku_ui::window::hang(&menu, &button);
    menu.set_position(gtk::PositionType::Bottom);
    menu.set_has_arrow(false);
    // Non-grabbing like the editor itself; the editor closes it.
    menu.set_autohide(false);
    menu.set_cascade_popdown(false);
    menu.add_css_class("ink-brush");
    menu.set_child(Some(&list));
    (row, button, current, menu, items)
}

pub(super) struct PaintPage {
    pub(super) root: gtk::Box,
    mode_row: gtk::Box,
    mode_btn: gtk::Button,
    mode_label: gtk::Label,
    mode_menu: gtk::Popover,
    mode_items: Vec<gtk::ToggleButton>,
    lock_row: gtk::Box,
    lock: Vec<gtk::ToggleButton>,
    flow_row: gtk::Box,
    flow: gtk::Scale,
    flow_val: gtk::Label,
    direct_row: gtk::Box,
    direct_on: gtk::Switch,
    wet_head: gtk::Label,
    wet_row: gtk::Box,
    wet_on: gtk::Switch,
    kind_row: gtk::Box,
    kind: Vec<gtk::ToggleButton>,
    length_row: gtk::Box,
    length: gtk::Scale,
    length_val: gtk::Label,
    pickup_row: gtk::Box,
    pickup: gtk::Scale,
    pickup_val: gtk::Label,
    colour_row: gtk::Box,
    colour: gtk::Scale,
    colour_val: gtk::Label,
    space_row: gtk::Box,
    space: Vec<gtk::ToggleButton>,
    charge_row: gtk::Box,
    charge: gtk::Scale,
    charge_val: gtk::Label,
    tap_row: gtk::Box,
    tap: gtk::Scale,
    tap_val: gtk::Label,
    run_out_row: gtk::Box,
    run_out: gtk::Scale,
    run_out_val: gtk::Label,
    blur_row: gtk::Box,
    blur: gtk::Scale,
    blur_val: gtk::Label,
    motion_row: gtk::Box,
    motion_on: gtk::Switch,
    pick_row: gtk::Box,
    pick: Vec<gtk::ToggleButton>,
}

impl PaintPage {
    pub(super) fn new(edit: Edit) -> Rc<PaintPage> {
        let (mode_row, mode_btn, mode_label, mode_menu, mode_items) = mode_chooser();
        let locks: Vec<(&str, &str)> = AlphaLock::ALL.iter().map(|l| (l.label(), l.tip())).collect();
        let (lock_row, lock) = segmented("Alpha lock", &locks);
        let (flow_row, flow, flow_val) = slider_row("Flow", "Light", "Full", 1.0, |v| v);
        flow_row.set_tooltip_text(Some("Full: every stroke is even. Lower: each stamp is lighter and they build up where they overlap, like an airbrush."));
        let (direct_row, direct_on) = switch_row("Opacity sets pixels directly");
        direct_row.set_tooltip_text(Some(
            "Off: paint mixes with what is under it, so strokes pile up.\nOn: the colour replaces what is under it at exactly the opacity (the eraser leaves at most that much opacity), so drawing again over it changes nothing.",
        ));
        let wet_head = section("Wet paint");
        let (wet_row, wet_on) = switch_row("Wet ink");
        wet_row.set_tooltip_text(Some("The brush paints with wet paint: its colour (the eraser's is blank, so it thins and lifts paint) mixes with what is already on the canvas, as the settings below say."));
        let kinds: Vec<(&str, &str)> = SmudgeKind::ALL.iter().map(|k| (k.label(), k.tip())).collect();
        let (kind_row, kind) = segmented("Blend action", &kinds);
        let (length_row, length, length_val) = slider_row("Length", "Short", "Long", 1.0, |v| v);
        length_row.set_tooltip_text(Some("How long the paint on the brush lasts: long drags it far across what it passes, short lets the canvas take over quickly."));
        let (pickup_row, pickup, pickup_val) = slider_row("Pickup", "Less", "More", 1.0, |v| v);
        pickup_row.set_tooltip_text(Some("How much fresh paint the brush takes from where it has just been, per brush-width. Full pickup with a short length is a finger tip: it pushes the picture along, sharp. Little pickup keeps carrying what it started with."));
        let (colour_row, colour, colour_val) = slider_row("Colour", "None", "All", 1.0, |v| v);
        colour_row.set_tooltip_text(Some("Loads the current colour (the eraser: blank) into the paint on the brush as it travels, so it paints and blends at once (like a wet brush). None only moves what is already on the canvas."));
        let spaces: Vec<(&str, &str)> = MixSpace::ALL.iter().map(|m| (m.label(), m.tip())).collect();
        let (space_row, space) = segmented("Mixing", &spaces);
        let (charge_row, charge, charge_val) = slider_row("Charge", "Dry", "Dipped", 1.0, |v| v);
        charge_row.set_tooltip_text(Some("How loaded with the current colour the brush is when it touches down. A charged brush paints at once, so a tap leaves a mark."));
        let (tap_row, tap, tap_val) = slider_row("Touch-down", "None", "Blob", 1.0, |v| v);
        tap_row.set_tooltip_text(Some("How much paint the dab where the pen touches down lays. Half (the default) makes the start of a stroke as dark as the rest; more leaves a darker blob where it began. It follows the pen's pressure (Dynamics: Touch-down), so a light touch leaves a light mark."));
        let (run_out_row, run_out, run_out_val) = slider_row("Runs dry", "Never", "Late", CURVED, slider_from_run_out);
        run_out_row.set_tooltip_text(Some("After how many brush-widths the brush has used up its colour: from there it only spreads the paint it carries."));
        let (blur_row, blur, blur_val) = slider_row("Blur", "Fine", "Wide", 0.4, |v| v / BLUR_MAX);
        blur_row.set_tooltip_text(Some("How far Soften blurs, as a share of the brush size."));
        let (motion_row, motion_on) = switch_row("Blur along the stroke");
        motion_row.set_tooltip_text(Some("Soften only along the way the brush moves, like motion blur, instead of in every direction."));
        let picks: Vec<(&str, &str)> = [
            (PickFrom::Layer, "Picks paint up from this layer only."),
            (PickFrom::Below, "Picks paint up from this layer and every visible layer below it: blend on a layer of its own without touching the picture under it."),
            (PickFrom::All, "Picks paint up from the picture as it is seen, every visible layer."),
        ]
        .iter()
        .map(|(p, tip)| (p.label(), *tip))
        .collect();
        let (pick_row, pick) = segmented("Pick up from", &picks);

        let root = gtk::Box::new(gtk::Orientation::Vertical, 10);
        for w in [
            mode_row.upcast_ref::<gtk::Widget>(),
            lock_row.upcast_ref(),
            flow_row.upcast_ref(),
            direct_row.upcast_ref(),
            wet_head.upcast_ref(),
            wet_row.upcast_ref(),
            kind_row.upcast_ref(),
            length_row.upcast_ref(),
            pickup_row.upcast_ref(),
            colour_row.upcast_ref(),
            space_row.upcast_ref(),
            charge_row.upcast_ref(),
            tap_row.upcast_ref(),
            run_out_row.upcast_ref(),
            blur_row.upcast_ref(),
            motion_row.upcast_ref(),
            pick_row.upcast_ref(),
        ] {
            root.append(w);
        }

        let on_scale = |scale: &gtk::Scale, f: fn(&mut BrushPreset, f64)| {
            let edit = edit.clone();
            scale.connect_value_changed(move |s| {
                let v = s.value();
                edit(&|o| f(o, v));
            });
        };
        on_scale(&flow, |o, v| o.ink.flow = (v / 100.0).clamp(0.01, 1.0));
        on_scale(&length, |o, v| o.wet.length = v / 100.0);
        on_scale(&pickup, |o, v| o.wet.pickup = v / 100.0);
        on_scale(&colour, |o, v| o.wet.colour = v / 100.0);
        on_scale(&charge, |o, v| o.wet.charge = v / 100.0);
        on_scale(&tap, |o, v| o.wet.tap = v / 100.0);
        on_scale(&run_out, |o, v| o.wet.run_out = run_out_from_slider(v));
        on_scale(&blur, |o, v| o.wet.blur = (v / 100.0).clamp(0.0, 1.0) * BLUR_MAX);
        let on_switch = |sw: &gtk::Switch, f: fn(&mut BrushPreset, bool)| {
            let edit = edit.clone();
            sw.connect_active_notify(move |s| {
                let on = s.is_active();
                edit(&|o| f(o, on));
            });
        };
        on_switch(&direct_on, |o, on| o.ink.direct = on);
        on_switch(&motion_on, |o, on| o.wet.motion_blur = on);
        on_switch(&wet_on, |o, on| {
            o.ink.wet = on;
            if on && o.wet.charge <= 0.0 && o.wet.colour <= 0.0 {
                // A brush with no colour on it would paint nothing: load some.
                let d = BrushPreset::for_tool(Tool::Pen).wet;
                (o.wet.charge, o.wet.colour) = (d.charge, d.colour);
            }
        });
        for (b, from) in pick.iter().zip(PickFrom::ALL) {
            let edit = edit.clone();
            b.connect_toggled(move |b| {
                if b.is_active() {
                    edit(&|o| o.wet.pick_from = from);
                }
            });
        }
        for (b, s) in space.iter().zip(MixSpace::ALL) {
            let edit = edit.clone();
            b.connect_toggled(move |b| {
                if b.is_active() {
                    edit(&|o| o.wet.mix_space = s);
                }
            });
        }
        for (b, k) in kind.iter().zip(SmudgeKind::ALL) {
            let edit = edit.clone();
            b.connect_toggled(move |b| {
                if b.is_active() {
                    edit(&|o| o.wet.kind = k);
                }
            });
        }
        for (b, l) in lock.iter().zip(AlphaLock::ALL) {
            let edit = edit.clone();
            b.connect_toggled(move |b| {
                if b.is_active() {
                    edit(&|o| o.ink.alpha_lock = l);
                }
            });
        }
        for (b, mode) in mode_items.iter().zip(BlendMode::ALL) {
            let (edit, menu) = (edit.clone(), mode_menu.clone());
            b.connect_clicked(move |_| {
                menu.popdown();
                edit(&|o| o.ink.mode = mode);
            });
        }
        {
            let menu = mode_menu.clone();
            mode_btn.connect_clicked(move |_| if menu.is_visible() { menu.popdown() } else { menu.popup() });
        }

        Rc::new(PaintPage {
            root,
            mode_row,
            mode_btn,
            mode_label,
            mode_menu,
            mode_items,
            lock_row,
            lock,
            flow_row,
            flow,
            flow_val,
            direct_row,
            direct_on,
            wet_head,
            wet_row,
            wet_on,
            kind_row,
            kind,
            length_row,
            length,
            length_val,
            pickup_row,
            pickup,
            pickup_val,
            colour_row,
            colour,
            colour_val,
            space_row,
            space,
            charge_row,
            charge,
            charge_val,
            tap_row,
            tap,
            tap_val,
            run_out_row,
            run_out,
            run_out_val,
            blur_row,
            blur,
            blur_val,
            motion_row,
            motion_on,
            pick_row,
            pick,
        })
    }

    /// Close the blend-mode list.
    pub(super) fn close_lists(&self) {
        self.mode_menu.popdown();
    }

    /// Close the blend-mode list unless `hit` (what a click landed on) is its button.
    pub(super) fn close_lists_unless(&self, hit: &gtk::Widget) {
        let on_button = *hit == self.mode_btn.clone().upcast::<gtk::Widget>() || hit.is_ancestor(&self.mode_btn);
        if !on_button {
            self.mode_menu.popdown();
        }
    }

    pub(super) fn show(&self, o: &BrushPreset, ctx: &Ctx) {
        // Each tool shows the rows that mean something for it (the tool does not change while
        // the editor is open, so this never resizes it under the pointer).
        // Every tool can carry wet paint: the Blend tool always, the pen and eraser when switched on.
        let (blending, pen) = (ctx.tool == Tool::Blend, ctx.tool == Tool::Pen);
        let wet = blending || o.ink.wet;
        self.mode_row.set_visible(pen);
        self.mode_row.set_sensitive(!wet); // (wet paint mixes; it has no blend mode)
        // Alpha lock works wet too (the Blend tool's included), but not Reverse: it would block
        // the stroke's own wet paint after its first stamp.
        self.lock_row.set_visible(pen || blending);
        for (b, l) in self.lock.iter().zip(AlphaLock::ALL) {
            b.set_sensitive(!(wet && l == AlphaLock::Inverse));
        }
        self.flow_row.set_visible(!blending);
        self.direct_row.set_visible(!blending);
        self.wet_head.set_visible(!blending);
        self.wet_row.set_visible(!blending);
        set_switch(&self.wet_on, o.ink.wet);
        self.kind_row.set_sensitive(wet);
        self.pick_row.set_sensitive(wet);
        let carries = o.wet.kind != SmudgeKind::Soften;
        for row in [&self.length_row, &self.pickup_row, &self.colour_row, &self.space_row, &self.charge_row, &self.run_out_row] {
            row.set_sensitive(wet && carries);
        }
        self.tap_row.set_sensitive(wet && carries && o.wet.charge > 0.0);
        for row in [&self.blur_row, &self.motion_row] {
            row.set_sensitive(wet && !carries);
        }
        set_scale(&self.flow, o.ink.flow * 100.0);
        self.flow_val.set_text(&percent(o.ink.flow));
        set_switch(&self.direct_on, o.ink.direct);
        set_scale(&self.length, o.wet.length * 100.0);
        self.length_val.set_text(&percent(o.wet.length));
        set_scale(&self.pickup, o.wet.pickup * 100.0);
        self.pickup_val.set_text(&percent(o.wet.pickup));
        set_scale(&self.colour, o.wet.colour * 100.0);
        self.colour_val.set_text(&percent(o.wet.colour));
        set_scale(&self.charge, o.wet.charge * 100.0);
        self.charge_val.set_text(&percent(o.wet.charge));
        set_scale(&self.tap, o.wet.tap * 100.0);
        self.tap_val.set_text(&percent(o.wet.tap));
        set_scale(&self.run_out, slider_from_run_out(o.wet.run_out));
        self.run_out_val.set_text(&if o.wet.run_out <= 0.0 { "Never".to_string() } else { format!("{:.0} widths", o.wet.run_out.max(1.0)) });
        set_scale(&self.blur, o.wet.blur / BLUR_MAX * 100.0);
        self.blur_val.set_text(&percent(o.wet.blur));
        set_switch(&self.motion_on, o.wet.motion_blur);
        for (b, from) in self.pick.iter().zip(PickFrom::ALL) {
            if o.wet.pick_from == from && !b.is_active() {
                b.set_active(true);
            }
        }
        for (b, k) in self.kind.iter().zip(SmudgeKind::ALL) {
            if o.wet.kind == k && !b.is_active() {
                b.set_active(true);
            }
        }
        for (b, l) in self.lock.iter().zip(AlphaLock::ALL) {
            if o.ink.alpha_lock == l && !b.is_active() {
                b.set_active(true);
            }
        }
        for (b, s) in self.space.iter().zip(MixSpace::ALL) {
            if o.wet.mix_space == s && !b.is_active() {
                b.set_active(true);
            }
        }
        if let Some(b) = self.mode_items.get(o.ink.mode.index())
            && !b.is_active() {
                b.set_active(true);
            }
        self.mode_label.set_text(o.ink.mode.label());
        self.mode_btn.set_tooltip_text(Some(o.ink.mode.tip()));
    }
}
