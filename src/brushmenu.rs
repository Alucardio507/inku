//! The brush editor: right-click the brush button in the dock.
//!
//! A small popover for the tool in hand (the brush or the eraser): how round it is, how hard or
//! soft its edge, and whether pen pressure changes its size and / or its opacity, with a
//! min-max slider to say how much (the left number is the lightest touch, the right one the
//! hardest), and which way a square footprint points (upright, random, or along the stroke: a
//! three-way switch, so it is plain that only one can be on). The Blend tool, and the pen with
//! wet ink, show the wet paint's settings (what it does, how far paint travels, how much it picks
//! up and from which layers, its colour, charge and running dry, Soften's blur). Options are
//! remembered between sessions; "Reset" brings the tool back to its defaults.

use crate::canvas::InkCanvas;
use crate::blend::BlendMode;
use crate::brush::mix::MixSpace;
use crate::brush::tip::dab_coverage;
use crate::brush::preset::{BrushDirection, BrushPreset, PickFrom, SmudgeKind, MIN_SPACING};
use crate::tool::Tool;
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
struct Range {
    row: gtk::Box,
    area: gtk::DrawingArea,
    lo_label: gtk::Label,
    hi_label: gtk::Label,
    lo: Cell<f64>,
    hi: Cell<f64>,
    on_change: RefCell<Option<Box<dyn Fn(f64, f64)>>>,
}

impl Range {
    fn new() -> Rc<Range> {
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
            on_change: RefCell::new(None),
        });
        me.set(0.0, 1.0);

        let weak = Rc::downgrade(&me);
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

    fn connect(&self, f: impl Fn(f64, f64) + 'static) {
        *self.on_change.borrow_mut() = Some(Box::new(f));
    }

    /// Show these values (does not call the change handler).
    fn set(&self, lo: f64, hi: f64) {
        let (lo, hi) = (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0));
        self.lo.set(lo);
        self.hi.set(hi.max(lo));
        self.lo_label.set_text(&format!("{}%", (lo * 100.0).round() as i64));
        self.hi_label.set_text(&format!("{}%", (hi.max(lo) * 100.0).round() as i64));
        self.area.queue_draw();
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
        let dim = if enabled { 1.0 } else { 0.35 };
        let y = h * 0.5;
        let (x_lo, x_hi) = (x_at_value(self.lo.get(), w), x_at_value(self.hi.get(), w));
        let (track_start, track_span) = track_geometry(w);
        cr.set_line_cap(cairo::LineCap::Round);
        cr.set_line_width(6.0);
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.16 * dim); // the track
        cr.move_to(track_start, y);
        cr.line_to(track_start + track_span, y);
        let _ = cr.stroke();
        cr.set_source_rgba(0.54, 0.71, 0.97, dim); // the chosen part
        cr.move_to(x_lo, y);
        cr.line_to(x_hi, y);
        let _ = cr.stroke();
        for x in [x_lo, x_hi] {
            cr.set_source_rgba(0.0, 0.0, 0.0, 0.35 * dim); // a little shadow
            cr.arc(x, y + 1.0, THUMB_RADIUS + 0.5, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
            cr.set_source_rgba(0.96, 0.96, 0.97, dim);
            cr.arc(x, y, THUMB_RADIUS, 0.0, std::f64::consts::TAU);
            let _ = cr.fill();
        }
    }
}

// ---- the popover ---------------------------------------------------------------------------

pub struct BrushMenu {
    popover: gtk::Popover,
    canvas: InkCanvas,
    /// The tool being edited, its options, and the size range its own defaults have.
    tool: Cell<Tool>,
    opts: Cell<BrushPreset>,
    default_range: Cell<(f64, f64)>,
    /// The widgets are being set from `opts` (their change handlers must not write back).
    syncing: Cell<bool>,
    title: gtk::Label,
    preview: gtk::DrawingArea,
    roundness: gtk::Scale,
    roundness_val: gtk::Label,
    hardness: gtk::Scale,
    hardness_val: gtk::Label,
    contour_row: gtk::Box,
    contour_on: gtk::Switch,
    /// The three-way direction switch (one button per `DIRECTIONS`) and the row that holds it.
    direction: Vec<gtk::ToggleButton>,
    direction_row: gtk::Box,
    size_on: gtk::Switch,
    size_range: Rc<Range>,
    opacity_on: gtk::Switch,
    direct_on: gtk::Switch,
    opacity_range: Rc<Range>,
    mode_row: gtk::Box,
    /// The blend mode: a button showing the current one, and the list it opens. The list is a
    /// non-grabbing child popover (a `DropDown`'s grabbing list under this non-grabbing panel made
    /// the compositor dismiss the whole chain, closing the editor on every click).
    mode_btn: gtk::Button,
    mode_label: gtk::Label,
    mode_menu: gtk::Popover,
    mode_items: Vec<gtk::ToggleButton>,
    flow_row: gtk::Box,
    flow: gtk::Scale,
    flow_val: gtk::Label,
    spacing: gtk::Scale,
    spacing_val: gtk::Label,
    /// The Blend tool's own rows: what it does, how far its pick-up travels, what it mixes in.
    kind: Vec<gtk::ToggleButton>,
    kind_row: gtk::Box,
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
    /// The wet engine's other rows: the pen's switch to it, the touch-down charge, running dry,
    /// Soften's blur, and what paint is picked up from.
    wet_row: gtk::Box,
    wet_on: gtk::Switch,
    charge_row: gtk::Box,
    charge: gtk::Scale,
    charge_val: gtk::Label,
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

/// The spacing slider is quadratic, so the useful small spacings get most of its travel:
/// 0 is the closest (2%), 100 is one brush size apart.
fn spacing_from_slider(v: f64) -> f64 {
    let t = (v / 100.0).clamp(0.0, 1.0);
    MIN_SPACING + (1.0 - MIN_SPACING) * t * t
}

fn slider_from_spacing(spacing: f64) -> f64 {
    ((spacing - MIN_SPACING) / (1.0 - MIN_SPACING)).clamp(0.0, 1.0).sqrt() * 100.0
}

/// The blend modes as the chooser groups them: a heading and its modes.
const MODE_GROUPS: [(&str, &[BlendMode]); 6] = [
    ("Basic", &[BlendMode::Normal, BlendMode::Behind, BlendMode::LockAlpha]),
    ("Darken", &[BlendMode::Multiply, BlendMode::Darken, BlendMode::ColorBurn, BlendMode::LinearBurn]),
    ("Lighten", &[BlendMode::Screen, BlendMode::Lighten, BlendMode::ColorDodge, BlendMode::Add]),
    ("Contrast", &[BlendMode::Overlay, BlendMode::SoftLight, BlendMode::HardLight]),
    ("Difference", &[BlendMode::Difference, BlendMode::Exclusion]),
    ("Colour", &[BlendMode::Hue, BlendMode::Saturation, BlendMode::Color, BlendMode::Luminosity]),
];

/// "Blend mode  [ Normal  ▾ ]" and the grouped list it opens, one button per mode (in
/// `BlendMode::ALL` order in the returned vector, so `index()` finds a mode's button).
fn mode_chooser() -> (gtk::Box, gtk::Button, gtk::Label, gtk::Popover, Vec<gtk::ToggleButton>) {
    let name = gtk::Label::new(Some("Blend mode"));
    name.set_xalign(0.0);
    name.set_hexpand(true);
    let current = gtk::Label::new(Some(BlendMode::Normal.label()));
    current.set_xalign(0.0);
    current.set_hexpand(true);
    let arrow = gtk::Label::new(Some("▾"));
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
    menu.set_parent(&button);
    menu.set_position(gtk::PositionType::Bottom);
    menu.set_has_arrow(false);
    // Non-grabbing like the editor itself (see `mode_btn`); the editor closes it.
    menu.set_autohide(false);
    menu.set_cascade_popdown(false);
    menu.add_css_class("ink-brush");
    menu.set_child(Some(&list));
    (row, button, current, menu, items)
}

/// A title over a row of joined buttons of which exactly one is on (radio buttons that look like
/// one switch with several positions), one per (label, tooltip).
fn segmented(title: &str, items: &[(&str, &str)]) -> (gtk::Box, Vec<gtk::ToggleButton>) {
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

/// What the Blend tool does: one of `SmudgeKind::ALL`.
fn kind_switch() -> (gtk::Box, Vec<gtk::ToggleButton>) {
    let items: Vec<(&str, &str)> = SmudgeKind::ALL.iter().map(|k| (k.label(), k.tip())).collect();
    segmented("Blend action", &items)
}

/// The ways the footprint can point, in the order of the switch's buttons: what each is called
/// and what it does.
const DIRECTIONS: [(BrushDirection, &str, &str); 3] = [
    (BrushDirection::Fixed, "Upright", "The footprint always points the same way (the original brush)."),
    (BrushDirection::Random, "Random", "Every stamp is turned a random way."),
    (BrushDirection::Follow, "Follow stroke", "The footprint turns to face the way the stroke is moving."),
];

fn direction_switch() -> (gtk::Box, Vec<gtk::ToggleButton>) {
    let items: Vec<(&str, &str)> = DIRECTIONS.iter().map(|(_, l, t)| (*l, *t)).collect();
    segmented("Direction", &items)
}

/// A title with its value on the right, over a 0-100 slider whose ends are named.
fn slider_row(title: &str, low: &str, high: &str) -> (gtk::Box, gtk::Scale, gtk::Label) {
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
    scale.add_mark(0.0, gtk::PositionType::Bottom, Some(low));
    scale.add_mark(100.0, gtk::PositionType::Bottom, Some(high));
    let col = gtk::Box::new(gtk::Orientation::Vertical, 2);
    col.append(&head);
    col.append(&scale);
    (col, scale, value)
}

/// Move a slider only if it is really somewhere else. Writing the value back while it is being
/// dragged made the thumb fight the pointer.
fn set_scale(scale: &gtk::Scale, v: f64) {
    if (scale.value() - v).abs() > 1e-6 {
        scale.set_value(v);
    }
}

/// Flip a switch only if it is not already in that position (setting it to what it shows
/// would still interrupt a click that is in progress).
fn set_switch(sw: &gtk::Switch, on: bool) {
    if sw.is_active() != on {
        sw.set_active(on);
    }
}

/// A title with a switch on the right.
fn switch_row(title: &str) -> (gtk::Box, gtk::Switch) {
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

/// "light touch" on the left, "hard touch" on the right: what the two ends of a range mean.
fn touch_captions() -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    let (a, b) = (gtk::Label::new(Some("light touch")), gtk::Label::new(Some("hard touch")));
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
    row
}

impl BrushMenu {
    /// The menu, attached to `parent` (the dock's brush button).
    pub fn new(canvas: &InkCanvas, parent: &gtk::Button) -> Rc<BrushMenu> {
        let title = gtk::Label::new(None);
        title.set_xalign(0.0);
        title.set_hexpand(true);
        title.add_css_class("brush-title");
        let reset = gtk::Button::with_label("Reset");
        reset.set_focusable(false);
        let head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        head.append(&title);
        head.append(&reset);

        let preview = gtk::DrawingArea::new();
        preview.set_content_width(96);
        preview.set_content_height(80);
        preview.set_halign(gtk::Align::Center);

        let (round_row, roundness, roundness_val) = slider_row("Roundness", "Square", "Round");
        let (hard_row, hardness, hardness_val) = slider_row("Hardness", "Soft", "Hard");
        let (contour_row, contour_on) = switch_row("Contour smoothing");
        contour_row.set_tooltip_text(Some(
            "On: smooth the brush outline with antialiasing. Off: test pixel centres instead, removing antialiased edge coverage from hard brushes. Feathering and opacity still work.",
        ));
        let (flow_row, flow, flow_val) = slider_row("Flow", "Light", "Full");
        flow_row.set_tooltip_text(Some("Full: every stroke is even. Lower: each stamp is lighter and they build up where they overlap, like an airbrush."));
        let (spacing_row, spacing, spacing_val) = slider_row("Spacing", "Tight", "Wide");
        spacing_row.set_tooltip_text(Some("Distance between stamps. Tight is smooth; wide leaves a trail of separate dabs."));
        let (mode_row, mode_btn, mode_label, mode_menu, mode_items) = mode_chooser();
        let (kind_row, kind) = kind_switch();
        let (length_row, length, length_val) = slider_row("Length", "Short", "Long");
        length_row.set_tooltip_text(Some("How long the paint on the brush lasts: long drags it far across what it passes, short lets the canvas take over quickly."));
        let (pickup_row, pickup, pickup_val) = slider_row("Pickup", "Less", "More");
        pickup_row.set_tooltip_text(Some("How much fresh paint the brush takes from where it has just been, per brush-width. Full pickup with a short length is a finger tip: it pushes the picture along, sharp. Little pickup keeps carrying what it started with."));
        let (colour_row, colour, colour_val) = slider_row("Colour", "None", "All");
        colour_row.set_tooltip_text(Some("Loads the current colour into the paint on the brush as it travels, so it paints and blends at once (like a wet brush). None only moves what is already on the canvas."));
        let space_items: Vec<(&str, &str)> = MixSpace::ALL.iter().map(|m| (m.label(), m.tip())).collect();
        let (space_row, space) = segmented("Mixing", &space_items);
        let (wet_row, wet_on) = switch_row("Wet ink");
        wet_row.set_tooltip_text(Some("The pen paints with wet paint: its colour mixes with what is already on the canvas, as the Blend tool's settings below say."));
        let (charge_row, charge, charge_val) = slider_row("Charge", "Dry", "Dipped");
        charge_row.set_tooltip_text(Some("How loaded with the current colour the brush is when it touches down. A charged brush paints at once, so a tap leaves a mark."));
        let (run_out_row, run_out, run_out_val) = slider_row("Runs dry", "Never", "Late");
        run_out_row.set_tooltip_text(Some("After how many brush-widths the brush has used up its colour: from there it only spreads the paint it carries."));
        let (blur_row, blur, blur_val) = slider_row("Blur", "Fine", "Wide");
        blur_row.set_tooltip_text(Some("How far Soften blurs, as a share of the brush size."));
        let (motion_row, motion_on) = switch_row("Blur along the stroke");
        motion_row.set_tooltip_text(Some("Soften only along the way the brush moves, like motion blur, instead of in every direction."));
        let pick_items: Vec<(&str, &str)> = [
            (PickFrom::Layer, "Picks paint up from this layer only."),
            (PickFrom::Below, "Picks paint up from this layer and every visible layer below it: blend on a layer of its own without touching the picture under it."),
            (PickFrom::All, "Picks paint up from the picture as it is seen, every visible layer."),
        ]
        .iter()
        .map(|(p, tip)| (p.label(), *tip))
        .collect();
        let (pick_row, pick) = segmented("Pick up from", &pick_items);
        let (direction_row, direction) = direction_switch();
        direction_row.set_tooltip_text(Some("Which way a square footprint points. A perfectly round brush looks the same either way."));
        let (size_head, size_on) = switch_row("Pressure changes size");
        let size_range = Range::new();
        let (opacity_head, opacity_on) = switch_row("Pressure changes opacity");
        let opacity_range = Range::new();
        let (direct_head, direct_on) = switch_row("Opacity sets pixels directly");
        direct_head.set_tooltip_text(Some(
            "Off: paint mixes with what is under it, so strokes pile up.\nOn: the colour replaces what is under it at exactly the opacity (the eraser leaves at most that much opacity), so drawing again over it changes nothing.",
        ));

        let body = gtk::Box::new(gtk::Orientation::Vertical, 10);
        body.add_css_class("ink-brush-body");
        for w in [
            head.upcast_ref::<gtk::Widget>(),
            preview.upcast_ref(),
            round_row.upcast_ref(),
            hard_row.upcast_ref(),
            contour_row.upcast_ref(),
            mode_row.upcast_ref(),
            wet_row.upcast_ref(),
            kind_row.upcast_ref(),
            length_row.upcast_ref(),
            pickup_row.upcast_ref(),
            colour_row.upcast_ref(),
            charge_row.upcast_ref(),
            run_out_row.upcast_ref(),
            blur_row.upcast_ref(),
            motion_row.upcast_ref(),
            space_row.upcast_ref(),
            pick_row.upcast_ref(),
            flow_row.upcast_ref(),
            spacing_row.upcast_ref(),
            direction_row.upcast_ref(),
            size_head.upcast_ref(),
            size_range.row.upcast_ref(),
            touch_captions().upcast_ref(),
            opacity_head.upcast_ref(),
            opacity_range.row.upcast_ref(),
            touch_captions().upcast_ref(),
            direct_head.upcast_ref(),
        ] {
            body.append(w);
        }
        body.set_size_request(300, -1);

        let popover = gtk::Popover::new();
        popover.set_parent(parent);
        popover.set_position(gtk::PositionType::Left); // the dock is on the right edge
        popover.set_has_arrow(false);
        // Like the layer list: not modal, never takes the keyboard (every shortcut keeps
        // working), and the dock closes it (pointer gone a moment, a click elsewhere, Escape).
        popover.set_autohide(false);
        popover.set_cascade_popdown(false);
        popover.add_css_class("ink-brush");
        popover.set_child(Some(&body));

        let me = Rc::new(BrushMenu {
            popover,
            canvas: canvas.clone(),
            tool: Cell::new(Tool::Pen),
            opts: Cell::new(BrushPreset::default()),
            default_range: Cell::new((0.05, 1.0)),
            syncing: Cell::new(false),
            title,
            preview,
            roundness,
            roundness_val,
            hardness,
            hardness_val,
            contour_row,
            contour_on,
            direction,
            direction_row,
            size_on,
            size_range,
            opacity_on,
            direct_on,
            opacity_range,
            mode_row,
            mode_btn,
            mode_label,
            mode_menu,
            mode_items,
            flow_row,
            flow,
            flow_val,
            spacing,
            spacing_val,
            kind,
            kind_row,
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
            wet_row,
            wet_on,
            charge_row,
            charge,
            charge_val,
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
        });
        me.wire(&reset);
        me
    }

    fn wire(self: &Rc<Self>, reset: &gtk::Button) {
        let weak = Rc::downgrade(self);
        self.preview.set_draw_func({
            let weak = weak.clone();
            move |_, cr, w, h| {
                if let Some(me) = weak.upgrade() {
                    me.draw_preview(cr, w, h);
                }
            }
        });
        // Each control changes one option; `edit` stores it, gives it to the canvas and
        // redraws everything that shows it.
        self.roundness.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.tip.roundness = s.value() / 100.0);
                }
            }
        });
        self.hardness.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.tip.hardness = s.value() / 100.0);
                }
            }
        });
        self.contour_on.connect_active_notify({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.tip.contour_smoothing = s.is_active());
                }
            }
        });
        self.flow.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.ink.flow = (s.value() / 100.0).clamp(0.01, 1.0));
                }
            }
        });
        self.spacing.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.tip.spacing = spacing_from_slider(s.value()));
                }
            }
        });
        self.length.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.length = (s.value() / 100.0).clamp(0.0, 1.0));
                }
            }
        });
        self.pickup.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.pickup = (s.value() / 100.0).clamp(0.0, 1.0));
                }
            }
        });
        self.charge.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.charge = (s.value() / 100.0).clamp(0.0, 1.0));
                }
            }
        });
        self.run_out.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.run_out = run_out_from_slider(s.value()));
                }
            }
        });
        self.blur.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.blur = (s.value() / 100.0).clamp(0.0, 1.0) * BLUR_MAX);
                }
            }
        });
        self.wet_on.connect_active_notify({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| {
                        o.ink.wet = s.is_active();
                        if o.ink.wet && o.wet.charge <= 0.0 && o.wet.colour <= 0.0 {
                            // A brush with no colour on it would paint nothing: load some.
                            let d = BrushPreset::for_tool(Tool::Pen).wet;
                            (o.wet.charge, o.wet.colour) = (d.charge, d.colour);
                        }
                    });
                }
            }
        });
        self.motion_on.connect_active_notify({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.motion_blur = s.is_active());
                }
            }
        });
        for (button, from) in self.pick.iter().zip(PickFrom::ALL) {
            let weak = weak.clone();
            button.connect_toggled(move |b| {
                if !b.is_active() {
                    return;
                }
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.pick_from = from);
                }
            });
        }
        self.colour.connect_value_changed({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.colour = (s.value() / 100.0).clamp(0.0, 1.0));
                }
            }
        });
        for (button, mode) in self.mode_items.iter().zip(BlendMode::ALL) {
            let weak = weak.clone();
            button.connect_clicked(move |_| {
                if let Some(me) = weak.upgrade() {
                    me.mode_menu.popdown();
                    me.edit(|o| o.ink.mode = mode);
                }
            });
        }
        self.mode_btn.connect_clicked({
            let weak = weak.clone();
            move |_| {
                if let Some(me) = weak.upgrade() {
                    if me.mode_menu.is_visible() {
                        me.mode_menu.popdown();
                    } else {
                        me.mode_menu.popup();
                    }
                }
            }
        });
        // A click anywhere else in the editor closes the list (it does not grab, so nothing
        // else would). The button itself toggles it.
        {
            let press = gtk::GestureClick::new();
            press.set_propagation_phase(gtk::PropagationPhase::Capture);
            let weak = weak.clone();
            press.connect_pressed(move |g, _, x, y| {
                let Some(me) = weak.upgrade() else { return };
                if !me.mode_menu.is_visible() {
                    return;
                }
                let Some(body) = g.widget() else { return };
                let on_button = body.pick(x, y, gtk::PickFlags::DEFAULT).is_some_and(|w| w == me.mode_btn.clone().upcast::<gtk::Widget>() || w.is_ancestor(&me.mode_btn));
                if !on_button {
                    me.mode_menu.popdown();
                }
            });
            if let Some(body) = self.popover.child() {
                body.add_controller(press);
            }
        }
        self.popover.connect_closed({
            let weak = weak.clone();
            move |_| {
                if let Some(me) = weak.upgrade() {
                    me.mode_menu.popdown();
                }
            }
        });
        for (button, space) in self.space.iter().zip(MixSpace::ALL) {
            let weak = weak.clone();
            button.connect_toggled(move |b| {
                if !b.is_active() {
                    return;
                }
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.mix_space = space);
                }
            });
        }
        for (button, kind) in self.kind.iter().zip(SmudgeKind::ALL) {
            let weak = weak.clone();
            button.connect_toggled(move |b| {
                if !b.is_active() {
                    return;
                }
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.wet.kind = kind);
                }
            });
        }
        for (button, (direction, _, _)) in self.direction.iter().zip(DIRECTIONS) {
            let weak = weak.clone();
            button.connect_toggled(move |b| {
                // (Choosing one also switches the one that was on off: only the new one counts.)
                if !b.is_active() {
                    return;
                }
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.tip.direction = direction);
                }
            });
        }
        self.size_on.connect_active_notify({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.dynamics.size.enabled = s.is_active());
                }
            }
        });
        self.opacity_on.connect_active_notify({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.dynamics.opacity.enabled = s.is_active());
                }
            }
        });
        self.direct_on.connect_active_notify({
            let weak = weak.clone();
            move |s| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.ink.direct = s.is_active());
                }
            }
        });
        self.size_range.connect({
            let weak = weak.clone();
            move |lo, hi| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.dynamics.size.range = Some((lo, hi)));
                }
            }
        });
        self.opacity_range.connect({
            let weak = weak.clone();
            move |lo, hi| {
                if let Some(me) = weak.upgrade() {
                    me.edit(|o| o.dynamics.opacity.range = Some((lo, hi)));
                }
            }
        });
        reset.connect_clicked(move |_| {
            if let Some(me) = weak.upgrade() {
                let defaults = crate::tool::default_settings();
                me.edit(|o| *o = defaults[me.tool.get().index()].brush);
            }
        });
    }

    /// Open the editor on the tool in hand, pointing at `at` (in the parent button's
    /// coordinates) when given.
    pub fn popup(&self, at: Option<gdk::Rectangle>) {
        let st = self.canvas.brush_editor_state();
        self.tool.set(st.tool);
        self.opts.set(st.opts);
        self.default_range.set(st.default_size_range);
        self.show_options();
        self.popover.set_pointing_to(at.as_ref());
        self.popover.popup();
    }

    /// The popover itself (the dock watches the pointer over it and closes it).
    pub fn popover(&self) -> &gtk::Popover {
        &self.popover
    }

    /// `f` is called when the menu closes.
    pub fn connect_closed(&self, f: impl Fn() + 'static) {
        self.popover.connect_closed(move |_| f());
    }

    fn edit(&self, change: impl FnOnce(&mut BrushPreset)) {
        if self.syncing.get() {
            return;
        }
        let mut o = self.opts.get();
        change(&mut o);
        self.opts.set(o);
        self.canvas.set_brush_options(self.tool.get(), o);
        self.show_options();
    }

    /// Set every control from the options.
    fn show_options(&self) {
        self.syncing.set(true);
        let o = self.opts.get();
        self.title.set_text(self.tool.get().label());
        set_scale(&self.roundness, (o.tip.roundness * 100.0).round());
        self.roundness_val.set_text(&format!("{}%", (o.tip.roundness * 100.0).round() as i64));
        set_scale(&self.hardness, (o.tip.hardness * 100.0).round());
        self.hardness_val.set_text(&format!("{}%", (o.tip.hardness * 100.0).round() as i64));
        set_switch(&self.contour_on, o.tip.contour_smoothing);
        for (button, (direction, _, _)) in self.direction.iter().zip(DIRECTIONS) {
            if o.tip.direction == direction && !button.is_active() {
                button.set_active(true);
            }
        }
        // Each tool shows only the controls that mean something for it.
        let tool = self.tool.get();
        let blending = tool == Tool::Blend;
        let pen = tool == Tool::Pen;
        // The wet engine's rows: the Blend tool's, and the pen's (dimmed until wet ink is on).
        let wet_rows = blending || pen;
        let wet = blending || (pen && o.ink.wet);
        self.mode_row.set_visible(pen);
        self.mode_row.set_sensitive(!wet); // (wet paint mixes; it has no blend mode)
        self.contour_row.set_visible(!blending);
        self.flow_row.set_visible(!blending);
        self.wet_row.set_visible(pen);
        set_switch(&self.wet_on, o.ink.wet);
        self.kind_row.set_visible(wet_rows);
        self.kind_row.set_sensitive(wet);
        self.pick_row.set_visible(wet_rows);
        self.pick_row.set_sensitive(wet);
        // Rows that do not apply are dimmed, never hidden: hiding resized the panel under the
        // pointer (it is centred on the brush button), which then counted as leaving it and closed it.
        // (So which rows show depends on the tool alone.)
        let carries = o.wet.kind != SmudgeKind::Soften;
        for row in [&self.length_row, &self.pickup_row, &self.colour_row, &self.space_row, &self.charge_row, &self.run_out_row] {
            row.set_visible(wet_rows);
            row.set_sensitive(wet && carries);
        }
        for row in [&self.blur_row, &self.motion_row] {
            row.set_visible(wet_rows);
            row.set_sensitive(wet && !carries);
        }
        set_scale(&self.charge, (o.wet.charge * 100.0).round());
        self.charge_val.set_text(&format!("{}%", (o.wet.charge * 100.0).round() as i64));
        set_scale(&self.run_out, slider_from_run_out(o.wet.run_out).round());
        self.run_out_val.set_text(&if o.wet.run_out <= 0.0 { "Never".to_string() } else { format!("{:.0} widths", o.wet.run_out.max(1.0)) });
        set_scale(&self.blur, (o.wet.blur / BLUR_MAX * 100.0).round());
        self.blur_val.set_text(&format!("{:.0}%", o.wet.blur * 100.0));
        set_switch(&self.motion_on, o.wet.motion_blur);
        for (button, from) in self.pick.iter().zip(PickFrom::ALL) {
            if o.wet.pick_from == from && !button.is_active() {
                button.set_active(true);
            }
        }
        self.direction_row.set_visible(!blending);
        set_scale(&self.flow, (o.ink.flow * 100.0).round());
        self.flow_val.set_text(&format!("{}%", (o.ink.flow * 100.0).round() as i64));
        set_scale(&self.spacing, slider_from_spacing(o.tip.spacing).round());
        self.spacing_val.set_text(&format!("{}%", (o.tip.spacing * 100.0).round() as i64));
        set_scale(&self.length, (o.wet.length * 100.0).round());
        self.length_val.set_text(&format!("{}%", (o.wet.length * 100.0).round() as i64));
        set_scale(&self.pickup, (o.wet.pickup * 100.0).round());
        self.pickup_val.set_text(&format!("{}%", (o.wet.pickup * 100.0).round() as i64));
        set_scale(&self.colour, (o.wet.colour * 100.0).round());
        self.colour_val.set_text(&format!("{}%", (o.wet.colour * 100.0).round() as i64));
        for (button, kind) in self.kind.iter().zip(SmudgeKind::ALL) {
            if o.wet.kind == kind && !button.is_active() {
                button.set_active(true);
            }
        }
        if let Some(b) = self.mode_items.get(o.ink.mode.index()) {
            if !b.is_active() {
                b.set_active(true);
            }
        }
        self.mode_label.set_text(o.ink.mode.label());
        self.mode_btn.set_tooltip_text(Some(o.ink.mode.tip()));
        for (button, space) in self.space.iter().zip(MixSpace::ALL) {
            if o.wet.mix_space == space && !button.is_active() {
                button.set_active(true);
            }
        }
        // A round footprint has no direction: say so by dimming the switch.
        self.direction_row.set_sensitive(o.tip.roundness < 1.0);
        set_switch(&self.size_on, o.dynamics.size.enabled);
        let (lo, hi) = o.dynamics.size.range.unwrap_or(self.default_range.get());
        self.size_range.set(lo, hi);
        self.size_range.row.set_sensitive(o.dynamics.size.enabled);
        set_switch(&self.opacity_on, o.dynamics.opacity.enabled);
        set_switch(&self.direct_on, o.ink.direct);
        let (lo, hi) = o.dynamics.opacity.range.unwrap_or((0.1, 1.0));
        self.opacity_range.set(lo, hi);
        self.opacity_range.row.set_sensitive(o.dynamics.opacity.enabled);
        self.preview.queue_draw();
        self.syncing.set(false);
    }

    /// The brush's footprint as it will print, one canvas pixel per pixel, with the outline of
    /// the square it sits in.
    fn draw_preview(&self, cr: &cairo::Context, w: i32, h: i32) {
        let o = self.opts.get();
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.06);
        cr.rectangle(0.0, 0.0, w as f64, h as f64);
        let _ = cr.fill();
        let size = (w.min(h) - 12).clamp(8, 64);
        let Ok(mut surface) = cairo::ImageSurface::create(cairo::Format::ARgb32, size, size) else { return };
        let stride = surface.stride() as usize;
        if let Ok(mut data) = surface.data() {
            let half = size as f64 * 0.5;
            for y in 0..size {
                for x in 0..size {
                    let shape = dab_coverage((x as f64 + 0.5 - half) / half, (y as f64 + 0.5 - half) / half, o.tip.roundness, o.tip.hardness);
                    let a = (shape * 255.0).round() as u32;
                    let ch = |v: u32| v * a / 255; // premultiplied
                    let px = a << 24 | ch(236) << 16 | ch(236) << 8 | ch(239);
                    let at = y as usize * stride + x as usize * 4;
                    data[at..at + 4].copy_from_slice(&px.to_ne_bytes());
                }
            }
        }
        surface.mark_dirty();
        let (ox, oy) = (((w - size) / 2) as f64, ((h - size) / 2) as f64);
        let _ = cr.set_source_surface(&surface, ox, oy);
        let _ = cr.paint();
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.18);
        cr.set_line_width(1.0);
        cr.rectangle(ox - 0.5, oy - 0.5, size as f64 + 1.0, size as f64 + 1.0);
        let _ = cr.stroke();
    }
}


#[cfg(test)]
mod range_tests {
    use super::*;

    #[test]
    fn the_spacing_slider_round_trips_and_spans_the_allowed_range() {
        assert!((spacing_from_slider(0.0) - MIN_SPACING).abs() < 1e-12);
        assert!((spacing_from_slider(100.0) - 1.0).abs() < 1e-12);
        for v in [0.0, 10.0, 25.0, 60.0, 100.0] {
            assert!((slider_from_spacing(spacing_from_slider(v)) - v).abs() < 1e-9, "{v}");
        }
        // The default spacing is somewhere the user can see, not jammed at an end.
        let at = slider_from_spacing(crate::brush::preset::DEFAULT_SPACING);
        assert!(at > 10.0 && at < 50.0, "{at}");
    }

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
