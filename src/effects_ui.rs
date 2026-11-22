//! The effect bar: where an effect's settings are set, over the canvas.
//!
//! Every effect gets the same bar, built from its list of settings (`effects::ParamDef`): a
//! slider for a number, a drop-down for a choice, a switch, a colour button, laid out side by
//! side (wrapping onto more rows when there are many). A setting that only matters for one
//! choice (say, the angle of a motion blur) shows only while that choice is picked.
//!
//! The effect is previewed live on the layer: the result is worked out on a worker thread a
//! moment after the last change and shown as an open edit of the layer. The round buttons
//! decide, as in the transform tool: the tick (or Enter) keeps it as ONE undo step, the cross
//! (or Esc) puts the layer back exactly as it was. While the bar is up the rest of the window
//! is locked, so nothing else can touch the layer. The settings of each effect are remembered
//! until the app closes; "Reset" brings the defaults back.

use crate::canvas::InkCanvas;
use crate::effects::{EffectKind, Kind, ParamDef, Params, Value};
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::sync::Arc;

/// The width of every setting's cell, so the bar never changes size as values change.
const CELL_W: i32 = 170;

const CSS: &str = "
.ink-fx-bar.ink-brush-body {
    background-color: alpha(#1c1c1f, 0.97);
    border: 1px solid alpha(white, 0.12);
    border-radius: 22px;
    padding: 10px 16px;
    box-shadow: 0 6px 24px alpha(black, 0.45);
}
.ink-fx-bar button.ink-fx-round {
    min-width: 40px;
    min-height: 40px;
    padding: 0;
    border-radius: 99px;
    font-size: 18px;
}
.ink-fx-bar button.ink-fx-ok {
    background: #8ab4f8;
    color: #14161a;
}
.ink-fx-bar button.ink-fx-ok:hover {
    background: #a5c6fa;
}
.ink-fx-bar scale {
    min-width: 160px;
}
.ink-fx-bar flowboxchild {
    padding: 0;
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
}

impl Input {
    fn value(&self) -> Value {
        match self {
            Input::Slider(s) => Value::Num(s.value()),
            Input::Choice(d) => Value::Index(d.selected() as usize),
            Input::Toggle(t) => Value::Flag(t.is_active()),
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
    l
}

/// A cell of the bar: the name on top, the control under it.
fn cell(name: &gtk::Label, control: &impl IsA<gtk::Widget>) -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Vertical, 4);
    row.set_size_request(CELL_W, -1);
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
            if let Value::Num(v) = start {
                scale.set_value(v);
            }
            let value = gtk::Label::new(None);
            value.add_css_class("dim");
            value.set_width_chars(6);
            value.set_xalign(1.0);
            let show = {
                let value = value.clone();
                move |s: &gtk::Scale| value.set_text(&format_number(s.value(), step, unit))
            };
            show(&scale);
            scale.connect_value_changed(show);
            let head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
            head.append(&name_label(def.label));
            head.append(&value);
            let row = gtk::Box::new(gtk::Orientation::Vertical, 2);
            row.set_size_request(CELL_W, -1);
            row.append(&head);
            row.append(&scale);
            Field { def, row, input: Input::Slider(scale) }
        }
        Kind::Choice { options, .. } => {
            let dd = gtk::DropDown::from_strings(options);
            if let Value::Index(i) = start {
                dd.set_selected(i.min(options.len().saturating_sub(1)) as u32);
            }
            dd.set_size_request(CELL_W, -1);
            let row = cell(&name_label(def.label), &dd);
            Field { def, row, input: Input::Choice(dd) }
        }
        Kind::Toggle { .. } => {
            let sw = gtk::Switch::new();
            sw.set_halign(gtk::Align::Start);
            if let Value::Flag(f) = start {
                sw.set_active(f);
            }
            let row = cell(&name_label(def.label), &sw);
            Field { def, row, input: Input::Toggle(sw) }
        }
        Kind::Colour { .. } => {
            let dialog = gtk::ColorDialog::new();
            dialog.set_with_alpha(false);
            let button = gtk::ColorDialogButton::new(Some(dialog));
            button.set_halign(gtk::Align::Start);
            let row = cell(&name_label(def.label), &button);
            let field = Field { def, row, input: Input::Colour(button) };
            field.input.set(start);
            field
        }
    }
}

/// Settings that belong to one choice only are dimmed while it is not picked. (They stay in
/// place: hiding them would re-flow the bar and make it jump about as you change settings.)
fn refresh(fields: &[Field]) {
    for f in fields {
        let Some((key, allowed)) = f.def.when else { continue };
        let chosen = fields
            .iter()
            .find(|g| g.def.key == key)
            .and_then(|g| match &g.input {
                Input::Choice(d) => Some(d.selected() as usize),
                _ => None,
            })
            .unwrap_or(0);
        let on = allowed.contains(&chosen);
        f.row.set_sensitive(on);
        f.row.set_opacity(if on { 1.0 } else { 0.3 });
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
    preview: gtk::Switch,
    spinner: gtk::Spinner,
    // The window around it all.
    overlay: gtk::Overlay,
    window: gtk::Window,
    bar: gtk::Box,
    /// The dock's panels, locked while the bar is up (the canvas itself can still be moved).
    locked: Vec<gtk::Widget>,
    keys: RefCell<Option<gtk::EventControllerKey>>,
}

impl Session {
    fn params(&self) -> Params {
        Params(self.fields.iter().map(|f| (f.def.key, f.input.value())).collect())
    }

    /// The bar goes away and the rest of the window wakes up.
    fn teardown(&self) {
        self.overlay.remove_overlay(&self.bar);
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
        s.teardown();
        return;
    }
    remember(s.kind, s.params());
    if s.shown.get() == s.revision.get() {
        // The picture on the canvas already is this one.
        s.canvas.effect_finish(s.layer_id, true);
        s.teardown();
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
        s.teardown();
    });
}

/// Starts the effect `kind` on the layer with this id: the bar comes up over the canvas.
/// `anchor` is any widget in the window it belongs to.
pub fn open(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64, kind: EffectKind) {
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

    // The settings, side by side in equal cells; many of them wrap onto more rows.
    let n = fields.len();
    let per_line = (if n <= 5 { n.max(1) } else { ((n + 1) / 2).min(6) }) as u32;
    let flow = gtk::FlowBox::new();
    flow.set_selection_mode(gtk::SelectionMode::None);
    flow.set_homogeneous(true);
    flow.set_column_spacing(16);
    flow.set_row_spacing(8);
    flow.set_min_children_per_line(1);
    flow.set_max_children_per_line(per_line);
    flow.set_valign(gtk::Align::Center);
    for f in fields.iter() {
        flow.append(&f.row);
    }
    refresh(&fields);
    let scroller = gtk::ScrolledWindow::builder()
        .hscrollbar_policy(gtk::PolicyType::Never)
        .propagate_natural_height(true)
        .propagate_natural_width(true)
        .max_content_height(220)
        .child(&flow)
        .build();

    // The controls: name, preview switch, and the buttons. Nothing in here ever changes size.
    let title = gtk::Label::new(Some(kind.name()));
    title.add_css_class("brush-title");
    title.set_xalign(0.0);

    let preview = gtk::Switch::new();
    preview.set_active(true);
    preview.set_valign(gtk::Align::Center);
    let spinner = gtk::Spinner::new(); // (always there, so showing it moves nothing)
    let preview_label = gtk::Label::new(Some("Preview"));
    preview_label.set_hexpand(true);
    preview_label.set_xalign(0.0);
    let preview_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    preview_row.append(&preview);
    preview_row.append(&preview_label);
    preview_row.append(&spinner);

    let reset = gtk::Button::with_label("Reset");
    reset.set_focusable(false);
    reset.set_valign(gtk::Align::Center);
    reset.set_hexpand(true);
    let cancel = gtk::Button::with_label("✕");
    cancel.add_css_class("ink-fx-round");
    cancel.set_focusable(false);
    cancel.set_tooltip_text(Some("Cancel (Esc)"));
    let ok = gtk::Button::with_label("✓");
    ok.add_css_class("ink-fx-round");
    ok.add_css_class("ink-fx-ok");
    ok.set_focusable(false);
    ok.set_tooltip_text(Some("Apply (Enter)"));
    let button_row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    button_row.append(&reset);
    button_row.append(&cancel);
    button_row.append(&ok);

    let controls = gtk::Box::new(gtk::Orientation::Vertical, 10);
    controls.set_valign(gtk::Align::Center);
    controls.set_size_request(190, -1);
    controls.append(&title);
    controls.append(&preview_row);
    controls.append(&button_row);

    let bar = gtk::Box::new(gtk::Orientation::Horizontal, 20);
    bar.add_css_class("ink-brush-body");
    bar.add_css_class("ink-fx-bar");
    bar.set_halign(gtk::Align::Center);
    bar.set_valign(gtk::Align::End);
    bar.set_margin_start(16);
    bar.set_margin_end(16);
    bar.set_margin_bottom(14);
    bar.append(&scroller);
    bar.append(&controls);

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
    overlay.add_overlay(&bar);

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
        bar: bar.clone(),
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
                        refresh(&s.fields);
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
        }
    }
    {
        let weak: Weak<Session> = Rc::downgrade(&s);
        preview.connect_active_notify(move |sw| {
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
            refresh(&s.fields);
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
            match key {
                gdk::Key::Escape => {
                    end(&s, false);
                    glib::Propagation::Stop
                }
                gdk::Key::Return | gdk::Key::KP_Enter | gdk::Key::ISO_Enter => {
                    end(&s, true);
                    glib::Propagation::Stop
                }
                _ => glib::Propagation::Proceed,
            }
        });
        window.add_controller(keys.clone());
        *s.keys.borrow_mut() = Some(keys);
    }

    ACTIVE.with(|a| *a.borrow_mut() = Some(s.clone()));
    run_preview(&s);
}
