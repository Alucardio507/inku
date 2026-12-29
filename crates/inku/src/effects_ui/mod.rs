//! The effect bar: where an effect's settings are set, over the canvas.
//!
//! Every effect gets the same bar, built from its list of settings (`effects::ParamDef`): a
//! slider for a number, a drop-down for a choice, a switch, a colour button, in equal cells side by
//! side, in up to three rows; an effect with more settings than that scrolls sideways (the wheel,
//! the scrollbar; its edges fade where there is more). Settings that only matter for one choice
//! (say the angle of a motion blur) are only there while it is picked; the bar keeps its size.
//!
//! A small notch sits on top of the settings: the effect's name, the preview button (hold it to
//! see the original), the die (settings at random, right-click to go back), Reset, the round buttons (tick = keep it as ONE undo step, cross = put
//! the layer back exactly as it was) and a fold button that slides the settings away so the
//! picture can be looked at; the notch stays to bring them back (and to apply or cancel).
//!
//! The effect is previewed live on the layer: the result is worked out on a worker thread a
//! moment after the last change and shown as an open edit of the layer. While the bar is up the
//! dock's panels are locked, so nothing else can touch the layer (the view, and F11, still work).
//! The last settings of each effect (applied, cancelled or swapped away from) are remembered for the session.

use crate::canvas::InkCanvas;
use inku_core::compute::CancellationToken;
use inku_fx::{EffectKind, Kind, ParamDef, Params, Value};
use crate::dock::DOCK_RESERVE;
use inku_ui::icon::{self, Icon};
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};
use std::time::Duration;

/// The width of every setting's cell when there is room...
const CELL_W: i32 = 180;
/// ...and the least it shrinks to before settings go onto another row.
const MIN_CELL: i32 = 160;
const MOST_ROWS: usize = 3;
/// The gaps between cells.
const GAP: i32 = 14;
const ROW_GAP: i32 = 4;
/// The most of the rows that is seen at once, in however wide a window (seven cells).
const MOST_W: i32 = 7 * (MIN_CELL + GAP) - GAP;
/// What the settings' box adds around its cells (padding and border, both sides).
const BODY_PAD: i32 = 26;
/// The bar stays this far from each side of the window (half of what the dock takes, as the
/// dock only slides out over the bar's ends when asked, and the bar sits low).
const SIDE: i32 = DOCK_RESERVE / 2;
/// How long the bar takes to slide in and out, and the settings to fold away.
const SLIDE_MS: u32 = 220;

const CSS: &str = include_str!("effects_ui.css");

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

mod fields;
mod icons;
mod layout;
mod picker;
mod session;
pub(crate) use self::session::GPU_PREVIEW_IDLE;

use fields::*;
use layout::*;
use session::*;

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

/// Development (`INKU_SHOW=effects`): `open_last` with its effect menu open.
pub fn open_menu(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64) {
    open_last(anchor, canvas, layer_id);
    let bar = ACTIVE.with(|a| a.borrow().as_ref().map(|s| s.bar.clone()));
    let title = bar.and_then(|b| b.first_child()).and_then(|notch| notch.first_child()).and_downcast::<gtk::MenuButton>();
    if let Some(title) = title {
        glib::timeout_add_local_once(Duration::from_millis(2 * SLIDE_MS as u64), move || title.popup());
    }
}

/// (`slide`: whether the bar slides up from the bottom, or is simply there.)
fn open_inner(anchor: &impl IsA<gtk::Widget>, canvas: &InkCanvas, layer_id: u64, kind: EffectKind, slide: bool) {
    inku_diag::actions::did(format!("the effect {}", kind.name()));
    let Some(window) = anchor.root().and_then(|r| r.dynamic_cast::<gtk::Window>().ok()) else { return };
    let Some(overlay) = window.child().and_then(|c| c.downcast::<gtk::Overlay>().ok()) else { return };
    // (On every picked layer if this one is picked.)
    if !canvas.effect_begin(layer_id, true) {
        return;
    }
    add_style();
    LAST.with(|l| l.set(Some(kind)));

    let (cw, ch) = canvas.canvas_size();
    let min_side = cw.min(ch).max(1) as f64;
    let defs = kind.params();
    let start = remembered(kind).unwrap_or_else(|| Params::defaults(defs));
    let is_centre = |d: &ParamDef| matches!(d.key, "cx" | "cy");
    let fields: Rc<Vec<Field>> = Rc::new(
        // (The centre comes last: it is set by dragging it on the canvas.)
        defs.iter()
            .filter(|d| !is_centre(d))
            .chain(defs.iter().filter(|d| is_centre(d)))
            .map(|d| build_field(d, start.get(d.key).unwrap_or_else(|| d.default_value()), min_side))
            .collect(),
    );

    let rows = Rows::new(fields.clone(), defs, if window.width() > 0 { window.width() } else { 1400 });

    // The notch: the name, then the little controls. Nothing in here ever changes size.
    // The name is a button: it opens the list of effects, to swap this one for another.
    let title = gtk::MenuButton::new();
    title.add_css_class("ink-fx-titlebtn");
    title.set_focusable(false);
    title.set_direction(gtk::ArrowType::Up);
    title.set_tooltip_text(Some("Switch to another effect"));
    let named = gtk::Box::new(gtk::Orientation::Horizontal, 4);
    named.append(&gtk::Label::new(Some(kind.name())));
    named.append(&Icon::new(icon::DOWN));
    title.set_child(Some(&named));
    // (The session does not exist yet: the list finds it through this once it does.)
    let slot: Rc<RefCell<Weak<Session>>> = Rc::new(RefCell::new(Weak::new()));
    let menu = picker::menu(kind, {
        let slot = slot.clone();
        move |k| {
            let session = slot.borrow().upgrade();
            if let Some(s) = session {
                glib::idle_add_local_once(move || swap(&s, k));
            }
        }
    });
    title.set_popover(Some(&menu));
    let spinner = gtk::Spinner::new(); // (always there, so showing it moves nothing)
    spinner.set_size_request(14, 14);
    spinner.set_valign(gtk::Align::Center);

    // Held to see the original (`session::hold`); the press is wired once the session exists.
    let (seen, preview_icon) = (gtk::Box::new(gtk::Orientation::Horizontal, 6), Icon::new(icon::EYE));
    seen.append(&preview_icon);
    seen.append(&gtk::Label::new(Some("Preview")));
    let preview = gtk::Button::builder().child(&seen).build();
    preview.add_css_class("ink-fx-preview");
    preview.set_focusable(false);
    preview.set_tooltip_text(Some("Hold to see the original"));
    let (reset, _) = icon::button(icon::RESET, "Reset");
    reset.set_tooltip_text(Some("Back to the default settings"));
    let die = gtk::Button::new();
    die.add_css_class("ink-fx-die");
    die.set_focusable(false);
    die.set_child(Some(&icons::die()));
    die.set_tooltip_text(Some("Surprise me: settings at random (right-click: back to the ones before)"));
    let cancel = gtk::Button::builder().child(&Icon::new(icon::CLOSE)).build();
    cancel.add_css_class("ink-fx-round");
    cancel.set_focusable(false);
    cancel.set_margin_start(6);
    cancel.set_tooltip_text(Some("Cancel (Esc)"));
    let ok = gtk::Button::builder().child(&Icon::new(icon::CHECK)).build();
    ok.add_css_class("ink-fx-round");
    ok.add_css_class("ink-fx-ok");
    ok.set_focusable(false);
    ok.set_tooltip_text(Some("Apply (Enter)"));
    let fold_icon = Icon::new(icon::DOWN);
    let fold = gtk::Button::builder().child(&fold_icon).build();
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
        die.upcast_ref(),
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
    body.append(&rows.scroller);
    rows.scroller.set_hexpand(true);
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
                fold_icon.set_shape(icon::UP);
                b.set_tooltip_text(Some("Show the settings"));
            } else {
                body_rev.set_visible(true);
                body_rev.set_reveal_child(true);
                notch.remove_css_class("collapsed");
                fold_icon.set_shape(icon::DOWN);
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
    shell.set_margin_start(SIDE);
    shell.set_margin_end(SIDE);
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
        fields: fields.clone(),
        revision: Cell::new(0),
        shown: Cell::new(u64::MAX),
        running: Cell::new(false),
        held: RefCell::new(None),
        next_at: Cell::new(None),
        waiting: Cell::new(false),
        cancel_token: RefCell::new(None),
        pending_finish: Cell::new(false),
        pending_keep: Cell::new(false),
        finishing: Cell::new(false),
        preview: preview.clone(),
        preview_icon,
        spinner,
        overlay,
        window: window.clone(),
        shell: shell.clone(),
        bar: bar.clone(),
        rows,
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
                        s.rows.arrange();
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
                // The wheel opens above the whole bar (not over its other settings), and its
                // eyedropper picks from the picture as it was: the original shows meanwhile,
                // as while the preview button is held.
                button.set_keep_clear(&bar);
                let held = |down: bool| -> Rc<dyn Fn()> {
                    let weak: Weak<Session> = Rc::downgrade(&s);
                    Rc::new(move || {
                        if let Some(s) = weak.upgrade() {
                            hold(&s, down);
                        }
                    })
                };
                button.set_canvas_pick(crate::color::PickHooks { start: held(true), end: held(false) });
            }
            Input::Angle(scale) => {
                let c = on_change(&s);
                scale.connect_value_changed(move |_| c());
            }
        }
    }
    {
        // Claimed in the capture phase: the button's own click handling never sees the press,
        // and the release comes back here wherever the pointer went meanwhile.
        let press = gtk::GestureClick::new();
        press.set_button(gdk::BUTTON_PRIMARY);
        press.set_propagation_phase(gtk::PropagationPhase::Capture);
        let held = |down: bool| {
            let weak: Weak<Session> = Rc::downgrade(&s);
            move || {
                if let Some(s) = weak.upgrade() {
                    hold(&s, down);
                }
            }
        };
        let (down, up, cancel) = (held(true), held(false), held(false));
        press.connect_pressed(move |g, _, _, _| {
            g.set_state(gtk::EventSequenceState::Claimed);
            down();
        });
        press.connect_released(move |_, _, _, _| up());
        press.connect_cancel(move |_, _| cancel());
        preview.add_controller(press);
    }
    {
        let weak: Weak<Session> = Rc::downgrade(&s);
        reset.connect_clicked(move |_| {
            let Some(s) = weak.upgrade() else { return };
            for f in s.fields.iter() {
                f.input.set(f.def.default_value());
            }
            s.rows.arrange();
            changed(&s);
        });
    }
    {
        // The die: a click rolls, a right click goes back to what was set before the last rolls.
        let before: Rc<RefCell<Option<Vec<Value>>>> = Rc::new(RefCell::new(None));
        let weak: Weak<Session> = Rc::downgrade(&s);
        die.connect_clicked({
            let (before, weak) = (before.clone(), weak.clone());
            move |_| {
                let Some(s) = weak.upgrade() else { return };
                inku_diag::actions::did("effect settings at random");
                before.borrow_mut().get_or_insert_with(|| s.fields.iter().map(|f| f.input.value()).collect());
                for f in s.fields.iter() {
                    f.roll();
                }
                s.rows.arrange();
                changed(&s);
            }
        });
        let back = gtk::GestureClick::new();
        back.set_button(gdk::BUTTON_SECONDARY);
        back.connect_pressed(move |_, _, _, _| {
            let (Some(s), Some(values)) = (weak.upgrade(), before.borrow_mut().take()) else { return };
            for (f, v) in s.fields.iter().zip(values) {
                f.input.set(v);
            }
            s.rows.arrange();
            changed(&s);
        });
        die.add_controller(back);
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
                .is_some_and(|f| f.ancestor(gtk::Popover::static_type()).is_some());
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
                    if gtk::prelude::GtkWindowExt::focus(&s.window).is_some_and(|f| f.is::<gtk::Text>()) {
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

    if let Some(surface) = window.surface() {
        // The window may change size under it (fullscreen, a resize): fit the rows to it again
        // (a moment later, once the window's widgets have their new size).
        let weak: Weak<Session> = Rc::downgrade(&s);
        let resized = surface.connect_width_notify(move |_| {
            let weak = weak.clone();
            glib::timeout_add_local_once(Duration::from_millis(50), move || {
                if let Some(s) = weak.upgrade() {
                    s.rows.fit(s.overlay.width());
                }
            });
        });
        let resized = Cell::new(Some(resized));
        shell.connect_unrealize(move |_| {
            if let Some(id) = resized.take() {
                surface.disconnect(id);
            }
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

/// The open effect bar, for the trial (`app::trial`).
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    fn active() -> Rc<Session> {
        ACTIVE.with(|a| a.borrow().clone()).expect("the effect bar is open")
    }

    /// A preview is being worked out, or due.
    pub(crate) fn works() -> bool {
        active().running.get() || active().waiting.get()
    }

    /// The preview button goes down or up.
    pub(crate) fn hold_preview(down: bool) {
        hold(&active(), down);
    }

    /// A setting is changed.
    pub(crate) fn change() {
        changed(&active());
    }

    pub(crate) fn apply() {
        end(&active(), true);
    }
}
