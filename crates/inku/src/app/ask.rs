//! The cards that ask before anything is lost (replace a file, discard changes): a card
//! inside the main window (`Sheet`) with a badge, a question, the facts and keyboard-labelled
//! answers. (The size card is one too.)

use super::*;

/// How a question card is answered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Answer {
    /// Leave everything as it is (Esc, closing the card).
    Keep,
    /// Save the drawing first, then go on (only offered when `Ask::save` is set).
    Save,
    /// Go ahead: discard, replace, quit.
    Go,
}

/// A question card: inku's own modal (dark, like the dock and the file card) in place of the
/// theme's plain alert, with symbols, colour for what is at stake, and key hints.
pub(super) struct Ask<'a> {
    /// Red for losing work, amber for overwriting a file.
    pub(super) danger: bool,
    pub(super) title: &'a str,
    pub(super) detail: &'a str,
    /// The safe button (focused, Esc): "Keep", "Cancel".
    pub(super) keep: &'a str,
    /// The button that goes ahead, with its symbol: ("✕", "Discard").
    pub(super) go: (&'a str, &'a str),
    /// Offer "Save first…" (Ctrl+S).
    pub(super) save: bool,
    /// Show what is on the canvas: name, size, layers, time spent on it.
    pub(super) facts: bool,
}

pub(super) const ASK_CSS: &str = include_str!("ask.css");

/// A question card's content and its buttons: the body of `App::ask`'s card, and the
/// second page of the size card.
pub(super) struct AskCard {
    pub(super) card: gtk::Box,
    pub(super) keep: gtk::Button,
    pub(super) save: Option<gtk::Button>,
    pub(super) go: gtk::Button,
}

/// The column every card is laid out in.
pub(super) fn ask_column() -> gtk::Box {
    let card = gtk::Box::new(gtk::Orientation::Vertical, 12);
    card.set_size_request(320, -1);
    card.set_margin_top(18);
    card.set_margin_bottom(14);
    card.set_margin_start(16);
    card.set_margin_end(16);
    card
}

/// Badge, title and one line of what it means, centred.
pub(super) fn ask_head(glyph: &str, title: &str, detail: &str) -> gtk::Box {
    let badge = gtk::Label::new(Some(glyph));
    badge.add_css_class("ink-ask-badge");
    badge.set_halign(gtk::Align::Center);
    let title = gtk::Label::new(Some(title));
    title.add_css_class("ink-ask-title");
    title.set_justify(gtk::Justification::Center);
    title.set_wrap(true);
    title.set_max_width_chars(28);
    let detail = gtk::Label::new(Some(detail));
    detail.add_css_class("ink-ask-detail");
    detail.set_justify(gtk::Justification::Center);
    detail.set_wrap(true);
    detail.set_max_width_chars(34);
    let head = gtk::Box::new(gtk::Orientation::Vertical, 6);
    head.append(&badge);
    head.append(&title);
    head.append(&detail);
    head
}

/// A card button: symbol + label, and the key that does the same, shown as a small keycap.
pub(super) fn ask_button(label: &str, key: Option<&str>) -> gtk::Button {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 5);
    row.set_halign(gtk::Align::Center);
    row.append(&gtk::Label::new(Some(label)));
    if let Some(k) = key {
        let k = gtk::Label::new(Some(k));
        k.add_css_class("ink-ask-key");
        k.set_valign(gtk::Align::Center);
        row.append(&k);
    }
    let b = gtk::Button::new();
    b.set_child(Some(&row));
    b
}

/// A card inside the main window, over the canvas and the dock (the title bar stays above):
/// a scrim takes the clicks meant for what is under it, and the window's colour wheel (and
/// its eyedropper, on the canvas) works with it, which a separate window would shut out.
///
/// Cards stack: a new one goes on top of any already up (its scrim dims the one below), and
/// only the top one is live: it has the keyboard, Tab stays in it, and no key acts behind it.
/// Closing it gives the one below its keyboard back. The stack is the overlay's own order.
pub(super) struct Sheet {
    overlay: gtk::Overlay,
    scrim: gtk::Box,
    pub(super) card: gtk::Box,
    window: gtk::ApplicationWindow,
    guard: gtk::EventControllerKey,
    /// What had the keyboard when the card opened: it gets it back when the card closes.
    refocus: Option<glib::WeakRef<gtk::Widget>>,
}

/// The card on top of the stack, if any.
fn top_card(overlay: &gtk::Overlay) -> Option<gtk::Widget> {
    let mut c = overlay.last_child();
    while let Some(w) = c {
        if w.has_css_class("ink-ask-sheet") {
            return Some(w);
        }
        c = w.prev_sibling();
    }
    None
}

impl Sheet {
    /// Show `child` as a card, on top of any already up. `tone`: "danger", "caution" or "info".
    pub(super) fn open(app: &App, tone: &str, child: &impl IsA<gtk::Widget>) -> Sheet {
        let overlay = app.dock.widget().clone();
        // The wheel belongs to what is under the new card (it gives its keyboard back first).
        if let Some(wheel) = crate::color::shared() {
            wheel.close();
        }
        let refocus = gtk::prelude::GtkWindowExt::focus(&app.window).map(|f| f.downgrade());
        if let Some(below) = top_card(&overlay) {
            below.set_can_focus(false); // (no Tab into it, nor anything in it)
        }
        let scrim = gtk::Box::new(gtk::Orientation::Vertical, 0);
        scrim.add_css_class("ink-ask-scrim");
        let card = gtk::Box::new(gtk::Orientation::Vertical, 0);
        card.add_css_class("ink-ask");
        card.add_css_class("ink-ask-sheet");
        card.add_css_class(tone);
        card.set_halign(gtk::Align::Center);
        card.set_valign(gtk::Align::Center);
        card.append(child);
        // Keys the card's widgets left unused stop at it: no shortcut acts behind it. (Bubble:
        // the widgets had their turn. Arrows go on, for the window's focus moves.)
        let keys = gtk::EventControllerKey::new();
        keys.connect_key_pressed(|_, key, _, _| {
            use gdk::Key as K;
            if matches!(key, K::Up | K::Down | K::Left | K::Right) { glib::Propagation::Proceed } else { glib::Propagation::Stop }
        });
        card.add_controller(keys);
        // Before anything else gets a key: Tab goes round the top card only, and a key with
        // the keyboard elsewhere (the canvas, after the eyedropper's click) brings it back to
        // the card instead of reaching a shortcut. The wheel keeps its keys (Esc closes it).
        let guard = gtk::EventControllerKey::new();
        guard.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let (card, window) = (card.downgrade(), app.window.clone());
            guard.connect_key_pressed(move |_, key, _, mods| {
                use gdk::Key as K;
                let Some(card) = card.upgrade() else { return glib::Propagation::Proceed };
                let Some(overlay) = card.parent().and_downcast::<gtk::Overlay>() else { return glib::Propagation::Proceed };
                if top_card(&overlay).as_ref() != Some(card.upcast_ref()) {
                    return glib::Propagation::Proceed; // (the top card's guard decides)
                }
                if crate::color::shared().is_some_and(|w| w.has_focus_within() || (w.is_open() && key == K::Escape)) {
                    return glib::Propagation::Proceed;
                }
                if !card.state_flags().contains(gtk::StateFlags::FOCUS_WITHIN) {
                    card.child_focus(gtk::DirectionType::TabForward);
                    return glib::Propagation::Stop;
                }
                if matches!(key, K::Tab | K::ISO_Left_Tab | K::KP_Tab) {
                    let back = key == K::ISO_Left_Tab || mods.contains(gdk::ModifierType::SHIFT_MASK);
                    let dir = if back { gtk::DirectionType::TabBackward } else { gtk::DirectionType::TabForward };
                    if !card.child_focus(dir) {
                        gtk::prelude::GtkWindowExt::set_focus(&window, None::<&gtk::Widget>); // (round again from the other end)
                        card.child_focus(dir);
                    }
                    return glib::Propagation::Stop;
                }
                glib::Propagation::Proceed
            });
        }
        app.window.add_controller(guard.clone());
        overlay.add_overlay(&scrim);
        overlay.add_overlay(&card);
        Sheet { overlay, scrim, card, window: app.window.clone(), guard, refocus }
    }

    pub(super) fn set_tone(&self, tone: &str) {
        for t in ["danger", "caution", "info"] {
            self.card.remove_css_class(t);
        }
        self.card.add_css_class(tone);
    }

    /// Out of the way while the eyedropper waits for a click on the canvas, and back.
    pub(super) fn step_aside(&self, aside: bool) {
        self.scrim.set_child_visible(!aside);
        self.card.set_child_visible(!aside);
    }

    /// Take the card away; the one below (if any) is live again, with its keyboard back.
    pub(super) fn close(&self) {
        if self.card.parent().is_none() {
            return;
        }
        let was_top = top_card(&self.overlay).as_ref() == Some(self.card.upcast_ref());
        self.overlay.remove_overlay(&self.card);
        self.overlay.remove_overlay(&self.scrim);
        self.window.remove_controller(&self.guard);
        if !was_top {
            return; // (closed from under another card: the keyboard stays where it is)
        }
        if let Some(below) = top_card(&self.overlay) {
            below.set_can_focus(true);
        }
        let back = self.refocus.as_ref().and_then(|w| w.upgrade()).filter(|w| w.is_mapped() && w.is_sensitive() && w.is_focusable());
        match back {
            Some(w) => {
                w.grab_focus();
            }
            None => match top_card(&self.overlay) {
                Some(below) => {
                    below.child_focus(gtk::DirectionType::TabForward);
                }
                None => {
                    if let Some(canvas) = self.overlay.child() {
                        canvas.grab_focus();
                    }
                }
            },
        }
    }
}

pub(super) fn ask_card(app: &App, q: &Ask) -> AskCard {
    // A narrow column: badge, question, what is on the canvas, then the choices stacked.
    let card = ask_column();

    card.append(&ask_head(if q.danger { "!" } else { "⟳" }, q.title, q.detail));

    // What would be lost: a small table, symbol + what on the left, the value on the right.
    if q.facts {
        let (w, h) = app.canvas.canvas_size();
        let spent = app.spent_secs.get();
        let mut rows = vec![
            ("●", "Drawing", app.name.borrow().title().to_string(), true),
            ("▦", "Size", format!("{w} × {h} px"), false),
            ("≡", "Layers", app.canvas.layers().len().to_string(), false),
        ];
        if spent > 0 {
            rows.push(("◷", "Unsaved work", format_spent(spent), false));
        }
        let grid = gtk::Grid::builder().row_spacing(3).column_spacing(8).build();
        grid.add_css_class("ink-ask-facts");
        for (i, (g, what, value, unsaved)) in rows.into_iter().enumerate() {
            let g = gtk::Label::new(Some(g));
            g.add_css_class("ink-ask-fact-glyph");
            let what = gtk::Label::new(Some(what));
            what.add_css_class("ink-ask-fact-what");
            what.set_xalign(0.0);
            let v = gtk::Label::new(Some(&value));
            v.add_css_class("ink-ask-fact");
            v.set_xalign(1.0);
            v.set_hexpand(true);
            v.set_ellipsize(gtk::pango::EllipsizeMode::Middle);
            v.set_max_width_chars(22);
            if unsaved {
                g.add_css_class("unsaved");
                v.add_css_class("unsaved");
                v.set_tooltip_text(Some("Unsaved changes"));
            }
            let row = i as i32;
            grid.attach(&g, 0, row, 1, 1);
            grid.attach(&what, 1, row, 1, 1);
            grid.attach(&v, 2, row, 1, 1);
        }
        card.append(&grid);
    }

    // Choices in one row: the one that throws work away apart on the left, then save and the
    // safe one (focused) on the right. Short labels; the keys are shown on the buttons.
    let go = ask_button(&format!("{} {}", q.go.0, q.go.1), None);
    go.add_css_class("ink-ask-go");
    let keep = ask_button(&format!("↩ {}", q.keep), Some("Esc"));
    let save = q.save.then(|| {
        let b = ask_button("↓ Save", Some("Ctrl+S"));
        b.set_tooltip_text(Some("Save first, then go on"));
        b.add_css_class("ink-ask-save");
        b
    });
    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    buttons.set_margin_top(2);
    buttons.append(&go);
    let gap = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    gap.set_hexpand(true);
    gap.set_size_request(10, -1);
    buttons.append(&gap);
    if let Some(s) = &save {
        buttons.append(s);
    }
    buttons.append(&keep);
    card.append(&buttons);

    AskCard { card, keep, save, go }
}

/// Shows the card for `q` in the window (on top of any card already up); `answer` is called
/// once, with what was chosen.
pub(super) fn show_ask(app: &App, q: &Ask, answer: impl Fn(Answer) + 'static) {
    let AskCard { card, keep, save, go } = ask_card(app, q);
    let sheet = Rc::new(Sheet::open(app, if q.danger { "danger" } else { "caution" }, &card));
    let choose = {
        let sheet = sheet.clone();
        let answered = Cell::new(false);
        Rc::new(move |a: Answer| {
            if answered.replace(true) {
                return;
            }
            sheet.close();
            answer(a);
        })
    };
    for (b, a) in [(Some(&keep), Answer::Keep), (save.as_ref(), Answer::Save), (Some(&go), Answer::Go)] {
        if let Some(b) = b {
            let choose = choose.clone();
            b.connect_clicked(move |_| choose(a));
        }
    }
    let keys = gtk::EventControllerKey::new();
    keys.set_propagation_phase(gtk::PropagationPhase::Capture);
    let offers_save = q.save;
    keys.connect_key_pressed(move |_, key, _, mods| {
        if key == gdk::Key::Escape {
            choose(Answer::Keep);
            glib::Propagation::Stop
        } else if offers_save && mods.contains(gdk::ModifierType::CONTROL_MASK) && matches!(key, gdk::Key::s | gdk::Key::S) {
            choose(Answer::Save);
            glib::Propagation::Stop
        } else {
            glib::Propagation::Proceed
        }
    });
    sheet.card.add_controller(keys);
    keep.grab_focus();
}
