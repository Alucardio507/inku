//! The cards that ask before anything is lost (replace a file, discard changes): a small
//! window with a badge, a question, the facts and keyboard-labelled answers.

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

pub(super) const ASK_CSS: &str = "
window.ink-ask, window.ink-ask.background {
    background-color: #1c1c1f;
    color: #ececef;
    border-radius: 12px;
}
window.ink-ask.csd {
    box-shadow: 0 6px 22px alpha(black, 0.45), 0 0 0 1px alpha(white, 0.07);
}
window.ink-ask label { color: #ececef; }
window.ink-ask.info .ink-ask-badge { background-color: alpha(white, 0.07); color: alpha(#ececef, 0.8); }
window.ink-ask spinbutton {
    background-color: alpha(white, 0.06); border: 1px solid alpha(white, 0.10); border-radius: 9px;
    box-shadow: none; color: #ececef; outline: none;
}
window.ink-ask spinbutton:focus-within { border-color: alpha(white, 0.28); }
window.ink-ask spinbutton text { color: #ececef; font-feature-settings: \"tnum\"; }
window.ink-ask spinbutton > button {
    min-height: 0; min-width: 0; padding: 0 9px; border: 0; border-radius: 0;
    background: none; color: alpha(#ececef, 0.7);
}
window.ink-ask spinbutton > button:hover { background-color: alpha(white, 0.08); color: #ffffff; }
window.ink-ask check {
    background-image: none; background-color: alpha(white, 0.08); border: 1px solid alpha(white, 0.2);
    border-radius: 5px; box-shadow: none; color: #14161a;
}
window.ink-ask check:checked { background-color: #4c9aff; border-color: #4c9aff; }
window.ink-ask checkbutton label { color: alpha(#ececef, 0.85); font-size: 12px; }
window.ink-ask .ink-ask-badge {
    min-width: 28px; min-height: 28px; border-radius: 99px;
    font-size: 14px; font-weight: 700;
}
window.ink-ask.danger .ink-ask-badge { background-color: alpha(#ff6575, 0.12); color: #ff8a95; }
window.ink-ask.caution .ink-ask-badge { background-color: alpha(#f2c46d, 0.12); color: #f2c46d; }
window.ink-ask .ink-ask-title { font-size: 14px; font-weight: 600; }
window.ink-ask .ink-ask-detail { font-size: 12px; color: alpha(#ececef, 0.68); }
window.ink-ask .ink-ask-facts { background-color: alpha(white, 0.035); border-radius: 8px; padding: 8px 10px; }
window.ink-ask .ink-ask-facts label { font-size: 11.5px; font-feature-settings: \"tnum\"; }
window.ink-ask .ink-ask-facts .ink-ask-fact-glyph { color: alpha(#ececef, 0.4); }
window.ink-ask .ink-ask-facts .ink-ask-fact-what { color: alpha(#ececef, 0.55); }
window.ink-ask .ink-ask-facts .ink-ask-fact { color: alpha(#ececef, 0.9); }
window.ink-ask .ink-ask-facts .unsaved { color: #ff8a95; }
window.ink-ask button {
    min-height: 30px; padding: 0 11px; border-radius: 8px; border: 0;
    background-image: none; background-color: alpha(white, 0.07); box-shadow: none; color: #ececef;
}
window.ink-ask button label { color: inherit; }
window.ink-ask button:hover { background-color: alpha(white, 0.13); }
window.ink-ask button:focus-visible { outline: 2px solid alpha(#4c9aff, 0.8); outline-offset: 1px; }
window.ink-ask .ink-ask-key {
    font-size: 10px; padding: 0 4px; border-radius: 4px; margin-left: 2px;
    border: 1px solid alpha(currentColor, 0.25); opacity: 0.6;
}
window.ink-ask button.ink-ask-save { background-color: #4c9aff; color: #14161a; font-weight: 600; }
window.ink-ask button.ink-ask-save:hover { background-color: #a5c5fa; }
window.ink-ask.danger button.ink-ask-go { color: #ff8a95; background-color: alpha(white, 0.05); }
window.ink-ask.danger button.ink-ask-go:hover { background-color: alpha(#ff6575, 0.18); }
window.ink-ask.caution button.ink-ask-go { color: #f2c46d; background-color: alpha(white, 0.05); }
window.ink-ask.caution button.ink-ask-go:hover { background-color: alpha(#f2c46d, 0.18); }
";

/// A question card's content and its buttons: the body of `App::ask`'s window, and the
/// second page of the New canvas dialog.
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

/// A card window: a real (client-side decorated) window with an empty title bar, so GTK draws
/// the rounded corners and the shadow itself. `tone`: "danger", "caution" or "info".
pub(super) fn ask_window(app: &App, title: &str, tone: &str, child: &impl IsA<gtk::Widget>) -> gtk::Window {
    let win = gtk::Window::builder()
        .title(title)
        .transient_for(&app.window)
        .modal(true)
        .resizable(false)
        .child(child)
        .build();
    win.set_titlebar(Some(&gtk::Box::new(gtk::Orientation::Horizontal, 0))); // no title bar, keep CSD
    win.add_css_class("ink-ask");
    win.add_css_class(tone);
    win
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

/// Builds (not shows) the card for `q`; `answer` is called once, with what was chosen.
pub(super) fn build_ask(app: &App, q: &Ask, answer: impl Fn(Answer) + 'static) -> gtk::Window {
    let answer = Rc::new(answer);
    let AskCard { card, keep, save, go } = ask_card(app, q);
    let win = ask_window(app, q.title, if q.danger { "danger" } else { "caution" }, &card);
    win.set_default_widget(Some(&keep));
    gtk::prelude::GtkWindowExt::set_focus(&win, Some(&keep));

    let choose = {
        let (win, answer) = (win.clone(), answer.clone());
        move |a: Answer| {
            answer(a);
            win.close();
        }
    };
    {
        let answer = answer.clone();
        win.connect_close_request(move |_| {
            answer(Answer::Keep); // ignored if a button already answered
            glib::Propagation::Proceed
        });
    }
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
    win.add_controller(keys);
    win
}
