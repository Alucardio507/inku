//! The size card: pick a new canvas's width and height (Ctrl+Shift+N, Settings), with the
//! ratio and memory shown as you type.

use super::*;

pub(super) fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// What a size field shows right now, even if the number was typed and not confirmed yet.
pub(super) fn typed(sb: &gtk::SpinButton) -> i32 {
    calc::eval_from(&sb.text(), sb.value())
        .map(|v| v.round())
        .filter(|v| *v >= 1.0)
        .map_or_else(|| sb.value_as_int(), |v| v.min(io::MAX_DIM as f64) as i32)
}

pub(super) fn ratio_text(w: i32, h: i32) -> String {
    let g = gcd(w, h);
    let mp = w as f64 * h as f64 / 1e6;
    format!("Ratio {}:{} ({:.2}) · {mp:.1} megapixels", w / g, h / g, w as f64 / h.max(1) as f64)
}

/// What is wrong with a size field, if anything: an error blocks Create, a warning only says
/// what will happen to the number.
pub(super) enum SizeCheck {
    Fine,
    Warning(String),
    Error(String),
}

pub(super) fn check_size(what: &str, sb: &gtk::SpinButton) -> SizeCheck {
    let text = sb.text();
    let text = text.trim();
    if text.is_empty() {
        return SizeCheck::Error(format!("{what} is empty"));
    }
    match calc::eval_from(text, sb.value()) {
        None => SizeCheck::Error(format!("{what}: “{text}” is not a number or a sum (1024*2 works)")),
        Some(v) if !v.is_finite() => SizeCheck::Error(format!("{what}: “{text}” does not come to a number")),
        Some(v) if v.round() < 1.0 => SizeCheck::Error(format!("{what} must be at least 1 px")),
        Some(v) if v.round() > io::MAX_DIM as f64 => {
            SizeCheck::Warning(format!("{what} {:.0} px is over the limit; it will be {} px", v.round(), io::MAX_DIM))
        }
        Some(_) => SizeCheck::Fine,
    }
}

/// What the size card is for: a new canvas now (Ctrl+Shift+N), or the size new canvases get
/// (Settings > New canvas size). The same card either way.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum SizeCard {
    New,
    Default,
}

/// Ctrl+Shift+N: ask for the canvas size (width, height, the ratio shown for information).
pub(super) fn new_sized(app: Rc<App>) {
    size_card(app, SizeCard::New);
}

/// The size card. `SizeCard::New` makes the canvas (asking first about unsaved changes, on a
/// second page); `SizeCard::Default` only stores the size for new canvases.
pub(super) fn size_card(app: Rc<App>, purpose: SizeCard) {
    let new = purpose == SizeCard::New;
    if new {
        if app.busy.get() {
            app.file_status.blocked(FileAction::New);
            return;
        }
        if app.canvas.is_drawing() {
            app.canvas.notice("Finish the current stroke before creating a new canvas");
            return;
        }
        app.busy.set(true);
        app.file_status.begin(FileAction::New, "New canvas", "Choose the size in the dialog…");
    }
    let (dw, dh) = settings::canvas_size();

    let spin = |v: i32| {
        let adj = gtk::Adjustment::new(v as f64, 1.0, io::MAX_DIM as f64, 1.0, 64.0, 0.0);
        let s = gtk::SpinButton::new(Some(&adj), 1.0, 0);
        // Not `numeric`: the field takes math (1024*2, 4096/2, *2 = double what is there).
        s.set_numeric(false);
        s.connect_input(|sb| {
            let v = calc::eval_from(&sb.text(), sb.value()).map(|v| v.round().clamp(1.0, io::MAX_DIM as f64));
            Some(v.ok_or(()))
        });
        s.set_tooltip_text(Some("Math works here: 1024*2, 4096/2, or *2 to double what is there"));
        s.set_width_chars(8);
        s.set_hexpand(true);
        crate::no_wheel::ignore_wheel(&s);
        s
    };
    let (w, h) = (spin(dw), spin(dh));
    let ratio = gtk::Label::new(Some(&ratio_text(dw, dh)));
    ratio.set_xalign(0.0);
    ratio.add_css_class("ink-new-info");

    // Problems with what is typed, said under the fields as it is typed.
    let message = gtk::Label::new(None);
    message.set_xalign(0.0);
    message.set_wrap(true);
    message.set_max_width_chars(40);
    message.add_css_class("ink-new-message");
    message.set_visible(false);

    let cancel = ask_button("↩ Cancel", Some("Esc"));
    let ok = ask_button(if new { "+ Create" } else { "✓ Set default" }, Some("Enter"));
    ok.add_css_class("ink-ask-save");

    let validate = {
        let (w, h, ratio, message, ok) = (w.clone(), h.clone(), ratio.clone(), message.clone(), ok.clone());
        move || {
            let checks = [(check_size("Width", &w), &w), (check_size("Height", &h), &h)];
            let mut errors = Vec::new();
            let mut warnings = Vec::new();
            for (check, sb) in &checks {
                sb.remove_css_class("error");
                sb.remove_css_class("warning");
                match check {
                    SizeCheck::Fine => {}
                    SizeCheck::Warning(m) => {
                        sb.add_css_class("warning");
                        warnings.push(m.clone());
                    }
                    SizeCheck::Error(m) => {
                        sb.add_css_class("error");
                        errors.push(m.clone());
                    }
                }
            }
            message.remove_css_class("error");
            message.remove_css_class("warning");
            if !errors.is_empty() {
                message.set_text(&format!("⚠  {}", errors.join("\n⚠  ")));
                message.add_css_class("error");
            } else if !warnings.is_empty() {
                message.set_text(&format!("ⓘ  {}", warnings.join("\nⓘ  ")));
                message.add_css_class("warning");
            }
            message.set_visible(!errors.is_empty() || !warnings.is_empty());
            ok.set_sensitive(errors.is_empty());
            ok.set_tooltip_text(if errors.is_empty() { None } else { Some("Fix the size first") });
            ratio.set_text(&ratio_text(typed(&w), typed(&h)));
        }
    };
    for sb in [&w, &h] {
        let validate = validate.clone();
        // `changed` fires on every keystroke (and on the +/- buttons); `value-changed` would
        // only fire once the typed number is confirmed.
        sb.connect_changed(move |_| validate());
    }

    // Keep proportions: editing one size moves the other so the ratio stays what it was when
    // the box was ticked. (A size counts once it is confirmed: Enter, Tab, or leaving the field.)
    let lock = gtk::CheckButton::with_label("Keep proportions");
    let kept = Rc::new(Cell::new(dw as f64 / dh as f64));
    let moving = Rc::new(Cell::new(false)); // one field is moving the other: no echo
    {
        let (w, h, kept) = (w.clone(), h.clone(), kept.clone());
        lock.connect_toggled(move |b| {
            if b.is_active() {
                kept.set(typed(&w) as f64 / typed(&h).max(1) as f64);
            }
        });
    }
    for (from, to, scale) in [(&w, &h, false), (&h, &w, true)] {
        let (lock, kept, moving, to) = (lock.clone(), kept.clone(), moving.clone(), to.clone());
        // On every keystroke (and +/- click), not only once the number is confirmed: the other
        // field follows as you type. A half-typed expression ("1024*") just waits.
        from.connect_changed(move |sb| {
            if !lock.is_active() || moving.get() {
                return;
            }
            let Some(v) = calc::eval_from(&sb.text(), sb.value()).filter(|v| v.is_finite() && *v >= 1.0) else { return };
            moving.set(true);
            let r = kept.get().max(1e-6);
            let other = if scale { v.min(io::MAX_DIM as f64) * r } else { v.min(io::MAX_DIM as f64) / r };
            to.set_value(other.round().clamp(1.0, io::MAX_DIM as f64));
            moving.set(false);
        });
    }

    let head = if new {
        ask_head("+", "New canvas", &format!("Up to {0} × {0} px. Fields take math: 1024*2, 4096/2, or *2 to double.", io::MAX_DIM))
    } else {
        ask_head(
            "⤢",
            "Default canvas size",
            &format!("New drawings (Ctrl+N, and at start) get this size. Up to {0} × {0} px; fields take math.", io::MAX_DIM),
        )
    };

    let name = |t: &str| {
        let l = gtk::Label::new(Some(t));
        l.set_xalign(1.0);
        l.set_valign(gtk::Align::Center);
        l
    };
    let unit = || {
        let l = gtk::Label::new(Some("px"));
        l.add_css_class("ink-new-info");
        l.set_valign(gtk::Align::Center);
        l
    };
    let grid = gtk::Grid::builder().row_spacing(8).column_spacing(10).build();
    grid.attach(&name("Width"), 0, 0, 1, 1);
    grid.attach(&w, 1, 0, 1, 1);
    grid.attach(&unit(), 2, 0, 1, 1);
    grid.attach(&name("Height"), 0, 1, 1, 1);
    grid.attach(&h, 1, 1, 1, 1);
    grid.attach(&unit(), 2, 1, 1, 1);
    grid.attach(&lock, 1, 2, 2, 1);
    // Making a canvas of a size can also make it the size every new canvas gets.
    let remember = gtk::CheckButton::with_label("Use for every new canvas");
    remember.set_tooltip_text(Some("Ctrl+N and the canvas at start get this size too (also in Settings)"));
    if new {
        grid.attach(&remember, 1, 3, 2, 1);
    }

    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    buttons.set_margin_top(2);
    buttons.append(&cancel);
    let gap = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    gap.set_hexpand(true);
    buttons.append(&gap);
    buttons.append(&ok);

    let size_page = ask_column();
    size_page.add_css_class("ink-new-canvas");
    size_page.append(&head);
    size_page.append(&grid);
    size_page.append(&ratio);
    size_page.append(&message);
    size_page.append(&buttons);

    // Unsaved changes are asked about on a second page of this same card (it slides over),
    // not in a second window: Back returns to the size, as it was typed.
    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::SlideLeftRight)
        .transition_duration(180)
        .hhomogeneous(false)
        .vhomogeneous(false)
        .interpolate_size(true)
        .build();
    stack.add_named(&size_page, Some("size"));

    let win = ask_window(&app, if new { "New canvas" } else { "Default canvas size" }, "info", &stack);
    win.set_default_widget(Some(&ok));
    validate();

    let accepted = Rc::new(Cell::new(false));
    {
        let (app, accepted) = (app.clone(), accepted.clone());
        win.connect_close_request(move |_| {
            if !new {
                return glib::Propagation::Proceed;
            }
            app.busy.set(false);
            if !accepted.get() {
                app.file_status.finish(Outcome::Cancelled("New canvas cancelled".into(), "The drawing on the canvas is unchanged.".into()));
            }
            glib::Propagation::Proceed
        });
    }
    {
        let win = win.clone();
        cancel.connect_clicked(move |_| win.close());
    }
    // Make the canvas (the window closes first: it holds `busy`).
    let create: Rc<dyn Fn((i32, i32), Option<Answer>)> = {
        let (win, app, accepted, remember) = (win.clone(), app.clone(), accepted.clone(), remember.clone());
        Rc::new(move |size, answer| {
            accepted.set(true);
            if remember.is_active() {
                settings::set_canvas_size(size);
                app.dock.sync_settings();
            }
            win.close();
            glib::spawn_future_local(new_file(app.clone(), Some(size), answer));
        })
    };
    let show_size: Rc<dyn Fn()> = {
        let (win, stack, ok) = (win.clone(), stack.clone(), ok.clone());
        Rc::new(move || {
            stack.set_visible_child_name("size");
            win.remove_css_class("danger");
            win.add_css_class("info");
            win.set_title(Some("New canvas"));
            win.set_default_widget(Some(&ok));
            gtk::prelude::GtkWindowExt::set_focus(&win, Some(&ok));
        })
    };
    // The Save button of the unsaved-changes page while it is shown (for Ctrl+S).
    let page_save: Rc<RefCell<Option<gtk::Button>>> = Rc::default();
    {
        let (win, app, w, h, stack) = (win.clone(), app.clone(), w.clone(), h.clone(), stack.clone());
        let (create, show_size, page_save) = (create.clone(), show_size.clone(), page_save.clone());
        ok.connect_clicked(move |ok| {
            if !ok.is_sensitive() {
                return; // (Enter in a field lands here too)
            }
            w.update(); // take a value that was typed but not confirmed yet
            h.update();
            let size = (w.value_as_int(), h.value_as_int());
            if !new {
                settings::set_canvas_size(size);
                app.dock.sync_settings();
                win.close();
                return;
            }
            if !app.canvas.is_dirty() {
                create(size, None);
                return;
            }
            app.file_status.waiting("The drawing has unsaved changes — waiting for your answer…");
            let detail = format!("A blank {} × {} px canvas replaces the drawing, and its unsaved changes are lost.", size.0, size.1);
            let q = Ask {
                danger: true,
                title: "Discard unsaved changes?",
                detail: &detail,
                keep: "Back",
                go: ("✕", "Discard"),
                save: true,
                facts: true,
            };
            let AskCard { card, keep, save, go } = ask_card(&app, &q);
            if let Some(old) = stack.child_by_name("discard") {
                stack.remove(&old);
            }
            stack.add_named(&card, Some("discard"));
            {
                let show_size = show_size.clone();
                keep.connect_clicked(move |_| show_size());
            }
            {
                let create = create.clone();
                go.connect_clicked(move |_| create(size, Some(Answer::Go)));
            }
            if let Some(save) = &save {
                let create = create.clone();
                save.connect_clicked(move |_| create(size, Some(Answer::Save)));
            }
            *page_save.borrow_mut() = save;
            stack.set_visible_child_name("discard");
            win.remove_css_class("info");
            win.add_css_class("danger");
            win.set_title(Some("Discard unsaved changes?"));
            win.set_default_widget(Some(&keep));
            gtk::prelude::GtkWindowExt::set_focus(&win, Some(&keep));
        });
    }
    {
        // Size page: Esc = Cancel; Enter in a size field = Create (a focused button keeps its
        // own Enter). Unsaved-changes page: Esc = Back, Ctrl+S = Save first.
        let (win2, ok, stack) = (win.clone(), ok.clone(), stack.clone());
        let keys = gtk::EventControllerKey::new();
        keys.set_propagation_phase(gtk::PropagationPhase::Capture);
        keys.connect_key_pressed(move |_, key, _, mods| {
            if stack.visible_child_name().as_deref() == Some("discard") {
                return match key {
                    gdk::Key::Escape => {
                        show_size();
                        glib::Propagation::Stop
                    }
                    gdk::Key::s | gdk::Key::S if mods.contains(gdk::ModifierType::CONTROL_MASK) => {
                        if let Some(b) = page_save.borrow().as_ref() {
                            b.emit_clicked();
                        }
                        glib::Propagation::Stop
                    }
                    _ => glib::Propagation::Proceed,
                };
            }
            match key {
                gdk::Key::Escape => {
                    win2.close();
                    glib::Propagation::Stop
                }
                gdk::Key::Return | gdk::Key::KP_Enter => {
                    let focus = gtk::prelude::GtkWindowExt::focus(&win2);
                    if focus.as_ref().is_some_and(|f| f.downcast_ref::<gtk::Button>().is_some()) {
                        return glib::Propagation::Proceed;
                    }
                    // Enter in a size field that holds maths (`1024*2`): run it and show the number it
                    // came to, and stay, so the result can be seen. Enter again (a plain number) = OK.
                    let mut field = None;
                    let mut at = focus;
                    while let Some(w) = at {
                        match w.downcast::<gtk::SpinButton>() {
                            Ok(sb) => {
                                field = Some(sb);
                                break;
                            }
                            Err(w) => at = w.parent(),
                        }
                    }
                    if let Some(sb) = field {
                        let typed = sb.text().to_string();
                        sb.update();
                        if sb.text().as_str() != typed {
                            sb.select_region(0, -1);
                            return glib::Propagation::Stop;
                        }
                    }
                    ok.emit_clicked();
                    glib::Propagation::Stop
                }
                _ => glib::Propagation::Proceed,
            }
        });
        win.add_controller(keys);
    }
    win.present();
}
