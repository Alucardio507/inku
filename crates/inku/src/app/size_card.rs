//! The size card, inside the window: pick a new canvas's width, height and paper colour (with
//! the window's colour wheel and its eyedropper) (Ctrl+Shift+N, Settings), with the
//! ratio, megapixels and a picture of the shape shown as you type, ratio presets around 4
//! megapixels, and halve/double/swap.

use super::*;

pub(super) fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// The ratio chips: each one's landscape size (portrait when the size is taller than wide), all
/// near 4 megapixels so a chip changes the shape, not how much there is to fill.
pub(super) const RATIO_PRESETS: [((i32, i32), (i32, i32)); 7] = [
    ((1, 1), (2048, 2048)),
    ((5, 4), (2240, 1792)),
    ((4, 3), (2304, 1728)),
    ((3, 2), (2400, 1600)),
    ((16, 10), (2560, 1600)),
    ((16, 9), (2560, 1440)),
    ((21, 9), (3360, 1440)),
];

/// The size a chip gives: its preset, turned upright when the current size is portrait.
pub(super) fn preset_size(preset: (i32, i32), (w, h): (i32, i32)) -> (i32, i32) {
    if h > w { (preset.1, preset.0) } else { preset }
}

/// Whether `w × h` is the shape `a:b`, either way up.
pub(super) fn is_ratio((a, b): (i32, i32), w: i32, h: i32) -> bool {
    a as i64 * h as i64 == b as i64 * w as i64 || a as i64 * w as i64 == b as i64 * h as i64
}

/// `w × h` scaled by `f`, the shape kept even at the size limit (and at 1 px).
pub(super) fn scaled((w, h): (i32, i32), f: f64) -> (i32, i32) {
    let max = io::MAX_DIM as f64;
    let f = f.min(max / w.max(h).max(1) as f64);
    let s = |v: i32| (v as f64 * f).round().clamp(1.0, max) as i32;
    (s(w), s(h))
}

/// A small picture of the canvas's shape in its paper colour, easing from one shape to the
/// next; a button (clicked: the colour wheel, for the paper). Returns it, what sets the shape (width,
/// height) and the area (redrawn when the paper changes).
fn shape_preview(paper: Rc<Cell<(u8, u8, u8)>>) -> (gtk::Button, Rc<dyn Fn(i32, i32)>, gtk::DrawingArea) {
    let area = gtk::DrawingArea::new();
    crate::theme::redraw_with(&area);
    area.set_content_width(104);
    area.set_content_height(80);
    area.set_valign(gtk::Align::Center);
    // The aspect as ln(w/h): portrait and landscape ease alike.
    let shown = Rc::new(Cell::new(0.0_f64));
    let target = Rc::new(Cell::new(0.0_f64));
    {
        let shown = shown.clone();
        area.set_draw_func(move |_, cr, w, h| {
            let a = shown.get().exp();
            let (bw, bh) = (w as f64 - 6.0, h as f64 - 6.0);
            let (rw, rh) = if a >= bw / bh { (bw, bw / a) } else { (bh * a, bh) };
            let (x, y) = ((w as f64 - rw) / 2.0, (h as f64 - rh) / 2.0);
            let r = 3.0_f64.min(rw / 4.0).min(rh / 4.0);
            let pi = std::f64::consts::PI;
            cr.new_sub_path();
            cr.arc(x + rw - r, y + r, r, -pi / 2.0, 0.0);
            cr.arc(x + rw - r, y + rh - r, r, 0.0, pi / 2.0);
            cr.arc(x + r, y + rh - r, r, pi / 2.0, pi);
            cr.arc(x + r, y + r, r, pi, 1.5 * pi);
            cr.close_path();
            let paper = paper.get();
            cr.set_source_rgb(paper.0 as f64 / 255.0, paper.1 as f64 / 255.0, paper.2 as f64 / 255.0);
            let _ = cr.fill_preserve();
            crate::theme::set_source(cr, crate::theme::now().text, 0.22);
            cr.set_line_width(1.0);
            let _ = cr.stroke();
        });
    }
    let ticking = Rc::new(Cell::new(false));
    let set: Rc<dyn Fn(i32, i32)> = {
        let area = area.clone();
        Rc::new(move |w, h| {
            target.set((w.max(1) as f64 / h.max(1) as f64).ln());
            if !area.is_mapped() {
                shown.set(target.get()); // (the first shape: no easing in)
                area.queue_draw();
                return;
            }
            if ticking.replace(true) {
                return;
            }
            let (shown, target, ticking) = (shown.clone(), target.clone(), ticking.clone());
            let last = Cell::new(None::<i64>);
            area.add_tick_callback(move |a, clock| {
                let now = inku_ui::pacing::frame_time(clock);
                let dt = last.replace(Some(now)).map_or(1.0 / 60.0, |l| (now - l) as f64 / 1e6);
                let d = target.get() - shown.get();
                let done = d.abs() < 1e-3;
                shown.set(if done { target.get() } else { shown.get() + d * (dt * 16.0).min(1.0) });
                a.queue_draw();
                if done {
                    ticking.set(false);
                    glib::ControlFlow::Break
                } else {
                    glib::ControlFlow::Continue
                }
            });
        })
    };
    let button = gtk::Button::new();
    button.set_child(Some(&area));
    button.add_css_class("ink-size-paper");
    button.set_focusable(false);
    button.set_cursor_from_name(Some("pointer"));
    button.set_tooltip_text(Some("Paper colour: click to change it"));
    button.set_valign(gtk::Align::Center);
    (button, set, area)
}

/// What a size field shows right now, even if the number was typed and not confirmed yet.
pub(super) fn typed(sb: &gtk::SpinButton) -> i32 {
    calc::eval_from(&sb.text(), sb.value())
        .map(|v| v.round())
        .filter(|v| *v >= 1.0)
        .map_or_else(|| sb.value_as_int(), |v| v.min(io::MAX_DIM as f64) as i32)
}

pub(super) fn ratio_text(w: i32, h: i32) -> String {
    // A preset's shape is said as its chip says it (21:9, not 7:3).
    let (a, b) = match RATIO_PRESETS.iter().find(|(r, _)| is_ratio(*r, w, h)) {
        Some(&((a, b), _)) if h > w && a != b => (b, a),
        Some(&(r, _)) => r,
        None => (w / gcd(w, h), h / gcd(w, h)),
    };
    let mp = w as f64 * h as f64 / 1e6;
    format!("Ratio {a}:{b} ({:.2}) · {mp:.1} megapixels", w as f64 / h.max(1) as f64)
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
        // (Not `busy` while it is open: no file action runs yet, the card blocks the keys behind
        // it, and a card stacked on it, Quit, can then offer Save.)
        app.file_status.begin(FileAction::New, "New canvas", "Choose the size in the card…");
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
    let sign = Icon::new(icon::WARNING);
    let said = gtk::Label::builder().xalign(0.0).wrap(true).max_width_chars(40).build();
    let message = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    message.append(&sign);
    message.append(&said);
    message.add_css_class("ink-new-message");
    message.set_visible(false);

    // Ratio chips (the one matching the current shape lit), swap, halve and double.
    let chip = |label: &str, tip: &str| {
        let b = gtk::Button::with_label(label);
        b.add_css_class("ink-size-chip");
        b.set_focusable(false);
        b.set_tooltip_text(Some(tip));
        b
    };
    let ratio_chips: Vec<(gtk::Button, (i32, i32), (i32, i32))> = RATIO_PRESETS
        .iter()
        .map(|&((a, b), size)| {
            let tip = format!("{} × {} px (or {} × {} upright)", size.0, size.1, size.1, size.0);
            (chip(&format!("{a}:{b}"), &tip), (a, b), size)
        })
        .collect();
    let (swap, _) = icon::button(icon::SWAP, "Swap");
    swap.set_tooltip_text(Some("Swap width and height (portrait ↔ landscape)"));
    swap.add_css_class("ink-size-chip");
    let halve = chip("÷2", "Half the width and height");
    halve.add_css_class("ink-size-side");
    let double = chip("×2", "Twice the width and height");
    double.add_css_class("ink-size-side");
    swap.add_css_class("ink-size-side");

    let cancel = ask_button(icon::BACK, "Cancel", Some("Esc"));
    let ok = if new { ask_button(icon::PLUS, "Create", Some("Enter")) } else { ask_button(icon::CHECK, "Set default", Some("Enter")) };
    ok.add_css_class("ink-ask-save");

    // The new canvas's paper colour (the one set in Settings to start with).
    let paper = Rc::new(Cell::new(settings::paper_colour()));
    let (preview, set_preview, preview_area) = shape_preview(paper.clone());

    let validate = {
        let (w, h, ratio, message, ok) = (w.clone(), h.clone(), ratio.clone(), message.clone(), ok.clone());
        let set_preview = set_preview.clone();
        let chips: Vec<(gtk::Button, (i32, i32))> = ratio_chips.iter().map(|(b, r, _)| (b.clone(), *r)).collect();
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
                sign.set_shape(icon::WARNING);
                said.set_text(&errors.join("\n"));
                message.add_css_class("error");
            } else if !warnings.is_empty() {
                sign.set_shape(icon::INFO);
                said.set_text(&warnings.join("\n"));
                message.add_css_class("warning");
            }
            message.set_visible(!errors.is_empty() || !warnings.is_empty());
            ok.set_sensitive(errors.is_empty());
            ok.set_tooltip_text(if errors.is_empty() { None } else { Some("Fix the size first") });
            let (tw, th) = (typed(&w), typed(&h));
            ratio.set_text(&ratio_text(tw, th));
            set_preview(tw, th);
            for (b, r) in &chips {
                if is_ratio(*r, tw, th) {
                    b.add_css_class("current");
                } else {
                    b.remove_css_class("current");
                }
            }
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

    // The chips and buttons set both fields at once (no echo through Keep proportions, whose
    // ratio becomes the new shape).
    let set_both: Rc<dyn Fn((i32, i32))> = {
        let (w, h, kept, moving) = (w.clone(), h.clone(), kept.clone(), moving.clone());
        Rc::new(move |(nw, nh)| {
            moving.set(true);
            w.set_value(nw as f64);
            h.set_value(nh as f64);
            moving.set(false);
            kept.set(nw as f64 / nh.max(1) as f64);
        })
    };
    let current = {
        let (w, h) = (w.clone(), h.clone());
        move || (typed(&w), typed(&h))
    };
    for (b, _, size) in &ratio_chips {
        let (set_both, current, size) = (set_both.clone(), current.clone(), *size);
        b.connect_clicked(move |_| set_both(preset_size(size, current())));
    }
    for (b, f) in [(&halve, 0.5), (&double, 2.0)] {
        let (set_both, current) = (set_both.clone(), current.clone());
        b.connect_clicked(move |_| set_both(scaled(current(), f)));
    }
    {
        let (set_both, current) = (set_both.clone(), current.clone());
        swap.connect_clicked(move |_| {
            let (cw, ch) = current();
            set_both((ch, cw));
        });
    }
    // The presets in two rows of four, each as wide as the others.
    let presets = gtk::Grid::builder().row_spacing(4).column_spacing(4).column_homogeneous(true).build();
    for (i, (b, _, _)) in ratio_chips.iter().enumerate() {
        presets.attach(b, (i % 4) as i32, (i / 4) as i32, 1, 1);
    }

    let head = if new {
        ask_head(icon::PLUS, "New canvas", &format!("Up to {0} × {0} px. Fields take math: 1024*2, 4096/2, or *2 to double.", io::MAX_DIM))
    } else {
        ask_head(
            icon::SIZE,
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
    // Columns: name, field, unit, and beside the fields what acts on both numbers (×2 and ÷2
    // on the width's row, swap on the height's); under them the shape's picture, beside the
    // presets and what the size comes to.
    let grid = gtk::Grid::builder().row_spacing(8).column_spacing(10).build();
    let side = gtk::Grid::builder().row_spacing(8).column_spacing(4).column_homogeneous(true).build();
    side.attach(&halve, 0, 0, 1, 1);
    side.attach(&double, 1, 0, 1, 1);
    side.attach(&swap, 0, 1, 2, 1);
    grid.attach(&name("Width"), 0, 0, 1, 1);
    grid.attach(&w, 1, 0, 1, 1);
    grid.attach(&unit(), 2, 0, 1, 1);
    grid.attach(&name("Height"), 0, 1, 1, 1);
    grid.attach(&h, 1, 1, 1, 1);
    grid.attach(&unit(), 2, 1, 1, 1);
    grid.attach(&side, 3, 0, 1, 2);
    grid.attach(&name("Ratio"), 0, 2, 1, 1);
    grid.attach(&presets, 1, 2, 2, 1);
    grid.attach(&ratio, 1, 3, 2, 1);
    grid.attach(&preview, 3, 2, 1, 2);
    // Making a canvas of a size can also make it the size every new canvas gets.
    let remember = gtk::CheckButton::with_label("Use for every new canvas");
    remember.set_tooltip_text(Some("Ctrl+N and the canvas at start get this size too (also in Settings)"));
    let options = gtk::Box::new(gtk::Orientation::Horizontal, 18);
    options.set_margin_top(2);
    options.append(&lock);
    if new {
        options.append(&remember);
    }
    grid.attach(&options, 1, 4, 3, 1);

    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    buttons.set_margin_top(2);
    buttons.append(&cancel);
    let gap = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    gap.set_hexpand(true);
    buttons.append(&gap);
    buttons.append(&ok);

    let size_page = ask_column();
    size_page.add_css_class("ink-new-canvas");
    size_page.set_size_request(440, -1); // wider than the other cards: room for the side column
    size_page.set_spacing(16);
    size_page.append(&head);
    size_page.append(&grid);
    size_page.append(&message);
    size_page.append(&buttons);

    // Unsaved changes are asked about on a second page of this same card (it slides over):
    // Back returns to the size, as it was typed.
    let stack = gtk::Stack::builder()
        .transition_type(gtk::StackTransitionType::SlideLeftRight)
        .transition_duration(180)
        .hhomogeneous(false)
        .vhomogeneous(false)
        .interpolate_size(true)
        .build();
    stack.add_named(&size_page, Some("size"));

    let sheet = Rc::new(Sheet::open(&app, "info", &stack));
    validate();

    // The paper colour: the window's own wheel, beside the card, on a colour of the card's.
    // While its eyedropper waits for a click on the canvas, the card steps aside.
    let paper_target = {
        let (paper, area) = (paper.clone(), preview_area.clone());
        let pick = {
            let (a, b) = (sheet.clone(), sheet.clone());
            crate::color::PickHooks { start: Rc::new(move || a.step_aside(true)), end: Rc::new(move || b.step_aside(false)) }
        };
        let get = {
            let paper = paper.clone();
            move || paper.get()
        };
        crate::color::Target::new(
            get,
            move |c| {
                paper.set(c);
                area.queue_draw();
            },
            Some(pick),
        )
    };
    let paper_id = paper_target.id();
    {
        let sheet = sheet.clone();
        preview.connect_clicked(move |preview| {
            let Some(wheel) = crate::color::shared() else { return };
            if wheel.editing(paper_id) {
                wheel.close();
            } else {
                let card: gtk::Widget = sheet.card.clone().upcast();
                wheel.open_for(preview, gtk::PositionType::Right, paper_target.clone(), Some(card));
            }
        });
    }

    // Closing the card (Cancel, Esc, or making the canvas): the wheel goes with it.
    let accepted = Rc::new(Cell::new(false));
    let close: Rc<dyn Fn()> = {
        let (app, accepted, sheet) = (app.clone(), accepted.clone(), sheet.clone());
        Rc::new(move || {
            if let Some(wheel) = crate::color::shared().filter(|w| w.editing(paper_id)) {
                wheel.close();
            }
            sheet.close();
            if new && !accepted.get() {
                app.file_status.finish(Outcome::Cancelled("New canvas cancelled".into(), "The drawing on the canvas is unchanged.".into()));
            }
        })
    };
    {
        let close = close.clone();
        cancel.connect_clicked(move |_| close());
    }
    // Make the canvas (the card closes first).
    let create: Rc<dyn Fn((i32, i32), Option<Answer>)> = {
        let (close, app, accepted, remember, paper) = (close.clone(), app.clone(), accepted.clone(), remember.clone(), paper.clone());
        Rc::new(move |size, answer| {
            accepted.set(true);
            if remember.is_active() {
                settings::set_canvas_size(size);
                settings::set_paper_colour(paper.get());
                app.dock.sync_settings();
            }
            close();
            glib::spawn_future_local(new_file(app.clone(), Some(size), Some(paper.get()), answer));
        })
    };
    let show_size: Rc<dyn Fn()> = {
        let (sheet, stack, ok) = (sheet.clone(), stack.clone(), ok.clone());
        Rc::new(move || {
            stack.set_visible_child_name("size");
            sheet.set_tone("info");
            ok.grab_focus();
        })
    };
    // The Save button of the unsaved-changes page while it is shown (for Ctrl+S).
    let page_save: Rc<RefCell<Option<gtk::Button>>> = Rc::default();
    {
        let (close, sheet, app, w, h, stack, paper) = (close.clone(), sheet.clone(), app.clone(), w.clone(), h.clone(), stack.clone(), paper.clone());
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
                settings::set_paper_colour(paper.get());
                app.dock.sync_settings();
                close();
                return;
            }
            if !app.canvas.is_dirty() {
                create(size, None);
                return;
            }
            if let Some(wheel) = crate::color::shared().filter(|w| w.editing(paper_id)) {
                wheel.close();
            }
            app.file_status.waiting("The drawing has unsaved changes — waiting for your answer…");
            let detail = format!("A blank {} × {} px canvas replaces the drawing, and its unsaved changes are lost.", size.0, size.1);
            let q = Ask {
                danger: true,
                title: "Discard unsaved changes?",
                detail: &detail,
                keep: "Back",
                go: (icon::CLOSE, "Discard"),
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
            sheet.set_tone("danger");
            keep.grab_focus();
        });
    }
    {
        // Size page: Esc = Cancel; Enter in a size field = Create (a focused button keeps its
        // own Enter). Unsaved-changes page: Esc = Back, Ctrl+S = Save first.
        let (ok, stack, close, window) = (ok.clone(), stack.clone(), close.clone(), app.window.clone());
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
                    close();
                    glib::Propagation::Stop
                }
                gdk::Key::Return | gdk::Key::KP_Enter => {
                    let focus = gtk::prelude::GtkWindowExt::focus(&window);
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
        sheet.card.add_controller(keys);
    }
    w.grab_focus();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_their_ratio_near_four_megapixels() {
        for ((a, b), (w, h)) in RATIO_PRESETS {
            assert!(is_ratio((a, b), w, h), "{a}:{b} is {w}×{h}");
            let mp = w as f64 * h as f64 / 1e6;
            assert!((3.5..5.0).contains(&mp), "{a}:{b} is {mp:.1} MP");
        }
        assert_eq!(RATIO_PRESETS[0].1, (2048, 2048));
        assert!(ratio_text(3360, 1440).starts_with("Ratio 21:9 "));
        assert!(ratio_text(1440, 3360).starts_with("Ratio 9:21 "));
        assert!(ratio_text(1000, 300).starts_with("Ratio 10:3 "));
    }

    #[test]
    fn chips_keep_the_orientation_and_scaling_keeps_the_shape() {
        assert_eq!(preset_size((2560, 1440), (1000, 3000)), (1440, 2560));
        assert_eq!(preset_size((2560, 1440), (3000, 1000)), (2560, 1440));
        assert_eq!(scaled((2048, 1536), 0.5), (1024, 768));
        assert_eq!(scaled((1, 1), 0.5), (1, 1));
        let max = io::MAX_DIM as i32;
        assert_eq!(scaled((max * 3 / 4, max / 2), 2.0), (max, max * 2 / 3 + 1)); // (10922.67 rounds up)
    }
}
