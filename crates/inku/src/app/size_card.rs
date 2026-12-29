//! The size card, inside the window: pick a new canvas's width, height and paper colour (with
//! the window's colour wheel and its eyedropper) (Ctrl+Shift+N, Settings), with a picture of
//! the shape, its ratio and megapixels shown as you type, common shapes to pick, and
//! halve/double/swap.

use super::*;

pub(super) fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// The shapes to pick, few enough that each looks unlike the next (upright when the size is).
pub(super) const SHAPES: [(i32, i32); 5] = [(1, 1), (4, 3), (3, 2), (16, 9), (21, 9)];

/// `w × h` made the shape `a:b` (a ≥ b), the same way up and its longer side kept.
pub(super) fn shaped((a, b): (i32, i32), (w, h): (i32, i32)) -> (i32, i32) {
    let long = w.max(h);
    let short = ((long as f64 * b as f64 / a as f64).round() as i32).max(1);
    if h > w { (short, long) } else { (long, short) }
}

/// `w × h` scaled by `f`, the shape kept even at the size limit (and at 1 px).
pub(super) fn scaled((w, h): (i32, i32), f: f64) -> (i32, i32) {
    let max = io::MAX_DIM as f64;
    let f = f.min(max / w.max(h).max(1) as f64);
    let s = |v: i32| (v as f64 * f).round().clamp(1.0, max) as i32;
    (s(w), s(h))
}

/// The outline of a sheet as wide as `aspect` times its height, as large as fits.
fn sheet_path(cr: &gtk::cairo::Context, w: i32, h: i32, aspect: f64, margin: f64) {
    let (bw, bh) = (w as f64 - 2.0 * margin, h as f64 - 2.0 * margin);
    let (rw, rh) = if aspect >= bw / bh { (bw, bw / aspect) } else { (bh * aspect, bh) };
    let (x, y) = ((w as f64 - rw) / 2.0, (h as f64 - rh) / 2.0);
    let r = 3.0_f64.min(rw / 4.0).min(rh / 4.0);
    let pi = std::f64::consts::PI;
    cr.new_sub_path();
    cr.arc(x + rw - r, y + r, r, -pi / 2.0, 0.0);
    cr.arc(x + rw - r, y + rh - r, r, 0.0, pi / 2.0);
    cr.arc(x + r, y + rh - r, r, pi / 2.0, pi);
    cr.arc(x + r, y + r, r, pi, 1.5 * pi);
    cr.close_path();
}

/// A button for one of the `SHAPES`: drawn, and its ratio under it.
struct ShapeTile {
    button: gtk::Button,
    shape: (i32, i32),
    picture: gtk::DrawingArea,
    label: gtk::Label,
    upright: Rc<Cell<bool>>,
}

impl ShapeTile {
    fn new(shape: (i32, i32)) -> Self {
        let upright = Rc::new(Cell::new(false));
        let picture = gtk::DrawingArea::builder().content_width(30).content_height(30).halign(gtk::Align::Center).build();
        picture.set_draw_func({
            let upright = upright.clone();
            move |area, cr, w, h| {
                let aspect = shape.0 as f64 / shape.1 as f64;
                sheet_path(cr, w, h, if upright.get() { 1.0 / aspect } else { aspect }, 1.75);
                let c = area.color();
                cr.set_source_rgba(c.red() as f64, c.green() as f64, c.blue() as f64, c.alpha() as f64);
                cr.set_line_width(1.5);
                let _ = cr.stroke();
            }
        });
        let label = gtk::Label::new(None);
        let column = gtk::Box::new(gtk::Orientation::Vertical, 3);
        column.append(&picture);
        column.append(&label);
        let button = gtk::Button::builder().child(&column).focusable(false).build();
        button.add_css_class("ink-size-shape");
        let tile = Self { button, shape, picture, label, upright };
        tile.turn(false);
        tile
    }

    fn turn(&self, upright: bool) {
        self.upright.set(upright);
        let (a, b) = self.shape;
        self.label.set_text(&if upright { format!("{b}:{a}") } else { format!("{a}:{b}") });
        self.picture.queue_draw();
    }

    /// Lit when `size` is this shape, and turned the way it is.
    fn show(&self, size: (i32, i32)) {
        if self.upright.get() != (size.1 > size.0) {
            self.turn(size.1 > size.0);
        }
        if shaped(self.shape, size) == size {
            self.button.add_css_class("current");
        } else {
            self.button.remove_css_class("current");
        }
    }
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
            sheet_path(cr, w, h, shown.get().exp(), 3.0);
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
    button.set_halign(gtk::Align::Center);
    (button, set, area)
}

/// What a size field shows right now, even if the number was typed and not confirmed yet.
pub(super) fn typed(sb: &gtk::SpinButton) -> i32 {
    calc::eval_from(&sb.text(), sb.value())
        .map(|v| v.round())
        .filter(|v| *v >= 1.0)
        .map_or_else(|| sb.value_as_int(), |v| v.min(io::MAX_DIM as f64) as i32)
}

/// The ratio as people say it: 16:9, 21:9 (not 7:3), and 1.41:1 where whole numbers say nothing.
pub(super) fn ratio_text(w: i32, h: i32) -> String {
    let (long, short) = (w.max(h), w.min(h).max(1));
    let known = SHAPES.into_iter().chain([(16, 10)]).find(|r| shaped(*r, (long, short)) == (long, short));
    let (a, b) = known.unwrap_or((long / gcd(long, short), short / gcd(long, short)));
    let (a, b) = if a <= 21 { (a.to_string(), b.to_string()) } else { (format!("{:.2}", long as f64 / short as f64), "1".into()) };
    if h > w { format!("{b}:{a}") } else { format!("{a}:{b}") }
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
        // As wide as the largest size and a little maths; no +/-, one pixel more is no use.
        s.set_width_chars(7);
        s.set_max_width_chars(7);
        let mut part = s.first_child();
        while let Some(p) = part {
            part = p.next_sibling();
            p.set_visible(!p.is::<gtk::Button>());
        }
        crate::no_wheel::ignore_wheel(&s);
        s
    };
    let (w, h) = (spin(dw), spin(dh));
    let (ratio, amount) = (gtk::Label::new(None), gtk::Label::new(None));
    ratio.add_css_class("ink-new-ratio");
    amount.add_css_class("ink-new-info");

    // Problems with what is typed, said under the fields as it is typed.
    let sign = Icon::new(icon::WARNING);
    let said = gtk::Label::builder().xalign(0.0).wrap(true).max_width_chars(40).build();
    let message = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    message.append(&sign);
    message.append(&said);
    message.add_css_class("ink-new-message");
    message.set_visible(false);

    let tiles: Rc<Vec<ShapeTile>> = Rc::new(SHAPES.into_iter().map(ShapeTile::new).collect());
    let swap = gtk::Button::builder().child(&Icon::new(icon::UP_DOWN)).focusable(false).tooltip_text("Swap width and height").build();
    let ((halve, _), (double, _)) = (icon::button(icon::DIVIDE, "2"), icon::button(icon::TIMES, "2"));
    halve.set_tooltip_text(Some("Half the width and height"));
    double.set_tooltip_text(Some("Twice the width and height"));
    [&swap, &halve, &double].into_iter().for_each(|b| b.add_css_class("ink-size-side"));

    let cancel = ask_button(icon::BACK, "Cancel", Some("Esc"));
    let ok = if new { ask_button(icon::PLUS, "Create", Some("Enter")) } else { ask_button(icon::CHECK, "Set default", Some("Enter")) };
    ok.add_css_class("ink-ask-save");

    // The new canvas's paper colour (the one set in Settings to start with).
    let paper = Rc::new(Cell::new(settings::paper_colour()));
    let (preview, set_preview, preview_area) = shape_preview(paper.clone());

    let validate = {
        let (w, h, ratio, message, ok) = (w.clone(), h.clone(), ratio.clone(), message.clone(), ok.clone());
        let (amount, tiles) = (amount.clone(), tiles.clone());
        let set_preview = set_preview.clone();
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
            amount.set_text(&format!("{:.1} MP", tw as f64 * th as f64 / 1e6));
            tiles.iter().for_each(|t| t.show((tw, th)));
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

    // The shapes and buttons set both fields at once (no echo through Keep proportions, whose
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
    for tile in tiles.iter() {
        let (set_both, current, shape) = (set_both.clone(), current.clone(), tile.shape);
        tile.button.connect_clicked(move |_| set_both(shaped(shape, current())));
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
    let shapes = gtk::Box::builder().spacing(4).homogeneous(true).build();
    tiles.iter().for_each(|t| shapes.append(&t.button));

    let head = if new { ask_head(icon::PLUS, "New canvas", "") } else { ask_head(icon::SIZE, "Default canvas size", "") };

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
    // A bracket ties the two fields together: what stands at it (swap, ÷2, ×2) is for both.
    let half = |class: &str| {
        let line = gtk::Box::builder().vexpand(true).halign(gtk::Align::Center).build();
        line.add_css_class("ink-size-bracket");
        line.add_css_class(class);
        line
    };
    let bracket = gtk::Box::new(gtk::Orientation::Vertical, 2);
    bracket.append(&half("top"));
    bracket.append(&swap);
    bracket.append(&half("bottom"));
    let sizes = gtk::Grid::builder().row_spacing(8).column_spacing(8).valign(gtk::Align::Center).build();
    for (row, (what, field)) in [("Width", &w), ("Height", &h)].into_iter().enumerate() {
        sizes.attach(&name(what), 0, row as i32, 1, 1);
        sizes.attach(field, 1, row as i32, 1, 1);
        sizes.attach(&unit(), 2, row as i32, 1, 1);
    }
    sizes.attach(&bracket, 3, 0, 1, 2);
    let scale = gtk::Box::builder().spacing(4).valign(gtk::Align::Center).build();
    scale.append(&halve);
    scale.append(&double);
    sizes.attach(&scale, 4, 0, 1, 2);
    // Beside them what they come to: the sheet, its ratio and how much there is to fill.
    let read = gtk::Box::builder().spacing(8).halign(gtk::Align::Center).build();
    read.append(&ratio);
    read.append(&amount);
    let result = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(2).hexpand(true).halign(gtk::Align::End).build();
    result.set_size_request(120, -1); // (as wide as its longest text: the sheet stays where it is)
    result.append(&preview);
    result.append(&read);
    let top = gtk::Box::new(gtk::Orientation::Horizontal, 16);
    top.append(&sizes);
    top.append(&result);
    // Making a canvas of a size can also make it the size every new canvas gets.
    let remember = gtk::CheckButton::with_label("Use for every new canvas");
    remember.set_tooltip_text(Some("Ctrl+N and the canvas at start get this size too (also in Settings)"));
    let options = gtk::Box::new(gtk::Orientation::Horizontal, 18);
    options.append(&lock);
    if new {
        options.append(&remember);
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
    size_page.set_spacing(16);
    size_page.append(&head);
    size_page.append(&top);
    size_page.append(&shapes);
    size_page.append(&options);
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
    fn a_ratio_is_said_as_people_say_it() {
        for ((w, h), said) in [
            ((4096, 4096), "1:1"),
            ((2560, 1600), "16:10"),
            ((3360, 1440), "21:9"),
            ((1440, 3360), "9:21"),
            ((1000, 300), "10:3"),
            ((4960, 3508), "1.41:1"),
            ((3508, 4960), "1:1.41"),
            ((1, 1), "1:1"),
        ] {
            assert_eq!(ratio_text(w, h), said, "{w}×{h}");
        }
    }

    #[test]
    fn a_shape_keeps_the_long_side_and_the_way_up_and_scaling_keeps_the_shape() {
        assert_eq!(shaped((16, 9), (1000, 2560)), (1440, 2560));
        for r in SHAPES {
            let size = shaped(r, (4096, 1000));
            assert_eq!((size.0, shaped(r, size)), (4096, size), "{r:?} is lit once picked");
        }
        assert_eq!(scaled((2048, 1536), 0.5), (1024, 768));
        assert_eq!(scaled((1, 1), 0.5), (1, 1));
        let max = io::MAX_DIM as i32;
        assert_eq!(scaled((max * 3 / 4, max / 2), 2.0), (max, max * 2 / 3 + 1)); // (10922.67 rounds up)
    }
}
