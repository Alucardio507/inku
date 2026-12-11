//! The file status in the title bar: what the drawing is, what was last done to it (saved,
//! opened, failed) and the time spent on it.

use super::*;

/// "37s", "4m 12s", "1h 02m 05s": time spent, always down to the second.
pub(super) fn format_spent(secs: u64) -> String {
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    if h > 0 {
        format!("{h}h {m:02}m {s:02}s")
    } else if m > 0 {
        format!("{m}m {s:02}s")
    } else {
        format!("{s}s")
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FileAction {
    Save,
    Open,
    New,
}

impl FileAction {
    pub(super) fn noun(self) -> &'static str {
        match self {
            Self::Save => "Saving",
            Self::Open => "Opening",
            Self::New => "Creating a new canvas",
        }
    }

    pub(super) fn gerund(self) -> &'static str {
        match self {
            Self::Save => "saving",
            Self::Open => "opening",
            Self::New => "creating the new canvas",
        }
    }

    pub(super) fn action_phrase(self) -> &'static str {
        match self {
            Self::Save => "save again",
            Self::Open => "open another file",
            Self::New => "start another canvas",
        }
    }
}

/// The glyph in the round badge at the left of the status card, drawn with cairo so it never
/// depends on the icon theme or a font having the symbol.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Badge {
    Save,
    Open,
    New,
    Done,
    Failed,
    Cancelled,
    Warning,
    Blocked,
}

impl Badge {
    pub(super) fn of(action: FileAction) -> Self {
        match action {
            FileAction::Save => Self::Save,
            FileAction::Open => Self::Open,
            FileAction::New => Self::New,
        }
    }

    /// (r, g, b) of the glyph; the disc behind it is the same colour, faint.
    pub(super) fn rgb(self) -> (f64, f64, f64) {
        match self {
            Self::Save | Self::Open | Self::New => (0.54, 0.71, 1.0),
            Self::Done => (0.47, 0.79, 0.63),
            Self::Failed | Self::Blocked => (1.0, 0.40, 0.46),
            Self::Warning => (0.95, 0.77, 0.43),
            Self::Cancelled => (0.66, 0.66, 0.70),
        }
    }

    pub(super) fn draw(self, cr: &gtk::cairo::Context, size: f64, waiting: bool) {
        let (r, g, b) = self.rgb();
        let s = size / 32.0; // the glyphs are laid out on a 32 px grid
        cr.arc(size / 2.0, size / 2.0, size / 2.0, 0.0, std::f64::consts::TAU);
        cr.set_source_rgba(r, g, b, if waiting { 0.07 } else { 0.13 });
        let _ = cr.fill();
        cr.set_source_rgba(r, g, b, if waiting { 0.65 } else { 1.0 });
        cr.set_line_width(2.2 * s);
        cr.set_line_cap(gtk::cairo::LineCap::Round);
        cr.set_line_join(gtk::cairo::LineJoin::Round);
        let path = |points: &[(f64, f64)]| {
            for (i, &(x, y)) in points.iter().enumerate() {
                if i == 0 { cr.move_to(x * s, y * s) } else { cr.line_to(x * s, y * s) }
            }
            let _ = cr.stroke();
        };
        let tray = || path(&[(9.5, 18.5), (9.5, 22.5), (22.5, 22.5), (22.5, 18.5)]);
        match self {
            Self::Save => {
                path(&[(16.0, 8.5), (16.0, 18.0)]);
                path(&[(12.0, 14.0), (16.0, 18.0), (20.0, 14.0)]);
                tray();
            }
            Self::Open => {
                path(&[(16.0, 18.0), (16.0, 8.5)]);
                path(&[(12.0, 12.5), (16.0, 8.5), (20.0, 12.5)]);
                tray();
            }
            Self::New => {
                path(&[(16.0, 10.0), (16.0, 22.0)]);
                path(&[(10.0, 16.0), (22.0, 16.0)]);
            }
            Self::Done => path(&[(10.5, 16.5), (14.5, 20.5), (22.0, 12.0)]),
            Self::Failed => {
                path(&[(11.5, 11.5), (20.5, 20.5)]);
                path(&[(20.5, 11.5), (11.5, 20.5)]);
            }
            Self::Cancelled => path(&[(11.0, 16.0), (21.0, 16.0)]),
            Self::Warning | Self::Blocked => {
                path(&[(16.0, 9.5), (16.0, 17.0)]);
                cr.arc(16.0 * s, 21.6 * s, 1.5 * s, 0.0, std::f64::consts::TAU);
                let _ = cr.fill();
            }
        }
    }
}

/// How a file action ended, as the status card shows it.
pub(super) enum Outcome {
    /// Worked: shown for a moment, then faded out.
    Done(String, String),
    /// Worked, with something the user should read: stays until dismissed.
    Warning(String, String),
    /// The user backed out: shown briefly.
    Cancelled(String, String),
    /// Did not work: stays (with the reason) until dismissed.
    Failed(String, String),
}

/// How long a finished card stays before it fades, and how long the fade takes.
pub(super) const DONE_HOLD_S: f64 = 2.6;

pub(super) const CANCEL_HOLD_S: f64 = 1.6;

pub(super) const FADE_S: f64 = 0.35;

/// The bar eases towards the worker's progress over about this long (real frame time).
pub(super) const BAR_EASE_S: f64 = 0.12;

/// Inside one long step (a single encode cannot report its own progress) the bar creeps on
/// towards the step's end with this time constant, never quite reaching it.
pub(super) const STEP_CREEP_S: f64 = 1.5;

/// The file status card over the bottom of the canvas: what is being saved or opened, which
/// step the worker is on, a bar that follows the real work, and how it ended. Errors and
/// warnings stay (the card can then be clicked away); a success or a cancel fades by itself.
/// A second file command while one runs flashes the card red with the reason.
pub(super) struct FileStatus {
    pub(super) widget: gtk::Box,
    pub(super) badge: gtk::DrawingArea,
    pub(super) badge_kind: Cell<Badge>,
    /// The badge is faint while the app waits for the user (file chooser, a question).
    pub(super) waiting: Cell<bool>,
    pub(super) title: gtk::Label,
    pub(super) percent: gtk::Label,
    pub(super) detail: gtk::Label,
    pub(super) elapsed: gtk::Label,
    pub(super) bar: gtk::ProgressBar,
    pub(super) close: gtk::Button,
    pub(super) active: Cell<bool>,
    pub(super) action: Cell<FileAction>,
    pub(super) epoch: Cell<u64>,
    pub(super) blocked_epoch: Cell<u64>,
    pub(super) blocked_now: Cell<bool>,
    /// The detail line as it should be once a red "blocked" flash is over.
    pub(super) detail_text: RefCell<String>,
    pub(super) progress: RefCell<Option<Arc<io::Progress>>>,
    pub(super) work_started: Cell<Option<Instant>>,
    /// The bar as drawn (eased), the step end last seen and when that step began.
    pub(super) shown: Cell<f64>,
    pub(super) step_end: Cell<f64>,
    pub(super) step_since: Cell<Instant>,
    /// Frame time of the previous tick (µs; 0 = first tick).
    pub(super) last_us: Cell<i64>,
    /// After an ending: seconds to stay, then fade. None = stays (or still working).
    pub(super) hold: Cell<Option<f64>>,
    pub(super) hold_elapsed: Cell<f64>,
    pub(super) tick: RefCell<Option<gtk::TickCallbackId>>,
}

impl FileStatus {
    pub(super) fn new() -> Rc<Self> {
        let widget = gtk::Box::builder()
            .orientation(gtk::Orientation::Vertical)
            .spacing(8)
            .halign(gtk::Align::Center)
            .valign(gtk::Align::End)
            .build();
        widget.add_css_class("ink-file-status");
        widget.set_margin_bottom(18);
        widget.set_margin_start(12);
        widget.set_margin_end(12);
        // A fixed width: the card does not jump about as the step text changes, and the labels
        // below cap their natural width so a long file name never widens it.
        widget.set_size_request(300, -1);
        widget.set_visible(false);
        widget.set_can_target(false);

        const BADGE: i32 = 22;
        let badge = gtk::DrawingArea::new();
        badge.set_content_width(BADGE);
        badge.set_content_height(BADGE);
        badge.set_valign(gtk::Align::Center);

        let title = gtk::Label::new(None);
        title.add_css_class("ink-status-title");
        title.set_xalign(0.0);
        title.set_hexpand(true);
        title.set_ellipsize(gtk::pango::EllipsizeMode::Middle); // keeps the start and the .jxl
        title.set_width_chars(1);
        title.set_max_width_chars(24);
        let percent = gtk::Label::new(None);
        percent.add_css_class("ink-status-percent");
        percent.set_xalign(1.0);
        percent.set_valign(gtk::Align::Baseline);
        let top = gtk::Box::new(gtk::Orientation::Horizontal, 10);
        top.append(&title);
        top.append(&percent);

        let detail = gtk::Label::new(None);
        detail.add_css_class("ink-status-detail");
        detail.set_xalign(0.0);
        detail.set_hexpand(true);
        detail.set_wrap(true);
        detail.set_wrap_mode(gtk::pango::WrapMode::WordChar);
        detail.set_max_width_chars(34);
        detail.set_width_chars(1);
        // At most three lines; a long path or error ends in "…" (the log has it whole).
        detail.set_lines(3);
        detail.set_ellipsize(gtk::pango::EllipsizeMode::End);
        let elapsed = gtk::Label::new(None);
        elapsed.add_css_class("ink-status-elapsed");
        elapsed.set_xalign(1.0);
        elapsed.set_valign(gtk::Align::Start);
        let bottom = gtk::Box::new(gtk::Orientation::Horizontal, 10);
        bottom.append(&detail);
        bottom.append(&elapsed);

        let text = gtk::Box::new(gtk::Orientation::Vertical, 2);
        text.set_valign(gtk::Align::Center);
        text.set_hexpand(true);
        text.append(&top);
        text.append(&bottom);

        let close = gtk::Button::with_label("✕");
        close.add_css_class("ink-status-close");
        close.set_valign(gtk::Align::Center);
        close.set_tooltip_text(Some("Dismiss"));
        close.set_focus_on_click(false);
        close.set_visible(false);

        let row = gtk::Box::new(gtk::Orientation::Horizontal, 10);
        row.append(&badge);
        row.append(&text);
        row.append(&close);

        let bar = gtk::ProgressBar::new();
        bar.set_show_text(false);
        bar.set_hexpand(true);

        widget.append(&row);
        widget.append(&bar);

        let status = Rc::new(Self {
            widget,
            badge,
            badge_kind: Cell::new(Badge::Save),
            waiting: Cell::new(false),
            title,
            percent,
            detail,
            elapsed,
            bar,
            close,
            active: Cell::new(false),
            action: Cell::new(FileAction::Save),
            epoch: Cell::new(0),
            blocked_epoch: Cell::new(0),
            blocked_now: Cell::new(false),
            detail_text: RefCell::new(String::new()),
            progress: RefCell::new(None),
            work_started: Cell::new(None),
            shown: Cell::new(0.0),
            step_end: Cell::new(0.0),
            step_since: Cell::new(Instant::now()),
            last_us: Cell::new(0),
            hold: Cell::new(None),
            hold_elapsed: Cell::new(0.0),
            tick: RefCell::new(None),
        });
        {
            let weak = Rc::downgrade(&status);
            status.badge.set_draw_func(move |_, cr, w, h| {
                let Some(status) = weak.upgrade() else { return };
                let size = w.min(h) as f64;
                status.badge_kind.get().draw(cr, size, status.waiting.get());
            });
        }
        {
            let weak = Rc::downgrade(&status);
            status.close.connect_clicked(move |_| {
                if let Some(status) = weak.upgrade() {
                    status.dismiss();
                }
            });
        }
        {
            // A sticky card (an error or a warning) goes away when clicked anywhere.
            let click = gtk::GestureClick::new();
            let weak = Rc::downgrade(&status);
            click.connect_released(move |_, _, _, _| {
                if let Some(status) = weak.upgrade() {
                    status.dismiss();
                }
            });
            status.widget.add_controller(click);
        }
        status
    }

    pub(super) fn set_badge(&self, badge: Badge, waiting: bool) {
        if self.badge_kind.get() != badge || self.waiting.get() != waiting {
            self.badge_kind.set(badge);
            self.waiting.set(waiting);
            self.badge.queue_draw();
        }
    }

    pub(super) fn set_detail(&self, text: &str) {
        *self.detail_text.borrow_mut() = text.to_string();
        if !self.blocked_now.get() {
            self.detail.set_text(text);
        }
    }

    pub(super) fn set_state_class(&self, class: Option<&str>) {
        for c in ["working", "waiting", "done", "failed", "warning", "cancelled"] {
            self.widget.remove_css_class(c);
        }
        if let Some(c) = class {
            self.widget.add_css_class(c);
        }
    }

    /// A file action starts: the card shows what it waits for (the file chooser, the size of
    /// a new canvas) until `working` or `finish`.
    pub(super) fn begin(self: &Rc<Self>, action: FileAction, title: &str, detail: &str) {
        self.epoch.set(self.epoch.get().wrapping_add(1));
        self.blocked_epoch.set(self.blocked_epoch.get().wrapping_add(1));
        self.blocked_now.set(false);
        self.widget.remove_css_class("blocked");
        self.active.set(true);
        self.action.set(action);
        self.progress.replace(None);
        self.work_started.set(None);
        self.hold.set(None);
        self.set_state_class(Some("waiting"));
        self.set_badge(Badge::of(action), true);
        self.title.set_text(title);
        self.set_detail(detail);
        self.percent.set_visible(false);
        self.elapsed.set_visible(false);
        self.bar.set_visible(false);
        self.close.set_visible(false);
        self.widget.set_can_target(false);
        self.widget.set_opacity(1.0);
        self.widget.set_visible(true);
        self.stop_tick();
    }

    /// Still waiting on the user, for something else (a question in a dialog).
    pub(super) fn waiting(&self, detail: &str) {
        if self.active.get() {
            self.set_detail(detail);
        }
    }

    /// The real work starts: the bar follows `progress` (the worker's) from here on.
    pub(super) fn working(self: &Rc<Self>, title: &str, progress: Arc<io::Progress>) {
        if !self.active.get() {
            return;
        }
        self.set_state_class(Some("working"));
        self.set_badge(Badge::of(self.action.get()), false);
        self.title.set_text(title);
        self.set_detail("Starting…");
        self.progress.replace(Some(progress));
        self.work_started.set(Some(Instant::now()));
        self.shown.set(0.0);
        self.step_end.set(0.0);
        self.step_since.set(Instant::now());
        self.bar.set_fraction(0.0);
        self.bar.set_visible(true);
        self.percent.set_text("0%");
        self.percent.set_visible(true);
        self.elapsed.set_text("");
        self.elapsed.set_visible(true);
        self.start_tick();
    }

    /// A second file command while one runs: say why nothing happens, in red, for a moment.
    pub(super) fn blocked(self: &Rc<Self>, attempted: FileAction) {
        if !self.active.get() {
            return;
        }
        let blocked_epoch = self.blocked_epoch.get().wrapping_add(1);
        self.blocked_epoch.set(blocked_epoch);
        let current = self.action.get();
        let text = if current == attempted {
            format!("Still {} — wait for it to finish before you {}", current.gerund(), attempted.action_phrase())
        } else {
            format!("{} is still in progress — you can {} once it is done", current.noun(), attempted.action_phrase())
        };
        self.blocked_now.set(true);
        self.detail.set_text(&text);
        self.widget.add_css_class("blocked");
        let (kind, waiting) = (self.badge_kind.get(), self.waiting.get());
        self.set_badge(Badge::Blocked, false);

        let weak = Rc::downgrade(self);
        glib::timeout_add_local_once(Duration::from_millis(1600), move || {
            let Some(status) = weak.upgrade() else { return };
            if status.blocked_epoch.get() == blocked_epoch && status.active.get() {
                status.blocked_now.set(false);
                status.widget.remove_css_class("blocked");
                status.detail.set_text(&status.detail_text.borrow());
                if status.badge_kind.get() == Badge::Blocked {
                    status.set_badge(kind, waiting);
                }
            }
        });
    }

    pub(super) fn finish(self: &Rc<Self>, outcome: Outcome) {
        self.active.set(false);
        self.epoch.set(self.epoch.get().wrapping_add(1));
        self.blocked_epoch.set(self.blocked_epoch.get().wrapping_add(1));
        self.blocked_now.set(false);
        self.widget.remove_css_class("blocked");
        let took = self.work_started.get().map(|t| t.elapsed());
        self.progress.replace(None);
        self.percent.set_visible(false);
        let (badge, class, title, detail, hold, bar) = match outcome {
            Outcome::Done(t, d) => (Badge::Done, "done", t, d, Some(DONE_HOLD_S), took.map(|_| 1.0)),
            Outcome::Warning(t, d) => (Badge::Warning, "warning", t, d, None, took.map(|_| 1.0)),
            Outcome::Cancelled(t, d) => (Badge::Cancelled, "cancelled", t, d, Some(CANCEL_HOLD_S), None),
            Outcome::Failed(t, d) => (Badge::Failed, "failed", t, d, None, took.map(|_| self.shown.get())),
        };
        self.set_state_class(Some(class));
        self.set_badge(badge, false);
        self.title.set_text(&title);
        self.set_detail(&detail);
        // The time the work took stays on a success; it means nothing for a cancel.
        match (took, class) {
            (Some(t), "done" | "warning") => {
                self.elapsed.set_text(&format_seconds(t.as_secs_f64()));
                self.elapsed.set_visible(true);
            }
            _ => self.elapsed.set_visible(false),
        }
        match bar {
            Some(f) => {
                self.bar.set_fraction(f);
                self.bar.set_visible(true);
            }
            None => self.bar.set_visible(false),
        }
        let sticky = hold.is_none();
        self.close.set_visible(sticky);
        self.widget.set_can_target(sticky);
        self.widget.set_opacity(1.0);
        self.widget.set_visible(true);
        self.hold.set(hold);
        self.hold_elapsed.set(0.0);
        if sticky {
            self.stop_tick();
        } else {
            self.start_tick();
        }
    }

    /// Esc: clear a card that would otherwise stay (an error or a warning). True if there was one.
    pub(super) fn dismiss_sticky(self: &Rc<Self>) -> bool {
        let sticky = !self.active.get() && self.widget.is_visible() && self.hold.get().is_none();
        if sticky {
            self.dismiss();
        }
        sticky
    }

    /// Fade a finished card out now (the close button, a click on a sticky card).
    pub(super) fn dismiss(self: &Rc<Self>) {
        if self.active.get() {
            return; // never hide work in progress
        }
        self.close.set_visible(false);
        self.widget.set_can_target(false);
        self.hold.set(Some(0.0));
        self.hold_elapsed.set(0.0);
        self.start_tick();
    }

    pub(super) fn stop_tick(&self) {
        if let Some(id) = self.tick.borrow_mut().take() {
            id.remove();
        }
    }

    /// One frame-clock tick runs while the bar moves or the card fades, stepped by real frame
    /// time; nothing runs while the card waits or stays.
    pub(super) fn start_tick(self: &Rc<Self>) {
        if self.tick.borrow().is_some() {
            return;
        }
        self.last_us.set(0);
        let weak = Rc::downgrade(self);
        let id = self.widget.add_tick_callback(move |_, clock| {
            let Some(status) = weak.upgrade() else { return glib::ControlFlow::Break };
            let now = clock.frame_time();
            let dt = if status.last_us.get() == 0 { 0.0 } else { (now - status.last_us.get()) as f64 / 1e6 };
            status.last_us.set(now);
            if status.step(dt) {
                glib::ControlFlow::Continue
            } else {
                status.tick.borrow_mut().take();
                glib::ControlFlow::Break
            }
        });
        *self.tick.borrow_mut() = Some(id);
    }

    /// Advance by `dt` seconds. False when there is nothing more to animate.
    pub(super) fn step(&self, dt: f64) -> bool {
        if self.active.get() {
            let Some(progress) = self.progress.borrow().clone() else { return false };
            let (done, end, stage) = progress.read();
            if (end - self.step_end.get()).abs() > 1e-9 {
                self.step_end.set(end);
                self.step_since.set(Instant::now());
            }
            // Inside a step the worker cannot measure, creep towards its end (never past it),
            // so a long encode still reads as alive; the real numbers always win.
            let inside = self.step_since.get().elapsed().as_secs_f64();
            let creep = (end - done).max(0.0) * 0.9 * (1.0 - (-inside / STEP_CREEP_S).exp());
            let target = (done + creep).min(1.0);
            let ease = 1.0 - (-dt / BAR_EASE_S).exp();
            let shown = (self.shown.get() + (target - self.shown.get()) * ease).max(self.shown.get());
            self.shown.set(shown);
            self.bar.set_fraction(shown);
            self.percent.set_text(&format!("{:.0}%", (shown * 100.0).floor()));
            if !stage.is_empty() && *self.detail_text.borrow() != stage {
                self.set_detail(&stage);
            }
            if let Some(t) = self.work_started.get() {
                let s = t.elapsed().as_secs_f64();
                self.elapsed.set_text(&if s < 0.5 { String::new() } else { format_seconds(s) });
            }
            return true;
        }
        let Some(hold) = self.hold.get() else { return false };
        let t = self.hold_elapsed.get() + dt;
        self.hold_elapsed.set(t);
        let fade = ((t - hold) / FADE_S).clamp(0.0, 1.0);
        self.widget.set_opacity(1.0 - fade * fade * (3.0 - 2.0 * fade));
        if fade >= 1.0 {
            self.widget.set_visible(false);
            self.set_state_class(None);
            self.hold.set(None);
            return false;
        }
        true
    }
}

/// "0.4 s", "12.6 s", "1m 05s".
pub(super) fn format_seconds(s: f64) -> String {
    if s < 60.0 { format!("{s:.1} s") } else { format_spent(s as u64) }
}

/// An error from the file code reads as a sentence: capital first, full stop at the end.
pub(super) fn sentence(text: &str) -> String {
    let mut chars = text.trim().chars();
    let mut out: String = chars.next().map(|c| c.to_uppercase().collect()).unwrap_or_default();
    out.push_str(chars.as_str());
    if !out.ends_with(['.', '!', '?', ')']) {
        out.push('.');
    }
    out
}

/// "1 layer", "3 layers".
pub(super) fn layers_text(n: usize) -> String {
    if n == 1 { "1 layer".into() } else { format!("{n} layers") }
}

pub(super) fn install_file_status_style() {
    const CSS: &str = "
.ink-file-status {
    background-color: alpha(#1b1b20, 0.92);
    color: #f0f0f2;
    border: 0;
    border-radius: 10px;
    padding: 9px 10px 9px 10px;
    box-shadow: 0 4px 16px alpha(black, 0.35), 0 0 0 1px alpha(white, 0.06);
}
.ink-file-status label { color: #f0f0f2; }
.ink-file-status .ink-status-title { font-size: 12px; font-weight: 600; }
.ink-file-status .ink-status-detail { font-size: 11px; color: alpha(#f0f0f2, 0.55); }
.ink-file-status .ink-status-percent { font-size: 11px; font-feature-settings: \"tnum\"; color: alpha(#f0f0f2, 0.55); }
.ink-file-status .ink-status-elapsed { font-size: 11px; font-feature-settings: \"tnum\"; color: alpha(#f0f0f2, 0.4); }
.ink-file-status button.ink-status-close {
    min-width: 22px; min-height: 22px; padding: 0; margin: 0;
    border: 0; border-radius: 11px; box-shadow: none; background: none;
    color: alpha(#f0f0f2, 0.5); font-size: 11px;
}
.ink-file-status button.ink-status-close label { color: inherit; }
.ink-file-status button.ink-status-close:hover { background-color: alpha(white, 0.10); color: #ffffff; }
.ink-file-status progressbar, .ink-file-status progressbar > trough { min-height: 3px; min-width: 0; }
.ink-file-status progressbar > trough {
    border: 0; border-radius: 2px; padding: 0; background-color: alpha(white, 0.08); box-shadow: none;
}
.ink-file-status progressbar > trough > progress {
    min-height: 3px; border: 0; border-radius: 2px; box-shadow: none; background-image: none; background-color: alpha(#f0f0f2, 0.75);
}
.ink-file-status.done progressbar > trough > progress { background-color: alpha(#77c9a1, 0.85); }
.ink-file-status.warning progressbar > trough > progress { background-color: alpha(#f2c46d, 0.85); }
.ink-file-status.failed progressbar > trough > progress { background-color: alpha(#ff6575, 0.85); }
.ink-file-status.blocked .ink-status-detail { color: #ffb8c0; }
.ink-new-canvas .ink-new-info { font-size: 12px; opacity: 0.6; }
.ink-new-canvas .ink-new-message { font-size: 12px; padding: 7px 10px; border-radius: 8px; }
.ink-new-canvas .ink-new-message.error { color: #ff8a95; background-color: alpha(white, 0.04); }
.ink-new-canvas .ink-new-message.warning { color: #e9b95a; background-color: alpha(white, 0.04); }
.ink-new-canvas spinbutton.error { border-color: alpha(#ff6575, 0.55); }
.ink-new-canvas spinbutton.warning { border-color: alpha(#f2c46d, 0.5); }
";
    if let Some(display) = gdk::Display::default() {
        let provider = gtk::CssProvider::new();
        provider.load_from_string(CSS);
        gtk::style_context_add_provider_for_display(&display, &provider, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION + 2);
        let ask = gtk::CssProvider::new();
        ask.load_from_string(ASK_CSS);
        gtk::style_context_add_provider_for_display(&display, &ask, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION + 2);
        let hud = gtk::CssProvider::new();
        hud.load_from_string(perf_hud::CSS);
        gtk::style_context_add_provider_for_display(&display, &hud, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION + 2);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn time_spent_reads_naturally_down_to_the_second() {
        assert_eq!(format_spent(0), "0s");
        assert_eq!(format_spent(7), "7s");
        assert_eq!(format_spent(59), "59s");
        assert_eq!(format_spent(60), "1m 00s");
        assert_eq!(format_spent(4 * 60 + 12), "4m 12s");
        assert_eq!(format_spent(3599), "59m 59s");
        assert_eq!(format_spent(3600), "1h 00m 00s");
        assert_eq!(format_spent(3600 + 2 * 60 + 5), "1h 02m 05s");
        assert_eq!(format_spent(27 * 3600 + 61), "27h 01m 01s");
    }
}
