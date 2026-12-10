//! App entry: window, wiring, shortcuts (the header lists every shortcut)
//!
//! inku: a barebones pressure-sensitive pixel canvas.
//!
//! Draw ............ pen tip / left mouse button (square brush, pressure = size)
//! Erase ........... flip the pen
//! Pan ............. middle mouse button drag, or hold Space + drag
//! Zoom ............ scroll wheel (around the cursor)
//! Roll view ....... Ctrl+Shift + scroll wheel (turns around the middle of the window; sticks to
//!                   0, 90, 180 and 270 degrees, where the picture is as crisp as unrolled)
//! Reset view ...... Home  (upright and fitted)
//! Mirror view ..... H (horizontal)   Shift+H (vertical)
//! Value view ...... hold M  (the canvas fades to brightness only while held; view only, never saved)
//! Canvas frame .... hold N  (rule-of-thirds guides while held; drag an edge or corner of the canvas
//!                   to resize it, live: it snaps to 1:1, 4:3, 3:2, 16:9, 16:10, 5:4, 2:1, 21:9
//!                   (either way round) and to its own ratio and edges; Shift drags freely,
//!                   Esc cancels; let go to apply, one undo step for every layer)
//! Undo / redo ..... Ctrl+Z / Ctrl+Shift+Z or Ctrl+Y  (strokes, fills and selection changes)
//!                   (a ripple leaves the changed pixels: gold-pink for undo, cyan-violet for redo; a message at either end)
//! Save ............ Ctrl+S  (lossless JPEG XL with all layers). The first time for a drawing,
//!                   the system file dialog; after that, a new copy with a fresh dated name in
//!                   the same folder, written in the background while you keep drawing (no
//!                   dialog; never over an existing file). Opening or starting a drawing makes
//!                   the next Ctrl+S ask again. Ctrl+S during a save saves once more after it.
//!                   Replacing a file only ever happens after a confirmation.
//! Save as ......... Ctrl+Shift+S  (always the file dialog; Ctrl+S then saves to that folder)
//! Open ............ Ctrl+E  (JPEG XL; a file saved here gets its layers back, any other
//!                   JPEG XL image opens as one layer)
//! New ............. Ctrl+N  (blank canvas; asks before discarding unsaved changes: Ctrl+S
//!                   there saves first, Esc keeps the drawing)
//! New, sized ...... Ctrl+Shift+N  (pick the canvas width and height; unsaved changes are
//!                   asked about on a second page of the same card, Esc goes back). New canvases
//!                   get the size and paper colour set in Settings (the same card sets the size)
//! Pen / eraser .... E  (mouse and pen; from Blend, E switches to eraser)
//! Brush ........... C  (the pen, from the eraser, blend or lasso)
//! Blend ........... B  (smudge: the brush carries the pixels under it along; opacity = strength)
//! Layers .......... dock button. Every layer is equal (no special background) and there may be
//!                   none: the canvas is then transparent, and painting makes a layer. Drag a
//!                   row to glide it through the stack; click the box to hide a layer.
//! Selection ....... G  lasso tool (drag with mouse or pen, let go to select what is inside;
//!                   each lasso adds to the selection). Ctrl+A select all, Ctrl+D select none,
//!                   both with any tool. Drawing, erasing and fill only change the selection.
//! Copy / paste ..... Ctrl+C copies the selection (or everything drawn), Ctrl+X cuts it, Ctrl+V pastes it
//!                   as a transform in the middle of the view: copy, paste, move = duplicate.
//! Colour picker ... hold right-click for 0.3s, then release over the canvas to sample;
//!                   a short right-click opens the colour wheel; Esc cancels.
//! Transform ....... Ctrl+T  moves / scales the selection, or the whole drawing if nothing is selected.
//!                   Drag inside to move, drag a handle to scale (uniform; hold Shift for free,
//!                   non-uniform scaling; dragging past the opposite side mirrors). Nearest
//!                   neighbour. Each let-go of the pen / mouse is a step: Ctrl+Z / Ctrl+Y walk them.
//!                   Enter applies (one undo step), Esc cancels. Pan and zoom work meanwhile.
//! Brush size ...... Ctrl + scroll wheel (also during a stroke), or [ and ]; 1px up to the whole canvas
//!                   Or hold Ctrl+Alt and press (pen down / left button): the brush locks in place
//!                   and a guide appears. Move away from the brush to grow it, towards it to shrink
//!                   it; the guide's scale is logarithmic, so one sweep covers 1px to the biggest
//!                   brush and small sizes stay easy to hit. Let go of the pen / button, or of
//!                   Ctrl or Alt, to finish.
//! Fill ............ F  (flood-fill the area under the cursor with the active brush)
//! Fullscreen ...... F11  (toggle)
//! Window .......... no visible title bar: the strip along the top edge still drags the window
//!                   (double-click maximises) and shows the title, centred, and the window
//!                   buttons; the window edges still resize. Hidden in fullscreen.
//! Tool dock ....... move the mouse or pen towards the right edge of the window: size, tool,
//!                   colour, layers and opacity of the brush / eraser / blend tool. It peeks out as you approach and
//!                   hides again by itself.
//! Colour .......... right click = colour wheel at the cursor (or the round button on the dock):
//!                   an OKLCH wheel; the field under it takes a pasted hex (#RRGGBB) or OKLCH
//!                   (oklch(0.7 0.15 150)) colour, and Enter shows a hex as OKLCH
//!                   Hold right-click for 0.3s, then release over a canvas pixel to sample;
//!                   a short right-click opens the wheel. Moving off the canvas cancels the hold.

mod backdrop;
mod bench;
mod bench_stats;
mod blend;
mod brushmenu;
mod calc;
mod canvas;
mod color;
mod color_math;
mod compute;
mod dock;
mod doc;
mod effects;
mod effects_ui;
mod geometry;
mod gpu;
mod gpu_canvas;
mod gpu_fx;
mod gpu_readback;
mod gpu_util;
mod gpu_smudge;
mod io;
mod log;
mod names;
mod perf;
mod perf_hud;
mod pixel_buffer;
mod pointer_lock;
mod raster;
mod render;
mod select;
mod settings;
mod stroke;
mod thumb;
mod tool;
mod transform;
mod view;

use canvas::InkCanvas;
use dock::Dock;
use names::DrawingName;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// No input for this long and the clock stops: thinking counts, walking away does not.
const IDLE_AFTER: Duration = Duration::from_secs(60);

/// "37s", "4m 12s", "1h 02m 05s": time spent, always down to the second.
fn format_spent(secs: u64) -> String {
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
enum FileAction {
    Save,
    Open,
    New,
}

impl FileAction {
    fn noun(self) -> &'static str {
        match self {
            Self::Save => "Saving",
            Self::Open => "Opening",
            Self::New => "Creating a new canvas",
        }
    }

    fn gerund(self) -> &'static str {
        match self {
            Self::Save => "saving",
            Self::Open => "opening",
            Self::New => "creating the new canvas",
        }
    }

    fn action_phrase(self) -> &'static str {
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
enum Badge {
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
    fn of(action: FileAction) -> Self {
        match action {
            FileAction::Save => Self::Save,
            FileAction::Open => Self::Open,
            FileAction::New => Self::New,
        }
    }

    /// (r, g, b) of the glyph; the disc behind it is the same colour, faint.
    fn rgb(self) -> (f64, f64, f64) {
        match self {
            Self::Save | Self::Open | Self::New => (0.54, 0.71, 1.0),
            Self::Done => (0.47, 0.79, 0.63),
            Self::Failed | Self::Blocked => (1.0, 0.40, 0.46),
            Self::Warning => (0.95, 0.77, 0.43),
            Self::Cancelled => (0.66, 0.66, 0.70),
        }
    }

    fn draw(self, cr: &gtk::cairo::Context, size: f64, waiting: bool) {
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
enum Outcome {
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
const DONE_HOLD_S: f64 = 2.6;
const CANCEL_HOLD_S: f64 = 1.6;
const FADE_S: f64 = 0.35;
/// The bar eases towards the worker's progress over about this long (real frame time).
const BAR_EASE_S: f64 = 0.12;
/// Inside one long step (a single encode cannot report its own progress) the bar creeps on
/// towards the step's end with this time constant, never quite reaching it.
const STEP_CREEP_S: f64 = 1.5;

/// The file status card over the bottom of the canvas: what is being saved or opened, which
/// step the worker is on, a bar that follows the real work, and how it ended. Errors and
/// warnings stay (the card can then be clicked away); a success or a cancel fades by itself.
/// A second file command while one runs flashes the card red with the reason.
struct FileStatus {
    widget: gtk::Box,
    badge: gtk::DrawingArea,
    badge_kind: Cell<Badge>,
    /// The badge is faint while the app waits for the user (file chooser, a question).
    waiting: Cell<bool>,
    title: gtk::Label,
    percent: gtk::Label,
    detail: gtk::Label,
    elapsed: gtk::Label,
    bar: gtk::ProgressBar,
    close: gtk::Button,
    active: Cell<bool>,
    action: Cell<FileAction>,
    epoch: Cell<u64>,
    blocked_epoch: Cell<u64>,
    blocked_now: Cell<bool>,
    /// The detail line as it should be once a red "blocked" flash is over.
    detail_text: RefCell<String>,
    progress: RefCell<Option<Arc<io::Progress>>>,
    work_started: Cell<Option<Instant>>,
    /// The bar as drawn (eased), the step end last seen and when that step began.
    shown: Cell<f64>,
    step_end: Cell<f64>,
    step_since: Cell<Instant>,
    /// Frame time of the previous tick (µs; 0 = first tick).
    last_us: Cell<i64>,
    /// After an ending: seconds to stay, then fade. None = stays (or still working).
    hold: Cell<Option<f64>>,
    hold_elapsed: Cell<f64>,
    tick: RefCell<Option<gtk::TickCallbackId>>,
}

impl FileStatus {
    fn new() -> Rc<Self> {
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

    fn set_badge(&self, badge: Badge, waiting: bool) {
        if self.badge_kind.get() != badge || self.waiting.get() != waiting {
            self.badge_kind.set(badge);
            self.waiting.set(waiting);
            self.badge.queue_draw();
        }
    }

    fn set_detail(&self, text: &str) {
        *self.detail_text.borrow_mut() = text.to_string();
        if !self.blocked_now.get() {
            self.detail.set_text(text);
        }
    }

    fn set_state_class(&self, class: Option<&str>) {
        for c in ["working", "waiting", "done", "failed", "warning", "cancelled"] {
            self.widget.remove_css_class(c);
        }
        if let Some(c) = class {
            self.widget.add_css_class(c);
        }
    }

    /// A file action starts: the card shows what it waits for (the file chooser, the size of
    /// a new canvas) until `working` or `finish`.
    fn begin(self: &Rc<Self>, action: FileAction, title: &str, detail: &str) {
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
    fn waiting(&self, detail: &str) {
        if self.active.get() {
            self.set_detail(detail);
        }
    }

    /// The real work starts: the bar follows `progress` (the worker's) from here on.
    fn working(self: &Rc<Self>, title: &str, progress: Arc<io::Progress>) {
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
    fn blocked(self: &Rc<Self>, attempted: FileAction) {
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

    fn finish(self: &Rc<Self>, outcome: Outcome) {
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
    fn dismiss_sticky(self: &Rc<Self>) -> bool {
        let sticky = !self.active.get() && self.widget.is_visible() && self.hold.get().is_none();
        if sticky {
            self.dismiss();
        }
        sticky
    }

    /// Fade a finished card out now (the close button, a click on a sticky card).
    fn dismiss(self: &Rc<Self>) {
        if self.active.get() {
            return; // never hide work in progress
        }
        self.close.set_visible(false);
        self.widget.set_can_target(false);
        self.hold.set(Some(0.0));
        self.hold_elapsed.set(0.0);
        self.start_tick();
    }

    fn stop_tick(&self) {
        if let Some(id) = self.tick.borrow_mut().take() {
            id.remove();
        }
    }

    /// One frame-clock tick runs while the bar moves or the card fades, stepped by real frame
    /// time; nothing runs while the card waits or stays.
    fn start_tick(self: &Rc<Self>) {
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
    fn step(&self, dt: f64) -> bool {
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
fn format_seconds(s: f64) -> String {
    if s < 60.0 { format!("{s:.1} s") } else { format_spent(s as u64) }
}

/// An error from the file code reads as a sentence: capital first, full stop at the end.
fn sentence(text: &str) -> String {
    let mut chars = text.trim().chars();
    let mut out: String = chars.next().map(|c| c.to_uppercase().collect()).unwrap_or_default();
    out.push_str(chars.as_str());
    if !out.ends_with(['.', '!', '?', ')']) {
        out.push('.');
    }
    out
}

/// "1 layer", "3 layers".
fn layers_text(n: usize) -> String {
    if n == 1 { "1 layer".into() } else { format!("{n} layers") }
}

fn install_file_status_style() {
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

/// Some GTK themes (KDE's Breeze: `window.csd { border-radius: 5px 5px 0 0 }`) round only the
/// top corners, because they expect a title bar on top and a square status area below. inku is
/// canvas edge to edge, so on those themes the bottom corners get the same radius as the top.
/// Themes that already round every corner (GTK's own, Adwaita) are left alone.
fn round_bottom_corners(window: &gtk::ApplicationWindow) {
    const CSS: &str = "
window.csd.ink-round-bottom:not(.maximized):not(.fullscreen):not(.tiled):not(.tiled-top):not(.tiled-bottom):not(.tiled-left):not(.tiled-right) {
    border-bottom-left-radius: 5px;
    border-bottom-right-radius: 5px;
}
";
    if let Some(display) = gdk::Display::default() {
        let provider = gtk::CssProvider::new();
        provider.load_from_string(CSS);
        gtk::style_context_add_provider_for_display(&display, &provider, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
    }
    let Some(settings) = gtk::Settings::default() else { return };
    let apply = {
        let window = window.downgrade();
        move |settings: &gtk::Settings| {
            let Some(window) = window.upgrade() else { return };
            let theme = settings.gtk_theme_name().map(|t| t.to_lowercase()).unwrap_or_default();
            if theme.starts_with("breeze") {
                window.add_css_class("ink-round-bottom");
            } else {
                window.remove_css_class("ink-round-bottom");
            }
        }
    };
    apply(&settings);
    settings.connect_gtk_theme_name_notify(apply);
}

struct App {
    window: gtk::ApplicationWindow,
    canvas: InkCanvas,
    file_status: Rc<FileStatus>,
    busy: Cell<bool>,
    force_close: Cell<bool>,
    last_dir: RefCell<Option<gio::File>>,
    /// The folder the drawing on the canvas was saved to with the file chooser (this session
    /// only; an open or a new canvas forgets it). Ctrl+S then saves a new, freshly named copy
    /// there without asking (Ctrl+Shift+S always asks).
    save_folder: RefCell<Option<PathBuf>>,
    /// A save to `save_folder` without the file chooser is running in the background.
    quick_saving: Cell<bool>,
    /// Ctrl+S was pressed again during that save: save once more when it is done.
    save_again: Cell<bool>,
    /// Name of the drawing on the canvas (three words, unless it came from an odd file name).
    name: RefCell<DrawingName>,
    /// The tool dock; kept here so it lives as long as the window.
    dock: Dock,
    /// Seconds of unsaved work on the drawing now on the canvas: back to zero when it is saved,
    /// opened or created.
    spent_secs: Cell<u64>,
    /// When the user last did anything in the window (the clock only runs while they do).
    last_activity: Cell<Instant>,
    /// The performance readout shown in the title (empty when it is switched off).
    perf_text: RefCell<String>,
    /// User preference for showing the performance readout in the title.
    performance_in_title: Cell<bool>,
    /// User preference for adding the app version to the title.
    show_version_in_title: Cell<bool>,
    /// The title as last set: it is only set again when it really changes.
    last_title: RefCell<String>,
    /// The same information, small and translucent in the corner of the window (there is no
    /// title bar to show it in).
    title_label: gtk::Label,
    /// The togglable performance overlay (see perf_hud.rs).
    perf_hud: Rc<perf_hud::PerfHud>,
    /// The window shape from Settings the window has now (picking another resizes it).
    window_ratio: Cell<(u32, u32)>,
}

impl App {
    fn update_title(&self) {
        // Short separators: the title is read at a glance, and every character costs width.
        const SEP: &str = " · ";
        let name = self.name.borrow().title().to_string();
        // Saved or not, first: a filled dot while there are unsaved changes, a hollow one when
        // saved (both the same width, so the rest does not shift).
        let dirty = if self.canvas.is_dirty() { "• " } else { "◦ " };
        let tool = self.canvas.tool_label().map_or(String::new(), |t| format!(" [{t}]"));
        let spent = format_spent(self.spent_secs.get());
        let perf = self.perf_text.borrow();
        let perf = if self.performance_in_title.get() && !perf.is_empty() { format!("{SEP}{perf}") } else { String::new() };
        let (cw, ch) = self.canvas.canvas_size();
        // 100% = the whole canvas just fits the window.
        let zoom = self.canvas.zoom_percent().map_or(String::new(), |p| {
            if p >= 10.0 { format!(" {p:.0}%") } else { format!(" {p:.1}%") }
        });
        let north = north_arrow(self.canvas.view_angle(), self.canvas.mirrored());
        let mirror = match self.canvas.mirrored() {
            (false, false) => "",
            (true, false) => " ↔",
            (false, true) => " ↕",
            (true, true) => " ↔↕",
        };
        let layer = self.canvas.active_layer_name().map_or(String::new(), |n| format!("{SEP}{n}"));
        let shown = format!("{dirty}{name}{tool}{layer}{SEP}{cw}×{ch}{SEP}{north}{zoom}{mirror}{SEP}{spent}{perf}");
        let app_name = if self.show_version_in_title.get() {
            format!("inku v{}", env!("CARGO_PKG_VERSION"))
        } else {
            "inku".to_string()
        };
        let title = format!("{shown}{SEP}{app_name}");
        if *self.last_title.borrow() != title {
            self.window.set_title(Some(&title)); // full text for the task bar and window switcher
            self.title_label.set_text(&title); // clipped in-window copy keeps WindowControls visible
            self.title_label.set_tooltip_text(Some(&title)); // full text remains available on hover
            *self.last_title.borrow_mut() = title;
        }
    }

    fn remember_dir(&self, file: &gio::File) {
        *self.last_dir.borrow_mut() = file.parent();
        if let Some(path) = self.last_dir.borrow().as_ref().and_then(|dir| dir.path()) {
            settings::set_last_save_folder(Some(&path));
        }
    }

    /// The folder Ctrl+S saves to without asking, if there is one (and it is still there).
    fn quick_save_folder(&self) -> Option<PathBuf> {
        self.save_folder.borrow().clone().filter(|d| d.is_dir())
    }

    fn dialog(&self, title: &str, initial_name: Option<&str>) -> gtk::FileDialog {
        let filter = gtk::FileFilter::new();
        filter.set_name(Some("JPEG XL image (*.jxl)"));
        filter.add_suffix("jxl");
        filter.add_mime_type("image/jxl");
        let filters = gio::ListStore::new::<gtk::FileFilter>();
        filters.append(&filter);
        let d = gtk::FileDialog::builder()
            .title(title)
            .modal(true)
            .filters(&filters)
            .default_filter(&filter)
            .build();
        if let Some(n) = initial_name {
            d.set_initial_name(Some(n));
        }
        if let Some(dir) = self.last_dir.borrow().as_ref() {
            d.set_initial_folder(Some(dir));
        }
        d
    }

    /// Ask before something replaces or throws away work (see `Ask`). Resolves once the card
    /// is answered; closing it any other way (Esc, the compositor) counts as `Answer::Keep`.
    async fn ask(&self, q: Ask<'_>) -> Answer {
        let slot: Rc<(Cell<Option<Answer>>, RefCell<Option<std::task::Waker>>)> = Rc::default();
        let win = build_ask(self, &q, {
            let slot = slot.clone();
            move |a| {
                if slot.0.get().is_none() {
                    slot.0.set(Some(a));
                    if let Some(w) = slot.1.borrow_mut().take() {
                        w.wake();
                    }
                }
            }
        });
        win.present();
        std::future::poll_fn(|cx| match slot.0.get() {
            Some(a) => std::task::Poll::Ready(a),
            None => {
                *slot.1.borrow_mut() = Some(cx.waker().clone());
                std::task::Poll::Pending
            }
        })
        .await
    }
}

/// How a question card is answered.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Answer {
    /// Leave everything as it is (Esc, closing the card).
    Keep,
    /// Save the drawing first, then go on (only offered when `Ask::save` is set).
    Save,
    /// Go ahead: discard, replace, quit.
    Go,
}

/// A question card: inku's own modal (dark, like the dock and the file card) in place of the
/// theme's plain alert, with symbols, colour for what is at stake, and key hints.
struct Ask<'a> {
    /// Red for losing work, amber for overwriting a file.
    danger: bool,
    title: &'a str,
    detail: &'a str,
    /// The safe button (focused, Esc): "Keep", "Cancel".
    keep: &'a str,
    /// The button that goes ahead, with its symbol: ("✕", "Discard").
    go: (&'a str, &'a str),
    /// Offer "Save first…" (Ctrl+S).
    save: bool,
    /// Show what is on the canvas: name, size, layers, time spent on it.
    facts: bool,
}

const ASK_CSS: &str = "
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
window.ink-ask check:checked { background-color: #8ab4f8; border-color: #8ab4f8; }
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
window.ink-ask button:focus-visible { outline: 2px solid alpha(#8ab4f8, 0.8); outline-offset: 1px; }
window.ink-ask .ink-ask-key {
    font-size: 10px; padding: 0 4px; border-radius: 4px; margin-left: 2px;
    border: 1px solid alpha(currentColor, 0.25); opacity: 0.6;
}
window.ink-ask button.ink-ask-save { background-color: #8ab4f8; color: #14161a; font-weight: 600; }
window.ink-ask button.ink-ask-save:hover { background-color: #a5c5fa; }
window.ink-ask.danger button.ink-ask-go { color: #ff8a95; background-color: alpha(white, 0.05); }
window.ink-ask.danger button.ink-ask-go:hover { background-color: alpha(#ff6575, 0.18); }
window.ink-ask.caution button.ink-ask-go { color: #f2c46d; background-color: alpha(white, 0.05); }
window.ink-ask.caution button.ink-ask-go:hover { background-color: alpha(#f2c46d, 0.18); }
";

/// A question card's content and its buttons: the body of `App::ask`'s window, and the
/// second page of the New canvas dialog.
struct AskCard {
    card: gtk::Box,
    keep: gtk::Button,
    save: Option<gtk::Button>,
    go: gtk::Button,
}

/// The column every card is laid out in.
fn ask_column() -> gtk::Box {
    let card = gtk::Box::new(gtk::Orientation::Vertical, 12);
    card.set_size_request(320, -1);
    card.set_margin_top(18);
    card.set_margin_bottom(14);
    card.set_margin_start(16);
    card.set_margin_end(16);
    card
}

/// Badge, title and one line of what it means, centred.
fn ask_head(glyph: &str, title: &str, detail: &str) -> gtk::Box {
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
fn ask_button(label: &str, key: Option<&str>) -> gtk::Button {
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
fn ask_window(app: &App, title: &str, tone: &str, child: &impl IsA<gtk::Widget>) -> gtk::Window {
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

fn ask_card(app: &App, q: &Ask) -> AskCard {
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
fn build_ask(app: &App, q: &Ask, answer: impl Fn(Answer) + 'static) -> gtk::Window {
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

/// Save before the drawing is replaced or the window closes. `Ok(true)`: saved, go on;
/// `Ok(false)`: the save was cancelled, so stop; `Err`: the save failed (nothing replaced).
async fn save_first(app: &Rc<App>) -> Result<bool, String> {
    match save_inner(app, false).await {
        Ok(Some(_)) => Ok(true),
        Ok(None) => Ok(false),
        Err(msg) => {
            log::error(format!("The drawing was not saved: {msg}"));
            Err(format!("{} The drawing was not saved, so it was not replaced", sentence(&msg).trim_end_matches('.')))
        }
    }
}

/// The suggested file name for the drawing: `art_<word-name>_<date>_<time>.jxl`.
fn default_name(name: &DrawingName) -> String {
    let stamp = glib::DateTime::now_local()
        .ok()
        .and_then(|d| d.format("%Y-%m-%d_%H-%M-%S").ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "undated".into());
    name.file_name(&stamp)
}

/// A cancelled dialog is not an error.
fn dismissed(e: &glib::Error) -> bool {
    e.matches(gtk::DialogError::Dismissed) || e.matches(gtk::DialogError::Cancelled)
}

// ---- save ------------------------------------------------------------------

/// Ctrl+S (`pick` false): the first time for a drawing, the file chooser; after that the same
/// file again, written in the background without asking, while drawing goes on. Ctrl+S again
/// during that save is not refused: it saves once more when the running save is done.
/// Ctrl+Shift+S (`pick` true): always the file chooser.
async fn save(app: Rc<App>, pick: bool) {
    if app.busy.get() {
        if !pick && app.quick_saving.get() {
            app.save_again.set(true);
            return;
        }
        app.file_status.blocked(FileAction::Save);
        return;
    }
    if app.canvas.is_transforming() {
        app.canvas.notice("Finish the transform first: Enter applies it, Esc cancels it");
        return;
    }
    let quick = !pick && app.quick_save_folder().is_some();
    if quick && !app.canvas.is_dirty() && !app.canvas.is_stroking() {
        app.canvas.notice("Already saved"); // another copy would be the same picture
        return;
    }
    app.busy.set(true);
    app.quick_saving.set(quick);
    app.save_again.set(false);
    let mut pick = pick;
    loop {
        if !wait_for_pen_up(&app).await {
            app.canvas.notice("Lift the pen to save");
            break;
        }
        if !pick && app.quick_save_folder().is_some() {
            app.file_status.begin(FileAction::Save, "Saving a new copy", "In the background — keep drawing");
        } else {
            app.file_status.begin(FileAction::Save, "Save drawing", "Choose where to save it in the file chooser…");
        }
        let result = save_inner(&app, pick).await;
        let worked = matches!(result, Ok(Some(_)));
        let outcome = match result {
            Ok(Some(saved)) => Outcome::Done(format!("Saved “{}”", saved.file_name), saved.summary),
            Ok(None) => Outcome::Cancelled("Save cancelled".into(), "Nothing was written.".into()),
            Err(msg) => {
                log::error(format!("The drawing was not saved: {msg}"));
                Outcome::Failed(
                    "The drawing was not saved".into(),
                    format!("{} Your drawing is still here, and no existing file was changed.", sentence(&msg)),
                )
            }
        };
        app.file_status.finish(outcome);
        // Ctrl+S pressed again meanwhile: the strokes since that snapshot go to the same file.
        if !(worked && app.save_again.replace(false) && app.canvas.is_dirty() && app.quick_save_folder().is_some()) {
            break;
        }
        pick = false;
        app.quick_saving.set(true);
    }
    app.quick_saving.set(false);
    app.save_again.set(false);
    app.busy.set(false);
}

/// Ctrl+S with the pen still down is not refused (the shortcut would be lost): the save waits
/// for the stroke to end and then saves the drawing with that stroke in it. False if the pen
/// stayed down for a minute.
async fn wait_for_pen_up(app: &Rc<App>) -> bool {
    let waited = Instant::now();
    while app.canvas.is_stroking() {
        if waited.elapsed() > Duration::from_secs(60) {
            return false;
        }
        glib::timeout_future(Duration::from_millis(16)).await;
    }
    true
}

/// What the card says after a save or an open worked.
struct Finished {
    file_name: String,
    summary: String,
}

/// "3 layers · 4096 × 4096 px · 12.4 MB".
fn file_summary(layers: usize, (w, h): (i64, i64), bytes: u64) -> String {
    format!("{} · {w} × {h} px · {}", layers_text(layers), io::human_bytes(bytes))
}

/// Save the drawing: as a new file (never over an old one) in the folder it was saved to this
/// session, or (`pick`, or no such folder yet) where the file chooser says. `Ok(None)`: the
/// user cancelled.
async fn save_inner(app: &Rc<App>, pick: bool) -> Result<Option<Finished>, String> {
    let folder = if pick { None } else { app.quick_save_folder() };
    let quick = folder.is_some();
    let path = match folder {
        Some(dir) => fresh_path(&dir, &default_name(&app.name.borrow())),
        None => match pick_save_path(app).await? {
            Some(path) => path,
            None => return Ok(None),
        },
    };
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();

    // Capture only shared tile references on the GTK thread. Full-resolution compositing,
    // layer extraction, encoding and verification all happen in the worker.
    let canvas::Export { image, state_id, document_id } = app.canvas.export();
    // The time up to this snapshot is what the file saves; time spent while it is written is new
    // unsaved work and stays on the clock.
    let spent_at_export = app.spent_secs.get();
    let (w, h) = image.dimensions();
    let layers = image.layer_count();
    let save_ticket = io::begin_save(&path);
    let progress = Arc::new(io::Progress::default());
    app.file_status.working(&format!("Saving “{file_name}”"), progress.clone());
    // Low priority, on its own pool: the pen keeps the CPU while the file is written.
    let written = gio::spawn_blocking(move || compute::background(|| io::save_jxl_shared_with_ticket(save_ticket, image, &progress)))
        .await
        .map_err(|_| "The save worker crashed; nothing was written".to_string())
        .and_then(|r| r);
    let bytes = match written {
        Ok(bytes) => bytes,
        Err(msg) if quick => {
            // The next Ctrl+S asks where to save again.
            *app.save_folder.borrow_mut() = None;
            return Err(format!("{} Ctrl+S asks where to save next time", sentence(&msg)));
        }
        Err(msg) => return Err(msg),
    };

    if app.canvas.mark_saved(document_id, state_id) {
        app.spent_secs.set(app.spent_secs.get().saturating_sub(spent_at_export));
        if !quick {
            // The drawing now carries the name of its file, and Ctrl+S saves its next copies
            // in the same folder.
            *app.name.borrow_mut() = DrawingName::from_file_name(&file_name);
            app.remember_dir(&gio::File::for_path(&path));
            *app.save_folder.borrow_mut() = path.parent().map(Path::to_path_buf);
        }
    }
    app.update_title();
    let summary = format!("{} · verified", file_summary(layers, (w as i64, h as i64), bytes));
    Ok(Some(Finished { file_name, summary }))
}

/// `dir/name`, or, if a file of that name is already there, `dir/<stem>_2.jxl` and so on:
/// a save without the file chooser never replaces a file.
fn fresh_path(dir: &Path, name: &str) -> PathBuf {
    let first = dir.join(name);
    if !first.exists() {
        return first;
    }
    let stem = name.strip_suffix(".jxl").unwrap_or(name);
    (2..).map(|n| dir.join(format!("{stem}_{n}.jxl"))).find(|p| !p.exists()).expect("a free name")
}

/// The file chooser for a save, on a fresh name in the last folder used. Always ends in `.jxl`.
/// Replacing a file is always confirmed in a modal: the chooser's own, or ours when `.jxl` had
/// to be added (the chooser asked about another name). `Ok(None)`: cancelled.
async fn pick_save_path(app: &Rc<App>) -> Result<Option<PathBuf>, String> {
    let suggested = default_name(&app.name.borrow());
    let file = match app.dialog("Save drawing", Some(&suggested)).save_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let mut path = file.path().ok_or("Please choose a folder on a local disk")?;

    // Always end up with a .jxl file; if we had to add the extension, the file chooser's own
    // "replace existing file?" question was about a different name, so ask again.
    if path.extension().map_or(true, |e| !e.eq_ignore_ascii_case("jxl")) {
        let mut s = path.into_os_string();
        s.push(".jxl");
        path = PathBuf::from(s);
        if path.exists() {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            app.file_status.waiting(&format!("“{name}” already exists — waiting for your answer…"));
            let title = format!("Replace “{name}”?");
            let q = Ask {
                danger: false,
                title: &title,
                detail: "A file with that name already exists; replacing overwrites it.",
                keep: "Cancel",
                go: ("⟳", "Replace"),
                save: false,
                facts: false,
            };
            if app.ask(q).await != Answer::Go {
                return Ok(None);
            }
        }
    }
    Ok(Some(path))
}

// ---- open ------------------------------------------------------------------

async fn open(app: Rc<App>) {
    if app.busy.get() {
        app.file_status.blocked(FileAction::Open);
        return;
    }
    if app.canvas.is_drawing() {
        app.canvas.notice("Finish the current stroke before opening a file");
        return;
    }
    app.busy.set(true);
    app.file_status.begin(FileAction::Open, "Open drawing", "Choose a JPEG XL file in the file chooser…");
    let result = open_inner(&app).await;
    app.busy.set(false);
    let outcome = match result {
        Ok(Some((done, None))) => Outcome::Done(format!("Opened “{}”", done.file_name), done.summary),
        Ok(Some((done, Some(warning)))) => {
            Outcome::Warning(format!("Opened “{}”, with a problem", done.file_name), format!("{} {}", done.summary, sentence(&warning)))
        }
        Ok(None) => Outcome::Cancelled("Open cancelled".into(), "The drawing on the canvas is unchanged.".into()),
        Err(msg) => {
            log::error(format!("The drawing could not be opened: {msg}"));
            Outcome::Failed(
                "The drawing could not be opened".into(),
                format!("{} The drawing on the canvas is unchanged.", sentence(&msg)),
            )
        }
    };
    app.file_status.finish(outcome);
}

async fn open_inner(app: &Rc<App>) -> Result<Option<(Finished, Option<String>)>, String> {
    let file = match app.dialog("Open drawing", None).open_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let path = file.path().ok_or("Please choose a file on a local disk")?;
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();

    if app.canvas.is_dirty() {
        app.file_status.waiting("The drawing has unsaved changes — waiting for your answer…");
        let q = Ask {
            danger: true,
            title: "Discard unsaved changes?",
            detail: &format!("Opening “{file_name}” replaces the drawing, and its unsaved changes are lost."),
            keep: "Keep",
            go: ("✕", "Discard"),
            save: true,
            facts: true,
        };
        match app.ask(q).await {
            Answer::Keep => return Ok(None),
            Answer::Save => {
                if !save_first(app).await? {
                    return Ok(None);
                }
            }
            Answer::Go => {}
        }
    }

    // Decode off the main thread; the current drawing is untouched unless this succeeds.
    let progress = Arc::new(io::Progress::default());
    app.file_status.working(&format!("Opening “{file_name}”"), progress.clone());
    let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    let p = path.clone();
    let worker = progress.clone();
    let loaded = gio::spawn_blocking(move || compute::background(|| io::load_jxl_with(&p, &worker)))
        .await
        .map_err(|_| "The open worker crashed".to_string())??;

    // Building the canvas happens here, on the GTK thread: say so, and let the card draw first.
    let layers = loaded.data.layers.len();
    let (w, h) = (loaded.data.w as i64, loaded.data.h as i64);
    progress.step(1.0, format!("Placing {} on the canvas", layers_text(layers)));
    glib::timeout_future(Duration::from_millis(40)).await;
    app.canvas.open_document(loaded.data);
    app.spent_secs.set(0); // a different drawing: the clock starts again
    app.remember_dir(&file);
    *app.save_folder.borrow_mut() = None; // Ctrl+S asks once where this drawing goes
    // The drawing takes the name its file carries (three words, or just the file's own name).
    let name = path.file_name().map(|n| DrawingName::from_file_name(&n.to_string_lossy()));
    *app.name.borrow_mut() = name.unwrap_or_else(DrawingName::random);
    app.update_title();
    let summary = file_summary(layers, (w, h), bytes);
    Ok(Some((Finished { file_name, summary }, loaded.warning)))
}

// ---- new -------------------------------------------------------------------

/// `answered`: the unsaved-changes question was already answered (in the New canvas dialog).
async fn new_file(app: Rc<App>, size: Option<(i32, i32)>, answered: Option<Answer>) {
    if app.busy.get() {
        app.file_status.blocked(FileAction::New);
        return;
    }
    if app.canvas.is_drawing() {
        app.canvas.notice("Finish the current stroke before creating a new canvas");
        return;
    }
    app.busy.set(true); // a second Ctrl+N while the dialog is open must not stack another
    let (w, h) = size.unwrap_or_else(settings::canvas_size);
    let go = if app.canvas.is_dirty() {
        app.file_status.begin(FileAction::New, "New canvas", "The drawing has unsaved changes — waiting for your answer…");
        let detail = format!("A blank {w} × {h} px canvas replaces the drawing, and its unsaved changes are lost.");
        let q = Ask {
            danger: true,
            title: "Discard unsaved changes?",
            detail: &detail,
            keep: "Keep",
            go: ("✕", "Discard"),
            save: true,
            facts: true,
        };
        let answer = match answered {
            Some(a) => a,
            None => app.ask(q).await,
        };
        match answer {
            Answer::Keep => Ok(false),
            Answer::Save => save_first(&app).await,
            Answer::Go => Ok(true),
        }
    } else {
        Ok(true)
    };
    let go = match go {
        Ok(go) => go,
        Err(msg) => {
            app.file_status.finish(Outcome::Failed("No new canvas".into(), format!("{msg}. The drawing is still here.")));
            app.busy.set(false);
            return;
        }
    };
    if go {
        app.canvas.new_blank(w, h, true);
        app.spent_secs.set(0);
        *app.save_folder.borrow_mut() = None;
        *app.name.borrow_mut() = DrawingName::random(); // a new canvas is a new drawing
        app.update_title();
        app.file_status.begin(FileAction::New, "", "");
        let name = app.name.borrow().title().to_string();
        app.file_status.finish(Outcome::Done(format!("New canvas “{name}”"), format!("{w} × {h} px · blank, not saved yet")));
    } else {
        app.file_status.finish(Outcome::Cancelled("New canvas cancelled".into(), "The drawing on the canvas is unchanged.".into()));
    }
    app.busy.set(false);
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// What a size field shows right now, even if the number was typed and not confirmed yet.
fn typed(sb: &gtk::SpinButton) -> i32 {
    calc::eval_from(&sb.text(), sb.value())
        .map(|v| v.round())
        .filter(|v| *v >= 1.0)
        .map_or_else(|| sb.value_as_int(), |v| v.min(io::MAX_DIM as f64) as i32)
}

fn ratio_text(w: i32, h: i32) -> String {
    let g = gcd(w, h);
    let mp = w as f64 * h as f64 / 1e6;
    format!("Ratio {}:{} ({:.2}) · {mp:.1} megapixels", w / g, h / g, w as f64 / h.max(1) as f64)
}

/// What is wrong with a size field, if anything: an error blocks Create, a warning only says
/// what will happen to the number.
enum SizeCheck {
    Fine,
    Warning(String),
    Error(String),
}

fn check_size(what: &str, sb: &gtk::SpinButton) -> SizeCheck {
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
enum SizeCard {
    New,
    Default,
}

/// Ctrl+Shift+N: ask for the canvas size (width, height, the ratio shown for information).
fn new_sized(app: Rc<App>) {
    size_card(app, SizeCard::New);
}

/// The size card. `SizeCard::New` makes the canvas (asking first about unsaved changes, on a
/// second page); `SizeCard::Default` only stores the size for new canvases.
fn size_card(app: Rc<App>, purpose: SizeCard) {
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

// ---- window ----------------------------------------------------------------

/// F11: in and out of fullscreen. (The canvas refits an untouched view by itself.)
fn toggle_fullscreen(window: &gtk::ApplicationWindow) {
    if window.is_fullscreen() {
        window.unfullscreen();
    } else {
        window.fullscreen();
    }
}

/// Refresh rate of the screen the window is on, in Hz, if the system says.
fn refresh_hz(window: &gtk::ApplicationWindow) -> Option<f64> {
    let surface = window.surface()?;
    let monitor = surface.display().monitor_at_surface(&surface)?;
    let mhz = monitor.refresh_rate();
    (mhz > 0).then(|| mhz as f64 / 1000.0)
}

/// Monitor facts for the diagnostic log (size, refresh rate, scale), once the window has one.
fn log_display(window: &gtk::ApplicationWindow) {
    let Some(surface) = window.surface() else { return };
    let Some(monitor) = surface.display().monitor_at_surface(&surface) else { return };
    let size = monitor.geometry();
    let hz = refresh_hz(window).map_or("unknown refresh".to_string(), |hz| format!("{hz:.0} Hz"));
    log::fact("display", format!("{}x{} px, {hz}, scale {:.2}", size.width(), size.height(), monitor.scale()));
    log::fact("gtk", format!("{}.{}.{}", gtk::major_version(), gtk::minor_version(), gtk::micro_version()));
    if let Some(renderer) = window.renderer() {
        log::fact("gsk_renderer", renderer.type_().name().to_string());
    }
}

/// An arrow pointing where the top of the canvas is on screen (↑ when upright), to the nearest
/// eighth of a turn. `angle` is the view's roll in degrees, clockwise; a top-bottom mirror
/// turns the canvas's top downwards first (a left-right one does not move it).
fn north_arrow(angle: f64, (_, flip_y): (bool, bool)) -> char {
    const ARROWS: [char; 8] = ['↑', '↗', '→', '↘', '↓', '↙', '←', '↖'];
    let bearing = if flip_y { angle + 180.0 } else { angle };
    ARROWS[((bearing / 45.0).round() as i64).rem_euclid(8) as usize]
}

/// The title bar stays faint until the pointer is over it. The fade is stepped on the frame
/// clock by real frame time (a CSS transition only advanced when something else redrew, so it
/// stuttered along with the pointer), and the tick runs only while it is fading.
fn fade_on_hover(widget: &gtk::Widget) {
    const FAINT: f64 = 0.4;
    const IN_SECS: f64 = 0.12;
    const OUT_SECS: f64 = 0.4;
    struct Fade {
        /// 0 = faint, 1 = full; eased into the opacity.
        t: Cell<f64>,
        hovered: Cell<bool>,
        last_us: Cell<i64>,
        tick: RefCell<Option<gtk::TickCallbackId>>,
    }
    let fade = Rc::new(Fade { t: Cell::new(0.0), hovered: Cell::new(false), last_us: Cell::new(0), tick: RefCell::new(None) });
    widget.set_opacity(FAINT);
    let start = {
        let fade = fade.clone();
        move |widget: &gtk::Widget, hovered: bool| {
            fade.hovered.set(hovered);
            if fade.tick.borrow().is_some() {
                return;
            }
            fade.last_us.set(0);
            let f = fade.clone();
            let id = widget.add_tick_callback(move |widget, clock| {
                let now = clock.frame_time();
                let dt = if f.last_us.get() == 0 { 0.0 } else { (now - f.last_us.get()) as f64 / 1e6 };
                f.last_us.set(now);
                let (goal, secs) = if f.hovered.get() { (1.0, IN_SECS) } else { (0.0, OUT_SECS) };
                let step = (dt / secs).min(1.0);
                let t = f.t.get();
                let t = if goal > t { (t + step).min(goal) } else { (t - step).max(goal) };
                f.t.set(t);
                let eased = t * t * (3.0 - 2.0 * t);
                widget.set_opacity(FAINT + (1.0 - FAINT) * eased);
                if t == goal {
                    f.tick.borrow_mut().take();
                    glib::ControlFlow::Break
                } else {
                    glib::ControlFlow::Continue
                }
            });
            *fade.tick.borrow_mut() = Some(id);
        }
    };
    let motion = gtk::EventControllerMotion::new();
    {
        let start = start.clone();
        motion.connect_enter(move |m, _, _| start(&m.widget().unwrap(), true));
    }
    motion.connect_leave(move |m| start(&m.widget().unwrap(), false));
    widget.add_controller(motion);
}

/// Height of the (invisible) title bar strip along the top edge, which moves the window.
const TITLEBAR_HEIGHT: i32 = 34;

fn build_ui(gtk_app: &gtk::Application) {
    // A benchmark runs on the default settings (in memory only) unless asked otherwise.
    if bench::requested().is_some() && !bench::user_settings() {
        settings::init_defaults();
    } else {
        settings::init();
    }
    log::set_enabled(settings::diagnostic_log()); // before the GPU thread starts, to catch its messages
    crate::gpu::initialize_async();
    install_file_status_style();
    let canvas = InkCanvas::new();
    canvas.set_tool_settings(settings::load_tool_settings());
    let dock = Dock::new(&canvas); // the canvas, with the tool dock over its edge

    // ---- window chrome without a title bar ----
    // The canvas fills the whole window. A zero-height widget stands in as the titlebar: GTK
    // still draws its client-side border and shadow and keeps the resize edges, but there is no
    // bar. A `WindowHandle` across the whole top edge, as tall as a title bar would be, gives
    // dragging, double-click to maximise and the window menu exactly where a title bar would
    // have them. In it: the window's title and data, centred and in full, without a
    // background, and the minimise / maximise / close buttons (which follow the desktop's
    // button layout) at the right.
    let title_label = gtk::Label::new(None);
    title_label.add_css_class("ink-wintitle");
    // Long drawing names and status text must never push the system window buttons off-screen.
    // Ellipsize the in-window copy; the full title remains available in the task switcher/title.
    title_label.set_ellipsize(gtk::pango::EllipsizeMode::End);
    title_label.set_width_chars(1); // small minimum so WindowControls always keep their space
    title_label.set_max_width_chars(64);
    title_label.set_hexpand(true);
    title_label.set_halign(gtk::Align::Fill);
    title_label.set_xalign(0.5);
    let controls = gtk::WindowControls::new(gtk::PackType::End);
    controls.set_hexpand(false);
    controls.set_halign(gtk::Align::End);
    let strip = gtk::CenterBox::new();
    strip.set_hexpand(true);
    strip.set_center_widget(Some(&title_label));
    strip.set_end_widget(Some(&controls));
    let handle = gtk::WindowHandle::new();
    handle.add_css_class("ink-winbar");
    handle.set_child(Some(&strip));
    handle.set_height_request(TITLEBAR_HEIGHT);
    handle.set_halign(gtk::Align::Fill);
    handle.set_valign(gtk::Align::Start);
    fade_on_hover(handle.upcast_ref());
    let root = gtk::Overlay::new();
    root.set_child(Some(dock.widget()));
    root.add_overlay(&handle);
    let file_status = FileStatus::new();
    root.add_overlay(&file_status.widget);
    // Over the canvas, under nothing: it takes no input, so the pen goes straight through it.
    let perf_hud = perf_hud::PerfHud::new();
    root.add_overlay(&perf_hud.widget);
    perf_hud.set_visible(settings::performance_overlay());

    // The window opens in the shape set in Settings (4:3 unless changed), at a modest size.
    // (A benchmark always runs in the same window.)
    let (win_w, win_h) = if bench::requested().is_some() { (1280, 800) } else { settings::window_size(settings::window_ratio()) };
    let window = gtk::ApplicationWindow::builder()
        .application(gtk_app)
        .title("inku")
        .default_width(win_w)
        .default_height(win_h)
        .child(&root)
        .build();
    if bench::requested().is_some() {
        bench::lock_input(&window); // first, before any other controller of the window
    }
    window.set_titlebar(Some(&gtk::Box::new(gtk::Orientation::Horizontal, 0)));
    window.set_overflow(gtk::Overflow::Hidden); // the content follows the window's rounded corners
    round_bottom_corners(&window);
    // Fullscreen is all canvas.
    {
        let handle = handle.clone();
        window.connect_fullscreened_notify(move |w| handle.set_visible(!w.is_fullscreen()));
    }

    let app = Rc::new(App {
        window: window.clone(),
        canvas: canvas.clone(),
        file_status,
        busy: Cell::new(false),
        force_close: Cell::new(false),
        last_dir: RefCell::new(settings::last_save_folder().filter(|path| path.is_dir()).map(|path| gio::File::for_path(path))),
        save_folder: RefCell::new(None),
        quick_saving: Cell::new(false),
        save_again: Cell::new(false),
        name: RefCell::new(DrawingName::random()),
        dock,
        spent_secs: Cell::new(0),
        last_activity: Cell::new(Instant::now()),
        perf_text: RefCell::new(String::new()),
        performance_in_title: Cell::new(settings::performance_in_title()),
        show_version_in_title: Cell::new(settings::show_version_in_title()),
        last_title: RefCell::new(String::new()),
        title_label,
        perf_hud: perf_hud.clone(),
        window_ratio: Cell::new(settings::window_ratio()),
    });

    {
        let weak = Rc::downgrade(&app);
        app.dock.connect_settings_changed(move || {
            if let Some(app) = weak.upgrade() {
                app.performance_in_title.set(settings::performance_in_title());
                app.show_version_in_title.set(settings::show_version_in_title());
                app.perf_hud.set_visible(settings::performance_overlay());
                log::set_enabled(settings::diagnostic_log());
                app.update_title();
                // A new window shape shows at once, at the size it opens in at launch. A
                // maximised or fullscreen window is left alone (it would fight the desktop).
                let ratio = settings::window_ratio();
                if app.window_ratio.replace(ratio) != ratio && !app.window.is_maximized() && !app.window.is_fullscreen() {
                    let (w, h) = settings::window_size(ratio);
                    app.window.set_default_size(w, h);
                }
            }
        });
        let weak = Rc::downgrade(&app);
        app.dock.connect_canvas_size_request(move || {
            if let Some(app) = weak.upgrade() {
                size_card(app, SizeCard::Default);
            }
        });
    }

    // GPU initialisation is asynchronous so the window appears immediately. Once the device is
    // ready, one redraw invalidates the mip cache's backend signature and moves zoomed-out tiles
    // from the matching CPU fallback to GPU Lanczos3.
    {
        let weak = Rc::downgrade(&app);
        glib::timeout_add_local(Duration::from_millis(35), move || {
            let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
            if crate::gpu::initialization_finished() {
                if crate::gpu::supports_lanczos3() {
                    app.canvas.queue_draw();
                }
                glib::ControlFlow::Break
            } else {
                glib::ControlFlow::Continue
            }
        });
    }

    // ---- frame statistics (title bar) ----
    if perf::enabled() {
        // Count every frame GTK paints, on the frame clock's own time.
        window.connect_realize(|w| {
            if let Some(clock) = w.frame_clock() {
                clock.connect_after_paint(|c| perf::frame(c.frame_time()));
            }
        });
    }

    // ---- unsaved work time on the drawing (shown in the title; zero again on save/open/new) ----
    {
        // Any input in the window counts as activity (observed only: nothing is consumed).
        let activity = gtk::EventControllerLegacy::new();
        activity.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(&app);
        activity.connect_event(move |_, ev| {
            use gdk::EventType as E;
            if let (Some(app), true) = (
                weak.upgrade(),
                matches!(
                    ev.event_type(),
                    E::MotionNotify | E::ButtonPress | E::ButtonRelease | E::KeyPress | E::Scroll | E::TouchBegin | E::TouchUpdate
                ),
            ) {
                app.last_activity.set(Instant::now());
            }
            glib::Propagation::Proceed
        });
        window.add_controller(activity);

        // One tick a second: the clock runs while the window is in front and was used recently.
        let weak = Rc::downgrade(&app);
        glib::timeout_add_seconds_local(1, move || {
            let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
            if app.window.is_active() && app.last_activity.get().elapsed() < IDLE_AFTER {
                app.spent_secs.set(app.spent_secs.get() + 1);
            }
            app.update_title(); // only sets the title if something in it changed
            if log::enabled() {
                if !log::has_fact("display") {
                    log_display(&app.window);
                }
                app.canvas.log_snapshot();
                log::tick(); // samples memory now and then, writes only when something changed
            }
            glib::ControlFlow::Continue
        });

        // The performance readout is refreshed ten times a second (raw per-frame numbers, see perf.rs).
        if perf::enabled() {
            let weak = Rc::downgrade(&app);
            glib::timeout_add_local(std::time::Duration::from_millis(100), move || {
                let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
                let title_perf = app.performance_in_title.get();
                let hud_on = app.perf_hud.is_visible();
                if title_perf || hud_on {
                    let (now, hz) = (glib::monotonic_time(), refresh_hz(&app.window));
                    if title_perf {
                        *app.perf_text.borrow_mut() = perf::summary(now, hz);
                        app.update_title();
                    }
                    app.perf_hud.update(now, hz);
                }
                glib::ControlFlow::Continue
            });
        }
    }

    {
        let app = app.clone();
        canvas.connect_changed(move || app.update_title());
    }
    {
        // Zoom, roll and mirroring are in the title too (it is only set when its text changes).
        let app = app.clone();
        canvas.connect_view_changed(move || app.update_title());
    }
    app.update_title();

    // ---- keyboard ----
    let keys = gtk::EventControllerKey::new();
    let h_held = Rc::new(Cell::new(false)); // ignore key auto-repeat for the mirror toggle
    let f_held = Rc::new(Cell::new(false)); // ...and for fill (one key press = one undo step)
    let e_held = Rc::new(Cell::new(false)); // ...and for the pen/eraser switch
    let g_held = Rc::new(Cell::new(false)); // ...and for the selection tool
    let f11_held = Rc::new(Cell::new(false)); // ...and for fullscreen (one press = one toggle)
    // Keys that change no pixels: the view (pan, value, Home, mirror, fullscreen), the brush
    // size and the tool choice. They stay live while an effect is being set up, too.
    let harmless: Rc<dyn Fn(gdk::Key, bool, bool) -> bool> = {
        let (app, h_held, e_held, g_held, f11_held) =
            (app.clone(), h_held.clone(), e_held.clone(), g_held.clone(), f11_held.clone());
        Rc::new(move |k, shift, ctrl| {
            match k {
                // [ and ]: brush smaller / bigger, with any modifier, because on some layouts
                // they are typed with AltGr, which can read as Ctrl.
                gdk::Key::bracketleft => app.canvas.nudge_brush(false),
                gdk::Key::bracketright => app.canvas.nudge_brush(true),
                gdk::Key::F11 => {
                    if !f11_held.replace(true) {
                        toggle_fullscreen(&app.window);
                    }
                }
                _ if ctrl => return false,
                gdk::Key::space => app.canvas.set_space(true),
                gdk::Key::m => app.canvas.set_value_view(true), // key repeat is harmless
                gdk::Key::n => app.canvas.set_frame_view(true), // (so is this one)
                gdk::Key::Home => app.canvas.reset_view(),
                gdk::Key::h => {
                    if !h_held.replace(true) {
                        app.canvas.flip(!shift); // H: left<->right, Shift+H: up<->down
                    }
                }
                gdk::Key::e => {
                    if !e_held.replace(true) {
                        app.canvas.toggle_tool();
                    }
                }
                gdk::Key::g => {
                    if !g_held.replace(true) {
                        app.canvas.toggle_lasso();
                    }
                }
                gdk::Key::b => app.canvas.select_blend(), // idempotent: key repeat is harmless
                gdk::Key::c => app.canvas.select_pen(), // pen brush; key repeat is harmless
                _ => return false,
            }
            true
        })
    };
    // Every key let go, whichever controller took its press. (GTK hands a key's release only to
    // the controller that handled its press and stops it there, so both must do this, or a key
    // taken by the effect controller would stay "held": H would flip once and never again.)
    let released: Rc<dyn Fn(gdk::Key)> = {
        let (app, h_held, f_held, e_held, g_held, f11_held) =
            (app.clone(), h_held.clone(), f_held.clone(), e_held.clone(), g_held.clone(), f11_held.clone());
        Rc::new(move |k| match k {
            gdk::Key::space => app.canvas.set_space(false),
            gdk::Key::m => app.canvas.set_value_view(false),
            gdk::Key::n => app.canvas.set_frame_view(false),
            gdk::Key::Shift_L | gdk::Key::Shift_R => app.canvas.set_shift(false),
            // Ctrl or Alt up ends a Ctrl+Alt+drag brush resize.
            gdk::Key::Control_L | gdk::Key::Control_R | gdk::Key::Alt_L | gdk::Key::Alt_R => app.canvas.end_resize(),
            gdk::Key::h => h_held.set(false),
            gdk::Key::f => f_held.set(false),
            gdk::Key::e => e_held.set(false),
            gdk::Key::g => g_held.set(false),
            gdk::Key::F11 => f11_held.set(false),
            _ => {}
        })
    };
    {
        // While an effect is up, its bar's sliders may hold the focus, and a slider eats Home
        // (and would eat the rest on the way): take the harmless keys first. A number box being
        // typed in and the effect list keep their keys.
        let effect_keys = gtk::EventControllerKey::new();
        effect_keys.set_propagation_phase(gtk::PropagationPhase::Capture);
        let (app, harmless) = (app.clone(), harmless.clone());
        effect_keys.connect_key_pressed(move |_, key, _, mods| {
            if !app.canvas.is_effect_active() {
                return glib::Propagation::Proceed;
            }
            let typing = gtk::prelude::GtkWindowExt::focus(&app.window)
                .is_some_and(|f| f.is::<gtk::Text>() || f.ancestor(gtk::Popover::static_type()).is_some());
            let ctrl = mods.contains(gdk::ModifierType::CONTROL_MASK);
            let shift = mods.contains(gdk::ModifierType::SHIFT_MASK);
            if !typing && harmless(key.to_lower(), shift, ctrl) {
                return glib::Propagation::Stop;
            }
            glib::Propagation::Proceed
        });
        // (Not gated on the effect: it may end while the key is still down.)
        let released = released.clone();
        effect_keys.connect_key_released(move |_, key, _, _| released(key.to_lower()));
        window.add_controller(effect_keys);
    }
    {
        let (app, f_held, harmless) = (app.clone(), f_held.clone(), harmless.clone());
        keys.connect_key_pressed(move |_, key, _, mods| {
            let ctrl = mods.contains(gdk::ModifierType::CONTROL_MASK);
            let shift = mods.contains(gdk::ModifierType::SHIFT_MASK);
            let k = key.to_lower();

            // Non-modal dock panels are explicitly dismissible. Handle Escape before tool/edit
            // shortcuts so a stray popup can never trap input or leave a stale pointer grab.
            if k == gdk::Key::Escape && app.dock.dismiss_popovers() {
                return glib::Propagation::Stop;
            }
            // An error or warning card from a save or an open stays until read: Esc clears it.
            if k == gdk::Key::Escape && app.file_status.dismiss_sticky() {
                return glib::Propagation::Stop;
            }

            // The keys that touch no pixels (view, brush size, tool choice) work everywhere.
            if harmless(k, shift, ctrl) {
                return glib::Propagation::Stop;
            }
            // An effect is being set up (its bar is up): nothing else here may draw or edit. Keys
            // go on to the bar's own fields, whose Enter and Esc apply and cancel it.
            if app.canvas.is_effect_active() {
                return glib::Propagation::Proceed;
            }

            if matches!(k, gdk::Key::Shift_L | gdk::Key::Shift_R) {
                app.canvas.set_shift(true); // free scaling, at once (any modifiers)
                return glib::Propagation::Proceed;
            }

            if ctrl {
                // Saving, opening and starting anew would see the drawing with a hole in it.
                if matches!(k, gdk::Key::s | gdk::Key::e | gdk::Key::n) && app.canvas.is_transforming() {
                    app.canvas.notice("Finish the transform first: Enter applies it, Esc cancels it");
                    return glib::Propagation::Stop;
                }
                match k {
                    gdk::Key::t => app.canvas.begin_transform(),
                    gdk::Key::c => app.canvas.copy_selection(false),
                    gdk::Key::x => app.canvas.copy_selection(true),
                    gdk::Key::v => app.canvas.paste(),
                    gdk::Key::z if shift => app.canvas.redo(),
                    gdk::Key::z => app.canvas.undo(),
                    gdk::Key::y => app.canvas.redo(),
                    gdk::Key::a => app.canvas.select_all(),
                    gdk::Key::d => app.canvas.deselect(),
                    gdk::Key::s => {
                        glib::spawn_future_local(save(app.clone(), shift)); // Shift: save as
                    }
                    gdk::Key::e => {
                        glib::spawn_future_local(open(app.clone()));
                    }
                    gdk::Key::n if shift => new_sized(app.clone()),
                    gdk::Key::n => {
                        glib::spawn_future_local(new_file(app.clone(), None, None));
                    }
                    _ => return glib::Propagation::Proceed,
                }
                return glib::Propagation::Stop;
            }

            match k {
                gdk::Key::Return | gdk::Key::KP_Enter | gdk::Key::ISO_Enter => {
                    if !app.canvas.commit_transform() {
                        return glib::Propagation::Proceed; // not ours: dialogs and fields use Enter
                    }
                }
                gdk::Key::Escape => {
                    if !app.canvas.cancel_frame() && !app.canvas.cancel_transform() && !app.canvas.cancel_picking() {
                        return glib::Propagation::Proceed;
                    }
                }
                gdk::Key::f => {
                    if !f_held.replace(true) {
                        app.canvas.fill();
                    }
                }
                _ => return glib::Propagation::Proceed,
            }
            glib::Propagation::Stop
        });
    }
    {
        let released = released.clone();
        keys.connect_key_released(move |_, key, _, _| released(key.to_lower()));
    }
    window.add_controller(keys);
    {
        // A key released while another window had the focus never reaches us: without this,
        // Space would stay "held" (and E, G... would stay deaf to key repeat) until pressed again.
        let (app, h_held, f_held, e_held, g_held, f11_held) =
            (app.clone(), h_held.clone(), f_held.clone(), e_held.clone(), g_held.clone(), f11_held.clone());
        window.connect_is_active_notify(move |w| {
            // Keys: both ways. A key let go in another window never reaches us.
            app.canvas.set_space(false);
            app.canvas.set_shift(false);
            app.canvas.set_value_view(false);
            for held in [&h_held, &f_held, &e_held, &g_held, &f11_held] {
                held.set(false);
            }
            if w.is_active() {
                app.dock.window_activated();
                // Coming back must not touch the pointer: the window is very often activated BY
                // the pen touching the canvas, and ending "whatever was half done" here ended
                // that very stroke, so the first stroke after switching apps was cut short and
                // the rest of it lost. A gesture whose release really went elsewhere is caught
                // by the canvas itself (the next event no longer has the button held).
                return;
            }
            // Leaving: whatever the pointer was in the middle of may never be finished here, or
            // the canvas (and with it the colour wheel, which waits for it to be idle) would
            // stay stuck.
            app.canvas.cancel_picking();
            app.canvas.reset_input();
            app.dock.reset_transient();
        });
    }

    // ---- focus on hover ----
    {
        // Pen or mouse over the window while another app has the focus: ask the desktop for it,
        // so shortcuts (undo, space-pan, tool keys...) work the moment the pen is back. Pointer
        // and pen input reach the canvas either way; only the keyboard follows the focus. Asked
        // once per visit (the compositor decides; KWin may only highlight the task instead), and
        // never while one of our dialogs or a file chooser is up.
        let hover = gtk::EventControllerMotion::new();
        hover.set_propagation_phase(gtk::PropagationPhase::Capture);
        let asked = Rc::new(Cell::new(false));
        let ask = {
            let (app, asked) = (Rc::downgrade(&app), asked.clone());
            move || {
                let Some(app) = app.upgrade() else { return };
                if app.window.is_active() || asked.get() || app.busy.get() || !settings::focus_on_hover() {
                    return;
                }
                let others = gtk::Window::list_toplevels()
                    .iter()
                    .filter_map(|w| w.downcast_ref::<gtk::Window>().cloned())
                    .any(|w| w != *app.window.upcast_ref::<gtk::Window>() && w.is_visible());
                if others {
                    return;
                }
                asked.set(true);
                app.window.present();
            }
        };
        let ask = Rc::new(ask);
        {
            let ask = ask.clone();
            hover.connect_enter(move |_, _, _| ask());
        }
        hover.connect_motion(move |_, _, _| ask());
        {
            let asked = asked.clone();
            hover.connect_leave(move |_| asked.set(false)); // next visit may ask again
        }
        window.add_controller(hover);
        window.connect_is_active_notify(move |w| {
            if !w.is_active() {
                asked.set(false);
            }
        });
    }

    // ---- closing ----
    {
        // The colour wheel panel is taken out of the overlay before the window goes.
        let app = app.clone();
        window.connect_close_request(move |_| {
            app.dock.teardown();
            settings::flush();
            glib::Propagation::Proceed
        });
    }
    // ...and with unsaved work
    {
        let app = app.clone();
        window.connect_close_request(move |_| {
            if app.force_close.get() || !app.canvas.is_dirty() {
                return glib::Propagation::Proceed;
            }
            let app = app.clone();
            glib::spawn_future_local(async move {
                // A save already running can't be joined by another: then only quit or stay.
                let can_save = !app.busy.get() && !app.canvas.is_drawing();
                let q = Ask {
                    danger: true,
                    title: "Quit without saving?",
                    detail: "The latest changes have not been saved; quitting now loses them.",
                    keep: "Keep",
                    go: ("✕", "Quit"),
                    save: can_save,
                    facts: true,
                };
                let quit = match app.ask(q).await {
                    Answer::Keep => false,
                    Answer::Go => true,
                    Answer::Save => {
                        app.busy.set(true);
                        let detail = if app.quick_save_folder().is_some() { "Writing a new copy…" } else { "Choose where to save it in the file chooser…" };
                        app.file_status.begin(FileAction::Save, "Save drawing", detail);
                        let saved = save_first(&app).await;
                        app.busy.set(false);
                        match saved {
                            Ok(true) => true,
                            Ok(false) => {
                                app.file_status.finish(Outcome::Cancelled("Save cancelled".into(), "Nothing was written; inku stays open.".into()));
                                false
                            }
                            Err(msg) => {
                                app.file_status.finish(Outcome::Failed("The drawing was not saved".into(), format!("{msg}; inku stays open.")));
                                false
                            }
                        }
                    }
                };
                if quit {
                    app.force_close.set(true);
                    app.window.close();
                }
            });
            glib::Propagation::Stop
        });
    }

    // Last, so it runs only when no earlier handler stopped the close: a clean quit.
    window.connect_close_request(move |_| {
        log::shutdown();
        glib::Propagation::Proceed
    });

    window.present();
    canvas.grab_focus();

    // INKU_BENCH=quick|full|<names>: run the scripted benchmark, write its report, quit.
    if let Some(scenarios) = bench::requested() {
        app.force_close.set(true);
        bench::start(gtk_app, &window, &canvas, scenarios, app.dock.bench_ui());
    }
}

fn main() -> glib::ExitCode {
    log::install_panic_hook();
    log::install_glib_capture(); // GTK / GDK / GSK / GLib warnings and criticals
    log::install_rust_log_capture(); // wgpu / naga / Vulkan driver warnings and errors
    // INKU_BENCH_COMPARE=[base,]new: compare benchmark results and quit (no window).
    if let Some(code) = bench::compare_from_env() {
        return code;
    }
    // A benchmark run is its own process even while inku is already open (otherwise GApplication
    // hands it to the running instance and nothing is measured). `list` just prints and quits.
    let flags = if bench::requested().is_some() { gio::ApplicationFlags::NON_UNIQUE } else { gio::ApplicationFlags::empty() };
    let app = gtk::Application::builder().application_id("dev.barebones.inku").flags(flags).build();
    app.connect_activate(build_ui);
    let code = app.run();
    // A benchmark whose checks failed (screenshot, file, wrong pixels) says so in its exit code.
    if bench::failed() { glib::ExitCode::FAILURE } else { code }
}

#[cfg(test)]
mod tests {
    use super::{format_spent, north_arrow};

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

    #[test]
    fn north_arrow_follows_the_roll_and_the_vertical_mirror() {
        assert_eq!(north_arrow(0.0, (false, false)), '↑');
        assert_eq!(north_arrow(90.0, (false, false)), '→', "rolled clockwise, the top is on the right");
        assert_eq!(north_arrow(359.0, (false, false)), '↑');
        assert_eq!(north_arrow(30.0, (true, false)), '↗', "a left-right mirror leaves the top where it is");
        assert_eq!(north_arrow(0.0, (false, true)), '↓');
    }
}
