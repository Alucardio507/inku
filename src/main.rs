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
//! Undo / redo ..... Ctrl+Z / Ctrl+Shift+Z or Ctrl+Y  (strokes, fills and selection changes)
//!                   (a ripple leaves the changed pixels: gold-pink for undo, cyan-violet for redo; a message at either end)
//! Save ............ Ctrl+S  (lossless JPEG XL with all layers, system file dialog)
//! Open ............ Ctrl+E  (JPEG XL; a file saved here gets its layers back, any other
//!                   JPEG XL image opens as one layer)
//! New ............. Ctrl+N  (blank canvas; asks before discarding unsaved changes)
//! New, sized ...... Ctrl+Shift+N  (pick the canvas width and height)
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
use std::path::PathBuf;
use std::rc::Rc;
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
    fn progress_text(self) -> &'static str {
        match self {
            Self::Save => "Saving drawing…",
            Self::Open => "Opening drawing…",
            Self::New => "Preparing new canvas…",
        }
    }

    fn gerund(self) -> &'static str {
        match self {
            Self::Save => "saving",
            Self::Open => "opening",
            Self::New => "creating a new canvas",
        }
    }

    fn action_phrase(self) -> &'static str {
        match self {
            Self::Save => "save another file",
            Self::Open => "open another file",
            Self::New => "create another canvas",
        }
    }
}

/// A small, non-interactive status swatch over the canvas. It stays visible while file work is
/// active, flashes red when a second file command is rejected, and fades after completion.
struct FileStatus {
    widget: gtk::Box,
    label: gtk::Label,
    spinner: gtk::Spinner,
    progress: gtk::ProgressBar,
    active: Cell<bool>,
    action: Cell<FileAction>,
    epoch: Cell<u64>,
    blocked_epoch: Cell<u64>,
    message: RefCell<String>,
}

impl FileStatus {
    fn new() -> Rc<Self> {
        let widget = gtk::Box::builder()
            .orientation(gtk::Orientation::Vertical)
            .spacing(6)
            .halign(gtk::Align::Center)
            .valign(gtk::Align::End)
            .build();
        widget.add_css_class("ink-file-status");
        widget.set_margin_bottom(20);
        widget.set_margin_start(12);
        widget.set_margin_end(12);
        widget.set_visible(false);
        widget.set_opacity(0.0);
        widget.set_can_target(false);

        let row = gtk::Box::builder().orientation(gtk::Orientation::Horizontal).spacing(9).build();
        let spinner = gtk::Spinner::new();
        spinner.set_size_request(16, 16);
        let label = gtk::Label::new(None);
        label.set_xalign(0.0);
        row.append(&spinner);
        row.append(&label);
        let progress = gtk::ProgressBar::new();
        progress.set_size_request(190, 4);
        progress.set_pulse_step(0.18);
        progress.set_show_text(false);
        widget.append(&row);
        widget.append(&progress);

        Rc::new(Self {
            widget,
            label,
            spinner,
            progress,
            active: Cell::new(false),
            action: Cell::new(FileAction::Save),
            epoch: Cell::new(0),
            blocked_epoch: Cell::new(0),
            message: RefCell::new(String::new()),
        })
    }

    fn begin(self: &Rc<Self>, action: FileAction) {
        let epoch = self.epoch.get().wrapping_add(1);
        self.epoch.set(epoch);
        self.blocked_epoch.set(self.blocked_epoch.get().wrapping_add(1));
        self.active.set(true);
        self.action.set(action);
        *self.message.borrow_mut() = action.progress_text().to_string();
        self.label.set_text(&self.message.borrow());
        for class in ["blocked", "done", "failed", "cancelled"] {
            self.widget.remove_css_class(class);
        }
        self.widget.add_css_class("active");
        self.widget.set_visible(true);
        self.widget.set_opacity(1.0);
        self.progress.set_fraction(0.0);
        self.progress.set_visible(true);
        self.spinner.start();

        let weak = Rc::downgrade(self);
        glib::timeout_add_local(Duration::from_millis(70), move || {
            let Some(status) = weak.upgrade() else { return glib::ControlFlow::Break };
            if !status.active.get() || status.epoch.get() != epoch {
                return glib::ControlFlow::Break;
            }
            status.progress.pulse();
            glib::ControlFlow::Continue
        });
    }

    fn blocked(self: &Rc<Self>, attempted: FileAction) {
        if !self.active.get() {
            return;
        }
        let blocked_epoch = self.blocked_epoch.get().wrapping_add(1);
        self.blocked_epoch.set(blocked_epoch);
        let current = self.action.get();
        let text = if current == attempted {
            format!("Finish {} before you {}", current.gerund(), attempted.action_phrase())
        } else {
            format!("{} in progress — can't {} yet", current.progress_text().trim_end_matches('…'), attempted.action_phrase())
        };
        self.label.set_text(&text);
        self.widget.add_css_class("blocked");

        let weak = Rc::downgrade(self);
        glib::timeout_add_local(Duration::from_millis(900), move || {
            let Some(status) = weak.upgrade() else { return glib::ControlFlow::Break };
            if status.blocked_epoch.get() == blocked_epoch && status.active.get() {
                status.widget.remove_css_class("blocked");
                status.label.set_text(&status.message.borrow());
            }
            glib::ControlFlow::Break
        });
    }

    fn finish(self: &Rc<Self>, succeeded: bool, message: &str) {
        self.active.set(false);
        self.epoch.set(self.epoch.get().wrapping_add(1));
        self.blocked_epoch.set(self.blocked_epoch.get().wrapping_add(1));
        self.spinner.stop();
        self.progress.set_fraction(1.0);
        self.progress.set_visible(false);
        self.label.set_text(message);
        self.widget.remove_css_class("active");
        self.widget.remove_css_class("blocked");
        self.widget.remove_css_class("failed");
        self.widget.remove_css_class("cancelled");
        let state_class = if succeeded {
            "done"
        } else if message.to_ascii_lowercase().contains("failed") {
            "failed"
        } else {
            "cancelled"
        };
        self.widget.add_css_class(state_class);
        self.widget.set_opacity(1.0);
        self.widget.set_visible(true);

        let epoch = self.epoch.get();
        let started = Instant::now();
        let weak = Rc::downgrade(self);
        glib::timeout_add_local(Duration::from_millis(16), move || {
            let Some(status) = weak.upgrade() else { return glib::ControlFlow::Break };
            if status.epoch.get() != epoch {
                return glib::ControlFlow::Break;
            }
            let elapsed = started.elapsed().as_secs_f64();
            let fade = ((elapsed - 0.30) / 0.55).clamp(0.0, 1.0);
            status.widget.set_opacity(1.0 - fade);
            if fade >= 1.0 {
                status.widget.set_visible(false);
                status.widget.remove_css_class("done");
                status.widget.remove_css_class("failed");
                status.widget.remove_css_class("cancelled");
                glib::ControlFlow::Break
            } else {
                glib::ControlFlow::Continue
            }
        });
    }
}

fn install_file_status_style() {
    const CSS: &str = "
.ink-file-status {
    background-color: alpha(#202025, 0.96);
    color: #f0f0f2;
    border: 1px solid alpha(white, 0.14);
    border-radius: 12px;
    padding: 9px 14px 8px 14px;
    box-shadow: 0 5px 22px alpha(black, 0.42);
}
.ink-file-status label { color: #f0f0f2; font-size: 12px; font-weight: 600; }
.ink-file-status progressbar { min-height: 4px; }
.ink-file-status progressbar trough { min-height: 4px; border: 0; border-radius: 4px; background-color: alpha(white, 0.14); }
.ink-file-status progressbar progress { min-height: 4px; border-radius: 4px; background-color: #77c9a1; }
.ink-file-status.blocked { background-color: alpha(#621f2b, 0.98); border-color: #f06472; }
.ink-file-status.blocked label { color: #fff0f1; }
.ink-file-status.blocked progressbar progress { background-color: #ff6575; }
.ink-file-status.done { border-color: alpha(#83d4aa, 0.72); }
.ink-file-status.done label { color: #c8f4d8; }
.ink-file-status.failed { background-color: alpha(#621f2b, 0.98); border-color: #f06472; }
.ink-file-status.failed label { color: #fff0f1; }
.ink-file-status.cancelled { border-color: alpha(white, 0.20); }
";
    if let Some(display) = gdk::Display::default() {
        let provider = gtk::CssProvider::new();
        provider.load_from_string(CSS);
        gtk::style_context_add_provider_for_display(&display, &provider, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION + 2);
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
    /// Name of the drawing on the canvas (three words, unless it came from an odd file name).
    name: RefCell<DrawingName>,
    /// The tool dock; kept here so it lives as long as the window.
    dock: Dock,
    /// Seconds spent on the drawing now on the canvas (not saved: starts again with each file).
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

    async fn confirm(&self, message: &str, detail: &str, yes: &str) -> bool {
        let d = gtk::AlertDialog::builder()
            .message(message)
            .detail(detail)
            .buttons(["Cancel", yes])
            .cancel_button(0)
            .default_button(0)
            .modal(true)
            .build();
        matches!(d.choose_future(Some(&self.window)).await, Ok(1))
    }

    fn alert(&self, message: &str, detail: &str) {
        log::error(format!("{message}: {detail}"));
        gtk::AlertDialog::builder().message(message).detail(detail).modal(true).build().show(Some(&self.window));
    }
}

/// The suggested file name for the drawing: `drawing_<word-name>_<date>_<time>.jxl`.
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

async fn save(app: Rc<App>) {
    if app.busy.get() {
        app.file_status.blocked(FileAction::Save);
        return;
    }
    if app.canvas.is_transforming() {
        app.canvas.notice("Finish the transform first: Enter applies it, Esc cancels it");
        return;
    }
    app.busy.set(true);
    // Ctrl+S with the pen still down: the save is not refused (the shortcut would be lost), it
    // waits for the stroke to end and then saves the drawing with that stroke in it.
    let waited = Instant::now();
    while app.canvas.is_stroking() {
        if waited.elapsed() > Duration::from_secs(60) {
            app.busy.set(false);
            app.canvas.notice("Lift the pen to save");
            return;
        }
        glib::timeout_future(Duration::from_millis(16)).await;
    }
    app.file_status.begin(FileAction::Save);
    let result = save_inner(&app).await;
    app.busy.set(false);
    match result {
        Ok(true) => app.file_status.finish(true, "Saved"),
        Ok(false) => app.file_status.finish(false, "Save cancelled"),
        Err(msg) => {
            app.file_status.finish(false, "Save failed");
            app.alert("The drawing was not saved", &msg);
        }
    }
}

async fn save_inner(app: &Rc<App>) -> Result<bool, String> {
    let suggested = default_name(&app.name.borrow());
    let file = match app.dialog("Save drawing", Some(&suggested)).save_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(false),
        Err(e) => return Err(e.to_string()),
    };
    let mut path = file.path().ok_or("Please choose a folder on a local disk.")?;

    // Always end up with a .jxl file; if we had to add the extension, the file chooser's own
    // "replace existing file?" question was about a different name, so ask again.
    if path.extension().map_or(true, |e| !e.eq_ignore_ascii_case("jxl")) {
        let mut s = path.into_os_string();
        s.push(".jxl");
        path = PathBuf::from(s);
        if path.exists() {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if !app.confirm(&format!("Replace “{name}”?"), "A file with that name already exists.", "Replace").await {
                return Ok(false);
            }
        }
    }

    // Capture only shared tile references on the GTK thread. Full-resolution compositing,
    // layer extraction, encoding and verification all happen in the worker.
    let canvas::Export { image, state_id, document_id } = app.canvas.export();
    let target = path.clone();
    let save_ticket = io::begin_save(&target);
    // Low priority, on its own pool: the pen keeps the CPU while the file is written.
    gio::spawn_blocking(move || compute::background(|| io::save_jxl_shared_with_ticket(save_ticket, image)))
        .await
        .map_err(|_| "The save worker crashed; nothing was written.".to_string())??;

    app.canvas.mark_saved(document_id, state_id);
    app.remember_dir(&file);
    app.update_title();
    Ok(true)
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
    app.file_status.begin(FileAction::Open);
    let result = open_inner(&app).await;
    app.busy.set(false);
    match result {
        Ok(true) => app.file_status.finish(true, "File opened"),
        Ok(false) => app.file_status.finish(false, "Open cancelled"),
        Err(msg) => {
            app.file_status.finish(false, "Open failed");
            app.alert("The drawing could not be opened", &msg);
        }
    }
}

async fn open_inner(app: &Rc<App>) -> Result<bool, String> {
    let file = match app.dialog("Open drawing", None).open_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(false),
        Err(e) => return Err(e.to_string()),
    };
    let path = file.path().ok_or("Please choose a file on a local disk.")?;

    if app.canvas.is_dirty()
        && !app.confirm("Discard unsaved changes?", "Opening a file replaces the current drawing.", "Discard and open").await
    {
        return Ok(false);
    }

    // Decode off the main thread; the current drawing is untouched unless this succeeds.
    let p = path.clone();
    let loaded = gio::spawn_blocking(move || compute::background(|| io::load_jxl(&p)))
        .await
        .map_err(|_| "The open worker crashed.".to_string())??;

    app.canvas.open_document(loaded.data);
    if let Some(warning) = &loaded.warning {
        app.canvas.notice(warning); // (the picture opened, but the layers could not be read)
    }
    app.spent_secs.set(0); // a different drawing: the clock starts again
    app.remember_dir(&file);
    // The drawing takes the name its file carries (three words, or just the file's own name).
    let name = path.file_name().map(|n| DrawingName::from_file_name(&n.to_string_lossy()));
    *app.name.borrow_mut() = name.unwrap_or_else(DrawingName::random);
    app.update_title();
    Ok(true)
}

// ---- new -------------------------------------------------------------------

async fn new_file(app: Rc<App>, size: Option<(i32, i32)>) {
    if app.busy.get() {
        app.file_status.blocked(FileAction::New);
        return;
    }
    if app.canvas.is_drawing() {
        app.canvas.notice("Finish the current stroke before creating a new canvas");
        return;
    }
    app.busy.set(true); // a second Ctrl+N while the dialog is open must not stack another
    app.file_status.begin(FileAction::New);
    let go = !app.canvas.is_dirty()
        || app.confirm("Discard unsaved changes?", "A new drawing replaces the current one.", "Discard and start new").await;
    if go {
        let (w, h) = size.unwrap_or((canvas::DEFAULT_W, canvas::DEFAULT_H));
        app.canvas.new_blank(w, h);
        app.spent_secs.set(0);
        *app.name.borrow_mut() = DrawingName::random(); // a new canvas is a new drawing
        app.update_title();
        app.file_status.finish(true, "New canvas ready");
    } else {
        app.file_status.finish(false, "New canvas cancelled");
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
    format!("Ratio  {}:{}  ({:.2})", w / g, h / g, w as f64 / h.max(1) as f64)
}

/// Ctrl+Shift+N: ask for the canvas size (width, height, the ratio shown for information).
fn new_sized(app: Rc<App>) {
    if app.busy.get() {
        app.file_status.blocked(FileAction::New);
        return;
    }
    if app.canvas.is_drawing() {
        app.canvas.notice("Finish the current stroke before creating a new canvas");
        return;
    }
    app.busy.set(true);
    app.file_status.begin(FileAction::New);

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
        s
    };
    let (w, h) = (spin(canvas::DEFAULT_W), spin(canvas::DEFAULT_H));
    let ratio = gtk::Label::new(Some(&ratio_text(canvas::DEFAULT_W, canvas::DEFAULT_H)));
    ratio.set_halign(gtk::Align::Start);
    for sb in [&w, &h] {
        let (w, h, ratio) = (w.clone(), h.clone(), ratio.clone());
        // `changed` fires on every keystroke (and on the +/- buttons); `value-changed` would
        // only fire once the typed number is confirmed.
        sb.connect_changed(move |_| ratio.set_text(&ratio_text(typed(&w), typed(&h))));
    }

    // Keep proportions: editing one size moves the other so the ratio stays what it was when
    // the box was ticked. (A size counts once it is confirmed: Enter, Tab, or leaving the field.)
    let lock = gtk::CheckButton::with_label("Keep proportions");
    let kept = Rc::new(Cell::new(canvas::DEFAULT_W as f64 / canvas::DEFAULT_H as f64));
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

    let label = |t: &str| gtk::Label::builder().label(t).halign(gtk::Align::Start).build();
    let hint = label("Fields take math: 1024*2, 4096/2, or *2 to double");
    hint.add_css_class("dim-label");
    let grid = gtk::Grid::builder().row_spacing(8).column_spacing(12).build();
    grid.attach(&label("Width (px)"), 0, 0, 1, 1);
    grid.attach(&w, 1, 0, 1, 1);
    grid.attach(&label("Height (px)"), 0, 1, 1, 1);
    grid.attach(&h, 1, 1, 1, 1);
    grid.attach(&lock, 0, 2, 2, 1);
    grid.attach(&ratio, 0, 3, 2, 1);
    grid.attach(&hint, 0, 4, 2, 1);

    let cancel = gtk::Button::with_label("Cancel");
    let ok = gtk::Button::with_label("OK");
    ok.add_css_class("suggested-action");
    let buttons = gtk::Box::builder().spacing(8).halign(gtk::Align::End).build();
    buttons.append(&cancel);
    buttons.append(&ok);

    let content = gtk::Box::builder().orientation(gtk::Orientation::Vertical).spacing(16).build();
    content.set_margin_top(16);
    content.set_margin_bottom(16);
    content.set_margin_start(16);
    content.set_margin_end(16);
    content.append(&grid);
    content.append(&buttons);

    let win = gtk::Window::builder()
        .title("New canvas")
        .transient_for(&app.window)
        .modal(true)
        .resizable(false)
        .child(&content)
        .build();
    win.set_default_widget(Some(&ok));

    let accepted = Rc::new(Cell::new(false));
    {
        let (app, accepted) = (app.clone(), accepted.clone());
        win.connect_close_request(move |_| {
            app.busy.set(false);
            if !accepted.get() {
                app.file_status.finish(false, "New canvas cancelled");
            }
            glib::Propagation::Proceed
        });
    }
    {
        let win = win.clone();
        cancel.connect_clicked(move |_| win.close());
    }
    {
        let (win, app, w, h, accepted) = (win.clone(), app.clone(), w.clone(), h.clone(), accepted.clone());
        ok.connect_clicked(move |_| {
            w.update(); // take a value that was typed but not confirmed yet
            h.update();
            let size = (w.value_as_int(), h.value_as_int());
            accepted.set(true);
            win.close();
            glib::spawn_future_local(new_file(app.clone(), Some(size)));
        });
    }
    {
        // Esc = Cancel; Enter in a size field = OK (a focused button keeps its own Enter).
        let (win2, ok) = (win.clone(), ok.clone());
        let keys = gtk::EventControllerKey::new();
        keys.set_propagation_phase(gtk::PropagationPhase::Capture);
        keys.connect_key_pressed(move |_, key, _, _| match key {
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

    let window = gtk::ApplicationWindow::builder()
        .application(gtk_app)
        .title("inku")
        .default_width(1280)
        .default_height(800)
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

    // ---- time spent on the drawing (shown in the title) ----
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
                        glib::spawn_future_local(save(app.clone()));
                    }
                    gdk::Key::e => {
                        glib::spawn_future_local(open(app.clone()));
                    }
                    gdk::Key::n if shift => new_sized(app.clone()),
                    gdk::Key::n => {
                        glib::spawn_future_local(new_file(app.clone(), None));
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
                    if !app.canvas.cancel_transform() && !app.canvas.cancel_picking() {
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
                if app.confirm("Quit without saving?", "Your latest changes have not been saved.", "Quit").await {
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
