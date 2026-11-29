//! inku: a barebones pressure-sensitive pixel canvas.
//!
//! Draw ............ pen tip / left mouse button (square brush, pressure = size)
//! Erase ........... flip the pen
//! Pan ............. middle mouse button drag, or hold Space + drag
//! Zoom ............ scroll wheel (around the cursor)
//! Roll view ....... Ctrl+Shift + scroll wheel (turns around the middle of the window; sticks to
//!                   0, 90, 180 and 270 degrees, where the picture is as crisp as unrolled)
//! Reset view ...... Home  (upright and fitted)
//! Mirror view ..... M (horizontal)   Shift+M (vertical)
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
//! Colour .......... right click = colour wheel at the cursor (or the round button on the dock);
//!                   its HSV / OKLCH button switches the wheel's colour model, and the field under
//!                   it takes a pasted hex (#RRGGBB) or OKLCH (oklch(0.7 0.15 150)) colour
//!                   Hold right-click for 0.3s, then release over a canvas pixel to sample;
//!                   a short right-click opens the wheel. Moving off the canvas cancels the hold.

mod blend;
mod brush_texture;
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
mod gpu_smudge;
mod io;
mod names;
mod perf;
mod pixel_buffer;
mod raster;
mod render;
mod select;
mod settings;
mod stroke;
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

struct App {
    window: gtk::ApplicationWindow,
    canvas: InkCanvas,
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
}

impl App {
    fn update_title(&self) {
        let name = self.name.borrow().title().to_string();
        let dirty = if self.canvas.is_dirty() { " •" } else { "" };
        let tool = self.canvas.tool_label().map_or(String::new(), |t| format!(" [{t}]"));
        let spent = format_spent(self.spent_secs.get());
        let perf = self.perf_text.borrow();
        let perf = if self.performance_in_title.get() && !perf.is_empty() { format!(" — {perf}") } else { String::new() };
        let (cw, ch) = self.canvas.canvas_size();
        // 100% = the whole canvas just fits the window.
        let zoom = self.canvas.zoom_percent().map_or(String::new(), |p| {
            if p >= 10.0 { format!(" — {p:.0}%") } else { format!(" — {p:.1}%") }
        });
        let mirror = match self.canvas.mirrored() {
            (false, false) => "",
            (true, false) => " — mirrored ↔",
            (false, true) => " — mirrored ↕",
            (true, true) => " — mirrored ↔↕",
        };
        let layer = self.canvas.active_layer_name().map_or(String::new(), |n| format!(" — layer {n}"));
        let shown = format!("{name}{dirty}{tool}{layer}{mirror} — {cw} × {ch} px{zoom} — {spent}{perf}");
        let app_name = if self.show_version_in_title.get() {
            format!("inku v{}", env!("CARGO_PKG_VERSION"))
        } else {
            "inku".to_string()
        };
        let title = format!("{shown} — {app_name}");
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
    if app.busy.get() || app.canvas.is_drawing() {
        return;
    }
    app.busy.set(true);
    let result = save_inner(&app).await;
    app.busy.set(false);
    if let Err(msg) = result {
        app.alert("The drawing was not saved", &msg);
    }
}

async fn save_inner(app: &Rc<App>) -> Result<(), String> {
    let suggested = default_name(&app.name.borrow());
    let file = match app.dialog("Save drawing", Some(&suggested)).save_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(()),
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
                return Ok(());
            }
        }
    }

    // Capture only shared tile references on the GTK thread. Full-resolution compositing,
    // layer extraction, encoding and verification all happen in the worker.
    let canvas::Export { image, state_id, document_id } = app.canvas.export();
    let target = path.clone();
    let save_ticket = io::begin_save(&target);
    gio::spawn_blocking(move || io::save_jxl_shared_with_ticket(save_ticket, image))
        .await
        .map_err(|_| "The save worker crashed; nothing was written.".to_string())??;

    app.canvas.mark_saved(document_id, state_id);
    app.remember_dir(&file);
    app.update_title();
    Ok(())
}

// ---- open ------------------------------------------------------------------

async fn open(app: Rc<App>) {
    if app.busy.get() || app.canvas.is_drawing() {
        return;
    }
    app.busy.set(true);
    let result = open_inner(&app).await;
    app.busy.set(false);
    if let Err(msg) = result {
        app.alert("The drawing could not be opened", &msg);
    }
}

async fn open_inner(app: &Rc<App>) -> Result<(), String> {
    let file = match app.dialog("Open drawing", None).open_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(()),
        Err(e) => return Err(e.to_string()),
    };
    let path = file.path().ok_or("Please choose a file on a local disk.")?;

    if app.canvas.is_dirty()
        && !app.confirm("Discard unsaved changes?", "Opening a file replaces the current drawing.", "Discard and open").await
    {
        return Ok(());
    }

    // Decode off the main thread; the current drawing is untouched unless this succeeds.
    let p = path.clone();
    let loaded = gio::spawn_blocking(move || io::load_jxl(&p))
        .await
        .map_err(|_| "The open worker crashed.".to_string())??;

    app.canvas.replace(loaded.data);
    if let Some(warning) = &loaded.warning {
        app.canvas.notice(warning); // (the picture opened, but the layers could not be read)
    }
    app.spent_secs.set(0); // a different drawing: the clock starts again
    app.remember_dir(&file);
    // The drawing takes the name its file carries (three words, or just the file's own name).
    let name = path.file_name().map(|n| DrawingName::from_file_name(&n.to_string_lossy()));
    *app.name.borrow_mut() = name.unwrap_or_else(DrawingName::random);
    app.update_title();
    Ok(())
}

// ---- new -------------------------------------------------------------------

async fn new_file(app: Rc<App>, size: Option<(i32, i32)>) {
    if app.busy.get() || app.canvas.is_drawing() {
        return;
    }
    app.busy.set(true); // a second Ctrl+N while the dialog is open must not stack another
    let go = !app.canvas.is_dirty()
        || app.confirm("Discard unsaved changes?", "A new drawing replaces the current one.", "Discard and start new").await;
    if go {
        let (w, h) = size.unwrap_or((canvas::DEFAULT_W, canvas::DEFAULT_H));
        app.canvas.new_blank(w, h);
        app.spent_secs.set(0);
        *app.name.borrow_mut() = DrawingName::random(); // a new canvas is a new drawing
        app.update_title();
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
    if app.busy.get() || app.canvas.is_drawing() {
        return;
    }
    app.busy.set(true);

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

    {
        let app = app.clone();
        win.connect_close_request(move |_| {
            app.busy.set(false);
            glib::Propagation::Proceed
        });
    }
    {
        let win = win.clone();
        cancel.connect_clicked(move |_| win.close());
    }
    {
        let (win, app, w, h) = (win.clone(), app.clone(), w.clone(), h.clone());
        ok.connect_clicked(move |_| {
            w.update(); // take a value that was typed but not confirmed yet
            h.update();
            let size = (w.value_as_int(), h.value_as_int());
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

/// Height of the (invisible) title bar strip along the top edge, which moves the window.
const TITLEBAR_HEIGHT: i32 = 34;

fn build_ui(gtk_app: &gtk::Application) {
    settings::init();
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
    let root = gtk::Overlay::new();
    root.set_child(Some(dock.widget()));
    root.add_overlay(&handle);

    let window = gtk::ApplicationWindow::builder()
        .application(gtk_app)
        .title("inku")
        .default_width(1280)
        .default_height(800)
        .child(&root)
        .build();
    window.set_titlebar(Some(&gtk::Box::new(gtk::Orientation::Horizontal, 0)));
    window.set_overflow(gtk::Overflow::Hidden); // the content follows the window's rounded corners
    // Fullscreen is all canvas.
    {
        let handle = handle.clone();
        window.connect_fullscreened_notify(move |w| handle.set_visible(!w.is_fullscreen()));
    }

    let app = Rc::new(App {
        window: window.clone(),
        canvas: canvas.clone(),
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
    });

    {
        let weak = Rc::downgrade(&app);
        app.dock.connect_settings_changed(move || {
            if let Some(app) = weak.upgrade() {
                app.performance_in_title.set(settings::performance_in_title());
                app.show_version_in_title.set(settings::show_version_in_title());
                app.update_title();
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
            glib::ControlFlow::Continue
        });

        // The performance readout is refreshed ten times a second (raw per-frame numbers, see perf.rs).
        if perf::enabled() {
            let weak = Rc::downgrade(&app);
            glib::timeout_add_local(std::time::Duration::from_millis(100), move || {
                let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
                *app.perf_text.borrow_mut() = perf::summary(glib::monotonic_time(), refresh_hz(&app.window));
                app.update_title();
                glib::ControlFlow::Continue
            });
        }
    }

    {
        let app = app.clone();
        canvas.connect_changed(move || app.update_title());
    }
    app.update_title();

    // ---- keyboard ----
    let keys = gtk::EventControllerKey::new();
    let m_held = Rc::new(Cell::new(false)); // ignore key auto-repeat for the mirror toggle
    let f_held = Rc::new(Cell::new(false)); // ...and for fill (one key press = one undo step)
    let e_held = Rc::new(Cell::new(false)); // ...and for the pen/eraser switch
    let g_held = Rc::new(Cell::new(false)); // ...and for the selection tool
    let f11_held = Rc::new(Cell::new(false)); // ...and for fullscreen (one press = one toggle)
    {
        let (app, m_held, f_held, e_held, g_held, f11_held) =
            (app.clone(), m_held.clone(), f_held.clone(), e_held.clone(), g_held.clone(), f11_held.clone());
        keys.connect_key_pressed(move |_, key, _, mods| {
            let ctrl = mods.contains(gdk::ModifierType::CONTROL_MASK);
            let shift = mods.contains(gdk::ModifierType::SHIFT_MASK);
            let k = key.to_lower();

            // Non-modal dock panels are explicitly dismissible. Handle Escape before tool/edit
            // shortcuts so a stray popup can never trap input or leave a stale pointer grab.
            if k == gdk::Key::Escape && app.dock.dismiss_popovers() {
                return glib::Propagation::Stop;
            }

            // An effect is being set up (its bar is up): nothing here may draw or edit. Keys go on
            // to the bar's own fields, whose Enter and Esc apply and cancel it; only the view keys stay.
            if app.canvas.is_effect_active() && !matches!(k, gdk::Key::Home | gdk::Key::space | gdk::Key::F11) {
                return glib::Propagation::Proceed;
            }

            // [ and ]: brush smaller / bigger. Handled first (and with any modifier) because
            // on some layouts they are typed with AltGr, which can read as Ctrl.
            match k {
                gdk::Key::bracketleft => {
                    app.canvas.nudge_brush(false);
                    return glib::Propagation::Stop;
                }
                gdk::Key::bracketright => {
                    app.canvas.nudge_brush(true);
                    return glib::Propagation::Stop;
                }
                _ => {}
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
                gdk::Key::space => app.canvas.set_space(true),
                gdk::Key::Home => app.canvas.reset_view(),
                gdk::Key::m => {
                    if !m_held.replace(true) {
                        app.canvas.flip(!shift); // M: left<->right, Shift+M: up<->down
                    }
                }
                gdk::Key::f => {
                    if !f_held.replace(true) {
                        app.canvas.fill();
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
                gdk::Key::F11 => {
                    if !f11_held.replace(true) {
                        toggle_fullscreen(&app.window);
                    }
                }
                _ => return glib::Propagation::Proceed,
            }
            glib::Propagation::Stop
        });
    }
    {
        let (app, m_held, f_held, e_held, g_held, f11_held) =
            (app.clone(), m_held.clone(), f_held.clone(), e_held.clone(), g_held.clone(), f11_held.clone());
        keys.connect_key_released(move |_, key, _, _| match key.to_lower() {
            gdk::Key::space => app.canvas.set_space(false),
            gdk::Key::Shift_L | gdk::Key::Shift_R => app.canvas.set_shift(false),
            // Ctrl or Alt up ends a Ctrl+Alt+drag brush resize.
            gdk::Key::Control_L | gdk::Key::Control_R | gdk::Key::Alt_L | gdk::Key::Alt_R => app.canvas.end_resize(),
            gdk::Key::m => m_held.set(false),
            gdk::Key::f => f_held.set(false),
            gdk::Key::e => e_held.set(false),
            gdk::Key::g => g_held.set(false),
            gdk::Key::F11 => f11_held.set(false),
            _ => {}
        });
    }
    window.add_controller(keys);
    {
        // A key released while another window had the focus never reaches us: without this,
        // Space would stay "held" (and E, G... would stay deaf to key repeat) until pressed again.
        let (app, m_held, f_held, e_held, g_held, f11_held) =
            (app.clone(), m_held.clone(), f_held.clone(), e_held.clone(), g_held.clone(), f11_held.clone());
        window.connect_is_active_notify(move |_| {
            // Both ways: leaving, the releases that follow go to another window; coming back,
            // the pointer may have moved, clicked or let go while we were not looking. Either
            // way nothing may be left half done, or the canvas (and with it the colour wheel,
            // which is opened by a right-click or from the dock, both of which wait for the
            // canvas to be idle) would stay stuck.
            app.canvas.set_space(false);
            app.canvas.set_shift(false);
            for held in [&m_held, &f_held, &e_held, &g_held, &f11_held] {
                held.set(false);
            }
            app.canvas.cancel_picking();
            app.canvas.reset_input();
            app.dock.reset_transient();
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

    window.present();
    canvas.grab_focus();
}

fn main() -> glib::ExitCode {
    let app = gtk::Application::builder().application_id("dev.barebones.inku").build();
    app.connect_activate(build_ui);
    app.run()
}

#[cfg(test)]
mod tests {
    use super::format_spent;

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
