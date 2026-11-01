//! ink: a barebones pressure-sensitive pixel canvas.
//!
//! Draw ............ pen tip / left mouse button (square brush, pressure = size)
//! Erase ........... flip the pen
//! Pan ............. middle mouse button drag, or hold Space + drag
//! Zoom ............ scroll wheel (around the cursor)
//! Reset view ...... Home
//! Mirror view ..... M (horizontal)   Shift+M (vertical)
//! Undo / redo ..... Ctrl+Z / Ctrl+Shift+Z or Ctrl+Y
//! Save ............ Ctrl+S  (lossless JPEG XL, system file dialog)
//! Open ............ Ctrl+E  (JPEG XL, system file dialog)
//! New ............. Ctrl+N  (blank canvas; asks before discarding unsaved changes)
//! Brush size ...... Ctrl + scroll wheel (active tool: pen, or eraser while the pen is flipped)
//! Fill ............ F  (flood-fill the area under the cursor with the active brush)

mod canvas;
mod doc;
mod io;
mod names;
mod raster;
mod stroke;
mod tool;
mod view;

use canvas::InkCanvas;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;

struct App {
    window: gtk::ApplicationWindow,
    canvas: InkCanvas,
    busy: Cell<bool>,
    force_close: Cell<bool>,
    last_dir: RefCell<Option<gio::File>>,
    /// Three-word name of the drawing on the canvas; it goes into every file name it is saved as.
    word_name: RefCell<String>,
}

impl App {
    fn update_title(&self) {
        let name = self.word_name.borrow().clone();
        let dirty = if self.canvas.is_dirty() { " •" } else { "" };
        self.window.set_title(Some(&format!("{name}{dirty} — ink")));
    }

    fn remember_dir(&self, file: &gio::File) {
        *self.last_dir.borrow_mut() = file.parent();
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

/// `drawing_<word-name>_<date>_<time>.jxl`
fn default_name(word_name: &str) -> String {
    let stamp = glib::DateTime::now_local()
        .ok()
        .and_then(|d| d.format("%Y-%m-%d_%H-%M-%S").ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "undated".into());
    names::file_name(word_name, &stamp)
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
    let suggested = default_name(&app.word_name.borrow());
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

    // Snapshot after the dialog closes, so the file matches what is on screen now.
    let canvas::Export { rgb, w, h, state_id } = app.canvas.export();
    let target = path.clone();
    gio::spawn_blocking(move || io::save_jxl(&target, &rgb, w, h))
        .await
        .map_err(|_| "The save worker crashed; nothing was written.".to_string())??;

    app.canvas.mark_saved(state_id);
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
    let data = gio::spawn_blocking(move || io::load_jxl(&p))
        .await
        .map_err(|_| "The open worker crashed.".to_string())??;

    app.canvas.replace(data);
    app.remember_dir(&file);
    // The drawing keeps the name it was saved under; a file from elsewhere gets a fresh one.
    let name = path.file_name().and_then(|n| names::from_file_name(&n.to_string_lossy()));
    *app.word_name.borrow_mut() = name.unwrap_or_else(names::random_name);
    app.update_title();
    Ok(())
}

// ---- new -------------------------------------------------------------------

async fn new_file(app: Rc<App>) {
    if app.busy.get() || app.canvas.is_drawing() {
        return;
    }
    app.busy.set(true); // a second Ctrl+N while the dialog is open must not stack another
    let go = !app.canvas.is_dirty()
        || app.confirm("Discard unsaved changes?", "A new drawing replaces the current one.", "Discard and start new").await;
    if go {
        app.canvas.new_blank();
        *app.word_name.borrow_mut() = names::random_name(); // a new canvas is a new drawing
        app.update_title();
    }
    app.busy.set(false);
}

// ---- window ----------------------------------------------------------------

fn build_ui(gtk_app: &gtk::Application) {
    let canvas = InkCanvas::new();
    let window = gtk::ApplicationWindow::builder()
        .application(gtk_app)
        .title("ink")
        .default_width(1280)
        .default_height(800)
        .child(&canvas)
        .build();

    let app = Rc::new(App {
        window: window.clone(),
        canvas: canvas.clone(),
        busy: Cell::new(false),
        force_close: Cell::new(false),
        last_dir: RefCell::new(None),
        word_name: RefCell::new(names::random_name()),
    });

    {
        let app = app.clone();
        canvas.connect_changed(move || app.update_title());
    }
    app.update_title();

    // ---- keyboard ----
    let keys = gtk::EventControllerKey::new();
    let m_held = Rc::new(Cell::new(false)); // ignore key auto-repeat for the mirror toggle
    let f_held = Rc::new(Cell::new(false)); // ...and for fill (one key press = one undo step)
    {
        let (app, m_held, f_held) = (app.clone(), m_held.clone(), f_held.clone());
        keys.connect_key_pressed(move |_, key, _, mods| {
            let ctrl = mods.contains(gdk::ModifierType::CONTROL_MASK);
            let shift = mods.contains(gdk::ModifierType::SHIFT_MASK);
            let k = key.to_lower();

            if ctrl {
                match k {
                    gdk::Key::z if shift => app.canvas.redo(),
                    gdk::Key::z => app.canvas.undo(),
                    gdk::Key::y => app.canvas.redo(),
                    gdk::Key::s => {
                        glib::spawn_future_local(save(app.clone()));
                    }
                    gdk::Key::e => {
                        glib::spawn_future_local(open(app.clone()));
                    }
                    gdk::Key::n => {
                        glib::spawn_future_local(new_file(app.clone()));
                    }
                    _ => return glib::Propagation::Proceed,
                }
                return glib::Propagation::Stop;
            }

            match k {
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
                _ => return glib::Propagation::Proceed,
            }
            glib::Propagation::Stop
        });
    }
    {
        let (app, m_held, f_held) = (app.clone(), m_held.clone(), f_held.clone());
        keys.connect_key_released(move |_, key, _, _| match key.to_lower() {
            gdk::Key::space => app.canvas.set_space(false),
            gdk::Key::m => m_held.set(false),
            gdk::Key::f => f_held.set(false),
            _ => {}
        });
    }
    window.add_controller(keys);

    // ---- closing with unsaved work ----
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
    let app = gtk::Application::builder().application_id("dev.barebones.ink").build();
    app.connect_activate(build_ui);
    app.run()
}
