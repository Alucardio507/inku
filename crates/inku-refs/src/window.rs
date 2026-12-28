//! The window: the canvas with the picture and the folder's others around or under it (`view`), the Drawn check over it.
//! What things are called is said in the title bar, never in a tooltip: that would cover a picture.

use crate::folder::{self, Entry};
use crate::view::{Picture, PictureView};
use crate::wall::Wall;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use inku_doc::LayerStack;
use inku_settings as settings;
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[cfg(test)]
#[path = "trial.rs"]
mod trial;

struct App {
    window: gtk::ApplicationWindow,
    view: PictureView,
    /// Said instead of a picture: nothing chosen yet, or why there is nothing to see.
    message: gtk::Label,
    wall: Wall,
    title: gtk::Label,
    /// Said in the title bar instead: what the pointer is on.
    hint: RefCell<Option<String>>,
    /// The chosen picture is marked as drawn.
    drawn: gtk::ToggleButton,
    /// Show the drawn ones too.
    show_drawn: gtk::ToggleButton,
    /// Every picture of the folder, the drawn ones too.
    all: RefCell<Vec<Entry>>,
    /// The marks set and taken off in this folder, as the pictures are called now; the last can be undone.
    marks: RefCell<Vec<Entry>>,
    /// A file is being renamed.
    marking: Cell<bool>,
    folder: RefCell<Option<PathBuf>>,
    monitor: RefCell<Option<gio::FileMonitor>>,
    /// The picture chosen and its neighbours, read whole (None: still being read).
    whole: RefCell<Vec<(Entry, Option<Result<Picture, String>>)>>,
    /// What the view shows.
    on_view: RefCell<Option<Entry>>,
    /// Counts the listings asked for: an older one that ends later is dropped.
    listing: Cell<u64>,
    /// The last listing asked for has ended.
    listed: Cell<bool>,
}

pub fn build(app: &gtk::Application, folder: Option<PathBuf>) {
    build_app(app, folder);
}

fn build_app(app: &gtk::Application, folder: Option<PathBuf>) -> Rc<App> {
    inku_ui::theme::install();
    let css = gtk::CssProvider::new();
    css.load_from_string(include_str!("style.css"));
    if let Some(display) = gdk::Display::default() {
        gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
    }

    let view = PictureView::default();
    let message = gtk::Label::builder().wrap(true).justify(gtk::Justification::Center).halign(gtk::Align::Center).valign(gtk::Align::Center).margin_start(24).margin_end(24).css_classes(["message"]).build();
    message.set_can_target(false);
    let picture = gtk::Overlay::builder().child(&view).build();
    picture.add_overlay(&message);

    let drawn = gtk::ToggleButton::builder().icon_name("object-select-symbolic").focus_on_click(false).halign(gtk::Align::End).valign(gtk::Align::Start).css_classes(["drawn"]).build();
    picture.add_overlay(&drawn);
    let open = gtk::Button::builder().label("Open folder").focus_on_click(false).build();
    let show_drawn = gtk::ToggleButton::builder().focus_on_click(false).visible(false).build();
    let start = gtk::Box::builder().spacing(6).valign(gtk::Align::Center).build();
    start.append(&open);
    start.append(&show_drawn);
    let title = gtk::Label::new(None);
    let title_bar = inku_ui::window::title_bar(&title, Some(start.upcast_ref()));
    picture.add_overlay(&title_bar);

    let wall = view.wall().clone();
    let window = gtk::ApplicationWindow::builder().application(app).default_width(1300).default_height(1000).child(&picture).build();
    inku_ui::window::dress(&window, &title_bar);

    let app = Rc::new(App {
        window,
        view,
        message,
        wall,
        title,
        hint: RefCell::default(),
        drawn,
        show_drawn,
        all: RefCell::default(),
        marks: RefCell::default(),
        marking: Cell::default(),
        folder: RefCell::default(),
        monitor: RefCell::default(),
        whole: RefCell::default(),
        on_view: RefCell::default(),
        listing: Cell::default(),
        listed: Cell::default(),
    });
    app.view.connect_view(glib::clone!(#[weak] app, move || {
        app.show_title();
        app.message.set_margin_bottom(app.view.below()); // (in the picture's place)
    }));
    glib::timeout_add_seconds_local(1, glib::clone!(#[weak(rename_to = view)] app.view, #[upgrade_or] glib::ControlFlow::Break, move || {
        view.tend();
        glib::ControlFlow::Continue
    }));
    app.view.connect_hover(glib::clone!(#[weak] app, move |name| app.say_what(name)));
    for (widget, what) in [(open.upcast_ref::<gtk::Widget>(), "Open a folder  ·  Ctrl+O"), (app.show_drawn.upcast_ref(), "Show the drawn ones too  ·  Ctrl+D"), (app.drawn.upcast_ref(), "Drawn, or not  ·  D")] {
        let hover = gtk::EventControllerMotion::new();
        hover.connect_enter(glib::clone!(#[weak] app, move |_, _, _| app.say_what(Some(what.into()))));
        hover.connect_leave(glib::clone!(#[weak] app, move |_| app.say_what(None)));
        widget.add_controller(hover);
        widget.update_property(&[gtk::accessible::Property::Description(what)]);
    }
    app.view.connect_side(glib::clone!(#[weak] app, move |by| app.wall.step(by)));
    open.connect_clicked(glib::clone!(#[weak] app, move |_| app.ask_folder()));
    app.drawn.connect_toggled(glib::clone!(#[weak] app, move |b| {
        // (Only when the user did it: `show_chosen` sets it to what the picture is.)
        if app.wall.chosen().is_some_and(|e| e.is_drawn() != b.is_active()) {
            app.mark();
        }
    }));
    app.show_drawn.connect_toggled(glib::clone!(#[weak] app, move |_| app.fill(None)));
    app.wall.connect_chosen(glib::clone!(#[weak] app, move || app.show_chosen()));
    app.listen_to_keys();
    match folder.or_else(|| settings::references_folder().filter(|f| f.is_dir())) {
        Some(folder) => app.open(folder),
        None => app.show_chosen(),
    }
    inku_ui::pacing::attach(&app.window);
    app.window.present();
    // (The window keeps the rest alive; what the widgets call back holds it only weakly.)
    let keep = RefCell::new(Some(app.clone()));
    app.window.connect_destroy(move |_| _ = keep.take());
    app
}

impl App {
    fn listen_to_keys(self: &Rc<Self>) {
        // Before a button with the focus gets them.
        let keys = gtk::EventControllerKey::new();
        keys.set_propagation_phase(gtk::PropagationPhase::Capture);
        // (One press = one mirror, one mark, one change of fullscreen, however long.)
        let [h_held, d_held, l_held, f11_held] = [(); 4].map(|_| Rc::new(Cell::new(false)));
        keys.connect_key_pressed(glib::clone!(#[weak(rename_to = app)] self, #[strong] h_held, #[strong] d_held, #[strong] l_held, #[strong] f11_held, #[upgrade_or] glib::Propagation::Proceed, move |_, key, _, mods| {
            let ctrl = mods.contains(gdk::ModifierType::CONTROL_MASK);
            match key.to_lower() {
                gdk::Key::o if ctrl => app.ask_folder(),
                gdk::Key::z if ctrl => app.undo_mark(),
                gdk::Key::d if ctrl && app.show_drawn.is_visible() => app.show_drawn.set_active(!app.show_drawn.is_active()),
                gdk::Key::F11 => {
                    if !f11_held.replace(true) {
                        inku_ui::window::toggle_fullscreen(&app.window);
                    }
                }
                _ if ctrl => return glib::Propagation::Proceed,
                gdk::Key::Left => app.wall.step(-1),
                gdk::Key::Right => app.wall.step(1),
                gdk::Key::Up | gdk::Key::Down => app.wall.step_down(key == gdk::Key::Up),
                gdk::Key::d => {
                    if !d_held.replace(true) {
                        app.mark();
                    }
                }
                gdk::Key::Home => app.view.reset(),
                gdk::Key::l => {
                    if !l_held.replace(true) {
                        inku_diag::actions::did("put the list around or under the picture");
                        if !app.view.set_around(!app.view.around()) {
                            app.view.notice("The window is too narrow for the list around the picture");
                        }
                    }
                }
                gdk::Key::m => app.view.set_values(true),
                gdk::Key::h => {
                    if !h_held.replace(true) {
                        app.view.flip(!mods.contains(gdk::ModifierType::SHIFT_MASK));
                    }
                }
                gdk::Key::space => {} // (held to drag, out of habit from inku: not for a button)
                _ => return glib::Propagation::Proceed,
            }
            glib::Propagation::Stop
        }));
        keys.connect_key_released(glib::clone!(#[weak(rename_to = app)] self, #[strong] h_held, #[strong] d_held, #[strong] l_held, #[strong] f11_held, move |_, key, _, _| match key.to_lower() {
            gdk::Key::m => app.view.set_values(false),
            gdk::Key::h => h_held.set(false),
            gdk::Key::d => d_held.set(false),
            gdk::Key::l => l_held.set(false),
            gdk::Key::F11 => f11_held.set(false),
            _ => {}
        }));
        self.window.add_controller(keys);
        // A key let go in another window never reaches this one.
        self.window.connect_is_active_notify(glib::clone!(#[weak(rename_to = app)] self, move |_| {
            app.view.set_values(false);
            h_held.set(false);
            d_held.set(false);
            l_held.set(false);
            f11_held.set(false);
        }));
    }

    fn ask_folder(self: &Rc<Self>) {
        let dialog = gtk::FileDialog::builder().title("Folder of references").modal(true).build();
        if let Some(folder) = self.folder.borrow().as_ref() {
            dialog.set_initial_folder(Some(&gio::File::for_path(folder)));
        }
        dialog.select_folder(Some(&self.window), gio::Cancellable::NONE, glib::clone!(#[weak(rename_to = app)] self, move |chosen| {
            if let Some(folder) = chosen.ok().and_then(|f| f.path()) {
                app.open(folder);
            }
        }));
    }

    /// Show this folder's pictures.
    fn open(self: &Rc<Self>, folder: PathBuf) {
        inku_diag::actions::did("open a folder of references");
        *self.monitor.borrow_mut() = folder::watch(&folder, glib::clone!(#[weak(rename_to = app)] self, move || app.list()));
        settings::set_references_folder(std::path::absolute(&folder).ok().as_deref());
        *self.folder.borrow_mut() = Some(folder);
        self.listed.set(false);
        self.marks.borrow_mut().clear();
        self.all.borrow_mut().clear();
        self.show_drawn.set_active(false);
        self.fill(None);
        self.list();
    }

    /// Read which pictures the folder has now.
    fn list(self: &Rc<Self>) {
        let Some(folder) = self.folder.borrow().clone() else { return };
        let turn = self.listing.get() + 1;
        self.listing.set(turn);
        glib::spawn_future_local(glib::clone!(#[weak(rename_to = app)] self, async move {
            let found = gio::spawn_blocking(move || folder::list(&folder)).await.unwrap_or_else(|_| Err("the reader failed".into()));
            if app.listing.get() != turn {
                return;
            }
            app.listed.set(true);
            let failed = found.as_ref().err().cloned();
            *app.all.borrow_mut() = found.unwrap_or_default();
            app.fill(None);
            if let Some(e) = failed {
                inku_diag::log::warn(format!("a folder of references could not be read, so none are shown: {e}"));
                app.say(&format!("Could not read this folder: {e}"));
            }
        }));
    }

    /// Put the pictures to show on the wall: all, or those not drawn yet.
    fn fill(self: &Rc<Self>, choose: Option<&Path>) {
        let drawn = self.all.borrow().iter().filter(|e| e.is_drawn()).count();
        self.show_drawn.set_label(&format!("Show drawn ({drawn})"));
        self.show_drawn.set_visible(drawn > 0);
        if drawn == 0 {
            self.show_drawn.set_active(false); // (not left on out of sight)
        }
        let too = self.show_drawn.is_active();
        let shown = self.all.borrow().iter().filter(|e| too || !e.is_drawn()).cloned().collect();
        self.wall.set(shown, choose);
        self.show_chosen();
    }

    /// The chosen picture has been drawn (or has not, if it says so).
    fn mark(self: &Rc<Self>) {
        if let Some(entry) = self.wall.chosen() {
            inku_diag::actions::did("mark a reference as drawn, or not");
            self.rename(entry, false);
        }
    }

    fn undo_mark(self: &Rc<Self>) {
        match self.marks.borrow().last().cloned() {
            Some(entry) => {
                inku_diag::actions::did("undo a drawn mark");
                self.rename(entry, true);
            }
            None => self.view.notice("Nothing to undo"),
        }
    }

    /// Set the drawn mark of a picture, or take it off if it has one: its file is renamed, off this thread.
    fn rename(self: &Rc<Self>, entry: Entry, undo: bool) {
        if self.marking.replace(true) {
            return;
        }
        self.listing.set(self.listing.get() + 1); // (a listing under way has the old name)
        glib::spawn_future_local(glib::clone!(#[weak(rename_to = app)] self, async move {
            let was = entry.clone();
            let renamed = gio::spawn_blocking(move || was.mark(!was.is_drawn())).await.unwrap_or_else(|_| Err(glib::Error::new(gio::IOErrorEnum::Failed, "the renaming failed")));
            app.marking.set(false);
            if undo {
                app.marks.borrow_mut().pop(); // (also if it failed: the one before can still be undone)
            }
            let now = match renamed {
                Ok(now) => now,
                Err(e) => {
                    inku_diag::log::warn(format!("a reference could not be renamed, so its drawn mark is as it was: {:?}", e.kind::<gio::IOErrorEnum>())); // (its text has the name)
                    app.view.notice(&format!("Not changed: {}", e.message()));
                    return app.list();
                }
            };
            // It is the same picture: what was read of it stays.
            app.all.borrow_mut().iter_mut().filter(|e| **e == entry).for_each(|e| *e = now.clone());
            app.whole.borrow_mut().iter_mut().filter(|(e, _)| *e == entry).for_each(|(e, _)| *e = now.clone());
            app.on_view.borrow_mut().iter_mut().filter(|e| **e == entry).for_each(|e| *e = now.clone());
            app.marks.borrow_mut().iter_mut().filter(|e| **e == entry).for_each(|e| *e = now.clone());
            app.view.notice(match (undo, now.is_drawn()) {
                (true, _) => "Undone",
                (false, true) => "Drawn  ·  Ctrl+Z to undo",
                (false, false) => "Not drawn  ·  Ctrl+Z to undo",
            });
            app.wall.renamed(&entry, &now);
            // (Hidden now, the next one is chosen in its place.)
            app.fill(Some(&now.path));
            if !undo {
                app.marks.borrow_mut().push(now);
            }
            app.list(); // (the names' order may be another)
        }));
    }

    /// Bring the view, the title and the Drawn check to the picture chosen now, and read its neighbours ahead.
    fn show_chosen(self: &Rc<Self>) {
        let (at, len) = (self.wall.at(), self.wall.len());
        let chosen = self.wall.chosen();
        self.drawn.set_visible(chosen.is_some());
        self.drawn.set_active(chosen.as_ref().is_some_and(Entry::is_drawn));
        self.view.set_beside([at.is_some_and(|at| at > 0), at.is_some_and(|at| at + 1 < len)]);
        self.show_title();
        let Some(at) = at else {
            self.whole.borrow_mut().clear();
            return self.say(match (self.folder.borrow().is_some(), self.listed.get(), self.all.borrow().is_empty()) {
                (false, ..) => "Open a folder of pictures to draw from",
                (_, false, _) => "Reading the folder…",
                (.., true) => "No pictures in this folder",
                _ => "Every picture here is drawn",
            });
        };
        let wanted: Vec<Entry> = [Some(at), at.checked_add(1), at.checked_sub(1)].into_iter().flatten().filter_map(|at| self.wall.entry(at)).collect();
        self.whole.borrow_mut().retain(|(e, _)| wanted.contains(e));
        for entry in &wanted {
            self.read(entry);
        }
        self.show_whole(&wanted[0]);
    }

    /// Read a picture whole, unless that was done or is under way.
    fn read(self: &Rc<Self>, entry: &Entry) {
        if self.whole.borrow().iter().any(|(e, _)| e == entry) {
            return;
        }
        self.whole.borrow_mut().push((entry.clone(), None));
        let entry = entry.clone();
        glib::spawn_future_local(glib::clone!(#[weak(rename_to = app)] self, async move {
            let path = entry.path.clone();
            let read = gio::spawn_blocking(move || inku_picture::load_drawing(&path, &Default::default()).map(|l| LayerStack::from_data(l.data))).await;
            let read = read.unwrap_or_else(|_| Err("the reader failed".into())).map(|p| Rc::new(RefCell::new(p)));
            // (Not there any more: the user has moved on.)
            let Some(()) = app.whole.borrow_mut().iter_mut().find(|(e, _)| *e == entry).map(|(_, slot)| *slot = Some(read)) else { return };
            if app.wall.chosen().as_ref() == Some(&entry) {
                app.show_whole(&entry);
            }
        }));
    }

    /// Put a picture on view if it has been read; until then the last one stays.
    fn show_whole(&self, entry: &Entry) {
        if self.on_view.borrow().as_ref() == Some(entry) {
            return;
        }
        let read = self.whole.borrow().iter().find(|(e, _)| e == entry).and_then(|(_, read)| read.clone());
        match read {
            None => {}
            Some(Ok(picture)) => {
                self.message.set_visible(false);
                self.view.set_picture(Some(picture));
                *self.on_view.borrow_mut() = Some(entry.clone());
            }
            Some(Err(e)) => {
                inku_diag::log::warn(format!("a reference could not be shown: {e}"));
                self.say(&format!("Could not show {}: {e}", entry.name()));
            }
        }
    }

    /// Words in the place of the picture.
    fn say(&self, text: &str) {
        self.view.set_picture(None);
        *self.on_view.borrow_mut() = None;
        self.message.set_label(text);
        self.message.set_visible(true);
    }

    /// The pointer is on this (None: on nothing with a name).
    fn say_what(&self, what: Option<String>) {
        self.hint.replace(what);
        self.show_title();
    }

    /// The title: which of how many, how it is looked at, and last, where a long one may be cut, the name.
    /// (The desktop is told only what rarely changes: a new window title goes through the compositor.)
    fn show_title(&self) {
        let (title, window_title) = match (self.wall.chosen(), self.wall.at()) {
            (Some(entry), Some(at)) => {
                let (at, name) = (format!("{} / {}", at + 1, self.wall.len()), entry.name());
                let view = self.view.readout().map_or(String::new(), |v| format!(" · {v}"));
                (format!("{at}{view} · {name}"), format!("{at} · {name}"))
            }
            _ => ("References".into(), "References".into()),
        };
        let title = self.hint.borrow().clone().unwrap_or(title);
        if self.title.label() != title {
            self.title.set_label(&title);
        }
        if self.window.title().as_deref() != Some(window_title.as_str()) {
            self.window.set_title(Some(&window_title));
        }
    }
}
