//! The window: the canvas with the picture and the folder's others around or under it (`view`), the Drawn check on its corner, and in the
//! title bar the folder, how much of it is drawn, the picture's name, and how it is looked at.
//! What things are called is said in the title bar, never in a tooltip: that would cover a picture.

use crate::folder::{self, Entry};
use crate::view::{Picture, PictureView};
use crate::wall::Wall;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use inku_doc::LayerStack;
use inku_settings as settings;
use inku_diag::perf;
use inku_ui::icon::{self, Icon};
use inku_ui::kept::Kept;
use inku_ui::perf_hud::{Line, PerfHud};
use inku_ui::window::{FolderButton, NARROW};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;


#[cfg(test)]
#[path = "trial.rs"]
mod trial;

/// Bytes of whole pictures kept, about: some large photos, many drawings.
const WHOLE: usize = 640 << 20;
/// Pictures read whole at once. (Flipping through a folder passes many: those passed are not read.)
const READERS: usize = 3;

/// A picture read whole, or being read.
struct Whole {
    entry: Entry,
    /// Which reading this is, whatever the file is called by its end.
    turn: u64,
    /// Its file got another name since the reading began: that may have failed for it.
    renamed: bool,
    /// None: still being read.
    read: Option<Result<Picture, String>>,
}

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
    /// The folder's name.
    called: FolderButton,
    /// How many are drawn, in words and as a bar; those are left out of the list, unless it is pressed.
    show_drawn: gtk::ToggleButton,
    count: gtk::Label,
    progress: gtk::ProgressBar,
    /// The living background (not there where inku has none).
    living: gtk::ToggleButton,
    /// What the frames cost: said nowhere, in the title or on the overlay, the next of them with each press.
    pace: gtk::Button,
    hud: Rc<PerfHud>,
    /// How the pictures are looked at: only the values, mirrored, the list around the picture or under it.
    values: gtk::ToggleButton,
    mirror: gtk::ToggleButton,
    around: gtk::ToggleButton,
    under: gtk::ToggleButton,
    /// Every picture of the folder, the drawn ones too.
    all: RefCell<Vec<Entry>>,
    /// The marks set and taken off in this folder, as the pictures are called now; the last can be undone.
    marks: RefCell<Vec<Entry>>,
    /// A file is being renamed.
    marking: Cell<bool>,
    folder: RefCell<Option<PathBuf>>,
    monitor: RefCell<Option<gio::FileMonitor>>,
    /// The chosen picture, those that may be next, and those looked at last, which are at the end; and how many readings there were.
    whole: RefCell<Vec<Whole>>,
    readings: Cell<u64>,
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

    let drawn = gtk::ToggleButton::builder().child(&Icon::new(icon::CHECK)).focus_on_click(false).css_classes(["drawn"]).build();
    view.set_badge(&Kept::new(&drawn, std::time::Duration::ZERO));
    let row = |children: [&gtk::Widget; 2]| {
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        children.into_iter().for_each(|c| row.append(c));
        row
    };
    let called = FolderButton::new("Open folder");
    let open = called.button.clone();
    let (count, progress) = (gtk::Label::new(None), gtk::ProgressBar::builder().valign(gtk::Align::Center).build());
    let show_drawn = gtk::ToggleButton::builder().child(&row([progress.upcast_ref(), count.upcast_ref()])).focus_on_click(false).visible(false).css_classes(["tool"]).build();
    let start = row([open.upcast_ref(), show_drawn.upcast_ref()]);
    let tool = |shape| gtk::ToggleButton::builder().child(&Icon::edged(shape)).focus_on_click(false).css_classes(["tool"]).build();
    let living = tool(icon::LIVING);
    living.set_visible(settings::living_backdrop());
    let pace = gtk::Button::builder().child(&Icon::edged(icon::PACE)).focus_on_click(false).visible(perf::enabled()).css_classes(["tool"]).build();
    let (values, mirror, around, under) = (tool(icon::VALUES), tool(icon::MIRROR), tool(icon::AROUND), tool(icon::UNDER));
    around.set_group(Some(&under));
    under.set_active(true);
    let end = gtk::Box::new(gtk::Orientation::Horizontal, 2);
    end.append(&pace);
    end.append(&living);
    end.append(&values);
    end.append(&mirror);
    around.set_margin_start(10);
    end.append(&around);
    end.append(&under);
    for side in [&start, &end] {
        side.set_valign(gtk::Align::Center);
    }
    let title = gtk::Label::new(None);
    let title_bar = inku_ui::window::title_bar(&title, Some(start.upcast_ref()), Some(end.upcast_ref()));
    title.set_ellipsize(gtk::pango::EllipsizeMode::Middle); // (a long name is cut, not what comes after it)
    picture.add_overlay(&title_bar);
    let hud = PerfHud::new(view.frames(), vec![Line::new("List", glib::clone!(#[weak(rename_to = wall)] view.wall(), #[upgrade_or] None, move |_| Some(wall.costs())))]);
    picture.add_overlay(&hud.widget);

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
        called,
        show_drawn,
        count,
        progress,
        living,
        pace,
        hud,
        values,
        mirror,
        around,
        under,
        all: RefCell::default(),
        marks: RefCell::default(),
        marking: Cell::default(),
        folder: RefCell::default(),
        monitor: RefCell::default(),
        whole: RefCell::default(),
        readings: Cell::default(),
        on_view: RefCell::default(),
        listing: Cell::default(),
        listed: Cell::default(),
    });
    app.view.connect_view(glib::clone!(#[weak] app, move || {
        app.show_title();
        app.show_tools();
        app.message.set_margin_bottom(app.view.below()); // (in the picture's place)
    }));
    glib::timeout_add_seconds_local(1, glib::clone!(#[weak(rename_to = view)] app.view, #[upgrade_or] glib::ControlFlow::Break, move || {
        view.tend();
        glib::ControlFlow::Continue
    }));
    app.view.connect_hover(glib::clone!(#[weak] app, move |name| app.say_what(name)));
    let said = [
        (open.upcast_ref::<gtk::Widget>(), "Open a folder  ·  Ctrl+O"),
        (app.show_drawn.upcast_ref(), "Show the drawn ones too, or not  ·  Ctrl+D"),
        (app.drawn.upcast_ref(), "Drawn, or not  ·  D"),
        (app.living.upcast_ref(), "The living background  ·  B"),
        (app.pace.upcast_ref(), "Performance: in the title, as a panel, off  ·  P"),
        (app.values.upcast_ref(), "Only the values  ·  hold M"),
        (app.mirror.upcast_ref(), "Mirror  ·  H"),
        (app.around.upcast_ref(), "The others around the picture  ·  L"),
        (app.under.upcast_ref(), "The others under the picture  ·  L"),
    ];
    for (widget, what) in said {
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
    app.living.connect_toggled(glib::clone!(#[weak] app, move |b| {
        settings::set_references_backdrop(b.is_active());
        app.view.set_living(b.is_active());
    }));
    app.living.set_active(settings::living_backdrop() && settings::references_backdrop());
    app.pace.connect_clicked(glib::clone!(#[weak] app, move |_| app.next_pace()));
    if perf::enabled() {
        app.hud.watch(&app.window, glib::clone!(#[weak] app, move || app.show_title()));
        app.show_pace();
    }
    // (As with the check: `show_tools` sets them to how it is.)
    app.values.connect_toggled(glib::clone!(#[weak] app, move |_| app.hold_values(false)));
    app.mirror.connect_toggled(glib::clone!(#[weak] app, move |b| {
        if b.is_active() != app.view.mirrored() {
            app.view.flip(true);
        }
    }));
    app.around.connect_toggled(glib::clone!(#[weak] app, move |b| {
        if b.is_active() != app.view.is_around() {
            app.put_around(b.is_active());
        }
    }));
    app.wall.connect_aimed(glib::clone!(#[weak] app, move |entry| {
        // (One at a time, and never beside the chosen one.)
        if app.whole.borrow().iter().all(|w| w.read.is_some()) {
            app.read(&entry);
        }
    }));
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
        let [b_held, h_held, d_held, l_held, p_held, f11_held] = [(); 6].map(|_| Rc::new(Cell::new(false)));
        keys.connect_key_pressed(glib::clone!(#[weak(rename_to = app)] self, #[strong] b_held, #[strong] h_held, #[strong] d_held, #[strong] l_held, #[strong] p_held, #[strong] f11_held, #[upgrade_or] glib::Propagation::Proceed, move |_, key, _, mods| {
            let ctrl = mods.contains(gdk::ModifierType::CONTROL_MASK);
            match key.to_lower() {
                gdk::Key::o if ctrl => app.ask_folder(),
                gdk::Key::z if ctrl => app.undo_mark(),
                gdk::Key::d if ctrl && app.show_drawn.is_sensitive() => app.show_drawn.set_active(!app.show_drawn.is_active()),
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
                        app.put_around(!app.view.is_around());
                    }
                }
                gdk::Key::b if app.living.is_visible() => {
                    if !b_held.replace(true) {
                        inku_diag::actions::did("switch the living background on or off");
                        app.living.set_active(!app.living.is_active());
                    }
                }
                gdk::Key::p if app.pace.is_visible() => {
                    if !p_held.replace(true) {
                        app.next_pace();
                    }
                }
                gdk::Key::m => app.hold_values(true),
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
        keys.connect_key_released(glib::clone!(#[weak(rename_to = app)] self, #[strong] b_held, #[strong] h_held, #[strong] d_held, #[strong] l_held, #[strong] p_held, #[strong] f11_held, move |_, key, _, _| match key.to_lower() {
            gdk::Key::m => app.hold_values(false),
            gdk::Key::b => b_held.set(false),
            gdk::Key::h => h_held.set(false),
            gdk::Key::d => d_held.set(false),
            gdk::Key::l => l_held.set(false),
            gdk::Key::p => p_held.set(false),
            gdk::Key::F11 => f11_held.set(false),
            _ => {}
        }));
        self.window.add_controller(keys);
        // A key let go in another window never reaches this one.
        self.window.connect_is_active_notify(glib::clone!(#[weak(rename_to = app)] self, move |_| {
            app.hold_values(false);
            app.view.live_on();
            b_held.set(false);
            h_held.set(false);
            d_held.set(false);
            l_held.set(false);
            p_held.set(false);
            f11_held.set(false);
        }));
    }

    /// Off, in the title, as the overlay, and off again.
    fn next_pace(&self) {
        inku_diag::actions::did("show the performance in the title, as a panel, or not");
        let (title, panel) = (settings::references_performance_in_title(), settings::references_performance_overlay());
        settings::set_references_performance_in_title(!title && !panel);
        settings::set_references_performance_overlay(title);
        self.show_pace();
        self.show_title();
    }

    fn show_pace(&self) {
        let (title, panel) = (settings::references_performance_in_title(), settings::references_performance_overlay());
        self.hud.show(title, panel);
        if title || panel {
            self.pace.add_css_class("on");
        } else {
            self.pace.remove_css_class("on");
        }
    }

    fn put_around(&self, around: bool) {
        inku_diag::actions::did("put the list around or under the picture");
        if !self.view.set_around(around) {
            self.view.notice("The window is too narrow for the list around the picture");
        }
    }

    /// M is held, or not: only the values are seen, also while their button is pressed.
    fn hold_values(&self, held: bool) {
        self.view.set_values(held || self.values.is_active());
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
        self.called.show(folder.canonicalize().as_deref().unwrap_or(&folder));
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

    /// Put the pictures to show on the wall: those not drawn yet, or all.
    fn fill(self: &Rc<Self>, choose: Option<&Path>) {
        let (drawn, all) = (self.all.borrow().iter().filter(|e| e.is_drawn()).count(), self.all.borrow().len());
        if drawn == 0 {
            self.show_drawn.set_active(false); // (not left on with nothing to say so)
        }
        let hide = !self.show_drawn.is_active() && drawn > 0;
        self.count.set_label(&format!("{drawn} of {all} drawn{}", if hide { ", left out" } else { "" }));
        self.progress.set_fraction(drawn as f64 / all.max(1) as f64);
        self.show_drawn.set_visible(all > 0);
        self.show_drawn.set_sensitive(drawn > 0);
        let shown = self.all.borrow().iter().filter(|e| !(hide && e.is_drawn())).cloned().collect();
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
            app.whole.borrow_mut().retain(|w| w.entry != entry || !matches!(w.read, Some(Err(_)))); // (it may have failed for just that)
            app.whole.borrow_mut().iter_mut().filter(|w| w.entry == entry).for_each(|w| (w.entry, w.renamed) = (now.clone(), true));
            app.on_view.borrow_mut().iter_mut().filter(|e| **e == entry).for_each(|e| *e = now.clone());
            app.marks.borrow_mut().iter_mut().filter(|e| **e == entry).for_each(|e| *e = now.clone());
            app.view.notice(match (undo, now.is_drawn()) {
                (true, _) => "Undone",
                (false, true) => "Drawn  ·  Ctrl+Z to undo",
                (false, false) => "Not drawn  ·  Ctrl+Z to undo",
            });
            app.wall.renamed(&entry, &now);
            // (If it is left out now, the next one is chosen in its place.)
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
        let Some(chosen) = chosen else { return };
        self.read(&chosen);
        self.show_whole(&chosen);
        self.read_beside(at);
    }

    /// Once the chosen picture is there, read the ones before and after it. Let go of the ones looked at longest ago, if they are many.
    fn read_beside(self: &Rc<Self>, at: usize) {
        let beside: Vec<Entry> = [Some(at), at.checked_add(1), at.checked_sub(1)].into_iter().flatten().filter_map(|at| self.wall.entry(at)).collect();
        if self.on_view.borrow().as_ref() == self.wall.entry(at).as_ref() {
            beside.iter().for_each(|entry| self.read(entry));
        }
        let mut whole = self.whole.borrow_mut();
        let bytes = |read: &Option<Result<Picture, String>>| match read {
            Some(Ok(p)) => p.borrow().width() as usize * p.borrow().height() as usize * 4,
            _ => 0,
        };
        let mut kept: usize = whole.iter().map(|w| bytes(&w.read)).sum();
        let mut gone = Vec::new();
        whole.retain_mut(|Whole { entry, read, .. }| {
            let stays = kept <= WHOLE || read.is_none() || beside.contains(entry);
            if !stays {
                kept -= bytes(read);
                gone.extend(read.take().and_then(Result::ok).and_then(Rc::into_inner));
            }
            stays
        });
        if !gone.is_empty() {
            gio::spawn_blocking(move || drop(gone)); // (a large one takes a while)
        }
    }

    /// Read a picture whole, unless that was done or is under way, or enough are (the chosen one has its turn after them).
    fn read(self: &Rc<Self>, entry: &Entry) {
        {
            let mut whole = self.whole.borrow_mut();
            if let Some(there) = whole.iter().position(|w| w.entry == *entry) {
                let there = whole.remove(there);
                return whole.push(there);
            }
            if whole.iter().filter(|w| w.read.is_none()).count() >= READERS {
                return;
            }
        }
        let turn = self.readings.get() + 1;
        self.readings.set(turn);
        self.whole.borrow_mut().push(Whole { entry: entry.clone(), turn, renamed: false, read: None });
        let path = entry.path.clone();
        glib::spawn_future_local(glib::clone!(#[weak(rename_to = app)] self, async move {
            let read = gio::spawn_blocking(move || inku_picture::load_drawing(&path, &Default::default()).map(|l| LayerStack::from_data(l.data))).await;
            let read = read.unwrap_or_else(|_| Err("the reader failed".into())).map(|p| Rc::new(RefCell::new(p)));
            {
                let mut whole = app.whole.borrow_mut();
                // (Not there any more: the folder is another.)
                let Some(at) = whole.iter().position(|w| w.turn == turn) else { return };
                if read.is_err() && whole[at].renamed {
                    whole.remove(at); // (once more, if it is still wanted)
                } else {
                    whole[at].read = Some(read);
                }
            }
            let (Some(chosen), Some(at)) = (app.wall.chosen(), app.wall.at()) else { return };
            app.read(&chosen);
            if app.whole.borrow().iter().any(|w| w.turn == turn && w.entry == chosen) {
                app.show_whole(&chosen);
            }
            app.read_beside(at);
        }));
    }

    /// Put a picture on view if it has been read; until then the last one stays.
    fn show_whole(&self, entry: &Entry) {
        if self.on_view.borrow().as_ref() == Some(entry) {
            return;
        }
        let read = self.whole.borrow().iter().find(|w| w.entry == *entry).and_then(|w| w.read.clone());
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

    /// The buttons in the title bar as things are, and as many of its words as there is room for.
    fn show_tools(&self) {
        self.mirror.set_active(self.view.mirrored());
        if self.view.is_around() { &self.around } else { &self.under }.set_active(true);
        let room = self.view.width() >= NARROW;
        self.called.fit(self.view.width());
        self.progress.set_visible(room);
    }

    /// The title: the picture's name and how it is looked at.
    /// (The desktop is told only what rarely changes, with which of how many it is: a new window title goes through the compositor.)
    fn show_title(&self) {
        let (name, view, window_title) = match (self.wall.chosen(), self.wall.at()) {
            (Some(entry), Some(at)) => (entry.title(), self.view.readout().unwrap_or_default(), format!("{} / {} · {}", at + 1, self.wall.len(), entry.name())),
            _ => ("References".into(), String::new(), "References".into()),
        };
        let (name, view) = self.hint.borrow().clone().map_or((name, view), |hint| (hint, String::new()));
        let mut title = if view.is_empty() { name } else { format!("{name}  ·  {view}") };
        let costs = self.hud.title();
        if !costs.is_empty() {
            title = format!("{title}  ·  {costs}");
        }
        if self.title.label() != title {
            self.title.set_label(&title);
        }
        if self.window.title().as_deref() != Some(window_title.as_str()) {
            self.window.set_title(Some(&window_title));
        }
    }
}
