//! The application: its window and wiring (`build_ui`), the file status in the title bar, the
//! save / open / new flows and the cards that ask before anything is lost.

use crate::{bench, perf_hud, settings};
use inku_file as io;
use inku_core::calc;
use inku_core::compute;
use inku_diag::log;
use inku_diag::perf;
use crate::canvas::{self, InkCanvas};
use crate::dock::Dock;
use crate::names::DrawingName;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

mod file_status;
mod ask;
mod files;
mod gpu_lost;
mod report;
mod size_card;
mod window;
pub(crate) mod pacing;

use self::{ask::*, file_status::*, files::*, gpu_lost::*, report::*, size_card::*, window::*};
pub(crate) use self::window::refresh_hz;

/// No input for this long and the clock stops: thinking counts, walking away does not.
const IDLE_AFTER: Duration = Duration::from_secs(60);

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
    /// The in-window title as last set: it is only set again when it really changes.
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
            self.title_label.set_text(&title); // clipped in-window copy keeps WindowControls visible
            self.title_label.set_tooltip_text(Some(&title)); // full text remains available on hover
            *self.last_title.borrow_mut() = title;
        }
        // The task bar and window switcher get only what rarely changes: a new window title
        // goes through the compositor (KWin redraws its task bar entry), and the readout, the
        // zoom and the time spent would send one up to every frame, costing frames at 240 Hz.
        let window_title = format!("{dirty}{name}{tool}{layer}{SEP}{cw}×{ch}{SEP}{app_name}");
        if self.window.title().as_deref() != Some(window_title.as_str()) {
            self.window.set_title(Some(&window_title));
        }
    }

    fn remember_dir(&self, file: &gio::File) {
        *self.last_dir.borrow_mut() = file.parent();
        if let Some(path) = self.last_dir.borrow().as_ref().and_then(|dir| dir.path()) {
            settings::set_last_save_folder(Some(&path));
        }
    }

    /// The folder Ctrl+S saves to without asking, if there is one (and it is still there and
    /// writable: a drive unplugged or a folder made read-only since sends Ctrl+S to the chooser).
    fn quick_save_folder(&self) -> Option<PathBuf> {
        self.save_folder.borrow().clone().filter(|d| folder_writable(d))
    }

    /// Before a save: if the quick-save folder is no longer usable, forget it and say why, so
    /// the file chooser that follows is not a surprise.
    fn check_save_folder(&self) {
        let lost = self.save_folder.borrow().clone().filter(|d| !folder_writable(d));
        if let Some(dir) = lost {
            *self.save_folder.borrow_mut() = None;
            let name = dir.file_name().map_or_else(|| dir.to_string_lossy(), |n| n.to_string_lossy()).into_owned();
            let why = if dir.is_dir() { "can no longer be written to" } else { "is gone (a drive unplugged?)" };
            log::warn(format!("Quick-save folder {} {why}", dir.display()));
            self.canvas.notice(&format!("The folder “{name}” {why}: choose where to save"));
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

    /// Ask before something replaces or throws away work (see `Ask`). Resolves once the card
    /// is answered; closing it any other way (Esc, the compositor) counts as `Answer::Keep`.
    /// `ask`, for a question a file action asks before it does anything (New's and Open's
    /// "Discard unsaved changes?"): while the card waits, `busy` is let go, so a card stacked on
    /// it (Quit) can still offer Save. (The keys behind the card are blocked meanwhile anyway.)
    async fn ask_waiting(&self, q: Ask<'_>) -> Answer {
        let was = self.busy.replace(false);
        let answer = self.ask(q).await;
        self.busy.set(was);
        answer
    }

    async fn ask(&self, q: Ask<'_>) -> Answer {
        let slot: Rc<(Cell<Option<Answer>>, RefCell<Option<std::task::Waker>>)> = Rc::default();
        show_ask(self, &q, {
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

// ---- window ----------------------------------------------------------------

pub(crate) fn build_ui(gtk_app: &gtk::Application) {
    // A benchmark runs on the default settings (in memory only) unless asked otherwise.
    if bench::requested().is_some() && !bench::user_settings() {
        settings::init_defaults();
    } else {
        settings::init();
        crate::backdrop::tune::init();
    }
    log::start();
    log::set_enabled(settings::diagnostic_log()); // before the GPU thread starts, to catch its messages
    log::fact("debug_switches", inku_diag::flags::summary());
    // Every subsystem's GPU kernels compile on the device's init thread, before they are needed.
    inku_gpu::on_ready(inku_brush::warm_up);
    inku_gpu::on_ready(inku_mip::warm_up);
    inku_gpu::on_ready(inku_fx::gpu_fx::warm_up);
    inku_gpu::initialize_async();
    crate::theme::install();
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
    let perf_hud = perf_hud::PerfHud::new(canvas.frames());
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
        last_dir: RefCell::new(settings::last_save_folder().filter(|path| path.is_dir()).map(gio::File::for_path)),
        save_folder: RefCell::new(None),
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

    follow_settings(&app);
    wait_for_gpu(&app);
    watch_gpu(&app);
    // ---- frame statistics (title bar) ----
    if perf::enabled() {
        time_the_rest();
        // Count every frame GTK paints, on the frame clock's own time.
        let frames = canvas.frames();
        window.connect_realize(move |w| {
            if let Some(clock) = w.frame_clock() {
                let frames = frames.clone();
                clock.connect_after_paint(move |c| frames.frame(c.frame_time()));
            }
        });
    }

    count_time_spent(&app);
    wire_keyboard(&app);
    focus_on_hover(&app);
    wire_closing(&app);
    pacing::attach(&window);
    // (in this order: handlers of one signal run in the order they were connected)
    window.present();
    canvas.grab_focus();

    // INKU_BENCH=quick|full|<names>: run the scripted benchmark, write its report, quit.
    if let Some(scenarios) = bench::requested() {
        app.force_close.set(true);
        bench::start(gtk_app, &window, &canvas, scenarios, app.dock.bench_ui());
    }
}

/// The dock's settings take effect at once (title, overlay, log, window shape), and its
/// canvas size button opens the size card.
fn follow_settings(app: &Rc<App>) {
    {
        let weak = Rc::downgrade(app);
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
        let weak = Rc::downgrade(app);
        app.dock.connect_canvas_size_request(move || {
            if let Some(app) = weak.upgrade() {
                size_card(app, SizeCard::Default);
            }
        });
    }
    let weak = Rc::downgrade(app);
    app.dock.connect_report_request(move || {
        if let Some(app) = weak.upgrade() {
            ask_report(&app);
        }
    });
}

/// GPU initialisation is asynchronous so the window appears immediately. Once the device is
/// ready, one redraw invalidates the mip cache's backend signature and moves zoomed-out tiles
/// from the matching CPU fallback to GPU Lanczos3.
fn wait_for_gpu(app: &Rc<App>) {
    {
        let weak = Rc::downgrade(app);
        glib::timeout_add_local(Duration::from_millis(35), move || {
            let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
            if inku_gpu::initialization_finished() {
                if inku_mip::supports_lanczos3() {
                    app.canvas.queue_draw();
                }
                glib::ControlFlow::Break
            } else {
                glib::ControlFlow::Continue
            }
        });
    }
}

/// Unsaved work time on the drawing, shown in the title (zero again on save, open and new).
fn count_time_spent(app: &Rc<App>) {
    let window = &app.window;
    let canvas = &app.canvas;
    {
        // Any input in the window counts as activity (observed only: nothing is consumed).
        let activity = gtk::EventControllerLegacy::new();
        activity.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(app);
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
        let weak = Rc::downgrade(app);
        glib::timeout_add_seconds_local(1, move || {
            let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
            if app.window.is_active() && app.last_activity.get().elapsed() < IDLE_AFTER {
                app.spent_secs.set(app.spent_secs.get() + 1);
            }
            app.canvas.relieve_memory();
            app.update_title(); // only sets the title if something in it changed
            if !log::has_fact("display") {
                log_display(&app.window);
            }
            app.canvas.log_snapshot();
            log::tick(); // samples memory now and then, writes only when something changed
            glib::ControlFlow::Continue
        });

        // The performance readout is refreshed ten times a second (raw per-frame numbers, see perf.rs).
        if perf::enabled() {
            let weak = Rc::downgrade(app);
            glib::timeout_add_local(std::time::Duration::from_millis(100), move || {
                let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
                let title_perf = app.performance_in_title.get();
                let hud_on = app.perf_hud.is_visible();
                if title_perf || hud_on {
                    let (now, hz) = (glib::monotonic_time(), refresh_hz(&app.window));
                    if title_perf {
                        *app.perf_text.borrow_mut() = app.canvas.frames().summary(now, hz);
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
}

/// The keyboard: every shortcut (the list is at the top of main.rs).
fn wire_keyboard(app: &Rc<App>) {
    let window = &app.window;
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
                // Space with any modifier: Ctrl+Space then a drag zooms, Shift+Space rolls,
                // whichever key went down first.
                gdk::Key::space => app.canvas.set_space(true),
                _ if ctrl => return false,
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
            // Ctrl up turns a zooming view drag back into a pan.
            gdk::Key::Control_L | gdk::Key::Control_R => {
                app.canvas.set_ctrl(false);
                app.canvas.end_resize(); // (Ctrl or Alt up ends a Ctrl+Alt+drag brush resize)
            }
            gdk::Key::Alt_L | gdk::Key::Alt_R => app.canvas.end_resize(),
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

            if matches!(k, gdk::Key::Control_L | gdk::Key::Control_R) {
                app.canvas.set_ctrl(true); // a pan in progress becomes a zoom drag, at once
            }
            if k == gdk::Key::F12 {
                ask_report(&app);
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
                    gdk::Key::v => app.canvas.paste(shift), // Shift: onto a new layer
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
                        glib::spawn_future_local(new_file(app.clone(), None, None, None));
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
            app.canvas.set_ctrl(false);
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
}

/// Focus on hover.
fn focus_on_hover(app: &Rc<App>) {
    let window = &app.window;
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
            let (app, asked) = (Rc::downgrade(app), asked.clone());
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
}

/// Closing the window: never while a save runs, and only after asking about unsaved work.
fn wire_closing(app: &Rc<App>) {
    let window = &app.window;
    {
        // The colour wheel panel is taken out of the overlay before the window goes.
        let app = app.clone();
        window.connect_close_request(move |_| {
            app.dock.teardown();
            settings::flush();
            crate::backdrop::tune::flush();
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
}

/// Time how long the main loop waits for something to do (`perf::ui_rested`).
fn time_the_rest() {
    use glib::ffi;
    unsafe extern "C" fn poll(fds: *mut ffi::GPollFD, count: std::ffi::c_uint, timeout: std::ffi::c_int) -> std::ffi::c_int {
        let from = Instant::now();
        // SAFETY: GLib's own arguments, handed on to the function it calls by default.
        let ready = unsafe { ffi::g_poll(fds, count, timeout) };
        perf::ui_rested(from.elapsed());
        ready
    }
    // SAFETY: the default context, before its loop polls again; `poll` keeps `g_poll`'s contract.
    unsafe { ffi::g_main_context_set_poll_func(ffi::g_main_context_default(), Some(poll)) };
}

/// Send GTK / GDK / GSK / GLib warnings and criticals (the `Gsk-WARNING: Clipping is broken`
/// kind, which otherwise only appear on the terminal) into the log. The first of each kind is echoed to
/// stderr. Installed once at startup. (The writer, not a log handler: GTK's own messages are
/// structured ones, which no handler sees.)
pub(crate) fn install_glib_capture() {
    use gtk4::glib::{LogField, LogLevel, LogWriterOutput};
    use inku_diag::log::{self, Level};
    gtk4::glib::log_set_writer_func(|level, fields: &[LogField<'_>]| {
        let field = |key: &str| fields.iter().find(|f| f.key() == key).and_then(|f| f.value_str()).unwrap_or("");
        let (domain, message) = (field("GLIB_DOMAIN"), field("MESSAGE"));
        let (label, kind) = match level {
            LogLevel::Error => ("ERROR", Some(Level::Error)),
            LogLevel::Critical => ("CRITICAL", Some(Level::Error)),
            // (GDK's own bookkeeping of when a frame was shown, off by one at a popover: nothing is wrong.)
            LogLevel::Warning if message.contains("gdk_frame_timings_") => ("WARNING", Some(Level::Info)),
            LogLevel::Warning => ("WARNING", Some(Level::Warn)),
            _ => ("Message", None),
        };
        let print = match kind {
            Some(kind) => log::record(kind, format!("{domain}: {message}")), // (a repeat is only counted)
            None => std::env::var_os("G_MESSAGES_DEBUG").is_some(),
        };
        if print {
            eprintln!("{domain}-{label}: {message}");
        }
        LogWriterOutput::Handled
    });
}
