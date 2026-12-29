//! A window of inku: no title bar of the desktop's, but a strip that does what one does (`title_bar`), and
//! rounded corners (`dress`). The folder worked in, at its left (`FolderButton`).

use crate::icon::{self, Icon};
use crate::kept::Kept;
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::rc::Rc;
use std::time::Duration;

/// The title changes this often at most: the zoom in it does in every frame.
const READABLE: Duration = Duration::from_millis(50);

/// The refresh rate of the monitor the window is on.
pub fn refresh_hz(window: &gtk::ApplicationWindow) -> Option<f64> {
    let surface = window.surface()?;
    let monitor = surface.display().monitor_at_surface(&surface)?;
    let mhz = monitor.refresh_rate();
    (mhz > 0).then(|| mhz as f64 / 1000.0)
}

/// The strip along the top edge, as tall as a title bar would be: it gives dragging, double-click to
/// maximise and the window menu exactly where a title bar would have them. In it: `title`, centred and
/// without a background, and the minimise / maximise / close buttons (which follow the desktop's button
/// layout) at the right. `start` goes at the left, `end` before those buttons.
pub fn title_bar(title: &gtk::Label, start: Option<&gtk::Widget>, end: Option<&gtk::Widget>) -> gtk::WindowHandle {
    title.add_css_class("ink-wintitle");
    // Long names and status text must never push the system window buttons off-screen.
    // Ellipsize the in-window copy; the full title remains available in the task switcher/title.
    title.set_ellipsize(gtk::pango::EllipsizeMode::End);
    title.set_width_chars(1); // small minimum so WindowControls always keep their space
    title.set_max_width_chars(64);
    title.set_hexpand(true);
    title.set_halign(gtk::Align::Fill);
    title.set_xalign(0.5);
    let controls = gtk::WindowControls::new(gtk::PackType::End);
    controls.set_hexpand(false);
    controls.set_halign(gtk::Align::End);
    let strip = gtk::CenterBox::new();
    strip.set_hexpand(true);
    strip.set_start_widget(start.map(|s| Kept::new(s, Duration::ZERO)).as_ref());
    strip.set_center_widget(Some(&Kept::new(title, READABLE)));
    let right = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    if let Some(end) = end {
        right.append(&Kept::new(end, Duration::ZERO));
    }
    right.append(&Kept::new(&controls, Duration::ZERO));
    strip.set_end_widget(Some(&right));
    let handle = gtk::WindowHandle::new();
    handle.add_css_class("ink-winbar");
    handle.set_child(Some(&strip));
    handle.set_height_request(TITLEBAR_HEIGHT);
    handle.set_halign(gtk::Align::Fill);
    handle.set_valign(gtk::Align::Start);
    fade_on_hover(handle.upcast_ref());
    handle
}

/// Windows narrower than this have no room for all the words of the title bar.
pub const NARROW: i32 = 760;

/// The folder worked in, for the start of the title bar: its icon and its name.
pub struct FolderButton {
    pub button: gtk::Button,
    name: gtk::Label,
    chosen: Cell<bool>,
}

impl FolderButton {
    /// `none`: what it says while there is no folder.
    pub fn new(none: &str) -> FolderButton {
        let name = gtk::Label::builder().label(none).ellipsize(gtk::pango::EllipsizeMode::End).max_width_chars(28).build();
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        row.append(&Icon::edged(icon::FOLDER));
        row.append(&name);
        let button = gtk::Button::builder().child(&row).focusable(false).focus_on_click(false).valign(gtk::Align::Center).css_classes(["tool", "folder"]).build();
        FolderButton { button, name, chosen: Cell::new(false) }
    }

    pub fn show(&self, folder: &Path) {
        self.chosen.set(true);
        self.name.set_label(&folder.file_name().map_or("/".into(), |n| n.to_string_lossy()));
    }

    /// The window is this wide now.
    pub fn fit(&self, width: i32) {
        self.name.set_visible(width >= NARROW || !self.chosen.get());
    }
}

/// The window goes without the desktop's title bar, `bar` (see `title_bar`) in its place. A zero-height
/// widget stands in as the titlebar: GTK still draws its client-side border and shadow and keeps the resize
/// edges, but there is no bar. Fullscreen is all content.
pub fn dress(window: &gtk::ApplicationWindow, bar: &gtk::WindowHandle) {
    let none = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    none.add_css_class("ink-no-bar"); // (GTK's own theme makes any titlebar 46 px high)
    window.set_titlebar(Some(&none));
    window.set_overflow(gtk::Overflow::Hidden); // the content follows the window's rounded corners
    round_bottom_corners(window);
    let bar = bar.clone();
    window.connect_fullscreened_notify(move |w| bar.set_visible(!w.is_fullscreen()));
}

/// Some GTK themes (KDE's Breeze: `window.csd { border-radius: 5px 5px 0 0 }`) round only the
/// top corners, because they expect a title bar on top and a square status area below. inku is
/// canvas edge to edge, so on those themes the bottom corners get the same radius as the top.
/// Themes that already round every corner (GTK's own, Adwaita) are left alone.
fn round_bottom_corners(window: &gtk::ApplicationWindow) {
    const CSS: &str = include_str!("window.css");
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

/// A button in whose menu something is pressed, not itself.
const IN_MENU: &str = "ink-in-menu";

/// A menu or panel at this side of its button, which leaves the pointer and the keyboard to the window: whoever makes it closes it.
/// (Hung here, not by `set_parent` alone: GTK takes a press in the menu for one of everything it is in, so of the button too, and the
/// rules for a pressed button would colour every text in the menu. They leave out what is marked here.)
pub fn popover(button: &gtk::Button, side: gtk::PositionType) -> gtk::Popover {
    let popover = gtk::Popover::builder().position(side).has_arrow(false).autohide(false).cascade_popdown(false).build();
    popover.set_parent(button);
    let menu = popover.downgrade();
    button.connect_state_flags_changed(move |b, _| {
        // (Not by taking the state from it: GTK would take it from all in the menu too.)
        if menu.upgrade().is_some_and(|m| m.state_flags().contains(gtk::StateFlags::ACTIVE)) {
            b.add_css_class(IN_MENU);
        } else {
            b.remove_css_class(IN_MENU);
        }
    });
    popover
}

/// F11: in and out of fullscreen. (The canvas refits an untouched view by itself.)
pub fn toggle_fullscreen(window: &gtk::ApplicationWindow) {
    if window.is_fullscreen() {
        window.unfullscreen();
    } else {
        window.fullscreen();
    }
}

/// The title bar stays a little quieter (still easy to read) until the pointer is over it. The fade is stepped on the frame
/// clock by real frame time (a CSS transition only advanced when something else redrew, so it
/// stuttered along with the pointer), and the tick runs only while it is fading.
fn fade_on_hover(widget: &gtk::Widget) {
    const FAINT: f64 = 0.8;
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
                let now = crate::pacing::frame_time(clock);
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
pub const TITLEBAR_HEIGHT: i32 = 34;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_press_in_a_menu_is_not_one_of_the_button_it_hangs_on() {
        if gtk::init().is_err() {
            return inku_diag::skip_test("no display");
        }
        let (button, active) = (gtk::Button::new(), gtk::StateFlags::ACTIVE);
        let menu = popover(&button, gtk::PositionType::Left);
        // (From what is pressed outwards, as GTK does it.)
        menu.set_state_flags(active, false);
        button.set_state_flags(active, false);
        assert!(button.has_css_class(IN_MENU) && menu.state_flags().contains(active));
        menu.unset_state_flags(active);
        button.unset_state_flags(active);
        button.set_state_flags(active, false);
        assert!(!button.has_css_class(IN_MENU), "pressed itself it is");
        for css in [include_str!("theme.css"), include_str!("../../inku/src/dock/dock.css")] {
            let all = css.lines().filter(|l| l.contains("button") && l.contains(":active") && !l.starts_with("/*"));
            all.for_each(|l| assert!(l.contains(IN_MENU), "it is left out: {l}"));
        }
        menu.unparent();
    }
}
