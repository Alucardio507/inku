//! Window helpers: fullscreen, refresh rate, the title bar's north arrow, fading on hover,
//! rounded corners.

use super::*;

/// Some GTK themes (KDE's Breeze: `window.csd { border-radius: 5px 5px 0 0 }`) round only the
/// top corners, because they expect a title bar on top and a square status area below. inku is
/// canvas edge to edge, so on those themes the bottom corners get the same radius as the top.
/// Themes that already round every corner (GTK's own, Adwaita) are left alone.
pub(super) fn round_bottom_corners(window: &gtk::ApplicationWindow) {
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

/// F11: in and out of fullscreen. (The canvas refits an untouched view by itself.)
pub(super) fn toggle_fullscreen(window: &gtk::ApplicationWindow) {
    if window.is_fullscreen() {
        window.unfullscreen();
    } else {
        window.fullscreen();
    }
}

/// Refresh rate of the screen the window is on, in Hz, if the system says.
pub(crate) fn refresh_hz(window: &gtk::ApplicationWindow) -> Option<f64> {
    let surface = window.surface()?;
    let monitor = surface.display().monitor_at_surface(&surface)?;
    let mhz = monitor.refresh_rate();
    (mhz > 0).then(|| mhz as f64 / 1000.0)
}

/// Monitor facts for the diagnostic log (size, refresh rate, scale), once the window has one.
pub(super) fn log_display(window: &gtk::ApplicationWindow) {
    let Some(surface) = window.surface() else { return };
    let Some(monitor) = surface.display().monitor_at_surface(&surface) else { return };
    let size = monitor.geometry();
    let hz = refresh_hz(window).map_or("unknown refresh".to_string(), |hz| format!("{hz:.0} Hz"));
    log::fact("display", format!("{}x{} px, {hz}, scale {:.2}", size.width(), size.height(), monitor.scale()));
    log::fact("gtk", format!("{}.{}.{}", gtk::major_version(), gtk::minor_version(), gtk::micro_version()));
    let pacing = if super::pacing::free() { "inku (no frame waits a whole extra refresh)" } else { "the compositor (vsync)" };
    log::fact("frame_pacing", pacing.to_string());
    if let Some(renderer) = window.renderer() {
        log::fact("gsk_renderer", renderer.type_().name().to_string());
    }
}

/// An arrow pointing where the top of the canvas is on screen (↑ when upright). A straight
/// arrow only when the canvas is exactly on a quarter turn; any other roll shows the diagonal
/// of the quadrant it is in (1° is ↗, 359° is ↖), so a slight roll is never hidden.
/// `angle` is the view's roll in degrees, clockwise; a top-bottom mirror turns the canvas's
/// top downwards first (a left-right one does not move it).
pub(super) fn north_arrow(angle: f64, (_, flip_y): (bool, bool)) -> char {
    const CARDINAL: [char; 4] = ['↑', '→', '↓', '←'];
    const DIAGONAL: [char; 4] = ['↗', '↘', '↙', '↖'];
    /// Float noise from rolling there and back, far below any visible roll.
    const EXACT_DEG: f64 = 1e-3;
    let bearing = (if flip_y { angle + 180.0 } else { angle }).rem_euclid(360.0);
    let nearest = (bearing / 90.0).round();
    if (bearing - nearest * 90.0).abs() < EXACT_DEG {
        CARDINAL[(nearest as usize) % 4]
    } else {
        DIAGONAL[(bearing / 90.0).floor() as usize % 4]
    }
}

/// The title bar stays a little quieter (still easy to read) until the pointer is over it. The fade is stepped on the frame
/// clock by real frame time (a CSS transition only advanced when something else redrew, so it
/// stuttered along with the pointer), and the tick runs only while it is fading.
pub(super) fn fade_on_hover(widget: &gtk::Widget) {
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
pub(super) const TITLEBAR_HEIGHT: i32 = 34;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn north_arrow_follows_the_roll_and_the_vertical_mirror() {
        assert_eq!(north_arrow(0.0, (false, false)), '↑');
        assert_eq!(north_arrow(90.0, (false, false)), '→', "rolled clockwise, the top is on the right");
        assert_eq!(north_arrow(359.0, (false, false)), '↖', "slightly off north shows the side it leans to");
        assert_eq!(north_arrow(1.0, (false, false)), '↗');
        assert_eq!(north_arrow(91.0, (false, false)), '↘');
        assert_eq!(north_arrow(-90.0, (false, false)), '←');
        assert_eq!(north_arrow(360.0 - 1e-9, (false, false)), '↑', "float noise is still exact");
        assert_eq!(north_arrow(30.0, (true, false)), '↗', "a left-right mirror leaves the top where it is");
        assert_eq!(north_arrow(0.0, (false, true)), '↓');
        assert_eq!(north_arrow(5.0, (false, true)), '↙');
    }
}
