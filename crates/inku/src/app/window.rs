//! Window helpers: refresh rate, monitor facts. (What every window of inku has is in `inku_ui::window`.)

use super::*;

/// Monitor facts for the diagnostic log (size, refresh rate, scale), once the window has one.
pub(super) fn log_display(window: &gtk::ApplicationWindow) {
    let Some(surface) = window.surface() else { return };
    let Some(monitor) = surface.display().monitor_at_surface(&surface) else { return };
    let size = monitor.geometry();
    let hz = inku_ui::window::refresh_hz(window).map_or("unknown refresh".to_string(), |hz| format!("{hz:.0} Hz"));
    log::fact("display", format!("{}x{} px, {hz}, scale {:.2}", size.width(), size.height(), monitor.scale()));
    log::fact("gtk", format!("{}.{}.{}", gtk::major_version(), gtk::minor_version(), gtk::micro_version()));
    let pacing = if inku_ui::pacing::free() { "inku (no frame waits a whole extra refresh)" } else { "the compositor (vsync)" };
    log::fact("frame_pacing", pacing.to_string());
    if let Some(renderer) = window.renderer() {
        log::fact("gsk_renderer", renderer.type_().name().to_string());
    }
}
