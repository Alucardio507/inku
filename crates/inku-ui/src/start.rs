//! How a program of inku starts: its log named, and everything that goes wrong caught in it

use gtk4::glib;
use inku_diag::log;

/// First thing in `main`, before anything can go wrong. `build` says which program and code this is.
pub fn start(build: String) {
    inku_diag::perf::tune_heap();
    if let Some(now) = glib::DateTime::now_local().ok().and_then(|d| d.format("%Y-%m-%d_%H-%M-%S").ok()) {
        log::set_launch_time(now.to_string()); // names this run's log
    }
    log::set_build(build);
    log::install_panic_hook();
    install_glib_capture(); // GTK / GDK / GSK / GLib warnings and criticals
    log::install_rust_log_capture(); // wgpu / naga / Vulkan driver warnings and errors
    answer_when_asked();
}

/// `kill -USR1`: the UI thread writes how things stand (`log::write_state`; `scripts/dev.sh live` asks after
/// every action). Before any other thread starts: they all leave the signal to the one that waits for it.
fn answer_when_asked() {
    // SAFETY: plain libc calls on a signal set of our own.
    let wait = unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, libc::SIGUSR1);
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        // Whoever investigates a frozen debug build may look at its threads (else only a parent process may).
        #[cfg(debug_assertions)]
        libc::prctl(libc::PR_SET_PTRACER, libc::PR_SET_PTRACER_ANY, 0, 0, 0);
        move || libc::sigwait(&set, &mut 0) == 0
    };
    _ = std::thread::Builder::new().name("asked".into()).spawn(move || {
        while wait() {
            glib::idle_add_once(log::write_state);
        }
    });
}

/// Send GTK / GDK / GSK / GLib warnings and criticals (the `Gsk-WARNING: Clipping is broken`
/// kind, which otherwise only appear on the terminal) into the log. The first of each kind is echoed to
/// stderr. Installed once at startup. (The writer, not a log handler: GTK's own messages are
/// structured ones, which no handler sees.)
fn install_glib_capture() {
    use gtk4::glib::{LogField, LogLevel, LogWriterOutput};
    use inku_diag::log::Level;
    glib::log_set_writer_func(|level, fields: &[LogField<'_>]| {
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
