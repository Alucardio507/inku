//! App entry and the list of every shortcut (the window is in `window`)
//!
//! inku references: pictures to draw from, beside inku. Give it a folder, or open one in it.
//!
//! Open a folder ... Ctrl+O  (it opens the last one by itself)
//! Previous, next .. Left, Right (or a click at the picture's left or right side, or on one below: Up, Down there)
//! Move ............ drag (pen, left or middle button); with Ctrl zooms, with Shift rolls (not the middle button: it moves)
//! Zoom ............ scroll wheel (around the cursor; over the pictures below with Shift), out until all rows below are in sight and a bit farther;
//!                   at the window's sides it always zooms, no key needed
//! Scroll .......... scroll wheel over the pictures below, or their bar
//! Roll ............ Ctrl+Shift + scroll wheel (around the cursor)
//! The list ........ L  (around the picture, or only under it; in a narrow window always under it)
//! Drawn ........... D  (or the round check): the file is renamed (`pose_drawn.jpg`), grey in the list from then on
//! Undo ............ Ctrl+Z  (the last marks set or taken off, in this folder)
//! Show drawn ...... Ctrl+D  (or a click on how many are drawn): they are left out of the list, until then and once more after
//! Fullscreen ...... F11
//! Reset view ...... Home  (upright and fitted)
//! Mirror .......... H (horizontal)   Shift+H (vertical); stays on for the next pictures
//! Value view ...... hold M  (brightness only while held, the pictures below too)
//! Background ...... B  (inku's living one, in the picture's colours, or a plain one)
//! Performance ..... P  (in the title, then as a panel, then off)
//! Name ............ point at a picture below: the title bar says it

mod bricks;
mod folder;
mod view;
mod wall;
mod window;

use gtk4 as gtk;
use gtk::{gio, glib, prelude::*};
use inku_diag::log;
use inku_settings as settings;
use std::path::PathBuf;

fn main() -> glib::ExitCode {
    inku_ui::pacing::prepare(false); // (first: it sets GDK_DEBUG, before any thread or GTK exists)
    inku_ui::start::start(format!("references window {}", env!("CARGO_PKG_VERSION")));
    inku_gpu::on_ready(|ctx| drop(inku_mip::kernels(ctx)));
    inku_gpu::initialize_async();
    let folder = std::env::args_os().nth(1).map(PathBuf::from);
    let app = gtk::Application::builder().application_id("dev.barebones.inku.references").flags(gio::ApplicationFlags::NON_UNIQUE).build();
    app.connect_activate(move |app| {
        settings::init();
        inku_backdrop::tune::init();
        log::start();
        log::set_enabled(settings::diagnostic_log());
        window::build(app, folder.clone());
    });
    glib::timeout_add_seconds_local(1, || {
        log::tick();
        glib::ControlFlow::Continue
    });
    let code = app.run_with_args::<&str>(&[]); // (the folder is ours to read, not GTK's)
    settings::flush();
    log::shutdown();
    code
}
