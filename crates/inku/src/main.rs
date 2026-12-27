//! App entry and the list of every shortcut (the window and its wiring are in `app`)
//!
//! inku: a barebones pressure-sensitive pixel canvas.
//!
//! Draw ............ pen tip / left mouse button (square brush, pressure = size)
//! Erase ........... flip the pen
//! Pan ............. middle mouse button drag, or hold Space + drag
//! Zoom ............ scroll wheel (around the cursor), or hold Space+Ctrl + drag (pen friendly:
//!                   right or up zooms in, left or down out, around the point pressed)
//! Roll view ....... Ctrl+Shift + scroll wheel (turns around the middle of the window; sticks to
//!                   0, 90, 180 and 270 degrees, where the picture is as crisp as unrolled),
//!                   or hold Space+Shift + drag left / right (around the point pressed).
//!                   With the middle button, Ctrl / Shift + drag zoom / roll the same way
//! Reset view ...... Home  (upright and fitted)
//! Mirror view ..... H (horizontal)   Shift+H (vertical)
//! Value view ...... hold M  (the canvas fades to brightness only while held; view only, never saved)
//! Canvas frame .... hold N  (rule-of-thirds guides while held; drag an edge or corner of the canvas
//!                   to resize it, live: it snaps to 1:1, 4:3, 3:2, 16:9, 16:10, 5:4, 2:1, 21:9
//!                   (either way round) and to its own ratio and edges; Shift drags freely,
//!                   Esc cancels; let go to apply, one undo step for every layer)
//! Undo / redo ..... Ctrl+Z / Ctrl+Shift+Z or Ctrl+Y  (strokes, fills and selection changes)
//!                   (a ripple leaves the changed pixels: gold-pink for undo, cyan-violet for redo; a message at either end)
//! Save ............ Ctrl+S  (lossless JPEG XL with all layers). The first time for a drawing,
//!                   the system file dialog; after that, a new copy with a fresh dated name in
//!                   the same folder, written in the background while you keep drawing (no
//!                   dialog; never over an existing file). Opening or starting a drawing makes
//!                   the next Ctrl+S ask again. Ctrl+S during a save saves once more after it.
//!                   Replacing a file only ever happens after a confirmation.
//! Save as ......... Ctrl+Shift+S  (always the file dialog; Ctrl+S then saves to that folder)
//! Open ............ Ctrl+E  (JPEG XL; a file saved here gets its layers back, any other
//!                   JPEG XL image opens as one layer)
//! New ............. Ctrl+N  (blank canvas; asks before discarding unsaved changes: Ctrl+S
//!                   there saves first, Esc keeps the drawing)
//! New, sized ...... Ctrl+Shift+N  (pick the canvas width and height; unsaved changes are
//!                   asked about on a second page of the same card, Esc goes back). New canvases
//!                   get the size and paper colour set in Settings (the same card sets the size)
//! Pen / eraser .... E  (mouse and pen; from Blend, E switches to eraser)
//! Brush ........... C  (the pen, from the eraser, blend or lasso)
//! Blend ........... B  (smudge: the brush carries the pixels under it along; opacity = strength)
//! Layers .......... dock button. Every layer is equal (no special background) and there may be
//!                   none: the canvas is then transparent, and painting makes a layer. Drag a
//!                   row to glide it through the stack; click the box to hide a layer.
//!                   Ctrl+click picks more layers (Shift+click a run of them): dragging a picked
//!                   row moves them as one block, and its menu, box and delete button act on
//!                   them all; Ctrl+T and effects then work on every picked layer too.
//! Selection ....... G  lasso tool (drag with mouse or pen, let go to select what is inside;
//!                   each lasso adds to the selection). Ctrl+A select all, Ctrl+D select none,
//!                   both with any tool. Drawing, erasing and fill only change the selection.
//! Copy / paste ..... Ctrl+C copies the selection (or everything drawn), Ctrl+X cuts it, Ctrl+V pastes it
//!                   as a transform where it was copied from: copy, paste, move = duplicate. A copy
//!                   also goes to the system clipboard; a picture (or image file) copied in another
//!                   app pastes centred on the cursor (over the canvas; else on its middle), fitted
//!                   into it. Ctrl+Shift+V pastes onto a new layer. A picture dropped on the canvas
//!                   lands on a new layer.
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
//! Report .......... F12  (or Settings > Report a problem: your words, a picture and the log, in a folder)
//! Window .......... no visible title bar: the strip along the top edge still drags the window
//!                   (double-click maximises) and shows the title, centred, and the window
//!                   buttons; the window edges still resize. Hidden in fullscreen.
//! Tool dock ....... move the mouse or pen towards the right edge of the window: size, tool,
//!                   colour, layers and opacity of the brush / eraser / blend tool. It peeks out as you approach and
//!                   hides again by itself.
//! Sliders ......... drag; for fine values hold Shift, or pull away from the slider while dragging
//!                   (up to ten times slower). The number beside one can be clicked and typed.
//! Colour .......... right click = colour wheel at the cursor (or the round button on the dock):
//!                   an OKLCH wheel; the field under it takes a pasted hex (#RRGGBB) or OKLCH
//!                   (oklch(0.7 0.15 150)) colour, and Enter shows a hex as OKLCH
//!                   Hold right-click for 0.3s, then release over a canvas pixel to sample;
//!                   a short right-click opens the wheel. Moving off the canvas cancels the hold.

mod app;
mod bench;
mod brushmenu;
mod canvas;
mod color;
mod dock;
mod effects_ui;
mod names;
mod no_wheel;
mod perf_hud;
mod pointer_lock;
mod slider;
mod theme;
mod thumb;
mod transform;

use gtk4 as gtk;
use inku_backdrop as backdrop;
use inku_settings as settings;
use inku_diag::log;
use gtk::{gio, glib, prelude::*};

fn main() -> glib::ExitCode {
    // First: it sets GDK_DEBUG, before any thread or GTK exists.
    app::pacing::prepare(bench::paces_itself());
    if let Some(now) = glib::DateTime::now_local().ok().and_then(|d| d.format("%Y-%m-%d_%H-%M-%S").ok()) {
        log::set_launch_time(now.to_string()); // names this run's log
    }
    let profile = if cfg!(debug_assertions) { "debug" } else { "release" };
    log::set_build(format!("{}, commit {}, {profile}", env!("CARGO_PKG_VERSION"), env!("INKU_GIT")));
    log::install_panic_hook();
    app::install_glib_capture(); // GTK / GDK / GSK / GLib warnings and criticals
    log::install_rust_log_capture(); // wgpu / naga / Vulkan driver warnings and errors
    // INKU_BENCH_COMPARE=[base,]new: compare benchmark results and quit (no window).
    if let Some(code) = bench::compare_from_env() {
        return code;
    }
    // Every launch is its own process, whatever else is open: without NON_UNIQUE, GApplication
    // hands the launch to the running inku (even another build), which opens a second window.
    let app = gtk::Application::builder()
        .application_id("dev.barebones.inku")
        .flags(gio::ApplicationFlags::NON_UNIQUE)
        .build();
    app.connect_activate(app::build_ui);
    let code = app.run();
    // A benchmark whose checks failed (screenshot, file, wrong pixels) says so in its exit code.
    if bench::failed() { glib::ExitCode::FAILURE } else { code }
}
