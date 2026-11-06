# ink

A pixel canvas. Pen pressure controls the size of a hard square brush.

## Run (NixOS)

    nix develop
    cargo run --release

First run updates Cargo.lock and downloads crates (needs network). JPEG XL uses the
system `libjxl` (provided by the flake). To build libjxl from source instead, set
`jpegxl-rs = { version = "0.11", features = ["vendored"] }` (needs cmake + a C++ compiler).

Tests (rasteriser vs exact geometry, tile borders, undo/redo, save/open pixel round trip):

    cargo test

## Controls
- Pen tip / left mouse: draw (square brush, pressure = size)
- Pen flipped (eraser end): erase (square, pressure = size)
- Middle mouse button (wheel click) drag, or hold Space + drag: pan
- Scroll wheel: zoom around the cursor (0.1x to 64x)
- Ctrl + scroll wheel, or `[` / `]` (hold to repeat): brush size of the active tool (pen, or eraser while the pen is flipped / eraser tool is active). Smallest is 1px; largest covers the whole canvas plus a margin (10% + 32px), and no more
- F: flood-fill the area under the cursor with the active brush (eraser end fills with blank paper); one undo step.
  The tool's opacity applies: a 50% fill covers the area with half-strength ink
- F11: fullscreen on / off
- Mouse or pen towards the right edge of the window: the tool dock (see below)
- Right click: the colour wheel, at the cursor
- I: colour picker. The cursor becomes a crosshair with "Picker" next to it, a swatch of the colour
  a click would take (as it looks on white paper) and its hex code. Click the canvas to take it;
  I again, or choosing any tool, cancels. The dock's tool button reads "Picker" meanwhile
- Home: reset view (100%, centred)
- M: mirror the view left<->right.  Shift+M: mirror up<->down. (View only; the drawing is untouched.)
- Ctrl+Z: undo     Ctrl+Shift+Z / Ctrl+Y: redo     (up to 1000 steps / 256 MiB). Strokes, fills and
  selection changes (lasso, select all, select none) share one history, in the order you did them
- Ctrl+S: save as lossless JPEG XL (system file dialog, default name `drawing_YYYY-MM-DD_HH-MM-SS.jxl`)
- Ctrl+E: open a saved JPEG XL file (asks before discarding unsaved changes)
- Ctrl+N: new blank canvas (asks before discarding unsaved changes)

The title bar shows the file name, a • when there are unsaved changes, and the time spent on the
drawing (`37s`, `4m 12s`, `1h 02m 05s`). The clock runs while the window is in front and you used it in
the last minute; it is not saved and starts again from 0 with each file you open or create.

## Saving, and why it is safe
The drawing is flattened onto white paper and encoded losslessly, then **decoded again and
compared pixel by pixel** before anything touches the disk. It is written to a temporary file
next to the target, flushed, **read back and compared byte for byte**, and only then atomically
renamed over the target. Any failure deletes the temporary file, shows an error, and leaves the
existing file untouched. Encoding runs on a worker thread, so the UI never freezes.
Opening treats pure white as blank paper, so save -> open is an exact visual round trip.

## Tools and new canvases
- B: the brush (pen), from whichever tool is active.
- E: switch pen / eraser (mouse and pen); the title bar shows `[eraser]` while it is selected.
  Flipping the pen to its eraser end still erases.
- Ctrl+N: new default-size canvas. Ctrl+Shift+N: asks for width and height (the ratio is shown
  while you type), then OK / Cancel.

## Tool dock
A small panel on the right edge of the window, out of sight until you need it. Move the mouse (or
hover the pen) to the right edge of the window, around the middle of its height: after a moment the
dock slides in. It goes away by itself shortly after the pointer leaves it, and never comes out while
you are drawing, panning or dragging a lasso.

It peeks out, faint, as soon as the pointer comes within about 180 px of the edge at the dock's
height, grows the closer you get, and is fully out within about 45 px (or when you point at the part
that shows). It never comes out while you draw, pan or drag a lasso.

From top to bottom:
- **Size**: a vertical slider, 1 px up to the whole canvas (logarithmic, so every size is easy to hit).
  The number above it is the brush size in pixels. Same value as `[` `]` and Ctrl+scroll.
- **Tool**: shows the tool in use (Brush, Eraser, or Lasso while G is active). Click it to switch
  brush <-> eraser, same as E.
- **Colour**: the round button with a small wheel; the triangle shows the current colour. It opens the
  colour wheel (hue ring + saturation/value triangle, hex value, and a "Pick from canvas" button),
  growing out of the button. A right click on the canvas opens the same wheel at the cursor.
  Choosing or picking a colour brings the brush back (you want to paint with it).
- **Opacity**: a vertical slider, 1% to 100%. The number under it is the percentage.

The brush and the eraser each remember their own size and opacity. While the lasso is the active
tool the sliders are greyed out (they would edit a tool you are not using).

Sizing: the dock is centred on its edge, at most 460 px tall, never taller than the window leaves
room for, and always at least 48 px from the top and bottom of the window, so it cannot touch the
title bar or a taskbar, windowed or fullscreen. It never takes keyboard focus: all shortcuts keep
working after you used it.

## Opacity
Opacity is per stroke, like in Procreate, Krita or Photoshop: one stroke has one even opacity and does
**not** get darker where it crosses itself; a second stroke over it does build up. (Implementation: a
translucent brush mixes each pixel from the tile as it was *before the stroke*, the copy undo keeps
anyway, so painting a pixel twice in one stroke gives the same result as painting it once.) A weak
eraser fades ink towards blank paper instead of removing it. At 100% nothing changes: the brush is
the plain fill it always was, with no extra cost. Saving flattens onto white paper as before.

## Performance readout
The title bar also shows how the app is running, e.g. `240/240 fps · worst 4.3 ms · draw 0.4 ms · 412 MB`.
Nothing is averaged, so a hitch shows up when it happens:
- **fps**: the rate of the last painted frame alone, next to the refresh rate of the screen the window
  is on. A resting window paints nothing, so it says `idle`.
- **worst**: the longest single frame of the last second (a peak hold, not a mean).
- **draw**: CPU time the canvas spent building its last frame (scene + changed tiles). A big share
  of a frame's time (4 ms at 240 Hz) means the canvas is the bottleneck.
- **MB**: memory in use by the process.
`INK_PERF=0` hides it (a setting can replace that later). Nothing is timed with a fixed frame rate: the
dock's animation and the colour wheel follow the real frame clock, so they are as smooth on 60 Hz as on
240 Hz.

## Selection
- G: lasso tool (G again, or E, goes back to drawing). Drag with the mouse or pen; on release,
  everything inside the lasso is selected, and each lasso adds to the selection.
- Ctrl+A selects everything, Ctrl+D selects nothing: with any tool.
- With a selection, drawing, erasing and fill only ever change selected pixels. With none,
  everything can be painted.
- Every selection change is an undo step: each lasso, Ctrl+A and Ctrl+D. A lasso that selects nothing
  new (a click, a loop inside what is already selected) makes no step. Undoing a stroke never touches
  the selection, and a selection never makes the drawing "unsaved" (it is not part of the file).
- The selection shows as marching ants, plus a constant soft glint over exactly the selected pixels
  (it is masked per lasso with the same even-odd rule that picked them, so loops of a lasso that
  crosses itself stay clear):
  two layers of smooth diagonal bands (violet and cyan) drifting from the top-left towards the
  bottom-right of the screen, in the spirit of Minecraft's enchantment shimmer. The look is a few
  constants at the top of `canvas.rs` (`GLINT_LAYERS`, `GLINT_BASE`).
- The mask is sparse (empty / full / bits per tile): the inside of a big lasso costs no memory.

## Drawing names
Every canvas gets a random three-word name (e.g. `quiet-amber-fox`) shown in the title bar. Saving
suggests `drawing_quiet-amber-fox_2026-11-01_12-00-00.jxl`, so every save of the same canvas shares
the word name and only the date/time changes. Opening a file reads the name back from its file
name. A file that doesn't follow the pattern (older `drawing_<date>` files, renamed files, files from
elsewhere) just keeps its own name, which is also what the save dialog suggests for it. Ctrl+N starts
a new name.
The vocabulary is `assets/words.txt` (one word per line), compiled into the binary: edit it, rebuild.

## View and large drawings
- A drawing always opens fitted to the window (Ctrl+N and Ctrl+E too); Home fits it again. Small
  drawings get the largest whole-number zoom that fits. Resizing the window refits an untouched
  view, and keeps the centre of a view you moved.
- Zoom limits follow the canvas: zoom-in tops out at 64x for every canvas, and zoom-out lets the
  longer side shrink to 64 screen pixels, whatever the canvas size (so a 16384px canvas can be
  unzoomed as far, relatively, as a 512px one).
- Panning grabs a canvas point and keeps it under the pointer, so zooming mid-pan cannot make the
  view jump. Wheel zoom anchors on the wheel event's own position.
- Tiles are 256x256 (+16px gutter that mirrors the neighbours). The gutter is a whole number of
  texels at every mip level down to 1/16 zoom (the minimum), so tile borders never show.
  Each tile is drawn from its own snapped screen rectangle, so the picture is continuous across
  borders at any zoom. Fewer, larger tiles keep a 7000x5000 drawing responsive; opening a file
  builds its tiles on all CPU cores.

## Performance notes
- Cost follows what changed, not the canvas size: sparse tiles; a stroke writes only the pixels
  its move added; only touched tiles get a new texture.
- Undo stores nothing for what was blank paper (the common case: drawing on empty canvas), and a
  stroke that creates a tile never copies it. A huge brush on a huge canvas therefore costs no
  undo memory for the paper it covers.
- Big work uses every core (plain `std::thread::scope`, no dependency): big rectangle fills,
  diffing the touched tiles when a stroke ends, flattening for save, building tiles on open.

## Performance pass (large canvases, huge brushes)
Found by reading the hot paths; none of it is measured yet, so check `perf.rs`'s title-bar readout
(`draw`, `worst`) on a 16384x16384 canvas before and after.
- **Texture bytes in parallel.** `Doc::prepare_textures` copies every stale visible tile's pixels
  into a `glib::Bytes` on all cores; the UI thread only builds the textures. A huge brush used to
  do thousands of 330 KB memcpys serially inside `snapshot`.
- **Undo copies in parallel.** The first touch of a tile in a stroke copies it for undo;
  `prime_backups` does those copies on all cores before a big dab writes anything. Undo/redo
  (`swap`) also swaps patches on all cores.
- **Bookkeeping once per tile, not per row.** `extend_hull` and fills inside a selection collect
  their spans and `paint_spans` writes them tile by tile (one create/undo/damage update per tile
  instead of one per row per tile).
- **Dynamic scheduling.** `par_each`/`par_map` hand out items one at a time (no idle cores behind
  one slow tile), the caller works too, and the core count is cached.
- **Save/open.** libjxl runs on all cores (`ThreadsRunner`, it was single-threaded), big canvases use a
  lower encoder effort (`io::speed_for`), the decoder output goes straight into tiles (no RGBA
  expansion), verification is a memcmp, the read-back check streams in 4 MiB pieces, and
  flattening no longer memsets the whole image on one thread.

## Platform
GTK >= 4.16 (bindings: gtk4-rs 0.11). Textures are rebuilt with GTK's update-region hint, and the
build targets the local CPU (`.cargo/config.toml`; remove it for a portable binary).

## Lost pen-up outside the window
If the pen leaves the window (or the tablet's range) mid-stroke, the stroke ends there. Coming
back while merely hovering draws nothing: a pen with zero pressure, or a mouse whose button is no
longer down, ends the gesture instead of continuing it.

## Cursor
The system cursor is hidden. The brush cursor is the exact pixel footprint of the next
stamp, outlined by a white line with a black line just outside it, plus the pixel under the
pointer. On any colour at least one of the two lines stands out; an inverting cursor would vanish on
50% grey, where the inverse of a colour is itself. The lines are whole device pixels, so they stay crisp
at any screen scale. Hovering shows the tool's default size; touching with a pen follows pressure.

## Input
Pen and mouse share one path (`EventControllerLegacy`). GTK compresses motion to one event per
frame; the samples it folds away are read back from `Event::history()` (position *and* pressure)
and fed to the stroke in order, so fast strokes follow every hardware sample. There is no
smoothing or pressure filtering anywhere.

## Architecture
- tool.rs    Tool enum, per-tool `Settings` (size, opacity), `Style` (size curve, ink written), `Ink`
             (pixel + strength, and the blend).
- color.rs   Colour wheel: HSV maths + wheel geometry (tested), the pixel-rendered ring and triangle,
             the picker panel and the in-window overlay panel that opens from the dock or at the cursor.
- perf.rs    Frame statistics and memory for the title bar (frame-clock based, tested).
- dock.rs    The auto-hiding tool dock. Pure view: it reads `InkCanvas::tool_panel()` and calls
             `set_brush_size` / `set_opacity` / `toggle_tool`; it keeps no settings of its own.
             A new tool option = a field in `Settings` + `ToolPanel`, a row in `build_panel`, a line in `sync`.
- raster.rs  Exact fill of "a square swept between two squares", one span per row (no stamping).
- stroke.rs  A stroke in progress: snapped squares joined by raster.rs.
- doc.rs     Sparse 128px tiles with an 8px gutter (no seams at any zoom), one GPU texture per
             tile (re-uploaded only when changed), patch-based undo/redo (swap = O(touched area)),
             selection changes on the same history (an entry holds the selection to swap in).
- view.rs    Zoom/pan/mirror camera, offsets snapped to whole pixels, shared tile edges.
- canvas.rs  The widget: GSK/GPU rendering (nearest when magnified, mipmapped when zoomed out),
             white-and-black outline cursor, all pointer input.
- io.rs      JPEG XL encode/decode, verification, atomic write.
- main.rs    Window, shortcuts, file dialogs, unsaved-changes prompts.
