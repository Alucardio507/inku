# ink

A pixel canvas. Pen pressure controls the size of a hard square brush.

## Run (NixOS)

    nix develop
    cargo run --release

First run creates Cargo.lock and downloads crates (needs network).

## Controls
- Pen tip / left mouse: draw (square brush, pressure = size)
- Pen flipped (eraser end): erase (square, pressure = size)
- Middle mouse button (wheel click) drag, or hold Space + drag: pan
- Scroll wheel: zoom around the cursor (0.1x to 64x)
- Home: reset view (100%, centred)
- Ctrl+Z: undo     Ctrl+Shift+Z / Ctrl+Y: redo     (200 steps)

## Cursor
The system cursor is hidden. The brush cursor is the exact pixel footprint of the next
stamp (outlined just outside it), colour-inverted against whatever is behind it, with a
centre pixel. Hovering shows the tool's default size; touching with a pen follows pressure.

## Architecture
- tool.rs    Tool enum + Style (size curve, colour, cairo operator). A toolbar just sets `Canvas.tool`.
- stroke.rs  A stroke is data: canvas-space points + tool. Square, unantialiased, pixel-snapped.
- canvas.rs  Fixed 2048x2048 pixel document: base layer + vector history (200) + redo + live surface.
             Rendered with nearest-neighbour filtering when zoomed in. Change CANVAS_W/H to resize.
- view.rs    Zoom/pan camera, offsets snapped to whole pixels.
- main.rs    GTK4 input wiring. Pen and mouse share one down/motion/up path.
