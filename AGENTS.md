# AGENTS.md — token saver, not documentation
Keep the hand-written part under 20 lines. Only the map is auto-generated (`scripts/agents-map.sh`). Never add notes, history or context here.

**inku**: Rust 2024, GTK4 + wgpu pressure-sensitive drawing canvas. JPEG XL files. Sparse tile grid + patch undo. GPU path with CPU fallback.

## Rules
- Read the map first; open only the files the task needs. Every file starts with a `//!` header (`head -20`).
- Files over ~1500L: `grep -n "fn name"`, then read a line range. Never cat them.
- `gtk` tag = needs GTK. Untagged = GTK-free (`gpu*` still need a GPU device). Tests are inline `#[cfg(test)]`, no tests/ dir.
- CPU reference twins: gpu_fx↔effects, brush/gpu_ink↔brush/ink (dabs), brush/gpu_wet↔brush/wet. Change both.
- WGSL and CSS live in `.wgsl` / `.css` files beside the module that loads them (`src/gpu_fx/*.wgsl` for `gpu_fx.rs`), via `include_str!`; WGSL fragments are concatenated, so each ends with a newline.
- Build/test: `cargo build`, `cargo test`, `cargo clippy --all-targets` (kept at 0 warnings; dev is opt-level 3). Needs GTK >= 4.16 + libjxl (Nix `flake.nix`).
- Env: `INKU_GPU=0` CPU brush, `INKU_BLEND_CPU=1` CPU blend, `INKU_GPU_CANVAS=0` no GPU compositor, `INKU_GPU_FENCE=0` CPU waits for each frame (no dmabuf fence), `INKU_FULL_RESIDENCY=0` tiled residency only, `INKU_SHOW_BRUSH_EDITOR=pen:tip` opens the brush editor (tool:page) at start.
- Perf/rendering changes: `scripts/bench.sh -b HEAD [scenarios]` (A/B vs HEAD: 3 interleaved pinned runs a side; `-U` capped+uncapped, `-B 'K=V'` A/B an env flag, `-p` plan, `-l` list, `-h` all). Prints only the verdict; the rest stays in its session dir (`results.tsv`, `compare.tsv`, `frames/`, shot diffs): grep it, never cat. Details: `head -70 src/bench.rs`.
- Debug log: Settings > Diagnostic log → `~/.cache/inku/inku.log`.

## Map (auto-generated, do not edit). Paths under src/: file, lines, desc
<!-- map:start -->
app/ask.rs 226L gtk The cards that ask before anything is lost (replace a file, discard
app/files.rs 372L gtk Save, open and new: the flows behind Ctrl+S, Ctrl+Shift+S, Ctrl+E
app/file_status.rs 641L gtk The file status in the title bar: what the drawing is, what was last
app/mod.rs 734L gtk The application: its window and wiring (`build_ui`), the file status
app/size_card.rs 415L gtk The size card: pick a new canvas's width and height (Ctrl+Shift+N
app/window.rs 143L gtk Window helpers: fullscreen, refresh rate, the title bar's north arrow
backdrop.rs 954L gtk The living background behind the canvas: soft blobs in the drawing's
bench/drive.rs 634L gtk Driving a scenario frame by frame: the drawing it starts from, each
bench/env.rs 282L gtk The machine and its environment: the settings a run is pinned to, where
bench/mod.rs 540L gtk Scripted benchmark: drives the real canvas on the real frame clock
bench/report.rs 466L gtk Results: finishing a scenario (its numbers, checks and screenshots)
bench/scenarios.rs 343L gtk The scenarios: what each one does (its actions over time), their
bench_stats.rs 1044L Benchmark results as data (GTK-free): the `results.tsv` the scripted
blend.rs 573L The pixel maths of the brush engines: blend modes and quantising (the
brush/dynamics.rs 516L Brush dynamics: what the pen does (sensors) shaping what the brush does
brush/engine.rs 101L The engines a stroke draws with, behind one interface (`Engine`)
brush/golden.rs 344L gtk Brush reference pictures: the safety net for reworking the brush
brush/gpu_ink.rs 923L GPU brush rasterisation and compositing
brush/gpu_wet.rs 668L The Blend tool on the GPU
brush/ink.rs 1174L The ink engine: every brush but the Blend tool, on one raster path
brush/library.rs 325L The brush library: named presets to choose from in the brush editor
brushmenu/curve.rs 262L gtk A response-curve editor: the curve a sensor goes through
brushmenu/dynamics.rs 598L gtk The Dynamics page: what follows the pen (`brush::dynamics`)
brushmenu/mod.rs 368L gtk The brush editor: right-click the brush button in the dock
brushmenu/paint.rs 404L gtk The Paint page: how paint lands
brushmenu/presets.rs 295L gtk The preset chooser in the editor's header: a button naming the current
brushmenu/stroke.rs 79L gtk The Stroke page: how the stroke follows the pen (`brush::path`)
brushmenu/tip.rs 310L gtk The Tip page: the footprint (the analytic shape or an image, each shown
brushmenu/widgets.rs 358L gtk The brush editor's own widgets: a slider with two thumbs (`Range`)
brush/mix.rs 226L The colour spaces the Blend tool mixes in (`MixSpace`): a pixel
brush/mod.rs 46L Brushes: everything between a pen sample and the pixels it changes
brush/path.rs 349L The path a stroke follows: pen samples in, the samples to draw out
brush/pigment.rs 409L Mixing colours as paint (Kubelka-Munk): the Paint mix space of the wet
brush/preset.rs 436L Brush presets: everything the user can set about a brush, as data
brush/preview.rs 142L A short stroke drawn with a preset, for the brush editor: the real
brush/program.rs 498L A brush compiled for a stroke: the tool, its preset, size, opacity
brush/source.rs 161L What the wet engine picks paint up from when that is more than
brush/stroke.rs 236L A stroke in progress: the one object the canvas talks to (`add_pen`
brush/texture.rs 303L Brush textures: the built-in tip images (`TipShape`) and the paper grain
brush/tip.rs 474L The brush footprint: which pixels one stamp covers and how much
brush/wet/gpu.rs 314L The wet engine on the GPU: when a stroke goes there, planning
brush/wet/kernels.rs 233L The wet engine's CPU reference kernels: sampling, the Gaussian soften
brush/wet/mod.rs 570L The wet engine (`Smudge`): the Blend tool's, and the pen's with wet ink
brush/wet/paint.rs 659L The paint the brush carries on the CPU: picking it up, turning
brush/wet/tests.rs 862L gtk Tests of the wet engine: the CPU kernels, paint carrying
calc.rs 146L A tiny calculator for number fields (as in Krita): type `1024*2`
canvas/bench_hooks.rs 214L gtk Hooks the scripted benchmark (`crate::bench`) drives the canvas through
canvas/camera.rs 111L gtk Moving the view: zoom, roll, flip, reset and fit
canvas/cursor.rs 545L gtk The brush cursor, the tool tag beside it, and the eyedropper (its loupe
canvas/document.rs 162L gtk The document as a whole: undo/redo, saving state, and replacing
canvas/draw.rs 195L gtk Drawing helpers shared by the canvas overlays: lines, cards
canvas/effect.rs 207L gtk A layer effect on the canvas: its live preview, the centre handle
canvas/frame.rs 429L gtk The canvas frame (hold F): drag the canvas edges to crop or extend
canvas/imp.rs 623L gtk The GObject side of the canvas widget: its callbacks, the snapshot
canvas/input.rs 393L gtk Pointer input: press, motion and release of pen, mouse
canvas/layers.rs 231L gtk Layer operations and the previews the dock shows (layer thumbnails
canvas/mod.rs 621L gtk The canvas widget: GPU rendering + all pointer input
canvas/notice.rs 254L gtk Short notices over the canvas and the step hints (undo/redo limits
canvas/pulse.rs 348L gtk The undo/redo pulse: a glow that grows out of the pixels a history step
canvas/resize.rs 392L gtk Brush resizing: the Ctrl+Alt drag with its guide, the wheel
canvas/scene.rs 869L gtk Drawing the document: tiles on the GPU compositor or through GSK
canvas/selection.rs 531L gtk The selection on the canvas: the glint over what is selected, marching
canvas/tools.rs 233L gtk Tool choice and tool settings: colour, size, opacity, the brush presets
canvas/transform.rs 668L gtk The transform tool on the canvas: handles, hit testing, dragging
color/button.rs 174L gtk The round colour button: shows a colour, opens the picker
color/geometry.rs 171L gtk The wheel's geometry: where the hue ring and the lightness/chroma
color_math.rs 96L UI-independent colour conversion routines shared by the document engine
color/mod.rs 65L gtk Colour choice: an OKLCH wheel, a hue ring with a lightness/chroma
color/paint.rs 207L gtk Painting the wheel: the ring and the square into cairo surfaces pixel
color/parse.rs 76L gtk Colours as text: parsing what is typed or pasted (`#RRGGBB`, `oklch(L C
color/picker.rs 974L gtk The picker panel: the wheel, the L/C/H and opacity sliders with their
color/popover.rs 332L gtk The panel the picker opens in: inside the window (not a popover
color/tests.rs 169L gtk Tests of colour parsing, the wheel geometry and the gamut
compute.rs 208L The application's single bounded CPU execution pool
doc/history.rs 444L A layer's undo history: patches (the pixels a step changed, before
dock/layers.rs 668L gtk The layers popover: a row per layer (preview, name, visibility, menu)
dock/layout.rs 420L gtk Where the dock sits and how it shows: its rectangle at an edge, how far
dock/mod.rs 461L gtk The tool dock: a small panel at one edge of the window that stays out
dock/panel.rs 924L gtk The dock's panel: its controls (tool, size, opacity, colour), wiring
doc/layer_file_tests.rs 299L Layer stacks built for the file tests (`crate::io`), and their own tests
doc/lift.rs 265L Lifting pixels off a layer for the transform tool and the clipboard
doc/mod.rs 275L The document: a sparse grid of pixel tiles plus patch-based undo/redo
doc/paint.rs 356L Painting into a layer: rectangles, spans and hulls of ink (clipped
doc/pixels.rs 265L A layer's pixels as a whole: reading them (a pixel, a row, all
doc/preview.rs 244L Live previews over a layer (effects): the base the preview is computed
doc/render_data.rs 245L What the canvas reads from the stack to draw it: per-tile render data
doc/snapshot.rs 517L The document as data: snapshots for saving (taken without stopping
doc/stack_history.rs 253L The stack's undo history: one timeline over every layer's own history
doc/stack.rs 657L The layer stack: the layers of a drawing, the active one, and every
doc/tests.rs 1139L Tests of the document: painting, undo, layers, lifting, snapshots
doc/tile.rs 198L The tiles a layer is made of: their pixels, the render bookkeeping
effects/ascii.rs 368L ASCII art: the layer redrawn as a grid of text characters, one per
effects/blur.rs 201L Blur: Gaussian (three box passes), motion blur along an angle
effects/colour.rs 268L Colour adjustments: hue/saturation, brightness/contrast, invert
effects/dither.rs 665L Dithering: quantising to levels or a palette, error diffusion
effects/erosion.rs 225L Erosion and dilation: each pass takes the darkest or lightest (or most
effects/filters.rs 418L Filters: sharpen, pixelate, noise, vignette, emboss, glow, RGB shift
effects/gravity.rs 164L Pixel gravity: pixels fall in a direction until they land on others
effects/lens_blur.rs 107L Lens blurs: bokeh (a disc or polygon aperture with highlight boost)
effects/maps.rs 133L Float maps shared by the effects: pixels to and from floats, per-pixel
effects/mod.rs 574L Layer effects: blur, dithering, pixel sorting, pixel gravity and erosion
effects/params.rs 56L Short ways to write an effect's settings (`slider`, `choice`, `toggle`
effects/sort.rs 212L Pixel sorting: runs of pixels along rows or columns, sorted
effects/tests.rs 185L Tests of the effects: what each does to known pictures, and its edge
effects_ui.rs 1281L gtk The effect bar: where an effect's settings are set, over the canvas
effects/walker.rs 185L The line walker: runs a line-by-line effect (sorting, gravity) along
geometry.rs 494L GTK-independent transform geometry and raster sampling rules
gpu_canvas/atlas.rs 477L gtk The tile atlases: pages of texture array layers, one family per mip
gpu_canvas/frame.rs 569L gtk A frame: the tiles, the floating transform and the canvas shape
gpu_canvas/mod.rs 362L gtk The GPU canvas compositor: every visible tile of every layer is drawn
gpu_canvas/reduce.rs 232L gtk Work on resident tiles GPU to GPU: reducing a zoom level
gpu_canvas/selection.rs 556L gtk The selection overlay, drawn by a shader: the glint over what
gpu_canvas/target.rs 499L gtk The images GTK shows: dmabuf-exportable Vulkan images allocated
gpu_canvas/tests.rs 671L gtk Tests of the GPU canvas, and the shared test canvas other modules'
gpu_fx/mod.rs 608L Layer effects on the GPU
gpu_fx/passes.rs 587L The GPU passes of each effect family (blur chains, pointwise
gpu_fx/pipelines.rs 275L The effect shaders assembled from their WGSL fragments, their compute
gpu_fx/tests.rs 423L Tests of the GPU effects: each against its CPU reference
gpu_mip.rs 619L The canvas mip filters on the GPU: zoomed-out tiles reduced
gpu_readback.rs 186L Results of GPU submits coming back to the CPU without stalling it: each
gpu.rs 218L The shared compute device: one wgpu device and queue for the whole app
gpu_util.rs 56L Small wgpu builders shared by every GPU module: a compute pipeline
io/blobs.rs 88L The blob cache: layers whose pixels did not change since the last save
io/codec.rs 215L Pixels through JPEG XL: encoding and decoding one image, splitting
io/container.rs 197L The file's boxes: the JPEG XL container, the `inkl` box with the layers
io/disk.rs 214L Writing to disk safely: a temporary file written and read back byte
io/load.rs 144L Opening a drawing: a file saved here gets its layers back, any other
io/mod.rs 134L JPEG XL (lossless) save / open, with layers, built to never leave a bad
io/save.rs 327L Saving a drawing: what is saved (`SaveInput`), checking
io/tests.rs 299L Tests of saving and opening: round trips, foreign files, damaged files
log.rs 725L Opt-in diagnostic log, written for another AI (or a human) to read
main.rs 130L gtk App entry and the list of every shortcut (the window and its wiring
names.rs 168L Random three-word drawing names ("quiet-amber-fox"), so a drawing
perf_hud.rs 258L gtk The performance overlay: a small translucent panel over the canvas
perf.rs 535L The performance readout for the title bar: raw per-frame numbers
pixel_buffer.rs 155L Explicit metadata for tightly packed or row-padded 8-bit image buffers
pointer_lock.rs 132L gtk Wayland pointer lock for the Ctrl+Alt brush resize: the mouse pointer
raster.rs 452L Exact, gap-free raster of a square swept between two places/sizes
render/gpu.rs 357L gtk The cache on the GPU canvas: starting it, brush strokes applied
render/mip.rs 205L gtk The mip maths on the CPU: which zoom level a view wants and prefetches
render/mod.rs 337L gtk GTK/GDK presentation resources for document tiles
render/residency.rs 292L gtk Full residency on the GPU canvas: when the whole document fits a share
render/tests.rs 392L gtk Tests of the tile cache: mips, residency, the worker and the GPU path
render/verify.rs 206L gtk Checks for the benchmark and tests: read the GPU's tiles and frames
render/visible.rs 678L gtk Each frame's tiles: what the view wants, what is ready, what is built
render/worker.rs 356L gtk The mip worker: a thread that builds a zoom level's tile pictures
select.rs 753L Selection: which canvas pixels may be painted
settings.rs 513L Small, versioned user preferences for inku
thumb.rs 215L gtk Small thumbnails drawn by GSK on the GPU (the dock's navigator
tool.rs 214L Tools and their settings as plain data (the dock picks and edits them)
transform.rs 169L gtk The transform tool (Ctrl+T): move and scale the selection, or the whole
view.rs 510L Camera: screen = offset + R(angle) * diag(fx, fy) * zoom * canvas
<!-- map:end -->
