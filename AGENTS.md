# AGENTS.md — token saver, not documentation
Every hand-written line must change what an agent does; keep each short. No notes, history or context. Only the map is generated; `scripts/agents-map.sh` also checks the flags and paths below (`--check`; it runs as the pre-commit hook).

**inku**: Rust 2024, GTK4 + wgpu pressure-sensitive drawing canvas. JPEG XL files. Sparse tile grid + patch undo. GPU first; CPU paths are being retired. A Cargo workspace: the app (`crates/inku`) and its parts (`crates/inku-*`).

## Rules
- Use the map below to identify relevant files; open only what the task needs.
- Before editing, inspect `head -20` for the file's `//!` header; preserve/update it when the file's purpose changes.
- Files over ~800L: `grep -n "fn name"`, then read a line range. Never cat them.
- Crates: each map heading lists the inku crates it uses; keep it a one-way graph (never make a lower crate use a higher one). New code goes in the lowest crate that has what it needs; GTK only in crates that show something (tagged `gtk`). A crate's test helpers for crates above it go behind its `testing` feature (as `inku_compositor::testing`). A crate gets an external dependency as `name.workspace = true`, versions in the root `Cargo.toml`.
- Across crates: `pub(crate)` items and `#[cfg(test)]` helpers are invisible; make an item `pub` only when another crate needs it. Tests are inline `#[cfg(test)]`, no tests/ dir; a test needing the GPU starts with `inku_gpu::wait_until_ready()` (a software adapter will do).
- Direction: GPU only. New features get no CPU twin; no device = strokes draw nothing and effects leave the layer as it was. Remaining twin: `inku_mip`'s GPU filters ↔ `inku_mip::cpu` (bit-exact, tests compare them); shrink it towards a test reference when the work allows. Effects keep CPU kernels only for what the GPU does not do (`EffectKind::run_cpu`); ordered dither and angled pixel sort exist on both and are compared.
- WGSL and CSS live in `.wgsl` / `.css` files beside the module that loads them (`gpu_fx/*.wgsl` for `gpu_fx/mod.rs`), via `include_str!`; WGSL fragments are concatenated, so each ends with a newline.
- Build/test: `scripts/dev.sh check [crate..]` = clippy (0 warnings), the tests, this file: run it before calling work done. It prints only what is wrong and names the full output (`target/check/<crate>.txt`: grep it). "SKIPPED" tests tested nothing. One test: `nix develop -c cargo test -p inku-brush name`. Needs GTK >= 4.16 + libjxl and the Nix dev shell (`flake.nix`; it puts the Vulkan loader on the library path for the GPU tests).
- GPU references, after an intended pixel change: brushes: `INKU_GOLDEN_PNG=dir` writes the pictures to review, then `INKU_BLESS=1 cargo test -p inku-brush golden` re-records (exact on the recording GPU, ±3 levels elsewhere). Effects: `INKU_BLESS=1 cargo test -p inku-fx golden` (hashes only; float cases unchecked on other GPUs). Other test flags: `INKU_TEST_STRICT=1` (a skipped test fails), `INKU_SHOWCASE=out.png` (ignored wet showcase test), `INKU_SOUND_NODE=name` (ignored `inku-audio` test: the PipeWire output to hear), `INKU_SOUND_SHOW=out.rgb` (ignored `sound_show` test in `backdrop`: the background moving to a sound, as a video; its comment has the other flags; `INKU_SOUND_SHOW="/dev/null tour 2b2d42,ef476f 560x380 0 report"` prints in seconds what is heard of a known test song and what the picture does, passage by passage: run it before and after a change), `INKU_SONGS=dir` (ignored `real_songs` tests of `inku-audio` and `inku`, after a change to what is heard or to which effects come: real songs of known tempo, dir as `inku_audio::testing::each_real` says; never put songs in the repo; `INKU_SCORES=out.tsv` writes how well each effect suits, for `PICKY`).
- Runtime env (0 = off): `INKU_GPU_CANVAS=0` no GPU compositor, `INKU_GPU_STROKES=0` strokes shown via readback, `INKU_GPU_FENCE=0` no dmabuf fence, `INKU_BRUSH_SYNC=1` blocking brush readback, `INKU_FULL_RESIDENCY=0` tiled residency only, `INKU_SHOW_BRUSH_EDITOR=pen:tip` opens the brush editor (tool:page). `INKU_GPU_LOSE=secs` destroys the GPU device then (tries the device-loss recovery). `INKU_FREE_FRAMES=0` frames paced by the compositor (GTK vsync) instead of `app/pacing.rs`. `INKU_GPU_EFFECTS=0` effect previews worked out on the CPU's pixels (not from the GPU canvas's tiles). `INKU_SOUND=demo` the living background moves to a made-up beat (for screenshots and benches; nothing is listened to). `INKU_SOUND_TRACE=file.tsv` ten lines a second of what is heard and how old it is when drawn. `INKU_PERF=0` no frame timing (title, overlay, slow frames). `INKU_ASYNC_WRITES=0` a stroke's readbacks written into the document on the UI thread (not on a thread, put in a frame after pen-up).
- Perf/rendering changes: `scripts/bench.sh -b HEAD [scenarios]` (A/B vs HEAD: 3 interleaved pinned runs a side; `-U` capped+uncapped, `-B 'K=V'` A/B an env flag, `-p` plan, `-l` list, `-h` all). Runs are headless by default (a sway of their own on the GPU, nothing on the user's screens); never pass `-D` (desktop) or `-w` unless asked, and run single scenarios by hand the same way (`WAYLAND_DISPLAY`/`XDG_RUNTIME_DIR` of a headless sway). Capped runs are paced by the app at `-c HZ` (default 240), offscreen at a fixed window size, so any screen gives the same numbers (capped A/Bs and `-i` need a base that has them). Prints only the verdict; the rest stays in its session dir (`results.tsv`, `compare.tsv`, `frames/`, shot diffs): grep it, never cat. Details: `head -80 crates/inku/src/bench/mod.rs`.
- Release: `scripts/release.sh [patch|minor|major|X.Y.Z]` bumps, tags, pushes; CI (`.github/workflows/release.yml`) builds `.#unwrapped`, publishes, writes `release.json`. Never edit `release.json` by hand. Flake builds see only git-tracked files: `git add` new ones.
- Settings: one `Setting` / `switches!` line each in `settings.rs`. Music background numbers: never a bare constant for a matter of taste, a line in `backdrop/tune.rs` (`K::Name.get()`, WGSL `tune(K_KEY)`; a test fails for a knob nothing uses). The user's own tuning is in `~/.local/share/inku/music-background.conf` (only what they changed): asked to take it as the base, put those numbers into the table.
- GPU submits go through `GpuContext::submit(label, …)` / `submit_with` (never `queue.submit`): the flight recorder names what hung.
- Logs are for finding a fault fast, by an AI with little context: say what happened, what it means for the user, with the numbers that tell causes apart. Never flood: no message per frame/tile/event; the same message again (numbers aside) only counts up (`inku_diag::log` does it). `warn`/`error` only for real problems (they make a file even with the setting off); `note` for detail; `metric_because` for slowness, with its cause; `inku_diag::actions::did("..")` in every new thing a user can do. No names or paths.
- Something broke in the app: `scripts/dev.sh log` (newest log: problems first; detail with Settings > Diagnostic log), GPU hangs and device loss also write `gpu-report-*.txt` beside it (`~/.cache/inku`). See a change yourself: `scripts/dev.sh try [secs] [K=V..]` runs the app out of sight and prints its window's picture and log.

## Map (auto-generated, do not edit). Per crate: `### name (folder): description. Uses ...`, then file (under the crate's src/), ~lines, desc
<!-- map:start -->
### inku (crates/inku/src/) gtk: The app: the GTK window, canvas widget, dock, pickers and every flow (save, open, effects, benchmark). Uses inku-audio, inku-brush, inku-compositor, inku-core, inku-diag, inku-doc, inku-file, inku-fx, inku-gpu, inku-mip, inku-render
app/ask.rs ~350L The cards that ask before anything is lost (replace a file, discard
app/files.rs ~400L Save, open and new: the flows behind Ctrl+S, Ctrl+Shift+S, Ctrl+E
app/file_status.rs ~650L The file status in the title bar: what the drawing is, what was last
app/gpu_lost.rs ~50L When the GPU is lost (the driver reset it, see
app/mod.rs ~850L The application: its window and wiring (`build_ui`), the file status
app/pacing.rs ~400L Frame pacing: as many frames as the work allows, up to the display's
app/size_card.rs ~700L The size card, inside the window: pick a new canvas's width, height
app/window.rs ~150L Window helpers: fullscreen, refresh rate, the title bar's north arrow
backdrop/mod.rs ~1300L The living background behind the canvas: soft blobs in the drawing's
backdrop/passes.rs ~150L The background's shader passes
backdrop/show.rs ~250L What the background does with a sound, without a window: pictures
backdrop/sound/colours.rs ~250L Which colours the sound is drawn in: few, and each just
backdrop/sound/cover.rs ~200L The colours of what is playing: the picture of the song or album
backdrop/sound/feel.rs ~50L The mood of the background: what changes over seconds and minutes
backdrop/sound/life.rs ~150L Cells that live and die by the beat: Conway's game of life
backdrop/sound/line.rs ~200L The main line round the canvas (drawn by `scope` in scope.wgsl): all
backdrop/sound/living.rs ~200L What lives in the background when its own sound is heard (`turns` says
backdrop/sound/mod.rs ~1150L The background moving to what the computer plays (Settings > "React
backdrop/sound/notes.rs ~100L Notes that last (notes.wgsl)
backdrop/sound/print.rs ~250L What is done to the background as if it were a print (print.wgsl)
backdrop/sound/rings.rs ~200L The rings the canvas lets go of, one for each hit, the moment
backdrop/sound/running.rs ~150L How the background's listening really goes, for whoever works
backdrop/sound/scenes.rs ~350L The scenes: the shapes the sheet of glass takes (drawn by scenes.wgsl)
backdrop/sound/scope.rs ~100L The sound's own shape (scope.wgsl): the main line round the canvas
backdrop/sound/song.rs ~400L What sets one song apart from another: its portrait
backdrop/sound/temper.rs ~100L The song's temper: what tells a chill song from an angry one, however
backdrop/sound/turns.rs ~350L Which effects there are beside what the canvas itself gives off (the
backdrop/stage.rs ~550L The test bench of the music background: what it is given to hear
backdrop/tune.rs ~950L Every number of the music background that can be set by hand, live
backdrop/wake.rs ~350L The pointer's wake: the living background is a liquid, and a pointer
bench/drive.rs ~1000L Driving a scenario frame by frame: the drawing it starts from, each
bench/env.rs ~350L The machine and its environment: the settings a run is pinned to, where
bench/mod.rs ~700L Scripted benchmark: drives the real canvas on the real frame clock
bench/report.rs ~500L Results: finishing a scenario (its numbers, checks and screenshots)
bench/scenarios.rs ~400L The scenarios: what each one does (its actions over time), their
bench_stats.rs ~1050L Benchmark results as data (GTK-free): the `results.tsv` the scripted
brushmenu/curve.rs ~250L A response-curve editor: the curve a sensor goes through
brushmenu/dynamics.rs ~600L The Dynamics page: what follows the pen (`brush::dynamics`)
brushmenu/mod.rs ~400L The brush editor: right-click the brush button in the dock
brushmenu/paint.rs ~450L The Paint page: how paint lands
brushmenu/presets.rs ~300L The preset chooser in the editor's header: a button naming the current
brushmenu/stroke.rs ~100L The Stroke page: how the stroke follows the pen (`brush::path`)
brushmenu/tip.rs ~300L The Tip page: the footprint (the analytic shape or an image, each shown
brushmenu/widgets.rs ~350L The brush editor's own widgets: a slider with two thumbs (`Range`)
canvas/bench_hooks.rs ~250L Hooks the scripted benchmark (`crate::bench`) drives the canvas through
canvas/camera.rs ~100L Moving the view: zoom, roll, flip, reset and fit
canvas/clipboard.rs ~250L Paste and pictures from outside: Ctrl+V pastes inku's own copy, or what
canvas/cursor.rs ~750L The brush cursor, the tool tag beside it, and the eyedropper (its loupe
canvas/document.rs ~200L The document as a whole: undo/redo, saving state, and replacing
canvas/draw.rs ~200L Drawing helpers shared by the canvas overlays: lines, cards
canvas/effect.rs ~350L A layer effect on the canvas: its live preview, the centre handle
canvas/frame.rs ~450L The canvas frame (hold F): drag the canvas edges to crop or extend
canvas/imp.rs ~650L The GObject side of the canvas widget: its callbacks, the snapshot
canvas/input.rs ~650L Pointer input: press, motion and release of pen, mouse
canvas/layers.rs ~300L Layer operations and the previews the dock shows (layer thumbnails
canvas/mod.rs ~750L The canvas widget: GPU rendering + all pointer input
canvas/notice.rs ~250L Short notices over the canvas and the step hints (undo/redo limits
canvas/pulse.rs ~450L The undo/redo pulse: a glow that grows out of the pixels a history step
canvas/resize.rs ~400L Brush resizing: the Ctrl+Alt drag with its guide, the wheel
canvas/scene.rs ~950L Drawing the document: tiles on the GPU compositor or through GSK
canvas/selection.rs ~550L The selection on the canvas: the glint over what is selected, marching
canvas/tools.rs ~250L Tool choice and tool settings: colour, size, opacity, the brush presets
canvas/transform.rs ~650L The transform tool on the canvas: handles, hit testing, dragging
color/button.rs ~250L The round colour button: shows a colour, opens the picker
color/geometry.rs ~150L The wheel's geometry: where the hue ring and the lightness/chroma
color/mod.rs ~50L Colour choice: an OKLCH wheel, a hue ring with a lightness/chroma
color/paint.rs ~200L Painting the wheel: the ring and the square into cairo surfaces pixel
color/parse.rs ~100L Colours as text: parsing what is typed or pasted (`#RRGGBB`, `oklch(L C
color/picker.rs ~1050L The picker panel: the wheel, the L/C/H and opacity sliders with their
color/popover.rs ~400L The panel the picker opens in: inside the window (not a popover
color/tests.rs ~150L Tests of colour parsing, the wheel geometry and the gamut
dock/bench.rs ~250L The test bench on top of the tuning window (`tuning`): what
dock/layers.rs ~800L The layers popover: a row per layer (preview, name, visibility, menu)
dock/layout.rs ~400L Where the dock sits and how it shows: its rectangle at an edge, how far
dock/mod.rs ~450L The tool dock: a small panel at one edge of the window that stays out
dock/panel.rs ~950L The dock's panel: its controls (tool, size, opacity, colour), wiring
dock/sound.rs ~100L Settings > "React to sound": the switch, and under it whose colours
dock/tuning.rs ~950L The tuning window (Settings > React to sound > "Tune background")
effects_ui/fields.rs ~400L The effect bar's settings: one widget per setting (`Field`), built
effects_ui/layout.rs ~150L Where the settings sit in the bar: the spots they keep, the cell width
effects_ui/mod.rs ~550L The effect bar: where an effect's settings are set, over the canvas
effects_ui/session.rs ~400L One effect being set up (`Session`): the live preview on a worker
main.rs ~150L App entry and the list of every shortcut (the window and its wiring
names.rs ~150L Random three-word drawing names ("quiet-amber-fox"), so a drawing
no_wheel.rs ~50L The scroll wheel never changes a value: sliders and number fields
perf_hud.rs ~900L The performance overlay: a small translucent panel over the canvas
pointer_lock.rs ~150L Wayland pointer lock for the Ctrl+Alt brush resize: the mouse pointer
settings.rs ~400L Small user preferences for inku, each declared once: its key
settings_store.rs ~250L A file of the user's values, one `key = value` a line (the settings
theme.rs ~400L The colours of the whole interface, taken from the living background
thumb.rs ~250L Small thumbnails drawn by GSK on the GPU (the dock's navigator
transform.rs ~200L The transform tool (Ctrl+T): move and scale the selection, or the whole
### inku-audio (crates/inku-audio/src/): What the computer is playing, as numbers a picture can follow: listening to an audio output (PipeWire) and its loudness by pitch, beats and stereo balance. Uses inku-diag
analysis.rs ~750L From samples to `Sound`: loudness by pitch range against how loud
capture.rs ~200L Listening: PipeWire's own `pw-record`, run as a child whose samples
demo.rs ~50L A made-up beat (120 a minute: kick, snare, bass with a long low note
fft.rs ~50L A small radix-2 FFT: one size, its tables made once
lib.rs ~150L What the computer is playing, as numbers a picture can follow
memory.rs ~150L What came before: the parts of a song (recognised when they come back
mood.rs ~350L How the music feels rather than what strikes in it: its scale, major
outputs.rs ~50L The audio outputs there are to choose from, as PipeWire lists them
pitches.rs ~100L The sound by finer pitch steps: each pitch range of `Sound::bands`
scope.rs ~150L The sound's own shape: a stretch of it that stands still from look
songs.rs ~200L Made-up songs, every one of them mastered loud, from a drone
space.rs ~300L The room the music is in: how wide each pitch range is between the two
take.rs ~150L Sound that was worked out before, to be had again and again as it was
tempo.rs ~200L The tempo: how the music repeats
testing.rs ~50L For tests in the crates above (the `testing` feature): sound worked out
tour.rs ~550L A minute and a half of made-up music that tries out everything `Sound`
### inku-brush (crates/inku-brush/src/): Brushes: everything between a pen sample and the pixels it changes (dynamics, the path, tips, presets, the ink and wet engines on the GPU), and the tools as data. Uses inku-core, inku-diag, inku-doc, inku-gpu
blend.rs ~200L The pixel maths of the brush engines: blend modes, the alpha lock
dynamics.rs ~500L Brush dynamics: what the pen does (sensors) shaping what the brush does
engine.rs ~100L The engines a stroke draws with, behind one interface (`Engine`)
golden.rs ~350L Brush reference pictures: the safety net for reworking the brush
gpu_ink.rs ~1050L GPU brush rasterisation and compositing
gpu_wet.rs ~800L The Blend tool on the GPU
ink/gpu.rs ~200L The ink engine on the GPU: handing a stroke's stamps and sweeps
ink/mod.rs ~450L The ink engine: every brush but the Blend tool, on one raster path
ink/tests.rs ~500L Tests of the ink engine (on the GPU: they need a compute device
library.rs ~350L The brush library: named presets to choose from in the brush editor
lib.rs ~50L Brushes: everything between a pen sample and the pixels it changes
mix.rs ~200L The colour spaces the Blend tool mixes in (`MixSpace`): a pixel
path.rs ~350L The path a stroke follows: pen samples in, the samples to draw out
pigment.rs ~400L Mixing colours as paint (Kubelka-Munk): the Paint mix space of the wet
png.rs ~50L Pictures written for a person to look at (the tests' `INKU_GOLDEN_PNG`
preset.rs ~450L Brush presets: everything the user can set about a brush, as data
preview.rs ~150L A short stroke drawn with a preset, for the brush editor: the real
program.rs ~500L A brush compiled for a stroke: the tool, its preset, size, opacity
readback.rs ~450L Results of GPU submits coming back to the CPU without stalling it: each
source.rs ~150L What the wet engine picks paint up from when that is more than
stroke.rs ~350L A stroke in progress: the one object the canvas talks to (`add_pen`
texture.rs ~250L Brush textures: the built-in tip images (`TipShape`) and the paper grain
tip.rs ~300L The brush footprint: which pixels one stamp covers and how much
tool.rs ~100L Tools and their settings as plain data (the dock picks and edits them)
wet/gpu.rs ~250L The wet engine on the GPU: when a stroke goes there, planning
wet/mod.rs ~450L The wet engine (`Smudge`): the Blend tool's, and the pen's with wet ink
wet/paint.rs ~200L The paint the brush carries, the parts decided on the CPU for the GPU
wet/tests.rs ~750L Tests of the wet engine (on the GPU: they need a compute device
### inku-compositor (crates/inku-compositor/src/) gtk: The GPU canvas compositor: every visible tile of every layer drawn into dmabuf images GTK shows, with the floating transform, the canvas shape and the selection overlay. Uses inku-brush, inku-core, inku-diag, inku-doc, inku-gpu, inku-mip
atlas.rs ~600L The tile atlases: pages of texture array layers, one family per mip
flat.rs ~300L A layer as one flat picture on the device, for the effects
frame.rs ~600L A frame: the tiles, the floating transform and the canvas shape
lib.rs ~400L The GPU canvas compositor: every visible tile of every layer is drawn
merge.rs ~500L The layer merge: the visible layers of a tile position stacked into one
reduce.rs ~250L Work on resident tiles GPU to GPU: reducing a zoom level
selection.rs ~600L The selection overlay, drawn by a shader: the glint over what
target.rs ~600L The images GTK shows: dmabuf-exportable Vulkan images allocated
testing.rs ~50L For tests, here and in the crates above (the `testing` feature): a GPU
tests.rs ~1150L Tests of the GPU canvas, and the shared test canvas other modules'
### inku-core (crates/inku-core/src/): The plain maths everything stands on: pixels, rectangles and rasters, transforms, the view, colour conversions, the CPU pool
calc.rs ~150L A tiny calculator for number fields (as in Krita): type `1024*2`
color_math.rs ~100L UI-independent colour conversion routines shared by the document engine
compute.rs ~250L The application's single bounded CPU execution pool
geometry.rs ~500L GTK-independent transform geometry and raster sampling rules
lib.rs ~50L The plain maths everything stands on, with no GTK, no GPU and no
pixel_buffer.rs ~150L Explicit metadata for tightly packed or row-padded 8-bit image buffers
pixel.rs ~150L The pixel as the document stores it: premultiplied RGBA bytes packed
raster.rs ~450L Exact, gap-free raster of a square swept between two places/sizes
view.rs ~500L Camera: screen = offset + R(angle) * diag(fx, fy) * zoom * canvas
### inku-diag (crates/inku-diag/src/): Diagnostics every crate reports to: the opt-in diagnostic log and the performance counters
actions.rs ~100L What the user did last ("undo", "stroke x12"), kept in memory: the log
lib.rs ~50L Diagnostics every crate reports to: the diagnostic log (`log`, written
log.rs ~900L The diagnostic log, written for another AI (or a human) to read and fix
perf.rs ~600L The performance readout for the title bar: raw per-frame numbers
### inku-doc (crates/inku-doc/src/): The document: layers of sparse pixel tiles, their undo history, painting, lifting, snapshots, and the selection that clips them. Uses inku-core, inku-diag
fill.rs ~350L Flood fill, a tile at a time on all cores: what the fill reaches
history.rs ~600L A layer's undo history: patches (the pixels a step changed, before
lib.rs ~300L The document: a sparse grid of pixel tiles plus patch-based undo/redo
lift.rs ~300L Lifting pixels off a layer for the transform tool and the clipboard
paint.rs ~400L Painting into a layer: rectangles, spans and hulls of ink (clipped
pick.rs ~600L Several layers at once: Ctrl+click in the layer list picks layers
pixels.rs ~400L A layer's pixels as a whole: reading them (a pixel, a row, all
preview.rs ~250L Live previews over a layer (effects): the base the preview is computed
render_data.rs ~300L What the canvas reads from the stack to draw it: per-tile render data
select.rs ~750L Selection: which canvas pixels may be painted
snapshot.rs ~500L The document as data: snapshots for saving (taken without stopping
stack_history.rs ~300L The stack's undo history: one timeline over every layer's own history
stack.rs ~750L The layer stack: the layers of a drawing, the active one, and every
stack_tests.rs ~250L Tests of whole layer stacks: merging, opacity, compositing, damage
tests.rs ~1600L Tests of the document: painting, undo, layers, lifting, snapshots
tile.rs ~450L The tiles a layer is made of: their pixels, the render bookkeeping
writes.rs ~300L Writes made off the UI thread: a brush stroke's readbacks written into
### inku-file (crates/inku-file/src/): The drawing as a file: lossless JPEG XL with its layers, saved so a crash or a full disk never leaves a bad file. Uses inku-core, inku-diag, inku-doc
blobs.rs ~100L The blob cache: layers whose pixels did not change since the last save
codec.rs ~200L Pixels through JPEG XL: encoding and decoding one image, splitting
container.rs ~200L The file's boxes: the JPEG XL container, the `inkl` box with the layers
disk.rs ~250L Writing to disk safely: a temporary file written and read back byte
lib.rs ~150L JPEG XL (lossless) save / open, with layers, built to never leave a bad
load.rs ~150L Opening a drawing: a file saved here gets its layers back, any other
save.rs ~350L Saving a drawing: what is saved (`SaveInput`), checking
tests.rs ~300L Tests of saving and opening: round trips, foreign files, damaged files
### inku-fx (crates/inku-fx/src/): Layer effects: blurs, colour adjustments, tone, dithering, sorting, distortions and more, run on the GPU (CPU kernels only for what the GPU does not do). Uses inku-core, inku-diag, inku-gpu
ascii.rs ~250L ASCII art: the layer redrawn as a grid of text characters, one per
blur.rs ~100L Blur: Gaussian (three box passes), motion blur along an angle
colour.rs ~100L The settings of the colour adjustments: brightness/contrast, invert
dither.rs ~650L Dithering: quantising to levels or a palette, error diffusion
erosion.rs ~100L Erosion and dilation: each pass takes the darkest or lightest (or most
filters.rs ~150L Filters: sharpen, noise, vignette, emboss, glow, RGB shift, glitch
gpu_fx/colour_tests.rs ~300L Tests of the perceptual colour effects (`colour.wgsl`) and Pixelate
gpu_fx/golden.rs ~250L The layer effects' reference: what the GPU drew, kept as one hash per
gpu_fx/mod.rs ~600L Layer effects on the GPU: where every effect runs, except the few
gpu_fx/only.rs ~350L The effects written for the GPU alone (`EffectKind::gpu_only`; their
gpu_fx/passes.rs ~600L The GPU passes of each effect family (blur chains, pointwise
gpu_fx/pipelines.rs ~300L The effect shaders assembled from their WGSL fragments, their compute
gpu_fx/tests.rs ~300L Tests of the GPU effects beyond their reference hashes (`golden`)
gpu_only.rs ~100L The settings of the effects written for the GPU alone (`gpu_fx::only`)
gravity.rs ~100L Pixel gravity: pixels fall in a direction until they land on others
jxl.rs ~150L JPEG XL compression as an effect: the layer really goes through lossy
lens_blur.rs ~50L Lens blurs: bokeh (a disc or polygon aperture with highlight boost)
lib.rs ~600L Layer effects: blurs, colour adjustments (perceptual, in OKLCH), tone
params.rs ~50L Short ways to write an effect's settings (`slider`, `choice`, `toggle`
perceptual.rs ~200L The colour effects worked in OKLab / OKLCH, on the GPU only
sort.rs ~200L Pixel sorting: runs of pixels along rows or columns, sorted
tests.rs ~300L Tests of the effects: what each does to known pictures, and its edge
walker.rs ~200L The line walker: runs a line-by-line effect (sorting, gravity) along
### inku-gpu (crates/inku-gpu/src/): The shared compute device (one wgpu device and queue, opened off the main thread) and the small builders every GPU module uses. Uses inku-diag
flight.rs ~450L The GPU flight recorder: every submit to the shared queue goes through
lib.rs ~300L The shared compute device: one wgpu device and queue for the whole app
lost.rs ~150L A lost device, and waiting on the GPU without hanging
util.rs ~50L Small wgpu builders shared by every GPU module: a compute pipeline
### inku-mip (crates/inku-mip/src/): Zoomed-out tile pictures: the Lanczos3 and nearest mip filters on the GPU, and their exact CPU reference. Uses inku-core, inku-diag, inku-doc, inku-gpu
cpu.rs ~150L The mip filters on the CPU: the exact reference of the GPU's
lib.rs ~650L The canvas mip filters: zoomed-out tiles reduced by a separable
### inku-render (crates/inku-render/src/) gtk: The tile cache between the document and the screen: which tiles and zoom levels each frame wants, built off the main thread, kept on the GPU canvas or as GDK textures. Uses inku-brush, inku-compositor, inku-core, inku-diag, inku-doc, inku-gpu, inku-mip
gpu.rs ~450L The cache on the GPU canvas: starting it, brush strokes applied
lib.rs ~400L GTK/GDK presentation resources for document tiles
mip.rs ~150L The mip maths on the CPU: which zoom level a view wants and prefetches
pressure.rs ~150L Giving memory back when the card or the machine runs short
preview.rs ~150L Effect previews on the GPU canvas: an effect worked out on the device
projection.rs ~1050L The projection, what the GPU canvas shows: the visible layers merged
residency.rs ~400L Full residency on the GPU canvas: when the whole document fits a share
sources.rs ~250L The layers' sources on the GPU canvas: each layer's own tiles, without
tests.rs ~950L Tests of the tile cache: mips, residency, the worker and the GPU path
verify.rs ~200L Checks for the benchmark and tests: read the GPU's sources, tiles
visible.rs ~700L Each frame's tiles: what the view wants, what is ready, what is built
worker.rs ~400L The mip worker: a thread that builds a zoom level's tile pictures
<!-- map:end -->
