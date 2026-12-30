# AGENTS.md
Read by every session, so each line must change what an agent does. No history, no explanations of what the code already says.

**inku**: a pressure-sensitive drawing canvas in Rust 2024, GTK4 and wgpu, saving JPEG XL. The app is `crates/inku`, its parts are `crates/inku-*`.

## Principles (the higher one wins)
1. Never lose or damage a drawing. Saves are verified; a crash or a full disk leaves the old file whole.
2. Drawing never waits. Nothing slow on the UI thread; heavy work goes to the GPU or a worker.
3. Every failure leaves evidence: a log line, a picture or a failing test that leads to the fault.
4. Less code. The best change leaves fewer lines doing more: reuse, then extend, then delete, and only then add. A library only where it replaces more than it brings.
5. One source of truth. A version, number or list is stated in one place, never copied into docs.
6. The interface is obvious by design (shape, place, grouping), not by explaining text. Icons join words, they do not replace them.

## Working here
- Git: work on `main`; branch only if the user asks. Nix builds see only tracked files: `git add` new ones.
- Find files: the map below names the crates, `scripts/agents-map.sh files <crate..>` their files with size and purpose. Open only what the task needs; over ~800 lines, `grep -n "fn name"` and read a range.
- Every source file starts with a `//!` header saying what it is for: read it before editing, update it when that changes.
- Never loop: do not run what cannot change your next step. Same code, same result. After two fixes that failed the same way, find the cause (log, picture, smaller test) or tell the user. Never sleep or poll: the scripts end by themselves.
- Spare the SSD: finish the edits, then build (~1 GB written after an edit in a low crate). Throwaway files go to memory (tests: `std::env::temp_dir()`, scripts: `in_ram`).
- Improve this file: when a line is wrong, or something lasting would have saved you real time, rewrite the line it belongs to rather than add one. `scripts/agents-map.sh` writes the map, and as the pre-commit hook checks it.

## Before you write code
1. Look for what does it already: `scripts/agents-map.sh has <word..>` finds functions, types and constants by name, signature and `///` line. Try two or three words for the idea (what it does, what it is done to), then `grep` a call or string it would contain. Never conclude from memory or from the map that there is nothing.
2. Found: call it. Nearly fits: extend it (a parameter, a split) and move it to the lowest crate all its users share. Never a second version beside it, never a copy with changes. A new way replaces the old one in the same change: its code, tests, flag and setting go too.
3. Not found: say in one line which words you searched, then write it in the pattern its neighbours use, with a `///` line that says what it does in the words the next agent would search.
4. Needed a second time: that is the moment it becomes one shared thing, in the same change, with every place that did it by hand moved over. It guards itself (clips, checks bounds): callers forget. A list (fields, counters, columns) is written once and the rest made from it, as `counters!` in `crates/inku-diag/src/perf.rs` does.
5. Before calling it done, read your own `git diff`: delete what the change made unused, helpers with one caller that say no more than their body, options nobody sets, and comments that repeat the code. No code for a future need.
- You touch a place that does by hand what a shared thing does: find all such places (`has`, `grep`) and merge them. Too large for the task at hand: tell the user the places, do not leave it unsaid.
- Asked to clean up: `scripts/agents-map.sh prune [crate..]` names where to look (alike blocks, code only tests use, the longest functions), then ask of each part who uses it, and in which run (a fallback, a flag's off side). Before a cut, list what the old code took care of (clipping, selection, undo, order) and see that a test holds each; write the missing one first. A cache or a fast path is cut only after `scripts/bench.sh -b HEAD`, for a fallback with `-e FLAG=0`: tests do not see slowness. Tables, and references that tests compare with, stay. Stop when what is left is only shorter, not simpler. Show `scc --no-cocomo .` before and after, and say what got slower or was dropped.
- `scripts/agents-map.sh --check` (in `check` and the pre-commit hook) refuses the same 8 lines twice, what nothing but tests uses (rustc is silent about a `pub` item), GTK in a crate that may not have it, versions outside the root `Cargo.toml`, and a bare `queue.submit`. Merge what it names; never reorder or rename lines to get past it. A new rule a machine can decide goes there, not here.

## Code
- Crates are a one-way graph: a lower one never uses a higher one. New code goes in the lowest crate that has what it needs. Make an item `pub` only when another crate needs it; test helpers for other crates go behind a `testing` feature.
- Old formats and settings are dropped, not carried along. One worth reading a while longer goes in a crate of its own, `inku-legacy`: it turns the old form into today's before anything else sees it, and is called behind a cargo feature in one place, so that deleting the crate and that call removes it all. Never a branch for old data in other code. Drawings are the exception to dropping: one that opened before must still open.
- GPU only: new features get no CPU twin. Without a device strokes draw nothing and effects leave the layer as it was. Two exceptions, compared by tests: `inku_mip::cpu` (reference of the mip filters) and `EffectKind::run_cpu` (what the GPU does not do, plus ordered dither and angled pixel sort).
- GPU submits go through `GpuContext::submit(label, …)` / `submit_with`, never `queue.submit`: the flight recorder names what hung.
- New GPU path or background work: add an `inku_diag::flags` switch that turns it off (Settings > Debug switches). Three releases later without a fault in it, the switch goes, and what only its off side used.
- WGSL and CSS live in files beside the module that loads them, via `include_str!`. WGSL fragments are concatenated: end each with a newline.
- Settings: one `Setting` / `switches!` line each in `crates/inku-settings/src/lib.rs`.
- Icons: a `Shape` in `crates/inku-ui/src/icon.rs`, never a text symbol or a theme icon.
- Music background: a number that is a matter of taste is a knob in `crates/inku-backdrop/src/tune.rs` (`K::Name.get()`, WGSL `tune(K_KEY)`), never a bare constant. The user's own tuning is `~/.local/share/inku/music-background.conf` (only what they changed); asked to make it the base, put those numbers into the table.
- Logs let an AI with little context find a fault: what happened, what it means for the user, the numbers that tell causes apart. `warn`/`error` only for real problems, `note` for detail, `metric_because` for slowness with its cause, `inku_diag::actions::did("..")` in every new thing a user can do. Never per frame, tile or event. No names or paths.

## Testing
- `scripts/dev.sh check [crate..] [word..]`: clippy with 0 warnings, this file, and the tests of what changed (words: only tests named so). It enters the Nix shell itself and names the full output (`target/check/<crate>.txt`): grep that. Its last line is the verdict (a pipe hides its exit code). "SKIPPED" tests tested nothing. Not bare `cargo test -p`, which builds wgpu again for each crate.
- How much: while working, the one test that would show the fault. Before calling work done, a plain `check` once. `check --deep` (every test and the references window's trial; CI runs it on every push) only for saving, undo, GPU sync or device loss, shared shaders, the references window, or a release. Docs need none.
- Tests are inline `#[cfg(test)]`, no tests/ dir. One needing the GPU starts with `inku_gpu::wait_until_ready()`.
- A real window in a test: `inku_hands::stage` (out of sight, real input). The app: `crates/inku/src/app/trial.rs`. References window: a new feature gets a step in `crates/inku-refs/src/trial.rs`, whose header has the commands and flags (`INKU_REFS_TRIAL`, `INKU_REFS_SPEED`).
- After an intended pixel change, re-record. Brushes: `INKU_GOLDEN_PNG=dir` writes the pictures to review, then `INKU_BLESS=1 cargo test -p inku-brush golden`. Effects: `INKU_BLESS=1 cargo test -p inku-fx golden`.
- Performance of what reaches the screen (living background, pacing, images for GTK; the bench presents no frame): `scripts/dev.sh pace` on KDE's KWin. Keep a copy of `target/debug/inku`, then `pace bin:old bin:target/debug/inku`, full size (a small window hides stalls), for pacing also `hz:240,75 at:1700 size:1600x1000`.
- Performance of the canvas's own work: `scripts/bench.sh -b HEAD [scenarios]` gives a verdict (`-l` lists scenarios, `-B 'K=V'` compares a flag, `-h` the rest). Never pass `-D` or `-w` unless asked. Grep it, never cat; `report.txt` has the slowest frames by part (`inku_diag::part("..")`). More: `head -80 crates/inku/src/bench/mod.rs`.
- The living background's shaders: `scripts/dev.sh shader [REV] [only=Letters]` compares cost and colours (a clock is up to 30% off).
- What is heard, or which effects come: run `INKU_SOUND_SHOW="/dev/null tour 2b2d42,ef476f 560x380 0 report"` on the ignored `sound_show` test of `inku-backdrop` before and after, and the ignored `real_songs` tests with `INKU_SONGS=dir` (see `inku_audio::testing::each_real`). Never put songs in the repo.

## Finding a fault
- The user's own runs: `scripts/dev.sh report` (their newest problem report, `report.md` first), `scripts/dev.sh log` (newest log, problems first). GPU hangs and device loss also leave `gpu-report-*.txt` beside the log (`~/.cache/inku`).
- Never open the app on the user's screen. See a change yourself: `scripts/dev.sh try [K=V..] [action..]` runs the app out of sight, does the actions, prints what is wrong and its picture (`app:inku-refs open:folder` for the references window; exit 1 is a problem). Actions: `head -40 scripts/dev.sh`.
- Step by step: `scripts/dev.sh live start`, `live action..`, `live stop`. Each step prints what changed in the app's state, its picture, and where every thread is if it froze. Say what you expect before each one. Neither has pen pressure. A tooltip needs several small moves and ~2 s.
- `scripts/dev.sh narrow action..` repeats it with each engine part off: look in the part without which the problem is gone.
- Too few pictures a second: first find who waits (PERF lines of `pace`, `eu-stack -p`). Cheaper shaders only if nobody does.
- A test that fails in the full run and passes alone: read what is printed under it (its window's log, the kernel's GPU faults; kept in `target/failed`) first.
- A bug found ends as a test.

## Release
`scripts/release.sh [patch|minor|major|X.Y.Z]` bumps, tags and pushes; CI builds, publishes and writes `release.json`, which is never edited by hand.

## Flags
Off with `=0`:
- `INKU_GPU_CANVAS` the GPU compositor; `INKU_GPU_FENCE` the dmabuf fence (fallbacks some machines need); `INKU_PERF` frame timing
- `INKU_BACKDROP_LENS` the background's trails, glow, depth of field; `INKU_BACKDROP_FLUID` its fluid; `INKU_GIVE_BACK` freed memory returned in a pause

To look or provoke:
- `INKU_SHOW=pen:tip` opens the brush editor (tool:page), `settings:debug` Settings, `effects` the effect menu
- `INKU_GPU_LOSE=secs` destroys the device then
- `INKU_SOUND=demo` moves the background to a made-up beat; `INKU_SOUND_TRACE=file.tsv` writes what is heard and its age when drawn

In tests: `INKU_TEST_STRICT=1` a skipped test fails; on ignored tests, `INKU_FX_GALLERY=dir` draws the effects, `INKU_SHOWCASE=out.png` the wet brushes, `INKU_SOUND_SHOW=out.rgb` a video of the background, `INKU_SOUND_NODE=name` picks the PipeWire output to hear, `INKU_SCORES=out.tsv` writes how well each effect suits a song.

## Crates (auto-generated from their `Cargo.toml`, do not edit)
<!-- map:start -->
- **inku-audio**: What the computer is playing, as numbers a picture can follow: listening to an audio output (PipeWire) and its loudness by pitch, beats and stereo balance. Uses inku-diag
- **inku-backdrop** (gtk): The living background behind the canvas: its blobs and effects on the GPU, how it moves to the sound the computer plays, and its tuning. Uses inku-audio, inku-compositor, inku-core, inku-diag, inku-doc, inku-fx, inku-gpu, inku-settings
- **inku-bench-stats**: Benchmark results as data: percentiles, comparing runs with a verdict per metric, picture diffs (`cargo run -p inku-bench-stats -- [base] new` compares the numbers)
- **inku-brush**: Brushes: everything between a pen sample and the pixels it changes (dynamics, the path, tips, presets, the ink and wet engines on the GPU), and the tools as data. Uses inku-core, inku-diag, inku-doc, inku-gpu
- **inku-compositor** (gtk): The GPU canvas compositor: every visible tile drawn into dmabuf images GTK shows, with the floating transform, the canvas shape and the selection overlay. Uses inku-brush, inku-core, inku-diag, inku-doc, inku-gpu, inku-mip
- **inku-core**: The plain maths everything stands on: pixels, rectangles and rasters, transforms, the view, colour conversions, the CPU pool, small files written whole
- **inku-diag**: Diagnostics every crate reports to: the diagnostic log, what the user did last, and the performance counters
- **inku-doc**: The document: layers of sparse pixel tiles, their undo history, painting, lifting, snapshots, and the selection that clips them. Uses inku-core, inku-diag
- **inku-file**: The drawing as a file: lossless JPEG XL with its layers, saved so a crash or a full disk never leaves a bad file. Uses inku-core, inku-diag, inku-doc
- **inku-fx**: Layer effects: blurs, colour adjustments, tone, dithering, sorting, distortions and more, run on the GPU (CPU kernels only for what the GPU does not do). Uses inku-core, inku-diag, inku-gpu
- **inku-gpu**: The shared compute device (one wgpu device and queue, opened off the main thread) and the small builders every GPU module uses. Uses inku-core, inku-diag
- **inku-hands**: Tests of a real window: a compositor out of sight for it, and a virtual mouse and keyboard, also for `scripts/dev.sh live` (never part of the app). Uses inku-diag
- **inku-mip**: Zoomed-out tile pictures: the Lanczos3 and nearest mip filters on the GPU, and their exact CPU reference. Uses inku-core, inku-diag, inku-doc, inku-gpu
- **inku-picture** (gtk): Picture files (PNG, JPEG, WebP, JPEG XL...) as textures to show, whole or as a thumbnail, or as a drawing of one layer: upright, read by what they are and not by their name. Uses inku-diag, inku-doc, inku-file
- **inku-refs** (gtk): The references window, a program of its own beside inku: browse a folder of pictures, look at one the way inku shows a drawing, mark it as drawn (`cargo run -p inku-refs -- folder`). Uses inku-backdrop, inku-compositor, inku-core, inku-diag, inku-doc, inku-gpu, inku-mip, inku-picture, inku-render, inku-settings, inku-ui
- **inku-render** (gtk): From a document to the screen: the tile cache (which tiles and zoom levels each frame wants, merged and reduced on the GPU) and the scene drawn from it through a camera, for inku's canvas and any window that shows a picture. Uses inku-brush, inku-compositor, inku-core, inku-diag, inku-doc, inku-gpu, inku-mip
- **inku-settings**: The user's preferences: each declared once (its key, its default), kept in a plain text file that several open inkus share. Uses inku-brush, inku-core, inku-diag, inku-file
- **inku-ui** (gtk): What every window of inku looks and starts like: the interface's colours and plain widgets, the title bar, short notices, when its frames start and what they cost, GTK's messages in the log. Uses inku-core, inku-diag
- **inku** (gtk): The app: the GTK window, canvas widget, dock, pickers and every flow (save, open, effects, benchmark). Uses inku-audio, inku-backdrop, inku-bench-stats, inku-brush, inku-compositor, inku-core, inku-diag, inku-doc, inku-file, inku-fx, inku-gpu, inku-mip, inku-picture, inku-render, inku-settings, inku-ui
<!-- map:end -->
