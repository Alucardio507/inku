//! Driving a scenario frame by frame: the drawing it starts from, each step's input on the
//! real canvas, effects and file round trips.

use super::*;

/// An effect's pixels, the tiles they give the layer (see `doc::PreviewBase::prepare`), and
/// the worker's time for the effect itself (ms).
/// A preview worked out: its pixels and their tiles (or, worked out on the device, the result
/// there), and how long it took.
pub(super) type EffectOut = (Vec<u32>, Option<inku_doc::PreparedPixels>, f32, Option<wgpu::Buffer>);

/// The effect's layer on the device for its previews (asked once per effect; see
/// `Run::effect_input`).
pub(super) fn effect_input(slot: &mut Option<Option<wgpu::Buffer>>, canvas: &InkCanvas, layer_id: u64) -> Option<wgpu::Buffer> {
    slot.get_or_insert_with(|| canvas.effect_gpu_input(layer_id)).clone()
}

/// Works out an effect on a worker thread, as the effect bar does (`effects_ui::session::run_preview`).
pub(super) fn start_effect(
    kind: inku_fx::EffectKind,
    p: inku_fx::Params,
    w: usize,
    h: usize,
    px: std::sync::Arc<Vec<u32>>,
    base: Option<std::sync::Arc<inku_doc::PreviewBase>>,
    input: Option<wgpu::Buffer>,
) -> std::sync::mpsc::Receiver<EffectOut> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let started = std::time::Instant::now();
        if let Some(result) = input.and_then(|input| inku_fx::gpu_fx::run_on_device(kind, &p, w, h, &input)) {
            let _ = tx.send((Vec::new(), None, started.elapsed().as_secs_f32() * 1000.0, Some(result)));
            return;
        }
        let out = kind.run(&p, w, h, inku_fx::pooled_copy(&px));
        let effect_ms = started.elapsed().as_secs_f32() * 1000.0;
        let prepared = base.and_then(|b| b.prepare(&out));
        let _ = tx.send((out, prepared, effect_ms, None));
    });
    rx
}

/// Draw a few big strokes on every layer (layer 0 is the white paper a new canvas starts
/// with), so the scenarios have real, partly transparent content to show and mix.
pub(super) fn seed_content(canvas: &InkCanvas, layers: usize, first: usize) {
    while canvas.layers().len() < layers {
        canvas.add_layer();
    }
    let (w, h) = (canvas.width() as f64, canvas.height() as f64);
    for layer in first..layers {
        canvas.select_layer(layer);
        canvas.set_color([(220, 80, 60), (60, 120, 220), (80, 200, 120)][layer % 3]);
        canvas.bench_tool(Tool::Pen, 220.0);
        for k in 0..3 {
            let y = h * (0.25 + 0.25 * k as f64) + layer as f64 * 30.0;
            canvas.bench_press(w * 0.1, y, 0.8);
            let samples: Vec<_> = (0..=40)
                .map(|i| {
                    let x = w * (0.1 + 0.8 * i as f64 / 40.0);
                    (x, y + (i as f64 * 0.4 + layer as f64).sin() * h * 0.08, Some(0.4 + 0.5 * (i as f64 * 0.3).sin().abs()))
                })
                .collect();
            canvas.bench_motion(&samples);
            canvas.bench_release();
        }
    }
    canvas.set_color((30, 30, 30));
}

/// `INKU_BENCH_IMAGE`: a picture (JPEG XL, PNG, JPEG...) or a folder of them. Scenarios that
/// start from the usual seeded drawing start from the picture instead, at its own size, as the
/// bottom layer (upper layers get the usual strokes). With a folder, each scenario takes the
/// next picture in name order (the same one on both sides of an A/B).
pub(super) fn bench_images() -> &'static [std::path::PathBuf] {
    static LIST: std::sync::OnceLock<Vec<std::path::PathBuf>> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let Some(p) = std::env::var_os("INKU_BENCH_IMAGE").filter(|v| !v.is_empty()).map(std::path::PathBuf::from) else { return Vec::new() };
        let mut list: Vec<_> = if p.is_dir() {
            std::fs::read_dir(&p)
                .map(|d| d.filter_map(|e| Some(e.ok()?.path())).filter(|f| f.extension().is_some_and(|x| ["jxl", "png", "jpg", "jpeg", "webp"].contains(&x.to_ascii_lowercase().to_str().unwrap_or("")))).collect())
                .unwrap_or_default()
        } else {
            vec![p.clone()]
        };
        list.sort();
        if list.is_empty() {
            eprintln!("inku bench: INKU_BENCH_IMAGE={} holds no picture", p.display());
            std::process::exit(2);
        }
        list
    })
}

/// One picture as a drawing (JPEG XL through the app's own open, anything else through GDK).
pub(super) fn image_drawing(path: &std::path::Path) -> Result<inku_doc::StackData, String> {
    if path.extension().is_some_and(|x| x.eq_ignore_ascii_case("jxl")) {
        return inku_file::load_jxl(path).map(|l| l.data);
    }
    let tex = gdk::Texture::from_filename(path).map_err(|e| e.to_string())?;
    let (w, h) = (tex.width(), tex.height());
    let mut dl = gdk::TextureDownloader::new(&tex);
    dl.set_format(gdk::MemoryFormat::R8g8b8a8);
    let (bytes, stride) = dl.download_bytes();
    let row = w as usize * 4;
    let mut px = Vec::with_capacity(row * h as usize);
    for y in 0..h as usize {
        px.extend_from_slice(&bytes[y * stride..y * stride + row]);
    }
    let name = path.file_stem().map_or("Picture".into(), |s| s.to_string_lossy().into_owned());
    let layer = inku_doc::LayerData { name, visible: true, locked: false, opacity: 1.0, pixels: inku_doc::data_from_pixels(w, h, 4, &px) };
    Ok(inku_doc::StackData { w, h, layers: vec![layer], active: 0 })
}

/// `INKU_BENCH_STRETCH`: scenarios run this many times longer (for slow verification runs).
pub(super) fn stretch() -> f64 {
    std::env::var("INKU_BENCH_STRETCH").ok().and_then(|v| v.parse::<f64>().ok()).filter(|v| *v > 0.0).unwrap_or(1.0)
}

/// A synthetic drawing that compresses like real artwork: smooth gradients, hatching, some
/// noise; the bottom layer opaque, the others partly transparent with soft edges.
pub(super) fn synthetic_drawing(size: i32, layers: usize) -> inku_doc::StackData {
    use rayon::prelude::*;
    let n = size as usize;
    let layers = (0..layers)
        .map(|l| {
            let mut px = vec![0u8; n * n * 4];
            px.par_chunks_mut(n * 4).enumerate().for_each(|(y, row)| {
                for x in 0..n {
                    let (fx, fy) = (x as f32 / n as f32, y as f32 / n as f32);
                    let k = l as f32 * 1.7;
                    let wave = ((fx * 9.0 + k).sin() * (fy * 7.0 - k).cos()) * 0.5 + 0.5;
                    let hatch = (((x + y * 3 + l * 11) / 7) % 5 == 0) as u8 as f32 * 0.15;
                    let h = (x as u32).wrapping_mul(0x9E37_79B9) ^ (y as u32).wrapping_mul(0x85EB_CA6B) ^ (l as u32 * 0xC2B2_AE35);
                    let grain = ((h >> 24) as f32 / 255.0 - 0.5) * 0.06;
                    let v = (wave + hatch + grain).clamp(0.0, 1.0);
                    let alpha = if l == 0 {
                        255.0
                    } else {
                        // Soft blobs: about half of each upper layer is painted.
                        let blob = ((fx * 5.0 + k).sin() + (fy * 4.0 + k * 0.5).cos()) * 0.5;
                        ((blob * 2.0).clamp(0.0, 1.0) * 255.0).round()
                    };
                    let o = x * 4;
                    row[o] = (v * 230.0) as u8;
                    row[o + 1] = ((1.0 - v) * 180.0 + l as f32 * 10.0) as u8;
                    row[o + 2] = (fx * 200.0 + l as f32 * 7.0) as u8;
                    row[o + 3] = alpha as u8;
                }
            });
            inku_doc::LayerData {
                name: format!("Layer {}", l + 1),
                visible: true,
                locked: false,
                opacity: 1.0,
                pixels: inku_doc::data_from_pixels(size, size, 4, &px),
            }
        })
        .collect();
    inku_doc::StackData { w: size, h: size, layers, active: 0 }
}

/// Save the canvas's drawing (replaced by a synthetic one) and open it again, through the real
/// file code; report time, file size and the peak memory of each step (text, result rows, and
/// what failed if anything did).
pub(super) fn file_io(canvas: &InkCanvas, size: i32, layers: usize) -> (String, Vec<(&'static str, f64)>, Option<String>) {
    let gb = |b: u64| b as f64 / (1u64 << 30) as f64;
    let mut out = String::new();
    let mut rows = Vec::new();
    let mut failure = None;
    canvas.replace(synthetic_drawing(size, layers));
    let base = inku_diag::perf::rss_bytes().unwrap_or(0);
    let dir = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir)
        .join("inku");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!("bench-io-{}.jxl", std::process::id()));

    reset_peak();
    let started = std::time::Instant::now();
    let export = canvas.export();
    let saved = inku_file::save_jxl_shared_with_ticket(inku_file::begin_save(&path), export.image, &inku_file::Progress::default());
    let save_ms = started.elapsed().as_secs_f64() * 1000.0;
    let save_peak = peak_rss().unwrap_or(0);
    let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    rows.extend([("save_ms", save_ms), ("file_mb", bytes as f64 / 1e6), ("save_peak_gb", gb(save_peak.saturating_sub(base)))]);
    if let Err(e) = &saved {
        failure = Some(format!("save: {e}"));
    }
    let _ = writeln!(
        out,
        "  save   {save_ms:8.0} ms   file {:.1} MB   peak memory +{:.2} GB{}",
        bytes as f64 / 1e6,
        gb(save_peak.saturating_sub(base)),
        saved.err().map_or(String::new(), |e| format!("   FAILED: {e}"))
    );

    inku_diag::perf::trim_memory();
    let base = inku_diag::perf::rss_bytes().unwrap_or(0);
    reset_peak();
    let started = std::time::Instant::now();
    let loaded = inku_file::load_jxl(&path);
    let open_ms = started.elapsed().as_secs_f64() * 1000.0;
    let open_peak = peak_rss().unwrap_or(0);
    rows.extend([("open_ms", open_ms), ("open_peak_gb", gb(open_peak.saturating_sub(base)))]);
    if let Err(e) = &loaded {
        failure = Some(format!("open: {e}"));
    }
    let _ = writeln!(
        out,
        "  open   {open_ms:8.0} ms   peak memory +{:.2} GB{}",
        gb(open_peak.saturating_sub(base)),
        loaded.as_ref().err().map_or(String::new(), |e| format!("   FAILED: {e}"))
    );
    if let Ok(loaded) = loaded {
        let started = std::time::Instant::now();
        canvas.replace(loaded.data);
        let replace_ms = started.elapsed().as_secs_f64() * 1000.0;
        rows.push(("replace_ms", replace_ms));
        let _ = writeln!(out, "  replace {replace_ms:7.0} ms (the opened drawing becomes the canvas)");
    }
    let _ = std::fs::remove_file(&path);
    (out, rows, failure)
}

impl Run {
    /// Paced runs: frames at the ticks of the `refresh_hz` clock (see the header), for up to
    /// `BURST` of wall time, then GTK gets a turn (not on the clock). Returns the scenario time
    /// reached.
    pub(super) fn paced_burst(&mut self, canvas: &InkCanvas, sc: &'static Scenario) -> f64 {
        use std::time::{Duration, Instant};
        let hz = self.refresh_hz;
        let end = sc.seconds * stretch() + WARMUP_S;
        let now = Instant::now();
        let start = match (self.pace_start, self.pace_away.take()) {
            (Some(start), Some(away)) => start + (now - away),
            (Some(start), None) => start,
            (None, _) => now,
        };
        self.pace_start = Some(start);
        let tick = |k: u64| start + Duration::from_secs_f64(k as f64 / hz);
        let ms = |d: Duration| d.as_secs_f32() * 1000.0;
        let mut t = self.vframe as f64 / hz;
        while t < end && now.elapsed() < BURST {
            wait_until(tick(self.vframe));
            let a = Instant::now();
            self.step(canvas, sc, t);
            let b = Instant::now();
            canvas.bench_frame_offscreen();
            let c = Instant::now();
            // The next frame starts at the first tick after this one is done (as under vsync).
            let next = (((c - start).as_secs_f64() * hz).ceil() as u64).max(self.vframe + 1);
            let interval = (next - self.vframe) as f32 * 1000.0 / hz as f32;
            let input = self.pending_input_ms.take();
            if t < WARMUP_S {
                self.samples.warmup_worst_ms = self.samples.warmup_worst_ms.max(interval);
            } else {
                let s = &mut self.samples;
                s.frame_ms.push(interval);
                s.cpu_ms.push(ms(c - a));
                s.before_ms.push(ms(b - a));
                s.snapshot_ms.push(ms(c - b));
                s.input_ms.extend(input);
                s.frames.push(FrameRec { t: t as f32, frame: interval, cpu: ms(c - a), before: ms(b - a), canvas: ms(c - b), after: f32::NAN, input: input.unwrap_or(f32::NAN) });
            }
            self.vframe = next;
            t = next as f64 / hz;
        }
        self.pace_away = Some(Instant::now());
        t
    }

    pub(super) fn begin(&mut self, canvas: &InkCanvas) {
        let Some(sc) = self.scenario() else { return };
        *CURRENT.lock().unwrap_or_else(|e| e.into_inner()) = sc.name;
        if matches!(sc.action, Action::FileIo) {
            let (text, rows, failure) = file_io(canvas, sc.canvas, sc.layers);
            let _ = writeln!(self.report, "\n[{}] {}x{} px, {} layers, save + open\n{text}", sc.name, sc.canvas, sc.canvas, sc.layers);
            // (Numbered like the frame rows `finish_scenario` adds for this run.)
            let run = self.runs_done.get(sc.name).copied().unwrap_or(0) + 1;
            for (metric, v) in rows {
                self.res.add(sc.name, run, metric, v);
            }
            let line: Vec<String> = text.lines().map(|l| l.split_whitespace().collect::<Vec<_>>().join(" ")).collect();
            let _ = writeln!(self.brief, "{:<26} {}", sc.name, line.join("; "));
            if let Some(e) = failure {
                self.fail(sc.name, run, &e);
            }
            self.seeded = None; // (the canvas holds the synthetic drawing now)
        }
        // (The effect scenarios need a layer with both paint and empty pixels: an earlier
        // scenario may have kept an effect that left none, so they always start from fresh content.)
        let fresh = matches!(sc.action, Action::EffectZoom | Action::EffectLevels | Action::EffectPreview(..) | Action::ZoomLevels | Action::ZoomLevelsFull | Action::StrokeUnzoom | Action::Push(true));
        let images = bench_images();
        let picture = !images.is_empty() && !matches!(sc.action, Action::ZoomLevelsFull | Action::FileIo | Action::StrokeUnzoom | Action::Push(true));
        let need_new = fresh || picture || self.seeded != Some((sc.canvas, sc.layers));
        if need_new && picture {
            self.seeded = None;
            let path = &images[self.image_no % images.len()];
            self.image_no += 1;
            match image_drawing(path) {
                Ok(data) => canvas.replace(data),
                Err(e) => {
                    eprintln!("inku bench: cannot open {}: {e}", path.display());
                    std::process::exit(2);
                }
            }
            self.image = Some(path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
            canvas.bench_view(1.0, 0.5, 0.5);
            seed_content(canvas, sc.layers, 1);
        } else if need_new {
            self.image = None;
            self.seeded = Some((sc.canvas, sc.layers));
            canvas.new_blank(sc.canvas, sc.canvas, None, false);
            canvas.bench_view(1.0, 0.5, 0.5);
            if matches!(sc.action, Action::ZoomLevelsFull | Action::StrokeUnzoom) {
                while canvas.layers().len() < sc.layers {
                    canvas.add_layer();
                }
                canvas.bench_fill_layers();
            }
            if matches!(sc.action, Action::Push(true)) {
                while canvas.layers().len() < sc.layers {
                    canvas.add_layer();
                }
                canvas.bench_texture_layers();
            }
            seed_content(canvas, sc.layers, 0);
            if matches!(sc.action, Action::ZoomLevelsFull | Action::StrokeUnzoom | Action::Push(true)) {
                self.seeded = None; // (not the usual drawing: the next scenario starts afresh)
            }
        }
        let shot = matches!(sc.action, Action::Shot(..) | Action::StrokeShot(..));
        self.frame_no = 0;
        self.ui_step = 0;
        crate::canvas::FROZEN_CLOCK.store(shot, std::sync::atomic::Ordering::Relaxed);
        match sc.action {
            // (Off-centre, so mirroring and turning really move the picture.)
            Action::Shot(angle, fx, fy) => {
                canvas.bench_orient(angle, fx, fy);
                canvas.bench_view(sc.zoom_rel, 0.37, 0.43);
            }
            Action::StrokeEdge(..) => {
                canvas.bench_orient(0.0, false, false);
                canvas.bench_view(sc.zoom_rel, 0.02, 0.5);
            }
            _ => {
                canvas.bench_orient(0.0, false, false);
                canvas.bench_view(sc.zoom_rel, 0.5, 0.5);
            }
        }
        // (A selection blocks the GPU stroke path: only `Ants` has one.)
        if matches!(sc.action, Action::Ants) {
            canvas.select_all();
            self.selected = true;
        } else if matches!(sc.action, Action::Transform(true)) {
            canvas.bench_select_blob();
            self.selected = true;
        } else if self.selected {
            canvas.deselect();
            self.selected = false;
        }
        if let Some((tool, preset)) = self.restore_preset.take() {
            canvas.bench_preset(tool, |o| *o = preset);
        }
        if let Action::StrokeShot(size) = sc.action {
            canvas.bench_tool(Tool::Pen, size);
            canvas.set_color((240, 170, 30));
        } else if let Action::Stroke(tool, size) | Action::StrokeLong(tool, size) | Action::StrokeEdge(tool, size) = sc.action {
            canvas.bench_tool(tool, size);
            // Far out with brushes that repaint much of the canvas at every event (the readback
            // budget): a wet pen with dense stamps, a soft (stamped, not swept) eraser.
            if sc.name == "stroke-farthest-wet" {
                let before = canvas.bench_preset(Tool::Pen, |o| {
                    o.ink.wet = true;
                    o.wet.kind = inku_brush::preset::SmudgeKind::Mix;
                    o.tip.spacing = 0.02;
                });
                self.restore_preset = Some((Tool::Pen, before));
            } else if sc.name == "stroke-farthest-eraser" {
                self.restore_preset = Some((Tool::Eraser, canvas.bench_preset(Tool::Eraser, |o| o.tip.hardness = 0.5)));
            }
            if tool == Tool::Blend {
                // Scenarios named "blend-soften..." soften; the others smear.
                use inku_brush::preset::SmudgeKind;
                canvas.bench_blend_kind(if sc.name.starts_with("blend-soften") { SmudgeKind::Soften } else { SmudgeKind::Smear });
            }
        } else {
            canvas.bench_tool(Tool::Pen, 24.0);
        }
        // Scenarios named "...-hard..." show zoomed-out pictures with hard (centre-sample) mips.
        canvas.bench_filter(!sc.name.contains("-hard"));
        if cap_hz().is_some() {
            // (A fixed window size the whole run: `INKU_BENCH_SIZE`.)
        } else if matches!(sc.action, Action::PanFullscreen) {
            self.window.fullscreen();
        } else if self.window.is_fullscreen() {
            self.window.unfullscreen();
        }
        if matches!(sc.action, Action::Transform(_)) {
            canvas.begin_transform();
        }
        self.opens.clear();
        if matches!(sc.action, Action::OpenZoom) {
            let n = (sc.seconds * stretch() / 2.0).ceil() as usize;
            for _ in 0..n {
                let images = bench_images();
                let data = if images.is_empty() {
                    synthetic_drawing(sc.canvas, sc.layers)
                } else {
                    let path = &images[self.image_no % images.len()];
                    self.image_no += 1;
                    image_drawing(path).unwrap_or_else(|e| {
                        eprintln!("inku bench: cannot open {}: {e}", path.display());
                        std::process::exit(2);
                    })
                };
                self.opens.push(data);
            }
            self.opens.reverse(); // (popped from the end)
        }
        self.samples = Samples::default();
        self.burst = uncapped() && sc.can_burst();
        self.paced = !uncapped() && sc.can_burst() && cap_hz().is_some();
        self.refresh_hz = if self.paced { cap_hz().unwrap_or(self.display_hz) } else { self.display_hz };
        self.pace_start = None;
        self.pace_away = None;
        self.vframe = 0;
        self.pen_down = false;
        self.stroke_t = 0.0;
        self.pending_input_ms = None;
        self.totals_before = inku_diag::perf::totals();
        self.cpu_before = process_cpu_ms();
    }

    /// Advance the scripted action to time `t` seconds into the scenario.
    pub(super) fn step(&mut self, canvas: &InkCanvas, sc: &Scenario, t: f64) {
        if self.samples.steps.is_multiple_of(16)
            && let Some(now) = inku_diag::perf::process_vram_bytes() {
                self.samples.vram_peak = Some(self.samples.vram_peak.unwrap_or(0).max(now));
            }
        self.samples.steps += 1;
        let (w, h) = (canvas.width() as f64, canvas.height() as f64);
        let (cx, cy) = (w * 0.5, h * 0.5);
        match sc.action {
            Action::Static | Action::Shot(..) | Action::FileIo | Action::Ants => canvas.queue_draw(),
            Action::LayerMenu => {
                canvas.queue_draw();
                // (time, what to do, label of the screenshot taken just before the next step)
                const SCRIPT: &[(f64, &str)] = &[
                    (0.3, "open"),
                    (1.2, "shot:1-open"),
                    (1.6, "row-menu"),
                    (2.5, "shot:2-row-menu"),
                    (2.9, "close"),
                    (3.6, "open"),
                    (4.5, "shot:3-reopened-after-close-with-menu"),
                    (4.9, "dismiss"),
                    (5.4, "open"),
                    (6.3, "shot:4-reopened-after-dismiss"),
                    (6.6, "close"),
                    (7.0, "open"),
                    (7.9, "shot:5-reopened-again"),
                    (8.3, "dismiss"),
                ];
                while let Some(&(at, what)) = SCRIPT.get(self.ui_step) {
                    if t < at {
                        break;
                    }
                    self.ui_step += 1;
                    let ui = self.ui.clone();
                    match what {
                        "open" => (ui.open_layers)(),
                        "row-menu" => {
                            if !(ui.open_layer_menu)(0) {
                                let _ = writeln!(self.report, "  (no layer row to open a menu on)");
                            }
                        }
                        "close" => (ui.close_layers)(),
                        "dismiss" => (ui.dismiss)(),
                        shot => {
                            let label = shot.trim_start_matches("shot:");
                            let line = match screen_shot(&format!("{}-{label}", sc.name)) {
                                Ok(path) => format!("  {label}: {}", path.display()),
                                Err(e) => {
                                    let run = self.runs_done.get(sc.name).copied().unwrap_or(0) + 1;
                                    self.fail(sc.name, run, &format!("screenshot {label}: {e}"));
                                    format!("  {label}: screenshot failed: {e}")
                                }
                            };
                            let _ = writeln!(self.brief, "{:<26} {}", sc.name, line.trim());
                            let _ = writeln!(self.report, "{line}");
                        }
                    }
                }
            }
            Action::PanFullscreen => {
                let a = t * 1.6;
                canvas.bench_view(sc.zoom_rel, 0.5 + 0.18 * a.cos(), 0.5 + 0.18 * a.sin());
            }
            Action::Transform(_) => {
                // Grab the middle of the box and carry it round a circle (one drag per second).
                let a = t * 2.0;
                let (x, y) = (cx + a.cos() * w * 0.15, cy + a.sin() * h * 0.15);
                if t % 1.0 < 0.9 {
                    if !self.pen_down {
                        canvas.bench_press(x, y, 1.0);
                        self.pen_down = true;
                    } else {
                        let us = canvas.bench_motion(&[(x, y, Some(1.0))]);
                        self.pending_input_ms = Some(us as f32 / 1000.0);
                    }
                } else if self.pen_down {
                    let us = canvas.bench_release();
                    self.samples.release_ms.push(us as f32 / 1000.0);
                    self.pen_down = false;
                }
            }
            Action::StrokeShot(_) => {
                // 4 strokes of 48 frames (3 samples each), then nothing: counted in frames.
                let k = self.frame_no;
                self.frame_no += 1;
                let (stroke, at) = (k / 56, k % 56);
                if stroke < 4 && at < 48 {
                    let path = |u: f64| {
                        let a = stroke as f64 * 1.3;
                        (cx + (u * 3.0 + a).sin() * w * 0.3, cy + (u * 2.0 + a * 0.7).cos() * h * 0.3, 0.3 + 0.6 * (u * 4.0).sin().abs())
                    };
                    if at == 0 {
                        let (x, y, p) = path(0.0);
                        canvas.bench_press(x, y, p);
                        self.pen_down = true;
                    } else {
                        let samples: Vec<_> = (1..=3)
                            .map(|i| {
                                let (x, y, p) = path((at as f64 - 1.0 + i as f64 / 3.0) / 48.0);
                                (x, y, Some(p))
                            })
                            .collect();
                        canvas.bench_motion(&samples);
                    }
                } else if self.pen_down {
                    canvas.bench_release();
                    self.pen_down = false;
                } else {
                    canvas.queue_draw();
                }
            }
            Action::Push(_) => {
                // Cycles of 1.2 s: 0.85 s of strokes (two per cycle, lifted mid-zoom) while the
                // zoom swings through several levels and the view pans; then a rest at a level
                // picked per cycle, its last frame checked strictly.
                let cycle = 1.2;
                let n = (t / cycle) as u64;
                let p = t % cycle;
                let hash = |k: u64| ((k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 33) % 10_000) as f64 / 10_000.0;
                let dpi = canvas.scale_factor().max(1) as f64;
                let fit = canvas.bench_fit().max(1e-9);
                // (The findings of the check asked for on the previous frame.)
                if self.frame_no == 1 {
                    self.frame_no = 0;
                    let found = crate::canvas::REST_FINDINGS.lock().unwrap().take();
                    let line = match found {
                        Some(f) => format!(
                            "  rest {n}: {} tiles checked, {} wrong, {} holes, {} from another level",
                            f.checked, f.wrong, f.holes, f.other_level
                        ),
                        None => format!("  rest {n}: no frame checked"),
                    };
                    let _ = writeln!(self.report, "{line}");
                    if found.is_none_or(|f| f.wrong + f.holes + f.other_level > 0) {
                        let _ = writeln!(self.brief, "{:<26} {}", sc.name, line.trim());
                        let run = self.runs_done.get(sc.name).copied().unwrap_or(0) + 1;
                        self.fail(sc.name, run, line.trim());
                    }
                }
                if p < 0.85 {
                    // Zoom: 2^(1 .. -6) swung fast, off a per-cycle centre; the view drifts.
                    let swing = (p * 9.0 + hash(n) * 6.0).sin();
                    let zoom = 2f64.powf(-2.5 + 3.5 * swing - 1.0 * hash(n + 7));
                    let (fx, fy) = (0.5 + 0.3 * (t * 1.3 + hash(n + 3) * 6.0).sin(), 0.5 + 0.3 * (t * 1.1 + hash(n + 5) * 6.0).cos());
                    canvas.bench_view(zoom / dpi / fit, fx, fy);
                    let down = p < 0.38 || (0.45..0.82).contains(&p);
                    // Each cycle another tool (pen, eraser, blend, pen), and between the two
                    // strokes an undo, a redo or both.
                    if !self.pen_down && down {
                        let tool = [Tool::Pen, Tool::Eraser, Tool::Blend, Tool::Pen][(n % 4) as usize];
                        canvas.bench_tool(tool, 30.0 + 90.0 * hash(n + 19));
                    }
                    if (0.40..0.45).contains(&p) && self.frame_no != 2 {
                        self.frame_no = 2;
                        match n % 3 {
                            0 => canvas.undo(),
                            1 => {
                                canvas.undo();
                                canvas.redo();
                            }
                            _ => {}
                        }
                    }
                    if p >= 0.45 && self.frame_no == 2 {
                        self.frame_no = 0;
                    }
                    let (w, h) = (canvas.width() as f64, canvas.height() as f64);
                    let (x, y) = (w * (0.5 + 0.4 * (p * 11.0 + n as f64).sin()), h * (0.5 + 0.4 * (p * 7.0 + n as f64 * 1.7).cos()));
                    if down && !self.pen_down {
                        canvas.bench_press(x, y, 0.8);
                        self.pen_down = true;
                    } else if down {
                        canvas.bench_motion(&[(x, y, Some(0.8))]);
                    } else if self.pen_down {
                        canvas.bench_release();
                        self.pen_down = false;
                    }
                } else {
                    if self.pen_down {
                        canvas.bench_release();
                        self.pen_down = false;
                    }
                    // Rest at 2^(0.5 .. -5.5), a place of its own; checked on its last frames.
                    let zoom = 2f64.powf(0.5 - 6.0 * hash(n + 11));
                    canvas.bench_view(zoom / dpi / fit, 0.3 + 0.4 * hash(n + 13), 0.3 + 0.4 * hash(n + 17));
                    if p >= cycle - 0.05 && self.ui_step as u64 <= n && t > WARMUP_S {
                        self.ui_step = n as usize + 1;
                        crate::canvas::VERIFY_REST.store(true, std::sync::atomic::Ordering::Relaxed);
                        self.frame_no = 1;
                    }
                    canvas.queue_draw();
                }
            }
            Action::StrokeUnzoom => {
                // Draw at 100 % for 1 s, keep drawing while zooming out to 1/32 over 0.6 s, rest
                // (pen down) for 0.8 s; the canvas then, the pen lifted, the canvas again.
                let fit = canvas.bench_fit().max(1e-9);
                let dpi = canvas.scale_factor().max(1) as f64;
                let out = ((t - 1.0) / 0.6).clamp(0.0, 1.0);
                canvas.bench_view(2f64.powf(-5.0 * out) / dpi / fit, 0.5, 0.5);
                let path = |u: f64| (cx + (u * 5.0).sin() * w * 0.35, cy + (u * 3.7).cos() * h * 0.35, 0.9);
                if t < 1.6 {
                    let (x, y, p) = path(t);
                    if !self.pen_down {
                        canvas.bench_press(x, y, p);
                        self.pen_down = true;
                    } else {
                        canvas.bench_motion(&[(x, y, Some(p))]);
                    }
                } else if t >= 2.4 && self.ui_step == 0 {
                    self.ui_step = 1;
                    self.held_pixels = super::report::canvas_pixels(canvas).ok();
                    canvas.bench_release();
                    self.pen_down = false;
                } else if t >= 3.4 && self.ui_step == 1 {
                    self.ui_step = 2;
                    let after = super::report::canvas_pixels(canvas);
                    // (Inside the canvas only: the living background moves on its own.)
                    let corners = canvas.bench_canvas_corners();
                    let fx = |f: fn(f64, f64) -> f64, i: usize| corners.iter().map(|c| if i == 0 { c.0 } else { c.1 }).fold(if f(0.0, 1.0) == 0.0 { f64::MAX } else { f64::MIN }, f);
                    // (Inset past the canvas's rounded corners.)
                    let (x0, x1, y0, y1) = (fx(f64::min, 0) + 12.0, fx(f64::max, 0) - 12.0, fx(f64::min, 1) + 12.0, fx(f64::max, 1) - 12.0);
                    let cw = canvas.width() as usize;
                    let differ = match (self.held_pixels.take(), &after) {
                        (Some(a), Ok(b)) if a.len() == b.len() => (0..b.len() / 4)
                            .filter(|&i| {
                                let (x, y) = ((i % cw) as f64, (i / cw) as f64);
                                x >= x0 && x <= x1 && y >= y0 && y <= y1 && (0..4).any(|c| a[i * 4 + c].abs_diff(b[i * 4 + c]) > 2)
                            })
                            .count(),
                        (_, Err(e)) => {
                            let _ = writeln!(self.brief, "{:<26} capture failed: {e}", sc.name);
                            usize::MAX
                        }
                        _ => usize::MAX,
                    };
                    let line = format!("  pen down vs up: {differ} pixels differ");
                    let _ = writeln!(self.brief, "{:<26} {}", sc.name, line.trim());
                    let _ = writeln!(self.report, "{line}");
                    if differ > 0 {
                        let run = self.runs_done.get(sc.name).copied().unwrap_or(0) + 1;
                        self.fail(sc.name, run, &format!("the canvas with the pen down differs from it lifted in {differ} pixels"));
                    }
                } else {
                    canvas.queue_draw();
                }
            }
            Action::OpenZoom => {
                let due = ((t - WARMUP_S - 0.1) / 2.0).floor();
                if due >= self.frame_no as f64
                    && let Some(data) = self.opens.pop()
                {
                    self.frame_no += 1;
                    let started = std::time::Instant::now();
                    canvas.open_document(data);
                    self.pending_input_ms = Some(started.elapsed().as_secs_f32() * 1000.0);
                }
                let phase = (t * std::f64::consts::PI).sin();
                canvas.bench_view((phase * 1.6).exp() * sc.zoom_rel, 0.5 + 0.05 * (t * 0.7).sin(), 0.5);
            }
            Action::UndoZoom => {
                // The zoom of `ZoomLevels`, slower (every 4 s); each 1.5 s: a stroke of 0.5 s, then
                // undo, undo, redo, redo, undo every 0.2 s (the history moving under the levels).
                let phase = (t / 4.0).fract();
                let tri = 1.0 - (2.0 * phase - 1.0).abs();
                let dpi = canvas.scale_factor().max(1) as f64;
                let zoom = 2f64.powf(0.6 - 5.2 * tri) / dpi;
                canvas.bench_view(zoom / canvas.bench_fit().max(1e-9), 0.5 + 0.1 * (t * 0.9).sin(), 0.5 + 0.1 * (t * 0.6).cos());
                let cycle = t % 1.5;
                let n = (t / 1.5) as u64;
                let (w, h) = (canvas.width() as f64, canvas.height() as f64);
                let path = |s: f64| {
                    let k = n as f64 * 1.3;
                    (w * (0.5 + 0.3 * (s * 4.0 + k).sin()), h * (0.5 + 0.3 * (s * 5.5 + k * 0.7).cos()), 0.8)
                };
                if cycle < 0.5 {
                    let (x, y, p) = path(cycle);
                    if !self.pen_down {
                        canvas.bench_press(x, y, p);
                        self.pen_down = true;
                    } else {
                        canvas.bench_motion(&[(x, y, Some(p))]);
                    }
                } else {
                    if self.pen_down {
                        canvas.bench_release();
                        self.pen_down = false;
                    }
                    let k = n * 8 + ((cycle - 0.5) / 0.2) as u64;
                    if k != self.frame_no && cycle >= 0.6 {
                        self.frame_no = k;
                        match ((cycle - 0.6) / 0.2) as u64 {
                            0 | 1 | 4 => canvas.undo(),
                            _ => canvas.redo(),
                        }
                    }
                    canvas.queue_draw();
                }
            }
            Action::BigEdit => {
                // Step k: invert, undo, redo, undo, redo...
                let k = (t / 0.4) as u64;
                if k != self.frame_no {
                    self.frame_no = k;
                    match k % 4 {
                        0 => canvas.invert_layer(0),
                        1 | 3 => canvas.undo(),
                        _ => canvas.redo(),
                    }
                } else {
                    canvas.queue_draw();
                }
            }
            Action::EffectPreview(kind, settings) => {
                if self.frame_no == 0 {
                    self.frame_no = 1;
                    self.effect_no = 0;
                    self.effect = self.begin_effect_on_painted_layer(canvas);
                    self.effect_input = None;
                }
                self.show_finished_effect(canvas);
                if let Some((id, (w, h, px))) = self.effect.as_ref()
                    && self.effect_job.is_none()
                    && self.effect_ready.is_none()
                    && self.effect_next_at.is_none_or(|at| std::time::Instant::now() >= at)
                {
                    // (Defaults, with the first slider nudged each time: a slider being dragged.)
                    let mut p = inku_fx::Params::defaults(kind.params());
                    for &(key, value) in settings {
                        p.set(key, value);
                    }
                    if let Some(def) = kind.params().iter().find(|d| matches!(d.default_value(), inku_fx::Value::Num(_))) {
                        let inku_fx::Value::Num(v) = def.default_value() else { unreachable!() };
                        let step = [0.0, 0.1, 0.2, 0.1][self.effect_no as usize % 4];
                        p.set(def.key, inku_fx::Value::Num(v * (1.0 + step)));
                    }
                    self.effect_no += 1;
                    self.effect_job = Some(start_effect(kind, p, *w, *h, px.clone(), canvas.effect_base(*id), effect_input(&mut self.effect_input, canvas, *id)));
                }
                canvas.queue_draw();
            }
            Action::EffectLevels => {
                let k = self.frame_no;
                self.frame_no += 1;
                if k == 0 {
                    for id in canvas.layers().iter().map(|l| l.id) {
                        match canvas.effect_begin(id) {
                            Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.contains(&0) => {
                                self.effect = Some((id, (snap.0, snap.1, std::sync::Arc::new(snap.2))));
                                self.effect_input = None;
                                break;
                            }
                            Some(_) => {
                                canvas.effect_finish(id, false);
                            }
                            None => {}
                        }
                    }
                }
                // Every 60 frames: at "fit" for 20 frames, then close up (a new preview there),
                // then back at "fit".
                let phase = k % 60;
                if phase == 0 {
                    canvas.bench_view(1.0, 0.5, 0.5);
                } else if phase == 20 {
                    canvas.bench_view(4.0 + (k / 60 % 3) as f64, 0.3 + 0.2 * (k / 60 % 3) as f64, 0.5);
                } else if phase == 30 {
                    if let Some((id, (w, h, px))) = self.effect.as_ref() {
                        let kind = inku_fx::EffectKind::Gravity;
                        let mut p = inku_fx::Params::defaults(kind.params());
                        let n = (k / 60) as f64;
                        p.set("direction", inku_fx::Value::Num((n * 67.0) % 360.0));
                        p.set("amount", inku_fx::Value::Num(30.0 + (n * 23.0) % 70.0));
                        if self.effect_job.is_none() {
                            self.effect_job = Some(start_effect(kind, p, *w, *h, px.clone(), canvas.effect_base(*id), effect_input(&mut self.effect_input, canvas, *id)));
                        }
                    }
                } else {
                    canvas.queue_draw();
                }
                self.show_finished_effect(canvas);
            }
            Action::EffectZoom => {
                let k = self.frame_no;
                self.frame_no += 1;
                if k == 0 {
                    // (On the first layer that has something drawn on it.)
                    for id in canvas.layers().iter().map(|l| l.id) {
                        match canvas.effect_begin(id) {
                            Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.contains(&0) => {
                                self.effect = Some((id, (snap.0, snap.1, std::sync::Arc::new(snap.2))));
                                self.effect_input = None;
                                break;
                            }
                            Some(_) => {
                                canvas.effect_finish(id, false);
                            }
                            None => {}
                        }
                    }
                }
                // A new preview every 20 frames for the first 2/3 of the run (like a slider being
                // dragged), then the result is kept.
                let total = (sc.seconds * if self.burst { UNCAPPED_HZ } else { self.refresh_hz }) as u64;
                if let Some((id, (w, h, px))) = self.effect.as_ref() {
                    if k.is_multiple_of(20) && k < total * 2 / 3 {
                        let kind = inku_fx::EffectKind::Gravity;
                        let mut p = inku_fx::Params::defaults(kind.params());
                        let n = (k / 20) as f64;
                        p.set("direction", inku_fx::Value::Num((n * 67.0) % 360.0));
                        p.set("amount", inku_fx::Value::Num(30.0 + (n * 23.0) % 70.0));
                        // (Every third preview treats white as empty: the whole layer turns opaque.)
                        if (k / 20) % 3 == 2 {
                            p.set("empty", inku_fx::Value::Index(1));
                        }
                        if self.effect_job.is_none() {
                            self.effect_job = Some(start_effect(kind, p, *w, *h, px.clone(), canvas.effect_base(*id), effect_input(&mut self.effect_input, canvas, *id)));
                        }
                    } else if k == total * 2 / 3 {
                        self.effect_job = None;
                        canvas.effect_finish(*id, true);
                        self.effect = None;
                    }
                }
                self.show_finished_effect(canvas);
                // Wheel bursts out and back in at moving points, with pans in between.
                let (vw, vh) = (canvas.width() as f64, canvas.height() as f64);
                let phase = k % 150;
                let at = ((k / 150) as f64 * 1.7).sin() * 0.35 + 0.5;
                if phase < 60 && phase.is_multiple_of(3) {
                    canvas.bench_wheel(1.0, vw * at, vh * (1.0 - at));
                } else if (60..90).contains(&phase) {
                    let a = k as f64 * 0.21 + (k / 150) as f64;
                    canvas.bench_pan_by(a.cos() * 37.0, a.sin() * 23.0);
                } else if (90..150).contains(&phase) && phase.is_multiple_of(3) {
                    canvas.bench_wheel(-1.0, vw * (1.0 - at), vh * at);
                } else {
                    canvas.queue_draw();
                }
            }
            Action::Roll => {
                canvas.bench_orient(t * 23.0, false, false);
                canvas.bench_view(sc.zoom_rel, 0.5 + 0.1 * (t * 0.9).cos(), 0.5 + 0.1 * (t * 0.9).sin());
            }
            Action::Hover => {
                let a = t * 3.0;
                canvas.bench_hover(cx + a.cos() * w * 0.3, cy + (a * 1.3).sin() * h * 0.3);
            }
            Action::Pan => {
                let a = t * 1.6;
                canvas.bench_view(sc.zoom_rel, 0.5 + 0.18 * a.cos(), 0.5 + 0.18 * a.sin());
            }
            Action::Wheel(_) => {
                // Bursts of wheel notches, out then back in (down to a small canvas: the
                // background dims), every 0.12 s, around points that wander.
                let k = (t / 0.12) as u64;
                if k + 1 != self.frame_no {
                    self.frame_no = k + 1; // (0 = none yet)
                    let (vw, vh) = (canvas.width() as f64, canvas.height() as f64);
                    let at = (k as f64 * 0.9).sin() * 0.25 + 0.5;
                    let notches = if (k / 4).is_multiple_of(2) { -1.5 } else { 1.5 };
                    canvas.bench_wheel(notches, vw * at, vh * (1.0 - at));
                } else {
                    canvas.queue_draw();
                }
            }
            Action::ZoomLevels | Action::ZoomLevelsFull | Action::ZoomLevelsWarm => {
                // Device scale 2^0.6 .. 2^-4.6 and back (a triangle in octaves), every 3 s:
                // about 3.5 octaves a second, every level crossed twice per cycle.
                let phase = (t / 3.0).fract();
                let tri = 1.0 - (2.0 * phase - 1.0).abs(); // 0 -> 1 -> 0
                let octave = 0.6 - 5.2 * tri;
                let dpi = canvas.scale_factor().max(1) as f64;
                let zoom = 2f64.powf(octave) / dpi;
                canvas.bench_view(zoom / canvas.bench_fit().max(1e-9), 0.5 + 0.15 * (t * 0.9).sin(), 0.5 + 0.1 * (t * 0.6).cos());
            }
            Action::Zoom => {
                // 1/4 .. 6x of fit, exponentially, a full cycle every 2 s.
                let phase = (t * std::f64::consts::PI).sin();
                let zoom = (phase * 1.6).exp() * sc.zoom_rel;
                canvas.bench_view(zoom, 0.5 + 0.05 * (t * 0.7).sin(), 0.5);
            }
            Action::Stroke(..) | Action::StrokeEdge(..) | Action::StrokeLong(..) => {
                // Strokes of 0.8 s with a short lift between them (a long one: all but the end).
                let long = matches!(sc.action, Action::StrokeLong(..));
                let len = if long { (sc.seconds * stretch() - 0.15).max(0.2) } else { 0.8 };
                let cycle = if long { t } else { t % (len + 0.1) };
                // Scenarios named "stroke-farthest..." keep the path on the (small) canvas, at the
                // same speed on screen as a hand there (so much faster over the canvas).
                let reach = if sc.name.starts_with("stroke-farthest") { sc.zoom_rel } else { 1.0 };
                let path = |s: f64| {
                    let s = s / reach;
                    let k = self.stroke_no as f64 * 0.7;
                    (
                        cx + (s * 2.1 + k).sin() * w * 0.35 * reach,
                        cy + (s * 3.3 + k * 1.3).cos() * h * 0.3 * reach,
                        0.35 + 0.6 * (s * 5.0).sin().abs(),
                    )
                };
                if cycle < len {
                    if !self.pen_down {
                        let (x, y, p) = path(t);
                        canvas.bench_press(x, y, p);
                        self.pen_down = true;
                    } else {
                        // The samples a tablet would have delivered since the last frame.
                        let from = self.stroke_t;
                        let mut samples = Vec::with_capacity(SAMPLES_PER_EVENT);
                        for i in 1..=SAMPLES_PER_EVENT {
                            let (x, y, p) = path(from + (t - from) * i as f64 / SAMPLES_PER_EVENT as f64);
                            samples.push((x, y, Some(p)));
                        }
                        let us = canvas.bench_motion(&samples);
                        self.pending_input_ms = Some(us as f32 / 1000.0);
                    }
                    self.stroke_t = t;
                } else if self.pen_down {
                    let us = canvas.bench_release();
                    self.samples.release_ms.push(us as f32 / 1000.0);
                    self.pen_down = false;
                    self.stroke_no += 1;
                }
            }
        }
    }

    /// Begins an effect preview on the first layer with both paint and empty pixels.
    pub(super) fn begin_effect_on_painted_layer(&self, canvas: &InkCanvas) -> Option<(u64, (usize, usize, std::sync::Arc<Vec<u32>>))> {
        for id in canvas.layers().iter().map(|l| l.id) {
            match canvas.effect_begin(id) {
                Some(snap) if snap.2.iter().any(|&p| p != 0) && snap.2.contains(&0) => {
                    return Some((id, (snap.0, snap.1, std::sync::Arc::new(snap.2))));
                }
                Some(_) => {
                    canvas.effect_finish(id, false);
                }
                None => {}
            }
        }
        None
    }

    /// Shows a preview the worker has finished; the UI thread's cost of that is the scenario's
    /// "input event" time.
    pub(super) fn show_finished_effect(&mut self, canvas: &InkCanvas) {
        let ready = self.effect_ready.take().or_else(|| self.effect_job.as_ref().and_then(|rx| rx.try_recv().ok()));
        let Some((out, prepared, effect_ms, device)) = ready else { return };
        self.effect_job = None;
        self.samples.effect_ms.push(effect_ms);
        let Some((id, _)) = self.effect.as_ref() else { return };
        let started = std::time::Instant::now();
        if let Some(result) = device {
            if !self.burst {
                let idle = std::time::Duration::from_secs_f32(effect_ms / 1000.0).mul_f64(crate::effects_ui::GPU_PREVIEW_IDLE);
                self.effect_next_at = Some(std::time::Instant::now() + idle);
            }
            canvas.effect_show_gpu(*id, result);
            self.pending_input_ms = Some(started.elapsed().as_secs_f32() * 1000.0);
            return;
        }
        match prepared {
            Some(prep) => {
                canvas.effect_show_prepared(*id, prep, Some(&out));
            }
            None => canvas.effect_show(*id, &out),
        }
        inku_fx::recycle(out);
        self.pending_input_ms = Some(started.elapsed().as_secs_f32() * 1000.0);
    }
}

/// Sleep until `deadline`, the last stretch spun so the frame starts on time (a sleep can
/// overshoot by a good part of a millisecond).
fn wait_until(deadline: std::time::Instant) {
    const SPIN: std::time::Duration = std::time::Duration::from_micros(400);
    let now = std::time::Instant::now();
    if deadline > now + SPIN {
        std::thread::sleep(deadline - now - SPIN);
    }
    while std::time::Instant::now() < deadline {
        std::hint::spin_loop();
    }
}
