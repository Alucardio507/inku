//! Results: finishing a scenario (its numbers, checks and screenshots), the report and
//! `results.tsv`, and comparing two runs.

use super::*;

/// `INKU_BENCH_COMPARE=[base,]new`: compare result directories (or results.tsv files) and
/// quit, without opening a window. Prints only what matters (context warnings, changes beyond
/// noise, failures, screenshot differences); writes everything to `<new>/compare.tsv` and diff
/// pictures to `<new>/diff/`. Exit code: 0, 1 if anything FAILED or got WORSE, 2 on bad input.
pub fn compare_from_env() -> Option<glib::ExitCode> {
    let spec = std::env::var("INKU_BENCH_COMPARE").ok().filter(|v| !v.trim().is_empty())?;
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    let (base, new) = match parts.as_slice() {
        [new] => (None, *new),
        [base, new] => (Some(*base), *new),
        _ => {
            eprintln!("inku bench: INKU_BENCH_COMPARE takes `new` or `base,new` (directories or results.tsv files)");
            return Some(glib::ExitCode::from(2));
        }
    };
    let load = |p: &str| stats::Side::load(std::path::Path::new(p));
    let (base, new) = match (base.map(load).transpose(), load(new)) {
        (Ok(b), Ok(n)) => (b, n),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("inku bench: {e}");
            return Some(glib::ExitCode::from(2));
        }
    };
    let out_dir = if new.path.is_dir() { new.path.clone() } else { new.path.parent().map_or_else(|| ".".into(), |p| p.to_path_buf()) };
    let max_lines = std::env::var("INKU_BENCH_COMPARE_LINES").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let lines = stats::compare(base.as_ref(), &new);
    let (mut short, full) = stats::report(base.as_ref(), &new, &lines, max_lines);
    if let Some(b) = &base {
        short.push_str(&stats::compare_shots(b, &new, &out_dir.join("diff"), &load_png, &save_png));
    }
    let tsv = out_dir.join("compare.tsv");
    match std::fs::write(&tsv, full) {
        Ok(()) => {
            let _ = writeln!(short, "all metrics: {}", tsv.display());
        }
        Err(e) => eprintln!("inku bench: could not write {}: {e}", tsv.display()),
    }
    print!("{short}");
    let bad = lines.iter().any(|l| matches!(l.verdict, stats::Verdict::Fail | stats::Verdict::Worse)) || short.contains(" DIFFER ");
    Some(if bad { glib::ExitCode::FAILURE } else { glib::ExitCode::SUCCESS })
}

pub(super) fn load_png(path: &std::path::Path) -> Result<stats::Shot, String> {
    let tex = gdk::Texture::from_filename(path).map_err(|e| e.to_string())?;
    let (w, h) = (tex.width() as usize, tex.height() as usize);
    let mut dl = gdk::TextureDownloader::new(&tex);
    dl.set_format(gdk::MemoryFormat::R8g8b8a8);
    let (bytes, stride) = dl.download_bytes();
    let mut rgba = Vec::with_capacity(w * h * 4);
    for row in bytes.chunks(stride).take(h) {
        rgba.extend_from_slice(&row[..w * 4]);
    }
    Ok(stats::Shot { w, h, rgba })
}

pub(super) fn save_png(path: &std::path::Path, shot: &stats::Shot) -> Result<(), String> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let bytes = glib::Bytes::from(&shot.rgba);
    let tex = gdk::MemoryTexture::new(shot.w as i32, shot.h as i32, gdk::MemoryFormat::R8g8b8a8, &bytes, shot.w * 4);
    tex.save_to_png(path).map_err(|e| e.to_string())
}

/// Render the canvas widget exactly as it is on screen (with the window's own renderer) and
/// save it as a PNG.
pub(super) fn screenshot(canvas: &InkCanvas, path: &std::path::Path) -> Result<(), String> {
    let texture = canvas_texture(canvas)?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    texture.save_to_png(path).map_err(|e| e.to_string())
}

/// The canvas as it draws now, rendered into a texture.
pub(super) fn canvas_texture(canvas: &InkCanvas) -> Result<gdk::Texture, String> {
    let (w, h) = (canvas.width() as f64, canvas.height() as f64);
    let paintable = gtk::WidgetPaintable::new(Some(canvas));
    let snapshot = gtk::Snapshot::new();
    paintable.snapshot(&snapshot, w, h);
    let node = snapshot.to_node().ok_or("the canvas drew nothing")?;
    let renderer = canvas.native().and_then(|n| n.renderer()).ok_or("no renderer")?;
    Ok(renderer.render_texture(&node, Some(&gtk::graphene::Rect::new(0.0, 0.0, w as f32, h as f32))))
}

/// The canvas as it draws now, mid-run: RGBA bytes.
pub(super) fn canvas_pixels(canvas: &InkCanvas) -> Result<Vec<u8>, String> {
    let (w, h) = (canvas.width() as f32, canvas.height() as f32);
    let node = canvas.bench_node().ok_or("the canvas drew nothing")?;
    let renderer = canvas.native().and_then(|n| n.renderer()).ok_or("no renderer")?;
    let texture = renderer.render_texture(&node, Some(&gtk::graphene::Rect::new(0.0, 0.0, w, h)));
    let mut d = gdk::TextureDownloader::new(&texture);
    d.set_format(gdk::MemoryFormat::R8g8b8a8);
    let (bytes, stride) = d.download_bytes();
    let w = texture.width() as usize * 4;
    Ok(bytes.chunks(stride).flat_map(|row| &row[..w]).copied().collect())
}

/// Capture the whole current monitor as the compositor shows it (popups included) with KDE's
/// `spectacle`, in the background; returns where the picture will be.
pub(super) fn screen_shot(name: &str) -> Result<std::path::PathBuf, String> {
    let dir = shots_dir().unwrap_or_else(|| glib::user_cache_dir().join("inku").join("shots"));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let path = dir.join(format!("{name}.png"));
    std::process::Command::new("spectacle")
        .args(["-b", "-n", "-m", "-o"])
        .arg(&path)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map_err(|e| format!("spectacle: {e}"))?;
    Ok(path)
}

impl Run {
    /// With repeats: each scenario's median and range, so one noisy run cannot mislead.
    pub(super) fn summarise(&mut self) {
        let mut names: Vec<&str> = self.results.iter().map(|r| r.0).collect();
        names.dedup();
        let mut seen = std::collections::HashSet::new();
        names.retain(|n| seen.insert(*n));
        if self.results.len() <= names.len() {
            return;
        }
        let _ = writeln!(self.report, "\nsummary: median over repeats [min .. max]");
        let _ = writeln!(self.report, "  {:<16} {:>22} {:>22} {:>22} {:>22}", "scenario", "fps", "% on time", "p99 frame ms", "p99 frame CPU ms");
        for name in names {
            let runs: Vec<_> = self.results.iter().filter(|r| r.0 == name).collect();
            let column = |f: &dyn Fn(&RunResult) -> f32| {
                let mut v: Vec<f32> = runs.iter().map(|r| f(r)).collect();
                v.sort_by(|a, b| a.total_cmp(b));
                // (An even count averages the middle two: never the better of two runs.)
                let n = v.len();
                let median = if n.is_multiple_of(2) { (v[n / 2 - 1] + v[n / 2]) * 0.5 } else { v[n / 2] };
                format!("{median:7.1} [{:6.1} ..{:6.1}]", v[0], v[n - 1])
            };
            let _ = writeln!(
                self.report,
                "  {name:<16} {} {} {} {}",
                column(&|r| r.1),
                column(&|r| r.2),
                column(&|r| r.3),
                column(&|r| r.4)
            );
        }
    }

    pub(super) fn finish_scenario(&mut self, canvas: &InkCanvas, clock: &gdk::FrameClock) {
        let Some(sc) = self.scenario() else { return };
        if self.pen_down {
            let us = canvas.bench_release();
            self.samples.release_ms.push(us as f32 / 1000.0);
            self.pen_down = false;
        }
        if matches!(sc.action, Action::Transform(_)) {
            canvas.cancel_transform();
        }
        self.effect_job = None;
        self.effect_ready = None;
        self.effect_input = None;
        self.effect_next_at = None;
        if let Some((id, _)) = self.effect.take() {
            canvas.effect_finish(id, false);
        }
        // (As the effect bar's teardown does.)
        inku_fx::gpu_fx::release_staging();
        inku_fx::clear_pool();
        // Presentation feedback: intervals between consecutive presented frames.
        let mut last_presented: Option<i64> = None;
        for &counter in &self.samples.counters {
            let Some(timings) = clock.timings(counter) else {
                last_presented = None;
                continue;
            };
            let presented = timings.presentation_time();
            if !timings.is_complete() || presented == 0 {
                last_presented = None;
                continue;
            }
            if let Some(prev) = last_presented {
                self.samples.presented_ms.push((presented - prev) as f32 / 1000.0);
            }
            last_presented = Some(presented);
        }
        // When inku paces the frames, GTK's timings have few presentations: ours has them all.
        if crate::app::pacing::free() {
            let from = self.started.unwrap_or(0) + (WARMUP_S * 1e6) as i64;
            let shown: Vec<(i64, u64)> = crate::app::pacing::take_presentations(&self.window).into_iter().filter(|&(at, _)| at >= from).collect();
            self.samples.presented_ms = shown.windows(2).map(|w| (w[1].0 - w[0].0) as f32 / 1000.0).collect();
            if let (Some(first), Some(last)) = (shown.first(), shown.last())
                && last.0 > first.0
            {
                self.samples.shown_fps = Some((shown.len() - 1) as f32 * 1e6 / (last.0 - first.0) as f32);
            }
            self.samples.discarded = crate::app::pacing::take_discarded(&self.window);
        }

        let run = {
            let n = self.runs_done.entry(sc.name).or_insert(0);
            *n += 1;
            *n
        };
        if sc.is_shot() {
            if let Some(dir) = shots_dir() {
                let path = dir.join(format!("{}.png", sc.name));
                match screenshot(canvas, &path) {
                    Ok(()) => {
                        // Beside it: the canvas's corners on screen, so a comparison can leave out
                        // the living background (it moves on its own, differently every run).
                        let corners = canvas.bench_canvas_corners();
                        let text: String = corners.iter().map(|(x, y)| format!("{x:.2} {y:.2}\n")).collect();
                        let _ = std::fs::write(path.with_extension("canvas"), text);
                        let _ = writeln!(self.report, "\n[{}] screenshot saved to {}", sc.name, path.display());
                        let _ = writeln!(self.brief, "{:<26} screenshot {}", sc.name, path.display());
                        self.res.add(sc.name, run, "failed", 0.0);
                    }
                    Err(e) => {
                        let _ = writeln!(self.report, "\n[{}] screenshot failed: {e}", sc.name);
                        self.fail(sc.name, run, &format!("screenshot failed: {e}"));
                    }
                }
            }
            return;
        }
        let s = &self.samples;
        let hz = if self.burst { UNCAPPED_HZ } else { self.refresh_hz };
        let refresh_ms = 1000.0 / hz as f32;
        let frames = s.frame_ms.len().max(1) as f32;
        // (Uncapped: frame_ms is each frame's work, and "on time" is the share that fits in one
        // display refresh.)
        let on_time_limit = if self.burst { refresh_ms } else { refresh_ms * 1.5 };
        let on_time = s.frame_ms.iter().filter(|&&f| f < on_time_limit).count() as f32 / frames * 100.0;
        let missed = s.frame_ms.iter().filter(|&&f| f > refresh_ms * 2.0 + 0.5).count();
        let total_s = s.frame_ms.iter().sum::<f32>() / 1000.0;
        let fps = if total_s > 0.0 { s.frame_ms.len() as f32 / total_s } else { 0.0 };
        let after = inku_diag::perf::totals();
        let before = self.totals_before;
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
        let holes = (after.hole_frames - before.hole_frames, after.hole_tiles - before.hole_tiles, after.cpu_pictures - before.cpu_pictures);
        let _ = writeln!(
            self.report,
            "\n[{}] {}x{} px, {} layers, zoom {:.2}x fit, {:?}{}",
            sc.name,
            canvas.canvas_size().0,
            canvas.canvas_size().1,
            sc.layers,
            sc.zoom_rel,
            ActionName(sc.action),
            self.image.as_ref().map_or(String::new(), |i| format!(", picture {i}"))
        );
        if self.burst {
            let _ = writeln!(
                self.report,
                "  fps {fps:6.1} UNCAPPED (offscreen: script + canvas render, never presented)   fits {hz:.0} Hz {on_time:5.1}%   over 2 refreshes {missed}   warm-up worst {:.1} ms",
                s.warmup_worst_ms
            );
        } else {
            let _ = writeln!(
                self.report,
                "  fps {fps:6.1} / {:.0} Hz{}   on time {on_time:5.1}%   missed vblank {missed}   warm-up worst {:.1} ms",
                self.refresh_hz,
                if self.paced { " PACED (offscreen at a fixed rate: script + canvas render, never presented)" } else { "" },
                s.warmup_worst_ms
            );
        }
        let p99 = |v: &[f32]| stats::dist(v).map_or(0.0, |d| d.p99);
        self.results.push((sc.name, fps, on_time, p99(&s.frame_ms), p99(&s.cpu_ms)));
        if self.burst {
            self.report.push_str(&describe("frame work", &s.frame_ms));
            self.report.push_str(&describe("  script step", &s.before_ms));
            self.report.push_str(&describe("  canvas render", &s.snapshot_ms));
        } else {
            self.report.push_str(&describe("frame interval", &s.frame_ms));
            self.report.push_str(&describe("presented", &s.presented_ms));
            if let Some(shown) = s.shown_fps {
                let _ = writeln!(self.report, "  shown            {shown:6.1} fps (refreshes with a new frame); {} frames replaced before shown", s.discarded);
            }
            self.report.push_str(&describe("frame CPU", &s.cpu_ms));
            self.report.push_str(&describe("  before canvas", &s.before_ms));
            self.report.push_str(&describe("  canvas snapshot", &s.snapshot_ms));
            self.report.push_str(&describe("  after (GSK)", &s.after_ms));
        }
        self.report.push_str(&describe("input event", &s.input_ms));
        self.report.push_str(&describe("stroke release", &s.release_ms));
        if !s.effect_ms.is_empty() {
            self.report.push_str(&describe("effect compute", &s.effect_ms));
        }
        // The worst frames, when they fell and what took the time: hitches have a place.
        let mut worst: Vec<FrameRec> = s.frames.clone();
        worst.sort_by(|a, b| b.frame.total_cmp(&a.frame));
        worst.truncate(5);
        // (In the text only the frames that were late; results.tsv keeps all five.)
        let late: Vec<FrameRec> = worst.iter().copied().filter(|f| f.frame >= on_time_limit).collect();
        if late.is_empty() && !worst.is_empty() {
            let _ = writeln!(self.report, "  worst frames: none late (all under {on_time_limit:.2} ms)");
        }
        if !late.is_empty() {
            let part = |label: &str, v: f32| if v.is_finite() && v >= 0.05 { format!(" {label} {v:.1}") } else { String::new() };
            let list: Vec<String> = late
                .iter()
                .map(|f| {
                    let parts = if self.burst {
                        format!("{}{}{}", part("script", f.before), part("render", f.canvas), part("input", f.input))
                    } else {
                        format!("{}{}{}{}{}", part("cpu", f.cpu), part("before", f.before), part("canvas", f.canvas), part("after", f.after), part("input", f.input))
                    };
                    format!("{:.1} ms @{:.2}s ({})", f.frame, f.t, parts.trim())
                })
                .collect();
            let _ = writeln!(self.report, "  worst frames: {}", list.join("; "));
        }
        let gpu_exec_ms = (after.gpu_exec_total_ns - before.gpu_exec_total_ns) as f64 / 1e6;
        let gpu_exec_n = after.gpu_exec_count - before.gpu_exec_count;
        let _ = writeln!(
            self.report,
            "  holes: {} frames had visible tiles with nothing to show ({} tiles); {} frames fell back to the CPU picture\n  GPU strokes verified: {} resident tiles, {} pixels differ from the document; frames verified: {} tiles, {} wrong\n  gpu: {} submits, wait {:.1} ms, exec {:.1} ms over {} timed submits, readback {:.1} MB, tile uploads {} ({:.1} MB); mips {} tiles ({} on the CPU) in {:.1} ms; textures {} ({:.1} MB); canvas composites {} (wait avg {:.2} ms)",
            holes.0,
            holes.1,
            holes.2,
            after.verified_tiles - before.verified_tiles,
            after.verify_mismatches - before.verify_mismatches,
            after.frame_tiles_verified - before.frame_tiles_verified,
            after.frame_tiles_wrong - before.frame_tiles_wrong,
            after.gpu_submits - before.gpu_submits,
            (after.gpu_wait_us - before.gpu_wait_us) as f64 / 1000.0,
            gpu_exec_ms,
            gpu_exec_n,
            mb(after.gpu_readback_bytes - before.gpu_readback_bytes),
            after.gpu_tile_uploads - before.gpu_tile_uploads,
            mb(after.gpu_upload_bytes - before.gpu_upload_bytes),
            after.mip_tiles - before.mip_tiles,
            after.mip_cpu_tiles - before.mip_cpu_tiles,
            (after.mip_us - before.mip_us) as f64 / 1000.0,
            after.tex_uploads - before.tex_uploads,
            mb(after.tex_bytes - before.tex_bytes),
            after.composites - before.composites,
            (after.composite_wait_us - before.composite_wait_us) as f64 / 1000.0 / (after.composites - before.composites).max(1) as f64,
        );
        let mut resident = None;
        if crate::canvas::VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            // (A spread-out sample on big drawings: reading every tile back takes long.)
            let (tiles, differing) = canvas.bench_verify_resident(2048);
            let _ = writeln!(self.report, "  resident tiles verified: {tiles} tiles, {differing} pixels differ from the document");
            resident = Some((tiles, differing));
        }
        let (rss, vram_now) = (inku_diag::perf::rss_bytes(), inku_diag::perf::process_vram_bytes());
        let _ = writeln!(
            self.report,
            "  memory: process {}; VRAM peak {} (now {}); {}",
            rss.map_or("?".into(), inku_diag::perf::format_bytes),
            s.vram_peak.map_or("?".into(), inku_diag::perf::format_bytes),
            vram_now.map_or("?".into(), inku_diag::perf::format_bytes),
            canvas.bench_memory()
        );

        // The same as data (results.tsv), one number per row.
        let res = &mut self.res;
        let name = sc.name;
        res.add(name, run, "fps", fps as f64);
        res.add(name, run, "on_time_pct", on_time as f64);
        res.add(name, run, "missed_vblank", missed as f64);
        res.add(name, run, "warmup_worst_ms", s.warmup_worst_ms as f64);
        add_dist(res, name, run, "frame", &s.frame_ms);
        if !self.burst {
            add_dist(res, name, run, "presented", &s.presented_ms);
            if let Some(shown) = s.shown_fps {
                res.add(name, run, "shown_fps", shown as f64);
                res.add(name, run, "discarded", s.discarded as f64);
            }
            add_dist(res, name, run, "cpu", &s.cpu_ms);
            add_dist(res, name, run, "after", &s.after_ms);
        }
        add_dist(res, name, run, "before", &s.before_ms);
        add_dist(res, name, run, "canvas", &s.snapshot_ms);
        add_dist(res, name, run, "input", &s.input_ms);
        add_dist(res, name, run, "release", &s.release_ms);
        add_dist(res, name, run, "effect", &s.effect_ms);
        for (i, f) in worst.iter().enumerate() {
            res.add(name, run, &format!("worst{}_ms", i + 1), f.frame as f64);
            res.add(name, run, &format!("worst{}_at_s", i + 1), f.t as f64);
        }
        let counters: [(&str, f64); 23] = [
            ("holes_frames", holes.0 as f64),
            ("holes_tiles", holes.1 as f64),
            ("cpu_pictures", holes.2 as f64),
            ("verify_tiles", (after.verified_tiles - before.verified_tiles) as f64),
            ("verify_mismatch_px", (after.verify_mismatches - before.verify_mismatches) as f64 + resident.map_or(0.0, |r| r.1 as f64)),
            ("frame_verify_tiles", (after.frame_tiles_verified - before.frame_tiles_verified) as f64),
            ("frame_wrong_tiles", (after.frame_tiles_wrong - before.frame_tiles_wrong) as f64),
            ("gpu_submits", (after.gpu_submits - before.gpu_submits) as f64),
            ("gpu_wait_total_ms", (after.gpu_wait_us - before.gpu_wait_us) as f64 / 1000.0),
            ("gpu_exec_total_ms", gpu_exec_ms),
            ("gpu_exec_count", gpu_exec_n as f64),
            ("readback_total_mb", mb(after.gpu_readback_bytes - before.gpu_readback_bytes)),
            ("tile_uploads", (after.gpu_tile_uploads - before.gpu_tile_uploads) as f64),
            ("upload_total_mb", mb(after.gpu_upload_bytes - before.gpu_upload_bytes)),
            ("mip_tiles", (after.mip_tiles - before.mip_tiles) as f64),
            ("mip_cpu_tiles", (after.mip_cpu_tiles - before.mip_cpu_tiles) as f64),
            ("mip_total_ms", (after.mip_us - before.mip_us) as f64 / 1000.0),
            ("tex_uploads", (after.tex_uploads - before.tex_uploads) as f64),
            ("tex_total_mb", mb(after.tex_bytes - before.tex_bytes)),
            ("composites", (after.composites - before.composites) as f64),
            ("composite_wait_avg_ms", (after.composite_wait_us - before.composite_wait_us) as f64 / 1000.0 / (after.composites - before.composites).max(1) as f64),
            ("uncapped", self.burst as u8 as f64),
            ("paced", self.paced as u8 as f64),
        ];
        for (metric, v) in counters {
            res.add(name, run, metric, v);
        }
        // Every thread's CPU over the scenario (the workers' too, which the frame times miss).
        if let (Some(before), Some(now)) = (self.cpu_before, process_cpu_ms()) {
            res.add(name, run, "proc_cpu_ms", now - before);
        }
        for (metric, bytes) in [("rss_mb", rss), ("vram_peak_mb", s.vram_peak), ("vram_mb", vram_now)] {
            if let Some(b) = bytes {
                res.add(name, run, metric, mb(b));
            }
        }

        // One line for the terminal (`INKU_BENCH_BRIEF`).
        let d = |v: &[f32]| stats::dist(v);
        let ms = |x: Option<stats::Dist>, f: fn(&stats::Dist) -> f32| x.map_or("-".into(), |d| format!("{:.2}", f(&d)));
        let mut line = if self.burst {
            format!(
                "{:<26} fps {fps:7.1}  work p50 {} p99 {} ms  render p99 {} ms",
                name,
                ms(d(&s.frame_ms), |d| d.p50),
                ms(d(&s.frame_ms), |d| d.p99),
                ms(d(&s.snapshot_ms), |d| d.p99)
            )
        } else {
            format!(
                "{:<26} on time {on_time:5.1}%  fps {fps:6.1}  frame p99 {} ms  cpu p99 {} ms",
                name,
                ms(d(&s.frame_ms), |d| d.p99),
                ms(d(&s.cpu_ms), |d| d.p99)
            )
        };
        if !s.input_ms.is_empty() {
            let _ = write!(line, "  input p99 {} ms", ms(d(&s.input_ms), |d| d.p99));
        }
        if !s.effect_ms.is_empty() {
            let _ = write!(line, "  effect p50 {} ms", ms(d(&s.effect_ms), |d| d.p50));
        }
        if holes.1 > 0 {
            let _ = write!(line, "  holes {}", holes.1);
        }
        let wrong = after.frame_tiles_wrong - before.frame_tiles_wrong;
        let mismatched = after.verify_mismatches - before.verify_mismatches + resident.map_or(0, |r| r.1);
        if wrong > 0 || mismatched > 0 {
            let _ = write!(line, "  WRONG: {wrong} frame tiles, {mismatched} stroke px");
        }
        let _ = writeln!(self.brief, "{line}");

        // A capped run that gets far fewer frames than the display rate while the frames cost
        // little was held back by the compositor, not by the app: its numbers mean nothing.
        if !self.burst
            && !self.paced
            && let (Some(fr), Some(cpu)) = (d(&s.frame_ms), d(&s.cpu_ms))
            && fr.p50 > refresh_ms * 1.9
            && cpu.p50 < refresh_ms * 0.5
        {
            self.warn(format!(
                "{name}: frames came at {:.0} fps while costing {:.1} ms: the compositor held them back (window covered, minimised or on another output?)",
                1000.0 / fr.p50,
                cpu.p50
            ));
        }
        if wrong > 0 || mismatched > 0 {
            self.fail(name, run, &format!("{wrong} wrong frame tiles, {mismatched} stroke pixels differ"));
        }
        self.dump_frames(name, run);
    }

    /// `INKU_BENCH_FRAMES=1`: every frame of the scenario to `frames/<name>[-r<run>].tsv`.
    pub(super) fn dump_frames(&self, name: &str, run: u32) {
        let Some(dir) = frames_dir() else { return };
        let _ = std::fs::create_dir_all(&dir);
        let file = if run > 1 { format!("{name}-r{run}.tsv") } else { format!("{name}.tsv") };
        let mut text = String::from(if self.burst { "t_s\twork_ms\twork_ms\tscript_ms\trender_ms\t-\tinput_ms\n" } else { "t_s\tframe_ms\tcpu_ms\tbefore_ms\tcanvas_ms\tafter_ms\tinput_ms\n" });
        for f in &self.samples.frames {
            let _ = writeln!(
                text,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                stats::num(f.t as f64),
                stats::num(f.frame as f64),
                stats::num(f.cpu as f64),
                stats::num(f.before as f64),
                stats::num(f.canvas as f64),
                stats::num(f.after as f64),
                stats::num(f.input as f64)
            );
        }
        let _ = std::fs::write(dir.join(file), text);
    }

    /// Writes the report and results.tsv (returns their paths).
    pub(super) fn write_files(&self) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
        let (report, tsv) = (out_path(), tsv_path());
        for p in [&report, &tsv] {
            if let Some(dir) = p.parent() {
                std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            }
        }
        std::fs::write(&report, &self.report).map_err(|e| format!("{}: {e}", report.display()))?;
        std::fs::write(&tsv, self.res.to_tsv()).map_err(|e| format!("{}: {e}", tsv.display()))?;
        Ok((report, tsv))
    }
}
