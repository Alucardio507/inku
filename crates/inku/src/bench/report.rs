//! Results: finishing a scenario (its numbers, checks and screenshots), the report and
//! `results.tsv`, and comparing two runs.

use super::*;

/// `INKU_BENCH_COMPARE=[base,]new`: compare results and quit, without opening a window
/// (`inku_bench_stats::run`, with the screenshots too).
pub fn compare_from_env() -> Option<glib::ExitCode> {
    let spec = std::env::var("INKU_BENCH_COMPARE").ok().filter(|v| !v.trim().is_empty())?;
    let sides: Vec<&str> = spec.split(',').map(str::trim).collect();
    Some(glib::ExitCode::from(stats::run(&sides, Some((&load_png, &save_png)))))
}

pub(super) fn load_png(path: &std::path::Path) -> Result<stats::Shot, String> {
    Ok(pixels(&gdk::Texture::from_filename(path).map_err(|e| e.to_string())?))
}

/// The texture's pixels, RGBA bytes.
fn pixels(texture: &gdk::Texture) -> stats::Shot {
    let (w, h) = (texture.width() as usize, texture.height() as usize);
    let mut download = gdk::TextureDownloader::new(texture);
    download.set_format(gdk::MemoryFormat::R8g8b8a8);
    let (bytes, stride) = download.download_bytes();
    stats::Shot { w, h, rgba: bytes.chunks(stride).take(h).flat_map(|row| &row[..w * 4]).copied().collect() }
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
    Ok(pixels(&texture).rgba)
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
        self.effect_next_at = None;
        if std::mem::take(&mut self.effect) {
            canvas.effect_finish(false);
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
        if inku_ui::pacing::free() {
            let from = self.started.unwrap_or(0) + (WARMUP_S * 1e6) as i64;
            let shown: Vec<(i64, u64)> = inku_ui::pacing::take_presentations(&self.window).into_iter().filter(|&(at, _)| at >= from).collect();
            self.samples.presented_ms = shown.windows(2).map(|w| (w[1].0 - w[0].0) as f32 / 1000.0).collect();
            if let (Some(first), Some(last)) = (shown.first(), shown.last())
                && last.0 > first.0
            {
                self.samples.shown_fps = Some((shown.len() - 1) as f32 * 1e6 / (last.0 - first.0) as f32);
            }
            self.samples.discarded = inku_ui::pacing::take_discarded(&self.window);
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
        let mut did = inku_diag::perf::totals().since(self.totals_before);
        let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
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
        // The worst frames, when they fell and what took the time: hitches have a place.
        let mut worst: Vec<&FrameRec> = s.frames.iter().collect();
        worst.sort_by(|a, b| b.cpu.total_cmp(&a.cpu));
        worst.truncate(5);
        let mut went = String::new();
        for f in &worst {
            let _ = writeln!(went, "  worst {:.1} ms at {:.2} s: {}", f.cpu, f.t, f.parts.of(f.cpu));
        }
        let mut whole = Parts::default();
        s.frames.iter().flat_map(|f| f.parts.iter()).for_each(|(name, time)| whole.add(name, time));
        let per_frame = whole.over(s.frames.len());
        let work = s.cpu_ms.iter().sum::<f32>() / frames;
        let _ = writeln!(went, "  mean {work:.2} ms: {}", per_frame.of(work));
        if crate::canvas::VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            // (A spread-out sample on big drawings: reading every tile back takes long.)
            let (tiles, differing) = canvas.bench_verify_resident(2048);
            did.verified_tiles += tiles;
            did.verify_mismatches += differing;
        }
        let (rss, vram_now) = (inku_diag::perf::rss_bytes(), inku_diag::perf::process_vram_bytes());
        let _ = writeln!(
            self.report,
            "  memory: process {} (heap {}); VRAM peak {} (now {}); {}",
            rss.map_or("?".into(), inku_diag::perf::format_bytes),
            inku_diag::perf::heap_bytes().map_or("?".into(), |(used, free)| format!("{} in use, {} free", inku_diag::perf::format_bytes(used), inku_diag::perf::format_bytes(free))),
            s.vram_peak.map_or("?".into(), inku_diag::perf::format_bytes),
            vram_now.map_or("?".into(), inku_diag::perf::format_bytes),
            canvas.bench_memory()
        );

        self.report.push_str(&went);

        let res = &mut self.res;
        let name = sc.name;
        for (part, ms) in per_frame.longest() {
            res.add(name, run, &format!("part:{part}"), ms as f64);
        }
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
        let counters: [(&str, f64); 22] = [
            ("holes_frames", did.hole_frames as f64),
            ("holes_tiles", did.hole_tiles as f64),
            ("cpu_pictures", did.cpu_pictures as f64),
            ("verify_tiles", did.verified_tiles as f64),
            ("verify_mismatch_px", did.verify_mismatches as f64),
            ("frame_verify_tiles", did.frame_tiles_verified as f64),
            ("frame_wrong_tiles", did.frame_tiles_wrong as f64),
            ("gpu_submits", did.gpu_submits as f64),
            ("gpu_wait_total_ms", did.gpu_wait_us as f64 / 1000.0),
            ("gpu_exec_total_ms", did.gpu_exec_total_ns as f64 / 1e6),
            ("gpu_exec_count", did.gpu_exec_count as f64),
            ("readback_total_mb", mb(did.gpu_readback_bytes)),
            ("tile_uploads", did.gpu_tile_uploads as f64),
            ("upload_total_mb", mb(did.gpu_upload_bytes)),
            ("mip_tiles", did.mip_tiles as f64),
            ("mip_total_ms", did.mip_us as f64 / 1000.0),
            ("tex_uploads", did.tex_uploads as f64),
            ("tex_total_mb", mb(did.tex_bytes)),
            ("composites", did.composites as f64),
            ("composite_wait_avg_ms", did.composite_wait_us as f64 / 1000.0 / did.composites.max(1) as f64),
            ("uncapped", self.burst as u8 as f64),
            ("paced", self.paced as u8 as f64),
        ];
        for (metric, v) in counters {
            res.add(name, run, metric, v);
        }
        // Every thread's CPU over the scenario (the workers' too, which the frame times miss), without
        // the checks that follow it.
        if let (Some(before), Some(now)) = (self.cpu_before, process_cpu_ms()) {
            res.add(name, run, "proc_cpu_ms", now - before);
        }
        let monkey = matches!(sc.action, Action::Monkey(_)).then(|| self.monkey.finish(canvas));
        // (Uncapped only: paced, how much is done depends on how fast it is.)
        if let Some((.., work)) = monkey && self.burst {
            res.add(name, run, inku_bench_stats::WORK, work);
        }
        for (metric, bytes) in [("rss_mb", rss), ("vram_peak_mb", s.vram_peak), ("vram_mb", vram_now)] {
            if let Some(b) = bytes {
                res.add(name, run, metric, mb(b));
            }
        }

        self.report.push_str(&self.res.text(name, run));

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
        if did.hole_tiles > 0 {
            let _ = write!(line, "  holes {}", did.hole_tiles);
        }
        let (wrong, mismatched) = (did.frame_tiles_wrong, did.verify_mismatches);
        if wrong > 0 || mismatched > 0 {
            let _ = write!(line, "  WRONG: {wrong} frame tiles, {mismatched} stroke px");
        }
        let _ = writeln!(self.brief, "{line}");
        // (The worst one and the mean: the rest is in the report.)
        went.lines().take(1).chain(went.lines().last()).for_each(|l| _ = writeln!(self.brief, "{l}"));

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
        if let Some((said, fault, _)) = monkey {
            self.report.push_str(&said);
            self.brief.push_str(&said);
            if let Some(fault) = fault {
                self.fail(name, run, &fault);
            }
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
