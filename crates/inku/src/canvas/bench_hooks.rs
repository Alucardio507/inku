//! Hooks the scripted benchmark (`crate::bench`) drives the canvas through.

use super::*;

impl InkCanvas {
    /// From now on only the script moves the pointer: real pointer events are ignored (a mouse
    /// resting over the window would otherwise end every scripted stroke).
    pub fn bench_take_input(&self) {
        self.imp().scripted.set(true);
    }

    /// Uncapped benchmark: one frame of the canvas's own work, as fast as the app can go. The
    /// per-frame update its tick callback does (GPU stroke results, the view's glide, stepped by
    /// real elapsed time) and a full render of the canvas, GPU composite finished, into a
    /// snapshot that is thrown away: nothing is presented, so no display refresh limits it.
    pub fn bench_frame_offscreen(&self) {
        // (As the tick callback: a stroke's end being written is taken in once it is there,
        // never waited for.)
        let announce = {
            let mut st = self.imp().state.borrow_mut();
            st.pump_stroke();
            st.pump_finishing();
            st.pump_resize();
            let reach = (self.width() as f64).hypot(self.height() as f64);
            st.view.step(glib::monotonic_time(), reach);
            st.apply_gpu_stroke();
            std::mem::take(&mut st.announce)
        };
        if announce {
            self.notify_changed();
        }
        inku_compositor::OFFSCREEN_FRAMES.store(true, std::sync::atomic::Ordering::Relaxed);
        let snapshot = gtk::Snapshot::new();
        self.imp().snapshot(&snapshot);
        drop(snapshot.to_node());
        inku_compositor::OFFSCREEN_FRAMES.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// The canvas drawn now, as a render node (what its snapshot gives; mid-run, where the
    /// window's own frames may be offscreen).
    pub fn bench_node(&self) -> Option<gtk::gsk::RenderNode> {
        let snapshot = gtk::Snapshot::new();
        self.imp().snapshot(&snapshot);
        snapshot.to_node()
    }

    /// Zoom (relative to "fit") centred on canvas point (fx, fy), given as fractions of the canvas.
    pub fn bench_view(&self, zoom_rel: f64, fx: f64, fy: f64) {
        {
            // (The view only: a stroke's end being written is left alone, as the camera does.)
            let mut st = self.imp().state.borrow_mut();
            let (w, h) = (self.width(), self.height());
            if w <= 0 || h <= 0 {
                return;
            }
            let fit = st.exact_fit(w, h);
            let z = (fit * zoom_rel).clamp(st.view.min_zoom, MAX_ZOOM);
            st.view.settle();
            st.view.zoom = z;
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            st.view.pin(cw * fx, ch * fy, w as f64 * 0.5, h as f64 * 0.5);
            st.framing.fitted = false;
            st.framing.ready = true;
            st.framing.size = (w, h);
        }
        self.queue_draw();
    }

    /// Verification: resident full-resolution tiles against the document (see
    /// `TileTextureCache::gpu_verify_resident`). (tiles compared, pixels that differ).
    pub fn bench_verify_resident(&self, limit: usize) -> (u64, u64) {
        let mut st = self.state();
        let State { doc, scene, .. } = &mut *st;
        scene.tiles.gpu_verify_resident(doc, limit)
    }

    /// One step back (or forth again) in the history. False: there is none left.
    pub fn bench_history(&self, redo: bool) -> bool {
        let mut st = self.state();
        let did = if redo { st.doc.redo() } else { st.doc.undo() };
        st.after_canvas_resize();
        drop(st);
        self.queue_draw();
        did
    }

    /// The steps the drawing can undo and redo, and whether some are still being packed.
    pub fn bench_steps(&self) -> ((usize, usize), bool) {
        let st = self.state_ref();
        (st.doc.history_steps(), st.doc.is_packing())
    }

    /// The zoom that fits the canvas in the window (what `bench_view`'s zoom is relative to).
    pub fn bench_fit(&self) -> f64 {
        let st = self.state_ref();
        st.exact_fit(self.width(), self.height())
    }

    /// The canvas's four corners on screen (widget pixels): where a screenshot shows the drawing
    /// (the living background around it moves on its own and differs from run to run).
    pub fn bench_canvas_corners(&self) -> [(f64, f64); 4] {
        let st = self.state_ref();
        let (w, h) = (st.doc.width() as f64, st.doc.height() as f64);
        [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)].map(|(x, y)| st.view.to_screen(x, y))
    }

    /// Paint every layer edge to edge with a flat colour (one undo step each), so every tile of
    /// the drawing exists: its size in video memory is then known exactly.
    pub fn bench_fill_layers(&self) {
        {
            let mut st = self.state();
            let (w, h) = (st.doc.width(), st.doc.height());
            let active = st.doc.active_index();
            for layer in 0..st.doc.layer_count() {
                st.doc.select_layer(layer);
                let shade = 40 + (layer as u32 * 37) % 160;
                let colour = u32::from_ne_bytes([shade as u8, (255 - shade) as u8, 128, 255]);
                st.doc.begin_stroke();
                st.doc.fill_rect(inku_core::raster::IRect { x0: 0, y0: 0, x1: w, y1: h }, colour);
                st.doc.end_stroke();
            }
            st.doc.select_layer(active);
        }
        self.queue_draw();
    }

    /// Every layer painted edge to edge with a picture that differs from pixel to pixel (soft
    /// waves and fine stripes, see-through above the bottom layer): no tile is one colour, so
    /// every zoomed-out picture is real work, as in a painted drawing.
    pub fn bench_texture_layers(&self) {
        {
            let mut st = self.state();
            let (w, h) = (st.doc.width(), st.doc.height());
            let active = st.doc.active_index();
            for layer in 0..st.doc.layer_count() {
                st.doc.select_layer(layer);
                st.doc.begin_stroke();
                let band = 256;
                let mut px = vec![0u32; (w * band) as usize];
                for y0 in (0..h).step_by(band as usize) {
                    let rows = band.min(h - y0);
                    let k = layer as f32 * 1.7;
                    let mut lines: Vec<(usize, &mut [u32])> = px[..(w * rows) as usize].chunks_mut(w as usize).enumerate().collect();
                    inku_core::compute::par_each(&mut lines, |(row, line)| for (x, p) in line.iter_mut().enumerate() {
                        let (x, y) = (x as f32, (y0 + *row as i32) as f32);
                        let a = if layer == 0 { 255.0 } else { 90.0 + 80.0 * ((x * 0.0021 + k).sin() * (y * 0.0017).cos()) };
                        let r = 128.0 + 100.0 * (x * 0.013 + y * 0.004 + k).sin();
                        let g = 128.0 + 100.0 * (y * 0.011 - x * 0.003 + k).cos();
                        let b = 128.0 + 90.0 * ((x + y) * 0.21).sin();
                        let a = a.clamp(0.0, 255.0);
                        let m = |c: f32| (c.clamp(0.0, 255.0) * a / 255.0) as u8;
                        *p = u32::from_ne_bytes([m(r), m(g), m(b), a as u8]);
                    });
                    for (row, y) in px[..(w * rows) as usize].chunks_exact(w as usize).zip(y0..) {
                        st.doc.write_row(y, 0, row);
                    }
                }
                st.doc.end_stroke();
            }
            st.doc.select_layer(active);
        }
        self.queue_draw();
    }

    /// Select a big wobbly lasso round the middle of the canvas (2000 points), as one undo step.
    pub fn bench_select_blob(&self) {
        {
            let mut st = self.state();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            let (w, h) = (st.doc.width() as f32, st.doc.height() as f32);
            let n = 2000;
            let pts: Vec<(f32, f32)> = (0..n)
                .map(|i| {
                    let a = i as f32 / n as f32 * std::f32::consts::TAU;
                    let r = 0.28 + 0.05 * (5.0 * a).sin() + 0.02 * (23.0 * a).cos();
                    (w * (0.5 + r * a.cos()), h * (0.5 + r * a.sin()))
                })
                .collect();
            st.doc.add_lasso(&pts);
        }
        self.queue_draw();
    }

    /// Zoomed-out pictures smoothed (Lanczos3 mips, the default) or hard (centre sample).
    pub fn bench_filter(&self, smooth: bool) {
        self.state().scene.filter = if smooth { FilterMode::Smooth } else { FilterMode::Nearest };
        self.queue_draw();
    }

    /// A wheel zoom of `notches` around screen point (x, y), gliding like the real wheel.
    pub fn bench_wheel(&self, notches: f64, x: f64, y: f64) {
        self.zoom(notches, Some((x, y)));
    }

    /// Drag the view by (dx, dy) screen pixels (a pan: any glide settles first).
    pub fn bench_pan_by(&self, dx: f64, dy: f64) {
        {
            let mut st = self.state();
            st.view.settle();
            let (ox, oy) = (st.view.ox + dx, st.view.oy + dy);
            st.view.set_offset(ox, oy);
            st.framing.fitted = false;
        }
        self.queue_draw();
    }

    /// Turn and mirror the view (call before `bench_view`, which centres it). The pointer leaves
    /// the canvas so no brush cursor is drawn.
    pub fn bench_orient(&self, angle: f64, flip_x: bool, flip_y: bool) {
        {
            let mut st = self.state();
            st.view.set_angle(angle);
            st.view.flip_x = flip_x;
            st.view.flip_y = flip_y;
            st.inside = false;
        }
        self.queue_draw();
    }

    /// The pointer hovers at widget point (x, y) (the brush cursor follows it).
    pub fn bench_hover(&self, x: f64, y: f64) {
        {
            let mut st = self.state();
            st.pointer = (x, y);
            st.inside = true;
        }
        self.queue_draw();
    }

    /// Select a drawing tool and its size in canvas pixels.
    pub fn bench_tool(&self, tool: Tool, size_px: f64) {
        {
            let mut st = self.state();
            st.tool = tool;
            st.selecting = false;
            st.picking = false;
            let base = tool.style().default_width;
            st.set_scale(tool, size_px / base.max(1e-6));
        }
        self.queue_draw();
    }

    /// What the Blend tool does in a benchmark (not saved).
    pub fn bench_blend_kind(&self, kind: inku_brush::preset::SmudgeKind) {
        self.state().settings[Tool::Blend.index()].brush.wet.kind = kind;
    }

    /// Change `tool`'s brush preset for a benchmark (not saved). Returns the one it replaced.
    pub fn bench_preset(&self, tool: Tool, f: impl FnOnce(&mut inku_brush::preset::BrushPreset)) -> inku_brush::preset::BrushPreset {
        let brush = &mut self.state().settings[tool.index()].brush;
        let before = *brush;
        f(brush);
        before
    }

    /// Pen down at widget point (x, y).
    pub fn bench_press(&self, x: f64, y: f64, pressure: f64) {
        self.state().press(1, x, y, Some(pressure), Axes::default(), false);
        self.queue_draw();
    }

    /// One pointer event carrying `samples` (oldest first). Returns the microseconds it took.
    pub fn bench_motion(&self, samples: &[(f64, f64, Option<f64>)]) -> u64 {
        let samples: Vec<Sample> = samples.iter().map(|&(x, y, p)| (x, y, p, Axes::default())).collect();
        let started = std::time::Instant::now();
        self.state().motion(&samples);
        let us = started.elapsed().as_micros() as u64;
        inku_diag::perf::input_event(us);
        self.queue_draw();
        us
    }

    /// Pen up. Returns the microseconds the release (final readback + history step) took.
    pub fn bench_release(&self) -> u64 {
        let started = std::time::Instant::now();
        let committed = self.state().release(1);
        let us = started.elapsed().as_micros() as u64;
        self.queue_draw();
        if committed {
            self.notify_changed();
        }
        us
    }

    /// One-line summary of document and cache memory, for the benchmark report.
    pub fn bench_memory(&self) -> String {
        let st = self.state_ref();
        format!("{}; {}", st.doc.memory_split(), st.scene.tiles.memory_split())
    }
}
