//! Pointer input: press, motion and release of pen, mouse and middle-button pan, and the
//! stroke they feed.

use super::*;

/// One input sample in widget coordinates; pressure None = no pressure info (mouse).
pub(super) type Sample = (f64, f64, Option<f64>, Axes);

/// What a sample says besides position and pressure: the pen's tilt and barrel rotation (GDK's
/// axes, in degrees as Wayland's tablet protocol reports them; `None` when the device has none)
/// and when it was taken (the event time, ms).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Axes {
    pub(super) tilt: Option<(f64, f64)>,
    pub(super) twist: Option<f64>,
    pub(super) time: Option<f64>,
}

/// A canvas-space pen sample for the stroke.
pub(super) fn pen_sample(x: f64, y: f64, pressure: f64, a: Axes) -> inku_brush::path::PenSample {
    inku_brush::path::PenSample { x, y, pressure, tilt: a.tilt, twist: a.twist, time: a.time }
}

/// Where an event comes from: a mouse-like pointer, or one end of one pen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub(super) pen: bool,
    pub(super) serial: u64,
    pub(super) eraser: bool,
}

/// A stroke's end being written on another thread (`State::release`): the layer's tiles with
/// its last readbacks and its undo step, to be put back (`inku_doc::Doc::put_writes`).
pub(super) struct Finishing {
    pub(super) rx: std::sync::mpsc::Receiver<inku_doc::TileWrites>,
}

/// A layer's tiles a stroke writes into on `writes_thread` (taken out when it ends).
pub(super) type SharedWrites = std::sync::Arc<std::sync::Mutex<Option<inku_doc::TileWrites>>>;

/// Run `job` on the one thread that writes strokes' results. (One thread kept for the app's life,
/// not one per stroke: each new thread got its own allocator arena, which kept ~80 MB more.)
/// Without it (it could not start) the job runs here.
fn writes_thread(job: Box<dyn FnOnce() + Send>) {
    type Job = Box<dyn FnOnce() + Send>;
    static THREAD: std::sync::OnceLock<Option<std::sync::Mutex<std::sync::mpsc::Sender<Job>>>> = std::sync::OnceLock::new();
    let sender = THREAD.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Job>();
        let started = std::thread::Builder::new().name("inku-pen-up".into()).spawn(move || {
            for job in rx {
                job();
            }
        });
        match started {
            Ok(_) => Some(std::sync::Mutex::new(tx)),
            Err(e) => {
                inku_diag::log::warn(format!("no thread for strokes' ends ({e}): written at pen-up"));
                None
            }
        }
    });
    match sender.as_ref().and_then(|s| s.lock().ok()) {
        Some(tx) => {
            if let Err(std::sync::mpsc::SendError(job)) = tx.send(job) {
                job();
            }
        }
        None => job(),
    }
}

/// Whether a stroke's results are written off the UI thread (`INKU_ASYNC_WRITES=0`: here, waiting).
fn writes_elsewhere() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !matches!(std::env::var("INKU_ASYNC_WRITES").as_deref(), Ok("0") | Ok("off") | Ok("false")))
}

impl State {
    /// The brush changed size mid-stroke: the stroke takes the new style and shows it where
    /// the pointer is now, without waiting for the next movement.
    pub(super) fn restyle_stroke(&mut self, tool: Tool) {
        let style = self.style(tool);
        let State { doc, stroke, .. } = self;
        if let Some(s) = stroke.as_mut() {
            s.set_style(style);
            s.restamp(doc);
        }
        self.apply_gpu_stroke();
    }

    /// Hand the GPU brush results of the running stroke to the canvas's resident tiles (stage 2 of
    /// the GPU document: they show this frame; the readback still writes them into the document).
    pub(super) fn apply_gpu_stroke(&mut self) {
        // (The canvas's filter, not the one of the cache's last pass: a stroke begun right after
        // the filter changed must key its tiles as the next pass will look for them.)
        let smooth = self.filter == FilterMode::Smooth;
        let State { doc, stroke, tile_cache, .. } = self;
        let Some(s) = stroke.as_mut() else { return };
        let outputs = s.take_gpu_outputs();
        if !outputs.is_empty() {
            let layer = doc.active_index();
            tile_cache.gpu_apply_brush(doc, layer, outputs, smooth);
        }
        if self.stroke_writes.is_some() && self.tile_cache.gpu_stroke_missed() {
            self.bring_writes_home();
        }
    }

    /// The running stroke's results from now on go into the document, and what was written
    /// elsewhere so far joins it (waited for): a tile the GPU canvas could not take shows
    /// only from the document.
    fn bring_writes_home(&mut self) {
        let Some(shared) = self.stroke_writes.take() else { return };
        if let Some(s) = self.stroke.as_mut() {
            s.stop_elsewhere();
        }
        let (tx, rx) = std::sync::mpsc::channel();
        writes_thread(Box::new(move || {
            let _ = tx.send(shared.lock().ok().and_then(|mut w| w.take()));
        }));
        if let Ok(Some(writes)) = rx.recv() {
            self.doc.merge_writes(writes);
        }
        inku_diag::log::note("a stroke tile did not fit the GPU canvas: the stroke is written here from now on");
    }

    /// Bring home GPU brush results that finished since the last look, without waiting for the
    /// device. True if the picture changed and needs a redraw. (Strokes read their pixels back
    /// asynchronously, so the last dabs before a pause arrive here, not in a pointer event.)
    pub(super) fn pump_stroke(&mut self) -> bool {
        let State { doc, stroke, .. } = self;
        let polled = match stroke.as_mut() {
            Some(s) if s.has_pending() => s.poll(doc),
            _ => false,
        };
        self.show_stroke_writes();
        polled
    }

    /// The tiles the running stroke wrote elsewhere since the last look go into the document
    /// (shared, no copy), so what is built from it meanwhile (zoomed-out pictures when zooming
    /// out mid-stroke, the levels ahead) has the stroke instead of the layer before it. Never
    /// waits: the writer busy means the next frame.
    fn show_stroke_writes(&mut self) {
        let Some(shared) = self.stroke_writes.as_ref() else { return };
        let Ok(mut guard) = shared.try_lock() else { return };
        if let Some(writes) = guard.as_mut() {
            self.doc.show_writes(writes);
        }
    }

    /// A stroke whose end is being written: take it in if it is there (never waits). True if it
    /// was (the picture and the history changed).
    pub(super) fn pump_finishing(&mut self) -> bool {
        let Some(f) = self.finishing.as_ref() else { return false };
        match f.rx.try_recv() {
            Ok(writes) => {
                self.finishing = None;
                self.end_finished(Some(writes));
                true
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => false,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                self.finishing = None;
                self.end_finished(None);
                true
            }
        }
    }

    /// Before anything else reads or changes the document: a stroke whose end is still being
    /// written is waited for and taken in (a few ms at most, right after the pen lifted).
    #[track_caller]
    pub(super) fn settle(&mut self) {
        self.settle_for(std::panic::Location::caller());
    }

    /// `settle`, for `by` (named in the diagnostic log when it had to wait).
    pub(super) fn settle_for(&mut self, by: &std::panic::Location) {
        let Some(f) = self.finishing.take() else { return };
        let started = std::time::Instant::now();
        let writes = f.rx.recv().ok();
        let waited = started.elapsed();
        if waited.as_micros() > 2000 && inku_diag::log::enabled() {
            inku_diag::log::note(format!("waited {} ms for a stroke's end (at {}:{})", waited.as_millis(), by.file().rsplit('/').next().unwrap_or(""), by.line()));
        }
        self.end_finished(writes);
    }

    /// The end of a stroke written elsewhere is in (or lost, None: the stroke ends with what the
    /// document has): it joins the document, and the stroke ends as `release` ends it.
    fn end_finished(&mut self, writes: Option<inku_doc::TileWrites>) {
        let committed = match writes {
            Some(writes) => self.doc.put_writes(writes),
            None => self.doc.end_stroke(),
        };
        // (After the writes, as at the end of `release`: the resident tiles and the document
        // agree again.)
        if VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            let (tiles, differing) = self.tile_cache.gpu_verify_ahead(&self.doc);
            inku_diag::perf::gpu_stroke_verified(tiles, differing);
        }
        self.tile_cache.gpu_stroke_ended(&mut self.doc);
        self.announce |= committed;
    }

    pub(super) fn press(&mut self, button: u32, x: f64, y: f64, pressure: Option<f64>, axes: Axes, eraser: bool) {
        self.settle();
        self.pointer = (x, y);
        self.inside = true;
        if self.mode != Mode::Idle {
            return;
        }
        match button {
            // Picking a colour for someone else (an effect's colour, from the wheel): the left
            // button takes it, the right one gives up. (Before the effect's own presses: picking
            // is what an effect's colour button asked for.)
            1 if self.pick_once && self.picking && !self.space => {
                self.pick_once = false;
                self.picking = false;
                self.picked_once = Some(self.rgba_at(x, y).map(|(c, _)| c));
            }
            3 if self.pick_once && self.picking => {
                self.pick_once = false;
                self.picking = false;
                self.picked_once = Some(None);
            }
            // An effect is being set up: the picture can be moved about, never drawn on.
            // An effect with a centre: the left button (pen tip) puts the centre where it
            // touches, and drags it from there.
            1 if self.effect_active && self.effect_centre.is_some() && !self.space => {
                self.mode = Mode::Centre;
                self.button = button;
                self.centre_drag(x, y);
            }
            1 | 2 if self.effect_active => self.begin_view_drag(button, x, y),
            1 if !self.space && self.transform.is_some() => self.begin_xform_drag(x, y),
            1 if self.picking && !self.space => { self.pick_at(x, y); },
            // N held: an edge or corner resizes the canvas; elsewhere a press does nothing (it is
            // a way of looking, not of drawing).
            1 if self.frame_view.held && !self.space => {
                if let Some((hx, hy)) = self.frame_hit(x, y) {
                    self.view.settle();
                    let (w, h) = (self.doc.width(), self.doc.height());
                    let born = glib::monotonic_time();
                    self.frame = Some(Frame { hx, hy, grab: self.view.to_canvas(x, y), rect: (0, 0, w, h), snapped: None, born });
                    self.mode = Mode::Frame;
                    self.button = button;
                    self.frame_drag(x, y);
                }
            }
            1 if !self.space && self.selecting => {
                self.lasso.clear();
                self.lasso.push(self.view.to_canvas(x, y));
                self.mode = Mode::Lasso;
                self.button = button;
            }
            // A hidden layer is never drawn on: the marks could not be seen.
            1 if !self.space && self.doc.active_hidden() => self.say(HIDDEN_LAYER),
            // Strokes draw on the GPU only: after it was lost they would draw nothing.
            1 if !self.space && inku_gpu::device_lost() => self.say(GPU_LOST),
            1 if !self.space => {
                let tool = if eraser { Tool::Eraser } else { self.tool };
                let style = self.style(tool);
                let p = pressure.unwrap_or_else(|| style.default_pressure());
                self.doc.ensure_layer(); // painting with no layer makes one (the dock notices)
                self.doc.begin_stroke();
                let mut s = Stroke::new(style);
                // GPU brush results also go straight into the canvas's resident tiles (shown
                // this frame, not after the readback). Not with a selection: it is applied when
                // the results are written into the document, on the CPU.
                let capture = self.tile_cache.gpu_takes_strokes() && !self.doc.selection().is_active();
                s.set_gpu_capture(capture);
                // Its results are then written into the layer's tiles on another thread as they
                // come back, not here: the document gets them all when the pen lifts. (Copying
                // them in took the UI thread up to 10 ms at a time with a large brush.)
                if capture && writes_elsewhere()
                    && let Some(writes) = self.doc.take_writes() {
                        let shared: SharedWrites = std::sync::Arc::new(std::sync::Mutex::new(Some(writes)));
                        let to = shared.clone();
                        s.write_elsewhere(Box::new(move |job| {
                            let to = to.clone();
                            writes_thread(Box::new(move || {
                                if let Ok(mut w) = to.lock()
                                    && let Some(w) = w.as_mut() {
                                        job(w);
                                    }
                            }));
                        }));
                        self.stroke_writes = Some(shared);
                    }
                if style.blend {
                    // Picking paint up from the layers around the selected one (see `PickFrom`).
                    s.set_pickup_source(inku_brush::source::PickupSource::for_stack(&self.doc, style.pick_from));
                }
                let (cx, cy) = self.view.to_canvas(x, y);
                s.add_pen(&mut self.doc, pen_sample(cx, cy, p, axes));
                self.stroke = Some(s);
                self.apply_gpu_stroke();
                self.pressure = p;
                self.mode = Mode::Draw;
                self.button = button;
            }
            // Space+left, middle button (also a pen barrel button mapped to middle click): pan,
            // or with Ctrl zoom, with Shift roll.
            1 | 2 => self.begin_view_drag(button, x, y),
            _ => {}
        }
    }

    /// A view drag (`Mode::Pan`) from (x, y): the modifiers held now say which (`ViewDrag`).
    fn begin_view_drag(&mut self, button: u32, x: f64, y: f64) {
        self.choose_view_drag(x, y);
        self.mode = Mode::Pan;
        self.button = button;
    }

    /// Ctrl or Shift went down or up: a view drag in progress switches to what they now say,
    /// from where the pointer is (zoom and roll anchor there, a move grabs the point under it).
    /// True if the drag switched (its cursor changes with it).
    pub(super) fn view_drag_keys_changed(&mut self) -> bool {
        if self.mode != Mode::Pan {
            return false;
        }
        let want = if self.ctrl { 1 } else if self.shift { 2 } else { 0 };
        let have = match self.view_drag {
            ViewDrag::Zoom { .. } => 1,
            ViewDrag::Roll { .. } => 2,
            ViewDrag::Move => 0,
        };
        if want != have {
            let (x, y) = self.pointer;
            self.choose_view_drag(x, y);
        }
        want != have
    }

    /// The view drag the modifiers held now say, starting at (x, y).
    fn choose_view_drag(&mut self, x: f64, y: f64) {
        self.view.settle(); // (a glide would fight the hand)
        self.pan_anchor = self.view.to_canvas(x, y);
        self.view_drag = if self.ctrl {
            ViewDrag::Zoom { start: (x, y), zoom: self.view.zoom }
        } else if self.shift {
            ViewDrag::Roll { start: (x, y), last: x }
        } else {
            ViewDrag::Move
        };
    }

    /// `samples` are oldest -> newest; the last one is the event's own position.
    pub(super) fn motion(&mut self, samples: &[Sample]) {
        let Some(&(x, y, _, _)) = samples.last() else { return };
        if self.mode == Mode::Resize {
            // The brush stays where the gesture began (a pen carries it along); the knob follows. (A
            // locked pointer reports its movement as relative motion instead: see `pump_resize`.)
            if self.pointer_lock.is_none() {
                self.resize_drag(x, y);
                if let Some(r) = self.resize.as_mut().filter(|r| r.ride) {
                    r.anchor = (x, y); // (a pen: the dial rides under the tip)
                    self.pointer = (x, y);
                }
            }
            return;
        }
        self.pointer = (x, y);
        self.inside = true;
        match self.mode {
            Mode::Idle | Mode::Resize => {}
            Mode::Centre => self.centre_drag(x, y),
            Mode::Frame => self.frame_drag(x, y),
            Mode::Draw => {
                let State { doc, view, stroke, pressure, .. } = self;
                if let Some(s) = stroke.as_mut() {
                    let default_p = s.style().default_pressure();
                    // One pointer event can carry many coalesced samples: collect their dabs and
                    // evaluate them together (one GPU submit, whose results arrive asynchronously).
                    s.begin_batch();
                    for &(sx, sy, p, ax) in samples {
                        let p = p.unwrap_or(default_p);
                        let (cx, cy) = view.to_canvas(sx, sy);
                        s.add_pen(doc, pen_sample(cx, cy, p, ax));
                        *pressure = p;
                    }
                    s.end_batch(doc);
                }
                self.apply_gpu_stroke();
            }
            Mode::Xform => self.xform_drag(x, y),
            Mode::Lasso => {
                // Keep a point only when it is at least 2 screen pixels from the last one.
                let min = 2.0 / self.view.zoom;
                for &(sx, sy, _, _) in samples {
                    let p = self.view.to_canvas(sx, sy);
                    let far = self.lasso.last().is_none_or(|l| (p.0 - l.0).powi(2) + (p.1 - l.1).powi(2) >= min * min);
                    if far {
                        self.lasso.push(p);
                    }
                }
            }
            Mode::Pan => match self.view_drag {
                ViewDrag::Zoom { start: (sx, sy), zoom } => {
                    // Right or up zooms in. The canvas point pressed stays where it was pressed
                    // (not under the pointer: the pen travels to drive the zoom).
                    let travel = (x - sx) - (y - sy);
                    let z = (zoom * (travel / DRAG_ZOOM_DOUBLING).exp2()).clamp(self.view.min_zoom, MAX_ZOOM);
                    if z != self.view.zoom {
                        self.view.zoom = z;
                        let (ax, ay) = self.pan_anchor;
                        self.view.pin(ax, ay, sx, sy);
                        self.fit = false;
                    }
                }
                ViewDrag::Roll { start, last } => {
                    if x != last {
                        self.view.roll_by((x - last) * DRAG_ROLL, start.0, start.1);
                        self.view_drag = ViewDrag::Roll { start, last: x };
                        self.fit = false;
                    }
                }
                ViewDrag::Move => {
                    // Keep the grabbed canvas point under the pointer. (Offsetting by the mouse
                    // delta instead would teleport the view if the wheel zoomed mid-pan.)
                    let (ax, ay) = self.pan_anchor;
                    let (lx, ly) = self.view.lin(ax, ay);
                    let (ox, oy) = (x - lx, y - ly);
                    if (ox.round(), oy.round()) != (self.view.ox, self.view.oy) {
                        self.view.set_offset(ox, oy);
                        self.fit = false;
                    }
                }
            },
        }
    }

    /// Returns true if a stroke was committed to history.
    pub(super) fn release(&mut self, button: u32) -> bool {
        if self.mode == Mode::Idle || button != self.button {
            return false;
        }
        let (was_draw, was_lasso, was_xform) = (self.mode == Mode::Draw, self.mode == Mode::Lasso, self.mode == Mode::Xform);
        let was_resize = self.mode == Mode::Resize;
        let was_centre = self.mode == Mode::Centre;
        let was_frame = self.mode == Mode::Frame;
        self.mode = Mode::Idle;
        if was_centre {
            return false; // (the handle stays where it was let go)
        }
        if was_frame {
            return self.apply_frame();
        }
        // GPU brush results are read back asynchronously: write the last ones into the document
        // before `end_stroke` turns what changed into a history step. (The path's last pieces
        // first: a stabilised or curved stroke draws them only now.)
        if let Some(s) = self.stroke.as_mut() {
            s.end_path(&mut self.doc);
        }
        self.apply_gpu_stroke();
        if let Some(mut stroke) = self.stroke.take() {
            if let Some(shared) = self.stroke_writes.take() {
                // Written elsewhere all along: the rest goes there too, the undo step is worked
                // out there, and the document takes it all in a frame later (`pump_finishing`).
                stroke.end_elsewhere(&mut self.doc);
                let (tx, rx) = std::sync::mpsc::channel();
                writes_thread(Box::new(move || {
                    if let Some(mut writes) = shared.lock().ok().and_then(|mut w| w.take()) {
                        writes.end_stroke();
                        let _ = tx.send(writes);
                    }
                }));
                self.finishing = Some(Finishing { rx });
                return false;
            }
            if was_draw && writes_elsewhere() {
                // What is still on its way is written on another thread, the stroke's undo step
                // worked out there too; the canvas shows it from the GPU meanwhile, and takes the
                // document in on a later frame (`pump_finishing`) or when anything needs it
                // (`settle`). Lifting the pen after a canvas-wide stroke took ~9 ms here.
                match (stroke.detach(&mut self.doc), self.doc.take_writes()) {
                    (Some(job), Some(mut writes)) => {
                        let (tx, rx) = std::sync::mpsc::channel();
                        writes_thread(Box::new(move || {
                            job(&mut writes);
                            writes.end_stroke();
                            let _ = tx.send(writes);
                        }));
                        self.finishing = Some(Finishing { rx });
                        return false;
                    }
                    // (A selection clips the writes: here, as before.)
                    (Some(job), None) => job(&mut *self.doc),
                    (None, _) => {}
                }
            } else {
                stroke.finish(&mut self.doc);
            }
        }
        // Every readback is in the document now: it and the resident tiles agree again.
        if VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            let (tiles, differing) = self.tile_cache.gpu_verify_ahead(&self.doc);
            inku_diag::perf::gpu_stroke_verified(tiles, differing);
        }
        self.tile_cache.gpu_stroke_ended(&mut self.doc);
        if was_resize {
            // The size stays; the brush goes back to following the pointer, which is let go
            // right where the resize began (a locked pointer never left it).
            if let Some(r) = self.resize.take()
                && self.pointer_lock.take().is_some() {
                    self.pointer = r.anchor;
                }
            return false;
        }
        if was_xform {
            // The pen / mouse let go: this is a place worth coming back to (an undo step).
            if let Some(t) = self.transform.as_mut() {
                t.drag = None;
                t.checkpoint();
            }
            self.update_hover();
            return false; // the document itself is untouched until Enter
        }
        if was_lasso {
            // Let go: everything inside the lasso joins the selection.
            let pts: Vec<(f32, f32)> = self.lasso.drain(..).map(|(x, y)| (x as f32, y as f32)).collect();
            self.doc.add_lasso(&pts); // one undo step (none if it selected nothing new)
            return false;
        }
        was_draw && self.doc.end_stroke()
    }

    /// A press whose release never reached us (pen lifted or button let go outside the
    /// window) must not leave the gesture running: returning to the window would keep
    /// drawing/panning with nothing pressed. `pressure` is the current pen pressure (None for
    /// a mouse); `held` is whether the gesture's button is still down according to the event.
    /// Returns true if a stroke was committed.
    pub(super) fn drop_stale_gesture(&mut self, pressure: Option<f64>, held: bool) -> bool {
        let stale = match (self.mode, pressure) {
            (Mode::Idle, _) => false,
            // Pen: no pressure and no button = the tip is not touching. Pressure alone is not
            // enough: a light stroke can read 0 for a sample or two while the tip is down, and
            // ending the stroke there would cut it (the rest of the line never drawn). Some
            // drivers never set the button mask for a pen: then pressure decides, as before.
            (Mode::Draw | Mode::Lasso | Mode::Xform | Mode::Resize | Mode::Centre | Mode::Frame, Some(p)) => p <= 0.0 && !held,
            (Mode::Pan, Some(_)) => false,     // pen barrel-button pan: pressure says nothing
            (_, None) => !held,                // mouse: the button mask is reliable
        };
        if !stale {
            return false;
        }
        let b = self.button;
        self.release(b)
    }
}

impl InkCanvas {
    pub fn set_space(&self, held: bool) {
        {
            let mut st = self.state();
            if st.space == held {
                return;
            }
            st.space = held;
        }
        self.refresh_cursor();
        self.queue_draw();
    }

    /// F: flood-fill the area under the pointer with the active brush's ink
    /// (the eraser end / eraser tool fills with blank paper). One undo step.
    pub fn fill(&self) {
        let committed = {
            let mut st = self.state();
            if st.mode != Mode::Idle || st.transform.is_some() || !st.inside || st.space {
                return;
            }
            if st.doc.active_hidden() {
                st.say(HIDDEN_LAYER);
                drop(st);
                self.queue_draw();
                return;
            }
            let (cx, cy) = st.view.to_canvas(st.pointer.0, st.pointer.1);
            // The brush's opacity applies to fills too. A colour is *set* at that opacity (the area
            // gets exactly the picked colour and opacity, whatever was there); the eraser still
            // fades what it covers.
            let mut ink = st.style(st.hover_tool()).ink();
            if ink.pixel != 0 {
                ink.set = true;
            }
            let made_layer = st.doc.ensure_layer();
            let done = st.doc.flood_fill(cx.floor() as i32, cy.floor() as i32, ink);
            (done, made_layer)
        };
        let (committed, made_layer) = committed;
        self.queue_draw();
        if committed || made_layer {
            self.notify_changed();
        }
        if made_layer {
            self.notify_tool_changed(); // the layer list gains the new layer
        }
    }

    /// The window lost (or got back) the focus: whatever the pointer or pen was in the middle of
    /// will never be finished, because the button release goes to another window. End any stroke,
    /// pan, lasso or transform drag, and forget a right-button hold, so the canvas is idle and the
    /// colour wheel can be opened again the moment the window is back.
    pub fn reset_input(&self) {
        if self.imp().scripted.get() {
            return; // (a benchmark's scripted gesture does not depend on window focus)
        }
        let committed = {
            let mut st = self.state();
            st.right_down = false;
            st.right_picking = false;
            st.right_generation = st.right_generation.wrapping_add(1);
            // Focus changes can happen while GTK is transferring a popover grab. Do not leave
            // the custom brush preview painted at its old position when the pointer is elsewhere.
            st.inside = false;
            let button = st.button;
            st.release(button) // (does nothing when idle)
        };
        self.refresh_cursor();
        self.queue_draw();
        if committed {
            self.notify_changed();
        }
        self.notify_tool_changed();
    }

    /// Ctrl went down or up: a view drag in progress switches between moving and zooming at once.
    pub fn set_ctrl(&self, held: bool) {
        let switched = {
            let mut st = self.state();
            st.ctrl != held && {
                st.ctrl = held;
                st.view_drag_keys_changed()
            }
        };
        if switched {
            self.refresh_cursor();
        }
    }

    /// Shift went down or up (free scaling). The scale in progress follows at once.
    pub fn set_shift(&self, held: bool) {
        {
            let mut st = self.state();
            if st.shift == held {
                return;
            }
            st.shift = held;
            if st.view_drag_keys_changed() {
                drop(st);
                self.refresh_cursor();
                st = self.state();
            }
            if st.mode == Mode::Xform {
                let (x, y) = st.pointer;
                st.xform_drag(x, y);
            }
            if st.mode == Mode::Frame {
                let (x, y) = st.pointer;
                st.frame_drag(x, y); // Shift: no snapping
            }
        }
        if self.is_transforming() || self.state_ref().mode == Mode::Frame {
            self.queue_draw();
        }
    }
}
