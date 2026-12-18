//! One effect being set up (`Session`): the live preview on a worker thread, applying or
//! cancelling it, and swapping it for another effect. On picked layers it runs on each of them
//! (the same settings), and applying them is one undo step.

use super::*;

/// One effect being set up.
pub(super) struct Session {
    pub(super) canvas: InkCanvas,
    /// The layer it was opened on (the first of `sources`).
    pub(super) layer_id: u64,
    pub(super) kind: EffectKind,
    pub(super) w: usize,
    pub(super) h: usize,
    /// Each layer the effect works on (by id), as it was when the effect started.
    pub(super) sources: Vec<(u64, Arc<Vec<u32>>)>,
    pub(super) fields: Rc<Vec<Field>>,
    /// Bumped by every change of the settings.
    pub(super) revision: Cell<u64>,
    /// The settings (their `revision`) the picture on the canvas shows; `u64::MAX` = none (the original).
    pub(super) shown: Cell<u64>,
    pub(super) running: Cell<bool>,
    /// The active preview/final kernel; parameter changes and teardown cooperatively cancel it.
    pub(super) cancel_token: RefCell<Option<CancellationToken>>,
    pub(super) pending_finish: Cell<bool>,
    pub(super) pending_keep: Cell<bool>,
    pub(super) finishing: Cell<bool>,
    /// The preview button, held to see the original (`hold`); `held` keeps the preview it
    /// put aside (each layer's), with the settings (`revision`) it is for, while the original shows.
    pub(super) preview: gtk::Button,
    pub(super) held: RefCell<Option<Option<(u64, Vec<(u64, crate::canvas::EffectAside)>)>>>,
    /// Each layer on the device (`InkCanvas::effect_gpu_input`), gathered for the first preview:
    /// previews are then worked out and shown without leaving the GPU. `Some(empty)`: none.
    pub(super) inputs: RefCell<Option<Vec<(u64, wgpu::Buffer)>>>,
    /// Previews worked out on the device are paced (see `GPU_PREVIEW_IDLE`): none starts before
    /// this, and `waiting` says one is due then.
    pub(super) next_at: Cell<Option<std::time::Instant>>,
    pub(super) waiting: Cell<bool>,
    pub(super) spinner: gtk::Spinner,
    // The window around it all.
    pub(super) overlay: gtk::Overlay,
    pub(super) window: gtk::Window,
    /// What is added to the overlay (it slides in and out), and the notch + settings inside it.
    pub(super) shell: gtk::Revealer,
    pub(super) bar: gtk::Box,
    /// Where the settings sit, and how many fit across before a second row starts.
    pub(super) grid: gtk::Grid,
    /// One blank cell per spot, under whatever setting is in it (so an empty spot keeps its room).
    pub(super) spots: Vec<gtk::Box>,
    pub(super) max_per_line: Cell<usize>,
    pub(super) cell_w: Cell<i32>,
    /// The most settings that can show at once (the window's width sets rows and cell width by it).
    pub(super) most: usize,
    /// The dock's panels, locked while the bar is up (the canvas itself can still be moved).
    pub(super) locked: Vec<gtk::Widget>,
    pub(super) keys: RefCell<Option<gtk::EventControllerKey>>,
}

/// One layer's part of a run: its id, its pixels as they were, what its preview is put together against.
/// A layer to work the effect out on: its id, its pixels, what a preview of it is put together
/// against, and the layer on the device (previews on the GPU canvas: see `Session::inputs`).
type Job = (u64, Arc<Vec<u32>>, Option<Arc<inku_doc::PreviewBase>>, Option<wgpu::Buffer>);

impl Session {
    fn params(&self) -> Params {
        Params(self.fields.iter().map(|f| (f.def.key, f.input.value())).collect())
    }

    fn ids(&self) -> Vec<u64> {
        self.sources.iter().map(|(id, _)| *id).collect()
    }

    /// The layers to work on; `device`: from the device where they are there (a preview).
    fn jobs(&self, device: bool) -> Vec<Job> {
        let inputs = if device { self.device_inputs() } else { Vec::new() };
        self.sources
            .iter()
            .map(|(id, src)| (*id, src.clone(), self.canvas.effect_base(*id), inputs.iter().find(|(i, _)| i == id).map(|(_, b)| b.clone())))
            .collect()
    }

    fn device_inputs(&self) -> Vec<(u64, wgpu::Buffer)> {
        self.inputs
            .borrow_mut()
            .get_or_insert_with(|| self.sources.iter().filter_map(|(id, _)| self.canvas.effect_gpu_input(*id).map(|b| (*id, b))).collect())
            .clone()
    }
}

/// Works the effect out on each layer in turn (on a worker thread).
fn compute(kind: EffectKind, params: &Params, w: usize, h: usize, jobs: Vec<Job>, token: &CancellationToken) -> Result<Vec<(u64, Shown)>, String> {
    jobs.into_iter()
        .map(|(id, source, base, device)| {
            if let Some(input) = device {
                if token.is_cancelled() {
                    return Err("cancelled".to_string());
                }
                if let Some(result) = inku_fx::gpu_fx::run_on_device(kind, params, w, h, &input) {
                    return Ok((id, Shown { pixels: Vec::new(), prepared: None, device: Some(result) }));
                }
            }
            kind.run_cancellable(params, w, h, inku_fx::pooled_copy(&source), token).map(|out| (id, prepare(base, out)))
        })
        .collect()
}

impl Session {
    /// The bar goes away and the rest of the window wakes up.
    fn teardown(&self, slide: bool) {
        if let Some(token) = self.cancel_token.borrow_mut().take() {
            token.cancel();
        }
        // (The GPU effects keep their transfer buffers between previews; not past the session.)
        inku_fx::gpu_fx::release_staging();
        inku_fx::clear_pool();
        self.canvas.connect_effect_centre(None);
        self.canvas.set_effect_centre(None);
        // The bar slides away (and is taken out once it has), while everything else wakes at once.
        if slide {
            self.shell.set_sensitive(false);
            self.shell.set_reveal_child(false);
            let (overlay, shell) = (self.overlay.clone(), self.shell.clone());
            glib::timeout_add_local_once(Duration::from_millis(SLIDE_MS as u64 + 60), move || {
                overlay.remove_overlay(&shell);
            });
        } else {
            self.overlay.remove_overlay(&self.shell); // (swapping effects: no slide)
        }
        for w in &self.locked {
            w.set_sensitive(true);
        }
        if let Some(keys) = self.keys.take() {
            self.window.remove_controller(&keys);
        }
        self.canvas.grab_focus();
        ACTIVE.with(|a| a.borrow_mut().take());
    }
}

/// The settings changed: show the effect with them at once. (While one is being worked out the
/// changes pile up and the next run takes the latest, so dragging a slider never queues work.)
pub(super) fn changed(s: &Rc<Session>) {
    s.canvas.set_effect_centre(centre_of(&s.fields));
    s.revision.set(s.revision.get() + 1);
    if let Some(token) = s.cancel_token.borrow().as_ref() {
        token.cancel();
    }
    run_preview(s);
}

/// A closure for a widget's change signal (it holds the session only weakly).
pub(super) fn on_change(s: &Rc<Session>) -> impl Fn() + 'static {
    let weak: Weak<Session> = Rc::downgrade(s);
    move || {
        if let Some(s) = weak.upgrade() {
            changed(&s);
        }
    }
}

/// After a preview worked out on the device, the GPU is left to the canvas's frames for this
/// many times the time the preview took before the next one starts: back to back (a slider
/// dragged), previews took the whole GPU and frames waited behind them (a blur: a third late).
/// (At 1x, previews of the heavier effects (zoom and spin blurs, bokeh: ~8 ms each) still left
/// a quarter of the frames late; at 2.5x the canvas kept 99% on time and they came as often
/// as before, each 3.5x sooner.)
pub(crate) const GPU_PREVIEW_IDLE: f64 = 2.5;

/// Works out the effect with the current settings on a worker thread and shows it on the layer.
pub(super) fn run_preview(s: &Rc<Session>) {
    if s.finishing.get() || s.running.get() {
        return;
    }
    let g = s.revision.get();
    if s.shown.get() == g {
        return;
    }
    if let Some(at) = s.next_at.get() {
        let now = std::time::Instant::now();
        if now < at {
            if !s.waiting.replace(true) {
                let s = s.clone();
                glib::timeout_add_local_once(at - now, move || {
                    s.waiting.set(false);
                    run_preview(&s);
                });
            }
            return;
        }
    }
    let started = std::time::Instant::now();
    s.running.set(true);
    s.spinner.start();
    let params = s.params();
    let (jobs, kind, w, h) = (s.jobs(true), s.kind, s.w, s.h);
    let token = CancellationToken::new();
    *s.cancel_token.borrow_mut() = Some(token.clone());
    let s = s.clone();
    glib::spawn_future_local(async move {
        let worker_token = token.clone();
        let result = gio::spawn_blocking(move || compute(kind, &params, w, h, jobs, &worker_token)).await;
        s.running.set(false);
        s.cancel_token.borrow_mut().take();
        s.spinner.stop();

        // A click on Apply/Cancel during a preview waits for the current chunk to stop before
        // starting a final-quality run or closing the session. This avoids duplicate full-image jobs.
        if s.pending_finish.replace(false) {
            let keep = s.pending_keep.get();
            end(&s, keep);
            return;
        }
        match result {
            Ok(Ok(out)) => {
                if out.iter().any(|(_, shown)| shown.device.is_some()) {
                    s.next_at.set(Some(std::time::Instant::now() + started.elapsed().mul_f64(GPU_PREVIEW_IDLE)));
                }
                // A result for settings that have changed since is thrown away.
                if !s.finishing.get() && s.revision.get() == g {
                    let mut held = s.held.borrow_mut();
                    match held.as_mut() {
                        // Held: kept aside for the release (shown at once then).
                        Some(aside) => {
                            let mut preps = Vec::with_capacity(out.len());
                            for (id, shown) in out {
                                if let Some(result) = shown.device {
                                    // (Shown and put aside again at once: the canvas keeps it.)
                                    let kept = s.canvas.effect_show_gpu(id, result) && s.canvas.effect_hide(id).is_some();
                                    preps.push(kept.then_some((id, crate::canvas::EffectAside::Gpu)));
                                    continue;
                                }
                                preps.push(shown.prepared.map(|prep| (id, crate::canvas::EffectAside::Prepared(prep))));
                                inku_fx::recycle(shown.pixels);
                            }
                            *aside = preps.into_iter().collect::<Option<Vec<_>>>().map(|preps| (g, preps));
                        }
                        None => {
                            drop(held);
                            if show(&s, out) {
                                s.shown.set(g);
                            }
                        }
                    }
                }
            }
            Ok(Err(message)) if message != "cancelled" => {
                if !s.finishing.get() { s.canvas.notice("The effect failed; nothing was changed"); }
            }
            Err(_)
                if !s.finishing.get() => { s.canvas.notice("The effect worker failed; nothing was changed"); }
            _ => {}
        }
        run_preview(&s); // settings changed while it was working: go again
    });
}

/// An effect's result, with the tiles it gives the layer when they could be put together on the
/// worker thread (then the UI thread only swaps tiles in).
pub(super) struct Shown {
    pub(super) pixels: Vec<u32>,
    pub(super) prepared: Option<inku_doc::PreparedPixels>,
    /// Worked out on the device (`pixels` is then empty): shown from there.
    pub(super) device: Option<wgpu::Buffer>,
}

/// Runs on the worker, after the effect.
pub(super) fn prepare(base: Option<Arc<inku_doc::PreviewBase>>, pixels: Vec<u32>) -> Shown {
    let prepared = base.and_then(|b| b.prepare(&pixels));
    Shown { pixels, prepared, device: None }
}

/// Shows each layer's result. False if one made on the device could not be shown: the GPU is
/// then not used for this effect's previews any more (the next is worked out on the pixels).
pub(super) fn show(s: &Rc<Session>, outs: Vec<(u64, Shown)>) -> bool {
    let mut all = true;
    for (id, out) in outs {
        if let Some(result) = out.device {
            if !s.canvas.effect_show_gpu(id, result) {
                s.inputs.replace(Some(Vec::new()));
                all = false;
            }
            continue;
        }
        match out.prepared {
            Some(prep) => {
                s.canvas.effect_show_prepared(id, prep, Some(&out.pixels));
            }
            None => s.canvas.effect_show(id, &out.pixels),
        }
        // (Not dropped here: unmapping 64 MB would cost the UI thread. The next preview reuses it.)
        inku_fx::recycle(out.pixels);
    }
    all
}

/// The preview button went down (`down`) or up. While it is held the layer shows as it was:
/// the preview is put aside (its tiles, nothing is copied or worked out again) and comes back
/// on release, or the newer one finished meanwhile does.
pub(super) fn hold(s: &Rc<Session>, down: bool) {
    if down == s.held.borrow().is_some() || s.finishing.get() {
        return;
    }
    if down {
        s.preview.add_css_class("held");
        s.preview.set_label("○  Preview");
        let shown = s.shown.replace(u64::MAX); // the original is back on the canvas
        let preps: Option<Vec<_>> = s.ids().into_iter().map(|id| s.canvas.effect_hide(id).map(|aside| (id, aside))).collect();
        let aside = preps.filter(|_| shown != u64::MAX).map(|preps| (shown, preps));
        *s.held.borrow_mut() = Some(aside);
        return;
    }
    s.preview.remove_css_class("held");
    s.preview.set_label("●  Preview");
    let held = s.held.borrow_mut().take();
    if let Some(Some((g, preps))) = held
        && g == s.revision.get()
        && preps.into_iter().fold(true, |all, (id, aside)| s.canvas.effect_show_aside(id, aside) && all)
    {
        s.shown.set(g);
    }
    run_preview(s); // (nothing to do if that was the latest)
}

/// The tick (`keep`) or the cross.
pub(super) fn end(s: &Rc<Session>, keep: bool) {
    if s.finishing.get() {
        return;
    }
    hold(s, false); // (Enter while the preview button is held: the preview is what is kept)
    if s.running.get() {
        s.pending_keep.set(keep);
        s.pending_finish.set(true);
        s.bar.set_sensitive(false);
        if let Some(token) = s.cancel_token.borrow().as_ref() {
            token.cancel();
        }
        return;
    }
    if s.finishing.replace(true) {
        return;
    }
    // (Cancelled or not, the settings are what the effect starts with next time this session.)
    remember(s.kind, s.params());
    if !keep {
        s.canvas.effect_finish_layers(&s.ids(), false);
        s.teardown(true);
        return;
    }
    if s.shown.get() == s.revision.get() {
        // The picture on the canvas already is this one.
        s.canvas.effect_finish_layers(&s.ids(), true);
        s.teardown(true);
        return;
    }
    // Settings changed since the last preview (or there was none): work it out now (on the
    // pixels: the document takes them).
    s.bar.set_sensitive(false);
    s.spinner.start();
    let params = s.params();
    let (jobs, kind, w, h) = (s.jobs(false), s.kind, s.w, s.h);
    let token = CancellationToken::new();
    *s.cancel_token.borrow_mut() = Some(token.clone());
    let s = s.clone();
    glib::spawn_future_local(async move {
        let worker_token = token.clone();
        let result = gio::spawn_blocking(move || compute(kind, &params, w, h, jobs, &worker_token)).await;
        s.cancel_token.borrow_mut().take();
        let keep = match result {
            Ok(Ok(out)) => {
                show(&s, out);
                true
            }
            Ok(Err(message)) if message == "cancelled" => false,
            _ => {
                s.canvas.notice("The effect failed; nothing was changed");
                false
            }
        };
        s.canvas.effect_finish_layers(&s.ids(), keep);
        s.teardown(true);
    });
}

/// Swaps the effect being set up for another one on the same layer: the first is cancelled (the
/// layer is as it was) and the second starts at once, with its bar already in place.
pub(super) fn swap(s: &Rc<Session>, kind: EffectKind) {
    if kind == s.kind || s.finishing.replace(true) {
        return;
    }
    remember(s.kind, s.params());
    if let Some(token) = s.cancel_token.borrow().as_ref() { token.cancel(); }
    s.canvas.effect_finish_layers(&s.ids(), false);
    s.teardown(false);
    open_inner(&s.window, &s.canvas, s.layer_id, kind, false);
}
