//! One effect being set up (`Session`): the live preview on a worker thread, applying or
//! cancelling it, and swapping it for another effect. On picked layers it runs on each of them
//! (the same settings), and applying them is one undo step.

use super::*;
use crate::canvas::{EffectPreview, Previews, run_effect};

/// One effect being set up.
pub(super) struct Session {
    pub(super) canvas: InkCanvas,
    /// The layer it was opened on.
    pub(super) layer_id: u64,
    pub(super) kind: EffectKind,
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
    /// put aside, with the settings (`revision`) it is for, while the original shows.
    pub(super) preview: gtk::Button,
    pub(super) preview_icon: Icon,
    pub(super) held: RefCell<Option<Option<(u64, Previews)>>>,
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
    pub(super) rows: Rc<Rows>,
    /// The dock's panels, locked while the bar is up (the canvas itself can still be moved).
    pub(super) locked: Vec<gtk::Widget>,
    pub(super) keys: RefCell<Option<gtk::EventControllerKey>>,
}

impl Session {
    fn params(&self) -> Params {
        Params(self.fields.iter().map(|f| (f.def.key, f.input.value())).collect())
    }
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

/// Start working the effect out with its settings as they are now (`s.cancel_token` stops it),
/// on the device where it can if `device`.
fn start_compute(s: &Session, device: bool) -> gio::JoinHandle<Result<Previews, String>> {
    let (layers, kind, params) = (s.canvas.effect_layers(device), s.kind, s.params());
    let token = CancellationToken::new();
    *s.cancel_token.borrow_mut() = Some(token.clone());
    gio::spawn_blocking(move || run_effect(&layers, kind, &params, &token))
}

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
    let work = start_compute(s, true);
    let s = s.clone();
    glib::spawn_future_local(async move {
        let result = work.await;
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
        let mut again = false;
        match result {
            Ok(Ok(out)) => {
                if out.iter().any(|(_, preview)| matches!(preview, EffectPreview::Gpu(_))) {
                    s.next_at.set(Some(std::time::Instant::now() + started.elapsed().mul_f64(GPU_PREVIEW_IDLE)));
                }
                // A result for settings that have changed since is thrown away.
                if !s.finishing.get() && s.revision.get() == g {
                    if s.held.borrow().is_some() {
                        s.held.replace(Some(Some((g, out)))); // (shown at the release)
                    } else if s.canvas.effect_show(out) {
                        s.shown.set(g);
                    } else {
                        again = true; // (on the pixels this time)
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
        // (Never the same settings again: held or failed, that would not end.)
        if again || s.revision.get() != g {
            run_preview(&s);
        }
    });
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
        s.preview_icon.set_shape(icon::EYE_OFF);
        let shown = s.shown.replace(u64::MAX); // the original is back on the canvas
        let aside = s.canvas.effect_hide();
        *s.held.borrow_mut() = Some((shown != u64::MAX).then_some((shown, aside)));
        return;
    }
    s.preview.remove_css_class("held");
    s.preview_icon.set_shape(icon::EYE);
    let held = s.held.borrow_mut().take();
    if let Some(Some((g, aside))) = held
        && g == s.revision.get()
        && s.canvas.effect_show(aside)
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
        s.canvas.effect_finish(false);
        s.teardown(true);
        return;
    }
    if s.shown.get() == s.revision.get() {
        // The picture on the canvas already is this one.
        s.canvas.effect_finish(true);
        s.teardown(true);
        return;
    }
    // Settings changed since the last preview (or there was none): work it out now (on the
    // pixels: the document takes them).
    s.bar.set_sensitive(false);
    s.spinner.start();
    let work = start_compute(s, false);
    let s = s.clone();
    glib::spawn_future_local(async move {
        let result = work.await;
        s.cancel_token.borrow_mut().take();
        let keep = match result {
            Ok(Ok(out)) => {
                s.canvas.effect_show(out);
                true
            }
            Ok(Err(message)) if message == "cancelled" => false,
            _ => {
                s.canvas.notice("The effect failed; nothing was changed");
                false
            }
        };
        s.canvas.effect_finish(keep);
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
    s.canvas.effect_finish(false);
    s.teardown(false);
    open_inner(&s.window, &s.canvas, s.layer_id, kind, false);
}
