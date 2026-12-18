//! Short notices over the canvas and the step hints (undo/redo limits, off-screen changes).

use super::*;

/// The notice when something would change a hidden layer: its pixels are never touched, since
/// what was done to them could not be seen.
pub(super) const HIDDEN_LAYER: &str = "This layer is hidden: show it to change it";
pub(super) const GPU_LOST: &str = "The GPU was reset: save, then restart inku to draw again";

/// How long a short message stays on screen, in microseconds.
pub(super) const NOTICE_US: i64 = 2_200_000;

/// The last part of that time is a slow fade-out (and it fades in over a moment).
pub(super) const NOTICE_FADE_US: i64 = 800_000;

pub(super) const NOTICE_IN_US: i64 = 110_000;

/// Saying the same message again makes it hop this high (screen pixels) for this long.
pub(super) const NOTICE_HOP_PX: f32 = 7.0;

pub(super) const NOTICE_HOP_US: i64 = 160_000;

/// How opaque a notice is: `since` = microseconds since it appeared, `idle` = since it was last said.
pub(super) fn notice_alpha(since: i64, idle: i64) -> f32 {
    let appear = smoothstep(since as f32 / NOTICE_IN_US as f32);
    let vanish = 1.0 - smoothstep((idle - (NOTICE_US - NOTICE_FADE_US)) as f32 / NOTICE_FADE_US as f32);
    appear * vanish
}

/// The notice's text as Pango markup, with the word "undo" or "redo" in the colour of its glint.
pub(super) fn notice_markup(text: &str) -> String {
    let esc = glib::markup_escape_text(text).to_string();
    let found = [("undo", mix_rgb(UNDO_GRAD.0, UNDO_GRAD.1, 0.3)), ("redo", mix_rgb(REDO_GRAD.0, REDO_GRAD.1, 0.3))]
        .into_iter()
        .filter_map(|(w, c)| esc.find(w).map(|i| (i, w, c)))
        .min_by_key(|&(i, _, _)| i);
    match found {
        Some((i, w, c)) => format!(
            "{}<span foreground=\"{}\" weight=\"bold\">{}</span>{}",
            &esc[..i],
            hex(c),
            w,
            &esc[i + w.len()..]
        ),
        None => esc,
    }
}

/// The off-screen direction hint's state (see `draw_offscreen_hint`).
#[derive(Clone, Copy, Default)]
pub(super) struct Hint {
    /// How much of it shows now, 0..1 (eased towards what the distance asks for).
    pub(super) level: f32,
    /// When it was last drawn (`glib::monotonic_time`); 0 while it is not showing.
    pub(super) last: i64,
    /// 0 = just out of view .. 1 = very far.
    pub(super) far: f32,
    /// How far the canvas is from the window now (screen px; 0 while any of it is in).
    pub(super) gap: f32,
    /// Showing or fading: the frame clock should keep redrawing.
    pub(super) live: bool,
    /// This frame's light went out with the GPU overlay (else the GSK fallback draws it).
    pub(super) on_gpu: bool,
}

impl Hint {
    /// Peak strength of the light now (its slow breath included).
    pub(super) fn strength(&self, now: i64) -> f32 {
        // A very slow breath, like the glint's: it never quite holds still, never draws the eye.
        let breath = 0.92 + 0.08 * ((now as f64 / 1_000_000.0) * std::f64::consts::TAU / 3.5).sin() as f32;
        0.42 * self.level * (0.85 + 0.15 * self.far) * breath
    }

    /// How far into the window the light reaches (screen px): a little further when far away.
    pub(super) fn spread(&self) -> f32 {
        220.0 + 80.0 * self.far
    }
}

impl State {
    /// Shows `text` for a moment, in a small panel near the top of the window.
    pub(super) fn say(&mut self, text: &str) {
        let now = glib::monotonic_time();
        // The same message again while it is still up (holding Ctrl+Z at the end of the history):
        // it stays, and keeps its opacity, instead of starting its fade-in over every time.
        if let Some((t, since, last, hop)) = self.notice.as_mut()
            && t.as_str() == text && now - *last <= NOTICE_US {
                let shown = notice_alpha(now - *since, now - *last);
                *since = now - (NOTICE_IN_US as f32 * unsmooth(shown)) as i64; // carry on from where it is
                *last = now;
                *hop = now;
                return;
            }
        self.notice = Some((text.to_string(), now, now, i64::MIN / 2));
    }

    /// The message for "no more undo steps" (history ran out, or its oldest part was dropped).
    pub(super) fn undo_limit_text(&self) -> &'static str {
        if self.doc.history_trimmed() {
            "Reached the oldest undo step (older history was dropped)"
        } else {
            "Nothing more to undo"
        }
    }

    pub(super) fn expire_notice(&mut self) {
        if self.notice.as_ref().is_some_and(|(_, _, last, _)| glib::monotonic_time() - *last > NOTICE_US) {
            self.notice = None;
        }
    }

    /// A short message (see `say`), bottom centre. It rises in quickly and fades out slowly.
    pub(super) fn draw_notice(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        let Some((text, since, last, hop)) = self.notice.as_ref() else { return };
        let now = glib::monotonic_time();
        let appear = smoothstep((now - *since) as f32 / NOTICE_IN_US as f32);
        let alpha = notice_alpha(now - *since, now - *last);
        if alpha <= 0.003 {
            return;
        }
        label.set_markup(&notice_markup(text));
        let (tw, th) = label.pixel_size();
        let (tw, th, pad) = (tw as f32, th as f32, 12.0_f32);
        // Slides up a few pixels as it appears; each repeat of the message hops it up and back
        // (opacity is left alone: the hop alone shows that the input was taken).
        let u = ((now - *hop) as f32 / NOTICE_HOP_US as f32).clamp(0.0, 1.0);
        let rise = (1.0 - appear) * 8.0 - 4.0 * NOTICE_HOP_PX * u * (1.0 - u);
        let r = graphene::Rect::new(
            ((widget.0 as f32 - tw - 2.0 * pad) * 0.5).max(4.0),
            widget.1 as f32 - (th + 2.0 * pad) - 28.0 + rise,
            tw + 2.0 * pad,
            th + 2.0 * pad,
        );
        snap.push_opacity(alpha as f64);
        card(snap, r, r.height() * 0.5);
        snap.save();
        snap.translate(&graphene::Point::new(r.x() + pad, r.y() + pad));
        snap.append_layout(label, &gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
        snap.restore();
        snap.pop();
    }

    /// With the canvas out of the window, light spills into it from under the canvas, from where
    /// the canvas really is: it fades in as the canvas leaves, reaches a little further with the
    /// distance, and as the canvas comes back it settles round the canvas's edge and goes. This
    /// steps it (once per frame, before the scene, whose GPU overlay draws it).
    pub(super) fn step_hint(&mut self, (w, h): (i32, i32)) {
        let (wf, hf) = (w as f64, h as f64);
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (cx, cy) in [(0.0, 0.0), (cw, 0.0), (0.0, ch), (cw, ch)] {
            let (x, y) = self.view.to_screen(cx, cy);
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
        let gap = (x0 - wf).max(-x1).max(0.0).hypot((y0 - hf).max(-y1).max(0.0));
        self.hint.gap = gap as f32;
        let now = glib::monotonic_time();
        let dt = if self.hint.last == 0 { 0.0 } else { ((now - self.hint.last) as f32 / 1_000_000.0).min(0.1) };
        self.hint.last = now;
        // Wanted strength: none while it is in view, rising smoothly over the first 160 px of gap.
        let target = {
            let t = (gap / 160.0).clamp(0.0, 1.0) as f32;
            t * t * (3.0 - 2.0 * t)
        };
        if target > 0.0 {
            self.hint.far = (1.0 - (-gap / 2000.0).exp()) as f32;
        }
        // Ease towards it: gently up, quickly down (back in view, it should get out of the way).
        let tau = if target > self.hint.level { 0.30 } else { 0.09 };
        self.hint.level += (target - self.hint.level) * (1.0 - (-dt / tau).exp());
        self.hint.live = target > 0.0 || self.hint.level > 0.004;
        if !self.hint.live {
            self.hint.level = 0.0;
            self.hint.last = 0;
        }
    }

    /// The way-back light for the GPU overlay: (strength, gap, spread, corner radius), all off
    /// while it is not showing.
    pub(super) fn hint_glow(&self) -> (f32, f32, f32, f32) {
        if !self.hint.live {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let now = glib::monotonic_time();
        (self.hint.strength(now), self.hint.gap, self.hint.spread(), self.canvas_corner_radius() as f32)
    }

    /// The way-back light's colours: themed on the living background, else cool white and the
    /// accent.
    pub(super) fn hint_colours(&self) -> ([f32; 3], [f32; 3], f32, f32) {
        self.backdrop.hint_colours().unwrap_or(([0.86, 0.91, 1.0], [ACCENT.0, ACCENT.1, ACCENT.2], 0.0, 0.3))
    }

    /// Without the GPU overlay: a soft glow from the window's edge, where the line from the
    /// window's middle to the canvas's leaves it (worked out afresh every frame).
    pub(super) fn draw_offscreen_hint(&mut self, snap: &gtk::Snapshot, (w, h): (i32, i32)) {
        if !self.hint.live || self.hint.on_gpu {
            return;
        }
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        let (mx, my) = self.view.to_screen(cw * 0.5, ch * 0.5);
        let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
        let (dx, dy) = (mx as f32 - cx, my as f32 - cy);
        let len = dx.hypot(dy);
        if len < 1.0 {
            return;
        }
        let (dx, dy) = (dx / len, dy / len);
        let tx = if dx.abs() > 1e-4 { cx / dx.abs() } else { f32::MAX };
        let ty = if dy.abs() > 1e-4 { cy / dy.abs() } else { f32::MAX };
        // (Back in view, the canvas's middle is nearer than the edge: the glow sits there.)
        let t = tx.min(ty).min(len);
        let (px, py) = (cx + dx * t, cy + dy * t);
        let radius = self.hint.spread();
        let (near, _, k, _) = self.hint_colours();
        let peak = self.hint.strength(glib::monotonic_time()) * 0.9 * (1.0 + 0.4 * k);
        let [r, g, b] = near;
        let stops = [
            gsk::ColorStop::new(0.0, gdk::RGBA::new(r, g, b, peak)),
            gsk::ColorStop::new(0.2, gdk::RGBA::new(r, g, b, peak * 0.72)),
            gsk::ColorStop::new(0.4, gdk::RGBA::new(r, g, b, peak * 0.40)),
            gsk::ColorStop::new(0.6, gdk::RGBA::new(r, g, b, peak * 0.17)),
            gsk::ColorStop::new(0.8, gdk::RGBA::new(r, g, b, peak * 0.045)),
            gsk::ColorStop::new(1.0, gdk::RGBA::new(r, g, b, 0.0)),
        ];
        snap.append_radial_gradient(
            &graphene::Rect::new(px - radius, py - radius, 2.0 * radius, 2.0 * radius),
            &graphene::Point::new(px, py),
            radius,
            radius,
            0.0,
            1.0,
            &stops,
        );
    }
}

impl InkCanvas {
    pub fn notice(&self, text: &str) {
        self.imp().state.borrow_mut().say(text);
        self.queue_draw();
    }

    /// True (with a notice) if layer `index` is hidden, so it must not be changed.
    pub(super) fn refuse_hidden(&self, index: usize) -> bool {
        let mut st = self.imp().state.borrow_mut();
        if !st.doc.layer_hidden(index) {
            return false;
        }
        st.say(HIDDEN_LAYER);
        drop(st);
        self.queue_draw();
        true
    }
}
