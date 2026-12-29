//! Short notices over the canvas and the step hints (undo/redo limits, off-screen changes).

use super::*;

/// The notice when something would change a hidden layer: its pixels are never touched, since
/// what was done to them could not be seen.
pub(super) const HIDDEN_LAYER: &str = "This layer is hidden: show it to change it";
pub(super) const GPU_LOST: &str = "The GPU was reset: save, then restart inku to draw again";

/// The off-screen direction hint's state (see `step_hint`).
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
    /// The message for "no more undo steps" (history ran out, or its oldest part was dropped).
    pub(super) fn undo_limit_text(&self) -> &'static str {
        if self.doc.history_trimmed() {
            "Reached the oldest undo step (older history was dropped)"
        } else {
            "Nothing more to undo"
        }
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
        self.backdrop.hint_colours().unwrap_or(([0.86, 0.91, 1.0], [0.2, 0.55, 1.0], 0.0, 0.3))
    }
}

impl InkCanvas {
    pub fn notice(&self, text: &str) {
        self.state().notice.say(text);
        self.queue_draw();
    }

    /// True (with a notice) if layer `index` is hidden, so it must not be changed.
    pub(super) fn refuse_hidden(&self, index: usize) -> bool {
        let mut st = self.state();
        if !st.doc.layer_hidden(index) {
            return false;
        }
        st.notice.say(HIDDEN_LAYER);
        drop(st);
        self.queue_draw();
        true
    }
}
