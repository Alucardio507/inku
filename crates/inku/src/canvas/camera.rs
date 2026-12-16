//! Moving the view: zoom, roll, flip, reset and fit.

use super::*;

impl InkCanvas {
    /// Home: roll back to upright and fit the whole canvas in the window.
    pub fn reset_view(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            let shown = st.view;
            st.view.set_angle(0.0);
            st.fit_view(self.width(), self.height());
            st.view.glide_from(shown);
        }
        self.queue_draw();
        self.notify_title_soon(); // (the zoom is in the title)
        self.notify_view_changed();
    }

    /// Ctrl+Shift+wheel: roll the view around the pointer when it is over the canvas, else
    /// around the canvas's own middle, so it turns on itself and stays where it is (scrolling
    /// down turns it clockwise). It sticks to the cardinal directions (see `view::snap_angle`).
    pub(super) fn roll(&self, notches: f64, at: Option<(f64, f64)>) {
        {
            let mut st = self.imp().state.borrow_mut();
            if let Some(p) = at {
                st.pointer = p;
            }
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            let (inside, pointer) = (st.inside || at.is_some(), st.pointer);
            // The pivot is picked on the camera the glide is heading to (that is the one the
            // roll is applied to), so successive notches mid-glide keep the same canvas point.
            let roll = |v: &mut View| {
                let (x, y) = v.to_canvas(pointer.0, pointer.1);
                let over_canvas = inside && (0.0..cw).contains(&x) && (0.0..ch).contains(&y);
                let (px, py) = if over_canvas { pointer } else { v.to_screen(cw * 0.5, ch * 0.5) };
                v.roll_by(notches * ROLL_STEP, px, py);
            };
            // (mid-pan the hand holds the camera: no glide to fight it)
            if st.mode == Mode::Pan { roll(&mut st.view) } else { st.view.glide(roll) }
            st.fit = false;
        }
        self.queue_draw();
        self.notify_view_changed();
    }

    /// Mirror the view: horizontally (H) or vertically (Shift+H), around the cursor when it is over
    /// the canvas, else around the canvas's own middle. Ignored mid-gesture.
    pub fn flip(&self, horizontal: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            // Over the canvas: fold the picture over the cursor. Anywhere else (blank space, off
            // the window): fold it over its own middle, so it stays exactly where it is.
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            let over_canvas = st.inside && {
                let (x, y) = st.view.to_canvas(st.pointer.0, st.pointer.1);
                (0.0..cw).contains(&x) && (0.0..ch).contains(&y)
            };
            let (px, py) = if over_canvas { st.pointer } else { st.view.to_screen(cw * 0.5, ch * 0.5) };
            st.view.toggle_flip(horizontal, px, py);
        }
        self.queue_draw();
        self.notify_changed(); // (the mirror state is in the title)
        self.notify_view_changed();
    }

    /// Wheel zoom around `at` (the wheel event's own position), else the last known pointer.
    pub(super) fn zoom(&self, notches: f64, at: Option<(f64, f64)>) {
        {
            let mut st = self.imp().state.borrow_mut();
            if let Some(p) = at {
                st.pointer = p;
            }
            let (px, py) = st.pointer;
            let zoom = |v: &mut View| v.zoom_at(px, py, (-notches * ZOOM_SPEED).exp());
            if st.mode == Mode::Pan { zoom(&mut st.view) } else { st.view.glide(zoom) }
            st.fit = false;
        }
        self.queue_draw();
        self.notify_changed(); // (the zoom is in the title)
        self.notify_view_changed();
    }

    /// The canvas size in pixels (width, height).
    pub fn canvas_size(&self) -> (i32, i32) {
        let st = self.imp().state.borrow();
        (st.doc.width(), st.doc.height())
    }

    /// The zoom as a percentage of the canvas just fitting the window (100 = it fits), for the
    /// title bar. None while the window has no size yet. Measured unrolled, so a roll does not change it.
    pub fn zoom_percent(&self) -> Option<f64> {
        let st = self.imp().state.borrow();
        let fit = st.upright_fit(self.width(), self.height());
        (self.width() > 0 && self.height() > 0 && fit.is_finite() && fit > 0.0).then(|| st.view.target().zoom / fit * 100.0)
    }

    /// The view's roll in degrees, clockwise, 0..360 (for the title bar's north arrow).
    pub fn view_angle(&self) -> f64 {
        self.imp().state.borrow().view.target().angle
    }

    /// Is the view mirrored left-right / top-bottom (for the title bar)?
    pub fn mirrored(&self) -> (bool, bool) {
        let st = self.imp().state.borrow();
        (st.view.flip_x, st.view.flip_y)
    }
}
