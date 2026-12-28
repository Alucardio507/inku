//! Moving the view: zoom, roll, flip, reset and fit.

use super::*;

impl InkCanvas {
    /// Home: roll back to upright and fit the whole canvas in the window.
    pub fn reset_view(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            let size = (self.width(), self.height());
            let canvas = (st.doc.width() as f64, st.doc.height() as f64);
            let st = &mut *st;
            st.framing.reset(&mut st.view, canvas, size);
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
            let canvas = (st.doc.width() as f64, st.doc.height() as f64);
            let pointer = (st.inside || at.is_some()).then_some(st.pointer);
            let (held, st) = (st.mode == Mode::Pan, &mut *st);
            st.framing.turn(&mut st.view, held, |v| {
                let around = pivot(v, pointer, canvas);
                roll_wheel(v, notches, around);
            });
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
            let (px, py) = pivot(&st.view, st.inside.then_some(st.pointer), (cw, ch));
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
            let (held, pointer, st) = (st.mode == Mode::Pan, st.pointer, &mut *st);
            st.framing.turn(&mut st.view, held, |v| zoom_wheel(v, notches, pointer));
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

    /// Where the view stands, for the title bar: its roll, zoom and mirrors.
    pub fn view_readout(&self) -> String {
        let st = self.imp().state.borrow();
        readout(&st.view, (st.doc.width() as f64, st.doc.height() as f64), (self.width(), self.height()))
    }
}
