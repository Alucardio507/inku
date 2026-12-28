//! Drawing the canvas: the living background, the document on it (`inku_render::scene`), the value
//! view, the selection.

use super::*;

impl State {
    /// The canvas corners' radius on screen.
    pub(super) fn canvas_corner_radius(&self) -> f64 {
        corner_radius(&self.view, (self.doc.width() as f64, self.doc.height() as f64))
    }

    /// `draw_scene`, seen through the held-M value view: a colour matrix that keeps only the
    /// brightness, faded in and out by `HeldView::level`. Only what is shown changes.
    pub(super) fn draw_scene_valued(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        self.value_view.step(glib::monotonic_time());
        valued(snap, self.value_view.level, || self.draw_scene(snap, region));
    }

    /// The time the checker's breath is drawn at: the frame clock's for this frame.
    pub(super) fn checker_clock(&self) -> i64 {
        if self.frame_us != 0 { self.frame_us } else { glib::monotonic_time() }
    }

    pub(super) fn draw_scene(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        let (rx0, ry0, rx1, ry1) = region;
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());

        let screen = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);
        {
            // (The glow around the canvas is part of the background: it needs the canvas's place.)
            let (o, x, y) = (v.to_canvas(0.0, 0.0), v.to_canvas(1.0, 0.0), v.to_canvas(0.0, 1.0));
            let (a, b) = (v.to_screen(0.0, 0.0), v.to_screen(1.0, 0.0));
            let place = crate::backdrop::Placement {
                size: (rx1, ry1),
                scale: v.dpi,
                to_canvas: ([(x.0 - o.0) as f32, (x.1 - o.1) as f32, (y.0 - o.0) as f32, (y.1 - o.1) as f32], [o.0 as f32, o.1 as f32]),
                zoom: (b.0 - a.0).hypot(b.1 - a.1) as f32,
                canvas: (cw as f32, ch as f32),
                radius: self.canvas_corner_radius() as f32,
                // (Moving the view is no touch of what is behind it.)
                pointer: (self.inside && self.mode != Mode::Pan).then_some((self.pointer.0 as f32, self.pointer.1 as f32)),
                // (Resizing the brush locks the pointer in place: that is no press on anything.)
                pressed: !matches!(self.mode, Mode::Idle | Mode::Resize | Mode::Pan),
                presses: self.presses,
            };
            self.backdrop.step(self.frame_us, &place, self.mode != Mode::Idle, &self.doc);
        }
        if !self.backdrop.append(snap, &screen) {
            snap.append_color(&gdk::RGBA::new(BACKDROP.0, BACKDROP.1, BACKDROP.2, 1.0), &screen);
        }
        // The layers merged first (exact at every zoom). A layer changing as a whole every frame
        // (under a floating transform, an effect's preview) shows on its own meanwhile, between
        // the merged layers below and above it.
        let live: Vec<usize> = if self.transform.is_some() {
            vec![self.doc.active_index()]
        } else if self.effect_active {
            let ids: Vec<u64> = self.effect_bases.iter().map(|(id, _)| *id).collect();
            (0..self.doc.layer_count()).filter(|&i| self.doc.layer_id(i).is_some_and(|id| ids.contains(&id))).collect()
        } else {
            Vec::new()
        };
        let shown = Shown {
            view: v,
            region,
            fill: TRANSPARENT,
            checker: level_fade(checker_level(self.checker_clock())),
            behind: (BACKDROP, self.backdrop.texture()),
            live: &live,
            floating: self.transform.as_ref().map(|t| floating(t, v.zoom, self.scene.filter)),
        };
        self.scene.draw(snap, &mut self.doc, &shown);
        self.draw_selection(snap);
        self.draw_transform_glint(snap);
        // (Last: the background's pictures went with a fenced frame above, or go now.)
        self.backdrop.flush();
    }
}

impl InkCanvas {
    /// M held (or let go): show the canvas as values only, fading in (or out). A way of looking only.
    pub fn set_value_view(&self, held: bool) {
        {
            let mut st = self.state();
            if st.value_view.held == held {
                return;
            }
            st.value_view.held = held;
        }
        self.queue_draw();
    }
}
