//! A layer effect on the canvas: its live preview, the centre handle, finishing or
//! restoring.

use super::*;

impl State {
    /// The effect's centre handle follows the pointer (kept on the canvas).
    pub(super) fn centre_drag(&mut self, x: f64, y: f64) {
        let (cx, cy) = self.view.to_canvas(x, y);
        let (w, h) = (self.doc.width().max(1) as f64, self.doc.height().max(1) as f64);
        let c = ((cx / w).clamp(0.0, 1.0), (cy / h).clamp(0.0, 1.0));
        if self.effect_centre != Some(c) {
            self.effect_centre = Some(c);
            self.centre_moved = Some(c);
        }
    }

    /// The effect's centre handle: a ring with a dot and four short arms, dark-edged so it reads
    /// on any picture. Brighter while it is being dragged.
    pub(super) fn draw_effect_centre(&self, snap: &gtk::Snapshot) {
        let Some((u, v)) = self.effect_centre else { return };
        if !self.effect_active {
            return;
        }
        let (w, h) = (self.doc.width() as f64, self.doc.height() as f64);
        let (x, y) = self.view.to_screen(u * w, v * h);
        let (x, y) = (x as f32, y as f32);
        let active = self.mode == Mode::Centre;
        let white = gdk::RGBA::new(1.0, 1.0, 1.0, if active { 1.0 } else { 0.9 });
        let dark = gdk::RGBA::new(0.0, 0.0, 0.0, 0.55);
        let accent = gdk::RGBA::new(ACCENT.0, ACCENT.1, ACCENT.2, 1.0);
        let ring = |rad: f32, width: f32, c: &gdk::RGBA| {
            let outer = rad + width * 0.5;
            let r = graphene::Rect::new(x - outer, y - outer, 2.0 * outer, 2.0 * outer);
            snap.append_border(&gsk::RoundedRect::from_rect(r, outer), &[width; 4], &[*c, *c, *c, *c]);
        };
        let rad = if active { 12.0 } else { 10.0 };
        ring(rad, 4.0, &dark);
        ring(rad, 2.0, if active { &accent } else { &white });
        // Arms: from just outside the ring, outwards (dark under, light on top).
        let (a0, a1) = (rad + 3.0, rad + 11.0);
        for (dx, dy) in [(1.0f32, 0.0f32), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)] {
            let arm = |thick: f32, c: &gdk::RGBA| {
                let (x0, x1) = (x + dx * a0, x + dx * a1);
                let (y0, y1) = (y + dy * a0, y + dy * a1);
                let r = graphene::Rect::new(
                    x0.min(x1) - thick * 0.5,
                    y0.min(y1) - thick * 0.5,
                    (x1 - x0).abs() + thick,
                    (y1 - y0).abs() + thick,
                );
                snap.append_color(c, &r);
            };
            arm(4.0, &dark);
            arm(2.0, &white);
        }
        rounded(snap, graphene::Rect::new(x - 3.0, y - 3.0, 6.0, 6.0), 3.0, &dark);
        rounded(snap, graphene::Rect::new(x - 2.0, y - 2.0, 4.0, 4.0), 2.0, &white);
    }
}

impl InkCanvas {
    /// An effect starts on the layer with this id: returns a copy of its pixels (width, height,
    /// premultiplied) to work on elsewhere, and locks the canvas against drawing until
    /// `effect_finish`. `None`, with a short notice, while a stroke or transform is going on, or
    /// if the layer is gone or locked, or another effect is already running.
    pub fn effect_begin(&self, layer_id: u64) -> Option<(usize, usize, Vec<u32>)> {
        let mut st = self.imp().state.borrow_mut();
        if st.effect_active {
            return None;
        }
        if st.mode != Mode::Idle || st.transform.is_some() {
            st.say("Finish what you are doing first");
            return None;
        }
        let Some(index) = st.doc.index_of(layer_id) else {
            st.say("That layer is gone");
            return None;
        };
        let snapshot = match st.doc.layer_pixels(index) {
            Ok(snapshot) => snapshot,
            Err(why) => {
                st.say(why);
                return None;
            }
        };
        if st.doc.select_layer(index) {
            st.sel_cache = None; // selections are stored per layer
            st.picking = false;
        }
        st.effect_active = true;
        st.effect_base = st.doc.layer_preview_base(index).map(std::sync::Arc::new);
        drop(st);
        self.notify_changed();
        self.notify_tool_changed();
        Some(snapshot)
    }

    /// Shows an effect's result on the layer (a preview: nothing is kept until `effect_finish`).
    pub fn effect_show(&self, layer_id: u64, pixels: &[u32]) {
        let prepared = self.effect_base(layer_id).and_then(|base| base.prepare(pixels));
        let shown = {
            let mut st = self.imp().state.borrow_mut();
            let Some(index) = st.doc.index_of(layer_id) else { return };
            if !st.effect_active {
                return;
            }
            let fast = match (prepared, st.effect_base.clone()) {
                (Some(prep), Some(base)) => st.doc.preview_layer_prepared(index, &base, prep),
                _ => false,
            };
            fast || st.doc.preview_layer_pixels(index, pixels)
        };
        if shown {
            self.queue_draw();
            self.notify_preview_changed();
        }
    }

    /// What the running effect's previews of this layer are put together against, so a worker
    /// thread can do it (`PreviewBase::prepare`, then `effect_show_prepared`).
    pub fn effect_base(&self, layer_id: u64) -> Option<std::sync::Arc<crate::doc::PreviewBase>> {
        let st = self.imp().state.borrow();
        st.doc.index_of(layer_id)?;
        st.effect_base.clone()
    }

    /// `effect_show` for a preview already put together against `effect_base`: the UI thread only
    /// swaps tiles. If the layer is no longer what the base was, falls back to writing `pixels`
    /// (with `None`, nothing is shown). True if it was shown.
    pub fn effect_show_prepared(&self, layer_id: u64, prep: crate::doc::PreparedPixels, pixels: Option<&[u32]>) -> bool {
        let shown = {
            let mut st = self.imp().state.borrow_mut();
            let Some(index) = st.doc.index_of(layer_id) else { return false };
            let Some(base) = st.effect_base.clone().filter(|_| st.effect_active) else { return false };
            st.doc.preview_layer_prepared(index, &base, prep)
                || pixels.is_some_and(|px| st.doc.preview_layer_pixels(index, px))
        };
        if shown {
            self.queue_draw();
            self.notify_preview_changed();
        }
        shown
    }

    /// Shows the layer as it was before the effect.
    pub fn effect_restore(&self, layer_id: u64) {
        {
            let mut st = self.imp().state.borrow_mut();
            let Some(index) = st.doc.index_of(layer_id) else { return };
            st.doc.finish_layer_preview(index, false);
        }
        self.queue_draw();
        self.notify_preview_changed();
    }

    /// Puts the preview aside and shows the layer as it was before the effect (the preview
    /// button held). The preview comes back with `effect_show_prepared`; `None` if none was shown.
    pub fn effect_hide(&self, layer_id: u64) -> Option<crate::doc::PreparedPixels> {
        let prep = {
            let st = self.imp().state.borrow();
            let index = st.doc.index_of(layer_id)?;
            st.doc.layer_open_preview(index)
        };
        self.effect_restore(layer_id);
        prep
    }

    /// The effect is over. With `keep` what is shown becomes one undo step (true if the picture
    /// changed); otherwise the layer goes back to how it was. The canvas can be drawn on again.
    pub fn effect_finish(&self, layer_id: u64, keep: bool) -> bool {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            let changed = match st.doc.index_of(layer_id) {
                Some(index) => st.doc.finish_layer_preview(index, keep),
                None => false,
            };
            st.effect_active = false;
            st.effect_base = None;
            st.effect_centre = None;
            if keep && !changed {
                st.say("The effect changed nothing");
            }
            changed
        };
        self.refresh_cursor();
        self.queue_draw();
        if changed {
            self.notify_changed();
        }
        self.notify_tool_changed();
        changed
    }

    /// The effect being set up has a centre at (u, v), fractions of the canvas (`None`: it has
    /// none, or the setting that uses it is not picked). A handle shows there for the pen or mouse.
    pub fn set_effect_centre(&self, centre: Option<(f64, f64)>) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            let centre = centre.filter(|_| st.effect_active);
            let changed = st.effect_centre != centre;
            if st.mode != Mode::Centre {
                st.effect_centre = centre; // (mid-drag, the handle is the source of truth)
            }
            changed
        };
        if changed {
            self.refresh_cursor();
            self.queue_draw();
        }
    }

    /// Be told when the effect's centre handle is dragged (fractions of the canvas). One listener.
    pub fn connect_effect_centre(&self, f: Option<Rc<dyn Fn(f64, f64)>>) {
        *self.imp().on_effect_centre.borrow_mut() = f;
    }

    /// An effect is being set up: the drawing is locked until it is applied or cancelled.
    pub fn is_effect_active(&self) -> bool {
        self.imp().state.borrow().effect_active
    }
}
