//! Layer operations and the previews the dock shows (layer thumbnails, the navigator).

use super::*;

impl InkCanvas {
    /// Current layer stack, in bottom-to-top order.
    pub fn layers(&self) -> Vec<LayerInfo> {
        self.imp().state.borrow().doc.layers()
    }

    /// Cheap revision token for an individual cropped layer preview.
    pub fn layer_preview_stamp(&self, index: usize) -> Option<u64> {
        self.imp().state.borrow().doc.layer_preview_stamp(index)
    }

    /// Premultiplied RGBA thumbnail cropped to the non-transparent bounds of one layer.
    pub fn layer_preview(&self, index: usize, max_w: u32, max_h: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.imp().state.borrow().doc.layer_thumbnail(index, max_w, max_h)
    }

    /// Revision token for the whole-canvas navigator thumbnail.
    pub fn navigator_preview_stamp(&self) -> u64 {
        self.imp().state.borrow().doc.composite_stamp()
    }

    /// The visible composite, sampled into a small image while preserving the document's aspect ratio.
    /// Pixels are premultiplied RGBA8 and can be drawn directly by the dock's thumbnail helper.
    pub fn navigator_preview(&self, max_w: u32, max_h: u32) -> Option<(u64, u32, u32, Vec<u8>)> {
        if max_w == 0 || max_h == 0 {
            return None;
        }
        let st = self.imp().state.borrow();
        let (cw, ch) = (st.doc.width().max(1) as f64, st.doc.height().max(1) as f64);
        let scale = (max_w as f64 / cw).min(max_h as f64 / ch);
        let out_w = ((cw * scale).round() as u32).clamp(1, max_w);
        let out_h = ((ch * scale).round() as u32).clamp(1, max_h);
        let sample = st.doc.sample_area(out_w as usize, out_h as usize, 2, move |x, y| {
            ((x + 0.5) * cw / out_w as f64, (y + 0.5) * ch / out_h as f64)
        });
        Some((st.doc.composite_stamp(), out_w, out_h, sample))
    }

    /// The visible portion of the canvas in normalized document coordinates. A rotated or
    /// mirrored view is represented by its clipped axis-aligned bounds, which is enough to show
    /// where the viewport sits in the navigator.
    pub fn navigator_viewport(&self) -> Option<(f64, f64, f64, f64)> {
        let st = self.imp().state.borrow();
        let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
        if cw <= 0.0 || ch <= 0.0 {
            return None;
        }
        let (vw, vh) = (self.width().max(1) as f64, self.height().max(1) as f64);
        let v = st.view.target(); // (where a glide is going: the navigator is not redrawn per frame)
        let corners = [
            v.to_canvas(0.0, 0.0),
            v.to_canvas(vw, 0.0),
            v.to_canvas(0.0, vh),
            v.to_canvas(vw, vh),
        ];
        let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (x, y) in corners {
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
        x0 = x0.clamp(0.0, cw);
        y0 = y0.clamp(0.0, ch);
        x1 = x1.clamp(0.0, cw);
        y1 = y1.clamp(0.0, ch);
        (x1 > x0 && y1 > y0).then_some((x0 / cw, y0 / ch, (x1 - x0) / cw, (y1 - y0) / ch))
    }

    pub fn add_layer(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return; // the layer being drawn on must not change under a stroke or a transform
            }
            st.doc.add_layer();
            st.sel_cache = None; // selections are stored per layer
            st.picking = false;
        }
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    /// A copy of a layer, right above it, selected; of every picked layer if it is picked.
    pub fn duplicate_layer(&self, index: usize) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return; // the layer being drawn on must not change under a stroke or a transform
            }
            let targets = st.doc.targets(index);
            if !st.doc.duplicate_layers(&targets) {
                return;
            }
            st.sel_cache = None; // selections are stored per layer
            st.picking = false;
        }
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    pub fn select_layer(&self, index: usize) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                false
            } else if st.doc.select_layer(index) {
                st.sel_cache = None; // selections are stored per layer
                st.picking = false;
                true
            } else {
                false
            }
        };
        if changed {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_changed(); // (the layer's name is in the title)
            self.notify_tool_changed();
        }
    }

    /// How many layers the layer list's operations on the row at `index` act on (see `LayerStack::targets`).
    pub fn layer_targets(&self, index: usize) -> usize {
        self.imp().state.borrow().doc.targets(index).len()
    }

    /// Ctrl+click on a layer row: pick it too, or let it go (`range`, Shift+click: pick the run
    /// from the selected layer to it). See `LayerStack::pick_layer`.
    pub fn pick_layer(&self, index: usize, range: bool) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                false
            } else if if range { st.doc.pick_range(index) } else { st.doc.pick_layer(index) } {
                st.sel_cache = None; // selections are stored per layer
                st.picking = false;
                true
            } else {
                false
            }
        };
        if changed {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Select a layer without letting the other picked layers go (`LayerStack::focus_layer`).
    pub fn focus_layer(&self, index: usize) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                false
            } else if st.doc.focus_layer(index) {
                st.sel_cache = None; // selections are stored per layer
                st.picking = false;
                true
            } else {
                false
            }
        };
        if changed {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Show or hide a layer, or every picked layer if it is picked.
    pub fn set_layer_visible(&self, index: usize, visible: bool) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            let targets = st.doc.targets(index);
            st.doc.set_layers_visible(&targets, visible)
        };
        if changed {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Drag a layer row to `to`; a picked row takes every picked layer along (`LayerStack::move_picked`).
    pub fn move_layer(&self, from: usize, to: usize) {
        if self.imp().state.borrow_mut().doc.move_picked(from, to) {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    pub fn delete_layer(&self, index: usize) {
        let deleted = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                false
            } else if let targets = st.doc.targets(index)
                && st.doc.delete_layers(&targets) {
                st.sel_cache = None; // the selected layer may have changed
                true
            } else {
                false
            }
        };
        if deleted {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Merge a layer into the one below it (see `LayerStack::merge_down`), or with `all`, it
    /// and every layer below it into one (`LayerStack::merge_all_down`).
    pub fn merge_layer_down(&self, index: usize, all: bool) {
        let merged = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return; // the layer being drawn on must not change under a stroke or a transform
            }
            let result = if all { st.doc.merge_all_down(index) } else { st.doc.merge_down(index) };
            match result {
                Ok(()) => {
                    st.sel_cache = None; // selections are stored per layer
                    st.picking = false;
                    true
                }
                Err(why) => {
                    st.say(why);
                    false
                }
            }
        };
        self.queue_draw();
        if merged {
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Merge every picked layer into one (see `LayerStack::merge_layers`).
    pub fn merge_picked_layers(&self) {
        let merged = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return; // the layer being drawn on must not change under a stroke or a transform
            }
            let picked = st.doc.picked_indices();
            match st.doc.merge_layers(&picked) {
                Ok(()) => {
                    st.sel_cache = None; // selections are stored per layer
                    st.picking = false;
                    true
                }
                Err(why) => {
                    st.say(why);
                    false
                }
            }
        };
        self.queue_draw();
        if merged {
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// A layer drag or rename is over: the next one is its own undo step.
    pub fn seal_layer_edit(&self) {
        self.imp().state.borrow_mut().doc.seal_layer_edit();
    }

    pub fn rename_layer(&self, index: usize, name: &str) {
        if self.imp().state.borrow_mut().doc.rename_layer(index, name) {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Invert a layer's colours, or every picked layer's if it is picked.
    pub fn invert_layer(&self, index: usize) {
        let targets = self.imp().state.borrow().doc.targets(index);
        if targets.iter().any(|&i| self.refuse_hidden(i)) {
            return;
        }
        if self.imp().state.borrow_mut().doc.invert_layers(&targets) {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Paint the whole layer in the current colour, each pixel keeping its own opacity.
    /// (Every picked layer if it is picked.)
    pub fn recolor_layer(&self, index: usize) {
        let targets = self.imp().state.borrow().doc.targets(index);
        if targets.iter().any(|&i| self.refuse_hidden(i)) {
            return;
        }
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            let rgb = st.color;
            st.doc.recolor_layers(&targets, rgb)
        };
        if changed {
            self.queue_draw();
            self.notify_changed();
            self.notify_tool_changed();
        }
    }

    /// Name of the selected layer, if there is one (for the title bar).
    pub fn active_layer_name(&self) -> Option<String> {
        self.layers().into_iter().find(|l| l.selected).map(|l| l.name).filter(|n| !n.trim().is_empty())
    }
}
