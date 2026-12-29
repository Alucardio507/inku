//! The document as a whole: undo/redo, saving state, and replacing it (open, new, resize).

use super::*;

impl InkCanvas {
    pub fn undo(&self) {
        inku_diag::actions::did("undo");
        if self.step_transform(false) {
            return;
        }
        let (changed, restacked) = {
            let mut st = self.state();
            let idle = st.mode == Mode::Idle; // (mid-stroke the history is locked: not "the end")
            let stamp = st.doc.render_structure_stamp();
            let changed = st.doc.undo();
            st.after_canvas_resize();
            let restacked = st.restacked(stamp);
            // The message comes as soon as the last step is undone, not on the next press.
            if changed {
                st.pulse_changes(false);
            }
            if (changed || idle) && !st.doc.can_undo() {
                let text = st.undo_limit_text();
                st.notice.say(text);
            }
            (changed, restacked)
        };
        self.after_history_step(changed, restacked);
    }

    /// After an undo / redo: redraw, and when it added or removed layers, let the layer list and
    /// the cursor know.
    pub(super) fn after_history_step(&self, changed: bool, restacked: bool) {
        if restacked {
            self.refresh_cursor();
        }
        if std::mem::take(&mut self.state().canvas_resized) {
            self.notify_view_changed();
        }
        self.queue_draw();
        if changed {
            self.notify_changed();
        }
        if restacked {
            self.notify_tool_changed();
        }
    }

    pub fn redo(&self) {
        inku_diag::actions::did("redo");
        if self.step_transform(true) {
            return;
        }
        let (changed, restacked) = {
            let mut st = self.state();
            let idle = st.mode == Mode::Idle;
            let stamp = st.doc.render_structure_stamp();
            let changed = st.doc.redo();
            st.after_canvas_resize();
            let restacked = st.restacked(stamp);
            if changed {
                st.pulse_changes(true);
            } else if idle {
                st.notice.say("Nothing more to redo");
            }
            (changed, restacked)
        };
        self.after_history_step(changed, restacked);
    }

    pub fn is_dirty(&self) -> bool {
        self.unsaved_state().is_some()
    }

    /// Which state the drawing is in, if that is not the one last saved.
    pub fn unsaved_state(&self) -> Option<u64> {
        let st = self.state_ref();
        Some(st.doc.state_id()).filter(|id| *id != st.saved_id)
    }

    /// Flatten the drawing onto white paper (for saving).
    pub fn export(&self) -> Export {
        let st = self.state_ref();
        let image = st.doc.snapshot_shared();
        let state_id = image.state_id();
        let document_id = image.document_id();
        Export { image, state_id, document_id }
    }

    pub fn mark_saved(&self, document_id: u64, state_id: u64) -> bool {
        let mut st = self.state();
        if st.doc.document_id() != document_id {
            return false; // a late save from a document that has since been replaced
        }
        st.saved_id = state_id;
        drop(st);
        self.notify_changed();
        trim_memory_soon(); // the flattened copy used for saving is gone now
        true
    }

    /// Replace the whole document. History starts fresh; the view is re-centred and upright.
    pub fn replace(&self, data: doc::StackData) {
        self.replace_doc(LayerStack::from_data(data), false);
    }

    /// Open a document (Ctrl+E): like `replace`, but the camera carries over: the roll and the
    /// mirrors stay as they were, and the new drawing is framed like the old one was (the same
    /// relative spot of the canvas in the middle of the window, at the same size relative to
    /// "fit"). A fitted view stays fitted.
    pub fn open_document(&self, data: doc::StackData) {
        self.replace_doc(LayerStack::from_data(data), true);
    }

    /// Ctrl+N / Ctrl+Shift+N: a clean, blank canvas, on `paper` (None: the colour set in Settings).
    /// Brush sizes are kept. With `keep_view` the camera carries over as in `open_document`
    /// (roll, mirrors, framing); without it the new canvas is upright and fitted (the
    /// benchmark, so no scenario inherits the last view).
    pub fn new_blank(&self, w: i32, h: i32, paper: Option<(u8, u8, u8)>, keep_view: bool) {
        let paper = paper.unwrap_or_else(crate::settings::paper_colour);
        self.replace_doc(LayerStack::with_paper(w, h, paper), keep_view);
    }

    pub(super) fn replace_doc(&self, doc: LayerStack, keep_view: bool) {
        inku_diag::actions::did(format!("a drawing of {}x{} px, {} layers", doc.width(), doc.height(), doc.layer_count()));
        {
            let mut st = self.state();
            let (w, h) = (self.width(), self.height());
            // How the old drawing was framed, as fractions of the canvas and of "fit", so the new
            // one can be framed alike whatever its size (`None`: fitted, or nothing to keep).
            st.view.settle();
            let framing = (keep_view && !st.framing.fitted && st.framing.ready && w > 0 && h > 0).then(|| {
                let (ow, oh) = (st.doc.width() as f64, st.doc.height() as f64);
                let (cx, cy) = st.view.to_canvas(w as f64 * 0.5, h as f64 * 0.5);
                (cx / ow, cy / oh, st.view.zoom / st.exact_fit(w, h))
            });
            // The old drawing (every tile, texture and undo patch) is freed right here.
            st.doc = doc;
            st.scene.tiles.clear();
            st.transform = None; // (its lifted pixels belonged to the old drawing)
            st.notice = Notice::default();
            st.pulses.clear();
            st.edges.clear();
            st.lasso.clear();
            st.sel_cache = None;
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            st.view.set_canvas(cw, ch); // zoom limits follow the canvas size
            if !keep_view {
                st.view.set_angle(0.0); // a new drawing opens upright
            }
            st.saved_id = st.doc.state_id();
            st.mode = Mode::Idle;
            st.stroke = None;
            st.stroke_writes = None;
            match framing {
                Some((u, v, rel)) => {
                    let fit = st.exact_fit(w, h);
                    st.view.zoom = (rel * fit).clamp(st.view.min_zoom, MAX_ZOOM);
                    st.view.pin(u * cw, v * ch, w as f64 * 0.5, h as f64 * 0.5);
                    st.framing.fitted = false;
                    st.framing.ready = true;
                    st.framing.size = (w, h);
                }
                None => st.fit_view(w, h), // fitted (keeping any roll and mirror when opening)
            }
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed(); // the largest brush follows the canvas size
        trim_memory_soon(); // give the old drawing's memory back to the OS
    }
}

/// Trim now, and again shortly after: GTK releases the old textures (and the render node that
/// still shows them) only once it has painted a frame without them.
fn trim_memory_soon() {
    use std::time::Duration;
    inku_diag::perf::trim_memory();
    gtk4::glib::timeout_add_local_once(Duration::from_millis(400), inku_diag::perf::trim_memory);
    gtk4::glib::timeout_add_local_once(Duration::from_millis(2500), inku_diag::perf::trim_memory);
}
