//! A layer effect on the canvas: its live preview, the centre handle, finishing or
//! restoring.

use super::*;

impl State {
    /// The effect's centre handle follows the pointer, off the canvas too (as far as its
    /// settings go).
    pub(super) fn centre_drag(&mut self, x: f64, y: f64) {
        let (cx, cy) = self.view.to_canvas(x, y);
        let (w, h) = (self.doc.width().max(1) as f64, self.doc.height().max(1) as f64);
        let reach = |v: f64| v.clamp(inku_fx::CENTRE_REACH.0 / 100.0, inku_fx::CENTRE_REACH.1 / 100.0);
        let c = (reach(cx / w), reach(cy / h));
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
        let accent = crate::theme::rgba(crate::theme::now().lit, 1.0);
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

/// A preview put aside while the preview button is held (`InkCanvas::effect_hide`).
pub enum EffectAside {
    /// Its tiles, put together against the effect's base.
    Prepared(inku_doc::PreparedPixels),
    /// Made on the GPU: the canvas keeps it.
    Gpu,
}

impl State {
    /// The layer with this id is shown as the document has it: its effect preview made on the
    /// GPU, if any, is dropped.
    fn drop_gpu_preview(&mut self, layer_id: u64) {
        self.scene.tiles.clear_effect(layer_id);
        self.effect_gpu.retain(|(id, _)| *id != layer_id);
    }

    /// What the running effect's previews of the layer with this id are put together against.
    fn base_of(&self, layer_id: u64) -> Option<std::sync::Arc<inku_doc::PreviewBase>> {
        self.effect_bases.iter().find(|(id, _)| *id == layer_id).map(|(_, b)| b.clone())
    }
}

impl InkCanvas {
    /// An effect starts on the layer with this id: returns a copy of its pixels (width, height,
    /// premultiplied) to work on elsewhere, and locks the canvas against drawing until
    /// `effect_finish`. `None`, with a short notice, while a stroke or transform is going on, or
    /// if the layer is gone or locked, or another effect is already running.
    pub fn effect_begin(&self, layer_id: u64) -> Option<(usize, usize, Vec<u32>)> {
        self.effect_begin_layers(layer_id, false).map(|(w, h, mut layers)| (w, h, layers.remove(0).1))
    }

    /// `effect_begin`, and with `together` on every picked layer if this one is picked: a copy
    /// of each one's pixels (by layer id, this one first). `None` if any of them cannot take it.
    pub fn effect_begin_layers(&self, layer_id: u64, together: bool) -> Option<(usize, usize, Vec<(u64, Vec<u32>)>)> {
        let mut st = self.state();
        if st.effect_active {
            return None;
        }
        if st.mode != Mode::Idle || st.transform.is_some() {
            st.notice.say("Finish what you are doing first");
            return None;
        }
        let Some(index) = st.doc.index_of(layer_id) else {
            st.notice.say("That layer is gone");
            return None;
        };
        let mut targets = if together { st.doc.targets(index) } else { vec![index] };
        targets.sort_by_key(|&i| i != index); // (this one first)
        let mut layers = Vec::with_capacity(targets.len());
        let mut size = (0, 0);
        for &i in &targets {
            match st.doc.layer_pixels(i) {
                Ok((w, h, px)) => {
                    size = (w, h);
                    layers.push((st.doc.layers()[i].id, px));
                }
                Err(why) => {
                    st.notice.say(why);
                    return None;
                }
            }
        }
        if targets.len() > 1 {
            st.doc.focus_layer(index);
        } else {
            st.doc.select_layer(index);
        }
        st.sel_cache = None; // selections are stored per layer
        st.picking = false;
        st.effect_active = true;
        st.effect_bases = targets
            .iter()
            .zip(&layers)
            .filter_map(|(&i, (id, _))| st.doc.layer_preview_base(i).map(|b| (*id, std::sync::Arc::new(b))))
            .collect();
        drop(st);
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
        Some((size.0, size.1, layers))
    }

    /// Shows an effect's result on the layer (a preview: nothing is kept until `effect_finish`).
    pub fn effect_show(&self, layer_id: u64, pixels: &[u32]) {
        let prepared = self.effect_base(layer_id).and_then(|base| base.prepare(pixels));
        let shown = {
            let mut st = self.state();
            let Some(index) = st.doc.index_of(layer_id) else { return };
            if !st.effect_active {
                return;
            }
            let fast = match (prepared, st.base_of(layer_id)) {
                (Some(prep), Some(base)) => st.doc.preview_layer_prepared(index, &base, prep),
                _ => false,
            };
            st.drop_gpu_preview(layer_id);
            fast || st.doc.preview_layer_pixels(index, pixels)
        };
        if shown {
            self.queue_draw();
            self.notify_preview_changed();
        }
    }

    /// What the running effect's previews of this layer are put together against, so a worker
    /// thread can do it (`PreviewBase::prepare`, then `effect_show_prepared`).
    pub fn effect_base(&self, layer_id: u64) -> Option<std::sync::Arc<inku_doc::PreviewBase>> {
        let st = self.state_ref();
        st.doc.index_of(layer_id)?;
        st.base_of(layer_id)
    }

    /// `effect_show` for a preview already put together against `effect_base`: the UI thread only
    /// swaps tiles. If the layer is no longer what the base was, falls back to writing `pixels`
    /// (with `None`, nothing is shown). True if it was shown.
    pub fn effect_show_prepared(&self, layer_id: u64, prep: inku_doc::PreparedPixels, pixels: Option<&[u32]>) -> bool {
        let shown = {
            let mut st = self.state();
            let Some(index) = st.doc.index_of(layer_id) else { return false };
            let Some(base) = st.base_of(layer_id).filter(|_| st.effect_active) else { return false };
            st.drop_gpu_preview(layer_id);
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
            let mut st = self.state();
            let Some(index) = st.doc.index_of(layer_id) else { return };
            st.drop_gpu_preview(layer_id);
            st.doc.finish_layer_preview(index, false);
        }
        self.queue_draw();
        self.notify_preview_changed();
    }

    /// Puts the preview aside and shows the layer as it was before the effect (the preview
    /// button held). The preview comes back with `effect_show_aside`; `None` if none was shown.
    pub fn effect_hide(&self, layer_id: u64) -> Option<EffectAside> {
        {
            let mut st = self.state();
            if st.scene.tiles.hide_effect(layer_id) {
                drop(st);
                self.queue_draw();
                self.notify_preview_changed();
                return Some(EffectAside::Gpu);
            }
        }
        let prep = {
            let st = self.state_ref();
            let index = st.doc.index_of(layer_id)?;
            st.doc.layer_open_preview(index)
        };
        self.effect_restore(layer_id);
        prep.map(EffectAside::Prepared)
    }

    /// A preview `effect_hide` put aside is shown again. True if it was.
    pub fn effect_show_aside(&self, layer_id: u64, aside: EffectAside) -> bool {
        match aside {
            EffectAside::Prepared(prep) => self.effect_show_prepared(layer_id, prep, None),
            EffectAside::Gpu => {
                let shown = self.state().scene.tiles.unhide_effect(layer_id);
                if shown {
                    self.queue_draw();
                    self.notify_preview_changed();
                }
                shown
            }
        }
    }

    /// The layer with this id (an effect begun on it) as one picture on the GPU, for
    /// `inku_fx::run_on_device`: its previews then never leave the GPU (`effect_show_gpu`).
    /// `None` without the GPU canvas, with a selection (a preview changes only what is
    /// selected: put together on the CPU), or with `INKU_GPU_EFFECTS=0`.
    pub fn effect_gpu_input(&self, layer_id: u64) -> Option<wgpu::Buffer> {
        if !inku_diag::flags::GPU_EFFECTS.on() {
            return None;
        }
        let mut st = self.state();
        let st = &mut *st;
        if !st.effect_active || !st.scene.tiles.gpu_active() || !st.base_of(layer_id)?.selects_all() {
            return None;
        }
        let index = st.doc.index_of(layer_id)?;
        st.scene.tiles.effect_input(&st.doc, index)
    }

    /// Shows an effect's result made on the GPU from `effect_gpu_input` (a preview: nothing is
    /// kept until `effect_finish`; kept, it is read back then). False if it cannot be shown.
    pub fn effect_show_gpu(&self, layer_id: u64, result: wgpu::Buffer) -> bool {
        let shown = {
            let mut st = self.state();
            let st = &mut *st;
            let Some(index) = st.doc.index_of(layer_id).filter(|_| st.effect_active) else { return false };
            // (A preview put together on the CPU before: the document is the original again.)
            st.doc.finish_layer_preview(index, false);
            let shown = st.scene.tiles.show_effect(&st.doc, index, &result);
            st.effect_gpu.retain(|(id, _)| *id != layer_id);
            if shown {
                st.effect_gpu.push((layer_id, result));
            }
            shown
        };
        if shown {
            self.queue_draw();
            self.notify_preview_changed();
        }
        shown
    }

    /// The effect is over. With `keep` what is shown becomes one undo step (true if the picture
    /// changed); otherwise the layer goes back to how it was. The canvas can be drawn on again.
    pub fn effect_finish(&self, layer_id: u64, keep: bool) -> bool {
        self.effect_finish_layers(&[layer_id], keep)
    }

    /// `effect_finish` for every layer of an effect begun with `effect_begin_layers`: kept, they
    /// are one undo step together.
    pub fn effect_finish_layers(&self, layer_ids: &[u64], keep: bool) -> bool {
        inku_diag::actions::did(if keep { "keep the effect" } else { "drop the effect" });
        let changed = {
            let mut st = self.state();
            let indices: Vec<usize> = layer_ids.iter().filter_map(|&id| st.doc.index_of(id)).collect();
            // A preview shown from the GPU that is kept is read back into the layer first.
            for (id, result) in std::mem::take(&mut st.effect_gpu) {
                let shown = st.scene.tiles.shows_effect(id) || keep && st.scene.tiles.unhide_effect(id);
                st.scene.tiles.clear_effect(id);
                let Some(index) = st.doc.index_of(id).filter(|_| keep && shown) else { continue };
                let pixels = inku_gpu::shared_context().and_then(|context| inku_gpu::util::read_buffer(&context, &result));
                let (w, h) = (st.doc.width() as usize, st.doc.height() as usize);
                match pixels.filter(|bytes| bytes.len() >= w * h * 4) {
                    Some(bytes) => {
                        let px: Vec<u32> = bytes[..w * h * 4].as_chunks::<4>().0.iter().map(|b| u32::from_ne_bytes(*b)).collect();
                        st.doc.preview_layer_pixels(index, &px);
                    }
                    None => st.notice.say("The effect could not be read back from the GPU; nothing was changed"),
                }
            }
            for &id in layer_ids {
                st.scene.tiles.clear_effect(id);
            }
            let changed = st.doc.finish_layer_previews(&indices, keep);
            st.effect_active = false;
            st.effect_bases.clear();
            st.effect_centre = None;
            if keep && !changed {
                st.notice.say("The effect changed nothing");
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
            let mut st = self.state();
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
        self.state_ref().effect_active
    }
}
