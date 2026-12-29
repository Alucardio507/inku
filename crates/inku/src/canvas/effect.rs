//! A layer effect on the canvas: its live preview, the centre handle, finishing or
//! restoring.

use super::*;
use inku_core::compute::CancellationToken;
use std::sync::{Arc, OnceLock};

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
        if !self.effect_active() {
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

/// A layer an effect works on, as the effect found it: what a worker thread needs to work it out.
#[derive(Clone)]
pub(crate) struct EffectLayer {
    pub(super) id: u64,
    base: Arc<inku_doc::PreviewBase>,
    /// Its pixels, put together from its tiles by the first run that needs them here.
    pixels: Arc<OnceLock<Vec<u32>>>,
    /// Its pixels on the GPU: previews are then worked out and shown without leaving it. None
    /// without the GPU canvas, with a selection (a preview changes only what is selected: put
    /// together on the CPU), or with `INKU_GPU_EFFECTS=0`.
    device: Option<wgpu::Buffer>,
    /// The result shown from the GPU, read back if it is kept.
    shown: Option<wgpu::Buffer>,
}

/// An effect's result on one layer: the tiles it changes, or the whole picture on the GPU.
pub(crate) enum EffectPreview {
    Tiles(inku_doc::PreparedPixels),
    Gpu(wgpu::Buffer),
}

/// An effect's result, by layer id.
pub(crate) type Previews = Vec<(u64, EffectPreview)>;

impl EffectLayer {
    pub(crate) fn pixels(&self) -> &[u32] {
        self.pixels.get_or_init(|| {
            let (w, h) = self.base.size();
            let mut px = vec![0; w * h];
            self.base.read_into(&mut px);
            px
        })
    }

    fn run(&self, kind: inku_fx::EffectKind, params: &inku_fx::Params, token: &CancellationToken) -> Result<EffectPreview, String> {
        let (w, h) = self.base.size();
        if token.is_cancelled() {
            return Err("cancelled".into());
        }
        if let Some(result) = self.device.as_ref().and_then(|input| inku_fx::gpu_fx::run_on_device(kind, params, w, h, input)) {
            return Ok(EffectPreview::Gpu(result));
        }
        let pixels = kind.run_cancellable(params, w, h, inku_fx::pooled_copy(self.pixels()), token)?;
        let tiles = self.base.prepare(&pixels).ok_or("the effect changed the picture's size")?;
        inku_fx::recycle(pixels);
        Ok(EffectPreview::Tiles(tiles))
    }
}

/// Works an effect out on each of `layers` in turn (on a worker thread).
pub(crate) fn run_effect(layers: &[EffectLayer], kind: inku_fx::EffectKind, params: &inku_fx::Params, token: &CancellationToken) -> Result<Previews, String> {
    layers.iter().map(|layer| Ok((layer.id, layer.run(kind, params, token)?))).collect()
}

impl State {
    /// An effect is being set up: nothing may draw.
    pub(super) fn effect_active(&self) -> bool {
        !self.effect_layers.is_empty()
    }
}

impl InkCanvas {
    /// An effect starts on the layer with this id, `together` with every other picked layer if
    /// this one is picked. The canvas is locked against drawing until `effect_finish`. False,
    /// with a short notice, while a stroke or transform is going on, or if a layer is gone,
    /// locked or hidden, or another effect is already running.
    pub(crate) fn effect_begin(&self, layer_id: u64, together: bool) -> bool {
        {
            let mut st = self.state();
            let st = &mut *st;
            if st.effect_active() {
                return false;
            }
            if st.mode != Mode::Idle || st.transform.is_some() {
                st.notice.say("Finish what you are doing first");
                return false;
            }
            let Some(index) = st.doc.index_of(layer_id) else {
                st.notice.say("That layer is gone");
                return false;
            };
            let targets = if together { st.doc.targets(index) } else { vec![index] };
            let bases: Result<Vec<_>, _> = targets.iter().map(|&i| st.doc.layer_preview_base(i)).collect();
            let bases = match bases {
                Ok(bases) => bases,
                Err(why) => {
                    st.notice.say(why);
                    return false;
                }
            };
            if targets.len() > 1 {
                st.doc.focus_layer(index);
            } else {
                st.doc.select_layer(index);
            }
            st.sel_cache = None; // selections are stored per layer
            st.picking = false;
            let on_gpu = inku_diag::flags::GPU_EFFECTS.on() && st.scene.tiles.gpu_active();
            for (i, base) in targets.into_iter().zip(bases) {
                let device = if on_gpu && base.selects_all() { st.scene.tiles.effect_input(&st.doc, i) } else { None };
                st.effect_layers.push(EffectLayer { id: st.doc.layers()[i].id, base: Arc::new(base), pixels: Default::default(), device, shown: None });
            }
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
        true
    }

    /// The running effect's layers, for `run_effect`; without `device`, to be worked out on their
    /// pixels (what is kept: the document takes them).
    pub(crate) fn effect_layers(&self, device: bool) -> Vec<EffectLayer> {
        let mut layers = self.state_ref().effect_layers.clone();
        if !device {
            layers.iter_mut().for_each(|layer| layer.device = None);
        }
        layers
    }

    /// Shows an effect's result on its layers (nothing is kept until `effect_finish`): only tiles
    /// are swapped, or pictures copied on the GPU. False if one could not be shown from the GPU:
    /// it is then worked out on the pixels from now on.
    pub(crate) fn effect_show(&self, previews: Previews) -> bool {
        let mut all = true;
        {
            let mut st = self.state();
            let st = &mut *st;
            for (id, preview) in previews {
                let (Some(index), Some(layer)) = (st.doc.index_of(id), st.effect_layers.iter_mut().find(|layer| layer.id == id)) else { continue };
                layer.shown = None;
                match preview {
                    EffectPreview::Gpu(result) => {
                        // (A preview put together on the CPU before: the document is the original again.)
                        st.doc.finish_layer_preview(index, false);
                        if st.scene.tiles.show_effect(&st.doc, index, &result) {
                            layer.shown = Some(result);
                        } else {
                            layer.device = None;
                            all = false;
                        }
                    }
                    EffectPreview::Tiles(tiles) => {
                        st.scene.tiles.clear_effect(id);
                        if !st.doc.preview_layer(index, &layer.base, tiles) {
                            st.notice.say("The layer has changed since the effect began: it cannot be shown");
                        }
                    }
                }
            }
        }
        self.queue_draw();
        self.notify_preview_changed();
        all
    }

    /// Shows the layers as they were before the effect (the preview button held). Returns what
    /// was shown, for `effect_show` to bring back.
    pub(crate) fn effect_hide(&self) -> Previews {
        let mut aside = Vec::new();
        {
            let mut st = self.state();
            let st = &mut *st;
            for layer in &mut st.effect_layers {
                let Some(index) = st.doc.index_of(layer.id) else { continue };
                let shown = layer.shown.take().map(EffectPreview::Gpu);
                let shown = shown.or_else(|| st.doc.layer_open_preview(index).map(EffectPreview::Tiles));
                aside.extend(shown.map(|preview| (layer.id, preview)));
                st.scene.tiles.clear_effect(layer.id);
                st.doc.finish_layer_preview(index, false);
            }
        }
        self.queue_draw();
        self.notify_preview_changed();
        aside
    }

    /// The effect is over. With `keep` what is shown becomes one undo step, all its layers
    /// together; otherwise they go back to how they were. The canvas can be drawn on again.
    pub(crate) fn effect_finish(&self, keep: bool) {
        inku_diag::actions::did(if keep { "keep the effect" } else { "drop the effect" });
        let changed = {
            let mut st = self.state();
            let (mut indices, mut lost) = (Vec::new(), false);
            for layer in std::mem::take(&mut st.effect_layers) {
                st.scene.tiles.clear_effect(layer.id);
                let Some(index) = st.doc.index_of(layer.id) else { continue };
                indices.push(index);
                // A preview shown from the GPU that is kept is read back into the layer first.
                let Some(result) = layer.shown.filter(|_| keep) else { continue };
                let (w, h) = layer.base.size();
                let bytes = inku_gpu::shared_context().and_then(|context| inku_gpu::util::read_buffer(&context, &result));
                let tiles = bytes.and_then(|bytes| {
                    let px: Vec<u32> = bytes.get(..w * h * 4)?.as_chunks::<4>().0.iter().map(|b| u32::from_ne_bytes(*b)).collect();
                    layer.base.prepare(&px)
                });
                lost |= !tiles.is_some_and(|tiles| st.doc.preview_layer(index, &layer.base, tiles));
            }
            let changed = st.doc.finish_layer_previews(&indices, keep);
            st.effect_centre = None;
            if lost {
                st.notice.say("The effect could not be read back from the GPU: it is not on every layer");
            } else if keep && !changed {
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
    }

    /// The effect being set up has a centre at (u, v), fractions of the canvas (`None`: it has
    /// none, or the setting that uses it is not picked). A handle shows there for the pen or mouse.
    pub fn set_effect_centre(&self, centre: Option<(f64, f64)>) {
        let changed = {
            let mut st = self.state();
            let centre = centre.filter(|_| st.effect_active());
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
        self.state_ref().effect_active()
    }
}
