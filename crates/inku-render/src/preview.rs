//! Effect previews on the GPU canvas: an effect worked out on the device from a layer's sources
//! (`effect_input` gathers them into one buffer; `inku_fx::run_on_device` runs the effect off
//! the UI thread), its result put into the layer's preview tiles (`show_effect`) and shown in
//! place of the layer's own until the effect ends (`clear_effect`). Nothing goes through the
//! CPU, and the document is not changed: the revisions the cache sees for the layer carry the
//! preview's number (`layer_meta`), so each new preview is rebuilt like an edit, GPU to GPU
//! (merged from the preview tiles: never built by the worker from the document's pixels).

use super::*;

/// A layer's effect preview: a `SOURCE` slot per tile of the grid (row by row), and its
/// number (the newest preview's).
pub(super) struct GpuPreview {
    pub(super) slots: Vec<Rc<inku_compositor::GpuSlot>>,
    pub(super) epoch: u64,
}

impl TileTextureCache {
    /// The layer `layer_index` as one picture on the device (`w * h` premultiplied pixels in
    /// row order, the shared device's buffer), for `inku_fx::run_on_device`: its sources brought
    /// up to date and gathered. None without the GPU canvas or room for its sources: the effect
    /// then runs on the layer's pixels.
    pub fn effect_input(&mut self, stack: &LayerStack, layer_index: usize) -> Option<wgpu::Buffer> {
        let layer_id = stack.layer_id(layer_index)?;
        if self.gpu.is_none() || self.previews.contains_key(&layer_id) {
            return None;
        }
        let (tw, th) = stack.tile_grid();
        let at: Vec<(usize, i32, i32)> = (0..th).flat_map(|ty| (0..tw).map(move |tx| (layer_index, tx, ty))).collect();
        let mut uploads = usize::MAX;
        if !self.update_sources(stack, &at, &mut uploads) {
            return None;
        }
        let tiles: Vec<SourceRef> = (0..(tw * th) as usize).map(|tile_index| self.source_for_merge(layer_id, tile_index)).collect();
        let merge: Vec<inku_compositor::MergeSource<'_>> = tiles.iter().map(SourceRef::merge).collect();
        let (w, h) = (stack.width(), stack.height());
        self.gpu.as_mut()?.gather_flat(&merge, (tw as u32, th as u32), (w as u32, h as u32))
    }

    /// Show `result` (an effect's picture of the layer `layer_index`, as `effect_input` gives
    /// them) in place of the layer, until `clear_effect`. False if it cannot be (the layer is
    /// then shown as the document has it).
    pub fn show_effect(&mut self, stack: &LayerStack, layer_index: usize, result: &wgpu::Buffer) -> bool {
        let Some(layer_id) = stack.layer_id(layer_index) else { return false };
        let (tw, th) = stack.tile_grid();
        let count = (tw * th) as usize;
        self.hidden_previews.remove(&layer_id);
        let slots = match self.previews.remove(&layer_id) {
            Some(preview) if preview.slots.len() == count => preview.slots,
            _ => {
                let Some(gpu) = self.gpu.as_mut() else { return false };
                let slots: Option<Vec<_>> = (0..count).map(|_| gpu.alloc_source()).collect();
                let Some(slots) = slots else { return false };
                slots
            }
        };
        let refs: Vec<&inku_compositor::GpuSlot> = slots.iter().map(|s| &**s).collect();
        let (w, h) = (stack.width(), stack.height());
        let Some(gpu) = self.gpu.as_mut() else { return false };
        if !gpu.put_flat(result, &refs, (tw as u32, th as u32), (w as u32, h as u32)) {
            return false;
        }
        self.preview_epoch += 1;
        self.previews.insert(layer_id, GpuPreview { slots, epoch: self.preview_epoch });
        true
    }

    /// The layer `layer_id` is shown as the document has it again (its effect preview, if any,
    /// is dropped: rebuilt from the document like an edit).
    pub fn clear_effect(&mut self, layer_id: u64) {
        self.previews.remove(&layer_id);
        self.hidden_previews.remove(&layer_id);
    }

    /// Show the layer `layer_id` as the document has it while its effect preview is put aside
    /// (the preview button held); `unhide_effect` brings the preview back. False if it showed none.
    pub fn hide_effect(&mut self, layer_id: u64) -> bool {
        let Some(preview) = self.previews.remove(&layer_id) else { return false };
        self.hidden_previews.insert(layer_id, preview);
        true
    }

    /// The preview `hide_effect` put aside is shown again (a new number: rebuilt). False if none.
    pub fn unhide_effect(&mut self, layer_id: u64) -> bool {
        let Some(mut preview) = self.hidden_previews.remove(&layer_id) else { return false };
        self.preview_epoch += 1;
        preview.epoch = self.preview_epoch;
        self.previews.insert(layer_id, preview);
        true
    }

    /// Whether the layer `layer_id` shows an effect preview made on the GPU.
    pub fn shows_effect(&self, layer_id: u64) -> bool {
        self.previews.contains_key(&layer_id)
    }

    /// Whether the layer `layer_index` shows an effect preview.
    pub(super) fn previewed(&self, stack: &LayerStack, layer_index: usize) -> bool {
        !self.previews.is_empty() && stack.layer_id(layer_index).is_some_and(|id| self.previews.contains_key(&id))
    }

    /// A layer's tile metadata as the cache sees it: the document's, but for a layer showing an
    /// effect preview, a tile at every position of the grid (an effect can paint where the
    /// layer had nothing), its revision carrying the preview's number.
    pub(super) fn layer_meta(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileRenderMetadata> {
        let meta = stack.tile_render_metadata(layer_index, tx, ty);
        if self.previews.is_empty() {
            return meta;
        }
        let layer_id = stack.layer_id(layer_index)?;
        let Some(preview) = self.previews.get(&layer_id) else { return meta };
        let (tw, th) = stack.tile_grid();
        if stack.layer_hidden(layer_index) || tx < 0 || ty < 0 || tx >= tw || ty >= th {
            return None;
        }
        let revision = meta.as_ref().map_or(0, |m| m.revision);
        // (Never 0, never `NO_REVISION`; a mix no document revision is.)
        let marked = (1u64 << 62) | (preview.epoch << 32) ^ (revision & 0xFFFF_FFFF);
        Some(TileRenderMetadata { document_id: stack.document_id(), layer_id, tile_index: (ty * tw + tx) as usize, revision: marked, tile_grid: (tw, th) })
    }

    /// The preview tile of (layer `layer_id`, tile), when the layer shows an effect preview.
    pub(super) fn preview_source(&self, layer_id: u64, tile_index: usize) -> Option<SourceRef> {
        let preview = self.previews.get(&layer_id)?;
        Some(SourceRef::Slot(preview.slots.get(tile_index)?.clone()))
    }
}
