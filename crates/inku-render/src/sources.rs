//! The layers' sources on the GPU canvas: each layer's own tiles, without a border, as the
//! projection's merge reads them (`inku_compositor::MergeSource`) and a GPU stroke paints them
//! (`gpu_apply_brush`). A tile of one colour (a shared one-colour tile of the document: paper, a
//! flat fill) is kept as that colour and takes no video memory; a blank one as nothing.
//!
//! A source is current when it holds the document's tile at its source revision
//! (`LayerStack::tile_source_revision`, which a neighbour's edit leaves alone), or while a GPU
//! stroke paints it (`GpuAhead::sources`: it is then newer than the document, until the stroke's
//! readbacks land and `gpu_stroke_ended` gives it the document's revision).

use super::*;

/// Source bytes kept out of view under tiled residency (least recently used go first; full
/// residency keeps them all).
const RETAINED_SOURCE_BYTES: usize = 512 << 20;

/// A layer's tile on the GPU (see the module notes).
pub(super) struct Source {
    /// The document's source revision it holds.
    pub(super) revision: u64,
    pub(super) pixels: SourcePixels,
    /// Last pass it was merged or painted from; the eviction order.
    pub(super) used: u64,
}

pub(super) enum SourcePixels {
    Blank,
    Colour(u32),
    Slot(Rc<inku_compositor::GpuSlot>),
}

/// A source held for a merge (see `SourceRef::merge`).
#[derive(Clone)]
pub(super) enum SourceRef {
    Blank,
    Colour(u32),
    Slot(Rc<inku_compositor::GpuSlot>),
}

impl SourceRef {
    pub(super) fn merge(&self) -> inku_compositor::MergeSource<'_> {
        match self {
            SourceRef::Blank => inku_compositor::MergeSource::Blank,
            &SourceRef::Colour(colour) => inku_compositor::MergeSource::Colour(colour),
            SourceRef::Slot(slot) => inku_compositor::MergeSource::Slot(slot),
        }
    }
}

impl TileTextureCache {
    /// Whether the source of (layer `layer_index`, tx, ty) is current (see the module notes). A
    /// tile that never had pixels is, with nothing kept.
    pub(super) fn source_current(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> bool {
        let (Some(layer_id), Some(own)) = (stack.layer_id(layer_index), stack.tile_source_revision(layer_index, tx, ty)) else { return true };
        let tile_index = (ty * stack.tile_grid().0 + tx) as usize;
        if self.ahead.sources.contains(&(layer_id, tile_index)) || self.previews.contains_key(&layer_id) {
            return true;
        }
        match self.sources.get(&(layer_id, tile_index)) {
            Some(source) => source.revision == own,
            None => own == 0,
        }
    }

    /// A current source as the merge reads it (blank if none is kept; a layer's effect preview
    /// in place of its own); marks it used.
    pub(super) fn source_for_merge(&mut self, layer_id: u64, tile_index: usize) -> SourceRef {
        if let Some(preview) = self.preview_source(layer_id, tile_index) {
            return preview;
        }
        let tick = self.tick;
        match self.sources.get_mut(&(layer_id, tile_index)) {
            Some(source) => {
                source.used = tick;
                match &source.pixels {
                    SourcePixels::Blank => SourceRef::Blank,
                    &SourcePixels::Colour(colour) => SourceRef::Colour(colour),
                    SourcePixels::Slot(slot) => SourceRef::Slot(slot.clone()),
                }
            }
            None => SourceRef::Blank,
        }
    }

    /// The slot of a source kept in one.
    pub(super) fn source_slot(&self, layer_id: u64, tile_index: usize) -> Option<Rc<inku_compositor::GpuSlot>> {
        match &self.sources.get(&(layer_id, tile_index))?.pixels {
            SourcePixels::Slot(slot) => Some(slot.clone()),
            _ => None,
        }
    }

    /// A whole layer was inverted or recoloured (or that undone or redone): do the same on the GPU
    /// to every source kept that holds what the document's tile was made from, all at once,
    /// instead of uploading each again. The rest (a source further behind, no GPU pass) is left
    /// to `update_sources`.
    pub(super) fn map_sources(&mut self, stack: &LayerStack) {
        if self.gpu.is_none() {
            return;
        }
        let count = (stack.tile_grid().0 * stack.tile_grid().1) as usize;
        for layer_index in 0..stack.layer_count() {
            let Some(layer_id) = stack.layer_id(layer_index) else { continue };
            let maps = stack.layer_maps(layer_index);
            if self.mapped.insert(layer_id, maps).unwrap_or(0) == maps {
                continue;
            }
            // (One step made them all: one map, but for tiles an older step left behind.)
            let mut by_map: Vec<(doc::PixelMap, Vec<(usize, u64)>)> = Vec::new();
            for tile_index in 0..count {
                let Some((own, was, map)) = stack.tile_map(layer_index, tile_index) else { continue };
                if self.ahead.sources.contains(&(layer_id, tile_index)) {
                    continue;
                }
                let Some(source) = self.sources.get_mut(&(layer_id, tile_index)).filter(|s| s.revision == was) else { continue };
                match &mut source.pixels {
                    SourcePixels::Blank => source.revision = own,
                    SourcePixels::Colour(colour) => {
                        *colour = map.apply(*colour);
                        source.revision = own;
                    }
                    SourcePixels::Slot(_) => match by_map.iter_mut().find(|(m, _)| *m == map) {
                        Some((_, tiles)) => tiles.push((tile_index, own)),
                        None => by_map.push((map, vec![(tile_index, own)])),
                    },
                }
            }
            for (map, tiles) in by_map {
                let slots: Vec<Rc<inku_compositor::GpuSlot>> = tiles.iter().filter_map(|&(i, _)| self.source_slot(layer_id, i)).collect();
                let refs: Vec<&inku_compositor::GpuSlot> = slots.iter().map(|s| &**s).collect();
                if !self.gpu.as_mut().is_some_and(|gpu| gpu.map_sources(&refs, map)) {
                    continue;
                }
                for (tile_index, own) in tiles {
                    if let Some(source) = self.sources.get_mut(&(layer_id, tile_index)) {
                        source.revision = own;
                    }
                }
            }
        }
    }

    /// Bring the sources `at` (layer index, tx, ty) up to date from the document, uploading at
    /// most `uploads` of them (counted down). False if one could not be (over the uploads, or no
    /// atlas room).
    pub(super) fn update_sources(&mut self, stack: &LayerStack, at: &[(usize, i32, i32)], uploads: &mut usize) -> bool {
        let tw = stack.tile_grid().0;
        let mut all = true;
        for &(layer_index, tx, ty) in at {
            if self.source_current(stack, layer_index, tx, ty) {
                continue;
            }
            let (Some(layer_id), Some((revision, pixels))) = (stack.layer_id(layer_index), stack.tile_source(layer_index, tx, ty)) else { continue };
            let tile_index = (ty * tw + tx) as usize;
            let old = self.sources.remove(&(layer_id, tile_index));
            let pixels = match pixels {
                doc::LayerSource::Blank => SourcePixels::Blank,
                doc::LayerSource::Colour(colour) => SourcePixels::Colour(colour),
                doc::LayerSource::Pixels(pix) => {
                    if *uploads == 0 {
                        all = false;
                        continue;
                    }
                    let Some(gpu) = self.gpu.as_mut() else { return false };
                    let slot = match old.map(|source| source.pixels) {
                        Some(SourcePixels::Slot(slot)) => Some(slot),
                        _ => gpu.alloc_source(),
                    };
                    let Some(slot) = slot else {
                        all = false;
                        continue;
                    };
                    gpu.upload(&slot, doc::as_bytes(&pix), None);
                    *uploads -= 1;
                    SourcePixels::Slot(slot)
                }
            };
            self.sources.insert((layer_id, tile_index), Source { revision, pixels, used: self.tick });
        }
        all
    }

    /// The source of (layer `layer_index`, tx, ty) in a slot a stroke can paint: one kept as a
    /// colour or blank gets a slot filled with it first. Current sources only (see
    /// `update_sources`).
    pub(super) fn paintable_source(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<Rc<inku_compositor::GpuSlot>> {
        let layer_id = stack.layer_id(layer_index)?;
        let tile_index = (ty * stack.tile_grid().0 + tx) as usize;
        if let Some(slot) = self.source_slot(layer_id, tile_index) {
            return Some(slot);
        }
        let colour = match self.sources.get(&(layer_id, tile_index)).map(|source| &source.pixels) {
            Some(&SourcePixels::Colour(colour)) => colour,
            _ => 0,
        };
        let revision = self.sources.get(&(layer_id, tile_index)).map_or(0, |source| source.revision);
        let gpu = self.gpu.as_mut()?;
        let slot = gpu.alloc_source()?;
        gpu.upload(&slot, doc::as_bytes(&vec![colour; (doc::TILE * doc::TILE) as usize]), None);
        self.sources.insert((layer_id, tile_index), Source { revision, pixels: SourcePixels::Slot(slot.clone()), used: self.tick });
        Some(slot)
    }

    /// Drop sources of layers no longer in `stack`, and under tiled residency the least
    /// recently used beyond `RETAINED_SOURCE_BYTES` (never one a stroke paints).
    pub(super) fn trim_sources(&mut self, stack: &LayerStack) {
        let layers: HashSet<u64> = (0..stack.layer_count()).filter_map(|i| stack.layer_id(i)).collect();
        self.sources.retain(|(layer_id, _), _| layers.contains(layer_id));
        self.mapped.retain(|layer_id, _| layers.contains(layer_id));
        if self.residency.on {
            return;
        }
        let bytes = (doc::TILE * doc::TILE * 4) as usize;
        let held: Vec<(u64, (u64, usize))> =
            self.sources.iter().filter(|(_, s)| matches!(s.pixels, SourcePixels::Slot(_))).map(|(k, s)| (s.used, *k)).collect();
        let budget = self.short.budget(RETAINED_SOURCE_BYTES);
        if held.len() * bytes <= budget {
            return;
        }
        let mut held = held;
        held.sort_unstable_by_key(|h| h.0);
        let target = budget * 85 / 100 / bytes;
        let excess = held.len().saturating_sub(target);
        for (_, key) in held.into_iter().filter(|(_, key)| !self.ahead.sources.contains(key)).take(excess) {
            self.sources.remove(&key);
        }
    }
}
