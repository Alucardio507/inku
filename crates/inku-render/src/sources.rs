//! The layers' sources on the GPU canvas: each layer's own tiles, without a border, as the
//! merge reads them (`inku_compositor::MergeSource`) and a GPU stroke paints them
//! (`gpu_apply_brush`). A tile of one colour (a shared one-colour tile of the document: paper, a
//! flat fill) is kept as that colour and takes no video memory; a blank one as nothing.
//!
//! A source is known by its place in the grid and the revision of its pixels
//! (`LayerStack::tile_source_revision`, which a neighbour's edit leaves alone), not by its layer:
//! a copied layer shows the same ones, and a step undone, a deleted layer brought back, finds
//! those it had, if they are still kept. So what no layer shows stays a while, as far as
//! there is room (`trim_sources`). While a GPU stroke paints a tile it has a slot of its own
//! (`GpuAhead::sources`): newer than the document, until the stroke's readbacks land and
//! `gpu_stroke_ended` files it under the document's revision.

use super::*;

/// Source bytes kept out of view under tiled residency (least recently used go first; full
/// residency keeps all a layer shows, and `SPARE_SOURCE_BYTES` more).
const RETAINED_SOURCE_BYTES: usize = 512 << 20;

/// Under full residency, source bytes kept that no layer shows any more, at most: what a step
/// over a whole 16384 px layer replaced.
pub(super) const SPARE_SOURCE_BYTES: u64 = 1 << 30;

/// A tile's pixels on the GPU (see the module notes).
pub(super) struct Source {
    pub(super) pixels: SourceRef,
    /// Last pass it was merged or painted from; the eviction order.
    pub(super) used: u64,
}

#[derive(Clone)]
pub(super) enum SourceRef {
    Blank,
    Colour(u32),
    Slot(Rc<GpuSlot>),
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
        own == 0
            || self.ahead.sources.contains_key(&(layer_id, tile_index))
            || self.previews.contains_key(&layer_id)
            || self.sources.contains_key(&(tile_index, own))
    }

    /// A current source as the merge reads it (blank if none is kept; a layer's effect preview
    /// in place of its own); marks it used.
    pub(super) fn source_for_merge(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> SourceRef {
        let (Some(layer_id), Some(own)) = (stack.layer_id(layer_index), stack.tile_source_revision(layer_index, tx, ty)) else { return SourceRef::Blank };
        let tile_index = (ty * stack.tile_grid().0 + tx) as usize;
        if let Some(preview) = self.preview_source(layer_id, tile_index) {
            return preview;
        }
        if let Some(painted) = self.ahead.sources.get(&(layer_id, tile_index)) {
            return SourceRef::Slot(painted.clone());
        }
        let tick = self.tick;
        self.sources.get_mut(&(tile_index, own)).map_or(SourceRef::Blank, |source| {
            source.used = tick;
            source.pixels.clone()
        })
    }

    /// How many layers show the source `own` of the tile (tx, ty).
    fn shown_by(stack: &LayerStack, tx: i32, ty: i32, own: u64) -> usize {
        (0..stack.layer_count()).filter(|&i| stack.tile_source_revision(i, tx, ty) == Some(own)).count()
    }

    /// A whole layer was inverted or recoloured (or that undone or redone): work its sources out
    /// on the GPU from those of the tiles they were made from, all at once, instead of uploading
    /// each again. Into slots of their own while there is room for spare ones (what they were
    /// made from is what an undo shows), else in place. The rest (nothing kept, no GPU pass) is
    /// left to `update_sources`.
    pub(super) fn map_sources(&mut self, stack: &LayerStack) {
        let _part = inku_diag::part("tiles: map a layer");
        if self.gpu.is_none() {
            return;
        }
        let tw = stack.tile_grid().0;
        let place = |tile_index: usize| (tile_index as i32 % tw, tile_index as i32 / tw);
        /// The slot of the pixels before, where it is (tile index, revision), and the new revision.
        type Todo = (Rc<GpuSlot>, (usize, u64), u64, doc::PixelMap);
        let mut todo: Vec<Todo> = Vec::new();
        for layer_index in 0..stack.layer_count() {
            let Some(layer_id) = stack.layer_id(layer_index) else { continue };
            let maps = stack.layer_maps(layer_index);
            if self.mapped.insert(layer_id, maps).unwrap_or(0) == maps {
                continue;
            }
            for tile_index in 0..(tw * stack.tile_grid().1) as usize {
                let Some((own, was, map)) = stack.tile_map(layer_index, tile_index) else { continue };
                let (tx, ty) = place(tile_index);
                if self.source_current(stack, layer_index, tx, ty) {
                    continue;
                }
                let Some(source) = self.sources.get_mut(&(tile_index, was)) else { continue };
                source.used = self.tick; // (the last spare ones to go)
                let pixels = match &source.pixels {
                    SourceRef::Slot(slot) => {
                        todo.push((slot.clone(), (tile_index, was), own, map));
                        continue;
                    }
                    SourceRef::Colour(colour) => SourceRef::Colour(map.apply(*colour)),
                    SourceRef::Blank => SourceRef::Blank,
                };
                self.sources.insert((tile_index, own), Source { pixels, used: self.tick });
            }
        }
        if todo.is_empty() {
            return;
        }
        // One room for all layers. What does not fit in it changes in place, unless something else
        // still needs the pixels before.
        let mut room = if self.residency.on { self.residency.spare } else { 0 };
        let coming = todo.len();
        let (apart, in_place): (Vec<Todo>, Vec<Todo>) = todo.into_iter().partition(|(_, (tile_index, was), ..)| {
            let (tx, ty) = place(*tile_index);
            let shown = Self::shown_by(stack, tx, ty, *was) > 0;
            let fits = shown || room > 0;
            room -= usize::from(fits && !shown);
            fits
        });
        // (One step made them all: one map, but for tiles an older step left behind.)
        type Slots = Vec<(Rc<GpuSlot>, Rc<GpuSlot>, (usize, u64))>;
        let mut by_map: Vec<(doc::PixelMap, Slots)> = Vec::new();
        let mut add = |map, tile| match by_map.iter_mut().find(|(m, _)| *m == map) {
            Some((_, tiles)) => tiles.push(tile),
            None => by_map.push((map, vec![tile])),
        };
        for (slot, was, own, map) in in_place {
            // (Held by us alone once it is out of `sources`: nothing else reads it.)
            if self.sources.remove(&was).is_some() && Rc::strong_count(&slot) == 1 {
                add(map, (slot.clone(), slot, (was.0, own)));
            }
        }
        self.trim_sources(stack, coming); // (older spare ones make room first)
        for (from, was, own, map) in apart {
            if let Some(to) = self.gpu.as_mut().and_then(|gpu| gpu.alloc_source()) {
                add(map, (from, to, (was.0, own)));
            }
        }
        for (map, tiles) in by_map {
            if self.copy_sources(tiles.iter().map(|(from, to, _)| (from, to)), Some(map)) {
                for (_, slot, at) in tiles {
                    self.sources.insert(at, Source { pixels: SourceRef::Slot(slot), used: self.tick });
                }
            }
        }
    }

    /// `GpuCanvas::map_sources` on slots held here.
    pub(super) fn copy_sources<'a>(&mut self, slots: impl Iterator<Item = (&'a Rc<GpuSlot>, &'a Rc<GpuSlot>)>, map: Option<doc::PixelMap>) -> bool {
        let slots: Vec<(&GpuSlot, &GpuSlot)> = slots.map(|(from, to)| (&**from, &**to)).collect();
        self.gpu.as_mut().is_some_and(|gpu| gpu.map_sources(&slots, map))
    }

    /// Bring the sources `at` (layer index, tx, ty) up to date from the document, uploading at
    /// most `uploads` of them (counted down). False if one could not be (over the uploads, or no
    /// atlas room).
    pub(super) fn update_sources(&mut self, stack: &LayerStack, at: &[(usize, i32, i32)], uploads: &mut usize) -> bool {
        let _part = inku_diag::part("tiles: upload");
        let mut all = true;
        for &(layer_index, tx, ty) in at {
            if self.source_current(stack, layer_index, tx, ty) {
                continue;
            }
            let Some((own, pixels)) = stack.tile_source(layer_index, tx, ty) else { continue };
            let pixels = match pixels {
                doc::LayerSource::Blank => SourceRef::Blank,
                doc::LayerSource::Colour(colour) => SourceRef::Colour(colour),
                doc::LayerSource::Pixels(pix) => {
                    if *uploads == 0 {
                        all = false;
                        continue;
                    }
                    let Some(slot) = self.uploaded(pix) else {
                        all = false;
                        continue;
                    };
                    *uploads -= 1;
                    SourceRef::Slot(slot)
                }
            };
            self.sources.insert(((ty * stack.tile_grid().0 + tx) as usize, own), Source { pixels, used: self.tick });
        }
        all
    }

    /// A new slot with a tile's pixels. None: no atlas room.
    fn uploaded(&mut self, pix: std::sync::Arc<Vec<u32>>) -> Option<Rc<GpuSlot>> {
        let gpu = self.gpu.as_mut()?;
        let slot = gpu.alloc_source()?;
        gpu.upload(&slot, pix);
        Some(slot)
    }

    /// The source of (layer `layer_index`, tx, ty) in a slot only a stroke on that layer has, to
    /// paint in: the one kept, if no other layer shows it, else a new one, and the slot whose
    /// pixels are to be copied there first (`copy_sources`). Current sources only (see
    /// `update_sources`).
    pub(super) fn paintable_source(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<(Rc<GpuSlot>, Option<Rc<GpuSlot>>)> {
        let own = stack.tile_source_revision(layer_index, tx, ty)?;
        let at = ((ty * stack.tile_grid().0 + tx) as usize, own);
        let colour = match self.sources.get(&at).map(|source| source.pixels.clone()) {
            Some(SourceRef::Slot(slot)) if Self::shown_by(stack, tx, ty, own) <= 1 => {
                self.sources.remove(&at);
                return Some((slot, None));
            }
            Some(SourceRef::Slot(slot)) => return Some((self.gpu.as_mut()?.alloc_source()?, Some(slot))),
            Some(SourceRef::Colour(colour)) => colour,
            _ => 0,
        };
        Some((self.uploaded(std::sync::Arc::new(vec![colour; (doc::TILE * doc::TILE) as usize]))?, None))
    }

    /// Drop sources over what may be kept: those no layer shows first, then (tiled residency
    /// only) the least recently used. `coming`: how many shown ones are about to be added.
    pub(super) fn trim_sources(&mut self, stack: &LayerStack, coming: usize) {
        let slots = self.sources.values().filter(|source| matches!(source.pixels, SourceRef::Slot(_))).count();
        let budget = self.short.budget(RETAINED_SOURCE_BYTES) / (doc::TILE * doc::TILE * 4) as usize;
        let most = if self.residency.on { self.residency.tiles + self.residency.spare } else { budget };
        // (Called whenever the view moves: mostly there is nothing to do.)
        if slots + coming <= most && self.sources.len() <= self.trimmed_sources + TRIM_EVERY {
            return;
        }
        // (Asked of what is held: a big drawing has many times as many tiles.)
        let tw = stack.tile_grid().0;
        let visible: Vec<usize> = (0..stack.layer_count()).filter(|&i| !stack.layer_hidden(i)).collect();
        let shown = |&(tile_index, own): &(usize, u64)| {
            let (tx, ty) = (tile_index as i32 % tw, tile_index as i32 / tw);
            visible.iter().any(|&i| stack.tile_source_revision(i, tx, ty) == Some(own))
        };
        // (A plain one no layer shows costs nothing to have again.)
        self.sources.retain(|at, source| matches!(source.pixels, SourceRef::Slot(_)) || shown(at));
        self.mapped.retain(|&layer_id, _| index_of_id(stack, layer_id).is_some());
        let mut held: Vec<(bool, u64, (usize, u64))> =
            self.sources.iter().filter(|(_, s)| matches!(s.pixels, SourceRef::Slot(_))).map(|(at, s)| (shown(at), s.used, *at)).collect();
        let room = if self.residency.on {
            held.retain(|&(shown, ..)| !shown);
            self.residency.spare
        } else {
            budget
        };
        if held.len() > room {
            held.sort_unstable();
            for &(_, _, at) in &held[..held.len() - room * 85 / 100] {
                self.sources.remove(&at);
            }
        }
        self.trimmed_sources = self.sources.len();
    }
}
