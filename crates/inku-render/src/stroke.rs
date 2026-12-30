//! A brush stroke on the GPU: its results go straight into the layer's sources (`gpu_apply_brush`)
//! and the pictures that show them are merged again in the next pass (`merge_painted`), so it
//! shows this frame instead of after the readback.
//!
//! Until the readbacks land, sources and pictures are *ahead* of the document. The rule that keeps
//! this consistent: while a tile is ahead, nothing overwrites it from the document's pixels (they
//! are older). When the stroke ends the document and the GPU agree again, and what was ahead
//! takes the document's revision as it is (`gpu_stroke_ended`).

use super::*;

/// What is ahead of the document, by (layer id, tile index).
#[derive(Default)]
pub(super) struct GpuAhead {
    /// The sources a running stroke paints, each in a slot nothing else uses.
    pub(super) sources: HashMap<(u64, usize), Rc<GpuSlot>>,
    /// The positions whose pictures show what it paints (its sources' and their neighbours', by
    /// the gutter).
    pub(super) tiles: HashSet<(u64, usize)>,
    /// What it painted there and is not merged yet (picture coordinates).
    pub(super) painted: HashMap<(u64, usize), IRect>,
    /// Pictures (of groups or live layers) merged with its paint in them.
    pub(super) positions: HashSet<(u64, usize)>,
    /// Those also reduced after their last paint: at which level and filter.
    pub(super) reduced: HashMap<(u64, usize), (u8, bool)>,
}

impl TileTextureCache {
    /// Whether a GPU stroke's results can go straight into the sources (`gpu_apply_brush`); if
    /// not, strokes show through the readback.
    pub fn gpu_takes_strokes(&self) -> bool {
        self.gpu.as_ref().is_some_and(|g| g.can_scatter())
    }

    /// Whether the picture at `key` was merged with a running stroke's paint in it.
    pub(super) fn is_ahead(&self, key: &TileKey) -> bool {
        self.ahead.positions.contains(&(key.layer_id, key.tile_index))
    }

    /// Whether an ahead picture shows everything painted there: at full resolution always;
    /// zoomed out only if it was reduced at its level and filter after the last paint.
    pub(super) fn ahead_current(&self, key: &TileKey) -> bool {
        key.mip_factor <= 1 || self.ahead.reduced.get(&(key.layer_id, key.tile_index)) == Some(&(key.mip_factor, key.smooth))
    }

    /// Write a GPU stroke's results (layer `layer_index`) into the layer's sources. Those touched
    /// for the first time are brought up to date from the document first (they hold everything
    /// before this stroke). `smooth`: the canvas's filter now (see `clear`).
    pub fn gpu_apply_brush(&mut self, stack: &mut LayerStack, layer_index: usize, outputs: Vec<inku_brush::gpu_ink::BrushOutput>, smooth: bool) {
        let _part = inku_diag::part("stroke: paint into the tiles");
        let Some(layer_id) = stack.layer_id(layer_index) else { return };
        if outputs.is_empty() || self.gpu.as_ref().is_none_or(|g| !g.can_scatter()) {
            return;
        }
        self.smooth = smooth;
        let (tw, th) = stack.tile_grid();
        let canvas = (stack.width(), stack.height());
        let (t, g) = (doc::TILE, doc::GUTTER);
        // The tiles whose picture shows `r`, with a border of `g`.
        let cells = |r: IRect, g: i32| {
            let span = move |a: i32, b: i32, n: i32| (a - g).div_euclid(t).max(0)..=(b - 1 + g).div_euclid(t).min(n - 1);
            span(r.y0, r.y1, th).flat_map(move |ty| span(r.x0, r.x1, tw).map(move |tx| (tx, ty)))
        };
        let mut owners: Vec<(i32, i32)> = Vec::new();
        for r in outputs.iter().flat_map(|output| &output.chunks).map(|chunk| chunk.rect).filter(|r| r.x1 > r.x0 && r.y1 > r.y0) {
            owners.extend(cells(r, 0));
            for (tx, ty) in cells(r, g) {
                // (In the picture of (tx, ty), gutter included; on the canvas edge also where the
                // picture repeats it.)
                let (ox, oy) = (tx * t - g, ty * t - g);
                let clamp = doc::picture_clamp(tx, ty, (tw, th), canvas);
                let low = |v: i32, edge: i32| if v <= edge { 0 } else { v };
                let high = |v: i32, edge: i32| if v >= edge { doc::BUF } else { v };
                let local = IRect { x0: low(r.x0 - ox, clamp.x0), y0: low(r.y0 - oy, clamp.y0), x1: high(r.x1 - ox, clamp.x1), y1: high(r.y1 - oy, clamp.y1) };
                let at = (layer_id, (ty * tw + tx) as usize);
                self.ahead.tiles.insert(at);
                self.ahead.painted.entry(at).and_modify(|region| *region = region.union(local)).or_insert(local);
            }
        }
        owners.sort_unstable();
        owners.dedup();
        let mut table = vec![inku_compositor::NO_SLOT; (tw * th).max(0) as usize];
        let mut uploads = usize::MAX;
        let mut copies: Vec<(Rc<GpuSlot>, Rc<GpuSlot>, (u64, usize))> = Vec::new();
        for &(tx, ty) in &owners {
            let at = (layer_id, (ty * tw + tx) as usize);
            // (First touch: the source must hold the document's tile. No atlas room, past 65535
            // pages: the tile's picture goes without the stroke until it changes again.)
            if !self.ahead.sources.contains_key(&at) {
                self.update_sources(stack, &[(layer_index, tx, ty)], &mut uploads);
                let painted = self.source_current(stack, layer_index, tx, ty).then(|| self.paintable_source(stack, layer_index, tx, ty)).flatten();
                let Some((slot, copy_of)) = painted else { continue };
                copies.extend(copy_of.map(|from| (from, slot.clone(), at)));
                self.ahead.sources.insert(at, slot);
            }
        }
        if !copies.is_empty() && !self.copy_sources(copies.iter().map(|(from, to, _)| (from, to)), None) {
            for (.., at) in &copies {
                self.ahead.sources.remove(at); // (as without atlas room)
            }
        }
        for tile_index in owners.iter().map(|&(tx, ty)| (ty * tw + tx) as usize) {
            table[tile_index] = self.ahead.sources.get(&(layer_id, tile_index)).and_then(|slot| GpuCanvas::slot_code(slot)).unwrap_or(inku_compositor::NO_SLOT);
        }
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.scatter_brush(&outputs, &table, (tw as u32, th as u32));
        }
        // Draw again: what changed is on the GPU only, the document's stamps do not show it.
        self.signature = None;
    }

    /// Merge what a GPU stroke painted since the last pass, and reduce it to the level shown.
    pub(super) fn merge_painted(&mut self, stack: &LayerStack, mip_factor: u8, smooth: bool) {
        if self.ahead.painted.is_empty() {
            return;
        }
        let tw = stack.tile_grid().0;
        let mut painted = std::mem::take(&mut self.ahead.painted);
        let mut wants: Vec<Want> = Vec::new();
        for segment in self.segments.clone() {
            let ids: Vec<u64> = segment.layers().filter_map(|i| stack.layer_id(i)).collect();
            let regions: HashMap<usize, IRect> = painted.iter().filter(|((id, _), _)| ids.contains(id)).map(|(&(_, tile), &r)| (tile, r)).collect();
            let positions: Vec<(i32, i32)> = regions.keys().map(|&tile| (tile as i32 % tw, tile as i32 / tw)).collect();
            let layer_index = segment.index();
            let mut all = Budget::ALL;
            for (tx, ty) in self.merge(stack, layer_index, &positions, &mut all, Some(&regions)) {
                let Some(key) = self.shown_key(stack, layer_index, tx, ty).map(|key| TileKey { mip_factor, smooth, ..key }) else { continue };
                for &id in &ids {
                    painted.remove(&(id, key.tile_index));
                }
                // (Its zoomed-out picture is older than this paint until reduced again.)
                self.ahead.reduced.remove(&(key.layer_id, key.tile_index));
                if mip_factor > 1 && let Some(entry) = self.textures.get(&key.at(1)) {
                    wants.push(Want { layer_index, tx, ty, key, revision: entry.revision });
                }
            }
        }
        self.ahead.painted = painted; // (not merged now, no atlas room: with what is painted next)
        self.reduce(wants, usize::MAX);
    }

    /// The GPU stroke ended and all its readbacks are in the document: what was ahead takes the
    /// document's revision as it is. (Built again from the document instead, every painted tile
    /// cost about 2 ms of CPU per stroke on a 4K picture.) `lost`: they are not all there, and
    /// what it painted goes.
    pub fn gpu_stroke_ended(&mut self, stack: &mut LayerStack, lost: bool) {
        let _part = inku_diag::part("stroke: end on the tiles");
        // The last dabs were applied with no pass since (the canvas ends the stroke at once): merged
        // now, while they still count as the stroke's.
        self.merge_painted(stack, self.mip_factor.max(1), self.smooth);
        let ahead = std::mem::take(&mut self.ahead);
        let tw = stack.tile_grid().0;
        let place = |tile_index: usize| (tile_index as i32 % tw, tile_index as i32 / tw);
        for ((layer_id, tile_index), slot) in ahead.sources.into_iter().filter(|_| !lost) {
            let (tx, ty) = place(tile_index);
            let own = index_of_id(stack, layer_id).and_then(|i| stack.tile_source_revision(i, tx, ty));
            // (0 is every layer's tile that never had pixels: nothing is kept for it.)
            if let Some(own) = own.filter(|&own| own != 0) {
                self.sources.entry((tile_index, own)).or_insert(Source { pixels: SourceRef::Slot(slot), used: self.tick });
            }
        }
        for at in ahead.positions {
            // (Paint not merged there: left out of date, so rebuilt.)
            if ahead.painted.keys().any(|&(_, tile_index)| tile_index == at.1) {
                continue;
            }
            let (tx, ty) = place(at.1);
            let Some(meta) = index_of_id(stack, at.0).and_then(|i| self.render_meta(stack, i, tx, ty)) else { continue };
            let key = TileKey { document_id: stack.document_id(), layer_id: at.0, tile_index: at.1, mip_factor: 1, smooth: self.smooth };
            let reduced = ahead.reduced.get(&at).map(|&(mip_factor, smooth)| TileKey { mip_factor, smooth, ..key });
            for key in [Some(key), reduced].into_iter().flatten() {
                if let Some(entry) = self.textures.get_mut(&key) {
                    entry.revision = if lost { NO_REVISION } else { meta.revision };
                }
            }
        }
        self.signature = None;
    }
}
