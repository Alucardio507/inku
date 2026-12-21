//! What the canvas reads from the stack to draw it: per-tile render data and metadata,
//! stamps that say what changed, and area samples (the eyedropper, the backdrop's palette).

use super::*;

/// The pixels of some layers as they are now, bottom to top: each visible layer's opacity and
/// its tiles (shared, so taking it copies nothing; later edits copy on write). See
/// `LayerStack::layers_around`.
pub struct LayerTiles {
    pub opacity: f64,
    pub tiles: Vec<Option<Arc<Vec<u32>>>>,
}

/// Which layers of the stack to composite (see `LayerStack::sample_area_part`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LayerPart {
    All,
    UpToActive,
    AboveActive,
}

impl LayerPart {
    pub(super) fn includes(self, index: usize, active: usize) -> bool {
        match self {
            LayerPart::All => true,
            LayerPart::UpToActive => index <= active,
            LayerPart::AboveActive => index > active,
        }
    }
}

/// A layer stack that keeps the old single-document API pointed at the selected paint layer.
/// This lets the stroke, transform, fill and undo engines continue to work unchanged while the
/// renderer composites every visible layer. The stack may hold no layers at all: it is then
/// just transparent.
/// Renderer-neutral view of a tile. Pixel storage is shared while preparing an upload; the
/// renderer owns its GBytes allocation so a displayed texture cannot force document copy-on-write.
#[derive(Clone, Copy)]
pub struct TileRenderMetadata {
    pub document_id: u64,
    pub layer_id: u64,
    pub tile_index: usize,
    pub revision: u64,
    pub tile_grid: (i32, i32),
}

pub struct TileRenderData {
    pub tile_index: usize,
    pub revision: u64,
    /// Changed part of the picture (picture coordinates, 0..BUF); EMPTY = unknown / all of it.
    pub damage: IRect,
    /// The tile and its neighbours: the BUF x BUF picture is built from them on upload.
    pub pixels: TileWindow,
    pub tile_grid: (i32, i32),
    pub canvas_size: (i32, i32),
}

/// A layer's own tile as the GPU canvas keeps it (a layer *source*, no border): nothing, one
/// colour everywhere (a shared one-colour tile: nothing to upload), or its pixels.
pub enum LayerSource {
    Blank,
    Colour(u32),
    Pixels(Arc<Vec<u32>>),
}

impl LayerStack {
    /// Changes only when layer membership/order/visibility metadata changes, not when pixels are
    /// painted. The renderer uses it to decide when the visible cache membership needs pruning.
    pub fn render_structure_stamp(&self) -> u64 {
        self.revision
    }

    /// Cheap revision metadata for renderer cache hits. This avoids cloning an `Arc` for every
    /// visible tile on frames where only a small subset has changed.
    pub fn tile_render_metadata(
        &self,
        layer_index: usize,
        tx: i32,
        ty: i32,
    ) -> Option<TileRenderMetadata> {
        if tx < 0 || ty < 0 {
            return None;
        }
        let layer = self.layers.get(layer_index)?;
        if !layer.visible || tx >= layer.doc.tw || ty >= layer.doc.th {
            return None;
        }
        let tile_index = (ty * layer.doc.tw + tx) as usize;
        let meta = layer.doc.render.get(tile_index)?;
        if meta.revision == 0 {
            return None; // blank, and nothing of a neighbour shows in its border
        }
        Some(TileRenderMetadata {
            document_id: self.document_id,
            layer_id: layer.id,
            tile_index,
            revision: meta.revision,
            tile_grid: (layer.doc.tw, layer.doc.th),
        })
    }

    /// Read-only pixel source for the renderer. Texture creation and caching are deliberately
    /// owned by the UI/rendering layer, not by `Doc` or `LayerStack`.
    pub fn tile_render_data(&self, layer_index: usize, tx: i32, ty: i32) -> Option<TileRenderData> {
        if tx < 0 || ty < 0 {
            return None;
        }
        let layer = self.layers.get(layer_index)?;
        if !layer.visible {
            return None;
        }
        let doc = &layer.doc;
        if tx >= doc.tw || ty >= doc.th {
            return None;
        }
        let tile_index = (ty * doc.tw + tx) as usize;
        let meta = *doc.render.get(tile_index)?;
        if meta.revision == 0 {
            return None;
        }
        Some(TileRenderData {
            tile_index,
            revision: meta.revision,
            damage: meta.damage,
            pixels: doc.tile_window(tx, ty),
            tile_grid: (doc.tw, doc.th),
            canvas_size: (doc.w, doc.h),
        })
    }

    /// The source revision of a layer's tile (see `LayerSource`): changes whenever a pixel of
    /// the tile itself does; 0 if it never had any. Hidden layers too; None outside the grid.
    pub fn tile_source_revision(&self, layer_index: usize, tx: i32, ty: i32) -> Option<u64> {
        let doc = &self.layers.get(layer_index)?.doc;
        if tx < 0 || ty < 0 || tx >= doc.tw || ty >= doc.th {
            return None;
        }
        Some(doc.render.get((ty * doc.tw + tx) as usize)?.own)
    }

    /// How many whole-layer maps the layer has had (undo and redo of them too): when it moves,
    /// tiles may have a `tile_map`.
    pub fn layer_maps(&self, layer_index: usize) -> u64 {
        self.layers.get(layer_index).map_or(0, |layer| layer.doc.maps)
    }

    /// The tile `tile_index` of a layer, when its pixels are a map of what they were at an
    /// earlier source revision: (its source revision, that earlier one, the map).
    pub fn tile_map(&self, layer_index: usize, tile_index: usize) -> Option<(u64, u64, PixelMap)> {
        let meta = self.layers.get(layer_index)?.doc.render.get(tile_index)?;
        meta.from.map(|(was, map)| (meta.own, was, map))
    }

    /// A layer's tile as a source, with its source revision (`tile_source_revision`).
    pub fn tile_source(&self, layer_index: usize, tx: i32, ty: i32) -> Option<(u64, LayerSource)> {
        let doc = &self.layers.get(layer_index)?.doc;
        if tx < 0 || ty < 0 || tx >= doc.tw || ty >= doc.th {
            return None;
        }
        let i = (ty * doc.tw + tx) as usize;
        let own = doc.render.get(i)?.own;
        let source = match doc.tiles[i].as_deref() {
            None => LayerSource::Blank,
            Some(tile) => match shared_colour(&tile.pix) {
                Some(0) => LayerSource::Blank,
                Some(colour) => LayerSource::Colour(colour),
                None => LayerSource::Pixels(tile.pix.clone()),
            },
        };
        Some((own, source))
    }

    /// Return renderer data and consume the accumulated damage rectangle. Damage is metadata
    /// only: keeping it here preserves the document/renderer boundary while allowing GTK to
    /// submit partial texture updates for small brush edits.
    pub fn take_tile_render_data(
        &mut self,
        layer_index: usize,
        tx: i32,
        ty: i32,
    ) -> Option<TileRenderData> {
        let data = self.tile_render_data(layer_index, tx, ty)?;
        let meta = self.layers.get_mut(layer_index)?.doc.render.get_mut(data.tile_index)?;
        meta.damage = IRect::EMPTY;
        Some(data)
    }

    /// `take_tile_render_data` without the pixels: consume the damage, return the revision (for
    /// a renderer whose copy of the tile already holds these pixels).
    pub fn take_tile_damage(&mut self, layer_index: usize, tx: i32, ty: i32) -> Option<u64> {
        let layer = self.layers.get_mut(layer_index)?;
        let doc = &mut layer.doc;
        if tx < 0 || ty < 0 || tx >= doc.tw || ty >= doc.th {
            return None;
        }
        let meta = doc.render.get_mut((ty * doc.tw + tx) as usize)?;
        meta.damage = IRect::EMPTY;
        Some(meta.revision)
    }

    /// Changes whenever what the visible layers add up to may have: any pixel of any layer, a
    /// layer shown, hidden, added, removed or moved.
    pub fn composite_stamp(&self) -> u64 {
        let mut h = PIXEL_GEN.load(AtomicOrdering::Relaxed) ^ self.revision.rotate_left(32);
        for l in &self.layers {
            h = h.wrapping_mul(0x0000_0100_0000_01B3)
                ^ (l.id << 1 | l.visible as u64)
                ^ l.opacity.to_bits().rotate_left(17);
        }
        h
    }

    /// The visible layers composited as premultiplied RGBA8 for a `w` x `h` grid of pixels (row
    /// by row). Each pixel is the mean of `n` x `n` points spread evenly over it, and `at(x, y)`
    /// says which canvas point lies under the point (x, y) of the grid (a pixel's middle is
    /// (i, j)); each point is the canvas pixel that contains it, exactly (nearest neighbour, never
    /// blended with its neighbours). With `n` = 1 that is plain hard pixels; a bigger `n` smooths
    /// a view that shows several canvas pixels per screen pixel. What is outside the canvas is
    /// transparent. Rows are done on all cores, from the tile buffers.
    pub fn sample_area(&self, w: usize, h: usize, n: usize, at: impl Fn(f64, f64) -> (f64, f64) + Send + Sync) -> Vec<u8> {
        self.sample_area_part(w, h, n, LayerPart::All, at)
    }

    /// `sample_area` for only part of the stack: every visible layer, those up to and including the
    /// selected one, or those above it (a floating transform is drawn between the last two).
    pub fn sample_area_part(&self, w: usize, h: usize, n: usize, part: LayerPart, at: impl Fn(f64, f64) -> (f64, f64) + Send + Sync) -> Vec<u8> {
        let (cw, ch) = (self.width(), self.height());
        let tw = self.tile_grid().0;
        let n = n.clamp(1, 8);
        let active = self.active;
        struct SampleLayer<'a> {
            opacity: f64,
            tiles: Vec<Option<&'a [u32]>>,
        }
        let layers: Vec<SampleLayer<'_>> = self
            .layers
            .iter()
            .enumerate()
            .filter(|(i, l)| l.visible && part.includes(*i, active))
            .map(|(_, l)| SampleLayer {
                opacity: l.opacity.clamp(0.0, 1.0),
                tiles: l.doc.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_slice())).collect(),
            })
            .collect();
        // The sub-samples of one pixel, as offsets from its middle (in pixels): n x n, evenly spread.
        let offsets: Vec<f64> = (0..n).map(|k| (k as f64 + 0.5) / n as f64 - 0.5).collect();
        let rows: Vec<usize> = (0..h).collect();
        let bands = par_map(&rows, |&j| {
            let mut row = vec![0u8; w * 4];
            for i in 0..w {
                // Premultiplied channels add up exactly (the mean of premultiplied colours is the
                // colour of the area), so a half-covered edge or a translucent pixel needs no
                // special case and nothing is blended twice.
                let mut sum = [0u32; 4];
                for &oy in &offsets {
                    for &ox in &offsets {
                        let (fx, fy) = at(i as f64 + ox, j as f64 + oy);
                        if !(fx >= 0.0 && fy >= 0.0) {
                            continue; // left of or above the canvas (or not a number)
                        }
                        let (x, y) = (fx as i32, fy as i32); // (not negative: truncating is flooring)
                        if x >= cw || y >= ch {
                            continue;
                        }
                        let (tx, ty) = (x / TILE, y / TILE);
                        let ti = (ty * tw + tx) as usize;
                        let px = ((y - ty * TILE) * TILE + (x - tx * TILE)) as usize;
                        let mut out = [0u32; 4];
                        for layer in &layers {
                            let Some(pix) = layer.tiles[ti] else { continue };
                            layer_over(&mut out, pix[px], layer.opacity);
                        }
                        for k in 0..4 {
                            sum[k] += out[k];
                        }
                    }
                }
                let count = (n * n) as u32;
                for k in 0..4 {
                    row[i * 4 + k] = ((sum[k] + count / 2) / count) as u8;
                }
            }
            row
        });
        bands.concat()
    }

    /// The visible layers below the selected one and those above it (bottom to top), and the
    /// selected layer's own opacity: what a brush that picks paint up from other layers sees
    /// around the layer it paints on.
    pub fn layers_around(&self) -> (Vec<LayerTiles>, Vec<LayerTiles>, f64) {
        let take = |range: &mut dyn Iterator<Item = &Layer>| -> Vec<LayerTiles> {
            range
                .filter(|l| l.visible)
                .map(|l| LayerTiles {
                    opacity: if l.opacity.is_finite() { l.opacity.clamp(0.0, 1.0) } else { 1.0 },
                    tiles: l.doc.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.clone())).collect(),
                })
                .collect()
        };
        let n = self.layers.len();
        let active = self.active.min(n);
        let below = take(&mut self.layers[..active].iter());
        let above = take(&mut self.layers[(active + 1).min(n)..].iter());
        (below, above, self.layer_opacity(self.active))
    }
}
