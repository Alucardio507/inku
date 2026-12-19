//! Writes made off the UI thread: a brush stroke's readbacks written into copies of the layer's
//! tiles on another thread while it is drawn and at its end (`TileWrites`, taken with
//! `Doc::take_writes` when it begins), and swapped in at once with its undo step
//! (`Doc::put_writes`), so neither drawing nor lifting the pen waits for readbacks to be copied
//! (a canvas-wide eraser stroke brought back 64 MB at its end: ~9 ms of the UI thread).
//! While the stroke goes on, the tiles finished there are shown in the document each frame
//! (`Doc::show_writes`, shared, not copied), so what is built from it has the stroke.
//!
//! What writes pixels is a `PixelSink`: the document itself, or `TileWrites`. Until it is put
//! back, the layer must not change in any other way (its owner waits for it first): its tiles
//! are compared when it is put, and one that changed meanwhile keeps what it has.

use super::*;
use std::collections::{HashMap, HashSet};

/// Where a brush readback's pixels are written (`Doc::write_rect` / `Doc::write_spans`).
pub trait PixelSink {
    fn write_rect(&mut self, rect: IRect, px: &[u32]);
    fn write_spans(&mut self, rect: IRect, px: &[u32], spans: &[(i32, i32)]);
}

impl PixelSink for Doc {
    fn write_rect(&mut self, rect: IRect, px: &[u32]) {
        Doc::write_rect(self, rect, px);
    }
    fn write_spans(&mut self, rect: IRect, px: &[u32], spans: &[(i32, i32)]) {
        Doc::write_spans(self, rect, px, spans);
    }
}

/// A layer's tiles as they were when taken, and what has been written over them since (on any
/// thread), with the render damage and, once `end_stroke` ran, the stroke's undo patches.
pub struct TileWrites {
    w: i32,
    h: i32,
    tw: i32,
    th: i32,
    /// Every tile's pixels when taken (shared, not copied).
    base: Vec<Option<Arc<Vec<u32>>>>,
    /// The tiles the stroke touched before: what they were before it, and where it wrote.
    before: Vec<(usize, Backup, IRect)>,
    /// The tiles written here: their new pixels and where they were written.
    written: HashMap<usize, (Arc<Vec<u32>>, IRect)>,
    /// Written since the last `Doc::show_writes`.
    fresh: HashSet<usize>,
    /// The pixels the document was given for a tile (`show_writes`): what it should still hold.
    shown: HashMap<usize, Arc<Vec<u32>>>,
    /// Per picture, the damage; and the tiles whose own picture changed.
    damage: HashMap<usize, IRect>,
    own: HashSet<usize>,
    patches: Option<Vec<Patch>>,
}

impl Doc {
    /// The layer's tiles, for writing a stroke's end elsewhere (`TileWrites`). None outside a
    /// stroke or with a selection (its clipping stays here, on `write_row`).
    pub fn take_writes(&self) -> Option<TileWrites> {
        if !self.in_stroke || self.sel.is_active() {
            return None;
        }
        let before = self
            .touched
            .iter()
            .filter_map(|&idx| {
                let tile = self.tiles[idx].as_ref()?;
                (!matches!(tile.backup, Backup::None)).then(|| (idx, tile.backup.clone(), tile.touch))
            })
            .collect();
        Some(TileWrites {
            w: self.w,
            h: self.h,
            tw: self.tw,
            th: self.th,
            base: self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.clone())).collect(),
            before,
            written: HashMap::new(),
            fresh: HashSet::new(),
            shown: HashMap::new(),
            damage: HashMap::new(),
            own: HashSet::new(),
            patches: None,
        })
    }

    /// Put `writes` (taken from this layer with `take_writes`) back: the written tiles get their
    /// new pixels, the pictures their damage, and the stroke ends (`end_stroke`, with the patches
    /// worked out by `TileWrites::end_stroke` if it ran). True if a history entry was made.
    pub fn put_writes(&mut self, writes: TileWrites) -> bool {
        let (stale, patches) = self.apply_writes(writes);
        self.finish_stroke_with(None, if stale { None } else { patches })
    }

    /// Put `writes` back while the stroke goes on (it is written here from now on): the tiles
    /// and the damage as `put_writes`, the stroke not ended (its undo step is worked out here at
    /// its end).
    pub fn merge_writes(&mut self, writes: TileWrites) {
        self.apply_writes(writes);
    }

    /// The tiles and damage of `writes` into the layer. (Whether a tile had changed meanwhile,
    /// the patches if worked out.)
    fn apply_writes(&mut self, writes: TileWrites) -> (bool, Option<Vec<Patch>>) {
        let TileWrites { base, written, shown, damage, own, patches, .. } = writes;
        let mut stale = false;
        let mut written: Vec<(usize, (Arc<Vec<u32>>, IRect))> = written.into_iter().collect();
        written.sort_unstable_by_key(|w| w.0);
        for (idx, (pix, touch)) in written {
            let same = holds(&self.tiles[idx], shown.get(&idx).or(base[idx].as_ref()));
            if !same {
                // (Changed meanwhile: what is there now stays. The patches no longer describe
                // it, so the stroke is diffed here instead.)
                stale = true;
                continue;
            }
            let tile = self.tile_for_write_unmarked(idx, touch);
            tile.pix = pix;
        }
        self.apply_damage(damage, &own);
        drop(base);
        (stale, patches)
    }

    /// While the stroke goes on: the tiles `writes` finished since the last call go into the
    /// layer as they are (shared, nothing copied here; the next write there copies it on the
    /// writing thread), with their damage. So the document has the stroke a frame or two
    /// behind the GPU, as when it was written here, and everything built from the document
    /// meanwhile (zoomed-out pictures, the levels of a zoom) shows it. True if anything came.
    pub fn show_writes(&mut self, writes: &mut TileWrites) -> bool {
        if writes.fresh.is_empty() {
            return false;
        }
        let mut fresh: Vec<usize> = writes.fresh.drain().collect();
        fresh.sort_unstable();
        for idx in fresh {
            let Some((pix, touch)) = writes.written.get(&idx) else { continue };
            if !holds(&self.tiles[idx], writes.shown.get(&idx).or(writes.base[idx].as_ref())) {
                continue; // (changed meanwhile: `put_writes` sorts it out)
            }
            let (pix, touch) = (pix.clone(), *touch);
            let tile = self.tile_for_write_unmarked(idx, touch);
            tile.pix = pix.clone();
            writes.shown.insert(idx, pix);
        }
        let damage = std::mem::take(&mut writes.damage);
        let own = std::mem::take(&mut writes.own);
        self.apply_damage(damage, &own);
        true
    }

    /// Render damage gathered elsewhere, under one new revision.
    fn apply_damage(&mut self, damage: HashMap<usize, IRect>, own: &HashSet<usize>) {
        if damage.is_empty() {
            return;
        }
        let revision = bump_pixel_gen();
        for (picture, r) in damage {
            let m = &mut self.render[picture];
            m.revision = revision;
            m.damage = m.damage.union(r);
            if own.contains(&picture) {
                m.own = revision;
            }
        }
    }
}

/// Whether a tile slot holds exactly `pixels` (None: no tile).
fn holds(tile: &Option<Box<Tile>>, pixels: Option<&Arc<Vec<u32>>>) -> bool {
    match (tile, pixels) {
        (Some(tile), Some(was)) => Arc::ptr_eq(&tile.pix, was),
        (None, None) => true,
        _ => false,
    }
}

impl TileWrites {
    /// Work out the stroke's undo patches here (each tile it touched against what it was before
    /// it), so `Doc::put_writes` does not. After the last write.
    pub fn end_stroke(&mut self) {
        let mut tiles: Vec<(usize, Backup, IRect)> = self.before.clone();
        let earlier: HashSet<usize> = tiles.iter().map(|t| t.0).collect();
        for (&idx, (_, touch)) in &self.written {
            if let Some(t) = tiles.iter_mut().find(|t| t.0 == idx) {
                t.2 = t.2.union(*touch);
            } else if !earlier.contains(&idx) {
                let backup = match &self.base[idx] {
                    Some(pix) => Backup::Copy(pix.clone()),
                    None => Backup::Blank,
                };
                tiles.push((idx, backup, *touch));
            }
        }
        let diffs: Vec<Diff> = tiles
            .iter()
            .filter_map(|(idx, backup, r)| {
                let pix = match self.written.get(idx) {
                    Some((pix, _)) => pix.as_slice(),
                    None => self.base[*idx].as_ref()?.as_slice(),
                };
                Some(Diff { idx: *idx, backup, r: *r, pix })
            })
            .collect();
        self.patches = Some(par_map(&diffs, diff_patch).into_iter().flatten().collect());
    }

    /// The rows of `spans` clipped to `rect` and the canvas: (y, x0, x1) per row, or none.
    fn clip(&self, rect: IRect, spans: &[(i32, i32)], rows: usize) -> Vec<Option<(i32, i32, i32)>> {
        (0..rows.min(spans.len()))
            .map(|ry| {
                let y = rect.y0 + ry as i32;
                let (xa, xb) = spans[ry];
                let (xa, xb) = (xa.max(rect.x0).max(0), xb.min(rect.x1).min(self.w));
                (y >= 0 && y < self.h && xa < xb).then_some((y, xa, xb))
            })
            .collect()
    }
}

impl PixelSink for TileWrites {
    fn write_rect(&mut self, rect: IRect, px: &[u32]) {
        let rows = (rect.y1 - rect.y0).max(0) as usize;
        self.write_spans(rect, px, &vec![(rect.x0, rect.x1); rows]);
    }

    fn write_spans(&mut self, rect: IRect, px: &[u32], spans: &[(i32, i32)]) {
        let bw = (rect.x1 - rect.x0).max(0) as usize;
        let bh = (rect.y1 - rect.y0).max(0) as usize;
        if bw == 0 || px.len() < bw * bh {
            return;
        }
        let rows = self.clip(rect, spans, bh);
        // Per tile: its rows (a tile all of whose rows are written whole is new pixels only).
        let mut parts: std::collections::BTreeMap<usize, (IRect, i32)> = std::collections::BTreeMap::new();
        for &(y, xa, xb) in rows.iter().flatten() {
            let (ty, ly) = (y / TILE, y % TILE);
            for tx in xa / TILE..=(xb - 1) / TILE {
                let ox = tx * TILE;
                let local = IRect { x0: xa.max(ox) - ox, y0: ly, x1: xb.min(ox + TILE) - ox, y1: ly + 1 };
                let full = i32::from(local.x0 == 0 && local.x1 == TILE);
                parts.entry((ty * self.tw + tx) as usize).and_modify(|(r, n)| (*r, *n) = (r.union(local), *n + full)).or_insert((local, full));
            }
        }
        let (tw, th) = (self.tw, self.th);
        for (idx, (bbox, full)) in parts {
            let (tx, ty) = (idx as i32 % tw, idx as i32 / tw);
            let (ox, oy) = (tx * TILE, ty * TILE);
            let base = &self.base;
            let (pix, touch) = self.written.entry(idx).or_insert_with(|| {
                // (Copied from what it was, unless every pixel is about to be written.)
                let pix = match &base[idx] {
                    Some(pix) if full != TILE => pix.as_ref().clone(),
                    _ => vec![0; TILE_PIX],
                };
                (Arc::new(pix), IRect::EMPTY)
            });
            *touch = touch.union(bbox);
            // Shared with the document since `show_writes`: copied before writing, unless every
            // pixel is about to be written.
            if full == TILE && Arc::strong_count(pix) > 1 {
                *pix = Arc::new(vec![0; TILE_PIX]);
            }
            let pix = Arc::make_mut(pix);
            self.fresh.insert(idx);
            // Damage row by row, as `write_row` marks it (the box would spill into the
            // neighbours' borders where no row reached them), gathered per neighbour here.
            let mut near = [IRect::EMPTY; 9];
            for ly in bbox.y0..bbox.y1 {
                let ry = (oy + ly - rect.y0) as usize;
                let Some(Some((_, xa, xb))) = rows.get(ry) else { continue };
                let (xa, xb) = ((*xa).max(ox), (*xb).min(ox + TILE));
                if xa >= xb {
                    continue;
                }
                let local = IRect { x0: xa - ox, y0: ly, x1: xb - ox, y1: ly + 1 };
                render_marks(tw, th, idx, local, |picture, r, _| {
                    let (nx, ny) = (picture as i32 % tw, picture as i32 / tw);
                    let k = ((ny - ty + 1) * 3 + (nx - tx + 1)) as usize;
                    near[k] = near[k].union(r);
                });
                let from = ry * bw + (xa - rect.x0) as usize;
                let to = (ly * TILE + xa - ox) as usize;
                let w = (xb - xa) as usize;
                pix[to..to + w].copy_from_slice(&px[from..from + w]);
            }
            for (k, r) in near.into_iter().enumerate() {
                if r.x1 <= r.x0 || r.y1 <= r.y0 {
                    continue;
                }
                let picture = ((ty + k as i32 / 3 - 1) * tw + (tx + k as i32 % 3 - 1)) as usize;
                self.damage.entry(picture).and_modify(|d| *d = d.union(r)).or_insert(r);
                if k == 4 {
                    self.own.insert(picture);
                }
            }
        }
    }
}
