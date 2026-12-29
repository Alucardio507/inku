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
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// Cores a readback is written on once the stroke is waited for.
const WRITERS: usize = 6;

/// Where a brush readback's pixels are written.
pub trait PixelSink {
    /// One span per row of `rect`: row `ry` (from `rect.y0`) gets canvas x
    /// `spans[ry].0..spans[ry].1` (empty: nothing there) from `px`, row-major over `rect`.
    fn write_spans(&mut self, rect: IRect, px: &[u32], spans: &[(i32, i32)]);
}

/// Row by row on this thread, as part of the stroke: for a small picture (a brush's preview) and
/// a stroke whose GPU failed. (The canvas's strokes are written through `TileWrites`.)
impl PixelSink for Doc {
    fn write_spans(&mut self, rect: IRect, px: &[u32], spans: &[(i32, i32)]) {
        let bw = (rect.x1 - rect.x0).max(0) as usize;
        for (y, xa, xb) in clip_spans(rect, spans, (self.w, self.h)).into_iter().flatten() {
            let from = (y - rect.y0) as usize * bw + (xa - rect.x0) as usize;
            self.write_row(y, xa, &px[from..from + (xb - xa) as usize]);
        }
    }
}

/// A layer's tiles as they were when taken, and what has been written over them since (on any
/// thread), with the pictures they show in and, once `end_stroke` ran, the stroke's undo patches.
pub struct TileWrites {
    w: i32,
    h: i32,
    tw: i32,
    th: i32,
    /// What may be written (None: everything).
    sel: Option<Selection>,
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
    /// The pictures changed, and whether the tile itself was (not only its border).
    changed: HashMap<usize, bool>,
    patches: Option<Vec<Patch>>,
    /// Set when the pen has lifted: what is left is waited for, and may take several cores.
    pub lifted: Arc<AtomicBool>,
}

impl Doc {
    /// The layer's tiles, for writing a stroke elsewhere (`TileWrites`), clipped to the
    /// selection as here. None outside a stroke.
    pub fn take_writes(&self) -> Option<TileWrites> {
        if !self.in_stroke {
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
            sel: self.sel.is_active().then(|| self.sel.clone()),
            base: self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.clone())).collect(),
            before,
            written: HashMap::new(),
            fresh: HashSet::new(),
            shown: HashMap::new(),
            changed: HashMap::new(),
            patches: None,
            lifted: Arc::default(),
        })
    }

    /// Put `writes` (taken from this layer with `take_writes`) back: the written tiles get their
    /// new pixels, the pictures a new revision, and the stroke ends (`end_stroke`, with the patches
    /// worked out by `TileWrites::end_stroke` if it ran). True if a history entry was made.
    pub fn put_writes(&mut self, writes: TileWrites) -> bool {
        let TileWrites { base, written, shown, changed, patches, .. } = writes;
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
        self.mark_changed(changed);
        self.finish_stroke_with(None, if stale { None } else { patches })
    }

    /// While the stroke goes on: the tiles `writes` finished since the last call go into the
    /// layer as they are (shared, nothing copied here; the next write there copies it on the
    /// writing thread). So the document has the stroke a frame or two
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
        self.mark_changed(std::mem::take(&mut writes.changed));
        true
    }

    /// One new revision for the pictures changed elsewhere (`TileWrites::changed`).
    fn mark_changed(&mut self, changed: HashMap<usize, bool>) {
        if changed.is_empty() {
            return;
        }
        let revision = bump_pixel_gen();
        for (picture, own) in changed {
            let m = &mut self.render[picture];
            m.revision = revision;
            if own {
                m.own = revision;
                m.from = None;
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
}

impl PixelSink for TileWrites {
    fn write_spans(&mut self, rect: IRect, px: &[u32], spans: &[(i32, i32)]) {
        let bw = (rect.x1 - rect.x0).max(0) as usize;
        let bh = (rect.y1 - rect.y0).max(0) as usize;
        if bw == 0 || px.len() < bw * bh {
            return;
        }
        let rows = clip_spans(rect, spans, (self.w, self.h));
        // Per tile: its rows (a tile all of whose rows are written whole is new pixels only).
        let parts = tile_parts(&rows, self.tw);
        let (tw, th) = (self.tw, self.th);
        // (Each tile on its own. While drawing on this thread alone: the frames want the cores. Once the pen has
        // lifted on several: a brush thousands of pixels wide leaves hundreds of megabytes, and the next stroke waits.)
        let mut tiles: Vec<_> = parts.into_iter().map(|(idx, part)| (idx, part, self.written.remove(&idx), [false; 9])).collect();
        let (base, sel) = (&self.base, self.sel.as_ref());
        let share = if self.lifted.load(Relaxed) { tiles.len().div_ceil(WRITERS) } else { tiles.len() };
        inku_core::compute::par_chunks(&mut tiles, share, |_, tiles| tiles.iter_mut().for_each(|(idx, (bbox, full), written, near)| {
            let (idx, tx, ty) = (*idx, *idx as i32 % tw, *idx as i32 / tw);
            let (ox, oy) = (tx * TILE, ty * TILE);
            // The rows written here: (y, from, to), only what is selected.
            let mut runs: Vec<(i32, i32, i32)> = Vec::new();
            for y in oy + bbox.y0..oy + bbox.y1 {
                let Some(Some((_, xa, xb))) = rows.get((y - rect.y0) as usize) else { continue };
                let (xa, xb) = ((*xa).max(ox), (*xb).min(ox + TILE));
                match sel {
                    _ if xa >= xb => {}
                    Some(sel) => sel.runs(y, xa, xb, &mut |a, b| runs.push((y, a, b))),
                    None => runs.push((y, xa, xb)),
                }
            }
            if runs.is_empty() {
                return;
            }
            let whole = *full == TILE && sel.is_none();
            let (pix, touch) = written.get_or_insert_with(|| {
                // (Copied from what it was, unless every pixel is about to be written.)
                let pix = match &base[idx] {
                    Some(pix) if !whole => pix.as_ref().clone(),
                    _ => vec![0; TILE_PIX],
                };
                (Arc::new(pix), IRect::EMPTY)
            });
            // Shared with the document since `show_writes`: copied before writing, unless every
            // pixel is about to be written.
            if whole && Arc::strong_count(pix) > 1 {
                *pix = Arc::new(vec![0; TILE_PIX]);
            }
            let pix = Arc::make_mut(pix);
            for (y, xa, xb) in runs {
                // The pictures it shows in, row by row, as `write_row` marks them (the box would spill into the
                // neighbours' borders where no row reached them), gathered per neighbour here.
                let local = IRect { x0: xa - ox, y0: y - oy, x1: xb - ox, y1: y - oy + 1 };
                *touch = touch.union(local);
                render_marks(tw, th, idx, local, |picture, _| {
                    let (nx, ny) = (picture as i32 % tw, picture as i32 / tw);
                    near[((ny - ty + 1) * 3 + (nx - tx + 1)) as usize] = true;
                });
                let from = (y - rect.y0) as usize * bw + (xa - rect.x0) as usize;
                let to = (local.y0 * TILE + local.x0) as usize;
                let w = (xb - xa) as usize;
                pix[to..to + w].copy_from_slice(&px[from..from + w]);
            }
        }));
        for (idx, _, written, near) in tiles {
            let (tx, ty) = (idx as i32 % tw, idx as i32 / tw);
            let Some(written) = written else { continue }; // (nothing selected there)
            self.written.insert(idx, written);
            self.fresh.insert(idx);
            for k in (0..9).filter(|&k| near[k]) {
                let picture = ((ty + k as i32 / 3 - 1) * tw + (tx + k as i32 % 3 - 1)) as usize;
                *self.changed.entry(picture).or_default() |= k == 4;
            }
        }
    }
}
