//! Live previews over a layer (effects): the base the preview is computed from, showing it,
//! and the layer thumbnails.

use super::*;

/// A layer as an effect found it (`Doc::preview_base`): its tiles, shared with the layer, and
/// its selection. `Send`, so a preview's tiles are put together on the effect's worker thread
/// and the UI thread only swaps them in (`Doc::show_prepared`).
pub struct PreviewBase {
    pub(super) w: i32,
    pub(super) h: i32,
    pub(super) tw: i32,
    pub(super) tiles: Vec<Option<Arc<Vec<u32>>>>,
    pub(super) sel: Selection,
}

/// A whole-layer preview against a `PreviewBase`: per grid cell, `None` where it equals the
/// base, otherwise the new tile and the box (tile coordinates) of the pixels that differ.
pub struct PreparedPixels {
    pub(super) w: i32,
    pub(super) h: i32,
    pub(super) cells: Vec<Option<(Arc<Vec<u32>>, IRect)>>,
}

impl PreviewBase {
    /// Whether a preview may change every pixel (no selection limits it).
    pub fn selects_all(&self) -> bool {
        !self.sel.is_active() || self.sel.is_all()
    }

    /// The layer's width and height.
    pub fn size(&self) -> (usize, usize) {
        (self.w as usize, self.h as usize)
    }

    /// Every pixel of the layer, premultiplied, in row order (what an effect works on), into
    /// `out` (`w * h` of them, all overwritten). On all cores, a band of rows per tile row.
    pub fn read_into(&self, out: &mut [u32]) {
        let w = self.w as usize;
        let mut bands: Vec<(i32, &mut [u32])> = out.chunks_mut(TILE as usize * w).enumerate().map(|(i, c)| (i as i32, c)).collect();
        par_each(&mut bands, |(ty, band)| {
            for tx in 0..self.tw {
                let tile = self.tiles[(*ty * self.tw + tx) as usize].as_deref();
                let x0 = (tx * TILE) as usize;
                let cols = TILE.min(self.w - tx * TILE) as usize;
                for (ly, row) in band.chunks_mut(w).enumerate() {
                    let from = ly * TILE as usize;
                    match tile {
                        Some(pix) => row[x0..x0 + cols].copy_from_slice(&pix[from..from + cols]),
                        None => row[x0..x0 + cols].fill(0),
                    }
                }
            }
        });
    }

    /// The tiles `px` (premultiplied, `w * h`, row order) gives this layer (only selected pixels
    /// change when there is a selection), built on all cores. A tile that does not change is not copied. `None` if `px` is the
    /// wrong size.
    pub fn prepare(&self, px: &[u32]) -> Option<PreparedPixels> {
        let (w, h) = (self.w as usize, self.h as usize);
        if px.len() != w * h {
            return None;
        }
        let cells: Vec<usize> = (0..self.tiles.len()).collect();
        let cells = par_map(&cells, |&idx| self.prepare_tile(px, idx));
        Some(PreparedPixels { w: self.w, h: self.h, cells })
    }

    pub(super) fn prepare_tile(&self, px: &[u32], idx: usize) -> Option<(Arc<Vec<u32>>, IRect)> {
        let w = self.w as usize;
        let (tx, ty) = (idx as i32 % self.tw, idx as i32 / self.tw);
        let (x0, y0) = (tx * TILE, ty * TILE);
        let cols = TILE.min(self.w - x0);
        let rows = TILE.min(self.h - y0);
        let base = self.tiles[idx].as_deref();
        let mut out: Option<Vec<u32>> = None;
        let mut changed = IRect::EMPTY;
        let mut runs: Vec<(i32, i32)> = Vec::new();
        for ly in 0..rows {
            let y = y0 + ly;
            runs.clear();
            if self.sel.is_active() {
                self.sel.runs(y, x0, x0 + cols, &mut |a, b| runs.push((a.max(x0), b.min(x0 + cols))));
            } else {
                runs.push((x0, x0 + cols));
            }
            let row = (ly * TILE) as usize;
            for &(a, b) in &runs {
                if a >= b {
                    continue;
                }
                let (la, lb) = ((a - x0) as usize, (b - x0) as usize);
                let new = &px[y as usize * w + a as usize..y as usize * w + b as usize];
                let old = |i: usize| base.map_or(0, |p| p[row + i]);
                let Some(first) = (0..new.len()).find(|&i| new[i] != old(la + i)) else { continue };
                let last = (0..new.len()).rev().find(|&i| new[i] != old(la + i)).unwrap_or(first);
                let dst = out.get_or_insert_with(|| base.map_or_else(|| vec![0; TILE_PIX], |p| p.clone()));
                dst[row + la..row + lb].copy_from_slice(new);
                changed = changed.union(IRect { x0: (la + first) as i32, y0: ly, x1: (la + last + 1) as i32, y1: ly + 1 });
            }
        }
        out.map(|pix| (Arc::new(pix), changed))
    }
}

impl Doc {
    /// A cheap stamp for UI previews. It changes whenever a tile that belongs to this layer
    /// changes, without reading the pixels or allocating a full-size image.
    pub(super) fn preview_stamp(&self) -> u64 {
        let mut stamp = 0xcbf2_9ce4_8422_2325u64;
        for (index, (tile, meta)) in self.tiles.iter().zip(&self.render).enumerate() {
            if tile.is_some() {
                stamp = stamp.wrapping_mul(0x0000_0100_0000_01B3)
                    ^ meta.revision.rotate_left((index % 63) as u32)
                    ^ index as u64;
            }
        }
        stamp
    }

    /// A small RGBA preview cropped to the non-transparent pixel bounds of the layer. The scan
    /// for the bounds visits only allocated tile interiors; the thumbnail itself uses a regular
    /// 4x4 area sample per output pixel, so even a 4096-square layer stays cheap to display.
    pub(super) fn thumbnail_rgba(&self, max_w: u32, max_h: u32) -> Option<(u32, u32, Vec<u8>)> {
        if max_w == 0 || max_h == 0 {
            return None;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (self.w, self.h, 0, 0);
        for ty in 0..self.th {
            for tx in 0..self.tw {
                let tile_index = (ty * self.tw + tx) as usize;
                let Some(tile) = self.tiles.get(tile_index).and_then(Option::as_ref) else { continue };
                let ox = tx * TILE;
                let oy = ty * TILE;
                let cols = TILE.min(self.w - ox) as usize;
                let rows = TILE.min(self.h - oy) as usize;
                let pixels = tile.pix.as_slice();
                for ly in 0..rows {
                    let start = ly * TILE as usize;
                    let row = &pixels[start..start + cols];
                    let Some(first) = row.iter().position(|p| p.to_ne_bytes()[3] != 0) else { continue };
                    let last = row.iter().rposition(|p| p.to_ne_bytes()[3] != 0).unwrap_or(first);
                    x0 = x0.min(ox + first as i32);
                    x1 = x1.max(ox + last as i32 + 1);
                    y0 = y0.min(oy + ly as i32);
                    y1 = y1.max(oy + ly as i32 + 1);
                }
            }
        }
        if x1 <= x0 || y1 <= y0 {
            return None;
        }

        let bw = (x1 - x0) as u32;
        let bh = (y1 - y0) as u32;
        let scale = (max_w as f64 / bw as f64).min(max_h as f64 / bh as f64);
        let out_w = ((bw as f64 * scale).round() as u32).clamp(1, max_w);
        let out_h = ((bh as f64 * scale).round() as u32).clamp(1, max_h);
        const SAMPLES: u32 = 4;
        let mut out = vec![0u8; out_w as usize * out_h as usize * 4];
        for py in 0..out_h {
            let sy0 = y0 as u32 + py * bh / out_h;
            let sy1 = y0 as u32 + ((py + 1) * bh / out_h).max(py * bh / out_h + 1).min(bh);
            for px in 0..out_w {
                let sx0 = x0 as u32 + px * bw / out_w;
                let sx1 = x0 as u32 + ((px + 1) * bw / out_w).max(px * bw / out_w + 1).min(bw);
                let (span_x, span_y) = (sx1 - sx0, sy1 - sy0);
                let mut sum = [0u32; 4];
                for iy in 0..SAMPLES {
                    let y = (sy0 + ((2 * iy + 1) * span_y) / (2 * SAMPLES)).min(y1 as u32 - 1) as i32;
                    for ix in 0..SAMPLES {
                        let x = (sx0 + ((2 * ix + 1) * span_x) / (2 * SAMPLES)).min(x1 as u32 - 1) as i32;
                        let channels = self.pixel_at(x, y).to_ne_bytes();
                        for k in 0..4 {
                            sum[k] += channels[k] as u32;
                        }
                    }
                }
                let dst = (py as usize * out_w as usize + px as usize) * 4;
                let count = SAMPLES * SAMPLES;
                for k in 0..4 {
                    out[dst + k] = ((sum[k] + count / 2) / count) as u8;
                }
            }
        }
        Some((out_w, out_h, out))
    }

    /// What an effect's previews start from: this layer's tiles (shared, nothing is copied) and
    /// its selection, as they are now. See `PreviewBase::prepare` and `show_prepared`.
    pub fn preview_base(&self) -> PreviewBase {
        PreviewBase {
            w: self.w,
            h: self.h,
            tw: self.tw,
            tiles: self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.clone())).collect(),
            sel: self.sel.clone(),
        }
    }

    /// The open preview as `show_prepared` takes it (its tiles shared, nothing copied), so it can
    /// be put aside while the original shows (`abort_stroke`) and brought back unchanged.
    /// `None` when no preview is open.
    pub fn open_preview(&self) -> Option<PreparedPixels> {
        if !self.in_stroke {
            return None;
        }
        let cells = self
            .tiles
            .iter()
            .map(|t| t.as_ref().filter(|t| !matches!(t.backup, Backup::None)).map(|t| (t.pix.clone(), t.touch)))
            .collect();
        Some(PreparedPixels { w: self.w, h: self.h, cells })
    }

    /// Shows a preview worked out by `PreviewBase::prepare` as an OPEN stroke (keep it with
    /// `end_stroke`, drop it with `abort_stroke`), without touching a pixel: each changed tile gets the prepared tile, a tile the previous
    /// preview changed and this one does not gets the original back. A previous preview of the
    /// same base stays open and is replaced; only the tiles that differ from it get new
    /// pictures. False (nothing changed) if the layer is no longer what `base` was taken from.
    pub fn show_prepared(&mut self, base: &PreviewBase, prep: PreparedPixels) -> bool {
        let n = self.tiles.len();
        if (base.w, base.h, prep.w, prep.h) != (self.w, self.h, self.w, self.h) || base.tiles.len() != n || prep.cells.len() != n {
            return false;
        }
        // Every tile must be the base's, either still in place or kept as this open stroke's backup.
        let matches_base = |i: usize, t: &Option<Box<Tile>>| match (t, &base.tiles[i]) {
            (None, None) => true,
            (Some(t), b) => match (&t.backup, b) {
                (Backup::None, Some(b)) => Arc::ptr_eq(&t.pix, b),
                (Backup::Copy(c), Some(b)) => Arc::ptr_eq(c, b),
                (Backup::Blank, None) => true,
                _ => false,
            },
            (None, Some(_)) => false,
        };
        if self.tiles.iter().enumerate().any(|(i, t)| !matches_base(i, t)) {
            return false;
        }
        if !self.in_stroke {
            self.begin_stroke();
        }
        let PreparedPixels { cells, .. } = prep;
        for (idx, cell) in cells.into_iter().enumerate() {
            let tile = &mut self.tiles[idx];
            match cell {
                Some((pix, changed)) => {
                    let tile = match tile {
                        Some(t) => t,
                        None => tile.insert(Box::new(Tile { pix: Arc::new(Vec::new()), backup: Backup::Blank, touch: IRect::EMPTY })),
                    };
                    if Arc::ptr_eq(&tile.pix, &pix) {
                        continue;
                    }
                    if matches!(tile.backup, Backup::None) {
                        tile.backup = Backup::Copy(tile.pix.clone());
                        tile.touch = IRect::EMPTY;
                    }
                    if !self.touched.contains(&idx) {
                        self.touched.push(idx);
                    }
                    let touched = tile.touch.union(changed);
                    tile.pix = pix;
                    tile.touch = changed;
                    mark_render(&mut self.render, self.tw, self.th, idx, touched);
                }
                // Same as the base: undo what an earlier preview did here, if anything, and
                // take the tile out of the open stroke (as `abort_stroke` does), so keeping
                // this preview leaves it alone.
                None => {
                    let Some(t) = tile.as_mut() else { continue };
                    let touched = std::mem::replace(&mut t.touch, IRect::EMPTY);
                    match std::mem::replace(&mut t.backup, Backup::None) {
                        Backup::None => continue,
                        Backup::Copy(before) => t.pix = before,
                        Backup::Blank => *tile = None,
                    }
                    mark_render(&mut self.render, self.tw, self.th, idx, touched);
                }
            }
        }
        true
    }
}
