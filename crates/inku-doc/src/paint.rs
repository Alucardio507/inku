//! Writing pixels into a layer: a filled rectangle, rows (clipped to the selection), and many
//! tiles at once.

use super::*;

/// A whole tile, in tile coordinates.
pub(super) const WHOLE_TILE: IRect = IRect { x0: 0, y0: 0, x1: TILE, y1: TILE };

/// Canvas rows of pixels to write, one per row of a rectangle: (y, x0, x1), or none.
pub(super) type Rows = Vec<Option<(i32, i32, i32)>>;

/// `spans` (canvas x, one per row of `rect`) clipped to `rect` and to a canvas of size `canvas`.
pub(super) fn clip_spans(rect: IRect, spans: &[(i32, i32)], canvas: (i32, i32)) -> Rows {
    (rect.y0..rect.y1)
        .zip(spans)
        .map(|(y, &(xa, xb))| {
            let (xa, xb) = (xa.max(rect.x0).max(0), xb.min(rect.x1).min(canvas.0));
            (y >= 0 && y < canvas.1 && xa < xb).then_some((y, xa, xb))
        })
        .collect()
}

/// What `rows` cover of each tile (by index, in order): the box in tile coordinates, and how many
/// rows cover the tile's whole width (`TILE` of them: all its pixels are new).
pub(super) fn tile_parts(rows: &Rows, tw: i32) -> std::collections::BTreeMap<usize, (IRect, i32)> {
    let mut parts = std::collections::BTreeMap::new();
    for &(y, xa, xb) in rows.iter().flatten() {
        let (ty, ly) = (y / TILE, y % TILE);
        for tx in xa / TILE..=(xb - 1) / TILE {
            let ox = tx * TILE;
            let local = IRect { x0: xa.max(ox) - ox, y0: ly, x1: xb.min(ox + TILE) - ox, y1: ly + 1 };
            let idx = (ty * tw + tx) as usize;
            let (bounds, full) = parts.entry(idx).or_insert((IRect::EMPTY, 0));
            *bounds = bounds.union(local);
            *full += i32::from(local.x0 == 0 && local.x1 == TILE);
        }
    }
    parts
}

/// Premultiplied "source over destination" for one pixel.
#[inline]
pub(super) fn over(src: u32, dst: u32) -> u32 {
    let s = src.to_ne_bytes();
    match s[3] {
        255 => src,
        0 => dst,
        sa => {
            let ia = 255 - sa as u32;
            let d = dst.to_ne_bytes();
            let c = |s: u8, d: u8| {
                let t = d as u32 * ia + 128;
                (s as u32 + ((t + (t >> 8)) >> 8)).min(255) as u8
            };
            u32::from_ne_bytes([c(s[0], d[0]), c(s[1], d[1]), c(s[2], d[2]), c(s[3], d[3])])
        }
    }
}

impl Doc {
    /// Fill a rectangle with one pixel value (only what is selected). Walks tile by tile, and a
    /// big one is written by all CPU cores at once.
    pub fn fill_rect(&mut self, r: IRect, pixel: u32) {
        if self.sel.is_active() {
            let (xa, xb) = (r.x0.max(0), r.x1.min(self.w));
            let row = vec![pixel; (xb - xa).max(0) as usize];
            (r.y0.max(0)..r.y1.min(self.h)).for_each(|y| self.write_row(y, xa, &row));
            return;
        }
        self.fill_tiles(self.tiles_in(r), pixel);
    }

    /// Blanks a rectangle for the transform lift: ignores the selection and only touches tiles
    /// that already exist, so a huge area never allocates the empty tiles inside it.
    pub(super) fn clear_existing_rect(&mut self, r: IRect) {
        let mut jobs = self.tiles_in(r);
        jobs.retain(|&(idx, _)| self.tiles[idx].is_some());
        self.fill_tiles(jobs, 0);
    }

    /// Fill the given part of each tile: the bookkeeping (creating tiles, undo copies) first,
    /// one tile at a time, then the pixels.
    fn fill_tiles(&mut self, jobs: Vec<(usize, IRect)>, pixel: u32) {
        for &(idx, local) in &jobs {
            self.tile_for_write(idx, local);
        }
        // (A tile filled whole shares the one allocation of that colour: nothing to write.)
        let flat = jobs.iter().any(|j| j.1 == WHOLE_TILE).then(|| tile::shared_uniform(pixel));
        self.write_tiles(&jobs, |pix, _, l| {
            if let Some(flat) = flat.as_ref().filter(|_| l == WHOLE_TILE) {
                *pix = flat.clone();
                return;
            }
            let pix = Arc::make_mut(pix);
            for y in l.y0..l.y1 {
                pix[(y * TILE + l.x0) as usize..(y * TILE + l.x1) as usize].fill(pixel);
            }
        });
    }

    /// Runs `write` (its pixels, index, part) on every tile of `jobs`: tile indices in
    /// ascending order with the part written, each made ready by `tile_for_write`. On all cores
    /// when there is much to write; a tile whose pixels are shared (with the undo, the renderer)
    /// is best copied in there too (`make_mut`), 256 KB each.
    pub(super) fn write_tiles(&mut self, jobs: &[(usize, IRect)], write: impl Fn(&mut Arc<Vec<u32>>, usize, IRect) + Send + Sync) {
        let area: usize = jobs.iter().map(|(_, r)| (r.x1 - r.x0) as usize * (r.y1 - r.y0) as usize).sum();
        if jobs.len() < 4 || area < PARALLEL_MIN_PIXELS {
            for &(idx, local) in jobs {
                if let Some(t) = self.tiles[idx].as_deref_mut() {
                    write(&mut t.pix, idx, local);
                }
            }
            return;
        }
        let mut work: Vec<(&mut Tile, usize, IRect)> = Vec::with_capacity(jobs.len());
        let mut tiles = self.tiles.iter_mut().enumerate();
        for &(idx, local) in jobs {
            if let Some(tile) = tiles.by_ref().find(|(i, _)| *i == idx).and_then(|(_, slot)| slot.as_deref_mut()) {
                work.push((tile, idx, local));
            }
        }
        par_each(&mut work, |(tile, idx, local)| write(&mut tile.pix, *idx, *local));
    }

    /// Replaces the pixels of one row, starting at x = `xa`, with `row` (premultiplied, no
    /// blending), but only the selected ones when there is a selection. This is how the blend
    /// tool writes its smear: every pixel gets its own value, and it can be undone like any
    /// other stroke.
    pub fn write_row(&mut self, y: i32, xa: i32, row: &[u32]) {
        if !self.sel.is_active() {
            self.put_row(y, xa, row);
            return;
        }
        let xb = xa + row.len() as i32;
        let mut runs = std::mem::take(&mut self.run_buf);
        runs.clear();
        self.sel.runs(y, xa, xb, &mut |a, b| runs.push((a, b)));
        for &(a, b) in &runs {
            if a >= xa && b <= xb && a < b {
                self.put_row(y, a, &row[(a - xa) as usize..(b - xa) as usize]);
            }
        }
        self.run_buf = runs;
    }

    /// `write_row` without the selection, tile by tile.
    pub(super) fn put_row(&mut self, y: i32, xa: i32, row: &[u32]) {
        let xb = xa + row.len() as i32;
        if row.is_empty() || y < 0 || y >= self.h || xa < 0 || xb > self.w {
            return;
        }
        let ty = y / TILE;
        let ly = y - ty * TILE;
        for tx in xa / TILE..=(xb - 1) / TILE {
            let ox = tx * TILE;
            let (lx0, lx1) = (xa.max(ox) - ox, xb.min(ox + TILE) - ox);
            let src = &row[(ox + lx0 - xa) as usize..(ox + lx1 - xa) as usize];
            let idx = (ty * self.tw + tx) as usize;
            let tile = self.tile_for_write(idx, IRect { x0: lx0, y0: ly, x1: lx1, y1: ly + 1 });
            let base = (ly * TILE) as usize;
            Arc::make_mut(&mut tile.pix)[base + lx0 as usize..base + lx1 as usize].copy_from_slice(src);
        }
    }
}
