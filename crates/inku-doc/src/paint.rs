//! Painting into a layer: rectangles, spans and hulls of ink (clipped to the selection),
//! rows, and the flood fill.

use super::*;

/// One horizontal run of pixels: (row y, x start, x end exclusive), canvas coordinates.
pub(super) type Span = (i32, i32, i32);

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
    /// Fill a rectangle. Walks tile by tile (not row by row), and a big one is written by all
    /// CPU cores at once: the first dab of a huge brush can be most of the canvas.
    pub fn fill_rect(&mut self, r: IRect, ink: impl Into<Ink>) {
        self.fill_rect_inner(r, ink.into(), false);
    }

    /// `fill_rect` for the transform lift: ignores the selection and only touches tiles that
    /// already exist, so blanking a huge area never allocates the empty tiles inside it.
    pub(super) fn clear_existing_rect(&mut self, r: IRect) {
        self.fill_rect_inner(r, Ink::solid(0), true);
    }

    pub(super) fn fill_rect_inner(&mut self, r: IRect, ink: Ink, existing_only: bool) {
        let (xa, xb, ya, yb) = (r.x0.max(0), r.x1.min(self.w), r.y0.max(0), r.y1.min(self.h));
        if xa >= xb || ya >= yb {
            return;
        }
        if !existing_only && self.sel.is_active() {
            // Clipped to the selection, and written tile by tile like everything else.
            let spans: Vec<Span> = (ya..yb).map(|y| (y, xa, xb)).collect();
            self.paint_clipped(&spans, ink);
            return;
        }
        // Bookkeeping (creating tiles, undo copies) first, one tile at a time...
        let mut jobs = self.tiles_in(IRect { x0: xa, y0: ya, x1: xb, y1: yb });
        jobs.retain(|&(idx, _)| !existing_only || self.tiles[idx].is_some());
        for &(idx, local) in &jobs {
            self.tile_for_write(idx, local);
        }
        // ...then the pixels.
        self.write_tiles(&jobs, |pix, backup, _, local| write_rows(Arc::make_mut(pix).as_mut_slice(), backup, local, ink));
    }

    /// Runs `write` (its pixels, undo copy, index, part) on every tile of `jobs`: tile indices in
    /// ascending order with the part written, each made ready by `tile_for_write`. On all cores
    /// when there is much to write; a tile whose pixels are shared (with the undo, the renderer)
    /// is best copied in there too (`make_mut`), 256 KB each.
    pub(super) fn write_tiles(&mut self, jobs: &[(usize, IRect)], write: impl Fn(&mut Arc<Vec<u32>>, &Backup, usize, IRect) + Send + Sync) {
        let area: usize = jobs.iter().map(|(_, r)| (r.x1 - r.x0) as usize * (r.y1 - r.y0) as usize).sum();
        if jobs.len() < 4 || area < PARALLEL_MIN_PIXELS {
            for &(idx, local) in jobs {
                if let Some(t) = self.tiles[idx].as_deref_mut() {
                    write(&mut t.pix, &t.backup, idx, local);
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
        par_each(&mut work, |(tile, idx, local)| write(&mut tile.pix, &tile.backup, *idx, *local));
    }

    /// Paints `ink` on `spans` (sorted by row), but only on selected pixels when there is a
    /// selection.
    pub(super) fn paint_clipped(&mut self, spans: &[Span], ink: Ink) {
        if !self.sel.is_active() {
            self.paint_spans(spans, ink);
            return;
        }
        let mut runs = std::mem::take(&mut self.clip_buf);
        runs.clear();
        for &(y, a, b) in spans {
            self.sel.runs(y, a, b, &mut |x0, x1| runs.push((y, x0, x1)));
        }
        self.paint_spans(&runs, ink);
        self.clip_buf = runs;
    }

    /// Paints `ink` on many spans at once. `spans` must be inside the canvas and sorted by row
    /// (non-decreasing y), which is what `hull_rows` and the selection runs produce.
    ///
    /// The per-pixel result is identical to calling `fill_span_raw` per span, but the
    /// bookkeeping (create the tile, undo copy, touch/damage rectangles) happens once per
    /// *tile* instead of once per row per tile. For a huge brush that is the difference
    /// between ~10^5 and ~10^2 bookkeeping calls for every single input sample.
    pub(super) fn paint_spans(&mut self, spans: &[Span], ink: Ink) {
        if spans.is_empty() {
            return;
        }
        let (y_first, y_last) = (spans[0].0, spans[spans.len() - 1].0);
        let ty0 = fdiv(y_first, TILE).max(0);
        let ty1 = fdiv(y_last, TILE).min(self.th - 1);
        for ty in ty0..=ty1 {
            let oy = ty * TILE;
            // The spans whose row lies in this tile row.
            let lo = spans.partition_point(|s| s.0 < oy);
            let hi = spans.partition_point(|s| s.0 < oy + TILE);
            if lo >= hi {
                continue;
            }
            let band = &spans[lo..hi];
            let (mut xmin, mut xmax) = (i32::MAX, i32::MIN);
            for &(_, a, b) in band {
                xmin = xmin.min(a);
                xmax = xmax.max(b);
            }
            let tx0 = fdiv(xmin, TILE).max(0);
            let tx1 = fdiv(xmax - 1, TILE).min(self.tw - 1);
            if tx1 < tx0 {
                continue;
            }
            // 1. Which part of each tile of this tile row is written?
            let mut local = vec![IRect::EMPTY; (tx1 - tx0 + 1) as usize];
            for &(y, a, b) in band {
                let ly = y - oy;
                for tx in fdiv(a, TILE).max(tx0)..=fdiv(b - 1, TILE).min(tx1) {
                    let ox = tx * TILE;
                    let (lx0, lx1) = (a.max(ox) - ox, b.min(ox + TILE) - ox);
                    if lx0 < lx1 {
                        let r = &mut local[(tx - tx0) as usize];
                        *r = r.union(IRect { x0: lx0, y0: ly, x1: lx1, y1: ly + 1 });
                    }
                }
            }
            // 2. Bookkeeping, once per tile.
            let jobs: Vec<(usize, IRect)> =
                (0..).zip(&local).filter(|(_, r)| r.x1 > r.x0).map(|(k, r)| ((ty * self.tw + tx0 + k) as usize, *r)).collect();
            for &(idx, local) in &jobs {
                self.tile_for_write(idx, local);
            }
            // 3. The pixels.
            let tw = self.tw;
            self.write_tiles(&jobs, |pix, backup, idx, _| {
                let ox = idx as i32 % tw * TILE;
                let pix = Arc::make_mut(pix).as_mut_slice();
                for &(y, a, b) in band {
                    let (lx0, lx1) = (a.max(ox) - ox, b.min(ox + TILE) - ox);
                    if lx0 < lx1 {
                        let base = (y - oy) * TILE;
                        paint_run(pix, backup, (base + lx0) as usize..(base + lx1) as usize, ink);
                    }
                }
            });
        }
    }

    /// Fill everything swept between squares `a` and `b`. (Strokes use `raster::square_sweep`; this is
    /// the plain version the tests compare it against.)
    #[cfg(test)]
    pub fn fill_hull(&mut self, a: IRect, b: IRect, ink: impl Into<Ink>) {
        let ink: Ink = ink.into();
        hull_rows(a, b, |y, x0, x1| self.fill_span(y, x0, x1, ink));
    }

    /// Like `fill_hull`, for a stroke whose square `a` is already painted with `ink`: only the
    /// pixels the move to `b` adds (`raster::square_sweep`, what strokes use) are written. The
    /// tests check it paints the same picture as `fill_hull`.
    #[cfg(test)]
    pub fn extend_hull(&mut self, a: IRect, b: IRect, ink: impl Into<Ink>) {
        let mut spans = Vec::new();
        inku_core::raster::square_sweep(Some(a), b, self.w, self.h, &mut spans);
        self.paint_clipped(&spans, ink.into());
    }

    /// Paints `ink` on pixels x in [xa, xb) of row `y`, but only the selected ones when there is
    /// a selection: the plain version the tests compare the others against.
    #[cfg(test)]
    pub(super) fn fill_span(&mut self, y: i32, xa: i32, xb: i32, ink: impl Into<Ink>) {
        let ink: Ink = ink.into();
        if !self.sel.is_active() {
            self.fill_span_raw(y, xa, xb, ink);
            return;
        }
        let mut runs = std::mem::take(&mut self.run_buf);
        runs.clear();
        self.sel.runs(y, xa, xb, &mut |a, b| runs.push((a, b)));
        for &(a, b) in &runs {
            self.fill_span_raw(y, a, b, ink);
        }
        self.run_buf = runs;
    }

    /// Paints `ink` on pixels x in [xa, xb) of row `y`, tile by tile.
    #[cfg(test)]
    pub(super) fn fill_span_raw(&mut self, y: i32, xa: i32, xb: i32, ink: Ink) {
        let (xa, xb) = (xa.max(0), xb.min(self.w));
        if y < 0 || y >= self.h || xa >= xb {
            return;
        }
        let ty = y / TILE;
        let ly = y - ty * TILE;
        for tx in xa / TILE..=(xb - 1) / TILE {
            let ox = tx * TILE;
            let (lx0, lx1) = (xa.max(ox) - ox, xb.min(ox + TILE) - ox);
            let idx = (ty * self.tw + tx) as usize;
            let tile = self.tile_for_write(idx, IRect { x0: lx0, y0: ly, x1: lx1, y1: ly + 1 });
            let base = (ly * TILE) as usize;
            paint_run(Arc::make_mut(&mut tile.pix).as_mut_slice(), &tile.backup, base + lx0 as usize..base + lx1 as usize, ink);
        }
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
