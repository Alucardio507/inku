//! A layer's pixels as a whole: reading them (a pixel, a row, all of it, its alpha runs),
//! writing them back, recolouring, resizing and duplicating.

use super::*;

/// An edit of a whole layer that makes every pixel from itself alone. The GPU canvas does the
/// same to the tiles it holds instead of getting them all again (`flat.wgsl`, the same integer
/// maths).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelMap {
    /// White becomes black, black white, every colour its opposite (blue becomes yellow, red
    /// cyan), and every pixel keeps its alpha. The tiles are premultiplied, where "255 - c" is
    /// `alpha - c`, so it is exact integer maths: inverting twice gives back precisely the same
    /// picture, semi-transparent pixels included (if no colour is over its alpha).
    Invert,
    /// This colour at the pixel's own opacity.
    Colour((u8, u8, u8)),
}

impl PixelMap {
    pub fn apply(self, value: u32) -> u32 {
        match self {
            PixelMap::Invert => invert(value),
            PixelMap::Colour((r, g, b)) => {
                let a = value.to_ne_bytes()[3];
                if a == 0 {
                    return value;
                }
                let m = |c: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
                u32::from_ne_bytes([m(r), m(g), m(b), a])
            }
        }
    }
}

fn invert(value: u32) -> u32 {
    let [r, g, b, a] = value.to_ne_bytes();
    if a == 0 {
        return value;
    }
    u32::from_ne_bytes([a.saturating_sub(r), a.saturating_sub(g), a.saturating_sub(b), a])
}

/// Whether inverting the pixel twice gives it back: no colour over its alpha (or no alpha).
fn premultiplied(value: u32) -> bool {
    let [r, g, b, a] = value.to_ne_bytes();
    (a == 0) | ((r <= a) & (g <= a) & (b <= a))
}

impl Doc {
    /// The pixel value at canvas (x, y); 0 (blank paper) for empty tiles.
    pub fn pixel_at(&self, x: i32, y: i32) -> u32 {
        let (tx, ty) = (x / TILE, y / TILE);
        match &self.tiles[(ty * self.tw + tx) as usize] {
            Some(t) => t.pix[((y - ty * TILE) * TILE + (x - tx * TILE)) as usize],
            None => 0,
        }
    }

    /// This document alone, as RGB8 over white (premultiplied pixels, so a transparent pixel is
    /// white), for unit tests.
    #[cfg(test)]
    pub fn flatten_rgb(&self) -> Vec<u8> {
        let (w, h) = (self.w, self.h);
        let mut out = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h {
            for x in 0..w {
                let [r, g, b, a] = self.pixel_at(x, y).to_ne_bytes();
                let white = 255 - a;
                out.extend([r.saturating_add(white), g.saturating_add(white), b.saturating_add(white)]);
            }
        }
        out
    }

    /// Copies the pixels of row `y`, x in `xa..xa + out.len()`, into `out`: one slice copy per
    /// tile instead of a lookup per pixel. Anything off the canvas or in an empty tile reads as
    /// blank. With `before_stroke`, a tile the current stroke has already painted on reads as it
    /// was when the stroke began, so a brush can repaint its own stroke from a fixed start
    /// instead of piling up on itself.
    pub fn read_row(&self, y: i32, xa: i32, out: &mut [u32], before_stroke: bool) {
        out.fill(0);
        let n = out.len() as i32;
        if n == 0 || y < 0 || y >= self.h {
            return;
        }
        let (x0, x1) = (xa.max(0), (xa + n).min(self.w));
        if x0 >= x1 {
            return;
        }
        let ty = y / TILE;
        let ly = y - ty * TILE;
        for tx in x0 / TILE..=(x1 - 1) / TILE {
            let Some(tile) = &self.tiles[(ty * self.tw + tx) as usize] else { continue };
            let pix: &[u32] = match (&tile.backup, before_stroke) {
                (Backup::Copy(before), true) => before.as_slice(),
                (Backup::Blank, true) => continue,
                _ => tile.pix.as_slice(),
            };
            let (seg0, seg1) = (x0.max(tx * TILE), x1.min(tx * TILE + TILE));
            let from = (ly * TILE + seg0 - tx * TILE) as usize;
            let len = (seg1 - seg0) as usize;
            let to = (seg0 - xa) as usize;
            out[to..to + len].copy_from_slice(&pix[from..from + len]);
        }
    }

    /// For every canvas row, the runs `(x0, x1)` of pixels that are not fully transparent
    /// (maximal, sorted, `x1` exclusive). Reads the tile buffers directly, a row at a time and
    /// all rows on all cores; blank tiles are skipped without looking at a pixel.
    pub fn alpha_runs(&self) -> Vec<Vec<(i32, i32)>> {
        let (w, h, tw) = (self.w, self.h, self.tw);
        let tiles: Vec<Option<&[u32]>> = self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_slice())).collect();
        let rows: Vec<i32> = (0..h).collect();
        par_map(&rows, |&y| {
            let (ty, ly) = (y / TILE, y % TILE);
            let mut runs: Vec<(i32, i32)> = Vec::new();
            let mut start: Option<i32> = None;
            for tx in 0..tw {
                let base = tx * TILE;
                match tiles[(ty * tw + tx) as usize] {
                    None => {
                        if let Some(s) = start.take() {
                            runs.push((s, base));
                        }
                    }
                    Some(pix) => {
                        let n = (TILE.min(w - base)) as usize;
                        let from = (ly * TILE) as usize;
                        for (i, p) in pix[from..from + n].iter().enumerate() {
                            let on = p.to_ne_bytes()[3] != 0;
                            match (on, start) {
                                (true, None) => start = Some(base + i as i32),
                                (false, Some(s)) => {
                                    runs.push((s, base + i as i32));
                                    start = None;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if let Some(s) = start {
                runs.push((s, w));
            }
            runs
        })
    }

    /// Invert the layer's colours (`PixelMap::Invert`). One ordinary, undoable document edit.
    pub fn invert_colors(&mut self) -> bool {
        self.map_every_pixel(PixelMap::Invert)
    }

    /// Every pixel becomes `rgb` at its own opacity (a black line turns exactly `rgb`, not a
    /// darkened one). Returns whether anything changed.
    pub fn recolor(&mut self, rgb: (u8, u8, u8)) -> bool {
        self.map_every_pixel(PixelMap::Colour(rgb))
    }

    /// Every pixel drawn becomes `map` of it, as one undoable edit. Returns whether anything
    /// changed. `tile_for_write` only does the bookkeeping (damage, revision, history; the undo
    /// keeps the tile's own pixels), and the pixels are worked out on all cores, a tile each,
    /// each copied there first (`make_mut`). (Serially, a 16k layer took over a second.) The
    /// tiles' new revisions say they are a map of the old ones (`RenderMeta::from`).
    fn map_every_pixel(&mut self, map: PixelMap) -> bool {
        self.end_stroke();
        self.begin_stroke();
        for idx in 0..self.tiles.len() {
            if self.tiles[idx].is_some() {
                let was = self.render[idx].own;
                self.tile_for_write(idx, WHOLE_TILE);
                self.render[idx].from = Some((was, map));
            }
        }
        self.maps += 1;
        let undoes = std::sync::atomic::AtomicBool::new(map == PixelMap::Invert);
        par_each(&mut self.tiles, |slot| {
            let Some(tile) = slot else { return };
            match map {
                PixelMap::Invert => {
                    if !tile.pix.iter().fold(true, |ok, &v| ok & premultiplied(v)) {
                        undoes.store(false, AtomicOrdering::Relaxed);
                    }
                    map_pixels(&mut tile.pix, invert);
                }
                PixelMap::Colour(_) => map_pixels(&mut tile.pix, |v| map.apply(v)),
            }
        });
        let changed = self.end_stroke();
        if changed && let Some(entry) = self.undo.back_mut() {
            let back = undoes.into_inner().then_some(PixelMap::Invert);
            entry.map = Some(MapStep { forth: map, back });
        }
        changed
    }

    /// Every pixel of the layer, premultiplied, `w * h` of them in row order (what an effect
    /// works on). Built on all cores, a band of rows per tile row; blank tiles cost nothing.
    pub fn read_pixels(&self) -> (usize, usize, Vec<u32>) {
        let (w, h) = (self.w as usize, self.h as usize);
        let mut out = vec![0u32; w * h];
        let (tw, cw, ch) = (self.tw, self.w, self.h);
        let tiles: Vec<Option<&[u32]>> = self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_slice())).collect();
        let mut bands: Vec<(i32, &mut [u32])> =
            out.chunks_mut(TILE as usize * w).enumerate().map(|(i, c)| (i as i32, c)).collect();
        par_each(&mut bands, |(ty, band)| {
            let rows = TILE.min(ch - *ty * TILE) as usize;
            for tx in 0..tw {
                let Some(p) = tiles[(*ty * tw + tx) as usize] else { continue };
                let x0 = (tx * TILE) as usize;
                let cols = TILE.min(cw - tx * TILE) as usize;
                for ly in 0..rows {
                    let from = ly * TILE as usize;
                    band[ly * w + x0..ly * w + x0 + cols].copy_from_slice(&p[from..from + cols]);
                }
            }
        });
        (w, h, out)
    }

    /// Replaces the layer's pixels with `px` (premultiplied, `w * h`, row order) as an OPEN
    /// stroke: it can be thrown away with `abort_stroke` (nothing happened, no history) or kept
    /// with `end_stroke` (one undo step). This is what an effect's preview is. Only what really
    /// differs is written, and only inside the selection when there is one. False if `px` is the
    /// wrong size.
    pub fn write_pixels_open(&mut self, px: &[u32]) -> bool {
        let (w, h) = (self.w as usize, self.h as usize);
        if px.len() != w * h {
            return false;
        }
        self.begin_stroke();
        for y in 0..h {
            let ty = y as i32 / TILE;
            for tx in 0..self.tw {
                let x0 = (tx * TILE) as usize;
                let x1 = (x0 + TILE as usize).min(w);
                let new = &px[y * w + x0..y * w + x1];
                let same = match &self.tiles[(ty * self.tw + tx) as usize] {
                    Some(t) => {
                        let base = ((y as i32 - ty * TILE) * TILE) as usize;
                        t.pix[base..base + new.len()] == *new
                    }
                    None => new.iter().all(|&v| v == 0),
                };
                if !same {
                    self.write_row(y as i32, x0 as i32, new);
                }
            }
        }
        true
    }

    /// For a resize to `w` x `h` at (`x0`, `y0`): per side (left, top, right, bottom) that grows,
    /// the colour of this layer's old edge on that side if it is one opaque colour all along
    /// (the part of the edge the new canvas keeps), so the new room can be filled with it.
    /// A paper layer extends; a layer with drawing on it, or nothing, at that edge does not.
    pub fn solid_edges(&self, x0: i32, y0: i32, w: i32, h: i32) -> [Option<u32>; 4] {
        let (ow, oh) = (self.w, self.h);
        let (ys, ye) = (y0.max(0), (y0 + h).min(oh));
        let (xs, xe) = (x0.max(0), (x0 + w).min(ow));
        let uniform = |mut px: Box<dyn Iterator<Item = u32> + '_>| {
            let first = px.next()?;
            (first.to_ne_bytes()[3] == 255 && px.all(|p| p == first)).then_some(first)
        };
        let column = |x: i32| uniform(Box::new((ys..ye).map(move |y| self.pixel_at(x, y))));
        let row = |y: i32| uniform(Box::new((xs..xe).map(move |x| self.pixel_at(x, y))));
        [
            if x0 < 0 { column(0) } else { None },
            if y0 < 0 { row(0) } else { None },
            if x0 + w > ow { column(ow - 1) } else { None },
            if y0 + h > oh { row(oh - 1) } else { None },
        ]
    }

    /// Fill `r` (canvas coordinates, clipped to the canvas) with `p`, with no history: for a
    /// fresh page only.
    fn fill_fresh(&mut self, r: IRect, p: u32) {
        let r = IRect { x0: r.x0.max(0), y0: r.y0.max(0), x1: r.x1.min(self.w), y1: r.y1.min(self.h) };
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return;
        }
        for ty in r.y0 / TILE..=(r.y1 - 1) / TILE {
            for tx in r.x0 / TILE..=(r.x1 - 1) / TILE {
                let (ox, oy) = (tx * TILE, ty * TILE);
                let (lx0, lx1) = ((r.x0 - ox).max(0), (r.x1 - ox).min(TILE));
                let (ly0, ly1) = ((r.y0 - oy).max(0), (r.y1 - oy).min(TILE));
                let t = self.tiles[(ty * self.tw + tx) as usize].get_or_insert_with(|| Box::new(Tile::blank()));
                let pix = Arc::make_mut(&mut t.pix);
                for ly in ly0..ly1 {
                    pix[(ly * TILE + lx0) as usize..(ly * TILE + lx1) as usize].fill(p);
                }
            }
        }
    }

    /// This layer's pixels on a canvas of `w` x `h` whose top-left corner is at (`x0`, `y0`) of
    /// this one (negative = the canvas grows to the left / top). What falls outside is cut off.
    /// New room is blank, except on the sides `edges` gives a colour for (left, top, right,
    /// bottom; see `solid_edges`): a corner is filled when both its sides are, alike.
    /// No history and no selection: it is a fresh page.
    pub(super) fn resized(&self, x0: i32, y0: i32, w: i32, h: i32, edges: [Option<u32>; 4]) -> Doc {
        let mut doc = Doc::new(w, h);
        let ntw = doc.tw;
        for (i, tile) in self.tiles.iter().enumerate() {
            let Some(tile) = tile else { continue };
            let (ox, oy) = ((i as i32 % self.tw) * TILE, (i as i32 / self.tw) * TILE);
            // The part of this tile that is on the old canvas and lands on the new one.
            let (sx0, sx1) = (ox.max(x0), (ox + TILE).min(self.w).min(x0 + w));
            let (sy0, sy1) = (oy.max(y0), (oy + TILE).min(self.h).min(y0 + h));
            if sx0 >= sx1 || sy0 >= sy1 {
                continue;
            }
            for sy in sy0..sy1 {
                let src = &tile.pix[((sy - oy) * TILE) as usize..][..TILE as usize];
                let dy = sy - y0;
                let mut sx = sx0;
                while sx < sx1 {
                    let dx = sx - x0;
                    let (dtx, lx) = (dx / TILE, dx % TILE);
                    let n = (TILE - lx).min(sx1 - sx);
                    let run = &src[(sx - ox) as usize..][..n as usize];
                    if run.iter().any(|&p| p != 0) {
                        let idx = ((dy / TILE) * ntw + dtx) as usize;
                        let t = doc.tiles[idx].get_or_insert_with(|| Box::new(Tile::blank()));
                        let pix = Arc::make_mut(&mut t.pix);
                        pix[((dy % TILE) * TILE + lx) as usize..][..n as usize].copy_from_slice(run);
                    }
                    sx += n;
                }
            }
        }
        // The new room around the old canvas (new coordinates), side bands then corners.
        let (ox0, oy0, ox1, oy1) = (-x0, -y0, self.w - x0, self.h - y0);
        let [l, t, r, b] = edges;
        let corner = |a: Option<u32>, b: Option<u32>| a.filter(|_| a == b);
        let room = [
            (IRect { x0: 0, y0: oy0, x1: ox0, y1: oy1 }, l),
            (IRect { x0: ox0, y0: 0, x1: ox1, y1: oy0 }, t),
            (IRect { x0: ox1, y0: oy0, x1: w, y1: oy1 }, r),
            (IRect { x0: ox0, y0: oy1, x1: ox1, y1: h }, b),
            (IRect { x0: 0, y0: 0, x1: ox0, y1: oy0 }, corner(l, t)),
            (IRect { x0: ox1, y0: 0, x1: w, y1: oy0 }, corner(t, r)),
            (IRect { x0: ox1, y0: oy1, x1: w, y1: h }, corner(r, b)),
            (IRect { x0: 0, y0: oy1, x1: ox0, y1: h }, corner(b, l)),
        ];
        for (rect, fill) in room {
            if let Some(p) = fill {
                doc.fill_fresh(rect, p);
            }
        }
        doc.render = fresh_render(&doc.tiles, doc.tw, doc.th);
        doc
    }

    /// A new document with a copy of this one's pixels: no undo history, no selection.
    pub fn duplicate_pixels(&self) -> Doc {
        let mut doc = Doc::new(self.w, self.h);
        for (slot, tile) in doc.tiles.iter_mut().zip(&self.tiles) {
            *slot = tile.as_ref().map(|t| Box::new(Tile { pix: t.pix.clone(), backup: Backup::None, touch: IRect::EMPTY }));
        }
        doc.render = self.render.iter().map(|m| RenderMeta { revision: m.revision, damage: IRect::EMPTY, own: m.own, from: m.from }).collect();
        doc
    }
}

/// Every pixel of a tile through `f`. A tile shared (with its undo backup, say) gets a new buffer
/// written straight from the old one: one pass, not a copy and then the change.
fn map_pixels(pix: &mut Arc<Vec<u32>>, f: impl Fn(u32) -> u32) {
    match Arc::get_mut(pix) {
        Some(own) => own.iter_mut().for_each(|v| *v = f(*v)),
        None => *pix = Arc::new(pix.iter().map(|&v| f(v)).collect()),
    }
}
