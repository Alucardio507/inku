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

    /// `apply` to many pixels, in place. (A colour is the same for every pixel of one opacity:
    /// looked up, not worked out each time.)
    pub(super) fn over(self) -> impl Fn(&mut [u32]) + Send + Sync {
        let by_alpha: [u32; 256] = std::array::from_fn(|a| self.apply(u32::from_ne_bytes([0, 0, 0, a as u8])));
        move |pix: &mut [u32]| match self {
            PixelMap::Invert => pix.iter_mut().for_each(|v| *v = invert(*v)),
            PixelMap::Colour(_) => pix.iter_mut().for_each(|v| {
                if let a @ 1.. = v.to_ne_bytes()[3] {
                    *v = by_alpha[a as usize];
                }
            }),
        }
    }

    /// `apply` to a whole tile. (Paper and flat fills: one allocation for all of them, before and after.)
    pub(super) fn tile(self, pix: &Arc<Vec<u32>>) -> Arc<Vec<u32>> {
        match tile::shared_colour(pix) {
            Some(colour) => tile::shared_uniform(self.apply(colour)),
            None => {
                let mut new = pix.to_vec();
                self.over()(&mut new);
                Arc::new(new)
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
    /// blank.
    pub fn read_row(&self, y: i32, xa: i32, out: &mut [u32]) {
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
            let (seg0, seg1) = (x0.max(tx * TILE), x1.min(tx * TILE + TILE));
            let from = (ly * TILE + seg0 - tx * TILE) as usize;
            let len = (seg1 - seg0) as usize;
            let to = (seg0 - xa) as usize;
            out[to..to + len].copy_from_slice(&tile.pix[from..from + len]);
        }
    }

    /// The pixels of tile `idx` (row by row) as they were when the current stroke began. None: blank.
    pub fn tile_before_stroke(&self, idx: usize) -> Option<&[u32]> {
        let tile = self.tiles.get(idx)?.as_ref()?;
        match &tile.backup {
            Backup::Copy(before) => Some(before),
            Backup::Blank => None,
            Backup::None => Some(&tile.pix),
        }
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
    /// changed. `tile_for_write` only does the bookkeeping (revision, history), and the pixels
    /// are worked out on all cores, a tile each, with its undo patch in the same pass (reading a
    /// 16k layer once more to find what changed took half as long again): the tile's own pixels,
    /// or none if a map gives them back (`PatchPixels::Mapped`). The tiles' new revisions say
    /// they are a map of the old ones (`RenderMeta::from`).
    fn map_every_pixel(&mut self, map: PixelMap) -> bool {
        let _part = inku_diag::part("layer: map every pixel");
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
        let over = map.over();
        let mut work: Vec<(usize, &mut Tile, Option<Patch>)> =
            self.tiles.iter_mut().enumerate().filter_map(|(idx, slot)| Some((idx, slot.as_deref_mut()?, None))).collect();
        par_each(&mut work, |(idx, tile, patch)| {
            let mapped = match tile::shared_colour(&tile.pix) {
                Some(colour) => Mapped { pix: map.tile(&tile.pix), changed: map.apply(colour) != colour, premultiplied: premultiplied(colour) },
                None => map_pixels(&tile.pix, &over, map == PixelMap::Invert),
            };
            if !mapped.premultiplied {
                undoes.store(false, AtomicOrdering::Relaxed);
            }
            if mapped.changed {
                let before = std::mem::replace(&mut tile.pix, mapped.pix);
                *patch = Some(Patch { tile: *idx, r: WHOLE_TILE, data: PatchPixels::of_tile(before), own: 0 });
            }
        });
        let back = undoes.into_inner().then_some(PixelMap::Invert);
        let mut patches: Vec<Patch> = work.into_iter().filter_map(|(_, _, patch)| patch).collect();
        if let Some(back) = back {
            patches.iter_mut().for_each(|p| p.data = Some(PatchPixels::Mapped(back)));
        }
        let changed = self.finish_stroke_with(None, Some(patches));
        if changed && let Some(entry) = self.undo.back_mut() {
            entry.map = Some(MapStep { forth: map, back });
        }
        changed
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
        doc.render = self.render.iter().map(|m| RenderMeta { revision: m.revision, own: m.own, from: m.from }).collect();
        doc
    }
}

/// A tile's pixels put through a map, and what was seen on the way: whether any changed, and
/// whether they were all `premultiplied` (true if not asked).
struct Mapped {
    pix: Arc<Vec<u32>>,
    changed: bool,
    premultiplied: bool,
}

/// The pixels of a tile through `map`, into a new buffer; `ask`: whether they are premultiplied.
/// (A few rows at a time: what is asked of them is then answered from the cache.)
fn map_pixels(pix: &[u32], map: impl Fn(&mut [u32]), ask: bool) -> Mapped {
    let mut out = Vec::with_capacity(pix.len());
    let (mut changed, mut ok) = (false, true);
    for old in pix.chunks(1024) {
        let from = out.len();
        out.extend_from_slice(old);
        map(&mut out[from..]);
        changed = changed || out[from..] != *old;
        ok &= !ask || old.iter().fold(true, |ok, &v| ok & premultiplied(v));
    }
    Mapped { pix: Arc::new(out), changed, premultiplied: ok }
}
