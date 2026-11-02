//! The document: a sparse grid of pixel tiles plus patch-based undo/redo.
//!
//! Tiles
//!   * TILE x TILE pixels, allocated on first write (blank areas cost nothing).
//!   * Every tile buffer carries a GUTTER-pixel border holding a *copy of its
//!     neighbours' pixels*. All writes go through `fill_span`, which writes a pixel
//!     into every tile whose buffer contains it, so gutters are always exact. The
//!     renderer draws each tile's texture slightly larger than the tile and clips
//!     it to the tile rect, so bilinear/mipmap filtering near a tile edge reads real
//!     neighbour pixels instead of clamping: no seams, at any zoom. (GUTTER = 16 is
//!     a multiple of the mip texel size down to 1/16 zoom, so mip levels stay aligned.)
//!   * Each tile owns one GPU texture, rebuilt only when the tile changed.
//!
//! Undo / redo
//!   * While a stroke is drawn, the first write to a tile saves a copy of it. When
//!     the stroke ends, each copy is cropped to the bounding box that actually
//!     changed and stored as a `Patch`.
//!   * Undo and redo are the same operation: swap the patch with the tile's pixels.
//!     Cost is proportional to what the stroke touched, never to the canvas size.
//!   * Memory is bounded by MAX_UNDO_STEPS and MAX_UNDO_BYTES.

use crate::raster::{hull_rows, IRect};
use crate::tool::pixel;
use gtk4::{gdk, glib};
use std::collections::VecDeque;

// 256 + 2*16 = 288 = 9 * 2^5: every mip level of a tile texture down to 1/16 is an exact box
// filter whose texel grid lines up with the tile border (the gutter is a whole number of
// texels at every one of those levels), so neighbouring tiles agree on every pixel they share.
// Larger tiles also mean 4x fewer tiles (draw nodes, textures) than 128 did.
pub const TILE: i32 = 256;
pub const GUTTER: i32 = 16;
pub const BUF: i32 = TILE + 2 * GUTTER;
const BUF_PIX: usize = (BUF * BUF) as usize;

pub const MAX_UNDO_STEPS: usize = 1000;
pub const MAX_UNDO_BYTES: usize = 256 << 20;

/// Floor division (positive divisor).
fn fdiv(a: i32, b: i32) -> i32 {
    a.div_euclid(b)
}

fn as_bytes(p: &[u32]) -> &[u8] {
    // SAFETY: u32 -> u8 never violates alignment or validity; length is scaled by 4.
    unsafe { std::slice::from_raw_parts(p.as_ptr() as *const u8, p.len() * 4) }
}

struct Tile {
    /// BUF x BUF premultiplied RGBA pixels (inner TILE x TILE area at offset GUTTER).
    pix: Vec<u32>,
    tex: Option<gdk::MemoryTexture>,
    dirty: bool,
    /// Copy taken on first write during the current stroke (for undo).
    backup: Option<Vec<u32>>,
    /// Bounding box written during the current stroke, in buffer coordinates.
    touch: IRect,
}

impl Tile {
    fn from_pixels(pix: Vec<u32>) -> Self {
        debug_assert_eq!(pix.len(), BUF_PIX);
        Tile { pix, tex: None, dirty: true, backup: None, touch: IRect::EMPTY }
    }
    fn blank() -> Self {
        Self::from_pixels(vec![0; BUF_PIX])
    }
}

struct Patch {
    tile: usize,
    r: IRect, // buffer coordinates
    data: Vec<u32>,
}

struct Entry {
    id: u64,
    patches: Vec<Patch>,
    bytes: usize,
}

/// Raw tile pixels, built off the main thread when opening a file.
pub struct DocData {
    pub w: i32,
    pub h: i32,
    tiles: Vec<Option<Vec<u32>>>,
}

pub struct Doc {
    w: i32,
    h: i32,
    tw: i32,
    th: i32,
    tiles: Vec<Option<Box<Tile>>>,
    touched: Vec<usize>,
    in_stroke: bool,
    undo: VecDeque<Entry>,
    redo: Vec<Entry>,
    undo_bytes: usize,
    next_id: u64,
    /// State id of "nothing left to undo" (changes when old history is trimmed).
    floor_id: u64,
}

impl Doc {
    pub fn new(w: i32, h: i32) -> Self {
        let (tw, th) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
        Doc {
            w,
            h,
            tw,
            th,
            tiles: (0..tw * th).map(|_| None).collect(),
            touched: Vec::new(),
            in_stroke: false,
            undo: VecDeque::new(),
            redo: Vec::new(),
            undo_bytes: 0,
            next_id: 1,
            floor_id: 0,
        }
    }

    pub fn from_data(d: DocData) -> Self {
        let mut doc = Doc::new(d.w, d.h);
        for (slot, px) in doc.tiles.iter_mut().zip(d.tiles) {
            *slot = px.map(|p| Box::new(Tile::from_pixels(p)));
        }
        doc
    }

    pub fn width(&self) -> i32 {
        self.w
    }
    pub fn height(&self) -> i32 {
        self.h
    }
    pub fn tile_grid(&self) -> (i32, i32) {
        (self.tw, self.th)
    }

    /// Identifies the current content. Equal ids = same content (undo back to a
    /// saved state is "clean" again).
    pub fn state_id(&self) -> u64 {
        self.undo.back().map_or(self.floor_id, |e| e.id)
    }

    // ---- drawing -----------------------------------------------------------

    pub fn begin_stroke(&mut self) {
        self.end_stroke();
        self.in_stroke = true;
    }

    pub fn fill_rect(&mut self, r: IRect, v: u32) {
        for y in r.y0..r.y1 {
            self.fill_span(y, r.x0, r.x1, v);
        }
    }

    /// Fill everything swept between squares `a` and `b`. (Strokes use `extend_hull`; this is
    /// the plain version the tests compare it against.)
    #[cfg(test)]
    pub fn fill_hull(&mut self, a: IRect, b: IRect, v: u32) {
        hull_rows(a, b, |y, x0, x1| self.fill_span(y, x0, x1, v));
    }

    /// Like `fill_hull`, for a stroke whose square `a` is already painted with `v`: only the
    /// pixels the move to `b` adds are written. With a huge brush this is the difference
    /// between touching a thin strip and rewriting (and re-uploading) the whole canvas for
    /// every single input sample.
    pub fn extend_hull(&mut self, a: IRect, b: IRect, v: u32) {
        hull_rows(a, b, |y, x0, x1| {
            if y >= a.y0 && y < a.y1 {
                // The sweep contains `a`: skip its span, keep what lies left and right of it.
                if x0 < a.x0 {
                    self.fill_span(y, x0, a.x0, v);
                }
                if x1 > a.x1 {
                    self.fill_span(y, a.x1, x1, v);
                }
            } else {
                self.fill_span(y, x0, x1, v);
            }
        });
    }

    /// Writes `v` to pixels x in [xa, xb) of row `y`, in every tile buffer containing them.
    fn fill_span(&mut self, y: i32, xa: i32, xb: i32, v: u32) {
        let (xa, xb) = (xa.max(0), xb.min(self.w));
        if y < 0 || y >= self.h || xa >= xb {
            return;
        }
        let tx0 = fdiv(xa - GUTTER, TILE).max(0);
        let tx1 = fdiv(xb - 1 + GUTTER, TILE).min(self.tw - 1);
        let ty0 = fdiv(y - GUTTER, TILE).max(0);
        let ty1 = fdiv(y + GUTTER, TILE).min(self.th - 1);
        for ty in ty0..=ty1 {
            let oy = ty * TILE - GUTTER;
            let ly = y - oy;
            for tx in tx0..=tx1 {
                let ox = tx * TILE - GUTTER;
                let lx0 = xa.max(ox) - ox;
                let lx1 = xb.min(ox + BUF) - ox;
                if lx0 >= lx1 {
                    continue;
                }
                let idx = (ty * self.tw + tx) as usize;
                let tile = self.tiles[idx].get_or_insert_with(|| Box::new(Tile::blank()));
                if self.in_stroke {
                    if tile.backup.is_none() {
                        tile.backup = Some(tile.pix.clone());
                        tile.touch = IRect::EMPTY;
                        self.touched.push(idx);
                    }
                    tile.touch = tile.touch.union(IRect { x0: lx0, y0: ly, x1: lx1, y1: ly + 1 });
                }
                let base = (ly * BUF) as usize;
                tile.pix[base + lx0 as usize..base + lx1 as usize].fill(v);
                tile.dirty = true;
            }
        }
    }

    /// The pixel value at canvas (x, y); 0 (blank paper) for empty tiles.
    fn pixel_at(&self, x: i32, y: i32) -> u32 {
        let (tx, ty) = (x / TILE, y / TILE);
        match &self.tiles[(ty * self.tw + tx) as usize] {
            Some(t) => t.pix[((y - ty * TILE + GUTTER) * BUF + (x - tx * TILE + GUTTER)) as usize],
            None => 0,
        }
    }

    /// Flood fill (4-connected, exact colour match) from (x, y) with `v`, as one undo step.
    /// The brush has no anti-aliasing, so an exact match is the right test.
    /// Returns true if anything changed (a history entry was made).
    pub fn flood_fill(&mut self, x: i32, y: i32, v: u32) -> bool {
        if self.in_stroke || x < 0 || y < 0 || x >= self.w || y >= self.h {
            return false;
        }
        let target = self.pixel_at(x, y);
        if target == v {
            return false;
        }
        self.begin_stroke();
        let mut stack = vec![(x, y)];
        while let Some((sx, sy)) = stack.pop() {
            if self.pixel_at(sx, sy) != target {
                continue; // already filled through another seed
            }
            let mut x0 = sx;
            while x0 > 0 && self.pixel_at(x0 - 1, sy) == target {
                x0 -= 1;
            }
            let mut x1 = sx + 1;
            while x1 < self.w && self.pixel_at(x1, sy) == target {
                x1 += 1;
            }
            self.fill_span(sy, x0, x1, v);
            // One seed per run of matching pixels in the rows above and below.
            for ny in [sy - 1, sy + 1] {
                if ny < 0 || ny >= self.h {
                    continue;
                }
                let mut in_run = false;
                for xx in x0..x1 {
                    let m = self.pixel_at(xx, ny) == target;
                    if m && !in_run {
                        stack.push((xx, ny));
                    }
                    in_run = m;
                }
            }
        }
        self.end_stroke()
    }

    /// Finishes the stroke. Returns true if it changed any pixel (a history entry was made).
    pub fn end_stroke(&mut self) -> bool {
        if !self.in_stroke {
            return false;
        }
        self.in_stroke = false;
        let mut patches = Vec::new();
        let mut bytes = 0;
        for idx in std::mem::take(&mut self.touched) {
            let Some(tile) = self.tiles[idx].as_mut() else { continue };
            let Some(backup) = tile.backup.take() else { continue };
            let r = tile.touch;
            let w = (r.x1 - r.x0) as usize;
            let mut data = Vec::with_capacity(w * (r.y1 - r.y0) as usize);
            let mut same = true;
            for y in r.y0..r.y1 {
                let a = (y * BUF + r.x0) as usize;
                same &= backup[a..a + w] == tile.pix[a..a + w];
                data.extend_from_slice(&backup[a..a + w]);
            }
            if !same {
                bytes += data.len() * 4;
                patches.push(Patch { tile: idx, r, data });
            }
        }
        if patches.is_empty() {
            return false;
        }
        self.redo.clear(); // a new stroke invalidates the redo branch
        let id = self.next_id;
        self.next_id += 1;
        self.undo.push_back(Entry { id, patches, bytes });
        self.undo_bytes += bytes;
        while self.undo.len() > MAX_UNDO_STEPS
            || (self.undo_bytes > MAX_UNDO_BYTES && self.undo.len() > 1)
        {
            if let Some(old) = self.undo.pop_front() {
                self.undo_bytes -= old.bytes;
                self.floor_id = old.id;
            }
        }
        true
    }

    // ---- history -----------------------------------------------------------

    pub fn undo(&mut self) -> bool {
        if self.in_stroke {
            return false;
        }
        let Some(mut e) = self.undo.pop_back() else { return false };
        self.undo_bytes -= e.bytes;
        self.swap(&mut e);
        self.redo.push(e);
        true
    }

    pub fn redo(&mut self) -> bool {
        if self.in_stroke {
            return false;
        }
        let Some(mut e) = self.redo.pop() else { return false };
        self.swap(&mut e);
        self.undo_bytes += e.bytes;
        self.undo.push_back(e);
        true
    }

    /// Exchange each patch with the tile pixels it covers (before <-> after).
    fn swap(&mut self, e: &mut Entry) {
        for p in &mut e.patches {
            let tile = self.tiles[p.tile].as_mut().expect("patched tile exists");
            let w = (p.r.x1 - p.r.x0) as usize;
            for (i, y) in (p.r.y0..p.r.y1).enumerate() {
                let a = (y * BUF + p.r.x0) as usize;
                tile.pix[a..a + w].swap_with_slice(&mut p.data[i * w..(i + 1) * w]);
            }
            tile.dirty = true;
        }
    }

    // ---- output ------------------------------------------------------------

    /// GPU texture for a tile (BUF x BUF, gutter included), rebuilt only if it changed.
    /// `None` for blank tiles.
    pub fn tile_texture(&mut self, tx: i32, ty: i32) -> Option<gdk::MemoryTexture> {
        if tx < 0 || ty < 0 || tx >= self.tw || ty >= self.th {
            return None;
        }
        let tile = self.tiles[(ty * self.tw + tx) as usize].as_mut()?;
        if tile.dirty || tile.tex.is_none() {
            let bytes = glib::Bytes::from(as_bytes(&tile.pix));
            tile.tex = Some(gdk::MemoryTexture::new(
                BUF,
                BUF,
                gdk::MemoryFormat::R8g8b8a8Premultiplied,
                &bytes,
                (BUF * 4) as usize,
            ));
            tile.dirty = false;
        }
        tile.tex.clone()
    }

    /// The drawing composited over white paper: tightly packed RGB8, w*h*3 bytes.
    pub fn flatten_rgb(&self) -> Vec<u8> {
        let (w, h) = (self.w as usize, self.h as usize);
        let mut out = vec![255u8; w * h * 3];
        for ty in 0..self.th {
            for tx in 0..self.tw {
                let Some(tile) = self.tiles[(ty * self.tw + tx) as usize].as_ref() else { continue };
                let (x0, y0) = (tx * TILE, ty * TILE);
                for ly in 0..TILE.min(self.h - y0) {
                    for lx in 0..TILE.min(self.w - x0) {
                        let px = tile.pix[((ly + GUTTER) * BUF + lx + GUTTER) as usize].to_ne_bytes();
                        let inv = 255 - px[3]; // premultiplied over white: c + (1 - a)
                        let o = ((y0 + ly) as usize * w + (x0 + lx) as usize) * 3;
                        out[o] = px[0].saturating_add(inv);
                        out[o + 1] = px[1].saturating_add(inv);
                        out[o + 2] = px[2].saturating_add(inv);
                    }
                }
            }
        }
        out
    }
}

/// Build tile data from decoded RGBA8 pixels (runs on a worker thread, and spreads the
/// tiles over all cores). Opaque pure white becomes "blank" (it is the paper), which keeps
/// tiles sparse and makes save -> open an exact visual round trip.
pub fn data_from_rgba(w: i32, h: i32, rgba: &[u8]) -> DocData {
    assert_eq!(rgba.len(), w as usize * h as usize * 4);
    let (tw, th) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
    let n = (tw * th) as usize;
    let mut tiles: Vec<Option<Vec<u32>>> = (0..n).map(|_| None).collect();
    let threads = std::thread::available_parallelism().map_or(1, |t| t.get()).clamp(1, 16);
    let per = ((n + threads - 1) / threads).max(1);
    std::thread::scope(|s| {
        for (ci, chunk) in tiles.chunks_mut(per).enumerate() {
            s.spawn(move || {
                for (j, slot) in chunk.iter_mut().enumerate() {
                    let i = (ci * per + j) as i32;
                    *slot = build_tile(i % tw, i / tw, w, h, rgba);
                }
            });
        }
    });
    DocData { w, h, tiles }
}

/// One tile buffer (inner area + gutter copied from the neighbours), None if it is all paper.
fn build_tile(tx: i32, ty: i32, w: i32, h: i32, rgba: &[u8]) -> Option<Vec<u32>> {
    let (ox, oy) = (tx * TILE - GUTTER, ty * TILE - GUTTER);
    let (bx0, bx1) = ((-ox).max(0), (w - ox).min(BUF));
    if bx0 >= bx1 {
        return None;
    }
    let mut buf = vec![0u32; BUF_PIX];
    let mut any = false;
    for by in 0..BUF {
        let gy = oy + by;
        if gy < 0 || gy >= h {
            continue;
        }
        let row = gy as usize * w as usize;
        for bx in bx0..bx1 {
            let i = (row + (ox + bx) as usize) * 4;
            let (r, g, b, a) = (rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]);
            let v = match a {
                0 => 0,
                255 if r == 255 && g == 255 && b == 255 => 0,
                255 => pixel(r, g, b, 255),
                _ => {
                    let m = |c: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
                    pixel(m(r), m(g), m(b), a)
                }
            };
            if v != 0 {
                any = true;
                buf[(by * BUF + bx) as usize] = v;
            }
        }
    }
    any.then_some(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INK: u32 = 0x0101_0101;

    /// Every tile buffer (inner area AND gutter) must equal the flat picture.
    fn check_gutters(d: &Doc, flat: &dyn Fn(i32, i32) -> u32) {
        for ty in 0..d.th {
            for tx in 0..d.tw {
                for by in 0..BUF {
                    for bx in 0..BUF {
                        let (gx, gy) = (tx * TILE - GUTTER + bx, ty * TILE - GUTTER + by);
                        let want = if gx >= 0 && gy >= 0 && gx < d.w && gy < d.h { flat(gx, gy) } else { 0 };
                        let got = d.tiles[(ty * d.tw + tx) as usize]
                            .as_ref()
                            .map_or(0, |t| t.pix[(by * BUF + bx) as usize]);
                        assert_eq!(got, want, "tile {tx},{ty} buf {bx},{by}");
                    }
                }
            }
        }
    }

    #[test]
    fn strokes_across_tile_borders_keep_gutters_exact() {
        let mut d = Doc::new(300, 260);
        d.begin_stroke();
        let a = IRect { x0: 100, y0: 100, x1: 110, y1: 110 };
        let b = IRect { x0: 250, y0: 190, x1: 262, y1: 202 };
        d.fill_rect(a, INK);
        d.fill_hull(a, b, INK);
        assert!(d.end_stroke());
        // Rebuild the flat picture from the inner areas and compare against every gutter.
        let mut flat = std::collections::HashMap::new();
        for ty in 0..d.th {
            for tx in 0..d.tw {
                if let Some(t) = &d.tiles[(ty * d.tw + tx) as usize] {
                    for ly in 0..TILE {
                        for lx in 0..TILE {
                            let v = t.pix[((ly + GUTTER) * BUF + lx + GUTTER) as usize];
                            if v != 0 {
                                flat.insert((tx * TILE + lx, ty * TILE + ly), v);
                            }
                        }
                    }
                }
            }
        }
        assert!(!flat.is_empty());
        check_gutters(&d, &|x, y| *flat.get(&(x, y)).unwrap_or(&0));
    }

    #[test]
    fn extend_hull_paints_the_same_picture_as_fill_hull() {
        let moves = [
            (IRect { x0: 100, y0: 100, x1: 140, y1: 140 }, IRect { x0: 130, y0: 150, x1: 190, y1: 210 }), // grows, down-right
            (IRect { x0: 100, y0: 100, x1: 140, y1: 140 }, IRect { x0: 60, y0: 90, x1: 80, y1: 110 }),    // shrinks, up-left
            (IRect { x0: 100, y0: 100, x1: 140, y1: 140 }, IRect { x0: 101, y0: 100, x1: 141, y1: 140 }), // one pixel
            (IRect { x0: -50, y0: -50, x1: 400, y1: 400 }, IRect { x0: -40, y0: -45, x1: 410, y1: 395 }), // bigger than the canvas
        ];
        for (a, b) in moves {
            let mut full = Doc::new(300, 260);
            full.begin_stroke();
            full.fill_rect(a, INK);
            full.fill_hull(a, b, INK);
            full.end_stroke();
            let mut ext = Doc::new(300, 260);
            ext.begin_stroke();
            ext.fill_rect(a, INK);
            ext.extend_hull(a, b, INK);
            ext.end_stroke();
            assert_eq!(full.flatten_rgb(), ext.flatten_rgb());
        }
    }

    #[test]
    fn undo_redo_roundtrip() {
        let mut d = Doc::new(300, 260);
        let id0 = d.state_id();
        let mut states = vec![d.flatten_rgb()];
        for i in 0..6 {
            d.begin_stroke();
            let a = IRect { x0: 10 + i * 40, y0: 20, x1: 30 + i * 40, y1: 40 };
            let b = IRect { x0: 60 + i * 30, y0: 200, x1: 70 + i * 30, y1: 210 };
            d.fill_hull(a, b, if i % 3 == 2 { 0 } else { INK });
            // Only strokes that changed something make a history entry.
            if d.end_stroke() {
                states.push(d.flatten_rgb());
            }
        }
        assert!(states.len() >= 4);
        for k in (0..states.len() - 1).rev() {
            assert!(d.undo());
            assert_eq!(d.flatten_rgb(), states[k], "undo to state {k}");
        }
        assert!(!d.undo());
        assert_eq!(d.state_id(), id0);
        for k in 1..states.len() {
            assert!(d.redo());
            assert_eq!(d.flatten_rgb(), states[k], "redo to state {k}");
        }
        assert!(!d.redo());
    }

    #[test]
    fn flood_fill_stays_inside_walls_and_undoes() {
        let mut d = Doc::new(300, 260);
        // A closed 60x60 box outline, drawn as four thin bars.
        d.begin_stroke();
        // (x 230..290 straddles the tile border at 256)
        d.fill_rect(IRect { x0: 230, y0: 100, x1: 290, y1: 102 }, INK);
        d.fill_rect(IRect { x0: 230, y0: 158, x1: 290, y1: 160 }, INK);
        d.fill_rect(IRect { x0: 230, y0: 100, x1: 232, y1: 160 }, INK);
        d.fill_rect(IRect { x0: 288, y0: 100, x1: 290, y1: 160 }, INK);
        assert!(d.end_stroke());
        let before = d.flatten_rgb();
        let other = 0x0202_0202;
        assert!(d.flood_fill(260, 130, other));
        assert_eq!(d.pixel_at(260, 130), other);
        assert_eq!(d.pixel_at(250, 130), other); // both sides of the tile border
        assert_eq!(d.pixel_at(232, 102), other);
        assert_eq!(d.pixel_at(231, 130), INK); // the wall is untouched
        assert_eq!(d.pixel_at(50, 50), 0); // outside is untouched
        assert!(!d.flood_fill(260, 130, other)); // same colour: nothing to do
        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), before);
        // Filling the outside covers the rest of the canvas but not the box.
        assert!(d.flood_fill(5, 5, other));
        assert_eq!(d.pixel_at(299, 259), other);
        assert_eq!(d.pixel_at(260, 130), 0);
    }

    #[test]
    fn noop_stroke_makes_no_history() {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 5, y0: 5, x1: 20, y1: 20 }, 0); // erase blank paper
        assert!(!d.end_stroke());
        assert!(!d.undo());
    }

    #[test]
    fn rgba_roundtrip_is_exact_over_white() {
        let (w, h) = (150, 140);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for (i, px) in rgba.chunks_mut(4).enumerate() {
            if i % 7 == 0 {
                px.copy_from_slice(&[(i % 251) as u8, 3, 200, 255]);
            }
        }
        let d = Doc::from_data(data_from_rgba(w, h, &rgba));
        let rgb = d.flatten_rgb();
        for i in 0..(w * h) as usize {
            assert_eq!(&rgb[i * 3..i * 3 + 3], &rgba[i * 4..i * 4 + 3], "pixel {i}");
        }
    }
}
