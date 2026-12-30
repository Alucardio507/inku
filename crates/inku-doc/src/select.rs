//! Selection: which canvas pixels may be painted.
//!
//! A sparse mask with one entry per tile, like the pixels themselves:
//!   * `Empty`: nothing selected in this tile (no memory),
//!   * `Full`: all of it (no memory: the inside of a big lasso costs nothing),
//!   * `Bits`: one bit per pixel (8 KB, shared between copies), only for tiles the lasso edge
//!     passes through.
//!
//! Select-all is a single flag. No selection at all (nothing selected anywhere) means
//! "no restriction": painting works everywhere, as in any drawing program.
//!
//! The lasso outlines are kept as polygons too: a transform carries them along with the pixels.

use crate::TILE;
use inku_core::raster::IRect;
use std::sync::Arc;
use std::time::{Duration, Instant};

const WORDS_PER_ROW: usize = TILE as usize / 64;
const MASK_WORDS: usize = WORDS_PER_ROW * TILE as usize;

#[derive(Clone)]
enum TileMask {
    Empty,
    Full,
    Bits(Arc<Vec<u64>>),
}

#[derive(Clone)]
pub struct Selection {
    w: i32,
    h: i32,
    tw: i32,
    tiles: Vec<TileMask>,
    all: bool,
    active: bool,
    /// Lasso outlines (canvas coordinates): the selection is their union, each filled even-odd.
    shapes: Vec<Vec<(f32, f32)>>,
    version: u64,
    changed_at: Instant,
}

impl Selection {
    pub fn new(w: i32, h: i32) -> Self {
        let (tw, th) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
        Selection {
            w,
            h,
            tw,
            tiles: (0..tw * th).map(|_| TileMask::Empty).collect(),
            all: false,
            active: false,
            shapes: Vec::new(),
            version: 0,
            changed_at: Instant::now(),
        }
    }

    /// What is drawn (any opacity at all) on any of `layers`, all on a canvas of `w` x `h`: each
    /// a list of its tiles' pixels (None: blank). A tile at a time on all cores, straight into the
    /// mask's words.
    pub(super) fn from_alpha(w: i32, h: i32, layers: &[Vec<Option<&[u32]>>]) -> Self {
        let _part = inku_diag::part("select: read the layer's alpha");
        let mut selection = Self::new(w, h);
        let tw = selection.tw;
        inku_core::compute::par_chunks(&mut selection.tiles, 1, |idx, mask| {
            let drawn: Vec<&[u32]> = layers.iter().filter_map(|tiles| tiles[idx]).collect();
            // (An edge tile reaches past the canvas: nothing is selected there.)
            let (cols, rows) = ((w - idx as i32 % tw * TILE).min(TILE) as usize, (h - idx as i32 / tw * TILE).min(TILE) as usize);
            let mut words = vec![0u64; if drawn.is_empty() { 0 } else { MASK_WORDS }];
            for pix in drawn {
                for (row, line) in pix.as_chunks::<{ TILE as usize }>().0.iter().zip(words.as_chunks_mut::<WORDS_PER_ROW>().0).take(rows) {
                    for (px, word) in row[..cols].chunks(64).zip(line) {
                        *word |= px.iter().rev().fold(0, |bits, p| bits << 1 | u64::from(p.to_ne_bytes()[3] != 0));
                    }
                }
            }
            if words.iter().any(|&v| v != 0) {
                mask[0] = if words.iter().all(|&v| v == u64::MAX) { TileMask::Full } else { TileMask::Bits(Arc::new(words)) };
            }
        });
        selection.changed();
        selection
    }

    /// Whether every pixel of tile `idx` is selected, those past the canvas's edge too.
    pub(super) fn covers_tile(&self, idx: usize) -> bool {
        matches!(self.tiles[idx], TileMask::Full)
    }

    /// Is anything selected? If not, nothing restricts painting.
    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn is_all(&self) -> bool {
        self.all
    }

    /// The smallest rectangle holding every selected pixel (`None` if nothing is selected).
    pub fn bounds(&self) -> Option<IRect> {
        if !self.active {
            return None;
        }
        if self.all {
            return Some(IRect { x0: 0, y0: 0, x1: self.w, y1: self.h });
        }
        let mut b = IRect::EMPTY;
        for (i, tile) in self.tiles.iter().enumerate() {
            let (tx, ty) = (i as i32 % self.tw, i as i32 / self.tw);
            let (bx, by) = (tx * TILE, ty * TILE);
            match tile {
                TileMask::Empty => {}
                TileMask::Full => {
                    b = b.union(IRect { x0: bx, y0: by, x1: (bx + TILE).min(self.w), y1: (by + TILE).min(self.h) });
                }
                TileMask::Bits(words) => {
                    for ly in 0..TILE as usize {
                        for wi in 0..WORDS_PER_ROW {
                            let word = words[ly * WORDS_PER_ROW + wi];
                            if word == 0 {
                                continue;
                            }
                            let x0 = bx + (wi * 64) as i32 + word.trailing_zeros() as i32;
                            let x1 = bx + (wi * 64) as i32 + 64 - word.leading_zeros() as i32;
                            b = b.union(IRect { x0, y0: by + ly as i32, x1, y1: by + ly as i32 + 1 });
                        }
                    }
                }
            }
        }
        (b.x1 > b.x0).then_some(b)
    }

    /// Changes whenever the selection does (to know when cached paths are stale).
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Time since the selection last changed; used by the presentation layer for its glint.
    pub fn changed_age(&self) -> Duration {
        self.changed_at.elapsed()
    }

    pub fn shapes(&self) -> &[Vec<(f32, f32)>] {
        &self.shapes
    }

    /// Give a replacement selection a version newer than the selection it is replacing. A
    /// freshly constructed mask may otherwise coincidentally have the same small version number.
    pub(crate) fn set_version_after(&mut self, previous: u64) {
        self.version = previous.wrapping_add(1);
        self.changed_at = Instant::now();
    }

    fn changed(&mut self) {
        self.active = self.all || self.tiles.iter().any(|t| !matches!(t, TileMask::Empty));
        self.version += 1;
        self.changed_at = Instant::now();
    }

    /// Exchanges everything that makes up the selection with `other` (a snapshot of the same
    /// canvas). This is what undo and redo do: the history entry holds the selection the
    /// canvas is *not* showing right now, and each step swaps the two.
    pub fn swap_content(&mut self, other: &mut Selection) {
        std::mem::swap(&mut self.tiles, &mut other.tiles);
        std::mem::swap(&mut self.all, &mut other.all);
        std::mem::swap(&mut self.active, &mut other.active);
        std::mem::swap(&mut self.shapes, &mut other.shapes);
        self.version += 1; // cached paths are stale now
        self.changed_at = Instant::now();
    }

    /// Roughly how much memory this selection takes (what a history snapshot costs).
    pub fn approx_bytes(&self) -> usize {
        let bit_tiles = self.tiles.iter().filter(|t| matches!(t, TileMask::Bits(_))).count();
        let points: usize = self.shapes.iter().map(|p| p.len()).sum();
        self.tiles.len() * std::mem::size_of::<TileMask>() + bit_tiles * MASK_WORDS * 8 + points * 8
    }

    pub fn clear(&mut self) {
        if !self.active && self.shapes.is_empty() {
            return;
        }
        self.tiles.fill(TileMask::Empty);
        self.all = false;
        self.shapes.clear();
        self.changed();
    }

    pub fn select_all(&mut self) {
        if self.all {
            return;
        }
        self.all = true;
        self.shapes.clear();
        self.tiles.fill(TileMask::Full);
        self.changed();
    }

    pub fn contains(&self, x: i32, y: i32) -> bool {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return false;
        }
        if self.all {
            return true;
        }
        match &self.tiles[((y / TILE) * self.tw + x / TILE) as usize] {
            TileMask::Empty => false,
            TileMask::Full => true,
            TileMask::Bits(words) => {
                let (lx, ly) = ((x % TILE) as usize, (y % TILE) as usize);
                (words[ly * WORDS_PER_ROW + lx / 64] >> (lx % 64)) & 1 == 1
            }
        }
    }

    /// Calls `f(a, b)` for every run of selected pixels `a..b` inside `xa..xb` on row `y`.
    pub fn runs(&self, y: i32, xa: i32, xb: i32, f: &mut impl FnMut(i32, i32)) {
        let (xa, xb) = (xa.max(0), xb.min(self.w));
        if y < 0 || y >= self.h || xa >= xb {
            return;
        }
        if self.all {
            f(xa, xb);
            return;
        }
        let (ty, ly) = (y / TILE, (y % TILE) as usize);
        for tx in xa / TILE..=(xb - 1) / TILE {
            let base = tx * TILE;
            let (x0, x1) = (xa.max(base), xb.min(base + TILE));
            match &self.tiles[(ty * self.tw + tx) as usize] {
                TileMask::Empty => {}
                TileMask::Full => f(x0, x1),
                TileMask::Bits(words) => {
                    bits_runs(words, ly, (x0 - base) as usize, (x1 - base) as usize, &mut |a, b| {
                        f(base + a as i32, base + b as i32)
                    });
                }
            }
        }
    }

    /// Adds the inside of a lasso (canvas coordinates) to the selection. A pixel is inside if
    /// its centre is (even-odd rule, so a lasso that crosses itself still makes sense).
    /// Returns false (and changes nothing) if that selects no pixel that was not selected
    /// already: a click, a sliver between pixel centres, a loop inside the selection.
    pub fn add_polygon(&mut self, pts: &[(f32, f32)]) -> bool {
        if self.all || pts.len() < 3 {
            return false;
        }
        let (mut min_y, mut max_y) = (f32::MAX, f32::MIN);
        for p in pts {
            min_y = min_y.min(p.1);
            max_y = max_y.max(p.1);
        }
        let y_lo = (min_y.floor() as i32).max(0);
        let y_hi = (max_y.ceil() as i32).min(self.h);
        if y_lo >= y_hi {
            return false;
        }
        // Where every edge crosses the middle of each pixel row.
        let mut xs: Vec<Vec<f32>> = vec![Vec::new(); (y_hi - y_lo) as usize];
        for i in 0..pts.len() {
            let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
            if a.1 == b.1 {
                continue;
            }
            let (lo, hi) = if a.1 < b.1 { (a, b) } else { (b, a) };
            let r0 = ((lo.1 - 0.5).ceil() as i32).max(y_lo);
            let r1 = ((hi.1 - 0.5).ceil() as i32).min(y_hi);
            for y in r0..r1 {
                let t = ((y as f32 + 0.5) - lo.1) / (hi.1 - lo.1);
                xs[(y - y_lo) as usize].push(lo.0 + t * (hi.0 - lo.0));
            }
        }
        let mut touched: Vec<usize> = Vec::new();
        let mut added = false;
        for (i, row) in xs.iter_mut().enumerate() {
            row.sort_by(|a, b| a.total_cmp(b));
            for pair in row.as_chunks::<2>().0 {
                let xa = ((pair[0] - 0.5).ceil() as i32).max(0);
                let xb = ((pair[1] - 0.5).ceil() as i32).min(self.w);
                if xa < xb {
                    added |= self.set_span(y_lo + i as i32, xa, xb, &mut touched);
                }
            }
        }
        if !added {
            return false;
        }
        // Tiles the lasso filled completely stop costing memory.
        touched.sort_unstable();
        touched.dedup();
        for idx in touched {
            let full = matches!(&self.tiles[idx], TileMask::Bits(w) if w.iter().all(|&x| x == u64::MAX));
            if full {
                self.tiles[idx] = TileMask::Full;
            }
        }

        self.shapes.push(pts.to_vec());
        self.changed();
        true
    }

    /// Selects x in [xa, xb) of row `y`. True if that selected a pixel that was not yet.
    fn set_span(&mut self, y: i32, xa: i32, xb: i32, touched: &mut Vec<usize>) -> bool {
        let mut added = false;
        let (ty, ly) = (y / TILE, (y % TILE) as usize);
        for tx in xa / TILE..=(xb - 1) / TILE {
            let base = tx * TILE;
            let (x0, x1) = ((xa.max(base) - base) as usize, (xb.min(base + TILE) - base) as usize);
            let idx = (ty * self.tw + tx) as usize;
            let tile = &mut self.tiles[idx];
            if matches!(tile, TileMask::Full) {
                continue;
            }
            if matches!(tile, TileMask::Empty) {
                *tile = TileMask::Bits(Arc::new(vec![0u64; MASK_WORDS]));
            }
            if let TileMask::Bits(words) = tile {
                added |= set_bits(Arc::make_mut(words).as_mut_slice(), ly, x0, x1);
            }
            touched.push(idx);
        }
        added
    }
}

/// Set bits x0..x1 of row `row` in a tile mask. True if any of them was not set before.
fn set_bits(words: &mut [u64], row: usize, x0: usize, x1: usize) -> bool {
    if x0 >= x1 {
        return false;
    }
    let mut added = false;
    let (w0, w1) = (x0 / 64, (x1 - 1) / 64);
    for w in w0..=w1 {
        let lo = if w == w0 { x0 % 64 } else { 0 };
        let hi = if w == w1 { (x1 - 1) % 64 + 1 } else { 64 };
        let bits = if hi - lo == 64 { u64::MAX } else { ((1u64 << (hi - lo)) - 1) << lo };
        let word = &mut words[row * WORDS_PER_ROW + w];
        added |= *word | bits != *word;
        *word |= bits;
    }
    added
}

/// Calls `f(a, b)` for each run of set bits inside x0..x1 of row `row` (whole words at a time
/// where they are all-ones or all-zeros).
fn bits_runs(words: &[u64], row: usize, x0: usize, x1: usize, f: &mut impl FnMut(usize, usize)) {
    let mut run_start: Option<usize> = None;
    let mut x = x0;
    while x < x1 {
        let word = words[row * WORDS_PER_ROW + x / 64];
        let end = ((x / 64 + 1) * 64).min(x1);
        if word == u64::MAX {
            run_start.get_or_insert(x);
            x = end;
        } else if word == 0 {
            if let Some(s) = run_start.take() {
                f(s, x);
            }
            x = end;
        } else {
            while x < end {
                let on = (word >> (x % 64)) & 1 == 1;
                match (on, run_start) {
                    (true, None) => run_start = Some(x),
                    (false, Some(s)) => {
                        f(s, x);
                        run_start = None;
                    }
                    _ => {}
                }
                x += 1;
            }
        }
    }
    if let Some(s) = run_start {
        f(s, x1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x0: f32, y0: f32, x1: f32, y1: f32) -> Vec<(f32, f32)> {
        vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    }

    fn runs_of(s: &Selection, y: i32, xa: i32, xb: i32) -> Vec<(i32, i32)> {
        let mut v = Vec::new();
        s.runs(y, xa, xb, &mut |a, b| v.push((a, b)));
        v
    }

    #[test]
    fn nothing_selected_means_no_restriction() {
        let s = Selection::new(600, 400);
        assert!(!s.is_active());
        assert!(!s.contains(5, 5));
    }

    #[test]
    fn a_lasso_selects_the_pixels_whose_centre_is_inside() {
        let mut s = Selection::new(600, 400);
        s.add_polygon(&rect(10.0, 10.0, 20.0, 20.0));
        assert!(s.is_active());
        assert!(s.contains(10, 10) && s.contains(19, 19));
        assert!(!s.contains(9, 10) && !s.contains(20, 10) && !s.contains(10, 20) && !s.contains(10, 9));
        assert_eq!(runs_of(&s, 15, 0, 600), vec![(10, 20)]);
        assert!(runs_of(&s, 25, 0, 600).is_empty());
    }

    #[test]
    fn selections_add_up_and_cross_tile_borders() {
        let mut s = Selection::new(700, 400);
        s.add_polygon(&rect(240.0, 10.0, 270.0, 20.0)); // straddles the tile border at 256
        s.add_polygon(&rect(600.0, 10.0, 610.0, 20.0));
        assert!(s.contains(255, 12) && s.contains(256, 12) && s.contains(605, 12));
        let r = runs_of(&s, 12, 0, 700);
        assert_eq!(r.iter().map(|&(a, b)| b - a).sum::<i32>(), 30 + 10);
        // a query window clips the runs
        assert_eq!(runs_of(&s, 12, 250, 260).iter().map(|&(a, b)| b - a).sum::<i32>(), 10);
    }

    #[test]
    fn a_lasso_covering_whole_tiles_costs_no_bits_and_edges_stay_exact() {
        let mut s = Selection::new(700, 700);
        s.add_polygon(&rect(-50.0, -50.0, 600.6, 600.6));
        assert!(s.contains(0, 0) && s.contains(300, 300) && s.contains(600, 600));
        assert!(!s.contains(601, 300) && !s.contains(300, 601));
        assert!(matches!(s.tiles[0], TileMask::Full));
    }

    #[test]
    fn a_lasso_that_selects_nothing_new_changes_nothing() {
        let mut s = Selection::new(300, 300);
        assert!(!s.add_polygon(&[(5.0, 5.0), (6.0, 6.0)])); // not a polygon
        assert!(!s.add_polygon(&[(5.0, 5.0), (5.1, 5.0), (5.0, 5.1)])); // between pixel centres
        assert!(!s.is_active() && s.version() == 0);
        assert!(s.add_polygon(&rect(10.0, 10.0, 100.0, 100.0)));
        let v = s.version();
        assert!(!s.add_polygon(&rect(20.0, 20.0, 50.0, 50.0))); // already selected
        assert_eq!(s.version(), v);
        assert!(s.add_polygon(&rect(90.0, 20.0, 150.0, 50.0))); // sticks out: new pixels
        assert!(s.version() > v);
    }

    #[test]
    fn swapping_content_trades_two_selections() {
        let mut a = Selection::new(300, 300);
        a.add_polygon(&rect(10.0, 10.0, 20.0, 20.0));
        let mut b = Selection::new(300, 300);
        b.select_all();
        let v = a.version();
        a.swap_content(&mut b);
        assert!(a.is_all() && a.contains(250, 250) && a.version() > v);
        assert!(b.is_active() && !b.is_all() && b.contains(15, 15) && !b.contains(250, 250));
        assert_eq!(b.shapes().len(), 1);
        assert!(a.shapes().is_empty());
    }

    #[test]
    fn select_all_and_clear() {
        let mut s = Selection::new(300, 300);
        s.add_polygon(&rect(10.0, 10.0, 20.0, 20.0));
        s.select_all();
        assert!(s.is_all() && s.contains(299, 299) && !s.contains(300, 0));
        assert_eq!(runs_of(&s, 3, 0, 300), vec![(0, 300)]);
        s.clear();
        assert!(!s.is_active() && !s.contains(15, 15));
    }

    #[test]
    fn bounds_hug_the_selected_pixels() {
        let mut s = Selection::new(700, 400);
        assert_eq!(s.bounds(), None);
        s.add_polygon(&rect(240.0, 10.0, 270.0, 20.0)); // straddles the tile border at 256
        s.add_polygon(&rect(600.0, 100.0, 610.0, 120.0));
        assert_eq!(s.bounds(), Some(IRect { x0: 240, y0: 10, x1: 610, y1: 120 }));
        s.select_all();
        assert_eq!(s.bounds(), Some(IRect { x0: 0, y0: 0, x1: 700, y1: 400 }));
        s.clear();
        assert_eq!(s.bounds(), None);
    }

    #[test]
    fn what_is_drawn_makes_a_selection() {
        // 300 x 260: the second column's tiles, and the second row's, reach past the canvas.
        let ink = u32::from_ne_bytes([0, 0, 0, 1]);
        let full = vec![ink; (TILE * TILE) as usize];
        let mut hole = full.clone();
        hole[(3 * TILE + 100) as usize] = 0;
        let mut dot = vec![0; (TILE * TILE) as usize];
        dot[(3 * TILE + 100) as usize] = ink;
        let one = vec![Some(hole.as_slice()), Some(full.as_slice()), None, None];
        let s = Selection::from_alpha(300, 260, std::slice::from_ref(&one));
        assert!(!s.contains(100, 3) && s.contains(99, 3) && s.contains(101, 3) && s.contains(100, 2));
        assert_eq!(runs_of(&s, 3, 0, 300), [(0, 100), (101, 256), (256, 300)]);
        assert_eq!(s.bounds(), Some(IRect { x0: 0, y0: 0, x1: 300, y1: 256 }));
        // Another layer has something in the hole.
        let s = Selection::from_alpha(300, 260, &[one, vec![Some(&dot), None, None, None]]);
        assert!(s.covers_tile(0) && !s.covers_tile(1));
        assert!(!Selection::from_alpha(300, 260, &[vec![None; 4]]).is_active());
    }
}
