//! Selection: which canvas pixels may be painted.
//!
//! A sparse mask with one entry per tile, like the pixels themselves:
//!   * `Empty`: nothing selected in this tile (no memory),
//!   * `Full`: all of it (no memory: the inside of a big lasso costs nothing),
//!   * `Bits`: one bit per pixel (8 KB), only for tiles the lasso edge passes through.
//! Select-all is a single flag. No selection at all (nothing selected anywhere) means
//! "no restriction": painting works everywhere, as in any drawing program.
//!
//! The lasso outlines are kept as polygons too. They are what the animated overlay and the
//! marching-ants contour are drawn from (vector paths stay crisp at any zoom, and cost
//! nothing to keep up to date compared with tracing the mask).

use crate::doc::TILE;
use crate::raster::IRect;
use std::time::{Duration, Instant};

const WORDS_PER_ROW: usize = TILE as usize / 64;
const MASK_WORDS: usize = WORDS_PER_ROW * TILE as usize;

#[derive(Clone)]
enum TileMask {
    Empty,
    Full,
    Bits(Box<[u64]>),
}

#[derive(Clone)]
pub struct Selection {
    w: i32,
    h: i32,
    tw: i32,
    tiles: Vec<TileMask>,
    all: bool,
    active: bool,
    /// Lasso outlines (canvas coordinates), all wound the same way so that filling them with
    /// the non-zero rule gives their union.
    shapes: Vec<Vec<(f32, f32)>>,
    /// The outer boundary of the selection as polylines (see `rebuild_contour`).
    contour: Vec<Vec<(f32, f32)>>,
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
            contour: Vec::new(),
            version: 0,
            changed_at: Instant::now(),
        }
    }

    /// Build a selection from rows of runs: `rows[y]` lists the selected `(x0, x1)` spans of
    /// row `y` (sorted, not touching, `x1` exclusive). This is how a layer's alpha becomes a
    /// selection. The mask is filled a span at a time, and the outline is traced from the same
    /// runs (see `trace_contour`): nothing here looks at a single pixel.
    pub fn from_runs(w: i32, h: i32, rows: &[Vec<(i32, i32)>]) -> Self {
        let mut selection = Self::new(w, h);
        let mut touched = Vec::new();
        for (y, runs) in rows.iter().enumerate().take(h.max(0) as usize) {
            for &(x0, x1) in runs {
                let (x0, x1) = (x0.max(0), x1.min(w));
                if x0 < x1 {
                    selection.set_span(y as i32, x0, x1, &mut touched);
                }
            }
        }
        touched.sort_unstable();
        touched.dedup();
        for idx in touched {
            if matches!(&selection.tiles[idx], TileMask::Bits(words) if words.iter().all(|&v| v == u64::MAX)) {
                selection.tiles[idx] = TileMask::Full;
            }
        }
        selection.contour = trace_contour(w, h, rows);
        selection.shapes.clear();
        selection.changed();
        selection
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

    pub fn contour(&self) -> &[Vec<(f32, f32)>] {
        &self.contour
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
        std::mem::swap(&mut self.contour, &mut other.contour);
        self.version += 1; // cached paths are stale now
        self.changed_at = Instant::now();
    }

    /// Roughly how much memory this selection takes (what a history snapshot costs).
    pub fn approx_bytes(&self) -> usize {
        let bit_tiles = self.tiles.iter().filter(|t| matches!(t, TileMask::Bits(_))).count();
        let points: usize = self.shapes.iter().chain(&self.contour).map(|p| p.len()).sum();
        self.tiles.len() * std::mem::size_of::<TileMask>() + bit_tiles * MASK_WORDS * 8 + points * 8
    }

    pub fn clear(&mut self) {
        if !self.active && self.shapes.is_empty() {
            return;
        }
        for t in &mut self.tiles {
            *t = TileMask::Empty;
        }
        self.all = false;
        self.shapes.clear();
        self.contour.clear();
        self.changed();
    }

    pub fn select_all(&mut self) {
        if self.all {
            return;
        }
        self.all = true;
        self.shapes.clear();
        for t in &mut self.tiles {
            *t = TileMask::Full;
        }
        let (w, h) = (self.w as f32, self.h as f32);
        self.contour = vec![vec![(0.0, 0.0), (w, 0.0), (w, h), (0.0, h), (0.0, 0.0)]];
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

    fn contains_f(&self, x: f32, y: f32) -> bool {
        x >= 0.0 && y >= 0.0 && self.contains(x.floor() as i32, y.floor() as i32)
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
            for pair in row.chunks_exact(2) {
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

        // Keep the outline (wound consistently) for the overlay and the contour.
        let mut shape = pts.to_vec();
        let area: f32 = (0..shape.len())
            .map(|i| {
                let (a, b) = (shape[i], shape[(i + 1) % shape.len()]);
                a.0 * b.1 - b.0 * a.1
            })
            .sum();
        if area < 0.0 {
            shape.reverse();
        }
        self.shapes.push(shape);
        self.rebuild_contour();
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
                *tile = TileMask::Bits(vec![0u64; MASK_WORDS].into_boxed_slice());
            }
            if let TileMask::Bits(words) = tile {
                added |= set_bits(words, ly, x0, x1);
            }
            touched.push(idx);
        }
        added
    }

    /// The visible boundary: pieces of the lasso outlines that really separate selected from
    /// unselected pixels. An edge that lies inside another lasso (overlapping selections) has
    /// selected pixels on both sides and is dropped.
    fn rebuild_contour(&mut self) {
        let mut out: Vec<Vec<(f32, f32)>> = Vec::new();
        let perimeter: f32 = self
            .shapes
            .iter()
            .map(|p| {
                (0..p.len())
                    .map(|i| {
                        let (a, b) = (p[i], p[(i + 1) % p.len()]);
                        ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt()
                    })
                    .sum::<f32>()
            })
            .sum();
        let step = (perimeter / 3000.0).max(2.0); // canvas px per test piece
        for poly in &self.shapes {
            let mut run: Vec<(f32, f32)> = Vec::new();
            for i in 0..poly.len() {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                let len = (dx * dx + dy * dy).sqrt();
                if len < 1e-3 {
                    continue;
                }
                let (nx, ny) = (-dy / len, dx / len);
                let pieces = (len / step).ceil().max(1.0) as usize;
                for k in 0..pieces {
                    let (t0, t1) = (k as f32 / pieces as f32, (k + 1) as f32 / pieces as f32);
                    let tm = (t0 + t1) * 0.5;
                    let m = (a.0 + dx * tm, a.1 + dy * tm);
                    let side_a = self.contains_f(m.0 + nx * 0.8, m.1 + ny * 0.8);
                    let side_b = self.contains_f(m.0 - nx * 0.8, m.1 - ny * 0.8);
                    if side_a != side_b {
                        if run.is_empty() {
                            run.push((a.0 + dx * t0, a.1 + dy * t0));
                        }
                        run.push((a.0 + dx * t1, a.1 + dy * t1));
                    } else if !run.is_empty() {
                        out.push(std::mem::take(&mut run));
                    }
                }
            }
            if !run.is_empty() {
                out.push(run);
            }
        }
        self.contour = out;
    }
}

/// The outline is drawn as one vector path, so its size is what costs time (building it, and
/// stroking it dashed). Past this many runs, or points, the outline is traced from a mask
/// shrunk to half the size (and again, as often as it takes): a very busy alpha still gets an
/// outline that follows it, only a little coarser, instead of a path of millions of pieces.
/// The selection itself (what painting is limited to) always stays pixel exact.
const CONTOUR_MAX_RUNS: usize = 8_000;
const CONTOUR_MAX_POINTS: usize = 40_000;

type Runs = Vec<Vec<(i32, i32)>>;

/// The mask with every 2x2 block of pixels that has any selected pixel as one pixel.
fn halve(rows: &[Vec<(i32, i32)>]) -> Runs {
    rows.chunks(2)
        .map(|pair| {
            let mut v: Vec<(i32, i32)> = pair.iter().flatten().map(|&(a, b)| (a / 2, (b + 1) / 2)).collect();
            v.sort_unstable();
            let mut out: Vec<(i32, i32)> = Vec::with_capacity(v.len());
            for (a, b) in v {
                match out.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => out.push((a, b)),
                }
            }
            out
        })
        .collect()
}

/// Calls `f(x0, x1)` for the parts of the spans `a` that are not covered by the spans `b`.
fn subtract(a: &[(i32, i32)], b: &[(i32, i32)], f: &mut impl FnMut(i32, i32)) {
    let mut j = 0;
    for &(a0, a1) in a {
        let mut x = a0;
        while j < b.len() && b[j].1 <= x {
            j += 1;
        }
        let mut k = j;
        while k < b.len() && b[k].0 < a1 {
            if b[k].0 > x {
                f(x, b[k].0);
            }
            x = x.max(b[k].1);
            k += 1;
        }
        if x < a1 {
            f(x, a1);
        }
    }
}

/// The boundary of the selected spans as closed polylines (canvas coordinates), the pixel-exact
/// outline, with every straight stretch one segment. `rows` may be a mask shrunk `scale` times
/// (see `halve`); the points are scaled back up and kept inside the canvas `w` x `h`.
fn trace_loops(rows: &[Vec<(i32, i32)>], scale: i32, w: i32, h: i32) -> Vec<Vec<(f32, f32)>> {
    // Directed edges, the inside on the same side of each: tops run right, rights run down,
    // bottoms run left, lefts run up.
    let mut edges: Vec<((i32, i32), (i32, i32))> = Vec::new();
    for (y, runs) in rows.iter().enumerate() {
        let y = y as i32;
        for &(a, b) in runs {
            edges.push(((a, y + 1), (a, y)));
            edges.push(((b, y), (b, y + 1)));
        }
    }
    let none: Vec<(i32, i32)> = Vec::new();
    for y in 0..=rows.len() {
        let above = if y == 0 { &none } else { &rows[y - 1] };
        let below = rows.get(y).unwrap_or(&none);
        let yy = y as i32;
        subtract(below, above, &mut |x0, x1| edges.push(((x0, yy), (x1, yy)))); // top edges
        subtract(above, below, &mut |x0, x1| edges.push(((x1, yy), (x0, yy)))); // bottom edges
    }

    // Edges by their starting point (at most two start at any point: a saddle).
    let key = |p: (i32, i32)| ((p.1 as u64) << 32) | p.0 as u32 as u64;
    let mut by_start: Vec<(u64, u32)> = edges.iter().enumerate().map(|(i, e)| (key(e.0), i as u32)).collect();
    by_start.sort_unstable();
    let mut used = vec![false; edges.len()];
    let to_pt = |p: (i32, i32)| ((p.0 * scale).min(w) as f32, (p.1 * scale).min(h) as f32);

    let mut loops: Vec<Vec<(f32, f32)>> = Vec::new();
    for first in 0..edges.len() {
        if used[first] {
            continue;
        }
        let origin = edges[first].0;
        let mut pts: Vec<(i32, i32)> = vec![origin];
        let mut dir = (0, 0);
        let mut cur = first;
        loop {
            used[cur] = true;
            let (from, to) = edges[cur];
            let d = ((to.0 - from.0).signum(), (to.1 - from.1).signum());
            if d == dir {
                *pts.last_mut().expect("the loop has a first point") = to; // same way on: extend
            } else {
                pts.push(to);
                dir = d;
            }
            if to == origin {
                break;
            }
            let at = by_start.partition_point(|&(k, _)| k < key(to));
            let next = by_start[at..].iter().take_while(|&&(k, _)| k == key(to)).map(|&(_, i)| i as usize).find(|&i| !used[i]);
            match next {
                Some(i) => cur = i,
                None => break,
            }
        }
        if pts.len() >= 3 {
            loops.push(pts.into_iter().map(to_pt).collect());
        }
    }
    loops
}

/// The outline of the selected spans for drawing, as fine as the budget allows.
fn trace_contour(w: i32, h: i32, rows: &[Vec<(i32, i32)>]) -> Vec<Vec<(f32, f32)>> {
    let mut owned: Runs = Vec::new();
    let mut shrunk = false;
    let mut scale = 1;
    loop {
        let level: &[Vec<(i32, i32)>] = if shrunk { &owned } else { rows };
        let runs: usize = level.iter().map(Vec::len).sum();
        if runs <= CONTOUR_MAX_RUNS || level.len() <= 8 {
            let loops = trace_loops(level, scale, w, h);
            let points: usize = loops.iter().map(Vec::len).sum();
            if points <= CONTOUR_MAX_POINTS || level.len() <= 8 {
                return loops;
            }
        }
        let next = halve(level);
        owned = next;
        shrunk = true;
        scale *= 2;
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
    fn the_contour_follows_the_outside_only() {
        let mut s = Selection::new(400, 400);
        s.add_polygon(&rect(100.0, 100.0, 200.0, 200.0));
        assert!(!s.contour().is_empty());
        // a second square overlapping the first: the right edge of the first (x = 200) and the
        // left edge of the second (x = 150) now lie inside the other one, so they are not part
        // of the boundary any more (the shared top and bottom lines still are)
        s.add_polygon(&rect(150.0, 100.0, 250.0, 200.0));
        let interior = |&(x, y): &(f32, f32)| {
            y > 105.0 && y < 195.0 && ((x - 200.0).abs() < 1.5 || (x - 150.0).abs() < 1.5)
        };
        assert!(s.contour().iter().flatten().all(|p| !interior(p)));
        assert!(s.contour().iter().flatten().any(|&(x, y)| (y - 100.0).abs() < 0.5 && x > 120.0 && x < 180.0));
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
    fn runs_make_a_selection_and_one_chained_outline() {
        // a 4 x 2 block at (2, 1)
        let rows = vec![vec![], vec![(2, 6)], vec![(2, 6)], vec![]];
        let s = Selection::from_runs(10, 4, &rows);
        assert!(s.is_active());
        assert!(s.contains(2, 1) && s.contains(5, 2) && !s.contains(6, 1) && !s.contains(2, 0) && !s.contains(2, 3));
        assert_eq!(s.contour().len(), 1);
        let n = s.contour()[0].len();
        assert!((5..=6).contains(&n), "four corners, closed (got {n} points)");
        for &(x, y) in &s.contour()[0] {
            assert!((x == 2.0 || x == 6.0) && (1.0..=3.0).contains(&y) || (y == 1.0 || y == 3.0) && (2.0..=6.0).contains(&x));
        }
    }

    #[test]
    fn a_hole_gets_its_own_outline() {
        // a 5 x 5 block with the middle pixel missing
        let mut rows = vec![vec![(0, 5)]; 5];
        rows[2] = vec![(0, 2), (3, 5)];
        let s = Selection::from_runs(5, 5, &rows);
        assert!(!s.contains(2, 2) && s.contains(1, 2));
        assert_eq!(s.contour().len(), 2);
    }

    #[test]
    fn a_very_busy_mask_gets_a_coarser_outline_not_a_huge_one() {
        // every other pixel of every row: 2 million single-pixel runs
        let rows: Vec<Vec<(i32, i32)>> = (0..2000).map(|_| (0..1000).map(|i| (i * 2, i * 2 + 1)).collect()).collect();
        let c = trace_contour(2000, 2000, &rows);
        let points: usize = c.iter().map(Vec::len).sum();
        assert!(points <= CONTOUR_MAX_POINTS, "{points} points");
    }
}
