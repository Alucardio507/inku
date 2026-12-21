//! Flood fill, a tile at a time on all cores: what the fill reaches is found first (bit masks,
//! 64 pixels at a step), spreading from tile to tile in rounds, then painted.

use super::*;
use std::collections::HashMap;

const SIDE: usize = TILE as usize;
const WORDS: usize = SIDE / 64;
/// One bit per pixel of a tile row (or, for a side of a tile, of its column).
type Bits = [u64; WORDS];
const NONE: Bits = [0; WORDS];
const ALL: Bits = [!0; WORDS];

/// Where a fill enters a tile: through its sides (top, bottom, left, right), or at the pixel
/// (x, y) it started from.
#[derive(Clone, Copy, Default)]
struct Entry {
    sides: [Bits; 4],
    start: Option<(usize, usize)>,
}

/// A tile the fill reached.
enum Reach {
    /// All of it can be filled, so it is.
    Whole,
    /// Per row: what can be filled, and what is so far.
    Part { open: Box<[Bits; SIDE]>, filled: Box<[Bits; SIDE]> },
}

/// The runs of `open` that `seeds` touch.
fn spread(seeds: &Bits, open: &Bits) -> Bits {
    let mut out = [0; WORDS];
    let mut carry = 0;
    for i in 0..WORDS {
        let (mut s, mut o) = ((seeds[i] | carry) & open[i], open[i]);
        for step in [1, 2, 4, 8, 16, 32] {
            s |= o & (s << step);
            o &= o << step;
        }
        out[i] = s;
        carry = s >> 63;
    }
    carry = 0;
    for i in (0..WORDS).rev() {
        let (mut s, mut o) = ((out[i] | carry) & open[i], open[i]);
        for step in [1, 2, 4, 8, 16, 32] {
            s |= o & (s >> step);
            o &= o >> step;
        }
        out[i] = s;
        carry = s << 63;
    }
    out
}

fn and(a: &Bits, b: &Bits) -> Bits {
    std::array::from_fn(|i| a[i] & b[i])
}

fn and_not(a: &Bits, b: &Bits) -> Bits {
    std::array::from_fn(|i| a[i] & !b[i])
}

fn bit(bits: &Bits, i: usize) -> bool {
    bits[i / 64] >> (i % 64) & 1 == 1
}

/// Calls `f(a, b)` for every run `a..b` of set bits.
fn each_run(bits: &Bits, mut f: impl FnMut(usize, usize)) {
    let mut at = 0;
    while at < SIDE {
        let rest = bits[at / 64] >> (at % 64);
        if rest == 0 {
            at = (at / 64 + 1) * 64;
            continue;
        }
        at += rest.trailing_zeros() as usize;
        let start = at;
        while at < SIDE {
            let ones = ((!(bits[at / 64] >> (at % 64))).trailing_zeros() as usize).min(64 - at % 64);
            at += ones;
            if ones == 0 || !at.is_multiple_of(64) {
                break;
            }
        }
        f(start, at);
    }
}

impl Reach {
    /// The first and last row and column filled in each direction, as they lie on the tile's
    /// sides (see `Entry::sides`).
    fn sides(&self) -> [Bits; 4] {
        let Reach::Part { filled, .. } = self else { return [ALL; 4] };
        let column = |x: usize| {
            let mut out = NONE;
            for (y, row) in filled.iter().enumerate() {
                out[y / 64] |= u64::from(bit(row, x)) << (y % 64);
            }
            out
        };
        [filled[0], filled[SIDE - 1], column(0), column(SIDE - 1)]
    }

    /// Fill on from `entry`. Returns what newly lies on the sides.
    fn fill(&mut self, entry: &Entry) -> [Bits; 4] {
        let before = self.sides();
        let Reach::Part { open, filled } = self else { return [NONE; 4] };
        let mut todo = vec![(0, entry.sides[0]), (SIDE - 1, entry.sides[1])];
        for y in 0..SIDE {
            let mut row = NONE;
            row[0] |= u64::from(bit(&entry.sides[2], y));
            row[WORDS - 1] |= u64::from(bit(&entry.sides[3], y)) << 63;
            if row != NONE {
                todo.push((y, row));
            }
        }
        if let Some((x, y)) = entry.start {
            let mut row = NONE;
            row[x / 64] |= 1 << (x % 64);
            todo.push((y, row));
        }
        while let Some((y, seeds)) = todo.pop() {
            let seeds = and_not(&and(&seeds, &open[y]), &filled[y]);
            if seeds == NONE {
                continue;
            }
            let runs = spread(&seeds, &open[y]);
            filled[y] = std::array::from_fn(|i| filled[y][i] | runs[i]);
            if y > 0 {
                todo.push((y - 1, runs));
            }
            if y + 1 < SIDE {
                todo.push((y + 1, runs));
            }
        }
        let now = self.sides();
        std::array::from_fn(|i| and_not(&now[i], &before[i]))
    }
}

impl Doc {
    /// What of tile `idx` a fill of the colour `target` can go through: that colour, on the
    /// canvas, and selected if there is a selection (what is outside is a wall).
    fn fill_reach(&self, idx: usize, target: u32) -> Reach {
        let (ox, oy) = (idx as i32 % self.tw * TILE, idx as i32 / self.tw * TILE);
        let (w, h) = ((self.w - ox).min(TILE), (self.h - oy).min(TILE));
        let pix = self.tiles[idx].as_deref().map(|t| &t.pix);
        let selected = self.sel.is_active();
        let one_colour = match pix {
            None => target == 0,
            Some(pix) => shared_colour(pix) == Some(target),
        };
        if one_colour && !selected && (w, h) == (TILE, TILE) {
            return Reach::Whole;
        }
        let mut open = Box::new([NONE; SIDE]);
        for y in 0..h as usize {
            let row = &mut open[y];
            match pix {
                None if target != 0 => break,
                None => row.fill(!0),
                Some(pix) => {
                    for (word, px) in row.iter_mut().zip(pix[y * SIDE..(y + 1) * SIDE].as_chunks::<64>().0) {
                        *word = px.iter().enumerate().fold(0, |acc, (i, &p)| acc | u64::from(p == target) << i);
                    }
                }
            }
            let mut allowed = NONE;
            let mut allow = |a: i32, b: i32| {
                for x in (a - ox) as usize..(b - ox) as usize {
                    allowed[x / 64] |= 1 << (x % 64);
                }
            };
            if selected {
                self.sel.runs(oy + y as i32, ox, ox + w, &mut allow);
            } else if w < TILE {
                allow(ox, ox + w);
            } else {
                allowed = ALL;
            }
            *row = and(row, &allowed);
        }
        if open.iter().all(|row| *row == ALL) {
            return Reach::Whole;
        }
        Reach::Part { open, filled: Box::new([NONE; SIDE]) }
    }

    /// Flood fill (4-connected, exact colour match) from (x, y) with `ink`, as one undo step.
    /// The brush has no anti-aliasing, so an exact match is the right test.
    /// Returns true if anything changed (a history entry was made).
    pub fn flood_fill(&mut self, x: i32, y: i32, ink: impl Into<Ink>) -> bool {
        let ink: Ink = ink.into();
        if self.in_stroke || x < 0 || y < 0 || x >= self.w || y >= self.h {
            return false;
        }
        let target = self.pixel_at(x, y);
        // Everything the fill reaches is `target`, so a translucent ink gives all of it the
        // same new colour: work that out once and fill with it as a plain colour.
        let v = ink.over(target);
        if target == v || (self.sel.is_active() && !self.sel.contains(x, y)) {
            return false;
        }

        // What it reaches. Each round fills on in every tile just entered, on all cores, and
        // hands what came to their sides to the tiles beside them.
        let (tw, th) = (self.tw, self.th);
        let mut reached: HashMap<usize, Reach> = HashMap::new();
        let first = Entry { start: Some(((x % TILE) as usize, (y % TILE) as usize)), ..Entry::default() };
        let mut entered = HashMap::from([((y / TILE * tw + x / TILE) as usize, first)]);
        while !entered.is_empty() {
            type Step = (usize, Entry, Option<Reach>, [Bits; 4]);
            let mut round: Vec<Step> = entered.drain().map(|(idx, entry)| (idx, entry, reached.remove(&idx), [NONE; 4])).collect();
            let doc = &*self;
            par_each(&mut round, |(idx, entry, reach, out)| {
                let new = reach.is_none();
                let reach = reach.get_or_insert_with(|| doc.fill_reach(*idx, target));
                *out = if new && matches!(reach, Reach::Whole) { [ALL; 4] } else { reach.fill(entry) };
            });
            for (idx, _, reach, out) in round {
                reached.extend(reach.map(|r| (idx, r)));
                let (tx, ty) = (idx as i32 % tw, idx as i32 / tw);
                // (Out through the top is in through the bottom of the tile above, and so on.)
                for (side, (dx, dy), into) in [(0, (0, -1), 1), (1, (0, 1), 0), (2, (-1, 0), 3), (3, (1, 0), 2)] {
                    let (nx, ny) = (tx + dx, ty + dy);
                    if out[side] == NONE || nx < 0 || ny < 0 || nx >= tw || ny >= th {
                        continue;
                    }
                    let next = (ny * tw + nx) as usize;
                    if matches!(reached.get(&next), Some(Reach::Whole)) {
                        continue;
                    }
                    let seeds = &mut entered.entry(next).or_default().sides[into];
                    *seeds = std::array::from_fn(|i| seeds[i] | out[side][i]);
                }
            }
        }

        // The pixels.
        let mut jobs: Vec<(usize, IRect)> = Vec::with_capacity(reached.len());
        for (&idx, reach) in &reached {
            let mut local = IRect { x0: 0, y0: 0, x1: TILE, y1: TILE };
            if let Reach::Part { filled, .. } = reach {
                local = IRect::EMPTY;
                for (y, row) in filled.iter().enumerate() {
                    each_run(row, |a, b| local = local.union(IRect { x0: a as i32, y0: y as i32, x1: b as i32, y1: y as i32 + 1 }));
                }
            }
            if local.x0 < local.x1 {
                jobs.push((idx, local));
            }
        }
        jobs.sort_unstable_by_key(|job| job.0);
        self.begin_stroke();
        for &(idx, local) in &jobs {
            self.tile_for_write(idx, local);
        }
        let whole = shared_uniform(v);
        self.write_tiles(&jobs, |pix, _, idx, _| match &reached[&idx] {
            Reach::Whole => *pix = whole.clone(),
            Reach::Part { filled, .. } => {
                let pix = Arc::make_mut(pix);
                for (y, row) in filled.iter().enumerate() {
                    each_run(row, |a, b| pix[y * SIDE + a..y * SIDE + b].fill(v));
                }
            }
        });
        self.end_stroke()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plain fill, a pixel at a time: what `flood_fill` must do.
    fn plain(d: &mut Doc, x: i32, y: i32, v: u32) {
        let target = d.pixel_at(x, y);
        d.begin_stroke();
        let mut todo = vec![(x, y)];
        while let Some((x, y)) = todo.pop() {
            let on = x >= 0 && y >= 0 && x < d.w && y < d.h;
            if on && d.pixel_at(x, y) == target && (!d.sel.is_active() || d.sel.contains(x, y)) {
                d.write_row(y, x, &[v]);
                todo.extend([(x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)]);
            }
        }
        d.end_stroke();
    }

    /// Speckles dense enough to make winding, dead-ended regions across the tile borders, with
    /// and without a selection, on a canvas that ends inside a tile.
    #[test]
    fn the_fill_reaches_exactly_what_a_plain_one_does() {
        for (seed, density) in [(1u32, 20), (2, 35), (3, 40), (4, 0)] {
            for lasso in [false, true] {
                let mut docs = [Doc::new(600, 530), Doc::new(600, 530)];
                for d in &mut docs {
                    let mut r = seed;
                    d.begin_stroke();
                    for y in 0..530 {
                        for x in 0..600 {
                            r = r.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                            if (r >> 16) % 100 < density && (x, y) != (300, 250) {
                                d.write_row(y, x, &[0xff00_0000]);
                            }
                        }
                    }
                    d.end_stroke();
                    if lasso {
                        assert!(d.add_lasso(&[(20.0, 30.0), (590.0, 60.0), (420.0, 520.0), (310.0, 300.0), (90.0, 500.0)]));
                    }
                }
                let [a, b] = &mut docs;
                let before = a.flatten_rgb();
                assert!(a.flood_fill(300, 250, 0xff12_3456u32));
                plain(b, 300, 250, 0xff12_3456);
                assert!(a.flatten_rgb() == b.flatten_rgb(), "seed {seed}, density {density}, lasso {lasso}");
                // (And over what it just filled.)
                assert!(a.flood_fill(300, 250, 0xff65_4321u32));
                plain(b, 300, 250, 0xff65_4321);
                assert!(a.flatten_rgb() == b.flatten_rgb(), "again: seed {seed}, density {density}, lasso {lasso}");
                assert!(a.undo() && a.undo());
                assert!(a.flatten_rgb() == before, "undo");
            }
        }
    }

    #[test]
    fn runs_cross_words() {
        let mut bits = NONE;
        for x in (3..5).chain(60..130).chain(192..256) {
            bits[x / 64] |= 1 << (x % 64);
        }
        let mut runs = Vec::new();
        each_run(&bits, |a, b| runs.push((a, b)));
        assert_eq!(runs, [(3, 5), (60, 130), (192, 256)]);
        let mut seed = NONE;
        seed[1] = 1 << 10;
        let mut runs = Vec::new();
        each_run(&spread(&seed, &bits), |a, b| runs.push((a, b)));
        assert_eq!(runs, [(60, 130)]);
    }
}
