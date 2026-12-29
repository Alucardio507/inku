//! Where each picture of the wall goes: whole, in its own shape, all about equally large and as large as there
//! is room for, touching each other in rows as wide as the wall, in which wide pictures are stacked beside tall ones.
//! Under the picture shown (`lay`), or around it in strips that move up and down (`Ring`).

/// The side of a square picture where there are too many for the wall: they are not made smaller, it scrolls.
pub const LEAST: f32 = 132.0;
/// Heights a row may have, for a picture of area 1: a high one has room for stacks, a low one for wide pictures.
const HEIGHTS: [f32; 6] = [0.75, 1.0, 1.25, 1.55, 1.9, 2.4];
/// The most pictures on top of each other in a row.
const STACK: usize = 3;
/// What a last row's empty part costs, against pictures of another size than the rest.
const EMPTY: f32 = 1.5;
/// What starting a row where one started before is worth: more moves fewer pictures at a change (of 150, about 11
/// sideways when one goes, 16 with 1, 56 with 0), and leaves them less equal in size.
const STAY: f32 = 3.0;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Place {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Default)]
pub struct Wall {
    /// One for each picture.
    pub places: Vec<Place>,
    /// The pictures that start a row.
    pub rows: Vec<usize>,
    pub height: f32,
    /// How wide its rows are, and the area they were made for a picture to have.
    pub made: (f32, f32),
}

/// The best way found to line up a row's first pictures in piles of 1 to `STACK`.
#[derive(Clone, Copy)]
struct Line {
    /// Of ln(area / wanted area), over the pictures: the sum of the squares, and the sum.
    squares: f32,
    sum: f32,
    /// The row is `per_height * height` wide; and ln of that.
    per_height: f32,
    log: f32,
    /// Pictures in its last pile.
    pile: usize,
}

const NOTHING: Line = Line { squares: 0.0, sum: 0.0, per_height: 0.0, log: 0.0, pile: 0 };

/// A pile's width / height, from its pictures' shapes: their heights add up.
fn pile(shapes: &[f32]) -> f32 {
    1.0 / shapes.iter().map(|s| 1.0 / s).sum::<f32>()
}

/// The rows there can be of some pictures, each worked out when it is first asked for. A row's height is one of
/// `HEIGHTS` for pictures of area 1, so what is found holds for every size tried, on every wall: keep it from one to
/// the next (working it out was most of the time a wall took).
#[derive(Default)]
pub struct Rows {
    shapes: Vec<f32>,
    /// ln of the shapes.
    logs: Vec<f32>,
    /// From each picture on, in each of `HEIGHTS`: `[k]` is the first `k` pictures in a row.
    lines: Vec<[Vec<Line>; HEIGHTS.len()]>,
}

impl Rows {
    /// Of pictures of these shapes (width / height) from now on. What was found of the first ones stays, up to where they differ.
    pub fn set(&mut self, shapes: &[f32]) {
        let same = self.shapes.iter().zip(shapes).take_while(|(a, b)| a == b).count();
        if same < self.shapes.len() {
            self.shapes.truncate(same);
            self.logs.truncate(same);
            self.lines.truncate(same);
            for (from, lines) in self.lines.iter_mut().enumerate() {
                lines.iter_mut().for_each(|l| l.truncate(same - from + 1));
            }
        }
        self.shapes.extend(&shapes[same..]);
        self.logs.extend(shapes[same..].iter().map(|s| s.ln()));
        self.lines.resize(shapes.len(), Default::default());
    }

    #[cfg(test)]
    fn of(shapes: &[f32]) -> Rows {
        let mut rows = Rows::default();
        rows.set(shapes);
        rows
    }

    /// The rows from picture `from` on, of those before `to`: as many pictures as could share a wall this wide (for a row of height 1).
    fn lines(&mut self, from: usize, to: usize, high: usize, width: f32) -> &[Line] {
        let (shapes, logs, lines) = (&self.shapes[from..], &self.logs[from..], &mut self.lines[from][high]);
        if lines.is_empty() {
            lines.push(NOTHING);
        }
        let mut k = 0;
        while k < to - from && lines[k].per_height <= width * 1.4 {
            k += 1;
            if k < lines.len() {
                continue;
            }
            let best = (1..=STACK.min(k)).map(|n| {
                let before = lines[k - n];
                let shape = pile(&shapes[k - n..k]);
                let square = 2.0 * (shape * HEIGHTS[high]).ln();
                let off = logs[k - n..k].iter().map(|log| square - log);
                let (squares, sum) = off.fold((before.squares, before.sum), |(q, s), d| (q + d * d, s + d));
                Line { squares, sum, per_height: before.per_height + shape, log: 0.0, pile: n }
            });
            let line = best.min_by(|a, b| a.squares.total_cmp(&b.squares)).unwrap_or(NOTHING);
            lines.push(Line { log: line.per_height.ln(), ..line });
        }
        &lines[..=k]
    }
}

/// How much larger (ln of the area) pictures have to get for all of them to change their size.
const STAY_SIZE: f32 = 0.2;

/// The wall of the pictures `first..end`, of about `area`, by the cheapest rows from the first to the last.
fn wall(all: &mut Rows, (first, end): (usize, usize), width: f32, area: f32, were_rows: &[usize]) -> Wall {
    /// The cheapest way to this picture: its last row.
    #[derive(Clone, Copy)]
    struct Way {
        cost: f32,
        from: usize,
        high: usize,
        height: f32,
    }
    let (count, side) = (end - first, area.sqrt());
    let mut ways = vec![Way { cost: f32::INFINITY, from: 0, high: 0, height: 0.0 }; count + 1];
    ways[0].cost = 0.0;
    for from in 0..count {
        let start = ways[from].cost - if were_rows.binary_search(&from).is_ok() { STAY } else { 0.0 };
        for (high, nominal) in HEIGHTS.iter().map(|h| h * side).enumerate() {
            let wide = width / nominal;
            let log = wide.ln();
            for (k, line) in all.lines(first + from, end, high, wide).iter().enumerate().skip(1) {
                let way = &mut ways[from + k];
                let mut offer = |cost: f32, height: f32| {
                    if start + cost < way.cost {
                        *way = Way { cost: start + cost, from, high, height };
                    }
                };
                // As wide as the wall: every area grows by the square of what the height does.
                let more = 2.0 * (log - line.log);
                offer(line.squares + 2.0 * more * line.sum + k as f32 * more * more, width / line.per_height);
                let filled = line.per_height / wide;
                if from + k == count && filled < 1.0 {
                    offer(line.squares + EMPTY * (1.0 - filled), nominal);
                }
            }
        }
    }
    let mut rows = Vec::new();
    let mut to = count;
    while to > 0 {
        rows.push((ways[to], to));
        to = ways[to].from;
    }
    rows.reverse();
    let mut wall = Wall { places: Vec::with_capacity(count), made: (width, area), ..Default::default() };
    for (Way { from, high, height, .. }, to) in rows {
        let row = &all.lines[first + from][high];
        let mut piles = Vec::new();
        let mut k = to - from;
        while k > 0 {
            piles.push(row[k].pile);
            k -= row[k].pile;
        }
        // (A last row begins where the others do; a row alone is in the middle.)
        let last = row[to - from];
        let mut x = if from == 0 { ((width - last.per_height * height) * 0.5).max(0.0) } else { 0.0 };
        for n in piles.into_iter().rev() {
            let of = &all.shapes[first + wall.places.len()..][..n];
            let w = pile(of) * height;
            let mut y = wall.height;
            for s in of {
                wall.places.push(Place { x, y, w, h: w / s });
                y += w / s;
            }
            x += w;
        }
        wall.rows.push(from);
        wall.height += height;
    }
    wall
}

/// Place the pictures, in their order, on a wall of this size. All of them are in
/// sight if they are not too many for that. `were`: `rows` and `made` of the
/// wall before this one: what was good enough stays.
pub fn lay(rows: &mut Rows, (width, height): (f32, f32), (were_rows, made): (&[usize], (f32, f32))) -> Wall {
    if rows.shapes.is_empty() || width <= 0.0 || height <= 0.0 {
        return Wall::default();
    }
    // Of the ways to have all in sight, the one that shows them largest (by the mean of ln(area): no large one
    // makes up for a small one). A wall that gets too high is made narrower.
    let (count, whole) = (rows.shapes.len() as f32, (0, rows.shapes.len()));
    let mut best: Option<(f32, Wall)> = None;
    let share = width * height / count;
    let worth = |all: &Wall, shrink: f32| all.places.iter().map(|p| (p.w * p.h * shrink * shrink).ln()).sum::<f32>() / count;
    let centre = |mut all: Wall, shrink: f32| {
        all.made = (all.made.0 * shrink, all.made.1 * shrink * shrink);
        let left = (width - all.made.0) * 0.5;
        all.places.iter_mut().for_each(|p| *p = Place { x: p.x * shrink + left, y: p.y * shrink, w: p.w * shrink, h: p.h * shrink });
        all.height *= shrink;
        all
    };
    let enough = share >= LEAST * LEAST;
    if enough && made.0 > 0.0 && made.0 <= width {
        let all = wall(rows, whole, made.0, made.1, were_rows);
        if all.height <= height {
            best = Some((worth(&all, 1.0) + STAY_SIZE, centre(all, 1.0)));
        }
    }
    let mut area = 2.5 * share;
    for _ in 0..if enough { 32 } else { 0 } {
        let mut all = wall(rows, whole, width, area, were_rows);
        let mut k = (height / all.height).min(1.0);
        if k < 1.0 {
            all = wall(rows, whole, width * k, area * k * k, were_rows);
            k *= (height / all.height).min(1.0);
        }
        let shrink = (height / all.height).min(1.0);
        let size = worth(&all, shrink);
        if size > 2.0 * LEAST.ln() && best.as_ref().is_none_or(|(most, _)| size > *most) {
            best = Some((size, centre(all, shrink)));
        }
        if area * k * k < LEAST * LEAST * 0.5 {
            break;
        }
        area *= 0.94;
    }
    if let Some((_, all)) = best {
        return all;
    }
    wall(rows, whole, width, LEAST * LEAST, were_rows)
}

/// About how many pictures are around the one shown at a time.
const COMFORT: f32 = 26.0;
/// The part of the height a square picture shown has with others around it, and how much wider the ring is at its sides
/// than high above it, at most.
const MIDDLE: f32 = 0.55;
const SIDES: f32 = 2.0;
/// Rows of pictures above the one shown, and as many below it.
const LINES: usize = 2;
/// The part of the page's height above the ring, and under it, where the pictures that come next look in, fading: none in the ring does.
const PEEK: f32 = 0.055;

/// The ring around the picture shown: as wide at the left as at the right, and as high above as below. It fits closely
/// around any picture, only larger or smaller for another one, and all that is in it with it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    page: (f32, f32),
    /// How wide the ring may be.
    most: f32,
    /// A side's width / the picture's height, and the height above it / the picture's width.
    side: f32,
    top: f32,
    /// The size of the place kept clear in it.
    hole: (f32, f32),
}

impl Frame {
    /// In the middle of a page, this far from its sides.
    pub fn new(page: (f32, f32), beside: f32) -> Frame {
        let most = page.0 - 2.0 * beside;
        let tall = page.1 * (1.0 - 2.0 * PEEK);
        let high = tall * MIDDLE;
        let top = (tall - high) * 0.5;
        let wide = high.min(most * 0.5);
        let side = ((most - wide) * 0.5).min(top * SIDES);
        Frame { page, most, side: side / high, top: top / wide, hole: (wide, high) }
    }

    /// The same around a place of this size.
    pub fn around(self, hole: (f32, f32)) -> Frame {
        Frame { hole, ..self }
    }

    /// How wide its sides are.
    pub fn beside(&self) -> f32 {
        self.side * self.hole.1
    }

    /// How high it is above the picture, and under it.
    pub fn above(&self) -> f32 {
        self.top * self.hole.0
    }

    /// How high each of the rows there is.
    pub fn row(&self) -> f32 {
        self.above() / LINES as f32
    }

    /// The most a picture of this size can be enlarged for it and the ring, with this gap between them, to be on the page.
    pub fn zoom(&self, (w, h): (f64, f64), gap: f64) -> f64 {
        let (side, top) = (self.side as f64, self.top as f64);
        let by_width = (self.most as f64 - 2.0 * gap * (1.0 + 2.0 * side)) / (w + 2.0 * side * h);
        let by_height = ((self.page.1 - 2.0 * self.peek()) as f64 - 2.0 * gap * (1.0 + 2.0 * top)) / (h + 2.0 * top * w);
        by_width.min(by_height)
    }

    fn centred(&self, w: f32, h: f32) -> Place {
        Place { x: (self.page.0 - w) * 0.5, y: (self.page.1 - h) * 0.5, w, h }
    }

    /// The place kept clear.
    pub fn hole(&self) -> Place {
        self.centred(self.hole.0, self.hole.1)
    }

    /// The ring's outline.
    pub fn bounds(&self) -> Place {
        self.centred(self.hole.0 + 2.0 * self.beside(), self.hole.1 + 2.0 * self.above())
    }

    /// How high the strip is in which what comes next looks in.
    pub fn peek(&self) -> f32 {
        self.page.1 * PEEK
    }

    /// The ring with those strips: beyond it nothing is seen.
    pub fn sight(&self) -> Place {
        let all = self.bounds();
        Place { y: all.y - self.peek(), h: all.h + 2.0 * self.peek(), ..all }
    }

    /// What is to be seen of something in the ring: not what is past its ends, and of what is parted (`Spot`) one part above the
    /// picture shown and one below.
    pub fn seen(&self, p: Place, parted: bool) -> impl Iterator<Item = Place> + use<> {
        let (all, hole) = (self.sight(), self.hole());
        let (from, to) = (all.y, all.y + all.h);
        let parts = if parted { [(p.y, from, hole.y), (p.y + hole.h, hole.y + hole.h, to)] } else { [(p.y, from, to), (0.0, 0.0, 0.0)] };
        parts.into_iter().filter_map(move |(y, from, to)| {
            let (y, end) = (y.max(from), (y + p.h).min(to));
            (end - y > 0.5).then_some(Place { y, h: end - y, ..p })
        })
    }

    /// `ABOVE`, `LEFT`, `RIGHT`, `BELOW`: the sides are as high as all of it.
    fn bands(&self) -> [Place; 4] {
        let (all, hole, side, high) = (self.bounds(), self.hole(), self.beside(), self.above());
        [Place { y: all.y, h: high, ..hole }, Place { w: side, ..all }, Place { x: hole.x + hole.w, w: side, ..all }, Place { y: hole.y + hole.h, h: high, ..hole }]
    }
}

const ABOVE: usize = 0;
const LEFT: usize = 1;
const RIGHT: usize = 2;
const BELOW: usize = 3;

/// The pictures around the one shown, in three strips that only move up and down: one at each side of it, and one of even rows that
/// goes on above it where it ends below it. At rest whole rows are above it and the next ones below it; on the way a row is partly
/// here, partly there: nothing is ever behind the picture. A few that all find room stand still.
#[derive(Default)]
pub struct Ring {
    /// For each picture its strip, and its place there: of the strip's width. (Of a few: its band, and its place in that, 0..1.)
    places: Vec<(usize, Place)>,
    /// How long the strips at the sides are, of their width.
    long: [f32; 2],
    /// How many rows it can be moved on.
    steps: usize,
    /// It is filled all around.
    full: bool,
}

/// Where a picture of the ring is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    /// One it cannot leave for another but around the picture.
    pub band: usize,
    pub place: Place,
    /// It is on its way past the picture: the rest of it is as much farther down as that is high.
    pub parted: bool,
}

impl Ring {
    /// Of all these pictures. `sides`: kept from one time to the next, as `Rows` says.
    pub fn new(all: &mut Rows, sides: &mut [Rows; 2], page: Frame) -> Ring {
        let (bounds, hole, high, line) = (page.bounds(), page.hole(), page.above(), page.row());
        let area = (bounds.w * bounds.h - hole.w * hole.h) / COMFORT;
        // (Each goes where the next free place is highest: those that follow each other are near each other.)
        let mut strips: [Vec<usize>; 3] = Default::default();
        let mut used = [0.0f32; 3];
        for (i, shape) in all.shapes.iter().enumerate() {
            let middle = used[0] + if used[0] >= high { hole.h } else { 0.0 };
            let ends = [middle, used[1], used[2]];
            let k = (0..3).min_by(|&a, &b| ends[a].total_cmp(&ends[b])).unwrap_or(0);
            used[k] += if k == 0 { line * line * shape / hole.w } else { area / page.beside() };
            strips[k].push(i);
        }
        let shapes = |strip: &[usize]| strip.iter().map(|&i| all.shapes[i]).collect::<Vec<_>>();
        let middle = shapes(&strips[0]);
        let line = line / hole.w;
        let rows = even_rows(&middle, 1.0 / line);
        if rows.len() <= 2 * LINES {
            return Ring::of_a_few(all, page, area);
        }
        let mut ring = Ring { places: vec![Default::default(); all.shapes.len()], long: [0.0; 2], steps: rows.len() - 2 * LINES, full: true };
        for (row, to) in rows.iter().enumerate() {
            let from = if row == 0 { 0 } else { rows[row - 1] };
            let wide: f32 = middle[from..*to].iter().sum();
            let mut x = 0.0;
            for i in from..*to {
                let w = middle[i] / wide;
                ring.places[strips[0][i]] = (ABOVE, Place { x, y: row as f32 * line, w, h: line });
                x += w;
            }
        }
        for (k, side) in [LEFT, RIGHT].into_iter().enumerate() {
            sides[k].set(&shapes(&strips[side]));
            let w = page.beside();
            let found = wall(&mut sides[k], (0, strips[side].len()), w, area, &[]);
            ring.long[k] = found.height / w;
            for (&i, p) in strips[side].iter().zip(&found.places) {
                ring.places[i] = (side, Place { x: p.x / w, y: p.y / w, w: p.w / w, h: p.h / w });
            }
        }
        ring
    }

    fn of_a_few(all: &mut Rows, page: Frame, area: f32) -> Ring {
        let mut ring = Ring { full: true, ..Default::default() };
        let bands = page.bands();
        // (Those left over when all bands are full go into the last one too.)
        for (k, b) in bands.iter().enumerate() {
            let (first, left) = (ring.places.len(), all.shapes.len() - ring.places.len());
            let (mut places, full) = band(all, first, b.w, b.h, area);
            if k == BELOW && places.len() < left {
                let row: f32 = all.shapes[first..].iter().sum();
                let mut x = 0.0;
                places = all.shapes[first..].iter().map(|s| { let w = b.w * s / row; x += w; Place { x: x - w, y: 0.0, w, h: b.h } }).collect();
            }
            ring.full &= full;
            ring.places.extend(places.into_iter().map(|p| (k, Place { x: p.x / b.w, y: p.y / b.h, w: p.w / b.w, h: p.h / b.h })));
        }
        ring
    }

    pub fn full(&self) -> bool {
        self.full
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// For each picture where it is on the page, `at` rows on: many are above it or below it.
    pub fn spots(&self, frame: &Frame, at: f32) -> impl Iterator<Item = Spot> {
        let (bands, bounds, hole, row) = (frame.bands(), frame.bounds(), frame.hole(), frame.row());
        let along = [0, 1].map(|k| self.along(k, frame)).map(|a| if a > 0.0 { a * at / self.steps.max(1) as f32 } else { a * 0.5 });
        self.places.iter().map(move |&(k, p)| {
            let b = bands[k];
            if self.steps == 0 {
                return Spot { band: k, place: Place { x: b.x + p.x * b.w, y: b.y + p.y * b.h, w: p.w * b.w, h: p.h * b.h }, parted: false };
            }
            let place = Place { x: b.x + p.x * b.w, y: bounds.y + p.y * b.w, w: p.w * b.w, h: p.h * b.w };
            if k != ABOVE {
                return Spot { band: k, place: Place { y: place.y - along[k - LEFT], ..place }, parted: false };
            }
            let y = place.y - at * row;
            // (A hair past its end is not past it.)
            let (below, parted) = (y > hole.y - 0.01, y + place.h > hole.y + 0.01);
            Spot { band: if below { BELOW } else { ABOVE }, place: Place { y: if below { y + hole.h } else { y }, ..place }, parted: parted && !below }
        })
    }

    /// How far a side goes in all. (Less than 0: it is shorter than the ring is high, and stays in the middle.)
    fn along(&self, k: usize, frame: &Frame) -> f32 {
        self.long[k] * frame.beside() - frame.bounds().h
    }

    /// How many rows on picture `i` is best seen.
    pub fn best(&self, i: usize, frame: &Frame) -> usize {
        let Some(&(k, p)) = self.places.get(i).filter(|_| self.steps > 0) else { return 0 };
        let to = if k == ABOVE {
            p.y / p.h - 1.0
        } else {
            ((p.y + p.h * 0.5) * frame.beside() - frame.bounds().h * 0.5) / self.along(k - LEFT, frame).max(1.0) * self.steps as f32
        };
        (to.round().max(0.0) as usize).min(self.steps)
    }
}

/// Rows of the same height, `wide` times as wide as high: where each ends. Every row is filled: its pictures are cropped a bit, as little as can be.
fn even_rows(shapes: &[f32], wide: f32) -> Vec<usize> {
    const MOST: usize = 14;
    // (For the first so many: the least cost, and where the last row begins then.)
    let mut best = vec![(0.0f32, 0usize)];
    for to in 1..=shapes.len() {
        let mut sum = 0.0;
        let row = (to.saturating_sub(MOST)..to).rev().map(|from| {
            sum += shapes[from];
            (best[from].0 + (sum / wide).ln().powi(2), from)
        });
        let least = row.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or_default();
        best.push(least);
    }
    let mut ends = Vec::new();
    let mut to = shapes.len();
    while to > 0 {
        ends.push(to);
        to = best[to].1;
    }
    ends.reverse();
    ends
}

/// The first of these pictures (from `first` on) in a band of this size, each of about this area, filling it: a bit too high or too low (they
/// are shown cropped a bit then). Or, if these are all and too few, as they are, in its middle (false).
fn band(rows: &mut Rows, first: usize, w: f32, h: f32, area: f32) -> (Vec<Place>, bool) {
    let count = rows.shapes.len() - first;
    if count == 0 {
        return (Vec::new(), false);
    }
    let usual = w * h / area;
    let mut best: Option<(f32, Wall)> = None;
    for k in 1..=count.min((usual * 1.7).ceil() as usize) {
        let share = w * h / k as f32;
        for more in [1.0, 1.25, 0.8] {
            let all = wall(rows, (first, first + k), w, share * more, &[]);
            let empty = 1.0 - all.places.iter().map(|p| p.w * p.h).sum::<f32>() / (w * all.height);
            let off = (all.height / h).ln().abs();
            let odd = all.places.iter().map(|p| (p.w * p.h / area).ln().abs()).fold(0.0, f32::max); // (the oddest in size)
            let cost = 4.0 * off + odd + if empty > 0.01 || off > 0.35 { 100.0 } else { 0.0 };
            if best.as_ref().is_none_or(|(least, _)| cost < *least) {
                best = Some((cost, all));
            }
        }
    }
    let Some((cost, mut all)) = best else { return (Vec::new(), false) };
    if cost < 100.0 {
        let k = h / all.height;
        all.places.iter_mut().for_each(|p| (p.y, p.h) = (p.y * k, p.h * k));
        return (all.places, true);
    }
    let mut all = wall(rows, (first, first + count.min(usual.ceil() as usize)), w, area, &[]);
    let k = (h / all.height).min(1.0);
    let wide = all.places.iter().map(|p| p.x + p.w).fold(0.0, f32::max) - all.places.iter().map(|p| p.x).fold(w, f32::min);
    let (x, y) = (all.places.iter().map(|p| p.x).fold(w, f32::min), (h - all.height * k) * 0.5);
    all.places.iter_mut().for_each(|p| *p = Place { x: (p.x - x) * k + (w - wide * k) * 0.5, y: p.y * k + y, w: p.w * k, h: p.h * k });
    (all.places, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Photos, portraits, squares and a few long ones, as folders have them.
    fn shapes(count: usize) -> Vec<f32> {
        let some = [1.5, 0.67, 0.75, 1.78, 1.0, 0.56, 1.33, 0.8, 1.5, 1.5, 0.7, 2.4, 0.67, 0.45, 1.25];
        (0..count).map(|i| some[(i * 7 + i / 15 * 4) % some.len()]).collect()
    }

    fn check(shapes: &[f32], width: f32, wall: &Wall) {
        assert_eq!(wall.places.len(), shapes.len());
        for (i, (p, s)) in wall.places.iter().zip(shapes).enumerate() {
            assert!((p.w / p.h / s - 1.0).abs() < 0.01, "{p:?} has not the shape {s}");
            assert!(p.x > -0.1 && p.y > -0.1 && p.x + p.w < width + 0.1, "{p:?} is outside {width}");
            for q in &wall.places[..i] {
                let apart = (p.x - q.x - q.w).max(q.x - p.x - p.w).max(p.y - q.y - q.h).max(q.y - p.y - p.h);
                assert!(apart > -0.1, "{p:?} is over {q:?}");
            }
        }
    }

    #[test]
    fn pictures_keep_their_shape_and_are_close_together() {
        for count in [1, 2, 3, 7, 20, 90] {
            for (w, h) in [(560.0, 240.0), (560.0, 320.0), (560.0, 800.0), (2560.0, 1300.0), (180.0, 700.0)] {
                let shapes = shapes(count);
                let wall = lay(&mut Rows::of(&shapes), (w, h), (&[], (0.0, 0.0)));
                check(&shapes, w, &wall);
                let covered: f32 = wall.places.iter().map(|p| p.w * p.h).sum();
                eprintln!("{count:3} on {w} x {h}: {:.0}% covered", 100.0 * covered / (w * wall.height));
                if count >= 20 && wall.height > h {
                    assert!(covered / (w * wall.height) > 0.93, "{count} on {w} x {h}: {covered} of {}", w * wall.height);
                }
            }
        }
    }

    #[test]
    fn every_row_begins_and_ends_at_the_same_place() {
        let wall = lay(&mut Rows::of(&shapes(90)), (1372.0, 300.0), (&[], (0.0, 0.0)));
        let ends = wall.rows.iter().skip(1).copied().chain([90]);
        let sides: Vec<(f32, f32)> = wall.rows.iter().zip(ends).map(|(&from, to)| {
            let row = &wall.places[from..to];
            (row[0].x, row.iter().map(|p| p.x + p.w).fold(0.0, f32::max))
        }).collect();
        assert!(sides.len() > 3 && sides.iter().all(|s| s.0 == 0.0), "{sides:?}");
        // (The last one ends where its pictures do.)
        assert!(sides[..sides.len() - 1].iter().all(|s| (s.1 - 1372.0).abs() < 0.1), "{sides:?}");
    }

    fn ring(shapes: &[f32], frame: Frame) -> Ring {
        Ring::new(&mut Rows::of(shapes), &mut Default::default(), frame)
    }

    fn overlap(p: &Place, q: &Place) -> bool {
        (p.x - q.x - q.w).max(q.x - p.x - p.w).max(p.y - q.y - q.h).max(q.y - p.y - p.h) < -0.1
    }

    #[test]
    fn a_ring_fills_its_even_sides_and_only_those() {
        for page in [(1188.0, 940.0), (1700.0, 1340.0), (820.0, 900.0)] {
            for count in [60, 200, 215] {
                let shapes = shapes(count);
                let frame = Frame::new(page, 14.0);
                let ring = ring(&shapes, frame);
                assert!(ring.full && ring.steps > 2, "{page:?}, {count}: {} steps", ring.steps);
                for size in [(900.0, 900.0), (2000.0, 1000.0), (500.0, 1000.0)] {
                    let k = frame.zoom(size, 14.0);
                    let frame = frame.around(((size.0 * k) as f32 + 28.0, (size.1 * k) as f32 + 28.0));
                    let (all, hole) = (frame.bounds(), frame.hole());
                    let tall = frame.sight().h;
                    assert!(all.w < page.0 - 27.9 && tall < page.1 + 0.1 && (all.w > page.0 - 28.1 || tall > page.1 - 0.1), "{all:?} is as large as there is room");
                    // (Also on the way from one row to the next.)
                    for at in [0.0, 0.3, 1.0, 1.5, ring.steps as f32 - 1.0, ring.steps as f32] {
                        let seen: Vec<Place> = ring.spots(&frame, at).flat_map(|s| frame.seen(s.place, s.parted)).collect();
                        assert!((12..=80).contains(&seen.len()), "{page:?} {size:?}: {} pictures", seen.len());
                        let covered = seen.iter().map(|p| p.w * ((p.y + p.h).min(all.y + all.h) - p.y.max(all.y)).max(0.0)).sum::<f32>() / (all.w * all.h - hole.w * hole.h);
                        // (At its end a side has the rest of the pictures, not always a whole row.)
                        assert!(covered < 1.01 && covered > if at < ring.steps as f32 - 1.0 && count > 60 { 0.98 } else { 0.85 }, "{page:?} {count} {size:?} at {at}: {covered} of it is filled");
                        for (i, p) in seen.iter().enumerate() {
                            assert!(!overlap(p, &hole) && !seen[..i].iter().any(|q| overlap(p, q)), "{p:?} is over another, or in {hole:?}");
                        }
                    }
                }
                let off = ring.spots(&frame, 0.0).zip(&shapes).map(|(s, shape)| (s.place.w / s.place.h / shape).ln().abs());
                let worst = off.fold(0.0, f32::max);
                assert!(worst < 0.5, "{page:?} {count}: {worst} is cropped much");
            }
        }
    }

    #[test]
    fn in_a_ring_pictures_only_go_straight_up_and_rows_rest_whole() {
        let frame = Frame::new((1700.0, 1340.0), 14.0);
        let (ring, hole) = (ring(&shapes(200), frame), frame.hole());
        let mut was: Vec<Spot> = ring.spots(&frame, 0.0).collect();
        for step in 1..=ring.steps * 10 {
            let now: Vec<Spot> = ring.spots(&frame, step as f32 * 0.1).collect();
            for (a, b) in was.iter().zip(&now) {
                let up = a.place.y - b.place.y - if a.band == BELOW && b.band == ABOVE { hole.h } else { 0.0 };
                assert!(a.place.x == b.place.x && up > 0.0 && up < 0.2 * frame.row(), "from {a:?} to {b:?}");
            }
            if step % 10 == 0 {
                assert!(now.iter().all(|s| !s.parted), "at {step}");
                let whole = now.iter().filter(|s| (s.place.y + s.place.h - hole.y).abs() < 0.1 || (s.place.y - hole.y - hole.h).abs() < 0.1).count();
                assert!(whole >= 4, "a row ends above the picture shown and one begins below it");
            }
            was = now;
        }
    }

    #[test]
    fn a_ring_of_a_few_stands_still_and_every_picture_of_many_can_be_reached() {
        let frame = Frame::new((1188.0, 940.0), 14.0);
        for count in [1, 2, 5, 9, 16, 22, 30, 70, 200] {
            let ring = ring(&shapes(count), frame);
            assert_eq!(ring.places.len(), count);
            assert!(count > 16 || ring.steps == 0, "of {count}");
            assert!(count < 70 || ring.steps > 0 && ring.full, "of {count}");
            for i in 0..count {
                let spot = ring.spots(&frame, ring.best(i, &frame) as f32).nth(i).unwrap();
                assert!(spot.place.w > 30.0 && spot.place.h > 30.0, "{i} of {count}: {spot:?}");
                let seen: f32 = frame.seen(spot.place, spot.parted).map(|p| p.h).sum();
                assert!(seen > 0.6 * spot.place.h, "{i} of {count}: {seen} of {spot:?}");
                // (Of many, each is whole in the ring, where nothing fades, at one of the places it comes to rest at.)
                let all = frame.bounds();
                let whole = |at: usize| {
                    let p = ring.spots(&frame, at as f32).nth(i).unwrap().place;
                    p.y > all.y - 1.0 && p.y + p.h < all.y + all.h + 1.0
                };
                assert!((0..=ring.steps).any(whole), "{i} of {count} is never seen whole");
            }
        }
    }

    #[test]
    fn pictures_next_to_each_other_in_the_list_are_near_each_other_in_the_ring() {
        let frame = Frame::new((1700.0, 1340.0), 14.0);
        let ring = ring(&shapes(400), frame);
        let far = (1..400).map(|i| ring.best(i, &frame).abs_diff(ring.best(i - 1, &frame))).max().unwrap();
        assert!(far <= 6, "{far} rows apart, of {}", ring.steps);
    }

    #[test]
    fn they_are_about_equally_large() {
        let wall = lay(&mut Rows::of(&shapes(90)), (560.0, 300.0), (&[], (0.0, 0.0)));
        let mut areas: Vec<f32> = wall.places.iter().map(|p| p.w * p.h).collect();
        areas.sort_by(f32::total_cmp);
        assert!(areas[85] / areas[4] < 4.0, "{areas:?}");
        let middle = areas[45].sqrt();
        assert!((middle / LEAST - 1.0).abs() < 0.2, "{middle}");
    }

    #[test]
    fn a_few_fill_the_room_there_is_and_many_scroll() {
        let few = lay(&mut Rows::of(&shapes(8)), (900.0, 700.0), (&[], (0.0, 0.0)));
        assert!(few.places.iter().all(|p| p.y + p.h <= 700.1));
        let covered = few.places.iter().map(|p| p.w * p.h).sum::<f32>() / (900.0 * 700.0);
        assert!(covered > 0.7, "{covered}");
        assert!(lay(&mut Rows::of(&shapes(200)), (900.0, 700.0), (&[], (0.0, 0.0))).height > 1500.0);
    }

    #[test]
    fn one_more_or_one_less_moves_only_what_is_near() {
        let mut all = shapes(120);
        let before = lay(&mut Rows::of(&all), (560.0, 300.0), (&[], (0.0, 0.0)));
        all.push(0.6);
        let after = lay(&mut Rows::of(&all), (560.0, 300.0), (&before.rows, before.made));
        assert_eq!(before.places[..100], after.places[..100], "a picture at the end");
        all.remove(60);
        let rows: Vec<usize> = after.rows.iter().map(|r| if *r > 60 { r - 1 } else { *r }).collect();
        let less = lay(&mut Rows::of(&all), (560.0, 300.0), (&rows, after.made));
        assert_eq!(after.places[..50], less.places[..50]);
        let same = (62..121).filter(|&i| after.places[i].x == less.places[i - 1].x).count();
        assert!(same > 50, "{same} of 59 after it are where they were in their rows");
    }

    #[test]
    fn a_few_stay_about_where_they_are_when_one_goes() {
        let mut all = shapes(24);
        let before = lay(&mut Rows::of(&all), (1372.0, 460.0), (&[], (0.0, 0.0)));
        all.pop();
        let after = lay(&mut Rows::of(&all), (1372.0, 460.0), (&before.rows, before.made));
        assert_eq!(after.made, before.made);
        // (Not those it was piled up with: they share its room.)
        for (p, q) in before.places.iter().zip(&after.places).take(21) {
            assert!((p.x - q.x).abs().max((p.y - q.y).abs()) < 40.0, "{p:?} went to {q:?}");
        }
    }

    #[test]
    fn rows_kept_from_other_pictures_change_nothing() {
        let (size, none) = ((900.0, 700.0), (&[][..], (0.0, 0.0)));
        let mut kept = Rows::default();
        let mut all = shapes(90);
        for change in 0..5 {
            match change {
                1 => all.truncate(40),
                2 => all.extend(shapes(70)),
                3 => all[30] = 3.1,
                4 => _ = all.remove(0),
                _ => {}
            }
            kept.set(&all);
            assert_eq!(lay(&mut kept, size, none).places, lay(&mut Rows::of(&all), size, none).places, "change {change}");
        }
    }

    /// A window being resized asks for this in every frame.
    #[test]
    fn thousands_are_placed_in_a_moment() {
        let mut rows = Rows::of(&shapes(3000));
        // (The best of some: a busy machine makes any one of them slow.)
        let took = (0..5).map(|i| {
            let started = std::time::Instant::now();
            assert_eq!(lay(&mut rows, (1400.0 + i as f32, 900.0), (&[], (0.0, 0.0))).places.len(), 3000);
            started.elapsed()
        }).min().unwrap();
        eprintln!("3000 pictures: {took:?}");
        assert!(took.as_millis() < 50, "{took:?}");
    }
}
