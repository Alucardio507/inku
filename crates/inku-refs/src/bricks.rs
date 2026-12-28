//! Where each picture of the wall goes: whole, in its own shape, all about equally large and as large as there
//! is room for, touching each other in rows as wide as the wall, in which wide pictures are stacked beside tall ones.
//! Under the picture shown (`lay`), or some of them around it (`Ring`).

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

/// The best way found to line up a row's first pictures in piles of 1 to `STACK`, at a nominal height.
#[derive(Clone, Copy)]
struct Line {
    /// Of ln(area / wanted area), over the pictures: the sum of the squares, and the sum.
    squares: f32,
    sum: f32,
    /// The row is `per_height * height` wide.
    per_height: f32,
    /// Pictures in its last pile.
    pile: usize,
}

const NOTHING: Line = Line { squares: 0.0, sum: 0.0, per_height: 0.0, pile: 0 };

/// A pile's width / height, from its pictures' shapes: their heights add up.
fn pile(shapes: &[f32]) -> f32 {
    1.0 / shapes.iter().map(|s| 1.0 / s).sum::<f32>()
}

/// (`logs`: ln of the shapes.) `lines[k]`: the first `k` pictures of `shapes` in a row `height` high; as many as could share `width`.
fn lines(shapes: &[f32], logs: &[f32], height: f32, area: f32, width: f32, lines: &mut Vec<Line>) {
    lines.clear();
    lines.push(NOTHING);
    for k in 1..=shapes.len() {
        let best = (1..=STACK.min(k)).map(|n| {
            let before = lines[k - n];
            let of = &shapes[k - n..k];
            let shape = pile(of);
            let square = 2.0 * (shape * height).ln() - area.ln();
            let off = logs[k - n..k].iter().map(|log| square - log);
            let (squares, sum) = off.fold((before.squares, before.sum), |(q, s), d| (q + d * d, s + d));
            Line { squares, sum, per_height: before.per_height + shape, pile: n }
        });
        let Some(line) = best.min_by(|a, b| a.squares.total_cmp(&b.squares)) else { return };
        lines.push(line);
        if line.per_height * height > width * 1.4 {
            return;
        }
    }
}

/// How much larger (ln of the area) pictures have to get for all of them to change their size.
const STAY_SIZE: f32 = 0.2;

/// The wall with pictures of about `area`, by the cheapest rows from the first picture to the last.
fn wall(shapes: &[f32], width: f32, area: f32, were_rows: &[usize]) -> Wall {
    /// The cheapest way to this picture: its last row.
    #[derive(Clone, Copy)]
    struct Way {
        cost: f32,
        from: usize,
        nominal: f32,
        height: f32,
    }
    let count = shapes.len();
    let logs: Vec<f32> = shapes.iter().map(|s| s.ln()).collect();
    let mut ways = vec![Way { cost: f32::INFINITY, from: 0, nominal: 0.0, height: 0.0 }; count + 1];
    ways[0].cost = 0.0;
    let mut row = Vec::new();
    for from in 0..count {
        let start = ways[from].cost - if were_rows.binary_search(&from).is_ok() { STAY } else { 0.0 };
        for nominal in HEIGHTS.map(|h| h * area.sqrt()) {
            lines(&shapes[from..], &logs[from..], nominal, area, width, &mut row);
            for (k, line) in row.iter().enumerate().skip(1) {
                let way = &mut ways[from + k];
                let mut offer = |cost: f32, height: f32| {
                    if start + cost < way.cost {
                        *way = Way { cost: start + cost, from, nominal, height };
                    }
                };
                // As wide as the wall: every area grows by the square of what the height does.
                let height = width / line.per_height;
                let more = 2.0 * (height / nominal).ln();
                offer(line.squares + 2.0 * more * line.sum + k as f32 * more * more, height);
                let filled = line.per_height * nominal / width;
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
    for (Way { from, nominal, height, .. }, to) in rows {
        lines(&shapes[from..to], &logs[from..to], nominal, area, width, &mut row);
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
            let of = &shapes[wall.places.len()..][..n];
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

/// Place pictures of these shapes (width / height), in their order, on a wall of this size. All of them are in
/// sight if they are not too many for that. `were`: `rows` and `made` of the
/// wall before this one: what was good enough stays.
pub fn lay(shapes: &[f32], (width, height): (f32, f32), (were_rows, made): (&[usize], (f32, f32))) -> Wall {
    if shapes.is_empty() || width <= 0.0 || height <= 0.0 {
        return Wall::default();
    }
    // Of the ways to have all in sight, the one that shows them largest (by the mean of ln(area): no large one
    // makes up for a small one). A wall that gets too high is made narrower.
    let count = shapes.len() as f32;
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
        let all = wall(shapes, made.0, made.1, were_rows);
        if all.height <= height {
            best = Some((worth(&all, 1.0) + STAY_SIZE, centre(all, 1.0)));
        }
    }
    let mut area = 2.5 * share;
    for _ in 0..if enough { 32 } else { 0 } {
        let mut all = wall(shapes, width, area, were_rows);
        let mut k = (height / all.height).min(1.0);
        if k < 1.0 {
            all = wall(shapes, width * k, area * k * k, were_rows);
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
    wall(shapes, width, LEAST * LEAST, were_rows)
}

/// About how many pictures are around the one shown at a time.
const COMFORT: f32 = 20.0;
/// The part of the height a square picture shown has with others around it, and how much wider the ring is at its sides
/// than high above it, at most.
const MIDDLE: f32 = 0.6;
const SIDES: f32 = 1.6;

/// The ring around the picture shown: as wide at the left as at the right, and as high above as below. It fits closely
/// around any picture; its bands only get larger or smaller for another one, all that is in them with them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    page: (f32, f32),
    /// How wide the ring may be.
    most: f32,
    /// A side's width / the picture's height, and the upper band's height / the ring's width.
    side: f32,
    top: f32,
    /// The size of the place kept clear in it.
    hole: (f32, f32),
}

impl Frame {
    /// In the middle of a page, this far from its sides.
    pub fn new(page: (f32, f32), beside: f32) -> Frame {
        let most = page.0 - 2.0 * beside;
        let high = page.1 * MIDDLE;
        let top = (page.1 - high) * 0.5;
        let wide = high.min(most * 0.5);
        let side = ((most - wide) * 0.5).min(top * SIDES);
        Frame { page, most, side: side / high, top: top / (wide + 2.0 * side), hole: (wide, high) }
    }

    /// The same around a place of this size.
    pub fn around(self, hole: (f32, f32)) -> Frame {
        Frame { hole, ..self }
    }

    /// How wide its sides are.
    pub fn beside(&self) -> f32 {
        self.side * self.hole.1
    }

    /// The most a picture of this size can be enlarged for it and the ring, with this gap between them, to be on the page.
    pub fn zoom(&self, (w, h): (f64, f64), gap: f64) -> f64 {
        let (side, top) = (self.side as f64, self.top as f64);
        let wide = |w: f64, h: f64| w + 2.0 * side * h;
        let by_width = (self.most as f64 - 2.0 * gap * wide(1.0, 1.0)) / wide(w, h);
        let by_height = (self.page.1 as f64 - 2.0 * gap * (1.0 + 2.0 * top * wide(1.0, 1.0))) / (h + 2.0 * top * wide(w, h));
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
        let wide = self.hole.0 + 2.0 * self.beside();
        self.centred(wide, self.hole.1 + 2.0 * self.top * wide)
    }

    /// Above, right, below, left.
    fn bands(&self) -> [Place; 4] {
        let (all, hole, side) = (self.bounds(), self.hole(), self.beside());
        let high = hole.y - all.y;
        [
            Place { h: high, ..all },
            Place { x: hole.x + hole.w, y: hole.y, w: side, h: hole.h },
            Place { y: hole.y + hole.h, h: high, ..all },
            Place { x: all.x, y: hole.y, w: side, h: hole.h },
        ]
    }
}

/// The pictures around the one shown, one after another: from the upper left corner clockwise, back to it. Moved along
/// by some, each goes on to where those before it were.
#[derive(Default)]
pub struct Ring {
    /// For each picture its band, and its place there (0..1).
    places: Vec<(usize, Place)>,
    /// Every band is filled.
    full: bool,
}

impl Ring {
    /// Of the first of these pictures, as many as there is room for.
    pub fn new(shapes: &[f32], page: Frame) -> Ring {
        let bands = page.bands();
        let area = bands.iter().map(|b| b.w * b.h).sum::<f32>() / COMFORT;
        let mut ring = Ring { places: Vec::new(), full: true };
        for (k, b) in bands.iter().enumerate() {
            let (places, full) = band(&shapes[ring.places.len()..], b.w, b.h, area);
            ring.full &= full;
            ring.places.extend(places.into_iter().map(|p| {
                let (x, y, w, h) = (p.x / b.w, p.y / b.h, p.w / b.w, p.h / b.h);
                // (Below it goes to the left, and at the left up.)
                (k, Place { x: if k == 2 { 1.0 - x - w } else { x }, y: if k == 3 { 1.0 - y - h } else { y }, w, h })
            }));
        }
        ring
    }

    pub fn len(&self) -> usize {
        self.places.len()
    }

    /// For each its band (0 above, then clockwise), and where it is on the page.
    pub fn places(&self, frame: &Frame) -> impl Iterator<Item = (usize, Place)> {
        let bands = frame.bands();
        self.places.iter().map(move |(k, p)| (*k, Place { x: bands[*k].x + p.x * bands[*k].w, y: bands[*k].y + p.y * bands[*k].h, w: p.w * bands[*k].w, h: p.h * bands[*k].h }))
    }

    /// Which picture is the first of the last ring: that one is full, and ends with the last picture.
    pub fn last(shapes: &[f32], page: Frame) -> usize {
        let count = Ring::new(shapes, page).len();
        if count >= shapes.len() {
            return 0;
        }
        let from = shapes.len().saturating_sub(count + count / 2);
        let ends = |from: &usize| {
            let ring = Ring::new(&shapes[*from..], page);
            (from + ring.len() == shapes.len()).then_some(ring.full)
        };
        let ends: Vec<(usize, bool)> = (from..shapes.len()).filter_map(|from| Some((from, ends(&from)?))).take(6).collect();
        ends.iter().find(|e| e.1).or(ends.first()).map_or(0, |e| e.0)
    }
}

/// The first of these pictures in a band of this size, each of about this area, filling it: a bit too high or too low (they
/// are shown cropped a bit then). Or, if these are all and too few, as they are, in its middle (false).
fn band(shapes: &[f32], w: f32, h: f32, area: f32) -> (Vec<Place>, bool) {
    if shapes.is_empty() {
        return (Vec::new(), false);
    }
    let usual = w * h / area;
    let mut best: Option<(f32, Wall)> = None;
    for k in 1..=shapes.len().min((usual * 1.7).ceil() as usize) {
        let share = w * h / k as f32;
        for more in [1.0, 1.25, 0.8] {
            let all = wall(&shapes[..k], w, share * more, &[]);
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
    let shapes = &shapes[..shapes.len().min(usual.ceil() as usize)];
    let mut all = wall(shapes, w, area, &[]);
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
                let wall = lay(&shapes, (w, h), (&[], (0.0, 0.0)));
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
        let wall = lay(&shapes(90), (1372.0, 300.0), (&[], (0.0, 0.0)));
        let ends = wall.rows.iter().skip(1).copied().chain([90]);
        let sides: Vec<(f32, f32)> = wall.rows.iter().zip(ends).map(|(&from, to)| {
            let row = &wall.places[from..to];
            (row[0].x, row.iter().map(|p| p.x + p.w).fold(0.0, f32::max))
        }).collect();
        assert!(sides.len() > 3 && sides.iter().all(|s| s.0 == 0.0), "{sides:?}");
        // (The last one ends where its pictures do.)
        assert!(sides[..sides.len() - 1].iter().all(|s| (s.1 - 1372.0).abs() < 0.1), "{sides:?}");
    }

    #[test]
    fn a_ring_fills_its_even_sides_and_only_those() {
        for page in [(1188.0, 940.0), (1700.0, 1340.0), (820.0, 900.0)] {
            let shapes = shapes(200);
            let frame = Frame::new(page, 14.0);
            for from in 0..60 {
                let ring = Ring::new(&shapes[from..], frame);
                assert!(ring.full && (12..=30).contains(&ring.len()), "{page:?} from {from}: {} pictures", ring.len());
                for size in [(900.0, 900.0), (2000.0, 1000.0), (500.0, 1000.0)] {
                    let k = frame.zoom(size, 14.0);
                    let frame = frame.around(((size.0 * k) as f32 + 28.0, (size.1 * k) as f32 + 28.0));
                    let (all, hole) = (frame.bounds(), frame.hole());
                    assert!(all.w < page.0 - 27.9 && all.h < page.1 + 0.1 && (all.w > page.0 - 28.1 || all.h > page.1 - 0.1), "{all:?} is as large as there is room");
                    let places: Vec<Place> = ring.places(&frame).map(|p| p.1).collect();
                    let covered: f32 = places.iter().map(|p| p.w * p.h).sum();
                    assert!((covered / (all.w * all.h - hole.w * hole.h) - 1.0).abs() < 0.02, "no gaps");
                    for (i, p) in places.iter().enumerate() {
                        let out = p.x + p.w < hole.x + 0.1 || p.x > hole.x + hole.w - 0.1 || p.y + p.h < hole.y + 0.1 || p.y > hole.y + hole.h - 0.1;
                        assert!(out, "{p:?} is in {hole:?}");
                        for q in &places[..i] {
                            let apart = (p.x - q.x - q.w).max(q.x - p.x - p.w).max(p.y - q.y - q.h).max(q.y - p.y - p.h);
                            assert!(apart > -0.1, "{p:?} is over {q:?}");
                        }
                    }
                }
                let off = |((_, p), s): ((usize, Place), &f32)| (p.w / p.h / s).ln().abs();
                let worst = ring.places(&frame).zip(&shapes[from..]).map(off).fold(0.0, f32::max);
                assert!(worst < 0.36, "{page:?} from {from}: {worst} is cropped much");
            }
        }
    }

    #[test]
    fn a_ring_of_a_few_is_as_full_as_it_gets_and_the_last_one_ends_with_the_last() {
        let frame = Frame::new((1188.0, 940.0), 14.0);
        for count in [1, 2, 5, 9, 30, 70, 200] {
            let shapes = shapes(count);
            let from = Ring::last(&shapes, frame);
            let ring = Ring::new(&shapes[from..], frame);
            assert_eq!(from + ring.len(), count, "of {count}");
            assert!(count < 30 || ring.full, "of {count}");
            assert!(ring.places(&frame).all(|(_, p)| p.w > 40.0 && p.h > 40.0), "of {count}");
        }
    }

    #[test]
    fn they_are_about_equally_large() {
        let wall = lay(&shapes(90), (560.0, 300.0), (&[], (0.0, 0.0)));
        let mut areas: Vec<f32> = wall.places.iter().map(|p| p.w * p.h).collect();
        areas.sort_by(f32::total_cmp);
        assert!(areas[85] / areas[4] < 4.0, "{areas:?}");
        let middle = areas[45].sqrt();
        assert!((middle / LEAST - 1.0).abs() < 0.2, "{middle}");
    }

    #[test]
    fn a_few_fill_the_room_there_is_and_many_scroll() {
        let few = lay(&shapes(8), (900.0, 700.0), (&[], (0.0, 0.0)));
        assert!(few.places.iter().all(|p| p.y + p.h <= 700.1));
        let covered = few.places.iter().map(|p| p.w * p.h).sum::<f32>() / (900.0 * 700.0);
        assert!(covered > 0.7, "{covered}");
        assert!(lay(&shapes(200), (900.0, 700.0), (&[], (0.0, 0.0))).height > 1500.0);
    }

    #[test]
    fn one_more_or_one_less_moves_only_what_is_near() {
        let mut all = shapes(120);
        let before = lay(&all, (560.0, 300.0), (&[], (0.0, 0.0)));
        all.push(0.6);
        let after = lay(&all, (560.0, 300.0), (&before.rows, before.made));
        assert_eq!(before.places[..100], after.places[..100], "a picture at the end");
        all.remove(60);
        let rows: Vec<usize> = after.rows.iter().map(|r| if *r > 60 { r - 1 } else { *r }).collect();
        let less = lay(&all, (560.0, 300.0), (&rows, after.made));
        assert_eq!(after.places[..50], less.places[..50]);
        let same = (62..121).filter(|&i| after.places[i].x == less.places[i - 1].x).count();
        assert!(same > 50, "{same} of 59 after it are where they were in their rows");
    }

    #[test]
    fn a_few_stay_about_where_they_are_when_one_goes() {
        let mut all = shapes(24);
        let before = lay(&all, (1372.0, 460.0), (&[], (0.0, 0.0)));
        all.pop();
        let after = lay(&all, (1372.0, 460.0), (&before.rows, before.made));
        assert_eq!(after.made, before.made);
        // (Not those it was piled up with: they share its room.)
        for (p, q) in before.places.iter().zip(&after.places).take(21) {
            assert!((p.x - q.x).abs().max((p.y - q.y).abs()) < 40.0, "{p:?} went to {q:?}");
        }
    }

    /// A window being resized asks for this in every frame.
    #[test]
    fn thousands_are_placed_in_a_moment() {
        let shapes = shapes(3000);
        let started = std::time::Instant::now();
        let wall = lay(&shapes, (1400.0, 900.0), (&[], (0.0, 0.0)));
        assert_eq!(wall.places.len(), 3000);
        eprintln!("3000 pictures: {:?}", started.elapsed());
        assert!(started.elapsed().as_millis() < 500);
    }
}
