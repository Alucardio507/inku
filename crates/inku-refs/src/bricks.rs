//! Where each picture of the wall goes: whole, in its own shape, all about equally large and as large as there
//! is room for, touching each other in rows as wide as the wall, in which wide pictures are stacked beside tall ones.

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
