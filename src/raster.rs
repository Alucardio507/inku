//! Exact, gap-free raster of a square swept between two places/sizes
//!
//! The old code stamped many squares along each segment. Here the swept shape
//! (the union of linearly interpolated squares = the convex hull of the two end
//! squares) is filled directly, one horizontal span per pixel row. Every pixel is
//! written once, cost does not depend on brush size or on how fast the pen moves,
//! and the result is identical regardless of how a stroke is split into samples.

/// Half-open integer rectangle: x0..x1, y0..y1.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct IRect {
    pub x0: i32,
    pub y0: i32,
    pub x1: i32,
    pub y1: i32,
}

impl IRect {
    /// Empty rect that any `union` will overwrite.
    pub const EMPTY: IRect = IRect { x0: i32::MAX, y0: i32::MAX, x1: i32::MIN, y1: i32::MIN };

    /// The pixel footprint of a `size`-wide square centred on (cx, cy).
    /// Same snapping as the on-screen cursor.
    pub fn square(cx: f64, cy: f64, size: i32) -> Self {
        let h = size as f64 * 0.5;
        let x0 = (cx - h).round() as i32;
        let y0 = (cy - h).round() as i32;
        IRect { x0, y0, x1: x0 + size, y1: y0 + size }
    }

    pub fn union(self, o: IRect) -> IRect {
        IRect {
            x0: self.x0.min(o.x0),
            y0: self.y0.min(o.y0),
            x1: self.x1.max(o.x1),
            y1: self.y1.max(o.y1),
        }
    }
}

/// Keep `p + q*t <= 0` on t in [t0, t1]. Returns false if that is impossible.
fn clip_t(p: f64, q: f64, t0: &mut f64, t1: &mut f64) -> bool {
    if q.abs() < 1e-12 {
        return p <= 0.0;
    }
    let r = -p / q;
    if q > 0.0 {
        *t1 = t1.min(r);
    } else {
        *t0 = t0.max(r);
    }
    true
}

/// Calls `f(y, x_start, x_end_exclusive)` for every pixel row covered by the
/// hull of squares `a` and `b`. A pixel is covered when its centre is inside.
pub fn hull_rows(a: IRect, b: IRect, mut f: impl FnMut(i32, i32, i32)) {
    const EPS: f64 = 1e-9; // pixel centres exactly on a diagonal edge count as inside
    let (ax0, ax1) = (a.x0 as f64, a.x1 as f64);
    let (bx0, bx1) = (b.x0 as f64, b.x1 as f64);
    for y in a.y0.min(b.y0)..a.y1.max(b.y1) {
        let yc = y as f64 + 0.5;
        // Which interpolation parameters t make the row centre fall inside the square?
        let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
        let ok = clip_t(a.y0 as f64 - yc, (b.y0 - a.y0) as f64, &mut t0, &mut t1)
            & clip_t(yc - a.y1 as f64, -((b.y1 - a.y1) as f64), &mut t0, &mut t1);
        if !ok {
            continue;
        }
        if t0 > t1 {
            // Only float noise can get here (the swept set is connected); snap to one t.
            let m = (0.5 * (t0 + t1)).clamp(0.0, 1.0);
            t0 = m;
            t1 = m;
        }
        // Left/right edges are linear in t, so their extremes are at the interval ends.
        let lo = |t: f64| ax0 + (bx0 - ax0) * t;
        let hi = |t: f64| ax1 + (bx1 - ax1) * t;
        let xl = lo(t0).min(lo(t1));
        let xr = hi(t0).max(hi(t1));
        let c0 = (xl - 0.5 - EPS).ceil() as i32;
        let c1 = (xr - 0.5 + EPS).floor() as i32 + 1;
        if c1 > c0 {
            f(y, c0, c1);
        }
    }
}

// ---- round brushes ------------------------------------------------------------------------
//
// A hard round (or rounded-square) brush is convex, and so is everything it sweeps: the union of
// a convex shape scaled and moved linearly from one place to another is the convex hull of its
// two end shapes. So it is filled exactly like the square: the outline of each end shape is a
// polygon, the hull of both polygons is scan-converted, one span per pixel row, and only the
// pixels the new sample adds are returned. Cost depends on how far the brush moved (and on the
// number of rows), not on how often a stamp would overlap its neighbours.

/// Number of outline points by detail level. All multiples of 4, so the four extreme points of
/// the outline are exact.
const OUTLINE_DETAIL: [usize; 6] = [32, 64, 128, 256, 512, 1024];

/// The detail level whose polygon strays at most ~0.15 px from the true curve.
fn detail_for(half: f64) -> usize {
    let need = if half <= 0.15 { 4.0 } else { std::f64::consts::PI / (1.0 - 0.15 / half).clamp(-1.0, 1.0).acos().max(1e-6) };
    OUTLINE_DETAIL.iter().position(|&n| n as f64 >= need).unwrap_or(OUTLINE_DETAIL.len() - 1)
}

/// The outline of the unit shape (-1..=1 both ways): a circle at roundness 1, a rounded square
/// below (the same family `brush::tip::dab_coverage` uses: |u|^(2/roundness) + |v|^(2/roundness) = 1).
fn unit_outline(roundness: f64, n: usize) -> Vec<(f64, f64)> {
    let e = roundness.clamp(0.0, 1.0);
    let curve = |x: f64| if x.abs() < 1e-12 { 0.0 } else { x.signum() * x.abs().powf(e) };
    (0..n)
        .map(|i| {
            let (s, c) = (i as f64 * std::f64::consts::TAU / n as f64).sin_cos();
            (curve(c), curve(s))
        })
        .collect()
}

/// Appends the outline of the dab whose snapped square is `r` (centre and size as the stroke
/// and the cursor use them).
fn outline_into(unit: &[(f64, f64)], r: IRect, out: &mut Vec<(f64, f64)>) {
    let half = (r.x1 - r.x0) as f64 * 0.5;
    let (cx, cy) = (r.x0 as f64 + half, r.y0 as f64 + half);
    out.extend(unit.iter().map(|&(u, v)| (cx + half * u, cy + half * v)));
}

/// The outline of one round dab, in canvas coordinates (what the cursor draws).
pub fn round_outline(roundness: f64, r: IRect) -> Vec<(f64, f64)> {
    let half = (r.x1 - r.x0) as f64 * 0.5;
    let mut out = Vec::new();
    outline_into(&unit_outline(roundness, OUTLINE_DETAIL[detail_for(half)]), r, &mut out);
    out
}

/// `round_outline`, with as many points as it needs at `scale` device pixels per canvas pixel
/// (for drawing it on screen: zoomed out, far fewer than on the canvas).
pub fn round_outline_scaled(roundness: f64, r: IRect, scale: f64) -> Vec<(f64, f64)> {
    let half = (r.x1 - r.x0) as f64 * 0.5;
    let mut out = Vec::new();
    outline_into(&unit_outline(roundness, OUTLINE_DETAIL[detail_for(half * scale)]), r, &mut out);
    out
}

/// Convex hull (Andrew's monotone chain). `pts` is sorted in place; `out` is the hull in order.
fn convex_hull(pts: &mut Vec<(f64, f64)>, out: &mut Vec<(f64, f64)>) {
    pts.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    pts.dedup();
    out.clear();
    if pts.len() < 3 {
        out.extend_from_slice(pts);
        return;
    }
    let cross = |o: (f64, f64), a: (f64, f64), b: (f64, f64)| (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0);
    for &p in pts.iter() {
        while out.len() >= 2 && cross(out[out.len() - 2], out[out.len() - 1], p) <= 0.0 {
            out.pop();
        }
        out.push(p);
    }
    let lower = out.len() + 1;
    for &p in pts.iter().rev().skip(1) {
        while out.len() >= lower && cross(out[out.len() - 2], out[out.len() - 1], p) <= 0.0 {
            out.pop();
        }
        out.push(p);
    }
    out.pop();
}

/// Scan-converts a convex polygon: pushes (row, x_start, x_end_exclusive) for every pixel row
/// whose centre line crosses it, in increasing row order. A pixel is covered when its centre is
/// inside (the same rule `hull_rows` uses). `lo` and `hi` are scratch buffers.
fn polygon_rows(poly: &[(f64, f64)], lo: &mut Vec<f64>, hi: &mut Vec<f64>, out: &mut Vec<(i32, i32, i32)>) {
    const EPS: f64 = 1e-9;
    if poly.is_empty() {
        return;
    }
    let (mut ymin, mut ymax) = (f64::MAX, f64::MIN);
    for p in poly {
        ymin = ymin.min(p.1);
        ymax = ymax.max(p.1);
    }
    let r0 = (ymin - 0.5 - EPS).ceil() as i32;
    let r1 = (ymax - 0.5 + EPS).floor() as i32;
    if r1 < r0 {
        return;
    }
    let n = (r1 - r0 + 1) as usize;
    lo.clear();
    lo.resize(n, f64::MAX);
    hi.clear();
    hi.resize(n, f64::MIN);
    let mut put = |r: i32, x: f64| {
        if r >= r0 && r <= r1 {
            let k = (r - r0) as usize;
            lo[k] = lo[k].min(x);
            hi[k] = hi[k].max(x);
        }
    };
    for i in 0..poly.len() {
        let (mut p, mut q) = (poly[i], poly[(i + 1) % poly.len()]);
        if p.1 > q.1 {
            std::mem::swap(&mut p, &mut q);
        }
        if q.1 - p.1 < 1e-12 {
            // A horizontal edge only matters for a row whose centre line lies on it.
            let r = (p.1 - 0.5).round() as i32;
            if (r as f64 + 0.5 - p.1).abs() < EPS {
                put(r, p.0);
                put(r, q.0);
            }
            continue;
        }
        let a = (p.1 - 0.5 - EPS).ceil() as i32;
        let b = (q.1 - 0.5 + EPS).floor() as i32;
        for r in a..=b {
            let t = ((r as f64 + 0.5 - p.1) / (q.1 - p.1)).clamp(0.0, 1.0);
            put(r, p.0 + (q.0 - p.0) * t);
        }
    }
    for k in 0..n {
        if lo[k] > hi[k] {
            continue;
        }
        let c0 = (lo[k] - 0.5 - EPS).ceil() as i32;
        let c1 = (hi[k] - 0.5 + EPS).floor() as i32 + 1;
        if c1 > c0 {
            out.push((r0 + k as i32, c0, c1));
        }
    }
}

/// The fast engine for hard round brushes (see the section comment above). Holds the outline
/// templates and scratch buffers of one stroke, so a sample allocates nothing.
/// The pixels a square brush adds moving from `prev` to `cur` (the whole of `cur` when the
/// stroke starts), as `(row, x0, x1)` spans clipped to a `w` x `h` canvas, sorted by row, at most
/// two per row. The square counterpart of `RoundBrush::sweep`.
pub fn square_sweep(prev: Option<IRect>, cur: IRect, w: i32, h: i32, out: &mut Vec<(i32, i32, i32)>) {
    let mut push = |y: i32, x0: i32, x1: i32| {
        let (x0, x1) = (x0.max(0), x1.min(w));
        if y >= 0 && y < h && x0 < x1 {
            out.push((y, x0, x1));
        }
    };
    match prev {
        None => (cur.y0..cur.y1).for_each(|y| push(y, cur.x0, cur.x1)),
        Some(a) => hull_rows(a, cur, |y, x0, x1| {
            if y >= a.y0 && y < a.y1 {
                // The sweep contains `a`: skip its span, keep what lies left and right of it.
                if x0 < a.x0 {
                    push(y, x0, a.x0);
                }
                if x1 > a.x1 {
                    push(y, a.x1, x1);
                }
            } else {
                push(y, x0, x1);
            }
        }),
    }
}

pub struct RoundBrush {
    roundness: f64,
    units: [Option<Vec<(f64, f64)>>; 6],
    pts: Vec<(f64, f64)>,
    hull: Vec<(f64, f64)>,
    lo: Vec<f64>,
    hi: Vec<f64>,
    rows: Vec<(i32, i32, i32)>,
    old: Vec<(i32, i32, i32)>,
}

impl RoundBrush {
    pub fn roundness(&self) -> f64 {
        self.roundness
    }

    pub fn new(roundness: f64) -> Self {
        RoundBrush {
            roundness,
            units: Default::default(),
            pts: Vec::new(),
            hull: Vec::new(),
            lo: Vec::new(),
            hi: Vec::new(),
            rows: Vec::new(),
            old: Vec::new(),
        }
    }

    fn outline(&mut self, r: IRect, dst: &mut Vec<(f64, f64)>) {
        let k = detail_for((r.x1 - r.x0) as f64 * 0.5);
        let roundness = self.roundness;
        let unit = self.units[k].get_or_insert_with(|| unit_outline(roundness, OUTLINE_DETAIL[k]));
        outline_into(unit, r, dst);
    }

    /// Pushes onto `out` the spans (row, x0, x1) that a brush moving from the dab `prev` (None:
    /// the first dab of the stroke) to the dab `cur` newly covers, clipped to a `w` x `h`
    /// canvas, in increasing row order. Everything inside `prev` is left out: the stroke has
    /// painted it already.
    pub fn sweep(&mut self, prev: Option<IRect>, cur: IRect, w: i32, h: i32, out: &mut Vec<(i32, i32, i32)>) {
        let mut pts = std::mem::take(&mut self.pts);
        let mut hull = std::mem::take(&mut self.hull);
        let mut rows = std::mem::take(&mut self.rows);
        let mut old = std::mem::take(&mut self.old);
        pts.clear();
        rows.clear();
        old.clear();
        match prev {
            Some(p) => {
                self.outline(p, &mut pts);
                polygon_rows(&pts, &mut self.lo, &mut self.hi, &mut old);
                self.outline(cur, &mut pts);
                convex_hull(&mut pts, &mut hull);
                polygon_rows(&hull, &mut self.lo, &mut self.hi, &mut rows);
            }
            None => {
                self.outline(cur, &mut pts);
                polygon_rows(&pts, &mut self.lo, &mut self.hi, &mut rows);
            }
        }
        let mut j = 0;
        for &(y, x0, x1) in rows.iter() {
            if y < 0 || y >= h {
                continue;
            }
            while j < old.len() && old[j].0 < y {
                j += 1;
            }
            let mut push = |a: i32, b: i32| {
                let (a, b) = (a.max(0), b.min(w));
                if a < b {
                    out.push((y, a, b));
                }
            };
            if j < old.len() && old[j].0 == y {
                let (_, a0, a1) = old[j];
                push(x0, a0.min(x1)); // left of the old dab
                push(a1.max(x0), x1); // right of it
            } else {
                push(x0, x1);
            }
        }
        self.pts = pts;
        self.hull = hull;
        self.rows = rows;
        self.old = old;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cross(o: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    }

    fn hull_pts(a: IRect, b: IRect) -> Vec<(f64, f64)> {
        let mut pts: Vec<(f64, f64)> = [a, b]
            .iter()
            .flat_map(|r| {
                [(r.x0, r.y0), (r.x1, r.y0), (r.x1, r.y1), (r.x0, r.y1)]
                    .map(|(x, y)| (x as f64, y as f64))
            })
            .collect();
        pts.sort_by(|p, q| p.partial_cmp(q).unwrap());
        pts.dedup();
        let mut lo: Vec<(f64, f64)> = vec![];
        for &p in &pts {
            while lo.len() >= 2 && cross(lo[lo.len() - 2], lo[lo.len() - 1], p) <= 0.0 {
                lo.pop();
            }
            lo.push(p);
        }
        let mut up: Vec<(f64, f64)> = vec![];
        for &p in pts.iter().rev() {
            while up.len() >= 2 && cross(up[up.len() - 2], up[up.len() - 1], p) <= 0.0 {
                up.pop();
            }
            up.push(p);
        }
        lo.pop();
        up.pop();
        lo.extend(up);
        lo
    }

    /// Deterministic pseudo-random numbers; no dev-dependencies needed.
    fn rng(seed: &mut u64) -> i32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (*seed >> 33) as i32
    }

    fn covered(spans: &[(i32, i32, i32)], x: i32, y: i32) -> bool {
        spans.iter().any(|&(sy, a, b)| sy == y && x >= a && x < b)
    }

    #[test]
    fn a_round_dab_has_round_corners() {
        let mut b = RoundBrush::new(1.0);
        let mut spans = Vec::new();
        b.sweep(None, IRect::square(100.0, 100.0, 20), 200, 200, &mut spans); // (90, 90) to (110, 110)
        assert!(covered(&spans, 100, 100) && covered(&spans, 90, 100) && covered(&spans, 109, 100));
        assert!(!covered(&spans, 90, 90) && !covered(&spans, 109, 109));
        assert!(spans.windows(2).all(|w| w[0].0 <= w[1].0), "rows are in order");
    }

    #[test]
    fn a_round_sweep_has_no_gaps_and_skips_the_old_dab() {
        let mut b = RoundBrush::new(0.6);
        let (a, c) = (IRect::square(20.0, 100.0, 20), IRect::square(180.0, 100.0, 20));
        let (mut first, mut rest) = (Vec::new(), Vec::new());
        b.sweep(None, a, 300, 300, &mut first);
        b.sweep(Some(a), c, 300, 300, &mut rest);
        assert!((20..=180).all(|x| covered(&first, x, 100) || covered(&rest, x, 100)));
        assert!(covered(&first, 20, 100) && !covered(&rest, 20, 100), "the old dab is not painted twice");
        assert!(rest.windows(2).all(|w| w[0].0 <= w[1].0), "rows are in order");
    }

    #[test]
    fn a_round_sweep_is_clipped_to_the_canvas() {
        let mut b = RoundBrush::new(1.0);
        let mut spans = Vec::new();
        b.sweep(None, IRect::square(2.0, 2.0, 30), 50, 50, &mut spans);
        assert!(spans.iter().all(|&(y, x0, x1)| (0..50).contains(&y) && x0 >= 0 && x1 <= 50 && x0 < x1));
        assert!(covered(&spans, 0, 0) || covered(&spans, 5, 5));
    }

    #[test]
    fn hull_matches_exact_convex_hull() {
        let mut s = 12345u64;
        for _ in 0..3000 {
            let (sa, sb) = (1 + rng(&mut s) % 40, 1 + rng(&mut s) % 40);
            let (ax, ay) = (rng(&mut s) % 60, rng(&mut s) % 60);
            let (bx, by) = (ax + rng(&mut s) % 180 - 90, ay + rng(&mut s) % 180 - 90);
            let a = IRect { x0: ax, y0: ay, x1: ax + sa, y1: ay + sa };
            let b = IRect { x0: bx, y0: by, x1: bx + sb, y1: by + sb };
            let poly = hull_pts(a, b);
            let mut got = std::collections::HashSet::new();
            hull_rows(a, b, |y, x0, x1| {
                for x in x0..x1 {
                    got.insert((x, y));
                }
            });
            let u = a.union(b);
            for y in u.y0..u.y1 {
                for x in u.x0..u.x1 {
                    let p = (x as f64 + 0.5, y as f64 + 0.5);
                    let inside = (0..poly.len())
                        .all(|i| cross(poly[i], poly[(i + 1) % poly.len()], p) >= -1e-9);
                    assert_eq!(inside, got.contains(&(x, y)), "{a:?} -> {b:?} at {x},{y}");
                }
            }
        }
    }
}
