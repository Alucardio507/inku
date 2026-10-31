//! Exact, gap-free rasterisation of "a square swept from one place/size to another".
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
