//! The brush footprint: which pixels one stamp covers and how much. Circles are computed
//! analytically (exact at any subpixel position); other shapes come from a cached supersampled
//! mask, or (turned, flattened or an image) from four samples per pixel. The shape maths itself
//! (`dab_coverage`, `tip_at`) is the one the GPU kernels mirror.

use super::program::BrushProgram;
use crate::raster::IRect;

/// Below this roundness the square's separable profile is blended towards the rounded
/// superellipse's Euclidean-distance profile. This keeps the square's corners soft without
/// introducing the diagonal creases that a radial fade over a max-norm produces.
pub(super) const SQUARE_FALLOFF_BLEND: f64 = 0.5;

/// Approximate the Euclidean distance from an interior point to a superellipse boundary.
/// The first-order signed-distance estimate `(1 - d) / |grad(d)|` is exact for circles and
/// very accurate near the outline for intermediate superellipses. Unlike `1 - d` alone, it
/// measures feather width in screen-space pixels rather than in the shape's non-Euclidean norm.
#[inline]
pub(super) fn superellipse_edge_distance(au: f64, av: f64, roundness: f64, d: f64) -> f64 {
    if d <= 1e-12 {
        return 1.0;
    }
    let p = 2.0 / roundness.clamp(1e-6, 1.0);
    // Divide by d before exponentiating; both ratios are in [0, 1], even for very square tips.
    let q = 2.0 * p - 2.0;
    let grad = ((au / d).powf(q) + (av / d).powf(q)).sqrt();
    if grad <= 1e-12 { 1.0 } else { ((1.0 - d) / grad).clamp(0.0, 1.0) }
}

/// How much of a dab covers the point (u, v) of its footprint, where -1..=1 spans the footprint
/// both ways. Roundness 0 is a square, 1 a circle, and intermediate values are superellipses.
/// Hardness 1 is a hard edge; lower values fade over a constant *screen-space distance* from the
/// outline. The square blends from a separable per-axis fade to the superellipse distance field;
/// this avoids the star-shaped diagonal ridges that appear when a square-ish brush is feathered
/// using only its implicit superellipse radius.
pub fn dab_coverage(u: f64, v: f64, roundness: f64, hardness: f64) -> f64 {
    let (au, av) = (u.abs(), v.abs());
    let roundness = roundness.clamp(0.0, 1.0);

    // Implicit radius of the actual footprint. Use a scaled evaluation to avoid underflow for
    // roundness values close to zero (large superellipse exponents).
    let d = if roundness <= 0.0 {
        au.max(av)
    } else if roundness >= 1.0 {
        au.hypot(av)
    } else {
        let p = 2.0 / roundness;
        let m = au.max(av);
        if m <= 1e-12 {
            0.0
        } else {
            m * ((au / m).powf(p) + (av / m).powf(p)).powf(1.0 / p)
        }
    };

    if d > 1.0 {
        return 0.0;
    }
    if hardness >= 1.0 {
        return 1.0;
    }

    // Width of the feather in half-brush units (1 = it starts at the centre).
    let w = 1.0 - hardness.clamp(0.0, 0.999);
    let distance = if roundness <= 0.0 {
        1.0
    } else {
        superellipse_edge_distance(au, av, roundness, d)
    };
    let rounded = soft_edge(distance / w);

    if roundness >= SQUARE_FALLOFF_BLEND {
        return rounded;
    }

    let separable = soft_edge((1.0 - au) / w) * soft_edge((1.0 - av) / w);
    if roundness <= 0.0 {
        return separable;
    }
    let t = (roundness / SQUARE_FALLOFF_BLEND).clamp(0.0, 1.0);
    let blend = t * t * (3.0 - 2.0 * t);
    separable + (rounded - separable) * blend
}

/// How much of the brush's footprint covers its point (u, v) (-1..=1 both ways, in the
/// footprint's own axes): flattened by the aspect, then the analytic shape or the tip image.
#[inline]
pub(crate) fn tip_at(st: &BrushProgram, u: f64, v: f64) -> f64 {
    let v = v / st.aspect;
    match st.shape.image() {
        Some(img) => super::texture::sample_tip(img, u as f32, v as f32) as f64,
        None => dab_coverage(u, v, st.roundness, st.hardness),
    }
}

/// Which way a turning footprint points: the stroke's heading (smoothed) for
/// `BrushDirection::Follow`, a generator for `Random`. Ink and wet paint turn the same way.
pub(super) struct Turning {
    heading: f64,
    has_heading: bool,
    rng: u64,
}

impl Turning {
    pub fn new() -> Self {
        Turning { heading: 0.0, has_heading: false, rng: random_seed() }
    }

    /// The angle the footprint has now when it follows the stroke.
    pub fn heading(&self) -> f64 {
        self.heading
    }

    /// Has the stroke moved far enough yet to have a heading?
    pub fn has_heading(&self) -> bool {
        self.has_heading
    }

    /// Turn the heading towards the way the pen just moved (smoothed, so pixel jitter does not
    /// make the footprint tremble). Moves under a pixel are ignored: they have no direction.
    pub fn follow(&mut self, dx: f64, dy: f64) {
        if dx.hypot(dy) < 1.0 {
            return;
        }
        let target = dy.atan2(dx);
        if !self.has_heading {
            self.heading = target;
            self.has_heading = true;
            return;
        }
        let mut delta = target - self.heading;
        while delta > std::f64::consts::PI { delta -= std::f64::consts::TAU; }
        while delta < -std::f64::consts::PI { delta += std::f64::consts::TAU; }
        self.heading += delta * 0.5;
    }

    /// A random angle in 0..TAU (xorshift64*: plenty for a brush, and nothing to depend on).
    pub fn random(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11; // 53 random bits
        r as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU
    }
}

/// Something different every stroke, for the random direction (not cryptographic, not seeded by
/// anything the user can see).
fn random_seed() -> u64 {
    if cfg!(test) {
        return 0x2545_F491_4F6C_DD1D; // tests: the same "random" turns every run
    }
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    let c = COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    (n ^ c).max(1)
}

/// The soft brush's profile: 0 at the edge (`t` = 0) rising to 1 (`t` >= 1). A quintic
/// "smootherstep", whose slope *and* curvature vanish at both ends, so the edge melts into the
/// background and the core has no visible rim (smoothstep's kink at the edge reads as a halo).
#[inline]
pub fn soft_edge(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// The brush is a whole-pixel square; strokes and cursor both use this.
pub fn brush_px(width: f64) -> i32 {
    (width.round() as i32).max(1)
}

/// One stamp of the brush: where, how big (pixels, not yet rounded) and the fraction of the
/// opacity setting it applies.
#[derive(Clone, Copy)]
pub(super) struct Dab {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) size: f64,
    pub(super) strength: f64,
    /// How far the footprint is turned (radians, clockwise on the canvas). 0 = upright.
    pub(super) angle: f64,
    /// This stamp's flow (0.01..=1): how much it builds up the stroke alpha (see `ink`).
    pub(super) flow: f64,
}

// ---- brush footprint --------------------------------------------------------------------------

/// Supersampling factor for cached masks. Four coverage samples per output pixel give soft edges
/// subpixel stability without requiring a high-resolution canvas buffer.
pub(super) const MASK_SCALE: i32 = 2;
/// Biggest brush (px) whose normalized supersampled coverage mask is used.
pub(super) const MASK_MAX: i32 = 1024;
/// Keep a mask at 2x the next power-of-two brush size. Pressure changes within the same size
/// bucket reuse it, while small brushes don't pay to build a full 2048² mask.
pub(super) fn mask_dim(size: i32) -> i32 {
    // `next_power_of_two` is defined for unsigned integers. Brush sizes are positive here
    // (and the cached-mask caller caps them at MASK_MAX), but keep the conversion bounded
    // so an unexpectedly large value cannot wrap back to a negative i32.
    let bucket = (size.max(32) as u32).next_power_of_two();
    bucket
        .saturating_mul(MASK_SCALE as u32)
        .min(i32::MAX as u32) as i32
}

/// Coverage samples at the centres of a normalized, supersampled mask.
#[cfg(test)]
pub(super) fn build_mask(dim: i32, roundness: f64, hardness: f64) -> Vec<u8> {
    let half = dim as f64 * 0.5;
    let mut cov = vec![0u8; dim as usize * dim as usize];
    for y in 0..dim {
        let v = (y as f64 + 0.5 - half) / half;
        for x in 0..dim {
            let u = (x as f64 + 0.5 - half) / half;
            cov[y as usize * dim as usize + x as usize] =
                (dab_coverage(u, v, roundness, hardness) * 255.0).round() as u8;
        }
    }
    cov
}

/// Bilinear mask lookup. Samples beyond the mask are transparent, which antialiases the outer
/// edge when the brush centre falls between canvas pixels.
#[cfg(test)]
pub(super) fn sample_mask(mask: &[u8], dim: i32, x: f64, y: f64) -> u8 {
    let (x0, y0) = (x.floor() as i32, y.floor() as i32);
    let (tx, ty) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let at = |x: i32, y: i32| -> f32 {
        if x < 0 || y < 0 || x >= dim || y >= dim {
            0.0
        } else {
            mask[y as usize * dim as usize + x as usize] as f32
        }
    };
    let a = at(x0, y0);
    let b = at(x0 + 1, y0);
    let c = at(x0, y0 + 1);
    let d = at(x0 + 1, y0 + 1);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    (top + (bottom - top) * ty).round().clamp(0.0, 255.0) as u8
}

/// A cached supersampled coverage mask for one unturned, non-circular shape.
#[cfg(test)]
pub(super) struct Mask {
    pub(super) dim: i32,
    pub(super) roundness: f64,
    pub(super) hardness: f64,
    pub(super) samples: Vec<u8>,
}

/// The coverage (0..=1) of one stamp over the pixels of `r` (already clipped to the canvas), row
/// by row into `out`. A circle is computed exactly from the distance to its centre, with a
/// one-pixel antialiased rim when hard, so it is right at any subpixel position and costs no
/// mask. Other shapes come from the cached mask, or (turned) from four samples per pixel.
#[cfg(test)]
pub(super) fn coverage(st: &BrushProgram, d: &Dab, size: i32, r: IRect, mask: &mut Option<Mask>, out: &mut Vec<f32>) {
    let bw = (r.x1 - r.x0).max(0) as usize;
    let bh = (r.y1 - r.y0).max(0) as usize;
    out.clear();
    out.resize(bw * bh, 0.0);
    if bw == 0 || bh == 0 {
        return;
    }
    let half = size as f64 * 0.5;

    if !st.contour_smoothing {
        // Deliberately skip the half-pixel rim, supersampled mask and subpixel sampling. One
        // centre sample per canvas pixel keeps a fully hard contour strictly binary while still
        // preserving the brush's feather when hardness is below 100%.
        let (sin, cos) = d.angle.sin_cos();
        let turned = d.angle != 0.0;
        for y in r.y0..r.y1 {
            let start = (y - r.y0) as usize * bw;
            for i in 0..bw {
                let x = r.x0 + i as i32;
                let (dx, dy) = (x as f64 + 0.5 - d.x, y as f64 + 0.5 - d.y);
                let (u, v) = if turned {
                    ((dx * cos + dy * sin) / half, (-dx * sin + dy * cos) / half)
                } else {
                    (dx / half, dy / half)
                };
                out[start + i] = tip_at(st, u, v) as f32;
            }
        }
        return;
    }

    if st.roundness >= 1.0 && st.plain_tip() {
        let hard = st.hardness >= 0.999;
        let inv = 1.0 / half;
        let soft = 1.0 / (1.0 - st.hardness.clamp(0.0, 0.999));
        for y in r.y0..r.y1 {
            let dy = y as f64 + 0.5 - d.y;
            let start = (y - r.y0) as usize * bw;
            let row = &mut out[start..start + bw];
            for (i, c) in row.iter_mut().enumerate() {
                let dx = (r.x0 + i as i32) as f64 + 0.5 - d.x;
                let dist = (dx * dx + dy * dy).sqrt();
                *c = if hard {
                    (half - dist + 0.5).clamp(0.0, 1.0) as f32
                } else {
                    soft_edge((1.0 - dist * inv) * soft) as f32
                };
            }
        }
        return;
    }

    if d.angle == 0.0 && size <= MASK_MAX && st.plain_tip() {
        // The mask is stored in normalized brush coordinates, so nearby pressure sizes reuse it.
        // Size buckets keep the one-time build proportional to the brush actually being used.
        let dim = mask_dim(size);
        let stale = mask.as_ref().is_none_or(|m| {
            m.dim != dim || m.roundness != st.roundness || m.hardness != st.hardness
        });
        if stale {
            *mask = Some(Mask {
                dim,
                roundness: st.roundness,
                hardness: st.hardness,
                samples: build_mask(dim, st.roundness, st.hardness),
            });
        }
        if let Some(m) = mask.as_ref() {
            let scale = m.dim as f64 / size as f64;
            let centre = m.dim as f64 * 0.5 - 0.5;
            for y in r.y0..r.y1 {
                let my = (y as f64 + 0.5 - d.y) * scale + centre;
                let start = (y - r.y0) as usize * bw;
                for i in 0..bw {
                    let mx = ((r.x0 + i as i32) as f64 + 0.5 - d.x) * scale + centre;
                    out[start + i] = sample_mask(&m.samples, m.dim, mx, my) as f32 * (1.0 / 255.0);
                }
            }
            return;
        }
    }

    // Turned, very large, flattened or an image: four subpixel samples per pixel.
    let (sin, cos) = d.angle.sin_cos();
    let turned = d.angle != 0.0;
    for y in r.y0..r.y1 {
        let start = (y - r.y0) as usize * bw;
        for i in 0..bw {
            let x = r.x0 + i as i32;
            let mut sum = 0.0;
            for oy in [0.25, 0.75] {
                for ox in [0.25, 0.75] {
                    let (dx, dy) = (x as f64 + ox - d.x, y as f64 + oy - d.y);
                    let (u, v) = if turned {
                        ((dx * cos + dy * sin) / half, (-dx * sin + dy * cos) / half)
                    } else {
                        (dx / half, dy / half)
                    };
                    sum += tip_at(st, u, v) * 0.25;
                }
            }
            out[start + i] = sum as f32;
        }
    }
}

/// The canvas pixels a dab can touch (clipped to a `w` x `h` canvas), or None if none.
pub(super) fn dab_rect(d: &Dab, size: i32, w: i32, h: i32) -> Option<IRect> {
    let half = size as f64 * 0.5;
    let (sin, cos) = d.angle.sin_cos();
    let (x0, y0, x1, y1) = if d.angle != 0.0 {
        let e = half * (cos.abs() + sin.abs());
        ((d.x - e).floor() as i32, (d.y - e).floor() as i32, (d.x + e).ceil() as i32, (d.y + e).ceil() as i32)
    } else {
        let (left, top) = (d.x - half, d.y - half);
        (left.floor() as i32, top.floor() as i32, (left + size as f64).ceil() as i32, (top + size as f64).ceil() as i32)
    };
    let r = IRect { x0: x0.max(0), y0: y0.max(0), x1: x1.min(w), y1: y1.min(h) };
    (r.x0 < r.x1 && r.y0 < r.y1).then_some(r)
}

pub(super) fn rect_area(r: &IRect) -> i64 {
    (r.x1 - r.x0).max(0) as i64 * (r.y1 - r.y0).max(0) as i64
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dab_shapes() {
        // the square holds its corners, the circle does not
        assert_eq!(dab_coverage(0.9, 0.9, 0.0, 1.0), 1.0);
        assert_eq!(dab_coverage(0.9, 0.9, 1.0, 1.0), 0.0);
        assert_eq!(dab_coverage(0.0, 0.0, 1.0, 1.0), 1.0);
        assert_eq!(dab_coverage(1.1, 0.0, 0.5, 1.0), 0.0);
        // a rounded square is in between
        assert_eq!(dab_coverage(0.8, 0.8, 0.5, 1.0), 1.0);
        assert_eq!(dab_coverage(0.95, 0.95, 0.5, 1.0), 0.0);
        // soft: full in the middle, fading to nothing at the edge
        let fade: Vec<f64> = [0.0, 0.25, 0.5, 0.75, 0.99].iter().map(|&u| dab_coverage(u, 0.0, 1.0, 0.0)).collect();
        assert_eq!(fade[0], 1.0);
        assert!(fade.windows(2).all(|w| w[0] > w[1]) && fade[4] < 0.01, "{fade:?}");
        // a harder brush stays full for longer
        assert_eq!(dab_coverage(0.5, 0.0, 1.0, 0.6), 1.0);
        assert!(dab_coverage(0.8, 0.0, 1.0, 0.6) < 1.0);
    }

    #[test]
    fn a_soft_square_is_a_square_not_a_star() {
        // Fully soft square: full in the middle, a smooth fade, symmetric in both axes.
        assert_eq!(dab_coverage(0.0, 0.0, 0.0, 0.0), 1.0);
        assert!((dab_coverage(0.3, 0.7, 0.0, 0.0) - dab_coverage(0.7, 0.3, 0.0, 0.0)).abs() < 1e-12);
        // The fade is the product of the two per-axis fades (this is what removes the diagonal
        // creases of a fade by `max(|u|, |v|)`).
        let f = |t: f64| soft_edge(1.0 - t);
        for &(u, v) in &[(0.2, 0.2), (0.5, 0.5), (0.6, 0.3), (0.8, 0.8)] {
            let got = dab_coverage(u, v, 0.0, 0.0);
            assert!((got - f(u) * f(v)).abs() < 1e-12, "({u}, {v}): {got}");
        }
        // No crease: crossing the diagonal, the coverage has no kink (second difference small
        // compared to the slope), where the old pyramid flipped its gradient direction.
        let (a, h) = (0.5, 0.01);
        let s = |du: f64| dab_coverage(a + du, a - du, 0.0, 0.0);
        let kink = (s(h) - 2.0 * s(0.0) + s(-h)).abs();
        assert!(kink < 0.01, "{kink}");
        // Corners stay inside the square outline, and coverage is zero just outside it.
        assert!(dab_coverage(0.95, 0.95, 0.0, 0.0) < dab_coverage(0.95, 0.0, 0.0, 0.0));
        assert_eq!(dab_coverage(1.01, 0.0, 0.0, 0.0), 0.0);
        // A nearly hard soft square still has the hard square's corners.
        assert!(dab_coverage(0.9, 0.9, 0.0, 0.95) > 0.9);
        // Every roundness is continuous: no jump between the separable and the radial fade.
        let mut prev = dab_coverage(0.6, 0.6, 0.0, 0.3);
        for i in 1..=100 {
            let r = i as f64 / 100.0;
            let c = dab_coverage(0.6, 0.6, r, 0.3);
            assert!((c - prev).abs() < 0.1, "roundness {r}: {prev} -> {c}");
            prev = c;
        }
    }

    #[test]
    fn rounded_square_soft_falloff_has_no_diagonal_star_ridges() {
        for roundness in [0.1, 0.2, 0.35, 0.49, 0.5, 0.65, 0.8, 0.95] {
            for hardness in [0.0, 0.25, 0.6] {
                let (a, h) = (0.58, 0.005);
                let along_diagonal = |offset: f64| {
                    dab_coverage(a + offset, a - offset, roundness, hardness)
                };
                let centre = along_diagonal(0.0);
                let kink = (along_diagonal(h) - 2.0 * centre + along_diagonal(-h)).abs();
                assert!(kink < 0.025, "roundness {roundness}, hardness {hardness}: {kink}");
            }
        }
    }

    #[test]
    fn dab_rect_is_clipped_to_the_canvas_and_empty_when_off_canvas() {
        let on_edge = Dab { x: 0.0, y: 0.0, size: 40.0, strength: 1.0, angle: 0.0, flow: 1.0 };
        assert_eq!(dab_rect(&on_edge, 40, 100, 100), Some(IRect { x0: 0, y0: 0, x1: 20, y1: 20 }));
        let outside = Dab { x: -100.0, ..on_edge };
        assert_eq!(dab_rect(&outside, 40, 100, 100), None);
        assert_eq!(rect_area(&IRect { x0: 2, y0: 3, x1: 12, y1: 8 }), 50);
    }

    #[test]
    fn mask_dimensions_are_bucketed_and_supersampled() {
        assert_eq!(mask_dim(1), 64);
        assert_eq!(mask_dim(24), 64);
        assert_eq!(mask_dim(32), 64);
        assert_eq!(mask_dim(33), 128);
        assert_eq!(mask_dim(64), 128);
        assert_eq!(mask_dim(1024), 2048);
        assert_eq!(mask_dim(i32::MAX), i32::MAX);
    }
}
