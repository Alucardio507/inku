//! Brush textures: the built-in tip images (`TipShape`) and the paper grain.
//!
//! Both are 8-bit images made here, deterministically, once per process: the GPU kernels get the
//! bytes (`gpu_ink`) and the CPU reference (tests) samples the same ones, so the two agree. The
//! sampling below is written in f32 to match the shader's arithmetic.
//!
//!   * A tip image is the footprint of an image brush, over the footprint square (-1..=1 both
//!     ways, as `tip::dab_coverage`), sampled bilinearly and transparent outside.
//!   * The grain is a tiling paper texture in canvas space: the texture stays put on the paper
//!     while the brush moves over it, so a stroke picks up the paper's tooth.

use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

/// Side of a tip image (texels).
pub const TIP_RES: usize = 256;
/// Side of the grain tile (texels).
pub const GRAIN_RES: usize = 256;

/// What the footprint is: the analytic shape set by roundness and hardness, or an image.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum TipShape {
    /// Square to circle (roundness), hard to soft (hardness).
    #[default]
    Shape,
    /// A dry, broken-edged disc with a speckled inside.
    Chalk,
    /// Separate bristle tips: stamped closely they draw the streaks of a dry brush.
    Bristles,
    /// Scattered drops of different sizes.
    Spatter,
}

impl TipShape {
    pub const IMAGES: [TipShape; 3] = [TipShape::Chalk, TipShape::Bristles, TipShape::Spatter];

    /// The image of an image tip (`TIP_RES`² bytes, row-major), None for `Shape`.
    pub fn image(self) -> Option<&'static [u8]> {
        static IMAGES: [OnceLock<Vec<u8>>; 3] = [OnceLock::new(), OnceLock::new(), OnceLock::new()];
        let (k, make): (usize, fn() -> Vec<u8>) = match self {
            TipShape::Shape => return None,
            TipShape::Chalk => (0, chalk),
            TipShape::Bristles => (1, bristles),
            TipShape::Spatter => (2, spatter),
        };
        Some(IMAGES[k].get_or_init(make).as_slice())
    }

    /// The index the GPU kernel knows the tip by (0 = `Shape`).
    pub fn index(self) -> u32 {
        match self {
            TipShape::Shape => 0,
            TipShape::Chalk => 1,
            TipShape::Bristles => 2,
            TipShape::Spatter => 3,
        }
    }
}

/// The paper grain tile (`GRAIN_RES`² bytes, row-major, tiling seamlessly).
pub fn grain() -> &'static [u8] {
    static GRAIN: OnceLock<Vec<u8>> = OnceLock::new();
    GRAIN.get_or_init(make_grain)
}

/// A tip image at footprint point (u, v) (-1..=1 both ways): 0..=1, bilinear, 0 outside.
#[inline]
pub fn sample_tip(img: &[u8], u: f32, v: f32) -> f32 {
    let r = TIP_RES as f32;
    let x = (u + 1.0) * 0.5 * r - 0.5;
    let y = (v + 1.0) * 0.5 * r - 0.5;
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = (x - x0, y - y0);
    let (x0, y0) = (x0 as i32, y0 as i32);
    let n = TIP_RES as i32;
    let at = |x: i32, y: i32| -> f32 {
        if x < 0 || y < 0 || x >= n || y >= n { 0.0 } else { img[(y * n + x) as usize] as f32 }
    };
    let top = at(x0, y0) + (at(x0 + 1, y0) - at(x0, y0)) * tx;
    let bottom = at(x0, y0 + 1) + (at(x0 + 1, y0 + 1) - at(x0, y0 + 1)) * tx;
    (top + (bottom - top) * ty) * (1.0 / 255.0)
}

/// What the grain leaves of a stamp's coverage at canvas pixel (x, y): 1 where the paper's
/// tooth stands up, down to `1 - strength` in its hollows. `inv_scale` is 1 / texel size (px).
#[cfg(test)]
#[inline]
pub fn grain_factor(x: i32, y: i32, strength: f32, inv_scale: f32) -> f32 {
    if strength <= 0.0 {
        return 1.0;
    }
    let g = sample_grain((x as f32 + 0.5) * inv_scale - 0.5, (y as f32 + 0.5) * inv_scale - 0.5);
    1.0 - strength * (1.0 - g)
}

/// The grain at texel position (x, y), bilinear, wrapping: 0..=1.
#[cfg(test)]
#[inline]
fn sample_grain(x: f32, y: f32) -> f32 {
    let g = grain();
    let (x0, y0) = (x.floor(), y.floor());
    let (tx, ty) = (x - x0, y - y0);
    let n = GRAIN_RES as i32;
    let (x0, y0) = ((x0 as i32).rem_euclid(n), (y0 as i32).rem_euclid(n));
    let (x1, y1) = ((x0 + 1) % n, (y0 + 1) % n);
    let at = |x: i32, y: i32| g[(y * n + x) as usize] as f32;
    let top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * tx;
    let bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * tx;
    (top + (bottom - top) * ty) * (1.0 / 255.0)
}

// ---- making the images ------------------------------------------------------------------------

/// A fixed pseudo-random stream (splitmix64): the same images on every run and machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A random value 0..1 for lattice point (x, y) of a `period`-wide tiling lattice.
fn lattice(x: i64, y: i64, period: i64, seed: u64) -> f64 {
    let (x, y) = (x.rem_euclid(period) as u64, y.rem_euclid(period) as u64);
    Rng(seed ^ x.wrapping_mul(0x9E37_79B9) ^ y.wrapping_mul(0x85EB_CA6B).rotate_left(17)).next()
}

/// Smooth value noise at (x, y) in lattice units, tiling every `period`.
fn value_noise(x: f64, y: f64, period: i64, seed: u64) -> f64 {
    let (xi, yi) = (x.floor(), y.floor());
    let (fx, fy) = (x - xi, y - yi);
    let s = |t: f64| t * t * (3.0 - 2.0 * t);
    let (sx, sy) = (s(fx), s(fy));
    let (xi, yi) = (xi as i64, yi as i64);
    let a = lattice(xi, yi, period, seed);
    let b = lattice(xi + 1, yi, period, seed);
    let c = lattice(xi, yi + 1, period, seed);
    let d = lattice(xi + 1, yi + 1, period, seed);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

/// Fractal value noise over a `res`-wide tile (texel coordinates), tiling, roughly 0..1.
fn fbm(x: f64, y: f64, res: usize, base_period: i64, octaves: u32, seed: u64) -> f64 {
    let (mut sum, mut weight, mut total) = (0.0, 1.0, 0.0);
    let mut period = base_period;
    for o in 0..octaves {
        let cell = res as f64 / period as f64;
        sum += weight * value_noise(x / cell, y / cell, period, seed.wrapping_add(o as u64 * 0x1234_5678_9ABC));
        total += weight;
        weight *= 0.5;
        period *= 2;
    }
    sum / total
}

/// The footprint coordinates (-1..=1) of texel (x, y) of a tip image.
fn uv(x: usize, y: usize) -> (f64, f64) {
    let r = TIP_RES as f64;
    ((x as f64 + 0.5) / r * 2.0 - 1.0, (y as f64 + 0.5) / r * 2.0 - 1.0)
}

fn to_byte(v: f64) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// A disc whose rim wanders with the angle, filled with paper-like speckle.
fn chalk() -> Vec<u8> {
    let mut img = vec![0u8; TIP_RES * TIP_RES];
    for y in 0..TIP_RES {
        for x in 0..TIP_RES {
            let (u, v) = uv(x, y);
            let r = u.hypot(v);
            // The rim: radius 0.78..0.98 following a tiling noise around the circle.
            let a = v.atan2(u) / std::f64::consts::TAU * 32.0;
            let rim = 0.78 + 0.2 * value_noise(a, 0.5, 32, 11);
            let edge = ((rim - r) / 0.06).clamp(0.0, 1.0);
            let speckle = fbm(x as f64, y as f64, TIP_RES, 16, 4, 23);
            // Speckle thresholded softly: about a third of the inside stays bare.
            let fill = ((speckle - 0.38) / 0.18).clamp(0.0, 1.0);
            img[y * TIP_RES + x] = to_byte(edge * fill);
        }
    }
    img
}

/// Soft dots, one per bristle, accumulated (max) into the image.
fn dots(img: &mut [u8], dots: &[(f64, f64, f64, f64)]) {
    for &(cx, cy, radius, strength) in dots {
        let r = TIP_RES as f64;
        let (px, py, pr) = ((cx + 1.0) * 0.5 * r, (cy + 1.0) * 0.5 * r, radius * 0.5 * r);
        let (x0, x1) = (((px - pr - 1.0).floor().max(0.0)) as usize, ((px + pr + 1.0).ceil().min(r)) as usize);
        let (y0, y1) = (((py - pr - 1.0).floor().max(0.0)) as usize, ((py + pr + 1.0).ceil().min(r)) as usize);
        for y in y0..y1 {
            for x in x0..x1 {
                let d = (x as f64 + 0.5 - px).hypot(y as f64 + 0.5 - py);
                // Hard core, half-texel antialiased rim.
                let c = (pr - d + 0.5).clamp(0.0, 1.0) * strength;
                let at = &mut img[y * TIP_RES + x];
                *at = (*at).max(to_byte(c));
            }
        }
    }
}

/// Bristle tips spread over a disc, of a few sizes and loads.
fn bristles() -> Vec<u8> {
    let mut rng = Rng(0xB415_7135);
    let mut list = Vec::new();
    while list.len() < 70 {
        let (u, v) = (rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0);
        if u.hypot(v) > 0.92 {
            continue;
        }
        list.push((u, v, 0.035 + 0.045 * rng.next(), 0.55 + 0.45 * rng.next()));
    }
    let mut img = vec![0u8; TIP_RES * TIP_RES];
    dots(&mut img, &list);
    img
}

/// Drops: many small, a few large, thicker towards the middle.
fn spatter() -> Vec<u8> {
    let mut rng = Rng(0x5BA7_7E12);
    let mut list = Vec::new();
    while list.len() < 34 {
        let (u, v) = (rng.next() * 2.0 - 1.0, rng.next() * 2.0 - 1.0);
        let d = u.hypot(v);
        // Fewer drops towards the rim.
        if d > 0.9 || rng.next() < d * 0.6 {
            continue;
        }
        let size = rng.next().powi(3); // mostly small
        list.push((u, v, 0.02 + 0.13 * size * (1.0 - 0.6 * d), 1.0));
    }
    let mut img = vec![0u8; TIP_RES * TIP_RES];
    dots(&mut img, &list);
    img
}

/// Paper: a coarse tooth of fractal noise with fine fibre on top, stretched to the full range.
fn make_grain() -> Vec<u8> {
    let n = GRAIN_RES;
    let raw: Vec<f64> = (0..n * n)
        .map(|i| {
            let (x, y) = ((i % n) as f64, (i / n) as f64);
            0.7 * fbm(x, y, n, 16, 4, 0x9A9E) + 0.3 * value_noise(x / 2.0, y / 2.0, (n / 2) as i64, 0xF1B3)
        })
        .collect();
    let (lo, hi) = raw.iter().fold((f64::MAX, f64::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    raw.iter().map(|&v| to_byte((v - lo) / (hi - lo).max(1e-9))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_textures_are_the_same_every_run() {
        // Made again from scratch, they are what the cached ones are (nothing depends on time,
        // addresses or the order things were asked for). The reference pictures pin the bytes.
        assert_eq!(chalk(), TipShape::Chalk.image().unwrap());
        assert_eq!(bristles(), TipShape::Bristles.image().unwrap());
        assert_eq!(spatter(), TipShape::Spatter.image().unwrap());
        assert_eq!(make_grain(), grain());
        assert!(TipShape::Shape.image().is_none());
    }

    #[test]
    fn tips_are_inside_their_square_and_not_empty() {
        for t in TipShape::IMAGES {
            let img = t.image().unwrap();
            let covered = img.iter().filter(|&&v| v > 0).count();
            assert!(covered > TIP_RES * TIP_RES / 50, "{t:?} is nearly empty");
            let border = (0..TIP_RES).flat_map(|i| [img[i], img[i * TIP_RES], img[(TIP_RES - 1) * TIP_RES + i], img[i * TIP_RES + TIP_RES - 1]]);
            assert!(border.into_iter().all(|v| v == 0), "{t:?} touches the edge of its square");
            assert_eq!(sample_tip(img, 1.5, 0.0), 0.0, "outside the footprint is empty");
        }
    }

    #[test]
    fn the_grain_tiles_and_spans_the_range() {
        let g = grain();
        assert_eq!(*g.iter().min().unwrap(), 0);
        assert_eq!(*g.iter().max().unwrap(), 255);
        // Wrapping: sampling one tile over is the same.
        let n = GRAIN_RES as i32;
        for (x, y) in [(3, 5), (100, 250), (255, 0)] {
            assert_eq!(grain_factor(x, y, 1.0, 1.0), grain_factor(x + n, y - n, 1.0, 1.0));
        }
        // The seam is as smooth as the inside: neighbours across it differ no more than usual.
        let step = |a: usize, b: usize| (g[a] as i32 - g[b] as i32).abs();
        let across: i32 = (0..GRAIN_RES).map(|y| step(y * GRAIN_RES + GRAIN_RES - 1, y * GRAIN_RES)).max().unwrap();
        let inside: i32 = (0..GRAIN_RES).map(|y| step(y * GRAIN_RES + 10, y * GRAIN_RES + 11)).max().unwrap();
        assert!(across <= inside * 2 + 8, "seam {across}, inside {inside}");
        assert_eq!(grain_factor(7, 7, 0.0, 1.0), 1.0, "no grain: untouched");
    }
}
