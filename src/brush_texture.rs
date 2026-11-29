//! Deterministic, tileable brush-paper grain shared by the CPU fallback and the WGPU brush.
//!
//! The GPU uploads this compact R8 texture once and samples it in the dab kernel. Keeping the
//! source deterministic and document-anchored means a stroke has no per-frame shimmer and the
//! CPU fallback produces the same textured coverage when compute is unavailable.

use std::sync::OnceLock;

pub(crate) const SIZE: usize = 256;

static GRAIN: OnceLock<Box<[u8]>> = OnceLock::new();

#[inline]
fn hash_cell(x: u32, y: u32) -> f32 {
    let mut h = x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ 0xC2B2_AE3D;
    h ^= h >> 16;
    h = h.wrapping_mul(0x7FEB_352D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846C_A68B);
    h ^= h >> 16;
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

#[inline]
fn smooth(t: f32) -> f32 {
    t * t * (3.0 - 2.0 * t)
}

/// Periodic value noise on a square torus. `cells` divides SIZE exactly, so the resulting
/// texture repeats without a seam at every edge.
fn value_noise(x: usize, y: usize, cells: u32) -> f32 {
    let cell_size = SIZE as f32 / cells as f32;
    let px = x as f32 / cell_size;
    let py = y as f32 / cell_size;
    let ix = px.floor() as u32;
    let iy = py.floor() as u32;
    let tx = smooth(px - ix as f32);
    let ty = smooth(py - iy as f32);
    let x0 = ix % cells;
    let y0 = iy % cells;
    let x1 = (x0 + 1) % cells;
    let y1 = (y0 + 1) % cells;
    let a = hash_cell(x0, y0);
    let b = hash_cell(x1, y0);
    let c = hash_cell(x0, y1);
    let d = hash_cell(x1, y1);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    top + (bottom - top) * ty
}

fn build_grain() -> Box<[u8]> {
    let mut pixels = vec![0u8; SIZE * SIZE];
    for y in 0..SIZE {
        for x in 0..SIZE {
            // Broad paper tooth plus progressively finer fibre and pigment grain.
            let noise = value_noise(x, y, 4) * 0.44
                + value_noise(x, y, 16) * 0.29
                + value_noise(x, y, 64) * 0.19
                + value_noise(x, y, 256) * 0.08;
            pixels[y * SIZE + x] = (noise * 255.0 + 0.5).clamp(1.0, 254.0) as u8;
        }
    }
    pixels.into_boxed_slice()
}

/// The immutable 256×256 R8 source uploaded to the GPU once per device.
pub(crate) fn grain() -> &'static [u8] {
    GRAIN.get_or_init(build_grain)
}

/// Modulate one pixel's brush coverage by the document-anchored texture. A strength of zero is
/// exactly neutral; strength one leaves a quarter-strength impression in the darkest grain.
#[inline]
pub(crate) fn factor(x: i32, y: i32, strength: f64) -> f32 {
    if strength <= 0.0 {
        return 1.0;
    }
    let tx = x.rem_euclid(SIZE as i32) as usize;
    let ty = y.rem_euclid(SIZE as i32) as usize;
    let grain = grain()[ty * SIZE + tx] as f32 * (1.0 / 255.0);
    let textured = 0.25 + 0.75 * grain;
    (1.0 - strength.clamp(0.0, 1.0) as f32) + textured * strength.clamp(0.0, 1.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_is_tileable_and_neutral_at_zero_strength() {
        let pixels = grain();
        assert_eq!(pixels.len(), SIZE * SIZE);
        assert!(pixels.iter().all(|v| (1..=254).contains(v)));
        assert_eq!(factor(-1, -1, 0.0), 1.0);
        assert_eq!(factor(17, 29, 0.0), 1.0);
        assert_eq!(factor(-1, -1, 1.0), factor(SIZE as i32 - 1, SIZE as i32 - 1, 1.0));
        assert_eq!(factor(12, 45, 1.0), factor(12 + SIZE as i32, 45, 1.0));
    }

    #[test]
    fn texture_strength_is_bounded_and_monotonic() {
        let soft = factor(37, 91, 0.25);
        let strong = factor(37, 91, 0.75);
        assert!(soft <= 1.0 && soft >= 0.25);
        assert!(strong <= soft);
        assert!(strong >= 0.25);
    }
}
