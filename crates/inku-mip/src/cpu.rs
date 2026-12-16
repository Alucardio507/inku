//! The mip filters on the CPU: the exact reference of the GPU's (`crate::Pipelines`), and what
//! reduces a tile picture when there is no GPU canvas. Same kernel, same rounding: the GPU
//! canvas tests compare the two bit for bit.

/// Lanczos3 reconstruction weights for one reduced texel. The picture's border of neighbour
/// pixels supplies the complete support on every visible tile edge; clamping here only affects
/// hidden gutter texels.
pub fn lanczos_weights(dst: usize, source_side: usize, factor: usize) -> Vec<(usize, f32)> {
    let scale = factor as f32;
    let centre = (dst as f32 + 0.5) * scale - 0.5;
    let radius = 3.0 * scale;
    let first = (centre - radius).floor() as isize;
    let last = (centre + radius).ceil() as isize;
    let mut weights = Vec::with_capacity((factor * 6 + 2).min(source_side + 1));
    let mut total = 0.0f32;
    for sample in first..=last {
        let x = (sample as f32 - centre) / scale;
        if x.abs() >= 3.0 {
            continue;
        }
        let sinc = |v: f32| {
            if v.abs() < 1e-6 { 1.0 } else {
                let p = std::f32::consts::PI * v;
                p.sin() / p
            }
        };
        let weight = sinc(x) * sinc(x / 3.0);
        let source = sample.clamp(0, source_side as isize - 1) as usize;
        weights.push((source, weight));
        total += weight;
    }
    if total.abs() > 1e-6 {
        for (_, weight) in &mut weights {
            *weight /= total;
        }
    }
    weights
}

pub fn pack_premultiplied(rgba: [f32; 4]) -> u32 {
    let channel = |value: f32| value.round().clamp(0.0, 255.0) as u8;
    let a = channel(rgba[3]);
    let r = channel(rgba[0]).min(a);
    let g = channel(rgba[1]).min(a);
    let b = channel(rgba[2]).min(a);
    u32::from_ne_bytes([r, g, b, a])
}

/// Downsample premultiplied RGBA words. Smooth mode uses a separable Lanczos3 windowed-sinc
/// filter; the GPU compute path uses the same kernel by default. Nearest remains available for
/// deliberately hard pixel previews and as a diagnostic fallback.
pub fn downsample_tile(source: &[u32], side: usize, factor: usize, smooth: bool) -> Vec<u32> {
    debug_assert!(factor > 1 && side.is_multiple_of(factor));
    debug_assert_eq!(source.len(), side * side);
    let out_side = side / factor;
    let mut out = vec![0u32; out_side * out_side];
    if !smooth {
        let centre = factor / 2;
        for y in 0..out_side {
            for x in 0..out_side {
                out[y * out_side + x] = source[(y * factor + centre) * side + x * factor + centre];
            }
        }
        return out;
    }

    let weights: Vec<Vec<(usize, f32)>> = (0..out_side)
        .map(|i| lanczos_weights(i, side, factor))
        .collect();
    let mut horizontal = vec![[0.0f32; 4]; side * out_side];
    for y in 0..side {
        for x in 0..out_side {
            let mut sum = [0.0f32; 4];
            for &(sx, weight) in &weights[x] {
                let rgba = source[y * side + sx].to_ne_bytes();
                for c in 0..4 {
                    sum[c] += rgba[c] as f32 * weight;
                }
            }
            horizontal[y * out_side + x] = sum;
        }
    }
    for y in 0..out_side {
        for x in 0..out_side {
            let mut sum = [0.0f32; 4];
            for &(sy, weight) in &weights[y] {
                let rgba = horizontal[sy * out_side + x];
                for c in 0..4 {
                    sum[c] += rgba[c] * weight;
                }
            }
            out[y * out_side + x] = pack_premultiplied(sum);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanczos3_mip_preserves_constant_premultiplied_colours() {
        let colour = u32::from_ne_bytes([48, 32, 16, 128]);
        let source = vec![colour; 16 * 16];
        let reduced = downsample_tile(&source, 16, 2, true);
        assert!(reduced.iter().all(|&pixel| pixel == colour));
        assert!(reduced.iter().all(|&pixel| {
            let [r, g, b, a] = pixel.to_ne_bytes();
            r <= a && g <= a && b <= a
        }));
    }

    #[test]
    fn hard_mip_uses_the_centre_sample_without_blending() {
        let source = vec![
            u32::from_ne_bytes([1, 2, 3, 4]),
            u32::from_ne_bytes([5, 6, 7, 8]),
            u32::from_ne_bytes([9, 10, 11, 12]),
            u32::from_ne_bytes([13, 14, 15, 16]),
        ];
        let reduced = downsample_tile(&source, 2, 2, false);
        assert_eq!(reduced, vec![source[3]]);
    }
}
