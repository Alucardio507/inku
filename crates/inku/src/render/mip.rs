//! The mip maths on the CPU: which zoom level a view wants and prefetches, the fade into the
//! next one close to a switch (`coarser_fade`), the Lanczos3 reduction of a tile picture, and
//! filling its border outside the canvas.

use super::*;

/// The mip factor the GPU canvas draws `tiles` visible tiles at: `wanted`, or coarser if their
/// pictures would not fit `GPU_VISIBLE_BYTES` (a softer picture instead of a missing one).
pub(crate) fn gpu_fit_mip(wanted: u8, tiles: usize) -> u8 {
    let mut factor = wanted.clamp(1, 16);
    while factor < 16 {
        let side = doc::BUF as usize / factor as usize;
        if tiles.saturating_mul(side * side * 4) <= GPU_VISIBLE_BYTES {
            break;
        }
        factor *= 2;
    }
    factor
}

/// Pick a power-of-two source reduction that leaves roughly one texture pixel per device pixel.
/// The factor is capped at 16; the 64-pixel gutters provide one output-texel safety margin plus
/// the full Lanczos3 support radius at that smallest mip level, aligned at every reduction.
pub(crate) fn texture_mip_factor(zoom: f64, dpi: f64) -> u8 {
    let device_scale = zoom * dpi;
    if !device_scale.is_finite() || device_scale >= 1.0 {
        return 1;
    }
    if device_scale <= 0.0 {
        return 16;
    }
    let exponent = (-device_scale.log2()).floor().clamp(0.0, MAX_MIP_EXP as f64) as u32;
    1u8 << exponent
}

/// The mip level the zoom is about to need, if it is close to a level boundary: the next coarser
/// level once the zoom is in the last part of its octave going out, the next finer one in the
/// first part going in. Building it ahead of time is what makes crossing the boundary free.
/// Never changes which level is *shown*: that stays `texture_mip_factor`.
pub(crate) fn prefetch_mip_factor(zoom: f64, dpi: f64) -> Option<u8> {
    let device_scale = zoom * dpi;
    if !device_scale.is_finite() || device_scale <= 0.0 || device_scale >= 1.0 {
        return None;
    }
    let octave = -device_scale.log2();
    // Beyond the coarsest level (plus the lead) there is nothing left to cross.
    if octave > MAX_MIP_EXP as f64 + 0.4 {
        return None;
    }
    let current = texture_mip_factor(zoom, dpi);
    let phase = octave - octave.floor();
    // (Going out from half way: a coarser level is a quarter of the bytes, and the fade into it,
    // `coarser_fade`, wants it whole well before the switch.)
    if phase >= 0.5 && current < 16 {
        Some(current << 1)
    } else if phase <= 0.4 && current > 1 {
        Some(current >> 1)
    } else {
        None
    }
}

/// The last part of a level's octave going out (in octaves): there the next coarser level is
/// faded in, all of it by the switch. Within the prefetch's lead (`prefetch_mip_factor`), so the
/// level is usually built by the time the fade starts.
pub(crate) const COARSER_FADE: f64 = 0.3;

/// The next coarser level and how far into its fade the view is, when it is drawn at level
/// `shown` close to the switch to that level: 0 at `COARSER_FADE` before the switch, 1 at it.
/// None elsewhere, past the coarsest level, or when `shown` is not the level the zoom picks (a
/// view drawn coarser to fit video memory).
pub(crate) fn coarser_fade(zoom: f64, dpi: f64, shown: u8) -> Option<(u8, f64)> {
    let device_scale = zoom * dpi;
    if !device_scale.is_finite() || device_scale <= 0.0 || device_scale >= 1.0 || shown >= 16 {
        return None;
    }
    // Octaves past the shown level: 0 at its start, 1 at the switch.
    let past = -device_scale.log2() - (shown.max(1) as f64).log2();
    if !(0.0..1.0).contains(&past) {
        return None;
    }
    let t = (past - (1.0 - COARSER_FADE)) / COARSER_FADE;
    (t > 0.0).then_some((shown * 2, t))
}

/// The coarser level's share of the picture at `t` into its fade (see `coarser_fade`), for a
/// fade that could only start at `from` (its pictures were not all built before): 0 there, 1
/// at the switch, eased (smoothstep) so neither end shows as a kink.
pub(crate) fn coarser_share(t: f64, from: f64) -> f32 {
    let x = ((t - from) / (1.0 - from).max(1e-6)).clamp(0.0, 1.0);
    (x * x * (3.0 - 2.0 * x)) as f32
}

/// How many tiles around the window are built ahead for panning: about `RING_LOGICAL_PX` of
/// picture, whatever the zoom (more tiles when they are small on screen), between 1 and 4.
pub(crate) fn prefetch_ring(zoom: f64, _dpi: f64) -> i32 {
    let tile_px = (doc::TILE as f64 * zoom).max(1e-6);
    ((RING_LOGICAL_PX / tile_px).ceil() as i32).clamp(1, 4)
}

/// Convert source-buffer damage to mip-texel coordinates, rounding outward so every texel
/// whose filter footprint can include a changed source pixel is updated. None means unknown/full.
pub(super) fn mip_region_bounds(damage: IRect, mip_factor: u8) -> Option<(i32, i32, i32, i32)> {
    if damage.x1 <= damage.x0 || damage.y1 <= damage.y0 {
        return None;
    }
    let factor = mip_factor.max(1) as i32;
    let side = doc::BUF / factor;
    let support = if factor > 1 { 3 * factor } else { 0 };
    let x0 = damage.x0.saturating_sub(support).div_euclid(factor).clamp(0, side);
    let y0 = damage.y0.saturating_sub(support).div_euclid(factor).clamp(0, side);
    let x1 = damage.x1.saturating_add(support).saturating_add(factor - 1).div_euclid(factor).clamp(0, side);
    let y1 = damage.y1.saturating_add(support).saturating_add(factor - 1).div_euclid(factor).clamp(0, side);
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
}

/// Prepare renderer-owned pixels from a tile's full-resolution picture (see `Job::picture`):
/// as it is at full resolution, otherwise reduced to a mip image before its bytes reach GDK.
pub(super) fn prepare_tile_pixels(picture: Vec<u32>, factor: usize, smooth: bool) -> Vec<u32> {
    if factor == 1 {
        return picture;
    }
    downsample_tile(&picture, doc::BUF as usize, factor, smooth)
}

/// Lanczos3 reconstruction weights for one reduced texel. The picture's border of neighbour
/// pixels supplies the complete support on every visible tile edge; clamping here only affects
/// hidden gutter texels.
pub(super) fn lanczos_weights(dst: usize, source_side: usize, factor: usize) -> Vec<(usize, f32)> {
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

pub(super) fn pack_premultiplied(rgba: [f32; 4]) -> u32 {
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
pub(crate) fn downsample_tile(source: &[u32], side: usize, factor: usize, smooth: bool) -> Vec<u32> {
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

/// Outside-canvas storage is transparent, but the texture repeats the nearest real edge pixel
/// so fractional sampling cannot expose a bright/dark fringe around the canvas boundary.
pub(super) fn clamp_outside(buf: &mut [u32], tx: i32, ty: i32, tw: i32, th: i32, cw: i32, ch: i32) {
    let (b, g) = (doc::BUF as usize, doc::GUTTER as usize);
    let x_lo = if tx == 0 { g } else { 0 };
    let x_hi = if tx == tw - 1 { g + (cw - tx * doc::TILE).clamp(1, doc::TILE) as usize } else { b };
    let y_lo = if ty == 0 { g } else { 0 };
    let y_hi = if ty == th - 1 { g + (ch - ty * doc::TILE).clamp(1, doc::TILE) as usize } else { b };
    for y in 0..b {
        let row = &mut buf[y * b..(y + 1) * b];
        let (first, last) = (row[x_lo], row[x_hi - 1]);
        row[..x_lo].fill(first);
        row[x_hi..].fill(last);
    }
    for y in 0..y_lo {
        buf.copy_within(y_lo * b..(y_lo + 1) * b, y * b);
    }
    for y in y_hi..b {
        buf.copy_within((y_hi - 1) * b..y_hi * b, y * b);
    }
}
