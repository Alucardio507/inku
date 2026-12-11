fn sample_mask(pos: vec2<f32>, dim: i32) -> f32 {
    let x0 = i32(floor(pos.x));
    let y0 = i32(floor(pos.y));
    let tx = pos.x - f32(x0);
    let ty = pos.y - f32(y0);
    let a = mask_at(x0, y0, dim);
    let b = mask_at(x0 + 1, y0, dim);
    let c = mask_at(x0, y0 + 1, dim);
    let d = mask_at(x0 + 1, y0 + 1, dim);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    // Match the CPU mask sampler's final R8 quantisation.
    return floor(clamp(top + (bottom - top) * ty, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
}

// The ink's tip and grain (its parameters in `p.tip`): see TIP_WGSL.
fn tip_at(u: f32, v: f32) -> f32 {
    return tip_shape_at(u, v, p.tip.x, p.tip.y, p.shape.x, p.shape.y);
}

fn grain_factor(gx: u32, gy: u32) -> f32 {
    return grain_at(gx, gy, p.tip.z, p.tip.w);
}

fn dab_coverage_at(pixel: vec2<f32>, dab: Dab) -> f32 {
    if dab.centre.w == 2.0 {
        // A sweep: exactly the pixels of its spans (row `centre.y` is the first).
        let row = i32(floor(pixel.y)) - i32(dab.centre.y);
        if row < 0 || row >= i32(dab.extra.z) {
            return 0.0;
        }
        let s = sweep_rows[u32(dab.extra.y) + u32(row)];
        let x = i32(floor(pixel.x));
        return select(0.0, 1.0, (x >= s.x && x < s.y) || (x >= s.z && x < s.w));
    }
    let half_size = dab.centre.z;
    let roundness = p.shape.x;
    let hardness = p.shape.y;
    let delta_from_centre = abs(pixel - dab.centre.xy);
    // Extent and rotation basis are computed once on the CPU per dab, not per pixel.
    let extent = dab.extra.w;
    if delta_from_centre.x > extent || delta_from_centre.y > extent {
        return 0.0;
    }

    // With contour smoothing disabled, classify a pixel by its centre only. Do this before the
    // circular half-pixel rim, cached supersampled masks or four-sample path can introduce any
    // fractional edge coverage.
    if p.flags.y == 0u {
        let cs = dab.extra.y;
        let sn = dab.extra.z;
        let delta = pixel - dab.centre.xy;
        let u = (delta.x * cs + delta.y * sn) / half_size;
        let v = (-delta.x * sn + delta.y * cs) / half_size;
        return tip_at(u, v);
    }

    if roundness >= 1.0 && p.tip.x >= 1.0 && p.tip.y == 0.0 {
        let distance = length(pixel - dab.centre.xy);
        if hardness >= 0.999 {
            return clamp(half_size - distance + 0.5, 0.0, 1.0);
        }
        let softness = 1.0 / (1.0 - clamp(hardness, 0.0, 0.999));
        return soft_edge((1.0 - distance / half_size) * softness);
    }

    // Unturned brushes up to 1,024 px use a cached, 2x supersampled R8 mask texture.
    if p.flags.x > 0u && dab.centre.w == 0.0 && half_size * 2.0 <= 1024.0 {
        let dim = i32(p.flags.x);
        let scale = f32(dim) / (half_size * 2.0);
        let edge = f32(dim) * 0.5 - 0.5;
        let uv = (pixel - dab.centre.xy) * scale + vec2<f32>(edge, edge);
        return sample_mask(uv, dim);
    }

    // Turned, very large, flattened or image brushes use four sub-pixel samples, matching the CPU
    // reference path.
    let cs = dab.extra.y;
    let sn = dab.extra.z;
    var sum = 0.0;
    for (var sy = 0u; sy < 2u; sy = sy + 1u) {
        for (var sx = 0u; sx < 2u; sx = sx + 1u) {
            // `pixel` is already at x+0.5/y+0.5; offsets of +/-0.25 yield .25/.75 samples.
            let offset = vec2<f32>(select(-0.25, 0.25, sx == 1u), select(-0.25, 0.25, sy == 1u));
            let delta = pixel + offset - dab.centre.xy;
            let u = (delta.x * cs + delta.y * sn) / half_size;
            let v = (-delta.x * sn + delta.y * cs) / half_size;
            sum = sum + tip_at(u, v) * 0.25;
        }
    }
    return sum;
}

