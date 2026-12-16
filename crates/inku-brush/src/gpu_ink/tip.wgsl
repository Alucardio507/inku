// texture::sample_tip
fn tip_texel(x: i32, y: i32) -> f32 {
    if x < 0 || y < 0 || x >= 256 || y >= 256 {
        return 0.0;
    }
    let i = u32(y * 256 + x);
    return f32((tip_image[i >> 2u] >> ((i & 3u) * 8u)) & 255u);
}

fn tip_image_at(u: f32, v: f32) -> f32 {
    let x = (u + 1.0) * 0.5 * 256.0 - 0.5;
    let y = (v + 1.0) * 0.5 * 256.0 - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let tx = x - x0;
    let ty = y - y0;
    let ix = i32(x0);
    let iy = i32(y0);
    let top = tip_texel(ix, iy) + (tip_texel(ix + 1, iy) - tip_texel(ix, iy)) * tx;
    let bottom = tip_texel(ix, iy + 1) + (tip_texel(ix + 1, iy + 1) - tip_texel(ix, iy + 1)) * tx;
    return (top + (bottom - top) * ty) * (1.0 / 255.0);
}

// tip::tip_at: the footprint at (u, v), flattened by `aspect`, then the image (`image` > 0) or
// the shape.
fn tip_shape_at(u: f32, v: f32, aspect: f32, image: f32, roundness: f32, hardness: f32) -> f32 {
    let w = v / aspect;
    if image > 0.0 {
        return tip_image_at(u, w);
    }
    return dab_coverage(u, w, roundness, hardness);
}

// texture::grain_factor
fn grain_texel(x: i32, y: i32) -> f32 {
    let i = u32(y * 256 + x);
    return f32((grain_tex[i >> 2u] >> ((i & 3u) * 8u)) & 255u);
}

fn grain_at(gx: u32, gy: u32, strength: f32, inv_scale: f32) -> f32 {
    if strength <= 0.0 {
        return 1.0;
    }
    let x = (f32(gx) + 0.5) * inv_scale - 0.5;
    let y = (f32(gy) + 0.5) * inv_scale - 0.5;
    let x0 = floor(x);
    let y0 = floor(y);
    let tx = x - x0;
    let ty = y - y0;
    let ix = ((i32(x0) % 256) + 256) % 256;
    let iy = ((i32(y0) % 256) + 256) % 256;
    let ix1 = (ix + 1) % 256;
    let iy1 = (iy + 1) % 256;
    let top = grain_texel(ix, iy) + (grain_texel(ix1, iy) - grain_texel(ix, iy)) * tx;
    let bottom = grain_texel(ix, iy1) + (grain_texel(ix1, iy1) - grain_texel(ix, iy1)) * tx;
    let g = (top + (bottom - top) * ty) * (1.0 / 255.0);
    return 1.0 - strength * (1.0 - g);
}
