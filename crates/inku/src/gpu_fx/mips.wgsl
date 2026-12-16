// Sampling the mip levels in `levels` (with `ONLY_COMMON`): bilinear in a level, linear between
// two, edge pixels repeating outward. `x`, `y` are full-size pixel coordinates.
fn level_texel(l: u32, x: i32, y: i32) -> vec4<f32> {
    let lv = levels[l];
    let xc = u32(clamp(x, 0, i32(lv.y) - 1));
    let yc = u32(clamp(y, 0, i32(lv.z) - 1));
    return bytes(mips[lv.x + yc * lv.y + xc]);
}

fn level_sample(l: u32, x: f32, y: f32) -> vec4<f32> {
    let k = f32(1u << l);
    let u = clamp((x + 0.5) / k - 0.5, -1.0e6, 1.0e6);
    let v = clamp((y + 0.5) / k - 0.5, -1.0e6, 1.0e6);
    let uf = floor(u);
    let vf = floor(v);
    let fx = u - uf;
    let fy = v - vf;
    let x0 = i32(uf);
    let y0 = i32(vf);
    let a = level_texel(l, x0, y0);
    let b = level_texel(l, x0 + 1, y0);
    let c = level_texel(l, x0, y0 + 1);
    let d = level_texel(l, x0 + 1, y0 + 1);
    let top = a + (b - a) * fx;
    let bottom = c + (d - c) * fx;
    return top + (bottom - top) * fy;
}

// `op.head.x` levels; `lod` 0 is the layer itself, 1 half its size, and so on.
fn sample_lod(x: f32, y: f32, lod: f32) -> vec4<f32> {
    let l = clamp(lod, 0.0, f32(op.head.x - 1u));
    let l0 = floor(l);
    let s0 = level_sample(u32(l0), x, y);
    let t = l - l0;
    if (t <= 0.0) {
        return s0;
    }
    return mix(s0, level_sample(u32(l0) + 1u, x, y), t);
}
