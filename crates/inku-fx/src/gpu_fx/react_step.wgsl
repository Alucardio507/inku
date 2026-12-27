// Turing patterns, 2 of 3: one step of the Gray-Scott reaction, u + 2v -> 3v, both spreading, v
// slower. f0 = (feed, kill, the picture's pull on them, _), f1 = the spreading's stretch (xx, yy, xy): v's one
// way and u's the other, which lines the stripes up.
fn cell(x: i32, y: i32) -> vec2<f32> {
    let w = i32(op.f[5].x);
    let h = i32(op.f[5].y);
    let i = u32(clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1)) * 4u;
    return vec2<f32>(bitcast<f32>(mips[i]), bitcast<f32>(mips[i + 1u]));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let w = u32(op.f[5].x);
    let x = i32(i % w);
    let y = i32(i / w);
    let s = cell(x, y);
    let l = cell(x - 1, y);
    let r = cell(x + 1, y);
    let t = cell(x, y - 1);
    let b = cell(x, y + 1);
    let corners = cell(x - 1, y - 1) + cell(x + 1, y + 1);
    let others = cell(x + 1, y - 1) + cell(x - 1, y + 1);
    let round = (l + r + t + b) * 0.2 + (corners + others) * 0.05 - s;
    let stretched = (op.f[1].x * (l + r - 2.0 * s) + op.f[1].y * (t + b - 2.0 * s) + op.f[1].z * (corners - others) * 0.5) * 0.3;
    let dark = bitcast<f32>(mips[i * 4u + 2u]);
    let feed = op.f[0].x;
    let kill = op.f[0].y + (0.5 - dark) * op.f[0].z;
    let eat = s.x * s.y * s.y;
    let u = s.x + round.x - stretched.x * 0.35 - eat + feed * (1.0 - s.x);
    let v = s.y + 0.5 * (round.y + stretched.y * 0.7) + eat - (feed + kill) * s.y;
    dst[i * 4u] = bitcast<u32>(clamp(u, 0.0, 1.0));
    dst[i * 4u + 1u] = bitcast<u32>(clamp(v, 0.0, 1.0));
    dst[i * 4u + 2u] = mips[i * 4u + 2u];
    dst[i * 4u + 3u] = 0u;
}
