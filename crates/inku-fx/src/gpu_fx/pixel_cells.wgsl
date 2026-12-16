// Pixelate, first pass: a thread per cell works out its colour, the average of the pixels in it
// (in linear light, so a fine black and white pattern averages to the grey the eye sees) or the
// pixel at its centre.
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> cells: array<u32>;
@group(0) @binding(2) var<uniform> op: Op;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let k = gid.x + gid.y * nwg.x * 64u;
    let across = op.g.w;
    let total = across * u32(op.f[2].x);
    if (k >= total) { return; }
    let id = vec2<i32>(i32(k % across) + i32(op.f[1].z), i32(k / across) + i32(op.f[1].w));
    let centre = from_grid(centre_of(id));
    let w = i32(op.head.y);
    let h = i32(op.head.z);
    if (op.g.y == 1u) {
        let x = clamp(i32(floor(centre.x)), 0, w - 1);
        let y = clamp(i32(floor(centre.y)), 0, h - 1);
        cells[k] = src[u32(y * w + x)];
        return;
    }
    let reach = op.f[2].y;
    let x0 = max(i32(floor(centre.x - reach)), 0);
    let x1 = min(i32(ceil(centre.x + reach)), w - 1);
    let y0 = max(i32(floor(centre.y - reach)), 0);
    let y1 = min(i32(ceil(centre.y + reach)), h - 1);
    var sum = vec4<f32>(0.0);
    var count = 0.0;
    for (var y = y0; y <= y1; y++) {
        for (var x = x0; x <= x1; x++) {
            let c = cell_of(to_grid(vec2<f32>(f32(x) + 0.5, f32(y) + 0.5)));
            if (any(c.id != id)) {
                continue;
            }
            count += 1.0;
            let s = px_straight(src[u32(y * w + x)]);
            sum += vec4<f32>(srgb_to_lin(s.xyz) * s.w, s.w);
        }
    }
    if (count <= 0.0 || sum.w <= 0.0) {
        cells[k] = 0u;
        return;
    }
    cells[k] = px_pack(lin_to_srgb(sum.xyz / sum.w), sum.w / count);
}
