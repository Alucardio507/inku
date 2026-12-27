// Flow paint, 3 of 3: every pixel walks the flow both ways and takes the average colour it meets
// (a line integral convolution); noise met on the same walk is the bristles' mark.
// f1 = (turn cos, sin, unit px, _), f2 = (steps a side, step px, bristle depth, bristle size px)
// f3 = (richness, _, _, _)
@group(0) @binding(4) var<storage, read> field: array<vec4<f32>>;

fn tensor(p: vec2<f32>) -> vec3<f32> {
    let size = vec2<i32>(i32(op.f[5].x), i32(op.f[5].y));
    let q = (p + 0.5) / op.f[5].z - 0.5;
    let f = floor(q);
    let t = q - f;
    let a = clamp(vec2<i32>(f), vec2<i32>(0), size - 1);
    let b = clamp(vec2<i32>(f) + 1, vec2<i32>(0), size - 1);
    let top = mix(field[u32(a.y * size.x + a.x)].xyz, field[u32(a.y * size.x + b.x)].xyz, t.x);
    let bottom = mix(field[u32(b.y * size.x + a.x)].xyz, field[u32(b.y * size.x + b.x)].xyz, t.x);
    return mix(top, bottom, t.y);
}

// The flow's direction at a point, on the side of `last`.
fn heading(p: vec2<f32>, last: vec2<f32>) -> vec2<f32> {
    let t = tensor(p);
    let a = 0.5 * atan2(2.0 * t.y, t.x - t.z);
    let d = vec2<f32>(cos(a), sin(a));
    let turned = vec2<f32>(d.x * op.f[1].x - d.y * op.f[1].y, d.x * op.f[1].y + d.y * op.f[1].x);
    return select(turned, -turned, dot(turned, last) < 0.0);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = u32(op.f[5].w) * op.head.y + pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let p = vec2<f32>(f32(i % op.head.y), f32(i / op.head.y));
    let n = i32(op.f[2].x);
    let reach = op.f[2].y;
    let lod = log2(max(reach, 1.0));
    let start = heading(p, vec2<f32>(1.0, 0.0));
    var sum = sample_lod(p.x, p.y, 0.0);
    var hair = vnoise(p / op.f[2].w, 20u);
    var total = 1.0;
    for (var side = 0; side < 2; side++) {
        var d = select(start, -start, side == 1);
        var q = p;
        for (var k = 1; k <= n; k++) {
            q += d * reach;
            d = heading(q, d);
            let x = f32(k) / f32(n + 1);
            let weight = 1.0 - x * x;
            sum += sample_lod(q.x, q.y, lod) * weight;
            hair += vnoise(q / op.f[2].w, 20u) * weight;
            total += weight;
        }
    }
    var s = sum / total;
    // (Averaged noise is faint: brought back by how much was averaged.)
    let mark = clamp(hair / total * sqrt(total) * 0.7, -1.0, 1.0) * op.f[2].z;
    let grey = dot(s.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    var c = max(vec3<f32>(grey) + (s.xyz - grey) * (1.0 + op.f[3].x), vec3<f32>(0.0));
    c = select(c * (1.0 + mark), c + (vec3<f32>(s.w) - c) * mark * 0.6, mark > 0.0);
    dst[i] = pack(vec4<f32>(c, s.w));
}
