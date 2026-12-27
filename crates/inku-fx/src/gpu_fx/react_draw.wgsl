// Turing patterns, 3 of 3: the dish drawn on the layer.
// g.x = drawn as: 0 ink on paper, 1 the picture on paper, 2 cut out of the layer, 3 relief
// f2 = (level, softness, light x, light y), c0 ink, c1 paper.
@group(0) @binding(3) var<storage, read> dish: array<vec4<f32>>;

fn grown(x: i32, y: i32) -> f32 {
    let w = i32(op.f[5].x);
    let h = i32(op.f[5].y);
    return dish[u32(clamp(y, 0, h - 1) * w + clamp(x, 0, w - 1))].y;
}

// Cubic B-spline weights: the cells never show, however large they are.
fn cubic(t: f32) -> vec4<f32> {
    let s = 1.0 - t;
    return vec4<f32>(s * s * s, 3.0 * t * t * t - 6.0 * t * t + 4.0, 3.0 * s * s * s - 6.0 * s * s + 4.0, t * t * t) / 6.0;
}

fn level(p: vec2<f32>) -> f32 {
    let q = (p + 0.5) / op.f[5].z - 0.5;
    let f = floor(q);
    let wx = cubic(q.x - f.x);
    let wy = cubic(q.y - f.y);
    var sum = 0.0;
    for (var j = 0; j < 4; j++) {
        for (var i = 0; i < 4; i++) {
            sum += grown(i32(f.x) + i - 1, i32(f.y) + j - 1) * wx[i] * wy[j];
        }
    }
    return sum;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let p = vec2<f32>(f32(i % op.head.y), f32(i / op.head.y));
    let own = bytes(mips[i]) / 255.0;
    let v = level(p);
    let slope = vec2<f32>(level(p + vec2<f32>(1.0, 0.0)) - v, level(p + vec2<f32>(0.0, 1.0)) - v);
    let soft = op.f[2].y * 0.15 + max(length(slope), 1e-4) * 0.75;
    let m = smoothstep(op.f[2].x - soft, op.f[2].x + soft, v);
    let paper = vec4<f32>(op.c[1].xyz, 1.0);
    var out = own;
    switch op.g.x {
        case 0u: { out = mix(paper, vec4<f32>(op.c[0].xyz, 1.0), m); }
        case 1u: { out = mix(paper, own + paper * (1.0 - own.w), m); }
        case 2u: { out = own * m; }
        default: {
            let lit = clamp(dot(slope, op.f[2].zw) * op.f[5].z * 5.0, -1.0, 1.0);
            out = vec4<f32>(select(own.xyz * (1.0 + lit * 0.8), own.xyz + (own.w - own.xyz) * lit * 0.8, lit > 0.0), own.w);
        }
    }
    dst[i] = pack(out * 255.0);
}
