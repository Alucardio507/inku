// Fractal: an escape-time fractal painted over the layer, a band of rows per dispatch.
// head.x = the band's first row, head.w = the band's end (pixel index).
// g = (set: 0 Mandelbrot, 1 Julia, 2 burning ship, 3 tricorn; power; iterations; smoothing grid)
// f0 = (centre x, y in pixels, the plane's point there (re, im))
// f1 = (the plane's step per pixel, rotated: (a, b) for [a -b; b a])
// f2 = (Julia c (re, im), colour bands per step, colour shift)
// f3 = (opacity, colours in the loop, inside: 0 colour 1 show the layer 2 clear, blend mode)
// f4 = (only where painted)
// c[0..6] = the colour loop, c[7] = the inside colour.

// (Smooth escape count, 1 if it never escaped.)
fn escape(p: vec2<f32>) -> vec2<f32> {
    let kind = op.g.x;
    let power = op.g.y;
    var z = vec2<f32>(0.0);
    var c = p;
    if (kind == 1u) {
        z = p;
        c = op.f[2].xy;
    }
    for (var k = 0u; k < op.g.z; k++) {
        if (kind == 2u) {
            z = abs(z);
        } else if (kind == 3u) {
            z.y = -z.y;
        }
        var q = z;
        for (var e = 1u; e < power; e++) {
            q = vec2<f32>(q.x * z.x - q.y * z.y, q.x * z.y + q.y * z.x);
        }
        z = q + c;
        let m = dot(z, z);
        if (m > 65536.0) {
            let nu = f32(k) + 1.0 - log2(0.5 * log2(m)) / log2(f32(power));
            return vec2<f32>(max(nu, 0.0), 0.0);
        }
    }
    return vec2<f32>(0.0, 1.0);
}

fn scheme(t: f32) -> vec3<f32> {
    let n = u32(op.f[3].y);
    let x = fract(t) * f32(n);
    let i = u32(floor(x)) % n;
    let j = (i + 1u) % n;
    let s = x - floor(x);
    return mix(op.c[i].xyz, op.c[j].xyz, s * s * (3.0 - 2.0 * s));
}

fn blend(b: vec3<f32>, s: vec3<f32>, mode: u32) -> vec3<f32> {
    switch mode {
        case 1u: { return b * s; }
        case 2u: { return b + s - b * s; }
        case 3u: { return select(1.0 - 2.0 * (1.0 - b) * (1.0 - s), 2.0 * b * s, b < vec3<f32>(0.5)); }
        case 4u: { return min(b + s, vec3<f32>(1.0)); }
        case 5u: { return abs(b - s); }
        default: { return s; }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let w = op.head.y;
    let i = op.head.x * w + pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let x = f32(i % w);
    let y = f32(i / w);
    let n = op.g.w;
    let inside_mode = u32(op.f[3].z);
    var colour = vec3<f32>(0.0);   // premultiplied by the coverage
    var cover = 0.0;
    var clear = 0.0;
    for (var sy = 0u; sy < n; sy++) {
        for (var sx = 0u; sx < n; sx++) {
            let px = x + (f32(sx) + 0.5) / f32(n) - 0.5;
            let py = y + (f32(sy) + 0.5) / f32(n) - 0.5;
            let d = vec2<f32>(px - op.f[0].x, op.f[0].y - py);
            let a = op.f[1].x;
            let b = op.f[1].y;
            let e = escape(op.f[0].zw + vec2<f32>(a * d.x - b * d.y, b * d.x + a * d.y));
            if (e.y < 0.5) {
                colour += scheme(e.x * op.f[2].z + op.f[2].w);
                cover += 1.0;
            } else if (inside_mode == 0u) {
                colour += op.c[7].xyz;
                cover += 1.0;
            } else if (inside_mode == 2u) {
                clear += 1.0;
            }
        }
    }
    let total = f32(n * n);
    let fa = cover / total;
    let fc = colour / max(cover, 1.0);

    let lp = bytes(mips[i]) / 255.0;
    let la = lp.w;
    let lc = select(vec3<f32>(0.0), lp.xyz / max(la, 1e-6), la > 0.0);
    let s = mix(fc, blend(lc, fc, u32(op.f[3].w)), la);
    let alpha = fa * op.f[3].x;
    var res: vec4<f32>;
    if (op.f[4].x > 0.5) {
        res = vec4<f32>(s * alpha * la + lp.xyz * (1.0 - alpha), la);
    } else {
        res = vec4<f32>(s * alpha + lp.xyz * (1.0 - alpha), alpha + la * (1.0 - alpha));
    }
    res *= 1.0 - clear / total * op.f[3].x;
    dst[i] = pack(res * 255.0);
}
