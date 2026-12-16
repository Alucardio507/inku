struct Dt {
    a: vec4<u32>,   // width, pixel count, pattern (0 Bayer, 1 white, 2 gradient), quantiser
    b: vec4<u32>,   // Bayer side, seed, levels / colours, where the levels start in `tab`
    c: vec4<u32>,   // where the bytes start in `tab`
    f: vec4<f32>,   // strength, spread, 0 (always: see `mul`)
}
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> dt: Dt;
@group(0) @binding(3) var<storage, read> tab: array<u32>;

fn mul(a: f32, b: f32) -> f32 {
    return fma(a, b, dt.f.z);
}

fn tf(i: u32) -> f32 {
    return bitcast<f32>(tab[i]);
}

// `effects::bracket_level` over the levels in `tab`.
fn bracket(v: f32, t: f32) -> u32 {
    let base = dt.b.w;
    let n = dt.b.z;
    if (v <= tf(base)) {
        return 0u;
    }
    if (v >= tf(base + n - 1u)) {
        return n - 1u;
    }
    var hi = 1u;
    while (tf(base + hi) < v) {
        hi = hi + 1u;
    }
    let lo = hi - 1u;
    let frac = div(v - tf(base + lo), tf(base + hi) - tf(base + lo));
    return select(lo, hi, frac > t);
}

fn level_bytes(k: u32) -> vec3<u32> {
    let p = tab[dt.c.x + k];
    return vec3<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= dt.a.y) { return; }
    let s = straight(src[i]);
    if (s.w == 0u) {
        dst[i] = 0u;
        return;
    }
    var c = vec3<f32>(tf(s.x), tf(s.y), tf(s.z));
    if (dt.a.w == 0u) {
        let y = (mul(0.2126, c.x) + mul(0.7152, c.y)) + mul(0.0722, c.z);
        c = vec3<f32>(y);
    }
    let x = i % dt.a.x;
    let yy = i / dt.a.x;
    var t = 0.0;
    if (dt.a.z == 0u) {
        let n = dt.b.x;
        t = tf(256u + (yy % n) * n + x % n);
    } else if (dt.a.z == 1u) {
        t = f32(hash3(x, yy, dt.b.y) >> 8u) / 16777216.0;
    } else {
        let v = mul(0.06711056, f32(x)) + mul(0.00583715, f32(yy));
        let g = mul(52.9829189, v - floor(v));
        t = abs(g - floor(g));
    }
    t = 0.5 + mul(t - 0.5, dt.f.x);
    var o = vec3<u32>(0u);
    if (dt.a.w == 0u) {
        o = level_bytes(bracket(c.x, t));
    } else if (dt.a.w == 1u) {
        o = vec3<u32>(level_bytes(bracket(c.x, t)).x, level_bytes(bracket(c.y, t)).y, level_bytes(bracket(c.z, t)).z);
    } else {
        let push = mul(t - 0.5, dt.f.y);
        let q = c + vec3<f32>(push);
        var best = 0u;
        var dist = 3.4028235e38;
        for (var k = 0u; k < dt.b.z; k = k + 1u) {
            let w = vec3<f32>(tf(dt.b.w + 3u * k), tf(dt.b.w + 3u * k + 1u), tf(dt.b.w + 3u * k + 2u)) - q;
            let d = (mul(w.x, w.x) + mul(w.y, w.y)) + mul(w.z, w.z);
            if (d < dist) {
                dist = d;
                best = k;
            }
        }
        o = level_bytes(best);
    }
    // `pack_rgb`, then the pixel's own opacity back (`premultiply`).
    let a = s.w;
    if (a != 255u) {
        o = (o * a + vec3<u32>(127u)) / 255u;
    }
    dst[i] = o.x | (o.y << 8u) | (o.z << 16u) | (a << 24u);
}
