struct Ga {
    head: vec4<u32>,   // x = mode, y = width, z = height, w = pixel count
    g: vec4<u32>,      // per mode
    f0: vec4<f32>,
    f1: vec4<f32>,
}
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> ga: Ga;
@group(0) @binding(3) var<storage, read> table: array<vec2<f32>>;

const TAU: f32 = 6.28318530717958647692;
// 2 pi as two floats (their sum is far closer to it than one float), for `sin_wide`.
const TAU_HI: f32 = 6.28318548202514648438;
const TAU_LO: f32 = -1.74845553146951715461e-7;

// The sine of a wide argument (Distort's waves reach tens of radians, where the GPU's own sine
// loses digits): brought back to [-pi, pi] first.
fn sin_wide(x: f32) -> f32 {
    let n = round(x / TAU);
    let y = fma(-n, TAU_LO, fma(-n, TAU_HI, x));
    return sin(y);
}

// `effects::sample`: bilinear, the edge pixels repeating outward.
fn sample(x: f32, y: f32) -> vec4<f32> {
    let w = i32(ga.head.y);
    let h = i32(ga.head.z);
    let xf = floor(x);
    let yf = floor(y);
    let fx = x - xf;
    let fy = y - yf;
    let x0 = clamp(i32(clamp(xf, -1e9, 1e9)), 0, w - 1);
    let x1 = clamp(i32(clamp(xf + 1.0, -1e9, 1e9)), 0, w - 1);
    let y0 = clamp(i32(clamp(yf, -1e9, 1e9)), 0, h - 1);
    let y1 = clamp(i32(clamp(yf + 1.0, -1e9, 1e9)), 0, h - 1);
    let a = bytes(src[u32(y0 * w + x0)]);
    let b = bytes(src[u32(y0 * w + x1)]);
    let c = bytes(src[u32(y1 * w + x0)]);
    let d = bytes(src[u32(y1 * w + x1)]);
    let top = a + (b - a) * fx;
    let bottom = c + (d - c) * fx;
    return top + (bottom - top) * fy;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= ga.head.w) { return; }
    let w = ga.head.y;
    let fx = f32(i % w);
    let fy = f32(i / w);
    let mode = ga.head.x;

    if (mode == 1u) {
        // RGB shift. f0 = (dx, dy, k, radial), f1 = (cx, cy)
        var o = ga.f0.xy;
        if (ga.f0.w > 0.5) {
            o = vec2<f32>((fx - ga.f1.x) * ga.f0.z, (fy - ga.f1.y) * ga.f0.z);
        }
        let r = sample(fx + o.x, fy + o.y);
        let g = bytes(src[i]);
        let b = sample(fx - o.x, fy - o.y);
        dst[i] = pack(vec4<f32>(r.x, g.y, b.z, max(max(r.w, g.w), b.w)));
    } else if (mode == 2u) {
        // Distort, `g.x` = kind. f0 = (strength, size, cx, cy), f1 = (dir, perp)
        let strength = ga.f0.x;
        let size = ga.f0.y;
        let c = ga.f0.zw;
        let v = vec2<f32>(fx, fy) - c;
        let r = sqrt(v.x * v.x + v.y * v.y);
        var s = vec2<f32>(fx, fy);
        if (ga.g.x == 0u) {
            let u = fx * ga.f1.z + fy * ga.f1.w;
            let d = strength * size * 0.5 * sin_wide(div(TAU * u, size));
            s = vec2<f32>(fx + ga.f1.x * d, fy + ga.f1.y * d);
        } else if (ga.g.x == 1u) {
            if (r >= 1e-3) {
                let d = strength * size * 0.5 * sin_wide(div(TAU * r, size));
                s = vec2<f32>(fx + v.x / r * d, fy + v.y / r * d);
            }
        } else if (ga.g.x == 2u) {
            let t = max(1.0 - r / size, 0.0);
            let ang = strength * TAU * t * t;
            let sn = sin(ang);
            let cs = cos(ang);
            s = vec2<f32>(c.x + v.x * cs - v.y * sn, c.y + v.x * sn + v.y * cs);
        } else {
            let t = min(r / size, 1.0);
            let k = 1.0 - clamp(strength, -0.95, 0.95) * (1.0 - t) * (1.0 - t);
            s = vec2<f32>(c.x + v.x * k, c.y + v.y * k);
        }
        dst[i] = pack(sample(s.x, s.y));
    } else if (mode == 3u) {
        // Motion blur along any angle: g.x = steps either way. f0 = (dx, dy, norm)
        let steps = i32(ga.g.x);
        var sum = vec4<f32>(0.0);
        for (var t = -steps; t <= steps; t = t + 1) {
            sum = sum + sample(fx + f32(t) * ga.f0.x, fy + f32(t) * ga.f0.y);
        }
        dst[i] = pack(sum * ga.f0.z);
    } else if (mode == 4u) {
        // Bokeh: g.x offsets in the table. f0 = (boost)
        var sum = vec4<f32>(0.0);
        var total = 0.0;
        for (var k = 0u; k < ga.g.x; k = k + 1u) {
            let o = table[k];
            let s = sample(fx + o.x, fy + o.y);
            let lum = (0.3 * s.x + 0.59 * s.y + 0.11 * s.z) / 255.0;
            let l2 = lum * lum;
            let wt = 1.0 + ga.f0.x * (l2 * l2);
            sum = sum + s * wt;
            total = total + wt;
        }
        dst[i] = pack(sum * (1.0 / total));
    } else {
        // Zoom (g.y = 0: table x = scale) or spin (g.y = 1: table = sine, cosine) blur, g.x steps.
        // f0 = (cx, cy, norm)
        let c = ga.f0.xy;
        let v = vec2<f32>(fx, fy) - c;
        var sum = vec4<f32>(0.0);
        for (var k = 0u; k < ga.g.x; k = k + 1u) {
            let t = table[k];
            var s = vec2<f32>(c.x + v.x * t.x, c.y + v.y * t.x);
            if (ga.g.y == 1u) {
                s = vec2<f32>(c.x + v.x * t.y - v.y * t.x, c.y + v.x * t.x + v.y * t.y);
            }
            sum = sum + sample(s.x, s.y);
        }
        dst[i] = pack(sum * ga.f0.z);
    }
}
