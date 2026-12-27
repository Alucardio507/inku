// Fractal: an escape-time fractal painted over the layer, a band of rows per dispatch.
// head.x = the band's first row, head.w = the band's end (pixel index).
// g = (set: 0 Mandelbrot, 1 Julia, 2 burning ship, 3 tricorn, 4 Celtic, 5 phoenix, 6 Newton; power; iterations; smoothing grid)
// f0 = (centre x, y in pixels, the plane's point there (re, im))
// f1 = (the plane's step per pixel, rotated: (a, b) for [a -b; b a])
// f2 = (Julia c (re, im), colour bands per step, colour shift)
// f3 = (opacity, colours in the loop, inside: 0 colour 1 show the layer 2 clear, blend mode)
// f4 = (only where painted; coloured by: 0 steps 1 trap cross 2 trap ring 3 the layer itself;
//       trap size; trap turn), f5 = (trap centre (re, im), its cos, sin)
// c[0..6] = the colour loop, c[7] = the inside colour.

// The layer hung in the orbit's way: what a point of the plane hits of it (premultiplied).
fn hung(z: vec2<f32>) -> vec4<f32> {
    let d = z - op.f[5].xy;
    let q = vec2<f32>(d.x * op.f[5].z + d.y * op.f[5].w, d.x * op.f[5].w - d.y * op.f[5].z) / op.f[4].z;
    let side = f32(min(op.head.y, op.head.z));
    let at = q * side * 0.5 + vec2<f32>(f32(op.head.y), f32(op.head.z)) * 0.5;
    if (at.x < 0.0 || at.y < 0.0 || at.x >= f32(op.head.y) || at.y >= f32(op.head.z)) { return vec4<f32>(0.0); }
    return bytes(mips[u32(at.y) * op.head.y + u32(at.x)]) / 255.0;
}

struct Orbit {
    t: f32,             // smooth escape count, or how near the trap it came
    inside: bool,       // it never escaped
    hit: vec4<f32>,     // what it met of the layer
}

fn escape(p: vec2<f32>) -> Orbit {
    let kind = op.g.x;
    let power = op.g.y;
    let paint = u32(op.f[4].y);
    var z = vec2<f32>(0.0);
    var c = p;
    var before = vec2<f32>(0.0);
    var near = 1.0e9;
    var o = Orbit(0.0, true, vec4<f32>(0.0));
    if (kind == 1u || kind == 5u || kind == 6u) {
        z = p;
        c = op.f[2].xy;
    }
    for (var k = 0u; k < op.g.z; k++) {
        if (kind == 2u) {
            z = abs(z);
        } else if (kind == 3u) {
            z.y = -z.y;
        }
        var less = vec2<f32>(1.0, 0.0); // z^(power - 1)
        for (var e = 1u; e < power; e++) {
            less = vec2<f32>(less.x * z.x - less.y * z.y, less.x * z.y + less.y * z.x);
        }
        var q = vec2<f32>(less.x * z.x - less.y * z.y, less.x * z.y + less.y * z.x);
        let last = z;
        if (kind == 6u) {
            // Newton's search for a root of z^power = 1: z - (z^power - 1) / (power z^(power - 1)), nudged by c.
            let up = q - vec2<f32>(1.0, 0.0);
            let down = less * f32(power);
            z = z - vec2<f32>(up.x * down.x + up.y * down.y, up.y * down.x - up.x * down.y) / max(dot(down, down), 1e-12) + c;
        } else if (kind == 5u) {
            z = q + vec2<f32>(c.x, 0.0) + before * c.y;
        } else {
            if (kind == 4u) { q.x = abs(q.x); }
            z = q + c;
        }
        before = last;
        if (paint != 0u) {
            let d = z - op.f[5].xy;
            if (paint == 1u) {
                near = min(near, min(abs(d.x * op.f[5].z + d.y * op.f[5].w), abs(d.y * op.f[5].z - d.x * op.f[5].w)));
            } else if (paint == 2u) {
                near = min(near, abs(length(d) - op.f[4].z));
            } else {
                o.hit += hung(z) * (1.0 - o.hit.w);
                if (o.hit.w > 0.99) { break; }
            }
        }
        if (kind == 6u) {
            // (Close to a root each step is the square of the last, times this: so the count is smooth.)
            let shrink = f32(power - 1u) * 0.5;
            let m = dot(z - last, z - last) * shrink * shrink;
            if (m < 1e-6) {
                // (Which root, then how soon.)
                let root = round(atan2(z.y, z.x) / TAU * f32(power));
                o.t = root / f32(power) * 32.0 + f32(k) + 1.0 - log2(max(log2(max(m, 1e-24)) / log2(1e-6), 1.0));
                o.inside = false;
                break;
            }
            continue;
        }
        let m = dot(z, z);
        if (m > 65536.0) {
            o.t = max(f32(k) + 1.0 - log2(0.5 * log2(m)) / log2(f32(power)), 0.0);
            o.inside = false;
            break;
        }
    }
    if (paint == 1u || paint == 2u) {
        o.t = -log2(max(near, 1e-6)) * 4.0;
        o.inside = false;
    }
    return o;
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
            if (e.hit.w > 0.0) {
                // The layer met on the way, over the escape's own colour.
                var under = scheme(e.t * op.f[2].z + op.f[2].w);
                if (e.inside) { under = op.c[7].xyz; }
                colour += e.hit.xyz + under * (1.0 - e.hit.w);
                cover += 1.0;
            } else if (!e.inside) {
                colour += scheme(e.t * op.f[2].z + op.f[2].w);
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
