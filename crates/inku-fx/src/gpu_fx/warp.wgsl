// Warp: every pixel of the result looks somewhere else in the layer, found by a map of the plane.
// Kaleidoscope folds the plane into one tile of a tiling, Conformal map runs it through a complex
// function, Distort's later kinds bend it. The maps keep angles, so one number (`k`, layer pixels
// per picture pixel) says which mip level to read, and nothing sparkles however far it shrinks.
// g = (map, beyond the edge: 0 mirrored 1 repeated 2 clear 3 stretched, a count, seed)
// f0 = (the view's middle x, y in pixels, distance unit px, zoom), f5.xy = the piece's middle,
// f1 = (view turn cos, sin, piece turn cos, sin)
// f2 = (piece size, line px, shade, unused), f3, f4 = per map, c0 = the lines' colour.
struct Hit {
    z: vec2<f32>,   // where to look, in units from the centre, y up
    k: f32,         // units looked across per unit of the view
    seam: f32,      // distance to the nearest tile edge, in units of the view
    odd: f32,       // 1 in every other tile
    seen: f32,      // 0 outside the picture
}

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> { return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
fn cdiv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y) / max(dot(b, b), 1e-12);
}
fn turn(a: f32) -> vec2<f32> { return vec2<f32>(cos(a), sin(a)); }
fn wave(x: f32) -> f32 { return abs(x - 2.0 * round(x * 0.5)); } // 0 at even numbers, 1 at odd ones

// The mirrors of a polygon with `n` sides through the origin: the angle folded into [0, pi / n].
fn wedge(z: vec2<f32>, n: f32) -> vec3<f32> {
    let part = PI / n;
    let a = atan2(z.y, z.x) / part;
    let b = wave(a) * part;
    return vec3<f32>(turn(b) * length(z), abs(floor(a) - 2.0 * floor(floor(a) * 0.5)));
}

fn kaleidoscope(v: vec2<f32>) -> Hit {
    var h = Hit(v, 1.0, 1e9, 0.0, 1.0);
    let n = f32(op.g.z);
    if (op.g.x == 0u) {
        let f = wedge(v, n);
        h.z = f.xy;
        h.odd = f.z;
        h.seam = min(f.y, dot(f.xy, vec2<f32>(sin(PI / n), -cos(PI / n))));
        return h;
    }
    let s = op.f[3].x;
    if (op.g.x == 1u) {
        let c = round(v / (2.0 * s));
        let l = v - c * 2.0 * s;
        let f = wedge(l, 4.0);
        h.z = f.xy;
        h.odd = f.z;
        h.seam = s - f.x;
        return h;
    }
    if (op.g.x == 2u) {
        // The nearest centre of a honeycomb, by cube rounding.
        let r = 2.0 * s / sqrt(3.0);
        let q = vec2<f32>(v.x / sqrt(3.0) - v.y / 3.0, v.y * 2.0 / 3.0) / r;
        let cube = vec3<f32>(q, -q.x - q.y);
        var c = round(cube);
        let d = abs(c - cube);
        if (d.x > d.y && d.x > d.z) { c.x = -c.y - c.z; } else if (d.y > d.z) { c.y = -c.x - c.z; }
        let f = wedge(v - r * vec2<f32>(sqrt(3.0) * (c.x + c.y * 0.5), 1.5 * c.y), 6.0);
        h.z = f.xy;
        h.odd = f.z;
        h.seam = s - f.x;
        return h;
    }
    // Hyperbolic: the plane as Poincare's disc, seen as it is, stretched to an endless band, or
    // opened to the half-plane. `n` sides, op.f[3].x of them round every corner.
    var z = v;
    var k = 1.0;
    let view = u32(op.f[3].y);
    if (view == 1u) {
        let x = clamp(v.x * PI * 0.5, -30.0, 30.0);
        let y = v.y * PI * 0.5;
        let d = cosh(x) + cos(y);
        z = vec2<f32>(sinh(x), sin(y)) / max(d, 1e-6);
        k = PI * 0.5 / max(d, 1e-6);
    } else if (view == 2u) {
        let u = vec2<f32>(v.x, v.y + 1.0);
        z = cdiv(u - vec2<f32>(0.0, 1.0), u + vec2<f32>(0.0, 1.0));
        k = 2.0 / dot(u + vec2<f32>(0.0, 1.0), u + vec2<f32>(0.0, 1.0));
    }
    if (dot(z, z) >= 0.99999 || (view == 1u && abs(v.y) >= 1.0)) {
        h.seen = 0.0;
        return h;
    }
    // Walk across the plane: (z + a) / (1 + conj(a) z).
    let a = op.f[3].zw;
    let below = vec2<f32>(1.0, 0.0) + cmul(vec2<f32>(a.x, -a.y), z);
    k *= (1.0 - dot(a, a)) / dot(below, below);
    z = cdiv(z + a, below);
    // Reflect in the tile's sides until inside it: its corner angles say where the side's circle is.
    let c = op.f[4].x;
    let r = op.f[4].y;
    var odd = 0.0;
    for (var i = 0; i < 48; i++) {
        let f = wedge(z, n);
        z = f.xy;
        odd += f.z;
        let d = z - vec2<f32>(c, 0.0);
        let m = dot(d, d);
        if (m >= r * r) { break; }
        let t = r * r / max(m, 1e-12);
        z = vec2<f32>(c, 0.0) + d * t;
        k *= t;
        odd += 1.0;
    }
    h.z = z;
    h.k = k;
    h.odd = odd - 2.0 * floor(odd * 0.5);
    h.seam = (length(z - vec2<f32>(c, 0.0)) - r) / k;
    return h;
}

fn conformal(v: vec2<f32>) -> Hit {
    var h = Hit(v, 1.0, 1e9, 0.0, 1.0);
    let r2 = max(dot(v, v), 1e-12);
    let r = sqrt(r2);
    let amount = op.f[3].x;
    let p = op.f[3].y;
    var f = v;      // the function's value and its derivative
    var d = vec2<f32>(1.0, 0.0);
    switch op.g.x - 10u {
        case 0u: {
            // Droste: in the logarithm's plane a ring of the picture is a tile, repeated for ever
            // inwards; slanting that plane by `p` tiles a round makes the rings one spiral.
            // f3 = (_, arms, ring depth ln R, how far in)
            let depth = op.f[3].z;
            let mirrored = op.f[4].x > 0.5;
            let period = select(depth, 2.0 * depth, mirrored);
            let slant = vec2<f32>(1.0, -p * period / TAU);
            var l = cmul(vec2<f32>(log(r), atan2(v.y, v.x)), slant);
            l.x += op.f[3].w * period;
            let lap = l.x / depth;
            l.x = select((lap - ceil(lap)) * depth, -wave(lap) * depth, mirrored);
            h.z = turn(l.y) * exp(l.x);
            h.k = exp(l.x) * length(slant) / r;
            return h;
        }
        case 1u: {
            // Tunnel: angle and logarithm of the distance unrolled. f3 = (_, units round, units a lap
            // inwards, how far in)
            h.z = vec2<f32>(atan2(v.y, v.x), log(r)) * p / PI;
            h.z.y += op.f[3].w * op.f[3].z;
            h.k = p / PI / r;
            return h;
        }
        case 2u: {
            // z^p.
            let a = atan2(v.y, v.x);
            f = turn(a * p) * pow(r, p);
            d = turn(a * (p - 1.0)) * pow(r, p - 1.0) * p;
        }
        case 3u: {
            // A loxodromic Moebius map: a stream from one fixed point to the other, turning on the
            // way. f3 = (amount, half the distance between them, stretch, turn)
            let q = cdiv(v - vec2<f32>(p, 0.0), v + vec2<f32>(p, 0.0));
            let m = turn(op.f[3].w) * exp(op.f[3].z);
            let mq = cmul(q, m);
            let one = vec2<f32>(1.0, 0.0);
            f = p * cdiv(one + mq, one - mq);
            let dq = cdiv(vec2<f32>(2.0 * p, 0.0), cmul(v + vec2<f32>(p, 0.0), v + vec2<f32>(p, 0.0)));
            d = cmul(cmul(dq, m), cdiv(vec2<f32>(2.0 * p, 0.0), cmul(one - mq, one - mq)));
        }
        case 4u: {
            // sin(p z) / p.
            let y = clamp(v.y * p, -20.0, 20.0);
            f = vec2<f32>(sin(v.x * p) * cosh(y), cos(v.x * p) * sinh(y)) / p;
            d = vec2<f32>(cos(v.x * p) * cosh(y), -sin(v.x * p) * sinh(y));
        }
        default: {
            // Joukowski's z + p^2 / z: the flow round a cylinder.
            f = v + vec2<f32>(v.x, -v.y) / r2 * p * p;
            let z2 = cmul(v, v);
            d = vec2<f32>(1.0, 0.0) - cdiv(vec2<f32>(p * p, 0.0), z2);
        }
    }
    // (A blend of two such maps is one too: that is what makes the amount smooth.)
    h.z = mix(v, f, amount);
    h.k = length(mix(vec2<f32>(1.0, 0.0), d, amount));
    return h;
}

// Distort's kinds from 4 on, in pixels. f3 = (strength, size px, detail, swirl)
fn bend(p: vec2<f32>) -> Hit {
    let strength = op.f[3].x;
    let size = op.f[3].y;
    var h = Hit(p, 1.0, 1e9, 0.0, 1.0);
    let v = p - op.f[0].xy;
    switch op.g.x - 20u {
        case 0u: {
            // Turbulence: each finer swirl stirs what the last one left.
            var q = p;
            var amp = strength * size * 0.22;
            var scale = 1.0 / size;
            for (var o = 0u; o < u32(op.f[3].z); o++) {
                q += curl(q * scale + vec2<f32>(f32(o) * 17.3, f32(o) * 9.1), o) * amp;
                amp *= 0.5;
                scale *= 2.0;
            }
            h.z = q;
        }
        case 1u: {
            // A black hole: light passing at r is bent by e^2 / r, and dragged round.
            let r = max(length(v), 1e-3);
            let e = size * sqrt(abs(strength));
            let bent = e * e / r * sign(strength);
            let cs = turn(op.f[3].w * TAU * min(e * e / (r * r), 4.0) * 0.25);
            h.z = op.f[0].xy + cmul(v / r * (r - bent), cs);
            h.k = clamp(abs(1.0 + bent / r), 1.0, 256.0);
            if (strength > 0.0) { h.seen = smoothstep(-1.0, 1.0, r - e * 0.5); }
        }
        default: {
            // Shards: a broken mirror, every piece of it turned and shifted by itself.
            let q = p / size;
            let base = vec2<i32>(floor(q));
            var best = 1e9;
            var id = base;
            var at = q;
            for (var dy = -1; dy <= 1; dy++) {
                for (var dx = -1; dx <= 1; dx++) {
                    let c = base + vec2<i32>(dx, dy);
                    let f = vec2<f32>(c) + vec2<f32>(unit(cell_hash(c, 1u)), unit(cell_hash(c, 2u)));
                    let dd = dot(q - f, q - f);
                    if (dd < best) { best = dd; id = c; at = f; }
                }
            }
            let push = disc(cell_hash(id, 3u), cell_hash(id, 4u)) * strength * 0.6;
            let cs = turn((unit(cell_hash(id, 5u)) - 0.5) * strength * 1.6);
            h.z = (at + push + cmul(q - at, cs)) * size;
        }
    }
    return h;
}

fn look(at: vec2<f32>, lod: f32) -> vec4<f32> {
    let size = vec2<f32>(f32(op.head.y), f32(op.head.z));
    var q = at + 0.5;
    var seen = 1.0;
    switch op.g.y {
        case 0u: { q = vec2<f32>(wave(q.x / size.x), wave(q.y / size.y)) * size; }
        case 1u: { q -= floor(q / size) * size; }
        case 2u: {
            let inside = min(min(q.x, size.x - q.x), min(q.y, size.y - q.y));
            seen = clamp(inside / exp2(lod) + 0.5, 0.0, 1.0);
        }
        default: {}
    }
    // (Shrunk to less than its smallest level: the whole picture's mean.)
    let past = clamp(lod - f32(op.head.x - 1u), 0.0, 1.0);
    q = mix(q, size * 0.5, past);
    return sample_lod(q.x - 0.5, q.y - 0.5, lod) * seen;
}

fn shade(p: vec2<f32>) -> vec4<f32> {
    let centre = op.f[0].xy;
    if (op.g.x >= 20u) {
        let h = bend(p);
        let s = look(h.z, log2(max(h.k, 1.0)));
        return vec4<f32>(s.xyz * h.seen, mix(255.0, s.w, h.seen));
    }
    let scale = op.f[0].z * op.f[0].w;
    let v = cmul(vec2<f32>(p.x - centre.x, centre.y - p.y), op.f[1].xy) / scale;
    var h: Hit;
    if (op.g.x < 10u) { h = kaleidoscope(v); } else { h = conformal(v); }
    let piece = op.f[2].x * op.f[0].z;
    let z = clamp(cmul(h.z, op.f[1].zw) * piece, vec2<f32>(-1e6), vec2<f32>(1e6));
    var s = look(op.f[5].xy + vec2<f32>(z.x, -z.y), clamp(log2(max(h.k * piece / scale, 1.0)), 0.0, 16.0)) * h.seen;
    s = vec4<f32>(s.xyz * (1.0 - op.f[2].z * h.odd), s.w);
    let line = clamp(op.f[2].y * 0.5 + 0.5 - h.seam * scale, 0.0, 1.0) * min(op.f[2].y, 1.0) * h.seen;
    return mix(s, vec4<f32>(op.c[0].xyz * 255.0, 255.0), line);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = u32(op.f[5].w) * op.head.y + pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let p = vec2<f32>(f32(i % op.head.y), f32(i / op.head.y));
    // (Four looks a pixel, on a turned square: the edges between tiles come out smooth.)
    var sum = shade(p + vec2<f32>(-0.375, -0.125)) + shade(p + vec2<f32>(0.125, -0.375));
    sum += shade(p + vec2<f32>(0.375, 0.125)) + shade(p + vec2<f32>(-0.125, 0.375));
    dst[i] = pack(sum * 0.25);
}
