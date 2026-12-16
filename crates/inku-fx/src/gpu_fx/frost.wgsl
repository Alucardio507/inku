// Frost blur: every pixel the average of a few samples scattered around it, the scatter
// following a pattern, from a hazier mip level if asked; then frosted towards a colour, with
// sparkles, everywhere or by a spot.
// g = (pattern: 0 grain, 1 crystals, 2 flowing; samples; where: 0 everywhere, 1 around a clear
//      spot, 2 only in a spot; seed)
// f0 = (scatter px, pattern size px, haze level, frost)
// f1 = (spot centre x, y in pixels, distance unit px, sparkle)
// f2 = (spot size, spot edge)
// c0 = the frost colour.

fn cell_hash(c: vec2<i32>, k: u32) -> u32 {
    return hash3(bitcast<u32>(c.x), bitcast<u32>(c.y), op.g.w * 64u + k);
}

fn vnoise(q: vec2<f32>, k: u32) -> f32 {
    let f = floor(q);
    let t = q - f;
    let s = t * t * (3.0 - 2.0 * t);
    let c = vec2<i32>(f);
    let a = unit(cell_hash(c, k));
    let b = unit(cell_hash(c + vec2<i32>(1, 0), k));
    let d = unit(cell_hash(c + vec2<i32>(0, 1), k));
    let e = unit(cell_hash(c + vec2<i32>(1, 1), k));
    return mix(mix(a, b, s.x), mix(d, e, s.x), s.y) * 2.0 - 1.0;
}

// Where sample `k` of the pixel at `p` comes from, in units of the scatter.
fn scatter(p: vec2<f32>, k: u32) -> vec2<f32> {
    let size = op.f[0].y;
    let jitter = disc(hash3(u32(p.x), u32(p.y), op.g.w * 64u + 32u + k), hash3(u32(p.y), u32(p.x), op.g.w * 64u + 48u + k));
    switch op.g.x {
        case 1u: {
            // Crystals: the nearest of the cells' points decides; every crystal moves as one.
            let q = p / size;
            let base = vec2<i32>(floor(q));
            var best = 1.0e9;
            var id = base;
            for (var dy = -1; dy <= 1; dy++) {
                for (var dx = -1; dx <= 1; dx++) {
                    let c = base + vec2<i32>(dx, dy);
                    let f = vec2<f32>(c) + vec2<f32>(unit(cell_hash(c, 1u)), unit(cell_hash(c, 2u)));
                    let dd = dot(q - f, q - f);
                    if (dd < best) {
                        best = dd;
                        id = c;
                    }
                }
            }
            return disc(cell_hash(id, 3u), cell_hash(id, 4u)) + jitter * 0.25;
        }
        case 2u: {
            // Flowing: a smooth field of three octaves of noise.
            let q = p / (size * 8.0);
            var v = vec2<f32>(0.0);
            var amp = 0.6;
            var scale = 1.0;
            for (var o = 0u; o < 3u; o++) {
                v += vec2<f32>(vnoise(q * scale, 5u + o), vnoise(q * scale + vec2<f32>(17.3, 9.1), 9u + o)) * amp;
                amp *= 0.5;
                scale *= 2.0;
            }
            return v + jitter * 0.2;
        }
        default: {
            // Grain: every cell of the pattern its own random place, per sample.
            let c = vec2<i32>(floor(p / size));
            return disc(cell_hash(c, 16u + k), cell_hash(c, 40u + k));
        }
    }
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let w = op.head.y;
    let p = vec2<f32>(f32(i % w), f32(i / w));
    let own = bytes(mips[i]);

    var m = 1.0;
    if (op.g.z != 0u) {
        let d = length(p - op.f[1].xy) / op.f[1].z;
        m = smoothstep(op.f[2].x, op.f[2].x + op.f[2].y, d);
        if (op.g.z == 2u) {
            m = 1.0 - m;
        }
    }
    if (m <= 0.0) {
        dst[i] = mips[i];
        return;
    }

    var sum = vec4<f32>(0.0);
    let n = op.g.y;
    for (var k = 0u; k < n; k++) {
        let o = scatter(p, k) * op.f[0].x;
        sum += sample_lod(p.x + o.x, p.y + o.y, op.f[0].z);
    }
    var s = sum / f32(n);
    s = vec4<f32>(s.xyz + (op.c[0].xyz * s.w - s.xyz) * op.f[0].w, s.w);
    if (s.w > 0.0 && unit(hash3(i % w, i / w, op.g.w * 64u + 63u)) < op.f[1].w * 0.03) {
        s = vec4<f32>(mix(s.xyz, vec3<f32>(s.w), 0.8), s.w);
    }
    dst[i] = pack(mix(own, s, m));
}
