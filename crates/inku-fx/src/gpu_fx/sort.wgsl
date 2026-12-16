struct So {
    a: vec4<u32>,   // width, height, by, descending
    b: vec4<u32>,   // along x, forward, steps, kmin (i32 bits)
    c: vec4<u32>,   // mode, low, high (i32 bits), invert
    d: vec4<u32>,   // edge (i32 bits), max length, seed, skip transparent
    e: vec4<u32>,   // lines
}
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> so: So;
@group(0) @binding(3) var<storage, read> offsets: array<i32>;
@group(0) @binding(4) var<storage, read> lines: array<vec4<u32>>;

const N: u32 = 4096u;
// Per place: the sort key; and first (qualifies << 8 | brightness), then (run << 12 | place).
var<workgroup> keys: array<u32, 4096>;
var<workgroup> tags: array<u32, 4096>;

// `effects::sort_key`.
fn sort_key(s: vec4<u32>) -> u32 {
    var k = 0u;
    let by = so.a.z;
    if (by == 0u) {
        k = luma8(s) * 256u;
    } else if (by == 1u || by == 2u) {
        let r = f32(s.x);
        let g = f32(s.y);
        let b = f32(s.z);
        let mx = max(max(r, g), b);
        let mn = min(min(r, g), b);
        let d = mx - mn;
        if (d > 0.0) {
            if (by == 1u) {
                var hh = 0.0;
                if (mx == r) {
                    hh = div(g - b, d);
                    if (hh < 0.0) {
                        hh = hh + 6.0;
                    }
                } else if (mx == g) {
                    hh = div(b - r, d) + 2.0;
                } else {
                    hh = div(r - g, d) + 4.0;
                }
                // ((h * 60) * 64: the second product is exact.)
                k = u32(fma(hh, 60.0, -0.0) * 64.0);
            } else {
                k = u32(fma(div(d, mx), 65535.0, -0.0));
            }
        }
    } else if (by == 3u) {
        k = s.x;
    } else if (by == 4u) {
        k = s.y;
    } else if (by == 5u) {
        k = s.z;
    } else {
        k = s.w;
    }
    if (so.a.w == 1u) {
        return 0xffffffffu - k;
    }
    return k;
}

fn cell(n: u32, start: u32, v: u32) -> u32 {
    let s = start + v;
    var i = s;
    if (so.b.y == 0u) {
        i = so.b.z - 1u - s;
    }
    let c = u32(bitcast<i32>(so.b.w) + i32(n) - offsets[i]);
    if (so.b.x == 1u) {
        return c * so.a.x + i;
    }
    return i * so.a.x + c;
}

// (run, key, place) of `a` before that of `b`.
fn before(a: u32, b: u32) -> bool {
    let ra = tags[a] >> 12u;
    let rb = tags[b] >> 12u;
    if (ra != rb) {
        return ra < rb;
    }
    if (keys[a] != keys[b]) {
        return keys[a] < keys[b];
    }
    return (tags[a] & 4095u) < (tags[b] & 4095u);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = wg.x;
    if (n >= so.e.x) { return; }
    let line = lines[n];
    let start = line.x;
    let len = line.y;
    var size = 1u;
    while (size < len) {
        size = size * 2u;
    }
    for (var v = li; v < size; v = v + 256u) {
        if (v < len) {
            let p = src[cell(n, start, v)];
            let s = straight(p);
            let l = luma8(s);
            var q = true;
            if (so.d.w == 1u && s.w == 0u) {
                q = false;
            } else if (so.c.x == 1u) {
                let li32 = i32(l);
                q = (li32 >= bitcast<i32>(so.c.y) && li32 <= bitcast<i32>(so.c.z)) != (so.c.w == 1u);
            }
            keys[v] = sort_key(s);
            tags[v] = (select(0u, 1u, q) << 8u) | l;
        } else {
            keys[v] = 0xffffffffu;
            tags[v] = 0xffffffffu;
        }
    }
    workgroupBarrier();
    if (li == 0u) {
        // `sort_line`'s walk: every run gets a number, every pixel outside one a number of its own.
        var rng = hash3(so.d.z, n, 0x5eedu);
        var run = 0u;
        var i = 0u;
        let mode = so.c.x;
        let max_len = so.d.y;
        while (i < len) {
            let t = tags[i];
            if ((t >> 8u) == 0u) {
                tags[i] = (run << 12u) | i;
                run = run + 1u;
                i = i + 1u;
                continue;
            }
            let first = i;
            var limit = len;
            if (mode == 3u) {
                rng = hash32(rng);
                var top = max_len;
                if (top == 0u) {
                    top = 64u;
                }
                limit = 1u + rng % max(top, 1u);
            } else if (max_len != 0u) {
                limit = max_len;
            }
            var prev = t & 255u;
            tags[i] = (run << 12u) | i;
            var j = i + 1u;
            loop {
                if (j >= len || j - first >= limit) { break; }
                let u = tags[j];
                if ((u >> 8u) == 0u) { break; }
                let l = u & 255u;
                if (mode == 2u && abs(i32(prev) - i32(l)) > bitcast<i32>(so.d.x)) { break; }
                tags[j] = (run << 12u) | j;
                prev = l;
                j = j + 1u;
            }
            run = run + 1u;
            i = j;
        }
    }
    workgroupBarrier();
    // Bitonic sort of the `size` places by (run, key, place).
    for (var k = 2u; k <= size; k = k * 2u) {
        for (var j = k / 2u; j > 0u; j = j / 2u) {
            for (var t = li; t < size; t = t + 256u) {
                let o = t ^ j;
                if (o > t) {
                    let up = (t & k) == 0u;
                    if (before(o, t) == up) {
                        let kt = keys[t];
                        keys[t] = keys[o];
                        keys[o] = kt;
                        let tt = tags[t];
                        tags[t] = tags[o];
                        tags[o] = tt;
                    }
                }
            }
            workgroupBarrier();
        }
    }
    for (var v = li; v < len; v = v + 256u) {
        dst[cell(n, start, v)] = src[cell(n, start, tags[v] & 4095u)];
    }
}
