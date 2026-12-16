struct Gv {
    a: vec4<u32>,   // width, height, mode, fill
    b: vec4<u32>,   // along x, forward, steps, kmin (i32 bits)
    c: vec4<u32>,   // near (squared distance), threshold (i32 bits), colour (packed), lines
}
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> gv: Gv;
@group(0) @binding(3) var<storage, read> offsets: array<i32>;
// Per line: first step, length, share (high float bits, low float bits).
@group(0) @binding(4) var<storage, read> lines: array<vec4<u32>>;

var<workgroup> counts: array<u32, 256>;
var<workgroup> solid_total: u32;

// `Fall::is_empty`.
fn is_empty(p: u32) -> bool {
    let s = straight(p);
    if (s.w == 0u) {
        return true;
    }
    let mode = gv.a.z;
    if (mode == 0u) {
        return false;
    }
    if (mode == 1u) {
        let c = vec3<i32>(i32(gv.c.z & 255u), i32((gv.c.z >> 8u) & 255u), i32((gv.c.z >> 16u) & 255u));
        let d = vec3<i32>(s.xyz) - c;
        return u32(d.x * d.x + d.y * d.y + d.z * d.z) <= gv.c.x;
    }
    let l = i32((54u * s.x + 183u * s.y + 18u * s.z) / 255u);
    if (mode == 2u) {
        return l >= bitcast<i32>(gv.c.y);
    }
    return l <= bitcast<i32>(gv.c.y);
}

// The pixel index of step `v` of line `n` (see `more::LineLayout`).
fn cell(n: u32, start: u32, v: u32) -> u32 {
    let s = start + v;
    var i = s;
    if (gv.b.y == 0u) {
        i = gv.b.z - 1u - s;
    }
    let c = u32(bitcast<i32>(gv.b.w) + i32(n) - offsets[i]);
    if (gv.b.x == 1u) {
        return c * gv.a.x + i;
    }
    return i * gv.a.x + c;
}

// round(share * d), the share being hi + lo: the product's rounding error (`fma`) is kept, so
// only a value within ~1e-7 of a half could round otherwise than the f64 product does.
fn fall(hi: f32, lo: f32, d: u32) -> u32 {
    let df = f32(d);
    let p = hi * df;
    let e = fma(hi, df, -p);
    let n0 = floor(p);
    let r = (p - n0) + (e + lo * df);
    return u32(n0) + select(0u, 1u, r >= 0.5);
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let n = wg.x;
    if (n >= gv.c.w) { return; }
    let line = lines[n];
    let start = line.x;
    let len = line.y;
    let chunk = (len + 255u) / 256u;
    let v0 = min(li * chunk, len);
    let v1 = min(v0 + chunk, len);
    var count = 0u;
    for (var v = v0; v < v1; v = v + 1u) {
        let at = cell(n, start, v);
        if (!is_empty(src[at])) {
            count = count + 1u;
        }
        dst[at] = gv.a.w;
    }
    counts[li] = count;
    workgroupBarrier();
    storageBarrier();
    if (li == 0u) {
        var total = 0u;
        for (var k = 0u; k < 256u; k = k + 1u) {
            let c = counts[k];
            counts[k] = total;
            total = total + c;
        }
        solid_total = total;
    }
    workgroupBarrier();
    let m = solid_total;
    var j = counts[li];
    let hi = bitcast<f32>(line.z);
    let lo = bitcast<f32>(line.w);
    for (var v = v0; v < v1; v = v + 1u) {
        let p = src[cell(n, start, v)];
        if (!is_empty(p)) {
            let rest = len - m + j;
            dst[cell(n, start, v + fall(hi, lo, rest - v))] = p;
            j = j + 1u;
        }
    }
}
