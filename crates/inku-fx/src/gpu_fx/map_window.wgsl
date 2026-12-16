@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read> pre: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> mp: Mp;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let idx = index(gid, nwg);
    if (idx >= mp.head.z) { return; }
    let w = mp.head.x;
    var pos = idx % w;
    var n = w;
    var step = 1u;
    if (mp.g.y == 1u) {
        pos = idx / w;
        n = mp.head.y;
        step = w;
    }
    let base = idx - pos * step;
    let r = i32(mp.g.x);
    let lastc = i32(n) - 1;
    let lo = i32(pos) - r;
    let hi = i32(pos) + r;
    let lo_c = max(lo, 0);
    let hi_c = min(hi, lastc);
    // (CPU: pre[hi_c + 1] - pre[lo_c], its pre[0] being 0.)
    var below = 0.0;
    if (lo_c > 0) {
        below = pre[base + u32(lo_c - 1) * step];
    }
    var sum = pre[base + u32(hi_c) * step] - below;
    if (lo < 0) {
        sum = sum + mul(src[base], f32(-lo));
    }
    if (hi > lastc) {
        sum = sum + mul(src[base + u32(lastc) * step], f32(hi - lastc));
    }
    dst[idx] = div(sum, f32(2 * r + 1));
}
