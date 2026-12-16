@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> mp: Mp;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = index(gid, nwg);
    if (i >= mp.head.z) { return; }
    let w = mp.head.x;
    let x = i % w;
    let y = i / w;
    var pos = x;
    var n = w;
    var stride = 1u;
    if (mp.g.y == 1u) {
        pos = y;
        n = mp.head.y;
        stride = w;
    }
    let lo = pos - min(pos, mp.g.x);
    let hi = min(pos + mp.g.x, n - 1u);
    var m = 0.0;
    for (var k = lo; k <= hi; k = k + 1u) {
        m = max(m, src[i - pos * stride + k * stride]);
    }
    dst[i] = m;
}
