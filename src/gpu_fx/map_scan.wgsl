@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> pre: array<f32>;
@group(0) @binding(2) var<uniform> mp: Mp;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = mp.head.x;
    var n = w;
    var lines = mp.head.y;
    var step = 1u;
    var base = gid.x * w;
    if (mp.g.y == 1u) {
        n = mp.head.y;
        lines = w;
        step = w;
        base = gid.x;
    }
    if (gid.x >= lines) { return; }
    var acc = 0.0;
    var i = 0u;
    for (; i + 16u <= n; i = i + 16u) {
        let at = base + i * step;
MAP_SCAN_BODY
    }
    for (; i < n; i = i + 1u) {
        let at = base + i * step;
        acc = acc + src[at];
        pre[at] = acc;
    }
}
