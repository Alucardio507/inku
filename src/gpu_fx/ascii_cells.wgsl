@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> cells: array<u32>;
@group(0) @binding(2) var<uniform> u: As;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 64u;
    let cols = u.b.x;
    if (i >= cols * u.b.y) { return; }
    let x0 = (i % cols) * u.a.z;
    let y0 = (i / cols) * u.a.w;
    let x1 = min(x0 + u.a.z, u.a.x);
    let y1 = min(y0 + u.a.w, u.a.y);
    var s = vec4<u32>(0u);
    for (var y = y0; y < y1; y = y + 1u) {
        for (var x = x0; x < x1; x = x + 1u) {
            let p = src[y * u.a.x + x];
            s = s + vec4<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u, p >> 24u);
        }
    }
    let n = (x1 - x0) * (y1 - y0);
    let a = (s.w + n / 2u) / n;
    var c = vec3<u32>(0u);
    if (s.w != 0u) {
        c = min((s.xyz * 255u + vec3<u32>(s.w / 2u)) / s.w, vec3<u32>(255u));
    }
    cells[i] = c.x | (c.y << 8u) | (c.z << 16u) | (a << 24u);
}
