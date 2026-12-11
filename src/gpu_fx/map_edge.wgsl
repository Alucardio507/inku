@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> mp: Mp;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = index(gid, nwg);
    if (i >= mp.head.z) { return; }
    var e = 0.0;
    if (mp.head.w == 0u) {
        let w = mp.head.x;
        let h = mp.head.y;
        let x = i % w;
        let y = i / w;
        let xm = x - min(x, 1u);
        let xp = min(x + 1u, w - 1u);
        let ym = y - min(y, 1u);
        let yp = min(y + 1u, h - 1u);
        let dx = (a[ym * w + xp] + 2.0 * a[y * w + xp] + a[yp * w + xp]) - (a[ym * w + xm] + 2.0 * a[y * w + xm] + a[yp * w + xm]);
        let dy = (a[yp * w + xm] + 2.0 * a[yp * w + x] + a[yp * w + xp]) - (a[ym * w + xm] + 2.0 * a[ym * w + x] + a[ym * w + xp]);
        e = sqrt_cr(mul(dx, dx) + mul(dy, dy)) / 4.0;
    } else {
        e = mul(abs(a[i] - b[i]), 3.0);
    }
    dst[i] = clamp(div(e - mp.f0.x, mp.f0.y), 0.0, 1.0);
}
