@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> px: array<u32>;
@group(0) @binding(2) var<uniform> mp: Mp;

fn height(i: u32) -> f32 {
    if (mp.g.x == 1u) {
        return 1.0 - src[i];
    }
    return src[i];
}

fn enc(v: f32, len: f32) -> u32 {
    return u32(clamp(floor(mul(div(v, len) * 0.5 + 0.5, 255.0) + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = index(gid, nwg);
    if (i >= mp.head.z) { return; }
    if (mp.head.w == 0u) {
        let w = mp.head.x;
        let h = mp.head.y;
        let x = i % w;
        let y = i / w;
        let xm = x - min(x, 1u);
        let xp = min(x + 1u, w - 1u);
        let ym = y - min(y, 1u);
        let yp = min(y + 1u, h - 1u);
        let dx = (height(ym * w + xp) + 2.0 * height(y * w + xp) + height(yp * w + xp)) - (height(ym * w + xm) + 2.0 * height(y * w + xm) + height(yp * w + xm));
        let dy = (height(yp * w + xm) + 2.0 * height(yp * w + x) + height(yp * w + xp)) - (height(ym * w + xm) + 2.0 * height(ym * w + x) + height(ym * w + xp));
        let nx = mul(-dx, mp.f0.x);
        let ny = mul(dy, mp.f0.x) * mp.f0.y;
        let len = sqrt_cr(mul(nx, nx) + mul(ny, ny) + 1.0);
        px[i] = enc(nx, len) | (enc(ny, len) << 8u) | (enc(1.0, len) << 16u) | (255u << 24u);
    } else {
        let t = src[i];
        if (mp.g.x == 1u) {
            px[i] = from_f(mp.f1.xyz, t);
        } else {
            let d = mp.f1.xyz - mp.f2.xyz;
            px[i] = from_f(mp.f2.xyz + vec3<f32>(mul(d.x, t), mul(d.y, t), mul(d.z, t)), 1.0);
        }
    }
}
