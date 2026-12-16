@group(0) @binding(0) var<storage, read> px: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<uniform> mp: Mp;
// i / 255 for i in 0..=510, worked out on the CPU (one last-digit difference in a height turns a
// flat slope's exact 127.5 into 127).
@group(0) @binding(3) var<storage, read> over255: array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = index(gid, nwg);
    if (i >= mp.head.z) { return; }
    let p = px[i];
    let r = p & 255u;
    let g = (p >> 8u) & 255u;
    let b = (p >> 16u) & 255u;
    let a = p >> 24u;
    var v = 0u;
    switch mp.head.w {
        case 0u: { v = luma8(r, g, b); }
        case 1u: { v = r; }
        case 2u: { v = g; }
        case 3u: { v = b; }
        case 4u: { v = a; }
        default: {
            out[i] = min(over255[luma8(r, g, b) + 255u - a], 1.0);
            return;
        }
    }
    out[i] = over255[v];
}
