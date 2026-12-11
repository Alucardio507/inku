struct Dims { v: vec4<u32> }
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> dims: Dims;

fn q(x: f32) -> u32 {
    return u32(clamp(floor(x + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= dims.v.z) { return; }
    let s = src[i];
    let a = q(s.w);
    let r = min(q(s.x), a);
    let g = min(q(s.y), a);
    let b = min(q(s.z), a);
    dst[i] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
