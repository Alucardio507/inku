struct Dims { v: vec4<u32>, s: vec4<u32> }   // v: width, height, radius, -
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> dims: Dims;

const R_MAX: i32 = 64;
var<workgroup> tile: array<vec4<f32>, 384>;   // 256 + 2 * R_MAX

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let w = i32(dims.v.x);
    let r = i32(dims.v.z);
    let row = wg.y;
    let base = i32(wg.x) * 256;
    let line = row * dims.v.x;
    // tile[k] holds pixel base - r + k (clamped to the row: its ends repeat outward).
    let count = 256 + 2 * r;
    for (var k = i32(li); k < count; k = k + 256) {
        let x = clamp(base - r + k, 0, w - 1);
        tile[k] = src[line + u32(x)];
    }
    workgroupBarrier();
    let x = base + i32(li);
    if (x >= w) { return; }
    var sum = vec4<f32>(0.0);
    for (var k = 0; k <= 2 * r; k = k + 1) {
        sum = sum + tile[i32(li) + k];
    }
    dst[line + u32(x)] = sum / f32(2 * r + 1);
}
