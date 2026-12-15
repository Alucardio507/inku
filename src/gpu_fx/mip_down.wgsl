// One mip level from the one above it: each pixel the average of 2 x 2 (premultiplied, the
// last row and column repeating on odd sizes).
struct Down {
    a: vec4<u32>,   // the level above: (offset, width, height, 0)
    b: vec4<u32>,   // this level: (offset, width, height, pixel count)
}
@group(0) @binding(0) var<storage, read_write> mips: array<u32>;
@group(0) @binding(1) var<uniform> d: Down;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= d.b.w) { return; }
    let x = i % d.b.y;
    let y = i / d.b.y;
    let x0 = min(2u * x, d.a.y - 1u);
    let x1 = min(2u * x + 1u, d.a.y - 1u);
    let y0 = min(2u * y, d.a.z - 1u);
    let y1 = min(2u * y + 1u, d.a.z - 1u);
    let s = bytes(mips[d.a.x + y0 * d.a.y + x0]) + bytes(mips[d.a.x + y0 * d.a.y + x1])
        + bytes(mips[d.a.x + y1 * d.a.y + x0]) + bytes(mips[d.a.x + y1 * d.a.y + x1]);
    mips[d.b.x + i] = pack(s * 0.25);
}
