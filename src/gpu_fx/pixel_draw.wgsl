// Pixelate, second pass: a thread per pixel takes its cell's colour; with gaps (or dots) the
// cell's edge is smoothed over one pixel into what shows in the gaps.
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> op: Op;
@group(0) @binding(3) var<storage, read> cells: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= op.head.w) { return; }
    let w = op.head.y;
    let p = vec2<f32>(f32(i % w) + 0.5, f32(i / w) + 0.5);
    let c = cell_of(to_grid(p));
    let k = cell_index(c.id);
    var colour = 0u;
    if (k >= 0) {
        colour = cells[u32(k)];
    }
    var cover = 1.0;
    if (op.g.x == 4u) {
        cover = clamp(op.f[0].w - c.dist + 0.5, 0.0, 1.0);
    } else if (op.f[0].w > 0.0) {
        cover = clamp(c.edge - op.f[0].w + 0.5, 0.0, 1.0);
    }
    if (cover >= 1.0) {
        dst[i] = colour;
        return;
    }
    var behind = 0u;
    if (op.g.z == 1u) {
        behind = src[i];
    } else if (op.g.z == 2u) {
        behind = px_pack(op.c[0].xyz, 1.0);
    }
    dst[i] = pack(bytes(behind) * (1.0 - cover) + bytes(colour) * cover);
}
