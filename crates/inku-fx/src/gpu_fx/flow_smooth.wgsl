// Flow paint, 2 of 3: the directions averaged with their neighbours along a row (g.x = 0) or a
// column (1), a Gaussian g.y cells to each side.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let w = i32(op.f[5].x);
    let h = i32(op.f[5].y);
    let c = vec2<i32>(i32(i) % w, i32(i) / w);
    let reach = i32(op.g.y);
    var sum = vec3<f32>(0.0);
    for (var k = -reach; k <= reach; k++) {
        let q = clamp(c + select(vec2<i32>(k, 0), vec2<i32>(0, k), op.g.x == 1u), vec2<i32>(0), vec2<i32>(w - 1, h - 1));
        let at = u32(q.y * w + q.x) * 4u;
        let x = f32(k) / f32(reach + 1) * 2.2;
        sum += vec3<f32>(bitcast<f32>(mips[at]), bitcast<f32>(mips[at + 1u]), bitcast<f32>(mips[at + 2u])) * exp(-0.5 * x * x);
    }
    dst[i * 4u] = bitcast<u32>(sum.x);
    dst[i * 4u + 1u] = bitcast<u32>(sum.y);
    dst[i * 4u + 2u] = bitcast<u32>(sum.z);
    dst[i * 4u + 3u] = 0u;
}
