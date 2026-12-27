// Turing patterns, 1 of 3: the dish. A grid of cells `f5.z` pixels wide, each (u, v, how dark the
// layer is there, _), u the food everywhere and v the feeder dropped in at random.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let w = u32(op.f[5].x);
    let c = vec2<u32>(i % w, i / w);
    let at = (vec2<f32>(c) + 0.5) * op.f[5].z - 0.5;
    let s = sample_lod(at.x, at.y, log2(op.f[5].z) + 1.0) / 255.0;
    let dark = s.w - dot(s.xyz, vec3<f32>(0.2126, 0.7152, 0.0722));
    let drop = unit(hash3(c.x / 5u, c.y / 5u, op.g.w)) < 0.08;
    let jitter = unit(hash3(c.x, c.y, op.g.w + 7u)) * 0.05;
    dst[i * 4u] = bitcast<u32>(select(1.0, 0.5, drop));
    dst[i * 4u + 1u] = bitcast<u32>(select(0.0, 0.3, drop) + jitter);
    dst[i * 4u + 2u] = bitcast<u32>(dark);
    dst[i * 4u + 3u] = 0u;
}
