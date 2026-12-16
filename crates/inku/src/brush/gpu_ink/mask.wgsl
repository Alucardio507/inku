struct MaskParams {
    // roundness, hardness
    info: vec4<f32>,
    // mask dimension
    dims: vec4<u32>,
};
@group(0) @binding(0) var<storage, read_write> mask_out: array<u32>;
@group(0) @binding(1) var<uniform> mp: MaskParams;

// Same samples as the CPU `build_mask`: coverage at texel centres in normalised brush space,
// rounded to R8, four texels per word.
@compute @workgroup_size(64, 1, 1)
fn gen_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    let dim = mp.dims.x;
    let total = dim * dim;
    if id.x * 4u >= total {
        return;
    }
    let centre = f32(dim) * 0.5;
    var word_bits = 0u;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let i = id.x * 4u + k;
        let u = (f32(i % dim) + 0.5 - centre) / centre;
        let v = (f32(i / dim) + 0.5 - centre) / centre;
        let c = dab_coverage(u, v, mp.info.x, mp.info.y);
        let q = u32(clamp(floor(c * 255.0 + 0.5), 0.0, 255.0));
        word_bits = word_bits | (q << (k * 8u));
    }
    mask_out[id.x] = word_bits;
}
