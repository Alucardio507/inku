struct MipParams {
    src_side: u32,
    dst_side: u32,
    factor: u32,
    tile_count: u32,
};

fn texel(packed: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(packed & 255u),
        f32((packed >> 8u) & 255u),
        f32((packed >> 16u) & 255u),
        f32((packed >> 24u) & 255u)
    );
}
