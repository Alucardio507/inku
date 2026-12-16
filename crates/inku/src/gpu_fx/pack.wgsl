fn bytes(p: u32) -> vec4<f32> {
    return vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u), f32(p >> 24u));
}

fn pack(v: vec4<f32>) -> u32 {
    let q = vec4<u32>(clamp(floor(v + vec4<f32>(0.5)), vec4<f32>(0.0), vec4<f32>(255.0)));
    return min(q.x, q.w) | (min(q.y, q.w) << 8u) | (min(q.z, q.w) << 16u) | (q.w << 24u);
}
