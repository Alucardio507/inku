fn luma8(s: vec4<u32>) -> u32 {
    return (54u * s.x + 183u * s.y + 18u * s.z) / 255u;
}
