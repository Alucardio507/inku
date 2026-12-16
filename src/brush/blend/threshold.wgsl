fn round_threshold(x: u32, y: u32, seed: u32) -> f32 {
    let h = x * 3242174889u + y * 2447445414u + seed * 2654435769u;
    return 0.015625 + f32(h >> 24u) * (0.96875 / 255.0);
}
