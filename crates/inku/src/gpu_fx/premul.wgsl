fn premul(c: vec3<u32>, a: u32) -> u32 {
    var o = c;
    if (a != 255u) {
        o = (c * a + vec3<u32>(127u)) / 255u;
    }
    return o.x | (o.y << 8u) | (o.z << 16u) | (a << 24u);
}

fn b8(v: f32) -> u32 {
    return u32(floor(clamp(v, 0.0, 1.0) * 255.0 + 0.5));
}

fn from_f(c: vec3<f32>, a: f32) -> u32 {
    return premul(vec3<u32>(b8(c.x), b8(c.y), b8(c.z)), b8(a));
}
