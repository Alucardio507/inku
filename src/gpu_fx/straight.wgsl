fn straight(p: u32) -> vec4<u32> {
    let r = p & 255u;
    let g = (p >> 8u) & 255u;
    let b = (p >> 16u) & 255u;
    let a = p >> 24u;
    if (a == 255u || a == 0u) {
        return vec4<u32>(r, g, b, a);
    }
    return vec4<u32>(
        min((r * 255u + a / 2u) / a, 255u),
        min((g * 255u + a / 2u) / a, 255u),
        min((b * 255u + a / 2u) / a, 255u),
        a);
}
