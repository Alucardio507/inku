fn hash32(v: u32) -> u32 {
    var x = v;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn hash3(a: u32, b: u32, c: u32) -> u32 {
    return hash32((a * 0x9E3779B1u) ^ hash32((b * 0x85EBCA6Bu) ^ hash32(c ^ 0x27d4eb2fu)));
}
