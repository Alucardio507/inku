struct Mp {
    head: vec4<u32>,   // x = width, y = height, z = pixel count, w = mode
    g: vec4<u32>,      // per stage
    f0: vec4<f32>,
    f1: vec4<f32>,
    f2: vec4<f32>,     // (w is always 0: see `mul`)
}

// `a * b` rounded on its own, as on the CPU: `fma` with a zero the compiler cannot see, so the
// product is never fused into the next addition (which would round the sum differently).
fn mul(a: f32, b: f32) -> f32 {
    return fma(a, b, mp.f2.w);
}

// The square root correctly rounded (one correction step).
fn sqrt_cr(x: f32) -> f32 {
    let s = sqrt(x);
    if (s == 0.0) {
        return s;
    }
    return s + div(fma(-s, s, x), 2.0 * s);
}

fn luma8(r: u32, g: u32, b: u32) -> u32 {
    return (54u * r + 183u * g + 18u * b) / 255u;
}

fn b8(v: f32) -> u32 {
    return u32(floor(mul(clamp(v, 0.0, 1.0), 255.0) + 0.5));
}

// `more::from_f`: straight colour and opacity (0..1) to a premultiplied pixel.
fn from_f(c: vec3<f32>, a: f32) -> u32 {
    let al = b8(a);
    var o = vec3<u32>(b8(c.x), b8(c.y), b8(c.z));
    if (al != 255u) {
        o = (o * al + vec3<u32>(127u)) / 255u;
    }
    return o.x | (o.y << 8u) | (o.z << 16u) | (al << 24u);
}

fn index(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 256u;
}
