// sRGB, linear light and OKLab / OKLCH (`color_math` has the same matrices), and bringing a
// colour back inside sRGB by lowering its chroma (its lightness and hue kept).

fn srgb_to_lin(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn lin_to_srgb(l: vec3<f32>) -> vec3<f32> {
    let c = clamp(l, vec3<f32>(0.0), vec3<f32>(1.0));
    let lo = c * 12.92;
    let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn cbrt3(v: vec3<f32>) -> vec3<f32> {
    return sign(v) * pow(max(abs(v), vec3<f32>(1e-30)), vec3<f32>(1.0 / 3.0));
}

fn lin_to_oklab(c: vec3<f32>) -> vec3<f32> {
    let lms = cbrt3(vec3<f32>(
        0.4122214708 * c.x + 0.5363325363 * c.y + 0.0514459929 * c.z,
        0.2119034982 * c.x + 0.6806995451 * c.y + 0.1073969566 * c.z,
        0.0883024619 * c.x + 0.2817188376 * c.y + 0.6299787005 * c.z));
    return vec3<f32>(
        0.2104542553 * lms.x + 0.7936177850 * lms.y - 0.0040720468 * lms.z,
        1.9779984951 * lms.x - 2.4285922050 * lms.y + 0.4505937099 * lms.z,
        0.0259040371 * lms.x + 0.7827717662 * lms.y - 0.8086757660 * lms.z);
}

fn oklab_to_lin(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l3 = l_ * l_ * l_;
    let m3 = m_ * m_ * m_;
    let s3 = s_ * s_ * s_;
    return vec3<f32>(
        4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3,
        -1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3,
        -0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3);
}

// (L, a, b) -> (L, chroma, hue in radians) and back.
fn lab_to_lch(lab: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(lab.x, length(lab.yz), atan2(lab.z, lab.y));
}

fn lch_to_lab(lch: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(lch.x, lch.y * cos(lch.z), lch.y * sin(lch.z));
}

fn in_gamut(c: vec3<f32>) -> bool {
    let e = 1e-4;
    return all(c >= vec3<f32>(-e)) && all(c <= vec3<f32>(1.0 + e));
}

// An OKLab colour as linear sRGB, inside the gamut: what does not fit loses chroma, not hue nor
// lightness (clipping channels would shift both).
fn fit_lin(lab: vec3<f32>) -> vec3<f32> {
    let l = clamp(lab.x, 0.0, 1.0);
    let first = oklab_to_lin(vec3<f32>(l, lab.yz));
    if (in_gamut(first)) {
        return clamp(first, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    var lo = 0.0;
    var hi = 1.0;
    for (var k = 0; k < 14; k++) {
        let mid = 0.5 * (lo + hi);
        if (in_gamut(oklab_to_lin(vec3<f32>(l, lab.yz * mid)))) { lo = mid; } else { hi = mid; }
    }
    return clamp(oklab_to_lin(vec3<f32>(l, lab.yz * lo)), vec3<f32>(0.0), vec3<f32>(1.0));
}

// A premultiplied pixel as straight sRGB (0..1) and its opacity (0..1).
fn px_straight(p: u32) -> vec4<f32> {
    let v = bytes(p);
    if (v.w <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(min(v.xyz / v.w, vec3<f32>(1.0)), v.w / 255.0);
}

// Straight sRGB (0..1) and opacity back to a premultiplied pixel.
fn px_pack(srgb: vec3<f32>, a: f32) -> u32 {
    let a8 = a * 255.0;
    return pack(vec4<f32>(clamp(srgb, vec3<f32>(0.0), vec3<f32>(1.0)) * a8, a8));
}
