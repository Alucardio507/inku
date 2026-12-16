fn pack_pixel(value: vec4<f32>, t: f32) -> u32 {
    let a = u32(clamp(floor(value.a + t), 0.0, 255.0));
    let r = u32(clamp(floor(value.r + t), 0.0, f32(a)));
    let g = u32(clamp(floor(value.g + t), 0.0, f32(a)));
    let b = u32(clamp(floor(value.b + t), 0.0, f32(a)));
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn hard_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        return cb * (2.0 * cs);
    }
    let t = 2.0 * cs - 1.0;
    return cb + t - cb * t;
}

fn soft_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
    }
    var d = sqrt(max(cb, 0.0));
    if cb <= 0.25 {
        d = ((16.0 * cb - 12.0) * cb + 4.0) * cb;
    }
    return cb + (2.0 * cs - 1.0) * (d - cb);
}

// Numeric mode cases must stay in the same order as BlendMode::ALL in blend.rs.
fn blend_channel(mode: u32, cb: f32, cs: f32) -> f32 {
    switch mode {
        case 1u: { return cb * cs; }
        case 2u: { return cb + cs - cb * cs; }
        case 3u: { return hard_light(cs, cb); }
        case 4u: { return soft_light(cb, cs); }
        case 5u: { return hard_light(cb, cs); }
        case 6u: { return min(cb, cs); }
        case 7u: { return max(cb, cs); }
        case 8u: {
            if cb <= 0.0 { return 0.0; }
            if cs >= 1.0 { return 1.0; }
            return min(cb / (1.0 - cs), 1.0);
        }
        case 9u: {
            if cb >= 1.0 { return 1.0; }
            if cs <= 0.0 { return 0.0; }
            return 1.0 - min((1.0 - cb) / cs, 1.0);
        }
        case 10u: { return max(cb + cs - 1.0, 0.0); }
        case 11u: { return min(cb + cs, 1.0); }
        case 12u: { return abs(cb - cs); }
        case 13u: { return cb + cs - 2.0 * cb * cs; }
        default: { return cs; }
    }
}

fn lum(c: vec3<f32>) -> f32 {
    return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b;
}

fn sat(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

fn clip_color(c_in: vec3<f32>) -> vec3<f32> {
    let l = lum(c_in);
    let n = min(c_in.r, min(c_in.g, c_in.b));
    let x = max(c_in.r, max(c_in.g, c_in.b));
    var c = c_in;
    if n < 0.0 {
        let d = l - n;
        if abs(d) > 1.0e-12 {
            c = vec3<f32>(l) + (c - vec3<f32>(l)) * (l / d);
        }
    }
    if x > 1.0 {
        let d = x - l;
        if abs(d) > 1.0e-12 {
            c = vec3<f32>(l) + (c - vec3<f32>(l)) * ((1.0 - l) / d);
        }
    }
    return c;
}

fn set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    return clip_color(c + vec3<f32>(l - lum(c)));
}

fn set_sat(c: vec3<f32>, target_saturation: f32) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    if mx > mn {
        return (c - vec3<f32>(mn)) * (target_saturation / (mx - mn));
    }
    return vec3<f32>(0.0);
}

fn blend_rgb(mode: u32, cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    switch mode {
        case 14u: { return set_lum(set_sat(cs, sat(cb)), lum(cb)); }
        case 15u: { return set_lum(set_sat(cb, sat(cs)), lum(cb)); }
        case 16u: { return set_lum(cs, lum(cb)); }
        case 17u: { return set_lum(cb, lum(cs)); }
        default: { return cs; }
    }
}

// B(Cb, Cs) of a mode, straight colours in 0..1 (`blended` in blend.rs): Behind's is the backdrop.
fn blended_colour(mode: u32, cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    if mode == 0u {
        return cs;
    }
    if mode == 18u {
        return cb;
    }
    if mode == 14u || mode == 15u || mode == 16u || mode == 17u {
        return blend_rgb(mode, cb, cs);
    }
    return vec3<f32>(
        blend_channel(mode, cb.r, cs.r),
        blend_channel(mode, cb.g, cs.g),
        blend_channel(mode, cb.b, cs.b)
    );
}

// `Paint::over` in blend.rs: the alpha lock (shape.z: 0 off, 1 on, 2 reverse) around `unlocked`.
fn composite(base: u32, opacity: f32) -> vec4<f32> {
    let lock = u32(p.shape.z);
    if p.flags.w == 1u || lock == 0u {
        return unlocked(base, opacity);
    }
    let pb = vec3<f32>(f32(base & 255u), f32((base >> 8u) & 255u), f32((base >> 16u) & 255u));
    let a = f32((base >> 24u) & 255u);
    if lock == 1u {
        if a <= 0.0 {
            return vec4<f32>(pb, a);
        }
        let cb = pb / a;
        let bl = blended_colour(p.batch.y, cb, p.ink.xyz / 255.0);
        return vec4<f32>((cb * (1.0 - opacity) + bl * opacity) * a, a);
    }
    let o = unlocked(base, opacity);
    let e = 1.0 - a / 255.0;
    let f = 1.0 - e;
    return vec4<f32>(pb, a) * f + o * e;
}

fn unlocked(base: u32, opacity: f32) -> vec4<f32> {
    let r = f32(base & 255u);
    let g = f32((base >> 8u) & 255u);
    let b = f32((base >> 16u) & 255u);
    let a = f32((base >> 24u) & 255u);
    let pb = vec3<f32>(r, g, b);
    let k = 1.0 - opacity;

    if p.flags.w == 1u {
        if p.flags.z == 1u {
            let cap = 255.0 * k;
            if a <= cap { return vec4<f32>(pb, a); }
            if a <= 0.0 { return vec4<f32>(0.0); }
            return vec4<f32>(pb * (cap / a), cap);
        }
        return vec4<f32>(pb * k, a * k);
    }

    let mode = p.batch.y;
    let ink = p.ink.xyz;
    if mode == 0u {
        if p.flags.z == 1u {
            return vec4<f32>(ink * opacity, 255.0 * opacity);
        }
        return vec4<f32>(pb * k + ink * opacity, a * k + 255.0 * opacity);
    }
    if mode == 18u {
        let w = opacity * (1.0 - a / 255.0);
        return vec4<f32>(pb + ink * w, a + 255.0 * w);
    }

    let ab = a / 255.0;
    let cs = ink / 255.0;
    var cb = cs;
    if a > 0.0 {
        cb = pb / a;
    }
    let blended = blended_colour(mode, cb, cs);
    let under = (1.0 - ab) * opacity;
    let both = opacity * ab * 255.0;
    let out_rgb = ink * under + pb * k + blended * both;
    return vec4<f32>(out_rgb, a * k + 255.0 * opacity);
}
