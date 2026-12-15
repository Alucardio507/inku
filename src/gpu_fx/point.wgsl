struct Fx {
    head: vec4<u32>,   // x = mode, y = width, z = pixel count, w = per-mode word
    f0: vec4<f32>,
    f1: vec4<f32>,
    c0: vec4<f32>,
    c1: vec4<f32>,
}
@group(0) @binding(0) var<storage, read_write> px: array<u32>;
@group(0) @binding(1) var<uniform> fx: Fx;
@group(0) @binding(2) var<storage, read> lut: array<f32>;

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.x, max(c.y, c.z));
    let mn = min(c.x, min(c.y, c.z));
    let l = (mx + mn) * 0.5;
    let d = mx - mn;
    if (d <= 1e-6) {
        return vec3<f32>(0.0, 0.0, l);
    }
    let s = min(d / max(1.0 - abs(2.0 * l - 1.0), 1e-6), 1.0);
    var h = 0.0;
    if (mx == c.x) {
        let t = (c.y - c.z) / d;
        h = t - 6.0 * floor(t / 6.0);
    } else if (mx == c.y) {
        h = (c.z - c.x) / d + 2.0;
    } else {
        h = (c.x - c.y) / d + 4.0;
    }
    return vec3<f32>(h * 60.0, s, l);
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> vec3<f32> {
    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let hh = h - 360.0 * floor(h / 360.0);
    let hp = hh / 60.0;
    let x = c * (1.0 - abs((hp - 2.0 * floor(hp / 2.0)) - 1.0));
    var rgb = vec3<f32>(c, 0.0, x);
    let k = u32(hp);
    if (k == 0u) {
        rgb = vec3<f32>(c, x, 0.0);
    } else if (k == 1u) {
        rgb = vec3<f32>(x, c, 0.0);
    } else if (k == 2u) {
        rgb = vec3<f32>(0.0, c, x);
    } else if (k == 3u) {
        rgb = vec3<f32>(0.0, x, c);
    } else if (k == 4u) {
        rgb = vec3<f32>(x, 0.0, c);
    }
    let m = l - c * 0.5;
    return rgb + vec3<f32>(m);
}

fn mix3(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return a + (b - a) * t;
}

fn smooth01(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// `effects::lerp_pixel`: premultiplied bytes mixed, rounded, kept valid.
fn lerp_px(a: u32, b: u32, t: f32) -> u32 {
    var o = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k++) {
        let x = f32((a >> (8u * k)) & 255u);
        let y = f32((b >> (8u * k)) & 255u);
        o[k] = u32(clamp(floor(x + (y - x) * t + 0.5), 0.0, 255.0));
    }
    return min(o.x, o.w) | (min(o.y, o.w) << 8u) | (min(o.z, o.w) << 16u) | (o.w << 24u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= fx.head.z) { return; }
    let p = px[i];
    let w = max(fx.head.y, 1u);
    let x = i % w;
    let y = i / w;
    let s = straight(p);
    let a = f32(s.w) / 255.0;
    let c = vec3<f32>(f32(s.x), f32(s.y), f32(s.z)) / 255.0;
    let mode = fx.head.x;
    var result = p;

    if (mode == 1u) {
        // Invert on premultiplied bytes: c + (alpha - 2c) * amount, exact at 100% and its own
        // inverse. f0 = (amount, red, green, blue)
        let rgb = vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u));
        let af = f32(p >> 24u);
        let t = vec3<f32>(fx.f0.y, fx.f0.z, fx.f0.w) * fx.f0.x;
        let o = clamp(rgb + (vec3<f32>(af) - rgb * 2.0) * t, vec3<f32>(0.0), vec3<f32>(af));
        let q = vec3<u32>(floor(o + vec3<f32>(0.5)));
        result = q.x | (q.y << 8u) | (q.z << 16u) | (p & 0xff000000u);
    } else if (mode == 2u) {
        // Brightness / contrast / gamma through the per-byte lookup table.
        if (s.w != 0u) {
            result = premul(vec3<u32>(b8(lut[s.x]), b8(lut[s.y]), b8(lut[s.z])), s.w);
        }
    } else if (mode == 3u) {
        // Posterise: f0.x = levels - 1
        let n = fx.f0.x;
        result = from_f(floor(c * n + vec3<f32>(0.5)) / n, a);
    } else if (mode == 4u) {
        // Threshold: f0 = (level, half softness), c0 = dark, c1 = light
        let l = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        var t = 0.0;
        if (fx.f0.y <= 0.0) {
            if (l >= fx.f0.x) { t = 1.0; }
        } else {
            t = smoothstep(fx.f0.x - fx.f0.y, fx.f0.x + fx.f0.y, l);
        }
        let dark = fx.c0.xyz;
        let light = fx.c1.xyz;
        result = from_f(dark + (light - dark) * t, a);
    } else if (mode == 5u) {
        // Hue / saturation / lightness: f0 = (hue degrees, saturation, lightness)
        if (s.w != 0u) {
            let hsl = rgb_to_hsl(c);
            let s1 = clamp(hsl.y * (1.0 + fx.f0.y), 0.0, 1.0);
            var l1 = hsl.z * (1.0 + fx.f0.z);
            if (fx.f0.z >= 0.0) {
                l1 = hsl.z + (1.0 - hsl.z) * fx.f0.z;
            }
            result = from_f(hsl_to_rgb(hsl.x + fx.f0.x, s1, l1), a);
        }
    } else if (mode == 6u) {
        // Gradient map: c0 = shadows, c1 = midtones, f1 = highlights, f0.x = amount
        let l = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        var g = mix3(fx.c1.xyz, fx.f1.xyz, (l - 0.5) * 2.0);
        if (l < 0.5) {
            g = mix3(fx.c0.xyz, fx.c1.xyz, l * 2.0);
        }
        result = from_f(mix3(c, g, fx.f0.x), a);
    } else if (mode == 7u) {
        // Vignette: f0 = (amount, inner, width), f1 = (centre x, y, half width, half height),
        // head.w = the colour (r, g, b bytes)
        if (s.w != 0u) {
            let dx = (f32(x) - fx.f1.x) / fx.f1.z;
            let dy = (f32(y) - fx.f1.y) / fx.f1.w;
            let d = sqrt(dx * dx + dy * dy) / 1.4142135;
            let t = smooth01(fx.f0.y - fx.f0.z, fx.f0.y + fx.f0.z, d) * fx.f0.x;
            let k = fx.head.w;
            let tint = premul(vec3<u32>(k & 255u, (k >> 8u) & 255u, (k >> 16u) & 255u), s.w);
            result = lerp_px(p, tint, t);
        }
    } else if (mode == 8u) {
        // Palette: lut = 16 Bayer thresholds, then head.w colours (r, g, b, 0..255);
        // f0.x = dither spread. Nearest colour as the eye weighs it, first one on a tie.
        if (s.w != 0u) {
            let bias = (lut[(y % 4u) * 4u + x % 4u] - 0.5) * fx.f0.x;
            let cc = vec3<f32>(f32(s.x), f32(s.y), f32(s.z)) + vec3<f32>(bias);
            var best = 0u;
            var best_d = 3.4e38;
            for (var k = 0u; k < fx.head.w; k++) {
                let q = vec3<f32>(lut[16u + k * 3u], lut[17u + k * 3u], lut[18u + k * 3u]) - cc;
                let dist = 2.0 * q.x * q.x + 4.0 * q.y * q.y + 3.0 * q.z * q.z;
                if (dist < best_d) {
                    best = k;
                    best_d = dist;
                }
            }
            let o = 16u + best * 3u;
            let q = vec3<u32>(floor(vec3<f32>(lut[o], lut[o + 1u], lut[o + 2u]) + vec3<f32>(0.5)));
            result = premul(min(q, vec3<u32>(255u)), s.w);
        }
    } else if (mode == 9u) {
        // Noise: f0 = (amount 0..255, monochrome, grain size, seed)
        let pa = p >> 24u;
        if (pa != 0u) {
            let size = max(u32(fx.f0.z), 1u);
            let gx = x / size;
            let gy = y / size;
            let salt = u32(fx.f0.w) * 7u;
            let af = f32(pa);
            var o = vec3<u32>(0u);
            for (var k = 0u; k < 3u; k++) {
                var ch = k;
                if (fx.f0.y != 0.0) { ch = 0u; }
                let d = (unit(hash3(gx, gy, salt + ch)) * 2.0 - 1.0) * fx.f0.x;
                let b = f32((p >> (8u * k)) & 255u);
                o[k] = u32(clamp(floor(b + d * af / 255.0 + 0.5), 0.0, af));
            }
            result = o.x | (o.y << 8u) | (o.z << 16u) | (pa << 24u);
        }
    } else if (mode == 10u) {
        // Alpha threshold: head.w = level byte | remove above (bit 8) | make solid (bit 9)
        let level = fx.head.w & 255u;
        var gone = s.w < level;
        if ((fx.head.w & 256u) != 0u) { gone = s.w > level; }
        if (gone) {
            result = 0u;
        } else if ((fx.head.w & 512u) != 0u && s.w != 0u) {
            result = s.x | (s.y << 8u) | (s.z << 16u) | 0xff000000u;
        }
    }
    px[i] = result;
}
