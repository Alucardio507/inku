// The perceptual colour effects (`effects::perceptual`), a thread per pixel, worked in OKLab /
// OKLCH (`oklab.wgsl`) so a hue turn or a tint keeps the brightness the eye sees, and a colour
// pushed out of sRGB loses chroma instead of shifting hue.
// g.x = which effect:
//   0 Hue / saturation: g.y = model (0 OKLCH, 1 HSL, 2 colourise);
//     f0 = (hue shift in radians, saturation, lightness, vibrance); c0 = colourise colour (OKLab)
//   1 Selective colour: g.y = show the selection, g.z = everything else turns grey;
//     f0 = (hue in radians, half range, softness, grey amount); f1 = (hue shift, saturation, lightness)
//   2 Colour balance: f0 = (strength, shadows/highlights exponent); c0, c1, c2 = shadows, midtones,
//     highlights tints (OKLab); c3 = white balance gains (linear sRGB)
//   3 Levels: g.y = channel (0 lightness, 1 RGB, 2 red, 3 green, 4 blue);
//     f0.xyz = input blacks, f1.xyz = input whites, f2 = (1 / gamma, output black, output white)
//   4 Gradient map: g.y = colours (2..5), g.z = blend space (0 OKLab, 1 OKLCH, 2 sRGB),
//     g.w = map by luma (bit 0) | reverse (bit 1) | keep the lightness (bit 2);
//     f0 = (amount, shift); c0.. = the colours (OKLab, or sRGB for space 2)
//   5 Black & white: f0 = (amount, toning); f1 = (reds, yellows, greens, cyans), f2.xy = (blues,
//     magentas); c0 = the toning colour (OKLab)

const HUE_STEP: f32 = 1.0471975511965976; // (60°)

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
    let hp = (h - 360.0 * floor(h / 360.0)) / 60.0;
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
    return rgb + vec3<f32>(l - c * 0.5);
}

// Lightness pushed towards white (t > 0) or black (t < 0).
fn lighten(l: f32, t: f32) -> f32 {
    if (t >= 0.0) {
        return l + (1.0 - l) * t;
    }
    return l * (1.0 + t);
}

// The shortest turn from angle `a` to angle `b`, in radians (-PI..PI).
fn turn(a: f32, b: f32) -> f32 {
    let d = b - a;
    return d - TAU * floor((d + PI) / TAU);
}

fn hue_sat(c: vec3<f32>) -> vec3<f32> {
    let f = op.f[0];
    if (op.g.y == 1u) {
        let hsl = rgb_to_hsl(c);
        var s = clamp(hsl.y * (1.0 + f.y), 0.0, 1.0);
        s = clamp(s * (1.0 + f.w * (1.0 - s)), 0.0, 1.0);
        return hsl_to_rgb(hsl.x + degrees(f.x), s, lighten(hsl.z, f.z));
    }
    let lch = lab_to_lch(lin_to_oklab(srgb_to_lin(c)));
    var out = vec3<f32>(lighten(lch.x, f.z), 0.0, 0.0);
    if (op.g.y == 2u) {
        // Colourise: the colour's hue and chroma, the pixel's lightness.
        let tint = lab_to_lch(op.c[0].xyz);
        out = vec3<f32>(out.x, tint.y * max(1.0 + f.y, 0.0), tint.z);
    } else {
        // Vibrance boosts (or mutes) the dull colours most, leaving the vivid ones.
        let dull = 1.0 - clamp(lch.y / 0.25, 0.0, 1.0);
        let chroma = lch.y * max(1.0 + f.y, 0.0) * max(1.0 + f.w * dull, 0.0);
        out = vec3<f32>(out.x, chroma, lch.z + f.x);
    }
    return lin_to_srgb(fit_lin(lch_to_lab(out)));
}

fn selective(c: vec3<f32>) -> vec3<f32> {
    let f = op.f[0];
    let lch = lab_to_lch(lin_to_oklab(srgb_to_lin(c)));
    // How much this pixel is the chosen colour: near its hue, and a colour at all (greys have
    // no hue to speak of).
    let off = abs(turn(f.x, lch.z));
    let near = 1.0 - smoothstep(f.y, f.y + max(f.z, 1e-4), off);
    let chosen = near * smoothstep(0.01, 0.045, lch.y);
    if (op.g.y != 0u) {
        return vec3<f32>(chosen);
    }
    let g = op.f[1];
    var out = vec3<f32>(
        lighten(lch.x, g.z * chosen),
        lch.y * max(1.0 + g.y * chosen, 0.0),
        lch.z + g.x * chosen);
    if (op.g.z != 0u) {
        out.y = out.y * (1.0 - f.w * (1.0 - chosen));
    }
    return lin_to_srgb(fit_lin(lch_to_lab(out)));
}

fn balance(c: vec3<f32>) -> vec3<f32> {
    let lin = srgb_to_lin(c) * op.c[3].xyz;
    let lab = lin_to_oklab(lin);
    let t = pow(clamp(lab.x, 0.0, 1.0), op.f[0].y);
    let ws = (1.0 - t) * (1.0 - t);
    let wh = t * t;
    let wm = 2.0 * t * (1.0 - t);
    let shift = (op.c[0].yz * ws + op.c[1].yz * wm + op.c[2].yz * wh) * op.f[0].x;
    return lin_to_srgb(fit_lin(vec3<f32>(lab.x, lab.yz + shift)));
}

fn level(x: f32, k: u32) -> f32 {
    let lo = op.f[0][k];
    let hi = op.f[1][k];
    let t = pow(clamp((x - lo) / max(hi - lo, 1e-4), 0.0, 1.0), op.f[2].x);
    return op.f[2].y + (op.f[2].z - op.f[2].y) * t;
}

fn levels_of(c: vec3<f32>) -> vec3<f32> {
    switch op.g.y {
        case 0u: {
            let lab = lin_to_oklab(srgb_to_lin(c));
            return lin_to_srgb(fit_lin(vec3<f32>(level(lab.x, 0u), lab.yz)));
        }
        case 1u: {
            return vec3<f32>(level(c.x, 0u), level(c.y, 1u), level(c.z, 2u));
        }
        default: {
            var o = c;
            let k = op.g.y - 2u;
            o[k] = level(c[k], k);
            return o;
        }
    }
}

// The gradient's colour at `t` (0..1), as an OKLab colour (or sRGB for space 2).
fn gradient_at(t: f32) -> vec3<f32> {
    let n = clamp(op.g.y, 2u, 5u);
    let x = clamp(t, 0.0, 1.0) * f32(n - 1u);
    let k = min(u32(x), n - 2u);
    let u = x - f32(k);
    let a = op.c[k].xyz;
    let b = op.c[k + 1u].xyz;
    if (op.g.z == 1u) {
        let p = lab_to_lch(a);
        let q = lab_to_lch(b);
        // (A grey has no hue: it takes the other end's.)
        var ha = p.z;
        var hb = q.z;
        if (p.y < 0.01) { ha = hb; }
        if (q.y < 0.01) { hb = ha; }
        return lch_to_lab(vec3<f32>(mix(p.x, q.x, u), mix(p.y, q.y, u), ha + turn(ha, hb) * u));
    }
    return mix(a, b, u);
}

fn gradient(c: vec3<f32>) -> vec3<f32> {
    let lab = lin_to_oklab(srgb_to_lin(c));
    var t = lab.x;
    if ((op.g.w & 1u) != 0u) {
        t = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
    }
    t = t + op.f[0].y;
    if ((op.g.w & 2u) != 0u) {
        t = 1.0 - t;
    }
    let g = gradient_at(t);
    var out = vec3<f32>(0.0);
    if (op.g.z == 2u) {
        out = g;
        if ((op.g.w & 4u) != 0u) {
            let gl = lin_to_oklab(srgb_to_lin(g));
            out = lin_to_srgb(fit_lin(vec3<f32>(lab.x, gl.yz)));
        }
    } else {
        var gl = g;
        if ((op.g.w & 4u) != 0u) {
            gl.x = lab.x;
        }
        out = lin_to_srgb(fit_lin(gl));
    }
    return mix(c, out, op.f[0].x);
}

// Black & white: each of the six hue filters' share at hue `h`, they add up to one.
fn mono(c: vec3<f32>) -> vec3<f32> {
    let lab = lin_to_oklab(srgb_to_lin(c));
    let lch = lab_to_lch(lab);
    // (The OKLCH hues of sRGB red, yellow, green, cyan, blue and magenta.)
    var centres = array<f32, 7>(0.5097, 1.9163, 2.4870, 3.4000, 4.6094, 5.7317, 0.5097 + TAU);
    var gains = array<f32, 7>(op.f[1].x, op.f[1].y, op.f[1].z, op.f[1].w, op.f[2].x, op.f[2].y, op.f[1].x);
    var h = lch.z - TAU * floor(lch.z / TAU);
    if (h < centres[0]) { h = h + TAU; }
    var gain = 0.0;
    for (var k = 0; k < 6; k++) {
        if (h >= centres[k] && h <= centres[k + 1]) {
            let u = (h - centres[k]) / (centres[k + 1] - centres[k]);
            gain = mix(gains[k], gains[k + 1], u);
        }
    }
    let l = clamp(lab.x + lch.y * gain * 1.5, 0.0, 1.0);
    // Toning: the colour's hue, strongest in the midtones, none in black or white.
    let tone = op.c[0].yz * op.f[0].y * 4.0 * l * (1.0 - l);
    let grey = vec3<f32>(l, tone);
    let out = mix(lab, grey, op.f[0].x);
    return lin_to_srgb(fit_lin(out));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let p = mips[i];
    let s = px_straight(p);
    if (s.w <= 0.0) {
        dst[i] = p;
        return;
    }
    var c = s.xyz;
    switch op.g.x {
        case 0u: { c = hue_sat(c); }
        case 1u: { c = selective(c); }
        case 2u: { c = balance(c); }
        case 3u: { c = levels_of(c); }
        case 4u: { c = gradient(c); }
        default: { c = mono(c); }
    }
    dst[i] = px_pack(c, s.w);
}
