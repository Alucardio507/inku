struct U {
    a: vec4<f32>,      // background size (px), time, layout phase
    b: vec4<f32>,      // blob size, warp, edge glow, depth
    c: vec4<f32>,      // widget px per background px (x, y), screen px per canvas px, corner radius (canvas px)
    m: vec4<f32>,      // screen -> canvas: linear part
    d: vec4<f32>,      // screen -> canvas: offset (x, y); canvas half size (x, y)
    glow: vec4<f32>,   // 0 glow .. 1 shadow, zoomed-out boost, theme hue A (OKLab a, b)
    e: vec4<f32>,      // glow y offset, hue B a, sigma (screen px), hue B b
    base: vec4<f32>,   // OKLab
    pal: array<vec4<f32>, 8>, // OKLab
    blob: array<vec4<f32>, 8>, // each blob's centre (x, y) and radius this frame
    warp: array<vec4<f32>, 2>, // the warp's phases this frame: (x1, y1, x2, y2), (x3, y3, -, -)
};
@group(0) @binding(0) var<uniform> u: U;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// Signed distance (screen px) from a screen point to the canvas's rounded rectangle.
fn canvas_distance(s: vec2<f32>) -> f32 {
    let c = vec2<f32>(u.m.x * s.x + u.m.z * s.y, u.m.y * s.x + u.m.w * s.y) + u.d.xy;
    let r = u.c.w;
    let q = abs(c - u.d.zw) - u.d.zw + r;
    return (length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r) * u.c.z;
}

// OKLab -> sRGB-encoded (linear channels clamped: the palette is already in gamut).
fn srgb(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    let c = clamp(vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s), vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let res = u.a.xy; let t = u.a.z;
    let warp = u.b.y; let rim_k = u.b.z; let depth = u.b.w;
    let aspect = res.x / res.y;
    let p = (pos.xy / res - 0.5) * vec2<f32>(aspect, 1.0);
    // Warp the space: every shape wobbles like wax in a lamp. (Each pass's phases are the same
    // for every pixel: worked out once per frame, `paths` in backdrop.rs.)
    let ph = array<vec2<f32>, 3>(u.warp[0].xy, u.warp[0].zw, u.warp[1].xy);
    var q = p;
    for (var i = 0; i < 3; i++) {
        let k = f32(i) + 1.0;
        q += warp * 0.1 / k * vec2<f32>(sin(q.y * 3.1 * k + ph[i].x), sin(q.x * 2.7 * k + ph[i].y));
    }
    // Metaballs: big blobs whose slow sine paths span the whole window (their places and sizes
    // come per frame, `paths`). The layout phase moves continuously, so a new drawing makes them
    // travel, never jump.
    // Colours are mixed in OKLab: two colours meet in a clean blend, never a muddy grey.
    var acc = vec3<f32>(0.0);
    var tot = 0.0;
    for (var i = 0; i < 8; i++) {
        let b = u.blob[i];
        let x = b.z / (length(q - b.xy) + 0.02);
        let w = x * x * x;
        acc += u.pal[i].xyz * w;
        tot += w;
    }
    var lab = mix(u.base.xyz, acc / tot, smoothstep(0.3, 2.0, tot));
    // Light from the field, on perceptual lightness: lit cores, shaded valleys, and a soft
    // brighter, slightly richer seam where blobs merge.
    let core = smoothstep(0.5, 8.0, tot);
    lab.x *= 1.0 + depth * 0.3 * (core - 0.45);
    let l = log(tot / 1.3) * 2.6;
    let rim = rim_k * exp(-(l * l)) * 0.5;
    lab = vec3<f32>(lab.x + rim * 0.1, lab.yz * (1.0 + rim * 0.3));
    // Calm corners.
    lab.x *= 1.0 - 0.18 * dot(p, p);
    // The canvas's glow / shadow outside its rounded rectangle, as a lightness step sized to
    // the background under it, so it reads the same everywhere: a light glow stays faint on
    // near-black (a little light shows a lot there), a shadow deepens the brighter the
    // background gets. Its profile is a light's, not a band's: a soft core plus a long halo
    // that thins out like scattered light (~1/x^3) instead of stopping, so it never has an edge.
    let screen = pos.xy * u.c.xy - vec2<f32>(0.0, u.e.x);
    let x = max(canvas_distance(screen), 0.0) / u.e.z;
    let halo = pow(1.0 + x * x * 0.2, -1.5);
    // (and it breathes a little along the edge, so it is not one even ring)
    let seed = u.a.w;
    let breathe = 0.88 + 0.12 * sin(dot(screen, vec2<f32>(0.0029, -0.0021)) - t * 1.3 + seed * 2.0);
    let g = (0.4 * exp(-1.1 * x * x) + 0.6 * halo) * breathe * u.glow.y;
    let k = u.glow.x;
    let lift = mix(0.05, 0.12, smoothstep(0.08, 0.45, lab.x));
    let sink = mix(0.07, 0.2, smoothstep(0.5, 0.85, lab.x));
    lab.x = clamp(lab.x + g * mix(lift, -sink, k), 0.0, 1.0);
    // Its colour is not uniform: two theme hues slide along it, slowly.
    let gg = min(g, 1.0);
    let wob = 0.5 + 0.5 * sin(dot(screen, vec2<f32>(0.0042, 0.0031)) + t * 1.7 + seed);
    let hue = mix(u.glow.zw, u.e.yw, wob);
    lab = vec3<f32>(lab.x, mix(lab.yz * (1.0 - gg * mix(0.3, 0.05, k)), hue, gg * 0.45));
    // (No dither noise: the picture is half floats, so GSK's upscale interpolates exact values
    // and only the screen's own last rounding is left. Noise at 1/10 scale would be blotches.)
    return vec4<f32>(srgb(lab), 1.0);
}
