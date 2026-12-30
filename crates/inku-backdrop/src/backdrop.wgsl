struct U {
    a: vec4<f32>,      // background size (px), time, layout phase
    b: vec4<f32>,      // blob size, warp, edge glow, depth
    c: vec4<f32>,      // widget px per background px (x, y), screen px per canvas px, corner radius (canvas px)
    m: vec4<f32>,      // screen -> the world: how it is turned (see `world`)
    d: vec4<f32>,      // world -> canvas: offset (x, y); canvas half size (x, y)
    glow: vec4<f32>,   // shadow size (1 = full), glow strength, theme hue A (OKLab a, b)
    e: vec4<f32>,      // how strongly the border's colours go on, hue B a, glow sigma (screen px), hue B b
    base: vec4<f32>,   // OKLab
    pal: array<vec4<f32>, 8>, // OKLab
    blob: array<vec4<f32>, 8>, // each blob's centre (x, y), radius and how soft its middle is this frame
    warp: array<vec4<f32>, 2>, // the warp's phases this frame: (x1, y1, x2, y2), (x3, y3, how far zoomed out 0..1, -)
    edge: array<vec4<f32>, 16>, // the drawing's colours around its border (OKLab, opacity), see `EDGES`
    wake: array<vec4<f32>, 44>, // where the pointer has stirred it (wake.wgsl)
    was: vec4<f32>,            // where the canvas was in the last frame: as `d.xy`, `c.z` (0 = there was none)
    was_m: vec4<f32>,          // and as `m`
    sound: Heard,              // what the sound does (sound.wgsl); all 0 = nothing
};
@group(0) @binding(0) var<uniform> u: U;

// The world: the screen as it would be were the canvas not turned (or mirrored). All of the background is
// drawn in it, so that turning the view turns everything at once, as a camera does. (px, about
// the window's middle.)
fn world(s: vec2<f32>) -> vec2<f32> {
    let mid = 0.5 * u.a.xy * u.c.xy;
    return mid + turned(s - mid);
}

// A direction on screen, in the world; and a place in the world, on screen.
fn turned(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(u.m.x * v.x + u.m.z * v.y, u.m.y * v.x + u.m.w * v.y);
}
fn on_screen(s: vec2<f32>) -> vec2<f32> {
    let mid = 0.5 * u.a.xy * u.c.xy;
    let v = s - mid;
    return mid + vec2<f32>(u.m.x * v.x + u.m.y * v.y, u.m.z * v.x + u.m.w * v.y);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// `ab` made as colourful as the colours it was mixed from (`c`: their mean chroma): mixing
// opposite hues otherwise leaves a dirty grey between them. Capped, so no hue is made up.
fn clean(ab: vec2<f32>, c: f32, most: f32) -> vec2<f32> {
    return ab * clamp(c / max(length(ab), 1e-4), 1.0, most);
}

// The drawing's border colour nearest to a place (OKLab, opacity), `away` px off the canvas:
// all of the border's colours, weighted by closeness, melting together further out as light does.
fn edge_colour(s: vec2<f32>, away: f32) -> vec4<f32> {
    let full = u.d.zw * 2.0;
    let c = clamp(s / u.c.z + u.d.xy, vec2<f32>(0.0), full);
    let soft = (0.14 + 0.3 * u.warp[1].z) * max(max(full.x, full.y), 1.0) + 0.6 * away / u.c.z;
    var acc = vec4<f32>(0.0);
    var tot = 0.0;
    for (var i = 0; i < 16; i++) {
        let t = f32(i % 4) * 0.25;
        var at = vec2<f32>(t, 0.0);
        switch i / 4 {
            case 1: { at = vec2<f32>(1.0, t); }
            case 2: { at = vec2<f32>(1.0 - t, 1.0); }
            case 3: { at = vec2<f32>(0.0, 1.0 - t); }
            default: {}
        }
        let v = (c - at * full) / soft;
        let q = 1.0 + dot(v, v);
        let w = 1.0 / (q * q * q);
        acc += vec4<f32>(u.edge[i].xyz * u.edge[i].w, u.edge[i].w) * w;
        tot += w;
    }
    return vec4<f32>(acc.xyz / max(acc.w, 1e-5), acc.w / tot);
}

// Signed distance (screen px) from a place to the canvas's rounded rectangle.
fn canvas_distance(s: vec2<f32>) -> f32 {
    let c = s / u.c.z + u.d.xy;
    let r = u.c.w;
    let q = abs(c - u.d.zw) - u.d.zw + r;
    return (length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r) * u.c.z;
}

// OKLab -> linear sRGB (outside 0..1: no screen shows it).
fn linear(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;
    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;
    return vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s);
}

// How much of a colour (`ab`, at the lightness `l`) a screen can show, 0..1.
// (Every channel of `linear` is a cubic in that: worked out once, looking at one more amount costs next to nothing. This is in
// every pass many times over, and what the shaders are in size and registers is what they cost.)
fn showable(l: f32, ab: vec2<f32>) -> f32 {
    let m = vec3<f32>(dot(ab, vec2<f32>(0.3963377774, 0.2158037573)), dot(ab, vec2<f32>(-0.1055613458, -0.0638541728)), dot(ab, vec2<f32>(-0.0894841775, -1.2914855480)));
    let to_rgb = mat3x3<f32>(4.0767416621, -1.2684380046, -0.0041960863, -3.3077115913, 2.6097574011, -0.7034186147, 0.2309699292, -0.3413193965, 1.7076147010);
    let one = 3.0 * l * l * (to_rgb * m);
    let two = 3.0 * l * (to_rgb * (m * m));
    let three = to_rgb * (m * m * m);
    // (By how much it is past what a screen shows, < 0 = within.)
    var past = vec2<f32>(abs(l * l * l - 0.5) - 0.502, 0.0);
    let all = abs(l * l * l + one + two + three - 0.5);
    past.y = max(all.x, max(all.y, all.z)) - 0.502;
    if past.y <= 0.0 {
        return 1.0;
    }
    var from_ = 0.0;
    var wide = 1.0;
    for (var i = 0; i < 8; i++) {
        wide *= 0.5;
        let x = from_ + wide;
        let c = abs(((three * x + two) * x + one) * x + l * l * l - 0.5);
        let v = max(c.x, max(c.y, c.z)) - 0.502;
        if v <= 0.0 {
            from_ = x;
            past.x = v;
        } else {
            past.y = v;
        }
    }
    // (Straight between the last two: in steps each would show as a band.)
    return from_ + wide * clamp(past.x / (past.x - past.y), 0.0, 1.0);
}

// OKLab -> sRGB-encoded (linear channels clamped: the palette is already in gamut).
fn srgb(lab: vec3<f32>) -> vec3<f32> {
    let c = clamp(linear(lab), vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3<f32>(0.0031308));
}

// Shade that stays in the palette: the same colour, darker and a little richer instead of greyer (its hue goes a hair
// towards violet-blue, or orange and yellow would look brown). `k`: how much, 0..1.
// What has no colour takes a trace of the bass's ink.
fn deepen(lab: vec3<f32>, k: f32) -> vec3<f32> {
    if k < 0.002 {
        return lab;
    }
    let c = length(lab.yz);
    // (What is dark already only gets darker: made richer, every trace of a colour in it would come out.)
    let room = smoothstep(0.46, 0.64, lab.x);
    let ink = u.sound.inks[0].yz;
    let coloured = smoothstep(0.02, 0.06, length(ink));
    let has = smoothstep(0.015, 0.06, c);
    var own = lab.yz;
    if room * has > 0.0 {
        let hue = atan2(lab.z, lab.y);
        let to = -1.25 - hue;
        let turn = clamp(to - 6.2831853 * floor(to / 6.2831853 + 0.5), -1.0, 1.0) * min(0.5 * k, 0.12) * room * has;
        own = c * vec2<f32>(cos(hue + turn), sin(hue + turn));
    }
    let l = lab.x * (1.0 - mix(0.85, 0.62, room * has) * k);
    // (Its own colour and a little on top: with no shade nothing may change, or the shade would have an edge.)
    let more = 0.20 * k * room * mix(coloured * ink / max(length(ink), 1e-4), own / max(c, 1e-4), has);
    let full = own * (1.0 + (0.35 * room - 0.4 * (1.0 - room)) * k) + more;
    // (As rich as a screen can show it, no richer: past that the hue would go.)
    let want = length(full);
    let ab = full / max(want, 1e-5);
    return vec3<f32>(l, ab * want * showable(l, ab * want));
}

// `ink` laid over a colour. Where that makes it darker it goes there through deeper colours, not through mud.
fn laid(under: vec3<f32>, ink: vec3<f32>, k: f32) -> vec3<f32> {
    let over = mix(under, ink, k);
    let darker = max(under.x - over.x, 0.0) / max(under.x, 0.05);
    let deep = deepen(under, min(darker, 0.6));
    return mix(over, vec3<f32>(over.x, deep.yz), smoothstep(0.0, 0.05, darker) * (1.0 - k * k) * smoothstep(0.46, 0.64, under.x));
}

// How much shade the canvas throws at a place, lit from above, as two: a tight one that sets the canvas
// down and a wide soft one that lifts it.
fn canvas_shade(s: vec2<f32>) -> f32 {
    let size = u.glow.x;
    let near = max(canvas_distance(s - turned(vec2<f32>(0.0, 4.0 * size))), 0.0) / (16.0 * size);
    let far = max(canvas_distance(s - turned(vec2<f32>(0.0, 18.0 * size))), 0.0) / (80.0 * size);
    return 1.0 - (1.0 - 0.18 * exp(-near * near)) * (1.0 - 0.10 * pow(1.0 + far * far, -2.0));
}

// The background with that shade on it: where it can show one, on the dark there is a glow instead (`look`).
fn shaded(lab: vec3<f32>, shade: f32) -> vec3<f32> {
    return deepen(lab, shade * smoothstep(0.26, 0.38, lab.x));
}

// The background at a place (background px), in OKLab, without the canvas's shade.
fn look(at: vec2<f32>) -> vec3<f32> {
    let res = u.a.xy; let t = u.a.z;
    let warp = u.b.y; let rim_k = u.b.z; let depth = u.b.w;
    let aspect = res.x / res.y;
    let p = (at / res - 0.5) * vec2<f32>(aspect, 1.0);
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
    var chroma = 0.0;
    for (var i = 0; i < 8; i++) {
        let b = u.blob[i];
        let x = b.z / (length(q - b.xy) + 0.02 + b.w);
        let w = x * x * x;
        acc += u.pal[i].xyz * w;
        chroma += length(u.pal[i].yz) * w;
        tot += w;
    }
    var lab = mix(u.base.xyz, vec3<f32>(acc.x, clean(acc.yz, chroma, 1.8)) / tot, smoothstep(0.3, 2.0, tot));
    // The canvas is one more blob, in the colours of the drawing's border beside it: the others
    // run into it and pull it along, so what is around the canvas is part of the same fluid.
    let screen = at * u.c.xy;
    let away = max(canvas_distance(screen), 0.0);
    let zoomed_out = u.warp[1].z;
    // (It reaches about as far as the canvas is big: zoomed out it would be a patch around a dot.)
    let window = 0.34 * min(res.x * u.c.x, res.y * u.c.y);
    let canvas = (1.6 + 1.2 * zoomed_out) * min(u.d.z, u.d.w) * u.c.z;
    let full_reach = window * canvas / sqrt(window * window + canvas * canvas) + 1.0;
    // Lobes swell and sink along it (they sit on the canvas, so a pan or zoom takes them along).
    // They go by the direction from the canvas (`toward` stays within a unit circle, under one wave
    // across): by the distance they would repeat, visibly so when zoomed out.
    let on = (screen / u.c.z + u.d.xy - u.d.zw) / max(min(u.d.z, u.d.w), 0.5);
    let toward = on / sqrt(1.0 + dot(on, on));
    let lobes = sin(toward.x * 2.3 + toward.y * 1.1 + ph[0].x * 2.0) + sin(toward.y * 2.6 - toward.x * 1.3 + ph[1].y * 2.0);
    let reach = full_reach * (1.0 + 0.22 * lobes);
    // It wobbles as the blobs do, by the same warp: not at all at the border, more further out.
    let sway = (q - p) * res.y * u.c.y * (full_reach / window) * smoothstep(0.0, 1.0, away / full_reach);
    let out = max(canvas_distance(screen + sway), 0.0);
    let own = edge_colour(screen + sway, out);
    let y = reach / (out + 0.25 * reach);
    let pull = y * y * y * own.w;
    // (A blob's middle has no end of weight: held, or it would cut through to the border.)
    let share = u.e.x * pull / (pull + clamp(tot, 0.8, 9.0));
    let both = mix(length(lab.yz), length(own.yz), share);
    lab = laid(lab, own.xyz, share);
    // Where the two meet the colour lights up.
    let meet = 4.0 * share * (1.0 - share);
    lab = vec3<f32>(lab.x + 0.05 * meet * smoothstep(0.1, 0.4, lab.x) * (1.0 - lab.x), clean(lab.yz, both, 1.8) * (1.0 + 0.2 * meet));
    tot += pull;
    // Light from the field, on perceptual lightness: lit cores, shaded valleys, and a soft
    // brighter, slightly richer seam where blobs merge.
    // (All of this gentler on light colours: shaded paper is only grey.)
    let gentle = 1.0 - 0.9 * smoothstep(0.45, 0.85, lab.x);
    let core = smoothstep(0.5, 8.0, tot);
    let lift = gentle * depth * 0.3 * (core - 0.45) * (1.0 - share);
    lab.x *= 1.0 + max(lift, 0.0);
    lab = deepen(lab, max(-lift, 0.0));
    let l = log(tot / 1.3) * 2.6;
    let rim = rim_k * exp(-(l * l)) * 0.5;
    lab = vec3<f32>(lab.x + rim * 0.1, lab.yz * (1.0 + rim * 0.3));
    // Calm corners.
    lab = deepen(lab, gentle * 0.18 * dot(p, p));
    // The border: a soft glow where it is dark, elsewhere it has a shade (`shaded`).
    // (A short crossover: half of each would cancel out.)
    let k = smoothstep(0.26, 0.38, lab.x);
    // The glow's profile is a light's, not a band's: a soft core plus a long halo that thins out
    // like scattered light (~1/x^3) instead of stopping, so it never has an edge.
    let x = away / u.e.z;
    let halo = pow(1.0 + x * x * 0.2, -1.5);
    // (and it breathes a little along the edge, so it is not one even ring)
    let seed = u.a.w;
    let breathe = 0.88 + 0.12 * sin(dot(screen, vec2<f32>(0.0029, -0.0021)) - t * 1.3 + seed * 2.0);
    let g = (0.4 * exp(-1.1 * x * x) + 0.6 * halo) * breathe * u.glow.y * (1.0 - k);
    lab.x = clamp(lab.x + g * 0.1, 0.0, 1.0);
    // Its colour is not uniform: two theme hues slide along it, slowly.
    let wob = 0.5 + 0.5 * sin(dot(screen, vec2<f32>(0.0042, 0.0031)) + t * 1.7 + seed);
    let hue = mix(u.glow.zw, u.e.yw, wob);
    return vec3<f32>(lab.x, mix(lab.yz, hue, min(g, 1.0) * 0.45));
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // (No dither noise: the picture is half floats, so GSK's upscale interpolates exact values
    // and only the screen's own last rounding is left. Noise at this scale would be blotches.)
    if u.sound.how.x > 0.0 {
        return vec4<f32>(sounding(pos.xy).colour, 1.0); // (without the lens)
    }
    let s = world(pos.xy * u.c.xy);
    let hand = wake(s) * smoothstep(0.0, 70.0, canvas_distance(s)); // (the canvas's shadow stays put)
    var lab = look((s + hand.xy) / u.c.xy);
    // (Light where there is room for it, on paper a shade.)
    let paper = smoothstep(0.70, 0.90, lab.x);
    lab.x = clamp(lab.x + 0.13 * hand.z * (1.0 - lab.x) * (1.0 - paper), 0.0, 1.0);
    lab = deepen(lab, clamp(0.09 * hand.z * paper, 0.0, 0.3));
    return vec4<f32>(srgb(shaded(lab, canvas_shade(s))), 1.0);
}
