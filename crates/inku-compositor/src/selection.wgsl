struct Sel {
    size: vec2<f32>,    // the window, logical px
    canvas: vec2<f32>,  // canvas size, canvas px
    m: vec4<f32>,       // screen (logical) -> canvas, linear part
    t: vec2<f32>,       // ... and translation
    time: f32,          // seconds
    fade: f32,          // 0..1: the glint fading in after a change
    tint: vec4<f32>,    // straight rgb, alpha: the faint wash over the selection
    g0: vec4<f32>,      // band 0: screen direction (x, y), period (px), speed (px/s)
    g0c: vec4<f32>,     // band 0: rgb, peak alpha
    g1: vec4<f32>,
    g1c: vec4<f32>,
    origin: vec2<f32>,  // where the bands start (screen)
    scale: f32,         // device px per logical px
    mode: f32,          // 0 nothing selected, 1 the mask, 2 everything
    segs: f32,          // lasso segments
    accent: vec3<f32>,
    glow: vec4<f32>,    // the way back: strength (0 = off), gap and reach (screen px), corner radius
    hint0: vec4<f32>,   // the way back: colour at the source, 0 = a light .. 1 = a shadow
    hint1: vec4<f32>,   // ... colour further out, the background's mean lightness (OKLab)
    mm: vec4<f32>,      // screen (logical) -> mask space, linear part (the canvas, or a
    mt: vec2<f32>,      // ... and translation         transform's picked-up area)
    mext: vec2<f32>,    // the mask's extent in mask space
    edge0: vec4<f32>,   // off-screen undo light: colour at the edge, on (1) / off (0)
    edge1: vec4<f32>,   // ... colour further in, how far in it reaches (screen px)
    edge: array<vec4<f32>, 32>, // ... strength per bin round the window (`EDGE_BINS` a side)
};

struct Seg {
    a: vec2<f32>,       // screen, logical px
    b: vec2<f32>,
    l0: f32,            // length of the lasso before `a`
    kind: f32,          // 0 the lasso, 1 its closing line
    pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: Sel;
@group(0) @binding(1) var mask: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> segs: array<Seg>;

/// Signed distance (canvas px) from `c` to the canvas rectangle with corners rounded by `r`.
fn canvas_sdf(c: vec2<f32>, r: f32) -> f32 {
    let half = u.canvas * 0.5;
    let q = abs(c - half) - half + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

/// The way back to a canvas out of sight: light spilling out from under the canvas itself, so it
/// always rises where the canvas really is, and settles round it (then goes) as it comes back.
/// Its brightest at the window's edge nearest the canvas, falling off into the window.
fn way_back(pos: vec2<f32>, c: vec2<f32>, reach: f32) -> vec4<f32> {
    if u.glow.x <= 0.0 {
        return vec4<f32>(0.0);
    }
    let ds = canvas_sdf(c, u.glow.w * reach) / reach; // screen px, positive outside
    if ds <= 0.0 {
        return vec4<f32>(0.0);
    }
    let x = max(ds - u.glow.y, 0.0) / u.glow.z;
    if x >= 1.0 {
        return vec4<f32>(0.0);
    }
    let k = 1.0 - x;
    // A soft body and a brighter rim right at the source.
    let body = k * k * k;
    let rim = exp(-x * 9.0) * 0.45;
    // (8-bit dark gradients band: a little noise below one step hides that.)
    let n = fract(sin(dot(pos, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5;
    // A light needs more over a mid-tone background; a shadow needs a little more to show.
    let gain = mix(1.0 + 0.6 * smoothstep(0.35, 0.65, u.hint1.w), 1.4, u.hint0.w);
    let a = clamp(u.glow.x * gain * (body + rim) * smoothstep(0.0, 1.5, ds) + n / 255.0, 0.0, 1.0);
    // The background's theme: one colour at the source, another further out, and the two
    // sliding slowly along the edge, so it is never one flat colour.
    let wob = 0.5 + 0.5 * sin(dot(pos, vec2<f32>(0.0037, 0.0029)) + u.time * 0.5);
    let rgb = mix(u.hint0.rgb, u.hint1.rgb, clamp(0.35 * wob + 0.55 * x, 0.0, 1.0));
    return vec4<f32>(rgb * a, a);
}

/// Strength of the off-screen undo light at bin position `b` round the window (bins clockwise
/// from the top-left corner, interpolated, wrapping round).
fn edge_bin(b: f32) -> f32 {
    let x = b - 0.5;
    let i0 = (i32(floor(x)) + 128) % 128;
    let i1 = (i0 + 1) % 128;
    let f = x - floor(x);
    return mix(u.edge[i0 / 4][i0 % 4], u.edge[i1 / 4][i1 % 4], f);
}

/// Where an undo / redo changed pixels out of sight: light at the window's edges facing them
/// (round the whole window if they surround it), so you know roughly where the edit was.
fn edge_flash(pos: vec2<f32>, p: vec2<f32>) -> vec4<f32> {
    if u.edge0.w < 0.5 {
        return vec4<f32>(0.0);
    }
    let w = u.size.x;
    let h = u.size.y;
    let spread = u.edge1.w;
    // Distance to each side and the bin position along it (clockwise: top, right, bottom, left).
    let d = vec4<f32>(p.y, w - p.x, h - p.y, p.x);
    let along = vec4<f32>(p.x / w, p.y / h, 1.0 - p.x / w, 1.0 - p.y / h) * 32.0 + vec4<f32>(0.0, 32.0, 64.0, 96.0);
    var s = 0.0;
    for (var i = 0; i < 4; i++) {
        let x = d[i] / spread;
        if x < 1.0 {
            let k = 1.0 - x;
            let fall = k * k * k + 0.5 * exp(-x * 10.0);
            s = max(s, edge_bin(clamp(along[i], f32(i) * 32.0 + 0.5, f32(i) * 32.0 + 31.5)) * fall);
        }
    }
    if s <= 0.0 {
        return vec4<f32>(0.0);
    }
    let n = fract(sin(dot(pos, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5;
    let a = clamp(0.62 * s + n / 255.0, 0.0, 1.0);
    let m = clamp(min(min(d.x, d.y), min(d.z, d.w)) / spread, 0.0, 1.0);
    let rgb = mix(mix(u.edge0.rgb, vec3<f32>(1.0), 0.25), u.edge1.rgb, m);
    return vec4<f32>(rgb * a, a);
}

fn over(top: vec4<f32>, under: vec4<f32>) -> vec4<f32> {
    return top + under * (1.0 - top.a);
}

/// Selected coverage at mask point `c` (bilinear; nothing outside the mask).
fn cover(c: vec2<f32>) -> f32 {
    let uv = c / u.mext;
    let outside = any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0));
    return select(textureSampleLevel(mask, samp, uv, 0.0).r, 0.0, outside);
}

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // One triangle over the whole target.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_sel(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = pos.xy / u.scale;
    let c = u.m.xy * p.x + u.m.zw * p.y + u.t;
    // Canvas px per screen px: how far one screen pixel reaches on the canvas.
    let reach = length(u.m.xy);
    if u.mode < 0.5 {
        // Nothing selected: only the edge lights (if any).
        return over(edge_flash(pos.xy, p), way_back(pos.xy, c, reach));
    }

    // Signed distance to the selection's edge, in screen px (positive inside): the bilinear
    // coverage over its gradient, the gradient from central differences one screen pixel
    // either side. (Not `dpdx`: that is per 2x2 quad, and at 1:1 an edge between two quads
    // would have no gradient at all.)
    // (The mask has its own space: the canvas's, or while a transform floats the picked-up
    // area's, carried along by the box: moved, scaled, mirrored, turned.)
    let cm = u.mm.xy * p.x + u.mm.zw * p.y + u.mt;
    let m = cover(cm);
    let g = vec2<f32>(cover(cm + u.mm.xy) - cover(cm - u.mm.xy), cover(cm + u.mm.zw) - cover(cm - u.mm.zw)) * 0.5;
    let gl = length(g);
    let dm = select(select(-1e4, 1e4, m > 0.5), (m - 0.5) / gl, gl > 1e-4);
    // Everything selected: the mask's rectangle, exactly (distance in screen px along each of
    // its axes, which a scaled box stretches differently).
    let q = min(cm, u.mext - cm);
    let da = min(q.x / length(vec2<f32>(u.mm.x, u.mm.z)), q.y / length(vec2<f32>(u.mm.y, u.mm.w)));
    let all_sel = u.mode > 1.5;
    let d = select(dm, da, all_sel);
    // Across the edge, on screen (for the direction of the dashes).
    let na = select(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), q.y < q.x);
    let n = select(g, na, all_sel);
    let ad = abs(d);

    var col = vec4<f32>(0.0);

    // The wash and the drifting bands, over what is selected.
    let inside = clamp(d + 0.5, 0.0, 1.0);
    if inside > 0.0 {
        var a = u.tint.a * u.fade;
        var rgb = u.tint.rgb * a;
        let rel = p - u.origin;
        for (var i = 0; i < 2; i++) {
            let gb = select(u.g1, u.g0, i == 0);
            let gc = select(u.g1c, u.g0c, i == 0);
            let s = fract((dot(rel, gb.xy) - u.time * gb.w) / gb.z);
            let w = pow(0.5 - 0.5 * cos(6.2831853 * s), 1.5);
            let ba = gc.a * w * u.fade;
            rgb = gc.rgb * ba + rgb * (1.0 - ba);
            a = ba + a * (1.0 - ba);
        }
        col = vec4<f32>(rgb, a) * inside;
    }

    // A soft accent glow just outside the edge.
    if d < 0.0 {
        let glow = 0.16 * exp(-ad / 3.5) * u.fade;
        col = over(vec4<f32>(u.accent * glow, glow), col);
    }

    // The marching ants: a dark halo, then a white line with dark dashes running along it.
    // The dashes follow a diagonal of the screen; the one across the edge is used, so they
    // run along every edge, whichever way it goes.
    let halo = (1.0 - smoothstep(1.4, 2.8, ad)) * 0.5;
    // (At 1:1 and below the coverage ramp is one pixel wide, so the pixels either side of an
    // edge read about 1 px away: the line is two pixels there, a little under that zoomed in.)
    let core = 1.0 - smoothstep(0.75, 1.35, ad);
    if halo > 0.0 {
        col = over(vec4<f32>(0.0, 0.0, 0.0, halo), col);
        var along = (p.x + p.y) * 0.70710678;
        if abs(n.x + n.y) < abs(n.x - n.y) {
            along = (p.x - p.y) * 0.70710678;
        }
        let period = 10.0;
        let s = fract((along - u.time * 14.0) / period);
        let edge = 1.0 / period;
        let dash = smoothstep(0.0, edge, s) - smoothstep(0.5, 0.5 + edge, s);
        let line = mix(vec3<f32>(1.0), vec3<f32>(0.06, 0.07, 0.09), dash);
        col = over(vec4<f32>(line * core, core), col);
    }
    col = over(col, over(edge_flash(pos.xy, p), way_back(pos.xy, c, reach)));
    return col;
}

struct SegOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) index: u32,
};

@vertex
fn vs_seg(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SegOut {
    let s = segs[ii];
    var dir = s.b - s.a;
    let len = length(dir);
    dir = select(vec2<f32>(1.0, 0.0), dir / len, len > 1e-4);
    let n = vec2<f32>(-dir.y, dir.x);
    let r = 4.0; // reach of the halo past the centre line
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let k = corners[vi];
    let p = mix(s.a - dir * r, s.b + dir * r, k.x) + n * (k.y * r);
    var out: SegOut;
    out.pos = vec4<f32>(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0, 0.0, 1.0);
    out.p = p;
    out.index = ii;
    return out;
}

@fragment
fn fs_seg(in: SegOut) -> @location(0) vec4<f32> {
    let s = segs[in.index];
    let ab = s.b - s.a;
    let l2 = max(dot(ab, ab), 1e-6);
    let h = clamp(dot(in.p - s.a, ab) / l2, 0.0, 1.0);
    let d = length(in.p - s.a - ab * h);
    let along = s.l0 + h * sqrt(l2);
    if s.kind > 0.5 {
        // The line that will close the lasso: thin, dashed, faint.
        let core = 1.0 - smoothstep(0.35, 0.95, d);
        let on = step(fract(along / 8.0), 0.5);
        let a = core * on * 0.75;
        return vec4<f32>(vec3<f32>(a), a);
    }
    // Halos of neighbouring segments overlap at the joins: draw each fragment once, at the
    // max (the blend is `max`, see the pipeline), so the joins are as smooth as the lines.
    let halo = (1.0 - smoothstep(1.6, 3.4, d)) * 0.55;
    let core = 1.0 - smoothstep(0.55, 1.3, d);
    // Light running along the lasso, in the direction it is drawn.
    let run = fract((along - u.time * 60.0) / 28.0);
    let shine = pow(0.5 - 0.5 * cos(6.2831853 * run), 4.0);
    let line = mix(vec3<f32>(1.0), u.accent, shine * 0.85);
    let a = max(core, halo);
    let rgb = line * core; // premultiplied, over the black halo
    return vec4<f32>(rgb, a);
}

// ---- the undo / redo ripple ----

struct Pulse {
    rect: vec4<f32>,    // the field's place on the canvas: x, y, width, height
    geo: vec4<f32>,     // texels across, down, the margin round the changed area, its span (texels)
    c0: vec4<f32>,      // colour near the changed pixels (rgb); a: 0..1 through the ripple
    c1: vec4<f32>,      // colour far from them (rgb); a: fade-in
};

@group(1) @binding(0) var<uniform> pu: Pulse;
@group(1) @binding(1) var field: texture_2d<f32>;
@group(1) @binding(2) var fsamp: sampler;

// The field holds the signed distance to the changed pixels' outline in screen px (positive
// outside), mapped from -PULSE_IN..PULSE_OUT to 0..1. (`canvas::PULSE_FIELD_IN/OUT`.)
const PULSE_IN: f32 = 12.0;
const PULSE_OUT: f32 = 40.0;
// How far the ring runs out (screen px). (`canvas::PULSE_REACH_PX`.)
const PULSE_REACH: f32 = 18.0;

struct PulseOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_pulse(@builtin(vertex_index) vi: u32) -> PulseOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let k = corners[vi];
    // Canvas -> screen: the inverse of the view's screen -> canvas map.
    let c = pu.rect.xy + k * pu.rect.zw - u.t;
    let det = u.m.x * u.m.w - u.m.z * u.m.y;
    let p = vec2<f32>(u.m.w * c.x - u.m.z * c.y, u.m.x * c.y - u.m.y * c.x) / det;
    var out: PulseOut;
    out.pos = vec4<f32>(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0, 0.0, 1.0);
    out.uv = k;
    return out;
}

/// A bump of half-width `w` at 0 (the ring's profile).
fn bump(x: f32, w: f32) -> f32 {
    return exp(-0.5 * x * x / (w * w));
}

@fragment
fn fs_pulse(in: PulseOut) -> @location(0) vec4<f32> {
    let d = textureSampleLevel(field, fsamp, in.uv, 0.0).r * (PULSE_IN + PULSE_OUT) - PULSE_IN;
    let t = clamp(pu.c0.a, 0.0, 1.0);
    let k = 1.0 - t;

    // The ring leaves the outline and runs out, easing off: a crisp leading edge with a soft
    // tail behind it. An echo follows a moment later, nearer and fainter.
    let rho = 1.0 + (PULSE_REACH - 1.0) * (1.0 - k * k * k);
    let x = d - rho;
    let ring = 0.95 * pow(k, 1.5) * select(bump(x, 1.1), bump(x, 3.2), x < 0.0);
    let t2 = clamp((t - 0.16) / 0.84, 0.0, 1.0);
    let k2 = 1.0 - t2;
    let rho2 = 1.0 + (PULSE_REACH * 0.65 - 1.0) * (1.0 - k2 * k2 * k2);
    let echo = select(0.0, 0.38 * k2 * k2 * bump(d - rho2, 1.5), t > 0.16);
    let halo = 0.16 * k * k * exp(-max(d, 0.0) / 7.0);

    // On the changed pixels: a flash, gone in a third of the time, and a sheen sweeping across
    // them along the diagonal.
    let inside = 1.0 - smoothstep(-1.0, 1.0, d);
    let f = max(1.0 - t / 0.35, 0.0);
    let flash = 0.5 * f * f * inside;
    let texel = in.uv * pu.geo.xy - vec2<f32>(pu.geo.z);
    let diag = (texel.x + texel.y) / max(pu.geo.w, 1.0);
    let sx = (diag - (t * 1.5 - 0.2)) / 0.08;
    let sheen = 0.32 * exp(-sx * sx) * inside * k;

    // Hue: near -> far colour with the distance from the outline, shifted along the diagonal.
    let m = clamp(0.65 * clamp(d / (PULSE_REACH + 4.0), 0.0, 1.0) + 0.35 * clamp(diag, 0.0, 1.0), 0.0, 1.0);
    let base = mix(pu.c0.rgb, pu.c1.rgb, m);
    let glow = ring + echo + halo;
    let hot = flash + sheen;
    let a = min(glow + hot, 1.0) * pu.c1.a;
    let rgb = mix(mix(base, vec3<f32>(1.0), 0.2), mix(base, vec3<f32>(1.0), 0.6), hot / max(glow + hot, 1e-5));
    return vec4<f32>(rgb * a, a);
}
