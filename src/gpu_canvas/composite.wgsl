// A map from an instance's "source space" to the screen: upright tiles live in screen pixels,
// tiles of a freely rolled view in canvas pixels, the floating transform in its own pixels.
// Every instance names one of these (they are shared: tile instances stay small).
struct Xform {
    m: vec4<f32>,     // source -> screen, linear part: (m.x, m.y) = image of x, (m.z, m.w) = of y
    t_uv: vec4<f32>,  // screen translation (x, y); uv mode (0 frame basis, 1 straight)
    cm: vec4<f32>,    // source -> canvas, linear part (for the clip)
    ct: vec4<f32>,    // canvas translation (x, y)
    clip: vec4<f32>,  // canvas-space clip rectangle x0, y0, x1, y1
};

struct Frame {
    size: vec2<f32>,
    scale: f32,
    pad0: f32,
    uv0: vec2<f32>,
    uvdx: vec2<f32>,
    uvdy: vec2<f32>,
    pad1: vec2<f32>,
    xf: array<Xform, 2>,
    shape: Shape,
};

struct Inst {
    rect: vec4<f32>,  // x0, y0, x1, y1 (source space): what is drawn
    tex: vec4<f32>,   // x, y, w, h (source space): where the whole texture lies
    p: vec4<f32>,     // atlas layer; opacity; transform index; clip mode (0 none, 1 inside, 2 outside) + 4 if smooth
    q: vec4<f32>,     // the coarser level's atlas layer; its share of the mix (0: not mixed in)
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(1) @binding(0) var atlas: texture_2d_array<f32>;
@group(1) @binding(1) var samp: sampler;
// The same tile one level coarser (cross-faded in close to a level switch), when `q.y > 0`.
@group(2) @binding(0) var coarser: texture_2d_array<f32>;
@group(2) @binding(1) var coarser_samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) canvas: vec2<f32>,
    @location(2) @interpolate(flat) index: u32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let inst = insts[ii];
    let xf = frame.xf[u32(inst.p.z)];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let c = corners[vi];
    let p = mix(inst.rect.xy, inst.rect.zw, c);
    let local = (p - inst.tex.xy) / inst.tex.zw;
    var out: VOut;
    if xf.t_uv.z > 0.5 {
        out.uv = local;
    } else {
        out.uv = frame.uv0 + local.x * frame.uvdx + local.y * frame.uvdy;
    }
    let screen = xf.m.xy * p.x + xf.m.zw * p.y + xf.t_uv.xy;
    out.canvas = xf.cm.xy * p.x + xf.cm.zw * p.y + xf.ct.xy;
    out.pos = vec4<f32>(screen.x / frame.size.x * 2.0 - 1.0, 1.0 - screen.y / frame.size.y * 2.0, 0.0, 1.0);
    out.index = ii;
    return out;
}

// Texture coordinate (in texels) to sample for a screen pixel covering `w` texels per axis.
// Enlarged (w < 1): crisp texels whose edges are blended over exactly one screen pixel, so every
// texel shows the same size at any zoom (plain nearest makes some a pixel wider than others,
// and the pattern crawls while the zoom glides); at whole-number zooms this is exact nearest.
// At w >= 1 it is plain bilinear (the two meet continuously at w = 1).
fn sharp(t: vec2<f32>, w: vec2<f32>) -> vec2<f32> {
    let edge = floor(t + 0.5);
    return edge + clamp((t - edge) / min(w, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let inst = insts[in.index];
    // p.w: clip mode (0 none, 1 inside, 2 outside), + 4 for smooth reduction.
    let soft = inst.p.w > 3.5;
    let mode = select(inst.p.w, inst.p.w - 4.0, soft);
    // (Derivatives first: they need uniform control flow.)
    let dims = vec2<f32>(textureDimensions(atlas));
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    // (Outside the canvas's shape, when it has one: what the shape leaves uncovered.)
    var outside = 1.0;
    if mode > 0.5 {
        let clip = frame.xf[u32(inst.p.z)].clip;
        let inside = all(in.canvas >= clip.xy) && all(in.canvas < clip.zw);
        if mode > 1.5 && frame.shape.kind.x >= 0.0 {
            outside = 1.0 - shape_coverage(frame.shape, in.pos.xy, frame.scale);
            if outside <= 0.0 {
                discard;
            }
        } else if (mode < 1.5 && !inside) || (mode > 1.5 && inside) {
            discard;
        }
    }
    let layer = i32(inst.p.x);
    // Texels per screen pixel along each texture axis (exact under rotation, unlike fwidth).
    let w = sqrt(dx * dx * dims * dims + dy * dy * dims * dims);
    let reduce = max(w.x, w.y);
    if reduce <= 1.0 {
        return textureSampleLevel(atlas, samp, sharp(in.uv * dims, w) / dims, layer, 0.0) * (inst.p.y * outside);
    }
    if !soft {
        // Pixel filter, zoomed out: true nearest, as asked for.
        return textureSampleLevel(atlas, samp, (floor(in.uv * dims) + 0.5) / dims, layer, 0.0) * (inst.p.y * outside);
    }
    // Zoomed out (up to 2 texels per pixel past the level the zoom picked): see `footprint`.
    var c = footprint(atlas, samp, in.uv, dims, w, layer);
    // Close to the switch to the next coarser level, that level is faded in: by the switch the
    // picture is all of it, so the switch itself changes nothing on screen.
    let share = inst.q.y;
    if share > 0.0 {
        let dims2 = vec2<f32>(textureDimensions(coarser));
        let w2 = w * dims2 / dims;
        c = mix(c, footprint(coarser, coarser_samp, in.uv, dims2, w2, i32(inst.q.x)), share);
    }
    return c * (inst.p.y * outside);
}

// A Catmull-Rom filter stretched over the pixel's footprint (`w` texels along each texture
// axis, at least 1, at most 2), the same at every sub-pixel position. One bilinear tap there
// blurs by how texels and pixels happen to line up, which crawls while the zoom glides.
fn footprint(tex: texture_2d_array<f32>, s: sampler, uv: vec2<f32>, dims: vec2<f32>, w: vec2<f32>, layer: i32) -> vec4<f32> {
    let k = clamp(w, vec2<f32>(1.0), vec2<f32>(2.0));
    let lx = footprint_lobes(uv.x * dims.x, k.x);
    let ly = footprint_lobes(uv.y * dims.y, k.y);
    let px = lx.pos / dims.x;
    let py = ly.pos / dims.y;
    let c = (footprint_row(tex, s, py.x, px, lx.wt, layer) * ly.wt.x + footprint_row(tex, s, py.y, px, lx.wt, layer) * ly.wt.y)
        + (footprint_row(tex, s, py.z, px, lx.wt, layer) * ly.wt.z + footprint_row(tex, s, py.w, px, lx.wt, layer) * ly.wt.w);
    let total = dot(lx.wt, vec4<f32>(1.0)) * dot(ly.wt, vec4<f32>(1.0));
    // (The negative lobes can overshoot: back to a valid premultiplied colour.)
    let a = clamp(c.a / total, 0.0, 1.0);
    return vec4<f32>(clamp(c.rgb / total, vec3<f32>(0.0), vec3<f32>(a)), a);
}

// Catmull-Rom, support [-2, 2].
fn catmull_rom(v: f32) -> f32 {
    let x = abs(v);
    if x < 1.0 {
        return (1.5 * x - 2.5) * x * x + 1.0;
    }
    if x < 2.0 {
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0;
    }
    return 0.0;
}

// One axis of the footprint filter as four bilinear taps: the kernel stretched by `k` (1..2)
// covers at most 8 texels in four runs of one sign (left lobe, the two halves of the middle,
// right lobe), each at most two adjacent texels, so one bilinear tap per run is exact.
struct Lobes {
    pos: vec4<f32>, // texel coordinates of the taps
    wt: vec4<f32>,  // their weights
};

// The run of texels whose kernel position (texel - centre, in texels) lies in [lo, hi).
fn lobe_run(i0: f32, a: f32, k: f32, lo: f32, hi: f32) -> vec2<f32> {
    let j1 = ceil(lo + a);
    let j2 = j1 + 1.0;
    let w1 = select(0.0, catmull_rom((j1 - a) / k), j1 - a < hi);
    let w2 = select(0.0, catmull_rom((j2 - a) / k), j2 - a < hi);
    let sum = w1 + w2;
    let frac = select(0.0, w2 / sum, abs(sum) > 1e-6);
    return vec2<f32>(i0 + j1 + frac + 0.5, sum);
}

fn footprint_lobes(t: f32, k: f32) -> Lobes {
    let p = t - 0.5;
    let i0 = floor(p);
    let a = p - i0;
    let l = lobe_run(i0, a, k, -2.0 * k, -k);
    let m0 = lobe_run(i0, a, k, -k, 0.0);
    let m1 = lobe_run(i0, a, k, 0.0, k);
    let r = lobe_run(i0, a, k, k, 2.0 * k);
    return Lobes(vec4<f32>(l.x, m0.x, m1.x, r.x), vec4<f32>(l.y, m0.y, m1.y, r.y));
}

// One row of the footprint filter: four taps at height `y`, weighted (not yet normalised).
fn footprint_row(tex: texture_2d_array<f32>, s: sampler, y: f32, xs: vec4<f32>, wx: vec4<f32>, layer: i32) -> vec4<f32> {
    return textureSampleLevel(tex, s, vec2<f32>(xs.x, y), layer, 0.0) * wx.x
        + textureSampleLevel(tex, s, vec2<f32>(xs.y, y), layer, 0.0) * wx.y
        + textureSampleLevel(tex, s, vec2<f32>(xs.z, y), layer, 0.0) * wx.z
        + textureSampleLevel(tex, s, vec2<f32>(xs.w, y), layer, 0.0) * wx.w;
}
