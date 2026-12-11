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
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(1) @binding(0) var atlas: texture_2d_array<f32>;
@group(1) @binding(1) var samp: sampler;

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
    // Zoomed out between two mip levels (up to 2 texels per pixel): one bilinear tap aliases
    // there, and the step to the next (Lanczos) level then shows as a jump. Four taps spread over
    // the pixel's footprint, growing in from a single tap at w = 1, average it like a box filter.
    let spread = clamp(reduce - 1.0, 0.0, 1.0) * 0.25;
    let ox = dx * spread;
    let oy = dy * spread;
    let c = textureSampleLevel(atlas, samp, in.uv - ox - oy, layer, 0.0)
        + textureSampleLevel(atlas, samp, in.uv + ox - oy, layer, 0.0)
        + textureSampleLevel(atlas, samp, in.uv - ox + oy, layer, 0.0)
        + textureSampleLevel(atlas, samp, in.uv + ox + oy, layer, 0.0);
    return c * (0.25 * inst.p.y * outside);
}
