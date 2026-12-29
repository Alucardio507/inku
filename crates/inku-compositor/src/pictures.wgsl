// The wall of pictures (see pictures.rs): one instanced quad per picture, in the wall's own pixels.
struct Wall {
    m: vec4<f32>,     // wall -> screen (logical px), linear part: (m.x, m.y) image of x, (m.z, m.w) of y
    t: vec2<f32>,     // and its translation
    size: vec2<f32>,  // the screen (logical px)
    blank: vec4<f32>, // what a picture not there yet looks like (premultiplied)
    px: f32,          // device px per wall pixel
    top: f32,         // only what is from here
    bottom: f32,      // to here is drawn (wall pixels),
    above: f32,       // coming in over this much at its top
    below: f32,       // and going out over this much at its bottom
    seam: f32,        // going out over this much towards the top and bottom of the hole
    pad: vec2<f32>,
    hole: vec4<f32>,  // nothing is drawn from (x, y) to (z, w)
};

struct Inst {
    rect: vec4<f32>,   // x, y, w, h (wall pixels)
    colour: vec4<f32>, // a frame's colour (premultiplied); of a picture what lies over it, and how much of that
    uv: vec4<f32>,     // where the picture lies in its slot: from (x, y), as far as (z, w) (less than 0: mirrored)
    p: vec4<f32>,      // slot; opacity; how much of the picture shows over the blank; a frame's width (0: a picture)
    q: vec4<f32>,      // corner radius; 1: it does not fade at the top and the bottom; how grey a picture is; 1: a tick, not a frame
};

const SOFT: f32 = 28.0;

@group(0) @binding(0) var<uniform> wall: Wall;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(1) @binding(0) var atlas: texture_2d_array<f32>;
@group(1) @binding(1) var samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) at: vec2<f32>,
    @location(1) @interpolate(flat) index: u32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let rect = insts[ii].rect;
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let c = corners[vi];
    // (A device pixel larger: room for the antialiased edge.)
    let p = rect.xy + c * rect.zw + (c * 2.0 - 1.0) / wall.px;
    let s = wall.m.xy * p.x + wall.m.zw * p.y + wall.t;
    var out: VOut;
    out.pos = vec4<f32>(s.x / wall.size.x * 2.0 - 1.0, 1.0 - s.y / wall.size.y * 2.0, 0.0, 1.0);
    out.at = p;
    out.index = ii;
    return out;
}

// How far a point is from the line between two others.
fn off_line(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let along = b - a;
    return length(p - a - along * clamp(dot(p - a, along) / dot(along, along), 0.0, 1.0));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let i = insts[in.index];
    // (Derivatives first: they need uniform control flow.)
    var dx = dpdx(in.at) / i.rect.zw * i.uv.zw;
    var dy = dpdy(in.at) / i.rect.zw * i.uv.zw;
    if in.at.y < wall.top || in.at.y > wall.bottom {
        discard;
    }
    let near = min((in.at.y - wall.top) / max(wall.above, 0.001), (wall.bottom - in.at.y) / max(wall.below, 0.001));
    var fade = max(smoothstep(0.0, 1.0, near), i.q.y);
    if in.at.x > wall.hole.x && in.at.x < wall.hole.z {
        let before = max(wall.hole.y - in.at.y, in.at.y - wall.hole.w);
        if before < 0.0 {
            discard;
        }
        fade *= smoothstep(0.0, max(wall.seam, 0.001), before);
    }
    // What goes out goes out of focus too, over up to `SOFT` device pixels: so it leaves as one, not as a cut picture.
    let soft = 1.0 + (SOFT - 1.0) * (1.0 - fade) * (1.0 - fade);
    dx *= soft;
    dy *= soft;
    // Signed distance to the rounded outline, less than 0 inside; the edge is one device pixel wide.
    let half = i.rect.zw * 0.5;
    let r = min(i.q.x, min(half.x, half.y));
    let d = abs(in.at - i.rect.xy - half) - half + r;
    let far = length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - r;
    let cover = clamp(0.5 - far * wall.px, 0.0, 1.0) * fade;
    if i.q.w > 0.0 {
        let p = (in.at - i.rect.xy) / i.rect.zw;
        let bend = vec2<f32>(0.43, 0.66);
        let off = min(off_line(p, vec2<f32>(0.28, 0.51), bend), off_line(p, bend, vec2<f32>(0.72, 0.36))) * i.rect.z;
        return i.colour * (fade * clamp(0.5 - (off - i.p.w * 0.5) * wall.px, 0.0, 1.0));
    }
    if i.p.w > 0.0 {
        return i.colour * (cover * clamp(0.5 + (far + i.p.w) * wall.px, 0.0, 1.0));
    }
    var c = wall.blank;
    if i.p.z > 0.0 {
        let uv = i.uv.xy + (in.at - i.rect.xy) / i.rect.zw * i.uv.zw;
        // (Half a texel of the coarsest level read inside the picture: the slot is empty around it.)
        let side = f32(textureDimensions(atlas).x);
        let level = clamp(ceil(log2(max(length(dx), length(dy)) * 0.5 * side)), 0.0, f32(textureNumLevels(atlas) - 1u));
        let part = abs(i.uv.zw);
        let first = min(i.uv.xy, i.uv.xy + i.uv.zw);
        let inset = min(vec2<f32>(0.5 * exp2(level) / side), part * 0.5);
        let last = first + part - inset;
        // Four samples spread over the pixel, each from a mip level sharper than one alone could use.
        let slot = i32(i.p.x);
        let sum = textureSampleGrad(atlas, samp, clamp(uv + dx * 0.125 + dy * 0.375, first + inset, last), slot, dx * 0.5, dy * 0.5)
            + textureSampleGrad(atlas, samp, clamp(uv - dx * 0.125 - dy * 0.375, first + inset, last), slot, dx * 0.5, dy * 0.5)
            + textureSampleGrad(atlas, samp, clamp(uv + dx * 0.375 - dy * 0.125, first + inset, last), slot, dx * 0.5, dy * 0.5)
            + textureSampleGrad(atlas, samp, clamp(uv - dx * 0.375 + dy * 0.125, first + inset, last), slot, dx * 0.5, dy * 0.5);
        c = mix(c, vec4<f32>(sum.rgb * 0.25, 1.0), i.p.z);
    }
    // (The weights of the value view, `inku_core::looking::value_matrix`.)
    c = vec4<f32>(mix(c.rgb, vec3<f32>(dot(c.rgb, vec3<f32>(0.299, 0.587, 0.114))), i.q.z), c.a);
    c = vec4<f32>(mix(c.rgb, i.colour.rgb * c.a, i.colour.a), c.a);
    let all = c * (cover * i.p.y);
    return select(all, clamp(all + dither(in.pos.xy), vec4<f32>(0.0), vec4<f32>(1.0)), fade < 1.0 && cover > 0.0);
}
