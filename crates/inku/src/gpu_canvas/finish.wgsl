struct Finish {
    shape: Shape,
    fill: vec4<f32>,     // transparent-canvas colour (sRGB-encoded); device px per logical px
    checker: vec4<f32>,  // cell (shape units), light cells' white alpha, dark cells' black alpha
};
@group(0) @binding(0) var<uniform> u: Finish;
@group(0) @binding(1) var content: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// A box-filtered checker over a footprint `w` (cells): 0 on even cells, 1 on odd ones,
// blending smoothly across their edges (no crawl while the view glides).
fn checker(p: vec2<f32>, w: vec2<f32>) -> f32 {
    let i = 2.0 * (abs(fract((p - 0.5 * w) * 0.5) - 0.5) - abs(fract((p + 0.5 * w) * 0.5) - 0.5)) / w;
    return 0.5 - 0.5 * i.x * i.y;
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let scale = u.fill.w;
    let cov = shape_coverage(u.shape, pos.xy, scale);
    if cov <= 0.0 {
        return vec4<f32>(0.0);
    }
    var base = u.fill.rgb;
    let c = textureLoad(content, vec2<i32>(pos.xy), 0);
    if u.checker.y > 0.0 || u.checker.z > 0.0 {
        let cell = u.checker.x;
        let q = (shape_point(u.shape, pos.xy, scale) - u.shape.rect.xy) / cell;
        let k = checker(q, vec2<f32>(1.0 / max(cell * u.shape.t.z, 1e-3)));
        base = mix(mix(base, vec3<f32>(1.0), u.checker.y), base * (1.0 - u.checker.z), k);
        // The checker's whole fade spans only a few 8-bit levels: undithered, every pixel
        // steps at once (a visible tick). A fixed screen-space dither of under half a level
        // spreads each step over the pixels, so the fade reads as continuous. (Where nothing
        // shows through, it adds nothing.)
        let ign = fract(52.9829189 * fract(dot(floor(pos.xy), vec2<f32>(0.06711056, 0.00583715))));
        base = base + vec3<f32>((ign - 0.5) * (0.98 / 255.0));
    }
    return vec4<f32>(c.rgb + (1.0 - c.a) * base, 1.0) * cov;
}
