// Engraving: the layer redrawn as lines that swell where it is dark. The lines are the whole
// numbers of a phase over the plane; the picture's own brightness can push the phase, so the
// lines bend round what they draw.
// g = (lines: 0 straight 1 rings 2 spiral 3 waves 4 Chladni plate 5 guilloche 6 contours, layers of
//      hatching, bits: 1 ink from the picture 2 paper clear 4 paper is the layer 8 swap tones, seed)
// f0 = (centre x, y px, spacing px, bend), f1 = (direction cos, sin, contrast, thickness)
// f2 = (smoothing level, m, n, unit px), c0 ink, c1 paper.
fn tone(p: vec2<f32>, lod: f32) -> f32 {
    let s = sample_lod(p.x, p.y, lod) / 255.0;
    // (What is clear is bare paper.)
    let l = dot(s.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)) + 1.0 - s.w;
    return select(l, 1.0 - l, (op.g.z & 8u) != 0u);
}

fn phase(p: vec2<f32>, layer: u32) -> f32 {
    let v = p - op.f[0].xy;
    let gap = op.f[0].z;
    let turned = f32(layer) * PI / f32(max(op.g.y, 1u));
    let d = vec2<f32>(op.f[1].x * cos(turned) - op.f[1].y * sin(turned), op.f[1].x * sin(turned) + op.f[1].y * cos(turned));
    let across = -v.x * d.y - v.y * d.x;
    let along = v.x * d.x - v.y * d.y;
    let r = length(v);
    let a = atan2(-v.y, v.x);
    var f = 0.0;
    switch op.g.x {
        case 0u: { f = across / gap; }
        case 1u: { f = length(v + d * f32(layer) * gap * 6.0) / gap; }
        case 2u: { f = r / gap + a / TAU * select(1.0, -1.0, (layer & 1u) == 1u); }
        case 3u: { f = (across + sin(along / (gap * 8.0)) * gap * 2.5) / gap; }
        case 4u: {
            // Where sand settles on a ringing square plate.
            let q = vec2<f32>(along, across) / op.f[2].w * PI * 0.5;
            let m = op.f[2].y;
            let n = op.f[2].z;
            f = (cos(n * q.x) * cos(m * q.y) - cos(m * q.x) * cos(n * q.y)) * op.f[2].w / (gap * max(m, n) * 1.6);
        }
        case 5u: { f = (r + sin(a * op.f[2].y + f32(layer) * PI) * r * 0.16 + sin(a * op.f[2].z) * r * 0.06) / gap; }
        default: { f = vnoise(p / (gap * 14.0), layer) * 7.0 + vnoise(p / (gap * 5.0), layer + 8u) * 1.2; }
    }
    return f + (1.0 - tone(p, op.f[2].x + 1.0)) * op.f[0].w;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = u32(op.f[5].w) * op.head.y + pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let p = vec2<f32>(f32(i % op.head.y), f32(i / op.head.y));
    let dark = clamp((1.0 - tone(p, op.f[2].x) - 0.5) * op.f[1].z + 0.5, 0.0, 1.0);
    let layers = max(op.g.y, 1u);
    var ink = 0.0;
    for (var l = 0u; l < layers; l++) {
        let f = phase(p, l);
        let slope = max(length(vec2<f32>(phase(p + vec2<f32>(1.0, 0.0), l) - f, phase(p + vec2<f32>(0.0, 1.0), l) - f)), 1e-4);
        // Each further layer of hatching starts in a darker tone; even black keeps a thread of paper.
        let from_tone = f32(l) / f32(layers) * 0.85;
        let share = clamp((dark - from_tone) / (1.0 - from_tone), 0.0, 1.0) * select(0.55, 0.88, layers == 1u) * op.f[1].w;
        let away = abs(f - round(f));
        // The line's edge a pixel wide; lines closer together than pixels melt into their grey.
        let sharp = clamp((share * 0.5 - away) / slope + 0.5, 0.0, 1.0) * smoothstep(0.0, 0.04, share);
        ink = max(ink, mix(sharp, share, smoothstep(0.35, 0.7, slope)));
    }
    let own = bytes(mips[i]) / 255.0;
    let bits = op.g.z;
    var colour = op.c[0].xyz;
    if ((bits & 1u) != 0u) {
        let s = sample_lod(p.x, p.y, op.f[2].x) / 255.0;
        colour = s.xyz / max(s.w, 1e-4);
    }
    var paper = vec4<f32>(op.c[1].xyz, 1.0);
    if ((bits & 2u) != 0u) { paper = vec4<f32>(0.0); }
    if ((bits & 4u) != 0u) { paper = own; }
    dst[i] = pack(mix(paper, vec4<f32>(colour, 1.0), ink) * 255.0);
}
