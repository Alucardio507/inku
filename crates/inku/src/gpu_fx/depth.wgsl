// Depth of field: every pixel a disc (or polygon) of samples as wide as its own blur, from the
// mip level whose pixels are about as far apart as the samples (so few samples look smooth).
// A sample counts only as far as its own blur reaches this pixel, so sharp parts do not smear
// into blurred ones.
// g = (focus: 0 around a point, 1 along a band, 2 by brightness; most samples; blades (0 = a
//      circle); 1 = show the blur map)
// f0 = (centre x, y in pixels, the band's normal)
// f1 = (distance unit in pixels, sharp share (or brightness range), transition, most blur px)
// f2 = (brightness in focus, highlight boost, colour fringe, blade angle)

fn coc_at(p: vec2<f32>, s: vec4<f32>) -> f32 {
    var d = 0.0;
    switch op.g.x {
        case 0u: { d = length(p - op.f[0].xy) / op.f[1].x; }
        case 1u: { d = abs(dot(p - op.f[0].xy, op.f[0].zw)) / op.f[1].x; }
        default: {
            let lum = select(0.0, (0.299 * s.x + 0.587 * s.y + 0.114 * s.z) / s.w, s.w > 0.0);
            d = abs(lum - op.f[2].x);
        }
    }
    return op.f[1].w * smoothstep(op.f[1].y, op.f[1].y + op.f[1].z, d);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let w = op.head.y;
    let p = vec2<f32>(f32(i % w), f32(i / w));
    let own = bytes(mips[i]);
    let coc = coc_at(p, own);
    if (op.g.w == 1u) {
        let v = coc / op.f[1].w * 255.0;
        dst[i] = pack(vec4<f32>(v, v, v, 255.0));
        return;
    }
    if (coc < 0.5) {
        dst[i] = mips[i];
        return;
    }
    let n = clamp(u32(coc * coc * 2.0), 12u, op.g.y);
    let lod = max(log2(coc * sqrt(PI / f32(n))) - 0.5, 0.0);
    let turn = unit(hash3(i % w, i / w, 0x0d0fu)) * TAU;
    let blades = f32(op.g.z);
    let boost = op.f[2].y;
    let fringe = op.f[2].z;
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var k = 0u; k < n; k++) {
        var r = sqrt((f32(k) + 0.5) / f32(n));
        let a = f32(k) * 2.39996323 + turn;
        if (blades > 0.0) {
            let sector = TAU / blades;
            let am = (a - op.f[2].w) - floor((a - op.f[2].w) / sector) * sector - sector * 0.5;
            r = r * cos(PI / blades) / cos(am);
        }
        let o = vec2<f32>(cos(a), sin(a)) * (r * coc);
        var s = sample_lod(p.x + o.x, p.y + o.y, lod);
        if (fringe > 0.0) {
            let sr = sample_lod(p.x + o.x * (1.0 + fringe), p.y + o.y * (1.0 + fringe), lod);
            let sb = sample_lod(p.x + o.x * (1.0 - fringe), p.y + o.y * (1.0 - fringe), lod);
            s = vec4<f32>(sr.x, s.y, sb.z, max(max(sr.w, s.w), sb.w));
        }
        let reach = clamp(coc_at(p + o, s) - r * coc + 1.0, 0.0, 1.0);
        let lum = (0.3 * s.x + 0.59 * s.y + 0.11 * s.z) / 255.0;
        let l2 = lum * lum;
        let wt = reach * (1.0 + boost * l2 * l2);
        sum += s * wt;
        total += wt;
    }
    if (total <= 0.0) {
        dst[i] = mips[i];
        return;
    }
    dst[i] = pack(sum / total);
}
