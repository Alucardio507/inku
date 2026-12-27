// Flow paint, 1 of 3: which way the strokes run, one cell every `f5.z` pixels, as a tensor
// (xx, xy, yy, _) so opposite directions agree when they are averaged.
// g = (field: 0 the picture's shapes 1 currents 2 round the centre 3 vortices; _; _; seed)
// f0 = (centre x, y px, swirl size px, turbulence), f1 = (turn cos, sin, unit px, _)
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = pixel_index(gid, nwg);
    if (i >= op.head.w) { return; }
    let w = u32(op.f[5].x);
    let step = op.f[5].z;
    let p = (vec2<f32>(f32(i % w), f32(i / w)) + 0.5) * step - 0.5;
    var swirl = curl(p / op.f[0].z, 1u) + curl(p / op.f[0].z * 2.0 + 7.7, 2u) * 0.4;
    var t = vec3<f32>(0.0);
    var weight = 1.0;
    switch op.g.x {
        case 0u: {
            // Across the gradient of each channel: along the edges (Di Zenzo's structure tensor).
            let gx = (sample_lod(p.x + step, p.y, 1.0) - sample_lod(p.x - step, p.y, 1.0)) / 255.0;
            let gy = (sample_lod(p.x, p.y + step, 1.0) - sample_lod(p.x, p.y - step, 1.0)) / 255.0;
            t = vec3<f32>(dot(gy, gy), -dot(gx, gy), dot(gx, gx));
            t /= sqrt(t.x + t.z + 1e-5);
            weight = 0.004 + op.f[0].w * 0.15;
        }
        case 1u: { weight = 1.0; }
        case 2u: {
            let v = p - op.f[0].xy;
            let d = vec2<f32>(-v.y, v.x) / max(length(v), 1e-3);
            t = vec3<f32>(d.x * d.x, d.x * d.y, d.y * d.y);
            weight = op.f[0].w * 0.5;
        }
        default: {
            var d = vec2<f32>(0.0);
            for (var k = 0u; k < 9u; k++) {
                let c = vec2<f32>(unit(hash3(k, op.g.w, 1u)) * f32(op.head.y), unit(hash3(k, op.g.w, 2u)) * f32(op.head.z));
                let v = (p - c) / op.f[1].z;
                d += vec2<f32>(-v.y, v.x) / (dot(v, v) + 0.02) * select(-1.0, 1.0, (k & 1u) == 0u);
            }
            d /= max(length(d), 1e-5);
            t = vec3<f32>(d.x * d.x, d.x * d.y, d.y * d.y);
            weight = op.f[0].w * 0.5;
        }
    }
    t += vec3<f32>(swirl.x * swirl.x, swirl.x * swirl.y, swirl.y * swirl.y) * weight;
    dst[i * 4u] = bitcast<u32>(t.x);
    dst[i * 4u + 1u] = bitcast<u32>(t.y);
    dst[i * 4u + 2u] = bitcast<u32>(t.z);
    dst[i * 4u + 3u] = 0u;
}
