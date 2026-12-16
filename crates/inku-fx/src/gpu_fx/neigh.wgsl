struct Nb {
    head: vec4<u32>,   // x = mode, y = width, z = height, w = pixel count
    f: vec4<f32>,
    g: vec4<u32>,      // x = Emboss: keep colours
    // i / 255 for every byte i, worked out on the CPU: a division in the shader may be done as a
    // multiplication by 1/255, which rounds differently now and then.
    div: array<vec4<f32>, 64>,
}
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> aux: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> nb: Nb;

fn over255(i: u32) -> f32 {
    return nb.div[i >> 2u][i & 3u];
}

// (Of the premultiplied bytes, as `run_emboss` builds its height map.)
fn height(i: u32) -> f32 {
    let p = src[i];
    return over255(luma8(vec4<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u, p >> 24u)));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= nb.head.w) { return; }
    let w = nb.head.y;
    let h = nb.head.z;
    let p = src[i];
    let mode = nb.head.x;

    if (mode == 1u) {
        // Glow, the bright part: premultiplied bytes scaled by how far over the threshold the
        // brightness is (truncated, as `as u8`). f = (threshold, ...)
        let l = over255(luma8(straight(p)));
        let k = clamp((l - nb.f.x) / (1.0 - nb.f.x + 1e-3), 0.0, 1.0);
        let o = vec4<u32>(bytes(p) * k);
        dst[i] = o.x | (o.y << 8u) | (o.z << 16u) | (o.w << 24u);
    } else if (mode == 2u) {
        // Sharpen: original + (original - blurred) * amount, kept under alpha. f = (amount, ...)
        let a = bytes(p);
        let b = bytes(aux[i]);
        let d = a.xyz + (a.xyz - b.xyz) * nb.f.x;
        let o = vec3<u32>(clamp(floor(d + vec3<f32>(0.5)), vec3<f32>(0.0), vec3<f32>(a.w)));
        dst[i] = o.x | (o.y << 8u) | (o.z << 16u) | (p & 0xff000000u);
    } else if (mode == 3u) {
        // Glow, added over the original. f = (intensity, ...)
        let a = bytes(p);
        let g = bytes(aux[i]);
        let k = nb.f.x;
        let alpha = a.w + g.w * k * (1.0 - a.w / 255.0);
        dst[i] = pack(vec4<f32>(a.xyz + g.xyz * k, alpha));
    } else {
        // Emboss: the brightness slope against the light. f = (light x, light y, depth)
        let al = p >> 24u;
        if (al == 0u) {
            dst[i] = p;
            return;
        }
        let x = i % w;
        let y = i / w;
        let xm = select(x - 1u, 0u, x == 0u);
        let xp = min(x + 1u, w - 1u);
        let ym = select(y - 1u, 0u, y == 0u);
        let yp = min(y + 1u, h - 1u);
        let gx = (height(y * w + xp) - height(y * w + xm)) / 2.0;
        let gy = (height(yp * w + x) - height(ym * w + x)) / 2.0;
        let lit = 0.5 - (gx * nb.f.x + gy * nb.f.y) * nb.f.z;
        if (nb.g.x == 1u) {
            let s = straight(p);
            let k = clamp(lit, 0.0, 1.0) * 2.0;
            let c = vec3<f32>(over255(s.x), over255(s.y), over255(s.z));
            dst[i] = from_f(c * k, over255(s.w));
        } else {
            let g = clamp(lit, 0.0, 1.0);
            dst[i] = from_f(vec3<f32>(g), over255(al));
        }
    }
}
