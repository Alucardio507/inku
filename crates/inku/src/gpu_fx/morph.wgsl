struct Mo {
    a: vec4<u32>,   // width, height, mode, step (0 cross, 1 across, 2 down)
    b: vec4<u32>,   // take the minimum, key (0 channels, 1 brightness), roughness seed, -
    f: vec4<f32>,   // roughness, strength
}
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read> orig: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;
@group(0) @binding(3) var<uniform> mo: Mo;

// `effects::paper_light`.
fn paper_light(p: u32) -> u32 {
    return (54u * (p & 255u) + 183u * ((p >> 8u) & 255u) + 18u * ((p >> 16u) & 255u)) / 255u + (255u - (p >> 24u));
}

fn bytes(p: u32) -> vec4<u32> {
    return vec4<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u, p >> 24u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    let w = mo.a.x;
    let h = mo.a.y;
    if (i >= w * h) { return; }
    if (mo.a.z == 1u) {
        // `lerp_pixel(original, eroded, strength)`.
        let x = bytes(orig[i]);
        let y = bytes(src[i]);
        var o = vec4<u32>(0u);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let a = f32(x[k]);
            o[k] = u32(clamp(floor(a + (f32(y[k]) - a) * mo.f.y + 0.5), 0.0, 255.0));
        }
        dst[i] = min(o.x, o.w) | (min(o.y, o.w) << 8u) | (min(o.z, o.w) << 16u) | (o.w << 24u);
        return;
    }
    let x = i % w;
    let y = i / w;
    let xm = x - min(x, 1u);
    let xp = min(x + 1u, w - 1u);
    let ym = y - min(y, 1u);
    let yp = min(y + 1u, h - 1u);
    let here = src[i];
    var c = array<u32, 5>(here, src[y * w + xm], src[y * w + xp], src[ym * w + x], src[yp * w + x]);
    if (mo.a.w == 1u) {
        c[3] = here;
        c[4] = here;
    } else if (mo.a.w == 2u) {
        c[1] = src[ym * w + x];
        c[2] = src[yp * w + x];
        c[3] = here;
        c[4] = here;
    }
    let take_min = mo.b.x == 1u;
    var v = c[0];
    if (mo.b.y == 0u) {
        var o = bytes(c[0]);
        for (var k = 1u; k < 5u; k = k + 1u) {
            let q = bytes(c[k]);
            o = select(max(o, q), min(o, q), take_min);
        }
        v = o.x | (o.y << 8u) | (o.z << 16u) | (o.w << 24u);
    } else {
        var best_key = paper_light(v);
        for (var k = 1u; k < 5u; k = k + 1u) {
            let key = paper_light(c[k]);
            if ((take_min && key < best_key) || (!take_min && key > best_key)) {
                v = c[k];
                best_key = key;
            }
        }
    }
    if (mo.f.x > 0.0 && unit(hash3(x, y, mo.b.z)) < mo.f.x) {
        v = here;
    }
    dst[i] = v;
}
