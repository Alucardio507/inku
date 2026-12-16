@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<storage, read> cells: array<u32>;
@group(0) @binding(3) var<uniform> u: As;
@group(0) @binding(4) var<storage, read> tab: array<u32>;

fn edge_l(cx: i32, cy: i32, dx: i32, dy: i32) -> i32 {
    let x = u32(clamp(cx + dx, 0, i32(u.b.x) - 1));
    let y = u32(clamp(cy + dy, 0, i32(u.b.y) - 1));
    let c = cells[y * u.b.x + x];
    return i32(cell_luma(c) * (c >> 24u) / 255u);
}

fn ink_at(g: u32, gx: u32, gy: u32) -> bool {
    let word = tab[u.d.y + 2u * g + gy / 4u];
    return ((word >> ((gy % 4u) * 8u + gx)) & 1u) == 1u;
}

fn premul(c: u32, a: u32) -> u32 {
    var o = vec3<u32>(c & 255u, (c >> 8u) & 255u, (c >> 16u) & 255u);
    if (a != 255u) {
        o = (o * a + vec3<u32>(127u)) / 255u;
    }
    return o.x | (o.y << 8u) | (o.z << 16u) | (a << 24u);
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= u.d.z) { return; }
    let x = i % u.a.x;
    let y = i / u.a.x;
    let cx = x / u.a.z;
    let cy = y / u.a.w;
    let cell = cells[cy * u.b.x + cx];
    let a = cell >> 24u;
    if (a == 0u) {
        dst[i] = 0u;
        return;
    }
    var g = tab[cell_luma(cell)];
    if (u.b.z != 0xffffffffu) {
        let ix = i32(cx);
        let iy = i32(cy);
        let gx = edge_l(ix, iy, 1, -1) + 2 * edge_l(ix, iy, 1, 0) + edge_l(ix, iy, 1, 1)
            - edge_l(ix, iy, -1, -1) - 2 * edge_l(ix, iy, -1, 0) - edge_l(ix, iy, -1, 1);
        let gy = edge_l(ix, iy, -1, 1) + 2 * edge_l(ix, iy, 0, 1) + edge_l(ix, iy, 1, 1)
            - edge_l(ix, iy, -1, -1) - 2 * edge_l(ix, iy, 0, -1) - edge_l(ix, iy, 1, -1);
        if (u32(gx * gx + gy * gy) >= u.b.z) {
            let ax = abs(gx);
            let ay = abs(gy);
            var dir = 3u;
            if (5 * ay <= 2 * ax) {
                dir = 0u;
            } else if (5 * ax <= 2 * ay) {
                dir = 1u;
            } else if ((gx > 0) == (gy > 0)) {
                dir = 2u;
            }
            g = tab[256u + dir];
        }
    }
    let gx = (x % u.a.z) * 6u / u.a.z;
    let gy = (y % u.a.w) * 8u / u.a.w;
    let on = ink_at(g, gx, gy) || (u.b.w != 0u && gx > 0u && ink_at(g, gx - 1u, gy));
    if (on) {
        if (u.c.x == 0u) {
            dst[i] = premul(cell, a);
        } else if (u.c.x == 1u) {
            dst[i] = src[i];
        } else {
            dst[i] = premul(u.c.y, a);
        }
    } else if (u.c.z == 0u) {
        dst[i] = 0u;
    } else if (u.c.z == 1u) {
        dst[i] = premul(u.c.w, a);
    } else {
        let p = src[i];
        let d = (vec3<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u) * u.d.x + vec3<u32>(127u)) / 255u;
        dst[i] = d.x | (d.y << 8u) | (d.z << 16u) | (p & 0xff000000u);
    }
}
