@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> pre: array<f32>;
@group(0) @binding(2) var<uniform> mp: Mp;

// Every line is summed by one thread, one value after another (the order is the CPU's, and so is
// every rounding): only how the values are fetched can be made faster.
//
// Rows go through a shared tile, 64 rows x 64 columns: the workgroup reads it a row at a time
// (neighbouring threads on neighbouring pixels), then each thread sums its own row from it.
// Read from memory a row a thread, the row scan took three times as long as this.
const TILE: u32 = 64u;
const PITCH4: u32 = 17u; // a row of the tile in vec4s (one spare: neighbouring rows in other banks)
var<workgroup> tile: array<vec4<f32>, 1088>; // TILE * PITCH4

fn scan_rows(wg: u32, li: u32) {
    let w = mp.head.x;
    let h = mp.head.y;
    let row0 = wg * TILE;
    let last = w * h - 1u;
    var acc = 0.0;
    for (var c0 = 0u; c0 < w; c0 = c0 + TILE) {
        let c = c0 + li;
        // Sixteen loads at a time, written out, so they are all in flight together (as a
        // 64-step loop RADV kept them one after another: no faster than a row a thread).
        let inside = c < w;
        for (var r = 0u; r < TILE; r = r + 16u) {
            let at = (row0 + r) * w + c;
            let v0 = src[min(at + 0u * w, last)];
            let v1 = src[min(at + 1u * w, last)];
            let v2 = src[min(at + 2u * w, last)];
            let v3 = src[min(at + 3u * w, last)];
            let v4 = src[min(at + 4u * w, last)];
            let v5 = src[min(at + 5u * w, last)];
            let v6 = src[min(at + 6u * w, last)];
            let v7 = src[min(at + 7u * w, last)];
            let v8 = src[min(at + 8u * w, last)];
            let v9 = src[min(at + 9u * w, last)];
            let v10 = src[min(at + 10u * w, last)];
            let v11 = src[min(at + 11u * w, last)];
            let v12 = src[min(at + 12u * w, last)];
            let v13 = src[min(at + 13u * w, last)];
            let v14 = src[min(at + 14u * w, last)];
            let v15 = src[min(at + 15u * w, last)];
            tile[(r + 0u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v0, inside && row0 + r + 0u < h);
            tile[(r + 1u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v1, inside && row0 + r + 1u < h);
            tile[(r + 2u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v2, inside && row0 + r + 2u < h);
            tile[(r + 3u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v3, inside && row0 + r + 3u < h);
            tile[(r + 4u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v4, inside && row0 + r + 4u < h);
            tile[(r + 5u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v5, inside && row0 + r + 5u < h);
            tile[(r + 6u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v6, inside && row0 + r + 6u < h);
            tile[(r + 7u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v7, inside && row0 + r + 7u < h);
            tile[(r + 8u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v8, inside && row0 + r + 8u < h);
            tile[(r + 9u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v9, inside && row0 + r + 9u < h);
            tile[(r + 10u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v10, inside && row0 + r + 10u < h);
            tile[(r + 11u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v11, inside && row0 + r + 11u < h);
            tile[(r + 12u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v12, inside && row0 + r + 12u < h);
            tile[(r + 13u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v13, inside && row0 + r + 13u < h);
            tile[(r + 14u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v14, inside && row0 + r + 14u < h);
            tile[(r + 15u) * PITCH4 + li / 4u][li % 4u] = select(0.0, v15, inside && row0 + r + 15u < h);
        }
        workgroupBarrier();
        // (Past the last column the values are 0 and never stored: adding them changes nothing
        // that is kept.)
        for (var q = 0u; q < 16u; q = q + 4u) {
            let at = li * PITCH4 + q;
            // (Four vec4 reads for sixteen values: faster than one value at a time.)
            let s = array<vec4<f32>, 4>(tile[at], tile[at + 1u], tile[at + 2u], tile[at + 3u]);
            var o: array<vec4<f32>, 4>;
            for (var j = 0u; j < 4u; j = j + 1u) {
                for (var x = 0u; x < 4u; x = x + 1u) {
                    acc = acc + s[j][x];
                    o[j][x] = acc;
                }
            }
            tile[at] = o[0];
            tile[at + 1u] = o[1];
            tile[at + 2u] = o[2];
            tile[at + 3u] = o[3];
        }
        workgroupBarrier();
        for (var r = 0u; r < TILE; r = r + 1u) {
            if (c < w && row0 + r < h) {
                pre[(row0 + r) * w + c] = tile[r * PITCH4 + li / 4u][li % 4u];
            }
        }
        workgroupBarrier();
    }
}

// Columns: a thread per column, its neighbours on the neighbouring columns (the reads combine).
fn scan_columns(x: u32) {
    let w = mp.head.x;
    let n = mp.head.y;
    if (x >= w) { return; }
    let step = w;
    let base = x;
    var acc = 0.0;
    var i = 0u;
    // Sixteen loads, then their sums: the loads do not wait on the sums. (Written out: as a
    // loop over an array, RADV kept the array in memory and the scan took 1.8x as long.)
    for (; i + 16u <= n; i = i + 16u) {
        let at = base + i * step;
        let v0 = src[at + 0u * step];
        let v1 = src[at + 1u * step];
        let v2 = src[at + 2u * step];
        let v3 = src[at + 3u * step];
        let v4 = src[at + 4u * step];
        let v5 = src[at + 5u * step];
        let v6 = src[at + 6u * step];
        let v7 = src[at + 7u * step];
        let v8 = src[at + 8u * step];
        let v9 = src[at + 9u * step];
        let v10 = src[at + 10u * step];
        let v11 = src[at + 11u * step];
        let v12 = src[at + 12u * step];
        let v13 = src[at + 13u * step];
        let v14 = src[at + 14u * step];
        let v15 = src[at + 15u * step];
        acc = acc + v0;
        pre[at + 0u * step] = acc;
        acc = acc + v1;
        pre[at + 1u * step] = acc;
        acc = acc + v2;
        pre[at + 2u * step] = acc;
        acc = acc + v3;
        pre[at + 3u * step] = acc;
        acc = acc + v4;
        pre[at + 4u * step] = acc;
        acc = acc + v5;
        pre[at + 5u * step] = acc;
        acc = acc + v6;
        pre[at + 6u * step] = acc;
        acc = acc + v7;
        pre[at + 7u * step] = acc;
        acc = acc + v8;
        pre[at + 8u * step] = acc;
        acc = acc + v9;
        pre[at + 9u * step] = acc;
        acc = acc + v10;
        pre[at + 10u * step] = acc;
        acc = acc + v11;
        pre[at + 11u * step] = acc;
        acc = acc + v12;
        pre[at + 12u * step] = acc;
        acc = acc + v13;
        pre[at + 13u * step] = acc;
        acc = acc + v14;
        pre[at + 14u * step] = acc;
        acc = acc + v15;
        pre[at + 15u * step] = acc;
    }
    for (; i < n; i = i + 1u) {
        let at = base + i * step;
        acc = acc + src[at];
        pre[at] = acc;
    }
}

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) li: u32, @builtin(global_invocation_id) gid: vec3<u32>) {
    if (mp.g.y == 0u) {
        scan_rows(wg.x, li);
    } else {
        scan_columns(gid.x);
    }
}
