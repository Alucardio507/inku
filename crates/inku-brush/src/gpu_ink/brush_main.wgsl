@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if lid.x == 0u {
        atomicStore(&wg_lo[lid.y], 0u);
        atomicStore(&wg_hi[lid.y], 0u);
    }
    workgroupBarrier();

    if id.x < p.rect.x && id.y < p.rect.y {
        let gx = p.rect.z + id.x;
        let gy = p.rect.w + id.y;
        let at = slot_index(gx, gy);
        let before = alpha_at(at);
        var current = before;
        let pixel = vec2<f32>(f32(i32(gx) - p.origin.x) + 0.5, f32(i32(gy) - p.origin.y) + 0.5);
        let grain = grain_factor(gx, gy);
        // The alpha accumulator is quantised after each dab just like the CPU path.
        for (var k = 0u; k < p.batch.x; k = k + 1u) {
            let dab = dabs[p.batch.z + k];
            let c = dab_coverage_at(pixel, dab) * grain;
            if c > 0.0 {
                let flow = clamp(dab.more.x, 0.01, 1.0);
                let old = f32(current) / 65535.0;
                let af = min(c * dab.extra.x, 1.0) * flow;
                let maximum = max(old, af);
                var raised = maximum;
                if flow < 1.0 {
                    let lut_index = u32(clamp(af * 1023.0 + 0.5, 0.0, 1023.0));
                    let amount = flow_table[lut_index >> 2u][lut_index & 3u];
                    let built = old + amount * (1.0 - old);
                    raised = maximum + (built - maximum) * (1.0 - flow);
                }
                let quantized = u32(clamp(raised, 0.0, 1.0) * 65535.0 + 0.5);
                current = max(current, quantized);
            }
        }

        if current != before {
            alpha_raise(at, before, current);
            atomicMax(&wg_lo[lid.y], 0xFFFFFFFFu - id.x);
            atomicMax(&wg_hi[lid.y], id.x + 1u);
        }

        let opacity = (f32(current) / 65535.0) * p.ink.w;
        let base = base_pixels[at];
        var out_pixel = base;
        if opacity >= 0.001 {
            out_pixel = pack_pixel(composite(base, opacity), round_threshold(gx, gy, p.bases.z));
        }
        painted_pixels[p.bases.x + id.y * p.rect.x + id.x] = out_pixel;
    }
    workgroupBarrier();

    // One global atomic pair per row of the workgroup instead of one per changed pixel.
    if lid.x == 0u && id.y < p.rect.y {
        let hi = atomicLoad(&wg_hi[lid.y]);
        if hi != 0u {
            let word = p.bases.y + id.y * 2u;
            atomicMax(&row_spans[word], atomicLoad(&wg_lo[lid.y]));
            atomicMax(&row_spans[word + 1u], hi);
        }
    }
}
