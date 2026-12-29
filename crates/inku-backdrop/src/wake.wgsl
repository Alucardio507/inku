// The pointer's wake (wake.rs): the background is a liquid it stirs. How far what shows at a
// place is dragged along (px), and how much the surface tilts there.
fn wake(s: vec2<f32>) -> vec3<f32> {
    var off = vec2<f32>(0.0);
    var tilt = 0.0;
    if u.warp[1].w == 0.0 {
        return vec3<f32>(0.0); // (nothing is stirred)
    }
    for (var i = 0; i < 12; i++) {
        let at_ = u.wake[i * 2];  // where (x, y), how wide (px), strength
        let way = u.wake[i * 2 + 1]; // the way it went (px, x and y)
        if at_.w <= 0.0 {
            continue;
        }
        let v = (s - at_.xy) / at_.z;
        let r2 = dot(v, v);
        if r2 > 9.0 {
            continue;
        }
        let g = exp(-r2) * at_.w;
        // Along with it, and flowing back round both its sides (as a liquid does: none is lost).
        off -= g * (way.xy * (1.0 - r2) + v * dot(v, way.xy));
        tilt += g * dot(v, way.xy) / at_.z;
    }
    // Held down, the liquid is drawn in under the pointer, and stands up round it as it swings back.
    for (var i = 24; i < 28; i++) {
        let dent = u.wake[i]; // where, how wide (px), how deep
        if abs(dent.w) < 0.001 {
            continue;
        }
        let v = (s - dent.xy) / dent.z;
        let r2 = dot(v, v);
        if r2 < 9.0 {
            let g = exp(-r2) * dent.w;
            off += v * dent.z * 0.85 * g;
            tilt += (r2 - 0.35) * g * 1.5;
        }
    }
    // The ripples a press and its end send out: a crest with a trough on either side. They run through each other.
    var run = vec2<f32>(0.0);
    for (var i = 28; i < 44; i++) {
        let r = u.wake[i]; // where, how far out (px), how strong
        if r.w <= 0.0 {
            continue;
        }
        let v = s - r.xy;
        let far = length(v);
        let x = (far - r.z) / (26.0 + 0.07 * r.z);
        if abs(x) > 3.0 {
            continue;
        }
        let g = exp(-x * x) * r.w * smoothstep(0.0, 40.0, far);
        run += v / max(far, 1.0) * 34.0 * x * g;
        tilt += (1.0 - 1.4 * x * x) * g * 0.9;
    }
    // (However many meet, it stays water: no tear, no glare.)
    off += run / sqrt(1.0 + dot(run, run) / 4900.0);
    return vec3<f32>(off, tilt / (1.0 + 0.30 * abs(tilt)));
}
