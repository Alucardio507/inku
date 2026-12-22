// The pointer's wake (wake.rs): the background is a liquid it stirs. How far what shows at a
// screen point is dragged along (px), and how much the surface tilts there.
fn wake(s: vec2<f32>) -> vec3<f32> {
    var off = vec2<f32>(0.0);
    var tilt = 0.0;
    if u.wake[0].w <= 0.0 && u.wake[1].w <= 0.0 {
        return vec3<f32>(0.0);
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
    return vec3<f32>(off, tilt);
}
