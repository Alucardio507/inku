// Smooth noise the maths effects share (seeded by `op.g.w`).
fn cell_hash(c: vec2<i32>, k: u32) -> u32 {
    return hash3(bitcast<u32>(c.x), bitcast<u32>(c.y), op.g.w * 64u + k);
}

fn vnoise(q: vec2<f32>, k: u32) -> f32 {
    let f = floor(q);
    let t = q - f;
    let s = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let c = vec2<i32>(f);
    let a = unit(cell_hash(c, k));
    let b = unit(cell_hash(c + vec2<i32>(1, 0), k));
    let d = unit(cell_hash(c + vec2<i32>(0, 1), k));
    let e = unit(cell_hash(c + vec2<i32>(1, 1), k));
    return mix(mix(a, b, s.x), mix(d, e, s.x), s.y) * 2.0 - 1.0;
}

// The curl of a noise field: a flow that swirls and never bunches up.
fn curl(q: vec2<f32>, k: u32) -> vec2<f32> {
    let e = 0.05;
    return vec2<f32>(
        vnoise(q + vec2<f32>(0.0, e), k) - vnoise(q - vec2<f32>(0.0, e), k),
        vnoise(q - vec2<f32>(e, 0.0), k) - vnoise(q + vec2<f32>(e, 0.0), k),
    ) / (2.0 * e);
}
