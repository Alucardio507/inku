fn sinc(x: f32) -> f32 {
    if abs(x) < 1.0e-6 { return 1.0; }
    let p = 3.141592653589793 * x;
    return sin(p) / p;
}

fn lanczos3(x: f32) -> f32 {
    if abs(x) >= 3.0 { return 0.0; }
    return sinc(x) * sinc(x / 3.0);
}

// The filtered value of reduced texel `along` (on the filtered axis), `across` the other.
fn lanczos(tile: u32, along: u32, across: u32) -> vec4<f32> {
    let scale = f32(mp.factor);
    let centre = (f32(along) + 0.5) * scale - 0.5;
    let radius = 3.0 * scale;
    let first = i32(floor(centre - radius));
    let last = i32(ceil(centre + radius));
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var s = first; s <= last; s = s + 1) {
        let weight = lanczos3((f32(s) - centre) / scale);
        if weight == 0.0 { continue; }
        let clamped = u32(clamp(s, 0, i32(mp.src_side) - 1));
        sum += tap(tile, clamped, across) * weight;
        total += weight;
    }
    return select(sum, sum / total, abs(total) > 1.0e-6);
}
