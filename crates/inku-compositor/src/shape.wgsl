struct Shape {
    m: vec4<f32>,     // frame px (logical) -> shape space, linear part: (m.x, m.y) image of x, (m.z, m.w) of y
    t: vec4<f32>,     // translation (x, y); device px per shape unit; edge: 0.5 centred on the outline, 0 just inside it
    rect: vec4<f32>,  // bounds x0, y0, x1, y1 (shape space)
    kind: vec4<f32>,  // kind (-1 no shape, 0 rounded rectangle); corner radius (shape units)
};

fn shape_point(s: Shape, device: vec2<f32>, scale: f32) -> vec2<f32> {
    let p = device / scale;
    return vec2<f32>(s.m.x * p.x + s.m.z * p.y, s.m.y * p.x + s.m.w * p.y) + s.t.xy;
}

// Signed distance (shape units) to the outline, negative inside. New shapes go here.
fn shape_distance(s: Shape, q: vec2<f32>) -> f32 {
    // kind 0: a rectangle with round corners.
    let c = (s.rect.xy + s.rect.zw) * 0.5;
    let h = (s.rect.zw - s.rect.xy) * 0.5;
    let r = clamp(s.kind.y, 0.0, min(h.x, h.y));
    let d = abs(q - c) - h + r;
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - r;
}

// How much of the device pixel centred at `device` the shape covers (antialiased over one pixel).
fn shape_coverage(s: Shape, device: vec2<f32>, scale: f32) -> f32 {
    if s.kind.x < 0.0 {
        return 1.0;
    }
    let d = shape_distance(s, shape_point(s, device, scale)) * s.t.z;
    return clamp(s.t.w - d, 0.0, 1.0);
}
