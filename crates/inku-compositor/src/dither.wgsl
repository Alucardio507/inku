// A fixed screen-space dither of under half an 8-bit level, to add to a slow fade: each of its steps is spread over the pixels, so
// that it reads as continuous.
fn dither(pos: vec2<f32>) -> f32 {
    let ign = fract(52.9829189 * fract(dot(floor(pos), vec2<f32>(0.06711056, 0.00583715))));
    return (ign - 0.5) * (0.98 / 255.0);
}
