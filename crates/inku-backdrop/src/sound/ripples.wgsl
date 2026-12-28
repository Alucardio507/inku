// Ripples: the sound itself, running through everything. Every pitch, from the lowest to the
// highest, is a wave of its own that leaves the canvas as loud as it was heard: deep ones long and
// heavy, high ones short and fine, some straight out, some winding round it. All that is drawn is
// drawn through them (sound.wgsl), so every effect is bent by every pitch.
const RIPPLES = 24;

// How loud two neighbouring fine pitch steps were, `t` samples of the spectrogram ago, for four waves at a time.
fn kept_four(t: f32, i: i32) -> vec4<f32> {
    let at = clamp(t, 0.0, 94.0);
    let j = i32(at) * 12 + i * 2;
    let f = fract(at);
    let a = mix(u.sound.spec[j], u.sound.spec[j + 12], f);
    let b = mix(u.sound.spec[j + 1], u.sound.spec[j + 13], f);
    return 0.5 * vec4<f32>(a.x + a.y, a.z + a.w, b.x + b.y, b.z + b.w);
}

// How far the picture is moved here (px), how high the long waves stand, and the short ones.
fn ripples(s: vec2<f32>) -> vec4<f32> {
    let size = u.sound.middle.z;
    let away = max(canvas_distance(s), 0.0);
    let e = 6.0;
    let grown = vec2<f32>(
        canvas_distance(s + vec2<f32>(e, 0.0)) - canvas_distance(s - vec2<f32>(e, 0.0)),
        canvas_distance(s + vec2<f32>(0.0, e)) - canvas_distance(s - vec2<f32>(0.0, e)));
    let out = grown / max(length(grown), 1e-3);
    let on = s - u.sound.middle.xy;
    let turn = atan2(on.x, on.y);
    let side = clamp(on.x / (0.35 * size), -1.0, 1.0);
    let rounder = loosened(s, away).x;
    let ago = rounder * u.sound.how.y * 0.4 - u.sound.hit.w;
    let fades = exp(-away / (tune(K_RIPPLE_FAR) * u.sound.how.w));
    var moved = vec2<f32>(0.0); // (out, along)
    var high = vec2<f32>(0.0);
    for (var g = 0; g < RIPPLES / 4; g++) {
        var loud = kept_four(ago, g);
        // An echo is the same again, on its way a little later. (It swells up where it begins: there at once, it would
        // tear all that is seen through it along a line round the canvas.)
        let after = ago - u.sound.room.z;
        if u.sound.room.y > 0.0 && after > 0.0 {
            loud += 0.7 * u.sound.room.y * smoothstep(0.0, 12.0, after) * kept_four(after, g);
        }
        for (var c = 0; c < 4; c++) {
            let k = g * 4 + c;
            let b = (k * 2) / 3;
            let x = f32(k) / f32(RIPPLES - 1);
            let long = tune(K_RIPPLE_LONG) * size * pow(tune(K_RIPPLE_SHORT), x);
            // On the side it is heard on; what the two sides do not share is out of step there.
            let v = loud[c] * loud[c] * max(1.0 + 0.9 * side * u.sound.pan[b / 4][b % 4], 0.0);
            let winds = f32(k % 5 - 2) * f32(1 + k / 6);
            let phase = rounder * 6.2831853 / long - u.sound.phases[g][c] + winds * turn + 1.6 * side * u.sound.apart[b / 4][b % 4];
            let much = tune(K_RIPPLE_HIGH) * size * pow(long / (0.30 * size), 0.8) * v;
            let up = sin(phase);
            if k % 3 == 2 {
                moved.y += much * up;
            } else {
                moved.x += much * up;
            }
            high += v * up * vec2<f32>(1.0 - x, x);
        }
    }
    moved *= fades;
    moved /= sqrt(1.0 + dot(moved, moved) / (0.0007 * size * size));
    return vec4<f32>(out * moved.x + vec2<f32>(-out.y, out.x) * moved.y, high * fades * 0.25);
}
