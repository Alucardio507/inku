// The mood of the sound (feel.rs).

// How near the window's border a place is, 0..1, `reach` px deep; round in the corners.
fn border(screen: vec2<f32>, reach: f32) -> f32 {
    let far = max(u.a.xy * u.c.xy - screen, vec2<f32>(0.0));
    let near = max(screen, vec2<f32>(0.0));
    let a = 1.0 - exp(-near / reach);
    let b = 1.0 - exp(-far / reach);
    return 1.0 - a.x * a.y * b.x * b.y;
}

fn note(i: i32) -> f32 {
    let j = (i + 12) % 12;
    return u.sound.notes[j / 4][j % 4];
}

// Curtains of light hanging in from the window's border, one for each of the twelve notes, those
// that go together side by side: a chord lights a few, the next one lets them drift on.
fn aurora(screen: vec2<f32>, turn: f32) -> f32 {
    let size = u.sound.middle.z;
    let drift = u.sound.slow.y;
    let sway = turn + 0.22 * sin(turn * 2.0 + drift * 0.5) + 0.12 * sin(turn * 5.0 - drift * 0.8);
    let x = (sway / 6.2831853 + 1.5) * 12.0;
    let i = i32(floor(x + 0.5));
    let f = x + 0.5 - floor(x + 0.5);
    let loud = 0.5 * (1.0 - f) * (1.0 - f) * note(i - 1) + (0.5 + f * (1.0 - f)) * note(i) + 0.5 * f * f * note(i + 1);
    // A wide sound reaches further in, and so does one that has had time to unfold.
    let deep = size * (0.05 + 0.17 * loud * (0.7 + 0.6 * u.sound.air.x) * (0.7 + 0.6 * u.sound.slow.x));
    let folds = 0.72 + 0.28 * sin(turn * 11.0 + 2.0 * sin(turn * 3.0 + drift * 0.6) + drift) * sin(turn * 7.0 - drift * 0.7);
    return loud * folds * border(screen, deep) * (0.75 + 0.5 * u.sound.slow.w);
}
