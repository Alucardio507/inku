// Notes that last (notes.rs): each of the twelve has its place round the canvas, by fifths and
// clockwise, and its colour; while it is held a petal of light stands there, as high as it is strong, drawn in sharp lines that go out through it.

struct Petals {
    inks: vec2<f32>,  // how much of it in the bass's ink, in the voice's
    lines: vec2<f32>, // its sharp lines, the same
};

// How far out a line of a petal is after `t` seconds, of its furthest.
fn grown(t: f32) -> f32 {
    return 1.0 - exp(-max(t, 0.0) / 1.7);
}

// `round`: how many px a radian is here.
fn petals(away: f32, turn: f32, round: f32) -> Petals {
    let size = u.sound.middle.z;
    var out = Petals(vec2<f32>(0.0), vec2<f32>(0.0));
    let clock = u.sound.time.x;
    let far = away / size;
    for (var i = 0; i < 12; i++) {
        let note = u.sound.long[2 * i];
        if note.x < 0.004 {
            continue;
        }
        let loose = note.z;
        // Straight above is the first one. It sways a little, more with the vibrato, as gas does.
        let k = f32(i);
        let sway = far * (0.55 * sin(far * 9.0 - clock * 0.7 + k * 2.1) + 1.1 * u.sound.sides.z * sin(far * 34.0 - u.sound.air.w * 3.0));
        let to = turn - 3.14159265 + k * 0.52359878 + sway;
        let off = (to - 6.2831853 * floor(to / 6.2831853 + 0.5)) * round / size; // (of the size, along the border)
        let own = u.sound.long[2 * i + 1]; // (which ink, how strong it is now, how rough)
        let whole = grown(note.y);
        let tall = (0.06 + tune(K_LOOK_PETAL_TALL) * whole * (0.25 + 0.75 * own.z)) * (1.0 + 0.6 * loose);
        let wide = (0.06 + tune(K_LOOK_PETAL_WIDE) * whole) * (1.0 + 0.6 * loose);
        if abs(off) > 2.2 * wide || far > 2.2 * tall {
            continue;
        }
        // A petal: a little narrower where it stands on the canvas, round at its tip. (Let go
        // of, it comes off the canvas and thins out as it goes.)
        let y = far / tall;
        let waist = 0.75 + 0.45 * smoothstep(0.0, 0.7, y);
        let x = off / (wide * waist);
        // (Rough sounds fray its edge.)
        let r = sqrt(x * x + y * y) * (1.0 + 0.30 * own.w * sin(x * 9.0 + clock * 1.3) * sin(y * 11.0 - clock));
        let root = smoothstep(0.0, 0.05, far) * smoothstep(0.45 * loose - 0.35, 0.45 * loose, y);
        let inside = clamp((1.0 - r) * 40.0, 0.0, 1.0);
        let body = 0.75 * inside * (0.25 + 0.75 * r * r) + 0.35 * exp(-3.0 * max(r - 1.0, 0.0) / 0.35) * (1.0 - inside);
        // Its rim is a sharp line, bolder while the note is strong, and more go out through it, one after the other: it sounds.
        let grain = max(length(vec2<f32>(x / (wide * waist), y / tall)) / max(r, 0.05), 1e-3) / size; // (how fast r grows, per px)
        let fine_ = clamp(size / 1500.0, 0.75, 1.6);
        var line = (0.55 + 0.45 * own.z) * stroke((r - 1.0) / grain, (0.7 + 1.1 * own.z) * fine_);
        for (var j = 0; j < 3; j++) {
            let t = fract(f32(j) / 3.0 + note.y / (2.0 * max(note.w, 0.25)));
            line = max(line, 0.75 * own.z * sin(3.14159265 * t) * stroke((r - 0.15 - 0.85 * t) / grain, 0.5 * fine_));
        }
        let v = note.x * root;
        out.inks += own.xy * v * body * (0.55 + 0.45 * own.z);
        out.lines = max(out.lines, own.xy * min(1.5 * v, 1.0) * line / (1.0 + 2.0 * loose));
    }
    return out;
}
