// Notes that last (notes.rs): each of the twelve has its place round the canvas, by fifths and
// clockwise, and its colour; while it is held a petal of light grows there, line by line.

struct Petals {
    light: vec3<f32>, // as red, green and blue see it
    dye: vec2<f32>,   // OKLab a and b
};

// How far out a line of a petal is after `t` seconds, of its furthest.
fn grown(t: f32) -> f32 {
    return 1.0 - exp(-max(t, 0.0) / 1.7);
}

// `round`: how many px a radian is here.
fn petals(away: f32, turn: f32, round: f32) -> Petals {
    let size = u.sound.middle.z;
    var out = Petals(vec3<f32>(0.0), vec2<f32>(0.0));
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
        let whole = grown(note.y);
        let tall = (0.10 + 0.24 * whole) * (1.0 + 0.6 * loose);
        let wide = (0.06 + 0.08 * whole) * (1.0 + 0.6 * loose);
        if abs(off) > 2.2 * wide || far > 2.2 * tall {
            continue;
        }
        // A petal of gas: a little narrower where it stands on the canvas, round at its tip. (Let go
        // of, it comes off the canvas and thins out as it goes.)
        let y = far / tall;
        let waist = 0.75 + 0.45 * smoothstep(0.0, 0.7, y);
        let x = off / (wide * waist);
        let r = sqrt(x * x + y * y);
        let root = smoothstep(0.0, 0.05, far) * smoothstep(0.45 * loose - 0.35, 0.45 * loose, y);
        let body = exp(-1.5 * r * r) * (0.55 + 0.45 * smoothstep(0.0, 0.8, r));
        // A line for every beat it has lasted, up to three, each growing after the one before.
        var lines = vec3<f32>(0.0);
        let grain = max(length(vec2<f32>(x / (wide * waist), y / tall)) / max(r, 0.05), 1e-3); // (how fast r grows, per size)
        for (var j = 0; j < 3; j++) {
            let t = note.y - f32(j) * note.w;
            if t <= 0.0 {
                break;
            }
            let at_ = max(grown(t) / max(whole, 0.05) * (1.0 - 0.27 * f32(j)), 0.05);
            let d = (r - at_) / grain * size;
            lines += thread(d, size * (0.0016 + 0.004 * loose), size * (0.0022 + 0.004 * loose)) * smoothstep(0.0, 0.5, t) * (1.0 - 0.18 * f32(j));
        }
        let v = note.x * root;
        out.light += v * (0.80 * body + 0.38 * lines);
        out.dye += u.sound.long[2 * i + 1].xy * v * (3.2 * body + 1.3 * lines.y);
    }
    return out;
}
