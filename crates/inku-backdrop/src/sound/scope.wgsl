// The sound's own shape, drawn as an oscilloscope and a record player draw it (scope.rs).

// The light of a thin line `d` px away, for red, green and blue: a thread with sharp edges, `wide` px to either side, and its glow, so strong.
fn thread(d: f32, split: f32, wide: f32, glow: f32) -> vec3<f32> {
    let x = abs(vec3<f32>(d - split, d, d + split));
    return 1.2 * clamp((wide - x) / u.c.x + 0.5, vec3<f32>(0.0), vec3<f32>(1.0)) * min(2.0 * wide / u.c.x, 1.0) + glow * exp(-x / (6.0 * wide));
}

// How far out the line is at its point `i` = 0..255, on a side (0 = left, 1 = right).
fn line_at(i: i32, side: i32) -> f32 {
    let j = clamp(i, 0, 255);
    // (At rest where its two halves meet.)
    let x = f32(j) / 255.0;
    return u.sound.wave[side * 64 + j / 4][j % 4] * smoothstep(0.0, 0.05, x) * smoothstep(1.0, 0.95, x);
}

// How far from the main line this pixel is (px); `scope` says.
var<private> line_off: f32 = 1e6;

// The main line round the canvas: every pitch at its own place (line.rs), the right side of the
// sound on its right, the left on its left. `round`: how many px a radian is here.
fn scope(away: f32, turn: f32, round: f32) -> vec3<f32> {
    let size = u.sound.middle.z;
    let base = tune(K_LINE_AWAY) * size;
    let tall = u.sound.scope.y * size;
    if u.sound.scope.x < 0.004 || abs(away - base) > tall + 0.05 * size {
        return vec3<f32>(0.0);
    }
    // The nearest of the straight pieces from point to point: its corners stay corners.
    let x = abs(turn) / 3.14159265 * 255.0;
    let apart = 3.14159265 * round / 255.0; // (px from point to point)
    let side = i32(turn > 0.0);
    let reach = clamp(i32(34.0 / apart), 3, 10);
    let first = i32(floor(x)) - reach;
    var start = vec2<f32>((f32(first) - x) * apart, line_at(first, side) * tall - (away - base));
    var near = 1e9;
    for (var i = first + 1; i <= first + 2 * reach + 1; i++) {
        let to = vec2<f32>((f32(i) - x) * apart, line_at(i, side) * tall - (away - base));
        let along = to - start;
        let foot = start + along * clamp(-dot(start, along) / max(dot(along, along), 1e-6), 0.0, 1.0);
        near = min(near, dot(foot, foot));
        start = to;
    }
    // (Signed, for its colours to part: outside or inside of it here.)
    let here = mix(line_at(i32(floor(x)), side), line_at(i32(floor(x)) + 1, side), fract(x)) * tall;
    line_off = sqrt(near);
    let d = sqrt(near) * select(-1.0, 1.0, away - base > here);
    return u.sound.scope.x * thread(d, tune(K_LINE_PART) * size * u.sound.fire.y, clamp(0.0010 * size, 0.9, 2.0) * tune(K_LINE_THICK), tune(K_LINE_GLOW));
}

// The slow part of the sound `ago` samples ago, and how steep it is there.
fn groove_at(ago: f32) -> vec2<f32> {
    let x = ago - u.sound.turn.z;
    if x > 2046.0 {
        return vec2<f32>(0.0);
    }
    let i = i32(floor(x + 0.5));
    let f = x + 0.5 - floor(x + 0.5);
    let j = clamp(vec3<i32>(i - 1, i, i + 1), vec3<i32>(0), vec3<i32>(2047));
    let v = vec3<f32>(u.sound.groove[j.x / 4][j.x % 4], u.sound.groove[j.y / 4][j.y % 4], u.sound.groove[j.z / 4][j.z % 4]);
    return vec2<f32>(dot(v, vec3<f32>(0.5 * (1.0 - f) * (1.0 - f), 0.5 + f * (1.0 - f), 0.5 * f * f)), dot(v, vec3<f32>(f - 1.0, 1.0 - 2.0 * f, f)));
}

// The spiral: a needle goes round the canvas and writes the bass as a groove, which moves out
// turn by turn: a kick is a burst of waves in it, a held note an even ripple, silence a still line.
fn spiral(away: f32, turn: f32, round: f32) -> vec3<f32> {
    let size = u.sound.middle.z;
    let a_turn = u.sound.turn.y; // (samples)
    let pitch = u.sound.scope.z * size;
    let start = 0.092 * size;
    let since = fract(u.sound.turn.x - turn / 6.2831853); // how long ago the needle was here, in turns
    let at_ = (away - start) / pitch - since;
    var out = vec3<f32>(0.0);
    for (var k = 0; k < 2; k++) {
        let n = floor(at_) + f32(k);
        let turns = n + since;
        if turns < 0.0 {
            continue;
        }
        let ago = turns * a_turn;
        let w = groove_at(ago);
        // (How strong it is there, wherever in its swing it is.)
        let strong = min(sqrt(w.x * w.x + 4.0 * w.y * w.y), 1.2);
        let left = mix(1.0, 0.22 + 0.78 * exp(-1.3 * turns), u.sound.turn.w) * exp(-tune(K_LOOK_SPIRAL_FADES) * turns) * smoothstep(2040.0, 700.0, ago) * smoothstep(0.0, 0.05, turns);
        let steep = 0.42 * pitch * w.y * a_turn / 6.2831853 / round;
        let d = (away - start - pitch * (turns + 0.42 * w.x)) / sqrt(1.0 + steep * steep);
        out += thread(d, size * (0.0012 + 0.0013 * turns) * u.sound.fire.y, clamp(0.0005 * size, 0.5, 1.0), 0.13) * left * strong / (1.0 + 0.10 * steep * steep); // (where it is all but upright its lines crowd)
    }
    return out * u.sound.scope.w;
}

// The outline a hit's ring took from the sound as it was let go of, -1..1.
fn shape_of(ring: i32, turn: f32) -> f32 {
    let x = (turn / 6.2831853 + 0.5) * 63.0;
    let i = i32(floor(x + 0.5));
    let f = x + 0.5 - floor(x + 0.5);
    let j = clamp(vec3<i32>(i - 1, i, i + 1), vec3<i32>(0), vec3<i32>(63));
    let v = vec3<f32>(u.sound.shapes[ring * 16 + j.x / 4][j.x % 4], u.sound.shapes[ring * 16 + j.y / 4][j.y % 4], u.sound.shapes[ring * 16 + j.z / 4][j.z % 4]);
    // (At rest straight above, where its two ends meet.)
    return dot(v, vec3<f32>(0.5 * (1.0 - f) * (1.0 - f), 0.5 + f * (1.0 - f), 0.5 * f * f)) * smoothstep(0.0, 9.0, x) * smoothstep(63.0, 54.0, x);
}
