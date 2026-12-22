// The sound's own shape, drawn as an oscilloscope and a record player draw it (scope.rs).

// The light of a thin line `d` px away, for red, green and blue: a bright thread and its glow.
fn thread(d: f32, split: f32, wide: f32) -> vec3<f32> {
    let x = abs(vec3<f32>(d - split, d, d + split)) / wide;
    return exp(-x * x) + 0.34 * exp(-x * 0.17);
}

// The wave now at `x` = 0..255 along it, on a side (0 = left, 1 = right), and how steep it is there.
fn wave_at(x: f32, side: i32) -> vec2<f32> {
    let i = i32(floor(x + 0.5));
    let f = x + 0.5 - floor(x + 0.5);
    let j = clamp(vec3<i32>(i - 1, i, i + 1), vec3<i32>(0), vec3<i32>(255));
    let v = vec3<f32>(u.sound.wave[side * 64 + j.x / 4][j.x % 4], u.sound.wave[side * 64 + j.y / 4][j.y % 4], u.sound.wave[side * 64 + j.z / 4][j.z % 4]);
    return vec2<f32>(dot(v, vec3<f32>(0.5 * (1.0 - f) * (1.0 - f), 0.5 + f * (1.0 - f), 0.5 * f * f)), dot(v, vec3<f32>(f - 1.0, 1.0 - 2.0 * f, f)));
}

// The oscilloscope: one line round the canvas, the right side of the sound on its right, the left
// on its left. `round`: how many px a radian is here.
fn scope(away: f32, turn: f32, round: f32) -> vec3<f32> {
    let size = u.sound.middle.z;
    let base = 0.040 * size;
    let tall = u.sound.scope.y * size;
    if u.sound.scope.x < 0.004 || abs(away - base) > tall + 0.05 * size {
        return vec3<f32>(0.0);
    }
    let x = abs(turn) / 3.14159265;
    // (At rest where its two halves meet.)
    let ends = smoothstep(0.0, 0.14, x) * smoothstep(1.0, 0.86, x);
    let w = wave_at(x * 255.0, i32(turn > 0.0)) * ends * tall;
    let steep = w.y * 255.0 / 3.14159265 / round;
    let d = (away - base - w.x) / sqrt(1.0 + steep * steep);
    return u.sound.scope.x * thread(d, 0.0022 * size, 0.0014 * size);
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
    let start = 0.075 * size;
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
        let left = smoothstep(2040.0, 700.0, ago) * smoothstep(0.0, 0.05, turns);
        let steep = 0.42 * pitch * w.y * a_turn / 6.2831853 / round;
        let d = (away - start - pitch * (turns + 0.42 * w.x)) / sqrt(1.0 + steep * steep);
        out += thread(d, size * (0.0012 + 0.0013 * turns), size * (0.0014 + 0.0005 * turns)) * left * (0.10 + 0.90 * strong) / (1.0 + 0.10 * steep * steep); // (where it is all but upright its lines crowd)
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
