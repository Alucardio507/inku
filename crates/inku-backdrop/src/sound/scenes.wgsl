// What is looked up of the sound by its pitch, and the light at the canvas's border.
struct Sheet {
    a: f32, // light in the bass's colour
    b: f32, // light in the voice's colour
};

fn band(i: i32) -> f32 {
    return u.sound.bands[i / 4][i % 4];
}

// The loudness at a pitch, 0 = the lowest range .. 1 = the highest, on one side (-1 = left .. 1).
fn pitch_at(x: f32, side: f32) -> f32 {
    let y = clamp(x, 0.0, 1.0) * 15.0;
    let i = i32(floor(y));
    let j = min(i + 1, 15);
    let a = band(i) * (1.0 + 0.7 * side * u.sound.pan[i / 4][i % 4]);
    let b = band(j) * (1.0 + 0.7 * side * u.sound.pan[j / 4][j % 4]);
    return mix(a, b, smoothstep(0.0, 1.0, fract(y)));
}

fn note(i: i32) -> f32 {
    let j = (i + 24) % 12;
    return u.sound.notes[j / 4][j % 4];
}

// How loud a pitch (0..1) was `t` samples of the spectrogram ago.
fn kept_at(t: f32, pitch: f32) -> f32 {
    if t < -1.0 || t > 95.0 {
        return 0.0;
    }
    let y = clamp(pitch, 0.0, 1.0) * 47.0;
    let b = i32(floor(y));
    let c = min(b + 1, 47);
    let fy = smoothstep(0.0, 1.0, fract(y));
    let i = i32(floor(t + 0.5));
    let f = t + 0.5 - floor(t + 0.5);
    let w = vec3<f32>(0.5 * (1.0 - f) * (1.0 - f), 0.5 + f * (1.0 - f), 0.5 * f * f);
    var v = 0.0;
    for (var k = 0; k < 3; k++) {
        let j = clamp(i + k - 1, 0, 95) * 12;
        v += w[k] * mix(u.sound.spec[j + b / 4][b % 4], u.sound.spec[j + c / 4][c % 4], fy);
    }
    // (Forgotten little by little: cut off, its end would be a line round the canvas.)
    return v * smoothstep(-1.0, 0.0, t) * smoothstep(95.0, 70.0, t);
}

// Round the canvas, whatever the scene: a light for each note struck, its tail behind it.
fn border(s: vec2<f32>, away: f32) -> Sheet {
    let size = u.sound.middle.z;
    var out = Sheet(0.0, 0.0);
    if away > 0.07 * size {
        return out;
    }
    let half = max(u.d.zw * u.c.z, vec2<f32>(1.0));
    let on = (s - u.sound.middle.xy) / half;
    let turn = atan2(on.x, on.y) / 6.2831853; // (0 = below .. +-0.5 = above)
    for (var i = 0; i < 5; i++) {
        let r = u.sound.runners[i];
        if r.z < 0.01 {
            continue;
        }
        let back = fract((r.x - turn) * r.y + 1.0);
        let tail = exp(-back * 17.0) * smoothstep(0.0, 0.03, back) * smoothstep(1.0, 0.5, back);
        let x = (away - 0.012 * size) / (0.0035 * size);
        let l = r.z * tail * (0.9 * exp(-x * x) + 0.25 * exp(-abs(x) * 0.35));
        out.b += l;
    }
    return out;
}
