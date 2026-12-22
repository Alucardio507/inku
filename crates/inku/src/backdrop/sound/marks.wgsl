// The shapes the sound leaves around the canvas (marks.rs).

// A pitch range's height in contour line `k`, `x` = 0..15 along the ranges, rounded between them.
fn height(k: i32, x: f32) -> f32 {
    let i = i32(clamp(floor(x + 0.5), 0.0, 15.0));
    let f = clamp(x + 0.5 - f32(i), 0.0, 1.0);
    let i0 = max(i - 1, 0);
    let i2 = min(i + 1, 15);
    let a = u.sound.heights[k * 4 + i0 / 4][i0 % 4];
    let b = u.sound.heights[k * 4 + i / 4][i % 4];
    let c = u.sound.heights[k * 4 + i2 / 4][i2 % 4];
    // (Lying flat at both ends, where the ranges turn round.)
    return (0.5 * (1.0 - f) * (1.0 - f) * a + (0.5 + f * (1.0 - f)) * b + 0.5 * f * f * c) * smoothstep(0.0, 1.5, x) * smoothstep(15.0, 13.5, x);
}

// The contour lines at a place, as ridges in liquid glass: every line is all of the pitch ranges at
// one moment, standing up from it as mountains do from a horizon. (x: how much glass is there;
// y: its slope outwards, which bends what is seen through it; z: the fine bright edge on its crest.)
fn contours(away: f32, turn: f32) -> vec3<f32> {
    let gap = u.sound.flow.x;
    let wide = u.sound.flow.y;
    let first = i32(floor(away / gap - u.sound.flow.z));
    var glass = vec3<f32>(0.0);
    for (var k = max(first - 3, 0); k <= min(first + 2, 11); k++) {
        let style = u.sound.ridges[k];
        if style.z <= 0.0 {
            continue;
        }
        // Lowest straight down, up both sides to the highest; in some scenes several times over.
        let round = abs(turn) / 3.14159265 * style.x;
        let x = (1.0 - abs(1.0 - (round - 2.0 * floor(round * 0.5)))) * 15.0;
        let h = height(k, x);
        let at_ = (f32(k) + u.sound.flow.z) * gap + h * h * 2.6 * gap / sqrt(style.x);
        // (Louder, the thicker the glass.)
        let v = (away - at_) / (wide * (0.7 + 0.8 * h));
        // (Beaded in some scenes: glass gathered into drops along the line, a few per side.)
        let whole = 1.0 - 0.45 * style.y * (0.5 + 0.5 * cos(x * 0.8));
        // (Thinner and fainter the further out it is, gone before the last one's place.)
        let left = clamp(1.0 - (f32(k) + u.sound.flow.z) / 11.0, 0.0, 1.0);
        let old = left * sqrt(left);
        let e = exp(-v * v) * style.z * whole * old * (0.3 + 0.8 * h);
        let crest = v * wide * (0.7 + 0.8 * h) / (0.0011 * u.sound.middle.z);
        glass += vec3<f32>(e, -2.0 * v * e, exp(-crest * crest) * style.z * old * whole * (0.18 + 1.1 * h));
    }
    return glass;
}

// Lights running along the canvas's contour, a tail behind each.
fn running(away: f32, turn: f32) -> f32 {
    let size = u.sound.middle.z;
    var light = 0.0;
    for (var i = 0; i < 5; i++) {
        let r = u.sound.runners[i];
        if r.z <= 0.0 {
            continue;
        }
        let off = (away - size * (0.018 + 0.016 * r.w)) / (0.0022 * size);
        // How far behind the head this is, the way it runs.
        let back = fract((r.x - turn) * r.y / 6.2831853 + 1.0) * 6.2831853;
        let tail = exp(-back * 2.6) * smoothstep(0.0, 0.02, back);
        light += r.z * tail * (exp(-off * off) + 0.12 * exp(-abs(off) * 0.35));
    }
    return min(light, 1.2);
}

// Long notes as figures on a sounding plate: light gathers where the plate stands still.
// (x: the light; y: how far it swings there, which bends the picture.)
fn figure(away: f32, turn: f32) -> vec2<f32> {
    let size = u.sound.middle.z;
    var out = vec2<f32>(0.0);
    for (var i = 0; i < 3; i++) {
        let f = u.sound.figures[i];
        if f.w <= 0.004 {
            continue;
        }
        let r = away / (0.32 * size) * f.y * 3.14159265;
        // (Curving as it goes out, one way for the tune and the other for the bass.)
        let t = turn * f.x + select(3.2, -2.4, i == 2) * away / size * sqrt(f.x);
        let spin = u.sound.flow.w * select(1.0, -1.0, i == 2);
        let z = sin(t + spin) * sin(r + 0.6) + 0.55 * cos(2.0 * t - spin) * cos(r * 0.62);
        // It gathers slowly: a haze at first, then ever clearer lines.
        let fine = mix(7.0, 36.0, f.z);
        let reach = exp(-away / ((0.1 + 0.2 * f.z) * size));
        out += vec2<f32>(exp(-z * z * fine) * (0.3 + 0.7 * f.z), z) * f.w * reach;
    }
    return out;
}
