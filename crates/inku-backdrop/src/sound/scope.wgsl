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

// How far a place is from the canvas as what goes round it sees it (px): beside the canvas as the canvas's own shape
// has it, further and further out more as a circle.
// (y: how many px of that a px outwards is here: more at the corners, fewer beside the long sides.)
fn loosened(s: vec2<f32>, away: f32) -> vec2<f32> {
    let half = max(u.d.zw * u.c.z, vec2<f32>(1.0));
    let least = min(half.x, half.y);
    let r = mix(least, 1.128 * sqrt(half.x * half.y), 0.5); // (between the circle within the canvas and one as large as it)
    // (No sooner than that every step outwards is one there too. Keep in step with `View::loosened` in echoes.rs.)
    let reach = max(tune(K_ALL_ROUNDS) * u.sound.middle.z, 2.0 * (r - least));
    let off = length(s - u.sound.middle.xy) - r - away;
    let still = exp(-away / reach);
    return vec2<f32>(max(away + off * (1.0 - still), 0.0), max(1.0 + off * still / reach, 0.5));
}

// How far out a line is at its point `i`: a side of the main one (0 = left, 1 = right), or one of the rings (2..).
fn point_of(line: i32, i: i32) -> f32 {
    if line < 2 {
        return line_at(i, line);
    }
    let j = (i + 1024) % 512;
    return 8.0 * unpack2x16unorm(u.sound.lines[(line - 2) * 64 + j / 8][j / 2 % 4])[j % 2];
}

// How far from a line (px), < 0 inside of it. `off`: how far out of its place at rest, `x`: at which of its points, `apart`: how
// many px it is from one to the next, `tall`: how far it swings (px).
fn swung(line: i32, off: f32, x: f32, apart: f32, tall: f32) -> f32 {
    // The nearest of the straight pieces from point to point: its corners stay corners.
    let reach = clamp(i32(34.0 / apart), 3, 10);
    let first = i32(floor(x)) - reach;
    var start = vec2<f32>((f32(first) - x) * apart, point_of(line, first) * tall - off);
    var near = 1e9;
    for (var i = first + 1; i <= first + 2 * reach + 1; i++) {
        let to = vec2<f32>((f32(i) - x) * apart, point_of(line, i) * tall - off);
        let along = to - start;
        let foot = start + along * clamp(-dot(start, along) / max(dot(along, along), 1e-6), 0.0, 1.0);
        near = min(near, dot(foot, foot));
        start = to;
    }
    let here = mix(point_of(line, i32(floor(x))), point_of(line, i32(floor(x)) + 1), fract(x)) * tall;
    return sqrt(near) * select(-1.0, 1.0, off > here);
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
    let d = swung(i32(turn > 0.0), away - base, abs(turn) / 3.14159265 * 255.0, 3.14159265 * round / 255.0, tall);
    line_off = abs(d);
    return u.sound.scope.x * thread(d, tune(K_LINE_PART) * size * u.sound.fire.y, clamp(0.0010 * size, 0.9, 2.0) * tune(K_LINE_THICK), tune(K_LINE_GLOW));
}

// The rings it lets go of (echoes.rs), each a ridge in the fluid with light in its crest. Between two the glass is pressed: the
// closer they are, the higher it stands, the more it bends and the further its colours part. `at_`: as `loosened` has it.
struct Echoes {
    light: vec3<f32>,
    steep: f32,   // how all that falls outwards
    pressed: f32, // how hard it is pressed here
    sharp: f32,   // 1 = here is a line that is to be seen sharply
};

fn echoes(at_: vec2<f32>, turn: f32, round: f32) -> Echoes {
    let size = u.sound.middle.z;
    var out = Echoes(vec3<f32>(0.0), 0.0, 0.0, 0.0);
    let here = at_.x / size;
    let x = (turn / 6.2831853 + 0.5) * 512.0;
    let i = i32(floor(x));
    var within = mix(point_of(2, i), point_of(2, i + 1), fract(x));
    for (var k = 1; k < 13; k++) {
        let e = u.sound.echoes[k];
        if e.x < 0.003 {
            continue;
        }
        let r = mix(point_of(2 + k, i), point_of(2 + k, i + 1), fract(x));
        let far = smoothstep(0.05, 0.60, r);
        if abs(here - r) < 0.07 {
            let d = swung(2 + k, at_.x, x, 6.2831853 * round / 512.0, size) / at_.y;
            // (A sharp one stays a hair to the end; a soft one is a band without edges, wider and wider.)
            let hair = clamp(0.0010 * size, 0.9, 2.0) * tune(K_LINE_THICK);
            let split = tune(K_LINE_PART) * size * u.sound.fire.y * (1.0 + 2.0 * far + 2.0 * e.y);
            let band = hair * mix(2.0, 7.0, far);
            let q = vec3<f32>(d - split, d, d + split) / band;
            let light = mix(0.8 * exp(-q * q), thread(d, split, hair * mix(0.9, 1.2, far), tune(K_LINE_GLOW)), smoothstep(0.15, 0.55, e.z));
            out.light += tune(K_LINE_ECHOES) * e.x * mix(1.0, 0.8, far) * (1.0 + 0.8 * e.y) * light;
            out.sharp = max(out.sharp, e.x * smoothstep(0.3, 0.7, e.z) * smoothstep(5.0 * hair, 2.0 * hair, abs(d)));
            let ridge = d / (size * mix(0.007, 0.020, far));
            out.steep += e.x * ridge * exp(-ridge * ridge);
        }
        if here > within && here < r {
            let gap = r - within;
            let t = (here - within) / gap;
            let rest = (0.020 + 0.075 * r) * tune(K_LINE_ECHO_GAP);
            let tight = tune(K_LINE_ECHO_PRESS) * e.x * (clamp(1.5 * rest / max(gap, 1e-4) - 0.7, 0.0, 2.2) + 1.2 * e.y);
            let hump = sin(3.14159265 * t);
            out.steep -= tight * sin(6.2831853 * t) * 0.8;
            out.pressed += tight * hump * hump;
        }
        within = r;
    }
    return out;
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
    if u.sound.scope.w <= 0.0 {
        return vec3<f32>(0.0);
    }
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
