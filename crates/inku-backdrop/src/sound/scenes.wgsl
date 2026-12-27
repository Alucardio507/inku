// The scenes (scenes.rs): each shapes the one sheet of glass its own way and says where light
// gathers in it. They share the glass, the lamp and the colours (sound.wgsl), so one scene melts
// into the next.
struct Sheet {
    h: f32, // how thick the glass is (px): its slopes bend what is behind it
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

fn beside(x: f32) -> vec4<f32> {
    let i = clamp(i32(x), 0, 126);
    return mix(u.sound.line[i], u.sound.line[i + 1], clamp(x - f32(i), 0.0, 1.0));
}

// Stream: ribbons of silk run in from one side of the window and part round the canvas as water
// does round a stone. Each carries a part of the sound (bass lowest, treble highest, the melody
// as high as its note), and what is played runs along it.
fn stream(s: vec2<f32>, away: f32) -> Sheet {
    let size = u.sound.middle.z;
    let win = u.a.xy * u.c.xy;
    let slow = u.sound.time.x;
    let y = s.y - u.sound.middle.y;
    // (0 all along the canvas's border, the plain height far from it: nothing runs into it.)
    let level = y * away / (away + 0.07 * size) / win.y;
    let t = abs(s.x - u.sound.from_.x) * u.sound.how.y * 0.62 - u.sound.how.z;
    let i0 = i32(floor(t));
    let heard = mix(past(i0), past(i0 + 1), fract(t));
    let l = beside(max(t, 0.0));
    let own = u.sound.built[0];
    let x = s.x / size * own.x;
    var out = Sheet(0.0, 0.0, 0.0);
    for (var i = 0; i < 4; i++) {
        let k = f32(i);
        let v = min(1.25 * pow(max(heard[i], 0.0), 0.65), 1.2);
        var at_ = array<f32, 4>(0.27, 0.12, -0.07, -0.30)[i] * own.z;
        if i == 2 {
            at_ -= 0.22 * l.x * smoothstep(0.03, 0.25, l.y);
        }
        let way = sign(at_);
        let wave = own.w * (0.028 * sin(x * (4.0 + 0.7 * k) + slow * (0.5 + 0.1 * k) + k * 2.1) + 0.014 * sin(x * (7.5 - k) - slow * 0.7 + k));
        let d = (level - at_ - wave) * way - 0.13 * v; // (beyond its edge > 0)
        // A clean edge, and a long fall of light behind it.
        let edge = (0.014 + 0.012 * v) * own.y;
        let fall = 0.05 + 0.13 * v;
        let veil = smoothstep(edge, -edge, d) * exp(-max(-d, 0.0) / fall);
        let glow = exp(-d * d / (edge * edge * 5.0));
        let l2 = (0.10 + 0.90 * v) * (0.95 * veil + 0.18 * glow);
        out.h += size * 0.015 * veil * (0.25 + v);
        out.a += l2 * array<f32, 4>(1.0, 0.6, 0.1, 0.0)[i];
        out.b += l2 * array<f32, 4>(0.0, 0.4, 1.0, 0.7)[i];
    }
    return out;
}

// How loud the rod at `place` is, -1 = the left side of the window .. 1.
fn reed(place: f32, across: f32) -> f32 {
    return pitch_at(mix((1.0 - abs(place)) * 1.02, 0.5 + 0.5 * place, across), sign(place) * (1.0 - across));
}

// Reeds: the window behind reeded glass, a pane of upright rods. Every rod is a pitch range, its
// light standing as high as that is loud: lowest at the window's sides, highest in the middle,
// the left side what is heard on the left.
fn reeds(s: vec2<f32>) -> Sheet {
    let size = u.sound.middle.z;
    let win = u.a.xy * u.c.xy;
    let own = u.sound.built[1];
    let many = 0.6 * own.x;
    let x = (s.x / win.x + own.y * (s.y / win.y - 0.5) * win.y / win.x + 0.012 * sin(s.y / size * 7.0 + u.sound.time.x * 0.4) + 0.008 * sin(s.y / size * 13.0 - u.sound.time.x * 0.3 + s.x / size * 4.0)) * many; // (it runs, like water down a pane)
    let f = (fract(x) - 0.5) * 2.0;
    // (Ripples, not rods: level where one runs into the next, and the light goes on from one to it.)
    let across = clamp((x / many - 0.5) * 2.0, -1.0, 1.0);
    let loud = reed(across, own.w);
    let round = (1.0 - f * f) * (1.0 - f * f);
    let top = 0.06 + 0.86 * loud;
    let y = 1.0 - s.y / win.y;
    // (The light thins out downwards from where it stands: a column of liquid lit at its top.)
    let under = smoothstep(0.05, -0.05, y - top);
    let lit = under * exp(-max(top - y, 0.0) * 2.4) * (0.2 + 0.9 * loud);
    let mix_ = clamp(0.25 + 0.9 * y, 0.0, 1.0);
    let body = lit * (0.55 + 0.45 * round);
    return Sheet(size * 0.0042 * round * own.z * (0.7 + 0.6 * loud), body * (1.0 - mix_), body * mix_);
}

// Aurora: curtains of light, a fold for each of the twelve notes, those that go together side by
// side; a chord lights its own. One hangs from the window's top, its paler twin stands below.
fn aurora(s: vec2<f32>) -> Sheet {
    let size = u.sound.middle.z;
    let win = u.a.xy * u.c.xy;
    let slow = u.sound.time.x;
    var out = Sheet(0.0, 0.0, 0.0);
    let own = u.sound.built[2];
    for (var c = 0; c < 2; c++) {
        let k = f32(c);
        let y = select(s.y / win.y, 1.0 - s.y / win.y, c == 1);
        let x = s.x / win.x + 0.045 * sin(s.x / size * 7.0 * own.x + slow * 0.6 + k * 2.0) + 0.05 * y * sin(slow * 0.35 + s.x / size * 3.0 + k);
        let at_ = x * 11.0 + k * 5.0;
        let i = i32(floor(at_ + 0.5));
        let f = at_ + 0.5 - floor(at_ + 0.5);
        let loud = 0.5 * (1.0 - f) * (1.0 - f) * note(i - 1) + (0.5 + f * (1.0 - f)) * note(i) + 0.5 * f * f * note(i + 1);
        let hem = own.y * (0.12 + 0.34 * loud) * (1.0 + 0.5 * own.w * (2.0 * s.x / win.x - 1.0)) + 0.05 * sin(x * 9.0 + slow * 0.5 + k * 3.0) + 0.03 * sin(x * 21.0 - slow * 0.8);
        let up = hem - y; // above its hem
        let fall = smoothstep(-0.05, 0.03, up) * exp(-max(up, 0.0) / (0.10 + 0.32 * loud));
        let rays = 0.78 + 0.22 * sin(x * 74.0 * own.z + 3.0 * sin(x * 13.0 + slow * 0.5));
        let l = sqrt(loud) * fall * rays * (1.0 - 0.35 * k);
        out.h += size * 0.016 * fall * (0.3 + loud) * (0.7 + 0.3 * rays);
        let warm = clamp(up / 0.35, 0.0, 1.0);
        out.a += 1.25 * l * mix(0.25, 1.0, warm);
        out.b += 1.25 * l * mix(1.0, 0.1, warm);
    }
    return out;
}

// Drops: liquid glass, big slow ones, each a part of the sound (the biggest the bass), swelling as it sounds; they circle
// the canvas slowly and run together where they meet.
fn drops(s: vec2<f32>) -> Sheet {
    let size = u.sound.middle.z;
    let slow = u.sound.time.x;
    let half = u.d.zw * u.c.z;
    let win = u.a.xy * u.c.xy;
    // (On the middle of what is free round the canvas.)
    let ring = 0.5 * (min(half, 0.5 * win) + 0.5 * win) + 0.01 * size;
    var d = 1e5;
    let own = u.sound.built[3];
    var tone = 0.0;
    var tot = 1e-4;
    var loud = 0.0;
    for (var i = 0; i < 6; i++) {
        let k = f32(i);
        let v = max(max(band((i * 5) / 2), band((i * 5) / 2 + 1)), band((i * 5) / 2 + 2));
        let a = k * 2.3999 + slow * round((10.0 + 3.0 * f32(i % 3)) * own.z) * 0.01; // (whole hundredths: LAP)
        let c = vec2<f32>(cos(a), sin(a));
        let square = 1.0 / pow(pow(abs(c.x), 4.0) + pow(abs(c.y), 4.0), 0.25);
        let at_ = u.sound.middle.xy + c * mix(1.0, square, 0.8) * ring + 0.012 * size * vec2<f32>(sin(slow * 0.9 + k * 2.0), cos(slow * 0.7 + k * 3.0));
        let radius = size * own.x * (0.030 + (0.105 - 0.009 * k) * v);
        let di = length(s - at_) - radius;
        let near = exp(-max(di, 0.0) / (0.02 * size));
        tone += near * k / 5.0;
        loud += near * v;
        tot += near;
        let join = 0.10 * size * own.w;
        let m = max(join - abs(d - di), 0.0) / join;
        d = min(d, di) - m * m * join * 0.25;
    }
    // A flat top and a round bezel: that is where glass bends light.
    let bezel = 0.040 * size * own.y;
    let t = clamp(-d / bezel, 0.0, 1.0);
    let h = sqrt(max(1.0 - (1.0 - t) * (1.0 - t), 0.0));
    let inside = smoothstep(-0.012 * size, 0.022 * size, -d); // (no hard rim)
    let v = loud / tot;
    // (Light held in it, most near its rim, and the light it throws beside it.)
    let body = inside * (0.08 + 0.55 * v * (0.35 + 0.65 * (1.0 - t))) + (1.0 - inside) * 0.28 * v * exp(-max(d, 0.0) / (0.022 * size));
    return Sheet(h * bezel * 0.9 * smoothstep(0.0, 0.03 * size, -d), body * (1.0 - tone / tot), body * tone / tot);
}

// How bright what was heard `t` samples ago is at a pitch, 0 = bass .. 3 = treble. (A beat lights
// its ring all the way round: that is the rhythm.)
fn kept(t: f32, g: f32) -> f32 {
    let i = i32(g);
    let heard = mix(past(i32(t)), past(i32(t) + 1), fract(max(t, 0.0)));
    return min(0.85 * pow(max(mix(heard[i], heard[i + 1], smoothstep(0.0, 1.0, fract(g))), 0.0), 0.9) + 0.75 * heard.x * heard.x, 1.25);
}

// Bloom: rings of reeded glass open from the canvas, each carrying a moment of the music away with
// it: how far out = how long ago, the direction = the pitch (bass below, treble above). While the
// music draws in, they run in from the window's border instead.
fn bloom(s: vec2<f32>, away: f32) -> Sheet {
    let size = u.sound.middle.z;
    let p = s / size;
    let on = s - u.sound.middle.xy;
    let slow = u.sound.time.x;
    let own_ = u.sound.built[4];
    let loose = 0.022 * own_.y * size * (sin(p.x * 5.0 + 2.0 * p.y + slow * 0.4) + sin(p.y * 6.0 - 1.5 * p.x - slow * 0.3)) * smoothstep(0.0, 0.25 * size, away);
    let from_in = u.sound.from_.z;
    let far = mix(away, inward(s), smoothstep(0.35, 0.65, from_in)) + loose;
    let per = 2.5 * own_.x; // (history samples a ring: wide panes, the light in the air has the fine ones)
    let q = far * u.sound.how.y / per - u.sound.mood.z;
    let f = (fract(q) - 0.5) * 2.0;
    let t = (floor(q) + 0.5 + u.sound.mood.z) * per - u.sound.how.z;
    // (Sideways it is the low mids and the voice: most music has most there.)
    let turn = acos(clamp(on.y / max(length(on * vec2<f32>(1.25, 1.0)), 1.0), -1.0, 1.0)) / 3.14159265;
    let g = clamp(turn * 3.6 - 0.3, 0.0, 2.999);
    let v = kept(t, g);
    let round = sqrt(max(1.0 - 0.96 * f * f, 0.0));
    let fade = exp(-far / (0.42 * size)) * smoothstep(122.0, 80.0, t) * smoothstep(-6.0, 4.0, t);
    // (Lit towards its outer edge, as a petal is; the seam to the ring before it is a few px soft.)
    let own = (0.05 + 1.35 * v * v) * (0.55 + 0.45 * round) * (0.75 + 0.35 * f);
    let w = kept(t - per, g);
    let before = (0.05 + 1.35 * w * w) * 0.70;
    let l = fade * mix(before, own, smoothstep(-1.0, -1.0 + 10.0 * u.sound.how.y / per, f));
    let tone = smoothstep(0.2, 0.75, turn);
    // (Thin to nothing at its seams, whatever its neighbour holds.)
    let thick = own_.w * (1.0 - f * f) * (1.0 - f * f);
    return Sheet(size * 0.0125 * thick * (0.25 + 0.75 * smoothstep(0.0, 0.7, v)) * smoothstep(0.02 * size, 0.10 * size, far) * (0.35 + 0.65 * fade), l * (1.0 - tone), l * tone);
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

// Whatever the scene, the glass is a liquid: folds that fold into each other, slow heavy ones as high as the bass, small
// ones on their backs as high as the voice. Where the slow ones rise it gathers in pools with round shoulders, that swell with the bass, touch, and run into
// each other.
fn liquid(s: vec2<f32>, away: f32) -> f32 {
    let size = u.sound.middle.z;
    let slow = u.sound.time.x;
    let p = 3.0 * (s - u.sound.middle.xy) / size;
    var q = p + 0.42 * vec2<f32>(sin(p.y * 1.7 + slow * 0.5) + 0.5 * sin(p.y * 3.1 - slow * 0.7 + p.x), cos(p.x * 1.5 - slow * 0.4) + 0.5 * sin(p.x * 2.9 + slow * 0.6 - p.y));
    q += 0.22 * vec2<f32>(sin(q.y * 3.7 - slow * 0.6), sin(q.x * 3.3 + slow * 0.8));
    let low = sin(q.x * 1.9 + 1.3 * sin(q.y * 1.6 + slow * 0.4)) * sin(q.y * 2.2 - slow * 0.3);
    let high = sin(q.x * 5.3 + 2.2 * low + slow * 0.9) * sin(q.y * 4.7 - 1.8 * low);
    let bass = 0.25 + 0.75 * min(u.sound.now.y + 0.6 * u.sound.now.x, 1.0);
    let shore = 0.46 - 0.22 * bass;
    // (Steepest at its very edge, flat in the middle, as a drop is.)
    let deep = 1.0 - clamp((low + 0.05 * u.sound.now.z * high - shore) / 0.45, 0.0, 1.0);
    let pool = sqrt(1.0 - deep * deep) * smoothstep(1.0, 0.86, deep);
    return size * (tune(K_GLASS_WAVES) * bass * low + tune(K_GLASS_POOLS) * (0.5 + 0.5 * bass) * pool + tune(K_GLASS_FINE) * u.sound.now.z * high) * smoothstep(0.0, 0.12 * size, away) * min(1.4 * u.sound.mood.y, 1.0);
}

// Round the canvas, whatever the scene: a light for each note struck, its tail behind it.
fn border(s: vec2<f32>, away: f32) -> Sheet {
    let size = u.sound.middle.z;
    var out = Sheet(0.0, 0.0, 0.0);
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
        out.h += l * size * 0.006;
        out.b += l;
    }
    return out;
}
