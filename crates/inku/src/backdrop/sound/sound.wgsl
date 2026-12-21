// The sound in the background (sound.rs). The canvas gives off what is heard: at a distance from it
// shows what was heard that long ago, so a hit is a thin ring travelling out and a held note a wide
// one, as long as it lasts. Red, green and blue travel a little apart, as through a prism.
struct Heard {
    how: vec4<f32>,    // strength (0 = none), px -> history samples, samples since the newest one, how far waves carry (px)
    push: vec4<f32>,   // held bass, kick, snap's twist (signed), treble
    hue: vec4<f32>,    // the bass's colour (OKLab a, b), the voice's
    look: vec4<f32>,   // time of the filaments, colours apart (px), light or dark (1 = background is light), rays' phase
    middle: vec4<f32>, // the canvas's middle and the window's longer side (screen px), a huge sound's surge
    now: vec4<f32>,    // the newest: bass, low mids, voice, treble
    more: vec4<f32>,   // tension, bright, rough, hush
    wave: vec4<f32>,   // the big wave's reach (px), strength; is anything playing (0..1); a huge sound's swirl
    bands: array<vec4<f32>, 4>,  // loudness per pitch range now, lowest first
    pan: array<vec4<f32>, 4>,    // each one's side, -1 (left) .. 1
    drops: array<vec4<f32>, 8>,  // notes: where (screen px), age (s), strength
    past: array<vec4<f32>, 128>, // the same four as `now` over the last two seconds, newest first
    line: array<vec4<f32>, 128>, // beside them: the melody's pitch, how clear it is, roughness, -
    flow: vec4<f32>,   // contour lines: px apart, px wide, how far on their way (0..1); the figures' turn
    shape: vec4<f32>,  // the rings' lobes (3, 5, 8), the tempo's breath
    runners: array<vec4<f32>, 5>,   // hats: head (radians), way round, strength, lane
    figures: array<vec4<f32>, 3>,   // long notes: times around, outwards, how grown, strength
    ridges: array<vec4<f32>, 12>,   // contour lines, newest first: turns, cut, strength
    heights: array<vec4<f32>, 48>,  // each one's 16 pitch ranges
};

fn past(i: i32) -> vec4<f32> {
    if i < 0 {
        return u.sound.now;
    }
    if i > 127 {
        return vec4<f32>(0.0);
    }
    return u.sound.past[i];
}

// What is passing at `away` px from the canvas (smooth: its slope bends the picture).
fn passing(away: f32) -> vec4<f32> {
    let x = max(away, 0.0) * u.sound.how.y - u.sound.how.z;
    let i = i32(floor(x + 0.5));
    let f = x + 0.5 - floor(x + 0.5);
    let v = past(i - 1) * (0.5 * (1.0 - f) * (1.0 - f)) + past(i) * (0.5 + f * (1.0 - f)) + past(i + 1) * (0.5 * f * f);
    return v * exp(-max(away, 0.0) / u.sound.how.w);
}

// How loud the pitch range that belongs to a direction from the canvas is: the lowest straight
// down, rising up both sides to the highest at the top.
fn towards(on: vec2<f32>) -> f32 {
    let x = clamp(atan2(abs(on.x), on.y) / 3.14159265 * 16.0 - 0.5, 0.0, 15.0);
    let i = i32(x);
    let j = min(i + 1, 15);
    // (Each side shows what sounds on it; the two meet softly above and below the canvas.)
    let side = clamp(on.x / (0.12 * u.sound.middle.z), -1.0, 1.0);
    let a = u.sound.bands[i / 4][i % 4] * clamp(1.0 + 1.3 * side * u.sound.pan[i / 4][i % 4], 0.0, 1.35);
    let b = u.sound.bands[j / 4][j % 4] * clamp(1.0 + 1.3 * side * u.sound.pan[j / 4][j % 4], 0.0, 1.35);
    return mix(a, b, smoothstep(0.0, 1.0, fract(x)));
}

// Fine lines of light, as on the floor of a pool: where a wavering field crosses zero.
fn filaments(p: vec2<f32>) -> f32 {
    let t = u.sound.look.x;
    let q = p + 0.09 * vec2<f32>(sin(p.y * 7.0 + t * 0.9), sin(p.x * 6.0 - t * 0.7));
    let a = sin(q.x * 11.0 + t) + sin(q.y * 13.0 - t * 1.2) + sin((q.x + q.y) * 9.0 + t * 0.6);
    return exp(-a * a * 16.0);
}

fn beside(x: f32) -> vec4<f32> {
    let i = clamp(i32(x), 0, 126);
    return mix(u.sound.line[i], u.sound.line[i + 1], clamp(x - f32(i), 0.0, 1.0));
}

// The melody as a thread around the canvas: now below it, two ways round to a second and a half
// ago above it; the higher the note the further out.
fn thread(away: f32, turn: f32) -> f32 {
    let round = abs(turn) / 3.14159265;
    let l = beside(round * 90.0);
    let size = u.sound.middle.z;
    let off = away - size * (0.025 + 0.16 * l.x);
    let wide = 0.0045 * size * (0.7 + 0.8 * l.y);
    let line = exp(-off * off / (wide * wide)) + 0.25 * exp(-abs(off) / (6.0 * wide));
    return line * smoothstep(0.02, 0.45, l.y) * (1.0 - round * round);
}

fn sounding(at: vec2<f32>) -> vec3<f32> {
    let screen = at * u.c.xy;
    let d = canvas_distance(screen);
    if d < -8.0 {
        return srgb(look(at)); // (under the canvas)
    }
    let away = max(d, 0.0);
    let clock = u.sound.look.x;
    // Straight away from the canvas, and along it.
    let e = 6.0;
    let slope = vec2<f32>(
        canvas_distance(screen + vec2<f32>(e, 0.0)) - canvas_distance(screen - vec2<f32>(e, 0.0)),
        canvas_distance(screen + vec2<f32>(0.0, e)) - canvas_distance(screen - vec2<f32>(0.0, e)));
    let out = slope / max(length(slope), 1e-3);
    let along = vec2<f32>(-out.y, out.x);
    // The direction from the canvas's middle, upright on screen however the canvas is rolled.
    let on = screen - u.sound.middle.xy;
    let size = u.sound.middle.z;
    let turn = atan2(on.x, on.y);
    let level = towards(on);
    // (Nothing bends right at the border: the canvas's shadow stays put.)
    let free = smoothstep(0.0, 70.0, away);
    // Rings are the canvas's shape where they start and come loose from it further out, as in water.
    let loose = 1.0 + smoothstep(0.0, 0.4 * size, away)
        * (u.sound.shape.x * sin(turn * 3.0 + clock * 0.4) + u.sound.shape.y * sin(turn * 5.0 - clock * 0.6) + u.sound.shape.z * sin(turn * 8.0 + clock * 0.9));
    // (Noise frays them, pure notes leave them smooth: each part of a ring as it sounded.)
    let fray = beside(away * u.sound.how.y).z;
    let gone = away * loose + fray * fray * 0.012 * size * smoothstep(0.0, 0.1 * size, away)
        * (sin(turn * 41.0 + away * 0.05 + clock) + sin(turn * 67.0 - away * 0.08 - clock * 1.3));
    let w = passing(gone);
    let steep = passing(gone + 18.0).x - passing(gone - 18.0).x;
    // Notes fall in like drops: small rings of their own.
    var dent = vec2<f32>(0.0);
    var crest = 0.0;
    for (var i = 0; i < 8; i++) {
        let drop = u.sound.drops[i];
        if drop.w <= 0.0 {
            continue;
        }
        let v = screen - drop.xy;
        let r = length(v);
        let x = (r - drop.z * 0.13 * size) / (0.013 * size);
        let ring = exp(-x * x) * drop.w;
        crest += ring + 0.5 * exp(-r * r / (0.0004 * size * size)) * drop.w * exp(-drop.z * 9.0);
        dent += v / max(r, 1.0) * x * ring;
    }
    crest = min(crest, 1.2);
    // The wave the returning bass lets go of runs over everything, far wider than a beat's ring.
    let behind = (gone - u.sound.wave.x) / (0.045 * size);
    let front = exp(-behind * behind) * u.sound.wave.y;
    // Before it all is drawn in, trembling.
    let tense = u.sound.more.x;
    let drawn = tense * (0.22 * min(away, 0.4 * size) + 3.0 * sin(turn * 29.0 + clock * 7.0));
    let plate = figure(gone, turn);
    // The glass the contour lines are, rippled where notes fell in.
    let glass = contours(gone + 0.02 * size * crest, turn);
    // Each part of the sound has a part of the glass: the lowest heave it as a liquid, the highest
    // frost it.
    let sub = max(u.sound.bands[0].x, u.sound.bands[0].y);
    let frost = 0.25 * (u.sound.bands[3].x + u.sound.bands[3].y + u.sound.bands[3].z + u.sound.bands[3].w);
    let p = screen / size;
    let heave = vec2<f32>(sin(p.y * 4.0 + clock * 0.7 + 1.5 * sin(p.x * 3.0 - clock * 0.4)), cos(p.x * 3.5 - clock * 0.6 + 1.5 * sin(p.y * 2.5 + clock * 0.5)));
    let grain = vec2<f32>(sin(p.x * 61.0 + 2.0 * sin(p.y * 47.0) + clock * 2.0), sin(p.y * 57.0 + 2.0 * sin(p.x * 43.0) - clock * 1.7));
    // A huge sound: everything swirls round the canvas and swells.
    let surge = u.sound.middle.w;
    let swirl = u.sound.wave.w;
    // Bass bends the picture as a lens travelling out, and pushes all of it away while it is held;
    // a snap twists it around the canvas; the voice sways it.
    let bend = u.sound.how.x * (out * (steep * 85.0 - (u.sound.push.x * 0.10 + u.sound.push.y * 0.07) * min(away, 0.4 * size) + drawn - 110.0 * behind * front)
        + dent * 0.012 * size
        + out * plate.y * 0.004 * size
        + out * glass.y * 0.011 * size
        + heave * sub * 0.022 * size + grain * frost * 0.0035 * size
        + along * swirl * 0.07 * size * exp(-away / (0.6 * size)) + out * surge * 0.035 * size * sin(away * 0.006 - clock * 4.0)
        + along * (u.sound.push.z * 70.0 * exp(-away / (0.35 * size)) + w.z * 26.0 * sin(away * 0.011 - clock * 1.7)));
    // How far red and blue part here: the kick everywhere, more where a wave passes.
    let apart = u.sound.how.x * u.sound.look.y * (0.35 * u.sound.push.y + w.x + 1.2 * abs(steep) + 0.6 * tense + 2.5 * front + 3.0 * surge + 1.5 * frost * glass.x);
    // The light of tongues standing on the border, as high as their pitch range is loud, in rays.
    let sheet = turn + 0.0011 * away * sin(turn * 4.0 + u.sound.look.w);
    let rays = 0.8 + 0.2 * sin(sheet * 17.0 + u.sound.look.w) * sin(sheet * 26.0 - u.sound.look.w * 0.7);
    let tall = (0.03 + 0.2 * level) * size * (0.75 + 0.25 * rays);
    let hush = u.sound.more.w;
    let run = running(away, turn);
    // Light gathers where the glass is crossed by what travels: the rings, notes, hats, the wave.
    let caustic = glass.x * (2.5 * abs(steep) + crest + run + 1.5 * front + surge);
    let sheen = (0.2 * glass.x + 0.3 * max(-glass.y, 0.0)) * (0.8 + 0.4 * u.sound.shape.w) + 0.5 * caustic;
    let net = filaments((at / u.a.xy - 0.5) * vec2<f32>(u.a.x / u.a.y, 1.0));
    let light = u.sound.look.z;
    // (Their light changes slowly outwards: cut short they would be scratches.)
    let veil = 0.25 * (passing(gone - 0.10 * size) + passing(gone - 0.03 * size) + passing(gone + 0.04 * size) + passing(gone + 0.11 * size)).w * (1.0 - 0.85 * hush);
    // Fine lines on colours neither dark nor light: they are light there too, or they would vanish.
    let paper = smoothstep(0.6, 0.95, light);
    // The rings' colour runs through neighbouring hues, as on a soap film.
    // The brighter the sound, the more of them.
    let film = (1.5 + 6.0 * u.sound.more.y) * away / size + 0.7 * sin(turn * 2.0 + clock * 0.3);
    let bass_hue = mat2x2<f32>(cos(film), sin(film), -sin(film), cos(film)) * u.sound.hue.xy;
    var colour = vec3<f32>(0.0);
    for (var c = 0; c < 3; c++) {
        let part = f32(1 - c) * apart; // red ahead, blue behind
        var lab = look(at + free * (bend + out * part) / u.c.xy);
        let v = passing(gone - part * 1.6);
        let ring = v.x * v.x;
        let reach = max(away - part * 1.6, 0.0) / tall;
        let tongue = level * rays * exp(-reach * reach * 1.6);
        let song = thread(away - part * 0.5, turn);
        let hair = sheen;
        let fine = 1.25 * hair + 0.6 * run + 0.55 * plate.x;
        let shine = 0.8 * song + 0.55 * crest + 0.95 * front;
        let lines = net * veil * (0.35 + 0.65 * smoothstep(0.0, 120.0, away));
        // Light on a dark background; on a light one, which has none to give, colour and depth.
        let lit = 0.17 * ring + 0.13 * tongue + 0.2 * lines + 0.05 * v.z + 0.26 * shine;
        let deep = 0.05 * ring + 0.03 * tongue - 0.06 * lines + 0.05 * (0.8 * song + 0.5 * crest + 1.1 * front);
        lab.x += u.sound.how.x * (mix(lit * (1.0 - lab.x), -deep, light)
            + mix((0.38 + 0.38 * smoothstep(0.35, 0.6, lab.x)) * (1.0 - lab.x), -0.13, paper) * fine);
        let dye = u.sound.how.x * (bass_hue * (0.85 * ring + 0.45 * v.y) + u.sound.hue.zw * (0.6 * tongue + 0.4 * v.z + 0.5 * lines * (1.0 - light) + 0.75 * song + 0.5 * crest + 0.6 * hair + 0.5 * run) + bass_hue * (1.3 * front + 0.75 * plate.x));
        // (White paper takes only a pearl's worth of it, and its own tint makes room.)
        var more = lab.yz * (1.0 + 0.45 * u.sound.how.x * (ring + v.y) * (1.0 - 2.0 * light)) + dye * (1.0 - 0.45 * light);
        // (Olive and khaki are what makes a picture look dirty: yellow without red goes gold, and
        // on white paper a cool pearl.)
        let olive = u.sound.wave.z * min(u.sound.how.x, 1.0) * smoothstep(0.05, -0.02, more.x) * smoothstep(0.0, 0.06, more.y);
        // (Greener ones go mint instead.)
        let mint = smoothstep(-0.01, -0.045, more.x);
        let clean = mix(vec2<f32>(0.055, more.y), vec2<f32>(1.3 * more.x, 0.2 * more.y), mint);
        more = mix(more, mix(clean, vec2<f32>(0.022, -0.014), light * light), 0.85 * olive);
        // (Paper that yellows looks old: it keeps to pearl.)
        more *= 1.0 - 0.45 * light * light * u.sound.wave.z * min(u.sound.how.x, 1.0) * smoothstep(0.0, 0.03, more.y);
        // (Held to what a screen can show, or bright parts would turn flat.)
        lab = vec3<f32>(clamp(lab.x, 0.0, 1.0), more * min(1.0, 0.24 / max(length(more), 1e-4)));
        colour[c] = srgb(lab)[c];
    }
    return colour;
}
