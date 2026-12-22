// The sound in the background (sound/mod.rs): the canvas gives off what is heard as light in the
// air. At a distance from it shows what was heard that long ago, so a hit is a thin ring going out
// and a held note a wide one; tongues of light stand on its border, fine lines waver where there
// is treble, and red, green and blue travel a little apart. Over it lies one sheet of liquid glass
// (scenes.wgsl), thin and soft: it bends that light in the shape of the scene, and hardly has any
// of its own.
struct Heard {
    how: vec4<f32>,    // strength (0 = none), px -> history samples, samples since the newest one, how far swells carry (px)
    from_: vec4<f32>,  // the side it comes from (its x, px), how much of the swells comes from: the canvas, the window's border, that side
    middle: vec4<f32>, // the canvas's middle and the window's longer side (screen px), 1 = the background is light
    hue: vec4<f32>,    // the bass's colour (OKLab a, b), the voice's
    now: vec4<f32>,    // the newest: bass, low mids, voice, treble
    time: vec4<f32>,   // a slow clock, a snap's glint, hats' frost, the wave the returning bass lets go of (px)
    mood: vec4<f32>,   // that wave's strength, how loud it is, how far on their way the rings are, the lamp's direction
    bands: array<vec4<f32>, 4>,  // loudness per pitch range now, lowest first
    pan: array<vec4<f32>, 4>,    // each one's side, -1 (left) .. 1
    notes: array<vec4<f32>, 3>,  // the twelve notes, by fifths
    scenes: array<vec4<f32>, 2>, // how much there is of each scene; last two: how hard the song hits, how far dark yellows are kept from olive
    built: array<vec4<f32>, 5>,  // how this song builds each scene (song.rs says what each number is)
    hit: vec4<f32>,    // the beat, how far the rings' colour runs on (radians, signed), px -> spectrogram samples, samples since its newest
    air: vec4<f32>,    // a snap's twist (signed), -1 = all on the left .. 1 right, the fine lines' clock, the rays'
    runners: array<vec4<f32>, 5>,  // lights along the canvas's border: where (turns, 0 = below), which way, how bright
    fine: array<vec4<f32>, 12>,    // loudness now in 48 finer pitch steps
    apart: array<vec4<f32>, 4>,    // how little the two sides share in each of the sixteen ranges
    room: vec4<f32>,   // how long sounds ring on, echo, its delay (spectrogram samples), how near it is; 0..1
    sides: vec4<f32>,  // how wide, getting darker -1 .. 1 brighter, vibrato, how the notes rub
    phases: array<vec4<f32>, 6>,   // how far each ripple has run (radians)
    rings: array<vec4<f32>, 12>,   // a hit's ring: how far out (px), how strong, bass's colour 0 .. 1 voice's, how thick
    ages: array<vec4<f32>, 3>,     // how long ago each was let go of (s)
    spec: array<vec4<f32>, 1152>,  // the spectrogram: 96 moments, newest first, of the 48 steps
    past: array<vec4<f32>, 128>, // the same four as `now` over the last two seconds, newest first
    line: array<vec4<f32>, 128>, // beside them: the melody's pitch and how clear it is
    scope: vec4<f32>,  // the oscilloscope: how bright, how far it swings; the spiral: how far out a turn goes (both of the size), how bright
    turn: vec4<f32>,   // the needle's place (turns), samples a turn, how far behind the newest sample it is (negative)
    wave: array<vec4<f32>, 128>,   // the wave now: 256 points of the left side, as many of the right
    groove: array<vec4<f32>, 512>, // the slow part of the sound, newest first
    shapes: array<vec4<f32>, 192>, // each ring's outline, 64 points
    long: array<vec4<f32>, 24>, // two for each of the twelve notes: how strong, since when it is held (s), how loose, a beat (s); its colour (OKLab a, b)
    figure: vec4<f32>, // the song's figure: how many lobes it had, how many it has, how far from one to the other
    bent: vec4<f32>,   // how deep they are, how sharp, how far they whirl (signed), how rough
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

// What passes `far` px from where it was given off (smooth: its slope bends the picture).
fn passing(far: f32) -> vec4<f32> {
    let x = max(far, 0.0) * u.sound.how.y - u.sound.how.z;
    let i = i32(floor(x + 0.5));
    let f = x + 0.5 - floor(x + 0.5);
    let v = past(i - 1) * (0.5 * (1.0 - f) * (1.0 - f)) + past(i) * (0.5 + f * (1.0 - f)) + past(i + 1) * (0.5 * f * f);
    return v * exp(-max(far, 0.0) / u.sound.how.w) * smoothstep(122.0, 80.0, x);
}

// How far in from the window's border a place is (px), round in the corners.
fn inward(s: vec2<f32>) -> f32 {
    let half = 0.5 * u.a.xy * u.c.xy;
    let r = 0.6 * min(half.x, half.y);
    let q = abs(s - half) - half + r;
    return max(r - length(max(q, vec2<f32>(0.0))) - min(max(q.x, q.y), 0.0), 0.0);
}

// What passes here of what was heard, `shift` px further on its way: it comes from the canvas, from
// the window's border and from one side, as much as `from_` says.
fn arriving(gone: f32, side: vec2<f32>, shift: f32) -> vec4<f32> {
    let w = u.sound.from_;
    var v = w.y * passing(gone + shift);
    if w.z > 0.003 {
        v += w.z * passing(side.x + shift);
    }
    if w.w > 0.003 {
        v += w.w * passing(side.y + shift);
    }
    return v;
}

// How loud the pitch range that belongs to a direction from the canvas is: the lowest straight
// down, rising up both sides to the highest at the top; higher on the side it is heard on.
fn towards(turn: f32) -> f32 {
    let x = clamp(abs(turn) / 3.14159265 * 48.0 - 0.5, 0.0, 47.0);
    let i = i32(x);
    let j = min(i + 1, 47);
    let b = i / 3;
    return mix(u.sound.fine[i / 4][i % 4], u.sound.fine[j / 4][j % 4], smoothstep(0.0, 1.0, fract(x))) * max(1.0 + 0.8 * sin(turn) * u.sound.pan[b / 4][b % 4], 0.0);
}

struct Hits {
    bass: vec3<f32>,  // light in the bass's colour as red, green and blue see it, in the voice's
    voice: vec3<f32>,
    steep: f32,       // how they rise or fall outwards: that bends the picture
};

// The rings hits let go of, `away` px from the canvas in the direction `turn`. A crisp front, a short glow behind it.
fn hits(away: f32, turn: f32) -> Hits {
    let pitch = abs(turn) / 3.14159265;
    let b = i32(pitch * 15.99);
    let there = max(1.0 + 0.8 * sin(turn) * u.sound.pan[b / 4][b % 4], 0.0);
    let size = u.sound.middle.z;
    let wet = 1.0 + 1.2 * u.sound.room.x;
    var out = Hits(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
    for (var i = 0; i < 12; i++) {
        let r = u.sound.rings[i];
        if r.y < 0.004 {
            continue;
        }
        let age = u.sound.ages[i / 4][i % 4];
        let line = (1.3 + size * 0.016 * age * wet) * (0.6 + 0.4 * r.w);
        let glow = size * (0.008 + 0.10 * age) * r.w * wet;
        if away > r.x + 6.0 * line + 0.05 * size || away < r.x - 5.0 * glow - 0.05 * size {
            continue;
        }
        // As it goes it opens into the wave it was let go of with, and its colours come apart.
        let loose = smoothstep(0.0, 0.16 * size, r.x);
        let x = away - r.x - loose * size * 0.034 * r.w * there * shape_of(i, turn);
        let xs = x - vec3<f32>(1.0, 0.0, -1.0) * size * 0.014 * loose; // (red ahead)
        let front = exp(-x * x / (line * line));
        let behind = select(exp(x / glow), exp(-x * x / (line * line)), x > 0.0);
        let fronts = exp(-xs * xs / (line * line));
        let v = r.y * (0.75 * fronts + 0.32 * select(exp(xs / glow), fronts, xs > vec3<f32>(0.0)));
        out.bass += v * (1.0 - r.z);
        out.voice += v * r.z;
        out.steep += r.y * r.w * (behind - front) * select(1.0, -1.0, x > 0.0) + r.y * r.w * x / line * front;
    }
    return out;
}

// Fine lines of light, as on the floor of a pool: where a wavering field crosses zero.
fn filaments(p: vec2<f32>) -> f32 {
    let t = u.sound.air.z;
    let q = p + 0.09 * vec2<f32>(sin(p.y * 7.0 + t * 0.9), sin(p.x * 6.0 - t * 0.7));
    let a = sin(q.x * 11.0 + t) + sin(q.y * 13.0 - t * 1.2) + sin((q.x + q.y) * 9.0 + t * 0.6);
    let b = sin(q.x * 8.0 - t * 0.8) + sin(q.y * 9.0 + t * 1.1) + sin((q.x - q.y) * 12.0 - t * 0.5);
    return exp(-a * a * 14.0) + exp(-b * b * 14.0);
}

fn sheet(s: vec2<f32>) -> Sheet {
    let away = max(canvas_distance(s), 0.0);
    var out = border(s, away);
    let a = u.sound.scenes[0];
    let b = u.sound.scenes[1];
    if a.x > 0.003 {
        let v = stream(s, away);
        out = Sheet(out.h + a.x * v.h, out.a + a.x * v.a, out.b + a.x * v.b);
    }
    if a.y > 0.003 {
        let v = reeds(s);
        out = Sheet(out.h + a.y * v.h, out.a + a.y * v.a, out.b + a.y * v.b);
    }
    if a.z > 0.003 {
        let v = aurora(s);
        out = Sheet(out.h + a.z * v.h, out.a + a.z * v.a, out.b + a.z * v.b);
    }
    if a.w > 0.003 {
        let v = drops(s);
        out = Sheet(out.h + a.w * v.h, out.a + a.w * v.a, out.b + a.w * v.b);
    }
    if b.x > 0.003 {
        let v = bloom(s, away);
        out = Sheet(out.h + b.x * v.h, out.a + b.x * v.a, out.b + b.x * v.b);
    }
    return out;
}

// The small pictures (passes.rs) that are looked up below: the plain background in OKLab; the
// glass, as its slope (x, y) and the light held in it; the ripples (ripples.wgsl).
@group(1) @binding(0) var coarse_look: texture_2d<f32>;
@group(1) @binding(1) var coarse_glass: texture_2d<f32>;
@group(1) @binding(2) var smoothly: sampler;
@group(1) @binding(3) var coarse_ripples: texture_2d<f32>;
const OVER = 0.1; // how far they reach past the window on each side

struct Coarse {
    @location(0) look: vec4<f32>,
    @location(1) glass: vec4<f32>,
    @location(2) ripples: vec4<f32>,
};

fn glass(s: vec2<f32>) -> vec4<f32> {
    // One soft sheet. Its slopes are taken over many px, so it has no hard edge anywhere.
    let g = 12.0;
    let here = sheet(s);
    let right = sheet(s + vec2<f32>(g, 0.0));
    let below = sheet(s + vec2<f32>(0.0, g));
    var slope = (vec2<f32>(right.h, below.h) - here.h) / g * min(u.sound.how.x, 1.5);
    slope /= sqrt(1.0 + 0.7 * dot(slope, slope));
    return vec4<f32>(slope, (here.a + right.a + below.a) / 3.0, (here.b + right.b + below.b) / 3.0);
}

@fragment
fn fs_coarse(@builtin(position) pos: vec4<f32>) -> Coarse {
    let window = u.a.xy * u.c.xy;
    let size = clamp(ceil(window * (1.0 + 2.0 * OVER) / 4.0), vec2<f32>(2.0), vec2<f32>(960.0));
    let at = pos.xy / size * (1.0 + 2.0 * OVER) - OVER;
    return Coarse(vec4<f32>(look(at * u.a.xy), 1.0), glass(at * window), ripples(at * window));
}

// Where a place on screen is in them.
fn small(s: vec2<f32>) -> vec2<f32> {
    return (s / (u.a.xy * u.c.xy) + OVER) / (1.0 + 2.0 * OVER);
}

// One of its lobes, -1..1: round, or with a sharp tip outwards.
fn lobes(turn: f32, many: f32, far: f32) -> f32 {
    let x = turn * many + u.sound.bent.z * far * 5.0 + u.sound.air.w * 0.1;
    let tip = 1.0 - 2.0 * sqrt(abs(sin(0.5 * x)) + 0.015);
    return mix(-cos(x), -tip - 0.35, 0.75 * u.sound.bent.y);
}

// The song's figure: how much further in (> 0) or out what goes out from the canvas is seen.
fn figure(turn: f32, far: f32) -> f32 {
    let f = u.sound.figure;
    let rough = 0.12 * u.sound.bent.w * sin(turn * 3.0 * f.y + 2.0);
    return u.sound.bent.x * (mix(lobes(turn, f.x, far), lobes(turn, f.y, far), f.z) + rough);
}

fn sounding(at: vec2<f32>) -> vec3<f32> {
    let pointed = at * u.c.xy;
    let d = canvas_distance(pointed);
    if d < -8.0 {
        return srgb(textureSampleLevel(coarse_look, smoothly, small(pointed), 0.0).xyz); // (under the canvas)
    }
    let size = u.sound.middle.z;
    let share = u.sound.how.x;
    let clock = u.sound.air.z;
    // (Set to twice as strong, everything moves twice as far; colour only gets half as much more,
    // or it is all one neon.)
    let tint = share * 1.4 / (1.0 + 0.4 * share);
    let light = u.sound.middle.w;
    // What the pointer drags along, it drags all of: the light in the air and the glass too.
    let hand = wake(pointed);
    // (Nothing bends right at the border: the canvas's shadow stays put.)
    let free = smoothstep(0.0, 70.0, max(d, 0.0));
    // And all of it is seen through the ripples of the whole sound.
    let waves = textureSampleLevel(coarse_ripples, smoothly, small(pointed), 0.0);
    let s = pointed + hand.xy + min(share, 1.5) * smoothstep(0.0, 30.0, max(d, 0.0)) * waves.xy;
    let away = max(canvas_distance(s), 0.0);
    // Straight away from the canvas, and along it.
    let e = 6.0;
    let grown = vec2<f32>(
        canvas_distance(s + vec2<f32>(e, 0.0)) - canvas_distance(s - vec2<f32>(e, 0.0)),
        canvas_distance(s + vec2<f32>(0.0, e)) - canvas_distance(s - vec2<f32>(0.0, e)));
    let out = grown / max(length(grown), 1e-3);
    let along = vec2<f32>(-out.y, out.x);
    // The direction from the canvas's middle, upright on screen however the canvas is rolled.
    let on = s - u.sound.middle.xy;
    let turn = atan2(on.x, on.y);
    let level = towards(turn);

    let sheet_ = textureSampleLevel(coarse_glass, smoothly, small(s), 0.0);
    let slope = sheet_.xy;
    let held_a = sheet_.z;
    let held_b = sheet_.w;

    // Rings are the canvas's shape where they start and come loose from it further out, as in water.
    let free_of = smoothstep(0.0, 0.4 * size, away);
    // There they open into the song's own figure.
    let own_way = figure(turn, away / size);
    let loose = 1.0 + free_of * (own_way + 0.04 * sin(turn * 3.0 + clock * 0.4) + 0.03 * sin(turn * 5.0 - clock * 0.6));
    // Their outline is the sound itself: further out where the pitch of that direction was loud.
    let ago = away * loose * u.sound.how.y - u.sound.how.z;
    // (Low below, high above; flat at both ends, where the two sides meet.)
    let tone = kept_at(ago * 0.4, 0.5 - 0.5 * cos(turn));
    // (Through the glass they are seen out of place: that is where the two are one.)
    let gone = max(away * loose + 0.075 * size * own_way * smoothstep(0.05 * size, 0.16 * size, away) - 0.035 * size * tone * smoothstep(0.02 * size, 0.18 * size, away), 0.0) + dot(slope, out) * 0.016 * size;
    let p = s / size;
    let wavy = 0.025 * size * (sin(p.x * 5.0 + 2.0 * p.y + clock * 0.4) + sin(p.y * 6.0 - 1.5 * p.x - clock * 0.3));
    let side = vec2<f32>(inward(s), abs(s.x - u.sound.from_.x)) + wavy;
    let w = arriving(gone, side, 0.0);
    let ahead = arriving(gone, side, 18.0).x;
    let behind = arriving(gone, side, -18.0).x;
    let steep = ahead - behind;
    let halo = 0.25 * (ahead + behind) * (ahead + behind);
    // Bass bends the picture as a lens travelling out, and pushes all of it away while it is held;
    // a snap twists it around the canvas; the voice sways it; the glass bends it in its own shape.
    let kick = u.sound.hit.x;
    var bend = share * (out * (steep * 85.0 - (u.sound.hit.x * 0.10 + kick * 0.09) * min(away, 0.4 * size))
        + along * (u.sound.air.x * 70.0 * exp(-away / (0.35 * size)) + w.z * 26.0 * (1.0 + 2.0 * u.sound.sides.z) * sin(away * 0.011 - clock * 1.7)));
    // A near sound swells towards you, a far one draws back; one that gets brighter lifts it all.
    bend += on * 0.05 * (0.45 - u.sound.room.w) + vec2<f32>(0.0, 0.022 * size * u.sound.sides.y);
    bend += slope * 0.026 * size;
    let struck = hits(gone, turn);
    bend += out * struck.steep * 0.010 * size * share;
    // (It may not reach in to the canvas's shadow, which would be smeared out into dark bands.)
    let inwards = max(-dot(bend, out), 0.0);
    let room = max(away - 32.0, 0.0) + 1.0;
    bend += out * (inwards - room * (1.0 - exp(-inwards / room)));
    // The wave itself: now, as a line, and lately, as a groove.
    let round_ = dot(on, on) / max(dot(on, out), 0.3 * length(on));
    let line_ = scope(gone, turn, round_);
    let written = spiral(gone, turn, round_);
    let long = petals(away, turn, round_);
    // How far red and blue part here: the kick everywhere, more where a wave passes.
    let apart = share * 0.021 * size * (0.45 * kick + 0.7 * w.x + 1.6 * abs(steep) + 0.5 * (struck.bass.y + struck.voice.y) + 0.5 * abs(waves.w)) * (1.0 + 0.8 * u.sound.sides.w);
    // (What is wide parts them sideways, as two eyes see it.)
    let sideways = vec2<f32>(share * 0.012 * size * u.sound.sides.x * (0.4 + 0.6 * level), 0.0);

    // The light of tongues standing on the border, as high as their pitch range is loud, in rays.
    let fan = turn + 0.0011 * away * sin(turn * 4.0 + u.sound.air.w);
    let rays = 0.8 + 0.2 * sin(fan * 17.0 + u.sound.air.w) * sin(fan * 26.0 - u.sound.air.w * 0.7);
    let tall = (0.03 + 0.2 * level) * (0.75 + 0.5 * u.sound.room.w) * size * (0.75 + 0.25 * rays);
    let pool = (s + slope * 0.006 * size + bend * 0.35) / (u.c.y * u.a.y) - 0.5 * vec2<f32>(u.a.x * u.c.x / (u.a.y * u.c.y), 1.0);
    // The rings' colour runs on through neighbouring hues, as on a soap film.
    let film = u.sound.hit.y * (away / (0.45 * size) + 0.17 * sin(turn * 2.0 + clock * 0.3) + 0.5 * u.sound.sides.y + 0.25 * waves.z);
    let bass_hue = mat2x2<f32>(cos(film), sin(film), -sin(film), cos(film)) * u.sound.hue.xy;
    // The wave the returning bass lets go of: one wide band of light.
    let x = (gone - u.sound.time.w) / (0.08 * size);
    let front = exp(-x * x) * u.sound.mood.x;
    // The lamp on the glass: a soft sheen, more of it at a snap.
    let lamp = vec2<f32>(cos(u.sound.mood.w), sin(u.sound.mood.w));
    let n = normalize(vec3<f32>(-slope * 1.6, 1.0));
    let facing = dot(n.xy, lamp);
    // (Only light, never shade: it is a fluid, not a solid.)
    let sheen = max(facing, 0.0) * max(facing, 0.0) * (0.09 + 0.35 * u.sound.time.y);
    let sharp = 1.6 + 1.2 * u.sound.scenes[1].z; // (soft music has soft rings)

    // (On white paper the canvas's shadow does not come apart in colours: that would be brown.)
    let clean = mix(1.0, smoothstep(0.03 * size, 0.17 * size, away), light);
    var colour = vec3<f32>(0.0);
    for (var c = 0; c < 3; c++) {
        let part = f32(1 - c) * apart; // red ahead, blue behind
        var lab = textureSampleLevel(coarse_look, smoothly, small(s + free * (bend + clean * (out * part + sideways * f32(1 - c)))), 0.0).xyz;
        let hit = vec2<f32>(struck.bass[c], struck.voice[c]);
        let v = arriving(gone, side, -part * 2.0);
        let ring = (pow(max(v.x, 0.0), sharp) + 0.2 * halo) * (0.65 + 0.7 * tone) * 0.70 + front;
        let reach = max(away - part * 1.6, 0.0) / tall;
        let tongue = level * rays * exp(-reach * reach * 1.6);
        let net = filaments(pool + out * part * 0.5 / (u.c.y * u.a.y));
        let lines = net * v.w * (0.35 + 0.65 * smoothstep(0.0, 120.0, away)) * (1.0 + 0.6 * u.sound.time.z);
        // Light on a dark background; on a light one, which has none to give, colour and depth.
        let crest = max(waves.z, 0.0) + max(waves.w, 0.0);
        let lit = 0.26 * ring + 0.55 * hit.x + 0.45 * hit.y + 0.15 * crest * free + 0.09 * tongue + 0.2 * lines + 0.03 * v.z + 0.03 * held_a + 0.035 * held_b + 0.55 * line_[c] + 0.50 * written[c] + 0.5 * long.light[c];
        let deep = 0.05 * ring + 0.10 * (hit.x + hit.y) + 0.03 * crest + 0.03 * tongue - 0.06 * lines + 0.02 * (held_a + held_b) + 0.035 * (line_[c] + written[c] + long.light[c]);
        // (However much comes together it stays a glow, deep in colour: never pastel.)
        let glow = tint * lit / (1.0 + 0.6 * tint * lit);
        lab.x += mix(glow * (1.0 - lab.x), -share * deep, light);
        lab.x += min(share, 1.4) * sheen * (1.0 - lab.x);
        let dye = 0.85 * tint * (bass_hue * (0.85 * ring + 0.9 * hit.x + 0.3 * max(waves.z, 0.0) + 0.30 * v.y + 0.17 * held_a + (0.7 + 0.5 * light) * written[c]) + u.sound.hue.zw * (0.6 * tongue + 0.8 * hit.y + 0.3 * max(waves.w, 0.0) + 0.25 * v.z + 0.5 * lines * (1.0 - light) + 0.20 * held_b + (0.7 + 0.5 * light) * line_[c]));
        // (A long note has its own colour, whatever it stands before.)
        let own = 1.0 - exp(-1.8 * min(share, 1.2) * length(long.dye));
        // (White paper takes only a pearl's worth of it, and its own tint makes room.)
        var more = lab.yz * (1.0 + 0.30 * tint * (ring + v.y) * (1.0 - 2.0 * light)) + dye * (1.0 - 0.45 * light);
        more = mix(more, long.dye / max(length(long.dye), 1e-4) * mix(0.17, 0.11, light), 0.85 * own);
        // (Paper that yellows looks old, dark yellow is olive and looks like dirt: it goes amber.)
        let paper = smoothstep(0.80, 0.95, lab.x) * light;
        more.y -= 0.65 * paper * max(more.y, 0.0);
        let olive = u.sound.scenes[1].w * smoothstep(-0.07, -0.015, more.x) * smoothstep(0.02, 0.09, more.y) * (1.0 - smoothstep(0.78, 0.92, lab.x));
        more.x = mix(more.x, max(more.x, 0.55 * more.y), olive);
        // (Held to what a screen can show, or bright parts would turn flat.)
        let rich = length(more);
        more *= min(rich, 0.185 + 0.05 * (1.0 - exp(-max(rich - 0.185, 0.0) / 0.05))) / max(rich, 1e-4);
        colour[c] = srgb(vec3<f32>(clamp(lab.x, 0.0, 0.985), more))[c];
    }
    return colour;
}
