// The sound in the background (sound/mod.rs): the canvas gives off what is heard as light in the
// air. At a distance from it shows what was heard that long ago, so a hit is a thin ring going out
// and a held note a wide one; tongues of light stand on its border. All of it is drawn in two inks
// and the main line's (colours.rs), never mixed into others. Over it lies one sheet of liquid glass
// (scenes.wgsl), thin and soft: it bends that light in the shape of the scene, and hardly has any
// of its own.
struct Heard {
    how: vec4<f32>,    // strength (0 = none), px -> history samples, samples since the newest one, how far swells carry (px)
    from_: vec4<f32>,  // the side it comes from (its x, px), how much of the swells comes from: the canvas, the window's border, that side
    middle: vec4<f32>, // the canvas's middle and the window's longer side (screen px), 1 = the background is light
    now: vec4<f32>,    // the newest: bass, low mids, voice, treble
    time: vec4<f32>,   // a slow clock, a snap's glint, hats' frost, the wave the returning bass lets go of (px)
    mood: vec4<f32>,   // that wave's strength, how loud it is, how far on their way the rings are, the lamp's direction
    bands: array<vec4<f32>, 4>,  // loudness per pitch range now, lowest first
    pan: array<vec4<f32>, 4>,    // each one's side, -1 (left) .. 1
    notes: array<vec4<f32>, 3>,  // the twelve notes, by fifths
    scenes: array<vec4<f32>, 2>, // how much there is of each scene; then how hard the song hits
    built: array<vec4<f32>, 5>,  // how this song builds each scene (song.rs says what each number is)
    hit: vec4<f32>,    // the beat, how far the background is one flat colour, px -> spectrogram samples, samples since its newest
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
    scope: vec4<f32>,  // the main line: how bright, how far it swings; the spiral: how far out a turn goes (both of the size), how bright
    turn: vec4<f32>,   // the needle's place (turns), samples a turn, how far behind the newest sample it is (negative); how soon light dims to a faint rest
    wave: array<vec4<f32>, 128>,   // how far out the main line is: 256 points of the left side, as many of the right
    groove: array<vec4<f32>, 512>, // the slow part of the sound, newest first
    shapes: array<vec4<f32>, 192>, // each ring's outline, 64 points
    long: array<vec4<f32>, 24>, // two for each of the twelve notes: how strong, since when it is held (s), how loose, a beat (s); which of the two inks, how strong now, how rough
    figure: vec4<f32>, // the song's figure: how many lobes it had, how many it has, how far from one to the other
    bent: vec4<f32>,   // how deep they are, how sharp, how far they whirl (signed), how rough
    fire: vec4<f32>,   // how energetic the song is, 0..1; how far colours part; how much there is of the pixels, of the tongues
    inks: array<vec4<f32>, 3>, // the bass's colour (OKLab), the voice's, the main line's; last: 1 = darker than the background
    living: vec4<f32>, // how much there is of the shafts, the motes, the bass's figure, the cells
    storm: vec4<f32>,  // how much of a storm, how far it has turned, the shafts' clock (radians), how far from the last figure to this
    plate: vec4<f32>,  // the figure's waves each way, the last one's
    stiff: vec4<f32>,  // how much the main line keeps its own shape; how wide a dot is, and a cell (px); which beat it is
    print_: vec4<f32>, // which dots; the rip: 1 = there is one, -, what is seen through it
    cut: vec4<f32>,    // how much is sorted, how far columns have fallen, how much is in flat steps, 1 = the canvas's shade is in dots too
    rip: vec4<f32>,    // which way the rip goes (x, y), which one it is; how much there is of the letters
    font: array<vec4<u32>, 5>, // ten letters from none to dense, two numbers each: rows of 8 bits
    grown: vec4<f32>,  // for how long there has been music (0..1): what is subtle shows more; how far the pitches turn the inks' hue; another figure just now; how long ago the rip began (s)
    motes: array<vec4<f32>, 8>,  // see living.wgsl
    cells: array<vec4<u32>, 144>, // 48 x 48 cells, a byte each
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

// What is left of a light that far on its way (as `dimmed` in mod.rs): in a slow song soon dim, then
// faint for long.
fn dimmed(x: f32) -> f32 {
    return mix(exp(-x), 0.82 * exp(-3.2 * x) + 0.18 * exp(-0.6 * x), u.sound.turn.w);
}

// What passes `far` px from where it was given off (smooth: its slope bends the picture).
fn passing(far: f32) -> vec4<f32> {
    let x = max(far, 0.0) * u.sound.how.y - u.sound.how.z;
    let i = i32(floor(x + 0.5));
    let f = x + 0.5 - floor(x + 0.5);
    let v = past(i - 1) * (0.5 * (1.0 - f) * (1.0 - f)) + past(i) * (0.5 + f * (1.0 - f)) + past(i + 1) * (0.5 * f * f);
    return v * dimmed(max(far, 0.0) / u.sound.how.w) * smoothstep(122.0, 80.0, x);
}

// How far in from the window's border a place is (px), round in the corners.
fn inward(at: vec2<f32>) -> f32 {
    let s = on_screen(at);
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

// A line `half` px to either side of where `d` is 0, its edge as sharp as the screen is.
fn stroke(d: f32, half_: f32) -> f32 {
    let px = u.c.x;
    return clamp((half_ - abs(d)) / px + 0.5, 0.0, 1.0) * min(half_ / (0.5 * px), 1.0);
}

// The rings hits let go of, `away` px from the canvas in the direction `turn`. A front as sharp as a cut, drawn by
// the sound it left with: bold where that was loud, a hair or nothing where it was still. Hair lines follow
// it closer and closer, and the strip between is glass.
fn hits(away: f32, turn: f32) -> Hits {
    let pitch = abs(turn) / 3.14159265;
    // (Between two ranges as between their middles: a step would break the line.)
    let at = clamp(pitch * 16.0 - 0.5, 0.0, 14.999);
    let b = i32(at);
    let there = max(1.0 + 0.8 * sin(turn) * mix(u.sound.pan[b / 4][b % 4], u.sound.pan[(b + 1) / 4][(b + 1) % 4], fract(at)), 0.0);
    let size = u.sound.middle.z;
    let wet = 1.0 + 1.2 * u.sound.room.x;
    let fine_ = clamp(size / 1500.0, 0.75, 1.6);
    var out = Hits(vec3<f32>(0.0), vec3<f32>(0.0), 0.0);
    for (var i = 0; i < 12; i++) {
        let r = u.sound.rings[i];
        if r.y < 0.004 {
            continue;
        }
        let strip = size * (0.012 + 0.030 * smoothstep(0.0, 0.2 * size, r.x)) * (0.6 + 0.4 * r.w) * wet;
        if away > r.x + 0.05 * size || away < r.x - 2.2 * strip - 0.05 * size {
            continue;
        }
        let loose = smoothstep(0.0, 0.16 * size, r.x);
        let own = shape_of(i, turn) * there;
        let x = away - r.x - loose * size * 0.020 * r.w * own;
        let bold = mix(0.7, smoothstep(0.02, 0.50, abs(own)), loose);
        let xs = x - vec3<f32>(1.0, 0.0, -1.0) * size * 0.006 * loose * u.sound.fire.y; // (red ahead)
        let half_ = (0.45 + (0.5 + 1.3 * r.w) * bold) * fine_;
        var line = vec3<f32>(stroke(xs.x, half_), stroke(xs.y, half_), stroke(xs.z, half_)) * (0.35 + 0.65 * bold);
        var back = 0.0;
        for (var k = 1; k < 4; k++) {
            back += stroke(x + strip * (1.0 - pow(0.55, f32(k))) * 1.15, 0.40 * fine_) * pow(0.6, f32(k));
        }
        let t = -x / strip;
        let within = f32(x < 0.0) * exp(-2.2 * max(t, 0.0));
        line += vec3<f32>(0.75 * back * (0.25 + 0.75 * bold) + 0.16 * within * (0.3 + 0.7 * bold));
        let v = 2.0 * r.y * line;
        out.bass += v * (1.0 - r.z);
        out.voice += v * r.z;
        let lens = clamp(t, 0.0, 1.0);
        out.steep += 1.6 * r.y * r.w * (0.35 + 0.65 * bold) * sin(lens * 6.2831853) * (1.0 - lens);
    }
    return out;
}

// A colour whose hue the pitch turns: low ones to the warm side, high ones to the cool. White and black take on a breath of it.
fn hued(ink: vec3<f32>, pitch: f32, much: f32) -> vec3<f32> {
    if much < 0.01 {
        return ink;
    }
    let a = (0.45 - pitch) * 1.25 * much;
    let turned_ = vec2<f32>(cos(a) * ink.y - sin(a) * ink.z, sin(a) * ink.y + cos(a) * ink.z);
    let of_ = 0.7 - 3.6 * pitch;
    let bare = 1.0 - smoothstep(0.02, 0.07, length(ink.yz));
    return vec3<f32>(ink.x - 0.10 * bare * much * step(0.6, ink.x), turned_ + bare * much * 0.10 * vec2<f32>(cos(of_), sin(of_)));
}

fn sheet(s: vec2<f32>) -> Sheet {
    let away = max(canvas_distance(s), 0.0);
    var out = border(s, away);
    out.h += liquid(s, away);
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
    if u.sound.living.z > 0.003 {
        let v = figures(s, away);
        out = Sheet(out.h + v.h, out.a + v.a, out.b + v.b);
    }
    return out;
}

// The small pictures (passes.rs) that are looked up below: the plain background in OKLab and the light in the air (`air`); the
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
    // One sheet. Its slopes are taken over some px, so its edges are clean and none is jagged.
    let g = 5.0;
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
    let size = clamp(ceil(u.a.xy * (1.0 + 2.0 * OVER) / 2.0), vec2<f32>(2.0), vec2<f32>(1920.0));
    let at = world((pos.xy / size * (1.0 + 2.0 * OVER) - OVER) * window);
    return Coarse(vec4<f32>(look(at / u.c.xy), air(at, max(canvas_distance(at), 0.0))), glass(at), ripples(at));
}

// Where a place is in them.
fn small(s: vec2<f32>) -> vec2<f32> {
    return (on_screen(s) / (u.a.xy * u.c.xy) + OVER) / (1.0 + 2.0 * OVER);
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

fn sounding(place: vec2<f32>) -> vec3<f32> {
    let exact = world(place * u.c.xy);
    let d = canvas_distance(exact);
    if d < -8.0 {
        return srgb(shaded(textureSampleLevel(coarse_look, smoothly, small(exact), 0.0).xyz, canvas_shade(exact))); // (under the canvas)
    }
    // Pixels: the light is printed in dots or letters (print.wgsl), on a ground that stays smooth. They spread from the canvas and draw back to it.
    let square = square_at(exact, u.sound.stiff.y);
    let order = dot_order(square.id);
    let off = max(canvas_distance(square.at), 0.0);
    let reaches = off / (0.5 * u.sound.middle.z + off);
    let sign_ = letter_at(exact, max(2.2 * u.sound.stiff.y, 8.0));
    let written_ = smoothstep(0.0, 0.4, 1.4 * u.sound.rip.w - reaches);
    var dotted = smoothstep(0.0, 0.4, 1.4 * u.sound.fire.z - reaches);
    // (Where there are both, patches of letters stand among the dots.)
    let lettered = written_ > 0.01 && (dotted < 0.01 || 0.5 + 0.5 * sin(sign_.id.x * 0.21 + u.sound.time.x) * cos(sign_.id.y * 0.27) < written_ * 0.55);
    let strewn = dotted > 0.01 && !lettered && u.sound.print_.x > 3.5;
    let printed = lettered || dotted > 0.01 && !strewn;
    let middle_ = select(square.at, sign_.at, lettered);
    dotted = select(dotted, written_, lettered);
    let rip = rip_at(exact, d);
    var pointed = select(exact, middle_, printed) - rip.push;
    var strew = vec2<f32>(0.0);
    if strewn {
        // (Hardly at the canvas, further out ever more: what goes out dissolves.)
        strew = (vec2<f32>(order, bayer(square.id.yx + vec2<f32>(3.0, 6.0))) - 0.5) * dotted * u.sound.middle.z * 0.11 * smoothstep(0.0, 0.25 * u.sound.middle.z, off);
        pointed += strew;
    }
    var column = vec2<f32>(0.0);
    if u.sound.cut.x > 0.01 {
        let v = sorted(pointed, square);
        pointed = v.xy;
        column = v.zw;
    }
    if u.sound.cut.y > 0.003 {
        pointed.y -= fallen(square);
    }
    // (Its shade is printed too in some parts of a song.)
    var shade = canvas_shade(exact);
    if printed && u.sound.cut.w > 0.5 {
        shade = mix(shade, floor(canvas_shade(square.at) / 0.09 + bayer(square.id)) * 0.09, dotted);
    }
    let size = u.sound.middle.z;
    let share = u.sound.how.x;
    let clock = u.sound.air.z;
    let light = u.sound.middle.w;
    // What the pointer drags along, it drags all of: the light in the air and the glass too.
    // (Nothing bends right at the border: the canvas's shadow stays put.)
    let free = smoothstep(0.0, 70.0, max(d, 0.0));
    let hand = wake(pointed) * free;
    // And all of it is seen through the ripples of the whole sound.
    let waves = textureSampleLevel(coarse_ripples, smoothly, small(pointed), 0.0);
    let drawn_in = whirl(pointed);
    // (A storm drowns the small waves: it is one great movement.)
    let s = drawn_in.s + hand.xy + (1.0 - 0.6 * u.sound.storm.x) * min(share, 1.5) * (0.12 + 0.30 * u.sound.fire.x) * (1.0 + 0.4 * u.sound.grown.x) * smoothstep(0.0, 30.0, max(d, 0.0)) * waves.xy;
    let away = max(canvas_distance(s), 0.0);
    // Straight away from the canvas, and along it.
    let e = 6.0;
    let grown = vec2<f32>(
        canvas_distance(s + vec2<f32>(e, 0.0)) - canvas_distance(s - vec2<f32>(e, 0.0)),
        canvas_distance(s + vec2<f32>(0.0, e)) - canvas_distance(s - vec2<f32>(0.0, e)));
    let out = grown / max(length(grown), 1e-3);
    let along = vec2<f32>(-out.y, out.x);
    // The direction from the canvas's middle (0 = straight down in the drawing).
    let on = s - u.sound.middle.xy;
    let turn = atan2(on.x, on.y);
    let level = towards(turn);

    let sheet_ = textureSampleLevel(coarse_glass, smoothly, small(s), 0.0);
    let slope = sheet_.xy;
    let airy = textureSampleLevel(coarse_look, smoothly, small(s), 0.0).w + 1.5 * drawn_in.light;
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
    let gone = max(away * loose + 0.040 * size * own_way * smoothstep(0.05 * size, 0.16 * size, away) - 0.018 * size * tone * smoothstep(0.02 * size, 0.18 * size, away), 0.0) + dot(slope, out) * 0.016 * size;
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
    let wild = 0.12 + 0.34 * u.sound.fire.x;
    var bend = share * wild * (out * (steep * 85.0 - (u.sound.hit.x * 0.10 + kick * 0.09) * min(away, 0.4 * size))
        + along * (u.sound.air.x * 70.0 * exp(-away / (0.35 * size)) + w.z * 26.0 * (1.0 + 2.0 * u.sound.sides.z) * sin(away * 0.011 - clock * 1.7)));
    // A near sound swells towards you, a far one draws back; one that gets brighter lifts it all.
    // (Held, or a canvas zoomed in on would throw it far.)
    bend += on * min(1.0, 0.4 * size / max(length(on), 1.0)) * 0.025 * (0.45 - u.sound.room.w) + vec2<f32>(0.0, 0.010 * size * u.sound.sides.y);
    bend += slope * 0.013 * size;
    // (Rings are cut into the picture as it lies: they are not swayed by what else moves.)
    let still = exact - rip.push + hand.xy;
    let still_on = still - u.sound.middle.xy;
    let still_away = max(canvas_distance(still), 0.0);
    let still_turn = atan2(still_on.x, still_on.y);
    let struck = hits(still_away, still_turn);
    bend += out * struck.steep * 0.010 * size * share * wild;
    // (It may not reach in to the canvas's shadow, which would be smeared out into dark bands.)
    let inwards = max(-dot(bend, out), 0.0);
    let room = max(away - 32.0, 0.0) + 1.0;
    bend += out * (inwards - room * (1.0 - exp(-inwards / room)));
    // The wave itself: now, as a line, and lately, as a groove.
    let round_ = dot(on, on) / max(dot(on, out), 0.3 * length(on));
    // (The line is hardly bent by what passes: its shape is the sound's and nothing else's.
    // It is a solid thing in the liquid: a hand moves it, but what runs through the rest only as far
    // as it is not `stiff`.)
    // (It is never in pixels either.)
    let firm = exact + hand.xy + (1.0 - u.sound.stiff.x) * (s - pointed - hand.xy);
    let firm_away = max(canvas_distance(firm), 0.0);
    let firm_on = firm - u.sound.middle.xy;
    let line_ = scope(mix(firm_away, gone, 0.2 * (1.0 - u.sound.stiff.x)), atan2(firm_on.x, firm_on.y), dot(firm_on, firm_on) / max(dot(firm_on, out), 0.3 * length(firm_on)));
    let written = spiral(gone, turn, round_);
    let long = petals(away, turn, round_);
    let more = 1.0 + 0.7 * u.sound.grown.x;
    // How far red and blue part here: the kick everywhere, more where a wave passes.
    let apart = share * (1.0 - 0.6 * light) * u.sound.fire.y * 0.021 * size * (0.45 * kick + 0.7 * w.x + 1.6 * abs(steep) + 0.5 * (struck.bass.y + struck.voice.y) + 0.5 * abs(waves.w)) * (1.0 + 0.8 * u.sound.sides.w);
    // (What is wide parts them sideways, as two eyes see it.)
    let sideways = vec2<f32>(share * u.sound.fire.y * 0.012 * size * u.sound.sides.x * (0.4 + 0.6 * level), 0.0);

    // The light of tongues standing on the border, as high as their pitch range is loud, in rays.
    let fan = turn + 0.0011 * away * sin(turn * 4.0 + u.sound.air.w);
    let rays = 0.8 + 0.2 * sin(fan * 17.0 + u.sound.air.w) * sin(fan * 26.0 - u.sound.air.w * 0.7);
    let tall = (0.03 + 0.2 * level) * (0.75 + 0.5 * u.sound.room.w) * size * (0.75 + 0.25 * rays);
    // The wave the returning bass lets go of: one wide band of light.
    let x = (gone - u.sound.time.w) / (0.08 * size);
    let front = exp(-x * x) * u.sound.mood.x;
    // The lamp on the glass: a soft sheen, more of it at a snap.
    let lamp = vec2<f32>(cos(u.sound.mood.w), sin(u.sound.mood.w));
    let n = normalize(vec3<f32>(-slope * 1.6, 1.0));
    let facing = dot(n.xy, lamp);
    // (Only light, never shade: it is a fluid, not a solid.)
    // (And where the glass stands steep towards it the lamp itself shines in it, a patch with a clean edge.)
    let steepness = dot(vec3<f32>(-slope * 2.4, 1.0) / sqrt(1.0 + 5.76 * dot(slope, slope)), vec3<f32>(lamp, 0.0));
    let mirrored = smoothstep(0.70, 0.73, steepness) * (0.5 + 0.5 * smoothstep(0.70, 0.95, steepness));
    let sheen = max(facing, 0.0) * max(facing, 0.0) * (0.04 + 0.14 * u.sound.time.y);
    let shine = 0.45 * more * mirrored * (0.25 + 0.75 * u.sound.mood.y) * smoothstep(0.02 * size, 0.10 * size, away) * share;
    let sharp = 1.6 + 1.2 * u.sound.scenes[1].z; // (soft music has soft rings)

    // How strong what is drawn on the ground is: most at the canvas, little by the main line, more again past it, and
    // less and less further out.
    let faint = exp(-pow(away / (0.24 * size), 1.5));
    let beside = line_off / (0.016 * size);
    let strong = mix(0.72, 1.0, exp(-away / (0.018 * size))) * mix(0.25, 1.0, faint) * (1.0 - 0.75 * exp(-beside * beside));
    // (The main line lies on top of it all, with a hair of bare ground on either side.)
    let bare = min(u.sound.scope.x, 1.0) * exp(-pow(line_off / (0.0042 * size), 2.0));
    var shapes = crisp(exact - rip.push + 0.4 * strew);
    var solid = vec2<f32>(0.0);
    if printed {
        // (Cells and motes are printed too where there are dots or letters.)
        solid = crisp(middle_);
        shapes = mix(shapes, select(step(vec2<f32>(order), solid * 0.85) * 0.8, vec2<f32>(0.0), lettered), dotted);
    }
    shapes *= mix(0.40, 1.0, faint);
    // (What a held note draws is there to be seen.)
    if u.sound.living.z > 0.003 {
        let drawn = figure_lines(s, away);
        shapes.x = max(shapes.x, drawn);
    }
    shapes = max(shapes, min(long.lines * (0.8 + 0.2 * more), vec2<f32>(0.95)));
    shapes *= 1.0 - 0.85 * exp(-beside * beside);
    // Pushed far, a pitch turns the hue of the light where it stands.
    let high = 0.5 - 0.5 * cos(turn);
    let pushed = u.sound.grown.y * smoothstep(0.35, 0.9, level);
    let ink_a = hued(u.sound.inks[0].xyz, high, pushed);
    let ink_b = hued(u.sound.inks[1].xyz, high, pushed);
    var through = vec3<f32>(0.0);
    if rip.hole > 0.0 {
        through = below(rip, exact);
    }
    let ground = select(vec2<f32>(0.0), exact - rip.push - pointed, printed);
    var colour = vec3<f32>(0.0);
    for (var i = 0; i < 3; i++) {
        let c = select(i, 1, printed); // (a dot is whole: its colours do not part)
        let part = f32(1 - c) * apart; // red ahead, blue behind
        var lab = textureSampleLevel(coarse_look, smoothly, small(s + ground + free * (bend * (1.0 + 0.10 * f32(1 - c)) + out * part + sideways * f32(1 - c))), 0.0).xyz;
        let hit = vec2<f32>(struck.bass[c], struck.voice[c]);
        let v = arriving(gone, side, -part * 2.0);
        let ring = (pow(max(v.x, 0.0), sharp) + 0.2 * halo) * (0.65 + 0.7 * tone) * 0.70 + front;
        let reach = max(away - part * 1.6, 0.0) / tall;
        let tongue = u.sound.fire.w * level * rays * exp(-reach * reach * 1.6);
        let crest = (max(waves.z, 0.0) + max(waves.w, 0.0)) * wild;
        // How much of the bass's ink there is here, and of the voice's.
        // (A flat ground stays so: what is soft is faint on it, or it would be milk.)
        let much = 1.15 * share * (vec2<f32>(0.20 * written[c], 0.0) + (1.0 - 0.65 * u.sound.hit.y) * more * vec2<f32>(
            0.17 * ring + 0.06 * v.y + 0.08 * held_a + 0.10 * crest * free,
            0.22 * tongue + 0.05 * v.z + 0.09 * held_b + 0.22 * airy) + 1.1 * long.inks);
        var ink = vec2<f32>(0.80, 0.70) * (1.0 - exp(-much));
        // Sorted: brightest where the column begins, as loud as its pitch is.
        ink = mix(ink, clamp(ink * (1.5 - 1.2 * column.x) + vec2<f32>(0.45 * level * (1.0 - column.x) * (1.0 - column.x), 0.0), vec2<f32>(0.0), vec2<f32>(0.85)), column.y);
        // In flat steps, as a poster is printed.
        ink = mix(ink, floor(min(ink * 1.5, vec2<f32>(0.8)) * 5.0 + 0.5) / 5.0, u.sound.cut.z);
        // (Fine lines are in no steps: they would break up.)
        ink = 1.0 - (1.0 - ink) * exp(-1.15 * share * vec2<f32>(0.75, 0.55) * hit);
        ink *= mix(0.65, 1.0, faint);
        if printed {
            // (A dot is there or it is not; hats fill them in.)
            // (Round the canvas stands a halo of them, as wide as the pitch of that direction is loud.)
            let halo_ = 0.60 * exp(-away / ((0.05 + 0.20 * level) * size)) * (0.35 + 0.65 * level) * share;
            var dots = 0.62 * strong * step(vec2<f32>(0.04 + 0.96 * order), (max(ink - 0.08, vec2<f32>(0.0)) * vec2<f32>(1.4 + 0.8 * u.sound.time.z) + vec2<f32>(max(halo_ - 0.05, 0.0), 0.0)));
            if lettered {
                let all = ink + vec2<f32>(halo_, 0.0) + 1.1 * solid;
                let bright = max(all.x, all.y);
                // (Each beat brings others, more so with hats.)
                let other = (chance(sign_.id + u.sound.stiff.w * 3.0) - 0.5) * (0.20 + 0.25 * u.sound.time.z);
                dots = all / max(bright, 0.01) * 0.85 * strong * letter(1.75 * bright - 0.10 + other * smoothstep(0.05, 0.2, bright), sign_.within, sign_.px);
            }
            ink = mix(ink, dots, dotted);
        }
        // What gives light lifts what is dark a little, on a flat ground hardly.
        let glow = 0.10 * (much.x + much.y) * (1.0 - light) * (1.0 - 0.8 * u.sound.hit.y);
        lab.x += (glow / (1.0 + 2.0 * glow) + min(share, 1.4) * sheen + 0.10 * hand.z * (1.0 - light)) * (1.0 - lab.x);
        var seen = vec3<f32>(clamp(lab.x, 0.0, 0.985), lab.yz);
        let plain = shaded(seen, shade);
        seen = laid(seen, ink_a, ink.x);
        seen = laid(seen, ink_b, ink.y * (1.0 - 0.5 * ink.x));
        // (What is mirrored is lighter and takes the voice's colour, as glass before a coloured lamp.)
        seen = mix(seen, vec3<f32>(min(seen.x + 0.13, 0.985), mix(seen.yz, ink_b.yz, 0.45)), min(shine, 0.8));
        seen = shaded(seen, shade);
        // (On paper a press shows as a tint.)
        seen = laid(seen, u.sound.inks[0].xyz, light * 0.25 * clamp(hand.z, 0.0, 1.0));
        seen = mix(seen, ink_a, shapes.x);
        seen = mix(seen, ink_b, shapes.y);
        seen = mix(seen, through, rip.hole);
        seen = mix(seen, plain, 0.9 * bare);
        // The main line. (Before its own colour it is a lighter one, or a darker, or it would drown in it.)
        let line_ink = vec4<f32>(hued(u.sound.inks[2].xyz, high, 0.7 * pushed), u.sound.inks[2].w);
        let above = clamp(seen.x + 0.24 - line_ink.x, 0.0, max(0.94 - line_ink.x, 0.0)) * (1.0 - line_ink.w);
        let below = clamp(line_ink.x - (seen.x - 0.24), 0.0, 0.30) * line_ink.w;
        let bright = vec3<f32>(line_ink.x + above - below, line_ink.yz * (1.0 - 1.9 * above));
        seen = mix(seen, bright, 1.0 - exp(-2.4 * line_[i]));
        colour[i] = srgb(seen)[i];
    }
    return colour;
}
