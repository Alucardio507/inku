// The sound in the background (sound/mod.rs): the canvas gives off what is heard as light in the
// air. At a distance from it shows what was heard that long ago, so a hit is a thin ring going out
// and a held note a wide one; tongues of light stand on its border. All of it is drawn in two inks
// and the main line's (colours.rs), never mixed into others. All of it is in a fluid
// (fluid.wgsl), which has the energy, bends what is seen through it softly and glows where it is dense.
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
    living: vec4<f32>, // how much there is of -, the motes, the bass's figure, the cells
    storm: vec4<f32>,  // how much of a storm, how far it has turned, -, how far from the last figure to this
    plate: vec4<f32>,  // the figure's waves each way, the last one's
    stiff: vec4<f32>,  // how much the main line keeps its own shape; how wide a dot is, and a cell (px); which beat it is
    print_: vec4<f32>, // which dots; the rip: 1 = there is one, -, what is seen through it
    cut: vec4<f32>,    // how much is sorted, how far columns have fallen, how much is in flat steps, 1 = the canvas's shade is in dots too
    rip: vec4<f32>,    // which way the rip goes (x, y), which one it is; how much there is of the letters
    font: array<vec4<u32>, 5>, // ten letters from none to dense, two numbers each: rows of 8 bits
    grown: vec4<f32>,  // for how long there has been music (0..1): what is subtle shows more; how far the pitches turn the inks' hue; another figure just now; how long ago the rip began (s)
    motes: array<vec4<f32>, 8>,  // see living.wgsl
    cells: array<vec4<u32>, 144>, // 48 x 48 cells, a byte each
    fluid: vec4<f32>,  // whether there is music for it, 0..1, how long the frame is (s), how far it has streamed outwards (turns), the beat, rounded (`swell`)
    panes: vec4<f32>,  // the glass's own slow clock (radians), how far it has streamed outwards (turns), -, -
    layers: vec4<f32>, // how sharp, how liquid, how hazy it is, 0..1 each, its breath (-1..1)
    beings: array<vec4<f32>, 6>, // of each that swims in it: where, how it goes (sizes, a second); its light, its pitch (beings.rs)
    nerves: array<vec4<f32>, 2>, // how far out an impulse is (sizes), its direction (radians), how strong
    over: array<vec4<f32>, 2>, // what comes over it all (over.rs): rays, -, -, light left standing; the lens looking further out, how far out the shock is (of the size), how strong
    echoes: array<vec4<f32>, 13>, // the rings it lets go of (the first: the main one itself): how strong, how hard pressed, how sharp
    lines: array<vec4<u32>, 832>, // how far out each is (of the size), 512 points, two to a number, from above round to there again
    tune: array<vec4<f32>, TUNED>, // what can be set by hand (tune.rs): `tune(K_...)`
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

// The rings hits let go of, in the direction `turn`, `at_` as `loosened` has it. A hard hit's is clean; a soft or a sung one's (and in soft music
// all of them) is a wobbly outline in the liquid: it opens into the song's figure (`swayed`: how far out it is seen there), wider and softer as it
// goes, and where it lies under a slope of the glass (`parted`, px) its colours come apart.
// The clean one: a front as sharp as a cut, drawn by
// the sound it left with: bold where that was loud, a hair or nothing where it was still. Hair lines follow
// it closer and closer, and the strip between is glass.
fn hits(at_: vec2<f32>, swayed: f32, turn: f32, parted: f32) -> Hits {
    let away = at_.x;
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
        let soft = smoothstep(0.35, 0.75, tune(K_RING_SOFT) + 0.75 * r.z + 0.85 * (1.0 - min(u.sound.scenes[1].z, smoothstep(0.30, 0.70, u.sound.fire.x))));
        if soft > 0.01 {
            let far = smoothstep(0.0, 0.6 * size, r.x);
            let line = (1.3 + size * 0.0075 * far * wet) * (0.6 + 0.4 * r.w) * tune(K_RING_WIDE);
            let glow = size * (0.007 + 0.045 * far) * r.w * wet;
            if swayed < r.x + 6.0 * line + 0.08 * size && swayed > r.x - 5.0 * glow - 0.08 * size {
                let opened = smoothstep(0.0, 0.16 * size, r.x);
                let x = swayed - r.x - opened * size * tune(K_RING_WOBBLE) * r.w * there * shape_of(i, turn);
                let xs = x - vec3<f32>(1.0, 0.0, -1.0) * (tune(K_RING_PART) * size * 0.007 * opened * u.sound.fire.y + parted);
                let front = exp(-xs * xs / (line * line));
                let v = soft * r.y * (tune(K_RING_FRONT) * front + tune(K_RING_HALO) * select(exp(xs / glow), front, xs > vec3<f32>(0.0)));
                out.bass += v * (1.0 - r.z);
                out.voice += v * r.z;
                let mid = exp(-x * x / (line * line));
                out.steep += soft * r.y * r.w * (select(exp(x / glow), mid, x > 0.0) - mid + x / line * mid);
            }
        }
        if soft > 0.99 {
            continue;
        }
        let strip = tune(K_RING_STRIP) * size * (0.012 + 0.030 * smoothstep(0.0, 0.2 * size, r.x)) * (0.6 + 0.4 * r.w) * wet;
        if away > r.x + 0.05 * size || away < r.x - 2.2 * strip - 0.05 * size {
            continue;
        }
        let loose = smoothstep(0.0, 0.16 * size, r.x);
        let own = shape_of(i, turn) * there;
        let x = (away - r.x - loose * size * tune(K_RING_CLEAN_WOBBLE) * r.w * own) / at_.y;
        let bold = mix(0.7, smoothstep(0.02, 0.50, abs(own)), loose);
        let xs = x - vec3<f32>(1.0, 0.0, -1.0) * tune(K_RING_PART) * size * 0.006 * loose * u.sound.fire.y; // (red ahead)
        let half_ = (0.45 + (0.5 + 1.3 * r.w) * bold) * fine_;
        var line = vec3<f32>(stroke(xs.x, half_), stroke(xs.y, half_), stroke(xs.z, half_)) * (0.35 + 0.65 * bold);
        var back = 0.0;
        for (var k = 1; k < 4; k++) {
            back += stroke(x + strip * (1.0 - pow(0.55, f32(k))) * 1.15, 0.40 * fine_) * pow(0.6, f32(k));
        }
        let t = -x / strip;
        let within = f32(x < 0.0) * exp(-2.2 * max(t, 0.0));
        line += vec3<f32>(tune(K_RING_LINES) * back * (0.25 + 0.75 * bold) + 0.16 * within * (0.3 + 0.7 * bold));
        let v = tune(K_RING_CLEAN) * (1.0 - soft) * r.y * line;
        out.bass += v * (1.0 - r.z);
        out.voice += v * r.z;
        let lens = clamp(t, 0.0, 1.0);
        out.steep += 1.6 * (1.0 - soft) * r.y * r.w * (0.35 + 0.65 * bold) * sin(lens * 6.2831853) * (1.0 - lens);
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

// The small pictures (passes.rs) that are looked up below: the ground in OKLab; the light at the canvas's border; the ripples
// (ripples.wgsl). And smaller still, for they are wide and smooth, the panes of glass (`panes_at`): how high both stand, the
// deeper one's first, and how the upper one rises; how the deeper one rises (x, y), and how hazy it is there.
@group(1) @binding(0) var coarse_look: texture_2d<f32>;
@group(1) @binding(1) var coarse_sheet: texture_2d<f32>;
@group(1) @binding(2) var smoothly: sampler;
@group(1) @binding(3) var coarse_ripples: texture_2d<f32>;
@group(1) @binding(4) var coarse_skin: texture_2d<f32>;
@group(1) @binding(5) var coarse_deep: texture_2d<f32>;
const OVER = 0.1; // how far they reach past the window on each side
const UNSEEN = 64.0; // so far in under the canvas (px) nothing bends the eye: only the ground is worked out there

struct Coarse {
    @location(0) look: vec4<f32>,
    @location(1) sheet: vec4<f32>,
    @location(2) ripples: vec4<f32>,
};

struct Skin {
    @location(0) skin: vec4<f32>,
    @location(1) deep: vec4<f32>,
};

// The place in the world of a px of a small picture that is `less` times smaller.
fn small_place(pos: vec2<f32>, less: f32) -> vec2<f32> {
    let size = clamp(ceil(u.a.xy * (1.0 + 2.0 * OVER) / less), vec2<f32>(2.0), vec2<f32>(1920.0));
    return world((pos / size * (1.0 + 2.0 * OVER) - OVER) * u.a.xy * u.c.xy);
}

@fragment
fn fs_panes(@builtin(position) pos: vec4<f32>) -> Skin {
    let at = small_place(pos.xy, 4.0);
    let d = canvas_distance(at);
    if d < -UNSEEN {
        return Skin(vec4<f32>(-1.0, -1.0, 0.0, 0.0), vec4<f32>(0.0));
    }
    let k = panes_at(at, max(d, 0.0));
    return Skin(vec4<f32>(k.h, k.top), vec4<f32>(k.deep, k.haze, 0.0));
}

@fragment
fn fs_coarse(@builtin(position) pos: vec4<f32>) -> Coarse {
    let at = small_place(pos.xy, 2.0);
    let d = canvas_distance(at);
    let away = max(d, 0.0);
    if d < -UNSEEN {
        return Coarse(vec4<f32>(look(at / u.c.xy), 1.0), vec4<f32>(0.0), vec4<f32>(0.0));
    }
    var held = border(at, away);
    if u.sound.living.z > 0.003 {
        let v = figures(at, away);
        held = Sheet(held.a + v.a, held.b + v.b);
    }
    let size_ = u.sound.middle.z;
    let ground = washed(look(at / u.c.xy), (at - u.sound.middle.xy) / size_, away / size_);
    return Coarse(vec4<f32>(ground, 1.0), vec4<f32>(held.a, held.b, 0.0, 0.0), ripples(at));
}

// Where a place is in them.
fn small(s: vec2<f32>) -> vec2<f32> {
    return (on_screen(s) / (u.a.xy * u.c.xy) + OVER) / (1.0 + 2.0 * OVER);
}

// 1 near by, further off as much less as keeps `far` times it within `most`. (Without a corner: that shows as a crease round the canvas.)
fn held(far: f32, most: f32) -> f32 {
    let x = far / most;
    return 1.0 / sqrt(sqrt(1.0 + x * x * x * x));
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

// Both panes as they are seen at a place: the deeper one through the other.
struct Glass {
    deep: Pane,
    top: Pane,
    sharp: f32,
    haze: f32,
};

fn glass_at(s: vec2<f32>, free: f32) -> Glass {
    let v = textureSampleLevel(coarse_skin, smoothly, small(s), 0.0);
    let haze = textureSampleLevel(coarse_deep, smoothly, small(s), 0.0).z;
    let sharp = clamp(u.sound.layers.x + 0.4 * (0.4 - haze), 0.0, 1.0);
    let top = pane(v.y, v.zw, sharp, haze);
    let under = small(s + free * top.leans * tune(K_GLASS_BEND) * u.sound.middle.z);
    let deep = pane(textureSampleLevel(coarse_skin, smoothly, under, 0.0).x, textureSampleLevel(coarse_deep, smoothly, under, 0.0).xy, 0.6 * sharp, min(haze + 0.25, 1.0));
    return Glass(deep, top, sharp, haze);
}

fn through_glass(s: vec2<f32>, free: f32) -> vec2<f32> {
    let g = glass_at(s, free);
    return g.deep.leans + g.top.leans;
}

// What is seen at a place.
struct Seen {
    colour: vec3<f32>, // (sRGB)
    light: vec4<f32>,  // what gives light there, in linear light, times how much (w): for the lens
    blur: f32,         // how far out of focus it is, 0..1
};

fn sounding(place: vec2<f32>) -> Seen {
    let exact = world(place * u.c.xy);
    let d = canvas_distance(exact);
    if d < -8.0 {
        return Seen(srgb(shaded(textureSampleLevel(coarse_look, smoothly, small(exact), 0.0).xyz, canvas_shade(exact))), vec4<f32>(0.0), 0.0); // (under the canvas)
    }
    // Pixels: the light is printed in dots or letters (print.wgsl), on a ground that stays smooth. They spread from the canvas and draw back to it.
    let square = square_at(exact, u.sound.stiff.y);
    let order = dot_order(square.id);
    let off = max(canvas_distance(square.at), 0.0);
    let reaches = off / (0.5 * u.sound.middle.z + off);
    let sign_ = letter_at(exact, max(2.2 * u.sound.stiff.y, 8.0) * tune(K_LOOK_LETTER_SIZE));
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
        strew = (vec2<f32>(order, bayer(square.id.yx + vec2<f32>(3.0, 6.0))) - 0.5) * dotted * u.sound.middle.z * tune(K_LOOK_DOT_BLUR) * smoothstep(0.0, 0.25 * u.sound.middle.z, off);
        pointed += strew;
    }
    var column = vec2<f32>(0.0);
    if u.sound.cut.x > 0.01 {
        let v = sorted(pointed, square);
        pointed = v.xy;
        column = v.zw;
    }
    if u.sound.cut.y > 0.003 {
        pointed.y -= fallen(square) * tune(K_LOOK_FALL_FAR);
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
    let rippled = (1.0 - 0.6 * u.sound.storm.x) * min(share, 1.5) * (0.05 + 0.32 * u.sound.fire.x * u.sound.fire.x) * (1.0 + 0.4 * u.sound.grown.x) * smoothstep(0.0, 30.0, max(d, 0.0)) * tune(K_BEND_RIPPLES);
    let s = drawn_in.s + hand.xy + rippled * waves.xy;
    // (Only what is drawn is printed, sorted and falls: the soft planes stay whole, or their edges would be torn into steps.)
    let torn = smoothstep(0.0, 0.2, max(max(u.sound.fire.z, u.sound.rip.w), max(u.sound.cut.x, u.sound.cut.y)));
    var plane = s;
    if torn > 0.0 {
        let own = exact - rip.push;
        plane = whirl(own).s + wake(own).xy * free + rippled * textureSampleLevel(coarse_ripples, smoothly, small(own), 0.0).xy;
    }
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

    let sheet_ = textureSampleLevel(coarse_sheet, smoothly, small(s), 0.0);
    let glass = glass_at(plane, free);
    let slope = glass.deep.leans + glass.top.leans;
    let airy = 1.5 * drawn_in.light;
    let held_a = sheet_.x;
    let held_b = sheet_.y;

    // Rings are the canvas's shape where they start and come loose from it further out, as in water: rounder and rounder.
    let rounder = loosened(s, away).x;
    let free_of = smoothstep(0.0, 0.4 * size, away);
    // There they open into the song's own figure.
    let own_way = figure(turn, away / size);
    let loose = 1.0 + free_of * (own_way + 0.04 * sin(turn * 3.0 + clock * 0.4) + 0.03 * sin(turn * 5.0 - clock * 0.6));
    // Their outline is the sound itself: further out where the pitch of that direction was loud.
    let ago = rounder * loose * u.sound.how.y - u.sound.how.z;
    // (Low below, high above; flat at both ends, where the two sides meet.)
    let tone = kept_at(ago * 0.4, 0.5 - 0.5 * cos(turn));
    let under = dot(slope, out) / (1.0 + 2.0 * abs(dot(slope, out)));
    // (Through the glass they are seen out of place: that is where the two are one.)
    let gone = max(rounder * loose + 0.040 * size * own_way * smoothstep(0.05 * size, 0.16 * size, away) - tune(K_AIR_SHAPE) * size * tone * smoothstep(0.02 * size, 0.18 * size, away), 0.0) + under * 0.016 * size;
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
    // (Held: pushed further than the wave is wide the picture would fold over, with a torn edge.)
    let pushed_ = steep * tune(K_BEND_BASS);
    var bend = share * wild * (out * (mix(0.25, 1.0, wildly()) * pushed_ * held(abs(pushed_), 0.05 * size) - (swell() * tune(K_BEND_HELD) + wildly() * kick * tune(K_BEND_KICK)) * away * held(away, 0.4 * size))
        + along * (wildly() * u.sound.air.x * tune(K_BEND_SNAP) * exp(-away / (0.35 * size)) + w.z * tune(K_BEND_VOICE) * (1.0 + 2.0 * u.sound.sides.z) * sin(away * 0.011 - clock * 1.7)));
    // A near sound swells towards you, a far one draws back; one that gets brighter lifts it all.
    // (Held, or a canvas zoomed in on would throw it far.)
    bend += on * held(length(on), 0.4 * size) * tune(K_BEND_NEAR) * (0.45 - u.sound.room.w) + vec2<f32>(0.0, tune(K_BEND_SWEEP) * size * u.sound.sides.y);
    bend += slope * tune(K_GLASS_BEND) * size;
    // (Glass bends blue more than red.)
    let prism = slope * tune(K_GLASS_PRISM) * size * (0.6 + 0.4 * u.sound.fire.x);
    // (Clean rings are cut into the liquid: they go with it and lie under the glass, but are in no pixels.)
    // (Looked up at their own place where the rest is in pixels or columns, or they would break into dashes.)
    var moved = s - pointed + free * slope * tune(K_GLASS_BEND) * size;
    if printed || strewn || u.sound.cut.x > 0.01 || u.sound.cut.y > 0.003 {
        let own = small(exact);
        moved = whirl(exact).s - exact + hand.xy + rippled * textureSampleLevel(coarse_ripples, smoothly, own, 0.0).xy + free * through_glass(exact, free) * tune(K_GLASS_BEND) * size;
    }
    let still = exact - rip.push + moved;
    let still_on = still - u.sound.middle.xy;
    let still_away = max(canvas_distance(still), 0.0);
    let still_turn = atan2(still_on.x, still_on.y);
    let still_rounder = loosened(still, still_away);
    let struck = hits(still_rounder, gone, still_turn, under * 0.012 * size);
    // (The other lines are firmer than the rest in a storm: wound up as far as that they would be a tangle.)
    let laid_ = still - 0.75 * u.sound.storm.x * moved;
    let laid_on = laid_ - u.sound.middle.xy;
    let lines_ = echoes(loosened(laid_, max(canvas_distance(laid_), 0.0)), atan2(laid_on.x, laid_on.y), dot(laid_on, laid_on) / max(dot(laid_on, out), 0.3 * length(laid_on)));
    bend += out * (struck.steep * wild + 1.6 * lines_.steep) * tune(K_RING_BEND) * size * share;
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
    // Where in the liquid one looks here: what floats in it is looked up there, as the picture is.
    let within = s + free * bend;
    let in_away = max(canvas_distance(within), 0.0);
    let in_on = within - u.sound.middle.xy;
    let long = petals(in_away, atan2(in_on.x, in_on.y), dot(in_on, in_on) / max(dot(in_on, out), 0.3 * length(in_on)));
    let more = 1.0 + 0.7 * u.sound.grown.x;
    // How far red and blue part here: the kick everywhere, more where a wave passes.
    let parted = share * (1.0 - 0.6 * light) * u.sound.fire.y * tune(K_COLOUR_APART_WAVES) * size * (0.45 * kick * wildly() + 0.7 * w.x + 1.6 * abs(steep) + 0.5 * (struck.bass.y + struck.voice.y) + 0.5 * abs(waves.w) + 1.3 * lines_.pressed) * (1.0 + 0.8 * u.sound.sides.w);
    // (Held well within the way from the canvas to here: past that a colour would find nothing but the canvas's border, and
    // fill all up to some line round it.)
    let apart = parted * held(parted, 0.002 * size + 0.022 * size * away / (away + 0.10 * size));
    // (What is wide parts them sideways, as two eyes see it.)
    let sideways = vec2<f32>(share * u.sound.fire.y * 0.012 * size * u.sound.sides.x * (0.4 + 0.6 * level), 0.0);

    // The light of tongues standing on the border, as high as their pitch range is loud, in rays.
    let fan = turn + 0.0011 * away * sin(turn * 4.0 + u.sound.air.w);
    let rays = 0.8 + 0.2 * sin(fan * 17.0 + u.sound.air.w) * sin(fan * 26.0 - u.sound.air.w * 0.7);
    let tall = (0.03 + tune(K_LOOK_TONGUE_TALL) * level) * (0.75 + 0.5 * u.sound.room.w) * size * (0.75 + 0.25 * rays);
    // The wave the returning bass lets go of: one wide band of light.
    let x = (gone - u.sound.time.w) / (0.08 * size);
    let front = exp(-x * x) * u.sound.mood.x * tune(K_AIR_DROP);
    // (Near the canvas the surface is nearly only clear: its edges and its shine are further out.)
    let lamp = vec2<f32>(cos(u.sound.mood.w), sin(u.sound.mood.w));
    let tilt = length(slope);
    let outer = smoothstep(0.04, 0.42, rounder / size);
    let sharp = tune(K_AIR_SHARP) + 1.2 * u.sound.scenes[1].z; // (soft music has soft rings)

    // How strong what is drawn on the ground is: most at the canvas, little by the main line, more again past it, and
    // less and less further out.
    let faint = exp(-pow(away / (tune(K_ALL_FAR) * size), 1.5));
    let beside = line_off / (0.016 * size);
    let strong = mix(0.72, 1.0, exp(-away / (0.018 * size))) * mix(0.25, 1.0, faint) * (1.0 - tune(K_LINE_DIMS) * exp(-beside * beside));
    // (The main line lies on top of it all, with a hair of bare ground on either side.)
    let bare = min(u.sound.scope.x, 1.0) * exp(-pow(line_off / (max(tune(K_LINE_BARE), 1e-5) * size), 2.0));
    let ground = select(vec2<f32>(0.0), exact - rip.push - pointed, printed);
    // (Strewn they would be gone: they are less so.)
    let floats = within + ground - 0.6 * strew;
    let mote = motes(floats, u.c.x, free * (out * apart + sideways - prism));
    // (The bass's ink; the voice's as red, green and blue see it.)
    var shape_a = cell_ink(floats);
    var shape_b = mote_ink(mote.ink);
    var solid = vec2<f32>(0.0);
    if printed {
        // (Cells and motes are printed too where there are dots or letters.)
        solid = vec2<f32>(cell_ink(within), mote_ink(motes(within, u.c.x, vec2<f32>(0.0)).ink).y);
        let dots = select(step(vec2<f32>(order), solid * 0.85) * 0.8, vec2<f32>(0.0), lettered);
        shape_a = mix(shape_a, dots.x, dotted);
        shape_b = mix(shape_b, vec3<f32>(dots.y), dotted);
    }
    shape_a *= mix(0.40, 1.0, faint);
    shape_b *= mix(0.40, 1.0, faint);
    // (What a held note draws is there to be seen.)
    if u.sound.living.z > 0.003 {
        shape_a = max(shape_a, figure_lines(within, in_away));
    }
    let lines = min(long.lines * (0.8 + 0.2 * more), vec2<f32>(0.95));
    let clear = 1.0 - 0.85 * exp(-beside * beside);
    shape_a = max(shape_a, lines.x) * clear;
    shape_b = max(shape_b, vec3<f32>(lines.y)) * clear;
    // Pushed far, a pitch turns the hue of the light where it stands.
    let high = 0.5 - 0.5 * cos(turn);
    let pushed = u.sound.grown.y * smoothstep(0.35, 0.9, level);
    let ink_a = hued(u.sound.inks[0].xyz, high, pushed);
    let ink_b = hued(u.sound.inks[1].xyz, high, pushed);
    var through = vec3<f32>(0.0);
    if rip.hole > 0.0 {
        through = below(rip, exact);
    }
    // (Right at the canvas its own light and shade are left as they are.)
    let posted = min(u.sound.cut.z, 1.0);
    let free_ink = smoothstep(0.0, 0.05 * size, away);
    var paper = vec3<f32>(0.0);
    if posted > 0.003 {
        paper = poster(textureSampleLevel(coarse_look, smoothly, small(s), 0.0).xyz, s + ground, away);
    }
    // What is deep down is bent most by the surface, as it is furthest from it; and light it gathers falls on what is under it.
    let looks = plane + free * mote.lens;
    let glassy = tune(K_GLASS_BEND) * size;
    let airy_bend = (1.0 - torn) * (bend - slope * glassy);
    let air_bend = 0.6 * airy_bend;
    let deep_e = beneath(looks + free * (air_bend + (glass.top.leans + 2.0 * glass.deep.leans) * glassy));
    let shown_ = free_ink * min(share, 1.0);
    let ground_ = textureSampleLevel(coarse_look, smoothly, small(looks), 0.0).xyz;
    let gathered = 1.0 + impulses(turn, rounder / size);
    let down = tune(K_FLUID_DEEP) * deep_e / (1.0 + 0.5 * (deep_e.x + deep_e.y + deep_e.z)) * gathered;
    let below_ = glowing(1.3 * deep_e * gathered, ground_);
    let sky = textureSampleLevel(coarse_look, smoothly, small(plane + 0.20 * size * slope), 0.0).xyz + vec3<f32>(0.10, 0.0, 0.0);
    // For the lens: what gives light, each in its ink, and how far from the plane in focus this is: that is where the canvas is and moves
    // out a little with every kick. (The main line and what is right beside it stay sharp.)
    let clear_ = smoothstep(0.0, 0.03 * size, away);
    let a = min(0.5 * hits_light(struck) * tune(K_RING_INK) + 0.4 * lines.x, 1.2);
    let b = min(mote.ink.y + 0.4 * lines.y + 0.35 * lines_.pressed * tilt, 1.5);
    let c = 0.9 * line_.y + 1.1 * lines_.light.y;
    let gives = clear_ * (a * vec4<f32>(max(linear(ink_a), vec3<f32>(0.0)), 1.0) + b * vec4<f32>(max(linear(ink_b), vec3<f32>(0.0)), 1.0) + c * vec4<f32>(max(linear(u.sound.inks[2].xyz), vec3<f32>(0.0)), 1.0));
    // (The hottest of the fluid shines too, but gives itself nothing back: `w` is without it.)
    let hottest = (1.0 - posted) * max(glowing(gathered * energy(looks + free * (air_bend + glass.top.leans * glassy), vec2<f32>(0.0)), ground_) - 0.9, vec3<f32>(0.0)) * (1.0 - light);
    let all_ = gives + vec4<f32>(0.7 * free_ink * min(hottest, vec3<f32>(2.0)), 0.0);
    // (As a lens does it: the further from the plane in focus the wider, and more so before it than behind. Folds stand nearer to it. The plane
    // is seldom moved: `Over::Focus`. What is sharp by itself stays so.)
    let pull = u.sound.over[1].x;
    let sees = tune(K_LENS_FOCUS) + 0.50 * pull;
    let deep = rounder / size - tune(K_LENS_RELIEF) * (0.4 * glass.top.cover + 0.2 * glass.deep.cover);
    let off_ = max(abs(deep - sees) - tune(K_LENS_DEEP) * (1.0 - 0.5 * pull), 0.0) / (0.35 + max(deep, 0.0));
    // (And here and there it is all a little hazy, least where the surface is sharp.)
    let hazy = 0.30 * glass.haze * glass.haze * (1.0 - glass.top.cover);
    let blur = min(1.6 * off_ + hazy, 1.0) * clear_ * (1.0 - bare) * (1.0 - lines_.sharp * (1.0 - 0.6 * pull)) * min(share, 1.0);
    var colour = vec3<f32>(0.0);
    var inked = vec2<f32>(0.0);
    // What red, green and blue each see here: the ground, how much of the two inks, the fluid's energy.
    var grounds: array<vec3<f32>, 3>;
    var inks: array<vec2<f32>, 3>;
    var energies: array<vec3<f32>, 3>;
    for (var i = 0; i < 3; i++) {
        let c = select(i, 1, printed); // (a dot is whole: its colours do not part)
        let part = f32(1 - c) * apart; // red ahead, blue behind
        var lab = textureSampleLevel(coarse_look, smoothly, small(looks + free * ((airy_bend + slope * glassy) * (1.0 + 0.10 * f32(1 - c)) - prism * f32(1 - c) + (1.0 - torn) * (out * part + sideways * f32(1 - c)))), 0.0).xyz;
        let hit = vec2<f32>(struck.bass[c], struck.voice[c]);
        let v = arriving(gone, side, -part * 2.0);
        let ring = (pow(max(v.x, 0.0), sharp) + 0.2 * halo) * (0.65 + 0.7 * tone) * 0.70 + front;
        let reach = max(away - part * 1.6, 0.0) / tall;
        let tongue = u.sound.fire.w * level * rays * exp(-reach * reach * 1.6);
        let crest = (max(waves.z, 0.0) + max(waves.w, 0.0)) * wild;
        // How much of the bass's ink there is here, and of the voice's.
        // (A flat ground stays so: what is soft is faint on it, or it would be milk.)
        // (Light in the air lies under the glass.)
        let calmer = 1.15 * share * (1.0 - 0.65 * u.sound.hit.y) * more;
        let waves_ = calmer * vec2<f32>(tune(K_AIR_RING) * ring + tune(K_AIR_MIDS) * v.y + 0.08 * held_a + tune(K_AIR_CREST) * crest * free,
            tune(K_AIR_VOICE) * v.z + 0.09 * held_b + 0.22 * airy + 0.55 * mote.light);
        // (Light in the air is energy in the fluid: it shows where that is. Only dots and letters are printed with it.)
        let much = 1.15 * share * (vec2<f32>(tune(K_LOOK_SPIRAL_INK) * written[c], 0.0) + tune(K_LOOK_PETAL_INK) * long.inks) + calmer * vec2<f32>(0.0, tune(K_LOOK_TONGUE_INK) * tongue) + dotted * waves_;
        var ink = vec2<f32>(tune(K_COLOUR_INK_BASS), tune(K_COLOUR_INK_VOICE)) * (1.0 - exp(-much));
        // Sorted: brightest where the column begins, as loud as its pitch is.
        ink = mix(ink, clamp(ink * (1.5 - 1.2 * column.x) + vec2<f32>(0.45 * level * (1.0 - column.x) * (1.0 - column.x), 0.0), vec2<f32>(0.0), vec2<f32>(0.85)), column.y);
        ink = 1.0 - (1.0 - ink) * exp(-tune(K_RING_INK) * share * vec2<f32>(0.75, 0.55) * hit);
        ink *= mix(0.65, 1.0, faint);
        if printed {
            // (A dot is there or it is not; hats fill them in.)
            // (Round the canvas stands a halo of them, as wide as the pitch of that direction is loud.)
            let halo_ = tune(K_LOOK_DOT_HALO) * exp(-away / ((0.05 + 0.20 * level) * size)) * (0.35 + 0.65 * level) * share;
            var dots = tune(K_LOOK_DOT_INK) * strong * step(vec2<f32>(0.04 + 0.96 * order), (max(ink - 0.08, vec2<f32>(0.0)) * vec2<f32>(1.4 + 0.8 * u.sound.time.z) + vec2<f32>(max(halo_ - 0.05, 0.0), 0.0)));
            if lettered {
                let all = ink + vec2<f32>(halo_, 0.0) + 1.1 * solid;
                let bright = max(all.x, all.y);
                // (Each beat brings others, more so with hats.)
                let other = (chance(sign_.id + u.sound.stiff.w * 3.0) - 0.5) * (tune(K_LOOK_LETTER_CHANGE) + 0.25 * u.sound.time.z);
                dots = all / max(bright, 0.01) * 0.85 * strong * letter(tune(K_LOOK_LETTER_FILL) * bright - 0.10 + other * smoothstep(0.05, 0.2, bright), sign_.within, sign_.px);
            }
            ink = mix(ink, dots, dotted);
        }
        // What gives light lifts what is dark a little, on a flat ground hardly.
        let glow = tune(K_COLOUR_GLOW) * (much.x + much.y) * (1.0 - light) * (1.0 - 0.8 * u.sound.hit.y);
        lab.x += (glow / (1.0 + 2.0 * glow) + 0.10 * hand.z * (1.0 - light)) * (1.0 - lab.x);
        grounds[i] = vec3<f32>(clamp(lab.x, 0.0, 0.985), lab.yz);
        inks[i] = ink;
        energies[i] = gathered * energy(looks + free * (air_bend + glass.top.leans * (glassy - tune(K_GLASS_PRISM) * size * f32(1 - c))), (1.0 - dotted) * waves_);
        inked = max(inked, ink);
    }
    // (Where they see the same, however far apart they look, the picture is worked out once for all three: what follows is most of its cost.)
    let uneven = max(max(unlike(grounds), unlike(energies)), unlike(array<vec3<f32>, 3>(vec3<f32>(inks[0], 0.0), vec3<f32>(inks[1], 0.0), vec3<f32>(inks[2], 0.0))));
    let whole = max(uneven, max(spread(shape_b), max(spread(lines_.light), spread(line_)))) < 0.001;
    for (var i = select(0, 1, whole); i < select(3, 2, whole); i++) {
        let ink = inks[i];
        var seen = grounds[i];
        let plain = shaded(seen, shade);
        // (Plane by plane, from the deepest up.)
        seen = plasma(seen, down, shown_, tune(K_FLUID_DARK));
        seen = glazed(seen, glass.deep, 0.6 * glass.sharp, below_, sky, lamp, outer, 0.75 * shown_);
        seen = plasma(seen, energies[i], shown_, 0.0);
        seen = glazed(seen, glass.top, glass.sharp, below_, sky, lamp, outer, shown_);
        if posted > 0.003 {
            seen = mix(seen, paper, posted);
        }
        seen = laid(seen, ink_a, ink.x);
        seen = laid(seen, ink_b, ink.y * (1.0 - 0.5 * ink.x));
        // What floats in the liquid lies under what shines on it.
        seen = laid(seen, ink_a, shape_a);
        seen = laid(seen, ink_b, shape_b[i]);
        // The other lines, set in the fluid as the main one is in front of it.
        seen = mix(seen, inked_line(seen, u.sound.inks[2]), 1.0 - exp(-2.0 * lines_.light[i] * clear));
        seen = shaded(seen, shade);
        // (On paper a press shows as a tint.)
        seen = laid(seen, u.sound.inks[0].xyz, light * 0.25 * clamp(hand.z, 0.0, 1.0));
        seen = mix(seen, through, rip.hole);
        seen = mix(seen, plain, 0.9 * bare);
        // The main line. (Before its own colour it is a lighter one, or a darker, or it would drown in it: `inked_line`.)
        let line_ink = vec4<f32>(hued(u.sound.inks[2].xyz, high, 0.7 * pushed), u.sound.inks[2].w);
        seen = mix(seen, inked_line(seen, line_ink), 1.0 - exp(-2.4 * line_[i]));
        let shown = srgb(seen);
        if whole {
            colour = shown;
        } else {
            colour[i] = shown[i];
        }
    }
    let view = i32(u.sound.figure.w); // (`stage::VIEWS`)
    if view > 0 {
        return Seen(viewed(view, vec4<f32>(textureSampleLevel(coarse_deep, smoothly, small(s), 0.0).xy, sheet_.xy), vec4<f32>(w.xyz, airy), waves.xy / (0.02 * size), s + bend - exact, vec3<f32>(inked, max(max(line_.y, 0.6 * hits_light(struck)), max(shape_a, shape_b.y)))), vec4<f32>(0.0), 0.0);
    }
    return Seen(colour, all_, blur);
}

// A line's ink as it is seen before `seen`.
fn inked_line(seen: vec3<f32>, ink: vec4<f32>) -> vec3<f32> {
    let above = clamp(seen.x + 0.24 - ink.x, 0.0, max(0.94 - ink.x, 0.0)) * (1.0 - ink.w);
    let below = clamp(ink.x - (seen.x - 0.24), 0.0, 0.30) * ink.w;
    return vec3<f32>(ink.x + above - below, ink.yz * (1.0 - 1.9 * above));
}

// How unlike its three colours are.
fn spread(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

// How unlike green what red and blue see is, at most.
fn unlike(v: array<vec3<f32>, 3>) -> f32 {
    let off = max(abs(v[0] - v[1]), abs(v[2] - v[1]));
    return max(off.x, max(off.y, off.z));
}

fn hits_light(h: Hits) -> f32 {
    return h.bass.y + h.voice.y;
}

// One of the things the picture is made of, by itself, for who works on it.
fn viewed(view: i32, glass: vec4<f32>, light: vec4<f32>, waves: vec2<f32>, moved: vec2<f32>, ink: vec3<f32>) -> vec3<f32> {
    if view == 1 {
        return vec3<f32>(0.5 + 0.5 * glass.xy / (1.0 + abs(glass.xy)), min(glass.z + glass.w, 1.0));
    }
    if view == 2 {
        return 1.0 - exp(-vec3<f32>(light.x, light.y, light.z + 0.5 * light.w));
    }
    if view == 3 {
        return vec3<f32>(0.5 + 0.5 * waves / (1.0 + abs(waves)), 0.5);
    }
    if view == 4 {
        let far = length(moved) / (0.06 * u.sound.middle.z);
        return clamp(vec3<f32>(far, far - 0.35, far - 0.7) * vec3<f32>(1.0, 1.5, 3.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return clamp(ink, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Even noise without clumps, 0..1, another for each colour.
fn grain(place: vec2<f32>) -> vec3<f32> {
    let at = floor(place);
    return fract(52.9829189 * fract(vec3<f32>(dot(at, vec2<f32>(0.06711056, 0.00583715)), dot(at + 5.588238 * 7.0, vec2<f32>(0.06711056, 0.00583715)), dot(at + 5.588238 * 13.0, vec2<f32>(0.06711056, 0.00583715)))));
}
