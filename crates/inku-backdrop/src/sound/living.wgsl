// What lives in the background when its own sound is heard (living.rs). The glass takes the shape of
// the figures, shafts are light in the air: soft, in the small picture. Motes and cells are sharp shapes
// in one ink that float in the liquid: they are looked up where the picture is (`sounding`), so all that moves it moves them.

// Figures: what sand draws on a plate that sounds (Chladni), another for each pitch of the bass. The
// sand gathers where the plate is still, and it swells between.
fn plate(p: vec2<f32>, waves: vec2<f32>) -> f32 {
    let a = p * waves.x * 3.14159265;
    let b = p * waves.y * 3.14159265;
    return cos(a.x) * cos(b.y) - cos(b.x) * cos(a.y);
}

fn figures(s: vec2<f32>, away: f32) -> Sheet {
    let size = u.sound.middle.z;
    let much = u.sound.living.z;
    let slow = u.sound.time.x;
    var p = tune(K_LOOK_FIGURE_SIZE) * (s - u.sound.middle.xy) / size;
    p += 0.018 * vec2<f32>(sin(p.y * 5.0 + slow * 0.5), sin(p.x * 4.0 - slow * 0.4)); // (it is a liquid plate)
    let f = mix(plate(p, u.sound.plate.zw), plate(p, u.sound.plate.xy), u.sound.storm.w);
    let sand = exp(-f * f * 26.0);
    let fades = much * exp(-away / (0.45 * size)) * smoothstep(0.0, 0.05 * size, away);
    return Sheet(size * 0.024 * fades * (1.0 - exp(-f * f * 2.0)), 1.3 * fades * sand, 0.5 * fades * sand);
}

// The figure itself, as sharp as the screen: the sand's line, finer ones at even heights beside it as on a map, and
// what swells one way tinted against what swells the other, so that another note is plainly another picture.
fn figure_at(s: vec2<f32>) -> f32 {
    let slow = u.sound.time.x;
    var p = tune(K_LOOK_FIGURE_SIZE) * (s - u.sound.middle.xy) / u.sound.middle.z;
    p += 0.018 * vec2<f32>(sin(p.y * 5.0 + slow * 0.5), sin(p.x * 4.0 - slow * 0.4));
    return mix(plate(p, u.sound.plate.zw), plate(p, u.sound.plate.xy), u.sound.storm.w);
}

fn figure_lines(s: vec2<f32>, away: f32) -> f32 {
    let size = u.sound.middle.z;
    let f = figure_at(s);
    let slope = max(length(vec2<f32>(figure_at(s + vec2<f32>(1.0, 0.0)), figure_at(s + vec2<f32>(0.0, 1.0))) - f), 0.03 / size);
    let fresh = u.sound.grown.z;
    let fine_ = clamp(size / 1500.0, 0.75, 1.6);
    var ink = 0.85 * stroke(f / slope, (0.8 + 0.7 * u.sound.hit.x + 1.4 * fresh) * fine_ * tune(K_LOOK_FIGURE_THICK));
    for (var k = 1; k < 4; k++) {
        ink = max(ink, tune(K_LOOK_FIGURE_LINES) * (1.0 - 0.2143 * f32(k)) * stroke((abs(f) - 0.34 * f32(k)) / slope, 0.45 * fine_));
    }
    ink = max(ink, (0.13 + 0.10 * fresh) * clamp(f / slope / u.c.x + 0.5, 0.0, 1.0) * smoothstep(-0.2, 1.4, f));
    let far = away / (0.42 * size);
    return min(ink * (0.55 + 0.45 * u.sound.living.z) * (1.0 + 0.4 * u.sound.grown.x), 0.95) * smoothstep(0.0, 0.25, u.sound.living.z) * mix(0.25, 1.0, exp(-far * far)) * smoothstep(0.0, 0.03 * size, away);
}

// Cells (life.rs): each a square that grows and shrinks, on a grid that stands still. `px`: how wide a pixel is.
fn cell(at: vec2<i32>) -> f32 {
    let i = ((at.y + 96) % 48) * 48 + (at.x + 96) % 48;
    return unpack4x8unorm(u.sound.cells[i / 16][(i / 4) % 4])[i % 4];
}

fn cells(s: vec2<f32>, px: f32) -> f32 {
    let one = u.sound.stiff.z;
    let q = (s - u.sound.middle.xy) / one;
    let here = floor(q);
    if max(abs(here.x + 0.5), abs(here.y + 0.5)) > 24.0 {
        return 0.0; // (there is one square of them, not one after another)
    }
    // (Whole ones only: none is cut off by the canvas or the main line.)
    let clear = canvas_distance(u.sound.middle.xy + (here + 0.5) * one) > 0.085 * u.sound.middle.z;
    // (Each dances to its own pitch, low ones below: small while that is still, large when it sounds; a kick swells all.)
    let row = clamp(0.5 - (here.y + 0.5) / 28.0, 0.0, 0.99) * 48.0;
    let step_ = u32(row);
    let sounds = smoothstep(0.02, 0.5, u.sound.fine[step_ / 4u][step_ % 4u]);
    let half = (0.20 + 0.20 * sounds + 0.07 * u.sound.hit.x) * one * cell(vec2<i32>(here) + 24) * u.sound.living.w;
    let v = abs(q - here - 0.5) * one;
    return select(0.0, clamp((half - max(v.x, v.y)) / px + 0.5, 0.0, 1.0) * smoothstep(0.0, px, half), clear);
}

// Motes: a drop for each single note, that comes off the canvas, rises and shrinks to nothing. The liquid
// stands up round it and is lit by it, more behind it than ahead.
struct Mote {
    ink: vec3<f32>,  // how much of it red, green and blue see
    light: f32,      // what it gives off
    lens: vec2<f32>, // how far aside what is behind is seen (px)
};

// `part`: how far red is from green here, and green from blue (px).
fn motes(s: vec2<f32>, px: f32, part: vec2<f32>) -> Mote {
    let size = u.sound.middle.z;
    let half = max(u.d.zw * u.c.z, vec2<f32>(1.0));
    let slow = u.sound.time.x;
    var out = Mote(vec3<f32>(0.0), 0.0, vec2<f32>(0.0));
    if u.sound.living.y < 0.003 {
        return out;
    }
    for (var i = 0; i < 8; i++) {
        let m = u.sound.motes[i]; // direction (radians), how far off the canvas (of the size), how strong, its pitch
        if m.z < 0.004 {
            continue;
        }
        let way = vec2<f32>(sin(m.x), cos(m.x));
        let border = way / max(abs(way.x) / half.x, abs(way.y) / half.y);
        let sway = size * vec2<f32>(0.012 * sin(slow * 0.9 + f32(i) * 1.7 + m.y * 20.0), -0.35 * m.y);
        let v = s - u.sound.middle.xy - border - way * (0.06 + m.y) * size - sway;
        let wide = mix(0.0085, 0.0045, m.w) * tune(K_LOOK_MOTE_SIZE) * size * smoothstep(0.0, 0.6, m.z);
        let there = smoothstep(0.0, px, wide) * min(u.sound.living.y, 1.0);
        let far = length(v);
        if wide <= 0.0 || far > 14.0 * wide {
            continue;
        }
        // (Thinner in its middle, where one looks through it.)
        let x = min(far / wide, 1.0);
        let body = 0.62 + 0.38 * x * x;
        // (Its colours part at its rim, never into drops of their own.)
        let rim = part * held(length(part), 0.4 * wide);
        let d = vec3<f32>(length(v + rim), far, length(v - rim));
        out.ink = max(out.ink, body * there * clamp((wide - d) / px + 0.5, vec3<f32>(0.0), vec3<f32>(1.0)));
        let rises = normalize(0.2 * way + vec2<f32>(0.0, -0.35));
        let back = max(-dot(v, rises), 0.0);
        let y = length(v + 0.55 * back * rises) / wide;
        out.light += there * m.z * exp(-0.55 * max(y - 1.0, 0.0)) * smoothstep(14.0, 9.0, far / wide);
        let r = far / (2.2 * wide);
        out.lens -= there * v * 0.9 * exp(-r * r);
    }
    return out;
}

// How much of the bass's ink the cells are, and the motes of the voice's.
fn cell_ink(s: vec2<f32>) -> f32 {
    if u.sound.living.w < 0.003 {
        return 0.0;
    }
    return tune(K_LOOK_CELL_INK) * cells(s, u.c.x);
}

fn mote_ink(ink: vec3<f32>) -> vec3<f32> {
    return min((0.80 + 0.3 * u.sound.grown.x) * ink, vec3<f32>(0.95));
}

// Shafts: light falls past the canvas from above, in beams that drift, and the canvas throws its
// shadow into them: it hangs in that light.
fn shafts(s: vec2<f32>, away: f32) -> f32 {
    let size = u.sound.middle.z;
    let slow = u.sound.storm.z;
    let lamp = u.sound.middle.xy + size * vec2<f32>(-0.42 + 0.10 * sin(slow), -0.72);
    let to = lamp - s;
    let far = length(to);
    let way = to / max(far, 1.0);
    let turn = atan2(-way.x, -way.y);
    // (Whole multiples of the clock, which goes round.)
    let beams = 0.5 + 0.22 * sin(turn * 13.0 + slow) + 0.17 * sin(turn * 23.0 - 2.0 * slow + 1.0) + 0.11 * sin(turn * 41.0 + 3.0 * slow + 2.0);
    // Is the canvas between here and the lamp? The nearer the light passes it the darker, softer further off.
    var open = 1.0;
    var t = 0.02 * size;
    for (var i = 0; i < 9; i++) {
        let d = canvas_distance(s + way * t);
        open = min(open, 0.5 + 0.5 * d / (0.10 * t + 0.012 * size));
        t += clamp(d, 0.03 * size, 0.16 * size);
        if open <= 0.0 || t > far {
            break;
        }
    }
    let falls = exp(-far / (tune(K_LOOK_SHAFT_FAR) * size));
    return 2.2 * u.sound.living.x * smoothstep(tune(K_LOOK_SHAFT_BEAMS), 0.95, beams) * falls * smoothstep(0.0, 1.0, clamp(open, 0.0, 1.0)) * smoothstep(0.0, 0.03 * size, away);
}

// The light in the air of all that is not glass.
fn air(s: vec2<f32>, away: f32) -> f32 {
    var light = 0.0;
    if u.sound.living.x > 0.003 {
        light += shafts(s, away);
    }
    return light;
}

// The storm: all of it is drawn into a whirl round the canvas, in arms that go round. Where to look
// for what shows here, and how much light the arm has here. (The nearer the canvas, the less it can
// move: nothing of the canvas's own shadow is dragged off.)
struct Whirl {
    s: vec2<f32>,
    light: f32,
};

fn whirl(s: vec2<f32>) -> Whirl {
    let much = u.sound.storm.x;
    if much < 0.002 {
        return Whirl(s, 0.0);
    }
    let size = u.sound.middle.z;
    let on = s - u.sound.middle.xy;
    let away = max(canvas_distance(s), 0.0);
    let far = away / size;
    let turn = atan2(on.x, on.y);
    let arm = sin(round(tune(K_STORM_ARMS)) * (turn - u.sound.storm.y) + 6.0 * log(far + 0.07));
    let r = max(length(on), 1.0);
    let room = 0.85 * away + 1.0;
    let angle = much * (tune(K_STORM_TURN) * exp(-far / tune(K_STORM_REACH)) + 0.06 * arm);
    let push = room * (1.0 - exp(-abs(angle) * r / room)) * sign(angle);
    let out = on / r;
    let pulled = min(0.022 * much * size, 0.4 * away) * arm;
    let crest = max(arm, 0.0);
    return Whirl(s + vec2<f32>(-out.y, out.x) * push + out * pulled, much * crest * crest * smoothstep(0.01, 0.10, far) * exp(-far / 0.32));
}
