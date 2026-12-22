// What lives in the background when its own sound is heard (living.rs). The glass takes the shape of
// the figures, shafts are light in the air: soft, in the small picture. Motes and cells are sharp shapes
// in one ink, drawn over it all (`crisp`).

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
    var p = 1.7 * (s - u.sound.middle.xy) / size;
    p += 0.018 * vec2<f32>(sin(p.y * 5.0 + slow * 0.5), sin(p.x * 4.0 - slow * 0.4)); // (it is a liquid plate)
    let f = mix(plate(p, u.sound.plate.zw), plate(p, u.sound.plate.xy), u.sound.storm.w);
    let sand = exp(-f * f * 26.0);
    let fades = much * exp(-away / (0.30 * size)) * smoothstep(0.0, 0.05 * size, away);
    return Sheet(size * 0.012 * fades * (1.0 - exp(-f * f * 2.0)), 2.2 * fades * sand, 0.5 * fades * sand);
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

// Motes: a dot for each single note, that comes off the canvas, rises and shrinks to nothing.
fn motes(s: vec2<f32>, px: f32) -> f32 {
    let size = u.sound.middle.z;
    let half = max(u.d.zw * u.c.z, vec2<f32>(1.0));
    let slow = u.sound.time.x;
    var out = 0.0;
    for (var i = 0; i < 8; i++) {
        let m = u.sound.motes[i]; // direction (radians), how far off the canvas (of the size), how strong, its pitch
        if m.z < 0.004 {
            continue;
        }
        let way = vec2<f32>(sin(m.x), cos(m.x));
        let border = way / max(abs(way.x) / half.x, abs(way.y) / half.y);
        let sway = size * vec2<f32>(0.012 * sin(slow * 0.9 + f32(i) * 1.7 + m.y * 20.0), -0.35 * m.y);
        let v = s - u.sound.middle.xy - border - way * (0.06 + m.y) * size - sway;
        let wide = mix(0.0085, 0.0045, m.w) * size * smoothstep(0.0, 0.6, m.z);
        out = max(out, clamp((wide - length(v)) / px + 0.5, 0.0, 1.0) * smoothstep(0.0, px, wide));
    }
    return out * u.sound.living.y;
}

// What is sharp: how much of the bass's ink there is, and of the voice's.
fn crisp(s: vec2<f32>) -> vec2<f32> {
    let px = u.c.x;
    var out = vec2<f32>(0.0);
    if u.sound.living.w > 0.003 {
        out.x = 0.80 * cells(s, px);
    }
    if u.sound.living.y > 0.003 {
        out.y = 0.90 * motes(s, px);
    }
    return out;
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
    let falls = exp(-far / (0.75 * size));
    return 2.2 * u.sound.living.x * smoothstep(0.35, 0.95, beams) * falls * smoothstep(0.0, 1.0, clamp(open, 0.0, 1.0)) * smoothstep(0.0, 0.03 * size, away);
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
    let arm = sin(3.0 * turn + 6.0 * log(far + 0.07) - 3.0 * u.sound.storm.y);
    let r = max(length(on), 1.0);
    let room = 0.85 * away + 1.0;
    let angle = much * (0.80 * exp(-far / 0.22) + 0.06 * arm);
    let push = room * (1.0 - exp(-abs(angle) * r / room)) * sign(angle);
    let out = on / r;
    let pulled = min(0.022 * much * size, 0.4 * away) * arm;
    let crest = max(arm, 0.0);
    return Whirl(s + vec2<f32>(-out.y, out.x) * push + out * pulled, much * crest * crest * smoothstep(0.01, 0.10, far) * exp(-far / 0.32));
}
