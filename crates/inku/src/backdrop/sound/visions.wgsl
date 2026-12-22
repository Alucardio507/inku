// The big effects that come and go (visions.rs). Each gives light, which colour it has (0 = the
// bass's .. 1 = the voice's) and how it bends the picture (px); those that are off cost nothing.
struct Vision {
    light: f32,
    hue: f32,
    bend: vec2<f32>,
};

fn hash2(p: vec2<f32>) -> vec2<f32> {
    let q = vec2<f32>(dot(p, vec2<f32>(127.1, 311.7)), dot(p, vec2<f32>(269.5, 183.3)));
    return fract(sin(q) * 43758.547);
}

fn hash1(x: f32) -> f32 {
    return fract(sin(x * 91.345 + 3.7) * 47453.545);
}

// A line `wide` px wide with a glow around it, at `d` px from it.
fn neon(d: f32, wide: f32) -> f32 {
    let x = d / wide;
    return exp(-x * x) + 0.14 * exp(-abs(x) * 0.3);
}

// A Julia set turned inside out, so that it grows round the canvas instead of under it. What is
// drawn is every circle's image under it: by how much the map stretches there, a line stays as
// thin however deep it is.
fn fractal(on: vec2<f32>, turn_: f32) -> vec2<f32> {
    let size = u.sound.middle.z;
    let r0 = 0.62 * min(u.d.z, u.d.w) * u.c.z + 0.04 * size;
    let v = on / r0;
    let far = max(dot(v, v), 0.05);
    let ca = cos(turn_ * 0.5);
    let sa = sin(turn_ * 0.5);
    var z = 1.45 * vec2<f32>(v.x * ca - v.y * sa, v.x * sa + v.y * ca) / far;
    var stretch = 1.45 / far / r0;
    // The harmony and the bass choose which Julia set.
    let a = turn_ + 1.5 * u.sound.tone.x;
    let c = (0.745 + 0.05 * u.sound.push.x) * vec2<f32>(cos(a), sin(a));
    var light = 0.0;
    var hue = 0.0;
    let deep = 5.0 + 9.0 * u.sound.tone.z;
    let wide = 0.0013 * size;
    for (var i = 0; i < 14; i++) {
        let there = clamp(deep - f32(i), 0.0, 1.0);
        let size2 = dot(z, z);
        if there <= 0.0 || size2 > 60.0 {
            break;
        }
        stretch *= 2.0 * max(sqrt(size2), 0.02);
        z = vec2<f32>(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        // Each generation answers to a pitch range of its own.
        let band = u.sound.bands[(i / 4) % 4][i % 4];
        let d = (length(z) - 0.55 - 0.25 * band) / stretch;
        let l = neon(d, wide) * there * (0.25 + 0.95 * band) * pow(0.93, f32(i));
        light += l;
        hue += l * f32(i % 5) * 0.25;
    }
    return vec2<f32>(light / (1.0 + 0.35 * light), hue / max(light, 1e-3));
}

// Spheres of liquid glass circling the canvas: what is behind them stands on its head in them.
fn orbs(screen: vec2<f32>) -> Vision {
    let size = u.sound.middle.z;
    let slow = u.sound.slow.y;
    var out = Vision(0.0, 0.0, vec2<f32>(0.0));
    let half = u.d.zw * u.c.z;
    for (var i = 0; i < 5; i++) {
        let k = f32(i);
        let band = u.sound.bands[0][i % 4];
        let a = k * 1.2566 + slow * (0.3 + 0.1 * f32(i % 2)) * select(1.0, -1.0, i == 3);
        let far = half + size * (0.09 + 0.05 * sin(slow * 0.5 + k * 1.7));
        let at_ = u.sound.middle.xy + vec2<f32>(sin(a), cos(a)) * far * 1.15;
        let radius = size * (0.025 + 0.05 * band + 0.012 * f32(i % 3)) * sqrt(u.sound.visions[0].y);
        let v = (screen - at_) / max(radius, 1.0);
        let r = length(v);
        if r < 1.25 {
            let inside = smoothstep(1.02, 0.97, r);
            out.bend -= v * radius * inside * (1.5 * r * r + 0.35);
            // Its rim, and the lamp's reflection.
            let rim = exp(-pow((r - 0.93) * 11.0, 2.0));
            let shine = exp(-dot(v - vec2<f32>(-0.42, -0.45), v - vec2<f32>(-0.42, -0.45)) * 26.0);
            out.light += 0.55 * rim * (0.55 - 0.45 * v.y) + 0.8 * shine + 0.10 * inside;
            out.hue += k * 0.25 * inside;
        }
    }
    return out;
}

// The pitch ranges as columns standing on the canvas, in segments, as on a mixing desk.
fn pillars(away: f32, turn: f32) -> vec2<f32> {
    let size = u.sound.middle.z;
    let many = 72.0;
    let x = turn / 6.2831853 * many;
    let a = (floor(x) + 0.5) / many * 6.2831853;
    let loud = min(towards(vec2<f32>(sin(a), cos(a)) * 0.2 * size), 1.2);
    let step_ = 0.0085 * size;
    let start = away - 0.012 * size;
    let i = floor(start / step_);
    let across = abs(fract(x) - 0.5) * 2.0;
    let along = abs(fract(start / step_) - 0.5) * 2.0;
    let block = smoothstep(0.78, 0.6, across) * smoothstep(0.8, 0.55, along) * step(0.0, start);
    let top = loud * loud * 17.0;
    let on = smoothstep(0.0, 0.6, top - i);
    let cap = exp(-pow(i + 0.5 - top, 2.0) * 1.2) * smoothstep(0.05, 0.2, loud);
    return vec2<f32>(block * (0.5 * on + 0.7 * cap), clamp(i / 15.0, 0.0, 1.0));
}

// A cut gem: straight facets round the canvas, each bending the picture its own way.
fn prism(away: f32, turn: f32) -> Vision {
    let size = u.sound.middle.z;
    let slow = u.sound.slow.y;
    let a = turn * 9.0 / 6.2831853 + 0.25 * sin(slow * 0.3);
    let b = away / (0.13 * size) + 0.5 * abs(fract(a) - 0.5);
    let cell = vec2<f32>(floor(a + 9.0) % 9.0, floor(b));
    let h = hash2(cell + 0.5);
    let f = vec2<f32>(fract(a) - 0.5, fract(b) - 0.5);
    let edge = min(0.5 - abs(f.x), 0.5 - abs(f.y));
    let near = exp(-away / (0.4 * size));
    // A facet flashes as its note sounds and the lamp passes.
    let lit = note(i32(h.x * 12.0)) * (0.4 + 0.6 * sin(slow + h.y * 6.28));
    let line = exp(-pow(edge * 34.0, 2.0));
    return Vision((0.4 * line + 0.42 * max(lit, 0.0)) * near, h.x, (h - 0.5) * 0.085 * size * near);
}

// A honeycomb: a cell for each pitch range, over and over, pushed up as it sounds.
fn hexes(screen: vec2<f32>, away: f32) -> Vision {
    let size = u.sound.middle.z;
    let p = (screen - u.sound.middle.xy) / (0.042 * size);
    let s = vec2<f32>(1.0, 1.7320508);
    let i = round(p / s);
    let j = round(p / s - 0.5);
    let a = p - i * s;
    let b = p - (j + 0.5) * s;
    let first = dot(a, a) < dot(b, b);
    let v = select(b, a, first);
    let id = select(j + 37.0, i, first);
    let q = abs(v);
    let edge = 0.5 - max(q.x, dot(q, s * 0.5));
    let r = hash2(id);
    let band = i32(r.x * 15.99);
    let loud = u.sound.bands[band / 4][band % 4];
    let near = exp(-away / (0.35 * size));
    let line = exp(-pow(edge * 22.0, 2.0));
    let up = loud * loud * smoothstep(0.0, 0.25, edge);
    return Vision((line * (0.10 + 0.5 * loud) + 0.42 * up) * near, r.x, v * loud * 0.035 * size * near);
}

// Ribbons of silk: one wave folded into the next.
fn silk(screen: vec2<f32>) -> vec2<f32> {
    let slow = u.sound.slow.y;
    var q = (screen - u.sound.middle.xy) / u.sound.middle.z * 3.2;
    for (var i = 1; i < 6; i++) {
        let k = f32(i);
        q += vec2<f32>(sin(q.y * 1.3 + slow * 0.5 + k * 1.9), cos(q.x * 1.2 - slow * 0.4 + k * 2.3)) * (0.75 / sqrt(k)) * (0.7 + 0.5 * u.sound.bands[1][i % 4]);
    }
    let w = sin(q.x + q.y * 0.6);
    let fold = 1.0 / (1.0 + 26.0 * w * w);
    return vec2<f32>(fold * (0.55 + 0.45 * sin(q.y * 1.4)), 0.5 + 0.5 * sin(q.x * 0.7));
}

// The glass shatters: each splinter shows the picture from somewhere else, and they drift apart.
fn shards(on: vec2<f32>, away: f32) -> Vision {
    let size = u.sound.middle.z;
    let k = u.sound.visions[1].z;
    let seed = u.sound.visions[2].z;
    let p = on / (0.105 * size) * (0.82 + 0.18 * k) + hash1(seed) * 40.0;
    let cell = floor(p);
    var near = vec2<f32>(9.0);
    var which = vec2<f32>(0.0);
    for (var y = -1; y < 2; y++) {
        for (var x = -1; x < 2; x++) {
            let c = cell + vec2<f32>(f32(x), f32(y));
            let v = c + hash2(c + seed) - p;
            let d = dot(v, v);
            if d < near.x {
                near = vec2<f32>(d, near.x);
                which = c;
            } else {
                near.y = min(near.y, d);
            }
        }
    }
    let h = hash2(which + seed + 0.5) - 0.5;
    let crack = sqrt(near.y) - sqrt(near.x);
    let reach = exp(-away / (0.45 * size));
    let line = exp(-pow(crack * 24.0, 2.0));
    return Vision((0.85 * line + 0.35 * max(h.x + h.y, 0.0)) * k * reach, h.x + 0.5, h * 0.2 * size * k * reach);
}

// Lightning from the canvas's border.
fn arcs(away: f32, turn: f32) -> f32 {
    let size = u.sound.middle.z;
    let seed = u.sound.visions[2].w;
    var light = 0.0;
    for (var i = 0; i < 4; i++) {
        let s = hash1(seed + f32(i) * 7.3);
        let x = away / (0.05 * size) + s * 50.0;
        // (A crooked path: straight pieces between places thrown at random, twice over.)
        let jag = mix(hash1(floor(x)), hash1(floor(x) + 1.0), fract(x)) - 0.5;
        let y = x * 3.7;
        let fine = mix(hash1(floor(y)), hash1(floor(y) + 1.0), fract(y)) - 0.5;
        var off = turn - (s * 6.2831853 - 3.1415927) - 0.42 * jag - 0.11 * fine;
        off -= 6.2831853 * round(off / 6.2831853);
        let d = off * (away + 0.2 * size);
        let long = size * (0.12 + 0.3 * hash1(seed + f32(i) * 3.1));
        light += neon(d, 0.0016 * size) * smoothstep(long, 0.5 * long, away);
    }
    return min(light, 1.5) * u.sound.visions[1].w;
}

// Streaks at warp speed, straight away from the canvas or into it.
fn streaks(away: f32, turn: f32) -> f32 {
    let size = u.sound.middle.z;
    let gone = u.sound.visions[3].y;
    var light = 0.0;
    for (var i = 0; i < 2; i++) {
        let many = select(130.0, 74.0, i == 1);
        let x = turn / 6.2831853 * many;
        let lane = (floor(x) + many) % many;
        let h = hash2(vec2<f32>(lane, f32(i) * 9.0));
        let along = log2(1.0 + away / (0.05 * size)) * 0.55 - gone * (0.7 + 0.6 * h.x) + h.y;
        let f = fract(along);
        let dash = smoothstep(0.0, 0.06, f) * smoothstep(0.55, 0.1, f);
        let across = (fract(x) - 0.5) * 2.0;
        light += dash * exp(-across * across * 5.0) * step(0.45, hash1(lane + f32(i) * 131.0));
    }
    return light * smoothstep(0.0, 0.12 * size, away) * u.sound.visions[2].x;
}

// Blocks out of place, as in a picture that came through broken.
fn glitch(screen: vec2<f32>) -> vec2<f32> {
    let size = u.sound.middle.z;
    let seed = u.sound.visions[3].x;
    let row = floor(screen.y / size * 22.0 + 3.0 * hash1(seed));
    let h = hash2(vec2<f32>(row, seed));
    let block = hash2(vec2<f32>(floor(screen.x / size * (3.0 + 7.0 * h.y)), row + seed));
    let out_ = step(0.55, h.x) * step(0.4, block.x);
    return vec2<f32>((block.y - 0.5) * 0.24 * size * out_, 0.0) * u.sound.visions[2].y;
}

// All that is on now, together.
fn visions(screen: vec2<f32>, on: vec2<f32>, away: f32, turn: f32) -> Vision {
    let a = u.sound.visions[0];
    let b = u.sound.visions[1];
    let c = u.sound.visions[2];
    var all = Vision(0.0, 0.0, vec2<f32>(0.0));
    var hues = 1e-3;
    if c.y > 0.004 {
        all.bend += glitch(screen);
    }
    if b.z > 0.004 {
        let v = shards(on, away);
        all.bend += v.bend;
        all.light += v.light;
        all.hue += v.hue * v.light;
        hues += v.light;
    }
    // (What lies further back is seen through the splinters and blocks.)
    let seen = on + all.bend * 0.6;
    if a.y > 0.004 {
        let v = orbs(screen);
        all.bend += v.bend;
        all.light += v.light * a.y;
        all.hue += v.hue * v.light * a.y;
        hues += v.light * a.y;
    }
    if a.w > 0.004 {
        let v = prism(away, turn);
        all.bend += v.bend * a.w;
        all.light += v.light * a.w;
        all.hue += v.hue * v.light * a.w;
        hues += v.light * a.w;
    }
    if b.x > 0.004 {
        let v = hexes(screen + all.bend * 0.3, away);
        all.bend += v.bend * b.x;
        all.light += v.light * b.x;
        all.hue += v.hue * v.light * b.x;
        hues += v.light * b.x;
    }
    if a.x > 0.004 {
        let v = fractal(seen, u.sound.visions[3].z);
        let l = v.x * a.x * exp(-away / (0.55 * u.sound.middle.z));
        all.light += 0.95 * l;
        all.hue += v.y * l;
        hues += l;
    }
    if a.z > 0.004 {
        let v = pillars(away, turn);
        all.light += v.x * a.z;
        all.hue += v.y * v.x * a.z;
        hues += v.x * a.z;
    }
    if b.y > 0.004 {
        let v = silk(seen + u.sound.middle.xy);
        all.light += 0.5 * v.x * b.y;
        all.hue += v.y * v.x * b.y;
        hues += v.x * b.y;
    }
    if b.w > 0.004 {
        let l = arcs(away, turn);
        all.light += 1.3 * l;
        all.hue += l;
        hues += l;
    }
    if c.x > 0.004 {
        let l = streaks(away, turn);
        all.light += 0.8 * l;
        hues += l;
    }
    all.hue /= hues;
    return all;
}
