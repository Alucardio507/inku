// What is done to the background as if it were a print (print.rs): its light in dots, columns sorted, columns that
// fall, letters in place of its light, and now and then a rip in it. The squares lie on the drawing: they move, turn and zoom with it, and
// as it is zoomed each parts into four, or four become one, so they stay about as large on screen.

struct Square {
    at: vec2<f32>,   // its middle (world px)
    id: vec2<f32>,   // which one, from the canvas's corner
    wide: f32,       // (px)
};

fn chance(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(0.1031, 0.1030) + 0.137);
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

fn bayer(p: vec2<f32>) -> f32 {
    let c = vec2<u32>(vec2<i32>(p) + 1048576);
    let x = c.x ^ c.y;
    let y = c.y;
    let v = ((x & 1u) << 5u) | ((y & 1u) << 4u) | ((x & 2u) << 2u) | ((y & 2u) << 1u) | ((x & 4u) >> 1u) | ((y & 4u) >> 2u);
    return (f32(v) + 0.5) / 64.0;
}

// When a dot is printed, 0..1: by Bayer's order, or as `kind` says in round dots, in lines, as grain.
// (4 = no dots: the picture itself is strewn about in that order, a blur.)
fn dot_order(p: vec2<f32>) -> f32 {
    let kind = i32(u.sound.print_.x);
    if kind == 1 {
        let q = cos((p.x + p.y) * 0.78539816) * cos((p.x - p.y) * 0.78539816);
        return clamp(0.5 - 0.44 * q + 0.05 * (bayer(p) - 0.5), 0.01, 0.99);
    }
    if kind == 2 {
        let y = p.y - 4.0 * floor(p.y / 4.0);
        return (vec4<f32>(0.0, 2.0, 1.0, 3.0)[i32(y)] + bayer(p)) * 0.25;
    }
    if kind == 3 {
        return fract(52.9829189 * fract(dot(p + 4096.0, vec2<f32>(0.06711056, 0.00583715))));
    }
    return bayer(p);
}

// The square a place is in, of those that are about `about` px wide on screen.
fn square_at(s: vec2<f32>, about: f32) -> Square {
    let on = s / u.c.z + u.d.xy; // (canvas px)
    // (All of one size: two together look like dirt.)
    let wide = exp2(floor(log2(about / u.c.z) + 0.5));
    let id = floor(on / wide);
    return Square(((id + 0.5) * wide - u.d.xy) * u.c.z, id, wide * u.c.z);
}

// The letter a place is in: a box of 6 x 8, about `about` px wide on screen; `within`: where in it, 0..1.
struct Letter {
    at: vec2<f32>,
    id: vec2<f32>,
    within: vec2<f32>,
};

fn letter_at(s: vec2<f32>, about: f32) -> Letter {
    let on = s / u.c.z + u.d.xy;
    let wide = exp2(0.5 * floor(2.0 * log2(about / u.c.z) + 0.5));
    let q = on / (wide * vec2<f32>(1.0, 8.0 / 6.0));
    let id = floor(q);
    return Letter(((id + 0.5) * wide * vec2<f32>(1.0, 8.0 / 6.0) - u.d.xy) * u.c.z, id, q - id);
}

// Is there ink in the letter for a brightness 0..1 (`font`: ten, from none to dense)?
fn letter(bright: f32, within: vec2<f32>) -> f32 {
    let which = u32(clamp(bright * 10.0, 0.0, 9.0));
    var ink = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let v = vec2<f32>(f32(i & 1u), f32(i >> 1u)) * 0.5 - 0.25;
        let g = vec2<u32>(clamp(within * vec2<f32>(6.0, 8.0) + v, vec2<f32>(0.0), vec2<f32>(5.0, 7.0)));
        let word = which * 2u + g.y / 4u;
        ink += 0.25 * f32((u.sound.font[word / 4u][word % 4u] >> ((g.y % 4u) * 8u + g.x)) & 1u);
    }
    return ink;
}

// Sorted columns: from where one begins its light runs down it, brightest first. Where to look instead, how far down
// the column that is (0..1), 1 = it is sorted here.
fn sorted(s: vec2<f32>, q: Square) -> vec4<f32> {
    let size = u.sound.middle.z;
    let x = q.id.x;
    let long = size * (0.10 + 0.16 * chance(vec2<f32>(floor(x / 10.0), 3.0)));
    // (Neighbours begin at nearly the same height: a torn edge, not noise.)
    let from_ = size * (0.10 * sin(x * 0.055 + 1.0) + 0.05 * sin(x * 0.19) + 0.035 * chance(vec2<f32>(x, 7.0)));
    // (They dance: each stands as high as its pitch is loud, low ones in the middle.)
    let pitch = min(u32(abs(s.x - u.sound.middle.x) / size * 32.0), 15u);
    let y = (s.y - u.sound.middle.y + from_ + 0.045 * size * u.sound.bands[pitch / 4u][pitch % 4u]) / long;
    let on = f32(chance(vec2<f32>(floor(x / 18.0), floor(y) + 40.0)) < 0.55 * u.sound.cut.x);
    let t = fract(y);
    return vec4<f32>(s.x, mix(s.y, s.y - (0.9 * t) * long, on), t, on);
}

// Columns that fall at a hit and settle again: how far this one has (px).
fn fallen(q: Square) -> f32 {
    let h = chance(vec2<f32>(q.id.x, 11.0));
    let near = chance(vec2<f32>(floor(q.id.x / 12.0), 12.0));
    return u.sound.middle.z * u.sound.cut.y * (0.02 + 0.07 * near + 0.05 * h * h);
}

// A line that goes up and down at random, -1..1, with corners.
fn jagged(x: f32, seed: f32) -> f32 {
    let i = floor(x);
    return 2.0 * mix(chance(vec2<f32>(i, seed)), chance(vec2<f32>(i + 1.0, seed)), x - i) - 1.0;
}

// A rip in the background, from under the canvas outwards, as in paper: jagged, forked, its fibres bare along one side.
struct Rip {
    hole: f32,        // 0..1: here one looks through it
    fibre: f32,       // 0..1: here the paper's torn edge lies bare
    shade: f32,       // what the edge throws on what is beside or below it
    depth: f32,       // how far in from the lit edge (of the size)
    along: vec2<f32>, // where in the rip: along it, across it (of the size)
    push: vec2<f32>,  // how far the paper here is pulled aside (px)
};

fn rip_at(s: vec2<f32>, away: f32) -> Rip {
    var rip = Rip(0.0, 0.0, 0.0, 0.0, vec2<f32>(0.0), vec2<f32>(0.0));
    let open = u.sound.print_.y;
    let size = u.sound.middle.z;
    let far = max(away, 0.0) / size;
    let long = 0.36 * u.sound.print_.z;
    if open < 0.004 || far > long + 0.05 {
        return rip;
    }
    let way = u.sound.rip.xy;
    let seed = u.sound.rip.z * 7.0;
    let on = (s - u.sound.middle.xy) / size;
    let x = dot(on, way);
    let side = dot(on, vec2<f32>(-way.y, way.x));
    if abs(side) > 0.30 || x < 0.0 {
        return rip;
    }
    // It wanders as paper tears: long bends, then ever finer corners.
    let bends = 0.034 * jagged(x * 9.0, seed) + 0.013 * jagged(x * 27.0, seed + 1.0) + 0.005 * jagged(x * 71.0, seed + 2.0);
    let y = side - bends;
    let left = max(1.0 - far / long, 0.0);
    let half_ = 0.024 * open * pow(left, 0.75);
    let fine = min(half_ / 0.006, 1.0) * vec2<f32>(
        0.0035 * jagged(x * 95.0, seed + 3.0) + 0.0014 * jagged(x * 260.0, seed + 4.0),
        0.0035 * jagged(x * 88.0, seed + 5.0) + 0.0014 * jagged(x * 240.0, seed + 6.0));
    // How far inside it is from either edge.
    var wide = half_;
    var edges = vec2<f32>(half_ + fine.x - y, half_ + fine.y + y);
    // The fork: thinner, soon at its end.
    let from_ = 0.07;
    let gone = (far - from_) / (0.42 * long);
    if gone > 0.0 && gone < 1.0 {
        let turn = select(-1.0, 1.0, chance(vec2<f32>(seed, 9.0)) > 0.5);
        let v = y - turn * (0.62 * (far - from_) + 0.008 * jagged(x * 40.0, seed + 7.0));
        let thin = 0.42 * half_ * pow(1.0 - gone, 0.7);
        let fork = vec2<f32>(thin + min(0.5, thin / 0.006) * fine.x - v, thin + min(0.5, thin / 0.006) * fine.y + v);
        if min(fork.x, fork.y) > min(edges.x, edges.y) {
            edges = fork;
            wide = thin;
        }
    }
    let inside = min(edges.x, edges.y);
    let pixel = max(u.c.x, 1.0) / size;
    rip.hole = smoothstep(-0.5 * pixel, 0.5 * pixel, inside) * min(wide / pixel, 1.0);
    // The bare paper: broad on one side, a hair on the other, and frayed.
    let frayed = 0.5 + 0.5 * jagged(x * 33.0, seed + 8.0);
    let broad = select(0.0016, 0.0030 + 0.0085 * frayed + 0.0012 * jagged(x * 310.0, seed + 9.0), edges.x < edges.y) * min(wide / 0.009, 1.0);
    rip.fibre = smoothstep(-0.5 * pixel, 0.5 * pixel, inside + broad) * min(wide / pixel, 1.0) * (1.0 - rip.hole);
    rip.shade = 0.30 * exp(min(inside + broad, 0.0) / 0.007) * min(wide / 0.006, 1.0);
    rip.depth = edges.x;
    rip.along = vec2<f32>(x, y);
    rip.push = vec2<f32>(-way.y, way.x) * sign(y) * half_ * size * exp(-abs(y) / 0.05);
    return rip;
}

// What one sees through it, in fine dots: smeared along it, in black, greys and white, in the song's own colours, in
// letters, or nearly all white.
fn below(rip: Rip, s: vec2<f32>) -> vec3<f32> {
    let seed = u.sound.rip.z * 7.0;
    let order = bayer(square_at(s, 2.6).id);
    let row = floor(rip.along.y * 170.0);
    let smear = 0.5 + 0.5 * jagged(rip.along.x * (5.0 + 9.0 * chance(vec2<f32>(row, seed))) + 7.0 * chance(vec2<f32>(row, seed + 1.0)), seed + row);
    let dark = exp(-max(rip.depth, 0.0) / 0.010);
    let v = clamp(0.12 + 0.95 * smear - 0.75 * dark, 0.0, 1.0);
    let kind = i32(u.sound.print_.w);
    if kind == 0 {
        return vec3<f32>(mix(0.13, 0.96, floor(v * 3.0 + order) / 3.0), 0.0, 0.0);
    }
    if kind == 1 {
        let step_ = floor(v * 2.0 + order);
        let deep = deepen(u.sound.inks[0].xyz, 0.55);
        return select(select(vec3<f32>(0.97, 0.0, 0.0), u.sound.inks[1].xyz, step_ < 1.5), deep, step_ < 0.5);
    }
    if kind == 3 {
        let q = letter_at(s, 8.0);
        let ground = deepen(vec3<f32>(0.20, 0.35 * u.sound.inks[0].yz), 0.3);
        let bright = clamp(0.25 + v + 0.3 * (chance(q.id + u.sound.stiff.w) - 0.5), 0.0, 1.0);
        return mix(ground, mix(u.sound.inks[1].xyz, vec3<f32>(0.97, 0.0, 0.0), 0.5), letter(bright, q.within));
    }
    return vec3<f32>(mix(0.74, 0.985, floor((0.35 + v) * 2.0 + order) / 3.0), 0.0, 0.0);
}
