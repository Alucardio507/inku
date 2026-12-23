// What is done to the background as if it were a print (print.rs): its light in dots, columns sorted, columns that
// fall, letters in place of its light, and now and then a tear in it. The squares lie on the drawing: they move, turn and zoom with it, and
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
    px: f32, // how much of one of its 6 x 8 squares a pixel is
};

fn letter_at(s: vec2<f32>, about: f32) -> Letter {
    let on = s / u.c.z + u.d.xy;
    let wide = exp2(0.5 * floor(2.0 * log2(about / u.c.z) + 0.5));
    let q = on / (wide * vec2<f32>(1.0, 8.0 / 6.0));
    let id = floor(q);
    return Letter(((id + 0.5) * wide * vec2<f32>(1.0, 8.0 / 6.0) - u.d.xy) * u.c.z, id, q - id, 6.0 * u.c.x / (wide * u.c.z));
}

// Is there ink in the letter for a brightness 0..1 (`font`: ten, from none to dense)?
fn letter(bright: f32, within: vec2<f32>, px: f32) -> f32 {
    let which = u32(clamp(bright * 10.0, 0.0, 9.0));
    var ink = 0.0;
    for (var i = 0u; i < 4u; i++) {
        let v = (vec2<f32>(f32(i & 1u), f32(i >> 1u)) * 0.5 - 0.25) * min(px, 1.0);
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
    let long = tune(K_LOOK_SORT_FAR) * size * (0.10 + 0.16 * chance(vec2<f32>(floor(x / 10.0), 3.0)));
    // (Neighbours begin at nearly the same height: a torn edge, not noise.)
    let from_ = size * (0.10 * sin(x * 0.055 + 1.0) + 0.05 * sin(x * 0.19) + 0.035 * chance(vec2<f32>(x, 7.0)));
    // (They dance: each stands as high as its pitch is loud, low ones in the middle.)
    let pitch = min(u32(abs(s.x - u.sound.middle.x) / size * 32.0), 15u);
    let y = (s.y - u.sound.middle.y + from_ + 0.045 * size * u.sound.bands[pitch / 4u][pitch % 4u]) / long;
    let on = f32(chance(vec2<f32>(floor(x / 18.0), floor(y) + 40.0)) < tune(K_LOOK_SORT_MUCH) * u.sound.cut.x);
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

// A rip in the picture, as a screen tears: from under the canvas outwards strips of it, each a few whole squares wide, jump
// apart one after the other. They stand still, but for one or two that a beat makes jump again, and snap shut from
// the tip. Along its edges squares come off. All of it lies along the drawing's own rows or columns.

struct Rip {
    hole: f32,        // 0..1: here one looks through it
    push: vec2<f32>,  // how far the picture here is moved aside (px)
    at: vec2<f32>,    // where in it: along, across (squares)
    strip: f32,       // which strip
    rim: f32,         // 0..1: its bright edge
};

fn rip_at(s: vec2<f32>, away: f32) -> Rip {
    var rip = Rip(0.0, vec2<f32>(0.0), vec2<f32>(0.0), 0.0, 0.0);
    let age = u.sound.grown.w;
    let size = u.sound.middle.z;
    let long = tune(K_TEAR_LONG) * size;
    if u.sound.print_.y < 0.004 || away > long + 0.1 * size {
        return rip;
    }
    let way = u.sound.rip.xy;
    let seed = u.sound.rip.z * 7.0 + 1.0;
    let on = s - u.sound.middle.xy;
    let half = u.d.zw * u.c.z;
    let flat_ = abs(way.x) >= abs(way.y);
    let a = select(on.y * sign(way.y), on.x * sign(way.x), flat_);
    let b = select(on.x, on.y, flat_);
    if a < 0.0 {
        return rip;
    }
    let lean = select(way.x / abs(way.y), way.y / abs(way.x), flat_);
    let starts = min(select(half.y, half.x, flat_), select(half.x, half.y, flat_) / max(abs(lean), 0.01));
    let g = square_at(s, 3.0).wide;
    // The strips: eight squares wide, or halves, quarters, eighths of that.
    let whole = floor(a / (8.0 * g));
    let parts = exp2(floor(3.99 * chance(vec2<f32>(whole, seed))));
    let wide = 8.0 * g / parts;
    let strip = floor(a / wide) + 100.0 * parts;
    let mid = (floor(a / wide) + 0.5) * wide;
    let far = (mid - starts) / long;
    if far > 1.0 {
        return rip;
    }
    let own = chance(vec2<f32>(strip, seed + 1.0));
    let runs = lean * mid + size * (0.030 * jagged(mid / size * 9.0, seed + 2.0) + 0.014 * jagged(mid / size * 31.0, seed + 3.0));
    // (Each is there at once when its turn comes: no easing a hand would do.)
    let begins = 0.24 * max(far, 0.0) + 0.07 * own;
    let ends = tune(K_TEAR_LASTS) - 0.85 + 0.55 * (1.0 - max(far, 0.0)) + 0.10 * own;
    let open = (1.0 - exp(-max(age - begins, 0.0) / 0.035)) * exp(-max(age - ends, 0.0) / 0.030);
    let beat = u.sound.stiff.w;
    let jumps = f32(chance(vec2<f32>(strip + beat * 5.0, seed + 4.0)) > 0.90);
    let off = (chance(vec2<f32>(strip, beat + seed)) - 0.5) * 0.05 * size * jumps * open;
    let y = b - floor((runs + off) / g + 0.5) * g;
    let gap = floor(tune(K_TEAR_WIDE) * size * open * pow(1.0 - max(far, 0.0), 0.6) * (0.25 + 1.0 * own * own + 0.25 * jumps) / g + 0.5) * g;
    let beyond = abs(y) - gap;
    let shift = sign(y) * gap * exp(-max(beyond, 0.0) / (0.07 * size)) * (0.6 + 0.8 * chance(vec2<f32>(strip, seed + 6.0)));
    rip.push = select(vec2<f32>(shift, 0.0), vec2<f32>(0.0, shift), flat_);
    rip.strip = strip;
    rip.at = vec2<f32>(floor(a / g), floor(y / g));
    rip.hole = clamp(-beyond / u.c.x + 0.5, 0.0, 1.0) * step(0.5 * g, gap);
    rip.rim = f32(y > gap - g) * step(1.5 * g, gap);
    if beyond > 0.0 && beyond < 0.07 * size && open > 0.1 {
        // Squares that come off, moving out a step at a time.
        let steps = floor(age * 10.0);
        let id = vec2<f32>(floor(a / (2.0 * g)), floor(abs(y) / (2.0 * g)) - steps + 200.0 * f32(y > 0.0));
        rip.hole = f32(chance(id + seed) < 0.45 * exp(-beyond / (0.013 * size)) * open * (1.0 - max(far, 0.0)));
        rip.rim = 0.0;
    }
    return rip;
}

// What one sees through it: the picture's pixels drawn out into threads across it, in black, greys and white, in the song's
// own colours, in letters, or nearly all white.
fn below(rip: Rip, s: vec2<f32>) -> vec3<f32> {
    let seed = u.sound.rip.z * 7.0 + 1.0;
    let row = rip.at.x;
    // (Each thread has its own few lengths, and a beat moves some on.)
    let step_ = 3.0 + floor(14.0 * chance(vec2<f32>(row, seed + 7.0)));
    let on = floor((rip.at.y + 60.0 + floor(9.0 * chance(vec2<f32>(row, seed + 8.0)))) / step_);
    let v = chance(vec2<f32>(row * 3.0 + on * 17.0, seed + 9.0 + floor(u.sound.stiff.w * chance(vec2<f32>(rip.strip, 5.0)))));
    let kind = i32(u.sound.print_.w);
    let white = vec3<f32>(0.975, 0.0, 0.0);
    let deep = deepen(u.sound.inks[0].xyz, 0.55);
    if rip.rim > 0.5 {
        return select(white, vec3<f32>(0.13, 0.0, 0.0), kind == 2);
    }
    if kind == 0 {
        return vec3<f32>(vec4<f32>(0.10, 0.22, 0.60, 0.96)[i32(v * 3.99)], 0.0, 0.0);
    }
    if kind == 1 {
        if v < 0.38 {
            return deep;
        }
        return select(select(white, u.sound.inks[1].xyz, v < 0.84), u.sound.inks[0].xyz, v < 0.62);
    }
    if kind == 3 {
        let q = letter_at(s, 8.0);
        let ground = deepen(vec3<f32>(0.20, 0.35 * u.sound.inks[0].yz), 0.3);
        let bright = clamp(0.35 + 0.6 * chance(q.id + u.sound.stiff.w), 0.0, 1.0);
        return mix(ground, mix(u.sound.inks[1].xyz, white, 0.5), letter(bright, q.within, q.px));
    }
    return vec3<f32>(vec4<f32>(0.985, 0.95, 0.88, 0.72)[i32(v * 3.99)], 0.0, 0.0);
}
