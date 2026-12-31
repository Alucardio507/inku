// The fluid all of the sounding background is (fluid.rs): it streams out of the canvas and never rests, and carries energy. What
// sounds puts energy into it and stirs it; the energy goes with the currents, gathers, thins out and cools. Gathered it glows, and at its
// densest it is white-hot; where there is none the picture is clear.
// It is a volume, seen from above, in planes that lie apart: a wash of clean colour (`washed`), a wide glow deep down (`beneath`), a pane
// of liquid glass, the energy's currents (`energy`), and a second pane on top. Each pane bends, tints and shades what lies under it, so the
// deepest is bent most. How sharp, how liquid and how hazy it is goes by the music, and is never the same everywhere (`moods`).
// What is wide moves with the music's rhythm (`swell`), not with every single hit: only what is thin does that.
@group(3) @binding(0) var soup_: texture_2d<f32>;   // the energy: the bass's, the voice's, the lines'
@group(3) @binding(1) var flow_: texture_2d<f32>;   // how it is stirred (sizes a second, in the world), beside streaming outwards
@group(3) @binding(2) var press_: texture_2d<f32>;  // the pressure, and what has to go out of each place
@group(3) @binding(3) var fluidly: sampler;
@group(3) @binding(4) var given_: texture_2d<f32>;  // what shone in the last picture (w: how much)
// (`fs_soft`: the energy spread as far as it is seen, worked out once and smaller, not for every px of the picture anew.)
@group(3) @binding(5) var near_: texture_2d<f32>;   // as it is seen from near by; w: as the poster's paper is cut
@group(3) @binding(6) var deep_: texture_2d<f32>;   // as it glows deep down

fn fluid_uv(s: vec2<f32>) -> vec2<f32> {
    return (on_screen(s) / window_() + OVER) / (1.0 + 2.0 * OVER);
}

// The place in the world a px of these pictures is, and where on them it was in the last frame.
fn fluid_place(uv: vec2<f32>) -> vec2<f32> {
    return world((uv * (1.0 + 2.0 * OVER) - OVER) * window_());
}

// (As `carried` has it. It moves with the canvas but keeps its size when the zoom changes: shrunk with it, it would leave the rest of the
// window bare.)
fn fluid_was(s: vec2<f32>) -> vec3<f32> {
    return carried((was_on_screen(s - u.sound.middle.xy + u.d.zw * u.was.z) + OVER) / (1.0 + 2.0 * OVER));
}

fn a_frame() -> f32 {
    return clamp(u.sound.fluid.y, 0.0, 0.04);
}

// The beat as what is large takes it: rounded, and in calm music hardly there (soup.rs).
fn swell() -> f32 {
    return u.sound.fluid.w;
}

// 0 in all but energetic music: there single hits may shake the whole picture.
fn wildly() -> f32 {
    return smoothstep(0.45, 0.90, u.sound.fire.x);
}

// Out of the canvas, ever slower next to how far it is already: it is what all of it does, whatever stirs it.
fn streaming(on: vec2<f32>) -> vec2<f32> {
    let r = length(on);
    return on / max(r, 1e-3) * tune(K_FLUID_FLOW) * (0.030 + 0.110 * r) * (0.55 + 0.8 * u.sound.fire.x + 0.35 * swell()) * (1.0 - 0.35 * u.sound.layers.w);
}

// Everything is larger further out: zoomed out there is no field of equal patches to be seen.
fn spread_(on: vec2<f32>) -> vec2<f32> {
    let r = 1.5 * length(on);
    return on * select(1.0, log(1.0 + r) / r, r > 1e-3);
}

// A place in the fluid from where it streams outwards: two in turns, each growing while it is seen and starting anew while it is not. (The
// weights keep the sum of two unlike patterns as strong as one.)
fn outwards(p: vec2<f32>, which: i32, turns: f32) -> vec3<f32> {
    let at = fract(turns + 0.5 * f32(which));
    let w = 1.0 - abs(2.0 * at - 1.0);
    return vec3<f32>(p * exp(1.1 * (0.5 - at)) + 17.3 * f32(which), w / sqrt(w * w + (1.0 - w) * (1.0 - w)));
}

// Which way it rises at a point of a grid, turning slowly: another for each point there is, so nothing ever comes again.
fn rises(cell: vec2<i32>, slow: f32) -> vec2<f32> {
    var h = bitcast<u32>(cell.x) * 0x9E3779B1u ^ (bitcast<u32>(cell.y) * 0x85EBCA77u + 0x27D4EB2Fu);
    h = (h ^ (h >> 15u)) * 0x2C1B3C6Du;
    h = (h ^ (h >> 12u)) * 0x297A2D39u;
    h = h ^ (h >> 15u);
    let a = f32(h & 0xFFFFu) / 65536.0 * 6.2831853 + slow * (0.35 + 0.65 * f32(h >> 16u) / 65536.0) * select(1.0, -1.0, (h & 1u) == 1u);
    return vec2<f32>(cos(a), sin(a));
}

// Slow hills and hollows, about -1..1, smooth everywhere.
fn hills(p: vec2<f32>, slow: f32) -> f32 {
    // (Turned out of the grid's own directions.)
    let q = vec2<f32>(0.8 * p.x - 0.6 * p.y, 0.6 * p.x + 0.8 * p.y);
    let i = floor(q);
    let f = q - i;
    let c = vec2<i32>(i);
    let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = dot(rises(c, slow), f);
    let b = dot(rises(c + vec2<i32>(1, 0), slow), f - vec2<f32>(1.0, 0.0));
    let d = dot(rises(c + vec2<i32>(0, 1), slow), f - vec2<f32>(0.0, 1.0));
    let e = dot(rises(c + vec2<i32>(1, 1), slow), f - vec2<f32>(1.0, 1.0));
    return 1.6 * mix(mix(a, b, w.x), mix(d, e, w.x), w.y);
}

// The energy there always is while music plays: a few wide currents with nothing between them.
fn resting(on: vec2<f32>) -> vec3<f32> {
    let slow = 0.5 * u.sound.time.x;
    var a = 0.0;
    var b = 0.0;
    for (var i = 0; i < 2; i++) {
        let p = outwards(2.6 * spread_(on), i, u.sound.fluid.z);
        let bent = 0.6 * hills(0.7 * p.xy + 5.0, slow);
        a += p.z * hills(p.xy + bent, slow);
        b += p.z * hills(p.xy - bent + vec2<f32>(31.7, 12.1), slow);
    }
    let there = smoothstep(vec2<f32>(0.10), vec2<f32>(0.85), vec2<f32>(a, b));
    return vec3<f32>(0.85 * there * there, 0.0) * (0.35 + 0.65 * u.sound.mood.y);
}

// What stirs it (sizes a second, each second): the scenes are its currents.
fn stirs(s: vec2<f32>, on: vec2<f32>, away: f32) -> vec2<f32> {
    let size = u.sound.middle.z;
    let slow = u.sound.time.x;
    let r = max(length(on), 1e-3);
    let out = on / r;
    let along = vec2<f32>(-out.y, out.x);
    let turn = atan2(on.x, on.y);
    let loud = u.sound.mood.y;
    let far = away / size;
    // Slow eddies everywhere (the curl of `hills`: nothing piles up).
    let e = 0.05;
    let p = 4.5 * spread_(on);
    let here = hills(p, slow);
    let eddies = vec2<f32>(hills(p + vec2<f32>(0.0, e), slow) - here, here - hills(p + vec2<f32>(e, 0.0), slow)) / e;
    var f = tune(K_FLUID_SWIRL) * (0.035 + 0.09 * loud) * eddies;
    // Each pitch blows out where it belongs, in jets that wander; in energetic music a kick is a gust all round, a snare a twist.
    let level = towards(turn + 0.10 * sin(5.0 * turn + slow));
    let near = exp(-far / 0.07);
    let jets = 0.35 + 0.65 * smoothstep(-0.3, 0.9, sin(9.0 * turn + 2.0 * sin(3.0 * turn - 0.6 * slow) + 0.9 * slow));
    f += tune(K_FLUID_STIR) * out * near * jets * (0.8 * level * level + 0.9 * swell() * (0.3 + 0.7 * level));
    f += tune(K_FLUID_STIR) * along * u.sound.air.x * 0.6 * wildly() * exp(-far / 0.20);
    f += along * 0.9 * u.sound.storm.x * smoothstep(0.0, 0.10, far) * exp(-far / 0.45);
    // Stream: a current from one side, that parts round the canvas.
    let a = u.sound.scenes[0];
    let own = u.sound.built[0];
    f.x += a.x * 0.22 * sign(0.5 * window_().x - u.sound.from_.x) * (0.6 + 0.4 * sin(on.y * 9.0 * own.x + slow)) * smoothstep(0.0, 0.12, far);
    // Weave: bands that slide past each other, each as fast as its pitch is loud.
    let lane = 0.5 * u.sound.built[1].x * (on.x + u.sound.built[1].y * on.y) + 0.4 * sin(4.0 * on.y + slow);
    f.y += a.y * 0.75 * sin(lane) * pitch_at(abs(on.x) * 1.8, sign(on.x)) * smoothstep(0.0, 0.10, far);
    // Aurora: it rises, in curtains, where the notes that sound have their place.
    let fold_ = on.x * 11.0 * u.sound.built[2].x + 0.6 * sin(3.0 * on.y + slow);
    f.y -= a.z * 0.55 * note(i32(floor(fold_ + 6.0))) * (0.6 + 0.4 * cos(6.2831853 * fract(fold_))) * smoothstep(0.0, 0.10, far);
    // Drops: four great whirlpools about the canvas, by the deep ranges.
    if a.w > 0.003 {
        for (var i = 0; i < 4; i++) {
            let at = f32(i) * 1.5708 + 0.8 + 0.1 * slow;
            let half = u.d.zw * u.c.z / size;
            let v = on - vec2<f32>(cos(at), sin(at)) * (half + 0.13);
            let g = exp(-dot(v, v) / 0.016);
            f += a.w * vec2<f32>(-v.y, v.x) * g * 9.0 * (f32(i % 2) * 2.0 - 1.0) * (0.15 + band(i * 2));
        }
    }
    // Bloom: it opens in petals.
    f += u.sound.scenes[1].x * out * 0.9 * u.sound.now.x * max(sin(6.0 * turn + 0.4 * slow), 0.0) * exp(-far / 0.25);
    // Those that swim in it drag it along.
    for (var i = 0; i < 3; i++) {
        let b = u.sound.beings[2 * i];
        let v = on - b.xy;
        f += 7.0 * min(tune(K_FLUID_BEINGS), 1.5) * b.zw * exp(-dot(v, v) / 0.0030);
    }
    // And the hand: what it drags along goes on flowing.
    f -= 26.0 * wake(s).xy / size;
    return f;
}

@fragment
fn fs_flow(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy / vec2<f32>(textureDimensions(flow_));
    let s = fluid_place(uv);
    let size = u.sound.middle.z;
    let on = (s - u.sound.middle.xy) / size;
    let dt = a_frame();
    let v = textureSampleLevel(flow_, fluidly, fluid_was(s).xy, 0.0).xy;
    let back = fluid_was(s - (v + streaming(on)) * dt * size);
    var w = textureSampleLevel(flow_, fluidly, back.xy, 0.0).xy * back.z;
    let away = max(canvas_distance(s), 0.0);
    w = (w + stirs(s, on, away) * dt) * exp(-dt / max(tune(K_FLUID_THICK), 0.05));
    // (No faster than can be followed from px to px.)
    w /= max(length(w) / 1.2, 1.0);
    return vec4<f32>(w, 0.0, 1.0);
}

fn flow_at(px: vec2<i32>) -> vec2<f32> {
    return textureLoad(flow_, clamp(px, vec2<i32>(0), vec2<i32>(textureDimensions(flow_)) - 1), 0).xy;
}

fn press_at(px: vec2<i32>) -> vec2<f32> {
    return textureLoad(press_, clamp(px, vec2<i32>(0), vec2<i32>(textureDimensions(press_)) - 1), 0).xy;
}

// A fluid cannot be squeezed: what runs together at a place has to go aside. How much that is, the pressure it makes, and the flow
// with it. (The flow is in the world, these in px of the turned screen: so it is turned with them.)
fn on_px(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(u.m.x * v.x + u.m.y * v.y, u.m.z * v.x + u.m.w * v.y);
}

@fragment
fn fs_squeezed(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let x = on_px(flow_at(p + vec2<i32>(1, 0))).x - on_px(flow_at(p - vec2<i32>(1, 0))).x;
    let y = on_px(flow_at(p + vec2<i32>(0, 1))).y - on_px(flow_at(p - vec2<i32>(0, 1))).y;
    return vec4<f32>(0.0, 0.5 * (x + y), 0.0, 1.0);
}

@fragment
fn fs_pressed(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    // (The mean of the four beside it less what has to go out, `STEPS` times over: how much each px round here tells in that is always the
    // same, so it is one sum. A pass costs far more than what is done in it.)
    let p = vec2<i32>(pos.xy);
    var all = 0.0;
    for (var y = -STEPS; y <= STEPS; y++) {
        let wide = STEPS - abs(y);
        for (var x = -wide; x <= wide; x++) {
            all += dot(PRESSES[abs(y) * (STEPS + 1) + abs(x)], press_at(p + vec2<i32>(x, y)));
        }
    }
    return vec4<f32>(all, press_at(p).y, 0.0, 1.0);
}

@fragment
fn fs_eased(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(pos.xy);
    let slope = 0.5 * vec2<f32>(press_at(p + vec2<i32>(1, 0)).x - press_at(p - vec2<i32>(1, 0)).x, press_at(p + vec2<i32>(0, 1)).x - press_at(p - vec2<i32>(0, 1)).x);
    return vec4<f32>(flow_at(p) - turned(slope), 0.0, 1.0);
}

// The energy at a place of the last picture, by a curve through 16 px: straight from px to px it would blur away in a second.
fn soup_was(uv: vec2<f32>) -> vec4<f32> {
    let dims = vec2<f32>(textureDimensions(soup_));
    let at = uv * dims - 0.5;
    let f = fract(at);
    let i = floor(at) + 0.5;
    let a = f * (-0.5 + f * (1.0 - 0.5 * f));
    let b = 1.0 + f * f * (-2.5 + 1.5 * f);
    let c = f * (0.5 + f * (2.0 - 1.5 * f));
    let d = f * f * (-0.5 + 0.5 * f);
    let m = b + c;
    let x = array<f32, 3>(i.x - 1.0, i.x + c.x / m.x, i.x + 2.0);
    let y = array<f32, 3>(i.y - 1.0, i.y + c.y / m.y, i.y + 2.0);
    let wx = array<f32, 3>(a.x, m.x, d.x);
    let wy = array<f32, 3>(a.y, m.y, d.y);
    var all = vec4<f32>(0.0);
    for (var j = 0; j < 3; j++) {
        for (var k = 0; k < 3; k++) {
            all += wx[k] * wy[j] * textureSampleLevel(soup_, fluidly, vec2<f32>(x[k], y[j]) / dims, 0.0);
        }
    }
    return max(all, vec4<f32>(0.0));
}

@fragment
fn fs_soup(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy / vec2<f32>(textureDimensions(soup_));
    let s = fluid_place(uv);
    let size = u.sound.middle.z;
    let on = (s - u.sound.middle.xy) / size;
    let dt = a_frame();
    let there = u.sound.fluid.x;
    let v = textureSampleLevel(flow_, fluidly, uv, 0.0).xy + streaming(on);
    let was_there = fluid_was(s - v * dt * size);
    let back = was_there.xy;
    let rest = there * resting(on);
    // (It cools; what comes into view has been there all along.)
    // (And it spreads a little: no thread is drawn out finer and finer.)
    let px = 1.2 / vec2<f32>(textureDimensions(soup_));
    let round_ = 0.25 * (textureSampleLevel(soup_, fluidly, back + px, 0.0) + textureSampleLevel(soup_, fluidly, back - px, 0.0)
        + textureSampleLevel(soup_, fluidly, back + vec2<f32>(px.x, -px.y), 0.0) + textureSampleLevel(soup_, fluidly, back + vec2<f32>(-px.x, px.y), 0.0));
    let was_ = mix(soup_was(back), round_, 1.0 - exp(-dt * tune(K_FLUID_SMOOTH)));
    var e = mix(rest, was_.xyz * exp(-dt / max(tune(K_FLUID_LASTS), 0.05)), was_there.z);
    e += rest * (1.0 - exp(-dt / max(tune(K_FLUID_LASTS), 0.05)));
    // Every pitch feeds it at the canvas, where it belongs, the bass's into one colour, the voice's into the other.
    let away = canvas_distance(s);
    let turn = atan2(on.x, on.y);
    let level = towards(turn);
    let pitch = 0.5 - 0.5 * cos(turn);
    let rim = away / (0.022 * size);
    let wells = 0.25 + 0.75 * smoothstep(-0.2, 1.0, sin(7.0 * turn + 2.2 * sin(2.0 * turn + 0.7 * u.sound.time.x) - 0.5 * u.sound.time.x));
    let fed = tune(K_FLUID_FED) * there * dt * exp(-rim * rim) * wells * (4.5 * level * level + 2.5 * swell() * (0.25 + level));
    e += fed * vec3<f32>(1.0 - 0.8 * pitch, 0.2 + 0.8 * pitch, 0.0);
    // Those that swim in it trail their light behind them.
    for (var i = 0; i < 3; i++) {
        let b = u.sound.beings[2 * i];
        let own = u.sound.beings[2 * i + 1];
        let v = on - b.xy;
        let r2 = dot(v, v);
        let g = there * dt * smoothstep(0.0, 0.01 * size, away);
        e += 3.2 * own.x * g * exp(-r2 / 0.00055) * vec3<f32>(1.0 - own.y, own.y, 0.25);
    }
    // All that shines leaves some of its light in it.
    let given = textureSampleLevel(given_, fluidly, was_at(s), 0.0).w * f32(u.was.z > 0.0) * smoothstep(0.0, 0.02 * size, away);
    e.z += tune(K_FLUID_GIVEN) * dt * 1.6 * min(given, 1.5);
    return vec4<f32>(min(e, vec3<f32>(6.0)), 1.0);
}

// How sharp, how liquid and how hazy it is at a place, 0..1 each: the music's, and a little otherwise from one side to the other.
fn moods(on: vec2<f32>) -> vec3<f32> {
    let slow = 0.7 * u.sound.panes.x;
    let p = 1.6 * spread_(on);
    let here = vec3<f32>(hills(p + 3.0, slow), hills(p + 59.0, slow), hills(p - 74.0, slow));
    return clamp(u.sound.layers.xyz + 0.45 * tune(K_FLUID_WANDERS) * here, vec3<f32>(0.0), vec3<f32>(1.0));
}

// How high the two panes of glass stand here; there is glass where that is above 0. They are worked out anew for each frame, never carried
// along by the currents, which would fray them; and they have a slow clock of their own, whatever the song: what is wide and has an edge may not race. (The deeper one is larger.)
fn heights(on: vec2<f32>, away: f32) -> vec2<f32> {
    let slow = u.sound.panes.x;
    let q = spread_(on);
    var h = vec2<f32>(0.0);
    for (var i = 0; i < 2; i++) {
        let a = outwards(1.5 * q, i, u.sound.panes.y);
        let b = outwards(1.7 * q, i + 2, u.sound.panes.y);
        h.x += a.z * hills(a.xy + 0.35 * hills(1.3 * a.xy + 9.0, slow), slow);
        h.y += b.z * hills(b.xy + 0.45 * hills(1.2 * b.xy + 23.0, slow), slow);
    }
    // (The upper one runs in long ribbons, here wide, there narrow or none.)
    h.y = 0.62 + 0.55 * hills(1.6 * q + 60.0, slow) - 2.2 * sqrt(h.y * h.y + 0.012);
    // (They leave the canvas free.)
    return h - 0.8 * exp(-away / 0.05);
}

struct Panes {
    h: vec2<f32>,
    deep: vec2<f32>, // how the deeper one rises (a size)
    top: vec2<f32>,
    haze: f32,
};

fn panes_at(s: vec2<f32>, away: f32) -> Panes {
    let size = u.sound.middle.z;
    let on = (s - u.sound.middle.xy) / size;
    let mood = moods(on);
    let e = 0.004;
    let far = away / size;
    let here = heights(on, far);
    let x = (heights(on + vec2<f32>(e, 0.0), far) - here) / e;
    let y = (heights(on + vec2<f32>(0.0, e), far) - here) / e;
    let closes = mix(0.66, -0.05, mood.y) - 0.05 * u.sound.layers.w;
    let there = 1.5 * (1.0 - u.sound.fluid.x);
    return Panes(here - vec2<f32>(closes + there, closes + 0.12 + there), vec2<f32>(x.x, y.x), vec2<f32>(x.y, y.y), mood.z);
}

// A pane as it is seen at a place: how its surface leans (uphill), how much of it there is, its rim, and the shade it throws beside it.
struct Pane {
    leans: vec2<f32>,
    cover: f32,
    rim: f32,
    shade: f32,
};

fn pane(h: f32, up: vec2<f32>, sharp: f32, haze: f32) -> Pane {
    let steep = length(up);
    // How far in from its edge this is (sizes). Flat inside, it is round at its edge.
    let t = h / max(steep, 0.8);
    let px = u.c.x / u.sound.middle.z;
    let soft = max(1.2 * px, 0.022 * haze * haze);
    let cover = smoothstep(-soft, soft, t);
    let wide = mix(0.034, 0.016, sharp);
    let x = max(t, 0.0) / wide;
    let round_ = exp(-x * x) * (1.0 - 0.5 * haze);
    let way = up / max(steep, 1e-3) * smoothstep(0.0, 0.8, steep);
    return Pane(cover * (way * round_ + 0.035 * up), cover, cover * exp(-max(t, 0.0) / (mix(0.006, 0.0022, sharp) + soft)) * (1.0 - 0.7 * haze), (1.0 - cover) * exp(min(t, 0.0) / 0.022));
}

fn soft_at(s: vec2<f32>, wide: f32, taps: i32) -> vec3<f32> {
    var all = vec3<f32>(0.0);
    for (var i = 0; i < taps; i++) {
        let a = 2.39996 * f32(i);
        let r = wide * sqrt((f32(i) + 0.5) / f32(taps));
        all += textureSampleLevel(soup_, fluidly, fluid_uv(s + r * vec2<f32>(cos(a), sin(a))), 0.0).xyz;
    }
    return all / f32(taps);
}

// An impulse runs outwards from where a note was struck: what has energy lights up as it passes, as nerves do.
fn impulses(turn: f32, far: f32) -> f32 {
    var all = 0.0;
    for (var i = 0; i < 2; i++) {
        let n = u.sound.nerves[i];
        let x = (far - n.x) / (0.05 + 0.10 * n.x);
        all += n.z * exp(-x * x) * smoothstep(-0.2, 1.0, cos(turn - n.y));
    }
    return 0.9 * all;
}

// What glows deep down: larger, slower, and out of focus.
fn beneath(s: vec2<f32>) -> vec3<f32> {
    let on = s - u.sound.middle.xy;
    return textureSampleLevel(deep_, fluidly, fluid_uv(u.sound.middle.xy + 0.62 * vec2<f32>(on.x * 0.94 - on.y * 0.34, on.x * 0.34 + on.y * 0.94)), 0.0).xyz;
}

// The energy seen at a place. `waves`: what runs through it as light in the air (bass, voice), which wakes what is there.
fn energy(s: vec2<f32>, waves: vec2<f32>) -> vec3<f32> {
    let all = textureSampleLevel(near_, fluidly, fluid_uv(s), 0.0).xyz;
    let gathers = all.x + all.y + all.z;
    return all + vec3<f32>(waves, 0.0) * mix(0.35, 0.8, wildly()) * gathers / (1.0 + gathers);
}

struct Soft {
    @location(0) near: vec4<f32>,
    @location(1) deep: vec4<f32>,
};

@fragment
fn fs_soft(@builtin(position) pos: vec4<f32>) -> Soft {
    let s = fluid_place(pos.xy / vec2<f32>(textureDimensions(soup_)));
    let size = u.sound.middle.z;
    let deep = vec4<f32>(soft_at(s, 0.045 * size, 12), 1.0);
    if canvas_distance(s) < -UNSEEN {
        return Soft(vec4<f32>(0.0), deep); // (deep down one sees in under the canvas)
    }
    let haze = textureSampleLevel(coarse_deep, smoothly, small(s), 0.0).z;
    let near = soft_at(s, mix(0.004, 0.022, haze) * size, 16);
    // (Bright is what holds more than what is round it: however much there is of it all, it gathers somewhere and is thin elsewhere.)
    let v = soft_at(s, 0.13 * size, 12);
    let round_ = v.x + v.y + v.z;
    let own = near.x + near.y + near.z;
    let stands_out = pow((own + 0.10) / (round_ + 0.10), 1.3);
    var paper = 0.0;
    if u.sound.cut.z > 0.003 {
        paper = dot(soft_at(s, 0.034 * size, 64), vec3<f32>(1.0));
    }
    return Soft(vec4<f32>(near * min(stands_out, 2.2) * (1.6 / (1.0 + 1.6 * round_)), paper), deep);
}

// The ground far down: the drawing's two inks as wide, clean fields that never meet, hardly lighter than it is.
fn washed(ground: vec3<f32>, on: vec2<f32>, away: f32) -> vec3<f32> {
    let slow = 0.7 * u.sound.panes.x;
    let p = 1.25 * spread_(on);
    let v = hills(p + 0.4 * hills(p + 81.0, slow), slow);
    let light = u.sound.middle.w;
    let much = tune(K_FLUID_WASH) * u.sound.fluid.x * smoothstep(0.0, 0.10, away) * smoothstep(vec2<f32>(0.05), vec2<f32>(0.95), vec2<f32>(v, -v));
    var lab = ground;
    for (var i = 0; i < 2; i++) {
        let ink = u.sound.inks[i].xyz;
        // (A dark yellow would be olive: it goes towards amber, as embers do.)
        let yellow = smoothstep(-0.45, -0.10, ink.y / max(ink.z, 1e-3)) * step(0.01, ink.z) * (1.0 - smoothstep(0.45, 0.80, ground.x));
        let own = vec2<f32>(mix(ink.y, max(ink.y, 0.80 * ink.z), yellow), ink.z);
        let to = vec3<f32>(ground.x + mix(0.11, -0.05, light), own * mix(0.75, 0.45, light));
        lab = mix(lab, to, much[i]);
    }
    return lab;
}

// sRGB-linear light in OKLab: `linear` the other way.
fn lab_of(c: vec3<f32>) -> vec3<f32> {
    let l = pow(max(0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b, 0.0), 1.0 / 3.0);
    let m = pow(max(0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b, 0.0), 1.0 / 3.0);
    let s = pow(max(0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b, 0.0), 1.0 / 3.0);
    return vec3<f32>(0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s, 1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s);
}

// How bright so much energy is, 0..`MOST`.
const MOST: f32 = 2.4;
fn brightness(total: f32) -> f32 {
    return MOST * (1.0 - exp(-total / MOST));
}

// The light energy gives off (linear): little for long, then more and more, and white where it is hottest.
fn glowing(e: vec3<f32>, ground: vec3<f32>) -> vec3<f32> {
    let much = tune(K_FLUID_AMOUNT) * e;
    let total = brightness(much.x + much.y + much.z);
    let inks = array<vec3<f32>, 3>(max(linear(u.sound.inks[0].xyz), vec3<f32>(0.0)), max(linear(u.sound.inks[1].xyz), vec3<f32>(0.0)), max(linear(u.sound.inks[2].xyz), vec3<f32>(0.0)));
    // (Where two meet the stronger one tells: mixed evenly most pairs are mud.)
    let w = much * much / max(dot(much, much), 1e-6);
    let own = w.x * inks[0] + w.y * inks[1] + w.z * inks[2];
    // (As with anything that glows: at its coolest it has the deeper of the two inks, then its own, and then it is white.)
    // (On a ground that has a colour that is the ground's own, longer the stronger it is: two hues that share a dim place are mud.)
    let coloured = smoothstep(0.02, 0.12, length(ground.yz));
    let tinted = smoothstep(0.02, 0.05, length(ground.yz));
    let deeper = mix(select(inks[1], inks[0], u.sound.inks[0].x <= u.sound.inks[1].x), max(linear(ground), vec3<f32>(0.0)), tinted);
    var hue = mix(deeper, own, smoothstep(mix(0.25, 0.7, coloured), mix(1.1, 1.8, coloured), total));
    // (Even a dark ink gives light: its hue counts.)
    hue = mix(hue / max(max(hue.r, max(hue.g, hue.b)), 0.05), hue, 0.35);
    // (It never burns out: the hottest still has a hue and a shape.)
    let raw = 1.45 * total * total * total / (0.75 + total * total);
    let power = raw / (1.0 + 0.30 * raw);
    let hot = smoothstep(1.25, 2.25, total) * tune(K_FLUID_HOT);
    return power * mix(hue * mix(hue, vec3<f32>(1.0), smoothstep(0.5, 2.6, total)), vec3<f32>(1.0), 0.50 * min(hot, 1.0)) * (1.0 + 0.45 * hot);
}

// The ground with the fluid over it (OKLab). `dark`: how much deeper it is where there is no energy.
fn plasma(ground: vec3<f32>, e: vec3<f32>, much: f32, dark: f32) -> vec3<f32> {
    let light = u.sound.middle.w;
    let total = brightness(tune(K_FLUID_AMOUNT) * (e.x + e.y + e.z));
    // (Where there is little energy it is deep: that is what the light stands out from.)
    let under = deepen(ground, much * dark * (1.0 - light) * exp(-1.1 * total));
    let g = glowing(e, ground) * much;
    // (What shines hides what is behind it.)
    let base = max(linear(under), vec3<f32>(0.0)) * mix(1.0, exp(-0.9 * total), much);
    // (Light on light grows ever less: nothing is burnt out but the very hottest.)
    let lit = lab_of(base + (1.0 - base) * (1.0 - exp(-0.85 * g)));
    if light <= 0.0 {
        return lit;
    }
    // (Paper cannot be lit: there it is an ink in water.)
    let share = e * e / max(dot(e, e), 1e-6);
    let ink = share.x * u.sound.inks[0].xyz + share.y * u.sound.inks[1].xyz + share.z * u.sound.inks[2].xyz;
    return mix(lit, laid(ground, ink, much * 0.95 * smoothstep(0.1, 2.2, total)), light);
}

// As a poster: layers of cut paper, one on the other, from the drawing's colours at the canvas out to the ground. The fluid moves their
// outlines, a kick pushes all of them outwards, and each throws a little shade on the one below.
fn poster(ground: vec3<f32>, s: vec2<f32>, away: f32) -> vec3<f32> {
    let size = u.sound.middle.z;
    let own = textureSampleLevel(near_, fluidly, fluid_uv(s), 0.0).w;
    let steps = max(tune(K_LOOK_POSTER_STEPS), 2.0);
    let far = max(away, 0.0) / size;
    let at = steps * clamp(0.92 * exp(-far / (0.34 * (1.0 + 0.20 * swell()))) + 0.42 * (own / (0.6 + own) - 0.45), 0.0, 0.98);
    let within = fract(at);
    // (As clean as the screen has it: a px wide.)
    let layer = (floor(at) + smoothstep(0.97, 1.0, within)) / (steps - 1.0);
    let first = u.sound.inks[0].xyz;
    let second = u.sound.inks[1].xyz;
    let low = select(second, first, first.x <= second.x);
    let high = select(first, second, first.x <= second.x);
    let floor_ = deepen(ground, 0.5 * (1.0 - u.sound.middle.w));
    var lab = mix(mix(floor_, low, smoothstep(0.0, 0.55, layer)), high, smoothstep(0.5, 1.0, layer));
    lab.x -= 0.07 * smoothstep(0.55, 0.97, within) * (1.0 - smoothstep(0.97, 1.0, within));
    return lab;
}

// A pane over what is seen through it (OKLab). `lit`: the light under it (linear), which its rim passes on; `sky`: what it mirrors;
// `far`: 0 at the canvas .. 1 well away from it, where its edges shine most.
fn glazed(seen: vec3<f32>, p: Pane, sharp: f32, lit: vec3<f32>, sky: vec3<f32>, lamp: vec2<f32>, far: f32, much: f32) -> vec3<f32> {
    let light = u.sound.middle.w;
    let there = p.cover * much;
    let n = normalize(vec3<f32>(-1.5 * p.leans, 1.0));
    let to_lamp = -dot(p.leans, lamp) / max(length(p.leans), 1e-3);
    // Beside it lies its shade, on the side away from the lamp; inside, its colour is a little fuller.
    var lab = deepen(seen, much * 0.34 * p.shade * (1.0 - 0.6 * light));
    lab = vec3<f32>(lab.x + there * mix(0.050, 0.010, light) * (1.0 - lab.x), lab.yz * (1.0 + 0.14 * there));
    // The rim takes the lamp's light where it faces it, and passes it on at the far side.
    let faces = max(to_lamp, 0.0);
    let passes = max(-to_lamp, 0.0);
    let rim = p.rim * (0.10 + 0.75 * faces * faces + 0.30 * passes * passes);
    let half_ = normalize(vec3<f32>(0.50 * lamp, 1.0));
    let tight = mix(40.0, 180.0, sharp);
    let shine = max(pow(max(dot(n, half_), 0.0), tight) - pow(half_.z, tight), 0.0) * mix(0.12, 0.45, sharp);
    let edge = 1.0 - n.z;
    let hue = lit / max(max(lit.r, max(lit.g, lit.b)), 0.2);
    let above = max(linear(sky), vec3<f32>(0.0));
    let tint = mix(mix(above / max(max(above.r, max(above.g, above.b)), 0.05), vec3<f32>(1.0), 0.45), hue, smoothstep(0.05, 0.5, max(lit.r, max(lit.g, lit.b))));
    let all = there * (tune(K_GLASS_RIM) * mix(0.30, 1.0, far) * ((0.55 * rim + shine) * tint + 0.6 * edge * above) + 0.8 * edge * lit * (1.0 - light));
    let base = max(linear(lab), vec3<f32>(0.0));
    return lab_of(base + (1.0 - min(base, vec3<f32>(1.0))) * (1.0 - exp(-all)));
}
