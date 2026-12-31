// The lens the sounding background is looked at through (lens.rs), over the finished picture (`fs_scene`): what gives light leaves
// a trail that goes on flowing outwards, glows, and what is out of focus goes soft. Over it now and then (over.rs): rays, a shock.
// All of it in linear light.
@group(2) @binding(0) var scene_: texture_2d<f32>;  // the picture as shown (sRGB), and how far out of focus each px is, 0..1
@group(2) @binding(1) var light_: texture_2d<f32>;  // what gives light in it, times how much
@group(2) @binding(2) var trail_: texture_2d<f32>;  // the trails: the last frame's, then this one's
@group(2) @binding(3) var half_: texture_2d<f32>;   // the picture, half as large
@group(2) @binding(4) var from_: texture_2d<f32>;   // what is made smaller again
@group(2) @binding(5) var discs_: texture_2d<f32>;  // the picture out of focus
@group(2) @binding(6) var glow0: texture_2d<f32>;
@group(2) @binding(7) var glow1: texture_2d<f32>;
@group(2) @binding(8) var glow2: texture_2d<f32>;
@group(2) @binding(9) var glow3: texture_2d<f32>;
@group(2) @binding(10) var streaks_: texture_2d<f32>;

fn window_() -> vec2<f32> {
    return u.a.xy * u.c.xy;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((max(c, vec3<f32>(0.0)) + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}

struct Scene {
    @location(0) colour: vec4<f32>,
    @location(1) light: vec4<f32>,
};

@fragment
fn fs_scene(@builtin(position) pos: vec4<f32>) -> Scene {
    let v = sounding(pos.xy);
    return Scene(vec4<f32>(v.colour, v.blur), v.light);
}

// Where a place of the world was on the screen in the last frame, 0..1 (the view may have moved): what belongs to the canvas, and is as
// large as the zoom makes it.
fn was_at(s: vec2<f32>) -> vec2<f32> {
    return was_on_screen((s / u.c.z + u.d.xy) * u.was.z);
}

// (`p`: from the corner of the drawing, in px of that frame's world.)
fn was_on_screen(p: vec2<f32>) -> vec2<f32> {
    let v = p - u.was.xy * u.was.z - 0.5 * window_();
    return 0.5 + vec2<f32>(u.was_m.x * v.x + u.was_m.y * v.y, u.was_m.z * v.x + u.was_m.w * v.y) / window_();
}

// Where to look a place up in the last frame's picture, and how much what is there counts (z). Past its edge it goes on mirrored and
// fades out: ended there, the old window would stand in the new one as a square whenever the view moves far at once.
fn carried(uv: vec2<f32>) -> vec3<f32> {
    let past = max(-uv, uv - 1.0);
    let known = 1.0 - smoothstep(0.0, 0.5, max(past.x, past.y));
    return vec3<f32>(1.0 - abs(1.0 - abs(uv)), select(0.0, known, u.was.z > 0.0));
}

fn trail_was(s: vec2<f32>) -> vec4<f32> {
    let at = carried(was_at(s));
    return textureSampleLevel(trail_, smoothly, at.xy, 0.0) * at.z;
}

@fragment
fn fs_trail(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy / vec2<f32>(textureDimensions(trail_));
    let fresh = textureSampleLevel(light_, smoothly, uv, 0.0);
    if u.was.z <= 0.0 {
        return fresh * 0.1;
    }
    let dt = a_frame();
    let s = world(uv * window_());
    let size = u.sound.middle.z;
    let on = s - u.sound.middle.xy;
    // It flows outwards as everything does, with the currents of the fluid, and in a storm about the canvas.
    let rate = dt * (0.16 + 0.22 * u.sound.fire.x + 0.25 * swell() + 0.4 * wildly() * u.sound.hit.x);
    let aside = dt * (0.5 * size * textureSampleLevel(flow_, fluidly, fluid_uv(s), 0.0).xy + vec2<f32>(-on.y, on.x) * 0.5 * u.sound.storm.x);
    // (Red runs ahead of blue: a trail comes apart into its colours.)
    let part = tune(K_LENS_TRAIL_PARTS) * (1.0 - 0.9 * min(u.sound.over[0].w, 1.0));
    let r = trail_was(s - on * rate * (1.0 + part) - aside);
    let g = trail_was(s - on * rate - aside);
    let b = trail_was(s - on * rate * (1.0 - part) - aside);
    let lasts = max(tune(K_LENS_TRAIL_LASTS), 0.02) * (1.0 + 3.0 * u.sound.over[0].w);
    let left = exp(-dt / lasts);
    // (With the shutter left open all of it adds up.)
    return min(vec4<f32>(r.r, g.g, b.b, g.a) * left + fresh * (1.0 - left) * (1.0 + 2.0 * u.sound.over[0].w), vec4<f32>(3.0));
}

struct Half {
    @location(0) picture: vec4<f32>,
    @location(1) glow: vec4<f32>,
};

@fragment
fn fs_half(@builtin(position) pos: vec4<f32>) -> Half {
    let px = 1.0 / vec2<f32>(textureDimensions(scene_));
    let uv = pos.xy * 2.0 * px;
    let v = textureSampleLevel(scene_, smoothly, uv, 0.0);
    let light = textureSampleLevel(light_, smoothly, uv, 0.0);
    // (The brightest lights are brighter than a screen can show: in focus nobody sees it, spread over a disc it tells.)
    let peak = smoothstep(0.7, 1.5, max(light.r, max(light.g, light.b))) * (1.0 - u.sound.middle.w) * smoothstep(0.08, 0.40, v.a);
    return Half(vec4<f32>(to_linear(v.rgb) + tune(K_LENS_BRIGHT) * peak * light.rgb, v.a), light + 0.5 * textureSampleLevel(trail_, smoothly, uv, 0.0));
}

@fragment
fn fs_smaller(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = 1.0 / vec2<f32>(textureDimensions(from_));
    let uv = pos.xy * 2.0 * px;
    var all = 0.25 * textureSampleLevel(from_, smoothly, uv, 0.0);
    for (var i = 0; i < 4; i++) {
        let to = vec2<f32>(f32(i % 2) * 2.0 - 1.0, f32(i / 2) * 2.0 - 1.0);
        all += 0.1875 * textureSampleLevel(from_, smoothly, uv + 1.5 * to * px, 0.0);
    }
    return all;
}

// How wide what is wholly out of focus is spread (px). (The lens opens when it is focused anew.)
fn widest() -> f32 {
    return tune(K_LENS_BLUR) * u.sound.middle.z * (1.0 + 3.0 * u.sound.over[1].x);
}

// What is out of focus: every point spread over the lens's opening, six blades, rounded; towards the window's corners the tube cuts it to
// an oval. All light is only shared out, so what is ordinary turns soft and only what is far brighter than the screen (`fs_half`) is
// still seen as a disc. (Taps along a sunflower's spiral, each counted where its own disc reaches here.)
@fragment
fn fs_discs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy / vec2<f32>(textureDimensions(half_));
    let own = textureSampleLevel(half_, smoothly, uv, 0.0);
    let wide = widest();
    if wide < 0.5 || canvas_distance(world(uv * window_())) < -UNSEEN - 0.1 * wide {
        return own;
    }
    let from_mid = (uv - 0.5) * window_();
    let way = from_mid / max(length(from_mid), 1.0);
    let corner = length(from_mid) / length(0.5 * window_());
    let oval = 1.0 - 0.35 * corner * corner;
    var all = vec4<f32>(own.rgb, 1.0) * 0.6;
    for (var i = 0; i < 144; i++) {
        let r = sqrt((f32(i) + 0.5) / 144.0);
        if r > own.a + 0.35 {
            break; // (from here on none reaches: `reach` below)
        }
        let a = f32(i) * 2.3999632;
        let blade = fract(a / 1.0471976) * 1.0471976 - 0.5235988;
        let v = r * mix(1.0, 0.866 / cos(blade), 0.6) * vec2<f32>(cos(a), sin(a));
        let at = v - way * dot(v, way) * (1.0 - oval);
        let c = textureSampleLevel(half_, smoothly, uv + at * wide / window_(), 0.0);
        // (What is behind does not run over what is sharp before it.)
        let reach = min(c.a, own.a + 0.25);
        all += vec4<f32>(c.rgb, 1.0) * smoothstep(r - 0.10, r + 0.04, reach) * smoothstep(0.02, 0.12, c.a) / max(c.a * c.a, 0.03);
    }
    return vec4<f32>(all.rgb / all.a, 1.0);
}

// Rays: the light on the way from the canvas's middle to here, each a little behind the next. (w: how much of it there is, as with all light.)
@fragment
fn fs_streaks(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy / vec2<f32>(textureDimensions(glow0));
    let rays = u.sound.over[0].x;
    var out = vec4<f32>(0.0);
    if rays > 0.003 {
        let mid = on_screen(u.sound.middle.xy) / window_();
        var all = vec4<f32>(0.0);
        for (var i = 0; i < 56; i++) {
            let back = (f32(i) + 0.5) / 56.0;
            all += textureSampleLevel(glow1, smoothly, mix(uv, mid, 0.62 * back), 0.0) * (1.0 - back) * (1.0 - back);
        }
        let size = u.sound.middle.z;
        let on = world(uv * window_()) - u.sound.middle.xy;
        // (They turn slowly, and are not all as strong.)
        let turn = atan2(on.x, on.y);
        let shafts = 0.65 + 0.35 * sin(turn * 9.0 + u.sound.air.w) * sin(turn * 14.0 - 0.6 * u.sound.air.w);
        out += rays * 0.16 * (0.8 + 0.3 * swell()) * shafts * smoothstep(0.02, 0.25, length(on) / size) * all;
    }
    return out;
}

// A small picture without its px showing.
fn softly(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
    let px = 0.75 / vec2<f32>(textureDimensions(t));
    return 0.25 * (textureSampleLevel(t, smoothly, uv + px, 0.0) + textureSampleLevel(t, smoothly, uv - px, 0.0)
        + textureSampleLevel(t, smoothly, uv + vec2<f32>(px.x, -px.y), 0.0) + textureSampleLevel(t, smoothly, uv + vec2<f32>(-px.x, px.y), 0.0));
}

// Light that is faint is the deeper side of its own colour, as embers are: a faint yellow over the dark would be olive.
fn ember(light: vec4<f32>) -> vec4<f32> {
    let most = max(light.r, max(light.g, light.b));
    let pure = light.rgb / max(most, 1e-4);
    let deep = pure * pure;
    return vec4<f32>(light.rgb * mix(deep, vec3<f32>(1.0), smoothstep(0.1, 1.2, most)), light.a);
}

fn in_focus(uv: vec2<f32>) -> vec3<f32> {
    let v = textureSampleLevel(scene_, smoothly, uv, 0.0);
    if v.a * widest() <= 0.4 {
        return to_linear(v.rgb);
    }
    // (Smoothed by half of what lies between two of its taps: none of them shows by itself.)
    var blurred = vec3<f32>(0.0);
    for (var i = 0; i < 8; i++) {
        let a = 2.39996 * f32(i);
        blurred += 0.125 * textureSampleLevel(discs_, smoothly, uv + 0.09 * widest() * sqrt((f32(i) + 0.5) / 8.0) * vec2<f32>(cos(a), sin(a)) / window_(), 0.0).rgb;
    }
    return mix(to_linear(v.rgb), blurred, smoothstep(0.4, 2.0, v.a * widest()));
}

@fragment
fn fs_lens(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let uv = pos.xy / u.a.xy;
    let s = world(uv * window_());
    let d = canvas_distance(s);
    let paper = u.sound.middle.w;
    let share = min(u.sound.how.x, 1.0);
    if d < -8.0 || u.sound.figure.w > 0.0 {
        return vec4<f32>(textureSampleLevel(scene_, smoothly, uv, 0.0).rgb, 1.0); // (under the canvas; one of `stage::VIEWS`)
    }
    // A shock runs out through all of it: a ring of glass, blue bent further than red.
    let ring = (loosened(s, max(d, 0.0)).x / u.sound.middle.z - u.sound.over[1].y) / 0.07;
    let steep = ring * exp(-ring * ring) * u.sound.over[1].z * smoothstep(0.0, 90.0, d);
    let on = uv * window_() - on_screen(u.sound.middle.xy);
    let shock = -0.085 * u.sound.middle.z * steep * on / max(length(on), 1.0) / window_();
    // The lens parts the colours towards its border, more at a kick. (Nothing is fetched from under the canvas.)
    let mid = uv - 0.5;
    let part = mid * dot(mid, mid) * tune(K_LENS_CHROMA) * (1.0 + 0.5 * swell() + 1.5 * wildly() * u.sound.hit.x) * share * smoothstep(0.0, 60.0, d);
    var c = vec3<f32>(in_focus(uv + part + 0.75 * shock).r, in_focus(uv + shock).g, in_focus(uv - part + 1.25 * shock).b);
    let glow = tune(K_LENS_GLOW) * (0.30 * softly(glow0, uv) + 0.45 * softly(glow1, uv) + 0.60 * softly(glow2, uv) + 0.75 * softly(glow3, uv));
    // (Left standing it would add up to a haze: what there is all round counts for nothing then.)
    let lies = 0.9 * min(u.sound.over[0].w, 1.0) * softly(glow3, uv);
    let trail = (tune(K_LENS_TRAILS) + 0.9 * u.sound.over[0].w) * max(softly(trail_, uv + shock) - lies, vec4<f32>(0.0));
    let all = ember(max(glow + trail - 0.03, vec4<f32>(0.0)) + softly(streaks_, uv) + 0.22 * u.sound.over[1].z * exp(-ring * ring) * smoothstep(0.0, 90.0, d) * vec4<f32>(max(linear(u.sound.inks[2].xyz), vec3<f32>(0.0)), 1.0)) * share * smoothstep(-4.0, 24.0, d);
    // (Light on a dark ground; paper has none to give: there it is a tint.)
    let lit = all.rgb / (1.0 + 0.6 * max(all.r, max(all.g, all.b)));
    let light = c + lit * (1.0 - 0.75 * c);
    let tint = mix(c, all.rgb / max(all.a, 1e-4), min(0.55 * all.a, 0.45));
    c = mix(light, tint, paper);
    // (The screen has 256 steps of each colour: rounded as it is a slow gradient would show them as bands. So each px is rounded up as often
    // as it is near the next step. Only here, once: more of it is noise.)
    return vec4<f32>(to_srgb(c) + (grain(pos.xy) - 0.5) * tune(K_ALL_DITHER) / 255.0, 1.0);
}
