struct Stamp {
    pos: vec4<f32>,
    fp: vec4<i32>,
    sb: vec4<i32>,
    shape: vec4<f32>,
    amounts: vec4<f32>,
    grid: vec4<u32>,
    misc: vec4<u32>,
    canvas: vec4<u32>,
    extra: vec4<f32>,
    org: vec4<f32>,
    ink: vec4<f32>,
    tex: vec4<f32>,
    tip: vec4<f32>,
    turn: vec4<f32>,
    grain: vec4<f32>,
};

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(0) @binding(1) var<storage, read> sel_bits: array<u32>;
@group(0) @binding(2) var<storage, read> tile_table: array<u32>;
@group(0) @binding(3) var<storage, read_write> carry: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> stamps: array<Stamp>;
@group(0) @binding(5) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> scratch: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_px: array<u32>;
// Per tile slot, per pixel: the flattened layers below and above the painted one (bytes,
// premultiplied), when picking up from them (FLAG_SOURCE). See brush/source.rs.
@group(0) @binding(8) var<storage, read> src_px: array<u32>;
// The tip image and the paper grain (gpu_ink::TIP_WGSL).
@group(0) @binding(9) var<storage, read> tip_image: array<u32>;
@group(0) @binding(10) var<storage, read> grain_tex: array<u32>;

const NONE: u32 = 0xFFFFFFFFu;
const ERR_SCALE: f32 = 16384.0;
const SCRATCH_HEAD: u32 = 512u;
const SPAN0: u32 = 16u;
// The mix's stage one runs as `mix_groups` workgroups (`gpu_wet::mix_groups` dispatches as many).
const MIX_GROUPS_MIN: u32 = 16u;
const MIX_GROUPS_MAX: u32 = 256u;

fn mix_groups(n: u32) -> u32 {
    return clamp((n + 511u) / 512u, MIX_GROUPS_MIN, MIX_GROUPS_MAX);
}

var<workgroup> wg_lo: array<atomic<u32>, 16>;
var<workgroup> wg_hi: array<atomic<u32>, 16>;
var<workgroup> red: array<vec4<f32>, 256>;
var<workgroup> redw: array<f32, 256>;

// Every entry point calls this, so every entry point's automatic bind group layout holds all
// eight bindings and one bind group description serves every pipeline.
fn touch_all() -> u32 {
    return arrayLength(&state) + arrayLength(&sel_bits) + arrayLength(&tile_table)
        + arrayLength(&carry) + arrayLength(&stamps) + arrayLength(&ctl)
        + arrayLength(&scratch) + arrayLength(&out_px);
}

fn cur() -> Stamp {
    return stamps[atomicLoad(&ctl[0u])];
}

// ---- pixels ---------------------------------------------------------------------------------------

// First word of a pixel's three-word state, or NONE when its tile is not resident.
fn state_base(gx: u32, gy: u32, tiles_w: u32) -> u32 {
    let slot1 = tile_table[(gy >> 8u) * tiles_w + (gx >> 8u)];
    if slot1 == 0u {
        return NONE;
    }
    return ((slot1 - 1u) * 65536u + ((gy & 255u) << 8u) + (gx & 255u)) * 3u;
}

fn is_selected(gx: u32, gy: u32, tiles_w: u32) -> bool {
    let slot1 = tile_table[(gy >> 8u) * tiles_w + (gx >> 8u)];
    if slot1 == 0u {
        return false;
    }
    let local = ((gy & 255u) << 8u) + (gx & 255u);
    let word = (slot1 - 1u) * 2048u + (local >> 5u);
    return ((sel_bits[word] >> (local & 31u)) & 1u) != 0u;
}

// The exact premultiplied value (0..255 floats) behind a stored pixel: its byte pixel plus the
// rounding error remembered for it.
fn load_exact_at(b: u32) -> vec4<f32> {
    let px = state[b];
    let e1 = bitcast<i32>(state[b + 1u]);
    let e2 = bitcast<i32>(state[b + 2u]);
    let v = vec4<f32>(f32(px & 255u), f32((px >> 8u) & 255u), f32((px >> 16u) & 255u), f32(px >> 24u));
    let err = vec4<f32>(
        f32(extractBits(e1, 0u, 16u)),
        f32(extractBits(e1, 16u, 16u)),
        f32(extractBits(e2, 0u, 16u)),
        f32(extractBits(e2, 16u, 16u))
    );
    return v + err * (1.0 / ERR_SCALE);
}

// Round an exact value to a byte pixel at threshold `t` (blend::pack_at), keep what the rounding
// left over, and report whether the stored byte pixel changed. Colour is never above alpha.
fn store_exact(b: u32, v: vec4<f32>, t: f32) -> bool {
    let a = clamp(floor(v.w + t), 0.0, 255.0);
    let c = clamp(floor(v.xyz + vec3<f32>(t)), vec3<f32>(0.0), vec3<f32>(a));
    let px = u32(c.x) | (u32(c.y) << 8u) | (u32(c.z) << 16u) | (u32(a) << 24u);
    let e = clamp(round((vec4<f32>(v.xyz, v.w) - vec4<f32>(c, a)) * ERR_SCALE), vec4<f32>(-32767.0), vec4<f32>(32767.0));
    let ei = vec4<i32>(e);
    let w1 = (bitcast<u32>(ei.x) & 0xFFFFu) | (bitcast<u32>(ei.y) << 16u);
    let w2 = (bitcast<u32>(ei.z) & 0xFFFFu) | (bitcast<u32>(ei.w) << 16u);
    let old = state[b];
    state[b] = px;
    state[b + 1u] = w1;
    state[b + 2u] = w2;
    return old != px;
}

// ---- mixing spaces (see mix::MixSpace) ----------------------------------------------------------------

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb(c_in: f32) -> f32 {
    let c = clamp(c_in, 0.0, 1.0);
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

// Light and Paint both work in linear light; they differ in how colours mix (mix_work).
fn work_in(s: f32, space: u32) -> f32 {
    return srgb_to_linear(s);
}

fn work_out(v: f32, space: u32) -> f32 {
    return linear_to_srgb(v);
}

// c + (x - c) * t as the space mixes (mix::MixSpace::mix): Paint mixes as paint (pigment.rs).
fn mix_work(c: vec4<f32>, x: vec4<f32>, t: f32, space: u32) -> vec4<f32> {
    if space == 2u {
        return pigment_mix_premul(c, x, t);
    }
    return c + (x - c) * t;
}

// A premultiplied pixel (0..255) as the premultiplied working colour (alpha 0..1).
fn to_work(p: vec4<f32>, space: u32) -> vec4<f32> {
    if space == 0u {
        return p * (1.0 / 255.0);
    }
    if p.w <= 0.0 {
        return vec4<f32>(0.0);
    }
    let af = p.w / 255.0;
    let inv = 1.0 / p.w;
    return vec4<f32>(
        work_in(clamp(p.x * inv, 0.0, 1.0), space) * af,
        work_in(clamp(p.y * inv, 0.0, 1.0), space) * af,
        work_in(clamp(p.z * inv, 0.0, 1.0), space) * af,
        af
    );
}

fn from_work(w: vec4<f32>, space: u32) -> vec4<f32> {
    let a = clamp(w.w, 0.0, 1.0);
    let top = a * 255.0;
    if space == 0u {
        return vec4<f32>(clamp(w.xyz * 255.0, vec3<f32>(0.0), vec3<f32>(top)), top);
    }
    if a <= 1.0e-6 {
        return vec4<f32>(0.0);
    }
    let inv = 1.0 / a;
    return vec4<f32>(
        work_out(w.x * inv, space) * top,
        work_out(w.y * inv, space) * top,
        work_out(w.z * inv, space) * top,
        top
    );
}

// ---- sampling the canvas in the working space -----------------------------------------------------------

fn work_at(x: u32, y: u32, tiles_w: u32, space: u32) -> vec4<f32> {
    let b = state_base(x, y, tiles_w);
    if b == NONE {
        return vec4<f32>(0.0);
    }
    return to_work(load_exact_at(b), space);
}

fn unpack_px(p: u32) -> vec4<f32> {
    return vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u), f32(p >> 24u));
}

// What a pick-up sees at a pixel: the layer, or with FLAG_SOURCE the layer (at its opacity, tex.w)
// between the flattened layers below and above it: source.rs `seen`.
fn seen_at(x: u32, y: u32, s: Stamp) -> vec4<f32> {
    let tw = s.misc.x;
    let space = s.grid.w;
    let layer = work_at(x, y, tw, space);
    if (s.misc.y & 4u) == 0u {
        return layer;
    }
    let slot1 = tile_table[(y >> 8u) * tw + (x >> 8u)];
    if slot1 == 0u {
        return layer;
    }
    let i = (slot1 - 1u) * 131072u + (((y & 255u) << 8u) + (x & 255u)) * 2u;
    let below = to_work(unpack_px(src_px[i]), space);
    let above = to_work(unpack_px(src_px[i + 1u]), space);
    let op = s.tex.w;
    return above + (layer * op + below * (1.0 - layer.w * op)) * (1.0 - above.w);
}

// Bilinear sample of what a pick-up sees at canvas coordinates (u, v), pixel centres at +0.5,
// clamped to the canvas.
fn sample_work(u: f32, v: f32, s: Stamp) -> vec4<f32> {
    let mx = f32(s.canvas.x - 1u);
    let my = f32(s.canvas.y - 1u);
    let fx = clamp(u - 0.5, 0.0, mx);
    let fy = clamp(v - 0.5, 0.0, my);
    let x0 = u32(fx);
    let y0 = u32(fy);
    let x1 = min(x0 + 1u, s.canvas.x - 1u);
    let y1 = min(y0 + 1u, s.canvas.y - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = seen_at(x0, y0, s);
    let b = seen_at(x1, y0, s);
    let c = seen_at(x0, y1, s);
    let d = seen_at(x1, y1, s);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

// The mean of n x n bilinear taps spread over a cell (a cheap box filter).
fn tap_avg(cx: f32, cy: f32, cell: f32, n: u32, s: Stamp) -> vec4<f32> {
    let nf = f32(n);
    var sum = vec4<f32>(0.0);
    for (var b = 0u; b < n; b = b + 1u) {
        let v = cy + ((f32(b) + 0.5) / nf - 0.5) * cell;
        for (var a = 0u; a < n; a = a + 1u) {
            let u = cx + ((f32(a) + 0.5) / nf - 0.5) * cell;
            sum = sum + sample_work(u, v, s);
        }
    }
    return sum / (nf * nf);
}

// ---- the carried grid ---------------------------------------------------------------------------------

fn sample_carry(off: u32, g: u32, u_in: f32, v_in: f32) -> vec4<f32> {
    let u = clamp(u_in, 0.0, f32(g - 1u));
    let v = clamp(v_in, 0.0, f32(g - 1u));
    let x0 = min(u32(u), g - 1u);
    let y0 = min(u32(v), g - 1u);
    let x1 = min(x0 + 1u, g - 1u);
    let y1 = min(y0 + 1u, g - 1u);
    let tx = u - f32(x0);
    let ty = v - f32(y0);
    let a = carry[off + y0 * g + x0];
    let b = carry[off + y0 * g + x1];
    let c = carry[off + y1 * g + x0];
    let d = carry[off + y1 * g + x1];
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

// Coverage of the brush at the centre of grid cell (i, j) (the grid never moves relative to the brush).
// The footprint at (rx, ry) (brush radii from its centre), turned and shaped: wet.rs `tip_at`
// after the turn in `ensure_cell_mask` / `tip::coverage`.
fn stamp_tip(rx: f32, ry: f32, s: Stamp) -> f32 {
    let u = rx * s.tip.x + ry * s.tip.y;
    let v = -rx * s.tip.y + ry * s.tip.x;
    return tip_shape_at(u, v, s.tip.z, s.tip.w, s.shape.y, s.shape.z);
}

fn cell_coverage(i: u32, j: u32, s: Stamp) -> f32 {
    let g = f32(s.grid.y);
    let cell = f32(s.grid.x);
    let hs = s.shape.x * 0.5;
    let rx = ((f32(i) + 0.5) - g * 0.5) * cell / hs;
    let ry = ((f32(j) + 0.5) - g * 0.5) * cell / hs;
    // In the grid's frame: a turned grid leaves the footprint turned by the difference.
    var cs = s.tip.xy;
    if (s.misc.y & 16u) != 0u {
        cs = vec2<f32>(s.tip.x * s.turn.x + s.tip.y * s.turn.y, s.tip.y * s.turn.x - s.tip.x * s.turn.y);
    }
    let u = rx * cs.x + ry * cs.y;
    let v = -rx * cs.y + ry * cs.x;
    return tip_shape_at(u, v, s.tip.z, s.tip.w, s.shape.y, s.shape.z);
}

fn grid_pickup_share(coverage: f32, pickup: f32) -> f32 {
    let m = clamp(coverage, 0.0, 1.0);
    let boost = sqrt(m) * (1.0 - m);
    return clamp(pickup, 0.0, 1.0) * (m + 0.35 * boost);
}

// Centre of grid cell (i, j) on the canvas: the grid's corner is snapped to whole cells (see
// wet::grid_origin), at this stamp (org.xy) or at the previous one (org.zw).
// A cell's centre for a grid cornered at `org`, turned by (cos, sin) `cs` about its centre when
// FLAG_TURNED: wet.rs `cell_at`.
fn cell_at(i: u32, j: u32, org: vec2<f32>, cs: vec2<f32>, s: Stamp) -> vec2<f32> {
    let cell = f32(s.grid.x);
    let local = (vec2<f32>(f32(i), f32(j)) + 0.5) * cell;
    if (s.misc.y & 16u) == 0u {
        return org + local;
    }
    let h = f32(s.grid.y) * cell * 0.5;
    let d = local - vec2<f32>(h, h);
    return org + vec2<f32>(h, h) + vec2<f32>(d.x * cs.x - d.y * cs.y, d.x * cs.y + d.y * cs.x);
}

fn cell_centre(i: u32, j: u32, s: Stamp) -> vec2<f32> {
    return cell_at(i, j, s.org.xy, s.turn.xy, s);
}

fn prev_cell_centre(i: u32, j: u32, s: Stamp) -> vec2<f32> {
    return cell_at(i, j, s.org.zw, s.turn.zw, s);
}

// ---- kernels: the carried paint -----------------------------------------------------------------------

// Resample the carried grid onto a new cell size, both grids centred on the brush.
// grid = (new cell, new g, ..), fp.xy = (old cell, old g), misc.zw = (read, write).
@compute @workgroup_size(16, 16, 1)
fn resample(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let ng = s.grid.y;
    if id.x >= ng || id.y >= ng {
        return;
    }
    let old_cell = f32(s.fp.x);
    let old_g = u32(s.fp.y);
    let new_cell = f32(s.grid.x);
    var oy = ((f32(id.y) + 0.5) - f32(ng) * 0.5) * new_cell;
    var ox = ((f32(id.x) + 0.5) - f32(ng) * 0.5) * new_cell;
    if (s.misc.y & 8u) != 0u {
        // Turned as well (wet.rs `turn_carry`): the new frame is the old one turned by extra.xy.
        let rx = ox * s.extra.x - oy * s.extra.y;
        oy = ox * s.extra.y + oy * s.extra.x;
        ox = rx;
    }
    let v = oy / old_cell + f32(old_g) * 0.5 - 0.5;
    let u = ox / old_cell + f32(old_g) * 0.5 - 0.5;
    carry[s.misc.w + id.y * ng + id.x] = sample_carry(s.misc.z, old_g, u, v);
}

// Smear: the paint moves with the brush and takes fresh paint from the canvas where the brush has
// just been (org.zw), then loads the brush colour (tex.x). With FLAG_INIT every cell is instead
// filled from the canvas under the brush (the pick-up, nothing is painted), then charged with the
// brush colour (tex.x: the touch-down charge).
@compute @workgroup_size(16, 16, 1)
fn smear_update(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let g = s.grid.y;
    if id.x >= g || id.y >= g {
        return;
    }
    let init = (s.misc.y & 2u) != 0u;
    let cell = f32(s.grid.x);
    let taps = clamp(s.grid.x, 1u, 3u);
    var c = carry[s.misc.z + id.y * g + id.x];
    if init {
        let ctr = cell_centre(id.x, id.y, s);
        c = tap_avg(ctr.x, ctr.y, cell, taps, s);
        if s.tex.x > 0.0 {
            c = mix_work(c, s.ink, s.tex.x, s.grid.w);
        }
    } else {
        let m = cell_coverage(id.x, id.y, s);
        if m > 0.0 {
            if s.amounts.y > 0.0 {
                let a = grid_pickup_share(m, s.amounts.y);
                let ctr = prev_cell_centre(id.x, id.y, s);
                let under = tap_avg(ctr.x, ctr.y, cell, taps, s);
                c = mix_work(c, under, a, s.grid.w);
            }
            if s.tex.x > 0.0 {
                c = mix_work(c, s.ink, s.tex.x * m, s.grid.w);
            }
        }
    }
    carry[s.misc.w + id.y * g + id.x] = c;
}

// Mix, stage one: a weighted mean of the canvas under the brush, weighted by coverage and by how far
// ahead (along the direction of travel) each cell is. Each workgroup reduces a stripe: sixteen of
// them up to 8k cells (the order of the sums, so the pixels, as they always were), more for big
// grids (a brush a thousand pixels wide has 120k cells: sixteen workgroups kept most of the GPU
// idle, ~300 us a stamp).
@compute @workgroup_size(256, 1, 1)
fn mix_partial(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = cur();
    let keep = f32(touch_all() & 0u);
    let g = s.grid.y;
    let n = g * g;
    let cell = f32(s.grid.x);
    let hs = s.shape.x * 0.5;
    let taps = clamp(s.grid.x, 1u, 3u);
    var sum = vec4<f32>(keep);
    var tot = 0.0;
    var idx = wid.x * 256u + lid.x;
    loop {
        if idx >= n {
            break;
        }
        let i = idx % g;
        let j = idx / g;
        let m = cell_coverage(i, j, s);
        if m > 0.0 {
            let ctr = cell_centre(i, j, s);
            let t = clamp(((ctr.x - s.pos.x) * s.extra.x + (ctr.y - s.pos.y) * s.extra.y) / hs, -1.0, 1.0);
            let lead = 0.5 + 0.5 * t;
            let w = m * (lead * lead + 0.02);
            sum = sum + tap_avg(ctr.x, ctr.y, cell, taps, s) * w;
            tot = tot + w;
        }
        idx = idx + mix_groups(n) * 256u;
    }
    red[lid.x] = sum;
    redw[lid.x] = tot;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if stride == 0u {
            break;
        }
        if lid.x < stride {
            red[lid.x] = red[lid.x] + red[lid.x + stride];
            redw[lid.x] = redw[lid.x] + redw[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lid.x == 0u {
        scratch[wid.x * 2u] = red[0];
        scratch[wid.x * 2u + 1u] = vec4<f32>(redw[0], 0.0, 0.0, 0.0);
    }
}

// Mix, stage two: combine the stripes and move the carried colour towards the result.
@compute @workgroup_size(1, 1, 1)
fn mix_apply() {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    var sum = vec4<f32>(0.0);
    var tot = 0.0;
    let groups = mix_groups(s.grid.y * s.grid.y);
    for (var k = 0u; k < groups; k = k + 1u) {
        sum = sum + scratch[k * 2u];
        tot = tot + scratch[k * 2u + 1u].x;
    }
    let init = (s.misc.y & 2u) != 0u;
    var c = carry[s.misc.w];
    if tot <= 0.0 {
        if init {
            c = vec4<f32>(0.0);
        }
    } else {
        let tgt = sum / tot;
        var m = s.extra.z;
        if init {
            m = 1.0;
        }
        c = mix_work(c, tgt, m, s.grid.w);
    }
    // The colour load; at the pick-up, the touch-down charge.
    if s.tex.x > 0.0 {
        c = mix_work(c, s.ink, s.tex.x, s.grid.w);
    }
    carry[s.misc.w] = c;
}

// ---- kernels: soften ------------------------------------------------------------------------------------

fn soften_dims(s: Stamp) -> vec2<u32> {
    return vec2<u32>(u32(s.sb.z - s.sb.x), u32(s.sb.w - s.sb.y));
}

@compute @workgroup_size(16, 16, 1)
fn soften_load(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let d = soften_dims(s);
    if id.x >= d.x || id.y >= d.y {
        return;
    }
    let gx = u32(s.sb.x) + id.x;
    let gy = u32(s.sb.y) + id.y;
    scratch[SCRATCH_HEAD + id.y * d.x + id.x] = seen_at(gx, gy, s);
}

// The soften Gaussian (extra.z = sigma, extra.w = taps either side, tex.z = 1 / the sum of its
// weights): wet.rs `gauss`.
fn gauss(k: f32, sigma: f32) -> f32 {
    return exp(-(k * k) / (2.0 * sigma * sigma));
}

// Region A, bilinear at (x, y), clamped to it: wet.rs `bilinear`.
fn soften_bilinear(x: f32, y: f32, d: vec2<u32>) -> vec4<f32> {
    let cx = clamp(x, 0.0, f32(d.x - 1u));
    let cy = clamp(y, 0.0, f32(d.y - 1u));
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, d.x - 1u);
    let y1 = min(y0 + 1u, d.y - 1u);
    let tx = cx - f32(x0);
    let ty = cy - f32(y0);
    let a = scratch[SCRATCH_HEAD + y0 * d.x + x0];
    let b = scratch[SCRATCH_HEAD + y0 * d.x + x1];
    let c = scratch[SCRATCH_HEAD + y1 * d.x + x0];
    let e = scratch[SCRATCH_HEAD + y1 * d.x + x1];
    let top = a + (b - a) * tx;
    let bottom = c + (e - c) * tx;
    return top + (bottom - top) * ty;
}

// Gaussian blur along the rows (region A to region B), clamped at the region's edges. In motion
// mode (tex.y) along the direction of travel (extra.xy) instead: wet.rs `gauss_pass` / `motion_pass`.
@compute @workgroup_size(16, 16, 1)
fn soften_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let d = soften_dims(s);
    if id.x >= d.x || id.y >= d.y {
        return;
    }
    let r = i32(s.extra.w);
    let sigma = s.extra.z;
    let motion = s.tex.y > 0.0;
    var sum = vec4<f32>(0.0);
    for (var k = -r; k <= r; k = k + 1) {
        let wk = gauss(f32(abs(k)), sigma);
        if motion {
            sum = sum + soften_bilinear(f32(id.x) + s.extra.x * f32(k), f32(id.y) + s.extra.y * f32(k), d) * wk;
        } else {
            let x = u32(clamp(i32(id.x) + k, 0, i32(d.x) - 1));
            sum = sum + scratch[SCRATCH_HEAD + id.y * d.x + x] * wk;
        }
    }
    scratch[SCRATCH_HEAD + s.canvas.w + id.y * d.x + id.x] = sum * s.tex.z;
}

// Gaussian blur down the columns (region B back to region A); in motion mode a plain copy back.
@compute @workgroup_size(16, 16, 1)
fn soften_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let d = soften_dims(s);
    if id.x >= d.x || id.y >= d.y {
        return;
    }
    if s.tex.y > 0.0 {
        scratch[SCRATCH_HEAD + id.y * d.x + id.x] = scratch[SCRATCH_HEAD + s.canvas.w + id.y * d.x + id.x];
        return;
    }
    let r = i32(s.extra.w);
    let sigma = s.extra.z;
    var sum = vec4<f32>(0.0);
    for (var k = -r; k <= r; k = k + 1) {
        let y = u32(clamp(i32(id.y) + k, 0, i32(d.y) - 1));
        sum = sum + scratch[SCRATCH_HEAD + s.canvas.w + y * d.x + id.x] * gauss(f32(abs(k)), sigma);
    }
    scratch[SCRATCH_HEAD + id.y * d.x + id.x] = sum * s.tex.z;
}

// ---- kernel: lay the paint down ---------------------------------------------------------------------

fn brush_coverage(gx: u32, gy: u32, s: Stamp) -> f32 {
    let centre = vec2<f32>(s.pos.x, s.pos.y);
    let pc = vec2<f32>(f32(gx) + 0.5, f32(gy) + 0.5);
    let hs = s.shape.x * 0.5;
    if s.shape.y >= 1.0 && s.tip.z >= 1.0 && s.tip.w <= 0.0 {
        let d = length(pc - centre);
        if s.shape.z >= 0.999 {
            return clamp(hs - d + 0.5, 0.0, 1.0);
        }
        let soft = 1.0 / (1.0 - clamp(s.shape.z, 0.0, 0.999));
        return soft_edge((1.0 - d / hs) * soft);
    }
    if s.grain.z <= 0.0 {
        // No contour smoothing: the pixel's centre only (tip::coverage).
        let dl = pc - centre;
        return stamp_tip(dl.x / hs, dl.y / hs, s);
    }
    var sum = 0.0;
    for (var j = 0u; j < 2u; j = j + 1u) {
        for (var i = 0u; i < 2u; i = i + 1u) {
            let off = vec2<f32>(select(-0.25, 0.25, i == 1u), select(-0.25, 0.25, j == 1u));
            let dl = pc + off - centre;
            sum = sum + stamp_tip(dl.x / hs, dl.y / hs, s) * 0.25;
        }
    }
    return sum;
}

// The share of the way to the carried colour that one stamp of spacing e goes where the brush
// covers a pixel with x: 1 - (1 - x * DEPOSIT_MAX)^e.
// x is scaled by DEPOSIT_MAX so the share has no jump at full coverage (see wet::deposit).
const DEPOSIT_MAX: f32 = 0.985;
fn deposit(x_in: f32, e: f32) -> f32 {
    let rem = 1.0 - clamp(x_in, 0.0, 1.0) * DEPOSIT_MAX;
    return 1.0 - pow(rem, e);
}

// Alpha lock (FLAG_ALPHA_LOCK): what the lay-down made, rescaled to the alpha that was there,
// so the layer's shape never changes.
fn lock_alpha(under: vec4<f32>, now: vec4<f32>) -> vec4<f32> {
    if now.w <= 1e-6 {
        return under;
    }
    let k = under.w / now.w;
    return vec4<f32>(now.xyz * k, under.w);
}

@compute @workgroup_size(16, 16, 1)
fn lay(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if lid.x == 0u {
        atomicStore(&wg_lo[lid.y], 0u);
        atomicStore(&wg_hi[lid.y], 0u);
    }
    workgroupBarrier();
    let s = cur();
    let keep = touch_all() & 0u;
    let fw = u32(s.fp.z - s.fp.x);
    let fh = u32(s.fp.w - s.fp.y);
    if id.x < fw && id.y < fh {
        let gx = u32(s.fp.x) + id.x + keep;
        let gy = u32(s.fp.y) + id.y;
        let tw = s.misc.x;
        var selected = true;
        if (s.misc.y & 1u) != 0u {
            selected = is_selected(gx, gy, tw);
        }
        if selected {
            let c = brush_coverage(gx, gy, s) * grain_at(gx, gy, s.grain.x, s.grain.y);
            let share = deposit(s.shape.w * c, s.amounts.x);
            let b = state_base(gx, gy, tw);
            if share > 0.0 && b != NONE {
                let space = s.grid.w;
                let under = to_work(load_exact_at(b), space);
                var carried = vec4<f32>(0.0);
                if s.grid.z == 0u {
                    let g = s.grid.y;
                    let cell = f32(s.grid.x);
                    var u = (f32(gx) + 0.5 - s.org.x) / cell - 0.5;
                    var v = (f32(gy) + 0.5 - s.org.y) / cell - 0.5;
                    if (s.misc.y & 16u) != 0u {
                        // Through the turned grid's frame (wet.rs, the turned lay-down).
                        let h = f32(g) * cell * 0.5;
                        let d = vec2<f32>(f32(gx) + 0.5, f32(gy) + 0.5) - s.org.xy - vec2<f32>(h, h);
                        let l = vec2<f32>(d.x * s.turn.x + d.y * s.turn.y, -d.x * s.turn.y + d.y * s.turn.x);
                        u = (l.x + h) / cell - 0.5;
                        v = (l.y + h) / cell - 0.5;
                    }
                    carried = sample_carry(s.misc.w, g, u, v);
                } else if s.grid.z == 1u {
                    carried = carry[s.misc.w];
                } else {
                    let d = soften_dims(s);
                    carried = scratch[SCRATCH_HEAD + (gy - u32(s.sb.y)) * d.x + (gx - u32(s.sb.x))];
                }
                // Soften spreads the canvas's own paint (an average); the others lay paint on it.
                var now = under + (carried - under) * share;
                if s.grid.z != 2u {
                    now = mix_work(under, carried, share, space);
                }
                if (s.misc.y & 32u) != 0u {
                    now = lock_alpha(under, now);
                }
                if store_exact(b, from_work(now, space), round_threshold(gx, gy, bitcast<u32>(s.grain.w))) {
                    atomicMax(&wg_lo[lid.y], 0xFFFFFFFFu - gx);
                    atomicMax(&wg_hi[lid.y], gx + 1u);
                }
            }
        }
    }
    workgroupBarrier();
    // One global atomic pair per row of the workgroup instead of one per changed pixel.
    if lid.x == 0u && id.y < fh {
        let hi = atomicLoad(&wg_hi[lid.y]);
        if hi != 0u {
            let lo = atomicLoad(&wg_lo[lid.y]);
            let word = SPAN0 + 2u * (u32(s.fp.y) + id.y);
            atomicMax(&ctl[word], lo);
            atomicMax(&ctl[word + 1u], hi);
            // The same span again in the rows changed since the last readback (cleared only by
            // the readback; the spans above are the shown event's, cleared at every gather).
            let since = word + 2u * s.canvas.y;
            atomicMax(&ctl[since], lo);
            atomicMax(&ctl[since + 1u], hi);
        }
    }
}

// ---- kernels: bookkeeping ----------------------------------------------------------------------------

// Move on to the next entry of the stamp table.
@compute @workgroup_size(1, 1, 1)
fn advance() {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    atomicAdd(&ctl[0u], 1u);
}

// Copy the pixels of the rectangle fp, row-major, out of the resident tiles.
@compute @workgroup_size(16, 16, 1)
fn gather_px(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let fw = u32(s.fp.z - s.fp.x);
    let fh = u32(s.fp.w - s.fp.y);
    if id.x >= fw || id.y >= fh {
        return;
    }
    let b = state_base(u32(s.fp.x) + id.x, u32(s.fp.y) + id.y, s.misc.x);
    var px = 0u;
    if b != NONE {
        px = state[b];
    }
    out_px[s.canvas.z + id.y * fw + id.x] = px;
}
