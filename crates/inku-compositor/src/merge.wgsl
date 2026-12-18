// The layer merge (see merge.rs): `merge` lays one layer (depth `step.depth`, its sources read
// from source page `step.page`) over every job's accumulator, with the CPU's byte maths
// (`doc::layer_over`); `store` writes the accumulators into their target slots on page
// `step.page`. TILE and GUTTER are prepended by merge.rs.
struct Job {
    dest: u32,
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    acc: u32,
    layers: u32,
    count: u32,
    // The tile position, and the canvas size (the picture repeats the canvas's edge outward).
    tx: i32,
    ty: i32,
    canvas_w: i32,
    canvas_h: i32,
};
struct Step {
    depth: u32,
    page: u32,
    // 1: this step also lays the depth's one-colour sources (each depth has one such step).
    consts: u32,
    pad: u32,
};
@group(0) @binding(0) var<storage, read> jobs: array<Job>;
// Per job and layer: the codes of its sources around the position (3 x 3, row by row; a slot:
// page << 16 | layer; one colour: CONST | where it is in `luts`; NO_SLOT: blank), then its
// opacity table (an offset into `luts`, or NO_SLOT at full opacity).
@group(0) @binding(1) var<storage, read> entries: array<u32>;
// 256 bytes per table, four to a word: channel c at the layer's opacity is byte c. The
// one-colour sources' colours follow.
@group(0) @binding(2) var<storage, read> luts: array<u32>;
@group(0) @binding(3) var<storage, read_write> acc: array<u32>;
@group(0) @binding(4) var<uniform> step: Step;

const NO_SLOT: u32 = 0xFFFFFFFFu;
const CONST: u32 = 0x80000000u;

fn lut(base: u32, c: u32) -> u32 {
    return (luts[base + (c >> 2u)] >> ((c & 3u) * 8u)) & 255u;
}

fn unpack(v: u32) -> vec4<u32> {
    return vec4<u32>(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u);
}

@group(1) @binding(0) var source: texture_2d_array<f32>;

@compute @workgroup_size(16, 16, 1)
fn merge(@builtin(global_invocation_id) id: vec3<u32>) {
    let job = jobs[id.z];
    if step.depth >= job.count || i32(id.x) >= job.w || i32(id.y) >= job.h { return; }
    // The canvas pixel this texel of the picture shows, and which of the 3 x 3 sources holds
    // it. The edge tiles' pictures repeat the canvas's edge outward (`doc::picture_clamp`);
    // other pictures show their neighbours' pixels as they are, past the canvas's end too.
    let tiles = vec2<i32>((job.canvas_w + TILE - 1) / TILE, (job.canvas_h + TILE - 1) / TILE);
    var cx = job.tx * TILE - GUTTER + job.x0 + i32(id.x);
    var cy = job.ty * TILE - GUTTER + job.y0 + i32(id.y);
    if job.tx == 0 { cx = max(cx, 0); }
    if job.ty == 0 { cy = max(cy, 0); }
    if job.tx == tiles.x - 1 { cx = min(cx, job.canvas_w - 1); }
    if job.ty == tiles.y - 1 { cy = min(cy, job.canvas_h - 1); }
    let nx = cx / TILE - job.tx + 1;
    let ny = cy / TILE - job.ty + 1;
    let at = job.layers + step.depth * 10u;
    let code = entries[at + u32(ny * 3 + nx)];
    if code == NO_SLOT { return; }
    var s: vec4<u32>;
    if (code & CONST) != 0u {
        if step.consts == 0u { return; }
        s = unpack(luts[code & ~CONST]);
    } else {
        if (code >> 16u) != step.page { return; }
        let local = vec2<i32>(cx - (job.tx + nx - 1) * TILE, cy - (job.ty + ny - 1) * TILE);
        s = vec4<u32>(round(textureLoad(source, local, i32(code & 0xFFFFu), 0) * 255.0));
    }
    let table = entries[at + 9u];
    if table != NO_SLOT {
        s = vec4<u32>(lut(table, s.r), lut(table, s.g), lut(table, s.b), lut(table, s.a));
    }
    if s.a == 0u { return; }
    let i = job.acc + id.y * u32(job.w) + id.x;
    let d = unpack(acc[i]);
    let o = min(s + (d * (255u - s.a) + 127u) / 255u, vec4<u32>(255u));
    acc[i] = o.r | (o.g << 8u) | (o.b << 16u) | (o.a << 24u);
}

@group(1) @binding(1) var target_page: texture_storage_2d_array<rgba8unorm, write>;

@compute @workgroup_size(16, 16, 1)
fn store(@builtin(global_invocation_id) id: vec3<u32>) {
    let job = jobs[id.z];
    if (job.dest >> 16u) != step.page || i32(id.x) >= job.w || i32(id.y) >= job.h { return; }
    let v = acc[job.acc + id.y * u32(job.w) + id.x];
    let colour = vec4<f32>(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u), f32(v >> 24u)) / 255.0;
    textureStore(target_page, vec2<i32>(job.x0 + i32(id.x), job.y0 + i32(id.y)), i32(job.dest & 0xFFFFu), colour);
}
