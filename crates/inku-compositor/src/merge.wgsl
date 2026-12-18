// The layer merge (see merge.rs): `merge` lays one layer (depth `step.depth`, read from atlas
// page `step.page`) over every job's accumulator, with the CPU's byte maths (`doc::layer_over`);
// `store` writes the accumulators into their target slots on page `step.page`.
struct Job {
    dest: u32,
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    // Texels outside this rectangle (picture coordinates) show the nearest one inside it.
    cx0: i32,
    cy0: i32,
    cx1: i32,
    cy1: i32,
    acc: u32,
    layers: u32,
    count: u32,
};
struct Step {
    depth: u32,
    page: u32,
};
@group(0) @binding(0) var<storage, read> jobs: array<Job>;
// Per job and layer: the slot codes of the 3 x 3 tiles around the job's (row by row), then the
// layer's opacity table (an offset into `luts`, or NO_SLOT at full opacity).
@group(0) @binding(1) var<storage, read> entries: array<u32>;
// 256 bytes per table, four to a word: channel c at `opacity` is byte c.
@group(0) @binding(2) var<storage, read> luts: array<u32>;
@group(0) @binding(3) var<storage, read_write> acc: array<u32>;
@group(0) @binding(4) var<uniform> step: Step;

const NO_SLOT: u32 = 0xFFFFFFFFu;
// (TILE and GUTTER come before this, from inku_doc.)

fn floor_div(a: i32, b: i32) -> i32 {
    return select(a / b, (a - b + 1) / b, a < 0);
}

fn lut(base: u32, c: u32) -> u32 {
    return (luts[base + (c >> 2u)] >> ((c & 3u) * 8u)) & 255u;
}

@group(1) @binding(0) var source: texture_2d_array<f32>;

@compute @workgroup_size(16, 16, 1)
fn merge(@builtin(global_invocation_id) id: vec3<u32>) {
    let job = jobs[id.z];
    if step.depth >= job.count || i32(id.x) >= job.w || i32(id.y) >= job.h { return; }
    let x = clamp(job.x0 + i32(id.x), job.cx0, job.cx1 - 1);
    let y = clamp(job.y0 + i32(id.y), job.cy0, job.cy1 - 1);
    // Where the texel lies relative to the job's tile, and in which of the 3 x 3 tiles.
    let qx = x - GUTTER;
    let qy = y - GUTTER;
    let nx = floor_div(qx, TILE);
    let ny = floor_div(qy, TILE);
    let at = job.layers + step.depth * 10u;
    let code = entries[at + u32((ny + 1) * 3 + nx + 1)];
    if code == NO_SLOT || (code >> 16u) != step.page { return; }
    let texel = textureLoad(source, vec2<i32>(qx - nx * TILE + GUTTER, qy - ny * TILE + GUTTER), i32(code & 0xFFFFu), 0);
    var s = vec4<u32>(round(texel * 255.0));
    let table = entries[at + 9u];
    if table != NO_SLOT {
        s = vec4<u32>(lut(table, s.r), lut(table, s.g), lut(table, s.b), lut(table, s.a));
    }
    if s.a == 0u { return; }
    let i = job.acc + id.y * u32(job.w) + id.x;
    let v = acc[i];
    let d = vec4<u32>(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u);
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
