// What the GPU-only effects (`only.rs`) share: their uniforms, bindings and small helpers.
struct Op {
    head: vec4<u32>,   // x = per effect, y = width, z = height, w = pixel count (or a band's end)
    g: vec4<u32>,      // per effect
    f: array<vec4<f32>, 6>,   // per effect; f5 of the gridded ones: (columns, rows, cell px, first row of a band)
    c: array<vec4<f32>, 8>,
}
// The layer's pixels (premultiplied), followed by its smaller mip levels when the effect has them.
@group(0) @binding(0) var<storage, read> mips: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> op: Op;
// Each mip level: (offset in `mips`, width, height, 0). Level 0 is the layer itself.
@group(0) @binding(3) var<storage, read> levels: array<vec4<u32>>;

const TAU: f32 = 6.28318530717958647692;
const PI: f32 = 3.14159265358979323846;

fn pixel_index(gid: vec3<u32>, nwg: vec3<u32>) -> u32 {
    return gid.x + gid.y * nwg.x * 256u;
}

// A hash as a point in the unit disc.
fn disc(h0: u32, h1: u32) -> vec2<f32> {
    let r = sqrt(unit(h0));
    let a = unit(h1) * TAU;
    return vec2<f32>(cos(a), sin(a)) * r;
}
