struct Flat {
    w: u32,
    h: u32,
    tile: u32,
    pad: u32,
};
// A tile: its position, and its array layer in the page bound (or CONST: `colour` everywhere).
struct Entry {
    tx: u32,
    ty: u32,
    layer: u32,
    colour: u32,
};
const CONST: u32 = 0xFFFFFFFFu;
@group(0) @binding(0) var<uniform> f: Flat;
@group(0) @binding(1) var<storage, read> entries: array<Entry>;
@group(0) @binding(2) var page: texture_2d_array<f32>;
@group(0) @binding(3) var<storage, read_write> out_px: array<u32>;
@group(0) @binding(4) var<storage, read> in_px: array<u32>;
@group(0) @binding(5) var target_page: texture_storage_2d_array<rgba8unorm, write>;

// The tiles' pixels inside the picture, into the flat buffer (row order, `w` a row).
@compute @workgroup_size(16, 16, 1)
fn gather(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = entries[id.z];
    let x = e.tx * f.tile + id.x;
    let y = e.ty * f.tile + id.y;
    if id.x >= f.tile || id.y >= f.tile || x >= f.w || y >= f.h { return; }
    var v = e.colour;
    if e.layer != CONST {
        v = pack4x8unorm(textureLoad(page, vec2<i32>(id.xy), i32(e.layer), 0));
    }
    out_px[y * f.w + x] = v;
}

// The flat buffer into the tiles (blank past the picture's edge).
@compute @workgroup_size(16, 16, 1)
fn put(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = entries[id.z];
    if id.x >= f.tile || id.y >= f.tile { return; }
    let x = e.tx * f.tile + id.x;
    let y = e.ty * f.tile + id.y;
    var v = 0u;
    if x < f.w && y < f.h {
        v = in_px[y * f.w + x];
    }
    textureStore(target_page, vec2<i32>(id.xy), i32(e.layer), unpack4x8unorm(v));
}
