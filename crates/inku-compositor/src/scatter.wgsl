struct Scatter {
    tiles_w: u32,
    tiles_h: u32,
    page: u32,
    tile: i32,
};
struct Chunk {
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    painted: u32,
    spans: u32,
    // How far the span table's x origin is left of x0 (0 = spans relative to the chunk).
    span_shift: i32,
    // Pixels per row of `painted` (a piece of a wider chunk reads its rows).
    stride: u32,
};
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> chunks: array<Chunk>;
@group(0) @binding(2) var<storage, read> table: array<u32>;
@group(0) @binding(3) var<uniform> sc: Scatter;
@group(0) @binding(4) var atlas: texture_storage_2d_array<rgba8unorm, write>;

fn floor_div(a: i32, b: i32) -> i32 {
    return select(a / b, (a - b + 1) / b, a < 0);
}

// Each painted pixel lands in its own tile's source (no border: the merge reads neighbours).
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let c = chunks[id.z];
    let rx = i32(id.x);
    let ry = i32(id.y);
    if rx >= c.w || ry >= c.h { return; }
    let lo = data[c.spans + u32(ry) * 2u];
    let hi = data[c.spans + u32(ry) * 2u + 1u];
    if lo == 0u || hi == 0u { return; }
    let sx = rx + c.span_shift;
    if sx < i32(0xFFFFFFFFu - lo) || sx >= i32(hi) { return; }
    let x = c.x0 + rx;
    let y = c.y0 + ry;
    let tx = floor_div(x, sc.tile);
    let ty = floor_div(y, sc.tile);
    if tx < 0 || ty < 0 || tx >= i32(sc.tiles_w) || ty >= i32(sc.tiles_h) { return; }
    let entry = table[u32(ty) * sc.tiles_w + u32(tx)];
    if entry == 0xFFFFFFFFu || (entry >> 16u) != sc.page { return; }
    let v = data[c.painted + u32(ry) * c.stride + u32(rx)];
    let colour = vec4<f32>(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u), f32(v >> 24u)) / 255.0;
    textureStore(atlas, vec2<i32>(x - tx * sc.tile, y - ty * sc.tile), i32(entry & 0xFFFFu), colour);
}
