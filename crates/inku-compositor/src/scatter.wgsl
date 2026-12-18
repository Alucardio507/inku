struct Scatter {
    tiles_w: u32,
    tiles_h: u32,
    page: u32,
    tile: i32,
    gutter: i32,
    buf: i32,
    // The canvas size: the pictures of the grid's edge tiles repeat its edge pixels outward.
    canvas_w: i32,
    canvas_h: i32,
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

// Where the picture of tile (tx, ty) repeats the canvas's edge outward (`doc::picture_clamp`):
// x0, y0, x1, y1 in picture coordinates.
fn picture_clamp(tx: i32, ty: i32) -> vec4<i32> {
    let x0 = select(0, sc.gutter, tx == 0);
    let y0 = select(0, sc.gutter, ty == 0);
    let x1 = select(sc.buf, sc.gutter + clamp(sc.canvas_w - tx * sc.tile, 1, sc.tile), tx == i32(sc.tiles_w) - 1);
    let y1 = select(sc.buf, sc.gutter + clamp(sc.canvas_h - ty * sc.tile, 1, sc.tile), ty == i32(sc.tiles_h) - 1);
    return vec4<i32>(x0, y0, x1, y1);
}

fn floor_div(a: i32, b: i32) -> i32 {
    return select(a / b, (a - b + 1) / b, a < 0);
}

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
    let v = data[c.painted + u32(ry) * c.stride + u32(rx)];
    let colour = vec4<f32>(f32(v & 255u), f32((v >> 8u) & 255u), f32((v >> 16u) & 255u), f32(v >> 24u)) / 255.0;
    let x = c.x0 + rx;
    let y = c.y0 + ry;
    let tx0 = max(floor_div(x - sc.gutter, sc.tile), 0);
    let tx1 = min(floor_div(x + sc.gutter, sc.tile), i32(sc.tiles_w) - 1);
    let ty0 = max(floor_div(y - sc.gutter, sc.tile), 0);
    let ty1 = min(floor_div(y + sc.gutter, sc.tile), i32(sc.tiles_h) - 1);
    for (var ty = ty0; ty <= ty1; ty = ty + 1) {
        for (var tx = tx0; tx <= tx1; tx = tx + 1) {
            let entry = table[u32(ty) * sc.tiles_w + u32(tx)];
            if entry == 0xFFFFFFFFu || (entry >> 16u) != sc.page { continue; }
            let lx = x - (tx * sc.tile - sc.gutter);
            let ly = y - (ty * sc.tile - sc.gutter);
            if lx < 0 || ly < 0 || lx >= sc.buf || ly >= sc.buf { continue; }
            // A pixel on the canvas's edge also fills the texels beyond it that repeat it.
            let r = picture_clamp(tx, ty);
            let xa = select(lx, 0, lx == r.x);
            let xb = select(lx, sc.buf - 1, lx == r.z - 1);
            let ya = select(ly, 0, ly == r.y);
            let yb = select(ly, sc.buf - 1, ly == r.w - 1);
            let layer = i32(entry & 0xFFFFu);
            for (var py = ya; py <= yb; py = py + 1) {
                for (var px = xa; px <= xb; px = px + 1) {
                    textureStore(atlas, vec2<i32>(px, py), layer, colour);
                }
            }
        }
    }
}
