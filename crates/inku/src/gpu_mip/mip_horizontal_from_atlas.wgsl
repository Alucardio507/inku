@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var<storage, read_write> horizontal_pixels: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> source_layers: array<u32>;

fn tap(tile: u32, x: u32, y: u32) -> vec4<f32> {
    return round(textureLoad(source, vec2<i32>(i32(x), i32(y)), i32(source_layers[tile]), 0) * 255.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.src_side || tile >= mp.tile_count { return; }
    horizontal_pixels[tile * mp.src_side * mp.dst_side + y * mp.dst_side + x] = lanczos(tile, x, y);
}
