@group(0) @binding(0) var<storage, read> horizontal_pixels: array<vec4<f32>>;
@group(0) @binding(1) var atlas: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> layers: array<u32>;

fn tap(tile: u32, y: u32, x: u32) -> vec4<f32> {
    return horizontal_pixels[tile * mp.src_side * mp.dst_side + y * mp.dst_side + x];
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    let value = clamp(lanczos(tile, y, x), vec4<f32>(0.0), vec4<f32>(255.0));
    let a = round(value.a);
    let rgb = min(round(value.rgb), vec3<f32>(a));
    textureStore(atlas, vec2<i32>(i32(x), i32(y)), i32(layers[tile]), vec4<f32>(rgb, a) / 255.0);
}
