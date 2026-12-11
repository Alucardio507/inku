@group(0) @binding(0) var<storage, read> source_pixels: array<u32>;
@group(0) @binding(1) var atlas: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> layers: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    let c = mp.factor / 2u;
    let packed = source_pixels[tile * mp.src_side * mp.src_side + (y * mp.factor + c) * mp.src_side + x * mp.factor + c];
    textureStore(atlas, vec2<i32>(i32(x), i32(y)), i32(layers[tile]), texel(packed) / 255.0);
}
