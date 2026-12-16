@group(0) @binding(0) var source: texture_2d_array<f32>;
@group(0) @binding(1) var atlas: texture_storage_2d_array<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> mp: MipParams;
@group(0) @binding(3) var<storage, read> source_layers: array<u32>;
@group(0) @binding(4) var<storage, read> layers: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    let c = i32(mp.factor / 2u);
    let f = i32(mp.factor);
    let texel = textureLoad(source, vec2<i32>(i32(x) * f + c, i32(y) * f + c), i32(source_layers[tile]), 0);
    textureStore(atlas, vec2<i32>(i32(x), i32(y)), i32(layers[tile]), round(texel * 255.0) / 255.0);
}
