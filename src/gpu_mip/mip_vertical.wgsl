@group(0) @binding(0) var<storage, read> horizontal_pixels: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> reduced_pixels: array<u32>;
@group(0) @binding(2) var<uniform> mp: MipParams;

fn tap(tile: u32, y: u32, x: u32) -> vec4<f32> {
    return horizontal_pixels[tile * mp.src_side * mp.dst_side + y * mp.dst_side + x];
}

fn pack_premultiplied(value: vec4<f32>) -> u32 {
    let c = clamp(value, vec4<f32>(0.0), vec4<f32>(255.0));
    let a = u32(round(c.a));
    let r = min(u32(round(c.r)), a);
    let g = min(u32(round(c.g)), a);
    let b = min(u32(round(c.b)), a);
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let tile = id.z;
    if x >= mp.dst_side || y >= mp.dst_side || tile >= mp.tile_count { return; }
    reduced_pixels[tile * mp.dst_side * mp.dst_side + y * mp.dst_side + x] = pack_premultiplied(lanczos(tile, y, x));
}
