struct Dims { v: vec4<u32>, s: vec4<u32> }   // v: width, height, radius, 1 for columns; s.x = segment length
@group(0) @binding(0) var<storage, read> src: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec4<f32>>;
@group(0) @binding(2) var<uniform> dims: Dims;

fn load(idx: u32) -> vec4<f32> {
    return src[idx];
}

fn store(idx: u32, v: vec4<f32>) {
    dst[idx] = v;
}

fn at(line: u32, i: i32, n: i32, w: u32, vertical: bool) -> u32 {
    let c = u32(clamp(i, 0, n - 1));
    if (vertical) {
        return c * w + line;
    }
    return line * w + c;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = dims.v.x;
    let h = dims.v.y;
    let r = i32(dims.v.z);
    let vertical = dims.v.w == 1u;
    var n = i32(w);
    var lines = h;
    if (vertical) {
        n = i32(h);
        lines = w;
    }
    let line = gid.x;
    if (line >= lines) { return; }
    let start = i32(gid.y * dims.s.x);
    if (start >= n) { return; }
    let end = min(start + i32(dims.s.x), n);

    let win = f32(2 * r + 1);
    var sum = vec4<f32>(0.0);
    for (var k = start - r; k <= start + r; k = k + 1) {
        sum = sum + load(at(line, k, n, w, vertical));
    }
    for (var i = start; i < end; i = i + 1) {
        store(at(line, i, n, w, vertical), sum / win);
        sum = sum + load(at(line, i + r + 1, n, w, vertical)) - load(at(line, i - r, n, w, vertical));
    }
}
