struct Params {
    // width, height, canvas x origin, canvas y origin of this chunk's rectangle
    rect: vec4<u32>,
    // straight ink RGB in byte units, brush opacity (0..1)
    ink: vec4<f32>,
    // roundness, hardness, alpha lock (AlphaLock index), unused (flow is per dab)
    shape: vec4<f32>,
    // mask dimension, contour smoothing (0 = pixel-centre coverage), direct mode, erase mode
    flags: vec4<u32>,
    // dab count, BlendMode::ALL index, first dab, canvas width in tiles
    batch: vec4<u32>,
    // first painted word of this chunk, first span word of this chunk, the stroke's rounding seed
    bases: vec4<u32>,
    // canvas position of the dab coordinate origin
    origin: vec4<i32>,
    // aspect, image tip (> 0), grain strength, 1 / grain texel size
    tip: vec4<f32>,
};

struct Dab {
    // dab centre relative to `origin`, half size, kind (0 = upright, 1 = turned, 2 = sweep)
    centre: vec4<f32>,
    // strength, cos, sin, pixel extent (a sweep: strength, first row in `sweep_rows`, row count)
    extra: vec4<f32>,
    // flow, unused
    more: vec4<f32>,
};

// Stroke alpha and pre-stroke pixels, tile-major: slot * 65536 + local_y * 256 + local_x. The
// alpha is 16 bits (0..65535), two pixels to a word (`alpha_at`, `alpha_raise`).
@group(0) @binding(0) var<storage, read_write> alpha_state: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read> base_pixels: array<u32>;
// Composited result of this chunk's rectangle, row-major.
@group(0) @binding(2) var<storage, read_write> painted_pixels: array<u32>;
// Per row: ~min_x and max_x + 1 of pixels whose alpha rose (0 = none).
@group(0) @binding(3) var<storage, read_write> row_spans: array<atomic<u32>>;
// Supersampled R8 brush mask, four texels per word.
@group(0) @binding(4) var<storage, read> mask_words: array<u32>;
@group(0) @binding(5) var<storage, read> dabs: array<Dab>;
@group(0) @binding(6) var<storage, read> tile_table: array<u32>;
// The rows of the sweeps (the steps of hard brushes): per row the pixel spans [x, y) and [z, w)
// relative to `origin`, as `crate::raster` computed them on the CPU.
@group(0) @binding(7) var<storage, read> sweep_rows: array<vec4<i32>>;
@group(0) @binding(8) var<uniform> p: Params;
@group(0) @binding(9) var<uniform> flow_table: array<vec4<f32>, 256>;
// The tip image (`texture::TIP_RES`², R8, four texels per word) and the paper grain
// (`texture::GRAIN_RES`², the same packing).
@group(0) @binding(10) var<storage, read> tip_image: array<u32>;
@group(0) @binding(11) var<storage, read> grain_tex: array<u32>;

var<workgroup> wg_lo: array<atomic<u32>, 16>;
var<workgroup> wg_hi: array<atomic<u32>, 16>;

fn mask_at(x: i32, y: i32, dim: i32) -> f32 {
    if x < 0 || y < 0 || x >= dim || y >= dim {
        return 0.0;
    }
    let i = u32(y) * u32(dim) + u32(x);
    return f32((mask_words[i >> 2u] >> ((i & 3u) * 8u)) & 255u) / 255.0;
}

// The stroke alpha of pixel `at` (see `slot_index`).
fn alpha_at(at: u32) -> u32 {
    return (atomicLoad(&alpha_state[at >> 1u]) >> ((at & 1u) * 16u)) & 0xFFFFu;
}

// Raise pixel `at`'s alpha from `before` to `after`. The other pixel of its word may be raised by
// another thread meanwhile: each adds only its own increase into its own half (alpha only rises
// within a stroke and stays <= 65535, so nothing carries into the other half).
fn alpha_raise(at: u32, before: u32, after: u32) {
    atomicAdd(&alpha_state[at >> 1u], (after - before) << ((at & 1u) * 16u));
}

fn slot_index(gx: u32, gy: u32) -> u32 {
    let slot = tile_table[(gy >> 8u) * p.batch.w + (gx >> 8u)];
    return slot * 65536u + ((gy & 255u) << 8u) + (gx & 255u);
}
