//! The Blend tool on the GPU.
//!
//! The CPU engine (`wet::Smudge`) reads a float working region from the document, stamps on it,
//! rounds it and writes it back, for every batch of every pointer event. This engine keeps the whole
//! stroke on the device instead:
//!
//!   * The pixels the stroke touches live in sparse, GPU-resident tile slots (`state`, three words
//!     per pixel: the stored byte pixel and the rounding error the Blend tool remembers for it, as
//!     two packed 16-bit pairs; the same idea as `wet::Leftovers`, but with 1/16384 of a level of
//!     precision so even the faintest smudge keeps building up). A tile is uploaded once per stroke,
//!     the first time a stamp reads or writes it.
//!   * The paint the brush carries (`carry`, the grid of cells) never leaves the device. Sliding it
//!     back along the brush, exchanging paint with the canvas, resampling it when pressure resizes
//!     the brush, and laying it down are compute kernels working on resident data.
//!   * Every stamp of a pointer event is encoded into ONE compute pass and ONE submit. The stamps are
//!     sequential by nature (each reads what the previous one wrote), so each is a few dispatches
//!     that wgpu orders with barriers; a tiny `advance` kernel moves a cursor through the per-stamp
//!     parameter table, so the CPU never talks to the GPU between two stamps.
//!   * One synchronisation per submit: the union rectangle the stamps touched is gathered into a
//!     linear buffer together with a per-row span of changed pixels, and only that comes back. The
//!     document stays the authoritative, undoable store: spans are written with `Doc::write_row`.
//!
//! Everything the CPU engine decides from geometry alone (stamp positions, pickup shares, slide)
//! is still decided on the CPU and uploaded as plain numbers; only what depends on pixels runs on
//! the device. The CPU engine remains the reference and the fallback.

use std::{borrow::Cow, sync::Arc};

use bytemuck::{Pod, Zeroable};

use crate::{
    doc::Doc,
    brush::gpu_ink::{BrushOutput, OutputChunk},
    gpu::GpuContext,
    gpu_readback::Collect,
    gpu_readback::Readbacks,
    gpu_util::storage_entry,
    raster::IRect,
};
use super::source::PickupSource;

/// Bytes of resident state per tile slot: 256 x 256 pixels x 3 words.
const TILE: usize = 256;
const TILE_PIXELS: usize = TILE * TILE;
const STATE_SLOT_BYTES: u64 = (TILE_PIXELS * 3 * 4) as u64;
const SEL_SLOT_WORDS: usize = TILE_PIXELS / 32;
const SEL_SLOT_BYTES: u64 = (SEL_SLOT_WORDS * 4) as u64;
/// Bytes per tile slot of the layers around (`source::PickupSource`): two words per pixel, the
/// flattened picture below and the one above.
const SRC_SLOT_BYTES: u64 = (TILE_PIXELS * 2 * 4) as u64;
const NO_SLOT: u32 = u32::MAX;
const INITIAL_SLOTS: u32 = 8;

/// Largest carried grid (cells across). `wet::cell_for` keeps GPU grids at
/// `GRID_TARGET + 1` cells or fewer (checked at compile time there).
pub(crate) const MAX_G: u32 = 388;
/// Cells in one half of the carry buffer (the grid is double-buffered: slide reads one, writes the other).
pub(crate) const CARRY_HALF: u32 = MAX_G * MAX_G;
/// Scratch layout in `vec4`s: a small head for reduction partials, then two equal regions.
const SCRATCH_HEAD: u32 = 32;
/// First word of the per-row spans in `ctl` (word 0 is the stamp cursor).
const SPAN0: u32 = 16;

// ---- operations of a job ------------------------------------------------------------------------

/// Resample the carried grid onto a new cell size (the brush was resized by pressure).
pub(crate) const OP_RESAMPLE: u32 = 1;
/// Slide the carried grid back along the brush and/or exchange paint with the canvas (Smear).
/// With `FLAG_INIT` it instead fills every cell from the canvas (the pick-up).
pub(crate) const OP_SMEAR_UPDATE: u32 = 2;
/// Move the single carried colour towards the canvas ahead of the brush (Mix).
pub(crate) const OP_MIX: u32 = 4;
/// Blur the footprint region into scratch (Soften).
pub(crate) const OP_SOFTEN: u32 = 8;
/// Lay the carried paint down through the brush.
pub(crate) const OP_LAY: u32 = 16;

/// `GpuStamp::misc[1]` bits.
pub(crate) const FLAG_SELECTION: u32 = 1;
pub(crate) const FLAG_INIT: u32 = 2;
/// Pick-ups read what is seen through the layers around (`src_px`, `seen_at`); `tex.w` is the
/// painted layer's opacity.
pub(crate) const FLAG_SOURCE: u32 = 4;
/// A resample turns the grid as well, by the angle whose cos and sin are `extra.xy`.
pub(crate) const FLAG_ROTATE: u32 = 8;
/// The carried grid is turned (`turn`: the stroke's smear follows it): cell centres and the
/// lay-down go through its frame.
pub(crate) const FLAG_TURNED: u32 = 16;

/// One entry of the per-stamp parameter table. The WGSL `Stamp` struct has exactly this layout.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuStamp {
    /// Stamp centre (canvas px), and how far the brush moved since the previous stamp.
    pub pos: [f32; 4],
    /// Footprint: the canvas pixels the brush touches (clipped).
    pub fp: [i32; 4],
    /// Soften: the region the blur is made for (footprint plus its radius, clipped).
    pub sb: [i32; 4],
    /// Brush size (px), roundness, hardness, strength (the opacity setting).
    pub shape: [f32; 4],
    /// Stamp spacing in brush sizes, pickup share, slide in cells (x, y).
    pub amounts: [f32; 4],
    /// Canvas px per cell, cells across, kind (0 smear, 1 mix, 2 soften), space (0 standard, 1 light, 2 paint).
    pub grid: [u32; 4],
    /// Canvas width in tiles (engine fills), flags, carry cell to read from, carry cell to write to.
    pub misc: [u32; 4],
    /// Canvas width, height, first word of this stamp's gather output, scratch region size (engine fills).
    pub canvas: [u32; 4],
    /// Mix: direction x, y of travel, mix share; Soften: direction x, y, sigma, taps either side.
    pub extra: [f32; 4],
    /// The carried grid's top-left corner (canvas px, whole cells) at this stamp and at the
    /// previous one (where Smear takes fresh paint from).
    pub org: [f32; 4],
    /// The brush colour in the mixing space (premultiplied).
    pub ink: [f32; 4],
    /// x: share of the brush colour loaded into the carried paint; y: Soften along the direction
    /// only (motion blur); z: Soften, 1 / the sum of the Gaussian's weights; w: the painted
    /// layer's opacity, with `FLAG_SOURCE` (engine fills).
    pub tex: [f32; 4],
    /// The footprint: cos and sin of the angle it is turned by, its aspect, an image tip (> 0).
    pub tip: [f32; 4],
    /// The carried grid's turn (with `FLAG_TURNED`): cos and sin of its angle now and at the
    /// previous stamp (wet.rs `carry_angle`).
    pub turn: [f32; 4],
    /// Paper grain: strength, 1 / texel size (canvas px); z: contour smoothing (> 0: four
    /// samples per pixel, else its centre, as `tip::coverage`); w: the stroke's rounding seed
    /// (`blend::threshold`), its u32 bits.
    pub grain: [f32; 4],
}

/// One stamp (or pick-up, or resample) and the dispatches it needs.
#[derive(Clone, Copy)]
pub(crate) struct Job {
    pub stamp: GpuStamp,
    pub ops: u32,
    /// The canvas region whose pixels the job reads (must be resident).
    pub read: IRect,
}

// ---- shader ---------------------------------------------------------------------------------------

const SMUDGE_WGSL: &str = r#"
struct Stamp {
    pos: vec4<f32>,
    fp: vec4<i32>,
    sb: vec4<i32>,
    shape: vec4<f32>,
    amounts: vec4<f32>,
    grid: vec4<u32>,
    misc: vec4<u32>,
    canvas: vec4<u32>,
    extra: vec4<f32>,
    org: vec4<f32>,
    ink: vec4<f32>,
    tex: vec4<f32>,
    tip: vec4<f32>,
    turn: vec4<f32>,
    grain: vec4<f32>,
};

@group(0) @binding(0) var<storage, read_write> state: array<u32>;
@group(0) @binding(1) var<storage, read> sel_bits: array<u32>;
@group(0) @binding(2) var<storage, read> tile_table: array<u32>;
@group(0) @binding(3) var<storage, read_write> carry: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> stamps: array<Stamp>;
@group(0) @binding(5) var<storage, read_write> ctl: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> scratch: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> out_px: array<u32>;
// Per tile slot, per pixel: the flattened layers below and above the painted one (bytes,
// premultiplied), when picking up from them (FLAG_SOURCE). See brush/source.rs.
@group(0) @binding(8) var<storage, read> src_px: array<u32>;
// The tip image and the paper grain (gpu_ink::TIP_WGSL).
@group(0) @binding(9) var<storage, read> tip_image: array<u32>;
@group(0) @binding(10) var<storage, read> grain_tex: array<u32>;

const NONE: u32 = 0xFFFFFFFFu;
const ERR_SCALE: f32 = 16384.0;
const SCRATCH_HEAD: u32 = 32u;
const SPAN0: u32 = 16u;
const MIX_GROUPS: u32 = 16u;

var<workgroup> wg_lo: array<atomic<u32>, 16>;
var<workgroup> wg_hi: array<atomic<u32>, 16>;
var<workgroup> red: array<vec4<f32>, 256>;
var<workgroup> redw: array<f32, 256>;

// Every entry point calls this, so every entry point's automatic bind group layout holds all
// eight bindings and one bind group description serves every pipeline.
fn touch_all() -> u32 {
    return arrayLength(&state) + arrayLength(&sel_bits) + arrayLength(&tile_table)
        + arrayLength(&carry) + arrayLength(&stamps) + arrayLength(&ctl)
        + arrayLength(&scratch) + arrayLength(&out_px);
}

fn cur() -> Stamp {
    return stamps[atomicLoad(&ctl[0u])];
}

// ---- pixels ---------------------------------------------------------------------------------------

// First word of a pixel's three-word state, or NONE when its tile is not resident.
fn state_base(gx: u32, gy: u32, tiles_w: u32) -> u32 {
    let slot1 = tile_table[(gy >> 8u) * tiles_w + (gx >> 8u)];
    if slot1 == 0u {
        return NONE;
    }
    return ((slot1 - 1u) * 65536u + ((gy & 255u) << 8u) + (gx & 255u)) * 3u;
}

fn is_selected(gx: u32, gy: u32, tiles_w: u32) -> bool {
    let slot1 = tile_table[(gy >> 8u) * tiles_w + (gx >> 8u)];
    if slot1 == 0u {
        return false;
    }
    let local = ((gy & 255u) << 8u) + (gx & 255u);
    let word = (slot1 - 1u) * 2048u + (local >> 5u);
    return ((sel_bits[word] >> (local & 31u)) & 1u) != 0u;
}

// The exact premultiplied value (0..255 floats) behind a stored pixel: its byte pixel plus the
// rounding error remembered for it.
fn load_exact_at(b: u32) -> vec4<f32> {
    let px = state[b];
    let e1 = bitcast<i32>(state[b + 1u]);
    let e2 = bitcast<i32>(state[b + 2u]);
    let v = vec4<f32>(f32(px & 255u), f32((px >> 8u) & 255u), f32((px >> 16u) & 255u), f32(px >> 24u));
    let err = vec4<f32>(
        f32(extractBits(e1, 0u, 16u)),
        f32(extractBits(e1, 16u, 16u)),
        f32(extractBits(e2, 0u, 16u)),
        f32(extractBits(e2, 16u, 16u))
    );
    return v + err * (1.0 / ERR_SCALE);
}

// Round an exact value to a byte pixel at threshold `t` (blend::pack_at), keep what the rounding
// left over, and report whether the stored byte pixel changed. Colour is never above alpha.
fn store_exact(b: u32, v: vec4<f32>, t: f32) -> bool {
    let a = clamp(floor(v.w + t), 0.0, 255.0);
    let c = clamp(floor(v.xyz + vec3<f32>(t)), vec3<f32>(0.0), vec3<f32>(a));
    let px = u32(c.x) | (u32(c.y) << 8u) | (u32(c.z) << 16u) | (u32(a) << 24u);
    let e = clamp(round((vec4<f32>(v.xyz, v.w) - vec4<f32>(c, a)) * ERR_SCALE), vec4<f32>(-32767.0), vec4<f32>(32767.0));
    let ei = vec4<i32>(e);
    let w1 = (bitcast<u32>(ei.x) & 0xFFFFu) | (bitcast<u32>(ei.y) << 16u);
    let w2 = (bitcast<u32>(ei.z) & 0xFFFFu) | (bitcast<u32>(ei.w) << 16u);
    let old = state[b];
    state[b] = px;
    state[b + 1u] = w1;
    state[b + 2u] = w2;
    return old != px;
}

// ---- mixing spaces (see mix::MixSpace) ----------------------------------------------------------------

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn linear_to_srgb(c_in: f32) -> f32 {
    let c = clamp(c_in, 0.0, 1.0);
    if c <= 0.0031308 {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

// Light and Paint both work in linear light; they differ in how colours mix (mix_work).
fn work_in(s: f32, space: u32) -> f32 {
    return srgb_to_linear(s);
}

fn work_out(v: f32, space: u32) -> f32 {
    return linear_to_srgb(v);
}

// c + (x - c) * t as the space mixes (mix::MixSpace::mix): Paint mixes as paint (pigment.rs).
fn mix_work(c: vec4<f32>, x: vec4<f32>, t: f32, space: u32) -> vec4<f32> {
    if space == 2u {
        return pigment_mix_premul(c, x, t);
    }
    return c + (x - c) * t;
}

// A premultiplied pixel (0..255) as the premultiplied working colour (alpha 0..1).
fn to_work(p: vec4<f32>, space: u32) -> vec4<f32> {
    if space == 0u {
        return p * (1.0 / 255.0);
    }
    if p.w <= 0.0 {
        return vec4<f32>(0.0);
    }
    let af = p.w / 255.0;
    let inv = 1.0 / p.w;
    return vec4<f32>(
        work_in(clamp(p.x * inv, 0.0, 1.0), space) * af,
        work_in(clamp(p.y * inv, 0.0, 1.0), space) * af,
        work_in(clamp(p.z * inv, 0.0, 1.0), space) * af,
        af
    );
}

fn from_work(w: vec4<f32>, space: u32) -> vec4<f32> {
    let a = clamp(w.w, 0.0, 1.0);
    let top = a * 255.0;
    if space == 0u {
        return vec4<f32>(clamp(w.xyz * 255.0, vec3<f32>(0.0), vec3<f32>(top)), top);
    }
    if a <= 1.0e-6 {
        return vec4<f32>(0.0);
    }
    let inv = 1.0 / a;
    return vec4<f32>(
        work_out(w.x * inv, space) * top,
        work_out(w.y * inv, space) * top,
        work_out(w.z * inv, space) * top,
        top
    );
}

// ---- sampling the canvas in the working space -----------------------------------------------------------

fn work_at(x: u32, y: u32, tiles_w: u32, space: u32) -> vec4<f32> {
    let b = state_base(x, y, tiles_w);
    if b == NONE {
        return vec4<f32>(0.0);
    }
    return to_work(load_exact_at(b), space);
}

fn unpack_px(p: u32) -> vec4<f32> {
    return vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u), f32(p >> 24u));
}

// What a pick-up sees at a pixel: the layer, or with FLAG_SOURCE the layer (at its opacity, tex.w)
// between the flattened layers below and above it: source.rs `seen`.
fn seen_at(x: u32, y: u32, s: Stamp) -> vec4<f32> {
    let tw = s.misc.x;
    let space = s.grid.w;
    let layer = work_at(x, y, tw, space);
    if (s.misc.y & 4u) == 0u {
        return layer;
    }
    let slot1 = tile_table[(y >> 8u) * tw + (x >> 8u)];
    if slot1 == 0u {
        return layer;
    }
    let i = (slot1 - 1u) * 131072u + (((y & 255u) << 8u) + (x & 255u)) * 2u;
    let below = to_work(unpack_px(src_px[i]), space);
    let above = to_work(unpack_px(src_px[i + 1u]), space);
    let op = s.tex.w;
    return above + (layer * op + below * (1.0 - layer.w * op)) * (1.0 - above.w);
}

// Bilinear sample of what a pick-up sees at canvas coordinates (u, v), pixel centres at +0.5,
// clamped to the canvas.
fn sample_work(u: f32, v: f32, s: Stamp) -> vec4<f32> {
    let mx = f32(s.canvas.x - 1u);
    let my = f32(s.canvas.y - 1u);
    let fx = clamp(u - 0.5, 0.0, mx);
    let fy = clamp(v - 0.5, 0.0, my);
    let x0 = u32(fx);
    let y0 = u32(fy);
    let x1 = min(x0 + 1u, s.canvas.x - 1u);
    let y1 = min(y0 + 1u, s.canvas.y - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let a = seen_at(x0, y0, s);
    let b = seen_at(x1, y0, s);
    let c = seen_at(x0, y1, s);
    let d = seen_at(x1, y1, s);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

// The mean of n x n bilinear taps spread over a cell (a cheap box filter).
fn tap_avg(cx: f32, cy: f32, cell: f32, n: u32, s: Stamp) -> vec4<f32> {
    let nf = f32(n);
    var sum = vec4<f32>(0.0);
    for (var b = 0u; b < n; b = b + 1u) {
        let v = cy + ((f32(b) + 0.5) / nf - 0.5) * cell;
        for (var a = 0u; a < n; a = a + 1u) {
            let u = cx + ((f32(a) + 0.5) / nf - 0.5) * cell;
            sum = sum + sample_work(u, v, s);
        }
    }
    return sum / (nf * nf);
}

// ---- the carried grid ---------------------------------------------------------------------------------

fn sample_carry(off: u32, g: u32, u_in: f32, v_in: f32) -> vec4<f32> {
    let u = clamp(u_in, 0.0, f32(g - 1u));
    let v = clamp(v_in, 0.0, f32(g - 1u));
    let x0 = min(u32(u), g - 1u);
    let y0 = min(u32(v), g - 1u);
    let x1 = min(x0 + 1u, g - 1u);
    let y1 = min(y0 + 1u, g - 1u);
    let tx = u - f32(x0);
    let ty = v - f32(y0);
    let a = carry[off + y0 * g + x0];
    let b = carry[off + y0 * g + x1];
    let c = carry[off + y1 * g + x0];
    let d = carry[off + y1 * g + x1];
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    return top + (bottom - top) * ty;
}

// Coverage of the brush at the centre of grid cell (i, j) (the grid never moves relative to the brush).
// The footprint at (rx, ry) (brush radii from its centre), turned and shaped: wet.rs `tip_at`
// after the turn in `ensure_cell_mask` / `tip::coverage`.
fn stamp_tip(rx: f32, ry: f32, s: Stamp) -> f32 {
    let u = rx * s.tip.x + ry * s.tip.y;
    let v = -rx * s.tip.y + ry * s.tip.x;
    return tip_shape_at(u, v, s.tip.z, s.tip.w, s.shape.y, s.shape.z);
}

fn cell_coverage(i: u32, j: u32, s: Stamp) -> f32 {
    let g = f32(s.grid.y);
    let cell = f32(s.grid.x);
    let hs = s.shape.x * 0.5;
    let rx = ((f32(i) + 0.5) - g * 0.5) * cell / hs;
    let ry = ((f32(j) + 0.5) - g * 0.5) * cell / hs;
    // In the grid's frame: a turned grid leaves the footprint turned by the difference.
    var cs = s.tip.xy;
    if (s.misc.y & 16u) != 0u {
        cs = vec2<f32>(s.tip.x * s.turn.x + s.tip.y * s.turn.y, s.tip.y * s.turn.x - s.tip.x * s.turn.y);
    }
    let u = rx * cs.x + ry * cs.y;
    let v = -rx * cs.y + ry * cs.x;
    return tip_shape_at(u, v, s.tip.z, s.tip.w, s.shape.y, s.shape.z);
}

fn grid_pickup_share(coverage: f32, pickup: f32) -> f32 {
    let m = clamp(coverage, 0.0, 1.0);
    let boost = sqrt(m) * (1.0 - m);
    return clamp(pickup, 0.0, 1.0) * (m + 0.35 * boost);
}

// Centre of grid cell (i, j) on the canvas: the grid's corner is snapped to whole cells (see
// wet::grid_origin), at this stamp (org.xy) or at the previous one (org.zw).
// A cell's centre for a grid cornered at `org`, turned by (cos, sin) `cs` about its centre when
// FLAG_TURNED: wet.rs `cell_at`.
fn cell_at(i: u32, j: u32, org: vec2<f32>, cs: vec2<f32>, s: Stamp) -> vec2<f32> {
    let cell = f32(s.grid.x);
    let local = (vec2<f32>(f32(i), f32(j)) + 0.5) * cell;
    if (s.misc.y & 16u) == 0u {
        return org + local;
    }
    let h = f32(s.grid.y) * cell * 0.5;
    let d = local - vec2<f32>(h, h);
    return org + vec2<f32>(h, h) + vec2<f32>(d.x * cs.x - d.y * cs.y, d.x * cs.y + d.y * cs.x);
}

fn cell_centre(i: u32, j: u32, s: Stamp) -> vec2<f32> {
    return cell_at(i, j, s.org.xy, s.turn.xy, s);
}

fn prev_cell_centre(i: u32, j: u32, s: Stamp) -> vec2<f32> {
    return cell_at(i, j, s.org.zw, s.turn.zw, s);
}

// ---- kernels: the carried paint -----------------------------------------------------------------------

// Resample the carried grid onto a new cell size, both grids centred on the brush.
// grid = (new cell, new g, ..), fp.xy = (old cell, old g), misc.zw = (read, write).
@compute @workgroup_size(16, 16, 1)
fn resample(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let ng = s.grid.y;
    if id.x >= ng || id.y >= ng {
        return;
    }
    let old_cell = f32(s.fp.x);
    let old_g = u32(s.fp.y);
    let new_cell = f32(s.grid.x);
    var oy = ((f32(id.y) + 0.5) - f32(ng) * 0.5) * new_cell;
    var ox = ((f32(id.x) + 0.5) - f32(ng) * 0.5) * new_cell;
    if (s.misc.y & 8u) != 0u {
        // Turned as well (wet.rs `turn_carry`): the new frame is the old one turned by extra.xy.
        let rx = ox * s.extra.x - oy * s.extra.y;
        oy = ox * s.extra.y + oy * s.extra.x;
        ox = rx;
    }
    let v = oy / old_cell + f32(old_g) * 0.5 - 0.5;
    let u = ox / old_cell + f32(old_g) * 0.5 - 0.5;
    carry[s.misc.w + id.y * ng + id.x] = sample_carry(s.misc.z, old_g, u, v);
}

// Smear: the paint moves with the brush and takes fresh paint from the canvas where the brush has
// just been (org.zw), then loads the brush colour (tex.x). With FLAG_INIT every cell is instead
// filled from the canvas under the brush (the pick-up, nothing is painted), then charged with the
// brush colour (tex.x: the touch-down charge).
@compute @workgroup_size(16, 16, 1)
fn smear_update(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let g = s.grid.y;
    if id.x >= g || id.y >= g {
        return;
    }
    let init = (s.misc.y & 2u) != 0u;
    let cell = f32(s.grid.x);
    let taps = clamp(s.grid.x, 1u, 3u);
    var c = carry[s.misc.z + id.y * g + id.x];
    if init {
        let ctr = cell_centre(id.x, id.y, s);
        c = tap_avg(ctr.x, ctr.y, cell, taps, s);
        if s.tex.x > 0.0 {
            c = mix_work(c, s.ink, s.tex.x, s.grid.w);
        }
    } else {
        let m = cell_coverage(id.x, id.y, s);
        if m > 0.0 {
            if s.amounts.y > 0.0 {
                let a = grid_pickup_share(m, s.amounts.y);
                let ctr = prev_cell_centre(id.x, id.y, s);
                let under = tap_avg(ctr.x, ctr.y, cell, taps, s);
                c = mix_work(c, under, a, s.grid.w);
            }
            if s.tex.x > 0.0 {
                c = mix_work(c, s.ink, s.tex.x * m, s.grid.w);
            }
        }
    }
    carry[s.misc.w + id.y * g + id.x] = c;
}

// Mix, stage one: a weighted mean of the canvas under the brush, weighted by coverage and by how far
// ahead (along the direction of travel) each cell is. Sixteen workgroups each reduce a stripe.
@compute @workgroup_size(256, 1, 1)
fn mix_partial(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = cur();
    let keep = f32(touch_all() & 0u);
    let g = s.grid.y;
    let n = g * g;
    let cell = f32(s.grid.x);
    let hs = s.shape.x * 0.5;
    let taps = clamp(s.grid.x, 1u, 3u);
    var sum = vec4<f32>(keep);
    var tot = 0.0;
    var idx = wid.x * 256u + lid.x;
    loop {
        if idx >= n {
            break;
        }
        let i = idx % g;
        let j = idx / g;
        let m = cell_coverage(i, j, s);
        if m > 0.0 {
            let ctr = cell_centre(i, j, s);
            let t = clamp(((ctr.x - s.pos.x) * s.extra.x + (ctr.y - s.pos.y) * s.extra.y) / hs, -1.0, 1.0);
            let lead = 0.5 + 0.5 * t;
            let w = m * (lead * lead + 0.02);
            sum = sum + tap_avg(ctr.x, ctr.y, cell, taps, s) * w;
            tot = tot + w;
        }
        idx = idx + MIX_GROUPS * 256u;
    }
    red[lid.x] = sum;
    redw[lid.x] = tot;
    workgroupBarrier();
    var stride = 128u;
    loop {
        if stride == 0u {
            break;
        }
        if lid.x < stride {
            red[lid.x] = red[lid.x] + red[lid.x + stride];
            redw[lid.x] = redw[lid.x] + redw[lid.x + stride];
        }
        workgroupBarrier();
        stride = stride >> 1u;
    }
    if lid.x == 0u {
        scratch[wid.x * 2u] = red[0];
        scratch[wid.x * 2u + 1u] = vec4<f32>(redw[0], 0.0, 0.0, 0.0);
    }
}

// Mix, stage two: combine the stripes and move the carried colour towards the result.
@compute @workgroup_size(1, 1, 1)
fn mix_apply() {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    var sum = vec4<f32>(0.0);
    var tot = 0.0;
    for (var k = 0u; k < MIX_GROUPS; k = k + 1u) {
        sum = sum + scratch[k * 2u];
        tot = tot + scratch[k * 2u + 1u].x;
    }
    let init = (s.misc.y & 2u) != 0u;
    var c = carry[s.misc.w];
    if tot <= 0.0 {
        if init {
            c = vec4<f32>(0.0);
        }
    } else {
        let tgt = sum / tot;
        var m = s.extra.z;
        if init {
            m = 1.0;
        }
        c = mix_work(c, tgt, m, s.grid.w);
    }
    // The colour load; at the pick-up, the touch-down charge.
    if s.tex.x > 0.0 {
        c = mix_work(c, s.ink, s.tex.x, s.grid.w);
    }
    carry[s.misc.w] = c;
}

// ---- kernels: soften ------------------------------------------------------------------------------------

fn soften_dims(s: Stamp) -> vec2<u32> {
    return vec2<u32>(u32(s.sb.z - s.sb.x), u32(s.sb.w - s.sb.y));
}

@compute @workgroup_size(16, 16, 1)
fn soften_load(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let d = soften_dims(s);
    if id.x >= d.x || id.y >= d.y {
        return;
    }
    let gx = u32(s.sb.x) + id.x;
    let gy = u32(s.sb.y) + id.y;
    scratch[SCRATCH_HEAD + id.y * d.x + id.x] = seen_at(gx, gy, s);
}

// The soften Gaussian (extra.z = sigma, extra.w = taps either side, tex.z = 1 / the sum of its
// weights): wet.rs `gauss`.
fn gauss(k: f32, sigma: f32) -> f32 {
    return exp(-(k * k) / (2.0 * sigma * sigma));
}

// Region A, bilinear at (x, y), clamped to it: wet.rs `bilinear`.
fn soften_bilinear(x: f32, y: f32, d: vec2<u32>) -> vec4<f32> {
    let cx = clamp(x, 0.0, f32(d.x - 1u));
    let cy = clamp(y, 0.0, f32(d.y - 1u));
    let x0 = u32(floor(cx));
    let y0 = u32(floor(cy));
    let x1 = min(x0 + 1u, d.x - 1u);
    let y1 = min(y0 + 1u, d.y - 1u);
    let tx = cx - f32(x0);
    let ty = cy - f32(y0);
    let a = scratch[SCRATCH_HEAD + y0 * d.x + x0];
    let b = scratch[SCRATCH_HEAD + y0 * d.x + x1];
    let c = scratch[SCRATCH_HEAD + y1 * d.x + x0];
    let e = scratch[SCRATCH_HEAD + y1 * d.x + x1];
    let top = a + (b - a) * tx;
    let bottom = c + (e - c) * tx;
    return top + (bottom - top) * ty;
}

// Gaussian blur along the rows (region A to region B), clamped at the region's edges. In motion
// mode (tex.y) along the direction of travel (extra.xy) instead: wet.rs `gauss_pass` / `motion_pass`.
@compute @workgroup_size(16, 16, 1)
fn soften_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let d = soften_dims(s);
    if id.x >= d.x || id.y >= d.y {
        return;
    }
    let r = i32(s.extra.w);
    let sigma = s.extra.z;
    let motion = s.tex.y > 0.0;
    var sum = vec4<f32>(0.0);
    for (var k = -r; k <= r; k = k + 1) {
        let wk = gauss(f32(abs(k)), sigma);
        if motion {
            sum = sum + soften_bilinear(f32(id.x) + s.extra.x * f32(k), f32(id.y) + s.extra.y * f32(k), d) * wk;
        } else {
            let x = u32(clamp(i32(id.x) + k, 0, i32(d.x) - 1));
            sum = sum + scratch[SCRATCH_HEAD + id.y * d.x + x] * wk;
        }
    }
    scratch[SCRATCH_HEAD + s.canvas.w + id.y * d.x + id.x] = sum * s.tex.z;
}

// Gaussian blur down the columns (region B back to region A); in motion mode a plain copy back.
@compute @workgroup_size(16, 16, 1)
fn soften_v(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let d = soften_dims(s);
    if id.x >= d.x || id.y >= d.y {
        return;
    }
    if s.tex.y > 0.0 {
        scratch[SCRATCH_HEAD + id.y * d.x + id.x] = scratch[SCRATCH_HEAD + s.canvas.w + id.y * d.x + id.x];
        return;
    }
    let r = i32(s.extra.w);
    let sigma = s.extra.z;
    var sum = vec4<f32>(0.0);
    for (var k = -r; k <= r; k = k + 1) {
        let y = u32(clamp(i32(id.y) + k, 0, i32(d.y) - 1));
        sum = sum + scratch[SCRATCH_HEAD + s.canvas.w + y * d.x + id.x] * gauss(f32(abs(k)), sigma);
    }
    scratch[SCRATCH_HEAD + id.y * d.x + id.x] = sum * s.tex.z;
}

// ---- kernel: lay the paint down ---------------------------------------------------------------------

fn brush_coverage(gx: u32, gy: u32, s: Stamp) -> f32 {
    let centre = vec2<f32>(s.pos.x, s.pos.y);
    let pc = vec2<f32>(f32(gx) + 0.5, f32(gy) + 0.5);
    let hs = s.shape.x * 0.5;
    if s.shape.y >= 1.0 && s.tip.z >= 1.0 && s.tip.w <= 0.0 {
        let d = length(pc - centre);
        if s.shape.z >= 0.999 {
            return clamp(hs - d + 0.5, 0.0, 1.0);
        }
        let soft = 1.0 / (1.0 - clamp(s.shape.z, 0.0, 0.999));
        return soft_edge((1.0 - d / hs) * soft);
    }
    if s.grain.z <= 0.0 {
        // No contour smoothing: the pixel's centre only (tip::coverage).
        let dl = pc - centre;
        return stamp_tip(dl.x / hs, dl.y / hs, s);
    }
    var sum = 0.0;
    for (var j = 0u; j < 2u; j = j + 1u) {
        for (var i = 0u; i < 2u; i = i + 1u) {
            let off = vec2<f32>(select(-0.25, 0.25, i == 1u), select(-0.25, 0.25, j == 1u));
            let dl = pc + off - centre;
            sum = sum + stamp_tip(dl.x / hs, dl.y / hs, s) * 0.25;
        }
    }
    return sum;
}

// The share of the way to the carried colour that one stamp of spacing e goes where the brush
// covers a pixel with x: 1 - (1 - x * DEPOSIT_MAX)^e.
// x is scaled by DEPOSIT_MAX so the share has no jump at full coverage (see wet::deposit).
const DEPOSIT_MAX: f32 = 0.985;
fn deposit(x_in: f32, e: f32) -> f32 {
    let rem = 1.0 - clamp(x_in, 0.0, 1.0) * DEPOSIT_MAX;
    return 1.0 - pow(rem, e);
}

@compute @workgroup_size(16, 16, 1)
fn lay(@builtin(global_invocation_id) id: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    if lid.x == 0u {
        atomicStore(&wg_lo[lid.y], 0u);
        atomicStore(&wg_hi[lid.y], 0u);
    }
    workgroupBarrier();
    let s = cur();
    let keep = touch_all() & 0u;
    let fw = u32(s.fp.z - s.fp.x);
    let fh = u32(s.fp.w - s.fp.y);
    if id.x < fw && id.y < fh {
        let gx = u32(s.fp.x) + id.x + keep;
        let gy = u32(s.fp.y) + id.y;
        let tw = s.misc.x;
        var selected = true;
        if (s.misc.y & 1u) != 0u {
            selected = is_selected(gx, gy, tw);
        }
        if selected {
            let c = brush_coverage(gx, gy, s) * grain_at(gx, gy, s.grain.x, s.grain.y);
            let share = deposit(s.shape.w * c, s.amounts.x);
            let b = state_base(gx, gy, tw);
            if share > 0.0 && b != NONE {
                let space = s.grid.w;
                let under = to_work(load_exact_at(b), space);
                var carried = vec4<f32>(0.0);
                if s.grid.z == 0u {
                    let g = s.grid.y;
                    let cell = f32(s.grid.x);
                    var u = (f32(gx) + 0.5 - s.org.x) / cell - 0.5;
                    var v = (f32(gy) + 0.5 - s.org.y) / cell - 0.5;
                    if (s.misc.y & 16u) != 0u {
                        // Through the turned grid's frame (wet.rs, the turned lay-down).
                        let h = f32(g) * cell * 0.5;
                        let d = vec2<f32>(f32(gx) + 0.5, f32(gy) + 0.5) - s.org.xy - vec2<f32>(h, h);
                        let l = vec2<f32>(d.x * s.turn.x + d.y * s.turn.y, -d.x * s.turn.y + d.y * s.turn.x);
                        u = (l.x + h) / cell - 0.5;
                        v = (l.y + h) / cell - 0.5;
                    }
                    carried = sample_carry(s.misc.w, g, u, v);
                } else if s.grid.z == 1u {
                    carried = carry[s.misc.w];
                } else {
                    let d = soften_dims(s);
                    carried = scratch[SCRATCH_HEAD + (gy - u32(s.sb.y)) * d.x + (gx - u32(s.sb.x))];
                }
                // Soften spreads the canvas's own paint (an average); the others lay paint on it.
                var now = under + (carried - under) * share;
                if s.grid.z != 2u {
                    now = mix_work(under, carried, share, space);
                }
                if store_exact(b, from_work(now, space), round_threshold(gx, gy, bitcast<u32>(s.grain.w))) {
                    atomicMax(&wg_lo[lid.y], 0xFFFFFFFFu - gx);
                    atomicMax(&wg_hi[lid.y], gx + 1u);
                }
            }
        }
    }
    workgroupBarrier();
    // One global atomic pair per row of the workgroup instead of one per changed pixel.
    if lid.x == 0u && id.y < fh {
        let hi = atomicLoad(&wg_hi[lid.y]);
        if hi != 0u {
            let word = SPAN0 + 2u * (u32(s.fp.y) + id.y);
            atomicMax(&ctl[word], atomicLoad(&wg_lo[lid.y]));
            atomicMax(&ctl[word + 1u], hi);
        }
    }
}

// ---- kernels: bookkeeping ----------------------------------------------------------------------------

// Move on to the next entry of the stamp table.
@compute @workgroup_size(1, 1, 1)
fn advance() {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    atomicAdd(&ctl[0u], 1u);
}

// Copy the pixels of the rectangle fp, row-major, out of the resident tiles.
@compute @workgroup_size(16, 16, 1)
fn gather_px(@builtin(global_invocation_id) id: vec3<u32>) {
    if touch_all() == 0xFFFFFFFFu {
        return;
    }
    let s = cur();
    let fw = u32(s.fp.z - s.fp.x);
    let fh = u32(s.fp.w - s.fp.y);
    if id.x >= fw || id.y >= fh {
        return;
    }
    let b = state_base(u32(s.fp.x) + id.x, u32(s.fp.y) + id.y, s.misc.x);
    var px = 0u;
    if b != NONE {
        px = state[b];
    }
    out_px[s.canvas.z + id.y * fw + id.x] = px;
}
"#;

fn shader_source() -> String {
    [crate::brush::gpu_ink::COVERAGE_WGSL, crate::brush::gpu_ink::TIP_WGSL, &crate::brush::pigment::wgsl(), crate::blend::THRESHOLD_WGSL, SMUDGE_WGSL].concat()
}

// ---- pipelines (built once, on the device-init thread) -----------------------------------------------------

const K_RESAMPLE: usize = 0;
const K_SMEAR: usize = 1;
const K_MIX_PARTIAL: usize = 2;
const K_MIX_APPLY: usize = 3;
const K_SOFT_LOAD: usize = 4;
const K_SOFT_H: usize = 5;
const K_SOFT_V: usize = 6;
const K_LAY: usize = 7;
const K_ADVANCE: usize = 8;
const K_GATHER: usize = 9;
const ENTRIES: [&str; 10] =
    ["resample", "smear_update", "mix_partial", "mix_apply", "soften_load", "soften_h", "soften_v", "lay", "advance", "gather_px"];

pub(crate) struct Pipelines {
    pipes: Vec<wgpu::ComputePipeline>,
    /// The one bind group layout every kernel shares (so a pass binds its resources once and
    /// then only switches kernels: two calls per dispatch instead of three).
    layout: wgpu::BindGroupLayout,
}

impl Pipelines {
    /// None (with a note on stderr) if the shader or pipelines do not validate on this device; the
    /// Blend tool then keeps using its CPU engine.
    pub(crate) fn new(device: &wgpu::Device) -> Option<Self> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku blend tool WGSL"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source())),
        });
        let storage = |binding: u32, read_only: bool| storage_entry(binding, wgpu::ShaderStages::COMPUTE, read_only);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku blend bindings"),
            entries: &[
                storage(0, false),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                storage(8, true),
                storage(9, true),
                storage(10, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku blend pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipes: Vec<wgpu::ComputePipeline> = ENTRIES
            .iter()
            .map(|&name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        if let Some(error) = pollster::block_on(scope.pop()) {
            crate::log::warn(format!("GPU blend shaders failed to validate ({error}); the Blend tool stays on the CPU"));
            return None;
        }
        Some(Self { pipes, layout })
    }
}

// ---- the per-stroke engine ---------------------------------------------------------------------------------------

fn buf(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false })
}

const STORAGE_RW: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);

fn groups(n: u32) -> u32 {
    n.div_ceil(16)
}

pub(crate) struct SmudgeGpu {
    ctx: Arc<GpuContext>,
    w: i32,
    h: i32,
    tiles_w: u32,
    sel_active: bool,
    /// The layers around the painted one, when picking up from them (`src`, one slot per tile).
    source: Option<Arc<PickupSource>>,
    /// Canvas tile -> resident slot.
    slot_of: Vec<u32>,
    used: u32,
    cap: u32,
    max_slots: u32,
    state: wgpu::Buffer,
    sel: wgpu::Buffer,
    src: wgpu::Buffer,
    /// The stroke's tip image (`GpuContext::tip_buffer`; a stand-in for the analytic shape).
    tip: Arc<wgpu::Buffer>,
    table: wgpu::Buffer,
    carry: wgpu::Buffer,
    ctl: wgpu::Buffer,
    stamps: wgpu::Buffer,
    scratch: wgpu::Buffer,
    /// Size of each of the two scratch regions, in `vec4`s.
    scratch_cap: u32,
    out_px: wgpu::Buffer,
    /// Submits whose pixels are on their way back: each one's gathered rectangle (see `collect`).
    readbacks: Readbacks<IRect>,
    /// Keep a GPU-side copy of every submit's results for `take_outputs` (the GPU canvas writes
    /// them into its resident tiles, so a blend shows this frame, before the readback lands).
    capture: bool,
    outputs: Vec<BrushOutput>,
    /// One bind group per pipeline; empty after any buffer was replaced.
    bind_groups: Vec<wgpu::BindGroup>,
    tile_px: Vec<u32>,
    tile_words: Vec<u32>,
    sel_words: Vec<u32>,
    stamp_buf: Vec<GpuStamp>,
}

impl SmudgeGpu {
    /// A resident engine for this document, if the device and its Blend pipelines are ready.
    pub(crate) fn try_new(doc: &Doc, source: Option<Arc<PickupSource>>, shape: crate::brush::texture::TipShape) -> Option<Self> {
        let ctx = crate::gpu::shared_context()?;
        ctx.smudge.as_ref()?;
        let (w, h) = (doc.width(), doc.height());
        if w <= 0 || h <= 0 {
            return None;
        }
        let tiles_w = (w as u32).div_ceil(TILE as u32);
        let tiles_h = (h as u32).div_ceil(TILE as u32);
        let limits = ctx.device.limits();
        let max_bytes = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size as u64);
        let max_slots = (max_bytes / STATE_SLOT_BYTES).min(1 << 20) as u32;
        if max_slots < 4 {
            return None;
        }
        let sel_active = doc.selection().is_active();
        let cap = INITIAL_SLOTS.min(max_slots);
        let d = &ctx.device;
        let state = buf(d, "inku blend tiles", cap as u64 * STATE_SLOT_BYTES, STORAGE_RW);
        let sel = buf(d, "inku blend selection", if sel_active { cap as u64 * SEL_SLOT_BYTES } else { 16 }, STORAGE_RW);
        // (A slot of the layers around is smaller than one of `state`: `max_slots` holds for it.)
        let src = buf(d, "inku blend layers around", if source.is_some() { cap as u64 * SRC_SLOT_BYTES } else { 16 }, STORAGE_RW);
        let table = buf(d, "inku blend tile table", tiles_w as u64 * tiles_h as u64 * 4, STORAGE_RW);
        let carry = buf(d, "inku blend carry", 2 * CARRY_HALF as u64 * 16, STORAGE_RW);
        let ctl = buf(d, "inku blend control", (SPAN0 as u64 + 2 * h as u64) * 4, STORAGE_RW);
        let stamps = buf(d, "inku blend stamps", 4096, STORAGE_RW);
        let tip = ctx.tip_buffer(shape);
        let scratch = buf(d, "inku blend scratch", (SCRATCH_HEAD as u64 + 2) * 16, STORAGE_RW);
        let out_px = buf(d, "inku blend gather", 4096, STORAGE_RW);
        Some(Self {
            ctx,
            w,
            h,
            tiles_w,
            sel_active,
            source,
            slot_of: vec![NO_SLOT; (tiles_w * tiles_h) as usize],
            used: 0,
            cap,
            max_slots,
            state,
            sel,
            src,
            tip,
            table,
            carry,
            ctl,
            stamps,
            scratch,
            scratch_cap: 1,
            out_px,
            readbacks: Readbacks::new("inku blend readback"),
            capture: false,
            outputs: Vec::new(),
            bind_groups: Vec::new(),
            tile_px: Vec::new(),
            tile_words: Vec::new(),
            sel_words: Vec::new(),
            stamp_buf: Vec::new(),
        })
    }

    fn grow(&mut self, needed: u32) -> Result<(), ()> {
        if needed > self.max_slots {
            return Err(());
        }
        let target = self.cap.saturating_mul(2).max(needed).min(self.max_slots);
        let d = &self.ctx.device;
        let state = buf(d, "inku blend tiles", target as u64 * STATE_SLOT_BYTES, STORAGE_RW);
        let sel = if self.sel_active { buf(d, "inku blend selection", target as u64 * SEL_SLOT_BYTES, STORAGE_RW) } else { buf(d, "inku blend selection", 16, STORAGE_RW) };
        let src = buf(d, "inku blend layers around", if self.source.is_some() { target as u64 * SRC_SLOT_BYTES } else { 16 }, STORAGE_RW);
        if self.used > 0 {
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku blend tile growth") });
            enc.copy_buffer_to_buffer(&self.state, 0, &state, 0, self.used as u64 * STATE_SLOT_BYTES);
            if self.sel_active {
                enc.copy_buffer_to_buffer(&self.sel, 0, &sel, 0, self.used as u64 * SEL_SLOT_BYTES);
            }
            if self.source.is_some() {
                enc.copy_buffer_to_buffer(&self.src, 0, &src, 0, self.used as u64 * SRC_SLOT_BYTES);
            }
            self.ctx.queue.submit([enc.finish()]);
        }
        self.state = state;
        self.sel = sel;
        self.src = src;
        self.cap = target;
        self.bind_groups.clear();
        Ok(())
    }

    /// Make every canvas tile under `rect` resident: its current pixels (and, with a selection, its
    /// selection bits) go to the device, once.
    fn ensure_resident(&mut self, doc: &Doc, rect: IRect) -> Result<(), ()> {
        let r = IRect { x0: rect.x0.max(0), y0: rect.y0.max(0), x1: rect.x1.min(self.w), y1: rect.y1.min(self.h) };
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return Ok(());
        }
        let ts = TILE as i32;
        for ty in r.y0 / ts..=(r.y1 - 1) / ts {
            for tx in r.x0 / ts..=(r.x1 - 1) / ts {
                let tile = ty as usize * self.tiles_w as usize + tx as usize;
                if self.slot_of[tile] != NO_SLOT {
                    continue;
                }
                if self.used >= self.cap {
                    self.grow(self.used + 1)?;
                }
                let slot = self.used;
                self.tile_px.resize(TILE_PIXELS, 0);
                for ly in 0..TILE {
                    let from = ly * TILE;
                    doc.read_row(ty * ts + ly as i32, tx * ts, &mut self.tile_px[from..from + TILE], false);
                }
                // Fresh device buffers read as zero, so a blank tile needs no upload at all.
                if self.tile_px.iter().any(|&p| p != 0) {
                    self.tile_words.clear();
                    self.tile_words.resize(TILE_PIXELS * 3, 0);
                    for (i, &p) in self.tile_px.iter().enumerate() {
                        self.tile_words[i * 3] = p;
                    }
                    self.ctx.queue.write_buffer(&self.state, slot as u64 * STATE_SLOT_BYTES, bytemuck::cast_slice(&self.tile_words));
                }
                if self.sel_active {
                    self.sel_words.clear();
                    self.sel_words.resize(SEL_SLOT_WORDS, 0);
                    let xa = tx * ts;
                    let xb = (xa + ts).min(self.w);
                    for ly in 0..TILE {
                        let y = ty * ts + ly as i32;
                        if y >= self.h {
                            break;
                        }
                        let words = &mut self.sel_words;
                        doc.selection().runs(y, xa, xb, &mut |a, b| {
                            for x in a..b {
                                let local = ly * TILE + (x - xa) as usize;
                                words[local >> 5] |= 1 << (local & 31);
                            }
                        });
                    }
                    self.ctx.queue.write_buffer(&self.sel, slot as u64 * SEL_SLOT_BYTES, bytemuck::cast_slice(&self.sel_words));
                }
                if let Some(src) = &self.source {
                    // The layers around, for the pick-ups (`seen_at`): below and above, interleaved.
                    if let (b, a) = src.tile(tx, ty) && (b.is_some() || a.is_some()) {
                        self.tile_words.clear();
                        self.tile_words.resize(TILE_PIXELS * 2, 0);
                        for i in 0..TILE_PIXELS {
                            self.tile_words[i * 2] = b.map_or(0, |t| t[i]);
                            self.tile_words[i * 2 + 1] = a.map_or(0, |t| t[i]);
                        }
                        self.ctx.queue.write_buffer(&self.src, slot as u64 * SRC_SLOT_BYTES, bytemuck::cast_slice(&self.tile_words));
                    }
                }
                self.ctx.queue.write_buffer(&self.table, tile as u64 * 4, bytemuck::bytes_of(&(slot + 1)));
                self.slot_of[tile] = slot;
                self.used += 1;
            }
        }
        Ok(())
    }

    /// Everything that can fail or allocate, before encoding: residency of every region the jobs
    /// read, scratch and gather capacity, bind groups.
    pub(crate) fn prepare(&mut self, doc: &Doc, jobs: &[Job], gather: Option<IRect>) -> Result<(), ()> {
        let mut soften_area = 0u64;
        for job in jobs {
            self.ensure_resident(doc, job.read)?;
            if job.ops & OP_SOFTEN != 0 {
                let (sw, sh) = ((job.stamp.sb[2] - job.stamp.sb[0]).max(0) as u64, (job.stamp.sb[3] - job.stamp.sb[1]).max(0) as u64);
                soften_area = soften_area.max(sw * sh);
            }
        }
        if let Some(r) = gather {
            self.ensure_resident(doc, r)?;
        }
        let d = &self.ctx.device;
        if soften_area > self.scratch_cap as u64 {
            let cap = soften_area.next_power_of_two().min(u32::MAX as u64 / 4);
            if (SCRATCH_HEAD as u64 + 2 * cap) * 16 > self.ctx.device.limits().max_storage_buffer_binding_size as u64 {
                return Err(());
            }
            self.scratch = buf(d, "inku blend scratch", (SCRATCH_HEAD as u64 + 2 * cap) * 16, STORAGE_RW);
            self.scratch_cap = cap as u32;
            self.bind_groups.clear();
        }
        let table_bytes = (jobs.len() as u64 + 1) * std::mem::size_of::<GpuStamp>() as u64;
        if self.stamps.size() < table_bytes {
            self.stamps = buf(d, "inku blend stamps", table_bytes.next_power_of_two(), STORAGE_RW);
            self.bind_groups.clear();
        }
        if let Some(r) = gather {
            let words = (r.x1 - r.x0).max(0) as u64 * (r.y1 - r.y0).max(0) as u64;
            if self.out_px.size() < words * 4 {
                self.out_px = buf(d, "inku blend gather", (words * 4).next_power_of_two(), STORAGE_RW);
                self.bind_groups.clear();
            }
        }
        self.ensure_bind_groups()
    }

    fn ensure_bind_groups(&mut self) -> Result<(), ()> {
        if !self.bind_groups.is_empty() {
            return Ok(());
        }
        let layout = &self.ctx.smudge.as_ref().ok_or(())?.layout;
        let mut made = Vec::with_capacity(1);
        {
            made.push(self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku blend bindings"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.state.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.sel.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.table.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.carry.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.stamps.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.ctl.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.scratch.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.out_px.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: self.tip.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: self.ctx.grain_buffer().as_entire_binding() },
                ],
            }));
        }
        self.bind_groups = made;
        Ok(())
    }

    /// Run `jobs` in order in one compute pass and one submit. With `gather`, the pixels of that
    /// rectangle are copied back without waiting for them: `collect` hands them over once they
    /// have arrived. `prepare` must have been called with the same arguments.
    ///
    /// Nothing a later submit computes depends on a readback (the stroke's pixels and the carried
    /// paint stay on the device, and a tile is made resident from the document before the
    /// device ever writes it), so the results only feed the document and can lag behind safely.
    pub(crate) fn execute(&mut self, jobs: &[Job], gather: Option<IRect>) -> Result<(), ()> {
        if jobs.is_empty() && gather.is_none() {
            return Ok(());
        }
        let ctx = self.ctx.clone();
        let pipes = &ctx.smudge.as_ref().ok_or(())?.pipes;
        if self.bind_groups.len() != 1 {
            return Err(());
        }
        let patch = |mut s: GpuStamp, this: &Self| {
            s.misc[0] = this.tiles_w;
            if this.sel_active {
                s.misc[1] |= FLAG_SELECTION;
            }
            if let Some(src) = &this.source {
                s.misc[1] |= FLAG_SOURCE;
                s.tex[3] = src.opacity;
            }
            s.canvas = [this.w as u32, this.h as u32, 0, this.scratch_cap];
            s
        };
        self.stamp_buf.clear();
        for j in jobs {
            let s = patch(j.stamp, self);
            self.stamp_buf.push(s);
        }
        if let Some(r) = gather {
            let mut s = GpuStamp::zeroed();
            s.fp = [r.x0, r.y0, r.x1, r.y1];
            let s = patch(s, self);
            self.stamp_buf.push(s);
        }
        ctx.queue.write_buffer(&self.stamps, 0, bytemuck::cast_slice(&self.stamp_buf));

        let max_groups = ctx.device.limits().max_compute_workgroups_per_dimension;
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku blend encoder") });
        enc.clear_buffer(&self.ctl, 0, Some(4));
        if let Some(r) = gather {
            enc.clear_buffer(&self.ctl, (SPAN0 as u64 + 2 * r.y0 as u64) * 4, Some((r.y1 - r.y0) as u64 * 8));
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku blend stamps"), timestamp_writes: None });
            // Every kernel shares one layout: the resources are bound once for the whole pass.
            // (Encoding is most of the CPU cost of a blend event, and a smear has several
            // dispatches per stamp.)
            pass.set_bind_group(0, &self.bind_groups[0], &[]);
            let mut bound = usize::MAX;
            let mut run = |pass: &mut wgpu::ComputePass<'_>, k: usize, x: u32, y: u32| -> bool {
                if x == 0 || y == 0 {
                    return true;
                }
                if x > max_groups || y > max_groups {
                    return false;
                }
                if bound != k {
                    pass.set_pipeline(&pipes[k]);
                    bound = k;
                }
                pass.dispatch_workgroups(x, y, 1);
                true
            };
            for job in jobs {
                let s = &job.stamp;
                let mut ok = true;
                if job.ops & OP_RESAMPLE != 0 {
                    ok &= run(&mut pass, K_RESAMPLE, groups(s.grid[1]), groups(s.grid[1]));
                }
                if job.ops & OP_SMEAR_UPDATE != 0 {
                    ok &= run(&mut pass, K_SMEAR, groups(s.grid[1]), groups(s.grid[1]));
                }
                if job.ops & OP_MIX != 0 {
                    ok &= run(&mut pass, K_MIX_PARTIAL, 16, 1);
                    ok &= run(&mut pass, K_MIX_APPLY, 1, 1);
                }
                if job.ops & OP_SOFTEN != 0 {
                    let (sw, sh) = ((s.sb[2] - s.sb[0]).max(0) as u32, (s.sb[3] - s.sb[1]).max(0) as u32);
                    ok &= run(&mut pass, K_SOFT_LOAD, groups(sw), groups(sh));
                    ok &= run(&mut pass, K_SOFT_H, groups(sw), groups(sh));
                    ok &= run(&mut pass, K_SOFT_V, groups(sw), groups(sh));
                }
                if job.ops & OP_LAY != 0 {
                    let (fw, fh) = ((s.fp[2] - s.fp[0]).max(0) as u32, (s.fp[3] - s.fp[1]).max(0) as u32);
                    ok &= run(&mut pass, K_LAY, groups(fw), groups(fh));
                }
                ok &= run(&mut pass, K_ADVANCE, 1, 1);
                if !ok {
                    return Err(());
                }
            }
            if let Some(r) = gather {
                if !run(&mut pass, K_GATHER, groups((r.x1 - r.x0) as u32), groups((r.y1 - r.y0) as u32)) {
                    return Err(());
                }
            }
        }
        let Some(r) = gather else {
            ctx.queue.submit([enc.finish()]);
            return Ok(());
        };
        let (gw, gh) = ((r.x1 - r.x0) as u64, (r.y1 - r.y0) as u64);
        let px_bytes = gw * gh * 4;
        let span_bytes = gh * 8;
        let span_at = (SPAN0 as u64 + 2 * r.y0 as u64) * 4;
        // The next submit overwrites `out_px` and the spans, which is fine: queue order runs these
        // copies first. Only the readback buffer must be this submit's own.
        let staging = self.readbacks.staging(&self.ctx.device, px_bytes + span_bytes);
        enc.copy_buffer_to_buffer(&self.out_px, 0, &staging, 0, px_bytes);
        enc.copy_buffer_to_buffer(&self.ctl, span_at, &staging, px_bytes, span_bytes);
        if self.capture {
            // The GPU-side copy for `take_outputs`: the same bytes the readback gets.
            let buffer = buf(&ctx.device, "inku captured blend results", px_bytes + span_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
            enc.copy_buffer_to_buffer(&self.out_px, 0, &buffer, 0, px_bytes);
            enc.copy_buffer_to_buffer(&self.ctl, span_at, &buffer, px_bytes, span_bytes);
            let chunk = OutputChunk { rect: r, painted_word: 0, span_word: (px_bytes / 4) as u32, span_x0: 0 };
            self.outputs.push(BrushOutput { buffer, chunks: vec![chunk] });
        }
        ctx.queue.submit([enc.finish()]);

        self.readbacks.push(staging, px_bytes + span_bytes, r);
        Ok(())
    }

    /// Whether results of earlier submits are still on their way.
    pub(crate) fn has_pending(&self) -> bool {
        !self.readbacks.is_empty()
    }

    /// Bring finished submits home: `visit` gets, oldest first, the gathered rectangle of every
    /// submit whose readback has arrived, its pixels row-major and the per-row spans
    /// `[~min_x, max_x + 1]` (canvas x; `max_x + 1 == 0` = nothing changed on that row). Applying
    /// them in submit order gives the same document as waiting for each submit in turn. `mode`
    /// says whether to wait for the device (see `crate::gpu_readback::Collect`). On error the remaining results
    /// are dropped.
    pub(crate) fn collect(&mut self, mode: Collect, visit: &mut dyn FnMut(&IRect, &[u32], &[u32])) -> Result<(), ()> {
        self.readbacks.collect(&self.ctx.instance, mode, |view, rect| {
            let words: &[u32] = bytemuck::cast_slice(view);
            let (w, h) = ((rect.x1 - rect.x0) as usize, (rect.y1 - rect.y0) as usize);
            visit(rect, &words[..w * h], &words[w * h..w * h + h * 2]);
            Ok(())
        })
    }

    /// Keep (or stop keeping) a GPU-side copy of each submit's results (see `capture`).
    pub(crate) fn set_capture(&mut self, on: bool) {
        self.capture = on;
        if !on {
            self.outputs.clear();
        }
    }

    /// The results captured since the last call, oldest first.
    pub(crate) fn take_outputs(&mut self) -> Vec<BrushOutput> {
        std::mem::take(&mut self.outputs)
    }
}
