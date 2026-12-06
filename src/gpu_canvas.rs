//! The GPU canvas compositor: every visible tile of every layer is drawn by wgpu into ONE image,
//! which GTK shows as a single zero-copy texture (a dmabuf shared between the two).
//!
//! Why: GTK's scene graph (GSK) re-walks and re-renders every node on every frame. A canvas drawn
//! as one textured node per tile per layer costs GTK several milliseconds per frame on big
//! canvases (thousands of nodes), and every tile edited by the brush became a brand-new GDK
//! texture that GSK had to import again. At 240 Hz the whole frame has 4.2 ms. Here:
//!
//! * Tile pictures live in GPU texture atlases (2D array textures, one family per mip level),
//!   uploaded once and then patched in place with only the rectangle a stroke changed.
//! * One render pass composites the layers (premultiplied "over", with layer opacity) into a
//!   window-sized image. GTK gets one `GdkDmabufTexture` node instead of thousands of nodes.
//! * A frame whose picture did not change hands GTK the very same texture again, so GTK's
//!   damage tracking sees nothing new and the compositor has nothing to do.
//! * The canvas's own look is finished here too (`FINISH_WGSL`): the transparent-canvas fill,
//!   the fading checker and the outline (`CanvasShape`, a signed distance in `SHAPE_WGSL`, so
//!   any shape can be added), with one antialiased edge. The layers are composited into a kept
//!   image only when they change; the finish is one cheap pass over it.
//!
//! The shared image is allocated by Vulkan itself (linear, exportable as a dmabuf) on the
//! same device as the brush engine. If anything needed is missing (not Vulkan, no dmabuf export,
//! GTK cannot import the format) the canvas keeps using the GSK tile path, unchanged.
//! `INKU_GPU_CANVAS=0` switches the compositor off.
//!
//! ## The GPU side of the document
//!
//! Layers: `doc.rs` owns the pixels (authoritative, undoable, saved); `render.rs`
//! (`TileTextureCache`) decides which pictures must exist and keeps their bookkeeping
//! (revisions, damage serials); this module owns the GPU memory and the GPU work. It knows
//! nothing about documents, only slots, frames and brush outputs.
//!
//! * Level 0 of the atlas holds *resident* full-resolution copies of the tiles being edited (of
//!   every tile, under full residency: see `render.rs`), gutters included. Edits patch them with
//!   only the changed rectangle; zoomed-out pictures are reduced from them GPU to GPU
//!   (`reduce_resident`; Lanczos3 or the hard centre sample).
//! * A GPU stroke's results are written straight into those copies (`scatter_brush`), so a dab
//!   shows in the frame it was painted; the readback still writes the same pixels into the
//!   document. While that is pending the tiles are *ahead* of the document, and the cache never
//!   overwrites them from the document's older pixels (see `render::GpuAhead`).
//!
//! Invariants that keep it correct (each has a test or a verification mode):
//!
//! * An image GTK may still be reading is never drawn into (`acquire_target`: dmabuf fences
//!   plus a rest period).
//! * A slot with an upload on its way cannot be freed and reused (`StagedCopy` holds it).
//! * Uploads land before any GPU work that reads them (`flush_uploads` runs first in
//!   `render`, `reduce_*` and `scatter_brush`; big uploads flush the staged ones before going).
//! * Ahead tiles match the document once their stroke's readbacks are in: `INKU_BENCH_VERIFY=1`
//!   checks every one, gutters included, at the end of every GPU stroke, and the other resident
//!   copies (a sample of up to 2048) at the end of every scenario.

mod selection;
pub(crate) use selection::{Band, Coverage, Overlay, PulseDraw, SelectionOverlay};

use crate::gpu::GpuContext;
use ash::vk;
use bytemuck::Zeroable;
use gtk4::{gdk, glib};
use gtk4::prelude::*;
use std::cell::RefCell;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// DRM fourcc "AB24": bytes R, G, B, A in memory, i.e. `Rgba8Unorm`.
const DRM_FORMAT_ABGR8888: u32 = u32::from_le_bytes(*b"AB24");
const DRM_FORMAT_MOD_LINEAR: u64 = 0;
/// DRM fourcc "AB4H": half floats R, G, B, A in memory, i.e. `Rgba16Float`.
const DRM_FORMAT_ABGR16161616F: u32 = u32::from_le_bytes(*b"AB4H");

/// The pixel format of a shared output image (see `create_target`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct SharedFormat {
    vk: vk::Format,
    wgpu: wgpu::TextureFormat,
    fourcc: u32,
}

impl SharedFormat {
    /// 8-bit RGBA: the canvas.
    pub(crate) const RGBA8: SharedFormat =
        SharedFormat { vk: vk::Format::R8G8B8A8_UNORM, wgpu: wgpu::TextureFormat::Rgba8Unorm, fourcc: DRM_FORMAT_ABGR8888 };
    /// Half-float RGBA: smooth gradients that never band (the living background).
    pub(crate) const RGBA16F: SharedFormat = SharedFormat {
        vk: vk::Format::R16G16B16A16_SFLOAT,
        wgpu: wgpu::TextureFormat::Rgba16Float,
        fourcc: DRM_FORMAT_ABGR16161616F,
    };

    /// Can GTK import linear images of this format on `display`?
    pub(crate) fn importable(self, display: &gdk::Display) -> bool {
        display.dmabuf_formats().contains(self.fourcc, DRM_FORMAT_MOD_LINEAR)
    }
}
/// Uploads at least this big skip the staging batch (see `GpuCanvas::upload`).
const DIRECT_UPLOAD_BYTES: u32 = 64 * 1024;
/// Room in the window upload buffer (see `GpuCanvas::upload_window`): this many whole tiles.
const WINDOW_BATCH_TILES: u64 = 16;
/// Array layers per atlas page: a full-resolution page is then just under 128 MiB, so two share
/// one of the allocator's 256 MiB blocks (at 256 layers, 144 MB, each page took a block of its
/// own: 1 MiB of video memory per 576 KiB tile). See `atlas_pages_fit_two_to_an_allocator_block`.
const PAGE_LAYERS: u32 = 227;
/// Shared output images kept normally (GTK may still be drawing with several recent ones).
const MAX_TARGETS: usize = 12;
/// An image GTK released is not drawn into again for this long (µs): GTK's own GPU work with
/// it may still be in flight (GSK keeps a few frames queued).
const REUSE_AFTER_US: i64 = 40_000;
/// Set while the uncapped benchmark renders frames that are never shown (`InkCanvas::
/// bench_frame_offscreen`): images handed out meanwhile skip `REUSE_AFTER_US`, which only
/// protects GTK's reads, so a burst of thousands of frames does not pile up images.
pub(crate) static OFFSCREEN_FRAMES: AtomicBool = AtomicBool::new(false);
/// How long a frame may wait for its own composite before giving up on the GPU path.
const WAIT_LIMIT: std::time::Duration = std::time::Duration::from_millis(250);

const SHADER: &str = r#"
// A map from an instance's "source space" to the screen: upright tiles live in screen pixels,
// tiles of a freely rolled view in canvas pixels, the floating transform in its own pixels.
// Every instance names one of these (they are shared: tile instances stay small).
struct Xform {
    m: vec4<f32>,     // source -> screen, linear part: (m.x, m.y) = image of x, (m.z, m.w) = of y
    t_uv: vec4<f32>,  // screen translation (x, y); uv mode (0 frame basis, 1 straight)
    cm: vec4<f32>,    // source -> canvas, linear part (for the clip)
    ct: vec4<f32>,    // canvas translation (x, y)
    clip: vec4<f32>,  // canvas-space clip rectangle x0, y0, x1, y1
};

struct Frame {
    size: vec2<f32>,
    scale: f32,
    pad0: f32,
    uv0: vec2<f32>,
    uvdx: vec2<f32>,
    uvdy: vec2<f32>,
    pad1: vec2<f32>,
    xf: array<Xform, 2>,
    shape: Shape,
};

struct Inst {
    rect: vec4<f32>,  // x0, y0, x1, y1 (source space): what is drawn
    tex: vec4<f32>,   // x, y, w, h (source space): where the whole texture lies
    p: vec4<f32>,     // atlas layer; opacity; transform index; clip mode (0 none, 1 inside, 2 outside) + 4 if smooth
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var<storage, read> insts: array<Inst>;
@group(1) @binding(0) var atlas: texture_2d_array<f32>;
@group(1) @binding(1) var samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) canvas: vec2<f32>,
    @location(2) @interpolate(flat) index: u32,
};

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
    let inst = insts[ii];
    let xf = frame.xf[u32(inst.p.z)];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let c = corners[vi];
    let p = mix(inst.rect.xy, inst.rect.zw, c);
    let local = (p - inst.tex.xy) / inst.tex.zw;
    var out: VOut;
    if xf.t_uv.z > 0.5 {
        out.uv = local;
    } else {
        out.uv = frame.uv0 + local.x * frame.uvdx + local.y * frame.uvdy;
    }
    let screen = xf.m.xy * p.x + xf.m.zw * p.y + xf.t_uv.xy;
    out.canvas = xf.cm.xy * p.x + xf.cm.zw * p.y + xf.ct.xy;
    out.pos = vec4<f32>(screen.x / frame.size.x * 2.0 - 1.0, 1.0 - screen.y / frame.size.y * 2.0, 0.0, 1.0);
    out.index = ii;
    return out;
}

// Texture coordinate (in texels) to sample for a screen pixel covering `w` texels per axis.
// Enlarged (w < 1): crisp texels whose edges are blended over exactly one screen pixel, so every
// texel shows the same size at any zoom (plain nearest makes some a pixel wider than others,
// and the pattern crawls while the zoom glides); at whole-number zooms this is exact nearest.
// At w >= 1 it is plain bilinear (the two meet continuously at w = 1).
fn sharp(t: vec2<f32>, w: vec2<f32>) -> vec2<f32> {
    let edge = floor(t + 0.5);
    return edge + clamp((t - edge) / min(w, vec2<f32>(1.0)), vec2<f32>(-0.5), vec2<f32>(0.5));
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    let inst = insts[in.index];
    // p.w: clip mode (0 none, 1 inside, 2 outside), + 4 for smooth reduction.
    let soft = inst.p.w > 3.5;
    let mode = select(inst.p.w, inst.p.w - 4.0, soft);
    // (Derivatives first: they need uniform control flow.)
    let dims = vec2<f32>(textureDimensions(atlas));
    let dx = dpdx(in.uv);
    let dy = dpdy(in.uv);
    // (Outside the canvas's shape, when it has one: what the shape leaves uncovered.)
    var outside = 1.0;
    if mode > 0.5 {
        let clip = frame.xf[u32(inst.p.z)].clip;
        let inside = all(in.canvas >= clip.xy) && all(in.canvas < clip.zw);
        if mode > 1.5 && frame.shape.kind.x >= 0.0 {
            outside = 1.0 - shape_coverage(frame.shape, in.pos.xy, frame.scale);
            if outside <= 0.0 {
                discard;
            }
        } else if (mode < 1.5 && !inside) || (mode > 1.5 && inside) {
            discard;
        }
    }
    let layer = i32(inst.p.x);
    // Texels per screen pixel along each texture axis (exact under rotation, unlike fwidth).
    let w = sqrt(dx * dx * dims * dims + dy * dy * dims * dims);
    let reduce = max(w.x, w.y);
    if reduce <= 1.0 {
        return textureSampleLevel(atlas, samp, sharp(in.uv * dims, w) / dims, layer, 0.0) * (inst.p.y * outside);
    }
    if !soft {
        // Pixel filter, zoomed out: true nearest, as asked for.
        return textureSampleLevel(atlas, samp, (floor(in.uv * dims) + 0.5) / dims, layer, 0.0) * (inst.p.y * outside);
    }
    // Zoomed out between two mip levels (up to 2 texels per pixel): one bilinear tap aliases
    // there, and the step to the next (Lanczos) level then shows as a jump. Four taps spread over
    // the pixel's footprint, growing in from a single tap at w = 1, average it like a box filter.
    let spread = clamp(reduce - 1.0, 0.0, 1.0) * 0.25;
    let ox = dx * spread;
    let oy = dy * spread;
    let c = textureSampleLevel(atlas, samp, in.uv - ox - oy, layer, 0.0)
        + textureSampleLevel(atlas, samp, in.uv + ox - oy, layer, 0.0)
        + textureSampleLevel(atlas, samp, in.uv - ox + oy, layer, 0.0)
        + textureSampleLevel(atlas, samp, in.uv + ox + oy, layer, 0.0);
    return c * (0.25 * inst.p.y * outside);
}
"#;

/// The canvas's shape on screen, shared by the compositor and the finish pass. Everything about
/// the outline lives here: a new shape is a new `kind` in `shape_distance`, nothing else.
const SHAPE_WGSL: &str = r#"
struct Shape {
    m: vec4<f32>,     // frame px (logical) -> shape space, linear part: (m.x, m.y) image of x, (m.z, m.w) of y
    t: vec4<f32>,     // translation (x, y); device px per shape unit; edge: 0.5 centred on the outline, 0 just inside it
    rect: vec4<f32>,  // bounds x0, y0, x1, y1 (shape space)
    kind: vec4<f32>,  // kind (-1 no shape, 0 rounded rectangle); corner radius (shape units)
};

fn shape_point(s: Shape, device: vec2<f32>, scale: f32) -> vec2<f32> {
    let p = device / scale;
    return vec2<f32>(s.m.x * p.x + s.m.z * p.y, s.m.y * p.x + s.m.w * p.y) + s.t.xy;
}

// Signed distance (shape units) to the outline, negative inside. New shapes go here.
fn shape_distance(s: Shape, q: vec2<f32>) -> f32 {
    // kind 0: a rectangle with round corners.
    let c = (s.rect.xy + s.rect.zw) * 0.5;
    let h = (s.rect.zw - s.rect.xy) * 0.5;
    let r = clamp(s.kind.y, 0.0, min(h.x, h.y));
    let d = abs(q - c) - h + r;
    return length(max(d, vec2<f32>(0.0))) + min(max(d.x, d.y), 0.0) - r;
}

// How much of the device pixel centred at `device` the shape covers (antialiased over one pixel).
fn shape_coverage(s: Shape, device: vec2<f32>, scale: f32) -> f32 {
    if s.kind.x < 0.0 {
        return 1.0;
    }
    let d = shape_distance(s, shape_point(s, device, scale)) * s.t.z;
    return clamp(s.t.w - d, 0.0, 1.0);
}
"#;

/// The finish pass: the composited layers (`content`) laid over the canvas's own look (its
/// transparent-canvas fill and the fading checker), cut to the canvas's shape with one
/// antialiased edge. One cheap full-window pass: the composite itself is only redone when the
/// layers change, while this runs whenever the checker fades or the view moves.
const FINISH_WGSL: &str = r#"
struct Finish {
    shape: Shape,
    fill: vec4<f32>,     // transparent-canvas colour (sRGB-encoded); device px per logical px
    checker: vec4<f32>,  // cell (shape units), light cells' white alpha, dark cells' black alpha
};
@group(0) @binding(0) var<uniform> u: Finish;
@group(0) @binding(1) var content: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

// A box-filtered checker over a footprint `w` (cells): 0 on even cells, 1 on odd ones,
// blending smoothly across their edges (no crawl while the view glides).
fn checker(p: vec2<f32>, w: vec2<f32>) -> f32 {
    let i = 2.0 * (abs(fract((p - 0.5 * w) * 0.5) - 0.5) - abs(fract((p + 0.5 * w) * 0.5) - 0.5)) / w;
    return 0.5 - 0.5 * i.x * i.y;
}

@fragment
fn fs(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let scale = u.fill.w;
    let cov = shape_coverage(u.shape, pos.xy, scale);
    if cov <= 0.0 {
        return vec4<f32>(0.0);
    }
    var base = u.fill.rgb;
    if u.checker.y > 0.0 || u.checker.z > 0.0 {
        let cell = u.checker.x;
        let q = (shape_point(u.shape, pos.xy, scale) - u.shape.rect.xy) / cell;
        let k = checker(q, vec2<f32>(1.0 / max(cell * u.shape.t.z, 1e-3)));
        base = mix(mix(base, vec3<f32>(1.0), u.checker.y), base * (1.0 - u.checker.z), k);
    }
    let c = textureLoad(content, vec2<i32>(pos.xy), 0);
    return vec4<f32>(c.rgb + (1.0 - c.a) * base, 1.0) * cov;
}
"#;

/// Writes a brush submit's results (see `gpu::BrushOutput`) into the resident full-resolution
/// document tiles of the atlas: every changed pixel into its own tile and into the gutter of each
/// neighbour whose picture's border shows it (the border `doc::TileWindow` builds on upload). One
/// workgroup layer per chunk; tiles whose slot is on another page are left for that page's
/// dispatch.
const SCATTER_SHADER: &str = r#"
struct Scatter {
    tiles_w: u32,
    tiles_h: u32,
    page: u32,
    tile: i32,
    gutter: i32,
    buf: i32,
    pad0: u32,
    pad1: u32,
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
    pad1: u32,
};
@group(0) @binding(0) var<storage, read> data: array<u32>;
@group(0) @binding(1) var<storage, read> chunks: array<Chunk>;
@group(0) @binding(2) var<storage, read> table: array<u32>;
@group(0) @binding(3) var<uniform> sc: Scatter;
@group(0) @binding(4) var atlas: texture_storage_2d_array<rgba8unorm, write>;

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
    let v = data[c.painted + u32(ry * c.w + rx)];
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
            textureStore(atlas, vec2<i32>(lx, ly), i32(entry & 0xFFFFu), colour);
        }
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScatterUniform {
    tiles_w: u32,
    tiles_h: u32,
    page: u32,
    tile: i32,
    gutter: i32,
    buf: i32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScatterChunk {
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    painted: u32,
    spans: u32,
    span_shift: i32,
    pad: u32,
}

/// No resident slot for this tile in a scatter table.
pub(crate) const NO_SLOT: u32 = u32::MAX;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    size: [f32; 2],
    scale: f32,
    pad0: f32,
    uv0: [f32; 2],
    uvdx: [f32; 2],
    uvdy: [f32; 2],
    pad1: [f32; 2],
    xf: [XformUniform; 2],
    shape: ShapeUniform,
}

/// `Shape` in `SHAPE_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq, Debug)]
struct ShapeUniform {
    m: [f32; 4],
    t: [f32; 4],
    rect: [f32; 4],
    kind: [f32; 4],
}

impl ShapeUniform {
    const NONE: ShapeUniform = ShapeUniform { m: [1.0, 0.0, 0.0, 1.0], t: [0.0; 4], rect: [0.0; 4], kind: [-1.0, 0.0, 0.0, 0.0] };
}

/// `Finish` in `FINISH_WGSL`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq, Debug)]
struct FinishUniform {
    shape: ShapeUniform,
    fill: [f32; 4],
    checker: [f32; 4],
}

/// One drawn rectangle (48 bytes: a 16k view of six layers draws ~25 000 of them).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
struct GpuInst {
    rect: [f32; 4],
    tex: [f32; 4],
    /// Atlas layer, opacity, transform index (`XFORM_*`), clip mode.
    p: [f32; 4],
}

/// The transforms instances refer to (see the shader's `Xform`).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
struct XformUniform {
    m: [f32; 4],
    t_uv: [f32; 4],
    cm: [f32; 4],
    ct: [f32; 4],
    clip: [f32; 4],
}

const XFORM_TILES: f32 = 0.0;
const XFORM_FLOAT: f32 = 1.0;

// ---- atlas slots ------------------------------------------------------------------------------

/// Free slots per (mip exponent): (page, layer).
#[derive(Default)]
struct FreeLists {
    free: [Vec<(u16, u16)>; 5],
    /// Slots handed out or returned since the last composite: the picture may have changed.
    generation: u64,
}

/// One tile picture's home in an atlas. Dropping it returns the slot.
pub(crate) struct GpuSlot {
    exp: u8,
    page: u16,
    layer: u16,
    lists: Rc<RefCell<FreeLists>>,
}

impl GpuSlot {
    /// The mip exponent of the slot's level (side = BUF >> exp).
    pub(crate) fn exp(&self) -> u8 {
        self.exp
    }
}

impl Drop for GpuSlot {
    fn drop(&mut self) {
        if let Ok(mut lists) = self.lists.try_borrow_mut() {
            lists.free[self.exp as usize].push((self.page, self.layer));
            lists.generation = lists.generation.wrapping_add(1);
        }
    }
}

struct Page {
    texture: wgpu::Texture,
    /// Bind group with the linear sampler (the shader does its own filtering).
    linear: wgpu::BindGroup,
}

// ---- shared output images ---------------------------------------------------------------------

pub(crate) struct Target {
    /// Kept alive with the view; read back directly only by the tests (and the background).
    pub(crate) texture: wgpu::Texture,
    pub(crate) view: wgpu::TextureView,
    format: SharedFormat,
    fd: OwnedFd,
    stride: u32,
    offset: u32,
    width: u32,
    height: u32,
    /// GTK still holds a texture made from this image.
    busy: Arc<AtomicBool>,
    /// When GTK released it (monotonic µs; 0 = never handed out).
    released: Arc<AtomicU64>,
    /// Handed out during `OFFSCREEN_FRAMES` and never put on screen since: GTK never read it.
    unshown: Arc<AtomicBool>,
    /// Frames since it was last used (the oldest is recycled first).
    age: u64,
}

impl Target {
    /// Wrap the (finished) image as a GDK texture, marked busy until GTK lets go of it.
    pub(crate) fn hand_to_gtk(&mut self, display: &gdk::Display, age: u64) -> Result<gdk::Texture, glib::Error> {
        self.busy.store(true, Ordering::Release);
        self.unshown.store(OFFSCREEN_FRAMES.load(Ordering::Relaxed), Ordering::Release);
        self.age = age;
        let busy = self.busy.clone();
        let released = self.released.clone();
        let builder = gdk::DmabufTextureBuilder::new()
            .set_display(display)
            .set_width(self.width)
            .set_height(self.height)
            .set_fourcc(self.format.fourcc)
            .set_modifier(DRM_FORMAT_MOD_LINEAR)
            .set_premultiplied(true)
            .set_n_planes(1)
            .set_stride(0, self.stride)
            .set_offset(0, self.offset);
        // SAFETY: the fd stays open (owned by the target) for as long as the target exists, and the
        // target is not reused or dropped while `busy` is set, i.e. until GTK releases the texture.
        let texture = unsafe {
            builder.set_fd(0, self.fd.as_raw_fd()).build_with_release_func(move || {
                released.store(glib::monotonic_time().max(1) as u64, Ordering::Release);
                busy.store(false, Ordering::Release);
            })
        };
        if texture.is_err() {
            self.busy.store(false, Ordering::Release);
        }
        texture
    }

    /// GTK released it and it has rested long enough for GTK's last frame with it to finish.
    fn reusable(&self, now: i64) -> bool {
        if self.busy.load(Ordering::Acquire) {
            return false;
        }
        let released = self.released.load(Ordering::Acquire) as i64;
        released == 0 || self.unshown.load(Ordering::Acquire) || now - released >= REUSE_AFTER_US
    }
}

/// Wait up to `timeout_ms` until every fence on the dmabuf has signalled (readers and writers:
/// what a writer must wait for). True when it is idle. Drivers that attach no implicit fences
/// make this a no-op (then `REUSE_AFTER_US` is what protects the image).
fn wait_dmabuf_idle(fd: &OwnedFd, timeout_ms: i32) -> bool {
    #[repr(C)]
    struct ExportSyncFile {
        flags: u32,
        fd: i32,
    }
    const DMA_BUF_SYNC_WRITE: u32 = 2;
    // _IOWR('b', 2, struct dma_buf_export_sync_file)
    const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: libc::c_ulong = 0xC008_6202;
    let mut request = ExportSyncFile { flags: DMA_BUF_SYNC_WRITE, fd: -1 };
    // SAFETY: a valid dmabuf fd and a correctly laid out request; the kernel fills `fd`.
    let result = unsafe { libc::ioctl(fd.as_raw_fd(), DMA_BUF_IOCTL_EXPORT_SYNC_FILE as _, &mut request) };
    if result != 0 || request.fd < 0 {
        return true; // (an old kernel: nothing to wait on here)
    }
    // SAFETY: the kernel handed us this new fd; we own it from here.
    let sync = unsafe { OwnedFd::from_raw_fd(request.fd) };
    let mut poll = libc::pollfd { fd: sync.as_raw_fd(), events: libc::POLLIN, revents: 0 };
    // SAFETY: one valid pollfd.
    let ready = unsafe { libc::poll(&mut poll, 1, timeout_ms) };
    ready > 0
}

/// The size of the device's largest device-local memory heap (its video memory; on an
/// integrated GPU the share of system memory the driver gives it). None if not Vulkan.
fn device_local_bytes(device: &wgpu::Device) -> Option<u64> {
    use wgpu::hal::api::Vulkan;
    // SAFETY: a read-only query of the physical device wgpu opened.
    unsafe {
        let hal_device = device.as_hal::<Vulkan>()?;
        let instance = hal_device.shared_instance().raw_instance();
        let props = instance.get_physical_device_memory_properties(hal_device.raw_physical_device());
        (0..props.memory_heap_count as usize)
            .map(|i| props.memory_heaps[i])
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .max()
    }
}

/// Texels of one full-resolution tile picture, gutters included (4 bytes each).
pub(crate) fn level0_texel_bytes() -> u64 {
    let side = crate::doc::BUF as u64;
    side * side * 4
}

/// What the driver asks for one layer of a level-0 atlas page (`layers` layers of BUF x BUF
/// RGBA8, optimal tiling, the atlas's usages), from the memory requirements of such an image;
/// nothing is allocated. None if not Vulkan or the image cannot be made.
fn page_layer_bytes(device: &wgpu::Device, layers: u32) -> Option<u64> {
    use wgpu::hal::api::Vulkan;
    // SAFETY: an image is created and destroyed on the raw device wgpu opened; it is never bound
    // to memory or used.
    unsafe {
        let hal_device = device.as_hal::<Vulkan>()?;
        let raw = hal_device.raw_device();
        let side = crate::doc::BUF as u32;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: side, height: side, depth: 1 })
            .mip_levels(1)
            .array_layers(layers.max(1))
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = raw.create_image(&info, None).ok()?;
        let requirements = raw.get_image_memory_requirements(image);
        raw.destroy_image(image, None);
        Some(requirements.size / layers.max(1) as u64)
    }
}

/// Allocate a linear, dmabuf-exportable RGBA8 image on wgpu's own Vulkan device and wrap it as a
/// wgpu texture. Returns None if the driver cannot do it.
pub(crate) fn create_target(device: &wgpu::Device, width: u32, height: u32, format: SharedFormat) -> Result<Target, &'static str> {
    use wgpu::hal::api::Vulkan;
    // SAFETY: everything below uses the raw Vulkan device wgpu created, following the Vulkan
    // spec; the image and memory are handed to wgpu-hal, which owns and frees them.
    unsafe {
        let hal_device = device.as_hal::<Vulkan>().ok_or("not a Vulkan device")?;
        let raw = hal_device.raw_device();
        let instance = hal_device.shared_instance().raw_instance();
        let physical = hal_device.raw_physical_device();
        if !hal_device.enabled_device_extensions().contains(&ash::khr::external_memory_fd::NAME)
            || !hal_device.enabled_device_extensions().contains(&ash::ext::external_memory_dma_buf::NAME)
        {
            return Err("dmabuf export extensions missing");
        }

        let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
        // Can this image be made exportable as a dmabuf at all?
        // (dmabuf images are made with an explicit DRM format modifier: LINEAR, which every GPU
        // and every compositor can read.)
        let mut external_query = vk::PhysicalDeviceExternalImageFormatInfo::default()
            .handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut modifier_query = vk::PhysicalDeviceImageDrmFormatModifierInfoEXT::default()
            .drm_format_modifier(DRM_FORMAT_MOD_LINEAR)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let query = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(format.vk)
            .ty(vk::ImageType::TYPE_2D)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .push_next(&mut external_query)
            .push_next(&mut modifier_query);
        let mut external_props = vk::ExternalImageFormatProperties::default();
        let extent = {
            let mut props = vk::ImageFormatProperties2::default().push_next(&mut external_props);
            if let Err(e) = instance.get_physical_device_image_format_properties2(physical, &query, &mut props) {
                crate::log::note(format!("GPU canvas: linear {:?} exportable image unsupported ({e:?})", format.vk));
                return Err("linear exportable images of this format are not supported");
            }
            props.image_format_properties.max_extent
        };
        let features = external_props.external_memory_properties.external_memory_features;
        if !features.contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE) {
            return Err("images cannot be exported as dmabufs");
        }
        if width > extent.width || height > extent.height {
            return Err("image too large");
        }

        let mut external_info =
            vk::ExternalMemoryImageCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let modifiers = [DRM_FORMAT_MOD_LINEAR];
        let mut modifier_list = vk::ImageDrmFormatModifierListCreateInfoEXT::default().drm_format_modifiers(&modifiers);
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format.vk)
            .extent(vk::Extent3D { width, height, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::DRM_FORMAT_MODIFIER_EXT)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .push_next(&mut external_info)
            .push_next(&mut modifier_list);
        let image = raw.create_image(&info, None).map_err(|_| "vkCreateImage failed")?;
        let requirements = raw.get_image_memory_requirements(image);
        let memory_props = instance.get_physical_device_memory_properties(physical);
        let type_index = (0..memory_props.memory_type_count).find(|&i| {
            requirements.memory_type_bits & (1 << i) != 0
                && memory_props.memory_types[i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        });
        let Some(type_index) = type_index else {
            raw.destroy_image(image, None);
            return Err("no device-local memory type");
        };
        let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT);
        let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(type_index)
            .push_next(&mut export)
            .push_next(&mut dedicated);
        let memory = match raw.allocate_memory(&alloc, None) {
            Ok(memory) => memory,
            Err(_) => {
                raw.destroy_image(image, None);
                return Err("vkAllocateMemory (exportable) failed");
            }
        };
        if raw.bind_image_memory(image, memory, 0).is_err() {
            raw.free_memory(memory, None);
            raw.destroy_image(image, None);
            return Err("vkBindImageMemory failed");
        }
        let fd_fns = ash::khr::external_memory_fd::Device::new(instance, raw);
        let fd = match fd_fns.get_memory_fd(
            &vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT),
        ) {
            Ok(fd) if fd >= 0 => OwnedFd::from_raw_fd(fd),
            _ => {
                raw.free_memory(memory, None);
                raw.destroy_image(image, None);
                return Err("vkGetMemoryFdKHR failed");
            }
        };
        let layout = raw.get_image_subresource_layout(
            image,
            vk::ImageSubresource { aspect_mask: vk::ImageAspectFlags::MEMORY_PLANE_0_EXT, mip_level: 0, array_layer: 0 },
        );
        let (Ok(stride), Ok(offset)) = (u32::try_from(layout.row_pitch), u32::try_from(layout.offset)) else {
            raw.free_memory(memory, None);
            raw.destroy_image(image, None);
            return Err("odd image layout");
        };

        let hal_desc = wgpu::hal::TextureDescriptor {
            label: Some("inku canvas output (dmabuf)"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: format.wgpu,
            usage: wgpu::TextureUses::COLOR_TARGET | wgpu::TextureUses::COPY_SRC,
            memory_flags: wgpu::hal::MemoryFlags::empty(),
            view_formats: Vec::new(),
        };
        let hal_texture =
            hal_device.texture_from_raw(image, &hal_desc, None, wgpu::hal::vulkan::TextureMemory::Dedicated(memory));
        drop(hal_device);
        let texture = device.create_texture_from_hal::<Vulkan>(
            hal_texture,
            &wgpu::TextureDescriptor {
                label: Some("inku canvas output (dmabuf)"),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: format.wgpu,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            },
            wgpu::TextureUses::UNINITIALIZED,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Ok(Target { texture, view, format, fd, stride, offset, width, height, busy: Arc::new(AtomicBool::new(false)), released: Arc::new(AtomicU64::new(0)), unshown: Arc::new(AtomicBool::new(false)), age: 0 })
    }
}

/// Index of an output image of this size that GTK is done with (made if needed).
///
/// GTK lets go of a texture when it has *submitted* its last frame that uses it, which may
/// still be running on the GPU. Drawing into the image then would let GTK show a half-drawn
/// canvas (cleared, upper layers missing): the flicker seen in big windows. So an image is
/// only reused once (a) GTK released it, (b) it rested `REUSE_AFTER_US`, and (c) every
/// fence attached to its dmabuf (GTK's reads, where the driver tracks them) has signalled.
pub(crate) fn acquire_target(
targets: &mut Vec<Target>,
device: &wgpu::Device,
width: u32,
height: u32,
format: SharedFormat,
max: usize,
) -> Option<usize> {
    let now = glib::monotonic_time();
    // Images of another size are dropped once GTK lets go of them (the window was resized).
    targets.retain(|t| (t.width, t.height) == (width, height) || !t.reusable(now));
    let mut candidates: Vec<usize> = (0..targets.len())
        .filter(|&i| {
            let t = &targets[i];
            (t.width, t.height) == (width, height) && t.reusable(now)
        })
        .collect();
    candidates.sort_by_key(|&i| targets[i].age);
    for &index in &candidates {
        if wait_dmabuf_idle(&targets[index].fd, 0) {
            return Some(index);
        }
    }
    if targets.len() < max {
        let target = create_target(device, width, height, format).ok()?;
        targets.push(target);
        return Some(targets.len() - 1);
    }
    // Every image is still in use: wait (briefly) for the oldest released one.
    if let Some(&index) = candidates.first() {
        wait_dmabuf_idle(&targets[index].fd, 20);
        return Some(index);
    }
    // GTK holds all of them: a new one, beyond the usual count, rather than a torn frame.
    let target = create_target(device, width, height, format).ok()?;
    targets.push(target);
    Some(targets.len() - 1)
}

// ---- frame fences ------------------------------------------------------------------------------

/// How a frame's shared image is made safe for GTK to read without the CPU waiting for the GPU:
/// the end of the frame's GPU work is exported as a sync_file and attached to the image's dmabuf
/// as a write fence (`DMA_BUF_IOCTL_IMPORT_SYNC_FILE`). GTK's renderer waits for the image's
/// fences before reading it (GSK Vulkan imports them as a semaphore; GL drivers sync
/// implicitly), so the wait moves from this thread to the GPU.
///
/// Ordering: the semaphore is armed *after* the frame's own submit and carried by an empty
/// submit, because the hal signal list is queue-wide and another thread (the mip worker, an
/// effect) may submit in between. wgpu serialises submits, so whichever submit picks it up is
/// ordered after the frame's commands, and the fence never fires before they are done.
///
/// Safety net: the previous fenced submission is waited for (normally long finished) at the
/// next frame, so a hung or lost GPU is still caught, one frame late, and the caller falls back
/// as before. Without the extension, or once anything in the chain fails (logged once), the CPU
/// waits for each frame as it used to. `INKU_GPU_FENCE=0` forces that.
pub(crate) struct FrameFence {
    context: Arc<GpuContext>,
    semaphore: Option<(vk::Semaphore, ash::khr::external_semaphore_fd::Device)>,
    previous: Option<wgpu::SubmissionIndex>,
}

impl FrameFence {
    pub(crate) fn new(context: Arc<GpuContext>) -> Self {
        let semaphore = if context.sync_fd { Self::make_semaphore(&context.device) } else { None };
        FrameFence { context, semaphore, previous: None }
    }

    /// Whether frames are fenced on the GPU (false: the CPU waits for each one).
    pub(crate) fn on(&self) -> bool {
        self.semaphore.is_some()
    }

    fn make_semaphore(device: &wgpu::Device) -> Option<(vk::Semaphore, ash::khr::external_semaphore_fd::Device)> {
        use wgpu::hal::api::Vulkan;
        // SAFETY: a semaphore is created on wgpu's own raw device, which the context keeps alive
        // for as long as this fence (it holds the context); it is destroyed in `Drop`.
        unsafe {
            let hal_device = device.as_hal::<Vulkan>()?;
            if !hal_device.enabled_device_extensions().contains(&ash::khr::external_semaphore_fd::NAME) {
                return None;
            }
            let instance = hal_device.shared_instance().raw_instance();
            let raw = hal_device.raw_device();
            let props = {
                let mut props = vk::ExternalSemaphoreProperties::default();
                let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
                instance.get_physical_device_external_semaphore_properties(hal_device.raw_physical_device(), &info, &mut props);
                props
            };
            if !props.external_semaphore_features.contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE) {
                return None;
            }
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
            let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
            let semaphore = raw.create_semaphore(&info, None).ok()?;
            let fns = ash::khr::external_semaphore_fd::Device::new(instance, raw);
            Some((semaphore, fns))
        }
    }

    /// Submit `commands` (which draw into `target`) so that GTK may read the image as soon as
    /// it is handed over. Err: the GPU path must be given up (as the CPU wait's timeout did).
    pub(crate) fn submit(&mut self, commands: wgpu::CommandBuffer, target: &Target) -> Result<(), &'static str> {
        let context = self.context.clone();
        let (device, queue) = (&context.device, &context.queue);
        if let Some(previous) = self.previous.take()
            && device.poll(wgpu::PollType::Wait { submission_index: Some(previous), timeout: Some(WAIT_LIMIT) }).is_err()
        {
            return Err("an earlier frame did not finish in time");
        }
        let submission = queue.submit(Some(commands));
        if let Some((semaphore, fns)) = self.semaphore.as_ref() {
            let waited = std::time::Instant::now();
            match Self::fence(queue, *semaphore, fns).filter(|sync| attach_write_fence(&target.fd, sync)) {
                Some(_) => {
                    crate::perf::canvas_composite(waited.elapsed().as_micros() as u64);
                    self.previous = Some(submission);
                    return Ok(());
                }
                None => {
                    crate::log::warn("GPU frame fences failed (sync_file export or dmabuf import); the CPU waits for each frame from now on");
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                    self.drop_semaphore();
                }
            }
        }
        let waited = std::time::Instant::now();
        if device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(WAIT_LIMIT) }).is_err() {
            return Err("did not finish in time");
        }
        crate::perf::canvas_composite(waited.elapsed().as_micros() as u64);
        Ok(())
    }

    /// Arm the semaphore, carry it with an empty submit, export it as a sync_file.
    fn fence(queue: &wgpu::Queue, semaphore: vk::Semaphore, fns: &ash::khr::external_semaphore_fd::Device) -> Option<OwnedFd> {
        use wgpu::hal::api::Vulkan;
        // SAFETY: the semaphore belongs to this device, has no pending signal (each one is
        // exported, which with SYNC_FD's copy transference resets it), and is signalled by the
        // very next submit on the queue, which `queue.submit` below guarantees.
        unsafe {
            queue.as_hal::<Vulkan>()?.add_signal_semaphore(semaphore, None);
        }
        queue.submit(std::iter::empty());
        let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(semaphore).handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD);
        // SAFETY: the semaphore has a submitted signal operation (the submit above returned).
        let fd = unsafe { fns.get_semaphore_fd(&info) }.ok()?;
        if fd < 0 {
            // (-1: already signalled. Nothing to wait for; a dmabuf import needs a real fd.)
            return None;
        }
        // SAFETY: the driver handed us a new fd, ours from here.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    fn drop_semaphore(&mut self) {
        use wgpu::hal::api::Vulkan;
        if let Some((semaphore, _)) = self.semaphore.take() {
            // SAFETY: the device is idle for it (callers waited, or every export consumed its signal).
            unsafe {
                if let Some(hal_device) = self.context.device.as_hal::<Vulkan>() {
                    hal_device.raw_device().destroy_semaphore(semaphore, None);
                }
            }
        }
    }
}

impl Drop for FrameFence {
    fn drop(&mut self) {
        let _ = self.context.device.poll(wgpu::PollType::wait_indefinitely());
        self.drop_semaphore();
    }
}

/// Attach `sync` to the dmabuf as a write fence: readers that sync implicitly (GTK) wait for it.
fn attach_write_fence(dmabuf: &OwnedFd, sync: &OwnedFd) -> bool {
    #[repr(C)]
    struct ImportSyncFile {
        flags: u32,
        fd: i32,
    }
    const DMA_BUF_SYNC_WRITE: u32 = 2;
    // _IOW('b', 3, struct dma_buf_import_sync_file)
    const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: libc::c_ulong = 0x4008_6203;
    let request = ImportSyncFile { flags: DMA_BUF_SYNC_WRITE, fd: sync.as_raw_fd() };
    // SAFETY: a valid dmabuf fd and a correctly laid out request; the kernel only reads it.
    unsafe { libc::ioctl(dmabuf.as_raw_fd(), DMA_BUF_IOCTL_IMPORT_SYNC_FILE as _, &request) == 0 }
}

// ---- the compositor ---------------------------------------------------------------------------

/// An affine map: `p' = (m[0], m[1]) * p.x + (m[2], m[3]) * p.y + t`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Affine {
    pub(crate) m: [f32; 4],
    pub(crate) t: [f32; 2],
}

impl Affine {
    pub(crate) const IDENTITY: Affine = Affine { m: [1.0, 0.0, 0.0, 1.0], t: [0.0, 0.0] };

    /// The map that sends (0,0), (1,0) and (0,1) where `f` does (exact for any affine `f`).
    pub(crate) fn from_fn(f: impl Fn(f64, f64) -> (f64, f64)) -> Affine {
        let o = f(0.0, 0.0);
        let x = f(1.0, 0.0);
        let y = f(0.0, 1.0);
        Affine {
            m: [(x.0 - o.0) as f32, (x.1 - o.1) as f32, (y.0 - o.0) as f32, (y.1 - o.1) as f32],
            t: [o.0 as f32, o.1 as f32],
        }
    }
}

/// One tile of a frame: its picture, the rectangle drawn (x0, y0, x1, y1) and where its whole
/// texture lies (x, y, w, h), both in the frame's tile space (see `Frame::space`).
pub(crate) type FrameTile = (Rc<GpuSlot>, [f32; 4], [f32; 4]);

/// The floating picture of a running transform, drawn between the layers.
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct FloatDraw {
    /// Identity of the picture's texture (see `GpuCanvas::set_float`).
    pub(crate) id: u64,
    /// Its rectangle in its own space (x0, y0, x1, y1): the texture covers exactly this.
    pub(crate) rect: [f32; 4],
    /// Own space -> screen, and own space -> canvas.
    pub(crate) to_screen: Affine,
    pub(crate) to_canvas: Affine,
    /// Inside the canvas it is drawn at full strength, outside at this opacity.
    pub(crate) outside_opacity: f32,
    pub(crate) canvas: [f32; 2],
    pub(crate) linear: bool,
}

/// What one frame asks for.
pub(crate) struct Frame {
    /// Per layer (bottom first), its opacity and its tiles.
    pub(crate) layers: Vec<(f32, Vec<FrameTile>)>,
    /// None: tile rectangles are screen pixels, the textures oriented by the view's quarter turn
    /// and mirror (`FrameView::uv_basis`). Some: they are canvas pixels, mapped to the screen by
    /// this (a freely rolled view).
    pub(crate) space: Option<Affine>,
    /// The floating transform, drawn after the first `float_after` layers.
    pub(crate) float: Option<(usize, FloatDraw)>,
    /// The canvas's own look and outline. None: only the layers, on transparent (the tests).
    pub(crate) finish: Option<Finish>,
}

/// The canvas's outline. Distances are worked out in the shader (`SHAPE_WGSL`), so any shape
/// with a signed distance function can join: add a variant here and a `kind` there.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum CanvasShape {
    /// x0, y0, x1, y1 and the corners' radius (shape space).
    RoundedRect { rect: [f32; 4], radius: f32 },
}

/// How the composited layers are finished into the canvas seen on screen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct Finish {
    /// The frame's points (logical px from its top left) -> the shape's space (screen px for an
    /// upright snapped view, canvas px otherwise: the shape then turns and scales with it).
    pub(crate) to_shape: Affine,
    /// Device px per shape unit.
    pub(crate) px: f32,
    pub(crate) shape: CanvasShape,
    /// True: the outline sits on whole pixels (snapped view), antialiased about its line. False:
    /// it moves freely, antialiased just inside it, so every pixel it touches has its layers drawn
    /// (tiles are drawn where pixel centres are inside the canvas).
    pub(crate) snapped: bool,
    /// The transparent canvas's colour (sRGB-encoded).
    pub(crate) fill: [f32; 3],
    /// The checker over it: cell size (shape units), white alpha on even cells, black on odd ones.
    pub(crate) checker: (f32, f32, f32),
}

impl Finish {
    fn shape_uniform(&self) -> ShapeUniform {
        let CanvasShape::RoundedRect { rect, radius } = self.shape;
        ShapeUniform {
            m: self.to_shape.m,
            t: [self.to_shape.t[0], self.to_shape.t[1], self.px, if self.snapped { 0.5 } else { 0.0 }],
            rect,
            kind: [0.0, radius, 0.0, 0.0],
        }
    }

    fn uniform(&self, scale: f32) -> FinishUniform {
        FinishUniform {
            shape: self.shape_uniform(),
            fill: [self.fill[0], self.fill[1], self.fill[2], scale],
            checker: [self.checker.0, self.checker.1, self.checker.2, 0.0],
        }
    }
}

/// A draw call: what it samples (atlas page of a mip exponent, or the floating picture), whether
/// with the linear sampler, first instance and instance count.
#[derive(Clone, Copy, PartialEq)]
enum Source {
    Atlas(u8, u16),
    Float,
}
type Draw = (Source, bool, u32, u32);

/// What the last composite drew, and the texture GTK got for it.
struct LastFrame {
    view: FrameView,
    xf: [XformUniform; 2],
    insts: Vec<GpuInst>,
    draws: Vec<Draw>,
    generation: u64,
    /// The finish it got (None: the layers went straight into the shared image).
    finish: Option<FinishUniform>,
    texture: gdk::Texture,
    /// The image's `Target::unshown` (cleared when a shown frame hands this texture out again).
    unshown: Arc<AtomicBool>,
}

/// The view parameters a frame is drawn with (all tiles share them).
#[derive(Clone, Copy, PartialEq)]
pub(crate) struct FrameView {
    /// Widget size in logical pixels, and device pixels per logical pixel.
    pub(crate) size: (f32, f32),
    pub(crate) scale: f32,
    /// Quarter turns (cos, sin, each -1, 0 or 1) and mirror signs of the view.
    pub(crate) turn: (f32, f32),
    pub(crate) flip: (f32, f32),
    pub(crate) linear: bool,
}

impl FrameView {
    /// Texture coordinates at the quad's corners (0,0), and their steps along x and y.
    /// The texture is drawn turned by the view's angle and mirrored about its own centre.
    fn uv_basis(&self) -> ([f32; 2], [f32; 2], [f32; 2]) {
        let (c, s) = self.turn;
        let (fx, fy) = self.flip;
        let at = |a: f32, b: f32| {
            let (dx, dy) = (a - 0.5, b - 0.5);
            [(dx * c + dy * s) / fx + 0.5, (-dx * s + dy * c) / fy + 0.5]
        };
        let (o, x, y) = (at(0.0, 0.0), at(1.0, 0.0), at(0.0, 1.0));
        (o, [x[0] - o[0], x[1] - o[1]], [y[0] - o[0], y[1] - o[1]])
    }
}

pub(crate) struct GpuCanvas {
    context: Arc<GpuContext>,
    display: gdk::Display,
    pipeline: wgpu::RenderPipeline,
    frame_layout: wgpu::BindGroupLayout,
    atlas_layout: wgpu::BindGroupLayout,
    linear: wgpu::Sampler,
    uniform: wgpu::Buffer,
    instances: Option<wgpu::Buffer>,
    instance_capacity: u64,
    /// Atlas pages per mip exponent (side = BUF >> exp).
    pages: [Vec<Page>; 5],
    lists: Rc<RefCell<FreeLists>>,
    targets: Vec<Target>,
    /// What the last frame drew, and the GTK texture it produced (reused while nothing changes).
    last: Option<LastFrame>,
    /// The finish pass (see `FINISH_WGSL`), its uniform, and the private image the layers are
    /// composited into when a frame is finished (kept: the finish alone redoes only that pass).
    finish_pipeline: wgpu::RenderPipeline,
    finish_layout: wgpu::BindGroupLayout,
    finish_uniform: wgpu::Buffer,
    content: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    page_layers: u32,
    /// Size of the device's largest device-local memory heap (video memory), 0 if unknown.
    device_local: u64,
    /// What one layer of a level-0 atlas page costs in video memory (see `level0_tile_bytes`).
    level0_layer_bytes: u64,
    tick: u64,
    /// Uploads waiting for `flush_uploads`: their bytes (rows padded for the copy) and where
    /// each goes.
    staged: Vec<u8>,
    /// Reused for `upload_window`: the part of a tile picture being built.
    window_scratch: Vec<u32>,
    copies: Vec<StagedCopy>,
    staging: Option<wgpu::Buffer>,
    /// Big tile pictures are put together straight in queued writes to this buffer (see
    /// `upload_window`); `window_used` bytes of it are waiting for `flush_uploads`.
    window_buf: Option<wgpu::Buffer>,
    window_used: u64,
    /// The floating transform picture: its identity and its bind group.
    float: Option<(u64, wgpu::Texture, wgpu::BindGroup)>,
    /// Writes brush results into resident tiles (None: unsupported on this device).
    scatter: Option<wgpu::ComputePipeline>,
    /// The shader-drawn selection overlay, made on first use (`overlay_failed`: it cannot be).
    overlay: Option<SelectionOverlay>,
    overlay_failed: bool,
    /// Makes each frame's image safe for GTK to read (see `FrameFence`).
    fence: FrameFence,
}

/// One staged upload: the rectangle (x, y, w, h) of `slot`, whose rows start at `offset` in the
/// staging bytes (or, `window`, in the window upload buffer), `row` bytes apart. It holds the
/// slot: a slot with a copy on its way cannot be freed and handed to another tile (the copy
/// would land on that tile's picture).
struct StagedCopy {
    slot: Rc<GpuSlot>,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    offset: u64,
    row: u32,
    window: bool,
}

impl GpuCanvas {
    /// The compositor, if the GPU, the driver and GTK can all do it (the reason goes to the log
    /// otherwise).
    pub(crate) fn new() -> Option<GpuCanvas> {
        match Self::try_new() {
            Ok(canvas) => {
                crate::log::info(format!(
                    "GPU canvas compositor on: tiles composited by wgpu, shown as one dmabuf texture ({})",
                    if canvas.fence.on() { "frames fenced on the GPU" } else { "the CPU waits for each frame" }
                ));
                Some(canvas)
            }
            Err(reason) => {
                crate::log::note(format!("GPU canvas off: {reason}; using the GSK tile path"));
                None
            }
        }
    }

    fn try_new() -> Result<GpuCanvas, String> {
        if matches!(std::env::var("INKU_GPU_CANVAS").as_deref(), Ok("0") | Ok("off") | Ok("false")) {
            return Err("switched off by INKU_GPU_CANVAS".into());
        }
        let context = crate::gpu::shared_context().ok_or("no GPU device")?;
        let display = gdk::Display::default().ok_or("no display")?;
        if !display.dmabuf_formats().contains(DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR) {
            return Err("GTK cannot import linear RGBA dmabufs on this display".into());
        }
        let device = &context.device;
        // Probe: one small exportable image must work before anything is switched over.
        let probe = create_target(device, 64, 64, SharedFormat::RGBA8).map_err(|e| format!("the Vulkan device cannot export a dmabuf image: {e}"))?;

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku canvas compositor"),
            source: wgpu::ShaderSource::Wgsl(format!("{SHAPE_WGSL}{SHADER}").into()),
        });
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas frame"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    // (The fragment stage reads its instance too: clip mode and atlas layer.)
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let atlas_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas atlas"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku canvas compositor"),
            bind_group_layouts: &[Some(&frame_layout), Some(&atlas_layout)],
            immediate_size: 0,
        });
        let premultiplied_over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inku canvas compositor"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: Some(wgpu::BlendState { color: premultiplied_over, alpha: premultiplied_over }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let finish_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku canvas finish"),
            source: wgpu::ShaderSource::Wgsl(format!("{SHAPE_WGSL}{FINISH_WGSL}").into()),
        });
        let finish_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku canvas finish"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let finish_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku canvas finish"),
            bind_group_layouts: &[Some(&finish_layout)],
            immediate_size: 0,
        });
        let finish_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("inku canvas finish"),
            layout: Some(&finish_pipeline_layout),
            vertex: wgpu::VertexState { module: &finish_module, entry_point: Some("vs"), compilation_options: Default::default(), buffers: &[] },
            fragment: Some(wgpu::FragmentState {
                module: &finish_module,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                // (It writes every pixel: no blending.)
                targets: &[Some(wgpu::ColorTargetState { format: wgpu::TextureFormat::Rgba8Unorm, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });
        let finish_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku canvas finish uniform"),
            size: std::mem::size_of::<FinishUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = |filter: wgpu::FilterMode, label: &str| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some(label),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                mipmap_filter: wgpu::MipmapFilterMode::Nearest,
                ..Default::default()
            })
        };
        let linear = sampler(wgpu::FilterMode::Linear, "inku canvas linear");
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku canvas frame uniform"),
            size: std::mem::size_of::<FrameUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("compositor pipeline failed ({error})"));
        }
        // Optional: without it, brush results reach the screen through the readback only.
        let scatter_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let scatter_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku brush scatter into resident tiles"),
            source: wgpu::ShaderSource::Wgsl(SCATTER_SHADER.into()),
        });
        let scatter = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("inku brush scatter into resident tiles"),
            layout: None,
            module: &scatter_module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let scatter = match pollster::block_on(scatter_scope.pop()) {
            None => Some(scatter),
            Some(error) => {
                crate::log::warn(format!("GPU brush-to-canvas path unavailable ({error}); strokes show through the readback"));
                None
            }
        };
        let page_layers = PAGE_LAYERS.min(device.limits().max_texture_array_layers).max(1);
        let device_local = device_local_bytes(device).unwrap_or(0);
        let level0_layer_bytes = page_layer_bytes(device, page_layers).unwrap_or_else(level0_texel_bytes);
        crate::log::fact(
            "gpu_device_local_memory",
            format!("{}; a full-resolution atlas tile takes {} KiB", crate::perf::format_bytes(device_local), level0_layer_bytes >> 10),
        );
        Ok(GpuCanvas {
            fence: FrameFence::new(context.clone()),
            context,
            display,
            pipeline,
            frame_layout,
            atlas_layout,
            linear,
            uniform,
            instances: None,
            instance_capacity: 0,
            pages: Default::default(),
            lists: Rc::new(RefCell::new(FreeLists::default())),
            targets: vec![probe],
            last: None,
            finish_pipeline,
            finish_layout,
            finish_uniform,
            content: None,
            page_layers,
            device_local,
            level0_layer_bytes,
            tick: 0,
            staged: Vec::new(),
            window_scratch: Vec::new(),
            copies: Vec::new(),
            staging: None,
            window_buf: None,
            window_used: 0,
            float: None,
            scatter,
            overlay: None,
            overlay_failed: false,
        })
    }

    /// The selection overlay renderer (see `selection.rs`), made on first use.
    pub(crate) fn selection_overlay(&mut self) -> Option<&mut SelectionOverlay> {
        if self.overlay.is_none() && !self.overlay_failed {
            match SelectionOverlay::new(self.context.clone(), self.display.clone()) {
                Ok(overlay) => self.overlay = Some(overlay),
                Err(reason) => {
                    crate::log::warn(format!("GPU selection overlay off: {reason}; using the GSK overlay"));
                    self.overlay_failed = true;
                }
            }
        }
        self.overlay.as_mut()
    }

    /// The overlay failed: off for good (the GSK overlay draws the selection from now on).
    pub(crate) fn drop_selection_overlay(&mut self) {
        self.overlay = None;
        self.overlay_failed = true;
    }

    /// A free slot for a tile picture of `side` x `side` texels (side = BUF >> exp).
    pub(crate) fn alloc(&mut self, exp: u8) -> Option<Rc<GpuSlot>> {
        let exp = exp.min(4);
        let free = self.lists.borrow_mut().free[exp as usize].pop();
        let (page, layer) = match free {
            Some(slot) => slot,
            None => {
                // A new page: its first layer is handed out, the rest go to the free list.
                let side = (crate::doc::BUF as u32) >> exp;
                let device = &self.context.device;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("inku canvas tile atlas"),
                    size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: self.page_layers },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    // (Storage: reduced tiles are written straight in by the GPU mip pass.)
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
                let bind = |sampler: &wgpu::Sampler| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku canvas atlas page"),
                        layout: &self.atlas_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                        ],
                    })
                };
                let linear = bind(&self.linear);
                let pages = &mut self.pages[exp as usize];
                let page = u16::try_from(pages.len()).ok()?;
                pages.push(Page { texture, linear });
                let mut lists = self.lists.borrow_mut();
                // Hand out low layers first (pop takes from the back).
                lists.free[exp as usize].extend((1..self.page_layers as u16).rev().map(|l| (page, l)));
                (page, 0)
            }
        };
        self.lists.borrow_mut().generation += 1;
        Some(Rc::new(GpuSlot { exp, page, layer, lists: self.lists.clone() }))
    }

    /// The part of a slot `region` (x, y, w, h in texels; None = all) covers, clipped to it.
    fn clip_region(slot: &GpuSlot, region: Option<(i32, i32, i32, i32)>) -> (u32, u32, u32, u32) {
        let side = (crate::doc::BUF as u32) >> slot.exp;
        let (x, y, w, h) = match region {
            Some((x, y, w, h)) => (x.max(0) as u32, y.max(0) as u32, w.max(0) as u32, h.max(0) as u32),
            None => (0, 0, side, side),
        };
        let (x, y) = (x.min(side), y.min(side));
        (x, y, w.min(side - x), h.min(side - y))
    }

    /// Write `region` (x, y, w, h in texels; None = all) of a tile picture into its slot.
    pub(crate) fn upload(&mut self, slot: &Rc<GpuSlot>, pixels: &[u8], region: Option<(i32, i32, i32, i32)>) {
        let side = (crate::doc::BUF as u32) >> slot.exp;
        let (x, y, w, h) = Self::clip_region(slot, region);
        if w == 0 || h == 0 || pixels.len() < (side * side * 4) as usize {
            return;
        }
        let start = ((y * side + x) * 4) as usize;
        self.upload_block(slot, (x, y, w, h), &pixels[start..], side * 4);
    }

    /// Write `region` (None = all) of a full-resolution tile's picture into its (level 0) slot,
    /// building just that part of the picture from the document's tiles (see `TileWindow`):
    /// the document keeps no bordered copy, so this is the one place its border is put together.
    /// A big region is put together straight in wgpu's upload memory (one pass over its bytes,
    /// as many as uploading a ready picture costs); a small one goes through the staging batch.
    pub(crate) fn upload_window(&mut self, slot: &Rc<GpuSlot>, window: &crate::doc::TileWindow, region: Option<(i32, i32, i32, i32)>) {
        if slot.exp != 0 {
            return;
        }
        let (x, y, w, h) = Self::clip_region(slot, region);
        if w == 0 || h == 0 {
            return;
        }
        let r = crate::raster::IRect { x0: x as i32, y0: y as i32, x1: (x + w) as i32, y1: (y + h) as i32 };
        if w * h * 4 >= DIRECT_UPLOAD_BYTES {
            let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let bytes = row as u64 * h as u64;
            let capacity = WINDOW_BATCH_TILES * (crate::doc::BUF * crate::doc::BUF * 4) as u64;
            if self.window_used + bytes > capacity {
                self.flush_uploads();
            }
            let buffer = self.window_buf.get_or_insert_with(|| {
                self.context.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("inku canvas window uploads"),
                    size: capacity,
                    usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            let offset = self.window_used;
            if let Some(mut view) = wgpu::BufferSize::new(bytes).and_then(|size| self.context.queue.write_buffer_with(buffer, offset, size)) {
                let at = |i: usize| (i / w as usize) * row as usize + (i % w as usize) * 4;
                window.runs(r, |i, run| match run {
                    Ok(px) => view.slice(at(i)..at(i) + px.len() * 4).copy_from_slice(crate::doc::as_bytes(px)),
                    Err(n) => view.slice(at(i)..at(i) + n * 4).fill(0),
                });
                drop(view);
                self.window_used += bytes;
                self.copies.push(StagedCopy { slot: slot.clone(), x, y, w, h, offset, row, window: true });
                crate::perf::texture_upload(w as u64 * h as u64 * 4);
                self.lists.borrow_mut().generation += 1;
                return;
            }
        }
        let mut block = std::mem::take(&mut self.window_scratch);
        block.resize((w * h) as usize, 0);
        window.write_rect(r, &mut block);
        self.upload_block(slot, (x, y, w, h), crate::doc::as_bytes(&block), w * 4);
        self.window_scratch = block;
    }

    /// Write the texels (x, y, w, h) of a slot from `pixels`, which starts at the block's first
    /// texel and has `stride` bytes per row.
    fn upload_block(&mut self, slot: &Rc<GpuSlot>, (x, y, w, h): (u32, u32, u32, u32), pixels: &[u8], stride: u32) {
        if w == 0 || h == 0 || pixels.len() < ((h - 1) * stride + w * 4) as usize {
            return;
        }
        // A big upload (a whole tile) goes straight to wgpu: one copy of its bytes. Small ones
        // (patches, stand-ins) are staged: all of a frame's go to the GPU in one buffer write
        // and one submit (`flush_uploads`); hundreds of small `write_texture` calls cost far more,
        // and copying big ones twice costs more than the call.
        if w * h * 4 >= DIRECT_UPLOAD_BYTES {
            // Staged copies were queued first: they must land first (a queue write runs before
            // the command buffers of the submit it rides with).
            self.flush_uploads();
            let Some(page) = self.pages[slot.exp as usize].get(slot.page as usize) else { return };
            self.context.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels[..((h - 1) * stride + w * 4) as usize],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            crate::perf::texture_upload(w as u64 * h as u64 * 4);
            self.lists.borrow_mut().generation += 1;
            return;
        }
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let offset = self.staged.len() as u64;
        self.staged.resize(self.staged.len() + (row * h) as usize, 0);
        for r in 0..h {
            let src = (r * stride) as usize;
            let dst = offset as usize + (r * row) as usize;
            self.staged[dst..dst + (w * 4) as usize].copy_from_slice(&pixels[src..src + (w * 4) as usize]);
        }
        self.copies.push(StagedCopy { slot: slot.clone(), x, y, w, h, offset, row, window: false });
        crate::perf::texture_upload(w as u64 * h as u64 * 4);
        self.lists.borrow_mut().generation += 1;
    }

    /// Send the staged uploads to the GPU: one buffer write, one copy per tile, one submit.
    fn flush_uploads(&mut self) {
        if self.copies.is_empty() {
            return;
        }
        let device = &self.context.device;
        let bytes = (self.staged.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        if self.staging.as_ref().is_none_or(|b| b.size() < bytes) {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku canvas upload staging"),
                size: bytes.next_power_of_two().max(1 << 20),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let Some(staging) = self.staging.as_ref() else { return };
        if bytes > 0 {
            self.staged.resize(bytes as usize, 0);
            self.context.queue.write_buffer(staging, 0, &self.staged);
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku canvas uploads") });
        // (In the order they were made: a later upload into the same slot lands on top.)
        for copy in &self.copies {
            let Some(page) = self.pages[copy.slot.exp as usize].get(copy.slot.page as usize) else { continue };
            let buffer = match (&self.window_buf, copy.window) {
                (Some(window), true) => window,
                (None, true) => continue,
                _ => staging,
            };
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset: copy.offset, bytes_per_row: Some(copy.row), rows_per_image: Some(copy.h) },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: copy.x, y: copy.y, z: copy.slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: copy.w, height: copy.h, depth_or_array_layers: 1 },
            );
        }
        self.context.queue.submit(Some(encoder.finish()));
        self.staged.clear();
        self.copies.clear();
        self.window_used = 0;
    }

    /// Size of the device's video memory (its largest device-local heap), 0 if unknown.
    pub(crate) fn device_local_bytes(&self) -> u64 {
        self.device_local
    }

    /// Video memory one full-resolution (level 0) tile picture really takes in the atlas: what
    /// the driver asks for a page, per layer. More than its texels on GPUs that pad each layer
    /// to their tiling (RDNA: a 384 x 384 layer is laid out as 512 x 512, 1 MiB, not 576 KiB).
    pub(crate) fn level0_tile_bytes(&self) -> u64 {
        self.level0_layer_bytes.max(level0_texel_bytes())
    }

    /// Whether `reduce_into` and `reduce_resident` can be used for this filter (smooth =
    /// Lanczos3, otherwise the hard centre sample): the device has the atlas mip passes.
    pub(crate) fn can_reduce(&self, smooth: bool) -> bool {
        self.context.supports_atlas_mips(smooth) && self.context.supports_atlas_to_atlas(smooth)
    }

    /// Reduce full-resolution tile pixels by `factor` (Lanczos3 if `smooth`, else the centre
    /// sample) straight into `slots`, on the GPU, without reading anything back. All slots must be
    /// of the matching mip level. False if nothing was done (the caller then prepares the pixels
    /// itself).
    pub(crate) fn reduce_into(&mut self, slots: &[Rc<GpuSlot>], tiles: &[crate::gpu::TileSource<'_>], factor: u32, smooth: bool) -> bool {
        if slots.is_empty() || slots.len() != tiles.len() {
            return false;
        }
        // Staged uploads into these slots are older than this: they must land first.
        self.flush_uploads();
        let exp = factor.trailing_zeros() as u8;
        if slots.iter().any(|slot| slot.exp != exp) {
            return false;
        }
        // One call per atlas page (they are separate textures).
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_by_key(|&i| slots[i].page);
        let mut start = 0;
        while start < order.len() {
            let page_index = slots[order[start]].page;
            let mut end = start;
            while end < order.len() && slots[order[end]].page == page_index {
                end += 1;
            }
            let Some(page) = self.pages[exp as usize].get(page_index as usize) else { return false };
            let group_tiles: Vec<crate::gpu::TileSource<'_>> = order[start..end].iter().map(|&i| tiles[i]).collect();
            let group_layers: Vec<u32> = order[start..end].iter().map(|&i| slots[i].layer as u32).collect();
            if !self.context.mip_into_atlas(&group_tiles, factor, &page.texture, &group_layers, smooth) {
                return false;
            }
            start = end;
        }
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Reduce full-resolution tiles already in the atlas (`sources`, level 0) by `factor` into
    /// `targets` (of that level), GPU to GPU, with the filter `smooth` picks (see `reduce_into`).
    /// False if nothing was done.
    pub(crate) fn reduce_resident(&mut self, targets: &[Rc<GpuSlot>], sources: &[Rc<GpuSlot>], factor: u32, smooth: bool) -> bool {
        let exp = factor.trailing_zeros() as u8;
        if targets.is_empty()
            || targets.len() != sources.len()
            || targets.iter().any(|t| t.exp != exp)
            || sources.iter().any(|s| s.exp != 0)
        {
            return false;
        }
        // Pending uploads into the sources (the patch of this very edit) must land first.
        self.flush_uploads();
        let mut order: Vec<usize> = (0..targets.len()).collect();
        order.sort_by_key(|&i| (sources[i].page, targets[i].page));
        let mut start = 0;
        while start < order.len() {
            let (sp, tp) = (sources[order[start]].page, targets[order[start]].page);
            let mut end = start;
            while end < order.len() && sources[order[end]].page == sp && targets[order[end]].page == tp {
                end += 1;
            }
            let (Some(src), Some(dst)) = (self.pages[0].get(sp as usize), self.pages[exp as usize].get(tp as usize)) else {
                return false;
            };
            let src_layers: Vec<u32> = order[start..end].iter().map(|&i| sources[i].layer as u32).collect();
            let dst_layers: Vec<u32> = order[start..end].iter().map(|&i| targets[i].layer as u32).collect();
            if !self.context.mip_atlas_to_atlas(&src.texture, &src_layers, factor, &dst.texture, &dst_layers, smooth) {
                return false;
            }
            start = end;
        }
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Whether brush results can be written straight into resident tiles (`scatter_brush`).
    pub(crate) fn can_scatter(&self) -> bool {
        self.scatter.is_some()
    }

    /// The scatter-table code of a level-0 slot (see `scatter_brush`).
    pub(crate) fn slot_code(slot: &GpuSlot) -> Option<u32> {
        (slot.exp == 0).then_some(((slot.page as u32) << 16) | slot.layer as u32)
    }

    /// Write brush results into the resident full-resolution tiles: `table` maps every tile of
    /// the layer (`grid` = tiles across, down) to `slot_code` of its level-0 slot, or `NO_SLOT`
    /// (that tile is left alone). Queued after everything submitted so far, so a frame composited
    /// afterwards shows it. False if the device cannot do it (nothing was queued).
    pub(crate) fn scatter_brush(&mut self, outputs: &[crate::gpu::BrushOutput], table: &[u32], grid: (u32, u32)) -> bool {
        if self.scatter.is_none() || table.len() != (grid.0 * grid.1) as usize {
            return false;
        }
        if outputs.is_empty() {
            return true;
        }
        // The resident copies must be complete (staged uploads land first).
        self.flush_uploads();
        let Some(pipeline) = self.scatter.as_ref() else { return false };
        let device = &self.context.device;
        let pages: std::collections::BTreeSet<u32> =
            table.iter().filter(|&&code| code != NO_SLOT).map(|&code| code >> 16).collect();
        if pages.is_empty() {
            return true;
        }
        let table_buffer = {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku scatter tile table"),
                size: (table.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.context.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(table));
            buffer
        };
        let layout = pipeline.get_bind_group_layout(0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku brush scatter") });
        for &page_index in &pages {
            let Some(page) = self.pages[0].get(page_index as usize) else { continue };
            let view = page.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            let uniform = ScatterUniform {
                tiles_w: grid.0,
                tiles_h: grid.1,
                page: page_index,
                tile: crate::doc::TILE,
                gutter: crate::doc::GUTTER,
                buf: crate::doc::BUF,
                pad: [0; 2],
            };
            let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku scatter parameters"),
                size: std::mem::size_of::<ScatterUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.context.queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniform));
            for output in outputs {
                if output.chunks.is_empty() {
                    continue;
                }
                let chunks: Vec<ScatterChunk> = output
                    .chunks
                    .iter()
                    .map(|c| ScatterChunk {
                        x0: c.rect.x0,
                        y0: c.rect.y0,
                        w: c.rect.x1 - c.rect.x0,
                        h: c.rect.y1 - c.rect.y0,
                        painted: c.painted_word,
                        spans: c.span_word,
                        span_shift: c.rect.x0 - c.span_x0,
                        pad: 0,
                    })
                    .collect();
                let (max_w, max_h) = chunks.iter().fold((0, 0), |(w, h), c| (w.max(c.w), h.max(c.h)));
                let chunk_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("inku scatter chunks"),
                    size: (chunks.len() * std::mem::size_of::<ScatterChunk>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.context.queue.write_buffer(&chunk_buffer, 0, bytemuck::cast_slice(&chunks));
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inku scatter bindings"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: output.buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: chunk_buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: table_buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: uniform_buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&view) },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku brush scatter"), timestamp_writes: None });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((max_w.max(1) as u32).div_ceil(16), (max_h.max(1) as u32).div_ceil(16), chunks.len() as u32);
            }
        }
        self.context.queue.submit(Some(encoder.finish()));
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Composite `frame` and hand it to GTK as one texture. None if the GPU path failed (the
    /// caller then switches back to the GSK tile path).
    pub(crate) fn render(&mut self, view: FrameView, frame: &Frame) -> Option<gdk::Texture> {
        self.tick += 1;
        self.flush_uploads();
        let (lw, lh) = view.size;
        let width = (lw * view.scale).ceil().max(1.0) as u32;
        let height = (lh * view.scale).ceil().max(1.0) as u32;

        // Instances in draw order: layer by layer, and within a layer grouped by atlas page
        // (tiles of one layer never overlap, so their order does not matter). The floating
        // transform goes in between the layers it belongs between.
        let mut insts: Vec<GpuInst> = Vec::new();
        let mut draws: Vec<Draw> = Vec::new();
        let push = |insts: &mut Vec<GpuInst>, draws: &mut Vec<Draw>, inst: GpuInst, source: Source, linear: bool| {
            let start = insts.len() as u32;
            insts.push(inst);
            match draws.last_mut() {
                Some(d) if d.0 == source && d.1 == linear && d.2 + d.3 == start => d.3 += 1,
                _ => draws.push((source, linear, start, 1)),
            }
        };
        let (space, uv_mode) = match frame.space {
            Some(affine) => (affine, 1.0),
            None => (Affine::IDENTITY, 0.0),
        };
        let mut xf = [XformUniform::zeroed(); 2];
        xf[0] = XformUniform {
            m: space.m,
            t_uv: [space.t[0], space.t[1], uv_mode, 0.0],
            cm: [1.0, 0.0, 0.0, 1.0],
            ct: [0.0; 4],
            clip: [0.0; 4],
        };
        if let Some((_, f)) = frame.float {
            xf[1] = XformUniform {
                m: f.to_screen.m,
                t_uv: [f.to_screen.t[0], f.to_screen.t[1], 1.0, 0.0],
                cm: f.to_canvas.m,
                ct: [f.to_canvas.t[0], f.to_canvas.t[1], 0.0, 0.0],
                clip: [0.0, 0.0, f.canvas[0], f.canvas[1]],
            };
        }
        let mut float_done = false;
        // (Finished frames draw the floating picture's part outside the canvas over the finished
        // canvas, in `outside`: the finish cuts everything under it to the canvas's shape.)
        let mut outside: Vec<Draw> = Vec::new();
        let finished = frame.finish.is_some();
        let draw_float = |insts: &mut Vec<GpuInst>, draws: &mut Vec<Draw>, outside: &mut Vec<Draw>| {
            let Some((_, f)) = frame.float else { return };
            let [x0, y0, x1, y1] = f.rect;
            for (mode, opacity) in [(1.0, 1.0), (2.0, f.outside_opacity)] {
                if opacity <= 0.0 {
                    continue;
                }
                let into = if mode > 1.5 && finished { &mut *outside } else { &mut *draws };
                let mode = mode + if f.linear { 4.0 } else { 0.0 };
                let inst = GpuInst { rect: f.rect, tex: [x0, y0, x1 - x0, y1 - y0], p: [0.0, opacity, XFORM_FLOAT, mode] };
                push(insts, into, inst, Source::Float, f.linear);
            }
        };
        let smooth_flag = if view.linear { 4.0 } else { 0.0 };
        for (index, (opacity, tiles)) in frame.layers.iter().enumerate() {
            if !float_done && frame.float.is_some_and(|(after, _)| after == index) {
                draw_float(&mut insts, &mut draws, &mut outside);
                float_done = true;
            }
            if tiles.is_empty() || *opacity <= 0.0 {
                continue;
            }
            let page_of = |i: usize| (tiles[i].0.exp, tiles[i].0.page);
            let mut order: Vec<usize> = (0..tiles.len()).collect();
            // (Usually every tile of a layer is on one page: then there is nothing to sort.)
            if (1..tiles.len()).any(|i| page_of(i) != page_of(0)) {
                order.sort_by_key(|&i| page_of(i));
            }
            for i in order {
                let (slot, rect, tex) = &tiles[i];
                let inst = GpuInst { rect: *rect, tex: *tex, p: [slot.layer as f32, *opacity, XFORM_TILES, smooth_flag] };
                push(&mut insts, &mut draws, inst, Source::Atlas(slot.exp, slot.page), view.linear);
            }
        }
        if !float_done {
            draw_float(&mut insts, &mut draws, &mut outside);
        }
        let finish = frame.finish.map(|f| f.uniform(view.scale));
        let shape = frame.finish.map_or(ShapeUniform::NONE, |f| f.shape_uniform());

        // Nothing changed since the last frame: GTK gets the same texture (no damage, no work).
        let generation = self.lists.borrow().generation;
        let same_layers = self.last.as_ref().is_some_and(|last| {
            last.view == view && last.xf == xf && last.generation == generation && last.insts == insts && last.draws == draws
        });
        if same_layers && let Some(last) = &self.last && last.finish == finish {
            if !OFFSCREEN_FRAMES.load(Ordering::Relaxed) {
                last.unshown.store(false, Ordering::Release); // on screen now: it rests again
            }
            return Some(last.texture.clone());
        }
        // Finished, the layers are composited into a private image that is kept: when only the
        // finish changed (the checker fading), that composite is not redone.
        let mut recomposite = true;
        if finished {
            let fits = self.content.as_ref().is_some_and(|c| (c.2, c.3) == (width, height));
            if !fits {
                let texture = self.context.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("inku canvas layers"),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                    view_formats: &[],
                });
                let view = texture.create_view(&Default::default());
                self.content = Some((texture, view, width, height));
            }
            recomposite = !(fits && same_layers && self.last.as_ref().is_some_and(|l| l.finish.is_some()));
        }

        let target_index = self.acquire_target(width, height)?;
        let device = &self.context.device;
        let queue = &self.context.queue;

        let (uv0, uvdx, uvdy) = view.uv_basis();
        let uniform = FrameUniform { size: [lw, lh], scale: view.scale, pad0: 0.0, uv0, uvdx, uvdy, pad1: [0.0; 2], xf, shape };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let needed = (insts.len().max(1) * std::mem::size_of::<GpuInst>()) as u64;
        if self.instances.is_none() || self.instance_capacity < needed {
            let capacity = needed.next_power_of_two().max(64 * 1024);
            self.instances = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku canvas instances"),
                size: capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.instance_capacity = capacity;
        }
        let instances = self.instances.as_ref()?;
        if !insts.is_empty() {
            queue.write_buffer(instances, 0, bytemuck::cast_slice(&insts));
        }
        let frame_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku canvas frame"),
            layout: &self.frame_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instances.as_entire_binding() },
            ],
        });

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku canvas frame") });
        // Every draw of `list`, in order, with the compositor.
        let composite = |pass: &mut wgpu::RenderPass<'_>, list: &[Draw]| {
            pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &frame_bind, &[]);
            // Always the linear sampler: the shader picks the filter itself (`fs`).
            for &(source, _, first, count) in list {
                let bind = match source {
                    Source::Atlas(exp, page) => {
                        let Some(page) = self.pages[exp as usize].get(page as usize) else { continue };
                        &page.linear
                    }
                    Source::Float => {
                        let Some((_, _, linear_bind)) = self.float.as_ref() else { continue };
                        linear_bind
                    }
                };
                pass.set_bind_group(1, bind, &[]);
                pass.draw(0..6, first..first + count);
            }
        };
        let begin = |encoder: &'_ mut wgpu::CommandEncoder, view: &wgpu::TextureView, label: &'static str| {
            encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(label),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                })
                .forget_lifetime()
        };
        let target_view = &self.targets[target_index].view;
        match (&finish, &self.content) {
            (Some(finish), Some((_, content_view, _, _))) => {
                if recomposite {
                    let mut pass = begin(&mut encoder, content_view, "inku canvas composite");
                    composite(&mut pass, &draws);
                }
                queue.write_buffer(&self.finish_uniform, 0, bytemuck::bytes_of(finish));
                let finish_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inku canvas finish"),
                    layout: &self.finish_layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.finish_uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(content_view) },
                    ],
                });
                let mut pass = begin(&mut encoder, target_view, "inku canvas finish");
                pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
                pass.set_pipeline(&self.finish_pipeline);
                pass.set_bind_group(0, &finish_bind, &[]);
                pass.draw(0..3, 0..1);
                composite(&mut pass, &outside);
            }
            _ => {
                let mut pass = begin(&mut encoder, target_view, "inku canvas composite");
                composite(&mut pass, &draws);
            }
        }
        let commands = encoder.finish();
        if let Some(error) = pollster::block_on(scope.pop()) {
            crate::log::warn(format!("GPU canvas frame failed ({error}); back to the GSK tile path"));
            return None;
        }
        // GTK reads the image as soon as it has the texture: the composite must be finished
        // first (fenced on the GPU, or waited for here: `FrameFence`).
        if let Err(why) = self.fence.submit(commands, &self.targets[target_index]) {
            crate::log::warn(format!("GPU canvas frame {why}; back to the GSK tile path"));
            return None;
        }

        let target = &mut self.targets[target_index];
        match target.hand_to_gtk(&self.display, self.tick) {
            Ok(texture) => {
                let unshown = target.unshown.clone();
                self.last = Some(LastFrame { view, xf, insts, draws, generation, finish, texture: texture.clone(), unshown });
                Some(texture)
            }
            Err(error) => {
                crate::log::warn(format!("GTK refused the GPU canvas image ({error}); back to the GSK tile path"));
                None
            }
        }
    }

    fn acquire_target(&mut self, width: u32, height: u32) -> Option<usize> {
        acquire_target(&mut self.targets, &self.context.device, width, height, SharedFormat::RGBA8, MAX_TARGETS)
    }

    /// Show `texture` as the floating transform picture from now on (uploaded once per picture:
    /// `id` names it, and the same id again does nothing).
    pub(crate) fn set_float(&mut self, id: u64, texture: &gdk::Texture) -> bool {
        if self.float.as_ref().is_some_and(|f| f.0 == id) {
            return true;
        }
        let (w, h) = (texture.width().max(1) as u32, texture.height().max(1) as u32);
        let limit = self.context.device.limits().max_texture_dimension_2d;
        if w > limit || h > limit {
            return false;
        }
        let mut downloader = gdk::TextureDownloader::new(texture);
        downloader.set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);
        let (bytes, stride) = downloader.download_bytes();
        let device = &self.context.device;
        let gpu_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku floating transform picture"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.context.queue.write_texture(
            gpu_texture.as_image_copy(),
            &bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride as u32), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        let view = gpu_texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let bind = |sampler: &wgpu::Sampler| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku floating picture"),
                layout: &self.atlas_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                ],
            })
        };
        let linear = bind(&self.linear);
        self.float = Some((id, gpu_texture, linear));
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Forget the floating picture (the transform ended).
    pub(crate) fn clear_float(&mut self) {
        self.float = None;
    }

    /// The texels of a slot, read back from the GPU (waits for the device: verification only).
    pub(crate) fn read_slot(&mut self, slot: &GpuSlot) -> Option<Vec<u8>> {
        self.flush_uploads();
        let side = (crate::doc::BUF as u32) >> slot.exp;
        let page = self.pages[slot.exp as usize].get(slot.page as usize)?;
        let device = &self.context.device;
        let row = (side * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku slot readback (verification)"),
            size: row as u64 * side as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &page.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: slot.layer as u32 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        );
        self.context.queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = buffer.slice(..).get_mapped_range().ok()?;
        let mut out = Vec::with_capacity((side * side * 4) as usize);
        for y in 0..side {
            let start = (y * row) as usize;
            out.extend_from_slice(&data[start..start + (side * 4) as usize]);
        }
        Some(out)
    }

    /// `read_slot` for many slots with one submit and one wait (verification).
    pub(crate) fn read_slots(&mut self, slots: &[&GpuSlot]) -> Option<Vec<Vec<u8>>> {
        self.flush_uploads();
        let device = &self.context.device;
        let mut layout = Vec::with_capacity(slots.len());
        let mut size = 0u64;
        for slot in slots {
            let side = (crate::doc::BUF as u32) >> slot.exp;
            let row = (side * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            layout.push((size, side, row));
            size += (row as u64 * side as u64).next_multiple_of(256);
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku slots readback (verification)"),
            size: size.max(256),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for (slot, &(offset, side, row)) in slots.iter().zip(&layout) {
            let page = self.pages[slot.exp as usize].get(slot.page as usize)?;
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(row), rows_per_image: None },
                },
                wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            );
        }
        self.context.queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        let data = buffer.slice(..).get_mapped_range().ok()?;
        let mut all = Vec::with_capacity(slots.len());
        for &(offset, side, row) in &layout {
            let mut out = Vec::with_capacity((side * side * 4) as usize);
            for y in 0..side as u64 {
                let start = (offset + y * row as u64) as usize;
                out.extend_from_slice(&data[start..start + (side * 4) as usize]);
            }
            all.push(out);
        }
        Some(all)
    }

    /// The image the last composite drew (RGBA, width, height): verification only.
    /// The layers as last composited (before any finish: what the document should look like).
    pub(crate) fn read_last_frame(&self) -> Option<(Vec<u8>, u32, u32)> {
        if self.last.as_ref().is_some_and(|l| l.finish.is_some())
            && let Some((texture, _, w, h)) = &self.content
        {
            return Some((read_image(&self.context, texture, *w, *h), *w, *h));
        }
        let index = self.targets.iter().enumerate().max_by_key(|(_, t)| t.age)?.0;
        let t = &self.targets[index];
        Some((self.read_target(index), t.width, t.height))
    }

    /// Bumped by every slot allocation, release and upload.
    pub(crate) fn generation(&self) -> u64 {
        self.lists.borrow().generation
    }

    /// GPU memory held by the atlases and output images, for the diagnostic log.
    pub(crate) fn memory_bytes(&self) -> u64 {
        let pages: u64 = (0..5)
            .map(|exp| {
                let side = (crate::doc::BUF as u64) >> exp;
                self.pages[exp].len() as u64 * side * side * 4 * self.page_layers as u64
            })
            .sum();
        let targets: u64 = self.targets.iter().map(|t| t.stride as u64 * t.height as u64).sum();
        pages + targets
    }

    /// Read an output image back (tests and verification only).
    fn read_target(&self, index: usize) -> Vec<u8> {
        let t = &self.targets[index];
        read_image(&self.context, &t.texture, t.width, t.height)
    }
}

/// An output image's pixels (tightly packed RGBA rows), read back from the GPU.
fn read_image(context: &GpuContext, texture: &wgpu::Texture, width: u32, height: u32) -> Vec<u8> {
    let device = &context.device;
    let row = (width * 4).next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        wgpu::Extent3d { width: width, height: height, depth_or_array_layers: 1 },
    );
    context.queue.submit(Some(encoder.finish()));
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        let start = (y * row) as usize;
        out.extend_from_slice(&data[start..start + (width * 4) as usize]);
    }
    out
}

/// A plain glib handle type check (keeps `glib` used when tests are off).
#[allow(dead_code)]
fn _assert_types(_: glib::Bytes) {}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn upright_view_maps_the_quad_straight_onto_the_texture() {
        let v = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        assert_eq!(v.uv_basis(), ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]));
    }

    #[test]
    fn mirrored_and_turned_views_map_corners_like_gsk() {
        // Mirrored left-right: the quad's left edge shows the texture's right edge.
        let m = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (1.0, 0.0), flip: (-1.0, 1.0), linear: false };
        assert_eq!(m.uv_basis(), ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]));
        // A quarter turn clockwise (GSK rotate 90): the quad's top-left shows the texture's bottom-left.
        let q = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (0.0, 1.0), flip: (1.0, 1.0), linear: false };
        assert_eq!(q.uv_basis(), ([0.0, 1.0], [0.0, -1.0], [1.0, 0.0]));
    }

    /// A GPU canvas on this machine, or None (no display / GPU / dmabuf export: the test skips).
    /// GTK may only be used from one thread, so the GTK-using tests run one at a time.
    pub(crate) fn test_canvas() -> Option<(GpuCanvas, std::sync::MutexGuard<'static, ()>)> {
        static GTK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let guard = GTK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::gpu::initialize_async();
        let started = std::time::Instant::now();
        while !crate::gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        if !gtk4::is_initialized() && gtk4::init().is_err() {
            eprintln!("no display: skipping");
            return None;
        }
        match GpuCanvas::try_new() {
            Ok(canvas) => Some((canvas, guard)),
            // Skip only where the machine lacks what is needed; anything else is a real failure.
            Err(reason)
                if ["no GPU device", "no display", "cannot import", "cannot export"].iter().any(|r| reason.contains(r)) =>
            {
                eprintln!("no GPU canvas on this machine ({reason}): skipping");
                None
            }
            Err(reason) => panic!("the GPU canvas failed to start: {reason}"),
        }
    }

    /// The selection overlay builds, draws a mask and a lasso, and puts the ants on the edge:
    /// opaque-ish right at the selection's border, nothing far outside it.
    #[test]
    fn selection_overlay_draws_ants_on_the_edge() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let Some(overlay) = canvas.selection_overlay() else { panic!("the selection overlay failed to build") };
        // A 64x64 canvas, its middle 32x32 selected, shown 1:1 in a 64x64 window.
        let mut mask = vec![0u8; 64 * 64];
        for y in 16..48 {
            mask[y * 64 + 16..y * 64 + 48].fill(255);
        }
        overlay.set_mask(7, 64, 64, &mask);
        let band = Band { dir: (1.0, 0.0), period: 100.0, speed: 10.0, rgb: (1.0, 1.0, 1.0), peak: 0.0 };
        let o = Overlay {
            size: (64.0, 64.0),
            scale: 1.0,
            to_canvas: Affine::IDENTITY,
            canvas: (64.0, 64.0),
            to_mask: Affine::IDENTITY,
            mask_extent: (64.0, 64.0),
            coverage: Coverage::Mask(7),
            time: 0.0,
            fade: 1.0,
            tint: (0.0, 0.0, 0.0, 0.0),
            bands: [band, band],
            origin: (0.0, 0.0),
            accent: (0.2, 0.55, 1.0),
            glow: (0.0, 0.0, 0.0, 0.0),
            glow_colours: ([1.0; 3], [1.0; 3], 0.0, 0.3),
            lasso: vec![(2.0, 60.0), (30.0, 60.0), (60.0, 60.0)],
            pulses: Vec::new(),
        };
        let _texture = overlay.render(&o).expect("the overlay renders");
        let bytes = overlay.read_newest();
        let alpha = |x: usize, y: usize| bytes[(y * 64 + x) * 4 + 3];
        assert!(alpha(16, 32) > 100, "ants on the left edge: {}", alpha(16, 32));
        assert!(alpha(32, 16) > 100, "ants on the top edge: {}", alpha(32, 16));
        assert!(alpha(32, 32) < 10, "nothing in the middle: {}", alpha(32, 32));
        assert!(alpha(4, 4) < 10, "nothing far outside: {}", alpha(4, 4));
        assert!(alpha(20, 60) > 100, "the lasso line: {}", alpha(20, 60));
    }

    /// A floating transform's selection: the mask has its own space, carried by the box. Here the
    /// box halves it (screen -> mask is x2), so the square 16..48 of the mask shows at 8..24.
    #[test]
    fn transform_mask_follows_its_box() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let Some(overlay) = canvas.selection_overlay() else { panic!("the selection overlay failed to build") };
        let mut mask = vec![0u8; 64 * 64];
        for y in 16..48 {
            mask[y * 64 + 16..y * 64 + 48].fill(255);
        }
        overlay.set_mask(9, 64, 64, &mask);
        let band = Band { dir: (1.0, 0.0), period: 100.0, speed: 10.0, rgb: (1.0, 1.0, 1.0), peak: 0.0 };
        let o = Overlay {
            size: (64.0, 64.0),
            scale: 1.0,
            to_canvas: Affine::IDENTITY,
            canvas: (64.0, 64.0),
            to_mask: Affine { m: [2.0, 0.0, 0.0, 2.0], t: [0.0, 0.0] },
            mask_extent: (64.0, 64.0),
            coverage: Coverage::Mask(9),
            time: 0.0,
            fade: 1.0,
            tint: (0.0, 0.0, 0.0, 0.0),
            bands: [band, band],
            origin: (0.0, 0.0),
            accent: (0.2, 0.55, 1.0),
            glow: (0.0, 0.0, 0.0, 0.0),
            glow_colours: ([1.0; 3], [1.0; 3], 0.0, 0.3),
            lasso: Vec::new(),
            pulses: Vec::new(),
        };
        let _texture = overlay.render(&o).expect("the overlay renders");
        let bytes = overlay.read_newest();
        let alpha = |x: usize, y: usize| bytes[(y * 64 + x) * 4 + 3];
        assert!(alpha(8, 16) > 100, "ants on the moved left edge: {}", alpha(8, 16));
        assert!(alpha(16, 16) < 10, "nothing in the moved middle: {}", alpha(16, 16));
        assert!(alpha(16, 24) > 100, "ants on the moved bottom edge: {}", alpha(16, 24));
        assert!(alpha(32, 32) < 10, "nothing where the mask is unmoved: {}", alpha(32, 32));
    }

    /// An undo ripple just started: a flash on the changed square, nothing far from it.
    #[test]
    fn undo_ripple_flashes_what_changed() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let Some(overlay) = canvas.selection_overlay() else { panic!("the selection overlay failed to build") };
        // Distance to the square 16..48 (screen px = texels here), encoded as the shader reads it.
        let mut field = vec![0u8; 64 * 64];
        for y in 0..64 {
            for x in 0..64 {
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let out = ((16.0 - fx).max(fx - 48.0).max(0.0)).hypot((16.0 - fy).max(fy - 48.0).max(0.0));
                let inn = (fx - 16.0).min(48.0 - fx).min(fy - 16.0).min(48.0 - fy);
                let d = if out > 0.0 { out } else { -inn };
                field[y * 64 + x] = (((d + 12.0) / 52.0).clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
        let band = Band { dir: (1.0, 0.0), period: 100.0, speed: 10.0, rgb: (1.0, 1.0, 1.0), peak: 0.0 };
        let o = Overlay {
            size: (64.0, 64.0),
            scale: 1.0,
            to_canvas: Affine::IDENTITY,
            canvas: (64.0, 64.0),
            to_mask: Affine::IDENTITY,
            mask_extent: (64.0, 64.0),
            coverage: Coverage::Nothing,
            time: 0.0,
            fade: 1.0,
            tint: (0.0, 0.0, 0.0, 0.0),
            bands: [band, band],
            origin: (0.0, 0.0),
            accent: (0.2, 0.55, 1.0),
            glow: (0.0, 0.0, 0.0, 0.0),
            glow_colours: ([1.0; 3], [1.0; 3], 0.0, 0.3),
            lasso: Vec::new(),
            pulses: vec![PulseDraw {
                id: 1,
                field: std::sync::Arc::new(field),
                size: (64, 64),
                rect: (0.0, 0.0, 64.0, 64.0),
                margin: 16.0,
                span: 64.0,
                t: 0.01,
                fade: 1.0,
                near: (1.0, 0.8, 0.3),
                far: (1.0, 0.4, 0.5),
            }],
        };
        let _texture = overlay.render(&o).expect("the overlay renders");
        let bytes = overlay.read_newest();
        let alpha = |x: usize, y: usize| bytes[(y * 64 + x) * 4 + 3];
        assert!(alpha(32, 32) > 60, "the flash on the changed square: {}", alpha(32, 32));
        assert!(alpha(1, 1) < alpha(32, 32) / 2, "fainter far away: {} vs {}", alpha(1, 1), alpha(32, 32));
    }

    /// Mips reduced straight into the atlas are the very texels the read-back GPU path makes.
    #[test]
    fn atlas_mips_match_the_read_back_gpu_filter() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        if !canvas.can_reduce(true) {
            eprintln!("no atlas mip pass: skipping");
            return;
        }
        let side = crate::doc::BUF as usize;
        // A busy, premultiplied test picture.
        let tile: Vec<u32> = (0..side * side)
            .map(|i| {
                let (x, y) = ((i % side) as u32, (i / side) as u32);
                let a = ((x * 7 + y * 3) % 256) as u8;
                let c = |k: u32| (((x ^ y) * k) % 256) as u8;
                u32::from_ne_bytes([c(5).min(a), c(11).min(a), c(17).min(a), a])
            })
            .collect();
        for factor in [2u32, 4, 16] {
            let expected = crate::gpu::lanczos3_downsample_tiles(&[crate::gpu::TileSource::Pixels(&tile[..])], factor)
                .expect("read-back path")
                .remove(0);
            // From uploaded pixels, and from a resident full-resolution copy: the same texels.
            let resident = canvas.alloc(0).unwrap();
            canvas.upload(&resident, crate::doc::as_bytes(&tile), None);
            let from_resident = canvas.alloc(factor.trailing_zeros() as u8).unwrap();
            assert!(canvas.reduce_resident(&[from_resident.clone()], &[resident.clone()], factor, true));
            let slot = canvas.alloc(factor.trailing_zeros() as u8).unwrap();
            assert!(canvas.reduce_into(&[slot.clone()], &[crate::gpu::TileSource::Pixels(&tile[..])], factor, true));
            let dst = side / factor as usize;
            let edge = dst as f32;
            let frame = Frame {
                layers: vec![(1.0, vec![(slot.clone(), [0.0, 0.0, edge, edge], [0.0, 0.0, edge, edge])])],
                space: None,
                float: None,
                finish: None,
            };
            let view = FrameView { size: (edge, edge), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
            canvas.render(view, &frame).expect("composite");
            let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
            let got = canvas.read_target(index);
            let want: Vec<u8> = expected.iter().flat_map(|p| p.to_ne_bytes()).collect();
            assert_eq!(got.len(), want.len());
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(differing, 0, "factor {factor}: {differing} bytes differ");
            let frame = Frame {
                layers: vec![(1.0, vec![(from_resident.clone(), [0.0, 0.0, edge, edge], [0.0, 0.0, edge, edge])])],
                space: None,
                float: None,
                finish: None,
            };
            canvas.render(view, &frame).expect("composite");
            let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
            let got = canvas.read_target(index);
            let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            assert_eq!(differing, 0, "factor {factor}, from the resident copy: {differing} bytes differ");
        }
    }

    /// A full-resolution atlas page must stay within 128 MiB: the allocator places pages in
    /// 256 MiB blocks, and a 144 MB page (256 layers) took a block of its own, 1 MiB of video
    /// memory per 576 KiB tile (measured on RADV through DRM fdinfo). Two pages of 227 layers
    /// share a block: 577 KiB per tile. Each coarser level's page is a quarter of the one above,
    /// so the same holds for them.
    #[test]
    fn atlas_pages_fit_two_to_an_allocator_block() {
        assert!(PAGE_LAYERS as u64 * level0_texel_bytes() <= 128 << 20);
        assert!((PAGE_LAYERS as u64 + 1) * level0_texel_bytes() > 128 << 20, "no layer of the block left unused");
    }

    /// Hard mips on the GPU (the centre sample, uploaded pictures, document windows and resident
    /// copies alike) are bit-identical to the CPU reference (`render::downsample_tile`).
    /// Tolerance: zero; nothing is filtered, every texel is a copy of one source texel.
    #[test]
    fn hard_atlas_mips_match_the_cpu_centre_sample() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        if !canvas.can_reduce(false) {
            eprintln!("no nearest atlas mip pass: skipping");
            return;
        }
        // Every texel different (a wrong offset shows), alpha over its whole range, premultiplied.
        let (w, h) = (900, 700);
        let rgba: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = ((i % w) as u32, (i / w) as u32);
                let a = ((x * 13 + y * 7) % 256) as u8;
                let c = |k: u32| (((x * k) ^ (y * (k + 2))) % 256) as u8;
                [c(5).min(a), c(11).min(a), c(17).min(a), a]
            })
            .collect();
        let stack = crate::doc::LayerStack::from_data(crate::doc::StackData {
            w: w as i32,
            h: h as i32,
            layers: vec![crate::doc::LayerData {
                name: "test".into(),
                visible: true,
                locked: false,
                opacity: 1.0,
                pixels: crate::doc::data_from_pixels(w as i32, h as i32, 4, &rgba),
            }],
            active: 0,
        });
        let side = crate::doc::BUF as usize;
        let window = stack.tile_render_data(0, 1, 1).expect("a picture").pixels;
        let picture = window.to_vec();
        let resident = canvas.alloc(0).unwrap();
        canvas.upload(&resident, crate::doc::as_bytes(&picture), None);
        for factor in [2u32, 4, 8, 16] {
            let want: Vec<u8> = crate::render::downsample_tile(&picture, side, factor as usize, false)
                .iter()
                .flat_map(|p| p.to_ne_bytes())
                .collect();
            let exp = factor.trailing_zeros() as u8;
            let (a, b, c) = (canvas.alloc(exp).unwrap(), canvas.alloc(exp).unwrap(), canvas.alloc(exp).unwrap());
            assert!(canvas.reduce_into(&[a.clone()], &[crate::gpu::TileSource::Pixels(&picture)], factor, false));
            assert!(canvas.reduce_into(&[b.clone()], &[crate::gpu::TileSource::Window(&window)], factor, false));
            assert!(canvas.reduce_resident(&[c.clone()], &[resident.clone()], factor, false));
            for (name, slot) in [("uploaded picture", &a), ("document window", &b), ("resident copy", &c)] {
                let got = canvas.read_slot(slot).expect("read back");
                assert_eq!(got.len(), want.len());
                let differing = got.iter().zip(&want).filter(|(g, w)| g != w).count();
                assert_eq!(differing, 0, "1/{factor} from the {name}: {differing} bytes differ from the CPU");
            }
        }
    }

    /// A tile picture put together from the document's tiles (`upload_window`: whole, a big
    /// region straight in wgpu's upload memory, a small one through the staging batch; and the
    /// atlas mip pass fed from the window) gives exactly the texels of the ready-made picture.
    #[test]
    fn window_uploads_match_the_assembled_picture() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        // Busy pixels with gaps: some neighbours of the tiles below are missing.
        let (w, h) = (900, 700);
        let rgba: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = ((i % w) as u32, (i / w) as u32);
                let gap = (300..560).contains(&x) && y < 250;
                let a = if gap { 0 } else { ((x * 13 + y * 7) % 251) as u8 };
                [(x * 5 % 256) as u8, (y * 3 % 256) as u8, ((x ^ y) % 256) as u8, a]
            })
            .collect();
        let stack = crate::doc::LayerStack::from_data(crate::doc::StackData {
            w: w as i32,
            h: h as i32,
            layers: vec![crate::doc::LayerData {
                name: "test".into(),
                visible: true,
                locked: false,
                opacity: 1.0,
                pixels: crate::doc::data_from_pixels(w as i32, h as i32, 4, &rgba),
            }],
            active: 0,
        });
        for (tx, ty) in [(1, 1), (2, 0), (1, 0)] {
            let window = stack.tile_render_data(0, tx, ty).expect("a picture").pixels;
            let picture = window.to_vec();
            let regions = [None, Some((10, 20, 300, 200)), Some((70, 3, 9, 5))];
            let reference = canvas.alloc(0).unwrap();
            canvas.upload(&reference, crate::doc::as_bytes(&picture), None);
            let want = canvas.read_slot(&reference).expect("read back");
            for region in regions {
                let slot = canvas.alloc(0).unwrap();
                // Start from the picture with one region wrong, then upload just that region.
                let mut stale = picture.clone();
                if let Some((x, y, rw, rh)) = region {
                    for yy in y..y + rh {
                        for xx in x..x + rw {
                            stale[(yy * crate::doc::BUF + xx) as usize] = 0xdead_beef;
                        }
                    }
                    canvas.upload(&slot, crate::doc::as_bytes(&stale), None);
                }
                canvas.upload_window(&slot, &window, region);
                let got = canvas.read_slot(&slot).expect("read back");
                assert!(got == want, "tile {tx},{ty} region {region:?} differs");
            }
            if canvas.can_reduce(true) {
                for factor in [2u32, 8] {
                    let exp = factor.trailing_zeros() as u8;
                    let (a, b) = (canvas.alloc(exp).unwrap(), canvas.alloc(exp).unwrap());
                    assert!(canvas.reduce_into(&[a.clone()], &[crate::gpu::TileSource::Pixels(&picture)], factor, true));
                    assert!(canvas.reduce_into(&[b.clone()], &[crate::gpu::TileSource::Window(&window)], factor, true));
                    assert!(canvas.read_slot(&a) == canvas.read_slot(&b), "tile {tx},{ty} mip 1/{factor} differs");
                }
                let read_back = crate::gpu::lanczos3_downsample_tiles(&[crate::gpu::TileSource::Window(&window)], 4);
                let expected = crate::gpu::lanczos3_downsample_tiles(&[crate::gpu::TileSource::Pixels(&picture)], 4);
                assert!(read_back == expected, "tile {tx},{ty}: read-back mips differ");
            }
        }
    }

    /// The floating picture is full strength inside the canvas and faded outside it; tiles in
    /// canvas space go through the frame's affine map (here: a quarter turn).
    #[test]
    fn floating_picture_and_rolled_tiles() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let side = crate::doc::BUF as usize;
        // A tile whose left half is red and right half blue (opaque).
        let tile: Vec<u8> = (0..side * side)
            .flat_map(|i| if i % side < side / 2 { [255, 0, 0, 255] } else { [0, 0, 255, 255] })
            .collect();
        let slot = canvas.alloc(0).unwrap();
        canvas.upload(&slot, &tile, None);
        let s = side as f32;
        // Canvas space = the tile's own pixels; screen = turned a quarter clockwise, then moved
        // right by the tile's height: canvas (x, y) -> screen (s - y, x).
        let space = Affine { m: [0.0, 1.0, -1.0, 0.0], t: [s, 0.0] };
        let frame = Frame { layers: vec![(1.0, vec![(slot.clone(), [0.0, 0.0, s, s], [0.0, 0.0, s, s])])], space: Some(space), float: None, finish: None };
        let view = FrameView { size: (s, s), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let px = canvas.read_target(index);
        let at = |x: usize, y: usize| px[(y * side + x) * 4..(y * side + x) * 4 + 4].to_vec();
        // The red left half of the tile is now the top half of the screen.
        assert_eq!(at(side / 2, 10), vec![255, 0, 0, 255]);
        assert_eq!(at(side / 2, side - 10), vec![0, 0, 255, 255]);

        // A white 40 x 20 floating picture centred at screen (32, 24), canvas 32 x 48 wide.
        let white = gdk::MemoryTexture::new(
            40,
            20,
            gdk::MemoryFormat::R8g8b8a8Premultiplied,
            &glib::Bytes::from_owned(vec![255u8; 40 * 20 * 4]),
            160,
        )
        .upcast::<gdk::Texture>();
        assert!(canvas.set_float(7, &white));
        let place = Affine { m: [1.0, 0.0, 0.0, 1.0], t: [32.0, 24.0] };
        let float = FloatDraw {
            id: 7,
            rect: [-20.0, -10.0, 20.0, 10.0],
            to_screen: place,
            to_canvas: place,
            outside_opacity: 0.4,
            canvas: [32.0, 48.0],
            linear: false,
        };
        let frame = Frame { layers: Vec::new(), space: None, float: Some((0, float)), finish: None };
        let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let px = canvas.read_target(index);
        let at = |x: usize, y: usize| px[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4].to_vec();
        assert_eq!(at(20, 24), vec![255, 255, 255, 255]); // inside the canvas: full strength
        let faded = at(40, 24);
        assert!((faded[3] as i32 - 102).abs() <= 1, "{faded:?}"); // outside: 0.4
        assert_eq!(at(2, 2), vec![0, 0, 0, 0]); // outside the picture
    }

    /// A slot with a staged (not yet sent) upload is not handed to another tile when its own
    /// tile lets go of it: the late copy must never land on someone else's picture.
    #[test]
    fn a_pending_upload_keeps_its_slot_from_being_reused() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let side = crate::doc::BUF as usize;
        let red: Vec<u8> = (0..side * side).flat_map(|_| [255u8, 0, 0, 255]).collect();
        let blue: Vec<u8> = (0..side * side).flat_map(|_| [0u8, 0, 255, 255]).collect();
        let a = canvas.alloc(0).unwrap();
        // A small patch (staged), then tile A is evicted before anything is flushed.
        canvas.upload(&a, &red, Some((10, 10, 8, 8)));
        let a_place = (a.page, a.layer);
        drop(a);
        let b = canvas.alloc(0).unwrap();
        assert_ne!((b.page, b.layer), a_place, "a slot with a staged copy was reused");
        canvas.upload(&b, &blue, None);
        let s = side as f32;
        let frame = Frame { layers: vec![(1.0, vec![(b.clone(), [0.0, 0.0, s, s], [0.0, 0.0, s, s])])], space: None, float: None, finish: None };
        let view = FrameView { size: (s, s), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let px = canvas.read_target(index);
        let at = |x: usize, y: usize| px[(y * side + x) * 4..(y * side + x) * 4 + 4].to_vec();
        assert_eq!(at(12, 12), vec![0, 0, 255, 255]);
    }

    /// The composite matches premultiplied "over" with layer opacity, pixel for pixel.
    /// The finish: layers over the canvas's fill, cut to its shape (round corners gone, one
    /// antialiased edge), and a change of the checker alone does not composite the layers again.
    #[test]
    fn finish_cuts_the_shape_and_fills_under_the_layers() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let side = crate::doc::BUF as usize;
        let red = canvas.alloc(0).unwrap();
        canvas.upload(&red, &(0..side * side).flat_map(|_| [200u8, 0, 0, 255]).collect::<Vec<u8>>(), None);
        let quad = [0.0, 0.0, side as f32, side as f32];
        let fill = [0.2, 0.2, 0.2];
        let finish = |light: f32| Finish {
            to_shape: Affine::IDENTITY,
            px: 1.0,
            shape: CanvasShape::RoundedRect { rect: [0.0, 0.0, 64.0, 48.0], radius: 12.0 },
            snapped: true,
            fill,
            checker: (8.0, light, 0.0),
        };
        // Red on the left half; nothing on the right.
        let frame = |light: f32| Frame {
            layers: vec![(1.0, vec![(red.clone(), [0.0, 0.0, 32.0, 48.0], quad)])],
            space: None,
            float: None,
            finish: Some(finish(light)),
        };
        let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        canvas.render(view, &frame(0.0)).expect("finished frame");
        let newest = |canvas: &GpuCanvas| canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let px = canvas.read_target(newest(&canvas));
        let at = |px: &[u8], x: usize, y: usize| <[u8; 4]>::try_from(&px[(y * 64 + x) * 4..][..4]).unwrap();
        assert_eq!(at(&px, 0, 0), [0, 0, 0, 0], "a round corner is cut away");
        assert_eq!(at(&px, 63, 47), [0, 0, 0, 0], "every corner");
        assert_eq!(at(&px, 10, 24), [200, 0, 0, 255], "the layers inside");
        assert_eq!(at(&px, 50, 24), [51, 51, 51, 255], "the fill where no layer is");
        assert_eq!(at(&px, 0, 24)[3], 255, "straight snapped edges are whole pixels");
        let edge = at(&px, 3, 3)[3]; // (centre 3.5: right on the corner's arc, 12 px about (12, 12))
        assert!(edge > 0 && edge < 255, "the arc is antialiased: {edge}");
        // Only the checker changes: same layers, a new image, the composite kept.
        let layers_before = canvas.read_last_frame().unwrap().0;
        let before = canvas.last.as_ref().unwrap().texture.clone();
        let after = canvas.render(view, &frame(0.5)).expect("finished again");
        assert_ne!(before, after, "a new finish, a new image");
        assert_eq!(canvas.read_last_frame().unwrap().0, layers_before);
        let px = canvas.read_target(newest(&canvas));
        assert!(at(&px, 52, 20)[0] > 51, "a light checker cell shows: {:?}", at(&px, 52, 20)); // (cell (6, 2))
        // And the very same frame again is the very same image.
        let again = canvas.render(view, &frame(0.5)).expect("same");
        assert_eq!(after, again);
    }

    /// A half-float image's texels, as f32.
    fn read_image_f16(context: &GpuContext, texture: &wgpu::Texture, width: u32, height: u32) -> Vec<f32> {
        let device = &context.device;
        let row = (width * 8).next_multiple_of(256);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: row as u64 * height as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        context.queue.submit(Some(encoder.finish()));
        buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        let data = buffer.slice(..).get_mapped_range().expect("mapped");
        let half = |b: &[u8]| {
            let h = u16::from_le_bytes([b[0], b[1]]) as u32;
            let (exp, man) = ((h >> 10) & 0x1f, h & 0x3ff);
            // (Normal numbers are all these hold.)
            if exp == 0 { 0.0 } else { f32::from_bits(((h >> 15) << 31) | ((exp + 112) << 23) | (man << 13)) }
        };
        (0..height as usize).flat_map(|y| data[y * row as usize..][..width as usize * 8].chunks_exact(2).map(half).collect::<Vec<_>>()).collect()
    }

    /// A half-float shared image (the living background's) goes to GTK and comes back intact:
    /// with more than 8 bits of precision, in this very frame.
    #[test]
    fn half_float_images_reach_gtk() {
        let Some((canvas, _gtk)) = test_canvas() else { return };
        if !SharedFormat::RGBA16F.importable(&canvas.display) {
            eprintln!("GTK cannot import half-float dmabufs here: skipping");
            return;
        }
        let device = &canvas.context.device;
        let mut targets = Vec::new();
        let index = acquire_target(&mut targets, device, 8, 4, SharedFormat::RGBA16F, 4).expect("a half-float image");
        // A value between two 8-bit steps: only a deeper format keeps it.
        let v = 100.25 / 255.0;
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets[index].view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: v, g: 0.5, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let submission = canvas.context.queue.submit(Some(encoder.finish()));
        device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).unwrap();
        // (Not downloaded through GDK: a dmabuf download is finished on GTK's main thread, which
        // no test runs, and waits for it forever.)
        let texture = targets[index].hand_to_gtk(&canvas.display, 1).expect("GTK takes the image");
        assert_eq!((texture.width(), texture.height()), (8, 4));
        let px = read_image_f16(&canvas.context, &targets[index].texture, 8, 4);
        assert!((px[0] - v as f32).abs() < 1e-3, "red {} (wanted {v}): finer than 8 bits", px[0]);
        assert!((px[1] - 0.5).abs() < 1e-3 && px[3] > 0.999, "{:?}", &px[..4]);
    }

    #[test]
    fn composite_matches_the_cpu_over_operator() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        let side = crate::doc::BUF as usize;
        let solid = |rgba: [u8; 4]| -> Vec<u8> { (0..side * side).flat_map(|_| rgba).collect() };
        let bottom = canvas.alloc(0).unwrap();
        let top = canvas.alloc(0).unwrap();
        canvas.upload(&bottom, &solid([200, 40, 20, 255]), None);
        canvas.upload(&top, &solid([0, 60, 100, 128]), None); // premultiplied: half-transparent
        let quad = [0.0, 0.0, side as f32, side as f32];
        let clip = [10.0, 10.0, 50.0, 40.0];
        let frame = Frame {
            layers: vec![(1.0, vec![(bottom.clone(), clip, quad)]), (0.5, vec![(top.clone(), clip, quad)])],
            space: None,
            float: None,
            finish: None,
        };
        let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        let texture = canvas.render(view, &frame).expect("composite");
        assert_eq!((texture.width(), texture.height()), (64, 48));
        let index = canvas.targets.iter().position(|t| t.busy.load(Ordering::Acquire)).unwrap();
        let pixels = canvas.read_target(index);
        let at = |x: usize, y: usize| &pixels[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
        // Outside the clip: transparent. Inside: top (x0.5 opacity) over bottom.
        assert_eq!(at(2, 2), &[0, 0, 0, 0]);
        let expect = |b: f32, t: f32| (t * 0.5 + b * (1.0 - 128.0 / 255.0 * 0.5)).round();
        let got = at(30, 20);
        for (c, (&b, &t)) in [200u8, 40, 20].iter().zip(&[0u8, 60, 100]).enumerate() {
            assert!((got[c] as f32 - expect(b as f32, t as f32)).abs() <= 1.0, "channel {c}: {got:?}");
        }
        assert_eq!(got[3], 255);
        // Nothing changed: the same texture comes back without drawing again.
        let again = canvas.render(view, &frame).unwrap();
        assert_eq!(again, texture);
    }

    /// The frame's image carries a write fence (what GTK waits for before reading it) that
    /// fires only once the frame's GPU work is done, and the pixels are complete by then.
    #[test]
    fn frames_are_fenced_on_the_shared_image() {
        let Some((mut canvas, _gtk)) = test_canvas() else { return };
        if !canvas.fence.on() {
            assert!(!canvas.context.sync_fd || std::env::var("INKU_GPU_FENCE").is_ok_and(|v| v == "0"), "the device can fence but the canvas does not");
            eprintln!("no sync_file semaphores here: frames are waited for on the CPU; skipping");
            return;
        }
        let side = crate::doc::BUF as usize;
        let tile = canvas.alloc(0).unwrap();
        canvas.upload(&tile, &(0..side * side).flat_map(|_| [10u8, 200, 30, 255]).collect::<Vec<u8>>(), None);
        let quad = [0.0, 0.0, 2048.0, 2048.0];
        let clip = [0.0, 0.0, 2048.0, 2048.0];
        for round in 0..3 {
            // Many layers over a big image: GPU work that takes a while.
            let layers = (0..24).map(|_| (0.9, vec![(tile.clone(), clip, quad)])).collect();
            let frame = Frame { layers, space: None, float: None, finish: None };
            let size = 2048.0 + round as f32;
            let view = FrameView { size: (size, size), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
            let texture = canvas.render(view, &frame).expect("composite");
            let done = Arc::new(AtomicBool::new(false));
            let flag = done.clone();
            canvas.context.queue.on_submitted_work_done(move || flag.store(true, Ordering::Release));
            let index = canvas.targets.iter().position(|t| t.busy.load(Ordering::Acquire) && t.width == texture.width() as u32).unwrap();
            // What a reader gets from the dmabuf: its write fences.
            #[repr(C)]
            struct ExportSyncFile {
                flags: u32,
                fd: i32,
            }
            let mut request = ExportSyncFile { flags: 1 /* DMA_BUF_SYNC_READ */, fd: -1 };
            let result = unsafe { libc::ioctl(canvas.targets[index].fd.as_raw_fd(), 0xC008_6202 as libc::c_ulong as _, &mut request) };
            assert!(result == 0 && request.fd >= 0, "no fence to export from the frame's dmabuf");
            let sync = unsafe { OwnedFd::from_raw_fd(request.fd) };
            let mut poll = libc::pollfd { fd: sync.as_raw_fd(), events: libc::POLLIN, revents: 0 };
            assert!(unsafe { libc::poll(&mut poll, 1, 2000) } > 0, "the frame's fence never fired");
            // Fired: the frame's submissions are complete (wgpu sees them done without waiting).
            let _ = canvas.context.device.poll(wgpu::PollType::Poll);
            assert!(done.load(Ordering::Acquire), "the fence fired before the frame's GPU work was done");
            let pixels = canvas.read_target(index);
            let at = |x: usize, y: usize| &pixels[(y * size as usize + x) * 4..(y * size as usize + x) * 4 + 4];
            assert_eq!(at(1000, 1000), &[10, 200, 30, 255]);
        }
    }

    /// Measurement, not a check (`cargo test error_scope_cost -- --ignored --nocapture`): what
    /// the per-frame validation scope costs the UI thread, alone and around a frame-sized encode.
    #[test]
    #[ignore]
    fn error_scope_cost() {
        let Some((canvas, _gtk)) = test_canvas() else { return };
        let device = &canvas.context.device;
        let n = 200_000;
        for round in 0..3 {
            let t = std::time::Instant::now();
            for _ in 0..n {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                assert!(pollster::block_on(scope.pop()).is_none());
            }
            let scope_ns = t.elapsed().as_nanos() as f64 / n as f64;
            // A frame-like encode (an encoder and an empty render-free pass), with and without the scope.
            let m = 20_000;
            let encode = |scoped: bool| {
                let t = std::time::Instant::now();
                for _ in 0..m {
                    let scope = scoped.then(|| device.push_error_scope(wgpu::ErrorFilter::Validation));
                    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                    drop(encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None }));
                    drop(encoder.finish());
                    if let Some(scope) = scope {
                        assert!(pollster::block_on(scope.pop()).is_none());
                    }
                }
                t.elapsed().as_nanos() as f64 / m as f64
            };
            let (bare, scoped) = (encode(false), encode(true));
            eprintln!("round {round}: push+pop {scope_ns:.0} ns; encode {bare:.0} ns bare, {scoped:.0} ns scoped (+{:.0} ns)", scoped - bare);
        }
    }
}
