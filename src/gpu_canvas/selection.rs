//! The selection overlay, drawn by a shader: the glint over what is selected, a soft glow just
//! outside it, the marching ants round it, and the lasso being dragged. The GSK path built the
//! ants and the lasso from stroked paths, which GSK rasterises on the CPU over their whole
//! bounding box (a big lasso cost milliseconds a frame, and a new rasterisation at every zoom).
//! Here:
//!
//! * The selection goes to the GPU once per change, as a coverage mask (R8, canvas-sized, or
//!   halved until it fits the device). One full-window pass samples it bilinearly; the sampled
//!   value and its screen-space derivatives give the signed distance to the edge in screen
//!   pixels, so the ants are one crisp, anti-aliased line at any zoom and any roll, with
//!   nothing rebuilt when the view changes.
//! * The lasso being dragged is one instanced quad per segment, its fragments shaded by their
//!   distance to the segment (round joins come free) with dashes running along its length.
//!
//! * The undo / redo ripple: each step's changed pixels come as a small signed-distance field
//!   (made once, on the CPU, when the step is undone), drawn as one quad over its part of the
//!   canvas. Every frame the shader turns the distance into the ring running out from the
//!   outline, its echo, the flash and the sheen over what changed: a continuous animation at the
//!   display's rate, not a few pre-drawn frames cross-faded.
//!
//! The result is its own shared dmabuf image (a separate pool from the canvas composite, which
//! stays cached while the overlay animates). Any failure turns the overlay off for good; the
//! canvas then draws the selection the GSK way again.

use super::{Affine, Target, create_target, wait_dmabuf_idle, DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR, MAX_TARGETS};
use crate::gpu::GpuContext;
use gtk4::{gdk, glib};
use std::os::fd::AsRawFd;
use std::sync::Arc;
use std::sync::atomic::Ordering;

const SHADER: &str = r#"
struct Sel {
    size: vec2<f32>,    // the window, logical px
    canvas: vec2<f32>,  // canvas size, canvas px
    m: vec4<f32>,       // screen (logical) -> canvas, linear part
    t: vec2<f32>,       // ... and translation
    time: f32,          // seconds
    fade: f32,          // 0..1: the glint fading in after a change
    tint: vec4<f32>,    // straight rgb, alpha: the faint wash over the selection
    g0: vec4<f32>,      // band 0: screen direction (x, y), period (px), speed (px/s)
    g0c: vec4<f32>,     // band 0: rgb, peak alpha
    g1: vec4<f32>,
    g1c: vec4<f32>,
    origin: vec2<f32>,  // where the bands start (screen)
    scale: f32,         // device px per logical px
    mode: f32,          // 0 nothing selected, 1 the mask, 2 everything
    segs: f32,          // lasso segments
    accent: vec3<f32>,
    glow: vec4<f32>,    // the way back: strength (0 = off), gap and reach (screen px), corner radius
    hint0: vec4<f32>,   // the way back: colour at the source, 0 = a light .. 1 = a shadow
    hint1: vec4<f32>,   // ... colour further out, the background's mean lightness (OKLab)
};

struct Seg {
    a: vec2<f32>,       // screen, logical px
    b: vec2<f32>,
    l0: f32,            // length of the lasso before `a`
    kind: f32,          // 0 the lasso, 1 its closing line
    pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> u: Sel;
@group(0) @binding(1) var mask: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<storage, read> segs: array<Seg>;

/// Signed distance (canvas px) from `c` to the canvas rectangle with corners rounded by `r`.
fn canvas_sdf(c: vec2<f32>, r: f32) -> f32 {
    let half = u.canvas * 0.5;
    let q = abs(c - half) - half + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

/// The way back to a canvas out of sight: light spilling out from under the canvas itself, so it
/// always rises where the canvas really is, and settles round it (then goes) as it comes back.
/// Its brightest at the window's edge nearest the canvas, falling off into the window.
fn way_back(pos: vec2<f32>, c: vec2<f32>, reach: f32) -> vec4<f32> {
    if u.glow.x <= 0.0 {
        return vec4<f32>(0.0);
    }
    let ds = canvas_sdf(c, u.glow.w * reach) / reach; // screen px, positive outside
    if ds <= 0.0 {
        return vec4<f32>(0.0);
    }
    let x = max(ds - u.glow.y, 0.0) / u.glow.z;
    if x >= 1.0 {
        return vec4<f32>(0.0);
    }
    let k = 1.0 - x;
    // A soft body and a brighter rim right at the source.
    let body = k * k * k;
    let rim = exp(-x * 9.0) * 0.45;
    // (8-bit dark gradients band: a little noise below one step hides that.)
    let n = fract(sin(dot(pos, vec2<f32>(12.9898, 78.233))) * 43758.5453) - 0.5;
    // A light needs more over a mid-tone background; a shadow needs a little more to show.
    let gain = mix(1.0 + 0.6 * smoothstep(0.35, 0.65, u.hint1.w), 1.4, u.hint0.w);
    let a = clamp(u.glow.x * gain * (body + rim) * smoothstep(0.0, 1.5, ds) + n / 255.0, 0.0, 1.0);
    // The background's theme: one colour at the source, another further out, and the two
    // sliding slowly along the edge, so it is never one flat colour.
    let wob = 0.5 + 0.5 * sin(dot(pos, vec2<f32>(0.0037, 0.0029)) + u.time * 0.5);
    let rgb = mix(u.hint0.rgb, u.hint1.rgb, clamp(0.35 * wob + 0.55 * x, 0.0, 1.0));
    return vec4<f32>(rgb * a, a);
}

fn over(top: vec4<f32>, under: vec4<f32>) -> vec4<f32> {
    return top + under * (1.0 - top.a);
}

/// Selected coverage at canvas point `c` (bilinear; nothing outside the canvas).
fn cover(c: vec2<f32>) -> f32 {
    let uv = c / u.canvas;
    let outside = any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0));
    return select(textureSampleLevel(mask, samp, uv, 0.0).r, 0.0, outside);
}

@vertex
fn vs_full(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
    // One triangle over the whole target.
    let x = f32((vi << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(vi & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_sel(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let p = pos.xy / u.scale;
    let c = u.m.xy * p.x + u.m.zw * p.y + u.t;
    // Canvas px per screen px: how far one screen pixel reaches on the canvas.
    let reach = length(u.m.xy);
    if u.mode < 0.5 {
        return way_back(pos.xy, c, reach); // nothing selected: only the way back (if any)
    }

    // Signed distance to the selection's edge, in screen px (positive inside): the bilinear
    // coverage over its gradient, the gradient from central differences one screen pixel
    // either side. (Not `dpdx`: that is per 2x2 quad, and at 1:1 an edge between two quads
    // would have no gradient at all.)
    let m = cover(c);
    let g = vec2<f32>(cover(c + u.m.xy) - cover(c - u.m.xy), cover(c + u.m.zw) - cover(c - u.m.zw)) * 0.5;
    let gl = length(g);
    let dm = select(select(-1e4, 1e4, m > 0.5), (m - 0.5) / gl, gl > 1e-4);
    // Everything selected: the canvas rectangle, exactly.
    let q = min(c, u.canvas - c);
    let da = min(q.x, q.y) / reach;
    let all_sel = u.mode > 1.5;
    let d = select(dm, da, all_sel);
    // Across the edge, on screen (for the direction of the dashes).
    let na = select(vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), q.y < q.x);
    let n = select(g, na, all_sel);
    let ad = abs(d);

    var col = vec4<f32>(0.0);

    // The wash and the drifting bands, over what is selected.
    let inside = clamp(d + 0.5, 0.0, 1.0);
    if inside > 0.0 {
        var a = u.tint.a * u.fade;
        var rgb = u.tint.rgb * a;
        let rel = p - u.origin;
        for (var i = 0; i < 2; i++) {
            let gb = select(u.g1, u.g0, i == 0);
            let gc = select(u.g1c, u.g0c, i == 0);
            let s = fract((dot(rel, gb.xy) - u.time * gb.w) / gb.z);
            let w = pow(0.5 - 0.5 * cos(6.2831853 * s), 1.5);
            let ba = gc.a * w * u.fade;
            rgb = gc.rgb * ba + rgb * (1.0 - ba);
            a = ba + a * (1.0 - ba);
        }
        col = vec4<f32>(rgb, a) * inside;
    }

    // A soft accent glow just outside the edge.
    if d < 0.0 {
        let glow = 0.16 * exp(-ad / 3.5) * u.fade;
        col = over(vec4<f32>(u.accent * glow, glow), col);
    }

    // The marching ants: a dark halo, then a white line with dark dashes running along it.
    // The dashes follow a diagonal of the screen; the one across the edge is used, so they
    // run along every edge, whichever way it goes.
    let halo = (1.0 - smoothstep(1.4, 2.8, ad)) * 0.5;
    // (At 1:1 and below the coverage ramp is one pixel wide, so the pixels either side of an
    // edge read about 1 px away: the line is two pixels there, a little under that zoomed in.)
    let core = 1.0 - smoothstep(0.75, 1.35, ad);
    if halo > 0.0 {
        col = over(vec4<f32>(0.0, 0.0, 0.0, halo), col);
        var along = (p.x + p.y) * 0.70710678;
        if abs(n.x + n.y) < abs(n.x - n.y) {
            along = (p.x - p.y) * 0.70710678;
        }
        let period = 10.0;
        let s = fract((along - u.time * 14.0) / period);
        let edge = 1.0 / period;
        let dash = smoothstep(0.0, edge, s) - smoothstep(0.5, 0.5 + edge, s);
        let line = mix(vec3<f32>(1.0), vec3<f32>(0.06, 0.07, 0.09), dash);
        col = over(vec4<f32>(line * core, core), col);
    }
    col = over(col, way_back(pos.xy, c, reach));
    return col;
}

struct SegOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) p: vec2<f32>,
    @location(1) @interpolate(flat) index: u32,
};

@vertex
fn vs_seg(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> SegOut {
    let s = segs[ii];
    var dir = s.b - s.a;
    let len = length(dir);
    dir = select(vec2<f32>(1.0, 0.0), dir / len, len > 1e-4);
    let n = vec2<f32>(-dir.y, dir.x);
    let r = 4.0; // reach of the halo past the centre line
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    );
    let k = corners[vi];
    let p = mix(s.a - dir * r, s.b + dir * r, k.x) + n * (k.y * r);
    var out: SegOut;
    out.pos = vec4<f32>(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0, 0.0, 1.0);
    out.p = p;
    out.index = ii;
    return out;
}

@fragment
fn fs_seg(in: SegOut) -> @location(0) vec4<f32> {
    let s = segs[in.index];
    let ab = s.b - s.a;
    let l2 = max(dot(ab, ab), 1e-6);
    let h = clamp(dot(in.p - s.a, ab) / l2, 0.0, 1.0);
    let d = length(in.p - s.a - ab * h);
    let along = s.l0 + h * sqrt(l2);
    if s.kind > 0.5 {
        // The line that will close the lasso: thin, dashed, faint.
        let core = 1.0 - smoothstep(0.35, 0.95, d);
        let on = step(fract(along / 8.0), 0.5);
        let a = core * on * 0.75;
        return vec4<f32>(vec3<f32>(a), a);
    }
    // Halos of neighbouring segments overlap at the joins: draw each fragment once, at the
    // max (the blend is `max`, see the pipeline), so the joins are as smooth as the lines.
    let halo = (1.0 - smoothstep(1.6, 3.4, d)) * 0.55;
    let core = 1.0 - smoothstep(0.55, 1.3, d);
    // Light running along the lasso, in the direction it is drawn.
    let run = fract((along - u.time * 60.0) / 28.0);
    let shine = pow(0.5 - 0.5 * cos(6.2831853 * run), 4.0);
    let line = mix(vec3<f32>(1.0), u.accent, shine * 0.85);
    let a = max(core, halo);
    let rgb = line * core; // premultiplied, over the black halo
    return vec4<f32>(rgb, a);
}

// ---- the undo / redo ripple ----

struct Pulse {
    rect: vec4<f32>,    // the field's place on the canvas: x, y, width, height
    geo: vec4<f32>,     // texels across, down, the margin round the changed area, its span (texels)
    c0: vec4<f32>,      // colour near the changed pixels (rgb); a: 0..1 through the ripple
    c1: vec4<f32>,      // colour far from them (rgb); a: fade-in
};

@group(1) @binding(0) var<uniform> pu: Pulse;
@group(1) @binding(1) var field: texture_2d<f32>;
@group(1) @binding(2) var fsamp: sampler;

// The field holds the signed distance to the changed pixels' outline in screen px (positive
// outside), mapped from -PULSE_IN..PULSE_OUT to 0..1. (`canvas::PULSE_FIELD_IN/OUT`.)
const PULSE_IN: f32 = 12.0;
const PULSE_OUT: f32 = 40.0;
// How far the ring runs out (screen px). (`canvas::PULSE_REACH_PX`.)
const PULSE_REACH: f32 = 18.0;

struct PulseOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_pulse(@builtin(vertex_index) vi: u32) -> PulseOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0),
    );
    let k = corners[vi];
    // Canvas -> screen: the inverse of the view's screen -> canvas map.
    let c = pu.rect.xy + k * pu.rect.zw - u.t;
    let det = u.m.x * u.m.w - u.m.z * u.m.y;
    let p = vec2<f32>(u.m.w * c.x - u.m.z * c.y, u.m.x * c.y - u.m.y * c.x) / det;
    var out: PulseOut;
    out.pos = vec4<f32>(p.x / u.size.x * 2.0 - 1.0, 1.0 - p.y / u.size.y * 2.0, 0.0, 1.0);
    out.uv = k;
    return out;
}

/// A bump of half-width `w` at 0 (the ring's profile).
fn bump(x: f32, w: f32) -> f32 {
    return exp(-0.5 * x * x / (w * w));
}

@fragment
fn fs_pulse(in: PulseOut) -> @location(0) vec4<f32> {
    let d = textureSampleLevel(field, fsamp, in.uv, 0.0).r * (PULSE_IN + PULSE_OUT) - PULSE_IN;
    let t = clamp(pu.c0.a, 0.0, 1.0);
    let k = 1.0 - t;

    // The ring leaves the outline and runs out, easing off: a crisp leading edge with a soft
    // tail behind it. An echo follows a moment later, nearer and fainter.
    let rho = 1.0 + (PULSE_REACH - 1.0) * (1.0 - k * k * k);
    let x = d - rho;
    let ring = 0.95 * pow(k, 1.5) * select(bump(x, 1.1), bump(x, 3.2), x < 0.0);
    let t2 = clamp((t - 0.16) / 0.84, 0.0, 1.0);
    let k2 = 1.0 - t2;
    let rho2 = 1.0 + (PULSE_REACH * 0.65 - 1.0) * (1.0 - k2 * k2 * k2);
    let echo = select(0.0, 0.38 * k2 * k2 * bump(d - rho2, 1.5), t > 0.16);
    let halo = 0.16 * k * k * exp(-max(d, 0.0) / 7.0);

    // On the changed pixels: a flash, gone in a third of the time, and a sheen sweeping across
    // them along the diagonal.
    let inside = 1.0 - smoothstep(-1.0, 1.0, d);
    let f = max(1.0 - t / 0.35, 0.0);
    let flash = 0.5 * f * f * inside;
    let texel = in.uv * pu.geo.xy - vec2<f32>(pu.geo.z);
    let diag = (texel.x + texel.y) / max(pu.geo.w, 1.0);
    let sx = (diag - (t * 1.5 - 0.2)) / 0.08;
    let sheen = 0.32 * exp(-sx * sx) * inside * k;

    // Hue: near -> far colour with the distance from the outline, shifted along the diagonal.
    let m = clamp(0.65 * clamp(d / (PULSE_REACH + 4.0), 0.0, 1.0) + 0.35 * clamp(diag, 0.0, 1.0), 0.0, 1.0);
    let base = mix(pu.c0.rgb, pu.c1.rgb, m);
    let glow = ring + echo + halo;
    let hot = flash + sheen;
    let a = min(glow + hot, 1.0) * pu.c1.a;
    let rgb = mix(mix(base, vec3<f32>(1.0), 0.2), mix(base, vec3<f32>(1.0), 0.6), hot / max(glow + hot, 1e-5));
    return vec4<f32>(rgb * a, a);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SelUniform {
    size: [f32; 2],
    canvas: [f32; 2],
    m: [f32; 4],
    t: [f32; 2],
    time: f32,
    fade: f32,
    tint: [f32; 4],
    g0: [f32; 4],
    g0c: [f32; 4],
    g1: [f32; 4],
    g1c: [f32; 4],
    origin: [f32; 2],
    scale: f32,
    mode: f32,
    segs: f32,
    pad: [f32; 3],
    accent: [f32; 4],
    glow: [f32; 4],
    hint0: [f32; 4],
    hint1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PulseUniform {
    rect: [f32; 4],
    geo: [f32; 4],
    c0: [f32; 4],
    c1: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSeg {
    a: [f32; 2],
    b: [f32; 2],
    l0: f32,
    kind: f32,
    pad: [f32; 2],
}

/// One band of the glint (see `canvas::GlintLayer`), already in screen terms.
#[derive(Clone, Copy)]
pub(crate) struct Band {
    /// Unit direction of travel on screen.
    pub(crate) dir: (f32, f32),
    pub(crate) period: f32,
    pub(crate) speed: f32,
    pub(crate) rgb: (f32, f32, f32),
    pub(crate) peak: f32,
}

/// One undo / redo ripple, as the canvas made it (see `canvas::Pulse`).
#[derive(Clone)]
pub(crate) struct PulseDraw {
    /// Names the field: it is uploaded once, the first time this id is drawn.
    pub(crate) id: u64,
    /// The signed-distance field (`size` bytes, see the shader's `PULSE_IN` / `PULSE_OUT`).
    pub(crate) field: Arc<Vec<u8>>,
    pub(crate) size: (u32, u32),
    /// Its place on the canvas: x, y, width, height.
    pub(crate) rect: (f32, f32, f32, f32),
    /// The margin round the changed area and the area's span, in texels.
    pub(crate) margin: f32,
    pub(crate) span: f32,
    /// 0..1 through the ripple, and its fade-in.
    pub(crate) t: f32,
    pub(crate) fade: f32,
    pub(crate) near: (f32, f32, f32),
    pub(crate) far: (f32, f32, f32),
}

/// A ripple's field on the GPU.
struct PulseGpu {
    id: u64,
    uniform: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

/// What is selected.
pub(crate) enum Coverage {
    Nothing,
    All,
    /// The mask uploaded with `SelectionOverlay::set_mask` (its version).
    Mask(u64),
}

/// One frame of the overlay.
pub(crate) struct Overlay {
    /// The window (logical px) and device px per logical px.
    pub(crate) size: (f32, f32),
    pub(crate) scale: f32,
    /// Screen (logical px) -> canvas.
    pub(crate) to_canvas: Affine,
    pub(crate) canvas: (f32, f32),
    pub(crate) coverage: Coverage,
    pub(crate) time: f32,
    pub(crate) fade: f32,
    pub(crate) tint: (f32, f32, f32, f32),
    pub(crate) bands: [Band; 2],
    pub(crate) origin: (f32, f32),
    pub(crate) accent: (f32, f32, f32),
    /// The light from under an out-of-sight canvas: strength (0 = none), the canvas's gap to the
    /// window and how far the light reaches into it (screen px), the canvas corners' radius.
    pub(crate) glow: (f32, f32, f32, f32),
    /// Its colours: (at the source, further out) as sRGB, 0 = a light .. 1 = a shadow, and the
    /// background's mean lightness (OKLab).
    pub(crate) glow_colours: ([f32; 3], [f32; 3], f32, f32),
    /// The lasso being dragged, in screen coordinates (empty: none).
    pub(crate) lasso: Vec<(f32, f32)>,
    /// Undo / redo ripples still running, oldest first.
    pub(crate) pulses: Vec<PulseDraw>,
}

pub(crate) struct SelectionOverlay {
    context: Arc<GpuContext>,
    display: gdk::Display,
    full: wgpu::RenderPipeline,
    seg: wgpu::RenderPipeline,
    pulse: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    pulse_layout: wgpu::BindGroupLayout,
    /// The ripples' fields, kept while their ripple runs.
    pulses: Vec<PulseGpu>,
    sampler: wgpu::Sampler,
    uniform: wgpu::Buffer,
    segs: wgpu::Buffer,
    seg_capacity: u64,
    /// The selection's coverage (version, view), or a blank 1x1 one.
    mask: (Option<u64>, wgpu::TextureView),
    targets: Vec<Target>,
    tick: u64,
}

impl SelectionOverlay {
    pub(crate) fn new(context: Arc<GpuContext>, display: gdk::Display) -> Result<Self, String> {
        let device = &context.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku selection overlay"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku selection overlay"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let pulse_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku undo ripple"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku selection overlay"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pulse_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku undo ripple"),
            bind_group_layouts: &[Some(&layout), Some(&pulse_layout)],
            immediate_size: 0,
        });
        let over = wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::One,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        };
        // The lasso's segments overlap at their joins: the brighter of the two wins, so a join
        // is never darker or more opaque than the line on either side of it.
        let max = wgpu::BlendComponent { src_factor: wgpu::BlendFactor::One, dst_factor: wgpu::BlendFactor::One, operation: wgpu::BlendOperation::Max };
        let pipeline = |label: &str, vs: &str, fs: &str, blend: wgpu::BlendComponent, layout: &wgpu::PipelineLayout| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                vertex: wgpu::VertexState { module: &module, entry_point: Some(vs), compilation_options: Default::default(), buffers: &[] },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: Some(wgpu::BlendState { color: blend, alpha: blend }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        let full = pipeline("inku selection overlay", "vs_full", "fs_sel", over, &pipeline_layout);
        let seg = pipeline("inku lasso", "vs_seg", "fs_seg", max, &pipeline_layout);
        let pulse = pipeline("inku undo ripple", "vs_pulse", "fs_pulse", over, &pulse_pipeline_layout);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("inku selection mask"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku selection overlay uniform"),
            size: std::mem::size_of::<SelUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let seg_capacity = 64 * std::mem::size_of::<GpuSeg>() as u64;
        let segs = Self::seg_buffer(device, seg_capacity);
        let blank = Self::mask_texture(&context, 1, 1, &[0]);
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(format!("selection overlay pipeline failed ({error})"));
        }
        Ok(SelectionOverlay {
            context,
            display,
            full,
            seg,
            pulse,
            layout,
            pulse_layout,
            pulses: Vec::new(),
            sampler,
            uniform,
            segs,
            seg_capacity,
            mask: (None, blank),
            targets: Vec::new(),
            tick: 0,
        })
    }

    fn seg_buffer(device: &wgpu::Device, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku lasso segments"),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn mask_texture(context: &GpuContext, w: u32, h: u32, bytes: &[u8]) -> wgpu::TextureView {
        let texture = context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku selection mask"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        context.queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            bytes,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(w), rows_per_image: Some(h) },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// The largest mask side the device takes: a bigger canvas is sampled at 1/2, 1/4...
    pub(crate) fn max_side(&self) -> u32 {
        self.context.device.limits().max_texture_dimension_2d
    }

    /// The version of the mask on the GPU, if any.
    pub(crate) fn mask_version(&self) -> Option<u64> {
        self.mask.0
    }

    /// Upload the selection's coverage (`w` x `h` bytes, 255 = selected).
    pub(crate) fn set_mask(&mut self, version: u64, w: u32, h: u32, bytes: &[u8]) {
        let view = Self::mask_texture(&self.context, w.max(1), h.max(1), bytes);
        self.mask = (Some(version), view);
    }

    /// Draw one frame. None: the GPU refused (the caller turns the overlay off).
    pub(crate) fn render(&mut self, o: &Overlay) -> Option<gdk::Texture> {
        self.tick += 1;
        let (lw, lh) = o.size;
        let width = (lw * o.scale).ceil().max(1.0) as u32;
        let height = (lh * o.scale).ceil().max(1.0) as u32;
        let device = &self.context.device;
        let queue = &self.context.queue;

        // The lasso: one segment per pair of points (and the closing line), with the length run
        // so far, so the dashes and the running light stay put on the line as it grows.
        let mut segs: Vec<GpuSeg> = Vec::with_capacity(o.lasso.len() + 1);
        let mut run = 0.0f32;
        for w in o.lasso.windows(2) {
            let (a, b) = (w[0], w[1]);
            segs.push(GpuSeg { a: [a.0, a.1], b: [b.0, b.1], l0: run, kind: 0.0, pad: [0.0; 2] });
            run += (b.0 - a.0).hypot(b.1 - a.1);
        }
        if o.lasso.len() >= 3 {
            let (a, b) = (o.lasso[o.lasso.len() - 1], o.lasso[0]);
            segs.push(GpuSeg { a: [a.0, a.1], b: [b.0, b.1], l0: 0.0, kind: 1.0, pad: [0.0; 2] });
        }
        let needed = (segs.len().max(1) * std::mem::size_of::<GpuSeg>()) as u64;
        if needed > self.seg_capacity {
            self.seg_capacity = needed.next_power_of_two();
            self.segs = Self::seg_buffer(device, self.seg_capacity);
        }
        if !segs.is_empty() {
            queue.write_buffer(&self.segs, 0, bytemuck::cast_slice(&segs));
        }

        let mode = match o.coverage {
            Coverage::Nothing => 0.0,
            // (A mask that is not the one on the GPU would show the wrong selection: none.)
            Coverage::Mask(version) if self.mask.0 != Some(version) => 0.0,
            Coverage::Mask(_) => 1.0,
            Coverage::All => 2.0,
        };
        let band = |b: &Band| ([b.dir.0, b.dir.1, b.period.max(1.0), b.speed], [b.rgb.0, b.rgb.1, b.rgb.2, b.peak]);
        let ((g0, g0c), (g1, g1c)) = (band(&o.bands[0]), band(&o.bands[1]));
        let uniform = SelUniform {
            size: [lw, lh],
            canvas: [o.canvas.0, o.canvas.1],
            m: o.to_canvas.m,
            t: o.to_canvas.t,
            time: o.time,
            fade: o.fade,
            tint: [o.tint.0, o.tint.1, o.tint.2, o.tint.3],
            g0,
            g0c,
            g1,
            g1c,
            origin: [o.origin.0, o.origin.1],
            scale: o.scale,
            mode,
            segs: segs.len() as f32,
            pad: [0.0; 3],
            accent: [o.accent.0, o.accent.1, o.accent.2, 0.0],
            glow: [o.glow.0, o.glow.1, o.glow.2.max(1.0), o.glow.3],
            hint0: [o.glow_colours.0[0], o.glow_colours.0[1], o.glow_colours.0[2], o.glow_colours.2],
            hint1: [o.glow_colours.1[0], o.glow_colours.1[1], o.glow_colours.1[2], o.glow_colours.3],
        };
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku selection overlay"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&self.mask.1) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: self.segs.as_entire_binding() },
            ],
        });

        self.prepare_pulses(&o.pulses);

        let index = self.acquire_target(width, height)?;
        let (device, queue) = (&self.context.device, &self.context.queue);
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku selection overlay") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("inku selection overlay"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets[index].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_viewport(0.0, 0.0, width as f32, height as f32, 0.0, 1.0);
            pass.set_bind_group(0, &bind, &[]);
            if mode > 0.0 || o.glow.0 > 0.0 {
                pass.set_pipeline(&self.full);
                pass.draw(0..3, 0..1);
            }
            if !self.pulses.is_empty() {
                pass.set_pipeline(&self.pulse);
                for p in &self.pulses {
                    pass.set_bind_group(1, &p.bind, &[]);
                    pass.draw(0..6, 0..1);
                }
            }
            if !segs.is_empty() {
                pass.set_pipeline(&self.seg);
                pass.draw(0..6, 0..segs.len() as u32);
            }
        }
        let submission = queue.submit(Some(encoder.finish()));
        if let Some(error) = pollster::block_on(scope.pop()) {
            crate::log::warn(format!("GPU selection overlay failed ({error}); back to the GSK overlay"));
            return None;
        }
        if device
            .poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(std::time::Duration::from_millis(250)) })
            .is_err()
        {
            crate::log::warn("GPU selection overlay did not finish in time; back to the GSK overlay");
            return None;
        }

        let target = &mut self.targets[index];
        target.busy.store(true, Ordering::Release);
        target.age = self.tick;
        let busy = target.busy.clone();
        let released = target.released.clone();
        let builder = gdk::DmabufTextureBuilder::new()
            .set_display(&self.display)
            .set_width(target.width)
            .set_height(target.height)
            .set_fourcc(DRM_FORMAT_ABGR8888)
            .set_modifier(DRM_FORMAT_MOD_LINEAR)
            .set_premultiplied(true)
            .set_n_planes(1)
            .set_stride(0, target.stride)
            .set_offset(0, target.offset);
        // SAFETY: as for the canvas composite: the fd lives as long as the target, and the target
        // is not drawn into or dropped while `busy` is set (until GTK releases the texture).
        let texture = unsafe {
            builder.set_fd(0, target.fd.as_raw_fd()).build_with_release_func(move || {
                released.store(glib::monotonic_time().max(1) as u64, Ordering::Release);
                busy.store(false, Ordering::Release);
            })
        };
        match texture {
            Ok(texture) => Some(texture),
            Err(error) => {
                target.busy.store(false, Ordering::Release);
                crate::log::warn(format!("GTK refused the selection overlay image ({error}); back to the GSK overlay"));
                None
            }
        }
    }

    /// The ripples to draw this frame: fields seen for the first time go up to the GPU, those
    /// of finished ripples are let go, and every one gets this frame's moment.
    fn prepare_pulses(&mut self, pulses: &[PulseDraw]) {
        self.pulses.retain(|g| pulses.iter().any(|p| p.id == g.id));
        let (device, queue) = (&self.context.device, &self.context.queue);
        let mut ordered = Vec::with_capacity(pulses.len());
        for p in pulses {
            let found = self.pulses.iter().position(|g| g.id == p.id);
            let g = match found {
                Some(i) => self.pulses.swap_remove(i),
                None => {
                    let (w, h) = (p.size.0.max(1), p.size.1.max(1));
                    if p.field.len() < (w * h) as usize {
                        continue;
                    }
                    let view = Self::mask_texture(&self.context, w, h, &p.field);
                    let uniform = device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("inku undo ripple"),
                        size: std::mem::size_of::<PulseUniform>() as u64,
                        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku undo ripple"),
                        layout: &self.pulse_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                        ],
                    });
                    PulseGpu { id: p.id, uniform, bind }
                }
            };
            let u = PulseUniform {
                rect: [p.rect.0, p.rect.1, p.rect.2, p.rect.3],
                geo: [p.size.0 as f32, p.size.1 as f32, p.margin, p.span],
                c0: [p.near.0, p.near.1, p.near.2, p.t],
                c1: [p.far.0, p.far.1, p.far.2, p.fade],
            };
            queue.write_buffer(&g.uniform, 0, bytemuck::bytes_of(&u));
            ordered.push(g);
        }
        self.pulses = ordered;
    }

    /// The image drawn last (tests).
    #[cfg(test)]
    pub(crate) fn read_newest(&self) -> Vec<u8> {
        let newest = self.targets.iter().max_by_key(|t| t.age).expect("an image was drawn");
        super::read_image(&self.context, newest)
    }

    /// An output image of this size that GTK is done with (see `GpuCanvas::acquire_target`).
    fn acquire_target(&mut self, width: u32, height: u32) -> Option<usize> {
        let now = glib::monotonic_time();
        self.targets.retain(|t| (t.width, t.height) == (width, height) || !t.reusable(now));
        let mut candidates: Vec<usize> = (0..self.targets.len())
            .filter(|&i| {
                let t = &self.targets[i];
                (t.width, t.height) == (width, height) && t.reusable(now)
            })
            .collect();
        candidates.sort_by_key(|&i| self.targets[i].age);
        for &index in &candidates {
            if wait_dmabuf_idle(&self.targets[index].fd, 0) {
                return Some(index);
            }
        }
        if self.targets.len() < MAX_TARGETS {
            let target = create_target(&self.context.device, width, height).ok()?;
            self.targets.push(target);
            return Some(self.targets.len() - 1);
        }
        if let Some(&index) = candidates.first() {
            wait_dmabuf_idle(&self.targets[index].fd, 20);
            return Some(index);
        }
        let target = create_target(&self.context.device, width, height).ok()?;
        self.targets.push(target);
        Some(self.targets.len() - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::SHADER;

    /// The overlay's shader must validate (derivatives in uniform control flow, struct layout):
    /// a failure would only show at run time, as the GSK overlay quietly coming back.
    #[test]
    fn the_overlay_shader_validates() {
        crate::gpu::initialize_async();
        let started = std::time::Instant::now();
        while !crate::gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let Some(context) = crate::gpu::shared_context() else { return }; // (no GPU here)
        let device = &context.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let _module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("test selection overlay"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        if let Some(e) = pollster::block_on(scope.pop()) { panic!("the selection overlay shader does not validate: {e}"); }
    }

    #[test]
    fn uniform_layout_matches_the_shader() {
        assert_eq!(std::mem::size_of::<super::SelUniform>(), 224);
        assert_eq!(std::mem::size_of::<super::GpuSeg>(), 32);
        assert_eq!(std::mem::size_of::<super::PulseUniform>(), 64);
    }
}
