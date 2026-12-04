//! Layer effects on the GPU.
//!
//! `effects::EffectKind::run` is the reference implementation of every effect (premultiplied RGBA,
//! one `u32` per pixel). This module is an optional fast path in front of it for the effects that
//! map well onto a GPU:
//!
//!   * Blur (Gaussian, Box, Triangle, and straight horizontal/vertical Motion): the same chain of
//!     box blurs as the CPU code, as one compute thread per row/column running a sliding window.
//!     Between passes the pixels stay on the device as packed 16-bit floats (8 bytes per pixel),
//!     so a chain of three boxes per axis costs one upload and one readback in total.
//!   * Invert, Brightness/Contrast/Gamma, Posterise, Threshold, Hue/Saturation/Lightness, Gradient
//!     Map, Vignette, Palette (its colours are still chosen on the CPU) and Noise (the same integer
//!     hash per pixel, so the grain is identical): one pointwise kernel that reproduces the CPU
//!     rounding steps (straight/premultiplied conversion in integer maths). Its float maths may
//!     round a channel one step differently now and then; the tests bound that.
//!
//! `try_run` returns `None` whenever the GPU cannot or should not do the job (not ready, small
//! image, unsupported setting, buffer limits, out of memory, any validation problem); the caller
//! then simply runs the CPU kernel. Nothing here ever panics on a device error: every submission
//! sits inside error scopes.

use std::sync::{OnceLock, mpsc};

use bytemuck::{Pod, Zeroable};

use crate::{
    effects::{EffectKind, Params},
    gpu::{self, GpuContext},
};

/// Below this many pixels the upload/readback round trip is not worth it.
const MIN_PIXELS: usize = 1 << 18;
/// Upper bound for everything one effect allocates on the device.
const MAX_TOTAL_BYTES: u64 = 1 << 31;

// ---- shaders -----------------------------------------------------------------------------------

const TO_F_WGSL: &str = r#"
struct Dims { v: vec4<u32> }
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> dims: Dims;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= dims.v.z) { return; }
    let p = src[i];
    let c = vec4<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u), f32(p >> 24u));
    dst[i] = vec2<u32>(pack2x16float(c.xy), pack2x16float(c.zw));
}
"#;

const FROM_F_WGSL: &str = r#"
struct Dims { v: vec4<u32> }
@group(0) @binding(0) var<storage, read> src: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> dims: Dims;

fn q(x: f32) -> u32 {
    return u32(clamp(floor(x + 0.5), 0.0, 255.0));
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= dims.v.z) { return; }
    let s = src[i];
    let rg = unpack2x16float(s.x);
    let ba = unpack2x16float(s.y);
    let a = q(ba.y);
    let r = min(q(rg.x), a);
    let g = min(q(rg.y), a);
    let b = min(q(ba.x), a);
    dst[i] = r | (g << 8u) | (b << 16u) | (a << 24u);
}
"#;

/// One box blur along every row (`dims.w == 0`) or every column (`dims.w == 1`); each thread
/// walks one line with a sliding window, the line's ends repeating outward (as `box_line` does).
const BOX_WGSL: &str = r#"
struct Dims { v: vec4<u32> }   // x = width, y = height, z = radius, w = 1 for columns
@group(0) @binding(0) var<storage, read> src: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> dst: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> dims: Dims;

fn load(idx: u32) -> vec4<f32> {
    let s = src[idx];
    return vec4<f32>(unpack2x16float(s.x), unpack2x16float(s.y));
}

fn store(idx: u32, v: vec4<f32>) {
    dst[idx] = vec2<u32>(pack2x16float(v.xy), pack2x16float(v.zw));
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

    let win = f32(2 * r + 1);
    var sum = vec4<f32>(0.0);
    for (var k = -r; k <= r; k = k + 1) {
        sum = sum + load(at(line, k, n, w, vertical));
    }
    for (var i = 0; i < n; i = i + 1) {
        store(at(line, i, n, w, vertical), sum / win);
        sum = sum + load(at(line, i + r + 1, n, w, vertical)) - load(at(line, i - r, n, w, vertical));
    }
}
"#;

/// Pointwise colour effects, in place. Mirrors `effects::more` (including its integer
/// straight/premultiplied conversions and rounding).
const POINT_WGSL: &str = r#"
struct Fx {
    head: vec4<u32>,   // x = mode, y = width, z = pixel count, w = per-mode word
    f0: vec4<f32>,
    f1: vec4<f32>,
    c0: vec4<f32>,
    c1: vec4<f32>,
}
@group(0) @binding(0) var<storage, read_write> px: array<u32>;
@group(0) @binding(1) var<uniform> fx: Fx;
@group(0) @binding(2) var<storage, read> lut: array<f32>;

fn straight(p: u32) -> vec4<u32> {
    let r = p & 255u;
    let g = (p >> 8u) & 255u;
    let b = (p >> 16u) & 255u;
    let a = p >> 24u;
    if (a == 255u || a == 0u) {
        return vec4<u32>(r, g, b, a);
    }
    return vec4<u32>(
        min((r * 255u + a / 2u) / a, 255u),
        min((g * 255u + a / 2u) / a, 255u),
        min((b * 255u + a / 2u) / a, 255u),
        a);
}

fn premul(c: vec3<u32>, a: u32) -> u32 {
    var r = c.x;
    var g = c.y;
    var b = c.z;
    if (a != 255u) {
        r = (c.x * a + 127u) / 255u;
        g = (c.y * a + 127u) / 255u;
        b = (c.z * a + 127u) / 255u;
    }
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn b8(v: f32) -> u32 {
    return u32(floor(clamp(v, 0.0, 1.0) * 255.0 + 0.5));
}

fn from_f(c: vec3<f32>, a: f32) -> u32 {
    return premul(vec3<u32>(b8(c.x), b8(c.y), b8(c.z)), b8(a));
}

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.x, max(c.y, c.z));
    let mn = min(c.x, min(c.y, c.z));
    let l = (mx + mn) * 0.5;
    let d = mx - mn;
    if (d <= 1e-6) {
        return vec3<f32>(0.0, 0.0, l);
    }
    let s = min(d / max(1.0 - abs(2.0 * l - 1.0), 1e-6), 1.0);
    var h = 0.0;
    if (mx == c.x) {
        let t = (c.y - c.z) / d;
        h = t - 6.0 * floor(t / 6.0);
    } else if (mx == c.y) {
        h = (c.z - c.x) / d + 2.0;
    } else {
        h = (c.x - c.y) / d + 4.0;
    }
    return vec3<f32>(h * 60.0, s, l);
}

fn hsl_to_rgb(h: f32, s: f32, l: f32) -> vec3<f32> {
    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let hh = h - 360.0 * floor(h / 360.0);
    let hp = hh / 60.0;
    let x = c * (1.0 - abs((hp - 2.0 * floor(hp / 2.0)) - 1.0));
    var rgb = vec3<f32>(c, 0.0, x);
    let k = u32(hp);
    if (k == 0u) {
        rgb = vec3<f32>(c, x, 0.0);
    } else if (k == 1u) {
        rgb = vec3<f32>(x, c, 0.0);
    } else if (k == 2u) {
        rgb = vec3<f32>(0.0, c, x);
    } else if (k == 3u) {
        rgb = vec3<f32>(0.0, x, c);
    } else if (k == 4u) {
        rgb = vec3<f32>(x, 0.0, c);
    }
    let m = l - c * 0.5;
    return rgb + vec3<f32>(m);
}

fn mix3(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return a + (b - a) * t;
}

fn smooth01(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// `effects::lerp_pixel`: premultiplied bytes mixed, rounded, kept valid.
fn lerp_px(a: u32, b: u32, t: f32) -> u32 {
    var o = vec4<u32>(0u);
    for (var k = 0u; k < 4u; k++) {
        let x = f32((a >> (8u * k)) & 255u);
        let y = f32((b >> (8u * k)) & 255u);
        o[k] = u32(clamp(floor(x + (y - x) * t + 0.5), 0.0, 255.0));
    }
    return min(o.x, o.w) | (min(o.y, o.w) << 8u) | (min(o.z, o.w) << 16u) | (o.w << 24u);
}

// `effects::hash32` / `hash3`.
fn hash32(v: u32) -> u32 {
    var x = v;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn hash3(a: u32, b: u32, c: u32) -> u32 {
    return hash32((a * 0x9E3779B1u) ^ hash32((b * 0x85EBCA6Bu) ^ hash32(c ^ 0x27d4eb2fu)));
}

fn unit(h: u32) -> f32 {
    return f32(h >> 8u) / 16777216.0;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= fx.head.z) { return; }
    let p = px[i];
    let w = max(fx.head.y, 1u);
    let x = i % w;
    let y = i / w;
    let s = straight(p);
    let a = f32(s.w) / 255.0;
    let c = vec3<f32>(f32(s.x), f32(s.y), f32(s.z)) / 255.0;
    let mode = fx.head.x;
    var result = p;

    if (mode == 1u) {
        // Invert on premultiplied bytes: c + (alpha - 2c) * amount, exact at 100% and its own
        // inverse. f0 = (amount, red, green, blue)
        let rgb = vec3<f32>(f32(p & 255u), f32((p >> 8u) & 255u), f32((p >> 16u) & 255u));
        let af = f32(p >> 24u);
        let t = vec3<f32>(fx.f0.y, fx.f0.z, fx.f0.w) * fx.f0.x;
        let o = clamp(rgb + (vec3<f32>(af) - rgb * 2.0) * t, vec3<f32>(0.0), vec3<f32>(af));
        let q = vec3<u32>(floor(o + vec3<f32>(0.5)));
        result = q.x | (q.y << 8u) | (q.z << 16u) | (p & 0xff000000u);
    } else if (mode == 2u) {
        // Brightness / contrast / gamma through the per-byte lookup table.
        if (s.w != 0u) {
            result = premul(vec3<u32>(b8(lut[s.x]), b8(lut[s.y]), b8(lut[s.z])), s.w);
        }
    } else if (mode == 3u) {
        // Posterise: f0.x = levels - 1
        let n = fx.f0.x;
        result = from_f(floor(c * n + vec3<f32>(0.5)) / n, a);
    } else if (mode == 4u) {
        // Threshold: f0 = (level, half softness), c0 = dark, c1 = light
        let l = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        var t = 0.0;
        if (fx.f0.y <= 0.0) {
            if (l >= fx.f0.x) { t = 1.0; }
        } else {
            t = smoothstep(fx.f0.x - fx.f0.y, fx.f0.x + fx.f0.y, l);
        }
        let dark = fx.c0.xyz;
        let light = fx.c1.xyz;
        result = from_f(dark + (light - dark) * t, a);
    } else if (mode == 5u) {
        // Hue / saturation / lightness: f0 = (hue degrees, saturation, lightness)
        if (s.w != 0u) {
            let hsl = rgb_to_hsl(c);
            let s1 = clamp(hsl.y * (1.0 + fx.f0.y), 0.0, 1.0);
            var l1 = hsl.z * (1.0 + fx.f0.z);
            if (fx.f0.z >= 0.0) {
                l1 = hsl.z + (1.0 - hsl.z) * fx.f0.z;
            }
            result = from_f(hsl_to_rgb(hsl.x + fx.f0.x, s1, l1), a);
        }
    } else if (mode == 6u) {
        // Gradient map: c0 = shadows, c1 = midtones, f1 = highlights, f0.x = amount
        let l = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
        var g = mix3(fx.c1.xyz, fx.f1.xyz, (l - 0.5) * 2.0);
        if (l < 0.5) {
            g = mix3(fx.c0.xyz, fx.c1.xyz, l * 2.0);
        }
        result = from_f(mix3(c, g, fx.f0.x), a);
    } else if (mode == 7u) {
        // Vignette: f0 = (amount, inner, width), f1 = (centre x, y, max(cx, 1), max(cy, 1)),
        // head.w = the colour (r, g, b bytes)
        if (s.w != 0u) {
            let dx = (f32(x) - fx.f1.x) / fx.f1.z;
            let dy = (f32(y) - fx.f1.y) / fx.f1.w;
            let d = sqrt(dx * dx + dy * dy) / 1.4142135;
            let t = smooth01(fx.f0.y - fx.f0.z, fx.f0.y + fx.f0.z, d) * fx.f0.x;
            let k = fx.head.w;
            let tint = premul(vec3<u32>(k & 255u, (k >> 8u) & 255u, (k >> 16u) & 255u), s.w);
            result = lerp_px(p, tint, t);
        }
    } else if (mode == 8u) {
        // Palette: lut = 16 Bayer thresholds, then head.w colours (r, g, b, 0..255);
        // f0.x = dither spread. Nearest colour as the eye weighs it, first one on a tie.
        if (s.w != 0u) {
            let bias = (lut[(y % 4u) * 4u + x % 4u] - 0.5) * fx.f0.x;
            let cc = vec3<f32>(f32(s.x), f32(s.y), f32(s.z)) + vec3<f32>(bias);
            var best = 0u;
            var best_d = 3.4e38;
            for (var k = 0u; k < fx.head.w; k++) {
                let q = vec3<f32>(lut[16u + k * 3u], lut[17u + k * 3u], lut[18u + k * 3u]) - cc;
                let dist = 2.0 * q.x * q.x + 4.0 * q.y * q.y + 3.0 * q.z * q.z;
                if (dist < best_d) {
                    best = k;
                    best_d = dist;
                }
            }
            let o = 16u + best * 3u;
            let q = vec3<u32>(floor(vec3<f32>(lut[o], lut[o + 1u], lut[o + 2u]) + vec3<f32>(0.5)));
            result = premul(min(q, vec3<u32>(255u)), s.w);
        }
    } else if (mode == 9u) {
        // Noise: f0 = (amount 0..255, monochrome, grain size, seed)
        let pa = p >> 24u;
        if (pa != 0u) {
            let size = max(u32(fx.f0.z), 1u);
            let gx = x / size;
            let gy = y / size;
            let salt = u32(fx.f0.w) * 7u;
            let af = f32(pa);
            var o = vec3<u32>(0u);
            for (var k = 0u; k < 3u; k++) {
                var ch = k;
                if (fx.f0.y != 0.0) { ch = 0u; }
                let d = (unit(hash3(gx, gy, salt + ch)) * 2.0 - 1.0) * fx.f0.x;
                let b = f32((p >> (8u * k)) & 255u);
                o[k] = u32(clamp(floor(b + d * af / 255.0 + 0.5), 0.0, af));
            }
            result = o.x | (o.y << 8u) | (o.z << 16u) | (pa << 24u);
        }
    }
    px[i] = result;
}
"#;

// ---- uniforms ----------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Dims {
    v: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointParams {
    head: [u32; 4],
    f0: [f32; 4],
    f1: [f32; 4],
    c0: [f32; 4],
    c1: [f32; 4],
}

// ---- pipelines ---------------------------------------------------------------------------------

struct Pipelines {
    to_f: wgpu::ComputePipeline,
    from_f: wgpu::ComputePipeline,
    boxed: wgpu::ComputePipeline,
    point: wgpu::ComputePipeline,
}

static PIPELINES: OnceLock<Option<Pipelines>> = OnceLock::new();

fn build_pipelines(device: &wgpu::Device) -> Option<Pipelines> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let make = |label: &str, source: &str| {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(std::borrow::Cow::Owned(source.to_owned())),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    };
    let pipelines = Pipelines {
        to_f: make("inku fx to-float", TO_F_WGSL),
        from_f: make("inku fx from-float", FROM_F_WGSL),
        boxed: make("inku fx box blur", BOX_WGSL),
        point: make("inku fx pointwise", POINT_WGSL),
    };
    if pollster::block_on(scope.pop()).is_some() {
        crate::log::warn("GPU layer effects unavailable (shader validation failed); using the CPU effects");
        return None;
    }
    Some(pipelines)
}

fn pipelines(context: &GpuContext) -> Option<&'static Pipelines> {
    PIPELINES.get_or_init(|| build_pipelines(&context.device)).as_ref()
}

/// Build the effect pipelines on the GPU init thread so the first effect never waits for a shader
/// compile. Safe to call when the device is not ready (it does nothing).
pub(crate) fn warm_up() {
    if let Some(context) = gpu::shared_context() {
        let _ = pipelines(&context);
    }
}

// ---- entry point -------------------------------------------------------------------------------

enum Plan {
    Blur { radii: Vec<u32>, rows: bool, columns: bool },
    Point { fx: PointParams, lut: Option<Vec<f32>> },
}

/// Run `kind` on the GPU if it is supported and worthwhile; `None` means "use the CPU kernel".
pub(crate) fn try_run(kind: EffectKind, p: &Params, w: usize, h: usize, px: &[u32]) -> Option<Vec<u32>> {
    let count = w.checked_mul(h)?;
    if count < MIN_PIXELS || px.len() != count || u32::try_from(w).is_err() || u32::try_from(h).is_err() {
        return None;
    }
    let plan = plan_for(kind, p, px)?;
    let context = gpu::shared_context()?;
    let pl = pipelines(&context)?;
    let limits = context.device.limits();
    let binding_limit = (limits.max_storage_buffer_binding_size as u64).min(limits.max_buffer_size);
    match plan {
        Plan::Blur { radii, rows, columns } => {
            let float_bytes = (count as u64).checked_mul(8)?;
            let total = (count as u64).checked_mul(24)?;
            if float_bytes > binding_limit || total > MAX_TOTAL_BYTES {
                return None;
            }
            guarded(&context.device, || run_blur(&context, pl, w, h, px, &radii, rows, columns))
        }
        Plan::Point { fx, lut } => {
            let bytes = (count as u64).checked_mul(4)?;
            if bytes > binding_limit || bytes.checked_mul(2)? > MAX_TOTAL_BYTES {
                return None;
            }
            guarded(&context.device, || run_point(&context, pl, w, h, px, fx, lut.as_deref()))
        }
    }
}

/// Decide what the GPU would do for this effect and its settings, mirroring the CPU code's own
/// decisions (`effects::run_blur`, `effects::more::run_*`).
fn plan_for(kind: EffectKind, p: &Params, px: &[u32]) -> Option<Plan> {
    let rgb = |c: [u8; 3]| [c[0] as f32 / 255.0, c[1] as f32 / 255.0, c[2] as f32 / 255.0, 0.0];
    match kind {
        EffectKind::Blur => {
            let radius = p.num("radius").max(0.0);
            let technique = p.index("technique");
            let axis = p.index("axis");
            let (radii, rows, columns): (Vec<usize>, bool, bool) = match technique {
                0 => (crate::effects::gaussian_boxes(radius).to_vec(), axis != 2, axis != 1),
                1 => (vec![radius.round() as usize], axis != 2, axis != 1),
                2 => {
                    let half = (radius / 2.0).ceil() as usize;
                    (vec![half, half], axis != 2, axis != 1)
                }
                3 => {
                    let angle = p.num("angle").rem_euclid(180.0);
                    if angle == 0.0 {
                        (vec![radius.round() as usize], true, false)
                    } else if angle == 90.0 {
                        (vec![radius.round() as usize], false, true)
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            let radii: Vec<u32> = radii.into_iter().filter(|&r| r > 0).map(|r| r.min(1 << 20) as u32).collect();
            if radii.is_empty() || (!rows && !columns) {
                return None;
            }
            Some(Plan::Blur { radii, rows, columns })
        }
        EffectKind::Invert => {
            let flag = |key: &str| if p.flag(key) { 1.0 } else { 0.0 };
            Some(Plan::Point {
                fx: PointParams {
                    head: [1, 0, 0, 0],
                    f0: [(p.num("amount") / 100.0) as f32, flag("red"), flag("green"), flag("blue")],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: None,
            })
        }
        EffectKind::Brightness => {
            let b = (p.num("brightness") / 100.0) as f32;
            let c = ((p.num("contrast") / 100.0) as f32).clamp(-0.99, 0.99);
            let inv_gamma = 1.0 / (p.num("gamma") as f32).max(0.05);
            let factor = ((c + 1.0) * std::f32::consts::FRAC_PI_4).tan();
            let mut lut = vec![0f32; 256];
            for (i, v) in lut.iter_mut().enumerate() {
                let x = (i as f32 / 255.0).powf(inv_gamma);
                *v = ((x - 0.5) * factor + 0.5 + b).clamp(0.0, 1.0);
            }
            Some(Plan::Point {
                fx: PointParams { head: [2, 0, 0, 0], f0: [0.0; 4], f1: [0.0; 4], c0: [0.0; 4], c1: [0.0; 4] },
                lut: Some(lut),
            })
        }
        EffectKind::Posterise => {
            let n = (p.num("levels").round() as f32).max(2.0) - 1.0;
            Some(Plan::Point {
                fx: PointParams { head: [3, 0, 0, 0], f0: [n, 0.0, 0.0, 0.0], f1: [0.0; 4], c0: [0.0; 4], c1: [0.0; 4] },
                lut: None,
            })
        }
        EffectKind::Threshold => {
            let level = (p.num("level") / 100.0) as f32;
            let soft = (p.num("softness") / 100.0) as f32 * 0.5;
            Some(Plan::Point {
                fx: PointParams {
                    head: [4, 0, 0, 0],
                    f0: [level, soft, 0.0, 0.0],
                    f1: [0.0; 4],
                    c0: rgb(p.colour("dark")),
                    c1: rgb(p.colour("light")),
                },
                lut: None,
            })
        }
        EffectKind::HueSat => Some(Plan::Point {
            fx: PointParams {
                head: [5, 0, 0, 0],
                f0: [p.num("hue") as f32, (p.num("saturation") / 100.0) as f32, (p.num("lightness") / 100.0) as f32, 0.0],
                f1: [0.0; 4],
                c0: [0.0; 4],
                c1: [0.0; 4],
            },
            lut: None,
        }),
        EffectKind::GradientMap => Some(Plan::Point {
            fx: PointParams {
                head: [6, 0, 0, 0],
                f0: [(p.num("amount") / 100.0) as f32, 0.0, 0.0, 0.0],
                f1: rgb(p.colour("lights")),
                c0: rgb(p.colour("shadows")),
                c1: rgb(p.colour("mids")),
            },
            lut: None,
        }),
        // (Its centre needs the image size: filled in by `try_run`.)
        EffectKind::Vignette => {
            let [r, g, b] = p.colour("colour");
            Some(Plan::Point {
                fx: PointParams {
                    head: [7, 0, 0, u32::from_le_bytes([r, g, b, 0])],
                    f0: [
                        (p.num("amount") / 100.0) as f32,
                        (p.num("size") / 100.0) as f32,
                        0.05 + 0.5 * (p.num("softness") / 100.0) as f32,
                        0.0,
                    ],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: None,
            })
        }
        EffectKind::Palette => {
            let colours = crate::effects::palette_colours(p, px);
            let mut lut = crate::effects::bayer_matrix(4);
            lut.extend(colours.iter().flatten());
            Some(Plan::Point {
                fx: PointParams {
                    head: [8, 0, 0, colours.len() as u32],
                    f0: [(p.num("dither") / 100.0) as f32 * 64.0, 0.0, 0.0, 0.0],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: Some(lut),
            })
        }
        EffectKind::Noise => {
            let seed = p.num("seed") as u32;
            let size = p.num("size").round().max(1.0) as u32;
            // (Carried as floats: both are small whole numbers, exact in an f32.)
            if seed > 1 << 24 || size > 1 << 24 {
                return None;
            }
            Some(Plan::Point {
                fx: PointParams {
                    head: [9, 0, 0, 0],
                    f0: [(p.num("amount") / 100.0) as f32 * 255.0, if p.flag("mono") { 1.0 } else { 0.0 }, size as f32, seed as f32],
                    f1: [0.0; 4],
                    c0: [0.0; 4],
                    c1: [0.0; 4],
                },
                lut: None,
            })
        }
        _ => None,
    }
}

/// Run `f` with validation and out-of-memory error scopes open, so a device problem becomes a
/// `None` (CPU fallback) instead of an uncaptured-error panic.
fn guarded<T>(device: &wgpu::Device, f: impl FnOnce() -> Option<T>) -> Option<T> {
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let memory = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let result = f();
    let out_of_memory = pollster::block_on(memory.pop()).is_some();
    let invalid = pollster::block_on(validation.pop()).is_some();
    if out_of_memory || invalid { None } else { result }
}

// ---- helpers -----------------------------------------------------------------------------------

fn buffer(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(4), usage, mapped_at_creation: false })
}

fn uniform(context: &GpuContext, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    let buf = buffer(&context.device, label, bytes.len() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&buf, 0, bytes);
    buf
}

fn bind(context: &GpuContext, pipeline: &wgpu::ComputePipeline, buffers: &[&wgpu::Buffer]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(index, buf)| wgpu::BindGroupEntry { binding: index as u32, resource: buf.as_entire_binding() })
        .collect();
    context.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("inku fx bindings"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    })
}

/// Workgroup grid for `count` items at `group` items per workgroup (kept 2-D so huge images do not
/// exceed the per-dimension dispatch limit; the shaders rebuild the linear index from it).
fn grid(count: usize, group: usize) -> (u32, u32) {
    let total = count.div_ceil(group).max(1) as u32;
    let x = total.min(4096);
    (x, total.div_ceil(x))
}

fn dispatch(encoder: &mut wgpu::CommandEncoder, label: &str, pipeline: &wgpu::ComputePipeline, bind_group: &wgpu::BindGroup, groups: (u32, u32)) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bind_group, &[]);
    pass.dispatch_workgroups(groups.0, groups.1, 1);
}

/// Copy `source` into a mappable buffer, wait for the GPU and return its words.
fn read_back(context: &GpuContext, mut encoder: wgpu::CommandEncoder, source: &wgpu::Buffer, bytes: u64, readback: &wgpu::Buffer) -> Option<Vec<u32>> {
    encoder.copy_buffer_to_buffer(source, 0, readback, 0, bytes);
    context.queue.submit([encoder.finish()]);
    let slice = readback.slice(..bytes);
    let (tx, rx) = mpsc::sync_channel(1);
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    context.instance.poll_all(true);
    rx.recv().ok()?.ok()?;
    let view = slice.get_mapped_range().ok()?;
    let words: &[u32] = bytemuck::cast_slice(&view);
    let out = words.to_vec();
    drop(view);
    readback.unmap();
    Some(out)
}

// ---- kernels -----------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn run_blur(
    context: &GpuContext,
    pl: &Pipelines,
    w: usize,
    h: usize,
    px: &[u32],
    radii: &[u32],
    rows: bool,
    columns: bool,
) -> Option<Vec<u32>> {
    let count = w * h;
    let pixel_bytes = count as u64 * 4;
    let float_bytes = count as u64 * 8;
    // One thread per row / column.
    if w.div_ceil(64) > 65_535 || h.div_ceil(64) > 65_535 {
        return None;
    }

    let device = &context.device;
    let pixels = buffer(
        device,
        "inku fx pixels",
        pixel_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let ping = buffer(device, "inku fx float A", float_bytes, wgpu::BufferUsages::STORAGE);
    let pong = buffer(device, "inku fx float B", float_bytes, wgpu::BufferUsages::STORAGE);
    let readback = buffer(device, "inku fx readback", pixel_bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&pixels, 0, bytemuck::cast_slice(px));

    let whole = Dims { v: [w as u32, h as u32, count as u32, 0] };
    let whole_uniform = uniform(context, "inku fx dims", bytemuck::bytes_of(&whole));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx blur encoder") });

    let to_f = bind(context, &pl.to_f, &[&pixels, &ping, &whole_uniform]);
    dispatch(&mut encoder, "inku fx to-float", &pl.to_f, &to_f, grid(count, 256));

    // Which buffer holds the current image: A (ping) or B (pong).
    let mut in_ping = true;
    let mut uniforms = Vec::new();
    let mut groups_keep = Vec::new();
    let mut axes: Vec<bool> = Vec::new();
    if rows {
        axes.push(false);
    }
    if columns {
        axes.push(true);
    }
    for vertical in axes {
        for &radius in radii {
            let dims = Dims { v: [w as u32, h as u32, radius, u32::from(vertical)] };
            let params = uniform(context, "inku fx box params", bytemuck::bytes_of(&dims));
            let (from, to) = if in_ping { (&ping, &pong) } else { (&pong, &ping) };
            let group = bind(context, &pl.boxed, &[from, to, &params]);
            let lines = if vertical { w } else { h };
            dispatch(&mut encoder, "inku fx box", &pl.boxed, &group, (lines.div_ceil(64) as u32, 1));
            in_ping = !in_ping;
            uniforms.push(params);
            groups_keep.push(group);
        }
    }

    let current = if in_ping { &ping } else { &pong };
    let from_f = bind(context, &pl.from_f, &[current, &pixels, &whole_uniform]);
    dispatch(&mut encoder, "inku fx from-float", &pl.from_f, &from_f, grid(count, 256));

    read_back(context, encoder, &pixels, pixel_bytes, &readback)
}

fn run_point(
    context: &GpuContext,
    pl: &Pipelines,
    w: usize,
    h: usize,
    px: &[u32],
    mut fx: PointParams,
    lut: Option<&[f32]>,
) -> Option<Vec<u32>> {
    let count = w * h;
    let pixel_bytes = count as u64 * 4;
    fx.head[1] = w as u32;
    fx.head[2] = count as u32;
    if fx.head[0] == 7 {
        // Vignette: the image's centre, and the distances that reach its edges.
        let (cx, cy) = ((w as f32 - 1.0) / 2.0, (h as f32 - 1.0) / 2.0);
        fx.f1 = [cx, cy, cx.max(1.0), cy.max(1.0)];
    }

    let device = &context.device;
    let pixels = buffer(
        device,
        "inku fx pixels",
        pixel_bytes,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let readback = buffer(device, "inku fx readback", pixel_bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let table_len = lut.map_or(1, <[f32]>::len).max(1);
    let table = buffer(device, "inku fx lookup table", table_len as u64 * 4, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
    context.queue.write_buffer(&pixels, 0, bytemuck::cast_slice(px));
    if let Some(lut) = lut {
        context.queue.write_buffer(&table, 0, bytemuck::cast_slice(lut));
    }
    let params = uniform(context, "inku fx point params", bytemuck::bytes_of(&fx));
    let group = bind(context, &pl.point, &[&pixels, &params, &table]);

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku fx point encoder") });
    dispatch(&mut encoder, "inku fx pointwise", &pl.point, &group, grid(count, 256));
    read_back(context, encoder, &pixels, pixel_bytes, &readback)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effects::Value;

    /// The shared GPU device, or None (no GPU on this machine: the tests skip).
    fn device_ready() -> bool {
        gpu::initialize_async();
        let started = std::time::Instant::now();
        while !gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let ready = gpu::shared_context().is_some_and(|c| pipelines(&c).is_some());
        if !ready {
            eprintln!("no GPU effects on this machine: skipping");
        }
        ready
    }

    /// A test picture: smooth colour ramps, hard edges, and every kind of alpha (0, 255 and in
    /// between), premultiplied. Big enough to take the GPU path (`MIN_PIXELS`).
    fn picture(w: usize, h: usize) -> Vec<u32> {
        let mut px = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let n = crate::effects::tests_hash(x as u32, y as u32);
                let a = match (x / 37 + y / 23) % 4 {
                    0 => 255,
                    1 => 0,
                    2 => (n & 255) as u8,
                    _ => ((x * 255) / w) as u8,
                };
                let c = [((x * 255) / w) as u8, ((y * 255) / h) as u8, (n >> 8) as u8];
                let m = |v: u8| ((v as u32 * a as u32 + 127) / 255) as u8;
                px.push(u32::from_ne_bytes([m(c[0]), m(c[1]), m(c[2]), a]));
            }
        }
        px
    }

    /// GPU and CPU results agree: no channel more than `step` apart, and at most `share` of the
    /// pixels differing at all (float maths may round a value at .5 the other way now and then).
    fn agree(kind: EffectKind, p: &Params, step: u8, share: f64) {
        let (w, h) = (701, 503); // (odd sizes: rows that do not fill a workgroup)
        let px = picture(w, h);
        let Some(gpu) = try_run(kind, p, w, h, &px) else { panic!("{kind:?}: the GPU path declined") };
        let cpu = kind.run_cpu(p, w, h, px);
        let mut differing = 0usize;
        let mut worst = 0u8;
        for (i, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            if g == c {
                continue;
            }
            differing += 1;
            let d = g.to_ne_bytes().iter().zip(c.to_ne_bytes()).map(|(a, b)| a.abs_diff(b)).max().unwrap_or(0);
            if d > worst {
                worst = d;
                if d > step {
                    eprintln!("{kind:?}: pixel ({}, {}) GPU {:08x} CPU {:08x}", i % w, i / w, g, c);
                }
            }
        }
        let allowed = (share * cpu.len() as f64).ceil() as usize;
        assert!(worst <= step, "{kind:?}: a channel differs by {worst} (allowed {step})");
        assert!(differing <= allowed, "{kind:?}: {differing} pixels differ (allowed {allowed})");
    }

    fn params(kind: EffectKind, set: &[(&'static str, Value)]) -> Params {
        let mut p = Params::defaults(kind.params());
        for &(key, value) in set {
            p.set(key, value);
        }
        p
    }

    #[test]
    fn pointwise_colour_effects_match_the_cpu() {
        if !device_ready() {
            return;
        }
        agree(EffectKind::Invert, &params(EffectKind::Invert, &[("amount", Value::Num(63.0))]), 1, 0.001);
        agree(EffectKind::Brightness, &params(EffectKind::Brightness, &[("brightness", Value::Num(12.0)), ("contrast", Value::Num(30.0)), ("gamma", Value::Num(1.4))]), 1, 0.001);
        agree(EffectKind::Posterise, &params(EffectKind::Posterise, &[("levels", Value::Num(5.0))]), 1, 0.001);
        agree(EffectKind::Threshold, &params(EffectKind::Threshold, &[("softness", Value::Num(20.0))]), 1, 0.001);
        agree(EffectKind::HueSat, &params(EffectKind::HueSat, &[("hue", Value::Num(40.0)), ("saturation", Value::Num(-30.0)), ("lightness", Value::Num(15.0))]), 1, 0.001);
    }

    #[test]
    fn gradient_map_and_vignette_match_the_cpu() {
        if !device_ready() {
            return;
        }
        agree(EffectKind::GradientMap, &params(EffectKind::GradientMap, &[]), 1, 0.001);
        agree(EffectKind::GradientMap, &params(EffectKind::GradientMap, &[("amount", Value::Num(45.0))]), 1, 0.001);
        agree(EffectKind::Vignette, &params(EffectKind::Vignette, &[]), 1, 0.001);
        agree(EffectKind::Vignette, &params(EffectKind::Vignette, &[("colour", Value::Colour([200, 40, 90])), ("softness", Value::Num(0.0)), ("size", Value::Num(35.0))]), 1, 0.001);
    }

    #[test]
    fn palette_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        // Fixed palettes with whole-number colours: the distances are exact on both sides.
        for (palette, dither) in [(1, 0.0), (3, 40.0), (6, 100.0), (7, 0.0)] {
            agree(EffectKind::Palette, &params(EffectKind::Palette, &[("palette", Value::Index(palette)), ("dither", Value::Num(dither))]), 0, 0.0);
        }
        // Adaptive colours are fractions: a near tie may go the other way for the odd pixel.
        agree(EffectKind::Palette, &params(EffectKind::Palette, &[("count", Value::Num(12.0)), ("dither", Value::Num(30.0))]), 255, 0.0005);
    }

    #[test]
    fn noise_matches_the_cpu() {
        if !device_ready() {
            return;
        }
        agree(EffectKind::Noise, &params(EffectKind::Noise, &[]), 1, 0.001);
        agree(EffectKind::Noise, &params(EffectKind::Noise, &[("mono", Value::Flag(false)), ("size", Value::Num(3.0)), ("seed", Value::Num(417.0)), ("amount", Value::Num(80.0))]), 1, 0.001);
    }
}
