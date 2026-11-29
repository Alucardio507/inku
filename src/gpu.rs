//! GPU compute kernels for brush rasterisation, image effects, and canvas mip preparation.
//!
//! A pointer-movement segment is uploaded as a compact array of dabs. One WGPU compute dispatch
//! evaluates all those dabs per pixel, applies the stroke-flow accumulator, samples a persistent
//! R8 paper-grain texture, and composites all brush blend modes. This deliberately batches dabs:
//! mapping a GPU buffer back for every dab would serialize the CPU and GPU and can be slower than
//! the old CPU kernel.
//!
//! The document remains the authoritative, undoable tiled pixel store. Only the touched rectangle
//! is read back once per input segment, preserving the existing layer, undo, save/load, and
//! partial-texture-update paths. The specialised Blend/smudge tool retains its CPU engine.

use std::{
    borrow::Cow,
    sync::{Arc, Mutex, OnceLock, mpsc},
    thread,
};

use bytemuck::{Pod, Zeroable};

use crate::{effects::{EffectKind, Params as EffectParams}, raster::IRect, tool::Style};

/// Minimum brush diameter for switching the large-dab path to the GPU.
pub(crate) const MIN_GPU_BRUSH_SIZE: i32 = 32;
/// Bound scratch/readback allocations for unusually large brush and image dispatches.
pub(crate) const MAX_GPU_PIXELS: usize = 4_000_000;
/// Bound the per-invocation dab loop. Ordinary pointer events contain far fewer dabs.
pub(crate) const MAX_GPU_DABS: usize = 64;

const FLOW_LUT_SIZE: usize = 1024;
const WORKGROUP: u32 = 8;
/// Pointwise GPU effects are only dispatched when the transfer cost is amortised by enough
/// pixels. Smaller selections stay on the existing SIMD-friendly Rayon CPU path.
pub(crate) const MIN_GPU_EFFECT_PIXELS: usize = 512 * 1024;
const EFFECT_WORKGROUP: u32 = 128;

const POINTWISE_SHADER: &str = r#"
struct PointParams {
    // width, height, effect mode, reserved
    dimensions: vec4<u32>,
    // Effect-specific scalar values
    values: vec4<f32>,
    // Effect-specific integer flags / seed
    flags: vec4<u32>,
    colour0: vec4<f32>,
    colour1: vec4<f32>,
    colour2: vec4<f32>,
};

@group(0) @binding(0) var<storage, read> source_pixels: array<u32>;
@group(0) @binding(1) var<storage, read_write> destination_pixels: array<u32>;
@group(0) @binding(2) var<uniform> p: PointParams;
@group(0) @binding(3) var<storage, read> brightness_lut: array<f32>;

fn straight_channels(pixel: u32) -> vec3<u32> {
    let a = (pixel >> 24u) & 255u;
    let stored = vec3<u32>(pixel & 255u, (pixel >> 8u) & 255u, (pixel >> 16u) & 255u);
    if a == 0u || a == 255u {
        return stored;
    }
    return min((stored * vec3<u32>(255u) + vec3<u32>(a / 2u)) / vec3<u32>(a), vec3<u32>(255u));
}

fn byte_round(value: f32) -> u32 {
    return u32(clamp(floor(value * 255.0 + 0.5), 0.0, 255.0));
}

fn pack_straight(rgb: vec3<f32>, alpha: u32) -> u32 {
    let c = vec3<u32>(byte_round(rgb.x), byte_round(rgb.y), byte_round(rgb.z));
    let a = min(alpha, 255u);
    let premul = (c * vec3<u32>(a) + vec3<u32>(127u)) / vec3<u32>(255u);
    return premul.x | (premul.y << 8u) | (premul.z << 16u) | (a << 24u);
}

fn smooth_edge(a: f32, b: f32, x: f32) -> f32 {
    let t = clamp((x - a) / (b - a), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn mix_rgb(a: vec3<f32>, b: vec3<f32>, t: f32) -> vec3<f32> {
    return a + (b - a) * t;
}

fn luma_rgb(c: vec3<f32>) -> f32 {
    return 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
}

fn rgb_to_hsl(c: vec3<f32>) -> vec3<f32> {
    let mx = max(c.x, max(c.y, c.z));
    let mn = min(c.x, min(c.y, c.z));
    let light = (mx + mn) * 0.5;
    let delta = mx - mn;
    if delta <= 1.0e-6 {
        return vec3<f32>(0.0, 0.0, light);
    }
    let saturation = min(delta / max(1.0 - abs(2.0 * light - 1.0), 1.0e-6), 1.0);
    var hue = 0.0;
    if mx == c.x {
        hue = ((c.y - c.z) / delta);
        hue = hue - floor(hue / 6.0) * 6.0;
    } else if mx == c.y {
        hue = (c.z - c.x) / delta + 2.0;
    } else {
        hue = (c.x - c.y) / delta + 4.0;
    }
    return vec3<f32>(hue * 60.0, saturation, light);
}

fn hsl_to_rgb(hsl: vec3<f32>) -> vec3<f32> {
    let chroma = (1.0 - abs(2.0 * hsl.z - 1.0)) * hsl.y;
    let hue_degrees = hsl.x - floor(hsl.x / 360.0) * 360.0;
    let hue = hue_degrees / 60.0;
    let hue_pair = hue - floor(hue / 2.0) * 2.0;
    let x = chroma * (1.0 - abs(hue_pair - 1.0));
    var rgb = vec3<f32>(0.0);
    switch u32(hue) {
        case 0u: { rgb = vec3<f32>(chroma, x, 0.0); }
        case 1u: { rgb = vec3<f32>(x, chroma, 0.0); }
        case 2u: { rgb = vec3<f32>(0.0, chroma, x); }
        case 3u: { rgb = vec3<f32>(0.0, x, chroma); }
        case 4u: { rgb = vec3<f32>(x, 0.0, chroma); }
        default: { rgb = vec3<f32>(chroma, 0.0, x); }
    }
    let m = hsl.z - chroma * 0.5;
    return rgb + vec3<f32>(m);
}

fn hash32(input: u32) -> u32 {
    var x = input;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    return x ^ (x >> 16u);
}

fn hash3(a: u32, b: u32, c: u32) -> u32 {
    return hash32(a * 0x9e3779b1u ^ hash32(b * 0x85ebca6bu ^ hash32(c ^ 0x27d4eb2fu)));
}

fn unit_hash(h: u32) -> f32 {
    return f32(h >> 8u) / 16777216.0;
}

fn premultiplied_mix(pixel: u32, colour: vec3<f32>, amount: f32, alpha: u32) -> u32 {
    let source = vec3<f32>(
        f32(pixel & 255u),
        f32((pixel >> 8u) & 255u),
        f32((pixel >> 16u) & 255u)
    );
    let straight = vec3<u32>(byte_round(colour.x), byte_round(colour.y), byte_round(colour.z));
    let premultiplied_colour = (straight * vec3<u32>(alpha) + vec3<u32>(127u)) / vec3<u32>(255u);
    let mixed = clamp(source + (vec3<f32>(premultiplied_colour) - source) * amount, vec3<f32>(0.0), vec3<f32>(f32(alpha)));
    let rgb = vec3<u32>(floor(mixed + vec3<f32>(0.5)));
    return rgb.x | (rgb.y << 8u) | (rgb.z << 16u) | (alpha << 24u);
}

@compute @workgroup_size(128, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let index = id.x;
    var count = p.dimensions.x * p.dimensions.y;
    if p.dimensions.z == 8u {
        count = p.dimensions.y * p.dimensions.y * p.dimensions.w;
    }
    if index >= count {
        return;
    }
    let pixel = source_pixels[index];
    let alpha = (pixel >> 24u) & 255u;
    let bytes = straight_channels(pixel);
    let rgb = vec3<f32>(bytes) / 255.0;
    var result = pixel;

    // Keep these mode numbers in sync with the EffectKind match in gpu.rs.
    switch p.dimensions.z {
        case 0u: { // Invert
            var colour = rgb;
            for (var channel = 0u; channel < 3u; channel = channel + 1u) {
                if p.flags[channel] != 0u {
                    colour[channel] = rgb[channel] + ((1.0 - rgb[channel]) - rgb[channel]) * p.values.x;
                }
            }
            result = pack_straight(colour, alpha);
        }
        case 1u: { // Brightness / contrast / gamma (CPU-precomputed lookup preserves its curve)
            if alpha != 0u {
                let colour = vec3<f32>(
                    brightness_lut[bytes.x],
                    brightness_lut[bytes.y],
                    brightness_lut[bytes.z]
                );
                result = pack_straight(colour, alpha);
            }
        }
        case 2u: { // Two-colour threshold
            let luma = luma_rgb(rgb);
            var t = 0.0;
            if p.values.y <= 0.0 {
                if luma >= p.values.x { t = 1.0; }
            } else {
                t = smooth_edge(p.values.x - p.values.y, p.values.x + p.values.y, luma);
            }
            result = pack_straight(mix_rgb(p.colour0.xyz, p.colour1.xyz, t), alpha);
        }
        case 3u: { // Posterise
            let levels = max(floor(p.values.x + 0.5), 2.0) - 1.0;
            let colour = floor(rgb * levels + vec3<f32>(0.5)) / levels;
            result = pack_straight(colour, alpha);
        }
        case 4u: { // Three-stop gradient map
            let luma = luma_rgb(rgb);
            var mapped = vec3<f32>(0.0);
            if luma < 0.5 {
                mapped = mix_rgb(p.colour0.xyz, p.colour1.xyz, luma * 2.0);
            } else {
                mapped = mix_rgb(p.colour1.xyz, p.colour2.xyz, (luma - 0.5) * 2.0);
            }
            result = pack_straight(mix_rgb(rgb, mapped, p.values.x), alpha);
        }
        case 5u: { // Hue, saturation and lightness
            if alpha != 0u {
                var hsl = rgb_to_hsl(rgb);
                hsl.y = clamp(hsl.y * (1.0 + p.values.y), 0.0, 1.0);
                if p.values.z >= 0.0 {
                    hsl.z = hsl.z + (1.0 - hsl.z) * p.values.z;
                } else {
                    hsl.z = hsl.z * (1.0 + p.values.z);
                }
                hsl.x = hsl.x + p.values.x;
                result = pack_straight(hsl_to_rgb(hsl), alpha);
            }
        }
        case 6u: { // Deterministic film grain
            if alpha != 0u {
                let width = p.dimensions.x;
                let x = index % width;
                let y = index / width;
                let size = max(u32(p.values.y), 1u);
                let gx = x / size;
                let gy = y / size;
                let amount = p.values.x;
                let seed = p.flags.x * 7u;
                let n0 = (unit_hash(hash3(gx, gy, seed)) * 2.0 - 1.0) * amount;
                let n1 = (unit_hash(hash3(gx, gy, seed + 1u)) * 2.0 - 1.0) * amount;
                let n2 = (unit_hash(hash3(gx, gy, seed + 2u)) * 2.0 - 1.0) * amount;
                var noise = vec3<f32>(n0, n1, n2);
                if p.flags.y != 0u {
                    noise = vec3<f32>(n0);
                }
                let stored = vec3<f32>(
                    f32(pixel & 255u),
                    f32((pixel >> 8u) & 255u),
                    f32((pixel >> 16u) & 255u)
                );
                let grain = clamp(stored + noise * (f32(alpha) / 255.0), vec3<f32>(0.0), vec3<f32>(f32(alpha)));
                let out_bytes = vec3<u32>(floor(grain + vec3<f32>(0.5)));
                result = out_bytes.x | (out_bytes.y << 8u) | (out_bytes.z << 16u) | (alpha << 24u);
            }
        }
        case 7u: { // Vignette
            if alpha != 0u {
                let width = f32(p.dimensions.x);
                let height = f32(p.dimensions.y);
                let cx = (width - 1.0) * 0.5;
                let cy = (height - 1.0) * 0.5;
                let x = f32(index % p.dimensions.x);
                let y = f32(index / p.dimensions.x);
                let dx = (x - cx) / max(cx, 1.0);
                let dy = (y - cy) / max(cy, 1.0);
                let distance = sqrt(dx * dx + dy * dy) / 1.41421356237;
                let t = smooth_edge(p.values.y - p.values.z, p.values.y + p.values.z, distance) * p.values.x;
                result = premultiplied_mix(pixel, p.colour0.xyz, t, alpha);
            }
        }
        case 8u: { // Smooth tile mip generation; a single dispatch handles many visible tiles
            let source_side = p.dimensions.x;
            let output_side = p.dimensions.y;
            let output_tile_len = output_side * output_side;
            let tile = index / output_tile_len;
            let local = index % output_tile_len;
            let ox = local % output_side;
            let oy = local / output_side;
            let factor = u32(p.values.x);
            let source_base = tile * source_side * source_side;
            let sample_count = factor * factor;
            var sum = vec4<u32>(0u);
            for (var sy = 0u; sy < factor; sy = sy + 1u) {
                for (var sx = 0u; sx < factor; sx = sx + 1u) {
                    let source_index = source_base + (oy * factor + sy) * source_side + ox * factor + sx;
                    let source_pixel = source_pixels[source_index];
                    sum = sum + vec4<u32>(
                        source_pixel & 255u,
                        (source_pixel >> 8u) & 255u,
                        (source_pixel >> 16u) & 255u,
                        (source_pixel >> 24u) & 255u
                    );
                }
            }
            let average = (sum + vec4<u32>(sample_count / 2u)) / vec4<u32>(sample_count);
            result = average.x | (average.y << 8u) | (average.z << 16u) | (average.w << 24u);
        }
        default: {}
    }
    destination_pixels[index] = result;
}
"#;

const BRUSH_SHADER: &str = r#"
struct Params {
    // width, height, canvas-space x origin, canvas-space y origin
    rect: vec4<u32>,
    // straight ink RGB in byte units, brush opacity (0..1)
    ink: vec4<f32>,
    // roundness, hardness, flow, document-anchored grain strength
    shape: vec4<f32>,
    // mask dimension (zero means analytic), paint enabled, direct mode, erase mode
    flags: vec4<u32>,
    // number of dabs, BlendMode::ALL index, reserved, reserved
    batch: vec4<u32>,
};

struct Dab {
    // dab centre relative to rect origin, half size, direction angle
    centre: vec4<f32>,
    // pressure-adjusted strength in x; remaining components reserved
    extra: vec4<f32>,
};

@group(0) @binding(0) var<storage, read_write> alpha_state: array<u32>;
@group(0) @binding(1) var<storage, read> base_pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> painted_pixels: array<u32>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var mask_texture: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> flow_lut: array<f32>;
@group(0) @binding(6) var<storage, read> dabs: array<Dab>;
@group(0) @binding(7) var grain_texture: texture_2d<f32>;

fn soft_edge(value: f32) -> f32 {
    let t = clamp(value, 0.0, 1.0);
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

fn superellipse_distance(au: f32, av: f32, roundness: f32, radius: f32) -> f32 {
    if radius <= 1.0e-12 {
        return 1.0;
    }
    let exponent = 2.0 / clamp(roundness, 1.0e-6, 1.0);
    let q = 2.0 * exponent - 2.0;
    let grad = sqrt(pow(au / radius, q) + pow(av / radius, q));
    if grad <= 1.0e-12 {
        return 1.0;
    }
    return clamp((1.0 - radius) / grad, 0.0, 1.0);
}

fn dab_coverage(u: f32, v: f32, roundness_in: f32, hardness: f32) -> f32 {
    let au = abs(u);
    let av = abs(v);
    let roundness = clamp(roundness_in, 0.0, 1.0);
    var radius: f32;
    if roundness <= 0.0 {
        radius = max(au, av);
    } else if roundness >= 1.0 {
        radius = length(vec2<f32>(au, av));
    } else {
        let exponent = 2.0 / roundness;
        let maximum = max(au, av);
        if maximum <= 1.0e-12 {
            radius = 0.0;
        } else {
            radius = maximum * pow(pow(au / maximum, exponent) + pow(av / maximum, exponent), 1.0 / exponent);
        }
    }
    if radius > 1.0 {
        return 0.0;
    }
    if hardness >= 1.0 {
        return 1.0;
    }

    let feather = 1.0 - clamp(hardness, 0.0, 0.999);
    var distance = 1.0;
    if roundness > 0.0 {
        distance = superellipse_distance(au, av, roundness, radius);
    }
    let rounded = soft_edge(distance / feather);
    if roundness >= 0.5 {
        return rounded;
    }
    let separable = soft_edge((1.0 - au) / feather) * soft_edge((1.0 - av) / feather);
    if roundness <= 0.0 {
        return separable;
    }
    let t = clamp(roundness / 0.5, 0.0, 1.0);
    let blend = t * t * (3.0 - 2.0 * t);
    return separable + (rounded - separable) * blend;
}

fn mask_at(x: i32, y: i32, dim: i32) -> f32 {
    if x < 0 || y < 0 || x >= dim || y >= dim {
        return 0.0;
    }
    return textureLoad(mask_texture, vec2<i32>(x, y), 0).r;
}

fn sample_mask(pos: vec2<f32>, dim: i32) -> f32 {
    let x0 = i32(floor(pos.x));
    let y0 = i32(floor(pos.y));
    let tx = pos.x - f32(x0);
    let ty = pos.y - f32(y0);
    let a = mask_at(x0, y0, dim);
    let b = mask_at(x0 + 1, y0, dim);
    let c = mask_at(x0, y0 + 1, dim);
    let d = mask_at(x0 + 1, y0 + 1, dim);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    // Match the CPU mask sampler's final R8 quantisation.
    return floor(clamp(top + (bottom - top) * ty, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
}

fn dab_coverage_at(pixel: vec2<f32>, dab: Dab) -> f32 {
    let half_size = dab.centre.z;
    let roundness = p.shape.x;
    let hardness = p.shape.y;
    let delta_from_centre = abs(pixel - dab.centre.xy);
    var extent = half_size + 1.0;
    if roundness < 1.0 && dab.centre.w != 0.0 {
        let c = abs(cos(dab.centre.w));
        let s = abs(sin(dab.centre.w));
        extent = half_size * (c + s) + 1.0;
    }
    if delta_from_centre.x > extent || delta_from_centre.y > extent {
        return 0.0;
    }
    if roundness >= 1.0 {
        let distance = length(pixel - dab.centre.xy);
        if hardness >= 0.999 {
            return clamp(half_size - distance + 0.5, 0.0, 1.0);
        }
        let softness = 1.0 / (1.0 - clamp(hardness, 0.0, 0.999));
        return soft_edge((1.0 - distance / half_size) * softness);
    }

    // Unturned brushes up to 1,024 px use a cached, 2x supersampled R8 mask texture.
    if p.flags.x > 0u && dab.centre.w == 0.0 && half_size * 2.0 <= 1024.0 {
        let dim = i32(p.flags.x);
        let scale = f32(dim) / (half_size * 2.0);
        let edge = f32(dim) * 0.5 - 0.5;
        let uv = (pixel - dab.centre.xy) * scale + vec2<f32>(edge, edge);
        return sample_mask(uv, dim);
    }

    // Turned or very large brushes use four sub-pixel samples, matching the CPU reference path.
    let cs = cos(dab.centre.w);
    let sn = sin(dab.centre.w);
    var sum = 0.0;
    for (var sy = 0u; sy < 2u; sy = sy + 1u) {
        for (var sx = 0u; sx < 2u; sx = sx + 1u) {
            // `pixel` is already at x+0.5/y+0.5; offsets of +/-0.25 yield .25/.75 samples.
            let offset = vec2<f32>(select(-0.25, 0.25, sx == 1u), select(-0.25, 0.25, sy == 1u));
            let delta = pixel + offset - dab.centre.xy;
            let u = (delta.x * cs + delta.y * sn) / half_size;
            let v = (-delta.x * sn + delta.y * cs) / half_size;
            sum = sum + dab_coverage(u, v, roundness, hardness) * 0.25;
        }
    }
    return sum;
}

fn dither_threshold(x: i32, y: i32) -> f32 {
    let f = f32(x) * 0.06711056 + f32(y) * 0.00583715;
    let g = 52.9829189 * fract(f);
    return min(fract(g), 0.999999);
}

fn pack_pixel(value: vec4<f32>, x: i32, y: i32) -> u32 {
    let threshold = dither_threshold(x, y);
    let alpha_value = select(floor(value.a + threshold), floor(value.a + 0.5), value.a < 1.0);
    let a = u32(clamp(alpha_value, 0.0, 255.0));
    let r = u32(clamp(floor(value.r + threshold), 0.0, f32(a)));
    let g = u32(clamp(floor(value.g + threshold), 0.0, f32(a)));
    let b = u32(clamp(floor(value.b + threshold), 0.0, f32(a)));
    return r | (g << 8u) | (b << 16u) | (a << 24u);
}

fn hard_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        return cb * (2.0 * cs);
    }
    let t = 2.0 * cs - 1.0;
    return cb + t - cb * t;
}

fn soft_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        return cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb);
    }
    var d = sqrt(max(cb, 0.0));
    if cb <= 0.25 {
        d = ((16.0 * cb - 12.0) * cb + 4.0) * cb;
    }
    return cb + (2.0 * cs - 1.0) * (d - cb);
}

// Numeric mode cases must stay in the same order as BlendMode::ALL in blend.rs.
fn blend_channel(mode: u32, cb: f32, cs: f32) -> f32 {
    switch mode {
        case 1u: { return cb * cs; }
        case 2u: { return cb + cs - cb * cs; }
        case 3u: { return hard_light(cs, cb); }
        case 4u: { return soft_light(cb, cs); }
        case 5u: { return hard_light(cb, cs); }
        case 6u: { return min(cb, cs); }
        case 7u: { return max(cb, cs); }
        case 8u: {
            if cb <= 0.0 { return 0.0; }
            if cs >= 1.0 { return 1.0; }
            return min(cb / (1.0 - cs), 1.0);
        }
        case 9u: {
            if cb >= 1.0 { return 1.0; }
            if cs <= 0.0 { return 0.0; }
            return 1.0 - min((1.0 - cb) / cs, 1.0);
        }
        case 10u: { return max(cb + cs - 1.0, 0.0); }
        case 11u: { return min(cb + cs, 1.0); }
        case 12u: { return abs(cb - cs); }
        case 13u: { return cb + cs - 2.0 * cb * cs; }
        default: { return cs; }
    }
}

fn lum(c: vec3<f32>) -> f32 {
    return 0.3 * c.r + 0.59 * c.g + 0.11 * c.b;
}

fn sat(c: vec3<f32>) -> f32 {
    return max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
}

fn clip_color(c_in: vec3<f32>) -> vec3<f32> {
    let l = lum(c_in);
    let n = min(c_in.r, min(c_in.g, c_in.b));
    let x = max(c_in.r, max(c_in.g, c_in.b));
    var c = c_in;
    if n < 0.0 {
        let d = l - n;
        if abs(d) > 1.0e-12 {
            c = vec3<f32>(l) + (c - vec3<f32>(l)) * (l / d);
        }
    }
    if x > 1.0 {
        let d = x - l;
        if abs(d) > 1.0e-12 {
            c = vec3<f32>(l) + (c - vec3<f32>(l)) * ((1.0 - l) / d);
        }
    }
    return c;
}

fn set_lum(c: vec3<f32>, l: f32) -> vec3<f32> {
    return clip_color(c + vec3<f32>(l - lum(c)));
}

fn set_sat(c: vec3<f32>, target_saturation: f32) -> vec3<f32> {
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    if mx > mn {
        return (c - vec3<f32>(mn)) * (target_saturation / (mx - mn));
    }
    return vec3<f32>(0.0);
}

fn blend_rgb(mode: u32, cb: vec3<f32>, cs: vec3<f32>) -> vec3<f32> {
    switch mode {
        case 14u: { return set_lum(set_sat(cs, sat(cb)), lum(cb)); }
        case 15u: { return set_lum(set_sat(cb, sat(cs)), lum(cb)); }
        case 16u: { return set_lum(cs, lum(cb)); }
        case 17u: { return set_lum(cb, lum(cs)); }
        default: { return cs; }
    }
}

fn composite(base: u32, opacity: f32) -> vec4<f32> {
    let r = f32(base & 255u);
    let g = f32((base >> 8u) & 255u);
    let b = f32((base >> 16u) & 255u);
    let a = f32((base >> 24u) & 255u);
    let pb = vec3<f32>(r, g, b);
    let k = 1.0 - opacity;

    if p.flags.w == 1u {
        if p.flags.z == 1u {
            let cap = 255.0 * k;
            if a <= cap { return vec4<f32>(pb, a); }
            if a <= 0.0 { return vec4<f32>(0.0); }
            return vec4<f32>(pb * (cap / a), cap);
        }
        return vec4<f32>(pb * k, a * k);
    }

    let mode = p.batch.y;
    let ink = p.ink.xyz;
    if mode == 0u {
        if p.flags.z == 1u {
            return vec4<f32>(ink * opacity, 255.0 * opacity);
        }
        return vec4<f32>(pb * k + ink * opacity, a * k + 255.0 * opacity);
    }
    if mode == 18u {
        let w = opacity * (1.0 - a / 255.0);
        return vec4<f32>(pb + ink * w, a + 255.0 * w);
    }
    if mode == 19u {
        let w = opacity * a / 255.0;
        return vec4<f32>(pb * k + ink * w, a);
    }

    let ab = a / 255.0;
    let cs = ink / 255.0;
    var cb = cs;
    if a > 0.0 {
        cb = pb / a;
    }
    var blended: vec3<f32>;
    if mode == 14u || mode == 15u || mode == 16u || mode == 17u {
        blended = blend_rgb(mode, cb, cs);
    } else {
        blended = vec3<f32>(
            blend_channel(mode, cb.r, cs.r),
            blend_channel(mode, cb.g, cs.g),
            blend_channel(mode, cb.b, cs.b)
        );
    }
    let under = (1.0 - ab) * opacity;
    let both = opacity * ab * 255.0;
    let out_rgb = ink * under + pb * k + blended * both;
    return vec4<f32>(out_rgb, a * k + 255.0 * opacity);
}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.rect.x || id.y >= p.rect.y {
        return;
    }
    let index = id.y * p.rect.x + id.x;
    var current = alpha_state[index];
    let pixel = vec2<f32>(f32(id.x) + 0.5, f32(id.y) + 0.5);
    let flow = clamp(p.shape.z, 0.01, 1.0);

    // The alpha accumulator is quantised after each dab just like the CPU path. This preserves
    // the established flow/build-up response while doing every dab in the segment in one pass.
    for (var dab_index = 0u; dab_index < p.batch.x; dab_index = dab_index + 1u) {
        let dab = dabs[dab_index];
        let c = dab_coverage_at(pixel, dab);
        if c > 0.0 {
            let gx = i32(p.rect.z + id.x);
            let gy = i32(p.rect.w + id.y);
            var texture_factor = 1.0;
            if p.shape.w > 0.0 {
                let grain_xy = vec2<i32>(gx % 256, gy % 256);
                let grain = textureLoad(grain_texture, grain_xy, 0).r;
                texture_factor = mix(1.0, 0.25 + 0.75 * grain, clamp(p.shape.w, 0.0, 1.0));
            }
            let old = f32(current) / 65535.0;
            let af = min(c * texture_factor * dab.extra.x, 1.0) * flow;
            let maximum = max(old, af);
            var raised = maximum;
            if flow < 1.0 {
                let lut_index = u32(clamp(af * 1023.0 + 0.5, 0.0, 1023.0));
                let amount = flow_lut[lut_index];
                let built = old + amount * (1.0 - old);
                raised = maximum + (built - maximum) * (1.0 - flow);
            }
            let quantized = u32(clamp(raised, 0.0, 1.0) * 65535.0 + 0.5);
            current = max(current, quantized);
        }
    }
    alpha_state[index] = current;

    if p.flags.y == 1u {
        let opacity = (f32(current) / 65535.0) * p.ink.w;
        let base = base_pixels[index];
        if opacity < 0.001 {
            painted_pixels[index] = base;
        } else {
            let colour = composite(base, opacity);
            painted_pixels[index] = pack_pixel(colour, i32(p.rect.z + id.x), i32(p.rect.w + id.y));
        }
    }
}
"#;

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    rect: [u32; 4],
    ink: [f32; 4],
    shape: [f32; 4],
    flags: [u32; 4],
    batch: [u32; 4],
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PointwiseParams {
    dimensions: [u32; 4],
    values: [f32; 4],
    flags: [u32; 4],
    colour0: [f32; 4],
    colour1: [f32; 4],
    colour2: [f32; 4],
}

/// One uploaded dab. Coordinates are relative to the compute rectangle.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuDab {
    centre: [f32; 4],
    extra: [f32; 4],
}

impl GpuDab {
    pub(crate) fn new(x: f64, y: f64, size: i32, angle: f64, strength: f64) -> Self {
        Self {
            centre: [x as f32, y as f32, size as f32 * 0.5, angle as f32],
            extra: [strength.clamp(0.0, 1.0) as f32, 0.0, 0.0, 0.0],
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InitState {
    NotStarted,
    Pending,
    Ready,
    Failed,
}

static GPU_STATE: OnceLock<Mutex<InitState>> = OnceLock::new();
static GPU_CONTEXT: OnceLock<Mutex<Option<Arc<GpuContext>>>> = OnceLock::new();

fn state() -> &'static Mutex<InitState> {
    GPU_STATE.get_or_init(|| Mutex::new(InitState::NotStarted))
}

fn context_slot() -> &'static Mutex<Option<Arc<GpuContext>>> {
    GPU_CONTEXT.get_or_init(|| Mutex::new(None))
}

/// Start adapter/device creation on a worker thread. Safe to call more than once.
pub(crate) fn initialize_async() {
    let should_start = {
        let mut current = state().lock().unwrap_or_else(|e| e.into_inner());
        if *current == InitState::NotStarted {
            *current = InitState::Pending;
            true
        } else {
            false
        }
    };
    if !should_start {
        return;
    }

    let spawned = thread::Builder::new()
        .name("inku-gpu-init".into())
        .spawn(|| {
            let created = GpuContext::create().map(Arc::new);
            if let Some(context) = created {
                *context_slot().lock().unwrap_or_else(|e| e.into_inner()) = Some(context);
                *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Ready;
            } else {
                *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Failed;
            }
        });
    if spawned.is_err() {
        *state().lock().unwrap_or_else(|e| e.into_inner()) = InitState::Failed;
    }
}

/// Whether a compute device has finished initialising.
pub(crate) fn is_ready() -> bool {
    *state().lock().unwrap_or_else(|e| e.into_inner()) == InitState::Ready
}

struct GpuContext {
    instance: wgpu::Instance,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    /// Pixel-independent image effects share this second compute pipeline.
    pointwise_pipeline: Option<wgpu::ComputePipeline>,
    pointwise_layout: Option<wgpu::BindGroupLayout>,
    /// Immutable paper-grain texture shared by every stroke on this device.
    grain_view: wgpu::TextureView,
    _grain_texture: wgpu::Texture,
}

impl GpuContext {
    fn create() -> Option<Self> {
        if !cfg!(target_endian = "little") {
            eprintln!("[inku] GPU brush disabled: packed document pixels require little-endian storage");
            return None;
        }

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            // This is a trusted native application; retain the adapter's actual limits for compute sizing.
            apply_limit_buckets: false,
        })) {
            Ok(adapter) => adapter,
            Err(error) => {
                eprintln!("[inku] GPU brush unavailable ({error}); using CPU brush engine");
                return None;
            }
        };
        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            eprintln!("[inku] GPU brush adapter is software-rendered ({}); using CPU brush engine", info.name);
            return None;
        }
        let (device, queue) = match pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("inku brush compute device"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })) {
            Ok(device_queue) => device_queue,
            Err(error) => {
                eprintln!("[inku] GPU brush device request failed ({error}); using CPU brush engine");
                return None;
            }
        };

        // Log the actual adapter before compiling. In particular, Mesa/RADV may print its
        // non-conformance notice here; that notice is independent of WGSL validation.
        eprintln!(
            "[inku] WGPU adapter: {} (vendor {:#06x}, device {:#06x}, {:?}, {:?})",
            info.name, info.vendor, info.device, info.device_type, info.backend,
        );

        // Keep module and pipeline validation in separate scopes. The previous combined scope
        // discarded the ValidationError, turning every shader/compiler issue into an opaque
        // "shader validation failed" message and making backend-specific failures impossible
        // to diagnose.
        let shader_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku brush raster / compositing WGSL"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(BRUSH_SHADER)),
        });
        if let Some(error) = pollster::block_on(shader_scope.pop()) {
            eprintln!("[inku] GPU brush WGSL module validation failed: {error}");
            eprintln!("[inku] Using CPU brush engine");
            return None;
        }

        let pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("inku batched brush compute pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(pipeline_scope.pop()) {
            eprintln!("[inku] GPU brush compute-pipeline validation failed: {error}");
            eprintln!("[inku] Using CPU brush engine");
            return None;
        }
        let layout = pipeline.get_bind_group_layout(0);

        // The brush engine and image effects intentionally share one WGPU device/queue. A
        // pointwise shader validation failure disables only effect acceleration, not GPU drawing.
        // Keep module parsing and pipeline validation separate and preserve the full error so a
        // future WGSL/backend issue is diagnosable instead of silently degrading to the CPU.
        let (pointwise_pipeline, pointwise_layout) = {
            let pointwise_shader_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let pointwise_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("inku pointwise image effects WGSL"),
                source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(POINTWISE_SHADER)),
            });
            if let Some(error) = pollster::block_on(pointwise_shader_scope.pop()) {
                eprintln!("[inku] GPU pointwise WGSL module validation failed: {error}");
                (None, None)
            } else {
                let pointwise_pipeline_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("inku pointwise image effects pipeline"),
                    layout: None,
                    module: &pointwise_shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
                if let Some(error) = pollster::block_on(pointwise_pipeline_scope.pop()) {
                    eprintln!("[inku] GPU pointwise compute-pipeline validation failed: {error}");
                    (None, None)
                } else {
                    let effect_layout = pipeline.get_bind_group_layout(0);
                    (Some(pipeline), Some(effect_layout))
                }
            }
        };
        let grain_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku tileable brush paper grain"),
            size: wgpu::Extent3d { width: crate::brush_texture::SIZE as u32, height: crate::brush_texture::SIZE as u32, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &grain_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            crate::brush_texture::grain(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(crate::brush_texture::SIZE as u32),
                rows_per_image: Some(crate::brush_texture::SIZE as u32),
            },
            wgpu::Extent3d { width: crate::brush_texture::SIZE as u32, height: crate::brush_texture::SIZE as u32, depth_or_array_layers: 1 },
        );
        let grain_view = grain_texture.create_view(&wgpu::TextureViewDescriptor::default());
        eprintln!(
            "[inku] GPU compute ready: {} ({:?}, {:?}); pointwise effects {}",
            info.name,
            info.device_type,
            info.backend,
            if pointwise_pipeline.is_some() { "enabled" } else { "using CPU fallback" },
        );
        Some(Self {
            instance,
            device,
            queue,
            pipeline,
            layout,
            pointwise_pipeline,
            pointwise_layout,
            grain_view,
            _grain_texture: grain_texture,
        })
    }

    fn apply_pointwise(
        &self,
        pixels: &[u32],
        params: &PointwiseParams,
        lut: &[f32; 256],
    ) -> Result<Vec<u32>, ()> {
        let pipeline = self.pointwise_pipeline.as_ref().ok_or(())?;
        let layout = self.pointwise_layout.as_ref().ok_or(())?;
        let input_bytes = u64::try_from(pixels.len()).map_err(|_| ())?
            .checked_mul(std::mem::size_of::<u32>() as u64).ok_or(())?;
        let output_count = if params.dimensions[2] == 8 {
            (params.dimensions[1] as usize)
                .checked_mul(params.dimensions[1] as usize)
                .and_then(|n| n.checked_mul(params.dimensions[3] as usize)).ok_or(())?
        } else {
            pixels.len()
        };
        let output_bytes = u64::try_from(output_count).map_err(|_| ())?
            .checked_mul(std::mem::size_of::<u32>() as u64).ok_or(())?;
        let max_storage = self.device.limits().max_storage_buffer_binding_size as u64;
        if input_bytes == 0 || output_bytes == 0 || input_bytes > max_storage || output_bytes > max_storage {
            return Err(());
        }
        let groups = (output_count as u32).div_ceil(EFFECT_WORKGROUP);
        if groups > self.device.limits().max_compute_workgroups_per_dimension {
            return Err(());
        }

        let source = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku pointwise source pixels"),
            size: input_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let destination = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku pointwise destination pixels"),
            size: output_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku pointwise effect readback"),
            size: output_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku pointwise effect parameters"),
            size: std::mem::size_of::<PointwiseParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let lut_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku brightness lookup table"),
            size: (256 * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&source, 0, bytemuck::cast_slice(pixels));
        self.queue.write_buffer(&params_buffer, 0, bytemuck::bytes_of(params));
        self.queue.write_buffer(&lut_buffer, 0, bytemuck::cast_slice(lut));

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku pointwise effect bindings"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: source.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: destination.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: lut_buffer.as_entire_binding() },
            ],
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("inku pointwise effect command encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inku pointwise image effect"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&destination, 0, &readback, 0, output_bytes);
        self.queue.submit([encoder.finish()]);

        let slice = readback.slice(..output_bytes);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = tx.send(result); });
        self.instance.poll_all(true);
        rx.recv().map_err(|_| ())?.map_err(|_| ())?;
        let mapped = slice.get_mapped_range().map_err(|_| ())?;
        let words: &[u32] = bytemuck::cast_slice(&mapped);
        let output = words.to_vec();
        drop(mapped);
        readback.unmap();
        Ok(output)
    }
}

struct MaskKey {
    dim: i32,
    roundness: u64,
    hardness: u64,
}

fn rgb_uniform(colour: [u8; 3]) -> [f32; 4] {
    [colour[0] as f32 / 255.0, colour[1] as f32 / 255.0, colour[2] as f32 / 255.0, 0.0]
}

fn pointwise_parameters(
    kind: EffectKind,
    p: &EffectParams,
    width: usize,
    height: usize,
) -> Option<(PointwiseParams, [f32; 256])> {
    let (mode, values, flags, colour0, colour1, colour2, lut) = match kind {
        EffectKind::Invert => (
            0,
            [(p.num("amount") / 100.0) as f32, 0.0, 0.0, 0.0],
            [p.flag("red") as u32, p.flag("green") as u32, p.flag("blue") as u32, 0],
            [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 256],
        ),
        EffectKind::Brightness => {
            let brightness = (p.num("brightness") / 100.0) as f32;
            let contrast = ((p.num("contrast") / 100.0) as f32).clamp(-0.99, 0.99);
            let inverse_gamma = 1.0 / (p.num("gamma") as f32).max(0.05);
            let factor = ((contrast + 1.0) * std::f32::consts::FRAC_PI_4).tan();
            let mut lut = [0.0f32; 256];
            for (index, value) in lut.iter_mut().enumerate() {
                let x = (index as f32 / 255.0).powf(inverse_gamma);
                *value = ((x - 0.5) * factor + 0.5 + brightness).clamp(0.0, 1.0);
            }
            (1, [brightness, contrast, inverse_gamma, 0.0], [0; 4], [0.0; 4], [0.0; 4], [0.0; 4], lut)
        }
        EffectKind::Threshold => (
            2,
            [(p.num("level") / 100.0) as f32, (p.num("softness") / 100.0) as f32 * 0.5, 0.0, 0.0],
            [0; 4], rgb_uniform(p.colour("dark")), rgb_uniform(p.colour("light")), [0.0; 4], [0.0; 256],
        ),
        EffectKind::Posterise => (
            3,
            [p.num("levels") as f32, 0.0, 0.0, 0.0],
            [0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 256],
        ),
        EffectKind::GradientMap => (
            4,
            [(p.num("amount") / 100.0) as f32, 0.0, 0.0, 0.0],
            [0; 4], rgb_uniform(p.colour("shadows")), rgb_uniform(p.colour("mids")), rgb_uniform(p.colour("lights")), [0.0; 256],
        ),
        EffectKind::HueSat => (
            5,
            [p.num("hue") as f32, (p.num("saturation") / 100.0) as f32, (p.num("lightness") / 100.0) as f32, 0.0],
            [0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 256],
        ),
        EffectKind::Noise => (
            6,
            [
                (p.num("amount") / 100.0) as f32 * 255.0,
                p.num("size").round().max(1.0) as f32,
                0.0,
                0.0,
            ],
            [p.num("seed") as u32, p.flag("mono") as u32, 0, 0],
            [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 256],
        ),
        EffectKind::Vignette => (
            7,
            [
                (p.num("amount") / 100.0) as f32,
                (p.num("size") / 100.0) as f32,
                0.05 + 0.5 * (p.num("softness") / 100.0) as f32,
                0.0,
            ],
            [0; 4], rgb_uniform(p.colour("colour")), [0.0; 4], [0.0; 4], [0.0; 256],
        ),
        _ => return None,
    };
    Some((
        PointwiseParams {
            dimensions: [u32::try_from(width).ok()?, u32::try_from(height).ok()?, mode, 0],
            values,
            flags,
            colour0,
            colour1,
            colour2,
        },
        lut,
    ))
}

/// Run independent per-pixel effects on the shared compute device. `None` means the caller
/// should keep using its normal CPU implementation (small image, unsupported effect, or no GPU).
pub(crate) fn run_pointwise_effect(
    kind: EffectKind,
    params: &EffectParams,
    width: usize,
    height: usize,
    pixels: &[u32],
) -> Option<Vec<u32>> {
    let len = width.checked_mul(height)?;
    if width == 0 || height == 0 || len != pixels.len()
        || len < MIN_GPU_EFFECT_PIXELS || len > MAX_GPU_PIXELS
    {
        return None;
    }
    let context = context_slot().lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    let (uniform, lut) = pointwise_parameters(kind, params, width, height)?;
    context.apply_pointwise(pixels, &uniform, &lut).ok()
}

/// Whether the shared WGPU context has a usable pointwise compute pipeline.
pub(crate) fn supports_pointwise() -> bool {
    context_slot().lock().unwrap_or_else(|e| e.into_inner())
        .as_ref().is_some_and(|context| context.pointwise_pipeline.is_some())
}

/// Downsample a batch of already edge-clamped square tiles with one compute dispatch.
/// Input is a flat sequence of `tile_count` square images; output is the matching sequence
/// of factor-reduced images. The caller batches uploads to keep storage bounded.
pub(crate) fn downsample_mip_batch(
    source_pixels: &[u32],
    source_side: usize,
    tile_count: usize,
    factor: usize,
) -> Option<Vec<u32>> {
    if tile_count == 0 || factor < 2 || factor > 16 || !factor.is_power_of_two()
        || source_side == 0 || source_side % factor != 0
    {
        return None;
    }
    let source_tile_len = source_side.checked_mul(source_side)?;
    let expected = source_tile_len.checked_mul(tile_count)?;
    if source_pixels.len() != expected || expected > MAX_GPU_PIXELS {
        return None;
    }
    let context = context_slot().lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    if context.pointwise_pipeline.is_none() {
        return None;
    }
    let output_side = source_side / factor;
    let uniform = PointwiseParams {
        dimensions: [
            u32::try_from(source_side).ok()?,
            u32::try_from(output_side).ok()?,
            8,
            u32::try_from(tile_count).ok()?,
        ],
        values: [factor as f32, 0.0, 0.0, 0.0],
        flags: [0; 4],
        colour0: [0.0; 4],
        colour1: [0.0; 4],
        colour2: [0.0; 4],
    };
    context.apply_pointwise(source_pixels, &uniform, &[0.0; 256]).ok()
}

pub(crate) struct GpuBrushEngine {
    context: Arc<GpuContext>,
    alpha_buffer: Option<wgpu::Buffer>,
    base_buffer: Option<wgpu::Buffer>,
    painted_buffer: Option<wgpu::Buffer>,
    dabs_buffer: Option<wgpu::Buffer>,
    readback_buffer: Option<wgpu::Buffer>,
    capacity_bytes: u64,
    flow_buffer: wgpu::Buffer,
    /// Per-stroke uniform storage reused for every pointer segment.
    params_buffer: wgpu::Buffer,
    mask_texture: wgpu::Texture,
    mask_view: wgpu::TextureView,
    mask_key: Option<MaskKey>,
}

impl GpuBrushEngine {
    fn new(context: Arc<GpuContext>) -> Self {
        let flow_buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku flow response lookup"),
            size: (FLOW_LUT_SIZE * std::mem::size_of::<f32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let params_buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku reusable brush parameters"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mask_texture = context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku default brush mask"),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        context.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &mask_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255],
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(1), rows_per_image: Some(1) },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
        let mask_view = mask_texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            context,
            alpha_buffer: None,
            base_buffer: None,
            painted_buffer: None,
            dabs_buffer: None,
            readback_buffer: None,
            capacity_bytes: 0,
            flow_buffer,
            params_buffer,
            mask_texture,
            mask_view,
            mask_key: None,
        }
    }

    /// Return a fresh per-stroke engine if the asynchronous device initialiser has completed.
    pub(crate) fn try_new() -> Option<Self> {
        initialize_async();
        let context = context_slot().lock().unwrap_or_else(|e| e.into_inner()).clone()?;
        Some(Self::new(context))
    }

    fn ensure_buffers(&mut self, bytes: u64, dab_bytes: u64) {
        if self.capacity_bytes < bytes {
            let capacity = bytes.max(4).next_power_of_two();
            let device = &self.context.device;
            self.alpha_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku GPU stroke alpha"), size: capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            self.base_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku GPU source pixels"), size: capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.painted_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku GPU painted pixels"), size: capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
            // One staging allocation holds alpha and the composited pixels.
            self.readback_buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku GPU brush readback"), size: capacity * 2,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
            self.capacity_bytes = capacity;
        }
        let needs_dabs = self.dabs_buffer.as_ref().map_or(true, |buffer| buffer.size() < dab_bytes);
        if needs_dabs {
            let capacity = dab_bytes.max(32).next_power_of_two();
            self.dabs_buffer = Some(self.context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku GPU dab list"), size: capacity,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
    }

    /// Upload or refresh the cached brush-mask texture. R8 stores a compact supersampled mask.
    fn set_mask(&mut self, dim: i32, roundness: f64, hardness: f64, samples: &[u8]) -> bool {
        let key = MaskKey { dim, roundness: roundness.to_bits(), hardness: hardness.to_bits() };
        if self.mask_key.as_ref().is_some_and(|old| {
            old.dim == key.dim && old.roundness == key.roundness && old.hardness == key.hardness
        }) {
            return true;
        }
        let dim = dim.max(1) as u32;
        if samples.len() != (dim as usize).saturating_mul(dim as usize) {
            return false;
        }
        let texture = self.context.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("inku brush alpha mask"),
            size: wgpu::Extent3d { width: dim, height: dim, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        self.context.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            samples,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(dim), rows_per_image: Some(dim) },
            wgpu::Extent3d { width: dim, height: dim, depth_or_array_layers: 1 },
        );
        self.mask_view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.mask_texture = texture;
        self.mask_key = Some(key);
        true
    }

    /// Apply a whole pointer-movement segment. `alpha` is widened u16 stroke accumulation state;
    /// on success it contains the resulting u16 values widened back to u32. The destination pixels
    /// are read and all 20 brush blend modes are composited in WGSL into reusable `painted` scratch.
    pub(crate) fn apply_dabs(
        &mut self,
        alpha: &mut [u32],
        base: &[u32],
        bounds: IRect,
        dabs: &[GpuDab],
        style: &Style,
        flow_lut: &[f32],
        mask: Option<(i32, &[u8])>,
        painted: &mut Vec<u32>,
    ) -> Result<(), ()> {
        let width = (bounds.x1 - bounds.x0).max(0) as usize;
        let height = (bounds.y1 - bounds.y0).max(0) as usize;
        let len = width.checked_mul(height).ok_or(())?;
        if len == 0 || len != alpha.len() || len > MAX_GPU_PIXELS || dabs.is_empty() || dabs.len() > MAX_GPU_DABS {
            return Err(());
        }
        let max_groups = self.context.device.limits().max_compute_workgroups_per_dimension;
        if (width as u32).div_ceil(WORKGROUP) > max_groups
            || (height as u32).div_ceil(WORKGROUP) > max_groups
        {
            return Err(());
        }

        if let Some((dim, samples)) = mask {
            if !self.set_mask(dim, style.roundness, style.hardness, samples) {
                return Err(());
            }
        }

        if base.len() != len {
            return Err(());
        }
        let paint_pixel = style.pixel.to_ne_bytes();
        let erase = paint_pixel[3] == 0;
        let bytes = (len * std::mem::size_of::<u32>()) as u64;
        let dab_bytes = (dabs.len() * std::mem::size_of::<GpuDab>()) as u64;
        self.ensure_buffers(bytes, dab_bytes);
        let alpha_buffer = self.alpha_buffer.as_ref().ok_or(())?;
        let base_buffer = self.base_buffer.as_ref().ok_or(())?;
        let painted_buffer = self.painted_buffer.as_ref().ok_or(())?;
        let dabs_buffer = self.dabs_buffer.as_ref().ok_or(())?;
        let readback_buffer = self.readback_buffer.as_ref().ok_or(())?;
        self.context.queue.write_buffer(alpha_buffer, 0, bytemuck::cast_slice(alpha));
        self.context.queue.write_buffer(base_buffer, 0, bytemuck::cast_slice(base));
        self.context.queue.write_buffer(dabs_buffer, 0, bytemuck::cast_slice(dabs));
        if flow_lut.len() == FLOW_LUT_SIZE {
            self.context.queue.write_buffer(&self.flow_buffer, 0, bytemuck::cast_slice(flow_lut));
        } else {
            let zeros = [0.0f32; FLOW_LUT_SIZE];
            self.context.queue.write_buffer(&self.flow_buffer, 0, bytemuck::cast_slice(&zeros));
        }

        let opacity = style.alpha as f32 / 255.0;
        let params = Params {
            rect: [width as u32, height as u32, bounds.x0 as u32, bounds.y0 as u32],
            ink: [paint_pixel[0] as f32, paint_pixel[1] as f32, paint_pixel[2] as f32, opacity],
            shape: [style.roundness as f32, style.hardness as f32, style.flow.clamp(0.01, 1.0) as f32, style.texture.clamp(0.0, 1.0) as f32],
            flags: [
                mask.map_or(0, |(dim, _)| dim as u32),
                1,
                if style.direct { 1 } else { 0 },
                if erase { 1 } else { 0 },
            ],
            batch: [dabs.len() as u32, style.paint_mode.index() as u32, 0, 0],
        };
        self.context.queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&params));
        let bind_group = self.context.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("inku brush segment bindings"),
            layout: &self.context.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: alpha_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: base_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: painted_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.params_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&self.mask_view) },
                wgpu::BindGroupEntry { binding: 5, resource: self.flow_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: dabs_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&self.context.grain_view) },
            ],
        });

        let mut encoder = self.context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("inku brush segment command encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inku batched brush raster and composite"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.context.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((width as u32).div_ceil(WORKGROUP), (height as u32).div_ceil(WORKGROUP), 1);
        }
        encoder.copy_buffer_to_buffer(alpha_buffer, 0, readback_buffer, 0, bytes);
        encoder.copy_buffer_to_buffer(painted_buffer, 0, readback_buffer, bytes, bytes);
        let mapped_bytes = bytes.checked_mul(2).ok_or(())?;
        self.context.queue.submit([encoder.finish()]);

        // Read back once per input segment, never once per dab. Brush coverage, stroke flow,
        // paper grain, all 20 blend modes, and final premultiplied packing are GPU-computed; the
        // readback is only the compatibility bridge to the CPU-authoritative document tiles.
        let slice = readback_buffer.slice(..mapped_bytes);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| { let _ = tx.send(result); });
        self.context.instance.poll_all(true);
        rx.recv().map_err(|_| ())?.map_err(|_| ())?;
        let view = slice.get_mapped_range().map_err(|_| ())?;
        let words: &[u32] = bytemuck::cast_slice(&view);
        alpha.copy_from_slice(&words[..len]);
        painted.clear();
        painted.extend_from_slice(&words[len..len * 2]);
        drop(view);
        readback_buffer.unmap();
        Ok(())
    }
}
