//! The wet engine (`Smudge`): the Blend tool's, and the pen's with wet ink.
//!
//!   * The Blend tool and a wet pen are the same engine: the Blend tool's brush starts with
//!     nothing but what it picks up (`charge` 0) and loads no colour (`colour` 0); a wet pen is
//!     charged with the current colour when it touches down, keeps loading it as it moves, and
//!     can run dry after `run_out` brush-widths. All of that is decided here, per stamp, for the
//!     CPU and the GPU engine alike.
//!   * The brush carries paint, like a finger in wet paint: a small float picture of what is on
//!     it (`carry`, in brush space, at a resolution that drops as the brush grows). Two things
//!     happen to that paint at every stamp:
//!       - it *slides back along the brush* as the brush moves, so what was picked up at the
//!         front flows through the brush and is left behind at the back. The paint that is laid
//!         down is therefore always what the brush picked up recently along its path, never a
//!         frozen copy of what was under it at pointer-down. (`length` makes it slide slower, so
//!         it is dragged further);
//!       - it *exchanges paint with the canvas* under it. `pickup` sets the exchange rate per
//!         brush-width of travel, independently of `length` and stamp spacing. Feather cells get
//!         a small response boost without bypassing the pickup control, avoiding abrupt colour
//!         resets at the edge.
//!     The paint is then laid down through the soft brush edge. Because the carried paint is
//!     smooth and moves, two crossing strokes blend into each other instead of leaving seams.
//!   * Mix carries one colour instead (a palette knife), picked mostly from the canvas ahead of the
//!     brush; Soften blurs what is under it.
//!   * Pickup rate and brush length are independent: pickup controls how quickly fresh canvas
//!     colour enters the carried paint, while length controls how far that paint travels through
//!     the brush before it slides out. Pickup is expressed per brush-width of travel, so changing
//!     spacing does not change the total amount of colour exchanged.
//!   * It mixes in a chosen colour space (`brush::mix::MixSpace`). The canvas only holds whole 8-bit
//!     levels, so each pixel it writes remembers how far the exact value was from the byte
//!     (`Leftovers`) and starts the next stamp from the exact value. A weak smudge therefore
//!     builds up smoothly instead of rounding away to nothing, with no random noise at all; and
//!     each stroke rounds at its own threshold (`blend::threshold`), so strokes add up too.
//!   * With a ready GPU and a brush of at least `MIN_GPU_BRUSH_SIZE` px the whole engine runs on the
//!     device instead (`gpu_wet.rs`): the touched tiles and the carried paint stay resident for
//!     the stroke, every stamp of a pointer event is one compute pass, and only the changed rows
//!     come back. This file still decides everything that depends on geometry alone (stamp
//!     positions, pickup shares, slide) and keeps the CPU engine as reference and fallback.
//!   * Everything scales with the brush: pickup and Mix exchange are rates per brush-width of
//!     travel, the slide is relative to the brush, Soften's blur radius is a fraction of the brush,
//!     and the GPU engine carries a fine (up to 384 cells) grid and takes brushes up to
//!     `SMUDGE_MAX_GPU` px, so a big blend brush looks like a small one scaled up.
//!   * Stamps are batched over a bounded region. Large brushes get a larger batch budget, so
//!     overlapping stamps share one canvas read/convert and one byte write instead of repeatedly
//!     loading and flushing nearly the same megapixel footprint.


use bytemuck::Zeroable;

use super::gpu_wet::{
    GpuStamp, Job, SmudgeGpu, CARRY_HALF, FLAG_INIT, FLAG_ROTATE, FLAG_TURNED, OP_LAY, OP_MIX, OP_RESAMPLE, OP_SMEAR_UPDATE, OP_SOFTEN,
};
use super::mix::MixSpace;
use super::source::{self, PickupSource};
use super::preset::BrushDirection;
use super::texture::grain_factor;
use std::sync::Arc;
use crate::blend::threshold;
use super::dynamics::Sample;
use super::engine::{gpu_allowed, gpu_forced, Engine, MAX_STAMPS_PER_SEGMENT};
use super::tip::*;
use crate::compute::par_chunks;
use crate::{
    doc::{Doc, TILE},
    raster::IRect,
    brush::preset::SmudgeKind,
    brush::program::BrushProgram,
};

// ---- the Blend tool ---------------------------------------------------------------------------

/// The GPU engine reads back the union of a group of stamps; groups stay under this many pixels
/// (or a couple of brush areas, for brushes so big that one stamp is already over it).
const GPU_GROUP_AREA: i64 = 4_000_000;

/// Should a Blend stroke with a brush of `size` px run on the GPU? Set `INKU_BLEND_CPU=1` to force
/// the CPU engine (for comparing, or for debugging a driver).
fn gpu_blend_wanted(size: i32) -> bool {
    if gpu_forced() {
        return gpu_allowed();
    }
    if !gpu_allowed() {
        return false;
    }
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var_os("INKU_BLEND_CPU").is_some_and(|v| v != "0"));
    !off && size >= crate::brush::gpu_ink::min_gpu_brush_size() && crate::gpu::is_ready()
}

fn kind_code(kind: SmudgeKind) -> u32 {
    match kind {
        SmudgeKind::Smear => 0,
        SmudgeKind::Mix => 1,
        SmudgeKind::Soften => 2,
    }
}

fn space_code(space: MixSpace) -> u32 {
    match space {
        MixSpace::Standard => 0,
        MixSpace::Light => 1,
        MixSpace::Paint => 2,
    }
}

/// Biggest blend brush (px) on the CPU engine. Its working region is a few floats per pixel
/// (16 MB per megapixel), so this stays bounded.
const SMUDGE_MAX_CPU: i32 = 1024;
/// Biggest blend brush (px) on the GPU engine: everything stays resident on the device, so the
/// blend tool scales with the brush like the other tools do.
pub(super) const SMUDGE_MAX_GPU: i32 = 4096;

/// Rows below this many pixels are processed on one thread: waking the pool would cost more.
const PARALLEL_MIN_AREA: usize = 24 * 1024;

/// The carried paint is kept on a grid of at most about this many cells across, however big the
/// brush: small brushes keep every pixel, big ones carry a coarser picture, fine enough that they
/// keep their detail when smearing (like Krita's full-resolution smudge) instead of turning into
/// a blurry, blocky copy. The same on the CPU and the GPU, so they carry the same paint.
const GRID_TARGET: i32 = 384;
const _: () = assert!((GRID_TARGET + 2) as u32 <= crate::brush::gpu_wet::MAX_G);

/// The stamps of one pointer movement are laid down together on one float working region (read
/// from the canvas once, rounded and written back once). A batch ends before its region would
/// cover more than this many pixels, or hold more than `BATCH_MAX_STAMPS` stamps.
const BATCH_MIN_AREA: i64 = 400_000;
const BATCH_MAX_AREA: i64 = 2_000_000;
const BATCH_MAX_STAMPS: usize = 48;

/// Canvas pixels per cell of the carried paint.
fn cell_for(size: i32, target: i32) -> i32 {
    ((size + target - 1) / target).max(1)
}

/// Soften's Gaussian for a brush of `size` px whose blur is `blur` brush sizes: its sigma (px)
/// and how many pixels its taps reach either side (3 sigma). Proportional to the brush, so a big
/// soften brush blurs as much (relative to its size) as a small one.
fn soften_kernel(size: i32, blur: f64) -> (f32, usize) {
    let sigma = (size as f64 * blur).clamp(SOFTEN_SIGMA_MIN, SOFTEN_SIGMA_MAX) as f32;
    (sigma, (sigma * 3.0).ceil() as usize)
}
const SOFTEN_SIGMA_MIN: f64 = 0.8;
const SOFTEN_SIGMA_MAX: f64 = 24.0;

/// The Gaussian's weight `k` px from the centre (not normalised; the GPU computes the same).
#[inline]
fn gauss(k: f32, sigma: f32) -> f32 {
    (-(k * k) / (2.0 * sigma * sigma)).exp()
}

/// Cells across the carried paint (one spare so a brush between cells is still covered).
fn grid_dim(size: i32, cell: i32) -> usize {
    (size as usize).div_ceil(cell as usize) + 1
}

/// The top-left corner of the carried grid of a brush centred on (x, y), snapped to whole cells
/// of the canvas. The paint on the brush moves with it in whole cells (whole pixels for every
/// brush up to the grid target): what is dragged is moved, never resampled, so it stays as sharp
/// as it was however long the stroke. (Resampling the carried picture at fractional offsets every
/// stamp blurred it a little more each time: the muddy smear of the old engine.) The brush's own
/// outline still sits at the exact sub-pixel position.
fn grid_origin(x: f64, y: f64, g: usize, cell: i32) -> (f64, f64) {
    let c = cell as f64;
    let half = g as f64 * c * 0.5;
    (((x - half) / c).round() * c, ((y - half) / c).round() * c)
}

/// Canvas position of the centre of carried cell (`i`, `j`), for a grid of `g` cells of `cell` px
/// whose (snapped) corner is `org`, turned by `turn` = (sin, cos) about its centre. Unturned, the
/// plain sum (bit for bit what it always was). The GPU's `cell_centre`.
#[inline]
fn cell_at(org: (f64, f64), g: usize, cell: f64, i: usize, j: usize, turn: (f64, f64)) -> (f64, f64) {
    let (lx, ly) = ((i as f64 + 0.5) * cell, (j as f64 + 0.5) * cell);
    if turn == (0.0, 1.0) {
        return (org.0 + lx, org.1 + ly);
    }
    let h = g as f64 * cell * 0.5;
    let (dx, dy) = (lx - h, ly - h);
    let (s, c) = turn;
    (org.0 + h + dx * c - dy * s, org.1 + h + dx * s + dy * c)
}

/// How far the carried paint moves towards fresh paint (Smear: what is under the brush where it
/// has just been; Mix: the colour ahead of it) over `travel` brush-widths. `pickup` is the rate per
/// brush-width and `length` makes the paint last longer. Full pickup and no length replace the
/// paint at every stamp: a finger tip pushing the picture along. Exponential in the travel, so
/// it depends neither on stamp spacing nor on how often the pointer is sampled.
#[inline]
fn carry_share(pickup: f64, length: f64, travel: f64) -> f32 {
    let rate = pickup.clamp(0.0, 1.0) * (1.0 - 0.9 * length.clamp(0.0, 1.0));
    (1.0 - (1.0 - rate).powf(travel.max(0.0))) as f32
}

/// How much of the brush colour is loaded into the carried paint over `travel` brush-widths.
#[inline]
fn colour_share(colour: f64, travel: f64) -> f32 {
    (1.0 - (1.0 - colour.clamp(0.0, 1.0)).powf(travel.max(0.0))) as f32
}

/// Longest stamp step (px) of a Smear brush of `size` px (see `add_blend`).
pub(super) fn smear_step(size: i32) -> f64 {
    (size as f64 * 0.035).max(1.0)
}

/// Bilinear sample of a `w` x `h` picture; `u`, `v` are cell indices (cell i has its centre at
/// i), clamped to the picture.
fn sample_img(img: &[[f32; 4]], w: usize, h: usize, u: f64, v: f64) -> [f32; 4] {
    let u = u.clamp(0.0, (w - 1) as f64);
    let v = v.clamp(0.0, (h - 1) as f64);
    let (x0, y0) = (u as usize, v as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = ((u - x0 as f64) as f32, (v - y0 as f64) as f32);
    let (a, b, c, d) = (img[y0 * w + x0], img[y0 * w + x1], img[y1 * w + x0], img[y1 * w + x1]);
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bottom = c[k] + (d[k] - c[k]) * tx;
        out[k] = top + (bottom - top) * ty;
    }
    out
}

/// How many taps across a cell of `cell` px averages when it reads the canvas (the GPU's
/// `clamp(cell, 1, 3)`).
fn cell_taps(cell: i32) -> usize {
    cell.clamp(1, 3) as usize
}

/// The working picture under one grid cell: the mean of `n` x `n` bilinear taps spread over the
/// cell (a cheap box filter, so a coarse grid is not aliased). `(cx, cy)` is the cell's centre in
/// canvas pixels, `rg` the region `work` holds (`rw` x `rh`); taps beyond it clamp to its edge.
fn tap_avg(work: &[[f32; 4]], rw: usize, rh: usize, rg: IRect, cx: f64, cy: f64, cell: f64, n: usize) -> [f32; 4] {
    let (ox, oy) = (rg.x0 as f64 + 0.5, rg.y0 as f64 + 0.5);
    let nf = n as f64;
    let mut sum = [0.0f32; 4];
    for b in 0..n {
        let v = cy + ((b as f64 + 0.5) / nf - 0.5) * cell - oy;
        for a in 0..n {
            let u = cx + ((a as f64 + 0.5) / nf - 0.5) * cell - ox;
            let s = sample_img(work, rw, rh, u, v);
            for k in 0..4 {
                sum[k] += s[k];
            }
        }
    }
    let inv = 1.0 / (n * n) as f32;
    for k in 0..4 {
        sum[k] *= inv;
    }
    sum
}

/// Gaussian blur of a `w` x `h` picture along its rows (`horizontal`) or columns, `r` taps either
/// side, clamped at the edges; the GPU's `soften_h` / `soften_v`.
fn gauss_pass(src: &[[f32; 4]], w: usize, h: usize, sigma: f32, r: usize, horizontal: bool, dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let taps = gauss_taps(sigma, r);
    // Both directions run through memory in order (no per-tap clamping): rows are padded with
    // their edge pixels, columns are summed a whole row at a time. Bands of rows run in parallel.
    crate::compute::par_chunks(dst, blur_band(w), |band, out| {
        let y0 = band * blur_band(w) / w;
        let mut padded = if horizontal { vec![[0.0f32; 4]; w + 2 * r] } else { Vec::new() };
        for (dy, out) in out.chunks_mut(w).enumerate() {
            let y = y0 + dy;
            if horizontal {
                let row = &src[y * w..(y + 1) * w];
                padded[..r].fill(row[0]);
                padded[r..r + w].copy_from_slice(row);
                padded[r + w..].fill(row[w - 1]);
                for (x, o) in out.iter_mut().enumerate() {
                    let mut sum = [0.0f32; 4];
                    for (p, wk) in padded[x..x + 2 * r + 1].iter().zip(&taps) {
                        for c in 0..4 {
                            sum[c] += p[c] * wk;
                        }
                    }
                    *o = sum;
                }
            } else {
                for (i, wk) in taps.iter().enumerate() {
                    let sy = (y as isize + i as isize - r as isize).clamp(0, h as isize - 1) as usize;
                    for (o, p) in out.iter_mut().zip(&src[sy * w..(sy + 1) * w]) {
                        for c in 0..4 {
                            o[c] += p[c] * wk;
                        }
                    }
                }
            }
        }
    });
}

/// Beyond this many taps either side the CPU blurs recursively (`gauss_iir_pass`): the same
/// Gaussian at a cost that does not grow with its width. (The GPU always takes the taps.)
const IIR_MIN_TAPS: usize = 24;

/// `gauss_pass` as a recursive filter (Young & van Vliet, 1995: three poles, forward then
/// backward), edges clamped: a constant cost per pixel whatever the sigma, within 3 levels of the
/// taps right beside a hard edge (its known error at a step) and far closer elsewhere. Rows run in parallel; the vertical pass walks down all columns at once.
fn gauss_iir_pass(src: &[[f32; 4]], w: usize, h: usize, sigma: f32, horizontal: bool, dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let s = sigma as f64;
    let q = if s >= 2.5 { 0.98711 * s - 0.96330 } else { 3.97156 - 4.14554 * (1.0 - 0.26891 * s).sqrt() };
    let (q2, q3) = (q * q, q * q * q);
    let b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3;
    let b = [(2.44413 * q + 2.85619 * q2 + 1.26661 * q3) / b0, -(1.4281 * q2 + 1.26661 * q3) / b0, 0.422205 * q3 / b0];
    let big_b = (1.0 - (b[0] + b[1] + b[2])) as f32;
    let b = b.map(|v| v as f32);
    // One line of `n` pixels (`at(i)` its i-th) filtered into `out`.
    let line = |n: usize, at: &dyn Fn(usize) -> [f32; 4], out: &mut dyn FnMut(usize, [f32; 4])| {
        let mut fwd = vec![[0.0f32; 4]; n];
        let first = at(0);
        let (mut w1, mut w2, mut w3) = (first, first, first);
        for i in 0..n {
            let x = at(i);
            let mut v = [0.0f32; 4];
            for k in 0..4 {
                v[k] = big_b * x[k] + b[0] * w1[k] + b[1] * w2[k] + b[2] * w3[k];
            }
            (w3, w2, w1) = (w2, w1, v);
            fwd[i] = v;
        }
        let last = fwd[n - 1];
        let (mut y1, mut y2, mut y3) = (last, last, last);
        for i in (0..n).rev() {
            let mut v = [0.0f32; 4];
            for k in 0..4 {
                v[k] = big_b * fwd[i][k] + b[0] * y1[k] + b[1] * y2[k] + b[2] * y3[k];
            }
            (y3, y2, y1) = (y2, y1, v);
            out(i, v);
        }
    };
    if horizontal {
        par_chunks(dst, w, |y, row| line(w, &|i| src[y * w + i], &mut |i, v| row[i] = v));
    } else {
        // Columns in bands of 64, each walked down and back up.
        let bands: Vec<usize> = (0..w).step_by(64).collect();
        let done = crate::compute::par_map(&bands, |&x0| {
            let x1 = (x0 + 64).min(w);
            let mut out = vec![[0.0f32; 4]; (x1 - x0) * h];
            for x in x0..x1 {
                line(h, &|i| src[i * w + x], &mut |i, v| out[(x - x0) * h + i] = v);
            }
            (x0, x1, out)
        });
        for (x0, x1, out) in done {
            for x in x0..x1 {
                for y in 0..h {
                    dst[y * w + x] = out[(x - x0) * h + y];
                }
            }
        }
    }
}

/// The soften Gaussian's `2r + 1` taps, normalised (the GPU normalises the same sum at the end).
fn gauss_taps(sigma: f32, r: usize) -> Vec<f32> {
    let inv = 1.0 / gauss_total(sigma, r);
    (0..=2 * r).map(|i| gauss(i.abs_diff(r) as f32, sigma) * inv).collect()
}

/// The sum of the soften Gaussian's `2r + 1` weights.
fn gauss_total(sigma: f32, r: usize) -> f32 {
    gauss(0.0, sigma) + 2.0 * (1..=r).map(|k| gauss(k as f32, sigma)).sum::<f32>()
}

/// Pixels per parallel band of a blur pass: whole rows, about 16k pixels.
fn blur_band(w: usize) -> usize {
    w * (16_384 / w.max(1)).max(1)
}

/// Bilinear sample of a `w` x `h` picture at (x, y) (pixel centres at whole numbers), clamped to it.
#[inline]
fn bilinear(src: &[[f32; 4]], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let mut v = [0.0f32; 4];
    for c in 0..4 {
        let top = src[y0 * w + x0][c] + (src[y0 * w + x1][c] - src[y0 * w + x0][c]) * tx;
        let bottom = src[y1 * w + x0][c] + (src[y1 * w + x1][c] - src[y1 * w + x0][c]) * tx;
        v[c] = top + (bottom - top) * ty;
    }
    v
}

/// Gaussian blur along the direction `dir` only (a unit vector: the way the brush moves): the
/// directional smear of `motion_blur`; the GPU's `soften_h` in motion mode.
fn motion_pass(src: &[[f32; 4]], w: usize, h: usize, sigma: f32, r: usize, dir: (f32, f32), dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let taps = gauss_taps(sigma, r);
    let ri = r as isize;
    crate::compute::par_chunks(dst, blur_band(w), |band, out| {
        let y0 = band * blur_band(w) / w;
        for (i, o) in out.iter_mut().enumerate() {
            let (x, y) = (i % w, y0 + i / w);
            let mut sum = [0.0f32; 4];
            for (k, wk) in (-ri..=ri).zip(&taps) {
                let p = bilinear(src, w, h, x as f32 + dir.0 * k as f32, y as f32 + dir.1 * k as f32);
                for c in 0..4 {
                    sum[c] += p[c] * wk;
                }
            }
            *o = sum;
        }
    });
}

/// What the Blend tool remembers about a pixel it wrote: the byte pixel it stored, and how far
/// the exact value it meant to store was from it (in 1/16384 of a level, per channel: the GPU
/// engine's precision, so even the faintest smudge keeps building up on both).
#[derive(Clone, Copy, Default)]
struct Left {
    px: u32,
    err: [i16; 4],
}

/// Scale of `Left::err`: 16384 is a whole level (the GPU's `ERR_SCALE`).
const ERR_SCALE: f32 = 16384.0;
/// The most `Left::err` holds (the GPU's clamp).
const ERR_MAX: f32 = 32767.0;

/// `Left` for every pixel a blend stroke has written, in tiles allocated where it goes.
/// Rounding the result of every stamp to bytes would lose (or randomise) every change smaller
/// than one level, and a smudge is made of exactly such changes. Instead the error is kept and
/// added back when the pixel is next read, so the stroke works on the exact values and the bytes
/// are only ever the rounded view of them. The error only counts while the canvas still holds
/// the byte it belongs to (an undo, a selection that stopped a write, ... all reset it).
struct Leftovers {
    tw: i32,
    tiles: Vec<Option<Box<[Left]>>>,
}

impl Leftovers {
    fn new(w: i32, h: i32) -> Self {
        let tw = (w + TILE - 1) / TILE;
        let th = (h + TILE - 1) / TILE;
        Leftovers { tw, tiles: (0..(tw.max(0) * th.max(0))).map(|_| None).collect() }
    }

    fn tile(&self, tx: i32, ty: i32) -> Option<&[Left]> {
        self.tiles.get((ty * self.tw + tx) as usize).and_then(|t| t.as_deref())
    }

    fn tile_mut(&mut self, tx: i32, ty: i32) -> &mut [Left] {
        self.tiles[(ty * self.tw + tx) as usize]
            .get_or_insert_with(|| vec![Left::default(); (TILE * TILE) as usize].into_boxed_slice())
    }
}

/// The exact premultiplied value (0..=255 floats) behind the byte pixel `p`, given what was left
/// over when it was written.
#[inline]
fn exact_pixel(p: u32, left: Left) -> [f32; 4] {
    let [r, g, b, a] = p.to_ne_bytes();
    let mut v = [r as f32, g as f32, b as f32, a as f32];
    if left.px == p {
        for k in 0..4 {
            v[k] += left.err[k] as f32 * (1.0 / ERR_SCALE);
        }
    }
    v
}

/// Round an exact premultiplied value to a byte pixel at threshold `t` (`blend::pack_at`) and
/// report what the rounding left over. Colour is never above alpha.
#[inline]
fn quantize(v: [f32; 4], t: f32) -> Left {
    let a = (v[3] + t).floor().clamp(0.0, 255.0);
    let mut px = [0u8; 4];
    let mut err = [0i16; 4];
    for k in 0..3 {
        let c = (v[k] + t).floor().clamp(0.0, a);
        px[k] = c as u8;
        err[k] = ((v[k] - c) * ERR_SCALE).round().clamp(-ERR_MAX, ERR_MAX) as i16;
    }
    px[3] = a as u8;
    err[3] = ((v[3] - a) * ERR_SCALE).round().clamp(-ERR_MAX, ERR_MAX) as i16;
    Left { px: u32::from_ne_bytes(px), err }
}

/// `1 - (1 - x)^e`: the share of the way to the carried colour that one stamp of spacing `e` (in
/// brush sizes) goes where the brush covers a pixel with `x`. Computed exactly, like the GPU does:
/// the curve is vertical at x = 1, so any evenly spaced table badly overshoots near full coverage.
/// `x` is scaled by `DEPOSIT_MAX` first: at exactly 1 the share would jump to a full replacement
/// while 0.99 gives about a third, which left a hard-edged disc inside soft brushes (and made the
/// result hinge on float rounding at its rim).
#[inline]
fn deposit(x: f32, e: f32) -> f32 {
    let rem = 1.0 - x.clamp(0.0, 1.0) * DEPOSIT_MAX;
    1.0 - rem.powf(e)
}

/// The most of the way to the carried colour the brush goes per brush-width of travel (must
/// match `DEPOSIT_MAX` in the GPU shader).
const DEPOSIT_MAX: f32 = 0.985;

/// Partial-coverage cells get a little extra exchange so colour flows through the feather.
/// Untouched cells do not sample at all: that avoids contaminating the carried paint with colour
/// from outside the brush footprint. The user's pickup rate still caps the amount.
#[inline]
fn grid_pickup_share(coverage: f32, pickup: f32) -> f32 {
    let m = coverage.clamp(0.0, 1.0);
    let feather_boost = m.sqrt() * (1.0 - m);
    pickup.clamp(0.0, 1.0) * (m + 0.35 * feather_boost)
}

/// How far the brush travels between canvas samples. Small brushes keep the smooth per-stamp
/// sampling; large brushes with a long carry interval can skip redundant reads. The accumulated
/// travel is converted back into one equivalent pickup share, so spacing does not change the rate.
#[inline]
fn pickup_interval(size: i32, length: f64, spacing: f64) -> f64 {
    let spacing = spacing.max(0.01);
    let size_factor = ((size.max(1) as f64) / 256.0).sqrt().clamp(1.0, 2.0);
    let stride = 1.0 + (size_factor - 1.0) * (1.0 + length.clamp(0.0, 1.0));
    (spacing * stride).min(spacing.max(0.32))
}


/// Coverage of a round brush at an offset (`dx`, `dy`) from its centre: exact at any subpixel
/// position (the same maths as the circle case of `coverage`, but cheap enough to evaluate inside
/// the parallel laying loop).
#[inline]
fn circle_cov(dx: f64, dy: f64, half: f64, hard: bool, soft: f64, inv_half: f64) -> f32 {
    let dist = (dx * dx + dy * dy).sqrt();
    if hard {
        (half - dist + 0.5).clamp(0.0, 1.0) as f32
    } else {
        soft_edge((1.0 - dist * inv_half) * soft) as f32
    }
}

/// The blend brush's hand (see the module notes).
pub(super) struct Smudge {
    kind: SmudgeKind,
    space: MixSpace,
    size: i32,
    /// Canvas pixels per cell of the carried paint, and cells across it.
    cell: i32,
    g: usize,
    /// What the brush carries, premultiplied in the mixing space: `g * g` cells for Smear (the
    /// paint on the finger, in brush space), one colour for Mix, nothing for Soften.
    carry: Vec<[f32; 4]>,
    /// The carried paint is stale (the kind or the mixing space changed): pick up again.
    needs_pickup: bool,
    /// Brush-widths travelled since the last canvas colour sample. Large, long smears can sample
    /// less often while applying the accumulated exchange in one smooth update.
    pickup_travel: f64,
    /// Soften: the blur's sigma in brush sizes, and whether it blurs only along the stroke.
    blur: f64,
    motion: bool,
    /// Brush-widths travelled since the stroke began (how much of its colour a brush that runs
    /// out has used up).
    travelled: f64,
    canvas: (i32, i32),
    /// Where the last pointer sample was, and how far along the path the next stamp goes.
    pos: (f64, f64),
    remain: f64,
    /// Where the last stamp was: Smear takes fresh paint from there.
    last: (f64, f64),
    /// The rounding error of every pixel written so far (see `Leftovers`).
    left: Leftovers,
    mask: Option<Mask>,
    /// Coverage of the brush at the centre of every grid cell (the grid never moves relative to
    /// the brush), and what it was made for.
    cell_mask: Vec<f32>,
    cell_key: (i32, i32, [u64; 4], u32),
    /// Which way the footprint points (`footprint_turns`), and the angle of the current stamp.
    turning: Turning,
    angle: f64,
    /// The angle the carried grid is turned by (Smear following the stroke: the paint turns with
    /// the brush; otherwise 0, the grid square to the canvas), and at the previous stamp.
    carry_angle: f64,
    prev_carry_angle: f64,
    /// A GPU job that has to run just before the stamp being planned (turning the carried grid).
    pre_job: Option<Job>,
    /// Stamps are being planned for the GPU engine (taken out of `gpu` meanwhile).
    planning_gpu: bool,
    // Scratch, reused so a pointer movement allocates (almost) nothing.
    pts: Vec<(f64, f64)>,
    cov: Vec<f32>,
    rows: Vec<u32>,
    work: Vec<[f32; 4]>,
    /// Picking up from the layers around the one painted (`PickFrom::Below` / `All`): them,
    /// flattened, and for the working region the flattened pictures below and above (in the
    /// mixing space) and `seen`, what the brush sees: `source::seen` of the three. Every pick-up
    /// reads `seen` then; paint is laid on `work` alone.
    source: Option<Arc<PickupSource>>,
    below: Vec<[f32; 4]>,
    above: Vec<[f32; 4]>,
    seen: Vec<[f32; 4]>,
    src_rows: (Vec<u32>, Vec<u32>),
    tmp: Vec<[f32; 4]>,
    tmp2: Vec<[f32; 4]>,
    blurred: Vec<[f32; 4]>,
    /// What each written pixel left over, row by row (copied into `left` after the rounding).
    lefts: Vec<Left>,
    /// The stroke's number, which moves where it rounds (`blend::threshold`).
    seed: u32,
    out: Vec<u32>,
    /// The resident GPU engine (None = this stroke runs on the CPU).
    gpu: Option<SmudgeGpu>,
    /// Where the stroke began, until the GPU has picked the paint up there.
    gpu_init: Option<(f64, f64)>,
    /// Which half of the GPU's double-buffered carried grid is current (0 or 1).
    gpu_half: u32,
    /// Pressure resized the brush: the (cell, cells across) the carried grid still has on the GPU.
    gpu_resample: Option<(i32, usize)>,
    /// Scratch for the jobs of one pointer event.
    jobs: Vec<Job>,
}

/// Write the GPU Blend results of one gathered rectangle into the document: per row, the span
/// `[~min_x, max_x + 1]` (canvas x; 0 = nothing changed) of the row-major pixels `px`.
fn write_spans(doc: &mut Doc, rect: &IRect, px: &[u32], spans: &[u32]) {
    let bw = (rect.x1 - rect.x0) as usize;
    for ry in 0..(rect.y1 - rect.y0) as usize {
        let (lo, hi) = (spans[ry * 2], spans[ry * 2 + 1]);
        if lo == 0 || hi == 0 {
            continue;
        }
        let (xa, xb) = ((u32::MAX - lo) as i32, hi as i32);
        if xb <= xa || xa < rect.x0 || xb > rect.x1 {
            continue;
        }
        let from = ry * bw + (xa - rect.x0) as usize;
        doc.write_row(rect.y0 + ry as i32, xa, &px[from..from + (xb - xa) as usize]);
    }
}

impl Smudge {
    /// Pick up the picture under a brush centred on (x, y). Nothing is painted.
    pub(super) fn new(doc: &Doc, x: f64, y: f64, size: i32, st: &BrushProgram, source: Option<Arc<PickupSource>>) -> Smudge {
        let gpu = if gpu_blend_wanted(size) { SmudgeGpu::try_new(doc, source.clone(), st.shape) } else { None };
        let size = if gpu.is_some() { size.min(SMUDGE_MAX_GPU) } else { size.min(SMUDGE_MAX_CPU) };
        let cell = cell_for(size, GRID_TARGET);
        let mut s = Smudge {
            kind: st.smudge,
            space: st.mix_space,
            size,
            cell,
            g: grid_dim(size, cell),
            carry: Vec::new(),
            needs_pickup: false,
            pickup_travel: 0.0,
            travelled: 0.0,
            blur: st.blur,
            motion: st.motion_blur,
            canvas: (doc.width(), doc.height()),
            pos: (x, y),
            remain: (size as f64 * st.spacing).max(1.0),
            last: (x, y),
            left: Leftovers::new(doc.width(), doc.height()),
            mask: None,
            cell_mask: Vec::new(),
            cell_key: (0, 0, [0; 4], 0),
            turning: Turning::new(),
            angle: 0.0,
            carry_angle: 0.0,
            prev_carry_angle: 0.0,
            pre_job: None,
            planning_gpu: false,
            pts: Vec::new(),
            cov: Vec::new(),
            rows: Vec::new(),
            work: Vec::new(),
            source,
            below: Vec::new(),
            above: Vec::new(),
            seen: Vec::new(),
            src_rows: (Vec::new(), Vec::new()),
            tmp: Vec::new(),
            tmp2: Vec::new(),
            blurred: Vec::new(),
            lefts: Vec::new(),
            seed: doc.stroke_seed(),
            out: Vec::new(),
            gpu,
            gpu_init: None,
            gpu_half: 0,
            gpu_resample: None,
            jobs: Vec::new(),
        };
        s.reset_carry();
        if s.gpu.is_some() {
            s.gpu_init = Some((x, y)); // the GPU picks up with the first stamps it is given
        } else {
            s.ensure_cell_mask(st);
            s.pick_up(doc, st, x, y);
        }
        s
    }

    /// The biggest brush the engine this stroke runs on can take.
    pub(super) fn max_size(&self) -> i32 {
        if self.gpu.is_some() { SMUDGE_MAX_GPU } else { SMUDGE_MAX_CPU }
    }

    fn reset_carry(&mut self) {
        let n = match self.kind {
            SmudgeKind::Smear => self.g * self.g,
            SmudgeKind::Mix => 1,
            SmudgeKind::Soften => 0,
        };
        self.carry.clear();
        self.carry.resize(n, [0.0; 4]);
    }

    /// The brush changed (pressure resized it, or the editor changed something): keep what is
    /// carried where that still makes sense.
    pub(super) fn retune(&mut self, size: i32, st: &BrushProgram) {
        (self.blur, self.motion) = (st.blur, st.motion_blur);
        if st.smudge != self.kind || st.mix_space != self.space {
            self.kind = st.smudge;
            self.space = st.mix_space;
            self.size = size;
            self.cell = cell_for(size, GRID_TARGET);
            self.g = grid_dim(size, self.cell);
            self.reset_carry();
            self.needs_pickup = true;
            self.pickup_travel = 0.0;
            return;
        }
        if size == self.size {
            return;
        }
        let new_cell = cell_for(size, GRID_TARGET);
        let new_g = grid_dim(size, new_cell);
        if self.kind == SmudgeKind::Smear && !self.needs_pickup && self.gpu.is_some() {
            // The carried paint is on the device: remember what grid it has (the oldest one, if
            // the brush is resized several times before the next stamp) and resample it there.
            if self.gpu_resample.is_none() {
                self.gpu_resample = Some((self.cell, self.g));
            }
        } else if self.kind == SmudgeKind::Smear && !self.needs_pickup {
            // Resample the carried paint onto the new grid, both centred on the brush.
            let (old_g, old_cell) = (self.g, self.cell as f64);
            let mut carry = vec![[0.0f32; 4]; new_g * new_g];
            let old = &self.carry;
            let row = |j: usize, out: &mut [[f32; 4]]| {
                let oy = (j as f64 + 0.5 - new_g as f64 * 0.5) * new_cell as f64;
                let v = oy / old_cell + old_g as f64 * 0.5 - 0.5;
                for (i, c) in out.iter_mut().enumerate() {
                    let ox = (i as f64 + 0.5 - new_g as f64 * 0.5) * new_cell as f64;
                    let u = ox / old_cell + old_g as f64 * 0.5 - 0.5;
                    *c = sample_img(old, old_g, old_g, u, v);
                }
            };
            if new_g * new_g >= PARALLEL_MIN_AREA {
                par_chunks(&mut carry, new_g, row);
            } else {
                for (j, out) in carry.chunks_mut(new_g).enumerate() {
                    row(j, out);
                }
            }
            self.carry = carry;
        }
        self.size = size;
        self.cell = new_cell;
        self.g = new_g;
        if self.kind == SmudgeKind::Smear && self.carry.len() != new_g * new_g {
            self.reset_carry(); // a pick-up was pending: the old picture has the wrong shape
        }
    }

    /// The pixels the brush at (x, y) touches, clipped to the canvas.
    fn footprint(&self, x: f64, y: f64) -> Option<IRect> {
        let half = self.size as f64 * 0.5;
        let (w, h) = self.canvas;
        let fp = IRect {
            x0: ((x - half).floor() as i32).max(0),
            y0: ((y - half).floor() as i32).max(0),
            x1: ((x - half + self.size as f64).ceil() as i32).min(w),
            y1: ((y - half + self.size as f64).ceil() as i32).min(h),
        };
        if fp.x0 >= fp.x1 || fp.y0 >= fp.y1 {
            None
        } else {
            Some(fp)
        }
    }

    /// How far beyond the footprint the canvas is read: the carried grid reaches a cell past the
    /// brush (and each cell averages taps half a cell either side), the blur reaches its radius.
    fn margin(&self) -> i32 {
        match self.kind {
            SmudgeKind::Soften => self.soften_kernel().1 as i32 + 1,
            _ => self.cell + 2,
        }
    }

    /// The region read for a footprint (or the union of several).
    fn region_for(&self, fp: IRect) -> IRect {
        let m = self.margin();
        let (w, h) = self.canvas;
        IRect { x0: (fp.x0 - m).max(0), y0: (fp.y0 - m).max(0), x1: (fp.x1 + m).min(w), y1: (fp.y1 + m).min(h) }
    }

    /// The Gaussian of a soften stamp (sigma, taps either side): bigger brushes blur wider.
    fn soften_kernel(&self) -> (f32, usize) {
        soften_kernel(self.size, self.blur)
    }

    /// How much of each cell of the carried grid the footprint covers (as the stamp now turns):
    /// how much paint a cell exchanges. The GPU's `cell_coverage`.
    fn ensure_cell_mask(&mut self, st: &BrushProgram) {
        // (In the grid's own frame: turned with it, the footprint is turned by what is left.)
        let angle = self.angle - self.carry_angle;
        let bits = [st.roundness.to_bits(), st.hardness.to_bits(), st.aspect.to_bits(), angle.to_bits()];
        let key = (self.size, self.cell, bits, st.shape.index());
        if self.cell_key == key && self.cell_mask.len() == self.g * self.g {
            return;
        }
        let (g, cellf, half) = (self.g, self.cell as f64, self.size as f64 * 0.5);
        let (sin, cos) = angle.sin_cos();
        self.cell_mask.clear();
        for j in 0..g {
            let ry = ((j as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
            for i in 0..g {
                let rx = ((i as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
                let (u, v) = (rx * cos + ry * sin, -rx * sin + ry * cos);
                self.cell_mask.push(tip_at(st, u, v) as f32);
            }
        }
        self.cell_key = key;
    }

    /// The angle of the next stamp after the brush moved by (`mdx`, `mdy`): upright, following
    /// the stroke or random (`BrushDirection`), as the ink turns. Kept in `angle`.
    ///
    /// A smear that follows the stroke turns its carried paint with it (`carry_angle`): the grid
    /// stays in the brush's own frame, so nothing is resampled as it turns. Its paint was picked
    /// up before the stroke had a direction, so when the heading first appears the grid is turned
    /// into it once (`turn_carry`), keeping the paint where it was on the canvas.
    fn turn(&mut self, st: &BrushProgram, mdx: f64, mdy: f64) -> f64 {
        let had_heading = self.turning.has_heading();
        self.angle = if !st.footprint_turns() {
            0.0
        } else if st.direction == BrushDirection::Random {
            self.turning.random()
        } else {
            self.turning.follow(mdx, mdy);
            self.turning.heading()
        };
        self.prev_carry_angle = self.carry_angle;
        if self.kind == SmudgeKind::Smear && st.footprint_turns() && st.direction == BrushDirection::Follow {
            if !had_heading && self.turning.has_heading() {
                self.turn_carry(self.angle - self.carry_angle);
                self.prev_carry_angle = self.angle;
            }
            self.carry_angle = self.angle;
        } else {
            (self.carry_angle, self.prev_carry_angle) = (0.0, 0.0);
        }
        self.angle
    }

    /// Turn the carried grid's frame by `delta` keeping its paint where it is on the canvas (a
    /// resample, done once per stroke: see `turn`). On the GPU, a job just before the stamp.
    fn turn_carry(&mut self, delta: f64) {
        if self.needs_pickup || delta == 0.0 {
            return;
        }
        if self.planning_gpu {
            let mut stamp = GpuStamp::zeroed();
            stamp.grid = [self.cell as u32, self.g as u32, 0, 0];
            stamp.fp = [self.cell, self.g as i32, 0, 0];
            stamp.misc[1] = FLAG_ROTATE;
            stamp.extra = [delta.cos() as f32, delta.sin() as f32, 0.0, 0.0];
            stamp.misc[2] = self.gpu_half * CARRY_HALF;
            self.gpu_half ^= 1;
            stamp.misc[3] = self.gpu_half * CARRY_HALF;
            self.pre_job = Some(Job { stamp, ops: OP_RESAMPLE, read: IRect::EMPTY });
            return;
        }
        let (g, cell) = (self.g, self.cell as f64);
        if self.carry.len() != g * g {
            return;
        }
        let (s, c) = delta.sin_cos();
        let h = g as f64 * 0.5;
        let mut carry = vec![[0.0f32; 4]; g * g];
        for j in 0..g {
            let ly = (j as f64 + 0.5 - h) * cell;
            for i in 0..g {
                let lx = (i as f64 + 0.5 - h) * cell;
                let (ox, oy) = (lx * c - ly * s, lx * s + ly * c);
                carry[j * g + i] = sample_img(&self.carry, g, g, ox / cell + h - 0.5, oy / cell + h - 0.5);
            }
        }
        self.carry = carry;
    }

    /// Read the region into `rows` (as stored) and `work` (the exact values, in the mixing space).
    fn load(&mut self, doc: &Doc, rg: IRect) {
        let rw = (rg.x1 - rg.x0) as usize;
        let rh = (rg.y1 - rg.y0) as usize;
        self.rows.clear();
        self.rows.resize(rw * rh, 0);
        for (j, y) in (rg.y0..rg.y1).enumerate() {
            doc.read_row(y, rg.x0, &mut self.rows[j * rw..(j + 1) * rw], false);
        }
        self.work.clear();
        self.work.resize(rw * rh, [0.0; 4]);
        let (rows, left, space) = (&self.rows, &self.left, self.space);
        let conv = |j: usize, out: &mut [[f32; 4]]| {
            let y = rg.y0 + j as i32;
            let ty = y / TILE;
            let row0 = ((y % TILE) * TILE) as usize;
            let src = &rows[j * rw..(j + 1) * rw];
            let mut x = rg.x0;
            while x < rg.x1 {
                let tx = x / TILE;
                let seg_end = rg.x1.min((tx + 1) * TILE);
                let tile = left.tile(tx, ty);
                for xx in x..seg_end {
                    let i = (xx - rg.x0) as usize;
                    let l = tile.map_or_else(Left::default, |t| t[row0 + (xx % TILE) as usize]);
                    out[i] = space.to_work_f(exact_pixel(src[i], l));
                }
                x = seg_end;
            }
        };
        if rw * rh >= PARALLEL_MIN_AREA {
            par_chunks(&mut self.work, rw, &conv);
        } else {
            for (j, out) in self.work.chunks_mut(rw).enumerate() {
                conv(j, out);
            }
        }
        self.load_source(rg);
    }

    /// `load` for the layers around (when picking up from them): the two flattened pictures for
    /// region `rg`, and `seen` over all of it.
    fn load_source(&mut self, rg: IRect) {
        let Some(src) = self.source.clone() else { return };
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let space = self.space;
        self.below.clear();
        self.above.clear();
        let (b, a) = &mut self.src_rows;
        b.resize(rw, 0);
        a.resize(rw, 0);
        for y in rg.y0..rg.y1 {
            src.read_row(y, rg.x0, b, a);
            self.below.extend(b.iter().map(|&p| space.to_work(p)));
            self.above.extend(a.iter().map(|&p| space.to_work(p)));
        }
        self.seen.clear();
        self.seen.resize(rw * rh, [0.0; 4]);
        self.refresh_seen(rg, rg);
    }

    /// Recompute `seen` over `area` (inside the working region `rg`) after paint was laid there.
    fn refresh_seen(&mut self, rg: IRect, area: IRect) {
        let Some(src) = self.source.as_ref() else { return };
        let rw = (rg.x1 - rg.x0) as usize;
        let opacity = src.opacity;
        for y in area.y0..area.y1 {
            let row = (y - rg.y0) as usize * rw;
            for i in row + (area.x0 - rg.x0) as usize..row + (area.x1 - rg.x0) as usize {
                self.seen[i] = source::seen(self.work[i], opacity, self.below[i], self.above[i]);
            }
        }
    }

    /// The colour a Mix brush wants to carry: the mean of the canvas under the brush, weighted
    /// by the brush's coverage and by how far ahead (along `dir`) each cell is. Weighting the
    /// leading side matters: the trailing side has just been painted with the carried colour
    /// itself, and averaging that in would make the brush hold on to the colour it started with.
    fn mix_target(&self, rg: IRect, x: f64, y: f64, dir: (f64, f64)) -> Option<[f32; 4]> {
        let (g, cellf, half) = (self.g, self.cell as f64, self.size as f64 * 0.5);
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let (gl, gt) = grid_origin(x, y, g, self.cell);
        // Two area samples keep coarse large-brush cells antialiased without the 3x3 sampling
        // cost on every stamp. The carried grid is denser at large sizes than the old engine.
        let taps = cell_taps(self.cell);
        let mut sum = [0.0f32; 4];
        let mut total = 0.0f32;
        for j in 0..g {
            let cy = gt + (j as f64 + 0.5) * cellf;
            for i in 0..g {
                let m = self.cell_mask[j * g + i];
                if m <= 0.0 {
                    continue;
                }
                let cx = gl + (i as f64 + 0.5) * cellf;
                let t = (((cx - x) * dir.0 + (cy - y) * dir.1) / half).clamp(-1.0, 1.0);
                let lead = (0.5 + 0.5 * t) as f32;
                let w = m * (lead * lead + 0.02);
                let under = tap_avg(if self.source.is_some() { &self.seen } else { &self.work }, rw, rh, rg, cx, cy, cellf, taps);
                for k in 0..4 {
                    sum[k] += under[k] * w;
                }
                total += w;
            }
        }
        if total <= 0.0 {
            return None;
        }
        for k in 0..4 {
            sum[k] /= total;
        }
        Some(sum)
    }

    /// Fill the carried paint from the canvas under the brush (the start of a stroke, or after the
    /// settings it depends on changed). Nothing is painted.
    fn pick_up(&mut self, doc: &Doc, st: &BrushProgram, x: f64, y: f64) {
        self.needs_pickup = false;
        self.pickup_travel = 0.0;
        self.last = (x, y);
        if self.kind == SmudgeKind::Soften {
            return;
        }
        let Some(fp) = self.footprint(x, y) else {
            self.needs_pickup = true; // not on the canvas yet: try again at the next stamp
            return;
        };
        let rg = self.region_for(fp);
        self.load(doc, rg);
        if self.kind == SmudgeKind::Mix {
            self.carry[0] = self.mix_target(rg, x, y, (0.0, 0.0)).unwrap_or([0.0; 4]);
            self.charge(st);
            return;
        }
        let (g, cellf) = (self.g, self.cell as f64);
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let org = grid_origin(x, y, g, self.cell);
        let taps = cell_taps(self.cell);
        let turn = self.carry_angle.sin_cos();
        for j in 0..g {
            for i in 0..g {
                let (cx, cy) = cell_at(org, g, cellf, i, j, turn);
                self.carry[j * g + i] = tap_avg(if self.source.is_some() { &self.seen } else { &self.work }, rw, rh, rg, cx, cy, cellf, taps);
            }
        }
        self.charge(st);
    }

    /// Load the brush with the current colour as it touches down (`BrushProgram::charge`; the GPU
    /// does the same in its pick-up).
    fn charge(&mut self, st: &BrushProgram) {
        let a = st.charge.clamp(0.0, 1.0) as f32;
        if a <= 0.0 {
            return;
        }
        let (space, ink) = (self.space, self.space.to_work(st.pixel));
        for c in self.carry.iter_mut() {
            *c = space.mix(*c, ink, a);
        }
    }

    /// Lay down the stamps `pts` (canvas positions, in order). `strength` is the opacity setting
    /// (0..=1) and `e` the stamp spacing in brush sizes.
    pub(super) fn run(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], strength: f32, e: f64) {
        if self.gpu.is_some() {
            self.run_gpu(doc, st, pts, strength, e);
            return;
        }
        let mut start = 0;
        if self.needs_pickup {
            let Some(&(x, y)) = pts.first() else { return };
            self.ensure_cell_mask(st);
            self.pick_up(&*doc, st, x, y);
            start = 1;
        }
        self.ensure_cell_mask(st);
        // Keep memory bounded, but let a large brush batch several overlapping stamps together.
        // The work buffers are proportional to the union area; a size-scaled budget prevents a
        // 1024px brush from forcing one full read/flush for every stamp.
        let brush_area = (self.size as i64).saturating_mul(self.size as i64);
        let batch_area_limit = (brush_area.saturating_mul(3) / 2)
            .clamp(BATCH_MIN_AREA, BATCH_MAX_AREA);
        let mut i = start;
        while i < pts.len() {
            // Grow a batch while its region stays a sensible size.
            let mut end = i;
            let mut union = IRect::EMPTY;
            while end < pts.len() && end - i < BATCH_MAX_STAMPS {
                if let Some(fp) = self.footprint(pts[end].0, pts[end].1) {
                    let u = union.union(fp);
                    let area = (u.x1 - u.x0) as i64 * (u.y1 - u.y0) as i64;
                    if end > i && area > batch_area_limit {
                        break;
                    }
                    union = u;
                }
                end += 1;
            }
            self.batch(doc, st, &pts[i..end], union, strength, e);
            i = end;
        }
    }

    // ---- the GPU path --------------------------------------------------------------------------------

    /// The canvas region a GPU stamp reads: the footprint plus how far the carried grid's taps (or
    /// the blur) reach, clipped. Generous on purpose: a tile that is not resident would read as blank.
    fn gpu_read_region(&self, fp: IRect) -> IRect {
        let m = match self.kind {
            SmudgeKind::Soften => self.soften_kernel().1 as i32 + 1,
            _ => 2 * self.cell + 3,
        };
        let (w, h) = self.canvas;
        IRect { x0: (fp.x0 - m).max(0), y0: (fp.y0 - m).max(0), x1: (fp.x1 + m).min(w), y1: (fp.y1 + m).min(h) }
    }

    fn base_stamp(&self, st: &BrushProgram, x: f64, y: f64, fp: IRect, strength: f32, e: f64) -> GpuStamp {
        let mut s = GpuStamp::zeroed();
        s.pos = [x as f32, y as f32, 0.0, 0.0];
        let (ox, oy) = grid_origin(x, y, self.g, self.cell);
        s.org = [ox as f32, oy as f32, ox as f32, oy as f32];
        s.fp = [fp.x0, fp.y0, fp.x1, fp.y1];
        s.shape = [self.size as f32, st.roundness as f32, st.hardness as f32, strength];
        s.amounts[0] = e as f32;
        s.grid = [self.cell as u32, self.g as u32, kind_code(self.kind), space_code(self.space)];
        let (sin, cos) = self.angle.sin_cos();
        s.tip = [cos as f32, sin as f32, st.aspect as f32, if st.shape.image().is_some() { 1.0 } else { 0.0 }];
        s.grain = [st.grain.strength as f32, (1.0 / st.grain.scale) as f32, if st.contour_smoothing { 1.0 } else { 0.0 }, f32::from_bits(self.seed)];
        if self.carry_angle != 0.0 || self.prev_carry_angle != 0.0 {
            let ((s0, c0), (s1, c1)) = (self.carry_angle.sin_cos(), self.prev_carry_angle.sin_cos());
            s.turn = [c0 as f32, s0 as f32, c1 as f32, s1 as f32];
            s.misc[1] |= FLAG_TURNED;
        } else {
            s.turn = [1.0, 0.0, 1.0, 0.0];
        }
        s
    }

    /// The GPU version of `pick_up`: the job that fills the carried paint from the canvas under a
    /// brush centred on (x, y). Nothing is painted.
    fn gpu_pick_up(&mut self, st: &BrushProgram, x: f64, y: f64, strength: f32, e: f64) -> Option<Job> {
        self.needs_pickup = false;
        self.pickup_travel = 0.0;
        self.last = (x, y);
        self.gpu_resample = None; // the whole grid is rebuilt
        if self.kind == SmudgeKind::Soften {
            return None;
        }
        let Some(fp) = self.footprint(x, y) else {
            self.needs_pickup = true; // not on the canvas yet: try again at the next stamp
            return None;
        };
        let mut stamp = self.base_stamp(st, x, y, fp, strength, e);
        stamp.misc[1] |= FLAG_INIT;
        // The touch-down charge (`charge`): loaded into every cell after the pick-up.
        stamp.ink = self.space.to_work(st.pixel);
        stamp.tex = [st.charge.clamp(0.0, 1.0) as f32, 0.0, 0.0, 0.0];
        let off = self.gpu_half * CARRY_HALF;
        let ops = if self.kind == SmudgeKind::Smear {
            stamp.misc[2] = off;
            stamp.misc[3] = off;
            OP_SMEAR_UPDATE
        } else {
            OP_MIX // the single carried colour lives in cell 0
        };
        Some(Job { stamp, ops, read: self.gpu_read_region(fp) })
    }

    /// The job that resamples the carried grid after pressure resized the brush.
    fn gpu_resample_job(&mut self) -> Option<Job> {
        let (old_cell, old_g) = self.gpu_resample.take()?;
        if self.kind != SmudgeKind::Smear || self.needs_pickup {
            return None;
        }
        let mut stamp = GpuStamp::zeroed();
        stamp.grid = [self.cell as u32, self.g as u32, 0, 0];
        stamp.fp = [old_cell, old_g as i32, 0, 0];
        stamp.misc[2] = self.gpu_half * CARRY_HALF;
        self.gpu_half ^= 1;
        stamp.misc[3] = self.gpu_half * CARRY_HALF;
        Some(Job { stamp, ops: OP_RESAMPLE, read: IRect::EMPTY })
    }

    /// The paint exchange of a stamp after the brush moved by `(mdx, mdy)`: the direction of
    /// travel, and the shares of the carried paint (`carry_share`) and of the brush colour
    /// (`colour_share`) this stamp exchanges. The CPU `stamp` and the GPU `plan_stamp` both use it.
    ///
    /// Sampling at every stamp is wasteful for a large brush: its footprint has barely moved. The
    /// skipped travel is accumulated and makes one equivalent colour exchange at the next sample.
    fn exchange(&mut self, st: &BrushProgram, mdx: f64, mdy: f64, e: f64) -> ((f64, f64), f32, f32) {
        let travelled = mdx.hypot(mdy);
        let dir = if travelled > 1e-9 { (mdx / travelled, mdy / travelled) } else { (0.0, 0.0) };
        let pickup_travel = if self.kind == SmudgeKind::Soften {
            self.pickup_travel = 0.0;
            0.0
        } else {
            self.pickup_travel += travelled / self.size.max(1) as f64;
            // Mix's one colour is cheap to sample, and sampling it in coarse steps leaves bands.
            let sample_every = if self.kind == SmudgeKind::Mix { 0.0 } else { pickup_interval(self.size, st.length, e) };
            if self.pickup_travel + 1e-12 >= sample_every {
                let accumulated = self.pickup_travel;
                self.pickup_travel = 0.0;
                accumulated
            } else {
                0.0
            }
        };
        // A brush that runs out loads less and less colour (none after `run_out` brush-widths).
        self.travelled += travelled / self.size.max(1) as f64;
        let left = if st.run_out > 0.0 { (1.0 - self.travelled / st.run_out).max(0.0) } else { 1.0 };
        let share = carry_share(st.pickup, st.length, pickup_travel);
        let colour = colour_share(st.colour * left, pickup_travel);
        (dir, share, colour)
    }

    /// One stamp as a GPU job: the same bookkeeping as `stamp` (how far the brush has moved, how
    /// much paint is exchanged), none of the pixel work.
    fn plan_stamp(&mut self, st: &BrushProgram, x: f64, y: f64, strength: f32, e: f64) -> Option<Job> {
        let Some(fp) = self.footprint(x, y) else {
            self.last = (x, y);
            return None;
        };
        let (mdx, mdy) = (x - self.last.0, y - self.last.1);
        let prev = grid_origin(self.last.0, self.last.1, self.g, self.cell);
        self.last = (x, y);
        self.turn(st, mdx, mdy);
        let (dir, share, colour) = self.exchange(st, mdx, mdy, e);
        let mut stamp = self.base_stamp(st, x, y, fp, strength, e);
        stamp.pos[2] = mdx as f32;
        stamp.pos[3] = mdy as f32;
        stamp.org[2] = prev.0 as f32;
        stamp.org[3] = prev.1 as f32;
        stamp.amounts[1] = share;
        stamp.ink = self.space.to_work(st.pixel);
        stamp.tex = [colour, 0.0, 0.0, 0.0];
        let mut ops = OP_LAY;
        let current = self.gpu_half * CARRY_HALF;
        stamp.misc[2] = current;
        stamp.misc[3] = current;
        match self.kind {
            SmudgeKind::Smear => {
                if share > 0.0 || colour > 0.0 {
                    ops |= OP_SMEAR_UPDATE;
                    self.gpu_half ^= 1;
                    stamp.misc[3] = self.gpu_half * CARRY_HALF; // the update reads the old half, writes the new
                }
            }
            SmudgeKind::Mix => {
                stamp.misc[2] = 0;
                stamp.misc[3] = 0;
                if share > 0.0 || colour > 0.0 {
                    stamp.extra = [dir.0 as f32, dir.1 as f32, share, 0.0];
                    ops |= OP_MIX;
                }
            }
            SmudgeKind::Soften => {
                let (sigma, r) = self.soften_kernel();
                let r = r as i32;
                let (w, h) = self.canvas;
                stamp.sb = [(fp.x0 - r).max(0), (fp.y0 - r).max(0), (fp.x1 + r).min(w), (fp.y1 + r).min(h)];
                stamp.extra = [dir.0 as f32, dir.1 as f32, sigma, r as f32];
                stamp.tex[1] = if self.motion { 1.0 } else { 0.0 };
                stamp.tex[2] = 1.0 / gauss_total(sigma, r as usize);
                ops |= OP_SOFTEN;
            }
        }
        Some(Job { stamp, ops, read: self.gpu_read_region(fp) })
    }

    /// Plan every stamp of a pointer movement and run them on the device, a few thousand pixels of
    /// readback at a time. If anything on the device fails the stroke carries on on the CPU
    /// (picking the paint up again from the canvas).
    fn run_gpu(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], strength: f32, e: f64) {
        let Some(mut gpu) = self.gpu.take() else { return };
        let mut jobs = std::mem::take(&mut self.jobs);
        jobs.clear();
        self.planning_gpu = true;
        let ok = self.plan_and_run(&mut gpu, doc, st, pts, strength, e, &mut jobs);
        self.planning_gpu = false;
        self.pre_job = None;
        jobs.clear();
        self.jobs = jobs;
        if ok {
            self.gpu = Some(gpu);
        } else {
            // What the device finished before the failure goes into the document first: the CPU
            // engine picks its paint up from there.
            if gpu.collect(crate::gpu_readback::Collect::All, &mut |r, px, spans| write_spans(doc, r, px, spans)).is_err() {
                crate::log::warn("GPU blend results were lost; part of this stroke may be missing");
            }
            crate::log::warn("GPU blend failed; the rest of this stroke runs on the CPU");
            self.gpu_init = None;
            self.gpu_resample = None;
            self.needs_pickup = true;
            self.pickup_travel = 0.0;
            // The CPU engine has a smaller size cap.
            self.size = self.size.min(SMUDGE_MAX_CPU);
            self.cell = cell_for(self.size, GRID_TARGET);
            self.g = grid_dim(self.size, self.cell);
            self.reset_carry();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_and_run(
        &mut self,
        gpu: &mut SmudgeGpu,
        doc: &mut Doc,
        st: &BrushProgram,
        pts: &[(f64, f64)],
        strength: f32,
        e: f64,
        jobs: &mut Vec<Job>,
    ) -> bool {
        let mut start = 0;
        let stroke_start = self.gpu_init.take();
        let init_at = if self.needs_pickup {
            // Off the canvas at the last stamp, or the kind changed: pick up at the first stamp.
            let Some(&p) = pts.first() else { return true };
            start = 1;
            Some(p)
        } else {
            stroke_start
        };
        if let Some((x, y)) = init_at {
            if let Some(job) = self.gpu_pick_up(st, x, y, strength, e) {
                jobs.push(job);
            }
        } else if let Some(job) = self.gpu_resample_job() {
            jobs.push(job);
        }
        let brush_area = (self.size as i64).saturating_mul(self.size as i64);
        let group_limit = GPU_GROUP_AREA.max(brush_area.saturating_mul(2));
        let mut group = IRect::EMPTY;
        for &(x, y) in &pts[start..] {
            let Some(job) = self.plan_stamp(st, x, y, strength, e) else { continue };
            let fp = IRect { x0: job.stamp.fp[0], y0: job.stamp.fp[1], x1: job.stamp.fp[2], y1: job.stamp.fp[3] };
            let merged = group.union(fp);
            let area = (merged.x1 - merged.x0) as i64 * (merged.y1 - merged.y0) as i64;
            if !jobs.is_empty() && group.x0 < group.x1 && area > group_limit {
                if !self.flush_gpu(gpu, doc, jobs, group) {
                    return false;
                }
                jobs.clear();
                group = IRect::EMPTY;
            }
            group = group.union(fp);
            if let Some(pre) = self.pre_job.take() {
                jobs.push(pre); // (turning the carried grid, before the stamp that needs it)
            }
            jobs.push(job);
        }
        self.flush_gpu(gpu, doc, jobs, group)
    }

    /// Run the jobs of one group and write the rows they changed back into the document.
    fn flush_gpu(&mut self, gpu: &mut SmudgeGpu, doc: &mut Doc, jobs: &[Job], touched: IRect) -> bool {
        if jobs.is_empty() {
            return true;
        }
        let gather = if touched.x0 < touched.x1 && touched.y0 < touched.y1 { Some(touched) } else { None };
        if gpu.prepare(&*doc, jobs, gather).is_err() || gpu.execute(jobs, gather).is_err() {
            return false;
        }
        // The pixels come back asynchronously (see `SmudgeGpu::execute`): take what has arrived,
        // and wait only if the device is more than a few submits behind.
        let mode = if crate::gpu_readback::async_readback_enabled() { crate::gpu_readback::Collect::Throttle } else { crate::gpu_readback::Collect::All };
        gpu.collect(mode, &mut |r, px, spans| write_spans(doc, r, px, spans)).is_ok()
    }

    /// Write the Blend results that have arrived into the document (`Ready`: without waiting;
    /// `All`: everything, at the end of the stroke). True if pixels were written. A readback that
    /// fails loses its pixels (logged); the stroke itself goes on.
    fn collect_gpu(&mut self, doc: &mut Doc, mode: crate::gpu_readback::Collect) -> bool {
        let Some(gpu) = self.gpu.as_mut().filter(|g| g.has_pending()) else { return false };
        let mut wrote = false;
        let result = gpu.collect(mode, &mut |r, px, spans| {
            write_spans(doc, r, px, spans);
            wrote = true;
        });
        if result.is_err() {
            crate::log::warn("GPU blend results were lost; part of this stroke may be missing");
        }
        wrote
    }

    /// One batch: read the region once, stamp every position on the float copy, write back once.
    fn batch(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], union: IRect, strength: f32, e: f64) {
        if union.x0 >= union.x1 || union.y0 >= union.y1 {
            if let Some(&p) = pts.last() {
                self.last = p; // off the canvas: nothing to read or write
            }
            return;
        }
        let rg = self.region_for(union);
        self.load(&*doc, rg);
        for &(x, y) in pts {
            self.stamp(st, rg, x, y, strength, e);
        }
        self.flush(doc, union, rg);
    }

    /// The paint on the brush moves with it. Where the brush touches the canvas, it takes fresh
    /// paint from where it has just been (`prev`, the grid origin of the previous stamp) by the
    /// share `share`: what the brush passes keeps flowing into it, and what it lays down is the
    /// picture from a step back, moved forward (with `share` 1, exactly: a finger tip). More at the
    /// rim, where contact is light. Then `colour` of the brush colour `ink` is loaded in.
    fn update_grid(&mut self, rg: IRect, prev: (f64, f64), share: f32, colour: f32, ink: [f32; 4]) {
        let g = self.g;
        let cellf = self.cell as f64;
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let taps = cell_taps(self.cell);
        let turn = self.prev_carry_angle.sin_cos();
        let img: &[[f32; 4]] = if self.source.is_some() { &self.seen } else { &self.work };
        let mask = &self.cell_mask;
        let space = self.space;
        // Every cell takes paint from the canvas and keeps its own: rows of cells run in parallel.
        let update = |j: usize, row: &mut [[f32; 4]]| {
            for (i, c) in row.iter_mut().enumerate() {
                let m = mask[j * g + i];
                if m <= 0.0 {
                    continue;
                }
                let a = grid_pickup_share(m, share);
                if a > 0.0 {
                    let (cx, cy) = cell_at(prev, g, cellf, i, j, turn);
                    let under = tap_avg(img, rw, rh, rg, cx, cy, cellf, taps);
                    *c = space.mix(*c, under, a);
                }
                if colour > 0.0 {
                    *c = space.mix(*c, ink, colour * m);
                }
            }
        };
        if g * g >= PARALLEL_MIN_AREA {
            par_chunks(&mut self.carry[..g * g], g, update);
        } else {
            for (j, row) in self.carry[..g * g].chunks_mut(g).enumerate() {
                update(j, row);
            }
        }
    }

    /// One stamp centred on (x, y), on the working region `rg`: update what is carried from the
    /// canvas, then lay it down through the brush edge.
    fn stamp(&mut self, st: &BrushProgram, rg: IRect, x: f64, y: f64, strength: f32, e: f64) {
        let Some(fp) = self.footprint(x, y) else {
            self.last = (x, y);
            return;
        };
        let (mdx, mdy) = (x - self.last.0, y - self.last.1);
        let prev = grid_origin(self.last.0, self.last.1, self.g, self.cell);
        self.last = (x, y);
        let rw = (rg.x1 - rg.x0) as usize;
        let (fw, fh) = ((fp.x1 - fp.x0) as usize, (fp.y1 - fp.y0) as usize);
        let half = self.size as f64 * 0.5;
        let angle = self.turn(st, mdx, mdy);
        self.ensure_cell_mask(st);
        let circle = st.roundness >= 1.0 && st.plain_tip();
        if !circle {
            let d = Dab { x, y, size: self.size as f64, strength: 1.0, angle, flow: 1.0 };
            coverage(st, &d, self.size, fp, &mut self.mask, &mut self.cov);
        }

        let (dir, share, colour) = self.exchange(st, mdx, mdy, e);
        let ink = self.space.to_work(st.pixel);
        let kind = self.kind;
        let mut sb = fp; // the part of the region the soften blur was made for
        let mut sw = 0usize;
        match kind {
            SmudgeKind::Smear => {
                if share > 0.0 || colour > 0.0 {
                    self.update_grid(rg, prev, share, colour, ink);
                }
            }
            SmudgeKind::Mix => {
                if share > 0.0 {
                    if let Some(target) = self.mix_target(rg, x, y, dir) {
                        self.carry[0] = self.space.mix(self.carry[0], target, share);
                    }
                }
                if colour > 0.0 {
                    self.carry[0] = self.space.mix(self.carry[0], ink, colour);
                }
            }
            SmudgeKind::Soften => {
                let (sigma, r) = self.soften_kernel();
                let ri = r as i32;
                sb = IRect { x0: (fp.x0 - ri).max(rg.x0), y0: (fp.y0 - ri).max(rg.y0), x1: (fp.x1 + ri).min(rg.x1), y1: (fp.y1 + ri).min(rg.y1) };
                sw = (sb.x1 - sb.x0) as usize;
                let sh = (sb.y1 - sb.y0) as usize;
                self.tmp.clear();
                for yy in sb.y0..sb.y1 {
                    let s = ((yy - rg.y0) as usize) * rw + (sb.x0 - rg.x0) as usize;
                    let img = if self.source.is_some() { &self.seen } else { &self.work };
                    self.tmp.extend_from_slice(&img[s..s + sw]);
                }
                if self.motion {
                    // Along the stroke only: a directional smear (no movement, no blur).
                    motion_pass(&self.tmp, sw, sh, sigma, r, (dir.0 as f32, dir.1 as f32), &mut self.blurred);
                } else if r > IIR_MIN_TAPS {
                    gauss_iir_pass(&self.tmp, sw, sh, sigma, true, &mut self.tmp2);
                    gauss_iir_pass(&self.tmp2, sw, sh, sigma, false, &mut self.blurred);
                } else {
                    gauss_pass(&self.tmp, sw, sh, sigma, r, true, &mut self.tmp2);
                    gauss_pass(&self.tmp2, sw, sh, sigma, r, false, &mut self.blurred);
                }
            }
        }

        // Lay it down: each pixel moves towards the carried colour by the stamp's share.
        let g = self.g;
        let cellf = self.cell as f64;
        let (gl, gt) = grid_origin(x, y, g, self.cell);
        let inv_cell = 1.0 / cellf;
        // A turned grid (see `turn`): pixels are found in it through its frame.
        let turned = self.carry_angle != 0.0;
        let (tsin, tcos) = self.carry_angle.sin_cos();
        let gh = g as f64 * cellf * 0.5;
        let hard = st.hardness >= 0.999;
        let soft = 1.0 / (1.0 - st.hardness.clamp(0.0, 0.999));
        let inv_half = 1.0 / half;
        let xoff = (fp.x0 - rg.x0) as usize;
        let rows_start = (fp.y0 - rg.y0) as usize;
        let (cov, carry, blurred) = (&self.cov, &self.carry, &self.blurred);
        let space = self.space;
        let ef = e as f32;
        // Paper grain: the paint takes less in the grain's hollows (texture::grain_factor).
        let (grain, grain_inv) = (st.grain.strength as f32, (1.0 / st.grain.scale) as f32);
        let lay = |ri: usize, row: &mut [[f32; 4]]| {
            let py = fp.y0 + ri as i32;
            let dy = py as f64 + 0.5 - y;
            // The two rows of the carried grid this pixel row sits between.
            let (r0, r1, ty) = if kind == SmudgeKind::Smear && !turned {
                let v = ((py as f64 + 0.5 - gt) * inv_cell - 0.5).clamp(0.0, (g - 1) as f64);
                let y0 = (v as usize).min(g - 1);
                let y1 = (y0 + 1).min(g - 1);
                (&carry[y0 * g..y0 * g + g], &carry[y1 * g..y1 * g + g], (v - y0 as f64) as f32)
            } else {
                (&carry[..0], &carry[..0], 0.0f32)
            };
            for i in 0..fw {
                let px = fp.x0 + i as i32;
                let mut c = if circle { circle_cov(px as f64 + 0.5 - x, dy, half, hard, soft, inv_half) } else { cov[ri * fw + i] };
                if c <= 0.0 {
                    continue;
                }
                if grain > 0.0 {
                    c *= grain_factor(px, py, grain, grain_inv);
                }
                let share = deposit(strength * c, ef);
                if share <= 0.0 {
                    continue;
                }
                let under = row[xoff + i];
                let carried = match kind {
                    SmudgeKind::Smear if turned => {
                        let (dx, dy) = (px as f64 + 0.5 - gl - gh, py as f64 + 0.5 - gt - gh);
                        let (lx, ly) = (dx * tcos + dy * tsin, -dx * tsin + dy * tcos);
                        sample_img(carry, g, g, (lx + gh) * inv_cell - 0.5, (ly + gh) * inv_cell - 0.5)
                    }
                    SmudgeKind::Smear => {
                        let u = ((px as f64 + 0.5 - gl) * inv_cell - 0.5).clamp(0.0, (g - 1) as f64);
                        let x0 = (u as usize).min(g - 1);
                        let x1 = (x0 + 1).min(g - 1);
                        let tx = (u - x0 as f64) as f32;
                        let mut v = [0.0f32; 4];
                        for k in 0..4 {
                            let top = r0[x0][k] + (r0[x1][k] - r0[x0][k]) * tx;
                            let bottom = r1[x0][k] + (r1[x1][k] - r1[x0][k]) * tx;
                            v[k] = top + (bottom - top) * ty;
                        }
                        v
                    }
                    SmudgeKind::Mix => carry[0],
                    SmudgeKind::Soften => blurred[((py - sb.y0) as usize) * sw + (px - sb.x0) as usize],
                };
                // Soften spreads the canvas's own paint (an average); the others lay paint on it.
                row[xoff + i] = if kind == SmudgeKind::Soften {
                    std::array::from_fn(|k| under[k] + (carried[k] - under[k]) * share)
                } else {
                    space.mix(under, carried, share)
                };
            }
        };
        let rows = &mut self.work[rows_start * rw..(rows_start + fh) * rw];
        if fw * fh >= PARALLEL_MIN_AREA {
            par_chunks(rows, rw, &lay);
        } else {
            for (ri, row) in rows.chunks_mut(rw).enumerate() {
                lay(ri, row);
            }
        }
        self.refresh_seen(rg, fp);
    }

    /// Round the working region's footprint to bytes (remembering what the rounding left over)
    /// and write back the rows that changed.
    fn flush(&mut self, doc: &mut Doc, fp: IRect, rg: IRect) {
        let rw = (rg.x1 - rg.x0) as usize;
        let (fw, fh) = ((fp.x1 - fp.x0) as usize, (fp.y1 - fp.y0) as usize);
        let (space, seed) = (self.space, self.seed);
        // The exact values back in pixel space, rounded to bytes (and what that left over): every
        // row on its own, so rows run in parallel.
        self.lefts.clear();
        self.lefts.resize(fw * fh, Left::default());
        {
            let work = &self.work;
            let round = |ri: usize, row: &mut [Left]| {
                let base = ((fp.y0 - rg.y0) as usize + ri) * rw + (fp.x0 - rg.x0) as usize;
                let y = fp.y0 + ri as i32;
                for (i, l) in row.iter_mut().enumerate() {
                    *l = quantize(space.from_work(work[base + i]), threshold(fp.x0 + i as i32, y, seed));
                }
            };
            if fw * fh >= PARALLEL_MIN_AREA {
                par_chunks(&mut self.lefts, fw, &round);
            } else {
                for (ri, row) in self.lefts.chunks_mut(fw).enumerate() {
                    round(ri, row);
                }
            }
        }
        self.out.clear();
        self.out.extend(self.lefts.iter().map(|l| l.px));
        for j in 0..fh {
            let py = fp.y0 + j as i32;
            let ty = py / TILE;
            let row0 = ((py % TILE) * TILE) as usize;
            let mut x = fp.x0;
            while x < fp.x1 {
                let tx = x / TILE;
                let seg_end = fp.x1.min((tx + 1) * TILE);
                let tile = self.left.tile_mut(tx, ty);
                let (i0, i1) = (j * fw + (x - fp.x0) as usize, j * fw + (seg_end - fp.x0) as usize);
                let t0 = row0 + (x % TILE) as usize;
                tile[t0..t0 + (i1 - i0)].copy_from_slice(&self.lefts[i0..i1]);
                x = seg_end;
            }
        }
        for ri in 0..fh {
            let py = fp.y0 + ri as i32;
            let src = ((py - rg.y0) as usize) * rw + (fp.x0 - rg.x0) as usize;
            let row = &self.out[ri * fw..(ri + 1) * fw];
            if row != &self.rows[src..src + fw] {
                doc.write_row(py, fp.x0, row);
            }
        }
    }
}

/// The size and strength of the wet brush at a sample, and its program there (pick-up, length
/// and colour load may follow the pen too).
fn wet_at(st: &BrushProgram, s: &Sample) -> (BrushProgram, i32, f64) {
    let st = st.wet_at(s);
    let size = brush_px(st.width(s)).clamp(1, SMUDGE_MAX_GPU);
    let strength = (st.alpha as f64 * st.opacity_factor(s) / 255.0).clamp(0.0, 1.0);
    (st, size, strength)
}

/// The wet engine's stamp step (px) for a brush of `size` px.
fn wet_step(st: &BrushProgram, size: i32) -> f64 {
    let step = (size as f64 * st.spacing).max(1.0);
    if st.smudge == SmudgeKind::Smear {
        // A smear moves the paint by one step per stamp: steps wider than a pixel or two leave a
        // comb of copies of every edge it drags. (The per-stamp amounts scale with the step, so a
        // finer step changes nothing else.)
        step.min(smear_step(size))
    } else {
        step
    }
}

impl Smudge {
    /// The brush touches down: it picks up the pixels under it (nothing is painted, so a click
    /// with the Blend tool changes nothing), and a brush dipped in paint (`charge`) leaves some
    /// where it touched.
    pub(super) fn start(doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample, capture: bool, source: Option<Arc<PickupSource>>) -> Smudge {
        let (st, size, strength) = wet_at(st, s);
        let mut smudge = Smudge::new(doc, x, y, size, &st, source);
        if let Some(engine) = smudge.gpu.as_mut() {
            engine.set_capture(capture);
        }
        if st.charge > 0.0 && strength > 0.002 {
            // The Blend tool's touch-down, carrying only what it picked up there, would change
            // nothing; paint is laid as a tap should: one stamp of a whole brush-width's worth.
            smudge.run(doc, &st, &[(x, y)], strength as f32, 1.0);
        }
        smudge
    }
}

/// Moving the brush stamps along the path at an exact spacing; the stamps of one movement are
/// laid down together (see `Smudge`).
impl Engine for Smudge {
    fn draw(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample, _batching: bool) {
        let (st, size, strength) = wet_at(st, s);
        // The CPU engine has a lower cap than the GPU one (its working region is in host memory).
        let size = size.min(self.max_size());
        self.retune(size, &st);
        let (last_x, last_y) = self.pos;
        let dist = (x - last_x).hypot(y - last_y);
        if dist < 1e-3 {
            return;
        }
        if strength > 0.002 {
            let step = wet_step(&st, size);
            // Per-stamp amounts are scaled by the spacing, so the result does not depend on how
            // finely the path happens to be sampled.
            let e = (step / size as f64).max(0.01);
            let mut pts = std::mem::take(&mut self.pts);
            pts.clear();
            let mut at = self.remain;
            while at <= dist && pts.len() < MAX_STAMPS_PER_SEGMENT {
                let t = at / dist;
                pts.push((last_x + (x - last_x) * t, last_y + (y - last_y) * t));
                at += step;
            }
            self.remain = if pts.len() >= MAX_STAMPS_PER_SEGMENT { step } else { at - dist };
            self.run(doc, &st, &pts, strength as f32, e);
            self.pts = pts;
        }
        self.pos = (x, y);
    }

    fn collect(&mut self, doc: &mut Doc, mode: crate::gpu_readback::Collect) -> bool {
        self.collect_gpu(doc, mode)
    }

    fn has_pending(&self) -> bool {
        self.gpu.as_ref().is_some_and(SmudgeGpu::has_pending)
    }

    fn set_capture(&mut self, on: bool) {
        if let Some(engine) = self.gpu.as_mut() {
            engine.set_capture(on);
        }
    }

    fn take_outputs(&mut self) -> Vec<crate::brush::gpu_ink::BrushOutput> {
        self.gpu.as_mut().map_or_else(Vec::new, |g| g.take_outputs())
    }

    #[cfg(test)]
    fn on_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    fn is_wet(&self) -> bool {
        true
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::Tool;
    use crate::brush::preset::{BrushDirection, BrushPreset, PickFrom, SmudgeKind};
    use super::super::engine::force_gpu_for_tests;
    use super::super::stroke::Stroke;

    #[test]
    fn pickup_rate_is_independent_of_stamp_spacing() {
        let one_wide = carry_share(0.72, 0.3, 1.0);
        let four_tight = carry_share(0.72, 0.3, 0.25);
        let accumulated = 1.0 - (1.0 - four_tight).powi(4);
        assert!((one_wide - accumulated).abs() < 1e-6);
        assert_eq!(carry_share(0.0, 0.0, 1.0), 0.0);
        assert_eq!(carry_share(1.0, 0.0, 0.08), 1.0, "full pickup, no length: a finger tip");
        assert!(carry_share(0.8, 0.3, 0.08) > carry_share(0.3, 0.3, 0.08));
        assert_eq!(colour_share(0.0, 1.0), 0.0);
        assert!((colour_share(0.5, 1.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn pickup_setting_limits_the_feathered_rim_too() {
        assert_eq!(grid_pickup_share(0.0, 0.0), 0.0);
        assert_eq!(grid_pickup_share(0.5, 0.0), 0.0);
        assert_eq!(grid_pickup_share(1.0, 0.0), 0.0);
        let pickup = 0.25;
        assert_eq!(grid_pickup_share(0.0, pickup), 0.0);
        assert!(grid_pickup_share(0.5, pickup) > pickup * 0.5);
        assert!(grid_pickup_share(0.5, pickup) < grid_pickup_share(1.0, pickup));
        assert!((grid_pickup_share(1.0, pickup) - pickup).abs() < f32::EPSILON);
    }

    #[test]
    fn large_long_brushes_sample_canvas_less_often() {
        let small = pickup_interval(128, 0.8, 0.08);
        let large = pickup_interval(1024, 0.8, 0.08);
        let large_short = pickup_interval(1024, 0.0, 0.08);
        assert_eq!(small, 0.08);
        assert!(large > large_short);
        assert!(large > small);
        assert_eq!(pickup_interval(1024, 1.0, 0.5), 0.5);
    }

    #[test]
    fn blend_tool_smears_colour_from_the_active_layer() {
        let mut d = Doc::new(120, 80);
        let red = crate::tool::pixel(240, 30, 20, 255);
        let blue = crate::tool::pixel(20, 40, 240, 255);
        let green = crate::tool::pixel(20, 220, 50, 255);
        d.fill_rect(IRect { x0: 10, y0: 10, x1: 48, y1: 70 }, red);
        d.fill_rect(IRect { x0: 48, y0: 10, x1: 110, y1: 70 }, blue);
        // Preserve detail inside the first brush footprint: picking up colour must not itself
        // repaint the whole initial circle with the centre pixel.
        d.fill_rect(IRect { x0: 34, y0: 36, x1: 38, y1: 44 }, green);
        let mut s = Stroke::new(Tool::Blend.style());
        d.begin_stroke();
        s.add(&mut d, 30.0, 40.0, 1.0);
        assert_eq!(d.pixel_at(35, 40), green, "the initial pickup should not stamp over nearby detail");
        s.add(&mut d, 78.0, 40.0, 1.0);
        let has_mixed_pixel = (48..100).any(|x| {
            let [r, _, b, a] = d.pixel_at(x, 40).to_ne_bytes();
            a != 0 && r > 20 && b < 240
        });
        assert!(has_mixed_pixel, "expected the stroke to carry a mixed colour across the boundary");
        assert!(d.end_stroke());
    }

    #[test]
    fn blend_drags_the_picked_up_picture_along() {
        let mut d = Doc::new(200, 80);
        let red = crate::tool::pixel(240, 30, 20, 255);
        d.fill_rect(IRect { x0: 20, y0: 10, x1: 70, y1: 70 }, red);
        let mut s = Stroke::new(Tool::Blend.style());
        d.begin_stroke();
        s.add(&mut d, 45.0, 40.0, 1.0);
        s.add(&mut d, 125.0, 40.0, 1.0);
        assert!(d.end_stroke());
        // Paint reached well past the edge of the block it started in, still red-ish.
        let [r, g, b, a] = d.pixel_at(100, 40).to_ne_bytes();
        assert!(a > 0 && r > g && r > b, "{r} {g} {b} {a}");
        // Nothing is dragged against the direction of travel, far behind the start.
        assert_eq!(d.pixel_at(2, 40), 0);
    }

    #[test]
    fn a_weaker_blend_moves_less_paint() {
        let alpha_at_100 = |strength: f64| {
            let mut d = Doc::new(200, 80);
            d.fill_rect(IRect { x0: 20, y0: 10, x1: 70, y1: 70 }, crate::tool::pixel(240, 30, 20, 255));
            let mut s = Stroke::new(Tool::Blend.style().with_opacity(strength));
            d.begin_stroke();
            s.add(&mut d, 45.0, 40.0, 1.0);
            s.add(&mut d, 125.0, 40.0, 1.0);
            d.end_stroke();
            d.pixel_at(100, 40).to_ne_bytes()[3]
        };
        assert!(alpha_at_100(1.0) > alpha_at_100(0.3));
    }

    #[test]
    fn a_blend_click_without_moving_changes_nothing() {
        let mut d = Doc::new(100, 60);
        d.fill_rect(IRect { x0: 10, y0: 10, x1: 50, y1: 50 }, crate::tool::pixel(10, 200, 30, 255));
        let before: Vec<u32> = (0..100).map(|x| d.pixel_at(x, 30)).collect();
        let mut s = Stroke::new(Tool::Blend.style());
        d.begin_stroke();
        s.add(&mut d, 30.0, 30.0, 1.0);
        s.add(&mut d, 30.0, 30.0, 1.0);
        assert!(!d.end_stroke(), "no pixel changed, so there is no history step");
        let after: Vec<u32> = (0..100).map(|x| d.pixel_at(x, 30)).collect();
        assert_eq!(before, after);
    }

    #[test]
    fn blend_moves_its_carried_picture_at_fractional_positions() {
        let mut d = Doc::new(200, 80);
        let red = crate::tool::pixel(240, 30, 20, 255);
        let blue = crate::tool::pixel(20, 40, 240, 255);
        d.fill_rect(IRect { x0: 20, y0: 10, x1: 70, y1: 70 }, red);
        d.fill_rect(IRect { x0: 70, y0: 10, x1: 180, y1: 70 }, blue);
        let mut s = Stroke::new(Tool::Blend.style());
        d.begin_stroke();
        s.add(&mut d, 45.25, 40.5, 1.0);
        s.add(&mut d, 125.75, 40.5, 1.0);
        assert!(d.end_stroke());
        let mixed = (70..150).any(|x| {
            let [r, _, b, a] = d.pixel_at(x, 40).to_ne_bytes();
            a > 0 && r > 20 && b < 240
        });
        assert!(mixed, "fractional blend movement should mix and carry colour");
    }

    /// The pen with wet ink, charged with green, on a white canvas.
    fn wet_pen(f: impl Fn(&mut BrushPreset)) -> BrushProgram {
        let preset = BrushPreset::default().with(|o| {
            o.tip.roundness = 1.0;
            o.tip.hardness = 0.6;
            o.dynamics.size.enabled = false;
            o.ink.wet = true;
            o.wet.colour = 0.4;
            o.wet.charge = 1.0;
            f(o);
        });
        Tool::Pen.style().scaled(2.0).with_preset(&preset).with_color((10, 200, 30))
    }

    fn white(w: i32, h: i32) -> Doc {
        let mut d = Doc::new(w, h);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: w, y1: h }, crate::tool::pixel(255, 255, 255, 255));
        d
    }

    #[test]
    fn a_wet_pen_paints_where_it_touches_down() {
        let mut d = white(60, 60);
        let mut s = Stroke::new(wet_pen(|_| {}));
        d.begin_stroke();
        s.add(&mut d, 30.0, 30.0, 1.0);
        s.finish(&mut d);
        assert!(d.end_stroke(), "a tap with a charged brush leaves paint");
        let [r, g, _, _] = d.pixel_at(30, 30).to_ne_bytes();
        assert!(g as i32 > r as i32 + 100, "green at the tap: {:?}", d.pixel_at(30, 30).to_ne_bytes());
    }

    #[test]
    fn a_brush_that_runs_out_lays_less_and_less_colour() {
        // Uncharged, so all its colour comes from loading as it moves.
        let paint = |run_out: f64| {
            let mut d = white(400, 40);
            let mut s = Stroke::new(wet_pen(|o| {
                o.wet.charge = 0.0;
                o.wet.run_out = run_out;
            }));
            d.begin_stroke();
            for i in 0..=60 {
                s.add(&mut d, 10.0 + i as f64 * 6.0, 20.0, 1.0);
            }
            s.finish(&mut d);
            d.end_stroke();
            // How far from white the far end is (the brush is 16 px: 360 px is many widths).
            let [r, g, b, _] = d.pixel_at(350, 20).to_ne_bytes();
            (255 - r as i32) + (255 - g as i32) + (255 - b as i32)
        };
        let (full, dry) = (paint(0.0), paint(3.0));
        assert!(full > 100, "never running out, the far end is painted: {full}");
        assert!(dry < full / 4, "run dry after 3 widths, the far end is nearly white: {dry} vs {full}");
    }

    #[test]
    fn motion_blur_smears_only_along_the_stroke() {
        // A thin horizontal line, softened by a stroke along it: the plain blur spreads it up
        // and down, the motion blur keeps it a line.
        let spread = |motion: bool| {
            let mut d = white(200, 80);
            d.fill_rect(IRect { x0: 0, y0: 39, x1: 200, y1: 41 }, crate::tool::pixel(0, 0, 0, 255));
            let st = blend_style(BrushPreset::default().with(|o| {
                o.wet.kind = SmudgeKind::Soften;
                o.wet.blur = 0.15;
                o.wet.motion_blur = motion;
            }))
            .scaled(2.0);
            let mut s = Stroke::new(st);
            d.begin_stroke();
            for i in 0..=40 {
                s.add(&mut d, 40.0 + i as f64 * 3.0, 40.0, 1.0);
            }
            s.finish(&mut d);
            d.end_stroke();
            // How dark the canvas is 4 px off the line.
            let [r, _, _, _] = d.pixel_at(100, 44).to_ne_bytes();
            255 - r as i32
        };
        let (plain, motion) = (spread(false), spread(true));
        assert!(plain > 8, "the plain blur spreads the line: {plain}");
        assert!(motion < plain / 4, "the motion blur keeps it: {motion} vs {plain}");
    }

    /// A picture on the bottom layer, an empty layer over it (selected) and, with `top`, a
    /// translucent green layer over that.
    fn layered(top: bool) -> crate::doc::LayerStack {
        let mut stack = crate::doc::LayerStack::new(400, 120);
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 200, y1: 120 }, crate::tool::pixel(240, 30, 20, 255));
        stack.fill_rect(IRect { x0: 200, y0: 0, x1: 400, y1: 120 }, crate::tool::pixel(20, 40, 240, 255));
        stack.fill_rect(IRect { x0: 120, y0: 30, x1: 150, y1: 80 }, crate::tool::pixel(240, 220, 30, 255));
        stack.add_layer();
        if top {
            stack.add_layer();
            stack.fill_rect(IRect { x0: 0, y0: 0, x1: 400, y1: 60 }, u32::from_ne_bytes([0, 90, 0, 90]));
            stack.select_layer(1);
        }
        stack
    }

    /// One wavy stroke across `layered(top)` with the brush picking up `from`; the stack after.
    fn blend_layered(top: bool, from: PickFrom, kind: SmudgeKind, space: MixSpace, gpu: Option<bool>) -> crate::doc::LayerStack {
        force_gpu_for_tests(gpu);
        let mut stack = layered(top);
        let mut style = blend_style(BrushPreset::default().with(|o| {
            o.wet.kind = kind;
            o.wet.mix_space = space;
            o.wet.length = 0.6;
            o.wet.pick_from = from;
        }));
        style.default_width = 48.0;
        let mut s = Stroke::new(style);
        s.set_pickup_source(PickupSource::for_stack(&stack, from));
        let d: &mut Doc = &mut stack;
        d.begin_stroke();
        s.add(d, 60.0, 60.0, 1.0);
        for i in 1..=90 {
            let t = i as f64 / 90.0;
            s.begin_batch();
            s.add(d, 60.0 + 280.0 * t, 60.0 + 12.0 * (t * 6.0).sin(), 1.0);
            s.end_batch(d);
        }
        s.finish(d);
        d.end_stroke();
        force_gpu_for_tests(None);
        stack
    }

    #[test]
    fn blending_on_an_empty_layer_picks_up_the_layers_below() {
        // (`Doc::pixel_at`: the selected layer alone; the stack's own `pixel_at` is the picture.)
        let alpha_at = |st: &crate::doc::LayerStack, x: i32| Doc::pixel_at(st, x, 60).to_ne_bytes()[3];
        // Only this layer: there is nothing on it to blend.
        let alone = blend_layered(false, PickFrom::Layer, SmudgeKind::Smear, MixSpace::Standard, Some(false));
        assert!((0..400).all(|x| alpha_at(&alone, x) == 0), "an empty layer stays empty");
        // From the layers below: the picture is smeared onto the empty layer.
        let below = blend_layered(false, PickFrom::Below, SmudgeKind::Smear, MixSpace::Standard, Some(false));
        assert!(alpha_at(&below, 150) > 150, "paint was laid on the selected layer: {}", alpha_at(&below, 150));
        // What is seen is what blending the picture itself gives (in the Standard space, where
        // laying paint on a layer above and mixing it in are the same sum).
        let mut flat = layered(false);
        flat.select_layer(0);
        let mut style = blend_style(BrushPreset::default().with(|o| o.wet.length = 0.6));
        style.default_width = 48.0;
        let mut s = Stroke::new(style);
        force_gpu_for_tests(Some(false));
        let d: &mut Doc = &mut flat;
        d.begin_stroke();
        s.add(d, 60.0, 60.0, 1.0);
        for i in 1..=90 {
            let t = i as f64 / 90.0;
            s.begin_batch();
            s.add(d, 60.0 + 280.0 * t, 60.0 + 12.0 * (t * 6.0).sin(), 1.0);
            s.end_batch(d);
        }
        s.finish(d);
        d.end_stroke();
        force_gpu_for_tests(None);
        let mut worst = 0;
        for y in 0..120 {
            for x in 0..400 {
                let (a, b) = (below.pixel_at(x, y).to_ne_bytes(), flat.pixel_at(x, y).to_ne_bytes());
                worst = worst.max((0..4).map(|k| (a[k] as i32 - b[k] as i32).abs()).max().unwrap());
            }
        }
        assert!(worst <= 3, "blending on a layer above looks like blending the picture: worst {worst}");
        // ...and the layer below is as it was.
        let mut untouched = below;
        untouched.select_layer(0);
        assert_eq!(Doc::pixel_at(&untouched, 215, 60), crate::tool::pixel(20, 40, 240, 255));
        // Every kind picks up from below (Soften blurs what is seen).
        for kind in [SmudgeKind::Mix, SmudgeKind::Soften] {
            let st = blend_layered(false, PickFrom::Below, kind, MixSpace::Standard, Some(false));
            assert!(alpha_at(&st, 150) > 100, "{kind:?}: {}", alpha_at(&st, 150));
        }
    }

    #[test]
    fn a_big_blend_matches_on_both_engines() {
        // A brush far past the grid's size (cells of 3 px): both engines carry the same grid and
        // read the canvas with the same taps.
        crate::gpu::initialize_async();
        for _ in 0..100 {
            if crate::gpu::is_ready() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !crate::gpu::is_ready() {
            eprintln!("no compute device: skipping");
            return;
        }
        let paint = |gpu: bool| {
            force_gpu_for_tests(Some(gpu));
            let mut d = red_and_blue(1400, 700);
            d.fill_rect(IRect { x0: 500, y0: 0, x1: 560, y1: 80 }, crate::tool::pixel(240, 220, 30, 255));
            let mut style = blend_style(BrushPreset::default().with(|o| o.wet.length = 0.6));
            (style.default_width, style.min_width, style.max_width) = (1000.0, 1000.0, 1000.0);
            let mut s = Stroke::new(style);
            d.begin_stroke();
            s.add(&mut d, 400.0, 40.0, 1.0);
            for i in 1..=40 {
                s.begin_batch();
                s.add(&mut d, 400.0 + 15.0 * i as f64, 40.0, 1.0);
                s.end_batch(&mut d);
            }
            s.finish(&mut d);
            d.end_stroke();
            force_gpu_for_tests(None);
            d
        };
        let (cpu, gpu) = (paint(false), paint(true));
        let (mut worst, mut total, mut n) = (0i32, 0i64, 0i64);
        for y in 0..80 {
            for x in 0..1400 {
                let (a, b) = (cpu.pixel_at(x, y).to_ne_bytes(), gpu.pixel_at(x, y).to_ne_bytes());
                for k in 0..4 {
                    let diff = (a[k] as i32 - b[k] as i32).abs();
                    worst = worst.max(diff);
                    total += diff as i64;
                    n += 1;
                }
            }
        }
        let mean = total as f64 / n as f64;
        // (Averaging 2 taps across a cell where the GPU takes 3: mean 0.011.)
        assert!(worst <= 3 && mean < 0.005, "worst {worst}, mean {mean:.4}");
        let changed = (0..1400).filter(|&x| cpu.pixel_at(x, 40) != red_and_blue(1400, 700).pixel_at(x, 40)).count();
        assert!(changed > 300, "the stroke smeared the picture ({changed} pixels changed on its row)");
    }

    #[test]
    fn gpu_pickup_from_other_layers_matches_the_cpu() {
        crate::gpu::initialize_async();
        for _ in 0..100 {
            if crate::gpu::is_ready() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !crate::gpu::is_ready() {
            eprintln!("no compute device: skipping");
            return;
        }
        for (from, top) in [(PickFrom::Below, false), (PickFrom::All, true)] {
            for kind in SmudgeKind::ALL {
                for space in MixSpace::ALL {
                    let cpu = blend_layered(top, from, kind, space, Some(false));
                    let gpu = blend_layered(top, from, kind, space, Some(true));
                    let (mut worst, mut total) = (0i32, 0i64);
                    for y in 0..120 {
                        for x in 0..400 {
                            let (a, b) = (Doc::pixel_at(&cpu, x, y).to_ne_bytes(), Doc::pixel_at(&gpu, x, y).to_ne_bytes());
                            for k in 0..4 {
                                let diff = (a[k] as i32 - b[k] as i32).abs();
                                worst = worst.max(diff);
                                total += diff as i64;
                            }
                        }
                    }
                    let mean = total as f64 / (400.0 * 120.0 * 4.0);
                    assert!(worst <= 12 && mean < 1.0, "{from:?} {kind:?} in {space:?}: worst {worst}, mean {mean:.3}");
                }
            }
        }
    }

    #[test]
    fn a_smear_that_turns_keeps_its_paint_where_it_was() {
        // Touch down on a red/blue edge, then move a few pixels along it: the stroke now has a
        // heading (down, a quarter turn), and its carried paint turns with it. It must turn into
        // that frame once, keeping the paint where it was: else the edge it picked up would be
        // laid across the stroke.
        for gpu in [false, true] {
            if gpu && !crate::gpu::is_ready() {
                crate::gpu::initialize_async();
                for _ in 0..100 {
                    if crate::gpu::is_ready() {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                if !crate::gpu::is_ready() {
                    continue;
                }
            }
            force_gpu_for_tests(Some(gpu));
            let mut d = red_and_blue(200, 100);
            let before: Vec<u32> = (0..200).map(|x| d.pixel_at(x, 44)).collect();
            let mut st = blend_style(BrushPreset::default().with(|o| {
                o.tip.roundness = 0.0;
                o.tip.aspect = 0.5;
                o.tip.direction = BrushDirection::Follow;
                o.wet.pickup = 1.0;
                o.wet.length = 0.9;
            }));
            st.default_width = 40.0;
            let mut s = Stroke::new(st);
            d.begin_stroke();
            s.add(&mut d, 100.0, 40.0, 1.0);
            for i in 1..=4 {
                s.add(&mut d, 100.0, 40.0 + i as f64, 1.0);
            }
            s.finish(&mut d);
            d.end_stroke();
            force_gpu_for_tests(None);
            let worst = (0..200)
                .map(|x| {
                    let (a, b) = (before[x as usize].to_ne_bytes(), d.pixel_at(x, 44).to_ne_bytes());
                    (0..4).map(|k| (a[k] as i32 - b[k] as i32).abs()).max().unwrap()
                })
                .max()
                .unwrap();
            // (Smeared along itself, a straight edge stays as it is; turned the wrong way it
            // changes by about 30 levels here.)
            assert!(worst <= 2, "gpu {gpu}: the edge stays where it was (worst change {worst})");
        }
    }

    fn red_and_blue(w: i32, edge: i32) -> Doc {
        let mut d = Doc::new(w, 80);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: edge, y1: 80 }, crate::tool::pixel(240, 30, 20, 255));
        d.fill_rect(IRect { x0: edge, y0: 0, x1: w, y1: 80 }, crate::tool::pixel(20, 40, 240, 255));
        d
    }

    fn blend_style(opts: BrushPreset) -> BrushProgram {
        Tool::Blend.style().with_preset(&opts.with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.4; o.dynamics.size.enabled = false }))
    }

    #[test]
    fn a_smear_wears_off_into_what_it_passes() {
        // The old tool painted a tube of the colour it picked up, forever.
        let mut d = red_and_blue(300, 100);
        let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| o.wet.length = 0.8)));
        d.begin_stroke();
        s.add(&mut d, 60.0, 40.0, 1.0);
        for i in 1..=100 {
            s.add(&mut d, 60.0 + i as f64 * 2.0, 40.0, 1.0);
        }
        d.end_stroke();
        let red_at = |x: i32| d.pixel_at(x, 40).to_ne_bytes()[0] as i32;
        assert!(red_at(110) > red_at(250), "{} vs {}", red_at(110), red_at(250));
        assert!(red_at(250) < 200, "it has mixed into the blue: {}", red_at(250));
        assert!(red_at(110) > 60, "but it did drag red across the edge: {}", red_at(110));
    }

    #[test]
    fn mix_carries_one_smooth_colour() {
        let mut d = red_and_blue(300, 100);
        let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.length = 0.6 })));
        d.begin_stroke();
        s.add(&mut d, 60.0, 40.0, 1.0);
        for i in 1..=100 {
            s.add(&mut d, 60.0 + i as f64 * 2.0, 40.0, 1.0);
        }
        assert!(d.end_stroke());
        // Along the stroke the colour moves smoothly from red towards blue: no pixel jumps.
        let reds: Vec<i32> = (70..250).map(|x| d.pixel_at(x, 40).to_ne_bytes()[0] as i32).collect();
        assert!(reds.windows(2).all(|w| (w[1] - w[0]).abs() < 80), "{reds:?}");
    }

    #[test]
    fn a_weak_smudge_still_moves_paint() {
        // Per-stamp changes far below one 8-bit level used to round away to nothing.
        let mut d = red_and_blue(200, 100);
        let mut s = Stroke::new(blend_style(BrushPreset::default()).with_opacity(MIN_OPACITY_FOR_TEST));
        d.begin_stroke();
        s.add(&mut d, 70.0, 40.0, 1.0);
        for i in 1..=120 {
            s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
        }
        assert!(d.end_stroke(), "something changed");
    }

    const MIN_OPACITY_FOR_TEST: f64 = 0.05;

    #[test]
    fn soften_blurs_a_hard_edge() {
        let mut d = Doc::new(200, 80);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 200, y1: 80 }, crate::tool::pixel(255, 255, 255, 255));
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 100, y1: 80 }, crate::tool::pixel(0, 0, 0, 255));
        let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| o.wet.kind = SmudgeKind::Soften)));
        d.begin_stroke();
        s.add(&mut d, 70.0, 40.0, 1.0);
        for i in 1..=60 {
            s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
        }
        d.end_stroke();
        let grey = |x: i32| d.pixel_at(x, 40).to_ne_bytes()[0] as i32;
        assert!(grey(98) > 10, "the dark side got lighter: {}", grey(98));
        assert!(grey(102) < 245, "the light side got darker: {}", grey(102));
        assert_eq!(grey(10), 0, "far away is untouched");
    }

    /// The same stroke on a picture scaled up `k` times, with a brush `k` times bigger, blends the
    /// same relative distance: the blend tool scales with its size instead of topping out.
    #[test]
    fn a_blend_scales_with_the_brush_size() {
        // A dark/light edge at x = 300k; one horizontal stroke across it. Returns the width (in
        // units of k) of the band on the row through the stroke that is visibly neither colour.
        let blended_width = |kind: SmudgeKind, k: i32| -> f64 {
            let (w, h) = (600 * k, 160 * k);
            let mut d = Doc::new(w, h);
            d.fill_rect(IRect { x0: 0, y0: 0, x1: w, y1: h }, crate::tool::pixel(255, 255, 255, 255));
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 300 * k, y1: h }, crate::tool::pixel(0, 0, 0, 255));
            let mut style = blend_style(BrushPreset::default().with(|o| o.wet.kind = kind));
            style.default_width = 100.0 * k as f64;
            style.min_width = style.default_width;
            style.max_width = style.default_width;
            let mut s = Stroke::new(style);
            let (y, kf) = (80.0 * k as f64, k as f64);
            d.begin_stroke();
            s.add(&mut d, 200.0 * kf, y, 1.0);
            for i in 1..=100 {
                s.begin_batch();
                s.add(&mut d, (200.0 + 2.0 * i as f64) * kf, y, 1.0);
                s.end_batch(&mut d);
            }
            d.end_stroke();
            let mid = (0..w).filter(|&x| (20..=235).contains(&d.pixel_at(x, y as i32).to_ne_bytes()[0])).count();
            mid as f64 / kf
        };
        for kind in [SmudgeKind::Smear, SmudgeKind::Mix, SmudgeKind::Soften] {
            let (small, big) = (blended_width(kind, 1), blended_width(kind, 8));
            assert!(small > 2.0, "{kind:?}: a small brush blends ({small})");
            let ratio = big / small;
            assert!((0.6..1.6).contains(&ratio), "{kind:?}: 1x blends {small:.1}, 8x blends {big:.1} (per unit)");
        }
    }

    #[test]
    fn mix_rate_is_independent_of_stamp_spacing() {
        let one = 1.0 - carry_share(0.72, 0.6, 1.0) as f64;
        let ten = (1.0 - carry_share(0.72, 0.6, 0.1) as f64).powi(10);
        assert!((one - ten).abs() < 1e-5, "{one} vs {ten}");
        assert!(carry_share(0.72, 0.6, 1.0) > 0.2, "a Mix brush picks up a useful amount per width");
        assert!(carry_share(0.72, 1.0, 1.0) < carry_share(0.72, 0.0, 1.0), "length holds the colour longer");
    }

    #[test]
    fn the_recursive_blur_is_the_tapped_one() {
        // A hard-edged, noisy picture: the two blurs agree within a few levels right beside the
        // edge (the recursive filter's known error at a step), far less elsewhere.
        let (w, h) = (400usize, 300usize);
        let mut x = 0x1234_5678u32;
        let img: Vec<[f32; 4]> = (0..w * h)
            .map(|i| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                let v = if (i % w) < 200 { 0.9 } else { 0.1 } + (x % 100) as f32 * 0.001;
                [v, 1.0 - v, v * 0.5, 1.0]
            })
            .collect();
        for sigma in [4.5f32, 8.0, 16.0, 24.0] {
            let r = (sigma * 3.0).ceil() as usize;
            let (mut a, mut b, mut t) = (Vec::new(), Vec::new(), Vec::new());
            gauss_pass(&img, w, h, sigma, r, true, &mut t);
            gauss_pass(&t, w, h, sigma, r, false, &mut a);
            gauss_iir_pass(&img, w, h, sigma, true, &mut t);
            gauss_iir_pass(&t, w, h, sigma, false, &mut b);
            // Away from the picture's edges (where the two clamp a little differently).
            let mut worst = 0.0f32;
            for y in r..h - r {
                for x in r..w - r {
                    for k in 0..4 {
                        worst = worst.max((a[y * w + x][k] - b[y * w + x][k]).abs());
                    }
                }
            }
            assert!(worst * 255.0 < 3.0, "sigma {sigma}: {:.2} levels apart", worst * 255.0);
        }
    }

    #[test]
    fn the_soften_blur_grows_with_the_brush_and_its_setting() {
        assert!((soften_kernel(10, 0.04).0 as f64 - SOFTEN_SIGMA_MIN).abs() < 1e-6);
        assert!(soften_kernel(400, 0.04).0 > soften_kernel(200, 0.04).0);
        assert!(soften_kernel(400, 0.08).0 > soften_kernel(400, 0.04).0);
        assert_eq!(soften_kernel(100_000, 0.04), (SOFTEN_SIGMA_MAX as f32, 72));
        // Three sigma either side: the taps reach where the weight has fallen to about 1%.
        let (sigma, r) = soften_kernel(300, 0.04);
        assert!(gauss(r as f32, sigma) < 0.012);
    }

    #[test]
    fn mixing_space_changes_the_blend() {
        let run = |space: MixSpace| {
            let mut d = red_and_blue(300, 100);
            let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.mix_space = space; o.wet.length = 0.3 })));
            d.begin_stroke();
            s.add(&mut d, 70.0, 40.0, 1.0);
            for i in 1..=60 {
                s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
            }
            d.end_stroke();
            d.pixel_at(100, 40)
        };
        let (standard, light) = (run(MixSpace::Standard), run(MixSpace::Light));
        assert_ne!(standard, light);
    }

    #[test]
    fn a_smudge_stays_inside_the_selection() {
        let mut d = red_and_blue(200, 100);
        assert!(d.add_lasso(&[(0.0, 0.0), (120.0, 0.0), (120.0, 80.0), (0.0, 80.0)]));
        let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| o.wet.length = 0.9)));
        d.begin_stroke();
        s.add(&mut d, 70.0, 40.0, 1.0);
        for i in 1..=100 {
            s.add(&mut d, 70.0 + i as f64, 40.0, 1.0);
        }
        d.end_stroke();
        assert_eq!(d.pixel_at(150, 40), crate::tool::pixel(20, 40, 240, 255), "outside the selection nothing moved");
    }

    #[test]
    fn rounding_keeps_the_exact_value() {
        for v in [[10.4, 20.5, 30.6, 40.7], [0.0, 0.0, 0.0, 0.3], [255.0, 255.0, 255.0, 255.0], [12.3, 4.9, 0.2, 13.0]] {
            let left = quantize(v, 0.5);
            let back = exact_pixel(left.px, left);
            for k in 0..4 {
                assert!((back[k] - v[k]).abs() < 0.01, "{v:?} -> {back:?}");
            }
            let [r, g, b, a] = left.px.to_ne_bytes();
            assert!(r <= a && g <= a && b <= a, "colour above alpha for {v:?}");
        }
        // The remembered error only counts while the canvas still holds the byte it belongs to.
        let left = quantize([10.4, 10.4, 10.4, 255.0], 0.5);
        let other = crate::tool::pixel(11, 10, 10, 255);
        assert_eq!(exact_pixel(other, left), [11.0, 10.0, 10.0, 255.0]);
    }

    #[test]
    fn blending_a_flat_colour_changes_nothing() {
        // No rounding noise: smudging a flat area must leave every pixel exactly as it was.
        for kind in [SmudgeKind::Smear, SmudgeKind::Mix, SmudgeKind::Soften] {
            for space in MixSpace::ALL {
                let mut d = Doc::new(160, 80);
                let c = crate::tool::pixel(100, 150, 200, 255);
                d.fill_rect(IRect { x0: 0, y0: 0, x1: 160, y1: 80 }, c);
                let mut s = Stroke::new(blend_style(BrushPreset::default().with(|o| { o.wet.kind = kind; o.wet.mix_space = space })).with_opacity(0.3));
                d.begin_stroke();
                s.add(&mut d, 40.0, 40.0, 1.0);
                for i in 1..=60 {
                    s.add(&mut d, 40.0 + i as f64, 40.0, 1.0);
                }
                assert!(!d.end_stroke(), "a flat colour changed in {space:?}");
                for x in (0..160).step_by(7) {
                    assert_eq!(d.pixel_at(x, 40), c, "x = {x} in {space:?}");
                }
            }
        }
    }
    #[test]
    fn a_smear_follows_what_it_passes_not_only_where_it_started() {
        // Three bands. A brush that keeps the colour it started on would still be painting red at
        // the far end; this one has long since picked up the green it has been moving through.
        let mut d = Doc::new(320, 80);
        let bands = [(0, 100, crate::tool::pixel(240, 30, 20, 255)), (100, 200, crate::tool::pixel(20, 40, 240, 255)), (200, 320, crate::tool::pixel(20, 220, 50, 255))];
        for (x0, x1, c) in bands {
            d.fill_rect(IRect { x0, y0: 0, x1, y1: 80 }, c);
        }
        let mut s = Stroke::new(blend_style(BrushPreset::default()));
        d.begin_stroke();
        s.add(&mut d, 40.0, 40.0, 1.0);
        for i in 1..=130 {
            s.add(&mut d, 40.0 + i as f64 * 2.0, 40.0, 1.0);
        }
        d.end_stroke();
        let [r, g, b, _] = d.pixel_at(285, 40).to_ne_bytes();
        assert!(g > r && g > b, "green by the end: {r} {g} {b}");
        // And it did drag colour across the first boundary on the way.
        let [r, _, b, _] = d.pixel_at(115, 40).to_ne_bytes();
        assert!(r > 20 && b < 240, "red was carried into the blue: {r} {b}");
    }

    #[test]
    fn a_blend_does_not_depend_on_how_often_the_pointer_was_sampled() {
        let run = |steps: i32| {
            let mut d = red_and_blue(260, 100);
            let mut s = Stroke::new(blend_style(BrushPreset::default()).with_opacity(0.7));
            d.begin_stroke();
            s.add(&mut d, 50.0, 40.0, 1.0);
            for i in 1..=steps {
                s.add(&mut d, 50.0 + 160.0 * i as f64 / steps as f64, 40.0, 1.0);
            }
            d.end_stroke();
            (40..220).map(|x| d.pixel_at(x, 40).to_ne_bytes()).collect::<Vec<_>>()
        };
        let (coarse, fine) = (run(4), run(160));
        for (x, (a, b)) in coarse.iter().zip(&fine).enumerate() {
            for k in 0..4 {
                assert!((a[k] as i32 - b[k] as i32).abs() <= 4, "x = {}: {a:?} vs {b:?}", x + 40);
            }
        }
    }

    #[test]
    fn gpu_blend_matches_the_cpu_reference() {
        crate::gpu::initialize_async();
        for _ in 0..100 {
            if crate::gpu::is_ready() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !crate::gpu::is_ready() {
            eprintln!("no compute device: skipping the GPU blend comparison");
            return;
        }
        let picture = || {
            let mut d = Doc::new(400, 120);
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 200, y1: 120 }, crate::tool::pixel(240, 30, 20, 255));
            d.fill_rect(IRect { x0: 200, y0: 0, x1: 400, y1: 120 }, crate::tool::pixel(20, 40, 240, 255));
            d.fill_rect(IRect { x0: 120, y0: 30, x1: 150, y1: 80 }, crate::tool::pixel(30, 200, 60, 255));
            d.fill_rect(IRect { x0: 250, y0: 40, x1: 270, y1: 90 }, crate::tool::pixel(240, 220, 30, 255));
            d
        };
        let paint = |gpu: bool, kind: SmudgeKind, space: MixSpace, colour: f64| {
            force_gpu_for_tests(Some(gpu));
            let mut d = picture();
            let mut style = blend_style(BrushPreset::default().with(|o| { o.wet.kind = kind; o.wet.mix_space = space; o.wet.length = 0.6; o.wet.colour = colour }))
                .with_color((250, 240, 40));
            style.default_width = 48.0;
            let mut s = Stroke::new(style);
            d.begin_stroke();
            s.add(&mut d, 60.0, 60.0, 1.0);
            for i in 1..=90 {
                let t = i as f64 / 90.0;
                s.begin_batch();
                s.add(&mut d, 60.0 + 280.0 * t, 60.0 + 12.0 * (t * 6.0).sin(), 1.0);
                s.end_batch(&mut d);
            }
            s.finish(&mut d); // (GPU results arrive asynchronously)
            d.end_stroke();
            force_gpu_for_tests(None);
            d
        };
        for (kind, extras) in [
            (SmudgeKind::Smear, 0.0),
            (SmudgeKind::Smear, 0.35),
            (SmudgeKind::Mix, 0.0),
            (SmudgeKind::Mix, 0.35),
            (SmudgeKind::Soften, 0.0),
        ] {
            for space in MixSpace::ALL {
                let (cpu, gpu) = (paint(false, kind, space, extras), paint(true, kind, space, extras));
                let (mut worst, mut total, mut n) = (0i32, 0i64, 0i64);
                for y in 0..120 {
                    for x in 0..400 {
                        let (a, b) = (cpu.pixel_at(x, y).to_ne_bytes(), gpu.pixel_at(x, y).to_ne_bytes());
                        for k in 0..4 {
                            let diff = (a[k] as i32 - b[k] as i32).abs();
                            worst = worst.max(diff);
                            total += diff as i64;
                            n += 1;
                        }
                    }
                }
                let mean = total as f64 / n as f64;
                assert!(worst <= 12 && mean < 1.0, "{kind:?} {extras:?} in {space:?}: worst {worst}, mean {mean:.3}");
            }
        }
    }

    fn showcase_rows() -> Vec<BrushPreset> {
        let b = crate::tool::default_settings()[Tool::Blend.index()].brush;
        vec![
            b,
            b.with(|o| { o.wet.pickup = 1.0; o.wet.length = 0.0 }),
            b.with(|o| { o.wet.pickup = 0.5; o.wet.length = 0.8 }),
            b.with(|o| o.wet.colour = 0.25),
            b.with(|o| o.wet.kind = SmudgeKind::Mix),
            b.with(|o| { o.wet.kind = SmudgeKind::Mix; o.wet.colour = 0.15 }),
        ]
    }

    /// Renders sample blend strokes to `INKU_SHOWCASE` (a PNG path), for judging the look.
    #[test]
    #[ignore]
    fn blend_showcase() {
        let Ok(out) = std::env::var("INKU_SHOWCASE") else { return };
        let (w, h) = (1000, 760);
        let mut d = Doc::new(w, h);
        let bands = [(230, 40, 40), (245, 150, 30), (250, 225, 50), (60, 180, 80), (40, 90, 220), (140, 60, 190), (245, 245, 240), (25, 25, 30)];
        let bw = w / bands.len() as i32;
        for (i, &(r, g, b)) in bands.iter().enumerate() {
            d.fill_rect(IRect { x0: i as i32 * bw, y0: 0, x1: (i as i32 + 1) * bw, y1: h }, crate::tool::pixel(r, g, b, 255));
        }
        // Fine detail: thin dark lines and small light dots.
        for k in 0..(w / 62) {
            d.fill_rect(IRect { x0: k * 62 + 30, y0: 0, x1: k * 62 + 33, y1: h }, crate::tool::pixel(15, 15, 20, 255));
        }
        for k in 0..(h / 95) {
            d.fill_rect(IRect { x0: 0, y0: k * 95 + 20, x1: w, y1: k * 95 + 22 }, crate::tool::pixel(250, 250, 250, 255));
        }
        let rows: Vec<BrushPreset> = showcase_rows();
        for (row, opts) in rows.iter().enumerate() {
            let mut style = Tool::Blend.style().with_preset(&(*opts).with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.5; o.dynamics.size.enabled = false })).with_color((250, 250, 245)).with_opacity(0.7);
            style.default_width = 56.0;
            let mut s = Stroke::new(style);
            d.begin_stroke();
            let y0 = 60.0 + row as f64 * (h as f64 - 100.0) / rows.len().max(1) as f64;
            s.add(&mut d, 30.0, y0, 1.0);
            for i in 1..=300 {
                let t = i as f64 / 300.0;
                s.begin_batch();
                s.add(&mut d, 30.0 + (w as f64 - 60.0) * t, y0 + 22.0 * (t * 9.0).sin(), 1.0);
                s.end_batch(&mut d);
            }
            s.finish(&mut d);
            d.end_stroke();
        }
        let mut px = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                px[i..i + 4].copy_from_slice(&d.pixel_at(x, y).to_ne_bytes());
            }
        }
        let bytes = gtk4::glib::Bytes::from(&px);
        let tex = gtk4::gdk::MemoryTexture::new(w, h, gtk4::gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, w as usize * 4);
        use gtk4::prelude::TextureExt;
        tex.save_to_png(&out).unwrap();
    }
}
