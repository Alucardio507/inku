//! Stroke engine: CPU swept shapes + dabs, GPU hand-off, Blend (`Smudge`)
//!
//! A stroke in progress. Small hard-edged square and round brushes use swept integer shapes: the
//! area between consecutive samples is filled exactly, with no gaps, and only newly swept pixels
//! are written. Large brushes are promoted to the batched WGPU dab engine when a device is ready;
//! soft edges, blend modes, flow, wide spacing and pressure-driven opacity also use dabs. The Blend
//! tool has its own engine, `Smudge`.
//!
//! GPU strokes keep their stroke alpha and pre-stroke pixels resident on the device (see `gpu.rs`):
//! a pointer event's dabs are planned into compact chunks, tiles are uploaded once per stroke, and
//! only the spans of pixels whose alpha rose are written back into the document. The write-back is
//! asynchronous: a pointer event queues its work and returns, and the pixels land when the device
//! has finished (in `add`/`end_batch` of a later event, in `Stroke::poll` once per frame, or in
//! `Stroke::finish`, which the owner must call before the stroke is committed to history).
//!
//! The dab engine
//!   * Stamps are placed at an exact distance along the path (carried across pointer events), so
//!     the line looks the same however fast the pen moves or however often it is sampled.
//!   * Each stamp's coverage is computed analytically for circles (exact at any subpixel
//!     position) or from a cached supersampled mask for other shapes.
//!   * A stroke keeps one 16-bit "stroke alpha" per pixel (`Dabs::acc`): with flow 100% a stamp
//!     can only raise it to its own coverage (an even stroke, like Procreate); with less flow
//!     stamps add up (airbrush build-up). The stroke is then *repainted from the pixels it began
//!     on*, at that alpha and in the brush's blend mode. Repainting from a fixed start is what
//!     makes blend modes (multiply, overlay...) safe: a pixel is never multiplied twice.
//!
//! The Blend tool (`Smudge`)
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
//!   * It mixes in a chosen colour space (`blend::MixSpace`). The canvas only holds whole 8-bit
//!     levels, so each pixel it writes remembers how far the exact value was from the byte
//!     (`Leftovers`) and starts the next stamp from the exact value. A weak smudge therefore
//!     builds up smoothly instead of rounding away to nothing, with no random noise at all.
//!   * With a ready GPU and a brush of at least `MIN_GPU_BRUSH_SIZE` px the whole engine runs on the
//!     device instead (`gpu_smudge.rs`): the touched tiles and the carried paint stay resident for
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

use crate::{
    blend::{pack, MixSpace, Paint},
    compute::par_chunks,
    doc::{Doc, TILE},
    gpu_smudge::{
        GpuStamp, Job, SmudgeGpu, CARRY_HALF, FLAG_INIT, OP_LAY, OP_MIX, OP_RESAMPLE, OP_SMEAR_UPDATE, OP_SOFTEN,
    },
    raster::{IRect, RoundBrush},
    tool::{brush_px, dab_coverage, soft_edge, BrushDirection, SmudgeKind, Style, DEFAULT_SPACING},
};

pub struct Stroke {
    style: Style,
    last: Option<IRect>,
    dabs: Option<Dabs>,
    round: Option<RoundBrush>,
    /// Scratch for the spans one sample paints (reused, so a sample allocates nothing).
    spans: Vec<(i32, i32, i32)>,
    /// The blend tool's engine (None until the stroke has picked something up).
    smudge: Option<Smudge>,
    /// Inside `begin_batch`..`end_batch` GPU dabs are queued instead of stamped one by one.
    batching: bool,
    /// See `set_gpu_capture`.
    gpu_capture: bool,
    /// The last sample (canvas x, y, pressure), so a size change can be stamped at once.
    sample: Option<(f64, f64, f64)>,
}

impl Stroke {
    /// `style` is the tool's style when the stroke begins; the dock/scroll wheel may update it
    /// while the pointer is down.
    pub fn new(style: Style) -> Self {
        Self {
            style,
            last: None,
            dabs: None,
            round: None,
            spans: Vec::new(),
            smudge: None,
            batching: false,
            gpu_capture: false,
            sample: None,
        }
    }

    /// Start collecting the samples of one pointer event. The dabs they produce are evaluated
    /// together (one GPU submit, read back asynchronously) when `end_batch` is called, instead
    /// of paying a GPU round trip per coalesced sample.
    pub fn begin_batch(&mut self) {
        self.batching = true;
    }

    /// Stamp everything queued since `begin_batch`. Cheap when nothing is queued.
    pub fn end_batch(&mut self, doc: &mut Doc) {
        self.batching = false;
        let st = self.style;
        if let Some(dabs) = self.dabs.as_mut() {
            dabs.defer = false;
            dabs.flush(doc, &st);
        }
    }

    /// Bring home the GPU brush results that have finished since the last call, without waiting
    /// for the device. Returns true if pixels were written (the canvas needs a redraw).
    ///
    /// GPU strokes read their painted pixels back asynchronously, so a pointer event returns as
    /// soon as its work is queued. Call this about once per frame while a stroke is down, so the
    /// last dabs before a pause show up without needing another pointer event.
    pub fn poll(&mut self, doc: &mut Doc) -> bool {
        let brush = self.dabs.as_mut().is_some_and(|d| d.collect(doc, crate::gpu::Collect::Ready));
        let blend = self.smudge.as_mut().is_some_and(|s| s.collect_gpu(doc, crate::gpu::Collect::Ready));
        brush || blend
    }

    /// Ask the GPU brush (now and for the rest of the stroke) to keep a GPU-side copy of its
    /// results for `take_gpu_outputs` (see `gpu::BrushOutput`).
    pub fn set_gpu_capture(&mut self, on: bool) {
        self.gpu_capture = on;
        if let Some(dabs) = self.dabs.as_mut() {
            dabs.gpu_capture = on;
            if let Some(engine) = dabs.gpu.as_mut() {
                engine.set_capture(on);
            }
        }
        if let Some(engine) = self.smudge.as_mut().and_then(|s| s.gpu.as_mut()) {
            engine.set_capture(on);
        }
    }

    /// The GPU brush results captured since the last call (empty unless `set_gpu_capture`).
    pub fn take_gpu_outputs(&mut self) -> Vec<crate::gpu::BrushOutput> {
        let mut out = self.dabs.as_mut().and_then(|d| d.gpu.as_mut()).map_or_else(Vec::new, |g| g.take_outputs());
        if let Some(engine) = self.smudge.as_mut().and_then(|s| s.gpu.as_mut()) {
            out.append(&mut engine.take_outputs());
        }
        out
    }

    /// Whether GPU results are still on their way to the document.
    pub fn has_pending(&self) -> bool {
        self.dabs.as_ref().is_some_and(Dabs::has_pending)
            || self.smudge.as_ref().and_then(|s| s.gpu.as_ref()).is_some_and(SmudgeGpu::has_pending)
    }

    /// Wait for every GPU result still on its way and write it into the document. Must be called
    /// when the stroke ends, before the document commits it to history; a stroke that is dropped
    /// without it loses the pixels of its last few submits.
    pub fn finish(&mut self, doc: &mut Doc) {
        if let Some(d) = self.dabs.as_mut() {
            d.collect(doc, crate::gpu::Collect::All);
        }
        if let Some(s) = self.smudge.as_mut() {
            s.collect_gpu(doc, crate::gpu::Collect::All);
        }
    }

    fn add_dab(&mut self, doc: &mut Doc, st: &Style, x: f64, y: f64, pressure: f64) {
        let defer = self.batching;
        let capture = self.gpu_capture;
        let dabs = self.dabs.get_or_insert_with(|| Dabs::new(doc.width(), doc.height()));
        dabs.defer = defer;
        dabs.gpu_capture = capture;
        dabs.add(doc, st, x, y, pressure);
    }

    pub fn style(&self) -> Style {
        self.style
    }

    /// Update the active stroke's style. The existing last dab/square is retained so the
    /// transition is swept continuously; call `restamp` to show a new size without waiting for
    /// the pointer to move.
    pub fn set_style(&mut self, style: Style) {
        if self.style.roundness != style.roundness {
            self.round = None;
        }
        self.style = style;
    }

    /// Feed the last sample again (after `set_style`), so a bigger brush is stamped where the
    /// pointer is right away instead of on the next movement.
    pub fn restamp(&mut self, doc: &mut Doc) {
        if let Some((x, y, pressure)) = self.sample {
            self.add(doc, x, y, pressure);
        }
    }

    /// Add one sample (canvas-space position, raw pressure 0..1).
    pub fn add(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        self.sample = Some((x, y, pressure));
        let st = self.style;
        if st.blend {
            self.add_blend(doc, x, y, pressure);
            return;
        }
        // Select the GPU dab engine once at stroke start. Keeping the choice stable avoids
        // switching raster semantics halfway through a pressure ramp.
        let stamp_size = brush_px(st.width(pressure));
        let gpu_stroke = self.dabs.is_some()
            || (self.last.is_none()
                && self.round.is_none()
                && stamp_size >= crate::gpu::min_gpu_brush_size()
                && crate::gpu::is_ready());
        if gpu_stroke {
            self.add_dab(doc, &st, x, y, pressure);
            return;
        }
        if st.is_hard_round() {
            let r = IRect::square(x, y, stamp_size);
            if self.last == Some(r) {
                return; // would change nothing
            }
            let (w, h) = (doc.width(), doc.height());
            let brush = self.round.get_or_insert_with(|| RoundBrush::new(st.roundness));
            self.spans.clear();
            brush.sweep(self.last, r, w, h, &mut self.spans);
            doc.paint_alpha(&self.spans, st.ink());
            self.last = Some(r);
            return;
        }
        if !st.is_plain_square() {
            self.add_dab(doc, &st, x, y, pressure);
            return;
        }
        let ink = st.ink();
        let r = IRect::square(x, y, brush_px(st.width(pressure)));
        match self.last {
            None => doc.fill_rect(r, ink),
            Some(prev) if prev == r => return, // would change nothing
            Some(prev) => doc.extend_hull(prev, r, ink), // `prev` is already on the canvas
        }
        self.last = Some(r);
    }

    /// The Blend tool. On pointer-down the brush picks up the pixels under it (nothing is
    /// painted, so a click changes nothing). Moving it then stamps along the path at an exact
    /// spacing; the stamps of one movement are laid down together (see `Smudge`).
    fn add_blend(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        let st = self.style;
        let size = brush_px(st.width(pressure)).clamp(1, SMUDGE_MAX_GPU);
        let strength = (st.alpha as f64 * st.opacity_factor(pressure) / 255.0).clamp(0.0, 1.0);

        let Some(mut smudge) = self.smudge.take() else {
            let mut smudge = Smudge::new(doc, x, y, size, &st);
            if let Some(engine) = smudge.gpu.as_mut() {
                engine.set_capture(self.gpu_capture);
            }
            self.smudge = Some(smudge);
            return;
        };
        // The CPU engine has a lower cap than the GPU one (its working region is in host memory).
        let size = size.min(smudge.max_size());
        smudge.retune(size, &st);
        let (last_x, last_y) = smudge.pos;
        let dist = (x - last_x).hypot(y - last_y);
        if dist < 1e-3 {
            self.smudge = Some(smudge);
            return;
        }
        if strength > 0.002 {
            let mut step = (size as f64 * st.spacing).max(1.0);
            if st.smudge == SmudgeKind::Smear {
                // A smear moves the paint by one step per stamp: steps wider than a pixel or two
                // leave a comb of copies of every edge it drags. (The per-stamp amounts scale
                // with the step, so a finer step changes nothing else.)
                step = step.min(smear_step(size));
            }
            // Per-stamp amounts are scaled by the spacing, so the result does not depend on how
            // finely the path happens to be sampled.
            let e = (step / size as f64).max(0.01);
            let mut pts = std::mem::take(&mut smudge.pts);
            pts.clear();
            let mut at = smudge.remain;
            while at <= dist && pts.len() < MAX_STAMPS_PER_SEGMENT {
                let t = at / dist;
                pts.push((last_x + (x - last_x) * t, last_y + (y - last_y) * t));
                at += step;
            }
            smudge.remain = if pts.len() >= MAX_STAMPS_PER_SEGMENT { step } else { at - dist };
            smudge.run(doc, &st, &pts, strength as f32, e);
            smudge.pts = pts;
        }
        smudge.pos = (x, y);
        self.smudge = Some(smudge);
    }
}

/// Something different every stroke, for the random direction (not cryptographic, not seeded by
/// anything the user can see).
fn random_seed() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0x9E37_79B9_7F4A_7C15);
    let n = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
    let c = COUNTER.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed);
    (n ^ c).max(1)
}

/// A pointer jump this long is cut short rather than stamped end to end (a runaway guard).
const MAX_STAMPS_PER_SEGMENT: usize = 4096;

/// One stamp of the brush: where, how big (pixels, not yet rounded) and the fraction of the
/// opacity setting it applies.
#[derive(Clone, Copy)]
struct Dab {
    x: f64,
    y: f64,
    size: f64,
    strength: f64,
    /// How far the footprint is turned (radians, clockwise on the canvas). 0 = upright.
    angle: f64,
}

// ---- brush footprint --------------------------------------------------------------------------

/// Supersampling factor for cached masks. Four coverage samples per output pixel give soft edges
/// subpixel stability without requiring a high-resolution canvas buffer.
const MASK_SCALE: i32 = 2;
/// Biggest brush (px) whose normalized supersampled coverage mask is used.
const MASK_MAX: i32 = 1024;
/// Keep a mask at 2x the next power-of-two brush size. Pressure changes within the same size
/// bucket reuse it, while small brushes don't pay to build a full 2048² mask.
fn mask_dim(size: i32) -> i32 {
    // `next_power_of_two` is defined for unsigned integers. Brush sizes are positive here
    // (and the cached-mask caller caps them at MASK_MAX), but keep the conversion bounded
    // so an unexpectedly large value cannot wrap back to a negative i32.
    let bucket = (size.max(32) as u32).next_power_of_two();
    bucket
        .saturating_mul(MASK_SCALE as u32)
        .min(i32::MAX as u32) as i32
}

/// Coverage samples at the centres of a normalized, supersampled mask.
fn build_mask(dim: i32, roundness: f64, hardness: f64) -> Vec<u8> {
    let half = dim as f64 * 0.5;
    let mut cov = vec![0u8; dim as usize * dim as usize];
    for y in 0..dim {
        let v = (y as f64 + 0.5 - half) / half;
        for x in 0..dim {
            let u = (x as f64 + 0.5 - half) / half;
            cov[y as usize * dim as usize + x as usize] =
                (dab_coverage(u, v, roundness, hardness) * 255.0).round() as u8;
        }
    }
    cov
}

/// Bilinear mask lookup. Samples beyond the mask are transparent, which antialiases the outer
/// edge when the brush centre falls between canvas pixels.
fn sample_mask(mask: &[u8], dim: i32, x: f64, y: f64) -> u8 {
    let (x0, y0) = (x.floor() as i32, y.floor() as i32);
    let (tx, ty) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let at = |x: i32, y: i32| -> f32 {
        if x < 0 || y < 0 || x >= dim || y >= dim {
            0.0
        } else {
            mask[y as usize * dim as usize + x as usize] as f32
        }
    };
    let a = at(x0, y0);
    let b = at(x0 + 1, y0);
    let c = at(x0, y0 + 1);
    let d = at(x0 + 1, y0 + 1);
    let top = a + (b - a) * tx;
    let bottom = c + (d - c) * tx;
    (top + (bottom - top) * ty).round().clamp(0.0, 255.0) as u8
}

/// A cached supersampled coverage mask for one unturned, non-circular shape.
struct Mask {
    dim: i32,
    roundness: f64,
    hardness: f64,
    samples: Vec<u8>,
}

/// The coverage (0..=1) of one stamp over the pixels of `r` (already clipped to the canvas), row
/// by row into `out`. A circle is computed exactly from the distance to its centre, with a
/// one-pixel antialiased rim when hard, so it is right at any subpixel position and costs no
/// mask. Other shapes come from the cached mask, or (turned) from four samples per pixel.
fn coverage(st: &Style, d: &Dab, size: i32, r: IRect, mask: &mut Option<Mask>, out: &mut Vec<f32>) {
    let bw = (r.x1 - r.x0).max(0) as usize;
    let bh = (r.y1 - r.y0).max(0) as usize;
    out.clear();
    out.resize(bw * bh, 0.0);
    if bw == 0 || bh == 0 {
        return;
    }
    let half = size as f64 * 0.5;

    if !st.contour_smoothing {
        // Deliberately skip the half-pixel rim, supersampled mask and subpixel sampling. One
        // centre sample per canvas pixel keeps a fully hard contour strictly binary while still
        // preserving the brush's feather when hardness is below 100%.
        let (sin, cos) = d.angle.sin_cos();
        let turned = d.angle != 0.0;
        for y in r.y0..r.y1 {
            let start = (y - r.y0) as usize * bw;
            for i in 0..bw {
                let x = r.x0 + i as i32;
                let (dx, dy) = (x as f64 + 0.5 - d.x, y as f64 + 0.5 - d.y);
                let (u, v) = if turned {
                    ((dx * cos + dy * sin) / half, (-dx * sin + dy * cos) / half)
                } else {
                    (dx / half, dy / half)
                };
                out[start + i] = dab_coverage(u, v, st.roundness, st.hardness) as f32;
            }
        }
        return;
    }

    if st.roundness >= 1.0 {
        let hard = st.hardness >= 0.999;
        let inv = 1.0 / half;
        let soft = 1.0 / (1.0 - st.hardness.clamp(0.0, 0.999));
        for y in r.y0..r.y1 {
            let dy = y as f64 + 0.5 - d.y;
            let start = (y - r.y0) as usize * bw;
            let row = &mut out[start..start + bw];
            for (i, c) in row.iter_mut().enumerate() {
                let dx = (r.x0 + i as i32) as f64 + 0.5 - d.x;
                let dist = (dx * dx + dy * dy).sqrt();
                *c = if hard {
                    (half - dist + 0.5).clamp(0.0, 1.0) as f32
                } else {
                    soft_edge((1.0 - dist * inv) * soft) as f32
                };
            }
        }
        return;
    }

    if d.angle == 0.0 && size <= MASK_MAX {
        // The mask is stored in normalized brush coordinates, so nearby pressure sizes reuse it.
        // Size buckets keep the one-time build proportional to the brush actually being used.
        let dim = mask_dim(size);
        let stale = mask.as_ref().map_or(true, |m| {
            m.dim != dim || m.roundness != st.roundness || m.hardness != st.hardness
        });
        if stale {
            *mask = Some(Mask {
                dim,
                roundness: st.roundness,
                hardness: st.hardness,
                samples: build_mask(dim, st.roundness, st.hardness),
            });
        }
        if let Some(m) = mask.as_ref() {
            let scale = m.dim as f64 / size as f64;
            let centre = m.dim as f64 * 0.5 - 0.5;
            for y in r.y0..r.y1 {
                let my = (y as f64 + 0.5 - d.y) * scale + centre;
                let start = (y - r.y0) as usize * bw;
                for i in 0..bw {
                    let mx = ((r.x0 + i as i32) as f64 + 0.5 - d.x) * scale + centre;
                    out[start + i] = sample_mask(&m.samples, m.dim, mx, my) as f32 * (1.0 / 255.0);
                }
            }
            return;
        }
    }

    // Turned or very large: four subpixel samples per pixel.
    let (sin, cos) = d.angle.sin_cos();
    let turned = d.angle != 0.0;
    for y in r.y0..r.y1 {
        let start = (y - r.y0) as usize * bw;
        for i in 0..bw {
            let x = r.x0 + i as i32;
            let mut sum = 0.0;
            for oy in [0.25, 0.75] {
                for ox in [0.25, 0.75] {
                    let (dx, dy) = (x as f64 + ox - d.x, y as f64 + oy - d.y);
                    let (u, v) = if turned {
                        ((dx * cos + dy * sin) / half, (-dx * sin + dy * cos) / half)
                    } else {
                        (dx / half, dy / half)
                    };
                    sum += dab_coverage(u, v, st.roundness, st.hardness) * 0.25;
                }
            }
            out[start + i] = sum as f32;
        }
    }
}

/// The canvas pixels a dab can touch (clipped to a `w` x `h` canvas), or None if none.
fn dab_rect(d: &Dab, size: i32, w: i32, h: i32) -> Option<IRect> {
    let half = size as f64 * 0.5;
    let (sin, cos) = d.angle.sin_cos();
    let (x0, y0, x1, y1) = if d.angle != 0.0 {
        let e = half * (cos.abs() + sin.abs());
        ((d.x - e).floor() as i32, (d.y - e).floor() as i32, (d.x + e).ceil() as i32, (d.y + e).ceil() as i32)
    } else {
        let (left, top) = (d.x - half, d.y - half);
        (left.floor() as i32, top.floor() as i32, (left + size as f64).ceil() as i32, (top + size as f64).ceil() as i32)
    };
    let r = IRect { x0: x0.max(0), y0: y0.max(0), x1: x1.min(w), y1: y1.min(h) };
    (r.x0 < r.x1 && r.y0 < r.y1).then_some(r)
}

fn rect_area(r: &IRect) -> i64 {
    (r.x1 - r.x0).max(0) as i64 * (r.y1 - r.y0).max(0) as i64
}

// ---- the dab engine ---------------------------------------------------------------------------

/// The dab engine (see the module notes).
struct Dabs {
    w: i32,
    h: i32,
    /// Canvas size in tiles.
    tw: i32,
    /// The stroke alpha (0..=65535) of every pixel, in tiles of `TILE` x `TILE`, allocated where
    /// the stroke goes.
    acc: Vec<Option<Box<[u16]>>>,
    last: Option<Dab>,
    /// Distance along the path from the last stamp to where the next one goes.
    remain: f64,
    mask: Option<Mask>,
    /// Per-stamp build-up table: `1 - (1 - a)^k` for `a` in 0..=1 (1024 steps).
    flow_lut: Vec<f32>,
    /// Bits of the spacing `flow_lut` was made for.
    lut_key: u64,
    /// Follow-the-stroke direction: the angle the footprint has now, and whether the stroke has
    /// moved far enough yet to have one.
    heading: f64,
    has_heading: bool,
    /// State of the random direction's generator.
    rng: u64,
    // Scratch, reused so a stamp allocates nothing.
    cov: Vec<f32>,
    alpha: Vec<f32>,
    row_span: Vec<(i32, i32)>,
    base: Vec<u32>,
    out: Vec<u32>,
    /// Canvas height in tiles.
    th: i32,
    /// Per-stroke GPU engine (device and masks are shared process-wide; stroke alpha lives here).
    gpu: Option<crate::gpu::GpuBrushEngine>,
    /// Hand GPU results to the canvas on the GPU too (see `Stroke::set_gpu_capture`).
    gpu_capture: bool,
    /// Set after a GPU failure: the rest of the stroke stays on the CPU kernels.
    gpu_failed: bool,
    /// Dabs generated so far and not yet stamped.
    batch: Vec<Dab>,
    /// While true, `add` only queues dabs; `flush` stamps them (see `Stroke::begin_batch`).
    defer: bool,
    /// Reused planning/upload scratch for the GPU path.
    gpu_kept: Vec<(IRect, i32, Dab)>,
    gpu_dabs: Vec<crate::gpu::GpuDab>,
    gpu_chunks: Vec<crate::gpu::Chunk>,
    gpu_tile: Vec<u32>,
}

/// Distance between stamps (px).
fn spacing_px(st: &Style, size: f64) -> f64 {
    (st.spacing * size).max(0.5)
}

impl Dabs {
    fn new(w: i32, h: i32) -> Self {
        let tw = (w + TILE - 1) / TILE;
        let th = (h + TILE - 1) / TILE;
        Dabs {
            w,
            h,
            tw,
            acc: (0..(tw.max(0) * th.max(0))).map(|_| None).collect(),
            last: None,
            remain: 0.0,
            mask: None,
            flow_lut: Vec::new(),
            lut_key: 0,
            heading: 0.0,
            has_heading: false,
            rng: random_seed(),
            cov: Vec::new(),
            alpha: Vec::new(),
            row_span: Vec::new(),
            base: Vec::new(),
            out: Vec::new(),
            th,
            gpu: None,
            gpu_capture: false,
            gpu_failed: false,
            batch: Vec::new(),
            defer: false,
            gpu_kept: Vec::new(),
            gpu_dabs: Vec::new(),
            gpu_chunks: Vec::new(),
            gpu_tile: Vec::new(),
        }
    }

    /// A random angle in 0..TAU (xorshift64*: plenty for a brush, and nothing to depend on).
    fn random_angle(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11; // 53 random bits
        r as f64 / (1u64 << 53) as f64 * std::f64::consts::TAU
    }

    /// Turn the heading towards the way the pen just moved (smoothed, so pixel jitter does not
    /// make the footprint tremble). Moves under a pixel are ignored: they have no direction.
    fn follow(&mut self, dx: f64, dy: f64) {
        if dx.hypot(dy) < 1.0 {
            return;
        }
        let target = dy.atan2(dx);
        if !self.has_heading {
            self.heading = target;
            self.has_heading = true;
            return;
        }
        let mut delta = target - self.heading;
        while delta > std::f64::consts::PI { delta -= std::f64::consts::TAU; }
        while delta < -std::f64::consts::PI { delta += std::f64::consts::TAU; }
        self.heading += delta * 0.5;
    }

    fn add(&mut self, doc: &mut Doc, st: &Style, x: f64, y: f64, pressure: f64) {
        let turns = st.turns();
        let cur = Dab { x, y, size: st.width(pressure).max(1.0), strength: st.opacity_factor(pressure), angle: 0.0 };
        let Some(prev) = self.last else {
            // (The very first stamp has no direction to follow yet: it is upright, or random.)
            let angle = if turns && st.direction == BrushDirection::Random { self.random_angle() } else { 0.0 };
            let cur = Dab { angle, ..cur };
            self.batch.push(cur);
            self.last = Some(cur);
            self.remain = spacing_px(st, cur.size);
            if !self.defer {
                self.flush(doc, st);
            }
            return;
        };
        let dist = (cur.x - prev.x).hypot(cur.y - prev.y);
        if dist < 1e-3 {
            // No movement. The brush may still have grown (more pressure, a resize mid-stroke):
            // stamp it again where it is, at once. A smaller or lighter brush changes nothing
            // (it lies inside what is already down); the next real move starts from `prev`.
            let grew = brush_px(cur.size) > brush_px(prev.size) || cur.strength > prev.strength + 1e-3;
            if grew {
                let dab = Dab { size: cur.size.max(prev.size), strength: cur.strength.max(prev.strength), ..prev };
                self.batch.push(dab);
                self.last = Some(dab);
                if !self.defer {
                    self.flush(doc, st);
                }
            }
            return;
        }
        if turns && st.direction == BrushDirection::Follow {
            self.follow(cur.x - prev.x, cur.y - prev.y);
        }
        // Stamps go at exact distances along the path: `at` is how far along this segment the
        // next one is, and what is left over carries into the next segment.
        let mut at = self.remain;
        let mut count = 0;
        while at <= dist && count < MAX_STAMPS_PER_SEGMENT {
            let t = at / dist;
            let lerp = |a: f64, b: f64| a + (b - a) * t;
            let size = lerp(prev.size, cur.size);
            let angle = match (turns, st.direction) {
                (true, BrushDirection::Random) => self.random_angle(),
                (true, BrushDirection::Follow) => self.heading,
                _ => 0.0,
            };
            let dab = Dab { x: lerp(prev.x, cur.x), y: lerp(prev.y, cur.y), size, strength: lerp(prev.strength, cur.strength), angle };
            self.batch.push(dab);
            at += spacing_px(st, size);
            count += 1;
        }
        self.remain = if count >= MAX_STAMPS_PER_SEGMENT { spacing_px(st, cur.size) } else { at - dist };
        self.last = Some(cur);
        if !self.defer {
            self.flush(doc, st);
        }
    }

    /// Stamp the queued dabs (nothing happens when none are queued).
    fn flush(&mut self, doc: &mut Doc, st: &Style) {
        if self.batch.is_empty() {
            return;
        }
        let mut batch = std::mem::take(&mut self.batch);
        self.stamp_batch(doc, st, &batch);
        batch.clear();
        self.batch = batch;
    }

    /// Stamp a run of dabs: on the GPU when a device is ready and the brush is large, otherwise
    /// (or if the device fails) with the reference CPU kernel.
    ///
    /// Once a stroke owns a GPU engine, every later dab goes to it whatever its size: the stroke
    /// alpha then lives on the GPU only, so mixing in CPU stamps would let the two diverge. A
    /// stroke that starts small and grows is seeded from the CPU alpha tile by tile.
    fn stamp_batch(&mut self, doc: &mut Doc, st: &Style, dabs: &[Dab]) {
        if dabs.is_empty() {
            return;
        }
        if self.gpu.is_none()
            && !self.gpu_failed
            && crate::gpu::is_ready()
            && dabs.iter().any(|d| d.strength > 0.0 && brush_px(d.size) >= crate::gpu::min_gpu_brush_size())
        {
            self.gpu = crate::gpu::GpuBrushEngine::try_new(self.tw as u32, self.th as u32);
            if let Some(engine) = self.gpu.as_mut() {
                engine.set_capture(self.gpu_capture);
            }
        }
        if self.gpu.is_some() && self.stamp_gpu(doc, st, dabs) {
            return;
        }
        // Compatibility path (small brushes, no device, or a GPU failure): the reference kernel
        // with all existing shape, flow, blend and dithering behaviour.
        for &dab in dabs {
            self.stamp_cpu(doc, st, dab);
        }
    }

    fn has_pending(&self) -> bool {
        self.gpu.as_ref().is_some_and(|g| g.in_flight() > 0)
    }

    /// Write finished GPU results into the document (see `gpu::Collect`). Returns true if any
    /// pixel changed. If the device fails while collecting, the stroke carries on on the CPU.
    fn collect(&mut self, doc: &mut Doc, mode: crate::gpu::Collect) -> bool {
        let Some(mut engine) = self.gpu.take() else { return false };
        let mut wrote = false;
        let result = engine.collect(mode, &mut |rect: &IRect, painted: &[u32], spans: &[u32]| {
            wrote |= write_back_spans(doc, rect, painted, spans);
        });
        match result {
            Ok(()) => self.gpu = Some(engine),
            Err(()) => self.abandon_gpu(doc, engine),
        }
        wrote
    }

    /// The device failed: bring the stroke alpha home into the CPU accumulator and stay on the
    /// CPU kernels for the rest of the stroke.
    fn abandon_gpu(&mut self, doc: &mut Doc, mut engine: crate::gpu::GpuBrushEngine) {
        // Results that did come back are older than anything the CPU stamps from here on: put
        // them in the picture first, so they can never overwrite newer rows afterwards.
        let _ = engine.collect(crate::gpu::Collect::All, &mut |rect: &IRect, painted: &[u32], spans: &[u32]| {
            write_back_spans(doc, rect, painted, spans);
        });
        let tile_px = (TILE * TILE) as usize;
        if let Ok(tiles) = engine.download_alpha() {
            for (tile, words) in tiles {
                let acc = self.acc[tile].get_or_insert_with(|| vec![0u16; tile_px].into_boxed_slice());
                for (slot, &v) in acc.iter_mut().zip(&words) {
                    *slot = (*slot).max(v.min(65535) as u16);
                }
            }
        }
        self.gpu_failed = true;
    }

    /// The GPU path. Returns false (with the engine dropped and the stroke alpha recovered into
    /// the CPU accumulator) if anything on the device failed; the caller then stamps on the CPU.
    ///
    /// Per call the CPU does work proportional to what is new: it uploads the tiles this stroke
    /// has not touched yet (once each), plans compact chunks, queues them on the device and
    /// writes back only the spans of pixels whose alpha rose. No per-pixel CPU loop over the
    /// brush footprint remains, and no wait for the device: the pixels of a submit are written
    /// when its readback completes (a later call, `Stroke::poll`, or `Stroke::finish`).
    fn stamp_gpu(&mut self, doc: &mut Doc, st: &Style, dabs: &[Dab]) -> bool {
        let Some(mut engine) = self.gpu.take() else { return false };

        // The flow response curve is shared by the whole batch.
        let flow = st.flow.clamp(0.01, 1.0) as f32;
        if flow < 1.0 && (self.lut_key != st.spacing.to_bits() || self.flow_lut.is_empty()) {
            let k = (st.spacing / DEFAULT_SPACING).clamp(0.25, 25.0);
            self.flow_lut = (0..1024).map(|i| (1.0 - (1.0 - i as f64 / 1023.0).powf(k)) as f32).collect();
            self.lut_key = st.spacing.to_bits();
        }

        // Footprints (clipped to the canvas) and the mask each dab needs. The GPU generates and
        // caches masks itself; only the bucket (resolution) matters here.
        let (w, h) = (self.w, self.h);
        self.gpu_kept.clear();
        let (mut ox, mut oy) = (i32::MAX, i32::MAX);
        for d in dabs.iter().filter(|d| d.strength > 0.0) {
            let size = brush_px(d.size);
            let Some(rect) = dab_rect(d, size, w, h) else { continue };
            let mask = if st.contour_smoothing && st.roundness < 1.0 && d.angle == 0.0 && size <= MASK_MAX { mask_dim(size) } else { 0 };
            ox = ox.min(rect.x0);
            oy = oy.min(rect.y0);
            self.gpu_kept.push((rect, mask, *d));
        }
        if self.gpu_kept.is_empty() {
            self.gpu = Some(engine);
            return true;
        }
        self.gpu_dabs.clear();
        for (_, _, d) in &self.gpu_kept {
            self.gpu_dabs.push(crate::gpu::GpuDab::new(
                d.x - ox as f64,
                d.y - oy as f64,
                brush_px(d.size),
                d.angle,
                d.strength,
            ));
        }

        // Group consecutive dabs into compact chunks. A long pointer jump would otherwise be one
        // huge, mostly empty bounding box; a chunk may not mix mask resolutions; a chunk holds at
        // most MAX_GPU_DABS dabs; and a chunk taller than the pixel budget is cut into bands.
        self.gpu_chunks.clear();
        let mut start = 0;
        while start < self.gpu_kept.len() {
            let (mut rect, mut mask, _) = self.gpu_kept[start];
            let mut biggest = rect_area(&rect);
            let mut end = start + 1;
            while end < self.gpu_kept.len() && end - start < crate::gpu::MAX_GPU_DABS {
                let (next, next_mask, _) = self.gpu_kept[end];
                if mask != 0 && next_mask != 0 && mask != next_mask {
                    break;
                }
                let single = rect_area(&next).max(biggest);
                let merged = IRect {
                    x0: rect.x0.min(next.x0),
                    y0: rect.y0.min(next.y0),
                    x1: rect.x1.max(next.x1),
                    y1: rect.y1.max(next.y1),
                };
                if rect_area(&merged) > single * 2 + 4096 {
                    break;
                }
                rect = merged;
                biggest = single;
                if mask == 0 {
                    mask = next_mask;
                }
                end += 1;
            }
            let width = (rect.x1 - rect.x0).max(1) as usize;
            let rows = (crate::gpu::MAX_GPU_PIXELS / width).max(1) as i32;
            let mut y = rect.y0;
            while y < rect.y1 {
                let y1 = y.saturating_add(rows).min(rect.y1);
                self.gpu_chunks.push(crate::gpu::Chunk {
                    rect: IRect { x0: rect.x0, y0: y, x1: rect.x1, y1 },
                    dabs: start..end,
                    mask_dim: mask,
                });
                y = y1;
            }
            start = end;
        }

        // Make every tile under the chunks resident. A tile is uploaded once per stroke: its
        // pre-stroke pixels, and the stroke alpha if an earlier CPU stamp already built some.
        let tw = self.tw;
        let tile_px = (TILE * TILE) as usize;
        let mut failed = false;
        'resident: for chunk in &self.gpu_chunks {
            let r = chunk.rect;
            for ty in r.y0 / TILE..=(r.y1 - 1) / TILE {
                for tx in r.x0 / TILE..=(r.x1 - 1) / TILE {
                    let tile = (ty * tw + tx) as usize;
                    if engine.is_resident(tile) {
                        continue;
                    }
                    self.gpu_tile.resize(tile_px, 0);
                    for ly in 0..TILE {
                        let from = (ly * TILE) as usize;
                        doc.read_row(ty * TILE + ly, tx * TILE, &mut self.gpu_tile[from..from + TILE as usize], true);
                    }
                    let seed = self.acc[tile].as_deref();
                    if engine.upload_tile(tile, &self.gpu_tile, seed).is_err() {
                        failed = true;
                        break 'resident;
                    }
                }
            }
        }

        let result = if failed {
            Err(())
        } else {
            // Queues the work. Whatever earlier submits have finished meanwhile is written back
            // too (oldest first); the rest arrives through `collect`.
            let mut visit = |rect: &IRect, painted: &[u32], spans: &[u32]| {
                write_back_spans(doc, rect, painted, spans);
            };
            engine.run((ox, oy), &self.gpu_dabs, &self.gpu_chunks, st, &self.flow_lut, &mut visit)
        };

        match result {
            Ok(()) => {
                self.gpu = Some(engine);
                true
            }
            Err(()) => {
                // Bring the stroke alpha home so the CPU kernels continue seamlessly, then give
                // up on the device for the rest of this stroke.
                self.abandon_gpu(doc, engine);
                false
            }
        }
    }

    fn stamp_cpu(&mut self, doc: &mut Doc, st: &Style, d: Dab) {
        let size = brush_px(d.size);
        let half = size as f64 * 0.5;
        let strength = d.strength.clamp(0.0, 1.0) as f32;
        if strength <= 0.0 {
            return;
        }
        let (sin, cos) = d.angle.sin_cos();
        // The pixel bounds include fractional edge pixels. A turned square extends further by
        // half * (|cos| + |sin|); its individual coverage is sampled in the brush's own axes.
        let (bx0, by0, bx1, by1) = if d.angle != 0.0 {
            let e = half * (cos.abs() + sin.abs());
            ((d.x - e).floor() as i32, (d.y - e).floor() as i32, (d.x + e).ceil() as i32, (d.y + e).ceil() as i32)
        } else {
            let (left, top) = (d.x - half, d.y - half);
            (left.floor() as i32, top.floor() as i32, (left + size as f64).ceil() as i32, (top + size as f64).ceil() as i32)
        };
        let r = IRect { x0: bx0.max(0), y0: by0.max(0), x1: bx1.min(self.w), y1: by1.min(self.h) };
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return;
        }
        let bw = (r.x1 - r.x0) as usize;
        let bh = (r.y1 - r.y0) as usize;

        let mut cov = std::mem::take(&mut self.cov);
        coverage(st, &d, size, r, &mut self.mask, &mut cov);

        // Raise the stroke alpha under the stamp, remembering what changed on each row.
        let flow = st.flow.clamp(0.01, 1.0) as f32;
        if flow < 1.0 && (self.lut_key != st.spacing.to_bits() || self.flow_lut.is_empty()) {
            // Closer stamps overlap more, so each is scaled to keep the build-up per distance
            // the same whatever the spacing.
            let k = (st.spacing / DEFAULT_SPACING).clamp(0.25, 25.0);
            self.flow_lut = (0..1024).map(|i| (1.0 - (1.0 - i as f64 / 1023.0).powf(k)) as f32).collect();
            self.lut_key = st.spacing.to_bits();
        }
        let mut alpha = std::mem::take(&mut self.alpha);
        alpha.clear();
        alpha.resize(bw * bh, 0.0);
        let mut spans = std::mem::take(&mut self.row_span);
        spans.clear();
        spans.resize(bh, (i32::MAX, i32::MIN));
        let inv = 1.0 / 65535.0;
        let tw = self.tw;
        for y in r.y0..r.y1 {
            let ry = (y - r.y0) as usize;
            let mut x = r.x0;
            while x < r.x1 {
                let tx = x / TILE;
                let seg_end = r.x1.min((tx + 1) * TILE);
                let tile = self.acc[((y / TILE) * tw + tx) as usize]
                    .get_or_insert_with(|| vec![0u16; (TILE * TILE) as usize].into_boxed_slice());
                let row0 = ((y % TILE) * TILE) as usize;
                for xx in x..seg_end {
                    let i = ry * bw + (xx - r.x0) as usize;
                    let slot = &mut tile[row0 + (xx % TILE) as usize];
                    let old = *slot as f32 * inv;
                    let c = cov[i];
                    let mut now = old;
                    if c > 0.0 {
                        let af = (c * strength).min(1.0) * flow;
                        let amax = old.max(af);
                        let raised = if flow >= 1.0 {
                            amax
                        } else {
                            let ak = self.flow_lut[(af * 1023.0 + 0.5) as usize];
                            let built = old + ak * (1.0 - old);
                            amax + (built - amax) * (1.0 - flow)
                        };
                        let q = (raised.min(1.0) * 65535.0 + 0.5) as u16;
                        if q > *slot {
                            *slot = q;
                            now = q as f32 * inv;
                            let s = &mut spans[ry];
                            s.0 = s.0.min(xx);
                            s.1 = s.1.max(xx + 1);
                        }
                    }
                    alpha[i] = now;
                }
                x = seg_end;
            }
        }

        // Repaint what changed, from the pixels the stroke started on.
        let paint = Paint::new(st.paint_mode, st.pixel, st.direct);
        let opacity = st.alpha as f32 / 255.0;
        let mut base = std::mem::take(&mut self.base);
        let mut out = std::mem::take(&mut self.out);
        for y in r.y0..r.y1 {
            let ry = (y - r.y0) as usize;
            let (xa, xb) = spans[ry];
            if xa >= xb {
                continue;
            }
            let n = (xb - xa) as usize;
            base.clear();
            base.resize(n, 0);
            doc.read_row(y, xa, &mut base, true);
            let from = ry * bw + (xa - r.x0) as usize;
            out.clear();
            for i in 0..n {
                let a = alpha[from + i] * opacity;
                out.push(if a < 0.001 { base[i] } else { pack(paint.over(base[i], a)) });
            }
            doc.write_row(y, xa, &out);
        }
        self.cov = cov;
        self.alpha = alpha;
        self.row_span = spans;
        self.base = base;
        self.out = out;
    }
}

/// Write the rows one GPU chunk changed back into the document. `spans` holds, per row of `rect`,
/// `[~min_x, max_x + 1]` relative to the rectangle (0 = nothing changed there). Returns true if
/// any row was written.
fn write_back_spans(doc: &mut Doc, rect: &IRect, painted: &[u32], spans: &[u32]) -> bool {
    let bw = (rect.x1 - rect.x0) as usize;
    let mut wrote = false;
    for ry in 0..(rect.y1 - rect.y0) as usize {
        let (lo, hi) = (spans[ry * 2], spans[ry * 2 + 1]);
        if lo == 0 || hi == 0 {
            continue;
        }
        let xa = rect.x0 + (u32::MAX - lo) as i32;
        let xb = rect.x0 + hi as i32;
        if xb <= xa {
            continue;
        }
        let from = ry * bw + (xa - rect.x0) as usize;
        doc.write_row(rect.y0 + ry as i32, xa, &painted[from..from + (xb - xa) as usize]);
        wrote = true;
    }
    wrote
}

// ---- the Blend tool ---------------------------------------------------------------------------

/// The GPU engine reads back the union of a group of stamps; groups stay under this many pixels
/// (or a couple of brush areas, for brushes so big that one stamp is already over it).
const GPU_GROUP_AREA: i64 = 4_000_000;

thread_local! {
    /// Tests pick the engine explicitly (`Some(true)` = GPU if a device exists, `Some(false)` = CPU);
    /// otherwise tests always run the CPU reference and the app uses the GPU when it can.
    static GPU_BLEND: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Should a Blend stroke with a brush of `size` px run on the GPU? Set `INKU_BLEND_CPU=1` to force
/// the CPU engine (for comparing, or for debugging a driver).
fn gpu_blend_wanted(size: i32) -> bool {
    if let Some(forced) = GPU_BLEND.with(|c| c.get()) {
        return forced && crate::gpu::is_ready();
    }
    if cfg!(test) {
        return false;
    }
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var_os("INKU_BLEND_CPU").is_some_and(|v| v != "0"));
    !off && size >= crate::gpu::min_gpu_brush_size() && crate::gpu::is_ready()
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
const SMUDGE_MAX_GPU: i32 = 4096;

/// Rows below this many pixels are processed on one thread: waking the pool would cost more.
const PARALLEL_MIN_AREA: usize = 24 * 1024;

/// The carried paint is kept on a grid of at most about this many cells across, however big the
/// brush: small brushes keep every pixel, big ones carry a coarser (and cheaper) picture. The GPU
/// can afford a much finer grid, so big brushes keep their detail when smearing (like Krita's
/// full-resolution smudge) instead of turning into a blurry, blocky copy.
const GRID_TARGET_CPU: i32 = 160;
const GRID_TARGET_GPU: i32 = 384;
const _: () = assert!((GRID_TARGET_GPU + 2) as u32 <= crate::gpu_smudge::MAX_G);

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

/// Soften blur radius (px) for a brush of `size` px: proportional to the brush, so a big soften
/// brush blurs as much (relative to its size) as a small one, instead of stopping at a few pixels.
fn soften_radius_for(size: i32) -> usize {
    ((size as f64 * SOFTEN_RADIUS_PER_PX).round() as usize).clamp(1, SOFTEN_RADIUS_MAX)
}
const SOFTEN_RADIUS_PER_PX: f64 = 0.07;
const SOFTEN_RADIUS_MAX: usize = 64;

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
fn smear_step(size: i32) -> f64 {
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

/// A box blur along the rows of a `w` x `h` picture (radius `r`, clamped at its edges), with a
/// running sum: the cost does not depend on the radius.
fn box_h(src: &[[f32; 4]], w: usize, h: usize, r: usize, dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let inv = 1.0 / (2 * r + 1) as f32;
    let (last, ri) = (w as isize - 1, r as isize);
    for y in 0..h {
        let row = &src[y * w..(y + 1) * w];
        let out = &mut dst[y * w..(y + 1) * w];
        let mut sum = [0.0f32; 4];
        for k in -ri..=ri {
            let p = row[k.clamp(0, last) as usize];
            for c in 0..4 {
                sum[c] += p[c];
            }
        }
        for x in 0..w {
            for c in 0..4 {
                out[x][c] = sum[c] * inv;
            }
            let add = row[(x as isize + ri + 1).clamp(0, last) as usize];
            let sub = row[(x as isize - ri).clamp(0, last) as usize];
            for c in 0..4 {
                sum[c] += add[c] - sub[c];
            }
        }
    }
}

/// `box_h` down the columns (one running sum per column, walking the rows in order so memory is
/// read sequentially).
fn box_v(src: &[[f32; 4]], w: usize, h: usize, r: usize, dst: &mut Vec<[f32; 4]>) {
    dst.clear();
    dst.resize(w * h, [0.0; 4]);
    let inv = 1.0 / (2 * r + 1) as f32;
    let (last, ri) = (h as isize - 1, r as isize);
    let mut sums = vec![[0.0f32; 4]; w];
    for k in -ri..=ri {
        let y = k.clamp(0, last) as usize;
        for x in 0..w {
            for c in 0..4 {
                sums[x][c] += src[y * w + x][c];
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            for c in 0..4 {
                dst[y * w + x][c] = sums[x][c] * inv;
            }
        }
        let add = (y as isize + ri + 1).clamp(0, last) as usize;
        let sub = (y as isize - ri).clamp(0, last) as usize;
        for x in 0..w {
            for c in 0..4 {
                sums[x][c] += src[add * w + x][c] - src[sub * w + x][c];
            }
        }
    }
}

/// What the Blend tool remembers about a pixel it wrote: the byte pixel it stored, and how far
/// the exact value it meant to store was from it (in 1/127 of a level, per channel).
#[derive(Clone, Copy, Default)]
struct Left {
    px: u32,
    err: [i8; 4],
}

/// Scale of `Left::err`: +-127 is a whole level.
const ERR_SCALE: f32 = 127.0;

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

/// Round an exact premultiplied value to the nearest byte pixel (plain rounding, nothing random)
/// and report what the rounding left over. Colour is never above alpha.
#[inline]
fn quantize(v: [f32; 4]) -> Left {
    let a = (v[3] + 0.5).floor().clamp(0.0, 255.0);
    let mut px = [0u8; 4];
    let mut err = [0i8; 4];
    for k in 0..3 {
        let c = (v[k] + 0.5).floor().clamp(0.0, a);
        px[k] = c as u8;
        err[k] = ((v[k] - c) * ERR_SCALE).round().clamp(-ERR_SCALE, ERR_SCALE) as i8;
    }
    px[3] = a as u8;
    err[3] = ((v[3] - a) * ERR_SCALE).round().clamp(-ERR_SCALE, ERR_SCALE) as i8;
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
struct Smudge {
    kind: SmudgeKind,
    space: MixSpace,
    size: i32,
    /// About how many cells across the carried paint may have (depends on the engine).
    grid_target: i32,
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
    cell_key: (i32, i32, u64, u64),
    // Scratch, reused so a pointer movement allocates (almost) nothing.
    pts: Vec<(f64, f64)>,
    cov: Vec<f32>,
    rows: Vec<u32>,
    work: Vec<[f32; 4]>,
    tmp: Vec<[f32; 4]>,
    tmp2: Vec<[f32; 4]>,
    blurred: Vec<[f32; 4]>,
    exact: Vec<[f32; 4]>,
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
    fn new(doc: &Doc, x: f64, y: f64, size: i32, st: &Style) -> Smudge {
        let gpu = if gpu_blend_wanted(size) { SmudgeGpu::try_new(doc) } else { None };
        let (size, grid_target) =
            if gpu.is_some() { (size.min(SMUDGE_MAX_GPU), GRID_TARGET_GPU) } else { (size.min(SMUDGE_MAX_CPU), GRID_TARGET_CPU) };
        let cell = cell_for(size, grid_target);
        let mut s = Smudge {
            kind: st.smudge,
            space: st.mix_space,
            size,
            grid_target,
            cell,
            g: grid_dim(size, cell),
            carry: Vec::new(),
            needs_pickup: false,
            pickup_travel: 0.0,
            canvas: (doc.width(), doc.height()),
            pos: (x, y),
            remain: (size as f64 * st.spacing).max(1.0),
            last: (x, y),
            left: Leftovers::new(doc.width(), doc.height()),
            mask: None,
            cell_mask: Vec::new(),
            cell_key: (0, 0, 0, 0),
            pts: Vec::new(),
            cov: Vec::new(),
            rows: Vec::new(),
            work: Vec::new(),
            tmp: Vec::new(),
            tmp2: Vec::new(),
            blurred: Vec::new(),
            exact: Vec::new(),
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
            s.pick_up(doc, x, y);
        }
        s
    }

    /// The biggest brush the engine this stroke runs on can take.
    fn max_size(&self) -> i32 {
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
    fn retune(&mut self, size: i32, st: &Style) {
        if st.smudge != self.kind || st.mix_space != self.space {
            self.kind = st.smudge;
            self.space = st.mix_space;
            self.size = size;
            self.cell = cell_for(size, self.grid_target);
            self.g = grid_dim(size, self.cell);
            self.reset_carry();
            self.needs_pickup = true;
            self.pickup_travel = 0.0;
            return;
        }
        if size == self.size {
            return;
        }
        let new_cell = cell_for(size, self.grid_target);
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
            for j in 0..new_g {
                let oy = (j as f64 + 0.5 - new_g as f64 * 0.5) * new_cell as f64;
                let v = oy / old_cell + old_g as f64 * 0.5 - 0.5;
                for i in 0..new_g {
                    let ox = (i as f64 + 0.5 - new_g as f64 * 0.5) * new_cell as f64;
                    let u = ox / old_cell + old_g as f64 * 0.5 - 0.5;
                    carry[j * new_g + i] = sample_img(&self.carry, old_g, old_g, u, v);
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
            SmudgeKind::Soften => self.soften_radius() as i32 + 1,
            _ => self.cell + 2,
        }
    }

    /// The region read for a footprint (or the union of several).
    fn region_for(&self, fp: IRect) -> IRect {
        let m = self.margin();
        let (w, h) = self.canvas;
        IRect { x0: (fp.x0 - m).max(0), y0: (fp.y0 - m).max(0), x1: (fp.x1 + m).min(w), y1: (fp.y1 + m).min(h) }
    }

    /// Blur radius (px) of a soften stamp: bigger brushes blur wider.
    fn soften_radius(&self) -> usize {
        soften_radius_for(self.size)
    }

    fn ensure_cell_mask(&mut self, st: &Style) {
        let key = (self.size, self.cell, st.roundness.to_bits(), st.hardness.to_bits());
        if self.cell_key == key && self.cell_mask.len() == self.g * self.g {
            return;
        }
        let (g, cellf, half) = (self.g, self.cell as f64, self.size as f64 * 0.5);
        self.cell_mask.clear();
        for j in 0..g {
            let ry = ((j as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
            for i in 0..g {
                let rx = ((i as f64 + 0.5) - g as f64 * 0.5) * cellf / half;
                self.cell_mask.push(dab_coverage(rx, ry, st.roundness, st.hardness) as f32);
            }
        }
        self.cell_key = key;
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
        let taps = (self.cell as usize).clamp(1, 2);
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
                let under = tap_avg(&self.work, rw, rh, rg, cx, cy, cellf, taps);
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
    fn pick_up(&mut self, doc: &Doc, x: f64, y: f64) {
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
            return;
        }
        let (g, cellf) = (self.g, self.cell as f64);
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let (gl, gt) = grid_origin(x, y, g, self.cell);
        let taps = (self.cell as usize).clamp(1, 2);
        for j in 0..g {
            let cy = gt + (j as f64 + 0.5) * cellf;
            for i in 0..g {
                let cx = gl + (i as f64 + 0.5) * cellf;
                self.carry[j * g + i] = tap_avg(&self.work, rw, rh, rg, cx, cy, cellf, taps);
            }
        }
    }

    /// Lay down the stamps `pts` (canvas positions, in order). `strength` is the opacity setting
    /// (0..=1) and `e` the stamp spacing in brush sizes.
    fn run(&mut self, doc: &mut Doc, st: &Style, pts: &[(f64, f64)], strength: f32, e: f64) {
        if self.gpu.is_some() {
            self.run_gpu(doc, st, pts, strength, e);
            return;
        }
        let mut start = 0;
        if self.needs_pickup {
            let Some(&(x, y)) = pts.first() else { return };
            self.ensure_cell_mask(st);
            self.pick_up(&*doc, x, y);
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
            SmudgeKind::Soften => self.soften_radius() as i32 + 1,
            _ => 2 * self.cell + 3,
        };
        let (w, h) = self.canvas;
        IRect { x0: (fp.x0 - m).max(0), y0: (fp.y0 - m).max(0), x1: (fp.x1 + m).min(w), y1: (fp.y1 + m).min(h) }
    }

    fn base_stamp(&self, st: &Style, x: f64, y: f64, fp: IRect, strength: f32, e: f64) -> GpuStamp {
        let mut s = GpuStamp::zeroed();
        s.pos = [x as f32, y as f32, 0.0, 0.0];
        let (ox, oy) = grid_origin(x, y, self.g, self.cell);
        s.org = [ox as f32, oy as f32, ox as f32, oy as f32];
        s.fp = [fp.x0, fp.y0, fp.x1, fp.y1];
        s.shape = [self.size as f32, st.roundness as f32, st.hardness as f32, strength];
        s.amounts[0] = e as f32;
        s.grid = [self.cell as u32, self.g as u32, kind_code(self.kind), space_code(self.space)];
        s
    }

    /// The GPU version of `pick_up`: the job that fills the carried paint from the canvas under a
    /// brush centred on (x, y). Nothing is painted.
    fn gpu_pick_up(&mut self, st: &Style, x: f64, y: f64, strength: f32, e: f64) -> Option<Job> {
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
        stamp.misc[1] = FLAG_INIT;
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

    /// One stamp as a GPU job: the same bookkeeping as `stamp` (how far the brush has moved, how
    /// much paint is exchanged), none of the pixel work.
    fn plan_stamp(&mut self, st: &Style, x: f64, y: f64, strength: f32, e: f64) -> Option<Job> {
        let Some(fp) = self.footprint(x, y) else {
            self.last = (x, y);
            return None;
        };
        let (mdx, mdy) = (x - self.last.0, y - self.last.1);
        let prev = grid_origin(self.last.0, self.last.1, self.g, self.cell);
        self.last = (x, y);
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
        let share = carry_share(st.pickup, st.length, pickup_travel);
        let colour = colour_share(st.colour, pickup_travel);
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
                let r = self.soften_radius() as i32;
                let (w, h) = self.canvas;
                stamp.sb = [(fp.x0 - r).max(0), (fp.y0 - r).max(0), (fp.x1 + r).min(w), (fp.y1 + r).min(h)];
                stamp.extra[3] = r as f32;
                ops |= OP_SOFTEN;
            }
        }
        Some(Job { stamp, ops, read: self.gpu_read_region(fp) })
    }

    /// Plan every stamp of a pointer movement and run them on the device, a few thousand pixels of
    /// readback at a time. If anything on the device fails the stroke carries on on the CPU
    /// (picking the paint up again from the canvas).
    fn run_gpu(&mut self, doc: &mut Doc, st: &Style, pts: &[(f64, f64)], strength: f32, e: f64) {
        let Some(mut gpu) = self.gpu.take() else { return };
        let mut jobs = std::mem::take(&mut self.jobs);
        jobs.clear();
        let ok = self.plan_and_run(&mut gpu, doc, st, pts, strength, e, &mut jobs);
        jobs.clear();
        self.jobs = jobs;
        if ok {
            self.gpu = Some(gpu);
        } else {
            // What the device finished before the failure goes into the document first: the CPU
            // engine picks its paint up from there.
            if gpu.collect(crate::gpu::Collect::All, &mut |r, px, spans| write_spans(doc, r, px, spans)).is_err() {
                crate::log::warn("GPU blend results were lost; part of this stroke may be missing");
            }
            crate::log::warn("GPU blend failed; the rest of this stroke runs on the CPU");
            self.gpu_init = None;
            self.gpu_resample = None;
            self.needs_pickup = true;
            self.pickup_travel = 0.0;
            // The CPU engine has a smaller size cap and a coarser grid.
            self.grid_target = GRID_TARGET_CPU;
            self.size = self.size.min(SMUDGE_MAX_CPU);
            self.cell = cell_for(self.size, self.grid_target);
            self.g = grid_dim(self.size, self.cell);
            self.reset_carry();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn plan_and_run(
        &mut self,
        gpu: &mut SmudgeGpu,
        doc: &mut Doc,
        st: &Style,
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
        let mode = if crate::gpu::async_readback_enabled() { crate::gpu::Collect::Throttle } else { crate::gpu::Collect::All };
        gpu.collect(mode, &mut |r, px, spans| write_spans(doc, r, px, spans)).is_ok()
    }

    /// Write the Blend results that have arrived into the document (`Ready`: without waiting;
    /// `All`: everything, at the end of the stroke). True if pixels were written. A readback that
    /// fails loses its pixels (logged); the stroke itself goes on.
    fn collect_gpu(&mut self, doc: &mut Doc, mode: crate::gpu::Collect) -> bool {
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
    fn batch(&mut self, doc: &mut Doc, st: &Style, pts: &[(f64, f64)], union: IRect, strength: f32, e: f64) {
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
        let taps = (self.cell as usize).clamp(1, 2);
        for j in 0..g {
            let cy = prev.1 + (j as f64 + 0.5) * cellf;
            for i in 0..g {
                let m = self.cell_mask[j * g + i];
                if m <= 0.0 {
                    continue;
                }
                let c = &mut self.carry[j * g + i];
                let a = grid_pickup_share(m, share);
                if a > 0.0 {
                    let cx = prev.0 + (i as f64 + 0.5) * cellf;
                    let under = tap_avg(&self.work, rw, rh, rg, cx, cy, cellf, taps);
                    for k in 0..4 {
                        c[k] += (under[k] - c[k]) * a;
                    }
                }
                if colour > 0.0 {
                    let a = colour * m;
                    for k in 0..4 {
                        c[k] += (ink[k] - c[k]) * a;
                    }
                }
            }
        }
    }

    /// One stamp centred on (x, y), on the working region `rg`: update what is carried from the
    /// canvas, then lay it down through the brush edge.
    fn stamp(&mut self, st: &Style, rg: IRect, x: f64, y: f64, strength: f32, e: f64) {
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
        let circle = st.roundness >= 1.0;
        if !circle {
            let d = Dab { x, y, size: self.size as f64, strength: 1.0, angle: 0.0 };
            coverage(st, &d, self.size, fp, &mut self.mask, &mut self.cov);
        }

        // Sampling at every stamp is wasteful for a large brush: its footprint has barely moved.
        // Accumulate the skipped travel and make one equivalent colour exchange at the next sample.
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
        let share = carry_share(st.pickup, st.length, pickup_travel);
        let colour = colour_share(st.colour, pickup_travel);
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
                        let c = &mut self.carry[0];
                        for k in 0..4 {
                            c[k] += (target[k] - c[k]) * share;
                        }
                    }
                }
                if colour > 0.0 {
                    let c = &mut self.carry[0];
                    for k in 0..4 {
                        c[k] += (ink[k] - c[k]) * colour;
                    }
                }
            }
            SmudgeKind::Soften => {
                let r = self.soften_radius();
                let ri = r as i32;
                sb = IRect { x0: (fp.x0 - ri).max(rg.x0), y0: (fp.y0 - ri).max(rg.y0), x1: (fp.x1 + ri).min(rg.x1), y1: (fp.y1 + ri).min(rg.y1) };
                sw = (sb.x1 - sb.x0) as usize;
                let sh = (sb.y1 - sb.y0) as usize;
                self.tmp.clear();
                for yy in sb.y0..sb.y1 {
                    let s = ((yy - rg.y0) as usize) * rw + (sb.x0 - rg.x0) as usize;
                    self.tmp.extend_from_slice(&self.work[s..s + sw]);
                }
                box_h(&self.tmp, sw, sh, r, &mut self.tmp2);
                box_v(&self.tmp2, sw, sh, r, &mut self.blurred);
            }
        }

        // Lay it down: each pixel moves towards the carried colour by the stamp's share.
        let g = self.g;
        let cellf = self.cell as f64;
        let (gl, gt) = grid_origin(x, y, g, self.cell);
        let inv_cell = 1.0 / cellf;
        let hard = st.hardness >= 0.999;
        let soft = 1.0 / (1.0 - st.hardness.clamp(0.0, 0.999));
        let inv_half = 1.0 / half;
        let xoff = (fp.x0 - rg.x0) as usize;
        let rows_start = (fp.y0 - rg.y0) as usize;
        let (cov, carry, blurred) = (&self.cov, &self.carry, &self.blurred);
        let ef = e as f32;
        let lay = |ri: usize, row: &mut [[f32; 4]]| {
            let py = fp.y0 + ri as i32;
            let dy = py as f64 + 0.5 - y;
            // The two rows of the carried grid this pixel row sits between.
            let (r0, r1, ty) = if kind == SmudgeKind::Smear {
                let v = ((py as f64 + 0.5 - gt) * inv_cell - 0.5).clamp(0.0, (g - 1) as f64);
                let y0 = (v as usize).min(g - 1);
                let y1 = (y0 + 1).min(g - 1);
                (&carry[y0 * g..y0 * g + g], &carry[y1 * g..y1 * g + g], (v - y0 as f64) as f32)
            } else {
                (&carry[..0], &carry[..0], 0.0f32)
            };
            for i in 0..fw {
                let px = fp.x0 + i as i32;
                let c = if circle { circle_cov(px as f64 + 0.5 - x, dy, half, hard, soft, inv_half) } else { cov[ri * fw + i] };
                if c <= 0.0 {
                    continue;
                }
                let share = deposit(strength * c, ef);
                if share <= 0.0 {
                    continue;
                }
                let under = row[xoff + i];
                let carried = match kind {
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
                let mut now = under;
                for k in 0..4 {
                    now[k] = under[k] + (carried[k] - under[k]) * share;
                }
                row[xoff + i] = now;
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
    }

    /// Round the working region's footprint to bytes (remembering what the rounding left over)
    /// and write back the rows that changed.
    fn flush(&mut self, doc: &mut Doc, fp: IRect, rg: IRect) {
        let rw = (rg.x1 - rg.x0) as usize;
        let (fw, fh) = ((fp.x1 - fp.x0) as usize, (fp.y1 - fp.y0) as usize);
        let space = self.space;
        self.exact.clear();
        self.exact.resize(fw * fh, [0.0; 4]);
        {
            let work = &self.work;
            let conv = |ri: usize, row: &mut [[f32; 4]]| {
                let base = ((fp.y0 - rg.y0) as usize + ri) * rw + (fp.x0 - rg.x0) as usize;
                for i in 0..fw {
                    row[i] = space.from_work(work[base + i]);
                }
            };
            if fw * fh >= PARALLEL_MIN_AREA {
                par_chunks(&mut self.exact, fw, &conv);
            } else {
                for (ri, row) in self.exact.chunks_mut(fw).enumerate() {
                    conv(ri, row);
                }
            }
        }
        self.out.clear();
        self.out.resize(fw * fh, 0);
        for j in 0..fh {
            let src = ((fp.y0 - rg.y0) as usize + j) * rw + (fp.x0 - rg.x0) as usize;
            self.out[j * fw..(j + 1) * fw].copy_from_slice(&self.rows[src..src + fw]);
        }
        for j in 0..fh {
            let py = fp.y0 + j as i32;
            let ty = py / TILE;
            let row0 = ((py % TILE) * TILE) as usize;
            let mut x = fp.x0;
            while x < fp.x1 {
                let tx = x / TILE;
                let seg_end = fp.x1.min((tx + 1) * TILE);
                let tile = self.left.tile_mut(tx, ty);
                for xx in x..seg_end {
                    let i = j * fw + (xx - fp.x0) as usize;
                    let left = quantize(self.exact[i]);
                    tile[row0 + (xx % TILE) as usize] = left;
                    self.out[i] = left.px;
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blend::{BlendMode, MixSpace};
    use crate::tool::{BrushDirection, BrushOpts, SmudgeKind, Tool};

    fn stroke_of(opts: BrushOpts) -> (Doc, Stroke) {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        (d, Stroke::new(Tool::Pen.style().with_brush(&opts)))
    }

    #[test]
    fn dab_rect_is_clipped_to_the_canvas_and_empty_when_off_canvas() {
        let on_edge = Dab { x: 0.0, y: 0.0, size: 40.0, strength: 1.0, angle: 0.0 };
        assert_eq!(dab_rect(&on_edge, 40, 100, 100), Some(IRect { x0: 0, y0: 0, x1: 20, y1: 20 }));
        let outside = Dab { x: -100.0, ..on_edge };
        assert_eq!(dab_rect(&outside, 40, 100, 100), None);
        assert_eq!(rect_area(&IRect { x0: 2, y0: 3, x1: 12, y1: 8 }), 50);
    }

    #[test]
    fn mask_dimensions_are_bucketed_and_supersampled() {
        assert_eq!(mask_dim(1), 64);
        assert_eq!(mask_dim(24), 64);
        assert_eq!(mask_dim(32), 64);
        assert_eq!(mask_dim(33), 128);
        assert_eq!(mask_dim(64), 128);
        assert_eq!(mask_dim(1024), 2048);
        assert_eq!(mask_dim(i32::MAX), i32::MAX);
    }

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
    fn a_round_dab_leaves_the_corners_of_its_square_alone() {
        let (mut d, mut s) = stroke_of(BrushOpts { roundness: 1.0, ..BrushOpts::default() });
        s.add(&mut d, 100.0, 100.0, 1.0); // full pressure: 20 px, from (90, 90) to (110, 110)
        let ink = s.style().pixel;
        assert_eq!(d.pixel_at(100, 100), ink);
        assert_eq!(d.pixel_at(90, 100), ink, "the middle of an edge is in");
        assert_eq!(d.pixel_at(90, 90), 0, "the corner is not");
        assert_eq!(d.pixel_at(109, 109), 0);
    }

    #[test]
    fn changing_brush_size_during_a_stroke_updates_the_next_segment() {
        let (mut d, mut s) = stroke_of(BrushOpts::default());
        s.add(&mut d, 40.0, 40.0, 1.0);
        let widened = s.style().scaled(2.0);
        s.set_style(widened);
        s.add(&mut d, 80.0, 40.0, 1.0);

        let ink = s.style().pixel;
        // The second sample uses a 40px brush rather than the original 20px brush.
        assert_eq!(d.pixel_at(80, 25), ink);
        assert_eq!(d.pixel_at(80, 15), 0);
    }

    #[test]
    fn a_soft_dab_fades_towards_its_edge() {
        let (mut d, mut s) = stroke_of(BrushOpts { roundness: 1.0, hardness: 0.0, ..BrushOpts::default() });
        s.add(&mut d, 100.0, 100.0, 1.0);
        let a = |x: i32| d.pixel_at(x, 100).to_ne_bytes()[3];
        assert!(a(100) > a(104) && a(104) > a(107) && a(107) > a(109), "{} {} {} {}", a(100), a(104), a(107), a(109));
        assert!(a(100) >= 250);
    }


    #[test]
    fn a_soft_brush_keeps_fractional_position_at_its_edge() {
        let opts = BrushOpts { roundness: 1.0, hardness: 0.0, ..BrushOpts::default() };
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 100.25, 100.5, 1.0);
        let alpha = |x: i32| d.pixel_at(x, 100).to_ne_bytes()[3];
        assert_eq!(alpha(90), 0, "the fractional edge should not snap outwards");
        assert!(alpha(91) > 0 && alpha(91) < 255, "the first covered pixel should be antialiased");
        assert!(alpha(100) >= 254, "the core is (all but) solid: {}", alpha(100));
    }

    #[test]
    fn disabling_contour_smoothing_keeps_hard_edge_coverage_binary() {
        let dab = Dab { x: 10.55, y: 10.5, size: 10.0, strength: 1.0, angle: 0.0 };
        let rect = IRect { x0: 10, y0: 10, x1: 16, y1: 11 };
        for roundness in [0.5, 1.0] {
            let coverage_at_edge = |contour_smoothing| {
                let style = Tool::Pen.style().with_brush(&BrushOpts {
                    roundness,
                    hardness: 1.0,
                    contour_smoothing,
                    size_pressure: false,
                    ..BrushOpts::default()
                });
                let mut mask = None;
                let mut out = Vec::new();
                coverage(&style, &dab, 10, rect, &mut mask, &mut out);
                out[5]
            };

            let smoothed = coverage_at_edge(true);
            let crisp = coverage_at_edge(false);
            assert!(smoothed > 0.0 && smoothed < 1.0, "roundness {roundness}: {smoothed}");
            assert_eq!(crisp, 1.0, "roundness {roundness}: a covered pixel must remain fully opaque");
        }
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

    #[test]
    fn opacity_follows_the_pressure() {
        let opts = BrushOpts { opacity_pressure: true, opacity_range: (0.0, 1.0), ..BrushOpts::default() };
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 50.0, 50.0, 0.5); // half the pressure: half the opacity
        // (Rounding is dithered, so 127.5 may land on either side.)
        let a = d.pixel_at(50, 50).to_ne_bytes()[3];
        assert!((a as i32 - 128).abs() <= 1, "{a}");
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 50.0, 50.0, 1.0);
        assert_eq!(d.pixel_at(50, 50).to_ne_bytes()[3], 255);
    }

    #[test]
    fn a_still_brush_that_grows_is_stamped_at_once() {
        // Pressing harder without moving (or resizing mid-stroke) shows the bigger brush right
        // away, not on the next movement.
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().scaled(3.0).with_brush(&BrushOpts { hardness: 0.5, ..BrushOpts::default() });
        let (small, big) = (style.width(0.1), style.width(1.0));
        assert!(big > small + 8.0, "{small} {big}");
        let probe = (100.0 + (small + big) * 0.25) as i32; // between the two edges
        let mut s = Stroke::new(style);
        s.add(&mut d, 100.0, 100.0, 0.1);
        s.finish(&mut d);
        assert_eq!(d.pixel_at(probe, 100).to_ne_bytes()[3], 0);
        s.add(&mut d, 100.0, 100.0, 1.0);
        s.finish(&mut d);
        assert!(d.pixel_at(probe, 100).to_ne_bytes()[3] > 0);
        // A resize mid-stroke, with the pointer still: `restamp` shows it.
        let bigger = Tool::Pen.style().scaled(5.0).with_brush(&BrushOpts { hardness: 0.5, ..BrushOpts::default() });
        let far = (100.0 + (big + bigger.width(1.0)) * 0.25) as i32;
        assert_eq!(d.pixel_at(far, 100).to_ne_bytes()[3], 0);
        s.set_style(bigger);
        s.restamp(&mut d);
        s.finish(&mut d);
        assert!(d.pixel_at(far, 100).to_ne_bytes()[3] > 0);
    }

    #[test]
    fn overlapping_dabs_do_not_build_up() {
        // A stroke at 50% opacity is 50% everywhere, however many dabs overlap.
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let mut s = Stroke::new(Tool::Pen.style().with_opacity(0.5).with_brush(&BrushOpts { roundness: 1.0, ..BrushOpts::default() }));
        for i in 0..40 {
            s.add(&mut d, 60.0 + i as f64, 100.0, 1.0);
        }
        let a = d.pixel_at(80, 100).to_ne_bytes()[3];
        assert!((a as i32 - 128).abs() <= 2, "{a}");
    }

    #[test]
    fn a_square_that_follows_the_stroke_turns_with_it() {
        let opts = BrushOpts { size_pressure: false, direction: BrushDirection::Follow, ..BrushOpts::default() };
        // Moving along a 45 degree diagonal, the 8 px square turns with it, so its sides run
        // along the line and the band it paints is 8 px wide instead of the upright square's
        // 8 * sqrt(2).
        let (mut d, mut s) = stroke_of(opts);
        s.add(&mut d, 40.0, 40.0, 1.0);
        for i in 1..=40 {
            s.add(&mut d, 40.0 + i as f64, 40.0 + i as f64, 1.0);
        }
        let ink = s.style().pixel;
        assert_eq!(d.pixel_at(60, 60), ink, "the line itself is painted");
        // Upright, the same stroke paints a wider band along the diagonal.
        let (mut u, mut us) = stroke_of(BrushOpts { size_pressure: false, ..BrushOpts::default() });
        us.add(&mut u, 40.0, 40.0, 1.0);
        for i in 1..=40 {
            us.add(&mut u, 40.0 + i as f64, 40.0 + i as f64, 1.0);
        }
        let count = |doc: &Doc| (0..200).flat_map(|y| (0..200).map(move |x| (x, y))).filter(|&(x, y)| doc.pixel_at(x, y) != 0).count();
        assert!(count(&d) < count(&u), "{} vs {}", count(&d), count(&u));
    }

    #[test]
    fn a_random_direction_still_paints_a_gapless_line() {
        let (mut d, mut s) = stroke_of(BrushOpts { size_pressure: false, direction: BrushDirection::Random, ..BrushOpts::default() });
        s.add(&mut d, 20.0, 100.0, 1.0);
        s.add(&mut d, 180.0, 100.0, 1.0);
        assert!((20..=180).all(|x| d.pixel_at(x, 100) != 0));
    }

    #[test]
    fn a_round_brush_ignores_the_direction() {
        let paint = |direction| {
            let (mut d, mut s) = stroke_of(BrushOpts { roundness: 1.0, direction, ..BrushOpts::default() });
            s.add(&mut d, 30.0, 30.0, 1.0);
            s.add(&mut d, 90.0, 70.0, 1.0);
            (0..200).flat_map(|y| (0..200).map(move |x| (x, y))).map(|(x, y)| d.pixel_at(x, y)).collect::<Vec<_>>()
        };
        let upright = paint(BrushDirection::Fixed);
        assert_eq!(upright, paint(BrushDirection::Random));
        assert_eq!(upright, paint(BrushDirection::Follow));
    }

    #[test]
    fn a_line_has_no_gaps() {
        let (mut d, mut s) = stroke_of(BrushOpts { roundness: 1.0, size_pressure: false, ..BrushOpts::default() });
        s.add(&mut d, 20.0, 100.0, 1.0);
        s.add(&mut d, 180.0, 100.0, 1.0); // one long jump
        assert!((20..=180).all(|x| d.pixel_at(x, 100) != 0));
    }

    fn alpha_at(d: &Doc, x: i32, y: i32) -> u8 {
        d.pixel_at(x, y).to_ne_bytes()[3]
    }

    fn round(opts: BrushOpts) -> BrushOpts {
        BrushOpts { roundness: 1.0, size_pressure: false, ..opts }
    }

    #[test]
    fn flow_below_one_builds_up_and_lower_flow_is_lighter() {
        let paint = |flow: f64| {
            let (mut d, mut s) = stroke_of(round(BrushOpts { flow, ..BrushOpts::default() }));
            for i in 0..60 {
                s.add(&mut d, 60.0 + i as f64, 100.0, 1.0);
            }
            alpha_at(&d, 90, 100)
        };
        let (full, mid, low) = (paint(1.0), paint(0.3), paint(0.1));
        assert_eq!(full, 255);
        assert!(mid > 100 && mid < 255, "{mid}");
        assert!(low < mid, "{low} {mid}");
    }

    #[test]
    fn opacity_caps_a_stroke_whatever_the_flow() {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().with_opacity(0.4).with_brush(&round(BrushOpts { flow: 0.2, ..BrushOpts::default() }));
        let mut s = Stroke::new(style);
        for i in 0..200 {
            s.add(&mut d, 20.0 + i as f64 * 0.5, 100.0, 1.0);
            s.add(&mut d, 20.0 + i as f64 * 0.5, 101.0, 1.0);
        }
        let a = alpha_at(&d, 70, 100) as i32;
        assert!(a <= 103, "40% of 255 is 102; got {a}");
        assert!(a > 60, "{a}");
    }

    #[test]
    fn multiply_does_not_multiply_twice_where_a_stroke_overlaps_itself() {
        let mut d = Doc::white(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().with_color((128, 128, 128)).with_brush(&round(BrushOpts { mode: BlendMode::Multiply, ..BrushOpts::default() }));
        let mut s = Stroke::new(style);
        for i in 0..80 {
            s.add(&mut d, 50.0 + i as f64 * 0.5, 100.0, 1.0);
            s.add(&mut d, 90.0 - i as f64 * 0.5, 100.0, 1.0);
        }
        let [r, g, b, a] = d.pixel_at(70, 100).to_ne_bytes();
        // White times grey is the grey, once: not 64.
        assert!(a == 255 && (r as i32 - 128).abs() <= 1 && (g as i32 - 128).abs() <= 1 && (b as i32 - 128).abs() <= 1, "{r} {g} {b} {a}");
        assert_eq!(d.pixel_at(5, 5), crate::tool::pixel(255, 255, 255, 255), "elsewhere is untouched");
    }

    #[test]
    fn lock_alpha_never_paints_on_blank_paper_and_behind_never_covers() {
        let red = crate::tool::pixel(220, 30, 30, 255);
        let blue = (20u8, 40u8, 220u8);
        let run = |mode: BlendMode| {
            let mut d = Doc::new(200, 100);
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 100, y1: 100 }, red);
            d.begin_stroke();
            let mut s = Stroke::new(Tool::Pen.style().with_color(blue).with_brush(&round(BrushOpts { mode, ..BrushOpts::default() })));
            s.add(&mut d, 60.0, 50.0, 1.0);
            s.add(&mut d, 140.0, 50.0, 1.0);
            d
        };
        let lock = run(BlendMode::LockAlpha);
        assert_eq!(lock.pixel_at(80, 50).to_ne_bytes()[3], 255);
        assert_ne!(lock.pixel_at(80, 50), red, "paint went onto the paint");
        assert_eq!(lock.pixel_at(130, 50), 0, "and none onto the empty paper");
        let behind = run(BlendMode::Behind);
        assert_eq!(behind.pixel_at(80, 50), red, "behind leaves what is there");
        assert_eq!(behind.pixel_at(130, 50), crate::tool::pixel(20, 40, 220, 255), "and fills what is empty");
    }

    #[test]
    fn a_wide_spacing_leaves_gaps_and_a_default_spacing_does_not() {
        let line = |spacing: f64| {
            let (mut d, mut s) = stroke_of(round(BrushOpts { spacing, ..BrushOpts::default() }));
            s.add(&mut d, 20.0, 100.0, 1.0);
            s.add(&mut d, 180.0, 100.0, 1.0);
            d
        };
        let dotted = line(1.5);
        assert_ne!(dotted.pixel_at(20, 100), 0);
        assert_eq!(dotted.pixel_at(26, 100), 0, "between two dots");
        assert_ne!(dotted.pixel_at(32, 100), 0);
        let solid = line(0.3);
        assert!((20..=180).all(|x| solid.pixel_at(x, 100) != 0));
    }

    #[test]
    fn the_line_does_not_depend_on_how_often_the_pointer_was_sampled() {
        let opts = round(BrushOpts { hardness: 0.3, flow: 0.5, ..BrushOpts::default() });
        let (mut a, mut sa) = stroke_of(opts);
        sa.add(&mut a, 30.0, 100.0, 1.0);
        sa.add(&mut a, 130.0, 100.0, 1.0);
        let (mut b, mut sb) = stroke_of(opts);
        for i in 0..=100 {
            sb.add(&mut b, 30.0 + i as f64, 100.0, 1.0);
        }
        let worst = (80..120)
            .flat_map(|y| (20..140).map(move |x| (x, y)))
            .map(|(x, y)| (alpha_at(&a, x, y) as i32 - alpha_at(&b, x, y) as i32).abs())
            .max()
            .unwrap();
        assert!(worst <= 2, "stamps at exact distances: {worst}");
    }

    #[test]
    fn a_soft_low_opacity_stroke_has_no_rings() {
        // At 10% opacity there are only 26 alpha levels; dithering must still make the falloff
        // smooth, with neighbouring pixels never jumping by more than a couple of levels.
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        let style = Tool::Pen.style().with_opacity(0.1).scaled(8.0).with_brush(&BrushOpts { roundness: 1.0, hardness: 0.0, size_pressure: false, ..BrushOpts::default() });
        let mut s = Stroke::new(style);
        s.add(&mut d, 100.0, 100.0, 1.0);
        // (With a compute device ready, which another test may have started, this brush is on
        // the GPU and its pixels arrive asynchronously.)
        s.finish(&mut d);
        let row: Vec<i32> = (40..=100).map(|x| alpha_at(&d, x, 100) as i32).collect();
        assert!(row.windows(2).all(|w| (w[1] - w[0]).abs() <= 3), "{row:?}");
        assert!(*row.last().unwrap() >= 24 && row[0] <= 1, "{row:?}");
    }

    /// Red on the left, blue on the right, opaque.
    fn red_and_blue(w: i32, edge: i32) -> Doc {
        let mut d = Doc::new(w, 80);
        d.fill_rect(IRect { x0: 0, y0: 0, x1: edge, y1: 80 }, crate::tool::pixel(240, 30, 20, 255));
        d.fill_rect(IRect { x0: edge, y0: 0, x1: w, y1: 80 }, crate::tool::pixel(20, 40, 240, 255));
        d
    }

    fn blend_style(opts: BrushOpts) -> Style {
        Tool::Blend.style().with_brush(&BrushOpts { roundness: 1.0, hardness: 0.4, size_pressure: false, ..opts })
    }

    #[test]
    fn a_smear_wears_off_into_what_it_passes() {
        // The old tool painted a tube of the colour it picked up, forever.
        let mut d = red_and_blue(300, 100);
        let mut s = Stroke::new(blend_style(BrushOpts { length: 0.8, ..BrushOpts::default() }));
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
        let mut s = Stroke::new(blend_style(BrushOpts { smudge: SmudgeKind::Mix, length: 0.6, ..BrushOpts::default() }));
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
        let mut s = Stroke::new(blend_style(BrushOpts::default()).with_opacity(MIN_OPACITY_FOR_TEST));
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
        let mut s = Stroke::new(blend_style(BrushOpts { smudge: SmudgeKind::Soften, ..BrushOpts::default() }));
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
            let mut style = blend_style(BrushOpts { smudge: kind, ..BrushOpts::default() });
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
    fn soften_radius_grows_with_the_brush() {
        assert_eq!(soften_radius_for(10), 1);
        assert!(soften_radius_for(400) >= 8);
        assert!(soften_radius_for(1200) > soften_radius_for(400));
        assert_eq!(soften_radius_for(100_000), SOFTEN_RADIUS_MAX);
    }

    #[test]
    fn mixing_space_changes_the_blend() {
        let run = |space: MixSpace| {
            let mut d = red_and_blue(300, 100);
            let mut s = Stroke::new(blend_style(BrushOpts { smudge: SmudgeKind::Mix, mix_space: space, length: 0.3, ..BrushOpts::default() }));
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
        let mut s = Stroke::new(blend_style(BrushOpts { length: 0.9, ..BrushOpts::default() }));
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
            let left = quantize(v);
            let back = exact_pixel(left.px, left);
            for k in 0..4 {
                assert!((back[k] - v[k]).abs() < 0.01, "{v:?} -> {back:?}");
            }
            let [r, g, b, a] = left.px.to_ne_bytes();
            assert!(r <= a && g <= a && b <= a, "colour above alpha for {v:?}");
        }
        // The remembered error only counts while the canvas still holds the byte it belongs to.
        let left = quantize([10.4, 10.4, 10.4, 255.0]);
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
                let mut s = Stroke::new(blend_style(BrushOpts { smudge: kind, mix_space: space, ..BrushOpts::default() }).with_opacity(0.3));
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
        let mut s = Stroke::new(blend_style(BrushOpts::default()));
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
            let mut s = Stroke::new(blend_style(BrushOpts::default()).with_opacity(0.7));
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

    /// With a compute device, brush results that come back late paint exactly what waiting for
    /// every submit paints: the readback is pipelined, but applied in submit order. (Skipped where
    /// there is no device.)
    #[test]
    fn gpu_brush_readback_may_lag_without_changing_the_picture() {
        crate::gpu::initialize_async();
        for _ in 0..100 {
            if crate::gpu::is_ready() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        if !crate::gpu::is_ready() {
            eprintln!("no compute device: skipping the GPU brush readback comparison");
            return;
        }
        let paint = |wait_every_event: bool| {
            let mut d = Doc::new(640, 240);
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 640, y1: 240 }, crate::tool::pixel(30, 160, 90, 255));
            let mut style = Tool::Pen.style().with_brush(&BrushOpts::default());
            style.size_pressure = false;
            style.default_width = 96.0; // well over the GPU threshold
            let mut s = Stroke::new(style);
            d.begin_stroke();
            s.add(&mut d, 60.0, 120.0, 0.4);
            // A weaving path that overlaps itself, so rows are repainted by several submits and
            // the order the results are applied in matters.
            for i in 1..=120 {
                let t = i as f64 / 120.0;
                s.begin_batch();
                s.add(&mut d, 60.0 + 520.0 * t, 120.0 + 70.0 * (t * 9.0).sin(), 0.4 + 0.6 * t);
                s.end_batch(&mut d);
                if wait_every_event {
                    s.finish(&mut d);
                }
            }
            s.finish(&mut d);
            assert!(!s.has_pending(), "finish leaves nothing in flight");
            d.end_stroke();
            d
        };
        let (lagging, waited) = (paint(false), paint(true));
        for y in 0..240 {
            for x in 0..640 {
                assert_eq!(lagging.pixel_at(x, y), waited.pixel_at(x, y), "pixel ({x}, {y})");
            }
        }
    }

    /// With a compute device, the GPU engine paints what the CPU reference paints, up to rounding.
    /// (Skipped where there is no device.) The CPU engine rounds once per batch of stamps and the
    /// GPU engine after every stamp, and the GPU uses exact transcendental functions where the CPU
    /// uses tables, so the two agree to a few levels, not bit for bit.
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
            GPU_BLEND.with(|c| c.set(Some(gpu)));
            let mut d = picture();
            let mut style = blend_style(BrushOpts { smudge: kind, mix_space: space, length: 0.6, colour, ..BrushOpts::default() })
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
            GPU_BLEND.with(|c| c.set(None));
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

    fn showcase_rows() -> Vec<BrushOpts> {
        let b = crate::tool::default_settings()[Tool::Blend.index()].brush;
        vec![
            b,
            BrushOpts { pickup: 1.0, length: 0.0, ..b },
            BrushOpts { pickup: 0.5, length: 0.8, ..b },
            BrushOpts { colour: 0.25, ..b },
            BrushOpts { smudge: SmudgeKind::Mix, ..b },
            BrushOpts { smudge: SmudgeKind::Mix, colour: 0.15, ..b },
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
        let rows: Vec<BrushOpts> = showcase_rows();
        for (row, opts) in rows.iter().enumerate() {
            let mut style = Tool::Blend.style().with_brush(&BrushOpts { roundness: 1.0, hardness: 0.5, size_pressure: false, ..*opts }).with_color((250, 250, 245)).with_opacity(0.7);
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
