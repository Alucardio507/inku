//! A stroke in progress. Small hard-edged square and round brushes use swept integer shapes: the
//! area between consecutive samples is filled exactly, with no gaps, and only newly swept pixels
//! are written. Large brushes are promoted to the batched WGPU dab engine when a device is ready;
//! soft edges, blend modes, flow, wide spacing and pressure-driven opacity also use dabs. The Blend
//! tool has its own engine, `Smudge`.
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
//!   * Stamps are batched over a bounded region. Large brushes get a larger batch budget, so
//!     overlapping stamps share one canvas read/convert and one byte write instead of repeatedly
//!     loading and flushing nearly the same megapixel footprint.

use crate::{
    blend::{dither, pack, MixSpace, Paint},
    compute::par_chunks,
    doc::{Doc, TILE},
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
        }
    }

    pub fn style(&self) -> Style {
        self.style
    }

    /// Update the active stroke's style. Brush-size changes are applied on the next sample;
    /// the existing last dab/square is retained so the transition is swept continuously.
    pub fn set_style(&mut self, style: Style) {
        if self.style.roundness != style.roundness {
            self.round = None;
        }
        self.style = style;
    }

    /// Add one sample (canvas-space position, raw pressure 0..1).
    pub fn add(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        let st = self.style;
        if st.blend {
            self.add_blend(doc, x, y, pressure);
            return;
        }
        // Select the GPU dab engine once, at the beginning of a large-brush stroke. Keeping
        // that choice stable avoids switching raster semantics halfway through a pressure ramp.
        // Existing custom/soft brushes already use Dabs and transparently gain the GPU path
        // whenever an adapter is ready.
        let stamp_size = brush_px(st.width(pressure));
        let gpu_stroke = self.dabs.is_some()
            || (self.last.is_none()
                && self.round.is_none()
                && stamp_size >= crate::gpu::MIN_GPU_BRUSH_SIZE
                && crate::gpu::is_ready());
        if gpu_stroke {
            self.dabs.get_or_insert_with(|| Dabs::new(doc.width(), doc.height())).add(doc, &st, x, y, pressure);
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
            self.dabs.get_or_insert_with(|| Dabs::new(doc.width(), doc.height())).add(doc, &st, x, y, pressure);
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
        let size = brush_px(st.width(pressure)).min(SMUDGE_MAX);
        let strength = (st.alpha as f64 * st.opacity_factor(pressure) / 255.0).clamp(0.0, 1.0);

        let Some(mut smudge) = self.smudge.take() else {
            self.smudge = Some(Smudge::new(doc, x, y, size, &st));
            return;
        };
        smudge.retune(size, &st);
        let (last_x, last_y) = smudge.pos;
        let dist = (x - last_x).hypot(y - last_y);
        if dist < 1e-3 {
            self.smudge = Some(smudge);
            return;
        }
        if strength > 0.002 {
            let step = (size as f64 * st.spacing).max(1.0);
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
    /// Per-stroke WGPU buffers/pipeline handle (device/context is shared process-wide).
    gpu: Option<crate::gpu::GpuBrushEngine>,
    /// Dabs generated by one pointer-movement segment; submitted together to avoid per-dab stalls.
    batch: Vec<Dab>,
    /// Reused upload/readback staging arrays for the GPU segment path.
    gpu_alpha: Vec<u32>,
    gpu_base: Vec<u32>,
    gpu_pixels: Vec<u32>,
    gpu_dabs: Vec<crate::gpu::GpuDab>,
    gpu_spans: Vec<(i32, i32)>,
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
            gpu: None,
            batch: Vec::new(),
            gpu_alpha: Vec::new(),
            gpu_base: Vec::new(),
            gpu_pixels: Vec::new(),
            gpu_dabs: Vec::new(),
            gpu_spans: Vec::new(),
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
            let mut batch = std::mem::take(&mut self.batch);
            batch.clear();
            batch.push(cur);
            self.stamp_batch(doc, st, &batch);
            batch.clear();
            self.batch = batch;
            self.last = Some(cur);
            self.remain = spacing_px(st, cur.size);
            return;
        };
        let dist = (cur.x - prev.x).hypot(cur.y - prev.y);
        if dist < 1e-3 {
            return; // no movement, no stamps (the next real move starts from `prev`)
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
        if !self.batch.is_empty() {
            let mut batch = std::mem::take(&mut self.batch);
            self.stamp_batch(doc, st, &batch);
            batch.clear();
            self.batch = batch;
        }
    }

    /// Process one complete pointer-movement segment. Large/simple strokes are evaluated by one
    /// GPU dispatch and one readback; unsupported modes or unavailable devices keep using the
    /// reference CPU dab implementation below.
    fn stamp_batch(&mut self, doc: &mut Doc, st: &Style, dabs: &[Dab]) {
        if dabs.is_empty() {
            return;
        }
        let mut bx0 = i32::MAX;
        let mut by0 = i32::MAX;
        let mut bx1 = i32::MIN;
        let mut by1 = i32::MIN;
        let mut max_size = 0;
        for d in dabs.iter().filter(|d| d.strength > 0.0) {
            let size = brush_px(d.size);
            max_size = max_size.max(size);
            let half = size as f64 * 0.5;
            let (sin, cos) = d.angle.sin_cos();
            let (x0, y0, x1, y1) = if d.angle != 0.0 {
                let extent = half * (cos.abs() + sin.abs());
                ((d.x - extent).floor() as i32, (d.y - extent).floor() as i32,
                    (d.x + extent).ceil() as i32, (d.y + extent).ceil() as i32)
            } else {
                let left = d.x - half;
                let top = d.y - half;
                (left.floor() as i32, top.floor() as i32,
                    (left + size as f64).ceil() as i32, (top + size as f64).ceil() as i32)
            };
            bx0 = bx0.min(x0);
            by0 = by0.min(y0);
            bx1 = bx1.max(x1);
            by1 = by1.max(y1);
        }
        if max_size == 0 {
            return;
        }
        let r = IRect { x0: bx0.max(0), y0: by0.max(0), x1: bx1.min(self.w), y1: by1.min(self.h) };
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return;
        }
        let bw = (r.x1 - r.x0) as usize;
        let bh = (r.y1 - r.y0) as usize;
        let area = bw.saturating_mul(bh);
        // One compute dispatch has one mask texture. The CPU reference cache can change mask
        // resolution when pressure crosses a power-of-two size bucket, so keep those mixed-bucket
        // segments on the CPU rather than subtly changing their edge sampling.
        let mut mask_bucket = None;
        let mut mask_buckets_match = true;
        if st.roundness < 1.0 {
            for size in dabs.iter()
                .filter(|dab| dab.angle == 0.0)
                .map(|dab| brush_px(dab.size))
                .filter(|size| *size <= MASK_MAX)
            {
                let dim = mask_dim(size);
                if mask_bucket.is_some_and(|old| old != dim) {
                    mask_buckets_match = false;
                    break;
                }
                mask_bucket = Some(dim);
            }
        }
        let gpu_eligible = mask_buckets_match
            && max_size >= crate::gpu::MIN_GPU_BRUSH_SIZE
            && area >= 256
            && area <= crate::gpu::MAX_GPU_PIXELS
            && dabs.len() <= crate::gpu::MAX_GPU_DABS
            && area.saturating_mul(dabs.len()) <= 24_000_000;

        if gpu_eligible {
            if self.gpu.is_none() {
                self.gpu = crate::gpu::GpuBrushEngine::try_new();
            }
            if self.gpu.is_some() {
                // The flow response curve is shared by the whole segment.
                let flow = st.flow.clamp(0.01, 1.0) as f32;
                if flow < 1.0 && (self.lut_key != st.spacing.to_bits() || self.flow_lut.is_empty()) {
                    let k = (st.spacing / DEFAULT_SPACING).clamp(0.25, 25.0);
                    self.flow_lut = (0..1024)
                        .map(|i| (1.0 - (1.0 - i as f64 / 1023.0).powf(k)) as f32)
                        .collect();
                    self.lut_key = st.spacing.to_bits();
                }

                // Build the normalized mask for this segment. The eligibility check above keeps
                // all unturned dabs in one CPU-equivalent size bucket.
                let mask_max = dabs.iter()
                    .filter(|d| d.angle == 0.0)
                    .map(|d| brush_px(d.size))
                    .filter(|size| *size <= MASK_MAX)
                    .max();
                if st.roundness < 1.0 {
                    if let Some(size) = mask_max {
                        let dim = mask_dim(size);
                        let stale = self.mask.as_ref().map_or(true, |m| {
                            m.dim != dim || m.roundness != st.roundness || m.hardness != st.hardness
                        });
                        if stale {
                            self.mask = Some(Mask {
                                dim,
                                roundness: st.roundness,
                                hardness: st.hardness,
                                samples: build_mask(dim, st.roundness, st.hardness),
                            });
                        }
                    }
                }
                let mask_ref = if st.roundness < 1.0 && mask_max.is_some() {
                    self.mask.as_ref().map(|m| (m.dim, m.samples.as_slice()))
                } else {
                    None
                };

                // Seed the GPU alpha image from the stroke's sparse tiled accumulator.
                self.gpu_alpha.clear();
                self.gpu_alpha.resize(area, 0);
                let tw = self.tw;
                let mut seed_at = 0usize;
                for y in r.y0..r.y1 {
                    let row0 = ((y % TILE) * TILE) as usize;
                    for x in r.x0..r.x1 {
                        let tile_index = ((y / TILE) * tw + x / TILE) as usize;
                        let tile = self.acc[tile_index]
                            .get_or_insert_with(|| vec![0u16; (TILE * TILE) as usize].into_boxed_slice());
                        let slot = row0 + (x % TILE) as usize;
                        self.gpu_alpha[seed_at] = tile[slot] as u32;
                        seed_at += 1;
                    }
                }

                self.gpu_dabs.clear();
                self.gpu_dabs.reserve(dabs.len());
                for d in dabs {
                    self.gpu_dabs.push(crate::gpu::GpuDab::new(
                        d.x - r.x0 as f64,
                        d.y - r.y0 as f64,
                        brush_px(d.size),
                        d.angle,
                        d.strength,
                    ));
                }

                let paint_pixel = st.pixel.to_ne_bytes();
                let gpu_paints = paint_pixel[3] == 0 || st.paint_mode == crate::blend::BlendMode::Normal;
                if gpu_paints {
                    self.gpu_base.clear();
                    self.gpu_base.resize(area, 0);
                    for y in r.y0..r.y1 {
                        let ry = (y - r.y0) as usize;
                        let from = ry * bw;
                        doc.read_row(y, r.x0, &mut self.gpu_base[from..from + bw], true);
                    }
                } else {
                    self.gpu_base.clear();
                }

                let gpu_result = {
                    let engine = self.gpu.as_mut().expect("GPU brush engine initialised");
                    engine.apply_dabs(
                        &mut self.gpu_alpha,
                        if gpu_paints { Some(&self.gpu_base) } else { None },
                        r,
                        &self.gpu_dabs,
                        st,
                        &self.flow_lut,
                        mask_ref,
                        &mut self.gpu_pixels,
                    )
                };
                match gpu_result {
                    Ok(gpu_painted) => {
                        self.gpu_spans.clear();
                        self.gpu_spans.resize(bh, (i32::MAX, i32::MIN));
                        let mut at = 0usize;
                        for y in r.y0..r.y1 {
                            let ry = (y - r.y0) as usize;
                            let row0 = ((y % TILE) * TILE) as usize;
                            let mut x = r.x0;
                            while x < r.x1 {
                                let tx = x / TILE;
                                let end = r.x1.min((tx + 1) * TILE);
                                let tile_index = ((y / TILE) * tw + tx) as usize;
                                let tile = self.acc[tile_index]
                                    .get_or_insert_with(|| vec![0u16; (TILE * TILE) as usize].into_boxed_slice());
                                for xx in x..end {
                                    let q = self.gpu_alpha[at].min(65535) as u16;
                                    let slot = &mut tile[row0 + (xx % TILE) as usize];
                                    if q > *slot {
                                        *slot = q;
                                        let span = &mut self.gpu_spans[ry];
                                        span.0 = span.0.min(xx);
                                        span.1 = span.1.max(xx + 1);
                                    }
                                    at += 1;
                                }
                                x = end;
                            }
                        }

                        if gpu_painted {
                            for y in r.y0..r.y1 {
                                let ry = (y - r.y0) as usize;
                                let (xa, xb) = self.gpu_spans[ry];
                                if xa < xb {
                                    let from = ry * bw + (xa - r.x0) as usize;
                                    doc.write_row(y, xa, &self.gpu_pixels[from..from + (xb - xa) as usize]);
                                }
                            }
                        } else {
                            // Advanced blend modes share the GPU alpha/coverage work but keep
                            // their established compositing formulas on the CPU.
                            let paint = Paint::new(st.paint_mode, st.pixel, st.direct);
                            let opacity = st.alpha as f32 / 255.0;
                            let mut base = std::mem::take(&mut self.base);
                            let mut out = std::mem::take(&mut self.out);
                            for y in r.y0..r.y1 {
                                let ry = (y - r.y0) as usize;
                                let (xa, xb) = self.gpu_spans[ry];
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
                                    let a = self.gpu_alpha[from + i] as f32 * (1.0 / 65535.0) * opacity;
                                    out.push(if a < 0.001 { base[i] } else { pack(paint.over(base[i], a), dither(xa + i as i32, y)) });
                                }
                                doc.write_row(y, xa, &out);
                            }
                            self.base = base;
                            self.out = out;
                        }
                        return;
                    }
                    Err(()) => {
                        // Drop the per-stroke engine and transparently continue with the proven
                        // CPU path if a buffer mapping/device operation fails.
                        self.gpu = None;
                    }
                }
            }
        }

        // Compatibility path (also used for small brushes and stamps outside the bounded GPU
        // working set). It retains all existing shape, flow, blend, and dithering behaviour.
        for &dab in dabs {
            self.stamp_cpu(doc, st, dab);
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
                out.push(if a < 0.001 { base[i] } else { pack(paint.over(base[i], a), dither(xa + i as i32, y)) });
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

// ---- the Blend tool ---------------------------------------------------------------------------

/// Biggest blend brush (px). Its working region is a few floats per pixel (16 MB per megapixel).
const SMUDGE_MAX: i32 = 1024;

/// Rows below this many pixels are processed on one thread: waking the pool would cost more.
const PARALLEL_MIN_AREA: usize = 24 * 1024;

/// The carried paint is kept on a grid of at most about this many cells across, however big the
/// brush: small brushes keep every pixel, big ones carry a coarser (and cheaper, silkier) picture.
const GRID_TARGET: i32 = 160;

/// The stamps of one pointer movement are laid down together on one float working region (read
/// from the canvas once, rounded and written back once). A batch ends before its region would
/// cover more than this many pixels, or hold more than `BATCH_MAX_STAMPS` stamps.
const BATCH_MIN_AREA: i64 = 400_000;
const BATCH_MAX_AREA: i64 = 2_000_000;
const BATCH_MAX_STAMPS: usize = 48;

/// Canvas pixels per cell of the carried paint.
fn cell_for(size: i32) -> i32 {
    ((size + GRID_TARGET - 1) / GRID_TARGET).max(1)
}

/// Cells across the carried paint (one spare so a brush between cells is still covered).
fn grid_dim(size: i32, cell: i32) -> usize {
    (size as usize).div_ceil(cell as usize) + 1
}

/// How fast the paint on the brush slides back along it, as a fraction of the brush's own speed.
/// 1 would leave every bit of paint where it was picked up (nothing is dragged); 0 would freeze
/// it to the brush (a tube of the first colour, forever). A longer `length` drags further.
fn slide(length: f64) -> f32 {
    (0.30 - 0.25 * length.clamp(0.0, 1.0)) as f32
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

/// `1 - (1 - x)^e` for `x` in 0..=1 (1024 steps): the share of the way to the carried colour that
/// one stamp of spacing `e` (in brush sizes) goes where the brush covers a pixel with `x`.
fn deposit_table(e: f32) -> Vec<f32> {
    (0..1024).map(|i| (1.0 - (1.0 - i as f64 / 1023.0).powf(e as f64)) as f32).collect()
}

/// Canvas colour exchanged into the carried paint over `travel` brush-widths. The exponential
/// form makes pickup independent of how densely the pointer events or stamps are sampled.
#[inline]
fn pickup_share(pickup: f64, travel: f64) -> f32 {
    (1.0 - (1.0 - pickup.clamp(0.0, 1.0)).powf(travel.max(0.0))) as f32
}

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

/// Linear interpolation in a `deposit_table` (it samples `x` in 0..=1 evenly): a plain nearest
/// lookup is too coarse for the tiny shares a faint stroke or a soft brush edge asks for.
#[inline]
fn lookup(table: &[f32], x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0) * (table.len() - 1) as f32;
    let i = (t as usize).min(table.len() - 2);
    table[i] + (table[i + 1] - table[i]) * (t - i as f32)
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
    /// Where the last stamp was (the paint slides back by how far the brush has moved since).
    last: (f64, f64),
    /// The rounding error of every pixel written so far (see `Leftovers`).
    left: Leftovers,
    mask: Option<Mask>,
    dep: Vec<f32>,
    dep_key: u32,
    /// Coverage of the brush at the centre of every grid cell (the grid never moves relative to
    /// the brush), and what it was made for.
    cell_mask: Vec<f32>,
    cell_key: (i32, i32, u64, u64),
    // Scratch, reused so a pointer movement allocates (almost) nothing.
    pts: Vec<(f64, f64)>,
    cov: Vec<f32>,
    rows: Vec<u32>,
    work: Vec<[f32; 4]>,
    next: Vec<[f32; 4]>,
    tmp: Vec<[f32; 4]>,
    tmp2: Vec<[f32; 4]>,
    blurred: Vec<[f32; 4]>,
    exact: Vec<[f32; 4]>,
    out: Vec<u32>,
}

impl Smudge {
    /// Pick up the picture under a brush centred on (x, y). Nothing is painted.
    fn new(doc: &Doc, x: f64, y: f64, size: i32, st: &Style) -> Smudge {
        let cell = cell_for(size);
        let mut s = Smudge {
            kind: st.smudge,
            space: st.mix_space,
            size,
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
            dep: Vec::new(),
            dep_key: 0,
            cell_mask: Vec::new(),
            cell_key: (0, 0, 0, 0),
            pts: Vec::new(),
            cov: Vec::new(),
            rows: Vec::new(),
            work: Vec::new(),
            next: Vec::new(),
            tmp: Vec::new(),
            tmp2: Vec::new(),
            blurred: Vec::new(),
            exact: Vec::new(),
            out: Vec::new(),
        };
        s.reset_carry();
        s.ensure_cell_mask(st);
        s.pick_up(doc, x, y);
        s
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
            self.cell = cell_for(size);
            self.g = grid_dim(size, self.cell);
            self.reset_carry();
            self.needs_pickup = true;
            self.pickup_travel = 0.0;
            return;
        }
        if size == self.size {
            return;
        }
        let (new_cell, new_g) = (cell_for(size), grid_dim(size, cell_for(size)));
        if self.kind == SmudgeKind::Smear && !self.needs_pickup {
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
        ((self.size as f64 / 120.0).round() as usize).clamp(1, 3)
    }

    fn ensure_dep(&mut self, e: f32) {
        if self.dep_key != e.to_bits() || self.dep.is_empty() {
            self.dep = deposit_table(e);
            self.dep_key = e.to_bits();
        }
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
        let (gl, gt) = (x - g as f64 * cellf * 0.5, y - g as f64 * cellf * 0.5);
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
        let (gl, gt) = (x - g as f64 * cellf * 0.5, y - g as f64 * cellf * 0.5);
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
        let mut start = 0;
        if self.needs_pickup {
            let Some(&(x, y)) = pts.first() else { return };
            self.ensure_cell_mask(st);
            self.pick_up(&*doc, x, y);
            start = 1;
        }
        self.ensure_cell_mask(st);
        self.ensure_dep(e as f32);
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

    /// Paint on the brush slides back along it as the brush moves (see `slide`), and where the
    /// brush is touching the canvas the two exchange paint: the carried paint moves towards what
    /// it is touching by the pickup share (more towards the rim, where contact is light, so fresh
    /// canvas keeps entering at the front and flowing back through the brush).
    fn update_grid(&mut self, rg: IRect, x: f64, y: f64, mdx: f64, mdy: f64, pickup: f32, slide: f32) {
        let g = self.g;
        let cellf = self.cell as f64;
        let (sx, sy) = (mdx * slide as f64 / cellf, mdy * slide as f64 / cellf);
        if sx.abs() > 1e-9 || sy.abs() > 1e-9 {
            self.next.clear();
            self.next.resize(g * g, [0.0; 4]);
            for j in 0..g {
                for i in 0..g {
                    self.next[j * g + i] = sample_img(&self.carry, g, g, i as f64 + sx, j as f64 + sy);
                }
            }
            std::mem::swap(&mut self.carry, &mut self.next);
        }
        if pickup <= 0.0 {
            return;
        }
        let (rw, rh) = ((rg.x1 - rg.x0) as usize, (rg.y1 - rg.y0) as usize);
        let (gl, gt) = (x - g as f64 * cellf * 0.5, y - g as f64 * cellf * 0.5);
        let taps = (self.cell as usize).clamp(1, 2);
        for j in 0..g {
            let cy = gt + (j as f64 + 0.5) * cellf;
            for i in 0..g {
                let m = self.cell_mask[j * g + i];
                let a = grid_pickup_share(m, pickup);
                if a <= 0.0 {
                    continue;
                }
                let cx = gl + (i as f64 + 0.5) * cellf;
                let under = tap_avg(&self.work, rw, rh, rg, cx, cy, cellf, taps);
                let c = &mut self.carry[j * g + i];
                for k in 0..4 {
                    c[k] += (under[k] - c[k]) * a;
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
            let sample_every = pickup_interval(self.size, st.length, e);
            if self.pickup_travel + 1e-12 >= sample_every {
                let accumulated = self.pickup_travel;
                self.pickup_travel = 0.0;
                accumulated
            } else {
                0.0
            }
        };
        let pickup = pickup_share(st.pickup, pickup_travel);
        let kind = self.kind;
        let mut sb = fp; // the part of the region the soften blur was made for
        let mut sw = 0usize;
        match kind {
            SmudgeKind::Smear => self.update_grid(rg, x, y, mdx, mdy, pickup, slide(st.length)),
            SmudgeKind::Mix => {
                if pickup > 0.0 {
                    if let Some(target) = self.mix_target(rg, x, y, dir) {
                        let mix = pickup * (1.0 - st.length.clamp(0.0, 1.0).powf(pickup_travel) as f32);
                        let c = &mut self.carry[0];
                        for k in 0..4 {
                            c[k] += (target[k] - c[k]) * mix;
                        }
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
        let (gl, gt) = (x - g as f64 * cellf * 0.5, y - g as f64 * cellf * 0.5);
        let inv_cell = 1.0 / cellf;
        let hard = st.hardness >= 0.999;
        let soft = 1.0 / (1.0 - st.hardness.clamp(0.0, 0.999));
        let inv_half = 1.0 / half;
        let xoff = (fp.x0 - rg.x0) as usize;
        let rows_start = (fp.y0 - rg.y0) as usize;
        let (cov, carry, blurred, dep) = (&self.cov, &self.carry, &self.blurred, &self.dep);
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
                let share = lookup(dep, strength * c);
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
        let pickup = 0.72;
        let one_wide = pickup_share(pickup, 1.0);
        let four_tight = pickup_share(pickup, 0.25);
        let accumulated = 1.0 - (1.0 - four_tight).powi(4);
        assert!((one_wide - accumulated).abs() < 1e-6);
        assert_eq!(pickup_share(0.0, 1.0), 0.0);
        assert_eq!(pickup_share(1.0, 0.08), 1.0);
        assert!(pickup_share(0.8, 0.08) > pickup_share(0.3, 0.08));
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
}
