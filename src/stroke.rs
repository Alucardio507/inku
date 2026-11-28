//! A stroke in progress. Hard-edged square and round brushes use swept integer shapes: the area
//! between consecutive samples is filled exactly, with no gaps, and only newly swept pixels are
//! written. Soft brushes use a subpixel dab engine with cached, supersampled coverage masks; the
//! Blend tool carries and resamples the pixels under its footprint as it moves.

use crate::{
    doc::Doc,
    raster::{IRect, RoundBrush},
    tool::{brush_px, dab_coverage, BrushDirection, Ink, Style},
};

pub struct Stroke {
    style: Style,
    last: Option<IRect>,
    dabs: Option<Dabs>,
    round: Option<RoundBrush>,
    /// Scratch for the spans one sample paints (reused, so a sample allocates nothing).
    spans: Vec<(i32, i32, i32)>,
    /// The blend tool's carried bitmap (None until the stroke has picked something up).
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
        if st.is_hard_round() {
            let r = IRect::square(x, y, brush_px(st.width(pressure)));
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

    /// Smudge/blend, the way painting apps do it: on pointer-down the brush picks up the
    /// pixels under it (nothing is painted yet, so a click changes nothing). Moving it then
    /// stamps that carried bitmap along the path, pixel for pixel, so detail is dragged along
    /// instead of being flattened to one colour, and the brush picks up what it passes over so
    /// colours mix. The opacity setting is the strength: low strength only nudges what is
    /// there, full strength drags paint a long way. Writes go through `Doc::write_row`, which
    /// honours the selection and the one-stroke undo record.
    fn add_blend(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        let st = self.style;
        let size = brush_px(st.width(pressure)).min(SMUDGE_MAX);
        let strength = (st.alpha as f64 * st.opacity_factor(pressure) / 255.0).clamp(0.0, 1.0);

        let Some(mut smudge) = self.smudge.take() else {
            self.smudge = Some(Smudge::new(doc, x, y, size, &st));
            return;
        };
        if smudge.size != size || smudge.shape != (st.roundness, st.hardness) {
            smudge.reshape(size, &st);
        }
        let (last_x, last_y) = smudge.pos;
        let dist = (x - last_x).hypot(y - last_y);
        if dist < 0.25 {
            self.smudge = Some(smudge);
            return;
        }
        if strength > 0.002 {
            // Fractional, antialiased stamps keep the moving bitmap continuous along quick strokes.
            let step = (size as f64 * 0.10).max(0.75);
            let n = (dist / step).ceil().max(1.0) as i32;
            // Per-stamp amounts are scaled by the spacing, so the result does not depend on how
            // finely the path happens to be sampled.
            let e = ((dist / n as f64) / size as f64).clamp(0.01, 1.0) as f32;
            let deposit = deposit_table(strength as f32, e);
            let pickup = pickup_rate(strength as f32, e);
            for k in 1..=n {
                let t = k as f64 / n as f64;
                smudge.stamp(doc, last_x + (x - last_x) * t, last_y + (y - last_y) * t, &deposit, pickup);
            }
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

/// Biggest blend brush (px): its carried bitmap holds four f32 per pixel (16 MB at this size).
const SMUDGE_MAX: i32 = 1024;

/// How much of the carried bitmap a stamp lays down where the brush covers a pixel with
/// coverage `c / 255`: indexed by `c`. Overlapping stamps add up to `strength * coverage`.
fn deposit_table(strength: f32, e: f32) -> [f32; 256] {
    let mut t = [0.0f32; 256];
    for (c, v) in t.iter_mut().enumerate() {
        *v = 1.0 - (1.0 - strength * c as f32 / 255.0).powf(e);
    }
    t
}

/// The fraction of the carried bitmap that one stamp replaces with what is under the brush.
/// Over one brush diameter of travel the bitmap keeps `0.8 * strength^2` of itself: a strong
/// smudge drags colour a long way, a weak one mostly just rubs the surface.
fn pickup_rate(strength: f32, e: f32) -> f32 {
    1.0 - (0.8 * strength * strength).powf(e)
}

/// The blend brush's hand: a bitmap of what was under it, which moves with it.
struct Smudge {
    size: i32,
    /// Where the last sample was.
    pos: (f64, f64),
    /// What the brush carries (premultiplied RGBA, 0..=255), `size` x `size`, row by row.
    carry: Vec<[f32; 4]>,
    /// (roundness, hardness) used to shape the current footprint.
    shape: (f64, f64),
    /// Scratch for the row being written.
    row: Vec<u32>,
}

/// The canvas pixel at (x, y), transparent outside the canvas.
fn pixel_or_blank(doc: &Doc, x: i32, y: i32) -> u32 {
    if x >= 0 && y >= 0 && x < doc.width() && y < doc.height() {
        doc.pixel_at(x, y)
    } else {
        0
    }
}

/// Bilinear sample of the document. Pixel values are sampled at pixel centres (n + 0.5), so
/// dragging the blend brush by a fraction of a pixel does not snap its pickup to a new pixel.
fn sample_doc(doc: &Doc, x: f64, y: f64) -> [f32; 4] {
    let (gx, gy) = (x - 0.5, y - 0.5);
    let (x0, y0) = (gx.floor() as i32, gy.floor() as i32);
    let (tx, ty) = ((gx - x0 as f64) as f32, (gy - y0 as f64) as f32);
    let a = pixel_or_blank(doc, x0, y0).to_ne_bytes();
    let b = pixel_or_blank(doc, x0 + 1, y0).to_ne_bytes();
    let c = pixel_or_blank(doc, x0, y0 + 1).to_ne_bytes();
    let d = pixel_or_blank(doc, x0 + 1, y0 + 1).to_ne_bytes();
    let mut out = [0.0; 4];
    for i in 0..4 {
        let top = a[i] as f32 + (b[i] as f32 - a[i] as f32) * tx;
        let bottom = c[i] as f32 + (d[i] as f32 - c[i] as f32) * tx;
        out[i] = top + (bottom - top) * ty;
    }
    out
}

/// Bilinear sample of a square carried bitmap. Integer coordinates refer to pixel centres.
fn sample_carry(carry: &[[f32; 4]], size: usize, x: f64, y: f64) -> [f32; 4] {
    let max = size.saturating_sub(1) as f64;
    let (x, y) = (x.clamp(0.0, max), y.clamp(0.0, max));
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(size - 1), (y0 + 1).min(size - 1));
    let (tx, ty) = ((x - x0 as f64) as f32, (y - y0 as f64) as f32);
    let (a, b, c, d) = (
        carry[y0 * size + x0],
        carry[y0 * size + x1],
        carry[y1 * size + x0],
        carry[y1 * size + x1],
    );
    let mut out = [0.0; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * tx;
        let bottom = c[i] + (d[i] - c[i]) * tx;
        out[i] = top + (bottom - top) * ty;
    }
    out
}

impl Smudge {
    /// Pick up a subpixel-aligned picture under a brush centred on (x, y).
    fn new(doc: &Doc, x: f64, y: f64, size: i32, st: &Style) -> Smudge {
        let (left, top) = (x - size as f64 * 0.5, y - size as f64 * 0.5);
        let mut carry = Vec::with_capacity(size as usize * size as usize);
        for j in 0..size {
            for i in 0..size {
                carry.push(sample_doc(doc, left + i as f64 + 0.5, top + j as f64 + 0.5));
            }
        }
        Smudge {
            size,
            pos: (x, y),
            carry,
            shape: (st.roundness, st.hardness),
            row: Vec::with_capacity(size as usize),
        }
    }

    /// The brush changed size (pressure) or shape: keep the carried picture, resampled smoothly.
    fn reshape(&mut self, size: i32, st: &Style) {
        if size != self.size {
            let (old, new) = (self.size as usize, size as usize);
            let mut carry = vec![[0.0f32; 4]; new * new];
            for j in 0..new {
                let y = (j as f64 + 0.5) * old as f64 / new as f64 - 0.5;
                for i in 0..new {
                    let x = (i as f64 + 0.5) * old as f64 / new as f64 - 0.5;
                    carry[j * new + i] = sample_carry(&self.carry, old, x, y);
                }
            }
            self.carry = carry;
            self.size = size;
        }
        self.shape = (st.roundness, st.hardness);
    }

    /// Lay the carried bitmap down with the brush centred on (x, y), then pick up what was
    /// there. Position and sampling stay fractional, avoiding pixel jumps on soft strokes.
    fn stamp(&mut self, doc: &mut Doc, x: f64, y: f64, deposit: &[f32; 256], pickup: f32) {
        let size = self.size;
        let half = size as f64 * 0.5;
        let (left, top) = (x - half, y - half);
        let (right, bottom) = (left + size as f64, top + size as f64);
        let (w, h) = (doc.width(), doc.height());
        let (x0, x1) = ((left.floor() as i32).max(0), (right.ceil() as i32).min(w));
        let (y0, y1) = ((top.floor() as i32).max(0), (bottom.ceil() as i32).min(h));
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let (roundness, hardness) = self.shape;
        for cy in y0..y1 {
            self.row.clear();
            let mut changed = false;
            for cx in x0..x1 {
                let under = doc.pixel_at(cx, cy);
                let mut coverage = 0.0;
                for oy in [0.25, 0.75] {
                    for ox in [0.25, 0.75] {
                        let u = (cx as f64 + ox - x) / half;
                        let v = (cy as f64 + oy - y) / half;
                        coverage += dab_coverage(u, v, roundness, hardness) * 0.25;
                    }
                }
                let cov = (coverage * 255.0).round().clamp(0.0, 255.0) as u8;
                if cov == 0 {
                    self.row.push(under);
                    continue;
                }

                // Pixel centre (cx + 0.5) maps to carried-array index (cx - left).
                let local_x = (cx as f64 - left).clamp(0.0, size as f64 - 1.0);
                let local_y = (cy as f64 - top).clamp(0.0, size as f64 - 1.0);
                let carried = sample_carry(&self.carry, size as usize, local_x, local_y);
                let d = under.to_ne_bytes();
                let k = deposit[cov as usize];
                let p = pickup * cov as f32 / 255.0;
                let mut out = [0u8; 4];
                let mut pickup_delta = [0.0f32; 4];
                for c in 0..4 {
                    let dv = d[c] as f32;
                    out[c] = (dv + (carried[c] - dv) * k + 0.5).clamp(0.0, 255.0) as u8;
                    pickup_delta[c] = (dv - carried[c]) * p;
                }
                // Pick up into the carried bitmap with a bilinear splat. A nearest-cell update
                // made the smudge's colour pickup jump by a pixel as the pointer moved subpixels.
                let (ix, iy) = (local_x.floor() as usize, local_y.floor() as usize);
                let (jx, jy) = ((ix + 1).min(size as usize - 1), (iy + 1).min(size as usize - 1));
                let (tx, ty) = ((local_x - ix as f64) as f32, (local_y - iy as f64) as f32);
                for (carry_y, wy) in [(iy, 1.0 - ty), (jy, ty)] {
                    for (carry_x, wx) in [(ix, 1.0 - tx), (jx, tx)] {
                        let weight = wx * wy;
                        if weight == 0.0 { continue; }
                        let slot = &mut self.carry[carry_y * size as usize + carry_x];
                        for c in 0..4 {
                            slot[c] += pickup_delta[c] * weight;
                        }
                    }
                }
                let value = u32::from_ne_bytes(out);
                changed |= value != under;
                self.row.push(value);
            }
            if changed {
                doc.write_row(cy, x0, &self.row);
            }
        }
    }
}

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

/// The dab engine. The brush is stamped along the path between samples, close enough together
/// that the line has no gaps. `cover` remembers the strongest stamp touching each pixel, so the
/// opacity of a stroke does not build up where consecutive soft stamps overlap.
struct Dabs {
    w: i32,
    h: i32,
    /// Strongest stamp (0..=255, quantised to two alpha levels) per pixel.
    cover: Vec<u8>,
    last: Option<Dab>,
    /// Spans to write for each quantised alpha level (`alpha / 2`).
    levels: Vec<Vec<(i32, i32, i32)>>,
    /// Supersampled mask cached for the current unturned brush shape.
    mask: Option<(i32, f64, f64, Vec<u8>)>,
    /// Coverage -> the quantised strength to write, for the strength in `lut_strength`.
    lut: [u8; 256],
    lut_strength: f64,
    /// Follow-the-stroke direction: the angle the footprint has now, and whether the stroke has
    /// moved far enough yet to have one.
    heading: f64,
    has_heading: bool,
    /// State of the random direction's generator.
    rng: u64,
}

/// Supersampling factor for cached masks. Four coverage samples per output pixel give soft edges
/// subpixel stability without requiring a high-resolution canvas buffer.
const MASK_SCALE: i32 = 2;
/// Biggest brush (px) whose supersampled coverage mask is kept (1 MB at this size).
const MASK_MAX: i32 = 512;

/// Coverage samples at the centres of a `size * MASK_SCALE` square mask.
fn build_mask(size: i32, roundness: f64, hardness: f64) -> Vec<u8> {
    let dim = size * MASK_SCALE;
    let half = size as f64 * 0.5;
    let mut cov = vec![0u8; dim as usize * dim as usize];
    for y in 0..dim {
        let v = (y as f64 + 0.5 - dim as f64 * 0.5) / (MASK_SCALE as f64 * half);
        for x in 0..dim {
            let u = (x as f64 + 0.5 - dim as f64 * 0.5) / (MASK_SCALE as f64 * half);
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

impl Dabs {
    fn new(w: i32, h: i32) -> Self {
        Dabs {
            w,
            h,
            cover: vec![0; w.max(0) as usize * h.max(0) as usize],
            last: None,
            levels: vec![Vec::new(); 129],
            mask: None,
            lut: [0; 256],
            lut_strength: -1.0,
            heading: 0.0,
            has_heading: false,
            rng: random_seed(),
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
            self.stamp(doc, st, cur);
            self.last = Some(cur);
            return;
        };
        let dist = (cur.x - prev.x).hypot(cur.y - prev.y);
        if dist < 0.25 && (cur.size - prev.size).abs() < 0.5 && (cur.strength - prev.strength).abs() < 0.02 {
            return; // nothing visible would change (`last` stays: slow drift adds up to a move)
        }
        // Fractional spacing keeps soft edges continuous without oversampling huge brushes.
        let step = (prev.size.min(cur.size) * 0.08).max(0.5);
        let n = (dist / step).ceil().max(1.0) as i32;
        if turns && st.direction == BrushDirection::Follow {
            self.follow(cur.x - prev.x, cur.y - prev.y);
        }
        for k in 1..=n {
            let t = k as f64 / n as f64;
            let lerp = |a: f64, b: f64| a + (b - a) * t;
            let angle = match (turns, st.direction) {
                (true, BrushDirection::Random) => self.random_angle(),
                (true, BrushDirection::Follow) => self.heading,
                _ => 0.0,
            };
            self.stamp(
                doc,
                st,
                Dab { x: lerp(prev.x, cur.x), y: lerp(prev.y, cur.y), size: lerp(prev.size, cur.size), strength: lerp(prev.strength, cur.strength), angle },
            );
        }
        self.last = Some(cur);
    }

    fn stamp(&mut self, doc: &mut Doc, st: &Style, d: Dab) {
        let size = brush_px(d.size);
        let half = size as f64 * 0.5;
        let left = d.x - half;
        let top = d.y - half;
        let strength = (st.alpha as f64 * d.strength).clamp(0.0, 255.0);
        if strength < 0.5 {
            return;
        }
        if strength != self.lut_strength {
            // Quantise to two alpha levels: substantially smoother than the old four-level LUT.
            for c in 0..256usize {
                let raw = (c as f64 / 255.0 * strength).round() as u32;
                self.lut[c] = (((raw + 1) / 2) * 2).min(255) as u8;
            }
            self.lut_strength = strength;
        }

        let turned = d.angle != 0.0;
        let (sin, cos) = d.angle.sin_cos();
        let mask = if !turned && size <= MASK_MAX {
            let stale = self.mask.as_ref().map_or(true, |(s, roundness, hardness, _)| {
                *s != size || *roundness != st.roundness || *hardness != st.hardness
            });
            if stale {
                self.mask = Some((size, st.roundness, st.hardness, build_mask(size, st.roundness, st.hardness)));
            }
            self.mask.take()
        } else {
            None
        };

        // The pixel bounds include fractional edge pixels. A turned square extends further by
        // half * (|cos| + |sin|); its individual coverage is sampled in the brush's own axes.
        let (bx0, by0, bx1, by1) = if turned {
            let e = half * (cos.abs() + sin.abs());
            ((d.x - e).floor() as i32, (d.y - e).floor() as i32, (d.x + e).ceil() as i32, (d.y + e).ceil() as i32)
        } else {
            (left.floor() as i32, top.floor() as i32, (left + size as f64).ceil() as i32, (top + size as f64).ceil() as i32)
        };
        for spans in &mut self.levels {
            spans.clear();
        }
        for y in by0.max(0)..by1.min(self.h) {
            for x in bx0.max(0)..bx1.min(self.w) {
                let cov = match &mask {
                    Some((_, _, _, samples)) => sample_mask(
                        samples,
                        size * MASK_SCALE,
                        (x as f64 + 0.5 - left) * MASK_SCALE as f64 - 0.5,
                        (y as f64 + 0.5 - top) * MASK_SCALE as f64 - 0.5,
                    ),
                    None => {
                        // Four subpixel samples antialias both hard edges and rotated/large brushes.
                        let mut coverage = 0.0;
                        for oy in [0.25, 0.75] {
                            for ox in [0.25, 0.75] {
                                let (dx, dy) = (x as f64 + ox - d.x, y as f64 + oy - d.y);
                                let (u, v) = if turned {
                                    ((dx * cos + dy * sin) / half, (-dx * sin + dy * cos) / half)
                                } else {
                                    (dx / half, dy / half)
                                };
                                coverage += dab_coverage(u, v, st.roundness, st.hardness) * 0.25;
                            }
                        }
                        (coverage * 255.0).round().clamp(0.0, 255.0) as u8
                    }
                };
                if cov == 0 {
                    continue;
                }
                let alpha = self.lut[cov as usize];
                let i = y as usize * self.w as usize + x as usize;
                if alpha == 0 || alpha <= self.cover[i] {
                    continue;
                }
                self.cover[i] = alpha;
                let spans = &mut self.levels[(alpha as usize + 1) / 2];
                match spans.last_mut() {
                    Some(span) if span.0 == y && span.2 == x => span.2 = x + 1,
                    _ => spans.push((y, x, x + 1)),
                }
            }
        }
        if !turned {
            self.mask = mask;
        }
        for (level, spans) in self.levels.iter().enumerate() {
            if !spans.is_empty() {
                doc.paint_alpha(spans, Ink { alpha: (level * 2).min(255) as u8, ..st.ink() });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::{BrushDirection, BrushOpts, Tool};

    fn stroke_of(opts: BrushOpts) -> (Doc, Stroke) {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        (d, Stroke::new(Tool::Pen.style().with_brush(&opts)))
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
        assert_eq!(alpha(100), 255);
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
        assert_eq!(d.pixel_at(50, 50).to_ne_bytes()[3], 128);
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
}
