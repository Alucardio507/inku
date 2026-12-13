//! The ink engine's CPU reference kernels (tests only): a stamp and a sweep raised into the
//! stroke alpha and repainted from the pixels the stroke began on. Twins of `gpu_ink`, kept
//! matching it: the tests compare them.

use super::*;
use crate::blend::{pack_at, threshold, Paint};

/// The CPU reference's state for one stroke.
pub(super) struct Reference {
    w: i32,
    h: i32,
    /// Canvas width in tiles.
    tw: i32,
    /// The stroke alpha (0..=65535) of every pixel, in tiles of `TILE` x `TILE`, allocated where
    /// the stroke goes.
    acc: Vec<Option<Box<[u16]>>>,
    mask: Option<Mask>,
    // Scratch, reused so a stamp allocates nothing.
    cov: Vec<f32>,
    alpha: Vec<f32>,
    row_span: Vec<(i32, i32)>,
    base: Vec<u32>,
    out: Vec<u32>,
}

impl Reference {
    pub(super) fn new(w: i32, h: i32) -> Self {
        let tw = (w + TILE - 1) / TILE;
        let th = (h + TILE - 1) / TILE;
        Reference {
            w,
            h,
            tw,
            acc: (0..(tw.max(0) * th.max(0))).map(|_| None).collect(),
            mask: None,
            cov: Vec::new(),
            alpha: Vec::new(),
            row_span: Vec::new(),
            base: Vec::new(),
            out: Vec::new(),
        }
    }

    /// A stamp; `flow_lut` is the stroke's build-up table (`Dabs::ensure_flow_lut`).
    pub(super) fn stamp(&mut self, doc: &mut Doc, st: &BrushProgram, d: Dab, flow_lut: &[f32]) {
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
        if st.grain.strength > 0.0 {
            // The paper's grain, fixed to the canvas (see `texture`).
            let (strength, inv) = (st.grain.strength as f32, (1.0 / st.grain.scale) as f32);
            for y in r.y0..r.y1 {
                let row = &mut cov[(y - r.y0) as usize * bw..][..bw];
                for (i, c) in row.iter_mut().enumerate() {
                    *c *= crate::brush::texture::grain_factor(r.x0 + i as i32, y, strength, inv);
                }
            }
        }

        // Raise the stroke alpha under the stamp, remembering what changed on each row.
        let flow = d.flow.clamp(0.01, 1.0) as f32;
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
                            let ak = flow_lut[(af * 1023.0 + 0.5) as usize];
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
        let paint = Paint::new(st.paint_mode, st.pixel, st.direct).with_lock(st.alpha_lock);
        let opacity = st.alpha as f32 / 255.0;
        let seed = doc.stroke_seed();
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
                let t = threshold(xa + i as i32, y, seed);
                out.push(if a < 0.001 { base[i] } else { pack_at(paint.over(base[i], a), t) });
            }
            doc.write_row(y, xa, &out);
        }
        self.cov = cov;
        self.alpha = alpha;
        self.row_span = spans;
        self.base = base;
        self.out = out;
    }

    /// The CPU twin of a sweep on the GPU: raise the stroke alpha to full on its spans and
    /// repaint the pixels that rose, from the pixels the stroke began on. Touches only the
    /// pixels of the spans (the new ones), so a huge brush costs a thin strip per step.
    /// A sweep: `rows` holds its spans, one entry per row of `rect`.
    pub(super) fn sweep(&mut self, doc: &mut Doc, st: &BrushProgram, rect: IRect, rows: &[[i32; 4]]) {
        const FULL: u16 = 65535;
        let paint = Paint::new(st.paint_mode, st.pixel, st.direct).with_lock(st.alpha_lock);
        let opacity = st.alpha as f32 / 255.0;
        let seed = doc.stroke_seed();
        let mut base = std::mem::take(&mut self.base);
        let mut out = std::mem::take(&mut self.out);
        for y in rect.y0..rect.y1 {
            let row = rows[(y - rect.y0) as usize];
            for (a, b) in [(row[0], row[1]), (row[2], row[3])] {
                if a >= b {
                    continue;
                }
                let (mut lo, mut hi) = (i32::MAX, i32::MIN);
                let mut x = a;
                while x < b {
                    let tx = x / TILE;
                    let seg_end = b.min((tx + 1) * TILE);
                    let tile = self.acc[((y / TILE) * self.tw + tx) as usize]
                        .get_or_insert_with(|| vec![0u16; (TILE * TILE) as usize].into_boxed_slice());
                    let row0 = ((y % TILE) * TILE) as usize;
                    for xx in x..seg_end {
                        let slot = &mut tile[row0 + (xx % TILE) as usize];
                        if *slot < FULL {
                            *slot = FULL;
                            lo = lo.min(xx);
                            hi = hi.max(xx + 1);
                        }
                    }
                    x = seg_end;
                }
                if lo >= hi {
                    continue;
                }
                // Full stroke alpha: the same repaint as a stamp's (`stamp`).
                let n = (hi - lo) as usize;
                base.clear();
                base.resize(n, 0);
                doc.read_row(y, lo, &mut base, true);
                out.clear();
                out.extend(base.iter().enumerate().map(|(i, &p)| {
                    if opacity < 0.001 { p } else { pack_at(paint.over(p, opacity), threshold(lo + i as i32, y, seed)) }
                }));
                doc.write_row(y, lo, &out);
            }
        }
        self.base = base;
        self.out = out;
    }
}
