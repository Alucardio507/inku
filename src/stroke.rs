//! A stroke in progress. Each input sample becomes a snapped square; the area
//! swept between consecutive squares is filled exactly (see raster.rs), so the
//! line follows every hardware sample with no smoothing, no lag and no gaps. Only the newly
//! swept pixels are written, so cost depends on how far the brush moved, not on its size.
//!
//! That is the original brush. A hard-edged round or rounded-square brush is swept the same
//! way (raster::RoundBrush: the hull of the outlines of the two end shapes, one span per pixel
//! row), so it costs about what the square does. Only a soft brush, or one whose opacity follows
//! the pressure (the dock's brush editor), is drawn by the dab engine below.

use crate::{
    doc::Doc,
    raster::{IRect, RoundBrush},
    tool::{brush_px, dab_coverage, Style},
};

pub struct Stroke {
    style: Style,
    last: Option<IRect>,
    dabs: Option<Dabs>,
    round: Option<RoundBrush>,
    /// Scratch for the spans one sample paints (reused, so a sample allocates nothing).
    spans: Vec<(i32, i32, i32)>,
}

impl Stroke {
    /// `style` is the tool's style when the stroke begins; the dock/scroll wheel may update it
    /// while the pointer is down.
    pub fn new(style: Style) -> Self {
        Self { style, last: None, dabs: None, round: None, spans: Vec::new() }
    }

    pub fn style(&self) -> Style {
        self.style
    }

    /// Update the active stroke's style. Brush-size changes are applied on the next sample;
    /// the existing last dab/square is retained so the transition is swept continuously.
    pub fn set_style(&mut self, style: Style) {
        self.style = style;
    }

    /// Add one sample (canvas-space position, raw pressure 0..1).
    pub fn add(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        let st = self.style;
        if st.is_hard_round() {
            let r = IRect::square(x, y, brush_px(st.width(pressure)));
            if self.last == Some(r) {
                return; // would change nothing
            }
            let (w, h) = (doc.width(), doc.height());
            let brush = self.round.get_or_insert_with(|| RoundBrush::new(st.roundness));
            self.spans.clear();
            brush.sweep(self.last, r, w, h, &mut self.spans);
            doc.paint_alpha(&self.spans, st.pixel, st.alpha);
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
}

/// One stamp of the brush: where, how big (pixels, not yet rounded) and the fraction of the
/// opacity setting it applies.
#[derive(Clone, Copy)]
struct Dab {
    x: f64,
    y: f64,
    size: f64,
    strength: f64,
}

/// The dab engine. The brush is stamped along the path between samples, close enough together
/// that the line has no gaps. `cover` remembers, for every pixel of the canvas, the strongest
/// stamp that has touched it in this stroke; a pixel is written only when a stamp is stronger
/// than that. So the stroke's opacity is the same however often stamps overlap (just as with the
/// square brush: a stroke at 50% is 50% everywhere), and a soft edge never lightens a pixel that
/// the middle of an earlier stamp made darker.
struct Dabs {
    w: i32,
    h: i32,
    /// Strongest stamp (0..=255, in steps of 4) per pixel. (Zeroed memory: costs only what is touched.)
    cover: Vec<u8>,
    last: Option<Dab>,
    /// Spans to write for the stamp being drawn, by strength level (`alpha / 4`).
    levels: Vec<Vec<(i32, i32, i32)>>,
    /// The brush's coverage (0..=255) for one size, kept for the next stamp: the shape does not
    /// change within a stroke, so it is worked out once per size instead of once per pixel per
    /// stamp. (Only for brushes up to MASK_MAX; a bigger one evaluates the shape directly.)
    mask: Option<(i32, Vec<u8>)>,
    /// Coverage -> the stepped strength to write, for the strength in `lut_strength`.
    lut: [u8; 256],
    lut_strength: f64,
}

/// Biggest brush (px) whose coverage mask is kept (1 MB).
const MASK_MAX: i32 = 1024;

/// Coverage (0..=255) of every pixel of a `size` x `size` stamp.
fn build_mask(size: i32, roundness: f64, hardness: f64) -> Vec<u8> {
    let half = size as f64 * 0.5;
    let mut cov = vec![0u8; size as usize * size as usize];
    for y in 0..size {
        let v = (y as f64 + 0.5 - half) / half;
        for x in 0..size {
            let c = dab_coverage((x as f64 + 0.5 - half) / half, v, roundness, hardness);
            cov[y as usize * size as usize + x as usize] = (c * 255.0).round() as u8;
        }
    }
    cov
}

impl Dabs {
    fn new(w: i32, h: i32) -> Self {
        Dabs {
            w,
            h,
            cover: vec![0; w.max(0) as usize * h.max(0) as usize],
            last: None,
            levels: vec![Vec::new(); 65],
            mask: None,
            lut: [0; 256],
            lut_strength: -1.0,
        }
    }

    fn add(&mut self, doc: &mut Doc, st: &Style, x: f64, y: f64, pressure: f64) {
        let cur = Dab { x, y, size: st.width(pressure).max(1.0), strength: st.opacity_factor(pressure) };
        let Some(prev) = self.last else {
            self.stamp(doc, st, cur);
            self.last = Some(cur);
            return;
        };
        let dist = (cur.x - prev.x).hypot(cur.y - prev.y);
        if dist < 0.25 && (cur.size - prev.size).abs() < 0.5 && (cur.strength - prev.strength).abs() < 0.02 {
            return; // nothing visible would change (`last` stays: slow drift adds up to a move)
        }
        // Stamps closer than a few percent of the brush leave no scallops on its edge.
        let step = (prev.size.min(cur.size) * 0.08).max(0.5);
        let n = (dist / step).ceil().max(1.0) as i32;
        for k in 1..=n {
            let t = k as f64 / n as f64;
            let lerp = |a: f64, b: f64| a + (b - a) * t;
            self.stamp(
                doc,
                st,
                Dab { x: lerp(prev.x, cur.x), y: lerp(prev.y, cur.y), size: lerp(prev.size, cur.size), strength: lerp(prev.strength, cur.strength) },
            );
        }
        self.last = Some(cur);
    }

    fn stamp(&mut self, doc: &mut Doc, st: &Style, d: Dab) {
        let size = brush_px(d.size);
        let r = IRect::square(d.x, d.y, size); // the same snapping as the cursor's footprint
        let half = size as f64 * 0.5;
        let (cx, cy) = (r.x0 as f64 + half, r.y0 as f64 + half);
        let strength = (st.alpha as f64 * d.strength).clamp(0.0, 255.0);
        if strength < 0.5 {
            return;
        }
        if strength != self.lut_strength {
            // In steps of 4: at most 64 strengths to write per stamp.
            for c in 0..256usize {
                let a = ((c as f64 / 255.0 * strength).round() as u32 + 3) / 4 * 4;
                self.lut[c] = a.min(255) as u8;
            }
            self.lut_strength = strength;
        }
        let mask = if size <= MASK_MAX {
            if self.mask.as_ref().map_or(true, |(s, _)| *s != size) {
                self.mask = Some((size, build_mask(size, st.roundness, st.hardness)));
            }
            self.mask.take()
        } else {
            None
        };
        for l in &mut self.levels {
            l.clear();
        }
        for y in r.y0.max(0)..r.y1.min(self.h) {
            let v = (y as f64 + 0.5 - cy) / half;
            for x in r.x0.max(0)..r.x1.min(self.w) {
                let cov = match &mask {
                    Some((_, m)) => m[((y - r.y0) * size + (x - r.x0)) as usize],
                    None => (dab_coverage((x as f64 + 0.5 - cx) / half, v, st.roundness, st.hardness) * 255.0).round() as u8,
                };
                if cov == 0 {
                    continue;
                }
                let a = self.lut[cov as usize];
                let i = y as usize * self.w as usize + x as usize;
                if a == 0 || a <= self.cover[i] {
                    continue;
                }
                self.cover[i] = a;
                let spans = &mut self.levels[(a as usize + 3) / 4];
                match spans.last_mut() {
                    Some(s) if s.0 == y && s.2 == x => s.2 = x + 1,
                    _ => spans.push((y, x, x + 1)),
                }
            }
        }
        self.mask = mask;
        for (level, spans) in self.levels.iter().enumerate() {
            if !spans.is_empty() {
                doc.paint_alpha(spans, st.pixel, (level * 4).min(255) as u8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::{BrushOpts, Tool};

    fn stroke_of(opts: BrushOpts) -> (Doc, Stroke) {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        (d, Stroke::new(Tool::Pen.style().with_brush(&opts)))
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
    fn a_line_has_no_gaps() {
        let (mut d, mut s) = stroke_of(BrushOpts { roundness: 1.0, size_pressure: false, ..BrushOpts::default() });
        s.add(&mut d, 20.0, 100.0, 1.0);
        s.add(&mut d, 180.0, 100.0, 1.0); // one long jump
        assert!((20..=180).all(|x| d.pixel_at(x, 100) != 0));
    }
}
