//! The wheel's geometry: where the hue ring and the lightness/chroma square are, the maths
//! between a point and a colour, and the gamut each hue reaches.

use super::*;

pub(super) const RING_L: f64 = 0.75;

pub(super) const RING_C: f64 = 0.12;

/// The OKLCH hue ring's colours, one per 1/1024 turn (computed once: finding the gamut edge
/// for every pixel of the ring would be a waste).
pub(super) const RING_STEPS: usize = 1024;

pub(super) fn oklch_ring_colours() -> &'static [Rgb] {
    static LUT: OnceLock<Vec<Rgb>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..RING_STEPS)
            .map(|i| {
                let h = i as f64 / RING_STEPS as f64;
                oklch_to_rgb(RING_L, RING_C.min(max_chroma(RING_L, h)), h)
            })
            .collect()
    })
}

/// The colour of the hue ring at `hue`.
pub(super) fn ring_colour(hue: f64) -> Rgb {
    oklch_ring_colours()[((hue.rem_euclid(1.0) * RING_STEPS as f64) as usize).min(RING_STEPS - 1)]
}

pub(super) type P = (f64, f64);

/// Where things are in a square wheel of `size` logical pixels: the hue ring, and inside it the
/// lightness/chroma square (in a circle of radius `inner_r`).
#[derive(Clone, Copy, Debug)]
pub struct Geo {
    pub size: f64,
    pub ring_in: f64,
    pub ring_out: f64,
    pub(super) inner_r: f64,
}

impl Geo {
    pub fn new(size: f64, ring_width: f64) -> Geo {
        let ring_out = size / 2.0 - size * 0.03;
        let ring_in = ring_out - ring_width;
        Geo { size, ring_in, ring_out, inner_r: ring_in - size * 0.045 }
    }

    pub(super) fn centre(&self) -> P {
        (self.size / 2.0, self.size / 2.0)
    }

    /// Hue of the ring at `p` (the angle from the centre).
    pub fn hue_at(&self, p: P) -> f64 {
        let (cx, cy) = self.centre();
        (p.1 - cy).atan2(p.0 - cx).rem_euclid(2.0 * PI) / (2.0 * PI)
    }

    /// Is `p` on the ring (a little generous at the inner edge, for a fat fingertip or pen)?
    pub fn on_ring(&self, p: P) -> bool {
        let (cx, cy) = self.centre();
        (p.0 - cx).hypot(p.1 - cy) >= self.ring_in - 3.0
    }

    /// The OKLCH wheel's square (left, top, side): the biggest one that fits in the ring.
    pub(super) fn square(&self) -> (f64, f64, f64) {
        let (cx, cy) = self.centre();
        let half = self.inner_r / SQRT_2;
        (cx - half, cy - half, 2.0 * half)
    }

    /// Lightness and chroma at `p`: lightness runs up the square, chroma to the right, from 0
    /// to `cmax` (see `plane_range`). Points outside the square give its nearest edge.
    pub fn lc_at(&self, p: P, cmax: f64) -> (f64, f64) {
        let (left, top, side) = self.square();
        let l = 1.0 - ((p.1 - top) / side).clamp(0.0, 1.0);
        let c = ((p.0 - left) / side).clamp(0.0, 1.0) * cmax;
        (l, c)
    }

    /// The colour a drag on the square picks at `p` for `hue`: (lightness, chroma to keep).
    /// Inside the hue's gamut that is just what is under the pointer. Outside it (past the
    /// gamut's edge, or out of the square altogether) it is the gamut's nearest point. The gamut
    /// is a lens with a sharp corner at its most colourful point (the cusp), so every pointer
    /// out beyond that corner, a whole wedge of directions, lands exactly on it: dragging far
    /// out right picks the most saturated colour however the hand wobbles, and only a clear move
    /// up or down slides it along the light or dark edge. The chroma kept is the one asked for
    /// further out (as `lc_at` gives it), so a later hue change can show more if it has room.
    pub fn pick_lc(&self, p: P, hue: f64) -> (f64, f64) {
        let cmax = plane_range(hue);
        let (l, c) = self.lc_at(p, cmax);
        let (left, top, side) = self.square();
        let inside = (left..=left + side).contains(&p.0) && (top..=top + side).contains(&p.1);
        if inside && c <= max_chroma(l, hue) {
            return (l, c);
        }
        let mut boundary = gamut_outline(hue);
        boundary.push((0.0, 0.0)); // (down the grey axis, back to black)
        let to_px = |(l, c): (f64, f64)| (left + c / cmax * side, top + (1.0 - l) * side);
        let mut best = (f64::INFINITY, boundary[0]);
        for w in boundary.windows(2) {
            let (a, b) = (to_px(w[0]), to_px(w[1]));
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 0.0 { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
            let q = (a.0 + t * dx, a.1 + t * dy);
            let d = (p.0 - q.0).hypot(p.1 - q.1);
            if d < best.0 {
                let lc = (w[0].0 + t * (w[1].0 - w[0].0), w[0].1 + t * (w[1].1 - w[0].1));
                best = (d, lc);
            }
        }
        let (bl, bc) = best.1;
        let bl = bl.clamp(0.0, 1.0);
        // On the curved edge keep the further-out chroma asked for; on the grey axis, none.
        (bl, if bc > 1e-6 { c.max(bc) } else { 0.0 })
    }

    /// Where lightness `l` and chroma `c` sit in the square.
    pub fn lc_point(&self, l: f64, c: f64, cmax: f64) -> P {
        let (left, top, side) = self.square();
        (left + (c / cmax).clamp(0.0, 1.0) * side, top + (1.0 - l.clamp(0.0, 1.0)) * side)
    }

    /// The hue marker's place on the ring.
    pub fn ring_point(&self, hue: f64) -> P {
        let (cx, cy) = self.centre();
        let r = (self.ring_in + self.ring_out) / 2.0;
        let a = hue * 2.0 * PI;
        (cx + r * a.cos(), cy + r * a.sin())
    }
}

/// The most chroma any lightness can have at `hue` inside sRGB (the gamut's "cusp").
pub fn cusp_chroma(hue: f64) -> f64 {
    (1..=48).map(|i| max_chroma(i as f64 / 48.0, hue)).fold(0.0, f64::max)
}

/// The edge of `hue`'s gamut in the lightness/chroma plane, as (l, c) points from black up
/// the most colourful edge to white (the grey axis closes it). The cusp is found exactly and
/// is one of the points, so a pick that snaps to it gets the truly most saturated colour.
pub(super) fn gamut_outline(hue: f64) -> Vec<(f64, f64)> {
    const N: usize = 96;
    let mut pts: Vec<(f64, f64)> = (0..=N).map(|i| {
        let l = i as f64 / N as f64;
        (l, max_chroma(l, hue))
    }).collect();
    pts[0].1 = 0.0; // (black and white have no chroma; the search leaves a crumb)
    pts[N].1 = 0.0;
    let k = (1..N).max_by(|&a, &b| pts[a].1.total_cmp(&pts[b].1)).unwrap_or(N / 2);
    let (mut lo, mut hi) = (pts[k - 1].0, pts[k + 1].0);
    for _ in 0..40 {
        let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if max_chroma(m1, hue) < max_chroma(m2, hue) { lo = m1 } else { hi = m2 }
    }
    let l = 0.5 * (lo + hi);
    let cusp = (l, max_chroma(l, hue));
    let at = if l < pts[k].0 { k } else { k + 1 };
    if cusp.1 >= pts[k].1 {
        pts.insert(at, cusp);
    }
    pts
}

/// What the right edge of the lightness/chroma square stands for at `hue`: just past the
/// cusp, so the whole gamut of that hue fills the square instead of a small corner of a
/// square sized for the most colourful hue of all.
pub fn plane_range(hue: f64) -> f64 {
    (cusp_chroma(hue) * 1.06).clamp(0.05, CMAX)
}
