//! The CPU reference of the brush pixel maths (tests only; see the parent module's notes): the
//! blend functions, `Paint` and quantising. The GPU's WGSL must match it.

use super::{AlphaLock, BlendMode};

impl BlendMode {
    /// Does the mode work on the three channels independently?
    fn separable(self) -> bool {
        !matches!(self, BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity)
    }
}

// ---- the blend functions B(backdrop, source), colours in 0..=1 -------------------------------

#[inline]
pub(super) fn hard_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        cb * (2.0 * cs)
    } else {
        let s = 2.0 * cs - 1.0;
        cb + s - cb * s
    }
}

#[inline]
pub(super) fn soft_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        cb - (1.0 - 2.0 * cs) * cb * (1.0 - cb)
    } else {
        let d = if cb <= 0.25 { ((16.0 * cb - 12.0) * cb + 4.0) * cb } else { cb.sqrt() };
        cb + (2.0 * cs - 1.0) * (d - cb)
    }
}

/// The separable modes: one channel of the backdrop `cb` and of the source `cs`, both straight
/// (not premultiplied) and in 0..=1.
#[inline]
pub(super) fn blend_channel(mode: BlendMode, cb: f32, cs: f32) -> f32 {
    match mode {
        BlendMode::Multiply => cb * cs,
        BlendMode::Screen => cb + cs - cb * cs,
        BlendMode::Overlay => hard_light(cs, cb),
        BlendMode::HardLight => hard_light(cb, cs),
        BlendMode::SoftLight => soft_light(cb, cs),
        BlendMode::Darken => cb.min(cs),
        BlendMode::Lighten => cb.max(cs),
        BlendMode::ColorDodge => {
            if cb <= 0.0 {
                0.0
            } else if cs >= 1.0 {
                1.0
            } else {
                (cb / (1.0 - cs)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if cb >= 1.0 {
                1.0
            } else if cs <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - cb) / cs).min(1.0)
            }
        }
        BlendMode::LinearBurn => (cb + cs - 1.0).max(0.0),
        BlendMode::Add => (cb + cs).min(1.0),
        BlendMode::Difference => (cb - cs).abs(),
        BlendMode::Exclusion => cb + cs - 2.0 * cb * cs,
        _ => cs,
    }
}

#[inline]
pub(super) fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

pub(super) fn clip_color(c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    let mut c = c;
    if n < 0.0 {
        let d = l - n;
        for v in c.iter_mut() {
            *v = l + (*v - l) * l / d;
        }
    }
    if x > 1.0 {
        let d = x - l;
        for v in c.iter_mut() {
            *v = l + (*v - l) * (1.0 - l) / d;
        }
    }
    c
}

pub(super) fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
pub(super) fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

pub(super) fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let mx = c[0].max(c[1]).max(c[2]);
    let mn = c[0].min(c[1]).min(c[2]);
    if mx > mn {
        let k = s / (mx - mn);
        [(c[0] - mn) * k, (c[1] - mn) * k, (c[2] - mn) * k]
    } else {
        [0.0; 3]
    }
}

/// The non-separable modes (hue, saturation, colour, luminosity), on whole straight RGB colours.
pub(super) fn blend_rgb(mode: BlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    match mode {
        BlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        BlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        BlendMode::Color => set_lum(cs, lum(cb)),
        BlendMode::Luminosity => set_lum(cb, lum(cs)),
        _ => cs,
    }
}

// ---- painting ---------------------------------------------------------------------------------

/// The blended colour B(Cb, Cs) of a mode, both straight and in 0..=1. Behind adds nothing over
/// paint, so its B is the backdrop.
#[inline]
pub(super) fn blended(mode: BlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    match mode {
        BlendMode::Normal => cs,
        BlendMode::Behind => cb,
        m if m.separable() => [blend_channel(m, cb[0], cs[0]), blend_channel(m, cb[1], cs[1]), blend_channel(m, cb[2], cs[2])],
        m => blend_rgb(m, cb, cs),
    }
}

/// What a brush paints with: the ink colour and how it combines with the layer. Built once per
/// stroke; `over` is the per-pixel kernel.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub mode: BlendMode,
    /// Where it may paint (see `AlphaLock`); the eraser ignores it.
    pub lock: AlphaLock,
    /// Straight ink colour, 0..=255 (exact byte values, so a solid stroke is exactly the ink).
    pub ink: [f32; 3],
    /// The eraser: removes opacity instead of adding colour.
    pub erase: bool,
    /// "Opacity sets pixels directly" (see `tool::BrushOpts::direct`).
    pub direct: bool,
}

impl Paint {
    /// `pixel` is the tool's ink (premultiplied, opaque, or 0 for the eraser).
    pub fn new(mode: BlendMode, pixel: u32, direct: bool) -> Paint {
        let [r, g, b, a] = pixel.to_ne_bytes();
        Paint { mode, lock: AlphaLock::Off, ink: [r as f32, g as f32, b as f32], erase: a == 0, direct }
    }

    pub fn with_lock(self, lock: AlphaLock) -> Paint {
        Paint { lock, ..self }
    }

    /// Paint this ink at opacity `sa` (0..=1) over the layer pixel `base`. The result is
    /// premultiplied on the 0..=255 scale and not yet rounded (see `pack`). Pure: the same
    /// `base` and `sa` always give the same pixel, which is what lets a stroke be repainted
    /// from the pixels it started on without ever piling up.
    #[inline]
    pub fn over(&self, base: u32, sa: f32) -> [f32; 4] {
        if self.erase || self.lock == AlphaLock::Off {
            return self.unlocked(base, sa);
        }
        let [r, g, b, a] = base.to_ne_bytes();
        let pb = [r as f32, g as f32, b as f32];
        let ab = a as f32;
        if self.lock == AlphaLock::On {
            // The straight colour moves towards the blend by `sa`; the opacity stays.
            if ab <= 0.0 {
                return [pb[0], pb[1], pb[2], ab];
            }
            let cb = [pb[0] / ab, pb[1] / ab, pb[2] / ab];
            let cs = [self.ink[0] / 255.0, self.ink[1] / 255.0, self.ink[2] / 255.0];
            let bl = blended(self.mode, cb, cs);
            let k = 1.0 - sa;
            return [(cb[0] * k + bl[0] * sa) * ab, (cb[1] * k + bl[1] * sa) * ab, (cb[2] * k + bl[2] * sa) * ab, ab];
        }
        // Reverse: the unlocked result, in as far as the layer is empty.
        let o = self.unlocked(base, sa);
        let e = 1.0 - ab / 255.0;
        let f = 1.0 - e;
        [pb[0] * f + o[0] * e, pb[1] * f + o[1] * e, pb[2] * f + o[2] * e, ab * f + o[3] * e]
    }

    /// `over` without the alpha lock.
    #[inline]
    fn unlocked(&self, base: u32, sa: f32) -> [f32; 4] {
        let [r, g, b, a] = base.to_ne_bytes();
        let pb = [r as f32, g as f32, b as f32];
        let ab = a as f32;
        let k = 1.0 - sa;
        if self.erase {
            if self.direct {
                // The eraser leaves at most `1 - sa` of the opacity: erasing again takes no more.
                let cap = 255.0 * k;
                if ab <= cap {
                    return [pb[0], pb[1], pb[2], ab];
                }
                let s = cap / ab;
                return [pb[0] * s, pb[1] * s, pb[2] * s, cap];
            }
            return [pb[0] * k, pb[1] * k, pb[2] * k, ab * k];
        }
        let ink = self.ink;
        match self.mode {
            BlendMode::Normal => {
                if self.direct {
                    [ink[0] * sa, ink[1] * sa, ink[2] * sa, 255.0 * sa]
                } else {
                    [pb[0] * k + ink[0] * sa, pb[1] * k + ink[1] * sa, pb[2] * k + ink[2] * sa, ab * k + 255.0 * sa]
                }
            }
            BlendMode::Behind => {
                let w = sa * (1.0 - ab / 255.0);
                [pb[0] + ink[0] * w, pb[1] + ink[1] * w, pb[2] + ink[2] * w, ab + 255.0 * w]
            }
            mode => {
                // W3C: Co = (1 - ab) * as * Cs + (1 - as) * Cb' + as * ab * B(Cb, Cs), with Cb'
                // the premultiplied backdrop and Cb, Cs straight.
                let abn = ab / 255.0;
                let cs = [ink[0] / 255.0, ink[1] / 255.0, ink[2] / 255.0];
                let bl = if abn > 0.0 { blended(mode, [pb[0] / ab, pb[1] / ab, pb[2] / ab], cs) } else { cs };
                let under = (1.0 - abn) * sa;
                let both = sa * abn * 255.0;
                [
                    under * ink[0] + k * pb[0] + both * bl[0],
                    under * ink[1] + k * pb[1] + both * bl[1],
                    under * ink[2] + k * pb[2] + both * bl[2],
                    ab * k + 255.0 * sa,
                ]
            }
        }
    }
}

// ---- quantising --------------------------------------------------------------------------------

/// Quantise a premultiplied pixel (0..=255 floats) to bytes, rounding up where the fraction is at
/// least `1 - t` (`t` = 0.5 is rounding to nearest). The same `t` for all four channels: a grey
/// stays grey and colour never goes above alpha.
#[inline]
pub fn pack_at(v: [f32; 4], t: f32) -> u32 {
    let a = (v[3] + t).floor().clamp(0.0, 255.0);
    let q = |c: f32| (c + t).floor().clamp(0.0, a);
    u32::from_ne_bytes([q(v[0]) as u8, q(v[1]) as u8, q(v[2]) as u8, a as u8])
}

/// The rounding threshold of canvas pixel (`x`, `y`) in the stroke numbered `seed` (see the
/// module notes): frac(x a1 + y a2 + seed / phi) in 32-bit fixed point, so the GPU computes the
/// very same bits, spread over [1/64, 63/64]: a value a float error away from a whole level (a
/// colour that went through linear light and back is up to a few thousandths off) still lands
/// on it. Only a stroke changing a pixel by less than 1/64 of a level can still round away.
#[inline]
pub fn threshold(x: i32, y: i32, seed: u32) -> f32 {
    let h = (x as u32)
        .wrapping_mul(R2_X)
        .wrapping_add((y as u32).wrapping_mul(R2_Y))
        .wrapping_add(seed.wrapping_mul(GOLDEN));
    THRESHOLD_MIN + (h >> 24) as f32 * THRESHOLD_STEP
}

pub(super) const THRESHOLD_MIN: f32 = 1.0 / 64.0;
/// 256 even steps from `THRESHOLD_MIN` to `1 - THRESHOLD_MIN`.
pub(super) const THRESHOLD_STEP: f32 = (1.0 - 2.0 * THRESHOLD_MIN) / 255.0;

// 2^32 times the R2 sequence's two constants (1/g and 1/g^2, g the plastic number) and times
// 1/phi. The WGSL in `THRESHOLD_WGSL` must use the same.
pub(super) const R2_X: u32 = 3_242_174_889;
pub(super) const R2_Y: u32 = 2_447_445_414;
pub(super) const GOLDEN: u32 = 2_654_435_769;
