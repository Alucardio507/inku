//! The pixel maths of the brush engines: blend modes, dithering and the colour spaces the Blend
//! tool mixes in. Everything here is pure (no `Doc`, no GTK), so it is cheap to test exhaustively
//! and the same kernels can later serve layer blend modes.
//!
//! Conventions
//!   * Pixels are premultiplied RGBA bytes, packed in a native-endian `u32` (see `tool::pixel`).
//!   * Kernels work in `f32` on the 0..=255 scale (so a byte round-trips exactly) and only
//!     quantise once, at the very end, in `pack`.
//!   * Blend modes follow the W3C "Compositing and Blending" formulas, computed on the colours as
//!     stored (sRGB-encoded), which is what Photoshop, Krita, Clip Studio and Procreate do. A
//!     brush blends with the *layer it paints on*.
//!
//! Dithering
//!   * A soft, low-opacity stroke has only a few dozen distinct 8-bit alpha levels across its
//!     edge, which shows up as rings. The dab engine's `pack` rounds with a *static, low-
//!     discrepancy* threshold (`dither`, interleaved gradient noise) instead of to nearest: the
//!     expected value stays exact, gradients stay smooth, and the pattern is far less visible
//!     than white noise. One threshold is shared by all four channels of a pixel, so a
//!     premultiplied pixel never ends up with colour > alpha.
//!   * The Blend tool does not dither at all (see `stroke::Smudge`): it keeps each pixel's
//!     rounding error and feeds it back into the next stamp, so weak smudges accumulate exactly
//!     and nothing is random.

use std::sync::OnceLock;

/// How a brush's ink combines with the pixels already on the layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    SoftLight,
    HardLight,
    Darken,
    Lighten,
    ColorDodge,
    ColorBurn,
    LinearBurn,
    /// "Linear dodge": adds the colours.
    Add,
    Difference,
    Exclusion,
    Hue,
    Saturation,
    Color,
    Luminosity,
    /// Paints only where the layer is still transparent (underneath what is there).
    Behind,
    /// Paints only where the layer already has paint, and never changes its opacity ("alpha lock").
    LockAlpha,
}

impl BlendMode {
    /// Every mode, in the order the brush editor lists them.
    pub const ALL: [BlendMode; 20] = [
        BlendMode::Normal,
        BlendMode::Multiply,
        BlendMode::Screen,
        BlendMode::Overlay,
        BlendMode::SoftLight,
        BlendMode::HardLight,
        BlendMode::Darken,
        BlendMode::Lighten,
        BlendMode::ColorDodge,
        BlendMode::ColorBurn,
        BlendMode::LinearBurn,
        BlendMode::Add,
        BlendMode::Difference,
        BlendMode::Exclusion,
        BlendMode::Hue,
        BlendMode::Saturation,
        BlendMode::Color,
        BlendMode::Luminosity,
        BlendMode::Behind,
        BlendMode::LockAlpha,
    ];

    pub fn label(self) -> &'static str {
        match self {
            BlendMode::Normal => "Normal",
            BlendMode::Multiply => "Multiply",
            BlendMode::Screen => "Screen",
            BlendMode::Overlay => "Overlay",
            BlendMode::SoftLight => "Soft light",
            BlendMode::HardLight => "Hard light",
            BlendMode::Darken => "Darken",
            BlendMode::Lighten => "Lighten",
            BlendMode::ColorDodge => "Colour dodge",
            BlendMode::ColorBurn => "Colour burn",
            BlendMode::LinearBurn => "Linear burn",
            BlendMode::Add => "Add",
            BlendMode::Difference => "Difference",
            BlendMode::Exclusion => "Exclusion",
            BlendMode::Hue => "Hue",
            BlendMode::Saturation => "Saturation",
            BlendMode::Color => "Colour",
            BlendMode::Luminosity => "Luminosity",
            BlendMode::Behind => "Behind",
            BlendMode::LockAlpha => "Lock alpha",
        }
    }

    /// What the mode does, for the editor's tooltip.
    pub fn tip(self) -> &'static str {
        match self {
            BlendMode::Normal => "Paint covers what is under it.",
            BlendMode::Multiply => "Darkens: colours multiply, like stacked glass. White changes nothing.",
            BlendMode::Screen => "Lightens: the opposite of multiply. Black changes nothing.",
            BlendMode::Overlay => "Deepens shadows and brightens lights of what is under it (contrast).",
            BlendMode::SoftLight => "A gentle overlay: dodges and burns without harsh results.",
            BlendMode::HardLight => "Overlay driven by the brush colour instead of the layer: stronger.",
            BlendMode::Darken => "Keeps whichever of paint and layer is darker, channel by channel.",
            BlendMode::Lighten => "Keeps whichever of paint and layer is lighter, channel by channel.",
            BlendMode::ColorDodge => "Brightens the layer by the brush colour; very strong highlights.",
            BlendMode::ColorBurn => "Darkens and saturates the layer by the brush colour.",
            BlendMode::LinearBurn => "Multiply's harsher cousin: adds the colours and subtracts white.",
            BlendMode::Add => "Adds the colours together (a glow).",
            BlendMode::Difference => "The distance between the two colours: inverts under white.",
            BlendMode::Exclusion => "Like difference, but softer in the mid-tones.",
            BlendMode::Hue => "Takes the brush's hue; keeps the layer's saturation and lightness.",
            BlendMode::Saturation => "Takes the brush's saturation; keeps the layer's hue and lightness.",
            BlendMode::Color => "Tints the layer with the brush's hue and saturation; keeps its lightness.",
            BlendMode::Luminosity => "Takes the brush's lightness; keeps the layer's colour.",
            BlendMode::Behind => "Paints only where the layer is still empty, behind what is there.",
            BlendMode::LockAlpha => "Paints only on existing paint and never changes the layer's shape.",
        }
    }

    /// The name stored in the settings file.
    pub fn key(self) -> &'static str {
        match self {
            BlendMode::Normal => "normal",
            BlendMode::Multiply => "multiply",
            BlendMode::Screen => "screen",
            BlendMode::Overlay => "overlay",
            BlendMode::SoftLight => "soft_light",
            BlendMode::HardLight => "hard_light",
            BlendMode::Darken => "darken",
            BlendMode::Lighten => "lighten",
            BlendMode::ColorDodge => "color_dodge",
            BlendMode::ColorBurn => "color_burn",
            BlendMode::LinearBurn => "linear_burn",
            BlendMode::Add => "add",
            BlendMode::Difference => "difference",
            BlendMode::Exclusion => "exclusion",
            BlendMode::Hue => "hue",
            BlendMode::Saturation => "saturation",
            BlendMode::Color => "color",
            BlendMode::Luminosity => "luminosity",
            BlendMode::Behind => "behind",
            BlendMode::LockAlpha => "lock_alpha",
        }
    }

    pub fn from_key(key: &str) -> Option<BlendMode> {
        BlendMode::ALL.iter().copied().find(|m| m.key() == key)
    }

    /// Position in `ALL` (the editor's drop-down row).
    pub fn index(self) -> usize {
        BlendMode::ALL.iter().position(|&m| m == self).unwrap_or(0)
    }

    /// Does the mode work on the three channels independently?
    fn separable(self) -> bool {
        !matches!(self, BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity)
    }
}

// ---- the blend functions B(backdrop, source), colours in 0..=1 -------------------------------

#[inline]
fn hard_light(cb: f32, cs: f32) -> f32 {
    if cs <= 0.5 {
        cb * (2.0 * cs)
    } else {
        let s = 2.0 * cs - 1.0;
        cb + s - cb * s
    }
}

#[inline]
fn soft_light(cb: f32, cs: f32) -> f32 {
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
fn blend_channel(mode: BlendMode, cb: f32, cs: f32) -> f32 {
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
fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn clip_color(c: [f32; 3]) -> [f32; 3] {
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

fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

#[inline]
fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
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
fn blend_rgb(mode: BlendMode, cb: [f32; 3], cs: [f32; 3]) -> [f32; 3] {
    match mode {
        BlendMode::Hue => set_lum(set_sat(cs, sat(cb)), lum(cb)),
        BlendMode::Saturation => set_lum(set_sat(cb, sat(cs)), lum(cb)),
        BlendMode::Color => set_lum(cs, lum(cb)),
        BlendMode::Luminosity => set_lum(cb, lum(cs)),
        _ => cs,
    }
}

// ---- painting ---------------------------------------------------------------------------------

/// What a brush paints with: the ink colour and how it combines with the layer. Built once per
/// stroke; `over` is the per-pixel kernel.
#[derive(Clone, Copy, Debug)]
pub struct Paint {
    pub mode: BlendMode,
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
        Paint { mode, ink: [r as f32, g as f32, b as f32], erase: a == 0, direct }
    }

    /// Paint this ink at opacity `sa` (0..=1) over the layer pixel `base`. The result is
    /// premultiplied on the 0..=255 scale and not yet rounded (see `pack`). Pure: the same
    /// `base` and `sa` always give the same pixel, which is what lets a stroke be repainted
    /// from the pixels it started on without ever piling up.
    #[inline]
    pub fn over(&self, base: u32, sa: f32) -> [f32; 4] {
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
            BlendMode::LockAlpha => {
                let w = sa * ab / 255.0;
                [pb[0] * k + ink[0] * w, pb[1] * k + ink[1] * w, pb[2] * k + ink[2] * w, ab]
            }
            mode => {
                // W3C: Co = (1 - ab) * as * Cs + (1 - as) * Cb' + as * ab * B(Cb, Cs), with Cb'
                // the premultiplied backdrop and Cb, Cs straight.
                let abn = ab / 255.0;
                let cs = [ink[0] / 255.0, ink[1] / 255.0, ink[2] / 255.0];
                let bl = if abn > 0.0 {
                    let cb = [pb[0] / ab, pb[1] / ab, pb[2] / ab];
                    if mode.separable() {
                        [blend_channel(mode, cb[0], cs[0]), blend_channel(mode, cb[1], cs[1]), blend_channel(mode, cb[2], cs[2])]
                    } else {
                        blend_rgb(mode, cb, cs)
                    }
                } else {
                    cs
                };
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

// ---- dithering ---------------------------------------------------------------------------------

/// White threshold noise in 0..1 (never reaching 1), fixed for a pixel and a `salt`. No brush
/// engine uses it any more (`dither` is smoother, and the Blend tool carries its rounding error
/// instead), but it stays for anything that wants plain random thresholds.
#[allow(dead_code)]
#[inline]
pub fn noise(x: i32, y: i32, salt: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x9E37_79B1) ^ (y as u32).wrapping_mul(0x85EB_CA77) ^ salt.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    (h >> 16) as f32 / 65536.0
}

/// A fixed threshold in 0..1 (never reaching 1) for a pixel: interleaved gradient noise. Like
/// `noise` it is the same every time for a pixel (a stroke repainted from its starting pixels
/// never shimmers), but neighbouring thresholds are spread evenly instead of clumping at
/// random, so the dithering reads as a fine, even texture rather than speckle.
#[inline]
pub fn dither(x: i32, y: i32) -> f32 {
    let f = x as f32 * 0.067_110_56 + y as f32 * 0.005_837_15;
    let g = 52.982_918_9 * (f - f.floor());
    (g - g.floor()).min(0.999_999)
}

/// Quantise a premultiplied pixel (0..=255 floats) to bytes. Each channel rounds down after
/// adding the threshold `t` (0..1), i.e. up with probability equal to its fraction. An opacity
/// under one level is rounded plainly, so a faint halo never sprinkles opaque-ish specks into
/// blank paper. Colour is never above alpha.
#[inline]
pub fn pack(v: [f32; 4], t: f32) -> u32 {
    let a = (if v[3] < 1.0 { (v[3] + 0.5).floor() } else { (v[3] + t).floor() }).clamp(0.0, 255.0);
    let q = |c: f32| (c + t).floor().clamp(0.0, a);
    u32::from_ne_bytes([q(v[0]) as u8, q(v[1]) as u8, q(v[2]) as u8, a as u8])
}

// ---- mixing spaces -------------------------------------------------------------------------------

/// The space the Blend tool mixes colours in. Mixing is a weighted average, and an average of
/// sRGB values is a different colour from an average of light or of pigment:
///   * `Standard`: the stored values themselves, like most painting apps. Mid-tones come out a
///     little dark and grey.
///   * `Light`: linear light, as a camera would see two lights merge. Red + blue gives a vivid
///     magenta; blends are brighter.
///   * `Paint`: the geometric mean (a mean of logarithms): colours *filter* each other, the way
///     pigments do. Blue + yellow gives green, not grey.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MixSpace {
    #[default]
    Standard,
    Light,
    Paint,
}

/// Added before the logarithm so black does not go to minus infinity.
const PAINT_EPS: f32 = 0.02;

static TO_LINEAR: OnceLock<Vec<f32>> = OnceLock::new();
static TO_SRGB: OnceLock<Vec<f32>> = OnceLock::new();
static TO_LOG: OnceLock<Vec<f32>> = OnceLock::new();
static FROM_LOG: OnceLock<Vec<f32>> = OnceLock::new();

/// The range of `ln(v + PAINT_EPS)` for `v` in 0..=1, padded a little, which `paint_exp` tabulates.
const LOG_LO: f64 = -4.0;
const LOG_HI: f64 = 0.1;

/// Linear interpolation in a table that samples 0..=1 evenly.
#[inline]
fn table(t: &[f32], v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0) * (t.len() - 1) as f32;
    let i = (x as usize).min(t.len() - 2);
    let f = x - i as f32;
    t[i] + (t[i + 1] - t[i]) * f
}

fn srgb_to_linear(v: f32) -> f32 {
    let t = TO_LINEAR.get_or_init(|| {
        (0..=1024)
            .map(|i| {
                let c = i as f32 / 1024.0;
                if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
            })
            .collect()
    });
    table(t, v)
}

fn linear_to_srgb(v: f32) -> f32 {
    let t = TO_SRGB.get_or_init(|| {
        (0..=4096)
            .map(|i| {
                let c = i as f32 / 4096.0;
                if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
            })
            .collect()
    });
    table(t, v)
}

/// `ln(v + PAINT_EPS)` from a table (a logarithm per channel per pixel is what made mixing in the
/// Paint space slow; the table is exact to about 1e-5 and the blend tool does millions of these).
#[inline]
fn paint_ln(v: f32) -> f32 {
    let t = TO_LOG.get_or_init(|| (0..=4096).map(|i| (i as f64 / 4096.0 + PAINT_EPS as f64).ln() as f32).collect());
    table(t, v)
}

/// `exp(v) - PAINT_EPS`, the inverse of `paint_ln`, from a table.
#[inline]
fn paint_exp(v: f32) -> f32 {
    let t = FROM_LOG.get_or_init(|| {
        (0..=4096).map(|i| (LOG_LO + (LOG_HI - LOG_LO) * i as f64 / 4096.0).exp() as f32).collect()
    });
    table(t, (v - LOG_LO as f32) * (1.0 / (LOG_HI - LOG_LO) as f32)) - PAINT_EPS
}

impl MixSpace {
    pub const ALL: [MixSpace; 3] = [MixSpace::Standard, MixSpace::Light, MixSpace::Paint];

    pub fn label(self) -> &'static str {
        match self {
            MixSpace::Standard => "Standard",
            MixSpace::Light => "Light",
            MixSpace::Paint => "Paint",
        }
    }

    pub fn tip(self) -> &'static str {
        match self {
            MixSpace::Standard => "Mixes the colours as stored, like most painting apps.",
            MixSpace::Light => "Mixes like light: vivid, bright blends (red + blue is a bright magenta).",
            MixSpace::Paint => "Mixes like pigment: colours filter each other (blue + yellow is green).",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            MixSpace::Standard => "standard",
            MixSpace::Light => "light",
            MixSpace::Paint => "paint",
        }
    }

    pub fn from_key(key: &str) -> Option<MixSpace> {
        MixSpace::ALL.iter().copied().find(|m| m.key() == key)
    }

    pub fn index(self) -> usize {
        MixSpace::ALL.iter().position(|&m| m == self).unwrap_or(0)
    }

    /// A pixel as the premultiplied working colour `[r, g, b, a]` (alpha 0..=1). Premultiplying
    /// the *transformed* colour makes a plain weighted average of working colours the correct
    /// alpha-weighted mix in this space.
    #[inline]
    pub fn to_work(self, px: u32) -> [f32; 4] {
        let [r, g, b, a] = px.to_ne_bytes();
        self.to_work_f([r as f32, g as f32, b as f32, a as f32])
    }

    /// `to_work` for a premultiplied pixel that is not a whole number of levels (0..=255 floats):
    /// a stored byte pixel plus the rounding error the Blend tool remembers for it.
    #[inline]
    pub fn to_work_f(self, p: [f32; 4]) -> [f32; 4] {
        let [r, g, b, a] = p;
        if self == MixSpace::Standard {
            let k = 1.0 / 255.0;
            return [r * k, g * k, b * k, a * k];
        }
        if a <= 0.0 {
            return [0.0; 4];
        }
        let af = a / 255.0;
        let inv = 1.0 / a;
        let f = |c: f32| {
            let straight = (c * inv).clamp(0.0, 1.0);
            let v = if self == MixSpace::Light { srgb_to_linear(straight) } else { paint_ln(straight) };
            v * af
        };
        [f(r), f(g), f(b), af]
    }

    /// The working colour back as a premultiplied pixel on the 0..=255 scale (not yet rounded).
    #[inline]
    pub fn from_work(self, w: [f32; 4]) -> [f32; 4] {
        let a = w[3].clamp(0.0, 1.0);
        if self == MixSpace::Standard {
            let top = a * 255.0;
            return [(w[0] * 255.0).clamp(0.0, top), (w[1] * 255.0).clamp(0.0, top), (w[2] * 255.0).clamp(0.0, top), top];
        }
        if a <= 1e-6 {
            return [0.0; 4];
        }
        let inv = 1.0 / a;
        let top = a * 255.0;
        let f = |c: f32| {
            let v = c * inv;
            let straight = if self == MixSpace::Light { linear_to_srgb(v) } else { paint_exp(v).clamp(0.0, 1.0) };
            straight * top
        };
        [f(w[0]), f(w[1]), f(w[2]), top]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(r: u8, g: u8, b: u8, a: u8) -> u32 {
        u32::from_ne_bytes([r, g, b, a])
    }

    fn close(got: [f32; 4], want: [f32; 4], what: &str) {
        for i in 0..4 {
            assert!((got[i] - want[i]).abs() < 0.02, "{what}: channel {i}: got {got:?}, want {want:?}");
        }
    }

    /// Reference values from an independent implementation of the W3C formulas (ink = (40, 160, 220)
    /// at 75% opacity, over an opaque, a translucent and a blank pixel).
    #[test]
    fn modes_match_the_w3c_formulas() {
        let opaque = px(200, 100, 50, 255);
        let glass = px(60, 30, 90, 120);
        let ink = px(40, 160, 220, 255);
        let cases: [(BlendMode, [f32; 4], [f32; 4]); 14] = [
            (BlendMode::Normal, [80.0, 145.0, 177.5, 255.0], [45.0, 127.5, 187.5, 221.25]),
            (BlendMode::Multiply, [73.529, 72.059, 44.853, 255.0], [37.941, 85.147, 168.088, 221.25]),
            (BlendMode::Screen, [206.471, 172.941, 182.647, 255.0], [82.941, 135.882, 196.765, 221.25]),
            (BlendMode::Overlay, [171.691, 119.118, 77.206, 255.0], [45.0, 99.265, 193.676, 221.25]),
            (BlendMode::SoftLight, [177.797, 111.411, 84.339, 255.0], [60.441, 99.265, 184.929, 221.25]),
            (BlendMode::HardLight, [97.059, 129.632, 161.544, 255.0], [45.0, 110.735, 193.676, 221.25]),
            (BlendMode::Darken, [80.0, 100.0, 50.0, 255.0], [45.0, 93.529, 177.353, 221.25]),
            (BlendMode::Lighten, [200.0, 145.0, 177.5, 255.0], [75.882, 127.5, 187.5, 221.25]),
            (BlendMode::ColorDodge, [227.907, 216.25, 203.75, 255.0], [84.254, 131.424, 199.853, 221.25]),
            (BlendMode::ColorBurn, [50.0, 30.977, 25.540, 255.0], [30.882, 71.029, 173.773, 221.25]),
            (BlendMode::LinearBurn, [50.0, 28.75, 23.75, 255.0], [30.882, 71.029, 165.0, 221.25]),
            (BlendMode::Add, [230.0, 216.25, 203.75, 255.0], [90.0, 150.0, 199.853, 221.25]),
            (BlendMode::Difference, [170.0, 70.0, 140.0, 255.0], [61.765, 105.0, 120.0, 221.25]),
            (BlendMode::Exclusion, [182.941, 125.882, 150.294, 255.0], [75.882, 121.765, 138.529, 221.25]),
        ];
        for (mode, on_opaque, on_glass) in cases {
            let paint = Paint::new(mode, ink, false);
            close(paint.over(opaque, 0.75), on_opaque, &format!("{mode:?} over opaque"));
            close(paint.over(glass, 0.75), on_glass, &format!("{mode:?} over translucent"));
            // Over nothing every mode is just the ink.
            close(paint.over(0, 0.75), [30.0, 120.0, 165.0, 191.25], &format!("{mode:?} over blank"));
        }
    }

    #[test]
    fn non_separable_modes_match_the_w3c_formulas() {
        let opaque = px(200, 100, 50, 255);
        let glass = px(60, 30, 90, 120);
        let ink = px(40, 160, 220, 255);
        let cases: [(BlendMode, [f32; 4], [f32; 4]); 4] = [
            (BlendMode::Hue, [86.750, 136.750, 161.750, 255.0], [42.432, 112.579, 166.403, 221.25]),
            (BlendMode::Saturation, [211.325, 96.325, 38.825, 255.0], [80.329, 88.712, 191.065, 221.25]),
            (BlendMode::Color, [75.425, 140.425, 172.925, 255.0], [33.106, 115.606, 175.606, 221.25]),
            (BlendMode::Luminosity, [204.575, 104.575, 54.575, 255.0], [87.776, 105.424, 189.247, 221.25]),
        ];
        for (mode, on_opaque, on_glass) in cases {
            let paint = Paint::new(mode, ink, false);
            close(paint.over(opaque, 0.75), on_opaque, &format!("{mode:?} over opaque"));
            close(paint.over(glass, 0.75), on_glass, &format!("{mode:?} over translucent"));
        }
    }

    #[test]
    fn behind_lock_alpha_and_erase() {
        let opaque = px(200, 100, 50, 255);
        let glass = px(60, 30, 90, 120);
        let ink = px(40, 160, 220, 255);
        let behind = Paint::new(BlendMode::Behind, ink, false);
        close(behind.over(opaque, 0.75), [200.0, 100.0, 50.0, 255.0], "behind opaque: nothing shows");
        close(behind.over(glass, 0.75), [75.882, 93.529, 177.353, 221.25], "behind translucent");
        close(behind.over(0, 0.75), [30.0, 120.0, 165.0, 191.25], "behind blank");
        let lock = Paint::new(BlendMode::LockAlpha, ink, false);
        close(lock.over(opaque, 0.75), [80.0, 145.0, 177.5, 255.0], "lock alpha opaque");
        close(lock.over(glass, 0.75), [29.118, 63.971, 100.147, 120.0], "lock alpha translucent");
        close(lock.over(0, 0.75), [0.0; 4], "lock alpha never paints on blank");
        let erase = Paint::new(BlendMode::Normal, 0, false);
        close(erase.over(opaque, 0.75), [50.0, 25.0, 12.5, 63.75], "erase");
        close(erase.over(0, 0.75), [0.0; 4], "erase blank");
    }

    #[test]
    fn full_opacity_is_exactly_the_ink_and_zero_opacity_changes_nothing() {
        let under = px(200, 100, 50, 255);
        let ink = px(18, 18, 20, 255);
        for mode in BlendMode::ALL {
            let paint = Paint::new(mode, ink, false);
            let none = paint.over(under, 0.0);
            assert_eq!(pack(none, 0.5), under, "{mode:?}: opacity 0 must be a no-op");
        }
        let normal = Paint::new(BlendMode::Normal, ink, false);
        for t in [0.0, 0.3, 0.99998] {
            assert_eq!(pack(normal.over(under, 1.0), t), ink, "solid ink, threshold {t}");
            assert_eq!(pack(normal.over(0, 1.0), t), ink);
        }
    }

    #[test]
    fn direct_opacity_sets_and_caps_like_the_old_engine() {
        let ink = px(20, 40, 60, 255);
        let pen = Paint::new(BlendMode::Normal, ink, true);
        let once = pack(pen.over(0, 0.5), 0.5);
        assert_eq!(pack(pen.over(once, 0.5), 0.5), once, "painting again changes nothing");
        assert_eq!(pack(pen.over(ink, 0.5), 0.5), once, "it sets, it does not mix");
        let eraser = Paint::new(BlendMode::Normal, 0, true);
        let erased = pack(eraser.over(ink, 0.5), 0.0);
        assert_eq!(erased.to_ne_bytes()[3], 127);
        assert_eq!(pack(eraser.over(erased, 0.5), 0.0), erased, "erasing again takes no more");
    }

    #[test]
    fn pack_is_unbiased_and_keeps_colour_below_alpha() {
        // 100.25 rounds up a quarter of the time.
        let ups = (0..1000).filter(|&i| pack([100.25, 0.0, 0.0, 255.0], i as f32 / 1000.0).to_ne_bytes()[0] == 101).count();
        assert!((240..=260).contains(&ups), "{ups}");
        // Nowhere does a channel exceed alpha, even where they are equal and non-integer.
        for i in 0..1000 {
            let t = i as f32 / 1000.0;
            let [r, g, b, a] = pack([37.6, 37.6, 37.6, 37.6], t).to_ne_bytes();
            assert!(r <= a && g <= a && b <= a);
        }
        // Under one level of opacity, round plainly: no speckle in blank paper.
        assert_eq!(pack([0.3, 0.3, 0.3, 0.3], 0.99), 0);
        assert_eq!(pack([0.0, 0.0, 0.0, 0.7], 0.0).to_ne_bytes()[3], 1);
    }

    #[test]
    fn dither_is_static_below_one_and_evenly_spread() {
        let mut sum = 0.0f64;
        for y in 0..64 {
            for x in 0..64 {
                let t = dither(x, y);
                assert!((0.0..1.0).contains(&t), "{t}");
                assert_eq!(t, dither(x, y));
                sum += t as f64;
            }
        }
        let mean = sum / (64.0 * 64.0);
        assert!((mean - 0.5).abs() < 0.03, "{mean}");
        // Far-flung pixels are not all the same (and the large-canvas coordinates stay valid).
        assert_ne!(dither(1, 1), dither(2, 1));
        assert!((0.0..1.0).contains(&dither(9_999, 9_999)));
    }

    #[test]
    fn to_work_f_agrees_with_to_work_on_whole_levels() {
        for space in MixSpace::ALL {
            let p = px(200, 90, 30, 220);
            assert_eq!(space.to_work(p), space.to_work_f([200.0, 90.0, 30.0, 220.0]));
        }
    }

    #[test]
    fn noise_stays_below_one_and_is_spread_out() {
        let mut sum = 0.0f64;
        for y in 0..64 {
            for x in 0..64 {
                let n = noise(x, y, 7);
                assert!((0.0..1.0).contains(&n));
                sum += n as f64;
            }
        }
        let mean = sum / 4096.0;
        assert!((0.45..0.55).contains(&mean), "{mean}");
        assert_ne!(noise(3, 4, 1), noise(3, 4, 2));
    }

    #[test]
    fn mix_spaces_round_trip_every_pixel_value() {
        for space in MixSpace::ALL {
            for a in [255u8, 200, 128, 40, 3] {
                for c in (0..=a).step_by(1) {
                    let p = px(c, a - c / 2, c / 3, a);
                    let back = space.from_work(space.to_work(p));
                    let want = p.to_ne_bytes();
                    for i in 0..4 {
                        assert!(
                            (back[i] - want[i] as f32).abs() < 0.6,
                            "{space:?} {want:?}: channel {i} came back as {}",
                            back[i]
                        );
                    }
                }
            }
            assert_eq!(space.from_work(space.to_work(0)), [0.0; 4]);
        }
    }

    #[test]
    fn mixing_spaces_give_their_different_greys_and_greens() {
        let blue = px(30, 70, 215, 255);
        let yellow = px(240, 205, 30, 255);
        let mid = |space: MixSpace| {
            let (a, b) = (space.to_work(blue), space.to_work(yellow));
            let m = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0, (a[3] + b[3]) / 2.0];
            space.from_work(m)
        };
        let standard = mid(MixSpace::Standard);
        let light = mid(MixSpace::Light);
        let paint = mid(MixSpace::Paint);
        assert!((standard[1] - 137.5).abs() < 0.6);
        assert!(light[1] > standard[1] + 12.0, "light mixes brighter: {light:?} vs {standard:?}");
        assert!(paint[1] > paint[0] && paint[1] > paint[2], "pigment mix of blue and yellow is green: {paint:?}");
        assert!(paint[1] < standard[1], "and darker");
    }

    #[test]
    fn mixing_in_any_space_weighs_by_alpha() {
        // Half of a fully opaque red and half of nothing is a half-opaque, still pure, red.
        let red = px(255, 0, 0, 255);
        for space in MixSpace::ALL {
            let (a, b) = (space.to_work(red), space.to_work(0));
            let m = space.from_work([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0, (a[2] + b[2]) / 2.0, (a[3] + b[3]) / 2.0]);
            assert!((m[3] - 127.5).abs() < 0.5 && (m[0] - 127.5).abs() < 1.0, "{space:?}: {m:?}");
        }
    }

    #[test]
    fn mode_keys_are_unique_and_round_trip() {
        for (i, mode) in BlendMode::ALL.iter().enumerate() {
            assert_eq!(BlendMode::from_key(mode.key()), Some(*mode));
            assert_eq!(mode.index(), i);
        }
        assert_eq!(BlendMode::from_key("nonsense"), None);
        for space in MixSpace::ALL {
            assert_eq!(MixSpace::from_key(space.key()), Some(space));
        }
    }
}
