//! The pixel maths of the brush engines: blend modes, the alpha lock and quantising (the colour
//! spaces the Blend tool mixes in are in `brush::mix`). They are written in WGSL (in
//! `brush::gpu_ink` and `THRESHOLD_WGSL`); this module names them and describes the maths.
//!
//! Conventions
//!   * Pixels are premultiplied RGBA bytes, packed in a native-endian `u32` (see `pixel::pixel`).
//!   * Kernels work in `f32` on the 0..=255 scale (so a byte round-trips exactly) and only
//!     quantise once, at the very end.
//!   * Blend modes follow the W3C "Compositing and Blending" formulas, computed on the colours as
//!     stored (sRGB-encoded), which is what Photoshop, Krita, Clip Studio and Procreate do. A
//!     brush blends with the *layer it paints on*.
//!
//! Quantising
//!   * A stroke rounds each pixel to a byte once, at a threshold that moves from stroke to stroke
//!     (`threshold`): rounding to nearest every time stalled a glaze of faint strokes up to
//!     `0.5 / opacity` levels short of its colour (a 2% black glaze over white stopped at 25),
//!     because a change under half a level was dropped by every stroke. With the threshold
//!     moving, each stroke rounds up with the probability of its fraction, so strokes add up as
//!     they would exactly. Within one stroke the threshold of a pixel stays put, so repainting
//!     it gives the same byte; a stroke ending on a whole level is exact whatever the threshold.
//!     The thresholds are an R2 low-discrepancy pattern (a fine, even, blue-noise-like grain, at
//!     most one level) shifted by the golden ratio per stroke, so a pixel's thresholds over
//!     successive strokes are spread as evenly as they can be. (A threshold fixed per pixel,
//!     as an ordered dither is, errs the same way in every stroke, and overlapping translucent
//!     strokes piled the errors up into visible grain.)
//!   * The Blend tool also keeps each pixel's rounding error within a stroke and feeds it back
//!     into the next stamp (see `brush::wet`), so weak smudges accumulate exactly.


/// How a brush's ink combines with the pixels already on the layer.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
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
}

impl BlendMode {
    /// Every mode, in the order the brush editor lists them.
    pub const ALL: [BlendMode; 19] = [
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
        }
    }

    pub fn from_key(key: &str) -> Option<BlendMode> {
        BlendMode::ALL.iter().copied().find(|m| m.key() == key)
    }

    /// Position in `ALL` (the editor's drop-down row).
    pub fn index(self) -> usize {
        BlendMode::ALL.iter().position(|&m| m == self).unwrap_or(0)
    }
}

/// Where a brush may paint on the layer, whatever its blend mode: a three-way switch in the
/// brush editor. It never applies to the eraser.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AlphaLock {
    /// Anywhere.
    #[default]
    Off,
    /// Only on the paint already there, and the layer's opacity never changes ("alpha lock").
    On,
    /// Only where the layer is empty, by how empty it is (the reverse: paint stays out of what
    /// is there). Unlike the Behind mode it paints with the blend mode, over translucent paint.
    Inverse,
}

impl AlphaLock {
    /// Every setting, in the order the brush editor shows them.
    pub const ALL: [AlphaLock; 3] = [AlphaLock::Off, AlphaLock::On, AlphaLock::Inverse];

    pub fn label(self) -> &'static str {
        match self {
            AlphaLock::Off => "Off",
            AlphaLock::On => "On",
            AlphaLock::Inverse => "Reverse",
        }
    }

    /// What it does, for the editor's tooltip.
    pub fn tip(self) -> &'static str {
        match self {
            AlphaLock::Off => "Paints anywhere.",
            AlphaLock::On => "Paints only on the paint already on the layer and never changes its shape.",
            AlphaLock::Inverse => "Paints only where the layer is empty (as far as it is), never over the paint there.",
        }
    }

    /// Position in `ALL` (also the number the GPU brush gets).
    pub fn index(self) -> usize {
        AlphaLock::ALL.iter().position(|&l| l == self).unwrap_or(0)
    }
}

/// `threshold` for the GPU kernels.
pub const THRESHOLD_WGSL: &str = include_str!("blend/threshold.wgsl");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_keys_are_unique_and_round_trip() {
        for (i, mode) in BlendMode::ALL.iter().enumerate() {
            assert_eq!(BlendMode::from_key(mode.key()), Some(*mode));
            assert_eq!(mode.index(), i);
        }
        assert_eq!(BlendMode::from_key("nonsense"), None);
    }
}
