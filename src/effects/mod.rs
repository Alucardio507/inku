//! Layer effects: blurs, colour adjustments (perceptual, in OKLCH), tone maps and palettes,
//! dithering, pixel sorting, pixel gravity, erosion, fractals and JPEG XL compression.
//!
//! Every effect is a pure function of the layer's pixels: premultiplied RGBA, one `u32` per
//! pixel (the tile format, read with `to_ne_bytes`), `w * h` of them in row order, in and out.
//! Nothing here touches GTK or the document, so an effect can run on a worker thread while the
//! window stays alive, and the result is written back as one ordinary undoable edit.
//!
//! Each effect describes its settings declaratively (`ParamDef`: sliders, choices, switches and
//! colours). `effects_ui` builds the same standard pop-up from that description for every
//! effect, so a new effect is: a list of `ParamDef`s, a `run_*` function and one line in
//! `EffectKind`. A setting can be shown only while a choice has certain values (`when`).
//!
//! All the heavy loops run on every core (rows, or bands of columns, are handed out one by one),
//! except error-diffusion dithering, which is sequential by nature.
//!
//! Some effects exist only on the GPU (`EffectKind::gpu_only`: Fractal, Depth of field, Frost
//! blur, Pixelate and the perceptual colour effects): only their settings live here (`gpu_only`,
//! `perceptual`), their kernels in `gpu_fx::only`.
//!
//! Files: the settings model, `EffectKind` and shared pixel helpers here; one file per effect
//! family (`blur`, `lens_blur`, `dither`, `sort`, `gravity`, `erosion`, `ascii`, `colour`,
//! `perceptual`, `filters`, `jxl`, `gpu_only`); `params` (setting builders), `maps` (float maps),
//! `walker` (lines at any angle).

use crate::compute::par_chunks;

mod blur;
mod dither;
mod sort;
mod gravity;
mod erosion;
mod ascii;
mod colour;
mod perceptual;
mod filters;
mod lens_blur;
mod jxl;
mod gpu_only;
mod maps;
mod params;
mod walker;
#[cfg(test)]
mod tests;

pub(crate) use self::{blur::*, dither::*, erosion::*, gravity::*, sort::*};
pub(crate) use ascii::{AsciiPlan, FONT_AT, ascii_plan};
pub(crate) use self::{colour::*, filters::*, gpu_only::*, jxl::*, lens_blur::*, params::*, perceptual::*, walker::*};
use self::maps::*;
#[cfg(test)]
pub(crate) use self::maps::tests_gauss_f32;

// ---- settings ------------------------------------------------------------------------------

/// What a setting holds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Value {
    Num(f64),
    /// The chosen entry of a list.
    Index(usize),
    Flag(bool),
    Colour([u8; 3]),
}

/// How a setting is shown and what it starts as.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// A slider. With `canvas_max` the top of the slider is that fraction of the canvas's
    /// shorter side (never above `max`), so a small canvas gets sensible limits.
    Slider { min: f64, max: f64, step: f64, default: f64, unit: &'static str, canvas_max: Option<f64> },
    Choice { options: &'static [&'static str], default: usize },
    Toggle { default: bool },
    Colour { default: [u8; 3] },
    /// A direction, in degrees: 0 is rightwards and it turns counter-clockwise (90 is up).
    /// Shown as a wheel; the value is a number in 0..360.
    Angle { default: f64 },
}

/// Show a setting only while the choice `key` is one of these entries.
pub type When = Option<(&'static str, &'static [usize])>;

const fn only(key: &'static str, entries: &'static [usize]) -> When {
    Some((key, entries))
}

#[derive(Clone, Copy, Debug)]
pub struct ParamDef {
    pub key: &'static str,
    pub label: &'static str,
    pub kind: Kind,
    pub when: When,
}

impl ParamDef {
    /// What the setting starts as.
    pub fn default_value(&self) -> Value {
        match self.kind {
            Kind::Slider { default, .. } => Value::Num(default),
            Kind::Choice { default, .. } => Value::Index(default),
            Kind::Toggle { default } => Value::Flag(default),
            Kind::Colour { default } => Value::Colour(default),
            Kind::Angle { default } => Value::Num(default),
        }
    }
}

/// The values of all of one effect's settings.
#[derive(Clone, Debug, Default)]
pub struct Params(pub Vec<(&'static str, Value)>);

impl Params {
    pub fn defaults(defs: &[ParamDef]) -> Params {
        Params(defs.iter().map(|d| (d.key, d.default_value())).collect())
    }

    pub fn get(&self, key: &str) -> Option<Value> {
        self.0.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }

    #[allow(dead_code)] // (the tests use it)
    pub fn set(&mut self, key: &'static str, value: Value) {
        match self.0.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 = value,
            None => self.0.push((key, value)),
        }
    }

    pub fn num(&self, key: &str) -> f64 {
        match self.get(key) {
            Some(Value::Num(v)) => v,
            Some(Value::Index(i)) => i as f64,
            _ => 0.0,
        }
    }

    pub fn index(&self, key: &str) -> usize {
        match self.get(key) {
            Some(Value::Index(i)) => i,
            Some(Value::Num(v)) => v.max(0.0) as usize,
            _ => 0,
        }
    }

    pub fn flag(&self, key: &str) -> bool {
        matches!(self.get(key), Some(Value::Flag(true)))
    }

    pub fn colour(&self, key: &str) -> [u8; 3] {
        match self.get(key) {
            Some(Value::Colour(c)) => c,
            _ => [0, 0, 0],
        }
    }
}

// ---- the list of effects ---------------------------------------------------------------------

/// Conservative execution scope for an effect. This describes the mathematical dependency of
/// a kernel, not merely how its current implementation happens to parallelise it.
#[allow(dead_code)] // Consumed by the next-stage application job coordinator; retained as effect metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectExecutionClass {
    /// Each output pixel depends only on the matching source pixel.
    Pointwise,
    /// Output pixels depend on a bounded neighbourhood or sampling footprint.
    Neighbourhood,
    /// The algorithm needs document-wide information (for example an adaptive palette).
    Global,
    /// Output depends on an ordered scan or mutable simulation state.
    Sequential,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EffectKind {
    Blur,
    DepthOfField,
    Frost,
    Sharpen,
    Pixelate,
    Noise,
    HueSat,
    Selective,
    Balance,
    Levels,
    Brightness,
    Mono,
    Invert,
    Threshold,
    AlphaThreshold,
    Posterise,
    GradientMap,
    Palette,
    Dither,
    LineArt,
    Ascii,
    NormalMap,
    Emboss,
    Glow,
    Vignette,
    Erosion,
    PixelSort,
    Gravity,
    RgbShift,
    Glitch,
    Jxl,
    Distort,
    Fractal,
}

/// The menu's headings, in order.
pub const GROUPS: [&str; 5] = ["Blur & detail", "Adjust colour", "Tone & palette", "Stylise", "Distort & glitch"];

impl EffectKind {
    /// In the order the menu shows them (grouped as `GROUPS`).
    pub const ALL: [EffectKind; 33] = [
        EffectKind::Blur,
        EffectKind::DepthOfField,
        EffectKind::Frost,
        EffectKind::Sharpen,
        EffectKind::Noise,
        EffectKind::HueSat,
        EffectKind::Selective,
        EffectKind::Balance,
        EffectKind::Levels,
        EffectKind::Brightness,
        EffectKind::Mono,
        EffectKind::Invert,
        EffectKind::GradientMap,
        EffectKind::Threshold,
        EffectKind::AlphaThreshold,
        EffectKind::Posterise,
        EffectKind::Palette,
        EffectKind::Dither,
        EffectKind::Pixelate,
        EffectKind::LineArt,
        EffectKind::Ascii,
        EffectKind::NormalMap,
        EffectKind::Emboss,
        EffectKind::Glow,
        EffectKind::Vignette,
        EffectKind::Erosion,
        EffectKind::Fractal,
        EffectKind::PixelSort,
        EffectKind::Gravity,
        EffectKind::RgbShift,
        EffectKind::Glitch,
        EffectKind::Jxl,
        EffectKind::Distort,
    ];

    pub fn name(self) -> &'static str {
        match self {
            EffectKind::Blur => "Blur",
            EffectKind::DepthOfField => "Depth of field",
            EffectKind::Frost => "Frost blur",
            EffectKind::Sharpen => "Sharpen",
            EffectKind::Pixelate => "Pixelate",
            EffectKind::Noise => "Noise",
            EffectKind::HueSat => "Hue / saturation",
            EffectKind::Selective => "Selective colour",
            EffectKind::Balance => "Colour balance",
            EffectKind::Levels => "Levels",
            EffectKind::Brightness => "Brightness",
            EffectKind::Mono => "Black & white",
            EffectKind::Invert => "Invert",
            EffectKind::Threshold => "Threshold",
            EffectKind::AlphaThreshold => "Alpha threshold",
            EffectKind::Posterise => "Posterise",
            EffectKind::GradientMap => "Gradient map",
            EffectKind::Palette => "Palettise",
            EffectKind::Dither => "Dithering",
            EffectKind::LineArt => "Line art",
            EffectKind::Ascii => "ASCII art",
            EffectKind::NormalMap => "Normal map",
            EffectKind::Emboss => "Emboss",
            EffectKind::Glow => "Glow",
            EffectKind::Vignette => "Vignette",
            EffectKind::Erosion => "Erosion",
            EffectKind::PixelSort => "Pixel sort",
            EffectKind::Gravity => "Gravity",
            EffectKind::RgbShift => "RGB shift",
            EffectKind::Glitch => "Glitch",
            EffectKind::Jxl => "JPEG XL crunch",
            EffectKind::Distort => "Distort",
            EffectKind::Fractal => "Fractal",
        }
    }

    /// Which heading of the menu it sits under (an entry of `GROUPS`).
    pub fn group(self) -> &'static str {
        use EffectKind as E;
        match self {
            E::Blur | E::DepthOfField | E::Frost | E::Sharpen | E::Noise => GROUPS[0],
            E::HueSat | E::Selective | E::Balance | E::Levels | E::Brightness | E::Mono | E::Invert => GROUPS[1],
            E::GradientMap | E::Threshold | E::AlphaThreshold | E::Posterise | E::Palette | E::Dither => GROUPS[2],
            E::Pixelate
            | E::LineArt
            | E::Ascii
            | E::NormalMap
            | E::Emboss
            | E::Glow
            | E::Vignette
            | E::Erosion
            | E::Fractal => GROUPS[3],
            E::PixelSort | E::Gravity | E::RgbShift | E::Glitch | E::Jxl | E::Distort => GROUPS[4],
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            EffectKind::Blur => "Soften the layer: gaussian, box, motion, bokeh, zoom or spin.",
            EffectKind::DepthOfField => "A lens's focus: sharp around a point, a band or a brightness, with bokeh beyond.",
            EffectKind::Frost => "Look through frosted glass: grain, crystals or flowing ripples, with an optional clear spot.",
            EffectKind::Sharpen => "Bring out fine detail (unsharp mask).",
            EffectKind::Pixelate => "Big pixels: squares, hexagons, diamonds, bricks or dots, at any angle, with gaps if you like.",
            EffectKind::Noise => "Add film grain, in grey or colour.",
            EffectKind::HueSat => "Turn the hues, and change saturation, vibrance and lightness (perceptual, so brightness holds), or colourise.",
            EffectKind::Selective => "Change one colour only (its hue, saturation, lightness), or turn everything else grey.",
            EffectKind::Balance => "Warm or cool the picture, and tint its shadows, midtones and highlights.",
            EffectKind::Levels => "Set the black point, white point and midtones, by lightness or per channel, or stretch automatically.",
            EffectKind::Brightness => "Brightness, contrast and gamma.",
            EffectKind::Mono => "Black and white by how bright each hue turns out, with optional toning.",
            EffectKind::Invert => "Flip the colours, all of them or some channels.",
            EffectKind::Threshold => "Everything light or dark: two colours only.",
            EffectKind::AlphaThreshold => "Clear the faint pixels (or the solid ones) by their opacity.",
            EffectKind::Posterise => "Fewer shades per channel, in flat bands.",
            EffectKind::GradientMap => "Recolour by lightness with a gradient of two to five colours, blended evenly.",
            EffectKind::Palette => "Redraw the layer with a palette: an adaptive one, or a retro machine's.",
            EffectKind::Dither => "Reduce the layer to a few colours, with a dither pattern to hide the steps.",
            EffectKind::LineArt => "Extract the lines of the picture as ink on paper.",
            EffectKind::Ascii => "Redraw the layer as text characters: ramps, edges, ink and paper.",
            EffectKind::NormalMap => "Make a normal map from the picture's brightness or a channel.",
            EffectKind::Emboss => "Make the picture look carved, lit from any direction.",
            EffectKind::Glow => "Let the bright parts bloom.",
            EffectKind::Vignette => "Darken (or tint) the edges.",
            EffectKind::Erosion => "Eat away at the edges of shapes, or grow them, with an optional rough edge.",
            EffectKind::PixelSort => "Sort runs of pixels along any direction, by brightness, hue and more.",
            EffectKind::Gravity => "Let the layer's pixels fall in any direction and pile up.",
            EffectKind::RgbShift => "Split the colour channels apart, in a direction or like a lens.",
            EffectKind::Glitch => "Displaced slices with split colours.",
            EffectKind::Jxl => "Put the layer through lossy JPEG XL: blocks, ringing and smears, as many generations as you like.",
            EffectKind::Distort => "Wave, ripple, twirl, bulge or pinch.",
            EffectKind::Fractal => "Paint a Mandelbrot, Julia, burning ship or tricorn fractal over the layer.",
        }
    }

    pub fn params(self) -> &'static [ParamDef] {
        match self {
            EffectKind::Blur => BLUR,
            EffectKind::DepthOfField => DEPTH,
            EffectKind::Frost => FROST,
            EffectKind::Sharpen => SHARPEN,
            EffectKind::Pixelate => PIXELATE,
            EffectKind::Noise => NOISE,
            EffectKind::HueSat => HUESAT,
            EffectKind::Selective => SELECTIVE,
            EffectKind::Balance => BALANCE,
            EffectKind::Levels => LEVELS,
            EffectKind::Brightness => BRIGHT,
            EffectKind::Mono => MONO,
            EffectKind::Invert => INVERT,
            EffectKind::Threshold => THRESHOLD,
            EffectKind::AlphaThreshold => ALPHA_THRESHOLD,
            EffectKind::Posterise => POSTER,
            EffectKind::GradientMap => GRADIENT,
            EffectKind::Palette => PALETTE,
            EffectKind::Dither => DITHER,
            EffectKind::LineArt => LINEART,
            EffectKind::Ascii => ascii::ASCII,
            EffectKind::NormalMap => NORMAL,
            EffectKind::Emboss => EMBOSS,
            EffectKind::Glow => GLOW,
            EffectKind::Vignette => VIGNETTE,
            EffectKind::Erosion => EROSION,
            EffectKind::PixelSort => SORT,
            EffectKind::Gravity => GRAVITY,
            EffectKind::RgbShift => RGBSHIFT,
            EffectKind::Glitch => GLITCH,
            EffectKind::Jxl => JXL,
            EffectKind::Distort => DISTORT,
            EffectKind::Fractal => FRACTAL,
        }
    }

    /// Classifies the effect for tile scheduling and resource planning. Mixed-technique effects
    /// use the most conservative class until a specific parameter combination is described.
    #[allow(dead_code)] // See EffectExecutionClass: the UI coordinator is not wired to scheduling yet.
    pub fn execution_class(self) -> EffectExecutionClass {
        use EffectExecutionClass as C;
        match self {
            Self::Noise | Self::HueSat | Self::Selective | Self::Balance | Self::Brightness | Self::Mono
            | Self::Invert | Self::Threshold | Self::AlphaThreshold | Self::Posterise | Self::GradientMap
            | Self::Vignette | Self::Fractal => C::Pointwise,
            Self::Palette | Self::Blur | Self::Jxl | Self::Levels => C::Global,
            Self::Sharpen | Self::Pixelate | Self::LineArt | Self::Ascii | Self::NormalMap | Self::Emboss
            | Self::Glow | Self::Erosion | Self::RgbShift | Self::Glitch | Self::Distort | Self::DepthOfField
            | Self::Frost => C::Neighbourhood,
            Self::Dither | Self::PixelSort | Self::Gravity => C::Sequential,
        }
    }

    /// Runs an effect with cooperative cancellation between independent compute chunks. A
    /// cancelled output is never returned to the caller, even if cancellation arrives after the
    /// last chunk was scheduled.
    pub(crate) fn run_cancellable(
        self,
        p: &Params,
        w: usize,
        h: usize,
        px: Vec<u32>,
        token: &crate::compute::CancellationToken,
    ) -> Result<Vec<u32>, String> {
        let output = crate::compute::with_cancellation(token, || self.run(p, w, h, px));
        if token.is_cancelled() {
            Err("cancelled".into())
        } else {
            Ok(output)
        }
    }

    /// Effects with no CPU kernel: without a GPU device they change nothing.
    pub fn gpu_only(self) -> bool {
        use EffectKind as E;
        matches!(
            self,
            E::Fractal
                | E::DepthOfField
                | E::Frost
                | E::Pixelate
                | E::HueSat
                | E::Selective
                | E::Balance
                | E::Levels
                | E::Mono
                | E::GradientMap
        )
    }

    /// Runs the effect on `w * h` premultiplied pixels and returns the new ones (same size).
    pub fn run(self, p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
        if w == 0 || h == 0 || px.len() != w * h {
            return px;
        }
        // GPU path (`gpu_fx`); `Err` hands the pixels back for the CPU kernel.
        match crate::gpu_fx::try_run(self, p, w, h, px) {
            Ok(out) => out,
            Err(px) => {
                if self.gpu_only() {
                    crate::log::warn(format!("{}: no GPU for this effect; the layer is unchanged", self.name()));
                }
                self.run_cpu(p, w, h, px)
            }
        }
    }

    /// The reference implementation on the CPU (`run` without the GPU path). GPU-only effects
    /// (`gpu_only`) hand the pixels back unchanged.
    pub(crate) fn run_cpu(self, p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
        if w == 0 || h == 0 || px.len() != w * h {
            return px;
        }
        match self {
            EffectKind::Fractal
            | EffectKind::DepthOfField
            | EffectKind::Frost
            | EffectKind::Pixelate
            | EffectKind::HueSat
            | EffectKind::Selective
            | EffectKind::Balance
            | EffectKind::Levels
            | EffectKind::Mono
            | EffectKind::GradientMap => px,
            EffectKind::Blur => run_blur(p, w, h, px),
            EffectKind::Sharpen => run_sharpen(p, w, h, px),
            EffectKind::Noise => run_noise(p, w, h, px),
            EffectKind::Brightness => run_bright(p, w, h, px),
            EffectKind::Invert => run_invert(p, w, h, px),
            EffectKind::Threshold => run_threshold(p, w, h, px),
            EffectKind::AlphaThreshold => run_alpha_threshold(p, w, h, px),
            EffectKind::Posterise => run_poster(p, w, h, px),
            EffectKind::Palette => run_palette(p, w, h, px),
            EffectKind::Dither => run_dither(p, w, h, px),
            EffectKind::LineArt => run_lineart(p, w, h, px),
            EffectKind::Ascii => ascii::run_ascii(p, w, h, px),
            EffectKind::NormalMap => run_normal(p, w, h, px),
            EffectKind::Emboss => run_emboss(p, w, h, px),
            EffectKind::Glow => run_glow(p, w, h, px),
            EffectKind::Vignette => run_vignette(p, w, h, px),
            EffectKind::Erosion => run_erosion(p, w, h, px),
            EffectKind::PixelSort => run_sort(p, w, h, px),
            EffectKind::Gravity => run_gravity(p, w, h, px),
            EffectKind::RgbShift => run_rgbshift(p, w, h, px),
            EffectKind::Glitch => run_glitch(p, w, h, px),
            EffectKind::Jxl => run_jxl(p, w, h, px),
            EffectKind::Distort => run_distort(p, w, h, px),
        }
    }
}

// ---- shared CPU execution ----------------------------------------------------------------------

/// A new image, row by row: `f(y, source row, output row)`.
fn map_rows(src: &[u32], w: usize, h: usize, f: impl Fn(usize, &[u32], &mut [u32]) + Send + Sync) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| f(y, &src[y * w..(y + 1) * w], row));
    out
}

/// Columns are worked on in bands this wide, so reading them is not one cache miss per pixel.
const BAND: usize = 32;

/// A new image, column by column: `f(x, source column, output column)`, each column `h` long.
fn map_columns(src: &[u32], w: usize, h: usize, f: impl Fn(usize, &[u32], &mut [u32]) + Send + Sync) -> Vec<u32> {
    let bands = w.div_ceil(BAND);
    let mut work: Vec<Vec<u32>> = (0..bands).map(|b| vec![0u32; BAND.min(w - b * BAND) * h]).collect();
    par_chunks(&mut work, 1, |b, slot| {
        let out = &mut slot[0];
        let x0 = b * BAND;
        let bw = BAND.min(w - x0);
        let mut cols = vec![0u32; bw * h];
        for y in 0..h {
            let row = &src[y * w + x0..y * w + x0 + bw];
            for (c, &v) in row.iter().enumerate() {
                cols[c * h + y] = v;
            }
        }
        for c in 0..bw {
            f(x0 + c, &cols[c * h..(c + 1) * h], &mut out[c * h..(c + 1) * h]);
        }
    });
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = work[x / BAND][(x % BAND) * h + y];
        }
    });
    out
}

// ---- small helpers -----------------------------------------------------------------------------

fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// A hash for test pictures elsewhere (`gpu_fx`).
#[cfg(test)]
pub(crate) fn tests_hash(a: u32, b: u32) -> u32 {
    hash3(a, b, 0)
}

fn hash3(a: u32, b: u32, c: u32) -> u32 {
    hash32(a.wrapping_mul(0x9E37_79B1) ^ hash32(b.wrapping_mul(0x85EB_CA6B) ^ hash32(c ^ 0x27d4_eb2f)))
}

/// A hash as a number in [0, 1).
fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.0
}

fn pack_rgb(c: [u8; 3]) -> u32 {
    u32::from_ne_bytes([c[0], c[1], c[2], 255])
}

/// The colour of a premultiplied pixel as straight (not premultiplied) bytes, plus its alpha.
fn straight(p: u32) -> [u8; 4] {
    let [r, g, b, a] = p.to_ne_bytes();
    if a == 255 || a == 0 {
        return [r, g, b, a];
    }
    let un = |c: u8| ((c as u32 * 255 + a as u32 / 2) / a as u32).min(255) as u8;
    [un(r), un(g), un(b), a]
}

/// Brightness 0..=255 of straight colour bytes.
fn luma8(s: [u8; 4]) -> i32 {
    (54 * s[0] as i32 + 183 * s[1] as i32 + 18 * s[2] as i32) / 255
}

/// Premultiplies straight colour by `a`.
fn premultiply(c: [u8; 3], a: u8) -> u32 {
    let m = |v: u8| if a == 255 { v } else { ((v as u32 * a as u32 + 127) / 255) as u8 };
    u32::from_ne_bytes([m(c[0]), m(c[1]), m(c[2]), a])
}

fn lerp_pixel(a: u32, b: u32, t: f32) -> u32 {
    let (x, y) = (a.to_ne_bytes(), b.to_ne_bytes());
    let mut o = [0u8; 4];
    for i in 0..4 {
        o[i] = (x[i] as f32 + (y[i] as f32 - x[i] as f32) * t).round().clamp(0.0, 255.0) as u8;
    }
    // (A mix of two valid premultiplied pixels is one; this only guards the rounding.)
    let a = o[3];
    u32::from_ne_bytes([o[0].min(a), o[1].min(a), o[2].min(a), a])
}

// ---- pixel buffer pool ---------------------------------------------------------------------------

/// Whole-layer pixel buffers handed back after a preview was shown, for the next preview's copy
/// of the layer. A fresh 64 MB vector (4096 x 4096) costs about 20 ms of page faults and kernel
/// zeroing, and dropping one unmaps it on whichever thread drops it (the UI thread, for a
/// shown preview); a reused one is a plain 4 ms copy.
static POOL: std::sync::Mutex<Vec<Vec<u32>>> = std::sync::Mutex::new(Vec::new());
/// Buffers smaller than this are not worth keeping (the allocator recycles those itself).
const POOL_MIN: usize = 1 << 20;
const POOL_KEEP: usize = 2;

/// A copy of `source`, in a pooled buffer of the same length when there is one.
pub(crate) fn pooled_copy(source: &[u32]) -> Vec<u32> {
    let reused = {
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        pool.iter().position(|v| v.len() == source.len()).map(|i| pool.swap_remove(i))
    };
    match reused {
        Some(mut v) => {
            v.copy_from_slice(source);
            v
        }
        None => source.to_vec(),
    }
}

/// Hands a buffer back for `pooled_copy` (a few are kept; the oldest goes).
pub(crate) fn recycle(v: Vec<u32>) {
    if v.len() < POOL_MIN {
        return;
    }
    let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
    pool.push(v);
    if pool.len() > POOL_KEEP {
        let oldest = pool.remove(0);
        drop(pool);
        drop(oldest);
    }
}

/// Empties the pool (an effect session ended). The buffers are freed on a worker thread.
pub(crate) fn clear_pool() {
    let kept = std::mem::take(&mut *POOL.lock().unwrap_or_else(|e| e.into_inner()));
    if !kept.is_empty() {
        std::thread::spawn(move || drop(kept));
    }
}

// ---- blur ----------------------------------------------------------------------------------------

fn unpack(p: u32) -> [f32; 4] {
    let [r, g, b, a] = p.to_ne_bytes();
    [r as f32, g as f32, b as f32, a as f32]
}

fn pack(v: [f32; 4]) -> u32 {
    let q = |x: f32| x.round().clamp(0.0, 255.0) as u8;
    let a = q(v[3]);
    u32::from_ne_bytes([q(v[0]).min(a), q(v[1]).min(a), q(v[2]).min(a), a])
}
