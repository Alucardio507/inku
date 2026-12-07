//! Layer effects: blur, dithering, pixel sorting, pixel gravity and erosion.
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

use crate::compute::par_chunks;

mod ascii;
mod more;
pub(crate) use ascii::{AsciiPlan, FONT_AT, ascii_plan};
pub(crate) use more::{bokeh_boost, bokeh_offsets, palette_colours, radial_centre, radial_steps};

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
    Sharpen,
    Pixelate,
    Noise,
    HueSat,
    Brightness,
    Invert,
    Threshold,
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
    Distort,
}

/// The menu's headings, in order.
pub const GROUPS: [&str; 4] = ["Blur & detail", "Colour", "Stylise", "Distort & glitch"];

impl EffectKind {
    /// In the order the menu shows them (grouped as `GROUPS`).
    pub const ALL: [EffectKind; 24] = [
        EffectKind::Blur,
        EffectKind::Sharpen,
        EffectKind::Pixelate,
        EffectKind::Noise,
        EffectKind::HueSat,
        EffectKind::Brightness,
        EffectKind::Invert,
        EffectKind::Threshold,
        EffectKind::Posterise,
        EffectKind::GradientMap,
        EffectKind::Palette,
        EffectKind::Dither,
        EffectKind::LineArt,
        EffectKind::Ascii,
        EffectKind::NormalMap,
        EffectKind::Emboss,
        EffectKind::Glow,
        EffectKind::Vignette,
        EffectKind::Erosion,
        EffectKind::PixelSort,
        EffectKind::Gravity,
        EffectKind::RgbShift,
        EffectKind::Glitch,
        EffectKind::Distort,
    ];

    pub fn name(self) -> &'static str {
        match self {
            EffectKind::Blur => "Blur",
            EffectKind::Sharpen => "Sharpen",
            EffectKind::Pixelate => "Pixelate",
            EffectKind::Noise => "Noise",
            EffectKind::HueSat => "Hue / saturation",
            EffectKind::Brightness => "Brightness",
            EffectKind::Invert => "Invert",
            EffectKind::Threshold => "Threshold",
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
            EffectKind::Distort => "Distort",
        }
    }

    /// Which heading of the menu it sits under (an entry of `GROUPS`).
    pub fn group(self) -> &'static str {
        match self {
            EffectKind::Blur | EffectKind::Sharpen | EffectKind::Pixelate | EffectKind::Noise => GROUPS[0],
            EffectKind::HueSat
            | EffectKind::Brightness
            | EffectKind::Invert
            | EffectKind::Threshold
            | EffectKind::Posterise
            | EffectKind::GradientMap
            | EffectKind::Palette => GROUPS[1],
            EffectKind::Dither
            | EffectKind::LineArt
            | EffectKind::Ascii
            | EffectKind::NormalMap
            | EffectKind::Emboss
            | EffectKind::Glow
            | EffectKind::Vignette
            | EffectKind::Erosion => GROUPS[2],
            _ => GROUPS[3],
        }
    }

    pub fn summary(self) -> &'static str {
        match self {
            EffectKind::Blur => "Soften the layer: gaussian, box, motion, bokeh, zoom or spin.",
            EffectKind::Sharpen => "Bring out fine detail (unsharp mask).",
            EffectKind::Pixelate => "Turn the layer into big square pixels.",
            EffectKind::Noise => "Add film grain, in grey or colour.",
            EffectKind::HueSat => "Shift the hues, and change saturation and lightness.",
            EffectKind::Brightness => "Brightness, contrast and gamma.",
            EffectKind::Invert => "Flip the colours, all of them or some channels.",
            EffectKind::Threshold => "Everything light or dark: two colours only.",
            EffectKind::Posterise => "Fewer shades per channel, in flat bands.",
            EffectKind::GradientMap => "Recolour by brightness with a three-colour gradient.",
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
            EffectKind::Distort => "Wave, ripple, twirl, bulge or pinch.",
        }
    }

    pub fn params(self) -> &'static [ParamDef] {
        match self {
            EffectKind::Blur => BLUR,
            EffectKind::Sharpen => more::SHARPEN,
            EffectKind::Pixelate => more::PIXELATE,
            EffectKind::Noise => more::NOISE,
            EffectKind::HueSat => more::HUESAT,
            EffectKind::Brightness => more::BRIGHT,
            EffectKind::Invert => more::INVERT,
            EffectKind::Threshold => more::THRESHOLD,
            EffectKind::Posterise => more::POSTER,
            EffectKind::GradientMap => more::GRADIENT,
            EffectKind::Palette => more::PALETTE,
            EffectKind::Dither => DITHER,
            EffectKind::LineArt => more::LINEART,
            EffectKind::Ascii => ascii::ASCII,
            EffectKind::NormalMap => more::NORMAL,
            EffectKind::Emboss => more::EMBOSS,
            EffectKind::Glow => more::GLOW,
            EffectKind::Vignette => more::VIGNETTE,
            EffectKind::Erosion => EROSION,
            EffectKind::PixelSort => SORT,
            EffectKind::Gravity => GRAVITY,
            EffectKind::RgbShift => more::RGBSHIFT,
            EffectKind::Glitch => more::GLITCH,
            EffectKind::Distort => more::DISTORT,
        }
    }

    /// Classifies the effect for tile scheduling and resource planning. Mixed-technique effects
    /// use the most conservative class until a specific parameter combination is described.
    #[allow(dead_code)] // See EffectExecutionClass: the UI coordinator is not wired to scheduling yet.
    pub fn execution_class(self) -> EffectExecutionClass {
        use EffectExecutionClass as C;
        match self {
            Self::Noise | Self::HueSat | Self::Brightness | Self::Invert | Self::Threshold
            | Self::Posterise | Self::GradientMap | Self::Vignette => C::Pointwise,
            Self::Palette | Self::Blur => C::Global,
            Self::Sharpen | Self::Pixelate | Self::LineArt | Self::Ascii | Self::NormalMap | Self::Emboss
            | Self::Glow | Self::Erosion | Self::RgbShift | Self::Glitch | Self::Distort => C::Neighbourhood,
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

    /// Runs the effect on `w * h` premultiplied pixels and returns the new ones (same size).
    pub fn run(self, p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
        if w == 0 || h == 0 || px.len() != w * h {
            return px;
        }
        // Optional GPU fast path (`gpu_fx`); `Err` hands the pixels back for the CPU kernel.
        match crate::gpu_fx::try_run(self, p, w, h, px) {
            Ok(out) => out,
            Err(px) => self.run_cpu(p, w, h, px),
        }
    }

    /// The reference implementation on the CPU (`run` without the GPU fast path).
    pub(crate) fn run_cpu(self, p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
        if w == 0 || h == 0 || px.len() != w * h {
            return px;
        }
        match self {
            EffectKind::Blur => run_blur(p, w, h, px),
            EffectKind::Sharpen => more::run_sharpen(p, w, h, px),
            EffectKind::Pixelate => more::run_pixelate(p, w, h, px),
            EffectKind::Noise => more::run_noise(p, w, h, px),
            EffectKind::HueSat => more::run_huesat(p, w, h, px),
            EffectKind::Brightness => more::run_bright(p, w, h, px),
            EffectKind::Invert => more::run_invert(p, w, h, px),
            EffectKind::Threshold => more::run_threshold(p, w, h, px),
            EffectKind::Posterise => more::run_poster(p, w, h, px),
            EffectKind::GradientMap => more::run_gradient(p, w, h, px),
            EffectKind::Palette => more::run_palette(p, w, h, px),
            EffectKind::Dither => run_dither(p, w, h, px),
            EffectKind::LineArt => more::run_lineart(p, w, h, px),
            EffectKind::Ascii => ascii::run_ascii(p, w, h, px),
            EffectKind::NormalMap => more::run_normal(p, w, h, px),
            EffectKind::Emboss => more::run_emboss(p, w, h, px),
            EffectKind::Glow => more::run_glow(p, w, h, px),
            EffectKind::Vignette => more::run_vignette(p, w, h, px),
            EffectKind::Erosion => run_erosion(p, w, h, px),
            EffectKind::PixelSort => run_sort(p, w, h, px),
            EffectKind::Gravity => run_gravity(p, w, h, px),
            EffectKind::RgbShift => more::run_rgbshift(p, w, h, px),
            EffectKind::Glitch => more::run_glitch(p, w, h, px),
            EffectKind::Distort => more::run_distort(p, w, h, px),
        }
    }
}

const BLUR: &[ParamDef] = &[
    ParamDef {
        key: "technique",
        label: "Technique",
        kind: Kind::Choice {
            options: &["Gaussian", "Box", "Triangle", "Motion", "Bokeh", "Zoom", "Spin"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "radius",
        label: "Radius",
        kind: Kind::Slider { min: 1.0, max: 300.0, step: 1.0, default: 8.0, unit: " px", canvas_max: Some(0.25) },
        when: None,
    },
    ParamDef {
        key: "axis",
        label: "Direction",
        kind: Kind::Choice { options: &["Both", "Horizontal only", "Vertical only"], default: 0 },
        when: only("technique", &[0, 1, 2]),
    },
    ParamDef {
        key: "angle",
        label: "Angle",
        kind: Kind::Angle { default: 0.0 },
        when: only("technique", &[3]),
    },
    ParamDef {
        key: "shape",
        label: "Aperture",
        kind: Kind::Choice { options: &["Disc", "Hexagon", "Pentagon"], default: 0 },
        when: only("technique", &[4]),
    },
    ParamDef {
        key: "boost",
        label: "Highlights",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 40.0, unit: "%", canvas_max: None },
        when: only("technique", &[4]),
    },
    ParamDef {
        key: "cx",
        label: "Centre X",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 50.0, unit: "%", canvas_max: None },
        when: only("technique", &[5, 6]),
    },
    ParamDef {
        key: "cy",
        label: "Centre Y",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 50.0, unit: "%", canvas_max: None },
        when: only("technique", &[5, 6]),
    },
];

const DITHER: &[ParamDef] = &[
    ParamDef {
        key: "method",
        label: "Dithering",
        kind: Kind::Choice {
            options: &[
                "Floyd–Steinberg",
                "Atkinson",
                "Jarvis–Judice–Ninke",
                "Stucki",
                "Burkes",
                "Sierra",
                "Sierra two-row",
                "Sierra Lite",
                "Bayer (ordered)",
                "Halftone dots",
                "White noise",
                "Gradient noise",
            ],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "serpentine",
        label: "Serpentine scan",
        kind: Kind::Toggle { default: true },
        when: only("method", &[0, 1, 2, 3, 4, 5, 6, 7]),
    },
    ParamDef {
        key: "diffusion",
        label: "Error diffusion",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: only("method", &[0, 1, 2, 3, 4, 5, 6, 7]),
    },
    ParamDef {
        key: "bayer",
        label: "Matrix size",
        kind: Kind::Choice { options: &["2 × 2", "4 × 4", "8 × 8", "16 × 16"], default: 2 },
        when: only("method", &[8]),
    },
    ParamDef {
        key: "cell",
        label: "Dot size",
        kind: Kind::Slider { min: 2.0, max: 64.0, step: 1.0, default: 8.0, unit: " px", canvas_max: None },
        when: only("method", &[9]),
    },
    ParamDef {
        key: "angle",
        label: "Dot angle",
        kind: Kind::Angle { default: 45.0 },
        when: only("method", &[9]),
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: only("method", &[10]),
    },
    ParamDef {
        key: "strength",
        label: "Pattern strength",
        kind: Kind::Slider { min: 0.0, max: 200.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: only("method", &[8, 9, 10, 11]),
    },
    ParamDef {
        key: "pixel",
        label: "Pixel size",
        kind: Kind::Slider { min: 1.0, max: 32.0, step: 1.0, default: 1.0, unit: " px", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "palette",
        label: "Colours",
        kind: Kind::Choice {
            options: &["Greyscale / duotone", "Colour levels (RGB)", "Game Boy", "CGA", "PICO-8"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "tones",
        label: "Tones",
        kind: Kind::Slider { min: 2.0, max: 16.0, step: 1.0, default: 2.0, unit: "", canvas_max: None },
        when: only("palette", &[0]),
    },
    ParamDef {
        key: "dark",
        label: "Darkest colour",
        kind: Kind::Colour { default: [0, 0, 0] },
        when: only("palette", &[0]),
    },
    ParamDef {
        key: "light",
        label: "Lightest colour",
        kind: Kind::Colour { default: [255, 255, 255] },
        when: only("palette", &[0]),
    },
    ParamDef {
        key: "levels",
        label: "Levels per channel",
        kind: Kind::Slider { min: 2.0, max: 16.0, step: 1.0, default: 2.0, unit: "", canvas_max: None },
        when: only("palette", &[1]),
    },
    ParamDef {
        key: "brightness",
        label: "Brightness",
        kind: Kind::Slider { min: -100.0, max: 100.0, step: 1.0, default: 0.0, unit: "", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "contrast",
        label: "Contrast",
        kind: Kind::Slider { min: -100.0, max: 100.0, step: 1.0, default: 0.0, unit: "", canvas_max: None },
        when: None,
    },
    ParamDef { key: "gamma", label: "Linear light", kind: Kind::Toggle { default: false }, when: None },
    ParamDef {
        key: "dither_alpha",
        label: "Dither alpha",
        kind: Kind::Toggle { default: false },
        when: None,
    },
];

const SORT: &[ParamDef] = &[
    ParamDef {
        key: "direction",
        label: "Sort along",
        kind: Kind::Angle { default: 0.0 },
        when: None,
    },
    ParamDef {
        key: "by",
        label: "Sort by",
        kind: Kind::Choice {
            options: &["Brightness", "Hue", "Saturation", "Red", "Green", "Blue", "Opacity"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "order",
        label: "Order",
        kind: Kind::Choice { options: &["Ascending", "Descending"], default: 0 },
        when: None,
    },
    ParamDef {
        key: "mode",
        label: "Which pixels",
        kind: Kind::Choice {
            options: &["Whole line", "Brightness range", "Between edges", "Random lengths"],
            default: 1,
        },
        when: None,
    },
    ParamDef {
        key: "low",
        label: "Darkest sorted",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 25.0, unit: "%", canvas_max: None },
        when: only("mode", &[1]),
    },
    ParamDef {
        key: "high",
        label: "Lightest sorted",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 80.0, unit: "%", canvas_max: None },
        when: only("mode", &[1]),
    },
    ParamDef {
        key: "invert",
        label: "Invert range",
        kind: Kind::Toggle { default: false },
        when: only("mode", &[1]),
    },
    ParamDef {
        key: "edge",
        label: "Edge detail",
        kind: Kind::Slider { min: 1.0, max: 100.0, step: 1.0, default: 20.0, unit: "%", canvas_max: None },
        when: only("mode", &[2]),
    },
    ParamDef {
        key: "length",
        label: "Max run (0 = any)",
        kind: Kind::Slider { min: 0.0, max: 2000.0, step: 1.0, default: 0.0, unit: " px", canvas_max: Some(0.5) },
        when: None,
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: only("mode", &[3]),
    },
    ParamDef { key: "skip_clear", label: "Skip transparent", kind: Kind::Toggle { default: true }, when: None },
];

const GRAVITY: &[ParamDef] = &[
    ParamDef {
        key: "direction",
        label: "Fall toward",
        kind: Kind::Angle { default: 270.0 },
        when: None,
    },
    ParamDef {
        key: "empty",
        label: "Empty space is",
        kind: Kind::Choice {
            options: &["Transparent pixels", "A colour", "Lighter than", "Darker than"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "colour",
        label: "Empty colour",
        kind: Kind::Colour { default: [255, 255, 255] },
        when: only("empty", &[1, 2, 3]),
    },
    ParamDef {
        key: "tolerance",
        label: "Colour tolerance",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 10.0, unit: "%", canvas_max: None },
        when: only("empty", &[1]),
    },
    ParamDef {
        key: "threshold",
        label: "Brightness limit",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 90.0, unit: "%", canvas_max: None },
        when: only("empty", &[2, 3]),
    },
    ParamDef {
        key: "amount",
        label: "Fall amount",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "variation",
        label: "Variation",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 0.0, unit: "%", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: None,
    },
];

const EROSION: &[ParamDef] = &[
    ParamDef {
        key: "operation",
        label: "Operation",
        kind: Kind::Choice { options: &["Erode", "Dilate", "Open", "Close"], default: 0 },
        when: None,
    },
    ParamDef {
        key: "object",
        label: "Shapes are",
        kind: Kind::Choice { options: &["Light areas", "Dark areas", "Opaque pixels"], default: 1 },
        when: None,
    },
    ParamDef {
        key: "shape",
        label: "Brush shape",
        kind: Kind::Choice { options: &["Round", "Square", "Diamond", "Horizontal line", "Vertical line"], default: 0 },
        when: None,
    },
    ParamDef {
        key: "radius",
        label: "Radius",
        kind: Kind::Slider { min: 1.0, max: 50.0, step: 1.0, default: 3.0, unit: " px", canvas_max: Some(0.1) },
        when: None,
    },
    ParamDef {
        key: "roughness",
        label: "Roughness",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 0.0, unit: "%", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "strength",
        label: "Strength",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: None,
    },
];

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
    let bands = (w + BAND - 1) / BAND;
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

/// `more::gauss_f32`, for the GPU map blur's test (`gpu_fx`).
#[cfg(test)]
pub(crate) fn tests_gauss_f32(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    more::tests_gauss_f32(src, w, h, sigma)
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

/// A box blur of radius `r` along one line (the line's ends repeat outward).
fn box_line(inp: &[[f32; 4]], out: &mut [[f32; 4]], r: usize) {
    let n = inp.len();
    if n == 0 {
        return;
    }
    if r == 0 {
        out.copy_from_slice(inp);
        return;
    }
    let at = |i: isize| inp[i.clamp(0, n as isize - 1) as usize];
    let r = r as isize;
    let win = (2 * r + 1) as f64;
    let mut sum = [0f64; 4];
    for k in -r..=r {
        let v = at(k);
        for c in 0..4 {
            sum[c] += v[c] as f64;
        }
    }
    for i in 0..n as isize {
        let o = &mut out[i as usize];
        for c in 0..4 {
            o[c] = (sum[c] / win) as f32;
        }
        let (add, sub) = (at(i + r + 1), at(i - r));
        for c in 0..4 {
            sum[c] += add[c] as f64 - sub[c] as f64;
        }
    }
}

/// One line through a chain of box blurs.
fn blur_line(inp: &[u32], out: &mut [u32], radii: &[usize]) {
    let n = inp.len();
    let mut a: Vec<[f32; 4]> = inp.iter().map(|&p| unpack(p)).collect();
    let mut b = vec![[0f32; 4]; n];
    for &r in radii {
        box_line(&a, &mut b, r);
        std::mem::swap(&mut a, &mut b);
    }
    for (o, v) in out.iter_mut().zip(&a) {
        *o = pack(*v);
    }
}

/// Radii of three box blurs that together come very close to a Gaussian of deviation `sigma`.
pub(crate) fn gaussian_boxes(sigma: f64) -> [usize; 3] {
    let n = 3.0;
    let ideal = (12.0 * sigma * sigma / n + 1.0).sqrt();
    let mut wl = ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m = ((12.0 * sigma * sigma - n * (wl * wl) as f64 - 4.0 * n * wl as f64 - 3.0 * n) / (-4.0 * wl as f64 - 4.0))
        .round() as i64;
    let radius = |i: i64| {
        let width = if i < m { wl } else { wu };
        ((width - 1) / 2) as usize
    };
    [radius(0), radius(1), radius(2)]
}

/// Bilinear sample with the edge pixels repeating outward.
fn sample(src: &[u32], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let (xf, yf) = (x.floor(), y.floor());
    let (fx, fy) = (x - xf, y - yf);
    let cx = |v: f32| (v as isize).clamp(0, w as isize - 1) as usize;
    let cy = |v: f32| (v as isize).clamp(0, h as isize - 1) as usize;
    let (x0, x1, y0, y1) = (cx(xf), cx(xf + 1.0), cy(yf), cy(yf + 1.0));
    let (a, b, c, d) = (unpack(src[y0 * w + x0]), unpack(src[y0 * w + x1]), unpack(src[y1 * w + x0]), unpack(src[y1 * w + x1]));
    let mut o = [0f32; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * fx;
        let bottom = c[i] + (d[i] - c[i]) * fx;
        o[i] = top + (bottom - top) * fy;
    }
    o
}

/// Motion blur: the average along a line `len` pixels either way of the pixel.
fn motion_blur(src: &[u32], w: usize, h: usize, len: f64, angle_deg: f64) -> Vec<u32> {
    let a = angle_deg.to_radians();
    let (dx, dy) = (a.cos() as f32, -(a.sin() as f32)); // (screen y points down)
    let steps = len.ceil().max(1.0) as i32;
    let norm = 1.0 / (2 * steps + 1) as f32;
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut sum = [0f32; 4];
            for t in -steps..=steps {
                let s = sample(src, w, h, x as f32 + t as f32 * dx, y as f32 + t as f32 * dy);
                for c in 0..4 {
                    sum[c] += s[c];
                }
            }
            *o = pack([sum[0] * norm, sum[1] * norm, sum[2] * norm, sum[3] * norm]);
        }
    });
    out
}

fn run_blur(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let radius = p.num("radius").max(0.0);
    let technique = p.index("technique");
    match technique {
        4 => return more::bokeh(&px, w, h, radius, p.index("shape"), p.num("boost")),
        5 | 6 => return more::radial_blur(&px, w, h, radius, technique == 6, p.num("cx"), p.num("cy")),
        _ => {}
    }
    if technique == 3 {
        let angle = p.num("angle").rem_euclid(180.0);
        // Straight along a row or a column, the running sum is far faster than sampling.
        if angle == 0.0 {
            let r = [radius.round() as usize];
            return map_rows(&px, w, h, |_, i, o| blur_line(i, o, &r));
        }
        if angle == 90.0 {
            let r = [radius.round() as usize];
            return map_columns(&px, w, h, |_, i, o| blur_line(i, o, &r));
        }
        return motion_blur(&px, w, h, radius, angle);
    }
    let radii: Vec<usize> = match technique {
        0 => gaussian_boxes(radius).to_vec(),
        1 => vec![radius.round() as usize],
        _ => {
            let half = (radius / 2.0).ceil() as usize;
            vec![half, half]
        }
    };
    let axis = p.index("axis");
    let mut img = px;
    if axis != 2 {
        img = map_rows(&img, w, h, |_, i, o| blur_line(i, o, &radii));
    }
    if axis != 1 {
        img = map_columns(&img, w, h, |_, i, o| blur_line(i, o, &radii));
    }
    img
}

// ---- dithering -----------------------------------------------------------------------------------

/// sRGB (0..255) to linear light (0..255).
fn srgb_to_linear(v: f32) -> f32 {
    let c = v / 255.0;
    let l = if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    l * 255.0
}

/// What a pixel's channel is worth while dithering, per input byte: brightness and contrast
/// applied, then (optionally) converted to linear light.
fn build_lut(gamma: bool, brightness: f32, contrast: f32) -> [f32; 256] {
    let k = (1.0 + contrast / 100.0).max(0.0);
    let mut lut = [0f32; 256];
    for (v, slot) in lut.iter_mut().enumerate() {
        let a = ((v as f32 - 127.5) * k + 127.5 + brightness * 2.55).clamp(0.0, 255.0);
        *slot = if gamma { srgb_to_linear(a) } else { a };
    }
    lut
}

/// The pixel's colour in dithering space, or None for a fully transparent pixel (left alone).
fn prep(p: u32, lut: &[f32; 256], grey: bool) -> Option<[f32; 3]> {
    let s = straight(p);
    if s[3] == 0 {
        return None;
    }
    let (r, g, b) = (lut[s[0] as usize], lut[s[1] as usize], lut[s[2] as usize]);
    Some(if grey {
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b;
        [y, y, y]
    } else {
        [r, g, b]
    })
}

enum QKind {
    /// A run of tones from one colour to another, picked by the pixel's brightness.
    Tone { work: Vec<f32>, out: Vec<[u8; 3]> },
    /// The same evenly spaced levels in each of red, green and blue.
    Channels { work: Vec<f32>, out: Vec<u8> },
    /// A fixed list of colours; `spread` is how far an ordered pattern may push a pixel.
    Palette { work: Vec<[f32; 3]>, out: Vec<[u8; 3]>, spread: f32 },
}

/// Turns a colour in dithering space into one of the colours the result may use.
struct Quantiser {
    kind: QKind,
}

/// The index of the level closest to `v` (`levels` ascending).
fn nearest_level(levels: &[f32], v: f32) -> usize {
    let mut best = 0;
    let mut dist = f32::MAX;
    for (i, &l) in levels.iter().enumerate() {
        let d = (l - v).abs();
        if d < dist {
            dist = d;
            best = i;
        }
    }
    best
}

/// Ordered dithering between the two levels around `v`: the upper one when `v` is further up
/// between them than the threshold `t` (0..1).
fn bracket_level(levels: &[f32], v: f32, t: f32) -> usize {
    let n = levels.len();
    if v <= levels[0] {
        return 0;
    }
    if v >= levels[n - 1] {
        return n - 1;
    }
    let mut hi = 1;
    while levels[hi] < v {
        hi += 1;
    }
    let lo = hi - 1;
    let frac = (v - levels[lo]) / (levels[hi] - levels[lo]);
    if frac > t { hi } else { lo }
}

impl Quantiser {
    /// Black to white (or any two colours) in `n` even steps.
    fn tones(n: usize, dark: [u8; 3], light: [u8; 3], gamma: bool) -> Quantiser {
        let n = n.max(2);
        let lin = |v: f32| if gamma { srgb_to_linear(v) } else { v };
        let t = |k: usize| k as f32 / (n - 1) as f32;
        let work = (0..n).map(|k| lin(255.0 * t(k))).collect();
        let mix = |a: u8, b: u8, k: usize| (a as f32 + (b as f32 - a as f32) * t(k)).round().clamp(0.0, 255.0) as u8;
        let out = (0..n).map(|k| [mix(dark[0], light[0], k), mix(dark[1], light[1], k), mix(dark[2], light[2], k)]).collect();
        Quantiser { kind: QKind::Tone { work, out } }
    }

    fn channels(n: usize, gamma: bool) -> Quantiser {
        let n = n.max(2);
        let lin = |v: f32| if gamma { srgb_to_linear(v) } else { v };
        let out: Vec<u8> = (0..n).map(|k| (255.0 * k as f32 / (n - 1) as f32).round() as u8).collect();
        let work = out.iter().map(|&v| lin(v as f32)).collect();
        Quantiser { kind: QKind::Channels { work, out } }
    }

    fn palette(colours: &[[u8; 3]], gamma: bool) -> Quantiser {
        let lin = |v: u8| if gamma { srgb_to_linear(v as f32) } else { v as f32 };
        let work: Vec<[f32; 3]> = colours.iter().map(|c| [lin(c[0]), lin(c[1]), lin(c[2])]).collect();
        // How far apart neighbouring colours are, on average: the push an ordered pattern needs.
        let mut total = 0.0f32;
        for (i, a) in work.iter().enumerate() {
            let mut nearest = f32::MAX;
            for (j, b) in work.iter().enumerate() {
                if i != j {
                    let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt();
                    nearest = nearest.min(d);
                }
            }
            if nearest.is_finite() && nearest < f32::MAX {
                total += nearest;
            }
        }
        let spread = total / work.len().max(1) as f32 / 3f32.sqrt();
        Quantiser { kind: QKind::Palette { work, out: colours.to_vec(), spread } }
    }

    /// Dither on brightness only (the pixels become grey before they are dithered).
    fn grey(&self) -> bool {
        matches!(self.kind, QKind::Tone { .. })
    }

    /// The closest allowed colour: in dithering space (to measure the error) and as bytes.
    fn nearest(&self, c: [f32; 3]) -> ([f32; 3], [u8; 3]) {
        match &self.kind {
            QKind::Tone { work, out } => {
                let k = nearest_level(work, c[0]);
                ([work[k]; 3], out[k])
            }
            QKind::Channels { work, out } => {
                let (a, b, d) = (nearest_level(work, c[0]), nearest_level(work, c[1]), nearest_level(work, c[2]));
                ([work[a], work[b], work[d]], [out[a], out[b], out[d]])
            }
            QKind::Palette { work, out, .. } => {
                let mut best = 0;
                let mut dist = f32::MAX;
                for (i, p) in work.iter().enumerate() {
                    let d = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                    if d < dist {
                        dist = d;
                        best = i;
                    }
                }
                (work[best], out[best])
            }
        }
    }

    /// Ordered dithering: `t` (0..1) is the pattern's threshold at this pixel.
    fn ordered(&self, c: [f32; 3], t: f32, strength: f32) -> [u8; 3] {
        let t = 0.5 + (t - 0.5) * strength;
        match &self.kind {
            QKind::Tone { work, out } => out[bracket_level(work, c[0], t)],
            QKind::Channels { work, out } => {
                [out[bracket_level(work, c[0], t)], out[bracket_level(work, c[1], t)], out[bracket_level(work, c[2], t)]]
            }
            QKind::Palette { spread, .. } => {
                let push = (t - 0.5) * spread;
                self.nearest([c[0] + push, c[1] + push, c[2] + push]).1
            }
        }
    }
}

const GAME_BOY: &[[u8; 3]] = &[[15, 56, 15], [48, 98, 48], [139, 172, 15], [155, 188, 15]];
const CGA: &[[u8; 3]] = &[[0, 0, 0], [85, 255, 255], [255, 85, 255], [255, 255, 255]];
const PICO8: &[[u8; 3]] = &[
    [0, 0, 0],
    [29, 43, 83],
    [126, 37, 83],
    [0, 135, 81],
    [171, 82, 54],
    [95, 87, 79],
    [194, 195, 199],
    [255, 241, 232],
    [255, 0, 77],
    [255, 163, 0],
    [255, 236, 39],
    [0, 228, 54],
    [41, 173, 255],
    [131, 118, 156],
    [255, 119, 168],
    [255, 204, 170],
];

fn build_quantiser(p: &Params, gamma: bool) -> Quantiser {
    match p.index("palette") {
        0 => Quantiser::tones(p.num("tones").round() as usize, p.colour("dark"), p.colour("light"), gamma),
        1 => Quantiser::channels(p.num("levels").round() as usize, gamma),
        2 => Quantiser::palette(GAME_BOY, gamma),
        3 => Quantiser::palette(CGA, gamma),
        _ => Quantiser::palette(PICO8, gamma),
    }
}

/// Where an error goes: `(dx, dy, weight)`, each weight over `div`.
struct Kernel {
    div: f32,
    taps: &'static [(i32, i32, f32)],
}

const KERNELS: [Kernel; 8] = [
    // Floyd–Steinberg
    Kernel { div: 16.0, taps: &[(1, 0, 7.0), (-1, 1, 3.0), (0, 1, 5.0), (1, 1, 1.0)] },
    // Atkinson (only three quarters of the error is passed on, so flat areas stay crisp)
    Kernel { div: 8.0, taps: &[(1, 0, 1.0), (2, 0, 1.0), (-1, 1, 1.0), (0, 1, 1.0), (1, 1, 1.0), (0, 2, 1.0)] },
    // Jarvis–Judice–Ninke
    Kernel {
        div: 48.0,
        taps: &[
            (1, 0, 7.0), (2, 0, 5.0),
            (-2, 1, 3.0), (-1, 1, 5.0), (0, 1, 7.0), (1, 1, 5.0), (2, 1, 3.0),
            (-2, 2, 1.0), (-1, 2, 3.0), (0, 2, 5.0), (1, 2, 3.0), (2, 2, 1.0),
        ],
    },
    // Stucki
    Kernel {
        div: 42.0,
        taps: &[
            (1, 0, 8.0), (2, 0, 4.0),
            (-2, 1, 2.0), (-1, 1, 4.0), (0, 1, 8.0), (1, 1, 4.0), (2, 1, 2.0),
            (-2, 2, 1.0), (-1, 2, 2.0), (0, 2, 4.0), (1, 2, 2.0), (2, 2, 1.0),
        ],
    },
    // Burkes
    Kernel {
        div: 32.0,
        taps: &[(1, 0, 8.0), (2, 0, 4.0), (-2, 1, 2.0), (-1, 1, 4.0), (0, 1, 8.0), (1, 1, 4.0), (2, 1, 2.0)],
    },
    // Sierra
    Kernel {
        div: 32.0,
        taps: &[
            (1, 0, 5.0), (2, 0, 3.0),
            (-2, 1, 2.0), (-1, 1, 4.0), (0, 1, 5.0), (1, 1, 4.0), (2, 1, 2.0),
            (-1, 2, 2.0), (0, 2, 3.0), (1, 2, 2.0),
        ],
    },
    // Sierra two-row
    Kernel {
        div: 16.0,
        taps: &[(1, 0, 4.0), (2, 0, 3.0), (-2, 1, 1.0), (-1, 1, 2.0), (0, 1, 3.0), (1, 1, 2.0), (2, 1, 1.0)],
    },
    // Sierra Lite
    Kernel { div: 4.0, taps: &[(1, 0, 2.0), (-1, 1, 1.0), (0, 1, 1.0)] },
];

/// Error-diffusion dithering. Sequential (each pixel needs the error of the ones before it),
/// but it only keeps a few rows of error around, never a copy of the image.
fn diffuse(
    src: &[u32],
    w: usize,
    h: usize,
    kernel: &Kernel,
    serpentine: bool,
    amount: f32,
    lut: &[f32; 256],
    q: &Quantiser,
) -> Vec<u32> {
    let reach = kernel.taps.iter().map(|t| t.1).max().unwrap_or(0) as usize;
    let pad = 2usize;
    let rows = reach + 1;
    let stride = w + 2 * pad;
    let mut errs: Vec<Vec<[f32; 3]>> = (0..rows).map(|_| vec![[0.0; 3]; stride]).collect();
    let mut out = vec![0u32; w * h];
    let grey = q.grey();
    for y in 0..h {
        let rtl = serpentine && y % 2 == 1;
        let cur = y % rows;
        for i in 0..w {
            let x = if rtl { w - 1 - i } else { i };
            let Some(c0) = prep(src[y * w + x], lut, grey) else { continue };
            let e = errs[cur][x + pad];
            let c = [
                (c0[0] + e[0]).clamp(0.0, 255.0),
                (c0[1] + e[1]).clamp(0.0, 255.0),
                (c0[2] + e[2]).clamp(0.0, 255.0),
            ];
            let (work, bytes) = q.nearest(c);
            out[y * w + x] = pack_rgb(bytes);
            let err = [(c[0] - work[0]) * amount, (c[1] - work[1]) * amount, (c[2] - work[2]) * amount];
            for &(dx, dy, weight) in kernel.taps {
                let dx = if rtl { -dx } else { dx };
                let xx = (x as i32 + dx + pad as i32) as usize;
                let row = (y + dy as usize) % rows;
                let f = weight / kernel.div;
                let t = &mut errs[row][xx];
                t[0] += err[0] * f;
                t[1] += err[1] * f;
                t[2] += err[2] * f;
            }
        }
        // This row's error is spent: clear it, so row y + rows can use the slot.
        for e in errs[cur].iter_mut() {
            *e = [0.0; 3];
        }
    }
    out
}

/// A threshold pattern for ordered dithering: a number in 0..1 for every pixel.
enum Pattern {
    Bayer { n: usize, mat: Vec<f32> },
    Halftone { cell: f32, cos: f32, sin: f32 },
    White { seed: u32 },
    Gradient,
}

/// Bayer's matrix of size `n` (a power of two), as thresholds strictly between 0 and 1.
pub(crate) fn bayer_matrix(n: usize) -> Vec<f32> {
    let mut m = vec![0u32; 1];
    let mut size = 1;
    while size < n {
        let ns = size * 2;
        let mut nm = vec![0u32; ns * ns];
        for y in 0..size {
            for x in 0..size {
                let v = m[y * size + x] * 4;
                nm[y * ns + x] = v;
                nm[y * ns + x + size] = v + 2;
                nm[(y + size) * ns + x] = v + 3;
                nm[(y + size) * ns + x + size] = v + 1;
            }
        }
        m = nm;
        size = ns;
    }
    m.iter().map(|&v| (v as f32 + 0.5) / (n * n) as f32).collect()
}

impl Pattern {
    fn at(&self, x: usize, y: usize) -> f32 {
        match self {
            Pattern::Bayer { n, mat } => mat[(y % n) * n + x % n],
            Pattern::Halftone { cell, cos, sin } => {
                let (xf, yf) = (x as f32 + 0.5, y as f32 + 0.5);
                let u = (xf * cos + yf * sin) / cell;
                let v = (-xf * sin + yf * cos) / cell;
                let (fu, fv) = (u - u.round(), v - v.round());
                let tau = std::f32::consts::TAU;
                0.5 + 0.25 * ((tau * fu).cos() + (tau * fv).cos())
            }
            Pattern::White { seed } => unit(hash3(x as u32, y as u32, *seed)),
            Pattern::Gradient => {
                // Interleaved gradient noise.
                let v = 0.067_110_56 * x as f32 + 0.005_837_15 * y as f32;
                let f = (52.982_918_9 * (v - v.floor())).fract();
                f.abs()
            }
        }
    }
}

/// Dithers `src` (whatever the pixel size) and returns opaque colours; pixels that were fully
/// transparent stay 0.
fn dither_core(src: &[u32], w: usize, h: usize, p: &Params, q: &Quantiser, lut: &[f32; 256]) -> Vec<u32> {
    let method = p.index("method");
    if method < KERNELS.len() {
        return diffuse(src, w, h, &KERNELS[method], p.flag("serpentine"), (p.num("diffusion") / 100.0) as f32, lut, q);
    }
    let pattern = match method {
        8 => {
            let n = 2usize << p.index("bayer").min(3);
            Pattern::Bayer { n, mat: bayer_matrix(n) }
        }
        9 => {
            let a = (p.num("angle") as f32).to_radians();
            Pattern::Halftone { cell: p.num("cell").max(2.0) as f32, cos: a.cos(), sin: a.sin() }
        }
        10 => Pattern::White { seed: p.num("seed") as u32 },
        _ => Pattern::Gradient,
    };
    let strength = (p.num("strength") / 100.0) as f32;
    let grey = q.grey();
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            if let Some(c) = prep(src[y * w + x], lut, grey) {
                *o = pack_rgb(q.ordered(c, pattern.at(x, y), strength));
            }
        }
    });
    out
}

/// Each `b` x `b` block of pixels averaged into one (premultiplied, so edges stay right).
fn downscale(src: &[u32], w: usize, h: usize, b: usize) -> (Vec<u32>, usize, usize) {
    let (sw, sh) = ((w + b - 1) / b, (h + b - 1) / b);
    let mut out = vec![0u32; sw * sh];
    par_chunks(&mut out, sw, |sy, row| {
        let (y0, y1) = (sy * b, (sy * b + b).min(h));
        for (sx, o) in row.iter_mut().enumerate() {
            let (x0, x1) = (sx * b, (sx * b + b).min(w));
            let mut s = [0u32; 4];
            for y in y0..y1 {
                for &p in &src[y * w + x0..y * w + x1] {
                    let v = p.to_ne_bytes();
                    for c in 0..4 {
                        s[c] += v[c] as u32;
                    }
                }
            }
            let n = ((y1 - y0) * (x1 - x0)) as u32;
            let m = |c: u32| ((c + n / 2) / n) as u8;
            *o = u32::from_ne_bytes([m(s[0]), m(s[1]), m(s[2]), m(s[3])]);
        }
    });
    (out, sw, sh)
}

/// The reverse of `downscale`: every pixel becomes a `b` x `b` block.
fn upscale(small: &[u32], sw: usize, w: usize, h: usize, b: usize) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        let srow = &small[(y / b) * sw..(y / b + 1) * sw];
        for (x, o) in row.iter_mut().enumerate() {
            *o = srow[x / b];
        }
    });
    out
}

/// Ordered dithering for the GPU (`gpu_fx`), from the same tables the CPU uses. Only the
/// patterns whose thresholds the GPU can reproduce exactly (Bayer, white noise, gradient noise),
/// one pixel per pixel and no dithered transparency; otherwise `None` (the CPU does it).
pub(crate) struct OrderedPlan {
    /// 0 = Bayer, 1 = white noise, 2 = gradient noise.
    pub pattern: u32,
    /// Bayer: the matrix side, and its thresholds; white noise: the seed.
    pub bayer: (u32, Vec<f32>),
    pub seed: u32,
    pub strength: f32,
    pub lut: [f32; 256],
    /// 0 = tones (grey), 1 = channels, 2 = palette.
    pub quantiser: u32,
    /// Tones / channels: one value per level; palette: three per colour.
    pub work: Vec<f32>,
    /// Per level or colour: its bytes (r, g, b).
    pub out: Vec<[u8; 3]>,
    pub spread: f32,
}

pub(crate) fn ordered_plan(p: &Params) -> Option<OrderedPlan> {
    let method = p.index("method");
    let pattern = match method {
        8 => 0,
        10 => 1,
        11 => 2,
        _ => return None,
    };
    if (p.num("pixel").round() as usize).max(1) > 1 || p.flag("dither_alpha") {
        return None;
    }
    let gamma = p.flag("gamma");
    let q = build_quantiser(p, gamma);
    let n = 2usize << p.index("bayer").min(3);
    let (quantiser, work, out, spread) = match q.kind {
        QKind::Tone { work, out } => (0, work, out, 0.0),
        QKind::Channels { work, out } => (1, work, out.iter().map(|&v| [v, v, v]).collect(), 0.0),
        QKind::Palette { work, out, spread } => (2, work.iter().flatten().copied().collect(), out, spread),
    };
    Some(OrderedPlan {
        pattern,
        bayer: (n as u32, bayer_matrix(n)),
        seed: p.num("seed") as u32,
        strength: (p.num("strength") / 100.0) as f32,
        lut: build_lut(gamma, p.num("brightness") as f32, p.num("contrast") as f32),
        quantiser,
        work,
        out,
        spread,
    })
}

fn run_dither(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let gamma = p.flag("gamma");
    let q = build_quantiser(p, gamma);
    let lut = build_lut(gamma, p.num("brightness") as f32, p.num("contrast") as f32);
    let b = (p.num("pixel").round() as usize).max(1);
    let small: (Vec<u32>, usize, usize);
    let (src, sw, sh): (&[u32], usize, usize) = if b > 1 {
        small = downscale(&px, w, h, b);
        (small.0.as_slice(), small.1, small.2)
    } else {
        (px.as_slice(), w, h)
    };

    let mut colour = dither_core(src, sw, sh, p, &q, &lut);
    // Transparency can be dithered too: every pixel becomes fully there or fully gone.
    let mut plane = if p.flag("dither_alpha") {
        let grey: Vec<u32> = src
            .iter()
            .map(|&v| {
                let a = v.to_ne_bytes()[3];
                u32::from_ne_bytes([a, a, a, 255])
            })
            .collect();
        let q2 = Quantiser::tones(2, [0, 0, 0], [255, 255, 255], false);
        Some(dither_core(&grey, sw, sh, p, &q2, &build_lut(false, 0.0, 0.0)))
    } else {
        None
    };
    if b > 1 {
        colour = upscale(&colour, sw, w, h, b);
        plane = plane.map(|pl| upscale(&pl, sw, w, h, b));
    }

    // The colours are straight and opaque so far: give them back their alpha.
    let (px_ref, plane_ref) = (&px, &plane);
    par_chunks(&mut colour, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let a = match plane_ref {
                Some(pl) => {
                    if pl[i].to_ne_bytes()[0] > 127 { 255 } else { 0 }
                }
                None => px_ref[i].to_ne_bytes()[3],
            };
            *o = if a == 0 || *o == 0 {
                0
            } else {
                let c = o.to_ne_bytes();
                premultiply([c[0], c[1], c[2]], a)
            };
        }
    });
    colour
}

// ---- pixel sorting -------------------------------------------------------------------------------

struct SortCfg {
    by: usize,
    descending: bool,
    mode: usize,
    low: i32,
    high: i32,
    invert: bool,
    edge: i32,
    max_len: usize,
    seed: u32,
    skip_clear: bool,
}

/// Hue (0..360) and saturation (0..1) of straight colour bytes.
fn hue_sat(s: [u8; 4]) -> (f32, f32) {
    let (r, g, b) = (s[0] as f32, s[1] as f32, s[2] as f32);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    if d <= 0.0 {
        return (0.0, 0.0);
    }
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h * 60.0, d / max)
}

fn sort_key(p: u32, c: &SortCfg) -> u32 {
    let s = straight(p);
    let k = match c.by {
        0 => luma8(s) as u32 * 256,
        1 => (hue_sat(s).0 * 64.0) as u32,
        2 => (hue_sat(s).1 * 65535.0) as u32,
        3 => s[0] as u32,
        4 => s[1] as u32,
        5 => s[2] as u32,
        _ => s[3] as u32,
    };
    if c.descending { u32::MAX - k } else { k }
}

fn sort_line(line: usize, inp: &[u32], out: &mut [u32], c: &SortCfg) {
    out.copy_from_slice(inp);
    let n = inp.len();
    let qualifies = |p: u32| -> bool {
        if c.skip_clear && p.to_ne_bytes()[3] == 0 {
            return false;
        }
        if c.mode == 1 {
            let l = luma8(straight(p));
            return (l >= c.low && l <= c.high) != c.invert;
        }
        true
    };
    let mut rng = hash3(c.seed, line as u32, 0x5eed);
    let mut i = 0;
    while i < n {
        if !qualifies(inp[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let limit = if c.mode == 3 {
            rng = hash32(rng);
            let top = if c.max_len == 0 { 64 } else { c.max_len };
            1 + (rng as usize % top.max(1))
        } else if c.max_len == 0 {
            n
        } else {
            c.max_len
        };
        let mut j = i + 1;
        while j < n && j - start < limit && qualifies(inp[j]) {
            if c.mode == 2 && (luma8(straight(inp[j - 1])) - luma8(straight(inp[j]))).abs() > c.edge {
                break;
            }
            j += 1;
        }
        if j - start >= 2 {
            out[start..j].sort_by_cached_key(|&p| sort_key(p, c));
        }
        i = j;
    }
}

impl SortCfg {
    fn new(p: &Params) -> SortCfg {
        SortCfg {
            by: p.index("by"),
            descending: p.index("order") == 1,
            mode: p.index("mode"),
            low: (p.num("low").min(p.num("high")) * 2.55).round() as i32,
            high: (p.num("low").max(p.num("high")) * 2.55).round() as i32,
            invert: p.flag("invert"),
            edge: (p.num("edge") * 2.55).round() as i32,
            max_len: p.num("length").round().max(0.0) as usize,
            seed: p.num("seed") as u32,
            skip_clear: p.flag("skip_clear"),
        }
    }
}

/// Pixel Sort for the GPU (`gpu_fx`): the same settings and lines `run_sort` uses.
pub(crate) struct SortPlan {
    pub layout: more::LineLayout,
    /// by, descending, mode, low, high, invert, edge, max length, seed, skip transparent.
    pub words: [u32; 10],
}

pub(crate) fn sort_plan(p: &Params, w: usize, h: usize) -> SortPlan {
    let c = SortCfg::new(p);
    SortPlan {
        layout: more::line_layout(w, h, p.num("direction")),
        words: [
            c.by.min(6) as u32,
            u32::from(c.descending),
            c.mode.min(3) as u32,
            c.low as u32,
            c.high as u32,
            u32::from(c.invert),
            c.edge as u32,
            c.max_len.min(u32::MAX as usize) as u32,
            c.seed,
            u32::from(c.skip_clear),
        ],
    }
}

fn run_sort(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let cfg = SortCfg::new(p);
    more::run_along(&px, w, h, p.num("direction"), |line, i, o| sort_line(line, i, o, &cfg))
}

// ---- pixel gravity -------------------------------------------------------------------------------

struct Fall {
    mode: usize,
    colour: [u8; 3],
    tolerance: f32,
    threshold: i32,
    fill: u32,
    amount: f64,
    variation: f64,
    seed: u32,
}

impl Fall {
    fn new(p: &Params) -> Fall {
        let mode = p.index("empty");
        let colour = p.colour("colour");
        Fall {
            mode,
            colour,
            tolerance: (p.num("tolerance") / 100.0 * 441.67) as f32,
            threshold: (p.num("threshold") * 2.55).round() as i32,
            fill: if mode == 0 { 0 } else { pack_rgb(colour) },
            amount: p.num("amount") / 100.0,
            variation: p.num("variation") / 100.0,
            seed: p.num("seed") as u32,
        }
    }

    /// How much of its full fall every pixel of line `line` makes.
    fn share(&self, line: usize) -> f64 {
        let rand = unit(hash3(self.seed, line as u32, 7)) as f64;
        (self.amount * (1.0 - self.variation * rand)).clamp(0.0, 1.0)
    }

    fn is_empty(&self, p: u32) -> bool {
        let s = straight(p);
        if s[3] == 0 {
            return true;
        }
        match self.mode {
            0 => false,
            1 => {
                let d = ((s[0] as f32 - self.colour[0] as f32).powi(2)
                    + (s[1] as f32 - self.colour[1] as f32).powi(2)
                    + (s[2] as f32 - self.colour[2] as f32).powi(2))
                .sqrt();
                d <= self.tolerance
            }
            2 => luma8(s) >= self.threshold,
            _ => luma8(s) <= self.threshold,
        }
    }
}

/// One line of falling pixels. The solid pixels keep their order and settle at the end of the
/// line (or its start, `toward_start`); how far each goes is its full fall times `amount`. A
/// pixel further from the ground never falls less than one nearer to it, so none overlap.
fn fall_line(line: usize, inp: &[u32], out: &mut [u32], toward_start: bool, f: &Fall) {
    let n = inp.len();
    let k = f.share(line);
    out.fill(f.fill);
    let at = |v: usize| if toward_start { n - 1 - v } else { v };
    let solid: Vec<usize> = (0..n).filter(|&v| !f.is_empty(inp[at(v)])).collect();
    let m = solid.len();
    for (j, &v) in solid.iter().enumerate() {
        let rest = n - m + j; // where it would end up if it fell all the way
        let fall = (k * (rest - v) as f64).round() as usize;
        out[at(v + fall)] = inp[at(v)];
    }
}

/// What the GPU needs for Gravity (`gpu_fx`), from the same `Fall` the CPU uses.
pub(crate) struct GravityPlan {
    pub layout: more::LineLayout,
    /// Per line, `Fall::share`.
    pub shares: Vec<f64>,
    /// 0 = only transparent pixels are empty; 1 = near the colour; 2 = lighter; 3 = darker.
    pub mode: u32,
    pub colour: [u8; 3],
    /// Mode 1: the largest squared colour distance (a whole number) that still counts as
    /// near: `sqrt(d2) <= tolerance` in floats, as `is_empty` asks, for every d2 up to it.
    pub near: u32,
    pub threshold: i32,
    pub fill: u32,
}

pub(crate) fn gravity_plan(p: &Params, w: usize, h: usize) -> GravityPlan {
    let f = Fall::new(p);
    let layout = more::line_layout(w, h, p.num("direction"));
    let shares = (0..layout.lines.len()).map(|n| f.share(n)).collect();
    // (Squared distances are whole numbers up to 3 * 255^2; the float square root only grows.)
    let max = 3 * 255 * 255;
    let (mut lo, mut hi) = (0u32, max + 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if (mid as f32).sqrt() <= f.tolerance { lo = mid + 1 } else { hi = mid }
    }
    // (A tolerance is never negative, so a distance of 0 always counts: `lo` is at least 1.)
    let near = lo.saturating_sub(1);
    GravityPlan { layout, shares, mode: f.mode.min(3) as u32, colour: f.colour, near, threshold: f.threshold, fill: f.fill }
}

fn run_gravity(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let fall = Fall::new(p);
    // The pixels fall toward the end of every line, the lines running the way the wheel points.
    more::run_along(&px, w, h, p.num("direction"), |line, i, o| fall_line(line, i, o, false, &fall))
}

// ---- erosion -------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Step {
    /// The pixel and its four neighbours.
    Cross,
    /// The pixel and its left and right neighbours.
    Hor,
    /// The pixel and the ones above and below.
    Ver,
}

#[derive(Clone, Copy, PartialEq)]
enum Key {
    /// Each of the four channels on its own (shrinks or grows the opaque area).
    Channels,
    /// The whole pixel that is lightest / darkest (colours stay as they were).
    Brightness,
}

/// How light a pixel looks on white paper.
fn paper_light(p: u32) -> u32 {
    let [r, g, b, a] = p.to_ne_bytes();
    (54 * r as u32 + 183 * g as u32 + 18 * b as u32) / 255 + (255 - a as u32)
}

fn pick(c: &[u32; 5], take_min: bool, key: Key) -> u32 {
    match key {
        Key::Channels => {
            let mut o = c[0].to_ne_bytes();
            for &p in &c[1..] {
                let v = p.to_ne_bytes();
                for i in 0..4 {
                    o[i] = if take_min { o[i].min(v[i]) } else { o[i].max(v[i]) };
                }
            }
            u32::from_ne_bytes(o)
        }
        Key::Brightness => {
            let mut best = c[0];
            let mut best_key = paper_light(best);
            for &p in &c[1..] {
                let k = paper_light(p);
                if (take_min && k < best_key) || (!take_min && k > best_key) {
                    best = p;
                    best_key = k;
                }
            }
            best
        }
    }
}

/// One step of erosion (`take_min`) or dilation. With `rough`, each pixel keeps its old value
/// with that probability instead, which leaves the edge ragged.
fn morph_step(
    src: &[u32],
    w: usize,
    h: usize,
    step: Step,
    take_min: bool,
    key: Key,
    rough: f32,
    seed: u32,
    n: u32,
) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
        let (a, b, c) = (&src[ym * w..ym * w + w], &src[y * w..y * w + w], &src[yp * w..yp * w + w]);
        for (x, o) in row.iter_mut().enumerate() {
            let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let cand = match step {
                Step::Cross => [b[x], b[xm], b[xp], a[x], c[x]],
                Step::Hor => [b[x], b[xm], b[xp], b[x], b[x]],
                Step::Ver => [b[x], a[x], c[x], b[x], b[x]],
            };
            let mut v = pick(&cand, take_min, key);
            if rough > 0.0 && unit(hash3(x as u32, y as u32, seed ^ n.wrapping_mul(0x9E37_79B1))) < rough {
                v = b[x];
            }
            *o = v;
        }
    });
    out
}

const CROSS: &[Step] = &[Step::Cross];
const SQUARE: &[Step] = &[Step::Hor, Step::Ver];
const ACROSS: &[Step] = &[Step::Hor];
const DOWN: &[Step] = &[Step::Ver];

/// The steps that make the brush one pixel bigger, the `i`th time.
fn unit_steps(shape: usize, i: usize) -> &'static [Step] {
    match shape {
        // An octagon: a diamond step, then a square one, and so on (close to a disc).
        0 => if i % 2 == 0 { CROSS } else { SQUARE },
        1 => SQUARE,
        2 => CROSS,
        3 => ACROSS,
        _ => DOWN,
    }
}

/// Erosion's passes in order, for the GPU (`gpu_fx`): (step: 0 cross, 1 across, 2 down;
/// take the minimum; key: 0 channels, 1 brightness; the hash seed of its roughness), with the
/// roughness and the final strength. The same sequence `run_erosion` runs.
pub(crate) fn erosion_passes(p: &Params) -> (Vec<(u32, bool, u32, u32)>, f32, f32) {
    let object = p.index("object");
    let key = if object == 2 { 0 } else { 1 };
    let erode_takes_min = object != 1;
    let phases: Vec<bool> = match p.index("operation") {
        0 => vec![erode_takes_min],
        1 => vec![!erode_takes_min],
        2 => vec![erode_takes_min, !erode_takes_min],
        _ => vec![!erode_takes_min, erode_takes_min],
    };
    let radius = p.num("radius").round().max(1.0) as usize;
    let shape = p.index("shape");
    let seed = p.num("seed") as u32;
    let mut passes = Vec::new();
    let mut n = 0u32;
    for take_min in phases {
        for i in 0..radius {
            for &step in unit_steps(shape, i) {
                let code = match step {
                    Step::Cross => 0,
                    Step::Hor => 1,
                    Step::Ver => 2,
                };
                passes.push((code, take_min, key, seed ^ n.wrapping_mul(0x9E37_79B1)));
                n += 1;
            }
        }
    }
    (passes, (p.num("roughness") / 100.0) as f32, (p.num("strength") / 100.0) as f32)
}

fn run_erosion(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let object = p.index("object");
    let key = if object == 2 { Key::Channels } else { Key::Brightness };
    // Eroding light areas takes the darkest neighbour; eroding dark areas takes the lightest.
    let erode_takes_min = object != 1;
    let phases: Vec<bool> = match p.index("operation") {
        0 => vec![erode_takes_min],
        1 => vec![!erode_takes_min],
        2 => vec![erode_takes_min, !erode_takes_min],
        _ => vec![!erode_takes_min, erode_takes_min],
    };
    let radius = p.num("radius").round().max(1.0) as usize;
    let shape = p.index("shape");
    let rough = (p.num("roughness") / 100.0) as f32;
    let seed = p.num("seed") as u32;
    let mut cur = px.clone();
    let mut n = 0u32;
    for take_min in phases {
        for i in 0..radius {
            for &step in unit_steps(shape, i) {
                cur = morph_step(&cur, w, h, step, take_min, key, rough, seed, n);
                n += 1;
            }
        }
    }
    let strength = (p.num("strength") / 100.0) as f32;
    if strength < 1.0 {
        let orig = &px;
        par_chunks(&mut cur, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = lerp_pixel(orig[y * w + x], *o, strength);
            }
        });
    }
    cur
}

// ---- tests ---------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn opaque(r: u8, g: u8, b: u8) -> u32 {
        u32::from_ne_bytes([r, g, b, 255])
    }

    fn params(kind: EffectKind, set: &[(&'static str, Value)]) -> Params {
        let mut p = Params::defaults(kind.params());
        for &(k, v) in set {
            p.set(k, v);
        }
        p
    }

    #[test]
    fn every_when_names_a_real_choice() {
        for kind in EffectKind::ALL {
            for def in kind.params() {
                if let Some((key, _)) = def.when {
                    let other = kind.params().iter().find(|d| d.key == key).expect("the choice exists");
                    assert!(matches!(other.kind, Kind::Choice { .. }), "{} depends on a choice", def.key);
                }
            }
        }
    }

    #[test]
    fn blurring_flat_colour_changes_nothing() {
        let px = vec![opaque(200, 100, 50); 40 * 30];
        for technique in 0..4 {
            let p = params(
                EffectKind::Blur,
                &[("technique", Value::Index(technique)), ("radius", Value::Num(5.0)), ("angle", Value::Num(33.0))],
            );
            assert_eq!(EffectKind::Blur.run(&p, 40, 30, px.clone()), px, "technique {technique}");
        }
    }

    #[test]
    fn a_blur_spreads_a_dot_and_keeps_its_total() {
        let (w, h) = (31, 31);
        let mut px = vec![0u32; w * h];
        px[15 * w + 15] = opaque(255, 255, 255);
        let p = params(EffectKind::Blur, &[("technique", Value::Index(1)), ("radius", Value::Num(2.0))]);
        let out = EffectKind::Blur.run(&p, w, h, px);
        assert_eq!(out[15 * w + 15].to_ne_bytes()[3], (255.0f32 / 25.0).round() as u8);
        assert!(out[13 * w + 13].to_ne_bytes()[3] > 0 && out[12 * w + 12] == 0);
    }

    #[test]
    fn gaussian_boxes_are_odd_widths_near_the_deviation() {
        let r = gaussian_boxes(10.0);
        let var: f64 = r.iter().map(|&r| ((2 * r + 1) as f64).powi(2).mul_add(1.0, -1.0) / 12.0).sum();
        assert!((var.sqrt() - 10.0).abs() < 0.5, "got {}", var.sqrt());
    }

    #[test]
    fn black_and_white_dithering_only_makes_black_and_white() {
        let (w, h) = (32, 32);
        let px: Vec<u32> = (0..w * h).map(|i| { let v = (i % w * 255 / (w - 1)) as u8; opaque(v, v, v) }).collect();
        for method in 0..12 {
            let p = params(EffectKind::Dither, &[("method", Value::Index(method))]);
            let out = EffectKind::Dither.run(&p, w, h, px.clone());
            assert!(out.iter().all(|&v| v == opaque(0, 0, 0) || v == opaque(255, 255, 255)), "method {method}");
        }
    }

    #[test]
    fn dithering_leaves_transparent_pixels_transparent() {
        let px = vec![0u32; 16 * 16];
        let p = params(EffectKind::Dither, &[]);
        assert_eq!(EffectKind::Dither.run(&p, 16, 16, px.clone()), px);
    }

    #[test]
    fn sorting_a_whole_row_orders_it() {
        let px: Vec<u32> = [90u8, 10, 200, 50].iter().map(|&v| opaque(v, v, v)).collect();
        let p = params(EffectKind::PixelSort, &[("mode", Value::Index(0))]);
        let out = EffectKind::PixelSort.run(&p, 4, 1, px);
        let v: Vec<u8> = out.iter().map(|p| p.to_ne_bytes()[0]).collect();
        assert_eq!(v, vec![10, 50, 90, 200]);
    }

    #[test]
    fn gravity_piles_pixels_at_the_bottom_in_order() {
        let (w, h) = (1, 6);
        let mut px = vec![0u32; h];
        px[0] = opaque(1, 1, 1);
        px[2] = opaque(2, 2, 2);
        let p = params(EffectKind::Gravity, &[("direction", Value::Num(270.0))]);
        let out = EffectKind::Gravity.run(&p, w, h, px);
        assert_eq!(out, vec![0, 0, 0, 0, opaque(1, 1, 1), opaque(2, 2, 2)]);
        let p = params(EffectKind::Gravity, &[("direction", Value::Num(90.0))]);
        let mut px = vec![0u32; h];
        px[5] = opaque(9, 9, 9);
        assert_eq!(EffectKind::Gravity.run(&p, w, h, px)[0], opaque(9, 9, 9));
    }

    #[test]
    fn partial_gravity_never_overlaps_pixels() {
        let h = 40;
        let px: Vec<u32> = (0..h).map(|i| if i % 3 == 0 { opaque(i as u8 + 1, 0, 0) } else { 0 }).collect();
        let count = px.iter().filter(|&&v| v != 0).count();
        for amount in [10.0, 33.0, 50.0, 77.0, 100.0] {
            let p = params(EffectKind::Gravity, &[("amount", Value::Num(amount))]);
            let out = EffectKind::Gravity.run(&p, 1, h, px.clone());
            assert_eq!(out.iter().filter(|&&v| v != 0).count(), count, "amount {amount}");
        }
    }

    #[test]
    fn erosion_shrinks_an_opaque_block_and_dilation_grows_it() {
        let (w, h) = (11, 11);
        let mut px = vec![0u32; w * h];
        for y in 3..8 {
            for x in 3..8 {
                px[y * w + x] = opaque(255, 255, 255);
            }
        }
        let set = [("object", Value::Index(2)), ("shape", Value::Index(1)), ("radius", Value::Num(1.0))];
        let mut eroded = params(EffectKind::Erosion, &set);
        eroded.set("operation", Value::Index(0));
        let out = EffectKind::Erosion.run(&eroded, w, h, px.clone());
        assert_eq!(out.iter().filter(|&&v| v != 0).count(), 9);
        let mut grown = params(EffectKind::Erosion, &set);
        grown.set("operation", Value::Index(1));
        let out = EffectKind::Erosion.run(&grown, w, h, px);
        assert_eq!(out.iter().filter(|&&v| v != 0).count(), 49);
    }

    #[test]
    fn every_effect_runs_with_its_defaults() {
        let (w, h) = (23, 17);
        let px: Vec<u32> = (0..w * h)
            .map(|i| if i % 7 == 0 { 0 } else { opaque((i * 5 % 256) as u8, (i * 11 % 256) as u8, (i * 3 % 256) as u8) })
            .collect();
        for kind in EffectKind::ALL {
            let out = kind.run(&params(kind, &[]), w, h, px.clone());
            assert_eq!(out.len(), w * h, "{}", kind.name());
        }
    }

    #[test]
    fn any_angle_moves_every_pixel_exactly_once() {
        let (w, h) = (13, 9);
        let px: Vec<u32> = (0..w * h).map(|i| opaque((i % 250) as u8 + 1, (i / 250) as u8, 0)).collect();
        for angle in [0.0, 17.0, 45.0, 90.0, 123.0, 180.0, 270.0, 333.0] {
            let same = more::run_along(&px, w, h, angle, |_, i, o| o.copy_from_slice(i));
            assert_eq!(same, px, "angle {angle}");
            let mut flipped = more::run_along(&px, w, h, angle, |_, i, o| {
                for (d, s) in o.iter_mut().zip(i.iter().rev()) {
                    *d = *s;
                }
            });
            let mut sorted = px.clone();
            sorted.sort();
            flipped.sort();
            assert_eq!(sorted, flipped, "angle {angle}");
        }
    }
}


#[cfg(test)]
mod execution_description_tests {
    use super::*;

    #[test]
    fn execution_classes_are_conservative_and_cover_every_effect() {
        assert_eq!(EffectKind::Invert.execution_class(), EffectExecutionClass::Pointwise);
        assert_eq!(EffectKind::Blur.execution_class(), EffectExecutionClass::Global);
        assert_eq!(EffectKind::Palette.execution_class(), EffectExecutionClass::Global);
        assert_eq!(EffectKind::Dither.execution_class(), EffectExecutionClass::Sequential);
        assert_eq!(EffectKind::Gravity.execution_class(), EffectExecutionClass::Sequential);
        assert_eq!(EffectKind::ALL.len(), 24);
        for kind in EffectKind::ALL {
            let _ = kind.execution_class();
        }
    }

    #[test]
    fn cancelled_effect_does_not_return_a_partial_output() {
        let token = crate::compute::CancellationToken::new();
        token.cancel();
        let source = vec![0x0101_0101; 16 * 16];
        let result = EffectKind::Invert.run_cancellable(&Params::default(), 16, 16, source, &token);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), "cancelled");
    }
}
