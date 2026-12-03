//! Tools and their settings as plain data (the dock picks and edits them)
//!
//! Tools are plain data. The dock (dock.rs) only picks a `Tool` and edits its `Settings`;
//! nothing else in the app needs to change.

use crate::blend::{BlendMode, MixSpace};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Pen,
    Eraser,
    /// Smudge/blend colours already present on the active layer.
    Blend,
}

impl Tool {
    /// Slot for per-tool settings (`Settings`).
    pub fn index(self) -> usize {
        match self {
            Tool::Pen => 0,
            Tool::Eraser => 1,
            Tool::Blend => 2,
        }
    }

    /// The name the user sees.
    pub fn label(self) -> &'static str {
        match self {
            Tool::Pen => "Brush",
            Tool::Eraser => "Eraser",
            Tool::Blend => "Blend",
        }
    }
}

/// What the user can change about a tool (dock sliders, `[` `]`, Ctrl+scroll). Every tool has
/// its own copy, so the brush, eraser and blend tool remember their own size and opacity. A new
/// per-tool knob (hardness, flow, ...) is a new field here and one more row in the dock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Brush size multiplier: 1.0 is the tool's default width.
    pub scale: f64,
    /// 0..=1: how much of the ink (or of the erasing) one stroke applies.
    pub opacity: f64,
    /// Shape and pressure options (the brush editor in the dock); the defaults are the brush as
    /// it always was.
    pub brush: BrushOpts,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { scale: 1.0, opacity: 1.0, brush: BrushOpts::default() }
    }
}

/// The three tools' initial settings. Keep this in one place so reset buttons and the on-disk
/// preferences use exactly the same defaults as a fresh canvas.
pub fn default_settings() -> [Settings; 3] {
    let mut settings = [Settings::default(); 3];
    // The blend brush starts round and soft, while the pen and eraser keep their original square
    // tips. Resetting Blend should restore this finger-like default, not a hard square.
    let blend = &mut settings[Tool::Blend.index()];
    blend.brush.roundness = 1.0;
    blend.brush.hardness = 0.4;
    // A smear that keeps taking fresh paint from where it has just been and carries it a
    // little way (about a brush-width): it pushes colours into each other instead of dragging
    // one colour across everything. Linear-light mixing avoids the dull, dark mid-tones of
    // averaging sRGB channel values.
    blend.brush.length = 0.35;
    blend.brush.pickup = 0.85;
    blend.brush.mix_space = MixSpace::Light;
    // A smudge at full strength drags colour in a hard-edged tube; most of the time a firm but
    // not total push looks better.
    blend.opacity = 0.7;
    settings
}

/// Which way the brush's footprint points. Only matters for a footprint that is not a perfect
/// circle (a square or rounded-square brush). The three are mutually exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BrushDirection {
    /// Always upright, the way the brush always was.
    #[default]
    Fixed,
    /// Every stamp is turned a random way.
    Random,
    /// The footprint turns to face the way the stroke is moving.
    Follow,
}

/// What the Blend tool does with the colour under it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SmudgeKind {
    /// Drags the picture along, detail and all, like a finger through wet paint.
    #[default]
    Smear,
    /// Carries one colour that mixes with what it passes, like a palette knife: always smooth.
    Mix,
    /// Blurs what is under the brush.
    Soften,
}

impl SmudgeKind {
    pub const ALL: [SmudgeKind; 3] = [SmudgeKind::Smear, SmudgeKind::Mix, SmudgeKind::Soften];

    pub fn label(self) -> &'static str {
        match self {
            SmudgeKind::Smear => "Smear",
            SmudgeKind::Mix => "Mix",
            SmudgeKind::Soften => "Soften",
        }
    }

    pub fn tip(self) -> &'static str {
        match self {
            SmudgeKind::Smear => "Drags the picture along like a finger in wet paint, keeping its detail.",
            SmudgeKind::Mix => "Carries one colour that mixes with what it passes: always smooth.",
            SmudgeKind::Soften => "Blurs what is under the brush.",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            SmudgeKind::Smear => "smear",
            SmudgeKind::Mix => "mix",
            SmudgeKind::Soften => "soften",
        }
    }

    pub fn from_key(key: &str) -> Option<SmudgeKind> {
        SmudgeKind::ALL.iter().copied().find(|k| k.key() == key)
    }
}

/// Distance between two stamps as a fraction of the brush size: the default, the smallest and the
/// biggest the editor allows.
pub const DEFAULT_SPACING: f64 = 0.08;
pub const MIN_SPACING: f64 = 0.02;
pub const MAX_SPACING: f64 = 2.0;
/// A hard brush whose spacing is no wider than this is drawn as one continuous swept shape (it is
/// indistinguishable from stamps this close, and far faster); wider spacing needs real stamps.
pub const SWEPT_SPACING: f64 = 0.10;

/// What the brush editor changes. Every default is the original brush: a hard square whose size
/// follows the pen's pressure and whose opacity does not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushOpts {
    /// 0 = square (the original), 1 = round; in between, a rounded square.
    pub roundness: f64,
    /// 1 = hard edge (the original); lower = the edge fades out over more of the brush.
    pub hardness: f64,
    /// Antialias the outside contour. Turning this off makes coverage a pixel-centre test, so
    /// hard edges are binary instead of gaining partially covered boundary pixels.
    pub contour_smoothing: bool,
    /// Blend tool only: how strongly the bristles streak what the brush drags (0 = none).
    pub texture: f64,
    /// Does pressure change the size? (The original: yes.)
    pub size_pressure: bool,
    /// Smallest and largest size, as fractions of the tool's biggest size. `None`: the tool's own.
    pub size_range: Option<(f64, f64)>,
    /// Does pressure change the opacity? (The original: no.)
    pub opacity_pressure: bool,
    /// The opacity at the lightest and at the hardest touch, as fractions of the opacity setting.
    pub opacity_range: (f64, f64),
    /// Does the opacity set the pixels' opacity directly? Off (the original): paint mixes with
    /// what is under it, so strokes pile up. On: the brush's colour replaces what is under it at
    /// exactly the opacity (drawing again over it changes nothing), and the eraser leaves at
    /// most that much opacity behind (erasing again takes no more).
    pub direct: bool,
    /// Which way the footprint points (the original: always upright).
    pub direction: BrushDirection,
    /// How the ink combines with the layer (the original: it covers).
    pub mode: BlendMode,
    /// 1 = every stroke is even, however often it crosses itself (the original). Lower = each
    /// stamp is lighter and they build up where they overlap, like an airbrush.
    pub flow: f64,
    /// Distance between stamps, as a fraction of the brush size.
    pub spacing: f64,
    /// Blend tool: what it does.
    pub smudge: SmudgeKind,
    /// Blend tool: how far the carried paint travels through the brush before it slides out (0..=1).
    pub length: f64,
    /// Blend tool: how quickly the brush takes fresh colour from the canvas over one brush-width.
    /// This is deliberately separate from `length`: pickup controls colour exchange, while length
    /// controls how far the carried paint is dragged before it slides through the brush.
    pub pickup: f64,
    /// Blend tool: the colour space it mixes in.
    pub mix_space: MixSpace,
    /// Blend tool: how much of the current colour the brush loads into the paint it carries over
    /// one brush-width of travel (0 = only blends what is on the canvas; like Krita's "colour
    /// rate" or Clip Studio's "amount of paint").
    pub colour: f64,
}

impl Default for BrushOpts {
    fn default() -> Self {
        BrushOpts {
            roundness: 0.0,
            hardness: 1.0,
            contour_smoothing: false,
            texture: 0.0,
            size_pressure: true,
            size_range: None,
            opacity_pressure: false,
            opacity_range: (0.1, 1.0),
            direct: false,
            direction: BrushDirection::Fixed,
            mode: BlendMode::Normal,
            flow: 1.0,
            spacing: DEFAULT_SPACING,
            smudge: SmudgeKind::Smear,
            length: 0.5,
            pickup: 0.72,
            mix_space: MixSpace::Standard,
            colour: 0.0,
        }
    }
}

/// The least opacity the user can pick (a slider that can reach 0 only makes invisible strokes).
pub const MIN_OPACITY: f64 = 0.01;

/// Premultiplied RGBA pixel as stored in tiles (byte order R,G,B,A in memory,
/// whatever the CPU endianness, which is what GDK's R8G8B8A8_PREMULTIPLIED expects).
pub const fn pixel(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_ne_bytes([r, g, b, a])
}

/// What a brush writes: a premultiplied pixel at some strength. Fully strong (`alpha` 255)
/// replaces what is under it; weaker mixes with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ink {
    pub pixel: u32,
    pub alpha: u8,
    /// Set the opacity directly (see `BrushOpts::direct`) instead of mixing with what is there.
    pub set: bool,
}

impl Ink {
    pub const fn solid(pixel: u32) -> Self {
        Ink { pixel, alpha: 255, set: false }
    }

    pub fn is_solid(self) -> bool {
        self.alpha == 255
    }

    /// The pixel that painting this ink over `under` leaves. The eraser's ink is the blank
    /// pixel 0, so "weak eraser" fades what is under it towards paper by the same formula.
    #[inline]
    pub fn over(self, under: u32) -> u32 {
        if self.alpha == 255 {
            self.pixel
        } else if self.set {
            self.set_over(under)
        } else {
            mix(under, self.pixel, self.alpha as u32)
        }
    }

    /// Direct opacity: a colour replaces what is under it, at exactly this strength (painting
    /// over paint does not pile up); the eraser leaves at most `255 - alpha` of the opacity
    /// (erasing again with the same strength takes no more away).
    fn set_over(self, under: u32) -> u32 {
        if self.pixel != 0 {
            return mix(0, self.pixel, self.alpha as u32);
        }
        let cap = 255 - self.alpha as u32;
        let [r, g, b, a] = under.to_ne_bytes();
        if a as u32 <= cap {
            return under;
        }
        let scale = |c: u8| ((c as u32 * cap + a as u32 / 2) / a as u32) as u8;
        u32::from_ne_bytes([scale(r), scale(g), scale(b), cap as u8])
    }
}

impl From<u32> for Ink {
    fn from(pixel: u32) -> Ink {
        Ink::solid(pixel)
    }
}

/// `(d * (255 - a) + s * a) / 255`, rounded, on all four bytes of a pixel at once (two bytes
/// per 32-bit lane, so no byte can carry into its neighbour). Exhaustively checked in the tests.
#[inline]
fn mix(d: u32, s: u32, a: u32) -> u32 {
    const LANES: u32 = 0x00FF_00FF;
    const HALF: u32 = 0x0080_0080;
    #[inline]
    fn div255(x: u32) -> u32 {
        let t = x + HALF;
        ((t + ((t >> 8) & LANES)) >> 8) & LANES
    }
    let ia = 255 - a;
    let rb = div255((d & LANES) * ia + (s & LANES) * a);
    let ga = div255(((d >> 8) & LANES) * ia + ((s >> 8) & LANES) * a);
    rb | (ga << 8)
}

/// How a tool turns pressure into marks on the canvas.
#[derive(Clone, Copy)]
pub struct Style {
    pub min_width: f64,
    pub max_width: f64,
    /// Size used by the mouse, and shown by the cursor when no pressure is applied.
    pub default_width: f64,
    pub gamma: f64,
    /// Pen/eraser pixel value (opaque ink, or 0 = transparent for the eraser). Blend samples pixels
    /// from the active layer instead of using this field.
    pub pixel: u32,
    /// How strongly a stroke applies `pixel`: 255 = fully (the user's opacity setting).
    pub alpha: u8,
    /// 0 = square, 1 = round (see `BrushOpts`).
    pub roundness: f64,
    /// 1 = hard edge, lower = soft.
    pub hardness: f64,
    /// Whether the edge coverage is antialiased (see `BrushOpts::contour_smoothing`).
    pub contour_smoothing: bool,
    /// Bristle streaks of the Blend tool (0..=1); always 0 for the other tools.
    pub texture: f64,
    /// Does pressure change the size? If not, the size is `default_width`.
    pub size_pressure: bool,
    /// Pressure changes the opacity: the fraction of `alpha` at no pressure and at full pressure.
    pub opacity_pressure: Option<(f64, f64)>,
    /// Blend/smudge the existing pixels instead of laying down a fixed ink colour.
    pub blend: bool,
    /// Opacity sets the pixels' opacity directly instead of building up (see `BrushOpts`).
    pub direct: bool,
    /// Which way the footprint points (see `BrushDirection`).
    pub direction: BrushDirection,
    /// How the ink combines with the layer.
    pub paint_mode: BlendMode,
    /// Per-stamp strength / build-up (see `BrushOpts::flow`).
    pub flow: f64,
    /// Stamp distance as a fraction of the brush size.
    pub spacing: f64,
    /// What the Blend tool does.
    pub smudge: SmudgeKind,
    /// How far the Blend tool's carried paint travels through the brush.
    pub length: f64,
    /// How quickly the Blend tool picks up fresh canvas colour.
    pub pickup: f64,
    /// The Blend tool's mixing space.
    pub mix_space: MixSpace,
    /// How much of `pixel` the Blend tool loads into its carried paint (see `BrushOpts::colour`).
    pub colour: f64,
}

impl Tool {
    pub fn style(self) -> Style {
        match self {
            Tool::Pen => Style {
                min_width: 1.0,
                max_width: 20.0,
                default_width: 8.0,
                gamma: 1.4,
                pixel: pixel(18, 18, 20, 255),
                alpha: 255,
                roundness: 0.0,
                hardness: 1.0,
                contour_smoothing: true,
                texture: 0.0,
                size_pressure: true,
                opacity_pressure: None,
                blend: false,
                direct: false,
                direction: BrushDirection::Fixed,
                paint_mode: BlendMode::Normal,
                flow: 1.0,
                spacing: DEFAULT_SPACING,
                smudge: SmudgeKind::Smear,
                length: 0.5,
                pickup: 0.72,
                mix_space: MixSpace::Standard,
                colour: 0.0,
            },
            Tool::Eraser => Style {
                min_width: 6.0,
                max_width: 40.0,
                default_width: 16.0,
                gamma: 0.9,
                pixel: 0,
                alpha: 255,
                roundness: 0.0,
                hardness: 1.0,
                contour_smoothing: true,
                texture: 0.0,
                size_pressure: true,
                opacity_pressure: None,
                blend: false,
                direct: false,
                direction: BrushDirection::Fixed,
                paint_mode: BlendMode::Normal,
                flow: 1.0,
                spacing: DEFAULT_SPACING,
                smudge: SmudgeKind::Smear,
                length: 0.5,
                pickup: 0.72,
                mix_space: MixSpace::Standard,
                colour: 0.0,
            },
            Tool::Blend => Style {
                min_width: 4.0,
                max_width: 64.0,
                default_width: 24.0,
                gamma: 1.0,
                pixel: 0,
                alpha: 255,
                roundness: 1.0,
                hardness: 1.0,
                contour_smoothing: true,
                texture: 0.0,
                size_pressure: true,
                opacity_pressure: None,
                blend: true,
                direct: false,
                direction: BrushDirection::Fixed,
                paint_mode: BlendMode::Normal,
                flow: 1.0,
                spacing: DEFAULT_SPACING,
                smudge: SmudgeKind::Smear,
                length: 0.35,
                pickup: 0.85,
                mix_space: MixSpace::Light,
                colour: 0.0,
            },
        }
    }
}

impl Style {
    /// Same brush, every size multiplied by `k` (the user's brush size: Ctrl+scroll, [ and ]).
    pub fn scaled(self, k: f64) -> Style {
        Style {
            min_width: self.min_width * k,
            max_width: self.max_width * k,
            default_width: self.default_width * k,
            ..self
        }
    }

    /// Same brush at the user's opacity (0..=1).
    pub fn with_opacity(self, opacity: f64) -> Style {
        Style { alpha: (opacity.clamp(0.0, 1.0) * 255.0).round() as u8, ..self }
    }

    /// The same brush in another colour (only the pen is ever given one; the eraser stays blank).
    pub fn with_color(self, (r, g, b): (u8, u8, u8)) -> Style {
        Style { pixel: pixel(r, g, b, 255), ..self }
    }

    /// The same brush with the editor's options applied (after `scaled`: the size range is a
    /// fraction of the biggest size the brush has now).
    pub fn with_brush(self, o: &BrushOpts) -> Style {
        let mut s = Style {
            roundness: o.roundness.clamp(0.0, 1.0),
            hardness: o.hardness.clamp(0.0, 1.0),
            contour_smoothing: o.contour_smoothing,
            texture: o.texture.clamp(0.0, 1.0),
            size_pressure: o.size_pressure,
            opacity_pressure: o.opacity_pressure.then_some((o.opacity_range.0.clamp(0.0, 1.0), o.opacity_range.1.clamp(0.0, 1.0))),
            direct: o.direct,
            direction: o.direction,
            paint_mode: o.mode,
            flow: o.flow.clamp(0.01, 1.0),
            spacing: o.spacing.clamp(MIN_SPACING, MAX_SPACING),
            smudge: o.smudge,
            length: o.length.clamp(0.0, 1.0),
            pickup: o.pickup.clamp(0.0, 1.0),
            mix_space: o.mix_space,
            colour: o.colour.clamp(0.0, 1.0),
            ..self
        };
        if !s.blend {
            s.texture = 0.0; // only the Blend tool has a texture (its bristles)
        }
        if let Some((lo, hi)) = o.size_range {
            let big = self.max_width;
            s.min_width = big * lo.clamp(0.0, 1.0);
            s.max_width = big * hi.clamp(0.0, 1.0).max(lo.clamp(0.0, 1.0));
        }
        s
    }

    /// Is this the original brush (a hard square at a fixed opacity)? The CPU fallback can draw
    /// it with the fast exact square engine; when available, large instances use GPU dabs first.
    pub fn is_plain_square(&self) -> bool {
        !self.blend && self.roundness <= 0.0 && self.hardness >= 1.0 && self.texture <= 0.0 && self.opacity_pressure.is_none() && !self.turns() && self.swept()
    }

    /// Can the brush be drawn as one continuous swept shape? Only if it simply covers (normal
    /// mode), has no per-stamp build-up and its stamps are close enough to merge anyway. Anything
    /// else needs real stamps, and so the dab engine.
    pub fn swept(&self) -> bool {
        self.paint_mode == BlendMode::Normal && self.flow >= 1.0 && self.spacing <= SWEPT_SPACING
    }

    /// Does this brush erase (its ink is blank)?
    pub fn erases(&self) -> bool {
        !self.blend && self.pixel.to_ne_bytes()[3] == 0
    }

    /// Does the footprint get turned (random or along the stroke)? A perfect circle looks the
    /// same whichever way it points, so it never needs to. The blend tool carries a bitmap
    /// instead of stamping a footprint and ignores the direction.
    pub fn turns(&self) -> bool {
        !self.blend && self.direction != BrushDirection::Fixed && self.roundness < 1.0
    }

    /// A hard-edged round (or rounded-square) brush at a fixed opacity per stroke? Small instances
    /// can use the swept polygon engine (`raster::RoundBrush`); large ones may use GPU dabs first.
    /// Soft edges and pressure-driven opacity need the dab engine instead.
    pub fn is_hard_round(&self) -> bool {
        !self.blend && self.roundness > 0.0 && self.hardness >= 1.0 && self.texture <= 0.0 && self.opacity_pressure.is_none() && !self.turns() && self.swept()
    }

    /// The fraction of the opacity setting a touch of this pressure applies.
    pub fn opacity_factor(&self, pressure: f64) -> f64 {
        match self.opacity_pressure {
            Some((lo, hi)) => lo + (hi - lo) * pressure.clamp(0.0, 1.0),
            None => 1.0,
        }
    }

    /// What this brush paints.
    pub fn ink(&self) -> Ink {
        Ink { pixel: self.pixel, alpha: self.alpha, set: self.direct }
    }

    pub fn width(&self, pressure: f64) -> f64 {
        if !self.size_pressure {
            return self.default_width;
        }
        self.min_width + (self.max_width - self.min_width) * pressure.clamp(0.0, 1.0).powf(self.gamma)
    }

    /// The pressure that produces `default_width` (so mouse strokes match the idle cursor).
    pub fn default_pressure(&self) -> f64 {
        if self.max_width - self.min_width < 1e-9 {
            return 1.0; // the size does not depend on pressure
        }
        ((self.default_width - self.min_width) / (self.max_width - self.min_width))
            .clamp(0.0, 1.0)
            .powf(1.0 / self.gamma)
    }
}

/// Below this roundness the square's separable profile is blended towards the rounded
/// superellipse's Euclidean-distance profile. This keeps the square's corners soft without
/// introducing the diagonal creases that a radial fade over a max-norm produces.
const SQUARE_FALLOFF_BLEND: f64 = 0.5;

/// Approximate the Euclidean distance from an interior point to a superellipse boundary.
/// The first-order signed-distance estimate `(1 - d) / |grad(d)|` is exact for circles and
/// very accurate near the outline for intermediate superellipses. Unlike `1 - d` alone, it
/// measures feather width in screen-space pixels rather than in the shape's non-Euclidean norm.
#[inline]
fn superellipse_edge_distance(au: f64, av: f64, roundness: f64, d: f64) -> f64 {
    if d <= 1e-12 {
        return 1.0;
    }
    let p = 2.0 / roundness.clamp(1e-6, 1.0);
    // Divide by d before exponentiating; both ratios are in [0, 1], even for very square tips.
    let q = 2.0 * p - 2.0;
    let grad = ((au / d).powf(q) + (av / d).powf(q)).sqrt();
    if grad <= 1e-12 { 1.0 } else { ((1.0 - d) / grad).clamp(0.0, 1.0) }
}

/// How much of a dab covers the point (u, v) of its footprint, where -1..=1 spans the footprint
/// both ways. Roundness 0 is a square, 1 a circle, and intermediate values are superellipses.
/// Hardness 1 is a hard edge; lower values fade over a constant *screen-space distance* from the
/// outline. The square blends from a separable per-axis fade to the superellipse distance field;
/// this avoids the star-shaped diagonal ridges that appear when a square-ish brush is feathered
/// using only its implicit superellipse radius.
pub fn dab_coverage(u: f64, v: f64, roundness: f64, hardness: f64) -> f64 {
    let (au, av) = (u.abs(), v.abs());
    let roundness = roundness.clamp(0.0, 1.0);

    // Implicit radius of the actual footprint. Use a scaled evaluation to avoid underflow for
    // roundness values close to zero (large superellipse exponents).
    let d = if roundness <= 0.0 {
        au.max(av)
    } else if roundness >= 1.0 {
        au.hypot(av)
    } else {
        let p = 2.0 / roundness;
        let m = au.max(av);
        if m <= 1e-12 {
            0.0
        } else {
            m * ((au / m).powf(p) + (av / m).powf(p)).powf(1.0 / p)
        }
    };

    if d > 1.0 {
        return 0.0;
    }
    if hardness >= 1.0 {
        return 1.0;
    }

    // Width of the feather in half-brush units (1 = it starts at the centre).
    let w = 1.0 - hardness.clamp(0.0, 0.999);
    let distance = if roundness <= 0.0 {
        1.0
    } else {
        superellipse_edge_distance(au, av, roundness, d)
    };
    let rounded = soft_edge(distance / w);

    if roundness >= SQUARE_FALLOFF_BLEND {
        return rounded;
    }

    let separable = soft_edge((1.0 - au) / w) * soft_edge((1.0 - av) / w);
    if roundness <= 0.0 {
        return separable;
    }
    let t = (roundness / SQUARE_FALLOFF_BLEND).clamp(0.0, 1.0);
    let blend = t * t * (3.0 - 2.0 * t);
    separable + (rounded - separable) * blend
}

/// The soft brush's profile: 0 at the edge (`t` = 0) rising to 1 (`t` >= 1). A quintic
/// "smootherstep", whose slope *and* curvature vanish at both ends, so the edge melts into the
/// background and the core has no visible rim (smoothstep's kink at the edge reads as a halo).
#[inline]
pub fn soft_edge(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// The brush is a whole-pixel square; strokes and cursor both use this.
pub fn brush_px(width: f64) -> i32 {
    (width.round() as i32).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct opacity: paint replaces what is under it at exactly its strength (so a second
    /// coat changes nothing), and the eraser never leaves less opacity than `255 - alpha`.
    #[test]
    fn direct_opacity_sets_instead_of_piling_up() {
        let ink = pixel(20, 40, 60, 255);
        let pen = Ink { pixel: ink, alpha: 128, set: true };
        let once = pen.over(0);
        assert_eq!(pen.over(once), once);
        assert_eq!(pen.over(ink), once, "over solid paint it sets, it does not mix");
        assert_eq!(once.to_ne_bytes()[3], 128);
        let eraser = Ink { pixel: 0, alpha: 128, set: true };
        let erased = eraser.over(ink);
        assert_eq!(erased.to_ne_bytes()[3], 127);
        assert_eq!(eraser.over(erased), erased);
        // The cap is 255 - 128 = 127: a pixel at opacity 100 is already fainter, so it is untouched.
        let faint = Ink { pixel: ink, alpha: 100, set: true }.over(0);
        assert_eq!(faint.to_ne_bytes()[3], 100);
        assert_eq!(eraser.over(faint), faint, "already fainter than the cap: untouched");
        let [r, g, b, a] = erased.to_ne_bytes();
        assert!(r <= a && g <= a && b <= a, "still a valid premultiplied pixel");
    }

    /// The packed blend equals the plain per-byte formula, for every byte value, every opacity,
    /// and with different values in all four bytes (so a byte leaking into its neighbour fails).
    #[test]
    fn mix_matches_the_plain_formula_everywhere() {
        let exact = |d: u32, s: u32, a: u32| (d * (255 - a) + s * a + 127) / 255;
        for a in 0..=255u32 {
            for d in 0..=255u32 {
                for s in 0..=255u32 {
                    let dd = u32::from_ne_bytes([d as u8, s as u8, d as u8, s as u8]);
                    let ss = u32::from_ne_bytes([s as u8, d as u8, s as u8, d as u8]);
                    let got = mix(dd, ss, a).to_ne_bytes();
                    let want = [exact(d, s, a), exact(s, d, a), exact(d, s, a), exact(s, d, a)];
                    assert_eq!(got.map(u32::from), want, "d={d} s={s} a={a}");
                }
            }
        }
    }

    #[test]
    fn ink_strength_extremes() {
        let ink = pixel(18, 18, 20, 255);
        let under = pixel(200, 100, 50, 255);
        assert_eq!(Ink::solid(ink).over(under), ink);
        assert_eq!(Ink { pixel: ink, alpha: 0, set: false }.over(under), under);
        // Half-strength ink over blank paper is half-covered paper (premultiplied).
        let half = Ink { pixel: ink, alpha: 128, set: false }.over(0).to_ne_bytes();
        assert_eq!(half[3], 128);
        // Half-strength eraser over solid ink halves its coverage.
        let eased = Ink { pixel: 0, alpha: 128, set: false }.over(ink).to_ne_bytes();
        assert_eq!(eased[3], 127);
    }

    #[test]
    fn colour_changes_the_pen_ink_only() {
        let st = Tool::Pen.style().with_color((10, 20, 30));
        assert_eq!(st.pixel, pixel(10, 20, 30, 255));
        assert_eq!(st.alpha, 255);
        assert_eq!(Tool::Eraser.style().pixel, 0);
    }

    #[test]
    fn opacity_setting_maps_to_alpha() {
        let st = Tool::Pen.style();
        assert_eq!(st.with_opacity(1.0).alpha, 255);
        assert_eq!(st.with_opacity(0.5).alpha, 128);
        assert_eq!(st.with_opacity(MIN_OPACITY).alpha, 3);
        assert_eq!(st.with_opacity(7.0).alpha, 255); // out of range is clamped
        assert_eq!(st.with_opacity(0.5).scaled(2.0).alpha, 128); // scaling keeps it
    }

    #[test]
    fn default_options_leave_the_brush_as_it_was() {
        for tool in [Tool::Pen, Tool::Eraser] {
            let (a, b) = (tool.style(), tool.style().with_brush(&BrushOpts::default()));
            assert!(b.is_plain_square());
            assert_eq!(
                (a.min_width, a.max_width, a.default_width, a.gamma, a.pixel, a.alpha),
                (b.min_width, b.max_width, b.default_width, b.gamma, b.pixel, b.alpha)
            );
            for p in [0.0, 0.3, 0.7, 1.0] {
                assert_eq!(a.width(p), b.width(p));
            }
        }
    }

    #[test]
    fn blend_mode_survives_style_configuration() {
        let style = Tool::Blend.style();
        let configured = style
            .scaled(1.5)
            .with_opacity(0.6)
            .with_brush(&BrushOpts { roundness: 1.0, hardness: 0.7, ..BrushOpts::default() });
        assert!(style.blend && configured.blend);
        assert_eq!(configured.alpha, 153);
        assert_eq!(configured.roundness, 1.0);
        assert!(!configured.is_plain_square() && !configured.is_hard_round());
    }

    #[test]
    fn only_the_blend_tool_keeps_a_texture() {
        let options = BrushOpts { texture: 0.65, ..BrushOpts::default() };
        let square = Tool::Pen.style().with_brush(&options);
        let round = Tool::Pen.style().with_brush(&BrushOpts { roundness: 1.0, ..options });
        assert_eq!(square.texture, 0.0, "the brush has no paper grain");
        assert!(square.is_plain_square());
        assert!(round.is_hard_round());
        let blend = Tool::Blend.style().with_brush(&options);
        assert!((blend.texture - 0.65).abs() < 1e-12, "the Blend tool keeps its bristles");
    }

    #[test]
    fn pressure_options() {
        let fixed = Tool::Pen.style().with_brush(&BrushOpts { size_pressure: false, ..BrushOpts::default() });
        assert_eq!(fixed.width(0.0), fixed.default_width);
        assert_eq!(fixed.width(1.0), fixed.default_width);
        let ranged = Tool::Pen.style().with_brush(&BrushOpts { size_range: Some((0.25, 0.5)), ..BrushOpts::default() });
        assert_eq!((ranged.width(0.0), ranged.width(1.0)), (5.0, 10.0));
        let op = Tool::Pen.style().with_brush(&BrushOpts { opacity_pressure: true, opacity_range: (0.2, 0.8), ..BrushOpts::default() });
        assert!(!op.is_plain_square());
        assert!((op.opacity_factor(0.0) - 0.2).abs() < 1e-9 && (op.opacity_factor(1.0) - 0.8).abs() < 1e-9);
        assert_eq!(Tool::Pen.style().opacity_factor(0.3), 1.0);
    }

    #[test]
    fn direction_only_matters_for_footprints_that_are_not_circles() {
        let turned = |roundness: f64, direction: BrushDirection| {
            Tool::Pen.style().with_brush(&BrushOpts { roundness, direction, ..BrushOpts::default() })
        };
        // upright (the default): the fast engines still draw it
        assert!(turned(0.0, BrushDirection::Fixed).is_plain_square());
        assert!(turned(1.0, BrushDirection::Fixed).is_hard_round());
        // a square or rounded square that turns needs the dab engine
        for d in [BrushDirection::Random, BrushDirection::Follow] {
            assert!(turned(0.0, d).turns() && !turned(0.0, d).is_plain_square());
            assert!(turned(0.5, d).turns() && !turned(0.5, d).is_hard_round());
            // a circle looks the same either way: no reason to leave the fast engine
            assert!(!turned(1.0, d).turns() && turned(1.0, d).is_hard_round());
        }
        // the blend tool ignores it
        assert!(!Tool::Blend.style().with_brush(&BrushOpts { roundness: 0.0, direction: BrushDirection::Random, ..BrushOpts::default() }).turns());
    }

    #[test]
    fn dab_shapes() {
        // the square holds its corners, the circle does not
        assert_eq!(dab_coverage(0.9, 0.9, 0.0, 1.0), 1.0);
        assert_eq!(dab_coverage(0.9, 0.9, 1.0, 1.0), 0.0);
        assert_eq!(dab_coverage(0.0, 0.0, 1.0, 1.0), 1.0);
        assert_eq!(dab_coverage(1.1, 0.0, 0.5, 1.0), 0.0);
        // a rounded square is in between
        assert_eq!(dab_coverage(0.8, 0.8, 0.5, 1.0), 1.0);
        assert_eq!(dab_coverage(0.95, 0.95, 0.5, 1.0), 0.0);
        // soft: full in the middle, fading to nothing at the edge
        let fade: Vec<f64> = [0.0, 0.25, 0.5, 0.75, 0.99].iter().map(|&u| dab_coverage(u, 0.0, 1.0, 0.0)).collect();
        assert_eq!(fade[0], 1.0);
        assert!(fade.windows(2).all(|w| w[0] > w[1]) && fade[4] < 0.01, "{fade:?}");
        // a harder brush stays full for longer
        assert_eq!(dab_coverage(0.5, 0.0, 1.0, 0.6), 1.0);
        assert!(dab_coverage(0.8, 0.0, 1.0, 0.6) < 1.0);
    }

    #[test]
    fn a_soft_square_is_a_square_not_a_star() {
        // Fully soft square: full in the middle, a smooth fade, symmetric in both axes.
        assert_eq!(dab_coverage(0.0, 0.0, 0.0, 0.0), 1.0);
        assert!((dab_coverage(0.3, 0.7, 0.0, 0.0) - dab_coverage(0.7, 0.3, 0.0, 0.0)).abs() < 1e-12);
        // The fade is the product of the two per-axis fades (this is what removes the diagonal
        // creases of a fade by `max(|u|, |v|)`).
        let f = |t: f64| soft_edge(1.0 - t);
        for &(u, v) in &[(0.2, 0.2), (0.5, 0.5), (0.6, 0.3), (0.8, 0.8)] {
            let got = dab_coverage(u, v, 0.0, 0.0);
            assert!((got - f(u) * f(v)).abs() < 1e-12, "({u}, {v}): {got}");
        }
        // No crease: crossing the diagonal, the coverage has no kink (second difference small
        // compared to the slope), where the old pyramid flipped its gradient direction.
        let (a, h) = (0.5, 0.01);
        let s = |du: f64| dab_coverage(a + du, a - du, 0.0, 0.0);
        let kink = (s(h) - 2.0 * s(0.0) + s(-h)).abs();
        assert!(kink < 0.01, "{kink}");
        // Corners stay inside the square outline, and coverage is zero just outside it.
        assert!(dab_coverage(0.95, 0.95, 0.0, 0.0) < dab_coverage(0.95, 0.0, 0.0, 0.0));
        assert_eq!(dab_coverage(1.01, 0.0, 0.0, 0.0), 0.0);
        // A nearly hard soft square still has the hard square's corners.
        assert!(dab_coverage(0.9, 0.9, 0.0, 0.95) > 0.9);
        // Every roundness is continuous: no jump between the separable and the radial fade.
        let mut prev = dab_coverage(0.6, 0.6, 0.0, 0.3);
        for i in 1..=100 {
            let r = i as f64 / 100.0;
            let c = dab_coverage(0.6, 0.6, r, 0.3);
            assert!((c - prev).abs() < 0.1, "roundness {r}: {prev} -> {c}");
            prev = c;
        }
    }

    #[test]
    fn rounded_square_soft_falloff_has_no_diagonal_star_ridges() {
        for roundness in [0.1, 0.2, 0.35, 0.49, 0.5, 0.65, 0.8, 0.95] {
            for hardness in [0.0, 0.25, 0.6] {
                let (a, h) = (0.58, 0.005);
                let along_diagonal = |offset: f64| {
                    dab_coverage(a + offset, a - offset, roundness, hardness)
                };
                let centre = along_diagonal(0.0);
                let kink = (along_diagonal(h) - 2.0 * centre + along_diagonal(-h)).abs();
                assert!(kink < 0.025, "roundness {roundness}, hardness {hardness}: {kink}");
            }
        }
    }

    #[test]
    fn blend_pickup_is_clamped_and_separate_from_length() {
        let options = BrushOpts { length: 0.95, pickup: 1.5, ..BrushOpts::default() };
        let style = Tool::Blend.style().with_brush(&options);
        assert_eq!(style.length, 0.95);
        assert_eq!(style.pickup, 1.0);
        let options = BrushOpts { length: 0.05, pickup: -1.0, ..BrushOpts::default() };
        let style = Tool::Blend.style().with_brush(&options);
        assert_eq!(style.length, 0.05);
        assert_eq!(style.pickup, 0.0);
    }

    #[test]
    fn blend_modes_flow_and_wide_spacing_need_the_dab_engine() {
        let round = BrushOpts { roundness: 1.0, ..BrushOpts::default() };
        assert!(Tool::Pen.style().with_brush(&round).is_hard_round(), "the default stays on the fast engine");
        let slow = [
            BrushOpts { mode: BlendMode::Multiply, ..round },
            BrushOpts { flow: 0.5, ..round },
            BrushOpts { spacing: 0.5, ..round },
        ];
        for opts in slow {
            let st = Tool::Pen.style().with_brush(&opts);
            assert!(!st.swept() && !st.is_hard_round() && !st.is_plain_square(), "{opts:?}");
        }
        let square = BrushOpts { mode: BlendMode::Screen, ..BrushOpts::default() };
        assert!(!Tool::Pen.style().with_brush(&square).is_plain_square());
        // Tight spacing is still "continuous".
        assert!(Tool::Pen.style().with_brush(&BrushOpts { spacing: SWEPT_SPACING, ..round }).is_hard_round());
    }

    #[test]
    fn only_the_eraser_erases() {
        assert!(Tool::Eraser.style().erases());
        assert!(!Tool::Pen.style().erases());
        assert!(!Tool::Blend.style().erases());
    }

    #[test]
    fn out_of_range_options_are_clamped_into_the_style() {
        let st = Tool::Pen.style().with_brush(&BrushOpts { flow: 7.0, spacing: 0.0, length: -3.0, ..BrushOpts::default() });
        assert_eq!((st.flow, st.spacing, st.length), (1.0, MIN_SPACING, 0.0));
    }

    #[test]
    fn the_blend_tool_defaults_to_a_firm_but_not_total_push() {
        let d = default_settings()[Tool::Blend.index()];
        assert_eq!(d.opacity, 0.7);
        assert_eq!(d.brush.smudge, SmudgeKind::Smear);
        assert_eq!(default_settings()[Tool::Pen.index()].opacity, 1.0);
    }
}
