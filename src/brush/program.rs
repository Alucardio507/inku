//! A brush compiled for a stroke: the tool, its preset, size, opacity and colour folded into one
//! flat, `Copy` value the engines read (`BrushProgram`). Built by the canvas as
//! `tool.style().scaled(k).with_opacity(o).with_preset(&p).with_color(c)`; the per-sample values
//! (size, opacity, the Blend tool's rates) come from the preset's dynamics through a `Sample`.

use super::dynamics::{Dynamics, Sample};
use super::mix::MixSpace;
use super::preset::{BrushDirection, BrushPreset, Grain, SmudgeKind, DEFAULT_SPACING, SWEPT_SPACING};
use super::texture::TipShape;
use crate::blend::{AlphaLock, BlendMode};
use crate::tool::{pixel, Ink, Tool};

/// The opacity range of an opacity binding without one of its own.
const OPACITY_RANGE: (f64, f64) = (0.1, 1.0);

/// A brush ready to draw (see the module notes).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BrushProgram {
    pub min_width: f64,
    pub max_width: f64,
    /// Size used by the mouse, and shown by the cursor when no pressure is applied.
    pub default_width: f64,
    /// The tool's own pressure response for the size (`Curve::Default`).
    pub gamma: f64,
    /// Pen/eraser pixel value (opaque ink, or 0 = transparent for the eraser). Blend samples pixels
    /// from the active layer instead of using this field.
    pub pixel: u32,
    /// How strongly a stroke applies `pixel`: 255 = fully (the user's opacity setting).
    pub alpha: u8,
    /// 0 = square, 1 = round (see `preset::Tip`).
    pub roundness: f64,
    /// 1 = hard edge, lower = soft.
    pub hardness: f64,
    /// Whether the edge coverage is antialiased (see `preset::Tip::contour_smoothing`).
    pub contour_smoothing: bool,
    /// The footprint: the shape above, or an image (see `preset::Tip`).
    pub shape: TipShape,
    /// Height to width of the footprint (1 = not flattened).
    pub aspect: f64,
    /// Paper grain showing through the stroke.
    pub grain: Grain,
    /// What follows the pen: size, opacity, the Blend tool's rates.
    pub dynamics: Dynamics,
    /// How the stroke follows the pen.
    pub path: super::path::StrokeOpts,
    /// Drawn by the wet engine (`wet`): the Blend tool, and the pen with wet ink.
    pub blend: bool,
    /// Opacity sets the pixels' opacity directly instead of building up (see `preset::InkOpts`).
    pub direct: bool,
    /// Which way the footprint points (see `BrushDirection`).
    pub direction: BrushDirection,
    /// How the ink combines with the layer.
    pub paint_mode: BlendMode,
    /// Where the ink may land (see `AlphaLock`); the ink engine only, not the wet one.
    pub alpha_lock: AlphaLock,
    /// Per-stamp strength / build-up (see `preset::InkOpts::flow`).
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
    /// How much of `pixel` the Blend tool loads into its carried paint (see `preset::Wet`).
    pub colour: f64,
    /// The wet engine: how loaded the brush starts, and brush-widths until it runs out (see
    /// `preset::Wet`).
    pub charge: f64,
    /// The touch-down dab, in brush-widths (see `preset::Wet::tap`).
    pub tap: f64,
    pub run_out: f64,
    /// Soften's blur (sigma in brush sizes) and whether it is directional (see `preset::Wet`).
    pub blur: f64,
    pub motion_blur: bool,
    /// Where the wet engine picks paint up from (see `preset::PickFrom`).
    pub pick_from: super::preset::PickFrom,
}

impl Tool {
    /// The tool's own brush at its default size, before the user's settings.
    pub fn style(self) -> BrushProgram {
        // Every tool is the pen with a few differences.
        let pen = BrushProgram {
            min_width: 1.0,
            max_width: 20.0,
            default_width: 8.0,
            gamma: 1.4,
            pixel: pixel(18, 18, 20, 255),
            alpha: 255,
            roundness: 0.0,
            hardness: 1.0,
            contour_smoothing: true,
            shape: TipShape::Shape,
            aspect: 1.0,
            grain: Grain::default(),
            dynamics: Dynamics::default(),
            path: super::path::StrokeOpts::default(),
            blend: false,
            direct: false,
            direction: BrushDirection::Fixed,
            paint_mode: BlendMode::Normal,
            alpha_lock: AlphaLock::Off,
            flow: 1.0,
            spacing: DEFAULT_SPACING,
            smudge: SmudgeKind::Smear,
            length: 0.5,
            pickup: 0.72,
            mix_space: MixSpace::Standard,
            colour: 0.0,
            charge: 0.0,
            tap: 0.5,
            run_out: 0.0,
            blur: 0.05,
            motion_blur: false,
            pick_from: super::preset::PickFrom::Layer,
        };
        match self {
            Tool::Pen => pen,
            Tool::Eraser => BrushProgram { min_width: 6.0, max_width: 40.0, default_width: 16.0, gamma: 0.9, pixel: 0, ..pen },
            Tool::Blend => BrushProgram {
                min_width: 4.0,
                max_width: 64.0,
                default_width: 24.0,
                gamma: 1.0,
                pixel: 0,
                roundness: 1.0,
                blend: true,
                length: 0.35,
                pickup: 0.85,
                mix_space: MixSpace::Light,
                ..pen
            },
        }
    }
}

impl BrushProgram {
    /// Same brush, every size multiplied by `k` (the user's brush size: Ctrl+scroll, [ and ]).
    pub fn scaled(self, k: f64) -> BrushProgram {
        BrushProgram { min_width: self.min_width * k, max_width: self.max_width * k, default_width: self.default_width * k, ..self }
    }

    /// Same brush at the user's opacity (0..=1).
    pub fn with_opacity(self, opacity: f64) -> BrushProgram {
        BrushProgram { alpha: (opacity.clamp(0.0, 1.0) * 255.0).round() as u8, ..self }
    }

    /// The same brush in another colour (only the pen is ever given one; the eraser stays blank).
    pub fn with_color(self, (r, g, b): (u8, u8, u8)) -> BrushProgram {
        BrushProgram { pixel: pixel(r, g, b, 255), ..self }
    }

    /// The same brush with a preset applied (after `scaled`: the size range is a fraction of the
    /// biggest size the brush has now).
    pub fn with_preset(self, p: &BrushPreset) -> BrushProgram {
        let p = p.sanitized();
        let mut s = BrushProgram {
            roundness: p.tip.roundness,
            hardness: p.tip.hardness,
            contour_smoothing: p.tip.contour_smoothing,
            shape: p.tip.shape,
            aspect: p.tip.aspect,
            grain: p.tip.grain,
            direction: p.tip.direction,
            spacing: p.tip.spacing,
            dynamics: p.dynamics,
            path: p.stroke,
            direct: p.ink.direct,
            paint_mode: p.ink.mode,
            alpha_lock: p.ink.alpha_lock,
            flow: p.ink.flow,
            smudge: p.wet.kind,
            length: p.wet.length,
            pickup: p.wet.pickup,
            mix_space: p.wet.mix_space,
            colour: p.wet.colour,
            charge: p.wet.charge,
            tap: p.wet.tap,
            run_out: p.wet.run_out,
            blur: p.wet.blur,
            motion_blur: p.wet.motion_blur,
            pick_from: p.wet.pick_from,
            ..self
        };
        if p.ink.wet {
            // Wet ink: the pen and eraser are drawn by the wet engine, as the Blend tool is (the
            // eraser's paint is the blank pixel, so it thins what it smears towards paper).
            s.blend = true;
        }
        if let Some((lo, hi)) = p.dynamics.size.range {
            let big = self.max_width;
            s.min_width = big * lo;
            s.max_width = big * hi.max(lo);
        }
        s
    }

    /// Is this the original brush (a hard square at a fixed opacity)? The CPU fallback can draw
    /// it with the fast exact square engine; when available, large instances use GPU dabs first.
    pub fn is_plain_square(&self) -> bool {
        !self.blend && self.roundness <= 0.0 && self.hardness >= 1.0 && !self.dynamics.opacity.enabled && !self.turns() && self.swept()
    }

    /// Can the brush be drawn as one continuous swept shape? Only if it simply covers (normal
    /// mode), has no per-stamp build-up and its stamps are close enough to merge anyway. Anything
    /// else needs real stamps, and so the dab engine.
    pub fn swept(&self) -> bool {
        self.paint_mode == BlendMode::Normal
            && self.alpha_lock == AlphaLock::Off
            && self.flow >= 1.0
            && !self.dynamics.flow.enabled
            && self.spacing <= SWEPT_SPACING
            && self.plain_tip()
            && self.grain.strength <= 0.0
    }

    /// Is every step of the stroke one exact swept shape (`raster`) instead of stamps? Decided by
    /// what the brush is, never by its size or the device: a hard, plain, unturned brush.
    pub fn sweeps(&self) -> bool {
        self.is_plain_square() || self.is_hard_round()
    }

    /// This sample's flow (0.01..=1).
    pub fn flow_at(&self, s: &Sample) -> f64 {
        let b = &self.dynamics.flow;
        let f = if b.enabled { self.flow * b.value(s, b.range.unwrap_or((0.1, 1.0)), 1.0) } else { self.flow };
        f.clamp(0.01, 1.0)
    }

    /// Does this brush erase (its ink is blank)?
    pub fn erases(&self) -> bool {
        !self.blend && self.pixel.to_ne_bytes()[3] == 0
    }

    /// Does the footprint get turned (random, along the stroke, or by the pen)? A perfect circle looks the
    /// same whichever way it points, so it never needs to. The blend tool carries a bitmap
    /// instead of stamping a footprint and ignores the direction.
    pub fn turns(&self) -> bool {
        !self.blend && (self.direction != BrushDirection::Fixed || self.dynamics.angle.enabled) && (self.roundness < 1.0 || !self.plain_tip())
    }

    /// Does the footprint point somewhere (direction Random or Follow) and look different when it
    /// turns? The wet engine's rule (the ink's, `turns`, adds the pen's angle dynamics).
    pub fn footprint_turns(&self) -> bool {
        self.direction != BrushDirection::Fixed && (self.roundness < 1.0 || !self.plain_tip())
    }

    /// Is the footprint the plain analytic shape (no image, not flattened)? Only those have the
    /// exact circle, the cached masks and the swept shapes.
    pub fn plain_tip(&self) -> bool {
        self.shape == TipShape::Shape && self.aspect >= 1.0
    }

    /// How far this sample turns the footprint (radians, on top of the brush's direction).
    pub fn angle_at(&self, s: &Sample) -> f64 {
        let b = &self.dynamics.angle;
        if b.enabled { b.value(s, b.range.unwrap_or((0.0, 1.0)), 1.0) * std::f64::consts::TAU } else { 0.0 }
    }

    /// A hard-edged round (or rounded-square) brush at a fixed opacity per stroke? Small instances
    /// can use the swept polygon engine (`raster::RoundBrush`); large ones may use GPU dabs first.
    /// Soft edges and per-stamp opacity need the dab engine instead.
    pub fn is_hard_round(&self) -> bool {
        !self.blend && self.roundness > 0.0 && self.hardness >= 1.0 && !self.dynamics.opacity.enabled && !self.turns() && self.swept()
    }

    /// The fraction of the opacity setting this sample applies.
    pub fn opacity_factor(&self, s: &Sample) -> f64 {
        let b = &self.dynamics.opacity;
        if b.enabled { b.value(s, b.range.unwrap_or(OPACITY_RANGE), 1.0) } else { 1.0 }
    }

    /// What this brush paints.
    pub fn ink(&self) -> Ink {
        Ink { pixel: self.pixel, alpha: self.alpha, set: self.direct }
    }

    /// The brush diameter (px) for this sample.
    pub fn width(&self, s: &Sample) -> f64 {
        let b = &self.dynamics.size;
        if !b.enabled {
            return self.default_width;
        }
        self.min_width + (self.max_width - self.min_width) * b.response(s, self.gamma)
    }

    /// The pressure that produces `default_width` (so mouse strokes match the idle cursor).
    pub fn default_pressure(&self) -> f64 {
        if self.max_width - self.min_width < 1e-9 {
            return 1.0; // the size does not depend on pressure
        }
        let t = ((self.default_width - self.min_width) / (self.max_width - self.min_width)).clamp(0.0, 1.0);
        self.dynamics.size.pressure_for(t, self.gamma)
    }

    /// The Blend tool's pickup, length, colour load and touch-down dab for this sample (each its setting, scaled by
    /// its binding when that is on).
    pub fn wet_at(&self, s: &Sample) -> BrushProgram {
        let scale = |v: f64, b: &super::dynamics::Binding| {
            if b.enabled { (v * b.value(s, b.range.unwrap_or((0.0, 1.0)), 1.0)).clamp(0.0, 1.0) } else { v }
        };
        BrushProgram {
            pickup: scale(self.pickup, &self.dynamics.pickup),
            length: scale(self.length, &self.dynamics.length),
            colour: scale(self.colour, &self.dynamics.colour),
            tap: scale(self.tap, &self.dynamics.tap),
            ..*self
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brush::dynamics::Sample;
    use crate::brush::preset::MIN_SPACING;
    use crate::tool::MIN_OPACITY;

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
            let (a, b) = (tool.style(), tool.style().with_preset(&BrushPreset::default()));
            assert!(b.is_plain_square());
            assert_eq!(
                (a.min_width, a.max_width, a.default_width, a.gamma, a.pixel, a.alpha),
                (b.min_width, b.max_width, b.default_width, b.gamma, b.pixel, b.alpha)
            );
            for p in [0.0, 0.3, 0.7, 1.0] {
                assert_eq!(a.width(&Sample::at(p)), b.width(&Sample::at(p)));
            }
        }
    }

    #[test]
    fn blend_mode_survives_style_configuration() {
        let style = Tool::Blend.style();
        let configured = style
            .scaled(1.5)
            .with_opacity(0.6)
            .with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = 1.0; o.tip.hardness = 0.7 }));
        assert!(style.blend && configured.blend);
        assert_eq!(configured.alpha, 153);
        assert_eq!(configured.roundness, 1.0);
        assert!(!configured.is_plain_square() && !configured.is_hard_round());
    }

    #[test]
    fn pressure_options() {
        let fixed = Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| o.dynamics.size.enabled = false));
        assert_eq!(fixed.width(&Sample::at(0.0)), fixed.default_width);
        assert_eq!(fixed.width(&Sample::at(1.0)), fixed.default_width);
        let ranged = Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| o.dynamics.size.range = Some((0.25, 0.5))));
        assert_eq!((ranged.width(&Sample::at(0.0)), ranged.width(&Sample::at(1.0))), (5.0, 10.0));
        let op = Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| { o.dynamics.opacity.enabled = true; o.dynamics.opacity.range = Some((0.2, 0.8)) }));
        assert!(!op.is_plain_square());
        assert!((op.opacity_factor(&Sample::at(0.0)) - 0.2).abs() < 1e-9 && (op.opacity_factor(&Sample::at(1.0)) - 0.8).abs() < 1e-9);
        assert_eq!(Tool::Pen.style().opacity_factor(&Sample::at(0.3)), 1.0);
    }

    #[test]
    fn direction_only_matters_for_footprints_that_are_not_circles() {
        let turned = |roundness: f64, direction: BrushDirection| {
            Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = roundness; o.tip.direction = direction }))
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
        assert!(!Tool::Blend.style().with_preset(&BrushPreset::default().with(|o| { o.tip.roundness = 0.0; o.tip.direction = BrushDirection::Random })).turns());
    }

    #[test]
    fn blend_pickup_is_clamped_and_separate_from_length() {
        let options = BrushPreset::default().with(|o| { o.wet.length = 0.95; o.wet.pickup = 1.5 });
        let style = Tool::Blend.style().with_preset(&options);
        assert_eq!(style.length, 0.95);
        assert_eq!(style.pickup, 1.0);
        let options = BrushPreset::default().with(|o| { o.wet.length = 0.05; o.wet.pickup = -1.0 });
        let style = Tool::Blend.style().with_preset(&options);
        assert_eq!(style.length, 0.05);
        assert_eq!(style.pickup, 0.0);
    }

    #[test]
    fn blend_modes_flow_and_wide_spacing_need_the_dab_engine() {
        let round = BrushPreset::default().with(|o| o.tip.roundness = 1.0);
        assert!(Tool::Pen.style().with_preset(&round).is_hard_round(), "the default stays on the fast engine");
        let slow = [
            round.with(|o| o.ink.mode = BlendMode::Multiply),
            round.with(|o| o.ink.flow = 0.5),
            round.with(|o| o.tip.spacing = 0.5),
        ];
        for opts in slow {
            let st = Tool::Pen.style().with_preset(&opts);
            assert!(!st.swept() && !st.is_hard_round() && !st.is_plain_square(), "{opts:?}");
        }
        let square = BrushPreset::default().with(|o| o.ink.mode = BlendMode::Screen);
        assert!(!Tool::Pen.style().with_preset(&square).is_plain_square());
        // Tight spacing is still "continuous".
        assert!(Tool::Pen.style().with_preset(&round.with(|o| o.tip.spacing = SWEPT_SPACING)).is_hard_round());
    }

    #[test]
    fn only_the_eraser_erases() {
        assert!(Tool::Eraser.style().erases());
        assert!(!Tool::Pen.style().erases());
        assert!(!Tool::Blend.style().erases());
    }

    #[test]
    fn out_of_range_options_are_clamped_into_the_style() {
        let st = Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| { o.ink.flow = 7.0; o.tip.spacing = 0.0; o.wet.length = -3.0 }));
        assert_eq!((st.flow, st.spacing, st.length), (1.0, MIN_SPACING, 0.0));
    }

    #[test]
    fn a_distance_input_tapers_the_size_in() {
        use crate::brush::dynamics::{Curve, Input, Inputs, Sensor};
        let st = Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| {
            o.dynamics.size.inputs = Inputs::new(&[
                Input { sensor: Sensor::Pressure, curve: Curve::Linear },
                Input { sensor: Sensor::Distance { span: 100.0 }, curve: Curve::Linear },
            ])
        }));
        let at = |distance| st.width(&Sample { pressure: 1.0, distance, ..Sample::at(0.0) });
        assert_eq!(at(0.0), st.min_width);
        assert_eq!(at(50.0), st.min_width + (st.max_width - st.min_width) * 0.5);
        assert_eq!(at(100.0), st.max_width);
        assert_eq!(at(1000.0), st.max_width);
    }

    #[test]
    fn pressure_can_drive_the_blend_tools_rates() {
        let st = Tool::Blend.style().with_preset(&BrushPreset::for_tool(Tool::Blend).with(|o| {
            o.dynamics.pickup.enabled = true;
            o.dynamics.pickup.range = Some((0.0, 1.0));
        }));
        let light = st.wet_at(&Sample::at(0.25));
        assert!((light.pickup - st.pickup * 0.25).abs() < 1e-12);
        assert_eq!(light.length, st.length, "only what is switched on follows the pen");
        assert_eq!(st.wet_at(&Sample::at(1.0)).pickup, st.pickup);
        let off = Tool::Blend.style().with_preset(&BrushPreset::for_tool(Tool::Blend));
        let light = off.wet_at(&Sample::at(0.1));
        assert!((light.tap - off.tap * 0.1).abs() < 1e-12, "the touch-down dab follows the pen by default");
        assert_eq!(BrushProgram { tap: off.tap, ..light }, off, "off: exactly the settings");
    }

    #[test]
    fn image_tips_flattening_and_grain_are_stamped_not_swept() {
        use crate::brush::preset::Grain;
        use crate::brush::texture::TipShape;
        let hard = |f: fn(&mut BrushPreset)| Tool::Pen.style().with_preset(&BrushPreset::default().with(f));
        assert!(hard(|_| {}).sweeps(), "the plain hard square sweeps");
        assert!(!hard(|o| o.tip.shape = TipShape::Chalk).sweeps());
        assert!(!hard(|o| o.tip.aspect = 0.5).sweeps());
        assert!(!hard(|o| o.tip.grain = Grain { strength: 0.3, scale: 1.0 }).sweeps());
        // A round tip turns once it is flattened or an image (a plain circle has nothing to turn).
        let round = |f: fn(&mut BrushPreset)| {
            Tool::Pen.style().with_preset(&BrushPreset::default().with(|o| {
                o.tip.roundness = 1.0;
                o.tip.direction = BrushDirection::Follow;
            }).with(f))
        };
        assert!(!round(|_| {}).turns());
        assert!(round(|o| o.tip.aspect = 0.3).turns());
        assert!(round(|o| o.tip.shape = TipShape::Bristles).turns());
        // Out-of-range values from a hand-edited file are brought back in.
        let p = BrushPreset::default().with(|o| {
            o.tip.aspect = 0.0;
            o.tip.grain = Grain { strength: 7.0, scale: f64::NAN };
        }).sanitized();
        assert_eq!((p.tip.aspect, p.tip.grain.strength, p.tip.grain.scale), (crate::brush::preset::MIN_ASPECT, 1.0, 1.0));
        // The wet engine has its own turning (not the ink's), with the same rule for the footprint.
        let blend = Tool::Blend.style().with_preset(&BrushPreset::for_tool(Tool::Blend).with(|o| {
            o.tip.shape = TipShape::Chalk;
            o.tip.direction = BrushDirection::Follow;
        }));
        assert_eq!(blend.shape, TipShape::Chalk);
        assert!(!blend.turns() && blend.footprint_turns());
        assert!(!Tool::Blend.style().with_preset(&BrushPreset::for_tool(Tool::Blend).with(|o| o.tip.direction = BrushDirection::Follow)).footprint_turns(), "a plain round tip looks the same any way");
    }
}
