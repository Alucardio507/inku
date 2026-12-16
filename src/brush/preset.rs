//! Brush presets: everything the user can set about a brush, as data that is saved and loaded.
//!
//! A `BrushPreset` is what the brush editor edits and what the settings file stores (as RON, one
//! per tool). It is grouped by what each part does: the footprint (`tip`), how ink lands (`ink`),
//! the Blend tool's paint (`wet`) and what follows the pen (`dynamics`). It says nothing about the
//! tool's size, opacity or colour: those are separate, quick settings in the dock. A stroke
//! compiles a preset with them into a `BrushProgram` (`brush::program`).
//!
//! Compatibility: every group and field has a default, so a preset written by an older build
//! loads with the new fields at their defaults; `sanitized` makes any loaded numbers safe.

use serde::{Deserialize, Serialize};
use super::texture::TipShape;

use super::dynamics::Dynamics;
use super::mix::MixSpace;
use crate::brush::blend::{AlphaLock, BlendMode};
use crate::tool::Tool;

/// Distance between two stamps as a fraction of the brush size: the default, the smallest and the
/// biggest the editor allows.
pub const DEFAULT_SPACING: f64 = 0.08;
pub const MIN_SPACING: f64 = 0.02;
pub const MAX_SPACING: f64 = 2.0;
/// A hard brush whose spacing is no wider than this is drawn as one continuous swept shape (it is
/// indistinguishable from stamps this close, and far faster); wider spacing needs real stamps.
pub const SWEPT_SPACING: f64 = 0.10;

/// Which way the brush's footprint points. Only matters for a footprint that is not a perfect
/// circle (a square or rounded-square brush). The three are mutually exclusive.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BrushDirection {
    /// Always upright, the way the brush always was.
    #[default]
    Fixed,
    /// Every stamp is turned a random way.
    Random,
    /// The footprint turns to face the way the stroke is moving.
    Follow,
}

/// Where the wet engine picks paint up from. It always paints on the selected layer; picking up
/// from other layers is how you blend on a layer of its own (Clip Studio's "refer to other
/// layers", Krita's "sample merged").
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PickFrom {
    /// The selected layer only (the original).
    #[default]
    Layer,
    /// The selected layer over every visible layer below it.
    Below,
    /// Every visible layer: the picture as it is seen.
    All,
}

impl PickFrom {
    pub const ALL: [PickFrom; 3] = [PickFrom::Layer, PickFrom::Below, PickFrom::All];

    pub fn label(self) -> &'static str {
        match self {
            PickFrom::Layer => "This layer",
            PickFrom::Below => "Layers below",
            PickFrom::All => "All layers",
        }
    }
}

/// What the Blend tool does with the colour under it.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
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

/// Flattest footprint (height / width).
pub const MIN_ASPECT: f64 = 0.05;

/// The footprint and how stamps are placed.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct Tip {
    /// 0 = square (the original), 1 = round; in between, a rounded square.
    pub roundness: f64,
    /// 1 = hard edge (the original); lower = the edge fades out over more of the brush.
    pub hardness: f64,
    /// Antialias the outside contour. Off makes coverage a pixel-centre test, so hard edges are
    /// binary instead of gaining partially covered boundary pixels.
    pub contour_smoothing: bool,
    /// Which way the footprint points (the original: always upright).
    pub direction: BrushDirection,
    /// Distance between stamps, as a fraction of the brush size.
    pub spacing: f64,
    /// The footprint itself: the shape set by roundness and hardness, or an image.
    pub shape: TipShape,
    /// Height to width of the footprint (1 = as wide as high; less = flattened, as a chisel
    /// nib or a flat brush). Turns with the footprint.
    pub aspect: f64,
    /// The paper's tooth showing through the stroke.
    pub grain: Grain,
}

impl Default for Tip {
    fn default() -> Self {
        Tip {
            roundness: 0.0,
            hardness: 1.0,
            contour_smoothing: false,
            direction: BrushDirection::Fixed,
            spacing: DEFAULT_SPACING,
            shape: TipShape::Shape,
            aspect: 1.0,
            grain: Grain::default(),
        }
    }
}

/// Paper grain (`texture::grain`): a canvas-fixed texture that thins the stroke in its hollows.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct Grain {
    /// 0 = none (the original), 1 = the hollows take no paint at all.
    pub strength: f64,
    /// Size of one grain texel in canvas pixels.
    pub scale: f64,
}

impl Default for Grain {
    fn default() -> Self {
        Grain { strength: 0.0, scale: 1.0 }
    }
}

/// How the pen's and eraser's ink lands on the layer.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct InkOpts {
    /// How the ink combines with the layer (the original: it covers).
    pub mode: BlendMode,
    /// Where the ink may land: anywhere, only on the paint there (alpha lock) or only where the
    /// layer is empty (reverse). (Alpha lock was once a blend mode: `from_ron` moves it here.)
    pub alpha_lock: AlphaLock,
    /// Does the opacity set the pixels' opacity directly? Off (the original): paint mixes with
    /// what is under it, so strokes pile up. On: the brush's colour replaces what is under it at
    /// exactly the opacity (drawing again over it changes nothing), and the eraser leaves at most
    /// that much opacity behind (erasing again takes no more).
    pub direct: bool,
    /// 1 = every stroke is even, however often it crosses itself (the original). Lower = each
    /// stamp is lighter and they build up where they overlap, like an airbrush.
    pub flow: f64,
    /// Wet ink: the pen paints with the wet engine (the Blend tool's), so its colour mixes with
    /// the paint already on the canvas, set by `Wet` (pickup, length, colour load, charge...).
    /// Off (the original): the ink covers.
    pub wet: bool,
}

impl Default for InkOpts {
    fn default() -> Self {
        InkOpts { mode: BlendMode::Normal, alpha_lock: AlphaLock::Off, direct: false, flow: 1.0, wet: false }
    }
}

/// The wet engine's paint: the Blend tool's, and the pen's with wet ink.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct Wet {
    /// What it does.
    pub kind: SmudgeKind,
    /// How far the carried paint travels through the brush before it slides out (0..=1).
    pub length: f64,
    /// How quickly the brush takes fresh colour from the canvas over one brush-width. Separate
    /// from `length`: pickup controls colour exchange, length how far that paint is dragged.
    pub pickup: f64,
    /// The colour space it mixes in.
    pub mix_space: MixSpace,
    /// How much of the current colour the brush loads into the paint it carries over one
    /// brush-width of travel (0 = only blends what is on the canvas; like Krita's "colour rate"
    /// or Clip Studio's "amount of paint").
    pub colour: f64,
    /// How loaded with the current colour the brush is when it touches down (0 = it carries only
    /// what it picks up there: the Blend tool; 1 = dipped in paint). A charged brush paints at
    /// once, so a tap leaves a mark.
    pub charge: f64,
    /// How much paint the touch-down dab lays, in brush-widths of travel (0 = none, 1 = a whole
    /// brush-width's worth, the old default). A moving stroke already lays half a brush-width
    /// over where it began, so 0.5 makes the start as dark as the rest; more leaves a blob there.
    /// Scaled by the `tap` dynamics (pressure, by default).
    pub tap: f64,
    /// Brush-widths of travel until the brush has used up its colour (0 = never): from then on
    /// it only spreads what it carries and picks up, as a brush running dry.
    pub run_out: f64,
    /// Soften: how far it blurs (the Gaussian's sigma, in brush sizes).
    pub blur: f64,
    /// Soften: blur only along the way the brush moves (a directional smear, like motion blur).
    pub motion_blur: bool,
    /// Where paint is picked up from (it is always laid on the selected layer).
    pub pick_from: PickFrom,
}

impl Default for Wet {
    fn default() -> Self {
        Wet { kind: SmudgeKind::Smear, length: 0.5, pickup: 0.72, mix_space: MixSpace::Standard, colour: 0.0, charge: 0.0, tap: 0.5, run_out: 0.0, blur: 0.05, motion_blur: false, pick_from: PickFrom::Layer }
    }
}

/// Everything the brush editor sets (see the module notes). The default is the brush as it always
/// was: a hard square whose size follows the pen's pressure and whose opacity does not.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Default)]
#[serde(default)]
pub struct BrushPreset {
    pub tip: Tip,
    pub ink: InkOpts,
    pub wet: Wet,
    pub dynamics: Dynamics,
    /// How the stroke follows the pen (stabiliser, curves).
    pub stroke: super::path::StrokeOpts,
}

impl BrushPreset {
    /// A tool's own starting preset (what "Reset" brings back).
    pub fn for_tool(tool: Tool) -> BrushPreset {
        let mut p = BrushPreset::default();
        if tool == Tool::Blend {
            // The blend brush starts round and soft, while the pen and eraser keep their original
            // square tips. Resetting Blend should restore this finger-like default, not a square.
            p.tip.roundness = 1.0;
            p.tip.hardness = 0.4;
            // A smear that keeps taking fresh paint from where it has just been and carries it a
            // little way (about a brush-width): it pushes colours into each other instead of
            // dragging one colour across everything. Linear-light mixing avoids the dull, dark
            // mid-tones of averaging sRGB channel values.
            p.wet.length = 0.35;
            p.wet.pickup = 0.85;
            p.wet.mix_space = MixSpace::Light;
        }
        if tool != Tool::Blend {
            // Wet ink (off until switched on): dipped in the colour (the eraser's is blank), which
            // keeps flowing as it mixes with what it passes, in light so mixes stay bright.
            p.wet.length = 0.4;
            p.wet.pickup = 0.6;
            p.wet.mix_space = MixSpace::Light;
            p.wet.colour = 0.35;
            p.wet.charge = 1.0;
        }
        p
    }

    /// The same preset changed by `f` (handy for building variations).
    pub fn with(mut self, f: impl FnOnce(&mut BrushPreset)) -> BrushPreset {
        f(&mut self);
        self
    }

    /// Every number brought into its valid range (what a hand-edited or damaged file may break).
    pub fn sanitized(mut self) -> BrushPreset {
        let unit = |v: f64, d: f64| if v.is_finite() { v.clamp(0.0, 1.0) } else { d };
        let d = BrushPreset::default();
        self.tip.roundness = unit(self.tip.roundness, d.tip.roundness);
        self.tip.hardness = unit(self.tip.hardness, d.tip.hardness);
        self.tip.aspect = if self.tip.aspect.is_finite() { self.tip.aspect.clamp(MIN_ASPECT, 1.0) } else { 1.0 };
        self.tip.grain.strength = unit(self.tip.grain.strength, 0.0);
        self.tip.grain.scale = if self.tip.grain.scale.is_finite() { self.tip.grain.scale.clamp(0.25, 16.0) } else { 1.0 };
        self.tip.spacing = if self.tip.spacing.is_finite() { self.tip.spacing.clamp(MIN_SPACING, MAX_SPACING) } else { d.tip.spacing };
        self.ink.flow = if self.ink.flow.is_finite() { self.ink.flow.clamp(0.01, 1.0) } else { d.ink.flow };
        self.wet.length = unit(self.wet.length, d.wet.length);
        self.wet.pickup = unit(self.wet.pickup, d.wet.pickup);
        self.wet.colour = unit(self.wet.colour, d.wet.colour);
        self.wet.charge = unit(self.wet.charge, 0.0);
        self.wet.tap = unit(self.wet.tap, d.wet.tap);
        self.wet.blur = if self.wet.blur.is_finite() { self.wet.blur.clamp(0.0, 0.5) } else { d.wet.blur };
        self.wet.run_out = if self.wet.run_out.is_finite() { self.wet.run_out.clamp(0.0, 10_000.0) } else { 0.0 };
        self.dynamics = self.dynamics.sanitized();
        self.stroke = self.stroke.sanitized();
        self
    }

    /// The preset as one line of RON (what the settings file stores).
    pub fn to_ron(self) -> String {
        ron::to_string(&self).unwrap_or_default()
    }

    /// A preset from RON, made safe; an error says what is wrong with the text.
    pub fn from_ron(text: &str) -> Result<BrushPreset, String> {
        // Alpha lock was a blend mode (written `mode:LockAlpha`, one line, by `to_ron`).
        let text = text.replace("mode:LockAlpha", "mode:Normal,alpha_lock:On");
        ron::from_str::<BrushPreset>(&text).map(BrushPreset::sanitized).map_err(|e| e.to_string())
    }

    /// The preset kept in the settings file's old one-key-per-option form (before presets), read
    /// through `read` (`"roundness"` for what was `tool.<name>.brush.roundness`). Absent or bad
    /// values keep `base`'s.
    pub fn from_legacy(base: BrushPreset, read: impl Fn(&str) -> Option<String>) -> BrushPreset {
        let num = |key: &str, d: f64| read(key).and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite()).unwrap_or(d);
        let flag = |key: &str, d: bool| match read(key).as_deref().map(str::trim) {
            Some("true") => true,
            Some("false") => false,
            _ => d,
        };
        let pair = |v: &str| {
            let (a, b) = v.split_once(',')?;
            Some((a.trim().parse::<f64>().ok()?, b.trim().parse::<f64>().ok()?))
        };
        let mut p = base;
        p.tip.roundness = num("roundness", p.tip.roundness);
        p.tip.hardness = num("hardness", p.tip.hardness);
        p.tip.contour_smoothing = flag("contour_smoothing", p.tip.contour_smoothing);
        p.tip.direction = match read("direction").as_deref() {
            Some("random") => BrushDirection::Random,
            Some("follow") => BrushDirection::Follow,
            _ => p.tip.direction,
        };
        p.tip.spacing = num("spacing", p.tip.spacing);
        match read("mode").as_deref() {
            Some("lock_alpha") => (p.ink.mode, p.ink.alpha_lock) = (BlendMode::Normal, AlphaLock::On),
            mode => p.ink.mode = mode.and_then(BlendMode::from_key).unwrap_or(p.ink.mode),
        }
        p.ink.direct = flag("direct", p.ink.direct);
        p.ink.flow = num("flow", p.ink.flow);
        p.wet.kind = read("smudge").as_deref().and_then(SmudgeKind::from_key).unwrap_or(p.wet.kind);
        p.wet.length = num("length", p.wet.length);
        p.wet.pickup = num("pickup", p.wet.pickup);
        p.wet.mix_space = read("mix_space").as_deref().and_then(MixSpace::from_key).unwrap_or(p.wet.mix_space);
        p.wet.colour = num("colour", p.wet.colour);
        let dy = &mut p.dynamics;
        dy.size.enabled = flag("size_pressure", dy.size.enabled);
        if let Some(v) = read("size_range") {
            dy.size.range = if v.trim() == "none" { None } else { pair(&v).or(dy.size.range) };
        }
        dy.opacity.enabled = flag("opacity_pressure", dy.opacity.enabled);
        if let Some(range) = read("opacity_range").as_deref().and_then(pair) {
            dy.opacity.range = Some(range);
        }
        p.sanitized()
    }

    /// The keys `from_legacy` reads (so the settings file can drop them once migrated).
    pub const LEGACY_KEYS: [&'static str; 17] = [
        "roundness",
        "hardness",
        "contour_smoothing",
        "size_pressure",
        "size_range",
        "opacity_pressure",
        "opacity_range",
        "direct",
        "direction",
        "mode",
        "flow",
        "spacing",
        "smudge",
        "length",
        "pickup",
        "mix_space",
        "colour",
    ];
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn presets_round_trip_through_ron() {
        for tool in [Tool::Pen, Tool::Eraser, Tool::Blend] {
            let p = BrushPreset::for_tool(tool).with(|p| {
                p.tip.direction = BrushDirection::Follow;
                p.ink.mode = BlendMode::Multiply;
                p.ink.alpha_lock = AlphaLock::Inverse;
                p.dynamics.opacity.enabled = true;
            });
            let text = p.to_ron();
            assert!(!text.contains('\n'), "one line, for the key/value settings file: {text}");
            assert_eq!(BrushPreset::from_ron(&text).unwrap(), p);
        }
    }

    #[test]
    fn an_older_or_partial_preset_loads_with_defaults() {
        let p = BrushPreset::from_ron("(tip: (roundness: 1.0))").unwrap();
        assert_eq!(p, BrushPreset::default().with(|p| p.tip.roundness = 1.0));
        assert_eq!(BrushPreset::from_ron("()").unwrap(), BrushPreset::default());
        assert!(BrushPreset::from_ron("(tip: (roundness: \"round\"))").is_err());
        let locked = BrushPreset::from_ron("(ink:(mode:LockAlpha,flow:0.5))").unwrap();
        assert_eq!((locked.ink.mode, locked.ink.alpha_lock, locked.ink.flow), (BlendMode::Normal, AlphaLock::On, 0.5), "the old lock-alpha mode");
        let wild = BrushPreset::from_ron("(tip: (spacing: 99.0, hardness: -2.0), ink: (flow: 0.0))").unwrap();
        assert_eq!((wild.tip.spacing, wild.tip.hardness, wild.ink.flow), (MAX_SPACING, 0.0, 0.01));
    }

    #[test]
    fn the_old_settings_keys_migrate() {
        let old: HashMap<&str, &str> = [
            ("roundness", "0.5"),
            ("hardness", "0.25"),
            ("size_pressure", "false"),
            ("size_range", "0.2,0.6"),
            ("opacity_pressure", "true"),
            ("opacity_range", "0.3,0.9"),
            ("direction", "follow"),
            ("mode", "multiply"),
            ("smudge", "mix"),
            ("mix_space", "paint"),
            ("pickup", "7"),
        ]
        .into_iter()
        .collect();
        let p = BrushPreset::from_legacy(BrushPreset::for_tool(Tool::Blend), |k| old.get(k).map(|v| v.to_string()));
        assert_eq!((p.tip.roundness, p.tip.hardness, p.tip.direction), (0.5, 0.25, BrushDirection::Follow));
        assert!(!p.dynamics.size.enabled && p.dynamics.opacity.enabled);
        assert_eq!((p.dynamics.size.range, p.dynamics.opacity.range), (Some((0.2, 0.6)), Some((0.3, 0.9))));
        assert_eq!((p.ink.mode, p.wet.kind, p.wet.mix_space), (BlendMode::Multiply, SmudgeKind::Mix, MixSpace::Paint));
        assert_eq!(p.wet.pickup, 1.0, "clamped");
        assert_eq!(p.wet.length, 0.35, "absent: the tool's own");
        let none = BrushPreset::from_legacy(BrushPreset::default(), |_| None);
        assert_eq!(none, BrushPreset::default());
    }
}
