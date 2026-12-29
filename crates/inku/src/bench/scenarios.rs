//! The scenarios: what each one does (its actions over time), their groups, and choosing
//! them from `INKU_BENCH` (with a suggestion for a mistyped name).

use super::*;

#[derive(Clone, Copy)]
pub(super) enum Action {
    /// Redraw every frame without changing anything (the floor of what a frame costs).
    Static,
    /// Move the cursor around (nothing else changes).
    Hover,
    /// Pan in a circle.
    Pan,
    /// Zoom in and out around the middle (crosses every mip level).
    Zoom,
    /// Sweep the zoom through every mip level and back, in absolute terms whatever the canvas
    /// size (device scale 1.5 down to 1/24: past the coarsest level), while drifting sideways.
    /// (Starts from a fresh drawing: no level is cached yet.)
    ZoomLevels,
    /// `ZoomLevels` over a drawing whose every layer is painted edge to edge first: every tile
    /// exists, so its size in video memory is known (to put it just under or over the GPU
    /// canvas's full-residency budget. On a 16 GB card (6.5 GiB budget, 577 KiB per resident
    /// tile) 12288 px x 5 layers, 11520 tiles, is ~98% of it; 6 layers ~117%).
    ZoomLevelsFull,
    /// `ZoomLevels` again over the drawing the previous scenario left (not a fresh one): the
    /// steady state, every level visited once already.
    ZoomLevelsWarm,
    /// Fast wheel zooming in and out off-centre, through the real glide: the view moves freely
    /// (unsnapped), the canvas's outline is antialiased on the move, the living background dims
    /// and brightens. True: stop mid-glide and save a screenshot (edges, corners) like `Shot`.
    Wheel(bool),
    /// Draw strokes of `size` px with `tool`.
    Stroke(Tool, f64),
    /// One stroke of `size` px held down for the whole scenario, let go at the very end: the
    /// steady per-frame cost of a long stroke, and one big release.
    StrokeLong(Tool, f64),
    /// `Stroke` with the view on the canvas's left edge: the strokes cross it, painting the
    /// border tiles (whose clamped gutters the GPU stroke path leaves to the readback).
    StrokeEdge(Tool, f64),
    /// The whole canvas selected, holding still: the marching ants (the shader-drawn selection
    /// overlay, a shared image of its own every frame) over a static canvas.
    Ants,
    /// Hold still in this orientation (degrees, mirror x, mirror y) and save a screenshot of the
    /// canvas at the end (to `INKU_BENCH_SHOTS`, a directory), to compare renderers pixel by pixel.
    Shot(f64, bool, bool),
    /// Pan with the window fullscreen (a big view: many tiles of many layers in sight).
    PanFullscreen,
    /// Drag a transform of the active layer around in a circle (true: of a big lasso selection,
    /// its glint and marching ants carried along).
    Transform(bool),
    /// Roll the view continuously (free angles, not quarter turns) while panning a little.
    Roll,
    /// Paint a fixed set of strokes of this size, one sample batch per frame (so the result does
    /// not depend on the frame rate), then save a screenshot like `Shot`.
    StrokeShot(f64),
    /// Draw a stroke, then undo and redo the last strokes, over and over, while the view keeps
    /// zooming in and out through the levels (with `INKU_BENCH_VERIFY_FRAMES=1`: every frame's
    /// tiles against the document).
    UndoZoom,
    /// A stroke goes on while the view zooms far out, then the pen rests: the canvas drawn then
    /// (pen still down) must be the one drawn after the pen is lifted (the zoomed-out pictures
    /// built meanwhile have the stroke). Fails otherwise. (5 full 12288 px layers: resident on a
    /// 16 GB card; with the card's memory taken by other programs the levels build slower and the
    /// check can fail for that.)
    StrokeUnzoom,
    /// Pushing the app: strokes while zooming and panning fast through the levels, the pen lifted
    /// and pressed mid-zoom, then a short rest at a level picked per cycle; at the end of each
    /// rest one frame is checked strictly (`canvas::VERIFY_REST`: wrong tiles, holes, tiles from
    /// another level). Fails if any rest shows one. (Without full residency, as when other
    /// programs hold most of the card's memory, a zoomed-out view of a big painted drawing takes
    /// about half a second to build: a rest can fail for that.)
    /// (true: every layer painted edge to edge with varied pixels first.)
    Push(bool),
    /// Change a whole layer (invert it), then undo and redo it, over and over: what every tile
    /// of a big view refreshing at once costs (one step every 0.4 s).
    BigEdit,
    /// Open a drawing (the next `INKU_BENCH_IMAGE` picture, else a synthetic one; decoded
    /// beforehand, as the app's worker does) every 2 s from 0.1 s in, while zoom-sweeping: the
    /// frames right after an open, while its tiles, pictures and levels are built.
    OpenZoom,
    /// A layer effect (gravity) previewed and re-previewed with changing settings, then kept,
    /// while the view wheel-zooms out and in and pans: every tile refreshes while levels change.
    EffectZoom,
    /// An effect preview shown at "fit", changed while zoomed in close, then the view jumps
    /// back out to "fit", over and over (pictures cached per level go out of date).
    EffectLevels,
    /// One effect previewed over and over at "fit" on the whole 4096 px layer, a new preview as
    /// soon as the last is shown (a slider being dragged): what the effect itself costs on its
    /// worker ("effect compute") and what showing it costs the UI thread.
    /// (With these settings over the defaults.)
    EffectPreview(inku_fx::EffectKind, &'static [(&'static str, inku_fx::Value)]),
    /// Everything a user can do, at random, one thing or more in every frame (see `evil.rs`). True: every layer painted first.
    Monkey(bool),
    /// UI probe: open and close the layer panel (and a row's right-click menu) in the ways a
    /// user does, screenshotting the whole monitor after each step (see the header).
    LayerMenu,
    /// Save and open a synthetic drawing of `canvas` px and `layers` layers through the real file
    /// code (temporary file), timing each step and its peak memory.
    FileIo,
}

pub struct Scenario {
    pub(super) name: &'static str,
    pub(super) canvas: i32,
    pub(super) layers: usize,
    pub(super) seconds: f64,
    pub(super) zoom_rel: f64,
    pub(super) action: Action,
}

pub(super) const SCENARIOS: &[Scenario] = &[
    Scenario { name: "static", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Static },
    Scenario { name: "hover", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Hover },
    Scenario { name: "pan", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 2.5, action: Action::Pan },
    Scenario { name: "zoom", canvas: 4096, layers: 2, seconds: 4.0, zoom_rel: 1.0, action: Action::Zoom },
    Scenario { name: "zoom-levels", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "zoom-levels-hard", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "wheel", canvas: 4096, layers: 2, seconds: 4.0, zoom_rel: 0.8, action: Action::Wheel(false) },
    Scenario { name: "stroke-small", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 12.0) },
    Scenario { name: "stroke-large", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 320.0) },
    Scenario { name: "stroke-far", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.45, action: Action::Stroke(Tool::Pen, 140.0) },
    Scenario { name: "stroke-far-hard", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.45, action: Action::Stroke(Tool::Pen, 140.0) },
    Scenario { name: "stroke-farthest", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.2, action: Action::Stroke(Tool::Pen, 24.0) },
    Scenario { name: "stroke-farthest-large", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.2, action: Action::Stroke(Tool::Pen, 400.0) },
    Scenario { name: "stroke-farthest-wet", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.2, action: Action::Stroke(Tool::Pen, 720.0) },
    Scenario { name: "stroke-farthest-eraser", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 0.2, action: Action::Stroke(Tool::Eraser, 4600.0) },
    Scenario { name: "stroke-zoomed", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 4.0, action: Action::Stroke(Tool::Pen, 60.0) },
    Scenario { name: "eraser-large", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Eraser, 400.0) },
    Scenario { name: "blend", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Blend, 160.0) },
    Scenario { name: "blend-soften", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Blend, 160.0) },
    Scenario { name: "stroke-long", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::StrokeLong(Tool::Pen, 320.0) },
    Scenario { name: "stroke-round", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 320.0) },
    Scenario { name: "huge-stroke-round", canvas: 16384, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 4000.0) },
    Scenario { name: "stroke-edge", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::StrokeEdge(Tool::Pen, 320.0) },
    Scenario { name: "ants", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Ants },
    Scenario { name: "fullscreen-6", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 2.6, action: Action::PanFullscreen },
    Scenario { name: "transform", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Transform(false) },
    Scenario { name: "transform-lasso", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Transform(true) },
    Scenario { name: "roll", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.4, action: Action::Roll },
    Scenario { name: "shot-wheel", canvas: 4096, layers: 2, seconds: 1.03, zoom_rel: 0.8, action: Action::Wheel(true) },
    Scenario { name: "shot-roll", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 2.4, action: Action::Shot(33.0, false, false) },
    Scenario { name: "shot-roll-far", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.6, action: Action::Shot(-71.0, true, false) },
    Scenario { name: "effect-zoom", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 6.0, action: Action::EffectZoom },
    Scenario { name: "effect-levels", canvas: 4096, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::EffectLevels },
    Scenario { name: "huge-effect-zoom", canvas: 16384, layers: 2, seconds: 8.0, zoom_rel: 1.0, action: Action::EffectZoom },
    Scenario { name: "stroke-unzoom", canvas: 12288, layers: 5, seconds: 3.6, zoom_rel: 1.0, action: Action::StrokeUnzoom },
    Scenario { name: "ui-layer-menu", canvas: 4096, layers: 4, seconds: 9.0, zoom_rel: 1.0, action: Action::LayerMenu },
    Scenario { name: "file-io", canvas: 4096, layers: 6, seconds: 2.0, zoom_rel: 1.0, action: Action::FileIo },
    Scenario { name: "file-io-huge", canvas: 16384, layers: 3, seconds: 2.5, zoom_rel: 1.0, action: Action::FileIo },
    Scenario { name: "shot-strokes-far", canvas: 4096, layers: 2, seconds: 1.6, zoom_rel: 0.45, action: Action::StrokeShot(140.0) },
    Scenario { name: "shot-strokes-near", canvas: 4096, layers: 2, seconds: 1.6, zoom_rel: 3.0, action: Action::StrokeShot(40.0) },
    Scenario { name: "shot-strokes-far-hard", canvas: 4096, layers: 2, seconds: 1.6, zoom_rel: 0.45, action: Action::StrokeShot(140.0) },
    Scenario { name: "shot-far-hard", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.31, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-fit", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 1.0, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-close", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 7.3, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-far", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.31, action: Action::Shot(0.0, false, false) },
    Scenario { name: "shot-mirror", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 2.2, action: Action::Shot(0.0, true, false) },
    Scenario { name: "shot-turn90", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 1.7, action: Action::Shot(90.0, false, false) },
    Scenario { name: "shot-turn270-flip", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 3.1, action: Action::Shot(270.0, false, true) },
    Scenario { name: "shot-turn180-both", canvas: 4096, layers: 2, seconds: 0.6, zoom_rel: 0.7, action: Action::Shot(180.0, true, true) },
    Scenario { name: "huge-static", canvas: 16384, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Static },
    Scenario { name: "huge-zoom", canvas: 16384, layers: 2, seconds: 5.0, zoom_rel: 1.0, action: Action::Zoom },
    Scenario { name: "huge-zoom-levels", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "huge-zoom-levels-warm", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevelsWarm },
    Scenario { name: "huge-zoom-levels-hard", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "huge-zoom-levels-hard-warm", canvas: 16384, layers: 2, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevelsWarm },
    Scenario { name: "huge6-zoom-levels", canvas: 16384, layers: 6, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "budget-zoom-levels", canvas: 12288, layers: 5, seconds: 8.0, zoom_rel: 1.0, action: Action::ZoomLevelsFull },
    Scenario { name: "over-budget-zoom-levels", canvas: 12288, layers: 6, seconds: 8.0, zoom_rel: 1.0, action: Action::ZoomLevelsFull },
    Scenario { name: "huge-pan", canvas: 16384, layers: 2, seconds: 3.0, zoom_rel: 3.0, action: Action::Pan },
    Scenario { name: "huge6-static", canvas: 16384, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Static },
    Scenario { name: "huge6-zoom", canvas: 16384, layers: 6, seconds: 4.0, zoom_rel: 1.0, action: Action::Zoom },
    Scenario { name: "huge6-stroke", canvas: 16384, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 900.0) },
    Scenario { name: "open-zoom", canvas: 4096, layers: 2, seconds: 4.0, zoom_rel: 1.0, action: Action::OpenZoom },
    Scenario { name: "big-edit", canvas: 4096, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::BigEdit },
    Scenario { name: "undo-zoom", canvas: 4096, layers: 3, seconds: 6.0, zoom_rel: 1.0, action: Action::UndoZoom },
    Scenario { name: "huge6-push", canvas: 16384, layers: 6, seconds: 12.0, zoom_rel: 1.0, action: Action::Push(false) },
    Scenario { name: "push", canvas: 4096, layers: 3, seconds: 8.0, zoom_rel: 1.0, action: Action::Push(false) },
    Scenario { name: "huge3-push-painted", canvas: 16384, layers: 3, seconds: 14.0, zoom_rel: 1.0, action: Action::Push(true) },
    Scenario { name: "huge6-undo-zoom", canvas: 16384, layers: 6, seconds: 9.0, zoom_rel: 1.0, action: Action::UndoZoom },
    Scenario { name: "huge6-big-edit", canvas: 16384, layers: 6, seconds: 3.0, zoom_rel: 1.0, action: Action::BigEdit },
    Scenario { name: "huge-stroke", canvas: 16384, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 900.0) },
    Scenario { name: "fx-blur", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[]) },
    Scenario { name: "fx-sharpen", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Sharpen, &[]) },
    Scenario { name: "fx-glow", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Glow, &[]) },
    Scenario { name: "fx-emboss", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Emboss, &[]) },
    Scenario { name: "fx-gradient-map", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::GradientMap, &[]) },
    Scenario { name: "fx-vignette", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Vignette, &[]) },
    Scenario { name: "fx-palette", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Palette, &[]) },
    Scenario { name: "fx-noise", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Noise, &[]) },
    Scenario { name: "fx-motion", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(3)), ("angle", Value::Num(33.0))]) },
    Scenario { name: "fx-bokeh", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(4))]) },
    Scenario { name: "fx-zoom", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(5))]) },
    Scenario { name: "fx-spin", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Blur, &[("technique", Value::Index(6))]) },
    Scenario { name: "fx-rgb-shift", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::RgbShift, &[]) },
    Scenario { name: "fx-normal-map", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::NormalMap, &[("smooth", Value::Num(4.0))]) },
    Scenario { name: "fx-line-art", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::LineArt, &[]) },
    Scenario { name: "fx-line-art-dog", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::LineArt, &[("method", Value::Index(1))]) },
    Scenario { name: "fx-erosion", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Erosion, &[("radius", Value::Num(8.0))]) },
    Scenario { name: "fx-gravity", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Gravity, &[("direction", Value::Num(67.0))]) },
    Scenario { name: "fx-dither-bayer", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Dither, &[("method", Value::Index(8)), ("palette", Value::Index(4))]) },
    Scenario { name: "fx-pixel-sort", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::PixelSort, &[("direction", Value::Num(33.0))]) },
    Scenario { name: "fx-distort", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Distort, &[]) },
    Scenario { name: "fx-ascii", canvas: 4096, layers: 2, seconds: 3.0, zoom_rel: 1.0, action: Action::EffectPreview(EffectKind::Ascii, &[("edges", Value::Index(1))]) },
    // Past what anyone does: where does it break?
    Scenario { name: "evil-monkey", canvas: 4096, layers: 6, seconds: 12.0, zoom_rel: 1.0, action: Action::Monkey(false) },
    Scenario { name: "evil-monkey-painted", canvas: 4096, layers: 6, seconds: 12.0, zoom_rel: 1.0, action: Action::Monkey(true) },
    Scenario { name: "evil-monkey-huge", canvas: 16384, layers: 4, seconds: 12.0, zoom_rel: 1.0, action: Action::Monkey(true) },
    Scenario { name: "evil-layers-pan", canvas: 4096, layers: 100, seconds: 3.0, zoom_rel: 2.5, action: Action::Pan },
    Scenario { name: "evil-layers-zoom", canvas: 4096, layers: 100, seconds: 6.0, zoom_rel: 1.0, action: Action::ZoomLevels },
    Scenario { name: "evil-layers-stroke", canvas: 4096, layers: 100, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Pen, 320.0) },
    Scenario { name: "evil-layers-edit", canvas: 4096, layers: 100, seconds: 3.0, zoom_rel: 1.0, action: Action::BigEdit },
    Scenario { name: "evil-layers-transform", canvas: 4096, layers: 100, seconds: 3.0, zoom_rel: 1.0, action: Action::Transform(true) },
    Scenario { name: "evil-huge-blend", canvas: 16384, layers: 3, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Blend, 3000.0) },
    Scenario { name: "evil-huge-eraser", canvas: 16384, layers: 3, seconds: 3.0, zoom_rel: 1.0, action: Action::Stroke(Tool::Eraser, 6000.0) },
    Scenario { name: "evil-huge-long", canvas: 16384, layers: 3, seconds: 8.0, zoom_rel: 1.0, action: Action::StrokeLong(Tool::Pen, 3000.0) },
    Scenario { name: "evil-huge-transform", canvas: 16384, layers: 3, seconds: 3.0, zoom_rel: 1.0, action: Action::Transform(true) },
];

impl Scenario {
    pub(super) fn is_shot(&self) -> bool {
        matches!(self.action, Action::Shot(..) | Action::StrokeShot(..) | Action::Wheel(true) | Action::StrokeUnzoom)
    }
    pub(super) fn is_ui(&self) -> bool {
        matches!(self.action, Action::LayerMenu)
    }
    pub(super) fn is_evil(&self) -> bool {
        self.name.starts_with("evil-")
    }
    pub(super) fn is_fx(&self) -> bool {
        matches!(self.action, Action::EffectPreview(..))
    }
    /// Can run uncapped: not a screenshot, UI probe or file test (those need real frames).
    pub(super) fn can_burst(&self) -> bool {
        !self.is_shot() && !self.is_ui() && !matches!(self.action, Action::FileIo)
    }
}

/// What the UI probes can do to the app's widgets outside the canvas (given by main.rs).
pub struct Ui {
    /// Open the layer panel as a click on its dock button does.
    pub open_layers: Box<dyn Fn()>,
    /// Open layer row `n`'s right-click menu (0 = top row); false when there is no such row.
    pub open_layer_menu: Box<dyn Fn(usize) -> bool>,
    /// Close the layer panel the way the pointer leaving it does (its own popdown).
    pub close_layers: Box<dyn Fn()>,
    /// Close every dock panel (Escape / a click outside).
    pub dismiss: Box<dyn Fn()>,
}

/// The scenarios of a group name, or None when it is not one.
pub(super) fn group(name: &str) -> Option<Vec<&'static Scenario>> {
    let all = SCENARIOS.iter();
    Some(match name {
        "full" | "1" | "all" => all.filter(|s| !s.is_shot() && !s.is_ui() && !s.is_evil()).collect(),
        "evil" => all.filter(|s| s.is_evil()).collect(),
        "quick" => all.filter(|s| s.canvas <= 4096 && !s.is_shot() && !s.is_ui() && !s.is_fx() && !s.is_evil()).collect(),
        "fx" => all.filter(|s| s.is_fx()).collect(),
        "io" => all.filter(|s| matches!(s.action, Action::FileIo)).collect(),
        "shots" => all.filter(|s| matches!(s.action, Action::Shot(..) | Action::StrokeShot(..) | Action::StrokeUnzoom)).collect(),
        "ui" => all.filter(|s| s.is_ui()).collect(),
        _ => return None,
    })
}

pub(super) const GROUPS: &str = "quick (<= 4096 px, no shots/ui/fx), full (all but shots/ui/evil), evil (past what anyone does; everything at random), io, shots, ui, fx (effect previews)";

/// `INKU_BENCH`'s scenarios: comma-separated groups, names and `prefix*` patterns, in order,
/// each scenario once. An unknown word is an error (exit 2), never a silent normal start.
pub(super) fn resolve(spec: &str) -> Result<Vec<&'static Scenario>, String> {
    let mut picked: Vec<&'static Scenario> = Vec::new();
    let mut unknown = Vec::new();
    for word in spec.split(',').map(str::trim).filter(|w| !w.is_empty()) {
        let found: Vec<&'static Scenario> = if let Some(g) = group(word) {
            g
        } else if let Some(prefix) = word.strip_suffix('*') {
            SCENARIOS.iter().filter(|s| s.name.starts_with(prefix)).collect()
        } else {
            SCENARIOS.iter().filter(|s| s.name == word).collect()
        };
        if found.is_empty() {
            unknown.push(word);
        }
        for s in found {
            if !picked.iter().any(|p| std::ptr::eq(*p, s)) {
                picked.push(s);
            }
        }
    }
    if !unknown.is_empty() {
        let near: Vec<&str> = unknown
            .iter()
            .flat_map(|u| SCENARIOS.iter().filter(move |s| s.name.contains(u) || edit_distance(u, s.name) <= 2).map(|s| s.name))
            .take(8)
            .collect();
        return Err(format!(
            "unknown scenario or group: {}{}\n(`INKU_BENCH=list` lists them; groups: {GROUPS})",
            unknown.join(", "),
            if near.is_empty() { String::new() } else { format!("; did you mean {}?", near.join(", ")) }
        ));
    }
    if picked.is_empty() {
        return Err("INKU_BENCH names no scenario".into());
    }
    Ok(picked)
}

/// Levenshtein distance (for "did you mean").
pub(super) fn edit_distance(a: &str, b: &str) -> usize {
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + (ca != *cb) as usize).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Rough wall time of a scenario, setup included (seconds): for the plan and the watchdog.
pub(super) fn estimate_s(s: &Scenario) -> f64 {
    let px = (s.canvas as f64 / 4096.0).powi(2) * s.layers as f64 / 2.0;
    let io = if matches!(s.action, Action::FileIo) { 4.0 * px } else { 0.0 };
    s.seconds * stretch() + WARMUP_S + 0.6 + 0.4 * px + io
}

/// The scenarios asked for by `INKU_BENCH`, if any.
pub fn requested() -> Option<Vec<&'static Scenario>> {
    let spec = std::env::var("INKU_BENCH").ok()?;
    let spec = spec.trim();
    if spec.is_empty() || spec == "0" {
        return None;
    }
    if spec == "list" {
        println!("groups: {GROUPS}\nscenarios (name, canvas, layers, seconds, zoom, what it does):");
        for s in SCENARIOS {
            println!("  {:<26} {:>5} px, {} layers, {:>4.1} s, zoom x{:<4}  {:?}", s.name, s.canvas, s.layers, s.seconds, s.zoom_rel, ActionName(s.action));
        }
        std::process::exit(0);
    }
    let picked = match resolve(spec) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("inku bench: {e}");
            std::process::exit(2);
        }
    };
    // INKU_BENCH_REPEAT=N: the whole list N times over (interleaved, so a slow patch of the
    // machine hits every scenario alike); the report ends with each scenario's median.
    let repeat = std::env::var("INKU_BENCH_REPEAT").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 20);
    let picked: Vec<&Scenario> = (0..repeat).flat_map(|_| picked.iter().copied()).collect();
    if env_on("INKU_BENCH_PLAN") {
        let total: f64 = picked.iter().map(|s| estimate_s(s)).sum();
        println!("{} scenario runs, about {:.0} s (x{repeat} repeat):", picked.len(), total);
        for s in picked.iter().take(picked.len() / repeat) {
            println!("  {:<26} ~{:>4.0} s  {:?}", s.name, estimate_s(s), ActionName(s.action));
        }
        std::process::exit(0);
    }
    Some(picked)
}

pub(super) struct ActionName(pub(super) Action);

impl std::fmt::Debug for ActionName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Action::Monkey(_) => write!(f, "everything at random"),
            Action::Static => write!(f, "static redraw"),
            Action::Hover => write!(f, "cursor hover"),
            Action::Pan => write!(f, "pan"),
            Action::Zoom => write!(f, "zoom sweep"),
            Action::ZoomLevels => write!(f, "zoom through every level"),
            Action::ZoomLevelsFull => write!(f, "zoom through every level, every tile painted"),
            Action::ZoomLevelsWarm => write!(f, "zoom through every level again (warm)"),
            Action::Wheel(false) => write!(f, "wheel zoom bursts, gliding"),
            Action::Wheel(true) => write!(f, "wheel zoom bursts, screenshot mid-glide"),
            Action::Stroke(tool, size) => write!(f, "{} strokes, {size:.0} px", tool.label()),
            Action::StrokeLong(tool, size) => write!(f, "{} one long stroke, {size:.0} px", tool.label()),
            Action::StrokeEdge(tool, size) => write!(f, "{} strokes across the canvas edge, {size:.0} px", tool.label()),
            Action::Ants => write!(f, "whole canvas selected: marching ants"),
            Action::Shot(angle, fx, fy) => write!(f, "screenshot, turned {angle:.0}°, mirrored {fx}/{fy}"),
            Action::PanFullscreen => write!(f, "pan, fullscreen"),
            Action::Transform(false) => write!(f, "transform drag"),
            Action::Transform(true) => write!(f, "transform drag of a lasso selection"),
            Action::Roll => write!(f, "free roll + pan"),
            Action::StrokeShot(size) => write!(f, "fixed strokes, {size:.0} px, then a screenshot"),
            Action::FileIo => write!(f, "frames right after the open"),
            Action::BigEdit => write!(f, "invert a whole layer, undo, redo"),
            Action::Push(_) => write!(f, "strokes while zooming/panning fast; strict checks at rest"),
            Action::UndoZoom => write!(f, "strokes, undo and redo, while zooming through the levels"),
            Action::OpenZoom => write!(f, "open a drawing every 2 s, zoom sweep"),
            Action::EffectZoom => write!(f, "gravity previews while wheel-zooming and panning"),
            Action::EffectLevels => write!(f, "gravity previews changed at another zoom level"),
            Action::EffectPreview(kind, settings) => write!(f, "{} previews back to back at fit {settings:?}", kind.name()),
            Action::StrokeUnzoom => write!(f, "a stroke while zooming far out: the canvas pen down = pen up"),
            Action::LayerMenu => write!(f, "UI: layer panel + row menu opened/closed, monitor screenshots"),
        }
    }
}
