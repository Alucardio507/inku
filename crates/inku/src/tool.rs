//! Tools and their settings as plain data (the dock picks and edits them)
//!
//! Tools are plain data. The dock (dock.rs) only picks a `Tool` and edits its `Settings`;
//! nothing else in the app needs to change.

use crate::brush::preset::BrushPreset;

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
    /// Everything the brush editor sets (see `brush::preset`).
    pub brush: BrushPreset,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { scale: 1.0, opacity: 1.0, brush: BrushPreset::default() }
    }
}

/// The three tools' initial settings. Keep this in one place so reset buttons and the on-disk
/// preferences use exactly the same defaults as a fresh canvas.
pub fn default_settings() -> [Settings; 3] {
    let mut settings = [Settings::default(); 3];
    for tool in [Tool::Pen, Tool::Eraser, Tool::Blend] {
        settings[tool.index()].brush = BrushPreset::for_tool(tool);
    }
    // A smudge at full strength drags colour in a hard-edged tube; most of the time a firm but
    // not total push looks better.
    settings[Tool::Blend.index()].opacity = 0.7;
    settings
}

/// The least opacity the user can pick (a slider that can reach 0 only makes invisible strokes).
pub const MIN_OPACITY: f64 = 0.01;

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn the_blend_tool_defaults_to_a_firm_but_not_total_push() {
        let d = default_settings()[Tool::Blend.index()];
        assert_eq!(d.opacity, 0.7);
        assert_eq!(d.brush.wet.kind, crate::brush::preset::SmudgeKind::Smear);
        assert_eq!(default_settings()[Tool::Pen.index()].opacity, 1.0);
    }
}
