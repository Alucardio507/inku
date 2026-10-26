//! Tools are plain data. A future toolbar only has to pick a `Tool`;
//! nothing else in the app needs to change.

use gtk4::cairo;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Pen,
    Eraser,
}

/// How a tool turns pressure into marks on the canvas.
#[derive(Clone, Copy)]
pub struct Style {
    pub min_width: f64,
    pub max_width: f64,
    /// Size used by the mouse, and shown by the cursor when no pressure is applied.
    pub default_width: f64,
    pub gamma: f64,
    pub color: (f64, f64, f64),
    pub operator: cairo::Operator,
}

impl Tool {
    pub fn style(self) -> Style {
        match self {
            Tool::Pen => Style {
                min_width: 1.0,
                max_width: 20.0,
                default_width: 8.0,
                gamma: 1.4,
                color: (0.07, 0.07, 0.08),
                operator: cairo::Operator::Over,
            },
            // Clear punches transparent holes in the ink layer; the white
            // paper underneath shows through.
            Tool::Eraser => Style {
                min_width: 6.0,
                max_width: 40.0,
                default_width: 16.0,
                gamma: 0.9,
                color: (0.0, 0.0, 0.0),
                operator: cairo::Operator::Clear,
            },
        }
    }
}

impl Style {
    pub fn width(&self, pressure: f64) -> f64 {
        self.min_width + (self.max_width - self.min_width) * pressure.clamp(0.0, 1.0).powf(self.gamma)
    }

    /// The pressure that produces `default_width` (so mouse strokes match the idle cursor).
    pub fn default_pressure(&self) -> f64 {
        ((self.default_width - self.min_width) / (self.max_width - self.min_width))
            .clamp(0.0, 1.0)
            .powf(1.0 / self.gamma)
    }
}

/// The brush is a whole-pixel square; strokes and cursor both use this.
pub fn brush_px(width: f64) -> f64 {
    width.round().max(1.0)
}
