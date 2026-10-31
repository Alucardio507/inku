//! Tools are plain data. A future toolbar only has to pick a `Tool`;
//! nothing else in the app needs to change.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Pen,
    Eraser,
}

impl Tool {
    /// Slot for per-tool settings (brush size scale).
    pub fn index(self) -> usize {
        match self {
            Tool::Pen => 0,
            Tool::Eraser => 1,
        }
    }
}

/// Range of the Ctrl+scroll brush size multiplier.
pub const MIN_SCALE: f64 = 0.1;
pub const MAX_SCALE: f64 = 10.0;

/// Premultiplied RGBA pixel as stored in tiles (byte order R,G,B,A in memory,
/// whatever the CPU endianness, which is what GDK's R8G8B8A8_PREMULTIPLIED expects).
pub const fn pixel(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_ne_bytes([r, g, b, a])
}

/// How a tool turns pressure into marks on the canvas.
#[derive(Clone, Copy)]
pub struct Style {
    pub min_width: f64,
    pub max_width: f64,
    /// Size used by the mouse, and shown by the cursor when no pressure is applied.
    pub default_width: f64,
    pub gamma: f64,
    /// The brush writes this exact pixel value (opaque ink, or 0 = transparent
    /// for the eraser; the white paper underneath shows through).
    pub pixel: u32,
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
            },
            Tool::Eraser => Style {
                min_width: 6.0,
                max_width: 40.0,
                default_width: 16.0,
                gamma: 0.9,
                pixel: 0,
            },
        }
    }
}

impl Style {
    /// Same brush, every size multiplied by `k` (the Ctrl+scroll brush size).
    pub fn scaled(self, k: f64) -> Style {
        Style {
            min_width: self.min_width * k,
            max_width: self.max_width * k,
            default_width: self.default_width * k,
            ..self
        }
    }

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
pub fn brush_px(width: f64) -> i32 {
    (width.round() as i32).max(1)
}
