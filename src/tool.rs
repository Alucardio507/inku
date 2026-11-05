//! Tools are plain data. The dock (dock.rs) only picks a `Tool` and edits its `Settings`;
//! nothing else in the app needs to change.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Pen,
    Eraser,
}

impl Tool {
    /// Slot for per-tool settings (`Settings`).
    pub fn index(self) -> usize {
        match self {
            Tool::Pen => 0,
            Tool::Eraser => 1,
        }
    }

    /// The name the user sees.
    pub fn label(self) -> &'static str {
        match self {
            Tool::Pen => "Brush",
            Tool::Eraser => "Eraser",
        }
    }
}

/// What the user can change about a tool (dock sliders, `[` `]`, Ctrl+scroll). Every tool has
/// its own copy, so the brush and the eraser remember their own size and opacity. A new
/// per-tool knob (hardness, flow, ...) is a new field here and one more row in the dock.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Brush size multiplier: 1.0 is the tool's default width.
    pub scale: f64,
    /// 0..=1: how much of the ink (or of the erasing) one stroke applies.
    pub opacity: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings { scale: 1.0, opacity: 1.0 }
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
}

impl Ink {
    pub const fn solid(pixel: u32) -> Self {
        Ink { pixel, alpha: 255 }
    }

    pub fn is_solid(self) -> bool {
        self.alpha == 255
    }

    /// The pixel that painting this ink over `under` leaves. The eraser's ink is the blank
    /// pixel 0, so "weak eraser" fades what is under it towards paper by the same formula.
    #[inline]
    pub fn over(self, under: u32) -> u32 {
        if self.alpha == 255 { self.pixel } else { mix(under, self.pixel, self.alpha as u32) }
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
    /// The brush writes this exact pixel value (opaque ink, or 0 = transparent
    /// for the eraser; the white paper underneath shows through).
    pub pixel: u32,
    /// How strongly a stroke applies `pixel`: 255 = fully (the user's opacity setting).
    pub alpha: u8,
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
            },
            Tool::Eraser => Style {
                min_width: 6.0,
                max_width: 40.0,
                default_width: 16.0,
                gamma: 0.9,
                pixel: 0,
                alpha: 255,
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

    /// What this brush paints.
    pub fn ink(&self) -> Ink {
        Ink { pixel: self.pixel, alpha: self.alpha }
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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(Ink { pixel: ink, alpha: 0 }.over(under), under);
        // Half-strength ink over blank paper is half-covered paper (premultiplied).
        let half = Ink { pixel: ink, alpha: 128 }.over(0).to_ne_bytes();
        assert_eq!(half[3], 128);
        // Half-strength eraser over solid ink halves its coverage.
        let eased = Ink { pixel: 0, alpha: 128 }.over(ink).to_ne_bytes();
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
}
