//! A stroke in progress. Each input sample becomes a snapped square; the area
//! swept between consecutive squares is filled exactly (see raster.rs), so the
//! line follows every hardware sample with no smoothing, no lag and no gaps. Only the newly
//! swept pixels are written, so cost depends on how far the brush moved, not on its size.

use crate::{
    doc::Doc,
    raster::IRect,
    tool::{brush_px, Style},
};

pub struct Stroke {
    style: Style,
    last: Option<IRect>,
}

impl Stroke {
    /// `style` is fixed for the whole stroke (the tool's style at its current brush size).
    pub fn new(style: Style) -> Self {
        Self { style, last: None }
    }

    pub fn style(&self) -> Style {
        self.style
    }

    /// Add one sample (canvas-space position, raw pressure 0..1).
    pub fn add(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        let st = self.style;
        let ink = st.ink();
        let r = IRect::square(x, y, brush_px(st.width(pressure)));
        match self.last {
            None => doc.fill_rect(r, ink),
            Some(prev) if prev == r => return, // would change nothing
            Some(prev) => doc.extend_hull(prev, r, ink), // `prev` is already on the canvas
        }
        self.last = Some(r);
    }
}
