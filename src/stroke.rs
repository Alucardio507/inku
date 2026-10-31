//! A stroke in progress. Each input sample becomes a snapped square; the area
//! swept between consecutive squares is filled exactly (see raster.rs), so the
//! line follows every hardware sample with no smoothing, no lag and no gaps.

use crate::{
    doc::Doc,
    raster::IRect,
    tool::{brush_px, Tool},
};

pub struct Stroke {
    tool: Tool,
    last: Option<IRect>,
}

impl Stroke {
    pub fn new(tool: Tool) -> Self {
        Self { tool, last: None }
    }

    pub fn tool(&self) -> Tool {
        self.tool
    }

    /// Add one sample (canvas-space position, raw pressure 0..1).
    pub fn add(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        let st = self.tool.style();
        let r = IRect::square(x, y, brush_px(st.width(pressure)));
        match self.last {
            None => doc.fill_rect(r, st.pixel),
            Some(prev) if prev == r => return, // would change nothing
            Some(prev) => doc.fill_hull(prev, r, st.pixel),
        }
        self.last = Some(r);
    }
}
