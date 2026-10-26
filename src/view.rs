//! Camera: screen = canvas * zoom + offset.
//! Offsets are kept on whole screen pixels so the nearest-neighbour
//! pixel grid never shimmers or blurs while panning.

pub const MIN_ZOOM: f64 = 0.1;
pub const MAX_ZOOM: f64 = 64.0;

#[derive(Clone, Copy)]
pub struct View {
    pub zoom: f64,
    pub ox: f64,
    pub oy: f64,
}

impl View {
    pub fn new() -> Self {
        Self { zoom: 1.0, ox: 0.0, oy: 0.0 }
    }

    pub fn to_canvas(&self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.ox) / self.zoom, (y - self.oy) / self.zoom)
    }

    pub fn set_offset(&mut self, ox: f64, oy: f64) {
        self.ox = ox.round();
        self.oy = oy.round();
    }

    /// Zoom while keeping the canvas point under (px, py) fixed on screen.
    pub fn zoom_at(&mut self, px: f64, py: f64, factor: f64) {
        let (cx, cy) = self.to_canvas(px, py);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        self.set_offset(px - cx * self.zoom, py - cy * self.zoom);
    }

    pub fn center(&mut self, view_w: f64, view_h: f64, canvas_w: f64, canvas_h: f64) {
        self.set_offset(
            (view_w - canvas_w * self.zoom) * 0.5,
            (view_h - canvas_h * self.zoom) * 0.5,
        );
    }
}
