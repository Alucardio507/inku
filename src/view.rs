//! Camera: screen = offset + sign * zoom * canvas, per axis.
//! `flip_x` / `flip_y` mirror the view (the document itself is never changed).
//! Offsets are kept on whole screen pixels so the nearest-neighbour pixel grid
//! never shimmers or blurs while panning.

// 1/16: the lowest zoom at which the tile mip chain is still exactly aligned (see doc.rs).
pub const MIN_ZOOM: f64 = 1.0 / 16.0;
pub const MAX_ZOOM: f64 = 64.0;

#[derive(Clone, Copy)]
pub struct View {
    pub zoom: f64,
    pub ox: f64,
    pub oy: f64,
    pub flip_x: bool,
    pub flip_y: bool,
}

impl View {
    pub fn new() -> Self {
        Self { zoom: 1.0, ox: 0.0, oy: 0.0, flip_x: false, flip_y: false }
    }

    /// Signed scale factors.
    pub fn sx(&self) -> f64 {
        if self.flip_x { -self.zoom } else { self.zoom }
    }
    pub fn sy(&self) -> f64 {
        if self.flip_y { -self.zoom } else { self.zoom }
    }

    pub fn to_canvas(&self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.ox) / self.sx(), (y - self.oy) / self.sy())
    }

    pub fn to_screen(&self, cx: f64, cy: f64) -> (f64, f64) {
        (self.ox + self.sx() * cx, self.oy + self.sy() * cy)
    }

    /// A canvas-space rectangle as a pixel-snapped, sorted screen rectangle
    /// (x0, y0, x1, y1). Neighbouring rectangles that share an edge share the
    /// exact same snapped edge, so tiles can never leave a gap or overlap.
    pub fn screen_rect(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> (f64, f64, f64, f64) {
        let (ax, ay) = self.to_screen(x0, y0);
        let (bx, by) = self.to_screen(x1, y1);
        (ax.min(bx).round(), ay.min(by).round(), ax.max(bx).round(), ay.max(by).round())
    }

    pub fn set_offset(&mut self, ox: f64, oy: f64) {
        self.ox = ox.round();
        self.oy = oy.round();
    }

    /// Zoom while keeping the canvas point under (px, py) fixed on screen.
    pub fn zoom_at(&mut self, px: f64, py: f64, factor: f64) {
        let (cx, cy) = self.to_canvas(px, py);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        self.set_offset(px - self.sx() * cx, py - self.sy() * cy);
    }

    pub fn center(&mut self, view_w: f64, view_h: f64, canvas_w: f64, canvas_h: f64) {
        self.set_offset(
            view_w * 0.5 - self.sx() * canvas_w * 0.5,
            view_h * 0.5 - self.sy() * canvas_h * 0.5,
        );
    }

    /// Mirror around the middle of the window, so what you were looking at stays put.
    pub fn toggle_flip(&mut self, horizontal: bool, view_w: f64, view_h: f64) {
        let (cx, cy) = self.to_canvas(view_w * 0.5, view_h * 0.5);
        if horizontal {
            self.flip_x = !self.flip_x;
        } else {
            self.flip_y = !self.flip_y;
        }
        self.set_offset(view_w * 0.5 - self.sx() * cx, view_h * 0.5 - self.sy() * cy);
    }
}
