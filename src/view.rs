//! Camera: screen = offset + sign * zoom * canvas, per axis.
//! `flip_x` / `flip_y` mirror the view (the document itself is never changed).
//! Offsets are kept on whole screen pixels so the nearest-neighbour pixel grid
//! never shimmers or blurs while panning.

/// Zoom is "screen pixels per canvas pixel". The most you can zoom in is the same for every
/// canvas; the most you can zoom out is *relative to the canvas*: the longer side may shrink
/// to this many screen pixels, whether the canvas is 512 or 16384 pixels wide.
pub const MAX_ZOOM: f64 = 64.0;
pub const MIN_CANVAS_EXTENT: f64 = 64.0;

#[derive(Clone, Copy)]
pub struct View {
    pub zoom: f64,
    pub ox: f64,
    pub oy: f64,
    pub flip_x: bool,
    pub flip_y: bool,
    /// Lowest allowed zoom for the current canvas (see `MIN_CANVAS_EXTENT`).
    pub min_zoom: f64,
}

impl View {
    pub fn new(canvas_w: f64, canvas_h: f64) -> Self {
        let mut v = Self { zoom: 1.0, ox: 0.0, oy: 0.0, flip_x: false, flip_y: false, min_zoom: 0.0 };
        v.set_canvas(canvas_w, canvas_h);
        v
    }

    /// Tell the camera how big the canvas is: that sets how far out it may zoom.
    pub fn set_canvas(&mut self, canvas_w: f64, canvas_h: f64) {
        self.min_zoom = (MIN_CANVAS_EXTENT / canvas_w.max(canvas_h).max(1.0)).min(MAX_ZOOM);
        self.zoom = self.zoom.clamp(self.min_zoom, MAX_ZOOM);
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
        self.zoom = (self.zoom * factor).clamp(self.min_zoom, MAX_ZOOM);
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
