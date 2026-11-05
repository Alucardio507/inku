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
    /// Screen (device) pixels per logical pixel of the window: 1.0 normally, 2.0 on a 200%
    /// screen, 1.25 on a 125% one. Edges are snapped to *device* pixels: a whole logical pixel
    /// is the middle of a device pixel on a fractional-scale screen, and tiles clipped there
    /// show a faint seam.
    pub dpi: f64,
}

impl View {
    pub fn new(canvas_w: f64, canvas_h: f64) -> Self {
        let mut v = Self { zoom: 1.0, ox: 0.0, oy: 0.0, flip_x: false, flip_y: false, min_zoom: 0.0, dpi: 1.0 };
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
    /// (x0, y0, x1, y1), in logical window coordinates but with every edge on a whole *device*
    /// pixel. Neighbouring rectangles that share an edge share the exact same snapped edge,
    /// so tiles can never leave a gap or overlap, at any screen scale.
    pub fn screen_rect(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> (f64, f64, f64, f64) {
        let (ax, ay) = self.to_screen(x0, y0);
        let (bx, by) = self.to_screen(x1, y1);
        let snap = |v: f64| (v * self.dpi).round() / self.dpi;
        (snap(ax.min(bx)), snap(ay.min(by)), snap(ax.max(bx)), snap(ay.max(by)))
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Tile edges must sit on whole device pixels at every screen scale (else the edge pixel is
    /// half covered by each neighbour and the paper shows through as a seam), and two
    /// neighbouring tiles must share the very same edge.
    #[test]
    fn tile_edges_are_whole_device_pixels_at_any_scale() {
        let whole = |x: f64, dpi: f64| (x * dpi - (x * dpi).round()).abs() < 1e-6;
        for dpi in [1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0] {
            for zoom in [0.37, 1.0, 2.5, 7.3] {
                for (ox, flip) in [(0.0, false), (13.0, false), (-101.0, true), (7.0, true)] {
                    let mut v = View::new(4096.0, 4096.0);
                    v.dpi = dpi;
                    v.zoom = zoom;
                    v.ox = ox;
                    v.oy = ox + 3.0;
                    v.flip_x = flip;
                    v.flip_y = flip;
                    for t in 0..15 {
                        let (c0, c1, c2) = ((t * 256) as f64, ((t + 1) * 256) as f64, ((t + 2) * 256) as f64);
                        let a = v.screen_rect(c0, c0, c1, c1);
                        let b = v.screen_rect(c1, c1, c2, c2);
                        for e in [a.0, a.1, a.2, a.3] {
                            assert!(whole(e, dpi), "dpi {dpi} zoom {zoom} ox {ox}: edge {e}");
                        }
                        // The shared edge is the same number for both tiles.
                        if flip {
                            assert_eq!((a.0, a.1), (b.2, b.3));
                        } else {
                            assert_eq!((a.2, a.3), (b.0, b.1));
                        }
                    }
                }
            }
        }
    }
}
