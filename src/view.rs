//! Camera: screen = offset + R(angle) * diag(fx, fy) * zoom * canvas, with fx / fy = -1 when
//! the view is mirrored on that axis. `flip_x` / `flip_y` mirror the view and `angle` rolls it
//! (the document itself is never changed). The mirror is applied to the canvas *before* the
//! roll, so a positive angle always turns the picture clockwise on screen, mirrored or not.
//! Offsets are kept on whole screen pixels so the pixel grid never shimmers or blurs while
//! panning.

/// Zoom is "screen pixels per canvas pixel". The most you can zoom in is the same for every
/// canvas; the most you can zoom out is *relative to the canvas*: the longer side may shrink
/// to this many screen pixels, whether the canvas is 512 or 16384 pixels wide.
pub const MAX_ZOOM: f64 = 64.0;
pub const MIN_CANVAS_EXTENT: f64 = 64.0;
/// Rolling sticks to a cardinal direction (0, 90, 180, 270 degrees) within this many degrees
/// of it: the wheel can move on without the picture moving, then lets go smoothly.
pub const ROLL_SNAP: f64 = 6.0;
/// Wheel zoom and roll glide to where they are going instead of jumping: the shown camera
/// closes this fraction-per-second of the remaining way exponentially (time constant in
/// seconds). Short enough that the view never lags the hand; long enough for the eye to follow.
pub const GLIDE_TAU: f64 = 0.032;

/// Roll angle (degrees, any value) -> what is shown: exactly a multiple of 90 inside the snap
/// zone around it, and a continuous curve outside it (the angles in between are squeezed into
/// the rest of the quarter turn, so nothing jumps when the wheel leaves the snap).
pub fn snap_angle(raw: f64) -> f64 {
    let n = (raw / 90.0).round();
    let d = raw - n * 90.0; // -45..=45
    let shown = if d.abs() <= ROLL_SNAP {
        n * 90.0
    } else {
        n * 90.0 + d.signum() * (d.abs() - ROLL_SNAP) * 45.0 / (45.0 - ROLL_SNAP)
    };
    shown.rem_euclid(360.0)
}

#[derive(Clone, Copy)]
pub struct View {
    pub zoom: f64,
    pub ox: f64,
    pub oy: f64,
    pub flip_x: bool,
    pub flip_y: bool,
    /// Roll in degrees, 0..360, clockwise on screen. Exactly a multiple of 90 when snapped.
    pub angle: f64,
    /// What the wheel has accumulated, before snapping (`angle` is derived from it).
    roll_raw: f64,
    /// Lowest allowed zoom for the current canvas (see `MIN_CANVAS_EXTENT`).
    pub min_zoom: f64,
    /// Screen (device) pixels per logical pixel of the window: 1.0 normally, 2.0 on a 200%
    /// screen, 1.25 on a 125% one. Edges are snapped to *device* pixels: a whole logical pixel
    /// is the middle of a device pixel on a fractional-scale screen, and tiles clipped there
    /// show a faint seam.
    pub dpi: f64,
    /// Where the camera is going while it glides (see `glide_from`); the fields above are what
    /// is on screen meanwhile.
    glide: Option<Glide>,
}

/// The camera a glide ends on, exactly; the canvas point (cx, cy) that stays at screen point
/// (px, py) all the way there; and the frame time of its last step (0 = not stepped).
#[derive(Clone, Copy)]
struct Glide {
    zoom: f64,
    angle: f64,
    ox: f64,
    oy: f64,
    pivot: (f64, f64, f64, f64),
    last_us: i64,
}

impl View {
    pub fn new(canvas_w: f64, canvas_h: f64) -> Self {
        let mut v = Self { zoom: 1.0, ox: 0.0, oy: 0.0, flip_x: false, flip_y: false, angle: 0.0, roll_raw: 0.0, min_zoom: 0.0, dpi: 1.0, glide: None };
        v.set_canvas(canvas_w, canvas_h);
        v
    }

    /// Tell the camera how big the canvas is: that sets how far out it may zoom.
    pub fn set_canvas(&mut self, canvas_w: f64, canvas_h: f64) {
        self.settle();
        self.min_zoom = (MIN_CANVAS_EXTENT / canvas_w.max(canvas_h).max(1.0)).min(MAX_ZOOM);
        self.zoom = self.zoom.clamp(self.min_zoom, MAX_ZOOM);
    }

    /// Signed scale factors (the mirror folded into the zoom).
    pub fn sx(&self) -> f64 {
        if self.flip_x { -self.zoom } else { self.zoom }
    }
    pub fn sy(&self) -> f64 {
        if self.flip_y { -self.zoom } else { self.zoom }
    }

    /// The roll as a number of exact quarter turns (0..4), if it is one.
    fn quarter(&self) -> Option<i32> {
        (self.angle.rem_euclid(90.0) == 0.0).then(|| ((self.angle / 90.0).round() as i32).rem_euclid(4))
    }

    /// The view is turned by a multiple of 90 degrees: canvas edges stay horizontal and
    /// vertical on screen, so tiles can be snapped to whole device pixels.
    pub fn is_axis_aligned(&self) -> bool {
        self.quarter().is_some()
    }

    /// (cos, sin) of the roll; exact (0, 1, -1) for the quarter turns.
    pub fn cos_sin(&self) -> (f64, f64) {
        match self.quarter() {
            Some(0) => (1.0, 0.0),
            Some(1) => (0.0, 1.0),
            Some(2) => (-1.0, 0.0),
            Some(_) => (0.0, -1.0),
            None => {
                let a = self.angle.to_radians();
                (a.cos(), a.sin())
            }
        }
    }

    /// The linear part of the camera: a canvas vector as a screen vector (no offset).
    pub fn lin(&self, cx: f64, cy: f64) -> (f64, f64) {
        let (c, s) = self.cos_sin();
        let (x, y) = (self.sx() * cx, self.sy() * cy);
        (c * x - s * y, s * x + c * y)
    }

    pub fn to_canvas(&self, x: f64, y: f64) -> (f64, f64) {
        let (c, s) = self.cos_sin();
        let (dx, dy) = (x - self.ox, y - self.oy);
        ((c * dx + s * dy) / self.sx(), (-s * dx + c * dy) / self.sy())
    }

    pub fn to_screen(&self, cx: f64, cy: f64) -> (f64, f64) {
        let (lx, ly) = self.lin(cx, cy);
        (self.ox + lx, self.oy + ly)
    }

    /// A canvas-space rectangle as a pixel-snapped, sorted screen rectangle
    /// (x0, y0, x1, y1), in logical window coordinates but with every edge on a whole *device*
    /// pixel. Neighbouring rectangles that share an edge share the exact same snapped edge,
    /// so tiles can never leave a gap or overlap, at any screen scale. Only a true rectangle
    /// on screen when `is_axis_aligned`; otherwise it is the bounding box.
    pub fn screen_rect(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> (f64, f64, f64, f64) {
        let (ax, ay) = self.to_screen(x0, y0);
        let (bx, by) = self.to_screen(x1, y1);
        let snap = |v: f64| (v * self.dpi).round() / self.dpi;
        (snap(ax.min(bx)), snap(ay.min(by)), snap(ax.max(bx)), snap(ay.max(by)))
    }

    /// Where a tile lands on screen, for upright (`is_axis_aligned`) views: its canvas rectangle
    /// `c0..c1` snapped (`screen_rect`), and the rectangle its texture is drawn over (a square of
    /// `tex_side` canvas pixels from `tex0`: the tile plus its gutter). The texture is mapped to
    /// the screen, then stretched by exactly as much as the snapping stretched the tile, so the
    /// picture is continuous across every tile border whatever the zoom is (the gutter lands on
    /// whichever side the roll and the mirror put it). Both as `[x0, y0, x1, y1]`; `None` when
    /// the tile covers no pixel.
    pub fn snap_with_texture(&self, c0: (f64, f64), c1: (f64, f64), tex0: (f64, f64), tex_side: f64) -> Option<([f64; 4], [f64; 4])> {
        let (sx0, sy0, sx1, sy1) = self.screen_rect(c0.0, c0.1, c1.0, c1.1);
        if sx1 <= sx0 || sy1 <= sy0 {
            return None;
        }
        let ((ua, va), (ub, vb)) = (self.to_screen(c0.0, c0.1), self.to_screen(c1.0, c1.1));
        let (ux0, ux1, uy0, uy1) = (ua.min(ub), ua.max(ub), va.min(vb), va.max(vb));
        if ux1 <= ux0 || uy1 <= uy0 {
            return None;
        }
        let (kx, ky) = ((sx1 - sx0) / (ux1 - ux0), (sy1 - sy0) / (uy1 - uy0));
        let (qa, qb) = (self.to_screen(tex0.0, tex0.1), self.to_screen(tex0.0 + tex_side, tex0.1 + tex_side));
        let qx0 = sx0 + (qa.0.min(qb.0) - ux0) * kx;
        let qx1 = sx0 + (qa.0.max(qb.0) - ux0) * kx;
        let qy0 = sy0 + (qa.1.min(qb.1) - uy0) * ky;
        let qy1 = sy0 + (qa.1.max(qb.1) - uy0) * ky;
        Some(([sx0, sy0, sx1, sy1], [qx0, qy0, qx1, qy1]))
    }

    pub fn set_offset(&mut self, ox: f64, oy: f64) {
        self.ox = ox.round();
        self.oy = oy.round();
    }

    /// Put the canvas point `(cx, cy)` at screen point `(px, py)`.
    pub fn pin(&mut self, cx: f64, cy: f64, px: f64, py: f64) {
        let (lx, ly) = self.lin(cx, cy);
        self.set_offset(px - lx, py - ly);
    }

    /// Zoom while keeping the canvas point under (px, py) fixed on screen.
    pub fn zoom_at(&mut self, px: f64, py: f64, factor: f64) {
        let (cx, cy) = self.to_canvas(px, py);
        self.zoom = (self.zoom * factor).clamp(self.min_zoom, MAX_ZOOM);
        self.pin(cx, cy, px, py);
    }

    /// Set the roll directly (no snapping): the wheel's accumulator follows.
    pub fn set_angle(&mut self, degrees: f64) {
        self.settle();
        self.angle = degrees.rem_euclid(360.0);
        self.roll_raw = self.angle;
    }

    /// Roll by `delta` degrees (positive = clockwise) around the screen point (px, py), which
    /// stays where it is. Near a cardinal direction the picture stops dead on it.
    pub fn roll_by(&mut self, delta: f64, px: f64, py: f64) {
        let (cx, cy) = self.to_canvas(px, py);
        self.roll_raw = (self.roll_raw + delta).rem_euclid(360.0);
        self.angle = snap_angle(self.roll_raw);
        self.pin(cx, cy, px, py);
    }

    /// The camera as it will be once any glide has ended.
    pub fn target(&self) -> View {
        let mut v = *self;
        v.settle();
        v
    }

    /// End any glide now, on its exact destination.
    pub fn settle(&mut self) {
        if let Some(g) = self.glide.take() {
            (self.zoom, self.angle, self.ox, self.oy) = (g.zoom, g.angle, g.ox, g.oy);
        }
    }

    /// Change the camera with `change` exactly as if it were instant (on top of where any
    /// running glide is going), but show it gliding there from what is on screen now.
    pub fn glide(&mut self, change: impl FnOnce(&mut View)) {
        let shown = *self;
        self.settle();
        change(self);
        self.glide_from(shown);
    }

    /// The camera was just changed (settled, then moved instantly) from `shown`, which is what
    /// is still on screen: put `shown` back on screen and glide from it to the new camera.
    ///
    /// The glide turns and scales around the one point that the change from `shown` to the new
    /// camera leaves in place (for a wheel zoom: the point under the cursor). It is found once,
    /// here, from the exact cameras at both ends, so it cannot wander while gliding.
    pub fn glide_from(&mut self, shown: View) {
        if (shown.flip_x, shown.flip_y) != (self.flip_x, self.flip_y) {
            return; // (mirrors do not glide)
        }
        // The canvas point c with o + L c = o' + L' c.
        let (a, b) = (shown.lin(1.0, 0.0), shown.lin(0.0, 1.0));
        let (ga, gb) = (self.lin(1.0, 0.0), self.lin(0.0, 1.0));
        let (m00, m01, m10, m11) = (a.0 - ga.0, b.0 - gb.0, a.1 - ga.1, b.1 - gb.1);
        let det = m00 * m11 - m01 * m10;
        if det.abs() <= 1e-9 * self.zoom * self.zoom {
            return; // nothing turns or scales: no glide, it is just there
        }
        let (rx, ry) = (self.ox - shown.ox, self.oy - shown.oy);
        let (cx, cy) = ((m11 * rx - m01 * ry) / det, (m00 * ry - m10 * rx) / det);
        let (px, py) = shown.to_screen(cx, cy);
        let last_us = shown.glide.map_or(0, |g| g.last_us);
        self.glide = Some(Glide { zoom: self.zoom, angle: self.angle, ox: self.ox, oy: self.oy, pivot: (cx, cy, px, py), last_us });
        (self.zoom, self.angle, self.ox, self.oy) = (shown.zoom, shown.angle, shown.ox, shown.oy);
    }

    /// Is the camera gliding? (Its offset is then not on whole pixels, and the picture should
    /// be drawn as one piece rather than as pixel-snapped tiles.)
    pub fn gliding(&self) -> bool {
        self.glide.is_some()
    }

    /// Advance a glide to frame time `now_us`. `reach` is how far (screen pixels) the farthest
    /// visible point can be from the pivot; once what is left would move it by under a quarter
    /// pixel, the camera lands exactly on its destination. Returns whether it is still gliding.
    ///
    /// Zoom (in log space) and roll ease out together around the glide's fixed pivot. The
    /// offset follows from the pivot and is not rounded meanwhile: rounding it every frame
    /// would shake the picture by up to half a pixel against the zoom.
    pub fn step(&mut self, now_us: i64, reach: f64) -> bool {
        let Some(mut g) = self.glide else { return false };
        let dt = if g.last_us == 0 { 1.0 / 240.0 } else { ((now_us - g.last_us) as f64 * 1e-6).clamp(0.0, 0.05) };
        g.last_us = now_us;
        let dl = (g.zoom / self.zoom).ln();
        let da = (g.angle - self.angle + 540.0).rem_euclid(360.0) - 180.0;
        if (dl.abs() + da.abs().to_radians()) * reach < 0.25 {
            self.settle();
            return false;
        }
        let k = 1.0 - (-dt / GLIDE_TAU).exp();
        self.zoom *= (dl * k).exp();
        if da != 0.0 {
            self.angle = (self.angle + da * k).rem_euclid(360.0);
        }
        let (cx, cy, px, py) = g.pivot;
        let (lx, ly) = self.lin(cx, cy);
        (self.ox, self.oy) = (px - lx, py - ly);
        self.glide = Some(g);
        true
    }

    pub fn center(&mut self, view_w: f64, view_h: f64, canvas_w: f64, canvas_h: f64) {
        self.pin(canvas_w * 0.5, canvas_h * 0.5, view_w * 0.5, view_h * 0.5);
    }

    /// Mirror the screen across the vertical (`horizontal`) or horizontal line through the screen
    /// point (px, py): what is under that point stays under it, everything else swaps sides of
    /// it. (With the pointer there, the picture folds over the cursor instead of the window's
    /// middle, which is what keeps you oriented.)
    /// A mirror of the *screen* across a vertical or horizontal line turns a roll of `a`
    /// into `-a`, which is what makes it a flip of one canvas axis plus a negated roll here.
    pub fn toggle_flip(&mut self, horizontal: bool, px: f64, py: f64) {
        self.settle();
        let (cx, cy) = self.to_canvas(px, py);
        if horizontal {
            self.flip_x = !self.flip_x;
        } else {
            self.flip_y = !self.flip_y;
        }
        self.angle = (-self.angle).rem_euclid(360.0);
        self.roll_raw = (-self.roll_raw).rem_euclid(360.0);
        self.pin(cx, cy, px, py);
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

    /// A glide shows the way there but lands exactly where the instant change would have,
    /// and the canvas point under the cursor stays under it (to within the whole-pixel offset)
    /// the whole way, also when the wheel moves again mid-glide.
    #[test]
    fn glides_land_exactly_and_keep_the_cursor_point() {
        for angle in [0.0, 30.0, 90.0] {
            let mut v = View::new(4000.0, 3000.0);
            v.set_angle(angle);
            v.set_offset(100.0, 50.0);
            let mut instant = v;
            let (px, py) = (640.0, 410.0);
            let mut t = 1_000_000;
            for notch in 0..3 {
                v.glide(|v| v.zoom_at(px, py, 1.25));
                instant.zoom_at(px, py, 1.25);
                let under = v.target().to_canvas(px, py);
                for _ in 0..notch * 3 {
                    t += 4_167;
                    assert!(v.step(t, 2000.0));
                    let (x, y) = v.to_screen(under.0, under.1);
                    assert!((x - px).abs() <= 1.0 && (y - py).abs() <= 1.0, "angle {angle}: ({x}, {y})");
                }
            }
            v.glide(|v| v.roll_by(20.0, 500.0, 400.0));
            instant.roll_by(20.0, 500.0, 400.0);
            let mut frames = 0;
            while v.step(t, 2000.0) {
                t += 4_167;
                frames += 1;
                assert!(frames < 240, "a glide must end");
            }
            assert!(frames > 5, "it glides ({frames} frames)");
            assert_eq!((v.zoom, v.angle, v.ox, v.oy), (instant.zoom, instant.angle, instant.ox, instant.oy));
        }
    }

    #[test]
    fn roll_snaps_to_cardinals_and_never_jumps() {
        for k in 0..4 {
            let c = k as f64 * 90.0;
            for d in [-ROLL_SNAP, -3.0, 0.0, 2.0, ROLL_SNAP] {
                assert_eq!(snap_angle(c + d), c, "{c} {d}");
            }
        }
        // Continuous and increasing everywhere else (1/10 degree steps).
        let mut prev = snap_angle(0.0);
        for i in 1..3600 {
            let mut a = snap_angle(i as f64 / 10.0);
            if a < prev - 180.0 {
                a += 360.0; // came round the full circle
            }
            assert!(a >= prev && a - prev < 0.5, "{i}: {prev} -> {a}");
            prev = a;
        }
        assert!((snap_angle(45.0) - 45.0).abs() < 1e-9);
    }

    #[test]
    fn roll_keeps_the_pivot_and_roundtrips_points() {
        for flip in [false, true] {
            for angle in [0.0, 17.0, 90.0, 135.0, 270.0] {
                let mut v = View::new(1000.0, 800.0);
                v.zoom = 1.7;
                v.flip_x = flip;
                v.ox = 120.0;
                v.oy = -40.0;
                v.set_angle(angle);
                let (cx, cy) = v.to_canvas(300.0, 200.0);
                let (sx, sy) = v.to_screen(cx, cy);
                assert!((sx - 300.0).abs() < 1e-9 && (sy - 200.0).abs() < 1e-9);
                let before = v.to_canvas(500.0, 400.0);
                v.roll_by(37.0, 500.0, 400.0);
                let after = v.to_canvas(500.0, 400.0);
                // Offsets are whole pixels, so the pivot stays put to within that.
                assert!((before.0 - after.0).abs() * v.zoom <= 1.0 && (before.1 - after.1).abs() * v.zoom <= 1.0);
            }
        }
    }

    #[test]
    fn mirroring_the_screen_keeps_the_picture_and_turns_the_roll_around() {
        let mut v = View::new(1000.0, 800.0);
        v.zoom = 2.0;
        v.set_angle(30.0);
        v.set_offset(300.0, 100.0);
        let p = v.to_screen(123.0, 456.0);
        v.toggle_flip(true, 400.0, 300.0);
        // The point is where the mirrored screen says it should be: (800 - x, y), give or
        // take the whole-pixel rounding of the offset.
        let q = v.to_screen(123.0, 456.0);
        assert!((q.0 - (800.0 - p.0)).abs() <= 1.0 && (q.1 - p.1).abs() <= 1.0, "{p:?} {q:?}");
        assert!((v.angle - 330.0).abs() < 1e-9);
    }

    #[test]
    fn camera_linear_part_is_a_uniform_rotation_with_optional_mirrors() {
        let angles = [0.0, 15.0, 30.0, 45.0, 60.0, 90.0, 135.0, 180.0, 270.0];
        let zooms = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0];
        let dpis = [1.0, 1.25, 1.5, 2.0];
        for angle in angles {
            for zoom in zooms {
                for dpi in dpis {
                    for flip_x in [false, true] {
                        for flip_y in [false, true] {
                            let mut v = View::new(4096.0, 3072.0);
                            v.zoom = zoom;
                            v.dpi = dpi;
                            v.flip_x = flip_x;
                            v.flip_y = flip_y;
                            v.set_angle(angle);
                            let x = v.lin(1.0, 0.0);
                            let y = v.lin(0.0, 1.0);
                            let lx = (x.0 * x.0 + x.1 * x.1).sqrt();
                            let ly = (y.0 * y.0 + y.1 * y.1).sqrt();
                            let dot = x.0 * y.0 + x.1 * y.1;
                            assert!((lx - zoom).abs() < 1e-9, "angle={angle} zoom={zoom} dpi={dpi} x={x:?}");
                            assert!((ly - zoom).abs() < 1e-9, "angle={angle} zoom={zoom} dpi={dpi} y={y:?}");
                            assert!(dot.abs() < 1e-9 * zoom * zoom, "angle={angle} zoom={zoom} dot={dot}");
                            for (cx, cy) in [(0.0, 0.0), (0.5, 0.5), (123.25, 456.75), (4095.0, 3071.0)] {
                                let (sx, sy) = v.to_screen(cx, cy);
                                let (rx, ry) = v.to_canvas(sx, sy);
                                assert!((rx - cx).abs() < 1e-8 && (ry - cy).abs() < 1e-8,
                                    "angle={angle} zoom={zoom} flips=({flip_x},{flip_y}) point=({cx},{cy}) back=({rx},{ry})");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quarter_turns_are_exact_and_tile_edges_stay_whole_pixels() {
        let whole = |x: f64, dpi: f64| (x * dpi - (x * dpi).round()).abs() < 1e-6;
        for angle in [0.0, 90.0, 180.0, 270.0] {
            let mut v = View::new(4096.0, 4096.0);
            v.dpi = 1.25;
            v.zoom = 0.37;
            v.set_angle(angle);
            v.set_offset(33.0, -71.0);
            assert!(v.is_axis_aligned());
            for t in 0..15 {
                let a = v.screen_rect((t * 256) as f64, 0.0, ((t + 1) * 256) as f64, 256.0);
                let b = v.screen_rect(((t + 1) * 256) as f64, 0.0, ((t + 2) * 256) as f64, 256.0);
                for e in [a.0, a.1, a.2, a.3] {
                    assert!(whole(e, 1.25));
                }
                // Neighbours share one edge on whichever axis they touch.
                let shared = (a.2 == b.0 || a.0 == b.2) || (a.3 == b.1 || a.1 == b.3);
                assert!(shared, "angle {angle} tile {t}");
            }
        }
        let mut v = View::new(100.0, 100.0);
        v.set_angle(10.0);
        assert!(!v.is_axis_aligned());
    }
}
