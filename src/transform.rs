//! The transform tool (Ctrl+T): move and scale the selection, or the whole drawing.
//!
//! How it works
//!   * Ctrl+T *lifts* the selected pixels (or, with no selection, everything drawn) off the
//!     canvas into a floating bitmap (`doc::Lifted`). The canvas shows the hole they left, and the
//!     bitmap is drawn over it as one GPU texture, so moving and scaling it costs nothing.
//!   * The bitmap's place is an `Xf`: a whole-pixel rectangle, mirror flags and a rotation angle.
//!     Dragging inside moves it; the box handles scale it in its local axes; the stem above the
//!     top edge rotates it around its centre (Shift snaps rotation to 15-degree increments).
//!     Dragging a scale handle past the opposite side mirrors the picture.
//!   * Every time the pen or mouse lets go, the rectangle is saved as a step. Undo / redo walk
//!     those steps while the tool is active (`Transform::undo`).
//!   * Enter applies: the bitmap is resampled with nearest neighbour into the canvas (`doc.rs`),
//!     and the selection outline is carried to the new place. The whole session is ONE step of
//!     the document's history. Escape throws everything away and the canvas is exactly as it was.
//!
//! Everything in here is plain data and arithmetic (no drawing), so it is unit tested below.

use crate::{
    doc::{as_bytes, Lifted, Source},
    raster::IRect,
};
use gtk4::{gdk, glib, prelude::*};

/// The 8 handles of the box. `hx`/`hy` say which side: -1 = left / top, +1 = right / bottom,
/// 0 = the middle of that axis (an edge handle). (0, 0) is not a handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handle {
    pub hx: i8,
    pub hy: i8,
}

impl Handle {
    pub const ALL: [Handle; 8] = [
        Handle { hx: -1, hy: -1 },
        Handle { hx: 0, hy: -1 },
        Handle { hx: 1, hy: -1 },
        Handle { hx: 1, hy: 0 },
        Handle { hx: 1, hy: 1 },
        Handle { hx: 0, hy: 1 },
        Handle { hx: -1, hy: 1 },
        Handle { hx: -1, hy: 0 },
    ];

    pub fn is_corner(self) -> bool {
        self.hx != 0 && self.hy != 0
    }
}

/// Where the floating bitmap is: the canvas rectangle it fills (whole pixels, at least 1 x 1),
/// and whether it is mirrored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Xf {
    pub l: i32,
    pub t: i32,
    pub r: i32,
    pub b: i32,
    pub flip_x: bool,
    pub flip_y: bool,
    /// Rotation around the box centre, in thousandths of a degree (integer for stable undo/equality).
    pub rotation_mdeg: i32,
}

/// Largest coordinate a drag can produce (keeps every later calculation far from overflow).
const LIMIT: f64 = 1_000_000.0;

impl Xf {
    /// The bitmap exactly where it was picked up.
    pub fn of_bounds(r: IRect) -> Xf {
        Xf { l: r.x0, t: r.y0, r: r.x1, b: r.y1, flip_x: false, flip_y: false, rotation_mdeg: 0 }
    }

    pub fn w(&self) -> i32 {
        self.r - self.l
    }

    pub fn h(&self) -> i32 {
        self.b - self.t
    }

    pub fn moved(&self, dx: i32, dy: i32) -> Xf {
        let c = |v: i32, d: i32| (v as i64 + d as i64).clamp(-(LIMIT as i64), LIMIT as i64) as i32;
        Xf { l: c(self.l, dx), t: c(self.t, dy), r: c(self.r, dx), b: c(self.b, dy), ..*self }
    }

    /// Rotation in radians. Positive angles rotate clockwise in the canvas' y-down coordinates.
    pub fn angle_rad(&self) -> f64 {
        (self.rotation_mdeg as f64 / 1000.0).to_radians()
    }

    /// Exact sine/cosine at quarter turns. Avoid tiny floating-point residuals moving a
    /// pixel-centre sample across an integer boundary during a lossless 90°/180°/270° turn.
    pub(crate) fn rotation_sin_cos(&self) -> (f64, f64) {
        match self.rotation_mdeg.rem_euclid(360_000) {
            0 => (0.0, 1.0),
            90_000 => (1.0, 0.0),
            180_000 => (0.0, -1.0),
            270_000 => (-1.0, 0.0),
            _ => self.angle_rad().sin_cos(),
        }
    }

    pub fn angle_degrees(&self) -> f64 {
        self.rotation_mdeg as f64 / 1000.0
    }

    pub fn center(&self) -> (f64, f64) {
        ((self.l as f64 + self.r as f64) * 0.5, (self.t as f64 + self.b as f64) * 0.5)
    }

    fn rotate_point(&self, p: (f64, f64)) -> (f64, f64) {
        let (cx, cy) = self.center();
        let (s, c) = self.rotation_sin_cos();
        let (x, y) = (p.0 - cx, p.1 - cy);
        (cx + c * x - s * y, cy + s * x + c * y)
    }

    /// Convert a canvas-space drag vector to the transform box's unrotated local axes.
    pub fn vector_to_local(&self, v: (f64, f64)) -> (f64, f64) {
        let (s, c) = self.rotation_sin_cos();
        (c * v.0 + s * v.1, -s * v.0 + c * v.1)
    }

    /// Box corners in canvas coordinates, clockwise from top-left.
    pub fn corners(&self) -> [(f64, f64); 4] {
        [
            (self.l as f64, self.t as f64),
            (self.r as f64, self.t as f64),
            (self.r as f64, self.b as f64),
            (self.l as f64, self.b as f64),
        ].map(|p| self.rotate_point(p))
    }

    /// Axis-aligned canvas bounds of the rotated box, rounded outwards.
    pub fn bounds(&self) -> IRect {
        if self.rotation_mdeg.rem_euclid(90_000) == 0 {
            // Exact quarter-turns preserve integer edges; avoid floating-point slivers.
            let q = self.rotation_mdeg.rem_euclid(360_000) / 90_000;
            if q % 2 == 0 {
                return IRect { x0: self.l, y0: self.t, x1: self.r, y1: self.b };
            }
        }
        let pts = self.corners();
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (x, y) in pts {
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
        }
        let clean = |v: f64| if (v - v.round()).abs() < 1e-8 { v.round() } else { v };
        IRect {
            x0: clean(min_x).floor().clamp(-(LIMIT), LIMIT) as i32,
            y0: clean(min_y).floor().clamp(-(LIMIT), LIMIT) as i32,
            x1: clean(max_x).ceil().clamp(-(LIMIT), LIMIT) as i32,
            y1: clean(max_y).ceil().clamp(-(LIMIT), LIMIT) as i32,
        }
    }

    /// The handle used to rotate the picture sits above the middle of its local top edge.
    pub fn rotation_handle_point(&self, gap: f64) -> (f64, f64) {
        self.rotate_point(((self.l as f64 + self.r as f64) * 0.5, self.t as f64 - gap))
    }

    /// Canvas position of a handle, including the current rotation.
    pub fn handle_point(&self, h: Handle) -> (f64, f64) {
        let (l, t, r, b) = (self.l as f64, self.t as f64, self.r as f64, self.b as f64);
        let x = match h.hx { -1 => l, 0 => (l + r) * 0.5, _ => r };
        let y = match h.hy { -1 => t, 0 => (t + b) * 0.5, _ => b };
        self.rotate_point((x, y))
    }

    /// The point that stays put while `h` is dragged (the opposite corner, or middle of edge).
    pub fn anchor_point(&self, h: Handle) -> (f64, f64) {
        self.handle_point(Handle { hx: -h.hx, hy: -h.hy })
    }

    /// Change the rotation, preserving all other transform properties.
    pub fn rotated_by(&self, delta_rad: f64) -> Xf {
        let raw = self.rotation_mdeg as f64 + delta_rad.to_degrees() * 1000.0;
        let wrapped = (raw.round() as i64).rem_euclid(360_000);
        let signed = if wrapped >= 180_000 { wrapped - 360_000 } else { wrapped };
        Xf { rotation_mdeg: signed as i32, ..*self }
    }

    /// Source pixel for the destination pixel at (`x`, `y`), or `None` outside the rotated box.
    /// Sampling is at pixel centres and uses the same nearest-neighbour convention as scaling.
    /// This convenience wrapper is exercised by the transform geometry tests.
    #[cfg(test)]
    pub fn source_pixel(&self, sw: i32, sh: i32, x: i32, y: i32) -> Option<(i32, i32)> {
        let (s, c) = self.rotation_sin_cos();
        self.source_pixel_with_trig(sw, sh, x, y, s, c)
    }

    /// Same as `source_pixel`, with sine and cosine supplied by the caller so a raster pass only
    /// computes them once rather than once per output pixel.
    pub fn source_pixel_with_trig(&self, sw: i32, sh: i32, x: i32, y: i32, s: f64, c: f64) -> Option<(i32, i32)> {
        let (cx, cy) = self.center();
        let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
        let (lx, ly) = (cx + c * dx + s * dy, cy - s * dx + c * dy);
        let (u, v) = ((lx - self.l as f64) * sw as f64 / self.w().max(1) as f64,
                      (ly - self.t as f64) * sh as f64 / self.h().max(1) as f64);
        if u < 0.0 || v < 0.0 || u >= sw as f64 || v >= sh as f64 {
            return None;
        }
        let mut ix = u.floor() as i32;
        let mut iy = v.floor() as i32;
        if self.flip_x { ix = sw - 1 - ix; }
        if self.flip_y { iy = sh - 1 - iy; }
        Some((ix, iy))
    }

    /// The box after dragging handle `h` by (`dx`, `dy`) canvas pixels from where it is now
    /// (`self` is the box when the drag began, so there is no drift).
    ///
    /// Not `free` (Shift not held): the picture keeps its proportions. A corner follows the pointer
    /// along the box's diagonal; an edge scales the other axis along with it, around the
    /// middle. `free`: an edge changes only its own axis, a corner moves both independently.
    /// The opposite side never moves. Dragging past it mirrors the picture.
    pub fn scaled(&self, h: Handle, dx: f64, dy: f64, free: bool) -> Xf {
        let (l, t, r, b) = (self.l as f64, self.t as f64, self.r as f64, self.b as f64);
        let (w, hh) = (r - l, b - t);
        // The side that is dragged and the side that stays, per axis.
        let (grab_x, anchor_x) = if h.hx < 0 { (l, r) } else { (r, l) };
        let (grab_y, anchor_y) = if h.hy < 0 { (t, b) } else { (b, t) };
        // Scale factor each axis would get if only that axis followed the pointer.
        let kx_alone = if h.hx == 0 { 1.0 } else { (grab_x + dx - anchor_x) / (grab_x - anchor_x) };
        let ky_alone = if h.hy == 0 { 1.0 } else { (grab_y + dy - anchor_y) / (grab_y - anchor_y) };

        let (kx, ky, px, py) = if free {
            (kx_alone, ky_alone, anchor_x, anchor_y)
        } else if h.is_corner() {
            // Project the pointer on the diagonal from the anchor through the handle.
            let (d0x, d0y) = (h.hx as f64 * w, h.hy as f64 * hh);
            let (ux, uy) = (d0x + dx, d0y + dy);
            let k = (ux * d0x + uy * d0y) / (d0x * d0x + d0y * d0y);
            (k, k, anchor_x, anchor_y)
        } else if h.hx != 0 {
            (kx_alone, kx_alone, anchor_x, (t + b) * 0.5)
        } else {
            (ky_alone, ky_alone, (l + r) * 0.5, anchor_y)
        };

        // Both edges of an axis scale about the anchor; a negative factor swaps them (mirror).
        let fit = |e0: f64, e1: f64, a: f64, k: f64, flip: bool| -> (i32, i32, bool) {
            let (p, q) = (a + k * (e0 - a), a + k * (e1 - a));
            let (lo, hi) = if p <= q { (p, q) } else { (q, p) };
            let lo = lo.clamp(-LIMIT, LIMIT).round();
            let mut hi = hi.clamp(-LIMIT, LIMIT).round();
            if hi - lo < 1.0 {
                hi = lo + 1.0; // never smaller than one pixel
            }
            (lo as i32, hi as i32, flip ^ (k < 0.0))
        };
        let (nl, nr, flip_x) = fit(l, r, px, kx, self.flip_x);
        let (nt, nb, flip_y) = fit(t, b, py, ky, self.flip_y);
        let resized = Xf { l: nl, t: nt, r: nr, b: nb, flip_x, flip_y, rotation_mdeg: self.rotation_mdeg };
        // Scaling is performed in local axes, but the opposite handle must stay fixed in canvas
        // space too. Re-centering the rotated box changes the global location of that anchor, so
        // compensate with a whole-pixel translation after resizing.
        let fixed = self.rotate_point((anchor_x, anchor_y));
        let shifted = resized.rotate_point((anchor_x, anchor_y));
        resized.moved((fixed.0 - shifted.0).round() as i32, (fixed.1 - shifted.1).round() as i32)
    }

    /// Where a point of the picked-up area (`src` = its canvas rectangle) lands after the
    /// transform. Used to carry the selection's outline along.
    pub fn map_point(&self, src: IRect, p: (f32, f32)) -> (f32, f32) {
        let (sw, sh) = ((src.x1 - src.x0).max(1) as f32, (src.y1 - src.y0).max(1) as f32);
        let mut fx = (p.0 - src.x0 as f32) / sw;
        let mut fy = (p.1 - src.y0 as f32) / sh;
        if self.flip_x {
            fx = 1.0 - fx;
        }
        if self.flip_y {
            fy = 1.0 - fy;
        }
        let p = (self.l as f64 + fx as f64 * self.w() as f64,
                 self.t as f64 + fy as f64 * self.h() as f64);
        let mapped = self.rotate_point(p);
        (mapped.0 as f32, mapped.1 as f32)
    }

    /// Nearest-neighbour: which of the `n` source pixels along one axis shows in destination
    /// pixel `pos`, when the box spans `lo..lo+len` (sampled at the pixel's centre).
    fn src_index(pos: i32, lo: i32, len: i32, n: i32, flip: bool) -> i32 {
        // floor((pos - lo + 1/2) * n / len), in whole numbers: exact, so a scale by exactly 2
        // (where the centre falls right on a pixel border) can never round the other way.
        let num = (2 * (pos as i64 - lo as i64) + 1) * n as i64;
        let u = num.div_euclid(2 * len.max(1) as i64).clamp(0, n as i64 - 1) as i32;
        if flip {
            n - 1 - u
        } else {
            u
        }
    }

    /// Source column for every destination column in `x0..x1`.
    pub fn src_cols(&self, sw: i32, x0: i32, x1: i32) -> Vec<i32> {
        (x0..x1).map(|x| Self::src_index(x, self.l, self.w(), sw, self.flip_x)).collect()
    }

    /// Source row for destination row `y`.
    pub fn src_row(&self, sh: i32, y: i32) -> i32 {
        Self::src_index(y, self.t, self.h(), sh, self.flip_y)
    }
}

/// What the pointer is over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Handle(Handle),
    /// The stem above the top edge: dragging rotates around the centre.
    Rotate,
    /// Anywhere else: dragging moves the picture.
    Body,
    /// The round buttons next to the box.
    Apply,
    Cancel,
}

/// A drag in progress.
#[derive(Clone, Copy)]
pub struct Drag {
    pub hit: Hit,
    /// Canvas position of the pointer when the drag began.
    pub start: (f64, f64),
    /// The box when the drag began.
    pub xf0: Xf,
}

/// The tool's session: what floats, where it is, and the steps for undo / redo.
pub struct Transform {
    pub src: Lifted,
    /// The picked-up pixels as one texture (made once; moving and scaling only change how it is drawn).
    pub tex: gdk::Texture,
    /// `glib::monotonic_time` when the session began (the info panel fades in from here).
    pub born: i64,
    pub xf: Xf,
    start: Xf,
    /// Saved positions; `steps[at]` is the one on show (when not mid-drag). Index 0 = the start.
    steps: Vec<Xf>,
    at: usize,
    pub drag: Option<Drag>,
    pub hover: Hit,
}

impl Transform {
    pub fn new(src: Lifted) -> Self {
        let (w, h) = src.size();
        let bytes = glib::Bytes::from(as_bytes(&src.pix));
        let tex = gdk::MemoryTexture::new(w, h, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, (w * 4) as usize)
            .upcast::<gdk::Texture>();
        let xf = Xf::of_bounds(src.bounds);
        Transform { src, tex, born: glib::monotonic_time(), xf, start: xf, steps: vec![xf], at: 0, drag: None, hover: Hit::Body }
    }

    /// Nothing changed since the start, so applying would do nothing. (Never true for a paste:
    /// that always has something to apply.)
    pub fn is_noop(&self) -> bool {
        self.xf == self.start && self.src.what != Source::Paste
    }

    /// The pen / mouse let go: remember where the picture is now (if it is somewhere new).
    /// Anything that could be redone is forgotten, as in any history.
    pub fn checkpoint(&mut self) {
        if self.steps[self.at] == self.xf {
            return;
        }
        self.steps.truncate(self.at + 1);
        self.steps.push(self.xf);
        self.at += 1;
    }

    /// Is there a saved position left to go back to?
    pub fn can_undo(&self) -> bool {
        self.at > 0
    }

    /// One saved position back. False at the start.
    pub fn undo(&mut self) -> bool {
        if self.at == 0 {
            return false;
        }
        self.at -= 1;
        self.xf = self.steps[self.at];
        true
    }

    pub fn redo(&mut self) -> bool {
        if self.at + 1 >= self.steps.len() {
            return false;
        }
        self.at += 1;
        self.xf = self.steps[self.at];
        true
    }

    /// The text of the information panel: just what changes while you work. Pango markup
    /// (no `&` or `<` of its own besides tags).
    pub fn hud(&self, free: bool) -> String {
        let (sw, sh) = self.src.size();
        let xf = self.xf;
        let pct = |a: i32, b: i32| (a as f64 * 100.0 / b.max(1) as f64).round() as i64;
        let (px, py) = (pct(xf.w(), sw), pct(xf.h(), sh));
        let scale = if px == py { format!("{px}%") } else { format!("{px}% × {py}%") };
        let what = match self.src.what {
            Source::Layer => "Layer",
            Source::All => "Everything",
            Source::Lasso(_) => "Selection",
            Source::Paste => "Pasted",
        };
        let mirrored = if xf.flip_x || xf.flip_y { "   ·   mirrored" } else { "" };
        let rotation = if xf.rotation_mdeg == 0 { String::new() } else { format!("   ·   {:.1}°", xf.angle_degrees()) };
        let dim = "#9aa0a6";
        format!(
            "<b>Transform</b>  <span foreground=\"{dim}\">{what}</span>   <span foreground=\"#8ab4f8\"><b>{mode}</b></span>\n\
             {w} × {h} px   ·   {scale}{rotation}{mirrored}\n\
             <span size=\"small\" foreground=\"{dim}\">Drag top arrow  rotate   Shift  free scale</span>",
            mode = if free { "Free" } else { "Uniform" },
            w = xf.w(),
            h = xf.h(),
            rotation = rotation,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOX: Xf = Xf { l: 100, t: 100, r: 200, b: 150, flip_x: false, flip_y: false, rotation_mdeg: 0 }; // 100 x 50

    fn h(hx: i8, hy: i8) -> Handle {
        Handle { hx, hy }
    }

    fn rect(x: &Xf) -> (i32, i32, i32, i32, bool, bool) {
        (x.l, x.t, x.r, x.b, x.flip_x, x.flip_y)
    }

    #[test]
    fn moving_shifts_the_whole_box() {
        assert_eq!(rect(&BOX.moved(15, -20)), (115, 80, 215, 130, false, false));
    }

    #[test]
    fn a_corner_scales_uniformly_around_the_opposite_corner() {
        // bottom-right handle pulled 100 right, 100 down: the diagonal projection gives k = 2.2
        let g = BOX.scaled(h(1, 1), 100.0, 100.0, false);
        let k = (200.0 * 100.0 + 150.0 * 50.0) / (100.0 * 100.0 + 50.0 * 50.0); // (u.d0)/(d0.d0)
        assert_eq!(g.l, 100);
        assert_eq!(g.t, 100);
        assert_eq!(g.r, 100 + (100.0 * k).round() as i32);
        assert_eq!(g.b, 100 + (50.0 * k).round() as i32);
        // the proportions stay (to within the rounding of whole pixels)
        assert!(((g.w() as f64 / g.h() as f64) - 2.0).abs() < 0.05);
    }

    #[test]
    fn free_corner_moves_each_axis_on_its_own() {
        let g = BOX.scaled(h(1, 1), 40.0, -10.0, true);
        assert_eq!(rect(&g), (100, 100, 240, 140, false, false));
        let g = BOX.scaled(h(-1, -1), -30.0, 20.0, true);
        assert_eq!(rect(&g), (70, 120, 200, 150, false, false));
    }

    #[test]
    fn free_edge_changes_only_its_axis() {
        assert_eq!(rect(&BOX.scaled(h(1, 0), 50.0, 999.0, true)), (100, 100, 250, 150, false, false));
        assert_eq!(rect(&BOX.scaled(h(0, 1), 999.0, 25.0, true)), (100, 100, 200, 175, false, false));
        assert_eq!(rect(&BOX.scaled(h(-1, 0), -20.0, 0.0, true)), (80, 100, 200, 150, false, false));
    }

    #[test]
    fn uniform_edge_scales_the_other_axis_around_its_middle() {
        // right edge 100 -> 150 wide is k = 1.5; the height 50 -> 75 grows equally up and down
        let g = BOX.scaled(h(1, 0), 50.0, 0.0, false);
        assert_eq!(rect(&g), (100, 88, 250, 163, false, false)); // 125 -/+ 37.5, rounded
    }

    #[test]
    fn dragging_past_the_opposite_side_mirrors() {
        // left edge dragged 150 right: it ends 50 past the right edge (x = 200)
        let g = BOX.scaled(h(-1, 0), 150.0, 0.0, true);
        assert_eq!(rect(&g), (200, 100, 250, 150, true, false));
        // and a second flip puts it back the right way round
        let again = Xf { flip_x: true, ..BOX }.scaled(h(-1, 0), 150.0, 0.0, true);
        assert!(!again.flip_x);
    }

    #[test]
    fn the_box_never_gets_smaller_than_a_pixel() {
        let g = BOX.scaled(h(1, 1), -100.0, -50.0, true); // collapsed onto the anchor
        assert!(g.w() >= 1 && g.h() >= 1);
        assert_eq!((g.l, g.t), (100, 100));
    }

    #[test]
    fn rotation_preserves_the_box_centre_and_reports_rotated_bounds() {
        let rotated = BOX.rotated_by(std::f64::consts::FRAC_PI_2);
        assert_eq!(rotated.center(), BOX.center());
        assert_eq!(rotated.rotation_mdeg, 90_000);
        let bounds = rotated.bounds();
        assert_eq!((bounds.x0, bounds.y0, bounds.x1, bounds.y1), (125, 75, 175, 175));
        let p = rotated.handle_point(h(1, 1));
        assert!((p.0 - 125.0).abs() < 1e-6);
        assert!((p.1 - 175.0).abs() < 1e-6);
    }

    #[test]
    fn inverse_rotation_samples_the_original_pixels() {
        let x = Xf { l: 10, t: 20, r: 12, b: 21, flip_x: false, flip_y: false, rotation_mdeg: 90_000 };
        // The two source pixels are now vertically stacked in reverse order about the box centre.
        assert_eq!(x.source_pixel(2, 1, 11, 19), Some((0, 0)));
        assert_eq!(x.source_pixel(2, 1, 11, 20), Some((1, 0)));
        assert_eq!(x.source_pixel(2, 1, 10, 19), None);
    }

    #[test]
    fn quarter_turn_rotation_uses_exact_cardinal_matrices() {
        let cases = [
            (0, (0.0, 1.0), (100.0, 100.0)),
            (90_000, (1.0, 0.0), (175.0, 75.0)),
            (180_000, (0.0, -1.0), (200.0, 150.0)),
            (270_000, (-1.0, 0.0), (125.0, 175.0)),
            (-90_000, (-1.0, 0.0), (125.0, 175.0)),
        ];
        for (angle, expected_trig, expected_corner) in cases {
            let xf = Xf { rotation_mdeg: angle, ..BOX };
            assert_eq!(xf.rotation_sin_cos(), expected_trig);
            let corner = xf.corners()[0];
            assert_eq!(corner, expected_corner, "angle={angle}");
        }
    }

    #[test]
    fn scaling_keeps_the_rotation_and_fixed_anchor() {
        let rotated = BOX.rotated_by(0.3);
        let before = rotated.anchor_point(h(1, 1));
        let scaled = rotated.scaled(h(1, 1), 20.0, 10.0, true);
        let after = scaled.anchor_point(h(1, 1));
        assert_eq!(scaled.rotation_mdeg, rotated.rotation_mdeg);
        assert!((after.0 - before.0).abs() <= 1.0);
        assert!((after.1 - before.1).abs() <= 1.0);
    }

    #[test]
    fn nearest_neighbour_maps_whole_pixels() {
        // 2x enlargement of 4 columns: every source column shows twice
        let x = Xf { l: 10, t: 0, r: 18, b: 4, flip_x: false, flip_y: false, rotation_mdeg: 0 };
        assert_eq!(x.src_cols(4, 10, 18), vec![0, 0, 1, 1, 2, 2, 3, 3]);
        // half size: every other column
        let x = Xf { l: 0, t: 0, r: 2, b: 1, flip_x: false, flip_y: false, rotation_mdeg: 0 };
        assert_eq!(x.src_cols(4, 0, 2), vec![1, 3]);
        // same size, mirrored
        let x = Xf { l: 5, t: 0, r: 9, b: 1, flip_x: true, flip_y: false, rotation_mdeg: 0 };
        assert_eq!(x.src_cols(4, 5, 9), vec![3, 2, 1, 0]);
        // unchanged size is the identity
        let x = Xf { l: 7, t: 3, r: 107, b: 53, flip_x: false, flip_y: false, rotation_mdeg: 0 };
        assert_eq!(x.src_cols(100, 7, 107), (0..100).collect::<Vec<_>>());
        assert_eq!(x.src_row(50, 3), 0);
        assert_eq!(x.src_row(50, 52), 49);
    }

    #[test]
    fn points_follow_the_box() {
        let src = IRect { x0: 100, y0: 100, x1: 200, y1: 150 };
        let g = Xf { l: 300, t: 0, r: 500, b: 50, flip_x: false, flip_y: false, rotation_mdeg: 0 }; // 2x wider, same height
        assert_eq!(g.map_point(src, (100.0, 100.0)), (300.0, 0.0));
        assert_eq!(g.map_point(src, (150.0, 125.0)), (400.0, 25.0));
        let m = Xf { flip_x: true, ..g };
        assert_eq!(m.map_point(src, (100.0, 100.0)), (500.0, 0.0));
    }
}
