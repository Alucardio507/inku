//! Ways of looking at a picture that every window of inku shares: the wheel's steps, dragging the view,
//! fitting it, saying where it stands, and the held-M value view (the camera itself is `view`)

use crate::view::{View, MAX_ZOOM};

/// Per wheel notch, exponential.
const ZOOM_SPEED: f64 = 0.2;
/// Ctrl+Shift+wheel, degrees per notch.
const ROLL_STEP: f64 = 5.0;
/// Ctrl+drag: screen px of travel per doubling of the zoom.
const DRAG_ZOOM_DOUBLING: f64 = 160.0;
/// Shift+drag: degrees per screen px of travel.
const DRAG_ROLL: f64 = 0.4;
/// Screen px kept free around the picture when fitting.
pub const FIT_MARGIN: f64 = 12.0;

/// The zoom at which a whole `canvas` just fits a `window` (with its margin), rolled by the angle of
/// `(cos, sin)`: it counts by its bounding box.
pub fn fit_zoom(window: (f64, f64), canvas: (f64, f64), (c, s): (f64, f64)) -> f64 {
    let (w, h) = (canvas.0 * c.abs() + canvas.1 * s.abs(), canvas.0 * s.abs() + canvas.1 * c.abs());
    ((window.0 - 2.0 * FIT_MARGIN) / w).min((window.1 - 2.0 * FIT_MARGIN) / h)
}

/// The screen point a roll or a mirror turns around: the pointer when it is over the canvas, else the
/// canvas's own middle, so it stays where it is.
pub fn pivot(view: &View, pointer: Option<(f64, f64)>, (cw, ch): (f64, f64)) -> (f64, f64) {
    let over = |&(px, py): &(f64, f64)| {
        let (x, y) = view.to_canvas(px, py);
        (0.0..cw).contains(&x) && (0.0..ch).contains(&y)
    };
    pointer.filter(over).unwrap_or_else(|| view.to_screen(cw * 0.5, ch * 0.5))
}

/// The wheel zooms around the pointer.
pub fn zoom_wheel(view: &mut View, notches: f64, (px, py): (f64, f64)) {
    view.zoom_at(px, py, (-notches * ZOOM_SPEED).exp());
}

/// Ctrl+Shift+wheel rolls around this point (a `pivot` is picked on the `view` rolled, where a glide is
/// heading: successive notches mid-glide keep the same canvas point).
pub fn roll_wheel(view: &mut View, notches: f64, (px, py): (f64, f64)) {
    view.roll_by(notches * ROLL_STEP, px, py);
}

/// Where the view stands, for a title: where the picture's top points, the zoom (100% = the whole picture
/// just fits the window, however it is rolled) and the mirrors: "↑ 100% ↔". Where a glide ends, not each step of it.
pub fn readout(view: &View, canvas: (f64, f64), (w, h): (i32, i32)) -> String {
    let v = view.target();
    let north = north_arrow(v.angle, (v.flip_x, v.flip_y));
    let fit = fit_zoom((w as f64, h as f64), canvas, (1.0, 0.0));
    // (No zoom while the window has no size yet.)
    let zoom = match v.zoom / fit * 100.0 {
        _ if w <= 0 || h <= 0 || !fit.is_finite() || fit <= 0.0 => String::new(),
        p if p >= 10.0 => format!(" {p:.0}%"),
        p => format!(" {p:.1}%"),
    };
    let mirror = match (v.flip_x, v.flip_y) {
        (false, false) => "",
        (true, false) => " ↔",
        (false, true) => " ↕",
        (true, true) => " ↔↕",
    };
    format!("{north}{zoom}{mirror}")
}

/// An arrow pointing where the top of the canvas is on screen (↑ when upright). A straight
/// arrow only when the canvas is exactly on a quarter turn; any other roll shows the diagonal
/// of the quadrant it is in (1° is ↗, 359° is ↖), so a slight roll is never hidden.
/// `angle` is the view's roll in degrees, clockwise; a top-bottom mirror turns the canvas's
/// top downwards first (a left-right one does not move it).
fn north_arrow(angle: f64, (_, flip_y): (bool, bool)) -> char {
    const CARDINAL: [char; 4] = ['↑', '→', '↓', '←'];
    const DIAGONAL: [char; 4] = ['↗', '↘', '↙', '↖'];
    /// Float noise from rolling there and back, far below any visible roll.
    const EXACT_DEG: f64 = 1e-3;
    let bearing = (if flip_y { angle + 180.0 } else { angle }).rem_euclid(360.0);
    let nearest = (bearing / 90.0).round();
    if (bearing - nearest * 90.0).abs() < EXACT_DEG {
        CARDINAL[(nearest as usize) % 4]
    } else {
        DIAGONAL[(bearing / 90.0).floor() as usize % 4]
    }
}

/// How the view sits in its widget: fitted until the user moves it, and what a change of size does to it.
#[derive(Clone, Copy, Default)]
pub struct Framing {
    /// The view is still the automatic "fit the window" one (until the user zooms or pans).
    pub fitted: bool,
    /// The view was made for a size (not before the widget has one).
    pub ready: bool,
    /// The widget's size the view was last made for.
    pub size: (i32, i32),
    /// Pixels at the widget's top the whole canvas is not put under (a title bar lies there).
    top: f64,
    /// It is fitted to a room of only this size, in the middle (something else is around it).
    pub within: Option<(i32, i32)>,
    /// Small pictures are enlarged by whole numbers only, so their pixels stay even.
    whole: bool,
}

impl Framing {
    /// For drawing: a small canvas fits at the largest whole-number zoom (>= 1).
    pub fn whole_steps() -> Framing {
        Framing { fitted: true, whole: true, ..Default::default() }
    }

    /// With a title bar this high over the widget's top.
    pub fn below(self, top: f64) -> Framing {
        Framing { top, ..self }
    }

    /// The part of the widget a whole canvas is fitted to: how large it is.
    pub fn room(&self) -> (i32, i32) {
        self.within.unwrap_or((self.size.0, self.size.1 - self.top as i32))
    }

    /// Zoom and centre so the whole canvas is visible, rolled and mirrored as it is. Not applied until
    /// the widget has a size.
    pub fn fit(&mut self, view: &mut View, canvas: (f64, f64), (w, h): (i32, i32)) {
        self.fitted = true;
        if w <= 0 || h <= 0 {
            self.ready = false; // the first frame will do it
            return;
        }
        view.settle();
        self.size = (w, h);
        let room = self.room();
        let fit = fit_zoom((room.0 as f64, room.1 as f64), canvas, view.cos_sin());
        view.zoom = (if self.whole && fit >= 1.0 { fit.floor() } else { fit }).clamp(view.min_zoom, MAX_ZOOM);
        view.pin(canvas.0 * 0.5, canvas.1 * 0.5, w as f64 * 0.5, self.top + (h as f64 - self.top) * 0.5);
        self.ready = true;
    }

    /// The widget has this size now (say so every frame): a first fit, and window resizes. An untouched
    /// (fitted) view is re-fitted; a view the user moved keeps looking at the same centre instead of
    /// sliding towards the top-left corner.
    pub fn follow(&mut self, view: &mut View, canvas: (f64, f64), size: (i32, i32)) {
        if size.0 <= 0 || size.1 <= 0 || (self.ready && size == self.size) {
            return;
        }
        if !self.ready || self.fitted {
            return self.fit(view, canvas, size);
        }
        view.settle();
        let (dx, dy) = ((size.0 - self.size.0) as f64 * 0.5, (size.1 - self.size.1) as f64 * 0.5);
        view.set_offset(view.ox + dx, view.oy + dy);
        self.size = size;
    }

    /// Home: glide back to upright and the whole canvas.
    pub fn reset(&mut self, view: &mut View, canvas: (f64, f64), size: (i32, i32)) {
        let shown = *view;
        view.set_angle(0.0);
        self.fit(view, canvas, size);
        view.glide_from(shown);
    }

    /// The wheel changes the view: gliding, unless a drag has hold of it (`held`: no glide to fight the hand).
    pub fn turn(&mut self, view: &mut View, held: bool, change: impl FnOnce(&mut View)) {
        if held { change(view) } else { view.glide(change) }
        self.fitted = false;
    }
}

/// What a drag of the view does, chosen by the keys held (at the press, and again whenever Ctrl or
/// Shift changes mid-drag): plain moves the picture, with Ctrl zooms it, with Shift rolls it. Zoom
/// and roll stay anchored on the screen point pressed (`start`); `anchor` is the canvas point there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViewDrag {
    Move { anchor: (f64, f64) },
    /// Right or up zooms in, left or down out, exponentially from `zoom` (the zoom at the press).
    Zoom { anchor: (f64, f64), start: (f64, f64), zoom: f64 },
    /// Right turns clockwise, left anticlockwise; sticks to the cardinal directions like the wheel.
    /// `last`: the pointer's x at the previous event.
    Roll { start: (f64, f64), last: f64 },
}

impl ViewDrag {
    /// The drag the modifiers held now say, starting at the screen point `at`.
    pub fn begin(view: &mut View, at: (f64, f64), ctrl: bool, shift: bool) -> ViewDrag {
        view.settle(); // (a glide would fight the hand)
        let anchor = view.to_canvas(at.0, at.1);
        if ctrl {
            ViewDrag::Zoom { anchor, start: at, zoom: view.zoom }
        } else if shift {
            ViewDrag::Roll { start: at, last: at.0 }
        } else {
            ViewDrag::Move { anchor }
        }
    }

    /// Is this still the drag these modifiers say?
    pub fn is_for(&self, ctrl: bool, shift: bool) -> bool {
        match self {
            ViewDrag::Zoom { .. } => ctrl,
            ViewDrag::Roll { .. } => shift && !ctrl,
            ViewDrag::Move { .. } => !ctrl && !shift,
        }
    }

    /// The pointer is at (x, y) now. True if the view changed.
    pub fn drag(&mut self, view: &mut View, x: f64, y: f64) -> bool {
        match self {
            ViewDrag::Zoom { anchor, start: (sx, sy), zoom } => {
                // The canvas point pressed stays where it was pressed (not under the pointer: the
                // pen travels to drive the zoom).
                let travel = (x - *sx) - (y - *sy);
                let z = (*zoom * (travel / DRAG_ZOOM_DOUBLING).exp2()).clamp(view.min_zoom, MAX_ZOOM);
                if z == view.zoom {
                    return false;
                }
                view.zoom = z;
                view.pin(anchor.0, anchor.1, *sx, *sy);
            }
            ViewDrag::Roll { start, last } => {
                if x == *last {
                    return false;
                }
                view.roll_by((x - *last) * DRAG_ROLL, start.0, start.1);
                *last = x;
            }
            ViewDrag::Move { anchor } => {
                // Keep the grabbed canvas point under the pointer. (Offsetting by the mouse
                // delta instead would teleport the view if the wheel zoomed mid-pan.)
                let was = (view.ox, view.oy);
                view.pin(anchor.0, anchor.1, x, y);
                return (view.ox, view.oy) != was;
            }
        }
        true
    }
}

/// A look that shows while a key is held: how much of it shows (eased in and out) and whether the
/// key is down. Purely a way of looking: nothing in the document changes.
#[derive(Clone, Copy, Default)]
pub struct HeldView {
    pub held: bool,
    /// 0 (not there) .. 1 (fully).
    pub level: f32,
    /// When it was last stepped (microseconds); 0 while at rest.
    last: i64,
}

impl HeldView {
    /// Seconds for the fade in (and out).
    const FADE: f32 = 0.16;

    /// Moves `level` towards where the key wants it; true while it is still on its way.
    pub fn step(&mut self, now_us: i64) -> bool {
        if !self.moving() {
            self.last = 0;
            return false;
        }
        let dt = if self.last == 0 { 1.0 / 240.0 } else { ((now_us - self.last) as f32 / 1_000_000.0).min(0.1) };
        self.last = now_us;
        let step = dt / Self::FADE;
        self.level = if self.held { (self.level + step).min(1.0) } else { (self.level - step).max(0.0) };
        true
    }

    /// Fading in or out: the frame clock should keep redrawing.
    pub fn moving(&self) -> bool {
        self.level != if self.held { 1.0 } else { 0.0 }
    }
}

/// The value view (hold M) at `level`: a colour matrix that keeps only the brightness. Luma weights
/// (as a "luminosity" check in other paint programs), on the shown colours, in GSK's layout: row i
/// says where input channel i goes (as its CSS `grayscale()` does).
pub fn value_matrix(level: f32) -> [f32; 16] {
    const W: [f32; 3] = [0.299, 0.587, 0.114];
    let mut m = [0.0f32; 16];
    for i in 0..3 {
        for j in 0..3 {
            let identity = if i == j { 1.0 } else { 0.0 };
            m[i * 4 + j] = identity + (W[i] - identity) * level;
        }
    }
    m[15] = 1.0;
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn north_arrow_follows_the_roll_and_the_vertical_mirror() {
        assert_eq!(north_arrow(0.0, (false, false)), '↑');
        assert_eq!(north_arrow(90.0, (false, false)), '→', "rolled clockwise, the top is on the right");
        assert_eq!(north_arrow(359.0, (false, false)), '↖', "slightly off north shows the side it leans to");
        assert_eq!(north_arrow(1.0, (false, false)), '↗');
        assert_eq!(north_arrow(91.0, (false, false)), '↘');
        assert_eq!(north_arrow(-90.0, (false, false)), '←');
        assert_eq!(north_arrow(360.0 - 1e-9, (false, false)), '↑', "float noise is still exact");
        assert_eq!(north_arrow(30.0, (true, false)), '↗', "a left-right mirror leaves the top where it is");
        assert_eq!(north_arrow(0.0, (false, true)), '↓');
        assert_eq!(north_arrow(5.0, (false, true)), '↙');
    }

    #[test]
    fn the_readout_says_the_roll_the_zoom_and_the_mirrors() {
        let (canvas, size) = ((1000.0, 500.0), (524, 524));
        let mut v = View::new(canvas.0, canvas.1);
        Framing::default().fit(&mut v, canvas, size);
        assert_eq!(readout(&v, canvas, size), "↑ 100%");
        v.set_angle(30.0);
        v.toggle_flip(true, 0.0, 0.0);
        v.zoom *= 0.05;
        assert!(readout(&v, canvas, size).ends_with(" 5.0% ↔"));
        assert_eq!(readout(&v, canvas, (0, 0)).chars().filter(|c| *c == '%').count(), 0);
    }

    #[test]
    fn a_drag_keeps_the_grabbed_point_and_says_when_nothing_moved() {
        let mut v = View::new(1000.0, 500.0);
        let mut d = ViewDrag::begin(&mut v, (100.0, 50.0), false, false);
        assert!(d.is_for(false, false) && !d.is_for(true, false) && !d.is_for(false, true));
        assert!(!d.drag(&mut v, 100.0, 50.0));
        assert!(d.drag(&mut v, 130.0, 40.0));
        assert_eq!(v.to_canvas(130.0, 40.0), (100.0, 50.0));
        let grabbed = v.to_canvas(200.0, 200.0);
        let mut d = ViewDrag::begin(&mut v, (200.0, 200.0), true, true);
        assert!(d.is_for(true, true) && d.drag(&mut v, 360.0, 200.0));
        assert_eq!(v.zoom, 2.0); // (one doubling)
        let p = v.to_screen(grabbed.0, grabbed.1);
        assert!((p.0 - 200.0).abs() <= 0.5 && (p.1 - 200.0).abs() <= 0.5);
    }

    #[test]
    fn a_fit_counts_a_rolled_canvas_by_its_bounding_box() {
        assert_eq!(fit_zoom((224.0, 124.0), (400.0, 100.0), (1.0, 0.0)), 0.5);
        assert_eq!(fit_zoom((224.0, 124.0), (400.0, 100.0), (0.0, 1.0)), 0.25);
    }

    #[test]
    fn a_fitted_view_follows_the_window_and_a_moved_one_keeps_its_middle() {
        let canvas = (100.0, 100.0);
        let (mut v, mut f) = (View::new(100.0, 100.0), Framing::whole_steps());
        f.fit(&mut v, canvas, (0, 0));
        assert!(!f.ready);
        f.follow(&mut v, canvas, (294, 294));
        assert!(f.ready && f.fitted && v.zoom == 2.0, "2.7 times would fit: whole steps only");
        let mut loose = Framing::default();
        loose.fit(&mut v, canvas, (294, 294));
        assert_eq!(v.zoom, 2.7);
        f.turn(&mut v, true, |v| zoom_wheel(v, -2.0, (40.0, 60.0)));
        let middle = v.to_canvas(147.0, 147.0);
        f.follow(&mut v, canvas, (494, 394));
        assert!(!f.fitted && v.to_canvas(247.0, 197.0) == middle);
        let mut under = Framing::default().below(94.0);
        under.fit(&mut v, canvas, (294, 294));
        assert!(v.zoom == 1.76 && v.to_canvas(147.0, 194.0) == (50.0, 50.0), "in the middle of what is below the bar");
        f.reset(&mut v, canvas, f.size);
        v.settle();
        assert!(f.fitted && v.to_canvas(247.0, 197.0) == (50.0, 50.0));
    }

    #[test]
    fn a_mirror_turns_around_the_pointer_only_over_the_canvas() {
        let v = View::new(100.0, 60.0);
        assert_eq!(pivot(&v, Some((10.0, 20.0)), (100.0, 60.0)), (10.0, 20.0));
        assert_eq!(pivot(&v, Some((200.0, 20.0)), (100.0, 60.0)), (50.0, 30.0));
        assert_eq!(pivot(&v, None, (100.0, 60.0)), (50.0, 30.0));
    }

    #[test]
    fn values_only_is_grey_and_the_level_reaches_its_end() {
        let (m, none) = (value_matrix(1.0), value_matrix(0.0));
        assert!((0..3).all(|i| (1..3).all(|j| (m[i * 4] - m[i * 4 + j]).abs() < 1e-6)));
        assert!((0..16).all(|i| none[i] == if i % 5 == 0 { 1.0 } else { 0.0 }));
        let mut v = HeldView { held: true, ..Default::default() };
        let frames = (1..100).take_while(|i| v.step(i * 16_000)).count();
        assert!(v.level == 1.0 && (5..20).contains(&frames));
    }
}
