//! The path a stroke follows: pen samples in, the samples to draw out.
//!
//!   * Stabiliser (`StrokeOpts::stabilise`, a "pulled string"): the brush hangs `stabilise` canvas
//!     pixels behind the pen on a string and only moves when the pen pulls it, so hand tremor is
//!     taken out without the line rounding off its corners as an average would. When the pen
//!     lifts, the brush catches up to it.
//!   * Curve (`StrokeOpts::curve`): consecutive samples are joined by a centripetal Catmull-Rom
//!     spline instead of straight lines, so a fast curve stays a curve and not a polygon of
//!     sample-sized pieces. Centripetal (alpha = 1/2) never loops or overshoots at sharp turns.
//!     The curve between two samples needs the one after them, so the drawing trails the pen by
//!     one sample; `end` draws the last piece when the pen lifts.
//!   * The curve is handed on as short straight pieces (`MAX_PIECE` px), which the engines stamp
//!     at their exact spacing as always. Everything else the pen reports (pressure, tilt, rotation,
//!     time) is interpolated along with the position.
//!
//! With both off a sample goes straight through, exactly as the stroke worked before.

use serde::{Deserialize, Serialize};

/// Longest straight piece a curve is cut into (canvas px).
const MAX_PIECE: f64 = 1.5;
/// Most pieces one curved segment is cut into (a runaway guard for huge jumps).
const MAX_PIECES: usize = 512;

/// One sample as the pen reports it, in canvas coordinates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PenSample {
    pub x: f64,
    pub y: f64,
    /// 0..=1 (a mouse gets the pressure that draws the tool's default size).
    pub pressure: f64,
    /// Degrees towards +x and +y (`None`: the device reports no tilt).
    pub tilt: Option<(f64, f64)>,
    /// Barrel rotation in degrees (`None`: none reported).
    pub twist: Option<f64>,
    /// When it was taken, in milliseconds (any origin; `None`: unknown).
    pub time: Option<f64>,
}

impl PenSample {
    /// A sample with a position and a pressure and nothing else.
    #[cfg(test)]
    pub fn at(x: f64, y: f64, pressure: f64) -> PenSample {
        PenSample { x, y, pressure, tilt: None, twist: None, time: None }
    }

    /// The sample `t` of the way from `a` to `b`, at position (x, y).
    fn between(a: &PenSample, b: &PenSample, t: f64, x: f64, y: f64) -> PenSample {
        let lerp = |p: f64, q: f64| p + (q - p) * t;
        let pair = |p: Option<f64>, q: Option<f64>| match (p, q) {
            (Some(p), Some(q)) => Some(lerp(p, q)),
            (p, q) => q.or(p),
        };
        // Rotation is an angle: go the short way round.
        let twist = match (a.twist, b.twist) {
            (Some(p), Some(q)) => Some(p + ((q - p + 540.0).rem_euclid(360.0) - 180.0) * t),
            (p, q) => q.or(p),
        };
        PenSample {
            x,
            y,
            pressure: lerp(a.pressure, b.pressure),
            tilt: match (a.tilt, b.tilt) {
                (Some(p), Some(q)) => Some((lerp(p.0, q.0), lerp(p.1, q.1))),
                (p, q) => q.or(p),
            },
            twist,
            time: pair(a.time, b.time),
        }
    }

    fn dist(&self, o: &PenSample) -> f64 {
        (self.x - o.x).hypot(self.y - o.y)
    }
}

/// How the stroke follows the pen (part of a brush preset).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct StrokeOpts {
    /// Join samples with a smooth curve instead of straight lines (one sample of delay).
    pub curve: bool,
    /// Stabiliser string length in canvas pixels (0 = off).
    pub stabilise: f64,
}

impl Default for StrokeOpts {
    /// The stroke as it always was: straight between samples, no stabiliser.
    fn default() -> Self {
        StrokeOpts { curve: false, stabilise: 0.0 }
    }
}

impl StrokeOpts {
    pub fn sanitized(self) -> StrokeOpts {
        StrokeOpts { stabilise: if self.stabilise.is_finite() { self.stabilise.clamp(0.0, 500.0) } else { 0.0 }, ..self }
    }
}

/// A stroke's path in progress (see the module notes).
pub struct Path {
    opts: StrokeOpts,
    /// Where the stabilised brush is (the end of the string), once the stroke has begun.
    brush: Option<PenSample>,
    /// The last pen sample, for the brush to catch up to at the end.
    pen: Option<PenSample>,
    /// The last few points of the (stabilised) path, newest last: the curve's control points.
    /// Only the piece between the two before the newest is drawn.
    window: Vec<PenSample>,
}

impl Path {
    pub fn new(opts: StrokeOpts) -> Path {
        Path { opts: opts.sanitized(), brush: None, pen: None, window: Vec::with_capacity(4) }
    }

    /// Take the pen's next sample; what can be drawn now is appended to `out`, in order.
    pub fn push(&mut self, s: PenSample, out: &mut Vec<PenSample>) {
        self.pen = Some(s);
        let r = self.opts.stabilise;
        let point = match self.brush {
            Some(b) if r > 0.0 => {
                let d = b.dist(&s);
                if d <= r {
                    // The string is slack: the brush stays, but takes the pen's touch (a harder
                    // press while still must still grow the brush).
                    let still = PenSample { x: b.x, y: b.y, ..s };
                    self.brush = Some(still);
                    still
                } else {
                    let k = (d - r) / d;
                    let moved = PenSample { x: b.x + (s.x - b.x) * k, y: b.y + (s.y - b.y) * k, ..s };
                    self.brush = Some(moved);
                    moved
                }
            }
            _ => {
                self.brush = Some(s);
                s
            }
        };
        self.add_point(point, out);
    }

    /// The pen has lifted: draw what is still owed (the brush catching up, the last curve piece).
    pub fn end(&mut self, out: &mut Vec<PenSample>) {
        if self.opts.stabilise > 0.0 {
            if let (Some(b), Some(p)) = (self.brush, self.pen) {
                if b.dist(&p) > 1e-6 {
                    self.brush = Some(p);
                    self.add_point(p, out);
                }
            }
        }
        if self.opts.curve && self.window.len() >= 2 {
            let n = self.window.len();
            let (p1, p2) = (self.window[n - 2], self.window[n - 1]);
            // Past the end, the path carries straight on.
            let p3 = PenSample { x: 2.0 * p2.x - p1.x, y: 2.0 * p2.y - p1.y, ..p2 };
            let p0 = if n >= 3 { self.window[n - 3] } else { mirror(&p2, &p1) };
            emit_curve(&p0, &p1, &p2, &p3, out);
            self.window.clear();
            self.window.push(p2);
        }
    }

    fn add_point(&mut self, p: PenSample, out: &mut Vec<PenSample>) {
        if !self.opts.curve {
            out.push(p);
            return;
        }
        if let Some(last) = self.window.last_mut() {
            if last.dist(&p) < 1e-6 {
                // Not moved: the newest point takes the new touch. At the very start it is drawn at
                // once, so a pen pressing down harder without moving grows the brush right away.
                *last = p;
                if self.window.len() == 1 {
                    out.push(p);
                }
                return;
            }
        }
        self.window.push(p);
        match self.window.len() {
            1 => out.push(p), // the start of the stroke
            2 => {}           // the first piece needs the point after it
            _ => {
                let n = self.window.len();
                let (p1, p2, p3) = (self.window[n - 3], self.window[n - 2], self.window[n - 1]);
                let p0 = if n >= 4 { self.window[n - 4] } else { mirror(&p2, &p1) };
                emit_curve(&p0, &p1, &p2, &p3, out);
                if n == 4 {
                    self.window.remove(0);
                }
            }
        }
    }
}

/// `b` reflected through `a` (a phantom control point before the start or after the end).
fn mirror(b: &PenSample, a: &PenSample) -> PenSample {
    PenSample { x: 2.0 * a.x - b.x, y: 2.0 * a.y - b.y, ..*a }
}

/// The centripetal Catmull-Rom piece from `p1` to `p2` (with neighbours `p0`, `p3`), cut into
/// straight pieces; appends every point after `p1`, ending exactly at `p2`.
fn emit_curve(p0: &PenSample, p1: &PenSample, p2: &PenSample, p3: &PenSample, out: &mut Vec<PenSample>) {
    let chord = p1.dist(p2);
    if chord < 1e-9 {
        out.push(*p2);
        return;
    }
    // Knot spacing: the square root of the distance (centripetal), never zero.
    let knot = |a: &PenSample, b: &PenSample| a.dist(b).sqrt().max(1e-4);
    let (t0, t1) = (0.0, knot(p0, p1));
    let t2 = t1 + knot(p1, p2);
    let t3 = t2 + knot(p2, p3);
    let point = |t: f64| -> (f64, f64) {
        let l = |a: (f64, f64), b: (f64, f64), ta: f64, tb: f64| {
            let (wa, wb) = ((tb - t) / (tb - ta), (t - ta) / (tb - ta));
            (a.0 * wa + b.0 * wb, a.1 * wa + b.1 * wb)
        };
        let (q0, q1, q2, q3) = ((p0.x, p0.y), (p1.x, p1.y), (p2.x, p2.y), (p3.x, p3.y));
        let a1 = l(q0, q1, t0, t1);
        let a2 = l(q1, q2, t1, t2);
        let a3 = l(q2, q3, t2, t3);
        let b1 = l(a1, a2, t0, t2);
        let b2 = l(a2, a3, t1, t3);
        l(b1, b2, t1, t2)
    };
    // Cut by the length of the control polygon around the piece (an upper bound of its own).
    let around = chord + 0.5 * (p0.dist(p1) + p2.dist(p3)).min(2.0 * chord);
    let n = ((around / MAX_PIECE).ceil() as usize).clamp(1, MAX_PIECES);
    for k in 1..=n {
        let u = k as f64 / n as f64;
        if k == n {
            out.push(*p2); // exactly the sample, whatever the rounding
        } else {
            let (x, y) = point(t1 + (t2 - t1) * u);
            out.push(PenSample::between(p1, p2, u, x, y));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(opts: StrokeOpts, pts: &[(f64, f64)]) -> Vec<PenSample> {
        let mut path = Path::new(opts);
        let mut out = Vec::new();
        for &(x, y) in pts {
            path.push(PenSample::at(x, y, 0.5), &mut out);
        }
        path.end(&mut out);
        out
    }

    #[test]
    fn with_nothing_on_samples_go_straight_through() {
        let pts = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)];
        let out = run(StrokeOpts::default(), &pts);
        assert_eq!(out.iter().map(|s| (s.x, s.y)).collect::<Vec<_>>(), pts);
    }

    #[test]
    fn the_curve_passes_through_every_sample_and_stays_smooth() {
        let opts = StrokeOpts { curve: true, ..StrokeOpts::default() };
        // A coarse circle: twelve samples, 30 degrees apart.
        let pts: Vec<(f64, f64)> =
            (0..=12).map(|i| (i as f64 * std::f64::consts::TAU / 12.0).sin_cos()).map(|(s, c)| (100.0 + 50.0 * c, 100.0 + 50.0 * s)).collect();
        let out = run(opts, &pts);
        for &(x, y) in &pts {
            assert!(out.iter().any(|s| s.x == x && s.y == y), "passes ({x}, {y})");
        }
        // Between the samples it follows the circle, not the chords (which sag 1.7 px inside it).
        // The first and last pieces have no sample beyond them to bend by: they only beat the chord.
        let off = |s: &PenSample| ((s.x - 100.0).hypot(s.y - 100.0) - 50.0).abs();
        let first = out.iter().position(|s| (s.x, s.y) == pts[1]).unwrap();
        let last = out.iter().position(|s| (s.x, s.y) == pts[pts.len() - 2]).unwrap();
        let inner = out[first..=last].iter().map(off).fold(0.0, f64::max);
        assert!(inner < 0.1, "off the circle by {inner}");
        let ends = out.iter().map(off).fold(0.0, f64::max);
        assert!(ends < 1.2, "the end pieces off by {ends}");
        // Short pieces, no gaps.
        for w in out.windows(2) {
            assert!(w[0].dist(&w[1]) <= MAX_PIECE + 1e-9);
        }
        assert_eq!((out[0].x, out[0].y), pts[0], "the start is drawn at once");
        assert_eq!(out.last().map(|s| (s.x, s.y)), pts.last().copied(), "the end once the pen lifts");
    }

    #[test]
    fn the_curve_trails_one_sample_until_the_pen_lifts() {
        let mut path = Path::new(StrokeOpts { curve: true, ..StrokeOpts::default() });
        let mut out = Vec::new();
        for (x, y) in [(0.0, 0.0), (10.0, 0.0), (20.0, 5.0)] {
            path.push(PenSample::at(x, y, 0.5), &mut out);
        }
        assert_eq!(out.last().map(|s| (s.x, s.y)), Some((10.0, 0.0)));
        path.end(&mut out);
        assert_eq!(out.last().map(|s| (s.x, s.y)), Some((20.0, 5.0)));
    }

    #[test]
    fn a_sharp_turn_does_not_loop() {
        let out = run(StrokeOpts { curve: true, ..StrokeOpts::default() }, &[(0.0, 0.0), (100.0, 0.0), (0.0, 1.0), (100.0, 1.0)]);
        // A uniform Catmull-Rom would swing far past the turning points; centripetal stays close.
        assert!(out.iter().all(|s| s.x > -5.0 && s.x < 105.0), "{:?}", out.iter().map(|s| s.x).fold(0.0, f64::max));
    }

    #[test]
    fn the_stabiliser_hangs_behind_and_catches_up() {
        let opts = StrokeOpts { stabilise: 10.0, ..StrokeOpts::default() };
        let mut path = Path::new(opts);
        let mut out = Vec::new();
        path.push(PenSample::at(0.0, 0.0, 0.5), &mut out);
        // Tremor inside the string's reach moves nothing.
        for (x, y) in [(3.0, 2.0), (-4.0, 1.0), (2.0, -5.0)] {
            path.push(PenSample::at(x, y, 0.5), &mut out);
        }
        assert!(out.iter().all(|s| (s.x, s.y) == (0.0, 0.0)));
        // A real move pulls the brush along, a string's length behind.
        path.push(PenSample::at(30.0, 0.0, 0.5), &mut out);
        assert_eq!((out.last().unwrap().x, out.last().unwrap().y), (20.0, 0.0));
        path.end(&mut out);
        assert_eq!((out.last().unwrap().x, out.last().unwrap().y), (30.0, 0.0), "caught up");
    }

    #[test]
    fn pen_data_is_interpolated_along_the_curve() {
        let mut path = Path::new(StrokeOpts { curve: true, ..StrokeOpts::default() });
        let mut out = Vec::new();
        let s = |x: f64, p: f64, tilt: f64, twist: f64, time: f64| PenSample {
            x,
            y: 0.0,
            pressure: p,
            tilt: Some((tilt, 0.0)),
            twist: Some(twist),
            time: Some(time),
        };
        path.push(s(0.0, 0.2, 10.0, 350.0, 0.0), &mut out);
        path.push(s(30.0, 0.8, 40.0, 10.0, 30.0), &mut out);
        path.end(&mut out);
        let mid = out.iter().find(|p| (p.x - 15.0).abs() < 1.0).unwrap();
        assert!((mid.pressure - 0.5).abs() < 0.05);
        assert!((mid.tilt.unwrap().0 - 25.0).abs() < 2.0);
        assert!((mid.time.unwrap() - 15.0).abs() < 1.5);
        let twist = mid.twist.unwrap().rem_euclid(360.0);
        assert!(twist > 355.0 || twist < 5.0, "the short way round through 0, not through 180: {twist}");
    }
}
