//! Brush dynamics: what the pen does (sensors) shaping what the brush does (targets).
//!
//! Each target (size, opacity, flow, angle, the wet paint's pickup, length, colour load and touch-down) has one `Binding`:
//! an on/off switch, an output range, and up to `MAX_INPUTS` inputs. An input is a sensor read
//! through a response curve, giving 0..=1; several inputs multiply. The binding's value is then
//! `lo + (hi - lo) * response`, with (lo, hi) its range. A binding that is off keeps its range and
//! inputs, so switching it on again brings the same behaviour back.
//!
//! Everything here is plain `Copy` data (fixed capacities, no allocation), so a compiled brush can
//! be copied per sample and evaluated on any thread. Presets store it as RON (`brush::preset`).
//!
//! Sensors read a `Sample` built by the stroke for every pen sample (`brush::path` fills in what the
//! pen reports: pressure, tilt, barrel rotation, time; the stroke adds distance and speed). What a
//! device does not report reads as a resting value: no tilt, no rotation.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// What the stroke knows about one pen sample, for the sensors to read.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sample {
    /// Pen pressure 0..=1 (the mouse gets the pressure that draws the tool's default size).
    pub pressure: f64,
    /// Distance travelled along the stroke so far, in canvas pixels.
    pub distance: f64,
    /// Pen tilt (degrees towards +x and +y, each -90..=90; `None`: the device has no tilt).
    pub tilt: Option<(f64, f64)>,
    /// Barrel rotation in degrees (`None`: the device has none).
    pub twist: Option<f64>,
    /// Time since the stroke began, in milliseconds.
    pub time: f64,
    /// How fast the pen moves, in canvas pixels per second (smoothed).
    pub speed: f64,
}

impl Sample {
    /// A sample at the very start of a stroke, with nothing but a pressure.
    pub fn at(pressure: f64) -> Sample {
        Sample { pressure, distance: 0.0, tilt: None, twist: None, time: 0.0, speed: 0.0 }
    }

    /// How far the pen leans from upright, 0..=90 degrees, and which way (radians, canvas
    /// convention: 0 = towards +x, a quarter turn = towards +y). Upright without tilt data.
    pub fn lean(&self) -> (f64, f64) {
        let Some((tx, ty)) = self.tilt else { return (0.0, 0.0) };
        let (tx, ty) = (tx.clamp(-89.9, 89.9).to_radians(), ty.clamp(-89.9, 89.9).to_radians());
        // The pen's direction is (tan tx, tan ty, 1): its angle from the vertical, and its heading.
        let (ux, uy) = (tx.tan(), ty.tan());
        let r = ux.hypot(uy);
        (r.atan().to_degrees(), if r > 1e-9 { uy.atan2(ux) } else { 0.0 })
    }
}

/// Something about the pen a brush can respond to. Every sensor reads 0..=1.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub enum Sensor {
    Pressure,
    /// Distance along the stroke: 0 where it starts, rising to 1 at `span` canvas pixels (a
    /// taper-in when it drives the size, a fade-in when it drives the opacity).
    Distance { span: f64 },
    /// Time since the stroke began: 0 at the start, 1 from `span` milliseconds on.
    Time { span: f64 },
    /// Pen speed: 0 standing still, 1 from `max` canvas pixels per second on.
    Speed { max: f64 },
    /// How far the pen leans: 0 upright, 1 at `max` degrees from upright or more.
    Tilt { max: f64 },
    /// Which way the pen leans, as a fraction of a turn (0 = towards +x, 0.25 = towards +y).
    Azimuth,
    /// Barrel rotation, as a fraction of a turn.
    Rotation,
}

impl Sensor {
    #[inline]
    pub fn read(self, s: &Sample) -> f64 {
        match self {
            Sensor::Pressure => s.pressure.clamp(0.0, 1.0),
            Sensor::Distance { span } => ramp(s.distance, span),
            Sensor::Time { span } => ramp(s.time, span),
            Sensor::Speed { max } => ramp(s.speed, max),
            Sensor::Tilt { max } => ramp(s.lean().0, max),
            Sensor::Azimuth => turns(s.lean().1),
            Sensor::Rotation => turns(s.twist.unwrap_or(0.0).to_radians()),
        }
    }
}

/// `v / span` clamped to 0..=1 (1 at once for a span of 0).
#[inline]
fn ramp(v: f64, span: f64) -> f64 {
    if span <= 0.0 { 1.0 } else { (v / span).clamp(0.0, 1.0) }
}

/// An angle in radians as a fraction of a turn, 0..1.
#[inline]
fn turns(radians: f64) -> f64 {
    radians.rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU
}

/// Most points a drawn response curve may have.
pub const MAX_POINTS: usize = 8;

/// How a sensor's 0..=1 becomes a response 0..=1.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Default)]
pub enum Curve {
    /// The target's own response for this tool: the tool's pressure gamma for size (`Power` with
    /// the gamma the tool was tuned with), linear for everything else.
    #[default]
    Default,
    Linear,
    /// `x^gamma`: above 1 a light touch does less, below 1 it does more.
    Power(f64),
    /// A drawn curve through up to `MAX_POINTS` points, smooth and never overshooting.
    Points(Points),
}

impl Curve {
    /// The response to `x` (clamped to 0..=1). `gamma` is the tool's own size gamma, which
    /// `Default` stands for when this is the size target's curve (1 otherwise).
    #[inline]
    pub fn eval(self, x: f64, gamma: f64) -> f64 {
        let x = x.clamp(0.0, 1.0);
        match self {
            Curve::Default => x.powf(gamma),
            Curve::Linear => x,
            Curve::Power(g) => x.powf(g.max(1e-6)),
            Curve::Points(p) => p.eval(x),
        }
    }

    /// The input that gives `response` (the curve is never decreasing; the smallest such input).
    pub fn inverse(self, response: f64, gamma: f64) -> f64 {
        let y = response.clamp(0.0, 1.0);
        match self {
            Curve::Default => y.powf(1.0 / gamma),
            Curve::Linear => y,
            Curve::Power(g) => y.powf(1.0 / g.max(1e-6)),
            Curve::Points(p) => {
                let (mut lo, mut hi) = (0.0, 1.0);
                for _ in 0..48 {
                    let mid = 0.5 * (lo + hi);
                    if p.eval(mid) < y { lo = mid } else { hi = mid }
                }
                hi
            }
        }
    }
}

/// The points of a drawn curve: x strictly rising, x and y in 0..=1. Stored as a plain list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Points {
    n: u8,
    xy: [[f64; 2]; MAX_POINTS],
}

impl Points {
    /// A curve through these points. They are sorted, clamped to 0..=1, cut to `MAX_POINTS`, and
    /// points sharing an x are merged; with fewer than two points left the curve is the diagonal.
    pub fn new(points: &[(f64, f64)]) -> Points {
        let mut v: Vec<[f64; 2]> = points
            .iter()
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|&(x, y)| [x.clamp(0.0, 1.0), y.clamp(0.0, 1.0)])
            .collect();
        v.sort_by(|a, b| a[0].total_cmp(&b[0]));
        v.dedup_by(|b, a| (b[0] - a[0]).abs() < 1e-9);
        if v.len() < 2 {
            v = vec![[0.0, 0.0], [1.0, 1.0]];
        }
        v.truncate(MAX_POINTS);
        let mut xy = [[0.0; 2]; MAX_POINTS];
        xy[..v.len()].copy_from_slice(&v);
        Points { n: v.len() as u8, xy }
    }

    pub fn points(&self) -> &[[f64; 2]] {
        &self.xy[..self.n as usize]
    }

    /// Monotone cubic interpolation (Fritsch–Carlson): smooth, through every point, and never
    /// overshooting, so a rising curve never dips. Flat before the first and after the last point.
    pub fn eval(&self, x: f64) -> f64 {
        let p = self.points();
        let n = p.len();
        if x <= p[0][0] {
            return p[0][1];
        }
        if x >= p[n - 1][0] {
            return p[n - 1][1];
        }
        let k = (1..n).find(|&k| x < p[k][0]).unwrap_or(n - 1) - 1;
        let slope = |i: usize| (p[i + 1][1] - p[i][1]) / (p[i + 1][0] - p[i][0]);
        // Tangents: the mean of the neighbouring slopes, zero at a turning point, then limited so
        // the segment cannot overshoot (Fritsch–Carlson).
        let tangent = |i: usize| -> f64 {
            if i == 0 {
                return slope(0);
            }
            if i == n - 1 {
                return slope(n - 2);
            }
            let (a, b) = (slope(i - 1), slope(i));
            if a * b <= 0.0 { 0.0 } else { 0.5 * (a + b) }
        };
        let d = slope(k);
        let (mut m0, mut m1) = (tangent(k), tangent(k + 1));
        if d == 0.0 {
            m0 = 0.0;
            m1 = 0.0;
        } else {
            let (a, b) = (m0 / d, m1 / d);
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m0 = t * a * d;
                m1 = t * b * d;
            }
        }
        let h = p[k + 1][0] - p[k][0];
        let t = (x - p[k][0]) / h;
        let (t2, t3) = (t * t, t * t * t);
        let y = (2.0 * t3 - 3.0 * t2 + 1.0) * p[k][1]
            + (t3 - 2.0 * t2 + t) * h * m0
            + (-2.0 * t3 + 3.0 * t2) * p[k + 1][1]
            + (t3 - t2) * h * m1;
        y.clamp(0.0, 1.0)
    }
}

impl Serialize for Points {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let v: Vec<(f64, f64)> = self.points().iter().map(|p| (p[0], p[1])).collect();
        v.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Points {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Points::new(&Vec::<(f64, f64)>::deserialize(d)?))
    }
}

/// One sensor through one curve.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Input {
    pub sensor: Sensor,
    #[serde(default)]
    pub curve: Curve,
}

/// Most inputs one target may combine.
pub const MAX_INPUTS: usize = 3;

/// A target's inputs (at most `MAX_INPUTS`, multiplied together). Stored as a plain list.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inputs {
    n: u8,
    list: [Input; MAX_INPUTS],
}

impl Inputs {
    pub fn new(inputs: &[Input]) -> Inputs {
        let n = inputs.len().min(MAX_INPUTS);
        let mut list = [Input { sensor: Sensor::Pressure, curve: Curve::Default }; MAX_INPUTS];
        list[..n].copy_from_slice(&inputs[..n]);
        Inputs { n: n as u8, list }
    }

    pub fn as_slice(&self) -> &[Input] {
        &self.list[..self.n as usize]
    }
}

impl Serialize for Inputs {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize(s)
    }
}

impl<'de> Deserialize<'de> for Inputs {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(Inputs::new(&Vec::<Input>::deserialize(d)?))
    }
}

/// How one target follows the pen (see the module notes).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub struct Binding {
    pub enabled: bool,
    /// The value at response 0 and at response 1 (`None`: the target's own; for size, the tool's
    /// smallest and largest size). For size it is a fraction of the largest size; for the other
    /// targets a fraction of the setting it modulates.
    #[serde(default)]
    pub range: Option<(f64, f64)>,
    pub inputs: Inputs,
}

impl Binding {
    fn pressure(enabled: bool, range: Option<(f64, f64)>) -> Binding {
        Binding { enabled, range, inputs: Inputs::new(&[Input { sensor: Sensor::Pressure, curve: Curve::Default }]) }
    }

    /// 0..=1: the product of every input's response. `gamma` stands in for `Curve::Default`.
    #[inline]
    pub fn response(&self, s: &Sample, gamma: f64) -> f64 {
        self.inputs.as_slice().iter().fold(1.0, |r, i| r * i.curve.eval(i.sensor.read(s), gamma))
    }

    /// `lo + (hi - lo) * response`.
    #[inline]
    pub fn value(&self, s: &Sample, (lo, hi): (f64, f64), gamma: f64) -> f64 {
        lo + (hi - lo) * self.response(s, gamma)
    }

    /// The pressure at which the response is `response` (other sensors ignored), for a mouse,
    /// which has no pressure of its own. 1 if no input reads the pressure.
    pub fn pressure_for(&self, response: f64, gamma: f64) -> f64 {
        self.inputs
            .as_slice()
            .iter()
            .find(|i| i.sensor == Sensor::Pressure)
            .map_or(1.0, |i| i.curve.inverse(response, gamma))
    }

    /// The same binding with its numbers made safe: ranges in 0..=1 and rising, curves finite.
    pub fn sanitized(mut self) -> Binding {
        self.range = self.range.map(|(lo, hi)| {
            let lo = if lo.is_finite() { lo.clamp(0.0, 1.0) } else { 0.0 };
            let hi = if hi.is_finite() { hi.clamp(lo, 1.0) } else { 1.0 };
            (lo, hi)
        });
        let fixed: Vec<Input> = self
            .inputs
            .as_slice()
            .iter()
            .map(|i| Input {
                sensor: {
                    let ok = |v: f64| if v.is_finite() && v >= 0.0 { v } else { 0.0 };
                    match i.sensor {
                        Sensor::Distance { span } => Sensor::Distance { span: ok(span) },
                        Sensor::Time { span } => Sensor::Time { span: ok(span) },
                        Sensor::Speed { max } => Sensor::Speed { max: ok(max) },
                        Sensor::Tilt { max } => Sensor::Tilt { max: ok(max) },
                        other => other,
                    }
                },
                curve: match i.curve {
                    Curve::Power(g) if !g.is_finite() || g <= 0.0 => Curve::Linear,
                    Curve::Power(g) => Curve::Power(g.clamp(0.05, 20.0)),
                    other => other,
                },
            })
            .collect();
        self.inputs = Inputs::new(&fixed);
        self
    }
}

/// Every target's binding.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(default)]
pub struct Dynamics {
    pub size: Binding,
    /// A fraction of the opacity setting.
    pub opacity: Binding,
    /// A fraction of the flow setting (how much each stamp builds up).
    pub flow: Binding,
    /// The footprint's turn, in turns (0..=1 is a full circle), added to the brush's direction
    /// (upright, random or following the stroke). For a footprint that is not a circle.
    pub angle: Binding,
    /// Blend tool: fractions of its pickup, length and colour-load settings.
    pub pickup: Binding,
    pub length: Binding,
    pub colour: Binding,
    /// Wet paint: a fraction of the touch-down dab (`preset::Wet::tap`), read at touch-down.
    pub tap: Binding,
}

impl Default for Dynamics {
    /// The brush as it always was: pressure changes the size (on the tool's own curve and range),
    /// and, once switched on, the opacity from 10% to 100% of the setting.
    fn default() -> Self {
        Dynamics {
            size: Binding::pressure(true, None),
            opacity: Binding::pressure(false, Some((0.1, 1.0))),
            flow: Binding::pressure(false, Some((0.1, 1.0))),
            // Switched on, the footprint turns with the way the pen leans.
            angle: Binding { enabled: false, range: Some((0.0, 1.0)), inputs: Inputs::new(&[Input { sensor: Sensor::Azimuth, curve: Curve::Linear }]) },
            pickup: Binding::pressure(false, Some((0.2, 1.0))),
            length: Binding::pressure(false, Some((0.2, 1.0))),
            colour: Binding::pressure(false, Some((0.0, 1.0))),
            // On: a light touch leaves a light mark (off: every touch-down lays the whole dab).
            tap: Binding::pressure(true, Some((0.0, 1.0))),
        }
    }
}

impl Dynamics {
    pub fn sanitized(self) -> Dynamics {
        Dynamics {
            size: self.size.sanitized(),
            opacity: self.opacity.sanitized(),
            flow: self.flow.sanitized(),
            angle: self.angle.sanitized(),
            pickup: self.pickup.sanitized(),
            length: self.length.sanitized(),
            colour: self.colour.sanitized(),
            tap: self.tap.sanitized(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_and_power_curves_are_the_plain_formulas() {
        // Bit for bit what the brush computed before dynamics existed.
        for p in [0.0, 0.13, 0.5, 0.77, 1.0, 1.4, -0.2] {
            assert_eq!(Curve::Default.eval(p, 1.4), p.clamp(0.0, 1.0).powf(1.4));
            assert_eq!(Curve::Linear.eval(p, 1.4), p.clamp(0.0, 1.0));
        }
        let b = Dynamics::default().opacity;
        let s = Sample::at(0.3);
        assert_eq!(b.value(&s, (0.1, 1.0), 1.0), 0.1 + (1.0 - 0.1) * 0.3, "non-size targets get gamma 1: linear");
    }

    #[test]
    fn inverse_undoes_every_curve() {
        let points = Curve::Points(Points::new(&[(0.0, 0.0), (0.3, 0.6), (0.7, 0.75), (1.0, 1.0)]));
        for curve in [Curve::Default, Curve::Linear, Curve::Power(2.2), Curve::Power(0.5), points] {
            for y in [0.0, 0.1, 0.42, 0.9, 1.0] {
                let x = curve.inverse(y, 1.4);
                assert!((curve.eval(x, 1.4) - y).abs() < 1e-9, "{curve:?} at {y}: {x}");
            }
        }
    }

    #[test]
    fn a_drawn_curve_passes_its_points_and_never_overshoots() {
        let p = Points::new(&[(1.0, 1.0), (0.0, 0.0), (0.5, 0.9), (0.6, 0.9), (0.5, 0.2)]);
        assert_eq!(p.points().len(), 4, "sorted, a duplicate x merged");
        for &[x, y] in p.points() {
            assert!((p.eval(x) - y).abs() < 1e-12);
        }
        // Rising data gives a rising curve, flat where the data is flat, never above the plateau.
        let mut prev = 0.0;
        for i in 0..=1000 {
            let y = p.eval(i as f64 / 1000.0);
            assert!(y + 1e-12 >= prev, "dips at {i}");
            assert!(y <= 1.0);
            prev = y;
        }
        for i in 0..=100 {
            let x = 0.5 + 0.1 * i as f64 / 100.0;
            assert!((p.eval(x) - 0.9).abs() < 1e-12, "the flat part stays flat");
        }
        assert_eq!(Points::new(&[(0.4, 0.4)]).points(), &[[0.0, 0.0], [1.0, 1.0]], "too few points: the diagonal");
    }

    #[test]
    fn inputs_multiply_and_distance_tapers_in() {
        let b = Binding {
            enabled: true,
            range: None,
            inputs: Inputs::new(&[
                Input { sensor: Sensor::Pressure, curve: Curve::Linear },
                Input { sensor: Sensor::Distance { span: 100.0 }, curve: Curve::Linear },
            ]),
        };
        assert_eq!(b.response(&Sample { pressure: 0.5, distance: 0.0, ..Sample::at(0.0) }, 1.0), 0.0);
        assert_eq!(b.response(&Sample { pressure: 0.5, distance: 50.0, ..Sample::at(0.0) }, 1.0), 0.25);
        assert_eq!(b.response(&Sample { pressure: 0.5, distance: 400.0, ..Sample::at(0.0) }, 1.0), 0.5);
        assert_eq!(b.pressure_for(0.25, 1.0), 0.25, "the mouse pressure comes from the pressure input");
    }

    #[test]
    fn dynamics_round_trip_through_ron_and_bad_numbers_are_made_safe() {
        let mut d = Dynamics::default();
        d.size.inputs = Inputs::new(&[
            Input { sensor: Sensor::Pressure, curve: Curve::Points(Points::new(&[(0.0, 0.1), (1.0, 1.0)])) },
            Input { sensor: Sensor::Distance { span: 80.0 }, curve: Curve::Power(0.5) },
        ]);
        let text = ron::to_string(&d).unwrap();
        assert_eq!(ron::from_str::<Dynamics>(&text).unwrap(), d, "{text}");
        // Missing targets take their defaults.
        assert_eq!(ron::from_str::<Dynamics>("()").unwrap(), Dynamics::default());
        let bad = Binding {
            enabled: true,
            range: Some((2.0, f64::NAN)),
            inputs: Inputs::new(&[Input { sensor: Sensor::Distance { span: -5.0 }, curve: Curve::Power(f64::INFINITY) }]),
        }
        .sanitized();
        assert_eq!(bad.range, Some((1.0, 1.0)));
        assert_eq!(bad.inputs.as_slice()[0], Input { sensor: Sensor::Distance { span: 0.0 }, curve: Curve::Linear });
    }

    #[test]
    fn pen_sensors_read_what_the_pen_reports() {
        let mut s = Sample::at(0.5);
        assert_eq!(Sensor::Tilt { max: 60.0 }.read(&s), 0.0, "no tilt data: upright");
        assert_eq!(Sensor::Rotation.read(&s), 0.0);
        s.tilt = Some((30.0, 0.0));
        assert!((Sensor::Tilt { max: 60.0 }.read(&s) - 0.5).abs() < 1e-9, "30 of 60 degrees");
        assert!(Sensor::Azimuth.read(&s).abs() < 1e-9, "leaning towards +x");
        s.tilt = Some((0.0, 45.0));
        assert!((Sensor::Azimuth.read(&s) - 0.25).abs() < 1e-9, "leaning towards +y: a quarter turn");
        s.tilt = Some((-45.0, 0.0));
        assert!((Sensor::Azimuth.read(&s) - 0.5).abs() < 1e-9);
        s.twist = Some(270.0);
        assert!((Sensor::Rotation.read(&s) - 0.75).abs() < 1e-9);
        s.speed = 300.0;
        s.time = 50.0;
        assert_eq!(Sensor::Speed { max: 600.0 }.read(&s), 0.5);
        assert_eq!(Sensor::Time { span: 200.0 }.read(&s), 0.25);
        // Leaning both ways adds up to more than either alone (the pen's true angle).
        s.tilt = Some((40.0, 40.0));
        assert!(s.lean().0 > 40.0 && s.lean().0 < 60.0);
    }
}
