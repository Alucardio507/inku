//! Pixel gravity: pixels fall in a direction until they land on others.

use super::*;

pub(super) const GRAVITY: &[ParamDef] = &[
    ParamDef {
        key: "direction",
        label: "Fall toward",
        kind: Kind::Angle { default: 270.0 },
        when: None,
    },
    ParamDef {
        key: "empty",
        label: "Empty space is",
        kind: Kind::Choice {
            options: &["Transparent pixels", "A colour", "Lighter than", "Darker than"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "colour",
        label: "Empty colour",
        kind: Kind::Colour { default: [255, 255, 255] },
        when: only("empty", &[1, 2, 3]),
    },
    ParamDef {
        key: "tolerance",
        label: "Colour tolerance",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 10.0, unit: "%", canvas_max: None },
        when: only("empty", &[1]),
    },
    ParamDef {
        key: "threshold",
        label: "Brightness limit",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 90.0, unit: "%", canvas_max: None },
        when: only("empty", &[2, 3]),
    },
    ParamDef {
        key: "amount",
        label: "Fall amount",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "variation",
        label: "Variation",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 0.0, unit: "%", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: None,
    },
];

pub(super) struct Fall {
    pub(super) mode: usize,
    pub(super) colour: [u8; 3],
    pub(super) tolerance: f32,
    pub(super) threshold: i32,
    pub(super) fill: u32,
    pub(super) amount: f64,
    pub(super) variation: f64,
    pub(super) seed: u32,
}

impl Fall {
    pub(super) fn new(p: &Params) -> Fall {
        let mode = p.index("empty");
        let colour = p.colour("colour");
        Fall {
            mode,
            colour,
            tolerance: (p.num("tolerance") / 100.0 * 441.67) as f32,
            threshold: (p.num("threshold") * 2.55).round() as i32,
            fill: if mode == 0 { 0 } else { pack_rgb(colour) },
            amount: p.num("amount") / 100.0,
            variation: p.num("variation") / 100.0,
            seed: p.num("seed") as u32,
        }
    }

    /// How much of its full fall every pixel of line `line` makes.
    pub(super) fn share(&self, line: usize) -> f64 {
        let rand = unit(hash3(self.seed, line as u32, 7)) as f64;
        (self.amount * (1.0 - self.variation * rand)).clamp(0.0, 1.0)
    }

    pub(super) fn is_empty(&self, p: u32) -> bool {
        let s = straight(p);
        if s[3] == 0 {
            return true;
        }
        match self.mode {
            0 => false,
            1 => {
                let d = ((s[0] as f32 - self.colour[0] as f32).powi(2)
                    + (s[1] as f32 - self.colour[1] as f32).powi(2)
                    + (s[2] as f32 - self.colour[2] as f32).powi(2))
                .sqrt();
                d <= self.tolerance
            }
            2 => luma8(s) >= self.threshold,
            _ => luma8(s) <= self.threshold,
        }
    }
}

/// One line of falling pixels. The solid pixels keep their order and settle at the end of the
/// line (or its start, `toward_start`); how far each goes is its full fall times `amount`. A
/// pixel further from the ground never falls less than one nearer to it, so none overlap.
pub(super) fn fall_line(line: usize, inp: &[u32], out: &mut [u32], toward_start: bool, f: &Fall) {
    let n = inp.len();
    let k = f.share(line);
    out.fill(f.fill);
    let at = |v: usize| if toward_start { n - 1 - v } else { v };
    let solid: Vec<usize> = (0..n).filter(|&v| !f.is_empty(inp[at(v)])).collect();
    let m = solid.len();
    for (j, &v) in solid.iter().enumerate() {
        let rest = n - m + j; // where it would end up if it fell all the way
        let fall = (k * (rest - v) as f64).round() as usize;
        out[at(v + fall)] = inp[at(v)];
    }
}

/// What the GPU needs for Gravity (`gpu_fx`), from the same `Fall` the CPU uses.
pub(crate) struct GravityPlan {
    pub layout: more::LineLayout,
    /// Per line, `Fall::share`.
    pub shares: Vec<f64>,
    /// 0 = only transparent pixels are empty; 1 = near the colour; 2 = lighter; 3 = darker.
    pub mode: u32,
    pub colour: [u8; 3],
    /// Mode 1: the largest squared colour distance (a whole number) that still counts as
    /// near: `sqrt(d2) <= tolerance` in floats, as `is_empty` asks, for every d2 up to it.
    pub near: u32,
    pub threshold: i32,
    pub fill: u32,
}

pub(crate) fn gravity_plan(p: &Params, w: usize, h: usize) -> GravityPlan {
    let f = Fall::new(p);
    let layout = more::line_layout(w, h, p.num("direction"));
    let shares = (0..layout.lines.len()).map(|n| f.share(n)).collect();
    // (Squared distances are whole numbers up to 3 * 255^2; the float square root only grows.)
    let max = 3 * 255 * 255;
    let (mut lo, mut hi) = (0u32, max + 1);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if (mid as f32).sqrt() <= f.tolerance { lo = mid + 1 } else { hi = mid }
    }
    // (A tolerance is never negative, so a distance of 0 always counts: `lo` is at least 1.)
    let near = lo.saturating_sub(1);
    GravityPlan { layout, shares, mode: f.mode.min(3) as u32, colour: f.colour, near, threshold: f.threshold, fill: f.fill }
}

pub(super) fn run_gravity(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let fall = Fall::new(p);
    // The pixels fall toward the end of every line, the lines running the way the wheel points.
    more::run_along(&px, w, h, p.num("direction"), |line, i, o| fall_line(line, i, o, false, &fall))
}
