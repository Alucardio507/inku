//! Pixel sorting: runs of pixels along rows or columns, sorted by brightness, hue or
//! saturation, between thresholds.

use super::*;

pub(super) const SORT: &[ParamDef] = &[
    ParamDef {
        key: "direction",
        label: "Sort along",
        kind: Kind::Angle { default: 0.0 },
        when: None,
    },
    ParamDef {
        key: "by",
        label: "Sort by",
        kind: Kind::Choice {
            options: &["Brightness", "Hue", "Saturation", "Red", "Green", "Blue", "Opacity"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "order",
        label: "Order",
        kind: Kind::Choice { options: &["Ascending", "Descending"], default: 0 },
        when: None,
    },
    ParamDef {
        key: "mode",
        label: "Which pixels",
        kind: Kind::Choice {
            options: &["Whole line", "Brightness range", "Between edges", "Random lengths"],
            default: 1,
        },
        when: None,
    },
    ParamDef {
        key: "low",
        label: "Darkest sorted",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 25.0, unit: "%", canvas_max: None },
        when: only("mode", &[1]),
    },
    ParamDef {
        key: "high",
        label: "Lightest sorted",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 80.0, unit: "%", canvas_max: None },
        when: only("mode", &[1]),
    },
    ParamDef {
        key: "invert",
        label: "Invert range",
        kind: Kind::Toggle { default: false },
        when: only("mode", &[1]),
    },
    ParamDef {
        key: "edge",
        label: "Edge detail",
        kind: Kind::Slider { min: 1.0, max: 100.0, step: 1.0, default: 20.0, unit: "%", canvas_max: None },
        when: only("mode", &[2]),
    },
    ParamDef {
        key: "length",
        label: "Max run (0 = any)",
        kind: Kind::Slider { min: 0.0, max: 2000.0, step: 1.0, default: 0.0, unit: " px", canvas_max: Some(0.5) },
        when: None,
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: only("mode", &[3]),
    },
    ParamDef { key: "skip_clear", label: "Skip transparent", kind: Kind::Toggle { default: true }, when: None },
];

pub(super) struct SortCfg {
    pub(super) by: usize,
    pub(super) descending: bool,
    pub(super) mode: usize,
    pub(super) low: i32,
    pub(super) high: i32,
    pub(super) invert: bool,
    pub(super) edge: i32,
    pub(super) max_len: usize,
    pub(super) seed: u32,
    pub(super) skip_clear: bool,
}

/// Hue (0..360) and saturation (0..1) of straight colour bytes.
pub(super) fn hue_sat(s: [u8; 4]) -> (f32, f32) {
    let (r, g, b) = (s[0] as f32, s[1] as f32, s[2] as f32);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    if d <= 0.0 {
        return (0.0, 0.0);
    }
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (h * 60.0, d / max)
}

pub(super) fn sort_key(p: u32, c: &SortCfg) -> u32 {
    let s = straight(p);
    let k = match c.by {
        0 => luma8(s) as u32 * 256,
        1 => (hue_sat(s).0 * 64.0) as u32,
        2 => (hue_sat(s).1 * 65535.0) as u32,
        3 => s[0] as u32,
        4 => s[1] as u32,
        5 => s[2] as u32,
        _ => s[3] as u32,
    };
    if c.descending { u32::MAX - k } else { k }
}

pub(super) fn sort_line(line: usize, inp: &[u32], out: &mut [u32], c: &SortCfg) {
    out.copy_from_slice(inp);
    let n = inp.len();
    let qualifies = |p: u32| -> bool {
        if c.skip_clear && p.to_ne_bytes()[3] == 0 {
            return false;
        }
        if c.mode == 1 {
            let l = luma8(straight(p));
            return (l >= c.low && l <= c.high) != c.invert;
        }
        true
    };
    let mut rng = hash3(c.seed, line as u32, 0x5eed);
    let mut i = 0;
    while i < n {
        if !qualifies(inp[i]) {
            i += 1;
            continue;
        }
        let start = i;
        let limit = if c.mode == 3 {
            rng = hash32(rng);
            let top = if c.max_len == 0 { 64 } else { c.max_len };
            1 + (rng as usize % top.max(1))
        } else if c.max_len == 0 {
            n
        } else {
            c.max_len
        };
        let mut j = i + 1;
        while j < n && j - start < limit && qualifies(inp[j]) {
            if c.mode == 2 && (luma8(straight(inp[j - 1])) - luma8(straight(inp[j]))).abs() > c.edge {
                break;
            }
            j += 1;
        }
        if j - start >= 2 {
            out[start..j].sort_by_cached_key(|&p| sort_key(p, c));
        }
        i = j;
    }
}

impl SortCfg {
    pub(super) fn new(p: &Params) -> SortCfg {
        SortCfg {
            by: p.index("by"),
            descending: p.index("order") == 1,
            mode: p.index("mode"),
            low: (p.num("low").min(p.num("high")) * 2.55).round() as i32,
            high: (p.num("low").max(p.num("high")) * 2.55).round() as i32,
            invert: p.flag("invert"),
            edge: (p.num("edge") * 2.55).round() as i32,
            max_len: p.num("length").round().max(0.0) as usize,
            seed: p.num("seed") as u32,
            skip_clear: p.flag("skip_clear"),
        }
    }
}

/// Pixel Sort for the GPU (`gpu_fx`): the same settings and lines `run_sort` uses.
pub(crate) struct SortPlan {
    pub layout: more::LineLayout,
    /// by, descending, mode, low, high, invert, edge, max length, seed, skip transparent.
    pub words: [u32; 10],
}

pub(crate) fn sort_plan(p: &Params, w: usize, h: usize) -> SortPlan {
    let c = SortCfg::new(p);
    SortPlan {
        layout: more::line_layout(w, h, p.num("direction")),
        words: [
            c.by.min(6) as u32,
            u32::from(c.descending),
            c.mode.min(3) as u32,
            c.low as u32,
            c.high as u32,
            u32::from(c.invert),
            c.edge as u32,
            c.max_len.min(u32::MAX as usize) as u32,
            c.seed,
            u32::from(c.skip_clear),
        ],
    }
}

pub(super) fn run_sort(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let cfg = SortCfg::new(p);
    more::run_along(&px, w, h, p.num("direction"), |line, i, o| sort_line(line, i, o, &cfg))
}
