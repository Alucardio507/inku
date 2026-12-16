//! Blur: Gaussian (three box passes), motion blur along an angle, sharpening.

use super::*;

pub(super) const BLUR: &[ParamDef] = &[
    ParamDef {
        key: "technique",
        label: "Technique",
        kind: Kind::Choice {
            options: &["Gaussian", "Box", "Triangle", "Motion", "Bokeh", "Zoom", "Spin"],
            default: 0,
        },
        when: None,
    },
    ParamDef {
        key: "radius",
        label: "Radius",
        kind: Kind::Slider { min: 1.0, max: 300.0, step: 1.0, default: 8.0, unit: " px", canvas_max: Some(0.25) },
        when: None,
    },
    ParamDef {
        key: "axis",
        label: "Direction",
        kind: Kind::Choice { options: &["Both", "Horizontal only", "Vertical only"], default: 0 },
        when: only("technique", &[0, 1, 2]),
    },
    ParamDef {
        key: "angle",
        label: "Angle",
        kind: Kind::Angle { default: 0.0 },
        when: only("technique", &[3]),
    },
    ParamDef {
        key: "shape",
        label: "Aperture",
        kind: Kind::Choice { options: &["Disc", "Hexagon", "Pentagon"], default: 0 },
        when: only("technique", &[4]),
    },
    ParamDef {
        key: "boost",
        label: "Highlights",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 40.0, unit: "%", canvas_max: None },
        when: only("technique", &[4]),
    },
    ParamDef {
        key: "cx",
        label: "Centre X",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 50.0, unit: "%", canvas_max: None },
        when: only("technique", &[5, 6]),
    },
    ParamDef {
        key: "cy",
        label: "Centre Y",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 50.0, unit: "%", canvas_max: None },
        when: only("technique", &[5, 6]),
    },
];

/// Radii of three box blurs that together come very close to a Gaussian of deviation `sigma`.
pub(crate) fn gaussian_boxes(sigma: f64) -> [usize; 3] {
    let n = 3.0;
    let ideal = (12.0 * sigma * sigma / n + 1.0).sqrt();
    let mut wl = ideal.floor() as i64;
    if wl % 2 == 0 {
        wl -= 1;
    }
    let wl = wl.max(1);
    let wu = wl + 2;
    let m = ((12.0 * sigma * sigma - n * (wl * wl) as f64 - 4.0 * n * wl as f64 - 3.0 * n) / (-4.0 * wl as f64 - 4.0))
        .round() as i64;
    let radius = |i: i64| {
        let width = if i < m { wl } else { wu };
        ((width - 1) / 2) as usize
    };
    [radius(0), radius(1), radius(2)]
}
