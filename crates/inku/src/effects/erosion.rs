//! Erosion and dilation: each pass takes the darkest or lightest (or most / least opaque)
//! neighbour in a cross or a square.

use super::*;

pub(super) const EROSION: &[ParamDef] = &[
    ParamDef {
        key: "operation",
        label: "Operation",
        kind: Kind::Choice { options: &["Erode", "Dilate", "Open", "Close"], default: 0 },
        when: None,
    },
    ParamDef {
        key: "object",
        label: "Shapes are",
        kind: Kind::Choice { options: &["Light areas", "Dark areas", "Opaque pixels"], default: 1 },
        when: None,
    },
    ParamDef {
        key: "shape",
        label: "Brush shape",
        kind: Kind::Choice { options: &["Round", "Square", "Diamond", "Horizontal line", "Vertical line"], default: 0 },
        when: None,
    },
    ParamDef {
        key: "radius",
        label: "Radius",
        kind: Kind::Slider { min: 1.0, max: 50.0, step: 1.0, default: 3.0, unit: " px", canvas_max: Some(0.1) },
        when: None,
    },
    ParamDef {
        key: "roughness",
        label: "Roughness",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 0.0, unit: "%", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "seed",
        label: "Seed",
        kind: Kind::Slider { min: 0.0, max: 999.0, step: 1.0, default: 1.0, unit: "", canvas_max: None },
        when: None,
    },
    ParamDef {
        key: "strength",
        label: "Strength",
        kind: Kind::Slider { min: 0.0, max: 100.0, step: 1.0, default: 100.0, unit: "%", canvas_max: None },
        when: None,
    },
];

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Step {
    /// The pixel and its four neighbours.
    Cross,
    /// The pixel and its left and right neighbours.
    Hor,
    /// The pixel and the ones above and below.
    Ver,
}

pub(super) const CROSS: &[Step] = &[Step::Cross];

pub(super) const SQUARE: &[Step] = &[Step::Hor, Step::Ver];

pub(super) const ACROSS: &[Step] = &[Step::Hor];

pub(super) const DOWN: &[Step] = &[Step::Ver];

/// The steps that make the brush one pixel bigger, the `i`th time.
pub(super) fn unit_steps(shape: usize, i: usize) -> &'static [Step] {
    match shape {
        // An octagon: a diamond step, then a square one, and so on (close to a disc).
        0 => if i.is_multiple_of(2) { CROSS } else { SQUARE },
        1 => SQUARE,
        2 => CROSS,
        3 => ACROSS,
        _ => DOWN,
    }
}

/// Erosion's passes in order, for the GPU (`gpu_fx`): (step: 0 cross, 1 across, 2 down;
/// take the minimum; key: 0 channels, 1 brightness; the hash seed of its roughness), with the
/// roughness and the final strength. The same sequence `run_erosion` runs.
pub(crate) fn erosion_passes(p: &Params) -> (Vec<(u32, bool, u32, u32)>, f32, f32) {
    let object = p.index("object");
    let key = if object == 2 { 0 } else { 1 };
    let erode_takes_min = object != 1;
    let phases: Vec<bool> = match p.index("operation") {
        0 => vec![erode_takes_min],
        1 => vec![!erode_takes_min],
        2 => vec![erode_takes_min, !erode_takes_min],
        _ => vec![!erode_takes_min, erode_takes_min],
    };
    let radius = p.num("radius").round().max(1.0) as usize;
    let shape = p.index("shape");
    let seed = p.num("seed") as u32;
    let mut passes = Vec::new();
    let mut n = 0u32;
    for take_min in phases {
        for i in 0..radius {
            for &step in unit_steps(shape, i) {
                let code = match step {
                    Step::Cross => 0,
                    Step::Hor => 1,
                    Step::Ver => 2,
                };
                passes.push((code, take_min, key, seed ^ n.wrapping_mul(0x9E37_79B1)));
                n += 1;
            }
        }
    }
    (passes, (p.num("roughness") / 100.0) as f32, (p.num("strength") / 100.0) as f32)
}
