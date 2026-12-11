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

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Key {
    /// Each of the four channels on its own (shrinks or grows the opaque area).
    Channels,
    /// The whole pixel that is lightest / darkest (colours stay as they were).
    Brightness,
}

/// How light a pixel looks on white paper.
pub(super) fn paper_light(p: u32) -> u32 {
    let [r, g, b, a] = p.to_ne_bytes();
    (54 * r as u32 + 183 * g as u32 + 18 * b as u32) / 255 + (255 - a as u32)
}

pub(super) fn pick(c: &[u32; 5], take_min: bool, key: Key) -> u32 {
    match key {
        Key::Channels => {
            let mut o = c[0].to_ne_bytes();
            for &p in &c[1..] {
                let v = p.to_ne_bytes();
                for i in 0..4 {
                    o[i] = if take_min { o[i].min(v[i]) } else { o[i].max(v[i]) };
                }
            }
            u32::from_ne_bytes(o)
        }
        Key::Brightness => {
            let mut best = c[0];
            let mut best_key = paper_light(best);
            for &p in &c[1..] {
                let k = paper_light(p);
                if (take_min && k < best_key) || (!take_min && k > best_key) {
                    best = p;
                    best_key = k;
                }
            }
            best
        }
    }
}

/// One step of erosion (`take_min`) or dilation. With `rough`, each pixel keeps its old value
/// with that probability instead, which leaves the edge ragged.
pub(super) fn morph_step(
    src: &[u32],
    w: usize,
    h: usize,
    step: Step,
    take_min: bool,
    key: Key,
    rough: f32,
    seed: u32,
    n: u32,
) -> Vec<u32> {
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
        let (a, b, c) = (&src[ym * w..ym * w + w], &src[y * w..y * w + w], &src[yp * w..yp * w + w]);
        for (x, o) in row.iter_mut().enumerate() {
            let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let cand = match step {
                Step::Cross => [b[x], b[xm], b[xp], a[x], c[x]],
                Step::Hor => [b[x], b[xm], b[xp], b[x], b[x]],
                Step::Ver => [b[x], a[x], c[x], b[x], b[x]],
            };
            let mut v = pick(&cand, take_min, key);
            if rough > 0.0 && unit(hash3(x as u32, y as u32, seed ^ n.wrapping_mul(0x9E37_79B1))) < rough {
                v = b[x];
            }
            *o = v;
        }
    });
    out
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

pub(super) fn run_erosion(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let object = p.index("object");
    let key = if object == 2 { Key::Channels } else { Key::Brightness };
    // Eroding light areas takes the darkest neighbour; eroding dark areas takes the lightest.
    let erode_takes_min = object != 1;
    let phases: Vec<bool> = match p.index("operation") {
        0 => vec![erode_takes_min],
        1 => vec![!erode_takes_min],
        2 => vec![erode_takes_min, !erode_takes_min],
        _ => vec![!erode_takes_min, erode_takes_min],
    };
    let radius = p.num("radius").round().max(1.0) as usize;
    let shape = p.index("shape");
    let rough = (p.num("roughness") / 100.0) as f32;
    let seed = p.num("seed") as u32;
    let mut cur = px.clone();
    let mut n = 0u32;
    for take_min in phases {
        for i in 0..radius {
            for &step in unit_steps(shape, i) {
                cur = morph_step(&cur, w, h, step, take_min, key, rough, seed, n);
                n += 1;
            }
        }
    }
    let strength = (p.num("strength") / 100.0) as f32;
    if strength < 1.0 {
        let orig = &px;
        par_chunks(&mut cur, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = lerp_pixel(orig[y * w + x], *o, strength);
            }
        });
    }
    cur
}
