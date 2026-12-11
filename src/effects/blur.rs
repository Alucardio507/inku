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

/// A box blur of radius `r` along one line (the line's ends repeat outward).
pub(super) fn box_line(inp: &[[f32; 4]], out: &mut [[f32; 4]], r: usize) {
    let n = inp.len();
    if n == 0 {
        return;
    }
    if r == 0 {
        out.copy_from_slice(inp);
        return;
    }
    let at = |i: isize| inp[i.clamp(0, n as isize - 1) as usize];
    let r = r as isize;
    let win = (2 * r + 1) as f64;
    let mut sum = [0f64; 4];
    for k in -r..=r {
        let v = at(k);
        for c in 0..4 {
            sum[c] += v[c] as f64;
        }
    }
    for i in 0..n as isize {
        let o = &mut out[i as usize];
        for c in 0..4 {
            o[c] = (sum[c] / win) as f32;
        }
        let (add, sub) = (at(i + r + 1), at(i - r));
        for c in 0..4 {
            sum[c] += add[c] as f64 - sub[c] as f64;
        }
    }
}

/// One line through a chain of box blurs.
pub(super) fn blur_line(inp: &[u32], out: &mut [u32], radii: &[usize]) {
    let n = inp.len();
    let mut a: Vec<[f32; 4]> = inp.iter().map(|&p| unpack(p)).collect();
    let mut b = vec![[0f32; 4]; n];
    for &r in radii {
        box_line(&a, &mut b, r);
        std::mem::swap(&mut a, &mut b);
    }
    for (o, v) in out.iter_mut().zip(&a) {
        *o = pack(*v);
    }
}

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

/// Bilinear sample with the edge pixels repeating outward.
pub(super) fn sample(src: &[u32], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    let (xf, yf) = (x.floor(), y.floor());
    let (fx, fy) = (x - xf, y - yf);
    let cx = |v: f32| (v as isize).clamp(0, w as isize - 1) as usize;
    let cy = |v: f32| (v as isize).clamp(0, h as isize - 1) as usize;
    let (x0, x1, y0, y1) = (cx(xf), cx(xf + 1.0), cy(yf), cy(yf + 1.0));
    let (a, b, c, d) = (unpack(src[y0 * w + x0]), unpack(src[y0 * w + x1]), unpack(src[y1 * w + x0]), unpack(src[y1 * w + x1]));
    let mut o = [0f32; 4];
    for i in 0..4 {
        let top = a[i] + (b[i] - a[i]) * fx;
        let bottom = c[i] + (d[i] - c[i]) * fx;
        o[i] = top + (bottom - top) * fy;
    }
    o
}

/// Motion blur: the average along a line `len` pixels either way of the pixel.
pub(super) fn motion_blur(src: &[u32], w: usize, h: usize, len: f64, angle_deg: f64) -> Vec<u32> {
    let a = angle_deg.to_radians();
    let (dx, dy) = (a.cos() as f32, -(a.sin() as f32)); // (screen y points down)
    let steps = len.ceil().max(1.0) as i32;
    let norm = 1.0 / (2 * steps + 1) as f32;
    let mut out = vec![0u32; w * h];
    par_chunks(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut sum = [0f32; 4];
            for t in -steps..=steps {
                let s = sample(src, w, h, x as f32 + t as f32 * dx, y as f32 + t as f32 * dy);
                for c in 0..4 {
                    sum[c] += s[c];
                }
            }
            *o = pack([sum[0] * norm, sum[1] * norm, sum[2] * norm, sum[3] * norm]);
        }
    });
    out
}

pub(super) fn run_blur(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    let radius = p.num("radius").max(0.0);
    let technique = p.index("technique");
    match technique {
        4 => return more::bokeh(&px, w, h, radius, p.index("shape"), p.num("boost")),
        5 | 6 => return more::radial_blur(&px, w, h, radius, technique == 6, p.num("cx"), p.num("cy")),
        _ => {}
    }
    if technique == 3 {
        let angle = p.num("angle").rem_euclid(180.0);
        // Straight along a row or a column, the running sum is far faster than sampling.
        if angle == 0.0 {
            let r = [radius.round() as usize];
            return map_rows(&px, w, h, |_, i, o| blur_line(i, o, &r));
        }
        if angle == 90.0 {
            let r = [radius.round() as usize];
            return map_columns(&px, w, h, |_, i, o| blur_line(i, o, &r));
        }
        return motion_blur(&px, w, h, radius, angle);
    }
    let radii: Vec<usize> = match technique {
        0 => gaussian_boxes(radius).to_vec(),
        1 => vec![radius.round() as usize],
        _ => {
            let half = (radius / 2.0).ceil() as usize;
            vec![half, half]
        }
    };
    let axis = p.index("axis");
    let mut img = px;
    if axis != 2 {
        img = map_rows(&img, w, h, |_, i, o| blur_line(i, o, &radii));
    }
    if axis != 1 {
        img = map_columns(&img, w, h, |_, i, o| blur_line(i, o, &radii));
    }
    img
}
