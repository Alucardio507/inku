//! The line walker: runs a line-by-line effect (sorting, gravity) along lines at any angle,
//! visiting every pixel exactly once.

use super::*;

/// The image cut into digital lines running at an angle: every pixel is on exactly one line, and
/// nothing is resampled. (Along the longer of the two axes each line takes one pixel per step.)
pub(super) struct Lines {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) along_x: bool,
    pub(super) slope: f64,
    pub(super) forward: bool,
    pub(super) kmin: i32,
    pub(super) count: usize,
}

impl Lines {
    pub(super) fn new(w: usize, h: usize, angle_deg: f64) -> Lines {
        let a = angle_deg.to_radians();
        let (dx, dy) = (a.cos(), -a.sin()); // (screen y points down)
        let along_x = dx.abs() >= dy.abs();
        let (slope, forward) = if along_x { (dy / dx, dx > 0.0) } else { (dx / dy, dy > 0.0) };
        let (steps, cross) = if along_x { (w, h) } else { (h, w) };
        let mut l = Lines { w, h, along_x, slope, forward, kmin: 0, count: 0 };
        let (o0, o1) = (l.offset(0), l.offset(steps.saturating_sub(1)));
        l.kmin = o0.min(o1);
        let kmax = cross as i32 - 1 + o0.max(o1);
        l.count = (kmax - l.kmin + 1).max(1) as usize;
        l
    }

    /// How far the line index runs ahead of the cross position, `i` steps along.
    pub(super) fn offset(&self, i: usize) -> i32 {
        (-self.slope * i as f64 + 0.5).floor() as i32
    }

    /// The flat indices of the pixels of line number `n`, in the order they are travelled.
    pub(super) fn cells(&self, n: usize, out: &mut Vec<usize>) {
        out.clear();
        let k = self.kmin + n as i32;
        let (steps, cross) = if self.along_x { (self.w, self.h) } else { (self.h, self.w) };
        for s in 0..steps {
            let i = if self.forward { s } else { steps - 1 - s };
            let c = k - self.offset(i);
            if c >= 0 && (c as usize) < cross {
                let (x, y) = if self.along_x { (i, c as usize) } else { (c as usize, i) };
                out.push(y * self.w + x);
            }
        }
    }
}

/// The lines `run_along` cuts the image into, for the GPU (`gpu_fx`): the very same pixels in the
/// same order. Line `n`'s `v`-th pixel: `s = start + v`, `i = forward ? s : steps - 1 - s`,
/// `c = kmin + n - offsets[i]`, at (i, c) along x, else (c, i).
pub(crate) struct LineLayout {
    pub along_x: bool,
    pub forward: bool,
    pub steps: usize,
    pub kmin: i32,
    pub offsets: Vec<i32>,
    /// Per line: its first step and its length (every line has at least one pixel).
    pub lines: Vec<(u32, u32)>,
}

pub(crate) fn line_layout(w: usize, h: usize, angle_deg: f64) -> LineLayout {
    let lines = Lines::new(w, h, angle_deg.rem_euclid(360.0));
    let (steps, cross) = if lines.along_x { (w, h) } else { (h, w) };
    let offsets: Vec<i32> = (0..steps).map(|i| lines.offset(i)).collect();
    let at = |s: usize| if lines.forward { s } else { steps - 1 - s };
    // The first step in 0..steps where `pred` turns true (`pred` false, then true).
    let first_true = |pred: &dyn Fn(usize) -> bool| {
        let (mut lo, mut hi) = (0usize, steps);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if pred(mid) { hi = mid } else { lo = mid + 1 }
        }
        lo
    };
    let cross = cross as i32;
    let ranges = (0..lines.count)
        .map(|n| {
            let k = lines.kmin + n as i32;
            let c = |s: usize| k - offsets[at(s)];
            // (Along a line the cross position only ever moves one way, so its pixels are one
            // run of steps: where it enters 0..cross, and where it leaves.)
            let rising = steps == 0 || c(steps - 1) >= c(0);
            let (start, end) = if rising {
                (first_true(&|s| c(s) >= 0), first_true(&|s| c(s) >= cross))
            } else {
                (first_true(&|s| c(s) < cross), first_true(&|s| c(s) < 0))
            };
            (start as u32, end.saturating_sub(start) as u32)
        })
        .collect();
    LineLayout { along_x: lines.along_x, forward: lines.forward, steps, kmin: lines.kmin, offsets, lines: ranges }
}

/// Runs `f(line number, line in, line out)` along every line of the image at `angle_deg`
/// (0 = rightwards, 90 = upwards, counter-clockwise), each line read in the direction it points.
/// Straight along the rows or columns it is the fast path; at other angles the pixels keep their
/// exact values and only move along their line.
pub fn run_along(
    src: &[u32],
    w: usize,
    h: usize,
    angle_deg: f64,
    f: impl Fn(usize, &[u32], &mut [u32]) + Sync,
) -> Vec<u32> {
    let a = angle_deg.rem_euclid(360.0);
    let reversed = |line: usize, i: &[u32], o: &mut [u32]| {
        let r: Vec<u32> = i.iter().rev().copied().collect();
        let mut t = vec![0u32; i.len()];
        f(line, &r, &mut t);
        for (d, s) in o.iter_mut().zip(t.iter().rev()) {
            *d = *s;
        }
    };
    if a == 0.0 {
        return map_rows(src, w, h, |y, i, o| f(y, i, o));
    }
    if a == 270.0 {
        return map_columns(src, w, h, |x, i, o| f(x, i, o));
    }
    if a == 180.0 {
        return map_rows(src, w, h, reversed);
    }
    if a == 90.0 {
        return map_columns(src, w, h, reversed);
    }
    let lines = Lines::new(w, h, a);
    let mut results: Vec<Vec<u32>> = vec![Vec::new(); lines.count];
    par_chunks(&mut results, 1, |n, slot| {
        let mut cells = Vec::new();
        lines.cells(n, &mut cells);
        let inp: Vec<u32> = cells.iter().map(|&i| src[i]).collect();
        let mut out = vec![0u32; inp.len()];
        if !inp.is_empty() {
            f(n, &inp, &mut out);
        }
        slot[0] = out;
    });
    let mut out = vec![0u32; w * h];
    let mut cells = Vec::new();
    for (n, line) in results.iter().enumerate() {
        lines.cells(n, &mut cells);
        for (&i, &v) in cells.iter().zip(line.iter()) {
            out[i] = v;
        }
    }
    out
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    /// `line_layout` names the very pixels `Lines::cells` travels, in order, at any angle.
    #[test]
    fn line_layout_matches_the_lines() {
        for &(w, h) in &[(37usize, 23usize), (64, 64), (5, 90)] {
            for angle in [0.0, 12.0, 33.0, 45.0, 90.0, 133.0, 180.0, 211.0, 270.0, 300.5, 359.0] {
                let lines = Lines::new(w, h, angle);
                let layout = line_layout(w, h, angle);
                assert_eq!(layout.lines.len(), lines.count);
                let mut cells = Vec::new();
                for n in 0..lines.count {
                    lines.cells(n, &mut cells);
                    let (start, len) = layout.lines[n];
                    let mine: Vec<usize> = (0..len as usize)
                        .map(|v| {
                            let s = start as usize + v;
                            let i = if layout.forward { s } else { layout.steps - 1 - s };
                            let c = (layout.kmin + n as i32 - layout.offsets[i]) as usize;
                            let (x, y) = if layout.along_x { (i, c) } else { (c, i) };
                            y * w + x
                        })
                        .collect();
                    assert_eq!(mine, cells, "{w}x{h} at {angle}: line {n}");
                }
            }
        }
    }
}
