//! Drawing helpers shared by the canvas overlays: lines, cards, the checkerboard, easing
//! and colour mixing.

use super::*;

/// The checkerboard shown on transparent canvas: the size of a square (screen pixels), how
/// strongly the light and the dark squares show at the brightest moment (opacity of white / of
/// black), and how long one full breath (in and out) takes. It never stops: it swells and
/// ebbs in one slow, even motion, and at the dimmest moment it is gone, so the canvas can be
/// seen as it will render.
pub(super) const CHECKER_CELL: f32 = 14.0;

pub(crate) const CHECKER_LIGHT: f32 = 0.045;

pub(crate) const CHECKER_DARK: f32 = 0.12;

pub(super) const CHECKER_PERIOD_S: f64 = 12.0;

/// 0 (checkerboard invisible) .. 1 (fully shown) at time `now_us`: a plain cosine, so it is
/// always moving, eases at both turning points and has no flat stretch anywhere. The dock's
/// thumbnails (thumb.rs) breathe on the same clock.
pub(crate) fn checker_fade(now_us: i64) -> f32 {
    // (A benchmark's screenshots must not depend on when they were taken.)
    let now_us = if FROZEN_CLOCK.load(std::sync::atomic::Ordering::Relaxed) { 0 } else { now_us };
    let t = now_us as f64 / 1_000_000.0 / CHECKER_PERIOD_S;
    (0.5 - 0.5 * (std::f64::consts::TAU * t).cos()) as f32
}

/// The checker is drawn at one of this many fade levels, and redrawn only when the level
/// changes (at most ~67 times a second, far less near its ends): the frames in between would
/// be the same picture. With the dither (gpu_canvas's finish pass, thumb.rs) each level step
/// moves only a few pixels by one 8-bit level, so it still reads as continuous.
pub(crate) const CHECKER_LEVELS: u32 = 256;

/// The fade level (0..CHECKER_LEVELS) at time `now_us`.
pub(crate) fn checker_level(now_us: i64) -> u32 {
    (checker_fade(now_us) * (CHECKER_LEVELS - 1) as f32).round() as u32
}

/// The fade (0..1) a level is drawn at.
pub(crate) fn level_fade(level: u32) -> f32 {
    level.min(CHECKER_LEVELS - 1) as f32 / (CHECKER_LEVELS - 1) as f32
}

/// Paint the checkerboard over `rect` (anchored at its top-left corner) with squares `cell` wide.
pub(super) fn draw_checker(snap: &gtk::Snapshot, rect: &graphene::Rect, cell: f32, fade: f32) {
    if fade < 0.004 || cell <= 0.0 {
        return;
    }
    let (x, y) = (rect.x(), rect.y());
    let light = gdk::RGBA::new(1.0, 1.0, 1.0, CHECKER_LIGHT * fade);
    let dark = gdk::RGBA::new(0.0, 0.0, 0.0, CHECKER_DARK * fade);
    // One 2x2 tile, repeated by the GPU over the whole rectangle.
    let tile = graphene::Rect::new(x, y, 2.0 * cell, 2.0 * cell);
    snap.push_repeat(rect, Some(&tile));
    snap.append_color(&light, &graphene::Rect::new(x, y, cell, cell));
    snap.append_color(&light, &graphene::Rect::new(x + cell, y + cell, cell, cell));
    snap.append_color(&dark, &graphene::Rect::new(x + cell, y, cell, cell));
    snap.append_color(&dark, &graphene::Rect::new(x, y + cell, cell, cell));
    snap.pop();
}

/// Each ripple is a gradient between two hues: near the changed pixels to far from them (and a
/// little across the picture). Undo runs from gold to coral pink, redo from cyan to violet.
pub(super) type Rgb = (f32, f32, f32);

/// Ease in-out, 0..1 to 0..1.
pub(super) fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The inverse of `smoothstep`.
pub(super) fn unsmooth(y: f32) -> f32 {
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if smoothstep(mid) < y { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

pub(super) fn mix_rgb(a: Rgb, b: Rgb, m: f32) -> Rgb {
    (a.0 + (b.0 - a.0) * m, a.1 + (b.1 - a.1) * m, a.2 + (b.2 - a.2) * m)
}

/// `#rrggbb` of a colour, for Pango markup.
pub(super) fn hex((r, g, b): (f32, f32, f32)) -> String {
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(r), c(g), c(b))
}

/// One straight line between screen points `width` px wide (as an edge of `line_loop`).
pub(super) fn line(snap: &gtk::Snapshot, a: (f64, f64), b: (f64, f64), width: f32, color: &gdk::RGBA) {
    let (dx, dy) = ((b.0 - a.0) as f32, (b.1 - a.1) as f32);
    let len = dx.hypot(dy);
    if len < 0.5 {
        return;
    }
    snap.save();
    snap.translate(&graphene::Point::new(a.0 as f32, a.1 as f32));
    snap.rotate(dy.atan2(dx).to_degrees());
    let h = width * 0.5;
    snap.append_color(color, &graphene::Rect::new(-h, -h, len + width, width));
    snap.restore();
}

pub(super) fn enter_canvas_space(snap: &gtk::Snapshot, v: &View) {
    snap.save();
    snap.translate(&graphene::Point::new(v.ox as f32, v.oy as f32));
    snap.rotate(v.angle as f32);
    snap.scale(v.sx() as f32, v.sy() as f32);
}

/// A filled rounded rectangle.
/// A closed polygon outline (screen points) `width` px wide, optionally dashed (on, off), made of
/// turned rectangles: GSK draws those on the GPU, where a stroked path is rasterised on the CPU
/// over its whole bounding box. Each edge reaches half the width past its ends, so corners close.
pub(super) fn line_loop(snap: &gtk::Snapshot, pts: &[(f64, f64)], width: f32, dash: Option<(f32, f32)>, color: &gdk::RGBA) {
    for i in 0..pts.len() {
        let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
        let (dx, dy) = ((b.0 - a.0) as f32, (b.1 - a.1) as f32);
        let len = dx.hypot(dy);
        if len < 0.5 {
            continue;
        }
        snap.save();
        snap.translate(&graphene::Point::new(a.0 as f32, a.1 as f32));
        snap.rotate(dy.atan2(dx).to_degrees());
        let h = width * 0.5;
        match dash {
            None => snap.append_color(color, &graphene::Rect::new(-h, -h, len + width, width)),
            Some((on, off)) => {
                let mut x = 0.0;
                while x < len {
                    snap.append_color(color, &graphene::Rect::new(x, -h, on.min(len - x), width));
                    x += on + off;
                }
            }
        }
        snap.restore();
    }
}

pub(super) fn rounded(snap: &gtk::Snapshot, r: graphene::Rect, radius: f32, fill: &gdk::RGBA) {
    snap.push_rounded_clip(&gsk::RoundedRect::from_rect(r, radius));
    snap.append_color(fill, &r);
    snap.pop();
}

/// The look of every floating panel: dark, rounded, a soft shadow and a hairline edge.
pub(super) fn card(snap: &gtk::Snapshot, r: graphene::Rect, radius: f32) {
    let rr = gsk::RoundedRect::from_rect(r, radius);
    snap.append_outset_shadow(&rr, &gdk::RGBA::new(0.0, 0.0, 0.0, 0.35), 0.0, 4.0, 0.0, 14.0);
    rounded(snap, r, radius, &gdk::RGBA::new(0.11, 0.12, 0.14, 0.92));
    let edge = || gdk::RGBA::new(1.0, 1.0, 1.0, 0.10);
    snap.append_border(&rr, &[1.0; 4], &[edge(), edge(), edge(), edge()]);
}

#[cfg(test)]
mod checker_tests {
    use super::{checker_fade, CHECKER_PERIOD_S};

    #[test]
    fn checkerboard_breathes_smoothly_between_hidden_and_shown() {
        let period_us = (CHECKER_PERIOD_S * 1_000_000.0) as i64;
        let step = 10_000; // 10 ms
        let (mut lo, mut hi, mut prev) = (1.0_f32, 0.0_f32, checker_fade(0));
        let mut t = 0;
        while t <= 2 * period_us {
            let f = checker_fade(t);
            assert!((0.0..=1.0).contains(&f), "fade {f} out of range at {t}");
            assert!((f - prev).abs() < 0.005, "fade jumps from {prev} to {f} at {t}");
            lo = lo.min(f);
            hi = hi.max(f);
            prev = f;
            t += step;
        }
        assert!(lo < 0.001, "at its dimmest it is gone, so the canvas shows as it renders (got {lo})");
        assert!(hi > 0.999, "and at its brightest the squares are easy to see (got {hi})");
    }

    #[test]
    fn checkerboard_never_rests_at_either_end() {
        let period_us = (CHECKER_PERIOD_S * 1_000_000.0) as i64;
        let n = 1000;
        let near_end = (0..n)
            .map(|i| checker_fade(i * period_us / n))
            .filter(|f| *f < 0.02 || *f > 0.98)
            .count();
        // A cosine spends about 18% of its time within 2% of its two ends; a flat stretch at
        // each end (the old shape) was about 45%.
        assert!(near_end < 250, "{near_end} of {n} samples sit at an end");
    }
}
