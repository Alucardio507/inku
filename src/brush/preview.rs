//! A short stroke drawn with a preset, for the brush editor: the real engines on a small canvas,
//! so the preview shows exactly what the brush does (tip, grain, dynamics, wet paint, blend
//! modes), not a drawing of it.
//!
//! The stroke is an S across the strip, pressing from nothing to full and back, leaning the pen
//! from one side to the other and taking a steady second, so every sensor moves along it. Brushes
//! that change what is under them (wet paint, the eraser, blend modes other than the plain ones)
//! are drawn over colour bands, so what they do shows; plain ink over white paper. Always on the
//! CPU (`engine::on_cpu`): a preview is small and must not queue work behind the canvas's.

use crate::blend::{AlphaLock, BlendMode};
use crate::doc::Doc;
use crate::raster::IRect;
use crate::tool::{pixel, Tool};

use super::engine::on_cpu;
use super::path::PenSample;
use super::preset::BrushPreset;
use super::stroke::Stroke;

/// The ink the preview draws with (a blue-black, so mixes and modes still read).
pub const INK: (u8, u8, u8) = (34, 40, 64);

/// Samples along the stroke.
const SAMPLES: usize = 90;

/// Does this brush show best over colour (it changes what is under it)?
pub fn over_colour(tool: Tool, p: &BrushPreset) -> bool {
    match tool {
        Tool::Blend | Tool::Eraser => true,
        Tool::Pen => p.ink.wet || p.ink.alpha_lock != AlphaLock::Off || !matches!(p.ink.mode, BlendMode::Normal | BlendMode::Behind),
    }
}

/// Does the brush paint by what is already there and what is not (the alpha lock, Behind)? Its
/// preview paper then has gaps.
/// Wet paint (the Blend tool, wet ink) has only the alpha lock (`wet::kernels::locks_alpha`).
fn by_coverage(tool: Tool, p: &BrushPreset) -> bool {
    match tool {
        Tool::Eraser => false,
        Tool::Blend => p.ink.alpha_lock == AlphaLock::On,
        Tool::Pen if p.ink.wet => p.ink.alpha_lock == AlphaLock::On,
        Tool::Pen => p.ink.alpha_lock != AlphaLock::Off || p.ink.mode == BlendMode::Behind,
    }
}

/// The paper under the preview stroke: white, or (`over_colour`) diagonal bands of colour, every
/// other band left empty for a brush that paints `by_coverage`.
fn paper(w: i32, h: i32, tool: Tool, p: &BrushPreset) -> Doc {
    let gaps = by_coverage(tool, p);
    let mut d = if gaps { Doc::new(w, h) } else { Doc::paper(w, h, (255, 255, 255)) };
    if gaps || over_colour(tool, p) {
        const BANDS: [(u8, u8, u8); 4] = [(226, 76, 62), (246, 196, 70), (58, 118, 206), (245, 242, 232)];
        d.begin_stroke();
        let band = (w / 7).max(4);
        for y in 0..h {
            let mut x = -h;
            let mut k = 0;
            while x < w {
                let (r, g, b) = BANDS[k % BANDS.len()];
                // Slanted: each row starts its bands a little further left.
                let x0 = (x + (h - y) / 2).max(0);
                let x1 = (x + band + (h - y) / 2).min(w);
                if x0 < x1 && !(gaps && k % 2 == 1) {
                    d.fill_rect(IRect { x0, y0: y, x1, y1: y + 1 }, pixel(r, g, b, 255));
                }
                x += band;
                k += 1;
            }
        }
        d.end_stroke();
    }
    d
}

/// The preview of `preset` on `tool`, `w` x `h` pixels, premultiplied RGBA words as the document
/// stores them (`tool::pixel`). The brush is `size` pixels wide at full pressure.
pub fn render(tool: Tool, preset: &BrushPreset, w: i32, h: i32, size: f64) -> Vec<u32> {
    let (w, h) = (w.max(8), h.max(8));
    let mut doc = paper(w, h, tool, preset);
    let base = tool.style();
    let mut style = base.scaled(size / base.max_width.max(1e-6)).with_preset(preset);
    if tool == Tool::Pen {
        style = style.with_color(INK);
    }
    on_cpu(|| {
        doc.begin_stroke();
        let mut stroke = Stroke::new(style);
        let margin = size * 0.6 + 4.0;
        let (x0, x1) = (margin, w as f64 - margin);
        let (mid, amp) = (h as f64 * 0.5, (h as f64 * 0.5 - size * 0.5 - 2.0).max(0.0) * 0.8);
        for i in 0..SAMPLES {
            let t = i as f64 / (SAMPLES - 1) as f64;
            let lean = -40.0 + 80.0 * t;
            stroke.add_pen(
                &mut doc,
                PenSample {
                    x: x0 + (x1 - x0) * t,
                    y: mid - amp * (std::f64::consts::TAU * t).sin(),
                    pressure: (std::f64::consts::PI * t).sin().powf(0.8),
                    tilt: Some((lean, 20.0)),
                    twist: Some(360.0 * t),
                    time: Some(1000.0 * t),
                },
            );
        }
        stroke.end_path(&mut doc);
        stroke.finish(&mut doc);
        doc.end_stroke();
    });
    let mut out = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            out.push(doc.pixel_at(x, y));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ink_in(px: &[u32]) -> usize {
        px.iter().filter(|&&p| p != pixel(255, 255, 255, 255)).count()
    }

    #[test]
    fn every_tool_draws_a_visible_stroke() {
        let (w, h) = (240, 60);
        for tool in [Tool::Pen, Tool::Eraser, Tool::Blend] {
            let preset = BrushPreset::for_tool(tool);
            let blank = paper(w, h, tool, &preset);
            let before: Vec<u32> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).map(|(x, y)| blank.pixel_at(x, y)).collect();
            let after = render(tool, &preset, w, h, 20.0);
            let changed = before.iter().zip(&after).filter(|(a, b)| a != b).count();
            assert!(changed > 1500, "{tool:?}: only {changed} pixels changed");
        }
    }

    #[test]
    fn the_preview_shows_what_a_setting_changes() {
        let (w, h) = (240, 60);
        let pen = BrushPreset::for_tool(Tool::Pen);
        let plain = render(Tool::Pen, &pen, w, h, 20.0);
        // Without pressure the stroke keeps one width: its ends are as thick as its middle.
        let fixed = render(Tool::Pen, &pen.with(|p| p.dynamics.size.enabled = false), w, h, 20.0);
        let column = |px: &[u32], x: i32| (0..h).filter(|&y| px[(y * w + x) as usize] != pixel(255, 255, 255, 255)).count();
        assert!(column(&plain, 40) < column(&plain, 120) / 2, "pressure tapers the ends");
        assert!(column(&fixed, 40) + 2 >= column(&fixed, 120), "an even stroke");
        assert!(ink_in(&fixed) > 0);
        let chalk = render(Tool::Pen, &pen.with(|p| p.tip.shape = super::super::texture::TipShape::Chalk), w, h, 20.0);
        assert_ne!(chalk, plain);
        assert_eq!(render(Tool::Pen, &pen, w, h, 20.0), plain, "the same preset draws the same preview");
        for lock in [AlphaLock::On, AlphaLock::Inverse] {
            let p = pen.with(|p| p.ink.alpha_lock = lock);
            let blank = paper(w, h, Tool::Pen, &p);
            let changed = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).zip(render(Tool::Pen, &p, w, h, 20.0)).filter(|&((x, y), px)| blank.pixel_at(x, y) != px).count();
            assert!(changed > 500, "{lock:?}: only {changed} pixels changed");
        }
    }
}
