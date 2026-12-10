//! Colour choice: an OKLCH wheel, a hue ring with a lightness/chroma square inside it (the
//! square's chroma axis is stretched to the hue's own gamut, so it is filled with colour), and
//! under it a slider and a number for each of L, C and H. The sliders are painted with the colours
//! they pass through; Shift-drag (or Shift-scroll) on the square, the ring or a slider is the fine
//! control. A field under it all shows the colour as `oklch(L C H)` and takes that or a hex
//! colour, pasted or typed (Enter rewrites a hex as OKLCH). Under the sliders sits the pen's
//! opacity: a slider painted as a ramp from clear to the colour, over a checkerboard, and a number
//! in percent. Opacity belongs to the colour, so it is the pen's (what the canvas picker takes
//! along with the colour). Then the recent colours. The wheel's size follows the window's.
//!
//! Pieces
//!   * `oklch_to_rgb` / `rgb_to_oklch`, `parse_color` and `Geo` (where the ring and the square
//!     are, and the maths to go between a point and a colour) are plain functions, tested
//!     without a window.
//!   * the wheel is painted into cairo surfaces pixel by pixel (cairo has no conic gradient),
//!     on all CPU cores. The same ring routine draws the picker and the small icon on the dock.
//!   * `Picker` is the panel: the wheel, the sliders, the recent colours and the colour field.
//!   * `ColorPopover` shows a `Picker` in a panel inside the window (not a popover surface, which
//!     capped the frame rate). The same panel opens from the dock's colour
//!     button (growing out of it) or at the cursor (right click).
//!
//! As everywhere in the dock code, the canvas owns the colour. The picker only calls
//! `InkCanvas::set_color` and repaints itself from `InkCanvas::tool_panel()`. The one thing it
//! keeps is the hue, because a grey (or black) has no hue to get back from its RGB.

use crate::calc;
use crate::canvas::InkCanvas;
use crate::tool::MIN_OPACITY;
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use gdk::cairo;
use std::cell::{Cell, RefCell};
use std::f64::consts::{PI, SQRT_2};
use std::rc::Rc;
use std::sync::OnceLock;

pub(crate) use crate::color_math::{
    in_gamut, linear_to_rgb8, max_chroma, oklab_to_linear, oklch_to_linear, oklch_to_rgb,
    rgb_to_oklch, Rgb, CMAX,
};

/// The wheel's size before the window's size is known, the least and most it grows to, and the
/// share of the window's height it aims for: the bigger the window, the bigger the wheel.
const WHEEL_DEFAULT: f64 = 280.0;
const WHEEL_MIN: f64 = 230.0;
const WHEEL_MAX: f64 = 380.0;
const WHEEL_FRAC: f64 = 0.34;
const RING_FRAC: f64 = 0.115;
const PAD: i32 = 10;
/// Height of everything under the wheel (sliders, recent colours, the field).
const BELOW: f64 = 272.0;
const RING_L: f64 = 0.75;
const RING_C: f64 = 0.12;

/// The OKLCH hue ring's colours, one per 1/1024 turn (computed once: finding the gamut edge
/// for every pixel of the ring would be a waste).
const RING_STEPS: usize = 1024;
fn oklch_ring_colours() -> &'static [Rgb] {
    static LUT: OnceLock<Vec<Rgb>> = OnceLock::new();
    LUT.get_or_init(|| {
        (0..RING_STEPS)
            .map(|i| {
                let h = i as f64 / RING_STEPS as f64;
                oklch_to_rgb(RING_L, RING_C.min(max_chroma(RING_L, h)), h)
            })
            .collect()
    })
}

/// The colour of the hue ring at `hue`.
fn ring_colour(hue: f64) -> Rgb {
    oklch_ring_colours()[((hue.rem_euclid(1.0) * RING_STEPS as f64) as usize).min(RING_STEPS - 1)]
}

// ---- typed / pasted colours -----------------------------------------------------------------

/// What a colour field's text means.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Parsed {
    Rgb(Rgb),
    /// Lightness, chroma, hue in turns, as written (not yet brought into the gamut).
    Oklch(f64, f64, f64),
}

/// `#RGB`, `#RRGGBB` (with or without the `#`; an alpha part is ignored) or an OKLCH colour in
/// CSS notation: `oklch(0.7 0.15 150)`, `oklch(70% 0.15 150deg)`, with commas or a `/ alpha`
/// part if you like, or just the three numbers `0.7 0.15 150`. None if it is neither.
pub fn parse_color(text: &str) -> Option<Parsed> {
    let t = text.trim().to_ascii_lowercase();
    if t.starts_with("oklch") || t.contains(|c: char| c.is_whitespace() || c == ',') {
        parse_oklch(&t)
    } else {
        parse_hex(&t)
    }
}

fn parse_hex(t: &str) -> Option<Parsed> {
    let d = t.strip_prefix('#').unwrap_or(t);
    if !d.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |s: &str| u8::from_str_radix(s, 16).ok();
    match d.len() {
        3 => {
            let nib = |i: usize| byte(&d[i..i + 1]).map(|n| n * 17);
            Some(Parsed::Rgb((nib(0)?, nib(1)?, nib(2)?)))
        }
        6 | 8 => Some(Parsed::Rgb((byte(&d[0..2])?, byte(&d[2..4])?, byte(&d[4..6])?))),
        _ => None,
    }
}

fn parse_oklch(t: &str) -> Option<Parsed> {
    let s = t.trim();
    let s = s.strip_prefix("oklch").unwrap_or(s).trim_start();
    let s = s.strip_prefix('(').unwrap_or(s);
    let s = s.split(')').next()?; // anything after the closing bracket is ignored
    let s = s.split('/').next()?; // and so is an alpha part
    let parts: Vec<&str> = s.split(|c: char| c.is_whitespace() || c == ',').filter(|p| !p.is_empty()).collect();
    if parts.len() != 3 {
        return None;
    }
    let number = |p: &str| if p == "none" { Some(0.0) } else { p.parse::<f64>().ok().filter(|v| v.is_finite()) };
    let l = match parts[0].strip_suffix('%') {
        Some(n) => number(n)? / 100.0,
        None => number(parts[0])?,
    };
    let c = match parts[1].strip_suffix('%') {
        Some(n) => number(n)? / 100.0 * 0.4, // 100% is a chroma of 0.4, as in CSS
        None => number(parts[1])?,
    };
    // Hue: degrees by default. ("grad" before "rad": the one ends with the other.)
    let h = [("deg", 1.0), ("grad", 0.9), ("rad", 180.0 / PI), ("turn", 360.0)]
        .iter()
        .find_map(|(suffix, to_deg)| parts[2].strip_suffix(suffix).map(|n| number(n).map(|v| v * to_deg)))
        .unwrap_or_else(|| number(parts[2]))?;
    Some(Parsed::Oklch(l, c.max(0.0), h.rem_euclid(360.0) / 360.0))
}

fn format_oklch(l: f64, c: f64, h: f64) -> String {
    format!("oklch({:.3} {:.3} {:.1})", l, c, h * 360.0)
}

// ---- wheel geometry -------------------------------------------------------------------------

type P = (f64, f64);

/// Where things are in a square wheel of `size` logical pixels: the hue ring, and inside it the
/// lightness/chroma square (in a circle of radius `inner_r`).
#[derive(Clone, Copy, Debug)]
pub struct Geo {
    pub size: f64,
    pub ring_in: f64,
    pub ring_out: f64,
    inner_r: f64,
}

impl Geo {
    pub fn new(size: f64, ring_width: f64) -> Geo {
        let ring_out = size / 2.0 - size * 0.03;
        let ring_in = ring_out - ring_width;
        Geo { size, ring_in, ring_out, inner_r: ring_in - size * 0.045 }
    }

    fn centre(&self) -> P {
        (self.size / 2.0, self.size / 2.0)
    }

    /// Hue of the ring at `p` (the angle from the centre).
    pub fn hue_at(&self, p: P) -> f64 {
        let (cx, cy) = self.centre();
        (p.1 - cy).atan2(p.0 - cx).rem_euclid(2.0 * PI) / (2.0 * PI)
    }

    /// Is `p` on the ring (a little generous at the inner edge, for a fat fingertip or pen)?
    pub fn on_ring(&self, p: P) -> bool {
        let (cx, cy) = self.centre();
        (p.0 - cx).hypot(p.1 - cy) >= self.ring_in - 3.0
    }

    /// The OKLCH wheel's square (left, top, side): the biggest one that fits in the ring.
    fn square(&self) -> (f64, f64, f64) {
        let (cx, cy) = self.centre();
        let half = self.inner_r / SQRT_2;
        (cx - half, cy - half, 2.0 * half)
    }

    /// Lightness and chroma at `p`: lightness runs up the square, chroma to the right, from 0
    /// to `cmax` (see `plane_range`). Points outside the square give its nearest edge.
    pub fn lc_at(&self, p: P, cmax: f64) -> (f64, f64) {
        let (left, top, side) = self.square();
        let l = 1.0 - ((p.1 - top) / side).clamp(0.0, 1.0);
        let c = ((p.0 - left) / side).clamp(0.0, 1.0) * cmax;
        (l, c)
    }

    /// The colour a drag on the square picks at `p` for `hue`: (lightness, chroma to keep).
    /// Inside the hue's gamut that is just what is under the pointer. Outside it (past the
    /// gamut's edge, or out of the square altogether) it is the gamut's nearest point. The gamut
    /// is a lens with a sharp corner at its most colourful point (the cusp), so every pointer
    /// out beyond that corner, a whole wedge of directions, lands exactly on it: dragging far
    /// out right picks the most saturated colour however the hand wobbles, and only a clear move
    /// up or down slides it along the light or dark edge. The chroma kept is the one asked for
    /// further out (as `lc_at` gives it), so a later hue change can show more if it has room.
    pub fn pick_lc(&self, p: P, hue: f64) -> (f64, f64) {
        let cmax = plane_range(hue);
        let (l, c) = self.lc_at(p, cmax);
        let (left, top, side) = self.square();
        let inside = (left..=left + side).contains(&p.0) && (top..=top + side).contains(&p.1);
        if inside && c <= max_chroma(l, hue) {
            return (l, c);
        }
        let mut boundary = gamut_outline(hue);
        boundary.push((0.0, 0.0)); // (down the grey axis, back to black)
        let to_px = |(l, c): (f64, f64)| (left + c / cmax * side, top + (1.0 - l) * side);
        let mut best = (f64::INFINITY, boundary[0]);
        for w in boundary.windows(2) {
            let (a, b) = (to_px(w[0]), to_px(w[1]));
            let (dx, dy) = (b.0 - a.0, b.1 - a.1);
            let len2 = dx * dx + dy * dy;
            let t = if len2 > 0.0 { (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0) } else { 0.0 };
            let q = (a.0 + t * dx, a.1 + t * dy);
            let d = (p.0 - q.0).hypot(p.1 - q.1);
            if d < best.0 {
                let lc = (w[0].0 + t * (w[1].0 - w[0].0), w[0].1 + t * (w[1].1 - w[0].1));
                best = (d, lc);
            }
        }
        let (bl, bc) = best.1;
        let bl = bl.clamp(0.0, 1.0);
        // On the curved edge keep the further-out chroma asked for; on the grey axis, none.
        (bl, if bc > 1e-6 { c.max(bc) } else { 0.0 })
    }

    /// Where lightness `l` and chroma `c` sit in the square.
    pub fn lc_point(&self, l: f64, c: f64, cmax: f64) -> P {
        let (left, top, side) = self.square();
        (left + (c / cmax).clamp(0.0, 1.0) * side, top + (1.0 - l.clamp(0.0, 1.0)) * side)
    }

    /// The hue marker's place on the ring.
    pub fn ring_point(&self, hue: f64) -> P {
        let (cx, cy) = self.centre();
        let r = (self.ring_in + self.ring_out) / 2.0;
        let a = hue * 2.0 * PI;
        (cx + r * a.cos(), cy + r * a.sin())
    }
}

/// The most chroma any lightness can have at `hue` inside sRGB (the gamut's "cusp").
pub fn cusp_chroma(hue: f64) -> f64 {
    (1..=48).map(|i| max_chroma(i as f64 / 48.0, hue)).fold(0.0, f64::max)
}

/// The edge of `hue`'s gamut in the lightness/chroma plane, as (l, c) points from black up
/// the most colourful edge to white (the grey axis closes it). The cusp is found exactly and
/// is one of the points, so a pick that snaps to it gets the truly most saturated colour.
fn gamut_outline(hue: f64) -> Vec<(f64, f64)> {
    const N: usize = 96;
    let mut pts: Vec<(f64, f64)> = (0..=N).map(|i| {
        let l = i as f64 / N as f64;
        (l, max_chroma(l, hue))
    }).collect();
    pts[0].1 = 0.0; // (black and white have no chroma; the search leaves a crumb)
    pts[N].1 = 0.0;
    let k = (1..N).max_by(|&a, &b| pts[a].1.total_cmp(&pts[b].1)).unwrap_or(N / 2);
    let (mut lo, mut hi) = (pts[k - 1].0, pts[k + 1].0);
    for _ in 0..40 {
        let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if max_chroma(m1, hue) < max_chroma(m2, hue) { lo = m1 } else { hi = m2 }
    }
    let l = 0.5 * (lo + hi);
    let cusp = (l, max_chroma(l, hue));
    let at = if l < pts[k].0 { k } else { k + 1 };
    if cusp.1 >= pts[k].1 {
        pts.insert(at, cusp);
    }
    pts
}

/// What the right edge of the lightness/chroma square stands for at `hue`: just past the
/// cusp, so the whole gamut of that hue fills the square instead of a small corner of a
/// square sized for the most colourful hue of all.
pub fn plane_range(hue: f64) -> f64 {
    (cusp_chroma(hue) * 1.06).clamp(0.05, CMAX)
}

// ---- drawing --------------------------------------------------------------------------------

/// A blank ARGB32 surface for the wheel at display scale `sf`, and its side in device pixels.
fn blank(geo: Geo, sf: i32) -> Option<(cairo::ImageSurface, i32)> {
    let px = (geo.size * sf as f64).ceil() as i32;
    let surface = cairo::ImageSurface::create(cairo::Format::ARgb32, px, px).ok()?;
    surface.set_device_scale(sf as f64, sf as f64);
    Some((surface, px))
}

/// One pixel of a row of a cairo ARGB32 surface: a native-endian 32-bit word, colours premultiplied.
fn put_px(row: &mut [u8], x: usize, rgb: (f64, f64, f64), cover: f64) {
    let word = ((cover * 255.0).round() as u32) << 24
        | ((rgb.0 * cover).round() as u32) << 16
        | ((rgb.1 * cover).round() as u32) << 8
        | (rgb.2 * cover).round() as u32;
    let at = x * 4;
    if at + 4 <= row.len() {
        row[at..at + 4].copy_from_slice(&word.to_ne_bytes());
    }
}

/// Call `f(y, row)` for every pixel row `y` in `rows` of an image, spread over all CPU cores
/// (a big wheel on a HiDPI screen is a couple of million pixels, each with its own colour maths).
/// Every row is handed to exactly one call, so the result does not depend on the thread count.
fn fill_rows<F>(data: &mut [u8], stride: usize, rows: std::ops::Range<usize>, f: F)
where
    F: Fn(usize, &mut [u8]) + Send + Sync,
{
    let (start, end) = (rows.start, rows.end);
    if end <= start || stride == 0 || data.len() < end * stride {
        return;
    }
    let n = end - start;
    let region = &mut data[start * stride..end * stride];
    // Keep at most sixteen sizeable bands in flight. All application CPU kernels use the same
    // bounded Rayon pool; this Cairo cache no longer starts a fresh scoped-thread group per draw.
    let band_rows = n.div_ceil(16).max(1);
    let band_bytes = stride.saturating_mul(band_rows).max(stride);
    crate::compute::par_chunks(region, band_bytes, |band, chunk| {
        for (i, row) in chunk.chunks_mut(stride).enumerate() {
            f(start + band * band_rows + i, row);
        }
    });
}

/// The hue ring. It never changes (only with the display scale and the size), so it is drawn
/// once and kept: it is the expensive part (an angle and a colour for every pixel).
fn ring_surface(geo: Geo, sf: i32) -> Option<cairo::ImageSurface> {
    let (mut surface, px) = blank(geo, sf)?;
    let stride = surface.stride() as usize;
    let (cx, cy) = geo.centre();
    let scale = sf as f64;
    {
        let mut data = surface.data().ok()?;
        fill_rows(&mut data, stride, 0..px as usize, |y, row| {
            let py = (y as f64 + 0.5) / scale;
            for x in 0..px as usize {
                let p = ((x as f64 + 0.5) / scale, py);
                let d = (p.0 - cx).hypot(p.1 - cy);
                if d < geo.ring_in - 1.0 || d > geo.ring_out + 1.0 {
                    continue; // cheap exit before any trigonometry
                }
                let cover = (d - geo.ring_in + 0.5).clamp(0.0, 1.0) * (geo.ring_out - d + 0.5).clamp(0.0, 1.0);
                if cover > 0.0 {
                    let c = ring_colour(geo.hue_at(p));
                    put_px(row, x, (c.0 as f64, c.1 as f64, c.2 as f64), cover);
                }
            }
        });
    }
    Some(surface)
}

/// The OKLCH square for `hue`: lightness up, chroma to the right (0 up to `plane_range(hue)`).
/// What the sRGB screen cannot show at that hue is left empty, so the square shows the real gamut.
fn square_surface(geo: Geo, sf: i32, hue: f64) -> Option<cairo::ImageSurface> {
    let (mut surface, px) = blank(geo, sf)?;
    let stride = surface.stride() as usize;
    let (left, top, side) = geo.square();
    let cmax = plane_range(hue);
    let (sin_h, cos_h) = (hue * 2.0 * PI).sin_cos();
    let scale = sf as f64;
    let range = |a: f64| {
        (
            (((a * scale).floor() as i32) - 1).clamp(0, px) as usize,
            (((a + side) * scale).ceil() as i32 + 1).clamp(0, px) as usize,
        )
    };
    let ((x0, x1), (y0, y1)) = (range(left), range(top));
    // At 1x the gamut's edge is anti-aliased by sampling each pixel 2x2; at 2x and above
    // one sample per pixel is already smooth.
    let n = if sf <= 1 { 2 } else { 1 };
    {
        let mut data = surface.data().ok()?;
        fill_rows(&mut data, stride, y0..y1, |y, row| {
            for x in x0..x1 {
                let (mut hit, mut sum) = (0u32, (0.0, 0.0, 0.0));
                for sy in 0..n {
                    for sx in 0..n {
                        let q = (
                            (x as f64 + (sx as f64 + 0.5) / n as f64) / scale,
                            (y as f64 + (sy as f64 + 0.5) / n as f64) / scale,
                        );
                        if q.0 < left || q.0 > left + side || q.1 < top || q.1 > top + side {
                            continue;
                        }
                        let l = 1.0 - (q.1 - top) / side;
                        let c = (q.0 - left) / side * cmax;
                        let lin = oklab_to_linear(l, c * cos_h, c * sin_h);
                        if in_gamut(lin) {
                            let (r, g, b) = linear_to_rgb8(lin);
                            hit += 1;
                            sum = (sum.0 + r as f64, sum.1 + g as f64, sum.2 + b as f64);
                        }
                    }
                }
                if hit > 0 {
                    let k = hit as f64;
                    put_px(row, x, (sum.0 / k, sum.1 / k, sum.2 / k), k / (n * n) as f64);
                }
            }
        });
    }
    Some(surface)
}

/// A round marker: filled with `fill`, with a white ring and a dark outline so it shows on anything.
/// A change of colour counts as finished this long after its last step (a scroll run, typing).
const CHANGE_SETTLE_MS: u64 = 450;

/// `#RRGGBB`.
fn hex((r, g, b): Rgb) -> String {
    format!("#{r:02X}{g:02X}{b:02X}")
}

/// A rounded rectangle (a circle when `radius` is half the size) filled with `c`, with a thin
/// outline that shows on dark and light colours alike.
fn swatch(cr: &cairo::Context, w: f64, h: f64, radius: f64, c: Rgb) {
    let r = radius.min(w * 0.5).min(h * 0.5);
    let (x0, y0, x1, y1) = (0.5, 0.5, w - 0.5, h - 0.5);
    cr.new_sub_path();
    cr.arc(x1 - r, y0 + r, r, -PI / 2.0, 0.0);
    cr.arc(x1 - r, y1 - r, r, 0.0, PI / 2.0);
    cr.arc(x0 + r, y1 - r, r, PI / 2.0, PI);
    cr.arc(x0 + r, y0 + r, r, PI, 1.5 * PI);
    cr.close_path();
    cr.set_source_rgb(c.0 as f64 / 255.0, c.1 as f64 / 255.0, c.2 as f64 / 255.0);
    let _ = cr.fill_preserve();
    cr.set_source_rgba(1.0, 1.0, 1.0, 0.35);
    cr.set_line_width(1.0);
    let _ = cr.stroke();
}

fn marker(cr: &cairo::Context, (x, y): P, r: f64, fill: Rgb) {
    cr.new_path();
    cr.arc(x, y, r, 0.0, 2.0 * PI);
    cr.set_source_rgb(fill.0 as f64 / 255.0, fill.1 as f64 / 255.0, fill.2 as f64 / 255.0);
    let _ = cr.fill();
    cr.new_path();
    cr.arc(x, y, r, 0.0, 2.0 * PI);
    cr.set_line_width(2.5);
    cr.set_source_rgb(1.0, 1.0, 1.0);
    let _ = cr.stroke();
    cr.new_path();
    cr.arc(x, y, r + 1.75, 0.0, 2.0 * PI);
    cr.set_line_width(1.0);
    cr.set_source_rgba(0.0, 0.0, 0.0, 0.55);
    let _ = cr.stroke();
}

/// The small round icon for the dock's colour button: the OKLCH ring, and the current colour in a disc inside it.
pub fn icon(canvas: &InkCanvas) -> (gtk::DrawingArea, impl Fn() + use<>) {
    const SIZE: i32 = 34;
    let area = gtk::DrawingArea::new();
    area.set_content_width(SIZE);
    area.set_content_height(SIZE);
    area.set_halign(gtk::Align::Center);
    area.set_valign(gtk::Align::Center);
    let canvas = canvas.clone();
    let geo = Geo::new(SIZE as f64, 6.5);
    // The ring is drawn once per display scale; only the disc's fill follows the colour.
    let ring: RefCell<Option<(i32, cairo::ImageSurface)>> = RefCell::new(None);
    area.set_draw_func(move |a, cr, _, _| {
        let sf = a.scale_factor().max(1);
        let mut ring = ring.borrow_mut();
        if !matches!(&*ring, Some((s, _)) if *s == sf) {
            *ring = ring_surface(geo, sf).map(|surf| (sf, surf));
        }
        if let Some((_, surf)) = &*ring {
            let _ = cr.set_source_surface(surf, 0.0, 0.0);
            let _ = cr.paint();
        }
        let (r, g, b) = canvas.tool_panel().color;
        let (cx, cy) = geo.centre();
        cr.new_path();
        cr.arc(cx, cy, geo.inner_r, 0.0, 2.0 * PI);
        cr.set_source_rgb(r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
        let _ = cr.fill();
    });
    let redraw = area.clone();
    (area, move || redraw.queue_draw())
}

// ---- the picker panel -----------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Grab {
    Ring,
    /// The lightness/chroma square.
    Inner,
}

/// The three OKLCH axes, each with a slider of its own.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Axis {
    L,
    C,
    H,
    /// Opacity (alpha) of the pen. Not an OKLCH axis, but it has a slider of the same kind.
    A,
}

/// Height of a slider, and the room kept at its ends for the knob.
const TRACK_H: i32 = 32;
const TRACK_PAD: f64 = 13.0;
/// How much slower than the pointer a Shift-drag moves (fine control).
const FINE: f64 = 0.1;

/// One OKLCH slider row: a letter, a track painted with the colours along that axis, and a number.
struct Track {
    axis: Axis,
    area: gtk::DrawingArea,
    entry: gtk::Entry,
    row: gtk::Box,
}

impl Track {
    fn new(axis: Axis) -> Track {
        let (name, tip, entry_tip) = match axis {
            Axis::L => (
                "L",
                "Lightness. Drag, or scroll; hold Shift for fine control.",
                "Lightness in % (0 black - 100 white). Math works (*0.5). Enter applies.",
            ),
            Axis::C => (
                "C",
                "Chroma (colourfulness). The tick marks the most sRGB can show at this lightness and hue.\nDrag, or scroll; hold Shift for fine control.",
                "Chroma, 0 - 0.33 (a % means a share of 0.4, as in CSS). Math works. Enter applies.",
            ),
            Axis::H => (
                "H",
                "Hue. Drag, or scroll; hold Shift for fine control.",
                "Hue in degrees, 0 - 360. Math works (+30). Enter applies.",
            ),
            Axis::A => (
                "A",
                "Opacity of the pen (and of fills). Drag, or scroll; hold Shift for fine control.",
                "Opacity in % (1 - 100). Math works (-10). Enter applies.",
            ),
        };
        let label = gtk::Label::new(Some(name));
        label.add_css_class("ink-axis");
        label.set_width_chars(1);
        let area = gtk::DrawingArea::new();
        area.set_content_height(TRACK_H);
        area.set_hexpand(true);
        area.set_valign(gtk::Align::Center);
        area.set_tooltip_text(Some(tip));
        let entry = gtk::Entry::new();
        entry.add_css_class("ink-num");
        entry.set_width_chars(6);
        entry.set_max_width_chars(6);
        gtk::prelude::EditableExt::set_alignment(&entry, 0.5);
        entry.set_tooltip_text(Some(entry_tip));
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        row.append(&label);
        row.append(&area);
        row.append(&entry);
        Track { axis, area, entry, row }
    }
}

pub struct Picker {
    root: gtk::Box,
    area: gtk::DrawingArea,
    entry: gtk::Entry,
    /// The recent colours, newest first, as a row of swatches under the sliders.
    recent_row: gtk::Box,
    recent_btns: Vec<(gtk::Button, gtk::DrawingArea)>,
    recent: RefCell<Vec<Rgb>>,
    /// The canvas colour when the current change began (a drag, a scroll run, typing), so that
    /// only where a gesture ends joins the recent colours, not every colour along the way.
    base: Cell<Option<Rgb>>,
    /// A drag on the wheel or a slider is in progress: the change has not ended yet.
    held: Cell<bool>,
    /// Counts changes, so a pending "the change is over" timer can tell it is stale.
    change_gen: Cell<u64>,
    /// L, C, H and, last, the opacity slider.
    tracks: [Track; 4],
    /// The pen's opacity 0..=1, as the wheel has it (the canvas owns the real one, as with the colour).
    alpha: Cell<f64>,
    canvas: InkCanvas,
    geo: Cell<Geo>,
    /// The room the panel may use (the window), as told when it opens.
    avail: Cell<(f64, f64)>,
    /// What is being dragged (decided where the drag started).
    grab: Cell<Grab>,
    /// The drag's "effective" point and the last raw one: with Shift held the first moves
    /// slower than the second, which is how the wheel gets fine control.
    drag_eff: Cell<P>,
    drag_last: Cell<P>,
    /// A slider's Shift-drag: the value and pointer x it is relative to.
    fine_base: Cell<Option<(f64, f64)>>,
    /// The wheel's colour (lightness, chroma, hue in turns), kept (not derived from the canvas's
    /// 8-bit colour each time) so a marker never creeps while you drag it.
    /// `ok_c` is the chroma *asked for*: what shows is `eff_c`, the part of it that fits in sRGB
    /// at that lightness and hue, so going to white and back again does not lose the chroma.
    ok_l: Cell<f64>,
    ok_c: Cell<f64>,
    ok_h: Cell<f64>,
    /// The colour field has the keyboard: leave its text alone.
    editing: Cell<bool>,
    /// A field's text is being set by us, not typed.
    syncing: Cell<bool>,
    /// A colour change is waiting for the next frame (see `commit`).
    pending: Cell<bool>,
    /// Prevent a colour set by this wheel from being mistaken for an external colour change.
    committing: Cell<bool>,
    /// What the wheel edits: None = the pen (the canvas's colour and opacity).
    target: RefCell<Option<Target>>,
}

/// The wheel's images, kept between frames: the ring for a display scale and size, the
/// lightness/chroma square for a hue.
struct WheelImages {
    sf: i32,
    size: i32,
    ring: Option<cairo::ImageSurface>,
    hue_key: u64,
    inner: Option<cairo::ImageSurface>,
}

impl Picker {
    pub fn new(canvas: &InkCanvas) -> Rc<Picker> {
        let geo = Geo::new(WHEEL_DEFAULT, WHEEL_DEFAULT * RING_FRAC);
        let area = gtk::DrawingArea::new();
        area.set_content_width(WHEEL_DEFAULT as i32);
        area.set_content_height(WHEEL_DEFAULT as i32);
        area.set_halign(gtk::Align::Center);
        area.set_hexpand(false);

        // Recent colours: fixed slots (so the panel keeps its width), the unused ones hidden.
        let recent_row = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        recent_row.add_css_class("ink-recent");
        recent_row.set_homogeneous(true);
        let recent_btns: Vec<(gtk::Button, gtk::DrawingArea)> = (0..crate::settings::RECENT_COLOURS)
            .map(|_| {
                let area = gtk::DrawingArea::new();
                area.set_content_width(18);
                area.set_content_height(18);
                let b = gtk::Button::new();
                b.set_child(Some(&area));
                b.add_css_class("ink-swatch");
                b.set_focusable(false);
                recent_row.append(&b);
                (b, area)
            })
            .collect();
        // Monospace and a fixed width: a text that sets the width made the whole panel (wheel
        // included) change size on every colour change.
        let entry = gtk::Entry::new();
        entry.add_css_class("ink-hex");
        entry.set_hexpand(true);
        entry.set_width_chars(10);
        entry.set_max_width_chars(10);
        entry.set_placeholder_text(Some("#RRGGBB or oklch(0.7 0.15 150)"));
        entry.set_tooltip_text(Some("Type or paste a colour: #RRGGBB, or oklch(L C H) with H in degrees. Enter applies."));

        let tracks = [Track::new(Axis::L), Track::new(Axis::C), Track::new(Axis::H), Track::new(Axis::A)];
        let controls = gtk::Box::new(gtk::Orientation::Vertical, 4);
        for t in &tracks[..3] {
            controls.append(&t.row);
        }

        let root = gtk::Box::new(gtk::Orientation::Vertical, 10);
        root.set_size_request(WHEEL_DEFAULT as i32 + 2 * PAD, -1); // as wide as the wheel, always
        root.set_margin_top(PAD);
        root.set_margin_bottom(PAD);
        root.set_margin_start(PAD);
        root.set_margin_end(PAD);
        root.append(&area);
        root.append(&controls);
        root.append(&tracks[3].row); // opacity: part of the colour
        root.append(&recent_row);
        root.append(&entry);

        let rgb = canvas.tool_panel().color;
        let (ok_l, ok_c, ok_h) = rgb_to_oklch(rgb);
        let me = Rc::new(Picker {
            root,
            area,
            entry,
            recent_row,
            recent_btns,
            recent: RefCell::new(crate::settings::recent_colours()),
            base: Cell::new(None),
            held: Cell::new(false),
            change_gen: Cell::new(0),
            tracks,
            alpha: Cell::new(canvas.pen_opacity()),
            canvas: canvas.clone(),
            geo: Cell::new(geo),
            avail: Cell::new((0.0, 0.0)),
            grab: Cell::new(Grab::Ring),
            drag_eff: Cell::new((0.0, 0.0)),
            drag_last: Cell::new((0.0, 0.0)),
            fine_base: Cell::new(None),
            ok_l: Cell::new(ok_l),
            ok_c: Cell::new(ok_c),
            ok_h: Cell::new(ok_h),
            editing: Cell::new(false),
            syncing: Cell::new(false),
            pending: Cell::new(false),
            committing: Cell::new(false),
            target: RefCell::new(None),
        });
        me.connect_drawing();
        me.connect_drag();
        me.connect_scroll();
        me.connect_entry();
        me.connect_tracks();
        for (i, (button, area)) in me.recent_btns.iter().enumerate() {
            let weak = Rc::downgrade(&me);
            area.set_draw_func(move |_, cr, w, h| {
                if let Some(me) = weak.upgrade() {
                    if let Some(&c) = me.recent.borrow().get(i) {
                        swatch(cr, w as f64, h as f64, w.min(h) as f64 * 0.5, c);
                    }
                }
            });
            let weak = Rc::downgrade(&me);
            button.connect_clicked(move |_| {
                if let Some(me) = weak.upgrade() {
                    let c = me.recent.borrow().get(i).copied();
                    if let Some(c) = c {
                        me.jump_to(c);
                    }
                }
            });
        }
        me.refresh_swatches();
        me.sync();
        me
    }

    pub fn widget(&self) -> &gtk::Box {
        &self.root
    }

    // ---- size ----

    /// Tell the picker how much room the window gives it; the wheel takes a good share of it.
    pub fn set_available(&self, width: f64, height: f64) {
        self.avail.set((width, height));
        self.fit();
    }

    /// Size the wheel to the room there is: big when the window is big (more room to aim, and
    /// no empty window around a small wheel), never so big that the panel with its sliders and
    /// fields does not fit.
    fn fit(&self) {
        let (ow, oh) = self.avail.get();
        if ow < 1.0 || oh < 1.0 {
            return;
        }
        let room = oh - BELOW - 2.0 * EDGE as f64;
        // WHEEL_MIN only while it fits: in a very small window the wheel shrinks further rather
        // than pushing the panel past the window's edge.
        let size = room
            .min(oh * WHEEL_FRAC)
            .min(ow * 0.6)
            .min(WHEEL_MAX)
            .max(WHEEL_MIN.min(room))
            .max(120.0)
            .round();
        self.set_size(size);
    }

    fn set_size(&self, size: f64) {
        if (self.geo.get().size - size).abs() < 0.5 {
            return;
        }
        self.geo.set(Geo::new(size, size * RING_FRAC));
        self.area.set_content_width(size as i32);
        self.area.set_content_height(size as i32);
        self.root.set_size_request(size as i32 + 2 * PAD, -1);
        self.area.queue_draw();
    }

    // ---- colour state ----

    /// The colour being edited: the pen's, or the target's.
    fn colour(&self) -> Rgb {
        let target = self.target.borrow().clone();
        match target {
            Some(t) => (t.get)(),
            None => self.canvas.tool_panel().color,
        }
    }

    /// Set the colour being edited (the pen keeps its opacity).
    fn put_colour(&self, c: Rgb) {
        let target = self.target.borrow().clone();
        match target {
            Some(t) => (t.set)(c),
            None => self.canvas.set_color(c),
        }
    }

    /// Edit another colour than the pen's (None: the pen's again). A target has no opacity, so
    /// that slider goes; its colour is taken as it is (it does not join the recent colours).
    fn set_target(&self, target: Option<Target>) {
        if self.target.borrow().as_ref().map(|t| t.id) == target.as_ref().map(|t| t.id) {
            return;
        }
        self.end_change();
        self.tracks[3].row.set_visible(target.is_none());
        *self.target.borrow_mut() = target;
        let rgb = self.colour();
        let (l, c, h) = rgb_to_oklch(rgb);
        if c > 1e-4 {
            self.ok_h.set(h);
        }
        self.ok_l.set(l);
        self.ok_c.set(c);
        self.base.set(None);
    }

    /// The chroma that shows: the one asked for, as far as sRGB can have it at this lightness and hue.
    fn eff_c(&self) -> f64 {
        self.ok_c.get().min(max_chroma(self.ok_l.get(), self.ok_h.get()))
    }

    /// The colour the wheel's own state stands for.
    fn current_rgb(&self) -> Rgb {
        oklch_to_rgb(self.ok_l.get(), self.eff_c(), self.ok_h.get())
    }

    /// Follow the canvas's colour (it may have changed by picking). The hue is kept when the
    /// colour is grey or black, which have none of their own.
    pub fn sync(&self) {
        let rgb = self.colour();
        if self.current_rgb() != rgb {
            if !self.committing.get() && self.base.get().is_none() {
                // A colour from elsewhere (the canvas picker, a shortcut) joins the recent colours.
                self.push_recent(rgb);
            }
            let (l, c, h) = rgb_to_oklch(rgb);
            if c > 1e-4 {
                self.ok_h.set(h);
            }
            self.ok_l.set(l);
            self.ok_c.set(c);
        }
        if !self.pending.get() && self.target.borrow().is_none() {
            // (A change of the wheel's own that has not reached the canvas yet must not be undone.)
            self.alpha.set(self.canvas.pen_opacity());
        }
        if !self.editing.get() {
            self.show_text();
        }
        self.refresh_swatches();
        self.refresh_controls();
        self.area.queue_draw();
    }

    /// Show the recent colours as they are now.
    fn refresh_swatches(&self) {
        let now = self.colour();
        let recent = self.recent.borrow();
        self.recent_row.set_visible(!recent.is_empty());
        for (i, (button, area)) in self.recent_btns.iter().enumerate() {
            let colour = recent.get(i).copied();
            button.set_visible(colour.is_some());
            if let Some(c) = colour {
                button.set_tooltip_text(Some(&hex(c)));
                if c == now { button.add_css_class("current"); } else { button.remove_css_class("current"); }
            }
            area.queue_draw();
        }
    }

    /// Put `c` first in the recent colours (and remember them).
    fn push_recent(&self, c: Rgb) {
        {
            let mut recent = self.recent.borrow_mut();
            if recent.first() == Some(&c) {
                return;
            }
            recent.retain(|&r| r != c);
            recent.insert(0, c);
            recent.truncate(crate::settings::RECENT_COLOURS);
            crate::settings::set_recent_colours(&recent);
        }
        self.refresh_swatches();
    }

    /// Change to `c` at once (a recent swatch).
    fn jump_to(&self, c: Rgb) {
        self.end_change();
        let now = self.colour();
        if c == now {
            return;
        }
        self.committing.set(true);
        self.put_colour(c);
        self.committing.set(false);
        // (`sync` takes the new colour into the wheel's own state.)
        self.sync();
        self.push_recent(c);
    }

    /// A change of the wheel's own (drag, scroll, typing) reaches the canvas: remember where it
    /// started, if this is its first step.
    fn begin_change(&self) {
        if self.base.get().is_none() {
            self.base.set(Some(self.colour()));
        }
    }

    /// The change is over once nothing moved for a moment and no drag is held.
    fn end_change_later(self: &Rc<Self>) {
        let generation = self.change_gen.get().wrapping_add(1);
        self.change_gen.set(generation);
        let weak = Rc::downgrade(self);
        glib::timeout_add_local_once(std::time::Duration::from_millis(CHANGE_SETTLE_MS), move || {
            if let Some(me) = weak.upgrade() {
                if me.change_gen.get() == generation && !me.held.get() && !me.pending.get() {
                    me.end_change();
                }
            }
        });
    }

    /// Close the current change: where it ended joins the recent colours.
    fn end_change(&self) {
        let Some(base) = self.base.take() else { return };
        let now = self.colour();
        if now != base {
            self.push_recent(now);
        }
        self.refresh_swatches();
    }

    /// The panel is going away: forget what only makes sense while it is on screen. (A frame
    /// callback that never comes because the panel was hidden must not leave the picker
    /// waiting for it, and a field that lost the keyboard by being hidden is not still being typed in.)
    fn reset_transient(&self) {
        self.pending.set(false);
        self.editing.set(false);
        self.fine_base.set(None);
    }

    /// Put the colour in the field, as `oklch(L C H)` (a typed hex is rewritten so on Enter).
    fn show_text(&self) {
        let text = format_oklch(self.ok_l.get(), self.eff_c(), self.ok_h.get());
        if self.entry.text().as_str() != text {
            self.syncing.set(true);
            self.entry.set_text(&text);
            self.syncing.set(false);
        }
        self.entry.remove_css_class("error");
    }

    /// Take the colour written in the field, if it is one. OKLCH colours beyond what sRGB can
    /// show keep their lightness and hue and lose the chroma that does not fit.
    fn apply_text(self: &Rc<Self>) {
        let text = self.entry.text();
        let previous = self.colour();
        let next = match parse_color(text.as_str()) {
            Some(Parsed::Rgb(rgb)) => Some(rgb),
            Some(Parsed::Oklch(l, c, h)) => {
                self.ok_l.set(l.clamp(0.0, 1.0));
                self.ok_c.set(c.clamp(0.0, CMAX));
                self.ok_h.set(h);
                Some(self.current_rgb())
            }
            None => None,
        };
        if let Some(rgb) = next {
            if rgb != previous {
                self.begin_change();
            }
            self.committing.set(true);
            self.put_colour(rgb);
            self.committing.set(false);
        }
        self.sync();
        self.end_change_later();
    }

    // ---- the sliders ----

    fn axis_t(&self, axis: Axis) -> f64 {
        match axis {
            Axis::L => self.ok_l.get(),
            Axis::C => self.eff_c() / CMAX,
            Axis::H => self.ok_h.get(),
            Axis::A => self.alpha.get(),
        }
    }

    fn axis_text(&self, axis: Axis) -> String {
        match axis {
            Axis::L => format!("{:.1}", self.ok_l.get() * 100.0),
            Axis::C => format!("{:.3}", self.eff_c()),
            Axis::H => format!("{:.1}", self.ok_h.get() * 360.0),
            Axis::A => format!("{:.0}", self.alpha.get() * 100.0),
        }
    }

    /// Write an axis's real value in its field, even while the field has the keyboard.
    fn show_axis(&self, axis: Axis) {
        let Some(t) = self.tracks.iter().find(|t| t.axis == axis) else { return };
        let text = self.axis_text(axis);
        self.syncing.set(true);
        t.entry.set_text(&text);
        t.entry.set_position(-1);
        self.syncing.set(false);
        t.entry.remove_css_class("error");
    }

    /// Repaint the sliders and their numbers (a number being typed is left alone).
    fn refresh_controls(&self) {
        for t in &self.tracks {
            t.area.queue_draw();
            if t.entry.state_flags().contains(gtk::StateFlags::FOCUS_WITHIN) {
                continue;
            }
            let text = self.axis_text(t.axis);
            if t.entry.text().as_str() != text {
                self.syncing.set(true);
                t.entry.set_text(&text);
                self.syncing.set(false);
            }
            t.entry.remove_css_class("error");
        }
    }

    /// Set one axis from a number typed in its field. False if the text is not a number.
    fn apply_axis_text(&self, axis: Axis, text: &str) -> bool {
        let t = text.trim();
        let (num, percent) = match t.strip_suffix('%') {
            Some(n) => (n.trim(), true),
            None => (t, false),
        };
        // Math works (`50+10`, `*0.5` = half of what is there now), as in the other number fields.
        let now = match axis {
            Axis::L => self.ok_l.get() * 100.0,
            Axis::C => self.eff_c(),
            Axis::H => self.ok_h.get() * 360.0,
            Axis::A => self.alpha.get() * 100.0,
        };
        let Some(v) = calc::eval_from(num, now) else { return false };
        match axis {
            Axis::L => self.ok_l.set((v / 100.0).clamp(0.0, 1.0)),
            Axis::C => {
                let c = if percent { v / 100.0 * 0.4 } else { v };
                self.ok_c.set(c.clamp(0.0, CMAX));
            }
            Axis::H => self.ok_h.set(v.rem_euclid(360.0) / 360.0),
            Axis::A => self.alpha.set((v / 100.0).clamp(MIN_OPACITY, 1.0)),
        }
        true
    }

    /// Put an axis at `t` (0..1 along its slider).
    fn set_axis_t(self: &Rc<Self>, axis: Axis, t: f64) {
        let t = t.clamp(0.0, 1.0);
        match axis {
            Axis::L => self.ok_l.set(t),
            Axis::C => self.ok_c.set(t * CMAX),
            Axis::H => self.ok_h.set(t.min(0.9999)),
            Axis::A => self.alpha.set(t.clamp(MIN_OPACITY, 1.0)),
        }
        self.commit();
    }

    /// The pointer is at `x` (in the slider's own coordinates) while dragging a slider. With
    /// Shift the value moves at a tenth of the pointer's speed, from where it was.
    fn track_drag(self: &Rc<Self>, axis: Axis, x: f64, shift: bool) {
        let Some(t) = self.tracks.iter().find(|t| t.axis == axis) else { return };
        let span = (t.area.width() as f64 - 2.0 * TRACK_PAD).max(1.0);
        let value = if shift {
            let (v0, x0) = match self.fine_base.get() {
                Some(base) => base,
                None => {
                    let base = (self.axis_t(axis), x);
                    self.fine_base.set(Some(base));
                    base
                }
            };
            v0 + (x - x0) / span * FINE
        } else {
            self.fine_base.set(None);
            (x - TRACK_PAD) / span
        };
        self.set_axis_t(axis, value);
    }

    /// Step an axis (scroll wheel): `steps` notches, a tenth of a notch with `fine`.
    fn nudge(self: &Rc<Self>, axis: Axis, steps: f64, fine: bool) {
        let k = if fine { FINE } else { 1.0 };
        match axis {
            Axis::L => self.ok_l.set((self.ok_l.get() + steps * 0.01 * k).clamp(0.0, 1.0)),
            Axis::C => self.ok_c.set((self.eff_c() + steps * 0.005 * k).clamp(0.0, CMAX)),
            Axis::H => self.ok_h.set((self.ok_h.get() + steps / 360.0 * k).rem_euclid(1.0)),
            Axis::A => self.alpha.set((self.alpha.get() + steps * 0.01 * k).clamp(MIN_OPACITY, 1.0)),
        }
        self.commit();
    }

    /// One slider: its colours are the colours the axis passes through with the other two held
    /// where they are; what sRGB cannot show is dimmed, and a tick marks the chroma limit.
    fn draw_track(&self, axis: Axis, cr: &cairo::Context, w: f64, h: f64) {
        let (l, hue, c) = (self.ok_l.get(), self.ok_h.get(), self.eff_c());
        let bar_h = 17.0;
        let r = bar_h / 2.0;
        let (cy, x0, x1) = (h / 2.0, TRACK_PAD, w - TRACK_PAD);
        let span = (x1 - x0).max(1.0);

        // The bar: a rounded rectangle, filled with stripes of its colours.
        let bar = |cr: &cairo::Context| {
            cr.new_path();
            cr.arc(x0, cy, r, PI / 2.0, 3.0 * PI / 2.0);
            cr.arc(x1, cy, r, -PI / 2.0, PI / 2.0);
            cr.close_path();
        };
        let _ = cr.save();
        bar(cr);
        let _ = cr.clip();
        let start = x0 - r;
        let n = (((x1 + r) - start) / 2.0).ceil().max(1.0) as i32;
        let step = ((x1 + r) - start) / n as f64;
        if axis == Axis::A {
            // A checkerboard, and over it a ramp from clear to the colour as it is now.
            let cell = bar_h / 3.0;
            let cols = (((x1 + r) - start) / cell).ceil() as i32;
            for i in 0..cols {
                for j in 0..3 {
                    let g = if (i + j) % 2 == 0 { 0.80 } else { 0.55 };
                    cr.set_source_rgb(g, g, g);
                    cr.rectangle(start + i as f64 * cell, cy - r + j as f64 * cell, cell, cell);
                    let _ = cr.fill();
                }
            }
            let (pr, pg, pb) = self.current_rgb();
            let (pr, pg, pb) = (pr as f64 / 255.0, pg as f64 / 255.0, pb as f64 / 255.0);
            let ramp = cairo::LinearGradient::new(x0, 0.0, x1, 0.0);
            ramp.add_color_stop_rgba(0.0, pr, pg, pb, 0.0);
            ramp.add_color_stop_rgba(1.0, pr, pg, pb, 1.0);
            let _ = cr.set_source(&ramp);
            cr.rectangle(start, cy - r, (x1 + r) - start, bar_h);
            let _ = cr.fill();
        } else {
        for i in 0..n {
            let xc = start + (i as f64 + 0.5) * step;
            let t = ((xc - x0) / span).clamp(0.0, 1.0);
            let (rgb, shown) = match axis {
                Axis::L => (oklch_to_rgb(t, c.min(max_chroma(t, hue)), hue), true),
                Axis::C => {
                    let lin = oklch_to_linear(l, t * CMAX, hue);
                    (linear_to_rgb8(lin), in_gamut(lin))
                }
                Axis::H => (oklch_to_rgb(l, c.min(max_chroma(l, t)), t), true),
                Axis::A => (self.current_rgb(), true), // (drawn above)
            };
            cr.set_source_rgba(rgb.0 as f64 / 255.0, rgb.1 as f64 / 255.0, rgb.2 as f64 / 255.0, if shown { 1.0 } else { 0.22 });
            cr.rectangle(start + i as f64 * step, cy - r, step + 0.6, bar_h);
            let _ = cr.fill();
        }
        }
        let _ = cr.restore();
        bar(cr);
        cr.set_line_width(1.0);
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.22);
        let _ = cr.stroke();

        // Chroma: where the gamut ends at this lightness and hue.
        if axis == Axis::C {
            let x = x0 + (max_chroma(l, hue) / CMAX).clamp(0.0, 1.0) * span;
            cr.new_path();
            cr.move_to(x, cy - r - 3.0);
            cr.line_to(x, cy + r + 3.0);
            cr.set_line_width(1.5);
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.8);
            let _ = cr.stroke();
        }

        // The knob.
        let x = x0 + self.axis_t(axis).clamp(0.0, 1.0) * span;
        marker(cr, (x, cy), 6.5, self.current_rgb());
    }

    // ---- connecting the widgets ----

    fn connect_tracks(self: &Rc<Self>) {
        for t in &self.tracks {
            let axis = t.axis;

            let weak = Rc::downgrade(self);
            t.area.set_draw_func(move |_, cr, w, h| {
                if let Some(me) = weak.upgrade() {
                    me.draw_track(axis, cr, w as f64, h as f64);
                }
            });

            let drag = gtk::GestureDrag::new();
            drag.set_button(gdk::BUTTON_PRIMARY);
            let weak = Rc::downgrade(self);
            drag.connect_drag_begin(move |g, x, _| {
                if let Some(me) = weak.upgrade() {
                    me.held.set(true);
                    me.fine_base.set(None);
                    me.track_drag(axis, x, g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK));
                }
            });
            let weak = Rc::downgrade(self);
            drag.connect_drag_update(move |g, dx, _| {
                if let (Some(me), Some((sx, _))) = (weak.upgrade(), g.start_point()) {
                    me.track_drag(axis, sx + dx, g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK));
                }
            });
            let weak = Rc::downgrade(self);
            drag.connect_drag_end(move |_, _, _| {
                if let Some(me) = weak.upgrade() {
                    me.held.set(false);
                    me.end_change_later();
                }
            });
            t.area.add_controller(drag);

            let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
            let weak = Rc::downgrade(self);
            scroll.connect_scroll(move |sc, _, dy| {
                if let Some(me) = weak.upgrade() {
                    me.nudge(axis, -dy, sc.current_event_state().contains(gdk::ModifierType::SHIFT_MASK));
                }
                glib::Propagation::Stop
            });
            t.area.add_controller(scroll);

            // The number: every edit that is a number applies at once; the text is tidied when
            // the field lets go of the keyboard.
            let weak = Rc::downgrade(self);
            t.entry.connect_changed(move |e| {
                let Some(me) = weak.upgrade() else { return };
                if me.syncing.get() {
                    return;
                }
                let text = e.text();
                if me.apply_axis_text(axis, text.as_str()) {
                    e.remove_css_class("error");
                    me.commit();
                } else if text.is_empty() {
                    e.remove_css_class("error");
                } else {
                    e.add_css_class("error");
                }
            });
            let weak = Rc::downgrade(self);
            t.entry.connect_activate(move |_| {
                if let Some(me) = weak.upgrade() {
                    // Enter: what was typed (`50+10`, `*0.5`) is replaced by the number it came
                    // to, so it shows the maths ran and what the wheel really took (it may have
                    // been clamped). (`refresh_controls` leaves a field that has the keyboard alone.)
                    me.show_axis(axis);
                    me.refresh_controls();
                    me.canvas.grab_focus();
                }
            });
            let focus = gtk::EventControllerFocus::new();
            let weak = Rc::downgrade(self);
            focus.connect_leave(move |_| {
                if let Some(me) = weak.upgrade() {
                    me.refresh_controls();
                }
            });
            t.entry.add_controller(focus);
        }
    }

    fn connect_entry(self: &Rc<Self>) {
        // Every edit that makes a whole colour applies it at once (so pasting is enough, by
        // whatever route); the text itself is left alone until the field loses the keyboard.
        let weak = Rc::downgrade(self);
        self.entry.connect_changed(move |e| {
            let Some(me) = weak.upgrade() else { return };
            if me.syncing.get() {
                return;
            }
            let text = e.text();
            if parse_color(text.as_str()).is_some() {
                e.remove_css_class("error");
                me.apply_text();
            } else if text.is_empty() {
                e.remove_css_class("error");
            } else {
                e.add_css_class("error");
            }
        });
        let weak = Rc::downgrade(self);
        self.entry.connect_activate(move |_| {
            if let Some(me) = weak.upgrade() {
                me.editing.set(false);
                me.sync(); // tidy the text (or put the colour back if it was not one)
                me.canvas.grab_focus();
            }
        });
        let focus = gtk::EventControllerFocus::new();
        let weak = Rc::downgrade(self);
        focus.connect_enter(move |_| {
            if let Some(me) = weak.upgrade() {
                me.editing.set(true);
            }
        });
        let weak = Rc::downgrade(self);
        focus.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.editing.set(false);
                me.sync();
            }
        });
        self.entry.add_controller(focus);
    }

    fn connect_drawing(self: &Rc<Self>) {
        let me = Rc::downgrade(self);
        // The ring depends only on the display scale and the size, and the square only on the
        // hue (and those two): each is redrawn only when its own input changes.
        let cache: RefCell<Option<WheelImages>> = RefCell::new(None);
        self.area.set_draw_func(move |a, cr, _, _| {
            let Some(me) = me.upgrade() else { return };
            let sf = a.scale_factor().max(1);
            let geo = me.geo.get();
            let size = geo.size.round() as i32;
            let hue = me.ok_h.get();
            let key = (hue * 4096.0).round() as u64;
            let mut cache = cache.borrow_mut();
            if !matches!(&*cache, Some(c) if c.sf == sf && c.size == size) {
                *cache = Some(WheelImages { sf, size, ring: ring_surface(geo, sf), hue_key: u64::MAX, inner: None });
            }
            if let Some(c) = cache.as_mut() {
                if c.hue_key != key {
                    c.inner = square_surface(geo, sf, hue);
                    c.hue_key = key;
                }
                for surf in [&c.ring, &c.inner].into_iter().flatten() {
                    let _ = cr.set_source_surface(surf, 0.0, 0.0);
                    let _ = cr.paint();
                }
            }
            let k = (geo.size / 248.0).clamp(1.0, 1.7); // markers grow with the wheel
            marker(cr, geo.ring_point(hue), 7.5 * k, ring_colour(hue));
            let (l, c) = (me.ok_l.get(), me.eff_c());
            marker(cr, geo.lc_point(l, c, plane_range(hue)), 7.0 * k, oklch_to_rgb(l, c, hue));
        });
    }

    fn connect_drag(self: &Rc<Self>) {
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        let weak = Rc::downgrade(self);
        drag.connect_drag_begin(move |_, x, y| {
            if let Some(me) = weak.upgrade() {
                me.held.set(true);
                me.grab.set(if me.geo.get().on_ring((x, y)) { Grab::Ring } else { Grab::Inner });
                me.drag_eff.set((x, y));
                me.drag_last.set((x, y));
                me.drag_to((x, y));
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_update(move |g, dx, dy| {
            if let (Some(me), Some((sx, sy))) = (weak.upgrade(), g.start_point()) {
                // Hold Shift for fine control: the marker then moves at a tenth of the
                // pointer's speed (from wherever it is, with no jump when Shift goes up or down).
                let raw = (sx + dx, sy + dy);
                let k = if g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK) { FINE } else { 1.0 };
                let (last, eff) = (me.drag_last.get(), me.drag_eff.get());
                let next = (eff.0 + (raw.0 - last.0) * k, eff.1 + (raw.1 - last.1) * k);
                me.drag_last.set(raw);
                me.drag_eff.set(next);
                me.drag_to(next);
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_end(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.held.set(false);
                me.end_change_later();
            }
        });
        self.area.add_controller(drag);
    }

    /// Scroll over the wheel to turn the hue a degree at a time (Shift: a fifth of a degree).
    fn connect_scroll(self: &Rc<Self>) {
        let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::VERTICAL);
        let weak = Rc::downgrade(self);
        scroll.connect_scroll(move |sc, _, dy| {
            if let Some(me) = weak.upgrade() {
                let step = if sc.current_event_state().contains(gdk::ModifierType::SHIFT_MASK) { 0.2 } else { 1.0 };
                let d = -dy * step / 360.0;
                me.ok_h.set((me.ok_h.get() + d).rem_euclid(1.0));
                me.commit();
            }
            glib::Propagation::Stop
        });
        self.area.add_controller(scroll);
    }

    /// Follow the pointer to `p` (a point of the wheel).
    fn drag_to(self: &Rc<Self>, p: P) {
        let geo = self.geo.get();
        match self.grab.get() {
            // The hue changes; the chroma asked for stays (what shows is as much of it as the
            // new hue's gamut has room for).
            Grab::Ring => self.ok_h.set(geo.hue_at(p)),
            // Out of the gamut the marker goes to the gamut's nearest point (see `pick_lc`).
            Grab::Inner => {
                let (l, c) = geo.pick_lc(p, self.ok_h.get());
                self.ok_l.set(l);
                self.ok_c.set(c);
            }
        }
        self.commit();
    }

    /// The wheel and its fields redraw at once, but the colour goes to the canvas (title,
    /// dock, ...) at most once per frame, however many pointer events arrive in between.
    fn commit(self: &Rc<Self>) {
        self.refresh_controls();
        self.area.queue_draw();
        if self.pending.replace(true) {
            return;
        }
        if !self.area.is_mapped() {
            // Not on screen, so there is no frame to wait for (and none would come).
            self.flush();
            return;
        }
        let weak = Rc::downgrade(self);
        // (The canvas will tell us it changed; `sync` then finds nothing left to do.)
        let _ = self.area.add_tick_callback(move |_, _| {
            if let Some(me) = weak.upgrade() {
                me.flush();
            }
            glib::ControlFlow::Break
        });
    }

    fn flush(self: &Rc<Self>) {
        self.pending.set(false);
        let previous = self.colour();
        let next = self.current_rgb();
        if next != previous {
            self.begin_change();
        }
        self.committing.set(true);
        let target = self.target.borrow().clone();
        match target {
            Some(t) => (t.set)(next),
            None => self.canvas.set_pen(Some(next), Some(self.alpha.get())),
        }
        self.committing.set(false);
        self.refresh_swatches();
        self.end_change_later();
    }
}

// ---- the popover ----------------------------------------------------------------------------

/// Where the wheel panel hangs: at a point of the overlay (right click) or beside a widget
/// (the dock's colour button).
enum Anchor {
    Point(P),
    Beside(gtk::Widget, gtk::PositionType),
}

/// The picker in a panel drawn *inside* the main window (an overlay child), shown either beside
/// a widget (the dock's colour button) or at a point (right click).
///
/// It is deliberately not a `gtk::Popover`: a popover is a surface of its own, and while one
/// is open the compositor paces the window by that surface's frame callbacks, which capped the
/// whole app (canvas included) at roughly 75-80 fps instead of the screen's refresh rate. An
/// overlay child is painted as part of the window's own frame, so nothing changes in the pacing.
pub struct ColorPopover {
    overlay: gtk::Overlay,
    panel: gtk::Box,
    picker: Rc<Picker>,
    anchor: RefCell<Option<Anchor>>,
    on_closed: RefCell<Vec<Box<dyn Fn()>>>,
    /// Counts the openings: a fade-in that belongs to an earlier opening stops when it sees a newer number.
    fade_gen: Rc<Cell<u32>>,
}

/// Gap between the panel and what it hangs on, and least distance from the window's edge.
const GAP: i32 = 12;
const EDGE: i32 = 8;
/// The panel fades in over this long (microseconds) when it opens.
const FADE_IN_US: i64 = 110_000;

thread_local! {
    /// The window's one wheel panel, for colour buttons elsewhere (`ColourButton`).
    static SHARED: RefCell<std::rc::Weak<ColorPopover>> = RefCell::new(std::rc::Weak::new());
}

/// The wheel panel of the window, once there is one.
pub fn shared() -> Option<Rc<ColorPopover>> {
    SHARED.with(|s| s.borrow().upgrade())
}

/// Where `widget` is, in `ov`'s coordinates (x, y, w, h), also when it sits in a popover (a
/// surface of its own, placed relative to the window's).
fn bounds_in(widget: &gtk::Widget, ov: &gtk::Overlay) -> Option<(i32, i32, i32, i32)> {
    let (wn, on) = (widget.native()?, ov.native()?);
    let r = if wn == on {
        widget.compute_bounds(ov)?
    } else {
        let popup = wn.surface()?.downcast::<gdk::Popup>().ok()?;
        let r = widget.compute_bounds(wn.upcast_ref::<gtk::Widget>())?;
        let (wx, wy) = wn.surface_transform();
        let (ox, oy) = on.surface_transform();
        let x = popup.position_x() as f64 + wx + r.x() as f64 - ox;
        let y = popup.position_y() as f64 + wy + r.y() as f64 - oy;
        let p = on.upcast_ref::<gtk::Widget>().compute_point(ov, &gtk::graphene::Point::new(x as f32, y as f32))?;
        gtk::graphene::Rect::new(p.x(), p.y(), r.width(), r.height())
    };
    Some((r.x() as i32, r.y() as i32, r.width() as i32, r.height() as i32))
}

impl ColorPopover {
    pub fn new(canvas: &InkCanvas, overlay: &gtk::Overlay) -> Rc<ColorPopover> {
        let picker = Picker::new(canvas);
        let panel = gtk::Box::new(gtk::Orientation::Vertical, 0);
        panel.add_css_class("ink-wheel");
        // GTK's overflow clip follows the CSS border radius and clips the picker child too;
        // without it, the child paints square white pixels into the otherwise translucent corners.
        panel.set_overflow(gtk::Overflow::Hidden);
        panel.set_halign(gtk::Align::Start);
        panel.set_valign(gtk::Align::Start);
        panel.append(picker.widget());
        panel.set_visible(false);
        overlay.add_overlay(&panel);

        let me = Rc::new(ColorPopover {
            overlay: overlay.clone(),
            panel,
            picker,
            anchor: RefCell::new(None),
            on_closed: RefCell::new(Vec::new()),
            fade_gen: Rc::new(Cell::new(0)),
        });
        SHARED.with(|s| *s.borrow_mut() = Rc::downgrade(&me));

        // Placement. (The dock's own handler answers for the dock and returns None for this
        // child, and the other way round.)
        {
            let weak = Rc::downgrade(&me);
            overlay.connect_get_child_position(move |ov, child| {
                let me = weak.upgrade()?;
                if child != me.panel.upcast_ref::<gtk::Widget>() {
                    return None;
                }
                Some(me.place(ov))
            });
        }

        // Click outside or Escape closes it. Capture phase, so it sees everything first; the
        // click is swallowed (as a popover's was) so it does not also start a stroke.
        let legacy = gtk::EventControllerLegacy::new();
        legacy.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let weak = Rc::downgrade(&me);
            legacy.connect_event(move |_, ev| {
                use gdk::EventType as E;
                let Some(me) = weak.upgrade() else { return glib::Propagation::Proceed };
                if !me.is_open() {
                    return glib::Propagation::Proceed;
                }
                match ev.event_type() {
                    E::ButtonPress | E::TouchBegin => {
                        // A right click closes the wheel wherever it lands, on the wheel too.
                        let secondary = ev.downcast_ref::<gdk::ButtonEvent>().is_some_and(|b| b.button() == gdk::BUTTON_SECONDARY);
                        let inside = me.contains_event(ev);
                        if inside && !secondary {
                            glib::Propagation::Proceed
                        } else {
                            me.close();
                            glib::Propagation::Stop
                        }
                    }
                    E::KeyPress => {
                        let escape = ev.downcast_ref::<gdk::KeyEvent>().is_some_and(|k| k.keyval() == gdk::Key::Escape);
                        if escape {
                            me.close();
                            glib::Propagation::Stop
                        } else {
                            glib::Propagation::Proceed
                        }
                    }
                    _ => glib::Propagation::Proceed,
                }
            });
        }
        overlay.add_controller(legacy);

        // The window changed size while the panel is open (e.g. leaving fullscreen): the wheel
        // was sized for the old window, so size it again (placement already follows by itself).
        {
            let weak = Rc::downgrade(&me);
            canvas.connect_resized(move || {
                let Some(me) = weak.upgrade() else { return };
                if me.is_open() {
                    me.picker.set_available(me.overlay.width() as f64, me.overlay.height() as f64);
                    me.overlay.queue_resize();
                }
            });
        }
        me
    }

    /// The panel's rectangle in overlay coordinates.
    fn place(&self, ov: &gtk::Overlay) -> gdk::Rectangle {
        let (_, w, _, _) = self.panel.measure(gtk::Orientation::Horizontal, -1);
        let (_, h, _, _) = self.panel.measure(gtk::Orientation::Vertical, w);
        let (ow, oh) = (ov.width(), ov.height());
        let centred = ((ow - w) / 2, (oh - h) / 2);
        let (x, y) = match &*self.anchor.borrow() {
            // Below the pointer, centred on it; above it when there is no room below.
            Some(Anchor::Point((px, py))) => {
                let (px, py) = (*px as i32, *py as i32);
                let below = py + GAP;
                let above = py - GAP - h;
                (px - w / 2, if below + h + EDGE > oh && above >= EDGE { above } else { below })
            }
            Some(Anchor::Beside(widget, side)) => match bounds_in(widget, ov) {
                Some(b) => {
                    let cy = b.1 + b.3 / 2 - h / 2;
                    let cx = b.0 + b.2 / 2 - w / 2;
                    match side {
                        gtk::PositionType::Left => (b.0 - GAP - w, cy),
                        gtk::PositionType::Right => (b.0 + b.2 + GAP, cy),
                        gtk::PositionType::Top => (cx, b.1 - GAP - h),
                        _ => (cx, b.1 + b.3 + GAP),
                    }
                }
                // The widget it hangs on cannot be located (not on screen any more): the middle
                // of the window beats the top-left corner, or nowhere.
                None => centred,
            },
            None => centred,
        };
        let x = x.clamp(EDGE, (ow - w - EDGE).max(EDGE));
        let y = y.clamp(EDGE, (oh - h - EDGE).max(EDGE));
        gdk::Rectangle::new(x, y, w, h)
    }

    /// Is the point (sx, sy), in surface coordinates (what GdkEvent reports), over the panel?
    #[allow(deprecated)] // translate_coordinates: deprecated in 4.12, still correct
    fn contains_surface_point(&self, sx: f64, sy: f64) -> bool {
        let Some(native) = self.overlay.native() else { return false };
        let (nx, ny) = native.surface_transform();
        let nw: &gtk::Widget = native.upcast_ref();
        let Some((x, y)) = nw.translate_coordinates(&self.overlay, sx - nx, sy - ny) else { return false };
        self.panel.compute_bounds(&self.overlay).is_some_and(|r| {
            let (x, y) = (x as f32, y as f32);
            x >= r.x() && x <= r.x() + r.width() && y >= r.y() && y <= r.y() + r.height()
        })
    }

    /// Did `ev` (a press) land on the panel? (Not if it came from another surface, a popover.)
    pub fn contains_event(&self, ev: &gdk::Event) -> bool {
        if !self.is_open() {
            return false;
        }
        let window = self.overlay.native().and_then(|n| n.surface());
        if ev.surface().is_none() || ev.surface() != window {
            return false;
        }
        ev.position().is_some_and(|(sx, sy)| self.contains_surface_point(sx, sy))
    }

    /// Open beside `anchor` on the `side` of it, or, with `point` (overlay coordinates), below
    /// that point of the overlay. Opening it again while it is open moves it. It edits the pen.
    pub fn open(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, point: Option<P>) {
        self.picker.set_target(None);
        self.show(anchor, side, point);
    }

    /// Open beside `anchor`, editing `target`'s colour instead of the pen's.
    pub fn open_for(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, target: Target) {
        self.picker.set_target(Some(target));
        self.show(anchor, side, None);
    }

    /// Is the panel open on the target with this id?
    pub fn editing(&self, id: u64) -> bool {
        self.is_open() && self.picker.target.borrow().as_ref().is_some_and(|t| t.id == id)
    }

    fn show(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, point: Option<P>) {
        *self.anchor.borrow_mut() = Some(match point {
            Some(p) => Anchor::Point(p),
            None => Anchor::Beside(anchor.upcast_ref::<gtk::Widget>().clone(), side),
        });
        if point.is_some() {
            self.picker.canvas.cursor_covered(); // (opened at the pointer: it is over the wheel)
        }
        self.picker.reset_transient();
        self.picker.set_available(self.overlay.width() as f64, self.overlay.height() as f64);
        self.picker.sync();
        let was_open = self.panel.is_visible();
        self.panel.set_visible(true);
        self.overlay.queue_resize(); // (resize, not just allocate: the panel's size may have changed)
        self.overlay.queue_allocate();
        if was_open {
            self.panel.set_opacity(1.0); // moved while open: no new fade
        } else {
            self.fade_in();
        }
    }

    /// Fade the panel in, so the wheel eases into view instead of popping up. Whatever happens
    /// (no frames because the window is in the background, a quick close and reopen), the panel
    /// ends fully opaque: a timer makes sure of it, and `close` resets it.
    fn fade_in(&self) {
        let generation = self.fade_gen.get().wrapping_add(1);
        self.fade_gen.set(generation);
        self.panel.set_opacity(0.0);
        let (panel, gen_cell) = (self.panel.clone(), self.fade_gen.clone());
        let start: Cell<Option<i64>> = Cell::new(None);
        let _ = self.panel.add_tick_callback(move |_, clock| {
            if gen_cell.get() != generation {
                return glib::ControlFlow::Break; // a newer opening (or a close) took over
            }
            let now = clock.frame_time();
            let t0 = match start.get() {
                Some(t0) => t0,
                None => {
                    start.set(Some(now));
                    now
                }
            };
            let t = ((now - t0) as f64 / FADE_IN_US as f64).clamp(0.0, 1.0);
            panel.set_opacity(1.0 - (1.0 - t).powi(3)); // ease out
            if t >= 1.0 { glib::ControlFlow::Break } else { glib::ControlFlow::Continue }
        });
        let (panel, gen_cell) = (self.panel.clone(), self.fade_gen.clone());
        glib::timeout_add_local_once(std::time::Duration::from_millis(400), move || {
            if gen_cell.get() == generation {
                panel.set_opacity(1.0);
            }
        });
    }

    pub fn is_open(&self) -> bool {
        self.panel.is_visible()
    }

    /// Hide the panel (if shown), give the keyboard back to the canvas and tell the listeners.
    pub fn close(&self) {
        if !self.panel.is_visible() {
            return;
        }
        self.panel.set_visible(false);
        self.fade_gen.set(self.fade_gen.get().wrapping_add(1)); // ends a fade-in still running
        self.panel.set_opacity(1.0);
        *self.anchor.borrow_mut() = None;
        self.picker.reset_transient();
        self.picker.set_target(None);
        self.picker.canvas.grab_focus();
        for f in self.on_closed.borrow().iter() {
            f();
        }
    }

    /// Follow the canvas's colour while open.
    pub fn sync(&self) {
        if self.is_open() {
            self.picker.sync();
        }
    }

    /// Before the window goes: take the panel out of the overlay.
    pub fn teardown(&self) {
        self.close();
        if self.panel.parent().is_some() {
            self.overlay.remove_overlay(&self.panel);
        }
    }

    /// Run `f` whenever the panel closes (the dock may then leave).
    pub fn connect_closed<F: Fn() + 'static>(&self, f: F) {
        self.on_closed.borrow_mut().push(Box::new(f));
    }
}

// ---- other colours than the pen's ------------------------------------------------------------

/// A colour the wheel can edit instead of the pen's: whoever owns it reads and sets it.
#[derive(Clone)]
pub struct Target {
    /// Tells targets apart (one per `ColourButton`).
    id: u64,
    get: Rc<dyn Fn() -> Rgb>,
    set: Rc<dyn Fn(Rgb)>,
}

/// A colour setting's button (an effect's colour, the paper colour in Settings): a swatch of the
/// colour that opens the app's own wheel (never the desktop's colour dialog) on it, and closes
/// it again on a second click or when the button goes off screen.
#[derive(Clone)]
pub struct ColourButton {
    button: gtk::Button,
    area: gtk::DrawingArea,
    colour: Rc<Cell<Rgb>>,
    id: u64,
    changed: Rc<RefCell<Vec<Box<dyn Fn(Rgb)>>>>,
    /// The wheel hangs beside this widget (the button itself, or what holds it).
    anchor: Rc<RefCell<gtk::Widget>>,
    side: gtk::PositionType,
}

impl ColourButton {
    /// A button showing `colour`; the wheel opens on the `side` of it.
    pub fn new(colour: Rgb, side: gtk::PositionType) -> ColourButton {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let area = gtk::DrawingArea::new();
        area.set_content_width(38);
        area.set_content_height(18);
        let button = gtk::Button::new();
        button.set_child(Some(&area));
        button.add_css_class("ink-colour-button");
        button.set_focus_on_click(false);
        button.set_valign(gtk::Align::Center);
        let me = ColourButton {
            area: area.clone(),
            colour: Rc::new(Cell::new(colour)),
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            changed: Rc::default(),
            anchor: Rc::new(RefCell::new(button.clone().upcast())),
            side,
            button,
        };
        me.update_tip();
        {
            let colour = me.colour.clone();
            area.set_draw_func(move |_, cr, w, h| swatch(cr, w as f64, h as f64, 5.0, colour.get()));
        }
        {
            // (Weak: the button holds this closure.)
            let weak = me.downgrade();
            me.button.connect_clicked(move |_| {
                let Some(me2) = weak.upgrade() else { return };
                let Some(wheel) = shared() else { return };
                if wheel.editing(me2.id) {
                    wheel.close();
                    return;
                }
                let target = Target {
                    id: me2.id,
                    get: Rc::new({
                        let colour = me2.colour.clone();
                        move || colour.get()
                    }),
                    set: Rc::new({
                        let me3 = me2.downgrade();
                        move |c| {
                            if let Some(me3) = me3.upgrade() {
                                me3.apply(c);
                            }
                        }
                    }),
                };
                let anchor = me2.anchor.borrow().clone();
                wheel.open_for(&anchor, me2.side, target);
            });
        }
        {
            // Gone from the screen (its popover closed, the effect bar went): so does the wheel.
            let id = me.id;
            me.button.connect_unmap(move |_| {
                if let Some(wheel) = shared().filter(|w| w.editing(id)) {
                    wheel.close();
                }
            });
        }
        me
    }

    pub fn widget(&self) -> &gtk::Button {
        &self.button
    }

    /// Hang the wheel beside `widget` instead of the button (say, the panel the button is in).
    pub fn set_anchor(&self, widget: &impl IsA<gtk::Widget>) {
        *self.anchor.borrow_mut() = widget.clone().upcast();
    }

    pub fn colour(&self) -> Rgb {
        self.colour.get()
    }

    /// Show `c` (and tell the listeners, if it is a change); an open wheel follows.
    pub fn set_colour(&self, c: Rgb) {
        if self.apply(c) {
            if let Some(wheel) = shared().filter(|w| w.editing(self.id)) {
                wheel.sync();
            }
        }
    }

    /// Run `f` with the new colour whenever it changes.
    pub fn connect_changed(&self, f: impl Fn(Rgb) + 'static) {
        self.changed.borrow_mut().push(Box::new(f));
    }

    fn apply(&self, c: Rgb) -> bool {
        if self.colour.replace(c) == c {
            return false;
        }
        self.area.queue_draw();
        self.update_tip();
        for f in self.changed.borrow().iter() {
            f(c);
        }
        true
    }

    fn update_tip(&self) {
        self.button.set_tooltip_text(Some(&format!("{}  ·  click for the colour wheel", hex(self.colour.get()))));
    }

    /// The same button, held weakly (for the closures the wheel keeps).
    fn downgrade(&self) -> WeakColourButton {
        WeakColourButton {
            button: self.button.downgrade(),
            area: self.area.clone(),
            colour: Rc::downgrade(&self.colour),
            id: self.id,
            changed: Rc::downgrade(&self.changed),
            anchor: Rc::downgrade(&self.anchor),
            side: self.side,
        }
    }
}

struct WeakColourButton {
    button: glib::WeakRef<gtk::Button>,
    area: gtk::DrawingArea,
    colour: std::rc::Weak<Cell<Rgb>>,
    id: u64,
    changed: std::rc::Weak<RefCell<Vec<Box<dyn Fn(Rgb)>>>>,
    anchor: std::rc::Weak<RefCell<gtk::Widget>>,
    side: gtk::PositionType,
}

impl WeakColourButton {
    fn upgrade(&self) -> Option<ColourButton> {
        Some(ColourButton {
            button: self.button.upgrade()?,
            area: self.area.clone(),
            colour: self.colour.upgrade()?,
            id: self.id,
            changed: self.changed.upgrade()?,
            anchor: self.anchor.upgrade()?,
            side: self.side,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wheel of the size the picker started with, and a big one.
    fn wheels() -> [Geo; 2] {
        [Geo::new(WHEEL_DEFAULT, WHEEL_DEFAULT * RING_FRAC), Geo::new(560.0, 560.0 * RING_FRAC)]
    }

    #[test]
    fn ring_hits_and_hue_from_angle() {
        for geo in wheels() {
            let c = geo.size / 2.0;
            assert!(geo.on_ring((c + (geo.ring_in + geo.ring_out) / 2.0, c)));
            assert!(!geo.on_ring((c, c)));
            assert!(geo.hue_at((c + 50.0, c)).abs() < 1e-9); // east = red
            assert!((geo.hue_at((c, c + 50.0)) - 0.25).abs() < 1e-9); // south, clockwise on screen
            assert!((geo.hue_at((c - 50.0, c)) - 0.5).abs() < 1e-9);
            // The hue marker sits where that hue is read back.
            for hue in [0.0, 0.2, 0.7] {
                assert!((geo.hue_at(geo.ring_point(hue)) - hue).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn oklch_roundtrips_and_knows_its_landmarks() {
        for r in (0..=255).step_by(15) {
            for g in (0..=255).step_by(15) {
                for b in (0..=255).step_by(15) {
                    let rgb = (r as u8, g as u8, b as u8);
                    let (l, c, h) = rgb_to_oklch(rgb);
                    assert_eq!(oklch_to_rgb(l, c, h), rgb, "{rgb:?}");
                }
            }
        }
        let (l, c, h) = rgb_to_oklch((255, 0, 0));
        assert!((l - 0.628).abs() < 1e-3 && (c - 0.2577).abs() < 1e-3 && (h * 360.0 - 29.23).abs() < 0.05);
        let (l, c, _) = rgb_to_oklch((255, 255, 255));
        assert!((l - 1.0).abs() < 1e-3 && c < 1e-3);
        assert_eq!(oklch_to_rgb(0.0, 0.0, 0.3), (0, 0, 0));
    }

    #[test]
    fn max_chroma_is_the_gamut_edge() {
        for l in [0.1, 0.3, 0.5, 0.75, 0.9] {
            for h in [0.0, 0.1, 0.35, 0.6, 0.85] {
                let m = max_chroma(l, h);
                assert!((0.0..=CMAX).contains(&m));
                assert!(in_gamut(oklch_to_linear(l, m, h)), "{l} {h}");
                if m < CMAX {
                    assert!(!in_gamut(oklch_to_linear(l, m + 0.01, h)), "{l} {h}");
                }
            }
        }
    }

    #[test]
    fn square_maps_lightness_and_chroma_to_points_and_back() {
        for geo in wheels() {
            for cmax in [0.1, 0.2, CMAX] {
                for (l, c) in [(0.0, 0.0), (1.0, 0.0), (0.5, 0.05), (0.9, cmax), (0.3, 0.02)] {
                    let (l2, c2) = geo.lc_at(geo.lc_point(l, c, cmax), cmax);
                    assert!((l - l2).abs() < 1e-9 && (c - c2).abs() < 1e-9);
                }
            }
            // The square sits inside the ring.
            let (left, top, side) = geo.square();
            let m = geo.size / 2.0;
            for (x, y) in [(left, top), (left + side, top), (left, top + side), (left + side, top + side)] {
                assert!((x - m).hypot(y - m) < geo.ring_in);
            }
            // Dragging far outside still gives a valid lightness and chroma.
            let (l, c) = geo.lc_at((-900.0, 900.0), 0.2);
            assert!((0.0..=1.0).contains(&l) && (0.0..=0.2).contains(&c));
        }
    }

    #[test]
    fn dragging_far_out_snaps_to_the_most_saturated_colour() {
        for geo in wheels() {
            let (left, top, side) = geo.square();
            for i in 0..24 {
                let hue = i as f64 / 24.0;
                let cusp = cusp_chroma(hue);
                let cmax = plane_range(hue);
                // Far out to the right, at the cusp's height give or take a wobble: the cusp.
                let (cl, _) = gamut_outline(hue).into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap();
                let y = top + (1.0 - cl) * side;
                for wobble in [-30.0, -5.0, 0.0, 5.0, 30.0] {
                    let (l, c) = geo.pick_lc((left + side * 4.0, y + wobble), hue);
                    let shown = c.min(max_chroma(l, hue));
                    assert!((l - cl).abs() < 1e-6, "hue {hue} wobble {wobble}: l {l} vs {cl}");
                    assert!(shown >= cusp - 1e-3, "hue {hue}: {shown} < {cusp}");
                }
                // Inside the gamut nothing changes.
                let p = geo.lc_point(0.5, max_chroma(0.5, hue) * 0.5, cmax);
                let (l, c) = geo.pick_lc(p, hue);
                assert!((l - 0.5).abs() < 1e-9 && (c - max_chroma(0.5, hue) * 0.5).abs() < 1e-9);
                // Far left: grey, at the pointer's lightness.
                let (l, c) = geo.pick_lc((left - 200.0, top + 0.25 * side), hue);
                assert!((l - 0.75).abs() < 1e-6 && c == 0.0, "hue {hue}: {l} {c} {:?}", gamut_outline(hue).last());
            }
        }
    }

    #[test]
    fn the_square_always_holds_the_whole_gamut_of_its_hue() {
        for i in 0..72 {
            let hue = i as f64 / 72.0;
            let range = plane_range(hue);
            assert!((0.05..=CMAX).contains(&range));
            for j in 0..=40 {
                let l = j as f64 / 40.0;
                assert!(max_chroma(l, hue) <= range + 1e-9, "hue {hue} l {l}");
            }
            // ...and is not a much bigger square than it needs to be (unless it is a grey-ish hue).
            assert!(range <= cusp_chroma(hue) * 1.06 + 1e-9);
        }
    }

    #[test]
    fn parallel_rows_match_a_plain_loop() {
        let (stride, rows) = (64usize, 300usize);
        let paint = |y: usize, row: &mut [u8]| {
            for (x, b) in row.iter_mut().enumerate() {
                *b = (y * 31 + x * 7) as u8;
            }
        };
        let mut a = vec![0u8; stride * rows];
        let mut b = vec![0u8; stride * rows];
        fill_rows(&mut a, stride, 20..rows - 5, paint);
        for y in 20..rows - 5 {
            paint(y, &mut b[y * stride..(y + 1) * stride]);
        }
        assert_eq!(a, b);
        // Rows outside the range stay as they were, and an empty or too-big range does nothing.
        assert!(a[..20 * stride].iter().all(|&v| v == 0));
        fill_rows(&mut a, stride, 5..5, paint);
        fill_rows(&mut a, stride, 0..rows + 10, |_, _| panic!("out of range"));
    }

    #[test]
    fn typed_and_pasted_colours_are_understood() {
        let rgb = |r, g, b| Some(Parsed::Rgb((r, g, b)));
        assert_eq!(parse_color("#FF8000"), rgb(255, 128, 0));
        assert_eq!(parse_color("  ff8000 "), rgb(255, 128, 0));
        assert_eq!(parse_color("#f80"), rgb(255, 136, 0));
        assert_eq!(parse_color("#ff8000cc"), rgb(255, 128, 0)); // alpha ignored
        for bad in ["", "#", "#ff80", "#gg0000", "red", "#1234567", "oklch()", "oklch(1 2)"] {
            assert_eq!(parse_color(bad), None, "{bad:?}");
        }
        let ok = |text: &str| match parse_color(text) {
            Some(Parsed::Oklch(l, c, h)) => (l, c, h * 360.0),
            other => panic!("{text:?} -> {other:?}"),
        };
        let near = |a: (f64, f64, f64), b: (f64, f64, f64)| (a.0 - b.0).abs() < 1e-9 && (a.1 - b.1).abs() < 1e-9 && (a.2 - b.2).abs() < 1e-6;
        assert!(near(ok("oklch(0.7 0.15 150)"), (0.7, 0.15, 150.0)));
        assert!(near(ok("OKLCH(70% 0.15 150deg)"), (0.7, 0.15, 150.0)));
        assert!(near(ok("oklch(0.7, 0.15, 150)"), (0.7, 0.15, 150.0)));
        assert!(near(ok("oklch(0.7 0.15 150 / 0.5)"), (0.7, 0.15, 150.0)));
        assert!(near(ok("0.7 0.15 150"), (0.7, 0.15, 150.0)));
        assert!(near(ok("oklch(0.7 37.5% 0.25turn)"), (0.7, 0.15, 90.0)));
        assert!(near(ok("oklch(0.7 0.15 -30)"), (0.7, 0.15, 330.0)));
        assert!(near(ok("oklch(0.7 0.15 100grad)"), (0.7, 0.15, 90.0)));
        // What we show is what we read back.
        let text = format_oklch(0.628, 0.258, 29.2 / 360.0);
        assert!(near(ok(&text), (0.628, 0.258, 29.2)));
    }
}
