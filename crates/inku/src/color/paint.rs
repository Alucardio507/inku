//! Painting the wheel: the ring and the square into cairo surfaces pixel by pixel on every
//! core, swatches, markers, and the small colour icon on the dock.

use super::*;

/// A blank ARGB32 surface for the wheel at display scale `sf`, and its side in device pixels.
pub(super) fn blank(geo: Geo, sf: i32) -> Option<(cairo::ImageSurface, i32)> {
    let px = (geo.size * sf as f64).ceil() as i32;
    let surface = cairo::ImageSurface::create(cairo::Format::ARgb32, px, px).ok()?;
    surface.set_device_scale(sf as f64, sf as f64);
    Some((surface, px))
}

/// One pixel of a row of a cairo ARGB32 surface: a native-endian 32-bit word, colours premultiplied.
pub(super) fn put_px(row: &mut [u8], x: usize, rgb: (f64, f64, f64), cover: f64) {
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
pub(super) fn fill_rows<F>(data: &mut [u8], stride: usize, rows: std::ops::Range<usize>, f: F)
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
    inku_core::compute::par_chunks(region, band_bytes, |band, chunk| {
        for (i, row) in chunk.chunks_mut(stride).enumerate() {
            f(start + band * band_rows + i, row);
        }
    });
}

/// The hue ring. It never changes (only with the display scale and the size), so it is drawn
/// once and kept: it is the expensive part (an angle and a colour for every pixel).
pub(super) fn ring_surface(geo: Geo, sf: i32) -> Option<cairo::ImageSurface> {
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
pub(super) fn square_surface(geo: Geo, sf: i32, hue: f64) -> Option<cairo::ImageSurface> {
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

/// A rounded rectangle (a circle when `radius` is half the size) filled with `c`, with a thin
/// outline that shows on dark and light colours alike.
pub(super) fn swatch(cr: &cairo::Context, w: f64, h: f64, radius: f64, c: Rgb) {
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

pub(super) fn marker(cr: &cairo::Context, (x, y): P, r: f64, fill: Rgb) {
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

/// The wheel's images, kept between frames: the ring for a display scale and size, the
/// lightness/chroma square for a hue.
pub(super) struct WheelImages {
    pub(super) sf: i32,
    pub(super) size: i32,
    pub(super) ring: Option<cairo::ImageSurface>,
    pub(super) hue_key: u64,
    pub(super) inner: Option<cairo::ImageSurface>,
}
