//! The document seen rolled when the GPU canvas does not draw (see `Scene::draw_rolled`): the
//! screen's pixels looked up on the CPU and kept as one picture.

use super::{FilterMode, Scene, Shown};
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*};
use inku_doc::{LayerPart, LayerStack};
use std::sync::Arc;

/// Samples averaged per side for a rolled, zoomed-out view (the axis-aligned view uses GPU Lanczos3).
const ROLL_MAX_SAMPLES: usize = 8;

/// The bytes of a rolled picture, shared between the cache (which slides them to the next
/// picture when the view is panned) and the texture GTK uploads: no copy of either.
struct SharedBytes(Arc<Vec<u8>>);

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

/// One resampled picture of a rolled view (premultiplied RGBA, 1 texel = 1 device pixel).
struct RollPart {
    bytes: Arc<Vec<u8>>,
    tex: gdk::Texture,
}

/// What `draw_rolled` keeps: a picture a little bigger than the window, sampled for one view.
/// Panning only moves it (by whole device pixels, so it stays exact); it is resampled when the
/// roll, zoom, mirror, window or drawing change, and only its newly exposed strips are sampled
/// when the pan has carried it to the edge of what it covers.
pub(crate) struct RollBuf {
    /// What it was made from: `composite_stamp`, then everything about the view except the pan.
    key: (u64, [f64; 8]),
    /// The view's offset (ox, oy) the picture is "at"; the real offset can be up to half a
    /// device pixel away from it, and is followed by sliding the picture to the nearest pixel.
    anchor: (f64, f64),
    /// Where the picture's top-left lies on screen at that offset (a whole device pixel), and
    /// its size in device pixels.
    origin: (f64, f64),
    size: (usize, usize),
    /// The layers (up to the selected one while a transform floats, else all of them).
    lower: RollPart,
    /// While a transform floats: the layers above the selected one.
    above: Option<RollPart>,
}

impl Scene {
    /// The picture for a view rolled by some angle (not a quarter turn). Drawing the tiles
    /// through a rotated transform with rotated clips is something GSK can only do by drawing
    /// every tile off-screen first and then turning *that* image: slow with many tiles, blurred
    /// by the filter, and the anti-aliased edges of neighbouring clips leave seams (which show
    /// most where pixels are translucent, since overlapping the tiles to hide them blends the
    /// overlap twice). So the screen's pixels are looked up here instead (on all cores, once per
    /// change of the view or the drawing, not per frame) and drawn as one image 1:1 with the
    /// screen: no tiles, no clips, nothing turned or scaled afterwards, so no seam is possible.
    /// Where a canvas pixel is a screen pixel or more, the lookup is nearest neighbour (hard
    /// pixels); zoomed out it averages a few points per screen pixel instead of skipping most
    /// canvas pixels.
    pub(crate) fn draw_rolled(&mut self, snap: &gtk::Snapshot, doc: &LayerStack, shown: &Shown) {
        let region = shown.region;
        inku_diag::perf::cpu_picture();
        let (rx0, ry0, rx1, ry1) = (region.0 as f64, region.1 as f64, region.2 as f64, region.3 as f64);
        let v = shown.view;
        let dpi = v.dpi.max(1.0);
        // How many canvas pixels one device pixel spans (per side): that many points are averaged
        // per side when smoothing is on and the canvas is shown smaller than it is.
        let span = 1.0 / (v.zoom * dpi).max(1e-9);
        let n = match self.filter {
            FilterMode::Smooth if span > 1.0 => (span.ceil() as usize).min(ROLL_MAX_SAMPLES),
            _ => 1,
        };
        // While a transform floats, the stack is drawn in two parts so the floating picture can sit
        // between them: the layers up to the one it came from, then the layers above that.
        let split = shown.floating.is_some();
        let stamp = doc.composite_stamp().wrapping_mul(31).wrapping_add(split as u64);
        let upper_wanted = split && doc.has_visible_above_active();
        // The pan (ox, oy) is NOT part of the key: moving the view only slides the picture.
        let key = (
            stamp,
            [v.zoom, v.angle, v.dpi, v.flip_x as u8 as f64, v.flip_y as u8 as f64, n as f64, rx1 - rx0, ry1 - ry0],
        );
        let old = self.rolled.take();
        let fresh = old.filter(|c| c.key == key && (!upper_wanted || c.above.is_some()));
        // How far the pan has carried the picture, in whole device pixels.
        let slide = |a: f64, anchor: f64| ((a - anchor) * dpi).round() / dpi;
        let covers = fresh.as_ref().is_some_and(|c| {
            let (x0, y0) = (c.origin.0 + slide(v.ox, c.anchor.0), c.origin.1 + slide(v.oy, c.anchor.1));
            let eps = 1e-6;
            x0 <= rx0 + eps && y0 <= ry0 + eps && x0 + c.size.0 as f64 / dpi >= rx1 - eps && y0 + c.size.1 as f64 / dpi >= ry1 - eps
        });
        let buf = match fresh {
            Some(c) if covers => c,
            fresh => {
                // A new picture, centred on what is on screen now, with some room all round so
                // that panning a while does not need another one.
                let (mx, my) = (((rx1 - rx0) * dpi * 0.15).max(64.0).ceil(), ((ry1 - ry0) * dpi * 0.15).max(64.0).ceil());
                let (dx0, dy0) = ((rx0 * dpi - mx).floor(), (ry0 * dpi - my).floor());
                let (dx1, dy1) = ((rx1 * dpi + mx).ceil(), (ry1 * dpi + my).ceil());
                let (nbw, nbh) = ((dx1 - dx0).max(1.0) as usize, (dy1 - dy0).max(1.0) as usize);
                let origin = (dx0 / dpi, dy0 / dpi);
                // The new picture is sampled for the offset the old one has been slid to, so
                // the pixels it keeps and the ones it samples agree exactly.
                let anchor = fresh
                    .as_ref()
                    .map_or((v.ox, v.oy), |c| (c.anchor.0 + slide(v.ox, c.anchor.0), c.anchor.1 + slide(v.oy, c.anchor.1)));
                let mut va = v;
                (va.ox, va.oy) = anchor;
                // The canvas point under the middle of new device pixel (i, j), and how it moves per pixel.
                let mid = |i: f64, j: f64| va.to_canvas(origin.0 + (i + 0.5) / dpi, origin.1 + (j + 0.5) / dpi);
                let (c0x, c0y) = mid(0.0, 0.0);
                let (ax, ay) = mid(1.0, 0.0);
                let (bx, by) = mid(0.0, 1.0);
                let (ux, uy, vx, vy) = (ax - c0x, ay - c0y, bx - c0x, by - c0y);
                // Where the old picture lies in the new one (whole device pixels), if there is one.
                let kept = fresh.as_ref().map(|c| {
                    let sx = ((c.origin.0 + (anchor.0 - c.anchor.0) - origin.0) * dpi).round() as i64;
                    let sy = ((c.origin.1 + (anchor.1 - c.anchor.1) - origin.1) * dpi).round() as i64;
                    (sx, sy, c.size.0 as i64, c.size.1 as i64)
                });
                let (w, h) = (nbw as i64, nbh as i64);
                let (kx0, kx1, ky0, ky1) = match kept {
                    Some((sx, sy, ow, oh)) => (sx.max(0), (sx + ow).min(w), sy.max(0), (sy + oh).min(h)),
                    None => (0, 0, 0, 0),
                };
                let has_kept = kx0 < kx1 && ky0 < ky1;
                // What still has to be sampled: everything, or the strips round what is kept.
                let mut strips: Vec<(usize, usize, usize, usize)> = Vec::new();
                if !has_kept {
                    strips.push((0, 0, nbw, nbh));
                } else {
                    let r = |x: i64, y: i64, w: i64, h: i64| (x as usize, y as usize, w as usize, h as usize);
                    if ky0 > 0 {
                        strips.push(r(0, 0, w, ky0));
                    }
                    if ky1 < h {
                        strips.push(r(0, ky1, w, h - ky1));
                    }
                    if kx0 > 0 {
                        strips.push(r(0, ky0, kx0, ky1 - ky0));
                    }
                    if kx1 < w {
                        strips.push(r(kx1, ky0, w - kx1, ky1 - ky0));
                    }
                }
                let make = |old_part: Option<&RollPart>, part: &dyn Fn() -> LayerPart| -> RollPart {
                    let mut out = vec![0u8; nbw * nbh * 4];
                    if let (Some(old_part), Some((sx, sy, ow, _))) = (old_part, kept)
                        && has_kept {
                            let len = (kx1 - kx0) as usize * 4;
                            for j in ky0..ky1 {
                                let src = (((j - sy) * ow + (kx0 - sx)) * 4) as usize;
                                let dst = ((j * w + kx0) * 4) as usize;
                                out[dst..dst + len].copy_from_slice(&old_part.bytes[src..src + len]);
                            }
                        }
                    for &(sx, sy, sw, sh) in &strips {
                        let (sxf, syf) = (sx as f64, sy as f64);
                        let bytes = doc.sample_area_part(sw, sh, n, part(), |i, j| {
                            let (i, j) = (i + sxf, j + syf);
                            (c0x + i * ux + j * vx, c0y + i * uy + j * vy)
                        });
                        for row in 0..sh {
                            let src = row * sw * 4;
                            let dst = ((sy + row) * nbw + sx) * 4;
                            out[dst..dst + sw * 4].copy_from_slice(&bytes[src..src + sw * 4]);
                        }
                    }
                    let bytes = Arc::new(out);
                    let tex = gdk::MemoryTexture::new(
                        nbw as i32,
                        nbh as i32,
                        gdk::MemoryFormat::R8g8b8a8Premultiplied,
                        &glib::Bytes::from_owned(SharedBytes(bytes.clone())),
                        nbw * 4,
                    )
                    .upcast::<gdk::Texture>();
                    RollPart { bytes, tex }
                };
                let lower_part = || if split { LayerPart::UpToActive } else { LayerPart::All };
                let lower = make(fresh.as_ref().map(|c| &c.lower), &lower_part);
                let above = if upper_wanted {
                    Some(make(fresh.as_ref().and_then(|c| c.above.as_ref()), &|| LayerPart::AboveActive))
                } else {
                    None
                };
                RollBuf { key, anchor, origin, size: (nbw, nbh), lower, above }
            }
        };
        let (dx, dy) = (slide(v.ox, buf.anchor.0), slide(v.oy, buf.anchor.1));
        let rect = graphene::Rect::new(
            (buf.origin.0 + dx) as f32,
            (buf.origin.1 + dy) as f32,
            (buf.size.0 as f64 / dpi) as f32,
            (buf.size.1 as f64 / dpi) as f32,
        );
        // (The picture is a bit bigger than the window: keep it from drawing outside it.)
        let window = graphene::Rect::new(region.0, region.1, region.2 - region.0, region.3 - region.1);
        snap.push_clip(&window);
        snap.append_scaled_texture(&buf.lower.tex, gsk::ScalingFilter::Nearest, &rect);
        snap.pop();
        if split {
            shown.draw_floating(snap, doc);
            if let Some(above) = buf.above.as_ref().filter(|_| upper_wanted) {
                snap.push_clip(&window);
                snap.append_scaled_texture(&above.tex, gsk::ScalingFilter::Nearest, &rect);
                snap.pop();
            }
        }
        self.rolled = Some(buf);
    }
}
