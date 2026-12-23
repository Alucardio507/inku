//! Drawing the document: tiles on the GPU compositor or through GSK, the rolled view, the
//! canvas base and corners, the value view.

use super::*;

/// Samples averaged per side for a rolled, zoomed-out view (the axis-aligned view uses GPU Lanczos3).
pub(super) const ROLL_MAX_SAMPLES: usize = 8;

/// The bytes of a rolled picture, shared between the cache (which slides them to the next
/// picture when the view is panned) and the texture GTK uploads: no copy of either.
pub(super) struct SharedBytes(pub(super) Arc<Vec<u8>>);

impl AsRef<[u8]> for SharedBytes {
    fn as_ref(&self) -> &[u8] {
        self.0.as_slice()
    }
}

/// One resampled picture of a rolled view (premultiplied RGBA, 1 texel = 1 device pixel).
pub(super) struct RollPart {
    pub(super) bytes: Arc<Vec<u8>>,
    pub(super) tex: gdk::Texture,
}

/// What `draw_rolled` keeps: a picture a little bigger than the window, sampled for one view.
/// Panning only moves it (by whole device pixels, so it stays exact); it is resampled when the
/// roll, zoom, mirror, window or drawing change, and only its newly exposed strips are sampled
/// when the pan has carried it to the edge of what it covers.
pub(super) struct RollBuf {
    /// What it was made from: `composite_stamp`, then everything about the view except the pan.
    pub(super) key: (u64, [f64; 8]),
    /// The view's offset (ox, oy) the picture is "at"; the real offset can be up to half a
    /// device pixel away from it, and is followed by sliding the picture to the nearest pixel.
    pub(super) anchor: (f64, f64),
    /// Where the picture's top-left lies on screen at that offset (a whole device pixel), and
    /// its size in device pixels.
    pub(super) origin: (f64, f64),
    pub(super) size: (usize, usize),
    /// The layers (up to the selected one while a transform floats, else all of them).
    pub(super) lower: RollPart,
    /// While a transform floats: the layers above the selected one.
    pub(super) above: Option<RollPart>,
}

/// The held-M value view: how much of it shows (eased in and out) and whether M is down.
/// Purely a way of looking: nothing in the document changes.
#[derive(Clone, Copy, Default)]
pub(super) struct ValueView {
    pub(super) held: bool,
    /// 0 (colour) .. 1 (values only).
    pub(super) level: f32,
    /// When it was last stepped (`glib::monotonic_time`); 0 while at rest.
    pub(super) last: i64,
}

impl ValueView {
    /// Seconds for the fade in (and out).
    pub(super) const FADE: f32 = 0.16;

    /// Moves `level` towards where M wants it; true while it is still on its way.
    pub(super) fn step(&mut self, now: i64) -> bool {
        let target = if self.held { 1.0 } else { 0.0 };
        if self.level == target {
            self.last = 0;
            return false;
        }
        let dt = if self.last == 0 { 1.0 / 240.0 } else { ((now - self.last) as f32 / 1_000_000.0).min(0.1) };
        self.last = now;
        let step = dt / Self::FADE;
        self.level = if self.held { (self.level + step).min(1.0) } else { (self.level - step).max(0.0) };
        true
    }

    /// Fading in or out: the frame clock should keep redrawing.
    pub(super) fn moving(&self) -> bool {
        self.level != if self.held { 1.0 } else { 0.0 }
    }
}

impl State {
    /// The final sampling step for tiles. Lanczos3 is already baked into zoomed-out mip textures.
    pub(super) fn scaling_filter(&self) -> gsk::ScalingFilter {
        match self.filter {
            FilterMode::Smooth if self.view.zoom < 1.0 => gsk::ScalingFilter::Linear,
            _ => gsk::ScalingFilter::Nearest,
        }
    }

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
    pub(super) fn draw_rolled(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        inku_diag::perf::cpu_picture();
        let (rx0, ry0, rx1, ry1) = (region.0 as f64, region.1 as f64, region.2 as f64, region.3 as f64);
        let v = self.view;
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
        let split = self.transform.is_some();
        let stamp = self.doc.composite_stamp().wrapping_mul(31).wrapping_add(split as u64);
        let upper_wanted = split && self.doc.has_visible_above_active();
        // The pan (ox, oy) is NOT part of the key: moving the view only slides the picture.
        let key = (
            stamp,
            [v.zoom, v.angle, v.dpi, v.flip_x as u8 as f64, v.flip_y as u8 as f64, n as f64, rx1 - rx0, ry1 - ry0],
        );
        let old = self.rot_cache.take();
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
                let make = |old_part: Option<&RollPart>, part: &dyn Fn() -> doc::LayerPart| -> RollPart {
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
                        let bytes = self.doc.sample_area_part(sw, sh, n, part(), |i, j| {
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
                let lower_part = || if split { doc::LayerPart::UpToActive } else { doc::LayerPart::All };
                let lower = make(fresh.as_ref().map(|c| &c.lower), &lower_part);
                let above = if upper_wanted {
                    Some(make(fresh.as_ref().and_then(|c| c.above.as_ref()), &|| doc::LayerPart::AboveActive))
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
            self.draw_floating(snap);
            if let Some(above) = buf.above.as_ref().filter(|_| upper_wanted) {
                snap.push_clip(&window);
                snap.append_scaled_texture(&above.tex, gsk::ScalingFilter::Nearest, &rect);
                snap.pop();
            }
        }
        self.rot_cache = Some(buf);
    }

    /// The tiles of the region drawn by the GPU canvas compositor (see gpu_canvas.rs): every tile
    /// of every visible layer composited into one texture, appended as a single node. A running
    /// transform's floating picture is drawn in the same pass, between the layers it belongs
    /// between. Upright views (quarter turns and mirrors included) place tiles on whole device
    /// pixels like the GSK path; a freely rolled view draws them in canvas space through the
    /// view's matrix (shared tile edges, gutters under the filter: no seams). False if the
    /// compositor failed (it has switched itself off).
    pub(super) fn draw_tiles_gpu(
        &mut self,
        snap: &gtk::Snapshot,
        region: (f32, f32, f32, f32),
        (tx0, ty0, tx1, ty1): (i32, i32, i32, i32),
        layer_order: &[usize],
        active_layer: usize,
        rolled: bool,
    ) -> bool {
        use inku_compositor::{Affine, CanvasShape, Finish, FloatDraw, Frame, FrameView};
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let (buf, gut) = (doc::BUF as f64, doc::GUTTER as f64);
        let (rx0, ry0, rx1, ry1) = region;
        let rect = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);

        // The floating transform: its picture goes to the GPU once per session.
        if self.transform.is_none() {
            self.tile_cache.gpu_clear_float();
        }
        let float = match self.transform.as_ref() {
            Some(t) => {
                let id = t.tex.as_ptr() as usize as u64;
                if !self.tile_cache.gpu_set_float(id, &t.tex) {
                    return false;
                }
                let xf = t.xf;
                let (w, h) = (xf.w() as f64, xf.h() as f64);
                let (cx, cy) = xf.center();
                let (sn, cs) = xf.angle_rad().sin_cos();
                let (fx, fy) = (if xf.flip_x { -1.0 } else { 1.0 }, if xf.flip_y { -1.0 } else { 1.0 });
                // Own space: the picture centred on the origin, unturned and unmirrored.
                let to_canvas = move |x: f64, y: f64| {
                    let (x, y) = (x * fx, y * fy);
                    (cx + x * cs - y * sn, cy + x * sn + y * cs)
                };
                let to_screen = |x: f64, y: f64| {
                    let (px, py) = to_canvas(x, y);
                    let (sx, sy) = v.to_screen(px, py);
                    (sx - rx0 as f64, sy - ry0 as f64)
                };
                // (After the selected layer: in the projection, after its segment.)
                let after = match self.tile_cache.shown_layers() {
                    // (A hidden live layer is not drawn: not counted.)
                    Some(shown) => shown
                        .iter()
                        .filter(|(index, layers)| layers.end <= active_layer + 1 && (*index != layers.start || layer_order.contains(index)))
                        .count(),
                    None => layer_order.iter().filter(|&&i| i <= active_layer).count(),
                };
                Some((
                    after,
                    FloatDraw {
                        id,
                        rect: [(-w * 0.5) as f32, (-h * 0.5) as f32, (w * 0.5) as f32, (h * 0.5) as f32],
                        to_screen: Affine::from_fn(to_screen),
                        to_canvas: Affine::from_fn(to_canvas),
                        outside_opacity: 0.4,
                        canvas: [cw as f32, ch as f32],
                        linear: self.floating_filter(t.src.size(), &xf) == gsk::ScalingFilter::Linear,
                    },
                ))
            }
            None => None,
        };

        // The canvas's own look (fill, fading checker) and outline, finished by the GPU too: one
        // antialiased edge for everything, in any shape, nothing of it left to GSK.
        let finish = {
            let fade = level_fade(checker_level(self.checker_clock()));
            let (light, dark) = if fade < 0.004 { (0.0, 0.0) } else { (CHECKER_LIGHT * fade, CHECKER_DARK * fade) };
            let radius = self.canvas_corner_radius() as f32;
            let fill = [TRANSPARENT.0, TRANSPARENT.1, TRANSPARENT.2];
            let scale = v.dpi.max(1.0) as f32;
            if rolled {
                // Moving freely (or rolled): the outline is the canvas's, in canvas pixels.
                let zoom = v.zoom.max(1e-6) as f32;
                Finish {
                    to_shape: Affine::from_fn(|x, y| v.to_canvas(x + rx0 as f64, y + ry0 as f64)),
                    px: zoom * scale,
                    shape: CanvasShape::RoundedRect { rect: [0.0, 0.0, cw as f32, ch as f32], radius: radius / zoom },
                    snapped: false,
                    fill,
                    checker: (CHECKER_CELL / zoom, light, dark),
                }
            } else {
                // Snapped: the outline is the canvas's whole-pixel rectangle on screen.
                let (px0, py0, px1, py1) = v.screen_rect(0.0, 0.0, cw as f64, ch as f64);
                let rect = [px0 as f32 - rx0, py0 as f32 - ry0, px1 as f32 - rx0, py1 as f32 - ry0];
                Finish {
                    to_shape: Affine::IDENTITY,
                    px: scale,
                    shape: CanvasShape::RoundedRect { rect, radius },
                    snapped: true,
                    fill,
                    checker: (CHECKER_CELL, light, dark),
                }
            }
        };

        // Nothing that shapes the picture changed since the last frame (the cursor moved, an
        // overlay animates...): show the same texture again. On a huge canvas this skips walking
        // thousands of tiles every frame.
        let key = {
            let (stamp_a, stamp_b, stamp_c) = self.tile_cache.content_stamp();
            let mut key = vec![
                self.doc.document_id(),
                self.doc.composite_stamp(),
                self.doc.render_structure_stamp(),
                stamp_a,
                stamp_b,
                stamp_c as u64,
                ((tx0 as u64) << 48) ^ ((ty0 as u64) << 32) ^ ((tx1 as u64) << 16) ^ ty1 as u64,
                (self.scaling_filter() == gsk::ScalingFilter::Linear) as u64,
                rolled as u64,
                self.tile_cache.projection_shown() as u64,
            ];
            for (index, layers) in self.tile_cache.shown_layers().unwrap_or_default() {
                key.extend([index as u64, layers.start as u64, layers.end as u64]);
            }
            key.extend(
                [v.zoom, v.ox, v.oy, v.angle, v.dpi, v.sx(), v.sy(), rx0 as f64, ry0 as f64, rx1 as f64, ry1 as f64]
                    .map(f64::to_bits),
            );
            for &layer in layer_order {
                key.push(layer as u64);
                key.push(self.doc.layer_opacity(layer).to_bits());
            }
            key.extend([finish.checker.1, finish.checker.2, finish.px].map(|x| x.to_bits() as u64));
            let CanvasShape::RoundedRect { rect, radius } = finish.shape;
            key.extend(rect.iter().chain([&radius]).map(|x| x.to_bits() as u64));
            if let Some((after, f)) = &float {
                key.push(*after as u64);
                key.push(f.id);
                key.push(f.linear as u64);
                key.extend(f.to_screen.m.iter().chain(&f.to_screen.t).map(|x| x.to_bits() as u64));
            }
            key
        };
        // (A check at rest needs the frame drawn, not the last one again.)
        if let Some((last_key, texture)) = self.gpu_frame.as_ref()
            && *last_key == key
            && !VERIFY_REST.load(std::sync::atomic::Ordering::Relaxed)
        {
            snap.append_texture(texture, &rect);
            return true;
        }

        // What each tile position draws: in screen space (upright views) the tile's own snapped
        // rectangle and where its whole texture, gutter included, goes; in canvas space (rolled)
        // simply the tile's canvas rectangle and its texture's.
        let mut places: Vec<(i32, i32, [f32; 4], [f32; 4])> = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let (c0x, c0y) = ((tx * doc::TILE) as f64, (ty * doc::TILE) as f64);
                let (c1x, c1y) = (((tx + 1) * doc::TILE).min(cw) as f64, ((ty + 1) * doc::TILE).min(ch) as f64);
                if rolled {
                    let r = [c0x as f32, c0y as f32, c1x as f32, c1y as f32];
                    let q = [(c0x - gut) as f32, (c0y - gut) as f32, buf as f32, buf as f32];
                    places.push((tx, ty, r, q));
                    continue;
                }
                let Some(([sx0, sy0, sx1, sy1], [qx0, qy0, qx1, qy1])) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else {
                    continue;
                };
                let clip = [(sx0 as f32 - rx0), (sy0 as f32 - ry0), (sx1 as f32 - rx0), (sy1 as f32 - ry0)];
                let quad = [(qx0 as f32 - rx0), (qy0 as f32 - ry0), (qx1 - qx0) as f32, (qy1 - qy0) as f32];
                places.push((tx, ty, clip, quad));
            }
        }

        let mut holes = 0u64;
        let mut frame = Frame {
            layers: Vec::with_capacity(layer_order.len()),
            space: rolled.then(|| {
                Affine::from_fn(|x, y| {
                    let (sx, sy) = v.to_screen(x, y);
                    (sx - rx0 as f64, sy - ry0 as f64)
                })
            }),
            float,
            finish: Some(finish),
        };
        let rest = VERIFY_REST.swap(false, std::sync::atomic::Ordering::Relaxed);
        let verify = rest || VERIFY_FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let level_exp = self.tile_cache.mip_factor().max(1).trailing_zeros() as u8;
        let mut other_level = 0u64;
        // Close to the switch to the next coarser level, that level is cross-faded in: per layer,
        // from the frame all its visible tiles have their coarser picture (tiles fading at
        // different times would show the tile grid), squeezed into the rest of the fade.
        let fade = inku_render::coarser_fade(v.zoom, v.dpi, self.tile_cache.mip_factor());
        self.fade_from.retain(|&(_, factor, _)| fade.is_some_and(|(f, _)| f == factor));
        let mut drawn = Vec::new();
        // The merged layers (one picture per position; a live layer on its own, at its opacity),
        // or each layer (see `inku_render::projection`).
        let shown: Vec<(usize, f32)> = match self.tile_cache.shown_layers() {
            Some(shown) => shown
                .into_iter()
                .filter_map(|(index, layers)| {
                    if index != layers.start {
                        Some((index, 1.0)) // (a group)
                    } else {
                        layer_order.contains(&index).then(|| (index, self.doc.layer_opacity(index) as f32))
                    }
                })
                .collect(),
            None => layer_order.iter().map(|&i| (i, self.doc.layer_opacity(i) as f32)).collect(),
        };
        for &(layer_index, opacity) in &shown {
            let mut tiles = Vec::with_capacity(places.len());
            let mut partners = Vec::new();
            for &(tx, ty, clip, quad) in &places {
                match self.tile_cache.tile_texture(&self.doc, layer_index, tx, ty) {
                    Some(inku_render::TileTex::Gpu(slot)) => {
                        if verify {
                            drawn.push((layer_index, tx, ty, slot.clone()));
                            other_level += u64::from(slot.exp() != level_exp);
                        }
                        // (Only over the tile's own level: not over a stand-in from another.)
                        if let Some((factor, _)) = fade
                            && slot.exp() + 1 == factor.trailing_zeros() as u8
                        {
                            partners.push((tiles.len(), self.tile_cache.coarser_slot(&self.doc, layer_index, tx, ty, factor)));
                        }
                        tiles.push((slot, clip, quad, None))
                    }
                    // (No metadata = an empty tile: nothing to show, not a hole.)
                    _ if self.tile_cache.has_picture(&self.doc, layer_index, tx, ty) => holes += 1,
                    _ => {}
                }
            }
            if let Some((factor, t)) = fade {
                let whole = partners.iter().all(|(_, p)| p.is_some());
                let record = self.fade_from.iter().position(|&(layer, _, _)| layer == layer_index);
                let from = match record.map(|i| &mut self.fade_from[i].2) {
                    Some(from) => {
                        if from.is_none() && whole {
                            *from = Some(t);
                        }
                        *from
                    }
                    None => {
                        let from = whole.then_some(0.0);
                        self.fade_from.push((layer_index, factor, from));
                        from
                    }
                };
                // (Once started, a fade goes on; tiles that come into view without their coarser
                // picture yet are drawn without it.)
                let share = from.map_or(0.0, |from| inku_render::coarser_share(t, from));
                if share > 0.0 {
                    for (i, partner) in partners {
                        tiles[i].3 = partner.map(|p| (p, share));
                    }
                }
            }
            frame.layers.push((opacity, tiles));
        }
        if holes > 0 {
            inku_diag::perf::tile_holes(holes);
        }
        if verify && !drawn.is_empty() {
            let (checked, bad) = self.tile_cache.gpu_verify_frame(&self.doc, &drawn, rest);
            inku_diag::perf::frame_tiles_verified(checked, bad);
            if rest {
                *REST_FINDINGS.lock().unwrap() = Some(RestFindings { checked, wrong: bad, holes, other_level });
            }
        }
        let (c, s) = v.cos_sin();
        let view = FrameView {
            size: (rx1 - rx0, ry1 - ry0),
            scale: v.dpi.max(1.0) as f32,
            turn: (c.round() as f32, s.round() as f32),
            flip: (v.sx().signum() as f32, v.sy().signum() as f32),
            linear: self.scaling_filter() == gsk::ScalingFilter::Linear,
        };
        self.gpu_frame = None;
        let Some(texture) = self.tile_cache.gpu_render(view, &frame) else { return false };
        snap.append_texture(&texture, &rect);
        if verify && self.transform.is_none() {
            self.verify_composite(v, rx0, ry0);
        }
        // (Keyed after the tiles were walked: drawing may have uploaded prepared pictures.)
        let mut key = key;
        let (stamp_a, stamp_b, stamp_c) = self.tile_cache.content_stamp();
        key[3] = stamp_a;
        key[4] = stamp_b;
        key[5] = stamp_c as u64;
        self.gpu_frame = Some((key, texture));
        true
    }

    /// Verification: compare the composited frame with the document sampled on the CPU at the
    /// same view, in 8 x 8 device-pixel blocks (filters differ in detail; a misplaced or wrong
    /// tile differs everywhere it lies). Logs frames where blocks disagree.
    pub(super) fn verify_composite(&mut self, v: View, rx0: f32, ry0: f32) {
        let Some((got, w, h)) = self.tile_cache.gpu_read_last_frame() else { return };
        let scale = v.dpi.max(1.0);
        let at = |x: f64, y: f64| v.to_canvas(rx0 as f64 + x / scale, ry0 as f64 + y / scale);
        let want = self.doc.sample_area(w as usize, h as usize, 2, at);
        let (bw, bh) = (w as usize / 8, h as usize / 8);
        let mut bad = 0usize;
        let mut first = None;
        for by in 0..bh {
            for bx in 0..bw {
                let mut d = [0i64; 4];
                for y in by * 8..by * 8 + 8 {
                    for x in bx * 8..bx * 8 + 8 {
                        let i = (y * w as usize + x) * 4;
                        for c in 0..4 {
                            d[c] += got[i + c] as i64 - want[i + c] as i64;
                        }
                    }
                }
                if d.iter().any(|d| d.abs() / 64 > 40) {
                    bad += 1;
                    first.get_or_insert((bx * 8, by * 8));
                }
            }
        }
        VERIFY_COMPOSITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if bad * 100 > bw * bh {
            let n = VERIFY_BAD_COMPOSITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "composite verify: {bad} of {} blocks differ (first at {first:?}); zoom {:.4} off ({:.1},{:.1}) gliding {} angle {} mip {}; stale tiles this frame {} (longest run {}, old pictures so far {})",
                bw * bh, v.zoom, v.ox, v.oy, v.gliding(), v.angle, inku_render::texture_mip_factor(v.zoom, v.dpi),
                self.tile_cache.verify_frame_stale, self.tile_cache.verify_stale_max, self.tile_cache.verify_ancient
            );
            if n < 4 {
                let dir = std::env::var("INKU_BENCH_SHOTS").unwrap_or_else(|_| "/tmp".into());
                let save = |name: &str, px: &[u8]| {
                    let bytes = glib::Bytes::from(px);
                    let tex = gdk::MemoryTexture::new(w as i32, h as i32, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, w as usize * 4);
                    let _ = tex.save_to_png(format!("{dir}/verify-{n}-{name}.png"));
                };
                save("gpu", &got);
                save("cpu", &want);
            }
        }
    }

    /// `draw_scene`, seen through the held-M value view: a colour matrix that keeps only the
    /// brightness, faded in and out by `ValueView::level`. Only what is shown changes.
    /// The canvas corners' radius on screen: 9 px at 100%, a little bigger zoomed out, smaller
    /// zoomed in; never more than a sixth of the canvas's shorter side on screen.
    pub(super) fn canvas_corner_radius(&self) -> f64 {
        let zoom = self.view.zoom.max(1e-6);
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        (9.0 / zoom.sqrt()).min(12.0).min(cw.min(ch) * zoom / 6.0)
    }

    pub(super) fn draw_scene_valued(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        self.value_view.step(glib::monotonic_time());
        let t = self.value_view.level;
        if t <= 0.0 {
            self.draw_scene(snap, region);
            return;
        }
        // Luma weights (as a "luminosity" check in other paint programs), on the shown colours.
        // GSK's layout: row i says where input channel i goes (as its CSS `grayscale()` does).
        const W: [f32; 3] = [0.299, 0.587, 0.114];
        let mut m = [0.0f32; 16];
        for i in 0..3 {
            for j in 0..3 {
                let identity = if i == j { 1.0 } else { 0.0 };
                m[i * 4 + j] = identity + (W[i] - identity) * t;
            }
        }
        m[15] = 1.0;
        snap.push_color_matrix(&graphene::Matrix::from_float(m), &graphene::Vec4::zero());
        self.draw_scene(snap, region);
        snap.pop();
    }

    /// Rounded canvas corners: the backdrop covers a quarter circle's outside at each corner.
    /// The radius is a fixed-ish size on screen, so the corners always read as rounded, yet the
    /// canvas pixels it hides shrink as you zoom in (about 9 px at 100%, under one at 300%+).
    pub(super) fn draw_canvas_corners(&self, snap: &gtk::Snapshot, area: &graphene::Rect) {
        let v = self.view;
        let zoom = v.zoom.max(1e-6);
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        let screen = self.canvas_corner_radius();
        if screen < 0.5 {
            return;
        }
        let r = (screen / zoom) as f32; // in canvas pixels
        let e = (1.5 / zoom) as f32; // a little past the canvas edge, over its antialiasing
        // The ring between the corner's circle and one big enough to reach past the corner,
        // clipped to the corner's square: exactly the square minus the quarter disc.
        let big = (r + e) * 1.5;
        let (w, h) = (cw as f32, ch as f32);
        enter_canvas_space(snap, &v);
        let living = self.backdrop.texture().is_some();
        let flat = gdk::RGBA::new(BACKDROP.0, BACKDROP.1, BACKDROP.2, 1.0);
        for (cx, cy, sx, sy) in [(0.0, 0.0, 1.0, 1.0), (w, 0.0, -1.0, 1.0), (0.0, h, 1.0, -1.0), (w, h, -1.0, -1.0)] {
            // The circle's centre, r in from both edges, and the corner square (plus the slack).
            let (ox, oy) = (cx + sx * r, cy + sy * r);
            let (ax, bx) = (cx - sx * e, ox);
            let (ay, by) = (cy - sy * e, oy);
            snap.push_clip(&graphene::Rect::new(ax.min(bx), ay.min(by), (ax - bx).abs(), (ay - by).abs()));
            let outline = gsk::RoundedRect::from_rect(graphene::Rect::new(ox - big, oy - big, 2.0 * big, 2.0 * big), big);
            let width = big - r;
            if living {
                // The living background itself, through the corner's shape: exactly the pixels
                // around it, this very frame.
                // (GSK records a mask node's mask first, then its source.)
                snap.push_mask(gsk::MaskMode::Alpha);
                snap.append_border(&outline, &[width; 4], &[gdk::RGBA::WHITE; 4]);
                snap.pop();
                snap.save();
                // (Back to screen space: `enter_canvas_space` undone.)
                snap.scale(1.0 / v.sx() as f32, 1.0 / v.sy() as f32);
                snap.rotate(-v.angle as f32);
                snap.translate(&graphene::Point::new(-v.ox as f32, -v.oy as f32));
                self.backdrop.append(snap, area);
                snap.restore();
                snap.pop();
            } else {
                snap.append_border(&outline, &[width; 4], &[flat; 4]);
            }
            snap.pop();
        }
        snap.restore();
    }

    /// The time the checker's breath is drawn at: the frame clock's for this frame.
    pub(super) fn checker_clock(&self) -> i64 {
        if self.frame_us != 0 { self.frame_us } else { glib::monotonic_time() }
    }

    /// The canvas under its layers, drawn by GSK (when the GPU canvas does not draw: it finishes
    /// its own). No layer is special and none is required: an empty canvas is simply
    /// transparent, drawn as a slightly lighter tone than the backdrop so its extent stays visible.
    pub(super) fn draw_canvas_base(&self, snap: &gtk::Snapshot) {
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let aligned = v.is_axis_aligned();
        let clear = gdk::RGBA::new(TRANSPARENT.0, TRANSPARENT.1, TRANSPARENT.2, 1.0);
        let fade = level_fade(checker_level(self.checker_clock()));
        // (Snapped to whole pixels only when the picture on it is: not while gliding.)
        if aligned && !v.gliding() {
            let (px0, py0, px1, py1) = v.screen_rect(0.0, 0.0, cw as f64, ch as f64);
            let rect = graphene::Rect::new(px0 as f32, py0 as f32, (px1 - px0) as f32, (py1 - py0) as f32);
            snap.append_color(&clear, &rect);
            draw_checker(snap, &rect, CHECKER_CELL, fade);
        } else {
            enter_canvas_space(snap, &v);
            let rect = graphene::Rect::new(0.0, 0.0, cw as f32, ch as f32);
            snap.append_color(&clear, &rect);
            // (In canvas space a square is `cell / zoom` canvas pixels, so it keeps its size on screen.)
            draw_checker(snap, &rect, CHECKER_CELL / (v.zoom as f32).max(1e-6), fade);
            snap.restore();
        }
    }

    pub(super) fn draw_scene(&mut self, snap: &gtk::Snapshot, region: (f32, f32, f32, f32)) {
        let (rx0, ry0, rx1, ry1) = region;
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let aligned = v.is_axis_aligned();

        let screen = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);
        {
            // (The glow around the canvas is part of the background: it needs the canvas's place.)
            let (o, x, y) = (v.to_canvas(0.0, 0.0), v.to_canvas(1.0, 0.0), v.to_canvas(0.0, 1.0));
            let (a, b) = (v.to_screen(0.0, 0.0), v.to_screen(1.0, 0.0));
            let place = crate::backdrop::Placement {
                size: (rx1, ry1),
                scale: v.dpi,
                to_canvas: ([(x.0 - o.0) as f32, (x.1 - o.1) as f32, (y.0 - o.0) as f32, (y.1 - o.1) as f32], [o.0 as f32, o.1 as f32]),
                zoom: (b.0 - a.0).hypot(b.1 - a.1) as f32,
                canvas: (cw as f32, ch as f32),
                radius: self.canvas_corner_radius() as f32,
                // (Moving the view is no touch of what is behind it.)
                pointer: (self.inside && self.mode != Mode::Pan).then_some((self.pointer.0 as f32, self.pointer.1 as f32)),
                // (Resizing the brush locks the pointer in place: that is no press on anything.)
                pressed: !matches!(self.mode, Mode::Idle | Mode::Resize | Mode::Pan),
                presses: self.presses,
            };
            self.backdrop.step(self.frame_us, &place, self.mode != Mode::Idle, &self.doc);
        }
        if !self.backdrop.append(snap, &screen) {
            snap.append_color(&gdk::RGBA::new(BACKDROP.0, BACKDROP.1, BACKDROP.2, 1.0), &screen);
        }
        // Tiles that intersect the region (1px of slack: snapped tile rects can poke out). Once
        // the view is rolled, the region is a rotated rectangle on the canvas: take its corners.
        let (mut ax, mut ay, mut bx, mut by) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (sx, sy) in [
            (rx0 as f64 - 1.0, ry0 as f64 - 1.0),
            (rx1 as f64 + 1.0, ry0 as f64 - 1.0),
            (rx0 as f64 - 1.0, ry1 as f64 + 1.0),
            (rx1 as f64 + 1.0, ry1 as f64 + 1.0),
        ] {
            let (x, y) = v.to_canvas(sx, sy);
            (ax, ay, bx, by) = (ax.min(x), ay.min(y), bx.max(x), by.max(y));
        }
        let t = doc::TILE as f64;
        let (tw, th) = self.doc.tile_grid();
        let tx0 = ((ax / t).floor() as i32).max(0);
        let tx1 = ((bx / t).floor() as i32).min(tw - 1);
        let ty0 = ((ay / t).floor() as i32).max(0);
        let ty1 = ((by / t).floor() as i32).min(th - 1);

        // Presentation resources are cached here, outside the document's authoritative data.
        let layer_order = self.doc.visible_layer_indices();
        let active_layer = self.doc.active_index();
        // Mip textures keep zoomed-out views within the bounded per-tile byte budget. Only if the
        // visible set still exceeds that budget do we use the cached viewport compositor.
        let tile_mip = inku_render::texture_mip_factor(v.zoom, v.dpi);
        let tile_smooth = self.filter == FilterMode::Smooth;
        // Build ahead, off the UI thread: the mip level the zoom is heading for, and a ring of
        // tiles around the window for panning. (Only ever extra work for the worker: what is
        // shown is still decided by `tile_mip`, so the picture is the same as without it.)
        let tile_ring = inku_render::prefetch_ring(v.zoom, v.dpi);
        let tile_ahead = inku_render::prefetch_mip_factor(v.zoom, v.dpi).unwrap_or(0);
        // The GPU canvas draws any view (rolled ones too), and its texture budget is video
        // memory: when even that is short, the view is drawn from a coarser level, never dropped.
        let gpu = self.tile_cache.gpu_active();
        // The layers merged first (exact at every zoom). A layer changing as a whole every frame
        // (under a floating transform, an effect's preview) shows on its own meanwhile, between
        // the merged layers below and above it.
        let live: Vec<usize> = if self.transform.is_some() {
            vec![active_layer]
        } else if self.effect_active {
            let ids: Vec<u64> = self.effect_bases.iter().map(|(id, _)| *id).collect();
            (0..self.doc.layer_count()).filter(|&i| self.doc.layer_id(i).is_some_and(|id| ids.contains(&id))).collect()
        } else {
            Vec::new()
        };
        self.tile_cache.set_live_layers(&live);
        let tile_mip = if gpu {
            let positions = ((tx1 - tx0 + 1).max(0) * (ty1 - ty0 + 1).max(0)) as usize;
            inku_render::gpu_fit_mip(tile_mip, positions * layer_order.len())
        } else {
            tile_mip
        };
        let mut tile_aligned = (aligned || gpu)
            && self.tile_cache.prepare_visible_tiles(&mut self.doc, tx0, ty0, tx1, ty1, tile_mip, tile_smooth, tile_ring, tile_ahead);

        let filter = self.scaling_filter();
        let (buf, gut) = (doc::BUF as f64, doc::GUTTER as f64);

        // The GPU canvas: all tiles of all layers composited by wgpu into one texture, finished
        // with the canvas's fill, checker and outline. Otherwise GSK draws those first.
        let mut gpu_drawn = false;
        if !(tile_aligned && gpu) {
            self.draw_canvas_base(snap);
        }
        if tile_aligned && gpu {
            // While the camera glides, the tiles are placed by one continuous canvas -> screen
            // map (as for a rolled view), not snapped one by one to whole pixels: snapped tiles
            // each round differently every frame and would shimmer against each other.
            let continuous = !aligned || v.gliding();
            gpu_drawn = self.draw_tiles_gpu(snap, region, (tx0, ty0, tx1, ty1), &layer_order, active_layer, continuous);
            if !gpu_drawn {
                self.draw_canvas_base(snap);
                // The compositor gave up (and switched itself off): this frame, and every later
                // one, is drawn by the GSK tile path.
                tile_aligned = aligned && self.tile_cache.prepare_visible_tiles(
                    &mut self.doc,
                    tx0,
                    ty0,
                    tx1,
                    ty1,
                    tile_mip,
                    tile_smooth,
                    tile_ring,
                    tile_ahead,
                );
            }
        }

        if gpu_drawn {
            // (Drawn above, floating transform included.)
        } else if tile_aligned {
            // Rolled by a multiple of 90 degrees (or not at all): tile edges are snapped to whole
            // device pixels, and each texture is turned and mirrored about its own centre.
            let turned_or_mirrored = v.angle != 0.0 || v.flip_x || v.flip_y;
            let (fx, fy) = (v.sx().signum() as f32, v.sy().signum() as f32);
            let swapped = v.cos_sin().0 == 0.0; // a quarter or three quarters: x and y trade places
            // One tile position: its textures (with their opacities, bottom first) in its snapped
            // screen rectangle (see `View::snap_with_texture`).
            let draw_tile = |snap: &gtk::Snapshot, ([sx0, sy0, sx1, sy1], [qx0, qy0, qx1, qy1]): ([f64; 4], [f64; 4]), textures: &[(f64, gdk::Texture)]| {
                let (qw, qh) = (qx1 - qx0, qy1 - qy0);
                snap.push_clip(&graphene::Rect::new(sx0 as f32, sy0 as f32, (sx1 - sx0) as f32, (sy1 - sy0) as f32));
                let dest = if turned_or_mirrored {
                    snap.save();
                    snap.translate(&graphene::Point::new((qx0 + qw * 0.5) as f32, (qy0 + qh * 0.5) as f32));
                    snap.rotate(v.angle as f32);
                    snap.scale(fx, fy);
                    // The texture's own width and height: on screen they trade places when the
                    // picture lies on its side.
                    let (lw, lh) = if swapped { (qh, qw) } else { (qw, qh) };
                    graphene::Rect::new((-lw * 0.5) as f32, (-lh * 0.5) as f32, lw as f32, lh as f32)
                } else {
                    graphene::Rect::new(qx0 as f32, qy0 as f32, qw as f32, qh as f32)
                };
                for (opacity, tex) in textures {
                    if *opacity < 1.0 {
                        snap.push_opacity(*opacity);
                    }
                    snap.append_scaled_texture(tex, filter, &dest);
                    if *opacity < 1.0 {
                        snap.pop();
                    }
                }
                if turned_or_mirrored {
                    snap.restore();
                }
                snap.pop();
            };
            // Composite one complete layer at a time. This matters for rolled views where
            // neighbouring tile clips overlap slightly to hide seams.
            // The floating transform belongs to the selected layer: it is drawn right after the last
            // visible layer at or below it (before everything if there is none), so layers above
            // it still cover it. (A hidden selected layer is skipped by `layer_order`, hence `<=`.)
            let float_after = self.transform.is_some().then(|| layer_order.iter().copied().rfind(|&i| i <= active_layer)).flatten();
            if self.transform.is_some() && float_after.is_none() {
                self.draw_floating(snap);
            }
            // Nothing floats between the layers: draw tile position by position, every layer of a
            // position inside ONE clip, with the geometry worked out once. Snapped tile rects never
            // overlap in these views, so this is the same picture as layer by layer, with a
            // fraction of the scene nodes (a 4096 px canvas of 5 layers at 1/2 zoom is ~1,300
            // tile textures: 1 clip per position instead of 5 halves what GTK has to walk and
            // draw every frame).
            let grouped = float_after.is_none() && self.transform.is_none();
            if grouped {
                let opacities: Vec<f64> = layer_order.iter().map(|&i| self.doc.layer_opacity(i)).collect();
                let mut layers_here: Vec<(f64, gdk::Texture)> = Vec::with_capacity(layer_order.len());
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        layers_here.clear();
                        for (slot, &layer_index) in layer_order.iter().enumerate() {
                            if let Some(inku_render::TileTex::Gdk(tex)) = self.tile_cache.tile_texture(&self.doc, layer_index, tx, ty) {
                                layers_here.push((opacities[slot], tex));
                            }
                        }
                        if layers_here.is_empty() {
                            continue;
                        }
                        let (c0x, c0y) = ((tx * doc::TILE) as f64, (ty * doc::TILE) as f64);
                        let (c1x, c1y) = (((tx + 1) * doc::TILE).min(cw) as f64, ((ty + 1) * doc::TILE).min(ch) as f64);
                        let Some(place) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else { continue };
                        draw_tile(snap, place, &layers_here);
                    }
                }
            } else {
            for &layer_index in &layer_order {
                let layer_opacity = self.doc.layer_opacity(layer_index);
                if layer_opacity < 1.0 {
                    snap.push_opacity(layer_opacity);
                }
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let Some(inku_render::TileTex::Gdk(tex)) = self.tile_cache.tile_texture(&self.doc, layer_index, tx, ty) else { continue };
                        // The tile's canvas rect, and where it lands on screen (snapped to whole
                        // *device* pixels, which on a 125% screen are not whole logical ones;
                        // neighbours share the exact same snapped edge: no gaps, no overlap, no seam).
                        let (c0x, c0y) = ((tx * doc::TILE) as f64, (ty * doc::TILE) as f64);
                        let (c1x, c1y) = (((tx + 1) * doc::TILE).min(cw) as f64, ((ty + 1) * doc::TILE).min(ch) as f64);
                        let Some(place) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else { continue };
                        draw_tile(snap, place, &[(1.0, tex)]);
                    }
                }
                if layer_opacity < 1.0 {
                    snap.pop();
                }
                if float_after == Some(layer_index) {
                    self.draw_floating(snap);
                }
            }
            }
        } else {
            // Used for arbitrary rotations and, as a last resort, when even reduced visible tile
            // textures exceed the bounded byte budget. The cached viewport image avoids tile churn.
            self.draw_rolled(snap, region);
        }
        // (The floating transform was drawn above, between the layers it belongs between.)
        if !gpu_drawn {
            self.draw_canvas_corners(snap, &screen);
        }
        self.draw_selection(snap);
        self.draw_transform_glint(snap);
        // (Last: the background's pictures went with a fenced frame above, or go now.)
        self.backdrop.flush();
    }
}

impl InkCanvas {
    /// M held (or let go): show the canvas as values only, fading in (or out). A way of looking only.
    pub fn set_value_view(&self, held: bool) {
        {
            let mut st = self.state();
            if st.value_view.held == held {
                return;
            }
            st.value_view.held = held;
        }
        self.queue_draw();
    }
}
