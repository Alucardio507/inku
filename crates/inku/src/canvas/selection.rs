//! The selection on the canvas: the glint over what is selected, marching ants, the lasso
//! being drawn.

use super::*;
use inku_core::raster::IRect;

/// The selection glint, always on while something is selected: a faint tint plus soft diagonal
/// bands drifting from the top-left towards the bottom-right of the *screen* (also when the
/// view is mirrored), in the spirit of Minecraft's enchantment shimmer. Several layers of
/// slightly different angle, spacing and speed slide over each other, so the pattern keeps
/// changing instead of repeating like a single moving bar. Sizes are screen pixels.
pub(super) struct GlintLayer {
    pub(super) tint: (f32, f32, f32),
    /// Opacity at the brightest point of a band.
    pub(super) peak: f32,
    /// Distance between two bands.
    pub(super) period: f32,
    /// Drift speed, px/s.
    pub(super) speed: f32,
    /// Direction of travel, degrees clockwise from "right" on the screen (45 = down-right).
    pub(super) angle: f32,
}

pub(super) const GLINT_LAYERS: [GlintLayer; 2] = [
    GlintLayer { tint: (0.56, 0.36, 1.00), peak: 0.20, period: 280.0, speed: 34.0, angle: 40.0 },
    GlintLayer { tint: (0.30, 0.80, 1.00), peak: 0.12, period: 180.0, speed: 52.0, angle: 58.0 },
];

/// Colour of the faint tint that shows the whole selected area between the bands, and its opacity.
pub(super) const GLINT_BASE: (f32, f32, f32, f32) = (0.55, 0.65, 1.0, 0.05);

/// The glint fades in over this long when the selection changes.
pub(super) const GLINT_FADE_IN: f32 = 0.35;

/// Stops per band: the band profile is a smooth curve, this many straight pieces approximate
/// it (enough that no kink is visible).
pub(super) const GLINT_STOPS: usize = 32;

/// Marching-ants speed, screen pixels per second.
pub(super) const ANTS_SPEED: f64 = 24.0;

/// The selection as GSK paths (canvas coordinates), so drawing it costs no tracing per frame.
pub(super) struct SelCache {
    pub(super) version: u64,
    pub(super) contour: gsk::Path,
    /// One closed path per lasso. Each is filled with the even-odd rule, exactly the rule that
    /// picked its pixels, so a lasso that crosses itself leaves the same holes in the glint as
    /// in the selection. (One shared path with the non-zero rule would fill those loops.)
    pub(super) fills: Vec<gsk::Path>,
    /// Everything is selected (`fills` is empty then).
    pub(super) all: bool,
    /// Bounding box of the selection (x0, y0, x1, y1); inverted (x0 > x1) when empty.
    pub(super) bounds: (f32, f32, f32, f32),
    /// Render nodes built once and appended again every frame. GSK keeps what it rasterised for a
    /// node it sees again, while a fresh node (new fills, new strokes) is rasterised from scratch
    /// on the CPU each frame: with a selection that was most of the frame time.
    pub(super) nodes: RefCell<SelNodes>,
}

#[derive(Default)]
pub(super) struct SelNodes {
    /// Every lasso filled, opaque: the glint's mask.
    pub(super) mask: Option<gsk::RenderNode>,
    /// The zoom the ants nodes were built for (the line widths and dashes are in screen pixels).
    pub(super) zoom: f32,
    /// The marching ants (white line + black dashes), one node per step of the animation.
    pub(super) ants: Vec<Option<gsk::RenderNode>>,
}

/// The marching ants repeat every `ANTS_PERIOD` screen pixels; the animation is cut into this
/// many steps (half a pixel each: still smooth, and each step is rasterised only once).
pub(super) const ANTS_PERIOD: f64 = 12.0;

pub(super) const ANTS_STEPS: usize = 24;

impl SelCache {
    pub(super) fn new(version: u64, contour: gsk::Path, fills: Vec<gsk::Path>, all: bool, bounds: (f32, f32, f32, f32)) -> Self {
        SelCache { version, contour, fills, all, bounds, nodes: RefCell::new(SelNodes::default()) }
    }

    /// The glint's mask (all lassos, even-odd each), built on first use.
    pub(super) fn mask_node(&self) -> Option<gsk::RenderNode> {
        let mut n = self.nodes.borrow_mut();
        if n.mask.is_none() {
            let s = gtk::Snapshot::new();
            let opaque = gdk::RGBA::new(1.0, 1.0, 1.0, 1.0);
            for path in &self.fills {
                s.append_fill(path, gsk::FillRule::EvenOdd, &opaque);
            }
            n.mask = s.to_node();
        }
        n.mask.clone()
    }

    /// The marching ants at animation step `step` for zoom `z`, built on first use.
    pub(super) fn ants_node(&self, z: f32, step: usize) -> Option<gsk::RenderNode> {
        let mut n = self.nodes.borrow_mut();
        if n.zoom != z || n.ants.len() != ANTS_STEPS {
            n.zoom = z;
            n.ants = vec![None; ANTS_STEPS];
        }
        let step = step % ANTS_STEPS;
        if n.ants[step].is_none() {
            let s = gtk::Snapshot::new();
            let width = 1.5 / z;
            s.append_stroke(&self.contour, &gsk::Stroke::new(width), &gdk::RGBA::new(1.0, 1.0, 1.0, 0.95));
            let black = gsk::Stroke::new(width);
            let dash = 6.0 / z;
            black.set_dash(&[dash, dash]);
            black.set_dash_offset((step as f64 * ANTS_PERIOD / ANTS_STEPS as f64) as f32 / z);
            s.append_stroke(&self.contour, &black, &gdk::RGBA::new(0.0, 0.0, 0.0, 0.95));
            n.ants[step] = s.to_node();
        }
        n.ants[step].clone()
    }
}

pub(super) fn build_sel_cache(sel: &Selection, cw: i32, ch: i32) -> SelCache {
    let contour = gsk::PathBuilder::new();
    for poly in sel.contour() {
        if let Some(&(x0, y0)) = poly.first() {
            contour.move_to(x0, y0);
            for &(x, y) in &poly[1..] {
                contour.line_to(x, y);
            }
        }
    }
    let mut fills = Vec::new();
    let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    if sel.is_all() {
        b = (0.0, 0.0, cw as f32, ch as f32);
    } else {
        for poly in sel.shapes() {
            let Some(&(x0, y0)) = poly.first() else { continue };
            let fill = gsk::PathBuilder::new();
            fill.move_to(x0, y0);
            for &(x, y) in poly {
                fill.line_to(x, y);
                b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
            }
            fill.close();
            fills.push(fill.to_path());
        }
    }
    SelCache::new(sel.version(), contour.to_path(), fills, sel.is_all(), b)
}

impl State {
    /// The selection: a constant, soft diagonal glint over it, and marching ants around it.
    pub(super) fn draw_selection(&mut self, snap: &gtk::Snapshot) {
        self.lasso_on_gpu = false;
        self.xform_glint_on_gpu = false;
        self.pulses_on_gpu = false;
        self.hint.on_gpu = false;
        // (While it floats, the transform's selection is drawn instead, warm, carried by the box.)
        let floating = self.transform.as_ref().is_some_and(|t| t.src.shapes.is_some());
        let shown = self.doc.selection().is_active() && self.transform.is_none();
        let lasso = self.mode == Mode::Lasso && self.lasso.len() >= 2;
        // The undo / redo ripples and the way-back light are drawn in the same GPU pass (see
        // `draw_pulses` and `draw_offscreen_hint` otherwise).
        if !shown && !floating && !lasso && self.pulses.is_empty() && self.edges.is_empty() && !self.hint.live {
            return;
        }
        if self.draw_selection_gpu(snap, shown, lasso) {
            self.xform_glint_on_gpu = floating;
            self.lasso_on_gpu = lasso;
            self.pulses_on_gpu = true;
            self.hint.on_gpu = true;
            return;
        }
        if !shown {
            return;
        }
        let sel = self.doc.selection();
        let age = sel.changed_age().as_secs_f32();
        if self.sel_cache.as_ref().is_none_or(|c| c.version != sel.version()) {
            self.sel_cache = Some(build_sel_cache(sel, self.doc.width(), self.doc.height()));
        }
        let Some(cache) = self.sel_cache.as_ref() else { return };
        self.draw_glint(snap, cache, age, (&GLINT_BASE, &GLINT_LAYERS));
    }

    /// The selection (and the lasso being dragged) drawn by a shader into one texture over the
    /// window: see `gpu_canvas/selection.rs`. False if the GPU overlay is not available (the GSK
    /// overlay is drawn instead).
    pub(super) fn draw_selection_gpu(&mut self, snap: &gtk::Snapshot, shown: bool, lasso: bool) -> bool {
        use inku_compositor::{Affine, Band, Coverage, Overlay};
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let (ww, wh) = (self.framing.size.0 as f32, self.framing.size.1 as f32);
        if ww <= 0.0 || wh <= 0.0 {
            return false;
        }
        let sel = self.doc.selection();
        let glow = self.hint_glow();
        let glow_colours = self.hint_colours();
        let edge = self.edge_draw();
        let Some(overlay) = self.scene.tiles.gpu_selection_overlay() else { return false };
        // Coverage inside `r`, one byte per pixel (halved until the device takes it), filled from
        // a selection's runs, rows on all cores.
        let upload = |overlay: &mut inku_compositor::SelectionOverlay, key: u64, sel: &inku_doc::select::Selection, r: IRect| {
            let (w, h) = (r.x1 - r.x0, r.y1 - r.y0);
            let max = overlay.max_side().max(1) as i32;
            let mut k = 1i32;
            while (w + k - 1) / k > max || (h + k - 1) / k > max {
                k *= 2;
            }
            let (mw, mh) = ((w + k - 1) / k, (h + k - 1) / k);
            let mut bytes = vec![0u8; (mw * mh) as usize];
            {
                use rayon::prelude::*;
                bytes.par_chunks_mut(mw as usize).enumerate().for_each(|(my, row)| {
                    let sy = (my as i32 * k + k / 2).min(h - 1);
                    sel.runs(r.y0 + sy, r.x0, r.x1, &mut |a, b| {
                        let (a, b) = (a - r.x0, b - r.x0);
                        // Mask texel x covers k*x..k*x+k: on if its middle pixel is.
                        let x0 = ((a - k / 2 + k - 1) / k).max(0);
                        let x1 = ((b - 1 - k / 2) / k + 1).min(mw);
                        if x1 > x0 {
                            row[x0 as usize..x1 as usize].fill(255);
                        }
                    });
                });
            }
            overlay.set_mask(key, mw as u32, mh as u32, &bytes);
        };
        let hash = |xs: &[u64]| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for &x in xs {
                h = (h ^ x).wrapping_mul(0x100_0000_01b3);
            }
            h
        };
        let floating = self.transform.as_ref().and_then(|t| t.src.shapes.as_ref().map(|shapes| (t, shapes)));
        let (coverage, to_mask, extent, age, look, origin) = if let Some((t, shapes)) = floating {
            // A transform floats a selection: its own mask, in the picked-up area's space, made
            // once per session; the box only changes the map from the screen to it.
            let from = t.src.bounds;
            let (sw, sh) = t.src.size();
            let key = hash(&[0x7f_0a7, t.born as u64, shapes.as_ptr() as usize as u64, shapes.len() as u64]);
            if overlay.mask_version() != Some(key) && sw > 0 && sh > 0 {
                let mut local = inku_doc::select::Selection::new(sw, sh);
                let (ox, oy) = (from.x0 as f32, from.y0 as f32);
                for poly in shapes {
                    let moved: Vec<(f32, f32)> = poly.iter().map(|&(x, y)| (x - ox, y - oy)).collect();
                    local.add_polygon(&moved);
                }
                upload(overlay, key, &local, IRect { x0: 0, y0: 0, x1: sw, y1: sh });
            }
            let xf = t.xf;
            let to_mask = Affine::from_fn(|x, y| {
                let (sx, sy) = xf.unmap_point(from, v.to_canvas(x, y));
                (sx - from.x0 as f64, sy - from.y0 as f64)
            });
            let origin = xf
                .corners()
                .into_iter()
                .map(|(x, y)| v.to_screen(x, y))
                .min_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)))
                .unwrap_or((0.0, 0.0));
            (Coverage::Mask(key), to_mask, (sw as f32, sh as f32), 10.0, (&TRANSFORM_BASE, &TRANSFORM_LAYERS), origin)
        } else {
            // One selection for the whole drawing (it moves with the selected layer): the mask is
            // named by document and version, and holds its bounds (and a blank pixel around them) only (the whole of a 16k canvas
            // is 268 MB, a stall at every change).
            let key = hash(&[self.doc.document_id(), sel.version()]);
            let coverage = if !shown {
                Coverage::Nothing
            } else if sel.is_all() {
                Coverage::All
            } else {
                Coverage::Mask(key)
            };
            let whole = IRect { x0: 0, y0: 0, x1: cw, y1: ch };
            let area = if matches!(coverage, Coverage::Mask(_)) { sel.bounds().map_or(whole, |b| IRect { x0: (b.x0 - 1).max(0), y0: (b.y0 - 1).max(0), x1: (b.x1 + 1).min(cw), y1: (b.y1 + 1).min(ch) }) } else { whole };
            if matches!(coverage, Coverage::Mask(_)) && overlay.mask_version() != Some(key) {
                upload(overlay, key, sel, area);
            }
            // The bands start from the selection's corner that is top-left as seen on screen.
            let origin = sel
                .bounds()
                .map(|b| {
                    [(b.x0, b.y0), (b.x1, b.y0), (b.x0, b.y1), (b.x1, b.y1)]
                        .into_iter()
                        .map(|(x, y)| v.to_screen(x as f64, y as f64))
                        .min_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)))
                        .unwrap_or((0.0, 0.0))
                })
                .unwrap_or((0.0, 0.0));
            let to_mask = Affine::from_fn(|x, y| {
                let (x, y) = v.to_canvas(x, y);
                (x - area.x0 as f64, y - area.y0 as f64)
            });
            (coverage, to_mask, ((area.x1 - area.x0) as f32, (area.y1 - area.y0) as f32), sel.changed_age().as_secs_f32(), (&GLINT_BASE, &GLINT_LAYERS), origin)
        };

        let fade = {
            let a = (age / GLINT_FADE_IN).clamp(0.0, 1.0);
            a * a * (3.0 - 2.0 * a)
        };
        let band = |l: &GlintLayer| {
            let a = l.angle.to_radians();
            Band { dir: (a.cos(), a.sin()), period: l.period, speed: l.speed, rgb: l.tint, peak: l.peak }
        };
        let o = Overlay {
            size: (ww, wh),
            scale: v.dpi.max(1.0) as f32,
            to_canvas: Affine::from_fn(|x, y| v.to_canvas(x, y)),
            canvas: (cw as f32, ch as f32),
            to_mask,
            mask_extent: extent,
            coverage,
            time: ((glib::monotonic_time() % 3_600_000_000) as f64 / 1_000_000.0) as f32,
            fade,
            tint: *look.0,
            bands: [band(&look.1[0]), band(&look.1[1])],
            origin: (origin.0 as f32, origin.1 as f32),
            accent: crate::theme::now().lit,
            glow,
            glow_colours,
            lasso: if lasso {
                self.lasso.iter().map(|&(x, y)| {
                    let (sx, sy) = v.to_screen(x, y);
                    (sx as f32, sy as f32)
                }).collect()
            } else {
                Vec::new()
            },
            pulses: {
                let now = glib::monotonic_time();
                self.pulses
                    .iter()
                    .map(|p| {
                        let (t, fade) = p.moment(now);
                        inku_compositor::PulseDraw {
                            id: p.id,
                            field: p.field.clone(),
                            size: (p.size.0 as u32, p.size.1 as u32),
                            rect: p.r,
                            margin: p.margin as f32,
                            span: p.span,
                            t,
                            fade,
                            near: p.grad.0,
                            far: p.grad.1,
                        }
                    })
                    .collect()
            },
            edge,
        };
        match overlay.render(&o) {
            Some(texture) => {
                snap.append_texture(&texture, &graphene::Rect::new(0.0, 0.0, ww, wh));
                true
            }
            None => {
                self.scene.tiles.gpu_drop_selection_overlay();
                false
            }
        }
    }

    /// The selection's overlay: a faint tint, bands of light drifting across it, and marching
    /// ants round it. `look` is the tint's colour and the bands (see `GLINT_*`, `TRANSFORM_*`).
    pub(super) fn draw_glint(&self, snap: &gtk::Snapshot, cache: &SelCache, age: f32, look: (&(f32, f32, f32, f32), &[GlintLayer; 2])) {
        let now_us = glib::monotonic_time();
        let v = self.view;
        let z = v.zoom as f32;

        enter_canvas_space(snap, &v); // from here on: canvas coordinates

        // The glint: always there, so it never stops saying what is selected. Only the part of
        // the selection that is on screen is drawn (and nothing if none is), so no node is
        // ever empty, huge or off-screen.
        let (bx0, by0, bx1, by1) = cache.bounds;
        let (ww, wh) = (self.framing.size.0 as f64, self.framing.size.1 as f64);
        let (mut ax, mut ay, mut cx, mut cy) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (sx, sy) in [(0.0, 0.0), (ww, 0.0), (0.0, wh), (ww, wh)] {
            let (x, y) = v.to_canvas(sx, sy); // the window's corners: a rotated box once rolled
            (ax, ay, cx, cy) = (ax.min(x), ay.min(y), cx.max(x), cy.max(y));
        }
        let (rx0, ry0) = (bx0.max(ax as f32), by0.max(ay as f32));
        let (rx1, ry1) = (bx1.min(cx as f32), by1.min(cy as f32));
        if rx1 - rx0 > 0.0 && ry1 - ry0 > 0.0 && (cache.all || !cache.fills.is_empty()) {
            let fade = {
                let a = (age / GLINT_FADE_IN).clamp(0.0, 1.0);
                a * a * (3.0 - 2.0 * a)
            };
            let rect = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);
            let t = now_us as f64 / 1_000_000.0;
            // A direction on screen -> the same direction in canvas axes: undo the roll, then the mirror.
            let (rc, rs) = v.cos_sin();
            let (fx, fy) = (v.sx().signum(), v.sy().signum());
            // The bands start from the selection's corner that is top-left *as seen on screen*.
            let screen_sum = |p: &(f32, f32)| {
                let (x, y) = v.to_screen(p.0 as f64, p.1 as f64);
                x + y
            };
            let (ox, oy) = [(bx0, by0), (bx1, by0), (bx0, by1), (bx1, by1)]
                .into_iter()
                .min_by(|a, b| screen_sum(a).total_cmp(&screen_sum(b)))
                .unwrap_or((bx0, by0));
            let (br, bg, bb, ba) = *look.0;

            // The glint is masked by the selection: first the mask (every lasso filled on its
            // own, opaque, so overlaps just stay opaque = the union), then what is masked.
            snap.push_mask(gsk::MaskMode::Alpha);
            if cache.all {
                snap.append_color(&gdk::RGBA::new(1.0, 1.0, 1.0, 1.0), &rect);
            } else if let Some(mask) = cache.mask_node() {
                snap.append_node(&mask); // the same node every frame: GSK reuses what it drew
            }
            snap.pop();
            snap.append_color(&gdk::RGBA::new(br, bg, bb, ba * fade), &rect);
            for layer in look.1 {
                // Soft band profile, 0 -> peak -> 0: a raised cosine (smooth at both ends and
                // at the repeat), slightly narrowed so there are calm gaps between the bands.
                let stops: Vec<gsk::ColorStop> = (0..=GLINT_STOPS)
                    .map(|i| {
                        let u = i as f32 / GLINT_STOPS as f32;
                        let w = (0.5 - 0.5 * (std::f32::consts::TAU * u).cos()).powf(1.5);
                        let (r, g, b) = layer.tint;
                        gsk::ColorStop::new(u, gdk::RGBA::new(r, g, b, layer.peak * w * fade))
                    })
                    .collect();
                let a = layer.angle.to_radians();
                let (sdx, sdy) = (a.cos() as f64, a.sin() as f64); // direction of travel on screen
                let (ux, uy) = (rc * sdx + rs * sdy, -rs * sdx + rc * sdy);
                let (dx, dy) = ((ux * fx) as f32, (uy * fy) as f32); // unit direction, canvas axes
                let period = layer.period / z; // screen px -> canvas px
                let phase = ((t * layer.speed as f64) % layer.period as f64) as f32 / z;
                let start = graphene::Point::new(ox + dx * phase, oy + dy * phase);
                let end = graphene::Point::new(start.x() + dx * period, start.y() + dy * period);
                snap.append_repeating_linear_gradient(&rect, &start, &end, &stops);
            }
            snap.pop();
        }

        // Marching ants: a white line with black dashes sliding along it. Cut into steps, each
        // built once (see `SelCache::ants_node`), instead of new strokes every frame.
        let phase = (now_us as f64 / 1_000_000.0 * ANTS_SPEED) % ANTS_PERIOD;
        let step = (phase / ANTS_PERIOD * ANTS_STEPS as f64) as usize;
        if let Some(ants) = cache.ants_node(z, step) {
            snap.append_node(&ants);
        }
        snap.restore();
    }

    /// The selection tool's cursor: a dot (changes while pressed), its name, and the lasso
    /// being dragged.
    pub(super) fn draw_lasso_overlay(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        let v = self.view;
        let z = v.zoom as f32;
        if self.mode == Mode::Lasso && self.lasso.len() >= 2 && !self.lasso_on_gpu {
            let b = gsk::PathBuilder::new();
            b.move_to(self.lasso[0].0 as f32, self.lasso[0].1 as f32);
            for p in &self.lasso[1..] {
                b.line_to(p.0 as f32, p.1 as f32);
            }
            let open = b.to_path();
            let closing = gsk::PathBuilder::new();
            let (first, last) = (self.lasso[0], self.lasso[self.lasso.len() - 1]);
            closing.move_to(last.0 as f32, last.1 as f32);
            closing.line_to(first.0 as f32, first.1 as f32);
            let closing = closing.to_path();
            enter_canvas_space(snap, &v);
            snap.append_stroke(&open, &gsk::Stroke::new(3.0 / z), &gdk::RGBA::new(0.0, 0.0, 0.0, 0.8));
            snap.append_stroke(&open, &gsk::Stroke::new(1.2 / z), &gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
            let dashed = gsk::Stroke::new(1.0 / z);
            dashed.set_dash(&[4.0 / z, 4.0 / z]);
            snap.append_stroke(&closing, &dashed, &gdk::RGBA::new(1.0, 1.0, 1.0, 0.8));
            snap.restore();
        }
        if !self.inside || self.space || self.mode == Mode::Pan {
            return;
        }
        let (x, y) = (self.pointer.0.round() as f32, self.pointer.1.round() as f32);
        let square = |half: f32, c: gdk::RGBA| snap.append_color(&c, &graphene::Rect::new(x - half, y - half, 2.0 * half, 2.0 * half));
        if self.mode == Mode::Lasso {
            square(4.0, gdk::RGBA::new(0.0, 0.0, 0.0, 1.0)); // pressed: a bigger, coloured dot
            square(3.0, gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
            square(2.0, crate::theme::rgba(crate::theme::now().lit, 1.0));
        } else {
            square(3.0, gdk::RGBA::new(0.0, 0.0, 0.0, 1.0)); // idle: a small white dot
            square(2.0, gdk::RGBA::new(1.0, 1.0, 1.0, 1.0));
        }
        // Use the same floating tool-name card as the eraser so labels stay consistent.
        self.draw_tool_tag(snap, label, widget, (self.pointer.0, self.pointer.1, 0, 0.0), (icon::LASSO, "Lasso"));
    }
}

impl InkCanvas {
    /// G: switch to the selection (lasso) tool, or back to drawing.
    pub fn toggle_lasso(&self) {
        {
            let mut st = self.state();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.selecting = !st.selecting;
            st.picking = false;
        }
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed();
        self.notify_tool_changed();
    }

    /// Ctrl+A (any tool): select the whole canvas.
    pub fn select_all(&self) {
        inku_diag::actions::did("select all");
        {
            let mut st = self.state();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.doc.select_all(); // an undo step
        }
        self.queue_draw();
    }

    /// Ctrl+D (any tool): drop the selection; painting works everywhere again.
    pub fn deselect(&self) {
        inku_diag::actions::did("select none");
        {
            let mut st = self.state();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.doc.deselect(); // an undo step
        }
        self.queue_draw();
    }

    /// Select what is drawn on a layer, or on every picked layer if it is picked.
    pub fn layer_alpha_to_selection(&self, index: usize) {
        let changed = {
            let mut st = self.state();
            let targets = st.doc.targets(index);
            st.doc.layers_alpha_to_selection(&targets)
        };
        if changed {
            self.state().sel_cache = None;
            self.queue_draw();
            self.notify_tool_changed();
        }
    }
}
