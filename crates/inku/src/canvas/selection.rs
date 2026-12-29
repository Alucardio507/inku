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

impl State {
    /// Everything that lies over the drawing and moves, drawn by one shader into one texture
    /// over the window (see `inku_compositor::SelectionOverlay`): the selection's glint and
    /// marching ants (warm and carried by the box while a transform floats it), the lasso being
    /// dragged, the undo / redo ripples and edge light, and the way-back light. Without a GPU
    /// none of it shows.
    pub(super) fn draw_overlay(&mut self, snap: &gtk::Snapshot) {
        let floating = self.transform.as_ref().is_some_and(|t| t.src.shapes.is_some());
        let shown = self.doc.selection().is_active() && self.transform.is_none();
        let lasso = self.mode == Mode::Lasso && self.lasso.len() >= 2;
        if !shown && !floating && !lasso && self.pulses.is_empty() && self.edges.is_empty() && !self.hint.live {
            return;
        }
        use inku_compositor::{Affine, Band, Coverage, Overlay};
        let v = self.view;
        let (cw, ch) = (self.doc.width(), self.doc.height());
        let (ww, wh) = (self.framing.size.0 as f32, self.framing.size.1 as f32);
        if ww <= 0.0 || wh <= 0.0 {
            return;
        }
        let sel = self.doc.selection();
        let glow = self.hint_glow();
        let glow_colours = self.hint_colours();
        let edge = self.edge_draw();
        let Some(overlay) = self.scene.tiles.gpu_selection_overlay() else { return };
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
            Some(texture) => snap.append_texture(&texture, &graphene::Rect::new(0.0, 0.0, ww, wh)),
            None => self.scene.tiles.gpu_drop_selection_overlay(),
        }
    }

    /// The selection tool's cursor: a dot (changes while pressed), and its name.
    pub(super) fn draw_lasso_cursor(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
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
            self.queue_draw();
            self.notify_tool_changed();
        }
    }
}
