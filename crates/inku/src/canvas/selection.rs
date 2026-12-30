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

/// More texels than this, and only what is about in sight of a selection goes to the GPU.
const MASK_TEXELS: i64 = 32 << 20;

/// What the mask on the GPU shows: which selection, which part of it (canvas pixels), and how many
/// canvas pixels a texel stands for each way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct MaskPart {
    of: u64,
    area: IRect,
    step: i32,
}

impl MaskPart {
    /// The part of selection `of` (within `all`) to show where `seen` is in sight and a canvas
    /// pixel is `sharp` of the screen's: no finer than the screen shows (the whole of a 16k canvas
    /// is 268 MB), or `kept` while that is fine enough and reaches over all that is in sight.
    fn pick(kept: Option<MaskPart>, of: u64, all: IRect, seen: IRect, sharp: f64, max_side: i32) -> MaskPart {
        let both = |a: IRect, b: IRect| IRect { x0: a.x0.max(b.x0), y0: a.y0.max(b.y0), x1: a.x1.min(b.x1), y1: a.y1.min(b.y1) };
        let (w, h) = (all.x1 - all.x0, all.y1 - all.y0);
        let mut step = 1;
        while (step < 64 && 2.0 * step as f64 * sharp <= 1.0) || (w.max(h) + step - 1) / step > max_side {
            step *= 2;
        }
        let shows = both(all, seen);
        let covers = |a: IRect| shows.x1 <= shows.x0 || shows.y1 <= shows.y0 || both(a, shows) == shows;
        if let Some(kept) = kept.filter(|k| k.of == of && k.step <= step && covers(k.area)) {
            return kept;
        }
        let mut area = all;
        if (w / step) as i64 * (h / step) as i64 > MASK_TEXELS {
            // (A quarter of a window more on every side, so that not every pan needs another.)
            let (mx, my) = ((seen.x1 - seen.x0) / 4, (seen.y1 - seen.y0) / 4);
            area = both(all, IRect { x0: seen.x0 - mx, y0: seen.y0 - my, x1: seen.x1 + mx, y1: seen.y1 + my });
            if area.x1 <= area.x0 || area.y1 <= area.y0 {
                area = IRect { x0: 0, y0: 0, x1: 0, y1: 0 };
            }
        }
        MaskPart { of, area, step }
    }

    /// Names this mask for the overlay.
    fn version(&self) -> u64 {
        hash(&[self.of, self.area.x0 as u64, self.area.y0 as u64, self.area.x1 as u64, self.area.y1 as u64, self.step as u64])
    }
}

/// FNV-1a over words.
fn hash(xs: &[u64]) -> u64 {
    xs.iter().fold(0xcbf2_9ce4_8422_2325, |h, &x| (h ^ x).wrapping_mul(0x100_0000_01b3))
}

impl State {
    /// Everything that lies over the drawing and moves, drawn by one shader into one texture
    /// over the window (see `inku_compositor::SelectionOverlay`): the selection's glint and
    /// marching ants (warm and carried by the box while a transform floats it), the lasso being
    /// dragged, the undo / redo ripples and edge light, and the way-back light. Without a GPU
    /// none of it shows.
    pub(super) fn draw_overlay(&mut self, snap: &gtk::Snapshot) {
        let _part = inku_diag::part("selection: overlay");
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
        let upload = |overlay: &mut inku_compositor::SelectionOverlay, sel: &inku_doc::select::Selection, part: MaskPart| {
            let (r, k) = (part.area, part.step);
            let (w, h) = (r.x1 - r.x0, r.y1 - r.y0);
            let (mw, mh) = ((w + k - 1) / k, (h + k - 1) / k);
            overlay.set_mask(part.version(), mw as u32, mh as u32, |my, on| {
                let sy = (my as i32 * k + k / 2).min(h - 1);
                sel.runs(r.y0 + sy, r.x0, r.x1, &mut |a, b| {
                    let (a, b) = (a - r.x0, b - r.x0);
                    // Mask texel x covers k*x..k*x+k: on if its middle pixel is.
                    let x0 = ((a - k / 2 + k - 1) / k).max(0);
                    let x1 = ((b - 1 - k / 2) / k + 1).min(mw);
                    if x1 > x0 {
                        on(x0 as usize, x1 as usize);
                    }
                });
            });
        };
        let max_side = overlay.max_side().max(1) as i32;
        // What is in sight, in the space `to` takes the screen to (the canvas, or a floating
        // selection's own), and how many of the screen's pixels one of the canvas's is.
        let seen = |to: &dyn Fn(f64, f64) -> (f64, f64)| {
            let corners = [(0.0, 0.0), (ww, 0.0), (0.0, wh), (ww, wh)].map(|(x, y)| to(x as f64, y as f64));
            corners.iter().fold(IRect::EMPTY, |r, &(x, y)| r.union(IRect { x0: x.floor() as i32, y0: y.floor() as i32, x1: x.ceil() as i32 + 1, y1: y.ceil() as i32 + 1 }))
        };
        let sharp = v.zoom * v.dpi.max(1.0);
        let on_gpu = overlay.mask_version();
        let kept = self.mask_part.filter(|part| on_gpu == Some(part.version()));
        let floating = self.transform.as_ref().and_then(|t| t.src.shapes.as_ref().map(|shapes| (t, shapes)));
        let (coverage, to_mask, extent, age, look, origin) = if let Some((t, shapes)) = floating {
            // A transform floats a selection: its own mask, in the picked-up area's space, made
            // once per session (and finer when it is seen bigger); the box only changes the map
            // from the screen to it.
            let from = t.src.bounds;
            let (sw, sh) = t.src.size();
            let key = hash(&[0x7f_0a7, t.born as u64, shapes.as_ptr() as usize as u64, shapes.len() as u64]);
            let whole = IRect { x0: 0, y0: 0, x1: sw.max(1), y1: sh.max(1) };
            let stretch = (t.xf.w() as f64 / whole.x1 as f64).max(t.xf.h() as f64 / whole.y1 as f64);
            let xf = t.xf;
            let to_lifted = |x: f64, y: f64| {
                let (sx, sy) = xf.unmap_point(from, v.to_canvas(x, y));
                (sx - from.x0 as f64, sy - from.y0 as f64)
            };
            let part = MaskPart::pick(kept, key, whole, seen(&to_lifted), sharp * stretch, max_side);
            let area = part.area;
            let coverage = if area.x1 <= area.x0 {
                Coverage::Nothing // (none of it is in sight)
            } else {
                if on_gpu != Some(part.version()) {
                    upload(overlay, t.outline(shapes), part);
                }
                self.mask_part = Some(part);
                Coverage::Mask(part.version())
            };
            let to_mask = Affine::from_fn(|x, y| {
                let (x, y) = to_lifted(x, y);
                (x - area.x0 as f64, y - area.y0 as f64)
            });
            let origin = xf
                .corners()
                .into_iter()
                .map(|(x, y)| v.to_screen(x, y))
                .min_by(|a, b| (a.0 + a.1).total_cmp(&(b.0 + b.1)))
                .unwrap_or((0.0, 0.0));
            (coverage, to_mask, ((area.x1 - area.x0) as f32, (area.y1 - area.y0) as f32), 10.0, (&TRANSFORM_BASE, &TRANSFORM_LAYERS), origin)
        } else {
            // One selection for the whole drawing (it moves with the selected layer): the mask is
            // named by document, version and part, and holds its bounds (and a blank pixel around
            // them) only, as finely as they are seen (the whole of a 16k canvas is 268 MB, a stall
            // at every change).
            let key = hash(&[self.doc.document_id(), sel.version()]);
            let whole = IRect { x0: 0, y0: 0, x1: cw, y1: ch };
            let (coverage, area) = if !shown {
                (Coverage::Nothing, whole)
            } else if sel.is_all() {
                (Coverage::All, whole)
            } else {
                let all = sel.bounds().map_or(whole, |b| IRect { x0: (b.x0 - 1).max(0), y0: (b.y0 - 1).max(0), x1: (b.x1 + 1).min(cw), y1: (b.y1 + 1).min(ch) });
                let part = MaskPart::pick(kept, key, all, seen(&|x, y| v.to_canvas(x, y)), sharp, max_side);
                if part.area.x1 <= part.area.x0 {
                    (Coverage::Nothing, whole) // (none of it is in sight)
                } else {
                    if on_gpu != Some(part.version()) {
                        upload(overlay, sel, part);
                    }
                    self.mask_part = Some(part);
                    (Coverage::Mask(part.version()), part.area)
                }
            };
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mask_is_as_fine_as_it_is_seen_and_kept_while_it_serves() {
        let all = IRect { x0: 0, y0: 0, x1: 16384, y1: 16384 };
        let pick = |kept, seen, sharp| MaskPart::pick(kept, 7, all, seen, sharp, 16384);
        // The whole canvas in the window: a texel for no more than a pixel of the screen.
        let far = pick(None, all, 0.1);
        assert_eq!((far.area, far.step), (all, 8));
        // Closer: finer, and once the whole would be too much, only about what is in sight.
        let window = IRect { x0: 6000, y0: 6000, x1: 8560, y1: 7440 };
        let near = pick(Some(far), window, 1.0);
        assert_eq!((near.area, near.step), (IRect { x0: 5360, y0: 5640, x1: 9200, y1: 7800 }, 1));
        // Panned a little, it still serves; past its edge it does not.
        assert_eq!(pick(Some(near), IRect { x0: 6600, x1: 9160, ..window }, 1.0), near);
        assert_ne!(pick(Some(near), IRect { x0: 6700, x1: 9260, ..window }, 1.0), near);
        // Further away again it is finer than it need be, but does not reach over all in sight.
        assert_eq!(pick(Some(near), all, 0.1), far);
        // Another selection, and none of this one in sight.
        assert_ne!(MaskPart::pick(Some(far), 8, all, all, 0.1, 16384).version(), far.version());
        let gone = pick(None, IRect { x0: 20000, y0: 0, x1: 22560, y1: 1440 }, 1.0);
        assert!(gone.area.x1 <= gone.area.x0);
        // A device that takes less.
        assert_eq!(MaskPart::pick(None, 7, all, all, 1.0, 8192).step, 2);
    }
}
