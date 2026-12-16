//! The transform tool on the canvas: handles, hit testing, dragging, the floating pixels
//! and their buttons; copy and paste.

use super::*;

/// While transforming, the selection's glint is warm (amber and coral) instead of violet and cyan,
/// so what is floating is told apart at a glance from a selection at rest.
pub(super) const TRANSFORM_LAYERS: [GlintLayer; 2] = [
    GlintLayer { tint: (1.00, 0.62, 0.18), peak: 0.22, period: 280.0, speed: 34.0, angle: 40.0 },
    GlintLayer { tint: (1.00, 0.38, 0.52), peak: 0.13, period: 180.0, speed: 52.0, angle: 58.0 },
];

pub(super) const TRANSFORM_BASE: (f32, f32, f32, f32) = (1.0, 0.72, 0.42, 0.06);

/// Transform tool: how close (screen pixels) the pointer must be to a handle to take it, how big
/// a handle is drawn, and the shortest box edge (on screen) that still gets a handle in its middle.
pub(super) const HANDLE_GRAB: f64 = 14.0;

pub(super) const HANDLE_SIZE: f32 = 9.0;

pub(super) const EDGE_HANDLE_MIN: f64 = 28.0;

/// The round apply / cancel buttons next to the transform box: size, gap, and padding of their pill.
pub(super) const BTN: f32 = 34.0;

pub(super) const BTN_GAP: f32 = 8.0;

pub(super) const BTN_PAD: f32 = 6.0;

/// Does handle `h` exist on a box whose edges look `across` (horizontal) and `down` (vertical)
/// pixels long on screen? The middle handle of a very short edge would sit on its corners.
pub(super) fn handle_shown(h: Handle, across: f64, down: f64) -> bool {
    h.is_corner() || (h.hx == 0 && across >= EDGE_HANDLE_MIN) || (h.hy == 0 && down >= EDGE_HANDLE_MIN)
}

impl State {
    /// Ctrl+T: pick up the selection (or, with none, everything drawn) and let it float.
    pub(super) fn begin_transform(&mut self) {
        if self.transform.is_some() || self.mode != Mode::Idle {
            return;
        }
        if self.doc.active_hidden() {
            self.say(HIDDEN_LAYER);
            return;
        }
        // (Every picked layer is lifted along: see `LayerStack::lift_picked`.)
        match self.doc.lift_picked() {
            Ok((lifted, others, restore)) => {
                self.picking = false; // (the lasso stays selected underneath: it is back after Enter / Esc)
                self.notice = None;
                self.sel_cache = None; // (the topmost picked layer is selected meanwhile)
                let picture = (!others.is_empty()).then(|| self.doc.floating_picture(&lifted, &others));
                self.transform = Some(Transform::with_layers(lifted, others, restore, picture));
                self.update_hover();
            }
            Err(LiftError::Empty) => self.say("Nothing to transform: nothing is drawn or selected"),
            Err(LiftError::TooLarge) => self.say("Too large to transform: not enough free memory"),
        }
    }

    /// How long a horizontal and a vertical edge of the box look on screen.
    pub(super) fn edge_lengths(&self, xf: &inku_core::geometry::Xf) -> (f64, f64) {
        let v = self.view;
        let len = |a: (f64, f64), b: (f64, f64)| ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2)).sqrt();
        let corners = xf.corners().map(|p| v.to_screen(p.0, p.1));
        (len(corners[0], corners[1]), len(corners[0], corners[3]))
    }

    /// What is under screen point (x, y): the nearest handle within reach, else the picture
    /// (dragging anywhere that is not a handle moves it, which is easy to hit with a pen).
    pub(super) fn hit_test(&self, x: f64, y: f64) -> Hit {
        let Some(t) = self.transform.as_ref() else { return Hit::Body };
        let v = self.view;
        if let Some(pos) = self.xform_buttons() {
            for (i, (bx, by)) in pos.into_iter().enumerate() {
                let (bx, by) = (bx as f64, by as f64);
                if x >= bx && x <= bx + BTN as f64 && y >= by && y <= by + BTN as f64 {
                    return if i == 0 { Hit::Cancel } else { Hit::Apply };
                }
            }
        }
        let rotate = t.xf.rotation_handle_point(26.0 / v.zoom);
        let rotate_screen = v.to_screen(rotate.0, rotate.1);
        let rotate_distance = ((rotate_screen.0 - x).powi(2) + (rotate_screen.1 - y).powi(2)).sqrt();
        if rotate_distance <= HANDLE_GRAB {
            return Hit::Rotate;
        }
        let (across, down) = self.edge_lengths(&t.xf);
        let mut best: Option<(f64, Handle)> = None;
        for h in Handle::ALL {
            if !handle_shown(h, across, down) {
                continue;
            }
            let p = t.xf.handle_point(h);
            let (sx, sy) = v.to_screen(p.0, p.1);
            let d = ((sx - x).powi(2) + (sy - y).powi(2)).sqrt();
            if d <= HANDLE_GRAB && best.is_none_or(|(b, _)| d < b) {
                best = Some((d, h));
            }
        }
        best.map_or(Hit::Body, |(_, h)| Hit::Handle(h))
    }

    /// Looks again at what the pointer is over. True if that changed (the cursor follows it).
    pub(super) fn update_hover(&mut self) -> bool {
        let frame = if self.frame_view.held && self.inside && self.transform.is_none() && !self.effect_active {
            self.frame_hit(self.pointer.0, self.pointer.1)
        } else {
            None
        };
        let frame_changed = frame != self.frame_hover;
        self.frame_hover = frame;
        if self.transform.is_none() {
            return frame_changed;
        }
        let hit = if self.inside { self.hit_test(self.pointer.0, self.pointer.1) } else { Hit::Body };
        let Some(t) = self.transform.as_mut() else { return false };
        let changed = t.hover != hit;
        t.hover = hit;
        changed
    }

    /// The system cursor for the transform tool: arrows along the way the handle under the
    /// pointer moves on screen (so a rolled or mirrored view gets the right ones), a hand over
    /// the picture.
    pub(super) fn transform_cursor(&self) -> &'static str {
        let Some(t) = self.transform.as_ref() else { return "none" };
        let hit = t.drag.map_or(t.hover, |d| d.hit);
        let h = match hit {
            Hit::Handle(h) => h,
            Hit::Apply | Hit::Cancel => return "pointer",
            Hit::Rotate => return if t.drag.is_some() { "grabbing" } else { "crosshair" },
            Hit::Body => return if t.drag.is_some() { "grabbing" } else { "move" },
        };
        let (v, xf) = (self.view, t.xf);
        let c = v.to_screen((xf.l + xf.r) as f64 * 0.5, (xf.t + xf.b) as f64 * 0.5);
        let p = xf.handle_point(h);
        let p = v.to_screen(p.0, p.1);
        let deg = (p.1 - c.1).atan2(p.0 - c.0).to_degrees().rem_euclid(180.0);
        if deg < 22.5 || deg >= 157.5 {
            "ew-resize"
        } else if deg < 67.5 {
            "nwse-resize"
        } else if deg < 112.5 {
            "ns-resize"
        } else {
            "nesw-resize"
        }
    }

    /// Left button / pen tip went down while transforming: grab a handle, or the picture.
    pub(super) fn begin_xform_drag(&mut self, x: f64, y: f64) {
        let hit = self.hit_test(x, y);
        if matches!(hit, Hit::Apply | Hit::Cancel) {
            self.xform_action = Some(hit); // carried out by the widget, which can reach the document
            return;
        }
        let start = self.view.to_canvas(x, y);
        let Some(t) = self.transform.as_mut() else { return };
        t.drag = Some(Drag { hit, start, xf0: t.xf });
        self.mode = Mode::Xform;
        self.button = 1;
    }

    /// The pointer is at screen (x, y) with a drag going: move or scale from where it began.
    /// Shift (held right now, not when the drag began) lets a scale ignore the proportions.
    pub(super) fn xform_drag(&mut self, x: f64, y: f64) {
        let (cx, cy) = self.view.to_canvas(x, y);
        let free = self.shift;
        let Some(t) = self.transform.as_mut() else { return };
        let Some(d) = t.drag else { return };
        let (dx, dy) = (cx - d.start.0, cy - d.start.1);
        t.xf = match d.hit {
            Hit::Handle(h) => {
                let (lx, ly) = d.xf0.vector_to_local((dx, dy));
                d.xf0.scaled(h, lx, ly, free)
            }
            Hit::Rotate => {
                let (ox, oy) = d.xf0.center();
                let a0 = (d.start.1 - oy).atan2(d.start.0 - ox);
                let a1 = (cy - oy).atan2(cx - ox);
                let mut delta = a1 - a0;
                while delta > std::f64::consts::PI { delta -= std::f64::consts::TAU; }
                while delta < -std::f64::consts::PI { delta += std::f64::consts::TAU; }
                if free {
                    let target = ((d.xf0.angle_degrees() + delta.to_degrees()) / 15.0).round() * 15.0;
                    delta = (target - d.xf0.angle_degrees()).to_radians();
                }
                d.xf0.rotated_by(delta)
            }
            _ => d.xf0.moved(dx.round() as i32, dy.round() as i32),
        };
    }

    /// The selection's overlay while transforming: the same glint, but warm, following the
    /// picture as it moves and scales. (No selection, no overlay.)
    pub(super) fn draw_transform_glint(&self, snap: &gtk::Snapshot) {
        let Some(t) = self.transform.as_ref() else {
            *self.xform_glint.borrow_mut() = None;
            return;
        };
        if self.xform_glint_on_gpu {
            *self.xform_glint.borrow_mut() = None;
            return;
        }
        let Some(shapes) = t.src.shapes.as_ref() else { return };
        let (xf, from) = (t.xf, t.src.bounds);
        let key = (xf, shapes.as_ptr() as usize, shapes.len());
        let mut slot = self.xform_glint.borrow_mut();
        if slot.as_ref().is_none_or(|(k, _)| *k != key) {
            let contour = gsk::PathBuilder::new();
            let mut fills = Vec::new();
            let mut b = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            // Even Select All is represented by a four-corner polygon while transforming. Keeping it
            // as a polygon here means the warm glint follows rotation instead of filling its AABB.
            for poly in shapes {
                let mut pts = poly.iter().map(|&p| xf.map_point(from, p));
                let Some(first) = pts.next() else { continue };
                let (fill, ring) = (gsk::PathBuilder::new(), &contour);
                fill.move_to(first.0, first.1);
                ring.move_to(first.0, first.1);
                b = (b.0.min(first.0), b.1.min(first.1), b.2.max(first.0), b.3.max(first.1));
                for (x, y) in pts {
                    fill.line_to(x, y);
                    ring.line_to(x, y);
                    b = (b.0.min(x), b.1.min(y), b.2.max(x), b.3.max(y));
                }
                fill.close();
                ring.close();
                fills.push(fill.to_path());
            }
            *slot = Some((key, SelCache::new(0, contour.to_path(), fills, false, b)));
        }
        let Some((_, cache)) = slot.as_ref() else { return };
        self.draw_glint(snap, cache, 10.0, (&TRANSFORM_BASE, &TRANSFORM_LAYERS));
    }

    /// The picked-up pixels over the canvas, where the transform has put them. The part that
    /// hangs over the canvas edge is dimmed: applying cuts it off.
    pub(super) fn draw_floating(&self, snap: &gtk::Snapshot) {
        let Some(t) = self.transform.as_ref() else { return };
        let (xf, v) = (t.xf, self.view);
        // The tiles' rule (hard pixels up close, linear reconstruction when shrunk), judged by the size the
        // picture's own pixels really have on screen: the view's zoom times how much the box
        // stretches the picture. (Zoom alone got it backwards for a picture scaled up or down.)
        let filter = self.floating_filter(t.src.size(), &xf);
        let paint = |snap: &gtk::Snapshot| {
            let (w, h) = (xf.w() as f32, xf.h() as f32);
            snap.save();
            let (cx, cy) = xf.center();
            snap.translate(&graphene::Point::new(cx as f32, cy as f32));
            snap.rotate(xf.angle_degrees() as f32);
            snap.scale(if xf.flip_x { -1.0 } else { 1.0 }, if xf.flip_y { -1.0 } else { 1.0 });
            snap.append_scaled_texture(&t.tex, filter, &graphene::Rect::new(-w * 0.5, -h * 0.5, w, h));
            snap.restore();
        };
        // The picture, cut to a canvas-space rectangle (x0, y0, x1, y1), at some opacity.
        let clipped = |snap: &gtk::Snapshot, r: (f32, f32, f32, f32), opacity: f64| {
            if r.2 <= r.0 || r.3 <= r.1 {
                return;
            }
            snap.push_clip(&graphene::Rect::new(r.0, r.1, r.2 - r.0, r.3 - r.1));
            if opacity < 1.0 {
                snap.push_opacity(opacity);
            }
            paint(snap);
            if opacity < 1.0 {
                snap.pop();
            }
            snap.pop();
        };
        let (cw, ch) = (self.doc.width() as f32, self.doc.height() as f32);
        let bounds = xf.bounds();
        let (bx0, by0, bx1, by1) = (bounds.x0 as f32, bounds.y0 as f32, bounds.x1 as f32, bounds.y1 as f32);
        enter_canvas_space(snap, &v);
        clipped(snap, (bx0.max(0.0), by0.max(0.0), bx1.min(cw), by1.min(ch)), 1.0);
        for outside in [
            (bx0, by0, bx1, by1.min(0.0)),            // above the canvas
            (bx0, by0.max(ch), bx1, by1),             // below
            (bx0, by0.max(0.0), bx1.min(0.0), by1.min(ch)), // left
            (bx0.max(cw), by0.max(0.0), bx1, by1.min(ch)),  // right
        ] {
            clipped(snap, outside, 0.4);
        }
        snap.restore();
    }

    /// The transform tool's overlay: where the picture came from, the selection's outline, the
    /// box and its handles, the fixed point of a scale, and the information panel.
    pub(super) fn draw_transform(&self, snap: &gtk::Snapshot, hud: &gtk::pango::Layout, widget: (i32, i32)) {
        let Some(t) = self.transform.as_ref() else { return };
        let (v, xf) = (self.view, t.xf);
        let from = t.src.bounds;
        let rgba = |(r, g, b): (f32, f32, f32), a: f32| gdk::RGBA::new(r, g, b, a);
        let (black, white, accent) = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), ACCENT);
        // Long outlines are drawn as thin turned rectangles, not stroked paths: GTK rasterises a
        // stroke over its whole bounding box on the CPU, and these span the screen and change on
        // every frame of a drag (that alone held a transform drag to about 100 fps).
        let screen = |(x, y): (f64, f64)| v.to_screen(x, y);
        let (fx0, fy0, fx1, fy1) = (from.x0 as f64, from.y0 as f64, from.x1 as f64, from.y1 as f64);
        let origin = [(fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1)].map(screen);

        // Where it came from: a faint dashed outline, so a move can be judged against the start.
        line_loop(snap, &origin, 1.0, None, &rgba(white, 0.55));
        line_loop(snap, &origin, 1.0, Some((4.0, 4.0)), &rgba(black, 0.55));

        // The box.
        let outline = xf.corners().map(screen);
        line_loop(snap, &outline, 3.0, None, &rgba(black, 0.7));
        line_loop(snap, &outline, 1.0, None, &rgba(white, 1.0));

        // The fixed point of a scale in progress.
        if let Some(Drag { hit: Hit::Handle(h), xf0, .. }) = t.drag {
            let a = xf0.anchor_point(h);
            let (sx, sy) = v.to_screen(a.0, a.1);
            let (sx, sy) = (sx.round() as f32, sy.round() as f32);
            for (c, grow) in [(rgba(black, 0.9), 1.0_f32), (rgba(white, 1.0), 0.0)] {
                snap.append_color(&c, &graphene::Rect::new(sx - 6.0 - grow, sy - 0.5 - grow, 12.0 + 2.0 * grow, 1.0 + 2.0 * grow));
                snap.append_color(&c, &graphene::Rect::new(sx - 0.5 - grow, sy - 6.0 - grow, 1.0 + 2.0 * grow, 12.0 + 2.0 * grow));
            }
        }

        // The handles; the one under the pointer (or being dragged) is lit.
        let (across, down) = self.edge_lengths(&xf);
        let lit = match t.drag.map_or(t.hover, |d| d.hit) {
            Hit::Handle(h) => Some(h),
            _ => None,
        };
        let half = HANDLE_SIZE * 0.5;
        for h in Handle::ALL {
            if !handle_shown(h, across, down) {
                continue;
            }
            let p = xf.handle_point(h);
            let (sx, sy) = v.to_screen(p.0, p.1);
            let (sx, sy) = (sx.round() as f32, sy.round() as f32);
            let r = half + 1.5;
            rounded(snap, graphene::Rect::new(sx - r, sy - r, 2.0 * r, 2.0 * r), r, &rgba(black, 0.55));
            let fill = if Some(h) == lit { rgba(accent, 1.0) } else { rgba(white, 1.0) };
            rounded(snap, graphene::Rect::new(sx - half, sy - half, HANDLE_SIZE, HANDLE_SIZE), half, &fill);
        }

        // A separate stem-and-arrow handle above the top edge rotates the whole transform.
        let top = xf.handle_point(Handle { hx: 0, hy: -1 });
        let rotate = xf.rotation_handle_point(26.0 / v.zoom);
        let (tx, ty) = v.to_screen(top.0, top.1);
        // GTK's graphene/GSK drawing APIs use f32 coordinates; convert the
        // view's f64 screen coordinates once before using them below.
        let (rx, ry) = v.to_screen(rotate.0, rotate.1);
        let (rx, ry) = (rx as f32, ry as f32);
        let stem = gsk::PathBuilder::new();
        stem.move_to(tx as f32, ty as f32);
        stem.line_to(rx, ry);
        snap.append_stroke(&stem.to_path(), &gsk::Stroke::new(1.8), &rgba(white, 0.95));
        let rotate_lit = t.drag.map_or(t.hover == Hit::Rotate, |d| d.hit == Hit::Rotate);
        let rr = 7.0_f32;
        rounded(snap, graphene::Rect::new(rx - rr - 1.5, ry - rr - 1.5, 2.0 * (rr + 1.5), 2.0 * (rr + 1.5)), rr + 1.5, &rgba(black, 0.65));
        rounded(snap, graphene::Rect::new(rx - rr, ry - rr, 2.0 * rr, 2.0 * rr), rr, &rgba(if rotate_lit { accent } else { white }, 1.0));
        let glyph = gsk::PathBuilder::new();
        glyph.move_to(rx - 3.2, ry - 1.5);
        glyph.line_to(rx - 2.0, ry - 4.0);
        glyph.line_to(rx + 1.0, ry - 4.3);
        glyph.move_to(rx + 3.2, ry + 1.5);
        glyph.line_to(rx + 2.0, ry + 4.0);
        glyph.line_to(rx - 1.0, ry + 4.3);
        let glyph_stroke = gsk::Stroke::new(1.6);
        glyph_stroke.set_line_cap(gsk::LineCap::Round);
        glyph_stroke.set_line_join(gsk::LineJoin::Round);
        snap.append_stroke(&glyph.to_path(), &glyph_stroke, &rgba(black, 0.9));

        // The round buttons next to the box.
        if let Some(pos) = self.xform_buttons() {
            let (x0, y0) = pos[0];
            let pill = graphene::Rect::new(x0 - BTN_PAD, y0 - BTN_PAD, 2.0 * BTN + BTN_GAP + 2.0 * BTN_PAD, BTN + 2.0 * BTN_PAD);
            card(snap, pill, pill.height() * 0.5);
            let hovered = t.drag.is_none().then_some(t.hover);
            for (i, (bx, by)) in pos.into_iter().enumerate() {
                let apply = i == 1;
                let lit = hovered == Some(if apply { Hit::Apply } else { Hit::Cancel });
                let fill = match (apply, lit) {
                    (true, false) => rgba(accent, 1.0),
                    (true, true) => rgba((0.4, 0.68, 1.0), 1.0),
                    (false, false) => rgba(white, 0.10),
                    (false, true) => rgba(white, 0.24),
                };
                rounded(snap, graphene::Rect::new(bx, by, BTN, BTN), BTN * 0.5, &fill);
                // The glyph, drawn as lines so it does not depend on a font.
                let (cx, cy) = (bx + BTN * 0.5, by + BTN * 0.5);
                let b = gsk::PathBuilder::new();
                if apply {
                    b.move_to(cx - 6.5, cy + 0.5);
                    b.line_to(cx - 2.0, cy + 5.0);
                    b.line_to(cx + 6.5, cy - 5.0);
                } else {
                    b.move_to(cx - 5.0, cy - 5.0);
                    b.line_to(cx + 5.0, cy + 5.0);
                    b.move_to(cx + 5.0, cy - 5.0);
                    b.line_to(cx - 5.0, cy + 5.0);
                }
                let stroke = gsk::Stroke::new(2.4);
                stroke.set_line_cap(gsk::LineCap::Round);
                stroke.set_line_join(gsk::LineJoin::Round);
                snap.append_stroke(&b.to_path(), &stroke, &rgba(white, 1.0));
            }
        }

        // The information panel, bottom left.
        hud.set_width(((widget.0 - 48).max(240) * gtk::pango::SCALE).min(420 * gtk::pango::SCALE));
        hud.set_wrap(gtk::pango::WrapMode::WordChar);
        hud.set_markup(&t.hud(self.shift));
        let (tw, th) = hud.pixel_size();
        let (tw, th, pad) = (tw as f32, th as f32, 14.0_f32);
        // It comes in the way the short messages do: a quick ease-in fade while rising a few pixels.
        let appear = smoothstep((glib::monotonic_time() - t.born) as f32 / NOTICE_IN_US as f32);
        let r = graphene::Rect::new(16.0, (widget.1 as f32 - th - 2.0 * pad - 16.0).max(4.0) + (1.0 - appear) * 8.0, tw + 2.0 * pad, th + 2.0 * pad);
        snap.push_opacity(appear as f64);
        card(snap, r, 12.0);
        snap.save();
        snap.translate(&graphene::Point::new(r.x() + pad, r.y() + pad));
        snap.append_layout(hud, &rgba(white, 1.0));
        snap.restore();
        snap.pop();
    }

    /// Where the cancel and apply buttons go (top-left of each, screen pixels): centred under
    /// the box, or above it, or beside it, or in it: the first spot that fits the window and keeps
    /// clear of the rotate handle and its stem (they used to overlap, so the press went to the
    /// button instead of the rotation).
    pub(super) fn xform_buttons(&self) -> Option<[(f32, f32); 2]> {
        let t = self.transform.as_ref()?;
        let (v, xf) = (self.view, t.xf);
        let pts = xf.corners().map(|(x, y)| v.to_screen(x, y));
        let min = |f: fn(&(f64, f64)) -> f64| pts.iter().map(f).fold(f64::MAX, f64::min) as f32;
        let max = |f: fn(&(f64, f64)) -> f64| pts.iter().map(f).fold(f64::MIN, f64::max) as f32;
        let (x0, x1, y0, y1) = (min(|p| p.0), max(|p| p.0), min(|p| p.1), max(|p| p.1));
        let (w, h) = (self.last_size.0 as f32, self.last_size.1 as f32);
        let total = 2.0 * BTN + BTN_GAP;
        let (pill_w, pill_h) = (total + 2.0 * BTN_PAD, BTN + 2.0 * BTN_PAD);
        let (lo_x, hi_x) = (BTN_PAD + 4.0, (w - total - BTN_PAD - 4.0).max(BTN_PAD + 4.0));
        let mid_x = ((x0 + x1) * 0.5 - total * 0.5).clamp(lo_x, hi_x);
        let reach = 24.0 + BTN_PAD; // clear of the box's own handles
        // The rotate handle sits ROTATE_GAP above the top edge (in the box's own axes), so a row
        // above the box has to clear it too.
        let rotate_gap = 26.0 + HANDLE_GRAB as f32 + BTN_PAD;
        let below = y1 + reach;
        let above = y0 - rotate_gap - BTN;
        let inside = ((y0 + y1) * 0.5 - BTN * 0.5).clamp(44.0, (h - BTN - BTN_PAD - 4.0).max(44.0));

        // The rotate handle's grab circle and its stem, in screen pixels.
        let top = xf.handle_point(Handle { hx: 0, hy: -1 });
        let rot = xf.rotation_handle_point(26.0 / v.zoom);
        let (top, rot) = (v.to_screen(top.0, top.1), v.to_screen(rot.0, rot.1));
        // How far a point is from a rectangle (0 inside it).
        let dist_to = |rx: f32, ry: f32, px: f64, py: f64| -> f64 {
            let dx = (rx as f64 - px).max(0.0).max(px - (rx + pill_w) as f64);
            let dy = (ry as f64 - py).max(0.0).max(py - (ry + pill_h) as f64);
            (dx * dx + dy * dy).sqrt()
        };
        let clear = |x: f32, y: f32| -> bool {
            let (rx, ry) = (x - BTN_PAD, y - BTN_PAD);
            if dist_to(rx, ry, rot.0, rot.1) < HANDLE_GRAB + 4.0 {
                return false;
            }
            (0..=6).all(|i| {
                let f = i as f64 / 6.0;
                dist_to(rx, ry, top.0 + (rot.0 - top.0) * f, top.1 + (rot.1 - top.1) * f) > 6.0
            })
        };
        let fits_y = |y: f32| y >= 44.0 && y + BTN + BTN_PAD <= h;
        let shift = total + 2.0 * BTN_PAD + 8.0;
        let mut spots: Vec<(f32, f32)> = vec![(mid_x, below), (mid_x, above)];
        for dx in [-shift, shift] {
            spots.push(((mid_x + dx).clamp(lo_x, hi_x), below));
            spots.push(((mid_x + dx).clamp(lo_x, hi_x), above));
        }
        spots.push((mid_x, inside));
        for dx in [-shift, shift] {
            spots.push(((mid_x + dx).clamp(lo_x, hi_x), inside));
        }
        let (x, y) = spots
            .iter()
            .copied()
            .find(|&(x, y)| fits_y(y) && clear(x, y))
            // Nothing fits (a tiny window): fall back to the old order, wherever it lands.
            .unwrap_or(if fits_y(below) { (mid_x, below) } else if fits_y(above) { (mid_x, above) } else { (mid_x, inside) });
        Some([(x, y), (x + BTN + BTN_GAP, y)])
    }

    /// The floating transform uses linear reconstruction when reduced; the regular canvas uses
    /// the GPU Lanczos3 mip path above.
    /// `own` is the picture's real size (its texture may be a reduced preview of it).
    pub(super) fn floating_filter(&self, own: (i32, i32), xf: &Xf) -> gsk::ScalingFilter {
        let stretch = |shown: i32, own: i32| shown.abs().max(1) as f64 / own.max(1) as f64;
        let (sx, sy) = (stretch(xf.w(), own.0), stretch(xf.h(), own.1));
        match self.filter {
            FilterMode::Smooth if self.view.zoom * sx.min(sy) < 1.0 => gsk::ScalingFilter::Linear,
            _ => gsk::ScalingFilter::Nearest,
        }
    }
}

impl InkCanvas {
    /// Ctrl+C (or Ctrl+X with `cut`): keep the selection, or with none everything drawn.
    /// A cut also takes it off the canvas (one undo step).
    pub fn copy_selection(&self, cut: bool) {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            if st.transform.is_some() {
                st.say("Apply or cancel the transform first: Enter or Esc");
                return;
            }
            if cut && st.doc.active_hidden() {
                st.say(HIDDEN_LAYER);
                drop(st);
                self.queue_draw();
                return;
            }
            match st.doc.lift() {
                Ok(lifted) => {
                    let (w, h) = lifted.size();
                    st.clip = Some(lifted.to_clip());
                    let verb = if cut { "Cut" } else { "Copied" };
                    st.say(&format!("{verb} {w} × {h} px  ·  Ctrl+V pastes it"));
                    if cut {
                        st.doc.end_stroke() // the lift is the cut: one history step
                    } else {
                        st.doc.abort_stroke(); // a copy leaves the drawing as it was
                        false
                    }
                }
                Err(LiftError::Empty) => {
                    st.say("Nothing to copy: nothing is drawn or selected");
                    false
                }
                Err(LiftError::TooLarge) => {
                    st.say("Too large to copy: not enough free memory");
                    false
                }
            }
        };
        self.queue_draw();
        if changed {
            self.notify_changed();
        }
    }

    /// Ctrl+V: the clipboard's picture appears where it was copied from, as a transform, to be
    /// moved and scaled, then applied (Enter) or dropped (Esc).
    pub fn paste(&self) {
        if self.is_transforming() {
            self.commit_transform(); // finish the one in hand first
        }
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            if st.doc.active_hidden() {
                st.say(HIDDEN_LAYER);
                drop(st);
                self.queue_draw();
                return;
            }
            let Some(clip) = st.clip.clone() else {
                st.say("Nothing to paste yet: copy (Ctrl+C) or cut (Ctrl+X) something first");
                drop(st);
                self.queue_draw();
                return;
            };
            st.doc.ensure_layer();
            st.sel_cache = None;
            let lifted = st.doc.paste(&clip, clip.x, clip.y); // right where it was copied from
            st.picking = false;
            st.notice = None;
            st.transform = Some(Transform::new(lifted));
            st.update_hover();
        }
        self.after_transform(false);
    }

    /// Ctrl+T: pick up the selection, or with none everything drawn, and start transforming it.
    pub fn begin_transform(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                return;
            }
            st.begin_transform();
        }
        self.after_transform(false);
    }

    /// Enter: apply it (resample into the canvas; one undo step). False if the tool was not
    /// running, so the key is not ours.
    pub fn commit_transform(&self) -> bool {
        let changed = {
            let mut st = self.imp().state.borrow_mut();
            if st.transform.is_none() {
                return false;
            }
            if st.mode == Mode::Xform {
                let b = st.button;
                st.release(b); // finish the drag first
            }
            let Some(t) = st.transform.take() else { return false };
            st.sel_cache = None;
            let ids: Vec<u64> = t.others.iter().map(|(id, _)| *id).collect();
            if t.is_noop() {
                st.doc.end_lift_picked(None, &ids, t.restore); // nothing moved: nothing to apply, no history step
                false
            } else {
                let Transform { src, others, restore, xf, .. } = t;
                st.doc.end_lift_picked(Some((src, others, xf)), &ids, restore)
            }
        };
        self.after_transform(changed);
        true
    }

    /// Escape: throw the transform away; the drawing is exactly as it was before Ctrl+T.
    pub fn cancel_transform(&self) -> bool {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.transform.is_none() {
                return false;
            }
            if st.mode == Mode::Xform {
                st.mode = Mode::Idle;
            }
            st.sel_cache = None;
            if let Some(t) = st.transform.take() {
                let ids: Vec<u64> = t.others.iter().map(|(id, _)| *id).collect();
                st.doc.end_lift_picked(None, &ids, t.restore);
            }
        }
        self.after_transform(false);
        true
    }

    pub fn is_transforming(&self) -> bool {
        self.imp().state.borrow().transform.is_some()
    }

    /// Undo / redo while transforming walk the saved positions. True if the tool is running
    /// (then the document's own history is not touched).
    pub(super) fn step_transform(&self, forward: bool) -> bool {
        {
            let mut guard = self.imp().state.borrow_mut();
            let st: &mut State = &mut guard;
            let Some(t) = st.transform.as_mut() else { return false };
            if st.mode == Mode::Xform {
                return true; // mid-drag: the let-go makes the step
            }
            let moved = if forward { t.redo() } else { t.undo() };
            let at_start = !forward && !t.can_undo(); // announced on arrival, as for the document
            if !moved && forward {
                st.say("Nothing more to redo in this transform");
            } else if at_start {
                st.say("Nothing more to undo in this transform (Esc cancels it)");
            }
        }
        self.queue_draw();
        true
    }

    /// The title, dock and cursor follow the tool coming and going.
    pub(super) fn after_transform(&self, _changed: bool) {
        self.refresh_cursor();
        self.queue_draw();
        self.notify_changed(); // dirty mark and the tool's name in the title
        self.notify_tool_changed();
    }
}
