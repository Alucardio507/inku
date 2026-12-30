//! The canvas frame (hold F): drag the canvas edges to crop or extend it, snapping to
//! common ratios.

use super::*;

/// A canvas resize in progress (N held, an edge or corner dragged). Nothing changes until it is
/// let go; then every layer is cut or extended to `rect` as one undo step.
#[derive(Clone, Copy)]
pub(super) struct Frame {
    /// The edges that move: -1 the left / top one, 1 the right / bottom one, 0 neither.
    pub(super) hx: i32,
    pub(super) hy: i32,
    /// Those of them that still follow the pointer: 0 for one pulled past the largest canvas.
    pub(super) free: (i32, i32),
    /// The canvas point grabbed.
    pub(super) grab: (f64, f64),
    /// The canvas as it will be (x0, y0, x1, y1), in the current canvas's coordinates.
    pub(super) rect: (i32, i32, i32, i32),
    /// The ratio it snapped to ("original": the canvas's own), if it did.
    pub(super) snapped: Option<&'static str>,
    /// When the drag began (`glib::monotonic_time`): the popup fades in from here.
    pub(super) born: i64,
}

/// Screen pixels from a canvas edge that still grab it while N is held.
pub(super) const FRAME_GRAB: f64 = 12.0;

/// Screen pixels within which a dragged size snaps to a ratio, or an edge back to where it was.
pub(super) const FRAME_SNAP: f64 = 10.0;

/// The ratios a canvas resize snaps to (besides the canvas's own).
pub(super) const FRAME_RATIOS: [(&str, f64); 15] = [
    ("1:1", 1.0),
    ("4:3", 4.0 / 3.0),
    ("3:4", 3.0 / 4.0),
    ("3:2", 3.0 / 2.0),
    ("2:3", 2.0 / 3.0),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
    ("16:10", 16.0 / 10.0),
    ("10:16", 10.0 / 16.0),
    ("5:4", 5.0 / 4.0),
    ("4:5", 4.0 / 5.0),
    ("2:1", 2.0),
    ("1:2", 0.5),
    ("21:9", 21.0 / 9.0),
    ("9:21", 9.0 / 21.0),
];

/// Snap a dragged canvas rect (only the moving edges, `hx` / `hy` as in `Frame`): an edge near
/// where it was goes back there, and a size near a common ratio, or the canvas's own (`old`),
/// takes it exactly. `tol` is in canvas pixels. Returns the rect and the ratio it took.
pub(super) fn snap_frame(rect: (i32, i32, i32, i32), hx: i32, hy: i32, old: (i32, i32), tol: f64) -> ((i32, i32, i32, i32), Option<&'static str>) {
    let (mut x0, mut y0, mut x1, mut y1) = rect;
    let (ow, oh) = old;
    let near = |a: i32, b: i32| ((a - b) as f64).abs() <= tol;
    match hx {
        -1 if near(x0, 0) => x0 = 0,
        1 if near(x1, ow) => x1 = ow,
        _ => {}
    }
    match hy {
        -1 if near(y0, 0) => y0 = 0,
        1 if near(y1, oh) => y1 = oh,
        _ => {}
    }
    let (w, h) = ((x1 - x0) as f64, (y1 - y0) as f64);
    let own = ("original", ow as f64 / oh.max(1) as f64);
    // (distance, ratio, width, height); the canvas's own ratio comes first and wins a tie.
    let mut best: Option<(f64, &'static str, i32, i32)> = None;
    for &(name, r) in std::iter::once(&own).chain(FRAME_RATIOS.iter()) {
        let mut consider = |nw: f64, nh: f64| {
            let (nw, nh) = (nw.round().max(1.0), nh.round().max(1.0));
            let d = (nw - w).abs() + (nh - h).abs();
            if d <= tol && best.is_none_or(|b| d < b.0 - 1e-9) {
                best = Some((d, name, nw as i32, nh as i32));
            }
        };
        if hx != 0 {
            consider(h * r, h); // the width moves to fit the height
        }
        if hy != 0 {
            consider(w, w / r); // the height moves to fit the width
        }
    }
    let Some((_, name, nw, nh)) = best else { return ((x0, y0, x1, y1), None) };
    match hx {
        -1 => x0 = x1 - nw,
        1 => x1 = x0 + nw,
        _ => {}
    }
    match hy {
        -1 => y0 = y1 - nh,
        1 => y1 = y0 + nh,
        _ => {}
    }
    ((x0, y0, x1, y1), Some(name))
}

/// Keep the moving edges of `rect` so the canvas is 1 to `io::MAX_DIM` pixels each way.
pub(super) fn clamp_frame(rect: (i32, i32, i32, i32), hx: i32, hy: i32) -> (i32, i32, i32, i32) {
    let max = inku_file::MAX_DIM as i32;
    let (mut x0, mut y0, mut x1, mut y1) = rect;
    match hx {
        -1 => x0 = x0.clamp(x1 - max, x1 - 1),
        1 => x1 = x1.clamp(x0 + 1, x0 + max),
        _ => {}
    }
    match hy {
        -1 => y0 = y0.clamp(y1 - max, y1 - 1),
        1 => y1 = y1.clamp(y0 + 1, y0 + max),
        _ => {}
    }
    (x0, y0, x1, y1)
}

/// Which of the moving edges can follow the pointer to `rect`: 0 for one that would make the canvas
/// larger than `MAX_DIM`.
pub(super) fn free_edges(rect: (i32, i32, i32, i32), hx: i32, hy: i32) -> (i32, i32) {
    let max = inku_file::MAX_DIM as i32;
    (if rect.2 - rect.0 > max { 0 } else { hx }, if rect.3 - rect.1 > max { 0 } else { hy })
}

/// `a` with `b` taken out, as up to four rectangles (x0, y0, x1, y1).
pub(super) fn rect_minus(a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)) -> Vec<(f64, f64, f64, f64)> {
    let mut out = Vec::new();
    let mut push = |r: (f64, f64, f64, f64)| {
        if r.2 > r.0 && r.3 > r.1 {
            out.push(r);
        }
    };
    let (iy0, iy1) = (a.1.max(b.1), a.3.min(b.3));
    push((a.0, a.1, a.2, b.1.min(a.3))); // above
    push((a.0, b.3.max(a.1), a.2, a.3)); // below
    if iy1 > iy0 {
        push((a.0, iy0, b.0.min(a.2), iy1)); // left
        push((b.2.max(a.0), iy0, a.2, iy1)); // right
    }
    out
}

/// A size's ratio in words: "16:9" when it reduces to small numbers, else "1.78:1".
pub(super) fn ratio_words(w: i32, h: i32) -> String {
    fn gcd(a: i32, b: i32) -> i32 {
        if b == 0 { a.max(1) } else { gcd(b, a % b) }
    }
    let g = gcd(w, h);
    if w / g <= 32 && h / g <= 32 {
        format!("{}:{}", w / g, h / g)
    } else {
        format!("{:.2}:1", w as f64 / h.max(1) as f64)
    }
}

/// The system cursor for dragging something along screen direction (dx, dy).
pub(super) fn arrow_cursor(dx: f64, dy: f64) -> &'static str {
    let deg = dy.atan2(dx).to_degrees().rem_euclid(180.0);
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

impl State {
    /// The canvas edges near screen point (x, y), as `Frame::hx`, `hy`; None if neither.
    pub(super) fn frame_hit(&self, x: f64, y: f64) -> Option<(i32, i32)> {
        let (cx, cy) = self.view.to_canvas(x, y);
        let (w, h) = (self.doc.width() as f64, self.doc.height() as f64);
        let tol = FRAME_GRAB / self.view.zoom.max(1e-6);
        if cx < -tol || cy < -tol || cx > w + tol || cy > h + tol {
            return None;
        }
        let pick = |c: f64, size: f64| {
            let (a, b) = (c.abs(), (c - size).abs());
            if a <= tol && a <= b {
                -1
            } else if b <= tol {
                1
            } else {
                0
            }
        };
        let (hx, hy) = (pick(cx, w), pick(cy, h));
        (hx != 0 || hy != 0).then_some((hx, hy))
    }

    /// The arrows for dragging edges (hx, hy), the way they move on screen (a rolled or mirrored
    /// view gets the right ones); with neither edge free to move, the sign for "not possible".
    pub(super) fn frame_cursor(&self, (hx, hy): (i32, i32)) -> &'static str {
        if (hx, hy) == (0, 0) {
            return "not-allowed";
        }
        let (w, h) = (self.doc.width() as f64, self.doc.height() as f64);
        let (dx, dy) = self.view.lin(hx as f64 * w.max(1.0), hy as f64 * h.max(1.0));
        arrow_cursor(dx, dy)
    }

    /// The pointer moved while an edge is dragged: the new canvas follows it, snapping (unless
    /// Shift is held) to common ratios, the canvas's own, and the edges where they were. An edge
    /// pulled past the largest canvas stays there.
    pub(super) fn frame_drag(&mut self, x: f64, y: f64) {
        let Some(mut f) = self.frame else { return };
        let (cx, cy) = self.view.to_canvas(x, y);
        let (dx, dy) = ((cx - f.grab.0).round() as i32, (cy - f.grab.1).round() as i32);
        let (w, h) = (self.doc.width(), self.doc.height());
        let mut r = (0, 0, w, h);
        match f.hx {
            -1 => r.0 += dx,
            1 => r.2 += dx,
            _ => {}
        }
        match f.hy {
            -1 => r.1 += dy,
            1 => r.3 += dy,
            _ => {}
        }
        f.free = free_edges(r, f.hx, f.hy);
        let r = clamp_frame(r, f.hx, f.hy);
        let (r, snapped) = if self.shift { (r, None) } else { snap_frame(r, f.free.0, f.free.1, (w, h), FRAME_SNAP / self.view.zoom.max(1e-6)) };
        f.rect = clamp_frame(r, f.hx, f.hy);
        f.snapped = snapped;
        self.frame = Some(f);
    }

    /// The drag was let go: resize the canvas to it (one undo step). True if it changed.
    /// Solid edges (the paper) extend into the new room, unless Alt is held.
    pub(super) fn apply_frame(&mut self) -> bool {
        let Some(f) = self.frame.take() else { return false };
        let (x0, y0, x1, y1) = f.rect;
        if !self.doc.resize_canvas(x0, y0, x1 - x0, y1 - y0, !self.alt) {
            return false;
        }
        self.after_canvas_resize();
        self.update_hover();
        let (w, h) = (x1 - x0, y1 - y0);
        self.notice.say(&format!("Canvas {w} × {h} ({})", ratio_words(w, h)));
        true
    }

    /// After the canvas changed size (a resize, or its undo / redo): the view moves so the
    /// picture stays where it was on screen, and what belonged to the old size is dropped.
    /// Does nothing if the last step did not move the canvas.
    pub(super) fn after_canvas_resize(&mut self) {
        let Some((dx, dy)) = self.doc.take_canvas_shift() else { return };
        // An old canvas point p is p + (dx, dy) now: offset' + lin(p + d) = offset + lin(p).
        let (cw, ch) = (self.doc.width() as f64, self.doc.height() as f64);
        self.view.set_canvas(cw, ch); // (zoom limits follow the canvas size)
        let (lx, ly) = self.view.lin(dx as f64, dy as f64);
        let (ox, oy) = (self.view.ox - lx, self.view.oy - ly);
        self.view.set_offset(ox, oy);
        self.framing.fitted = false;
        self.scene.tiles.clear();
        self.pulses.clear();
        self.edges.clear();
        self.lasso.clear();
        self.frame = None;
        self.canvas_resized = true;
    }

    /// Hold N: thirds over the canvas (or over the canvas a drag is making), the edge a press
    /// would grab lit, and while dragging, the parts cut off dimmed, the new room tinted, and a
    /// card by the pointer with the size and ratio.
    pub(super) fn draw_frame(&mut self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        self.frame_view.step(glib::monotonic_time());
        let t = if self.frame.is_some() { 1.0 } else { smoothstep(self.frame_view.level) };
        if t <= 0.0 {
            return;
        }
        let rgba = |(r, g, b): (f32, f32, f32), a: f32| gdk::RGBA::new(r, g, b, a);
        let (black, white) = ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0));
        let theme = crate::theme::now();
        let v = self.view;
        let (ow, oh) = (self.doc.width(), self.doc.height());
        let rect = self.frame.map_or((0, 0, ow, oh), |f| f.rect);
        let (x0, y0, x1, y1) = (rect.0 as f64, rect.1 as f64, rect.2 as f64, rect.3 as f64);
        snap.push_opacity(t as f64);

        if self.frame.is_some() {
            // In canvas coordinates: the camera's own transform (screen = offset + R * S * canvas).
            snap.save();
            snap.translate(&graphene::Point::new(v.ox as f32, v.oy as f32));
            snap.rotate(v.angle as f32);
            snap.scale(v.sx() as f32, v.sy() as f32);
            let (old, new) = ((0.0, 0.0, ow as f64, oh as f64), (x0, y0, x1, y1));
            let fill = |r: (f64, f64, f64, f64), c: &gdk::RGBA| {
                snap.append_color(c, &graphene::Rect::new(r.0 as f32, r.1 as f32, (r.2 - r.0) as f32, (r.3 - r.1) as f32));
            };
            for r in rect_minus(old, new) {
                fill(r, &rgba(black, 0.6)); // cut off
            }
            for r in rect_minus(new, old) {
                fill(r, &rgba(theme.lit, 0.22)); // new, blank room
            }
            snap.restore();
        }

        let p = |x: f64, y: f64| v.to_screen(x, y);
        // The thirds: a dark line under a light one, so they read on any picture.
        for i in 1..=2 {
            let f = i as f64 / 3.0;
            let (gx, gy) = (x0 + (x1 - x0) * f, y0 + (y1 - y0) * f);
            for (wid, c) in [(3.0, rgba(black, 0.35)), (1.0, rgba(white, 0.85))] {
                line(snap, p(gx, y0), p(gx, y1), wid, &c);
                line(snap, p(x0, gy), p(x1, gy), wid, &c);
            }
        }
        let outline = [p(x0, y0), p(x1, y0), p(x1, y1), p(x0, y1)];
        line_loop(snap, &outline, 3.0, None, &rgba(black, 0.6));
        line_loop(snap, &outline, 1.0, None, &rgba(white, 0.95));
        // The edges a press grabs (or is dragging), lit; one that can go no further, in warning.
        if let Some((hx, hy)) = self.frame.map(|f| (f.hx, f.hy)).or(self.frame_hover) {
            let free = self.frame.map_or((hx, hy), |f| f.free);
            let lit = |h: i32, free: i32| rgba(if h == free { theme.lit } else { theme.caution }, 1.0);
            match hx {
                -1 => line(snap, outline[0], outline[3], 3.0, &lit(hx, free.0)),
                1 => line(snap, outline[1], outline[2], 3.0, &lit(hx, free.0)),
                _ => {}
            }
            match hy {
                -1 => line(snap, outline[0], outline[1], 3.0, &lit(hy, free.1)),
                1 => line(snap, outline[3], outline[2], 3.0, &lit(hy, free.1)),
                _ => {}
            }
        }

        // The card: by the pointer while dragging, else a hint at the bottom.
        let dim = crate::theme::hex(theme.dim);
        let accent = crate::theme::hex(theme.accent);
        let markup = match self.frame {
            Some(f) => {
                let (w, h) = (rect.2 - rect.0, rect.3 - rect.1);
                let ratio = match f.snapped {
                    Some("original") => format!("<span foreground=\"{accent}\">{} · original</span>", ratio_words(w, h)),
                    Some(name) => format!("<span foreground=\"{accent}\">{name}</span>"),
                    None => ratio_words(w, h),
                };
                let delta = |d: i32| if d == 0 { "±0".to_string() } else { format!("{d:+}") };
                // What the new room gets: solid edges (the paper) extend unless Alt is held.
                let room = if self.alt {
                    " · new room blank"
                } else if self.doc.resize_extends_edges(rect.0, rect.1, w, h) {
                    " · paper extends · Alt: blank"
                } else {
                    ""
                };
                let limit = match (f.hx != f.free.0, f.hy != f.free.1) {
                    (false, false) => String::new(),
                    (x, y) => {
                        let side = if x && y { "width and height" } else if x { "width" } else { "height" };
                        let caution = crate::theme::hex(theme.caution);
                        format!("\n<span foreground=\"{caution}\"><b>Largest {side}</b>: a canvas can be {} px at most</span>", inku_file::MAX_DIM)
                    }
                };
                format!(
                    "<b>{w} × {h}</b>   {ratio}{limit}\n<span size=\"small\" foreground=\"{dim}\">was {ow} × {oh} ({}, {}){room} · Shift: no snap · Esc: cancel</span>",
                    delta(w - ow),
                    delta(h - oh),
                )
            }
            None => format!(
                "<b>{ow} × {oh}</b>   {}\n<span size=\"small\" foreground=\"{dim}\">drag an edge or corner to resize the canvas</span>",
                ratio_words(ow, oh)
            ),
        };
        label.set_markup(&markup);
        let (tw, th) = label.pixel_size();
        let pad = 10.0_f32;
        let (cw, ch) = (tw as f32 + 2.0 * pad, th as f32 + 2.0 * pad);
        let (ww, wh) = (widget.0 as f32, widget.1 as f32);
        let (bx, by, appear) = match self.frame {
            Some(f) => {
                let (px, py) = (self.pointer.0 as f32, self.pointer.1 as f32);
                let mut bx = px + 18.0;
                if bx + cw > ww - 4.0 {
                    bx = px - 18.0 - cw; // (flipped to the other side near the window's edge)
                }
                let mut by = py + 18.0;
                if by + ch > wh - 4.0 {
                    by = py - 18.0 - ch;
                }
                let appear = smoothstep((glib::monotonic_time() - f.born) as f32 / NOTICE_IN_US as f32);
                (bx.clamp(4.0, (ww - cw - 4.0).max(4.0)), by.clamp(4.0, (wh - ch - 4.0).max(4.0)), appear)
            }
            None => (((ww - cw) * 0.5).max(4.0), wh - ch - 28.0 + (1.0 - t) * 8.0, 1.0),
        };
        snap.push_opacity(appear as f64);
        let r = graphene::Rect::new(bx.round(), by.round(), cw, ch);
        card(snap, r, 10.0);
        snap.save();
        snap.translate(&graphene::Point::new(r.x() + pad, r.y() + pad));
        snap.append_layout(label, &rgba(theme.text, 1.0));
        snap.restore();
        snap.pop();
        snap.pop();
    }
}

impl InkCanvas {
    /// N held (or let go): rule-of-thirds guides over the canvas, whose edges can then be
    /// dragged to resize it. A resize being dragged carries on until it is let go.
    pub fn set_frame_view(&self, held: bool) {
        {
            let mut st = self.state();
            if st.frame_view.held == held {
                return;
            }
            st.frame_view.held = held;
            st.update_hover();
        }
        self.refresh_cursor();
        self.queue_draw();
    }

    /// Esc during a canvas resize drag: the canvas stays as it was. False if none is running.
    pub fn cancel_frame(&self) -> bool {
        {
            let mut st = self.state();
            if st.mode != Mode::Frame {
                return false;
            }
            st.mode = Mode::Idle;
            st.frame = None;
            st.owner = None;
            st.update_hover();
        }
        self.refresh_cursor();
        self.queue_draw();
        true
    }
}

#[cfg(test)]
mod frame_tests {
    use super::{clamp_frame, free_edges, ratio_words, rect_minus, snap_frame};

    #[test]
    fn a_dragged_edge_snaps_to_common_ratios_and_the_canvas_own() {
        // Right edge of a 1000 x 1000 canvas dragged to 1772: 16:9 is 1778 wide.
        assert_eq!(snap_frame((0, 0, 1772, 1000), 1, 0, (1000, 1000), 10.0), ((0, 0, 1778, 1000), Some("16:9")));
        // Far from any ratio: left alone.
        assert_eq!(snap_frame((0, 0, 1700, 1000), 1, 0, (1000, 1000), 10.0), ((0, 0, 1700, 1000), None));
        // The top edge of a 1600 x 900 canvas: back to its own ratio (it wins over 16:9, the same).
        assert_eq!(snap_frame((0, 5, 1600, 900), 0, -1, (1600, 900), 10.0), ((0, 0, 1600, 900), Some("original")));
        // A corner: whichever side moves less.
        assert_eq!(snap_frame((-3, 0, 1000, 1004), -1, 1, (800, 600), 10.0).1, Some("1:1"));
    }

    #[test]
    fn an_edge_pulled_past_the_largest_canvas_is_not_free() {
        let max = inku_file::MAX_DIM as i32;
        // At the limit but not past it: nothing is refused.
        assert_eq!(free_edges((0, 0, max, 100), 1, 0), (1, 0));
        assert_eq!(free_edges((0, 0, max + 1, 100), 1, 0), (0, 0));
        // A corner still moves the way there is room, and the edge that stopped does not snap back.
        let pulled = (-5, 0, max, max - 3);
        let free = free_edges(pulled, -1, 1);
        assert_eq!(free, (0, 1));
        let held = clamp_frame(pulled, -1, 1);
        assert_eq!(snap_frame(held, free.0, free.1, (max, 100), 10.0), ((0, 0, max, max), Some("1:1")));
    }

    #[test]
    fn frames_stay_at_least_one_pixel_and_rects_subtract() {
        assert_eq!(clamp_frame((50, 0, 40, 10), -1, 0), (39, 0, 40, 10));
        assert_eq!(rect_minus((0.0, 0.0, 10.0, 10.0), (0.0, 0.0, 10.0, 10.0)), vec![]);
        let parts = rect_minus((0.0, 0.0, 10.0, 10.0), (2.0, 2.0, 8.0, 8.0));
        assert_eq!(parts.iter().map(|r| (r.2 - r.0) * (r.3 - r.1)).sum::<f64>(), 64.0);
        assert_eq!(ratio_words(1920, 1080), "16:9");
        assert_eq!(ratio_words(1921, 1080), "1.78:1");
    }
}
