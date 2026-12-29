//! The brush cursor, the tool tag beside it, and the eyedropper (its loupe and the
//! right-button hold that arms it).

use super::*;

/// How long (ms) the right button must be held before the temporary eyedropper arms. A plain
/// right-click (which opens the colour wheel on release) is well under this.
pub(super) const RIGHT_HOLD_MS: u64 = 300;

/// The eyedropper's label and ring fade in over this long (seconds) once it arms.
pub(super) const PICKER_FADE_IN: f32 = 0.14;

/// Enter canvas coordinates: until the matching `snap.restore()`, (x, y) is canvas pixel (x, y)
/// (rolled, mirrored and zoomed the way the view says).
/// The brush cursor's lines: a white line with a dark halo just outside it, so at least one of
/// the two stands out on any colour. The halo is translucent: it separates without looking heavy.
pub(super) const CURSOR_LINE: gdk::RGBA = gdk::RGBA::new(1.0, 1.0, 1.0, 0.95);

pub(super) const CURSOR_HALO: gdk::RGBA = gdk::RGBA::new(0.0, 0.0, 0.0, 0.55);


pub(super) const CURSOR_HALO_DRAWING: gdk::RGBA = gdk::RGBA::new(0.0, 0.0, 0.0, 0.8);

/// What a round cursor's outline picture was drawn for (`cursor_outline_texture`).
#[derive(Clone, Copy, PartialEq)]
pub(super) struct CursorKey {
    size: i32,
    round: u64,
    /// Zoom, roll and screen scale (bits).
    view: [u64; 3],
    flips: (bool, bool),
    /// The line's colour (bits).
    line: [u32; 3],
    /// The offset from whole device pixels, in quarters.
    quarter: (u8, u8),
}

impl CursorKey {
    /// The same brush and view, at whatever sub-pixel offset.
    fn same_brush(&self, o: &CursorKey) -> bool {
        CursorKey { quarter: o.quarter, ..*self } == *o
    }
}

/// From this zoom (screen pixels per canvas pixel) the pixel under the pointer is drawn filled
/// and outlined; below it, a dot stands in for it.
pub(super) const CURSOR_PIXEL_ZOOM: f64 = 4.0;

/// The centre marker drawn below that zoom (see `draw_cursor_dot`): its size as a share of the
/// footprint on screen, its largest size, and the size below which it is left out (logical px).
pub(super) const CURSOR_MARK_SHARE: f64 = 0.3;

pub(super) const CURSOR_MARK_MAX: f64 = 9.0;

pub(super) const CURSOR_MARK_MIN: f64 = 6.0;

/// The exact pointer mark (see `draw_pointer_mark`): the radius of its dot and of the halo
/// round it (logical px).
pub(super) const POINTER_DOT: f32 = 1.0;

pub(super) const POINTER_HALO: f32 = 2.0;

/// How the brush cursor fills the pixel under the pointer (see `cursor_fill`).
pub(super) enum CursorFill {
    Color(gdk::RGBA),
    Checker,
    Empty,
}

impl State {
    /// Colour picker: take the colour under screen point (x, y). Picking means "paint with this",
    /// so the pen comes back with the picked colour. The opacity is only shown (in the loupe),
    /// never taken: the brush's opacity changes only when the user sets it. Off the canvas it
    /// does nothing.
    pub(super) fn pick_at(&mut self, x: f64, y: f64) -> bool {
        // (The pixels it reads: a stroke's end being written goes in first. Elsewhere here the
        // cursor never waits for it, as `refresh_cursor` right after the pen lifts.)
        self.settle();
        let Some((rgb, _alpha)) = self.rgba_at(x, y) else { return false };
        self.color = rgb;
        self.picking = false;
        self.right_picking = false;
        self.tool = Tool::Pen;
        self.selecting = false;
        true
    }

    /// The canvas pixel under screen point (x, y) as a straight (not premultiplied) colour and
    /// its opacity 0..=255; None off the canvas. This is exactly what the picker would take. A
    /// fully transparent pixel has no colour of its own: it picks as opaque white, which is
    /// what it becomes when the drawing is saved.
    pub(super) fn rgba_at(&self, x: f64, y: f64) -> Option<((u8, u8, u8), u8)> {
        let (cx, cy) = self.view.to_canvas(x, y);
        let (ix, iy) = (cx.floor() as i32, cy.floor() as i32);
        if ix < 0 || iy < 0 || ix >= self.doc.width() || iy >= self.doc.height() {
            return None;
        }
        let [r, g, b, a] = self.doc.pixel_at(ix, iy).to_ne_bytes(); // premultiplied layer composite
        match a {
            0 => Some(((255, 255, 255), 255)),
            255 => Some(((r, g, b), 255)),
            _ => {
                let straight = |c: u8| ((c as u32 * 255 + a as u32 / 2) / a as u32).min(255) as u8;
                Some(((straight(r), straight(g), straight(b)), a))
            }
        }
    }

    /// While the picker is armed: a small card next to the pointer with a swatch of the colour a
    /// click would take and its hex code (just the name when off the canvas), and a ring round
    /// the exact pixel.
    pub(super) fn draw_picker_overlay(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        if !self.inside || self.space || self.mode == Mode::Pan {
            return;
        }
        let (x, y) = (self.pointer.0.round() as f32, self.pointer.1.round() as f32);
        let colour = self.rgba_at(self.pointer.0, self.pointer.1);
        let theme = crate::theme::now();
        let dim = crate::theme::hex(theme.dim);
        label.set_markup(&match colour {
            Some(((r, g, b), a)) => {
                let opacity = if a < 255 {
                    format!(" <span size=\"small\" foreground=\"{dim}\">{}%</span>", (a as f32 * 100.0 / 255.0).round() as u32)
                } else {
                    String::new()
                };
                format!("<span size=\"small\" foreground=\"{dim}\">Picker</span>\u{2028}<tt><b>#{r:02X}{g:02X}{b:02X}</b></tt>{opacity}")
            }
            None => format!("<span foreground=\"{dim}\">Picker</span>"),
        });
        // The icon stands before the first line (U+2028 above: one paragraph, only its first line indented).
        let side = if colour.is_some() { 14.0_f32 } else { icon::SIDE as f32 };
        label.set_indent((side as i32 + 5) * gtk::pango::SCALE);
        let line = label.index_to_pos(0);
        let line = (line.y() as f32 + line.height() as f32 * 0.5) / gtk::pango::SCALE as f32;
        let (tw, th) = label.pixel_size();
        // (A single line's width leaves its indent out.)
        let (tw, th) = (tw as f32 + if colour.is_none() { side + 5.0 } else { 0.0 }, th as f32);
        let (swatch, pad, gap) = (30.0_f32, 8.0_f32, 10.0_f32);
        let sw = if colour.is_some() { swatch + gap } else { 0.0 };
        let (w, h) = (pad + sw + tw + pad + 2.0, 2.0 * pad + th.max(swatch));
        // Below and to the right of the pointer; flipped to the other side near the window's edge.
        let px = if x + 18.0 + w > widget.0 as f32 { x - 18.0 - w } else { x + 18.0 };
        let py = if y + 18.0 + h > widget.1 as f32 { y - 18.0 - h } else { y + 18.0 };
        card(snap, graphene::Rect::new(px, py, w, h), 12.0);
        let mut tx = px + pad;
        if let Some(((r, g, b), a)) = colour {
            let sy = py + (h - swatch) * 0.5;
            let sq = graphene::Rect::new(tx, sy, swatch, swatch);
            let c = gdk::RGBA::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0);
            if a < 255 {
                // Translucent: show it over a little checkerboard, so the opacity can be seen.
                snap.push_rounded_clip(&gsk::RoundedRect::from_rect(sq, 8.0));
                snap.append_color(&gdk::RGBA::new(0.80, 0.80, 0.80, 1.0), &sq);
                let cell = swatch / 4.0;
                for i in 0..4 {
                    for j in 0..4 {
                        if (i + j) % 2 == 1 {
                            let r = graphene::Rect::new(tx + i as f32 * cell, sy + j as f32 * cell, cell, cell);
                            snap.append_color(&gdk::RGBA::new(0.55, 0.55, 0.55, 1.0), &r);
                        }
                    }
                }
                snap.append_color(&c, &sq);
                snap.pop();
            } else {
                rounded(snap, sq, 8.0, &c);
            }
            let edge = || gdk::RGBA::new(1.0, 1.0, 1.0, 0.35);
            snap.append_border(&gsk::RoundedRect::from_rect(sq, 8.0), &[1.0; 4], &[edge(), edge(), edge(), edge()]);
            tx += swatch + gap;
        }
        let ty = py + (h - th) * 0.5;
        icon::PICKER.draw_at(snap, (tx, ty + line - side * 0.5), side, &crate::theme::rgba(theme.dim, 1.0));
        snap.save();
        snap.translate(&graphene::Point::new(tx, ty));
        snap.append_layout(label, &crate::theme::rgba(crate::theme::now().text, 1.0));
        snap.restore();
        // A ring (dark outside, light inside) around the pixel the click would take.
        let ring = |r: f32, c: gdk::RGBA| {
            let rr = gsk::RoundedRect::from_rect(graphene::Rect::new(x - r, y - r, 2.0 * r, 2.0 * r), r);
            snap.append_border(&rr, &[1.5; 4], &[c, c, c, c]);
        };
        ring(6.0, gdk::RGBA::new(0.0, 0.0, 0.0, 0.75));
        ring(4.5, gdk::RGBA::new(1.0, 1.0, 1.0, 0.95));
    }

    /// The tool the next touch would use: the pen's eraser end if it hovers, else the selected tool.
    pub(super) fn hover_tool(&self) -> Tool {
        if let Some(r) = self.resize.as_ref() {
            return r.tool; // a resize keeps the tool it began with, whatever the pen does meanwhile
        }
        if self.hover_eraser { Tool::Eraser } else { self.tool }
    }

    /// Tool whose settings the dock currently edits: the one drawing now, otherwise the selected one.
    pub(super) fn panel_tool(&self) -> Tool {
        // (Hovering with the pen's eraser end counts: the sliders then edit the eraser.)
        if self.mode == Mode::Draw { self.cursor_tool() } else { self.hover_tool() }
    }

    /// Brush cursor: (screen x, screen y, size in canvas pixels, roundness 0..=1). None = hidden.
    pub(super) fn cursor_spec(&self) -> Option<(f64, f64, i32, f64)> {
        if !self.inside || self.space || self.picking || self.mode == Mode::Pan || self.transform.is_some() {
            return None;
        }
        if self.frame_view.held || self.mode == Mode::Frame {
            return None; // (the system cursor shows what a press would grab)
        }
        if self.effect_active() {
            return None; // (nothing can be drawn: the system cursor shows what a press would do)
        }
        let (st, pressure) = if self.mode == Mode::Draw {
            let st = self.stroke.as_ref().map_or_else(|| self.style(self.tool), |s| s.style());
            (st, Some(self.pressure))
        } else {
            (self.style(self.hover_tool()), None)
        };
        // Hovering (no pressure) shows the default size; touching follows pressure.
        let width = pressure.map_or(st.default_width, |p| {
            self.stroke.as_ref().and_then(Stroke::width_now).unwrap_or_else(|| st.width(&inku_brush::dynamics::Sample::at(p)))
        });
        let (x, y) = self.resize.map_or(self.pointer, |r| r.anchor); // locked while resizing
        Some((x, y, brush_px(width), st.roundness))
    }

    /// The tool the cursor is showing: the one drawing right now, else the one a touch would use.
    pub(super) fn cursor_tool(&self) -> Tool {
        if self.mode == Mode::Draw
            && let Some(s) = self.stroke.as_ref() {
                // Only the eraser writes the blank pixel.
                return if s.style().blend {
                    Tool::Blend
                } else if s.style().pixel == 0 {
                    Tool::Eraser
                } else {
                    Tool::Pen
                };
            }
        self.hover_tool()
    }

    /// True while a stroke is down (the cursor shows it: see `cursor_lines`).
    pub(super) fn drawing(&self) -> bool {
        self.mode == Mode::Draw && self.stroke.is_some()
    }

    /// The brush cursor's (line, halo) colours: white over a dark halo, the accent while drawing.
    pub(super) fn cursor_lines(&self) -> (gdk::RGBA, gdk::RGBA) {
        if self.drawing() { (crate::theme::rgba(crate::theme::now().lit, 1.0), CURSOR_HALO_DRAWING) } else { (CURSOR_LINE, CURSOR_HALO) }
    }

    /// A small card with the tool's icon and name next to the brush cursor (like the colour picker's),
    /// beside the footprint and flipped to the other side near the window's edge.
    pub(super) fn draw_tool_tag(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32), cur: (f64, f64, i32, f64), (shape, text): (icon::Shape, &str)) {
        label.set_text(text);
        label.set_attributes(None);
        let (tw, th) = label.pixel_size();
        let (pad, side, gap) = (8.0_f32, icon::SIDE as f32, 6.0_f32);
        let (w, h) = (side + gap + tw as f32 + 2.0 * pad, th as f32 + 2.0 * pad);
        let (x, y) = (self.pointer.0.round() as f32, self.pointer.1.round() as f32);
        // Clear of the footprint, but never far away when the brush is huge.
        let reach = (cur.2 as f64 * self.view.zoom * 0.5).min(120.0) as f32 + 12.0;
        let px = if x + reach + w > widget.0 as f32 { x - reach - w } else { x + reach };
        let py = if y + reach + h > widget.1 as f32 { y - reach - h } else { y + reach };
        let (px, py) = (px.max(4.0), py.max(4.0));
        card(snap, graphene::Rect::new(px, py, w, h), 10.0);
        let text = crate::theme::rgba(crate::theme::now().text, 1.0);
        shape.draw_at(snap, (px + pad, py + (h - side) * 0.5), side, &text);
        snap.save();
        snap.translate(&graphene::Point::new(px + pad + side + gap, py + pad));
        snap.append_layout(label, &text);
        snap.restore();
    }

    /// The cursor is the exact footprint of the next stamp, outlined just outside it, plus the
    /// pixel under the pointer. Every line is a white line with a black line just outside it:
    /// on any colour at least one of the two stands out. (An inverting "difference" cursor
    /// disappears on mid-grey: the inverse of 50% grey is 50% grey.) Lines are one device
    /// pixel wide or a little more, on whole device pixels, so they stay crisp at any screen scale.
    /// Over it all, a small dot where the pointer really is (`draw_pointer_mark`): the footprint
    /// says where the pixels will land, the dot where the pen is.
    pub(super) fn draw_cursor(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        self.draw_cursor_shape(snap, cur);
        self.draw_pointer_mark(snap, (cur.0, cur.1));
    }

    /// The exact pointer position (screen space, unsnapped): a tiny dot in the cursor's line
    /// colour over a halo, so it reads on any colour and inside a filled pixel. Two rounded
    /// clips over colour nodes, drawn by GSK on the GPU.
    pub(super) fn draw_pointer_mark(&self, snap: &gtk::Snapshot, (x, y): (f64, f64)) {
        let (line, halo) = self.cursor_lines();
        for (c, r) in [(halo, POINTER_HALO), (line, POINTER_DOT)] {
            let rect = graphene::Rect::new(x as f32 - r, y as f32 - r, 2.0 * r, 2.0 * r);
            snap.push_rounded_clip(&gsk::RoundedRect::from_rect(rect, r));
            snap.append_color(&c, &rect);
            snap.pop();
        }
    }

    fn draw_cursor_shape(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        let v = self.view;
        if cur.3 > 0.0 {
            self.draw_cursor_round(snap, cur); // a round brush: its footprint is round too
            return;
        }
        if !v.is_axis_aligned() {
            self.draw_cursor_rolled(snap, cur);
            return;
        }
        let (x, y, size, _) = cur;
        let (cx, cy) = v.to_canvas(x, y);
        let s = size as f64;
        let (rx, ry) = ((cx - s * 0.5).round(), (cy - s * 0.5).round());
        let footprint = v.screen_rect(rx, ry, rx + s, ry + s);
        let (px, py) = (cx.floor(), cy.floor());
        let pixel = v.screen_rect(px, py, px + 1.0, py + 1.0);

        let t = (v.dpi.round().max(1.0) / v.dpi) as f32; // one line: whole device pixels, about one logical pixel
        let (white, black) = self.cursor_lines();
        // A frame `t` thick whose inner edge lies `gap` outside rectangle `r`.
        let frame = |r: (f64, f64, f64, f64), gap: f32, c: &gdk::RGBA| {
            let (x0, y0) = (r.0 as f32 - gap - t, r.1 as f32 - gap - t);
            let (w, h) = ((r.2 - r.0) as f32 + 2.0 * (gap + t), (r.3 - r.1) as f32 + 2.0 * (gap + t));
            for rect in [
                graphene::Rect::new(x0, y0, w, t),             // top
                graphene::Rect::new(x0, y0 + h - t, w, t),     // bottom
                graphene::Rect::new(x0, y0 + t, t, h - 2.0 * t), // left
                graphene::Rect::new(x0 + w - t, y0 + t, t, h - 2.0 * t), // right
            ] {
                snap.append_color(c, &rect);
            }
        };
        let outline = |r: (f64, f64, f64, f64)| {
            frame(r, t, &black); // outer
            frame(r, 0.0, &white); // inner, touching the footprint
        };
        outline(footprint);
        if v.zoom >= CURSOR_PIXEL_ZOOM {
            // Zoomed in: the pixel the stroke would start on, filled with what it would get.
            let r = graphene::Rect::new(pixel.0 as f32, pixel.1 as f32, (pixel.2 - pixel.0) as f32, (pixel.3 - pixel.1) as f32);
            self.fill_cursor_pixel(snap, &r);
            outline(pixel);
        } else {
            self.draw_cursor_dot(snap, cur);
        }
    }

    /// What the pixel under the pointer is filled with: the colour the pen would put there, a
    /// checkerboard (transparency) for the eraser, nothing for Blend (it carries what is there).
    pub(super) fn cursor_fill(&self) -> CursorFill {
        match self.cursor_tool() {
            Tool::Pen => {
                let (r, g, b) = self.color;
                CursorFill::Color(gdk::RGBA::new(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0))
            }
            Tool::Eraser => CursorFill::Checker,
            _ => CursorFill::Empty,
        }
    }

    /// Fills rectangle `r` (in the snapshot's current space: screen, or canvas for a rolled or
    /// round cursor) as `cursor_fill` says. Plain colour nodes: GSK draws them on the GPU.
    pub(super) fn fill_cursor_pixel(&self, snap: &gtk::Snapshot, r: &graphene::Rect) {
        match self.cursor_fill() {
            CursorFill::Color(c) => snap.append_color(&c, r),
            CursorFill::Checker => {
                let (w, h) = (r.width() * 0.5, r.height() * 0.5);
                let light = gdk::RGBA::new(0.92, 0.92, 0.94, 1.0);
                let dark = gdk::RGBA::new(0.62, 0.62, 0.66, 1.0);
                for (i, (dx, dy)) in [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].into_iter().enumerate() {
                    let c = if i == 0 || i == 3 { &light } else { &dark };
                    snap.append_color(c, &graphene::Rect::new(r.x() + dx, r.y() + dy, w, h));
                }
            }
            CursorFill::Empty => {}
        }
    }

    /// Zoomed out, the pixel under the pointer is smaller than its own outline: a small marker
    /// (dark halo, white ring, the fill in the middle) sits at the footprint's centre instead.
    /// It has the brush's shape (square, rounded or round, turned with the view) and scales with
    /// the footprint on screen, never covering more than about a third of it; once the footprint
    /// is too small for that, only the outline is drawn, so nothing hides what is being drawn
    /// on. Rounded clips over colour nodes: anti-aliased by GSK's shaders, nothing rasterised
    /// on the CPU.
    pub(super) fn draw_cursor_dot(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        let v = self.view;
        let (x, y, size, round) = cur;
        let d = (size as f64 * v.zoom * CURSOR_MARK_SHARE).min(CURSOR_MARK_MAX);
        if d < CURSOR_MARK_MIN {
            return;
        }
        // Centred on the footprint (snapped to whole canvas pixels), so it sits in the outline.
        let (cx, cy) = v.to_canvas(x, y);
        let f = IRect::square(cx, cy, size);
        let (a, b) = v.to_screen((f.x0 + f.x1) as f64 * 0.5, (f.y0 + f.y1) as f64 * 0.5);
        snap.save();
        snap.translate(&graphene::Point::new(a as f32, b as f32));
        snap.rotate(v.angle as f32); // a square brush's marker turns with the canvas
        let disc = |r: f32, fill: &dyn Fn(&graphene::Rect)| {
            let rect = graphene::Rect::new(-r, -r, 2.0 * r, 2.0 * r);
            snap.push_rounded_clip(&gsk::RoundedRect::from_rect(rect, r * round as f32));
            fill(&rect);
            snap.pop();
        };
        let r = (d * 0.5) as f32;
        let (line, halo) = self.cursor_lines();
        disc(r, &|q| snap.append_color(&halo, q));
        disc(r - 1.0, &|q| snap.append_color(&line, q));
        match self.cursor_fill() {
            CursorFill::Empty => disc(((r - 1.0) * 0.3).max(0.75), &|q| snap.append_color(&halo, q)),
            _ => disc((r - 2.0).max(0.75), &|q| self.fill_cursor_pixel(snap, q)),
        }
        snap.restore();
    }

    /// `draw_cursor` for a round (or rounded-square) brush: the outline of the very shape the
    /// stroke paints (`raster::round_outline`), white line with a black
    /// one round it, plus the pixel under the pointer as in the other cursors.
    pub(super) fn draw_cursor_round(&self, snap: &gtk::Snapshot, cur: (f64, f64, i32, f64)) {
        let v = self.view;
        let (x, y, size, round) = cur;
        let (cx, cy) = v.to_canvas(x, y);
        let t = (1.0 / v.zoom) as f32; // one screen pixel, in canvas units
        let (white, black) = self.cursor_lines();
        let footprint = IRect::square(cx, cy, size);
        let (px, py) = (cx.floor() as f32, cy.floor() as f32);
        let outline_pixel = v.zoom >= CURSOR_PIXEL_ZOOM;
        let drawn = self.cursor_outline_texture(snap, footprint, round, (white, black));
        enter_canvas_space(snap, &v);
        if !drawn {
            self.cursor_outline_node(snap, footprint, round, (white, black));
        }
        if outline_pixel {
            self.fill_cursor_pixel(snap, &graphene::Rect::new(px, py, 1.0, 1.0));
            let square = gsk::PathBuilder::new();
            square.move_to(px, py);
            square.line_to(px + 1.0, py);
            square.line_to(px + 1.0, py + 1.0);
            square.line_to(px, py + 1.0);
            square.close();
            let square = square.to_path();
            snap.append_stroke(&square, &gsk::Stroke::new(3.0 * t), &black);
            snap.append_stroke(&square, &gsk::Stroke::new(t), &white);
        }
        snap.restore();
        if !outline_pixel {
            self.draw_cursor_dot(snap, cur);
        }
    }

    /// The round cursor's outline on screen. A circle is two GPU-drawn borders; a rounded square
    /// is a picture on whole device pixels (screen space): drawn with cairo once per brush size, roundness, view (zoom, roll, mirrors, scale) and quarter-pixel
    /// offset, then only shown. GTK rasterises a stroked path on the CPU on every frame it draws
    /// it, moved or not: for a big brush over a millisecond of each frame of a stroke, which
    /// cost frames at 240 Hz. False: too big for a picture (`cursor_outline_node` draws it).
    fn cursor_outline_texture(&self, snap: &gtk::Snapshot, footprint: IRect, round: f64, (white, black): (gdk::RGBA, gdk::RGBA)) -> bool {
        const MAX_SIDE: f64 = 2048.0;
        let v = self.view;
        let size = footprint.x1 - footprint.x0;
        if round >= 1.0 {
            // A circle: two round borders, drawn by GSK on the GPU at any size. (The size
            // follows the pressure, so a picture per size would be drawn again almost every
            // frame of a stroke.) The halo is 3 px wide on the outline, the line 1 px.
            let (cx, cy) = v.to_screen((footprint.x0 + footprint.x1) as f64 * 0.5, (footprint.y0 + footprint.y1) as f64 * 0.5);
            let r = size as f64 * 0.5 * v.zoom;
            for (colour, outer, width) in [(black, r + 1.5, 3.0), (white, r + 0.5, 1.0)] {
                let rect = graphene::Rect::new((cx - outer) as f32, (cy - outer) as f32, (2.0 * outer) as f32, (2.0 * outer) as f32);
                let corner = graphene::Size::new(outer as f32, outer as f32);
                snap.append_border(&gsk::RoundedRect::new(rect, corner, corner, corner, corner), &[width as f32; 4], &[colour; 4]);
            }
            return true;
        }
        let dpi = v.dpi.max(0.5);
        // The footprint's corners in device pixels, relative to its origin's.
        let corners = [(0.0, 0.0), (size as f64, 0.0), (0.0, size as f64), (size as f64, size as f64)].map(|(x, y)| {
            let (lx, ly) = v.lin(x, y);
            (lx * dpi, ly * dpi)
        });
        let min_x = corners.iter().map(|c| c.0).fold(f64::INFINITY, f64::min);
        let min_y = corners.iter().map(|c| c.1).fold(f64::INFINITY, f64::min);
        let max_x = corners.iter().map(|c| c.0).fold(f64::NEG_INFINITY, f64::max);
        let max_y = corners.iter().map(|c| c.1).fold(f64::NEG_INFINITY, f64::max);
        if max_x - min_x > MAX_SIDE || max_y - min_y > MAX_SIDE {
            return false;
        }
        let (ox, oy) = v.to_screen(footprint.x0 as f64, footprint.y0 as f64);
        let (bx, by) = (ox * dpi + min_x, oy * dpi + min_y);
        // Whole device pixels for the picture; the rest of the offset is drawn into it, in
        // quarters of a pixel (so a few pictures cover every position).
        let (qx, qy) = (((bx - bx.floor()) * 4.0).round() as u8, ((by - by.floor()) * 4.0).round() as u8);
        let pad = (2.0 * dpi).ceil() + 1.0;
        let key = CursorKey {
            size,
            round: round.to_bits(),
            view: [v.zoom.to_bits(), v.angle.to_bits(), dpi.to_bits()],
            flips: (v.flip_x, v.flip_y),
            line: [white.red(), white.green(), white.blue()].map(f32::to_bits),
            quarter: (qx, qy),
        };
        let mut cache = self.cursor_textures.borrow_mut();
        if cache.first().is_some_and(|(k, _)| !k.same_brush(&key)) {
            cache.clear();
        }
        let tex = match cache.iter().find(|(k, _)| *k == key) {
            Some((_, tex)) => tex.clone(),
            None => {
                let (w, h) = ((max_x - min_x + 2.0 * pad).ceil() as i32 + 1, (max_y - min_y + 2.0 * pad).ceil() as i32 + 1);
                let Ok(surface) = gtk::cairo::ImageSurface::create(gtk::cairo::Format::ARgb32, w, h) else { return false };
                {
                    let Ok(cr) = gtk::cairo::Context::new(&surface) else { return false };
                    let (sx, sy) = (pad - min_x + qx as f64 * 0.25, pad - min_y + qy as f64 * 0.25);
                    for (i, p) in round_outline_scaled(round, IRect { x0: 0, y0: 0, x1: size, y1: size }, v.zoom * dpi).iter().enumerate() {
                        let (lx, ly) = v.lin(p.0, p.1);
                        let (x, y) = (sx + lx * dpi, sy + ly * dpi);
                        if i == 0 { cr.move_to(x, y) } else { cr.line_to(x, y) }
                    }
                    cr.close_path();
                    cr.set_line_join(gtk::cairo::LineJoin::Miter);
                    for (colour, width) in [(black, 3.0 * dpi), (white, dpi)] {
                        cr.set_source_rgba(colour.red() as f64, colour.green() as f64, colour.blue() as f64, colour.alpha() as f64);
                        cr.set_line_width(width);
                        let _ = cr.stroke_preserve();
                    }
                }
                let Some(tex) = crate::thumb::cairo_texture(surface) else { return false };
                if cache.len() >= 16 {
                    cache.remove(0);
                }
                cache.push((key, tex.clone()));
                tex
            }
        };
        let (x0, y0) = (bx.floor() - pad, by.floor() - pad);
        let rect = graphene::Rect::new((x0 / dpi) as f32, (y0 / dpi) as f32, (tex.width() as f64 / dpi) as f32, (tex.height() as f64 / dpi) as f32);
        snap.append_texture(&tex, &rect);
        true
    }

    /// The round cursor's outline as stroked paths in canvas space (inside `enter_canvas_space`):
    /// for brushes too big on screen for `cursor_outline_texture`. Built once per brush and zoom
    /// (a big brush's outline has hundreds of points), then moved.
    fn cursor_outline_node(&self, snap: &gtk::Snapshot, footprint: IRect, round: f64, (white, black): (gdk::RGBA, gdk::RGBA)) {
        let v = self.view;
        let size = footprint.x1 - footprint.x0;
        let t = (1.0 / v.zoom) as f32;
        let key = (size, round.to_bits(), v.zoom.to_bits(), self.drawing());
        let node = {
            let mut cache = self.cursor_node.borrow_mut();
            if cache.as_ref().is_none_or(|(k, _)| *k != key) {
                let pts = round_outline(round, IRect { x0: 0, y0: 0, x1: size, y1: size });
                let path = gsk::PathBuilder::new();
                for (i, p) in pts.iter().enumerate() {
                    if i == 0 {
                        path.move_to(p.0 as f32, p.1 as f32);
                    } else {
                        path.line_to(p.0 as f32, p.1 as f32);
                    }
                }
                path.close();
                let path = path.to_path();
                let local = gtk::Snapshot::new();
                local.append_stroke(&path, &gsk::Stroke::new(3.0 * t), &black);
                local.append_stroke(&path, &gsk::Stroke::new(t), &white);
                *cache = local.to_node().map(|node| (key, node));
            }
            cache.as_ref().map(|(_, node)| node.clone())
        };
        if let Some(node) = node {
            snap.save();
            snap.translate(&graphene::Point::new(footprint.x0 as f32, footprint.y0 as f32));
            snap.append_node(&node);
            snap.restore();
        }
    }
}

impl InkCanvas {
    /// Activate the temporary picker only if this is still the same right-button hold.
    pub(super) fn arm_right_picker(&self, generation: u64) {
        let activated = {
            let mut st = self.imp().state.borrow_mut();
            if st.right_down && st.right_generation == generation && st.mode == Mode::Idle && st.transform.is_none() && !st.picking {
                st.picking = true;
                st.right_picking = true;
                true
            } else {
                false
            }
        };
        if activated {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_tool_changed();
        }
    }

    /// Finish a hold-to-pick gesture: take the colour currently under the pointer, then return
    /// to the previous tool. If the pointer is outside the canvas, simply cancel the picker.
    pub fn pick_on_release(&self) {
        let (was_picking, picked) = {
            let mut st = self.imp().state.borrow_mut();
            if !st.picking { return; }
            // Copy pointer state before the mutable `pick_at` call to avoid overlapping borrows.
            let inside = st.inside;
            let (px, py) = st.pointer;
            let picked = if inside { st.pick_at(px, py) } else { false };
            if !picked { st.picking = false; }
            st.right_picking = false;
            (true, picked)
        };
        if was_picking {
            self.refresh_cursor();
            self.queue_draw();
            if picked { self.notify_changed(); }
            self.notify_tool_changed();
        }
    }

    /// Arm the picker for someone else's colour (an effect's colour, from the wheel): the next
    /// left click on the canvas takes the colour under it and hands it to `on_pick` (the pen's
    /// colour stays), even while an effect is being set up. `on_end` runs once it is over:
    /// picked, given up (a right click, `cancel_pick_once`) or taken over by another pick.
    pub fn pick_once(&self, on_pick: Rc<dyn Fn((u8, u8, u8))>, on_end: Rc<dyn Fn()>) {
        self.cancel_pick_once();
        {
            let mut st = self.imp().state.borrow_mut();
            if st.mode != Mode::Idle || st.transform.is_some() {
                drop(st);
                on_end();
                return;
            }
            st.pick_once = true;
            st.picking = true;
            st.right_picking = false;
        }
        *self.imp().on_pick_once.borrow_mut() = Some((on_pick, on_end));
        self.refresh_cursor();
        self.queue_draw();
    }

    /// Is a `pick_once` waiting for its click?
    pub fn picking_once(&self) -> bool {
        let st = self.imp().state.borrow();
        st.pick_once && st.picking
    }

    /// Give up a `pick_once` that is waiting (its `on_end` runs); nothing if none is.
    pub fn cancel_pick_once(&self) {
        let armed = {
            let mut st = self.imp().state.borrow_mut();
            let armed = st.pick_once;
            if armed {
                // (Armed, or switched off by something else and not told yet: it ends either way.)
                st.pick_once = false;
                st.picking = false;
            }
            armed
        };
        if armed {
            self.end_pick_once(None);
        }
    }

    /// A `pick_once` is over: hand its colour over (if any), then tell it it ended.
    pub(super) fn end_pick_once(&self, picked: Option<(u8, u8, u8)>) {
        let listeners = self.imp().on_pick_once.borrow_mut().take();
        self.refresh_cursor();
        self.queue_draw();
        if let Some((on_pick, on_end)) = listeners {
            if let Some(c) = picked {
                on_pick(c);
            }
            on_end();
        }
    }

    /// The pointer is over a panel floating on the canvas (the dock), at canvas widget point
    /// (x, y): the brush cursor stays hidden, but its place follows, so it comes back exactly
    /// under the pointer instead of flashing at where it was last seen on the canvas.
    pub fn track_hidden_pointer(&self, x: f64, y: f64) {
        let mut st = self.imp().state.borrow_mut();
        if !st.inside && st.mode == Mode::Idle {
            st.pointer = (x, y);
        }
    }

    pub(super) fn refresh_cursor(&self) {
        let name = {
            let st = self.imp().state.borrow();
            match (st.mode, st.space) {
                (Mode::Pan, _) if matches!(st.view_drag, ViewDrag::Zoom { .. }) => "zoom-in",
                (Mode::Pan, _) => "grabbing",
                (_, true) => "grab",
                _ if st.picking => "crosshair",
                // (A press puts the effect's centre there; without one it moves the picture.)
                _ if st.effect_active() => if st.effect_centre.is_some() { "crosshair" } else { "grab" },
                _ if st.transform.is_some() => st.transform_cursor(),
                (Mode::Frame, _) => st.frame.map_or("default", |f| st.frame_cursor(f.hx, f.hy)),
                _ if st.frame_view.held => st.frame_hover.map_or("default", |(hx, hy)| st.frame_cursor(hx, hy)),
                _ => "none",
            }
        };
        self.set_cursor_from_name(Some(name));
    }

    /// Esc (or window deactivation) cancels an armed picker and any right-button hold still
    /// waiting for its safety delay. The tool that was in use is left unchanged.
    pub fn cancel_picking(&self) -> bool {
        let cancelled = {
            let mut st = self.imp().state.borrow_mut();
            let changed = st.picking || st.right_down;
            st.picking = false;
            st.right_down = false;
            st.right_picking = false;
            st.right_generation = st.right_generation.wrapping_add(1);
            changed
        };
        if cancelled {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_tool_changed();
        }
        cancelled
    }

    /// Show a short message on the canvas.
    /// A panel just opened under the pointer: hide the brush cursor until the pointer is back
    /// on the canvas (its next movement there shows it again, right where it is).
    pub fn cursor_covered(&self) {
        self.imp().state.borrow_mut().inside = false;
        self.queue_draw();
    }
}
