//! Brush resizing: the Ctrl+Alt drag with its guide, the wheel and the keyboard nudge.

use super::*;

/// Ctrl+Alt+drag brush resize: how far (screen px) the pointer travels from the brush's centre
/// to go from the smallest to the biggest brush. A share of the window, within these bounds.
pub(super) const RESIZE_SPAN_MIN: f64 = 140.0;

pub(super) const RESIZE_SPAN_MAX: f64 = 360.0;

pub(super) const RESIZE_FADE_IN: f32 = 0.14; // seconds, the guide fades in

/// A brush resize by dragging (Ctrl+Alt + press). The brush stays put at `anchor`; the pointer's
/// movement drives a virtual knob `v` (screen px from the anchor) and the knob's distance from
/// the anchor sets the size on a logarithmic scale, from the smallest brush at the centre to
/// the biggest at `span`: away from the centre grows, towards it shrinks. The knob starts where
/// the current size says it should be, so nothing jumps when the gesture begins.
#[derive(Clone, Copy)]
pub(super) struct Resize {
    pub(super) tool: Tool,
    pub(super) anchor: (f64, f64),
    /// Where the real pointer was at the last event (the knob moves by the difference).
    pub(super) last: (f64, f64),
    pub(super) v: (f64, f64),
    /// Unit vector of the knob, kept when it passes through the centre (length 0).
    pub(super) dir: (f64, f64),
    pub(super) span: f64,
    /// Brush size in pixels at the centre and at `span`, and the tool's base width.
    pub(super) min_px: f64,
    pub(super) max_px: f64,
    pub(super) base: f64,
    /// `glib::monotonic_time` at the start: the guide fades in from here.
    pub(super) started: i64,
    /// A pen drives it: a pen cannot be held still, so the dial (and the brush) ride under the
    /// tip instead of staying where the press was, and lifting the pen never moves the brush.
    pub(super) ride: bool,
}

impl Resize {
    /// Brush size (px) for a knob distance.
    pub(super) fn px_at(&self, len: f64) -> f64 {
        self.min_px * (self.max_px / self.min_px).powf((len / self.span).clamp(0.0, 1.0))
    }

    /// Knob distance for a brush size (px).
    pub(super) fn len_of(&self, px: f64) -> f64 {
        self.span * ((px / self.min_px).ln() / (self.max_px / self.min_px).ln()).clamp(0.0, 1.0)
    }

    pub(super) fn len(&self) -> f64 {
        self.v.0.hypot(self.v.1)
    }
}

impl State {
    /// Can a Ctrl+Alt press start a brush resize right now? Only where a brush is what a plain
    /// press would use (not while selecting, transforming, picking a colour or panning).
    pub(super) fn can_start_resize(&self) -> bool {
        self.mode == Mode::Idle && self.transform.is_none() && !self.picking && !self.selecting && !self.space && !self.effect_active()
    }

    /// Start a brush resize at screen point (x, y): lock the brush there and put the knob where
    /// the current size is. The knob points the way with the most room for the pointer to go
    /// both ways (bigger further along it, smaller back towards the centre).
    pub(super) fn begin_resize(&mut self, x: f64, y: f64, eraser: bool, ride: bool) {
        let tool = if eraser { Tool::Eraser } else { self.tool };
        let base = tool.style().default_width;
        let (lo, hi) = self.scale_range(tool);
        let (w, h) = (self.framing.size.0 as f64, self.framing.size.1 as f64);
        let span = (0.42 * w.min(h)).clamp(RESIZE_SPAN_MIN, RESIZE_SPAN_MAX);
        let mut r = Resize {
            tool,
            anchor: (x, y),
            last: (x, y),
            v: (0.0, 0.0),
            dir: (1.0, 0.0),
            span,
            min_px: lo * base,
            max_px: hi * base,
            base,
            started: glib::monotonic_time(),
            ride,
        };
        let len = r.len_of(self.settings[tool.index()].scale * base);
        // How far a ray from (x, y) along (dx, dy) runs before it leaves the window.
        let room = |dx: f64, dy: f64| {
            let axis = |p: f64, d: f64, size: f64| {
                if d > 1e-9 {
                    (size - p).max(0.0) / d
                } else if d < -1e-9 {
                    p.max(0.0) / -d
                } else {
                    f64::INFINITY
                }
            };
            axis(x, dx, w).min(axis(y, dy, h))
        };
        let (grow, shrink) = ((span - len).max(1.0), len.max(1.0));
        let mut best = (f64::NEG_INFINITY, (1.0, 0.0));
        for i in 0..16 {
            let a = i as f64 * std::f64::consts::TAU / 16.0;
            let d = (a.cos(), a.sin());
            let score = (room(d.0, d.1) / grow).min(room(-d.0, -d.1) / shrink);
            if score > best.0 + 1e-6 {
                best = (score, d); // (on a tie the earlier direction stays: right, then clockwise)
            }
        }
        r.dir = best.1;
        r.v = (r.dir.0 * len, r.dir.1 * len);
        self.pointer = (x, y);
        self.inside = true;
        self.resize = Some(r);
        self.mode = Mode::Resize;
        self.button = 1;
    }

    /// A locked pointer's movement during a resize (polled once per frame). True if the size may
    /// have changed.
    pub(super) fn pump_resize(&mut self) -> bool {
        let (Some(lock), Some(r)) = (self.pointer_lock.as_ref(), self.resize) else { return false };
        let (dx, dy) = lock.take_motion();
        if dx == 0.0 && dy == 0.0 {
            return false;
        }
        self.resize_drag(r.last.0 + dx, r.last.1 + dy);
        true
    }

    /// The pointer moved during a resize: the knob moves with it (it stops at the biggest size
    /// but follows the pointer back at once), and the brush takes the size the knob stands for.
    pub(super) fn resize_drag(&mut self, x: f64, y: f64) {
        let Some(mut r) = self.resize else { return };
        let mut v = (r.v.0 + x - r.last.0, r.v.1 + y - r.last.1);
        r.last = (x, y);
        let len = v.0.hypot(v.1);
        if len > r.span {
            v = (v.0 * r.span / len, v.1 * r.span / len);
        }
        r.v = v;
        let len = r.len();
        if len > 1e-3 {
            r.dir = (v.0 / len, v.1 / len);
        }
        let (tool, px, base) = (r.tool, r.px_at(len), r.base);
        self.resize = Some(r);
        self.set_scale(tool, px / base);
    }

    /// The guide of a Ctrl+Alt+drag resize: a dial round the locked brush. The brush size is
    /// the distance from the centre (on a logarithmic scale, so small sizes get as much room as
    /// big ones): drag away from the centre, in any direction, to grow it, back towards it to
    /// shrink it. Faint concentric rings mark 1, 10, 100... px; a bright ring with a knob on it
    /// is where the pointer stands; an arc round the rim fills clockwise from the top with the
    /// size; a card above names the size. All of it amber at either end of the range.
    ///
    /// Only circles (GSK border nodes), gradients and masks: GSK draws those on the GPU, where
    /// stroked paths are rasterised on the CPU.
    pub(super) fn draw_resize_guide(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        let Some(r) = self.resize else { return };
        let now = glib::monotonic_time();
        let t = ((now - r.started) as f32 / 1_000_000.0 / RESIZE_FADE_IN).clamp(0.0, 1.0);
        let ease = t * t * (3.0 - 2.0 * t);
        let (ax, ay) = (r.anchor.0 as f32, r.anchor.1 as f32);
        let (len, span) = (r.len() as f32, r.span as f32);
        let frac = (len / span).clamp(0.0, 1.0);
        let at_limit = len >= span - 0.5 || len <= 0.5;
        let rgba = |c: (f32, f32, f32), a: f32| gdk::RGBA::new(c.0, c.1, c.2, a);
        let (white, black, amber) = ((1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 0.72, 0.42));
        let theme = crate::theme::now();
        let tint = if at_limit { amber } else { theme.lit };
        let light = if at_limit { (1.0, 0.85, 0.65) } else { mix_rgb(theme.lit, white, 0.45) };
        let square = |rad: f32| graphene::Rect::new(ax - rad, ay - rad, 2.0 * rad, 2.0 * rad);
        // A ring of radius `rad` (its middle) and width `w`.
        let ring = |rad: f32, w: f32, c: gdk::RGBA| {
            let outer = rad + w * 0.5;
            let rr = gsk::RoundedRect::from_rect(square(outer), outer);
            snap.append_border(&rr, &[w; 4], &[c, c, c, c]);
        };
        let disc = |cx: f32, cy: f32, rad: f32, c: &gdk::RGBA| {
            rounded(snap, graphene::Rect::new(cx - rad, cy - rad, 2.0 * rad, 2.0 * rad), rad, c);
        };

        snap.push_opacity(ease as f64);
        // A small grow-in about the centre as it appears.
        let grow = 0.9 + 0.1 * ease;
        snap.save();
        snap.translate(&graphene::Point::new(ax, ay));
        snap.scale(grow, grow);
        snap.translate(&graphene::Point::new(-ax, -ay));

        // A soft dark well under the dial, so it reads on any picture.
        let well = span + 26.0;
        snap.append_radial_gradient(
            &square(well),
            &graphene::Point::new(ax, ay),
            well,
            well,
            0.0,
            1.0,
            &[
                gsk::ColorStop::new(0.0, rgba(black, 0.10)),
                gsk::ColorStop::new(0.75, rgba(black, 0.26)),
                gsk::ColorStop::new(1.0, rgba(black, 0.0)),
            ],
        );

        // The scale: a faint ring at every power of ten, labelled on the side of the dial that
        // faces the middle of the window (so the labels stay on screen).
        let up = if ay - span - 70.0 > 0.0 || ay * 2.0 > widget.1 as f32 { -1.0 } else { 1.0 };
        let mut decade = 1.0_f64;
        while decade <= r.max_px {
            if decade >= r.min_px {
                let d = r.len_of(decade) as f32;
                if d > 6.0 {
                    ring(d, 1.0, rgba(white, 0.13));
                    let name = if decade >= 1000.0 { format!("{}k", (decade / 1000.0) as i64) } else { format!("{}", decade as i64) };
                    label.set_markup(&format!("<span size=\"x-small\">{name}</span>"));
                    let (tw, th) = label.pixel_size();
                    let (tw, th) = (tw as f32, th as f32);
                    let cy = ay + up * d;
                    rounded(snap, graphene::Rect::new(ax - tw * 0.5 - 4.0, cy - th * 0.5, tw + 8.0, th), th * 0.5, &rgba(theme.ground, 1.0));
                    snap.save();
                    snap.translate(&graphene::Point::new(ax - tw * 0.5, cy - th * 0.5));
                    snap.append_layout(label, &rgba(theme.text, 1.0));
                    snap.restore();
                }
            }
            decade *= 10.0;
        }

        // The rim, and the size as an arc filling it clockwise from the top.
        ring(span, 9.0, rgba(black, 0.30));
        ring(span, 5.0, rgba(white, 0.10));
        if frac > 0.002 {
            let rim = |w: f32| {
                let outer = span + w * 0.5;
                gsk::RoundedRect::from_rect(square(outer), outer)
            };
            let opaque = rgba(white, 1.0);
            snap.push_mask(gsk::MaskMode::Alpha);
            snap.append_border(&rim(5.0), &[5.0; 4], &[opaque, opaque, opaque, opaque]);
            snap.pop();
            let end = frac.min(0.9995);
            snap.append_conic_gradient(
                &square(span + 4.0),
                &graphene::Point::new(ax, ay),
                0.0,
                &[
                    gsk::ColorStop::new(0.0, rgba(tint, 0.85)),
                    gsk::ColorStop::new(end, rgba(light, 1.0)),
                    gsk::ColorStop::new(end, rgba(light, 0.0)),
                    gsk::ColorStop::new(1.0, rgba(light, 0.0)),
                ],
            );
            snap.pop();
        }

        // Where the pointer stands: a soft glow inside a bright ring, and the knob on it.
        if len > 2.0 {
            snap.append_radial_gradient(
                &square(len + 10.0),
                &graphene::Point::new(ax, ay),
                len + 10.0,
                len + 10.0,
                0.0,
                1.0,
                &[
                    gsk::ColorStop::new(0.0, rgba(tint, 0.0)),
                    gsk::ColorStop::new((len / (len + 10.0) - 0.08).max(0.0), rgba(tint, 0.10)),
                    gsk::ColorStop::new(len / (len + 10.0), rgba(tint, 0.22)),
                    gsk::ColorStop::new(1.0, rgba(tint, 0.0)),
                ],
            );
            ring(len, 4.0, rgba(black, 0.40));
            ring(len, 1.8, rgba(white, 0.92));
        }
        disc(ax, ay, 3.0, &rgba(black, 0.5));
        disc(ax, ay, 1.8, &rgba(white, 0.9));
        let (kx, ky) = (ax + r.dir.0 as f32 * len, ay + r.dir.1 as f32 * len);
        let glow = 26.0_f32;
        snap.append_radial_gradient(
            &graphene::Rect::new(kx - glow, ky - glow, 2.0 * glow, 2.0 * glow),
            &graphene::Point::new(kx, ky),
            glow,
            glow,
            0.0,
            1.0,
            &[
                gsk::ColorStop::new(0.0, rgba(tint, 0.55)),
                gsk::ColorStop::new(0.5, rgba(tint, 0.16)),
                gsk::ColorStop::new(1.0, rgba(tint, 0.0)),
            ],
        );
        disc(kx, ky, 9.0, &rgba(black, 0.5));
        disc(kx, ky, 7.5, &rgba(white, 1.0));
        disc(kx, ky, 4.5, &rgba(tint, 1.0));
        snap.restore();

        // The size, in a card just outside the rim (above, or below near the top of the window).
        let px = brush_px(self.style(r.tool).default_width);
        let mut markup = String::new();
        let (dim, limit) = (crate::theme::hex(theme.dim), crate::theme::hex(theme.caution));
        if r.tool != Tool::Pen {
            markup += &format!("<span size=\"small\" foreground=\"{dim}\">{}</span>\n", r.tool.label());
        }
        markup += &format!("<span size=\"large\"><b>{px}</b></span><span foreground=\"{dim}\"> px</span>");
        if at_limit {
            let word = if len <= 0.5 { "smallest" } else { "largest" };
            markup += &format!("\n<span size=\"small\" foreground=\"{limit}\">{word}</span>");
        } else {
            markup += &format!("\n<span size=\"x-small\" foreground=\"{dim}\">outward = bigger</span>");
        }
        label.set_markup(&markup);
        label.set_alignment(gtk::pango::Alignment::Center);
        let (tw, th) = label.pixel_size();
        // (The brush goes without a name, and without its icon.)
        let (named, side) = (r.tool != Tool::Pen, icon::SIDE as f32);
        let top = if named { side + 2.0 } else { 0.0 };
        let (pad, w, h) = (9.0_f32, tw as f32 + 18.0, top + th as f32 + 18.0);
        let gap = span * grow + 14.0;
        let below = ay - gap - h < 6.0;
        let cy = if below { ay + gap + h * 0.5 } else { ay - gap - h * 0.5 };
        let rx = (ax - w * 0.5).min(widget.0 as f32 - w - 6.0).max(6.0);
        let ry = (cy - h * 0.5).min(widget.1 as f32 - h - 6.0).max(6.0);
        card(snap, graphene::Rect::new(rx, ry, w, h), 12.0);
        if named {
            crate::brushmenu::tool_icon(r.tool).draw_at(snap, (rx + (w - side) * 0.5, ry + pad), side, &rgba(theme.text, 1.0));
        }
        snap.save();
        snap.translate(&graphene::Point::new(rx + pad, ry + pad + top));
        snap.append_layout(label, &rgba(theme.text, 1.0));
        snap.restore();
        label.set_alignment(gtk::pango::Alignment::Left);

        snap.pop();
    }
}

impl InkCanvas {
    /// Ctrl or Alt went up: a brush resize in progress ends (the button may still be down).
    pub fn end_resize(&self) {
        let ended = {
            let mut st = self.state();
            if st.mode != Mode::Resize {
                false
            } else {
                let b = st.button;
                st.release(b);
                true
            }
        };
        if ended {
            self.refresh_cursor();
            self.queue_draw();
            self.notify_tool_changed();
        }
    }

    /// Ctrl+wheel: scale the active brush, including while drawing. The in-progress stroke
    /// receives the updated style; Stroke sweeps from its previous dab to the new size so there
    /// is no gap or discontinuity at the point where the wheel was used.
    pub(super) fn resize_brush(&self, notches: f64) {
        {
            let mut st = self.state();
            if st.transform.is_some() || !matches!(st.mode, Mode::Idle | Mode::Draw) {
                return;
            }
            let tool = if st.mode == Mode::Draw { st.cursor_tool() } else { st.hover_tool() };
            let k = st.settings[tool.index()].scale * (-notches * BRUSH_SPEED).exp();
            st.set_scale(tool, k);
            if st.mode == Mode::Draw {
                st.restyle_stroke(tool);
            }
        }
        self.queue_draw(); // the cursor and active stroke show the new size
        self.notify_tool_changed();
    }

    /// `[` / `]` (hold to keep going): one step smaller / bigger, at least one pixel.
    pub fn nudge_brush(&self, bigger: bool) {
        {
            let mut st = self.state();
            if st.mode == Mode::Draw {
                return;
            }
            let tool = st.hover_tool();
            let base = tool.style().default_width;
            let w = st.style(tool).default_width;
            let mut nw = if bigger { w * 1.1 } else { w / 1.1 };
            if bigger && nw.round() <= w.round() {
                nw = w.round() + 1.0; // small brushes move in whole pixels
            } else if !bigger && nw.round() >= w.round() {
                nw = w.round() - 1.0;
            }
            st.set_scale(tool, nw / base);
        }
        self.queue_draw();
        self.notify_tool_changed();
    }
}
