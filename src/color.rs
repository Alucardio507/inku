//! Colour choice: a hue ring with a saturation/value triangle inside it, the usual minimal wheel.
//!
//! Pieces
//!   * `hsv_to_rgb` / `rgb_to_hsv` and `Geo` (where the ring and the triangle are, and the maths
//!     to go between a point and a colour) are plain functions, tested without a window.
//!   * `render` paints the wheel into a cairo surface pixel by pixel (cairo has no conic
//!     gradient). The same routine draws the picker and the small round icon on the dock.
//!   * `Picker` is the panel: the wheel, a "pick from canvas" button and the hex value.
//!   * `ColorPopover` shows a `Picker` in a popover. The same popover opens from the dock's colour
//!     button (growing out of it) or at the cursor (right click).
//!
//! As everywhere in the dock code, the canvas owns the colour. The picker only calls
//! `InkCanvas::set_color` and repaints itself from `InkCanvas::tool_panel()`. The one thing it
//! keeps is the hue, because a grey (or black) has no hue to get back from its RGB.

use crate::canvas::InkCanvas;
use gtk4 as gtk;
use gtk::{gdk, prelude::*};
use gdk::cairo;
use std::cell::{Cell, RefCell};
use std::f64::consts::PI;
use std::rc::Rc;

pub type Rgb = (u8, u8, u8);

/// Size of the picker's wheel, in logical pixels.
const WHEEL: f64 = 208.0;
/// Thickness of the hue ring of the picker.
const RING: f64 = 24.0;

// ---- colour maths ---------------------------------------------------------------------------

fn to8(x: f64) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Hue 0..1 (wraps), saturation 0..1, value 0..1.
pub fn hsv_to_rgb(h: f64, s: f64, v: f64) -> Rgb {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor();
    let f = h - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match i as i32 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    (to8(r), to8(g), to8(b))
}

pub fn rgb_to_hsv((r, g, b): Rgb) -> (f64, f64, f64) {
    let (r, g, b) = (r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
    let max = r.max(g).max(b);
    let d = max - r.min(g).min(b);
    let sixths = if d == 0.0 {
        0.0
    } else if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (sixths / 6.0, if max == 0.0 { 0.0 } else { d / max }, max)
}

// ---- wheel geometry -------------------------------------------------------------------------

type P = (f64, f64);

/// Where things are in a square wheel of `size` logical pixels. The triangle's corners, for a
/// hue, are: the pure colour, white, black (at 120 degrees from each other, the pure colour
/// pointing the way the hue marker points on the ring).
#[derive(Clone, Copy, Debug)]
pub struct Geo {
    pub size: f64,
    pub ring_in: f64,
    pub ring_out: f64,
    tri_r: f64,
}

impl Geo {
    pub fn new(size: f64, ring_width: f64) -> Geo {
        let ring_out = size / 2.0 - size * 0.03;
        let ring_in = ring_out - ring_width;
        Geo { size, ring_in, ring_out, tri_r: ring_in - size * 0.045 }
    }

    fn centre(&self) -> P {
        (self.size / 2.0, self.size / 2.0)
    }

    /// Triangle corners for `hue`: (pure colour, white, black).
    fn corners(&self, hue: f64) -> [P; 3] {
        let (cx, cy) = self.centre();
        let a0 = hue * 2.0 * PI;
        [0.0, 1.0, 2.0].map(|k| {
            let a = a0 + k * 2.0 * PI / 3.0;
            (cx + self.tri_r * a.cos(), cy + self.tri_r * a.sin())
        })
    }

    /// Weights of (pure, white, black) at `p`; negative outside the triangle.
    fn bary(&self, hue: f64, p: P) -> (f64, f64, f64) {
        let [a, b, c] = self.corners(hue);
        let den = (b.1 - c.1) * (a.0 - c.0) + (c.0 - b.0) * (a.1 - c.1);
        let wa = ((b.1 - c.1) * (p.0 - c.0) + (c.0 - b.0) * (p.1 - c.1)) / den;
        let wb = ((c.1 - a.1) * (p.0 - c.0) + (a.0 - c.0) * (p.1 - c.1)) / den;
        (wa, wb, 1.0 - wa - wb)
    }

    /// Hue of the ring at `p` (the angle from the centre).
    pub fn hue_at(&self, p: P) -> f64 {
        let (cx, cy) = self.centre();
        (p.1 - cy).atan2(p.0 - cx).rem_euclid(2.0 * PI) / (2.0 * PI)
    }

    /// Is `p` on the ring (a little generous at the inner edge, for a fat fingertip or pen)?
    pub fn on_ring(&self, p: P) -> bool {
        let (cx, cy) = self.centre();
        (p.0 - cx).hypot(p.1 - cy) >= self.ring_in - 3.0
    }

    /// Saturation and value for `p`; a point outside the triangle gives the nearest-ish edge.
    pub fn sv_at(&self, hue: f64, p: P) -> (f64, f64) {
        let (a, b, c) = self.bary(hue, p);
        let (a, b, c) = (a.max(0.0), b.max(0.0), c.max(0.0));
        let sum = a + b + c;
        if sum <= 1e-12 {
            return (0.0, 0.0);
        }
        let (a, b) = (a / sum, b / sum);
        let v = a + b;
        (if v > 1e-9 { a / v } else { 0.0 }, v)
    }

    /// Where saturation `s` and value `v` sit in the triangle of `hue`.
    pub fn point_of(&self, hue: f64, s: f64, v: f64) -> P {
        let [pa, pb, pc] = self.corners(hue);
        let (a, b, c) = (s * v, v * (1.0 - s), 1.0 - v);
        (a * pa.0 + b * pb.0 + c * pc.0, a * pa.1 + b * pb.1 + c * pc.1)
    }

    /// The hue marker's place on the ring.
    pub fn ring_point(&self, hue: f64) -> P {
        let (cx, cy) = self.centre();
        let r = (self.ring_in + self.ring_out) / 2.0;
        let a = hue * 2.0 * PI;
        (cx + r * a.cos(), cy + r * a.sin())
    }
}

// ---- drawing --------------------------------------------------------------------------------

/// The wheel as an image: ring, and triangle shaded for `hue`, or filled with one colour when
/// `flat` is given (the dock icon shows the current colour that way). `sf` is the display scale.
fn render(geo: Geo, sf: i32, hue: f64, flat: Option<Rgb>) -> Option<cairo::ImageSurface> {
    let px = (geo.size * sf as f64).ceil() as i32;
    let mut surface = cairo::ImageSurface::create(cairo::Format::ARgb32, px, px).ok()?;
    surface.set_device_scale(sf as f64, sf as f64);
    let stride = surface.stride() as usize;
    let corners_h = hsv_to_rgb(hue, 1.0, 1.0);
    let altitude = 1.5 * geo.tri_r; // distance from a corner to the opposite side
    let (cx, cy) = geo.centre();
    {
        // Writable pixels: the guard must be gone before the surface is used again.
        let mut data = surface.data().ok()?;
        for y in 0..px {
            for x in 0..px {
                let p = ((x as f64 + 0.5) / sf as f64, (y as f64 + 0.5) / sf as f64);
                let d = (p.0 - cx).hypot(p.1 - cy);
                // (red, green, blue 0..255, coverage 0..1)
                let (rgb, cover) = if d >= geo.ring_in - 1.0 {
                    let cov = (d - geo.ring_in + 0.5).clamp(0.0, 1.0) * (geo.ring_out - d + 0.5).clamp(0.0, 1.0);
                    let c = hsv_to_rgb(geo.hue_at(p), 1.0, 1.0);
                    ((c.0 as f64, c.1 as f64, c.2 as f64), cov)
                } else {
                    let (a, b, c) = geo.bary(hue, p);
                    let cov = (a.min(b).min(c) * altitude + 0.5).clamp(0.0, 1.0);
                    if cov <= 0.0 {
                        ((0.0, 0.0, 0.0), 0.0)
                    } else if let Some(f) = flat {
                        ((f.0 as f64, f.1 as f64, f.2 as f64), cov)
                    } else {
                        let (a, b, c) = (a.max(0.0), b.max(0.0), c.max(0.0));
                        let n = a + b + c;
                        let (a, b) = (a / n, b / n);
                        (
                            (
                                a * corners_h.0 as f64 + b * 255.0,
                                a * corners_h.1 as f64 + b * 255.0,
                                a * corners_h.2 as f64 + b * 255.0,
                            ),
                            cov,
                        )
                    }
                };
                // cairo ARGB32: a native-endian 32-bit word, colours premultiplied.
                let word = ((cover * 255.0).round() as u32) << 24
                    | ((rgb.0 * cover).round() as u32) << 16
                    | ((rgb.1 * cover).round() as u32) << 8
                    | (rgb.2 * cover).round() as u32;
                let at = y as usize * stride + x as usize * 4;
                data[at..at + 4].copy_from_slice(&word.to_ne_bytes());
            }
        }
    }
    Some(surface)
}

/// A round marker: filled with `fill`, with a white ring and a dark outline so it shows on anything.
fn marker(cr: &cairo::Context, (x, y): P, r: f64, fill: Rgb) {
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

/// The small round icon for the dock's colour button: the ring, and the current colour in the triangle.
pub fn icon(canvas: &InkCanvas) -> (gtk::DrawingArea, impl Fn()) {
    const SIZE: i32 = 34;
    let area = gtk::DrawingArea::new();
    area.set_content_width(SIZE);
    area.set_content_height(SIZE);
    area.set_halign(gtk::Align::Center);
    area.set_valign(gtk::Align::Center);
    let canvas = canvas.clone();
    let cache: RefCell<Option<(i32, Rgb, cairo::ImageSurface)>> = RefCell::new(None);
    area.set_draw_func(move |a, cr, _, _| {
        let sf = a.scale_factor().max(1);
        let colour = canvas.tool_panel().color;
        let mut cache = cache.borrow_mut();
        if !matches!(&*cache, Some((s, c, _)) if *s == sf && *c == colour) {
            let geo = Geo::new(SIZE as f64, 6.5);
            *cache = render(geo, sf, rgb_to_hsv(colour).0, Some(colour)).map(|surf| (sf, colour, surf));
        }
        if let Some((_, _, surf)) = &*cache {
            let _ = cr.set_source_surface(surf, 0.0, 0.0);
            let _ = cr.paint();
        }
    });
    let redraw = area.clone();
    (area, move || redraw.queue_draw())
}

// ---- the picker panel -----------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Grab {
    Ring,
    Triangle,
}

pub struct Picker {
    root: gtk::Box,
    area: gtk::DrawingArea,
    hex: gtk::Label,
    pick: gtk::Button,
    canvas: InkCanvas,
    geo: Geo,
    /// What is being dragged (decided where the drag started).
    grab: Cell<Grab>,
    h: Cell<f64>,
    s: Cell<f64>,
    v: Cell<f64>,
}

impl Picker {
    pub fn new(canvas: &InkCanvas) -> Rc<Picker> {
        let geo = Geo::new(WHEEL, RING);
        let area = gtk::DrawingArea::new();
        area.set_content_width(WHEEL as i32);
        area.set_content_height(WHEEL as i32);
        area.set_halign(gtk::Align::Center);
        area.set_hexpand(false);

        let pick = gtk::Button::with_label("Pick from canvas  (I)");
        pick.set_hexpand(true);
        pick.set_focusable(false);
        pick.set_tooltip_text(Some("Click anywhere on the canvas to take its colour"));
        // Monospace and a fixed width: proportional digits made the label (and with it the whole
        // popover, wheel included) change size on every colour change.
        let hex = gtk::Label::new(None);
        hex.add_css_class("ink-hex");
        hex.set_width_chars(7);
        hex.set_max_width_chars(7);
        hex.set_xalign(1.0);
        hex.set_hexpand(false);
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 10);
        row.append(&pick);
        row.append(&hex);

        let root = gtk::Box::new(gtk::Orientation::Vertical, 10);
        root.set_size_request(WHEEL as i32 + 20, -1); // never narrower or wider than the wheel
        root.set_margin_top(10);
        root.set_margin_bottom(10);
        root.set_margin_start(10);
        root.set_margin_end(10);
        root.append(&area);
        root.append(&row);

        let (h, s, v) = rgb_to_hsv(canvas.tool_panel().color);
        let me = Rc::new(Picker {
            root,
            area,
            hex,
            pick,
            canvas: canvas.clone(),
            geo,
            grab: Cell::new(Grab::Ring),
            h: Cell::new(h),
            s: Cell::new(s),
            v: Cell::new(v),
        });
        me.connect_drawing();
        me.connect_drag();
        me.sync();
        me
    }

    pub fn widget(&self) -> &gtk::Box {
        &self.root
    }

    /// Run `f` when the user presses "Pick from canvas" (after the picker is armed).
    pub fn connect_pick<F: Fn() + 'static>(self: &Rc<Self>, f: F) {
        let weak = Rc::downgrade(self);
        self.pick.connect_clicked(move |_| {
            if let Some(me) = weak.upgrade() {
                me.canvas.start_picking();
            }
            f();
        });
    }

    /// Follow the canvas's colour (it may have changed by picking). The hue is kept when the
    /// colour is grey or black, which have none of their own.
    pub fn sync(&self) {
        let rgb = self.canvas.tool_panel().color;
        if hsv_to_rgb(self.h.get(), self.s.get(), self.v.get()) != rgb {
            let (h, s, v) = rgb_to_hsv(rgb);
            if s > 0.0 && v > 0.0 {
                self.h.set(h);
            }
            self.s.set(s);
            self.v.set(v);
        }
        self.hex.set_text(&format!("#{:02X}{:02X}{:02X}", rgb.0, rgb.1, rgb.2));
        self.area.queue_draw();
    }

    fn connect_drawing(self: &Rc<Self>) {
        let me = Rc::downgrade(self);
        // The image only depends on the hue and the scale: repaint it only when they change.
        let cache: RefCell<Option<(i32, u64, cairo::ImageSurface)>> = RefCell::new(None);
        self.area.set_draw_func(move |a, cr, _, _| {
            let Some(me) = me.upgrade() else { return };
            let sf = a.scale_factor().max(1);
            let hue = me.h.get();
            let key = (hue * 4096.0).round() as u64;
            let mut cache = cache.borrow_mut();
            if !matches!(&*cache, Some((s, k, _)) if *s == sf && *k == key) {
                *cache = render(me.geo, sf, hue, None).map(|surf| (sf, key, surf));
            }
            if let Some((_, _, surf)) = &*cache {
                let _ = cr.set_source_surface(surf, 0.0, 0.0);
                let _ = cr.paint();
            }
            let (s, v) = (me.s.get(), me.v.get());
            marker(cr, me.geo.ring_point(hue), 7.5, hsv_to_rgb(hue, 1.0, 1.0));
            marker(cr, me.geo.point_of(hue, s, v), 7.0, hsv_to_rgb(hue, s, v));
        });
    }

    fn connect_drag(self: &Rc<Self>) {
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        let weak = Rc::downgrade(self);
        drag.connect_drag_begin(move |_, x, y| {
            if let Some(me) = weak.upgrade() {
                me.grab.set(if me.geo.on_ring((x, y)) { Grab::Ring } else { Grab::Triangle });
                me.drag_to((x, y));
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_update(move |g, dx, dy| {
            if let (Some(me), Some((sx, sy))) = (weak.upgrade(), g.start_point()) {
                me.drag_to((sx + dx, sy + dy));
            }
        });
        self.area.add_controller(drag);
    }

    fn drag_to(&self, p: P) {
        match self.grab.get() {
            Grab::Ring => self.h.set(self.geo.hue_at(p)),
            Grab::Triangle => {
                let (s, v) = self.geo.sv_at(self.h.get(), p);
                self.s.set(s);
                self.v.set(v);
            }
        }
        // The canvas will tell us it changed (and `sync` finds nothing left to do).
        self.canvas.set_color(hsv_to_rgb(self.h.get(), self.s.get(), self.v.get()));
        self.area.queue_draw();
    }
}

// ---- the popover ----------------------------------------------------------------------------

/// One popover with the picker in it, shown either from a widget (the dock's colour button)
/// or at a point (right click). It is re-attached to whichever place asks.
pub struct ColorPopover {
    popover: gtk::Popover,
    picker: Rc<Picker>,
}

impl ColorPopover {
    pub fn new(canvas: &InkCanvas) -> ColorPopover {
        let picker = Picker::new(canvas);
        let popover = gtk::Popover::new();
        popover.set_child(Some(picker.widget()));
        popover.set_autohide(true);
        popover.set_has_arrow(true);
        {
            let popover = popover.clone();
            picker.connect_pick(move || popover.popdown());
        }
        {
            // Back to drawing: the canvas gets the keyboard again.
            let canvas = canvas.clone();
            popover.connect_closed(move |_| {
                canvas.grab_focus();
            });
        }
        ColorPopover { popover, picker }
    }

    /// Open on `anchor`, on the `side` of it, pointing at `point` (anchor coordinates) if given.
    pub fn open(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, point: Option<P>) {
        let anchor: &gtk::Widget = anchor.upcast_ref();
        self.popover.popdown();
        if self.popover.parent().as_ref() != Some(anchor) {
            self.popover.unparent();
            self.popover.set_parent(anchor);
        }
        self.popover.set_position(side);
        let rect = point.map(|(x, y)| gdk::Rectangle::new(x as i32, y as i32, 1, 1));
        self.popover.set_pointing_to(rect.as_ref());
        self.picker.sync();
        self.popover.popup();
    }

    pub fn is_open(&self) -> bool {
        self.popover.is_visible()
    }

    /// Follow the canvas's colour while open.
    pub fn sync(&self) {
        if self.is_open() {
            self.picker.sync();
        }
    }

    /// Let go of the widget it hangs on (a popover must not outlive its parent).
    pub fn teardown(&self) {
        self.popover.popdown();
        if self.popover.parent().is_some() {
            self.popover.unparent();
        }
    }

    /// Run `f` whenever the popover closes (the dock may then leave).
    pub fn connect_closed<F: Fn() + 'static>(&self, f: F) {
        self.popover.connect_closed(move |_| f());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hsv_rgb_roundtrip_and_known_colours() {
        assert_eq!(hsv_to_rgb(0.0, 1.0, 1.0), (255, 0, 0));
        assert_eq!(hsv_to_rgb(1.0 / 3.0, 1.0, 1.0), (0, 255, 0));
        assert_eq!(hsv_to_rgb(2.0 / 3.0, 1.0, 1.0), (0, 0, 255));
        assert_eq!(hsv_to_rgb(0.5, 0.0, 1.0), (255, 255, 255));
        assert_eq!(hsv_to_rgb(0.9, 0.7, 0.0), (0, 0, 0));
        assert_eq!(hsv_to_rgb(1.25, 1.0, 1.0), hsv_to_rgb(0.25, 1.0, 1.0)); // hue wraps
        for r in (0..=255).step_by(15) {
            for g in (0..=255).step_by(15) {
                for b in (0..=255).step_by(15) {
                    let (h, s, v) = rgb_to_hsv((r as u8, g as u8, b as u8));
                    assert_eq!(hsv_to_rgb(h, s, v), (r as u8, g as u8, b as u8), "{r},{g},{b}");
                }
            }
        }
    }

    #[test]
    fn triangle_maps_colours_to_points_and_back() {
        let geo = Geo::new(WHEEL, RING);
        for hue in [0.0, 0.1, 0.5, 0.83] {
            // Corners: pure colour, white, black.
            let near = |p: P, q: P| (p.0 - q.0).hypot(p.1 - q.1) < 1e-6;
            let [pa, pb, pc] = geo.corners(hue);
            assert!(near(geo.point_of(hue, 1.0, 1.0), pa));
            assert!(near(geo.point_of(hue, 0.0, 1.0), pb));
            assert!(near(geo.point_of(hue, 0.5, 0.0), pc)); // any saturation at v = 0 is black
            for (s, v) in [(0.0, 1.0), (1.0, 1.0), (0.3, 0.8), (0.9, 0.2), (0.5, 0.5)] {
                let (s2, v2) = geo.sv_at(hue, geo.point_of(hue, s, v));
                assert!((s - s2).abs() < 1e-9 && (v - v2).abs() < 1e-9, "{hue} {s} {v}");
            }
            // Dragging far outside the triangle still gives a valid colour.
            let (s, v) = geo.sv_at(hue, (-500.0, 900.0));
            assert!((0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn ring_hits_and_hue_from_angle() {
        let geo = Geo::new(WHEEL, RING);
        let c = WHEEL / 2.0;
        assert!(geo.on_ring((c + (geo.ring_in + geo.ring_out) / 2.0, c)));
        assert!(!geo.on_ring((c, c)));
        assert!(geo.hue_at((c + 50.0, c)).abs() < 1e-9); // east = red
        assert!((geo.hue_at((c, c + 50.0)) - 0.25).abs() < 1e-9); // south, clockwise on screen
        assert!((geo.hue_at((c - 50.0, c)) - 0.5).abs() < 1e-9);
        // The hue marker sits where that hue is read back.
        for hue in [0.0, 0.2, 0.7] {
            assert!((geo.hue_at(geo.ring_point(hue)) - hue).abs() < 1e-9);
        }
    }
}
