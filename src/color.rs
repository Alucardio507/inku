//! Colour choice: a hue ring with a saturation/value triangle inside it, the usual minimal wheel.
//!
//! Pieces
//!   * `hsv_to_rgb` / `rgb_to_hsv` and `Geo` (where the ring and the triangle are, and the maths
//!     to go between a point and a colour) are plain functions, tested without a window.
//!   * `render` paints the wheel into a cairo surface pixel by pixel (cairo has no conic
//!     gradient). The same routine draws the picker and the small round icon on the dock.
//!   * `Picker` is the panel: the wheel, a "pick from canvas" button and the hex value.
//!   * `ColorPopover` shows a `Picker` in a panel inside the window (not a popover surface, which
//!     capped the frame rate). The same panel opens from the dock's colour
//!     button (growing out of it) or at the cursor (right click).
//!
//! As everywhere in the dock code, the canvas owns the colour. The picker only calls
//! `InkCanvas::set_color` and repaints itself from `InkCanvas::tool_panel()`. The one thing it
//! keeps is the hue, because a grey (or black) has no hue to get back from its RGB.

use crate::canvas::InkCanvas;
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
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

/// A blank ARGB32 surface for the wheel at display scale `sf`, and its side in device pixels.
fn blank(geo: Geo, sf: i32) -> Option<(cairo::ImageSurface, i32)> {
    let px = (geo.size * sf as f64).ceil() as i32;
    let surface = cairo::ImageSurface::create(cairo::Format::ARgb32, px, px).ok()?;
    surface.set_device_scale(sf as f64, sf as f64);
    Some((surface, px))
}

/// One pixel of a cairo ARGB32 surface: a native-endian 32-bit word, colours premultiplied.
fn put(data: &mut [u8], stride: usize, (x, y): (i32, i32), rgb: (f64, f64, f64), cover: f64) {
    let word = ((cover * 255.0).round() as u32) << 24
        | ((rgb.0 * cover).round() as u32) << 16
        | ((rgb.1 * cover).round() as u32) << 8
        | (rgb.2 * cover).round() as u32;
    let at = y as usize * stride + x as usize * 4;
    data[at..at + 4].copy_from_slice(&word.to_ne_bytes());
}

/// The hue ring. It never changes (only with the display scale), so it is drawn once and kept:
/// it is the expensive part (an angle and a colour conversion for every pixel).
fn ring_surface(geo: Geo, sf: i32) -> Option<cairo::ImageSurface> {
    let (mut surface, px) = blank(geo, sf)?;
    let stride = surface.stride() as usize;
    let (cx, cy) = geo.centre();
    {
        let mut data = surface.data().ok()?;
        for y in 0..px {
            for x in 0..px {
                let p = ((x as f64 + 0.5) / sf as f64, (y as f64 + 0.5) / sf as f64);
                let d = (p.0 - cx).hypot(p.1 - cy);
                if d < geo.ring_in - 1.0 || d > geo.ring_out + 1.0 {
                    continue; // cheap exit before any trigonometry
                }
                let cover = (d - geo.ring_in + 0.5).clamp(0.0, 1.0) * (geo.ring_out - d + 0.5).clamp(0.0, 1.0);
                if cover > 0.0 {
                    let c = hsv_to_rgb(geo.hue_at(p), 1.0, 1.0);
                    put(&mut data, stride, (x, y), (c.0 as f64, c.1 as f64, c.2 as f64), cover);
                }
            }
        }
    }
    Some(surface)
}

/// The triangle shaded for `hue`, drawn only inside its own bounding box (a fraction of the wheel).
fn triangle_surface(geo: Geo, sf: i32, hue: f64) -> Option<cairo::ImageSurface> {
    let (mut surface, px) = blank(geo, sf)?;
    let stride = surface.stride() as usize;
    let corners = geo.corners(hue);
    let pure = hsv_to_rgb(hue, 1.0, 1.0);
    let altitude = 1.5 * geo.tri_r; // distance from a corner to the opposite side
    let lo = |f: fn(&P) -> f64| corners.iter().map(f).fold(f64::MAX, f64::min);
    let hi = |f: fn(&P) -> f64| corners.iter().map(f).fold(f64::MIN, f64::max);
    let to_px = |v: f64, up: bool| {
        let d = v * sf as f64;
        (if up { d.ceil() + 2.0 } else { d.floor() - 2.0 }).clamp(0.0, px as f64) as i32
    };
    let (x0, x1) = (to_px(lo(|p| p.0), false), to_px(hi(|p| p.0), true));
    let (y0, y1) = (to_px(lo(|p| p.1), false), to_px(hi(|p| p.1), true));
    {
        let mut data = surface.data().ok()?;
        for y in y0..y1 {
            for x in x0..x1 {
                let p = ((x as f64 + 0.5) / sf as f64, (y as f64 + 0.5) / sf as f64);
                let (a, b, c) = geo.bary(hue, p);
                let cover = (a.min(b).min(c) * altitude + 0.5).clamp(0.0, 1.0);
                if cover <= 0.0 {
                    continue;
                }
                let (a, b) = (a.max(0.0), b.max(0.0));
                let n = a + b + c.max(0.0);
                let (a, b) = (a / n, b / n);
                let rgb = (
                    a * pure.0 as f64 + b * 255.0,
                    a * pure.1 as f64 + b * 255.0,
                    a * pure.2 as f64 + b * 255.0,
                );
                put(&mut data, stride, (x, y), rgb, cover);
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
    let geo = Geo::new(SIZE as f64, 6.5);
    // The ring is drawn once per display scale; only the triangle's fill follows the colour.
    let ring: RefCell<Option<(i32, cairo::ImageSurface)>> = RefCell::new(None);
    area.set_draw_func(move |a, cr, _, _| {
        let sf = a.scale_factor().max(1);
        let mut ring = ring.borrow_mut();
        if !matches!(&*ring, Some((s, _)) if *s == sf) {
            *ring = ring_surface(geo, sf).map(|surf| (sf, surf));
        }
        if let Some((_, surf)) = &*ring {
            let _ = cr.set_source_surface(surf, 0.0, 0.0);
            let _ = cr.paint();
        }
        let (r, g, b) = canvas.tool_panel().color;
        let [p0, p1, p2] = geo.corners(0.0);
        cr.new_path();
        cr.move_to(p0.0, p0.1);
        cr.line_to(p1.0, p1.1);
        cr.line_to(p2.0, p2.1);
        cr.close_path();
        cr.set_source_rgb(r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
        let _ = cr.fill();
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
    /// A colour change is waiting for the next frame (see `drag_to`).
    pending: Cell<bool>,
}

/// The wheel's images, kept between frames: the ring for a display scale, the triangle for a hue.
struct WheelImages {
    sf: i32,
    ring: Option<cairo::ImageSurface>,
    hue_key: u64,
    triangle: Option<cairo::ImageSurface>,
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
        // panel, wheel included) change size on every colour change.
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
            pending: Cell::new(false),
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
        // The ring depends only on the display scale and the triangle only on the hue (and
        // the scale): each is redrawn only when its own input changes.
        let cache: RefCell<Option<WheelImages>> = RefCell::new(None);
        self.area.set_draw_func(move |a, cr, _, _| {
            let Some(me) = me.upgrade() else { return };
            let sf = a.scale_factor().max(1);
            let hue = me.h.get();
            let key = (hue * 4096.0).round() as u64;
            let mut cache = cache.borrow_mut();
            if !matches!(&*cache, Some(c) if c.sf == sf) {
                *cache = Some(WheelImages { sf, ring: ring_surface(me.geo, sf), hue_key: u64::MAX, triangle: None });
            }
            if let Some(c) = cache.as_mut() {
                if c.hue_key != key {
                    c.triangle = triangle_surface(me.geo, sf, hue);
                    c.hue_key = key;
                }
                for surf in [&c.ring, &c.triangle].into_iter().flatten() {
                    let _ = cr.set_source_surface(surf, 0.0, 0.0);
                    let _ = cr.paint();
                }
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

    /// Follow the pointer: the wheel redraws at once, but the colour goes to the canvas (title,
    /// dock, ...) at most once per frame, however many pointer events arrive in between.
    fn drag_to(self: &Rc<Self>, p: P) {
        match self.grab.get() {
            Grab::Ring => self.h.set(self.geo.hue_at(p)),
            Grab::Triangle => {
                let (s, v) = self.geo.sv_at(self.h.get(), p);
                self.s.set(s);
                self.v.set(v);
            }
        }
        self.area.queue_draw();
        if !self.pending.replace(true) {
            let weak = Rc::downgrade(self);
            // (The canvas will tell us it changed; `sync` then finds nothing left to do.)
            let _ = self.area.add_tick_callback(move |_, _| {
                if let Some(me) = weak.upgrade() {
                    me.pending.set(false);
                    me.canvas.set_color(hsv_to_rgb(me.h.get(), me.s.get(), me.v.get()));
                }
                glib::ControlFlow::Break
            });
        }
    }
}

// ---- the popover ----------------------------------------------------------------------------

/// Where the wheel panel hangs: at a point of the overlay (right click) or beside a widget
/// (the dock's colour button).
enum Anchor {
    Point(P),
    Beside(gtk::Widget, gtk::PositionType),
}

/// The picker in a panel drawn *inside* the main window (an overlay child), shown either beside
/// a widget (the dock's colour button) or at a point (right click).
///
/// It is deliberately not a `gtk::Popover`: a popover is a surface of its own, and while one
/// is open the compositor paces the window by that surface's frame callbacks, which capped the
/// whole app (canvas included) at roughly 75-80 fps instead of the screen's refresh rate. An
/// overlay child is painted as part of the window's own frame, so nothing changes in the pacing.
pub struct ColorPopover {
    overlay: gtk::Overlay,
    panel: gtk::Box,
    picker: Rc<Picker>,
    anchor: RefCell<Option<Anchor>>,
    on_closed: RefCell<Vec<Box<dyn Fn()>>>,
}

/// Gap between the panel and what it hangs on, and least distance from the window's edge.
const GAP: i32 = 12;
const EDGE: i32 = 8;

impl ColorPopover {
    pub fn new(canvas: &InkCanvas, overlay: &gtk::Overlay) -> Rc<ColorPopover> {
        let picker = Picker::new(canvas);
        let panel = gtk::Box::new(gtk::Orientation::Vertical, 0);
        panel.add_css_class("ink-wheel");
        panel.set_halign(gtk::Align::Start);
        panel.set_valign(gtk::Align::Start);
        panel.append(picker.widget());
        panel.set_visible(false);
        overlay.add_overlay(&panel);

        let me = Rc::new(ColorPopover {
            overlay: overlay.clone(),
            panel,
            picker,
            anchor: RefCell::new(None),
            on_closed: RefCell::new(Vec::new()),
        });

        // Placement. (The dock's own handler answers for the dock and returns None for this
        // child, and the other way round.)
        {
            let weak = Rc::downgrade(&me);
            overlay.connect_get_child_position(move |ov, child| {
                let me = weak.upgrade()?;
                if child != me.panel.upcast_ref::<gtk::Widget>() {
                    return None;
                }
                Some(me.place(ov))
            });
        }

        // Click outside or Escape closes it. Capture phase, so it sees everything first; the
        // click is swallowed (as a popover's was) so it does not also start a stroke.
        let legacy = gtk::EventControllerLegacy::new();
        legacy.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let weak = Rc::downgrade(&me);
            legacy.connect_event(move |_, ev| {
                use gdk::EventType as E;
                let Some(me) = weak.upgrade() else { return glib::Propagation::Proceed };
                if !me.is_open() {
                    return glib::Propagation::Proceed;
                }
                match ev.event_type() {
                    E::ButtonPress | E::TouchBegin => {
                        let inside = ev.position().is_some_and(|(sx, sy)| me.contains_surface_point(sx, sy));
                        if inside {
                            glib::Propagation::Proceed
                        } else {
                            me.close();
                            glib::Propagation::Stop
                        }
                    }
                    E::KeyPress => {
                        let escape = ev.downcast_ref::<gdk::KeyEvent>().is_some_and(|k| k.keyval() == gdk::Key::Escape);
                        if escape {
                            me.close();
                            glib::Propagation::Stop
                        } else {
                            glib::Propagation::Proceed
                        }
                    }
                    _ => glib::Propagation::Proceed,
                }
            });
        }
        overlay.add_controller(legacy);

        // "Pick from canvas" closes the panel, like the popover did.
        {
            let weak = Rc::downgrade(&me);
            me.picker.connect_pick(move || {
                if let Some(me) = weak.upgrade() {
                    me.close();
                }
            });
        }
        me
    }

    /// The panel's rectangle in overlay coordinates.
    fn place(&self, ov: &gtk::Overlay) -> gdk::Rectangle {
        let (_, w, _, _) = self.panel.measure(gtk::Orientation::Horizontal, -1);
        let (_, h, _, _) = self.panel.measure(gtk::Orientation::Vertical, w);
        let (ow, oh) = (ov.width(), ov.height());
        let (x, y) = match &*self.anchor.borrow() {
            // Below the pointer, centred on it.
            Some(Anchor::Point((px, py))) => (*px as i32 - w / 2, *py as i32 + GAP),
            Some(Anchor::Beside(widget, side)) => {
                let b = widget.compute_bounds(ov).map_or((0, 0, 0, 0), |r| {
                    (r.x() as i32, r.y() as i32, r.width() as i32, r.height() as i32)
                });
                let cy = b.1 + b.3 / 2 - h / 2;
                let cx = b.0 + b.2 / 2 - w / 2;
                match side {
                    gtk::PositionType::Left => (b.0 - GAP - w, cy),
                    gtk::PositionType::Right => (b.0 + b.2 + GAP, cy),
                    gtk::PositionType::Top => (cx, b.1 - GAP - h),
                    _ => (cx, b.1 + b.3 + GAP),
                }
            }
            None => (EDGE, EDGE),
        };
        let x = x.clamp(EDGE, (ow - w - EDGE).max(EDGE));
        let y = y.clamp(EDGE, (oh - h - EDGE).max(EDGE));
        gdk::Rectangle::new(x, y, w, h)
    }

    /// Is the point (sx, sy), in surface coordinates (what GdkEvent reports), over the panel?
    #[allow(deprecated)] // translate_coordinates: deprecated in 4.12, still correct
    fn contains_surface_point(&self, sx: f64, sy: f64) -> bool {
        let Some(native) = self.overlay.native() else { return false };
        let (nx, ny) = native.surface_transform();
        let nw: &gtk::Widget = native.upcast_ref();
        let Some((x, y)) = nw.translate_coordinates(&self.overlay, sx - nx, sy - ny) else { return false };
        self.panel.compute_bounds(&self.overlay).is_some_and(|r| {
            let (x, y) = (x as f32, y as f32);
            x >= r.x() && x <= r.x() + r.width() && y >= r.y() && y <= r.y() + r.height()
        })
    }

    /// Open beside `anchor` on the `side` of it, or, with `point` (overlay coordinates), below
    /// that point of the overlay.
    pub fn open(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, point: Option<P>) {
        *self.anchor.borrow_mut() = Some(match point {
            Some(p) => Anchor::Point(p),
            None => Anchor::Beside(anchor.upcast_ref::<gtk::Widget>().clone(), side),
        });
        self.picker.sync();
        self.panel.set_visible(true);
        self.overlay.queue_allocate();
    }

    pub fn is_open(&self) -> bool {
        self.panel.is_visible()
    }

    /// Hide the panel (if shown), give the keyboard back to the canvas and tell the listeners.
    pub fn close(&self) {
        if !self.panel.is_visible() {
            return;
        }
        self.panel.set_visible(false);
        *self.anchor.borrow_mut() = None;
        self.picker.canvas.grab_focus();
        for f in self.on_closed.borrow().iter() {
            f();
        }
    }

    /// Follow the canvas's colour while open.
    pub fn sync(&self) {
        if self.is_open() {
            self.picker.sync();
        }
    }

    /// Before the window goes: take the panel out of the overlay.
    pub fn teardown(&self) {
        self.close();
        if self.panel.parent().is_some() {
            self.overlay.remove_overlay(&self.panel);
        }
    }

    /// Run `f` whenever the panel closes (the dock may then leave).
    pub fn connect_closed<F: Fn() + 'static>(&self, f: F) {
        self.on_closed.borrow_mut().push(Box::new(f));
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
