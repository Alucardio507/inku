//! The canvas: the picture being looked at, drawn as inku draws its own (`inku_render::scene`), and around it or under it
//! the wall of the others (`wall`), which moves, zooms and rolls with it, and lies in the same place under any
//! picture. The wheel over the wall scrolls that (as its bar does); elsewhere, or with Shift, it zooms, and with
//! Ctrl+Shift it rolls around the pointer; a drag moves the canvas, with Ctrl zooms it, with Shift rolls it; H
//! mirrors the pictures, each in its place; holding M shows only the values. A button may sit on the picture's corner
//! (`set_badge`). Behind it all is inku's living background (`inku_backdrop`), in the colours of the picture shown.

use crate::bricks::Frame;
use crate::wall::{Wall, EDGE, NOTCH};
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*, subclass::prelude::*};
use inku_backdrop::{Backdrop, Placement};
use inku_core::looking::{fit_zoom, pivot, readout, roll_wheel, zoom_wheel, Framing, HeldView, ViewDrag, FIT_MARGIN};
use inku_core::view::{View, MAX_ZOOM};
use inku_doc::LayerStack;
use inku_render::scene::{corner_radius, guarded, valued, Scene, Shown};
use inku_ui::notice::{card, Notice};
use inku_ui::theme;
use inku_ui::window::TITLEBAR_HEIGHT;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// How near a side the pointer shows its arrow, and a click there goes that way: this far, or this part of a
/// narrow view.
const SIDE: (f64, f64) = (110.0, 0.25);
/// A press that moves less than this (px) is a click.
const CLICK: f64 = 6.0;

/// The see-through title bar lies over this much of the window's top: a picture shown whole begins below it.
const TOP: f64 = TITLEBAR_HEIGHT as f64;
/// The part of the window's height a picture shown whole has, with the title: the rest is the wall's.
pub const SHARE: f64 = 0.63;
/// Between a picture as high as its part and the wall.
const APART: f64 = 14.0;
/// With the wall around the picture: the least its sides must have (pixels), else it is only under it; and how large its
/// place is at least for a small picture, of what it could be.
const BESIDE: f32 = 1.4 * crate::bricks::LEAST;
const SMALL: f64 = 0.75;
/// The wall's width, of the window's height (whatever the picture is, so that another one leaves it as it is); how
/// far below that it may be left as it was, and the steps it changes in, in a window being resized; and the least
/// it is (pixels), if the window is as wide.
const WIDE: f64 = 1.6;
const KEEP: f64 = 0.9;
const WIDE_STEP: f64 = 40.0;
const NARROWEST: f64 = 6.0 * crate::bricks::LEAST as f64;
/// At the window's left and right side this much (pixels; of a narrow window this part) is never the wall's, and there the
/// wheel always zooms: without a key, however large the wall is seen.
const MARGIN: (f64, f64) = (56.0, 0.1);
/// The wheel zooms out this much farther than until all is in sight, and may leave this part of the window empty at a
/// side beyond which there is more.
const FARTHER: f64 = 0.65;
const SLACK: f64 = 0.2;
/// How much of the room beside a wall seen smaller it takes (0: none, 1: all).
const SPREAD: f64 = 0.6;
/// While the pointer stays where it is (within these pixels) the wheel goes on with what it began, as things move under
/// it: zooming for this long after the last notch (microseconds), scrolling for as long as the wall is there.
const STAYS: f64 = 6.0;
const PAUSE: i64 = 350_000;
/// The least part in sight of a picture (or of the window, if that is less) for the view on it to be kept.
const IN_SIGHT: f64 = 0.25;

/// A picture read whole: a drawing's layers, or one layer.
pub type Picture = Rc<RefCell<LayerStack>>;

pub struct State {
    picture: Option<Picture>,
    scene: Scene,
    /// The living background, unless it is switched off; and what gives it its colours while there is no picture.
    backdrop: Option<Backdrop>,
    blank: LayerStack,
    /// The picture has been drawn whole since it came; until then the one before it, `last`, stays.
    drawn: bool,
    last: Option<gsk::RenderNode>,
    /// Something changed since the last frame drawn (only that frame knows which tiles are missing).
    stale: bool,
    /// The GPU was lost, and the picture has been drawn again without it.
    lost: bool,
    /// The widget's size.
    window: (i32, i32),
    view: View,
    /// (Its `size` is the picture's part of the window, see `rest`.)
    framing: Framing,
    /// The zoom when the view last stood still, of that of the picture shown whole: the wall is laid out for it.
    calm: f64,
    /// Where the pointer was when the wheel began to scroll the wall (true) or to zoom, and when it was last turned.
    wheel: Option<((f64, f64), bool, i64)>,
    /// The wall is around the picture, if there is room, not only under it.
    around: bool,
    /// (`Wall::set_page`)
    page: (i32, i32),
    /// Where the pointer is, while it is over the widget.
    pointer: Option<(f64, f64)>,
    on_wall: bool,
    drag: Option<ViewDrag>,
    values: HeldView,
    notice: Notice,
    /// There is a picture to go to: before this one, after it.
    beside: [bool; 2],
    /// The arrows at the left and the right side, coming and going.
    arrows: [HeldView; 2],
}

impl State {
    /// The picture's size (without one: that of the place it would have).
    fn size(&self) -> (f64, f64) {
        let none = ((self.window.0 as f64).max(1.0), (self.window.1 as f64 * SHARE).max(1.0));
        self.picture.as_ref().map_or(none, |p| (p.borrow().width() as f64, p.borrow().height() as f64))
    }

    /// The ring the wall is around a picture, if there is room for its sides.
    fn ring(&self) -> Option<Frame> {
        let frame = Frame::new((self.wide() as i32 as f32, self.high() as i32 as f32), EDGE);
        (self.around && frame.beside() >= BESIDE).then_some(frame)
    }

    /// The room the picture has in it.
    fn within(&self) -> Option<(i32, i32)> {
        let ((w, h), zoom) = (self.size(), self.ring()?.zoom(self.size(), APART));
        Some(((w * zoom + 2.0 * FIT_MARGIN).round() as i32, (h * zoom + 2.0 * FIT_MARGIN).round() as i32))
    }

    /// The picture shown whole: its zoom, and the part of the window it is in the middle of, at the top.
    fn rest(&self) -> (f64, (i32, i32)) {
        let (w, h) = self.window;
        let high = if self.ring().is_some() { h as f64 } else { h as f64 * SHARE };
        let room = self.within().map_or((w as f64, high - TOP), |room| (room.0 as f64, room.1 as f64));
        let most = fit_zoom(room, self.size(), (1.0, 0.0));
        let zoom = (if most >= 1.0 { most.floor() } else { most }).clamp(self.view.min_zoom, MAX_ZOOM);
        (zoom, (w, high as i32))
    }

    /// (`rest`) For the `framing`, which hears of its room.
    fn part(&mut self) -> (i32, i32) {
        self.framing.within = self.within();
        self.rest().1
    }

    fn fit(&mut self) {
        let (picture, size) = (self.size(), self.part());
        self.framing.fit(&mut self.view, picture, size);
    }

    /// From the middle of the picture down to where the wall begins, in the wall's pixels: the same for every picture.
    fn drop(&self) -> f64 {
        if self.ring().is_some() { -self.above() } else { self.above() + APART }
    }

    /// The `ring` around the picture there is.
    fn ring_now(&self) -> Option<Frame> {
        let (ring, (w, h)) = (self.ring()?, self.size());
        let zoom = self.rest().0.max(ring.zoom((w, h), APART) * SMALL);
        let long = |long: f64| (long * zoom + 2.0 * APART).round() as f32;
        Some(ring.around((long(w), long(h))))
    }

    /// How high the window is for the ring.
    fn high(&self) -> f64 {
        self.window.1 as f64 - TOP - 2.0 * FIT_MARGIN
    }

    /// From the middle of the picture up to the top, or down to the end, of the place it has (with the ring).
    fn above(&self) -> f64 {
        if self.ring().is_some() { self.high().floor() * 0.5 } else { (self.rest().1.1 as f64 - TOP) * 0.5 - FIT_MARGIN }
    }

    fn margin(&self) -> f64 {
        MARGIN.0.min(self.window.0 as f64 * MARGIN.1)
    }

    /// How wide the wall is when the picture is shown whole.
    fn wide(&self) -> f64 {
        (self.window.1 as f64 * WIDE).max(NARROWEST).min(self.window.0 as f64 - 2.0 * self.margin())
    }

    /// Lay the wall out: wider when it is seen smaller, once the view stands still.
    fn lay_wall(&mut self, wall: &Wall) {
        if !self.view.gliding() && self.drag.is_none() {
            self.calm = self.view.zoom / self.rest().0;
        }
        if let Some(ring) = self.ring_now() {
            self.page = (self.wide() as i32, self.high() as i32);
            return wall.set_page(self.page, Some(ring));
        }
        let more = self.calm.clamp(0.1, 1.0).powf(-SPREAD);
        let (w, h) = ((self.window.0 as f64 - 2.0 * self.margin()) * more, self.window.1 as f64);
        let (was, wide) = (self.page.0 as f64, self.wide() * more);
        let stays = was <= w && (wide * KEEP..=wide / KEEP).contains(&was);
        let wide = if stays { was } else { (wide / WIDE_STEP).floor().max(1.0) * WIDE_STEP };
        self.page = (wide.min(w) as i32, (h - self.rest().1.1 as f64 + FIT_MARGIN - APART) as i32);
        wall.set_page(self.page, None);
    }

    /// The canvas was zoomed out from `shown` around `at`: not much farther than until all is in sight, and not all of it far
    /// out of the window.
    fn hold(&mut self, shown: View, at: (f64, f64), wall: &Wall) {
        let rest = self.rest();
        let over = self.above();
        let window = (self.window.0 as f64, self.window.1 as f64 - TOP);
        let all = (self.wide().max(self.size().0 * rest.0), (over + self.drop() + wall.height()).max(2.0 * over));
        let least = rest.0 * fit_zoom(window, all, (1.0, 0.0)).min(1.0) * FARTHER;
        self.view.settle();
        self.view.min_zoom = self.view.min_zoom.min(least);
        if self.view.angle == 0.0 {
            let (x, y) = self.view.to_canvas(at.0, at.1);
            if self.view.zoom < least {
                self.view.zoom = least;
                let was = shown.target();
                if (was.zoom / least - 1.0).abs() < 1e-6 {
                    self.view.set_offset(was.ox, was.oy); // (as far out as it goes: not a pixel aside)
                } else {
                    self.view.pin(x, y, at.0, at.1);
                }
            }
            let (cw, ch) = self.size();
            let k = self.view.zoom / rest.0;
            let (x, y) = self.view.to_screen(cw * 0.5, ch * 0.5);
            let side = |from: f64, long: f64, window: f64| {
                // (What fits stays inside, somewhere about the middle.)
                let (first, room) = (FIT_MARGIN, window - 2.0 * FIT_MARGIN - long);
                let loose = (-room).min(window * SLACK);
                if room >= 0.0 { from.clamp(first + room * 0.25, first + room * 0.75) } else { from.clamp(first + room - loose, first + loose) }
            };
            let long = all.0 * k * if self.ring().is_some() { 1.0 } else { k.clamp(0.1, 1.0).powf(-SPREAD) }; // (as wide as the wall will be then)
            let (left, top) = (x - long * 0.5, y - over * k);
            let (to_x, to_y) = (side(left, long, window.0), side(top - TOP, all.1 * k, window.1) + TOP);
            self.view.set_offset(self.view.ox + to_x - left, self.view.oy + to_y - top);
        }
        self.view.glide_from(shown);
    }

    /// Where the picture's middle is in the window, as parts of that, and the zoom, of that of the picture shown whole.
    fn stand(&self) -> ((f64, f64), f64) {
        let (cw, ch) = self.size();
        let (x, y) = self.view.to_screen(cw * 0.5, ch * 0.5);
        ((x / self.window.0.max(1) as f64, y / self.window.1.max(1) as f64), self.view.zoom / self.rest().0)
    }

    /// Look at the picture there is now, in the window there is now, from where `stand` was.
    fn stand_at(&mut self, ((x, y), k): ((f64, f64), f64)) {
        let (cw, ch) = self.size();
        self.view.zoom = self.rest().0 * k;
        self.view.min_zoom = self.view.min_zoom.min(self.view.zoom);
        self.view.pin(cw * 0.5, ch * 0.5, x * self.window.0 as f64, y * self.window.1 as f64);
    }

    /// Another picture in the place of this one, looked at from the same place: nothing around it moves. If it would
    /// hardly be seen from there, the view glides back to all of it (true).
    fn replace(&mut self, picture: Option<Picture>) -> bool {
        self.view.settle();
        let stand = self.stand();
        self.picture = picture;
        let (cw, ch) = self.size();
        self.view.set_canvas(cw, ch);
        if self.framing.fitted || !self.framing.ready {
            self.fit();
            return false;
        }
        self.stand_at(stand);
        let ((w, h), zoom) = ((self.window.0 as f64, self.window.1 as f64), self.view.zoom);
        let (x, y) = self.view.to_screen(cw * 0.5, ch * 0.5);
        let seen = |at: f64, long: f64, window: f64| ((at + long * 0.5).min(window) - (at - long * 0.5).max(0.0)).max(0.0) / long.min(window);
        if seen(x, cw * zoom, w) * seen(y, ch * zoom, h) >= IN_SIGHT {
            return false;
        }
        let (size, part) = (self.size(), self.part());
        self.framing.reset(&mut self.view, size, part);
        true
    }

    /// Where the wall lies: its top left corner on screen, and how large one of its pixels is there. It hangs
    /// under the picture's part of the window, as wide as its page when the picture is shown whole. (A mirror folds the picture in
    /// its place, not the wall.)
    fn wall(&self) -> ((f64, f64), f64) {
        let ((cw, ch), k) = (self.size(), self.view.zoom / self.rest().0);
        let k = if (k - 1.0).abs() < 0.005 { 1.0 } else { k }; // (the picture fits its part to a pixel)
        let middle = self.view.to_screen(cw * 0.5, ch * 0.5);
        let (c, s) = self.view.cos_sin();
        let (x, y) = (-self.page.0 as f64 * 0.5 * k, self.drop() * k);
        let at = (middle.0 + c * x - s * y, middle.1 + s * x + c * y);
        // (On whole pixels while nothing moves.)
        let still = self.view.is_axis_aligned() && !self.view.gliding();
        (if still { (at.0.round(), at.1.round()) } else { at }, k)
    }

    /// From where to where the wall is in the window, in its own pixels.
    fn wall_seen(&self) -> (f32, f32) {
        let ((x, y), k) = self.wall();
        let ((c, s), (w, h)) = (self.view.cos_sin(), (self.window.0 as f64, self.window.1 as f64));
        let down = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].map(|(px, py)| (c * (py - y) - s * (px - x)) / k);
        let (from, to) = down.iter().fold((f64::MAX, f64::MIN), |(a, b), d| (a.min(*d), b.max(*d)));
        (from.max(0.0) as f32, to.max(0.0) as f32)
    }

    /// From where to where in the window the picture is, between the sides of the wall.
    fn stage(&self) -> (f64, f64) {
        let w = self.window.0 as f64;
        let Some(ring) = self.ring_now() else { return (0.0, w) };
        let (((x, _), k), half) = (self.stand(), ring.hole().w as f64 * 0.5 - APART);
        ((x * w - half * k).clamp(0.0, w), (x * w + half * k).clamp(0.0, w))
    }

    /// The middle of something this large that sits on the picture's upper right corner (rolled: on its edge, that way), or where
    /// the window ends before that.
    fn corner(&self, (w, h): (f64, f64)) -> (f64, f64) {
        let ((cw, ch), (c, s)) = (self.size(), self.view.cos_sin());
        let (right, up) = (cw * c.abs() + ch * s.abs(), cw * s.abs() + ch * c.abs());
        // (That way in the picture's own axes: as far as its nearer edge.)
        let (x, y) = (c * right - s * up, s * right + c * up);
        let far = (cw / x.abs().max(1e-9)).min(ch / y.abs().max(1e-9)) * 0.5 * self.view.zoom;
        let (mx, my) = self.view.to_screen(cw * 0.5, ch * 0.5);
        let inside = |at: f64, from: f64, to: f64| at.min(to).max(from);
        let (w, h) = (w * 0.5 + FIT_MARGIN, h * 0.5);
        (inside(mx + right * far, w, self.window.0 as f64 - w), inside(my - up * far, TOP + h, self.window.1 as f64 - h - FIT_MARGIN))
    }

    /// The side a point is at, if there is a picture that way: 0 left, 1 right.
    fn side(&self, x: f64) -> Option<usize> {
        let (from, to) = self.stage();
        let near = SIDE.0.min((to - from) * SIDE.1);
        (0..2).find(|&i| self.beside[i] && (if i == 0 { x - from } else { to - x }) < near)
    }

    /// Show the arrow the pointer is near to.
    fn point(&mut self) {
        let side = self.pointer.filter(|_| self.drag.is_none() && !self.on_wall).and_then(|(x, _)| self.side(x));
        (0..2).for_each(|i| self.arrows[i].held = side == Some(i));
    }

    fn draw_arrows(&self, snap: &gtk::Snapshot) {
        const ROUND: f32 = 44.0;
        let ((from, to), h) = (self.stage(), self.framing.size.1 as f32);
        for (i, arrow) in self.arrows.iter().enumerate().filter(|(_, a)| a.level > 0.0) {
            let (way, in_) = (if i == 0 { -1.0 } else { 1.0 }, 14.0 - (1.0 - arrow.level) * 8.0);
            let x = if i == 0 { from as f32 + in_ } else { to as f32 - in_ - ROUND };
            let y = (h - ROUND) * 0.5;
            snap.push_opacity(arrow.level as f64);
            card(snap, graphene::Rect::new(x, y, ROUND, ROUND), ROUND * 0.5);
            let (x, y) = (x + ROUND * 0.5, y + ROUND * 0.5);
            let path = gsk::PathBuilder::new();
            path.move_to(x - 3.5 * way, y - 8.0);
            path.line_to(x + 4.5 * way, y);
            path.line_to(x - 3.5 * way, y + 8.0);
            let stroke = gsk::Stroke::new(2.5);
            stroke.set_line_cap(gsk::LineCap::Round);
            stroke.set_line_join(gsk::LineJoin::Round);
            snap.append_stroke(&path.to_path(), &stroke, &theme::rgba(theme::now().text, 1.0));
            snap.pop();
        }
    }

    /// Where the picture is, for the background's glow and all that comes from under it. `rings`: with the ring around it, as one.
    fn placement(&self, rings: bool) -> Placement {
        let (v, (cw, ch)) = (&self.view, self.size());
        // (With the ring in the wall's pixels, which stay what they are with another picture.)
        let ring = self.ring_now().filter(|_| rings).map(|ring| ring.bounds());
        let (unit, (w, h)) = ring.map_or((1.0, (cw, ch)), |all| (self.rest().0, (all.w as f64, all.h as f64)));
        let (o, x, y) = (v.to_canvas(0.0, 0.0), v.to_canvas(1.0, 0.0), v.to_canvas(0.0, 1.0));
        let part = |a: f64| (a * unit) as f32;
        let zoom = v.zoom / unit;
        Placement {
            size: (self.window.0 as f32, self.window.1 as f32),
            scale: v.dpi,
            to_canvas: ([part(x.0 - o.0), part(x.1 - o.1), part(y.0 - o.0), part(y.1 - o.1)], [part(o.0 - cw * 0.5) + w as f32 * 0.5, part(o.1 - ch * 0.5) + h as f32 * 0.5]),
            zoom: zoom as f32,
            canvas: (w as f32, h as f32),
            radius: if ring.is_some() { crate::wall::ROUND * zoom as f32 } else { corner_radius(v, (cw, ch)) as f32 },
            pointer: self.pointer.filter(|_| self.drag.is_none()).map(|(x, y)| (x as f32, y as f32)),
            pressed: false,
            presses: 0,
        }
    }

    /// The living background's picture for the frame of this time.
    fn draw_backdrop(&mut self, snap: &gtk::Snapshot, now: i64, rings: bool) {
        let place = self.placement(rings);
        let Some(backdrop) = &mut self.backdrop else { return };
        let picture = self.picture.as_ref().map(|p| p.borrow());
        backdrop.step(now, &place, self.drag.is_some(), picture.as_deref().unwrap_or(&self.blank));
        valued(snap, self.values.level, || {
            backdrop.append(snap, &graphene::Rect::new(0.0, 0.0, place.size.0, place.size.1));
        });
    }

    /// The picture as the camera sees it.
    fn draw(&mut self, snap: &gtk::Snapshot) {
        let Some(picture) = &self.picture else { return };
        let shown = Shown {
            view: self.view,
            region: (0.0, 0.0, self.window.0 as f32, self.window.1 as f32),
            // (White paper under a see-through picture, as inku shows a drawing elsewhere: black lines on
            // nothing would not be seen on a dark window.)
            fill: (1.0, 1.0, 1.0),
            checker: 0.0,
            behind: (theme::now().ground, self.backdrop.as_ref().and_then(Backdrop::texture)),
            live: &[],
            floating: None,
        };
        valued(snap, self.values.level, || self.scene.draw(snap, &mut picture.borrow_mut(), &shown));
    }
}

mod imp {
    use super::*;

    pub struct PictureView {
        pub wall: Wall,
        /// (`set_badge`)
        pub badge: RefCell<Option<gtk::Widget>>,
        pub state: RefCell<State>,
        /// The frame clock is asked for frames (while something glides or fades).
        pub ticking: Cell<bool>,
        /// And for the living background, which goes on.
        pub living: Cell<bool>,
        /// What this window's frames take.
        pub frames: inku_diag::perf::Frames,
        pub on_side: RefCell<Option<Box<dyn Fn(isize)>>>,
        pub on_view: RefCell<Option<Box<dyn Fn()>>>,
        pub on_hover: RefCell<Option<Box<dyn Fn(Option<String>)>>>,
        /// The name of the picture of the wall the pointer is on (not of the chosen one, which the title is about).
        pub hovered: RefCell<Option<String>>,
    }

    impl Default for PictureView {
        fn default() -> Self {
            let state = State {
                picture: None,
                scene: Scene::default(),
                backdrop: None,
                blank: LayerStack::new(1, 1),
                drawn: false,
                last: None,
                stale: false,
                lost: false,
                view: View::new(1.0, 1.0),
                window: (0, 0),
                framing: Framing::whole_steps().below(TOP),
                calm: 1.0,
                wheel: None,
                around: true,
                page: (0, 0),
                pointer: None,
                on_wall: false,
                drag: None,
                values: HeldView::default(),
                notice: Notice::default(),
                beside: [false; 2],
                arrows: Default::default(),
            };
            PictureView { wall: Wall::default(), badge: RefCell::default(), on_hover: RefCell::default(), hovered: RefCell::default(), state: RefCell::new(state), ticking: Cell::new(false), living: Cell::new(false), frames: Default::default(), on_side: RefCell::default(), on_view: RefCell::default() }
        }
    }

    #[glib::object_subclass]
    impl ObjectSubclass for PictureView {
        const NAME: &'static str = "InkuPictureView";
        type Type = super::PictureView;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for PictureView {
        fn constructed(&self) {
            self.parent_constructed();
            let obj = self.obj();
            obj.set_overflow(gtk::Overflow::Hidden);
            obj.set_hexpand(true);
            obj.set_vexpand(true);
            self.wall.set_parent(&*obj);
            self.wall.connect_still(glib::clone!(#[weak] obj, move || obj.change(|_| {})));
            obj.listen();
            theme::redraw_with(&*obj);
        }

        fn dispose(&self) {
            self.wall.unparent();
            if let Some(badge) = self.badge.take() {
                badge.unparent();
            }
        }
    }

    impl WidgetImpl for PictureView {
        fn measure(&self, orientation: gtk::Orientation, _: i32) -> (i32, i32, i32, i32) {
            self.wall.measure(orientation, -1); // (GTK wants to be asked before it is placed)
            (240, 400, -1, -1)
        }

        /// Also after every move of the canvas: the wall moves with it.
        fn size_allocate(&self, w: i32, h: i32, _: i32) {
            let st = &mut *self.state.borrow_mut();
            if st.window != (w, h) {
                let moved = (st.framing.ready && !st.framing.fitted).then(|| {
                    st.view.settle();
                    st.stand()
                });
                st.window = (w, h);
                let (picture, size) = (st.size(), st.part());
                st.framing.follow(&mut st.view, picture, size);
                if let Some(stand) = moved {
                    st.stand_at(stand);
                }
                // (The zoom said is the window's share. Not from in here: a label changed now is laid out late.)
                glib::idle_add_local_once(glib::clone!(#[weak(rename_to = w)] self.obj(), move || w.change(|_| {})));
            }
            st.lay_wall(&self.wall);
            let ((x, y), k) = st.wall();
            let place = gsk::Transform::new().translate(&graphene::Point::new(x as f32, y as f32)).rotate(st.view.angle as f32).scale(k as f32, k as f32);
            // (As tall as any wall: what is not in the window is not drawn.)
            self.wall.allocate(st.page.0, 1 << 20, -1, Some(place));
            if let Some(badge) = self.badge.borrow().as_ref().filter(|b| b.should_layout()) {
                let (bw, bh) = (badge.measure(gtk::Orientation::Horizontal, -1).1, badge.measure(gtk::Orientation::Vertical, -1).1);
                let (x, y) = st.corner((bw as f64, bh as f64));
                let at = graphene::Point::new((x - bw as f64 * 0.5).round() as f32, (y - bh as f64 * 0.5).round() as f32);
                badge.allocate(bw, bh, -1, Some(gsk::Transform::new().translate(&at)));
            }
            self.wall.place(st.wall_seen(), (st.view.dpi * k) as f32, (st.view.flip_x, st.view.flip_y), st.values.level);
        }

        fn snapshot(&self, snap: &gtk::Snapshot) {
            let _time = self.frames.draw_timer();
            let dpi = self.obj().native().and_then(|n| n.surface()).map_or(1.0, |s| s.scale()).max(1.0);
            let mut st = self.state.borrow_mut();
            st.view.dpi = dpi;
            st.stale = false;
            // (First: what the GPU does for it goes along with the canvas's frame.)
            let size = (st.window.0 as f32, st.window.1 as f32);
            let ((x, y), k) = st.wall();
            let (c, s) = st.view.cos_sin();
            let wall = self.wall.picture(size, dpi as f32, |wx, wy| (x + (c * wx - s * wy) * k, y + (s * wx + c * wy) * k));
            let time = self.obj().frame_clock().map_or_else(glib::monotonic_time, |c| inku_ui::pacing::frame_time(&c));
            st.draw_backdrop(snap, time, self.wall.rings());
            let now = gtk::Snapshot::new();
            guarded(|| st.draw(&now));
            st.drawn |= st.scene.holes == 0;
            if st.drawn || st.last.is_none() {
                st.last = now.to_node();
            }
            self.wall.drawn();
            if let Some(backdrop) = &mut st.backdrop {
                backdrop.flush(); // (last: if nothing above took it along)
            }
            if let Some(node) = &st.last {
                snap.append_node(node);
            }
            if let Some(wall) = wall {
                let area = graphene::Rect::new(0.0, 0.0, wall.width() as f32 / dpi as f32, wall.height() as f32 / dpi as f32);
                valued(snap, st.values.level, || snap.append_texture(&wall, &area));
            }
            self.obj().snapshot_child(&self.wall, snap); // (also when it is drawn already: GTK then hears of its next change)
            st.draw_arrows(snap);
            if let Some(badge) = self.badge.borrow().as_ref() {
                self.obj().snapshot_child(badge, snap);
            }
            if st.notice.showing() {
                st.notice.draw(snap, &self.obj().create_pango_layout(None), st.framing.size); // (over the picture)
            }
        }
    }
}

glib::wrapper! {
    pub struct PictureView(ObjectSubclass<imp::PictureView>) @extends gtk::Widget, @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for PictureView {
    fn default() -> Self {
        glib::Object::new()
    }
}

impl PictureView {
    pub fn frames(&self) -> inku_diag::perf::Frames {
        self.imp().frames.clone()
    }

    /// Show this picture, from where the one before it was looked at (see `State::replace`).
    pub fn set_picture(&self, picture: Option<Picture>) {
        let mut moved = false;
        self.change(|st| {
            moved = st.replace(picture);
            st.scene.tiles.clear();
            st.drawn = false;
            if st.picture.is_none() {
                st.last = None;
            }
            st.drag = None;
        });
        if moved {
            self.wall().reveal();
        }
    }

    /// Home: upright, the whole picture.
    pub fn reset(&self) {
        self.change(|st| {
            let (picture, size) = (st.size(), st.part());
            st.framing.reset(&mut st.view, picture, size);
        });
    }

    /// The wall around the picture, or only under it. False: the window is too narrow for the sides, so it is under it.
    pub fn set_around(&self, around: bool) -> bool {
        self.change(|st| st.around = around);
        self.reset();
        self.imp().state.borrow().ring().is_some() == around
    }

    pub fn around(&self) -> bool {
        self.imp().state.borrow().around
    }

    /// Is it around it now?
    pub fn is_around(&self) -> bool {
        self.imp().state.borrow().ring().is_some()
    }

    /// The pictures are mirrored left-right.
    pub fn mirrored(&self) -> bool {
        self.imp().state.borrow().view.flip_x
    }

    /// This sits on the picture's upper right corner, wherever that goes.
    pub fn set_badge(&self, badge: &impl IsA<gtk::Widget>) {
        badge.set_parent(self);
        self.imp().badge.replace(Some(badge.clone().upcast()));
    }

    /// This point of the canvas is on the badge: nothing under it is meant.
    fn on_badge(&self, (x, y): (f64, f64)) -> bool {
        let badge = self.imp().badge.borrow();
        badge.as_ref().filter(|b| b.is_mapped()).and_then(|b| b.compute_bounds(self)).is_some_and(|b| b.contains_point(&graphene::Point::new(x as f32, y as f32)))
    }

    /// How much of the view there is below the picture's place.
    pub fn below(&self) -> i32 {
        let st = self.imp().state.borrow();
        st.window.1 - st.rest().1.1
    }

    /// Mirror left-right (`horizontal`) or top-bottom, around the pointer when it is over the picture.
    pub fn flip(&self, horizontal: bool) {
        self.change(|st| {
            if st.drag.is_none() {
                let (px, py) = pivot(&st.view, st.pointer, st.size());
                st.view.toggle_flip(horizontal, px, py);
                if st.framing.fitted {
                    st.fit(); // (folded over the pointer it would hang out of the window)
                }
            }
        });
    }

    /// Where the view on the picture stands, for the title.
    pub fn readout(&self) -> Option<String> {
        let st = self.imp().state.borrow();
        let (w, h) = st.size();
        st.picture.as_ref().map(|_| readout(&st.view, (w, h), st.framing.room()))
    }

    /// `f` is called when the readout may have changed.
    pub fn connect_view(&self, f: impl Fn() + 'static) {
        self.imp().on_view.replace(Some(Box::new(f)));
    }

    fn tell(&self) {
        if let Some(f) = self.imp().on_view.borrow().as_ref() {
            f();
        }
    }

    /// The living background, or a plain one.
    pub fn set_living(&self, on: bool) {
        self.change(|st| {
            if st.backdrop.is_some() != on {
                st.backdrop = on.then(Backdrop::new);
            }
        });
        self.live_on();
    }

    /// Have the living background move for as long as anyone looks here: the window has the focus or the pointer, or it
    /// goes on without them if inku's does. (Else no frame is drawn for it: beside inku it costs nothing.)
    pub fn live_on(&self) {
        if self.imp().living.replace(true) {
            return;
        }
        self.add_tick_callback(|w, clock| {
            let now = inku_ui::pacing::frame_time(clock);
            let (on, colours, inside, busy) = {
                let st = w.imp().state.borrow();
                let on = st.backdrop.as_ref().filter(|b| b.running());
                (on.is_some(), on.and_then(Backdrop::theme), st.pointer.is_some(), st.drag.is_some())
            };
            let window = w.root().and_downcast::<gtk::Window>();
            let looked_at = window.is_some_and(|win| win.is_active() || inside || inku_settings::animate_unfocused() && !win.is_suspended());
            if looked_at || !on {
                theme::follow(now, colours, on && busy, false); // (new colours are a new frame too)
            }
            if on && looked_at {
                w.queue_draw();
                return glib::ControlFlow::Continue;
            }
            w.imp().living.set(false);
            glib::ControlFlow::Break
        });
    }

    /// Once a second: give memory back when the card or the machine runs short, go on without a lost GPU.
    pub fn tend(&self) {
        let again = {
            let st = &mut *self.imp().state.borrow_mut();
            if let Some(backdrop) = &mut st.backdrop {
                backdrop.rest(glib::monotonic_time());
            }
            let lost = inku_gpu::device_lost() && !std::mem::replace(&mut st.lost, true);
            lost | st.picture.as_ref().is_some_and(|p| st.scene.tiles.relieve_memory(&p.borrow()))
        };
        if again {
            self.change(|_| {});
        }
        self.live_on(); // (the pointer or the focus may be back)
    }

    /// Only the values, fading in and out.
    pub fn set_values(&self, on: bool) {
        self.change(|st| st.values.held = on);
    }

    /// A short message over the picture.
    pub fn notice(&self, text: &str) {
        self.change(|st| st.notice.say(text));
    }

    /// `f` is called for a click at the left side (-1) or the right one (1).
    pub fn connect_side(&self, f: impl Fn(isize) + 'static) {
        self.imp().on_side.replace(Some(Box::new(f)));
    }

    /// Whether there is a picture before this one and after it: only then has that side an arrow.
    pub fn set_beside(&self, beside: [bool; 2]) {
        self.change(|st| {
            st.beside = beside;
            st.point();
        });
        self.show_cursor();
    }

    /// The wall of the pictures to choose from.
    pub fn wall(&self) -> &Wall {
        &self.imp().wall
    }

    /// `f` is called with the name of the picture of the wall the pointer comes to (None: it left).
    pub fn connect_hover(&self, f: impl Fn(Option<String>) + 'static) {
        self.imp().on_hover.replace(Some(Box::new(f)));
    }

    /// This point of the canvas on the wall, if that is there.
    fn on_wall(&self, (x, y): (f64, f64)) -> Option<(f32, f32)> {
        if self.on_badge((x, y)) {
            return None;
        }
        let p = self.compute_point(self.wall(), &graphene::Point::new(x as f32, y as f32))?;
        self.wall().covers(p.x(), p.y()).then_some((p.x(), p.y()))
    }

    /// The wheel is turned, with no key held: does that scroll the wall? If the pointer is on it.
    fn wheel_scrolls(&self) -> bool {
        let (pointer, wheel, sides) = {
            let st = self.imp().state.borrow();
            (st.pointer, st.wheel, st.margin()..st.window.0 as f64 - st.margin())
        };
        let Some(at) = pointer else { return false };
        let on_wall = self.wall().scrolls() && self.on_wall(at).is_some_and(|p| sides.contains(&at.0) || self.wall().is_bar(p));
        let now = glib::monotonic_time();
        let goes_on = |&(from, scrolls, last): &((f64, f64), bool, i64)| {
            (at.0 - from.0).hypot(at.1 - from.1) < STAYS && if scrolls { on_wall } else { now - last < PAUSE }
        };
        let (from, scrolls) = match wheel.filter(goes_on) {
            Some((from, scrolls, _)) => (from, scrolls),
            None => (at, on_wall),
        };
        self.imp().state.borrow_mut().wheel = Some((from, scrolls, now));
        scrolls
    }

    /// Things have moved under the pointer: what is it on now?
    fn look_again(&self) {
        glib::idle_add_local_once(glib::clone!(#[weak(rename_to = w)] self, move || {
            let at = w.imp().state.borrow().pointer;
            w.point(at);
        }));
    }

    /// The pointer is here now (None: gone).
    fn point(&self, at: Option<(f64, f64)>) {
        let on_wall = at.and_then(|at| self.on_wall(at));
        self.wall().point(on_wall);
        let hovered = on_wall.and_then(|(x, y)| self.wall().under(x, y)).filter(|at| self.wall().at() != Some(*at));
        let hovered = hovered.and_then(|at| self.wall().entry(at)).map(|e| e.title());
        if *self.imp().hovered.borrow() != hovered {
            self.imp().hovered.replace(hovered.clone());
            if let Some(f) = self.imp().on_hover.borrow().as_ref() {
                f(hovered);
            }
            self.show_cursor();
        }
        let turned = {
            let mut st = self.imp().state.borrow_mut();
            (st.pointer, st.on_wall) = (at, on_wall.is_some());
            let was = [st.arrows[0].held, st.arrows[1].held];
            st.point();
            was != [st.arrows[0].held, st.arrows[1].held]
        };
        if turned {
            self.change(|_| {});
            self.show_cursor();
        }
    }

    fn show_cursor(&self) {
        let st = self.imp().state.borrow();
        let name = if st.drag.is_some() { Some("grabbing") } else { (self.imp().hovered.borrow().is_some() || st.arrows.iter().any(|a| a.held)).then_some("pointer") };
        drop(st);
        self.set_cursor_from_name(name);
    }

    /// Change what is shown, and draw it (for as long as it then moves).
    fn change(&self, change: impl FnOnce(&mut State)) {
        {
            let mut st = self.imp().state.borrow_mut();
            change(&mut st);
            st.stale = true;
        }
        self.queue_allocate();
        self.queue_draw();
        self.tell();
        if self.imp().ticking.replace(true) {
            return;
        }
        self.add_tick_callback(|w, clock| {
            let st = &mut *w.imp().state.borrow_mut();
            let reach = (st.framing.size.0 as f64).hypot(st.framing.size.1 as f64);
            let now = inku_ui::pacing::frame_time(clock);
            let mut moving = st.view.step(now, reach) | st.values.step(now);
            for arrow in &mut st.arrows {
                moving |= arrow.step(now);
            }
            st.notice.expire();
            st.stale |= moving;
            // (A tile in view still being made for this zoom, another standing in for it, or the GPU still
            // starting, the CPU standing in: look again.)
            let waiting = st.picture.is_some() && (st.stale || !st.drawn || st.scene.tiles.pending_required() || !inku_gpu::initialization_finished());
            w.queue_allocate();
            w.queue_draw();
            if moving || waiting || st.notice.showing() {
                return glib::ControlFlow::Continue;
            }
            w.imp().ticking.set(false);
            w.look_again();
            glib::ControlFlow::Break
        });
    }

    fn listen(&self) {
        let motion = gtk::EventControllerMotion::new();
        motion.connect_enter(glib::clone!(#[weak(rename_to = w)] self, move |_, x, y| w.point(Some((x, y)))));
        motion.connect_motion(glib::clone!(#[weak(rename_to = w)] self, move |_, x, y| w.point(Some((x, y)))));
        motion.connect_leave(glib::clone!(#[weak(rename_to = w)] self, move |_| w.point(None)));
        self.add_controller(motion);

        // (Both axes: with Shift held, to zoom, some systems turn the wheel into a horizontal scroll.)
        let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::BOTH_AXES);
        scroll.connect_scroll(glib::clone!(#[weak(rename_to = w)] self, #[upgrade_or] glib::Propagation::Proceed, move |c, dx, dy| {
            let (ctrl, shift) = keys(c.current_event_state());
            // (A touchpad says pixels, a wheel notches.)
            let notches = if dy == 0.0 && shift { dx } else { dy } / if c.unit() == gdk::ScrollUnit::Surface { NOTCH } else { 1.0 };
            let scrolls = !shift && !ctrl && w.wheel_scrolls();
            if shift || ctrl {
                w.imp().state.borrow_mut().wheel = None; // (without them it is begun anew)
            }
            if scrolls {
                let k = w.imp().state.borrow().wall().1;
                if c.unit() == gdk::ScrollUnit::Wheel && w.wall().rings() {
                    w.wall().turn(notches);
                } else {
                    w.wall().scroll(notches / k * NOTCH);
                }
            } else if notches != 0.0 {
                w.change(|st| {
                    let (picture, pointer) = (st.size(), st.pointer);
                    let held = st.drag.is_some();
                    if ctrl && shift {
                        st.framing.turn(&mut st.view, held, |v| {
                            // (All of it turns as one: around the pointer wherever it is, the wall too.)
                            let around = pointer.unwrap_or_else(|| pivot(v, None, picture));
                            roll_wheel(v, notches, around);
                        });
                    } else if let Some(at) = pointer {
                        let shown = st.view;
                        st.framing.turn(&mut st.view, held, |v| zoom_wheel(v, notches, at));
                        if notches > 0.0 && !held {
                            st.hold(shown, at, w.wall());
                        }
                    }
                });
            }
            glib::Propagation::Stop
        }));
        self.add_controller(scroll);

        // Nothing is drawn here, so the plain button (and the pen's tip) moves the picture; the middle
        // button does too (see `drag_keys`). A click at a side goes to the picture that way, one
        // on a picture of the wall to that one.
        let drag = gtk::GestureDrag::new();
        drag.set_button(0);
        drag.connect_drag_begin(glib::clone!(#[weak(rename_to = w)] self, move |g, x, y| {
            if g.current_button() > 2 || (g.current_button() == 1 && w.on_badge((x, y))) {
                g.set_state(gtk::EventSequenceState::Denied);
                return;
            }
            if g.current_button() == 1 && w.on_wall((x, y)).is_some_and(|(x, y)| w.wall().grab(x, y)) {
                return;
            }
            let (ctrl, shift) = drag_keys(g);
            w.change(|st| st.drag = Some(ViewDrag::begin(&mut st.view, (x, y), ctrl, shift)));
            w.show_cursor();
        }));
        drag.connect_drag_update(glib::clone!(#[weak(rename_to = w)] self, move |g, dx, dy| {
            let Some((sx, sy)) = g.start_point() else { return };
            let ((ctrl, shift), x, y) = (drag_keys(g), sx + dx, sy + dy);
            if w.compute_point(w.wall(), &graphene::Point::new(x as f32, y as f32)).is_some_and(|p| w.wall().pull(p.y())) {
                return;
            }
            w.change(|st| {
                let Some(mut drag) = st.drag else { return };
                if !drag.is_for(ctrl, shift) {
                    drag = ViewDrag::begin(&mut st.view, (x, y), ctrl, shift);
                }
                if drag.drag(&mut st.view, x, y) {
                    st.framing.fitted = false;
                }
                st.drag = Some(drag);
            });
        }));
        drag.connect_drag_end(glib::clone!(#[weak(rename_to = w)] self, move |g, dx, dy| {
            if w.wall().let_go() || g.current_button() > 1 || dx.hypot(dy) > CLICK || keys(g.current_event_state()) != (false, false) {
                return;
            }
            let on_wall = g.start_point().and_then(|at| w.on_wall(at));
            if let Some((x, y)) = on_wall {
                if let Some(at) = w.wall().under(x, y) {
                    w.wall().choose(at, false); // (it is where the user sees it)
                }
                return;
            }
            let side = g.start_point().and_then(|(x, _)| w.imp().state.borrow().side(x));
            if let (Some(side), Some(f)) = (side, w.imp().on_side.borrow().as_ref()) {
                f(if side == 0 { -1 } else { 1 });
            }
        }));
        drag.connect_end(glib::clone!(#[weak(rename_to = w)] self, move |_, _| {
            w.wall().let_go(); // (cancelled)
            w.change(|st| {
                st.drag = None;
                st.point();
            });
            w.show_cursor();
        }));
        self.add_controller(drag);
    }
}

/// The keys that say what a drag does: Shift means nothing to the middle button, which moves the picture with it too.
fn drag_keys(g: &gtk::GestureDrag) -> (bool, bool) {
    let (ctrl, shift) = keys(g.current_event_state());
    (ctrl, shift && g.current_button() != gdk::BUTTON_MIDDLE)
}

/// How things stand, for `trial`.
#[cfg(test)]
#[derive(Clone, Copy, Debug)]
pub struct Stand {
    /// (`State::stand`), and the roll.
    pub middle: (f64, f64),
    pub zoom: f64,
    pub angle: f64,
    pub mirrored: bool,
    pub values: f32,
    /// Where the wall's top left corner is in the window, and how large one of its pixels is there.
    pub wall: ((f64, f64), f64),
    pub moving: bool,
}

#[cfg(test)]
impl PictureView {
    /// The living background's picture now.
    pub fn backdrop(&self) -> Option<gdk::Texture> {
        self.imp().state.borrow().backdrop.as_ref().and_then(|b| b.texture().cloned())
    }

    /// The picture is drawn, all of it.
    pub fn shows(&self) -> bool {
        self.imp().state.borrow().drawn
    }

    /// The left, upper, right and lower edge of the picture (upright) on the wall.
    pub fn edges(&self) -> [f32; 4] {
        let st = self.imp().state.borrow();
        let (((x, y), k), (w, h)) = (st.wall(), st.size());
        let ((ax, ay), (bx, by)) = (st.view.to_screen(0.0, 0.0), st.view.to_screen(w, h));
        [(ax - x) / k, (ay - y) / k, (bx - x) / k, (by - y) / k].map(|v| v as f32)
    }

    pub fn stand(&self) -> Stand {
        let st = self.imp().state.borrow();
        let (middle, zoom) = st.stand();
        Stand { middle, zoom, angle: st.view.angle, mirrored: st.view.flip_x, values: st.values.level, wall: st.wall(), moving: self.imp().ticking.get() && !st.notice.showing() }
    }
}

/// (Ctrl, Shift) held.
fn keys(state: gdk::ModifierType) -> (bool, bool) {
    (state.contains(gdk::ModifierType::CONTROL_MASK), state.contains(gdk::ModifierType::SHIFT_MASK))
}
