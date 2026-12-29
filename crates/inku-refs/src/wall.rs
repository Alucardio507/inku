//! The pictures to choose from: a wall of all of them, placed by `bricks` and drawn here, lying on the canvas of
//! `view` under the picture shown or around it (which moves, zooms and turns it, and hands it the wheel and the clicks).
//! It is built in the pictures' order as their shapes become known; whatever changes later glides into place.
//! Under it only some rows are seen at a time, the last of them fading; around it one ring of pictures, which go on along
//! it, never behind the picture. The rest is scrolled to, by the bar at its right.
//! Thumbnails are made first for what is in sight, or will be where it is being scrolled to, as sharp as they are large there; then a
//! tiny one of every other picture, which is kept: a picture once read is never an empty place again.
//! They are calm beside the picture shown: a little dark, those drawn grey with a tick, and the one under the pointer lit.
//! They live on the GPU, which draws them all as one picture (`inku_compositor::Pictures`); without it GTK does.

use crate::bricks::{self, Frame, Place, Ring, Rows};
use crate::folder::Entry;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, graphene, gsk, prelude::*, subclass::prelude::*};
use inku_compositor::{Affine, PictureDraw, PictureFrame, PictureLevel, PictureMark, PictureSlot, Pictures, PICTURE_SIDES};
use inku_picture::Small;
use inku_render::scene::valued;
use inku_ui::{pacing, theme};
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::time::{Duration, Instant};

/// Beside the wall (at the right the scroll bar is in it) and at its end.
pub const EDGE: f32 = 14.0;
/// Pixels a notch of the wheel scrolls.
pub const NOTCH: f64 = 70.0;
/// So many bring the next row around the picture shown: about as many as it is high, so that pictures go with the fingers
/// (a notch of the wheel is a whole one). Seconds without more of it after which it goes on to a whole row, and how far (of
/// one) a touch must go to be meant.
pub const ROW: f64 = 2.0 * NOTCH;
const PAUSE: f32 = 0.12;
const MEANT: f64 = 0.05;
/// The part of a row that fades where it goes in under the picture shown and comes out above it.
const SEAM: f32 = 0.35;
/// Seconds in which that fade comes, and goes.
const VEIL: (f32, f32) = (0.03, 0.08);
/// Seconds after which a turn of the wheel is a new one, and the part of a notch that is none yet (fine wheels tremble).
const TURN: Duration = Duration::from_millis(400);
const LOOSE: f64 = 0.2;
/// The most rows seen at a time, the last one fading out; and how much fades at the top, scrolled past.
const ROWS: f32 = 5.0;
const PAST: f32 = 28.0;
/// The scroll bar: how wide, how far from the ends of the wall, its least length; how much of the text colour it
/// has, and under the pointer.
const BAR: f32 = 6.0;
const BAR_ENDS: f32 = 4.0;
const BAR_LEAST: f32 = 36.0;
const BAR_SEEN: (f32, f32) = (0.35, 0.65);
/// How round the pictures' corners are, and how wide the chosen one's frame is.
pub const ROUND: f32 = 6.0;
const FRAME: f32 = 3.0;
/// Seconds in which scrolling covers most (63%) of its way; the pace of pictures going to another place, which start and
/// stop softly; and seconds in which a thumbnail fades in.
const GLIDE: f32 = 0.09;
const SETTLE: f32 = 0.11;
const FADE: f32 = 0.18;
/// Seconds in which the picture under the pointer lights up; its frame's width, and how much that is seen (less than the chosen one's).
const LIGHT: f32 = 0.12;
const LIT_FRAME: f32 = 2.0;
const LIT_SEEN: f32 = 0.6;
/// Thumbnail sizes (the longer side, pixels).
const SIZES: [u32; 5] = PICTURE_SIDES;
/// Thumbnails made at once, of those in sight (and at most so much of the processor, at a low priority: the picture shown is read
/// beside them, and the user may be drawing in inku) and of the rest.
const WORKERS: usize = 14;
const PROCESSOR: f32 = 0.7;
const AHEAD: usize = 6;
/// Files whose shapes are read at once.
const SHAPERS: usize = 4;
/// So long the pointer is on a picture before that is read ahead (sweeping over the list reads none).
const AIMED: Duration = Duration::from_millis(45);
/// Bytes of thumbnails kept; the farthest from what is in sight go first.
const KEPT: usize = 320 << 20;
/// Bytes of thumbnails given to the GPU in one frame, about.
const UPLOADS: isize = 8 << 20;
/// How much of a picture is seen while the pointer is not on it, and of one marked as drawn; how grey that one is, and the size of
/// its tick; and how much of the text colour is in a place still empty.
const CALM: f32 = 0.6;
const DRAWN: f32 = 0.34;
const GREY: f32 = 0.85;
const TICK: f32 = 20.0;
const BLANK: f32 = 0.07;
/// The narrowest and the widest place: a picture beyond that has some of its place left empty (a strip of film
/// would be a hair thin).
const SHAPES: (f32, f32) = (0.3, 4.0);

/// A picture's thumbnail in several sizes, where it is drawn from.
#[derive(Default)]
enum Thumb {
    #[default]
    None,
    Gpu(PictureSlot),
    Gtk(Vec<gdk::Texture>),
}

/// Who draws the wall.
#[derive(Default)]
enum Gpu {
    #[default]
    Starting,
    On(Box<RefCell<Pictures>>),
    Off,
}

struct Tile {
    /// Which it is, whatever its file is called by now.
    id: u64,
    entry: Entry,
    /// Width / height, once known. (Unreadable: square, and empty.)
    shape: Option<f32>,
    /// Where it belongs on the wall and where it is, on its way there.
    goal: Place,
    at: Place,
    /// How fast it goes there (a second).
    speed: Place,
    thumb: Thumb,
    /// The tiny one, shown while there is no other.
    tiny: Option<PictureSlot>,
    /// One just read, the sharpest size first; until it is handed over the one before is shown.
    read: Vec<Small>,
    /// The size its thumbnail was asked for.
    size: u32,
    /// How far it has faded in.
    seen: f32,
    /// How far it is lit, the pointer being on it.
    lit: f32,
    loading: bool,
    /// Its file got another name since the reading began: that may have failed for it.
    renamed: bool,
    failed: bool,
    /// It is on the wall, not left out of the ring; and how far it has come in, or gone.
    inside: bool,
    shown: f32,
    /// Which band of the ring it is in; and whether it is partly in the lower one too (`bricks::Spot`).
    band: usize,
    parted: bool,
}

impl Tile {
    fn opacity(&self) -> f32 {
        self.shown * self.clear()
    }

    /// How much of it is not lost in the ground's colour.
    fn clear(&self) -> f32 {
        let calm = if self.entry.is_drawn() { DRAWN } else { CALM };
        calm + (1.0 - calm) * self.lit
    }

    fn grey(&self) -> f32 {
        if self.entry.is_drawn() { GREY * (1.0 - self.lit) } else { 0.0 }
    }

    fn placed(&self) -> bool {
        self.shape.is_some()
    }

    fn bytes(&self) -> usize {
        self.tiny.as_ref().map_or(0, PictureSlot::bytes) + match &self.thumb {
            Thumb::None => 0,
            Thumb::Gpu(slot) => slot.bytes(),
            Thumb::Gtk(sizes) => sizes.iter().map(|p| p.width() as usize * p.height() as usize * 4).sum(),
        }
    }

    fn slot(&self) -> Option<&PictureSlot> {
        if let Thumb::Gpu(slot) = &self.thumb { Some(slot) } else { self.tiny.as_ref() }
    }
}

#[derive(Default)]
pub struct State {
    /// In their order; one is left out of the wall until its shape is known.
    tiles: Vec<Tile>,
    chosen: Option<usize>,
    /// The rows there can be of those in it.
    can: Rows,
    /// The pictures (`Tile::id`) that start a row.
    rows: Vec<u64>,
    /// (`bricks::Wall::made`)
    laid: (f32, f32),
    height: f32,
    /// How high a picture is, on average.
    row: f32,
    /// How wide it is, and how much of its height there is room for.
    page: (i32, i32),
    /// The wall is a ring around the picture shown, not under it.
    around: Option<Frame>,
    /// How they lie in it, how that is worked out, and how far it was scrolled when they were last put there.
    ring: Ring,
    sides: [Rows; 2],
    put_at: f64,
    /// How far its right edge, where the scroll bar is, still is from its place, and how fast it goes there.
    edge: (f32, f32),
    /// Where the pointer is on it.
    pointer: Option<(f32, f32)>,
    /// From where to where it is in the window now, and how many screen pixels one of its pixels is.
    seen: (f32, f32),
    scale: f32,
    /// Each picture is mirrored left-right, top-bottom, as the one shown is.
    mirror: (bool, bool),
    /// How much of it is seen as values only.
    values: f32,
    /// How far it is scrolled, and where that glides to.
    top: f64,
    scroll: Option<f64>,
    /// Around the picture shown: how fast that is, and what the user is scrolling.
    pace: f32,
    /// How much of the fade at the picture shown there is (0..1).
    veil: f32,
    asked: Option<Asked>,
    /// How many rows on the wheel is turned, notches and parts of them, and when it was last.
    turned: Option<(f64, Instant)>,
    /// The pointer is at the scroll bar; and holds it, this far from its top.
    at_bar: bool,
    held: Option<f32>,
    /// Keep the chosen picture in sight: until the user scrolls away from it.
    follow: bool,
    made: u64,
    /// Thumbnails being made, and whether shapes are being read.
    running: usize,
    shaping: bool,
    gpu: Gpu,
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Wall {
        pub state: RefCell<State>,
        pub on_chosen: RefCell<Option<Box<dyn Fn()>>>,
        pub on_still: RefCell<Option<Box<dyn Fn()>>>,
        pub on_aimed: RefCell<Option<Box<dyn Fn(Entry)>>>,
        pub ticking: Cell<bool>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Wall {
        const NAME: &'static str = "InkuRefsWall";
        type Type = super::Wall;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for Wall {
        fn constructed(&self) {
            self.parent_constructed();
            self.obj().set_overflow(gtk::Overflow::Hidden); // (what is scrolled past goes under the picture)
        }
    }

    impl WidgetImpl for Wall {
        fn snapshot(&self, snap: &gtk::Snapshot) {
            let st = self.state.borrow();
            if matches!(st.gpu, Gpu::On(_)) {
                return; // (drawn already, see `picture`)
            }
            valued(snap, st.values, || st.draw(snap));
        }
    }
}

glib::wrapper! {
    pub struct Wall(ObjectSubclass<imp::Wall>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Default for Wall {
    fn default() -> Self {
        glib::Object::new()
    }
}

/// Bring `a` closer to `b`: a spring that does not swing back, so it starts and stops softly wherever it was going.
fn settle(a: &mut f32, b: f32, speed: &mut f32, seconds: f32) {
    let (off, pull) = (*a - b, 1.0 / SETTLE);
    let more = (*speed + pull * off) * seconds;
    let left = (-pull * seconds).exp();
    *speed = (*speed - pull * more) * left;
    *a = b + (off + more) * left;
}

fn premultiplied((r, g, b): theme::Rgb, a: f32) -> [f32; 4] {
    [r * a, g * a, b * a, a]
}

/// Scrolling by the user until they pause: the row it began at, where they went, and the seconds since.
#[derive(Clone, Copy)]
struct Asked {
    from: f64,
    to: f64,
    since: f32,
}

impl Asked {
    /// The whole row to end at: the nearest one, and not the one it began at (no picture is left cut in two, and none springs back).
    fn rest(&self, end: f64) -> f64 {
        let (near, way) = ((self.to / ROW).round() * ROW, self.to - self.from);
        let on = if near == self.from && way.abs() > MEANT * ROW { near + way.signum() * ROW } else { near };
        on.clamp(0.0, end)
    }
}

/// Why the pictures around the one shown are elsewhere now.
#[derive(Clone, Copy, PartialEq)]
enum Put {
    /// The wall is scrolled: all go with it.
    Scrolled,
    /// Another picture is shown: the ring fits around it at once, as a whole.
    Refit,
    /// There are others, or they lie otherwise: they glide there.
    Anew,
}

impl State {
    fn draw(&self, snap: &gtk::Snapshot) {
        let theme = theme::now();
        let ((from, to), (above, below)) = (self.window(), self.fades());
        let open = (to - from).max(1.0);
        snap.push_mask(gsk::MaskMode::Alpha);
        let stop = |at: f32, seen: f32| gsk::ColorStop::new(at / open, gdk::RGBA::new(0.0, 0.0, 0.0, seen));
        let ends = [stop(0.0, if above > 0.0 { 0.0 } else { 1.0 }), stop(above, 1.0), stop(open - below, 1.0), stop(open, if below > 0.0 { 0.0 } else { 1.0 })];
        snap.append_linear_gradient(&graphene::Rect::new(0.0, from, self.page.0 as f32, open), &graphene::Point::new(0.0, from), &graphene::Point::new(0.0, to), &ends);
        snap.pop();
        snap.save();
        snap.translate(&graphene::Point::new(0.0, -self.past()));
        // (Shown larger or smaller, edges fall between pixels and the ground would shine through: a little over
        // the next one.)
        let over = if self.scale.fract() == 0.0 { 0.0 } else { 0.5 / self.scale };
        let round = if ROUND * self.scale > 1.2 { ROUND } else { 0.0 }; // (too small to be seen: no clip to work out)
        for (t, area, whole) in self.in_sight(over) {
            let parted = self.around.filter(|_| t.parted).map(|frame| {
                let (hole, high) = (frame.hole(), frame.above());
                let y = if area.y() < hole.y { hole.y - high } else { hole.y + hole.h };
                graphene::Rect::new(hole.x, y, hole.w, high)
            });
            if let Some(part) = &parted {
                snap.push_clip(part);
            }
            let opacity = t.opacity();
            if opacity < 1.0 {
                snap.push_opacity(opacity as f64);
            }
            let clipped = round > 0.0 || whole.width() > area.width() + 0.1 || whole.height() > area.height() + 0.1;
            if clipped {
                snap.push_rounded_clip(&gsk::RoundedRect::from_rect(area, round));
            }
            if t.seen < 1.0 {
                snap.append_color(&theme::rgba(theme.text, BLANK), &area); // (its place, kept)
            }
            if let Thumb::Gtk(sizes) = &t.thumb {
                // The smallest that is sharp here.
                let thumb = sizes.iter().rfind(|s| s.width() as f32 >= whole.width() * self.scale * 0.95).unwrap_or(&sizes[0]);
                snap.push_opacity(t.seen as f64);
                let (x, y) = (area.x() + area.width() * 0.5, area.y() + area.height() * 0.5);
                snap.save();
                snap.translate(&graphene::Point::new(x, y));
                snap.scale(if self.mirror.0 { -1.0 } else { 1.0 }, if self.mirror.1 { -1.0 } else { 1.0 });
                snap.translate(&graphene::Point::new(-x, -y));
                snap.append_scaled_texture(thumb, gsk::ScalingFilter::Linear, &whole);
                snap.restore();
                snap.pop();
            }
            if clipped {
                snap.pop();
            }
            if opacity < 1.0 {
                snap.pop();
            }
            if parted.is_some() {
                snap.pop();
            }
        }
        for (p, line, colour, seen) in self.frames() {
            let frame = gsk::RoundedRect::from_rect(graphene::Rect::new(p.x, p.y, p.w, p.h), ROUND);
            snap.append_border(&frame, &[line; 4], &[theme::rgba(colour, seen); 4]);
        }
        snap.restore();
        snap.pop();
        if let Some(b) = self.bar() {
            let bar = graphene::Rect::new(b.x, b.y, b.w, b.h);
            snap.push_rounded_clip(&gsk::RoundedRect::from_rect(bar, BAR * 0.5));
            snap.append_color(&theme::rgba(theme.text, self.bar_seen()), &bar);
            snap.pop();
        }
    }

    /// How much of it is scrolled past, out of sight at its top. (Around the picture shown it does not move as a whole.)
    fn past(&self) -> f32 {
        if self.around.is_some() { 0.0 } else { self.top as f32 }
    }

    /// Where a tile is: once, or on its way past the picture shown twice, partly behind that each time (it is not drawn there).
    fn spots(&self, t: &Tile) -> impl Iterator<Item = Place> + use<> {
        let lower = self.around.filter(|_| t.parted).map(|frame| Place { y: t.at.y + frame.hole().h, ..t.at });
        std::iter::once(t.at).chain(lower)
    }

    /// What is to be seen of a tile, not cut off by the ring's ends or the picture shown.
    fn parts(&self, t: &Tile) -> impl Iterator<Item = Place> + use<> {
        let (all, ring) = (self.around.is_none().then_some(t.at), self.around.map(|frame| frame.seen(t.at, t.parted)));
        all.into_iter().chain(ring.into_iter().flatten())
    }

    /// The tiles in the window: each with its place (`over` larger to the right and down) and, in the middle of
    /// that, where its picture goes: whole, and as large as the tile unless its shape is an odd one. (In the ring it is larger
    /// than the tile, to fill it.)
    fn in_sight(&self, over: f32) -> impl Iterator<Item = (&Tile, graphene::Rect, graphene::Rect)> {
        let (from, to, fills) = (self.past() + self.seen.0, self.past() + self.seen.1.min(self.window().1), self.around.is_some());
        let there = self.tiles.iter().filter(|t| t.placed() && t.shown > 0.0).flat_map(|t| self.spots(t).map(move |at| (t, at)));
        there.filter(move |(_, at)| at.y + at.h >= from && at.y <= to).map(move |(t, at)| {
            let (w, h) = (at.w + over, at.h + over);
            let shape = t.shape.unwrap_or(1.0);
            let near = |whole: f32, part: f32| if whole - part < 1.5 + over { whole } else { part };
            let (pw, ph) = if fills && (SHAPES.0..=SHAPES.1).contains(&shape) {
                (w.max(h * shape), h.max(w / shape))
            } else {
                (near(w, w.min(h * shape)), near(h, h.min(w / shape)))
            };
            let whole = graphene::Rect::new(at.x + (w - pw) * 0.5, at.y + (h - ph) * 0.5, pw, ph);
            (t, graphene::Rect::new(at.x, at.y, w, h), whole)
        })
    }

    /// The frames of what is lit and of the chosen picture: where, how wide, in what colour, and how much each is seen.
    fn frames(&self) -> impl Iterator<Item = (Place, f32, theme::Rgb, f32)> {
        let (theme, thin) = (theme::now(), self.scale.min(1.0));
        let there = |t: &&Tile| t.placed() && t.shown > 0.0;
        let lit = self.tiles.iter().filter(there).filter(|t| t.lit > 0.0).flat_map(move |t| self.spots(t).map(move |at| (at, LIT_FRAME / thin, theme.text, t.shown * t.lit * LIT_SEEN)));
        let chosen = self.chosen.and_then(|at| self.tiles.get(at)).filter(there).into_iter().flat_map(move |t| self.spots(t).map(move |at| (at, FRAME / thin, theme.chosen, t.shown)));
        lit.chain(chosen)
    }

    /// The marks of those drawn: a tick on a dark round, in their lower right corner. (Only the GPU draws them.)
    fn ticks(&self) -> impl Iterator<Item = PictureMark> {
        let theme = theme::now();
        self.in_sight(0.0).filter(|(t, ..)| t.entry.is_drawn()).flat_map(move |(t, area, _)| {
            let side = TICK.min(area.width() * 0.4).min(area.height() * 0.4);
            let rect = [area.x() + area.width() - side * 1.25, area.y() + area.height() - side * 1.25, side, side];
            let mark = |line, rgb, seen, tick| PictureMark { rect, line, round: side * 0.5, colour: premultiplied(rgb, t.shown * seen), fades: true, tick };
            [mark(side, theme.ground, 0.8, false), mark(side * 0.09, theme.good, 1.0, true)]
        })
    }

    /// Thumbnails that have come go to whoever draws them: the GPU, else GTK. (Not too much in one frame.)
    fn hand_over(&mut self) {
        if matches!(self.gpu, Gpu::Starting) && inku_gpu::initialization_finished() {
            self.gpu = Pictures::new().map_or(Gpu::Off, |g| Gpu::On(Box::new(RefCell::new(g))));
        }
        let mut room = UPLOADS;
        for t in self.tiles.iter_mut().filter(|t| !t.read.is_empty()) {
            if matches!(self.gpu, Gpu::Starting) || room <= 0 {
                return;
            }
            let sizes = std::mem::take(&mut t.read);
            t.thumb = match &mut self.gpu {
                Gpu::On(gpu) => {
                    room -= sizes.iter().map(|s| s.pixels.len() as isize).sum::<isize>();
                    let sizes: Vec<_> = sizes.iter().map(|s| PictureLevel { w: s.w, h: s.h, stride: s.w * 4, pixels: &s.pixels }).collect();
                    let tiny = sizes.iter().position(|s| s.w.max(s.h) <= SIZES[0]);
                    if let Some(k) = tiny.filter(|_| t.tiny.is_none()) {
                        t.tiny = gpu.get_mut().upload(&sizes[k..]);
                    }
                    let larger = if tiny == Some(0) { None } else { gpu.get_mut().upload(&sizes) };
                    larger.map_or_else(|| std::mem::take(&mut t.thumb), Thumb::Gpu)
                }
                _ => Thumb::Gtk(sizes.into_iter().map(Small::texture).collect()),
            };
        }
    }

    /// The wall as one picture of a window of `size` with `dpi` device pixels per logical one, drawn by the GPU as
    /// inku's canvas is; `to_window` places the wall's pixels in it. None: GTK draws it (`draw`).
    fn draw_on_gpu(&self, size: (f32, f32), dpi: f32, to_window: impl Fn(f64, f64) -> (f64, f64)) -> Option<gdk::Texture> {
        let Gpu::On(gpu) = &self.gpu else { return None };
        if inku_gpu::device_lost() {
            return None;
        }
        let (theme, top) = (theme::now(), self.past());
        // (As light or dark as the ground, without its colour: that would be on every picture.)
        let (r, g, b) = theme.ground;
        let grey = 0.299 * r + 0.587 * g + 0.114 * b;
        let list = |r: &graphene::Rect| [r.x(), r.y(), r.width(), r.height()];
        let pictures = self.in_sight(if self.scale.fract() == 0.0 { 0.0 } else { 0.5 / self.scale }).map(|(t, area, whole)| {
            let slot = t.slot();
            let part = [(area.width() / whole.width()).min(1.0), (area.height() / whole.height()).min(1.0)];
            let rect = whole.intersection(&area).filter(|_| slot.is_some()).unwrap_or(area);
            // (Not see-through: a living background would be seen moving in it.)
            PictureDraw { rect: list(&rect), slot, part, shown: t.seen, opacity: t.shown, grey: t.grey(), veil: [grey, grey, grey, 1.0 - t.clear()] }
        });
        let frames = self.frames().map(|(p, line, colour, seen)| PictureMark { rect: [p.x, p.y, p.w, p.h], line, round: ROUND, colour: premultiplied(colour, seen), fades: true, tick: false });
        let bar = self.bar().map(|b| PictureMark { rect: [b.x, b.y + top, b.w, b.h], line: BAR, round: BAR * 0.5, colour: premultiplied(theme.text, self.bar_seen()), fades: false, tick: false });
        let hole = self.around.map_or([0.0; 4], |frame| {
            let hole = frame.hole();
            [hole.x, hole.y, hole.x + hole.w, hole.y + hole.h].map(f32::round) // (as the pictures' edges at rest)
        });
        let (from, to) = self.window();
        let frame = PictureFrame {
            size,
            scale: dpi,
            to_screen: Affine::from_fn(|x, y| to_window(x, y - top as f64)),
            sight: (top + from, top + to),
            fades: self.fades(),
            hole,
            seam: self.seam(),
            round: ROUND,
            mirror: self.mirror,
            blank: premultiplied(theme.text, BLANK),
            pictures: pictures.collect(),
            marks: self.ticks().chain(frames).chain(bar).collect(),
        };
        gpu.borrow_mut().render(&frame)
    }

    /// The GPU draws no more: its thumbnails went with it, and are made again for GTK.
    fn without_gpu(&mut self) {
        self.gpu = Gpu::Off;
        for t in self.tiles.iter_mut().filter(|t| t.slot().is_some()) {
            (t.thumb, t.tiny, t.size, t.seen) = (Thumb::None, None, 0, 0.0);
        }
    }

    /// Is this point of the widget on the ground it covers?
    fn covers(&self, x: f32, y: f32) -> bool {
        let inside = |p: Place| (p.x..p.x + p.w).contains(&x) && (p.y..p.y + p.h).contains(&y);
        match self.around {
            Some(frame) => inside(frame.bounds()) && !inside(frame.hole()),
            None => (0.0..self.page.0 as f32).contains(&x) && (0.0..self.open().min(self.height - self.top as f32)).contains(&y),
        }
    }

    /// The picture at a point of the widget.
    fn under(&self, x: f32, y: f32) -> Option<usize> {
        if !self.covers(x, y) {
            return None;
        }
        let y = y + self.past();
        self.tiles.iter().position(|t| t.placed() && t.inside && self.parts(t).any(|p| (p.x..p.x + p.w).contains(&x) && (p.y..p.y + p.h).contains(&y)))
    }

    /// The picture (`Tile::id`) the pointer is on.
    fn pointed(&self) -> Option<u64> {
        self.pointer.and_then(|(x, y)| self.under(x, y)).map(|i| self.tiles[i].id)
    }

    /// Those of the `tiles` whose shapes are known; `can` hears of these.
    fn known(&mut self) -> Vec<usize> {
        let (known, shapes): (Vec<_>, Vec<_>) = self.tiles.iter().enumerate().filter_map(|(i, t)| Some((i, t.shape?.clamp(SHAPES.0, SHAPES.1)))).unzip();
        self.can.set(&shapes);
        known
    }

    /// Those around the picture shown to where they are with the wall scrolled as it is.
    fn put(&mut self, frame: Frame, how: Put) {
        let at = self.top / ROW;
        let rests = self.scroll.is_none();
        self.put_at = self.top;
        let bounds = frame.sight();
        let mut high = (0.0, 0);
        for (t, spot) in self.tiles.iter_mut().filter(|t| t.placed()).zip(self.ring.spots(&frame, at as f32)) {
            let p = spot.place;
            let was = std::mem::replace(&mut t.goal, p);
            if rests {
                // (Edges on whole pixels: neighbours share them.)
                let (x, y) = (p.x.round(), p.y.round());
                t.goal = Place { x, y, w: (p.x + p.w).round() - x, h: (p.y + p.h).round() - y };
            }
            let (inside, stays) = (p.y + p.h > bounds.y + 1.0 && p.y < bounds.y + bounds.h - 1.0, t.band == spot.band);
            match how {
                // (What was still on its way goes on, and moves with the rest.)
                Put::Scrolled if t.at != was => (t.at.x, t.at.y, t.at.w, t.at.h) = (t.at.x + t.goal.x - was.x, t.at.y + t.goal.y - was.y, t.at.w + t.goal.w - was.w, t.at.h + t.goal.h - was.h),
                // (It never crosses the picture shown: it comes in at its new place.)
                Put::Anew if t.shown > 0.0 && inside && stays => {}
                Put::Anew => (t.at, t.speed, t.shown) = (t.goal, Place::default(), 0.0),
                _ => (t.at, t.speed) = (t.goal, Place::default()),
            }
            if how != Put::Anew && t.inside != inside {
                t.shown = f32::from(inside); // (it comes in from under the edge, where all fades)
            }
            (t.inside, t.band, t.parted) = (inside, spot.band, spot.parted);
            if inside {
                high = (high.0 + p.h, high.1 + 1);
            }
        }
        self.row = high.0 / high.1.max(1) as f32;
    }

    /// Everything to its place, for the wall's size and the shapes known now.
    fn lay(&mut self) {
        let known = self.known();
        if let Some(frame) = self.around {
            self.ring = Ring::new(&mut self.can, &mut self.sides, Frame::new((self.page.0 as f32, self.page.1 as f32), EDGE));
            self.stay_on_wall();
            return self.put(frame, Put::Anew);
        }
        let size = (self.page.0 as f32 - 2.0 * EDGE, self.page.1 as f32 - EDGE);
        let were: std::collections::HashSet<u64> = self.rows.iter().copied().collect();
        let rows: Vec<usize> = (0..known.len()).filter(|&k| were.contains(&self.tiles[known[k]].id)).collect();
        let wall = bricks::lay(&mut self.can, size, (&rows, self.laid));
        let still = self.anchor();
        self.laid = wall.made;
        self.rows = wall.rows.iter().map(|&k| self.tiles[known[k]].id).collect();
        self.height = wall.height + EDGE;
        self.row = wall.places.iter().map(|p| p.h).sum::<f32>() / wall.places.len().max(1) as f32;
        for (&i, p) in known.iter().zip(&wall.places) {
            let t = &mut self.tiles[i];
            let new = t.goal == Place::default();
            (t.inside, t.shown) = (true, 1.0);
            // (Edges on whole pixels: neighbours share them.)
            let (x, y) = ((p.x + EDGE).round(), p.y.round());
            t.goal = Place { x, y, w: (p.x + EDGE + p.w).round() - x, h: (p.y + p.h).round() - y };
            if new {
                t.at = t.goal;
            }
        }
        // (What is looked at stays where it is in the window; the rest moves around it.)
        if let Some((i, y)) = still {
            let to = self.scroll.unwrap_or(self.top);
            let by = (to + (self.tiles[i].goal.y - y) as f64).clamp(0.0, self.end()) - to;
            self.top = (self.top + by).max(0.0);
            self.scroll = self.scroll.map(|to| to + by);
            for t in self.tiles.iter_mut().filter(|t| t.at != t.goal) {
                t.at.y += by as f32;
            }
        }
    }

    /// What the eye is on, if it has been scrolled to: the picture under the pointer, else the chosen one when that is
    /// in sight, else the first in sight; and how far down it is.
    fn anchor(&self) -> Option<(usize, f32)> {
        let from = self.scroll.unwrap_or(self.top) as f32;
        let seen = |t: &Tile| t.goal != Place::default() && t.placed() && t.goal.y + t.goal.h * 0.5 > from && t.goal.y < from + self.open();
        let chosen = self.chosen.filter(|&i| self.tiles.get(i).is_some_and(seen));
        let pointed = self.pointer.and_then(|(x, y)| self.under(x, y));
        pointed.or(chosen).or_else(|| self.tiles.iter().position(seen)).filter(|_| from > 1.0).map(|i| (i, self.tiles[i].goal.y))
    }

    /// The farthest it scrolls.
    fn end(&self) -> f64 {
        if self.around.is_some() {
            return self.ring.steps() as f64 * ROW;
        }
        (self.height - self.open()).max(0.0) as f64
    }

    /// The most of its height that is seen at a time: `ROWS` rows, about; around the picture all of its page.
    fn most(&self) -> f32 {
        if self.around.is_some() { self.page.1 as f32 } else { ROWS * self.row }
    }

    /// How much of its height is open to be seen: as far as the window goes, up to `most`.
    fn open(&self) -> f32 {
        (self.page.1 as f32).max(self.seen.1).min(self.most()).max(1.0)
    }

    /// From where to where on the widget it is seen.
    fn window(&self) -> (f32, f32) {
        self.around.map_or((0.0, self.open()), |frame| {
            let all = frame.sight();
            (all.y, all.y + all.h)
        })
    }

    /// The user scrolls to there.
    fn ask(&mut self, to: f64) {
        let from = self.asked.map_or_else(|| (self.scroll.unwrap_or(self.top) / ROW).round() * ROW, |a| a.from);
        self.asked = self.around.map(|_| Asked { from, to, since: 0.0 });
    }

    /// Over how much a row on its way past the picture shown fades at that (one at rest does not).
    fn seam(&self) -> f32 {
        self.around.map_or(0.0, |frame| frame.row() * SEAM * self.veil)
    }

    /// That fade comes when the ring begins to move and goes when it comes to rest: it is the same for every row that passes in between.
    /// Is it changing?
    fn veil(&mut self, seconds: f32) -> bool {
        let part = (self.top / ROW).fract();
        // (Also how fast it goes: where it is turned round it passes the place it was going to.)
        let left = self.scroll.map_or(0.0, |to| ((to - self.top).abs() + self.pace.abs() as f64 * 0.1) / ROW).max(part.min(1.0 - part) * f64::from(u8::from(self.scroll.is_none())));
        let to = (left as f32 * 6.0).min(1.0);
        self.veil += (to - self.veil) * (1.0 - (-seconds / if to > self.veil { VEIL.0 } else { VEIL.1 }).exp());
        if (self.veil - to).abs() < 0.01 {
            self.veil = to;
        }
        self.veil != to
    }

    /// Over how much of that it fades: at the top, and at the bottom (not where it ends).
    fn fades(&self) -> (f32, f32) {
        if let Some(frame) = self.around {
            return (frame.peek(), frame.peek()); // (none are past its ends: nothing fades there)
        }
        (PAST.min(self.top as f32), (self.open() / ROWS).min(self.row).min((self.end() - self.top).max(0.0) as f32))
    }

    /// Where the scroll bar's way is on the widget: beside this, from here, so long.
    fn track(&self) -> (f32, f32, f32) {
        let (right, from, long) = self.around.map_or((self.page.0 as f32 - EDGE, 0.0, self.open()), |frame| {
            let all = frame.bounds();
            (all.x + all.w, all.y, all.h)
        });
        (right + self.edge.0, from + BAR_ENDS, long - 2.0 * BAR_ENDS)
    }

    /// The scroll bar's handle on the widget, if there is anything to scroll.
    fn bar(&self) -> Option<Place> {
        let ((right, from, long), end) = (self.track(), self.end() as f32);
        if end < 1.0 || long < BAR_LEAST {
            return None;
        }
        let share = if self.around.is_some() { 2.0 / (self.ring.steps() + 2) as f32 } else { self.open() / self.height };
        let h = (long * share).max(BAR_LEAST);
        Some(Place { x: right + (EDGE - BAR) * 0.5, y: from + (long - h) * self.top as f32 / end, w: BAR, h })
    }

    fn bar_seen(&self) -> f32 {
        if self.at_bar || self.held.is_some() { BAR_SEEN.1 } else { BAR_SEEN.0 }
    }

    /// Is this point of the widget at the scroll bar? (Anywhere along it, and a bit beside it.)
    fn on_bar(&self, x: f32, y: f32) -> bool {
        let (right, from, long) = self.track();
        self.bar().is_some() && (0.0..EDGE + EDGE / self.scale.clamp(0.1, 1.0)).contains(&(x - right)) && (from - BAR_ENDS..from + long + BAR_ENDS).contains(&y)
    }

    fn stay_on_wall(&mut self) {
        let end = self.end();
        self.top = self.top.min(end);
        self.scroll = self.scroll.map(|to| to.min(end));
    }

    /// How far to scroll to have the chosen picture in sight, and some of what comes after it, with this much of the
    /// wall open. None: it is in sight already.
    fn reveal(&self, open: f32) -> Option<f64> {
        if let Some(frame) = self.around {
            let at = self.chosen.filter(|&at| self.tiles.get(at).is_some_and(Tile::placed))?;
            let seen: f32 = self.parts(&self.tiles[at]).map(|p| p.h).sum();
            if self.tiles[at].inside && seen > 0.35 * self.tiles[at].at.h {
                return None;
            }
            let before = self.tiles[..at].iter().filter(|t| t.placed()).count();
            return Some(self.ring.best(before, &frame) as f64 * ROW);
        }
        let top = self.top;
        let t = self.chosen.and_then(|at| self.tiles.get(at)).filter(|t| t.placed())?;
        let (height, over) = (open as f64 * (1.0 - 1.0 / ROWS as f64), PAST as f64);
        let (from, to) = (t.goal.y as f64, (t.goal.y + t.goal.h) as f64);
        if from >= top + over.min(top) && to <= top + height {
            return None;
        }
        let after = (t.goal.h as f64 * 0.6).min((height - t.goal.h as f64) * 0.5).max(over);
        let to = if to + after > top + height { to + after - height } else { top };
        Some(to.min(from - over).clamp(0.0, self.end())).filter(|to| (to - top).abs() > 8.0) // (a hair more to see is not worth moving all)
    }

    /// What is in sight, with the scrolling where it glides to: from where, how much.
    fn sight(&self) -> (f32, f32) {
        if self.around.is_some() {
            let (from, to) = self.window();
            return (from, to - from);
        }
        (self.scroll.unwrap_or(self.top) as f32 + self.seen.0, (self.seen.1 - self.seen.0).max(self.page.1 as f32).min(self.open()))
    }

    /// The next thumbnail to make: where it is being scrolled to and in sight (any before a sharper one), nearby, then tiny ones of all
    /// the rest, the nearest first. (its place in `tiles`, its size)
    fn wanted(&self) -> Option<(usize, u32)> {
        let (top, height) = self.sight();
        let near = |t: &Tile, more: f32| t.goal.y + t.goal.h > top - more && t.goal.y < top + height + more;
        let free = |t: &Tile| t.placed() && !t.loading && !t.failed;
        let need = |t: &Tile| {
            let need = t.goal.w.max(t.goal.h).max(self.row) * self.scale;
            SIZES.into_iter().find(|&s| s as f32 >= need * 0.9).unwrap_or(SIZES[SIZES.len() - 1])
        };
        let find = |wants: &dyn Fn(&Tile) -> bool| self.tiles.iter().position(|t| free(t) && wants(t)).map(|i| (i, need(&self.tiles[i])));
        // (Around the picture shown `goal` is where it is now: what goes by on the way is gone before it could be read.)
        let there = self.around.zip(self.scroll).and_then(|(frame, to)| {
            let mut spots = self.ring.spots(&frame, (to / ROW) as f32);
            let comes = |t: &Tile, p: Place| free(t) && t.size == 0 && p.y + p.h > top && p.y < top + height;
            let at = self.tiles.iter().position(|t| t.placed() && spots.next().is_some_and(|s| comes(t, s.place)))?;
            Some((at, need(&self.tiles[at])))
        });
        let found = there.or_else(|| find(&|t| t.size == 0 && near(t, 0.0)));
        // (Thrown about, any at all of what comes next is better than sharper ones of what goes.)
        let found = found.or_else(|| self.scroll.and_then(|_| find(&|t| t.size == 0 && near(t, height)))).or_else(|| find(&|t| t.size < need(t) && near(t, 0.0)));
        found.or_else(|| {
            if self.running >= AHEAD || self.kept() > KEPT / 10 * 9 {
                return None;
            }
            find(&|t| t.size < need(t) && near(t, height)).or_else(|| {
                let middle = top + height * 0.5;
                let away = |t: &Tile| (t.goal.y + t.goal.h * 0.5 - middle).abs();
                let rest = self.tiles.iter().enumerate().filter(|(_, t)| free(t) && t.size == 0);
                rest.min_by(|a, b| away(a.1).total_cmp(&away(b.1))).map(|(i, _)| (i, SIZES[0]))
            })
        })
    }

    /// Bytes of thumbnails there are.
    fn kept(&self) -> usize {
        self.tiles.iter().map(Tile::bytes).sum()
    }

    /// Let go of thumbnails far out of sight when there are too many.
    fn forget(&mut self) {
        let mut kept = self.kept();
        let was = kept;
        let (top, height) = self.sight();
        let middle = top + height * 0.5;
        // (The tiny ones last: a place far away is then not empty when it comes.)
        for tiny in [false, true] {
            while kept > KEPT {
                let away = |t: &Tile| (t.goal.y + t.goal.h * 0.5 - middle).abs();
                let some = |t: &Tile| if tiny { t.bytes() > 0 } else { !matches!(t.thumb, Thumb::None) };
                let Some(far) = self.tiles.iter_mut().filter(|t| some(t)).max_by(|a, b| away(a).total_cmp(&away(b))) else { break };
                if away(far) < height * 2.0 {
                    break;
                }
                kept -= far.bytes();
                far.thumb = Thumb::None;
                if tiny {
                    far.tiny = None;
                }
                (far.size, far.seen) = if far.tiny.is_some() { (SIZES[0], far.seen) } else { (0, 0.0) };
                kept += far.bytes();
            }
        }
        if let Gpu::On(gpu) = &mut self.gpu && kept < was {
            gpu.get_mut().release_empty_pages();
        }
    }

    /// One frame on: is anything still moving?
    fn step(&mut self, seconds: f32) -> bool {
        let k = 1.0 - (-seconds / GLIDE).exp();
        let mut moving = false;
        if self.follow || self.around.is_none() {
            (self.asked, self.turned) = (None, None); // (it goes to the chosen picture now)
        }
        let end = self.end();
        if let Some(asked) = self.asked.as_mut().filter(|_| self.held.is_none()) {
            asked.since += seconds;
            moving = true;
            if asked.since > PAUSE {
                self.scroll = Some(asked.rest(end));
                self.asked = None;
            }
        }
        if let Some(to) = self.scroll.filter(|_| self.around.is_some()) {
            let mut off = (self.top - to) as f32;
            settle(&mut off, 0.0, &mut self.pace, seconds);
            self.top = to + off as f64;
            if off.abs() < 0.3 && self.pace.abs() < 5.0 {
                (self.top, self.scroll, self.pace) = (to, None, 0.0);
            }
            moving = true;
        } else if let Some(to) = self.scroll {
            self.top += (to - self.top) * k as f64;
            if (to - self.top).abs() < 0.5 {
                (self.top, self.scroll) = (to, None);
            }
            moving = true;
        }
        if self.edge.0 != 0.0 {
            settle(&mut self.edge.0, 0.0, &mut self.edge.1, seconds);
            if self.edge.0.abs() < 0.3 && self.edge.1.abs() < 5.0 {
                self.edge = (0.0, 0.0);
            }
            moving = true;
        }
        if let Some(frame) = self.around.filter(|_| self.put_at != self.top) {
            self.put(frame, Put::Scrolled);
        }
        moving |= self.around.is_some() && self.veil(seconds);
        let pointed = self.pointed();
        for t in self.tiles.iter_mut().filter(|t| t.placed()) {
            let lit = f32::from(pointed == Some(t.id));
            if t.lit != lit {
                t.lit = if lit > t.lit { (t.lit + seconds / LIGHT).min(1.0) } else { (t.lit - seconds / LIGHT).max(0.0) };
                moving = true;
            }
            let to = f32::from(t.inside);
            if t.shown != to {
                t.shown = if t.inside { (t.shown + seconds / FADE).min(1.0) } else { (t.shown - seconds / FADE).max(0.0) };
                moving = true;
            }
            if t.at != t.goal {
                let (at, goal, v) = (&mut t.at, t.goal, &mut t.speed);
                for (a, b, v) in [(&mut at.x, goal.x, &mut v.x), (&mut at.y, goal.y, &mut v.y), (&mut at.w, goal.w, &mut v.w), (&mut at.h, goal.h, &mut v.h)] {
                    settle(a, b, v, seconds);
                }
                let off = (t.at.x - t.goal.x).abs().max((t.at.y - t.goal.y).abs()).max((t.at.w - t.goal.w).abs()).max((t.at.h - t.goal.h).abs());
                if off < 0.3 && t.speed.x.abs().max(t.speed.y.abs()) < 5.0 {
                    (t.at, t.speed) = (t.goal, Place::default());
                }
                moving = true;
            }
            if !t.read.is_empty() {
                moving = true; // (handed over with a frame)
            }
            if t.bytes() > 0 && t.seen < 1.0 {
                t.seen = (t.seen + seconds / FADE).min(1.0);
                moving = true;
            }
        }
        moving
    }
}

impl Wall {
    /// Where it lies now (called with every move of the canvas): see `State`.
    pub fn place(&self, seen: (f32, f32), scale: f32, mirror: (bool, bool), values: f32) {
        {
            let mut st = self.imp().state.borrow_mut();
            if (st.seen, st.scale, st.mirror, st.values) == (seen, scale, mirror, values) {
                return;
            }
            (st.seen, st.scale, st.mirror, st.values) = (seen, scale, mirror, values);
            st.stay_on_wall();
        }
        self.work();
        self.queue_draw();
    }

    /// The wall in a window of this size, drawn by the GPU (`State::draw_on_gpu`; call `drawn` after the canvas's own
    /// frame). None: as a widget, by GTK.
    pub fn picture(&self, size: (f32, f32), dpi: f32, to_window: impl Fn(f64, f64) -> (f64, f64)) -> Option<gdk::Texture> {
        let st = &mut *self.imp().state.borrow_mut();
        st.hand_over();
        let was = matches!(st.gpu, Gpu::On(_));
        let texture = st.draw_on_gpu(size, dpi, to_window);
        if was && texture.is_none() {
            self.go_without_gpu(st);
        }
        texture
    }

    /// The canvas has been drawn: send what the GPU has not been sent yet of `picture`.
    pub fn drawn(&self) {
        let st = &mut *self.imp().state.borrow_mut();
        if let Gpu::On(gpu) = &mut st.gpu && !gpu.get_mut().flush() {
            self.go_without_gpu(st);
        }
    }

    fn go_without_gpu(&self, st: &mut State) {
        st.without_gpu();
        // (Not from inside a frame.)
        glib::idle_add_local_once(glib::clone!(#[weak(rename_to = w)] self, move || {
            w.work();
            w.animate();
        }));
    }

    /// Lay the pictures on a page of this size (`State::page`), around the picture shown or under it.
    pub fn set_page(&self, page: (i32, i32), around: Option<Frame>) {
        {
            let mut st = self.imp().state.borrow_mut();
            let (was, had) = (std::mem::replace(&mut st.page, page), std::mem::replace(&mut st.around, around));
            if had == around && was == page {
                return;
            }
            if had.is_some() != around.is_some() {
                // (Another wall: it begins at the chosen picture.)
                for t in &mut st.tiles {
                    (t.goal, t.at, t.speed, t.inside, t.shown) = (Place::default(), Place::default(), Place::default(), false, 0.0);
                }
                (st.top, st.scroll, st.edge, st.follow) = (0.0, None, (0.0, 0.0), true);
            } else if let (Some(frame), true) = (around, was == page) {
                // (Another picture is shown: with it, at once and as a whole, the ring fits around it, and all in it stay.)
                st.put(frame, Put::Refit);
                drop(st);
                self.work();
                return self.animate();
            } else if was.0 > 0 {
                // (Its middle stays where it is, and so does all on it until it glides.)
                let by = (page.0 - was.0) as f32 * 0.5;
                st.edge.0 -= by;
                st.tiles.iter_mut().for_each(|t| t.at.x += by);
            }
        }
        self.lay();
    }

    /// The most of its height that is seen at a time.
    pub fn height(&self) -> f64 {
        let st = self.imp().state.borrow();
        if st.around.is_some() { st.page.1 as f64 } else { st.height.min(st.most()) as f64 }
    }

    /// Place everything anew, and bring it there.
    fn lay(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.page.0 <= 0 || st.page.1 <= 0 {
                return;
            }
            st.lay();
            st.stay_on_wall();
            if st.follow {
                st.scroll = st.reveal(st.open());
            }
        }
        self.work();
        self.animate();
    }

    /// Scroll to the chosen picture if it is not in sight, the canvas being shown whole again.
    pub fn reveal(&self) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.scroll = st.reveal((st.page.1 as f32).min(st.most()));
        }
        self.work();
        self.animate();
    }

    /// The ring is around the picture, and pictures are all along it.
    pub fn rings(&self) -> bool {
        let st = self.imp().state.borrow();
        st.around.is_some() && st.ring.full()
    }

    /// For the performance panel: how many pictures are in sight, how many have a thumbnail, and what those take.
    pub fn costs(&self) -> String {
        let st = self.imp().state.borrow();
        let n = |of: fn(&Tile) -> bool| st.tiles.iter().filter(|t| of(t)).count();
        format!("{} in sight  ·  {} of {} read  ·  {}", n(|t| t.inside && t.shown > 0.0), n(|t| t.size > 0), st.tiles.len(), inku_diag::perf::format_bytes(st.kept() as u64))
    }

    /// Is there more than is open to be seen?
    pub fn scrolls(&self) -> bool {
        self.imp().state.borrow().end() >= 1.0
    }

    /// Around the picture shown: go on by so many notches of the wheel, a row each. A fine wheel says each notch in many parts: the
    /// first brings the row, the others are of the same one. One that says more is one notch too: the system's scroll speed is for pixels.
    pub fn turn(&self, notches: f64) {
        let notches = notches.clamp(-1.0, 1.0);
        {
            let mut st = self.imp().state.borrow_mut();
            let to = st.scroll.unwrap_or(st.top) / ROW;
            // (Turned the other way it begins at the row it is going to.)
            let going = st.turned.filter(|(at, when)| when.elapsed() < TURN && (to - at) * notches.signum() > -LOOSE - 0.01).map(|t| t.0);
            let at = (going.unwrap_or_else(|| to.round()) + notches).clamp(0.0, st.end() / ROW);
            let row = if notches > 0.0 { (at - LOOSE).ceil().max(to) } else { (at + LOOSE).floor().min(to) };
            (st.turned, st.asked, st.follow) = (Some((at, Instant::now())), None, false);
            st.scroll = Some(row.round() * ROW);
        }
        self.work();
        self.animate();
    }

    /// Scroll by this many pixels.
    pub fn scroll(&self, by: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.follow = false; // (the user looks elsewhere now)
            let to = (st.asked.map(|a| a.to).or(st.scroll).unwrap_or(st.top) + by).clamp(0.0, st.end());
            st.ask(to);
            st.scroll = Some(to);
        }
        self.work();
        self.animate();
    }

    /// The scroll bar is taken hold of at this point of the widget, if it is there. (Beside its handle: that comes.)
    pub fn grab(&self, x: f32, y: f32) -> bool {
        {
            let mut st = self.imp().state.borrow_mut();
            let Some(bar) = st.bar().filter(|_| st.on_bar(x, y)) else { return false };
            st.held = Some(if (bar.y..bar.y + bar.h).contains(&y) { y - bar.y } else { bar.h * 0.5 });
        }
        self.pull(y);
        true
    }

    /// The pointer holding the scroll bar is here now. False: it holds none.
    pub fn pull(&self, y: f32) -> bool {
        {
            let mut st = self.imp().state.borrow_mut();
            let Some(held) = st.held else { return false };
            if let Some(bar) = st.bar() {
                let (_, from, long) = st.track();
                let way = (long - bar.h).max(1.0);
                let to = ((y - held - from) / way).clamp(0.0, 1.0) as f64 * st.end();
                st.ask(to);
                (st.top, st.scroll, st.pace) = (to, None, 0.0);
                st.follow = false;
            }
        }
        self.work();
        self.animate();
        true
    }

    /// The scroll bar is let go. False: it was not held.
    pub fn let_go(&self) -> bool {
        let held = self.imp().state.borrow_mut().held.take().is_some();
        if held {
            self.animate(); // (on to a whole row)
        }
        held
    }

    /// The pointer is at this point of the widget (None: not on it): the scroll bar shows it, and so does a picture.
    pub fn point(&self, at: Option<(f32, f32)>) {
        let mut st = self.imp().state.borrow_mut();
        let was = (st.at_bar, st.pointed());
        st.pointer = at;
        st.at_bar = at.is_some_and(|(x, y)| st.on_bar(x, y));
        let now = (st.at_bar, st.pointed());
        if was != now {
            drop(st);
            self.animate();
            if now.1.is_some() {
                self.aim(now.1);
            }
        }
    }

    /// Is there wall at this point of the widget, not only blank canvas under it?
    pub fn covers(&self, x: f32, y: f32) -> bool {
        let st = self.imp().state.borrow();
        !st.tiles.is_empty() && (st.covers(x, y) || st.on_bar(x, y))
    }

    /// Is this point of the widget on the scroll bar?
    pub fn is_bar(&self, (x, y): (f32, f32)) -> bool {
        self.imp().state.borrow().on_bar(x, y)
    }

    /// The picture at this point of the widget.
    pub fn under(&self, x: f32, y: f32) -> Option<usize> {
        self.imp().state.borrow().under(x, y)
    }

    /// Redraw, and go on until everything is in its place.
    fn animate(&self) {
        self.queue_draw();
        if self.imp().ticking.replace(true) {
            return;
        }
        let last = Cell::new(None);
        self.add_tick_callback(move |w, clock| {
            let now = pacing::frame_time(clock);
            let seconds = last.replace(Some(now)).map_or(0.016, |l| (now - l) as f32 / 1e6).min(0.05);
            let seconds = if w.settings().is_gtk_enable_animations() { seconds } else { 1e3 };
            let (moving, on) = {
                let mut st = w.imp().state.borrow_mut();
                let was = st.put_at;
                (st.step(seconds), st.put_at != was)
            };
            if on {
                w.work(); // (others are near now)
            }
            w.queue_draw();
            if moving {
                return glib::ControlFlow::Continue;
            }
            w.imp().ticking.set(false);
            if let Some(f) = w.imp().on_still.borrow().as_ref() {
                f();
            }
            glib::ControlFlow::Break
        });
    }

    /// Read the shapes not known yet, in order: some at a time, so the wall is seen to grow in a slow folder.
    fn read_shapes(&self) {
        let imp = self.imp();
        let next: Vec<(u64, Entry)> = {
            let mut st = imp.state.borrow_mut();
            let next: Vec<_> = st.tiles.iter().filter(|t| !t.placed()).map(|t| (t.id, t.entry.clone())).collect();
            if next.is_empty() || st.shaping {
                return;
            }
            st.shaping = true;
            next
        };
        glib::spawn_future_local(glib::clone!(#[weak(rename_to = w)] self, async move {
            let read = gio::spawn_blocking(move || {
                let (started, next_one) = (Instant::now(), std::sync::atomic::AtomicUsize::new(0));
                let some = || {
                    let mut read = Vec::new();
                    while started.elapsed() < Duration::from_millis(80) || read.is_empty() {
                        let Some((id, entry)) = next.get(next_one.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) else { break };
                        read.push((*id, inku_picture::shape(&entry.path).unwrap_or(1.0)));
                    }
                    read
                };
                // (In order but for the few being read when the time is up: all that were taken are read.)
                std::thread::scope(|all| [(); SHAPERS].map(|()| all.spawn(some)).into_iter().flat_map(|t| t.join().unwrap_or_default()).collect::<Vec<_>>())
            });
            let read = read.await;
            {
                let mut st = w.imp().state.borrow_mut();
                st.shaping = false;
                let Ok(read) = read else { return inku_diag::log::warn("the reader of picture sizes failed, so some are missing from the wall") };
                let read: std::collections::HashMap<u64, f32> = read.into_iter().collect();
                for t in st.tiles.iter_mut().filter(|t| !t.placed()) {
                    t.shape = read.get(&t.id).copied();
                }
            }
            w.lay();
            w.read_shapes();
        }));
    }

    /// Make the thumbnails wanted now, a few at once.
    fn work(&self) {
        loop {
            let (id, path, size) = {
                let mut st = self.imp().state.borrow_mut();
                if st.running >= WORKERS.min((std::thread::available_parallelism().map_or(4, |n| n.get()) as f32 * PROCESSOR) as usize).max(1) {
                    return;
                }
                let Some((at, size)) = st.wanted() else { return };
                st.running += 1;
                (st.tiles[at].loading, st.tiles[at].renamed) = (true, false);
                (st.tiles[at].id, st.tiles[at].entry.path.clone(), size)
            };
            let from: glib::SendWeakRef<Wall> = self.downgrade().into();
            inku_core::compute::spawn_background(move || {
                let made = std::panic::catch_unwind(|| inku_picture::thumbnail(&path, size as i32)).unwrap_or_else(|_| Err("the reader panicked".into()));
                // (Not `invoke`: with the window closed and the main loop over, that would run it here.)
                glib::MainContext::default().spawn(async move {
                    let Some(w) = from.upgrade() else { return };
                    let other_shape = {
                        let mut st = w.imp().state.borrow_mut();
                        st.running -= 1;
                        let other = st.tiles.iter_mut().find(|t| t.id == id).is_some_and(|t| {
                            t.loading = false;
                            match made {
                                Ok(thumb) => {
                                    // (What the file's start said was a guess, or wrong.)
                                    let (w, h) = (thumb[0].w, thumb[0].h);
                                    let shape = w as f32 / h as f32;
                                    let other = t.shape.is_none_or(|s| (s / shape - 1.0).abs() > 0.03) && w.min(h) > 40;
                                    if other {
                                        t.shape = Some(shape);
                                    }
                                    (t.read, t.size) = (thumb, size);
                                    other
                                }
                                // (Renamed under the reader's hands: once more.)
                                Err(_) if t.renamed => false,
                                Err(e) => {
                                    t.failed = true; // (an empty place, and words when it is chosen)
                                    inku_diag::log::note(format!("no thumbnail: {e}"));
                                    false
                                }
                            }
                        });
                        st.forget();
                        other
                    };
                    if other_shape {
                        w.lay();
                    }
                    w.work();
                    w.animate();
                });
            });
        }
    }

    /// `f` is called when the user has chosen another picture.
    pub fn connect_chosen(&self, f: impl Fn() + 'static) {
        self.imp().on_chosen.replace(Some(Box::new(f)));
    }

    /// The pointer has come to this picture (`Tile::id`): if it is still there in a moment, it may be chosen next.
    fn aim(&self, id: Option<u64>) {
        glib::timeout_add_local_once(AIMED, glib::clone!(#[weak(rename_to = w)] self, move || {
            let entry = {
                let st = w.imp().state.borrow();
                st.tiles.iter().find(|t| Some(t.id) == id && st.pointed() == id).map(|t| t.entry.clone())
            };
            if let (Some(entry), Some(f)) = (entry, w.imp().on_aimed.borrow().as_ref()) {
                f(entry);
            }
        }));
    }

    /// `f` is called with a picture the pointer rests on: time to read it.
    pub fn connect_aimed(&self, f: impl Fn(Entry) + 'static) {
        self.imp().on_aimed.replace(Some(Box::new(f)));
    }

    /// `f` is called when everything has come to its place.
    pub fn connect_still(&self, f: impl Fn() + 'static) {
        self.imp().on_still.replace(Some(Box::new(f)));
    }

    pub fn len(&self) -> usize {
        self.imp().state.borrow().tiles.len()
    }

    /// The chosen picture's place, from 0.
    pub fn at(&self) -> Option<usize> {
        self.imp().state.borrow().chosen
    }

    pub fn entry(&self, at: usize) -> Option<Entry> {
        self.imp().state.borrow().tiles.get(at).map(|t| t.entry.clone())
    }

    /// The chosen picture.
    pub fn chosen(&self) -> Option<Entry> {
        self.at().and_then(|at| self.entry(at))
    }

    /// Choose this picture. `go`: scroll to it, if it is not in sight.
    pub fn choose(&self, at: usize, go: bool) {
        {
            let mut st = self.imp().state.borrow_mut();
            if st.chosen.replace(at) == Some(at) {
                return;
            }
            st.follow = go;
            if go {
                st.scroll = st.reveal(st.open());
            }
        }
        self.work();
        self.animate();
        if let Some(f) = self.imp().on_chosen.borrow().as_ref() {
            f();
        }
    }

    /// Choose the next picture, or with -1 the previous one; stops at the ends.
    pub fn step(&self, by: isize) {
        if let Some(to) = self.at().and_then(|at| at.checked_add_signed(by)).filter(|&to| to < self.len()) {
            self.choose(to, true);
        }
    }

    /// Choose the picture under the chosen one, or with `up` the one above it.
    pub fn step_down(&self, up: bool) {
        let to = {
            let st = self.imp().state.borrow();
            let Some(from) = st.chosen.map(|at| &st.tiles[at]) else { return };
            if !from.inside {
                drop(st);
                return self.step(if up { -1 } else { 1 });
            }
            let from = from.goal;
            let middle = from.x + from.w * 0.5;
            // The nearest beyond its edge, one at its middle before one beside that.
            let far = |p: Place| {
                let down = if up { from.y - (p.y + p.h) } else { p.y - (from.y + from.h) };
                let beside = (p.x - middle).max(middle - p.x - p.w).max(0.0);
                (down >= 0.0).then_some(down + beside * 2.0)
            };
            let near = st.tiles.iter().enumerate().filter(|(_, t)| t.placed() && t.inside).filter_map(|(i, t)| Some((i, far(t.goal)?)));
            near.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
        };
        if let Some(to) = to {
            self.choose(to, true);
        }
    }

    /// A picture has another name now, and is the same one.
    pub fn renamed(&self, from: &Entry, to: &Entry) {
        for t in self.imp().state.borrow_mut().tiles.iter_mut().filter(|t| t.entry == *from) {
            (t.entry, t.renamed, t.failed) = (to.clone(), true, false); // (it may have failed for just that)
        }
        self.queue_draw();
    }

    /// Show these pictures. Those that were there stay what they are, and glide to their places. `choose`: the
    /// one to choose if it is there; else the choice stays, and if that one is gone, what took its place is chosen.
    pub fn set(&self, entries: Vec<Entry>, choose: Option<&Path>) {
        let (was, was_at) = (self.chosen(), self.at().unwrap_or(0));
        {
            let mut st = self.imp().state.borrow_mut();
            let same = st.tiles.len() == entries.len() && st.tiles.iter().zip(&entries).all(|(t, e)| t.entry == *e);
            if same && choose.is_none() {
                return;
            }
            let place = |path: &Path| entries.iter().position(|e| e.path == path);
            let chosen = choose.and_then(place).or_else(|| was.and_then(|was| place(&was.path))).unwrap_or(was_at);
            let mut known: std::collections::HashMap<Entry, Tile> = std::mem::take(&mut st.tiles).into_iter().map(|t| (t.entry.clone(), t)).collect();
            for entry in entries {
                let tile = known.remove(&entry).unwrap_or_else(|| {
                    st.made += 1;
                    Tile { id: st.made, entry, shape: None, goal: Place::default(), at: Place::default(), speed: Place::default(), parted: false, tiny: None, thumb: Thumb::None, read: Vec::new(), size: 0, seen: 0.0, lit: 0.0, loading: false, renamed: false, failed: false, inside: false, shown: 0.0, band: 0 }
                });
                st.tiles.push(tile);
            }
            st.chosen = st.tiles.len().checked_sub(1).map(|last| chosen.min(last));
            st.follow = true;
        }
        self.lay();
        self.read_shapes();
    }
}

/// How things stand, for `trial`.
#[cfg(test)]
pub struct Stand {
    /// Where each picture is on the widget (None: not placed yet, or not in the ring), and which have their thumbnails
    /// (or are not in the ring); and how many have been read.
    pub places: Vec<Option<Place>>,
    pub ready: Vec<bool>,
    pub read: usize,
    /// Of those there: where it is, and where it belongs, if that is elsewhere.
    pub astray: Vec<(Place, Place)>,
    /// Where any is seen, also one coming or going.
    pub seen: Vec<Place>,
    /// How much of each is seen (0..1): less of the calm ones, least of those drawn.
    pub opacity: Vec<f32>,
    pub bar: Option<Place>,
    pub veil: f32,
    /// How far pictures look in above the ring, and under it.
    pub peek: (f32, f32),
    pub top: f64,
    pub end: f64,
    pub open: f32,
    pub most: f32,
    pub on_gpu: bool,
    pub moving: bool,
}

#[cfg(test)]
impl Wall {
    pub fn stand(&self) -> Stand {
        let st = self.imp().state.borrow();
        let place = |t: &Tile| (t.placed() && t.inside).then(|| Place { y: t.at.y - st.past(), ..t.at });
        Stand {
            places: st.tiles.iter().map(place).collect(),
            ready: st.tiles.iter().map(|t| t.seen >= 1.0 || t.failed || (st.around.is_some() && t.placed() && !t.inside)).collect(),
            read: st.tiles.iter().filter(|t| t.size > 0).count(),
            astray: st.tiles.iter().filter(|t| t.inside && t.at != t.goal).map(|t| (t.at, t.goal)).collect(),
            seen: st.tiles.iter().filter(|t| t.shown > 0.0).flat_map(|t| st.parts(t)).collect(),
            opacity: st.tiles.iter().map(Tile::opacity).collect(),
            bar: st.bar(),
            veil: st.veil,
            peek: st.around.map_or((0.0, 0.0), |frame| {
                let (all, seen) = (frame.bounds(), || st.tiles.iter().filter(|t| t.shown > 0.0).flat_map(|t| st.parts(t)));
                (seen().map(|p| all.y - p.y).fold(0.0, f32::max), seen().map(|p| p.y + p.h - all.y - all.h).fold(0.0, f32::max))
            }),
            top: st.top,
            end: st.end(),
            open: st.open(),
            most: st.most(),
            on_gpu: matches!(st.gpu, Gpu::On(_)),
            moving: self.imp().ticking.get(),
        }
    }
}
