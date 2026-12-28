//! The pictures to choose from: a wall of all of them, placed by `bricks` and drawn here, lying on the canvas of
//! `view` right under the picture shown (which moves, zooms and turns it, and hands it the wheel and the clicks).
//! It is built in the pictures' order as their shapes become known; whatever changes later glides into place.
//! Only some rows are seen at a time, the last of them fading; the rest is scrolled to, by the bar at its right.
//! Thumbnails are made first for what is in sight, as sharp as they are large there, then small ones of the rest.
//! They live on the GPU, which draws them all as one picture (`inku_compositor::Pictures`); without it GTK does.

use crate::bricks::{self, Place};
use crate::folder::Entry;
use gtk4 as gtk;
use gtk::{gdk, gio, glib, graphene, gsk, prelude::*, subclass::prelude::*};
use inku_compositor::{Affine, PictureDraw, PictureFrame, PictureLevel, PictureMark, PictureSlot, Pictures, PICTURE_SIDES};
use inku_picture::Small;
use inku_render::scene::valued;
use inku_ui::theme;
use std::cell::{Cell, RefCell};
use std::path::Path;
use std::time::{Duration, Instant};

/// Beside the wall (at the right the scroll bar is in it) and at its end.
const EDGE: f32 = 14.0;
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
const ROUND: f32 = 6.0;
const FRAME: f32 = 3.0;
/// Seconds in which scrolling covers most (63%) of its way; the pace of pictures going to another place, which start and
/// stop softly; and seconds in which a thumbnail fades in.
const GLIDE: f32 = 0.09;
const SETTLE: f32 = 0.11;
const FADE: f32 = 0.18;
/// Thumbnail sizes (the longer side, pixels).
const SIZES: [u32; 4] = PICTURE_SIDES;
/// Thumbnails made at once, of those in sight (at most half the processor: the picture shown is read beside
/// them, and the user may be drawing in inku) and of the rest.
const WORKERS: usize = 8;
const AHEAD: usize = 2;
/// Bytes of thumbnails kept; the farthest from what is in sight go first.
const KEPT: usize = 256 << 20;
/// Bytes of thumbnails given to the GPU in one frame, about.
const UPLOADS: isize = 8 << 20;
/// How much of a picture marked as drawn is seen, and of the text colour in a place still empty.
const DIMMED: f64 = 0.4;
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
    /// One just read, the sharpest size first; until it is handed over the one before is shown.
    read: Vec<Small>,
    /// The size its thumbnail was asked for.
    size: u32,
    /// How far it has faded in.
    seen: f32,
    loading: bool,
    failed: bool,
}

impl Tile {
    fn placed(&self) -> bool {
        self.shape.is_some()
    }

    fn bytes(&self) -> usize {
        match &self.thumb {
            Thumb::None => 0,
            Thumb::Gpu(slot) => slot.bytes(),
            Thumb::Gtk(sizes) => sizes.iter().map(|p| p.width() as usize * p.height() as usize * 4).sum(),
        }
    }
}

#[derive(Default)]
pub struct State {
    /// In their order; one is left out of the wall until its shape is known.
    tiles: Vec<Tile>,
    chosen: Option<usize>,
    /// The pictures (`Tile::id`) that start a row.
    rows: Vec<u64>,
    /// (`bricks::Wall::made`)
    laid: (f32, f32),
    height: f32,
    /// How high `ROWS` rows are, about.
    most: f32,
    /// How wide it is, and how much of its height there is room for.
    page: (i32, i32),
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

impl State {
    fn draw(&self, snap: &gtk::Snapshot) {
        let theme = theme::now();
        let (open, (above, below)) = (self.open(), self.fades());
        snap.push_mask(gsk::MaskMode::Alpha);
        let stop = |at: f32, seen: f32| gsk::ColorStop::new(at / open, gdk::RGBA::new(0.0, 0.0, 0.0, seen));
        let ends = [stop(0.0, if above > 0.0 { 0.0 } else { 1.0 }), stop(above, 1.0), stop(open - below, 1.0), stop(open, if below > 0.0 { 0.0 } else { 1.0 })];
        snap.append_linear_gradient(&graphene::Rect::new(0.0, 0.0, self.page.0 as f32, open), &graphene::Point::new(0.0, 0.0), &graphene::Point::new(0.0, open), &ends);
        snap.pop();
        snap.save();
        snap.translate(&graphene::Point::new(0.0, -self.top as f32));
        // (Shown larger or smaller, edges fall between pixels and the ground would shine through: a little over
        // the next one.)
        let over = if self.scale.fract() == 0.0 { 0.0 } else { 0.5 / self.scale };
        let round = if ROUND * self.scale > 1.2 { ROUND } else { 0.0 }; // (too small to be seen: no clip to work out)
        for (t, area, whole) in self.in_sight(over) {
            if t.entry.is_drawn() {
                snap.push_opacity(DIMMED);
            }
            if round > 0.0 {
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
            if round > 0.0 {
                snap.pop();
            }
            if t.entry.is_drawn() {
                snap.pop();
            }
        }
        if let Some((p, line)) = self.frame() {
            let frame = gsk::RoundedRect::from_rect(graphene::Rect::new(p.x, p.y, p.w, p.h), ROUND);
            snap.append_border(&frame, &[line; 4], &[theme::rgba(theme.chosen, 1.0); 4]);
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

    /// The tiles in the window: each with its place (`over` larger to the right and down) and, in the middle of
    /// that, where its picture goes: whole, and as large as the tile unless its shape is an odd one.
    fn in_sight(&self, over: f32) -> impl Iterator<Item = (&Tile, graphene::Rect, graphene::Rect)> {
        let (from, to) = (self.top as f32 + self.seen.0, self.top as f32 + self.seen.1.min(self.open()));
        self.tiles.iter().filter(move |t| t.placed() && t.at.y + t.at.h >= from && t.at.y <= to).map(move |t| {
            let (w, h) = (t.at.w + over, t.at.h + over);
            let shape = t.shape.unwrap_or(1.0);
            let near = |whole: f32, part: f32| if whole - part < 1.5 + over { whole } else { part };
            let (pw, ph) = (near(w, w.min(h * shape)), near(h, h.min(w / shape)));
            let whole = graphene::Rect::new(t.at.x + (w - pw) * 0.5, t.at.y + (h - ph) * 0.5, pw, ph);
            (t, graphene::Rect::new(t.at.x, t.at.y, w, h), whole)
        })
    }

    /// Where the chosen picture's frame goes, and how wide it is.
    fn frame(&self) -> Option<(Place, f32)> {
        let chosen = self.chosen.and_then(|at| self.tiles.get(at)).filter(|t| t.placed())?;
        Some((chosen.at, FRAME / self.scale.min(1.0)))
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
                    gpu.get_mut().upload(&sizes).map_or_else(|| std::mem::take(&mut t.thumb), Thumb::Gpu)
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
        let colour = |(r, g, b): theme::Rgb, a: f32| [r * a, g * a, b * a, a];
        let (theme, top) = (theme::now(), self.top);
        let list = |r: &graphene::Rect| [r.x(), r.y(), r.width(), r.height()];
        let pictures = self.in_sight(if self.scale.fract() == 0.0 { 0.0 } else { 0.5 / self.scale }).map(|(t, area, whole)| {
            let slot = if let Thumb::Gpu(slot) = &t.thumb { Some(slot) } else { None };
            PictureDraw { rect: list(if slot.is_some() { &whole } else { &area }), slot, shown: t.seen, opacity: if t.entry.is_drawn() { DIMMED as f32 } else { 1.0 } }
        });
        let chosen = self.frame().map(|(p, line)| PictureMark { rect: [p.x, p.y, p.w, p.h], line, round: ROUND, colour: colour(theme.chosen, 1.0), fades: true });
        let bar = self.bar().map(|b| PictureMark { rect: [b.x, b.y + top as f32, b.w, b.h], line: BAR, round: BAR * 0.5, colour: colour(theme.text, self.bar_seen()), fades: false });
        let frame = PictureFrame {
            size,
            scale: dpi,
            to_screen: Affine::from_fn(|x, y| to_window(x, y - top)),
            sight: (top as f32, top as f32 + self.open()),
            fades: self.fades(),
            round: ROUND,
            mirror: self.mirror,
            blank: colour(theme.text, BLANK),
            pictures: pictures.collect(),
            marks: chosen.into_iter().chain(bar).collect(),
        };
        gpu.borrow_mut().render(&frame)
    }

    /// The GPU draws no more: its thumbnails went with it, and are made again for GTK.
    fn without_gpu(&mut self) {
        self.gpu = Gpu::Off;
        for t in self.tiles.iter_mut().filter(|t| matches!(t.thumb, Thumb::Gpu(_))) {
            (t.thumb, t.size, t.seen) = (Thumb::None, 0, 0.0);
        }
    }

    /// The picture at a point of the widget.
    fn under(&self, x: f32, y: f32) -> Option<usize> {
        if !(0.0..self.open()).contains(&y) {
            return None;
        }
        let y = y + self.top as f32;
        self.tiles.iter().position(|t| t.placed() && (t.at.x..t.at.x + t.at.w).contains(&x) && (t.at.y..t.at.y + t.at.h).contains(&y))
    }

    /// Everything to its place, for the wall's size and the shapes known now.
    fn lay(&mut self) {
        let size = (self.page.0 as f32 - 2.0 * EDGE, self.page.1 as f32 - EDGE);
        let known: Vec<usize> = (0..self.tiles.len()).filter(|&i| self.tiles[i].placed()).collect();
        let shapes: Vec<f32> = known.iter().filter_map(|&i| self.tiles[i].shape).map(|s| s.clamp(SHAPES.0, SHAPES.1)).collect();
        let were: std::collections::HashSet<u64> = self.rows.iter().copied().collect();
        let rows: Vec<usize> = (0..known.len()).filter(|&k| were.contains(&self.tiles[known[k]].id)).collect();
        let wall = bricks::lay(&shapes, size, (&rows, self.laid));
        let still = self.anchor();
        self.laid = wall.made;
        self.rows = wall.rows.iter().map(|&k| self.tiles[known[k]].id).collect();
        self.height = wall.height + EDGE;
        self.most = ROWS * wall.places.iter().map(|p| p.h).sum::<f32>() / wall.places.len().max(1) as f32;
        for (&i, p) in known.iter().zip(&wall.places) {
            let t = &mut self.tiles[i];
            let new = t.goal == Place::default();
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
        (self.height - self.open()).max(0.0) as f64
    }

    /// How much of its height is open to be seen: as far as the window goes, up to `ROWS` rows.
    fn open(&self) -> f32 {
        (self.page.1 as f32).max(self.seen.1).min(self.most).max(1.0)
    }

    /// Over how much of that it fades: at the top, and at the bottom (not where it ends).
    fn fades(&self) -> (f32, f32) {
        (PAST.min(self.top as f32), (self.open() / ROWS).min((self.end() - self.top).max(0.0) as f32))
    }

    /// The scroll bar's handle on the widget, if there is anything to scroll.
    fn bar(&self) -> Option<Place> {
        let (open, end) = (self.open(), self.end() as f32);
        let track = open - 2.0 * BAR_ENDS;
        if end < 1.0 || track < BAR_LEAST {
            return None;
        }
        let h = (track * open / self.height).max(BAR_LEAST);
        Some(Place { x: self.page.0 as f32 + self.edge.0 - (EDGE + BAR) * 0.5, y: BAR_ENDS + (track - h) * self.top as f32 / end, w: BAR, h })
    }

    fn bar_seen(&self) -> f32 {
        if self.at_bar || self.held.is_some() { BAR_SEEN.1 } else { BAR_SEEN.0 }
    }

    /// Is this point of the widget at the scroll bar? (Anywhere along it, and a bit beside it.)
    fn on_bar(&self, x: f32, y: f32) -> bool {
        let x = x - self.page.0 as f32;
        self.bar().is_some() && (-EDGE..EDGE / self.scale.clamp(0.1, 1.0)).contains(&x) && (0.0..self.open()).contains(&y)
    }

    fn stay_on_wall(&mut self) {
        let end = self.end();
        self.top = self.top.min(end);
        self.scroll = self.scroll.map(|to| to.min(end));
    }

    /// How far to scroll to have the chosen picture in sight, and some of what comes after it, with this much of the
    /// wall open. None: it is in sight already.
    fn reveal(&self, open: f32) -> Option<f64> {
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
        (self.scroll.unwrap_or(self.top) as f32 + self.seen.0, (self.seen.1 - self.seen.0).max(self.page.1 as f32).min(self.open()))
    }

    /// The next thumbnail to make: in sight (any before a sharper one), nearby, then small ones of all the rest,
    /// from the top. (its place in `tiles`, its size)
    fn wanted(&self) -> Option<(usize, u32)> {
        let (top, height) = self.sight();
        let near = |t: &Tile, more: f32| t.goal.y + t.goal.h > top - more && t.goal.y < top + height + more;
        let free = |t: &Tile| t.placed() && !t.loading && !t.failed;
        let need = |t: &Tile| {
            let need = t.goal.w.max(t.goal.h) * self.scale;
            SIZES.into_iter().find(|&s| s as f32 >= need * 0.9).unwrap_or(SIZES[3])
        };
        let find = |wants: &dyn Fn(&Tile) -> bool| self.tiles.iter().position(|t| free(t) && wants(t)).map(|i| (i, need(&self.tiles[i])));
        find(&|t| t.size == 0 && near(t, 0.0)).or_else(|| find(&|t| t.size < need(t) && near(t, 0.0))).or_else(|| {
            let ahead = self.running < AHEAD && self.kept() < KEPT / 2;
            let next = ahead.then(|| find(&|t| t.size < need(t) && near(t, height))).flatten();
            next.or_else(|| ahead.then(|| find(&|t| t.size == 0)).flatten().map(|(i, _)| (i, SIZES[0])))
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
        while kept > KEPT {
            let away = |t: &Tile| (t.goal.y + t.goal.h * 0.5 - middle).abs();
            let Some(far) = self.tiles.iter_mut().filter(|t| t.bytes() > 0).max_by(|a, b| away(a).total_cmp(&away(b))) else { break };
            if away(far) < height * 2.0 {
                break;
            }
            kept -= far.bytes();
            (far.thumb, far.size, far.seen) = (Thumb::None, 0, 0.0);
        }
        if let Gpu::On(gpu) = &mut self.gpu && kept < was {
            gpu.get_mut().release_empty_pages();
        }
    }

    /// One frame on: is anything still moving?
    fn step(&mut self, seconds: f32) -> bool {
        let k = 1.0 - (-seconds / GLIDE).exp();
        let mut moving = false;
        if let Some(to) = self.scroll {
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
        for t in self.tiles.iter_mut().filter(|t| t.placed()) {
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

    /// Lay the pictures on a page of this size (`State::page`).
    pub fn set_page(&self, page: (i32, i32)) {
        {
            let mut st = self.imp().state.borrow_mut();
            let was = std::mem::replace(&mut st.page, page);
            if was == page {
                return;
            }
            // (Its middle stays where it is, and so does all on it until it glides.)
            let by = (page.0 - was.0) as f32 * 0.5;
            if was.0 > 0 {
                st.edge.0 -= by;
                st.tiles.iter_mut().for_each(|t| t.at.x += by);
            }
        }
        self.lay();
    }

    /// The most of its height that is seen at a time.
    pub fn height(&self) -> f64 {
        let st = self.imp().state.borrow();
        st.height.min(st.most) as f64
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
            st.scroll = st.reveal((st.page.1 as f32).min(st.most));
        }
        self.work();
        self.animate();
    }

    /// Is there more than is open to be seen?
    pub fn scrolls(&self) -> bool {
        self.imp().state.borrow().end() >= 1.0
    }

    /// Scroll by this many pixels.
    pub fn scroll(&self, by: f64) {
        {
            let mut st = self.imp().state.borrow_mut();
            st.follow = false; // (the user looks elsewhere now)
            st.scroll = Some((st.scroll.unwrap_or(st.top) + by).clamp(0.0, st.end()));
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
                let way = (st.open() - 2.0 * BAR_ENDS - bar.h).max(1.0);
                (st.top, st.scroll) = (((y - held - BAR_ENDS) / way).clamp(0.0, 1.0) as f64 * st.end(), None);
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
        self.queue_draw();
        held
    }

    /// The pointer is at this point of the widget (None: not on it): the scroll bar shows it.
    pub fn point(&self, at: Option<(f32, f32)>) {
        let mut st = self.imp().state.borrow_mut();
        st.pointer = at;
        let now = at.is_some_and(|(x, y)| st.on_bar(x, y));
        if std::mem::replace(&mut st.at_bar, now) != now {
            drop(st);
            self.queue_draw();
        }
    }

    /// Is there wall at this point of the widget, not only blank canvas under it?
    pub fn covers(&self, x: f32, y: f32) -> bool {
        let st = self.imp().state.borrow();
        let inside = (0.0..st.page.0 as f32).contains(&x) && (0.0..st.open().min(st.height - st.top as f32)).contains(&y);
        !st.tiles.is_empty() && (inside || st.on_bar(x, y))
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
            let now = clock.frame_time();
            let seconds = last.replace(Some(now)).map_or(0.016, |l| (now - l) as f32 / 1e6).min(0.05);
            let seconds = if w.settings().is_gtk_enable_animations() { seconds } else { 1e3 };
            let moving = w.imp().state.borrow_mut().step(seconds);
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
                let started = Instant::now();
                let mut read = Vec::new();
                for (id, entry) in next {
                    read.push((id, inku_picture::shape(&entry.path).unwrap_or(1.0)));
                    if started.elapsed() > Duration::from_millis(80) {
                        break;
                    }
                }
                read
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
                if st.running >= WORKERS.min(std::thread::available_parallelism().map_or(4, |n| n.get()) / 2).max(1) {
                    return;
                }
                let Some((at, size)) = st.wanted() else { return };
                st.running += 1;
                st.tiles[at].loading = true;
                (st.tiles[at].id, st.tiles[at].entry.path.clone(), size)
            };
            glib::spawn_future_local(glib::clone!(#[weak(rename_to = w)] self, async move {
                let from = path.clone();
                let made = gio::spawn_blocking(move || inku_picture::thumbnail(&from, size as i32)).await.unwrap_or_else(|_| Err("the reader panicked".into()));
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
                            Err(_) if t.entry.path != path => false,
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
            }));
        }
    }

    /// `f` is called when the user has chosen another picture.
    pub fn connect_chosen(&self, f: impl Fn() + 'static) {
        self.imp().on_chosen.replace(Some(Box::new(f)));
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
            let Some(from) = st.chosen.map(|at| st.tiles[at].goal) else { return };
            let middle = from.x + from.w * 0.5;
            // The nearest beyond its edge, one at its middle before one beside that.
            let far = |p: Place| {
                let down = if up { from.y - (p.y + p.h) } else { p.y - (from.y + from.h) };
                let beside = (p.x - middle).max(middle - p.x - p.w).max(0.0);
                (down >= 0.0).then_some(down + beside * 2.0)
            };
            let near = st.tiles.iter().enumerate().filter(|(_, t)| t.placed()).filter_map(|(i, t)| Some((i, far(t.goal)?)));
            near.min_by(|a, b| a.1.total_cmp(&b.1)).map(|(i, _)| i)
        };
        if let Some(to) = to {
            self.choose(to, true);
        }
    }

    /// A picture has another name now, and is the same one.
    pub fn renamed(&self, from: &Entry, to: &Entry) {
        for t in self.imp().state.borrow_mut().tiles.iter_mut().filter(|t| t.entry == *from) {
            t.entry = to.clone();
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
                    Tile { id: st.made, entry, shape: None, goal: Place::default(), at: Place::default(), speed: Place::default(), thumb: Thumb::None, read: Vec::new(), size: 0, seen: 0.0, loading: false, failed: false }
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
    /// Where each picture is on the widget (None: not placed yet), and which have their thumbnails.
    pub places: Vec<Option<Place>>,
    pub ready: Vec<bool>,
    pub bar: Option<Place>,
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
        let place = |t: &Tile| t.placed().then(|| Place { y: t.at.y - st.top as f32, ..t.at });
        Stand {
            places: st.tiles.iter().map(place).collect(),
            ready: st.tiles.iter().map(|t| t.seen >= 1.0 || t.failed).collect(),
            bar: st.bar(),
            top: st.top,
            end: st.end(),
            open: st.open(),
            most: st.most,
            on_gpu: matches!(st.gpu, Gpu::On(_)),
            moving: self.imp().ticking.get(),
        }
    }
}
