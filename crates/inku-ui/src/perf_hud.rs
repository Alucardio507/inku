//! What a window costs, shown while it runs: a line for its title, and a panel over the canvas (`PerfHud`).
//!
//! Every window has the same head: the frame rate against the screen's, how evenly frames come, what a frame's work is
//! made of, and each of the last frames as a bar. Under it are lines (`Line`), each asked once a second what happened since:
//! those here are true of any program, an app adds what only it has. A line says nothing when it knows nothing: no number
//! stands there that was measured some other time.
//!
//! The panel must not cost what it measures. It is one widget that draws itself, a few times a second, and is shown as a
//! picture in between (`Kept`): labels were laid out and drawn letter by letter in every frame of the canvas under them, ten
//! times the rest of the window. Switched off, nothing here runs. It never takes input.

use crate::kept::Kept;
use crate::theme::{self, Rgb};
use gtk::subclass::prelude::*;
use gtk::{gdk, gio, glib, graphene, gsk, pango, prelude::*};
use gtk4 as gtk;
use inku_diag::perf::{self, Frame, FrameStats, Totals, Used};
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

/// How often the numbers change: to be read.
const EVERY: Duration = Duration::from_millis(200);
/// Nothing was painted for this long while the UI thread was free: the window rests. Sooner than the other: it cannot be told yet.
const RESTS: Duration = Duration::from_millis(100);
const MAYBE: Duration = Duration::from_millis(40);
/// And those of the lines, which are counted over this long.
const SPAN: Duration = Duration::from_secs(1);

/// The panel (logical px): how wide, the room at its sides, where text begins after a line's name, how tall a line is.
const WIDE: f32 = 316.0;
const EDGE: f32 = 13.0;
const INDENT: f32 = 56.0;
const TALL: f32 = 18.0;
/// The bars: how far down, how wide, how tall.
const GRAPH: (f32, f32, f32) = (74.0, WIDE - 2.0 * EDGE, 64.0);
/// Where the lines begin.
const HEAD: f32 = 206.0;

// ---- lines ----

/// What was counted from one moment to another.
pub struct Span {
    pub before: Totals,
    pub now: Totals,
    /// Frames of this window in it.
    pub frames: u64,
    seconds: f64,
    used: (Used, Used),
}

impl Span {
    /// How many of these there were.
    pub fn n(&self, of: impl Fn(&Totals) -> u64) -> f64 {
        of(&self.now).saturating_sub(of(&self.before)) as f64
    }

    pub fn a_second(&self, of: impl Fn(&Totals) -> u64) -> f64 {
        self.n(of) / self.seconds
    }

    /// Of `per`, the mean share of `of`. None: there was none.
    pub fn each(&self, of: impl Fn(&Totals) -> u64, per: impl Fn(&Totals) -> u64) -> Option<f64> {
        let n = self.n(per);
        (n > 0.0).then(|| self.n(of) / n)
    }

    /// How long something the kernel counts went on.
    fn spent(&self, of: impl Fn(&Used) -> Option<Duration>) -> Option<Duration> {
        of(&self.used.1)?.checked_sub(of(&self.used.0)?)
    }

    /// The same as a share of the time.
    fn share(&self, of: impl Fn(&Used) -> Option<Duration>) -> Option<f64> {
        Some(self.spent(of)?.as_secs_f64() / (self.used.1.at - self.used.0.at).as_secs_f64())
    }
}

/// One line of the panel: its name, and what it says of a span (None: it is not there then).
pub struct Line(pub &'static str, pub Box<dyn Fn(&Span) -> Option<String>>);

impl Line {
    pub fn new(name: &'static str, says: impl Fn(&Span) -> Option<String> + 'static) -> Line {
        Line(name, Box::new(says))
    }
}

/// How busy the processor is with this program, and the GPU.
fn processor() -> Line {
    Line::new("CPU", |s| Some(format!("interface {}  ·  all threads {}", percent(s.share(|u| u.ui)?), percent(s.share(|u| u.all)?))))
}

fn gpu() -> Line {
    Line::new("GPU", |s| {
        let (busy, spent) = (s.share(|u| u.gpu)?, s.spent(|u| u.gpu)?);
        let each = if s.frames > 0 { format!("  ·  {} ms a frame", ms(spent.as_secs_f64() * 1e3 / s.frames as f64)) } else { String::new() };
        Some(format!("busy {}{each}", percent(busy)))
    })
}

fn memory() -> Line {
    Line::new("Memory", |s| {
        let vram = s.used.1.vram.map_or(String::new(), |v| format!("  ·  video {}", perf::format_bytes(v)));
        Some(format!("{}{vram}", perf::format_bytes(s.used.1.ram?)))
    })
}

/// Tiles of the picture going to the GPU, and zoomed-out ones being made.
fn tiles() -> Line {
    Line::new("Tiles", |s| {
        let up = |t: &Totals| t.tex_uploads + t.gpu_tile_uploads;
        let sent = (s.n(up) > 0.0).then(|| format!("{:.0}/s sent, {}", s.a_second(up), rate(s.a_second(|t| t.tex_bytes + t.gpu_upload_bytes))));
        let made = (s.n(|t| t.mip_tiles) > 0.0).then(|| format!("{:.0}/s made", s.a_second(|t| t.mip_tiles)));
        Some([sent, made].into_iter().flatten().reduce(|a, b| format!("{a}  ·  {b}")).unwrap_or_else(|| "at rest".into()))
    })
}

/// What went wrong in the span, each on a line of its own.
fn trouble(s: &Span) -> Vec<String> {
    let of = |n: f64, one: &str, many: &str| (n > 0.0).then(|| format!("{n:.0} {}", if n == 1.0 { one } else { many }));
    [
        of(s.n(|t| t.hole_frames), "frame with holes", "frames with holes"),
        of(s.n(|t| t.cpu_pictures), "frame drawn by the CPU", "frames drawn by the CPU"),
        of(s.n(|t| t.mip_cpu_tiles), "zoomed-out tile made by the CPU", "zoomed-out tiles made by the CPU"),
        of(s.n(|t| t.verify_mismatches), "stroke pixel unlike the document", "stroke pixels unlike the document"),
        of(s.n(|t| t.frame_tiles_wrong), "tile of a frame wrong", "tiles of frames wrong"),
    ]
    .into_iter()
    .flatten()
    .collect()
}

// ---- how numbers are written ----

/// Milliseconds with as many decimals as are worth reading.
pub fn ms(v: f64) -> String {
    let decimals = if v < 0.1 { 3 } else if v < 1.0 { 2 } else { usize::from(v < 100.0) };
    format!("{v:.decimals$}")
}

fn percent(share: f64) -> String {
    format!("{:.0}%", share * 100.0)
}

/// Bytes a second.
fn rate(bytes: f64) -> String {
    let kb = bytes / 1024.0;
    if kb < 1024.0 { format!("{kb:.0} KB/s") } else { format!("{:.1} MB/s", kb / 1024.0) }
}

/// How good a frame of `ms` is on a screen with `budget` ms for each.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Grade {
    Smooth,
    Uneven,
    Jank,
}

impl Grade {
    fn of(ms: f32, budget: f32) -> Grade {
        if ms <= budget * 1.25 {
            Grade::Smooth
        } else if ms <= budget * 2.2 {
            Grade::Uneven
        } else {
            Grade::Jank
        }
    }

    fn colour(self) -> Rgb {
        let theme = theme::now();
        match self {
            Grade::Smooth => theme.good,
            Grade::Uneven => theme.caution,
            Grade::Jank => theme.danger,
        }
    }
}

// ---- the panel ----

/// What the panel shows.
#[derive(Clone, Default, PartialEq)]
struct Said {
    frames: Vec<Frame>,
    /// Of the last second (None: the window rests).
    lately: Option<FrameStats>,
    /// The screen's refresh rate, and how many of our frames a second it showed.
    hz: Option<f64>,
    shown: Option<f64>,
    lines: Vec<(&'static str, String)>,
    trouble: Vec<String>,
}

impl Said {
    fn tall(&self) -> f32 {
        HEAD + TALL * (self.lines.len() + self.trouble.len()) as f32 + EDGE - 4.0
    }
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Panel {
        pub(super) said: RefCell<Said>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Panel {
        const NAME: &'static str = "InkPerfPanel";
        type Type = super::Panel;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for Panel {}

    impl WidgetImpl for Panel {
        fn measure(&self, orientation: gtk::Orientation, _: i32) -> (i32, i32, i32, i32) {
            let side = if orientation == gtk::Orientation::Horizontal { WIDE } else { self.said.borrow().tall() } as i32;
            (side, side, -1, -1)
        }

        fn snapshot(&self, snap: &gtk::Snapshot) {
            let pen = Pen { snap, layout: self.obj().create_pango_layout(None) };
            pen.panel(&self.said.borrow());
        }
    }
}

glib::wrapper! {
    pub struct Panel(ObjectSubclass<imp::Panel>) @extends gtk::Widget, @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

/// Where on a line a text is held.
#[derive(Clone, Copy)]
enum At {
    Left(f32),
    Right(f32),
}

struct Pen<'a> {
    snap: &'a gtk::Snapshot,
    layout: pango::Layout,
}

impl Pen<'_> {
    /// `text` with its middle at `y`. How wide it is.
    fn text(&self, text: &str, at: At, y: f32, (size, bold): (f64, bool), colour: gdk::RGBA) -> f32 {
        let mut font = self.layout.context().font_description().unwrap_or_default();
        font.set_absolute_size(size * pango::SCALE as f64);
        font.set_weight(if bold { pango::Weight::Bold } else { pango::Weight::Medium });
        self.layout.set_font_description(Some(&font));
        // (Digits all as wide: what changes does not shake.)
        let digits = pango::AttrList::new();
        digits.insert(pango::AttrFontFeatures::new("tnum"));
        self.layout.set_attributes(Some(&digits));
        self.layout.set_text(text);
        // (Too long: it ends in dots, not at the edge.)
        self.layout.set_ellipsize(pango::EllipsizeMode::End);
        self.layout.set_width(if let At::Left(x) = at { ((WIDE - EDGE - x) * pango::SCALE as f32) as i32 } else { -1 });
        let (w, h) = self.layout.pixel_size();
        let x = match at {
            At::Left(x) => x,
            At::Right(x) => x - w as f32,
        };
        self.snap.save();
        self.snap.translate(&graphene::Point::new(x, (y - h as f32 * 0.5).round()));
        self.snap.append_layout(&self.layout, &colour);
        self.snap.restore();
        w as f32
    }

    fn panel(&self, said: &Said) {
        let t = theme::now();
        let (ink, dim) = (theme::rgba(t.text, 1.0), theme::rgba(t.dim, 1.0));
        let all = gsk::RoundedRect::from_rect(graphene::Rect::new(0.0, 0.0, WIDE, said.tall()), 14.0);
        self.snap.append_outset_shadow(&all, &gdk::RGBA::new(0.0, 0.0, 0.0, 0.3), 0.0, 6.0, 0.0, 20.0);
        self.snap.push_rounded_clip(&all);
        self.snap.append_color(&theme::rgba(t.ground, 1.0), all.bounds());

        // The rate, what it is measured against, and how evenly frames come.
        let budget = 1e3 / said.hz.unwrap_or(60.0) as f32;
        let grade = said.lately.map(|st| Grade::of(st.p99_ms, budget));
        let fps = said.lately.map_or("–".into(), |st| format!("{:.0}", 1e3 / st.avg_ms));
        let w = self.text(&fps, At::Left(EDGE), 29.0, (30.0, true), grade.map_or(dim, |g| theme::rgba(g.colour(), 1.0)));
        self.text("frames a second", At::Left(EDGE + w + 9.0), 22.0, (11.0, true), dim);
        let screen = match (said.hz, said.shown) {
            (Some(hz), Some(shown)) => format!("screen {hz:.0} Hz, showed {shown:.0}"),
            (Some(hz), None) => format!("screen {hz:.0} Hz"),
            _ => String::new(),
        };
        self.text(&screen, At::Left(EDGE + w + 9.0), 38.0, (11.0, false), dim);
        let word = grade.map_or("idle".into(), |g| format!("{g:?}").to_lowercase());
        self.text(&word, At::Right(WIDE - EDGE), 22.0, (12.0, true), grade.map_or(dim, |g| theme::rgba(g.colour(), 1.0)));

        // What a frame's work is made of, above the bars that show the same of each.
        if let Some(st) = said.lately {
            let mut x = EDGE;
            for (share, text) in [(1.0, format!("canvas {}", ms(st.draw_ms as f64))), (0.55, format!("window {}", ms((st.work_ms - st.draw_ms).max(0.0) as f64)))] {
                self.snap.append_color(&theme::rgba(t.good, share), &graphene::Rect::new(x, 57.0, 8.0, 8.0));
                x += 12.0 + self.text(&text, At::Left(x + 12.0), 61.0, (11.0, false), ink) + 12.0;
            }
            self.text(&format!("{} of {} ms", ms(st.work_ms as f64), ms(budget as f64)), At::Right(WIDE - EDGE), 61.0, (11.0, true), ink);
        } else {
            self.text("nothing is being painted", At::Left(EDGE), 61.0, (11.0, false), dim);
        }
        self.graph(&said.frames, budget);

        let quarter = GRAPH.1 / 4.0;
        for (i, name) in ["mean", "95%", "99%", "longest"].into_iter().enumerate() {
            let x = EDGE + i as f32 * quarter;
            self.text(name, At::Left(x), 154.0, (10.0, false), dim);
            let value = said.lately.map(|st| [st.avg_ms, st.p95_ms, st.p99_ms, st.max_ms][i]);
            let colour = value.map_or(dim, |v| theme::rgba(Grade::of(v, budget).colour(), 1.0));
            self.text(&value.map_or("–".into(), |v| format!("{} ms", ms(v as f64))), At::Left(x), 170.0, (13.0, true), colour);
        }
        self.snap.append_color(&theme::rgba(t.text, 0.12), &graphene::Rect::new(EDGE, 187.0, GRAPH.1, 1.0));

        let mut y = HEAD;
        for (name, text) in &said.lines {
            self.text(name, At::Left(EDGE), y, (11.0, true), dim);
            self.text(text, At::Left(EDGE + INDENT), y, (12.0, false), ink);
            y += TALL;
        }
        for text in &said.trouble {
            self.text(text, At::Left(EDGE), y, (12.0, true), theme::rgba(t.danger, 1.0));
            y += TALL;
        }
        self.snap.pop();
    }

    /// Each frame a bar, the last one at the right: how long until the next; in it, stronger, what was worked; strongest, on the canvas.
    fn graph(&self, frames: &[Frame], budget: f32) {
        let (t, (y, all, high)) = (theme::now(), GRAPH);
        let ground = graphene::Rect::new(EDGE, y, all, high);
        self.snap.push_rounded_clip(&gsk::RoundedRect::from_rect(ground, 7.0));
        self.snap.append_color(&theme::rgba(t.text, 0.05), &ground);
        // (Four frames high at most: one long hitch does not flatten the others.)
        let top = (budget * 4.0).max(16.0);
        let tall = |ms: f32| (ms / top).min(1.0) * high;
        let wide = all / perf::HISTORY_LEN as f32;
        let from = EDGE + (perf::HISTORY_LEN - frames.len().min(perf::HISTORY_LEN)) as f32 * wide;
        for (i, f) in frames.iter().enumerate() {
            let colour = Grade::of(f.gap, budget).colour();
            for (ms, seen) in [(f.gap, 0.30), (f.work, 0.45), (f.draw, 1.0)] {
                let h = tall(ms);
                self.snap.append_color(&theme::rgba(colour, seen), &graphene::Rect::new(from + i as f32 * wide, y + high - h, wide, h));
            }
        }
        for (ms, seen) in [(budget, 0.5), (budget * 2.0, 0.2)] {
            self.snap.append_color(&theme::rgba(t.text, seen), &graphene::Rect::new(EDGE, (y + high - tall(ms)).round(), all, 1.0));
        }
        self.snap.pop();
    }
}

/// Both ways to show what `window` costs. Kept by the window's app.
pub struct PerfHud {
    /// To lay over the canvas.
    pub widget: Kept,
    panel: Panel,
    frames: perf::Frames,
    lines: Vec<Line>,
    in_title: Cell<bool>,
    /// Said in the title.
    title: RefCell<String>,
    window: glib::WeakRef<gtk::ApplicationWindow>,
    changed: RefCell<Option<Box<dyn Fn()>>>,
    ticking: RefCell<Option<glib::SourceId>>,
    /// Where the span under way began; and one is being read.
    from: RefCell<Option<(Used, Totals, u64)>>,
    reading: Cell<bool>,
    /// The lines and the trouble of the last span, to be shown with the next numbers.
    counted: RefCell<(Vec<(&'static str, String)>, Vec<String>)>,
    /// When it was last looked (`update`).
    looked: Cell<i64>,
}

impl PerfHud {
    /// `own`: the lines only this app has, before those every app has.
    pub fn new(frames: perf::Frames, own: Vec<Line>) -> Rc<Self> {
        let panel: Panel = glib::Object::new();
        theme::redraw_with(&panel);
        let widget = Kept::new(&panel, EVERY / 2);
        widget.set_halign(gtk::Align::Start);
        widget.set_valign(gtk::Align::Start);
        widget.set_margin_start(14);
        widget.set_margin_top(crate::window::TITLEBAR_HEIGHT + 10);
        widget.set_can_target(false);
        widget.set_visible(false);
        let lines = own.into_iter().chain([processor(), gpu(), tiles(), memory()]).collect();
        Rc::new(PerfHud { widget, panel, frames, lines, in_title: Cell::default(), title: RefCell::default(), window: Default::default(), changed: RefCell::default(), ticking: RefCell::default(), from: RefCell::default(), reading: Cell::default(), counted: RefCell::default(), looked: Cell::default() })
    }

    /// Count the frames of `window`; `changed` is called when the title says something else (`title`). Once, before `pacing::attach`: the
    /// wait for the next frame is no work of this one, and handlers run in the order they were connected.
    pub fn watch(&self, window: &gtk::ApplicationWindow, changed: impl Fn() + 'static) {
        self.window.set(Some(window));
        self.changed.replace(Some(Box::new(changed)));
        let frames = self.frames.clone();
        window.connect_realize(move |w| {
            let Some(clock) = w.frame_clock() else { return };
            let began = Rc::new(Cell::new(Instant::now()));
            clock.connect_before_paint(glib::clone!(#[strong] began, #[strong] frames, move |c| {
                began.set(Instant::now());
                frames.began(crate::pacing::frame_time(c));
            }));
            clock.connect_paint(glib::clone!(#[strong] frames, move |_| frames.painted()));
            clock.connect_after_paint(glib::clone!(#[strong] frames, move |_| frames.ended(began.get().elapsed())));
        });
    }

    /// In the title, as the panel, both or neither.
    pub fn show(self: &Rc<Self>, in_title: bool, panel: bool) {
        let on = (in_title || panel) && perf::enabled();
        self.in_title.set(in_title && on);
        if panel != self.is_visible() {
            self.from.take(); // (what is counted does not begin while it was hidden)
            self.panel.imp().said.take();
            self.counted.take();
        }
        self.widget.set_visible(panel && on);
        if !on && let Some(tick) = self.ticking.take() {
            tick.remove();
        }
        if on && self.ticking.borrow().is_none() {
            let tick = glib::timeout_add_local(EVERY, glib::clone!(#[weak(rename_to = hud)] self, #[upgrade_or] glib::ControlFlow::Break, move || {
                hud.update();
                glib::ControlFlow::Continue
            }));
            self.ticking.replace(Some(tick));
        }
        self.update();
    }

    pub fn is_visible(&self) -> bool {
        self.widget.get_visible()
    }

    /// For the title ("": nothing).
    pub fn title(&self) -> String {
        self.title.borrow().clone()
    }

    fn update(self: &Rc<Self>) {
        let (window, now) = (self.window.upgrade(), glib::monotonic_time());
        // (Late to look: the UI thread was held up, and a frame with it. That is no rest.)
        let on_time = now - self.looked.replace(now) < EVERY.as_micros() as i64 * 5 / 4;
        let since = self.frames.since(now);
        if on_time && (MAYBE..RESTS).contains(&since) {
            return;
        }
        let hz = window.as_ref().and_then(crate::window::refresh_hz).filter(|hz| *hz > 1.0);
        let title = if self.in_title.get() { self.frames.summary(now, hz) } else { String::new() };
        let retitled = self.title.replace(title.clone()) != title;
        let mut painting = retitled;
        if self.is_visible() {
            let lately = self.frames.lately(now).as_deref().and_then(perf::frame_stats);
            let shown = window.as_ref().and_then(|w| crate::pacing::shown_a_second(w, now)).filter(|_| lately.is_some());
            let (lines, trouble) = self.counted.borrow().clone();
            painting |= self.say(Said { frames: self.frames.history(now), lately, hz, shown, lines, trouble });
            self.count();
        }
        if painting && on_time && since >= RESTS {
            self.frames.aside();
        }
        if retitled && let Some(changed) = &*self.changed.borrow() {
            changed();
        }
    }

    /// Read what the kernel counted, once a span, on a worker.
    fn count(self: &Rc<Self>) {
        let began = self.from.borrow().as_ref().map(|(used, ..)| used.at);
        if began.is_none_or(|at| at.elapsed() >= SPAN) && !self.reading.replace(true) {
            glib::spawn_future_local(glib::clone!(#[weak(rename_to = hud)] self, async move {
                let used = gio::spawn_blocking(perf::used).await;
                hud.reading.set(false);
                if let Ok(used) = used {
                    hud.counted(used);
                }
            }));
        }
    }

    /// A span is over: what the lines say of it.
    fn counted(&self, used: Used) {
        let (now, painted) = (perf::totals(), self.frames.count());
        let Some((from, before, frames)) = self.from.replace(Some((used, now, painted))) else { return };
        let span = Span { before, now, frames: painted - frames, seconds: (used.at - from.at).as_secs_f64(), used: (from, used) };
        let lines = self.lines.iter().filter_map(|Line(name, says)| Some((*name, says(&span)?))).collect();
        self.counted.replace((lines, trouble(&span)));
    }

    /// Show this. Is it something else than before (else nothing is painted)?
    fn say(&self, said: Said) -> bool {
        let was = self.panel.imp().said.replace(said);
        let now = self.panel.imp().said.borrow();
        if now.tall() != was.tall() {
            self.panel.queue_resize();
        } else if *now != was {
            self.panel.queue_draw();
        }
        *now != was
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(now: Totals, frames: u64) -> Span {
        let at = Instant::now();
        let used = |ms: u64| Used { at: at + Duration::from_millis(ms), ui: Some(Duration::from_millis(ms / 4)), all: Some(Duration::from_millis(ms * 3 / 2)), gpu: Some(Duration::from_millis(ms / 5)), ram: Some(200 << 20), vram: None };
        Span { before: Totals::default(), now, frames, seconds: 2.0, used: (used(1000), used(3000)) }
    }

    #[test]
    fn lines_say_what_was_counted_in_the_span() {
        let s = span(Totals { tex_uploads: 60, tex_bytes: 60 * 1024, mip_tiles: 10, mip_us: 5_000, ..Totals::default() }, 100);
        let said = |line: Line| (line.1)(&s).unwrap();
        assert_eq!(said(processor()), "interface 25%  ·  all threads 150%");
        assert_eq!(said(gpu()), "busy 20%  ·  4.0 ms a frame");
        assert_eq!(said(tiles()), "30/s sent, 30 KB/s  ·  5/s made");
        assert_eq!(said(memory()), "200 MB");
    }

    #[test]
    fn a_line_never_says_what_it_does_not_know() {
        let mut s = span(Totals::default(), 0);
        assert_eq!((tiles().1)(&s).unwrap(), "at rest");
        assert_eq!((gpu().1)(&s).unwrap(), "busy 20%", "no frames: no time for each");
        s.used.1.gpu = None;
        assert!((gpu().1)(&s).is_none() && s.each(|t| t.mip_us, |t| t.mip_tiles).is_none());
    }

    #[test]
    fn numbers_read_naturally() {
        assert_eq!([0.0034, 0.123, 16.67, 250.0].map(ms), ["0.003", "0.12", "16.7", "250"]);
        assert_eq!([300.0 * 1024.0, 2048.0 * 1024.0].map(rate), ["300 KB/s", "2.0 MB/s"]);
        assert_eq!([4.2, 8.0, 20.0].map(|v| Grade::of(v, 4.17)), [Grade::Smooth, Grade::Uneven, Grade::Jank]);
    }

    #[test]
    fn trouble_is_said_only_when_there_is_some() {
        assert!(trouble(&span(Totals::default(), 1)).is_empty());
        assert_eq!(trouble(&span(Totals { hole_frames: 2, hole_tiles: 7, cpu_pictures: 1, ..Totals::default() }, 1)), ["2 frames with holes", "1 frame drawn by the CPU"]);
    }
}
