//! Frame pacing: as many frames as the work allows, up to the display's refresh rate, and
//! never fewer just because one frame was late.
//!
//! GTK normally starts a frame only when the compositor's frame callback says the last one
//! was taken. A frame that misses the compositor's deadline then costs a whole extra refresh
//! (its callback comes a refresh later), so work that needs a little more than one refresh
//! shows at half the rate: 240 Hz becomes 120, then 80. Here GTK runs free (`GDK_DEBUG=no-vsync`,
//! set in `prepare` before GTK starts; GSK presents in mailbox mode, so a commit never blocks
//! and the compositor shows the newest finished frame at each refresh) and the window's frame
//! clock is paced by inku (`attach`):
//!   * a frame finished before the compositor's next deadline waits for its frame callback (the
//!     compositor took it), exactly where GTK would have started the next frame, while the main
//!     loop keeps doing its other work;
//!   * a frame finished after that deadline lets the next one start straight away, instead of
//!     waiting a refresh for the callback. Work of 5 ms a frame then shows ~200 fps on a 240 Hz
//!     screen, not 120.
//!
//! The deadlines are placed on the refresh grid of the presentation feedback (`wp_presentation`:
//! when each frame reached the screen and the exact refresh period, or that it was replaced
//! before it did), a measured lead before each refresh (how long before it the frame callbacks
//! come), else on the rate of the fastest screen the window is on (KWin reports no
//! presentations while it is on two). Our requests go on an event queue of our own on GTK's
//! Wayland connection (GTK's main loop reads the socket; `Feedback::update` takes our events).
//! A suspended window (minimised or hidden; the compositor says so) is paced at `HIDDEN_HZ`, as
//! the compositor would have stopped it. The feedback is kept for the benchmark
//! (`take_presentations`, `take_discarded`).
//!
//! Each window is paced on its own (a second launch opens a second window in this process): its
//! own feedback, surface and frame callbacks. A window whose frame ends while another waits
//! waits inside that wait (the main loop runs there); both follow the same refresh grid.
//!
//! The capped and uncapped benchmarks leave the pacing to GTK (they pace their own frames, see `bench`).

use gtk4 as gtk;
use gdk4_wayland::prelude::*;
use gtk::{glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::os::fd::AsRawFd;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::wl_callback::{self, WlCallback};
use wayland_client::protocol::wl_registry::WlRegistry;
use wayland_client::protocol::wl_surface::WlSurface;
use wayland_client::{Connection, Dispatch, EventQueue, Proxy, QueueHandle};
use wayland_protocols::wp::presentation_time::client::wp_presentation::{self, WpPresentation};
use wayland_protocols::wp::presentation_time::client::wp_presentation_feedback::{self, WpPresentationFeedback};

/// Whether GTK runs free and inku paces the frames (decided once, in `prepare`).
static FREE: AtomicBool = AtomicBool::new(false);

/// Frames a second while the compositor says the window is not shown.
const HIDDEN_HZ: f64 = 10.0;

/// Below this much time left, the wait polls the Wayland socket itself with a precise timeout:
/// glib's timers are whole milliseconds.
const FINE_BELOW_US: i64 = 1500;

/// A presentation older than this no longer places the refreshes (when nothing changes,
/// nothing is presented; the deadlines are then one refresh after each frame's start).
const ANCHOR_MAX_AGE_US: i64 = 1_000_000;

/// Frame callback leads kept (their median places the deadlines).
const LEADS: usize = 31;

/// Presentations kept for the benchmark (a few seconds at 240 Hz and more).
const KEEP: usize = 4096;

/// Linux's `CLOCK_MONOTONIC`, the clock of `glib::monotonic_time`.
const CLOCK_MONOTONIC: u32 = 1;

/// Decide the pacing and tell GTK. Call first thing in `main`, before GTK starts or any thread
/// is spawned (it sets an environment variable).
pub fn prepare(bench_paces_itself: bool) {
    if bench_paces_itself {
        return;
    }
    let mut flags = std::env::var("GDK_DEBUG").unwrap_or_default();
    if !flags.split([',', ':', ' ']).any(|f| f == "no-vsync") {
        if !flags.is_empty() {
            flags.push(',');
        }
        flags.push_str("no-vsync");
        // SAFETY: called at the start of `main`, before any other thread exists.
        unsafe { std::env::set_var("GDK_DEBUG", flags) };
    }
    FREE.store(true, Ordering::Relaxed);
}

/// Whether inku paces the frames (for the diagnostic log and the benchmark).
pub fn free() -> bool {
    FREE.load(Ordering::Relaxed)
}

/// What the compositor said about our frames.
#[derive(Default)]
struct Seen {
    /// The presentation clock is `CLOCK_MONOTONIC` (else the times are not used).
    monotonic: bool,
    /// The latest presentation: when (µs, monotonic), and the refresh period then (ns; 0 =
    /// unknown or variable).
    last: Option<(i64, u32)>,
    /// Presentations (µs, the refresh counter) for the benchmark, oldest first.
    log: VecDeque<(i64, u64)>,
    /// Frames replaced before they reached the screen.
    discarded: u64,
    /// The latest frame whose callback came (its frame counter), and when it was seen (µs;
    /// None: it came while nobody was watching, so the time is not known).
    done: Option<(u64, Option<i64>)>,
    /// Set while a frame waits: callbacks seen now are timed.
    watching: bool,
}

impl Dispatch<WlRegistry, GlobalListContents> for Seen {
    fn event(_: &mut Self, _: &WlRegistry, _: <WlRegistry as Proxy>::Event, _: &GlobalListContents, _: &Connection, _: &QueueHandle<Self>) {}
}

impl Dispatch<WpPresentation, ()> for Seen {
    fn event(seen: &mut Self, _: &WpPresentation, event: wp_presentation::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        if let wp_presentation::Event::ClockId { clk_id } = event {
            seen.monotonic = clk_id == CLOCK_MONOTONIC;
        }
    }
}

impl Dispatch<WpPresentationFeedback, ()> for Seen {
    fn event(seen: &mut Self, _: &WpPresentationFeedback, event: wp_presentation_feedback::Event, _: &(), _: &Connection, _: &QueueHandle<Self>) {
        match event {
            wp_presentation_feedback::Event::Presented { tv_sec_hi, tv_sec_lo, tv_nsec, refresh, seq_hi, seq_lo, .. } => {
                if !seen.monotonic {
                    return;
                }
                let secs = ((tv_sec_hi as u64) << 32 | tv_sec_lo as u64) as i64;
                let at = secs * 1_000_000 + tv_nsec as i64 / 1000;
                let seq = (seq_hi as u64) << 32 | seq_lo as u64;
                seen.last = Some((at, refresh));
                // (Feedback asked for frames that committed nothing comes with the next commit:
                // the same presentation more than once. Not told apart by the refresh counter,
                // which some compositors leave at 0: by time, within half a refresh.)
                let same = (refresh as i64 / 2000).max(500);
                if seen.log.back().is_none_or(|&(t, _)| at - t > same) {
                    if seen.log.len() == KEEP {
                        seen.log.pop_front();
                    }
                    seen.log.push_back((at, seq));
                }
            }
            wp_presentation_feedback::Event::Discarded => seen.discarded += 1,
            _ => {}
        }
    }
}

impl Dispatch<WlCallback, u64> for Seen {
    fn event(seen: &mut Self, _: &WlCallback, event: wl_callback::Event, frame: &u64, _: &Connection, _: &QueueHandle<Self>) {
        if let wl_callback::Event::Done { .. } = event {
            seen.done = Some((*frame, seen.watching.then(glib::monotonic_time)));
        }
    }
}

/// Our requests about the window's surface, on our own queue (see the header).
struct Feedback {
    conn: Connection,
    queue: EventQueue<Seen>,
    seen: Seen,
    presentation: WpPresentation,
    surface: WlSurface,
    /// How long before a refresh the frame callbacks come (µs), latest last.
    leads: VecDeque<i64>,
}

impl Feedback {
    fn new(window: &gtk::ApplicationWindow) -> Option<Feedback> {
        let display = WidgetExt::display(window).downcast::<gdk4_wayland::WaylandDisplay>().ok()?;
        let surface = window.surface()?.downcast::<gdk4_wayland::WaylandSurface>().ok()?.wl_surface()?;
        let backend = display.wl_display()?.backend().upgrade()?;
        let conn = Connection::from_backend(backend);
        let (globals, mut queue) = registry_queue_init::<Seen>(&conn).ok()?;
        let presentation = globals.bind::<WpPresentation, _, _>(&queue.handle(), 1..=1, ()).ok()?;
        let mut seen = Seen::default();
        let _ = queue.roundtrip(&mut seen); // (the clock id)
        Some(Feedback { conn, queue, seen, presentation, surface, leads: VecDeque::new() })
    }

    /// Ask how the next commit of the surface (frame `frame`'s, by GSK in the paint phase) fares.
    fn ask(&mut self, frame: u64) {
        let qh = self.queue.handle();
        let _ = self.presentation.feedback(&self.surface, &qh, ());
        let _ = self.surface.frame(&qh, frame);
        let _ = self.conn.flush();
    }

    fn update(&mut self) {
        let _ = self.queue.dispatch_pending(&mut self.seen);
    }

    /// The refresh grid: a refresh (µs, monotonic) and the period (µs), if presentations say.
    fn grid(&self, now: i64) -> Option<(i64, f64)> {
        let (at, ns) = self.seen.last?;
        (ns > 0 && now - at < ANCHOR_MAX_AGE_US).then_some((at, ns as f64 / 1000.0))
    }

    /// How long before a refresh the compositor's deadline is (µs; 0 until measured).
    fn lead(&self) -> i64 {
        let mut leads: Vec<i64> = self.leads.iter().copied().collect();
        leads.sort_unstable();
        leads.get(leads.len() / 2).copied().unwrap_or(0)
    }

    /// The Wayland socket, to wait on with a precise timeout.
    fn fd(&self) -> i32 {
        self.conn.backend().poll_fd().as_raw_fd()
    }
}

/// The first point of the grid (`anchor`, `period`) after `t`.
fn next_on_grid(anchor: i64, period: f64, t: i64) -> i64 {
    let passed = (((t - anchor) as f64 / period).floor() + 1.0).max(1.0);
    anchor + (passed * period).round() as i64
}

/// A window's feedback: `None` until its first frame; `Some(None)`: tried and not available
/// (not Wayland, or no `wp_presentation`).
type Slot = Rc<RefCell<Option<Option<Feedback>>>>;

thread_local! {
    /// Each paced window's feedback.
    static FEEDBACK: RefCell<Vec<(glib::WeakRef<gtk::ApplicationWindow>, Slot)>> = const { RefCell::new(Vec::new()) };
    /// How long the last frame waited after painting (the benchmark leaves it out of the
    /// frame's CPU time).
    static LAST_WAIT: Cell<Duration> = const { Cell::new(Duration::ZERO) };
}

/// `window`'s feedback slot, made on first use (closed windows' are dropped then).
fn slot(window: &gtk::ApplicationWindow) -> Slot {
    FEEDBACK.with(|all| {
        let mut all = all.borrow_mut();
        all.retain(|(w, _)| w.upgrade().is_some());
        if let Some((_, slot)) = all.iter().find(|(w, _)| w.upgrade().as_ref() == Some(window)) {
            return slot.clone();
        }
        let slot = Slot::default();
        all.push((window.downgrade(), slot.clone()));
        slot
    })
}

/// Run `f` on the feedback in `slot`, if there is any.
fn with_feedback<R>(slot: &Slot, f: impl FnOnce(&mut Feedback) -> R) -> Option<R> {
    slot.borrow_mut().as_mut().and_then(Option::as_mut).map(f)
}

/// `window`'s presentations since the last call: when (µs, monotonic) and the refresh counter.
pub fn take_presentations(window: &gtk::ApplicationWindow) -> Vec<(i64, u64)> {
    with_feedback(&slot(window), |f| {
        f.update();
        f.seen.log.drain(..).collect()
    })
    .unwrap_or_default()
}

/// How many of `window`'s frames a second reached the screen lately, as the compositor says (None: it does not).
/// Fewer than were painted when some had nothing new in them: GTK does not send those.
pub fn shown_a_second(window: &gtk::ApplicationWindow, now: i64) -> Option<f64> {
    with_feedback(&slot(window), |f| {
        f.update();
        let lately: Vec<i64> = f.seen.log.iter().map(|p| p.0).filter(|at| now - at < 1_000_000).collect();
        f.seen.last?;
        Some(lately.first().map_or(0.0, |first| lately.len() as f64 * 1e6 / (now - first).max(1) as f64))
    })
    .flatten()
}

/// `window`'s frames replaced before they reached the screen, since the last call.
pub fn take_discarded(window: &gtk::ApplicationWindow) -> u64 {
    with_feedback(&slot(window), |f| {
        f.update();
        std::mem::take(&mut f.seen.discarded)
    })
    .unwrap_or(0)
}

/// How long the frame that just ended waited after painting (see `LAST_WAIT`).
pub fn last_wait() -> Duration {
    LAST_WAIT.with(Cell::get)
}

/// When the frame under way began (µs, monotonic): what moves goes by this. GTK's own `frame_time` (clippy refuses it, see
/// `clippy.toml`) goes in steps of the refresh it knows of, and GTK 4.24 knows none under sway and KWin and takes 60 Hz:
/// on a 240 Hz screen three frames of four were then the same picture again.
pub fn frame_time(clock: &gtk::gdk::FrameClock) -> i64 {
    thread_local! {
        /// The clock, its frame, and when that was first asked for.
        static NOW: Cell<(usize, i64, i64)> = const { Cell::new((0, 0, 0)) };
    }
    let (at, frame) = (clock.as_ptr() as usize, clock.frame_counter());
    let was = NOW.get();
    if (was.0, was.1) != (at, frame) {
        NOW.set((at, frame, glib::monotonic_time()));
    }
    NOW.get().2
}

/// Pace `window`'s frame clock (see the header). Once, before the window is realized.
pub fn attach(window: &gtk::ApplicationWindow) {
    if !free() {
        return;
    }
    window.connect_realize(|w| {
        let (Some(clock), Some(surface)) = (w.frame_clock(), w.surface()) else { return };
        // The screens it is on. (GTK names one of them, not the fastest.)
        let screens = Rc::new(RefCell::new(Vec::new()));
        let on = screens.clone();
        surface.connect_enter_monitor(move |_, m| on.borrow_mut().push(m.clone()));
        let on = screens.clone();
        surface.connect_leave_monitor(move |_, m| on.borrow_mut().retain(|o| o != m));
        let feedback = slot(w);
        // Ask before GSK commits the frame (in the paint phase). (Set up on the first frame: by
        // then the window has its Wayland surface.)
        let weak = w.downgrade();
        let slot = feedback.clone();
        clock.connect_before_paint(move |clock| {
            let mut f = slot.borrow_mut();
            if f.is_none() {
                let Some(window) = weak.upgrade() else { return };
                let feedback = Feedback::new(&window);
                if feedback.is_none() {
                    inku_diag::log::warn("no presentation feedback (wp_presentation): frames are paced by the monitor's rate alone");
                }
                *f = Some(feedback);
            }
            if let Some(Some(f)) = f.as_mut() {
                f.ask(clock.frame_counter() as u64);
            }
        });
        // When the current cycle began (µs, monotonic): the frame that is ending now started then.
        let began = Rc::new(Cell::new(glib::monotonic_time()));
        let waiting = Rc::new(Cell::new(false));
        let weak = w.downgrade();
        clock.connect_after_paint(move |clock| {
            // (The main loop is run below while waiting: never wait inside a wait.)
            if waiting.get() {
                return;
            }
            let Some(window) = weak.upgrade() else { return };
            let t = std::time::Instant::now();
            waiting.set(true);
            let fastest = screens.borrow().iter().map(|m: &gtk::gdk::Monitor| m.refresh_rate()).max();
            pace(&window, fastest, &feedback, clock.frame_counter() as u64, began.get());
            waiting.set(false);
            LAST_WAIT.with(|w| w.set(t.elapsed()));
            began.set(glib::monotonic_time());
        });
    });
}

/// Hold frame `frame`, which began at `start` (µs, monotonic) and has just painted, until the
/// next one should begin (see the header). `fastest`: the refresh rate (mHz) of the fastest screen it is on.
fn pace(window: &gtk::ApplicationWindow, fastest: Option<i32>, slot: &Slot, frame: u64, start: i64) {
    let now = glib::monotonic_time();
    let monitor_us = fastest.filter(|mhz| *mhz > 1000).map(|mhz| 1e9 / mhz as f64);
    if window.is_suspended() {
        wait_for(slot, None, start + (1e6 / HIDDEN_HZ) as i64);
        return;
    }
    // (Callbacks that came while the frame was being made are not timed.)
    let state = with_feedback(slot, |f| {
        f.update();
        (f.grid(now), f.lead(), f.fd())
    });
    let (grid, lead, fd) = match state {
        Some((grid, lead, fd)) => (grid, lead, Some(fd)),
        None => (None, 0, None),
    };
    // The compositor's first deadline after the frame began.
    let deadline = match grid {
        Some((anchor, period)) => next_on_grid(anchor - lead, period, start),
        None => start + monitor_us.unwrap_or(1e6 / 60.0).round() as i64,
    };
    if now >= deadline {
        return; // late: the next frame starts now
    }
    // In time: wait for the frame's callback, or the deadline (nothing committed, so no
    // callback; or the estimate was early).
    with_feedback(slot, |f| f.seen.watching = true);
    let came = wait_for(slot, fd.map(|fd| (fd, frame)), deadline);
    with_feedback(slot, |f| {
        f.seen.watching = false;
        // Learn the lead: how long before its refresh the callback came.
        if let (Some(at), Some((anchor, period))) = (came, f.grid(now)) {
            let lead = next_on_grid(anchor, period, at) - at;
            if lead >= 0 && (lead as f64) < period {
                if f.leads.len() == LEADS {
                    f.leads.pop_front();
                }
                f.leads.push_back(lead);
            }
        }
    });
}

/// Run the main loop's other work (timers, worker results; input stays queued until the frame
/// clock's cycle is over, as it would be) until `deadline` (µs, monotonic) or, with `watch`
/// (the Wayland socket and a frame), until that frame's callback comes: then when it was seen,
/// if it was seen as it came.
fn wait_for(slot: &Slot, watch: Option<(i32, u64)>, deadline: i64) -> Option<i64> {
    let context = glib::MainContext::default();
    // Some(when) once the frame's callback came.
    let came = || {
        let (_, frame) = watch?;
        with_feedback(slot, |f| {
            f.update();
            f.seen.done.filter(|&(done, _)| done >= frame).map(|(_, at)| at)
        })
        .flatten()
    };
    // A wake-up a little before the deadline: the rest is waited for precisely.
    let due = Rc::new(Cell::new(false));
    let mark = due.clone();
    let coarse = deadline - FINE_BELOW_US / 2 - glib::monotonic_time();
    let timer = (coarse > 1000).then(|| glib::timeout_add_local_once(Duration::from_micros(coarse as u64), move || mark.set(true)));
    let mut seen = None;
    loop {
        if let Some(at) = came() {
            seen = at;
            break;
        }
        let left = deadline - glib::monotonic_time();
        if left <= 0 {
            break;
        }
        if timer.is_some() && !due.get() {
            context.iteration(true); // (returns on our timer, the socket, or anything else)
            continue;
        }
        // The last stretch: sleep on the socket with a precise timeout, then let GTK read it.
        match watch {
            Some((fd, _)) => {
                let mut poll = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
                let timeout = libc::timespec { tv_sec: 0, tv_nsec: left * 1000 };
                // SAFETY: one valid pollfd; a valid timeout; no signal mask.
                unsafe { libc::ppoll(&mut poll, 1, &timeout, std::ptr::null()) };
                // (Once: an idle source that stays would keep it busy for ever.)
                context.iteration(false);
            }
            None => std::thread::sleep(Duration::from_micros(left as u64)),
        }
    }
    if let Some(timer) = timer
        && !due.get()
    {
        timer.remove();
    }
    seen
}
