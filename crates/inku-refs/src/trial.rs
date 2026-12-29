//! Tests of the window as a user has it: the real one, on a compositor of its own out of sight
//! (`scripts/headless.sh`), given real input (a virtual mouse and keyboard), on a folder made for it.
//!
//!   cargo test -p inku-refs trial               what the window does, step by step (also in `scripts/dev.sh check --deep`)
//!   INKU_REFS_TRIAL=wheel cargo test ..         only the steps with that in their name
//!   cargo test -p inku-refs speed -- --ignored --nocapture
//!                                               new pictures a second and work for each with many pictures, against the last run
//!   INKU_REFS_SPEED=zoom cargo test ..          only that part of it
//!
//! A step says what it expected and what it found; the window as it was then is in `home-*/<step>.png` in the folder it names.
//! A new feature gets a step in `steps`; what it looks at comes from the `Stand` of the view and of the wall.

use super::*;
use crate::bricks::Place;
use crate::{view, wall};
use inku_hands::keys::{CTRL, SHIFT};
use inku_hands::{Hands, LEFT, MIDDLE};
use std::process::Command;
use std::time::{Duration, Instant};

/// The window's size.
const SIZE: (u32, u32) = (1400, 1300);
/// Windows that share the steps: each takes the next one nobody has begun.
const PARTS: usize = 4;
/// Linux key codes.
const HOME: u32 = 102;
const RIGHT: u32 = 106;
const H: u32 = 35;
const M: u32 = 50;
const D: u32 = 32;
const Z: u32 = 44;
const L: u32 = 38;
const B: u32 = 48;
/// Exit code of the shell part: nothing here to show a window on.
const NO_SCREEN: i32 = 77;

// ---- Outside: a compositor, and this same program in it ----

#[test]
fn trial() {
    _ = std::fs::remove_dir_all(taken());
    std::fs::create_dir_all(taken()).unwrap();
    let parts: Vec<_> = (0..PARTS).map(|part| std::thread::spawn(move || outside(&format!("part{part}"), 70))).collect();
    let failed: Vec<String> = parts.into_iter().filter_map(|p| p.join().unwrap().err()).collect();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
#[ignore = "measures; run it by name"]
fn speed() {
    if outside("speed", 400).unwrap() {
        let (last, now) = (out().join("speed-before.tsv"), out().join("speed.tsv"));
        let sides = [last.to_string_lossy(), now.to_string_lossy()];
        inku_bench_stats::run(&sides.iter().map(|s| s.as_ref()).skip(usize::from(!last.exists())).collect::<Vec<_>>(), None);
    }
}

fn out() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/refs-trial")
}

/// What only this run needs, in the folder for temporary files (`scripts/dev.sh check` has it in memory).
fn scratch() -> PathBuf {
    std::env::temp_dir().join("inku-refs-trial")
}

/// A file for each step a window has begun.
fn taken() -> PathBuf {
    scratch().join("taken")
}

/// Run `inside` for this in a compositor of its own. Ok(false): there can be none here. Err: what went wrong.
fn outside(what: &str, folder: usize) -> Result<bool, String> {
    let home = scratch().join(format!("home-{what}"));
    _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join("pictures")).unwrap();
    make_pictures(&home.join("pictures"), folder);
    let script = format!(
        r#". scripts/headless.sh; headless_start 240 || exit {NO_SCREEN}
        "${{headless_msg[@]}}" 'output * mode --custom {}x{}@240Hz; default_border none' >/dev/null
        fast=$([ {what} != speed ] || fast_cores)
        ${{fast:+taskset -c "$fast"}} env "${{headless_env[@]}}" GDK_BACKEND=wayland XDG_CONFIG_HOME="$1/config" XDG_CACHE_HOME="$1/cache" XDG_DATA_HOME="$1/data" \
            TRIAL_INSIDE={what} SWAYMSG="${{headless_msg[0]}}" SWAYSOCK="${{headless_msg[2]}}" timeout 100 "$0" --ignored --exact window::trial::inside --nocapture"#,
        SIZE.0, SIZE.1
    );
    let run = Command::new("bash").arg("-c").arg(script).arg(std::env::current_exe().unwrap()).arg(&home).current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")).output().unwrap();
    let said = format!("{}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
    if run.status.code() == Some(NO_SCREEN) {
        inku_diag::skip_test("no compositor out of sight on this machine (sway and a GPU's render node)");
        return Ok(false);
    }
    let said: Vec<&str> = said.lines().filter(|l| l.starts_with("trial:") || l.contains("panicked")).collect();
    println!("{}", said.join("\n"));
    if run.status.success() {
        return Ok(true);
    }
    let wrong: Vec<_> = said.into_iter().filter(|l| !l.starts_with("trial: ok")).collect();
    Err(format!("{}\n(ended with {}; its log and pictures of it: {})", wrong.join("\n"), run.status, home.display()))
}

/// Pictures of several shapes, each a gradient of its own.
fn make_pictures(folder: &Path, count: usize) {
    const SHAPES: [(usize, usize); 7] = [(600, 400), (400, 600), (450, 600), (640, 360), (500, 500), (340, 600), (560, 420)];
    let made: Vec<_> = (0..count).map(|i| {
        let path = folder.join(format!("p{i:03}.png"));
        std::thread::spawn(move || {
            let (w, h) = SHAPES[(i * 5 + i / 7) % SHAPES.len()];
            let pixels: Vec<u8> = (0..w * h).flat_map(|at| [(at % w * 255 / w) as u8, (at / w * 255 / h) as u8, (i * 67) as u8, 255]).collect();
            gdk::MemoryTexture::new(w as i32, h as i32, gdk::MemoryFormat::R8g8b8a8, &glib::Bytes::from_owned(pixels), w * 4).save_to_png(path).unwrap();
        })
    }).collect();
    made.into_iter().for_each(|t| t.join().unwrap());
}

// ---- Inside: the window, and hands ----

#[test]
#[ignore = "run by `trial` and `speed`"]
fn inside() {
    let Ok(what) = std::env::var("TRIAL_INSIDE") else { return };
    // (A step that panics would leave the window open, waited for until the time is up.)
    let say = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |why| {
        say(why);
        std::process::exit(101);
    }));
    inku_ui::pacing::prepare(false);
    inku_gpu::on_ready(inku_mip::warm_up);
    inku_gpu::initialize_async();
    let home = scratch().join(format!("home-{what}"));
    let program = gtk::Application::builder().application_id("dev.barebones.inku.trial").flags(gio::ApplicationFlags::NON_UNIQUE).build();
    let failed = Rc::new(Cell::new(None));
    program.connect_activate(glib::clone!(#[strong] failed, move |program| {
        settings::init();
        inku_diag::log::start();
        inku_diag::log::set_enabled(true);
        let app = build_app(program, Some(home.join("pictures")));
        glib::spawn_future_local(glib::clone!(#[strong] failed, #[strong] home, #[strong] what, #[weak] program, async move {
            let mut trial = Trial { app, hands: Hands::new(SIZE).unwrap(), folder: home.join("pictures"), step: String::new(), failed: 0 };
            trial.loaded().await;
            if what == "speed" { trial.speed().await } else { trial.steps().await }
            failed.set(Some(trial.failed));
            program.quit();
        }));
    }));
    program.run_with_args::<&str>(&[]);
    inku_diag::log::shutdown();
    assert_eq!(failed.get(), Some(0), "steps that failed");
}

struct Trial {
    app: Rc<App>,
    hands: Hands,
    folder: PathBuf,
    /// The step under way, and how many went wrong.
    step: String,
    failed: usize,
}

async fn wait(ms: u64) {
    glib::timeout_future(Duration::from_millis(ms)).await;
}

impl Trial {
    fn view(&self) -> view::Stand {
        self.app.view.stand()
    }

    fn wall(&self) -> wall::Stand {
        self.app.wall.stand()
    }

    /// Wait until this is so (false: it never was).
    async fn until(&self, so: impl Fn(&Self) -> bool) -> bool {
        let started = Instant::now();
        while !so(self) {
            if started.elapsed() > Duration::from_secs(8) {
                return false;
            }
            wait(10).await;
        }
        true
    }

    /// Wait until nothing moves any more.
    async fn still(&self) {
        wait(40).await; // (what was sent has come)
        for _ in 0..3 {
            self.until(|t| !t.view().moving && !t.wall().moving).await;
            wait(15).await;
        }
    }

    async fn loaded(&mut self) {
        let ready = self.until(|t| {
            let wall = t.wall();
            t.app.on_view.borrow().is_some() && !wall.places.is_empty() && wall.ready.iter().all(|r| *r)
        }).await;
        self.expect(ready, "the folder is shown, with all its thumbnails", "it is not after 8 s");
        self.still().await;
    }

    /// Is it as it should be? If not, say so, and keep a picture of it.
    fn expect(&mut self, so: bool, what: &str, found: impl std::fmt::Debug) {
        if so {
            return;
        }
        self.failed += 1;
        println!("trial: FAIL {}: {what}; found {found:?}", self.step);
        let paint = gtk::WidgetPaintable::new(Some(&self.app.window));
        let snap = gtk::Snapshot::new();
        paint.snapshot(&snap, SIZE.0 as f64, SIZE.1 as f64);
        if let (Some(node), Some(renderer)) = (snap.to_node(), self.app.window.renderer()) {
            _ = renderer.render_texture(node, None).save_to_png(self.folder.with_file_name(format!("{}.png", self.step)));
        }
    }

    /// The window's point of a point of the view (parts of it).
    fn on_view(&self, x: f64, y: f64) -> (f64, f64) {
        let v = &self.app.view;
        self.in_window(v, (v.width() as f64 * x, v.height() as f64 * y))
    }

    fn in_window(&self, widget: &impl IsA<gtk::Widget>, (x, y): (f64, f64)) -> (f64, f64) {
        let p = widget.compute_point(&self.app.window, &gtk::graphene::Point::new(x as f32, y as f32)).unwrap();
        (p.x() as f64, p.y() as f64)
    }

    /// The window's point of the middle of a picture of the wall.
    fn on_picture(&self, at: usize) -> (f64, f64) {
        let p = self.wall().places[at].unwrap();
        self.in_window(&self.app.wall, ((p.x + p.w * 0.5) as f64, (p.y + p.h * 0.5) as f64))
    }

    /// A picture of the wall that is whole in sight and not faded, in the middle of a row.
    fn some_picture(&self) -> usize {
        let wall = self.wall();
        let clear = |p: &Place| p.y > 30.0 && p.y + p.h < wall.open * 0.8;
        wall.places.iter().enumerate().filter(|(i, p)| Some(*i) != self.app.wall.at() && p.as_ref().is_some_and(clear)).map(|(i, _)| i).nth(3).unwrap()
    }

    fn chosen(&self) -> String {
        self.app.wall.chosen().map(|e| e.name()).unwrap_or_default()
    }

    /// Give the window this size, by the compositor.
    async fn resize(&mut self, w: i32, h: i32) {
        let to = format!("[app_id=.*] floating enable, resize set {w} {h}, move position 0 0");
        _ = Command::new(std::env::var("SWAYMSG").unwrap()).arg(&to).output();
        self.until(|t| (t.app.window.width() - w).abs() < 3).await;
        self.still().await;
    }

    async fn wheel(&mut self, notches: i32) {
        for _ in 0..notches.abs() {
            self.hands.wheel(notches.signum());
            wait(16).await;
        }
    }

    async fn go(&mut self, (x, y): (f64, f64)) {
        self.hands.go(x, y);
        wait(30).await;
    }

    async fn click(&mut self, at: (f64, f64)) {
        self.go(at).await;
        self.hands.button(LEFT, true);
        wait(20).await;
        self.hands.button(LEFT, false);
        self.still().await;
    }

    async fn drag(&mut self, from: (f64, f64), by: (f64, f64)) {
        self.drag_with(LEFT, from, by).await;
    }

    async fn drag_with(&mut self, button: u32, from: (f64, f64), by: (f64, f64)) {
        self.go(from).await;
        self.hands.button(button, true);
        for i in 1..=10 {
            self.go((from.0 + by.0 * i as f64 / 10.0, from.1 + by.1 * i as f64 / 10.0)).await;
        }
        self.hands.button(button, false);
        self.still().await;
    }

    async fn key(&mut self, key: u32, mods: u32) {
        self.hands.hold(mods);
        self.hands.key(key, true);
        wait(20).await;
        self.hands.key(key, false);
        self.hands.hold(0);
        self.still().await;
    }

    /// As at the start: the first picture whole, the wall at its top, the pointer on the picture.
    async fn afresh(&mut self) {
        self.hands.hold(0);
        self.go(self.on_view(0.5, 0.3)).await;
        self.app.wall.scroll(-1e6);
        self.app.wall.choose(0, true);
        self.app.view.set_around(false); // (steps for the list around the picture begin with `around`)
        self.still().await;
        self.key(HOME, 0).await;
    }

    async fn steps(&mut self) {
        let only = std::env::var("INKU_REFS_TRIAL").unwrap_or_default();
        macro_rules! steps {
            ($($step:ident)*) => {$(
                if stringify!($step).contains(&only) && std::fs::File::create_new(taken().join(stringify!($step))).is_ok() {
                    self.step = stringify!($step).into();
                    let (before, started) = (self.failed, Instant::now());
                    self.afresh().await;
                    self.$step().await;
                    if self.failed == before {
                        println!("trial: ok {} ({} ms)", self.step, started.elapsed().as_millis());
                    }
                }
            )*};
        }
        // (The longest first, so no window is left alone with one at the end.)
        steps! {
            the_ring_goes_on_around_the_picture
            the_wheel_around_the_picture_scrolls_and_over_it_zooms
            wheel_over_the_list_scrolls_it
            wheel_over_the_picture_zooms
            wheel_goes_by_where_the_pointer_is_now
            wheel_with_shift_zooms_anywhere
            wheel_keeps_zooming_when_the_list_comes_under_it
            wheel_at_the_side_of_the_window_always_zooms
            the_title_bar_lies_over_the_canvas_not_over_the_picture
            wheel_with_ctrl_and_shift_rolls
            the_wheel_rolls_around_the_pointer_over_the_list_too
            fingers_on_a_touchpad_zoom_and_scroll_gently
            wheel_goes_on_scrolling_past_uneven_rows
            the_scroll_bar_is_dragged_and_clicked
            a_click_chooses_and_moves_nothing_else
            a_click_at_a_side_and_the_arrow_keys_go_on
            zoom_and_place_stay_with_another_picture
            zoom_and_place_stay_when_the_window_changes
            the_ring_is_even_and_close_and_never_behind_the_picture
            only_a_comfortable_number_is_shown_and_read
            clicks_around_the_picture_shuffle_nothing
            a_narrow_window_has_the_list_under_the_picture
            home_shows_the_whole_picture_again
            the_list_shows_four_rows_and_a_fading_one
            the_list_spreads_when_seen_smaller
            pictures_move_softly_and_never_jump
            what_moves_moves_in_every_frame
            the_title_shows_what_it_says
            a_drag_moves_the_picture
            shift_rolls_with_the_left_button_and_moves_with_the_middle_one
            mirror_and_values
            drawn_renames_greys_and_is_undone
            the_list_is_calm_and_lights_up_under_the_pointer
            the_check_stays_on_the_picture
            the_background_lives_and_rests
            the_buttons_in_the_title_bar_do_what_the_keys_do
            a_new_file_comes_into_the_list
        }
    }

    // ---- The steps ----

    async fn wheel_over_the_list_scrolls_it(&mut self) {
        let was = self.view();
        self.go(self.on_picture(self.some_picture())).await;
        self.wheel(3).await;
        self.still().await;
        let (now, wall) = (self.view(), self.wall());
        self.expect(wall.top > 100.0, "the list is scrolled down", wall.top);
        self.expect(now.zoom == was.zoom && now.middle == was.middle, "the picture stays", (was, now));
        self.wheel(-6).await;
        self.still().await;
        let top = self.wall().top;
        self.expect(top == 0.0, "and back up to the start", top);
    }

    async fn wheel_over_the_picture_zooms(&mut self) {
        let was = self.view().zoom;
        self.wheel(-3).await;
        self.still().await;
        let near = self.view().zoom;
        self.expect(near > was * 1.5, "three notches up enlarge it", (was, near));
        self.wheel(3).await;
        self.still().await;
        let (now, top) = (self.view().zoom, self.wall().top);
        self.expect((now / was - 1.0).abs() < 0.01, "three down bring it back", (was, now));
        self.expect(top == 0.0, "the list is not scrolled", top);
    }

    async fn wheel_goes_by_where_the_pointer_is_now(&mut self) {
        self.wheel(-1).await;
        self.wheel(1).await;
        let was = self.view();
        let list = self.on_picture(self.some_picture());
        self.go(list).await;
        self.wheel(3).await;
        self.still().await;
        let (now, top) = (self.view().zoom, self.wall().top);
        self.expect(top > 100.0, "from the picture straight to the list: it scrolls", top);
        self.expect((now / was.zoom - 1.0).abs() < 0.3, "without zooming", (was.zoom, now));
        let (was, top) = (self.view().zoom, self.wall().top);
        self.wheel(1).await;
        self.go(self.on_view(0.5, 0.3)).await;
        self.wheel(-3).await;
        self.still().await;
        let (now, after) = (self.view().zoom, self.wall().top);
        self.expect(now > was * 1.5, "from the list straight to the picture: it zooms", (was, now));
        self.expect((after - top).abs() < 110.0, "without scrolling on", (top, after));
    }

    async fn wheel_with_shift_zooms_anywhere(&mut self) {
        let was = self.view().zoom;
        self.go(self.on_picture(self.some_picture())).await;
        self.hands.hold(SHIFT);
        self.wheel(-3).await;
        self.hands.hold(0);
        let zoomed = self.view().zoom;
        self.expect(zoomed > was * 1.2, "with Shift over the list it zooms", (was, zoomed));
        self.wheel(2).await;
        self.still().await;
        let top = self.wall().top;
        self.expect(top > 20.0, "Shift let go: it scrolls at once", top);
    }

    async fn wheel_keeps_zooming_when_the_list_comes_under_it(&mut self) {
        // (Just over the list, so that zooming out brings it here.)
        self.go(self.on_view(0.5, 0.6)).await;
        let was = self.view().zoom;
        self.wheel(-6).await;
        self.wheel(9).await;
        self.still().await;
        let (now, top) = (self.view().zoom, self.wall().top);
        self.expect(now < was * 0.95, "one turn of the wheel zooms all the way out", (was, now));
        self.expect(top == 0.0, "the list is not scrolled", top);
    }

    async fn wheel_at_the_side_of_the_window_always_zooms(&mut self) {
        // The list seen so large that it is there too, then all the way out from there.
        self.go(self.on_view(0.5, 0.55)).await;
        self.wheel(-3).await;
        self.still().await;
        let (was, x) = (self.view(), 30.0 / SIZE.0 as f64);
        self.expect(was.wall.0.0 < 0.0, "the list goes out of the window at the side", was.wall);
        for side in [x, 1.0 - x] {
            self.go(self.on_view(side, 0.9)).await;
            let was = self.view().zoom;
            self.wheel(2).await;
            wait(500).await; // (longer than one turn of the wheel lasts)
            self.wheel(2).await;
            self.still().await;
            let (now, top) = (self.view().zoom, self.wall().top);
            self.expect(now < was * 0.9 && top == 0.0, "it zooms out, and the list is not scrolled", (side, was, now, top));
        }
        self.key(HOME, 0).await;
        let (wall, view) = (self.wall(), self.view());
        let right = wall.places.iter().flatten().map(|p| (p.x + p.w) as f64).fold(0.0, f64::max) + view.wall.0.0;
        self.expect(view.wall.0.0 >= 50.0 && right <= SIZE.0 as f64 - 50.0, "shown whole, there is room at both sides", (view.wall, right));
    }

    async fn the_title_bar_lies_over_the_canvas_not_over_the_picture(&mut self) {
        let (view, size) = (self.app.view.height(), self.app.window.height());
        self.expect(view == size, "the canvas has all of the window", (view, size));
        let st = self.view();
        let middle = st.middle.1 * view as f64;
        let half = middle - inku_ui::window::TITLEBAR_HEIGHT as f64;
        let (place, wall) = (view as f64 * view::SHARE, st.wall.0.1);
        self.expect((middle + half - place).abs() < 3.0 && wall > place, "the whole picture is below the title and above the list", (middle, place, wall));
    }

    async fn wheel_with_ctrl_and_shift_rolls(&mut self) {
        self.hands.hold(CTRL | SHIFT);
        self.wheel(2).await;
        self.hands.hold(0);
        self.still().await;
        let now = self.view();
        self.expect(now.angle > 2.0 && now.zoom == 1.0, "it is turned clockwise, and not zoomed", now);
    }

    async fn the_wheel_rolls_around_the_pointer_over_the_list_too(&mut self) {
        let at = self.on_picture(self.some_picture());
        self.go(at).await;
        // What of the list is under the pointer.
        let under = |t: &Self| {
            let p = t.app.window.compute_point(&t.app.wall, &gtk::graphene::Point::new(at.0 as f32, at.1 as f32)).unwrap();
            (p.x(), p.y())
        };
        let was = under(self);
        self.hands.hold(CTRL | SHIFT);
        self.wheel(5).await;
        self.hands.hold(0);
        self.still().await;
        let (now, angle) = (under(self), self.view().angle);
        self.expect(angle > 5.0 && (now.0 - was.0).hypot(now.1 - was.1) < 2.0, "the same place of the list is under it", (was, now, angle));
    }

    async fn fingers_on_a_touchpad_zoom_and_scroll_gently(&mut self) {
        let was = self.view().zoom;
        for _ in 0..20 {
            self.hands.fingers(-7.0);
            wait(10).await;
        }
        self.still().await;
        let now = self.view().zoom;
        self.expect(now > was * 1.1 && now < was * 2.0, "140 pixels zoom about as two notches do", (was, now));
        self.key(HOME, 0).await;
        self.go(self.on_picture(self.some_picture())).await;
        for _ in 0..20 {
            self.hands.fingers(7.0);
            wait(10).await;
        }
        self.still().await;
        let top = self.wall().top;
        self.expect((100.0..180.0).contains(&top), "over the list they scroll it by 140 pixels", top);
    }

    async fn wheel_goes_on_scrolling_past_uneven_rows(&mut self) {
        let p = self.wall().places[0].unwrap(); // (at the left side of the first row: others begin farther in)
        self.go(self.in_window(&self.app.wall, ((p.x + 4.0) as f64, (p.y + p.h * 0.5) as f64))).await;
        let zoom = self.view().zoom;
        for _ in 0..5 {
            let was = self.wall();
            self.wheel(1).await;
            wait(420).await; // (longer than one turn of the wheel lasts)
            let (now, top) = (self.view().zoom, self.wall().top);
            self.expect(now == zoom && (top > was.top || was.top >= was.end - 1.0), "each notch scrolls, whatever has come under the pointer", (zoom, now, was.top, top));
        }
    }

    async fn the_scroll_bar_is_dragged_and_clicked(&mut self) {
        let bar = self.wall().bar.unwrap();
        let at = self.in_window(&self.app.wall, ((bar.x + bar.w * 0.5) as f64, (bar.y + bar.h * 0.5) as f64));
        self.drag(at, (-40.0, 600.0)).await;
        let (now, view) = (self.wall(), self.view());
        self.expect(now.top == now.end, "dragged down it goes to the end", (now.top, now.end));
        self.expect(view.zoom == 1.0, "the picture stays", view);
        self.click((at.0, at.1 - (bar.h * 0.5) as f64)).await;
        let top = self.wall().top;
        self.expect(top < 30.0, "a click at its top goes there", top);
        self.go(at).await;
        self.wheel(2).await;
        self.still().await;
        let now = self.wall().top;
        self.expect(now > top + 50.0, "the wheel over it scrolls", (top, now));
    }

    async fn a_click_chooses_and_moves_nothing_else(&mut self) {
        for turns in [0, 4] {
            self.wheel(turns).await; // (whole, and zoomed out)
            self.still().await;
            let (was, before, at) = (self.view(), self.wall(), self.some_picture());
            self.click(self.on_picture(at)).await;
            let shown = self.until(|t| t.app.on_view.borrow().as_ref().map(|e| e.name()) == Some(t.chosen())).await;
            self.still().await;
            let (now, after) = (self.view(), self.wall());
            self.expect(shown && self.app.wall.at() == Some(at), "the picture clicked is shown", (at, self.app.wall.at()));
            self.expect(now.wall == was.wall && after.top == before.top && after.places == before.places, "the list is where it was", (was, now));
        }
    }

    async fn a_click_at_a_side_and_the_arrow_keys_go_on(&mut self) {
        self.click(self.on_view(0.98, 0.3)).await;
        let right = self.app.wall.at();
        self.key(RIGHT, 0).await;
        let next = self.app.wall.at();
        self.click(self.on_view(0.02, 0.3)).await;
        let back = self.app.wall.at();
        self.expect((right, next, back) == (Some(1), Some(2), Some(1)), "one on, one on, one back", (right, next, back));
        for _ in 0..12 {
            self.key(RIGHT, 0).await;
        }
        let (wall, at) = (self.wall(), self.app.wall.at().unwrap());
        let p = wall.places[at].unwrap();
        self.expect(p.y >= -1.0 && p.y + p.h <= wall.open + 1.0, "the chosen one is in sight", (at, p, wall.open));
    }

    async fn zoom_and_place_stay_with_another_picture(&mut self) {
        for turns in [-2, 5] {
            self.wheel(turns).await;
            self.still().await;
            let was = self.view();
            self.key(RIGHT, 0).await;
            self.until(|t| t.app.on_view.borrow().as_ref().map(|e| e.name()) == Some(t.chosen())).await;
            self.still().await;
            let now = self.view();
            let off = (now.middle.0 - was.middle.0).hypot(now.middle.1 - was.middle.1);
            self.expect((now.zoom / was.zoom - 1.0).abs() < 0.01 && off < 0.003, "it is seen from the same place", (was, now));
        }
    }

    async fn zoom_and_place_stay_when_the_window_changes(&mut self) {
        self.wheel(-2).await;
        self.still().await;
        let (was, size) = (self.view(), self.app.view.width());
        // (Floating, a window may choose its size.)
        self.resize(900, 1000).await;
        let now = self.view();
        let smaller = self.app.view.width();
        self.expect(smaller < size, "the window is smaller", (size, smaller));
        let off = (now.middle.0 - was.middle.0).hypot(now.middle.1 - was.middle.1);
        self.expect((now.zoom / was.zoom - 1.0).abs() < 0.01 && off < 0.003, "the picture is as large in it, and in the same place", (was, now));
        self.resize(SIZE.0 as i32, SIZE.1 as i32).await;
    }

    /// With the list around the picture.
    async fn around(&mut self) {
        self.key(L, 0).await;
        self.expect(self.app.view.around(), "L puts the list around the picture", ());
    }

    /// The window's points in the middle of the ring's left, right, lower and upper band.
    fn bands(&self) -> [(f64, f64); 4] {
        let ([left, top, right, end], v) = (self.app.view.edges().map(|v| v as f64), &self.app.wall);
        let (x, y) = ((left + right) * 0.5, (top + end) * 0.5);
        [(left - 60.0, y), (right + 60.0, y), (x, end + 60.0), (x, top - 60.0)].map(|p| self.in_window(v, p))
    }

    /// A picture of the list that is where the one shown is, if any. (A pixel for rounding.)
    fn hidden(&self) -> Option<Place> {
        let [left, top, right, end] = self.app.view.edges();
        self.wall().seen.into_iter().find(|p| p.x + p.w > left + 1.0 && p.x < right - 1.0 && p.y + p.h > top + 1.0 && p.y < end - 1.0)
    }

    async fn the_ring_is_even_and_close_and_never_behind_the_picture(&mut self) {
        self.around().await;
        for _ in 0..6 {
            let (wall, [left, top, right, end]) = (self.wall(), self.app.view.edges());
            let all: Vec<Place> = wall.places.iter().flatten().copied().collect();
            let most = |edge: &dyn Fn(&Place) -> f32| all.iter().map(edge).fold(f32::MIN, f32::max);
            let wide = (left + most(&|p| -p.x), most(&|p| p.x + p.w) - right);
            let high = (top + most(&|p| -p.y), most(&|p| p.y + p.h) - end);
            self.expect((wide.0 - wide.1).abs() < 3.0 && (high.0 - high.1).abs() < 3.0 && wide.0 > 100.0 && high.0 > 80.0, "the ring is as wide left as right, as high above as below", (wide, high));
            let covered = all.iter().map(|p| p.w * p.h).sum::<f32>();
            let room = (right - left + wide.0 + wide.1) * (end - top + high.0 + high.1) - (right - left + 28.0) * (end - top + 28.0);
            self.expect((covered / room - 1.0).abs() < 0.02, "all have come to their places, without gaps", (covered, room));
            self.expect(wall.astray.is_empty() && !wall.moving, "each is exactly in its place", (wall.moving, &wall.astray));
            let near = |edge: &dyn Fn(&Place) -> f32| all.iter().any(|p| (12.0..16.5).contains(&edge(p)));
            let found = [near(&|p| left - p.x - p.w), near(&|p| p.x - right), near(&|p| top - p.y - p.h), near(&|p| p.y - end)];
            self.expect(found == [true; 4], "it comes close to the picture at every side", (found, left, top, right, end));
            self.hands.key(RIGHT, true);
            self.hands.key(RIGHT, false);
            for _ in 0..12 {
                wait(12).await;
                self.expect(self.hidden().is_none(), "none is behind it, also on the way to another", self.hidden());
                self.expect(self.wall().astray.is_empty(), "the ring changes with the picture, as a whole", self.wall().astray);
            }
            self.until(|t| t.app.on_view.borrow().as_ref().map(|e| e.name()) == Some(t.chosen())).await;
            self.still().await;
        }
        let zoom = self.view().zoom;
        self.expect(zoom == 1.0, "the picture is whole", zoom);
    }

    async fn the_ring_goes_on_around_the_picture(&mut self) {
        self.around().await;
        self.go(self.bands()[2]).await;
        let inside = |t: &Self| t.wall().places.iter().enumerate().filter(|(_, p)| p.is_some()).map(|(i, _)| i).collect::<Vec<_>>();
        let first = inside(self);
        self.wheel(1).await;
        self.still().await;
        let next = inside(self);
        self.expect(first[0] == 0 && next[0] == 3 && next.windows(2).all(|w| w[1] == w[0] + 1), "a notch brings the next few, in their order", (first, next));
        for notches in [3, 1, 5, -4, 4, -7] {
            self.wheel(notches).await;
            self.until(|t| t.wall().ready.iter().all(|r| *r)).await;
            self.still().await;
            let wall = self.wall();
            let count = wall.places.iter().flatten().count();
            self.expect(wall.astray.is_empty() && wall.seen.len() == count && wall.ready.iter().all(|r| *r), "after any turn of the wheel all are there, in their places", (notches, count, wall.seen.len(), wall.astray, wall.moving));
        }
        for way in [1, -1] {
            for _ in 0..30 {
                self.wheel(way).await;
                for _ in 0..3 {
                    wait(12).await;
                    self.expect(self.hidden().is_none(), "none is behind it on the way", self.hidden());
                }
            }
            self.still().await;
            let (wall, now) = (self.wall(), inside(self));
            let end = if way > 0 { *now.last().unwrap() == wall.places.len() - 1 } else { now[0] == 0 };
            self.expect(end && now.len() >= 12, "at the end the last ones, at the start the first, and it is full", now);
        }
    }

    async fn only_a_comfortable_number_is_shown_and_read(&mut self) {
        let count = self.app.wall.len();
        self.around().await;
        let wall = self.wall();
        let shown = wall.places.iter().flatten().count();
        self.expect((12..=30).contains(&shown) && shown < count, "some are around it", (shown, count));
        self.expect(wall.seen.len() == shown, "and no others are drawn", wall.seen.len());
    }

    async fn the_wheel_around_the_picture_scrolls_and_over_it_zooms(&mut self) {
        self.around().await;
        for (x, y) in self.bands() {
            self.go((x, y)).await;
            let was = self.wall().top;
            self.wheel(1).await;
            self.still().await;
            let (top, zoom) = (self.wall().top, self.view().zoom);
            self.expect(top > was + 50.0 && zoom == 1.0, "at every side it scrolls", (x, y, was, top, zoom));
            self.wheel(-1).await;
            self.still().await;
        }
        let was = self.wall().top;
        self.go(self.on_view(0.5, 0.5)).await;
        self.wheel(-2).await;
        self.still().await;
        let (top, zoom) = (self.wall().top, self.view().zoom);
        self.expect(top == was && zoom > 1.2, "over the picture it zooms", (was, top, zoom));
    }

    async fn clicks_around_the_picture_shuffle_nothing(&mut self) {
        self.around().await;
        for _ in 0..3 {
            let (at, before) = (self.some_picture(), self.wall());
            let inside = |w: &wall::Stand| w.places.iter().map(|p| p.is_some()).collect::<Vec<_>>();
            self.click(self.on_picture(at)).await;
            self.until(|t| t.app.on_view.borrow().as_ref().map(|e| e.name()) == Some(t.chosen())).await;
            self.still().await;
            let after = self.wall();
            // (In a wide ring as in a narrow one, each is where it was among the others.)
            let order = |w: &wall::Stand| {
                let mut all: Vec<_> = w.places.iter().enumerate().filter_map(|(i, p)| Some((i, (*p)?))).collect();
                all.sort_by(|a, b| (a.1.x + a.1.w * 0.5).total_cmp(&(b.1.x + b.1.w * 0.5)));
                all.iter().filter(|(_, p)| p.y < 100.0 && p.h > 100.0).map(|(i, _)| *i).collect::<Vec<_>>()
            };
            let calm = order(&before) == order(&after) || order(&before).is_empty();
            self.expect(self.app.wall.at() == Some(at) && inside(&after) == inside(&before), "chosen, and the same are around it", (at, self.app.wall.at()));
            self.expect(calm && after.top == before.top, "in the same order, and nothing scrolled", (before.top, after.top));
        }
        let at = self.app.wall.at().unwrap();
        let edge = self.app.view.edges()[2] as f64 + self.view().wall.0.0 - 30.0;
        self.click(self.on_view(edge / SIZE.0 as f64, 0.5)).await;
        let next = self.app.wall.at();
        self.expect(next == Some(at + 1), "a click at the right side of the picture goes on", (at, next));
    }

    async fn a_narrow_window_has_the_list_under_the_picture(&mut self) {
        self.around().await;
        self.resize(560, 900).await;
        let (wall, zoom) = (self.view().wall, self.view().zoom);
        self.expect(wall.0.1 > 900.0 * view::SHARE && zoom == 1.0, "it is under it", (wall, zoom));
        self.resize(SIZE.0 as i32, SIZE.1 as i32).await;
        let wall = self.view().wall;
        self.expect(wall.0.1 < 60.0, "and around it again with more room", wall);
    }

    async fn home_shows_the_whole_picture_again(&mut self) {
        self.wheel(-3).await;
        self.hands.hold(CTRL | SHIFT);
        self.wheel(3).await;
        self.key(HOME, 0).await;
        let now = self.view();
        self.expect(now.zoom == 1.0 && now.angle == 0.0 && (now.middle.0 - 0.5).abs() < 0.002, "upright, whole, in the middle", now);
    }

    async fn the_list_shows_four_rows_and_a_fading_one(&mut self) {
        self.wheel(6).await;
        self.still().await;
        let wall = self.wall();
        let mean = wall.places.iter().flatten().map(|p| p.h).sum::<f32>() / wall.places.len() as f32;
        self.expect((wall.open / mean - 5.0).abs() < 0.1 && wall.open <= wall.most, "about five rows are open", (wall.open, mean));
        self.expect(wall.bar.is_some() && wall.end > 1.0, "there is more, and a scroll bar", (wall.bar, wall.end));
    }

    async fn the_list_spreads_when_seen_smaller(&mut self) {
        let wide = |wall: &wall::Stand| wall.places.iter().flatten().map(|p| p.x + p.w).fold(0.0, f32::max);
        let was = wide(&self.wall());
        self.wheel(6).await;
        self.still().await;
        let now = wide(&self.wall());
        self.expect(now > was * 1.15, "its rows are longer", (was, now));
        self.key(HOME, 0).await;
        let back = wide(&self.wall());
        self.expect((back / was - 1.0).abs() < 0.1, "and as they were with the picture whole", (was, back));
    }

    async fn pictures_move_softly_and_never_jump(&mut self) {
        // Every frame while the list is laid out anew: how far does a picture in sight go in one?
        let (worst, moved) = (Rc::new(Cell::new(0.0f64)), Rc::new(Cell::new(0.0f64)));
        let last = RefCell::new(None);
        let zoom = Cell::new(0.0);
        let ticks = self.app.view.add_tick_callback(glib::clone!(#[strong] worst, #[strong] moved, #[weak(rename_to = app)] self.app, #[upgrade_or] glib::ControlFlow::Break, move |_, _| {
            let (wall, ((x, y), k)) = (app.wall.stand(), app.view.stand().wall);
            if zoom.replace(k) != k {
                last.take(); // (the camera moved, not they)
            }
            let at: Vec<_> = wall.places.iter().map(|p| p.map(|p| (x + p.x as f64 * k, y + p.y as f64 * k))).collect();
            if let Some(was) = last.replace(Some(at.clone())) {
                for (a, b) in was.iter().zip(&at).take(12).filter_map(|(a, b)| Some(((*a)?, (*b)?))) {
                    let step = (a.0 - b.0).hypot(a.1 - b.1);
                    worst.set(worst.get().max(step));
                    moved.set(moved.get() + step);
                }
            }
            glib::ControlFlow::Continue
        }));
        self.wheel(5).await;
        self.still().await;
        ticks.remove();
        self.expect(moved.get() > 100.0, "they move", moved.get());
        self.expect(worst.get() < 60.0, "by less than 60 pixels a frame", worst.get());
    }

    /// (At a clock that goes in steps larger than a frame, some show the same picture again.)
    async fn what_moves_moves_in_every_frame(&mut self) {
        let clock = self.app.window.frame_clock().unwrap();
        let tops: Rc<RefCell<Vec<f64>>> = Rc::default();
        let seen = clock.connect_after_paint(glib::clone!(#[strong] tops, #[strong(rename_to = wall)] self.app.wall, move |_| tops.borrow_mut().push(wall.stand().top)));
        self.app.wall.scroll(500.0);
        self.still().await;
        clock.disconnect(seen);
        let tops = tops.take();
        // (From its first move to where it is nearly there.)
        let way: Vec<f64> = tops.iter().copied().filter(|t| (1.0..495.0).contains(t)).collect();
        let again = way.windows(2).filter(|t| t[0] == t[1]).count();
        self.expect(way.len() > 10 && again * 10 < way.len(), "the list is somewhere else in each frame of a scroll", (again, way.len()));
    }

    /// (It is a picture of its label, renewed now and then: `inku_ui::kept`.)
    async fn the_title_shows_what_it_says(&mut self) {
        let label = self.app.title.clone();
        let kept = label.parent().unwrap();
        let renderer = self.app.window.renderer().unwrap();
        let pixels = |widget: &gtk::Widget| {
            let (w, h) = (widget.width(), widget.height());
            let snap = gtk::Snapshot::new();
            gtk::WidgetPaintable::new(Some(widget)).snapshot(&snap, w as f64, h as f64);
            let Some(node) = snap.to_node() else { return Vec::new() }; // (not drawn since it changed)
            let texture = renderer.render_texture(node, Some(&gtk::graphene::Rect::new(0.0, 0.0, w as f32, h as f32)));
            let mut pixels = vec![0u8; (w * h * 4) as usize];
            texture.download(&mut pixels, w as usize * 4);
            pixels
        };
        wait(150).await;
        let was = pixels(&kept);
        self.wheel(-3).await;
        self.still().await;
        wait(150).await; // (its turn has come, and it is drawn)
        let (now, right) = (pixels(&kept), pixels(label.upcast_ref()));
        self.expect(now != was, "another zoom is seen in it", label.label());
        let off = now.iter().zip(&right).map(|(a, b)| a.abs_diff(*b)).max();
        self.expect(now.len() == right.len() && off <= Some(3), "as the label itself looks", off);
    }

    async fn a_drag_moves_the_picture(&mut self) {
        let was = self.view();
        self.drag(self.on_view(0.5, 0.3), (140.0, 130.0)).await;
        let now = self.view();
        let by = ((now.middle.0 - was.middle.0) * self.app.view.width() as f64, (now.middle.1 - was.middle.1) * self.app.view.height() as f64);
        self.expect((by.0 - 140.0).abs() < 2.0 && (by.1 - 130.0).abs() < 2.0 && now.zoom == was.zoom, "it goes with the pointer", by);
    }

    async fn shift_rolls_with_the_left_button_and_moves_with_the_middle_one(&mut self) {
        let was = self.view();
        self.hands.hold(SHIFT);
        self.drag_with(MIDDLE, self.on_view(0.5, 0.3), (140.0, 130.0)).await;
        let now = self.view();
        let by = ((now.middle.0 - was.middle.0) * self.app.view.width() as f64, (now.middle.1 - was.middle.1) * self.app.view.height() as f64);
        self.expect((by.0 - 140.0).abs() < 2.0 && (by.1 - 130.0).abs() < 2.0 && now.angle == 0.0, "the middle one moves the picture", (by, now.angle));
        self.drag(self.on_view(0.5, 0.3), (100.0, 0.0)).await;
        self.hands.hold(0);
        let angle = self.view().angle;
        self.expect(angle > 5.0, "the left one rolls it", angle);
    }

    async fn mirror_and_values(&mut self) {
        self.key(H, 0).await;
        let on = self.view().mirrored;
        self.key(H, 0).await;
        let off = self.view().mirrored;
        self.expect(on && !off, "H mirrors, and once more takes it back", (on, off));
        self.hands.key(M, true);
        let held = self.until(|t| t.view().values == 1.0).await;
        self.hands.key(M, false);
        let gone = self.until(|t| t.view().values == 0.0).await;
        self.expect(held && gone, "M shows the values for as long as it is held", (held, gone));
    }

    async fn drawn_renames_greys_and_is_undone(&mut self) {
        let (name, count) = (self.chosen(), self.app.wall.len());
        let (plain, drawn) = (self.folder.join(&name), self.folder.join(name.replace(".png", "_drawn.png")));
        self.key(D, 0).await;
        let marked = self.until(|t| t.app.wall.chosen().is_some_and(|e| e.is_drawn())).await;
        self.still().await;
        self.expect(marked && drawn.exists() && !plain.exists(), "its file is called _drawn, and it is still the chosen one", (self.chosen(), drawn.exists(), plain.exists()));
        let (at, seen) = (self.app.wall.at().unwrap(), self.wall().opacity);
        let others = self.some_picture();
        self.expect(self.app.wall.len() == count && seen[at] < seen[others] - 0.1, "it stays in the list, fainter than the others", (count, seen[at], seen[others]));
        let says = self.app.count.label();
        self.expect(says == format!("1 of {count} drawn"), "the title bar counts it", says);
        self.key(D, CTRL).await;
        let left = self.app.wall.len();
        self.key(D, CTRL).await;
        self.expect(left == count - 1 && self.app.wall.len() == count, "Ctrl+D leaves it out, and once more brings it back", (left, count));
        self.key(Z, CTRL).await;
        let back = self.until(|t| t.app.count.label().starts_with("0 of")).await;
        self.expect(back && plain.exists() && !drawn.exists(), "Ctrl+Z gives it its name back", (back, plain.exists(), drawn.exists()));
    }

    async fn the_list_is_calm_and_lights_up_under_the_pointer(&mut self) {
        self.around().await;
        let calm = self.wall().opacity;
        let (at, other) = (self.some_picture(), self.app.wall.at().unwrap());
        self.expect(calm[at] < 0.9 && calm[other] < 0.9, "the list is darker than the picture shown", (calm[at], calm[other]));
        self.go(self.on_picture(at)).await;
        self.still().await;
        let lit = self.wall().opacity;
        self.expect(lit[at] == 1.0 && lit.iter().filter(|o| **o > 0.9).count() == 1, "the one under the pointer lights up, alone", lit[at]);
        self.go(self.on_view(0.5, 0.5)).await;
        self.still().await;
        self.expect(self.wall().opacity[at] == calm[at], "and is calm again after it", self.wall().opacity[at]);
    }

    async fn the_background_lives_and_rests(&mut self) {
        let ground = || inku_ui::theme::now().ground;
        let there = self.until(|t| t.app.view.backdrop().is_some()).await;
        self.expect(there, "it is behind the canvas", there);
        let was = self.app.view.backdrop();
        let moves = self.until(|t| t.app.view.backdrop() != was).await;
        self.expect(moves && !self.view().moving, "it moves while nothing else does", self.view());
        wait(300).await;
        let living = ground();
        self.key(B, 0).await;
        wait(60).await;
        let (off, plain) = (self.app.view.backdrop().is_none(), ground());
        self.expect(off && plain != living, "B takes it away, and its colours", (off, plain, living));
        self.key(B, 0).await;
        let back = self.until(|t| t.app.view.backdrop().is_some() && ground() != plain).await;
        self.expect(back, "and brings both back", back);
        // (Another window beside it, with the focus and the pointer.)
        let other = gtk::Window::builder().title("other").build();
        other.present();
        self.until(|t| !t.app.window.is_active() && t.app.window.width() < SIZE.0 as i32).await;
        self.go((SIZE.0 as f64 * 0.75, SIZE.1 as f64 * 0.5)).await;
        self.still().await; // (the list has come to its places in the narrower window)
        wait(400).await;
        let (left, rests) = (!self.app.window.is_active(), self.app.view.backdrop());
        wait(1300).await; // (longer than the once a second it is looked after)
        self.expect(left && rests.is_some() && self.app.view.backdrop() == rests, "it rests while the user is in another window", left);
        other.destroy();
        let again = self.until(|t| t.app.view.backdrop() != rests).await;
        self.expect(again, "and goes on when they are back", again);
        self.until(|t| t.app.window.width() == SIZE.0 as i32).await;
        self.still().await;
    }

    /// The middle of a widget, in the window.
    fn middle_of(&self, widget: &impl IsA<gtk::Widget>) -> (f64, f64) {
        self.in_window(widget, (widget.width() as f64 * 0.5, widget.height() as f64 * 0.5))
    }

    async fn the_check_stays_on_the_picture(&mut self) {
        self.around().await;
        let check = self.app.drawn.clone();
        let [_, top, right, _] = self.app.view.edges();
        let (corner, at) = (self.in_window(&self.app.wall, (right as f64, top as f64)), self.middle_of(&check));
        self.expect((corner.0 - at.0).abs() < 3.0 && (corner.1 - at.1).abs() < 3.0, "it is on the corner", (corner, at));
        let was = self.chosen();
        self.click(at).await;
        let marked = self.until(|t| t.app.wall.chosen().is_some_and(|e| e.is_drawn())).await;
        self.expect(marked && check.is_active(), "a click on it marks the picture, and chooses no other", (was, self.chosen()));
        self.go(self.on_view(0.5, 0.5)).await;
        self.key(Z, CTRL).await;
        self.until(|t| t.app.wall.chosen().is_some_and(|e| !e.is_drawn())).await;
        self.wheel(-6).await;
        self.still().await;
        let (at, wide) = (self.middle_of(&check), self.app.view.width() as f64);
        self.expect(at.0 < wide - 15.0 && at.0 > wide * 0.8 && at.1 > 34.0, "with the corner out of the window it stays in it", at);
    }

    async fn the_buttons_in_the_title_bar_do_what_the_keys_do(&mut self) {
        let app = self.app.clone();
        self.click(self.middle_of(&app.values)).await;
        let on = self.until(|t| t.view().values == 1.0).await;
        self.click(self.middle_of(&app.values)).await;
        let off = self.until(|t| t.view().values == 0.0).await;
        self.expect(on && off, "the values, and the colours again", (on, off));
        self.click(self.middle_of(&app.mirror)).await;
        let on = self.view().mirrored;
        self.key(H, 0).await;
        self.expect(on && !self.view().mirrored && !app.mirror.is_active(), "mirrored; H takes it back, and the button shows it", (on, app.mirror.is_active()));
        self.click(self.middle_of(&app.around)).await;
        let around = app.view.is_around();
        self.click(self.middle_of(&app.under)).await;
        self.expect(around && !app.view.is_around(), "the list around the picture, and under it", (around, app.view.is_around()));
        self.key(L, 0).await;
        self.expect(app.around.is_active(), "L is seen in them", ());
    }

    async fn a_new_file_comes_into_the_list(&mut self) {
        let (count, new) = (self.app.wall.len(), self.folder.join("z-new.png"));
        std::fs::copy(self.folder.join("p001.png"), &new).unwrap();
        let came = self.until(|t| t.app.wall.len() == count + 1).await;
        std::fs::remove_file(new).unwrap();
        let went = self.until(|t| t.app.wall.len() == count).await;
        self.expect(came && went, "and goes when it is deleted", (came, went));
    }

    // ---- Speed ----

    async fn speed(&mut self) {
        /// Times of the frames in which something moved (the same picture again is no frame to the eye): when each
        /// began (µs), and the work in it (ms).
        type Frames = Rc<RefCell<Vec<(i64, f32)>>>;
        let (frames, began): (Frames, _) = (Rc::default(), Rc::new(Cell::new(Instant::now())));
        let clock = self.app.window.frame_clock().unwrap();
        clock.connect_before_paint(glib::clone!(#[strong] began, move |_| began.set(Instant::now())));
        let (view, last) = (self.app.view.clone(), Cell::default());
        clock.connect_after_paint(glib::clone!(#[strong] frames, move |clock| {
            let work = began.get().elapsed().saturating_sub(inku_ui::pacing::last_wait());
            let (canvas, wall) = (view.stand(), view.wall().stand());
            let now = (view.wall().at(), canvas.middle, canvas.zoom, wall.top, wall.seen.iter().map(|p| p.x + p.y + p.w).sum::<f32>());
            if last.replace(Some(now)) != Some(now) {
                frames.borrow_mut().push((inku_ui::pacing::frame_time(clock), work.as_secs_f32() * 1e3));
            }
        }));
        let mut results = inku_bench_stats::Results::default();
        let only = std::env::var("INKU_REFS_SPEED").ok();
        for (name, runs) in ["scroll", "around", "zoom", "rearrange", "next"].into_iter().filter(|s| only.as_ref().is_none_or(|only| s.contains(only))).flat_map(|s| (1..=3).map(move |run| (s, run))) {
            self.afresh().await;
            if name == "scroll" {
                self.go(self.on_picture(self.some_picture())).await;
            }
            if name == "around" {
                self.around().await;
                self.go(self.bands()[0]).await;
            }
            frames.borrow_mut().clear();
            for i in 0..30 {
                match name {
                    "scroll" | "around" => self.hands.wheel(1),
                    "zoom" => self.hands.wheel(if i % 16 < 8 { 1 } else { -1 }),
                    // (Standing still between the turns, it is laid out for the zoom.)
                    "rearrange" if i % 10 == 0 => self.wheel(if i % 20 == 0 { 6 } else { -6 }).await,
                    "next" if i % 5 == 0 => self.app.wall.step(1),
                    _ => {}
                }
                wait(50).await;
            }
            let frames = frames.take();
            let work = inku_bench_stats::dist(&frames.iter().map(|f| f.1).collect::<Vec<_>>()).unwrap();
            let apart: Vec<f32> = frames.windows(2).map(|f| (f[1].0 - f[0].0) as f32 / 1e3).collect();
            let apart = inku_bench_stats::dist(&apart).unwrap();
            println!("trial: {name:9} {:5.0} frames a second, one in a hundred slower than {:5.1} ms; work {:4.2} ms a frame, one in a hundred over {:5.2}", 1e3 / apart.avg, apart.p99, work.avg, work.p99);
            for (metric, value) in [("interval_mean_ms", apart.avg), ("interval_p99_ms", apart.p99), ("cpu_mean_ms", work.avg), ("cpu_p99_ms", work.p99)] {
                if name == "next" && metric.starts_with("interval") {
                    continue; // (it rests between the pictures)
                }
                results.add(name, runs, metric, value as f64);
            }
        }
        let on_gpu = self.wall().on_gpu;
        self.expect(on_gpu, "the GPU draws the list", on_gpu);
        _ = std::fs::rename(out().join("speed.tsv"), out().join("speed-before.tsv"));
        std::fs::create_dir_all(out()).unwrap();
        std::fs::write(out().join("speed.tsv"), results.to_tsv()).unwrap();
    }
}
