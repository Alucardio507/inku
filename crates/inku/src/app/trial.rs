//! Tests of the app's window as a user has it: the real one, out of sight, given real input (`inku_hands::stage`).
//! For what no smaller test can show: flows across the window, the canvas and a file. A step that fails says what it waited for.
//!
//!   scripts/dev.sh check inku trial

use super::*;
use inku_hands::stage::{self, Stage};
use inku_hands::{Hands, LEFT, words};

const SIZE: (u32, u32) = (1280, 800);
/// The side of the drawing: a grainy one, so its file takes much longer than pressing the pen down.
const SIDE: i32 = 3000;

#[test]
fn trial_of_drawing_during_file_work() {
    let home = stage::home("inku", "files");
    _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(home.join("drawings")).unwrap();
    let grain: Vec<u8> = (0..SIDE * SIDE).flat_map(|_| glib::random_int().to_ne_bytes()).collect();
    gdk::MemoryTexture::new(SIDE, SIDE, gdk::MemoryFormat::R8g8b8x8, &glib::Bytes::from_owned(grain), SIDE as usize * 4).save_to_png(home.join("drawings/grain.png")).unwrap();
    let stage = Stage { test: "app::trial::inside", part: "files", home: &home, size: SIZE, env: "", fast: false };
    if let Err(why) = stage.run() {
        panic!("{why}");
    }
}

#[test]
#[ignore = "run by the trials"]
fn inside() {
    let Some(part) = stage::inside() else { return };
    inku_ui::pacing::prepare(false);
    let program = gtk::Application::builder().application_id("dev.barebones.inku.trial").flags(gio::ApplicationFlags::NON_UNIQUE).build();
    let done = Rc::new(Cell::new(false));
    program.connect_activate(glib::clone!(#[strong] done, move |program| {
        let app = build_app(program);
        let trial = Trial { app, hands: Arc::new(Hands::new(SIZE).unwrap()), folder: stage::home("inku", &part).join("drawings") };
        glib::spawn_future_local(glib::clone!(#[strong] done, #[weak] program, async move {
            trial.what_is_drawn_during_file_work_is_kept().await;
            done.set(true);
            program.quit();
        }));
    }));
    program.run_with_args::<&str>(&[]);
    assert!(done.get(), "the window closed before the trial was over");
}

#[derive(Clone)]
struct Trial {
    app: Rc<App>,
    hands: Arc<Hands>,
    folder: PathBuf,
}

impl Trial {
    async fn until(&self, what: &str, so: impl Fn(&App) -> bool) {
        let started = Instant::now();
        while !so(&self.app) {
            let app = &self.app;
            assert!(started.elapsed() < Duration::from_secs(20), "waited in vain until {what} (unsaved: {}, busy: {}, the status says: {})", app.canvas.is_dirty(), app.busy.get(), app.file_status.detail_text.borrow());
            glib::timeout_future(Duration::from_millis(5)).await;
        }
    }

    async fn tell(&self, words: &'static str) {
        let hands = self.hands.clone();
        gio::spawn_blocking(move || words::act(&hands, words, &mut 0)).await.unwrap().unwrap();
    }

    /// Open a file of the folder, as if picked in the file chooser. False: the drawing was kept.
    async fn open(&self, name: &str) -> bool {
        self.app.file_status.begin(FileAction::Open, "Open drawing", "");
        let opened = open_file(&self.app, &gio::File::for_path(self.folder.join(name))).await.unwrap().is_some();
        self.app.file_status.finish(Outcome::Cancelled("Open is over".into(), "".into()));
        opened
    }

    /// Answer the question with "Save".
    async fn save_first(&self) {
        self.until("a question is asked", asks).await;
        self.tell("key:ctrl+s").await;
    }

    /// Draw while the file is worked on, the pen still down when that is over, and be asked again; then keep the drawing.
    async fn draw_through_the_work(&self, x: f64) {
        self.press_during_the_work(x).await;
        self.until("it waits for the end of the stroke", |app| app.file_status.detail_text.borrow().starts_with("Finish the stroke")).await;
        self.hands.button(LEFT, false);
        self.until("it asks about the new stroke", asks).await;
        self.tell("key:escape").await;
        self.until("the drawing is kept", |app| !asks(app) && !app.file_status.active.get()).await;
        assert!(self.app.canvas.is_dirty(), "the new stroke is gone");
    }

    /// (At an `x` of its own: over an earlier stroke it would change nothing.)
    async fn press_during_the_work(&self, x: f64) {
        self.until("the file is worked on", works).await;
        self.hands.go(x, 500.0);
        self.hands.button(LEFT, true);
        self.until("the stroke begins", |app| app.canvas.is_drawing()).await;
        assert!(works(&self.app), "the file was done before the stroke began: this tested nothing, make SIDE larger");
        self.hands.go(x, 600.0);
    }

    async fn what_is_drawn_during_file_work_is_kept(&self) {
        let app = &self.app;
        self.until("the GPU is ready", |_| inku_gpu::initialization_finished()).await;
        self.until("the window is there", |app| app.window.is_active() && app.canvas.width() > 0).await;
        assert!(self.open("grain.png").await, "the first drawing was not opened");
        self.tell("drag:400,300,600,400").await;
        self.until("the stroke is drawn", |app| app.canvas.is_dirty() && !app.canvas.is_drawing()).await;

        // New
        self.tell("key:ctrl+n").await;
        self.save_first().await;
        self.draw_through_the_work(450.0).await;
        println!("trial: ok new");

        // Open, with nothing unsaved when it begins
        self.until("New is over", |app| !app.busy.get()).await;
        self.tell("key:ctrl+s").await;
        self.until("the drawing is saved", |app| !app.canvas.is_dirty() && !app.busy.get()).await;
        let saved = std::fs::read_dir(&self.folder).unwrap().map(|f| f.unwrap().file_name().into_string().unwrap()).find(|name| name.ends_with(".jxl")).unwrap();
        let trial = self.clone();
        let opening = glib::spawn_future_local(async move { trial.open(&saved).await });
        self.draw_through_the_work(600.0).await;
        assert!(!opening.await.unwrap(), "the drawing was replaced");
        println!("trial: ok open");

        self.a_held_preview_rests_and_comes_back().await;
        self.a_layer_keeps_still_under_a_stroke().await;
        self.tools_are_taken_from_the_menu().await;

        // Quit
        app.window.close();
        self.save_first().await;
        self.press_during_the_work(750.0).await;
        self.until("the save is over", |app| !app.busy.get()).await;
        self.hands.button(LEFT, false);
        self.until("the stroke ends", |app| !app.canvas.is_drawing()).await;
        assert!(app.window.is_visible() && !app.force_close.get() && app.canvas.is_dirty(), "it quit without the new stroke");
        println!("trial: ok quit");
    }

    /// An effect whose settings change while the preview button is held is worked out once, not over
    /// and over until the release; it is then what is shown and applied.
    async fn a_held_preview_rests_and_comes_back(&self) {
        use crate::effects_ui::testing::{apply, change, hold_preview, works};
        let canvas = &self.app.canvas;
        self.until("the file work is over", |app| !app.busy.get() && !app.canvas.is_drawing()).await;
        let layer = canvas.layers()[0].id;
        crate::effects_ui::open(&self.app.window, canvas, layer, inku_fx::EffectKind::Blur);
        self.until("the first preview is worked out", |_| !works()).await;
        hold_preview(true);
        change();
        self.until("the held preview is worked out, once", |_| !works()).await;
        hold_preview(false);
        assert!(!works(), "the preview worked out while held was not used");
        apply();
        assert!(!canvas.is_effect_active(), "what is shown was worked out again");
        canvas.undo(); // (the drawing as it was, for what follows)
        println!("trial: ok effect");
    }

    /// The tool button shows every tool; one is taken there, or taken and its settings opened.
    async fn tools_are_taken_from_the_menu(&self) {
        use crate::dock::testing::{click, is_out, pick, seen};
        let dock = &self.app.dock;
        self.tell("move:1200,400").await;
        self.tell("move:1250,400").await;
        self.until("the dock is out", |app| is_out(&app.dock)).await;
        let is = |name: &str, menu, editor| assert_eq!(seen(dock), (name.into(), [menu, editor]));
        click(dock);
        is("Brush", true, false);
        click(dock);
        is("Brush", false, false);
        click(dock);
        pick(dock, "Lasso", false);
        is("Lasso", false, false);
        click(dock);
        pick(dock, "Lasso", false);
        is("Lasso", false, false); // (taken again it is not put away)
        click(dock);
        pick(dock, "Eraser", true);
        is("Eraser", false, true);
        click(dock);
        is("Eraser", true, false);
        pick(dock, "Brush", false);
        is("Brush", false, false);
        println!("trial: ok tools");
    }

    /// Inverted or recoloured in the middle of a stroke, a layer took part of it in, and no undo step had the rest.
    async fn a_layer_keeps_still_under_a_stroke(&self) {
        let canvas = &self.app.canvas;
        let drawing = || { let image = canvas.export().image; (0..image.layer_count()).map(|i| image.layer_rgba(i).unwrap()).collect::<Vec<_>>() };
        let (before, index) = (drawing(), canvas.layers().iter().position(|l| l.selected).unwrap());
        self.hands.go(500.0, 250.0);
        self.hands.button(LEFT, true);
        self.until("the stroke begins", |app| app.canvas.is_drawing()).await;
        self.hands.go(640.0, 330.0);
        glib::timeout_future(Duration::from_millis(150)).await; // (what is drawn so far comes back from the GPU)
        canvas.invert_layer(index);
        canvas.recolor_layer(index);
        self.hands.go(760.0, 250.0);
        self.hands.button(LEFT, false);
        self.until("the stroke ends", |app| !app.canvas.is_drawing()).await;
        assert!(drawing() != before, "nothing was drawn");
        canvas.undo();
        assert!(drawing() == before, "one undo does not take the stroke back");
        println!("trial: ok stroke");
    }
}

fn asks(app: &App) -> bool {
    top_card(app.dock.widget()).is_some()
}

/// A file is being read or written now.
fn works(app: &App) -> bool {
    app.file_status.active.get() && app.file_status.progress.borrow().is_some()
}
