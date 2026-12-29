//! "Report a problem" (Settings, F12): a card for the user's words and a picture of the window as it was, saved as a
//! folder of files whoever fixes it can start from. Nothing is sent anywhere.

use super::*;

/// The window as it looks now, drawn by its own renderer.
fn picture(app: &App) -> Option<gdk::Texture> {
    let child = app.window.child()?;
    let (w, h) = (child.width(), child.height());
    let snapshot = gtk::Snapshot::new();
    gtk::WidgetPaintable::new(Some(&child)).snapshot(&snapshot, w as f64, h as f64);
    let area = gtk::graphene::Rect::new(0.0, 0.0, w as f32, h as f32);
    Some(app.window.renderer()?.render_texture(snapshot.to_node()?, Some(&area)))
}

thread_local!(static OPEN: Cell<bool> = const { Cell::new(false) });

/// Take the picture, then show the card (so the card is not in it).
pub(super) fn ask_report(app: &Rc<App>) {
    if OPEN.replace(true) {
        return;
    }
    let Some(clock) = app.window.frame_clock() else { return show_card(app, None) };
    // Right after a frame is painted: from the next change on until then, GTK has nothing to
    // draw the window from. (A few frames, should something have changed again at once.)
    let (weak, tries, handler) = (Rc::downgrade(app), Cell::new(0), Rc::new(Cell::new(None)));
    let mine = handler.clone();
    handler.set(Some(clock.connect_after_paint(move |clock| {
        let Some(app) = weak.upgrade() else { return };
        let shot = picture(&app);
        if shot.is_none() && tries.replace(tries.get() + 1) < 5 {
            return app.window.queue_draw();
        }
        if let Some(id) = mine.take() {
            clock.disconnect(id);
            // (Out of the painting first.)
            glib::idle_add_local_once(move || show_card(&app, shot));
        }
    })));
    app.window.queue_draw();
}

fn show_card(app: &Rc<App>, shot: Option<gdk::Texture>) {
    let card = ask_column();
    card.append(&ask_head(icon::FLAG, "Report a problem", "Saves a folder on this computer, to give to whoever fixes it. Nothing is sent."));

    let words = gtk::TextView::new();
    words.set_wrap_mode(gtk::WrapMode::WordChar);
    words.set_accepts_tab(false);
    words.add_css_class("ink-report-words");
    let scroll = gtk::ScrolledWindow::builder().child(&words).min_content_height(90).max_content_height(200).propagate_natural_height(true).build();
    let question = gtk::Label::new(Some("What did you do, what happened, and what should have?"));
    question.add_css_class("ink-ask-detail");
    question.set_xalign(0.0);
    card.append(&question);
    card.append(&scroll);

    let with_picture = gtk::CheckButton::with_label("With this picture of the window");
    with_picture.set_active(shot.is_some());
    if shot.is_none() {
        log::warn("no picture of the window could be taken for a problem report");
    }
    if let Some(shot) = &shot {
        let preview = gtk::Picture::for_paintable(shot);
        // (Over an empty box, whose size it takes: a picture on its own asks for all of its pixels.)
        let space = gtk::Box::new(gtk::Orientation::Vertical, 0);
        space.set_size_request(320, 180);
        let framed = gtk::Overlay::builder().child(&space).build();
        framed.add_overlay(&preview);
        with_picture.bind_property("active", &preview, "opacity").transform_to(|_, on: bool| Some(if on { 1.0 } else { 0.25 })).sync_create().build();
        card.append(&framed);
        card.append(&with_picture);
    }

    let cancel = ask_button(icon::BACK, "Cancel", Some("Esc"));
    let save = ask_button(icon::SAVE, "Save report", Some("Ctrl+↩"));
    save.add_css_class("ink-ask-save");
    let gap = gtk::Box::new(gtk::Orientation::Horizontal, 0);
    gap.set_hexpand(true);
    let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 6);
    buttons.append(&cancel);
    buttons.append(&gap);
    buttons.append(&save);
    card.append(&buttons);

    let sheet = Rc::new(Sheet::open(app, "info", &card));
    let done = {
        let (app, sheet, words) = (app.clone(), sheet.clone(), words.clone());
        Rc::new(move |keep: bool| {
            if !OPEN.replace(false) {
                return;
            }
            sheet.close();
            if keep {
                let buffer = words.buffer();
                let said = buffer.text(&buffer.start_iter(), &buffer.end_iter(), false).to_string();
                let shot = shot.clone().filter(|_| with_picture.is_active());
                glib::spawn_future_local(save_report(app.clone(), said, shot));
            }
        })
    };
    let answer = done.clone();
    cancel.connect_clicked(move |_| answer(false));
    let answer = done.clone();
    save.connect_clicked(move |_| answer(true));
    let keys = gtk::EventControllerKey::new();
    keys.set_propagation_phase(gtk::PropagationPhase::Capture);
    keys.connect_key_pressed(move |_, key, _, mods| {
        match key {
            gdk::Key::Escape => done(false),
            gdk::Key::Return | gdk::Key::KP_Enter if mods.contains(gdk::ModifierType::CONTROL_MASK) => done(true),
            _ => return glib::Propagation::Proceed,
        }
        glib::Propagation::Stop
    });
    sheet.card.add_controller(keys);
    words.grab_focus();
}

/// `report.md`: read first, by a person or an AI that knows nothing of what happened.
fn report_text(said: &str, picture: bool, gpu_reports: usize) -> String {
    let said = if said.trim().is_empty() { "(nothing written)" } else { said.trim() };
    let done = Some(inku_diag::actions::list()).filter(|l| !l.is_empty()).unwrap_or("(nothing yet)\n".into());
    let mut out = format!(
        "# Problem report\n\n## In the user's words\n\n{said}\n\n## This inku\n\n- version {}, commit {}\n- debug switches: {}\n\n## The last things done (oldest first, times since launch)\n\n{done}\n## The files here\n\n",
        env!("CARGO_PKG_VERSION"),
        env!("INKU_GIT"),
        inku_diag::flags::summary(),
    );
    out += "- `log.txt`: the machine, then problems, slowness, events\n- `settings.txt`: the settings that are not the default\n";
    if picture {
        out += "- `window.png`: the window just before the report was asked for\n";
    }
    if gpu_reports > 0 {
        out += "- `gpu-report-*.txt`: what the GPU was doing when it hung or was lost in this run\n";
    }
    out
}

/// Write the folder, then show it in the file manager.
async fn save_report(app: Rc<App>, said: String, shot: Option<gdk::Texture>) {
    let stamp = glib::DateTime::now_local().ok().and_then(|d| d.format("%Y-%m-%d_%H-%M-%S").ok()).unwrap_or_default();
    let Some(folder) = settings::data_dir().map(|d| d.join("reports").join(stamp.as_str())) else {
        return app.canvas.notice("The report could not be saved: there is no home folder");
    };
    let (log_text, settings) = (log::text(), settings::for_report());
    let to = folder.clone();
    // (Off the UI thread: the picture takes a while to pack.)
    let written = gio::spawn_blocking(move || -> Result<(), String> {
        let fail = |e: std::io::Error| e.to_string();
        std::fs::create_dir_all(&to).map_err(fail)?;
        let mine = format!("-{}.txt", std::process::id());
        let mut gpu_reports = 0;
        for file in log::log_dir().and_then(|dir| std::fs::read_dir(dir).ok()).into_iter().flatten().flatten() {
            let name = file.file_name().to_string_lossy().into_owned();
            if name.starts_with("gpu-report-") && name.ends_with(&mine) {
                std::fs::copy(file.path(), to.join(&name)).map_err(fail)?;
                gpu_reports += 1;
            }
        }
        if let Some(shot) = &shot {
            shot.save_to_png(to.join("window.png")).map_err(|e| e.to_string())?;
        }
        std::fs::write(to.join("log.txt"), log_text).map_err(fail)?;
        std::fs::write(to.join("settings.txt"), settings).map_err(fail)?;
        std::fs::write(to.join("report.md"), report_text(&said, shot.is_some(), gpu_reports)).map_err(fail)
    })
    .await
    .unwrap_or_else(|_| Err("writing it failed".into()));
    if let Err(why) = written {
        log::warn(format!("a problem report could not be saved: {why}"));
        return app.canvas.notice("The report could not be saved");
    }
    app.canvas.notice("Report saved");
    let _ = gtk::FileLauncher::new(Some(&gio::File::for_path(folder.join("report.md")))).open_containing_folder_future(Some(&app.window)).await;
}
