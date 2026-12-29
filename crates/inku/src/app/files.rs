//! Save, open and new: the flows behind Ctrl+S, Ctrl+Shift+S, Ctrl+E and Ctrl+N, with the
//! work on a background thread while drawing goes on.

use super::*;

/// Save before the drawing is replaced or the window closes. `Ok(true)`: saved, go on;
/// `Ok(false)`: the save was cancelled, so stop; `Err`: the save failed (nothing replaced).
pub(super) async fn save_first(app: &Rc<App>) -> Result<bool, String> {
    match save_inner(app, false).await {
        Ok(Some(_)) => Ok(true),
        Ok(None) => Ok(false),
        Err(msg) => {
            log::error(format!("The drawing was not saved: {msg}"));
            Err(format!("{} The drawing was not saved, so it was not replaced", sentence(&msg).trim_end_matches('.')))
        }
    }
}

/// Whether the drawing may be replaced now: it has nothing unsaved, or the user lets it go. Drawing goes on while a
/// save or an open works, so this asks again about what was drawn since the last answer: call it right before
/// replacing, with nothing awaited in between. `discarded` keeps what the user gave up between two calls; `answered`:
/// the question was already answered elsewhere.
async fn may_replace(app: &Rc<App>, detail: &str, discarded: &mut Option<u64>, mut answered: Option<Answer>) -> Result<bool, String> {
    loop {
        if app.canvas.is_drawing() {
            app.file_status.waiting("Finish the stroke or the transform to go on…");
            while app.canvas.is_drawing() {
                glib::timeout_future(Duration::from_millis(16)).await;
            }
        }
        let Some(unsaved) = app.canvas.unsaved_state().filter(|s| *discarded != Some(*s)) else { return Ok(true) };
        let answer = match answered.take() {
            Some(answer) => answer,
            None => {
                app.file_status.waiting("The drawing has unsaved changes — waiting for your answer…");
                let q = Ask {
                    danger: true,
                    title: "Discard unsaved changes?",
                    detail,
                    keep: "Keep",
                    go: (icon::CLOSE, "Discard"),
                    save: true,
                    facts: true,
                };
                app.ask_waiting(q).await
            }
        };
        match answer {
            Answer::Keep => return Ok(false),
            Answer::Save => {
                if !save_first(app).await? {
                    return Ok(false);
                }
            }
            Answer::Go => *discarded = Some(unsaved),
        }
    }
}

/// The suggested file name for the drawing: `art_<word-name>_<date>_<time>.jxl`.
pub(super) fn default_name(name: &DrawingName) -> String {
    let stamp = glib::DateTime::now_local()
        .ok()
        .and_then(|d| d.format("%Y-%m-%d_%H-%M-%S").ok())
        .map(|s| s.to_string())
        .unwrap_or_else(|| "undated".into());
    name.file_name(&stamp)
}

/// Whether a save could go into `dir` now: it is a folder, still there, and writable.
/// Asked of the file system each time (GIO's `access::can-write`, so ACLs and read-only mounts
/// count), because a drive can be unplugged between two saves.
pub(super) fn folder_writable(dir: &Path) -> bool {
    let attrs = "standard::type,access::can-write";
    gio::File::for_path(dir)
        .query_info(attrs, gio::FileQueryInfoFlags::NONE, gio::Cancellable::NONE)
        .is_ok_and(|info| info.file_type() == gio::FileType::Directory && info.boolean("access::can-write"))
}

/// A cancelled dialog is not an error.
pub(super) fn dismissed(e: &glib::Error) -> bool {
    e.matches(gtk::DialogError::Dismissed) || e.matches(gtk::DialogError::Cancelled)
}

/// Ctrl+S (`pick` false): with no folder yet, the file chooser; after that (or after
/// opening it from a folder that can be written to) a new copy in the same folder, written in the background without asking, while drawing goes on.
/// Ctrl+Shift+S (`pick` true): always the file chooser. One save at a time: Ctrl+S during a
/// save is refused, and the file status says so.
pub(super) async fn save(app: Rc<App>, pick: bool) {
    inku_diag::actions::did("save");
    if app.busy.get() {
        app.file_status.blocked(FileAction::Save);
        return;
    }
    if app.canvas.is_transforming() {
        app.canvas.notice("Finish the transform first: Enter applies it, Esc cancels it");
        return;
    }
    if !pick {
        app.check_save_folder();
    }
    let quick = !pick && app.quick_save_folder().is_some();
    if quick && !app.canvas.is_dirty() && !app.canvas.is_stroking() {
        app.canvas.notice("Already saved"); // another copy would be the same picture
        return;
    }
    app.busy.set(true);
    if !wait_for_pen_up(&app).await {
        app.canvas.notice("Lift the pen to save");
        app.busy.set(false);
        return;
    }
    if !pick && app.quick_save_folder().is_some() {
        app.file_status.begin(FileAction::Save, "Saving a new copy", "In the background — keep drawing");
    } else {
        app.file_status.begin(FileAction::Save, "Save drawing", "Choose where to save it in the file chooser…");
    }
    let outcome = match save_inner(&app, pick).await {
        Ok(Some(saved)) => Outcome::Done(format!("Saved “{}”", saved.file_name), saved.summary),
        Ok(None) => Outcome::Cancelled("Save cancelled".into(), "Nothing was written.".into()),
        Err(msg) => {
            log::error(format!("The drawing was not saved: {msg}"));
            Outcome::Failed(
                "The drawing was not saved".into(),
                format!("{} Your drawing is still here, and no existing file was changed.", sentence(&msg)),
            )
        }
    };
    app.file_status.finish(outcome);
    app.busy.set(false);
}

/// Ctrl+S with the pen still down is not refused (the shortcut would be lost): the save waits
/// for the stroke to end and then saves the drawing with that stroke in it. False if the pen
/// stayed down for a minute.
pub(super) async fn wait_for_pen_up(app: &Rc<App>) -> bool {
    let waited = Instant::now();
    while app.canvas.is_stroking() {
        if waited.elapsed() > Duration::from_secs(60) {
            return false;
        }
        glib::timeout_future(Duration::from_millis(16)).await;
    }
    true
}

/// What the card says after a save or an open worked.
pub(super) struct Finished {
    pub(super) file_name: String,
    pub(super) summary: String,
}

/// "3 layers · 4096 × 4096 px · 12.4 MB".
pub(super) fn file_summary(layers: usize, (w, h): (i64, i64), bytes: u64) -> String {
    format!("{} · {w} × {h} px · {}", layers_text(layers), io::human_bytes(bytes))
}

/// The folder in the title bar was clicked: Ctrl+S saves this drawing's copies in the one picked.
pub(super) async fn pick_folder(app: Rc<App>) {
    if app.busy.get() {
        return app.canvas.notice("Wait until the file is done, then pick a folder"); // (a save sets the folder too)
    }
    let dialog = gtk::FileDialog::builder().title("Folder for your drawings").modal(true).build();
    dialog.set_initial_folder(app.last_dir.borrow().as_ref());
    let picked = dialog.select_folder_future(Some(&app.window)).await;
    app.canvas.grab_focus();
    let dir = match picked {
        Ok(picked) => picked.path(),
        Err(e) if dismissed(&e) => return,
        Err(e) => {
            log::warn(format!("the folder chooser failed, so the folder for saves stays as it was: {e}"));
            return app.canvas.notice("The folder chooser could not be opened");
        }
    };
    let Some(dir) = dir else { return app.canvas.notice("Please pick a folder on a local disk") };
    if !folder_writable(&dir) {
        return app.canvas.notice("This folder cannot be written to: pick another");
    }
    inku_diag::actions::did("pick the folder for saves");
    settings::set_last_save_folder(Some(&dir));
    *app.last_dir.borrow_mut() = Some(gio::File::for_path(&dir));
    *app.save_folder.borrow_mut() = Some(dir);
    app.show_folder();
}

/// Save the drawing: as a new file (never over an old one) in the folder it was saved to or
/// opened from this session, or (`pick`, or no such folder yet) where the file chooser says. `Ok(None)`: the
/// user cancelled.
pub(super) async fn save_inner(app: &Rc<App>, pick: bool) -> Result<Option<Finished>, String> {
    if !pick {
        app.check_save_folder();
    }
    let folder = if pick { None } else { app.quick_save_folder() };
    let quick = folder.is_some();
    let path = match folder {
        Some(dir) => fresh_path(&dir, &default_name(&app.name.borrow())),
        None => match pick_save_path(app).await? {
            Some(path) => path,
            None => return Ok(None),
        },
    };
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let written = write_copy(app, &path).await;
    let Written { state_id, document_id, spent_at_export, layers, size: (w, h), bytes } = match written {
        Ok(written) => written,
        Err(msg) if quick => {
            // The next Ctrl+S asks where to save again.
            *app.save_folder.borrow_mut() = None;
            let gone = path.parent().is_some_and(|d| !folder_writable(d));
            let why = if gone { " The folder is gone or read-only now (a drive unplugged?)." } else { "" };
            return Err(format!("{}{why} Ctrl+S asks where to save next time", sentence(&msg)));
        }
        Err(msg) => return Err(msg),
    };

    if app.canvas.mark_saved(document_id, state_id) {
        app.spent_secs.set(app.spent_secs.get().saturating_sub(spent_at_export));
        if !quick {
            // The drawing now carries the name of its file, and Ctrl+S saves its next copies
            // in the same folder.
            *app.name.borrow_mut() = DrawingName::from_file_name(&file_name);
            app.remember_dir(&gio::File::for_path(&path));
            *app.save_folder.borrow_mut() = path.parent().map(Path::to_path_buf);
        }
    }
    app.update_title();
    let summary = format!("{} · verified", file_summary(layers, (w as i64, h as i64), bytes));
    Ok(Some(Finished { file_name, summary }))
}

/// A copy written by `write_copy`: what it holds, and the drawing's state it was taken at.
pub(super) struct Written {
    pub(super) state_id: u64,
    pub(super) document_id: u64,
    /// The unsaved-time clock at the snapshot (time spent while writing stays unsaved work).
    pub(super) spent_at_export: u64,
    pub(super) layers: usize,
    pub(super) size: (u32, u32),
    pub(super) bytes: u64,
}

/// Write the drawing as it is now to `path`, the file status showing the progress. Only the
/// snapshot (shared tile references) is taken on the GTK thread; compositing, encoding and
/// verifying happen on a low-priority worker, so the pen keeps the CPU.
pub(super) async fn write_copy(app: &Rc<App>, path: &Path) -> Result<Written, String> {
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let canvas::Export { image, state_id, document_id } = app.canvas.export();
    let spent_at_export = app.spent_secs.get();
    let size = image.dimensions();
    let layers = image.layer_count();
    let save_ticket = io::begin_save(path);
    let progress = Arc::new(io::Progress::default());
    app.file_status.working(&format!("Saving “{file_name}”"), progress.clone());
    let bytes = gio::spawn_blocking(move || compute::background(|| io::save_jxl_shared_with_ticket(save_ticket, image, &progress)))
        .await
        .map_err(|_| "The save worker crashed; nothing was written".to_string())
        .and_then(|r| r)?;
    Ok(Written { state_id, document_id, spent_at_export, layers, size, bytes })
}

/// `dir/name`, or, if a file of that name is already there, `dir/<stem>_2.jxl` and so on:
/// a save without the file chooser never replaces a file.
pub(super) fn fresh_path(dir: &Path, name: &str) -> PathBuf {
    let first = dir.join(name);
    if !first.exists() {
        return first;
    }
    let stem = name.strip_suffix(".jxl").unwrap_or(name);
    (2..).map(|n| dir.join(format!("{stem}_{n}.jxl"))).find(|p| !p.exists()).expect("a free name")
}

/// The file chooser for a save, on a fresh name in the last folder used. Always ends in `.jxl`.
/// Replacing a file is always confirmed in a modal: the chooser's own, or ours when `.jxl` had
/// to be added (the chooser asked about another name). `Ok(None)`: cancelled.
pub(super) async fn pick_save_path(app: &Rc<App>) -> Result<Option<PathBuf>, String> {
    let suggested = default_name(&app.name.borrow());
    let file = match app.dialog("Save drawing", Some(&suggested)).save_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    let mut path = file.path().ok_or("Please choose a folder on a local disk")?;

    // Always end up with a .jxl file; if we had to add the extension, the file chooser's own
    // "replace existing file?" question was about a different name, so ask again.
    if path.extension().is_none_or(|e| !e.eq_ignore_ascii_case("jxl")) {
        let mut s = path.into_os_string();
        s.push(".jxl");
        path = PathBuf::from(s);
        if path.exists() {
            let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            app.file_status.waiting(&format!("“{name}” already exists — waiting for your answer…"));
            let title = format!("Replace “{name}”?");
            let q = Ask {
                danger: false,
                title: &title,
                detail: "A file with that name already exists; replacing overwrites it.",
                keep: "Cancel",
                go: (icon::SWAP, "Replace"),
                save: false,
                facts: false,
            };
            if app.ask(q).await != Answer::Go {
                return Ok(None);
            }
        }
    }
    Ok(Some(path))
}

pub(super) async fn open(app: Rc<App>) {
    inku_diag::actions::did("open a file");
    if app.busy.get() {
        app.file_status.blocked(FileAction::Open);
        return;
    }
    if app.canvas.is_drawing() {
        app.canvas.notice("Finish the current stroke before opening a file");
        return;
    }
    app.busy.set(true);
    app.file_status.begin(FileAction::Open, "Open drawing", "Choose a drawing or a picture in the file chooser…");
    let result = open_inner(&app).await;
    app.busy.set(false);
    let outcome = match result {
        Ok(Some((done, None))) => Outcome::Done(format!("Opened “{}”", done.file_name), done.summary),
        Ok(Some((done, Some(warning)))) => {
            Outcome::Warning(format!("Opened “{}”, with a problem", done.file_name), format!("{} {}", done.summary, sentence(&warning)))
        }
        Ok(None) => Outcome::Cancelled("Open cancelled".into(), "The drawing on the canvas is unchanged.".into()),
        Err(msg) => {
            log::error(format!("The drawing could not be opened: {msg}"));
            Outcome::Failed(
                "The drawing could not be opened".into(),
                format!("{} The drawing on the canvas is unchanged.", sentence(&msg)),
            )
        }
    };
    app.file_status.finish(outcome);
}

pub(super) async fn open_inner(app: &Rc<App>) -> Result<Option<(Finished, Option<String>)>, String> {
    let file = match app.dialog("Open drawing", None).open_future(Some(&app.window)).await {
        Ok(f) => f,
        Err(e) if dismissed(&e) => return Ok(None),
        Err(e) => return Err(e.to_string()),
    };
    open_file(app, &file).await
}

/// Put this file on the canvas in place of the drawing. `Ok(None)`: the user kept the drawing.
pub(super) async fn open_file(app: &Rc<App>, file: &gio::File) -> Result<Option<(Finished, Option<String>)>, String> {
    let path = file.path().ok_or("Please choose a file on a local disk")?;
    let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();

    let replaces = format!("Opening “{file_name}” replaces the drawing, and its unsaved changes are lost.");
    let mut discarded = None;
    if !may_replace(app, &replaces, &mut discarded, None).await? {
        return Ok(None);
    }

    // Decode off the main thread; the current drawing is untouched unless this succeeds.
    let progress = Arc::new(io::Progress::default());
    app.file_status.working(&format!("Opening “{file_name}”"), progress.clone());
    let bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    let p = path.clone();
    let worker = progress.clone();
    let loaded = gio::spawn_blocking(move || compute::background(|| inku_picture::load_drawing(&p, &worker)))
        .await
        .map_err(|_| "The open worker crashed".to_string())??;

    // Building the canvas happens here, on the GTK thread: say so, and let the card draw first.
    let layers = loaded.data.layers.len();
    let (w, h) = (loaded.data.w as i64, loaded.data.h as i64);
    progress.step(1.0, format!("Placing {} on the canvas", layers_text(layers)));
    glib::timeout_future(Duration::from_millis(40)).await;
    if !may_replace(app, &replaces, &mut discarded, None).await? {
        return Ok(None); // (drawn on while the file was read, and kept)
    }
    app.canvas.open_document(loaded.data);
    app.spent_secs.set(0); // a different drawing: the clock starts again
    app.remember_dir(file);
    // Ctrl+S saves new copies beside the opened file, if that folder can be written to (else
    // it asks once where this drawing goes).
    *app.save_folder.borrow_mut() = path.parent().filter(|d| folder_writable(d)).map(Path::to_path_buf);
    // The drawing takes the name its file carries (three words, or just the file's own name).
    let name = path.file_name().map(|n| DrawingName::from_file_name(&n.to_string_lossy()));
    *app.name.borrow_mut() = name.unwrap_or_else(DrawingName::random);
    app.update_title();
    let summary = file_summary(layers, (w, h), bytes);
    Ok(Some((Finished { file_name, summary }, loaded.warning)))
}

/// `answered`: the unsaved-changes question was already answered (in the New canvas dialog).
/// `paper`: the paper colour chosen there (None: the one set in Settings).
pub(super) async fn new_file(app: Rc<App>, size: Option<(i32, i32)>, paper: Option<(u8, u8, u8)>, answered: Option<Answer>) {
    if app.busy.get() {
        app.file_status.blocked(FileAction::New);
        return;
    }
    if app.canvas.is_drawing() {
        app.canvas.notice("Finish the current stroke before creating a new canvas");
        return;
    }
    app.busy.set(true);
    let (w, h) = size.unwrap_or_else(settings::canvas_size);
    let go = if app.canvas.is_dirty() {
        app.file_status.begin(FileAction::New, "New canvas", "The drawing has unsaved changes — waiting for your answer…");
        let replaces = format!("A blank {w} × {h} px canvas replaces the drawing, and its unsaved changes are lost.");
        may_replace(&app, &replaces, &mut None, answered).await
    } else {
        Ok(true)
    };
    let go = match go {
        Ok(go) => go,
        Err(msg) => {
            app.file_status.finish(Outcome::Failed("No new canvas".into(), format!("{msg}. The drawing is still here.")));
            app.busy.set(false);
            return;
        }
    };
    if go {
        app.canvas.new_blank(w, h, paper, true);
        app.spent_secs.set(0);
        *app.name.borrow_mut() = DrawingName::random(); // a new canvas is a new drawing
        app.update_title();
        app.file_status.begin(FileAction::New, "", "");
        let name = app.name.borrow().title().to_string();
        app.file_status.finish(Outcome::Done(format!("New canvas “{name}”"), format!("{w} × {h} px · blank, not saved yet")));
    } else {
        app.file_status.finish(Outcome::Cancelled("New canvas cancelled".into(), "The drawing on the canvas is unchanged.".into()));
    }
    app.busy.set(false);
}
