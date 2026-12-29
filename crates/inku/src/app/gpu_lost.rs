//! When the GPU is lost (the driver reset it, see `inku_gpu::device_lost`): the canvas goes on
//! without it (sampled on the CPU from the document; no selection glint), and a card asks what to do. Nothing is written
//! unless the user says so (every file operation comes from the user): Save (Ctrl+S) and Save
//! as… go through the usual save; Not now leaves the drawing as it is, and the file status keeps
//! saying a restart is needed. Strokes and effects need the GPU: the canvas refuses strokes with
//! a notice meanwhile.

use super::*;

/// Watch for the device being lost (a few times a second; nothing to do until it is).
pub(super) fn watch_gpu(app: &Rc<App>) {
    let weak = Rc::downgrade(app);
    glib::timeout_add_local(Duration::from_millis(250), move || {
        let Some(app) = weak.upgrade() else { return glib::ControlFlow::Break };
        if !inku_gpu::device_lost() {
            return glib::ControlFlow::Continue;
        }
        app.canvas.queue_draw(); // (the next frame is the CPU one)
        glib::spawn_future_local(recover(app));
        glib::ControlFlow::Break
    });
}

const RESTART: &str = "inku now draws without the GPU: you can look at the drawing and save it, but strokes and effects need a restart.";

async fn recover(app: Rc<App>) {
    log::error("GPU lost: the canvas goes on without it; asking what to do");
    // A save already running finishes first (one at a time), and a stroke ends first.
    while app.busy.get() {
        glib::timeout_future(Duration::from_millis(100)).await;
    }
    let _ = wait_for_pen_up(&app).await;
    let title = "The GPU was reset by its driver";
    if !app.canvas.is_dirty() {
        app.file_status.begin(FileAction::Save, "", "");
        app.file_status.finish(Outcome::Warning(title.into(), format!("The drawing was already saved. {RESTART}")));
        return;
    }
    let detail = format!("Your drawing is still here (the stroke being drawn then may be missing). Save it, then restart inku. {RESTART}");
    let answer = app
        .ask(Ask { danger: false, title, detail: &detail, keep: "Not now", go: (icon::SAVE, "Save as…"), save: true, facts: true })
        .await;
    log::warn(format!("GPU lost: answered {answer:?}"));
    match answer {
        Answer::Save => save(app.clone(), false).await,
        Answer::Go => save(app.clone(), true).await,
        Answer::Keep => {
            app.file_status.begin(FileAction::Save, "", "");
            app.file_status.finish(Outcome::Warning(title.into(), format!("Not saved yet: Ctrl+S saves it. {RESTART}")));
        }
    }
}
