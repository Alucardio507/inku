//! For tests, here and in the crates above (the `testing` feature): a GPU canvas on this machine.

use crate::GpuCanvas;

/// A GPU canvas on this machine, or None (no display / GPU / dmabuf export: the test skips).
/// GTK may only be used from one thread, so the GTK-using tests run one at a time.
pub fn test_canvas() -> Option<(GpuCanvas, std::sync::MutexGuard<'static, ()>)> {
    static GTK_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let guard = GTK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    inku_gpu::initialize_async();
    let started = std::time::Instant::now();
    while !inku_gpu::initialization_finished() && started.elapsed().as_secs() < 20 {
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    if !gtk4::is_initialized() && gtk4::init().is_err() {
        eprintln!("no display: skipping");
        return None;
    }
    match GpuCanvas::try_new() {
        Ok(canvas) => Some((canvas, guard)),
        // Skip only where the machine lacks what is needed; anything else is a real failure.
        Err(reason)
            if ["no GPU device", "no display", "cannot import", "cannot export"].iter().any(|r| reason.contains(r)) =>
        {
            eprintln!("no GPU canvas on this machine ({reason}): skipping");
            None
        }
        Err(reason) => panic!("the GPU canvas failed to start: {reason}"),
    }
}
