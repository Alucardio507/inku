//! The engines a stroke draws with, behind one interface (`Engine`): the ink engine
//! (`ink::Dabs`: every brush but wet paint) and the wet engine (`wet::Smudge`: the Blend tool,
//! and the pen with wet ink). The stroke turns pen samples into samples to draw (`path`) and
//! what the sensors see at them (`dynamics`); an engine turns those into pixels, on the GPU when
//! it can (CPU reference otherwise), and brings the GPU's results home.
//!
//! A new engine is one more `impl Engine` and one more arm in `start`: the stroke does not change.
//! Also here: which device strokes run on (`gpu_allowed`, and the tests' `force_gpu_for_tests`).

use std::sync::Arc;

use super::dynamics::Sample;
use super::gpu_ink::BrushOutput;
use super::ink::Dabs;
use super::program::BrushProgram;
use super::source::PickupSource;
use super::wet::Smudge;
use crate::doc::Doc;
use crate::gpu_readback::Collect;

/// What turns the drawn samples of a stroke into pixels.
pub(super) trait Engine {
    /// Draw one sample at (x, y) (canvas px) with what the sensors see there. Inside a batch
    /// (`batching`) the engine may queue the work until `end_batch`.
    fn draw(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample, batching: bool);
    /// The batch is over: draw everything queued.
    fn end_batch(&mut self, _doc: &mut Doc, _st: &BrushProgram) {}
    /// Write the GPU results that are back (`Collect::Ready`) or all of them (`Collect::All`,
    /// waiting) into the document. True if pixels were written.
    fn collect(&mut self, doc: &mut Doc, mode: Collect) -> bool;
    /// Are GPU results still on their way to the document?
    fn has_pending(&self) -> bool;
    /// Keep a GPU-side copy of the results from now on (`take_outputs`).
    fn set_capture(&mut self, on: bool);
    /// The results captured since the last call.
    fn take_outputs(&mut self) -> Vec<BrushOutput>;
    /// Is it running on the GPU (tests)?
    #[cfg(test)]
    fn on_gpu(&self) -> bool;
    /// Is it the wet engine (`BrushProgram::blend`)?
    fn is_wet(&self) -> bool;
}

/// Everything an engine is started with besides the brush and the first sample.
pub(super) struct Start<'a> {
    pub capture: bool,
    pub batching: bool,
    /// The layers around, for the wet engine's pick-up (`PickFrom`).
    pub source: &'a Option<Arc<PickupSource>>,
}

/// The engine for `st`, started by its first sample (drawn).
pub(super) fn start(doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample, how: Start) -> Box<dyn Engine> {
    if st.blend {
        Box::new(Smudge::start(doc, st, x, y, s, how.capture, how.source.clone()))
    } else {
        let mut dabs = Dabs::new(doc.width(), doc.height());
        dabs.set_capture(how.capture);
        dabs.draw(doc, st, x, y, s, how.batching);
        Box::new(dabs)
    }
}

/// A pointer jump this long is cut short rather than stamped end to end (a runaway guard).
pub(super) const MAX_STAMPS_PER_SEGMENT: usize = 4096;

thread_local! {
    /// Tests pick the engine explicitly (`Some(true)` = GPU if a device exists, `Some(false)` = CPU);
    /// otherwise tests always run the CPU reference and the app uses the GPU when it can. Covers
    /// both engines (dabs and Blend): another test starting the device must not move a test's
    /// strokes onto the GPU behind its back.
    static GPU_FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Choose the engine for this thread's strokes (tests only; `None` = the default, CPU in tests).
#[cfg(test)]
pub(crate) fn force_gpu_for_tests(gpu: Option<bool>) {
    GPU_FORCED.with(|c| c.set(gpu));
}

/// Run `f` with this thread's strokes on the CPU engines (the brush editor's preview: small,
/// synchronous, and never in the way of the canvas's GPU work), then go back to the choice before.
pub(crate) fn on_cpu<R>(f: impl FnOnce() -> R) -> R {
    let before = GPU_FORCED.with(|c| c.replace(Some(false)));
    let r = f();
    GPU_FORCED.with(|c| c.set(before));
    r
}

/// Has this thread chosen its engine (tests only)?
pub(super) fn gpu_forced() -> bool {
    GPU_FORCED.with(|c| c.get()).is_some()
}

/// May strokes use the GPU at all (a device is ready, and tests asked for it)?
pub(super) fn gpu_allowed() -> bool {
    match GPU_FORCED.with(|c| c.get()) {
        Some(forced) => forced && crate::gpu::is_ready(),
        None => !cfg!(test) && crate::gpu::is_ready(),
    }
}
