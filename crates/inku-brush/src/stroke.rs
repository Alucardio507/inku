//! A stroke in progress: the one object the canvas talks to (`add_pen`, `begin_batch`/`end_batch`,
//! `poll`, `finish`). The pen's samples go through the stroke's path (`path`), and what it hands
//! on, with what the sensors see there, goes to an engine (`engine`): the wet engine (`wet`) for
//! the Blend tool and wet ink, the ink engine (`ink`) for every other brush.

use std::sync::Arc;

use super::dynamics::Sample;
use super::engine::{self, Engine};
use super::path::{Path, PenSample};
use super::source::PickupSource;
use crate::{program::BrushProgram, readback::Collect};
use inku_doc::Doc;

pub struct Stroke {
    style: BrushProgram,
    /// The engines the stroke has drawn with (started by their first sample): one, unless the
    /// brush changed between ink and wet paint while it was down. Each keeps its own state, so
    /// changing back carries on where it was.
    engines: Vec<Box<dyn Engine>>,
    /// Inside `begin_batch`..`end_batch` GPU dabs are queued instead of stamped one by one.
    batching: bool,
    /// See `set_gpu_capture`.
    gpu_capture: bool,
    /// See `set_pickup_source`.
    source: Option<Arc<PickupSource>>,
    /// The last sample drawn, so a size change can be stamped at once.
    sample: Option<PenSample>,
    /// Distance travelled along the stroke so far (canvas px), for the dynamics' distance sensor.
    distance: f64,
    /// When the stroke began (the first sample's time, ms) and the smoothed pen speed (px/s).
    t0: Option<f64>,
    speed: f64,
    /// The pen's samples become the samples drawn here (stabiliser, curves).
    path: Path,
    /// Scratch for what `path` hands on (reused).
    drawn: Vec<PenSample>,
    /// Where the GPU results go instead of the document (`write_elsewhere`).
    elsewhere: Option<Elsewhere>,
}

/// Takes a stroke's GPU results, in order, to write them into a sink elsewhere (another
/// thread's `inku_doc::TileWrites`): see `Stroke::write_elsewhere`.
pub type Elsewhere = Box<dyn FnMut(crate::readback::Detached)>;

impl Stroke {
    /// `style` is the tool's style when the stroke begins; the dock/scroll wheel may update it
    /// while the pointer is down.
    pub fn new(style: BrushProgram) -> Self {
        Self {
            style,
            engines: Vec::new(),
            batching: false,
            gpu_capture: false,
            source: None,
            sample: None,
            distance: 0.0,
            t0: None,
            speed: 0.0,
            path: Path::new(style.path),
            drawn: Vec::new(),
            elsewhere: None,
        }
    }

    /// Start collecting the samples of one pointer event. The dabs they produce are evaluated
    /// together (one GPU submit, read back asynchronously) when `end_batch` is called, instead
    /// of paying a GPU round trip per coalesced sample.
    pub fn begin_batch(&mut self) {
        self.batching = true;
    }

    /// Stamp everything queued since `begin_batch`. Cheap when nothing is queued.
    pub fn end_batch(&mut self, doc: &mut Doc) {
        self.batching = false;
        let st = self.style;
        for e in &mut self.engines {
            e.end_batch(doc, &st);
        }
        self.ship();
    }

    /// Bring home the GPU brush results that have finished since the last call, without waiting
    /// for the device. Returns true if pixels were written (the canvas needs a redraw).
    ///
    /// GPU strokes read their painted pixels back asynchronously, so a pointer event returns as
    /// soon as its work is queued. Call this about once per frame while a stroke is down, so the
    /// last dabs before a pause show up without needing another pointer event.
    pub fn poll(&mut self, doc: &mut Doc) -> bool {
        let mut wrote = false;
        for e in &mut self.engines {
            wrote |= e.collect(doc, Collect::Ready);
        }
        wrote | self.ship()
    }

    /// From now on (before the first sample, so the document is never written meanwhile), the
    /// GPU results go to `to`, in order, instead of into the document: the canvas writes them
    /// into the layer's tiles on another thread while the stroke is drawn, and the stroke ends
    /// with `end_elsewhere`. The engines still read the document where the stroke first touches
    /// it, which must therefore stay as it was before the stroke.
    pub fn write_elsewhere(&mut self, to: Elsewhere) {
        debug_assert!(self.engines.is_empty(), "write_elsewhere after the first sample");
        for e in &mut self.engines {
            e.hold(true);
        }
        self.elsewhere = Some(to);
    }

    /// The results go into the document again from now on (what was kept goes elsewhere
    /// first).
    pub fn stop_elsewhere(&mut self) {
        self.ship();
        for e in &mut self.engines {
            e.hold(false);
        }
        self.elsewhere = None;
    }

    /// Whether the results go elsewhere (`write_elsewhere`).
    pub fn writes_elsewhere(&self) -> bool {
        self.elsewhere.is_some()
    }

    /// Hand what the engines kept to `elsewhere`, in order. True if anything went.
    fn ship(&mut self) -> bool {
        let Some(to) = self.elsewhere.as_mut() else { return false };
        let mut shipped = false;
        for e in &mut self.engines {
            if let Some(job) = e.take_held() {
                to(job);
                shipped = true;
            }
        }
        shipped
    }

    /// `detach` for a stroke that writes elsewhere: the path's last pieces are drawn and
    /// everything still on its way goes to `elsewhere` as well (waited for there). The document
    /// is not written. `elsewhere` is let go of: nothing more goes there.
    pub fn end_elsewhere(&mut self, doc: &mut Doc) {
        self.end_path(doc);
        let Some(mut to) = self.elsewhere.take() else { return };
        for e in &mut self.engines {
            if let Some(job) = e.take_held() {
                to(job);
            }
            match e.detach() {
                Some(part) => to(part),
                None => {
                    // (The device failed: what came back is kept and goes too.)
                    e.collect(doc, Collect::All);
                    if let Some(job) = e.take_held() {
                        to(job);
                    }
                }
            }
            e.hold(false);
        }
    }

    /// What the wet engine picks paint up from besides the layer it paints on: the layers around
    /// it (see `PickFrom`; the canvas makes it when the brush asks for it, before the first
    /// sample).
    pub fn set_pickup_source(&mut self, source: Option<Arc<PickupSource>>) {
        self.source = source;
    }

    /// Ask the GPU brush (now and for the rest of the stroke) to keep a GPU-side copy of its
    /// results for `take_gpu_outputs` (see `crate::gpu_ink::BrushOutput`).
    pub fn set_gpu_capture(&mut self, on: bool) {
        self.gpu_capture = on;
        for e in &mut self.engines {
            e.set_capture(on);
        }
    }

    /// The GPU brush results captured since the last call (empty unless `set_gpu_capture`).
    pub fn take_gpu_outputs(&mut self) -> Vec<crate::gpu_ink::BrushOutput> {
        self.engines.iter_mut().flat_map(|e| e.take_outputs()).collect()
    }

    /// Whether GPU results are still on their way to the document.
    pub fn has_pending(&self) -> bool {
        self.engines.iter().any(|e| e.has_pending())
    }

    /// Wait for every GPU result still on its way and write it into the document. Must be called
    /// when the stroke ends, before the document commits it to history; a stroke that is dropped
    /// without it loses the pixels of its last few submits.
    pub fn finish(&mut self, doc: &mut Doc) {
        self.end_path(doc);
        for e in &mut self.engines {
            e.collect(doc, Collect::All);
        }
    }

    /// `finish` elsewhere: the path's last pieces are drawn, and what is still on its way from
    /// the GPU is taken out of the engines, to be waited for and written into a sink on another
    /// thread (`inku_doc::TileWrites`) instead of here. None if an engine could not (the device
    /// failed): everything was written here then, as `finish` does.
    pub fn detach(&mut self, doc: &mut Doc) -> Option<crate::readback::Detached> {
        self.end_path(doc);
        let mut parts: Vec<crate::readback::Detached> = Vec::with_capacity(self.engines.len());
        let mut here = false;
        for e in &mut self.engines {
            match e.detach() {
                Some(part) if !here => parts.push(part),
                Some(part) => part(doc),
                None => {
                    // (In order: what earlier engines handed over goes in first, as `finish`
                    // would write it, and the rest of the stroke here too.)
                    for part in parts.drain(..) {
                        part(doc);
                    }
                    e.collect(doc, Collect::All);
                    here = true;
                }
            }
        }
        if here {
            return None;
        }
        Some(Box::new(move |sink: &mut dyn inku_doc::PixelSink| {
            for part in parts {
                part(sink);
            }
        }))
    }

    /// The pen has lifted: draw what the path still owes (the stabiliser catching up, the last
    /// curve piece). `finish` does it too; calling it first lets the caller take the GPU results
    /// of those last pieces like any others. Calling it again draws nothing.
    pub fn end_path(&mut self, doc: &mut Doc) {
        let mut drawn = std::mem::take(&mut self.drawn);
        drawn.clear();
        self.path.end(&mut drawn);
        if !drawn.is_empty() {
            let batching = self.batching;
            self.batching = true;
            for s in &drawn {
                self.draw(doc, s);
            }
            self.end_batch(doc);
            self.batching = batching;
        }
        self.drawn = drawn;
        self.ship();
    }

    /// Draw at a sample with the engine for the brush, starting it if it has none yet.
    fn draw_with_engine(&mut self, doc: &mut Doc, st: &BrushProgram, x: f64, y: f64, s: &Sample) {
        match self.engines.iter_mut().find(|e| e.is_wet() == st.blend) {
            Some(e) => e.draw(doc, st, x, y, s, self.batching),
            None => {
                let how = engine::Start { capture: self.gpu_capture, batching: self.batching, source: &self.source, hold: self.elsewhere.is_some() };
                let e = engine::start(doc, st, x, y, s, how);
                self.engines.push(e);
            }
        }
    }

    /// Is the ink engine on the GPU (tests)?
    #[cfg(test)]
    pub fn on_gpu(&self) -> bool {
        self.engines.iter().any(|e| !e.is_wet() && e.on_gpu())
    }

    pub fn style(&self) -> BrushProgram {
        self.style
    }

    /// Update the active stroke's style. The existing last dab/square is retained so the
    /// transition is swept continuously; call `restamp` to show a new size without waiting for
    /// the pointer to move.
    pub fn set_style(&mut self, style: BrushProgram) {
        self.style = style;
    }

    /// The brush diameter at the last sample (what the cursor shows while drawing).
    pub fn width_now(&self) -> Option<f64> {
        let s = self.sample?;
        Some(self.style.width(&self.sensed(&s)))
    }

    /// Feed the last sample drawn again (after `set_style`), so a bigger brush is stamped where
    /// the pointer is right away instead of on the next movement.
    pub fn restamp(&mut self, doc: &mut Doc) {
        if let Some(s) = self.sample {
            self.draw(doc, &s);
        }
        self.ship();
    }

    /// Add one sample with only a position (canvas space) and a raw pressure 0..1, and (outside
    /// a batch) wait for its GPU results, so a test reads the pixels it just drew.
    #[cfg(test)]
    pub fn add(&mut self, doc: &mut Doc, x: f64, y: f64, pressure: f64) {
        self.add_pen(doc, PenSample::at(x, y, pressure));
        if !self.batching {
            for e in &mut self.engines {
                e.collect(doc, Collect::All);
            }
        }
    }

    /// Add one pen sample: it goes through the path (stabiliser, curves), and what that hands on
    /// is drawn.
    pub fn add_pen(&mut self, doc: &mut Doc, pen: PenSample) {
        let mut drawn = std::mem::take(&mut self.drawn);
        drawn.clear();
        self.path.push(pen, &mut drawn);
        for s in &drawn {
            self.draw(doc, s);
        }
        self.drawn = drawn;
        self.ship();
    }

    /// What the sensors see at a drawn sample (with the stroke's distance, time and speed).
    fn sensed(&self, s: &PenSample) -> Sample {
        let time = match (self.t0, s.time) {
            (Some(t0), Some(t)) => (t - t0).max(0.0),
            _ => 0.0,
        };
        Sample { pressure: s.pressure, distance: self.distance, tilt: s.tilt, twist: s.twist, time, speed: self.speed }
    }

    /// Draw one sample of the path.
    fn draw(&mut self, doc: &mut Doc, s: &PenSample) {
        if self.t0.is_none() {
            self.t0 = s.time;
        }
        if let Some(prev) = self.sample {
            let step = (s.x - prev.x).hypot(s.y - prev.y);
            self.distance += step;
            if let (Some(a), Some(b)) = (prev.time, s.time) {
                let dt = b - a;
                if dt > 0.0 {
                    // Smoothed over roughly 30 ms, so the sample rate does not show.
                    let k = (dt / 30.0).min(1.0);
                    self.speed += (step / dt * 1000.0 - self.speed) * k;
                }
            }
        }
        self.sample = Some(*s);
        let (x, y) = (s.x, s.y);
        let sample = self.sensed(s);
        let st = self.style;
        self.draw_with_engine(doc, &st, x, y, &sample);
    }
}
