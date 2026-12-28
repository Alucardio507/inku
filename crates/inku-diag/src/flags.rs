//! Parts of the engine that can be switched off to find out which one is broken (Settings >
//! "Debug switches", or an environment variable at launch, `0` = off). If the trouble goes away with a
//! part off, it is in that part. Never kept: the next launch has them all as they should be.
//! (Here are those that work at any moment; the ones read only at launch are named in AGENTS.md.)

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Not asked yet: the environment decides.
const UNREAD: u8 = 2;

pub struct Flag {
    pub variable: &'static str,
    pub title: &'static str,
    /// What happens instead while it is off.
    pub off: &'static str,
    state: AtomicU8,
}

impl Flag {
    const fn new(variable: &'static str, title: &'static str, off: &'static str) -> Flag {
        Flag { variable, title, off, state: AtomicU8::new(UNREAD) }
    }

    pub fn on(&self) -> bool {
        match self.state.load(Relaxed) {
            UNREAD => {
                let on = !matches!(std::env::var(self.variable).as_deref().map(str::trim), Ok("0" | "off" | "false"));
                self.state.store(on as u8, Relaxed);
                on
            }
            state => state == 1,
        }
    }

    pub fn set(&self, on: bool) {
        self.state.store(on as u8, Relaxed);
        crate::actions::did(format!("debug switch: {} {}", self.title, if on { "on" } else { "off" }));
        crate::log::fact("debug_switches", summary());
    }
}

pub static GPU_STROKES: Flag = Flag::new("INKU_GPU_STROKES", "Strokes straight to the screen", "a stroke shows only once it is back from the GPU");
pub static GPU_EFFECTS: Flag = Flag::new("INKU_GPU_EFFECTS", "Effect previews on the GPU", "previews are worked out from the document's own pixels");
pub static ASYNC_WRITES: Flag = Flag::new("INKU_ASYNC_WRITES", "Strokes stored in the background", "a stroke goes into the drawing on the UI thread, as it is drawn");
pub static ASYNC_READBACK: Flag = Flag::new("INKU_ASYNC_READBACK", "Brush without waiting", "every movement of the pen waits for the GPU's result");
pub static FULL_RESIDENCY: Flag = Flag::new("INKU_FULL_RESIDENCY", "Whole drawing on the GPU", "only the tiles in view are kept there");
pub static BACKDROP_LENS: Flag = Flag::new("INKU_BACKDROP_LENS", "Lens over the music background", "no trails, glow or depth of field there");
pub static BACKDROP_FLUID: Flag = Flag::new("INKU_BACKDROP_FLUID", "Fluid of the music background", "only a dark ground is left there, with lines and rings");

pub static ALL: [&Flag; 7] = [&BACKDROP_FLUID, &BACKDROP_LENS, &GPU_STROKES, &GPU_EFFECTS, &ASYNC_WRITES, &ASYNC_READBACK, &FULL_RESIDENCY];

/// `all on`, or those that are off.
pub fn summary() -> String {
    let off: Vec<_> = ALL.iter().filter(|f| !f.on()).map(|f| format!("{} ({}) OFF", f.variable, f.title)).collect();
    if off.is_empty() { "all on".into() } else { off.join(", ") }
}
