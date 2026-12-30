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

pub static BACKDROP_LENS: Flag = Flag::new("INKU_BACKDROP_LENS", "Lens over the music background", "no trails, glow or depth of field there");
pub static BACKDROP_FLUID: Flag = Flag::new("INKU_BACKDROP_FLUID", "Fluid of the music background", "only a dark ground is left there, with lines and rings");

pub static GIVE_BACK: Flag = Flag::new("INKU_GIVE_BACK", "Freed memory handed back in a pause", "it stays with inku until the machine runs short");

pub static ALL: [&Flag; 3] = [&BACKDROP_FLUID, &BACKDROP_LENS, &GIVE_BACK];

/// `all on`, or those that are off.
pub fn summary() -> String {
    let off: Vec<_> = ALL.iter().filter(|f| !f.on()).map(|f| format!("{} ({}) OFF", f.variable, f.title)).collect();
    if off.is_empty() { "all on".into() } else { off.join(", ") }
}
