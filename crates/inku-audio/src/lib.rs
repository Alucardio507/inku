//! What the computer is playing, as numbers a picture can follow. `Listener` listens to an audio
//! output on a thread of its own; `Listener::sound` says what it hears now and never waits. Only
//! outputs are ever listened to, never a microphone, and no sound is kept, written or logged.

mod analysis;
mod capture;
mod demo;
mod fft;
mod outputs;

pub use capture::Listener;
pub use outputs::{Output, outputs};

/// The pitch ranges the sound is split into, lowest first.
pub const BANDS: usize = 8;

/// What to listen to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    /// The output the desktop plays on, followed when it changes.
    Auto,
    /// One output, by its PipeWire name (`Output::name`). While it is gone: as `Auto`.
    Output(String),
    /// A made-up beat, for tests and benchmarks: nothing is listened to.
    Demo,
}

/// What is heard at one moment. The default is silence.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sound {
    /// Loudness per pitch range, 0..1 of how loud that range has been lately, so quiet music
    /// moves as much as loud music.
    pub bands: [f32; BANDS],
    /// Beats (sudden low sounds) since the listener started: a new one when it grows.
    pub beats: u32,
    /// -1 = all of it on the left .. 1 = all of it on the right.
    pub balance: f32,
}
