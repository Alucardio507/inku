//! What the computer is playing, as numbers a picture can follow. `Listener` listens to an audio
//! output on a thread of its own; `Listener::sound` says what it hears now and never waits. Only
//! outputs are ever listened to, never a microphone, and no sound is kept, written or logged.

mod analysis;
mod capture;
mod demo;
mod fft;
mod outputs;

#[cfg(feature = "testing")]
pub mod testing;

pub use capture::Listener;
pub use outputs::{Output, outputs};

/// The pitch ranges the sound is split into, lowest first.
pub const BANDS: usize = 16;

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
    /// Beats (sudden low sounds: a kick) since the listener started: a new one when it grows.
    pub beats: u32,
    /// Snaps (sudden bright sounds: a snare, a clap), counted the same way.
    pub snaps: u32,
    /// How loud this passage is next to the loudest of the last half minute, 0..1: a verse is
    /// low, a chorus high.
    pub level: f32,
    /// Where the notes sounding now sit on the circle of fifths, as a point in the unit circle:
    /// notes that go together point the same way, so a change of chord turns it. Near the middle:
    /// no clear notes.
    pub tone: [f32; 2],
    /// -1 = all of it on the left .. 1 = all of it on the right.
    pub balance: f32,
}
