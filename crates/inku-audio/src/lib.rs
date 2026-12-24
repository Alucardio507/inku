//! What the computer is playing, as numbers a picture can follow. `Listener` listens to an audio
//! output on a thread of its own; `Listener::sound` says what it hears now and never waits. Only
//! outputs are ever listened to, never a microphone, and no sound is kept,
//! written or logged (numbers about it are, in the diagnostic log).
//! `Take`: what is heard of made-up songs, or was heard a moment ago, to be played to a picture again.

mod analysis;
mod capture;
mod demo;
mod fft;
mod memory;
mod mood;
mod outputs;
mod pitches;
mod scope;
mod space;
mod songs;
mod take;
mod tempo;
#[cfg(any(test, feature = "testing"))]
pub mod testing;
mod tour;

pub use capture::Listener;
pub use outputs::{Output, outputs};
pub use take::{Counts, MADE, Take, set_bands};

/// `now` on its way to `goal`: most of it within `tau` seconds, however long a step `dt` is.
pub fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

/// 0 below `from`, 1 above `to`, straight between.
pub(crate) fn ramp(from: f32, to: f32, x: f32) -> f32 {
    ((x - from) / (to - from)).clamp(0.0, 1.0)
}

/// The pitch ranges the sound is split into, lowest first.
pub const BANDS: usize = 16;
/// The same in finer steps: every range in so many parts.
pub const FINE_PER_BAND: usize = 3;
pub const FINE: usize = BANDS * FINE_PER_BAND;
/// The slow part of the sound (`Sound::groove`): samples a look, a second, and kept.
pub const GROOVE_A_LOOK: usize = 8;
pub const GROOVE_HZ: f32 = 750.0;
pub const GROOVE_KEPT: usize = 64;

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
    /// The same in finer steps.
    pub fine: [[f32; FINE_PER_BAND]; BANDS],
    /// Beats (sudden low sounds: a kick) since the listener started: a new one when it grows.
    pub beats: u32,
    /// Snaps (sudden bright sounds: a snare, a clap), counted the same way.
    pub snaps: u32,
    /// How hard the last beat and the last snap were, 0..1 next to the hardest lately.
    pub beat_force: f32,
    pub snap_force: f32,
    /// Ticks (hi-hats, shakers), counted the same way.
    pub ticks: u32,
    /// Notes struck (plucked, sung or played), counted the same way, and where the last one
    /// was: 0 = the lowest pitch range .. 1 = the highest.
    pub notes: u32,
    pub note: f32,
    /// The melody: the clearest note now, 0 = 130 Hz .. 1 = 2 kHz by octaves, and how much it
    /// stands out, 0..1.
    pub pitch: f32,
    pub clear: f32,
    /// For how long the melody has stayed on this note (s), and the bass has sounded without a break.
    pub held: f32,
    pub bass_held: f32,
    /// The part of the song playing: a number that is the same again when that part comes back.
    pub part: u32,
    /// How intense that part is next to the most intense one heard, 0..1; how many times the part
    /// changed, and whether the one playing was heard before.
    pub lift: f32,
    pub changes: u32,
    pub known: bool,
    /// How unusual what is heard is in each pitch range, 0..1, next to the last half minute.
    pub rare: [f32; BANDS],
    /// The time from beat to beat (s), and how sure that is, 0..1.
    pub period: f32,
    pub steady: f32,
    /// 0 = pure notes .. 1 = noise (cymbals, distortion, breath, wind).
    pub rough: f32,
    /// 0 = dark (all of it low) .. 1 = bright.
    pub bright: f32,
    /// The bass is gone and something is coming: 0..1, growing over seconds.
    pub tension: f32,
    /// Drops (the bass back with a beat after such a wait), counted like the beats.
    pub drops: u32,
    /// How loud this passage is next to the loudest of the last half minute, 0..1: a verse is
    /// low, a chorus high.
    pub level: f32,
    /// Where the notes sounding now sit on the circle of fifths, as a point in the unit circle:
    /// notes that go together point the same way, so a change of chord turns it. Near the middle:
    /// no clear notes.
    pub tone: [f32; 2],
    /// How much of each of the twelve notes sounds, 0..1, in the order of the circle of fifths
    /// (neighbours go together), and how often the chord has changed.
    pub notes_now: [f32; 12],
    pub chords: u32,
    /// -1 = minor .. 1 = major, over some seconds; near 0: neither, or no clear notes.
    pub mode: f32,
    /// The scale the song is in, as the place of its major key's root in `notes_now` (A minor has
    /// C major's notes, so its place too: a major and its minor are never mistaken for two songs),
    /// and how sure that is, 0..1. It takes some seconds to know, and then a lot to change.
    pub scale: u8,
    pub scale_sure: f32,
    /// 0 = the notes go together .. 1 = they rub.
    pub rub: f32,
    /// How much the melody's note swings, 0..1.
    pub vibrato: f32,
    /// 0 = long tones .. 1 = all hits.
    pub punch: f32,
    /// 0 = the same on both sides .. 1 = nothing in common.
    pub wide: f32,
    /// -1 = dying away .. 1 = swelling, over a phrase.
    pub swell: f32,
    /// How loud it really is, 0 = barely there .. 1 = as loud as it gets (the rest of these are
    /// next to what the music has been lately).
    pub volume: f32,
    /// A sudden jump in loudness, 0..1, gone again in a fifth of a second.
    pub spike: f32,
    /// Hits of any kind a second, and how insane it all is, 0..1: loud, dense and harsh at once.
    pub rush: f32,
    pub frenzy: f32,
    /// 0 = warm and round .. 1 = harsh over seconds: distortion, screams and crashes, a hard bright
    /// upper middle that never rests. Says nothing about loudness or hits.
    pub harsh: f32,
    /// A gap in the music: it holds its breath.
    pub breath: bool,
    /// The same as `balance` for each pitch range (0 for the lowest: they have no side to speak of).
    pub pan: [f32; BANDS],
    /// -1 = all of it on the left .. 1 = all of it on the right.
    pub balance: f32,
    /// How little the two sides have in common in each pitch range, 0 = the same .. 1 = nothing
    /// (0 for the lowest).
    pub apart: [f32; BANDS],
    /// How long sounds ring on: 0 = a dry room .. 1 = a cathedral.
    pub tail: f32,
    /// How strongly sounds come back as an echo, 0..1, and how long after (s; the last one's while there is none).
    pub echo: f32,
    pub echo_after: f32,
    /// 0 = far away (soft, wide, wet) .. 1 = right here (loud, dry, in the middle).
    pub near: f32,
    /// -1 = it all gets darker .. 1 = brighter (a filter opening, a riser), over half a second or so.
    pub sweep: f32,
    /// How many times the sound was looked at so far (about 94 a second; some may be missed).
    pub looks: u32,
    /// The sound's own shape now, as an oscilloscope shows it: 21 ms of the left and of the right
    /// side, -1..1 of the loudest lately, standing as still as the sound lets it.
    pub wave: [[[f32; 32]; 8]; 2],
    /// Its slow part alone (up to about 100 Hz), without a gap: the last `GROOVE_KEPT` samples,
    /// oldest first, of which `GROOVE_A_LOOK` are new with every look.
    pub groove: [[f32; GROOVE_A_LOOK]; GROOVE_KEPT / GROOVE_A_LOOK],
}
