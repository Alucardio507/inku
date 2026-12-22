//! For tests in the crates above (the `testing` feature): sound worked out without waiting for it.

pub use crate::tour::{Hit, PASSAGES, Tour, counted, judged, tour};

pub use crate::songs::{KINDS, Kind, song};
use crate::Sound;
use crate::analysis::{Analyser, HOP, RATE};

/// Seconds between two of `heard`'s results.
pub const EVERY: f64 = HOP as f64 / RATE as f64;

/// What is heard while `frames` (left, right, 48 kHz) play, one result every `EVERY` seconds.
pub fn heard(frames: impl IntoIterator<Item = (f32, f32)>) -> Vec<Sound> {
    let mut analyser = Analyser::new();
    frames.into_iter().filter_map(|f| analyser.push([f])).collect()
}

/// `seconds` of the made-up beat.
pub fn demo(seconds: f64) -> impl Iterator<Item = (f32, f32)> {
    crate::demo::beat().take((seconds * RATE as f64) as usize)
}
