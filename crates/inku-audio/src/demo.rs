//! A made-up beat (120 a minute: kick, snare, bass with a long low note now and then, a slow tune
//! wandering between the sides, hats), so tests and benchmarks hear the same thing every time and
//! need no sound card.

use crate::analysis::RATE;
use std::f64::consts::TAU;

/// The beat's frames (left, right), without end.
pub(crate) fn beat() -> impl Iterator<Item = (f32, f32)> {
    let mut noise = 0x1234_5678u32;
    (0u64..).map(move |i| {
        let t = i as f64 / RATE as f64;
        let (beat, eighth) = (t % 0.5, (t + 0.25) % 0.5);
        let kick = (TAU * (52.0 * beat + 6.0 * (1.0 - (-beat * 30.0).exp()))).sin() * (-beat * 14.0).exp() * 0.8;
        let bass = (TAU * 98.0 * t).sin() * 0.08;
        let note = [220.0, 330.0, 440.0, 277.0][(t / 0.5) as usize % 4];
        let tune = ((TAU * note * t).sin() + 0.4 * (TAU * note * 3.0 * t).sin()) * 0.15 * (-beat * 3.0).exp();
        noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let hat = (noise as i32 as f64 / i32::MAX as f64) * (-eighth * 40.0).exp() * 0.12;
        let clap = (t + 0.5) % 1.0;
        let snare = (noise as i32 as f64 / i32::MAX as f64) * (-clap * 22.0).exp() * 0.35;
        // (From 2 s on, 1.4 s of every 4 s.)
        let long = (t + 2.0) % 4.0;
        let drone = (TAU * 42.0 * t).sin() * 0.3 * (long * 8.0).min(1.0) * ((1.4 - long) * 8.0).clamp(0.0, 1.0);
        let side = (TAU * t / 8.0).sin() * 0.7;
        let middle = kick + bass + hat + snare + drone;
        ((middle + tune * (1.0 - side)) as f32, (middle + tune * (1.0 + side)) as f32)
    })
}
