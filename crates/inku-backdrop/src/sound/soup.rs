//! What the fluid (fluid.wgsl) is told of the music: whether there is any, how far all of it has streamed out of the canvas, and its
//! mood: how sharp, how liquid and how hazy it is. That goes by the song, slowly, and never quite rests.

use super::super::tune::K;
use inku_audio::{Sound, ease};
use std::f32::consts::TAU;

#[derive(Clone, Default)]
pub(super) struct Soup {
    there: f32,
    dt: f32,
    /// In turns of `outwards` (fluid.wgsl).
    flow: f32,
    /// The beat, rounded: what is large goes by it.
    swell: f32,
    /// The glass's own clock (radians) and how far it has streamed (turns): neither the song nor `Speed` hurries it.
    glass: [f64; 2],
    /// How sharp, how liquid, how hazy it is, 0..1 each, and where each is in its own slow wandering (radians).
    mood: [f32; 3],
    wanders: [f32; 3],
}

impl Soup {
    /// `full`: how loud and full it is, 0..1; `fire`, `push`, `speed`: how energetic it is, the kick, how fast the song goes.
    pub(super) fn advance(&mut self, dt: f32, full: f32, fire: f32, push: f32, speed: f32) {
        self.dt = dt;
        let there = super::smoothstep(0.0, 0.12, full);
        let tau = if there > self.there { 1.5 } else { 0.9 };
        ease(&mut self.there, there, dt, tau);
        self.flow = (self.flow + dt * K::FluidFlow.get() * speed * (0.030 + 0.045 * fire + 0.02 * self.swell)).fract();
        // (However hard a kick is, it only ever moves so much; and calm music hardly pulses at all.)
        let goal = push / (0.6 + push) * (0.15 + 0.85 * super::smoothstep(0.35, 0.85, fire));
        let pace = (dt * K::GlassPace.get()) as f64;
        self.glass = [self.glass[0] + 0.16 * pace, (self.glass[1] + 0.010 * pace).fract()];
        let tau = if goal > self.swell { 0.10 } else { 0.50 };
        ease(&mut self.swell, goal, dt, tau);
    }

    /// `hard`: how hard the song's hits are; `lasting`: how long its notes last.
    pub(super) fn feel(&mut self, dt: f32, sound: &Sound, hard: f32, calm: f32, fire: f32, lasting: f32) {
        let goal = [0.15 + 0.55 * hard + 0.30 * fire - 0.25 * calm, 0.45 + 0.30 * lasting + 0.20 * sound.clear - 0.10 * fire, 0.10 + 0.50 * calm + 0.25 * lasting - 0.25 * fire];
        for (i, goal) in goal.into_iter().enumerate() {
            // (No two of them in step: every so often it is another mix.)
            self.wanders[i] = (self.wanders[i] + dt * [0.21, 0.13, 0.17][i]) % TAU;
            let goal = goal + 0.20 * K::FluidWanders.get() * (self.wanders[i] + 2.0 * i as f32).sin();
            ease(&mut self.mood[i], goal.clamp(0.0, 1.0), dt, 3.0);
        }
    }

    /// For `Heard::layers`.
    pub(super) fn layers(&self, breath: f32) -> [f32; 4] {
        let by = [K::FluidSharp, K::FluidLiquid, K::FluidHaze].map(K::get);
        let [sharp, liquid, haze] = std::array::from_fn(|i| self.mood[i] * by[i]);
        [sharp.min(1.0), liquid.min(1.0), haze.min(1.0), breath]
    }

    pub(super) fn live(&self) -> bool {
        self.there > super::STILL
    }

    /// For `Heard::panes`.
    pub(super) fn panes(&self) -> [f32; 4] {
        [self.glass[0] as f32, self.glass[1] as f32, 0.0, 0.0]
    }

    pub(super) fn swell(&self) -> f32 {
        self.swell
    }

    /// For `Heard::fluid`.
    pub(super) fn drawn(&self, share: f32) -> [f32; 4] {
        [self.there * share, self.dt, self.flow, self.swell]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_song_hurries_the_glass() {
        let after = |fire: f32, push: f32, speed: f32| {
            let mut soup = Soup::default();
            (0..600).for_each(|_| soup.advance(1.0 / 60.0, 1.0, fire, push, speed));
            soup.panes()
        };
        let wild = after(1.0, 3.0, 6.0);
        assert_eq!(wild, after(0.0, 0.0, 0.5));
        // (It streams a turn in more than a minute.)
        assert!(wild[1] > 0.0 && wild[1] < 10.0 / 60.0, "{wild:?}");
    }
}
