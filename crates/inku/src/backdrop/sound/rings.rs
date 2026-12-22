//! The rings the canvas lets go of, one for each hit, the moment it is heard: a crisp line on the
//! canvas's border that shoots out, slows down, softens and is gone within a second (a hall keeps
//! it a little longer). Its outline is the wave that was heard as it was let go of. Kicks throw the big ones, snares paler ones, notes small ones,
//! hats thin quick ones; where
//! the music has an echo, a fainter ring follows after the echo's own delay.

use super::scope::Scope;
use super::{Heard, fours};
use inku_audio::Sound;

/// Rings drawn at once.
pub(super) const RINGS: usize = 12;
/// A hit is noticed about this long after it began (s): its ring is that far on its way already.
const NOTICED: f32 = 0.02;
/// Echoes of one hit shown.
const REPEATS: i32 = 2;

#[derive(Clone, Copy, PartialEq)]
enum Hit {
    Kick,
    Snare,
    Note,
    Hat,
}

impl Hit {
    /// How far it gets (of the window's longer side), how soon it slows down and fades (s), how
    /// strong it is, its colour (0 = the bass's .. 1 = the voice's), how thick its line.
    fn how(self) -> (f32, f32, f32, f32, f32) {
        match self {
            Hit::Kick => (0.34, 0.25, 1.0, 0.0, 1.0),
            Hit::Snare => (0.27, 0.20, 0.75, 1.0, 0.7),
            Hit::Note => (0.20, 0.20, 0.38, 0.6, 0.55),
            Hit::Hat => (0.16, 0.13, 0.30, 0.8, 0.4),
        }
    }
}

#[derive(Clone, Copy)]
struct Ring {
    hit: Hit,
    /// (Below 0: an echo yet to come.)
    age: f32,
    strength: f32,
    fades: f32,
    /// Its outline: the wave that was heard as it was let go of.
    shape: [f32; 64],
}

#[derive(Clone)]
pub(super) struct Rings {
    all: Vec<Ring>,
    beats: u32,
    snaps: u32,
    ticks: u32,
    notes: u32,
}

impl Rings {
    pub(super) fn new() -> Rings {
        Rings { all: Vec::new(), beats: 0, snaps: 0, ticks: 0, notes: 0 }
    }

    /// `loud`: how loud it is, 0..1.
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, loud: f32) {
        for r in &mut self.all {
            r.age += dt;
        }
        self.all.retain(|r| r.age < 5.0 * r.fades);
        // (Even a soft hit has its ring.)
        let force = |f: f32| (0.35 + 0.65 * f) * (0.35 + 0.65 * loud);
        if sound.ticks > self.ticks {
            self.throw(Hit::Hat, force(0.6), sound);
        }
        // (A drum has notes in it too: that is one ring, not two.)
        if sound.notes > self.notes && sound.snaps == self.snaps && sound.beats == self.beats {
            self.throw(Hit::Note, force(0.6), sound);
        }
        if sound.snaps > self.snaps {
            self.throw(Hit::Snare, force(sound.snap_force), sound);
        }
        if sound.beats > self.beats {
            self.throw(Hit::Kick, force(sound.beat_force), sound);
        }
        (self.beats, self.snaps, self.ticks, self.notes) = (sound.beats, sound.snaps, sound.ticks, sound.notes);
    }

    fn throw(&mut self, hit: Hit, strength: f32, sound: &Sound) {
        let fades = hit.how().1 * (1.0 + 0.8 * sound.tail);
        let shape = Scope::outline(sound);
        self.add(Ring { hit, age: NOTICED, strength, fades, shape });
        if sound.echo > 0.15 && hit != Hit::Hat {
            for i in 1..=REPEATS {
                self.add(Ring { hit, age: NOTICED - i as f32 * sound.echo_after, strength: strength * (0.7 * sound.echo).powi(i), fades, shape });
            }
        }
    }

    /// (With no room left, the one least seen makes way.)
    fn add(&mut self, ring: Ring) {
        if self.all.len() >= RINGS {
            let seen = |r: &Ring| r.strength * r.hit.how().2 * (-r.age.max(0.0) / r.fades).exp();
            let least = (0..self.all.len()).min_by(|&a, &b| seen(&self.all[a]).total_cmp(&seen(&self.all[b]))).expect("full");
            if seen(&self.all[least]) > seen(&ring) {
                return;
            }
            self.all.swap_remove(least);
        }
        self.all.push(ring);
    }

    pub(super) fn live(&self) -> bool {
        !self.all.is_empty()
    }

    /// For sound.wgsl: how far out (px), how strong, its colour, how thick its line; and its age (s).
    /// `size`: the window's longer side (px).
    pub(super) fn draw(&self, size: f32, heard: &mut Heard) {
        for (i, r) in self.all.iter().filter(|r| r.age >= 0.0).enumerate() {
            let (far, _, strong, colour, thick) = r.hit.how();
            let x = r.age / r.fades;
            // (Gone for good at the end of its life, not merely faint.)
            let left = (-x).exp() * (1.0 - x / 5.0).max(0.0);
            heard.rings[i] = [far * size * (1.0 - (-0.8 * x).exp()), r.strength * strong * left, colour, thick];
            heard.ages[i / 4][i % 4] = r.age;
            heard.shapes[i] = fours(&r.shape);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drawn(rings: &Rings) -> Vec<[f32; 4]> {
        let mut heard: Heard = bytemuck::Zeroable::zeroed();
        rings.draw(1000.0, &mut heard);
        heard.rings.into_iter().filter(|r| r[1] > 0.0).collect()
    }

    #[test]
    fn a_hit_is_a_ring_at_once_and_soon_gone() {
        let mut rings = Rings::new();
        let hit = Sound { beats: 1, beat_force: 1.0, ..Sound::default() };
        rings.advance(0.01, &hit, 1.0);
        let first = drawn(&rings);
        assert!(first.len() == 1 && first[0][0] < 40.0 && first[0][1] > 0.9, "{first:?}");
        for _ in 0..70 {
            rings.advance(0.01, &hit, 1.0);
        }
        let later = drawn(&rings);
        assert!(later[0][0] > 180.0 && later[0][1] < 0.15, "{later:?}");
        for _ in 0..120 {
            rings.advance(0.01, &hit, 1.0);
        }
        assert!(!rings.live());
    }

    #[test]
    fn an_echo_sends_a_fainter_ring_after_it() {
        let mut rings = Rings::new();
        let hit = Sound { beats: 1, beat_force: 1.0, echo: 0.8, echo_after: 0.2, ..Sound::default() };
        rings.advance(0.01, &hit, 1.0);
        assert_eq!(drawn(&rings).len(), 1);
        for _ in 0..22 {
            rings.advance(0.01, &hit, 1.0);
        }
        let two = drawn(&rings);
        assert!(two.len() == 2 && two[1][0] < two[0][0], "{two:?}");
    }

    #[test]
    fn a_kick_finds_room_among_many_hats() {
        let mut rings = Rings::new();
        for i in 0..40 {
            rings.advance(0.001, &Sound { ticks: i, ..Sound::default() }, 1.0);
        }
        rings.advance(0.001, &Sound { ticks: 39, beats: 1, beat_force: 0.5, ..Sound::default() }, 1.0);
        assert!(rings.all.len() <= RINGS && rings.all.iter().any(|r| r.hit == Hit::Kick));
    }
}
