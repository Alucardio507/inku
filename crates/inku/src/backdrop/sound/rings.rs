//! The rings the canvas lets go of, one for each hit, the moment it is heard: a crisp line on the
//! canvas's border that shoots out, slows down, softens and is gone within a second (a hall keeps
//! it a little longer). Its outline is the wave that was heard as it was let go of. Kicks throw the big ones, snares paler ones, and
//! no other sound any: few enough to be told apart (`tune`). Where the music has an echo, a fainter ring follows after the echo's own
//! delay. In a slow song they take their time, dim soon and linger as a faint line.

use super::scope::Scope;
use super::{Heard, fours};
use super::super::tune::K;
use inku_audio::Sound;

/// Rings drawn at once.
pub(super) const RINGS: usize = 12;
/// A hit is noticed about this long after it began (s): its ring is that far on its way already.
const NOTICED: f32 = 0.02;
/// Echoes of one hit shown.
const REPEATS: i32 = 1;

#[derive(Clone, Copy, PartialEq)]
enum Hit {
    Kick,
    Snare,
}

impl Hit {
    /// How far it gets (of the window's longer side), how soon it slows down and fades (s), how
    /// strong it is, its colour (0 = the bass's .. 1 = the voice's), how thick its line.
    fn how(self) -> (f32, f32, f32, f32, f32) {
        match self {
            Hit::Kick => (K::RingKickFar.get(), K::RingKickLife.get(), 1.0, 0.0, 1.0),
            Hit::Snare => (K::RingSnareFar.get(), K::RingSnareLife.get(), 0.75, 1.0, 0.7),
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
    /// How soon it dims to a faint rest, 0..1 (`Song::hush`).
    hush: f32,
    /// Its outline: the wave that was heard as it was let go of.
    shape: [f32; 64],
}

#[derive(Clone)]
pub(super) struct Rings {
    all: Vec<Ring>,
    beats: u32,
    snaps: u32,
    /// Since the last one, and what threw it (s).
    since: f32,
    last: Hit,
    /// How fast the song is and how soon its light dims (`Song`).
    speed: f32,
    hush: f32,
}

impl Rings {
    pub(super) fn new() -> Rings {
        Rings { all: Vec::new(), beats: 0, snaps: 0, since: 1e6, last: Hit::Snare, speed: 1.0, hush: 0.0 }
    }

    /// `loud`: how loud it is, 0..1; `speed`, `hush`, `fire`, `pulse`: the song's (`Song`).
    /// (Calm music has soft slow rings, and none where nothing is really struck.)
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, loud: f32, speed: f32, hush: f32, (fire, pulse): (f32, f32)) {
        (self.speed, self.hush) = (speed * (0.7 + 0.3 * fire), hush);
        self.since += dt;
        for r in &mut self.all {
            r.age += dt;
        }
        self.all.retain(|r| r.age < 5.0 * r.fades);
        // (Even a soft hit has its ring.)
        let force = |f: f32| (0.35 + 0.65 * f) * (0.35 + 0.65 * loud) * (0.4 + 0.65 * fire);
        if sound.snaps > self.snaps {
            self.throw(Hit::Snare, force(sound.snap_force), sound);
        }
        if sound.beats > self.beats {
            self.throw(Hit::Kick, force(sound.beat_force) * pulse, sound);
        }
        (self.beats, self.snaps) = (sound.beats, sound.snaps);
    }

    fn throw(&mut self, hit: Hit, strength: f32, sound: &Sound) {
        if self.since < K::RingGap.get() && !(hit == Hit::Kick && self.last == Hit::Snare) {
            return;
        }
        (self.since, self.last) = (0.0, hit);
        let fades = hit.how().1 * (1.0 + 0.8 * sound.tail) * self.speed.powf(-0.8);
        let shape = Scope::outline(sound);
        self.add(Ring { hit, age: NOTICED, strength, fades, hush: self.hush, shape });
        if sound.echo > 0.15 {
            for i in 1..=REPEATS {
                self.add(Ring { hit, age: NOTICED - i as f32 * sound.echo_after, strength: strength * (K::RingEcho.get() * sound.echo).powi(i), fades, hush: self.hush, shape });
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
            let left = super::dimmed(x, r.hush) * (1.0 - x / 5.0).max(0.0);
            heard.rings[i] = [far * size * (1.0 - (-0.8 * x).exp()), r.strength * strong * left * K::Rings.get(), colour, thick];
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
        rings.advance(0.01, &hit, 1.0, 1.0, 0.0, (1.0, 1.0));
        let first = drawn(&rings);
        assert!(first.len() == 1 && first[0][0] < 40.0 && first[0][1] > 0.9, "{first:?}");
        for _ in 0..70 {
            rings.advance(0.01, &hit, 1.0, 1.0, 0.0, (1.0, 1.0));
        }
        let later = drawn(&rings);
        assert!(later[0][0] > 180.0 && later[0][1] < 0.15, "{later:?}");
        for _ in 0..120 {
            rings.advance(0.01, &hit, 1.0, 1.0, 0.0, (1.0, 1.0));
        }
        assert!(!rings.live());
    }

    /// In a slow song a ring is dim sooner, and still there when a quick one's is gone.
    #[test]
    fn slow_rings_dim_and_linger() {
        let at = |speed: f32, hush: f32, seconds: f32| {
            let mut rings = Rings::new();
            let hit = Sound { beats: 1, beat_force: 1.0, ..Sound::default() };
            (0..(seconds * 100.0) as usize).for_each(|_| rings.advance(0.01, &hit, 1.0, speed, hush, (1.0, 1.0)));
            drawn(&rings).first().map_or(0.0, |r| r[1])
        };
        assert!(at(0.45, 1.0, 0.02) > 0.8 && at(0.45, 1.0, 0.3) < 0.7 * at(1.0, 0.0, 0.1));
        assert!(at(0.45, 1.0, 1.4) > 0.01 && at(1.0, 0.0, 1.4) == 0.0, "{}", at(0.45, 1.0, 1.4));
    }

    #[test]
    fn an_echo_sends_a_fainter_ring_after_it() {
        let mut rings = Rings::new();
        let hit = Sound { beats: 1, beat_force: 1.0, echo: 0.8, echo_after: 0.2, ..Sound::default() };
        rings.advance(0.01, &hit, 1.0, 1.0, 0.0, (1.0, 1.0));
        assert_eq!(drawn(&rings).len(), 1);
        for _ in 0..22 {
            rings.advance(0.01, &hit, 1.0, 1.0, 0.0, (1.0, 1.0));
        }
        let two = drawn(&rings);
        assert!(two.len() == 2 && two[1][0] < two[0][0], "{two:?}");
    }

    #[test]
    fn however_quick_the_drums_there_are_few_rings() {
        let mut rings = Rings::new();
        // (Sixteen kicks a second, and hats and notes, which have none.)
        for i in 0..100 {
            rings.advance(0.01, &Sound { ticks: i, notes: i, beats: i / 6, beat_force: 0.8, ..Sound::default() }, 1.0, 1.0, 0.0, (1.0, 1.0));
        }
        assert!((2..=5).contains(&rings.all.len()), "{}", rings.all.len());
        rings.advance(0.01, &Sound { snaps: 1, beats: 99, ..Sound::default() }, 1.0, 1.0, 0.0, (1.0, 1.0));
        assert!(rings.all.iter().any(|r| r.hit == Hit::Kick));
    }
}
