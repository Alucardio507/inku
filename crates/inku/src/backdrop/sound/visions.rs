//! The big effects that come and go with what the music does (drawn by visions.wgsl), and the
//! director that picks them:
//! * Stages hold for a passage, one at a time (the fractal joins any of them when the music goes
//!   insane). Each has music it suits; it tires while it is on, so another gets its turn, and a
//!   part of the song that comes back brings its stage back.
//! * Reflexes answer one sudden thing at once and are gone again.
//!
//! Another effect = its name in `Vision`, when it comes (`suits` or `reflexes`) and its drawing.

use inku_audio::Sound;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(usize)]
pub(super) enum Vision {
    /// Stages: a Julia set growing round the canvas (climaxes) ..
    Fractal,
    /// .. spheres of liquid glass (deep bass) ..
    Orbs,
    /// .. the pitch ranges as segmented columns (punchy grooves) ..
    Pillars,
    /// .. a cut gem's facets (clear chords) ..
    Prism,
    /// .. a honeycomb, a cell per range (noise and notes that rub) ..
    Hexes,
    /// .. and ribbons of silk (calm).
    Silk,
    /// Reflexes: the glass shatters (hard snares) ..
    Shards,
    /// .. lightning (harsh spikes) ..
    Arcs,
    /// .. streaks at warp speed (build-ups inwards, drops outwards) ..
    Streaks,
    /// .. and blocks out of place (rolls and stutters).
    Glitch,
}
use Vision::*;

const STAGES: [Vision; 6] = [Fractal, Orbs, Pillars, Prism, Hexes, Silk];
const ALL: usize = 10;
/// A stage is on for at least this long (s), unless the song goes to another part.
const LEAST: f32 = 5.0;
/// Parts of a song whose stage is remembered.
const PARTS: usize = 16;

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

#[derive(Clone)]
pub(super) struct Visions {
    /// How much of each shows, 0..1.
    shown: [f32; ALL],
    /// How tired each stage is.
    tired: [f32; STAGES.len()],
    on: Vision,
    since: f32,
    of_part: [Option<(u32, Vision)>; PARTS],
    changes: u32,
    snaps: u32,
    beats: u32,
    drops: u32,
    /// What the last shattering, lightning and glitch looked like: a number each.
    seeds: [u32; 3],
    /// Which way the streaks go (-1 = in, 1 = out), and how far they have come.
    way: f32,
    gone: f32,
    glitch_age: f32,
    /// Since it last shattered (s): broken all the time is not broken.
    whole_for: f32,
    /// The music's character over some seconds (the stages go by it, not by one hit).
    deep: f32,
    harsh: f32,
    clear: f32,
    loud: f32,
    wild: f32,
    /// The fractal's own slow turn.
    turn: f64,
}

impl Visions {
    pub(super) fn new() -> Visions {
        Visions {
            shown: [0.0; ALL],
            tired: [0.0; STAGES.len()],
            on: Silk,
            since: LEAST,
            of_part: [None; PARTS],
            changes: 0,
            snaps: 0,
            beats: 0,
            drops: 0,
            seeds: [0; 3],
            way: 1.0,
            gone: 0.0,
            glitch_age: 1.0,
            whole_for: 9.0,
            deep: 0.0,
            harsh: 0.0,
            clear: 0.0,
            loud: 0.0,
            wild: 0.0,
            turn: 0.0,
        }
    }

    /// How well a stage suits the music now, about 0..1.
    fn suits(&self, stage: Vision, sound: &Sound) -> f32 {
        let calm = 1.0 - self.loud;
        match stage {
            Fractal => 1.5 * self.wild + 0.25 * self.loud * sound.lift,
            Orbs => 0.95 * self.deep * (0.5 + 0.5 * self.loud),
            Pillars => 0.9 * sound.punch * self.loud + 0.1 * sound.steady,
            Prism => (0.8 * self.clear + 0.25 * sound.mode.max(0.0)) * (0.35 + 0.65 * self.loud),
            Hexes => 0.95 * self.harsh * (0.4 + 0.6 * self.loud),
            Silk => 0.8 * calm + 0.2 * (1.0 - sound.punch),
            _ => 0.0,
        }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound) {
        let playing = sound.volume > 0.02;
        ease(&mut self.deep, (sound.bands[0].max(sound.bands[1]) * 0.6 + 0.5 * (sound.bass_held * 2.0).min(1.0)).min(1.0), dt, 1.2);
        ease(&mut self.harsh, (0.8 * sound.rough + 0.8 * sound.rub).min(1.0), dt, 1.5);
        ease(&mut self.clear, sound.clear, dt, 1.5);
        ease(&mut self.loud, sound.volume * sound.level.sqrt(), dt, 1.0);
        ease(&mut self.wild, sound.frenzy, dt, 0.5);
        self.stages(dt, sound, playing);
        self.reflexes(dt, sound);
        self.turn = (self.turn + (dt * (0.12 + 0.5 * self.wild)) as f64) % std::f64::consts::TAU;
    }

    fn stages(&mut self, dt: f32, sound: &Sound, playing: bool) {
        self.since += dt;
        for (i, t) in self.tired.iter_mut().enumerate() {
            let (goal, tau) = if self.on as usize == i { (0.75, 22.0) } else { (0.0, 16.0) };
            ease(t, goal, dt, tau);
        }
        let changed = sound.changes != self.changes;
        self.changes = sound.changes;
        let slot = sound.part as usize % PARTS;
        let known = self.of_part[slot].filter(|(part, _)| *part == sound.part && sound.known).map(|(_, v)| v);
        let score = |s: &Self, v: Vision| s.suits(v, sound) - s.tired[v as usize];
        let best = STAGES.into_iter().max_by(|&a, &b| score(self, a).total_cmp(&score(self, b))).expect("six");
        let next = match known {
            Some(v) if changed => v,
            _ if changed || self.since > LEAST && score(self, best) > score(self, self.on) + 0.15 => best,
            _ => self.on,
        };
        if playing && next != self.on {
            self.on = next;
            self.since = 0.0;
        }
        if playing && self.since > 2.0 {
            self.of_part[slot] = Some((sound.part, self.on));
        }
        for v in STAGES {
            // As much as it is loud: a whisper hints at it.
            let mut goal = if playing && v == self.on { 0.25 + 0.75 * self.loud } else { 0.0 };
            if v == Fractal {
                goal = goal.max(super::super::smoothstep(0.35, 0.75, self.wild));
            }
            let shown = &mut self.shown[v as usize];
            // (In fast on a spike or in a frenzy, else as a tide.)
            let tau = if goal > *shown { 0.9 - 0.75 * sound.spike.max(self.wild) } else { 1.1 };
            ease(shown, goal, dt, tau);
        }
    }

    fn strike(&mut self, v: Vision, force: f32) {
        self.shown[v as usize] = self.shown[v as usize].max(force.min(1.0));
    }

    fn reflexes(&mut self, dt: f32, sound: &Sound) {
        let force = sound.volume * sound.volume;
        // A snare as hard as they come, or a bang out of nothing: it shatters.
        self.whole_for += dt;
        let snapped = sound.snaps != self.snaps && sound.snap_force > 0.75 && force > 0.45;
        if (snapped || sound.spike > 0.85) && self.whole_for > 1.6 {
            self.whole_for = 0.0;
            self.seeds[0] = self.seeds[0].wrapping_add(1);
            self.strike(Shards, force * (0.45 + 0.4 * sound.snap_force * sound.level + 0.5 * sound.frenzy));
        }
        // Harsh and sudden: lightning.
        let hit = sound.snaps != self.snaps || sound.beats != self.beats;
        if hit && sound.rough + 0.6 * sound.frenzy > 0.55 && force > 0.5 {
            self.seeds[1] = self.seeds[1].wrapping_add(1);
            self.strike(Arcs, force * (0.35 + 0.8 * sound.frenzy));
        }
        // More hits than anyone dances to: a roll, a stutter.
        self.glitch_age += dt;
        if sound.rush > 13.0 && force > 0.3 && hit && self.glitch_age > 0.09 {
            self.glitch_age = 0.0;
            self.seeds[2] = self.seeds[2].wrapping_add(1);
            self.strike(Glitch, force * ((sound.rush - 11.0) / 9.0).clamp(0.2, 1.0));
        }
        (self.snaps, self.beats) = (sound.snaps, sound.beats);
        // Into the build-up, and out of the drop.
        if sound.drops != self.drops {
            self.way = 1.0;
            self.strike(Streaks, 1.0);
        } else if sound.tension > 0.1 && self.shown[Streaks as usize] < sound.tension {
            self.way = -1.0;
            ease(&mut self.shown[Streaks as usize], sound.tension, dt, 0.3);
        }
        self.drops = sound.drops;
        self.gone = (self.gone + self.way * dt * (0.5 + 1.6 * self.shown[Streaks as usize])).rem_euclid(64.0);
        for (v, tau) in [(Shards, 0.42), (Arcs, 0.13), (Glitch, 0.16), (Streaks, 0.9)] {
            let shown = &mut self.shown[v as usize];
            *shown *= (-dt / tau).exp();
            if *shown < 1e-3 {
                *shown = 0.0;
            }
        }
    }

    pub(super) fn live(&self) -> bool {
        self.shown.iter().any(|&s| s > super::STILL)
    }

    #[cfg(test)]
    pub(super) fn how_much(&self, v: Vision) -> f32 {
        self.shown[v as usize]
    }

    /// For the shader: ten strengths, then the seeds of shards, lightning and glitch, how far the
    /// streaks have come, and the fractal's turn.
    pub(super) fn drawn(&self) -> [[f32; 4]; 4] {
        let s = &self.shown;
        let seed = |i: usize| (self.seeds[i] % 997) as f32;
        [[s[0], s[1], s[2], s[3]], [s[4], s[5], s[6], s[7]], [s[8], s[9], seed(0), seed(1)], [seed(2), self.gone, self.turn as f32, self.way]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(v: &mut Visions, seconds: f32, sound: &Sound) {
        for _ in 0..(seconds * 100.0) as usize {
            v.advance(0.01, sound);
        }
    }

    fn calm() -> Sound {
        Sound { volume: 0.25, level: 0.3, clear: 0.2, ..Sound::default() }
    }

    fn insane() -> Sound {
        Sound { volume: 1.0, level: 1.0, lift: 1.0, frenzy: 0.9, rough: 0.6, punch: 0.6, part: 1, changes: 1, ..Sound::default() }
    }

    #[test]
    fn calm_is_silk_and_insane_is_a_fractal() {
        let mut v = Visions::new();
        play(&mut v, 4.0, &calm());
        assert!(v.how_much(Silk) > 0.2 && v.how_much(Fractal) < 0.02);
        play(&mut v, 1.5, &insane());
        assert!(v.how_much(Fractal) > 0.8 && v.how_much(Silk) < 0.15, "{} {}", v.how_much(Fractal), v.how_much(Silk));
        play(&mut v, 20.0, &Sound::default());
        assert!(!v.live());
    }

    #[test]
    fn a_stage_tires_and_a_part_gets_its_own_back() {
        let groove = Sound { volume: 0.8, level: 0.8, lift: 0.8, punch: 0.9, clear: 0.6, part: 2, ..Sound::default() };
        let mut v = Visions::new();
        let mut seen = Vec::new();
        for _ in 0..120 {
            play(&mut v, 1.0, &groove);
            if seen.last() != Some(&v.on) {
                seen.push(v.on);
            }
        }
        assert!(seen.len() >= 3, "{seen:?}");
        let its = v.on;
        play(&mut v, 8.0, &Sound { part: 3, changes: 1, ..calm() });
        assert_ne!(v.on, its);
        play(&mut v, 0.1, &Sound { changes: 2, known: true, ..groove });
        assert_eq!(v.on, its);
    }

    #[test]
    fn a_hard_snare_shatters_at_once_and_a_soft_one_does_not() {
        for (volume, snap_force, breaks) in [(1.0, 1.0, true), (0.4, 1.0, false), (1.0, 0.4, false)] {
            let mut v = Visions::new();
            v.advance(0.01, &Sound { volume, snap_force, level: 1.0, snaps: 1, ..Sound::default() });
            assert_eq!(v.how_much(Shards) > 0.5, breaks);
        }
    }
}
