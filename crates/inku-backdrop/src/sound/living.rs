//! What lives in the background when its own sound is heard (`turns` says when), all drawn by living.wgsl:
//! motes, crisp dots that rise from the canvas for single notes, the figures of a held bass, shafts of light, cells
//! (`life`); and the storm: a whirl round the canvas that only a song that has raged for long brings about (`Song::wild`).
//! In calm music the canvas floats a little: its shadow widens as the music swells.

use super::super::tune::K;
use super::life::{CELLS, Life};
use super::{BANDS, Heard};
use inku_audio::{FINE_PER_BAND, Sound};
use std::f32::consts::TAU;

/// Motes at once.
pub(super) const MOTES: usize = 8;
/// How long one rises (s, at an even pace).
fn rises() -> f32 {
    K::MoteRises.get()
}
/// The deep pitch steps that have a figure of their own, and how many waves each has, one way and the other.
const DEEP: usize = 4 * FINE_PER_BAND;
const FIGURES: [[f32; 2]; DEEP] = [[1.0, 2.0], [1.0, 3.0], [2.0, 3.0], [1.0, 4.0], [2.0, 4.0], [3.0, 4.0], [1.0, 5.0], [2.0, 5.0], [3.0, 5.0], [2.0, 6.0], [3.0, 6.0], [4.0, 6.0]];
/// How long one figure takes to run into the next, and how long another pitch has to sound for it (s).
const RUNS: f32 = 0.55;
const SURE: f32 = 0.14;

#[derive(Clone, Copy)]
struct Mote {
    /// The direction it rises in from the canvas (0 = below, turns), its pitch, how strong, its age (s).
    turn: f32,
    note: f32,
    strength: f32,
    age: f32,
}

/// How much there is of each, 0..1 (`Turns`, `Song::wild`).
#[derive(Clone, Copy, Default)]
pub(super) struct Much {
    pub(super) shafts: f32,
    pub(super) motes: f32,
    pub(super) figures: f32,
    pub(super) life: f32,
    pub(super) wild: f32,
}

#[derive(Clone)]
pub(super) struct Living {
    much: Much,
    motes: [Mote; MOTES],
    notes: u32,
    last_note: f32,
    risen: u32,
    since: f32,
    /// The figure there is, the one before, how far from that to this, the one that may be next and for how long.
    figure: usize,
    before: usize,
    way: f32,
    next: (usize, f32),
    /// How strongly the bass sounds, the voice, eased.
    bass: f32,
    voice: f32,
    life: Life,
    /// How far the whirl has turned, the shafts' own slow clock (radians).
    whirl: f32,
    slow: f32,
    float: f32,
}

impl Living {
    pub(super) fn new() -> Living {
        Living { much: Much::default(), motes: [Mote { turn: 0.0, note: 0.0, strength: 0.0, age: 1e6 }; MOTES], notes: 0, last_note: 0.0, risen: 0, since: 1e6, figure: 0, before: 0, way: 1.0, next: (0, 0.0), bass: 0.0, voice: 0.0, life: Life::new(), whirl: 0.0, slow: 0.0, float: 0.0 }
    }

    /// `speed`, `calm`, `period`: the song's (`Song`); `loud`: how loud it is, 0..1.
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, much: Much, loud: f32, (speed, calm, period): (f32, f32, f32)) {
        let ease = |now: &mut f32, goal: f32, tau: f32| *now += (goal - *now) * (1.0 - (-dt / tau).exp());
        self.much = much;
        self.slow = (self.slow + 0.10 * dt * speed) % TAU;
        self.whirl = (self.whirl + dt * (0.8 + 0.9 * speed) * K::StormSpeed.get() * much.wild.sqrt()) % TAU;
        let float = calm * loud * sound.volume * (0.5 + 0.5 * sound.swell.max(0.0));
        ease(&mut self.float, float, if sound.volume > 0.02 { 2.5 } else { 1.2 });

        self.since += dt;
        for m in &mut self.motes {
            m.age += dt * speed.sqrt();
        }
        if sound.notes != self.notes && self.since > K::MoteGap.get() && much.motes > 0.0 {
            self.since = 0.0;
            self.risen = self.risen.wrapping_add(1);
            let oldest = self.motes.iter_mut().max_by(|a, b| a.age.total_cmp(&b.age)).expect("some");
            // (On the side it is heard on, else on the right when it goes up, on the left when down; high notes high up.)
            let pan = sound.pan[(sound.note * (BANDS - 1) as f32) as usize];
            let side = if pan.abs() > 0.08 { pan.signum() } else if sound.note >= self.last_note { 1.0 } else { -1.0 };
            *oldest = Mote { turn: side * (0.06 + 0.38 * super::smoothstep(0.2, 0.7, sound.note) + 0.02 * (self.risen % 4) as f32), note: sound.note, strength: 0.4 + 0.6 * loud, age: 0.0 };
        }
        if sound.notes != self.notes {
            self.last_note = sound.note;
        }
        self.notes = sound.notes;

        // The bass's pitch: another figure once it has clearly gone there.
        let fine = &sound.fine.as_flattened()[..DEEP];
        let top = (0..DEEP).max_by(|&a, &b| fine[a].total_cmp(&fine[b])).expect("some");
        let tau = if fine[top] > self.bass { 0.12 } else { 0.5 };
        ease(&mut self.bass, fine[top], tau);
        self.way = (self.way + dt / RUNS).min(1.0);
        self.next = if top == self.next.0 { (top, self.next.1 + dt) } else { (top, 0.0) };
        if top != self.figure && fine[top] > 0.3 && self.next.1 > SURE && self.way >= 1.0 {
            (self.before, self.figure, self.way) = (self.figure, top, 0.0);
        }
        let voice = sound.bands[6..12].iter().fold(0.0f32, |a, &b| a.max(b)) * loud;
        let tau = if voice > self.voice { 0.35 } else { 0.9 };
        ease(&mut self.voice, voice, tau);
        self.life.advance(dt, sound, much.life > 0.0, period);
    }

    pub(super) fn live(&self) -> bool {
        let m = &self.much;
        m.shafts.max(m.figures).max(m.wild) > super::STILL || self.float > super::STILL || self.life.live() || m.motes > 0.0 && self.motes.iter().any(|m| m.age < rises())
    }

    /// How much wider the canvas's shadow is.
    pub(super) fn floats(&self) -> f32 {
        1.0 + K::Floats.get() * self.float
    }

    pub(super) fn draw(&self, heard: &mut Heard) {
        let m = &self.much;
        let [n, o] = [self.figure, self.before].map(|i| FIGURES[i]);
        heard.living = [m.shafts * (0.35 + 0.65 * self.voice), m.motes, m.figures * (0.45 + 0.55 * self.bass), m.life];
        heard.storm = [m.wild, self.whirl, self.slow, super::smoothstep(0.0, 1.0, self.way)];
        heard.grown[2] = (-3.0 * self.way * RUNS / RUNS.max(0.1)).exp() * (self.way < 1.0) as u8 as f32;
        heard.plate = [n[0], n[1], o[0], o[1]];
        heard.motes = self.motes.map(|m| {
            let x = (m.age / rises()).min(1.0);
            // (It lights up softly, and is gone before it stops.)
            let light = super::smoothstep(0.0, 0.05, x) * super::smoothstep(1.0, 0.35, x);
            [m.turn * TAU, 0.02 + 0.20 * (1.0 - (1.0 - x) * (1.0 - x)), m.strength * light, m.note]
        });
        if self.life.live() {
            heard.cells = self.life.drawn();
        }
    }
}

const _: () = assert!(CELLS.is_multiple_of(16));

#[cfg(test)]
mod tests {
    use super::*;

    fn run(l: &mut Living, seconds: f32, sound: impl Fn(usize) -> Sound, much: Much) {
        (0..(seconds * 100.0) as usize).for_each(|i| l.advance(0.01, &sound(i), much, 0.8, (1.0, 1.0, 0.5)));
    }

    #[test]
    fn a_note_is_a_mote_that_rises_and_goes_out() {
        let mut l = Living::new();
        let much = Much { motes: 1.0, ..Much::default() };
        run(&mut l, 0.5, |_| Sound { notes: 1, note: 0.5, ..Sound::default() }, much);
        let lit = |l: &Living| { let mut h: Heard = bytemuck::Zeroable::zeroed(); l.draw(&mut h); h.motes.into_iter().filter(|m| m[2] > 0.01).collect::<Vec<_>>() };
        let first = lit(&l);
        assert!(first.len() == 1 && first[0][2] > 0.6, "{first:?}");
        run(&mut l, 1.0, |_| Sound { notes: 1, ..Sound::default() }, much);
        assert!(lit(&l)[0][1] > first[0][1] + 0.03);
        run(&mut l, 5.0, |_| Sound { notes: 1, ..Sound::default() }, much);
        assert!(lit(&l).is_empty());
    }

    #[test]
    fn a_pitch_has_its_figure_and_a_short_one_does_not_change_it() {
        let bass = |step: usize| { let mut s = Sound::default(); s.fine.as_flattened_mut()[step] = 1.0; s };
        let mut l = Living::new();
        let much = Much { figures: 1.0, ..Much::default() };
        run(&mut l, 3.0, |_| bass(5), much);
        assert_eq!(l.figure, 5);
        run(&mut l, 0.2, |_| bass(9), much);
        run(&mut l, 1.0, |_| bass(5), much);
        assert_eq!(l.figure, 5);
        run(&mut l, 1.0, |_| bass(9), much);
        assert_eq!((l.figure, l.before), (9, 5));
    }
}
