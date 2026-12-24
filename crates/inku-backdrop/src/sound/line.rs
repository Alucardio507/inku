//! The main line round the canvas (drawn by `scope` in scope.wgsl): all of the sound, laid along
//! it by pitch, the lowest straight below, up both sides to the highest at the top, what is heard
//! on the left on the left. Where a pitch sounds, the line swings out in waves as high as that is
//! loud, with sharp tips: long ones for the bass, fine ones for the treble. It covers what the music really uses
//! (`from`..`to`): a deep song is not a line that moves only at its bottom. The
//! sound's own wave, corners and all, runs through all of it.

use super::super::tune::K;
use inku_audio::{BANDS, FINE, FINE_PER_BAND, Sound};

/// Points on each side.
pub(super) const WAVE: usize = 256;
/// The least it covers (fine pitch steps).
const LEAST: f32 = 14.0;
/// How long the waves on it are, at its lowest and its highest end (points).
const LONG: f32 = 42.0;
const SHORT: f32 = 6.0;
/// It goes up nearly at once and down soon after (`tune`), so that nothing flickers; in calm music it takes so
/// many times as long, or it would tremble.
const CALMER: f32 = 4.0;
/// How soon the sound's own wave takes another shape (s).
const TURNS: f32 = 0.014;

#[derive(Clone)]
pub(super) struct Line {
    /// How far each pitch step swings, on the left and on the right.
    steps: [[f32; FINE]; 2],
    /// How much of each there was over the last seconds, and the range that covers.
    usual: [f32; FINE],
    from: f32,
    to: f32,
    /// How strong the strongest pitch has been lately: a thin sound has shapes as clear as a full one.
    most: f32,
    /// The sound's own wave, and how much of it is seen.
    wave: [[f32; WAVE]; 2],
    own: f32,
    /// How energetic the song is, 0..1: its waves have tips; a calm one's are round.
    fire: f32,
    /// How hard it is struck now, 0..1: the harder, the sharper its tips.
    hard: f32,
    /// How far its waves have run (radians).
    run: f32,
}

impl Line {
    pub(super) fn new() -> Line {
        Line { steps: [[0.0; FINE]; 2], usual: [0.0; FINE], from: 0.0, to: (FINE - 1) as f32, most: 1.0, wave: [[0.0; WAVE]; 2], own: 0.0, fire: 0.0, hard: 0.0, run: 0.0 }
    }

    /// `speed`, `fire`: how fast and how energetic the song is (`Song`).
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, speed: f32, fire: f32) {
        let slower = 1.0 + (CALMER - 1.0) * (1.0 - fire);
        let k = |tau: f32| 1.0 - (-dt / (tau * slower)).exp();
        let fine = sound.fine.as_flattened();
        for (i, &level) in fine.iter().enumerate() {
            // (What stands out of its neighbours counts: hills with valleys between, not a plateau.)
            let near = &fine[i.saturating_sub(3)..(i + 4).min(FINE)];
            let around = near.iter().sum::<f32>() / near.len() as f32;
            let goal = (level + 0.8 * (level - around)).clamp(0.0, 1.0);
            let pan = sound.pan[i / FINE_PER_BAND];
            for (side, away) in [(0, pan), (1, -pan)] {
                let goal = goal * (1.0 - away.max(0.0));
                let now = &mut self.steps[side][i];
                *now += (goal - *now) * k(if goal > *now { K::LineRise.get() } else { K::LineFall.get() * speed.powf(-0.5) });
            }
            self.usual[i] += (level - self.usual[i]) * k(if level > self.usual[i] { 0.4 } else { 3.0 });
        }
        let strongest = self.steps.as_flattened().iter().fold(0.35f32, |a, &b| a.max(b));
        self.most += (strongest - self.most) * k(if strongest > self.most { 0.03 } else { 2.5 });
        // The range: from the first to the last pitch that is really there, with a little room.
        let most = self.usual.iter().fold(0.0f32, |a, &b| a.max(b));
        if most > 0.05 {
            let there = |&i: &usize| self.usual[i] > 0.22 * most;
            let from = (0..FINE).find(there).unwrap_or(0) as f32 - 1.0;
            let to = (0..FINE).rfind(there).unwrap_or(FINE - 1) as f32 + 1.0;
            let short = 0.5 * (LEAST - (to - from)).max(0.0);
            let last = (FINE - 1) as f32;
            let from = (from - short).clamp(0.0, last - LEAST);
            let to = (to + short).clamp(from + LEAST, last);
            // (Wider soon, narrower slowly.)
            self.from += (from - self.from) * k(if from < self.from { 0.5 } else { 3.0 });
            self.to += (to - self.to) * k(if to > self.to { 0.5 } else { 3.0 });
        }
        for (now, new) in self.wave.iter_mut().zip(&sound.wave) {
            now.iter_mut().zip(new.as_flattened()).for_each(|(now, new)| *now += (new - *now) * k(TURNS));
        }
        self.fire = fire;
        self.own = (0.10 + 0.22 * fire) * K::LineWave.get();
        let hard = (sound.spike + 0.6 * sound.punch + 0.6 * sound.rough).min(1.0) * fire;
        self.hard += (hard - self.hard) * k(if hard > self.hard { 0.004 } else { 0.1 });
        self.run = (self.run + dt * 1.6 * speed) % std::f32::consts::TAU;
    }

    /// How far out it is at each point, about -0.3..1, from below to above.
    pub(super) fn drawn(&self) -> [[f32; WAVE]; 2] {
        // (The phase of waves that get shorter evenly from LONG to SHORT.)
        static PHASES: std::sync::LazyLock<[f32; WAVE]> = std::sync::LazyLock::new(|| {
            let ratio = SHORT / LONG;
            std::array::from_fn(|i| WAVE as f32 / LONG * (ratio.powf(-(i as f32) / (WAVE - 1) as f32) - 1.0) / -ratio.ln())
        });
        let tips = super::smoothstep(0.15, 0.6, self.fire);
        let (phases, run, sharp) = (&*PHASES, self.run / std::f32::consts::TAU, K::LineSharp.get() + 1.2 * self.hard);
        std::array::from_fn(|side| {
            std::array::from_fn(|i| {
                let x = i as f32 / (WAVE - 1) as f32;
                let much = level(&self.steps[side], self.from + (self.to - self.from) * x);
                // (A tip in each wave, 1 there and 0 halfway to the next.)
                let tip = 1.0 - 2.0 * ((phases[i] - run + 0.5).rem_euclid(1.0) - 0.5).abs();
                let round = 0.5 - 0.5 * (std::f32::consts::PI * tip).cos();
                let tip = round + (tip.powf(sharp) - round) * tips;
                much / self.most * (1.15 * tip - 0.15) + (self.own + 0.25 * self.hard) * self.wave[side][i]
            })
        })
    }

    #[cfg(test)]
    fn covers(&self) -> (f32, f32) {
        (self.from, self.to)
    }
}

/// How much there is at a place between the steps.
fn level(steps: &[f32; FINE], at: f32) -> f32 {
    let i = (at.max(0.0) as usize).min(FINE - 1);
    steps[i] + (steps[(i + 1).min(FINE - 1)] - steps[i]) * (at - i as f32).clamp(0.0, 1.0)
}

const _: () = assert!(FINE == BANDS * FINE_PER_BAND);

#[cfg(test)]
mod tests {
    use super::*;

    fn playing(steps: &[usize], pan: f32) -> Sound {
        let mut sound = Sound { pan: [pan; BANDS], ..Sound::default() };
        steps.iter().for_each(|&i| sound.fine.as_flattened_mut()[i] = 1.0);
        sound
    }

    /// The highest point on a side, and where it is, 0..1.
    fn top(line: &Line, side: usize) -> (f32, f32) {
        let points = line.drawn()[side];
        let i = (0..WAVE).max_by(|&a, &b| points[a].total_cmp(&points[b])).unwrap();
        (points[i], i as f32 / WAVE as f32)
    }

    fn after(sound: &Sound, seconds: f32) -> Line {
        let mut line = Line::new();
        (0..(seconds * 100.0) as usize).for_each(|_| line.advance(0.01, sound, 1.0, 1.0));
        line
    }

    #[test]
    fn it_covers_what_the_music_uses() {
        let (from, to) = after(&playing(&[4, 10, 16, 20], 0.0), 20.0).covers();
        assert!((2.0..4.0).contains(&from) && (20.5..22.0).contains(&to), "{from} {to}");
        // Low below, high above, each side by itself.
        let mut line = after(&playing(&[4, 40], 0.0), 5.0);
        (0..30).for_each(|_| line.advance(0.01, &playing(&[4], -1.0), 1.0, 1.0));
        assert!(top(&line, 0).0 > 0.5 && top(&line, 0).1 < 0.2 && top(&line, 1).0 < 0.1, "{:?} {:?}", top(&line, 0), top(&line, 1));
        (0..30).for_each(|_| line.advance(0.01, &playing(&[40], 1.0), 1.0, 1.0));
        assert!(top(&line, 1).0 > 0.5 && top(&line, 1).1 > 0.8 && top(&line, 0).0 < 0.1, "{:?} {:?}", top(&line, 0), top(&line, 1));
    }

    #[test]
    fn a_hit_is_seen_at_once_and_does_not_flicker() {
        let mut line = after(&playing(&[10, 40], 0.0), 5.0);
        (0..60).for_each(|_| line.advance(0.01, &Sound::default(), 1.0, 1.0));
        assert!(top(&line, 0).0 < 0.02);
        (0..1).for_each(|_| line.advance(0.01, &playing(&[10], 0.0), 1.0, 1.0));
        let high = top(&line, 0).0;
        assert!(high > 0.4, "{high}");
        line.advance(0.01, &Sound::default(), 1.0, 1.0);
        assert!(top(&line, 0).0 > 0.6 * high);
    }
}
