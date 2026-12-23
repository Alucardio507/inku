//! A minute and a half of made-up music that tries out everything `Sound` tells apart, one thing after the
//! other, with a list of what really happens when: to measure what is heard, and how soon.
//! Judging that is for tests (the `testing` feature); a picture can be tried out with it too (`Take`).

use crate::analysis::RATE;
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hit {
    Kick,
    Snare,
    Hat,
    Note,
}

/// What a passage is there for: its name, when it begins (s).
pub const PASSAGES: [(&str, f32); 14] = [
    ("bells, dry", 0.0),
    ("beat", 6.0),
    ("groove", 14.0),
    ("pad from side to side, voice", 22.0),
    ("riser, no bass", 28.0),
    ("drop, everything", 34.0),
    ("plucks with an echo of 0.28 s", 46.0),
    ("slow, in a hall", 52.0),
    ("silence", 59.0),
    ("doom: very slow and heavy", 62.0),
    ("blast: as violent as it gets", 72.0),
    ("stabs and gaps", 82.0),
    ("lullaby", 88.0),
    ("end", 97.0),
];

pub struct Tour {
    /// (left, right), 48 kHz.
    pub frames: Vec<(f32, f32)>,
    /// Every hit there is (s), in order.
    #[cfg_attr(not(any(test, feature = "testing")), allow(dead_code))]
    pub hits: Vec<(f32, Hit)>,
}

pub(crate) struct Desk {
    pub(crate) dry: Vec<(f32, f32)>,
    pub(crate) echoed: Vec<(f32, f32)>,
    pub(crate) hall: Vec<(f32, f32)>,
    pub(crate) hits: Vec<(f32, Hit)>,
    pub(crate) seed: u32,
}

const BEAT: f32 = 0.5;
/// A minor, F, C, G: three notes each, as semitones from A4.
pub(crate) const CHORDS: [[f32; 3]; 4] = [[-12.0, -9.0, -5.0], [-16.0, -12.0, -9.0], [-21.0, -17.0, -14.0], [-14.0, -10.0, -7.0]];
pub(crate) const TUNE: [f32; 8] = [7.0, 5.0, 3.0, 7.0, 10.0, 8.0, 7.0, 3.0];

fn hz(semitones: f32) -> f32 {
    440.0 * (semitones / 12.0).exp2()
}

/// Adds `seconds` of `sound` (by its own time) at `at`, `pan` -1 (left) .. 1.
pub(crate) fn add(to: &mut [(f32, f32)], at: f32, seconds: f32, pan: f32, mut sound: impl FnMut(f32) -> f32) {
    let from = (at * RATE as f32) as usize;
    let many = (seconds * RATE as f32) as usize;
    for (i, (l, r)) in to.iter_mut().skip(from).take(many).enumerate() {
        let v = sound(i as f32 / RATE as f32);
        *l += v * (1.0 - pan).min(1.0);
        *r += v * (1.0 + pan).min(1.0);
    }
}

pub(crate) fn pluck(note: f32, fades: f32) -> impl Fn(f32) -> f32 {
    move |t| (1..6).map(|k| (TAU * hz(note) * k as f32 * t).sin() * (-t * (fades + k as f32)).exp() / k as f32).sum::<f32>() * (t * 400.0).min(1.0)
}

impl Desk {
    pub(crate) fn noise(&mut self) -> impl FnMut() -> f32 + use<> {
        self.seed = self.seed.wrapping_add(77_777);
        let mut seed = self.seed;
        move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed as i32 as f32 / i32::MAX as f32
        }
    }

    pub(crate) fn kick(&mut self, at: f32) {
        self.hits.push((at, Hit::Kick));
        add(&mut self.dry, at, 0.4, 0.0, |t| (TAU * (48.0 * t + 6.0 * (1.0 - (-t * 30.0).exp()))).sin() * (-t * 11.0).exp() * 0.6);
    }

    pub(crate) fn snare(&mut self, at: f32) {
        self.hits.push((at, Hit::Snare));
        let mut noise = self.noise();
        add(&mut self.dry, at, 0.25, 0.0, |t| (noise() * 0.22 + (TAU * 190.0 * t).sin() * 0.12) * (-t * 20.0).exp());
    }

    pub(crate) fn hat(&mut self, at: f32, pan: f32) {
        self.hits.push((at, Hit::Hat));
        let (mut noise, mut last) = (self.noise(), 0.0);
        add(&mut self.dry, at, 0.07, pan, |t| {
            let v = noise();
            let high = v - std::mem::replace(&mut last, v);
            high * 0.07 * (-t * 60.0).exp()
        });
    }

    pub(crate) fn bass(&mut self, at: f32, seconds: f32, note: f32) {
        add(&mut self.dry, at, seconds, 0.0, |t| ((TAU * hz(note) * t).sin() + 0.3 * (TAU * hz(note) * 2.0 * t).sin()) * 0.16 * (t * 60.0).min(1.0) * ((seconds - t) * 25.0).clamp(0.0, 1.0));
    }

    pub(crate) fn pad(&mut self, at: f32, seconds: f32, chord: [f32; 3], loud: f32, pan: impl Fn(f32) -> f32) {
        for (i, note) in chord.into_iter().enumerate() {
            for (side, detuned) in [(-1.0, -0.06), (1.0, 0.07)] {
                let shape = |t: f32| (t * 2.0).min(1.0) * ((seconds - t) * 2.0).clamp(0.0, 1.0);
                let place = (pan(at) + 0.6 * side).clamp(-1.0, 1.0);
                add(&mut self.dry, at, seconds, place, |t| {
                    (1..7).map(|k| (TAU * hz(note + detuned) * k as f32 * t + i as f32).sin() / k as f32).sum::<f32>() * loud * shape(t)
                });
            }
        }
    }

    /// A distorted guitar's fifth: `hard` = how much it is overdriven.
    pub(crate) fn growl(&mut self, at: f32, seconds: f32, note: f32, loud: f32, hard: f32) {
        add(&mut self.dry, at, seconds, 0.0, |t| {
            let of = |note: f32| (hz(note) * t).fract() * 2.0 - 1.0;
            ((of(note) + of(note + 7.02) + 0.7 * of(note + 12.03)) * hard).tanh() * loud * (t * 300.0).min(1.0) * ((seconds - t) * 60.0).clamp(0.0, 1.0)
        });
    }

    fn drums(&mut self, from: f32, to: f32, snares: bool) {
        for i in 0..((to - from) / BEAT) as usize {
            let at = from + i as f32 * BEAT;
            self.kick(at);
            if snares && i % 2 == 1 {
                self.snare(at);
            }
            self.hat(at + 0.5 * BEAT, if i % 2 == 0 { -0.5 } else { 0.5 });
        }
    }
}

/// Ways to keep time, for `rhythm`.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// A kick on every beat.
    Four,
    Rock,
    /// Kicks off the beat more often than on it.
    Break,
    /// The snare on every fourth beat only, quick hats.
    Half,
    /// Plucked notes alone.
    Plucks,
    Ballad,
    /// Two-step: kicks on one and just before the fourth beat, quick hats.
    Jungle,
    /// Kicks on every beat, open hats and bass between them.
    Disco,
    /// Dembow: three, three, two.
    Dembow,
    /// The hats swung, a third late.
    Shuffle,
    /// A kick on every beat and a riff in sixteenths over it.
    Punk,
}

/// `seconds` of music in one style at `bpm`.
#[cfg(test)]
pub fn rhythm(style: Style, bpm: f32, seconds: f32) -> Vec<(f32, f32)> {
    gliding(style, bpm, bpm, seconds)
}

/// The same, its tempo going evenly from one to another.
#[cfg(test)]
pub fn gliding(style: Style, bpm: f32, to: f32, seconds: f32) -> Vec<(f32, f32)> {
    let long = (seconds * RATE as f32) as usize;
    let mut d = Desk { dry: vec![(0.0, 0.0); long], echoed: Vec::new(), hall: Vec::new(), hits: Vec::new(), seed: 7 };
    // By sixteenths of a bar.
    let (kicks, snares, hats): (&[usize], &[usize], usize) = match style {
        Style::Four => (&[0, 4, 8, 12], &[4, 12], 4),
        Style::Rock => (&[0, 8, 10], &[4, 12], 2),
        Style::Break => (&[0, 2, 10, 11], &[4, 7, 9, 12, 15], 2),
        Style::Half => (&[0, 6, 14], &[8], 1),
        Style::Plucks => (&[], &[], 16),
        Style::Ballad => (&[0, 10], &[4, 12], 4),
        Style::Jungle => (&[0, 10], &[4, 12], 2),
        Style::Disco => (&[0, 4, 8, 12], &[4, 12], 4),
        Style::Dembow => (&[0, 4, 8, 12], &[3, 6, 11, 14], 2),
        Style::Shuffle => (&[0, 7, 8], &[4, 12], 2),
        Style::Punk => (&[0, 4, 6, 8, 12], &[4, 12], 2),
    };
    let mut next = 0.0;
    for i in 0.. {
        let here = i % 16;
        let step = 15.0 / (bpm + (to - bpm) * next / seconds);
        let at = next + if style == Style::Shuffle && here % 4 == 2 { 0.66 * step } else { 0.0 };
        next += step;
        if next + step > seconds {
            break;
        }
        if style == Style::Punk {
            d.growl(at, 0.9 * step, [-17.0, -17.0, -5.0, -17.0, -16.0, -17.0, -11.0, -10.0][i % 8], 0.12, 9.0);
        }
        if style == Style::Disco && here % 4 == 2 {
            d.bass(at, 1.8 * step, CHORDS[(i / 16) % 4][0] - 24.0);
        }
        if kicks.contains(&here) {
            d.kick(at);
        }
        if snares.contains(&here) {
            d.snare(at);
        }
        if style != Style::Plucks && here % hats == if hats == 4 { 2 } else { 0 } {
            d.hat(at, 0.3);
        }
        if here % if style == Style::Ballad { 4 } else { 2 } == 0 {
            let chord = CHORDS[(i / 16) % 4];
            let loud = if here % 4 == 0 { 0.09 } else { 0.05 };
            let note = chord[(here / 2) % 3] + if here % 4 == 0 { 0.0 } else { 12.0 };
            add(&mut d.dry, at, 0.5, 0.0, |t| pluck(note, 5.0)(t) * loud);
        }
        if here % 8 == 0 && style != Style::Plucks {
            d.bass(at, 6.0 * step, CHORDS[(i / 16) % 4][0] - 24.0);
        }
    }
    d.dry
}

pub fn tour() -> Tour {
    let long = (PASSAGES[PASSAGES.len() - 1].1 * RATE as f32) as usize;
    let silence = vec![(0.0f32, 0.0f32); long];
    let mut d = Desk { dry: silence.clone(), echoed: silence.clone(), hall: silence, hits: Vec::new(), seed: 1 };
    for (i, note) in TUNE.iter().chain(&TUNE[..4]).enumerate() {
        let at = i as f32 * BEAT;
        d.hits.push((at, Hit::Note));
        add(&mut d.dry, at, 0.45, 0.0, |t| pluck(*note, 5.0)(t) * 0.12 * ((0.45 - t) * 20.0).clamp(0.0, 1.0));
    }
    d.drums(6.0, 22.0, false);
    for i in 0..32 {
        let at = 6.0 + i as f32 * BEAT;
        d.bass(at + 0.25, 0.22, CHORDS[(i / 4) % 4][0] - 24.0);
    }
    for i in 0..4 {
        d.pad(14.0 + i as f32 * 2.0, 2.0, CHORDS[i], 0.018, |_| 0.0);
    }
    for i in 0..8 {
        d.snare(14.5 + i as f32 * 2.0 * BEAT);
    }
    // From the left to the right and back, a voice with vibrato over it.
    for i in 0..12 {
        let at = 22.0 + i as f32 * 0.5;
        d.pad(at, 0.75, CHORDS[(i / 3) % 4], 0.03, |at| (TAU * (at - 22.0) / 6.0 - 0.25 * TAU).sin());
    }
    for i in 0..3 {
        let note = TUNE[i * 2];
        add(&mut d.hall, 22.0 + i as f32 * 2.0, 1.8, 0.0, |t| {
            (TAU * (hz(note) * t + 0.7 * (TAU * 5.4 * t).sin() * t.min(1.0))).sin() * 0.05 * (t * 12.0).min(1.0) * ((1.8 - t) * 8.0).clamp(0.0, 1.0)
        });
    }
    // The riser: noise through an opening filter, and a tone going up.
    let (mut noise, mut low, mut turn) = (d.noise(), 0.0f32, 0.0f32);
    add(&mut d.dry, 28.0, 5.9, 0.0, |t| {
        let x = t / 5.9;
        low += (noise() - low) * (0.02 + 0.6 * x * x);
        turn += 300.0 * (10.0f32).powf(x) / RATE as f32;
        (low * 0.25 + (turn.fract() * TAU).sin() * 0.05) * (0.15 + 0.85 * x)
    });
    d.drums(34.0, 46.0, true);
    for i in 0..24 {
        let at = 34.0 + i as f32 * BEAT;
        let chord = CHORDS[(i / 4) % 4];
        d.bass(at, 0.48, chord[0] - 24.0);
        if i % 4 == 0 {
            d.pad(at, 2.0, chord, 0.030, |_| 0.0);
        }
        d.hat(at + 0.375, 0.6);
        let note = TUNE[i % 8];
        add(&mut d.hall, at, 0.5, if i % 2 == 0 { -0.5 } else { 0.5 }, |t| pluck(note, 5.0)(t) * 0.05);
    }
    for i in 0..5 {
        let at = 46.2 + i as f32 * 1.13;
        d.hits.push((at, Hit::Note));
        add(&mut d.echoed, at, 0.5, -0.4, |t| pluck(TUNE[i], 12.0)(t) * 0.25);
    }
    for i in 0..3 {
        let chord = CHORDS[[0, 3, 1][i]];
        let at = 52.0 + i as f32 * 2.0;
        d.hits.push((at, Hit::Note));
        for (note, pan) in chord.into_iter().chain([chord[0] + 12.0]).zip([-0.8, 0.7, -0.3, 0.4]) {
            add(&mut d.hall, at, 1.2, pan, |t| pluck(note, 3.0)(t) * 0.07);
        }
    }
    let mut hall = d.noise();
    // Doom, 56 beats a minute: a wall of distorted fifths, a huge kick and snare.
    for i in 0..9 {
        let at = 62.2 + i as f32 * 60.0 / 56.0;
        if i % 2 == 0 {
            d.kick(at);
            d.growl(at, 2.0, [-29.0, -28.0, -24.0, -30.0, -29.0][i / 2], 0.30, 6.0);
        } else {
            d.snare(at);
        }
    }
    // A blast, 180 a minute: kicks, snares between them, a riff in sixteenths, screams, crashes.
    for i in 0..120 {
        let at = 72.0 + i as f32 / 12.0;
        if i % 4 == 0 {
            d.kick(at);
        }
        if i % 4 == 2 {
            d.snare(at);
        }
        d.growl(at, 0.075, [-17.0, -17.0, -5.0, -17.0, -16.0, -17.0, -11.0, -10.0][i % 8], 0.26, 12.0);
        if i % 16 == 0 {
            let mut noise = d.noise();
            add(&mut d.dry, at, 1.2, if i % 32 == 0 { -0.6 } else { 0.6 }, |t| noise() * 0.16 * (-t * 4.0).exp());
        }
        if i % 24 == 12 {
            add(&mut d.dry, at, 0.8, 0.3, |t| ((TAU * (900.0 * t + 700.0 * t * t)).sin() * 6.0).tanh() * 0.10 * ((0.8 - t) * 8.0).min(1.0));
        }
    }
    // Stabs: everything at once, then nothing at all.
    for (i, at) in [82.0, 82.75, 83.0, 84.0, 84.25, 84.5, 85.5, 86.5, 86.625, 86.75].into_iter().enumerate() {
        d.kick(at);
        d.growl(at, 0.16, [-17.0, -14.0, -10.0][i % 3], 0.35, 14.0);
        d.growl(at, 0.16, [7.0, 10.0, 14.0][i % 3], 0.10, 4.0);
    }
    // A lullaby, 66 a minute, hardly there.
    for i in 0..9 {
        let at = 88.3 + i as f32 * 60.0 / 66.0;
        add(&mut d.hall, at, 1.4, if i % 2 == 0 { -0.3 } else { 0.3 }, |t| pluck(TUNE[i % 8], 1.5)(t) * 0.035 * ((1.4 - t) * 5.0).min(1.0));
    }
    // The echo goes from side to side, half as loud each time.
    let after = (0.28 * RATE as f32) as usize;
    for i in after..long {
        let (l, r) = d.echoed[i - after];
        d.echoed[i] = (d.echoed[i].0 + 0.55 * r, d.echoed[i].1 + 0.55 * l);
    }
    // The hall: reflections thinning out over two seconds, others on the left than on the right.
    let taps: Vec<(usize, f32, f32)> = (0..420)
        .map(|i| {
            let t = 0.012 + 1.9 * (i as f32 / 420.0).powf(1.3);
            ((t * RATE as f32) as usize + (hall().abs() * 200.0) as usize, hall() * 0.22 * (-3.0 * t).exp(), hall() * 0.22 * (-3.0 * t).exp())
        })
        .collect();
    let mut frames = d.dry;
    for (at, f) in frames.iter_mut().enumerate() {
        let (mut l, mut r) = d.hall[at];
        for &(back, to_l, to_r) in &taps {
            let Some(from) = at.checked_sub(back) else { break };
            let (a, b) = d.hall[from];
            l += (a + b) * to_l;
            r += (a + b) * to_r;
        }
        *f = (f.0 + d.echoed[at].0 + l, f.1 + d.echoed[at].1 + r);
    }
    let silent = (59.0 * RATE as f32) as usize;
    let again = (62.0 * RATE as f32) as usize;
    let fades = RATE as usize / 2;
    for (i, f) in frames.iter_mut().enumerate().take(again).skip(silent - fades) {
        let much = (silent.saturating_sub(i)) as f32 / fades as f32;
        *f = (f.0 * much, f.1 * much);
    }
    d.hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    Tour { frames, hits: d.hits }
}

/// One line per kind of hit: how many there were, were heard, were heard for nothing, and how
/// long after the hit (ms, the middle one and the slowest tenth). `heard`: when each was counted (s).
#[cfg(any(test, feature = "testing"))]
pub fn judged(tour: &Tour, heard: &[(f32, Hit)], hit: Hit) -> (usize, usize, usize, f32, f32) {
    // (Notes among everything else, and hits in the violent parts, where a riff is all hits, are
    // not counted for or against.)
    let counts = |t: f32| t < 62.0 && (hit != Hit::Note || !(5.9..46.0).contains(&t));
    let real: Vec<f32> = tour.hits.iter().filter(|(t, h)| *h == hit && counts(*t)).map(|h| h.0).collect();
    let mut got: Vec<f32> = heard.iter().filter(|(t, h)| *h == hit && counts(*t)).map(|h| h.0).collect();
    let mut late = Vec::new();
    for t in &real {
        if let Some(i) = got.iter().position(|g| (-0.005..0.09).contains(&(g - t))) {
            late.push((got.remove(i) - t) * 1000.0);
        }
    }
    // (A snare has as much up there as a hat: that one too is no mistake.)
    if hit == Hit::Hat {
        got.retain(|g| !tour.hits.iter().any(|(t, h)| *h == Hit::Snare && (-0.005..0.05).contains(&(g - t))));
    }
    late.sort_by(f32::total_cmp);
    let at = |share: f32| late.get((late.len() as f32 * share) as usize).copied().unwrap_or(f32::NAN);
    (real.len(), late.len(), got.len(), at(0.5), at(0.9))
}

/// When what was counted (s): `heard` as of `testing::heard`.
#[cfg(any(test, feature = "testing"))]
pub fn counted(heard: &[crate::Sound]) -> Vec<(f32, Hit)> {
    let mut all = Vec::new();
    for (i, two) in heard.windows(2).enumerate() {
        let at = (i + 2) as f32 * crate::testing::EVERY as f32;
        let of = |s: &crate::Sound| [(Hit::Kick, s.beats), (Hit::Snare, s.snaps), (Hit::Hat, s.ticks), (Hit::Note, s.notes)];
        for ((hit, before), (_, now)) in of(&two[0]).into_iter().zip(of(&two[1])) {
            all.extend((before..now).map(|_| (at, hit)));
        }
    }
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{EVERY, heard};

    /// How long the right tempo was not known (share of the time from the fifth second on), and what
    /// was heard at the end (beats a minute). `octaves`: twice or half as fast is right too.
    fn tempo_missed(sounds: &[crate::Sound], bpm: f32, octaves: bool) -> (f32, f32) {
        let right = |now: f32| [1.0, 0.5, 2.0].iter().take(if octaves { 3 } else { 1 }).any(|x| (now / bpm / x - 1.0).abs() < 0.04);
        let of = |s: &crate::Sound| 60.0 / s.period;
        let after: Vec<bool> = sounds.iter().enumerate().map(|(i, s)| (i as f32 * EVERY as f32, s)).filter(|(t, _)| *t > 5.0).map(|(_, s)| !right(of(s)) || s.steady < 0.3).collect();
        (after.iter().filter(|m| **m).count() as f32 / after.len() as f32, of(sounds.last().expect("some")))
    }

    /// Run with `--nocapture` for the table.
    #[test]
    fn the_tempo_is_heard_in_every_style() {
        let styles = [Style::Four, Style::Rock, Style::Break, Style::Half, Style::Plucks, Style::Ballad, Style::Jungle, Style::Disco, Style::Dembow, Style::Shuffle, Style::Punk];
        let tempos = [66.0, 84.0, 91.7, 100.0, 116.3, 123.0, 140.0, 172.0];
        let lines: Vec<[[(f32, f32); 2]; 8]> = std::thread::scope(|on| {
            let all: Vec<_> = styles.iter().map(|&style| on.spawn(move || tempos.map(|bpm| {
                let sounds = heard(rhythm(style, bpm, 13.0));
                [false, true].map(|octaves| tempo_missed(&sounds, bpm, octaves))
            }))).collect();
            all.into_iter().map(|t| t.join().expect("heard")).collect()
        });
        println!("missed, missed even by octaves (at the end) {tempos:?}");
        for (style, line) in styles.iter().zip(&lines) {
            println!("{style:?}: {}", line.map(|[(m, end), (wrong, _)]| format!("{:3.0}% {:3.0}% ({end:.0})", m * 100.0, wrong * 100.0)).join("  "));
        }
        // (And to half a beat a minute, wherever it was heard.)
        let off = |end: f32, bpm: f32| [0.5, 1.0, 2.0].iter().map(|x| (end / x - bpm).abs()).fold(9.0, f32::min);
        let worst = lines.iter().flat_map(|line| line.iter().zip(tempos).map(|(m, bpm)| off(m[0].1, bpm))).fold(0.0, f32::max);
        println!("{worst:.2} beats a minute off at most");
        let missed = [0, 1].map(|i| lines.as_flattened().iter().filter(|m| m[i].0 > 0.1).count());
        println!("{missed:?} missed");
        // One song after the other, without a gap.
        for (from, to) in [(140.0, 82.0), (75.0, 128.0)] {
            let mut frames = rhythm(Style::Rock, from, 12.0);
            frames.extend(rhythm(Style::Four, to, 14.0));
            let sounds = heard(frames);
            let took = sounds.iter().rposition(|s| [1.0, 0.5, 2.0].iter().all(|x| (60.0 / s.period / to / x - 1.0).abs() > 0.04)).map_or(0.0, |i| i as f32 * EVERY as f32 - 12.0);
            println!("from {from} to {to}: {took:.1} s");
            assert!(took < 6.0);
        }
        // (Twice as fast at 66 and half at 172 is how people tap too, and real songs say so (`real_songs`): any other multiple is a mistake.)
        assert!(missed[0] <= 27 && missed[1] == 0 && worst < 0.5);
    }

    #[test]
    fn a_tempo_that_changes_bit_by_bit_is_followed() {
        for (from, to) in [(90.0f32, 140.0f32), (128.0, 80.0)] {
            let sounds = heard(gliding(Style::Rock, from, to, 30.0));
            // (How far off it is, in shares, by octaves; it is worked out from the last seconds.)
            let off = |t: f32| {
                let (real, found) = (from + (to - from) * t / 30.0, 60.0 / sounds[(t as f64 / EVERY) as usize].period);
                [0.5, 1.0, 2.0].iter().map(|x| (found * x / real - 1.0).abs()).fold(9.0, f32::min)
            };
            let all: Vec<f32> = (6..29).map(|t| off(t as f32)).collect();
            let mean = all.iter().sum::<f32>() / all.len() as f32;
            println!("{from} to {to}: {:.1}% off, {:.1}% at most", mean * 100.0, all.iter().fold(0.0f32, |a, &b| a.max(b)) * 100.0);
            assert!(mean < 0.07, "{all:.2?}");
        }
    }

    /// Run with `--nocapture` to read what was heard of it.
    #[test]
    fn the_tour_is_heard_as_it_is_played() {
        let tour = tour();
        let sounds = heard(tour.frames.iter().copied());
        let found = counted(&sounds);
        let mut bad = false;
        for (hit, least, wrong, late) in [(Hit::Kick, 0.98, 0.05, 15.0), (Hit::Snare, 0.9, 0.15, 25.0), (Hit::Hat, 0.95, 0.1, 12.0), (Hit::Note, 0.85, 0.3, 25.0)] {
            let (real, got, more, middle, slow) = judged(&tour, &found, hit);
            println!("{hit:?}: {got} of {real} heard, {more} for nothing, {middle:.0} ms late, slowest {slow:.0} ms");
            bad |= !(got as f32 >= least * real as f32 && more as f32 <= wrong * real as f32 && middle <= late);
        }
        for (name, two) in PASSAGES.iter().map(|p| p.0).zip(PASSAGES.windows(2)) {
            let many = |of: &[(f32, Hit)], hit| of.iter().filter(|(t, h)| *h == hit && (two[0].1..two[1].1).contains(t)).count();
            println!("{name}: {}", [Hit::Kick, Hit::Snare, Hit::Hat, Hit::Note].map(|h| format!("{h:?} {} of {}", many(&found, h), many(&tour.hits, h))).join(", "));
        }
        assert!(!bad);
        // (Fifths that rub are no kicks: there are five.)
        assert!(found.iter().filter(|(t, h)| *h == Hit::Kick && (62.0..72.0).contains(t)).count() <= 8);
        let at = |t: f32| sounds[(t as f64 / EVERY) as usize];
        let mean = |from: f32, to: f32, what: fn(&Sound) -> f32| {
            let all: Vec<f32> = sounds[(from as f64 / EVERY) as usize..(to as f64 / EVERY) as usize].iter().map(what).collect();
            all.iter().sum::<f32>() / all.len() as f32
        };
        use crate::Sound;
        assert!(at(31.5).tension > 0.2 && at(36.0).drops == at(33.0).drops + 1, "{} {}", at(31.5).tension, at(36.0).drops);
        assert!(mean(29.0, 33.0, |s| s.sweep) > 0.1);
        assert!(mean(47.0, 52.0, |s| s.echo) > 0.25 && (at(50.5).echo_after - 0.28).abs() < 0.004, "{} {}", mean(47.0, 52.0, |s| s.echo), at(50.5).echo_after);
        assert!(mean(8.0, 20.0, |s| s.echo) < 0.1);
        assert!(mean(55.0, 58.0, |s| s.tail) > mean(1.0, 6.0, |s| s.tail) + 0.2);
        let sides = [mean(22.3, 23.3, |s| s.balance), mean(24.7, 25.7, |s| s.balance)];
        // (Less than it is panned: the voice's hall is on both sides.)
        assert!(sides[0] < -0.05 && sides[1] > sides[0] + 0.08, "{sides:?}");
        assert!(mean(36.0, 45.0, |s| s.wide) > mean(7.0, 13.0, |s| s.wide) + 0.1);
        assert_eq!(at(61.5).bands, [0.0; crate::BANDS]);
    }

    /// Run by hand (`testing::each_real`): how much of the time a song's own tempo is heard, and as what else; how sure of it; its parts.
    #[test]
    #[ignore = "needs songs"]
    fn real_songs() {
        let all = crate::testing::each_real(|song| {
            let all = crate::testing::heard(song.frames.iter().copied());
            let bpm: Vec<f32> = all.iter().skip(940).map(|s| 60.0 / s.period).collect();
            let share = |by: f32| bpm.iter().filter(|b| (*b / (song.bpm * by) - 1.0).abs() < 0.03).count() as f32 / bpm.len() as f32;
            let (own, two, half) = (share(1.0), share(2.0), share(0.5));
            let mut sorted = bpm.clone();
            sorted.sort_by(f32::total_cmp);
            let jumps = bpm.windows(2).filter(|w| (w[1] / w[0] - 1.0).abs() > 0.05).count();
            let mean = |f: &dyn Fn(&crate::Sound) -> f32| all.iter().map(f).sum::<f32>() / all.len() as f32;
            let mut parts = Vec::new();
            for (i, s) in all.iter().enumerate() {
                if parts.last().is_none_or(|(_, p)| *p != s.part) { parts.push((i / 94, s.part)); }
            }
            println!("SONG {:28} {:4} own {:3.0}% x2 {:3.0}% /2 {:3.0}% | median {:5.1} jumps {:2} sure {:.2} | {:?} | {} {}", song.name, song.bpm, own * 100.0, two * 100.0, half * 100.0, sorted[sorted.len() / 2], jumps, mean(&|s| s.steady), parts, song.genre, song.feel);
            (song.bpm, own, own + two + half)
        });
        let with: Vec<_> = all.iter().filter(|a| a.0 > 0.0).collect();
        let n = with.len() as f32;
        println!("SONGS {n}: own {:.1}%, with octaves {:.1}%", with.iter().map(|a| a.1).sum::<f32>() / n * 100.0, with.iter().map(|a| a.2).sum::<f32>() / n * 100.0);
    }
}
