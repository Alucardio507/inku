//! A minute of made-up music that tries out everything `Sound` tells apart, one thing after the
//! other, with a list of what really happens when: to measure what is heard, and how soon.
//! (The `testing` feature.)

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
pub const PASSAGES: [(&str, f32); 10] = [
    ("bells, dry", 0.0),
    ("beat", 6.0),
    ("groove", 14.0),
    ("pad from side to side, voice", 22.0),
    ("riser, no bass", 28.0),
    ("drop, everything", 34.0),
    ("plucks with an echo of 0.28 s", 46.0),
    ("slow, in a hall", 52.0),
    ("silence", 59.0),
    ("end", 62.0),
];

pub struct Tour {
    /// (left, right), 48 kHz.
    pub frames: Vec<(f32, f32)>,
    /// Every hit there is (s), in order.
    pub hits: Vec<(f32, Hit)>,
}

struct Desk {
    dry: Vec<(f32, f32)>,
    echoed: Vec<(f32, f32)>,
    hall: Vec<(f32, f32)>,
    hits: Vec<(f32, Hit)>,
    seed: u32,
}

const BEAT: f32 = 0.5;
/// A minor, F, C, G: three notes each, as semitones from A4.
const CHORDS: [[f32; 3]; 4] = [[-12.0, -9.0, -5.0], [-16.0, -12.0, -9.0], [-21.0, -17.0, -14.0], [-14.0, -10.0, -7.0]];
const TUNE: [f32; 8] = [7.0, 5.0, 3.0, 7.0, 10.0, 8.0, 7.0, 3.0];

fn hz(semitones: f32) -> f32 {
    440.0 * (semitones / 12.0).exp2()
}

/// Adds `seconds` of `sound` (by its own time) at `at`, `pan` -1 (left) .. 1.
fn add(to: &mut [(f32, f32)], at: f32, seconds: f32, pan: f32, mut sound: impl FnMut(f32) -> f32) {
    let from = (at * RATE as f32) as usize;
    let many = (seconds * RATE as f32) as usize;
    for (i, (l, r)) in to.iter_mut().skip(from).take(many).enumerate() {
        let v = sound(i as f32 / RATE as f32);
        *l += v * (1.0 - pan).min(1.0);
        *r += v * (1.0 + pan).min(1.0);
    }
}

fn pluck(note: f32, fades: f32) -> impl Fn(f32) -> f32 {
    move |t| (1..6).map(|k| (TAU * hz(note) * k as f32 * t).sin() * (-t * (fades + k as f32)).exp() / k as f32).sum::<f32>() * (t * 400.0).min(1.0)
}

impl Desk {
    fn noise(&mut self) -> impl FnMut() -> f32 + use<> {
        self.seed = self.seed.wrapping_add(77_777);
        let mut seed = self.seed;
        move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed as i32 as f32 / i32::MAX as f32
        }
    }

    fn kick(&mut self, at: f32) {
        self.hits.push((at, Hit::Kick));
        add(&mut self.dry, at, 0.4, 0.0, |t| (TAU * (48.0 * t + 6.0 * (1.0 - (-t * 30.0).exp()))).sin() * (-t * 11.0).exp() * 0.6);
    }

    fn snare(&mut self, at: f32) {
        self.hits.push((at, Hit::Snare));
        let mut noise = self.noise();
        add(&mut self.dry, at, 0.25, 0.0, |t| (noise() * 0.22 + (TAU * 190.0 * t).sin() * 0.12) * (-t * 20.0).exp());
    }

    fn hat(&mut self, at: f32, pan: f32) {
        self.hits.push((at, Hit::Hat));
        let (mut noise, mut last) = (self.noise(), 0.0);
        add(&mut self.dry, at, 0.07, pan, |t| {
            let v = noise();
            let high = v - std::mem::replace(&mut last, v);
            high * 0.07 * (-t * 60.0).exp()
        });
    }

    fn bass(&mut self, at: f32, seconds: f32, note: f32) {
        add(&mut self.dry, at, seconds, 0.0, |t| ((TAU * hz(note) * t).sin() + 0.3 * (TAU * hz(note) * 2.0 * t).sin()) * 0.16 * (t * 60.0).min(1.0) * ((seconds - t) * 25.0).clamp(0.0, 1.0));
    }

    fn pad(&mut self, at: f32, seconds: f32, chord: [f32; 3], loud: f32, pan: impl Fn(f32) -> f32) {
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
    // The echo goes from side to side, half as loud each time.
    let after = (0.28 * RATE as f32) as usize;
    for i in after..long {
        let (l, r) = d.echoed[i - after];
        d.echoed[i] = (d.echoed[i].0 + 0.55 * r, d.echoed[i].1 + 0.55 * l);
    }
    // The hall: reflections thinning out over two seconds, others on the left than on the right.
    let mut noise = d.noise();
    let taps: Vec<(usize, f32, f32)> = (0..420)
        .map(|i| {
            let t = 0.012 + 1.9 * (i as f32 / 420.0).powf(1.3);
            ((t * RATE as f32) as usize + (noise().abs() * 200.0) as usize, noise() * 0.22 * (-3.0 * t).exp(), noise() * 0.22 * (-3.0 * t).exp())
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
    let fades = RATE as usize / 2;
    for (i, f) in frames.iter_mut().enumerate().skip(silent - fades) {
        let much = (silent.saturating_sub(i)) as f32 / fades as f32;
        *f = (f.0 * much, f.1 * much);
    }
    d.hits.sort_by(|a, b| a.0.total_cmp(&b.0));
    Tour { frames, hits: d.hits }
}

/// One line per kind of hit: how many there were, were heard, were heard for nothing, and how
/// long after the hit (ms, the middle one and the slowest tenth). `heard`: when each was counted (s).
pub fn judged(tour: &Tour, heard: &[(f32, Hit)], hit: Hit) -> (usize, usize, usize, f32, f32) {
    // (Notes between 34 and 46 s are part of everything else: not counted for or against.)
    let counts = |t: f32| hit != Hit::Note || !(5.9..46.0).contains(&t);
    let real: Vec<f32> = tour.hits.iter().filter(|(t, h)| *h == hit && counts(*t)).map(|h| h.0).collect();
    let mut got: Vec<f32> = heard.iter().filter(|(t, h)| *h == hit && counts(*t)).map(|h| h.0).collect();
    let mut late = Vec::new();
    for t in &real {
        if let Some(i) = got.iter().position(|g| (-0.005..0.09).contains(&(g - t))) {
            late.push((got.remove(i) - t) * 1000.0);
        }
    }
    late.sort_by(f32::total_cmp);
    let at = |share: f32| late.get((late.len() as f32 * share) as usize).copied().unwrap_or(f32::NAN);
    (real.len(), late.len(), got.len(), at(0.5), at(0.9))
}

/// When what was counted (s): `heard` as of `testing::heard`.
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

    /// Run with `--nocapture` to read what was heard of it.
    #[test]
    fn the_tour_is_heard_as_it_is_played() {
        let tour = tour();
        let sounds = heard(tour.frames.iter().copied());
        let found = counted(&sounds);
        let mut bad = false;
        for (hit, least, wrong, late) in [(Hit::Kick, 0.95, 0.1, 15.0), (Hit::Snare, 0.9, 0.15, 25.0), (Hit::Hat, 0.45, 0.3, 25.0), (Hit::Note, 0.85, 0.3, 25.0)] {
            let (real, got, more, middle, slow) = judged(&tour, &found, hit);
            println!("{hit:?}: {got} of {real} heard, {more} for nothing, {middle:.0} ms late, slowest {slow:.0} ms");
            bad |= !(got as f32 >= least * real as f32 && more as f32 <= wrong * real as f32 && middle <= late);
        }
        for (name, two) in PASSAGES.iter().map(|p| p.0).zip(PASSAGES.windows(2)) {
            let many = |of: &[(f32, Hit)], hit| of.iter().filter(|(t, h)| *h == hit && (two[0].1..two[1].1).contains(t)).count();
            println!("{name}: {}", [Hit::Kick, Hit::Snare, Hit::Hat, Hit::Note].map(|h| format!("{h:?} {} of {}", many(&found, h), many(&tour.hits, h))).join(", "));
        }
        assert!(!bad);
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
}
