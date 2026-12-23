//! Made-up songs, every one of them mastered loud, from a drone to a blast: to tell what is only loud from
//! what is angry, and to try a picture out (`Take`).

use crate::analysis::RATE;
use crate::tour::{CHORDS, Desk, TUNE, add, pluck};
use std::f32::consts::TAU;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Long soft chords, nothing struck.
    Ambient,
    /// A piano alone.
    Piano,
    /// Slow swung drums, soft and dull, under warm chords.
    Lofi,
    /// Singing over a slow beat.
    Ballad,
    Pop,
    /// A kick on every beat, plucks in sixteenths.
    House,
    /// Distorted guitars, crashes, quick drums.
    Metal,
    /// A distorted kick on every beat at 160, a screaming lead.
    Hardstyle,
}

#[cfg(any(test, feature = "testing"))]
pub const KINDS: [Kind; 8] = [Kind::Ambient, Kind::Piano, Kind::Lofi, Kind::Ballad, Kind::Pop, Kind::House, Kind::Metal, Kind::Hardstyle];

impl Kind {
    /// Beats a minute.
    pub fn bpm(self) -> f32 {
        match self {
            Kind::Ambient => 60.0,
            Kind::Piano => 72.0,
            Kind::Lofi => 78.0,
            Kind::Ballad => 70.0,
            Kind::Pop => 112.0,
            Kind::House => 126.0,
            Kind::Metal => 180.0,
            Kind::Hardstyle => 158.0,
        }
    }
}

/// `seconds` of one, as loud as records are (about -11 dB on the whole).
pub fn song(kind: Kind, seconds: f32) -> Vec<(f32, f32)> {
    let silence = vec![(0.0f32, 0.0f32); (seconds * RATE as f32) as usize];
    let mut d = Desk { dry: silence, echoed: Vec::new(), hall: Vec::new(), hits: Vec::new(), seed: 3 };
    let step = 15.0 / kind.bpm();
    for i in 0..(seconds / step) as usize {
        // (Swung, where it is.)
        let at = i as f32 * step + if kind == Kind::Lofi && i % 2 == 1 { 0.3 * step } else { 0.0 };
        let (here, bar) = (i % 16, i / 16);
        let chord = CHORDS[bar % 4];
        let note = chord[(i / 2) % 3];
        match kind {
            Kind::Ambient => {
                if here == 0 {
                    d.pad(at, 18.0 * step, chord, 0.05, |_| 0.0);
                    d.bass(at, 16.0 * step, chord[0] - 24.0);
                }
            }
            Kind::Piano => {
                if here % 2 == 0 {
                    let up = if here % 8 == 0 { 0.0 } else { 12.0 };
                    add(&mut d.dry, at, 1.6, 0.2, |t| pluck(note + up, 2.0)(t) * 0.12 * ((1.6 - t) * 5.0).min(1.0));
                }
            }
            Kind::Lofi => {
                if [0, 7, 10].contains(&here) {
                    d.kick(at);
                }
                if here % 8 == 4 {
                    soft_snare(&mut d, at);
                }
                if here % 2 == 0 {
                    d.hat(at, 0.2);
                }
                if here == 0 {
                    d.pad(at, 16.0 * step, chord, 0.035, |_| 0.0);
                    d.bass(at, 7.0 * step, chord[0] - 24.0);
                }
                if here % 4 == 2 {
                    add(&mut d.dry, at, 1.0, -0.3, |t| pluck(note, 3.0)(t) * 0.10 * ((1.0 - t) * 5.0).min(1.0));
                }
            }
            Kind::Ballad => {
                if [0, 10].contains(&here) {
                    d.kick(at);
                }
                if here % 8 == 4 {
                    soft_snare(&mut d, at);
                }
                if here == 0 {
                    d.pad(at, 16.0 * step, chord, 0.03, |_| 0.0);
                    d.bass(at, 15.0 * step, chord[0] - 24.0);
                }
                if here % 8 == 0 {
                    let tune = TUNE[(i / 8) % 8];
                    add(&mut d.dry, at, 7.5 * step, 0.0, |t| voice(tune, t) * 0.14 * (t * 10.0).min(1.0) * ((7.5 * step - t) * 8.0).clamp(0.0, 1.0));
                }
            }
            Kind::Pop | Kind::House => {
                let kick = if kind == Kind::House { here % 4 == 0 } else { [0, 6, 8].contains(&here) };
                if kick {
                    d.kick(at);
                }
                if here % 8 == 4 {
                    d.snare(at);
                }
                if here % 2 == 0 {
                    d.hat(at, if here % 4 == 0 { -0.4 } else { 0.4 });
                }
                if here % 4 == 2 {
                    d.bass(at, 2.0 * step, chord[0] - 24.0);
                }
                if here == 0 {
                    d.pad(at, 16.0 * step, chord, 0.02, |_| 0.0);
                }
                if kind == Kind::House || here % 2 == 0 {
                    let note = chord[i % 3] + 12.0;
                    add(&mut d.dry, at, 0.2, 0.0, |t| pluck(note, 9.0)(t) * 0.09 * ((0.2 - t) * 30.0).min(1.0));
                }
            }
            Kind::Metal => {
                if here % 2 == 0 {
                    d.kick(at);
                }
                if here % 8 == 4 {
                    d.snare(at);
                    d.snare(at);
                }
                d.growl(at, 0.9 * step, [-17.0, -17.0, -5.0, -17.0, -16.0, -17.0, -11.0, -10.0][i % 8], 0.30, 12.0);
                if here % 4 == 0 {
                    let mut noise = d.noise();
                    add(&mut d.dry, at, 0.8, if here % 8 == 0 { -0.6 } else { 0.6 }, |t| noise() * 0.18 * (-t * 5.0).exp());
                }
            }
            Kind::Hardstyle => {
                if here % 4 == 0 {
                    d.kick(at);
                    add(&mut d.dry, at, 3.6 * step, 0.0, |t| ((TAU * (52.0 * t + 9.0 * (1.0 - (-t * 25.0).exp()))).sin() * 14.0).tanh() * 0.45 * ((3.6 * step - t) * 30.0).clamp(0.0, 1.0));
                }
                if here % 4 == 2 {
                    d.snare(at);
                }
                if here % 2 == 0 {
                    d.growl(at, 1.8 * step, TUNE[(i / 2) % 8], 0.16, 5.0);
                    d.hat(at + step, 0.3);
                }
            }
        }
    }
    let all = d.dry.iter().map(|(l, r)| l * l + r * r).sum::<f32>() / (2 * d.dry.len()) as f32;
    let gain = 0.28 / all.sqrt().max(1e-6);
    // (Held at the top as a record is.)
    let held = |v: f32| { let v = v * gain; if v.abs() < 0.6 { v } else { v.signum() * (0.6 + 0.4 * ((v.abs() - 0.6) / 0.4).tanh()) } };
    d.dry.iter().map(|&(l, r)| (held(l), held(r))).collect()
}

/// A snare played softly behind a cloth.
fn soft_snare(d: &mut Desk, at: f32) {
    let (mut noise, mut low) = (d.noise(), 0.0f32);
    add(&mut d.dry, at, 0.3, 0.0, |t| {
        low += (noise() - low) * 0.25;
        (low * 0.25 + (TAU * 180.0 * t).sin() * 0.08) * (-t * 16.0).exp()
    });
}

/// A sung note: overtones that thin out, a slow vibrato.
fn voice(note: f32, t: f32) -> f32 {
    let hz = 440.0 * (note / 12.0).exp2();
    let phase = TAU * (hz * t + 0.6 * (TAU * 5.0 * t).sin() * t.min(1.0));
    (1..6).map(|k| (phase * k as f32).sin() / (k * k) as f32).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Twice or half as fast is right too. (Ambient has no beat to hear.) At any loudness, and with noise under it.
    #[test]
    fn every_song_has_its_tempo() {
        std::thread::scope(|on| {
            for kind in KINDS.into_iter().filter(|&k| k != Kind::Ambient) {
                on.spawn(move || {
                    for (gain, hiss) in [(1.0, 0.0), (0.04, 0.0), (0.7, 0.02)] {
                        let mut seed = 5u32;
                        let mut noise = || { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); seed as i32 as f32 / i32::MAX as f32 * hiss };
                        let all = crate::testing::heard(song(kind, 14.0).into_iter().map(|(l, r)| (l * gain + noise(), r * gain + noise())));
                        for s in &all[all.len() / 2..] {
                            let off = [0.5, 1.0, 2.0].iter().map(|x| (60.0 / s.period / x / kind.bpm() - 1.0).abs()).fold(9.0, f32::min);
                            assert!(off < 0.01, "{kind:?} at {gain}, hiss {hiss}: {:.1} for {}", 60.0 / s.period, kind.bpm());
                        }
                    }
                });
            }
        });
    }

    /// Run with `--nocapture` to read what each is heard as.
    #[test]
    fn how_loud_songs_are_heard() {
        for kind in KINDS {
            let all = crate::testing::heard(song(kind, 24.0));
            let late = &all[all.len() / 2..];
            let of = |f: fn(&crate::Sound) -> f32| late.iter().map(f).sum::<f32>() / late.len() as f32;
            println!("{kind:?}: volume {:.2} punch {:.2} rush {:.1} frenzy {:.2} rough {:.2} bright {:.2} rub {:.2} clear {:.2} steady {:.2} bpm {:.0} wide {:.2} bass_held {:.2} HARSH {:.2}", of(|s| s.volume), of(|s| s.punch), of(|s| s.rush), of(|s| s.frenzy), of(|s| s.rough), of(|s| s.bright), of(|s| s.rub), of(|s| s.clear), of(|s| s.steady), of(|s| 60.0 / s.period), of(|s| s.wide), of(|s| s.bass_held), of(|s| s.harsh));
        }
    }
}
