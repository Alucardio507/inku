//! How the music feels rather than what strikes in it: its scale, major or minor, how much its notes rub,
//! when the chord changes, whether it is played in hits or in long tones, how wide it is, whether
//! it swells, when it holds its breath, and when it goes insane.

use crate::Sound;
use crate::analysis::FLOOR;

/// How well each note of the scale fits a major and a minor key, from its root up by semitones
/// (Krumhansl and Kessler's listening tests).
const MAJOR: [f32; 12] = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88];
const MINOR: [f32; 12] = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17];

/// The least time between two changes of chord (s).
const CHORD_GAP: f32 = 0.35;
/// A gap in the music is a held breath from this long on, and no longer one after `OVER` (s).
const BREATH: f32 = 0.07;
const OVER: f32 = 2.5;
/// Another scale has to fit better for this long before it is the song's (s), and the notes of
/// so many seconds count for it.
const RIVAL: f32 = 5.0;
const SCALE: f32 = 40.0;

pub(crate) struct Mood {
    /// The notes of the last seconds, by fifths; those of the chord playing, and the time since
    /// it came.
    key: [f32; 12],
    chord: [f32; 12],
    since_chord: f32,
    off_chord: f32,
    /// The notes of the whole song so far, for how long they have been heard, the silence since,
    /// and for how long another scale has fitted better (s).
    song: [f32; 12],
    heard_for: f32,
    no_notes: f32,
    rival: f32,
    /// The melody's note, eased, and how far it swings around that.
    note: f32,
    swing: f32,
    /// How much of the loudness comes in rises, and the loudness itself.
    rises: f32,
    loud: f32,
    /// Loudness (mean square) over a moment, a breath and a phrase.
    moment: f32,
    short: f32,
    phrase: f32,
    quiet_for: f32,
    /// Loudness over a second (the spikes stand out from it), and the hits counted so far.
    second: f32,
    hits: u32,
    /// Energy of what both sides share and of what they do not.
    mid: f32,
    side: f32,
}

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

/// How alike two sets of notes are, -1..1, whatever their loudness.
fn alike(a: impl Iterator<Item = f32> + Clone, b: impl Iterator<Item = f32> + Clone) -> f32 {
    let mean = |x: &mut dyn Iterator<Item = f32>| x.sum::<f32>() / 12.0;
    let (ma, mb) = (mean(&mut a.clone()), mean(&mut b.clone()));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma) * (x - ma);
        bb += (y - mb) * (y - mb);
    }
    ab / (aa * bb).sqrt().max(1e-9)
}

impl Mood {
    pub(crate) fn new() -> Mood {
        Mood {
            key: [0.0; 12],
            chord: [0.0; 12],
            since_chord: 0.0,
            off_chord: 0.0,
            song: [0.0; 12],
            heard_for: 0.0,
            no_notes: 0.0,
            rival: 0.0,
            note: 0.0,
            swing: 0.0,
            rises: 0.0,
            loud: 0.0,
            moment: 0.0,
            short: 0.0,
            phrase: 0.0,
            quiet_for: 0.0,
            second: 0.0,
            hits: 0,
            mid: 0.0,
            side: 0.0,
        }
    }

    /// The notes sounding now, `dt` after the last ones: how much of each, by fifths (all 0: none
    /// is clear), and the melody's note in semitones.
    pub(crate) fn notes(&mut self, dt: f32, heard: &[f32; 12], note: f32, sound: &mut Sound) {
        let most = heard.iter().fold(0.0f32, |a, &b| a.max(b));
        self.since_chord += dt;
        for (b, now) in sound.notes_now.iter_mut().enumerate() {
            let goal = if most > 0.0 { heard[b] / most * sound.level.sqrt() } else { 0.0 };
            ease(now, goal, dt, if goal > *now { 0.08 } else { 0.35 });
            if *now < 1e-3 {
                *now = 0.0;
            }
            ease(&mut self.key[b], if most > 0.0 { heard[b] / most } else { 0.0 }, dt, 5.0);
        }
        // Major or minor: the key that fits best of each kind, one against the other.
        // (Seven fifths up is a semitone.)
        let fit = |scale: &[f32; 12], root: usize| alike((0..12).map(|s| self.key[(root + s * 7) % 12]), scale.iter().copied());
        let best = |scale: &[f32; 12]| (0..12).map(|r| fit(scale, r)).fold(-1.0f32, f32::max);
        let there = self.key.iter().fold(0.0f32, |a, &b| a.max(b));
        let mode = if there > 0.02 { ((best(&MAJOR) - best(&MINOR)) * 7.0).clamp(-1.0, 1.0) } else { 0.0 };
        ease(&mut sound.mode, mode, dt, 2.0);
        self.scale(dt, heard, most, sound);
        // Rubbing: semitones most, then the tritone, whole tones a little.
        let (mut rub, mut pairs) = (0.0, 0.0);
        for a in 0..12 {
            for b in a + 1..12 {
                let both = heard[a] * heard[b];
                pairs += both;
                rub += both * [0.0, 0.0, 0.3, 0.0, 0.0, 1.0, 0.7, 1.0, 0.0, 0.0, 0.3, 0.0][b - a];
            }
        }
        ease(&mut sound.rub, if pairs > 0.0 { (1.6 * rub / pairs).min(1.0) } else { 0.0 }, dt, 0.3);
        // Another chord: other notes than the last one's, for a moment.
        if most > 0.0 {
            if alike(sound.notes_now.iter().copied(), self.chord.iter().copied()) < 0.6 {
                self.off_chord += dt;
            } else {
                self.off_chord = 0.0;
                for (c, n) in self.chord.iter_mut().zip(&sound.notes_now) {
                    ease(c, *n, dt, 2.5); // (slowly, or it would go along with a change)
                }
            }
            if self.off_chord > 0.08 && self.since_chord > CHORD_GAP {
                sound.chords += 1;
                self.chord = sound.notes_now;
                (self.off_chord, self.since_chord) = (0.0, 0.0);
            }
        }
        // Vibrato: the melody swinging around the note it holds.
        if sound.held > 0.25 && (note - self.note).abs() < 1.5 {
            ease(&mut self.swing, (note - self.note).abs(), dt, 0.25);
            ease(&mut self.note, note, dt, 0.3);
        } else {
            self.note = note;
            ease(&mut self.swing, 0.0, dt, 0.15);
        }
        sound.vibrato = ((self.swing - 0.04) / 0.25).clamp(0.0, 1.0);
    }

    /// The scale the song is in: the seven notes that fit all it has played so far.
    fn scale(&mut self, dt: f32, heard: &[f32; 12], most: f32, sound: &mut Sound) {
        if most <= 0.0 {
            self.no_notes += dt;
            return;
        }
        if self.no_notes > 1.5 {
            // (Another song, perhaps: its first notes soon count for more than the last one's many.)
            self.heard_for = self.heard_for.min(3.0);
        }
        self.no_notes = 0.0;
        self.heard_for += dt;
        for (song, note) in self.song.iter_mut().zip(heard) {
            ease(song, note / most, dt, self.heard_for.clamp(0.5, SCALE));
        }
        // (A minor key's root is three fifths up from its major's.)
        let fits: [f32; 12] = std::array::from_fn(|place| {
            let fit = |scale: &[f32; 12], root: usize| alike((0..12).map(|s| self.song[(root + s * 7) % 12]), scale.iter().copied());
            fit(&MAJOR, place).max(fit(&MINOR, place + 3))
        });
        let best = (0..12).max_by(|&a, &b| fits[a].total_cmp(&fits[b])).expect("twelve");
        let now = usize::from(sound.scale);
        self.rival = if best != now && fits[best] > fits[now] + 0.03 { self.rival + dt } else { 0.0 };
        if self.rival > RIVAL.min(0.4 * self.heard_for) {
            sound.scale = best as u8;
            self.rival = 0.0;
        }
        ease(&mut sound.scale_sure, super::ramp(0.35, 0.7, fits[usize::from(sound.scale)]) * super::ramp(0.5, 3.0, self.heard_for), dt, 1.0);
    }

    /// One look on: the energy of the middle and of the sides, and how each range rose.
    pub(crate) fn motion(&mut self, dt: f32, mid: f32, side: f32, rise: f32, loud: f32, sound: &mut Sound) {
        ease(&mut self.mid, mid, dt, 1.0);
        ease(&mut self.side, side, dt, 1.0);
        let both = self.mid + self.side;
        sound.wide = if both > FLOOR * FLOOR { (2.0 * self.side / both).min(1.0).sqrt() } else { 0.0 };
        ease(&mut self.rises, rise, dt, 1.5);
        ease(&mut self.loud, loud, dt, 1.5);
        sound.punch = if self.loud > 1e-3 { ((self.rises / self.loud - 0.03) * 9.0).clamp(0.0, 1.0) } else { 0.0 };
        let all = mid + side;
        ease(&mut self.moment, all, dt, 0.015);
        // (-48 dB and less is nothing, -10 dB all there is: most loud music sits there.)
        let volume = ((10.0 * self.moment.max(1e-9).log10() + 48.0) / 38.0).clamp(0.0, 1.0);
        let tau = if volume > sound.volume { 0.02 } else { 0.25 };
        ease(&mut sound.volume, volume, dt, tau);
        let jump = (self.moment / self.second.max(FLOOR * FLOOR)).max(1e-3).log2();
        let spike = ((jump - 1.0) / 2.5).clamp(0.0, 1.0) * volume;
        sound.spike = spike.max(sound.spike * (-dt / 0.09).exp());
        ease(&mut self.second, all, dt, 0.8);
        let hits = sound.beats + sound.snaps + sound.ticks + sound.notes;
        ease(&mut sound.rush, hits.wrapping_sub(self.hits) as f32 / dt, dt, 0.7);
        self.hits = hits;
        let harsh = (0.6 * sound.rough + 0.4 * sound.rub + 0.3 * sound.bright).min(1.0);
        let frenzy = super::ramp(0.55, 0.95, sound.volume) * (0.65 * (sound.rush / 11.0).min(1.0) + 0.6 * harsh).min(1.0);
        let tau = if frenzy > sound.frenzy { 0.25 } else { 0.9 };
        ease(&mut sound.frenzy, frenzy, dt, tau);
        // Swelling or dying away: this moment's loudness against the phrase's, by octaves.
        ease(&mut self.short, all, dt, 0.7);
        ease(&mut self.phrase, all, dt, 5.0);
        let there = self.phrase > FLOOR * FLOOR;
        let swell = if there { (0.35 * (self.short.max(1e-9) / self.phrase).log2()).clamp(-1.0, 1.0) } else { 0.0 };
        ease(&mut sound.swell, swell, dt, 0.5);
        // A held breath: next to nothing, right after there was much.
        self.quiet_for = if self.moment < 0.004 * self.phrase { self.quiet_for + dt } else { 0.0 };
        sound.breath = there && (BREATH..OVER).contains(&self.quiet_for);
    }
}

#[cfg(test)]
mod tests {
    use crate::analysis::{Analyser, RATE};
    use std::f32::consts::TAU;

    fn hz(semitones: f32) -> f32 {
        440.0 * (semitones / 12.0).exp2()
    }

    /// Notes (semitones from A4) sounding together, each with a few overtones, as instruments have.
    fn chord(notes: &[f32], seconds: f32) -> Vec<(f32, f32)> {
        (0..(RATE as f32 * seconds) as usize)
            .map(|i| {
                let t = i as f32 / RATE as f32;
                let v: f32 = notes.iter().map(|n| (1..4).map(|k| (TAU * hz(*n) * k as f32 * t).sin() / (k * k) as f32).sum::<f32>()).sum();
                (v * 0.08, v * 0.08)
            })
            .collect()
    }

    #[test]
    fn major_is_told_from_minor_and_clashes_from_concord() {
        // C, F, G, C and A minor, D minor, E minor, A minor: the same seven notes.
        let song = |chords: [[f32; 3]; 4]| {
            let mut a = Analyser::new();
            chords.iter().cycle().take(8).filter_map(|c| a.push(chord(c, 1.0))).last().unwrap()
        };
        let major = song([[-9.0, -5.0, -2.0], [-4.0, 0.0, 3.0], [-2.0, 2.0, 5.0], [-9.0, -5.0, -2.0]]);
        let minor = song([[0.0, 3.0, 7.0], [-7.0, -4.0, 0.0], [-5.0, -2.0, 2.0], [0.0, 3.0, 7.0]]);
        assert!(major.mode > 0.15 && minor.mode < -0.15, "{} {}", major.mode, minor.mode);
        let sweet = Analyser::new().push(chord(&[-9.0, -5.0, -2.0], 2.0)).unwrap().rub;
        let sour = Analyser::new().push(chord(&[-9.0, -8.0, -2.0, -3.0], 2.0)).unwrap().rub;
        assert!(sour > sweet + 0.25, "{sweet} {sour}");
    }

    /// The same song has the same scale from wherever it is heard, a semitone up it has another,
    /// and one strange chord does not change it.
    #[test]
    fn a_song_keeps_its_scale() {
        let scale = |up: f32, from: usize, strange: bool| {
            let mut a = Analyser::new();
            let chords = [[-9.0, -5.0, -2.0], [0.0, 3.0, 7.0], [-4.0, 0.0, 3.0], [-2.0, 2.0, 5.0]];
            for i in 0..12 {
                a.push(chord(&chords[(from + i) % 4].map(|n| n + up), 1.0));
            }
            if strange {
                a.push(chord(&[-8.0, -4.0, -1.0], 1.5));
            }
            let s = a.push(chord(&chords[from].map(|n| n + up), 0.5)).unwrap();
            assert!(s.scale_sure > 0.5, "{}", s.scale_sure);
            s.scale
        };
        // (C is nine fifths up from A, round the circle.)
        assert_eq!([scale(0.0, 0, false), scale(0.0, 2, false), scale(0.0, 1, true)], [9; 3]);
        assert_eq!([scale(1.0, 0, false), scale(5.0, 3, false)], [4, 8]);
    }

    #[test]
    fn a_new_chord_counts_once_and_a_held_one_does_not() {
        let mut a = Analyser::new();
        let first = a.push(chord(&[-9.0, -5.0, -2.0], 3.0)).unwrap().chords;
        assert_eq!(a.push(chord(&[-9.0, -5.0, -2.0], 3.0)).unwrap().chords, first);
        let next = a.push(chord(&[-10.0, -7.0, -3.0], 2.0)).unwrap().chords;
        assert_eq!(next, first + 1);
    }

    #[test]
    fn vibrato_is_heard_and_a_still_note_has_none() {
        let tone = |depth: f32| {
            let mut phase = 0.0f32;
            (0..RATE * 3).map(move |i| {
                let bend = depth * (TAU * 5.0 * i as f32 / RATE as f32).sin();
                phase = (phase + TAU * hz(bend) / RATE as f32) % TAU;
                (phase.sin() * 0.3, phase.sin() * 0.3)
            })
        };
        let still = Analyser::new().push(tone(0.0)).unwrap().vibrato;
        let singing = Analyser::new().push(tone(0.6)).unwrap().vibrato;
        assert!(still < 0.05 && singing > 0.3, "{still} {singing}");
    }

    #[test]
    fn hits_punch_and_long_tones_do_not() {
        let beat = Analyser::new().push(crate::demo::beat().take(RATE as usize * 6)).unwrap().punch;
        let pad = Analyser::new().push(chord(&[-9.0, -5.0, -2.0], 6.0)).unwrap().punch;
        assert!(beat > pad + 0.3 && pad < 0.2, "{beat} {pad}");
    }

    #[test]
    fn a_gap_is_a_held_breath_until_it_is_the_end() {
        let mut a = Analyser::new();
        assert!(!a.push(chord(&[0.0, 4.0, 7.0], 4.0)).unwrap().breath);
        let gap = |seconds: f32| vec![(0.0, 0.0); (RATE as f32 * seconds) as usize];
        assert!(a.push(gap(0.4)).unwrap().breath);
        assert!(!a.push(chord(&[0.0, 4.0, 7.0], 0.5)).unwrap().breath);
        assert!(!a.push(gap(4.0)).unwrap().breath);
    }

    #[test]
    fn insane_is_loud_dense_and_harsh_and_volume_is_real() {
        let mut seed = 1u32;
        let mut noise = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed as i32 as f32 / i32::MAX as f32
        };
        // Sixteen bursts of noise a second over a loud low tone.
        let mut wild = |loud: f32| {
            (0..RATE as usize * 4).map(|i| {
                let t = i as f32 / RATE as f32;
                let v = loud * ((TAU * 55.0 * t).sin() * 0.4 + noise() * 0.6 * (-(t * 16.0).fract() * 4.0).exp());
                (v, v)
            }).collect::<Vec<_>>()
        };
        let insane = Analyser::new().push(wild(1.0)).unwrap();
        let faint = Analyser::new().push(wild(0.02)).unwrap();
        let pad = Analyser::new().push(chord(&[-9.0, -5.0, -2.0], 4.0)).unwrap();
        assert!(insane.frenzy > 0.5 && faint.frenzy < 0.05 && pad.frenzy < 0.3, "{} {} {}", insane.frenzy, faint.frenzy, pad.frenzy);
        assert!(insane.volume > 0.8 && faint.volume < 0.4, "{} {}", insane.volume, faint.volume);
    }

    #[test]
    fn a_bang_is_a_spike_and_what_goes_on_is_not() {
        let mut a = Analyser::new();
        let tone = |loud: f32, seconds: f32| (0..(RATE as f32 * seconds) as usize).map(move |i| (TAU * 300.0 * i as f32 / RATE as f32).sin() * loud).map(|v| (v, v));
        assert!(a.push(tone(0.05, 3.0)).unwrap().spike < 0.05);
        assert!(a.push(tone(0.6, 0.06)).unwrap().spike > 0.5);
        assert!(a.push(tone(0.6, 2.0)).unwrap().spike < 0.05);
    }

    #[test]
    fn getting_louder_swells_and_two_sides_are_wide() {
        let mut a = Analyser::new();
        let tone = |i: usize, f: f32| (TAU * f * i as f32 / RATE as f32).sin();
        let up = a.push((0..RATE as usize * 6).map(|i| (tone(i, 300.0) * i as f32 * 1e-6, tone(i, 300.0) * i as f32 * 1e-6))).unwrap();
        assert!(up.swell > 0.15 && up.wide < 0.05, "{} {}", up.swell, up.wide);
        let down = a.push((0..RATE as usize * 3).map(|i| (tone(i, 300.0) * 0.02, tone(i, 407.0) * 0.02))).unwrap();
        assert!(down.swell < -0.3, "{}", down.swell);
        let wide = Analyser::new().push((0..RATE as usize * 2).map(|i| (tone(i, 300.0) * 0.1, tone(i, 407.0) * 0.1))).unwrap().wide;
        assert!(wide > 0.6, "{wide}");
    }
}
