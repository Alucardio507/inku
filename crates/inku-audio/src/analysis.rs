//! From samples to `Sound`: loudness by pitch range against how loud it has been lately, beats
//! as sudden rises of the low end, and the stereo balance.

use crate::fft::Fft;
use crate::{BANDS, Sound};

pub(crate) const RATE: u32 = 48_000;
/// Frames looked at together (43 ms: enough to tell low notes apart).
const WINDOW: usize = 2048;
/// Frames between two looks (about 94 a second).
pub(crate) const HOP: usize = 512;
/// The pitch ranges' limits (Hz).
const LIMITS: [f32; BANDS + 1] = [30.0, 70.0, 150.0, 320.0, 700.0, 1500.0, 3200.0, 7000.0, 16_000.0];
/// Quieter than this (amplitude) is silence, whatever came before.
const FLOOR: f32 = 1e-4;
/// The least time between two beats (s).
const BEAT_GAP: f32 = 0.2;

/// How much of a value is left after one hop when it fades over `tau` seconds.
fn fade(tau: f32) -> f32 {
    (-(HOP as f32) / RATE as f32 / tau).exp()
}

pub(crate) struct Analyser {
    fft: Fft,
    shape: Vec<f32>,
    /// The last `WINDOW` frames (left, right), oldest at `at`, and how many are new since the last look.
    recent: Vec<(f32, f32)>,
    at: usize,
    fresh: usize,
    work: Vec<(f32, f32)>,
    /// The loudest each range has been lately (it fades over seconds).
    peaks: [f32; BANDS],
    /// Two one-pole low passes in a row (the beat's part of the sound), and the energy they let
    /// through: in this hop so far, in the last one, and on average.
    low: [f32; 2],
    low_now: f32,
    low_last: f32,
    low_mean: f32,
    since_beat: f32,
    sound: Sound,
}

impl Analyser {
    pub(crate) fn new() -> Analyser {
        Analyser {
            fft: Fft::new(WINDOW),
            shape: (0..WINDOW).map(|i| 0.5 - 0.5 * (i as f32 / WINDOW as f32 * std::f32::consts::TAU).cos()).collect(),
            recent: vec![(0.0, 0.0); WINDOW],
            at: 0,
            fresh: 0,
            work: vec![(0.0, 0.0); WINDOW],
            peaks: [0.0; BANDS],
            low: [0.0; 2],
            low_now: 0.0,
            low_last: 0.0,
            low_mean: 0.0,
            since_beat: BEAT_GAP,
            sound: Sound::default(),
        }
    }

    /// Take in frames (left, right); what is heard now, if enough came for a new look.
    pub(crate) fn push(&mut self, frames: impl IntoIterator<Item = (f32, f32)>) -> Option<Sound> {
        const LOW_HZ: f32 = 110.0;
        let k = 1.0 - (-std::f32::consts::TAU * LOW_HZ / RATE as f32).exp();
        let mut heard = None;
        for (l, r) in frames {
            // (A broken stream must not poison the fading averages for good.)
            let (l, r) = if l.is_finite() && r.is_finite() { (l, r) } else { (0.0, 0.0) };
            self.recent[self.at] = (l, r);
            self.at = (self.at + 1) % WINDOW;
            self.low[0] += ((l + r) * 0.5 - self.low[0]) * k;
            self.low[1] += (self.low[0] - self.low[1]) * k;
            self.low_now += self.low[1] * self.low[1];
            self.fresh += 1;
            if self.fresh == HOP {
                self.fresh = 0;
                self.beat();
                self.spectrum();
                heard = Some(self.sound);
            }
        }
        heard
    }

    /// A beat: the low end suddenly well louder than it has been.
    fn beat(&mut self) {
        let now = std::mem::take(&mut self.low_now) / HOP as f32;
        self.since_beat += HOP as f32 / RATE as f32;
        if now > FLOOR * FLOOR && now > self.low_mean * 1.7 && now > self.low_last * 1.3 && self.since_beat >= BEAT_GAP {
            self.sound.beats += 1;
            self.since_beat = 0.0;
        }
        self.low_last = now;
        self.low_mean += (now - self.low_mean) * (1.0 - fade(0.7));
    }

    fn spectrum(&mut self) {
        // Both sides in one transform, one as the real part and one as the imaginary: their
        // spectra come apart by symmetry.
        for (i, w) in self.work.iter_mut().enumerate() {
            let (l, r) = self.recent[(self.at + i) % WINDOW];
            *w = (l * self.shape[i], r * self.shape[i]);
        }
        self.fft.run(&mut self.work);
        let bin = |hz: f32| (hz * WINDOW as f32 / RATE as f32).round() as usize;
        let (mut left, mut right) = (0.0, 0.0);
        let mut loud = [0.0f32; BANDS];
        for (b, out) in loud.iter_mut().enumerate() {
            let mut power = 0.0;
            for i in bin(LIMITS[b])..bin(LIMITS[b + 1]) {
                let (p, q) = (self.work[i], self.work[WINDOW - i]);
                let l = ((p.0 + q.0).powi(2) + (p.1 - q.1).powi(2)) * 0.25;
                let r = ((p.1 + q.1).powi(2) + (q.0 - p.0).powi(2)) * 0.25;
                left += l;
                right += r;
                power += (l + r) * 0.5;
            }
            // (A full-scale sine comes out near 1.)
            *out = power.sqrt() / (WINDOW as f32 * 0.25 * 1.23);
        }
        for (peak, now) in self.peaks.iter_mut().zip(&loud) {
            *peak = (*peak * fade(6.0)).max(*now);
        }
        // Each range against its own loudest, yet a range that is only noise next to the others stays low.
        let loudest = self.peaks.iter().fold(0.0f32, |a, &b| a.max(b));
        for ((shown, now), peak) in self.sound.bands.iter_mut().zip(&loud).zip(&self.peaks) {
            let level = if *now < FLOOR { 0.0 } else { (now / peak.max(loudest * 0.08)).min(1.0) };
            // (Falls over a few looks, so a picture drawn less often than this misses no peak.)
            *shown = level.max(*shown * fade(0.05));
            if *shown < 1e-3 {
                *shown = 0.0;
            }
        }
        let both = left.sqrt() + right.sqrt();
        let balance = if loud.iter().any(|&l| l >= FLOOR) { (right.sqrt() - left.sqrt()) / both.max(1e-9) } else { 0.0 };
        self.sound.balance += (balance - self.sound.balance) * (1.0 - fade(0.1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    fn sine(hz: f32, amp: f32, seconds: f32) -> impl Iterator<Item = (f32, f32)> {
        (0..(seconds * RATE as f32) as usize).map(move |i| {
            let v = (i as f32 * hz / RATE as f32 * TAU).sin() * amp;
            (v, v)
        })
    }

    #[test]
    fn a_note_shows_in_its_own_range() {
        for (b, hz) in LIMITS.windows(2).map(|l| (l[0] * l[1]).sqrt()).enumerate() {
            let s = Analyser::new().push(sine(hz, 0.5, 0.5)).unwrap();
            assert!(s.bands[b] > 0.9, "{hz} Hz: {s:?}");
            for (o, v) in s.bands.iter().enumerate().filter(|(o, _)| o.abs_diff(b) > 1) {
                assert!(*v < 0.2, "{hz} Hz leaks into {o}: {s:?}");
            }
        }
    }

    #[test]
    fn quiet_music_moves_as_much_as_loud_music() {
        let at = |gain: f32| Analyser::new().push(crate::demo::beat().take(RATE as usize * 3).map(|(l, r)| (l * gain, r * gain))).unwrap();
        let (loud, quiet) = (at(1.0), at(0.05));
        assert_eq!(loud.beats, quiet.beats);
        for (a, b) in loud.bands.iter().zip(&quiet.bands) {
            assert!((a - b).abs() < 0.05, "{loud:?} {quiet:?}");
        }
    }

    #[test]
    fn silence_is_silence() {
        let mut a = Analyser::new();
        a.push(sine(200.0, 0.8, 1.0));
        let s = a.push(sine(200.0, 0.0, 2.0)).unwrap();
        assert_eq!(s.bands, [0.0; BANDS]);
        assert!(s.balance.abs() < 0.01);
    }

    #[test]
    fn every_kick_is_one_beat_and_a_held_note_is_none() {
        let s = Analyser::new().push(crate::demo::beat().take(RATE as usize * 10)).unwrap();
        assert!((19..=21).contains(&s.beats), "120 a minute for 10 s: {}", s.beats);
        let mut a = Analyser::new();
        let start = a.push(sine(60.0, 0.5, 1.0)).unwrap().beats;
        assert_eq!(a.push(sine(60.0, 0.5, 5.0)).unwrap().beats, start);
    }

    #[test]
    fn sides_are_told_apart() {
        let s = Analyser::new().push(sine(440.0, 0.5, 1.0).map(|(l, _)| (l, 0.0))).unwrap();
        assert!(s.balance < -0.9, "{s:?}");
        let s = Analyser::new().push(sine(440.0, 0.5, 1.0).map(|(_, r)| (0.0, r))).unwrap();
        assert!(s.balance > 0.9, "{s:?}");
    }

    #[test]
    fn a_broken_sample_does_no_lasting_harm() {
        let mut a = Analyser::new();
        a.push([(f32::NAN, f32::INFINITY); HOP]);
        let s = a.push(sine(440.0, 0.5, 0.5)).unwrap();
        assert!(s.bands.iter().all(|b| b.is_finite()) && s.bands[3] > 0.9, "{s:?}");
    }
}
