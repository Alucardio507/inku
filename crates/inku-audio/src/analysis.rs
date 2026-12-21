//! From samples to `Sound`: loudness by pitch range against how loud it has been lately, beats
//! and snaps as sudden rises, the loudness of the passage, the harmony and the stereo balance.

use crate::fft::Fft;
use crate::{BANDS, Sound};

pub(crate) const RATE: u32 = 48_000;
/// Frames looked at together (43 ms: enough to tell low notes apart).
const WINDOW: usize = 2048;
/// Frames between two looks (about 94 a second).
pub(crate) const HOP: usize = 512;
/// The pitch ranges' limits (Hz).
const LIMITS: [f32; BANDS + 1] =
    [25.0, 45.0, 75.0, 120.0, 180.0, 260.0, 370.0, 530.0, 760.0, 1100.0, 1600.0, 2300.0, 3300.0, 4800.0, 7000.0, 10_500.0, 16_000.0];
/// The lowest ranges go through filters instead of the transform, which cannot tell them apart
/// without looking so far back that a kick would smear.
const LOWS: usize = 3;
/// Frames looked at together for the harmony (171 ms: enough to tell neighbouring notes apart),
/// and the notes looked at (Hz).
const LONG: usize = 8192;
const NOTES: (f32, f32) = (130.0, 2000.0);
/// Hops between two looks at the harmony.
const LONG_EVERY: u32 = 4;
/// Quieter than this (amplitude) is silence, whatever came before.
const FLOOR: f32 = 1e-4;
/// The least time between two beats (s).
const BEAT_GAP: f32 = 0.2;

/// How much of a value is left after one hop when it fades over `tau` seconds.
fn fade(tau: f32) -> f32 {
    (-(HOP as f32) / RATE as f32 / tau).exp()
}

/// A band pass around the middle of `lo..hi` (Hz), three in a row: 1 in the middle.
#[derive(Clone, Copy)]
struct Filter {
    b: f32,
    a: [f32; 2],
    /// Per stage: the last two inputs' part and the last two outputs' part (transposed form).
    z: [[f32; 2]; 3],
    /// The energy that came through in this hop so far, and lately.
    now: f32,
    held: f32,
}

impl Filter {
    fn new(lo: f32, hi: f32) -> Filter {
        let middle = (lo * hi).sqrt();
        let w = std::f32::consts::TAU * middle / RATE as f32;
        // (Three in a row are narrower than one: each is a little wider than the range.)
        let alpha = w.sin() * (hi - lo) / middle * 0.5 * 1.3;
        Filter { b: alpha / (1.0 + alpha), a: [-2.0 * w.cos() / (1.0 + alpha), (1.0 - alpha) / (1.0 + alpha)], z: [[0.0; 2]; 3], now: 0.0, held: 0.0 }
    }

    fn push(&mut self, mut x: f32) {
        for z in &mut self.z {
            let y = self.b * x + z[0];
            *z = [z[1] - self.a[0] * y, -self.b * x - self.a[1] * y];
            x = y;
        }
        self.now += x * x;
    }

    /// The amplitude, once a hop.
    fn look(&mut self) -> f32 {
        let now = std::mem::take(&mut self.now) / HOP as f32;
        self.held += (now - self.held) * (1.0 - fade(0.016));
        (2.0 * self.held).sqrt()
    }
}

/// A sudden rise of an energy: well above its average and above the last hop, no mere echo of
/// a much stronger one lately (hats after a snare), and not too soon after the one before.
#[derive(Clone, Copy)]
struct Onset {
    mean: f32,
    last: f32,
    top: f32,
    since: f32,
}

impl Onset {
    const NEW: Onset = Onset { mean: 0.0, last: 0.0, top: 0.0, since: BEAT_GAP };

    /// `above` its average, and `of` the strongest one lately (as energies).
    fn look(&mut self, now: f32, above: f32, of: f32) -> bool {
        self.since += HOP as f32 / RATE as f32;
        let struck = now > FLOOR * FLOOR && now > self.mean * above && now > self.last * 1.3 && now > self.top * of && self.since >= BEAT_GAP;
        self.top = (self.top * fade(2.0)).max(now);
        if struck {
            self.since = 0.0;
        }
        self.last = now;
        self.mean += (now - self.mean) * (1.0 - fade(0.7));
        struck
    }
}

pub(crate) struct Analyser {
    fft: Fft,
    shape: Vec<f32>,
    long: Fft,
    long_shape: Vec<f32>,
    long_work: Vec<(f32, f32)>,
    looks: u32,
    lows: [Filter; LOWS],
    /// The last `LONG` frames (left, right), oldest at `at`, and how many are new since the last look.
    recent: Vec<(f32, f32)>,
    at: usize,
    fresh: usize,
    work: Vec<(f32, f32)>,
    /// The loudest each range has been lately (it fades over seconds), and its average level.
    peaks: [f32; BANDS],
    means: [f32; BANDS],
    /// The passage's loudness (mean square) and the loudest of them lately.
    passage: f32,
    passage_peak: f32,
    /// Two one-pole low passes in a row (the beat's part of the sound), and the energy they let
    /// through in this hop so far; the whole sound's.
    low: [f32; 2],
    low_now: f32,
    all_now: f32,
    beat: Onset,
    snap: Onset,
    sound: Sound,
}

impl Analyser {
    pub(crate) fn new() -> Analyser {
        let bell = |n: usize| (0..n).map(|i| 0.5 - 0.5 * (i as f32 / n as f32 * std::f32::consts::TAU).cos()).collect();
        Analyser {
            fft: Fft::new(WINDOW),
            shape: bell(WINDOW),
            long: Fft::new(LONG),
            long_shape: bell(LONG),
            long_work: vec![(0.0, 0.0); LONG],
            looks: 0,
            lows: std::array::from_fn(|i| Filter::new(LIMITS[i], LIMITS[i + 1])),
            recent: vec![(0.0, 0.0); LONG],
            at: 0,
            fresh: 0,
            work: vec![(0.0, 0.0); WINDOW],
            peaks: [0.0; BANDS],
            means: [0.0; BANDS],
            passage: 0.0,
            passage_peak: 0.0,
            low: [0.0; 2],
            low_now: 0.0,
            all_now: 0.0,
            beat: Onset::NEW,
            snap: Onset::NEW,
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
            self.at = (self.at + 1) % LONG;
            let middle = (l + r) * 0.5;
            for low in &mut self.lows {
                low.push(middle);
            }
            self.all_now += middle * middle;
            self.low[0] += (middle - self.low[0]) * k;
            self.low[1] += (self.low[0] - self.low[1]) * k;
            self.low_now += self.low[1] * self.low[1];
            self.fresh += 1;
            if self.fresh == HOP {
                self.fresh = 0;
                self.beat_and_level();
                self.spectrum();
                self.looks += 1;
                if self.looks.is_multiple_of(LONG_EVERY) {
                    self.harmony();
                }
                heard = Some(self.sound);
            }
        }
        heard
    }

    fn beat_and_level(&mut self) {
        let low = std::mem::take(&mut self.low_now) / HOP as f32;
        self.sound.beats += self.beat.look(low, 1.7, 0.1) as u32;
        let all = std::mem::take(&mut self.all_now) / HOP as f32;
        self.passage += (all - self.passage) * (1.0 - fade(0.4));
        self.passage_peak = (self.passage_peak * fade(30.0)).max(self.passage);
        self.sound.level = if self.passage < FLOOR * FLOOR { 0.0 } else { (self.passage / self.passage_peak).sqrt() };
    }

    /// The notes sounding now, as a point on the circle of fifths.
    fn harmony(&mut self) {
        for (i, w) in self.long_work.iter_mut().enumerate() {
            let (l, r) = self.recent[(self.at + i) % LONG];
            *w = ((l + r) * 0.5 * self.long_shape[i], 0.0);
        }
        self.long.run(&mut self.long_work);
        let per_bin = RATE as f32 / LONG as f32;
        let size = |i: usize| self.long_work[i].0.hypot(self.long_work[i].1) / (LONG as f32 * 0.25);
        let (mut x, mut y, mut all) = (0.0, 0.0, 0.0);
        for i in (NOTES.0 / per_bin) as usize..(NOTES.1 / per_bin) as usize {
            let (before, here, after) = (size(i - 1), size(i), size(i + 1));
            if here < FLOOR || here <= before || here < after {
                continue; // (only the tops: a note, not its skirts)
            }
            // Where between the bins the top is.
            let off = 0.5 * (after - before) / (2.0 * here - before - after).max(1e-9);
            let note = 12.0 * ((i as f32 + off) * per_bin / 440.0).log2();
            let turn = (note.round() * 7.0).rem_euclid(12.0) / 12.0 * std::f32::consts::TAU;
            // (Halfway between two notes it could be either: that counts for nothing.)
            let sure = (1.0 - 2.0 * (note - note.round()).abs()) * here;
            x += turn.cos() * sure;
            y += turn.sin() * sure;
            all += here;
        }
        let goal = if all > FLOOR { [x / all, y / all] } else { [0.0; 2] };
        let k = 1.0 - fade(0.25).powi(LONG_EVERY as i32);
        for (now, goal) in self.sound.tone.iter_mut().zip(goal) {
            *now += (goal - *now) * k;
            if now.abs() < 1e-4 {
                *now = 0.0;
            }
        }
    }

    fn spectrum(&mut self) {
        // Both sides in one transform, one as the real part and one as the imaginary: their
        // spectra come apart by symmetry.
        for (i, w) in self.work.iter_mut().enumerate() {
            let (l, r) = self.recent[(self.at + LONG - WINDOW + i) % LONG];
            *w = (l * self.shape[i], r * self.shape[i]);
        }
        self.fft.run(&mut self.work);
        let bin = |hz: f32| (hz * WINDOW as f32 / RATE as f32).round() as usize;
        let (mut left, mut right) = (0.0, 0.0);
        let mut loud = [0.0f32; BANDS];
        for (out, low) in loud.iter_mut().zip(&mut self.lows) {
            *out = low.look();
        }
        for (b, out) in loud.iter_mut().enumerate().skip(LOWS) {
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
        // (A snare or clap: 1.1 to 7 kHz all at once, so their geometric mean: a note is loud in
        // one of these ranges only. Hats sit above.)
        let bright = loud[9..14].iter().map(|l| l * l).product::<f32>().powf(0.2);
        self.sound.snaps += self.snap.look(bright, 2.2, 0.35) as u32;
        // Each range against its own loudest, yet one that is only noise next to the others, or
        // what leaks over from its neighbours, stays low.
        let loudest = self.peaks.iter().fold(0.0f32, |a, &b| a.max(b));
        for (b, (((shown, now), peak), mean)) in self.sound.bands.iter_mut().zip(&loud).zip(&self.peaks).zip(&mut self.means).enumerate() {
            let beside = self.peaks[b.saturating_sub(2)..(b + 3).min(BANDS)].iter().fold(0.0f32, |a, &b| a.max(b));
            let floor = (loudest * 0.04).max(beside * 0.25);
            let level = if *now < FLOOR { 0.0 } else { (now / peak.max(floor)).min(1.0) };
            // Against its own average too: much music is pressed to one loudness, and what is
            // always there would hide what moves. (A held note alone stays at 1.)
            *mean += (level - *mean) * (1.0 - fade(2.0));
            let base = 0.6 * *mean;
            let level = ((level - base) / (1.0 - base)).max(0.0);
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
    fn a_snare_is_a_snap_and_a_kick_is_not() {
        let (mut a, mut beat) = (Analyser::new(), crate::demo::beat());
        // (Until it has heard one, it cannot know how strong they are.)
        let before = a.push(beat.by_ref().take(RATE as usize * 2)).unwrap().snaps;
        let snaps = a.push(beat.take(RATE as usize * 10)).unwrap().snaps - before;
        assert!((9..=11).contains(&snaps), "one a second for 10 s: {snaps}");
    }

    #[test]
    fn a_quiet_passage_after_a_loud_one_is_low() {
        let mut a = Analyser::new();
        assert!(a.push(sine(440.0, 0.8, 2.0)).unwrap().level > 0.95);
        let quiet = a.push(sine(440.0, 0.16, 3.0)).unwrap().level;
        assert!((0.15..0.35).contains(&quiet), "{quiet}");
    }

    #[test]
    fn notes_that_go_together_point_the_same_way() {
        let tone = |hz: f32| Analyser::new().push(sine(hz, 0.5, 2.0)).unwrap().tone;
        let dot = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
        let (a, octave, fifth, far) = (tone(440.0), tone(880.0), tone(659.26), tone(622.25));
        assert!(dot(a, a) > 0.8, "a clear note: {a:?}");
        assert!(dot(a, octave) > 0.8 && dot(a, fifth) > 0.6 && dot(a, far) < -0.8, "{a:?} {octave:?} {fifth:?} {far:?}");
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
        assert!(s.bands.iter().all(|b| b.is_finite()) && s.bands[6] > 0.9, "{s:?}");
    }
}
