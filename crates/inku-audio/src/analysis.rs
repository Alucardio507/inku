//! From samples to `Sound`: loudness by pitch range against how loud it has been lately, beats
//! and snaps as sudden rises, the loudness of the passage, the harmony and the stereo balance.

use crate::fft::Fft;
use crate::memory::Memory;
use crate::mood::Mood;
use crate::pitches::Pitches;
use crate::scope::Scope;
use crate::space::Space;
use crate::tempo::Tempo;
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
pub(crate) const FLOOR: f32 = 1e-4;
/// How much of all that sounds (energy) has to be low for a beat, and how much has to be spread
/// over the bright ranges for a snap.
const KICK_SHARE: f32 = 0.22;
const SNAP_SHARE: f32 = 0.002;
/// How much of it (energy) has to be up where only hats are for one of those.
const HAT_SHARE: f32 = 6e-4;
/// And how much of what is above most notes: a note struck hard has a little of that too.
const HAT_ABOVE: f32 = 0.06;
/// The least time between two beats or snaps, two ticks, two notes (s).
const BEAT_GAP: f32 = 0.2;
const TICK_GAP: f32 = 0.07;
const NOTE_GAP: f32 = 0.09;
/// The bass has to be gone this long for its return to be a drop (s).
const WAIT: f32 = 2.5;
/// Looks between a beat's foot and the beat being noticed, at most.
const LATE: usize = 6;
/// And it has to come back at least this loud (amplitude).
const DROP: f32 = 0.05;

/// How much of a value is left after one hop when it fades over `tau` seconds.
pub(crate) fn fade(tau: f32) -> f32 {
    (-(HOP as f32) / RATE as f32 / tau).exp()
}

/// A band pass around the middle of `lo..hi` (Hz), three in a row: 1 in the middle.
#[derive(Clone, Copy)]
pub(crate) struct Filter {
    b: f32,
    a: [f32; 2],
    /// Per stage: the last two inputs' part and the last two outputs' part (transposed form).
    z: [[f32; 2]; 3],
    /// The energy that came through in this hop so far, and lately.
    now: f32,
    held: f32,
}

impl Filter {
    pub(crate) fn new(lo: f32, hi: f32) -> Filter {
        let middle = (lo * hi).sqrt();
        let w = std::f32::consts::TAU * middle / RATE as f32;
        // (Three in a row are narrower than one: each is a little wider than the range.)
        let alpha = w.sin() * (hi - lo) / middle * 0.5 * 1.3;
        Filter { b: alpha / (1.0 + alpha), a: [-2.0 * w.cos() / (1.0 + alpha), (1.0 - alpha) / (1.0 + alpha)], z: [[0.0; 2]; 3], now: 0.0, held: 0.0 }
    }

    pub(crate) fn push(&mut self, mut x: f32) {
        for z in &mut self.z {
            let y = self.b * x + z[0];
            *z = [z[1] - self.a[0] * y, -self.b * x - self.a[1] * y];
            x = y;
        }
        self.now += x * x;
    }

    /// The amplitude, once a hop.
    pub(crate) fn look(&mut self) -> f32 {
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

    /// `above` its average, and `of` the strongest one lately (as energies), `gap` seconds after
    /// the one before. How hard it was, 0..1.
    fn look(&mut self, now: f32, above: f32, of: f32, gap: f32) -> Option<f32> {
        self.since += HOP as f32 / RATE as f32;
        let struck = now > FLOOR * FLOOR && now > self.mean * above && now > self.last * 1.3 && now > self.top * of && self.since >= gap;
        self.top = (self.top * fade(2.0)).max(now);
        if struck {
            self.since = 0.0;
        }
        self.last = now;
        self.mean += (now - self.mean) * (1.0 - fade(0.7));
        struck.then(|| (now / self.top).sqrt())
    }
}

/// A hat: the highs suddenly well above where they had just sunk to. (Against their average, or the loudest lately, one
/// hat would hide the next and a snare all of them.)
struct Tick {
    valley: f32,
    last: f32,
    top: f32,
    since: f32,
}

impl Tick {
    /// `least`: how much it has to be.
    fn look(&mut self, now: f32, least: f32) -> bool {
        self.since += HOP as f32 / RATE as f32;
        let struck = now > least.max(FLOOR * FLOOR) && now > 3.0 * self.valley && now > 1.5 * self.last && now > 0.004 * self.top && self.since >= TICK_GAP;
        self.top = (self.top * fade(2.0)).max(now);
        self.valley = if struck { now } else { now.min(self.valley / fade(0.35)).max(1e-12) };
        self.last = now;
        if struck {
            self.since = 0.0;
        }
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
    kick: [f32; 2],
    kick_now: f32,
    kick_before: [f32; 3],
    all_now: f32,
    beat: Onset,
    snap: Onset,
    tick: Tick,
    /// Four one-pole low passes in a row on either side, what they leave of it (the highs), and that energy in this hop so far.
    under: [[f32; 4]; 2],
    high_now: f32,
    /// What lies below the tunes' overtones, and the energy of the rest in this hop so far.
    mid: [f32; 2],
    /// Each range's level at the last two looks, and how long ago the last note was.
    before: [[f32; BANDS]; 2],
    since_note: f32,
    /// The bass's energy, eased, its loudest lately, and for how long it has been gone (s).
    bass: f32,
    bass_peak: f32,
    /// The strongest low hop of the last seconds, the beat striking now left out.
    low_top: f32,
    lows_before: [f32; LATE],
    gone: f32,
    memory: Memory,
    tempo: Tempo,
    mood: Mood,
    pitches: Pitches,
    space: Space,
    scope: Scope,
    /// How bright it was over the last half second.
    was_bright: f32,
    /// How much of it is high up, over the last seconds.
    edge: f32,
    /// The energy of what the two sides do not share, in this hop so far.
    side_now: f32,
    /// The energy of the last whole hop.
    all_hop: f32,
    /// The note held (semitones from the lowest of `NOTES`), and looks in a row that were off it.
    on_note: f32,
    off_note: u32,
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
            kick: [0.0; 2],
            kick_now: 0.0,
            kick_before: [0.0; 3],
            all_now: 0.0,
            beat: Onset::NEW,
            snap: Onset::NEW,
            tick: Tick { valley: 0.0, last: 0.0, top: 0.0, since: TICK_GAP },
            under: [[0.0; 4]; 2],
            high_now: 0.0,
            mid: [0.0; 2],
            before: [[0.0; BANDS]; 2],
            since_note: NOTE_GAP,
            bass: 0.0,
            bass_peak: 0.0,
            low_top: 0.0,
            lows_before: [0.0; LATE],
            gone: 0.0,
            memory: Memory::new(),
            tempo: Tempo::new(),
            mood: Mood::new(),
            pitches: Pitches::new(&LIMITS),
            space: Space::new(),
            scope: Scope::new(),
            was_bright: 0.0,
            edge: 0.0,
            side_now: 0.0,
            all_hop: 0.0,
            on_note: 0.0,
            off_note: 0,
            sound: Sound::default(),
        }
    }

    /// Take in frames (left, right); what is heard now, if enough came for a new look.
    pub(crate) fn push(&mut self, frames: impl IntoIterator<Item = (f32, f32)>) -> Option<Sound> {
        // (The bass alone; and with the first knock of a kick, which is there 30 ms sooner.)
        let [k, k_kick, k_mid, k_high] = [110.0, 220.0, 1500.0, 7000.0].map(|hz: f32| 1.0 - (-std::f32::consts::TAU * hz / RATE as f32).exp());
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
            self.pitches.push(middle);
            self.space.push(middle);
            self.scope.push(middle);
            self.all_now += middle * middle;
            self.side_now += (l - r) * (l - r) * 0.25;
            self.low[0] += (middle - self.low[0]) * k;
            self.low[1] += (self.low[0] - self.low[1]) * k;
            self.low_now += self.low[1] * self.low[1];
            self.kick[0] += (middle - self.kick[0]) * k_kick;
            self.kick[1] += (self.kick[0] - self.kick[1]) * k_kick;
            self.kick_now += self.kick[1] * self.kick[1];
            for (under, x) in self.under.iter_mut().zip([l, r]) {
                self.mid[0] += (x - self.mid[0]) * k_mid * 0.5;
                self.mid[1] += (x - self.mid[0]) * (x - self.mid[0]) * 0.5;
                let mut x = x;
                for under in under {
                    x -= *under;
                    *under += x * k_high;
                }
                self.high_now += x * x * 0.5;
            }
            self.fresh += 1;
            if self.fresh == HOP {
                self.fresh = 0;
                self.beat_and_level();
                self.spectrum();
                let (recent, at) = (&self.recent, self.at);
                self.scope.look(|i| recent[(at + LONG - 1 - i) % LONG], &mut self.sound);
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
        let kick = std::mem::take(&mut self.kick_now) / HOP as f32;
        let all = std::mem::take(&mut self.all_now) / HOP as f32;
        // (A kick is most of what sounds as it strikes: the foot of a piano's note is no beat.)
        // (Out of near silence a soft one counts; in a bass that goes on, which wobbles, it has to stand out.)
        // (And it comes at once: two low notes that rub swell and sink, but slower.)
        let sudden = kick > 1.9 * self.kick_before[2];
        self.kick_before = [kick, self.kick_before[0], self.kick_before[1]];
        let above = if !sudden { f32::INFINITY } else if self.lows_before[0] < 0.1 * kick { 1.7 } else { 2.1 };
        let beat = self.beat.look(if kick > KICK_SHARE * all.max(0.5 * self.passage) { kick } else { 0.0 }, above, 0.17, BEAT_GAP);
        if let Some(force) = beat {
            self.sound.beats += 1;
            self.sound.beat_force = force;
        }
        let high = std::mem::take(&mut self.high_now) / HOP as f32;
        self.sound.ticks += self.tick.look(high, (HAT_SHARE * self.passage).max(HAT_ABOVE * std::mem::take(&mut self.mid[1]) / HOP as f32)) as u32;
        self.all_hop = all;
        self.passage += (all - self.passage) * (1.0 - fade(0.4));
        self.passage_peak = (self.passage_peak * fade(30.0)).max(self.passage);
        self.sound.level = if self.passage < FLOOR * FLOOR { 0.0 } else { (self.passage / self.passage_peak).sqrt() };
        // Waiting for the bass: next to nothing of it, against before and against the rest, while
        // the rest plays on. A beat far above anything low of the last seconds is the drop.
        // (Music that has no bass at all is not waiting for it: the tension passes.)
        let step = HOP as f32 / RATE as f32;
        self.bass += (low - self.bass) * (1.0 - fade(0.3));
        self.bass_peak = (self.bass_peak * fade(30.0)).max(self.bass);
        let struck = self.beat.since < 0.09; // (a beat is noticed before it is at its height)
        // (Only a loud return is one: a quiet piece finding its bass is not.)
        if struck && self.gone > WAIT && low > 3.0 * self.low_top && self.all_hop > 0.25 * self.passage_peak && self.all_hop > DROP * DROP {
            self.sound.drops += 1;
            self.gone = 0.0;
        } else if self.sound.level < 0.1 || self.bass > (0.09 * self.bass_peak).max(0.12 * self.passage) {
            self.gone = (self.gone - 8.0 * step).max(0.0);
        } else {
            self.gone += step;
        }
        self.low_top *= fade(3.0);
        // (As it was some looks ago: a beat is told from its foot a little late.)
        if self.beat.since > 0.09 + LATE as f32 * step {
            self.low_top = self.low_top.max(self.lows_before[0]);
        }
        self.lows_before.rotate_left(1);
        self.lows_before[LATE - 1] = low;
        self.sound.tension = (self.gone / 6.0).min(1.0).powi(2) * (1.0 - ((self.gone - 14.0) / 8.0).clamp(0.0, 1.0));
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
        let (mut most, mut top) = (0.0, 0.0);
        let mut notes = [0.0f32; 12];
        for i in (NOTES.0 / per_bin) as usize..(NOTES.1 / per_bin) as usize {
            let (before, here, after) = (size(i - 1), size(i), size(i + 1));
            if here < FLOOR || here <= before || here < after {
                continue; // (only the tops: a note, not its skirts)
            }
            // Where between the bins the top is.
            let off = 0.5 * (after - before) / (2.0 * here - before - after).max(1e-9);
            let note = 12.0 * ((i as f32 + off) * per_bin / 440.0).log2();
            let fifth = (note.round() * 7.0).rem_euclid(12.0);
            let turn = fifth / 12.0 * std::f32::consts::TAU;
            // (Halfway between two notes it could be either: that counts for nothing.)
            let sure = (1.0 - 2.0 * (note - note.round()).abs()) * here;
            x += turn.cos() * sure;
            y += turn.sin() * sure;
            all += here;
            notes[fifth as usize % 12] += sure;
            // (The melody: a little in favour of the lower of two, or overtones would win.)
            let own = here * (440.0 / (i as f32 * per_bin)).powf(0.3);
            if own > most {
                (most, top) = (own, ((i as f32 + off) * per_bin / NOTES.0).log2() / (NOTES.1 / NOTES.0).log2());
            }
        }
        let clear = if all > FLOOR { (most / all).min(1.0) * self.sound.level.sqrt() } else { 0.0 };
        self.sound.clear += (clear - self.sound.clear) * 0.5;
        // Held: on the same note, give or take a vibrato, for one look off it now and then.
        let note = top * 12.0 * (NOTES.1 / NOTES.0).log2();
        if clear > 0.12 && (note - self.on_note).abs() < 0.8 {
            self.on_note += (note - self.on_note) * 0.2;
            self.off_note = 0;
        } else {
            self.off_note += 1;
        }
        if self.off_note > 2 {
            (self.on_note, self.sound.held) = (note, 0.0);
        } else {
            self.sound.held += (LONG_EVERY as usize * HOP) as f32 / RATE as f32;
        }
        if clear > 0.0 {
            self.sound.pitch = top.clamp(0.0, 1.0);
        } else if self.sound.clear < 1e-3 {
            self.sound.clear = 0.0;
        }
        self.mood.notes((LONG_EVERY as usize * HOP) as f32 / RATE as f32, &notes, note, &mut self.sound);
        let goal = if all > FLOOR { [x / all, y / all] } else { [0.0; 2] };
        let k = 1.0 - fade(0.25).powi(LONG_EVERY as i32);
        for (now, goal) in self.sound.tone.iter_mut().zip(goal) {
            *now += (goal - *now) * k;
            if now.abs() < 1e-4 {
                *now = 0.0;
            }
        }
    }

    /// A note struck: one of the middle ranges suddenly louder than two looks ago.
    fn note(&mut self, loud: &[f32; BANDS]) {
        self.since_note += HOP as f32 / RATE as f32;
        let now = self.sound.bands;
        let rise = |b: usize| now[b] - self.before[1][b];
        let b = (4..12).max_by(|&a, &b| rise(a).total_cmp(&rise(b))).expect("eight ranges");
        // (Not what spills into a quiet range as a note beside it ends.)
        let main = loud[4..12].iter().fold(0.0f32, |a, &b| a.max(b));
        if rise(b) > 0.3 && loud[b] > 0.3 * main && self.since_note >= NOTE_GAP {
            self.since_note = 0.0;
            self.sound.notes += 1;
            self.sound.note = b as f32 / (BANDS - 1) as f32;
        }
        self.before = [now, self.before[0]];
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
        let mut pan = [0.0f32; BANDS];
        let mut alike = [1.0f32; BANDS];
        // (How even the spectrum is: the geometric mean of the powers against the plain one.)
        let (mut logs, mut powers, mut bins) = (0.0, 0.0, 0.0);
        for (out, low) in loud.iter_mut().zip(&mut self.lows) {
            *out = low.look();
        }
        for (b, out) in loud.iter_mut().enumerate().skip(LOWS) {
            let mut power = 0.0;
            let (mut on_left, mut on_right, mut shared) = (0.0, 0.0, 0.0);
            for i in bin(LIMITS[b])..bin(LIMITS[b + 1]) {
                let (p, q) = (self.work[i], self.work[WINDOW - i]);
                let l = ((p.0 + q.0).powi(2) + (p.1 - q.1).powi(2)) * 0.25;
                let r = ((p.1 + q.1).powi(2) + (q.0 - p.0).powi(2)) * 0.25;
                shared += ((p.0 + q.0) * (p.1 + q.1) + (p.1 - q.1) * (q.0 - p.0)) * 0.25;
                on_left += l;
                on_right += r;
                power += (l + r) * 0.5;
                if (6..14).contains(&b) {
                    logs += (l + r + 1e-12).ln();
                    powers += l + r + 1e-12;
                    bins += 1.0;
                }
            }
            left += on_left;
            right += on_right;
            pan[b] = (on_right.sqrt() - on_left.sqrt()) / (on_right.sqrt() + on_left.sqrt()).max(1e-9);
            // (Something on one side only is to the side, not wide.)
            let less = on_left.min(on_right) / on_left.max(on_right).max(1e-12);
            alike[b] = 1.0 - (1.0 - shared / (on_left * on_right).sqrt().max(1e-12)) * less.sqrt();
            // (A full-scale sine comes out near 1.)
            *out = power.sqrt() / (WINDOW as f32 * 0.25 * 1.23);
        }
        let work = &self.work;
        let whole = WINDOW as f32 * 0.25 * 1.23;
        self.pitches.look(
            |lo, hi| {
                let (from, to) = (bin(lo), bin(hi).max(bin(lo) + 1));
                (from..to).map(|i| (work[i], work[WINDOW - i])).map(|(p, q)| (p.0 * p.0 + p.1 * p.1 + q.0 * q.0 + q.1 * q.1) * 0.25).sum::<f32>() / (whole * whole)
            },
            &mut self.sound.fine,
        );
        for (peak, now) in self.peaks.iter_mut().zip(&loud) {
            *peak = (*peak * fade(6.0)).max(*now);
        }
        let sum = loud.iter().sum::<f32>();
        let heard = sum > FLOOR * BANDS as f32;
        // (Voices and warm instruments thin out above 1.6 kHz; what is distorted, screams or crashes does not.
        // In amplitudes: it is there all the time, or it is only hits.)
        let edge = if heard { loud[10..].iter().sum::<f32>() / sum } else { 0.0 };
        self.edge += (edge - self.edge) * (1.0 - fade(2.0));
        self.sound.harsh = crate::ramp(0.10, 0.34, self.edge);
        // (White noise comes out near 0.56.)
        let rough = if heard { ((logs / bins).exp() / (powers / bins) / 0.5).min(1.0) } else { 0.0 };
        // (A snare or clap: 1.1 to 7 kHz all at once, so their geometric mean: a note is loud in
        // one of these ranges only. Hats sit above. Noise,
        // not a bell with all its overtones.)
        let struck = loud[9..14].iter().map(|l| l * l).product::<f32>().powf(0.2);
        if let Some(force) = self.snap.look(if rough > 0.05 && struck > SNAP_SHARE * loud.iter().map(|l| l * l).sum::<f32>() { struck } else { 0.0 }, 2.2, 0.35, BEAT_GAP) {
            self.sound.snaps += 1;
            self.sound.snap_force = force;
        }
        let now = |struck: &Onset, force: f32| if struck.since == 0.0 { force } else { 0.0 };
        let (kick, snare) = (now(&self.beat, self.sound.beat_force), now(&self.snap, self.sound.snap_force));
        self.tempo.advance(&loud, &self.peaks, heard, kick, snare);
        (self.sound.period, self.sound.steady) = (self.tempo.period, self.tempo.steady);
        self.sound.rough += (rough - self.sound.rough) * (1.0 - fade(0.04));
        let centre = if heard { loud.iter().enumerate().map(|(b, l)| b as f32 * l).sum::<f32>() / sum / (BANDS - 1) as f32 } else { 0.0 };
        self.sound.bright += ((centre / 0.7).min(1.0) - self.sound.bright) * (1.0 - fade(0.15));
        for (shown, now) in self.sound.pan.iter_mut().zip(pan) {
            *shown += (if heard { now } else { 0.0 } - *shown) * (1.0 - fade(0.1));
        }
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
        let step = HOP as f32 / RATE as f32;
        let bands = self.sound.bands;
        let rise = bands.iter().zip(&self.before[0]).map(|(now, before)| (now - before).max(0.0)).sum::<f32>();
        let side = std::mem::take(&mut self.side_now) / HOP as f32;
        self.mood.motion(step, self.all_hop, side, rise, bands.iter().sum(), &mut self.sound);
        // (Nothing sounding has no brightness to go up or down from.)
        let bright = if heard { self.sound.bright } else { self.was_bright };
        self.was_bright += (bright - self.was_bright) * (1.0 - fade(0.5));
        let sweep = if heard { (7.0 * (bright - self.was_bright)).clamp(-1.0, 1.0) } else { 0.0 };
        self.sound.sweep += (sweep - self.sound.sweep) * (1.0 - fade(0.25));
        self.space.look(step, &loud, &alike, &mut self.sound);
        self.note(&loud);
        // (Against its own loudest: a kick alone has died away before this counts for much.)
        let low = loud[..LOWS].iter().zip(&self.peaks).map(|(l, p)| if *l > FLOOR { l / p } else { 0.0 }).fold(0.0f32, f32::max);
        self.sound.bass_held = if low > 0.45 { self.sound.bass_held + step } else { 0.0 };
        let place = self.memory.part(step, &loud, self.sound.level);
        (self.sound.part, self.sound.lift, self.sound.changes, self.sound.known) = (place.number, place.lift, place.changes, place.known);
        self.sound.rare = self.memory.rare(step, &self.sound.bands);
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
        // (And two long low notes, struck as hard as a kick.)
        assert!((19..=22).contains(&s.beats), "120 a minute for 10 s: {}", s.beats);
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
    fn noise_is_rough_and_bright_and_a_note_is_not() {
        let mut seed = 1u32;
        let noise: Vec<f32> = (0..RATE).map(|_| { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); seed as i32 as f32 / i32::MAX as f32 * 0.3 }).collect();
        let n = Analyser::new().push(noise.iter().map(|&v| (v, v))).unwrap();
        let s = Analyser::new().push(sine(300.0, 0.5, 1.0)).unwrap();
        assert!(n.rough > 0.8 && s.rough < 0.1, "{} {}", n.rough, s.rough);
        assert!(n.bright > 0.8 && s.bright < 0.6, "{} {}", n.bright, s.bright);
        assert!(s.clear > 0.7 && n.clear < 0.2, "{} {}", s.clear, n.clear);
    }

    #[test]
    fn the_melody_goes_up_with_the_notes() {
        let pitch = |hz: f32| Analyser::new().push(sine(hz, 0.5, 1.0)).unwrap().pitch;
        assert!((pitch(260.0) - 0.254).abs() < 0.01 && (pitch(1040.0) - 0.761).abs() < 0.01, "{} {}", pitch(260.0), pitch(1040.0));
    }

    #[test]
    fn a_held_note_is_held_and_a_tune_is_not() {
        let mut a = Analyser::new();
        let s = a.push(sine(440.0, 0.4, 3.0)).unwrap();
        assert!((2.5..3.1).contains(&s.held), "{}", s.held);
        let s = a.push([330.0, 440.0, 294.0, 392.0].into_iter().flat_map(|hz| sine(hz, 0.4, 0.3))).unwrap();
        assert!(s.held < 0.4, "{}", s.held);
        let s = Analyser::new().push(sine(50.0, 0.4, 2.0)).unwrap();
        assert!(s.bass_held > 1.8, "{}", s.bass_held);
        assert!(Analyser::new().push(crate::demo::beat().take(RATE as usize)).unwrap().bass_held < 0.5);
    }

    #[test]
    fn every_struck_note_counts_and_a_soft_beat_is_softer() {
        let mut a = Analyser::new();
        let mut notes = 0;
        for i in 0..8 {
            notes = a.push(sine(440.0, 0.4, 0.15).chain(sine(440.0, 0.0, 0.25))).unwrap().notes;
            assert_eq!(notes, i + 1);
        }
        assert_eq!(notes, 8);
        a.push(sine(55.0, 0.8, 0.1).chain(sine(55.0, 0.0, 0.6)));
        let hard = a.push(sine(55.0, 0.8, 0.1).chain(sine(55.0, 0.0, 0.6))).unwrap();
        let soft = a.push(sine(55.0, 0.35, 0.1).chain(sine(55.0, 0.0, 0.6))).unwrap();
        assert!(soft.beats == hard.beats + 1 && soft.beat_force < 0.7 * hard.beat_force, "{} {}", hard.beat_force, soft.beat_force);
    }

    #[test]
    fn the_bass_coming_back_is_a_drop_and_steady_music_has_none() {
        assert_eq!(Analyser::new().push(crate::demo::beat().take(RATE as usize * 10)).unwrap().drops, 0);
        let mut a = Analyser::new();
        a.push(crate::demo::beat().take(RATE as usize * 4));
        let waiting = a.push(sine(500.0, 0.3, 5.0)).unwrap();
        assert!(waiting.tension > 0.4 && waiting.drops == 0, "{waiting:?}");
        let back = a.push(crate::demo::beat().take(RATE as usize)).unwrap();
        assert!(back.drops == 1 && back.tension < 0.1, "{back:?}");
        // The same for a song whose beat has yet to start.
        let mut a = Analyser::new();
        assert!(a.push(sine(300.0, 0.05, 6.0)).unwrap().tension > 0.4);
        // (Noise rising towards it, as producers like it, has a little of everything: no bass yet.)
        let mut seed = 1u32;
        a.push((0..2 * RATE).map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = seed as i32 as f32 / i32::MAX as f32 * 0.2 * i as f32 / (2 * RATE) as f32;
            (v, v)
        }));
        assert_eq!(a.push(crate::demo::beat().take(RATE as usize * 6)).unwrap().drops, 1);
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
