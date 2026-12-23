//! The tempo: how the music repeats. Every sudden rise in any pitch range counts, not the
//! kicks alone (they are off the beat as often as on it), and the time from beat to beat is the
//! one after which the rises come again, and after twice, four and eight times as long (three times counts less:
//! or three halves of a beat would do as well as one). Whether that, twice or half as fast is the beat is
//! told by the drums (`DRUMS`), kicks and snares each by themselves: they take turns, so two beats on it is the same one again,
//! three it is the other. Where they do not say, by where people tap (`LIKELY`).
//! A song keeps its tempo: it is judged by all that was heard (`LONG`), so one odd bar changes nothing. Only when what is heard now
//! (`SHORT`) goes by a time that has nothing to do with it is it another tempo, and all before is forgotten.

use crate::BANDS;
use crate::analysis::{HOP, RATE};

const LOOKS_A_SECOND: f32 = RATE as f32 / HOP as f32;
/// The longest time after which it is compared (looks), and looks between two times it is worked out.
const LAGS: usize = 800;
const EVERY: usize = 32;
/// Looks needed at first (2.5 s).
const ENOUGH: usize = 234;
/// How soon what was heard counts less, for the song and for now (s).
const LONG: f32 = 30.0;
const SHORT: f32 = 4.0;
/// From beat to beat (s): the shortest and the longest there is, and how many are tried.
const SHORTEST: f32 = 0.31;
const LONGEST: f32 = 1.05;
const TRIED: usize = 160;
/// Where people tap when it could be twice or half as fast (s), and how far from it they go (octaves).
const LIKELY: f32 = 0.55;
const SPREAD: f32 = 1.0;
/// After how many beats the rises have to come again, and how much each counts.
const AGAIN: [(f32, f32); 5] = [(1.0, 1.0), (2.0, 1.0), (3.0, 0.4), (4.0, 1.0), (8.0, 0.6)];
/// How much the drums count next to all that rises.
const DRUMS: f32 = 0.8;
/// How much worse a time is of which half would do for the drums.
const TWICE: f32 = 0.2;
/// How much wider the place of what rises, and of a drum, is taken (it is noticed a look sooner or later).
const NEAR: [f32; 5] = [0.0625, 0.25, 0.375, 0.25, 0.0625];
const BELL: [f32; 9] = [0.01, 0.048, 0.1216, 0.2016, 0.2376, 0.2016, 0.1216, 0.048, 0.01];
/// Another tempo has to be this much better, this many times in a row; one that has nothing to do with the song's, by what is heard now.
const BETTER: f32 = 1.12;
const TIMES: u32 = 2;
const NOW_BETTER: f32 = 1.35;

/// What is listened to: all that rises, kicks, snares.
const KINDS: usize = 3;
type Alike = Vec<f32>;

/// How alike the music is to itself some looks ago, summed up as it goes: for each kind and lag.
struct Sums {
    of: Vec<[f32; LAGS]>,
    /// How much has been summed for each lag (there is less for a long one at first).
    much: Box<[f32; LAGS]>,
    fades: f32,
}

impl Sums {
    fn new(tau: f32) -> Sums {
        Sums { of: vec![[0.0; LAGS]; KINDS], much: Box::new([0.0; LAGS]), fades: (-(EVERY as f32) / LOOKS_A_SECOND / tau).exp() }
    }

    fn add(&mut self, new: &[[f32; LAGS]], much: &[f32; LAGS]) {
        for (sum, new) in self.of.iter_mut().zip(new).chain([(&mut *self.much, much)]) {
            sum.iter_mut().zip(new).for_each(|(s, n)| *s = *s * self.fades + n);
        }
    }

    /// 1 = the same, for all that rises and for the drums (kicks with kicks, snares with snares).
    fn alike(&self) -> [Alike; 2] {
        let wider = |of: &dyn Fn(usize) -> f32, bell: &[f32]| -> Alike {
            let half = bell.len() / 2;
            let at = |lag: usize| bell.iter().enumerate().map(|(j, w)| w * of((lag + j).abs_diff(half).min(LAGS - 1))).sum::<f32>();
            let most = at(0).max(1e-9);
            (0..LAGS).map(|lag| if self.much[lag] > 0.25 * self.much[0] { at(lag) / most } else { f32::NAN }).collect()
        };
        let mean = |kind: usize, lag: usize| self.of[kind][lag] / self.much[lag].max(1e-3);
        [wider(&|lag| mean(0, lag), &NEAR), wider(&|lag| mean(1, lag) + mean(2, lag), &BELL)]
    }
}

pub(crate) struct Tempo {
    /// What rose at each look, the newest first (moved on `EVERY` looks at a time), and the new ones, newest last.
    past: Vec<Vec<f32>>,
    fresh: Vec<[f32; KINDS]>,
    means: [f32; KINDS],
    before: [[f32; BANDS]; 2],
    heard: usize,
    quiet: usize,
    long: Sums,
    short: Sums,
    other: u32,
    /// How many times in a row it was a little faster or slower now than over the song.
    glides: u32,
    /// How well the last look at it fitted, 0..1.
    fits: f32,
    pub(crate) period: f32,
    /// How sure that is, 0..1.
    pub(crate) steady: f32,
}

/// The time after which it comes again, by how alike it is `seconds` ago.
fn after(alike: &Alike, seconds: f32) -> Option<f32> {
    let x = seconds * LOOKS_A_SECOND;
    let i = x as usize;
    (i + 1 < LAGS).then(|| alike[i] + (alike[i + 1] - alike[i]) * x.fract()).filter(|v| v.is_finite())
}

fn again(alike: &Alike, period: f32) -> f32 {
    let (sum, many) = AGAIN.iter().filter_map(|&(k, much)| Some((after(alike, k * period)? * much, much))).fold((0.0, 0.0f32), |(s, m), (v, w)| (s + v, m + w));
    (sum / many.max(1.0)).max(0.0)
}

fn score([all, drums]: &[Alike; 2], period: f32) -> f32 {
    // The beat is the shortest time after which the drums come again: twice as long is no better.
    let twice = if 0.5 * period > 0.96 * SHORTEST { after(drums, 0.5 * period).unwrap_or(0.0).max(0.0) } else { 0.0 };
    (again(all, period) + DRUMS * again(drums, period)) / (1.0 + DRUMS) * (1.0 - TWICE * twice) * (-0.5 * ((period / LIKELY).log2() / SPREAD).powi(2)).exp()
}

/// The best time there is (its score, itself), or the best of those near one.
fn best(alike: &[Alike; 2], near: Option<f32>) -> (f32, f32) {
    let tried = |i: usize| SHORTEST * (LONGEST / SHORTEST).powf(i as f32 / (TRIED - 1) as f32);
    (0..TRIED).map(tried).filter(|p| near.is_none_or(|n| (p / n - 1.0).abs() < 0.05)).map(|p| (score(alike, p), p)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap_or((0.0, near.unwrap_or(LIKELY)))
}

/// To a tenth of a beat a minute: between those tried, by the longest times alone.
fn exact(alike: &[Alike; 2], p: f32) -> f32 {
    let by = |all: &Alike, p: f32| after(all, 8.0 * p).or(after(all, 4.0 * p)).or(after(all, 2.0 * p)).unwrap_or(0.0) + after(all, 4.0 * p).unwrap_or(0.0);
    let fits = |p: f32| by(&alike[0], p) + by(&alike[1], p);
    (-12..=12).map(|i| p * (1.0 + 0.0008 * i as f32)).max_by(|a, b| fits(*a).total_cmp(&fits(*b))).unwrap_or(p)
}

/// Whether one is the other counted another way (twice, a third as fast ...).
fn related(a: f32, b: f32) -> bool {
    [0.25, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0, 3.0, 4.0].iter().any(|k| (a / b / k - 1.0).abs() < 0.035)
}

impl Tempo {
    pub(crate) fn new() -> Tempo {
        Tempo { past: vec![vec![0.0; LAGS + EVERY]; KINDS], fresh: Vec::with_capacity(EVERY), means: [0.0; KINDS], before: [[0.0; BANDS]; 2], heard: 0, quiet: 0, long: Sums::new(LONG), short: Sums::new(SHORT), other: 0, glides: 0, fits: 0.0, period: 0.5, steady: 0.0 }
    }

    /// `loud`: each range's loudness, `peaks`: its loudest lately; `heard`: whether there is any sound;
    /// `kick`, `snare`: how hard one that began just now is, 0 = none did.
    pub(crate) fn advance(&mut self, loud: &[f32; BANDS], peaks: &[f32; BANDS], heard: bool, kick: f32, snare: f32) {
        let loudest = peaks.iter().fold(1e-6f32, |a, &b| a.max(b));
        // (By how it is heard, not by its energy: a soft hat counts too.)
        let now: [f32; BANDS] = std::array::from_fn(|b| (1.0 + 20.0 * loud[b] / peaks[b].max(0.05 * loudest)).ln());
        let rise = (0..BANDS).map(|b| (now[b] - self.before[1][b]).max(0.0) * if b < 3 { 2.0 } else { 1.0 }).sum::<f32>();
        self.before = [now, self.before[0]];
        self.quiet = if heard { 0 } else { self.quiet + 1 };
        if self.quiet > 100 {
            if self.heard > 0 {
                // (What comes next is another song.)
                *self = Tempo { period: self.period, steady: self.steady, before: self.before, quiet: self.quiet, ..Tempo::new() };
            }
        } else {
            self.heard += 1;
            let tau = (self.heard as f32).min(4.0 * LOOKS_A_SECOND);
            let new = [rise, kick, snare];
            self.means.iter_mut().zip(new).for_each(|(m, n)| *m += (n - *m) / tau);
            self.fresh.push(std::array::from_fn(|i| new[i] - self.means[i]));
            if self.fresh.len() == EVERY {
                self.sum_up();
                if self.heard >= ENOUGH {
                    self.look();
                }
            }
        }
        self.steady += (self.fits - self.steady) * (1.0 - (-1.0 / LOOKS_A_SECOND / 0.5).exp());
    }

    fn sum_up(&mut self) {
        let mut new = vec![[0.0f32; LAGS]; KINDS];
        for (kind, (past, sums)) in self.past.iter_mut().zip(&mut new).enumerate() {
            past.copy_within(..LAGS, EVERY);
            (0..EVERY).for_each(|i| past[EVERY - 1 - i] = self.fresh[i][kind]);
            for i in 0..EVERY {
                let now = past[i];
                if now != 0.0 {
                    sums.iter_mut().zip(&past[i..i + LAGS]).for_each(|(s, p)| *s += now * p);
                }
            }
        }
        self.fresh.clear();
        let much = std::array::from_fn(|lag| if lag + EVERY <= self.heard { EVERY as f32 } else { 0.0 });
        self.long.add(&new, &much);
        self.short.add(&new, &much);
    }

    fn look(&mut self) {
        let (song, now) = (self.long.alike(), self.short.alike());
        let (new, here) = (best(&song, None), best(&song, Some(self.period)));
        let (new_now, here_now) = (best(&now, None), best(&now, Some(self.period)));
        self.fits = crate::ramp(0.04, 0.3, new.0.max(new_now.0));
        let left = !related(new_now.1, self.period) && new_now.0 > NOW_BETTER * here_now.0 && new_now.0 > 0.08;
        self.other = if left || new.0 > BETTER * here.0 && new.0 > 0.04 { self.other + 1 } else { 0 };
        if self.other >= TIMES || (self.other > 0 && self.steady < 0.2) {
            if left {
                self.long.of.clone_from(&self.short.of);
                self.long.much.clone_from(&self.short.much);
            }
            self.period = if left { exact(&now, new_now.1) } else { exact(&song, new.1) };
            self.other = 0;
        } else if here.0 > 0.04 {
                // (One that glides, by what is heard now.)
            let (by_song, by_now) = (exact(&song, here.1), exact(&now, here_now.1));
            let glides = (by_now / by_song - 1.0).abs() > 0.02 && here_now.0 > 0.8 * new_now.0 && here_now.0 > 0.15;
            self.glides = if glides { self.glides + 1 } else { 0 };
            if self.glides >= 3 * TIMES {
                self.long.of.clone_from(&self.short.of);
                self.long.much.clone_from(&self.short.much);
            }
            self.period += (if self.glides >= 3 * TIMES { by_now } else { by_song } - self.period) * 0.5;
        }
    }
}
