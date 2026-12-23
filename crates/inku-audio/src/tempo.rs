//! The tempo: how the last seconds repeat. Every sudden rise in any pitch range counts, not the
//! kicks alone (they are off the beat as often as on it), and the time from beat to beat is the
//! one after which the rises come again, and after twice and four times as long (three times counts less:
//! or three halves of a beat would do as well as one). Whether that, twice or half as fast is the beat is
//! told by the drums (`DRUMS`), and where they do not say, by where people tap (`LIKELY`).

use crate::BANDS;
use crate::analysis::{HOP, RATE};

/// Looks kept (8 s), and how soon older ones count less (looks).
const KEPT: usize = 750;
const OLD: f32 = 230.0;
/// Looks between two times it is worked out, and how many are needed at first (2.5 s).
const EVERY: usize = 32;
const ENOUGH: usize = 234;
/// From beat to beat (s): the shortest and the longest there is, and how many are tried.
const SHORTEST: f32 = 0.31;
const LONGEST: f32 = 1.05;
const TRIED: usize = 160;
/// Where people tap when it could be twice or half as fast (s), and how far from it they go (octaves).
const LIKELY: f32 = 0.5;
const SPREAD: f32 = 1.0;
/// After how many beats the rises have to come again, and how much each counts.
const AGAIN: [(f32, f32); 4] = [(1.0, 1.0), (2.0, 1.0), (3.0, 0.4), (4.0, 1.0)];
/// How much the drums count next to all that rises.
const DRUMS: f32 = 1.2;
/// How much worse a time is of which half would do for the drums.
const TWICE: f32 = 0.2;
/// How much better one is after which itself they come, not only after some of it.
const OWN: f32 = 0.15;
/// Which of `Tempo::rises` is all that rises, and how much wider a drum's place is taken (it is noticed a look sooner or later).
const ALL: usize = 0;
const BELL: [f32; 5] = [0.1, 0.24, 0.32, 0.24, 0.1];
/// Another tempo has to be this much better, this many times in a row.
const BETTER: f32 = 1.12;
const TIMES: u32 = 2;

pub(crate) struct Tempo {
    /// How much rose at each look, newest at the end; and how much of that was drums (kicks and snares).
    rises: Vec<[f32; 2]>,
    before: [[f32; BANDS]; 2],
    looks: usize,
    quiet: usize,
    other: u32,
    /// How well the last look at it fitted, 0..1.
    fits: f32,
    pub(crate) period: f32,
    /// How sure that is, 0..1.
    pub(crate) steady: f32,
}

impl Tempo {
    pub(crate) fn new() -> Tempo {
        Tempo { rises: Vec::with_capacity(2 * KEPT), before: [[0.0; BANDS]; 2], looks: 0, quiet: 0, other: 0, fits: 0.0, period: 0.5, steady: 0.0 }
    }

    /// `loud`: each range's loudness, `peaks`: its loudest lately; `heard`: whether there is any sound;
    /// `drum`: how hard a kick or a snare that began just now is, 0 = none did.
    pub(crate) fn advance(&mut self, loud: &[f32; BANDS], peaks: &[f32; BANDS], heard: bool, drum: f32) {
        let loudest = peaks.iter().fold(1e-6f32, |a, &b| a.max(b));
        // (By how it is heard, not by its energy: a soft hat counts too.)
        let now: [f32; BANDS] = std::array::from_fn(|b| (1.0 + 20.0 * loud[b] / peaks[b].max(0.05 * loudest)).ln());
        let rise = (0..BANDS).map(|b| (now[b] - self.before[1][b]).max(0.0) * if b < 3 { 2.0 } else { 1.0 }).sum::<f32>();
        self.before = [now, self.before[0]];
        self.quiet = if heard { 0 } else { self.quiet + 1 };
        if self.quiet > 100 {
            self.rises.clear(); // (what comes next is another song)
            self.fits = 0.0;
        } else {
            if self.rises.len() == 2 * KEPT {
                self.rises.drain(..KEPT);
            }
            self.rises.push([rise, drum]);
        }
        self.looks += 1;
        if self.looks.is_multiple_of(EVERY) && self.rises.len() >= ENOUGH {
            self.look();
        }
        self.steady += (self.fits - self.steady) * (1.0 - (-(HOP as f32) / RATE as f32 / 0.5).exp());
    }

    /// How alike one kind of rises is to itself so many looks ago, 1 = the same.
    fn alike(&self, kind: usize) -> Vec<f32> {
        let kept = &self.rises[self.rises.len().saturating_sub(KEPT)..];
        let n = kept.len();
        let mean = kept.iter().map(|r| r[kind]).sum::<f32>() / n as f32;
        // (Each a little wider than one look: a period is no whole number of them.)
        let at = |i: usize| kept[i][kind] - mean;
        let v: Vec<f32> = (0..n)
            .map(|i| {
                let near = if kind == ALL { 0.25 * at(i.saturating_sub(1)) + 0.5 * at(i) + 0.25 * at((i + 1).min(n - 1)) } else { (0..5).map(|j| at((i + j).saturating_sub(2).min(n - 1)) * BELL[j]).sum::<f32>() };
                near * (-((n - 1 - i) as f32) / (2.0 * OLD)).exp()
            })
            .collect();
        let most = ((4.0 * LONGEST * RATE as f32 / HOP as f32) as usize + 2).min(2 * n / 3);
        // (The energy up to each look.)
        let mut sums = vec![0.0f32; n + 1];
        (0..n).for_each(|i| sums[i + 1] = sums[i] + v[i] * v[i]);
        (0..=most)
            .map(|lag| {
                let (new, old) = (&v[lag..], &v[..n - lag]);
                new.iter().zip(old).map(|(a, b)| a * b).sum::<f32>() / ((sums[n] - sums[lag]) * sums[n - lag]).sqrt().max(1e-9)
            })
            .collect()
    }

    fn look(&mut self) {
        let [all, drums] = [ALL, 1].map(|kind| self.alike(kind));
        let after = |alike: &[f32], seconds: f32| {
            let x = seconds * RATE as f32 / HOP as f32;
            let i = x as usize;
            (i + 1 < alike.len()).then(|| alike[i] + (alike[i + 1] - alike[i]) * x.fract())
        };
        let again = |alike: &[f32], period: f32| {
            let (sum, many) = AGAIN.iter().filter_map(|&(k, much)| Some((after(alike, k * period)? * much, much))).fold((0.0, 0.0f32), |(s, m), (v, w)| (s + v, m + w));
            (sum / many.max(1.0)).max(0.0)
        };
        // The beat is the shortest time after which the drums come again: twice as long is no better.
        let twice = |period: f32| if 0.5 * period > 0.96 * SHORTEST { after(&drums, 0.5 * period).unwrap_or(0.0).max(0.0) } else { 0.0 };
        let score = |period: f32| {
            (again(&all, period) + DRUMS * again(&drums, period)) / (1.0 + DRUMS) * (1.0 - TWICE * twice(period)) * (1.0 + OWN * after(&drums, period).unwrap_or(0.0).max(0.0)) / (1.0 + OWN) * (-0.5 * ((period / LIKELY).log2() / SPREAD).powi(2)).exp()
        };
        let tried = |i: usize| SHORTEST * (LONGEST / SHORTEST).powf(i as f32 / (TRIED - 1) as f32);
        let top = |all: &mut dyn Iterator<Item = f32>| all.map(|p| (score(p), p)).max_by(|a, b| a.0.total_cmp(&b.0));
        let best = |near: Option<f32>| top(&mut (0..TRIED).map(tried).filter(|p| near.is_none_or(|n| (p / n - 1.0).abs() < 0.05))).unwrap_or((0.0, self.period));
        // (To a tenth of a beat a minute: between those tried, by the longest times alone.)
        let exact = |p: f32| {
            let fits = |p: f32| after(&all, 4.0 * p).or(after(&all, 2.0 * p)).unwrap_or(0.0);
            (-12..=12).map(|i| p * (1.0 + 0.0008 * i as f32)).max_by(|a, b| fits(*a).total_cmp(&fits(*b))).unwrap_or(p)
        };
        let (new, here) = (best(None), best(Some(self.period)));
        self.fits = crate::ramp(0.04, 0.3, new.0);
        self.other = if new.0 > BETTER * here.0 && new.0 > 0.04 { self.other + 1 } else { 0 };
        if self.other >= TIMES || (self.other > 0 && self.steady < 0.2) {
            (self.period, self.other) = (exact(new.1), 0);
        } else if here.0 > 0.04 {
            self.period += (exact(here.1) - self.period) * 0.5;
        }
    }
}
