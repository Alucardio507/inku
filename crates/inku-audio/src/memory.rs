//! What came before: the parts of a song (recognised when they come back, each with how intense
//! it is next to the others), which pitch ranges
//! have been rare lately, and the tempo.

use crate::BANDS;

/// Parts remembered; the one longest gone makes room.
const PARTS: usize = 8;
/// A part lasts at least this long (s), and another sound has to hold this long to be the next.
const LEAST: f32 = 6.0;
const SETTLE: f32 = 3.0;
/// How far apart (root mean square over the ranges) two sounds are different parts, and how near
/// a remembered one has to be to be the same.
const APART: f32 = 0.16;
const SAME: f32 = 0.11;

struct Part {
    sound: [f32; BANDS],
    number: u32,
    left_at: f32,
    /// How loud it is, as it has been heard so far.
    level: f32,
}

/// The part playing, as `Memory::part` tells it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Place {
    pub(crate) number: u32,
    /// How intense it is next to the most intense part heard, 0..1.
    pub(crate) lift: f32,
    /// Changes of part so far, and whether this one was heard before.
    pub(crate) changes: u32,
    pub(crate) known: bool,
}

pub(crate) struct Memory {
    clock: f32,
    /// The loudest each range has been (it fades over a minute), and the balance of the ranges
    /// against that, over some seconds.
    peaks: [f32; BANDS],
    now: [f32; BANDS],
    parts: Vec<Part>,
    here: usize,
    next_number: u32,
    since_change: f32,
    apart: f32,
    /// How much of each range there usually is.
    usual: [f32; BANDS],
    changes: u32,
    known: bool,
}

fn distance(a: &[f32; BANDS], b: &[f32; BANDS]) -> f32 {
    (a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f32>() / BANDS as f32).sqrt()
}

impl Memory {
    pub(crate) fn new() -> Memory {
        Memory { clock: 0.0, peaks: [0.0; BANDS], now: [0.0; BANDS], parts: Vec::new(), here: 0, next_number: 0, since_change: 0.0, apart: 0.0, usual: [0.0; BANDS], changes: 0, known: false }
    }

    /// `dt` seconds on, with this loudness per range and over all (0..1). The part playing now:
    /// its number is the same again whenever it comes back.
    pub(crate) fn part(&mut self, dt: f32, loud: &[f32; BANDS], level: f32) -> Place {
        let number = self.which(dt, loud);
        let Some(here) = self.parts.get_mut(self.here) else {
            return Place { number, lift: 1.0, changes: 0, known: false };
        };
        // (Not while it seems to be changing: that is the next part's.)
        if self.apart == 0.0 {
            here.level += (level - here.level) * (1.0 - (-dt / 4.0).exp());
        }
        let most = self.parts.iter().fold(0.05f32, |a, p| a.max(p.level));
        Place { number, lift: (self.parts[self.here].level / most).min(1.0), changes: self.changes, known: self.known }
    }

    fn which(&mut self, dt: f32, loud: &[f32; BANDS]) -> u32 {
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        self.clock += dt;
        self.since_change += dt;
        let loudest = loud.iter().fold(0.0f32, |a, &b| a.max(b));
        if loudest > crate::analysis::FLOOR {
            for ((now, peak), &l) in self.now.iter_mut().zip(&mut self.peaks).zip(loud) {
                *peak = (*peak * (1.0 - k(60.0))).max(l).max(loudest * 0.02);
                *now += ((l / *peak).sqrt() - *now) * k(1.2);
            }
        }
        if self.parts.is_empty() {
            if self.since_change > 3.0 && self.now.iter().any(|&n| n > 0.1) {
                self.parts.push(Part { sound: self.now, number: self.next_number, left_at: 0.0, level: 0.0 });
                self.next_number += 1;
                self.since_change = 0.0;
            }
            return 0;
        }
        let here = &mut self.parts[self.here];
        if distance(&here.sound, &self.now) > APART {
            self.apart += dt;
        } else {
            self.apart = 0.0;
            // (A new part is known by its first seconds, then drifts little.)
            let k = k(if self.since_change < LEAST { 2.0 } else { 12.0 });
            for (s, n) in here.sound.iter_mut().zip(&self.now) {
                *s += (n - *s) * k;
            }
        }
        if self.apart > SETTLE && self.since_change > LEAST {
            here.left_at = self.clock;
            let known = (0..self.parts.len()).filter(|&i| i != self.here).map(|i| (i, distance(&self.parts[i].sound, &self.now))).min_by(|a, b| a.1.total_cmp(&b.1));
            self.changes += 1;
            self.known = matches!(known, Some((_, d)) if d < SAME);
            self.here = match known {
                Some((i, d)) if d < SAME => i,
                _ => {
                    let part = Part { sound: self.now, number: self.next_number, left_at: self.clock, level: 0.0 };
                    self.next_number += 1;
                    if self.parts.len() < PARTS {
                        self.parts.push(part);
                        self.parts.len() - 1
                    } else {
                        let oldest = (0..PARTS).filter(|&i| i != self.here).min_by(|&a, &b| self.parts[a].left_at.total_cmp(&self.parts[b].left_at)).expect("several");
                        self.parts[oldest] = part;
                        oldest
                    }
                }
            };
            (self.apart, self.since_change) = (0.0, 0.0);
        }
        self.parts[self.here].number
    }

    /// How unusual each range's loudness now is, 0..1, against the last half minute.
    pub(crate) fn rare(&mut self, dt: f32, bands: &[f32; BANDS]) -> [f32; BANDS] {
        let k = 1.0 - (-dt / 20.0).exp();
        std::array::from_fn(|b| {
            self.usual[b] += (bands[b] - self.usual[b]) * k;
            (bands[b] * (1.0 - 5.0 * self.usual[b])).clamp(0.0, 1.0)
        })
    }
}

/// The time between beats, found from the beats heard.
pub(crate) struct Tempo {
    since: f32,
    pub(crate) period: f32,
    pub(crate) steady: f32,
}

impl Tempo {
    pub(crate) fn new() -> Tempo {
        Tempo { since: f32::MAX, period: 0.5, steady: 0.0 }
    }

    pub(crate) fn advance(&mut self, dt: f32, beat: bool) {
        self.since += dt;
        if self.since > 4.0 * self.period {
            self.steady *= (-dt / 2.0).exp(); // (it goes on for a while without them)
        }
        if !beat {
            return;
        }
        let gap = std::mem::replace(&mut self.since, 0.0);
        if gap > 4.0 {
            return;
        }
        // The beats heard may be every other one, or two to one: whichever is nearest.
        let count = (gap / self.period).round().max(1.0);
        let one = gap / count;
        if (one / self.period - 1.0).abs() < 0.08 {
            self.period += (one - self.period) * 0.25;
            self.steady += (1.0 - self.steady) * 0.25;
        } else {
            self.steady *= 0.6;
            if self.steady < 0.25 {
                self.period = gap;
                while self.period > 0.8 {
                    self.period *= 0.5;
                }
                while self.period < 0.35 {
                    self.period *= 2.0;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_that_comes_back_is_the_same_one() {
        let verse: [f32; BANDS] = std::array::from_fn(|b| if (4..9).contains(&b) { 0.2 } else { 0.01 });
        let chorus = [0.5; BANDS];
        let mut m = Memory::new();
        let mut play = |sound: &[f32; BANDS]| (0..1200).map(|_| m.part(0.01, sound, sound[6])).last().expect("some");
        play(&chorus); // (how loud it gets, first)
        let first = play(&verse);
        let loud = play(&chorus);
        assert_ne!(first.number, loud.number);
        assert!(!first.known && loud.changes == first.changes + 1);
        let again = play(&verse);
        assert_eq!((again.number, play(&chorus).number, play(&verse).number), (first.number, loud.number, first.number));
        assert!(again.known && again.lift < 0.5 && loud.lift > 0.95, "{again:?} {loud:?}");
    }

    #[test]
    fn the_tempo_is_found_and_held_over_a_missing_beat() {
        let mut t = Tempo::new();
        for i in 0..2000 {
            t.advance(0.01, i % 47 == 0 && i / 47 % 8 != 5);
        }
        assert!((t.period - 0.47).abs() < 0.01 && t.steady > 0.8, "{} {}", t.period, t.steady);
    }

    #[test]
    fn what_was_not_there_before_is_rare() {
        let mut m = Memory::new();
        let usual: [f32; BANDS] = std::array::from_fn(|b| if b < 8 { 0.7 } else { 0.0 });
        for _ in 0..3000 {
            m.rare(0.01, &usual);
        }
        let r = m.rare(0.01, &[0.7; BANDS]);
        assert!(r[2] < 0.05 && r[12] > 0.6, "{r:?}");
    }
}
