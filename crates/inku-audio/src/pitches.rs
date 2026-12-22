//! The sound by finer pitch steps: each pitch range of `Sound::bands` in `FINE_PER_BAND` parts,
//! every one against how loud it has been lately. The low ones go through filters (the transform
//! cannot tell them apart), the rest is read from the spectrum that is there anyway.

use crate::analysis::{FLOOR, Filter, fade};
use crate::{BANDS, FINE, FINE_PER_BAND};

/// The ranges (of `Sound::bands`) whose parts are filtered.
const FILTERED: usize = 6;

pub(crate) struct Pitches {
    limits: [f32; FINE + 1],
    lows: [Filter; FILTERED * FINE_PER_BAND],
    peaks: [f32; FINE],
    means: [f32; FINE],
}

impl Pitches {
    /// `ranges`: the limits of `Sound::bands` (Hz).
    pub(crate) fn new(ranges: &[f32; BANDS + 1]) -> Pitches {
        let limits: [f32; FINE + 1] = std::array::from_fn(|i| {
            let (b, part) = ((i / FINE_PER_BAND).min(BANDS - 1), i as f32 / FINE_PER_BAND as f32);
            ranges[b] * (ranges[b + 1] / ranges[b]).powf(part - b as f32)
        });
        Pitches { limits, lows: std::array::from_fn(|i| Filter::new(limits[i], limits[i + 1])), peaks: [0.0; FINE], means: [0.0; FINE] }
    }

    pub(crate) fn push(&mut self, x: f32) {
        self.lows.iter_mut().for_each(|low| low.push(x));
    }

    /// Once a hop. `power`: the energy of the spectrum between two frequencies (Hz), as amplitude squared.
    pub(crate) fn look(&mut self, power: impl Fn(f32, f32) -> f32, shown: &mut [[f32; FINE_PER_BAND]; BANDS]) {
        let now: [f32; FINE] = std::array::from_fn(|i| match self.lows.get_mut(i) {
            Some(low) => low.look(),
            None => power(self.limits[i], self.limits[i + 1]).sqrt(),
        });
        for (peak, now) in self.peaks.iter_mut().zip(&now) {
            *peak = (*peak * fade(6.0)).max(*now);
        }
        let loudest = self.peaks.iter().fold(0.0f32, |a, &b| a.max(b));
        for (i, shown) in shown.as_flattened_mut().iter_mut().enumerate() {
            // (What only leaks over from its neighbours stays low, as in `Sound::bands`.)
            let beside = self.peaks[i.saturating_sub(4)..(i + 5).min(FINE)].iter().fold(0.0f32, |a, &b| a.max(b));
            let floor = (loudest * 0.03).max(beside * 0.3);
            let level = if now[i] < FLOOR { 0.0 } else { (now[i] / self.peaks[i].max(floor)).min(1.0) };
            self.means[i] += (level - self.means[i]) * (1.0 - fade(2.0));
            let base = 0.5 * self.means[i];
            *shown = ((level - base) / (1.0 - base)).max(0.0).max(*shown * fade(0.05));
            if *shown < 1e-3 {
                *shown = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::analysis::{Analyser, RATE};
    use crate::FINE_PER_BAND;
    use std::f32::consts::TAU;

    #[test]
    fn close_notes_are_told_apart() {
        let top = |hz: f32| {
            let s = Analyser::new().push((0..RATE).map(|i| (i as f32 * hz / RATE as f32 * TAU).sin() * 0.4).map(|v| (v, v))).unwrap();
            let fine = s.fine.as_flattened();
            (0..fine.len()).max_by(|&a, &b| fine[a].total_cmp(&fine[b])).unwrap()
        };
        // Each of these lies in the next part of the same range or the one after.
        let all: Vec<usize> = [50.0, 66.0, 125.0, 150.0, 172.0, 380.0, 470.0, 800.0, 950.0, 5000.0, 6000.0, 6800.0].map(top).to_vec();
        assert!(all.windows(2).all(|w| w[0] < w[1]), "{all:?}");
        assert_eq!((top(150.0) / FINE_PER_BAND, top(950.0) / FINE_PER_BAND), (3, 8));
    }
}
