//! The sound's own shape: a stretch of it that stands still from look to look, as on an
//! oscilloscope, and its slow part as one line without gaps.

use crate::analysis::{FLOOR, HOP, RATE, fade};
use crate::{GROOVE_A_LOOK, GROOVE_HZ, Sound};

/// Points of a wave, and frames to a point.
const POINTS: usize = 256;
const STEP: usize = 4;
/// How far back a stretch that fits is looked for (points: 5 ms), and how much worse the newest may
/// fit than the oldest of them.
const BACK: usize = POINTS / 4;
const NEWER: f32 = 0.8;
/// Everything above this is taken out of the slow part (Hz).
const SLOW: f32 = 100.0;
const _: () = assert!(HOP / GROOVE_A_LOOK == (RATE as f32 / GROOVE_HZ) as usize);

pub(crate) struct Scope {
    /// The wave last shown (both sides together).
    last: Vec<f32>,
    top: f32,
    low: [f32; 3],
    low_top: f32,
    many: usize,
    fresh: Vec<f32>,
}

impl Scope {
    pub(crate) fn new() -> Scope {
        Scope { last: vec![0.0; POINTS], top: 0.0, low: [0.0; 3], low_top: 0.0, many: 0, fresh: Vec::with_capacity(GROOVE_A_LOOK) }
    }

    pub(crate) fn push(&mut self, middle: f32) {
        const K: f32 = std::f32::consts::TAU * SLOW / RATE as f32;
        let mut x = middle;
        for low in &mut self.low {
            *low += (x - *low) * K / (1.0 + K);
            x = *low;
        }
        self.many += 1;
        if self.many == HOP / GROOVE_A_LOOK {
            self.many = 0;
            self.fresh.push(x);
        }
    }

    /// Once a hop. `frame(i)`: the frame `i` before the newest.
    pub(crate) fn look(&mut self, frame: impl Fn(usize) -> (f32, f32), sound: &mut Sound) {
        sound.looks = sound.looks.wrapping_add(1);
        // The stretch that looks most like the last one, a new one rather than an old one: what is
        // struck now is to be seen now.
        let point = |i: usize| {
            let (l, r) = (0..STEP).map(|k| frame((2 * POINTS - 1 - i) * STEP + k)).fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
            (l / STEP as f32, r / STEP as f32)
        };
        let all: Vec<(f32, f32)> = (0..2 * POINTS).map(point).collect();
        let like = |from: usize| (0..POINTS).step_by(3).map(|i| self.last[i] * (all[from + i].0 + all[from + i].1)).sum::<f32>();
        let known = self.last.iter().step_by(3).map(|v| v * v).sum::<f32>();
        let size = |from: usize| (0..POINTS).step_by(3).map(|i| (all[from + i].0 + all[from + i].1).powi(2)).sum::<f32>();
        let fit = |from: usize| like(from) / (known * size(from)).sqrt().max(1e-9) + NEWER * (from + BACK - POINTS) as f32 / BACK as f32;
        let fits: Vec<f32> = (POINTS - BACK..=POINTS).map(fit).collect();
        // (Of two as good the newer one.)
        let from = POINTS - BACK + (0..=BACK).max_by(|&a, &b| fits[a].total_cmp(&fits[b])).expect("some");
        let now = &all[from..from + POINTS];
        let top = now.iter().fold(0.0f32, |a, v| a.max(v.0.abs()).max(v.1.abs()));
        self.top = (self.top * fade(3.0)).max(top);
        let much = if self.top > FLOOR { 1.0 / self.top } else { 0.0 };
        let [left, right] = &mut sound.wave;
        for (((l, r), last), v) in left.as_flattened_mut().iter_mut().zip(right.as_flattened_mut()).zip(&mut self.last).zip(now) {
            (*l, *r) = (v.0 * much, v.1 * much);
            // (Slowly, or it would run along with every new note.)
            *last = 0.6 * *last + 0.4 * (v.0 + v.1) * 0.5 * much;
        }
        self.low_top = self.fresh.iter().fold(self.low_top * fade(4.0), |a, v| a.max(v.abs()));
        // (Music without bass has next to none here, rather than a little made large.)
        let much = if self.low_top > FLOOR { 1.0 / self.low_top.max(0.2 * self.top) } else { 0.0 };
        sound.groove.rotate_left(1);
        for (to, v) in sound.groove.last_mut().expect("some").iter_mut().zip(self.fresh.drain(..)) {
            *to = v * much;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::analysis::{Analyser, HOP, RATE};
    use crate::{GROOVE_A_LOOK, GROOVE_HZ, Sound};
    use std::f32::consts::TAU;

    #[test]
    fn a_held_note_stands_still() {
        let mut a = Analyser::new();
        let mut all: Vec<Sound> = Vec::new();
        for i in 0..RATE as usize {
            let v = (i as f32 * 220.0 / RATE as f32 * TAU).sin() * 0.3;
            all.extend(a.push([(v, 0.5 * v)]));
        }
        let [x, y] = [all.len() - 1, all.len() - 2].map(|i| all[i].wave);
        for (a, b) in x[0].as_flattened().iter().zip(y[0].as_flattened()) {
            assert!((a - b).abs() < 0.12, "{a} {b}");
        }
        // (Each side by itself.)
        let most = |w: &[[f32; 32]; 8]| w.as_flattened().iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(most(&x[0]) > 0.95 && (most(&x[1]) - 0.5).abs() < 0.05);
    }

    /// A sudden sound is in the wave at the very next look.
    #[test]
    fn a_hit_is_seen_at_once() {
        let mut a = Analyser::new();
        let hum = |i: usize| (i as f32 * 200.0 / RATE as f32 * TAU).sin() * 0.05;
        let before = a.push((0..RATE as usize).map(|i| (hum(i), hum(i)))).unwrap().wave;
        let bang = |i: usize| hum(i) + 0.6 * (i as f32 * 900.0 / RATE as f32 * TAU).sin();
        let after = a.push((0..HOP * 3 / 2).map(|i| (bang(i), bang(i)))).unwrap().wave;
        let most = |w: &[[f32; 32]; 8]| w.as_flattened().iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let steep = |w: &[[f32; 32]; 8]| w.as_flattened().windows(2).map(|w| (w[0] - w[1]).abs()).sum::<f32>();
        assert!(most(&after[0]) > 0.9 && steep(&after[0]) > 1.3 * steep(&before[0]), "{} {}", steep(&after[0]), steep(&before[0]));
    }

    #[test]
    fn the_slow_part_goes_on_from_look_to_look() {
        let mut a = Analyser::new();
        let mut line: Vec<f32> = Vec::new();
        for i in 0..RATE as usize {
            let t = i as f32 / RATE as f32;
            let v = (t * 60.0 * TAU).sin() * 0.3 + (t * 3000.0 * TAU).sin() * 0.3;
            if let Some(s) = a.push([(v, v)]) {
                line.extend(s.groove.last().unwrap());
            }
        }
        assert_eq!(line.len(), RATE as usize / HOP * GROOVE_A_LOOK);
        // 60 Hz and nothing else: it crosses the middle 120 times a second.
        let half = &line[line.len() / 2..];
        let crossings = half.windows(2).filter(|w| w[0] * w[1] < 0.0).count() as f32 / (half.len() as f32 / GROOVE_HZ);
        assert!((crossings - 120.0).abs() < 5.0, "{crossings}");
    }
}
