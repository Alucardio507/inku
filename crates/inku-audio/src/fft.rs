//! A small radix-2 FFT: one size, its tables made once.

use std::f32::consts::TAU;

pub(crate) struct Fft {
    /// (cos, -sin) of each step of a turn, half a turn of them.
    turns: Vec<(f32, f32)>,
}

impl Fft {
    /// `size`: a power of two.
    pub(crate) fn new(size: usize) -> Fft {
        assert!(size.is_power_of_two() && size >= 2);
        Fft { turns: (0..size / 2).map(|i| (i as f32 / size as f32 * TAU).cos()).zip((0..size / 2).map(|i| -(i as f32 / size as f32 * TAU).sin())).collect() }
    }

    /// The transform of `x` (re, im), in place.
    pub(crate) fn run(&self, x: &mut [(f32, f32)]) {
        let n = x.len();
        assert_eq!(n, self.turns.len() * 2);
        let shift = usize::BITS - n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> shift;
            if i < j {
                x.swap(i, j);
            }
        }
        let mut half = 1;
        while half < n {
            let step = n / (2 * half);
            for block in x.chunks_exact_mut(2 * half) {
                let (lo, hi) = block.split_at_mut(half);
                for (i, (a, b)) in lo.iter_mut().zip(hi).enumerate() {
                    let (c, s) = self.turns[i * step];
                    let t = (b.0 * c - b.1 * s, b.0 * s + b.1 * c);
                    *b = (a.0 - t.0, a.1 - t.1);
                    *a = (a.0 + t.0, a.1 + t.1);
                }
            }
            half *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_the_plain_sum() {
        let n = 32;
        let x: Vec<(f32, f32)> = (0..n).map(|i| ((i * 7 % 11) as f32 - 5.0, (i * 5 % 13) as f32 - 6.0)).collect();
        let mut fast = x.clone();
        Fft::new(n).run(&mut fast);
        for (k, got) in fast.iter().enumerate() {
            let want = x.iter().enumerate().fold((0.0, 0.0), |(re, im), (i, v)| {
                let (s, c) = (-((i * k % n) as f32) / n as f32 * TAU).sin_cos();
                (re + v.0 * c - v.1 * s, im + v.0 * s + v.1 * c)
            });
            assert!((got.0 - want.0).abs() < 1e-3 && (got.1 - want.1).abs() < 1e-3, "{k}: {got:?} {want:?}");
        }
    }
}
