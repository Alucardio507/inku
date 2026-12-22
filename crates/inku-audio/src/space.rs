//! The room the music is in: how wide each pitch range is between the two sides, how long sounds
//! ring on after they were struck (reverb), whether they come back as an echo and after how long,
//! how near it all seems.

use crate::analysis::{FLOOR, RATE};
use crate::fft::Fft;
use crate::{BANDS, Sound, ramp};

/// Echoes are looked for in sound taken this much more coarsely (12 kHz), so many samples at once
/// (1.4 s), every so many looks.
const COARSER: usize = 4;
const HELD: usize = 16384;
const EVERY: u32 = 32;
/// How long after the sound an echo comes, at least and at most (s).
const SOON: f32 = 0.055;
const LATE: f32 = 0.45;

pub(crate) struct Space {
    falls: [Fall; BANDS],
    /// How long sounds take to fade by 60 dB (s).
    tail: f32,
    echoes: Echoes,
}

/// One pitch range fading after a sound: loudness (dB, eased), where the fall began, the least
/// since, where the part measured began, and for how long that has been going on (s).
#[derive(Clone, Copy, Default)]
struct Fall {
    level: f32,
    top: f32,
    low: f32,
    from: f32,
    lasted: f32,
}

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

impl Space {
    pub(crate) fn new() -> Space {
        Space { falls: [Fall { level: -90.0, top: -90.0, low: -90.0, from: -90.0, ..Fall::default() }; BANDS], tail: 0.0, echoes: Echoes::new() }
    }

    pub(crate) fn push(&mut self, middle: f32) {
        self.echoes.push(middle);
    }

    /// Once a hop of `dt` seconds. `loud`: each range's amplitude; `alike`: how much its two sides
    /// have in common, 1 = all .. 0 = nothing .. -1 = the opposite.
    pub(crate) fn look(&mut self, dt: f32, loud: &[f32; BANDS], alike: &[f32; BANDS], sound: &mut Sound) {
        let heard = sound.volume > 0.02;
        for (b, shown) in sound.apart.iter_mut().enumerate() {
            let goal = if loud[b] > FLOOR { (1.0 - alike[b]).clamp(0.0, 1.0) } else { 0.0 };
            ease(shown, goal, dt, 0.2);
            if *shown < 1e-3 {
                *shown = 0.0;
            }
        }
        // Reverb: once a sound has fallen well below its top, how fast the rest of it goes.
        // (The struck string or drum itself fades faster; a held note does not fall at all.)
        for (fall, loud) in self.falls.iter_mut().zip(loud).skip(4).take(10) {
            ease(&mut fall.level, 20.0 * loud.max(1e-5).log10(), dt, 0.03);
            fall.low = fall.low.min(fall.level);
            let gone = fall.from - fall.low;
            let struck = fall.level > fall.low + 3.0; // (the next sound; a hall's own murmur is less)
            if fall.lasted > 0.1 && (struck || gone > 14.0) && gone > 2.0 && fall.top > -60.0 {
                let tail = (60.0 * fall.lasted / gone).min(5.0);
                self.tail += (tail - self.tail) * 0.08;
                (fall.top, fall.low, fall.from, fall.lasted) = (fall.level, fall.level, fall.level, 0.0);
            } else if struck || fall.level >= fall.top {
                (fall.top, fall.low, fall.from, fall.lasted) = (fall.level, fall.level, fall.level, 0.0);
            } else if fall.top - fall.low < 6.0 {
                (fall.from, fall.lasted) = (fall.low, 0.0);
            } else {
                fall.lasted += dt;
            }
        }
        let goal = if heard { ramp(0.35, 2.2, self.tail) } else { 0.0 };
        ease(&mut sound.tail, goal, dt, 0.6);
        let echo = self.echoes.look(heard);
        // (Between two far apart plucks there is none to find, and yet it is still that room.)
        let much = echo.map_or(0.0, |(_, much)| much);
        let tau = if much > sound.echo { 0.5 } else { 2.5 };
        ease(&mut sound.echo, much, dt, tau);
        if let Some((after, _)) = echo {
            sound.echo_after = after;
        }
        // Near: dry, loud and in the middle. Far: a wet, wide, soft sound.
        let near = (1.0 - 0.55 * sound.tail - 0.35 * sound.wide - 0.2 * sound.echo).max(0.0) * (0.4 + 0.6 * sound.volume);
        ease(&mut sound.near, if heard { near } else { 0.0 }, dt, 0.5);
        for v in [&mut sound.tail, &mut sound.echo, &mut sound.near] {
            if *v < 1e-3 {
                *v = 0.0;
            }
        }
    }
}

/// Finds a sound that comes back: the recording matches itself, moved by the echo's delay. All
/// pitches count the same for this, or every held note would match itself too.
struct Echoes {
    recent: Vec<f32>,
    at: usize,
    sum: f32,
    many: usize,
    looks: u32,
    fft: Fft,
    shape: Vec<f32>,
    /// How well anything can match itself at each delay (less and less of it overlaps).
    most: Vec<f32>,
    work: Vec<(f32, f32)>,
    /// The echo last found (delay in samples, strength), and how often in a row.
    found: Option<(usize, f32)>,
    sure: u32,
}

impl Echoes {
    fn new() -> Echoes {
        let shape: Vec<f32> = (0..HELD).map(|i| 0.5 - 0.5 * (i as f32 / HELD as f32 * std::f32::consts::TAU).cos()).collect();
        let fft = Fft::new(HELD * 2);
        let mut work = vec![(0.0, 0.0); HELD * 2];
        work.iter_mut().zip(&shape).for_each(|(w, s)| w.0 = *s);
        fft.run(&mut work);
        work.iter_mut().for_each(|w| *w = (w.0 * w.0 + w.1 * w.1, 0.0));
        fft.run(&mut work);
        let most = work[..HELD].iter().map(|w| (w.0 / work[0].0).max(1e-3)).collect();
        Echoes { recent: vec![0.0; HELD], at: 0, sum: 0.0, many: 0, looks: 0, fft, shape, most, work, found: None, sure: 0 }
    }

    fn push(&mut self, x: f32) {
        self.sum += x;
        self.many += 1;
        if self.many == COARSER {
            self.recent[self.at] = self.sum / COARSER as f32;
            self.at = (self.at + 1) % HELD;
            (self.sum, self.many) = (0.0, 0);
        }
    }

    /// Once a hop: the echo there is (s, 0..1).
    fn look(&mut self, heard: bool) -> Option<(f32, f32)> {
        const HZ: f32 = RATE as f32 / COARSER as f32;
        self.looks += 1;
        if self.looks.is_multiple_of(EVERY) {
            let now = if heard { self.search() } else { None };
            match (now, self.found) {
                (Some((a, much)), Some((b, before))) if a.abs_diff(b) <= 24 => {
                    self.found = Some((a, before + (much - before) * 0.5));
                    self.sure = (self.sure + 1).min(5);
                }
                // (One look without it, or with another one, is not the end of it.)
                (_, Some(_)) if self.sure > 0 => self.sure -= 1,
                (now, _) => (self.found, self.sure) = (now, 0),
            }
        }
        self.found.filter(|_| self.sure > 0).map(|(at, much)| (at as f32 / HZ, much))
    }

    fn search(&mut self) -> Option<(usize, f32)> {
        const HZ: f32 = RATE as f32 / COARSER as f32;
        const AROUND: usize = 96;
        for (i, w) in self.work.iter_mut().enumerate() {
            *w = if i < HELD { (self.recent[(self.at + i) % HELD] * self.shape[i], 0.0) } else { (0.0, 0.0) };
        }
        self.fft.run(&mut self.work);
        let n = self.work.len();
        let power: Vec<f32> = self.work[..=n / 2].iter().map(|w| w.0 * w.0 + w.1 * w.1).collect();
        // Every pitch as loud as the next, but the comb an echo cuts into them left in.
        let mut sum = vec![0.0f64; power.len() + 1];
        for (i, p) in power.iter().enumerate() {
            sum[i + 1] = sum[i] + *p as f64;
        }
        let floor = sum[power.len()] / power.len() as f64 * 1e-5 + 1e-12;
        for i in 0..power.len() {
            let (from, to) = (i.saturating_sub(AROUND), (i + AROUND + 1).min(power.len()));
            let mean = (sum[to] - sum[from]) / (to - from) as f64 + floor;
            // (No one note may count for more than a few others.)
            let v = ((power[i] as f64 / mean) as f32).min(6.0);
            self.work[i] = (v, 0.0);
            self.work[(n - i) % n] = (v, 0.0);
        }
        self.fft.run(&mut self.work);
        let whole = self.work[0].0.max(1e-9);
        let alike = |d: usize| self.work[d].0 / whole / self.most[d];
        let (from, to) = ((SOON * HZ) as usize, (LATE * HZ) as usize);
        let best = (from..to).max_by(|&a, &b| alike(a).total_cmp(&alike(b)))?;
        let usual = ((from..to).map(|d| alike(d).powi(2)).sum::<f32>() / (to - from) as f32).sqrt();
        let much = alike(best);
        // (What comes back as strong the time after is no echo but a loop: that is the rhythm.)
        let again = (best * 2 - 6..=best * 2 + 6).map(alike).fold(0.0f32, f32::max);
        (much > 0.10 && much > 7.0 * usual && again < 0.75 * much).then_some((best, ramp(0.04, 0.45, much)))
    }
}

#[cfg(test)]
mod tests {
    use crate::Sound;
    use crate::analysis::{Analyser, RATE};
    use std::f32::consts::TAU;

    fn noise(seed: &mut u32) -> f32 {
        *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *seed as i32 as f32 / i32::MAX as f32
    }

    /// Plucks at uneven times, each of its own notes, `seconds` of them.
    fn plucks(seconds: f32) -> Vec<f32> {
        let mut out = vec![0.0f32; (seconds * RATE as f32) as usize];
        let (mut seed, mut at) = (7, 0);
        while at < out.len() {
            let hz = 220.0 * (noise(&mut seed) * 1.5).exp2();
            for i in 0..(0.12 * RATE as f32) as usize {
                let t = i as f32 / RATE as f32;
                let Some(o) = out.get_mut(at + i) else { break };
                *o += ((TAU * hz * t).sin() + 0.5 * (TAU * hz * 2.76 * t).sin() + 0.6 * noise(&mut seed) * (-t * 60.0).exp()) * (-t * 35.0).exp() * 0.3;
            }
            at += ((0.33 + 0.12 * noise(&mut seed)) * RATE as f32) as usize;
        }
        out
    }

    fn hear(x: &[f32]) -> Sound {
        Analyser::new().push(x.iter().map(|&v| (v, v))).unwrap()
    }

    fn echoed(x: &[f32], after: f32, much: f32) -> Vec<f32> {
        let d = (after * RATE as f32) as usize;
        let mut out = x.to_vec();
        for i in d..out.len() {
            out[i] += out[i - d] * much;
        }
        out
    }

    #[test]
    fn an_echo_is_found_with_its_delay_and_a_dry_sound_has_none() {
        let dry = plucks(8.0);
        assert!(hear(&dry).echo < 0.1, "{}", hear(&dry).echo);
        for after in [0.12, 0.31] {
            let s = hear(&echoed(&dry, after, 0.5));
            assert!(s.echo > 0.3 && (s.echo_after - after).abs() < 0.004, "{after}: {} {}", s.echo, s.echo_after);
        }
    }

    #[test]
    fn a_loop_and_a_held_note_are_no_echo() {
        let s = Analyser::new().push(crate::demo::beat().take(RATE as usize * 10)).unwrap();
        assert!(s.echo < 0.1, "{}", s.echo);
        let note: Vec<f32> = (0..5 * RATE).map(|i| (i as f32 * 330.0 / RATE as f32 * TAU).sin() * 0.4).collect();
        assert!(hear(&note).echo < 0.1, "{}", hear(&note).echo);
    }

    #[test]
    fn a_hall_rings_on_and_a_dry_room_does_not() {
        let dry = plucks(8.0);
        // (A hall: noise fading over 1.8 s, as many reflections as there are samples; thinned out.)
        let mut seed = 3;
        let taps: Vec<(usize, f32)> = (0..900).map(|i| {
            let t = i as f32 / 900.0 * 1.5;
            ((t * RATE as f32) as usize + (noise(&mut seed).abs() * 70.0) as usize, noise(&mut seed) * 0.16 * (-6.9 * t / 1.8).exp())
        }).collect();
        let mut wet = dry.clone();
        for &(d, g) in &taps {
            for (w, x) in wet[d..].iter_mut().zip(&dry) {
                *w += x * g;
            }
        }
        let (dry, wet) = (hear(&dry), hear(&wet));
        assert!(dry.tail < 0.2 && wet.tail > dry.tail + 0.25 && wet.near < dry.near, "{} {}, {} {}", dry.tail, wet.tail, dry.near, wet.near);
    }

    #[test]
    fn a_wide_range_is_told_from_a_middle_one() {
        let mut seed = 1;
        let same = Analyser::new().push((0..2 * RATE).map(|_| { let v = noise(&mut seed) * 0.3; (v, v) })).unwrap();
        let wide = Analyser::new().push((0..2 * RATE).map(|_| (noise(&mut seed) * 0.3, noise(&mut seed) * 0.3))).unwrap();
        for b in 5..16 {
            assert!(same.apart[b] < 0.05 && wide.apart[b] > 0.6, "{b}: {} {}", same.apart[b], wide.apart[b]);
        }
        // A sound on one side only is a sound to the side, not a wide one.
        let left = Analyser::new().push((0..RATE).map(|_| (noise(&mut seed) * 0.3, 0.0))).unwrap();
        assert!(left.apart[8] < 0.05 && left.pan[8] < -0.9, "{} {}", left.apart[8], left.pan[8]);
    }

    #[test]
    fn a_filter_opening_is_a_sweep() {
        let sweep = |from: f32, to: f32| {
            let mut turn = 0.0f32;
            Analyser::new().push((0..2 * RATE).map(|i| {
                turn += from * (to / from).powf(i as f32 / (2 * RATE) as f32) / RATE as f32;
                let v = (turn.fract() * TAU).sin() * 0.4;
                (v, v)
            })).unwrap().sweep
        };
        assert!(sweep(200.0, 6000.0) > 0.4 && sweep(6000.0, 200.0) < -0.4, "{} {}", sweep(200.0, 6000.0), sweep(6000.0, 200.0));
    }
}
