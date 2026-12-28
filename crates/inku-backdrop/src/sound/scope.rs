//! The sound's own shape (scope.wgsl): the main line round the canvas (`line` says where it goes),
//! and the spiral, the bass written as a groove by a needle that goes
//! round the canvas once a beat, so that every beat comes to stand beside the one before.

use super::super::tune::K;
use super::line::{Line, WAVE};
use super::{Heard, fours, smoothstep};
use inku_audio::{GROOVE_A_LOOK, GROOVE_HZ, GROOVE_KEPT, Sound};

/// Samples of the groove drawn (2.7 s).
pub(super) const GROOVE: usize = 2048;
/// The groove is shown this far behind what is heard (samples), so that it never runs dry.
const BEHIND: f32 = 10.0;

#[derive(Clone)]
pub(super) struct Scope {
    line: Line,
    /// Newest first.
    groove: Vec<f32>,
    looks: u32,
    /// Where the needle is (turns), how long a turn takes (s), samples from it to the newest one.
    needle: f32,
    a_turn: f32,
    behind: f32,
    bright: f32,
    /// How far the line swings now, 1 = its swing in `tune`.
    swing: f32,
}

impl Scope {
    pub(super) fn new() -> Scope {
        Scope { line: Line::new(), groove: vec![0.0; GROOVE], looks: 0, needle: 0.0, a_turn: 0.5, behind: BEHIND, bright: 0.0, swing: 0.0 }
    }

    /// `loud`: how loud it is, 0..1; `period`: from beat to beat (s); `speed`: how
    /// fast the song goes (`Song::speed`); `fire`: how energetic it is (`Song::fire`).
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, loud: f32, period: f32, speed: f32, fire: f32) {
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        self.line.advance(dt, sound, speed, fire);
        let bright = if sound.volume > 0.01 { 0.35 + 0.65 * loud } else { 0.0 };
        // A hit throws it further, a quiet passage hardly moves it.
        let swing = (0.3 + 0.7 * loud) * (0.42 + 0.45 * fire + 0.6 * fire * sound.spike.min(1.0) + 0.6 * fire * sound.frenzy);
        self.swing += (swing - self.swing) * k(if swing > self.swing { 0.05 - 0.045 * fire } else { 0.30 - 0.21 * fire });
        self.bright += (bright - self.bright) * k(if bright > self.bright { 0.05 } else { 0.25 });
        self.a_turn += (period.clamp(0.4, 0.9) - self.a_turn) * k(1.0);
        self.needle = (self.needle + dt / self.a_turn).fract();
        // The needle goes evenly; the samples come in lumps, and stop coming in silence.
        let came = (sound.looks.wrapping_sub(self.looks) as usize).min(GROOVE_KEPT / GROOVE_A_LOOK) * GROOVE_A_LOOK;
        self.looks = sound.looks;
        self.behind += came as f32 - dt * GROOVE_HZ;
        let fresh = sound.groove.as_flattened();
        self.write(fresh[GROOVE_KEPT - came..].iter().map(|v| v * (0.25 + 0.75 * loud)));
        if self.behind < 0.0 {
            let dry = (-self.behind).ceil();
            self.write((0..dry as usize).map(|_| 0.0));
            self.behind += dry;
        }
        self.behind = (self.behind + (BEHIND - self.behind) * k(0.5)).min(4.0 * BEHIND);
    }

    fn write(&mut self, samples: impl Iterator<Item = f32>) {
        let many = self.groove.len();
        self.groove.splice(0..0, samples.collect::<Vec<_>>().into_iter().rev());
        self.groove.truncate(many);
    }

    /// How far out the main line is in a direction (radians, 0 = below), of the size, as `scope` in scope.wgsl draws it.
    pub(super) fn line_out(&self) -> impl Fn(f32) -> f32 {
        let (drawn, away, tall) = (self.line.drawn(), K::LineAway.get(), K::LineTall.get() * self.swing);
        let seen = K::Line.get() > 0.0;
        move |turn: f32| {
            let x = turn.abs() / std::f32::consts::PI;
            let at = (x * (WAVE - 1) as f32).min((WAVE - 1) as f32);
            let (i, points) = (at as usize, &drawn[(turn > 0.0) as usize]);
            let v = points[i] + (points[(i + 1).min(WAVE - 1)] - points[i]) * at.fract();
            away + if seen { v * tall * smoothstep(0.0, 0.05, x) * smoothstep(1.0, 0.95, x) } else { 0.0 }
        }
    }

    pub(super) fn live(&self) -> bool {
        self.bright > super::STILL || self.groove.iter().any(|v| v.abs() > super::STILL)
    }

    /// The wave now, both sides together, coarsely: a ring keeps it as its outline.
    pub(super) fn outline(sound: &Sound) -> [f32; 64] {
        let [left, right] = sound.wave.each_ref().map(|w| w.as_flattened());
        std::array::from_fn(|i| (4 * i..4 * i + 4).map(|j| left[j] + right[j]).sum::<f32>() / 8.0)
    }

    pub(super) fn draw(&self, heard: &mut Heard) {
        heard.scope = [self.bright * K::Line.get(), K::LineTall.get() * self.swing, K::SpiralPitch.get(), smoothstep(0.0, 0.3, self.bright)];
        // (What the needle writes now was heard `behind` samples ago: the newest are not there yet.)
        heard.turn = [self.needle, self.a_turn * GROOVE_HZ, -self.behind, 0.0];
        let waves = self.line.drawn().each_ref().map(fours::<WAVE, { WAVE / 4 }>);
        heard.wave = waves;
        for (to, from) in heard.groove.iter_mut().zip(self.groove.as_chunks::<4>().0) {
            *to = *from;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groove_has_no_gaps_at_any_frame_rate_and_ends_with_the_sound() {
        for hz in [48usize, 60, 144, 240] {
            let mut scope = Scope::new();
            let look = |i: usize| Sound {
                looks: i as u32,
                volume: 1.0,
                groove: std::array::from_fn(|a| std::array::from_fn(|b| ((i * 8 + a * 8 + b) as f32 * 0.1).sin())),
                ..Sound::default()
            };
            for f in 0..4 * hz {
                scope.advance(1.0 / hz as f32, &look((f as f32 / hz as f32 * GROOVE_HZ / 8.0) as usize), 1.0, 0.5, 1.0, 1.0);
            }
            // (No step between two samples is larger than the sine's own steepest.)
            let most = scope.groove.windows(2).map(|w| (w[0] - w[1]).abs()).fold(0.0, f32::max);
            assert!(most < 0.102, "{hz}: {most}");
            assert!((0.0..4.0 * BEHIND).contains(&scope.behind));
            for _ in 0..4 * hz {
                scope.advance(1.0 / hz as f32, &Sound::default(), 0.0, 0.5, 1.0, 1.0);
            }
            assert!(!scope.live());
        }
    }
}
