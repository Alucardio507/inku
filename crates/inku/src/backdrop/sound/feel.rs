//! The mood of the background: what changes over seconds and minutes rather than with each hit.
//! `Feel` eases how the music feels (`inku_audio`'s mode, rub, punch, ...) into light, softness
//! and pace; `Hues` turns the colours, never further than the setting lets them go from the
//! drawing's own.

use inku_audio::Sound;

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

#[derive(Clone)]
pub(super) struct Feel {
    /// The twelve notes, by fifths: the curtains of light at the window's edges.
    pub(super) notes: [f32; 12],
    /// -1 = minor, dusky .. 1 = major, light.
    pub(super) valence: f32,
    /// Notes that rub and noise: the picture turns uneasy.
    pub(super) grit: f32,
    /// Hits (1: thin quick glass) or long tones (0: wide soft glass).
    pub(super) punch: f32,
    pub(super) wide: f32,
    pub(super) swell: f32,
    pub(super) vibrato: f32,
    /// The music holds its breath, and so does everything.
    pub(super) breath: f32,
    /// How far this part of the song has unfolded, 0..1: the longer it plays, the more there is.
    pub(super) unfold: f32,
    /// A new chord's bloom, 1 as it comes.
    pub(super) bloom: f32,
    chords: u32,
    changes: u32,
    /// Its own slow time.
    drift: f64,
}

impl Feel {
    pub(super) fn new() -> Feel {
        Feel { notes: [0.0; 12], valence: 0.0, grit: 0.0, punch: 0.5, wide: 0.0, swell: 0.0, vibrato: 0.0, breath: 0.0, unfold: 0.0, bloom: 0.0, chords: 0, changes: 0, drift: 0.0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound) {
        for (shown, &heard) in self.notes.iter_mut().zip(&sound.notes_now) {
            ease(shown, heard, dt, if heard > *shown { 0.18 } else { 0.7 });
        }
        ease(&mut self.valence, sound.mode, dt, 3.0);
        ease(&mut self.grit, (0.8 * sound.rub * sound.level + 0.35 * sound.rough * sound.level).min(1.0), dt, 0.6);
        ease(&mut self.punch, sound.punch, dt, 2.0);
        ease(&mut self.wide, sound.wide, dt, 1.5);
        ease(&mut self.swell, sound.swell, dt, 0.8);
        ease(&mut self.vibrato, sound.vibrato * sound.clear.sqrt(), dt, 0.2);
        let (goal, tau) = if sound.breath { (1.0, 0.09) } else { (0.0, 0.25) };
        ease(&mut self.breath, goal, dt, tau);
        if sound.chords != self.chords {
            self.bloom = 1.0;
        }
        self.chords = sound.chords;
        ease(&mut self.bloom, 0.0, dt, 0.8);
        // (Another part folds it up again, not at once and not wholly.)
        if sound.changes != self.changes {
            self.unfold *= 0.35;
        }
        self.changes = sound.changes;
        ease(&mut self.unfold, if sound.level > 0.05 { 1.0 } else { 0.0 }, dt, 18.0);
        self.drift = (self.drift + (dt * self.pace() * (0.4 + 1.2 * sound.level)) as f64) % super::LAP;
    }

    /// How fast time runs: it all but stands still while the music holds its breath.
    pub(super) fn pace(&self) -> f32 {
        1.0 - 0.92 * self.breath
    }

    pub(super) fn live(&self) -> bool {
        self.notes.iter().any(|&n| n > super::STILL) || self.bloom.max(self.breath) > super::STILL
    }

    pub(super) fn drift(&self) -> f32 {
        self.drift as f32
    }

    /// A slow wave of its own for each `k`, -1..1: nothing stays as it is.
    pub(super) fn wander(&self, k: usize) -> f32 {
        (self.drift as f32 * [0.1, 0.2, 0.3, 0.4][k % 4] + k as f32 * 2.1).sin()
    }
}

/// How far the colours may be turned with the setting all the way up (radians, either way): they
/// go to and fro between these, so there is always a short way back to the drawing's own.
const FURTHEST: f32 = 2.2;

#[derive(Clone)]
pub(super) struct Hues {
    turned: f32,
    goal: f32,
    way: f32,
    /// 0 = the drawing's own colours .. 1 = any.
    pub(super) freedom: f32,
}

impl Hues {
    pub(super) fn new() -> Hues {
        Hues { turned: 0.0, goal: 0.0, way: 1.0, freedom: 0.0 }
    }

    pub(super) fn advance(&mut self, dt: f32, freedom: f32) {
        ease(&mut self.freedom, freedom, dt, 0.3);
        let goal = self.goal;
        ease(&mut self.turned, goal, dt, 2.0);
    }

    pub(super) fn step(&mut self, by: f32) {
        if (self.goal + self.way * by).abs() > FURTHEST {
            self.way = -self.way;
        }
        self.goal += self.way * by;
    }

    /// To a place of its own, -1..1.
    pub(super) fn go_to(&mut self, place: f32) {
        self.goal = place * FURTHEST;
    }

    /// How far to turn the colours now (radians); `tone`: the harmony's own small turn, -1..1.
    pub(super) fn turn(&self, tone: f32) -> f32 {
        self.freedom * (0.5 * (1.0 + self.freedom) * self.turned + 0.45 * tone)
    }
}

/// The two colours light is dyed with, as OKLab a and b: with no freedom two of the drawing's own
/// (its glow's, and what in the palette is furthest from that), as rich as it is; with all of it
/// two bright ones far apart.
pub(super) fn dyes(glow: [f32; 2], palette: &[[f32; 4]], turn: f32, tone: f32, freedom: f32) -> [[f32; 2]; 2] {
    let length = |[a, b]: [f32; 2]| a.hypot(b);
    let rich = palette.iter().map(|c| c[1].hypot(c[2])).fold(length(glow).min(0.12), f32::max).clamp(0.035, 0.12);
    let hue = glow[1].atan2(glow[0]);
    let (sin, cos) = hue.sin_cos();
    let mut other = [0.0f32; 2];
    for c in palette {
        let size = c[1].hypot(c[2]).max(1e-4);
        let apart = 1.05 - (c[1] * cos + c[2] * sin) / size;
        (other[0], other[1]) = (other[0] + c[1] * apart, other[1] + c[2] * apart);
    }
    let long = length(other).max(0.02);
    let own = [[rich * cos, rich * sin], [rich * other[0] / long, rich * other[1] / long]];
    // (Black, white and grey have no colour to take: mother-of-pearl, a hint of blue and of rose.)
    let most = palette.iter().map(|c| c[1].hypot(c[2])).fold(0.0f32, f32::max);
    let grey = 1.0 - super::super::smoothstep(0.02, 0.06, most);
    let pearl = [[-0.012, -0.045], [0.045, -0.012]];
    let own: [[f32; 2]; 2] = std::array::from_fn(|i| std::array::from_fn(|j| own[i][j] + (pearl[i][j] - own[i][j]) * grey));
    let voice = hue + 1.9 + 0.9 * tone;
    let free = [[0.11 * (hue + turn).cos(), 0.11 * (hue + turn).sin()], [0.12 * (voice + turn).cos(), 0.12 * (voice + turn).sin()]];
    std::array::from_fn(|i| std::array::from_fn(|j| own[i][j] + (free[i][j] - own[i][j]) * freedom))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_colours_stay_with_the_drawing_unless_let_go() {
        let furthest = |freedom: f32| {
            let mut h = Hues::new();
            (0..6000).fold(0.0f32, |most, i| {
                if i % 400 == 0 {
                    h.step(0.8);
                }
                h.advance(0.01, freedom);
                most.max(h.turn(1.0).abs())
            })
        };
        assert_eq!(furthest(0.0), 0.0);
        assert!(furthest(0.25) < 0.5, "{}", furthest(0.25));
        assert!((1.5..=FURTHEST + 0.5).contains(&furthest(1.0)), "{}", furthest(1.0));
    }

    #[test]
    fn the_dyes_of_a_two_coloured_drawing_are_its_two_colours() {
        let (red, blue) = ([0.5, 0.1, 0.05, 1.0], [0.5, -0.02, -0.1, 1.0]);
        let [first, second] = dyes([0.1, 0.05], &[red, red, blue, blue], 0.0, 0.0, 0.0);
        assert!(first[0] > 0.05 && second[1] < -0.05, "{first:?} {second:?}");
        // Black and white have none to give: a hint of pearl.
        let [first, second] = dyes([0.0, 0.0], &[[0.9, 0.0, 0.0, 1.0]; 4], 0.0, 0.0, 0.0);
        assert!(first[0].hypot(first[1]).max(second[0].hypot(second[1])) < 0.05);
    }

    #[test]
    fn a_held_breath_stops_time_and_a_part_unfolds() {
        let mut f = Feel::new();
        let playing = Sound { level: 0.8, ..Sound::default() };
        for _ in 0..2000 {
            f.advance(0.01, &playing);
        }
        assert!(f.unfold > 0.6 && f.pace() > 0.99);
        for _ in 0..40 {
            f.advance(0.01, &Sound { breath: true, ..playing });
        }
        assert!(f.pace() < 0.15);
        f.advance(0.01, &Sound { changes: 1, ..playing });
        assert!(f.unfold < 0.3);
    }
}
