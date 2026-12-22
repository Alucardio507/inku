//! The mood of the background: what changes over seconds and minutes rather than with each hit.
//! `Feel` eases how the music feels (`inku_audio`'s notes, mode, breath) into light and pace; `Hues` turns the colours, never further than the setting lets them go from the
//! drawing's own.

use inku_audio::Sound;

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

#[derive(Clone)]
pub(super) struct Feel {
    /// The twelve notes, by fifths.
    pub(super) notes: [f32; 12],
    /// -1 = minor, dusky .. 1 = major, light.
    pub(super) valence: f32,
    /// The music holds its breath, and so does everything.
    breath: f32,
    /// Its own slow time.
    drift: f64,
}

impl Feel {
    pub(super) fn new() -> Feel {
        Feel { notes: [0.0; 12], valence: 0.0, breath: 0.0, drift: 0.0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound) {
        for (shown, &heard) in self.notes.iter_mut().zip(&sound.notes_now) {
            ease(shown, heard, dt, if heard > *shown { 0.18 } else { 0.7 });
        }
        ease(&mut self.valence, sound.mode, dt, 3.0);
        let (goal, tau) = if sound.breath { (1.0, 0.09) } else { (0.0, 0.25) };
        ease(&mut self.breath, goal, dt, tau);
        self.drift = (self.drift + (dt * self.pace() * (0.35 + 0.6 * sound.level * sound.volume)) as f64) % super::LAP;
    }

    /// How fast time runs: it all but stands still while the music holds its breath.
    pub(super) fn pace(&self) -> f32 {
        1.0 - 0.92 * self.breath
    }

    pub(super) fn live(&self) -> bool {
        self.notes.iter().any(|&n| n > super::STILL) || self.breath > super::STILL
    }

    pub(super) fn drift(&self) -> f32 {
        self.drift as f32
    }
}

/// How far the colours may be turned with the setting all the way up (radians): they go to and
/// fro between the drawing's own and this, so there is always a short way back.
const FURTHEST: f32 = 0.9;
/// How far a song's own place may be on top of that: each has its own colours, from the drawing's
/// round to the ones across.
const SONGS: f32 = 1.9;

#[derive(Clone)]
pub(super) struct Hues {
    turned: f32,
    /// The song's own place, 0..1.
    song: f32,
    goal: f32,
    way: f32,
    /// 0 = the drawing's own colours .. 1 = any.
    pub(super) freedom: f32,
}

impl Hues {
    pub(super) fn new() -> Hues {
        Hues { turned: 0.0, song: 0.0, goal: 0.0, way: 1.0, freedom: 0.0 }
    }

    pub(super) fn advance(&mut self, dt: f32, freedom: f32, song: f32) {
        ease(&mut self.song, song, dt, 6.0);
        ease(&mut self.freedom, freedom, dt, 0.3);
        let goal = self.goal;
        ease(&mut self.turned, goal, dt, 4.0);
    }

    pub(super) fn step(&mut self, by: f32) {
        if !(0.0..=FURTHEST).contains(&(self.goal + self.way * by)) {
            self.way = -self.way;
        }
        self.goal = (self.goal + self.way * by).clamp(0.0, FURTHEST);
    }

    /// To a place of its own, 0..1.
    pub(super) fn go_to(&mut self, place: f32) {
        self.goal = place * FURTHEST;
    }

    /// How far to turn a colour (OKLab a, b) now, in radians; `tone`: the harmony's own small
    /// turn, -1..1.
    pub(super) fn turn(&self, colour: [f32; 2], tone: f32) -> f32 {
        self.freedom * (0.5 * (1.0 + self.freedom) * self.all() * way_round(colour) + 0.2 * tone)
    }

    /// How far the colours are from the drawing's own now (radians).
    pub(super) fn how_far(&self) -> f32 {
        self.freedom * self.all()
    }

    /// (The song's place, and its part's beside it.)
    fn all(&self) -> f32 {
        (0.45 * self.turned + SONGS * self.song).min(FURTHEST + 1.2)
    }
}

/// Which way round a colour turns, -1..1: warm ones to rose and violet, blue to violet too, green
/// to blue. (The other way lie the yellow greens, where it all turns to mud.)
pub(super) fn way_round([a, b]: [f32; 2]) -> f32 {
    // (0.75 radians is orange.)
    let warm = (a * 0.73 + b * 0.68) / a.hypot(b).max(1e-4);
    -(3.0 * warm).clamp(-1.0, 1.0)
}

/// The two colours light is dyed with, as OKLab a and b: with no freedom two of the drawing's own
/// (its glow's, and what in the palette is furthest from that), as rich as it is; with all of it
/// two bright ones side by side. `turn`: how far the first is turned (`Hues::turn`); `apart`: the angle to the second.
pub(super) fn dyes(glow: [f32; 2], palette: &[[f32; 4]], turn: f32, apart: f32, freedom: f32) -> [[f32; 2]; 2] {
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
    let voice = hue + apart * way_round(glow);
    // (The first stays nearer the drawing's own: two colours in one picture, not one all over.)
    let first = hue + 0.3 * turn;
    let free = [[0.11 * first.cos(), 0.11 * first.sin()], [0.12 * (voice + turn).cos(), 0.12 * (voice + turn).sin()]];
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
                h.advance(0.01, freedom, 1.0);
                most.max(h.turn([0.1, 0.0], -1.0).abs())
            })
        };
        assert_eq!(furthest(0.0), 0.0);
        assert!(furthest(0.25) < 0.4, "{}", furthest(0.25));
        assert!((0.7..=FURTHEST + 1.6).contains(&furthest(1.0)), "{}", furthest(1.0));
    }

    /// Orange and blue drift to each other through violet, never through lime.
    #[test]
    fn no_colour_turns_to_lime() {
        let mut h = Hues::new();
        h.go_to(1.0);
        (0..2000).for_each(|_| h.advance(0.01, 1.0, 1.0));
        for degrees in (0..360).filter(|d| !(70..160).contains(d)) {
            let hue = (degrees as f32).to_radians();
            let to = (hue + h.turn([hue.cos(), hue.sin()], 0.0)).to_degrees().rem_euclid(360.0);
            assert!(!(95.0..140.0).contains(&to), "{degrees} -> {to}");
        }
    }

    #[test]
    fn the_dyes_of_a_two_coloured_drawing_are_its_two_colours() {
        let (red, blue) = ([0.5, 0.1, 0.05, 1.0], [0.5, -0.02, -0.1, 1.0]);
        let [first, second] = dyes([0.1, 0.05], &[red, red, blue, blue], 0.0, 1.1, 0.0);
        assert!(first[0] > 0.05 && second[1] < -0.05, "{first:?} {second:?}");
        // Black and white have none to give: a hint of pearl.
        let [first, second] = dyes([0.0, 0.0], &[[0.9, 0.0, 0.0, 1.0]; 4], 0.0, 1.1, 0.0);
        assert!(first[0].hypot(first[1]).max(second[0].hypot(second[1])) < 0.05);
    }

    #[test]
    fn a_held_breath_stops_time() {
        let mut f = Feel::new();
        let playing = Sound { level: 0.8, ..Sound::default() };
        f.advance(0.01, &playing);
        assert!(f.pace() > 0.99);
        for _ in 0..40 {
            f.advance(0.01, &Sound { breath: true, ..playing });
        }
        assert!(f.pace() < 0.15);
    }
}
