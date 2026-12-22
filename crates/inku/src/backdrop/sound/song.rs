//! What sets one song apart from another: its portrait. `Song` gets to know the song playing over
//! its first seconds (its pace, its scale, how bright, hard and rough it is). Its scale is its
//! colour, always the same one; its style is the figure all rings open into: many sharp lobes for
//! quick hard music, a few round ones for slow soft music, whirling one way in major and the other
//! in minor. It is also the build of the glass: how many reeds and which way they lean, how the silk waves, how big the drops are,
//! rings that open in step with its beat, colours of its own beside the drawing's. The same song
//! looks the same again, another does not. A scene is only built anew while it cannot be seen.

use super::scenes::SCENES;
use inku_audio::Sound;

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

#[derive(Clone, Debug)]
pub(super) struct Song {
    /// For how long this one has been heard, and the silence after it (s).
    known_for: f32,
    silent: f32,
    /// The time from beat to beat (s).
    period: f32,
    /// 0..1 each: how bright, how hard its hits, how rough, how much goes on.
    bright: f32,
    punch: f32,
    rough: f32,
    busy: f32,
    /// Its key, as a point on the circle of fifths.
    key: [f32; 2],
    /// -1 = minor .. 1 = major.
    mode: f32,
    /// The colour of its scale (a direction in OKLab's a and b), and how sure that is.
    hue: [f32; 2],
    sure: f32,
    /// How many lobes its figure has, how many it had, how far it is from those to these.
    lobes: f32,
    had: f32,
    way: f32,
    /// How each scene is built (scenes.wgsl says what of).
    built: [[f32; 4]; SCENES],
}

impl Song {
    pub(super) fn new() -> Song {
        let mut song = Song { known_for: 0.0, silent: 0.0, period: 0.5, bright: 0.4, punch: 0.4, rough: 0.0, busy: 0.3, key: [0.0; 2], mode: 0.0, hue: [0.0; 2], sure: 0.0, lobes: 4.0, had: 4.0, way: 1.0, built: [[0.0; 4]; SCENES] };
        song.built = std::array::from_fn(|i| song.build(i));
        song
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, shown: impl Fn(usize) -> f32) {
        if sound.volume < 0.02 {
            self.silent += dt;
        } else {
            if self.silent > 1.5 {
                self.known_for = 0.0;
            }
            self.silent = 0.0;
            self.known_for += dt;
            // (Quickly at first, then it takes a lot to change one's mind.)
            let tau = (0.6 * self.known_for).clamp(1.0, 30.0);
            ease(&mut self.period, sound.period.clamp(0.3, 1.0), dt, tau * (2.0 - sound.steady));
            ease(&mut self.bright, sound.bright, dt, tau);
            ease(&mut self.punch, sound.punch, dt, tau);
            ease(&mut self.rough, sound.rough, dt, tau);
            ease(&mut self.busy, (sound.rush / 14.0).min(1.0), dt, tau);
            for (key, tone) in self.key.iter_mut().zip(sound.tone) {
                ease(key, tone, dt, tau);
            }
            ease(&mut self.mode, sound.mode, dt, tau);
            let hue = super::notes::wheel(f32::from(sound.scale));
            for (now, goal) in self.hue.iter_mut().zip(hue) {
                ease(now, goal, dt, 1.5);
            }
            ease(&mut self.sure, sound.scale_sure, dt, 1.5);
            // (One figure melts into the next, and only if the song is clearly another than it seemed.)
            self.way = (self.way + dt / 4.0).min(1.0);
            let lobes = 3.0 + 6.0 * self.liveliness();
            if self.known_for > 2.0 && self.way >= 1.0 && (lobes - self.lobes).abs() > 0.8 {
                (self.had, self.lobes, self.way) = (self.lobes, lobes.round(), 0.0);
            }
        }
        for i in 0..SCENES {
            // (Not yet seen, or gone: then it may change its build.)
            if shown(i) < super::STILL {
                self.built[i] = self.build(i);
            }
        }
    }

    /// Where its key is on the circle of fifths, -1..1, and how sure that is.
    fn key(&self) -> (f32, f32) {
        let sure = (2.5 * self.key[0].hypot(self.key[1])).min(1.0);
        (self.key[1].atan2(self.key[0]) / std::f32::consts::PI, sure)
    }

    fn build(&self, scene: usize) -> [f32; 4] {
        let (key, sure) = self.key();
        let lean = key * sure;
        let quick = super::smoothstep(0.85, 0.38, self.period);
        let (bright, hard) = (super::smoothstep(0.15, 0.7, self.bright), super::smoothstep(0.1, 0.55, self.punch));
        match scene {
            // Waves along it, how hard its edges, how far they spread, how far they swing.
            0 => [0.55 + 0.9 * quick, 0.6 + 0.8 * (1.0 - hard), 0.85 + 0.3 * bright, 1.6 - 0.9 * quick],
            // How many, their lean, how round (1) or flat, bass at the sides (0) or on the left (1).
            1 => [(16.0 + 24.0 * (0.6 * bright + 0.4 * quick)).round(), 0.3 * lean, 0.7 + 0.5 * hard, (key > 0.0) as u8 as f32],
            // How many times it folds, how deep it hangs, how fine its rays, which side leads.
            2 => [0.6 + 0.8 * bright, 1.25 - 0.4 * quick, 0.6 + 0.8 * bright, lean],
            // How big, how soft their rims, how fast and which way round, how they stick together.
            3 => [1.25 - 0.5 * bright, 1.3 - 0.6 * hard, if key > 0.0 { 1.0 } else { -1.0 } * (0.5 + 1.2 * quick), 1.3 - 0.7 * hard],
            // History samples a ring (four a beat, at any pace), how loose, how round, how deep.
            _ => [self.ring(), 1.6 - 1.1 * hard, (1.0 - hard) * 0.8, 0.8 + 0.5 * hard],
        }
    }

    /// How quick, busy and bright it is, 0..1.
    fn liveliness(&self) -> f32 {
        0.4 * super::smoothstep(0.75, 0.36, self.period) + 0.35 * self.busy + 0.25 * super::smoothstep(0.15, 0.7, self.bright)
    }

    /// Its colour, as a direction in OKLab's a and b.
    pub(super) fn hue(&self) -> [f32; 2] {
        let long = self.hue[0].hypot(self.hue[1]).max(0.2);
        self.hue.map(|v| v / long)
    }

    pub(super) fn sure(&self) -> f32 {
        self.sure
    }

    /// The two colours of light with its own in them: the first stays mostly the drawing's, the
    /// second is mostly the song's. `grey`: how little colour the drawing has, 0..1; one without
    /// any leaves both to the song, side by side.
    pub(super) fn coloured(&self, dyes: [[f32; 2]; 2], grey: f32) -> [[f32; 2]; 2] {
        let hue = self.hue();
        let (sin, cos) = (0.9 * super::feel::way_round(hue)).sin_cos();
        let beside = [hue[0] * cos - hue[1] * sin, hue[0] * sin + hue[1] * cos];
        std::array::from_fn(|i| {
            let to: [f32; 2] = [std::array::from_fn(|j| hue[j] + (beside[j] - hue[j]) * grey), hue][i];
            let (much, rich) = ([0.3 + 0.6 * grey, 0.85][i] * self.sure, dyes[i][0].hypot(dyes[i][1]).max(0.10));
            std::array::from_fn(|j| dyes[i][j] + (to[j] * rich - dyes[i][j]) * much)
        })
    }

    /// The figure (`figure` in sound.wgsl): lobes it had, lobes it has, how far from one to the other.
    pub(super) fn figure(&self) -> [f32; 4] {
        [self.had, self.lobes, super::smoothstep(0.0, 1.0, self.way), 0.0]
    }

    /// How deep its lobes are, how sharp, how far they whirl (signed), how rough their outline.
    pub(super) fn bent(&self) -> [f32; 4] {
        [0.26, self.hard(), (3.0 * self.mode).clamp(-1.0, 1.0) * (1.5 - 0.8 * self.hard()), super::smoothstep(0.1, 0.6, self.rough)]
    }

    /// How wide a ring would be, in samples of the past.
    fn ring(&self) -> f32 {
        (self.period * super::PAST_HZ / 4.0).clamp(5.0, 12.0)
    }

    /// The width of the rings as they are built now.
    pub(super) fn ring_wide(&self) -> f32 {
        self.built[4][0]
    }

    pub(super) fn built(&self) -> [[f32; 4]; SCENES] {
        self.built
    }

    /// The time from beat to beat (s).
    pub(super) fn period(&self) -> f32 {
        self.period
    }

    /// How fast it goes, about 0.7..1.5.
    pub(super) fn pace(&self) -> f32 {
        (0.5 / self.period).clamp(0.6, 1.5)
    }

    /// The angle between its two colours (radians), and how far it turns both, 0..1: hard, bright
    /// music stays with the warm ones, dark and slow music goes to the far ones; the key shifts it.
    pub(super) fn colours(&self) -> (f32, f32) {
        let (key, sure) = self.key();
        (1.0 + 0.7 * super::smoothstep(0.2, 0.7, self.bright), (0.85 - 0.45 * super::smoothstep(0.15, 0.7, self.bright) - 0.4 * self.hard() + 0.3 * key * sure).clamp(0.0, 1.0))
    }

    /// How hard its glass is, 0..1.
    pub(super) fn hard(&self) -> f32 {
        super::smoothstep(0.1, 0.55, self.punch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn heard(sound: &Sound) -> Song {
        let mut song = Song::new();
        (0..2000).for_each(|_| song.advance(0.01, sound, |_| 0.0));
        song
    }

    #[test]
    fn two_songs_are_built_differently_and_one_always_alike() {
        let club = Sound { volume: 0.9, period: 0.42, steady: 1.0, bright: 0.65, punch: 0.6, rush: 12.0, tone: [0.4, 0.3], ..Sound::default() };
        let slow = Sound { volume: 0.5, period: 0.9, steady: 1.0, bright: 0.2, punch: 0.1, rush: 2.0, tone: [-0.1, -0.5], ..Sound::default() };
        let (a, b) = (heard(&club).built(), heard(&slow).built());
        assert!(a[1][0] > b[1][0] + 10.0 && a[1][1] * b[1][1] < 0.0 && b[3][0] > a[3][0] + 0.2 && b[4][0] > a[4][0] + 3.0, "{a:?} {b:?}");
        assert_eq!(a, heard(&club).built());
    }

    /// A song's portrait is the same from wherever in it one starts to listen; another one's is not.
    #[test]
    fn a_portrait_is_learnt_and_kept() {
        let club = |i: usize| Sound { volume: 0.9, period: 0.42, steady: 1.0, bright: 0.6 + 0.1 * (i as f32 * 0.01).sin(), punch: 0.6, rush: 12.0, mode: 0.8, scale: 11, scale_sure: 1.0, ..Sound::default() };
        let slow = |_: usize| Sound { volume: 0.5, period: 0.9, steady: 1.0, bright: 0.2, punch: 0.1, rush: 2.0, mode: -0.8, scale: 5, scale_sure: 1.0, ..Sound::default() };
        let after = |sound: &dyn Fn(usize) -> Sound, from: usize| {
            let mut song = Song::new();
            (from..from + 3000).for_each(|i| song.advance(0.01, &sound(i), |_| 0.0));
            song
        };
        let (a, again, b) = (after(&club, 0), after(&club, 170), after(&slow, 0));
        assert_eq!((a.lobes, a.way), (again.lobes, 1.0));
        assert!(a.lobes >= b.lobes + 3.0 && a.bent()[2] > 0.3 && b.bent()[2] < -0.3, "{} {}", a.lobes, b.lobes);
        let along = |a: [f32; 2], b: [f32; 2]| a[0] * b[0] + a[1] * b[1];
        assert!(along(a.hue(), again.hue()) > 0.99 && along(a.hue(), b.hue()) < 0.0);
        // The light takes it on, and leaves the drawing its share.
        let dyes = a.coloured([[0.1, 0.0], [0.1, 0.0]], 0.0);
        assert!(along(dyes[1], a.hue()) > 0.08 && dyes[0][0] > 0.06, "{dyes:?}");
    }

    #[test]
    fn what_is_seen_is_not_rebuilt() {
        let mut song = Song::new();
        let before = song.built();
        let club = Sound { volume: 0.9, period: 0.42, steady: 1.0, bright: 0.65, punch: 0.6, ..Sound::default() };
        (0..1000).for_each(|_| song.advance(0.01, &club, |i| (i == 1) as u8 as f32));
        assert!(song.built()[1] == before[1] && song.built()[0] != before[0]);
    }
}
