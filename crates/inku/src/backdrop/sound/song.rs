//! What sets one song apart from another. `Song` gets to know the song playing over its first
//! seconds (its pace, its key, how bright, hard and rough it is) and draws that as the build of
//! the glass: how many reeds and which way they lean, how the silk waves, how big the drops are,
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
    /// How each scene is built (scenes.wgsl says what of).
    built: [[f32; 4]; SCENES],
}

impl Song {
    pub(super) fn new() -> Song {
        let mut song = Song { known_for: 0.0, silent: 0.0, period: 0.5, bright: 0.4, punch: 0.4, rough: 0.0, busy: 0.3, key: [0.0; 2], built: [[0.0; 4]; SCENES] };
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

    #[test]
    fn what_is_seen_is_not_rebuilt() {
        let mut song = Song::new();
        let before = song.built();
        let club = Sound { volume: 0.9, period: 0.42, steady: 1.0, bright: 0.65, punch: 0.6, ..Sound::default() };
        (0..1000).for_each(|_| song.advance(0.01, &club, |i| (i == 1) as u8 as f32));
        assert!(song.built()[1] == before[1] && song.built()[0] != before[0]);
    }
}
