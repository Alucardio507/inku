//! What is done to the background as if it were a print (print.wgsl), and when: `turns` says which there is.
//! * dots: mostly Bayer's; round ones under a deep bass, lines where it is bright, grain where it is noisy, a blur made of them where it is soft
//!   (`kind`). Never another kind while any are seen;
//! * letters: the light as text, in the font of the ASCII layer effect; which letters goes by the sound too;
//! * a rip: one, from the canvas outwards, at the one moment that calls for it: when the bass comes back, or an angry
//!   song turns to another part. Strips of the picture jump apart, stand, and snap shut; for a long while there is no other (`tune`);
//! * falling: at a kick columns drop, and settle slowly.

use super::super::tune::{self, K};
use inku_audio::Sound;

/// The letters, from none to dense: for most music, for bright and for a machine's.
const LETTERS: [&str; 3] = [" .:+*i%#8@", " .,;i1tLG8", " ..0101010"];
/// Which ways a rip may go (of half the canvas).
pub(in crate::backdrop) const WAYS: [[f32; 2]; 8] = [[1.0, -0.55], [-1.0, 0.45], [0.5, 1.0], [-0.6, -1.0], [-1.0, -0.6], [1.0, 0.5], [0.6, -1.0], [-0.45, 1.0]];

#[derive(Clone)]
pub(super) struct Print {
    kind: u8,
    letters: usize,
    /// The canvas's shade is in dots too.
    shade: bool,
    /// How many rips there were; what is seen through this one (0 = black, greys and white, 1 = the song's colours and white,
    /// 2 = white, 3 = letters), how it is torn, which way it goes.
    rips: u32,
    below: u8,
    torn: u32,
    way: usize,
    age: f32,
    /// How long the music has been playing (s); how harsh, noisy, bright and deep it is.
    playing: f32,
    harsh: f32,
    rough: f32,
    bright: f32,
    deep: f32,
    drops: u32,
    changes: u32,
    beats: u32,
    fall: f32,
    fell: f32,
}

/// What `Print` needs to know of the song and the window.
#[derive(Clone, Copy, Default)]
pub(super) struct Now {
    pub(super) fire: f32,
    pub(super) calm: f32,
    /// How much there is of the dots, of the letters and of what falls, 0..1.
    pub(super) dots: f32,
    pub(super) letters: f32,
    pub(super) falls: f32,
    /// Which of `WAYS` can be seen, a bit each.
    pub(super) seen: u8,
}

impl Print {
    pub(super) fn new() -> Print {
        Print { kind: 0, letters: 0, shade: false, rips: 0, below: 0, torn: 0, way: 0, age: 1e6, playing: 0.0, harsh: 0.0, rough: 0.0, bright: 0.0, deep: 0.0, drops: 0, changes: 0, beats: 0, fall: 0.0, fell: 0.0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, now: Now) {
        if now.dots < 0.01 || K::Dots.get() > 0.0 {
            self.kind = self.dots(now);
            self.shade = now.fire > 0.6;
        }
        if now.letters < 0.01 {
            self.letters = if sound.steady > 0.9 && self.harsh < 0.15 && now.fire > 0.55 { 2 } else { (self.bright > 0.45) as usize };
        }
        self.age += dt;
        self.playing = if sound.volume > 0.02 { self.playing + dt } else { 0.0 };
        let deep = sound.bands[..3].iter().fold(0.0f32, |a, &b| a.max(b));
        for (now, heard) in [(&mut self.harsh, sound.harsh), (&mut self.rough, sound.rough), (&mut self.bright, sound.bright), (&mut self.deep, deep)] {
            *now += (heard - *now) * (1.0 - (-dt / 2.0).exp());
        }
        let back = sound.drops != self.drops && now.fire > K::TearFire.get();
        let turned = sound.changes != self.changes && now.fire > K::TearFire.get() + 0.1 && self.harsh > 0.15;
        let due = (back || turned) && self.age > K::TearRests.get() && self.playing > K::TearFirst.get() && K::Tears.get() != tune::OFF;
        if due || tune::tear_wanted() {
            self.rip(now, sound);
        }
        (self.drops, self.changes) = (sound.drops, sound.changes);
        if sound.beats != self.beats {
            self.fall = now.falls * (0.4 + 0.6 * sound.beat_force);
        }
        self.beats = sound.beats;
        self.fall *= (-dt / K::FallRests.get()).exp();
        self.fell += (self.fall - self.fell) * (1.0 - (-dt / 0.09).exp());
    }

    /// Which dots suit the sound: 0 = Bayer's, 1 = round, 2 = lines, 3 = grain, 4 = a blur.
    fn dots(&self, now: Now) -> u8 {
        let set = K::Dots.get() as u8;
        if set > 0 {
            set - 1
        } else if now.calm > 0.5 {
            4
        } else if self.rough > 0.45 {
            3
        } else if self.bright > 0.55 {
            2
        } else if self.deep > 0.75 && self.bright < 0.3 {
            1
        } else {
            0
        }
    }

    /// A rip, towards where its chord stands on the circle of fifths, or as near to that as can be seen (with none there is no rip).
    fn rip(&mut self, now: Now, sound: &Sound) {
        let to = |way: &usize| (WAYS[*way][0] * sound.tone[0] + WAYS[*way][1] * sound.tone[1]) / WAYS[*way][0].hypot(WAYS[*way][1]);
        if let Some(way) = (0..WAYS.len()).filter(|way| now.seen >> way & 1 == 1).max_by(|a, b| to(a).total_cmp(&to(b))) {
            let shows = K::TearShows.get() as u8;
            let below = if shows > 0 { shows - 1 } else if now.letters > 0.3 { 3 } else if self.harsh > 0.3 { 0 } else if self.bright > 0.5 { 2 } else { 1 };
            // (The scale it is in, so that one song's rips are of a kind.)
            (self.way, self.below, self.torn, self.age, self.rips) = (way, below, u32::from(sound.scale) + 12 * way as u32 % 60, 0.0, self.rips + 1);
        }
    }

    /// These dots, whatever part it is.
    #[cfg(test)]
    pub(super) fn hold(&mut self, kind: u8) {
        self.kind = kind;
    }

    /// This rip, so long after it began (s).
    #[cfg(test)]
    pub(super) fn hold_rip(&mut self, rip: u32, age: f32) {
        (self.rips, self.torn, self.below, self.way, self.age) = (rip, rip, [0, 1, 3, 2, 1][rip as usize % 5], rip as usize % WAYS.len(), age);
    }

    /// For `Heard::font`.
    pub(super) fn font(&self) -> [[u32; 4]; 5] {
        let mut words = LETTERS[self.letters].chars().flat_map(|c| {
            let rows = inku_fx::glyph_rows(c);
            [0, 4].map(|at| u32::from_le_bytes(std::array::from_fn(|i| rows[at + i])))
        });
        std::array::from_fn(|_| std::array::from_fn(|_| words.next().unwrap_or(0)))
    }

    /// The rip there is, if any.
    #[cfg(test)]
    pub(super) fn named(&self) -> String {
        if self.age < K::TearLasts.get() { format!("Tear {} ", self.rips) } else { String::new() }
    }

    /// How long ago the rip began (s).
    pub(super) fn age(&self) -> f32 {
        self.age.min(K::TearLasts.get())
    }

    /// For `Heard::print`, `Heard::cut` (its second and last number) and `Heard::rip`; `half`: the canvas's (any unit).
    pub(super) fn drawn(&self, half: [f32; 2]) -> ([f32; 4], [f32; 2], [f32; 4]) {
        let open = (self.age < K::TearLasts.get()) as u8 as f32;
        let way = [WAYS[self.way][0] * half[0], WAYS[self.way][1] * half[1]];
        let far = way[0].hypot(way[1]).max(1e-3);
        ([f32::from(self.kind), open, 0.0, f32::from(self.below)], [self.fell, self.shade as u8 as f32], [way[0] / far, way[1] / far, self.torn as f32, 0.0])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rip_is_rare_and_closes() {
        let (mut print, mut rips, mut before) = (Print::new(), 0, 0);
        let sound = |i: u32| Sound { drops: i / 500, beats: i / 50, beat_force: 1.0, volume: 0.5, ..Sound::default() };
        // (The bass comes back every five seconds for three minutes.)
        for i in 0..18000 {
            print.advance(0.01, &sound(i), Now { fire: 1.0, falls: 1.0, seen: 0b0100, ..Now::default() });
            rips += (print.rips != before) as u32;
            before = print.rips;
            assert!(print.rips == 0 || print.way == 2);
        }
        assert!((3..=4).contains(&rips), "{rips}");
        for _ in 0..500 {
            print.advance(0.01, &sound(17999), Now { fire: 1.0, seen: 255, ..Now::default() });
        }
        let (drawn, [fell, _], _) = print.drawn([1.0; 2]);
        assert!(drawn[1] == 0.0 && fell < 0.01);
    }

    #[test]
    fn calm_music_has_no_rip_and_none_goes_where_it_is_not_seen() {
        for (fire, seen) in [(0.2, 255), (1.0, 0)] {
            let mut print = Print::new();
            for i in 0..6000 {
                print.advance(0.01, &Sound { drops: i / 500, changes: i / 700, volume: 0.5, ..Sound::default() }, Now { fire, seen, ..Now::default() });
            }
            assert_eq!(print.rips, 0);
        }
    }

    #[test]
    fn only_songs_with_such_a_moment_have_a_rip() {
        use super::super::song::Song;
        use inku_audio::testing::{EVERY, Kind, heard, song, tour};
        let count = |all: &[Sound]| {
            let (mut print, mut song) = (Print::new(), Song::new());
            for sound in all {
                song.advance(EVERY as f32, sound, |_| 0.0);
                print.advance(EVERY as f32, sound, Now { fire: song.fire(), seen: 255, ..Now::default() });
            }
            print.rips
        };
        std::thread::scope(|on| {
            let piano = on.spawn(|| count(&heard(song(Kind::Piano, 40.0))));
            let tour = on.spawn(|| count(&heard(tour().frames)));
            assert_eq!(piano.join().expect("heard"), 0);
            assert!((1..=2).contains(&tour.join().expect("heard")));
        });
    }

    #[test]
    fn letters_go_from_none_to_dense() {
        for all in LETTERS {
            assert_eq!(all.chars().count(), 10);
            let ink = |c: char| inku_fx::glyph_rows(c).iter().map(|r| r.count_ones()).sum::<u32>();
            assert!(ink(' ') == 0 && all.chars().skip(3).all(|c| ink(c) > ink('.')));
        }
    }

    #[test]
    fn dots_keep_their_kind_while_they_are_seen() {
        let mut print = Print::new();
        print.advance(0.01, &Sound::default(), Now { calm: 1.0, ..Now::default() });
        assert_eq!(print.kind, 4);
        print.advance(0.01, &Sound::default(), Now { dots: 0.5, ..Now::default() });
        assert_eq!(print.kind, 4);
    }
}
