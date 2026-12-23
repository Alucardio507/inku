//! What sets one song apart from another: its portrait. `Song` gets to know the song playing over
//! its first seconds (its pace, its scale, how bright, hard and rough it is). Its style
//! is the figure all rings open into: many sharp lobes for
//! quick hard music, a few round ones for slow soft music, whirling one way in major and the other
//! in minor. It is also the build of the glass: how many reeds and which way they lean, how the silk waves, how big the drops are,
//! rings that open in step with its beat. (Its colours: `colours`.) The same song
//! looks the same again, another does not. Another song is noticed after a silence, when the player says
//! so (`Cover`), or when for some seconds nothing sounds like the one before; one that was heard
//! before has its portrait back at once.
//! How energetic it is, from ambient to a storm, is its `temper`. A scene is only built anew while it cannot be seen.

use super::scenes::SCENES;
use super::temper::Temper;
use super::super::tune::K;
use inku_audio::Sound;

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

/// What a song is known by: how bright, how hard its hits, how rough, how much goes on, its key (two).
type Traits = [f32; 6];

fn unlike(a: &Traits, b: &Traits) -> f32 {
    a.iter().zip(b).map(|(a, b)| (a - b) * (a - b)).sum::<f32>().sqrt()
}

/// Sounding this unlike the song for so long (s) is another one; this near to one remembered is that one.
const UNLIKE: f32 = 0.42;
const FOR: f32 = 7.0;
const SAME: f32 = 0.16;
/// Songs remembered.
const SONGS: usize = 16;

/// A song heard before.
#[derive(Clone, Debug)]
struct Known {
    /// What the player calls it (a number made of that), 0 = it did not say.
    name: u64,
    traits: Traits,
    mode: f32,
    lobes: f32,
}

#[derive(Clone, Debug)]
pub(super) struct Song {
    /// What the player calls it now; those heard before, the latest last.
    name: u64,
    heard: Vec<Known>,
    /// How it sounded over the last few seconds, and for how long that has been unlike it (s).
    lately: Traits,
    unlike: f32,
    temper: Temper,
    /// How much its hits are really hits, 0..1 (what flickers in a drone or in rain is none).
    pulse: f32,
    even: f32,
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
    /// How fast it feels (see `speed`), and how long its last notes sound, 0..1.
    speed: f32,
    lasting: f32,
    /// How many lobes its figure has, how many it had, how far it is from those to these.
    lobes: f32,
    had: f32,
    way: f32,
    /// How each scene is built (scenes.wgsl says what of).
    built: [[f32; 4]; SCENES],
}

impl Song {
    pub(super) fn new() -> Song {
        let mut song = Song { name: 0, heard: Vec::new(), lately: [0.0; 6], unlike: 0.0, temper: Temper::new(), pulse: 0.5, even: 0.0, known_for: 0.0, silent: 0.0, period: 0.5, bright: 0.4, punch: 0.4, rough: 0.0, busy: 0.3, key: [0.0; 2], mode: 0.0, speed: 0.7, lasting: 0.0, lobes: 4.0, had: 4.0, way: 1.0, built: [[0.0; 4]; SCENES] };
        song.built = std::array::from_fn(|i| song.build(i));
        song
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, shown: impl Fn(usize) -> f32) {
        if sound.volume < 0.02 {
            self.silent += dt;
        } else {
            if self.silent > 1.5 {
                self.another(0);
            }
            self.silent = 0.0;
            self.known_for += dt;
            // (Quickly at first, then it takes a lot to change one's mind.)
            let tau = (0.6 * self.known_for).clamp(1.0, 30.0);
            // (That is made sure of already where it is found: `inku_audio`'s tempo.)
            ease(&mut self.period, sound.period.clamp(0.3, 1.1), dt, 0.5);
            ease(&mut self.bright, sound.bright, dt, tau);
            ease(&mut self.punch, sound.punch, dt, tau);
            ease(&mut self.rough, sound.rough, dt, tau);
            ease(&mut self.busy, (sound.rush / 14.0).min(1.0), dt, tau);
            for (key, tone) in self.key.iter_mut().zip(sound.tone) {
                ease(key, tone, dt, tau);
            }
            ease(&mut self.mode, sound.mode, dt, tau);
            let now: Traits = [sound.bright, sound.punch, sound.rough, (sound.rush / 14.0).min(1.0), sound.tone[0], sound.tone[1]];
            for (lately, now) in self.lately.iter_mut().zip(now) {
                ease(lately, now, dt, self.known_for.clamp(0.5, 4.0));
            }
            self.unlike = if self.known_for > 12.0 && unlike(&self.lately, &self.traits()) > UNLIKE { self.unlike + dt } else { 0.0 };
            // (Known by its name it is one song, however much it changes.)
            if self.unlike > if self.name == 0 { FOR } else { 3.0 * FOR } {
                self.another(self.name);
                self.known_for = 5.9; // (some seconds of it are known already)
                [self.bright, self.punch, self.rough, self.busy, self.key[0], self.key[1]] = self.lately;
            }
            self.recall();
            // (One figure melts into the next, and only if the song is clearly another than it seemed.)
            self.way = (self.way + dt / 4.0).min(1.0);
            let lobes = 3.0 + 6.0 * self.liveliness();
            if self.known_for > 2.0 && self.way >= 1.0 && (lobes - self.lobes).abs() > 0.8 {
                (self.had, self.lobes, self.way) = (self.lobes, lobes.round(), 0.0);
            }
        }
        self.temper.advance(dt, sound);
        ease(&mut self.even, sound.steady, dt, 3.0);
        // (A beat as even as that is one, however soft; what merely flickers in a chord is none.)
        let hits = super::smoothstep(0.2, 0.5, sound.punch).max(super::smoothstep(0.55, 0.9, self.even));
        ease(&mut self.pulse, hits, dt, 1.0);
        // (The beat alone could be twice or half of what one taps along to: how much happens in it says which.)
        let beat = 0.9 * sound.steady * (0.62 / sound.period.clamp(0.3, 1.1)).log2();
        let much = 0.35 * ((sound.rush + 0.5) / 5.0).log2().clamp(-2.0, 1.8);
        // (Chill music never hurries, however many small things it does: there both say little, and all of it is slow.)
        let calm = self.temper.calm() * K::Calms.get();
        ease(&mut self.speed, ((beat + much) * (1.0 - 0.65 * calm).max(0.0) - 0.7 * calm).exp2().clamp(0.45, 2.4), dt, 0.9);
        let lasting = super::smoothstep(0.5, 2.5, (sound.held * (2.0 * sound.clear).min(1.0)).max(sound.bass_held));
        let tau = if lasting > self.lasting { 0.2 } else { 0.8 };
        ease(&mut self.lasting, lasting, dt, tau);
        for i in 0..SCENES {
            // (Not yet seen, or gone: then it may change its build.)
            if shown(i) < super::STILL {
                self.built[i] = self.build(i);
            }
        }
    }

    fn traits(&self) -> Traits {
        [self.bright, self.punch, self.rough, self.busy, self.key[0], self.key[1]]
    }

    /// What the player says is playing (0: nothing said).
    pub(super) fn named(&mut self, name: u64) {
        if name != self.name && name != 0 {
            // (Not the first time it says so: it is the song playing already.)
            if self.name != 0 {
                self.another(name);
            }
        }
        self.name = name;
    }

    /// From here on it is another song. The one before is remembered.
    fn another(&mut self, name: u64) {
        if self.known_for > 10.0 {
            let known = Known { name: self.name, traits: self.traits(), mode: self.mode, lobes: self.lobes };
            self.heard.retain(|k| if known.name != 0 { k.name != known.name } else { unlike(&k.traits, &known.traits) > SAME });
            self.heard.push(known);
            if self.heard.len() > SONGS {
                self.heard.remove(0);
            }
        }
        (self.name, self.known_for, self.unlike) = (name, 0.0, 0.0);
    }

    /// Has it been heard before? By name at once, by ear after some seconds.
    fn recall(&mut self) {
        // (0.02: only just begun.)
        let by_name = self.name != 0 && self.known_for < 0.2;
        let by_ear = self.name == 0 && (6.0..6.2).contains(&self.known_for);
        if !(by_name || by_ear) {
            return;
        }
        let (name, now) = (self.name, self.traits());
        let found = if by_name { self.heard.iter().find(|k| k.name == name) } else { self.heard.iter().filter(|k| unlike(&k.traits, &now) < SAME).min_by(|a, b| unlike(&a.traits, &now).total_cmp(&unlike(&b.traits, &now))) };
        if let Some(known) = found.cloned() {
            [self.bright, self.punch, self.rough, self.busy, self.key[0], self.key[1]] = known.traits;
            (self.mode, self.known_for) = (known.mode, 20.0);
            if known.lobes != self.lobes {
                (self.had, self.lobes, self.way) = (self.lobes, known.lobes, 0.0);
            }
        }
    }

    /// How energetic it is, 0 = a drone .. 1 = a storm.
    pub(super) fn fire(&self) -> f32 {
        self.temper.fire()
    }

    /// How long and how badly it has raged, 0..1 (`Temper::wild`).
    pub(super) fn wild(&self) -> f32 {
        self.temper.wild()
    }

    /// How chill it is, 0..1.
    pub(super) fn calm(&self) -> f32 {
        self.temper.calm()
    }

    /// How much what is taken for hits really are, 0..1.
    pub(super) fn pulse(&self) -> f32 {
        self.pulse
    }

    /// How long its last notes sound, 0..1.
    pub(super) fn lasting(&self) -> f32 {
        self.lasting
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

    /// The figure (`figure` in sound.wgsl): lobes it had, lobes it has, how far from one to the other.
    pub(super) fn figure(&self) -> [f32; 4] {
        [self.had, self.lobes, super::smoothstep(0.0, 1.0, self.way), 0.0]
    }

    /// How deep its lobes are, how sharp, how far they whirl (signed), how rough their outline.
    pub(super) fn bent(&self) -> [f32; 4] {
        [K::Figure.get(), self.hard(), (3.0 * self.mode).clamp(-1.0, 1.0) * (1.5 - 0.8 * self.hard()), super::smoothstep(0.1, 0.6, self.rough)]
    }

    /// How wide a ring would be, in samples of the past.
    fn ring(&self) -> f32 {
        (self.period * super::PAST_HZ / 4.0).clamp(5.0, 12.0)
    }

    /// The width of the rings as they are built now.
    pub(super) fn ring_wide(&self) -> f32 {
        self.built[4][0]
    }

    /// (As the song has them, times what is set by hand. The width of Bloom's rings is the song's alone: `ring_wide`.)
    pub(super) fn built(&self) -> [[f32; 4]; SCENES] {
        let mut b = self.built;
        let by = [
            (0, 0, K::StreamWaves), (0, 1, K::StreamEdge), (0, 2, K::StreamSpread), (0, 3, K::StreamSwing),
            (1, 0, K::ReedsMany), (1, 1, K::ReedsLean), (1, 2, K::ReedsRound),
            (2, 0, K::AuroraFolds), (2, 1, K::AuroraDeep), (2, 2, K::AuroraRays),
            (3, 0, K::DropsSize), (3, 1, K::DropsRim), (3, 2, K::DropsSpeed), (3, 3, K::DropsStick),
            (4, 1, K::BloomLoose), (4, 2, K::BloomRound), (4, 3, K::BloomDeep),
        ];
        by.into_iter().for_each(|(scene, i, k)| b[scene][i] *= k.get());
        b[1][0] = b[1][0].round().max(1.0);
        b
    }

    /// The time from beat to beat (s).
    pub(super) fn period(&self) -> f32 {
        self.period
    }

    /// How fast everything goes: 0.5 = a slow song with little in it .. 1 = 100 beats a minute,
    /// a few hits in each .. 2.4 = quick and dense.
    pub(super) fn speed(&self) -> f32 {
        self.speed * K::Speed.get()
    }

    /// How soon light dims after it was given off, to a faint rest that stays a good while, 0..1:
    /// the slower the song the more. Loud music (`loud`, 0..1) and notes that last hold it up.
    pub(super) fn hush(&self, loud: f32) -> f32 {
        super::smoothstep(1.0, 0.5, self.speed) * (1.0 - 0.45 * loud) * (1.0 - 0.6 * self.lasting)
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
        let club = |i: usize| Sound { volume: 0.9, period: 0.42, steady: 1.0, bright: 0.6 + 0.1 * (i as f32 * 0.01).sin(), punch: 0.6, rush: 12.0, mode: 0.8, ..Sound::default() };
        let slow = |_: usize| Sound { volume: 0.5, period: 0.9, steady: 1.0, bright: 0.2, punch: 0.1, rush: 2.0, mode: -0.8, ..Sound::default() };
        let after = |sound: &dyn Fn(usize) -> Sound, from: usize| {
            let mut song = Song::new();
            (from..from + 3000).for_each(|i| song.advance(0.01, &sound(i), |_| 0.0));
            song
        };
        let (a, again, b) = (after(&club, 0), after(&club, 170), after(&slow, 0));
        assert_eq!((a.lobes, a.way), (again.lobes, 1.0));
        assert!(a.lobes >= b.lobes + 3.0 && a.bent()[2] > 0.3 && b.bent()[2] < -0.3, "{} {}", a.lobes, b.lobes);
    }

    #[test]
    fn a_drone_has_no_fire_and_a_storm_has_all() {
        let ambient = heard(&Sound { volume: 0.95, punch: 0.22, rush: 6.5, frenzy: 0.3, steady: 0.35, ..Sound::default() });
        let piano = heard(&Sound { volume: 0.8, punch: 0.12, rush: 2.0, frenzy: 0.2, steady: 1.0, ..Sound::default() });
        let pop = heard(&Sound { volume: 0.85, punch: 0.6, rush: 5.9, harsh: 0.2, frenzy: 0.6, steady: 1.0, ..Sound::default() });
        let storm = heard(&Sound { volume: 0.95, punch: 1.0, rush: 15.0, harsh: 0.5, rough: 0.2, frenzy: 0.8, steady: 1.0, ..Sound::default() });
        let fires = [&ambient, &piano, &pop, &storm].map(Song::fire);
        assert!(fires[0] < 0.08 && fires[1] < 0.1 && (0.3..0.8).contains(&fires[2]) && fires[3] > 0.9, "{fires:?}");
        assert!(ambient.pulse() < 0.1 && piano.pulse() > 0.9);
    }

    #[test]
    fn another_song_is_noticed_and_one_heard_before_known_again() {
        let club = Sound { volume: 0.9, period: 0.42, steady: 1.0, bright: 0.65, punch: 0.8, rush: 12.0, tone: [0.4, 0.3], ..Sound::default() };
        let slow = Sound { volume: 0.5, period: 0.9, steady: 1.0, bright: 0.2, punch: 0.1, rush: 2.0, tone: [-0.1, -0.5], ..Sound::default() };
        let play = |song: &mut Song, sound: &Sound, seconds: f32| (0..(seconds * 100.0) as usize).for_each(|_| song.advance(0.01, sound, |_| 0.0));
        // Without a gap between them, by ear.
        let mut song = Song::new();
        play(&mut song, &club, 60.0);
        let first = song.lobes;
        play(&mut song, &slow, 25.0);
        assert!(song.lobes < first && song.punch < 0.2 && song.heard.len() == 1, "{song:?}");
        // By name: there at once.
        let mut song = Song::new();
        song.named(7);
        play(&mut song, &club, 40.0);
        song.named(9);
        play(&mut song, &slow, 40.0);
        song.named(7);
        play(&mut song, &club, 0.3);
        assert!(song.lobes == first && song.punch > 0.7, "{song:?}");
    }

    #[test]
    fn slow_songs_go_slowly_and_dim_soon_unless_loud_or_long() {
        let play = |sound: Sound| {
            let mut song = Song::new();
            (0..2000).for_each(|_| song.advance(0.01, &sound, |_| 0.0));
            song
        };
        let club = play(Sound { volume: 0.9, period: 0.43, steady: 1.0, rush: 9.0, punch: 0.9, ..Sound::default() });
        let usual = play(Sound { volume: 0.9, period: 0.5, steady: 1.0, rush: 5.0, punch: 0.8, ..Sound::default() });
        let slow = Sound { volume: 0.6, period: 0.75, steady: 1.0, rush: 2.0, ..Sound::default() };
        let (long, slow) = (play(Sound { bass_held: 4.0, ..slow }), play(slow));
        assert!(club.speed() > 1.5 && (1.0..1.3).contains(&usual.speed()) && slow.speed() < 0.75, "{} {} {}", club.speed(), usual.speed(), slow.speed());
        assert!(club.hush(0.5) == 0.0 && slow.hush(0.2) > 0.4);
        assert!(slow.hush(1.0) < 0.7 * slow.hush(0.0) && long.hush(0.2) < 0.5 * slow.hush(0.2));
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
