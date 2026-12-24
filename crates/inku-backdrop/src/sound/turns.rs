//! Which effects there are beside what the canvas itself gives off (the main line, the hits' rings,
//! the light in the air): all at once they would only be noise. Each belongs to one kind of sound
//! (`suits`), each as picky (its rarity in `tune`) as it takes, so that over many real songs none is always there and none hardly ever. The one whose sound is heard most
//! leads for as long as that goes on, and is the stronger the more there is of it; where nothing stands out there is none.
//! Only what is heard decides, over the last seconds: no turns, no clocks, no counting, so the same music brings the same
//! ones, from wherever one begins to listen. In a song's loud passages what prints the picture (`GUESTS`)
//! joins the one that leads, and the two become one: cells made of letters, a spiral in dots. They fade in and out over seconds, slowly in calm music.
//! The poster changes all of the picture: it leaves after a while and then rests, however well it suits. When each comes and how
//! strong it is can be set by hand (`tune`).

use super::super::tune::{self, K};
use inku_audio::Sound;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(usize)]
pub(super) enum Extra {
    /// The bass written round the canvas as the groove of a record: a bass that really drives.
    Spiral,
    /// The light in the air printed in coarse dots, as on an old screen: quick hats.
    Pixels,
    /// The light written in letters, as on a terminal: quick notes as even as a machine's.
    Letters,
    /// Tongues of light on the canvas's border, one a pitch range: a full range all at once.
    Tongues,
    /// A light that runs along the border for each note: quick clear notes.
    Runners,
    /// A petal for each long note: chords that are held.
    Petals,
    /// Shafts of light past the canvas, which throws its shadow into them: a voice or a tune drawn out.
    Shafts,
    /// Motes of light that rise from the canvas, one a note: single notes in quiet music.
    Motes,
    /// The figures sand draws on a plate that sounds, another for each pitch: a bass that is held.
    Figures,
    /// Columns sorted by how bright they are: a tune over a driving beat.
    Sort,
    /// Columns that drop at each kick: few, heavy, deep ones.
    Fall,
    /// The light in flat steps, as a poster is printed: full chords that are held over a beat.
    Poster,
    /// Cells that live and die by the beat (`life`): music as even as a machine, for a good while. Rare.
    Life,
}

use Extra::*;

const EXTRAS: usize = 13;
const ALL: [Extra; EXTRAS] = [Spiral, Pixels, Letters, Tongues, Runners, Petals, Shafts, Motes, Figures, Sort, Fall, Poster, Life];
/// How long it listens before it first chooses (s).
const FIRST: f32 = 4.0;
/// By then it is known better, and it chooses once more as if there were none (s).
const KNOWN: f32 = 14.0;
/// What may join which.
const GUESTS: [Extra; 3] = [Pixels, Letters, Poster];
const HOSTS: [Extra; 7] = [Spiral, Tongues, Runners, Sort, Fall, Poster, Life];

#[derive(Clone)]
pub(super) struct Turns {
    shown: [f32; EXTRAS],
    /// How well each suits, over some seconds.
    score: [f32; EXTRAS],
    /// The one that leads, and the one that joined it; since they came (s).
    lead: Option<usize>,
    guest: Option<usize>,
    since: f32,
    joined: f32,
    /// What plays, over some seconds, 0..1 each: deep, how many ranges at once, a clear tune, one that
    /// is drawn out, bass that is held, how steady the rhythm is, how loud the passage, how much it is like a machine.
    deep: f32,
    full: f32,
    tune: f32,
    sung: f32,
    drone: f32,
    steady: f32,
    level: f32,
    machine: f32,
    /// Hats, notes, beats and snares a second.
    ticks: f32,
    notes: f32,
    drums: f32,
    before: [u32; 3],
    /// For how long there has been music, the poster, and none since it left (s).
    heard: f32,
    posted: f32,
    rested: f32,
}

/// What the song is like, 0..1 each (`Song`).
#[derive(Clone, Copy)]
pub(super) struct Like {
    pub(super) fire: f32,
    pub(super) calm: f32,
    /// How much its hits are really hits.
    pub(super) pulse: f32,
    /// How much of a storm there is (`Song::wild`).
    pub(super) wild: f32,
    /// How long its notes sound.
    pub(super) lasting: f32,
}

impl Turns {
    pub(super) fn new() -> Turns {
        Turns { shown: [0.0; EXTRAS], score: [0.0; EXTRAS], lead: None, guest: None, since: 0.0, joined: 0.0, deep: 0.0, full: 0.0, tune: 0.0, sung: 0.0, drone: 0.0, steady: 0.0, level: 0.0, machine: 0.0, ticks: 0.0, notes: 0.0, drums: 0.0, before: [0; 3], heard: 0.0, posted: 0.0, rested: 1e6 }
    }

    fn listen(&mut self, dt: f32, sound: &Sound) {
        let ramp = super::smoothstep;
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        let most = |r: std::ops::Range<usize>| sound.bands[r].iter().fold(0.0f32, |a, &b| a.max(b));
        self.deep += (most(0..3) - self.deep) * k(2.0);
        self.full += (sound.bands.iter().filter(|&&b| b > 0.15).count() as f32 / 16.0 - self.full) * k(2.0);
        self.tune += ((1.6 * sound.clear).min(1.0) - self.tune) * k(2.0);
        let sung = ramp(0.12, 0.35, sound.clear) * ramp(0.35, 1.1, sound.held);
        self.sung += (sung - self.sung) * k(if sung > self.sung { 1.0 } else { 4.0 });
        self.drone += (ramp(0.35, 1.0, sound.bass_held) - self.drone) * k(2.0);
        self.steady += (sound.steady - self.steady) * k(3.0);
        let counts = [sound.ticks, sound.notes, sound.beats + sound.snaps];
        if dt > 0.0 {
            for ((rate, now), before) in [&mut self.ticks, &mut self.notes, &mut self.drums].into_iter().zip(counts).zip(self.before) {
                *rate += (now.wrapping_sub(before).min(4) as f32 / dt - *rate) * k(3.0);
            }
        }
        self.before = counts;
        self.level += (sound.level - self.level) * k(3.0);
        // (Music in which everything is on the beat and nothing rings on: quick, but not angry.)
        let machine = ramp(0.85, 0.98, sound.steady) * ramp(1.0, 2.2, self.drums) * ramp(6.0, 12.0, sound.rush) * ramp(0.4, 0.2, sound.harsh);
        self.machine += (machine - self.machine) * k(6.0);
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, like: Like) {
        let playing = sound.volume > 0.02;
        self.listen(dt, sound);
        self.heard = if playing { self.heard + dt } else { 0.0 };
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        let judged = k((0.4 * self.heard).clamp(0.5, K::Judged.get().max(0.5)));
        for (i, &extra) in ALL.iter().enumerate() {
            let (mode, _, picky) = tune::of_effect(i);
            let may = (mode != tune::OFF) as u8 as f32;
            self.score[i] += (self.suits(extra, like).clamp(0.0, 1.0).powf(picky) * may - self.score[i]) * judged;
        }
        (self.since, self.joined) = (self.since + dt, self.joined + dt);
        // (First it listens to what the music is like.)
        if self.heard > FIRST {
            self.choose(self.heard > KNOWN && self.heard - dt <= KNOWN);
        }
        self.tire(dt);
        // (With the music gone there is nothing to linger for.)
        let slower = if playing { 1.0 + (K::Slower.get() - 1.0) * like.calm } else { 0.5 };
        for i in 0..EXTRAS {
            let mode = tune::of_effect(i).0;
            let on = playing && mode != tune::OFF && (mode == tune::ON || self.lead == Some(i) || self.guest == Some(i));
            // (The more of its sound there is, the more of it; but one that is there is seen to be.)
            let goal = if on { 0.72 + 0.28 * super::smoothstep(K::GoesAt.get().min(0.79), 0.8, self.score[i]) } else { 0.0 };
            self.shown[i] += (goal - self.shown[i]) * k(if on { K::Comes } else { K::Goes }.get() * slower);
        }
    }

    /// How well one suits what plays, about 0..1.
    fn suits(&self, extra: Extra, Like { fire, calm, pulse, wild, lasting }: Like) -> f32 {
        let ramp = super::smoothstep;
        match extra {
            // (In a storm its turns would be torn to shreds.)
            Spiral => ramp(0.45, 0.8, fire) * (0.45 + 0.75 * self.deep) * (1.0 - wild),
            Pixels => ramp(2.0, 7.0, self.ticks) * (0.35 + 0.55 * fire) * (1.0 - 0.5 * calm),
            Letters => ramp(1.2, 3.5, self.notes) * ramp(0.4, 0.8, self.steady) * ramp(0.3, 0.6, fire) * (0.55 + 0.35 * self.tune),
            Tongues => ramp(0.45, 0.85, self.full) * (0.45 + 0.35 * fire),
            Runners => ramp(2.5, 6.5, self.notes) * ramp(0.2, 0.5, self.tune) * (0.5 + 0.25 * fire),
            Petals => 0.9 * lasting * (1.0 - 0.6 * fire) * (1.0 - 0.6 * self.sung),
            Shafts => 1.15 * self.sung * (1.0 - 0.4 * fire),
            Motes => ramp(0.3, 0.9, self.notes) * ramp(7.0, 4.5, self.notes) * ramp(2.4, 1.0, self.drums) * ramp(0.6, 0.95, pulse) * (0.2 + 0.7 * calm),
            Figures => self.drone * (0.85 + 0.15 * fire) * (1.0 - 0.4 * ramp(1.0, 3.0, self.drums)),
            Sort => ramp(0.12, 0.4, self.tune) * ramp(0.35, 0.65, fire) * ramp(1.0, 2.0, self.drums) * 0.8,
            Fall => ramp(0.3, 0.7, self.deep) * ramp(0.25, 0.55, fire) * ramp(0.4, 1.0, self.drums) * ramp(5.5, 2.5, self.drums),
            Poster => ramp(0.05, 0.4, lasting) * ramp(0.2, 0.45, self.full) * ramp(0.2, 0.45, fire),
            Life => self.machine * ramp(0.3, 0.55, fire) * (1.0 - 0.5 * wild),
        }
    }

    /// The poster has been there long enough: it goes, and rests.
    fn tire(&mut self, dt: f32) {
        let poster = Some(Poster as usize);
        let there = self.lead == poster || self.guest == poster;
        self.posted = if there { self.posted + dt } else { 0.0 };
        self.rested += dt;
        if self.posted > K::PosterStays.get() {
            if self.lead == poster {
                (self.lead, self.since) = (None, 0.0);
            }
            (self.guest, self.joined) = (self.guest.filter(|_| self.guest != poster), 0.0);
            self.rested = 0.0;
        }
    }

    fn choose(&mut self, anew: bool) {
        let mut score = self.score;
        if self.rested < K::PosterRests.get() {
            score[Poster as usize] = 0.0;
        }
        let (least, joins_at, loud) = (K::Least.get(), K::JoinsAt.get(), K::JoinsLoud.get());
        let best = |all: &mut dyn Iterator<Item = usize>| all.max_by(|&a, &b| score[a].total_cmp(&score[b]));
        let first = best(&mut (0..EXTRAS)).filter(|&i| score[i] > K::ComesAt.get());
        let next = match self.lead {
            None => first,
            Some(_) if anew => first.or(self.lead),
            Some(_) if self.since < least => self.lead,
            Some(old) if score[old] < K::GoesAt.get() => first,
            Some(old) => first.filter(|&new| score[new] > score[old] + K::Better.get()).or(self.lead),
        };
        if next != self.lead {
            (self.lead, self.guest, self.since) = (next, None, 0.0);
        }
        let hosts = self.lead.is_some_and(|i| HOSTS.contains(&ALL[i])) && self.since > K::JoinsAfter.get();
        match self.guest {
            // (Not in and out with every phrase.)
            Some(guest) if self.joined > least && (score[guest] < 0.6 * joins_at || self.level < 0.75 * loud) => (self.guest, self.joined) = (None, 0.0),
            None if hosts && self.level > loud && self.joined > least => {
                self.guest = best(&mut GUESTS.iter().map(|&e| e as usize).filter(|&i| self.lead != Some(i))).filter(|&i| score[i] > joins_at);
                self.joined = 0.0;
            }
            _ => {}
        }
    }

    /// How much there is of one, 0..1.
    pub(super) fn of(&self, extra: Extra) -> f32 {
        let x = self.shown[extra as usize];
        if x < super::STILL { 0.0 } else { x * tune::of_effect(extra as usize).1 }
    }

    /// Only this one (or these, `A+B`), whatever plays.
    #[cfg(test)]
    pub(super) fn hold(&mut self, name: &str) {
        self.shown = ALL.map(|e| name.split('+').any(|n| n == format!("{e:?}")) as u8 as f32);
    }

    /// Which there are.
    #[cfg(test)]
    pub(super) fn there(&self) -> Vec<&'static str> {
        (0..EXTRAS).filter(|&i| self.lead == Some(i) || self.guest == Some(i)).map(|i| Turns::names()[i]).collect()
    }

    /// How well each suits by itself, however picky it is.
    #[cfg(test)]
    pub(super) fn plain(&self) -> [f32; EXTRAS] {
        std::array::from_fn(|i| self.score[i].powf(1.0 / tune::of_effect(i).2))
    }

    pub(super) fn names() -> [&'static str; EXTRAS] {
        ["Spiral", "Pixels", "Letters", "Tongues", "Runners", "Petals", "Shafts", "Motes", "Figures", "Sort", "Fall", "Poster", "Life"]
    }

    /// For who tunes them, in their order.
    pub(super) fn told(&self) -> Vec<tune::Player> {
        let told = |i: usize| tune::Player {
            name: Turns::names()[i].into(),
            shown: self.of(ALL[i]),
            suits: self.score[i],
            state: match tune::of_effect(i).0 {
                tune::OFF => "kept off",
                tune::ON => "kept on",
                _ if self.lead == Some(i) => "leads",
                _ if self.guest == Some(i) => "joined in",
                _ if self.shown[i] > 0.02 => "leaving",
                _ if ALL[i] == Poster && self.rested < K::PosterRests.get() => "rests",
                _ => "",
            },
        };
        (0..EXTRAS).map(told).collect()
    }

    /// Which there are, by name.
    #[cfg(test)]
    pub(super) fn named(&self) -> String {
        ALL.iter().filter(|&&e| self.of(e) > 0.1).map(|e| format!("{e:?} {:.1} ", self.of(*e))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::song::Song;
    use super::*;
    use inku_audio::testing::{EVERY, Kind, heard, song};

    /// How much of the time each is there in a song, and how many at once at most.
    fn over(kind: Kind, seconds: f32) -> ([f32; EXTRAS], usize) {
        let all = heard(song(kind, seconds));
        let (mut turns, mut song) = (Turns::new(), Song::new());
        let (mut there, mut most) = ([0.0; EXTRAS], 0);
        for sound in &all {
            song.advance(EVERY as f32, sound, |_| 0.0);
            turns.advance(EVERY as f32, sound, Like { fire: song.fire(), calm: song.calm(), pulse: song.pulse(), wild: song.wild(), lasting: song.lasting() });
            (0..EXTRAS).for_each(|i| there[i] += (turns.shown[i] > 0.3) as u8 as f32 / all.len() as f32);
            most = most.max(turns.shown.iter().filter(|&&s| s > 0.7).count());
        }
        println!("{kind:?} tune {:.2} drums {:.1} deep {:.2} full {:.2} lasting {:.2}", turns.tune, turns.drums, turns.deep, turns.full, song.lasting());
        println!("{kind:?}: {}", ALL.iter().zip(there).filter(|(_, t)| *t > 0.0).map(|(e, t)| format!("{e:?} {:.0}% ", t * 100.0)).collect::<String>());
        (there, most)
    }

    /// Run with `--nocapture` for which there are in what.
    #[test]
    fn each_comes_with_its_own_sound_and_always_the_same_ones() {
        // (Songs on threads of their own: listening to them takes a while.)
        let kinds = [Kind::Ambient, Kind::Piano, Kind::Ballad, Kind::House, Kind::Metal, Kind::Lofi, Kind::Pop, Kind::Piano];
        let all: Vec<_> = std::thread::scope(|on| {
            let all: Vec<_> = kinds.iter().map(|&kind| on.spawn(move || over(kind, if kind == Kind::House { 70.0 } else { 40.0 }))).collect();
            all.into_iter().map(|t| t.join().expect("heard")).collect()
        });
        let of = |i: usize, extra: Extra| all[i].0[extra as usize];
        let (ambient, piano, ballad, house, metal) = (0, 1, 2, 3, 4);
        assert!(of(ambient, Figures) + of(ambient, Petals) > 0.4 && of(piano, Motes) > 0.4 && of(ballad, Figures) + of(ballad, Shafts) > 0.2);
        assert!(of(house, Life) > 0.1 && of(house, Life) < 0.6 && of(metal, Poster) > 0.1 && of(6, Fall) > 0.1 && of(house, Fall) > 0.05);
        for calm in [ambient, piano, ballad] {
            assert!(all[calm].1 <= 1 && [Spiral, Pixels, Letters, Sort, Fall, Poster, Life].iter().all(|&e| of(calm, e) == 0.0), "{:?}", all[calm]);
        }
        assert!((0..kinds.len()).all(|i| [Pixels, Letters, Sort, Fall].iter().map(|&e| of(i, e)).sum::<f32>() < 0.85));
        assert!(all.iter().all(|(_, most)| *most <= 2));
        assert_eq!(all[1].0, all[7].0);
    }

    #[test]
    fn one_stays_while_its_rhythm_goes_on_a_guest_joins_and_both_go_with_it() {
        let like = Like { fire: 1.0, calm: 0.0, pulse: 1.0, wild: 0.0, lasting: 0.0 };
        let mut turns = Turns::new();
        // (A driving bass with hats, on the beat.)
        let sound = |i: u32| Sound { volume: 0.5, level: 1.0, bands: std::array::from_fn(|b| if b < 3 { 0.9 } else { 0.0 }), steady: 1.0, ticks: i / 12, ..Sound::default() };
        let (mut spiral, mut both, mut most) = (0, 0, 0);
        for i in 0..6000 {
            turns.advance(0.01, &sound(i), like);
            let on = |extra: Extra| turns.there().contains(&Turns::names()[extra as usize]);
            spiral += on(Spiral) as u32;
            both += (on(Spiral) && on(Pixels)) as u32;
            most = most.max(turns.there().len());
        }
        assert!(spiral > 3000 && both > 800 && both < spiral && most == 2, "{spiral} {both} {most}");
        // (The bass stops, and the hats.)
        for _ in 0..1200 {
            turns.advance(0.01, &Sound { volume: 0.5, ticks: 500, ..Sound::default() }, Like { fire: 0.2, ..like });
        }
        assert!(turns.there().is_empty());
    }

    /// Whatever came before, the same music brings the same ones.
    #[test]
    fn only_what_is_heard_decides() {
        let all: Vec<_> = std::thread::scope(|on| [Kind::Metal, Kind::Piano, Kind::House].map(|kind| on.spawn(move || heard(song(kind, 50.0)))).map(|t| t.join().expect("heard")).into_iter().collect());
        let last = |before: &[Sound], now: &[Sound]| {
            let (mut turns, mut song) = (Turns::new(), Song::new());
            for sound in before.iter().chain(now) {
                song.advance(EVERY as f32, sound, |_| 0.0);
                turns.advance(EVERY as f32, sound, Like { fire: song.fire(), calm: song.calm(), pulse: song.pulse(), wild: song.wild(), lasting: song.lasting() });
            }
            turns.lead
        };
        for (i, now) in all.iter().enumerate() {
            let alone = last(&[], now);
            assert!((0..3).filter(|&j| j != i).all(|j| last(&all[j], now) == alone), "{i}: {alone:?}");
        }
    }
}
