//! Which effects there are beside what the canvas itself gives off (the main line, the hits' rings,
//! the light in the air): all at once they would only be noise. Each belongs to one kind of sound
//! (`suits`) and comes when that is heard, so the same music always brings the same ones; nothing is
//! left to chance. One at a time, the one that suits best, and it stays for as long as the music goes on doing what
//! brought it, a steady rhythm above all; then for a while there is none. Every other time what prints the picture (`GUESTS`)
//! joins one that has been there for a bit, and the two become one: cells made of letters, a spiral in dots. They fade in and out over seconds, slowly in calm music.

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
/// It has to suit this well to come, and goes when it does no more than this.
const COMES_AT: f32 = 0.42;
const GOES_AT: f32 = 0.24;
/// How much longer it holds on in a rhythm that repeats.
const HOLDS: f32 = 0.10;
/// One that is there stays this long at least (s), and makes way only for one that suits so much better, once it has been
/// there for `SETTLED`.
const LEAST: f32 = 9.0;
const BETTER: f32 = 0.20;
const SETTLED: f32 = 24.0;
/// For so long there is none after one has gone (s); in calm music, where they are quiet, hardly.
const NONE: f32 = 12.0;
/// How much less one suits that has been there for long.
const WEARY: f32 = 0.30;
/// How long they take to come and to go (s); in calm music so many times as long.
const COMES: f32 = 1.6;
const GOES: f32 = 2.2;
const SLOWER: f32 = 2.0;
/// What prints the picture coarsely (`PRINTED`) stays so long at most, and then none of it comes for so long (s).
const PRINTED: [Extra; 5] = [Pixels, Letters, Sort, Fall, Poster];
const PRINT_STAYS: f32 = 26.0;
const PRINT_RESTS: f32 = 45.0;
/// What may join one that has been there for so long (s), at how much suiting, and for how long at most (s).
const GUESTS: [Extra; 3] = [Pixels, Letters, Poster];
const HOSTS: [Extra; 7] = [Spiral, Tongues, Runners, Sort, Fall, Poster, Life];
const JOINS_AFTER: f32 = 6.0;
const JOINS_AT: f32 = 0.12;
const GUEST_STAYS: f32 = 16.0;
/// Life comes after this long of machine music, stays so long, and then not again for so long (s).
const LIFE_AFTER: f32 = 32.0;
const LIFE_STAYS: f32 = 22.0;
const LIFE_RESTS: f32 = 100.0;

#[derive(Clone)]
pub(super) struct Turns {
    shown: [f32; EXTRAS],
    on: [bool; EXTRAS],
    /// Since it came or went (s), and how weary one is of it, 0..1.
    since: [f32; EXTRAS],
    tired: [f32; EXTRAS],
    changes: u32,
    /// What plays, over some seconds, 0..1 each: deep, how many ranges at once, a clear tune, one that
    /// is drawn out, bass that is held.
    deep: f32,
    full: f32,
    tune: f32,
    sung: f32,
    drone: f32,
    /// Hats, notes, beats and snares a second.
    ticks: f32,
    notes: f32,
    drums: f32,
    before: [u32; 3],
    /// For how long it has been as even as a machine; since `Life` last began (s).
    machine: f32,
    lived: f32,
    /// Since there last was one of `PRINTED`, and any (s).
    plain: f32,
    none: f32,
    /// Which one is only a guest; how many have come so far; how steady the rhythm is.
    guest: Option<usize>,
    came: u32,
    steady: f32,
    /// For how long there has been music (s).
    heard: f32,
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
        Turns {
            shown: [0.0; EXTRAS],
            on: [false; EXTRAS],
            since: [PRINT_RESTS + 1.0; EXTRAS],
            tired: [0.0; EXTRAS],
            changes: 0,
            deep: 0.0,
            full: 0.0,
            tune: 0.0,
            sung: 0.0,
            drone: 0.0,
            ticks: 0.0,
            notes: 0.0,
            drums: 0.0,
            before: [0; 3],
            machine: 0.0,
            lived: LIFE_RESTS,
            plain: PRINT_RESTS,
            none: NONE,
            guest: None,
            came: 0,
            steady: 0.0,
            heard: 0.0,
        }
    }

    fn listen(&mut self, dt: f32, sound: &Sound, like: Like) {
        let ramp = super::smoothstep;
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        let most = |r: std::ops::Range<usize>| sound.bands[r].iter().fold(0.0f32, |a, &b| a.max(b));
        self.deep += (most(0..3) - self.deep) * k(2.0);
        self.full += (sound.bands.iter().filter(|&&b| b > 0.15).count() as f32 / 16.0 - self.full) * k(2.0);
        self.tune += ((1.6 * sound.clear).min(1.0) - self.tune) * k(2.0);
        let sung = ramp(0.12, 0.35, sound.clear) * ramp(0.35, 1.1, sound.held);
        self.sung += (sung - self.sung) * k(if sung > self.sung { 1.0 } else { 4.0 });
        self.drone += (ramp(0.5, 1.5, sound.bass_held) - self.drone) * k(2.0);
        self.steady += (sound.steady - self.steady) * k(3.0);
        let counts = [sound.ticks, sound.notes, sound.beats + sound.snaps];
        if dt > 0.0 {
            for ((rate, now), before) in [&mut self.ticks, &mut self.notes, &mut self.drums].into_iter().zip(counts).zip(self.before) {
                *rate += (now.wrapping_sub(before).min(4) as f32 / dt - *rate) * k(3.0);
            }
        }
        self.before = counts;
        // (Music in which everything is on the beat and nothing rings on: quick, but not angry.)
        let machine = sound.steady > 0.85 && self.drums > 1.2 && sound.rush > 6.0 && sound.harsh < 0.3 && like.fire > 0.4;
        self.machine = if machine { self.machine + dt } else { (self.machine - 2.0 * dt).max(0.0) };
        self.lived += dt;
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, like: Like) {
        let playing = sound.volume > 0.02;
        self.listen(dt, sound, like);
        self.heard = if playing { self.heard + dt } else { 0.0 };
        // (Each part of the song starts afresh: it brings what it brought before.)
        if sound.changes != self.changes {
            self.tired = [0.0; EXTRAS];
        }
        self.changes = sound.changes;
        self.since.iter_mut().for_each(|s| *s += dt);
        self.plain = if PRINTED.iter().any(|&e| self.on[e as usize]) { 0.0 } else { self.plain + dt };
        self.none = if self.on.iter().any(|&on| on) { 0.0 } else { self.none + dt * (1.0 + 3.0 * like.calm) };
        // (First it listens to what the music is like.)
        if self.heard > 3.0 {
            self.choose(like);
        }
        // (With the music gone there is nothing to linger for.)
        let slower = if playing { 1.0 + (SLOWER - 1.0) * like.calm } else { 0.5 };
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        for i in 0..EXTRAS {
            let on = self.on[i] && playing;
            self.shown[i] += (on as u8 as f32 - self.shown[i]) * k(if on { COMES } else { GOES } * slower);
            self.tired[i] += (self.on[i] as u8 as f32 - self.tired[i]) * k(if self.on[i] { 45.0 } else { 25.0 });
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
            Petals => 0.75 * lasting * (1.0 - 0.6 * fire) * (1.0 - 0.6 * self.sung),
            Shafts => 1.15 * self.sung * (1.0 - 0.4 * fire),
            Motes => ramp(0.3, 0.9, self.notes) * ramp(7.0, 4.5, self.notes) * ramp(2.4, 1.0, self.drums) * ramp(0.6, 0.95, pulse) * (0.2 + 0.7 * calm),
            Figures => self.drone * (0.70 + 0.15 * fire) * (1.0 - 0.6 * ramp(0.6, 1.8, self.drums)),
            Sort => ramp(0.12, 0.4, self.tune) * ramp(0.35, 0.65, fire) * ramp(1.0, 2.0, self.drums) * 0.8,
            Fall => ramp(0.35, 0.75, self.deep) * ramp(0.3, 0.6, fire) * ramp(0.4, 1.0, self.drums) * ramp(4.5, 2.5, self.drums) * 0.85,
            Poster => ramp(0.2, 0.6, lasting) * ramp(0.25, 0.5, self.full) * ramp(0.25, 0.5, fire) * 0.85,
            Life => {
                let on = self.on[Life as usize];
                if self.machine > if on { 0.0 } else { LIFE_AFTER } && (on && self.lived < LIFE_STAYS || self.lived > LIFE_RESTS) { 1.2 } else { 0.0 }
            }
        }
    }

    fn choose(&mut self, like: Like) {
        let score: [f32; EXTRAS] = std::array::from_fn(|i| self.suits(ALL[i], like) - if ALL[i] == Life { 0.0 } else { WEARY * self.tired[i] });
        // (The cells have it all to themselves, and a storm is enough by itself.)
        let alone = self.on[Life as usize] || self.suits(Life, like) > COMES_AT;
        let printed = |i: usize| PRINTED.contains(&ALL[i]);
        let goes_at = GOES_AT - HOLDS * self.steady;
        for i in 0..EXTRAS {
            let guest = self.guest == Some(i);
            let done = if guest { self.since[i] > GUEST_STAYS || score[i] < 0.5 * JOINS_AT } else { printed(i) && self.since[i] > PRINT_STAYS || score[i] < goes_at };
            if self.on[i] && (self.since[i] > LEAST && done || alone && ALL[i] != Life && !guest || ALL[i] == Spiral && like.wild > 0.3) {
                (self.on[i], self.since[i]) = (false, 0.0);
            }
        }
        let best = |on: bool, all: &[bool; EXTRAS]| (0..EXTRAS).filter(|&i| all[i] == on).max_by(|&a, &b| if on { score[b].total_cmp(&score[a]) } else { score[a].total_cmp(&score[b]) });
        if self.guest.is_some_and(|i| !self.on[i]) {
            self.guest = None;
        }
        let there = self.on.iter().filter(|&&on| on).count();
        if let (Some(guest), 1) = (self.guest, there) {
            // (Its host has gone.)
            (self.on[guest], self.since[guest], self.guest) = (false, 0.0, None);
            return;
        }
        if there == 1 && self.came.is_multiple_of(2) {
            let host = best(true, &self.on).expect("one");
            if HOSTS.contains(&ALL[host]) && self.since[host] > JOINS_AFTER {
                // (Whoever came with this one before comes again: it goes by the music.)
                let join = GUESTS.iter().map(|&e| e as usize).filter(|&i| i != host && score[i] > JOINS_AT && self.since[i] > PRINT_RESTS).max_by(|&a, &b| score[a].total_cmp(&score[b]));
                if let Some(guest) = join {
                    (self.on[guest], self.since[guest], self.guest) = (true, 0.0, Some(guest));
                    return;
                }
            }
        }
        if there == 0 && self.none < NONE || there > 1 {
            return;
        }
        let Some(new) = best(false, &self.on).filter(|&i| score[i] > COMES_AT && !(printed(i) && self.plain < PRINT_RESTS) && self.since[i] > 0.5 * LEAST) else { return };
        if there >= 1 {
            // (Full: only the one that suits least makes way, and only for a clearly better one.)
            let Some(old) = best(true, &self.on).filter(|&i| self.since[i] > SETTLED && score[new] > score[i] + BETTER || ALL[new] == Life) else { return };
            (self.on[old], self.since[old]) = (false, 0.0);
        }
        (self.on[new], self.since[new]) = (true, 0.0);
        self.came += 1;
        if ALL[new] == Life {
            self.lived = 0.0;
        }
    }

    /// How much there is of one, 0..1.
    pub(super) fn of(&self, extra: Extra) -> f32 {
        let x = self.shown[extra as usize];
        if x < super::STILL { 0.0 } else { x }
    }

    /// Only this one (or these, `A+B`), whatever plays.
    #[cfg(test)]
    pub(super) fn hold(&mut self, name: &str) {
        self.shown = ALL.map(|e| name.split('+').any(|n| n == format!("{e:?}")) as u8 as f32);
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
        assert!(of(ambient, Figures) + of(ambient, Petals) > 0.4 && of(piano, Motes) > 0.4 && of(ballad, Shafts) > 0.2);
        assert!(of(house, Life) > 0.1 && of(house, Life) < 0.5 && of(metal, Poster) > 0.1 && of(6, Sort) > 0.1 && of(house, Fall) > 0.05);
        for calm in [ambient, piano, ballad] {
            assert!(all[calm].1 <= 1 && [Spiral, Pixels, Letters, Sort, Fall, Poster, Life].iter().all(|&e| of(calm, e) == 0.0), "{:?}", all[calm]);
        }
        assert!((0..kinds.len()).all(|i| PRINTED.iter().map(|&e| of(i, e)).sum::<f32>() < 0.85));
        assert!(all.iter().all(|(_, most)| *most <= 2));
        assert_eq!(all[1].0, all[7].0);
    }

    #[test]
    fn one_stays_while_its_rhythm_goes_on_a_guest_joins_and_both_go_with_it() {
        let like = Like { fire: 0.8, calm: 0.0, pulse: 1.0, wild: 0.0, lasting: 0.0 };
        let mut turns = Turns::new();
        turns.came = 1;
        // (A driving bass with hats, on the beat.)
        let sound = |i: u32| Sound { volume: 0.5, bands: std::array::from_fn(|b| if b < 3 { 0.9 } else { 0.0 }), steady: 1.0, ticks: i / 25, ..Sound::default() };
        let (mut spiral, mut both, mut most) = (0, 0, 0);
        for i in 0..6000 {
            turns.advance(0.01, &sound(i), like);
            spiral += turns.on[Spiral as usize] as u32;
            both += (turns.on[Spiral as usize] && turns.on[Pixels as usize]) as u32;
            most = most.max(turns.on.iter().filter(|&&on| on).count());
        }
        assert!(spiral > 3000 && both > 800 && both < spiral && most == 2, "{spiral} {both} {most}");
        // (The bass stops, and the hats.)
        for _ in 0..1200 {
            turns.advance(0.01, &Sound { volume: 0.5, ticks: 240, ..Sound::default() }, Like { fire: 0.2, ..like });
        }
        assert!(turns.on.iter().all(|&on| !on));
    }
}
