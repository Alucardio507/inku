//! Sound that was worked out before, to be had again and again as it was (`Take`): a stretch of what was heard, or a
//! made-up song (`MADE`) nobody has to listen to. The same moment is always the same numbers, so a picture that moves
//! to it can be compared with itself.

use crate::analysis::{Analyser, HOP, RATE};
use crate::songs::{Kind, song};
use crate::tour::tour;
use crate::{BANDS, Sound};

/// The made-up music there is: its name, and what it is there to show.
pub const MADE: [(&str, &str); 13] = [
    ("Drone", "Long soft chords, nothing struck"),
    ("Piano", "Single notes, alone and slow"),
    ("Lo-fi", "Slow swung drums under warm chords"),
    ("Ballad", "A voice over a slow beat, a long held bass"),
    ("Pop", "An even beat, bass and chords at 112"),
    ("House", "As even as a machine: a kick on every beat, quick plucks at 126"),
    ("Metal", "Distorted guitars, crashes, quick drums: rages without a break"),
    ("Hardstyle", "A distorted kick on every beat at 158 and a screaming lead"),
    ("Build-up and drop", "The bass goes, tension rises, and it all comes back at once"),
    ("Slow and heavy", "Very slow, very deep, very loud"),
    ("Stabs and gaps", "Short chords with silence between them"),
    ("Echo and hall", "Plucks with an echo, then slow notes in a hall"),
    ("Everything in turn", "A minute and a half of all of it, one thing after another"),
];

/// Bars of a song in one round (its chords and tune are back where they began after eight).
const BARS: f32 = 8.0;

/// A stretch of sound as numbers, played round and round.
pub struct Take {
    /// Each with its time from the beginning (s), in order; never empty.
    sounds: Vec<(f32, Sound)>,
    long: f32,
    /// What had been counted before it began, and by its end.
    before: Counts,
    after: Counts,
}

/// What only ever grows in a `Sound`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts(pub [u32; 8]);

impl Counts {
    pub fn of(s: &Sound) -> Counts {
        Counts([s.beats, s.snaps, s.ticks, s.notes, s.changes, s.drops, s.chords, s.looks])
    }

    pub fn put(self, s: &mut Sound) {
        [s.beats, s.snaps, s.ticks, s.notes, s.changes, s.drops, s.chords, s.looks] = self.0;
    }

    /// How many more than `before` (none, if it has begun anew since).
    pub fn since(self, before: Counts) -> Counts {
        Counts(std::array::from_fn(|i| self.0[i].saturating_sub(before.0[i])))
    }

    pub fn plus(self, more: Counts) -> Counts {
        Counts(std::array::from_fn(|i| self.0[i].wrapping_add(more.0[i])))
    }
}

impl Take {
    /// `sounds`: each with its time (s), in order. `before`: the last one before them, if any. None if there is too little to play.
    pub fn new(mut sounds: Vec<(f32, Sound)>, before: Option<&Sound>) -> Option<Take> {
        let (first, last) = (sounds.first()?.0, sounds.last()?.0);
        if last - first < 0.5 {
            return None;
        }
        let step = (last - first) / (sounds.len() - 1) as f32;
        let before = Counts::of(before.unwrap_or(&sounds[0].1));
        let after = Counts::of(&sounds.last()?.1);
        sounds.iter_mut().for_each(|(t, _)| *t -= first);
        Some(Take { sounds, long: last - first + step, before, after })
    }

    /// One of `MADE`. Takes a second or so to work out.
    pub fn made(which: usize) -> Take {
        const EVERY: f32 = HOP as f32 / RATE as f32;
        let kinds = [Kind::Ambient, Kind::Piano, Kind::Lofi, Kind::Ballad, Kind::Pop, Kind::House, Kind::Metal, Kind::Hardstyle];
        let (frames, from, to) = match kinds.get(which) {
            // (Played twice: the second time round nothing is new to who listens.)
            Some(&kind) => {
                let round = BARS * 240.0 / kind.bpm();
                (song(kind, 2.0 * round), round, 2.0 * round)
            }
            None => {
                let (from, to) = [(20.0, 45.5), (62.0, 72.0), (82.0, 88.0), (46.0, 59.0)].get(which - kinds.len()).copied().unwrap_or((0.0, 97.0));
                (tour().frames, from, to)
            }
        };
        let mut analyser = Analyser::new();
        let all: Vec<Sound> = frames.into_iter().take((to * RATE as f32) as usize).filter_map(|f| analyser.push([f])).collect();
        let first = ((from / EVERY) as usize).min(all.len() - 1);
        let sounds = all[first..].iter().enumerate().map(|(i, s)| (i as f32 * EVERY, *s)).collect();
        Take::new(sounds, first.checked_sub(1).map(|i| &all[i])).expect("seconds of it")
    }

    /// How long one round is (s).
    pub fn long(&self) -> f32 {
        self.long
    }

    /// What is heard `t` seconds after its beginning, for as many rounds as it takes. What is counted goes on counting, from 0.
    pub fn at(&self, t: f64) -> Sound {
        let t = t.max(0.0);
        let round = (t / self.long as f64).floor();
        let within = (t - round * self.long as f64) as f32;
        let i = self.sounds.partition_point(|(at, _)| *at <= within).max(1) - 1;
        let mut sound = self.sounds[i].1;
        let whole = self.after.since(self.before);
        let rounds = Counts(whole.0.map(|n| n.wrapping_mul(round as u32)));
        Counts::of(&sound).since(self.before).plus(rounds).put(&mut sound);
        sound
    }
}

/// How loud a group of pitch ranges is, and that made to be `loud`.
pub fn set_bands(sound: &mut Sound, group: std::ops::Range<usize>, loud: f32) {
    let most = sound.bands[group.clone()].iter().fold(0.0f32, |a, &b| a.max(b));
    // (As the ranges are next to each other now; all alike if none sounds.)
    let by = loud / most.max(0.05);
    let put = |v: f32| if most > 0.05 { (v * by).min(1.0) } else { loud };
    for b in group.start..group.end.min(BANDS) {
        sound.bands[b] = put(sound.bands[b]);
        sound.fine[b] = sound.fine[b].map(put);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_take_goes_round_and_its_hits_go_on_counting() {
        let all: Vec<(f32, Sound)> = (0..100).map(|i| (3.0 + i as f32 * 0.01, Sound { beats: 40 + (i + 1) / 50, volume: i as f32, ..Sound::default() })).collect();
        let take = Take::new(all, Some(&Sound { beats: 40, ..Sound::default() })).unwrap();
        assert!((take.long() - 1.0).abs() < 1e-3);
        assert_eq!([0.0, 0.495, 0.995, 1.2, 3.6].map(|t| take.at(t).beats), [0, 1, 2, 2, 7]);
        assert_eq!(take.at(0.105).volume, take.at(5.105).volume);
        assert!(Take::new(vec![(0.0, Sound::default())], None).is_none());
    }

    #[test]
    fn every_made_up_song_is_what_it_says() {
        let takes: Vec<Take> = std::thread::scope(|on| {
            let all: Vec<_> = (0..MADE.len()).map(|i| on.spawn(move || Take::made(i))).collect();
            all.into_iter().map(|t| t.join().expect("made")).collect()
        });
        let of = |name: &str| &takes[MADE.iter().position(|m| m.0 == name).expect("there")];
        let most = |take: &Take, f: fn(&Sound) -> f32| take.sounds.iter().map(|(_, s)| f(s)).fold(0.0f32, f32::max);
        assert!(takes.iter().all(|t| t.long() > 5.0 && most(t, |s| s.volume) > 0.1));
        let house = of("House");
        let kicks = house.at(house.long() as f64).beats;
        assert!((30..=34).contains(&kicks), "{kicks}");
        let drop = of("Build-up and drop");
        assert!(drop.at(drop.long() as f64 - 0.02).drops >= 1 && most(drop, |s| s.tension) > 0.5);
        assert!(of("Drone").at(20.0).beats <= 2 && most(of("Metal"), |s| s.harsh) > 0.4);
    }

    #[test]
    fn bands_are_set_as_they_stand_to_each_other() {
        let mut s = Sound::default();
        s.bands[0] = 0.2;
        s.bands[1] = 0.4;
        set_bands(&mut s, 0..4, 0.8);
        assert!((s.bands[0] - 0.4).abs() < 1e-6 && s.bands[1] == 0.8 && s.bands[2] == 0.0);
        set_bands(&mut s, 8..12, 0.5);
        assert!(s.bands[8..12].iter().all(|&b| b == 0.5) && s.fine[9][1] == 0.5);
    }
}
