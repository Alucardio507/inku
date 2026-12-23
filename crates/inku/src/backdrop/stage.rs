//! The test bench of the music background: what it is given to hear, by hand (the panel is `dock/bench.rs`).
//! * What plays: the computer's sound, a made-up song (`inku_audio::MADE`), or the last seconds of what was heard, round and
//!   round. Those two begin the picture anew and run it on for a while unseen: the same moment always looks the same.
//! * Time: slower, stopped, a step on, a stretch skipped.
//! * Single hits, and any level (`tune::LEVELS`) held where one wants it: both also in silence.
//! * What was heard lately, for the panel's graph; and other views of the picture (`VIEWS`, at the end of sound.wgsl).
//!
//! The panel says what is wanted (free functions), `Stage` does it once a frame. Nothing of it is stored, and without the panel
//! the sound goes through as it is. (The last seconds are kept as numbers, in memory, only while the panel is open.)

use super::sound::Pulse;
use super::tune;
use inku_audio::{Counts, MADE, Sound, Take, set_bands};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::mpsc::{Receiver, TryRecvError, channel};

/// How much of what was heard can be had again (s).
pub(crate) const AGAIN: f32 = 15.0;
/// How long the picture runs on unseen before a song is shown: by then all that takes its time is there (s).
const RUN_IN: f32 = 40.0;
/// Unseen it goes in steps of this (s).
const STRIDE: f32 = 1.0 / 60.0;
/// How far one step on goes while time stands still (s).
const STEP: f32 = 1.0 / 30.0;
/// A hit by hand sounds this long (s).
const RINGS: f32 = 0.45;
/// How much the graph shows (s).
pub(crate) const LATELY: f32 = 12.0;
pub(crate) const VIEWS: [(&str, &str); 6] = [
    ("Picture", "As it is"),
    ("Glass", "The sheet of glass: grey is flat, red and green lean sideways and down, blue is light held in it"),
    ("Light", "Light in the air: bass red, low mids green, voice and shafts blue"),
    ("Ripples", "How far every pitch moves the picture: grey is not at all"),
    ("Bending", "How far each place is seen from where it lies: black is not at all, white is far"),
    ("Inks", "How much is drawn: the bass's colour red, the voice's green, lines and shapes blue"),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plays {
    /// What the computer plays.
    Live,
    /// The last seconds of that.
    Again,
    /// One of `MADE`.
    Made(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Hit {
    Kick,
    Snare,
    Hat,
    Note,
    Drop,
    /// Another part of the song: the other colours.
    Part,
}

pub(crate) const HITS: [(Hit, &str, &str); 6] = [
    (Hit::Kick, "Kick", "A hard kick"),
    (Hit::Snare, "Snare", "A hard snare"),
    (Hit::Hat, "Hat", "A hi-hat"),
    (Hit::Note, "Note", "A note, each time another"),
    (Hit::Drop, "Drop", "The bass comes back after a break"),
    (Hit::Part, "Colours", "Another part of the song begins: turns to its other colours"),
];

/// What the panel wants.
#[derive(Clone, Copy)]
struct Wanted {
    plays: Plays,
    pace: f32,
    stopped: bool,
    repeat: bool,
    view: usize,
    held: [Option<f32>; tune::LEVELS.len()],
}

const PLAIN: Wanted = Wanted { plays: Plays::Live, pace: 1.0, stopped: false, repeat: false, view: 0, held: [None; tune::LEVELS.len()] };

/// What it wants done once.
#[derive(Default)]
struct Asked {
    hits: Vec<Hit>,
    skip: f32,
    step: bool,
    anew: bool,
}

/// How it goes, for the panel.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Going {
    /// The song is being worked out.
    pub(crate) coming: bool,
    /// Where in it, and how long it is (s; 0 = no end is known).
    pub(crate) at: f32,
    pub(crate) long: f32,
    /// How much of what was heard could be had again (s).
    pub(crate) kept: f32,
}

/// A moment of the graph.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Moment {
    pub(crate) at: f32,
    pub(crate) volume: f32,
    pub(crate) energy: f32,
    /// A bit for each of `HITS`.
    pub(crate) hits: u8,
}

thread_local! {
    static WANTED: Cell<Wanted> = const { Cell::new(PLAIN) };
    static ASKED: RefCell<Asked> = RefCell::new(Asked::default());
    static GOING: Cell<Going> = const { Cell::new(Going { coming: false, at: 0.0, long: 0.0, kept: 0.0 }) };
    static LATE: RefCell<VecDeque<Moment>> = const { RefCell::new(VecDeque::new()) };
}

fn want(change: impl FnOnce(&mut Wanted)) {
    let mut now = WANTED.get();
    change(&mut now);
    WANTED.set(now);
}

pub(crate) fn play(plays: Plays) {
    want(|w| w.plays = plays);
}

pub(crate) fn plays() -> Plays {
    WANTED.get().plays
}

/// How fast time goes, 1 = as it is.
pub(crate) fn pace(pace: f32) {
    want(|w| w.pace = pace);
}

pub(crate) fn stop_time(stopped: bool) {
    want(|w| w.stopped = stopped);
}

pub(crate) fn step() {
    ASKED.with_borrow_mut(|a| a.step = true);
}

/// Run on by so long at once (not for what is live).
pub(crate) fn skip(seconds: f32) {
    ASKED.with_borrow_mut(|a| a.skip += seconds);
}

/// The song from its beginning, as if nothing had played before.
pub(crate) fn begin_anew() {
    ASKED.with_borrow_mut(|a| a.anew = true);
}

pub(crate) fn hit(hit: Hit) {
    ASKED.with_borrow_mut(|a| a.hits.push(hit));
}

/// The last hit made by hand again with every beat.
pub(crate) fn repeat(on: bool) {
    want(|w| w.repeat = on);
}

/// Hold one of `tune::LEVELS` there, whatever plays; None = as it is heard.
pub(crate) fn hold(level: usize, at: Option<f32>) {
    want(|w| w.held[level] = at);
}

pub(crate) fn held(level: usize) -> Option<f32> {
    WANTED.with(|w| w.get().held[level])
}

/// Which of `VIEWS` is shown.
pub(crate) fn look(view: usize) {
    want(|w| w.view = view);
}

pub(super) fn view() -> f32 {
    WANTED.get().view as f32
}

pub(crate) fn going() -> Going {
    GOING.get()
}

/// What was heard lately, oldest first.
pub(crate) fn lately<T>(with: impl FnOnce(&VecDeque<Moment>) -> T) -> T {
    LATE.with_borrow(with)
}

/// Everything as it is without a bench.
pub(crate) fn leave() {
    WANTED.set(PLAIN);
    ASKED.set(Asked::default());
    LATE.with_borrow_mut(VecDeque::clear);
}

/// (Their places in `tune::LEVELS`; a test compares.)
pub(super) const ENERGY: usize = 1;
pub(super) const CALM: usize = 2;
pub(super) const STORM: usize = 3;

/// The levels that are in the sound itself, held. (Energy, calm and storm come of it: `temper`.)
fn hold_all(s: &mut Sound) {
    for (i, v) in WANTED.get().held.iter().enumerate().filter_map(|(i, v)| v.map(|v| (i, v))) {
        match i {
            0 => (s.volume, s.level) = (v, v),
            4 => s.punch = v,
            5 => s.harsh = v,
            6 => s.bright = v,
            7 => s.clear = v,
            8 => s.steady = v,
            9 => s.tension = v,
            10..14 => set_bands(s, 4 * (i - 10)..4 * (i - 9), v),
            14 => s.wide = v,
            _ => {}
        }
    }
}

pub(super) struct Stage {
    /// What plays, and its take if it is one.
    plays: Plays,
    take: Option<Take>,
    coming: Option<Receiver<Take>>,
    /// Where in it (s).
    at: f64,
    /// What the source has counted, and what was told of it: another source, or a hit by hand, only ever adds to that.
    source: Counts,
    told: Counts,
    now: Sound,
    /// The last seconds of what was live, each with its time.
    kept: VecDeque<(f32, Sound)>,
    clock: f32,
    /// Hits by hand and how old they are (s), the last one, since then; which note comes next.
    struck: Vec<(Hit, f32)>,
    last: Hit,
    since: f32,
    notes: usize,
}

impl Stage {
    pub(super) fn new() -> Stage {
        Stage { plays: Plays::Live, take: None, coming: None, at: 0.0, source: Counts::default(), told: Counts::default(), now: Sound::default(), kept: VecDeque::new(), clock: 0.0, struck: Vec::new(), last: Hit::Kick, since: 0.0, notes: 0 }
    }

    /// Is something made up playing? (Then what the player says of its song means nothing.)
    pub(super) fn made(&self) -> bool {
        matches!(self.plays, Plays::Made(_))
    }

    /// Does time go as it always does?
    pub(super) fn plain(&self) -> bool {
        let w = WANTED.get();
        w.pace == 1.0 && !w.stopped
    }

    /// One frame: how far time goes in it (s), and what is heard. `live`: what the computer plays.
    pub(super) fn frame(&mut self, dt: f32, live: &Sound, pulse: &mut Pulse) -> (f32, Sound) {
        let wanted = WANTED.get();
        let asked = ASKED.take();
        self.choose(wanted.plays, live, pulse);
        if asked.anew && self.take.is_some() {
            self.begin(pulse);
        }
        self.skip(asked.skip, pulse);
        let dt = match (wanted.stopped, asked.step) {
            (true, false) => 0.0,
            (true, true) => STEP,
            (false, _) => dt * wanted.pace,
        };
        for hit in asked.hits {
            self.strike(hit, pulse);
        }
        self.since += dt;
        if wanted.repeat && self.since >= pulse.period() {
            self.strike(self.last, pulse);
        }
        let sound = self.next(dt, live, wanted.stopped && !asked.step);
        if tune::watched() {
            self.note(dt, live, &sound, pulse);
        } else if !self.kept.is_empty() {
            self.kept = VecDeque::new();
        }
        GOING.set(Going { coming: self.coming.is_some(), at: self.take.as_ref().map_or(0.0, |t| (self.at % t.long() as f64) as f32), long: self.take.as_ref().map_or(0.0, Take::long), kept: self.kept.iter().next().map_or(0.0, |(t, _)| self.clock - t) });
        (dt, sound)
    }

    fn choose(&mut self, plays: Plays, live: &Sound, pulse: &mut Pulse) {
        if plays != self.plays {
            self.plays = plays;
            self.coming = None;
            match plays {
                Plays::Live => {
                    self.take = None;
                    self.source = Counts::of(live);
                }
                Plays::Made(which) => {
                    let (done, coming) = channel();
                    let which = which.min(MADE.len() - 1);
                    if std::thread::Builder::new().name("inku-made".into()).spawn(move || done.send(Take::made(which))).is_ok() {
                        self.coming = Some(coming);
                    }
                }
                Plays::Again => {
                    if let Some(take) = Take::new(self.kept.iter().copied().collect(), None) {
                        self.show(take, pulse);
                    }
                }
            }
        }
        match self.coming.as_ref().map(Receiver::try_recv) {
            Some(Ok(take)) => {
                self.coming = None;
                self.show(take, pulse);
            }
            Some(Err(TryRecvError::Disconnected)) => self.coming = None,
            _ => {}
        }
    }

    fn show(&mut self, take: Take, pulse: &mut Pulse) {
        self.take = Some(take);
        self.begin(pulse);
        self.skip(RUN_IN, pulse);
    }

    fn begin(&mut self, pulse: &mut Pulse) {
        *pulse = pulse.anew();
        (self.at, self.source, self.told) = (0.0, Counts::default(), Counts::default());
        self.struck.clear();
    }

    fn skip(&mut self, seconds: f32, pulse: &mut Pulse) {
        if self.take.is_none() {
            return;
        }
        for _ in 0..(seconds / STRIDE).round() as usize {
            let sound = self.next(STRIDE, &Sound::default(), false);
            pulse.advance(STRIDE, &sound, false);
        }
    }

    /// What is heard `dt` on. `still`: time stands still, and so does what is heard.
    fn next(&mut self, dt: f32, live: &Sound, still: bool) -> Sound {
        self.at += dt as f64;
        self.struck.iter_mut().for_each(|(_, age)| *age += dt);
        self.struck.retain(|(_, age)| *age < RINGS);
        if !still || self.take.is_some() {
            self.now = self.take.as_ref().map_or(*live, |t| t.at(self.at));
        }
        let counts = Counts::of(if self.take.is_some() || still { &self.now } else { live });
        self.told = self.told.plus(counts.since(self.source));
        self.source = counts;
        let mut sound = self.now;
        self.told.put(&mut sound);
        for &(hit, age) in &self.struck {
            self.ring(&mut sound, hit, age);
        }
        hold_all(&mut sound);
        sound
    }

    fn strike(&mut self, hit: Hit, pulse: &mut Pulse) {
        let one = |i: &[usize]| Counts(std::array::from_fn(|j| i.contains(&j) as u32)); // (their order: `Counts`)
        self.told = self.told.plus(match hit {
            Hit::Kick => one(&[0]),
            Hit::Snare => one(&[1]),
            Hit::Hat => one(&[2]),
            Hit::Note => one(&[3]),
            Hit::Drop => one(&[0, 5]),
            Hit::Part => Counts::default(),
        });
        if hit == Hit::Part {
            pulse.turn();
        }
        self.notes += (hit == Hit::Note) as usize;
        self.struck.push((hit, 0.0));
        (self.last, self.since) = (hit, 0.0);
    }

    /// What a hit by hand sounds like, so long after.
    fn ring(&self, s: &mut Sound, hit: Hit, age: f32) {
        let loud = (-age / 0.12).exp();
        let note = [0.35, 0.5, 0.65, 0.5, 0.8, 0.42, 0.72][self.notes % 7];
        let at = (note * 15.0) as usize;
        let bands = match hit {
            Hit::Kick => 0..3,
            Hit::Snare => 7..12,
            Hit::Hat => 13..16,
            Hit::Note => at..at + 1,
            Hit::Drop => 0..12,
            Hit::Part => return,
        };
        for b in bands {
            s.bands[b] = s.bands[b].max(loud);
            s.fine[b] = s.fine[b].map(|v| v.max(loud));
        }
        // (In silence too it is a sound of its own.)
        (s.volume, s.level) = (s.volume.max(0.75), s.level.max(0.8));
        match hit {
            Hit::Kick | Hit::Drop => (s.beat_force, s.punch, s.spike) = (1.0, s.punch.max(0.8), s.spike.max(loud)),
            Hit::Snare => (s.snap_force, s.punch) = (1.0, s.punch.max(0.8)),
            Hit::Note => (s.note, s.pitch, s.clear) = (note, note, s.clear.max(loud)),
            _ => {}
        }
        if s.wave.as_flattened().as_flattened().iter().all(|v| v.abs() < 0.01) {
            let wave = |i: usize| (i as f32 * if hit == Hit::Snare { 0.31 } else { 0.074 }).sin() * loud;
            s.wave = std::array::from_fn(|_| std::array::from_fn(|a| std::array::from_fn(|b| wave(a * 32 + b))));
        }
    }

    /// Keep what was heard, for `Again` and for the graph.
    fn note(&mut self, dt: f32, live: &Sound, sound: &Sound, pulse: &Pulse) {
        let before = self.clock;
        self.clock += dt;
        if self.plays == Plays::Live && dt > 0.0 && live.volume > 0.0 && self.kept.back().is_none_or(|(_, s)| s.looks != live.looks) {
            self.kept.push_back((self.clock, *live));
        }
        if self.plays == Plays::Live {
            while self.kept.front().is_some_and(|(t, _)| *t < self.clock - AGAIN) {
                self.kept.pop_front();
            }
        }
        LATE.with_borrow_mut(|late| {
            let was = NOTED.replace(self.told);
            // (What was counted before the graph began is no hit of now.)
            let more = self.told.since(if late.is_empty() { self.told } else { was }).0;
            let struck = |h: Hit| self.struck.iter().any(|&(s, age)| s == h && age <= dt);
            let by = [more[0], more[1], more[2], more[3], more[5], more[4]];
            let hits = by.iter().enumerate().fold(0, |all, (i, &n)| all | (((n > 0 || i == Hit::Part as usize && struck(Hit::Part)) as u8) << i));
            if late.back().is_some_and(|m| m.at > self.clock) {
                late.clear();
            }
            if self.clock > before || hits != 0 {
                late.push_back(Moment { at: self.clock, volume: sound.volume * sound.level, energy: pulse.energetic(), hits });
            }
            while late.front().is_some_and(|m| m.at < self.clock - LATELY) {
                late.pop_front();
            }
        });
    }
}

thread_local! {
    /// What had been counted when the graph last looked.
    static NOTED: Cell<Counts> = const { Cell::new(Counts([0; 8])) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn live(i: u32) -> Sound {
        Sound { volume: 0.5, level: 0.5, beats: i / 50, looks: i, ..Sound::default() }
    }

    #[test]
    fn without_a_bench_the_sound_goes_through_as_it_is() {
        let (mut stage, mut pulse) = (Stage::new(), Pulse::default());
        for i in 0..300 {
            assert_eq!(stage.frame(0.01, &live(i), &mut pulse), (0.01, live(i)));
        }
        assert!(stage.plain() && !stage.made() && stage.kept.is_empty());
    }

    #[test]
    fn hits_and_levels_by_hand_count_in_silence_and_are_gone_after() {
        let (mut stage, mut pulse) = (Stage::new(), Pulse::default());
        stage.frame(0.01, &live(120), &mut pulse);
        hit(Hit::Kick);
        let (_, s) = stage.frame(0.01, &Sound::default(), &mut pulse);
        assert!(s.beats == 3 && s.beat_force == 1.0 && s.bands[0] > 0.8 && s.volume > 0.5, "{} {}", s.beats, s.bands[0]);
        // (The listening began anew: what was counted stays.)
        let mut after = Sound::default();
        (0..100).for_each(|_| after = stage.frame(0.01, &Sound::default(), &mut pulse).1);
        assert!(after.beats == 3 && after.volume == 0.0);
        hold(12, Some(0.7));
        hold(0, Some(0.4));
        let s = stage.frame(0.01, &Sound::default(), &mut pulse).1;
        assert!(s.bands[8..12].iter().all(|&b| b == 0.7) && s.bands[7] == 0.0 && s.volume == 0.4);
        leave();
        assert_eq!(stage.frame(0.01, &Sound::default(), &mut pulse).1.volume, 0.0);
    }

    #[test]
    fn time_stands_still_and_goes_a_step() {
        let (mut stage, mut pulse) = (Stage::new(), Pulse::default());
        stage.frame(0.01, &live(120), &mut pulse);
        stop_time(true);
        let still = stage.frame(0.01, &live(400), &mut pulse);
        assert_eq!((still.0, still.1.beats, still.1.looks), (0.0, 2, 120));
        step();
        let (dt, s) = stage.frame(0.01, &live(400), &mut pulse);
        assert!(dt == STEP && s.beats == 8);
        stop_time(false);
        pace(0.25);
        assert!((stage.frame(0.01, &live(401), &mut pulse).0 - 0.0025).abs() < 1e-6);
        leave();
    }

    #[test]
    fn what_was_heard_can_be_had_again_and_always_looks_the_same() {
        let (mut stage, mut pulse) = (Stage::new(), Pulse::default());
        tune::watch(true);
        (0..400).for_each(|i| _ = stage.frame(0.01, &live(i), &mut pulse));
        assert!(going().kept > 3.5 && lately(|l| l.iter().filter(|m| m.hits & 1 == 1).count()) == 7);
        play(Plays::Again);
        let first = stage.frame(0.01, &Sound::default(), &mut pulse).1;
        let seen = pulse.told(&first).effects.iter().map(|p| (p.shown, p.suits)).collect::<Vec<_>>();
        assert!(first.volume == 0.5 && going().long > 3.5);
        begin_anew();
        skip(RUN_IN);
        let again = stage.frame(0.01, &Sound::default(), &mut pulse).1;
        assert_eq!((again, pulse.told(&again).effects.iter().map(|p| (p.shown, p.suits)).collect::<Vec<_>>()), (first, seen));
        play(Plays::Live);
        assert_eq!(stage.frame(0.01, &live(7), &mut pulse).1.volume, 0.5);
        tune::watch(false);
        leave();
    }

    #[test]
    fn the_levels_are_where_they_are_said_to_be() {
        let names = [(0, "volume"), (ENERGY, "energy"), (CALM, "calm"), (STORM, "storm"), (4, "punch"), (9, "tension"), (10, "bass"), (13, "treble"), (14, "wide")];
        assert!(names.iter().all(|&(i, name)| tune::LEVELS[i].0 == name));
        assert!(HITS.iter().enumerate().all(|(i, h)| h.0 as usize == i));
    }
}
