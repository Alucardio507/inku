//! What comes over the finished picture now and then (sound/lens.wgsl): rays, light
//! that is left standing, the lens focused further out, a shock that runs through it all. One at a time, for a moment the music gives
//! (another part, a drop, a passage that opens up), the one that suits it best and seldom the same twice; then the picture rests.
//! The shock is over in two seconds and asks nobody.

use super::super::tune::K;
use super::{Heard, smoothstep};
use super::turns::Like;
use inku_audio::Sound;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(usize)]
pub(super) enum Over {
    /// Light thrown outwards by all that shines, past what stands in its way.
    Rays,
    /// The shutter stays open: light draws.
    Standing,
    /// The lens opens and looks further out, and back.
    Focus,
}

use Over::*;

const OVERS: usize = 3;
const ALL: [Over; OVERS] = [Rays, Standing, Focus];
/// How long the shock runs (s), and how long there is none after one.
const SHOCK: f32 = 2.4;
const CALMS: f32 = 9.0;

#[derive(Clone)]
pub(super) struct Overs {
    shown: [f32; OVERS],
    now: Option<Over>,
    last: Option<Over>,
    /// How long that has been there, or none (s), and how long it is to be.
    since: f32,
    long: f32,
    many: u32,
    /// Counted so far: parts, drops, beats.
    seen: [u32; 3],
    lift: f32,
    shock: f32,
    force: f32,
}

impl Overs {
    pub(super) fn new() -> Overs {
        Overs { shown: [0.0; OVERS], now: None, last: None, since: 0.0, long: 0.0, many: 0, seen: [0; 3], lift: 0.0, shock: 1e3, force: 0.0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, like: Like, kick: f32) {
        let playing = sound.volume > 0.02;
        let ease = |tau: f32| 1.0 - (-dt / tau).exp();
        (self.since, self.shock) = (self.since + dt, self.shock + dt);
        let counts = [sound.changes, sound.drops, sound.beats];
        let [part, drop, beat] = std::array::from_fn(|i| playing && counts[i] != self.seen[i]);
        self.seen = counts;
        let opens = sound.lift - self.lift > 0.15;
        self.lift += (sound.lift - self.lift) * ease(4.0);
        if drop || beat && self.shock > CALMS && kick > 0.55 && sound.beat_force > 0.9 {
            (self.shock, self.force) = (0.0, if drop { 1.0 } else { 0.55 * like.fire });
        }
        let rests = K::OverRests.get();
        match self.now {
            Some(_) if self.since > self.long || !playing => (self.last, self.now, self.since) = (self.now, None, 0.0),
            // (No such moment for long: any beat will do.)
            None if playing && (self.since > rests && (part || drop || opens) || self.since > 1.8 * rests && (beat || like.calm > 0.6)) => {
                self.many += 1;
                let dice = |which| super::echoes::dice(self.many, which);
                let score = |o: Over| if o.amount() == 0.0 || self.last == Some(o) { 0.0 } else { o.suits(sound, like) + 0.45 * dice(40 + o as u32) };
                self.now = ALL.into_iter().max_by(|&a, &b| score(a).total_cmp(&score(b))).filter(|&o| score(o) > 0.0);
                (self.since, self.long) = (0.0, 6.0 + 7.0 * dice(50) + 4.0 * like.calm);
            }
            _ => {}
        }
        for (i, shown) in self.shown.iter_mut().enumerate() {
            let there = self.now == Some(ALL[i]);
            *shown += (there as u8 as f32 - *shown) * ease(if !playing { 0.6 } else if there { 1.1 } else { 1.8 });
        }
    }

    pub(super) fn live(&self) -> bool {
        self.shock < SHOCK || self.shown.iter().any(|&s| s > super::STILL)
    }

    pub(super) fn draw(&self, heard: &mut Heard) {
        let of = |o: Over| smoothstep(0.0, 1.0, self.shown[o as usize]) * o.amount();
        let run = (self.shock / SHOCK).min(1.0);
        heard.over = [
            [of(Rays), 0.0, 0.0, of(Standing)],
            // (It slows down as it runs out, and swells up at first: it does not come out of nothing.)
            [of(Focus), 1.3 * (1.0 - (1.0 - run) * (1.0 - run)), self.force * (1.0 - run) * (1.0 - run) * smoothstep(0.0, 0.06, run) * K::OverShock.get(), 0.0],
        ];
    }

    /// Only this one, whatever plays.
    #[cfg(test)]
    pub(super) fn hold(&mut self, name: &str) {
        self.shown = ALL.map(|o| (name == format!("{o:?}")) as u8 as f32);
        (self.now, self.since) = (None, 0.0);
        if name == "Shock" {
            (self.shock, self.force) = (0.35, 1.0);
        }
    }
}

impl Over {
    fn amount(self) -> f32 {
        [K::OverRays, K::OverStanding, K::OverFocus][self as usize].get()
    }

    fn suits(self, sound: &Sound, Like { fire, calm, lasting, .. }: Like) -> f32 {
        match self {
            Rays => 0.3 + 0.5 * sound.lift * fire,
            Standing => 0.2 + 0.35 * lasting.max(sound.clear),
            Focus => 0.4 + 0.3 * calm,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_at_a_time_with_rests_between_and_not_the_same_again() {
        let (mut overs, mut all, mut none) = (Overs::new(), Vec::new(), 0);
        for i in 0..18_000u32 {
            let sound = Sound { volume: 0.5, level: 1.0, beats: i / 30, ..Sound::default() };
            let was = overs.now;
            overs.advance(1.0 / 60.0, &sound, Like { fire: 0.7, calm: 0.0, pulse: 1.0, wild: 0.0, lasting: 0.3 }, 0.0);
            none += overs.now.is_none() as u32;
            if overs.now != was { all.extend(overs.now) }
        }
        assert!(all.len() >= 5 && all.windows(2).all(|w| w[0] != w[1]) && none > 9_000, "{all:?} {none}");
        for _ in 0..600 {
            overs.advance(1.0 / 60.0, &Sound::default(), Like { fire: 0.0, calm: 1.0, pulse: 0.0, wild: 0.0, lasting: 0.0 }, 0.0);
        }
        assert!(!overs.live());
    }
}
