//! The song's temper: what tells a chill song from an angry one, however loud either was mastered.
//! `fire` is its energy, from a drone to a storm, which nearly everything goes by; `calm` slows it all
//! down; `wild` is for the most extreme effects alone (`living`): it only fills up while a song has
//! gone crazy for a good while, and is soon gone once it is calm again.

use super::smoothstep as ramp;
use super::super::{stage, tune::K};
use inku_audio::Sound;


#[derive(Clone, Debug)]
pub(super) struct Temper {
    fire: f32,
    /// How angry it is, 0..1, over some seconds, and for how long it has raged (s, a short break is forgiven).
    anger: f32,
    raging: f32,
    wild: f32,
    drops: u32,
}

/// How energetic the sound is now, how angry, and how much edge it has (hard hits, harsh sound), 0..1 each. Loudness by itself is neither, and nor
/// are many small hits: hits have to be hard, or the sound harsh.
fn judge(sound: &Sound) -> (f32, f32, f32) {
    let hard = ramp(0.2, 0.75, sound.punch);
    let harsh = sound.harsh.max(ramp(0.10, 0.32, sound.rough)).max(0.5 * (sound.harsh + ramp(0.05, 0.3, sound.rough)));
    let busy = ramp(3.0, 13.0, sound.rush);
    let edge = ramp(0.55, 0.85, sound.punch).max(ramp(0.05, 0.35, harsh));
    let goal = K::JudgeHard.get() * hard + K::JudgeBusy.get() * busy * (0.25 + 0.75 * hard) + K::JudgeHarsh.get() * harsh + 0.15 * ramp(0.6, 0.95, sound.frenzy);
    let fire = goal.min(1.0) * (0.40 + 0.60 * edge) * (0.45 + 0.55 * sound.volume);
    let anger = (1.1 * harsh + 0.25 * ramp(7.0, 14.0, sound.rush) + 0.25 * ramp(0.25, 0.5, sound.rub)).min(1.0) * ramp(0.15, 0.45, harsh) * sound.volume;
    (fire, anger, edge)
}

impl Temper {
    pub(super) fn new() -> Temper {
        Temper { fire: 0.2, anger: 0.0, raging: 0.0, wild: 0.0, drops: 0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound) {
        let ease = |now: &mut f32, goal: f32, tau: f32| *now += (goal - *now) * (1.0 - (-dt / tau).exp());
        let (fire, anger, edge) = judge(sound);
        // (Up within a few seconds, at a drop at once; down slowly: a break is still that song.)
        // (As high as it has an edge: in a chill song the bass coming back changes nothing.)
        if sound.drops != self.drops {
            self.fire = self.fire.max(0.75 * edge);
        }
        self.drops = sound.drops;
        let tau = if fire > self.fire { K::JudgeRise } else { K::JudgeFall }.get();
        ease(&mut self.fire, fire, tau);
        ease(&mut self.anger, anger, 2.0);
        let storm = 0.5 * self.fire + 0.5 * self.anger;
        let (patience, whole) = (K::StormPatience.get(), K::StormPatience.get() + K::StormFills.get());
        self.raging = if storm > K::StormNeeds.get() { self.raging + dt } else { (self.raging - 3.0 * dt).max(0.0) }.min(whole);
        let goal = ramp(patience, whole, self.raging) * ramp(0.35, 0.65, storm);
        let tau = if goal > self.wild { 2.0 } else { K::StormRests.get() / 2.0 };
        ease(&mut self.wild, goal, tau);
        if self.wild < 0.002 {
            self.wild = 0.0;
        }
    }

    pub(super) fn fire(&self) -> f32 {
        stage::held(stage::ENERGY).unwrap_or((self.fire * K::Fire.get()).min(1.0))
    }

    pub(super) fn wild(&self) -> f32 {
        (stage::held(stage::STORM).unwrap_or(self.wild) * K::Storm.get()).min(1.0)
    }

    /// How chill it is, 0..1.
    pub(super) fn calm(&self) -> f32 {
        stage::held(stage::CALM).unwrap_or(1.0 - ramp(K::CalmBelow.get(), K::CalmUpto.get().max(K::CalmBelow.get() + 0.01), self.fire()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inku_audio::testing::{EVERY, KINDS, Kind, heard, song};

    fn after(kind: Kind, seconds: f32) -> (Temper, Sound) {
        let mut temper = Temper::new();
        let all = heard(song(kind, seconds));
        all.iter().for_each(|s| temper.advance(EVERY as f32, s));
        (temper, *all.last().unwrap())
    }

    /// Every one of them as loud as the others. Run with `--nocapture` for the numbers.
    #[test]
    fn loud_is_not_angry() {
        for kind in KINDS {
            let (t, s) = after(kind, 40.0);
            println!("{kind:?}: fire {:.2} anger {:.2} wild {:.2} calm {:.2} (harsh {:.2})", t.fire, t.anger, t.wild, t.calm(), s.harsh);
            match kind {
                Kind::Ambient | Kind::Piano | Kind::Lofi | Kind::Ballad => assert!(t.fire < 0.3 && t.wild == 0.0 && t.calm() > 0.6, "{kind:?} {t:?}"),
                Kind::Pop | Kind::House => assert!((0.35..0.9).contains(&t.fire) && t.wild == 0.0, "{kind:?} {t:?}"),
                Kind::Metal | Kind::Hardstyle => assert!(t.fire > 0.55 && t.wild > 0.6, "{kind:?} {t:?}"),
            }
        }
    }

    #[test]
    fn a_drop_in_a_chill_song_stays_chill() {
        let after = |punch: f32, harsh: f32| {
            let mut t = Temper::new();
            let playing = Sound { volume: 0.95, punch, harsh, rush: 8.7, frenzy: 0.64, ..Sound::default() };
            (0..1000).for_each(|_| t.advance(0.01, &playing));
            t.advance(0.01, &Sound { drops: 1, ..playing });
            t.fire
        };
        assert!(after(0.56, 0.0) < 0.35 && after(0.9, 0.2) > 0.7, "{} {}", after(0.56, 0.0), after(0.9, 0.2));
    }

    #[test]
    fn wild_takes_long_to_come_and_goes_with_the_storm() {
        assert_eq!(after(Kind::Metal, 8.0).0.wild, 0.0);
        let (mut t, _) = after(Kind::Metal, 40.0);
        heard(song(Kind::Ambient, 16.0)).iter().for_each(|s| t.advance(EVERY as f32, s));
        assert!(t.wild < 0.05, "{t:?}");
    }
}
