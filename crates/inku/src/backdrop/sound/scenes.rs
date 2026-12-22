//! The scenes: the shapes the sheet of glass takes (drawn by scenes.wgsl), and the director that
//! picks the ones that suit the music. One leads and holds for a passage: it goes on until the
//! song itself turns, then melts into the next over some seconds, and a part of the song that
//! comes back brings its own back. As the music gets fuller a second one joins it, if the two go
//! together. Nothing here answers to a single hit.
//!
//! Another scene = its name in `Scene`, the music it suits (`suits`), what it goes with
//! (`TOGETHER`) and its drawing.

use inku_audio::Sound;

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(usize)]
pub(super) enum Scene {
    /// Ribbons of silk running in from a side and round the canvas: tunes, quiet music.
    Stream,
    /// Reeded glass, each rod a pitch range: grooves.
    Reeds,
    /// Curtains of light, a fold for each note: chords held long.
    Aurora,
    /// Liquid drops, each a part of the sound: deep, sparse music.
    Drops,
    /// Rings of glass opening from the canvas, each a moment of the music: the fullest passages.
    Bloom,
}

use Scene::*;

pub(super) const SCENES: usize = 5;
const ALL: [Scene; SCENES] = [Stream, Reeds, Aurora, Drops, Bloom];
/// Those that can be there at once: one of them soft and wide, or keeping to its own places.
const TOGETHER: [(Scene, Scene); 6] =
    [(Stream, Drops), (Stream, Aurora), (Reeds, Drops), (Reeds, Aurora), (Aurora, Drops), (Bloom, Aurora)];
/// It listens this long before it first chooses; a scene holds at least `LEAST`, even if the song
/// changes sooner; without a change of the song only after `LONG`, if another suits far better (s).
const FIRST: f32 = 2.5;
const LEAST: f32 = 16.0;
const LONG: f32 = 48.0;
/// How long one takes to melt into the next (s), and at a drop, when the music itself turns at once.
const MELT: f32 = 5.0;
const MELT_AT_DROP: f32 = 1.2;
/// Parts of a song whose scene is remembered.
const PARTS: usize = 8;
/// How much there is of the second one at most.
const BESIDE: f32 = 0.45;

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

#[derive(Clone)]
pub(super) struct Scenes {
    /// How far each has come in, 0..1, evenly in time; how much it is then shown as.
    way: [f32; SCENES],
    shown: [f32; SCENES],
    on: Scene,
    since: f32,
    beside: Option<Scene>,
    beside_since: f32,
    /// For how long another one has suited far better (s).
    better: f32,
    melt: f32,
    changes: u32,
    drops: u32,
    /// For how long the song has turned and the scene has yet to follow (s).
    due: Option<f32>,
    of_part: [Option<(u32, Scene)>; PARTS],
    /// The music's character over some seconds.
    loud: f32,
    full: f32,
    deep: f32,
    clear: f32,
    beating: f32,
    wide: f32,
    busy: f32,
    rough: f32,
    beats: u32,
    /// How energetic the song is (`Song::fire`).
    fire: f32,
    /// Since it began to play, and for how long it has been silent (s).
    playing: f32,
    silent: f32,
    /// Tests look at one scene at a time.
    #[cfg(test)]
    held: Option<Scene>,
}

impl Scenes {
    pub(super) fn new() -> Scenes {
        Scenes {
            way: [0.0; SCENES],
            shown: [0.0; SCENES],
            on: Stream,
            since: 0.0,
            beside: None,
            beside_since: 0.0,
            better: 0.0,
            melt: MELT,
            changes: 0,
            drops: 0,
            due: None,
            of_part: [None; PARTS],
            loud: 0.0,
            full: 0.0,
            deep: 0.0,
            clear: 0.0,
            beating: 0.0,
            wide: 0.0,
            busy: 0.0,
            rough: 0.0,
            beats: 0,
            fire: 0.0,
            playing: 0.0,
            silent: 0.0,
            #[cfg(test)]
            held: None,
        }
    }

    /// How well a scene suits the music of the last seconds, about 0..1.
    fn suits(&self, scene: Scene) -> f32 {
        let still = 1.0 - self.beating;
        match scene {
            Stream => 0.3 + still * (0.45 * self.clear + 0.2 * (1.0 - self.loud)) * (1.0 - 0.7 * self.deep),
            Reeds => self.beating * (0.45 + 0.27 * self.loud) + 0.08 * self.busy,
            Aurora => still * (0.42 + 0.7 * self.wide - 0.5 * self.clear),
            Drops => (0.35 + 0.5 * still) * self.deep + 0.1 * still,
            // (Loud and full is not enough: a chill song mastered loud is no climax.)
            Bloom => self.beating * self.loud * self.full * (0.68 + 1.2 * self.wide) * (0.35 + 0.65 * super::smoothstep(0.25, 0.55, self.fire)),
        }
    }

    fn listen(&mut self, dt: f32, sound: &Sound) {
        // (Quickly at first, or it would choose by what was before.)
        let tau = (0.5 * self.playing).clamp(0.8, 2.0);
        ease(&mut self.loud, sound.volume, dt, 0.8);
        // (How much of the whole range sounds at once.)
        let full = sound.bands.iter().filter(|&&b| b > 0.15).count() as f32 / sound.bands.len() as f32;
        ease(&mut self.full, (1.5 * full).min(1.0), dt, tau);
        let low = sound.bands[0].max(sound.bands[1]).max(sound.bands[2]);
        ease(&mut self.deep, if sound.bass_held > 0.25 { 1.0 } else { 0.35 * low }, dt, tau);
        ease(&mut self.clear, (1.6 * sound.clear).min(1.0), dt, tau);
        ease(&mut self.wide, sound.wide, dt, tau);
        ease(&mut self.busy, super::smoothstep(4.0, 11.0, sound.rush), dt, tau);
        ease(&mut self.rough, sound.rough, dt, tau);
        // (Two beats a second are as much of a beat as there can be; fewer than one are none.)
        if dt > 0.0 {
            let struck = sound.beats.wrapping_sub(self.beats).min(4) as f32 / dt;
            ease(&mut self.beating, struck, dt, tau.max(1.5));
        }
        self.beats = sound.beats;
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, fire: f32) {
        self.fire = fire;
        let playing = sound.volume > 0.02;
        (self.playing, self.silent) = if playing { (self.playing + dt, 0.0) } else { (self.playing, self.silent + dt) };
        if self.silent > 1.5 {
            self.playing = 0.0; // (another song, or the same anew)
        }
        // (Kept as beats a second while listening, 0..1 for the rest.)
        self.listen(dt, sound);
        let beats = if sound.drops != self.drops && fire > 0.3 { 2.0 } else { self.beating };
        self.beating = super::smoothstep(0.7, 1.9, beats);
        self.direct(dt, sound, playing);
        self.beating = beats;
    }

    fn direct(&mut self, dt: f32, sound: &Sound, playing: bool) {
        self.since += dt;
        self.beside_since += dt;
        // (First it listens to what the new part is like.)
        self.due = self.due.map(|t| t + dt).or((sound.changes != self.changes).then_some(0.0));
        self.changes = sound.changes;
        // (In a chill song the bass coming back is no climax: nothing turns at once.)
        let dropped = sound.drops != self.drops && self.fire > 0.3;
        self.drops = sound.drops;
        if dropped {
            // (It is known what comes now: the beat, loud and full.)
            (self.beating, self.loud, self.full) = (1.0, 1.0, self.full.max(0.8));
        }
        let slot = sound.part as usize % PARTS;
        let known = self.of_part[slot].filter(|(part, _)| *part == sound.part && sound.known).map(|(_, scene)| scene);
        // (By the music and nothing else: the same music gets the same scene.)
        let score = |scene: Scene| self.suits(scene);
        let best = ALL.into_iter().max_by(|&a, &b| score(a).total_cmp(&score(b))).expect("some");
        let gain = score(best) - score(self.on);
        let better = if gain > 0.2 { self.better + dt } else { 0.0 };
        let first = self.playing > FIRST && self.playing - dt <= FIRST;
        let turn = self.due.is_some_and(|t| t > 1.5 * FIRST) && self.since > LEAST;
        let next = match known {
            _ if first => best,
            Some(scene) if turn => scene,
            _ if turn && gain > 0.12 => best,
            // (The bass is back with all its might: never the scene it waited in.)
            _ if dropped && self.since > 0.5 * LEAST => {
                ALL.into_iter().filter(|&s| s != self.on).max_by(|&a, &b| (score(a) + 0.1 * (a == Bloom) as u8 as f32).total_cmp(&(score(b) + 0.1 * (b == Bloom) as u8 as f32))).expect("some")
            }
            _ if self.since > LONG && better > 6.0 => best,
            _ => self.on,
        };
        self.better = better;
        // (A new part may take a while to show what it is.)
        if turn && self.due.is_some_and(|t| t > 4.0 * FIRST) {
            self.due = None;
        }
        if playing && next != self.on {
            self.melt = if dropped { MELT_AT_DROP } else if first { 0.5 * MELT } else { MELT };
            (self.on, self.since, self.better, self.due) = (next, 0.0, 0.0, None);
        }
        // (While it has yet to follow, this is still the last part's.)
        if playing && self.since > LEAST && self.due.is_none() {
            self.of_part[slot] = Some((sound.part, self.on));
        }
        #[cfg(test)]
        if let Some(held) = self.held {
            self.on = held;
        }
        self.second(sound);
        for scene in ALL {
            let goal = match scene {
                _ if !playing => 0.0,
                s if s == self.on => 1.0,
                s if Some(s) == self.beside => BESIDE,
                _ => 0.0,
            };
            let way = &mut self.way[scene as usize];
            let step = dt / if playing { self.melt } else { 2.0 };
            *way += (goal - *way).clamp(-step, step);
            // As much as it is loud: a whisper hints at it.
            self.shown[scene as usize] = super::smoothstep(0.0, 1.0, *way) * (0.45 + 0.55 * self.loud);
        }
    }

    /// The one beside it: as the music fills up the best that goes with it, until it thins out.
    fn second(&mut self, sound: &Sound) {
        let goes = |s: Scene| TOGETHER.iter().any(|&(a, b)| (a, b) == (self.on, s) || (b, a) == (self.on, s));
        let much = self.loud * sound.lift * (0.5 + 0.5 * self.full);
        let stays = self.beside.is_some_and(goes) && if self.beside_since < LEAST { true } else { much > 0.3 };
        if stays || self.since < 0.5 * MELT || self.beside.is_none() && much < 0.45 {
            return;
        }
        let best = ALL.into_iter().filter(|&s| goes(s)).max_by(|&a, &b| self.suits(a).total_cmp(&self.suits(b)));
        self.beside = best.filter(|_| much > 0.45);
        self.beside_since = 0.0;
    }

    pub(super) fn live(&self) -> bool {
        self.shown.iter().any(|&s| s > super::STILL)
    }

    /// The one that leads, by name.
    pub(super) fn leading(&self) -> String {
        if self.how_much(self.on) > 0.02 { format!("{:?}", self.on) } else { "-".into() }
    }

    #[cfg(test)]
    pub(super) fn shown(&self) -> String {
        ALL.iter().zip(&self.shown).filter(|(_, s)| **s > 0.02).map(|(v, s)| format!("{v:?} {s:.2}  ")).collect()
    }

    /// How well each suits now, and what that is judged by.
    #[cfg(test)]
    pub(super) fn scores(&self) -> String {
        format!("{:.2?} loud {:.2} full {:.2} deep {:.2} clear {:.2} beats {:.2} wide {:.2} busy {:.2} rough {:.2}", ALL.map(|s| self.suits(s)), self.loud, self.full, self.deep, self.clear, self.beating, self.wide, self.busy, self.rough)
    }

    #[cfg(test)]
    pub(super) fn hold(&mut self, i: usize) {
        self.held = Some(ALL[i]);
    }

    pub(super) fn how_much(&self, scene: Scene) -> f32 {
        self.shown[scene as usize]
    }

    pub(super) fn shown_at(&self, i: usize) -> f32 {
        self.shown[i]
    }

    /// For the shader: how much of each; then `hard`.
    pub(super) fn drawn(&self, hard: f32) -> [[f32; 4]; 2] {
        let s = &self.shown;
        [[s[0], s[1], s[2], s[3]], [s[4], 0.0, hard, 0.0]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plays `sound` for so long, `beats` a second. How often the leading scene changed.
    fn play(s: &mut Scenes, seconds: f32, beats: f32, sound: &Sound) -> u32 {
        let (from, mut on, mut turns) = (s.beats, s.on, 0);
        for i in 0..(seconds * 100.0) as u32 {
            s.advance(0.01, &Sound { beats: from + (i as f32 * 0.01 * beats) as u32, ..*sound }, 0.7);
            turns += (s.on != on) as u32;
            on = s.on;
        }
        turns
    }

    fn tune() -> Sound {
        Sound { volume: 0.4, level: 0.7, clear: 0.5, lift: 0.5, ..Sound::default() }
    }

    fn full() -> Sound {
        Sound { volume: 1.0, level: 1.0, lift: 1.0, wide: 0.3, clear: 0.2, part: 1, changes: 1, bands: [0.7; 16], ..Sound::default() }
    }

    #[test]
    fn a_tune_is_a_stream_and_the_fullest_part_a_bloom_with_another_beside() {
        let mut s = Scenes::new();
        play(&mut s, 20.0, 0.0, &tune());
        assert!(s.how_much(Stream) > 0.6 && s.how_much(Bloom) < 0.01);
        play(&mut s, 20.0, 2.0, &full());
        assert!(s.how_much(Bloom) > 0.8 && s.how_much(Stream) < 0.05 && s.shown.iter().filter(|&&s| s > 0.3).count() == 2, "{}", s.shown());
        play(&mut s, 12.0, 0.0, &Sound::default());
        assert!(!s.live());
    }

    #[test]
    fn a_scene_holds_and_a_part_gets_its_own_back() {
        let mut s = Scenes::new();
        play(&mut s, 20.0, 0.0, &tune());
        // However often the song seems to turn.
        let turns: u32 = (0..12).map(|i| play(&mut s, 3.0, 2.0, &Sound { changes: i, part: 1 + i % 2, ..full() })).sum();
        assert!(turns <= 2, "{turns} in 36 s");
        let mut s = Scenes::new();
        play(&mut s, 20.0, 0.0, &tune());
        assert_eq!(play(&mut s, 60.0, 2.0, &full()), 1);
        play(&mut s, 4.5, 0.0, &Sound { changes: 2, known: true, ..tune() });
        assert_eq!(s.on, Stream);
    }

    #[test]
    fn one_melts_into_the_next_without_a_jump() {
        let mut s = Scenes::new();
        play(&mut s, 20.0, 0.0, &tune());
        for i in 0..2000 {
            let before = s.shown;
            s.advance(0.01, &Sound { beats: i / 50, ..full() }, 0.7);
            let most = before.iter().zip(&s.shown).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(most < 0.012, "{most}");
        }
    }
}
