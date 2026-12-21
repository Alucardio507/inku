//! The background moving to what the computer plays (Settings > "React to sound"): each blob
//! follows one pitch range, the biggest the lowest, beats push the whole fluid, and music makes
//! time run faster. It moves shapes and colour, hardly the brightness: nothing flashes beside the
//! drawing. `Ear` listens (`inku_audio`), `Pulse` turns what it hears into motion; silence is
//! exactly the plain background. Removing this feature = deleting this file, its few call sites
//! in `backdrop`, `dock/sound.rs` and the `inku-audio` crate.

use super::{BLOBS, Uniforms};
use inku_audio::{BANDS, Listener, Sound, Source};

/// Listening goes on this long after the background was last drawn (switching windows back and
/// forth would otherwise start it anew each time).
const LINGER_US: i64 = 5_000_000;
/// Motion below this cannot be seen.
const STILL: f32 = 0.004;

/// Listens while the setting is on and the background is drawn.
pub(super) struct Ear {
    listener: Option<(Source, Listener)>,
    used_us: i64,
}

impl Ear {
    pub(super) fn new() -> Ear {
        Ear { listener: None, used_us: 0 }
    }

    /// What is heard now; starts, stops or changes the listening as the settings say.
    pub(super) fn hear(&mut self, now_us: i64) -> Sound {
        self.used_us = now_us;
        let Some(source) = wanted() else {
            self.listener = None;
            return Sound::default();
        };
        if self.listener.as_ref().is_none_or(|(s, _)| *s != source) {
            self.listener = None; // (the old one ends before the new one starts)
            let listener = Listener::start(&source);
            self.listener = Some((source, listener));
        }
        self.listener.as_ref().map_or(Sound::default(), |(_, l)| l.sound())
    }

    /// Stop listening once it is switched off (at once, even if nothing is being drawn), or once
    /// the background has not been drawn for a while.
    pub(super) fn rest(&mut self, now_us: i64) {
        if self.listener.is_some() && (now_us - self.used_us > LINGER_US || wanted().is_none()) {
            self.listener = None;
        }
    }

    pub(super) fn stop(&mut self) {
        self.listener = None;
    }
}

/// What to listen to, None = not at all. `INKU_SOUND=demo`: a made-up beat, whatever the settings.
fn wanted() -> Option<Source> {
    static DEMO: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("INKU_SOUND").is_ok_and(|v| v.trim() == "demo"));
    if *DEMO {
        return Some(Source::Demo);
    }
    crate::settings::react_to_sound().then(|| crate::settings::sound_source().map_or(Source::Auto, Source::Output))
}

/// The sound as motion: what is heard, eased so that nothing jumps.
#[derive(Clone, Default)]
pub(super) struct Pulse {
    bands: [f32; BANDS],
    /// The last beat's push: as it was struck, and as shown.
    struck: f32,
    kick: f32,
    beats: u32,
    /// How lively the music is, over about a second.
    energy: f32,
    balance: f32,
    /// How much calmer it all is while something is being drawn, 0..1.
    calm: f32,
    /// How far the music has moved the shader's time on.
    flow: f64,
}

impl Pulse {
    /// Move on by `dt` seconds. `drawing`: a stroke or another gesture is running.
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, drawing: bool) {
        let ease = |now: &mut f32, goal: f32, tau: f32| *now += (goal - *now) * (1.0 - (-dt / tau).exp());
        ease(&mut self.calm, drawing as u8 as f32, 0.4);
        for (shown, &heard) in self.bands.iter_mut().zip(&sound.bands) {
            let tau = if heard > *shown { 0.025 } else { 0.22 };
            ease(shown, heard, tau);
        }
        if sound.beats > self.beats {
            self.struck = 1.0;
        }
        self.beats = sound.beats;
        ease(&mut self.struck, 0.0, 0.18);
        let struck = self.struck;
        ease(&mut self.kick, struck, 0.03);
        ease(&mut self.energy, sound.bands.iter().sum::<f32>() / BANDS as f32, 0.6);
        ease(&mut self.balance, sound.balance, 0.3);
        self.flow += (dt * self.share() * (2.5 * self.energy + 4.0 * self.kick)) as f64;
    }

    /// Is anything moving to the sound? (Then the next frames cannot be drawn ahead: nobody
    /// knows what will be heard.)
    pub(super) fn live(&self) -> bool {
        self.kick.max(self.struck).max(self.energy) > STILL || self.bands.iter().any(|&b| b > STILL)
    }

    pub(super) fn flow(&self) -> f64 {
        self.flow
    }

    fn share(&self) -> f32 {
        1.0 - 0.65 * self.calm
    }

    /// Put the motion into a frame's uniforms.
    pub(super) fn apply(&self, u: &mut Uniforms) {
        if !self.live() {
            return;
        }
        let share = self.share();
        let kick = self.kick * share;
        let mut by_size: [usize; BLOBS] = std::array::from_fn(|i| i);
        by_size.sort_by(|&a, &b| u.blob[b][2].total_cmp(&u.blob[a][2]));
        for (rank, i) in by_size.into_iter().enumerate() {
            let band = self.bands[rank * BANDS / BLOBS] * share;
            let blob = &mut u.blob[i];
            blob[0] += 0.12 * self.balance * band;
            blob[2] *= 1.0 + 0.5 * band + 0.12 * kick;
            // Richer, not lighter; a pale colour (white paper) has so little of it that it also
            // goes deeper, or nothing would show.
            let colour = &mut u.pal[i];
            let pale = super::smoothstep(0.6, 0.9, colour[0]) * band;
            colour[0] -= 0.09 * pale;
            colour[1] *= 1.0 + 0.35 * band + 1.6 * pale;
            colour[2] *= 1.0 + 0.35 * band + 1.6 * pale;
        }
        let high = self.bands[BANDS * 3 / 4..].iter().sum::<f32>() / (BANDS - BANDS * 3 / 4) as f32 * share;
        u.b[1] *= 1.0 + 0.35 * self.energy * share + 0.3 * kick; // the warp
        u.b[2] += 0.5 * high; // the seams where blobs meet
        u.glow[1] *= 1.0 + 0.35 * kick; // the canvas's glow
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Uniforms {
        let mut u: Uniforms = bytemuck::Zeroable::zeroed();
        u.b = [0.7, 1.0, 0.5, 0.5];
        u.glow = [1.0; 4];
        u.pal = [[0.5, 0.05, 0.05, 1.0]; BLOBS];
        for (i, b) in u.blob.iter_mut().enumerate() {
            b[2] = 0.4 + 0.05 * i as f32;
        }
        u
    }

    const LOUD: Sound = Sound { bands: [1.0; BANDS], beats: 1, balance: 0.0 };

    #[test]
    fn silence_is_the_plain_background_and_comes_back() {
        let plain = frame();
        let mut pulse = Pulse::default();
        let same = |pulse: &Pulse| {
            let mut u = plain;
            pulse.apply(&mut u);
            bytemuck::bytes_of(&u) == bytemuck::bytes_of(&plain)
        };
        pulse.advance(0.01, &Sound::default(), false);
        assert!(!pulse.live() && same(&pulse) && pulse.flow() == 0.0);
        for _ in 0..100 {
            pulse.advance(0.01, &LOUD, false);
        }
        assert!(pulse.live() && !same(&pulse) && pulse.flow() > 0.0);
        for _ in 0..600 {
            pulse.advance(0.01, &Sound::default(), false);
        }
        assert!(!pulse.live() && same(&pulse));
    }

    #[test]
    fn bass_swells_the_biggest_blob_and_drawing_calms_it() {
        let bass = Sound { bands: std::array::from_fn(|i| (i == 0) as u8 as f32), ..Sound::default() };
        let growth = |drawing| {
            let mut pulse = Pulse::default();
            for _ in 0..300 {
                pulse.advance(0.01, &bass, drawing);
            }
            let mut u = frame();
            pulse.apply(&mut u);
            assert_eq!(u.blob[0][2], frame().blob[0][2]);
            u.blob[BLOBS - 1][2] / frame().blob[BLOBS - 1][2] - 1.0
        };
        assert!(growth(false) > 0.4);
        assert!(growth(true) < growth(false) * 0.5);
    }

    /// The same at any display rate.
    #[test]
    fn motion_does_not_depend_on_the_frame_rate() {
        let run = |hz: usize| {
            let mut pulse = Pulse::default();
            for _ in 0..hz {
                pulse.advance(1.0 / hz as f32, &LOUD, false);
            }
            (pulse.energy, pulse.flow())
        };
        let (slow, fast) = (run(60), run(240));
        assert!((slow.0 - fast.0).abs() < 0.01 && (slow.1 / fast.1 - 1.0).abs() < 0.05, "{slow:?} {fast:?}");
    }
}
