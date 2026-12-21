//! The background moving to what the computer plays (Settings > "React to sound"). `Ear` listens
//! (`inku_audio`), `Pulse` turns what it hears into motion, sound.wgsl draws what the plain
//! background cannot:
//! * Blobs follow a pitch range each, the biggest the lowest; music makes time run faster.
//! * The canvas gives off what is heard: rings that bend the picture (bass), colour it (low mids),
//!   sway it (voice) and light fine lines (treble), as long as the sound lasted.
//! * Tongues of light on its border, one per pitch range; a snare twists it all; a kick parts red
//!   from blue; the harmony turns the colours; a quiet passage is calmer than a loud one.
//!
//! Silence is exactly the plain background. Removing this feature = deleting this file,
//! sound.wgsl, their few call sites in `backdrop`, `dock/sound.rs` and the `inku-audio` crate.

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

/// The sound in the shader's uniforms (sound.wgsl; keep in step with `Heard` there). All 0: no sound.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Heard {
    how: [f32; 4],
    push: [f32; 4],
    hue: [f32; 4],
    look: [f32; 4],
    middle: [f32; 4],
    now: [f32; 4],
    bands: [[f32; 4]; BANDS / 4],
    past: [[f32; 4]; PAST],
}

/// What was heard, kept this many times `PAST_HZ` a second: it travels away from the canvas.
const PAST: usize = 128;
const PAST_HZ: f32 = 60.0;
/// Pitch ranges that go together: bass, low mids, voice, treble.
const GROUPS: [std::ops::Range<usize>; 4] = [0..4, 4..8, 8..12, 12..16];
/// The shader's own clocks start over here (every rate they are used at is a multiple of 0.1).
const LAP: f64 = 20.0 * std::f64::consts::PI;

/// The sound as motion: what is heard, eased so that nothing jumps.
#[derive(Clone)]
pub(super) struct Pulse {
    bands: [f32; BANDS],
    /// The last beat's push: as it was struck, and as shown. The last snap's twist, signed: they
    /// take turns.
    struck: f32,
    kick: f32,
    beats: u32,
    snapped: f32,
    twist: f32,
    snaps: u32,
    /// How lively the music is, over about a second.
    energy: f32,
    /// How loud the passage is.
    level: f32,
    balance: f32,
    tone: [f32; 2],
    /// How much calmer it all is while something is being drawn, 0..1.
    calm: f32,
    strength: f32,
    /// How far the music has moved the shader's time on, and the fine lines' and rays' own time.
    flow: f64,
    shimmer: f64,
    rays: f64,
    /// The pitch groups now and over the last two seconds, newest first, and how long ago the
    /// newest was kept (in steps, 0..1).
    now: [f32; 4],
    past: [[f32; 4]; PAST],
    since: f32,
}

impl Default for Pulse {
    fn default() -> Pulse {
        Pulse {
            bands: [0.0; BANDS],
            struck: 0.0,
            kick: 0.0,
            beats: 0,
            snapped: 0.0,
            twist: 0.0,
            snaps: 0,
            energy: 0.0,
            level: 0.0,
            balance: 0.0,
            tone: [0.0; 2],
            calm: 0.0,
            strength: 1.0,
            flow: 0.0,
            shimmer: 0.0,
            rays: 0.0,
            now: [0.0; 4],
            past: [[0.0; 4]; PAST],
            since: 0.0,
        }
    }
}

impl Pulse {
    /// Move on by `dt` seconds. `strength`: how strongly, 1 = as designed. `drawing`: a stroke or
    /// another gesture is running.
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, strength: f32, drawing: bool) {
        let ease = |now: &mut f32, goal: f32, tau: f32| *now += (goal - *now) * (1.0 - (-dt / tau).exp());
        ease(&mut self.calm, drawing as u8 as f32, 0.4);
        self.strength = strength;
        for (shown, &heard) in self.bands.iter_mut().zip(&sound.bands) {
            let tau = if heard > *shown { 0.02 } else { 0.12 };
            ease(shown, heard, tau);
        }
        if sound.beats > self.beats {
            self.struck = 1.0;
        }
        self.beats = sound.beats;
        if sound.snaps > self.snaps {
            self.snapped = if sound.snaps.is_multiple_of(2) { 1.0 } else { -1.0 };
        }
        self.snaps = sound.snaps;
        ease(&mut self.struck, 0.0, 0.16);
        let struck = self.struck;
        ease(&mut self.kick, struck, 0.025);
        ease(&mut self.snapped, 0.0, 0.22);
        let snapped = self.snapped;
        ease(&mut self.twist, snapped, 0.05);
        ease(&mut self.energy, sound.bands.iter().sum::<f32>() / BANDS as f32, 0.6);
        ease(&mut self.level, sound.level, 0.3);
        ease(&mut self.balance, sound.balance, 0.3);
        ease(&mut self.tone[0], sound.tone[0], 0.4);
        ease(&mut self.tone[1], sound.tone[1], 0.4);
        // A verse is quieter than a chorus here too.
        let loud = 0.4 + 0.6 * self.level;
        let before = self.now;
        self.now = GROUPS.map(|g| {
            let bands = &self.bands[g];
            loud * (0.6 * bands.iter().fold(0.0f32, |a, &b| a.max(b)) + 0.4 * bands.iter().sum::<f32>() / bands.len() as f32)
        });
        // (The hit itself comes sooner and sharper than the bass that follows it.)
        self.now[0] = (0.85 * self.now[0] + 0.5 * loud * self.kick).min(1.1);
        self.keep(dt, before);
        self.flow += (dt * self.share() * (2.5 * self.energy + 4.0 * self.kick)) as f64;
        self.shimmer = (self.shimmer + (dt * (0.5 + 2.5 * self.now[3] + 1.5 * self.kick)) as f64) % LAP;
        self.rays = (self.rays + (dt * (0.3 + 1.5 * self.now[2])) as f64) % LAP;
    }

    /// Keep what was heard on the way from `before` to now, at its own steady rate.
    fn keep(&mut self, dt: f32, before: [f32; 4]) {
        let steps = dt * PAST_HZ;
        let mut at = 1.0 - self.since; // the next one, in steps from the last frame
        self.since += steps;
        while self.since >= 1.0 {
            self.since -= 1.0;
            let t = (at / steps).clamp(0.0, 1.0);
            at += 1.0;
            self.past.copy_within(..PAST - 1, 1);
            self.past[0] = std::array::from_fn(|i| before[i] + (self.now[i] - before[i]) * t);
        }
    }

    /// Is anything moving to the sound? (Then the next frames cannot be drawn ahead: nobody
    /// knows what will be heard.)
    pub(super) fn live(&self) -> bool {
        let (now, past) = (self.now.iter(), self.past.iter().flatten());
        self.kick.max(self.struck).max(self.twist.abs()).max(self.energy) > STILL || self.bands.iter().chain(now).chain(past).any(|&b| b > STILL)
    }

    pub(super) fn flow(&self) -> f64 {
        self.flow
    }

    fn share(&self) -> f32 {
        self.strength * (1.0 - 0.65 * self.calm)
    }

    /// Put the motion into a frame's uniforms.
    pub(super) fn apply(&self, u: &mut Uniforms) {
        if !self.live() {
            return;
        }
        let share = self.share();
        let kick = self.kick * share;
        // The harmony turns the colours a little: chords that go together stay close.
        let (sin, cos) = (0.55 * self.tone[0] * share.min(1.0)).sin_cos();
        let mut by_size: [usize; BLOBS] = std::array::from_fn(|i| i);
        by_size.sort_by(|&a, &b| u.blob[b][2].total_cmp(&u.blob[a][2]));
        // (The others swell along with the loudest a little, or they would squeeze a silent one out;
        // and no blob keeps a sharp middle, which would poke through its neighbours as a speck.)
        let soft = 0.12 * (4.0 * self.energy).min(1.0) * share.min(1.0);
        let along = 0.6 * self.bands.iter().fold(0.0f32, |a, &b| a.max(b)) * share;
        for (rank, i) in by_size.into_iter().enumerate() {
            let own = &self.bands[rank * BANDS / BLOBS..(rank + 1) * BANDS / BLOBS];
            let band = own.iter().fold(0.0f32, |a, &b| a.max(b)) * share;
            let blob = &mut u.blob[i];
            blob[3] = soft;
            blob[0] += 0.12 * self.balance * band;
            blob[2] *= 1.0 + 0.5 * band.max(along) + 0.15 * kick;
            // Richer, not lighter; a pale colour (white paper) has so little of it that it also
            // goes deeper, or nothing would show.
            let colour = &mut u.pal[i];
            let pale = super::smoothstep(0.6, 0.9, colour[0]) * band.min(1.0);
            colour[0] -= 0.04 * pale;
            let rich = 1.0 + 0.35 * band + 0.6 * pale;
            (colour[1], colour[2]) = (rich * (colour[1] * cos - colour[2] * sin), rich * (colour[1] * sin + colour[2] * cos));
        }
        u.b[1] *= 1.0 + 0.35 * self.energy * share + 0.3 * kick; // the warp
        u.b[2] += 0.5 * self.now[3] * share; // the seams where blobs meet
        u.glow[1] *= 1.0 + 0.35 * kick; // the canvas's glow
        u.sound = self.heard(u, share);
    }

    /// What sound.wgsl draws from.
    fn heard(&self, u: &Uniforms, share: f32) -> Heard {
        let size = (u.a[0] * u.c[0]).max(u.a[1] * u.c[1]).max(1.0);
        // Rings cross about a third of the window a second.
        let speed = 0.36 * size;
        // Two colours well apart, from the background's own hue, turned by the harmony.
        let hue = u.glow[3].atan2(u.glow[2]) + 1.2 * self.tone[1];
        let voice = hue + 1.9 + 0.9 * self.tone[0];
        let light = u.pal.iter().map(|c| c[0]).sum::<f32>() / BLOBS as f32;
        // The canvas's middle on screen: `m` and `d` lead from the screen to the canvas.
        let ([a, b, c, d], [x, y]) = (u.m, [u.d[2] - u.d[0], u.d[3] - u.d[1]]);
        let det = a * d - b * c;
        let det = if det.abs() < 1e-12 { 1.0 } else { det };
        Heard {
            how: [share, PAST_HZ / speed, self.since, 0.5 * size],
            push: [self.now[0], self.kick, self.twist, self.now[3]],
            hue: [0.11 * hue.cos(), 0.11 * hue.sin(), 0.12 * voice.cos(), 0.12 * voice.sin()],
            look: [self.shimmer as f32, 0.016 * size, super::smoothstep(0.5, 0.8, light), self.rays as f32],
            middle: [(d * x - c * y) / det, (a * y - b * x) / det, size, 0.0],
            now: self.now,
            bands: std::array::from_fn(|i| std::array::from_fn(|j| self.bands[i * 4 + j])),
            past: self.past,
        }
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

    const LOUD: Sound = Sound { bands: [1.0; BANDS], beats: 1, snaps: 1, level: 1.0, tone: [0.5, 0.5], balance: 0.0 };

    #[test]
    fn silence_is_the_plain_background_and_comes_back() {
        let plain = frame();
        let mut pulse = Pulse::default();
        let same = |pulse: &Pulse| {
            let mut u = plain;
            pulse.apply(&mut u);
            bytemuck::bytes_of(&u) == bytemuck::bytes_of(&plain)
        };
        pulse.advance(0.01, &Sound::default(), 1.0, false);
        assert!(!pulse.live() && same(&pulse) && pulse.flow() == 0.0);
        for _ in 0..100 {
            pulse.advance(0.01, &LOUD, 1.0, false);
        }
        assert!(pulse.live() && !same(&pulse) && pulse.flow() > 0.0);
        for _ in 0..600 {
            pulse.advance(0.01, &Sound::default(), 1.0, false);
        }
        assert!(!pulse.live() && same(&pulse));
    }

    #[test]
    fn bass_swells_the_biggest_blob_and_drawing_calms_it() {
        let bass = Sound { bands: std::array::from_fn(|i| (i == 0) as u8 as f32), ..Sound::default() };
        let growth = |drawing| {
            let mut pulse = Pulse::default();
            for _ in 0..300 {
                pulse.advance(0.01, &bass, 1.0, drawing);
            }
            let mut u = frame();
            pulse.apply(&mut u);
            let grown = |i: usize| u.blob[i][2] / frame().blob[i][2] - 1.0;
            assert!(grown(0) < 0.7 * grown(BLOBS - 1));
            grown(BLOBS - 1)
        };
        assert!(growth(false) > 0.4);
        assert!(growth(true) < growth(false) * 0.5);
    }

    /// A held note is a wide ring, a short one a thin ring, wherever they have got to.
    #[test]
    fn rings_are_as_long_as_the_sound() {
        let wide = |held: usize| {
            let mut pulse = Pulse::default();
            for i in 0..240 {
                let on = (i < held) as u8 as f32;
                pulse.advance(1.0 / 240.0, &Sound { bands: [on; BANDS], level: 1.0, ..Sound::default() }, 1.0, false);
            }
            pulse.past.iter().filter(|p| p[0] > 0.3).count() as f32 / PAST_HZ
        };
        let (short, long) = (wide(24), wide(168));
        assert!((long - short - 0.6).abs() < 0.06, "0.6 s apart: {short} {long}");
    }

    /// The same at any display rate.
    #[test]
    fn motion_does_not_depend_on_the_frame_rate() {
        let run = |hz: usize| {
            let mut pulse = Pulse::default();
            for _ in 0..hz {
                pulse.advance(1.0 / hz as f32, &LOUD, 1.0, false);
            }
            (pulse.energy, pulse.flow())
        };
        let (slow, fast) = (run(60), run(240));
        assert!((slow.0 - fast.0).abs() < 0.01 && (slow.1 / fast.1 - 1.0).abs() < 0.05, "{slow:?} {fast:?}");
    }
}
