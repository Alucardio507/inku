//! The background moving to what the computer plays (Settings > "React to sound"). `Ear` listens
//! (`inku_audio`), `Pulse` turns what it hears into motion, sound.wgsl draws what the plain
//! background cannot:
//! * Blobs follow a pitch range each, the biggest the lowest; music makes time run faster.
//! * The canvas gives off what is heard: rings that bend the picture (bass), colour it (low mids),
//!   sway it (voice) and light fine lines (treble), as long as the sound lasted.
//! * All pitch ranges stand as mountains on fine contour lines flowing out: the quieter the
//!   music, the more of it is these, so soft sounds show in a form of their own.
//! * Notes fall as drops, the melody is a thread around the canvas, hats run along its contour,
//!   long notes gather into figures; noise frays the rings that pure notes leave smooth (`marks`).
//! * Memory: each part of a song has its own style and gets it back when it returns, what was
//!   not heard lately stands out, and the tempo goes on for a while without its beats.
//! * Nothing gives way when much goes on: the shapes are glass, and light gathers where they cross.
//! * Mood (`feel`): chords hang curtains of light at the window's edges; minor is dusky and major
//!   light, long tones soft and hits crisp; a part unfolds as it plays; it all holds its breath
//!   with the music. The colours are the drawing's own, as far as the setting says.
//! * Waiting for the bass draws everything in, and its return lets go of a wave across the window.
//! * Big effects of quite other kinds come and go as the music calls for them (`visions`): a
//!   fractal, spheres, columns, a gem, a honeycomb, silk; splinters, lightning, streaks, glitches.
//! * How loud it really is counts most. Hard hits, loud passages and bright sound do more of all this than soft, quiet and dark ones.
//! * Tongues of light on its border, one per pitch range, each side its own; a snare twists it all; a kick parts red
//!   from blue; the harmony turns the colours; a quiet passage is calmer than a loud one.
//!
//! Silence is exactly the plain background. Removing this feature = deleting this
//! folder, its few call sites in `backdrop`, `dock/sound.rs` and the `inku-audio` crate.

mod feel;
mod marks;
mod visions;

use self::feel::{Feel, Hues};
use self::marks::{DROPS, Drops, FIGURES, Figures, RIDGES, RUNNERS, Ridges, Runners, Scene};
use self::visions::Visions;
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
    more: [f32; 4],
    wave: [f32; 4],
    bands: [[f32; 4]; BANDS / 4],
    pan: [[f32; 4]; BANDS / 4],
    drops: [[f32; 4]; DROPS],
    past: [[f32; 4]; PAST],
    line: [[f32; 4]; PAST],
    flow: [f32; 4],
    shape: [f32; 4],
    runners: [[f32; 4]; RUNNERS],
    figures: [[f32; 4]; FIGURES],
    ridges: [[f32; 4]; RIDGES],
    heights: [[f32; 4]; RIDGES * BANDS / 4],
    mood: [f32; 4],
    air: [f32; 4],
    slow: [f32; 4],
    notes: [[f32; 4]; 3],
    visions: [[f32; 4]; 4],
    tone: [f32; 4],
}

/// How long the wave a drop in the music lets go of lasts (s).
const WAVE_LIFE: f32 = 1.6;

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
    /// The melody and the noise beside them: pitch, how clear it is, roughness, sparks.
    line_now: [f32; 4],
    line: [[f32; 4]; PAST],
    drops: Drops,
    runners: Runners,
    ridges: Ridges,
    figures: Figures,
    scene: Scene,
    /// How quiet it is, 0..1: the fine lines show more, the broad light less.
    hush: f32,
    /// A huge sound: how much of it is left, 0..1, and the swirl it set off (signed).
    surge: f32,
    swirl: f32,
    feel: Feel,
    visions: Visions,
    /// How loud it really is, a sudden jump of that, and how insane it all is.
    volume: f32,
    spike: f32,
    frenzy: f32,
    /// The colours: huge sounds and new parts of a song turn them.
    hues: Hues,
    freedom: f32,
    /// Since the last huge sound (s): one is rare, or it would be the usual.
    since_huge: f32,
    changes: u32,
    lift: f32,
    /// Where in the beat it is, 0..1, by the tempo kept, and how long a beat is (s) and how sure.
    beat: f32,
    period: f32,
    steady: f32,
    rare: [f32; BANDS],
    /// How long the picture stays fine after the last sound (s).
    fine: f32,
    bright: f32,
    tension: f32,
    /// The big wave: how many there were, its age (s).
    waves: u32,
    wave_age: f32,
    pan: [f32; BANDS],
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
            line_now: [0.0; 4],
            line: [[0.0; 4]; PAST],
            drops: Drops::new(),
            runners: Runners::new(),
            ridges: Ridges::new(),
            figures: Figures::new(),
            scene: Scene::of(0, 1.0),
            hush: 1.0,
            surge: 0.0,
            swirl: 0.0,
            feel: Feel::new(),
            visions: Visions::new(),
            volume: 0.0,
            spike: 0.0,
            frenzy: 0.0,
            hues: Hues::new(),
            freedom: 0.0,
            since_huge: 0.0,
            changes: 0,
            lift: 1.0,
            beat: 0.0,
            period: 0.5,
            steady: 0.0,
            rare: [0.0; BANDS],
            fine: 0.0,
            bright: 0.0,
            tension: 0.0,
            waves: 0,
            wave_age: WAVE_LIFE,
            pan: [0.0; BANDS],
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
            let tau = if heard > *shown { 0.008 } else { 0.1 };
            ease(shown, heard, tau);
        }
        // A verse is quieter than a chorus here too, and by more than it sounds.
        ease(&mut self.level, sound.level, 0.4);
        self.level = self.level.max(sound.level);
        // (And an intense part of the song more than a calm one, as loud as they may be.)
        ease(&mut self.lift, sound.lift, 1.0);
        // How loud it really is counts most: turned down it is gentle, at full volume it lets go.
        // (Up at once: a hit is as hard as it is loud at that moment.)
        ease(&mut self.volume, sound.volume, 0.2);
        self.volume = self.volume.max(sound.volume);
        self.spike = sound.spike.max(self.spike * (-dt / 0.1).exp());
        ease(&mut self.frenzy, sound.frenzy, 0.15);
        let loud = (0.3 + 0.85 * self.level * self.level) * (0.8 + 0.4 * self.lift) * (0.3 + 0.95 * self.volume * self.volume + 0.4 * self.frenzy);
        self.visions.advance(dt, sound);
        ease(&mut self.hush, 1.0 - super::smoothstep(0.25, 0.8, sound.level), 0.6);
        // (Small sounds in a quiet passage are not small there.)
        let delicate = loud.max(0.35 + 0.45 * self.hush);
        // (Hard hits do more than soft ones.)
        let struck_now = sound.beats > self.beats;
        if struck_now {
            self.struck = self.struck.max((0.25 + 0.85 * sound.beat_force) * loud);
        }
        self.beats = sound.beats;
        // A huge sound turns everything: a hit far harder than most, in the loudest of passages, or
        // the drop. Another part of the song turns the colours on too (a part heard before back to
        // its own).
        self.since_huge += dt;
        let huge = struck_now && sound.beat_force > 0.9 && self.level > 0.8 && self.lift > 0.85 && self.since_huge > 4.0;
        if huge || sound.drops > self.waves {
            self.since_huge = 0.0;
            self.surge = 1.0;
            self.swirl = if sound.beats.is_multiple_of(2) { 1.0 } else { -1.0 };
            self.hues.step(0.8);
        }
        if sound.changes > self.changes {
            self.surge = self.surge.max(0.25);
            if sound.known {
                self.hues.go_to(1.4 * marks::chance(sound.part, 0.618) - 0.7);
            } else {
                self.hues.step(1.1);
            }
        }
        self.changes = sound.changes;
        ease(&mut self.surge, 0.0, 0.45);
        ease(&mut self.swirl, 0.0, 0.7);
        self.hues.advance(dt, self.freedom);
        // (Music that held its breath lets it go.)
        let held = self.feel.breath;
        self.feel.advance(dt, sound);
        if held > 0.6 && !sound.breath && sound.level > 0.05 {
            self.surge = self.surge.max(0.35 * held);
        }
        if sound.snaps > self.snaps {
            let force = (0.3 + 0.8 * sound.snap_force) * loud;
            self.snapped = if sound.snaps.is_multiple_of(2) { force } else { -force };
        }
        self.snaps = sound.snaps;
        ease(&mut self.struck, 0.0, 0.16);
        let struck = self.struck;
        let kick_before = self.kick;
        ease(&mut self.kick, struck, 0.01);
        ease(&mut self.snapped, 0.0, 0.22);
        let snapped = self.snapped;
        ease(&mut self.twist, snapped, 0.02);
        ease(&mut self.energy, sound.bands.iter().sum::<f32>() / BANDS as f32, 0.6);
        ease(&mut self.balance, sound.balance, 0.3);
        ease(&mut self.tone[0], sound.tone[0], 0.4);
        ease(&mut self.tone[1], sound.tone[1], 0.4);
        ease(&mut self.bright, sound.bright, 0.2);
        let tau = if sound.tension > self.tension { 0.4 } else { 0.12 };
        ease(&mut self.tension, sound.tension, tau);
        for (shown, &heard) in self.pan.iter_mut().zip(&sound.pan) {
            ease(shown, heard, 0.12);
        }
        for (shown, &heard) in self.rare.iter_mut().zip(&sound.rare) {
            ease(shown, heard, 0.15);
        }
        // The beat goes on by the tempo kept; each beat heard sets it right.
        ease(&mut self.period, sound.period.clamp(0.3, 1.0), 0.3);
        ease(&mut self.steady, sound.steady, 0.3);
        self.beat += dt / self.period;
        if struck_now {
            let off = self.beat - self.beat.round();
            self.beat -= off * (1.0 - 0.5 * self.steady);
        }
        self.beat = self.beat.rem_euclid(1.0);
        self.scene.glide(Scene::of(sound.part, sound.lift), dt * self.feel.pace());
        self.drops.advance(dt, sound, delicate);
        self.runners.advance(dt, sound, delicate);
        self.figures.advance(dt, sound, delicate);
        // What is unusual stands higher.
        let heights: [f32; BANDS] = std::array::from_fn(|b| (self.bands[b] * (0.75 + 0.6 * self.rare[b])).min(1.2));
        let any = self.bands.iter().fold(0.0f32, |a, &b| a.max(b));
        let shows = super::smoothstep(0.02, 0.25, any) * (0.75 + 0.25 * self.hush);
        // (Quiet ranges stand up too when nothing louder is there to be seen next to.)
        let lift = 1.0 + self.hush * (0.75 / any.max(0.2) - 1.0).max(0.0);
        let heights = heights.map(|h| (h * lift).min(1.2));
        // (Rounded off with their neighbours while it is gentle; loud, every range stands alone.)
        let round = 0.25 * (1.0 - super::smoothstep(0.4, 0.8, self.volume));
        let heights = std::array::from_fn(|b| (1.0 - 2.0 * round) * heights[b] + round * (heights[b.saturating_sub(1)] + heights[(b + 1).min(BANDS - 1)]));
        self.ridges.advance(dt, (0.5 * self.period).clamp(0.2, 0.4) * (1.0 - 0.4 * self.frenzy), &heights, shows, &self.scene);
        self.wave_age = (self.wave_age + dt).min(WAVE_LIFE);
        if sound.drops > self.waves {
            self.wave_age = 0.0;
        }
        self.waves = sound.drops;
        let line_before = self.line_now;
        let glide = |now: f32, goal: f32, tau: f32| now + (goal - now) * (1.0 - (-dt / tau).exp());
        // (A thread that was not there starts where the melody is, not where it last was.)
        let from = if self.line_now[1] < 0.02 { sound.pitch } else { self.line_now[0] };
        self.line_now = [glide(from, sound.pitch, 0.14), glide(self.line_now[1], sound.clear * delicate.min(1.0), 0.06), glide(self.line_now[2], sound.rough, 0.04), 0.0];
        let before = self.now;
        self.now = GROUPS.map(|g| {
            let bands = &self.bands[g];
            loud * (0.6 * bands.iter().fold(0.0f32, |a, &b| a.max(b)) + 0.4 * bands.iter().sum::<f32>() / bands.len() as f32)
        });
        // (The hit itself comes sooner and sharper than the bass that follows it.)
        self.now[0] = (0.85 * self.now[0] + 0.5 * loud * self.kick).min(1.1);
        self.keep(dt, before, line_before);
        self.fine = if self.moving() { 8.0 } else { (self.fine - dt).max(0.0) };
        let dt = dt * self.feel.pace();
        self.flow += (dt * self.share() * (2.5 * self.energy + 2.0 * (self.kick + kick_before) + 2.0 * self.tension)) as f64;
        self.shimmer = (self.shimmer + (dt * (0.5 + 2.5 * self.now[3] + 1.5 * self.kick + 3.0 * self.tension)) as f64) % LAP;
        self.rays = (self.rays + (dt * (0.3 + 1.5 * self.now[2])) as f64) % LAP;
    }

    /// Keep what was heard on the way from `before` to now, at its own steady rate.
    fn keep(&mut self, dt: f32, before: [f32; 4], line_before: [f32; 4]) {
        let steps = dt * PAST_HZ;
        let mut at = 1.0 - self.since; // the next one, in steps from the last frame
        self.since += steps;
        while self.since >= 1.0 {
            self.since -= 1.0;
            let t = (at / steps).clamp(0.0, 1.0);
            at += 1.0;
            self.past.copy_within(..PAST - 1, 1);
            self.line.copy_within(..PAST - 1, 1);
            let between = |a: [f32; 4], b: [f32; 4]| std::array::from_fn(|i| a[i] + (b[i] - a[i]) * t);
            self.past[0] = between(before, self.now);
            self.line[0] = between(line_before, self.line_now);
        }
    }

    /// Is anything moving to the sound? (Then the next frames cannot be drawn ahead: nobody
    /// knows what will be heard.)
    pub(super) fn live(&self) -> bool {
        self.moving()
    }

    /// Is the picture to be drawn finely? (For a while after the last sound too: another size
    /// means other images.)
    pub(super) fn fine(&self) -> bool {
        self.fine > 0.0
    }

    fn moving(&self) -> bool {
        let (now, past) = (self.now.iter(), self.past.iter().flatten());
        // (The melody's pitch stays where it was: how clear it is tells whether it shows.)
        let line = self.line.iter().chain([&self.line_now]).any(|l| l[1] > STILL);
        let running = self.wave_age < WAVE_LIFE || self.drops.live() || self.runners.live() || self.ridges.live() || self.figures.live() || self.feel.live() || self.visions.live() || self.spike > STILL;
        line || running || self.kick.max(self.struck).max(self.twist.abs()).max(self.surge).max(self.swirl.abs()).max(self.energy).max(self.tension) > STILL || self.bands.iter().chain(now).chain(past).any(|&b| b > STILL)
    }

    pub(super) fn flow(&self) -> f64 {
        self.flow
    }

    /// How far the sound may take the colours from the drawing's own, 0..1.
    pub(super) fn let_colours_go(&mut self, freedom: f32) {
        self.freedom = freedom;
    }

    /// How much is playing, 0..1: colours turned away go back as it ends.
    fn presence(&self) -> f32 {
        (4.0 * self.energy).min(1.0)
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
        let (sin, cos) = (self.hues.turn(self.tone[0]) * self.presence() * share.min(1.0)).sin_cos();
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
            colour[0] -= 0.015 * pale;
            // Major is a little lighter, minor darker (paper hardly: grey is not a mood).
            let mood = self.feel.valence * self.presence() * share.min(1.0);
            colour[0] += mood * if mood > 0.0 { 0.05 * (1.0 - colour[0]) } else { 0.09 * colour[0] * (1.0 - super::smoothstep(0.7, 0.95, colour[0])) };
            let rich = 1.0 + 0.35 * band + (0.2 + 0.4 * self.hues.freedom) * pale + 0.12 * mood;
            (colour[1], colour[2]) = (rich * (colour[1] * cos - colour[2] * sin), rich * (colour[1] * sin + colour[2] * cos));
        }
        u.b[1] *= 1.0 + 0.35 * self.energy * share + 0.3 * kick; // the warp
        u.b[2] += 0.5 * self.now[3] * share; // the seams where blobs meet
        u.glow[1] *= 1.0 + 0.35 * kick; // the canvas's glow
        // Waiting for the bass, the colours drain.
        let drained = 1.0 - 0.45 * self.tension * share.min(1.0);
        for c in u.pal.iter_mut().chain([&mut u.base]) {
            c[1] *= drained;
            c[2] *= drained;
        }
        u.sound = self.heard(u, share);
    }

    /// How far the rings come loose in one of their three sets of lobes: more as the part unfolds,
    /// and never quite the same.
    fn lobe(&self, i: usize) -> f32 {
        self.scene.lobes[i] * (0.55 + 0.6 * self.feel.unfold) * (1.0 + 0.4 * self.feel.wander(i))
    }

    /// What sound.wgsl draws from.
    fn heard(&self, u: &Uniforms, share: f32) -> Heard {
        let size = (u.a[0] * u.c[0]).max(u.a[1] * u.c[1]).max(1.0);
        // Rings cross about a third of the window a second.
        let speed = 0.36 * size;
        let dyes = feel::dyes([u.glow[2], u.glow[3]], &u.pal, self.hues.turn(self.tone[1]), self.tone[0], self.hues.freedom);
        let light = u.pal.iter().map(|c| c[0]).sum::<f32>() / BLOBS as f32;
        // The canvas's middle on screen: `m` and `d` lead from the screen to the canvas.
        let ([a, b, c, d], [x, y]) = (u.m, [u.d[2] - u.d[0], u.d[3] - u.d[1]]);
        let det = a * d - b * c;
        let det = if det.abs() < 1e-12 { 1.0 } else { det };
        let middle = [(d * x - c * y) / det, (a * y - b * x) / det];
        // The drops' places: on a ray from the canvas's middle, between its border and the window's.
        let (half, window) = ([u.d[2] * u.c[2], u.d[3] * u.c[2]], [u.a[0] * u.c[0], u.a[1] * u.c[1]]);
        let left = 1.0 - self.wave_age / WAVE_LIFE;
        Heard {
            how: [share, PAST_HZ / speed, self.since, 0.5 * size],
            push: [self.now[0], self.kick, self.twist, self.now[3]],
            hue: [dyes[0][0], dyes[0][1], dyes[1][0], dyes[1][1]],
            look: [self.shimmer as f32, 0.016 * size, super::smoothstep(0.5, 0.8, light), self.rays as f32],
            middle: [middle[0], middle[1], size, self.surge],
            now: self.now,
            bands: std::array::from_fn(|i| std::array::from_fn(|j| self.bands[i * 4 + j])),
            more: [self.tension, self.bright, self.line_now[2], self.hush],
            wave: [self.wave_age * 0.95 * size, left * left, self.presence(), self.swirl],
            pan: std::array::from_fn(|i| std::array::from_fn(|j| self.pan[i * 4 + j])),
            drops: self.drops.places(middle, half, window),
            past: self.past,
            line: self.line,
            // (Long tones: wide soft glass, further apart; hits: thinner and closer.)
            flow: [0.019 * size * self.scene.apart * (1.25 - 0.3 * self.feel.punch + 0.12 * self.feel.wander(3)), 0.0052 * size * (1.6 - 0.9 * self.feel.punch), self.ridges.out, self.figures.spin()],
            // (The tempo's own breath: a swell on each beat, heard or only expected.)
            shape: [self.lobe(0), self.lobe(1), self.lobe(2), self.steady * (-3.5 * self.beat).exp()],
            runners: self.runners.places(4.0 * self.period),
            figures: self.figures.shapes(),
            ridges: self.ridges.styles(),
            heights: self.ridges.heights(),
            mood: [self.hues.freedom, self.feel.valence * self.presence(), self.feel.grit, self.spike],
            air: [self.feel.wide, self.feel.swell * self.presence(), self.feel.vibrato, self.feel.breath],
            slow: [self.feel.unfold, self.feel.drift(), self.feel.punch, self.feel.bloom],
            visions: self.visions.drawn(),
            tone: [self.tone[0], self.tone[1], self.volume, self.frenzy],
            notes: std::array::from_fn(|i| std::array::from_fn(|j| self.feel.notes[i * 4 + j])),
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

    fn loud() -> Sound {
        Sound {
        bands: [1.0; BANDS],
        beats: 1,
        beat_force: 1.0,
        snaps: 1,
        snap_force: 1.0,
        ticks: 1,
        notes: 1,
        note: 0.5,
        pitch: 0.5,
        clear: 1.0,
        rough: 0.3,
        bright: 0.5,
        tension: 0.0,
        drops: 1,
        level: 1.0,
        volume: 1.0,
        tone: [0.5, 0.5],
        ..Sound::default()
        }
    }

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
            pulse.advance(0.01, &loud(), 1.0, false);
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
                pulse.advance(1.0 / 240.0, &Sound { bands: [on; BANDS], level: 1.0, volume: 0.9, ..Sound::default() }, 1.0, false);
            }
            pulse.past.iter().filter(|p| p[0] > 0.3).count() as f32 / PAST_HZ
        };
        let (short, long) = (wide(24), wide(168));
        assert!((long - short - 0.6).abs() < 0.06, "0.6 s apart: {short} {long}");
    }

    #[test]
    fn a_huge_sound_turns_the_colours_and_is_rare() {
        let mut pulse = Pulse::default();
        let mut turns = 0;
        let mut last = 0.0;
        pulse.let_colours_go(1.0);
        for i in 0..1000u32 {
            // (Ten seconds of the hardest hits in the most intense passage, four a second.)
            let sound = Sound { level: 1.0, lift: 1.0, beat_force: 1.0, beats: i / 25, bands: [0.8; BANDS], ..Sound::default() };
            pulse.advance(0.01, &sound, 1.0, false);
            turns += (pulse.surge > last + 0.5) as u32;
            last = pulse.surge;
        }
        assert!((2..=3).contains(&turns), "{turns}");
        assert!(pulse.hues.turn(0.0).abs() > 0.3);
    }

    #[test]
    fn a_hard_hit_in_a_loud_passage_does_more() {
        let kick = |beat_force, level| {
            let mut pulse = Pulse::default();
            for i in 0..104 {
                pulse.advance(0.01, &Sound { level, volume: 0.9, beat_force, beats: (i >= 100) as u32, ..Sound::default() }, 1.0, false);
            }
            pulse.kick
        };
        assert!(kick(1.0, 1.0) > 1.8 * kick(0.3, 1.0) && kick(1.0, 1.0) > 2.0 * kick(1.0, 0.4));
    }

    /// The same at any display rate.
    #[test]
    fn motion_does_not_depend_on_the_frame_rate() {
        let run = |hz: usize| {
            let mut pulse = Pulse::default();
            for _ in 0..hz {
                pulse.advance(1.0 / hz as f32, &loud(), 1.0, false);
            }
            (pulse.energy, pulse.flow())
        };
        let (slow, fast) = (run(60), run(240));
        assert!((slow.0 - fast.0).abs() < 0.01 && (slow.1 / fast.1 - 1.0).abs() < 0.05, "{slow:?} {fast:?}");
    }
}
