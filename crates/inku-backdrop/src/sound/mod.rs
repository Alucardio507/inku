//! The background moving to what the computer plays (Settings > "React to sound"). `Ear` listens
//! (`inku_audio`), `Pulse` turns what it hears into motion, sound.wgsl draws it. Every sound has
//! one thing it does, always the same, so that what is seen is what is heard:
//! * Light in the air: the canvas gives off what is heard, rings as long as the sound lasted that
//!   bend the picture (bass), colour it (low mids), sway it (voice) and light fine lines (treble).
//!   They come from the window's border inwards while the music waits for its bass or dies away,
//!   from one side where the scene does. The bass coming back lets go of one wide wave.
//! * The main line (`line`) round the canvas swings where a pitch sounds, over the whole range the
//!   music uses, deep below to high above; and the bass (`scope`) is
//!   written round it as the groove of a record, moving out turn by turn.
//! * Rings: every kick lets go of its own the moment it is heard (`rings`), except in soft music.
//! * Long notes (`notes`): one that is held grows a petal of light, each of the twelve at a place
//!   of its own, as high as it is strong now.
//! * Ripples: every pitch is a wave through the whole picture, so all of it moves with all of the
//!   sound (ripples.wgsl): on the side it is heard on, doubled by an echo, out of step where wide.
//! * The room: reverb carries light further and softens it, a near sound stands closer, a wide one
//!   parts the colours sideways, a filter opening lifts it all.
//! * Tongues of light on the canvas's border, one per pitch range; a light runs along it for each
//!   note struck; a snare twists it all; a kick parts red from blue.
//! * All of it is a fluid (fluid.rs) that streams out of the canvas and glows where its energy gathers; its currents (`scenes`)
//!   suit the part of the song.
//! * How energetic the song is (`Song::fire`, from `temper`: loud alone is not energetic) decides how violent all of that is: a drone breathes,
//!   its colours stay together; a storm bends, splits and shakes the picture.
//! * What comes from the canvas is always there. The rest (`turns`: the spiral, fine lines, tongues,
//!   running lights, petals, and `living`: motes, the bass's figures, cells) each
//!   belongs to one kind of sound and comes with it, one or two at a time.
//! * The storm (`living`): a whirl round the canvas, only once a song has raged for long (`temper`).
//! * Now and then something comes over all of it (`over`).
//! * The main line lets go of its shape again and again (`echoes`), the more intense the song and the longer it has gone on: elastic rings that push
//!   each other out of the view.
//! * What it is all made of (`matter`, substance.wgsl): a liquid one looks into, or its own lit skin, with vapour over it.
//! * The mood (`feel`) is light and pace. The colours are the drawing's and those of the cover of
//!   what is playing (`cover`), put together so that they go together (`colours`). The song's
//!   portrait (`song`) stays the same while it plays and whenever it comes back: which of those
//!   colours lead, a figure all rings open into (how many lobes, how sharp, which way they whirl), and
//!   how the currents run.
//! * The song's tempo is the pace of everything (`Song::speed`); in a slow one light dims soon and
//!   lingers faintly (`Song::hush`), unless it is loud or its notes are long.
//! * The longer the music goes on, the more what is subtle shows (`tune`); a pitch pushed far turns the
//!   hue of the light where it stands (`hued` in sound.wgsl).
//! * How loud it really is = how much of it all. It holds its breath with the music.
//!
//! Silence is exactly the plain background. Removing this feature = deleting this
//! folder, its few call sites in `backdrop`, `dock/sound.rs` and the `inku-audio` crate.

mod beings;
mod echoes;
mod feel;
mod rings;
mod running;
mod scenes;
mod scope;
mod colours;
mod cover;
mod life;
mod line;
mod living;
mod notes;
mod over;
mod print;
mod song;
mod soup;
mod temper;
mod turns;

pub(super) use self::colours::Swatch;
use self::colours::Colours;
use self::cover::Cover;
pub(super) use self::echoes::View;
use self::echoes::{Drive, Echoes, LINES, POINTS};
use self::feel::Feel;
use self::life::CELLS;
use self::living::{Living, MOTES, Much};
use self::over::Overs;
use self::beings::Beings;
use self::soup::Soup;
use self::notes::Notes;
use self::print::{Now, Print};
pub(super) use self::print::WAYS;
use self::rings::{RINGS, Rings};
use self::running::Running;
use self::scenes::{SCENES, Scene, Scenes};
use self::line::WAVE;
use self::scope::{GROOVE, Scope};
use self::song::Song;
use self::turns::{Extra, Like, Turns};
use super::stage;
use super::tune::{self, K};
use super::{BLOBS, Uniforms, smoothstep};
use inku_audio::{BANDS, FINE, Listener, Sound, Source};

/// Listening goes on this long after the background was last drawn (switching windows back and
/// forth would otherwise start it anew each time).
const LINGER_US: i64 = 5_000_000;
/// Motion below this cannot be seen.
const STILL: f32 = 0.004;

/// Listens while the setting is on and the background is drawn.
pub(super) struct Ear {
    listener: Option<(Source, Listener)>,
    used_us: i64,
    /// How that goes, for the log.
    running: Running,
    /// The colours of what is playing.
    cover: Cover,
}

impl Ear {
    pub(super) fn new() -> Ear {
        Ear { listener: None, used_us: 0, running: Running::new(), cover: Cover::default() }
    }

    /// What is heard now; starts, stops or changes the listening as the settings say.
    pub(super) fn hear(&mut self, now_us: i64, pulse: &Pulse) -> Sound {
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
        let (sound, age) = self.listener.as_ref().map_or((Sound::default(), None), |(_, l)| l.sound());
        if !matches!(self.listener, Some((Source::Demo, _))) {
            self.cover.look(now_us);
        }
        self.running.frame(now_us, age, &sound, || pulse.leading());
        sound
    }

    /// The colours of the cover of what is playing, none while nothing is listened to.
    pub(super) fn cover(&self) -> Vec<Swatch> {
        if self.listener.is_some() { self.cover.colours() } else { Vec::new() }
    }

    /// Which song is playing (`Cover::song`), 0 = not known.
    pub(super) fn song(&self) -> u64 {
        if self.listener.is_some() { self.cover.song() } else { 0 }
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
    inku_settings::react_to_sound().then(|| inku_settings::sound_source().map_or(Source::Auto, Source::Output))
}

/// The sound in the shader's uniforms (sound.wgsl; keep in step with `Heard` there). All 0: no sound.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Heard {
    how: [f32; 4],
    from: [f32; 4],
    middle: [f32; 4],
    now: [f32; 4],
    time: [f32; 4],
    mood: [f32; 4],
    bands: [[f32; 4]; BANDS / 4],
    pan: [[f32; 4]; BANDS / 4],
    notes: [[f32; 4]; 3],
    scenes: [[f32; 4]; 2],
    built: [[f32; 4]; SCENES],
    hit: [f32; 4],
    air: [f32; 4],
    runners: [[f32; 4]; RUNNERS],
    fine: [[f32; 4]; FINE / 4],
    apart: [[f32; 4]; BANDS / 4],
    room: [f32; 4],
    sides: [f32; 4],
    phases: [[f32; 4]; RIPPLES / 4],
    rings: [[f32; 4]; RINGS],
    ages: [[f32; 4]; RINGS / 4],
    spec: [[[f32; 4]; FINE / 4]; SPEC],
    past: [[f32; 4]; PAST],
    line: [[f32; 4]; PAST],
    scope: [f32; 4],
    turn: [f32; 4],
    wave: [[[f32; 4]; WAVE / 4]; 2],
    groove: [[f32; 4]; GROOVE / 4],
    shapes: [[[f32; 4]; 16]; RINGS],
    long: [[[f32; 4]; 2]; 12],
    figure: [f32; 4],
    bent: [f32; 4],
    fire: [f32; 4],
    inks: [[f32; 4]; 3],
    living: [f32; 4],
    storm: [f32; 4],
    plate: [f32; 4],
    stiff: [f32; 4],
    print: [f32; 4],
    cut: [f32; 4],
    rip: [f32; 4],
    font: [[u32; 4]; 5],
    grown: [f32; 4],
    motes: [[f32; 4]; MOTES],
    cells: [[u32; 4]; CELLS / 16],
    fluid: [f32; 4],
    panes: [f32; 4],
    layers: [f32; 4],
    beings: [[f32; 4]; 2 * beings::MANY],
    nerves: [[f32; 4]; beings::NERVES],
    over: [[f32; 4]; 2],
    echoes: [[f32; 4]; LINES],
    lines: [[[u32; 4]; POINTS / 8]; LINES],
    tune: [[f32; 4]; tune::FOURS],
}

impl Heard {
    /// 0 = no sound.
    pub(super) fn strength(&self) -> f32 {
        self.how[0]
    }
}

/// How long the wave a drop in the music lets go of lasts (s).
const WAVE_LIFE: f32 = 1.8;
/// What was heard, kept this many times `PAST_HZ` a second: it travels away from where it began.
const PAST: usize = 128;
const PAST_HZ: f32 = 60.0;
/// Every pitch range by itself, over a longer time and more coarsely: the spectrogram.
const SPEC: usize = 96;
const SPEC_HZ: f32 = 24.0;
/// Waves of the picture, one for every two of the finer pitch steps (ripples.wgsl), and the time (s) their
/// longest takes to pass.
const RIPPLES: usize = FINE / 2;
const LONGEST: f32 = 1.7;
/// Lights running round the canvas at once, how long one lasts, and the least time between two (s).
const RUNNERS: usize = 5;
const RUN: f32 = 1.5;
const RUN_GAP: f32 = 0.11;
/// Pitch ranges that go together: bass, low mids, voice, treble.
const GROUPS: [std::ops::Range<usize>; 4] = [0..4, 4..8, 8..12, 12..16];
/// The shader's slow clock starts over here (every rate it is used at is a multiple of 0.01).
const LAP: f64 = 200.0 * std::f64::consts::PI;

/// The sound as motion: what is heard, eased so that nothing jumps.
#[derive(Clone)]
pub(super) struct Pulse {
    bands: [f32; BANDS],
    /// The finer pitch steps, and how little the two sides share in each range.
    fine: [f32; FINE],
    apart: [f32; BANDS],
    rings: Rings,
    scope: Scope,
    long: Notes,
    rough: f32,
    /// How far each ripple has run (radians).
    phases: [f32; RIPPLES],
    /// The room (`Sound`): how long sounds ring on, echo, its delay (s), how near; how wide it
    /// is, how it gets brighter or darker, the melody's vibrato, how the notes rub.
    room: [f32; 4],
    sides: [f32; 4],
    /// How loud each range was over the last second or so: what stands out of it is shown larger.
    usual: [f32; BANDS],
    pan: [f32; BANDS],
    /// The last beat's push: as it was struck, and as shown.
    struck: f32,
    kick: f32,
    beats: u32,
    /// The last snap's gleam, the hats' frost.
    snaps: u32,
    gleam: f32,
    gleaming: f32,
    ticks: u32,
    frost: f32,
    /// How lively the music is, over about a second; how loud the passage is, how intense this
    /// part of the song, and how loud it really is.
    energy: f32,
    level: f32,
    lift: f32,
    volume: f32,
    balance: f32,
    tone: [f32; 2],
    /// How much calmer it all is while something is being drawn, 0..1.
    calm: f32,
    /// How far the music has moved the shader's time on.
    flow: f64,
    /// The pitch groups now and over the last two seconds, newest first, and how long ago the
    /// newest was kept (in steps, 0..1).
    now: [f32; 4],
    past: [[f32; 4]; PAST],
    since: f32,
    /// How far the rings are on their way to the next one's place, 0..1 (they go as fast as `past`).
    ring: f32,
    /// The spectrogram, newest first, how long ago the newest was kept (in its steps).
    spec: [[f32; FINE]; SPEC],
    spec_since: f32,
    /// Lights running round the canvas: where one began (turns), which way it runs, its strength,
    /// its age (s).
    runners: [[f32; 4]; RUNNERS],
    notes: u32,
    note_age: f32,
    /// The last snap's twist, signed (they take turns): as it was struck, and as shown.
    snapped: f32,
    twist: f32,
    /// The fine lines' and the rays' own time.
    shimmer: f64,
    rays: f64,
    /// The melody beside them: pitch, how clear it is.
    line_now: [f32; 4],
    line: [[f32; 4]; PAST],
    /// Which side of the window it comes from, 0 = left .. 1 = right: it glides across when
    /// another part of the song turns it. How much of the swells comes from the canvas, the
    /// window's border, that side.
    side: f32,
    side_goal: f32,
    from: [f32; 3],
    feel: Feel,
    scenes: Scenes,
    colours: Colours,
    song: Song,
    turns: Turns,
    living: Living,
    echoes: Echoes,
    soup: Soup,
    overs: Overs,
    print: Print,
    /// Which ways out of the canvas can be seen (`print::WAYS`), a bit each.
    pub(super) ways: u8,
    /// Where the canvas is.
    pub(super) view: View,
    /// Where the pointer is, if it is on the background.
    pub(super) finger: Option<beings::Finger>,
    beings: Beings,
    /// How much the main line keeps its own shape, 0..1, whatever moves behind it: firm on a steady beat.
    stiff: f32,
    /// Is there music, 0..1: slowly there and gone, as the background's own colours make way for its ground.
    there: f32,
    /// How soon light dims now (`Song::hush`).
    hush: f32,
    /// How long there has been music, 0..1 (`tune`): what is subtle shows more and more.
    grown: f32,
    /// How far the pitches turn the inks' hue, 0..1: only when the sound is pushed far.
    pushed: f32,
    changes: u32,
    /// How much the music is, 0..1, over some seconds; for how long there has been any (s); another part has begun, and what colours it
    /// has is not yet decided; the last note a runner ran for.
    much: f32,
    there_for: f32,
    turning: bool,
    last_note: f32,
    /// Which colours the part of the song has: 0 = on a quiet ground, 1 = on the strongest; and whether the song begins with those of the second.
    part: u32,
    odd: u32,
    /// Since the song last turned colours and side (s).
    turned: f32,
    tension: f32,
    /// The big wave: how many there were, its age (s).
    waves: u32,
    wave_age: f32,
    /// How long the picture stays fine after the last sound (s).
    finely: f32,
    /// Since the last beat, and its own even time (s), for the knobs that go with them (`tune::drive`).
    beaten: f32,
    lasted: f64,
}

impl Default for Pulse {
    fn default() -> Pulse {
        Pulse {
            bands: [0.0; BANDS],
            fine: [0.0; FINE],
            apart: [0.0; BANDS],
            rings: Rings::new(),
            scope: Scope::new(),
            long: Notes::default(),
            rough: 0.0,
            phases: [0.0; RIPPLES],
            room: [0.0; 4],
            sides: [0.0; 4],
            usual: [0.0; BANDS],
            pan: [0.0; BANDS],
            struck: 0.0,
            kick: 0.0,
            beats: 0,
            snaps: 0,
            gleam: 0.0,
            gleaming: 0.0,
            ticks: 0,
            frost: 0.0,
            energy: 0.0,
            level: 0.0,
            lift: 1.0,
            volume: 0.0,
            balance: 0.0,
            tone: [0.0; 2],
            calm: 0.0,
            flow: 0.0,
            now: [0.0; 4],
            past: [[0.0; 4]; PAST],
            since: 0.0,
            ring: 0.0,
            spec: [[0.0; FINE]; SPEC],
            spec_since: 0.0,
            runners: [[0.0, 1.0, 0.0, RUN]; RUNNERS],
            notes: 0,
            note_age: RUN_GAP,
            snapped: 0.0,
            twist: 0.0,
            shimmer: 0.0,
            rays: 0.0,
            line_now: [0.0; 4],
            line: [[0.0; 4]; PAST],
            side: 0.0,
            side_goal: 0.0,
            from: [1.0, 0.0, 0.0],
            feel: Feel::new(),
            scenes: Scenes::new(),
            colours: Colours::new(),
            song: Song::new(),
            turns: Turns::new(),
            living: Living::new(),
            echoes: Echoes::new(),
            soup: Soup::default(),
            overs: Overs::new(),
            print: Print::new(),
            ways: 0,
            view: View::default(),
            finger: None,
            beings: Beings::default(),
            stiff: 0.8,
            there: 0.0,
            hush: 0.0,
            grown: 0.0,
            pushed: 0.0,
            changes: 0,
            much: 0.0,
            there_for: 0.0,
            turning: false,
            last_note: 0.0,
            part: 0,
            odd: 0,
            turned: 1e6,
            tension: 0.0,
            waves: 0,
            wave_age: WAVE_LIFE,
            finely: 0.0,
            beaten: 0.0,
            lasted: 0.0,
        }
    }
}

impl Pulse {
    /// Move on by `dt` seconds. `drawing`: a stroke or
    /// another gesture is running.
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, drawing: bool) {
        let ease = |now: &mut f32, goal: f32, tau: f32| *now += (goal - *now) * (1.0 - (-dt / tau).exp());
        ease(&mut self.calm, drawing as u8 as f32, 0.4);
        // How energetic the song is, and how much its hits are really hits.
        let (fire, pulse) = (self.song.fire(), self.song.pulse());
        let calmly = |calm: f32, wild: f32| calm + (wild - calm) * fire;
        let (rise, fall) = (K::Rise.get(), K::Fall.get());
        // (Up at once, down gently: a hit is seen as it is heard, and nothing flickers. Calm music
        // swells and sinks.)
        for ((shown, usual), &heard) in self.bands.iter_mut().zip(&mut self.usual).zip(&sound.bands) {
            let goal = (heard + calmly(0.1, 0.7) * (heard - *usual)).clamp(0.0, 1.2);
            ease(usual, heard, 1.2);
            let tau = if goal > *shown { calmly(0.11, 0.014) * rise } else { calmly(0.50, 0.12) * fall };
            ease(shown, goal, tau);
        }
        for (shown, &heard) in self.pan.iter_mut().zip(&sound.pan) {
            ease(shown, heard, 0.2);
        }
        for (shown, &heard) in self.fine.iter_mut().zip(sound.fine.as_flattened()) {
            ease(shown, heard, if heard > *shown { calmly(0.09, 0.010) * rise } else { calmly(0.40, 0.09) * fall });
        }
        for (shown, &heard) in self.apart.iter_mut().zip(&sound.apart) {
            ease(shown, heard, 0.4);
        }
        let room = [sound.tail, sound.echo, if sound.echo_after > 0.0 { sound.echo_after } else { self.room[2] }, sound.near];
        let sides = [sound.wide, sound.sweep, sound.vibrato, sound.rub];
        for (shown, heard) in self.room.iter_mut().zip(room).chain(self.sides.iter_mut().zip(sides)) {
            ease(shown, heard, 0.35);
        }
        // How fast the song goes, everything goes: slowly in a slow one.
        let speed = self.song.speed();
        for (i, phase) in self.phases.iter_mut().enumerate() {
            // (All run out equally fast, so short ones pass more often.)
            let often = K::RippleShort.get().powf(-(i as f32) / (RIPPLES - 1) as f32) / LONGEST;
            *phase = (*phase + dt * speed * K::RippleSpeed.get() * often * std::f32::consts::TAU) % std::f32::consts::TAU;
        }
        ease(&mut self.level, sound.level, 0.4);
        ease(&mut self.lift, sound.lift, 1.0);
        // How loud it really is counts most: a whisper is a breath on the glass.
        let tau = if sound.volume > self.volume { 0.05 } else { 0.4 };
        ease(&mut self.volume, sound.volume, tau);
        let loud = (0.35 + 0.65 * self.level) * (0.85 + 0.15 * self.lift) * (K::Quiet.get() + (1.0 - K::Quiet.get()) * self.volume);
        ease(&mut self.energy, sound.bands.iter().sum::<f32>() / BANDS as f32, 0.6);
        ease(&mut self.balance, sound.balance, 0.3);
        ease(&mut self.tone[0], sound.tone[0], 0.8);
        ease(&mut self.tone[1], sound.tone[1], 0.8);

        // Hits. (Hard ones do more than soft ones.)
        if sound.beats > self.beats {
            self.struck = self.struck.max((0.15 + 0.95 * sound.beat_force * sound.beat_force) * loud * pulse * calmly(0.25, 1.1) * K::Kick.get());
        }
        self.beaten = if sound.beats != self.beats { 0.0 } else { self.beaten + dt };
        self.lasted += dt as f64;
        self.beats = sound.beats;
        let relaxed = speed.powf(-0.6);
        ease(&mut self.struck, 0.0, K::KickFades.get() * relaxed);
        let struck = self.struck;
        let kick_before = self.kick;
        ease(&mut self.kick, struck, calmly(0.05, 0.012));
        if sound.snaps > self.snaps {
            self.gleam = sound.snap_force * sound.snap_force * loud * calmly(0.2, 1.0);
        }
        if sound.snaps > self.snaps {
            self.snapped = (0.3 + 0.7 * sound.snap_force) * loud * calmly(0.0, 1.15) * if sound.snaps.is_multiple_of(2) { 1.0 } else { -1.0 };
        }
        self.snaps = sound.snaps;
        ease(&mut self.snapped, 0.0, K::SnareFades.get() * relaxed);
        let snapped = self.snapped;
        ease(&mut self.twist, snapped, 0.05);
        ease(&mut self.gleam, 0.0, 0.2 * relaxed);
        let gleam = self.gleam;
        ease(&mut self.gleaming, gleam, 0.02);
        if sound.ticks > self.ticks {
            self.frost = self.frost.max(0.8 * loud * calmly(0.2, 1.0));
        }
        self.ticks = sound.ticks;
        ease(&mut self.frost, 0.0, 0.12);

        // Waiting for the bass. (Music that never had a beat is not waiting for one.)
        let tension = if sound.beats > 0 { sound.tension } else { 0.0 };
        let tau = if tension > self.tension { 0.5 } else { 0.15 };
        ease(&mut self.tension, tension, tau);
        self.wave_age = (self.wave_age + dt).min(WAVE_LIFE);
        if sound.drops > self.waves {
            self.wave_age = 0.0;
        }
        self.waves = sound.drops;

        self.feel.advance(dt * speed, dt, sound);
        self.scenes.advance(dt, sound, fire);
        self.song.advance(dt, sound, |i| self.scenes.shown_at(i));
        let like = Like { fire, calm: self.song.calm(), pulse, wild: self.song.wild(), lasting: self.song.lasting() };
        self.turns.advance(dt, sound, like);
        let of = |extra: Extra| self.turns.of(extra);
        let much = Much { motes: of(Extra::Motes), figures: of(Extra::Figures), life: of(Extra::Life), wild: self.song.wild() };
        self.living.advance(dt, sound, much, loud, (speed, like.calm, self.song.period()));
        self.print.advance(dt, sound, Now { fire, calm: like.calm, dots: of(Extra::Pixels), letters: of(Extra::Letters), falls: of(Extra::Fall), seen: self.ways });
        ease(&mut self.stiff, (K::LineStiff.get() + 0.18 * smoothstep(0.4, 0.9, sound.steady) * pulse).min(1.0), 2.0);
        let (playing, tau) = if sound.volume > 0.02 { (1.0, 2.0) } else { (0.0, 1.2) };
        ease(&mut self.there, playing, tau);
        self.grown = (self.grown + if sound.volume > 0.02 { dt / K::Grows.get() } else { -dt / K::Forgets.get() }).clamp(0.0, 1.0);
        let peak = sound.fine.as_flattened().iter().fold(0.0f32, |a, &b| a.max(b));
        let far = smoothstep(0.55, 0.9, sound.volume * sound.level) * smoothstep(0.6, 0.95, peak) * (0.35 + 0.65 * fire);
        let tau = if far > self.pushed { 0.25 } else { 1.2 };
        ease(&mut self.pushed, far * K::Hue.get(), tau);
        self.run(dt, sound, loud);
        self.hush = self.song.hush(loud);
        self.rings.advance(dt, sound, loud, speed, self.hush, (fire, pulse));
        self.scope.advance(dt, sound, loud, self.song.period(), speed, fire);
        self.long.advance(dt, sound, loud, self.song.period());
        let (drive, scope) = (Drive { loud: sound.volume, fire, wild: self.song.wild(), kick: self.kick, speed, edge: sound.harsh.max(sound.rough) }, &self.scope);
        self.echoes.advance(dt, drive, &self.view, scope.line_out());
        self.overs.advance(dt, sound, like, self.kick);
        self.soup.advance(dt, (0.5 * self.volume + 0.8 * self.energy).min(1.0) * self.there, fire, self.kick, speed);
        if self.soup.live() {
            self.beings.advance(dt, sound, &self.view, self.finger, like.calm, speed);
        } else {
            self.beings.rest();
        }
        self.soup.feel(dt, sound, self.song.hard(), like.calm, fire, self.song.lasting());
        ease(&mut self.rough, sound.rough, 0.3);
        // Another part of the song: other colours next to these (a known part its own again), and
        // it comes from the other side.
        self.turned += dt;
        if sound.changes != self.changes && self.turned > K::Turn.get() {
            self.turning = true;
            (self.changes, self.turned) = (sound.changes, 0.0);
        }
        // (First it is heard what the part is like: a full, driving one has the strongest colour all over, a quiet one is on a quiet ground.)
        let full = sound.bands.iter().filter(|&&b| b > 0.15).count() as f32 / BANDS as f32;
        let tau = (0.4 * self.there_for).clamp(0.5, 5.0);
        ease(&mut self.much, 0.6 * fire + 0.4 * full * sound.volume, tau);
        self.there_for = if sound.volume > 0.02 { self.there_for + dt } else { 0.0 };
        let known = self.there_for > 5.0 && self.there_for - dt <= 5.0;
        if known || self.turning && self.turned > 5.0 {
            let filled = self.much > K::Filled.get() + if self.part == 1 { -0.04 } else { 0.04 };
            (self.part, self.turning) = (filled as u32, false);
            self.side_goal = (sound.tone[0] > 0.0) as u8 as f32;
        }
        ease(&mut self.side, self.side_goal, 3.0);
        // Out of the canvas; inwards too while something is coming or going, a little from the side
        // where the scene is.
        let sideways = 0.35 * self.scenes.how_much(Scene::Stream);
        let inwards = K::AirInwards.get() * smoothstep(0.2, 0.7, self.tension).max(smoothstep(0.35, 0.7, -sound.swell));
        // (Whatever else there is, the canvas goes on giving off the sound.)
        let goal = [1.0 - inwards - 0.5 * sideways * (1.0 - inwards), inwards, (1.0 - inwards) * sideways];
        for (now, goal) in self.from.iter_mut().zip(goal) {
            ease(now, goal, 1.5);
        }

        let before = self.now;
        self.now = GROUPS.map(|g| {
            let bands = &self.bands[g];
            loud * (0.6 * bands.iter().fold(0.0f32, |a, &b| a.max(b)) + 0.4 * bands.iter().sum::<f32>() / bands.len() as f32)
        });
        // (The hit itself comes sooner and sharper than the bass that follows it.)
        self.now[0] = (0.8 * self.now[0] + 0.65 * self.kick).min(1.1);
        let line_before = self.line_now;
        let glide = |now: f32, goal: f32, tau: f32| now + (goal - now) * (1.0 - (-dt / tau).exp());
        // (A melody that was not there starts where it is, not where it last was.)
        let start = if self.line_now[1] < 0.02 { sound.pitch } else { self.line_now[0] };
        self.line_now = [glide(start, sound.pitch, 0.12), glide(self.line_now[1], sound.clear, 0.1), 0.0, 0.0];
        self.keep(dt, before, line_before);
        self.finely = if self.moving() { 8.0 } else { (self.finely - dt).max(0.0) };
        self.shimmer = (self.shimmer + (dt * speed * self.feel.pace() * (0.4 + 1.8 * self.now[3] + 0.9 * self.kick)) as f64) % LAP;
        self.rays = (self.rays + (dt * speed * self.feel.pace() * (0.3 + 1.5 * self.now[2])) as f64) % LAP;
        self.flow += (dt * self.feel.pace() * speed * self.share() * calmly(0.35, 1.1) * (1.8 * self.energy + 1.4 * (self.kick + kick_before))) as f64;
        tune::drive(self.strong(sound));
    }

    /// How strong each of `tune::FOLLOWS` is now, 0..1.
    fn strong(&self, sound: &Sound) -> [f32; tune::FOLLOWS.len()] {
        let period = self.song.period().max(0.1);
        let wave = |long: f64| (0.5 - 0.5 * (self.lasted / long * std::f64::consts::TAU).cos()) as f32;
        let here = smoothstep(0.0, 0.2, self.there);
        [
            0.0, self.kick, self.gleaming, self.frost, self.now[0], self.now[1], self.now[2], self.now[3], self.volume * sound.level.max(0.5),
            self.song.fire() * here, self.song.calm() * here, self.song.wild(), self.tension, self.line_now[0] * smoothstep(0.05, 0.2, self.line_now[1]),
            (1.0 - self.beaten / period).max(0.0) * here, wave(4.0 * period as f64) * here, wave(20.0),
        ]
    }

    /// As if nothing had been heard yet, in the colours there are.
    pub(super) fn anew(&self) -> Pulse {
        Pulse { colours: self.colours.clone(), ways: self.ways, view: self.view, ..Pulse::default() }
    }

    /// To the song's other colours, now.
    pub(super) fn turn(&mut self) {
        (self.part, self.turning, self.turned) = (1 - self.part, false, 0.0);
        self.side_goal = 1.0 - self.side_goal;
    }

    /// From beat to beat (s).
    pub(super) fn period(&self) -> f32 {
        self.song.period()
    }

    pub(super) fn energetic(&self) -> f32 {
        self.song.fire()
    }

    /// Which song the player says is playing (`Ear::song`).
    pub(super) fn named(&mut self, song: u64) {
        self.odd = (song % 2) as u32;
        self.song.named(song);
    }

    /// The colours, from the drawing's and the cover's (and whether that leads).
    pub(super) fn tint(&mut self, dt: f32, from: (&[Swatch], &[Swatch], bool)) {
        let heard = self.there > 0.02;
        // (Without a sound only the drawing counts, as in the background itself.)
        let part = match K::Ground.get() as u8 {
            0 => self.part + self.odd,
            set => u32::from(set - 1),
        };
        let (from, part) = if heard { (from, part) } else { ((from.0, &[][..], false), 0) };
        self.colours.advance(dt, from, part, heard);
    }

    /// The ground and the inks as the interface has them (`crate::theme`).
    pub(super) fn theme(&self) -> crate::Source {
        self.colours.theme()
    }

    /// A light that runs along the canvas's border for each note struck.
    fn run(&mut self, dt: f32, sound: &Sound, loud: f32) {
        self.note_age += dt;
        for r in &mut self.runners {
            r[3] = (r[3] + dt * self.song.speed().powf(0.8)).min(RUN);
        }
        if sound.notes != self.notes && self.note_age > RUN_GAP {
            self.note_age = 0.0;
            let oldest = self.runners.iter_mut().max_by(|a, b| a[3].total_cmp(&b[3])).expect("some");
            // From where its pitch stands on the border: low below, high above; on the right when the tune goes up, on the left when down.
            let way = if sound.note >= self.last_note { 1.0 } else { -1.0 };
            self.last_note = sound.note;
            *oldest = [way * 0.5 * sound.note, way, K::RunnerInk.get() * loud, 0.0];
        }
        self.notes = sound.notes;
    }

    /// Keep what was heard on the way from `before` to now, at its own steady rate.
    fn keep(&mut self, dt: f32, before: [f32; 4], line_before: [f32; 4]) {
        let steps = dt * PAST_HZ;
        self.ring = (self.ring + steps / (2.5 * self.song.ring_wide())).fract();
        self.spec_since += dt * SPEC_HZ;
        while self.spec_since >= 1.0 {
            self.spec_since -= 1.0;
            self.spec.copy_within(..SPEC - 1, 1);
            let much = 0.4 + 0.6 * self.volume;
            self.spec[0] = self.fine.map(|b| b * much);
        }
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
        self.finely > 0.0
    }

    fn moving(&self) -> bool {
        let all = self.bands.iter().chain(&self.now).chain(self.past.iter().flatten()).chain([&self.kick, &self.struck, &self.gleaming, &self.frost, &self.energy, &self.tension, &self.snapped, &self.twist, &self.there]);
        self.wave_age < WAVE_LIFE || self.feel.live() || self.rings.live() || self.scope.live() || self.echoes.live() || self.soup.live() || self.overs.live() || self.long.live() || self.living.live() || self.scenes.live() || all.into_iter().any(|&b| b.abs() > STILL)
    }

    #[cfg(test)]
    pub(super) fn hold_scene(&mut self, i: usize) {
        self.scenes.hold(i);
    }

    /// Only this of `over::Over` (or `Shock`), whatever plays.
    #[cfg(test)]
    pub(super) fn hold_over(&mut self, name: &str) {
        self.overs.hold(name);
    }

    #[cfg(test)]
    pub(super) fn hold_extra(&mut self, name: &str) {
        self.turns.hold(name);
    }

    #[cfg(test)]
    pub(super) fn hold_dots(&mut self, kind: u8) {
        self.print.hold(kind);
    }

    #[cfg(test)]
    pub(super) fn hold_rip(&mut self, rip: u32, age: f32) {
        self.print.hold_rip(rip, age);
    }

    #[cfg(test)]
    pub(super) fn scenes_shown(&self) -> String {
        format!("{}| {}{}| {} {:?}", self.scenes.shown(), self.turns.named(), self.print.named(), self.scenes.scores(), self.song)
    }

    /// What is heard and what comes of it, for who tunes it (`tune::tell`).
    pub(super) fn told(&self, sound: &Sound) -> tune::Heard {
        if self.there < 0.02 {
            return tune::Heard::default();
        }
        let (fire, calm, wild) = (self.song.fire(), self.song.calm(), self.song.wild());
        let of = |group: usize| sound.bands[GROUPS[group].clone()].iter().fold(0.0f32, |a, &b| a.max(b));
        let levels = [sound.volume, fire, calm, wild, sound.punch, sound.harsh, sound.bright, sound.clear, sound.steady, self.tension, of(0), of(1), of(2), of(3), sound.wide];
        let levels = tune::LEVELS.iter().zip(levels).map(|(l, v)| (l.0, v.clamp(0.0, 1.0))).collect();
        tune::Heard { bpm: 60.0 / self.song.period().max(0.1), levels, scenes: self.scenes.told(), effects: self.turns.told() }
    }

    pub(super) fn leading(&self) -> String {
        self.scenes.leading()
    }

    pub(super) fn flow(&self) -> f64 {
        self.flow
    }

    /// Whether the song's strongest colour is the ground now.
    #[cfg(test)]
    fn filled(&self) -> bool {
        (self.part + self.odd) % 2 == 1
    }

    /// How much is playing, 0..1.
    fn presence(&self) -> f32 {
        (4.0 * self.energy).min(1.0)
    }

    fn share(&self) -> f32 {
        K::Strength.get() * (0.68 + 0.42 * self.song.fire()) * (1.0 - K::Drawing.get() * self.calm)
    }

    /// Put the motion into a frame's uniforms.
    pub(super) fn apply(&self, u: &mut Uniforms) {
        if !self.live() {
            return;
        }
        let share = self.share();
        let kick = self.soup.swell() * share; // (what is large goes with the beat, not with each kick)
        let mut by_size: [usize; BLOBS] = std::array::from_fn(|i| i);
        by_size.sort_by(|&a, &b| u.blob[b][2].total_cmp(&u.blob[a][2]));
        // (The others swell along with the loudest a little, or they would squeeze a silent one out;
        // and no blob keeps a sharp middle, which would poke through its neighbours as a speck.)
        let soft = 0.2 * (3.0 * self.presence()).min(1.0) * share.min(1.0);
        let along = 0.6 * self.bands.iter().fold(0.0f32, |a, &b| a.max(b)) * share;
        let mood = self.feel.valence * self.presence() * share.min(1.0);
        for (rank, i) in by_size.into_iter().enumerate() {
            let own = &self.bands[rank * BANDS / BLOBS..(rank + 1) * BANDS / BLOBS];
            let band = own.iter().fold(0.0f32, |a, &b| a.max(b)) * share;
            let blob = &mut u.blob[i];
            blob[3] = soft;
            blob[0] += 0.12 * self.balance * band;
            blob[2] *= 1.0 + K::Swell.get() * band.max(along) + 0.15 * kick;
            let colour = &mut u.pal[i];
            self.colours.settle(colour, self.there);
            // Major is a touch lighter, minor darker (paper hardly: grey is not a mood).
            colour[0] += mood * if mood > 0.0 { 0.03 * (1.0 - colour[0]) } else { 0.03 * colour[0] * (1.0 - smoothstep(0.7, 0.95, colour[0])) };
        }
        // Waiting for the bass, the colours drain.
        self.colours.settle(&mut u.base, self.there);
        let drained = 1.0 - K::Drains.get() * self.tension * share.min(1.0);
        for c in u.pal.iter_mut().chain([&mut u.base]) {
            c[1] *= drained;
            c[2] *= drained;
        }
        // A ground of one colour is flat: no light and shade in it, and it goes right up to the canvas.
        let flat = self.colours.flat() * self.there;
        u.b[1] *= 1.0 + 0.15 * self.energy * share + 0.08 * kick; // the warp
        u.b[2] = (u.b[2] + 0.2 * self.now[3] * share) * (1.0 - 0.8 * flat); // the seams where blobs meet
        u.b[3] *= 1.0 - 0.8 * flat;
        u.e[0] *= 1.0 - (0.25 + 0.55 * flat) * self.there; // how far the border's colours go on
        u.glow[0] *= self.living.floats() * (1.0 + (K::Shadow.get() - 1.0) * self.there); // its shadow
        u.glow[1] *= 1.0 + 0.2 * kick; // the canvas's glow
        u.sound = self.heard(u, share);
    }

    /// What sound.wgsl draws from.
    fn heard(&self, u: &Uniforms, share: f32) -> Heard {
        let window = u.a[0] * u.c[0];
        let [w, h] = [window, u.a[1] * u.c[1]].map(|v| v.max(1.0));
        let (size, span) = self.view.size();
        // Swells cross about a third of the window a second, less in a slow song.
        let pace = self.song.speed().powf(0.8);
        let speed = K::AirSpeed.get() * size * pace;
        let light = u.pal.iter().map(|c| c[0]).sum::<f32>() / BLOBS as f32;
        // The canvas's middle in the world (`world` in backdrop.wgsl).
        let middle = [(u.d[2] - u.d[0]) * u.c[2], (u.d[3] - u.d[1]) * u.c[2]];
        let left = 1.0 - self.wave_age / WAVE_LIFE;
        let rings = ringing(&std::array::from_fn(|i| if i == 0 { self.now[0] } else { self.past[i - 1][0] }));
        let mut past = softened(&self.past);
        for (p, ring) in past.iter_mut().zip(&rings[1..]) {
            p[0] = *ring;
        }
        let [tail, echo, after, near] = self.room;
        let paper = smoothstep(0.66, 0.88, light);
        let fire = self.song.fire();
        let (print, [fell, shade], mut rip) = self.print.drawn([u.d[2], u.d[3]]);
        rip[3] = self.turns.of(Extra::Letters);
        // (Dots and cells are part of the picture round the canvas: they get smaller with it, down to what can still be seen.)
        let nigh = span / 0.45;
        let (dot, cell) = (K::DotSize.get() * nigh.clamp(0.44, 1.0), w.max(h) / 44.0 * nigh.clamp(0.25, 1.0) * K::CellSize.get());
        let mut heard = Heard {
            // (Gone a third of the window out; a hall carries it further.)
            how: [share, PAST_HZ / speed, self.since, K::AirFar.get() * (1.0 + K::AirHall.get() * tail) * size],
            from: [self.side * window, self.from[0], self.from[1], self.from[2]],
            middle: [middle[0], middle[1], size, paper],
            now: [rings[0], self.now[1], self.now[2], self.now[3]],
            time: [self.feel.drift(), self.gleaming, self.frost, self.wave_age * 0.7 * size],
            // (The lamp goes round slowly, never far from the upper left.)
            mood: [left * left * smoothstep(0.0, 0.1, self.wave_age) * fire, self.volume * self.level, self.ring, K::GlassLamp.get() + 0.5 * (self.feel.drift() * 0.1).sin()],
            bands: fours(&self.bands),
            pan: fours(&self.pan),
            notes: std::array::from_fn(|i| std::array::from_fn(|j| self.feel.notes[i * 4 + j])),
            scenes: self.scenes.drawn(self.song.hard()),
            built: self.song.built(),
            hit: [self.kick, self.colours.flat() * self.there, SPEC_HZ / (0.25 * size * pace), self.spec_since],
            air: [self.twist, self.balance, self.shimmer as f32, self.rays as f32],
            runners: self.runners.map(|[from, way, strength, age]| {
                let left = 1.0 - age / RUN;
                [from + way * K::RunnerFar.get() * (1.0 - left * left), way, strength * left * smoothstep(0.0, 0.06, age) * self.turns.of(Extra::Runners), 0.0]
            }),
            fine: fours(&rounded(&self.fine)),
            apart: fours(&self.apart),
            room: [tail, echo, after * SPEC_HZ, near],
            sides: self.sides,
            phases: fours(&self.phases),
            rings: [[0.0; 4]; RINGS],
            ages: [[0.0; 4]; RINGS / 4],
            spec: std::array::from_fn(|i| fours(&rounded(&self.spec[i]))),
            past,
            line: softened(&self.line),
            scope: [0.0; 4],
            turn: [0.0; 4],
            wave: [[[0.0; 4]; WAVE / 4]; 2],
            groove: [[0.0; 4]; GROOVE / 4],
            shapes: [[[0.0; 4]; 16]; RINGS],
            long: [[[0.0; 4]; 2]; 12],
            figure: { let [had, has, way, _] = self.song.figure(); [had, has, way, stage::view()] },
            bent: self.song.bent(),
            // (Colours part a hair, and only where there is much energy.)
            fire: [fire, K::Apart.get() * fire * fire * (0.35 + 0.65 * self.volume * self.level.max(self.kick)), self.turns.of(Extra::Pixels), self.turns.of(Extra::Tongues)],
            inks: self.colours.inks(),
            living: [0.0; 4],
            storm: [0.0; 4],
            plate: [0.0; 4],
            stiff: [self.stiff, dot, cell, (self.beats % 64) as f32],
            print,
            cut: [self.turns.of(Extra::Sort), fell, self.turns.of(Extra::Poster), shade],
            rip,
            font: self.print.font(),
            grown: [smoothstep(0.1, 1.0, self.grown), self.pushed, 0.0, self.print.age()],
            motes: [[0.0; 4]; MOTES],
            cells: [[0; 4]; CELLS / 16],
            fluid: self.soup.drawn(share.min(1.0)),
            panes: self.soup.panes(),
            layers: self.soup.layers(self.beings.breath()),
            beings: self.beings.drawn(),
            nerves: self.beings.nerves(),
            over: [[0.0; 4]; 2],
            echoes: [[0.0; 4]; LINES],
            lines: [[[0; 4]; POINTS / 8]; LINES],
            tune: tune::fours(),
        };
        self.scope.draw(&mut heard);
        self.echoes.draw(&mut heard);
        self.overs.draw(&mut heard);
        self.living.draw(&mut heard);
        heard.turn[3] = self.hush;
        heard.scope[3] *= self.turns.of(Extra::Spiral);
        self.rings.draw(size, &mut heard);
        self.long.draw(self.turns.of(Extra::Petals), self.song.period(), self.rough, &mut heard);
        heard
    }
}

/// The effects and the scenes by name, as they are numbered.
#[cfg(test)]
pub(super) fn effects() -> Vec<String> {
    Turns::names().map(String::from).to_vec()
}

#[cfg(test)]
pub(super) fn scenes() -> Vec<String> {
    Scenes::names().to_vec()
}

/// What is left of a light `x` of its lifetimes after it was given off. With `hush` it is dim much
/// sooner, but not gone: a faint rest stays longer than the light would have.
fn dimmed(x: f32, hush: f32) -> f32 {
    let quiet = 0.82 * (-3.2 * x).exp() + 0.18 * (-0.6 * x).exp();
    (-x).exp() * (1.0 - hush) + quiet * hush
}

/// The bass as rings: what stands out of the half second around it, so that every hit is a ring of
/// its own, however full the music is.
fn ringing(bass: &[f32; PAST + 1]) -> [f32; PAST + 1] {
    const WIDE: usize = 16;
    let mut sum: f32 = bass[..=WIDE].iter().sum();
    let mut many = WIDE + 1;
    std::array::from_fn(|i| {
        if i > 0 {
            if i + WIDE <= PAST {
                sum += bass[i + WIDE];
                many += 1;
            }
            if i > WIDE {
                sum -= bass[i - WIDE - 1];
                many -= 1;
            }
        }
        (1.55 * (bass[i] - 0.6 * sum / many as f32)).clamp(0.0, 1.1)
    })
}

/// Numbers as the shader takes them.
fn fours<const N: usize, const M: usize>(all: &[f32; N]) -> [[f32; 4]; M] {
    const { assert!(N == M * 4) };
    std::array::from_fn(|i| std::array::from_fn(|j| all[i * 4 + j]))
}

/// A moment's pitches as hills, without corners between them.
fn rounded(bands: &[f32; FINE]) -> [f32; FINE] {
    std::array::from_fn(|i| 0.25 * bands[i.saturating_sub(1)] + 0.5 * bands[i] + 0.25 * bands[(i + 1).min(FINE - 1)])
}

/// What was heard without its corners: a hit runs through the glass as a swell, not as an edge.
fn softened(past: &[[f32; 4]; PAST]) -> [[f32; 4]; PAST] {
    const BELL: [f32; 3] = [0.5, 0.2, 0.05];
    std::array::from_fn(|i| {
        std::array::from_fn(|c| {
            let at = |j: usize| past[j.min(PAST - 1)][c];
            BELL[0] * past[i][c] + (1..BELL.len()).map(|k| BELL[k] * (at(i + k) + at(i.saturating_sub(k)))).sum::<f32>()
        })
    })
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
        pulse.advance(0.01, &Sound::default(), false);
        assert!(!pulse.live() && same(&pulse) && pulse.flow() == 0.0);
        for _ in 0..100 {
            pulse.advance(0.01, &loud(), false);
        }
        assert!(pulse.live() && !same(&pulse) && pulse.flow() > 0.0);
        for _ in 0..1000 {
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
            let grown = |i: usize| u.blob[i][2] / frame().blob[i][2] - 1.0;
            assert!(grown(0) < 0.7 * grown(BLOBS - 1));
            grown(BLOBS - 1)
        };
        assert!(growth(false) > 0.3);
        assert!(growth(true) < growth(false) * 0.5);
    }

    /// A held note is a wide ring, a short one a thin ring, wherever they have got to.
    #[test]
    fn rings_are_as_long_as_the_sound() {
        let wide = |held: i32| {
            let mut pulse = Pulse::default();
            // (The passage is loud before the note, as in a song.)
            for i in -480..240 {
                let on = (0..held).contains(&i) as u8 as f32;
                pulse.advance(1.0 / 240.0, &Sound { bands: [on; BANDS], level: 1.0, volume: 0.9, punch: 1.0, rush: 12.0, frenzy: 0.8, ..Sound::default() }, false);
            }
            pulse.past.iter().filter(|p| p[0] > 0.3).count() as f32 / PAST_HZ
        };
        let (short, long) = (wide(24), wide(168));
        assert!((long - short - 0.6).abs() < 0.06, "0.6 s apart: {short} {long}");
    }

    #[test]
    fn a_hard_hit_in_a_loud_passage_does_more() {
        let kick = |beat_force, level| {
            let mut pulse = Pulse::default();
            for i in 0..104 {
                pulse.advance(0.01, &Sound { level, volume: 0.9, beat_force, beats: (i >= 100) as u32, ..Sound::default() }, false);
            }
            pulse.kick
        };
        assert!(kick(1.0, 1.0) > 1.8 * kick(0.3, 1.0) && kick(1.0, 1.0) > 1.5 * kick(1.0, 0.4));
    }

    /// The same at any display rate.
    #[test]
    fn motion_does_not_depend_on_the_frame_rate() {
        let run = |hz: usize| {
            let mut pulse = Pulse::default();
            for _ in 0..hz {
                pulse.advance(1.0 / hz as f32, &loud(), false);
            }
            (pulse.energy, pulse.flow())
        };
        let (slow, fast) = (run(60), run(240));
        assert!((slow.0 - fast.0).abs() < 0.01 && (slow.1 / fast.1 - 1.0).abs() < 0.05, "{slow:?} {fast:?}");
    }

    /// What the background does over a sound, a line a second: the effects there are (`Turns`), the leading scene, the part's colours.
    fn done(sounds: &[Sound]) -> (Vec<(Vec<&'static str>, String, bool)>, [f32; 3], Vec<Vec<f32>>) {
        let mut pulse = Pulse { ways: 255, ..Pulse::default() };
        let mut all = Vec::new();
        let mut like = [0.0; 3];
        let mut plain = Vec::new();
        for (i, sound) in sounds.iter().enumerate() {
            pulse.advance(inku_audio::testing::EVERY as f32, sound, false);
            if i % 94 == 93 {
                all.push((pulse.turns.there(), pulse.scenes.leading(), pulse.filled()));
                plain.push(pulse.turns.plain().into_iter().chain(pulse.scenes.plain()).chain([pulse.much]).collect());
            }
            let n = (i + 1) as f32;
            for (mean, now) in like.iter_mut().zip([pulse.song.fire(), pulse.song.calm(), pulse.song.wild()]) {
                *mean += (now - *mean) / n;
            }
        }
        (all, like, plain)
    }

    /// Run by hand (`inku_audio::testing::each_real`): what real songs bring, how energetic they are taken for, and whether they bring the same when one
    /// starts to listen 21.3 s later, or from a quieter, noisy copy.
    #[test]
    #[ignore = "needs songs"]
    fn real_songs() {
        use inku_audio::testing::{EVERY, each_real, heard};
        let of = |song: inku_audio::testing::Real| {
            let whole = heard(song.frames.iter().copied());
            let from = 2000usize;
            let late = heard(song.frames[(from as f64 * EVERY * 48000.0) as usize..].iter().copied());
            let mut seed = 5u32;
            let mut noise = || { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); seed as i32 as f32 / i32::MAX as f32 * 0.0006 };
            let copy = heard(song.frames.iter().map(|(l, r)| (l * 0.4 + noise(), r * 0.4 + noise())));
            let (a, like, plain) = done(&whole);
            let (b, _, _) = done(&late);
            let (c, _, _) = done(&copy);
            // (The same: of all the effects either has, those both have. From 25 s into the later one.)
            let same = |x: &[(Vec<&'static str>, String, bool)], y: &[(Vec<&'static str>, String, bool)]| {
                let near = |all: &[(Vec<&'static str>, String, bool)], i: usize, e: &'static str| all[i.saturating_sub(2)..(i + 3).min(all.len())].iter().any(|t| t.0.contains(&e));
                let (mut both, mut any, mut scene, mut ground, n) = (0.0, 0.0, 0.0, 0.0, x.len().min(y.len()));
                for i in 25..n {
                    let shared = x[i].0.iter().filter(|e| near(y, i, e)).count() + y[i].0.iter().filter(|e| near(x, i, e)).count();
                    let all = x[i].0.len() + y[i].0.len();
                    (both, any) = if all == 0 { (both + 1.0, any + 1.0) } else { (both + shared as f32 / all as f32, any + 1.0) };
                    scene += (x[i].1 == y[i].1) as u8 as f32;
                    ground += (x[i].2 == y[i].2) as u8 as f32;
                }
                [both / any, scene / any, ground / any].map(|v: f32| if v.is_finite() { v } else { 1.0 })
            };
            let skip = (from as f64 / 94.0).round() as usize;
            let (late, copy) = (same(&a[skip.min(a.len())..], &b), same(&a, &c));
            let mut line = String::new();
            let mut last: Option<&(Vec<&'static str>, String, bool)> = None;
            for (i, now) in a.iter().enumerate() {
                if last.is_none_or(|l| l.0 != now.0 || l.1 != now.1 || l.2 != now.2) {
                    line += &format!("{i}:{}{}/{} ", now.0.join("+"), if now.2 { "*" } else { "" }, now.1);
                }
                last = Some(now);
            }
            println!("REAL {:28} fire {:.2} calm {:.2} wild {:.2} | same later {:3.0}% scene {:3.0}% ground {:3.0}%, in a copy {:3.0}% {:3.0}% {:3.0}% | {} | {line}", song.name, like[0], like[1], like[2], late[0] * 100.0, late[1] * 100.0, late[2] * 100.0, copy[0] * 100.0, copy[1] * 100.0, copy[2] * 100.0, song.feel);
            let mut count = std::collections::BTreeMap::new();
            a.iter().flat_map(|t| &t.0).for_each(|e| *count.entry(*e).or_insert(0usize) += 1);
            (late, copy, count, a.len(), a.iter().filter(|t| t.0.is_empty()).count(), like[0], song.feel, plain, a.iter().map(|t| t.1.clone()).collect::<Vec<_>>(), a.iter().filter(|t| t.2).count())
        };
        let all = each_real(of);
        let n = all.len() as f32;
        let mean = |f: &dyn Fn(&([f32; 3], [f32; 3])) -> f32| all.iter().map(|a| f(&(a.0, a.1))).sum::<f32>() / n * 100.0;
        println!("REALS same later {:.0}% scene {:.0}% ground {:.0}%, in a copy {:.0}% {:.0}% {:.0}%", mean(&|a| a.0[0]), mean(&|a| a.0[1]), mean(&|a| a.0[2]), mean(&|a| a.1[0]), mean(&|a| a.1[1]), mean(&|a| a.1[2]));
        let seconds: usize = all.iter().map(|a| a.3).sum();
        for e in Turns::names() {
            let (there, songs) = all.iter().filter_map(|a| a.2.get(e)).fold((0, 0), |(t, s), c| (t + c, s + 1));
            println!("REALS {e:10} {:4.1}% of the time, in {songs} songs", there as f32 / seconds as f32 * 100.0);
        }
        for e in ["Stream", "Reeds", "Aurora", "Drops", "Bloom"] {
            let of = |a: &Vec<String>| a.iter().filter(|s| *s == e).count();
            println!("REALS {e:10} {:4.1}% of the time, leads in {} songs", all.iter().map(|a| of(&a.8)).sum::<usize>() as f32 / seconds as f32 * 100.0, all.iter().filter(|a| of(&a.8) > 20).count());
        }
        println!("REALS strongest colour all over {:.1}%", all.iter().map(|a| a.9).sum::<usize>() as f32 / seconds as f32 * 100.0);
        if let Ok(to) = std::env::var("INKU_SCORES") {
            let lines: String = all.iter().flat_map(|a| a.7.iter().skip(8)).map(|v| v.iter().map(|x| format!("{x:.3}\t")).collect::<String>() + "\n").collect();
            std::fs::write(to, lines).expect("written");
        }
        println!("REALS none of them {:.1}%", all.iter().map(|a| a.4).sum::<usize>() as f32 / seconds as f32 * 100.0);
        // (Who wrote them calls some calm and some aggressive or intense: how often one of these is taken for more energetic than one of those.)
        let fires = |words: &[&str]| all.iter().filter(|a| words.iter().any(|w| a.6.contains(w))).map(|a| a.5).collect::<Vec<_>>();
        let (calm, wild) = (fires(&["Calming", "Relaxed"]), fires(&["Aggressive", "Intense"]));
        let right = calm.iter().flat_map(|c| wild.iter().map(move |w| (w > c) as u8 as f32)).sum::<f32>() / (calm.len() * wild.len()).max(1) as f32;
        println!("REALS calm and intense told apart {:.1}%", right * 100.0);
    }
}
