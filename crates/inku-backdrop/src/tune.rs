//! Every number of the music background that can be set by hand, live (Settings > "Tune background"; the panel is
//! `dock/tuning.rs`): one table, `K`, that the code, the shaders, the panel and the file all go by. `K::Glass.get()` in Rust;
//! in WGSL `tune(K_GLASS_BEND)`, named after its key. The defaults here are the background as it is shipped.
//!
//! A knob can also go with what is heard (`Link`): `drive` moves it by that each frame. Parts of the picture can be left out,
//! one effect or another tuning looked at for a while (`hide`, `solo`, `peek`, `look_at`): none of that is stored.
//!
//! Kept in `~/.local/share/inku/music-background.conf` (`settings_store`): only what differs from the defaults. To make
//! somebody's tuning the new base, put the numbers of that file into the table. Tunings kept by name are beside it in `tunings/`.
//!
//! Another knob = a line in the table and its use. Effects and scenes have three in a row each, in the order of
//! `turns::Extra` and `scenes::Scene` (`of_effect`, `of_scene`).

use inku_settings::store::Store;
use std::cell::{Cell, RefCell};
use std::fmt::Write;
use std::path::PathBuf;
use std::time::Duration;

pub struct Knob {
    pub group: &'static str,
    pub key: &'static str,
    pub name: &'static str,
    pub tip: &'static str,
    pub default: f32,
    pub from: f32,
    pub to: f32,
    /// Not a number but one of these (0 = the first).
    pub choices: &'static [&'static str],
}

const fn knob(key: &'static str, name: &'static str, default: f32, from: f32, to: f32, tip: &'static str) -> Knob {
    Knob { group: "", key, name, tip, default, from, to, choices: &[] }
}

const fn choice(key: &'static str, name: &'static str, choices: &'static [&'static str], tip: &'static str) -> Knob {
    Knob { group: "", key, name, tip, default: 0.0, from: 0.0, to: (choices.len() - 1) as f32, choices }
}

const AUTO: &[&str] = &["Auto", "Off", "On"];
/// What a choice of `AUTO` says.
pub(super) const OFF: f32 = 1.0;
pub(super) const ON: f32 = 2.0;

macro_rules! knobs {
    ($($group:literal { $($id:ident = $knob:expr;)* })*) => {
        #[derive(Clone, Copy, Debug, PartialEq)]
        #[repr(usize)]
        #[allow(dead_code)] // (some are only used by the shaders, by their key)
        pub enum K { $($($id,)*)* }

        pub const KNOBS: &[Knob] = &[$($(Knob { group: $group, ..$knob },)*)*];

        #[cfg(test)]
        const IDS: &[&str] = &[$($(stringify!($id),)*)*];
    };
}

knobs! {
    "Overall" {
        Strength = knob("all.strength", "Strength", 1.05, 0.0, 2.5, "How strongly all of it moves and shines");
        Speed = knob("all.speed", "Speed", 1.0, 0.2, 3.0, "How fast everything goes, times what the song asks for");
        Fire = knob("all.fire", "Energy", 1.0, 0.0, 2.0, "How energetic songs are taken to be: more = chill songs act like angry ones");
        Rise = knob("all.rise", "Rise time", 1.0, 0.2, 6.0, "How long loudness takes to show, times the usual");
        Fall = knob("all.fall", "Fall time", 1.0, 0.2, 6.0, "How long it takes to sink again, times the usual");
        Kick = knob("all.kick", "Kick force", 1.0, 0.0, 3.0, "How hard a beat pushes everything");
        Swell = knob("all.swell", "Blobs swell", 0.5, 0.0, 2.0, "How much the background's blobs grow with their pitch range");
        Grows = knob("all.grows", "Builds up over (s)", 110.0, 5.0, 400.0, "Music has to go on this long for what is subtle to show at its strongest");
        Forgets = knob("all.forgets", "Forgets within (s)", 8.0, 1.0, 60.0, "That is gone so long after the music");
        Far = knob("all.far", "Drawn out to", 0.24, 0.05, 1.0, "How far from the canvas things are drawn strongly (share of the window)");
        Dither = knob("all.dither", "Smooth gradients", 1.0, 0.0, 1.0, "Fine noise under one colour step that hides the screen's own bands. 0 = off");
        KickFades = knob("all.kick_fades", "Kick fades (s)", 0.16, 0.02, 2.0, "How soon the push of a kick is gone");
        SnareFades = knob("all.snare_fades", "Snare fades (s)", 0.22, 0.02, 2.0, "How soon the twist of a snare is gone");
        Calms = knob("all.calms", "Calm slows down", 1.0, 0.0, 2.0, "How much slower everything goes in calm music. 0 = the beat alone sets the pace");
        Quiet = knob("all.quiet", "Quiet music shows", 0.35, 0.0, 1.0, "How much there is of it all in music that is hardly heard. 1 = as in loud music");
        Drawing = knob("all.drawing", "Steps back while drawing", 0.65, 0.0, 1.0, "How much calmer it all gets during a stroke");
        Zooms = knob("all.zooms", "Goes with the zoom", 0.8, 0.0, 1.0, "1 = everything keeps its place on the drawing as you zoom, 0 = it stays as large on the screen");
        Rounds = knob("all.rounds", "Rounds off within", 0.06, 0.02, 1.0, "How far from the canvas (share of the window) what goes round it keeps the canvas's shape; further out it is a circle");
        Floats = knob("all.floats", "Canvas floats", 0.45, 0.0, 3.0, "How much wider the canvas's shadow gets as calm music swells");
    }
    "Colours" {
        Ground = choice("colour.ground", "Background colour", &["Auto", "Quiet", "Strong"], "Auto: a full, driving part of a song has the strongest colour all over, others a quiet one");
        Filled = knob("colour.filled", "Strong from", 0.55, 0.0, 1.0, "How full a part has to be for the strongest colour (Auto)");
        Turn = knob("colour.turn", "Turns no sooner than (s)", 14.0, 1.0, 90.0, "The least time between two changes of colours");
        InkGlide = knob("colour.ink_glide", "Inks change over (s)", 2.0, 0.1, 15.0, "How slowly the drawn colours change");
        GroundGlide = knob("colour.ground_glide", "Background changes over (s)", 3.5, 0.1, 20.0, "How slowly the background colour changes");
        InkBass = knob("colour.ink_bass", "Bass colour opacity", 0.80, 0.0, 1.0, "The most the bass's colour covers");
        InkVoice = knob("colour.ink_voice", "Voice colour opacity", 0.70, 0.0, 1.0, "The most the voice's colour covers");
        Hue = knob("colour.hue", "Pitch turns hue", 1.0, 0.0, 3.0, "How much loud pitches turn the hue where they stand");
        Apart = knob("colour.apart", "Colours part", 0.20, 0.0, 1.5, "Chromatic aberration in energetic music: rings, line and light together");
        ApartWaves = knob("colour.apart_waves", "Colours part in waves", 0.021, 0.0, 0.12, "How far they part where a wave passes (share of the window)");
        Deepness = knob("colour.glow", "Light lifts the dark", 0.10, 0.0, 0.5, "How much light brightens a dark background");
        Contrast = knob("colour.contrast", "Least contrast", 0.22, 0.02, 0.6, "A drawn colour closer than this to the background is made lighter or darker");
        Rich = knob("colour.rich", "Counts as a colour from", 0.045, 0.005, 0.2, "How colourful something has to be in the picture to be used. Lower = greyer ones too");
        Strong = knob("colour.strong", "Fills the background from", 0.09, 0.02, 0.3, "How colourful a colour has to be to fill the whole background");
        Covers = knob("colour.covers", "One colour all over", 1.0, 0.0, 1.0, "How far the soft blobs give way to the one background colour. 0 = the plain background");
        Drains = knob("colour.drains", "Drains before a drop", 0.25, 0.0, 1.0, "How grey the background gets while the music waits for its bass");
        Shadow = knob("colour.shadow", "Canvas shadow size", 1.0, 0.1, 4.0, "How wide the shade round the canvas is while music plays");
    }
    "Light in the air" {
        AirRing = knob("air.ring", "Bass waves", 0.22, 0.0, 1.0, "Light of the waves the bass sends out");
        AirMids = knob("air.mids", "Low mids", 0.06, 0.0, 0.6, "Light of the low mids");
        AirVoice = knob("air.voice", "Voice", 0.05, 0.0, 0.6, "Light of the voice");
        AirCrest = knob("air.crest", "Ripple crests", 0.10, 0.0, 0.8, "Light on top of the ripples");
        AirDrop = knob("air.drop", "Drop wave", 1.0, 0.0, 4.0, "The wide wave when the bass comes back");
        AirSharp = knob("air.sharp", "Sharpness", 1.6, 0.5, 5.0, "How thin the bass waves are");
        AirSpeed = knob("air.speed", "Travel speed", 0.36, 0.05, 1.5, "How much of the window a wave crosses a second");
        AirFar = knob("air.far", "Reach", 0.24, 0.03, 1.2, "How far waves carry (share of the window)");
        AirInwards = knob("air.inwards", "Runs inwards", 0.7, 0.0, 1.0, "How much of the waves comes from the window's border while the music waits for its bass or dies away");
        AirShape = knob("air.shape", "Outline by pitch", 0.018, 0.0, 0.12, "How far a wave's outline is pushed out where a pitch was loud");
        AirHall = knob("air.hall", "Hall carries further", 0.92, 0.0, 4.0, "How much further waves get in music with reverb");
    }
    "Movement" {
        BendBass = knob("bend.bass", "Bass bends", 85.0, 0.0, 400.0, "How much a passing bass wave bends the picture");
        BendKick = knob("bend.kick", "Kick pushes", 0.09, 0.0, 0.5, "How far a kick pushes the picture out");
        BendHeld = knob("bend.held", "Held kick pushes", 0.10, 0.0, 0.5, "How far the rest of a kick holds it there");
        BendSnap = knob("bend.snap", "Snare twists", 70.0, 0.0, 400.0, "How far a snare twists the picture round the canvas (px)");
        BendVoice = knob("bend.voice", "Voice sways", 26.0, 0.0, 200.0, "How far the voice sways the picture (px)");
        Ripples = knob("bend.ripples", "Ripples", 1.0, 0.0, 4.0, "How far every pitch ripples the picture");
        Figure = knob("bend.figure", "Song's outline", 0.26, 0.0, 1.0, "How far waves open into the song's own lobed outline");
        BendNear = knob("bend.near", "Near and far", 0.025, 0.0, 0.2, "How much a near sound swells the picture towards you, and a far one draws it back");
        BendSweep = knob("bend.sweep", "Sweeps lift", 0.01, 0.0, 0.1, "How far a sound that gets brighter lifts the picture");
        RippleHigh = knob("ripple.high", "Ripples: height", 0.017, 0.0, 0.1, "How high the wave of one pitch is");
        RippleLong = knob("ripple.long", "Ripples: length", 0.3, 0.03, 1.5, "How long the lowest pitch's waves are (share of the window)");
        RippleShort = knob("ripple.short", "Ripples: fineness", 0.11, 0.02, 1.0, "How long the highest pitch's are next to those: lower = finer");
        RippleSpeed = knob("ripple.speed", "Ripples: speed", 1.0, 0.0, 5.0, "How fast they run");
        RippleFar = knob("ripple.far", "Ripples: reach", 1.1, 0.1, 6.0, "How far from the canvas they go");
    }
    "Rings of hits" {
        Rings = knob("ring.amount", "Amount", 1.0, 0.0, 3.0, "How strong the rings are");
        RingSoft = knob("ring.soft", "Soft or clean", 0.0, -1.0, 1.0, "-1 = always clean cuts, 0 = as the music is, 1 = always soft and wobbly");
        RingGap = knob("ring.gap", "Least time between (s)", 0.24, 0.02, 2.0, "Fewer rings, or more");
        RingKickFar = knob("ring.kick_far", "Kick: reach", 0.34, 0.05, 1.2, "How far a kick's ring gets (share of the window)");
        RingKickLife = knob("ring.kick_life", "Kick: life (s)", 0.25, 0.03, 2.0, "How soon a kick's ring slows down and fades");
        RingSnareFar = knob("ring.snare_far", "Snare: reach", 0.27, 0.05, 1.2, "How far a snare's ring gets");
        RingSnareLife = knob("ring.snare_life", "Snare: life (s)", 0.20, 0.03, 2.0, "How soon a snare's ring fades");
        RingFront = knob("ring.front", "Soft: outline", 1.6, 0.0, 5.0, "Brightness of a soft ring's outline");
        RingHalo = knob("ring.halo", "Soft: glow", 0.30, 0.0, 2.0, "Brightness of the glow behind it");
        RingWide = knob("ring.wide", "Soft: width", 1.0, 0.2, 5.0, "How wide its outline is");
        RingWobble = knob("ring.wobble", "Soft: wobble", 0.024, 0.0, 0.15, "How far the sound's shape swings it");
        RingClean = knob("ring.clean", "Clean: brightness", 2.0, 0.0, 6.0, "Brightness of a clean ring");
        RingCleanWobble = knob("ring.clean_wobble", "Clean: shape", 0.020, 0.0, 0.15, "How far the sound's shape swings a clean ring");
        RingBend = knob("ring.bend", "Bends the picture", 0.010, 0.0, 0.08, "How much a ring bends what it passes");
        RingInk = knob("ring.ink", "Opacity", 1.15, 0.0, 5.0, "How much a ring covers what is behind it");
        RingPart = knob("ring.part", "Colours part", 1.0, 0.0, 8.0, "How far red and blue part in a ring");
        RingEcho = knob("ring.echo", "Echo ring", 0.7, 0.0, 1.5, "How strong the second ring is where the music has an echo");
        RingStrip = knob("ring.strip", "Clean: strip", 1.0, 0.1, 5.0, "How wide the strip of glass behind a clean ring is");
        RingLines = knob("ring.lines", "Clean: hair lines", 0.75, 0.0, 3.0, "How strong the fine lines that follow it are");
    }
    "Main line" {
        Line = knob("line.amount", "Brightness", 1.0, 0.0, 3.0, "How bright the line round the canvas is");
        LineTall = knob("line.tall", "Swing", 0.046, 0.0, 0.25, "How far it swings (share of the window)");
        LineThick = knob("line.thick", "Thickness", 1.0, 0.3, 5.0, "How thick it is");
        LineAway = knob("line.away", "Distance", 0.036, 0.0, 0.15, "How far from the canvas it runs");
        LineWave = knob("line.wave", "Raw wave", 1.0, 0.0, 4.0, "How much of the sound's own wave runs through it");
        LineSharp = knob("line.sharp", "Tips", 1.1, 0.3, 4.0, "How sharp its tips are");
        LineRise = knob("line.rise", "Rise (s)", 0.007, 0.001, 0.1, "How fast it answers");
        LineFall = knob("line.fall", "Fall (s)", 0.055, 0.005, 0.5, "How fast it sinks again");
        LineBare = knob("line.bare", "Clear ground beside", 0.0042, 0.0, 0.03, "How much bare background is kept on either side");
        LineStiff = knob("line.stiff", "Stiffness", 0.8, 0.0, 1.0, "How little it is moved by what goes on behind it");
        LineGlow = knob("line.glow", "Glow", 0.13, 0.0, 1.0, "How strong the soft glow on both sides is");
        LinePart = knob("line.part", "Colours part", 0.0022, 0.0, 0.02, "How far its red and blue part in energetic music");
        Echo = knob("line.echoes", "More lines", 0.65, 0.0, 2.0, "How bright the other lines are that gather round it in intense or long songs");
        EchoAlive = knob("line.echo_alive", "More lines: keep moving", 1.0, 0.0, 2.5, "How much of the sound's shape they keep, and go on hearing until they are gone. 0 = smooth rings");
        EchoMany = knob("line.echo_many", "More lines: at most", 10.0, 0.0, 12.0, "How many there are at once, when it has all built up");
        EchoBuilds = knob("line.echo_builds", "More lines: build up over (s)", 75.0, 2.0, 400.0, "How long an intense song takes to let them come thick and fast. A storm does it at once");
        EchoFlow = knob("line.echo_flow", "More lines: speed", 1.0, 0.0, 5.0, "How fast they travel out of the view");
        EchoGap = knob("line.echo_gap", "More lines: keep apart", 1.0, 0.2, 4.0, "How far they push each other away");
        EchoPress = knob("line.echo_press", "More lines: squeeze", 1.0, 0.0, 4.0, "How much the glass between two that are pressed together bends and parts the colours");
        LineDims = knob("line.dims", "Dims what is beside", 0.75, 0.0, 1.0, "How much fainter other things are drawn next to it");
    }
    "Fluid" {
        Fluid = knob("fluid.amount", "Brightness", 1.0, 0.0, 3.0, "How much light its energy gives off");
        FluidHot = knob("fluid.hot", "White-hot", 1.0, 0.0, 2.0, "How soon it turns white where it gathers");
        FluidDark = knob("fluid.dark", "Depth", 0.40, 0.0, 1.0, "How dark it is where there is little energy");
        FluidDeep = knob("fluid.deep", "A layer deep down", 0.7, 0.0, 1.5, "What is seen of a second, larger and slower one behind it");
        FluidWash = knob("fluid.wash", "Colour far down", 0.6, 0.0, 1.0, "How much of the two inks lies as wide, clean fields on the ground");
        FluidLasts = knob("fluid.lasts", "Cools over (s)", 3.5, 0.2, 20.0, "How long energy stays in it: long = thick, bright soup");
        FluidFed = knob("fluid.fed", "Fed by the sound", 1.0, 0.0, 4.0, "How much energy pitches and kicks give it at the canvas");
        FluidGiven = knob("fluid.given", "Fed by what shines", 0.5, 0.0, 4.0, "How much light lines, rings and figures leave in it");
        FluidFlow = knob("fluid.flow", "Streams outwards", 1.0, 0.0, 5.0, "How fast it flows out of the canvas");
        FluidStir = knob("fluid.stir", "Stirred by the sound", 1.0, 0.0, 4.0, "How hard pitches, kicks and snares blow into it");
        FluidSwirl = knob("fluid.swirl", "Eddies", 1.0, 0.0, 4.0, "How much it turns by itself");
        FluidThick = knob("fluid.thick", "Runs on (s)", 1.6, 0.1, 10.0, "How long a current goes on by itself: short = thick as honey");
        FluidSmooth = knob("fluid.smooth", "Smooth", 6.0, 0.0, 40.0, "How soon fine threads in it run into each other");
        FluidLiquid = knob("fluid.liquid", "Liquid glass", 1.0, 0.0, 2.0, "How much of it has a liquid surface on top. 0 = only glowing haze");
        FluidSharp = knob("fluid.sharp", "Sharp", 1.0, 0.0, 2.0, "How clear cut that surface and its light are. Hard music makes it sharper");
        FluidHaze = knob("fluid.haze", "Hazy", 1.0, 0.0, 2.0, "How blurry it is. Calm music makes it hazier");
        FluidWanders = knob("fluid.wanders", "Mood wanders", 1.0, 0.0, 3.0, "How much sharp, liquid and hazy differ from place to place and from one minute to the next");
        Beings = knob("fluid.beings", "Beings", 1.0, 0.0, 3.0, "How much light those that swim in it carry, and how hard they stir it");
        Nerves = knob("fluid.nerves", "Impulses", 1.0, 0.0, 4.0, "How bright what runs outwards through it is when a note is struck");
        Breath = knob("fluid.breath", "Breath", 1.0, 0.0, 2.0, "How deeply all of it breathes, eight beats a breath");
        Glass = knob("glass.bend", "Bend", 0.030, 0.0, 0.12, "How far it bends what is seen through it");
        GlassPace = knob("glass.pace", "Drifts", 1.0, 0.0, 6.0, "How fast the glass moves and changes shape. Neither the song nor Speed hurries it");
        GlassPrism = knob("glass.prism", "Aberration", 0.005, 0.0, 0.08, "How far colours part in it");
        GlassRim = knob("glass.rim", "Shine", 0.75, 0.0, 3.0, "How much its surface shines and mirrors, most far from the canvas");
        GlassLamp = knob("glass.lamp", "Lamp direction", 3.9, 0.0, 6.3, "Where the light on them comes from, all the way round (radians)");
    }
    "Lens" {
        LensBlur = knob("lens.blur", "Depth of field", 0.008, 0.0, 0.08, "How wide what is out of focus is spread (share of the window)");
        LensFocus = knob("lens.focus", "In focus", 0.12, 0.0, 1.5, "How far from the canvas it is sharpest");
        LensDeep = knob("lens.deep", "Depth in focus", 0.16, 0.0, 1.0, "How much before and behind that is sharp too");
        LensRelief = knob("lens.relief", "Depth of the folds", 0.25, 0.0, 1.5, "How much nearer to the lens the fluid's thick places stand than its hollows");
        LensBright = knob("lens.bright", "Bokeh", 5.0, 0.0, 30.0, "How much brighter than the screen the brightest lights really are: out of focus only those open into discs");
        LensGlow = knob("lens.glow", "Glow", 0.25, 0.0, 3.0, "How far what gives light shines on what is round it");
        LensTrails = knob("lens.trails", "Trails", 0.25, 0.0, 3.0, "Light that is left behind and flows on outwards");
        LensTrailLasts = knob("lens.trail_lasts", "Trails last (s)", 0.7, 0.02, 5.0, "How soon it is gone");
        LensTrailParts = knob("lens.trail_parts", "Trails part", 0.05, 0.0, 1.0, "How far a trail comes apart into its colours");
        LensChroma = knob("lens.chroma", "Aberration", 0.005, 0.0, 0.30, "How far colours part towards the window's corners, more at a kick");
    }
    "Now and then" {
        OverRests = knob("over.rests", "Rests between (s)", 18.0, 1.0, 300.0, "How long there is none of these before the next may come, one at a time");
        OverRays = knob("over.rays", "Rays", 1.0, 0.0, 3.0, "Light thrown outwards by all that shines. 0 = never");
        OverStanding = knob("over.standing", "Light stands still", 1.0, 0.0, 3.0, "As with the shutter left open: light draws long trails. 0 = never");
        OverFocus = knob("over.focus", "Focus pull", 1.0, 0.0, 2.0, "The lens opens and looks further out, and back. 0 = never");
        OverShock = knob("over.shock", "Shock", 1.0, 0.0, 4.0, "At a drop or a lone hard kick a wave runs out through the whole picture. 0 = never");
    }
    "Scenes (currents)" {
        SceneStream = choice("scene.stream", "Stream", AUTO, "A current from one side, that parts round the canvas. For tunes and quiet music. Auto: when the music suits it");
        SceneStreamAmount = knob("scene.stream.amount", "Stream: amount", 1.0, 0.0, 2.0, "How strong Stream is while it is there");
        SceneStreamPicky = knob("scene.stream.picky", "Stream: rarity", 1.05, 0.1, 8.0, "How picky Stream is about the music: lower = it comes more often");
        SceneReeds = choice("scene.reeds", "Reeds", AUTO, "Bands that slide past each other, each as fast as its pitch is loud. For grooves. Auto: when the music suits it");
        SceneReedsAmount = knob("scene.reeds.amount", "Reeds: amount", 1.0, 0.0, 2.0, "How strong Reeds is while it is there");
        SceneReedsPicky = knob("scene.reeds.picky", "Reeds: rarity", 2.0, 0.1, 8.0, "How picky Reeds is about the music: lower = it comes more often");
        SceneAurora = choice("scene.aurora", "Aurora", AUTO, "It rises in curtains, one a note. For chords held long. Auto: when the music suits it");
        SceneAuroraAmount = knob("scene.aurora.amount", "Aurora: amount", 1.0, 0.0, 2.0, "How strong Aurora is while it is there");
        SceneAuroraPicky = knob("scene.aurora.picky", "Aurora: rarity", 0.8, 0.1, 8.0, "How picky Aurora is about the music: lower = it comes more often");
        SceneDrops = choice("scene.drops", "Drops", AUTO, "Great whirlpools by the bass. For deep, sparse music. Auto: when the music suits it");
        SceneDropsAmount = knob("scene.drops.amount", "Drops: amount", 1.0, 0.0, 2.0, "How strong Drops is while it is there");
        SceneDropsPicky = knob("scene.drops.picky", "Drops: rarity", 0.45, 0.1, 8.0, "How picky Drops is about the music: lower = it comes more often");
        SceneBloom = choice("scene.bloom", "Bloom", AUTO, "It opens from the canvas in petals. For the fullest passages. Auto: when the music suits it");
        SceneBloomAmount = knob("scene.bloom.amount", "Bloom: amount", 1.0, 0.0, 2.0, "How strong Bloom is while it is there");
        SceneBloomPicky = knob("scene.bloom.picky", "Bloom: rarity", 1.0, 0.1, 8.0, "How picky Bloom is about the music: lower = it comes more often");
        SceneLeast = knob("scene.least", "Stays at least (s)", 12.0, 1.0, 90.0, "How long a scene holds before another may come");
        SceneJudged = knob("scene.judged", "Judged over (s)", 5.0, 0.5, 30.0, "Over how long the music is listened to when choosing");
        SceneClearly = knob("scene.clearly", "Better by", 0.07, 0.0, 0.5, "How much better another has to suit");
        SceneMelt = knob("scene.melt", "Melts over (s)", 5.0, 0.2, 20.0, "How long one takes to melt into the next");
        SceneDrop = knob("scene.melt_at_drop", "Melts at a drop (s)", 1.2, 0.1, 10.0, "The same when the bass comes back");
        SceneBeside = knob("scene.beside", "Second scene", 0.45, 0.0, 1.0, "How much there is of a second one in full music");
    }
    "Effects" {
        EffectSpiral = choice("effect.spiral", "Spiral", AUTO, "The bass written round the canvas as a record's groove. For a bass that really drives. Auto: when the music suits it");
        EffectSpiralAmount = knob("effect.spiral.amount", "Spiral: amount", 1.0, 0.0, 2.0, "How strong Spiral is while it is there");
        EffectSpiralPicky = knob("effect.spiral.picky", "Spiral: rarity", 1.15, 0.1, 8.0, "How picky Spiral is about the music: lower = it comes more often");
        EffectPixels = choice("effect.pixels", "Pixels", AUTO, "The light printed in dots (dithering). For quick hats. Auto: when the music suits it");
        EffectPixelsAmount = knob("effect.pixels.amount", "Pixels: amount", 1.0, 0.0, 2.0, "How strong Pixels is while it is there");
        EffectPixelsPicky = knob("effect.pixels.picky", "Pixels: rarity", 4.5, 0.1, 8.0, "How picky Pixels is about the music: lower = it comes more often");
        EffectLetters = choice("effect.letters", "Letters", AUTO, "The light written in letters. For quick, even notes. Auto: when the music suits it");
        EffectLettersAmount = knob("effect.letters.amount", "Letters: amount", 1.0, 0.0, 2.0, "How strong Letters is while it is there");
        EffectLettersPicky = knob("effect.letters.picky", "Letters: rarity", 2.2, 0.1, 8.0, "How picky Letters is about the music: lower = it comes more often");
        EffectTongues = choice("effect.tongues", "Tongues", AUTO, "Light standing on the canvas's border, one tongue a pitch range. For a full range. Auto: when the music suits it");
        EffectTonguesAmount = knob("effect.tongues.amount", "Tongues: amount", 1.0, 0.0, 2.0, "How strong Tongues is while it is there");
        EffectTonguesPicky = knob("effect.tongues.picky", "Tongues: rarity", 0.6, 0.1, 8.0, "How picky Tongues is about the music: lower = it comes more often");
        EffectRunners = choice("effect.runners", "Runners", AUTO, "A light that runs along the border for each note. For quick clear notes. Auto: when the music suits it");
        EffectRunnersAmount = knob("effect.runners.amount", "Runners: amount", 1.0, 0.0, 2.0, "How strong Runners is while it is there");
        EffectRunnersPicky = knob("effect.runners.picky", "Runners: rarity", 0.65, 0.1, 8.0, "How picky Runners is about the music: lower = it comes more often");
        EffectPetals = choice("effect.petals", "Petals", AUTO, "A petal for each long note. For held chords. Auto: when the music suits it");
        EffectPetalsAmount = knob("effect.petals.amount", "Petals: amount", 1.0, 0.0, 2.0, "How strong Petals is while it is there");
        EffectPetalsPicky = knob("effect.petals.picky", "Petals: rarity", 0.45, 0.1, 8.0, "How picky Petals is about the music: lower = it comes more often");
        EffectMotes = choice("effect.motes", "Motes", AUTO, "Dots that rise from the canvas, one a note. For single notes in quiet music. Auto: when the music suits it");
        EffectMotesAmount = knob("effect.motes.amount", "Motes: amount", 1.0, 0.0, 2.0, "How strong Motes is while it is there");
        EffectMotesPicky = knob("effect.motes.picky", "Motes: rarity", 0.95, 0.1, 8.0, "How picky Motes is about the music: lower = it comes more often");
        EffectFigures = choice("effect.figures", "Figures", AUTO, "Sand figures, another for each pitch. For a bass that is held. Auto: when the music suits it");
        EffectFiguresAmount = knob("effect.figures.amount", "Figures: amount", 1.0, 0.0, 2.0, "How strong Figures is while it is there");
        EffectFiguresPicky = knob("effect.figures.picky", "Figures: rarity", 0.45, 0.1, 8.0, "How picky Figures is about the music: lower = it comes more often");
        EffectSort = choice("effect.sort", "Sort", AUTO, "Columns sorted by brightness. For a tune over a driving beat. Auto: when the music suits it");
        EffectSortAmount = knob("effect.sort.amount", "Sort: amount", 1.0, 0.0, 2.0, "How strong Sort is while it is there");
        EffectSortPicky = knob("effect.sort.picky", "Sort: rarity", 2.2, 0.1, 8.0, "How picky Sort is about the music: lower = it comes more often");
        EffectFall = choice("effect.fall", "Fall", AUTO, "Columns that drop at each kick. For few, heavy kicks. Auto: when the music suits it");
        EffectFallAmount = knob("effect.fall.amount", "Fall: amount", 1.0, 0.0, 2.0, "How strong Fall is while it is there");
        EffectFallPicky = knob("effect.fall.picky", "Fall: rarity", 0.6, 0.1, 8.0, "How picky Fall is about the music: lower = it comes more often");
        EffectPoster = choice("effect.poster", "Poster", AUTO, "The light in flat steps (posterised). For full chords held over a beat. Auto: when the music suits it");
        EffectPosterAmount = knob("effect.poster.amount", "Poster: amount", 1.0, 0.0, 2.0, "How strong Poster is while it is there");
        EffectPosterPicky = knob("effect.poster.picky", "Poster: rarity", 1.6, 0.1, 8.0, "How picky Poster is about the music: lower = it comes more often");
        EffectLife = choice("effect.life", "Life", AUTO, "Game of life cells. For music as even as a machine. Auto: when the music suits it");
        EffectLifeAmount = knob("effect.life.amount", "Life: amount", 1.0, 0.0, 2.0, "How strong Life is while it is there");
        EffectLifePicky = knob("effect.life.picky", "Life: rarity", 3.0, 0.1, 8.0, "How picky Life is about the music: lower = it comes more often");
    }
    "Effects: when they come" {
        ComesAt = knob("when.comes_at", "Comes at", 0.42, 0.0, 1.0, "How well the music has to suit an effect for it to come");
        GoesAt = knob("when.goes_at", "Goes at", 0.30, 0.0, 1.0, "It leaves when the music suits it no better than this");
        Judged = knob("when.judged", "Judged over (s)", 4.0, 0.5, 30.0, "Over how long the music is listened to");
        Least = knob("when.least", "Stays at least (s)", 8.0, 0.5, 90.0, "How long one stays before another may take its place");
        Better = knob("when.better", "Better by", 0.10, 0.0, 0.5, "How much better another has to suit");
        Comes = knob("when.comes", "Fades in (s)", 1.6, 0.05, 15.0, "How long it takes to come");
        Goes = knob("when.goes", "Fades out (s)", 2.2, 0.05, 15.0, "How long it takes to go");
        Slower = knob("when.slower", "Slower when calm", 2.0, 1.0, 6.0, "How many times longer both take in calm music");
        JoinsAfter = knob("when.joins_after", "A second joins after (s)", 6.0, 0.0, 60.0, "Dots, letters or poster may join another effect after it has been there so long");
        JoinsAt = knob("when.joins_at", "A second joins at", 0.40, 0.0, 1.0, "How well the music has to suit the one that joins");
        JoinsLoud = knob("when.joins_loud", "A second needs loudness", 0.90, 0.0, 1.0, "How loud the passage has to be (above 1 never comes)");
    }
    "Effects: how they look" {
        Dots = choice("look.dots", "Dither pattern", &["Auto", "Bayer", "Round", "Lines", "Grain", "Blur"], "Auto: by the sound, mostly Bayer");
        DotSize = knob("look.dot_size", "Dot size (px)", 5.0, 1.0, 24.0, "How big a dot of the dithering is");
        DotInk = knob("look.dot_ink", "Dot opacity", 0.62, 0.0, 1.0, "How opaque dots are");
        LetterSize = knob("look.letter_size", "Letter size", 1.0, 0.5, 4.0, "How big the letters are");
        CellSize = knob("look.cell_size", "Life cell size", 1.0, 0.3, 3.0, "How big a cell of the game of life is");
        PosterSteps = knob("look.poster_steps", "Poster steps", 5.0, 2.0, 20.0, "In how many steps the poster shows light");
        PosterStays = knob("look.poster_stays", "Poster at most (s)", 16.0, 2.0, 300.0, "It leaves after so long, whatever plays");
        PosterRests = knob("look.poster_rests", "Poster rests (s)", 45.0, 0.0, 300.0, "And does not come back for so long");
        SpiralInk = knob("look.spiral_ink", "Spiral opacity", 0.20, 0.0, 1.0, "How strong the groove is");
        SpiralPitch = knob("look.spiral_pitch", "Spiral spacing", 0.070, 0.02, 0.25, "How far apart its turns are");
        TongueInk = knob("look.tongue_ink", "Tongue light", 0.22, 0.0, 1.0, "How bright tongues are");
        SortFar = knob("look.sort_far", "Sorted columns: length", 1.0, 0.2, 4.0, "How long they are");
        FallFar = knob("look.fall_far", "Falling columns: distance", 1.0, 0.0, 4.0, "How far they drop");
        DotBlur = knob("look.dot_blur", "Blur distance", 0.11, 0.0, 0.6, "How far the Blur pattern strews the picture");
        DotHalo = knob("look.dot_halo", "Dots at the canvas", 0.6, 0.0, 1.5, "The halo of dots round the canvas, as wide as its pitch is loud");
        LetterFill = knob("look.letter_fill", "Letter density", 1.75, 0.2, 6.0, "How soon light becomes a dense letter");
        LetterChange = knob("look.letter_change", "Letters change", 0.2, 0.0, 1.0, "How many change with each beat");
        SpiralFades = knob("look.spiral_fades", "Spiral fades", 0.7, 0.02, 4.0, "How much fainter each turn is: low = many turns");
        TongueTall = knob("look.tongue_tall", "Tongue height", 0.2, 0.0, 1.2, "How high a loud pitch's tongue stands");
        RunnerInk = knob("look.runner_ink", "Runner light", 1.3, 0.0, 5.0, "How bright a runner is");
        RunnerFar = knob("look.runner_far", "Runner distance", 0.36, 0.02, 1.5, "How far round the canvas one runs (turns)");
        PetalInk = knob("look.petal_ink", "Petal light", 1.1, 0.0, 4.0, "How bright petals are");
        PetalTall = knob("look.petal_tall", "Petal height", 0.32, 0.02, 1.5, "How high a long note's petal grows");
        PetalWide = knob("look.petal_wide", "Petal width", 0.08, 0.01, 0.4, "How wide it grows");
        PetalHeld = knob("look.petal_held", "Petal needs (beats)", 1.2, 0.1, 8.0, "How long a note has to be held for one");
        MoteSize = knob("look.mote_size", "Mote size", 1.0, 0.2, 6.0, "How big a mote is");
        MoteRises = knob("look.mote_rises", "Mote rises (s)", 5.0, 0.5, 20.0, "How long one is there");
        MoteGap = knob("look.mote_gap", "Mote gap (s)", 0.35, 0.02, 3.0, "The least time between two");
        FigureSize = knob("look.figure_size", "Figure fineness", 1.7, 0.3, 8.0, "Higher = smaller, more lines");
        FigureThick = knob("look.figure_thick", "Figure thickness", 1.0, 0.1, 6.0, "How thick the sand's line is");
        FigureLines = knob("look.figure_lines", "Figure fine lines", 0.42, 0.0, 1.0, "How strong the finer lines beside it are");
        SortMuch = knob("look.sort_much", "Sorted share", 0.55, 0.0, 1.0, "How many of the columns are sorted");
        FallRests = knob("look.fall_rests", "Fall settles (s)", 0.7, 0.05, 6.0, "How soon columns are back in place");
        CellInk = knob("look.cell_ink", "Life opacity", 0.8, 0.0, 1.0, "How opaque cells are");
        CellFew = knob("look.cell_few", "Life at least", 40.0, 0.0, 400.0, "With fewer cells than this new ones are laid");
        CellMany = knob("look.cell_many", "Life at most", 180.0, 20.0, 1200.0, "Notes lay none while there are more than this");
    }
    "How songs are judged" {
        JudgeHard = knob("judge.hard", "Energy from hard hits", 0.45, 0.0, 1.5, "How much hard hits say that a song is energetic");
        JudgeBusy = knob("judge.busy", "Energy from many hits", 0.25, 0.0, 1.5, "How much many hits a second do");
        JudgeHarsh = knob("judge.harsh", "Energy from harshness", 0.4, 0.0, 1.5, "How much distortion and noise do");
        JudgeRise = knob("judge.rise", "Energy rises (s)", 1.8, 0.1, 20.0, "How soon a song counts as energetic");
        JudgeFall = knob("judge.fall", "Energy sinks (s)", 3.0, 0.1, 30.0, "How soon it no longer does");
        CalmBelow = knob("judge.calm_below", "Calm below", 0.15, 0.0, 0.9, "Energy under this is all calm");
        CalmUpto = knob("judge.calm_upto", "Not calm above", 0.5, 0.05, 1.0, "Energy over this is not calm at all");
    }
    "Tears" {
        Tears = choice("tear.mode", "Tears", &["Auto", "Off"], "One tear when the bass comes back or an angry song turns");
        TearShows = choice("tear.shows", "Seen through it", &["Auto", "Greys", "Colours", "White", "Letters"], "Auto: by the sound, greys where it is harsh");
        TearRests = knob("tear.rests", "Rests (s)", 50.0, 0.0, 600.0, "The least time between two");
        TearFirst = knob("tear.first", "Not before (s)", 12.0, 0.0, 120.0, "None so soon after the music began");
        TearFire = knob("tear.fire", "Needs energy", 0.5, 0.0, 1.0, "How energetic the song has to be");
        TearLasts = knob("tear.lasts", "Lasts (s)", 4.2, 1.5, 20.0, "How long one stays open");
        TearLong = knob("tear.long", "Length", 0.4, 0.05, 1.5, "How far it goes from the canvas (share of the window)");
        TearWide = knob("tear.wide", "Width", 0.034, 0.004, 0.2, "How far it opens");
    }
    "Storm" {
        Storm = knob("storm.amount", "Amount", 1.0, 0.0, 2.0, "The whirl in songs that rage for long");
        StormPatience = knob("storm.patience", "After (s)", 9.0, 0.0, 120.0, "How long a song has to rage first");
        StormFills = knob("storm.fills", "Grows over (s)", 14.0, 0.5, 120.0, "How long it then takes to its full strength");
        StormRests = knob("storm.rests", "Gone within (s)", 4.0, 0.2, 30.0, "How soon it is gone when the music calms down");
        StormNeeds = knob("storm.needs", "Rages from", 0.52, 0.05, 1.0, "How energetic and harsh a song has to be to count as raging");
        StormTurn = knob("storm.turn", "Twist", 0.8, 0.0, 4.0, "How far it winds the picture round the canvas");
        StormReach = knob("storm.reach", "Reach", 0.22, 0.03, 1.5, "How far from the canvas it does");
        StormArms = knob("storm.arms", "Arms", 3.0, 1.0, 9.0, "How many arms the whirl has");
        StormSpeed = knob("storm.speed", "Speed", 1.0, 0.0, 5.0, "How fast it goes round");
    }
}

pub(super) const MANY: usize = KNOBS.len();
/// As the shader has them, four and four.
pub(super) const FOURS: usize = MANY.div_ceil(4);
const FILE: &str = "music-background.conf";
const TITLE: &str = "inku music background tuning; only what differs from the defaults";
const SAVED_AFTER: Duration = Duration::from_millis(400);

/// What a knob can go with (`Link`), as `Pulse` tells it each frame (`drive`), 0..1; the first is nothing.
pub const FOLLOWS: [(&str, &str); 17] = [
    ("nothing", "Stays where it is set"),
    ("kick", "Jumps with each kick and sinks back"),
    ("snare", "Jumps with each snare"),
    ("hats", "Flickers with the hi-hats"),
    ("bass", "How loud the bass is"),
    ("mids", "How loud the low mids are"),
    ("voice", "How loud the voice's range is"),
    ("treble", "How loud the treble is"),
    ("volume", "How loud it all is"),
    ("energy", "How energetic the song is: changes over seconds"),
    ("calm", "How chill the song is"),
    ("storm", "How long it has raged"),
    ("tension", "Rises while the music waits for its bass"),
    ("pitch", "How high the tune is"),
    ("beat", "Falls from 1 to 0 with every beat, at the song's tempo"),
    ("sway", "Up and down once in four beats"),
    ("slow", "Up and down once in 20 seconds, whatever plays"),
];
const NOTHING: Link = Link { by: 0, much: 0.0 };

/// A knob that goes with what is heard: `by` is one of `FOLLOWS`, `much` how far that moves it (-1..1 of its whole range).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub by: usize,
    pub much: f32,
}

/// All that can be set by hand.
#[derive(Clone, Copy, PartialEq)]
pub struct Tuning {
    values: [f32; MANY],
    links: [Link; MANY],
}

pub const DEFAULTS: Tuning = {
    let mut all = [0.0; MANY];
    let mut i = 0;
    while i < MANY {
        all[i] = KNOBS[i].default;
        i += 1;
    }
    Tuning { values: all, links: [NOTHING; MANY] }
};

/// A part of the picture that can be left out: its group in the table, the knobs that make it nothing when they are 0
/// (none: the effects or scenes, by their amounts).
pub const PARTS: [(&str, &[K]); 11] = [
    ("Light in the air", &[K::AirRing, K::AirMids, K::AirVoice, K::AirCrest, K::AirDrop]),
    ("Movement", &[K::BendBass, K::BendKick, K::BendHeld, K::BendSnap, K::BendVoice, K::BendNear, K::BendSweep, K::Ripples, K::Figure]),
    ("Rings of hits", &[K::Rings]),
    ("Main line", &[K::Line, K::Echo]),
    ("Fluid", &[K::Fluid, K::FluidLiquid, K::FluidWash, K::FluidDark, K::Glass, K::GlassPace, K::GlassPrism, K::GlassRim]),
    ("Lens", &[K::LensBlur, K::LensGlow, K::LensTrails, K::LensChroma]),
    ("Now and then", &[K::OverRays, K::OverStanding, K::OverFocus, K::OverShock]),
    (SCENES, &[]),
    (EFFECTS, &[]),
    ("Tears", &[]),
    ("Storm", &[K::Storm]),
];
pub const SCENES: &str = "Scenes (currents)";
pub const EFFECTS: &str = "Effects";

thread_local! {
    /// What counts now; what it is worked out from (what is set, or looked at, with what is left out); and what is set.
    static NOW: Cell<[f32; MANY]> = const { Cell::new(DEFAULTS.values) };
    static BASE: Cell<Tuning> = const { Cell::new(DEFAULTS) };
    static SET: Cell<Tuning> = const { Cell::new(DEFAULTS) };
    /// Does any knob go with the sound?
    static LINKED: Cell<bool> = const { Cell::new(false) };
    /// Another tuning looked at for a while, the parts left out (a bit each, as in `PARTS`).
    static LOOK: Cell<Option<Tuning>> = const { Cell::new(None) };
    static HIDDEN: Cell<u32> = const { Cell::new(0) };
    static STORE: RefCell<Option<Store>> = const { RefCell::new(None) };
    static SAVING: Cell<bool> = const { Cell::new(false) };
    static TEAR: Cell<bool> = const { Cell::new(false) };
    /// The panel is open: what is heard is told (`tell`).
    static WATCHED: Cell<bool> = const { Cell::new(false) };
    static HEARD: RefCell<Heard> = const { RefCell::new(Heard { bpm: 0.0, levels: Vec::new(), scenes: Vec::new(), effects: Vec::new() }) };
    /// The one effect or scene looked at by itself (its choice of `AUTO`), and a knob moved for a moment to see what it does.
    static SOLO: Cell<Option<usize>> = const { Cell::new(None) };
    static PEEK: Cell<Option<(usize, f32)>> = const { Cell::new(None) };
}

impl K {
    pub fn get(self) -> f32 {
        get(self as usize)
    }
}

fn get(i: usize) -> f32 {
    NOW.with(|now| now.as_array_of_cells()[i].get()) // (one of them, not a copy of them all)
}

/// An effect's (`turns::Extra`): auto, off or on; how much; how picky.
pub(super) fn of_effect(i: usize) -> (f32, f32, f32) {
    three(K::EffectSpiral as usize + 3 * i)
}

/// A scene's (`scenes::Scene`), the same.
pub(super) fn of_scene(i: usize) -> (f32, f32, f32) {
    three(K::SceneStream as usize + 3 * i)
}

fn three(at: usize) -> (f32, f32, f32) {
    (get(at), get(at + 1), get(at + 2))
}

/// For `Heard::tune`.
pub(super) fn fours() -> [[f32; 4]; FOURS] {
    std::array::from_fn(|i| std::array::from_fn(|j| if i * 4 + j < MANY { get(i * 4 + j) } else { 0.0 }))
}

/// The knobs' names for the shaders, before all the others.
pub(super) fn wgsl() -> String {
    let mut out = format!("const TUNED = {FOURS};\nfn tune(i: i32) -> f32 {{ return u.sound.tune[i / 4][i % 4]; }}\n");
    for (i, k) in KNOBS.iter().enumerate() {
        let _ = writeln!(out, "const K_{} = {i};", k.key.replace('.', "_").to_uppercase());
    }
    out
}

/// Read what was set earlier. (Not in a benchmark or a test: those have the defaults.)
pub fn init() {
    let path = inku_settings::data_dir().map(|dir| dir.join(FILE));
    STORE.with(|s| *s.borrow_mut() = Some(Store::load(path, TITLE)));
    take();
}

/// What the file says, into the numbers.
fn take() {
    SET.set(STORE.with(|s| s.borrow().as_ref().map_or(DEFAULTS, |s| read(|key| s.get(key)))));
    show();
}

/// A tuning from its lines, by key. What is no number, or none that can be, is the default.
fn read<'a>(of: impl Fn(&str) -> Option<&'a str>) -> Tuning {
    let plain = |key: &str| of(key).and_then(|v| v.split('#').next()).map(str::trim);
    let number = |text: &str| text.parse::<f32>().ok().filter(|v| v.is_finite());
    let link = |k: &Knob| {
        let (by, much) = plain(&follows(k))?.split_once(' ')?;
        let by = FOLLOWS.iter().position(|f| f.0 == by).filter(|&by| by > 0 && k.choices.is_empty())?;
        Some(Link { by, much: number(much.trim())?.clamp(-1.0, 1.0) })
    };
    Tuning {
        values: std::array::from_fn(|i| plain(KNOBS[i].key).and_then(number).map_or(KNOBS[i].default, |v| fitting(&KNOBS[i], v))),
        links: std::array::from_fn(|i| link(&KNOBS[i]).unwrap_or(NOTHING)),
    }
}

/// Under which key it is kept what a knob goes with.
fn follows(k: &Knob) -> String {
    format!("{}.follows", k.key)
}

fn show() {
    let mut now = LOOK.get().unwrap_or(SET.get());
    let nothing = |now: &mut Tuning, i: usize| (now.values[i], now.links[i]) = (0.0, NOTHING);
    for (at, (group, knobs)) in PARTS.iter().enumerate().filter(|(at, _)| HIDDEN.get() >> at & 1 == 1) {
        knobs.iter().for_each(|&k| nothing(&mut now, k as usize));
        match *group {
            SCENES | EFFECTS => (0..MANY).filter(|&i| KNOBS[i].group == *group && is_auto(i)).for_each(|i| nothing(&mut now, i + 1)),
            "Tears" => now.values[K::Tears as usize] = OFF,
            _ => debug_assert!(!knobs.is_empty() && at < 32),
        }
    }
    if let Some(solo) = SOLO.get() {
        for i in family(solo) {
            now.values[i] = if i == solo { ON } else { OFF };
            if i != solo {
                nothing(&mut now, i + 1); // (gone at once)
            }
        }
    }
    if let Some((i, v)) = PEEK.get() {
        (now.values[i], now.links[i]) = (v, NOTHING);
    }
    BASE.set(now);
    NOW.set(now.values);
    LINKED.set(now.links.iter().any(|l| l.by > 0));
}

/// Once a frame: how strong each of `FOLLOWS` is. The knobs that go with one are moved by it.
pub(super) fn drive(strong: [f32; FOLLOWS.len()]) {
    if !LINKED.get() {
        return;
    }
    let base = BASE.get();
    NOW.set(std::array::from_fn(|i| {
        let (k, link) = (&KNOBS[i], base.links[i]);
        if link.by == 0 { base.values[i] } else { (base.values[i] + link.much * (k.to - k.from) * strong[link.by].clamp(0.0, 1.0)).clamp(k.from, k.to) }
    }));
}

/// The choices of all the scenes, or of all the effects: those `i` is one of.
fn family(i: usize) -> impl Iterator<Item = usize> {
    let kind = |i: usize| KNOBS[i].key.split('.').next();
    (0..MANY).filter(move |&j| kind(j) == kind(i) && is_auto(j))
}

/// Is it an effect's or a scene's choice between auto, off and on?
pub fn is_auto(i: usize) -> bool {
    KNOBS[i].choices.len() == AUTO.len() && KNOBS[i].choices[2] == AUTO[2]
}

/// Show one effect or scene alone, whatever plays (None: as it is set). Nothing is stored.
pub fn solo(i: Option<usize>) {
    SOLO.set(i);
    show();
}

/// Leave out these of `PARTS` (a bit each). Nothing is stored.
pub fn hide(parts: u32) {
    HIDDEN.set(parts);
    show();
}

pub fn hidden() -> u32 {
    HIDDEN.get()
}

/// As if this knob stood there, for a moment. Nothing is stored.
pub fn peek(at: Option<(usize, f32)>) {
    PEEK.set(at);
    show();
}

/// Show this one for a while, with everything that is set kept.
pub fn look_at(other: Option<Tuning>) {
    LOOK.set(other);
    show();
}

/// Everything as it is set, with nothing left out or only looked at.
pub fn look_no_more() {
    HIDDEN.set(0);
    SOLO.set(None);
    PEEK.set(None);
    LOOK.set(None);
    show();
}

fn fitting(k: &Knob, v: f32) -> f32 {
    let v = v.clamp(k.from, k.to);
    if k.choices.is_empty() { v } else { v.round() }
}

/// Look at the file again. Returns whether it says anything else.
pub fn reread() -> bool {
    let other = STORE.with(|s| s.borrow_mut().as_mut().is_some_and(Store::reread));
    if other {
        take();
    }
    other
}

/// What is set, whatever is looked at.
pub fn tuning() -> Tuning {
    SET.get()
}

pub fn value(i: usize) -> f32 {
    SET.with(|set| set.get().values[i])
}

pub fn link(i: usize) -> Link {
    SET.with(|set| set.get().links[i])
}

/// Where a knob that goes with the sound stands right now.
pub fn standing(i: usize) -> f32 {
    get(i)
}

pub fn set(i: usize, v: f32) {
    let mut all = SET.get();
    all.values[i] = v;
    set_all(&all);
}

pub fn set_link(i: usize, link: Link) {
    let mut all = SET.get();
    all.links[i] = link;
    set_all(&all);
}

impl Tuning {
    /// The same with these knobs as they are in `from`.
    pub fn with(mut self, from: &Tuning, which: impl Fn(usize) -> bool) -> Tuning {
        (0..MANY).filter(|&i| which(i)).for_each(|i| (self.values[i], self.links[i]) = (from.values[i], from.links[i]));
        self
    }

    /// The same with these numbers moved at random by up to a quarter of their range. `chance`: 0..1.
    pub fn shaken(mut self, which: impl Fn(usize) -> bool, mut chance: impl FnMut() -> f32) -> Tuning {
        for (i, k) in KNOBS.iter().enumerate().filter(|(i, k)| k.choices.is_empty() && which(*i)) {
            self.values[i] = (self.values[i] + (chance() - 0.5) * 0.5 * (k.to - k.from)).clamp(k.from, k.to);
        }
        self
    }

    /// Its lines, each a key and what it says: only what differs from the defaults.
    fn lines(&self) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for (i, k) in KNOBS.iter().enumerate() {
            if self.values[i] != k.default {
                out.push((k.key.to_string(), self.values[i].to_string()));
            }
            if self.links[i].by > 0 {
                out.push((follows(k), format!("{} {}", FOLLOWS[self.links[i].by].0, self.links[i].much)));
            }
        }
        out
    }
}

/// Set all of it. Stored a moment later.
pub fn set_all(all: &Tuning) {
    let mut all = *all;
    for (v, k) in all.values.iter_mut().zip(KNOBS) {
        *v = fitting(k, *v);
    }
    let before = SET.replace(all);
    if before == all {
        return;
    }
    show();
    let changed = STORE.with(|s| {
        let mut s = s.borrow_mut();
        let Some(s) = s.as_mut() else { return false };
        let mut any = false;
        for (i, k) in KNOBS.iter().enumerate() {
            if before.values[i] != all.values[i] {
                any |= s.set(k.key, (all.values[i] != k.default).then(|| all.values[i].to_string()));
            }
            if before.links[i] != all.links[i] {
                let link = all.links[i];
                any |= s.set(&follows(k), (link.by > 0).then(|| format!("{} {}", FOLLOWS[link.by].0, link.much)));
            }
        }
        any
    });
    if changed && !SAVING.replace(true) {
        gtk4::glib::timeout_add_local_once(SAVED_AFTER, flush);
    }
}

/// Write what was changed now.
pub fn flush() {
    SAVING.set(false);
    STORE.with(|s| s.borrow_mut().as_mut().map(Store::save));
}

pub fn changed(i: usize) -> bool {
    value(i) != KNOBS[i].default || link(i).by > 0
}

pub fn path() -> Option<PathBuf> {
    STORE.with(|s| s.borrow().as_ref()?.path().map(PathBuf::from))
}

/// What is set as text, as in the file, with what was heard as it was copied.
pub fn text() -> String {
    let mut out = format!("# inku {} music background tuning (default in brackets)\n", env!("CARGO_PKG_VERSION"));
    heard().text().lines().for_each(|line| _ = writeln!(out, "# {line}"));
    for (key, value) in tuning().lines() {
        let told = KNOBS.iter().find(|k| k.key == key).map_or(String::new(), |k| {
            let choice = value.parse::<usize>().ok().and_then(|v| k.choices.get(v));
            format!("  # {} ({})", choice.unwrap_or(&k.name), k.default)
        });
        let _ = writeln!(out, "{key} = {value}{told}");
    }
    out
}

/// A tuning from such a text; None if there is nothing of one in it.
pub fn from_text(text: &str) -> Option<Tuning> {
    let values = inku_settings::store::parse(text);
    let known = |key: &str| KNOBS.iter().any(|k| k.key == key || follows(k) == key);
    // (A copy of the defaults has no lines but its first.)
    (values.keys().any(|key| known(key)) || text.contains("music background tuning")).then(|| read(|key| values.get(key).map(String::as_str)))
}

/// Where the tunings kept by name are, a file each.
fn shelf() -> Option<PathBuf> {
    Some(path()?.parent()?.join("tunings"))
}

fn named(name: &str) -> Option<PathBuf> {
    let name: String = name.trim().chars().filter(|c| c.is_alphanumeric() || " -_".contains(*c)).take(40).collect();
    (!name.trim().is_empty()).then(|| shelf().map(|dir| dir.join(format!("{}.conf", name.trim()))))?
}

/// The tunings kept by name.
pub fn kept() -> Vec<String> {
    let files = shelf().and_then(|dir| std::fs::read_dir(dir).ok()).into_iter().flatten().flatten();
    let mut names: Vec<String> = files.map(|f| f.path()).filter(|p| p.extension().is_some_and(|e| e == "conf")).filter_map(|p| Some(p.file_stem()?.to_str()?.to_string())).collect();
    names.sort_by_key(|n| n.to_lowercase());
    names
}

pub fn load(name: &str) -> Option<Tuning> {
    from_text(&std::fs::read_to_string(named(name)?).ok()?)
}

/// Keep what is set under a name (in place of what had it).
pub fn keep(name: &str) -> std::io::Result<()> {
    let path = named(name).ok_or(std::io::ErrorKind::InvalidInput)?;
    let lines: String = tuning().lines().iter().map(|(key, value)| format!("{key} = {value}\n")).collect();
    std::fs::create_dir_all(path.parent().ok_or(std::io::ErrorKind::InvalidInput)?)?;
    let new = path.with_extension("tmp");
    std::fs::write(&new, format!("# {TITLE}\n{lines}"))?;
    std::fs::rename(new, path)
}

/// Put one in the desktop's trash.
pub fn throw_away(name: &str) -> bool {
    use gtk4::prelude::FileExt;
    named(name).is_some_and(|path| gtk4::gio::File::for_path(path).trash(gtk4::gio::Cancellable::NONE).is_ok())
}

/// A tear in the picture as soon as possible.
pub fn tear_now() {
    TEAR.set(true);
}

pub(super) fn tear_wanted() -> bool {
    TEAR.take()
}

pub fn watch(on: bool) {
    WATCHED.set(on);
}

pub fn watched() -> bool {
    WATCHED.get()
}

/// What is heard now and what comes of it.
#[derive(Clone, Default)]
pub struct Heard {
    /// 0 = nothing is playing.
    pub bpm: f32,
    /// By name, 0..1 (`LEVELS` says what each is).
    pub levels: Vec<(&'static str, f32)>,
    /// In the order of the table.
    pub scenes: Vec<Player>,
    pub effects: Vec<Player>,
}

/// An effect or a scene: how much of it is seen, how well the music suits it (after its rarity), what it is doing.
#[derive(Clone, Default)]
pub struct Player {
    pub name: String,
    pub shown: f32,
    pub suits: f32,
    pub state: &'static str,
}

/// What the levels are, as the panel shows them.
pub const LEVELS: [(&str, &str); 15] = [
    ("volume", "How loud it is"),
    ("energy", "From a drone to a storm. Most things grow with it"),
    ("calm", "How chill the song is: everything slower and softer"),
    ("storm", "How long and badly it has raged: the whirl"),
    ("punch", "How hard hits are: clean rings, hard glass, energy"),
    ("harsh", "How rough and noisy it is: energy, storm, grain"),
    ("bright", "How much treble there is: letters and dots of another kind"),
    ("clear", "How clear a tune is: Stream, Runners, Sort"),
    ("steady", "How even the rhythm is: Letters, Life, a stiffer line"),
    ("tension", "Waiting for the bass: waves run inwards, colours drain"),
    ("bass", "How loud the lowest pitches are: waves, Drops, Spiral"),
    ("mids", "How loud the low mids are"),
    ("voice", "How loud the range of voices is: sway"),
    ("treble", "How loud the highest pitches are"),
    ("wide", "How different left and right are: Aurora, colours part sideways"),
];

impl Heard {
    fn text(&self) -> String {
        if self.bpm <= 0.0 {
            return "nothing is playing".into();
        }
        let levels: String = self.levels.iter().map(|(name, v)| format!("  {name} {v:.2}")).collect();
        let all = |of: &[Player]| of.iter().filter(|p| p.shown > 0.02 || p.suits > 0.1).map(|p| format!("  {} {:.2} (suits {:.2}{}{})", p.name, p.shown, p.suits, if p.state.is_empty() { "" } else { ", " }, p.state)).collect::<String>();
        format!("{:.0} bpm{levels}\nscenes:{}\neffects:{}", self.bpm, all(&self.scenes), all(&self.effects))
    }
}

/// Tell the panel, if it is open.
pub(super) fn tell(what: impl FnOnce() -> Heard) {
    if watched() {
        HEARD.set(what());
    }
}

pub fn heard() -> Heard {
    HEARD.with_borrow(Heard::clone)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn the_table_is_sound_and_every_knob_does_something() {
        let all = KNOBS.iter().map(|k| k.key).collect::<HashSet<_>>();
        assert_eq!(all.len(), MANY, "a key twice");
        assert!(KNOBS.iter().all(|k| k.from < k.to && (k.from..=k.to).contains(&k.default) && !k.tip.is_empty()));
        // (Each is named somewhere in the code or the shaders.)
        let mut code = String::new();
        let folder = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for folder in [folder.clone(), folder.join("sound")] {
            for file in std::fs::read_dir(folder).unwrap().map(|f| f.unwrap().path()).filter(|f| f.is_file() && !f.ends_with("tune.rs")) {
                code += &std::fs::read_to_string(file).unwrap();
            }
        }
        let words: HashSet<&str> = code.split(|c: char| !(c.is_alphanumeric() || c == '_' || c == ':')).collect();
        for (id, k) in IDS.iter().zip(KNOBS) {
            let in_a_row = k.key.starts_with("effect.") || (k.key.starts_with("scene.") && k.group.starts_with("Scenes") && ["Stream", "Reeds", "Aurora", "Drops", "Bloom"].iter().any(|s| id[5..].starts_with(s)) && !k.key.starts_with("shape."));
            let shader = format!("K_{}", k.key.replace('.', "_").to_uppercase());
            assert!(in_a_row || words.contains(format!("K::{id}").as_str()) || words.contains(shader.as_str()), "{} does nothing", k.key);
        }
    }

    #[test]
    fn the_rows_are_in_the_order_of_effects_and_scenes() {
        for (i, name) in crate::sound::effects().into_iter().enumerate() {
            assert_eq!(KNOBS[K::EffectSpiral as usize + 3 * i].name, name);
        }
        for (i, name) in crate::sound::scenes().into_iter().enumerate() {
            assert_eq!(KNOBS[K::SceneStream as usize + 3 * i].name, name);
        }
    }

    #[test]
    fn what_is_set_counts_at_once_and_can_be_put_back() {
        let glass = K::Glass as usize;
        set(glass, 9.0);
        assert_eq!(K::Glass.get(), KNOBS[glass].to, "held within its range");
        assert!(changed(glass) && text().contains("glass.bend = "));
        look_at(Some(DEFAULTS));
        assert!(K::Glass.get() == KNOBS[glass].default && changed(glass));
        look_at(None);
        let before = tuning();
        set_all(&DEFAULTS);
        assert!((0..MANY).all(|i| !changed(i)));
        set_all(&before);
        assert_eq!(K::Glass.get(), KNOBS[glass].to);
    }

    #[test]
    fn a_look_at_one_alone_changes_nothing_that_is_set() {
        let (spiral, reeds) = (K::EffectSpiral as usize, K::SceneReeds as usize);
        solo(Some(spiral));
        assert!((0..12).all(|i| (of_effect(i).0, of_effect(i).1) == if i == 0 { (ON, 1.0) } else { (OFF, 0.0) }) && of_scene(1).0 == 0.0);
        solo(Some(reeds));
        assert!((0..5).all(|i| of_scene(i).0 == if i == 1 { ON } else { OFF }) && of_effect(0).0 == 0.0);
        peek(Some((K::Glass as usize, 0.1)));
        assert!(K::Glass.get() == 0.1 && tuning() == DEFAULTS);
        look_no_more();
        assert!(NOW.get() == DEFAULTS.values);
    }

    #[test]
    fn a_part_left_out_is_nothing_and_the_rest_stays() {
        for (at, (group, knobs)) in PARTS.iter().enumerate() {
            assert!(KNOBS.iter().any(|k| k.group == *group));
            hide(1 << at);
            assert!(knobs.iter().all(|&k| k.get() == 0.0 && KNOBS[k as usize].group == *group));
            assert_eq!((0..12).all(|i| of_effect(i).1 == 0.0), *group == EFFECTS);
            assert_eq!((0..5).all(|i| of_scene(i).1 == 0.0), *group == SCENES);
        }
        look_no_more();
        assert!(NOW.get() == DEFAULTS.values);
    }

    #[test]
    fn a_knob_goes_with_the_sound_within_its_range() {
        let glass = K::Glass as usize;
        set_link(glass, Link { by: 1, much: 0.5 });
        let kick = |v: f32| drive(std::array::from_fn(|i| if i == 1 { v } else { 0.0 }));
        kick(0.0);
        assert_eq!(K::Glass.get(), KNOBS[glass].default);
        kick(0.5);
        assert!((K::Glass.get() - KNOBS[glass].default - 0.030).abs() < 1e-6 && value(glass) == KNOBS[glass].default && K::GlassRim.get() == 0.75);
        kick(9.0);
        assert!(K::Glass.get() <= KNOBS[glass].to);
        assert!(changed(glass) && from_text(&text()) == Some(tuning()));
        set_all(&DEFAULTS);
        kick(1.0);
        assert_eq!(K::Glass.get(), KNOBS[glass].default);
    }

    #[test]
    fn a_tuning_is_read_back_from_its_text() {
        assert!(from_text("hello = 1\nworld").is_none() && from_text("").is_none());
        let all = DEFAULTS.shaken(|_| true, || 0.9);
        assert!(all != DEFAULTS);
        set_all(&all);
        assert!(from_text(&text()) == Some(tuning()));
        let some = DEFAULTS.with(&all, |i| i == K::Glass as usize);
        assert_eq!(some.lines().len(), 1);
    }

    #[test]
    fn a_file_is_read_with_care() {
        let folder = std::env::temp_dir().join(format!("inku-tune-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let path = folder.join("now.conf");
        std::fs::write(&path, "all.strength = 1.5\nglass.bend = NaN\nglass.rim = 99\nlook.dots = 1.4\nring.gap = soon\nglass.rim.follows = kick 7\nglass.bend.follows = moon 1\nlook.dots.follows = kick 1\n").unwrap();
        STORE.with(|s| *s.borrow_mut() = Some(Store::load(Some(path.clone()), TITLE)));
        take();
        assert_eq!([K::Strength, K::Glass, K::GlassRim, K::Dots, K::RingGap].map(K::get), [1.5, KNOBS[K::Glass as usize].default, 3.0, 1.0, 0.24]);
        assert_eq!([K::GlassRim, K::Glass, K::Dots].map(|k| link(k as usize)), [Link { by: 1, much: 1.0 }, NOTHING, NOTHING]);
        // Kept under a name, which cannot lead out of its folder.
        keep("../My look").unwrap();
        assert_eq!(kept(), ["My look"]);
        assert!(load("My look") == Some(tuning()) && load("other").is_none() && keep(" / ").is_err());
        let _ = std::fs::remove_dir_all(folder);
    }
}
