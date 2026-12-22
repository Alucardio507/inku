//! The shapes the sound leaves around the canvas, each with a life of its own (drawn by
//! marks.wgsl): `Drops` (notes), `Runners` (hats), `Ridges` (all pitch ranges, as contour lines
//! flowing out: what shows most when it is quiet), `Figures` (long notes), and the `Scene` that
//! gives each part of a song its own style.

use inku_audio::{BANDS, Sound};
use std::f32::consts::{PI, TAU};

/// A repeatable 0..1 value.
pub(super) fn chance(n: u32, k: f64) -> f32 {
    super::super::unit(n as f64 * k) as f32
}

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

/// What the marks look like in one part of a song. (Its colours are turned by `Pulse`.)
#[derive(Clone, Copy)]
pub(super) struct Scene {
    /// How many times the pitch ranges go round each side of the canvas in the contour lines.
    turns: f32,
    /// 0 = even contour lines .. 1 = beaded.
    cut: f32,
    /// How far the rings come loose from the canvas's shape, in 3, 5 and 8 lobes.
    pub(super) lobes: [f32; 3],
    /// How far apart the contour lines are, 1 = usual.
    pub(super) apart: f32,
}

const SCENES: [Scene; 6] = [
    Scene { turns: 1.0, cut: 0.0, lobes: [0.13, 0.08, 0.05], apart: 1.5 },
    Scene { turns: 2.0, cut: 0.0, lobes: [0.0, 0.17, 0.0], apart: 1.7 },
    Scene { turns: 1.0, cut: 1.0, lobes: [0.03, 0.0, 0.03], apart: 1.3 },
    Scene { turns: 3.0, cut: 0.0, lobes: [0.2, 0.0, 0.06], apart: 1.5 },
    Scene { turns: 2.0, cut: 1.0, lobes: [0.0, 0.06, 0.1], apart: 1.6 },
    Scene { turns: 4.0, cut: 0.0, lobes: [0.08, 0.0, 0.0], apart: 1.4 },
];

impl Scene {
    /// The style of a part, by how intense it is (0..1, `Sound::lift`): the quiet parts get the
    /// calmer styles, wilder the more intense.
    pub(super) fn of(part: u32, lift: f32) -> Scene {
        let calm = part as usize % 2;
        let mut s = SCENES[if lift < 0.6 { calm } else { 2 + (part as usize) % (SCENES.len() - 2) }];
        let more = 0.4 + 1.1 * lift;
        s.lobes = s.lobes.map(|l| l * more);
        s
    }

    /// Glide towards another part's style. (The lines' own style changes with each new line: the
    /// old ones flow out as they were.)
    pub(super) fn glide(&mut self, to: Scene, dt: f32) {
        for (l, g) in self.lobes.iter_mut().zip(to.lobes) {
            ease(l, g, dt, 1.2);
        }
        ease(&mut self.apart, to.apart, dt, 2.0);
        (self.turns, self.cut) = (to.turns, to.cut);
    }
}

/// Notes shown as drops at once, and how long one lasts (s).
pub(super) const DROPS: usize = 8;
const DROP_LIFE: f32 = 1.1;

/// A note's drop: which way from the canvas's middle (radians from straight down, - = left), how
/// far off its border (0..1 of the room there), its age (s) and how strong it fell.
#[derive(Clone, Copy)]
struct Drop {
    way: f32,
    off: f32,
    age: f32,
    force: f32,
}

#[derive(Clone)]
pub(super) struct Drops {
    drops: [Drop; DROPS],
    notes: u32,
}

impl Drops {
    pub(super) fn new() -> Drops {
        Drops { drops: [Drop { way: 0.0, off: 0.0, age: DROP_LIFE, force: 0.0 }; DROPS], notes: 0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, force: f32) {
        for d in &mut self.drops {
            d.age = (d.age + dt).min(DROP_LIFE);
        }
        if sound.notes > self.notes {
            // The oldest makes room. Low notes fall below the canvas, high ones above, on the side
            // they sound from (in the middle: on both by turns).
            let n = sound.notes;
            let oldest = (0..DROPS).max_by(|&a, &b| self.drops[a].age.total_cmp(&self.drops[b].age)).expect("some");
            let side = sound.pan[(sound.note * (BANDS - 1) as f32).round() as usize % BANDS];
            let left = if side.abs() > 0.15 { side < 0.0 } else { n.is_multiple_of(2) };
            let way = PI * ((sound.note - 0.27) / 0.47).clamp(0.05, 0.95) + 0.3 * (chance(n, 0.37) - 0.5);
            self.drops[oldest] = Drop { way: if left { -way } else { way }, off: 0.2 + 0.65 * chance(n, 0.618), age: 0.0, force };
        }
        self.notes = sound.notes;
    }

    pub(super) fn live(&self) -> bool {
        self.drops.iter().any(|d| d.age < DROP_LIFE)
    }

    /// Where they are on screen: on a ray from the canvas's middle, between its border and the
    /// window's. (x, y, age, strength.)
    pub(super) fn places(&self, middle: [f32; 2], half: [f32; 2], window: [f32; 2]) -> [[f32; 4]; DROPS] {
        self.drops.map(|drop| {
            let (sin, cos) = drop.way.sin_cos();
            let exit = |w: f32, h: f32| (w / sin.abs().max(1e-3)).min(h / cos.abs().max(1e-3));
            let near = exit(half[0], half[1]);
            let far = exit(if sin < 0.0 { middle[0] } else { window[0] - middle[0] }, if cos < 0.0 { middle[1] } else { window[1] - middle[1] });
            let r = near + (far - near).max(0.0) * drop.off;
            let t = drop.age / DROP_LIFE;
            [middle[0] + sin * r, middle[1] + cos * r, drop.age, drop.force * (1.0 - t) * (1.0 - t)]
        })
    }
}

/// Hats: lights running along the canvas's contour, a few at a time.
pub(super) const RUNNERS: usize = 5;
const RUN: f32 = 0.9;
/// The least time between two (s): fast hats share one, or they would be a crowd.
const RUN_GAP: f32 = 0.16;

#[derive(Clone)]
pub(super) struct Runners {
    /// (way round, + or - 1; age; strength; which of the lanes), and where each started.
    runs: [([f32; 4], f32); RUNNERS],
    ticks: u32,
    since: f32,
    count: u32,
}

impl Runners {
    pub(super) fn new() -> Runners {
        Runners { runs: [([1.0, RUN, 0.0, 0.0], 0.0); RUNNERS], ticks: 0, since: RUN_GAP, count: 0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, force: f32) {
        self.since += dt;
        for (r, _) in &mut self.runs {
            r[1] = (r[1] + dt).min(RUN);
        }
        if sound.ticks > self.ticks && self.since >= RUN_GAP {
            self.since = 0.0;
            self.count += 1;
            let n = self.count;
            self.runs[n as usize % RUNNERS] = ([if n.is_multiple_of(2) { 1.0 } else { -1.0 }, 0.0, force, (n % 3) as f32], TAU * chance(n, 0.618));
        }
        self.ticks = sound.ticks;
    }

    pub(super) fn live(&self) -> bool {
        self.runs.iter().any(|(r, _)| r[1] < RUN)
    }

    /// (Where its head is, radians; which way it runs; strength; lane.) `lap`: seconds for once round.
    pub(super) fn places(&self, lap: f32) -> [[f32; 4]; RUNNERS] {
        self.runs.map(|([way, age, force, lane], start)| {
            let t = age / RUN;
            // (Off fast, then gliding out.)
            let gone = TAU * RUN / lap * (1.0 - (1.0 - t) * (1.0 - t));
            [(start + way * gone).rem_euclid(TAU), way, force * (t * 12.0).min(1.0) * (1.0 - t) * (1.0 - t), lane]
        })
    }
}

/// The contour lines: each is all pitch ranges at one moment, flowing out from the canvas.
pub(super) const RIDGES: usize = 12;

#[derive(Clone)]
pub(super) struct Ridges {
    /// Newest first; the newest still follows the sound. (turns, cut, strength, -)
    style: [[f32; 4]; RIDGES],
    bands: [[f32; BANDS]; RIDGES],
    /// How far the newest is on its way to the next one's place, 0..1.
    pub(super) out: f32,
}

impl Ridges {
    pub(super) fn new() -> Ridges {
        Ridges { style: [[1.0, 0.0, 0.0, 0.0]; RIDGES], bands: [[0.0; BANDS]; RIDGES], out: 0.0 }
    }

    /// `every`: seconds from line to line. `bands`: how high each range stands now.
    pub(super) fn advance(&mut self, dt: f32, every: f32, bands: &[f32; BANDS], strength: f32, scene: &Scene) {
        self.out += dt / every;
        while self.out >= 1.0 {
            self.out -= 1.0;
            self.style.copy_within(..RIDGES - 1, 1);
            self.bands.copy_within(..RIDGES - 1, 1);
            self.style[0][2] = 0.0;
        }
        // (They die away on their way, sooner once nothing follows them.)
        let fade = (-dt / if strength > 0.1 { 4.0 } else { 0.8 }).exp();
        for s in &mut self.style {
            s[2] *= fade;
        }
        // (It comes up as it sets off, and keeps the highest each range got to: nothing is missed.)
        self.style[0] = [scene.turns, scene.cut, self.style[0][2].max(strength * (self.out * 3.0).min(1.0)), 0.0];
        if self.out < dt / every {
            self.bands[0] = *bands;
        }
        for (kept, &now) in self.bands[0].iter_mut().zip(bands) {
            let rise = if now > *kept { 0.03 } else { 0.5 };
            ease(kept, now, dt, rise);
        }
    }

    pub(super) fn live(&self) -> bool {
        self.style.iter().any(|s| s[2] > super::STILL)
    }

    pub(super) fn styles(&self) -> [[f32; 4]; RIDGES] {
        self.style
    }

    pub(super) fn heights(&self) -> [[f32; 4]; RIDGES * BANDS / 4] {
        std::array::from_fn(|i| std::array::from_fn(|j| self.bands[i / (BANDS / 4)][i % (BANDS / 4) * 4 + j]))
    }
}

/// Long notes: figures as sand makes on a sounding plate, clearer the longer the note is held;
/// the note decides which. The melody's, the one before it (fading), and the bass's.
pub(super) const FIGURES: usize = 3;

#[derive(Clone, Copy, Default)]
struct Figure {
    /// Times it repeats around the canvas and outwards.
    around: f32,
    outward: f32,
    grown: f32,
    strength: f32,
}

#[derive(Clone)]
pub(super) struct Figures {
    figures: [Figure; FIGURES],
    pitch: f32,
    spin: f64,
}

impl Figures {
    pub(super) fn new() -> Figures {
        Figures { figures: [Figure::default(); FIGURES], pitch: 0.0, spin: 0.0 }
    }

    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, force: f32) {
        self.spin = (self.spin + dt as f64 * 0.25) % std::f64::consts::TAU;
        let held = super::super::smoothstep(0.35, 0.9, sound.held);
        let [now, before, bass] = &mut self.figures;
        if held > 0.0 && (sound.pitch - self.pitch).abs() > 0.03 {
            // Another note: its figure starts anew while the last one goes.
            if now.strength > before.strength {
                *before = *now;
            }
            self.pitch = sound.pitch;
            let step = (sound.pitch * 47.3).round();
            *now = Figure { around: 3.0 + (step % 7.0), outward: 2.0 + 5.0 * sound.pitch, ..Figure::default() };
        }
        ease(&mut before.strength, 0.0, dt, 0.35);
        ease(&mut now.strength, held * force, dt, if held > 0.0 { 0.25 } else { 0.5 });
        if held > 0.0 {
            ease(&mut now.grown, 1.0, dt, 1.6);
        }
        let low = super::super::smoothstep(0.35, 0.8, sound.bass_held);
        if bass.strength < 0.02 && low > 0.0 {
            // (Broad and slow: 2 to 4 times around, by which of the low ranges it is.)
            let which = (0..3).max_by(|&a, &b| sound.bands[a].total_cmp(&sound.bands[b])).expect("three");
            *bass = Figure { around: 2.0 + which as f32, outward: 1.3 + 0.4 * which as f32, ..Figure::default() };
        }
        ease(&mut bass.strength, low * force, dt, if low > 0.0 { 0.2 } else { 0.35 });
        if low > 0.0 {
            ease(&mut bass.grown, 1.0, dt, 1.2);
        }
    }

    pub(super) fn live(&self) -> bool {
        self.figures.iter().any(|f| f.strength > super::STILL)
    }

    pub(super) fn shapes(&self) -> [[f32; 4]; FIGURES] {
        self.figures.map(|f| [f.around, f.outward, f.grown, f.strength])
    }

    pub(super) fn spin(&self) -> f32 {
        self.spin as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_note_grows_a_figure_and_another_note_another_one() {
        let mut f = Figures::new();
        let note = |pitch: f32, held: f32| Sound { pitch, held, clear: 1.0, ..Sound::default() };
        for i in 0..30 {
            f.advance(0.01, &note(0.5, i as f32 * 0.01), 1.0);
        }
        assert!(!f.live(), "a short note has none");
        for i in 30..200 {
            f.advance(0.01, &note(0.5, i as f32 * 0.01), 1.0);
        }
        let first = f.shapes()[0];
        assert!(first[3] > 0.9 && first[2] > 0.5, "{first:?}");
        for i in 0..80 {
            f.advance(0.01, &note(0.6, i as f32 * 0.01), 1.0);
        }
        let shapes = f.shapes();
        assert!(shapes[0][0] != first[0] && shapes[1][0] == first[0] && shapes[1][3] < first[3], "{shapes:?}");
    }

    #[test]
    fn fast_hats_never_crowd() {
        let mut r = Runners::new();
        for i in 0..400u32 {
            r.advance(0.005, &Sound { ticks: i / 8, ..Sound::default() }, 1.0); // (25 a second)
        }
        assert!(r.count <= 13, "{}", r.count);
    }
}
