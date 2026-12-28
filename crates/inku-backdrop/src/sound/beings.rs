//! What makes the fluid seem alive (fluid.wgsl): a few beings that swim in it, never drawn themselves: seen are only the light they carry
//! and the currents they make. Each listens to its own range of pitches and goes where that is loud,
//! strokes forward with the beat, is startled by a snare, keeps away from the others, and comes to look at the pointer until it is bored
//! or scared off by a press. Beside them: impulses that run outwards through the fluid from where a note is struck, and its breath.

use super::super::tune::K;
use super::echoes::{View, dice};
use inku_audio::{Sound, ease};
use std::f32::consts::{PI, TAU};

pub(super) const MANY: usize = 3;
pub(super) const NERVES: usize = 2;
/// The pitch steps each listens to.
const HEARS: [std::ops::Range<usize>; MANY] = [0..12, 12..28, 28..48];
/// How near the pointer has to be to be of interest (sizes), and for how long it is (s).
const NOTICED: f32 = 0.42;
const BORED: f32 = 7.0;

/// The pointer: where (px in the world, from the canvas's middle), and whether it is pressed.
pub(crate) type Finger = ([f32; 2], bool);

#[derive(Clone, Copy, Default)]
struct Being {
    /// Where it is, from the canvas's middle, and how it goes (sizes, a second).
    at: [f32; 2],
    goes: [f32; 2],
    lit: f32,
    /// Which side of the canvas it likes, how far it is with wandering (radians), how interested it has been in the pointer (s).
    side: f32,
    wanders: f32,
    looked: f32,
}

/// How far out it is (sizes), the direction, how strong.
#[derive(Clone, Copy, Default)]
struct Nerve(f32, f32, f32);

#[derive(Clone, Default)]
pub(super) struct Beings {
    all: [Being; MANY],
    nerves: [Nerve; NERVES],
    awake: bool,
    seen: [u32; 4],
    since: f32,
    count: u32,
    breath: f32,
}

fn add(a: &mut [f32; 2], b: [f32; 2], by: f32) {
    (a[0], a[1]) = (a[0] + b[0] * by, a[1] + b[1] * by);
}

fn apart(a: [f32; 2], b: [f32; 2]) -> ([f32; 2], f32) {
    let v = [a[0] - b[0], a[1] - b[1]];
    let far = v[0].hypot(v[1]).max(1e-3);
    ([v[0] / far, v[1] / far], far)
}

impl Beings {
    /// `calm`, `speed`: the song's.
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, view: &View, finger: Option<Finger>, calm: f32, speed: f32) {
        let size = view.size().0;
        let half = view.half.map(|v| (v / size).max(0.01));
        // The border in a direction, and so far off it.
        let off = |turn: f32, by: f32| {
            let way = [turn.sin(), turn.cos()];
            let to = 1.0 / (way[0].abs() / half[0]).max(way[1].abs() / half[1]);
            way.map(|w| w * (to + by))
        };
        if !self.awake {
            self.awake = true;
            self.seen = [sound.beats, sound.snaps, sound.notes, sound.drops];
            self.all = std::array::from_fn(|i| {
                let side = if i.is_multiple_of(2) { 1.0 } else { -1.0 };
                Being { at: off(side * (0.8 + 0.7 * i as f32), 0.2), side, wanders: 2.0 * i as f32, ..Being::default() }
            });
        }
        let [beat, snap, note, drop] = [sound.beats != self.seen[0], sound.snaps != self.seen[1], sound.notes != self.seen[2], sound.drops != self.seen[3]];
        self.seen = [sound.beats, sound.snaps, sound.notes, sound.drops];
        let bold = K::Beings.get();

        let finger = finger.map(|(at, down)| (at.map(|v| v / size), down));
        let nearest = finger.and_then(|(to, _)| (0..MANY).filter(|&i| self.all[i].looked < BORED).min_by(|&a, &b| apart(self.all[a].at, to).1.total_cmp(&apart(self.all[b].at, to).1)));
        let others = self.all.map(|b| b.at);
        for (i, b) in self.all.iter_mut().enumerate() {
            let range = HEARS[i].clone();
            let fine = sound.fine.as_flattened();
            let top = range.max_by(|&a, &b| fine[a].total_cmp(&fine[b])).expect("some");
            let loud = fine[top] * sound.volume;
            b.wanders = (b.wanders + dt * (0.35 + 0.3 * speed) * (1.0 + 0.2 * i as f32)) % (10.0 * TAU);
            let sway = (b.wanders).sin() + 0.6 * (1.7 * b.wanders + i as f32).sin();
            let mut goal = off(b.side * (top as f32 / 48.0 * PI + 0.35 * sway), 0.10 + 0.14 * (1.0 - loud) + 0.10 * calm + 0.05 * sway);
            let mut pull = 0.35 + 0.35 * loud;
            // Curious: it comes close, not quite all the way.
            let mut looks = false;
            if let Some((to, down)) = finger {
                let (way, far) = apart(b.at, to);
                if down && far < NOTICED {
                    add(&mut b.goes, way, dt * 3.0 * (1.0 - far / NOTICED));
                    b.looked = BORED;
                } else if nearest == Some(i) && far < NOTICED {
                    goal = [to[0] + 0.06 * way[0], to[1] + 0.06 * way[1]];
                    (pull, looks) = (2.2, true);
                }
            }
            b.looked = if looks { b.looked + dt } else { (b.looked - 0.5 * dt).max(0.0) };
            add(&mut b.goes, [goal[0] - b.at[0], goal[1] - b.at[1]], dt * pull);
            // (Not into each other, and round the canvas, not under it.)
            for (_, &o) in others.iter().enumerate().filter(|(j, _)| *j != i) {
                let (way, far) = apart(b.at, o);
                add(&mut b.goes, way, dt * 1.6 * (1.0 - far / 0.24).max(0.0));
            }
            let under = (half[0] + 0.05 - b.at[0].abs()).min(half[1] + 0.05 - b.at[1].abs());
            if under > 0.0 {
                let (way, _) = apart(b.at, [0.0; 2]);
                add(&mut b.goes, [way[0] + 0.7 * way[1] * b.side, way[1] - 0.7 * way[0] * b.side], dt * 14.0 * under.min(0.12));
            }
            let (way, fast) = apart(b.goes, [0.0; 2]);
            if beat {
                add(&mut b.goes, way, 0.07 * sound.beat_force * (0.5 + 0.5 * (fast / 0.1).min(1.0)));
            }
            if snap {
                let to = TAU * dice(sound.snaps, 40 + i as u32);
                let (from, _) = apart(b.at, [0.0; 2]);
                add(&mut b.goes, [from[0] + to.sin(), from[1] + to.cos()], 0.09 * sound.snap_force);
                b.lit = (b.lit + 0.12 * sound.snap_force).min(1.3);
                if dice(sound.snaps, 50 + i as u32) < 0.12 {
                    b.side = -b.side;
                }
            }
            let slows = (-dt * 1.5).exp();
            let fast = b.goes[0].hypot(b.goes[1]);
            b.goes = b.goes.map(|v| v * slows / (fast / 0.30).max(1.0));
            let goes = b.goes;
            add(&mut b.at, goes, dt);
            // (Zoomed out or in it stays about where it can be seen.)
            let far = b.at[0].hypot(b.at[1]) / (half[0].hypot(half[1]) + 0.55);
            b.at = b.at.map(|v| v / far.max(1.0));
            let goal = bold * loud * (0.6 + 0.4 * (2.3 * b.wanders).sin());
            let tau = if goal > b.lit { 0.12 } else { 0.7 };
            ease(&mut b.lit, goal, dt, tau);
        }

        self.since += dt;
        for n in &mut self.nerves {
            n.0 += dt * (0.55 + 0.25 * speed);
            n.2 *= (-dt / 0.55).exp();
        }
        if note && self.since > 0.35 || drop {
            (self.since, self.count) = (0.0, self.count.wrapping_add(1));
            let side = if self.count.is_multiple_of(2) { 1.0 } else { -1.0 };
            let strength = if drop { 1.6 } else { 0.5 + 0.5 * sound.volume };
            self.nerves[self.count as usize % NERVES] = Nerve(0.0, side * sound.note * PI, strength);
        }
        // Eight beats a breath, or in a calm song as long as somebody asleep takes.
        let long = (8.0 * sound.period.clamp(0.3, 1.1)).max(6.0 * calm);
        self.breath = (self.breath + dt * TAU / long.max(2.0)) % TAU;
    }

    /// (Without sound they are gone.)
    pub(super) fn rest(&mut self) {
        self.awake = false;
    }

    /// For `Heard::beings`: where each is and how it goes; how much light it carries, its pitch.
    pub(super) fn drawn(&self) -> [[f32; 4]; 2 * MANY] {
        std::array::from_fn(|i| {
            let b = &self.all[i / 2];
            if i.is_multiple_of(2) { [b.at[0], b.at[1], b.goes[0], b.goes[1]] } else { [b.lit, (i / 2) as f32 / (MANY - 1) as f32, 0.0, 0.0] }
        })
    }

    pub(super) fn nerves(&self) -> [[f32; 4]; NERVES] {
        self.nerves.map(|Nerve(out, turn, strong)| [out, turn, strong * K::Nerves.get(), 0.0])
    }

    /// -1 (out) .. 1 (in); in is quicker than out.
    pub(super) fn breath(&self) -> f32 {
        K::Breath.get() * (self.breath + 0.5 * self.breath.sin()).sin()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEW: View = View { half: [280.0, 190.0], window: [1280.0, 800.0] };

    /// Plays so long, with a beat and a snare in turns, and says where all have been.
    fn play(b: &mut Beings, seconds: f32, finger: Option<Finger>) -> Vec<[[f32; 2]; MANY]> {
        (0..(seconds * 60.0) as u32)
            .map(|i| {
                let mut sound = Sound { volume: 0.8, period: 0.5, beats: i / 30, snaps: i / 60, beat_force: 1.0, snap_force: 1.0, notes: i / 40, ..Sound::default() };
                sound.fine[(i as usize / 90) % 16] = [0.9; 3];
                b.advance(1.0 / 60.0, &sound, &VIEW, finger, 0.3, 1.0);
                b.all.map(|b| b.at)
            })
            .collect()
    }

    #[test]
    fn they_swim_apart_round_the_canvas_and_never_jump() {
        let been = play(&mut Beings::default(), 60.0, None);
        let size = VIEW.size().0;
        let under = |p: [f32; 2]| p[0].abs() < 0.8 * VIEW.half[0] / size && p[1].abs() < 0.8 * VIEW.half[1] / size;
        let all = been.len() as f32 * MANY as f32;
        assert!(been.iter().flatten().filter(|&&p| under(p)).count() as f32 / all < 0.15, "they are seen");
        assert!(been.iter().filter(|p| apart(p[0], p[1]).1 < 0.05).count() as f32 / (been.len() as f32) < 0.05, "they keep apart");
        assert!(been.windows(2).all(|w| (0..MANY).all(|i| apart(w[0][i], w[1][i]).1 < 0.02)), "no jump");
        assert!((0..MANY).all(|i| been.iter().any(|p| apart(p[i], been[0][i]).1 > 0.2)), "each gets about");
    }

    #[test]
    fn one_comes_to_look_gets_bored_and_a_press_scares_it() {
        let size = VIEW.size().0;
        let at = [0.32 * size, 0.0];
        let near = |p: &[[f32; 2]; MANY]| p.iter().map(|&p| apart(p, [0.32, 0.0]).1).fold(9.0, f32::min);
        let mut b = Beings::default();
        play(&mut b, 5.0, None);
        let looks = play(&mut b, 6.0, Some((at, false)));
        assert!(looks.iter().any(|p| near(p) < 0.12), "it comes");
        let flees = play(&mut b, 2.0, Some((at, true)));
        assert!(near(flees.last().expect("some")) > 0.12, "it flees");
    }
}
