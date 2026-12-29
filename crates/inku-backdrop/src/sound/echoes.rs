//! More lines round the canvas: the main one lets go of its own shape, and that travels outwards, rounder and larger, until it has
//! left the view. Each has a character of its own, from the music it was born in and the dice: how sharply it is drawn, how much it keeps of
//! the shape it was born with, and how much it goes on hearing, a little later the further out it is. They come in trains, closer the more intense the song is and the longer it has gone on; a calm one has none, and
//! zoomed in there are none either. Each is an elastic ring: it keeps its distance from the one within it at every place, so a kick
//! that throws the main line out is handed on from ring to ring, and no two ever cross. Now and then one rests where it is until it is pushed on.
//! How close two are is what bends the glass between them (`echoes` in scope.wgsl).

use super::super::tune::K;
use super::{Heard, smoothstep};
use std::array::from_fn;
use std::collections::VecDeque;
use std::f32::consts::{PI, TAU};
use std::sync::LazyLock;

/// Lines at once, the main one counted (it is the first), and points on each, from straight above round to there again.
pub(super) const LINES: usize = 13;
pub(super) const POINTS: usize = 512;
/// The least of the distance two should have that they always do have.
const HARD: f32 = 0.35;
/// How often the main line is kept (Hz) and how many times, and how fast its movement runs outwards (sizes a second).
const KEPT_HZ: f32 = 45.0;
const KEPT: usize = 64;
const RUNS: f32 = 0.9;
/// The furthest out that `Heard::lines` can say.
const FURTHEST: f32 = 8.0;

/// Where the canvas is, as the rings see it (screen px): half its size, and the window.
#[derive(Clone, Copy, Default)]
pub(crate) struct View {
    pub(crate) half: [f32; 2],
    pub(crate) window: [f32; 2],
}

impl View {
    /// How large all that the sound does is (px), and how much of the window the canvas spans. It goes with the canvas as that is zoomed, so
    /// that everything keeps its place on the drawing, but not wholly (`tune`): nothing gets lost far out or fills the window close by.
    pub(super) fn size(&self) -> (f32, f32) {
        let [w, h] = self.window.map(|v| v.max(1.0));
        let span = 2.0 * (self.half[0] / w).max(self.half[1] / h);
        (w.max(h) * (span / 0.5).clamp(0.02, 8.0).powf(K::Zooms.get()), span)
    }

    /// `loosened` in scope.wgsl, for a place so far from the canvas's middle.
    fn loosened(&self, on: [f32; 2], away: f32, (r, reach): (f32, f32)) -> f32 {
        (away + (on[0].hypot(on[1]) - r - away) * (1.0 - (-away / reach).exp())).max(0.0)
    }

    /// The circle it comes to there, and how far out that takes (px).
    fn circle(&self) -> (f32, f32) {
        let half = self.half.map(|v| v.max(1.0));
        let least = half[0].min(half[1]);
        let r = 0.5 * (least + 1.128 * (half[0] * half[1]).sqrt());
        (r, (K::Rounds.get() * self.size().0).max(2.0 * (r - least)))
    }

    /// The same for the place `away` px off the canvas in a direction.
    fn towards(&self, way: [f32; 2], away: f32, circle: (f32, f32)) -> f32 {
        // (That is the canvas grown by `away`, round at its corners: straight out through a side of it, or through the round of a corner.)
        let (half, along) = (self.half.map(|v| v.max(1.0)), way.map(|v| v.abs().max(1e-6)));
        let through: [f32; 2] = from_fn(|i| (half[i] + away) / along[i]);
        let corner = || {
            let to = along[0] * half[0] + along[1] * half[1];
            to + (to * to + away * away - half[0] * half[0] - half[1] * half[1]).max(0.0).sqrt()
        };
        let near = if through[0] * along[1] <= half[1] { through[0] } else if through[1] * along[0] <= half[0] { through[1] } else { corner() };
        self.loosened(way.map(|v| v * near), away, circle)
    }

    /// How far the furthest corner of the window is (of the size), and how much of the window is free beside the canvas, 0..1.
    fn far(&self) -> (f32, f32) {
        let on = self.window.map(|v| 0.5 * v);
        let away = (on[0] - self.half[0]).max(0.0).hypot((on[1] - self.half[1]).max(0.0));
        (self.loosened(on, away, self.circle()) / self.size().0, 1.0 - self.size().1.min(1.0))
    }
}

/// What drives them: how loud and how energetic it is, how much of a storm, the beat's push, how fast the song goes.
#[derive(Clone, Copy)]
pub(super) struct Drive {
    pub(super) loud: f32,
    pub(super) fire: f32,
    pub(super) wild: f32,
    pub(super) kick: f32,
    pub(super) speed: f32,
    /// How hard its sound is, 0..1: distortion, noise, crashes.
    pub(super) edge: f32,
}

#[derive(Clone)]
struct Ring {
    /// How far out it is (of the size), and what its outline adds to that at each point.
    away: f32,
    shape: [f32; POINTS],
    /// The main line's detail when it was let go of, and what it hears of it now, with what it keeps.
    born: [f32; POINTS],
    live: [f32; POINTS],
    keeps: f32,
    hears: f32,
    /// How sharply it is drawn: 0 = a soft band .. 1 = a hair.
    sharp: f32,
    strength: f32,
    /// What it was given: how strong it may get, how fast it goes, where it rests and for how long still (s), its lobes.
    most: f32,
    pace: f32,
    rests: (f32, f32),
    lobes: (f32, f32),
    /// How fast it goes now, 0..1 of what it would.
    goes: f32,
    /// How hard it is pressed, eased.
    pressed: f32,
}

#[derive(Clone)]
pub(super) struct Echoes {
    /// The innermost first.
    rings: Vec<Ring>,
    /// The main line, as far out as it is at each point (of the size).
    main: [f32; POINTS],
    /// Its detail lately, the newest first, and how long since the last was kept (s).
    kept: VecDeque<[f32; POINTS]>,
    keep: f32,
    built: f32,
    /// How long since the last was let go of (s), how many of this train are left, and how many there have been: the dice go by it.
    since: f32,
    train: u32,
    many: u32,
    kick: f32,
}

/// The dice: 0..1, the same for the same numbers.
pub(super) fn dice(n: u32, which: u32) -> f32 {
    let mut x = n.wrapping_mul(0x9E37_79B9) ^ which.wrapping_mul(0x85EB_CA6B);
    x = (x ^ (x >> 15)).wrapping_mul(0x2C1B_3C6D);
    x = (x ^ (x >> 12)).wrapping_mul(0x297A_2D39);
    (x ^ (x >> 15)) as f32 / u32::MAX as f32
}

/// Once round, in as many steps as a line has points.
static SINES: LazyLock<[f32; POINTS]> = LazyLock::new(|| from_fn(|i| (i as f32 / POINTS as f32 * TAU).sin()));

fn turn_of(point: usize) -> f32 {
    point as f32 / POINTS as f32 * TAU - PI
}

/// That direction's sine and cosine.
fn way_of(point: usize) -> [f32; 2] {
    [-SINES[point], -SINES[(point + POINTS / 4) % POINTS]]
}

/// How far two lines should be from each other, that far out.
fn apart(away: f32) -> f32 {
    (0.020 + 0.075 * away) * K::EchoGap.get()
}

impl Echoes {
    pub(super) fn new() -> Echoes {
        Echoes { rings: Vec::new(), main: [0.0; POINTS], kept: VecDeque::new(), keep: 0.0, built: 0.0, since: 0.0, train: 5, many: 0, kick: 0.0 }
    }

    /// `line`: how far out the main line is, by the direction (radians, 0 = below) (of the size, from the canvas).
    pub(super) fn advance(&mut self, dt: f32, now: Drive, view: &View, line: impl Fn(f32) -> f32) {
        let Drive { loud, fire, wild, kick, speed, edge } = now;
        let heard = loud > 0.02;
        if !heard && self.rings.is_empty() && self.built == 0.0 {
            return;
        }
        let ease = |tau: f32| 1.0 - (-dt / tau).exp();
        let size = view.size().0;
        let circle = view.circle();
        self.main = from_fn(|i| view.towards(way_of(i), line(turn_of(i)).max(0.0) * size, circle) / size);
        let mean = self.main.iter().sum::<f32>() / POINTS as f32;
        self.keep += dt * KEPT_HZ;
        if self.keep >= 1.0 || self.kept.is_empty() {
            self.keep = self.keep.fract();
            self.kept.truncate(KEPT - 1);
            self.kept.push_front(self.main.map(|v| v - mean));
        }
        // (An intense song builds up in the time that is set, a mild one in several times that; a calm one loses it again.)
        let much = if heard { smoothstep(0.25, 0.75, fire) } else { 0.0 };
        let goes = if much > 0.02 { (0.15 + 0.85 * much) / K::EchoBuilds.get() } else { -0.12 };
        self.built = (self.built + dt * goes).clamp(0.0, 1.0);
        let (far, free) = view.far();
        let crowd = ((0.25 + 0.75 * self.built) * much + 0.5 * wild).min(1.0) * smoothstep(0.12, 0.40, free);
        self.let_go(dt, crowd, (wild, fire, edge), kick);

        // Everything goes outwards, faster the further it is, as what comes towards you does; a kick gives it a push.
        let flow = K::EchoFlow.get() * (0.030 + 0.045 * fire + 0.10 * kick) * speed;
        for r in &mut self.rings {
            let rests = r.away > r.rests.0 && r.rests.1 > 0.0;
            if rests {
                r.rests.1 -= dt;
            }
            r.goes += ((!rests) as u8 as f32 - r.goes) * ease(0.8);
            r.away += dt * flow * r.pace * r.goes * (0.5 + 2.6 * r.away);
            // It hears what the main line did a while ago, less and less, but something to the end.
            let ago = (r.away / RUNS * KEPT_HZ + self.keep).min((self.kept.len() - 1) as f32);
            let (a, b, t) = (&self.kept[ago as usize], &self.kept[(ago as usize + 1).min(self.kept.len() - 1)], ago.fract());
            let left = K::EchoAlive.get() * (1.0 - 0.55 * smoothstep(0.2 * far, far, r.away));
            r.live = from_fn(|i| left * (r.keeps * r.born[i] + r.hears * (a[i] + (b[i] - a[i]) * t)));
            // What pushes left in it smooths out, to a circle with a few slow lobes.
            r.lobes.1 = (r.lobes.1 + 0.25 * dt * speed) % TAU;
            let (many, at) = r.lobes;
            let (soft, home) = ((28.0 * dt).min(0.45), ease(3.5));
            // (sin(many * turn + at), from one table: `many` is a whole number.)
            let (many, (sin, cos)) = (many as usize, (at - many * PI).sin_cos());
            let lobe = |i: usize| SINES[i * many % POINTS] * cos + SINES[(i * many + POINTS / 4) % POINTS] * sin;
            let was = r.shape;
            for (i, s) in r.shape.iter_mut().enumerate() {
                let (a, b) = (was[(i + POINTS - 1) % POINTS], was[(i + 1) % POINTS]);
                *s += soft * (a + b - 2.0 * was[i]);
                *s += (0.05 * r.away * lobe(i) - *s) * home;
            }
        }
        // Each pushes the next one on, and is dented a little by it.
        let (give, dent) = (ease(0.07), 0.15 * ease(0.07));
        for k in 0..self.rings.len() {
            let mut felt = 0.0;
            for i in 0..POINTS {
                let within = if k == 0 { self.main[i] } else { self.rings[k - 1].at(i) };
                let over = within + apart(self.rings[k].away) - self.rings[k].at(i);
                if over > 0.0 {
                    self.rings[k].shape[i] += over * give;
                    felt += over / POINTS as f32;
                    if k > 0 {
                        self.rings[k - 1].shape[i] -= over * dent;
                    }
                }
            }
            let r = &mut self.rings[k];
            // (Pushed all round, it has moved.)
            let moved = r.shape.iter().sum::<f32>() / POINTS as f32 * ease(0.25);
            r.away += moved;
            r.shape.iter_mut().for_each(|s| *s -= moved);
            let goal = (felt / apart(r.away).max(1e-4) * 4.0).min(1.0);
            r.pressed += (goal - r.pressed) * ease(if goal > r.pressed { 0.04 } else { 0.5 });
        }
        self.keep_apart();
        for r in &mut self.rings {
            // (It leaves by growing out of the view.)
            let goal = if heard { r.most * (1.0 - smoothstep(0.70 * far, 1.02 * far, r.away)) * smoothstep(0.08, 0.30, free) } else { 0.0 };
            r.strength += (goal - r.strength) * ease(if heard { 0.6 } else { 0.9 });
        }
        // (Out of sight for a moment only, as in a quick zoom, it is still there.)
        self.rings.retain(|r| r.strength > 0.5 * super::STILL || heard && r.away < 1.05 * far.max(0.05));
        if !heard && self.rings.is_empty() {
            self.built = 0.0;
        }
    }

    /// The hard rule: whatever the pushes came to, no ring is at or within the one before it.
    fn keep_apart(&mut self) {
        let mut within = self.main;
        for r in &mut self.rings {
            let least = HARD * apart(r.away);
            for (i, w) in within.iter_mut().enumerate() {
                r.shape[i] = r.shape[i].max(*w + least - r.away - r.live[i]);
                *w = r.at(i);
            }
        }
    }

    /// Lets go of another one when it is time, there is room and, best of all, a beat.
    fn let_go(&mut self, dt: f32, crowd: f32, (wild, fire, edge): (f32, f32, f32), kick: f32) {
        self.since += dt;
        let beat = kick > self.kick + 0.05;
        self.kick = kick;
        if crowd < 0.03 {
            return;
        }
        let every = 0.55 + 4.5 * (1.0 - crowd) * (1.0 - crowd);
        // (Between two trains of them there is nothing for a while, in a storm hardly.)
        let lull = if self.train == 0 { (5.0 + 9.0 * dice(self.many, 20)) * (1.0 - 0.8 * wild) * (1.3 - crowd) } else { 0.0 };
        let most = (K::EchoMany.get() * (0.3 + 0.7 * crowd)).round() as usize;
        if self.since < every + lull || !beat && self.since < 1.6 * every + lull || self.rings.len() >= most.min(LINES - 1) {
            return;
        }
        let mean = self.main.iter().sum::<f32>() / POINTS as f32;
        let gap = apart(mean);
        if self.rings.first().is_some_and(|r| (0..POINTS).map(|i| r.at(i) - self.main[i]).sum::<f32>() / (POINTS as f32) < 1.5 * gap) {
            return;
        }
        self.many += 1;
        let n = self.many;
        self.train = if self.train == 0 { 3 + (8.0 * dice(n, 21)) as u32 } else { self.train - 1 };
        self.since = 0.0;
        let away = mean + 0.5 * gap;
        // (Hard music draws hard lines, soft music soft ones, mostly; one in four hears nothing more and only keeps what it was born with.)
        let sharp = (0.10 + 0.35 * fire + 0.45 * edge + 0.8 * (dice(n, 17) - 0.45)).clamp(0.0, 1.0);
        let hears = if dice(n, 18) < 0.25 { 0.0 } else { 0.35 + 0.45 * dice(n, 19) };
        let keeps = (0.95 - hears) * (0.45 + 0.55 * sharp);
        let born: [f32; POINTS] = from_fn(|i| self.main[i] - mean);
        let live = born.map(|b| K::EchoAlive.get() * (keeps + hears) * b);
        self.rings.insert(0, Ring {
            away,
            shape: from_fn(|i| born[i] - live[i]),
            born,
            live,
            keeps,
            hears,
            sharp,
            strength: 0.0,
            most: 0.40 + 0.60 * dice(n, 10),
            pace: 0.8 + 0.4 * dice(n, 11),
            rests: (0.10 + 0.35 * dice(n, 12), if dice(n, 13) < 0.3 { 2.0 + 5.0 * dice(n, 14) } else { 0.0 }),
            lobes: ((2.0 + 4.0 * dice(n, 15)).floor(), TAU * dice(n, 16)),
            goes: 1.0,
            pressed: 0.0,
        });
    }

    pub(super) fn live(&self) -> bool {
        self.rings.iter().any(|r| r.strength > super::STILL)
    }

    pub(super) fn draw(&self, heard: &mut Heard) {
        heard.lines[0] = packed(|i| self.main[i]);
        heard.echoes[0] = [heard.scope[0].min(1.0), 0.0, 0.0, 0.0];
        for (i, r) in self.rings.iter().enumerate().take(LINES - 1) {
            heard.lines[i + 1] = packed(|p| r.at(p));
            heard.echoes[i + 1] = [r.strength, r.pressed, r.sharp, 0.0];
        }
    }
}

impl Ring {
    fn at(&self, point: usize) -> f32 {
        self.away + self.shape[point] + self.live[point]
    }
}

/// Two points to a number, as `point_of` in scope.wgsl reads them.
fn packed(at: impl Fn(usize) -> f32) -> [[u32; 4]; POINTS / 8] {
    let half = |i: usize| ((at(i) / FURTHEST).clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
    from_fn(|i| from_fn(|j| half(8 * i + 2 * j) | half(8 * i + 2 * j + 1) << 16))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_so_far_off_the_canvas_is_found_in_every_direction() {
        for (half, away) in [([280.0f32, 190.0f32], 70.0f32), ([900.0, 60.0], 3.0), ([50.0, 400.0], 260.0), ([1.0, 1.0], 90.0), ([300.0, 300.0], 0.0)] {
            let view = View { half, window: [1280.0, 800.0] };
            for i in 0..POINTS {
                let way = [turn_of(i).sin(), turn_of(i).cos()];
                // (By halving the way there: slow and plain.)
                let off = |r: f32| { let q: [f32; 2] = from_fn(|i| (way[i] * r).abs() - half[i]); q[0].max(0.0).hypot(q[1].max(0.0)) + q[0].max(q[1]).min(0.0) };
                let (mut near, mut far) = (0.0f32, 4000.0f32);
                for _ in 0..40 {
                    let mid = 0.5 * (near + far);
                    if off(mid) < away { near = mid } else { far = mid }
                }
                let (plain, got) = (view.loosened(way.map(|v| v * near), away, view.circle()), view.towards(way_of(i), away, view.circle()));
                assert!((plain - got).abs() < 0.02, "{half:?} {away} px, point {i}: {got}, not {plain}");
            }
        }
    }

    const VIEW: View = View { half: [280.0, 190.0], window: [1280.0, 800.0] };

    /// `seconds` of a beat of two a second that throws the main line out in spikes; `look` at every frame.
    fn play(e: &mut Echoes, seconds: f32, fire: f32, view: View, mut look: impl FnMut(&Echoes)) {
        for f in 0..(seconds * 60.0) as usize {
            let kick = (-((f % 30) as f32) / 8.0).exp();
            let line = |turn: f32| 0.036 + 0.09 * kick * (0.5 + 0.5 * (turn * 21.0).sin());
            e.advance(1.0 / 60.0, Drive { loud: (fire > 0.0) as u8 as f32, fire, wild: 0.0, kick, speed: 1.0, edge: 0.3 }, &view, line);
            look(e);
        }
    }

    fn shown(e: &Echoes) -> usize {
        e.rings.iter().filter(|r| r.strength > 0.05).count()
    }

    #[test]
    fn no_two_ever_cross_however_hard_the_line_is_thrown_out() {
        let mut most = 0;
        play(&mut Echoes::new(), 90.0, 0.95, VIEW, |e| {
            most = most.max(shown(e));
            let mut within = e.main;
            for r in &e.rings {
                assert!((0..POINTS).all(|i| r.at(i) > within[i]));
                within = from_fn(|i| r.at(i));
            }
        });
        assert!(most >= 4, "{most}");
    }

    #[test]
    fn they_go_outwards_and_leave_by_the_windows_border() {
        let (mut last, mut gone) = (Vec::<(f32, f32)>::new(), 0);
        let far = VIEW.far().0;
        play(&mut Echoes::new(), 90.0, 0.95, VIEW, |e| {
            // (Each is known by how strong it may get: the dice give no two the same.)
            let now: Vec<(f32, f32)> = e.rings.iter().map(|r| (r.most, r.away)).collect();
            for (which, was) in &last {
                match now.iter().find(|(w, _)| w == which) {
                    Some((_, is)) => assert!(is > &(was - 0.004), "{is} {was}"),
                    None => {
                        gone += 1;
                        assert!(*was > 0.95 * far, "{was} {far}");
                    }
                }
            }
            last = now;
        });
        assert!(gone > 3, "{gone}");
    }

    #[test]
    fn they_keep_moving_to_the_sound_until_they_have_gone_and_no_two_are_drawn_alike() {
        let mut e = Echoes::new();
        let (far, mut sharp, mut rough) = (VIEW.far().0, Vec::new(), 0.0f32);
        play(&mut e, 60.0, 0.95, VIEW, |e| for r in &e.rings {
            sharp.push(r.sharp);
            if r.away > 0.8 * far && r.hears > 0.0 {
                rough = rough.max((1..POINTS).map(|i| (r.live[i] - r.live[i - 1]).abs()).fold(0.0, f32::max));
            }
        });
        let (least, most) = sharp.iter().fold((1.0f32, 0.0f32), |(a, b), &s| (a.min(s), b.max(s)));
        assert!(rough > 0.002 && most - least > 0.4, "{rough} {least} {most}");
    }

    #[test]
    fn a_calm_song_a_zoomed_in_view_and_silence_have_none() {
        let mut most = 0;
        play(&mut Echoes::new(), 60.0, 0.1, VIEW, |e| most = most.max(shown(e)));
        play(&mut Echoes::new(), 60.0, 0.95, View { half: [600.0, 390.0], ..VIEW }, |e| most = most.max(shown(e)));
        assert_eq!(most, 0);
        let mut e = Echoes::new();
        play(&mut e, 30.0, 0.95, VIEW, |_| ());
        assert!(e.live());
        play(&mut e, 9.0, 0.0, VIEW, |_| ());
        assert!(!e.live() && e.rings.is_empty());
    }
}
