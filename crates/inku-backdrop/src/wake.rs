//! The pointer's wake: the living background is a liquid, and a pointer moving over it drags it
//! along; it swirls and flows back on its own. Pressed, it sinks in: the liquid is drawn down under it for as
//! long as it is held and springs back when let go, and both send a ripple out (all drawn by wake.wgsl).
//! Presses add up: each has its own ripple, those in one place dig deeper, and quick ones throw
//! ever bigger waves. Moving the view is no press and stirs nothing.
//! What was stirred stays where it is on the canvas, however the view moves. Nothing on the canvas moves,
//! and nothing at all for a press that began well inside it.

/// Pushes remembered; the shader has as many.
const PUSHES: usize = 12;
/// One is let go of and the next begun after this far (px) or this long (s).
const STEP: f32 = 34.0;
const BEAT: f32 = 0.07;
/// How long a push takes to flow back (s), how wide it is at first and how fast it spreads (px, px/s).
const FADE: f32 = 0.55;
const WIDE: f32 = 58.0;
const SPREAD: f32 = 60.0;
/// The furthest one push drags (px).
const MOST: f32 = 46.0;

/// The dent springs like a taut skin (how fast, radians/s; how soon it comes to rest, 1 = without
/// swinging), and is this wide (px).
const SPRING: f32 = 17.0;
const DAMPED: f32 = 0.42;
const DENT: f32 = 130.0;
/// Dents at once; a press this near (px) to one digs that one deeper; as deep and as far up as one gets.
const DENTS: usize = 4;
const NEAR: f32 = 90.0;
const DEEPEST: f32 = 2.3;
const HIGHEST: f32 = 0.9;
/// How hard one press shoves (a dent's depth a second), and how much bigger each quick press after another
/// makes its wave, up to so many of them, forgotten in so long (s).
const SHOVE: f32 = 7.0;
const MORE: f32 = 0.22;
const MOST_MORE: f32 = 6.0;
const FORGOTTEN: f32 = 0.8;
/// Ripples at once, how fast they go (px/s) and how long they last (s).
const RIPPLES: usize = 16;
const FAST: f32 = 620.0;
const LAST: f32 = 0.95;

/// How many numbers of four the shader gets.
pub(super) const DRAWN: usize = PUSHES * 2 + DENTS + RIPPLES;

/// Where the pointer is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pointer {
    /// On the canvas (its px).
    pub(super) at: [f32; 2],
    /// On the screen (px): the canvas moving under a pointer at rest is no movement of it.
    pub(super) screen: [f32; 2],
    /// The background shows there.
    pub(super) seen: bool,
    pub(super) pressed: bool,
    /// Presses so far: a quick one may be over before a frame sees it.
    pub(super) presses: u32,
}

/// The ring a press or its end sends out.
#[derive(Clone, Copy, Default)]
struct Ripple {
    at: [f32; 2],
    age: f32,
    strength: f32,
}

/// Where the liquid is drawn down: where (on the canvas), how deep, how fast that grows.
#[derive(Clone, Copy, Default)]
struct Dent {
    at: [f32; 2],
    deep: f32,
    sinks: f32,
}

impl Dent {
    fn live(&self) -> bool {
        self.deep != 0.0 || self.sinks != 0.0
    }
}

#[derive(Clone, Copy, Default)]
struct Push {
    /// (On the canvas; the way it went in px of the world, see `world` in backdrop.wgsl.)
    at: [f32; 2],
    way: [f32; 2],
    age: f32,
    strength: f32,
}

#[derive(Clone, Default)]
pub(super) struct Wake {
    /// Newest first: the one under way.
    pushes: [Push; PUSHES],
    last: Option<Pointer>,
    /// Presses seen so far, None: not yet looked.
    presses: Option<u32>,
    dents: [Dent; DENTS],
    /// The one the pointer holds down.
    held: Option<usize>,
    /// How many quick presses there were lately (fading).
    many: f32,
    ripples: [Ripple; RIPPLES],
}

impl Wake {
    /// Move on by `dt` seconds. `zoom`: px per canvas px; `pointer`: None = away.
    pub(super) fn advance(&mut self, dt: f32, zoom: f32, pointer: Option<Pointer>) {
        for p in &mut self.pushes {
            p.age += dt;
            p.strength *= (-dt / FADE).exp();
            if p.strength < 0.01 {
                *p = Push::default();
            }
        }
        for r in &mut self.ripples {
            r.age += dt;
            if r.age > LAST {
                r.strength = 0.0;
            }
        }
        // (It counts where it began: a stroke that starts on the canvas leaves the background be.)
        self.many *= (-dt / FORGOTTEN).exp();
        let down = pointer.is_some_and(|p| p.pressed);
        if let Some(p) = pointer {
            let before = self.presses.replace(p.presses).unwrap_or(p.presses);
            for _ in 0..p.presses.wrapping_sub(before).min(4) {
                if p.seen {
                    self.press(p.at, zoom);
                } else {
                    self.held = None;
                }
            }
        }
        if let Some(i) = self.held {
            if let Some(p) = pointer {
                self.dents[i].at = p.at;
            }
            if !down {
                self.held = None;
                self.send(self.dents[i].at, 0.55 * self.bigger());
            }
        }
        // (In small steps: a slow frame must not fling it.)
        let many = (dt / 0.004).ceil().max(1.0);
        for (i, d) in self.dents.iter_mut().enumerate() {
            let held = self.held == Some(i);
            for _ in 0..many as usize {
                let pull = SPRING * SPRING * (held as u8 as f32 - d.deep) - 2.0 * DAMPED * SPRING * d.sinks;
                d.sinks += pull * dt / many;
                d.deep += d.sinks * dt / many;
            }
            if !held && d.deep.abs() < 0.003 && d.sinks.abs() < 0.05 {
                (d.deep, d.sinks) = (0.0, 0.0);
            }
        }
        // (Pressed, it drags along more.)
        let stirs = |p: &Pointer| if p.pressed { self.held.is_some() } else { p.seen };
        if let (Some(from), Some(to)) = (self.last, pointer.filter(stirs)) {
            let way = [(to.at[0] - from.at[0]) * zoom, (to.at[1] - from.at[1]) * zoom];
            let far = way[0].hypot(way[1]);
            let moved = (to.screen[0] - from.screen[0]).hypot(to.screen[1] - from.screen[1]);
            // (One frame across half the window is a jump, not a movement.)
            if moved > 0.3 && far > 0.3 && far < 400.0 && dt > 0.0 && stirs(&from) {
                let p = self.pushes[0];
                if p.strength == 0.0 || p.age > BEAT || (to.at[0] - p.at[0]).hypot(to.at[1] - p.at[1]) * zoom > STEP {
                    self.pushes.copy_within(..PUSHES - 1, 1);
                    self.pushes[0] = Push { at: to.at, ..Push::default() };
                }
                // Slowly it is a touch, fast a sweep; it takes a moment to get going.
                let p = &mut self.pushes[0];
                let speed = far.min(2.0 * moved) / dt;
                let goal = MOST * if self.held.is_some() { 1.5 } else { 1.0 } * (speed / 900.0).min(1.0).sqrt();
                let k = 1.0 - (-dt / 0.03).exp();
                for (now, way) in p.way.iter_mut().zip(way) {
                    *now += (way / far * goal - *now) * k;
                }
                p.at = to.at;
                p.strength = 1.0;
            }
        }
        self.last = pointer;
    }

    /// One more press: it digs into the dent that is there already, or makes its own.
    fn press(&mut self, at: [f32; 2], zoom: f32) {
        let away = |d: &Dent| (d.at[0] - at[0]).hypot(d.at[1] - at[1]) * zoom;
        let here = (0..DENTS).filter(|&i| self.dents[i].live() && away(&self.dents[i]) < NEAR).min_by(|&a, &b| away(&self.dents[a]).total_cmp(&away(&self.dents[b])));
        // (With none free, the flattest makes way.)
        let i = here.unwrap_or_else(|| (0..DENTS).min_by(|&a, &b| self.dents[a].deep.abs().total_cmp(&self.dents[b].deep.abs())).expect("some"));
        if here.is_none() {
            self.dents[i] = Dent::default();
        }
        let more = self.bigger();
        let d = &mut self.dents[i];
        d.at = at;
        d.sinks = d.sinks.max(0.0) + SHOVE * more;
        self.held = Some(i);
        self.send(at, more);
        self.many = (self.many + 1.0).min(MOST_MORE);
    }

    /// How much bigger the next wave is for the quick presses before it.
    fn bigger(&self) -> f32 {
        1.0 + MORE * self.many
    }

    fn send(&mut self, at: [f32; 2], strength: f32) {
        self.ripples.rotate_right(1);
        self.ripples[0] = Ripple { at, age: 0.0, strength };
    }

    pub(super) fn live(&self) -> bool {
        self.held.is_some() || self.dents.iter().any(Dent::live) || self.pushes.iter().any(|p| p.strength > 0.0) || self.ripples.iter().any(|r| r.strength > 0.0)
    }

    /// For the shader, `world` leading there from the canvas. Each push: where, how wide and how strong;
    /// the way. Each dent: where, how wide, how deep. Each ripple: where, how far out, how strong.
    pub(super) fn drawn(&self, world: impl Fn([f32; 2]) -> [f32; 2]) -> [[f32; 4]; DRAWN] {
        let on = |at: [f32; 2], wide: f32, strong: f32| {
            let [x, y] = world(at);
            [x, y, wide, strong]
        };
        std::array::from_fn(|i| match i.checked_sub(PUSHES * 2) {
            None if i % 2 == 0 => {
                let p = &self.pushes[i / 2];
                on(p.at, WIDE + SPREAD * p.age, p.strength)
            }
            None => [self.pushes[i / 2].way[0], self.pushes[i / 2].way[1], 0.0, 0.0],
            Some(k) if k < DENTS => {
                let d = &self.dents[k];
                // (Ever harder to push further, or the picture would fold over.)
                let most = if d.deep > 0.0 { DEEPEST } else { HIGHEST };
                on(d.at, DENT * (1.0 + 0.12 * d.deep.clamp(0.0, 3.0)), most * (d.deep / most).tanh())
            }
            Some(k) => {
                let r = &self.ripples[k - DENTS];
                let left = (1.0 - r.age / LAST).max(0.0);
                // (Quick at first, slowing as it spreads.)
                on(r.at, FAST * r.age * (1.0 - 0.35 * r.age / LAST), r.strength * left * left)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn over(x: f32) -> Option<Pointer> {
        Some(Pointer { at: [x, 100.0], screen: [x, 100.0], seen: true, pressed: false, presses: 0 })
    }

    fn press(x: f32, seen: bool, presses: u32) -> Option<Pointer> {
        Some(Pointer { at: [x, 0.0], screen: [x, 0.0], seen, pressed: true, presses })
    }

    fn lifted(x: f32, presses: u32) -> Option<Pointer> {
        press(x, true, presses).map(|p| Pointer { pressed: false, ..p })
    }

    #[test]
    fn it_follows_the_pointer_and_flows_back() {
        let mut w = Wake::default();
        w.advance(0.01, 1.0, over(100.0));
        w.advance(0.01, 1.0, over(100.0));
        assert!(!w.live(), "a pointer at rest stirs nothing");
        for i in 0..30 {
            w.advance(0.01, 1.0, over(100.0 + 10.0 * i as f32));
        }
        let drawn = w.drawn(|at| at);
        let [at, way] = [drawn[0], drawn[1]];
        assert!(w.live() && at[0] == 390.0 && way[0] > 10.0 && way[1] == 0.0, "{at:?} {way:?}");
        for _ in 0..400 {
            w.advance(0.01, 1.0, over(390.0));
        }
        assert!(!w.live());
    }

    #[test]
    fn a_jump_is_no_movement_and_nor_is_the_view_going_by() {
        let mut w = Wake::default();
        for p in [over(0.0), over(900.0), None, over(300.0)] {
            w.advance(0.01, 1.0, p);
        }
        assert!(!w.live());
        for i in 0..30 {
            w.advance(0.01, 1.0, over(300.0).map(|p| Pointer { at: [300.0 + 10.0 * i as f32, 100.0], ..p }));
        }
        assert!(!w.live());
    }

    #[test]
    fn a_press_sinks_in_and_springs_back() {
        let mut w = Wake::default();
        w.advance(0.01, 1.0, lifted(50.0, 0));
        (0..100).for_each(|_| w.advance(0.01, 1.0, press(50.0, true, 1)));
        assert!(w.dents[0].at[0] == 50.0 && (w.dents[0].deep - 1.0).abs() < 0.05, "{}", w.dents[0].deep);
        // It goes with the pointer, over the canvas too, and swings past its rest when let go.
        w.advance(0.01, 1.0, press(60.0, false, 1));
        assert_eq!(w.drawn(|at| at)[PUSHES * 2][0], 60.0);
        let least = (0..60).map(|_| { w.advance(0.01, 1.0, lifted(60.0, 1)); w.dents[0].deep }).fold(1.0, f32::min);
        assert!((-0.4..-0.05).contains(&least), "{least}");
        (0..300).for_each(|_| w.advance(0.01, 1.0, lifted(60.0, 1)));
        assert!(!w.live());
        // One that begins on the canvas is a stroke: nothing moves.
        for i in 0..50 {
            w.advance(0.01, 1.0, press(100.0 + i as f32, false, 2));
        }
        assert!(!w.live());
    }

    /// Clicks shorter than a frame, seven a second: each has its ripple, and together they do more than one.
    #[test]
    fn quick_presses_add_up() {
        let deepest = |clicks: u32, apart: f32| {
            let mut w = Wake::default();
            w.advance(0.01, 1.0, lifted(50.0, 0));
            let mut deep = 0.0f32;
            for i in 0..clicks * 14 {
                let n = i / 14;
                w.advance(0.01, 1.0, lifted(50.0 + apart * n as f32, n + 1));
                deep = deep.max(w.dents.iter().fold(0.0, |a, d| a.max(d.deep)));
            }
            (deep, w)
        };
        let ((one, _), (many, w)) = (deepest(1, 0.0), deepest(6, 0.0));
        assert!(many > 1.4 * one, "{one} {many}");
        assert!(w.ripples.iter().filter(|r| r.strength > 0.0).count() >= 10);
        assert!(w.drawn(|at| at)[PUSHES * 2][3] <= DEEPEST);
        // In places apart each has its own.
        let (_, w) = deepest(3, 300.0);
        assert!(w.dents.iter().filter(|d| d.live()).count() >= 2);
    }
}
