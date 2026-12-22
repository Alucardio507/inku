//! The pointer's wake: the living background is a liquid, and a pointer moving over it drags it
//! along; it swirls and flows back on its own (drawn by wake.wgsl). Nothing on the canvas moves,
//! and nothing at all while a stroke is drawn.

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

#[derive(Clone, Copy, Default)]
struct Push {
    at: [f32; 2],
    way: [f32; 2],
    age: f32,
    strength: f32,
}

#[derive(Clone, Default)]
pub(super) struct Wake {
    /// Newest first: the one under way.
    pushes: [Push; PUSHES],
    last: Option<[f32; 2]>,
}

impl Wake {
    /// Move on by `dt` seconds, the pointer at `pointer` (screen px; None: away, or busy).
    pub(super) fn advance(&mut self, dt: f32, pointer: Option<[f32; 2]>) {
        for p in &mut self.pushes {
            p.age += dt;
            p.strength *= (-dt / FADE).exp();
            if p.strength < 0.01 {
                *p = Push::default();
            }
        }
        if let (Some(from), Some(to)) = (self.last, pointer) {
            let way = [to[0] - from[0], to[1] - from[1]];
            let far = way[0].hypot(way[1]);
            // (One frame across half the window is a jump, not a movement.)
            if far > 0.3 && far < 400.0 && dt > 0.0 {
                let p = self.pushes[0];
                if p.strength == 0.0 || p.age > BEAT || (to[0] - p.at[0]).hypot(to[1] - p.at[1]) > STEP {
                    self.pushes.copy_within(..PUSHES - 1, 1);
                    self.pushes[0] = Push { at: to, ..Push::default() };
                }
                // Slowly it is a touch, fast a sweep; it takes a moment to get going.
                let p = &mut self.pushes[0];
                let speed = far / dt;
                let goal = MOST * (speed / 900.0).min(1.0).sqrt();
                let k = 1.0 - (-dt / 0.03).exp();
                for (now, way) in p.way.iter_mut().zip(way) {
                    *now += (way / far * goal - *now) * k;
                }
                p.at = to;
                p.strength = 1.0;
            }
        }
        self.last = pointer;
    }

    pub(super) fn live(&self) -> bool {
        self.pushes.iter().any(|p| p.strength > 0.0)
    }

    /// For the shader: where, how wide and how strong; the way.
    pub(super) fn drawn(&self) -> [[f32; 4]; PUSHES * 2] {
        std::array::from_fn(|i| {
            let p = &self.pushes[i / 2];
            if i % 2 == 0 { [p.at[0], p.at[1], WIDE + SPREAD * p.age, p.strength] } else { [p.way[0], p.way[1], 0.0, 0.0] }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_follows_the_pointer_and_flows_back() {
        let mut w = Wake::default();
        w.advance(0.01, Some([100.0, 100.0]));
        w.advance(0.01, Some([100.0, 100.0]));
        assert!(!w.live(), "a pointer at rest stirs nothing");
        for i in 0..30 {
            w.advance(0.01, Some([100.0 + 10.0 * i as f32, 100.0]));
        }
        let [at, way] = [w.drawn()[0], w.drawn()[1]];
        assert!(w.live() && at[0] == 390.0 && way[0] > 10.0 && way[1] == 0.0, "{at:?} {way:?}");
        for _ in 0..400 {
            w.advance(0.01, Some([390.0, 100.0]));
        }
        assert!(!w.live());
    }

    #[test]
    fn a_jump_is_no_movement() {
        let mut w = Wake::default();
        w.advance(0.01, Some([0.0, 0.0]));
        w.advance(0.01, Some([900.0, 0.0]));
        w.advance(0.01, None);
        w.advance(0.01, Some([300.0, 0.0]));
        assert!(!w.live());
    }
}
