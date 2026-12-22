//! Cells that live and die by the beat: Conway's game of life in the background, as sharp squares that
//! grow and shrink (`cells` in living.wgsl). Each step comes with a beat; a note struck lays a few new
//! cells where its pitch belongs (low below, high above), a snare a burst on either side. How large they are is the sound now. It goes by the music alone: the same music, the same cells.

use inku_audio::Sound;

/// Cells each way: a square round the canvas's middle whose far sides meet.
pub(super) const ACROSS: usize = 48;
pub(super) const CELLS: usize = ACROSS * ACROSS;
/// How long a cell takes to swell and to melt away (s).
const SWELLS: f32 = 0.07;
const MELTS: f32 = 0.16;
/// What a note lays down: a glider, which wanders off on its own.
const GLIDER: [(usize, usize); 5] = [(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)];
/// What a snare lays down: a small shape that grows for long.
const BURST: [(usize, usize); 5] = [(1, 0), (2, 0), (0, 1), (1, 1), (1, 2)];
/// Fewer than this and it is fed; notes lay none while there are more than this.
const FEW: usize = 40;
const MANY: usize = 180;

#[derive(Clone)]
pub(super) struct Life {
    alive: Vec<bool>,
    shown: Vec<f32>,
    until: f32,
    beats: u32,
    notes: u32,
    snaps: u32,
    laid: u32,
}

impl Life {
    pub(super) fn new() -> Life {
        Life { alive: vec![false; CELLS], shown: vec![0.0; CELLS], until: 0.0, beats: 0, notes: 0, snaps: 0, laid: 0 }
    }

    /// `on`: is it there at all; `beat`: from beat to beat (s).
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, on: bool, beat: f32) {
        if !on {
            if self.live() {
                self.alive.fill(false);
                self.shown.fill(0.0);
            }
            (self.beats, self.notes, self.snaps, self.laid, self.until) = (sound.beats, sound.notes, sound.snaps, 0, 0.0);
            return;
        }
        if sound.notes != self.notes && self.many() < MANY {
            let side = if self.laid.is_multiple_of(2) { 1.0 } else { -1.0 };
            self.lay(GLIDER, side * (0.14 + 0.05 * (self.laid % 5) as f32), 0.36 - 0.72 * sound.note);
        }
        self.notes = sound.notes;
        if sound.snaps != self.snaps && self.many() < MANY {
            let up = 0.10 * (self.laid % 5) as f32 - 0.20;
            self.lay(BURST, 0.30, up);
            self.lay(BURST, -0.30, up);
        }
        self.snaps = sound.snaps;
        // (A beat brings the next step at once; between two there is one of its own.)
        self.until -= dt;
        if sound.beats != self.beats && self.until < 0.35 * beat || self.until <= 0.0 {
            self.step();
            self.until = 0.5 * beat.clamp(0.3, 1.1);
            if self.many() < FEW {
                let k = self.laid as f32;
                self.lay(GLIDER, 0.42 * (2.4 * k).sin(), 0.30 * (2.4 * k).cos());
            }
        }
        self.beats = sound.beats;
        for (shown, &alive) in self.shown.iter_mut().zip(&self.alive) {
            let (goal, tau) = if alive { (1.0, SWELLS) } else { (0.0, MELTS) };
            *shown += (goal - *shown) * (1.0 - (-dt / tau).exp());
        }
    }

    fn many(&self) -> usize {
        self.alive.iter().filter(|&&a| a).count()
    }

    /// A few cells there (-0.5..0.5 of the square), a glider headed away from the canvas.
    fn lay(&mut self, what: [(usize, usize); 5], x: f32, y: f32) {
        let at = |v: f32| ((v + 0.5) * ACROSS as f32) as usize + ACROSS;
        for (i, j) in what {
            let (i, j) = (if x < 0.0 { 2 - i } else { i }, if y < 0.0 { 2 - j } else { j });
            self.alive[(at(y) + j) % ACROSS * ACROSS + (at(x) + i) % ACROSS] = true;
        }
        self.laid += 1;
    }

    fn step(&mut self) {
        let beside = |x: usize, y: usize| {
            let near = [ACROSS - 1, 0, 1];
            near.iter().flat_map(|dy| near.iter().map(move |dx| (dx, dy))).filter(|&(dx, dy)| (*dx, *dy) != (0, 0) && self.alive[(y + dy) % ACROSS * ACROSS + (x + dx) % ACROSS]).count()
        };
        self.alive = (0..CELLS).map(|i| matches!((self.alive[i], beside(i % ACROSS, i / ACROSS)), (_, 3) | (true, 2))).collect();
    }

    pub(super) fn live(&self) -> bool {
        self.shown.iter().any(|&s| s > super::STILL)
    }

    /// For living.wgsl: four cells in a number, a byte each.
    pub(super) fn drawn(&self) -> [[u32; 4]; CELLS / 16] {
        std::array::from_fn(|i| std::array::from_fn(|j| u32::from_le_bytes(std::array::from_fn(|k| (self.shown[i * 16 + j * 4 + k] * 255.0 + 0.5) as u8))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_glider_goes_its_way_as_it_should() {
        let mut life = Life::new();
        life.lay(GLIDER, 0.1, 0.1);
        let before = life.alive.clone();
        (0..4).for_each(|_| life.step());
        // (One down and one to the side in four steps.)
        assert!((0..CELLS).all(|i| before[i] == life.alive[(i / ACROSS + 1) % ACROSS * ACROSS + (i % ACROSS + 1) % ACROSS]));
    }

    #[test]
    fn it_lives_while_it_is_on_never_jumps_and_the_same_music_makes_the_same_cells() {
        let run = || {
            let mut life = Life::new();
            for i in 0..2000u32 {
                let before = life.shown.clone();
                life.advance(0.01, &Sound { beats: i / 50, notes: i / 25, note: (i / 25 % 7) as f32 / 7.0, ..Sound::default() }, true, 0.5);
                assert!(before.iter().zip(&life.shown).all(|(a, b)| (a - b).abs() < 0.16));
            }
            life
        };
        let mut life = run();
        assert!(life.many() >= 5 && life.many() < CELLS / 3 && life.alive == run().alive, "{}", life.many());
        life.advance(0.01, &Sound::default(), false, 0.5);
        assert!(!life.live());
    }
}
