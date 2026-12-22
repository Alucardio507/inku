//! The mood of the background: what changes over seconds and minutes rather than with each hit.
//! `Feel` eases how the music feels (`inku_audio`'s notes, mode, breath) into light and pace.

use inku_audio::Sound;

fn ease(now: &mut f32, goal: f32, dt: f32, tau: f32) {
    *now += (goal - *now) * (1.0 - (-dt / tau).exp());
}

#[derive(Clone)]
pub(super) struct Feel {
    /// The twelve notes, by fifths.
    pub(super) notes: [f32; 12],
    /// -1 = minor, dusky .. 1 = major, light.
    pub(super) valence: f32,
    /// The music holds its breath, and so does everything.
    breath: f32,
    /// Its own slow time.
    drift: f64,
}

impl Feel {
    pub(super) fn new() -> Feel {
        Feel { notes: [0.0; 12], valence: 0.0, breath: 0.0, drift: 0.0 }
    }

    /// `slow_dt`: `dt` at the song's own pace.
    pub(super) fn advance(&mut self, slow_dt: f32, dt: f32, sound: &Sound) {
        for (shown, &heard) in self.notes.iter_mut().zip(&sound.notes_now) {
            ease(shown, heard, dt, if heard > *shown { 0.18 } else { 0.7 });
        }
        ease(&mut self.valence, sound.mode, dt, 3.0);
        let (goal, tau) = if sound.breath { (1.0, 0.09) } else { (0.0, 0.25) };
        ease(&mut self.breath, goal, dt, tau);
        self.drift = (self.drift + (slow_dt * self.pace() * (0.35 + 0.6 * sound.level * sound.volume)) as f64) % super::LAP;
    }

    /// How fast time runs: it all but stands still while the music holds its breath.
    pub(super) fn pace(&self) -> f32 {
        1.0 - 0.92 * self.breath
    }

    pub(super) fn live(&self) -> bool {
        self.notes.iter().any(|&n| n > super::STILL) || self.breath > super::STILL
    }

    pub(super) fn drift(&self) -> f32 {
        self.drift as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_held_breath_stops_time() {
        let mut f = Feel::new();
        let playing = Sound { level: 0.8, ..Sound::default() };
        f.advance(0.01, 0.01, &playing);
        assert!(f.pace() > 0.99);
        for _ in 0..40 {
            f.advance(0.01, 0.01, &Sound { breath: true, ..playing });
        }
        assert!(f.pace() < 0.15);
    }
}
