//! Notes that last (notes.wgsl). Each of the twelve notes has a place round the canvas, always
//! the same, and a place in the picture's range of colours (`colours`), those that go together
//! side by side. One that is held grows a petal of light there: it rises and sinks as the note
//! does, frays where the sound is rough and sways with its vibrato; let go of, it comes loose and
//! drifts away. Only notes that say something have one: held for longer than a beat, clear of the
//! rest, and not there all the time anyway.

use super::super::tune::K;
use super::Heard;
use inku_audio::Sound;

/// A long note sounds at least this long (s), however quick the beat.
const LEAST: f32 = 0.55;
/// As many at once at most.
const MOST: usize = 3;
/// How strongly it has to sound next to the strongest, to begin and to go on.
const BEGINS: f32 = 0.5;
const GOES_ON: f32 = 0.28;

#[derive(Clone, Copy, Default)]
struct Long {
    /// For how long it has been strong enough (s); is it held.
    strong_for: f32,
    held: bool,
    /// How much of it there was over the last ten seconds or so, 0..1: one that always sounds says
    /// nothing new.
    usual: f32,
    /// How strong it is right now: its petal rises and sinks with it.
    level: f32,
    /// Since it began (s), how strong it is shown, how far it has come loose.
    age: f32,
    shown: f32,
    loose: f32,
}

#[derive(Clone, Default)]
pub(super) struct Notes {
    all: [Long; 12],
}

impl Notes {
    /// `loud`: how loud it is, 0..1; `beat`: from beat to beat (s).
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, loud: f32, beat: f32) {
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        let most = sound.notes_now.iter().fold(0.0f32, |a, &b| a.max(b));
        // Only where notes can be told apart: in a wall of sound none of them is a long one.
        let many: f32 = sound.notes_now.iter().sum::<f32>() / most.max(1e-3);
        let told = super::smoothstep(6.0, 3.0, many) * super::smoothstep(0.75, 0.35, sound.rough);
        let held = self.all.iter().filter(|n| n.held).count();
        let mut room = MOST.saturating_sub(held);
        for (note, &now) in self.all.iter_mut().zip(&sound.notes_now) {
            let near = if most > 0.05 { now / most } else { 0.0 };
            note.usual += (near - note.usual) * k(9.0);
            note.level += (near * loud - note.level) * k(0.09);
            note.strong_for = if near > BEGINS { note.strong_for + dt } else { 0.0 };
            if note.held {
                note.held = near > GOES_ON;
            } else if note.strong_for > (K::PetalHeld.get() * beat).max(LEAST.min(K::PetalHeld.get())) && told > 0.3 && room > 0 && (note.loose < 0.25 || note.shown < 0.05) {
                // (One that has only just been let go of is caught again where it is.)
                if note.shown < 0.05 {
                    note.age = 0.0;
                }
                note.held = true;
                room -= 1;
            }
            if note.held {
                note.age += dt;
                note.loose -= note.loose * k(0.2);
                note.shown += (told * (1.0 - 0.75 * super::smoothstep(0.35, 0.85, note.usual)) * (0.25 + 0.75 * loud) - note.shown) * k(0.3);
            } else if note.shown > 0.0 {
                note.loose += dt;
                note.shown -= note.shown * k(0.7);
                if note.shown < 0.5 * super::STILL {
                    *note = Long { strong_for: note.strong_for, usual: note.usual, ..Long::default() };
                }
            }
        }
    }

    pub(super) fn live(&self) -> bool {
        self.all.iter().any(|n| n.shown > super::STILL)
    }

    /// `much`: how much of them there is now, 0..1; `beat`: from beat to beat (s); `rough`: how rough the sound is, 0..1; Half of the twelve are in the one ink, half in the other.
    pub(super) fn draw(&self, much: f32, beat: f32, rough: f32, heard: &mut Heard) {
        for (i, (note, to)) in self.all.iter().zip(&mut heard.long).enumerate() {
            let other = (i >= 6) as u8 as f32;
            *to = [[note.shown * much, note.age, note.loose, beat], [1.0 - other, other, note.level, rough]];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_long_note_grows_a_petal_and_it_goes_when_let_go() {
        let playing = |notes: &[usize]| Sound { notes_now: std::array::from_fn(|i| notes.contains(&i) as u8 as f32), ..Sound::default() };
        let mut notes = Notes::default();
        let run = |notes: &mut Notes, sound: &Sound, seconds: f32| (0..(seconds * 100.0) as usize).for_each(|_| notes.advance(0.01, sound, 1.0, 0.4));
        for i in 0..12 {
            run(&mut notes, &playing(&[i]), 0.3);
        }
        assert!(!notes.live());
        run(&mut notes, &playing(&[3, 4]), 3.0);
        assert!(notes.all[3].shown > 0.6 && notes.all[4].shown > 0.6 && notes.all[5].shown == 0.0);
        assert!((2.2..2.7).contains(&notes.all[3].age), "{}", notes.all[3].age);
        run(&mut notes, &playing(&[4]), 0.5);
        assert!(notes.all[3].loose > 0.4 && notes.all[3].shown < 0.6 && notes.all[4].held);
        run(&mut notes, &Sound::default(), 5.0);
        assert!(!notes.live());
        // Everything at once is no long note, and one that never stops fades from view.
        run(&mut notes, &playing(&[0, 1, 2, 3, 4, 5, 6, 7]), 3.0);
        assert!(!notes.live());
        run(&mut notes, &playing(&[6]), 3.0);
        let new = notes.all[6].shown;
        run(&mut notes, &playing(&[6]), 30.0);
        assert!(new > 0.5 && notes.all[6].shown < 0.5 * new, "{new} {}", notes.all[6].shown);
    }
}
