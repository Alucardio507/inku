//! Notes that last (notes.wgsl). Each of the twelve notes has a place round the canvas and a
//! colour, always the same (`wheel`), those that go together side by side. One that is held grows
//! a petal of light there, a second and a third line in it as the beats go by; let go of, it comes
//! loose and drifts away. So the petals of a song show the notes it is made of.

use super::Heard;
use inku_audio::Sound;

/// A note that sounds this long is a long one (s).
const LONG: f32 = 0.45;
/// How strongly it has to sound next to the strongest, to begin and to go on.
const BEGINS: f32 = 0.5;
const GOES_ON: f32 = 0.28;

#[derive(Clone, Copy, Default)]
struct Long {
    /// For how long it has been strong enough (s); is it held.
    strong_for: f32,
    held: bool,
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
    /// `loud`: how loud it is, 0..1.
    pub(super) fn advance(&mut self, dt: f32, sound: &Sound, loud: f32) {
        let k = |tau: f32| 1.0 - (-dt / tau).exp();
        let most = sound.notes_now.iter().fold(0.0f32, |a, &b| a.max(b));
        // (Among many at once each is less, or it is all petals.)
        let many: f32 = sound.notes_now.iter().sum::<f32>() / most.max(1e-3);
        let share = (2.4 / many.max(1.0)).min(1.0);
        for (note, &now) in self.all.iter_mut().zip(&sound.notes_now) {
            let near = if most > 0.05 { now / most } else { 0.0 };
            note.strong_for = if near > BEGINS { note.strong_for + dt } else { 0.0 };
            if note.held {
                note.held = near > GOES_ON;
            } else if note.strong_for > LONG && (note.loose < 0.25 || note.shown < 0.05) {
                // (One that has only just been let go of is caught again where it is.)
                if note.shown < 0.05 {
                    note.age = 0.0;
                }
                note.held = true;
            }
            if note.held {
                note.age += dt;
                note.loose -= note.loose * k(0.2);
                note.shown += (near.sqrt() * share * (0.35 + 0.65 * loud) - note.shown) * k(0.25);
            } else if note.shown > 0.0 {
                note.loose += dt;
                note.shown -= note.shown * k(0.7);
                if note.shown < 0.5 * super::STILL {
                    *note = Long { strong_for: note.strong_for, ..Long::default() };
                }
            }
        }
    }

    pub(super) fn live(&self) -> bool {
        self.all.iter().any(|n| n.shown > super::STILL)
    }

    /// `beat`: from beat to beat (s).
    pub(super) fn draw(&self, beat: f32, heard: &mut Heard) {
        for (i, (note, to)) in self.all.iter().zip(&mut heard.long).enumerate() {
            let [a, b] = wheel(i as f32);
            *to = [[note.shown, note.age, note.loose, beat], [a, b, 0.0, 0.0]];
        }
    }
}

/// The colour that belongs to a place on the circle of fifths (0..12, as `Sound::notes_now`), as a
/// direction in OKLab's a and b: from green through blue, violet and rose to amber. (The olives
/// and limes between amber and green are left out: they look like dirt.)
pub(super) fn wheel(place: f32) -> [f32; 2] {
    let hue = (150.0 + 23.75 * place.rem_euclid(12.0)).to_radians();
    [hue.cos(), hue.sin()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_long_note_grows_a_petal_and_it_goes_when_let_go() {
        let playing = |notes: &[usize]| Sound { notes_now: std::array::from_fn(|i| notes.contains(&i) as u8 as f32), ..Sound::default() };
        let mut notes = Notes::default();
        let run = |notes: &mut Notes, sound: &Sound, seconds: f32| (0..(seconds * 100.0) as usize).for_each(|_| notes.advance(0.01, sound, 1.0));
        for i in 0..12 {
            run(&mut notes, &playing(&[i]), 0.3);
        }
        assert!(!notes.live());
        run(&mut notes, &playing(&[3, 4]), 3.0);
        assert!(notes.all[3].shown > 0.8 && notes.all[4].shown > 0.8 && notes.all[5].shown == 0.0);
        assert!((2.3..2.7).contains(&notes.all[3].age), "{}", notes.all[3].age);
        run(&mut notes, &playing(&[4]), 0.5);
        assert!(notes.all[3].loose > 0.4 && notes.all[3].shown < 0.6 && notes.all[4].held);
        run(&mut notes, &Sound::default(), 5.0);
        assert!(!notes.live());
    }
}
