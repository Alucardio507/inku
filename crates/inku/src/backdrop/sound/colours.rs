//! Which colours the sound is drawn in: few, and each just as it is in the drawing or on the cover of what
//! is playing (`cover`); which of the two leads is a setting, the other steps in where that one has no colour.
//! * a ground for the background: the quiet colour (dark, pale or grey) that covers most of the picture and, in
//!   every other part of the song (from its first or its second on, as the song has it) or where there is no quiet one, its strongest colour, all but flat;
//! * two inks for what is drawn on it, and the main line's: colours of the picture that show on that ground,
//!   else white or near black (on a ground of strong colour the line always is).
//!
//! Nothing is mixed, turned or made richer. Only an ink that could not be seen on the ground gets lighter or
//! darker (`seen_on`), and where no picture has a colour there is none: white or near black.

use super::super::tune::K;

/// A colour of a picture (OKLab) and how much of it that covers, 0..1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in super::super) struct Swatch {
    pub(in super::super) lab: [f32; 3],
    pub(in super::super) weight: f32,
}

type Lab = [f32; 3];

/// An accent covers this much at least, and one that fills the background this much.
const SOME: f32 = 0.02;
const MUCH: f32 = 0.05;
/// A quiet colour that covers this much is a ground.
const QUIET: f32 = 0.20;
/// Colours closer than this (OKLab) are one.
const SAME: f32 = 0.10;
const WHITE: Lab = [0.985, 0.0, 0.0];
const INK: Lab = [0.20, 0.0, 0.0];
/// How far the background goes to its ground: a plain one, a strong colour.
const PLAIN: f32 = 0.93;
const FLAT: f32 = 0.96;

fn rich(c: Lab) -> f32 {
    c[1].hypot(c[2])
}

fn apart(a: Lab, b: Lab) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

/// The colours that make a picture what it is, the most telling first: the strongest that cover
/// something, each clearly another than those before it.
fn accents(picture: &[Swatch]) -> Vec<Swatch> {
    let mut all: Vec<Swatch> = picture.iter().copied().filter(|c| rich(c.lab) > K::Rich.get() && c.weight >= SOME).collect();
    let tells = |c: &Swatch| rich(c.lab) * c.weight.powf(0.25);
    all.sort_by(|a, b| tells(b).total_cmp(&tells(a)));
    let mut found: Vec<Swatch> = Vec::new();
    for c in all {
        if found.iter().all(|f| apart(f.lab, c.lab) > SAME) {
            found.push(c);
        }
    }
    found
}

/// White or near black, whichever is seen better.
fn plain_on(ground: Lab) -> Lab {
    if ground[0] < 0.76 { WHITE } else { INK }
}

/// An ink as it is; one too close to the ground lighter or darker, whichever way there is more room.
fn seen_on(ink: Lab, ground: Lab) -> Lab {
    let seen = K::Contrast.get();
    if apart(ink, ground) >= seen {
        return ink;
    }
    let l = if ground[0] < 0.6 { ground[0] + seen + 0.06 } else { ground[0] - seen - 0.06 };
    in_gamut([l, ink[1], ink[2]])
}

/// A colour a screen can show, of the same hue.
fn in_gamut([l, a, b]: Lab) -> Lab {
    let shows = |k: f32| super::super::linear_of([l, k * a, k * b]).iter().all(|v| (-0.002..=1.002).contains(v));
    let k = (0..=20).map(|i| 1.0 - i as f32 / 20.0).find(|&k| shows(k)).unwrap_or(0.0);
    [l, k * a, k * b]
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Set {
    ground: Lab,
    /// How far the background goes to it, 0..1.
    much: f32,
    /// The bass's, the voice's, the main line's.
    inks: [Lab; 3],
}

fn compose(canvas: &[Swatch], cover: &[Swatch], cover_first: bool, part: u32) -> Set {
    let (first, other) = if cover_first && !cover.is_empty() { (cover, canvas) } else { (canvas, cover) };
    let own = accents(first);
    let lead = if own.is_empty() { accents(other) } else { own };
    let quiet = first.iter().filter(|c| rich(c.lab) < K::Strong.get() && c.weight >= QUIET).max_by(|a, b| a.weight.total_cmp(&b.weight)).map(|c| c.lab);
    let most = first.iter().max_by(|a, b| a.weight.total_cmp(&b.weight)).map_or([0.15, 0.0, 0.0], |c| c.lab);
    let strong = lead.iter().find(|c| rich(c.lab) >= K::Strong.get() && c.weight >= MUCH).map(|c| c.lab);
    let filled = strong.filter(|_| part % 2 == 1 || quiet.is_none());
    let ground = filled.or(quiet).unwrap_or(most);
    let inks: Vec<Lab> = lead.iter().map(|c| c.lab).filter(|&c| apart(c, ground) > SAME).collect();
    let plain = plain_on(ground);
    // (On a filled ground white leads, and one colour goes with it.)
    let (main, second) = match (filled, &inks[..]) {
        (Some(_), [one, ..]) => (plain, *one),
        (Some(_), []) => (plain, plain),
        (None, [one, two, ..]) => (*one, *two),
        (None, [one]) => (*one, *one),
        (None, []) => (plain, plain),
    };
    let line = if filled.is_some() { plain } else {
        // (The one that stands out most; the first, if there is little in it.)
        let stands = |c: Lab, i: f32| apart(c, ground) - 0.06 * i;
        let best = if stands(second, 1.0) > stands(main, 0.0) { second } else { main };
        if apart(best, ground) < K::Contrast.get() { plain } else { best }
    };
    Set { ground, much: if filled.is_some() { FLAT } else { PLAIN }, inks: [main, second, line].map(|c| seen_on(c, ground)) }
}

#[derive(Clone)]
pub(super) struct Colours {
    from: (Vec<Swatch>, Vec<Swatch>, bool, u32),
    /// The knobs that went into it.
    by: [f32; 3],
    goal: Set,
    now: Set,
}

impl Colours {
    pub(super) fn new() -> Colours {
        let set = compose(&[], &[], false, 0);
        Colours { from: Default::default(), by: [0.0; 3], goal: set, now: set }
    }

    /// `cover_first`: the cover's colours lead; `heard`: is there any sound (without, new colours are there at once).
    pub(super) fn advance(&mut self, dt: f32, (canvas, cover, cover_first): (&[Swatch], &[Swatch], bool), part: u32, heard: bool) {
        let by = [K::Rich, K::Strong, K::Contrast].map(K::get);
        if self.by != by || self.from.0 != canvas || self.from.1 != cover || (self.from.2, self.from.3) != (cover_first, part) {
            self.goal = compose(canvas, cover, cover_first, part);
            self.by = by;
            self.from = (canvas.to_vec(), cover.to_vec(), cover_first, part);
        }
        let k = |tau: f32| if heard { 1.0 - (-dt / tau).exp() } else { 1.0 };
        let (now, goal) = (&mut self.now, &self.goal);
        for (now, goal) in now.inks.as_flattened_mut().iter_mut().zip(goal.inks.as_flattened()) {
            *now += (goal - *now) * k(K::InkGlide.get());
        }
        // (All of the window changes with it: gently.)
        for (now, goal) in now.ground.iter_mut().chain([&mut now.much]).zip(goal.ground.iter().chain([&goal.much])) {
            *now += (goal - *now) * k(K::GroundGlide.get());
        }
    }

    /// The bass's ink, the voice's, the main line's (OKLab); last: 1 = that is darker than the ground.
    pub(super) fn inks(&self) -> [[f32; 4]; 3] {
        self.now.inks.map(|[l, a, b]| [l, a, b, smoothly(l < self.now.ground[0])])
    }

    /// For the interface: the ground, no darker or lighter than the background can be, and the first two inks.
    pub(super) fn theme(&self) -> crate::theme::Source {
        let mut ground = self.now.ground;
        ground[0] = ground[0].clamp(super::super::L_FLOOR, super::super::L_CAP);
        crate::theme::Source { ground, inks: [self.now.inks[0], self.now.inks[1]] }
    }

    /// How far the background is one flat colour, 0..1.
    pub(super) fn flat(&self) -> f32 {
        super::smoothstep(PLAIN, FLAT, self.now.much)
    }

    /// One of the background's colours (OKLab) on its way to the ground. `there`: how much sound there is, 0..1.
    pub(super) fn settle(&self, blob: &mut [f32; 4], there: f32) {
        for (c, ground) in blob.iter_mut().zip(self.now.ground) {
            *c += (ground - *c) * self.now.much * K::Covers.get() * there;
        }
        blob[0] = blob[0].clamp(super::super::L_FLOOR, super::super::L_CAP);
    }
}

fn smoothly(on: bool) -> f32 {
    on as u8 as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Lab = [0.60, 0.20, 0.09];
    const BLUE: Lab = [0.50, -0.03, -0.15];
    const NIGHT: Lab = [0.15, 0.0, 0.0];

    fn picture(colours: &[(Lab, f32)]) -> Vec<Swatch> {
        colours.iter().map(|&(lab, weight)| Swatch { lab, weight }).collect()
    }

    #[test]
    fn colours_are_the_pictures_own_and_few() {
        let night = picture(&[(NIGHT, 0.7), (RED, 0.2), (BLUE, 0.1)]);
        let set = compose(&night, &[], false, 0);
        assert_eq!((set.ground, set.inks[0], set.inks[1]), (NIGHT, RED, BLUE));
        assert!(set.much == PLAIN && [RED, BLUE].contains(&set.inks[2]));
        // The next part of the song: red all over, white on it.
        let set = compose(&night, &[], false, 1);
        assert_eq!((set.ground, set.inks), (RED, [WHITE, BLUE, WHITE]));
        assert!(set.much == FLAT);
    }

    #[test]
    fn the_setting_says_which_leads_and_the_other_steps_in() {
        let (canvas, cover) = (picture(&[(NIGHT, 0.5), (RED, 0.5)]), picture(&[(WHITE, 0.6), (BLUE, 0.4)]));
        assert_eq!(compose(&canvas, &cover, false, 0).inks[0], RED);
        let set = compose(&canvas, &cover, true, 0);
        assert_eq!((set.ground, set.inks[0]), (WHITE, BLUE));
        // Without a cover the drawing leads, and a drawing without a colour takes the cover's.
        assert_eq!(compose(&canvas, &[], true, 0).inks[0], RED);
        let set = compose(&canvas[..1], &cover, false, 0);
        assert_eq!((set.ground, set.inks[0]), (NIGHT, BLUE));
    }

    #[test]
    fn whatever_the_colours_the_line_is_seen() {
        for (l, k) in [(0.1, 0.0), (0.5, 0.0), (0.5, 0.15), (0.7, 0.12), (0.9, 0.0), (0.9, 0.12), (0.98, 0.0)] {
            for hue in 0..12 {
                let hue = hue as f32 * 0.52;
                let one = picture(&[([l, k * hue.cos(), k * hue.sin()], 1.0)]);
                for part in 0..2 {
                    let set = compose(&one, &[], false, part);
                    assert!(set.inks.iter().all(|&ink| apart(ink, set.ground) > 0.15), "{set:?}");
                }
            }
        }
    }

    #[test]
    fn a_speck_of_colour_does_not_count() {
        let set = compose(&picture(&[(NIGHT, 0.99), (RED, 0.01)]), &[], false, 1);
        assert!(set.ground == NIGHT && set.inks.iter().all(|&ink| ink == WHITE), "{set:?}");
    }

    #[test]
    fn the_interface_goes_along_and_is_the_drawings_again_in_silence() {
        let night = picture(&[(NIGHT, 0.7), (RED, 0.2), (BLUE, 0.1)]);
        let mut colours = Colours::new();
        colours.advance(0.016, (&night, &[], false), 0, false);
        let quiet = colours.theme();
        assert_eq!((quiet.ground, quiet.inks), (NIGHT, [RED, BLUE]));
        (0..3000).for_each(|_| colours.advance(0.016, (&night, &[], false), 1, true));
        let filled = colours.theme();
        assert!(apart(filled.ground, RED) < 0.01 && apart(filled.inks[0], WHITE) < 0.01, "{filled:?}");
        colours.advance(0.016, (&night, &[], false), 0, false);
        assert_eq!(colours.theme(), quiet);
    }
}
