//! The colours of the whole interface, taken from the living background: its ground is the
//! ground of every menu, its first ink the sliders, switches and whatever is pressed or chosen, all alike. So the menus are white,
//! black or all one strong colour whenever the background is, and change with it.
//!
//! The stylesheets name them `@inku_ground`, `@inku_text`, ... (`css`), what is drawn by hand asks `now()`.
//! The ground is never changed; what is on it adapts: text is white or near black, whichever reads, an ink too faint gets
//! lighter or darker, and buttons, fields and tracks are filled with a little `well`: the text's colour, or on a strong
//! ground its opposite, so that text on them reads better, not worse. Text that matters less is `dim`, a solid colour
//! that still reads: never make text faint with an opacity. A window without the focus looks the same (`keep_colours`). Without the living background: dark grey and blue.

use crate::backdrop::{linear_of, oklab, srgb_of};
use gtk4 as gtk;
use gtk::prelude::*;
use gtk::{gdk, gio, glib};
use std::cell::{Cell, RefCell};

type Lab = [f32; 3];
pub(crate) type Rgb = (f32, f32, f32);

/// What the background is made of (OKLab): its ground, the ink for all that is set, and a second one for `lit` where the first has no colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Source {
    pub(crate) ground: Lab,
    pub(crate) inks: [Lab; 2],
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Theme {
    pub(crate) ground: Rgb,
    pub(crate) text: Rgb,
    /// Text that matters less.
    pub(crate) dim: Rgb,
    /// What buttons, fields and tracks are filled with, see-through.
    pub(crate) well: Rgb,
    /// What a slider is filled with, and its knob.
    pub(crate) accent: Rgb,
    pub(crate) knob: Rgb,
    /// What is chosen or switched on, and what is written on it.
    pub(crate) chosen: Rgb,
    pub(crate) on_chosen: Rgb,
    pub(crate) good: Rgb,
    pub(crate) caution: Rgb,
    pub(crate) danger: Rgb,
    /// The words undo and redo: always a warm colour and a blue one, told apart at a glance.
    pub(crate) undo: Rgb,
    pub(crate) redo: Rgb,
    /// For what is lit over the drawing itself, among white and black lines: always a colour.
    pub(crate) lit: Rgb,
}

const fn hex8(c: u32) -> Rgb {
    ((c >> 16) as u8 as f32 / 255.0, (c >> 8) as u8 as f32 / 255.0, c as u8 as f32 / 255.0)
}

const BLUE: Rgb = (0.2, 0.55, 1.0);
const PLAIN: Theme = Theme {
    ground: hex8(0x1c1c1f),
    text: hex8(0xececef),
    dim: hex8(0xb6b6be),
    well: hex8(0xececef),
    accent: hex8(0x4c9aff),
    knob: hex8(0xf4f4f6),
    chosen: hex8(0x4c9aff),
    on_chosen: hex8(0x14161a),
    good: hex8(0x78cca1),
    caution: hex8(0xf2c46d),
    danger: hex8(0xff8a95),
    undo: hex8(0xffae58),
    redo: hex8(0x60baff),
    lit: BLUE,
};
const WHITE: Lab = [1.0, 0.0, 0.0];
const INK: Lab = [0.20, 0.0, 0.0];
/// Less chroma than this is no colour.
const GREY: f32 = 0.04;
/// For text on a ground or an ink of middling lightness.
const BLACK: Lab = [0.10, 0.0, 0.0];
/// Contrast (WCAG): white is the text's colour on a ground where it has this much, else near black is, which then has more than 5.
const WHITE_FROM: f32 = 3.8;
/// Text with less than this has none to spare: near black gets blacker, and what lies under text (`well`) goes away from it.
const AMPLE: f32 = 7.0;
/// The least for dim text, and for signals and inks.
const DIM: f32 = 5.2;
const SHOWS: f32 = 3.0;

fn luminance(c: Lab) -> f32 {
    let [r, g, b] = linear_of(c).map(|v| v.clamp(0.0, 1.0));
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

fn contrast(a: Lab, b: Lab) -> f32 {
    let (a, b) = (luminance(a) + 0.05, luminance(b) + 0.05);
    (a / b).max(b / a)
}

/// White wherever it can be read, as the background's own lines are, else near black.
fn text_on(ground: Lab) -> Lab {
    if contrast(WHITE, ground) >= WHITE_FROM {
        WHITE
    } else if contrast(INK, ground) >= AMPLE {
        INK
    } else {
        BLACK
    }
}

/// `text` as far towards the ground as it can still be read well.
fn dimmed(text: Lab, ground: Lab) -> Lab {
    let mix = |k: f32| [0, 1, 2].map(|i| text[i] + (ground[i] - text[i]) * k);
    (0..=15).rev().map(|i| mix(i as f32 * 0.02)).find(|&c| contrast(c, ground) >= DIM).unwrap_or(text)
}

/// `ink` as it is if it stands out from the ground by `least`, else the nearest lighter or darker one that does.
fn shown_on(ink: Lab, ground: Lab, least: f32) -> Option<Lab> {
    let away = if text_on(ground)[0] > 0.5 { 0.02 } else { -0.02 };
    (0..=30).map(|i| [(ink[0] + away * i as f32).clamp(0.0, 1.0), ink[1], ink[2]]).find(|&c| contrast(c, ground) >= least)
}

/// Hues (OKLab, degrees): the usual one, and how far it may go either way. Pink to yellow; cyan to violet.
const UNDO: (f32, f32, f32) = (62.0, 25.0, 95.0);
const REDO: (f32, f32, f32) = (245.0, 210.0, 290.0);

/// A colour of these hues that reads on the ground, as strong as the accent is (never grey): the usual hue
/// and the text's side of light and dark, unless hardly any colour is left there or the ground is much like it.
fn within((usual, from, to): (f32, f32, f32), ground: Lab, accent: Lab) -> Rgb {
    let strong = accent[1].hypot(accent[2]).clamp(0.14, 0.19);
    let light = text_on(ground)[0] > 0.5;
    let hues = (0..=14).map(|i| from + (to - from) * i as f32 / 14.0).chain([usual]);
    hues.flat_map(|hue| (6..=19).map(move |l| (hue, l as f32 / 20.0)))
        .filter_map(|(hue, l)| {
            let (sin, cos) = hue.to_radians().sin_cos();
            // (As much of it as a screen can show at that lightness.)
            let c = (0..=10).map(|i| [l, strong * cos, strong * sin].map(|v| v * (1.0 - i as f32 / 10.0))).map(|[_, a, b]| [l, a, b]).find(|&c| linear_of(c).iter().all(|v| (-0.002..=1.002).contains(v)))?;
            let other = 0.4 * (c[1] - ground[1]).hypot(c[2] - ground[2]).min(0.16);
            let score = c[1].hypot(c[2]) + other - 0.0006 * (hue - usual).abs() - 0.05 * ((l > ground[0]) != light) as u8 as f32;
            (contrast(c, ground) >= SHOWS).then_some((score, c))
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(rgb(text_on(ground)), |(_, c)| rgb(c))
}

fn apart(a: Lab, b: Lab) -> f32 {
    (0..3).map(|i| (a[i] - b[i]).powi(2)).sum::<f32>().sqrt()
}

fn rgb(c: Lab) -> Rgb {
    let [r, g, b] = srgb_of(c);
    (r, g, b)
}

impl Theme {
    fn of(from: &Source) -> Theme {
        let ground = from.ground;
        let text = text_on(ground);
        let coloured = |c: Lab| c[1].hypot(c[2]) > GREY;
        // (A white or black ink is the text's own white or black.)
        let ink = |c: Lab| if coloured(c) { shown_on(c, ground, SHOWS).unwrap_or(text) } else { text };
        let accent = ink(from.inks[0]);
        // (One colour for all that is set: a slider's fill, a switch, a button pressed or chosen.)
        let chosen = accent;
        let on_chosen = if contrast(ground, chosen) >= WHITE_FROM { ground } else { text_on(chosen) };
        let opposite = if text == WHITE { BLACK } else { WHITE };
        let well = if contrast(text, ground) >= AMPLE { text } else { opposite };
        // Green, amber and red keep their meaning while they can be told from the ground.
        let signal = |c: Rgb| {
            let c = oklab([c.0, c.1, c.2].map(|v| (v * 255.0).round() as u8));
            rgb(shown_on(c, ground, WHITE_FROM).filter(|&c| apart(c, ground) > 0.25).unwrap_or(text))
        };
        Theme {
            ground: rgb(ground),
            text: rgb(text),
            dim: rgb(dimmed(text, ground)),
            well: rgb(well),
            accent: rgb(accent),
            knob: rgb(accent),
            chosen: rgb(chosen),
            on_chosen: rgb(on_chosen),
            good: signal(PLAIN.good),
            caution: signal(PLAIN.caution),
            danger: signal(PLAIN.danger),
            undo: within(UNDO, ground, accent),
            redo: within(REDO, ground, accent),
            lit: [accent, from.inks[1], ground].into_iter().find(|&c| coloured(c) && (0.35..0.9).contains(&c[0])).map_or(BLUE, rgb),
        }
    }

    fn css(&self) -> String {
        let named = [
            ("ground", self.ground),
            ("text", self.text),
            ("dim", self.dim),
            ("well", self.well),
            ("accent", self.accent),
            ("knob", self.knob),
            ("chosen", self.chosen),
            ("on_chosen", self.on_chosen),
            ("good", self.good),
            ("caution", self.caution),
            ("danger", self.danger),
        ];
        named.map(|(name, c)| format!("@define-color inku_{name} {};\n", hex(c))).concat()
    }
}

/// `#rrggbb`, for Pango markup and CSS.
pub(crate) fn hex((r, g, b): Rgb) -> String {
    let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(r), c(g), c(b))
}

pub(crate) fn rgba((r, g, b): Rgb, a: f32) -> gdk::RGBA {
    gdk::RGBA::new(r, g, b, a)
}

pub(crate) fn set_source(cr: &gtk::cairo::Context, (r, g, b): Rgb, a: f64) {
    cr.set_source_rgba(r as f64, g as f64, b as f64, a);
}

/// The interface follows this fast (s), and is coloured anew at most this often (µs): every widget in
/// view is styled again each time.
const GLIDE: f32 = 0.35;
const EVERY_US: i64 = 50_000;
/// While the tuning window is open (hundreds of widgets, beside a picture that is being looked at) its colours change in steps
/// instead: no more often than this (µs), and only by what can be seen.
const STEP_US: i64 = 4_000_000;
const STEP_SEEN: f32 = 0.06;

struct Shown {
    css: gtk::CssProvider,
    /// The colours on their way to the background's; None: the plain ones.
    from: Option<Source>,
    applied_us: i64,
    stepped_us: i64,
    last_us: i64,
}

thread_local! {
    static NOW: Cell<Theme> = const { Cell::new(PLAIN) };
    static SHOWN: RefCell<Option<Shown>> = const { RefCell::new(None) };
    static DRAWN: RefCell<Vec<glib::WeakRef<gtk::Widget>>> = const { RefCell::new(Vec::new()) };
}

pub(crate) fn now() -> Theme {
    NOW.get()
}

/// `widget` is drawn by hand with these colours: again whenever they change.
pub(crate) fn redraw_with(widget: &impl IsA<gtk::Widget>) {
    DRAWN.with_borrow_mut(|all| {
        all.retain(|w| w.upgrade().is_some());
        all.push(widget.upcast_ref().downgrade());
    });
}

/// The rules for every plain widget, and the colours. Before any other stylesheet of the app.
pub(crate) fn install() {
    let Some(display) = gdk::Display::default() else { return };
    let rules = gtk::CssProvider::new();
    rules.load_from_string(include_str!("theme.css"));
    gtk::style_context_add_provider_for_display(&display, &rules, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
    let css = gtk::CssProvider::new();
    css.load_from_string(&PLAIN.css());
    gtk::style_context_add_provider_for_display(&display, &css, gtk::STYLE_PROVIDER_PRIORITY_APPLICATION);
    for_every_window(keep_colours);
    SHOWN.set(Some(Shown { css, from: None, applied_us: 0, stepped_us: 0, last_us: 0 }));
}

fn for_every_window(what: fn(&gtk::Window)) {
    let all = gtk::Window::toplevels();
    let see = move |all: &gio::ListModel, from: u32, many: u32| (from..from + many).filter_map(|i| all.item(i).and_downcast::<gtk::Window>()).for_each(|w| what(&w));
    see(&all, 0, all.n_items());
    all.connect_items_changed(move |all, from, _, many| see(all, from, many));
}

/// A window without the focus looks as one with it: desktop themes have colours of their own for that state (Breeze hundreds), which
/// cannot be read on this ground. So no window is ever in it, nor what is in the window.
fn keep_colours(window: &gtk::Window) {
    let stay = |w: &gtk::Window| {
        if w.state_flags().contains(gtk::StateFlags::BACKDROP) {
            w.unset_state_flags(gtk::StateFlags::BACKDROP);
        }
    };
    stay(window);
    // (GTK tells the window first and what is in it after: only when that is done can it be taken from all, still before the next frame.)
    window.connect_state_flags_changed(move |w, _| {
        if w.state_flags().contains(gtk::StateFlags::BACKDROP) {
            let w = w.downgrade();
            glib::idle_add_local_full(glib::Priority::HIGH, move || {
                w.upgrade().inspect(stay);
                glib::ControlFlow::Break
            });
        }
    });
}

/// Called every frame of the display (outside of drawing): go on towards the background's colours.
/// `busy`: a stroke or another gesture is running, which nothing here may hold up.
pub(crate) fn follow(now_us: i64, background: Option<Source>, busy: bool) {
    let changed = SHOWN.with_borrow_mut(|shown| {
        let shown = shown.as_mut()?;
        let dt = ((now_us - shown.last_us) as f32 / 1e6).clamp(0.0, 0.1);
        shown.last_us = now_us;
        if busy || (shown.from == background && shown.applied_us == i64::MAX) {
            return None;
        }
        if let (Some(from), Some(goal), true) = (shown.from, background, crate::backdrop::tune::watched()) {
            let far = [(from.ground, goal.ground), (from.inks[0], goal.inks[0])].into_iter().any(|(a, b)| apart(a, b) > STEP_SEEN);
            if !far || (0..STEP_US).contains(&(now_us - shown.stepped_us)) {
                return None;
            }
            shown.from = background;
            shown.stepped_us = now_us;
        }
        shown.from = background.map(|goal| shown.from.map_or(goal, |from| glide(from, goal, dt)));
        let there = shown.from == background;
        if !there && (0..EVERY_US).contains(&(now_us - shown.applied_us)) {
            return None;
        }
        // (`MAX`: nothing left to do until the background's colours are others.)
        shown.applied_us = if there { i64::MAX } else { now_us };
        let theme = shown.from.as_ref().map_or(PLAIN, Theme::of);
        (theme != NOW.replace(theme)).then(|| (shown.css.clone(), theme.css()))
    });
    let Some((css, text)) = changed else { return };
    css.load_from_string(&text);
    DRAWN.with_borrow(|all| all.iter().filter_map(|w| w.upgrade()).for_each(|w| w.queue_draw()));
}

fn glide(mut from: Source, goal: Source, dt: f32) -> Source {
    let k = 1.0 - (-dt / GLIDE).exp();
    let mut left = 0.0f32;
    for (c, goal) in [(&mut from.ground, goal.ground)].into_iter().chain(from.inks.iter_mut().zip(goal.inks)) {
        for (c, goal) in c.iter_mut().zip(goal) {
            *c += (goal - *c) * k;
            left = left.max((goal - *c).abs());
        }
    }
    if left < 0.002 { goal } else { from }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: Lab = [0.60, 0.20, 0.09];
    const NAVY: Lab = [0.30, -0.01, -0.10];

    fn lab((r, g, b): Rgb) -> Lab {
        oklab([r, g, b].map(|v| (v * 255.0).round() as u8))
    }

    #[test]
    fn the_backgrounds_colours_are_taken_as_they_are() {
        let white = Theme::of(&Source { ground: [0.985, 0.0, 0.0], inks: [RED, NAVY] });
        assert_eq!((white.accent, white.chosen, white.text), (rgb(RED), rgb(RED), rgb(INK)));
        let black = Theme::of(&Source { ground: [0.15, 0.0, 0.0], inks: [RED, RED] });
        assert_eq!((black.accent, black.chosen, black.text), (rgb(RED), rgb(RED), rgb(WHITE)));
        // All red: white sliders.
        let red = Theme::of(&Source { ground: RED, inks: [[0.985, 0.0, 0.0], NAVY] });
        assert_eq!((red.ground, red.accent, red.text, red.chosen), (rgb(RED), rgb(WHITE), rgb(WHITE), rgb(WHITE)));
    }

    #[test]
    fn everything_can_be_read_on_any_ground() {
        let colours: Vec<Lab> = (0..=10)
            .flat_map(|l| (0..12).flat_map(move |h| [0.0, 0.08, 0.16].map(|c: f32| [l as f32 / 10.0, c * (h as f32 * 0.52).cos(), c * (h as f32 * 0.52).sin()])))
            .map(|c| lab(rgb(c)))
            .collect();
        for &ground in &colours {
            for &ink in colours.iter().step_by(5) {
                let t = Theme::of(&Source { ground, inks: [ink, ink] });
                let seen = |a: Rgb, b: Rgb, least: f32| contrast(lab(a), lab(b)) > least;
                assert!(seen(t.text, t.ground, 3.7) && seen(t.dim, t.ground, 3.7) && seen(t.on_chosen, t.chosen, 3.7), "{ground:?} {ink:?} {t:?}");
                // A button's fill never takes from text that has nothing to spare.
                let on_well = lab([0, 1, 2].map(|i| [t.ground.0, t.ground.1, t.ground.2][i] * 0.86 + [t.well.0, t.well.1, t.well.2][i] * 0.14).into());
                assert!(contrast(lab(t.text), on_well) > contrast(lab(t.text), lab(t.ground)).min(5.0), "{ground:?} {t:?}");
                assert!(seen(t.accent, t.ground, 2.9) && seen(t.chosen, t.ground, 2.9), "{ground:?} {ink:?} {t:?}");
                assert!([t.good, t.caution, t.danger].iter().all(|&c| seen(c, t.ground, 3.6)), "{ground:?} {t:?}");
            }
        }
    }

    #[test]
    fn undo_stays_warm_and_redo_blue_on_any_ground() {
        for l in [0.1, 0.3, 0.5, 0.6, 0.7, 0.85, 0.98] {
            for (c, h) in (0..12).flat_map(|h| [0.0, 0.1, 0.18].map(|c: f32| (c, h as f32 * 0.52))) {
                let ground = lab(rgb([l, c * h.cos(), c * h.sin()]));
                let t = Theme::of(&Source { ground, inks: [RED, NAVY] });
                let (undo, redo, ground) = (lab(t.undo), lab(t.redo), lab(t.ground));
                assert!(contrast(undo, ground) > 2.8 && contrast(redo, ground) > 2.8, "{ground:?} {t:?}");
                assert!(undo[2] > redo[2] + 0.06 && t.undo.0 > t.undo.2 && t.redo.2 > t.redo.0, "{ground:?} {undo:?} {redo:?}");
                assert!(undo[1].hypot(undo[2]) > 0.06 && redo[1].hypot(redo[2]) > 0.06, "{ground:?} {undo:?} {redo:?}");
            }
        }
    }

    #[test]
    fn it_glides_there_and_ends_exactly() {
        let goal = Source { ground: RED, inks: [NAVY, RED] };
        let mut at = Source { ground: NAVY, inks: [RED, NAVY] };
        let first = glide(at, goal, 0.016);
        assert!(first != at && first != goal);
        (0..300).for_each(|_| at = glide(at, goal, 0.016));
        assert_eq!(at, goal);
    }
}
