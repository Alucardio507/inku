//! The tuning window (Settings > React to sound > "Tune background"): every knob of the music background
//! (`backdrop::tune`), live, in a window of its own that stays beside the canvas.
//! * On top the test bench (`bench`): what the background is given to hear, and what it makes of it.
//! * At the left the pages (the table's groups), with how many knobs were changed on each; at the right the page's knobs in cards. All that
//!   belongs to one effect or scene is in one card (`card_of`), with what it is doing now and how well the music suits it. A search, or
//!   "Changed", shows what is found on all pages.
//! * To see what a knob does: hold its eye, and it swings through its whole range. To see what a part of the picture, an effect or a scene is:
//!   "Only this", or "Hide". None of these changes what is set.
//! * Any number can go with the sound: the wave button opens a line that says with what, and how far (`tune::Link`).
//! * Below: a look at the defaults, tunings kept by name, copy and paste as text, undo, reset all. Each page can be reset or shaken by itself.
//!
//! The file is looked at again while it is open: what is changed in it shows at once.

use super::*;
use super::bench::{Bench, list};
use crate::backdrop::stage;
use crate::backdrop::tune::{self, DEFAULTS, FOLLOWS, KNOBS, Knob, Link, PARTS, Player, Tuning};
use std::cell::RefCell;
use std::rc::Weak;
use std::time::Instant;

/// How often what is heard is shown, and how many of those pass between two looks at the file.
const TELLS: Duration = Duration::from_millis(66);
const LOOKS: u32 = 16;
/// So many changes can be undone; turning one knob without a pause of this long is one change.
const UNDOS: usize = 100;
const PAUSE: Duration = Duration::from_millis(900);
/// How long a knob takes there and back while its eye is held (s).
const SWING: f64 = 1.8;

/// The pages under their headings, and what each is about. (`KNOBS` has every one of these groups.)
const PAGES: [(&str, &[(&str, &str)]); 2] = [
    (
        "How it looks",
        &[
            ("Overall", "What counts for everything at once."),
            ("Colours", "Which colours of the drawing or cover are used, and how opaque they are."),
            ("Light in the air", "The soft waves of light the canvas gives off: bass, low mids, voice."),
            ("Movement", "How the picture is bent, pushed and twisted by hits and pitches."),
            ("Rings of hits", "The outline each kick and snare lets go of. Hard music has clean cuts, soft music wobbly ones."),
            ("Main line", "The line round the canvas that swings with the sound."),
            ("Fluid", "What it is all made of: a fluid that streams out of the canvas and carries energy, which glows where it gathers."),
            ("Lens", "What it is all looked at through: depth of field, glow, trails of light, colours that part."),
            ("Now and then", "What comes over it all for a moment, one at a time: rays, light that stands still, a focus pull, a shock."),
        ],
    ),
    (
        "What comes when",
        &[
            ("How songs are judged", "How energetic or calm a song is taken to be. Nearly everything else goes by that: watch the energy and calm meters."),
            (tune::SCENES, "One leads at a time, by what the music is like. In full music a second one joins."),
            (tune::EFFECTS, "One leads at a time: the one the music suits best. The bar shows how well, the mark where it may come."),
            ("Effects: when they come", "The rules by which effects come and go."),
            ("Tears", "The digital rips in the picture."),
            ("Storm", "The whirl round the canvas, only in songs that rage for long."),
        ],
    ),
];

/// The page a group of the table is on, if it has none of its own: what an effect looks like is in its card.
fn page_of(k: &Knob) -> &'static str {
    if k.key.starts_with("look.") { tune::EFFECTS } else { k.group }
}

/// The card a knob is in, "" = the page's first, without a title.
fn card_of(k: &Knob) -> &'static str {
    let (kind, rest) = k.key.split_once('.').unwrap_or(("", k.key));
    let part = |upto: char| rest.split(upto).next().unwrap_or(rest);
    match (kind, rest) {
        ("effect" | "scene", _) => KNOBS.iter().find(|o| o.key.strip_prefix(kind).and_then(|r| r.strip_prefix('.')) == Some(part('.')) && !o.choices.is_empty()).map_or("Choosing", |o| o.name),
        ("look", _) => match part('_') {
            "dots" | "dot" => "Pixels",
            "letter" => "Letters",
            "cell" => "Life",
            "poster" => "Poster",
            "spiral" => "Spiral",
            "tongue" => "Tongues",
            "sort" => "Sort",
            "fall" => "Fall",
            "runner" => "Runners",
            "petal" => "Petals",
            "mote" => "Motes",
            "figure" => "Figures",
            _ => "",
        },
        _ => k.name.split_once(": ").map_or("", |(card, _)| card),
    }
}

/// Its name in its card, which says the rest.
fn short(k: &Knob) -> String {
    let name = k.name.split_once(": ").map_or(k.name, |(_, name)| name);
    let mut letters = name.chars();
    letters.next().map_or(String::new(), |c| c.to_uppercase().chain(letters).collect())
}

/// Can one see at once what it does? (Not how long something takes, nor how it is chosen.)
fn seen(k: &Knob) -> bool {
    let chosen = ["when.", "scene.", "tear.", "storm.", "judge."].iter().any(|kind| k.key.starts_with(kind)) && !k.key.ends_with(".amount");
    k.choices.is_empty() && !k.name.contains("(s)") && !k.key.ends_with(".picky") && !chosen && k.key != "colour.filled"
}

thread_local! {
    static OPEN: RefCell<glib::WeakRef<gtk::Window>> = RefCell::new(glib::WeakRef::new());
}

/// One knob's row, and how to show what it is set to.
struct Row {
    whole: gtk::Box,
    back: gtk::Button,
    show: Box<dyn Fn(f32)>,
    /// What it goes with: the button that opens its line, and that line (made when it is first wanted: there are hundreds).
    wave: Option<gtk::ToggleButton>,
    link: RefCell<Option<LinkLine>>,
}

/// What a knob goes with, how far, and where that puts it now.
struct LinkLine {
    whole: gtk::Box,
    by: gtk::DropDown,
    much: gtk::Adjustment,
    now: gtk::Label,
}

struct Card {
    whole: gtk::Box,
    rows: Vec<usize>,
    /// An effect's or scene's: its choice in the table, what it is doing, how well it suits, "Only this".
    player: Option<(usize, gtk::Label, Meter, gtk::ToggleButton)>,
}

struct Page {
    group: &'static str,
    whole: gtk::Box,
    cards: Vec<Card>,
    button: gtk::ToggleButton,
    count: gtk::Label,
    reset: gtk::Button,
    /// Which of `PARTS` it is, "Only this" and "Hide".
    part: Option<(usize, gtk::ToggleButton, gtk::ToggleButton)>,
}

struct Panel {
    bench: Bench,
    rows: Vec<Row>,
    pages: Vec<Page>,
    /// Where the pages are put that are shown.
    body: gtk::Box,
    /// The page that is shown while nothing is looked for.
    page: Cell<usize>,
    scroller: gtk::ScrolledWindow,
    nothing: gtk::Label,
    search: gtk::SearchEntry,
    only_changed: gtk::ToggleButton,
    reset: gtk::Button,
    reset_label: gtk::Label,
    undo: gtk::Button,
    /// What was set before each change, the last at the end; and the knob turned last, and when.
    before: RefCell<Vec<Tuning>>,
    last: Cell<Option<(usize, Instant)>>,
    /// Showing what is set: nobody turned a knob.
    showing: Cell<bool>,
}

/// A small bar, 0..1, with a mark on it (below 0: none).
#[derive(Clone)]
pub(super) struct Meter {
    pub(super) area: gtk::DrawingArea,
    at: Rc<Cell<(f32, f32)>>,
}

impl Meter {
    /// `high`: its bar is no higher than 8, the rest is room for the pointer.
    pub(super) fn new(wide: i32, high: i32) -> Meter {
        let area = gtk::DrawingArea::builder().content_width(wide).content_height(high).valign(gtk::Align::Center).build();
        let at = Rc::new(Cell::new((0.0f32, -1.0f32)));
        let drawn = at.clone();
        area.set_draw_func(move |_, cr, w, h| {
            let theme = crate::theme::now();
            let ((v, mark), w, high) = (drawn.get(), w as f64, h as f64);
            let h = high.min(8.0);
            cr.translate(0.0, ((high - h) * 0.5).floor());
            let bar = |w: f64| {
                let r = 0.5 * h;
                cr.new_path();
                cr.arc(r, r, r, 0.5 * std::f64::consts::PI, 1.5 * std::f64::consts::PI);
                cr.arc(w.max(h) - r, r, r, -0.5 * std::f64::consts::PI, 0.5 * std::f64::consts::PI);
                _ = cr.fill();
            };
            crate::theme::set_source(cr, theme.text, 0.16);
            bar(w);
            if v > 0.01 {
                crate::theme::set_source(cr, theme.accent, 1.0);
                bar(w * v as f64);
            }
            if mark >= 0.0 {
                crate::theme::set_source(cr, theme.text, 1.0);
                cr.rectangle((w * mark as f64 - 1.0).clamp(0.0, w - 2.0), -0.5 * (high - h), 2.0, high);
                _ = cr.fill();
            }
        });
        crate::theme::redraw_with(&area);
        Meter { area, at }
    }

    pub(super) fn set(&self, v: f32, mark: f32) {
        // (No finer than it can be seen.)
        let v = (v * 100.0).round() * 0.01;
        if self.at.replace((v, mark)) != (v, mark) {
            self.area.queue_draw();
        }
    }
}

pub(super) fn label(text: &str, class: &str) -> gtk::Label {
    let l = gtk::Label::new(Some(text));
    l.set_xalign(0.0);
    if !class.is_empty() {
        l.add_css_class(class);
    }
    l
}

/// Words that may take several lines.
fn words(text: &str) -> gtk::Label {
    let l = label(text, "dim");
    l.set_wrap(true);
    l.set_natural_wrap_mode(gtk::NaturalWrapMode::None);
    l.set_hexpand(true);
    l
}

pub(super) fn line(gap: i32) -> gtk::Box {
    gtk::Box::new(gtk::Orientation::Horizontal, gap)
}

pub(super) fn column(gap: i32) -> gtk::Box {
    gtk::Box::new(gtk::Orientation::Vertical, gap)
}

/// What is done with the panel, if it is still there.
fn on(panel: &Weak<Panel>, what: impl Fn(&Panel) + 'static) -> impl Fn() + 'static {
    let weak = panel.clone();
    move || {
        if let Some(p) = weak.upgrade() {
            what(&p);
        }
    }
}

/// Open it, or bring it to the front.
pub(super) fn open(parent: Option<gtk::Window>) {
    if let Some(window) = OPEN.with_borrow(glib::WeakRef::upgrade) {
        window.present();
        return;
    }
    let window = gtk::Window::builder().title("Tune background").default_width(900).default_height(840).destroy_with_parent(true).build();
    window.set_transient_for(parent.as_ref());
    window.add_css_class("ink-tuning");
    window.add_css_class("ink-settings");
    let panel = Rc::new_cyclic(|weak| Panel::new(weak, &window));
    panel.show();
    panel.turn_to(0);

    // (The window's clock holds the panel, the panel's own widgets only weakly.)
    let (at, looks) = (window.downgrade(), Cell::new(0));
    glib::timeout_add_local(TELLS, move || {
        if at.upgrade().is_none_or(|w| !w.is_visible()) {
            return glib::ControlFlow::Break;
        }
        looks.set((looks.get() + 1) % LOOKS);
        panel.tell(looks.get() % 2 == 0);
        if looks.get() == 0 && tune::reread() {
            panel.show();
        }
        glib::ControlFlow::Continue
    });
    window.connect_close_request(|_| {
        tune::watch(false);
        tune::look_no_more();
        stage::leave();
        tune::flush();
        glib::Propagation::Proceed
    });
    tune::watch(true);
    OPEN.with_borrow(|open| open.set(Some(&window)));
    window.present();
}

impl Panel {
    fn new(weak: &Weak<Panel>, window: &gtk::Window) -> Panel {
        let bench = Bench::new();
        let search = gtk::SearchEntry::builder().placeholder_text("Search all pages, e.g. kick, dither, glass").hexpand(true).build();
        search.connect_search_changed({ let f = on(weak, Panel::sift); move |_| f() });
        let only_changed = gtk::ToggleButton::with_label("Changed");
        only_changed.set_tooltip_text(Some("Only what differs from the defaults, from all pages"));
        only_changed.connect_toggled({ let f = on(weak, Panel::sift); move |_| f() });
        let find = line(6);
        find.append(&search);
        find.append(&only_changed);

        // The pages.
        let rows: Vec<Row> = KNOBS.iter().enumerate().map(|(i, k)| row(i, k, weak)).collect();
        let side = column(2);
        side.add_css_class("ink-pages");
        side.set_size_request(172, -1);
        side.set_hexpand(false);
        // (The scrollbar has a place of its own: nothing lies under it.)
        let body = column(18);
        body.set_margin_end(10);
        let scroller = gtk::ScrolledWindow::builder().hscrollbar_policy(gtk::PolicyType::Never).overlay_scrolling(false).vexpand(true).hexpand(true).child(&body).build();
        let nothing = label("Nothing found", "dim");
        body.append(&nothing);
        let mut pages: Vec<Page> = Vec::new();
        for (heading, all) in PAGES {
            side.append(&label(heading, "ink-head"));
            for &(group, about) in all {
                let at = pages.len();
                let page = Page::new(group, about, &rows, weak, at);
                if let Some(first) = pages.first() {
                    page.button.set_group(Some(&first.button));
                }
                side.append(&page.button);
                pages.push(page);
            }
        }
        let middle = line(14);
        middle.append(&side);
        middle.append(&scroller);

        // What counts for all of it.
        let plain = icon::toggle(icon::EYE, "See defaults");
        plain.set_focusable(true);
        plain.set_tooltip_text(Some("Shows the background as it is shipped while this is on. Your values are kept"));
        plain.connect_toggled(|b| tune::look_at(b.is_active().then_some(DEFAULTS)));
        let (copy, copy_label) = said(icon::COPY, "Copy");
        let place = tune::path().map_or(String::new(), |p| format!("\nThey are also in {}", p.display()));
        copy.set_tooltip_text(Some(&format!("Copies what you changed, and what is heard now, as text{place}")));
        copy.connect_clicked(move |b| {
            b.clipboard().set_text(&tune::text());
            copy_label.set_label("Copied");
            let label = copy_label.clone();
            glib::timeout_add_local_once(Duration::from_millis(1200), move || label.set_label("Copy"));
        });
        let (paste, paste_label) = said(icon::PASTE, "Paste");
        paste.set_tooltip_text(Some("Takes over a copied tuning (can be undone)"));
        let weak_ = weak.clone();
        paste.connect_clicked(move |b| {
            let (b, label, panel) = (b.clone(), paste_label.clone(), weak_.clone());
            glib::spawn_future_local(async move {
                let text = b.clipboard().read_text_future().await.ok().flatten();
                let tuning = text.and_then(|t| tune::from_text(&t));
                label.set_label(if tuning.is_some() { "Pasted" } else { "No tuning" });
                if let (Some(tuning), Some(p)) = (tuning, panel.upgrade()) {
                    p.change(&tuning);
                }
                glib::timeout_add_local_once(Duration::from_millis(1200), move || label.set_label("Paste"));
            });
        });
        let (tunings, _) = icon::labelled(icon::TUNE, "Tunings");
        tunings.append(&Icon::new(icon::DOWN));
        let shelf = gtk::MenuButton::builder().child(&tunings).tooltip_text("Tunings kept by name: keep this one, or take another").build();
        let kept = gtk::Popover::new();
        kept.add_css_class("ink-tuning");
        kept.add_css_class("ink-settings");
        shelf.set_popover(Some(&kept));
        let weak_ = weak.clone();
        kept.connect_show(move |popover| fill_shelf(popover, &weak_));
        let (undo, _) = said(icon::BACK, "Undo");
        undo.set_tooltip_text(Some("Takes back the last change, one after the other"));
        undo.connect_clicked({
            let f = on(weak, |p| {
                let before = p.before.borrow_mut().pop();
                if let Some(before) = before {
                    p.last.set(None);
                    tune::set_all(&before);
                    p.show();
                }
            });
            move |_| f()
        });
        let (reset, reset_label) = said(icon::RESET, "Reset all");
        reset.set_tooltip_text(Some("Everything back to the defaults (can be undone)"));
        reset.connect_clicked({ let f = on(weak, |p| p.reset(&|_| true)); move |_| f() });
        let below = line(6);
        let gap = line(0);
        gap.set_hexpand(true);
        [plain.upcast_ref::<gtk::Widget>(), shelf.upcast_ref(), copy.upcast_ref(), paste.upcast_ref(), gap.upcast_ref(), undo.upcast_ref(), reset.upcast_ref()].into_iter().for_each(|w| below.append(w));

        let whole = column(10);
        whole.set_margin_top(12);
        whole.set_margin_bottom(12);
        whole.set_margin_start(14);
        whole.set_margin_end(14);
        [bench.whole.upcast_ref::<gtk::Widget>(), find.upcast_ref(), middle.upcast_ref(), below.upcast_ref()].into_iter().for_each(|w| whole.append(w));
        window.set_child(Some(&whole));
        Panel { bench, rows, pages, body, page: Cell::new(0), scroller, nothing, search, only_changed, reset, reset_label, undo, before: RefCell::new(Vec::new()), last: Cell::new(None), showing: Cell::new(false) }
    }

    /// Show what is set.
    fn show(&self) {
        self.showing.set(true);
        for (i, row) in self.rows.iter().enumerate() {
            (row.show)(tune::value(i));
            self.show_link(i);
            mark(row, i);
        }
        self.showing.set(false);
        self.count();
        self.sift();
    }

    /// Show what is heard, and what comes of it; `all`: on the cards too.
    fn tell(&self, all: bool) {
        let heard = tune::heard();
        self.bench.tell(&heard, all);
        for (i, row) in self.rows.iter().enumerate() {
            if let Some(link) = row.link.borrow().as_ref().filter(|l| l.whole.is_mapped()) {
                link.now.set_text(&format!("now {:.*}", fineness(&KNOBS[i]).1 as usize, tune::standing(i)));
            }
        }
        if !all {
            return;
        }
        for page in &self.pages {
            for card in &page.cards {
                let Some((i, state, suits, _)) = &card.player else { continue };
                let all = if KNOBS[*i].key.starts_with("scene.") { &heard.scenes } else { &heard.effects };
                let quiet = Player::default();
                let p = all.iter().find(|p| p.name == KNOBS[*i].name).unwrap_or(&quiet);
                state.set_text(if p.state.is_empty() { "not now" } else { p.state });
                mark_with(state, "there", p.shown > 0.05);
                suits.set(p.suits.clamp(0.0, 1.0), if page.group == tune::EFFECTS { tune::K::ComesAt.get() } else { -1.0 });
            }
        }
    }

    /// Before a change: so that it can be undone. `knob`: the one that is turned, if it is only one.
    fn remember(&self, knob: Option<usize>) {
        let now = Instant::now();
        let same = self.last.get().is_some_and(|(i, at)| Some(i) == knob && now - at < PAUSE);
        self.last.set(knob.map(|i| (i, now)));
        if same {
            return;
        }
        let mut before = self.before.borrow_mut();
        if before.len() == UNDOS {
            before.remove(0);
        }
        before.push(tune::tuning());
    }

    /// A knob was turned by hand.
    fn turned(&self, i: usize, v: f32) {
        if self.showing.get() || v == tune::value(i) {
            return;
        }
        self.remember(Some(i));
        tune::set(i, v);
        mark(&self.rows[i], i);
        self.count();
    }

    /// All of it another way.
    fn change(&self, to: &Tuning) {
        self.remember(None);
        tune::set_all(to);
        self.show();
    }

    /// These back to their defaults.
    fn reset(&self, which: &dyn Fn(usize) -> bool) {
        self.change(&tune::tuning().with(&DEFAULTS, which));
    }

    /// What a knob goes with was set by hand.
    fn linked(&self, i: usize) {
        if self.showing.get() {
            return;
        }
        let link = self.rows[i].link.borrow().as_ref().map(|l| Link { by: l.by.selected() as usize, much: l.much.value() as f32 / 100.0 });
        // (With nothing chosen how far says nothing.)
        let link = link.filter(|l| l.by > 0).unwrap_or(Link { by: 0, much: 0.0 });
        if link != tune::link(i) {
            self.remember(Some(i));
            tune::set_link(i, link);
            mark(&self.rows[i], i);
            self.count();
        }
    }

    /// The line that says what a knob goes with, as it is set: there if it goes with something, or `opened`.
    fn show_link(&self, i: usize) {
        let row = &self.rows[i];
        let link = tune::link(i);
        let Some(wave) = &row.wave else { return };
        if link.by > 0 && !wave.is_active() {
            wave.set_active(true); // (which makes the line)
        }
        if let Some(l) = row.link.borrow().as_ref() {
            l.by.set_selected(link.by as u32);
            if link.by > 0 {
                l.much.set_value((link.much * 100.0).round() as f64);
            }
        }
    }

    /// The line opened or closed. (It goes on going with it when it is closed: the button stays marked.)
    fn open_link(&self, weak: &Weak<Panel>, i: usize, open: bool) {
        let row = &self.rows[i];
        if row.link.borrow().is_none() && open {
            let l = LinkLine::new(weak, i);
            row.whole.append(&l.whole);
            row.link.replace(Some(l));
            let was = self.showing.replace(true);
            self.show_link(i);
            self.showing.set(was);
        }
        if let Some(l) = row.link.borrow().as_ref() {
            l.whole.set_visible(open);
        }
    }

    /// Only this effect or scene, until its button is let go (or another's pressed).
    fn solo(&self, i: usize, only: bool) {
        for (other, .., button) in self.pages.iter().flat_map(|p| &p.cards).filter_map(|c| c.player.as_ref()) {
            if only && *other != i {
                button.set_active(false);
            }
        }
        tune::solo(only.then_some(i));
    }

    /// Leave out the parts whose pages say so: all others where one is "Only this".
    fn hide(&self) {
        let parts = || self.pages.iter().filter_map(|p| p.part.as_ref());
        let of = |which: fn(&(usize, gtk::ToggleButton, gtk::ToggleButton)) -> &gtk::ToggleButton| parts().filter(|p| which(p).is_active()).fold(0u32, |all, p| all | 1 << p.0);
        let (only, hidden) = (of(|p| &p.1), of(|p| &p.2));
        tune::hide(if only != 0 { !only } else { hidden });
        self.pages.iter().for_each(|p| mark_with(&p.button, "hidden", p.part.as_ref().is_some_and(|(at, ..)| tune::hidden() >> at & 1 == 1)));
    }

    fn count(&self) {
        let many = |of: &mut dyn Iterator<Item = usize>| of.filter(|&i| tune::changed(i)).count();
        let all = many(&mut (0..KNOBS.len()));
        self.reset_label.set_label(&if all > 0 { format!("Reset all ({all})") } else { "Reset all".to_string() });
        self.reset.set_sensitive(all > 0);
        self.undo.set_sensitive(!self.before.borrow().is_empty());
        for page in &self.pages {
            let here = many(&mut page.cards.iter().flat_map(|c| c.rows.iter().copied()));
            page.count.set_text(&if here > 0 { here.to_string() } else { String::new() });
            page.reset.set_visible(here > 0);
        }
    }

    fn turn_to(&self, page: usize) {
        self.page.set(page);
        self.pages[page].button.set_active(true);
        // (A page is looked at whole.)
        self.search.set_text("");
        self.only_changed.set_active(false);
        self.sift();
        self.scroller.vadjustment().set_value(0.0);
    }

    /// Show the page, or what is looked for on all of them.
    fn sift(&self) {
        let sought = self.search.text().to_lowercase();
        let only = self.only_changed.is_active();
        let looking = only || !sought.trim().is_empty();
        let mut found = false;
        let mut last: Option<gtk::Box> = None;
        for (at, page) in self.pages.iter().enumerate() {
            let mut any = false;
            for card in &page.cards {
                let mut some = false;
                for &i in &card.rows {
                    let k = &KNOBS[i];
                    let text = format!("{} {} {} {} {}", page.group, card_of(k), k.name, k.key, k.tip).to_lowercase();
                    let fits = !looking || (!only || tune::changed(i)) && sought.split_whitespace().all(|w| text.contains(w));
                    self.rows[i].whole.set_visible(fits);
                    some |= fits;
                }
                card.whole.set_visible(some);
                any |= some;
            }
            let shown = if looking { any } else { at == self.page.get() };
            // (Only what is shown is in the window: whatever is in it is styled again with every change of the colours.)
            let there = page.whole.parent().is_some();
            if there && !shown {
                self.body.remove(&page.whole);
            } else if shown {
                if !there {
                    self.body.insert_child_after(&page.whole, last.as_ref());
                }
                last = Some(page.whole.clone());
            }
            found |= shown;
        }
        self.nothing.set_visible(!found);
    }
}

impl Page {
    fn new(group: &'static str, about: &str, rows: &[Row], panel: &Weak<Panel>, at: usize) -> Page {
        let name = group.split(" (").next().unwrap_or(group);
        let title = label(name, "ink-page-title");
        title.set_hexpand(true);
        let (reset, _) = said(icon::RESET, "Reset page");
        reset.connect_clicked({ let f = on(panel, move |p| p.reset(&|i| page_of(&KNOBS[i]) == group)); move |_| f() });
        let head = line(6);
        head.append(&title);
        let part = PARTS.iter().position(|p| p.0 == group).map(|part| {
            let toggle = |shape, name: &str, tip: &str| {
                let b = icon::toggle(shape, name);
                b.set_tooltip_text(Some(tip));
                b.connect_toggled({ let f = on(panel, Panel::hide); move |_| f() });
                head.append(&b);
                b
            };
            let only = toggle(icon::EYE, "Only this", "Leaves out every other part of the picture while this is on. Several can be on. Changes nothing");
            (part, only, toggle(icon::EYE_OFF, "Hide", "Leaves this part out of the picture while this is on. Changes nothing"))
        });
        let (shake, _) = icon::button(icon::DICE, "Shuffle");
        shake.set_tooltip_text(Some("Moves the numbers of this page at random by up to a quarter of their range: for ideas (can be undone)"));
        shake.connect_clicked({
            let f = on(panel, move |p| p.change(&tune::tuning().shaken(|i| page_of(&KNOBS[i]) == group && seen(&KNOBS[i]), || glib::random_double() as f32)));
            move |_| f()
        });
        head.append(&shake);
        head.append(&reset);
        let whole = column(8);
        whole.append(&head);
        whole.append(&words(about));

        let mut names: Vec<&str> = Vec::new();
        for k in KNOBS.iter().filter(|k| page_of(k) == group) {
            if !names.contains(&card_of(k)) {
                names.push(card_of(k));
            }
        }
        // (What has no card of its own comes first.)
        names.sort_by_key(|n| !n.is_empty());
        let cards: Vec<Card> = names.into_iter().map(|name| Card::new(name, (0..KNOBS.len()).filter(|&i| page_of(&KNOBS[i]) == group && card_of(&KNOBS[i]) == name).collect(), rows, panel)).collect();
        cards.iter().for_each(|c| whole.append(&c.whole));

        let text = label(name, "");
        text.set_hexpand(true);
        let count = label("", "ink-tnum");
        count.set_tooltip_text(Some("Changed here"));
        let inside = line(6);
        inside.append(&text);
        inside.append(&count);
        let button = gtk::ToggleButton::builder().child(&inside).focusable(false).tooltip_text(about).build();
        button.connect_clicked({ let f = on(panel, move |p| p.turn_to(at)); move |_| f() });
        Page { group, whole, cards, button, count, reset, part }
    }
}

impl Card {
    fn new(name: &str, all: Vec<usize>, rows: &[Row], panel: &Weak<Panel>) -> Card {
        let whole = column(0);
        whole.add_css_class("ink-card");
        let mut player = None;
        if !name.is_empty() {
            let head = line(8);
            head.add_css_class("ink-card-head");
            head.append(&label(name, "ink-card-title"));
            if let Some(&i) = all.iter().find(|&&i| tune::is_auto(i)) {
                let state = label("not now", "ink-state");
                state.set_valign(gtk::Align::Center);
                let suits = Meter::new(110, 8);
                suits.area.set_tooltip_text(Some("How well the music suits it now"));
                let gap = line(0);
                gap.set_hexpand(true);
                let only = icon::toggle(icon::EYE, "Only this");
                only.set_tooltip_text(Some("Shows it alone, whatever plays, while this is on. Changes nothing"));
                let weak = panel.clone();
                only.connect_toggled(move |b| if let Some(p) = weak.upgrade() { p.solo(i, b.is_active()) });
                [state.upcast_ref::<gtk::Widget>(), gap.upcast_ref(), suits.area.upcast_ref(), only.upcast_ref()].into_iter().for_each(|w| head.append(w));
                player = Some((i, state, suits, only));
            }
            whole.append(&head);
        }
        all.iter().for_each(|&i| whole.append(&rows[i].whole));
        Card { whole, rows: all, player }
    }
}

/// Give a widget a class, or take it.
pub(super) fn mark_with(widget: &impl IsA<gtk::Widget>, class: &str, on: bool) {
    if on { widget.add_css_class(class) } else { widget.remove_css_class(class) }
}

fn mark(row: &Row, i: usize) {
    let changed = tune::changed(i);
    mark_with(&row.whole, "changed", changed);
    if let Some(wave) = &row.wave {
        mark_with(wave, "linked", tune::link(i).by > 0);
    }
    row.back.set_sensitive(changed);
    row.back.set_opacity(changed as u8 as f64);
}

/// A button of the window's own, which the keyboard reaches.
fn said(shape: icon::Shape, text: &str) -> (gtk::Button, gtk::Label) {
    let (button, label) = icon::button(shape, text);
    button.set_focusable(true);
    (button, label)
}

fn small(shape: icon::Shape, tip: &str) -> gtk::Button {
    let button = gtk::Button::builder().child(&Icon::new(shape)).build();
    button.set_focusable(false);
    button.set_valign(gtk::Align::Center);
    button.set_tooltip_text(Some(tip));
    button.add_css_class("ink-small");
    button
}

/// Its name, its control, its eye and its way back in one line, and under them what it does.
fn row(i: usize, k: &'static Knob, panel: &Weak<Panel>) -> Row {
    let name = label(&if tune::is_auto(i) { "When".into() } else { short(k) }, "ink-name");
    name.set_size_request(168, -1); // (the sliders stand below each other)
    let default = k.choices.first().map_or(k.default.to_string(), |c| c.to_string());
    let back = small(icon::RESET, &format!("Back to {default}"));
    let weak = panel.clone();
    back.connect_clicked(move |_| {
        if let Some(p) = weak.upgrade() {
            p.reset(&|o| o == i);
        }
    });
    let first = line(6);
    first.append(&name);
    let whole = column(0);
    whole.add_css_class("ink-knob");
    whole.append(&first);
    whole.append(&words(k.tip));
    let weak = panel.clone();
    let turned = move |v: f32| if let Some(p) = weak.upgrade() { p.turned(i, v) };

    if !k.choices.is_empty() {
        name.set_tooltip_text(Some(k.key));
        let buttons: Vec<gtk::ToggleButton> = k.choices.iter().map(|c| gtk::ToggleButton::with_label(c)).collect();
        let choices = line(4);
        choices.set_hexpand(true);
        for (n, button) in buttons.iter().enumerate() {
            button.add_css_class("ink-mode");
            button.set_size_request(44, -1);
            button.set_focusable(false);
            if n > 0 {
                button.set_group(Some(&buttons[0]));
            }
            let turned = turned.clone();
            button.connect_toggled(move |b| if b.is_active() { turned(n as f32) });
            choices.append(button);
        }
        first.append(&choices);
        first.append(&back);
        return Row { whole, back, show: Box::new(move |v| if let Some(b) = buttons.get(v as usize) { b.set_active(true) }), wave: None, link: RefCell::new(None) };
    }

    name.set_tooltip_text(Some(&format!("{}\n{} to {}, default {default}", k.key, k.from, k.to)));
    let (step, digits) = fineness(k);
    let value = gtk::Adjustment::new(k.default as f64, k.from as f64, k.to as f64, step, step * 10.0, 0.0);
    let scale = gtk::Scale::new(gtk::Orientation::Horizontal, Some(&value));
    scale.set_draw_value(false);
    scale.set_hexpand(true);
    let number = gtk::SpinButton::new(Some(&value), step, digits);
    number.set_width_chars(6);
    number.set_numeric(true);
    number.set_valign(gtk::Align::Center);
    crate::slider::precise(&scale, step, Vec::new(), 0.0);
    crate::no_wheel::ignore_wheel(&number);
    // (Shown as it is typed or stored: not a hair beside it, which would count as changed.)
    value.connect_value_changed(move |a| {
        let v = a.value() as f32;
        turned(if (v - k.default).abs() < 0.5 * step as f32 { k.default } else { ((a.value() / step).round() * step) as f32 });
    });
    first.append(&scale);
    first.append(&number);
    let eye = Icon::new(icon::EYE);
    eye.set_tooltip_text(Some("Hold to see what it does: it swings through its whole range. Changes nothing"));
    eye.add_css_class("ink-eye");
    if seen(k) {
        swing_while_held(&eye, i, k);
    } else {
        eye.set_opacity(0.0);
        eye.set_sensitive(false);
    }
    first.append(&eye);
    let wave = gtk::ToggleButton::builder().child(&Icon::new(icon::WAVE)).build();
    wave.set_focusable(false);
    wave.set_valign(gtk::Align::Center);
    wave.set_tooltip_text(Some("Let it go with the sound: the kick, the bass, the energy…"));
    wave.add_css_class("ink-small");
    let weak = panel.clone();
    wave.connect_toggled(move |b| if let Some(p) = weak.upgrade() { p.open_link(&weak, i, b.is_active()) });
    first.append(&wave);
    first.append(&back);
    Row { whole, back, show: Box::new(move |v| value.set_value(v as f64)), wave: Some(wave), link: RefCell::new(None) }
}

impl LinkLine {
    fn new(panel: &Weak<Panel>, i: usize) -> LinkLine {
        let told: String = FOLLOWS.iter().map(|(name, about)| format!("\n{name}: {about}")).collect();
        let f = on(panel, move |p| p.linked(i));
        let by = list(&FOLLOWS.map(|f| f.0), &format!("What moves it{told}"), move |_| f());
        let much = gtk::Adjustment::new(30.0, -100.0, 100.0, 1.0, 10.0, 0.0);
        much.connect_value_changed({ let f = on(panel, move |p| p.linked(i)); move |_| f() });
        let scale = gtk::Scale::new(gtk::Orientation::Horizontal, Some(&much));
        scale.set_draw_value(false);
        scale.set_has_origin(false);
        scale.set_hexpand(true);
        scale.set_tooltip_text(Some("How far, in percent of its whole range. Below 0: the other way"));
        let number = gtk::SpinButton::new(Some(&much), 1.0, 0);
        number.set_width_chars(4);
        number.set_valign(gtk::Align::Center);
        crate::slider::precise(&scale, 1.0, Vec::new(), 0.0);
        crate::no_wheel::ignore_wheel(&number);
        let now = label("", "dim");
        now.add_css_class("ink-tnum");
        now.set_width_chars(10);
        let whole = line(8);
        whole.add_css_class("ink-link");
        whole.append(&label("Goes with", "dim"));
        whole.append(&by);
        whole.append(&label("by %", "dim"));
        [scale.upcast_ref::<gtk::Widget>(), number.upcast_ref(), now.upcast_ref()].into_iter().for_each(|w| whole.append(w));
        LinkLine { whole, by, much, now }
    }
}

/// The tunings kept by name: one to keep, and all there are to take, look at or throw away.
fn fill_shelf(popover: &gtk::Popover, panel: &Weak<Panel>) {
    let all = column(6);
    all.set_size_request(300, -1);
    let name = gtk::Entry::builder().placeholder_text("Name for what is set now").hexpand(true).max_length(40).build();
    let (keep, keep_label) = said(icon::SAVE, "Keep");
    keep.set_sensitive(false);
    name.connect_changed({
        let (keep, keep_label) = (keep.clone(), keep_label.clone());
        move |n| {
            let known = tune::kept().iter().any(|k| k == n.text().trim());
            keep_label.set_label(if known { "Replace" } else { "Keep" });
            keep.set_sensitive(!n.text().trim().is_empty());
        }
    });
    let (at, shelf, weak) = (name.downgrade(), popover.downgrade(), panel.clone());
    keep.connect_clicked(move |_| {
        let (Some(name), Some(popover)) = (at.upgrade(), shelf.upgrade()) else { return };
        match tune::keep(&name.text()) {
            Ok(()) => fill_shelf(&popover, &weak),
            Err(error) => {
                keep_label.set_label("Failed");
                inku_diag::log::warn(format!("could not keep a tuning: {error}"));
            }
        }
    });
    name.connect_activate({ let keep = keep.clone(); move |_| keep.emit_clicked() });
    let first = line(6);
    first.append(&name);
    first.append(&keep);
    all.append(&first);
    let kept = tune::kept();
    if kept.is_empty() {
        all.append(&words("None kept yet"));
    }
    for one in kept {
        let take = gtk::Button::builder().label(&one).hexpand(true).tooltip_text("Take this one (can be undone)").build();
        if let Some(l) = take.child().and_downcast::<gtk::Label>() {
            l.set_xalign(0.0);
            l.set_ellipsize(gtk::pango::EllipsizeMode::End);
        }
        let (weak, shelf, named) = (panel.clone(), popover.downgrade(), one.clone());
        take.connect_clicked(move |b| match (tune::load(&named), weak.upgrade()) {
            (Some(tuning), Some(p)) => {
                p.change(&tuning);
                shelf.upgrade().inspect(|s| s.popdown());
            }
            _ => b.set_label("Cannot be read"),
        });
        let look = icon::toggle(icon::EYE, "Look");
        look.set_focusable(true);
        look.set_tooltip_text(Some("Shows it while this is on. What is set is kept"));
        let named = one.clone();
        look.connect_toggled(move |b| tune::look_at(tune::load(&named).filter(|_| b.is_active())));
        look.connect_unmap(|b| b.set_active(false));
        let bin = small(icon::BIN, "Into the trash");
        let (weak, shelf) = (panel.clone(), popover.downgrade());
        bin.connect_clicked(move |_| if tune::throw_away(&one) { shelf.upgrade().inspect(|s| fill_shelf(s, &weak)); });
        let row = line(6);
        [take.upcast_ref::<gtk::Widget>(), look.upcast_ref(), bin.upcast_ref()].into_iter().for_each(|w| row.append(w));
        all.append(&row);
    }
    popover.set_child(Some(&all));
}

/// While it is pressed its knob goes from end to end and back, from where it stands.
fn swing_while_held(eye: &Icon, i: usize, k: &'static Knob) {
    let held = Rc::new(Cell::new(false));
    let press = gtk::GestureClick::new();
    let (holds, at) = (held.clone(), eye.downgrade());
    press.connect_pressed(move |g, _, _, _| {
        g.set_state(gtk::EventSequenceState::Claimed);
        if holds.replace(true) {
            return;
        }
        let Some(eye) = at.upgrade() else { return };
        eye.add_css_class("held");
        let (held, at, began) = (holds.clone(), at.clone(), std::time::Instant::now());
        let start = ((tune::value(i) - k.from) / (k.to - k.from)) as f64;
        glib::timeout_add_local(Duration::from_millis(16), move || {
            let eye = at.upgrade().filter(|e| e.is_mapped());
            if !held.get() || eye.is_none() {
                held.set(false);
                tune::peek(None);
                eye.into_iter().for_each(|e| e.remove_css_class("held"));
                return glib::ControlFlow::Break;
            }
            let x = (0.5 * start + began.elapsed().as_secs_f64() / SWING).fract();
            let x = 1.0 - (2.0 * x - 1.0).abs();
            tune::peek(Some((i, k.from + (k.to - k.from) * x as f32)));
            glib::ControlFlow::Continue
        });
    });
    let holds = held.clone();
    press.connect_released(move |_, _, _, _| holds.set(false));
    press.connect_cancel(move |_, _| held.set(false));
    eye.add_controller(press);
}

/// The step of a knob, at most a two-hundredth of its range and never coarser than its default is written, and its digits.
fn fineness(k: &Knob) -> (f64, u32) {
    let written = k.default.to_string().split_once('.').map_or(0, |(_, d)| d.len() as u32);
    let digits = ((200.0 / (k.to - k.from) as f64).log10().ceil().max(0.0) as u32).max(written).min(5);
    (0.1f64.powi(digits as i32), digits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_default_can_be_shown_exactly() {
        for k in KNOBS.iter().filter(|k| k.choices.is_empty()) {
            let (step, _) = fineness(k);
            assert_eq!(((k.default as f64 / step).round() * step) as f32, k.default, "{}", k.key);
            assert!(step <= (k.to - k.from) as f64 / 50.0, "{}", k.key);
        }
    }

    #[test]
    fn every_knob_is_on_a_page_and_every_look_with_its_effect() {
        let pages: Vec<&str> = PAGES.iter().flat_map(|(_, all)| all.iter().map(|p| p.0)).collect();
        for k in KNOBS {
            assert!(pages.contains(&page_of(k)), "{} is on no page", k.key);
            if k.key.starts_with("look.") {
                assert!(KNOBS.iter().any(|o| o.key.starts_with("effect.") && o.name == card_of(k)), "{} belongs to no effect", k.key);
            }
        }
        let card = |key: &str| card_of(KNOBS.iter().find(|k| k.key == key).expect("a knob"));
        assert_eq!(["effect.spiral.picky", "look.dots", "scene.reeds", "scene.least", "ring.kick_far", "ring.amount", "ripple.high"].map(card), ["Spiral", "Pixels", "Reeds", "Choosing", "Kick", "", "Ripples"]);
    }
}
