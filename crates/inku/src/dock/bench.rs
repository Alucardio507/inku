//! The test bench on top of the tuning window (`tuning`): what the background is given to hear, by hand (`backdrop::stage`).
//! * What plays and how time goes; which view of the picture is shown.
//! * Hits to make by hand, one by one or again with every beat.
//! * What is heard as meters: a click or drag on one holds it there, a click on its name lets it go.
//! * What was heard lately as a graph, and what there is of it to see.

use super::tuning::{Meter, column, label, line};
use super::*;
use crate::backdrop::stage::{self, Going, HITS, LATELY, Moment, Plays, VIEWS};
use crate::backdrop::tune::{self, Heard, LEVELS, Player};
use inku_audio::MADE;

/// How fast time can go.
const PACES: [(&str, f32); 5] = [("1/10 speed", 0.1), ("1/4 speed", 0.25), ("1/2 speed", 0.5), ("Real speed", 1.0), ("2x speed", 2.0)];
const PLAIN_PACE: u32 = 3;
const SKIP: f32 = 10.0;

struct Level {
    name: gtk::Label,
    meter: Meter,
}

pub(super) struct Bench {
    pub(super) whole: gtk::Box,
    levels: Rc<Vec<Level>>,
    release: gtk::Button,
    graph: gtk::DrawingArea,
    now: gtk::Label,
    /// Only for what has a beginning: a song, or what was heard.
    of_songs: Vec<gtk::Button>,
}

fn button(name: &str, tip: &str, does: impl Fn() + 'static) -> gtk::Button {
    let b = gtk::Button::with_label(name);
    b.set_focusable(false);
    b.set_tooltip_text(Some(tip));
    b.connect_clicked(move |_| does());
    b
}

fn toggle(name: &str, tip: &str, does: impl Fn(bool) + 'static) -> gtk::ToggleButton {
    let b = gtk::ToggleButton::with_label(name);
    b.set_focusable(false);
    b.set_tooltip_text(Some(tip));
    b.connect_toggled(move |b| does(b.is_active()));
    b
}

pub(super) fn list(names: &[&str], tip: &str, does: impl Fn(u32) + 'static) -> gtk::DropDown {
    let d = gtk::DropDown::from_strings(names);
    d.set_focusable(false);
    d.set_tooltip_text(Some(tip));
    d.connect_selected_notify(move |d| does(d.selected()));
    d
}

impl Bench {
    pub(super) fn new() -> Bench {
        let whole = column(8);

        // What plays, and time.
        let songs: Vec<&str> = ["What is playing", "Last 15 s again"].into_iter().chain(MADE.iter().map(|m| m.0)).collect();
        let about: String = MADE.iter().map(|(name, about)| format!("\n{name}: {about}")).collect();
        let tip = format!("What the background hears. The songs are silent, and look the same every time.\nLast 15 s again: what was just heard, round and round{about}");
        let source = list(&songs, &tip, |i| {
            stage::play(match i {
                0 => Plays::Live,
                1 => Plays::Again,
                i => Plays::Made(i as usize - 2),
            });
        });
        let step = button("Step", "A thirtieth of a second on", stage::step);
        step.set_child(Some(&icon::labelled(icon::STEP, "Step").0));
        step.set_sensitive(false);
        let stop = toggle("Pause", "Stops time. Colours, glass, line and sizes can still be changed and show at once; what fades in needs Step", {
            let step = step.clone();
            move |on| {
                stage::stop_time(on);
                step.set_sensitive(on);
            }
        });
        stop.set_child(Some(&icon::labelled(icon::PAUSE, "Pause").0));
        let pace = list(&PACES.map(|p| p.0), "How fast the picture goes. Test songs and Last 15 s slow down with it; music that is playing does not", |i| {
            stage::pace(PACES.get(i as usize).map_or(1.0, |p| p.1));
        });
        pace.set_selected(PLAIN_PACE);
        let skip = button("+10 s", "On by ten seconds at once: for what takes long to come", || stage::skip(SKIP));
        let begin = button("From start", "The song from its beginning, as if nothing had played before: shows how things come", stage::begin_anew);
        begin.set_child(Some(&icon::labelled(icon::START, "From start").0));
        let views = list(&VIEWS.map(|v| v.0), &VIEWS.iter().map(|(name, about)| format!("{name}: {about}")).collect::<Vec<_>>().join("\n"), |i| stage::look(i as usize));
        let gap = line(0);
        gap.set_hexpand(true);
        let first = line(6);
        first.append(&label("Hears", "dim"));
        [source.upcast_ref::<gtk::Widget>(), stop.upcast_ref(), step.upcast_ref(), pace.upcast_ref(), skip.upcast_ref(), begin.upcast_ref(), gap.upcast_ref()].into_iter().for_each(|w| first.append(w));
        first.append(&label("Shows", "dim"));
        first.append(&views);
        whole.append(&first);

        // Hits.
        let hits = line(6);
        hits.append(&label("Make a", "dim"));
        for (hit, name, tip) in HITS {
            hits.append(&button(name, tip, move || stage::hit(hit)));
        }
        hits.append(&button("Tear", "A rip in the picture", tune::tear_now));
        hits.append(&toggle("Repeat", "The last one made again with every beat", stage::repeat));
        let gap = line(0);
        gap.set_hexpand(true);
        hits.append(&gap);
        let release = button("Release meters", "All meters as they are heard again", || (0..LEVELS.len()).for_each(|i| stage::hold(i, None)));
        hits.append(&release);
        whole.append(&hits);

        // What is heard.
        let grid = gtk::Grid::builder().row_spacing(2).column_spacing(8).hexpand(true).build();
        let levels: Vec<Level> = LEVELS
            .iter()
            .enumerate()
            .map(|(i, (name, tip))| {
                let (name, meter) = (label(name, "dim"), Meter::new(56, 14));
                meter.area.set_hexpand(true);
                meter.area.set_tooltip_text(Some(&format!("{tip}.\nClick or drag: hold it there, whatever plays")));
                name.set_tooltip_text(Some(&format!("{tip}.\nClick: as it is heard again")));
                let (x, y) = ((i % 5) as i32 * 2, (i / 5) as i32);
                grid.attach(&name, x, y, 1, 1);
                grid.attach(&meter.area, x + 1, y, 1, 1);
                let click = gtk::GestureClick::new();
                click.connect_pressed(move |_, _, _, _| stage::hold(i, None));
                name.add_controller(click);
                let drag = gtk::GestureDrag::new();
                let area = meter.area.downgrade();
                let to = move |x: f64| {
                    if let Some(area) = area.upgrade() {
                        stage::hold(i, Some((x / area.width().max(1) as f64).clamp(0.0, 1.0) as f32));
                    }
                };
                let moved = to.clone();
                drag.connect_drag_begin(move |_, x, _| to(x));
                drag.connect_drag_update(move |g, by, _| if let Some((x, _)) = g.start_point() { moved(x + by) });
                meter.area.add_controller(drag);
                Level { name, meter }
            })
            .collect();
        whole.append(&grid);

        let graph = gtk::DrawingArea::builder().content_height(78).hexpand(true).build();
        graph.set_tooltip_text(Some("The last 12 seconds. Filled: how loud. Line: energy. Below: every hit. Upright lines: a drop, another part of the song"));
        graph.set_draw_func(|_, cr, w, h| stage::lately(|all| draw_graph(cr, w as f64, h as f64, all.iter())));
        crate::theme::redraw_with(&graph);
        whole.append(&graph);
        let now = label("", "ink-tnum");
        now.set_ellipsize(gtk::pango::EllipsizeMode::End);
        whole.append(&now);
        Bench { whole, levels: Rc::new(levels), release, graph, now, of_songs: vec![skip, begin] }
    }

    /// Show what is heard, and what comes of it.
    /// (The graph only if `all`: it is the dearest of it.)
    pub(super) fn tell(&self, heard: &Heard, all: bool) {
        let mut any = false;
        for (i, level) in self.levels.iter().enumerate() {
            let held = stage::held(i);
            any |= held.is_some();
            level.meter.set(held.or(heard.levels.get(i).map(|l| l.1)).unwrap_or(0.0), held.unwrap_or(-1.0));
            super::tuning::mark_with(&level.name, "held", held.is_some());
        }
        self.release.set_sensitive(any);
        if all {
            self.graph.queue_draw();
        }
        let going = stage::going();
        self.of_songs.iter().for_each(|b| b.set_sensitive(going.long > 0.0));
        self.now.set_text(&said(heard, &going, stage::plays()));
    }
}

/// What there is now, in a line.
fn said(heard: &Heard, going: &Going, plays: Plays) -> String {
    if going.coming {
        return "Getting the song ready…".into();
    }
    if plays == Plays::Again && going.long == 0.0 {
        return "Nothing was heard yet. Play some music, go back to What is playing, and try again".into();
    }
    let place = if going.long > 0.0 { format!("{:.0} of {:.0} s     ", going.at, going.long) } else { String::new() };
    if heard.bpm <= 0.0 {
        return format!("{place}Nothing is playing. Pick a test song, make a kick, or hold a meter");
    }
    let there = |all: &[Player]| {
        let names: Vec<&str> = all.iter().filter(|p| p.shown > 0.05).map(|p| p.name.as_str()).collect();
        if names.is_empty() { "none".into() } else { names.join(" + ") }
    };
    format!("{place}{:.0} bpm     Scene: {}     Effect: {}", heard.bpm, there(&heard.scenes), there(&heard.effects))
}

/// The lanes of hits, the lowest first: which of `HITS`.
const LANES: [usize; 4] = [0, 1, 2, 3];
const LANE: f64 = 9.0;
const NAMES: f64 = 38.0;

fn draw_graph<'a>(cr: &gtk::cairo::Context, w: f64, h: f64, all: impl Iterator<Item = &'a Moment> + Clone) {
    let theme = crate::theme::now();
    let Some(end) = all.clone().last().map(|m| m.at) else { return };
    let x = |at: f32| NAMES + (w - NAMES) * (1.0 - ((end - at) / LATELY) as f64);
    let floor = h - LANE * LANES.len() as f64 - 3.0;
    let y = |v: f32| floor - (floor - 1.0) * v.clamp(0.0, 1.0) as f64;
    // (Cheap: it is drawn over and over beside a picture that must not wait. A point every two pixels, and no soft edges.)
    cr.set_antialias(gtk::cairo::Antialias::None);
    let mut last = f64::MIN;
    let points: Vec<&Moment> = all.clone().filter(|m| x(m.at) - last >= 2.0 && { last = x(m.at); true }).collect();
    if let (Some(first), Some(end)) = (points.first(), points.last()) {
        cr.move_to(x(first.at), floor);
        points.iter().for_each(|m| cr.line_to(x(m.at), y(m.volume)));
        cr.line_to(x(end.at), floor);
        crate::theme::set_source(cr, theme.accent, 0.40);
        _ = cr.fill();
        points.iter().for_each(|m| cr.line_to(x(m.at), y(m.energy)));
        cr.set_antialias(gtk::cairo::Antialias::Fast);
        crate::theme::set_source(cr, theme.text, 0.9);
        cr.set_line_width(1.5);
        _ = cr.stroke();
        cr.set_antialias(gtk::cairo::Antialias::None);
    }
    cr.set_font_size(10.0);
    for (n, &lane) in LANES.iter().enumerate() {
        let top = h - LANE * (n + 1) as f64;
        crate::theme::set_source(cr, theme.text, 0.72);
        cr.move_to(0.0, top + LANE - 1.5);
        _ = cr.show_text(HITS[lane].1);
        crate::theme::set_source(cr, theme.text, 0.10);
        cr.rectangle(NAMES, top + 1.0, w - NAMES, LANE - 2.0);
        _ = cr.fill();
        crate::theme::set_source(cr, theme.accent, 1.0);
        for m in all.clone().filter(|m| m.hits >> lane & 1 == 1) {
            cr.rectangle(x(m.at) - 1.0, top + 1.0, 2.0, LANE - 2.0);
        }
        _ = cr.fill();
    }
    crate::theme::set_source(cr, theme.text, 0.9);
    for m in all.filter(|m| m.hits >> 4 != 0) {
        cr.rectangle(x(m.at) - 0.5, 0.0, 1.0, h);
        cr.move_to(x(m.at) + 3.0, 9.0);
        _ = cr.show_text(if m.hits >> 4 & 1 == 1 { "drop" } else { "part" });
    }
    _ = cr.fill();
}
