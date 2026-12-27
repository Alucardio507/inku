//! The effect menu: opened from the bar's name button to swap the effect for another. Headings on
//! the left say what can be done to the picture (pointing at one opens it); on the right each effect of the chosen one says
//! what it does. The search looks through all of them. Both sides scroll, so more effects only
//! need their lines in `inku_fx::EffectKind`.

use super::*;
use super::icons::icon;
use inku_fx::{GROUPS, Group};

/// The menu's size, when the window has the room.
const SIDE_W: i32 = 280;
const LIST_W: i32 = 460;
const HEIGHT: i32 = 460;
const ICON: i32 = 32;
/// How long the pointer rests on a heading before it opens: one crossed on the way to the effects
/// does not.
const REST: Duration = Duration::from_millis(70);
/// What the bar under it and the window's edge take of the window's height.
const AROUND: i32 = 210;

fn line(text: &str, class: &str) -> gtk::Label {
    let label = gtk::Label::new(Some(text));
    label.set_xalign(0.0);
    label.add_css_class(class);
    label
}

/// A name over a line on what it is.
fn words(name: &str, about: &str) -> gtk::Box {
    let about = line(about, "ink-fx-about");
    about.set_wrap(true);
    let text = gtk::Box::new(gtk::Orientation::Vertical, 0);
    text.append(&line(name, "ink-fx-what"));
    text.append(&about);
    text
}

/// A heading's icon beside its words.
fn heading(group: Option<&Group>, words: &impl IsA<gtk::Widget>, size: i32) -> gtk::Box {
    let line = gtk::Box::new(gtk::Orientation::Horizontal, size / 3);
    line.append(&icon(group, size));
    line.append(words);
    line
}

fn row(child: &gtk::Box) -> gtk::ListBoxRow {
    gtk::ListBoxRow::builder().child(child).build()
}

fn scrolled(child: &gtk::ListBox, width: i32) -> gtk::ScrolledWindow {
    // (The scrollbar has a place of its own: nothing lies under it.)
    gtk::ScrolledWindow::builder()
        .hscrollbar_policy(gtk::PolicyType::Never)
        .overlay_scrolling(false)
        .width_request(width)
        .vexpand(true)
        .child(child)
        .build()
}

/// The effect of a row of the list (its rows are made in the order of `EffectKind::ALL`, which
/// sorting the list does not change).
fn kind_of(rows: &[gtk::ListBoxRow], row: &gtk::ListBoxRow) -> Option<EffectKind> {
    rows.iter().position(|r| r == row).map(|i| EffectKind::ALL[i])
}

/// The menu, with `current` lit and its heading open; `on_pick` is told the effect picked.
pub(super) fn menu(current: EffectKind, on_pick: impl Fn(EffectKind) + 'static) -> gtk::Popover {
    let search = gtk::SearchEntry::builder().placeholder_text("Search effects, e.g. motion, grayscale, retro").build();

    let side = gtk::ListBox::new();
    side.set_selection_mode(gtk::SelectionMode::Single);
    side.append(&row(&heading(None, &words("All effects", "Everything, under its headings"), ICON)));
    for group in &GROUPS {
        side.append(&row(&heading(Some(group), &words(group.name, group.about), ICON)));
    }

    let list = gtk::ListBox::new();
    list.set_selection_mode(gtk::SelectionMode::None);
    list.set_placeholder(Some(&line("No effect found", "ink-fx-about")));
    let rows: Rc<[gtk::ListBoxRow]> = EffectKind::ALL.iter().map(|k| row(&words(k.name(), k.summary()))).collect();
    for (r, kind) in rows.iter().zip(EffectKind::ALL) {
        if kind == current {
            r.add_css_class("current");
        }
        list.append(r);
    }

    // What is shown: a search looks everywhere, best match first; else the heading picked on the
    // left (`None`: all of them).
    let query = Rc::new(RefCell::new(String::new()));
    let page: Rc<Cell<Option<usize>>> = Rc::new(Cell::new(None));
    list.set_filter_func({
        let (rows, query, page) = (rows.clone(), query.clone(), page.clone());
        move |r| {
            let Some(kind) = kind_of(&rows, r) else { return false };
            let query = query.borrow();
            if query.is_empty() { page.get().is_none_or(|i| *kind.group() == GROUPS[i]) } else { kind.find(&query).is_some() }
        }
    });
    list.set_sort_func({
        let (rows, query) = (rows.clone(), query.clone());
        move |a, b| {
            let place = |r| {
                let at = rows.iter().position(|x| x == r).unwrap_or(0);
                (EffectKind::ALL[at].find(&query.borrow()).unwrap_or(usize::MAX), at)
            };
            place(a).cmp(&place(b)).into()
        }
    });
    list.set_header_func({
        let (rows, query, page) = (rows.clone(), query.clone(), page.clone());
        move |r, before| {
            let group = |r| kind_of(&rows, r).map(|k| k.group());
            let starts = query.borrow().is_empty() && page.get().is_none() && before.and_then(group) != group(r);
            let above = group(r).filter(|_| starts).map(|g| {
                let above = heading(Some(g), &line(g.name, "ink-fx-what"), 20);
                above.add_css_class("ink-fx-heading");
                above
            });
            r.set_header(above.as_ref());
        }
    });

    let side_scroll = scrolled(&side, SIDE_W);
    let list_scroll = scrolled(&list, LIST_W);
    let sides = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    sides.append(&side_scroll);
    sides.append(&list_scroll);
    let all = gtk::Box::new(gtk::Orientation::Vertical, 8);
    all.append(&search);
    all.append(&sides);
    let menu = gtk::Popover::new();
    menu.add_css_class("ink-fx-menu");
    menu.set_has_arrow(false);
    menu.set_child(Some(&all));
    search.set_key_capture_widget(Some(&menu)); // (typing searches, wherever the focus is)

    let renew: Rc<dyn Fn()> = {
        let (list, top) = (list.clone(), list_scroll.vadjustment());
        Rc::new(move || {
            list.invalidate_sort();
            list.invalidate_filter();
            list.invalidate_headers();
            top.set_value(0.0);
        })
    };
    // A heading picked ends the search; a search lets go of the heading, which comes back after it.
    side.connect_row_selected({
        let (search, query, page, renew) = (search.clone(), query.clone(), page.clone(), renew.clone());
        move |_, r| {
            let Some(r) = r else { return };
            page.set(usize::try_from(r.index() - 1).ok());
            query.borrow_mut().clear();
            if !search.text().is_empty() {
                search.set_text("");
            }
            renew();
        }
    });
    // Pointing at a heading opens it, but only once the pointer moves (not for lying where the menu
    // came up) and never over a search (that takes a click).
    let pointed: Rc<Cell<Option<i32>>> = Rc::new(Cell::new(None));
    let motion = gtk::EventControllerMotion::new();
    let came = Rc::new(Cell::new((0.0, 0.0)));
    motion.connect_enter({
        let came = came.clone();
        move |_, x, y| came.set((x, y))
    });
    motion.connect_leave({
        let pointed = pointed.clone();
        move |_| pointed.set(None)
    });
    motion.connect_motion({
        let (side, query) = (side.downgrade(), query.clone());
        move |_, x, y| {
            let Some(at) = side.upgrade().and_then(|s| s.row_at_y(y as i32)).map(|r| r.index()) else { return };
            if came.get() == (x, y) || pointed.replace(Some(at)) == Some(at) {
                return;
            }
            let (side, query, pointed) = (side.clone(), query.clone(), pointed.clone());
            glib::timeout_add_local_once(REST, move || {
                if let Some(side) = side.upgrade().filter(|_| pointed.get() == Some(at) && query.borrow().is_empty()) {
                    side.select_row(side.row_at_index(at).as_ref());
                }
            });
        }
    });
    side.add_controller(motion);
    search.set_search_delay(0);
    search.connect_search_changed({
        // (Weakly: the headings hold the search already.)
        let (side, query, page, renew) = (side.downgrade(), query.clone(), page.clone(), renew.clone());
        move |search| {
            let Some(side) = side.upgrade() else { return };
            let text = search.text().trim().to_string();
            if *query.borrow() == text {
                return;
            }
            let ended = text.is_empty();
            *query.borrow_mut() = text;
            if ended {
                side.select_row(side.row_at_index(page.get().map_or(0, |i| i as i32 + 1)).as_ref());
            } else {
                side.unselect_all();
            }
            renew();
        }
    });

    let pick = {
        let menu = menu.downgrade();
        Rc::new(move |kind: EffectKind| {
            if let Some(menu) = menu.upgrade() {
                menu.popdown();
            }
            on_pick(kind);
        })
    };
    list.connect_row_activated({
        let (rows, pick) = (rows.clone(), pick.clone());
        move |_, r| {
            if let Some(kind) = kind_of(&rows, r) {
                pick(kind);
            }
        }
    });
    // Enter takes the best match.
    search.connect_activate(move |search| {
        let text = search.text();
        let found = EffectKind::ALL.into_iter().filter_map(|k| k.find(&text).map(|rank| (rank, k)));
        if let Some((_, kind)) = found.min_by_key(|(rank, _)| *rank).filter(|_| !text.trim().is_empty()) {
            pick(kind);
        }
    });
    search.connect_stop_search({
        let menu = menu.downgrade();
        move |_| {
            if let Some(menu) = menu.upgrade() {
                menu.popdown();
            }
        }
    });

    let home = GROUPS.iter().position(|g| g == current.group()).map_or(0, |i| i as i32 + 1);
    side.select_row(side.row_at_index(home).as_ref());
    menu.connect_show(move |menu| {
        // Opened anew: no search left over, the effect's own heading, as tall as the window allows.
        search.set_text("");
        side.select_row(side.row_at_index(home).as_ref());
        let room = menu.root().map_or(HEIGHT, |w| w.height() - AROUND);
        sides.set_height_request(room.clamp(160, HEIGHT));
        search.grab_focus();
    });
    menu
}
