//! Settings > "Trouble": the way to report a problem, and the switches that turn a part of the engine off to see whether it is the broken one (`inku_diag::flags`).

use super::*;

/// The report button (wired by the panel), and it with the switches under it, folded away.
pub(super) fn rows() -> (gtk::Button, gtk::Box) {
    let report = gtk::Button::with_label("Report a problem…");
    report.set_focusable(false);
    report.set_tooltip_text(Some("F12: saves a folder with your words, a picture of the window and the log, for whoever fixes it. Nothing is sent"));

    let list = gtk::Box::new(gtk::Orientation::Vertical, 6);
    let hint = gtk::Label::new(Some("Turn one off and try again: if the trouble is gone, that part is the broken one. All are on again at the next launch."));
    hint.set_wrap(true);
    hint.set_max_width_chars(30);
    hint.set_xalign(0.0);
    list.append(&hint);
    for flag in inku_diag::flags::ALL {
        let on = gtk::Switch::new();
        on.set_active(flag.on());
        on.set_valign(gtk::Align::Center);
        on.set_tooltip_text(Some(&format!("Off: {}", flag.off)));
        on.connect_active_notify(|s| flag.set(s.is_active()));
        let name = gtk::Label::new(Some(flag.title));
        name.set_xalign(0.0);
        name.set_hexpand(true);
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 16);
        row.append(&name);
        row.append(&on);
        list.append(&row);
    }
    let fold = gtk::ToggleButton::with_label("Debug switches");
    fold.set_focusable(false);
    fold.set_active(std::env::var("INKU_SHOW").is_ok_and(|v| v == "settings:debug")); // (for screenshots)
    fold.bind_property("active", &list, "visible").sync_create().build();

    let all = gtk::Box::new(gtk::Orientation::Vertical, 6);
    all.append(&report);
    all.append(&fold);
    all.append(&list);
    (report, all)
}
