//! Settings > "React to sound": the switch, and under it how strongly, how freely with the colours,
//! and the outputs to listen to (in the panel itself: a list that pops up would close the settings).

use super::*;

/// The switch and the choice of output. Usable only while the living background is on.
pub(super) fn rows(living_backdrop: &gtk::Switch) -> gtk::Box {
    let on = gtk::Switch::new();
    on.set_active(crate::settings::react_to_sound());
    on.set_valign(gtk::Align::Center);
    on.set_tooltip_text(Some("The living background moves to what the computer plays. Only listens while this is on; no sound is kept, and the microphone is never used"));
    let name = gtk::Label::new(Some("React to sound"));
    name.set_xalign(0.0);
    name.set_hexpand(true);
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 16);
    row.append(&name);
    row.append(&on);

    let strength = slider("Strength", "How strongly the background moves to the sound", 200.0, crate::settings::sound_strength(), crate::settings::set_sound_strength);
    let colours = slider("Colours", "How far the sound may take the colours from the drawing's own: left = never, right = anywhere", 100.0, crate::settings::sound_colours(), crate::settings::set_sound_colours);

    let list = gtk::Box::new(gtk::Orientation::Vertical, 4);
    // (What is plugged in changes: asked again each time the list comes into view.)
    list.connect_map(|list| {
        let list = list.clone();
        glib::spawn_future_local(async move {
            let found = gio::spawn_blocking(inku_audio::outputs).await.unwrap_or_else(|_| Err(std::io::Error::other("asking failed")));
            fill(&list, found);
        });
    });
    let more = gtk::Box::new(gtk::Orientation::Vertical, 6);
    more.set_visible(on.is_active());
    more.append(&strength);
    more.append(&colours);
    more.append(&list);
    let shown = more.clone();
    on.connect_active_notify(move |s| {
        crate::settings::set_react_to_sound(s.is_active());
        shown.set_visible(s.is_active());
    });

    let all = gtk::Box::new(gtk::Orientation::Vertical, 6);
    all.append(&row);
    all.append(&more);
    living_backdrop.bind_property("active", &all, "sensitive").sync_create().build();
    all
}

/// A named slider from 0 to `most` percent.
fn slider(name: &str, tip: &str, most: f64, now: f32, set: fn(f32)) -> gtk::Box {
    let scale = gtk::Scale::with_range(gtk::Orientation::Horizontal, 0.0, most, 5.0);
    scale.set_draw_value(false);
    scale.set_hexpand(true);
    scale.set_focusable(false);
    scale.set_tooltip_text(Some(tip));
    crate::no_wheel::ignore_wheel(&scale);
    scale.set_value(now as f64 * 100.0);
    scale.connect_value_changed(move |s| set(s.value() as f32 / 100.0));
    let label = gtk::Label::new(Some(name));
    label.set_xalign(0.0);
    label.set_width_chars(8);
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 16);
    row.append(&label);
    row.append(&scale);
    row
}

/// One button per output, "Automatic" first. An output chosen earlier that is gone stays listed.
fn fill(list: &gtk::Box, found: std::io::Result<Vec<inku_audio::Output>>) {
    while let Some(child) = list.first_child() {
        list.remove(&child);
    }
    let outputs = match found {
        Ok(outputs) => outputs,
        Err(error) => {
            inku_diag::log::warn(format!("no list of audio outputs: {error}"));
            let note = gtk::Label::new(Some("Needs PipeWire (pw-cli, pw-record)"));
            note.set_xalign(0.0);
            note.add_css_class("dim");
            list.append(&note);
            return;
        }
    };
    let chosen = crate::settings::sound_source();
    let mut choices = vec![(None, "Automatic".to_string(), "Whatever the desktop plays on".to_string())];
    if let Some(gone) = chosen.as_ref().filter(|c| outputs.iter().all(|o| o.name != **c)) {
        choices.push((Some(gone.clone()), format!("{gone} (not connected)"), "Until it is back: whatever the desktop plays on".into()));
    }
    choices.extend(outputs.into_iter().map(|o| (Some(o.name.clone()), o.label, o.name)));
    let mut first: Option<gtk::ToggleButton> = None;
    for (output, label, tip) in choices {
        let text = gtk::Label::new(Some(&label));
        text.set_ellipsize(gtk::pango::EllipsizeMode::End);
        text.set_max_width_chars(26);
        let button = gtk::ToggleButton::new();
        button.set_child(Some(&text));
        button.add_css_class("ink-mode");
        button.set_focusable(false);
        button.set_tooltip_text(Some(&tip));
        match &first {
            Some(f) => button.set_group(Some(f)),
            None => first = Some(button.clone()),
        }
        button.set_active(output == chosen);
        button.connect_toggled(move |b| {
            if b.is_active() {
                crate::settings::set_sound_source(output.as_deref());
            }
        });
        list.append(&button);
    }
}
