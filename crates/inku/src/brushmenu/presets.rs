//! The preset chooser in the editor's header: a button naming the current brush (or "Custom"
//! once it was edited), opening a list of the tool's built-in brushes and the user's own
//! (`brush::library`). "Save as…" keeps the current brush under a name; "Delete" forgets a
//! user brush. Naming needs the keyboard, which the editor never takes (shortcuts keep working
//! while it is open), so it asks in a small window of its own.

use super::Edit;
use inku_brush::library::{builtins, name_of, Library, Named};
use inku_brush::preset::BrushPreset;
use inku_brush::tool::Tool;
use inku_ui::icon::{self, Icon};
use gtk4 as gtk;
use gtk::{glib, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::{Rc, Weak};

pub(super) struct Presets {
    pub(super) button: gtk::Button,
    label: gtk::Label,
    menu: gtk::Popover,
    builtin_grid: gtk::Grid,
    user_grid: gtk::Grid,
    none_yet: gtk::Label,
    delete: gtk::Button,
    edit: Edit,
    tool: Cell<Tool>,
    builtins: RefCell<Vec<Named>>,
    user: RefCell<Vec<Named>>,
    /// The brush the editor shows.
    current: Cell<BrushPreset>,
    /// One button per listed preset, with the preset it loads.
    items: RefCell<Vec<(gtk::ToggleButton, BrushPreset)>>,
    me: RefCell<Weak<Presets>>,
}

fn grid() -> gtk::Grid {
    let g = gtk::Grid::new();
    g.set_column_spacing(4);
    g.set_row_spacing(4);
    g.set_column_homogeneous(true);
    g
}

impl Presets {
    pub(super) fn new(edit: Edit) -> Rc<Presets> {
        let label = gtk::Label::new(Some("Custom"));
        label.set_xalign(0.0);
        label.set_hexpand(true);
        label.set_ellipsize(gtk::pango::EllipsizeMode::End);
        let arrow = Icon::new(icon::DOWN);
        arrow.add_css_class("dim");
        let inside = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        inside.append(&label);
        inside.append(&arrow);
        let button = gtk::Button::new();
        button.set_child(Some(&inside));
        button.add_css_class("ink-choice");
        button.add_css_class("ink-preset");
        button.set_focusable(false);
        button.set_tooltip_text(Some("Brushes to choose from, and your own."));

        let (builtin_grid, user_grid) = (grid(), grid());
        let heading = |text: &str| {
            let l = gtk::Label::new(Some(text));
            l.set_xalign(0.0);
            l.add_css_class("dim");
            l
        };
        let none_yet = gtk::Label::new(Some("None yet: set a brush up, then save it here."));
        none_yet.set_xalign(0.0);
        none_yet.set_wrap(true);
        none_yet.add_css_class("dim");
        let (save, _) = icon::button(icon::SAVE, "Save as…");
        save.set_tooltip_text(Some("Keep the brush as it is now under a name of its own."));
        let (delete, _) = icon::button(icon::BIN, "Delete");
        delete.set_tooltip_text(Some("Forget this brush of yours."));
        let actions = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        actions.set_homogeneous(true);
        actions.append(&save);
        actions.append(&delete);
        let list = gtk::Box::new(gtk::Orientation::Vertical, 8);
        list.add_css_class("ink-brush-body");
        list.add_css_class("ink-preset-list");
        list.append(&heading("Built in"));
        list.append(&builtin_grid);
        list.append(&heading("Yours"));
        list.append(&user_grid);
        list.append(&none_yet);
        list.append(&actions);
        list.set_size_request(280, -1);

        let menu = gtk::Popover::new();
        inku_ui::window::hang(&menu, &button);
        menu.set_position(gtk::PositionType::Bottom);
        menu.set_has_arrow(false);
        // Non-grabbing like the editor itself (see `paint::mode_chooser`); the editor closes it.
        menu.set_autohide(false);
        menu.set_cascade_popdown(false);
        menu.add_css_class("ink-brush");
        menu.set_child(Some(&list));

        let me = Rc::new(Presets {
            button,
            label,
            menu,
            builtin_grid,
            user_grid,
            none_yet,
            delete,
            edit,
            tool: Cell::new(Tool::Pen),
            builtins: RefCell::new(Vec::new()),
            user: RefCell::new(Vec::new()),
            current: Cell::new(BrushPreset::default()),
            items: RefCell::new(Vec::new()),
            me: RefCell::new(Weak::new()),
        });
        *me.me.borrow_mut() = Rc::downgrade(&me);
        {
            let menu = me.menu.clone();
            me.button.connect_clicked(move |_| if menu.is_visible() { menu.popdown() } else { menu.popup() });
        }
        {
            let weak = Rc::downgrade(&me);
            save.connect_clicked(move |_| {
                if let Some(me) = weak.upgrade() {
                    me.menu.popdown();
                    me.ask_name();
                }
            });
        }
        {
            let weak = Rc::downgrade(&me);
            me.delete.connect_clicked(move |_| {
                let Some(me) = weak.upgrade() else { return };
                let Some(name) = me.user_name() else { return };
                if let Some(lib) = user_library(me.tool.get())
                    && let Err(e) = lib.remove(&name) {
                        inku_diag::log::warn(format!("could not delete brush preset {name}: {e}"));
                    }
                me.reload();
            });
        }
        me
    }

    /// List the presets of `tool` (the editor opens on it).
    pub(super) fn set_tool(&self, tool: Tool) {
        self.tool.set(tool);
        *self.builtins.borrow_mut() = builtins(tool);
        self.reload();
    }

    /// Read the user's presets again and rebuild the list.
    fn reload(&self) {
        *self.user.borrow_mut() = user_library(self.tool.get()).map(|l| l.list()).unwrap_or_default();
        let mut items = Vec::new();
        for (grid, list) in [(&self.builtin_grid, &self.builtins), (&self.user_grid, &self.user)] {
            while let Some(child) = grid.first_child() {
                grid.remove(&child);
            }
            for (k, n) in list.borrow().iter().enumerate() {
                let b = gtk::ToggleButton::with_label(&n.name);
                b.set_focusable(false);
                if let Some(l) = b.child().and_downcast::<gtk::Label>() {
                    l.set_ellipsize(gtk::pango::EllipsizeMode::End);
                }
                grid.attach(&b, (k % 2) as i32, (k / 2) as i32, 1, 1);
                let (weak, preset) = (self.me.borrow().clone(), n.preset);
                b.connect_clicked(move |_| {
                    let Some(me) = weak.upgrade() else { return };
                    me.menu.popdown();
                    (me.edit)(&|o| *o = preset);
                    me.show(&me.current.get()); // (choosing the current one again changes nothing)
                });
                items.push((b, n.preset));
            }
        }
        self.none_yet.set_visible(self.user.borrow().is_empty());
        *self.items.borrow_mut() = items;
        self.show(&self.current.get());
    }

    /// The name of the current brush if it is one of the user's.
    fn user_name(&self) -> Option<String> {
        let user = self.user.borrow();
        name_of(&self.current.get(), &[&user]).map(str::to_owned)
    }

    pub(super) fn show(&self, o: &BrushPreset) {
        self.current.set(*o);
        let (b, u) = (self.builtins.borrow(), self.user.borrow());
        // The user's name wins: a saved copy of a built-in brush is called what they called it.
        let name = name_of(o, &[&u, &b]);
        self.label.set_text(name.unwrap_or("Custom"));
        self.delete.set_sensitive(name_of(o, &[&u]).is_some());
        let p = o.sanitized();
        for (button, preset) in self.items.borrow().iter() {
            if button.is_active() != (*preset == p) {
                button.set_active(*preset == p);
            }
        }
    }

    pub(super) fn close_lists(&self) {
        self.menu.popdown();
    }

    /// Close the list unless `hit` (what a click landed on) is its button.
    pub(super) fn close_lists_unless(&self, hit: &gtk::Widget) {
        if !(*hit == self.button.clone().upcast::<gtk::Widget>() || hit.is_ancestor(&self.button)) {
            self.menu.popdown();
        }
    }

    /// Ask for a name in a small window, then save the current brush under it.
    fn ask_name(&self) {
        let window = gtk::Window::new();
        window.set_title(Some("Save brush"));
        window.set_modal(true);
        window.set_resizable(false);
        if let Some(parent) = self.button.root().and_downcast::<gtk::Window>() {
            window.set_transient_for(Some(&parent));
        }
        let entry = gtk::Entry::new();
        entry.set_placeholder_text(Some("Name"));
        // A name to start from: one of the user's keeps its own, a built-in becomes "My pencil".
        let suggestion = self.user_name().unwrap_or_else(|| {
            let b = self.builtins.borrow();
            match name_of(&self.current.get(), &[&b]) {
                Some(name) => format!("My {}", name.to_lowercase()),
                None => "My brush".to_string(),
            }
        });
        entry.set_text(&suggestion);
        entry.set_activates_default(true);
        let hint = gtk::Label::new(Some("A brush of yours with the same name is replaced."));
        hint.add_css_class("dim");
        hint.set_xalign(0.0);
        let ((cancel, _), (save, _)) = (icon::button(icon::BACK, "Cancel"), icon::button(icon::SAVE, "Save"));
        [&cancel, &save].into_iter().for_each(|b| b.set_focusable(true)); // (a window of its own, with the keyboard)
        save.add_css_class("suggested-action");
        let buttons = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        buttons.set_halign(gtk::Align::End);
        buttons.append(&cancel);
        buttons.append(&save);
        let body = gtk::Box::new(gtk::Orientation::Vertical, 10);
        {
            let m = &body;
            m.set_margin_top(16);
            m.set_margin_bottom(16);
            m.set_margin_start(16);
            m.set_margin_end(16);
        }
        body.append(&entry);
        body.append(&hint);
        body.append(&buttons);
        window.set_child(Some(&body));
        window.set_default_widget(Some(&save));
        let enable = {
            let save = save.clone();
            move |e: &gtk::Entry| save.set_sensitive(!e.text().trim().is_empty())
        };
        enable(&entry);
        entry.connect_changed(enable);
        {
            let window = window.clone();
            cancel.connect_clicked(move |_| window.close());
        }
        {
            let (window, entry, weak, preset, tool) = (window.clone(), entry.clone(), self.me.borrow().clone(), self.current.get(), self.tool.get());
            save.connect_clicked(move |_| {
                let name = entry.text().trim().to_string();
                if name.is_empty() {
                    return;
                }
                match user_library(tool).map(|l| l.save(&name, &preset)) {
                    Some(Ok(())) => {}
                    Some(Err(e)) => inku_diag::log::warn(format!("could not save brush preset {name}: {e}")),
                    None => inku_diag::log::warn("no data folder to save brush presets in"),
                }
                if let Some(me) = weak.upgrade()
                    && me.tool.get() == tool {
                        me.reload();
                    }
                window.close();
            });
        }
        window.present();
        glib::idle_add_local_once(move || {
            entry.grab_focus();
        });
    }
}

/// The user's presets of `tool`, in inku's data folder.
fn user_library(tool: Tool) -> Option<Library> {
    crate::settings::data_dir().map(|dir| Library::for_tool(&dir, tool))
}
