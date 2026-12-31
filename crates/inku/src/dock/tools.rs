//! The tool menu: click the tool button in the dock for every tool there is, the one in hand lit, with its key. A click takes a tool;
//! a right click (or the sliders beside its name) takes it and opens its settings, the brush editor.

use super::*;
use crate::canvas::ToolPanel;
use inku_brush::tool::Tool;

/// What can be in hand.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum InHand {
    Draws(Tool),
    Lasso,
    Transform,
    Picker,
}

/// The tools to choose from, and their keys. (The picker is held, not chosen.)
const TOOLS: [(InHand, &str); 5] =
    [(InHand::Draws(Tool::Pen), "C"), (InHand::Draws(Tool::Eraser), "E"), (InHand::Draws(Tool::Blend), "B"), (InHand::Lasso, "G"), (InHand::Transform, "Ctrl+T")];

impl InHand {
    pub(super) fn of(p: &ToolPanel) -> InHand {
        if p.transform {
            InHand::Transform
        } else if p.picking {
            InHand::Picker
        } else if p.lasso {
            InHand::Lasso
        } else {
            InHand::Draws(p.tool)
        }
    }

    /// Its icon and name.
    pub(super) fn face(self) -> (icon::Shape, &'static str) {
        match self {
            InHand::Draws(tool) => (crate::brushmenu::tool_icon(tool), tool.label()),
            InHand::Lasso => (icon::LASSO, "Lasso"),
            InHand::Transform => (icon::TRANSFORM, "Transform"),
            InHand::Picker => (icon::PICKER, "Picker"),
        }
    }

    fn take(self, canvas: &InkCanvas) {
        inku_diag::actions::did(format_args!("take the tool {}", self.face().1));
        match self {
            InHand::Draws(tool) => canvas.select_tool(tool),
            InHand::Lasso if !canvas.tool_panel().lasso => canvas.toggle_lasso(),
            InHand::Transform => canvas.begin_transform(),
            InHand::Lasso | InHand::Picker => {}
        }
    }
}

pub(super) struct ToolMenu {
    pub(super) popover: gtk::Popover,
    /// In the order of `TOOLS`: what takes the tool, and what opens its settings.
    rows: Vec<(gtk::ToggleButton, Option<gtk::Button>)>,
}

impl ToolMenu {
    /// The menu, attached to `parent` (the dock's tool button).
    pub(super) fn new(parent: &gtk::Button) -> ToolMenu {
        let list = gtk::Box::new(gtk::Orientation::Vertical, 4);
        for class in ["ink-brush-body", "ink-preset-list", "ink-tools"] {
            list.add_css_class(class);
        }
        let grid = gtk::Grid::builder().row_spacing(4).column_spacing(4).build();
        let rows = (0..).zip(TOOLS).map(|(y, (tool, key))| {
            let (shape, name) = tool.face();
            let (inside, label) = icon::labelled(shape, name);
            label.set_hexpand(true);
            let cap = icon::key(key);
            cap.set_margin_start(18);
            cap.set_valign(gtk::Align::Center);
            inside.append(&cap);
            let take = gtk::ToggleButton::builder().child(&inside).hexpand(true).focusable(false).build();
            let settings = matches!(tool, InHand::Draws(_)).then(|| {
                let b = gtk::Button::builder().child(&Icon::new(icon::TUNE)).focusable(false).build();
                icon::tip(&b, &[(icon::TUNE, &format!("{name} settings"), &["Right-click"])]);
                grid.attach(&b, 1, y, 1, 1);
                b
            });
            grid.attach(&take, 0, y, if settings.is_some() { 1 } else { 2 }, 1);
            (take, settings)
        }).collect();
        list.append(&grid);
        let popover = inku_ui::window::popover(parent, gtk::PositionType::Left);
        popover.add_css_class("ink-brush");
        popover.set_child(Some(&list));
        ToolMenu { popover, rows }
    }

    /// Light the tool in hand. While something is being transformed there is no other: that has to be applied or cancelled first.
    pub(super) fn show(&self, now: InHand) {
        for ((take, settings), (tool, _)) in self.rows.iter().zip(TOOLS) {
            take.set_active(tool == now);
            let free = now != InHand::Transform || tool == now;
            take.set_sensitive(free);
            if let Some(b) = settings {
                b.set_sensitive(free);
            }
        }
    }
}

impl Inner {
    pub(super) fn connect_tools(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        self.ui.tool.connect_clicked(move |_| {
            let Some(me) = weak.upgrade() else { return };
            let open = me.tool_menu.popover.is_visible();
            me.close_edits();
            me.dismiss_popovers();
            if !open {
                me.open_at_tool(|at| {
                    me.tool_menu.popover.set_pointing_to(at.as_ref());
                    me.tool_menu.popover.popup();
                });
            }
        });
        on_right_click(&self.ui.tool, self, Inner::open_brush_editor);
        for ((take, settings), (tool, _)) in self.tool_menu.rows.iter().zip(TOOLS) {
            let weak = Rc::downgrade(self);
            take.connect_clicked(move |_| {
                let Some(me) = weak.upgrade() else { return };
                tool.take(&me.canvas);
                me.sync(); // (the button switched itself, whatever the canvas did)
                me.dismiss_popovers();
            });
            if let Some(settings) = settings {
                let edit = move |me: &Rc<Inner>| {
                    tool.take(&me.canvas);
                    me.open_brush_editor();
                };
                on_right_click(take, self, edit);
                on_right_click(settings, self, edit);
                let weak = Rc::downgrade(self);
                settings.connect_clicked(move |_| {
                    if let Some(me) = weak.upgrade() {
                        edit(&me);
                    }
                });
            }
        }
    }

    /// The brush editor, on the tool in hand.
    pub(super) fn open_brush_editor(self: &Rc<Self>) {
        self.close_edits();
        self.dismiss_popovers();
        self.open_at_tool(|at| self.brush_menu.popup(at));
    }

    /// `open` one of the tool button's two panels, beside the dock, which stays out meanwhile.
    fn open_at_tool(self: &Rc<Self>, open: impl FnOnce(Option<gdk::Rectangle>)) {
        self.brush_open.set(true);
        self.ui.tool.set_has_tooltip(false); // (it would lie over the panel)
        self.brush_hover_gen.set(self.brush_hover_gen.get().wrapping_add(1));
        open(self.beside_dock(self.ui.tool.upcast_ref()));
        self.evaluate();
    }

    /// What opens from the tool button: the tool menu and the brush editor (one at a time).
    pub(super) fn tool_panels(&self) -> [&gtk::Popover; 2] {
        [&self.tool_menu.popover, self.brush_menu.popover()]
    }
}

fn on_right_click(widget: &impl IsA<gtk::Widget>, me: &Rc<Inner>, f: impl Fn(&Rc<Inner>) + 'static) {
    let weak = Rc::downgrade(me);
    let right = gtk::GestureClick::builder().button(gdk::BUTTON_SECONDARY).build();
    right.connect_pressed(move |g, _, _, _| {
        g.set_state(gtk::EventSequenceState::Claimed);
        if let Some(me) = weak.upgrade() {
            f(&me);
        }
    });
    widget.add_controller(right);
}

/// For the trial of the window.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;

    pub(crate) fn is_out(dock: &Dock) -> bool {
        dock.inner.out.get() && dock.inner.ui.panel.is_visible()
    }

    /// Click the dock's tool button.
    pub(crate) fn click(dock: &Dock) {
        dock.inner.ui.tool.emit_clicked();
    }

    /// Click the tool of this name in the menu, or the button for its settings.
    pub(crate) fn pick(dock: &Dock, name: &str, settings: bool) {
        let at = TOOLS.iter().position(|(tool, _)| tool.face().1 == name).expect("a tool");
        let (take, edit) = &dock.inner.tool_menu.rows[at];
        if settings { edit.as_ref().expect("it has settings").emit_clicked() } else { take.emit_clicked() }
    }

    /// The name on the tool button, and whether the menu and the brush editor are open.
    pub(crate) fn seen(dock: &Dock) -> (String, [bool; 2]) {
        (dock.inner.ui.tool_label.text().into(), dock.inner.tool_panels().map(|p| p.is_visible()))
    }
}
