//! Small line icons in the text's colour, the same whatever icon theme the desktop has (`Icon`).

use crate::theme;
use gtk4 as gtk;
use gtk::subclass::prelude::*;
use gtk::{gdk, glib, graphene, gsk, prelude::*};
use std::cell::Cell;

/// What an icon shows: lines and filled shapes, as SVG paths on a square of `SIDE`.
#[derive(Clone, Copy)]
pub struct Shape {
    pub lines: &'static str,
    pub filled: &'static str,
}

pub const SIDE: i32 = 18;

impl Shape {
    /// Drawn with its corner at (0, 0), `SIDE` large; `edge`: over a picture, with an edge of the ground's colour.
    pub fn draw(self, snap: &gtk::Snapshot, colour: &gdk::RGBA, edge: bool) {
        let stroke = |width: f32| {
            let stroke = gsk::Stroke::new(width);
            stroke.set_line_cap(gsk::LineCap::Round);
            stroke.set_line_join(gsk::LineJoin::Round);
            stroke
        };
        if let Ok(lines) = gsk::Path::parse(self.lines) {
            if edge {
                snap.append_stroke(&lines, &stroke(3.6), &theme::rgba(theme::now().ground, 0.45));
            }
            snap.append_stroke(&lines, &stroke(1.5), colour);
        }
        if let Ok(filled) = gsk::Path::parse(self.filled) {
            snap.append_fill(&filled, gsk::FillRule::Winding, colour);
        }
    }

    /// The same for a card drawn by hand: its corner at (x, y), `side` large.
    pub fn draw_at(self, snap: &gtk::Snapshot, (x, y): (f32, f32), side: f32, colour: &gdk::RGBA) {
        snap.save();
        snap.translate(&graphene::Point::new(x, y));
        snap.scale(side / SIDE as f32, side / SIDE as f32);
        self.draw(snap, colour, false);
        snap.restore();
    }
}

macro_rules! shapes {
    ($($(#[$doc:meta])* $name:ident = $lines:literal, $filled:literal;)*) => {
        $($(#[$doc])* pub const $name: Shape = Shape { lines: $lines, filled: $filled };)*
        #[cfg(test)]
        const ALL: &[Shape] = &[$($name),*];
    };
}

shapes! {
    FOLDER = "M2.5 5v8.5h13V6.5H9L7.5 5z", "";
    /// Light and dark: only the values, or swapped.
    VALUES = "M3 9a6 6 0 1 0 12 0a6 6 0 1 0 -12 0z", "M9 3a6 6 0 0 1 0 12z";
    MIRROR = "M9 2.5v13M7 5L2.5 13H7zM11 5l4.5 8H11z", "";
    LIVING = "M9 2.5C8 5 4 8 4 11a5 5 0 0 0 10 0C14 8 10 5 9 2.5z", "";
    /// Something with others around it, and with others under it.
    AROUND = "M2.5 3.5h13v11h-13z", "M6 6.5h6v5H6z";
    UNDER = "M2.5 3.5h13v11h-13zM5 12h8", "";
    /// A line that goes up and down, as the time frames take; and the same in a panel.
    PACE = "M2.5 10.5h3l2-6 3 9 2-5h3", "";
    PACE_PANEL = "M2.5 3.5h13v11h-13zM5 9.5h1.5l1.5-3 2 5 1.5-2H13", "";
    // The tools.
    BRUSH = "M15 3L8.5 9.5M8.5 9.5c-2.5-.5-4 1-4 3c0 1-.7 1.8-2 2c2.5 1 6.5.5 7-3c.1-.8-.3-1.6-1-2z", "";
    ERASER = "M10.5 3.5L15 8L8.5 14.5H5.5L2.5 11.5zM6.5 7.5L11 12M8.5 14.5H15", "";
    BLEND = "M2.5 9a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0 -9 0zM6.5 9a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0 -9 0z", "";
    LASSO = "M9 3C13 3 15.5 4.8 15.5 7.2S13 11.5 9 11.5S2.5 9.6 2.5 7.2S5 3 9 3zM5.5 10.8c-1.5.7-1.5 2.2 0 2.5c1.2.2 1.2 1.3.3 2.2", "";
    PICKER = "M8.5 5.5l4 4M9.5 6.5L3.5 12.5v2h2L11.5 8.5M11.5 6.5L14.5 3.5", "";
    TRANSFORM = "M4.5 4.5h9v9h-9z", "M3 3h3v3H3zM12 3h3v3h-3zM3 12h3v3H3zM12 12h3v3h-3z";
    // Settings.
    SETTINGS = "M4.4 9a4.6 4.6 0 1 0 9.2 0a4.6 4.6 0 1 0 -9.2 0zM7.4 9a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0 -3.2 0zM9 2.2v2M9 13.8v2M2.2 9h2M13.8 9h2M12.4 5.6L13.8 4.2M12.4 12.4L13.8 13.8M5.6 12.4L4.2 13.8M5.6 5.6L4.2 4.2", "";
    SIZE = "M6 3H3V6M12 3H15V6M3 12V15H6M15 12V15H12M6.5 11.5L11.5 6.5", "";
    PAPER = "M4.5 2.5H10.5L14 6V15.5H4.5zM10.5 2.5V6H14", "";
    WINDOW = "M2.5 3.5h13v11h-13zM2.5 6.5h13", "";
    TAG = "M3 3H8.5L15 9.5L9.5 15L3 8.5z", "M5 6a1 1 0 1 0 2 0a1 1 0 1 0 -2 0z";
    SOUND = "M7 13V4.5L14 3V11.5", "M3.2 13a1.9 1.9 0 1 0 3.8 0a1.9 1.9 0 1 0 -3.8 0zM10.2 11.5a1.9 1.9 0 1 0 3.8 0a1.9 1.9 0 1 0 -3.8 0z";
    PLAY = "M5.5 3.5V14.5L14.5 9z", "";
    POINTER = "M4.5 2.5V13.5L7.5 10.7L9.5 15L11.5 14L9.5 9.8H13.5z", "";
    LOG = "M4 2.5h10v13H4zM6.5 6h5M6.5 9h5M6.5 12h3", "";
    FLAG = "M4.5 15.5V3.5H14L11.5 6.5L14 9.5H4.5", "";
    SWITCH = "M5.5 5.5h7a3.5 3.5 0 0 1 0 7h-7a3.5 3.5 0 0 1 0 -7z", "M10.6 9a1.8 1.8 0 1 0 3.6 0a1.8 1.8 0 1 0 -3.6 0z";
    TUNE = "M2.5 5.5h6M12.5 5.5h3M8.5 5.5a2 2 0 1 0 4 0a2 2 0 1 0 -4 0zM2.5 12.5h3M9.5 12.5h6M5.5 12.5a2 2 0 1 0 4 0a2 2 0 1 0 -4 0z", "";
    // Layers, and what is done to them.
    LAYERS = "M9 2.5L15.5 6L9 9.5L2.5 6zM2.5 9L9 12.5L15.5 9M2.5 12L9 15.5L15.5 12", "";
    PLUS = "M9 3.5v11M3.5 9h11", "";
    COPY = "M6.5 2.5h9v9h-9zM11.5 11.5v4h-9v-9h4", "";
    MERGE = "M9 2.5V10M5.8 7L9 10.2L12.2 7M3 14h12", "";
    MERGE_ALL = "M9 2V8M6.2 5.5L9 8.2L11.8 5.5M3 11.5h12M3 15h12", "";
    SELECTION = "M2.5 5V2.5H5M8 2.5h2M13 2.5h2.5V5M15.5 8v2M15.5 13v2.5H13M10 15.5H8M5 15.5H2.5V13M2.5 10V8", "";
    EFFECTS = "M8 3C8.6 6.6 9.9 7.9 13.5 8.5C9.9 9.1 8.6 10.4 8 14C7.4 10.4 6.1 9.1 2.5 8.5C6.1 7.9 7.4 6.6 8 3zM14 12v3.5M12.2 13.8h3.5", "";
    // Files and brushes.
    SAVE = "M9 2.5V10.5M6 7.5L9 10.5L12 7.5M3 11.5V15H15V11.5", "";
    BIN = "M3 5h12M7 5V3h4V5M4.5 5L5.3 15.5H12.7L13.5 5M7.5 8v4.5M10.5 8v4.5", "";
    RESET = "M4 5.5A6 6 0 1 1 3 9.5M4 2.5V5.8H7.3", "";
    PASTE = "M6 4H4V15.5H14V4H12M6.5 2.5h5v3h-5z", "";
    // The pages of the brush editor (the paint is `LIVING`'s drop, what follows the pen is `WAVE`).
    TIP = "M3 9a6 6 0 1 0 12 0a6 6 0 1 0 -12 0z", "M6.5 9a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0 -5 0z";
    STROKE = "M3 14C3 5 8 16 9 9S13 3 15 5", "";
    WAVE = "M2.5 9C4.5 3 7 3 9 9S13.5 15 15.5 9", "";
    // Answers and signs.
    CHECK = "M3.5 9.5L7.5 13.5L14.5 5", "";
    CLOSE = "M4.5 4.5L13.5 13.5M13.5 4.5L4.5 13.5", "";
    BACK = "M6 4L2.8 7.2L6 10.4M3 7.2H11a3.6 3.6 0 0 1 0 7.2H7", "";
    MINUS = "M3.5 9h11", "";
    DOWN = "M5 7L9 11L13 7", "";
    UP = "M5 11L9 7L13 11", "";
    SWAP = "M3 6H14M11.3 3.3L14 6L11.3 8.7M15 12H4M6.7 9.3L4 12L6.7 14.7", "";
    UP_DOWN = "M6 15V4M3.3 6.7L6 4L8.7 6.7M12 3V14M9.3 11.3L12 14L14.7 11.3", "";
    TIMES = "M5 5L13 13M13 5L5 13", "";
    DIVIDE = "M3.5 9h11", "M7.6 4.7a1.4 1.4 0 1 0 2.8 0a1.4 1.4 0 1 0 -2.8 0zM7.6 13.3a1.4 1.4 0 1 0 2.8 0a1.4 1.4 0 1 0 -2.8 0z";
    EYE = "M2 9C5 4.2 13 4.2 16 9C13 13.8 5 13.8 2 9z", "M7 9a2 2 0 1 0 4 0a2 2 0 1 0 -4 0z";
    EYE_OFF = "M2 9C5 4.2 13 4.2 16 9C13 13.8 5 13.8 2 9zM4 14.5L14 3.5", "";
    WARNING = "M9 2.5L16 15H2zM9 7v3.8", "M8.1 13a.9 .9 0 1 0 1.8 0a.9 .9 0 1 0 -1.8 0z";
    INFO = "M2.5 9a6.5 6.5 0 1 0 13 0a6.5 6.5 0 1 0 -13 0zM9 8.5v4", "M8.1 5.8a.9 .9 0 1 0 1.8 0a.9 .9 0 1 0 -1.8 0z";
    CLOCK = "M2.5 9a6.5 6.5 0 1 0 13 0a6.5 6.5 0 1 0 -13 0zM9 5V9L11.8 10.8", "";
    OPACITY = "M9 2.5C8 5 4 8 4 11a5 5 0 0 0 10 0C14 8 10 5 9 2.5z", "M4.8 11a4.2 4.2 0 0 0 8.4 0z";
    // Time, and chance.
    PAUSE = "M6 4v10M12 4v10", "";
    STEP = "M4.5 4V14L11.5 9zM14 4v10", "";
    START = "M13.5 4V14L6.5 9zM4 4v10", "";
    DICE = "M3 3h12v12H3z", "M5.2 6.2a1 1 0 1 0 2 0a1 1 0 1 0 -2 0zM8 9a1 1 0 1 0 2 0a1 1 0 1 0 -2 0zM10.8 11.8a1 1 0 1 0 2 0a1 1 0 1 0 -2 0z";
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Icon {
        pub shape: Cell<Option<Shape>>,
        /// Over a picture: with an edge of the ground's colour.
        pub edged: Cell<bool>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Icon {
        const NAME: &'static str = "InkIcon";
        type Type = super::Icon;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for Icon {}

    impl WidgetImpl for Icon {
        fn measure(&self, _: gtk::Orientation, _: i32) -> (i32, i32, i32, i32) {
            (SIDE, SIDE, -1, -1)
        }

        fn snapshot(&self, snap: &gtk::Snapshot) {
            let (Some(shape), colour) = (self.shape.get(), self.obj().color()) else { return };
            // (In the middle, where a style makes it larger than the icon.)
            let (w, h) = (self.obj().width() - SIDE, self.obj().height() - SIDE);
            snap.translate(&graphene::Point::new(w as f32 / 2.0, h as f32 / 2.0));
            shape.draw(snap, &colour, self.edged.get());
        }
    }
}

glib::wrapper! {
    pub struct Icon(ObjectSubclass<imp::Icon>) @extends gtk::Widget, @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Icon {
    /// For a panel, which has a ground of its own.
    pub fn new(shape: Shape) -> Icon {
        let icon: Icon = glib::Object::new();
        icon.add_css_class("ink-icon");
        icon.imp().shape.set(Some(shape));
        icon.set_halign(gtk::Align::Center);
        icon.set_valign(gtk::Align::Center);
        icon
    }

    /// For the title bar, which lies over a picture.
    pub fn edged(shape: Shape) -> Icon {
        let icon = Icon::new(shape);
        icon.imp().edged.set(true);
        icon
    }

    pub fn set_shape(&self, shape: Shape) {
        self.imp().shape.set(Some(shape));
        self.queue_draw();
    }
}

/// An icon and what it stands for beside it.
pub fn labelled(shape: Shape, text: &str) -> (gtk::Box, gtk::Label) {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    let label = gtk::Label::builder().label(text).xalign(0.0).build();
    row.append(&Icon::new(shape));
    row.append(&label);
    (row, label)
}

/// A button of an icon and a text (the label, for a text that changes: `set_label` would take the icon away).
/// The keyboard stays where it is.
pub fn button(shape: Shape, text: &str) -> (gtk::Button, gtk::Label) {
    let (row, label) = labelled(shape, text);
    row.set_halign(gtk::Align::Center);
    (gtk::Button::builder().child(&row).focusable(false).build(), label)
}

/// The same, to be switched on and off.
pub fn toggle(shape: Shape, text: &str) -> gtk::ToggleButton {
    let (row, _) = labelled(shape, text);
    row.set_halign(gtk::Align::Center);
    gtk::ToggleButton::builder().child(&row).focusable(false).build()
}

/// A key or gesture, as a small keycap.
pub fn key(text: &str) -> gtk::Label {
    gtk::Label::builder().label(text).css_classes(["ink-key"]).build()
}

/// A tooltip of what `widget` can do, a row each: icon, name, and the keys or gestures for it.
pub fn tip(widget: &impl IsA<gtk::Widget>, rows: &[(Shape, &str, &[&str])]) {
    let table = gtk::Grid::builder().row_spacing(6).column_spacing(18).build();
    for (y, &(shape, name, keys)) in (0..).zip(rows) {
        table.attach(&labelled(shape, name).0, 0, y, 1, 1);
        let caps = gtk::Box::builder().spacing(4).halign(gtk::Align::End).build();
        keys.iter().for_each(|k| caps.append(&key(k)));
        table.attach(&caps, 1, y, 1, 1);
    }
    widget.set_has_tooltip(true);
    widget.connect_query_tooltip(move |_, _, _, _, tooltip| {
        tooltip.set_custom(Some(&table));
        true
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_icon_can_be_drawn() {
        for Shape { lines, filled } in ALL {
            assert!(gsk::Path::parse(lines).is_ok() && gsk::Path::parse(filled).is_ok(), "{lines} {filled}");
        }
    }
}
