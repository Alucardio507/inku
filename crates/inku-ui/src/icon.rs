//! Small line icons in the text's colour, the same whatever icon theme the desktop has (`Icon`).

use crate::theme;
use gtk4 as gtk;
use gtk::subclass::prelude::*;
use gtk::{glib, gsk, prelude::*};
use std::cell::Cell;

/// What an icon shows: lines and filled shapes, as SVG paths on a square of `SIDE`.
#[derive(Clone, Copy)]
pub struct Shape {
    pub lines: &'static str,
    pub filled: &'static str,
}

const SIDE: i32 = 18;

pub const FOLDER: Shape = Shape { lines: "M2.5 5v8.5h13V6.5H9L7.5 5z", filled: "" };
pub const VALUES: Shape = Shape { lines: "M3 9a6 6 0 1 0 12 0a6 6 0 1 0 -12 0z", filled: "M9 3a6 6 0 0 1 0 12z" };
pub const MIRROR: Shape = Shape { lines: "M9 2.5v13M7 5L2.5 13H7zM11 5l4.5 8H11z", filled: "" };
pub const LIVING: Shape = Shape { lines: "M9 2.5C8 5 4 8 4 11a5 5 0 0 0 10 0C14 8 10 5 9 2.5z", filled: "" };
/// Something with others around it, and with others under it.
pub const AROUND: Shape = Shape { lines: "M2.5 3.5h13v11h-13z", filled: "M6 6.5h6v5H6z" };
pub const UNDER: Shape = Shape { lines: "M2.5 3.5h13v11h-13zM5 12h8", filled: "" };

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Icon {
        pub shape: Cell<Option<Shape>>,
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
            let stroke = |width: f32| {
                let stroke = gsk::Stroke::new(width);
                stroke.set_line_cap(gsk::LineCap::Round);
                stroke.set_line_join(gsk::LineJoin::Round);
                stroke
            };
            if let Ok(lines) = gsk::Path::parse(shape.lines) {
                // (An edge of the ground's colour, to be seen on a picture too.)
                snap.append_stroke(&lines, &stroke(3.6), &theme::rgba(theme::now().ground, 0.45));
                snap.append_stroke(&lines, &stroke(1.5), &colour);
            }
            if let Ok(filled) = gsk::Path::parse(shape.filled) {
                snap.append_fill(&filled, gsk::FillRule::Winding, &colour);
            }
        }
    }
}

glib::wrapper! {
    pub struct Icon(ObjectSubclass<imp::Icon>) @extends gtk::Widget, @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Icon {
    pub fn new(shape: Shape) -> Icon {
        let icon: Icon = glib::Object::new();
        icon.imp().shape.set(Some(shape));
        icon.set_halign(gtk::Align::Center);
        icon.set_valign(gtk::Align::Center);
        icon
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_icon_can_be_drawn() {
        for Shape { lines, filled } in [FOLDER, VALUES, MIRROR, LIVING, AROUND, UNDER] {
            assert!(gsk::Path::parse(lines).is_ok() && gsk::Path::parse(filled).is_ok(), "{lines} {filled}");
        }
    }
}
