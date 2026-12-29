//! A widget drawn once and shown as a picture until it changes. GTK works out a soft shadow (the title bar's halo: three
//! blurs for each text and icon) again in every frame of the window, whatever it is that moves there: a third of a frame's
//! work at 240 Hz.

use gtk4 as gtk;
use gtk::subclass::prelude::*;
use gtk::{gdk, glib, graphene, gsk, prelude::*};
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};

struct Picture {
    texture: gdk::Texture,
    /// Where it lies in the widget.
    area: graphene::Rect,
    /// The widget's size then.
    size: (i32, i32),
    made: Instant,
}

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Kept {
        pub(super) every: Cell<Duration>,
        picture: RefCell<Option<Picture>>,
        /// Runs while a change waits for its turn.
        soon: RefCell<Option<glib::SourceId>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Kept {
        const NAME: &'static str = "InkKept";
        type Type = super::Kept;
        type ParentType = gtk::Widget;

        fn class_init(class: &mut Self::Class) {
            class.set_layout_manager_type::<gtk::BinLayout>();
        }
    }

    impl ObjectImpl for Kept {
        fn dispose(&self) {
            while let Some(child) = self.obj().first_child() {
                child.unparent();
            }
        }
    }

    impl WidgetImpl for Kept {
        fn realize(&self) {
            self.parent_realize();
            // (With another size of the window it may lie between other pixels, and nobody else tells it.)
            let Some(surface) = self.obj().native().and_then(|n| n.surface()) else { return };
            let again = glib::clone!(#[weak(rename_to = w)] self.obj(), move |_: &gdk::Surface| {
                w.imp().picture.take();
                w.queue_draw();
            });
            surface.connect_width_notify(again.clone());
            surface.connect_height_notify(again.clone());
            surface.connect_scale_notify(again);
        }

        fn unrealize(&self) {
            self.picture.take();
            if let Some(soon) = self.soon.take() {
                soon.remove();
            }
            self.parent_unrealize();
        }

        // (Called when something in it changed, or when its turn has come: else GTK draws what it drew before.)
        fn snapshot(&self, snap: &gtk::Snapshot) {
            let widget = self.obj();
            let Some(child) = widget.first_child() else { return };
            let size = (widget.width(), widget.height());
            let early = self.picture.borrow().as_ref().filter(|p| p.size == size).and_then(|p| self.every.get().checked_sub(p.made.elapsed())).filter(|d| !d.is_zero());
            if let Some(left) = early {
                if self.soon.borrow().is_none() {
                    let turn = glib::clone!(#[weak] widget, move || {
                        widget.imp().soon.take();
                        widget.queue_draw();
                    });
                    self.soon.replace(Some(glib::timeout_add_local_once(left + Duration::from_millis(1), turn)));
                }
            } else {
                let own = gtk::Snapshot::new();
                widget.snapshot_child(&child, &own);
                let node = own.to_node();
                let picture = node.as_ref().and_then(|node| widget.picture(node));
                if let (Some(node), None) = (&node, &picture) {
                    snap.append_node(node);
                }
                self.picture.replace(picture.map(|(texture, area)| Picture { texture, area, size, made: Instant::now() }));
            }
            if let Some(p) = &*self.picture.borrow() {
                snap.append_texture(&p.texture, &p.area);
            }
        }
    }
}

glib::wrapper! {
    pub struct Kept(ObjectSubclass<imp::Kept>) @extends gtk::Widget, @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Kept {
    /// `child`, seen to change once in this time at most (zero: in every frame).
    pub fn new(child: &impl IsA<gtk::Widget>, every: Duration) -> Kept {
        let kept: Kept = glib::Object::new();
        kept.imp().every.set(every);
        child.set_parent(&kept);
        kept
    }

    /// `node` as a picture whose pixels are the screen's, and where it lies in the widget.
    fn picture(&self, node: &gsk::RenderNode) -> Option<(gdk::Texture, graphene::Rect)> {
        let native = self.native()?;
        let (scale, (dx, dy)) = (native.surface()?.scale(), native.surface_transform());
        let corner = self.compute_point(&native, &graphene::Point::zero())?;
        let b = node.bounds();
        // From where to where on one axis, in the screen's pixels but counted from the widget's corner.
        let span = |corner: f32, moved: f64, from: f32, long: f32| {
            let at = (corner as f64 + moved) * scale;
            let edge = |v: f32| at + v as f64 * scale;
            ((edge(from) + 0.01).floor() - at, (edge(from + long) - 0.01).ceil() - at)
        };
        let ((x0, x1), (y0, y1)) = (span(corner.x(), dx, b.x(), b.width()), span(corner.y(), dy, b.y(), b.height()));
        let large = gsk::TransformNode::new(node, Some(&gsk::Transform::new().scale(scale as f32, scale as f32)));
        let texture = native.renderer()?.render_texture(large, Some(&graphene::Rect::new(x0 as f32, y0 as f32, (x1 - x0) as f32, (y1 - y0) as f32)));
        let logical = |v: f64| (v / scale) as f32;
        Some((texture, graphene::Rect::new(logical(x0), logical(y0), logical(x1 - x0), logical(y1 - y0))))
    }
}
