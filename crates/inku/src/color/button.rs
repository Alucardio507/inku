//! The round colour button: shows a colour, opens the picker for it, and follows changes.

use super::*;

/// A colour the wheel can edit instead of the pen's: whoever owns it reads and sets it.
#[derive(Clone)]
pub struct Target {
    /// Tells targets apart (one per `ColourButton`).
    pub(super) id: u64,
    pub(super) get: Rc<dyn Fn() -> Rgb>,
    pub(super) set: Rc<dyn Fn(Rgb)>,
    /// What its owner does around picking it off the canvas with the wheel's eyedropper, if
    /// anything (an effect shows the original picture meanwhile).
    pub(super) pick: Option<PickHooks>,
}

impl Target {
    /// A colour of the caller's own for the wheel (`ColorPopover::open_for`).
    pub fn new(get: impl Fn() -> Rgb + 'static, set: impl Fn(Rgb) + 'static, pick: Option<PickHooks>) -> Target {
        Target { id: next_target_id(), get: Rc::new(get), set: Rc::new(set), pick }
    }

    pub fn id(&self) -> u64 {
        self.id
    }
}

/// A new id for a `Target`.
pub(super) fn next_target_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// What a colour button's owner does around picking its colour off the canvas: `start` before
/// the click is waited for (an effect shows the original picture, so the colour is the
/// picture's, not the preview's), `end` once it is over.
#[derive(Clone)]
pub struct PickHooks {
    pub start: Rc<dyn Fn()>,
    pub end: Rc<dyn Fn()>,
}

/// A colour setting's button (an effect's colour, the paper colour in Settings): a swatch of the
/// colour that opens the app's own wheel (never the desktop's colour dialog) on it, and closes
/// it again on a second click or when the button goes off screen.
#[derive(Clone)]
pub struct ColourButton {
    pub(super) button: gtk::Button,
    pub(super) area: gtk::DrawingArea,
    pub(super) colour: Rc<Cell<Rgb>>,
    pub(super) id: u64,
    pub(super) changed: Rc<RefCell<Vec<Box<dyn Fn(Rgb)>>>>,
    /// The wheel hangs beside this widget (the button itself, or what holds it).
    pub(super) anchor: Rc<RefCell<gtk::Widget>>,
    pub(super) side: gtk::PositionType,
    /// The wheel stays clear of this widget (say, the bar the button is in) when there is room.
    pub(super) clear: Rc<RefCell<Option<glib::WeakRef<gtk::Widget>>>>,
    pub(super) pick: Rc<RefCell<Option<PickHooks>>>,
}

impl ColourButton {
    /// A button showing `colour`; the wheel opens on the `side` of it.
    pub fn new(colour: Rgb, side: gtk::PositionType) -> ColourButton {
        let area = gtk::DrawingArea::new();
        area.set_content_width(38);
        area.set_content_height(18);
        let button = gtk::Button::new();
        button.set_child(Some(&area));
        button.add_css_class("ink-colour-button");
        button.set_focus_on_click(false);
        button.set_valign(gtk::Align::Center);
        let me = ColourButton {
            area: area.clone(),
            colour: Rc::new(Cell::new(colour)),
            id: next_target_id(),
            changed: Rc::default(),
            anchor: Rc::new(RefCell::new(button.clone().upcast())),
            side,
            clear: Rc::default(),
            pick: Rc::default(),
            button,
        };
        me.update_tip();
        {
            let colour = me.colour.clone();
            area.set_draw_func(move |_, cr, w, h| swatch(cr, w as f64, h as f64, 5.0, colour.get()));
        }
        {
            // (Weak: the button holds this closure.)
            let weak = me.downgrade();
            me.button.connect_clicked(move |_| {
                let Some(me2) = weak.upgrade() else { return };
                let Some(wheel) = shared() else { return };
                if wheel.editing(me2.id) {
                    wheel.close();
                    return;
                }
                let target = Target {
                    id: me2.id,
                    get: Rc::new({
                        let colour = me2.colour.clone();
                        move || colour.get()
                    }),
                    set: Rc::new({
                        let me3 = me2.downgrade();
                        move |c| {
                            if let Some(me3) = me3.upgrade() {
                                me3.apply(c);
                            }
                        }
                    }),
                    pick: me2.pick.borrow().clone(),
                };
                let anchor = me2.anchor.borrow().clone();
                let clear = me2.clear.borrow().as_ref().and_then(|w| w.upgrade());
                wheel.open_for(&anchor, me2.side, target, clear);
            });
        }
        {
            // Gone from the screen (its popover closed, the effect bar went): so does the wheel.
            let id = me.id;
            me.button.connect_unmap(move |_| {
                if let Some(wheel) = shared().filter(|w| w.editing(id)) {
                    wheel.close();
                }
            });
        }
        me
    }

    pub fn widget(&self) -> &gtk::Button {
        &self.button
    }

    /// Hang the wheel beside `widget` instead of the button (say, the panel the button is in).
    pub fn set_anchor(&self, widget: &impl IsA<gtk::Widget>) {
        *self.anchor.borrow_mut() = widget.clone().upcast();
    }

    /// Keep the wheel clear of `widget` (the panel or bar the button sits in) when it opens, if
    /// the window has the room.
    pub fn set_keep_clear(&self, widget: &impl IsA<gtk::Widget>) {
        *self.clear.borrow_mut() = Some(widget.upcast_ref::<gtk::Widget>().downgrade());
    }

    /// Run the owner's `hooks` around the wheel's eyedropper picking this colour off the canvas.
    pub fn set_canvas_pick(&self, hooks: PickHooks) {
        *self.pick.borrow_mut() = Some(hooks);
    }

    pub fn colour(&self) -> Rgb {
        self.colour.get()
    }

    /// Show `c` (and tell the listeners, if it is a change); an open wheel follows.
    pub fn set_colour(&self, c: Rgb) {
        if self.apply(c)
            && let Some(wheel) = shared().filter(|w| w.editing(self.id)) {
                wheel.sync();
            }
    }

    /// Run `f` with the new colour whenever it changes.
    pub fn connect_changed(&self, f: impl Fn(Rgb) + 'static) {
        self.changed.borrow_mut().push(Box::new(f));
    }

    pub(super) fn apply(&self, c: Rgb) -> bool {
        if self.colour.replace(c) == c {
            return false;
        }
        self.area.queue_draw();
        self.update_tip();
        for f in self.changed.borrow().iter() {
            f(c);
        }
        true
    }

    pub(super) fn update_tip(&self) {
        self.button.set_tooltip_text(Some(&format!("{}  ·  click for the colour wheel", hex(self.colour.get()))));
    }

    /// The same button, held weakly (for the closures the wheel keeps).
    pub(super) fn downgrade(&self) -> WeakColourButton {
        WeakColourButton {
            button: self.button.downgrade(),
            area: self.area.clone(),
            colour: Rc::downgrade(&self.colour),
            id: self.id,
            changed: Rc::downgrade(&self.changed),
            anchor: Rc::downgrade(&self.anchor),
            side: self.side,
            clear: Rc::downgrade(&self.clear),
            pick: Rc::downgrade(&self.pick),
        }
    }
}

pub(super) struct WeakColourButton {
    pub(super) button: glib::WeakRef<gtk::Button>,
    pub(super) area: gtk::DrawingArea,
    pub(super) colour: std::rc::Weak<Cell<Rgb>>,
    pub(super) id: u64,
    pub(super) changed: std::rc::Weak<RefCell<Vec<Box<dyn Fn(Rgb)>>>>,
    pub(super) anchor: std::rc::Weak<RefCell<gtk::Widget>>,
    pub(super) side: gtk::PositionType,
    pub(super) clear: std::rc::Weak<RefCell<Option<glib::WeakRef<gtk::Widget>>>>,
    pub(super) pick: std::rc::Weak<RefCell<Option<PickHooks>>>,
}

impl WeakColourButton {
    pub(super) fn upgrade(&self) -> Option<ColourButton> {
        Some(ColourButton {
            button: self.button.upgrade()?,
            area: self.area.clone(),
            colour: self.colour.upgrade()?,
            id: self.id,
            changed: self.changed.upgrade()?,
            anchor: self.anchor.upgrade()?,
            side: self.side,
            clear: self.clear.upgrade()?,
            pick: self.pick.upgrade()?,
        })
    }
}
