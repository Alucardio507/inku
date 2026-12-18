//! The panel the picker opens in: inside the window (not a popover surface), growing out of
//! the dock's colour button or opening at the cursor.

use super::*;

/// Where the wheel panel hangs: at a point of the overlay (right click) or beside a widget
/// (the dock's colour button), optionally clear of a bigger one (the effect bar a colour button
/// sits in): then it lines up with the widget but stands off the bigger one's edge.
pub(super) enum Anchor {
    Point(P),
    Beside(gtk::Widget, gtk::PositionType, Option<gtk::Widget>),
}

/// The least room (px, on the side it opens on) worth fitting the panel into beside the widget
/// it keeps clear of: a smaller wheel than this is worse than covering part of that widget.
const CLEAR_MIN: f64 = BELOW + 200.0;

/// The picker in a panel drawn *inside* the main window (an overlay child), shown either beside
/// a widget (the dock's colour button) or at a point (right click).
///
/// It is deliberately not a `gtk::Popover`: a popover is a surface of its own, and while one
/// is open the compositor paces the window by that surface's frame callbacks, which capped the
/// whole app (canvas included) at roughly 75-80 fps instead of the screen's refresh rate. An
/// overlay child is painted as part of the window's own frame, so nothing changes in the pacing.
pub struct ColorPopover {
    pub(super) overlay: gtk::Overlay,
    pub(super) panel: gtk::Box,
    pub(super) picker: Rc<Picker>,
    pub(super) anchor: RefCell<Option<Anchor>>,
    pub(super) on_closed: RefCell<Vec<Box<dyn Fn()>>>,
    /// Counts the openings: a fade-in that belongs to an earlier opening stops when it sees a newer number.
    pub(super) fade_gen: Rc<Cell<u32>>,
    /// What had the keyboard when the panel opened: it gets it back when the panel closes.
    pub(super) refocus: RefCell<Option<glib::WeakRef<gtk::Widget>>>,
}

/// Gap between the panel and what it hangs on, and least distance from the window's edge.
pub(super) const GAP: i32 = 12;

pub(super) const EDGE: i32 = 8;

/// The panel fades in over this long (microseconds) when it opens.
pub(super) const FADE_IN_US: i64 = 110_000;

thread_local! {
    /// The window's one wheel panel, for colour buttons elsewhere (`ColourButton`).
    static SHARED: RefCell<std::rc::Weak<ColorPopover>> = const { RefCell::new(std::rc::Weak::new()) };
}

/// The wheel panel of the window, once there is one.
pub fn shared() -> Option<Rc<ColorPopover>> {
    SHARED.with(|s| s.borrow().upgrade())
}

/// Where `widget` is, in `ov`'s coordinates (x, y, w, h), also when it sits in a popover (a
/// surface of its own, placed relative to the window's).
pub(super) fn bounds_in(widget: &gtk::Widget, ov: &gtk::Overlay) -> Option<(i32, i32, i32, i32)> {
    let (wn, on) = (widget.native()?, ov.native()?);
    let r = if wn == on {
        widget.compute_bounds(ov)?
    } else {
        let popup = wn.surface()?.downcast::<gdk::Popup>().ok()?;
        let r = widget.compute_bounds(wn.upcast_ref::<gtk::Widget>())?;
        let (wx, wy) = wn.surface_transform();
        let (ox, oy) = on.surface_transform();
        let x = popup.position_x() as f64 + wx + r.x() as f64 - ox;
        let y = popup.position_y() as f64 + wy + r.y() as f64 - oy;
        let p = on.upcast_ref::<gtk::Widget>().compute_point(ov, &gtk::graphene::Point::new(x as f32, y as f32))?;
        gtk::graphene::Rect::new(p.x(), p.y(), r.width(), r.height())
    };
    Some((r.x() as i32, r.y() as i32, r.width() as i32, r.height() as i32))
}

impl ColorPopover {
    pub fn new(canvas: &InkCanvas, overlay: &gtk::Overlay) -> Rc<ColorPopover> {
        let picker = Picker::new(canvas);
        let panel = gtk::Box::new(gtk::Orientation::Vertical, 0);
        panel.add_css_class("ink-wheel");
        // GTK's overflow clip follows the CSS border radius and clips the picker child too;
        // without it, the child paints square white pixels into the otherwise translucent corners.
        panel.set_overflow(gtk::Overflow::Hidden);
        panel.set_halign(gtk::Align::Start);
        panel.set_valign(gtk::Align::Start);
        panel.append(picker.widget());
        panel.set_visible(false);
        overlay.add_overlay(&panel);

        let me = Rc::new(ColorPopover {
            overlay: overlay.clone(),
            panel,
            picker,
            anchor: RefCell::new(None),
            on_closed: RefCell::new(Vec::new()),
            fade_gen: Rc::new(Cell::new(0)),
            refocus: RefCell::default(),
        });
        SHARED.with(|s| *s.borrow_mut() = Rc::downgrade(&me));

        // Placement. (The dock's own handler answers for the dock and returns None for this
        // child, and the other way round.)
        {
            let weak = Rc::downgrade(&me);
            overlay.connect_get_child_position(move |ov, child| {
                let me = weak.upgrade()?;
                if child != me.panel.upcast_ref::<gtk::Widget>() {
                    return None;
                }
                Some(me.place(ov))
            });
        }

        // Click outside or Escape closes it. Capture phase, so it sees everything first; the
        // click is swallowed (as a popover's was) so it does not also start a stroke.
        let legacy = gtk::EventControllerLegacy::new();
        legacy.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let weak = Rc::downgrade(&me);
            legacy.connect_event(move |_, ev| {
                use gdk::EventType as E;
                let Some(me) = weak.upgrade() else { return glib::Propagation::Proceed };
                if !me.is_open() {
                    return glib::Propagation::Proceed;
                }
                match ev.event_type() {
                    E::ButtonPress | E::TouchBegin => {
                        // A right click closes the wheel wherever it lands, on the wheel too.
                        let secondary = ev.downcast_ref::<gdk::ButtonEvent>().is_some_and(|b| b.button() == gdk::BUTTON_SECONDARY);
                        let inside = me.contains_event(ev);
                        // Its eyedropper is waiting for a click on the canvas: let it through
                        // (and a right click there only gives up the picking), the wheel stays.
                        if me.picker.canvas.picking_once() && !inside {
                            return glib::Propagation::Proceed;
                        }
                        if inside && !secondary {
                            glib::Propagation::Proceed
                        } else {
                            me.close();
                            glib::Propagation::Stop
                        }
                    }
                    E::KeyPress => {
                        let escape = ev.downcast_ref::<gdk::KeyEvent>().is_some_and(|k| k.keyval() == gdk::Key::Escape);
                        if escape {
                            me.close();
                            glib::Propagation::Stop
                        } else {
                            glib::Propagation::Proceed
                        }
                    }
                    _ => glib::Propagation::Proceed,
                }
            });
        }
        overlay.add_controller(legacy);

        // The window changed size while the panel is open (e.g. leaving fullscreen): the wheel
        // was sized for the old window, so size it again (placement already follows by itself).
        {
            let weak = Rc::downgrade(&me);
            canvas.connect_resized(move || {
                let Some(me) = weak.upgrade() else { return };
                if me.is_open() {
                    me.fit_room();
                    me.overlay.queue_resize();
                }
            });
        }
        me
    }

    /// The panel's rectangle in overlay coordinates.
    pub(super) fn place(&self, ov: &gtk::Overlay) -> gdk::Rectangle {
        let (_, w, _, _) = self.panel.measure(gtk::Orientation::Horizontal, -1);
        let (_, h, _, _) = self.panel.measure(gtk::Orientation::Vertical, w);
        let (ow, oh) = (ov.width(), ov.height());
        let centred = ((ow - w) / 2, (oh - h) / 2);
        let (x, y) = match &*self.anchor.borrow() {
            // Below the pointer, centred on it; above it when there is no room below.
            Some(Anchor::Point((px, py))) => {
                let (px, py) = (*px as i32, *py as i32);
                let below = py + GAP;
                let above = py - GAP - h;
                (px - w / 2, if below + h + EDGE > oh && above >= EDGE { above } else { below })
            }
            Some(Anchor::Beside(widget, side, clear)) => match bounds_in(widget, ov) {
                Some(b) => {
                    let cy = b.1 + b.3 / 2 - h / 2;
                    let cx = b.0 + b.2 / 2 - w / 2;
                    // (The edge it stands off: the bigger widget's when there is one.)
                    let e = clear.as_ref().and_then(|c| bounds_in(c, ov)).unwrap_or(b);
                    match side {
                        gtk::PositionType::Left => (e.0 - GAP - w, cy),
                        gtk::PositionType::Right => (e.0 + e.2 + GAP, cy),
                        gtk::PositionType::Top => (cx, e.1 - GAP - h),
                        _ => (cx, e.1 + e.3 + GAP),
                    }
                }
                // The widget it hangs on cannot be located (not on screen any more): the middle
                // of the window beats the top-left corner, or nowhere.
                None => centred,
            },
            None => centred,
        };
        let x = x.clamp(EDGE, (ow - w - EDGE).max(EDGE));
        let y = y.clamp(EDGE, (oh - h - EDGE).max(EDGE));
        gdk::Rectangle::new(x, y, w, h)
    }

    /// Is the point (sx, sy), in surface coordinates (what GdkEvent reports), over the panel?
    #[allow(deprecated)] // translate_coordinates: deprecated in 4.12, still correct
    pub(super) fn contains_surface_point(&self, sx: f64, sy: f64) -> bool {
        let Some(native) = self.overlay.native() else { return false };
        let (nx, ny) = native.surface_transform();
        let nw: &gtk::Widget = native.upcast_ref();
        let Some((x, y)) = nw.translate_coordinates(&self.overlay, sx - nx, sy - ny) else { return false };
        self.panel.compute_bounds(&self.overlay).is_some_and(|r| {
            let (x, y) = (x as f32, y as f32);
            x >= r.x() && x <= r.x() + r.width() && y >= r.y() && y <= r.y() + r.height()
        })
    }

    /// Did `ev` (a press) land on the panel? (Not if it came from another surface, a popover.)
    pub fn contains_event(&self, ev: &gdk::Event) -> bool {
        if !self.is_open() || !self.panel.is_child_visible() {
            return false;
        }
        let window = self.overlay.native().and_then(|n| n.surface());
        if ev.surface().is_none() || ev.surface() != window {
            return false;
        }
        ev.position().is_some_and(|(sx, sy)| self.contains_surface_point(sx, sy))
    }

    /// Open beside `anchor` on the `side` of it, or, with `point` (overlay coordinates), below
    /// that point of the overlay. Opening it again while it is open moves it. It edits the pen.
    pub fn open(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, point: Option<P>) {
        self.picker.set_target(None);
        self.show(anchor, side, point);
    }

    /// Open beside `anchor` (and clear of `clear`, when there is room), editing `target`'s
    /// colour instead of the pen's.
    pub fn open_for(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, target: Target, clear: Option<gtk::Widget>) {
        self.picker.set_target(Some(target));
        self.show_clear(anchor, side, None, clear);
    }

    /// Is the panel open on the target with this id?
    pub fn editing(&self, id: u64) -> bool {
        self.is_open() && self.picker.target.borrow().as_ref().is_some_and(|t| t.id == id)
    }

    pub(super) fn show(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, point: Option<P>) {
        self.show_clear(anchor, side, point, None);
    }

    fn show_clear(&self, anchor: &impl IsA<gtk::Widget>, side: gtk::PositionType, point: Option<P>, clear: Option<gtk::Widget>) {
        // Over whatever was added to the overlay since (a card inside the window).
        if self.overlay.last_child().as_ref() != Some(self.panel.upcast_ref()) {
            self.panel.insert_before(&self.overlay, None::<&gtk::Widget>);
        }
        if !self.is_open() {
            let focus = self.overlay.root().and_then(|r| r.focus()).filter(|f| !f.is_ancestor(&self.panel));
            *self.refocus.borrow_mut() = focus.map(|f| f.downgrade());
        }
        *self.anchor.borrow_mut() = Some(match point {
            Some(p) => Anchor::Point(p),
            None => Anchor::Beside(anchor.upcast_ref::<gtk::Widget>().clone(), side, clear),
        });
        if point.is_some() {
            self.picker.canvas.cursor_covered(); // (opened at the pointer: it is over the wheel)
        }
        self.picker.reset_transient();
        self.fit_room();
        self.picker.sync();
        let was_open = self.panel.is_visible();
        // Over everything else floating on the canvas (the effect bar came after it): if the
        // two must overlap, the wheel being used is the one on top.
        if self.overlay.last_child().as_ref() != Some(self.panel.upcast_ref()) {
            self.panel.insert_before(&self.overlay, None::<&gtk::Widget>);
        }
        if !self.is_open() {
            let focus = self.overlay.root().and_then(|r| r.focus()).filter(|f| !f.is_ancestor(&self.panel));
            *self.refocus.borrow_mut() = focus.map(|f| f.downgrade());
        }
        self.panel.set_visible(true);
        self.overlay.queue_resize(); // (resize, not just allocate: the panel's size may have changed)
        self.overlay.queue_allocate();
        if was_open {
            self.panel.set_opacity(1.0); // moved while open: no new fade
        } else {
            self.fade_in();
        }
    }

    /// Size the wheel for the room it has: the window, or, when it keeps clear of a widget, the
    /// room on that side of it if that is enough (otherwise it takes the window and overlaps).
    pub(super) fn fit_room(&self) {
        let (ow, oh) = (self.overlay.width() as f64, self.overlay.height() as f64);
        let mut room = (ow, oh);
        if let Some(Anchor::Beside(_, side, Some(clear))) = &*self.anchor.borrow()
            && let Some(b) = bounds_in(clear, &self.overlay)
        {
            let space = match side {
                gtk::PositionType::Top => Some(b.1 - GAP),
                gtk::PositionType::Bottom => Some(oh as i32 - (b.1 + b.3) - GAP),
                _ => None,
            };
            if let Some(space) = space.map(f64::from).filter(|&s| s >= CLEAR_MIN) {
                room = (ow, space + EDGE as f64);
            }
        }
        self.picker.set_available(room.0, room.1);
    }

    /// Fade the panel in, so the wheel eases into view instead of popping up. Whatever happens
    /// (no frames because the window is in the background, a quick close and reopen), the panel
    /// ends fully opaque: a timer makes sure of it, and `close` resets it.
    pub(super) fn fade_in(&self) {
        let generation = self.fade_gen.get().wrapping_add(1);
        self.fade_gen.set(generation);
        self.panel.set_opacity(0.0);
        let (panel, gen_cell) = (self.panel.clone(), self.fade_gen.clone());
        let start: Cell<Option<i64>> = Cell::new(None);
        let _ = self.panel.add_tick_callback(move |_, clock| {
            if gen_cell.get() != generation {
                return glib::ControlFlow::Break; // a newer opening (or a close) took over
            }
            let now = clock.frame_time();
            let t0 = match start.get() {
                Some(t0) => t0,
                None => {
                    start.set(Some(now));
                    now
                }
            };
            let t = ((now - t0) as f64 / FADE_IN_US as f64).clamp(0.0, 1.0);
            panel.set_opacity(1.0 - (1.0 - t).powi(3)); // ease out
            if t >= 1.0 { glib::ControlFlow::Break } else { glib::ControlFlow::Continue }
        });
        let (panel, gen_cell) = (self.panel.clone(), self.fade_gen.clone());
        glib::timeout_add_local_once(std::time::Duration::from_millis(400), move || {
            if gen_cell.get() == generation {
                panel.set_opacity(1.0);
            }
        });
    }

    /// While its eyedropper waits for a click, the wheel steps aside (unseen and letting the
    /// pointer through) without closing: it comes back as it was, with the colour taken.
    pub(super) fn step_aside(&self, aside: bool) {
        self.panel.set_child_visible(!aside);
        if !aside && self.is_open() {
            self.overlay.queue_allocate();
        }
    }

    /// Does the keyboard sit in the panel (its colour field, a slider)?
    pub fn has_focus_within(&self) -> bool {
        self.is_open() && self.panel.state_flags().contains(gtk::StateFlags::FOCUS_WITHIN)
    }

    pub fn is_open(&self) -> bool {
        self.panel.is_visible()
    }

    /// Hide the panel (if shown), give the keyboard back to the canvas and tell the listeners.
    pub fn close(&self) {
        if !self.panel.is_visible() {
            return;
        }
        self.panel.set_visible(false);
        self.panel.set_child_visible(true); // (stepped aside for the eyedropper: back for next time)
        self.fade_gen.set(self.fade_gen.get().wrapping_add(1)); // ends a fade-in still running
        self.panel.set_opacity(1.0);
        *self.anchor.borrow_mut() = None;
        self.picker.canvas.cancel_pick_once(); // (its eyedropper was waiting for a click)
        self.picker.reset_transient();
        self.picker.set_target(None);
        let back = self.refocus.take().and_then(|w| w.upgrade()).filter(|w| w.is_mapped() && w.is_sensitive());
        match back {
            Some(w) => {
                w.grab_focus();
            }
            None => {
                self.picker.canvas.grab_focus();
            }
        }
        for f in self.on_closed.borrow().iter() {
            f();
        }
    }

    /// Follow the canvas's colour while open.
    pub fn sync(&self) {
        if self.is_open() {
            self.picker.sync();
        }
    }

    /// Before the window goes: take the panel out of the overlay.
    pub fn teardown(&self) {
        self.close();
        if self.panel.parent().is_some() {
            self.overlay.remove_overlay(&self.panel);
        }
    }

    /// Run `f` whenever the panel closes (the dock may then leave).
    pub fn connect_closed<F: Fn() + 'static>(&self, f: F) {
        self.on_closed.borrow_mut().push(Box::new(f));
    }
}
