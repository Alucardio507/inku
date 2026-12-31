//! Where the dock sits and how it shows: its rectangle at an edge, how far it peeks out as
//! the pointer approaches, the slider maths, and following the pointer.

use super::*;

/// Where the dock sits in a window area of `w` x `h`: (x, y, width, height). `dw` is its
/// width (less than the full width while it slides), `natural_h` its preferred content height.
pub(super) fn dock_rect(edge: Edge, w: f64, h: f64, dw: f64, natural_h: f64) -> (f64, f64, f64, f64) {
    let safe_room = (h - 2.0 * MIN_GAP).max(0.0);
    // MAX_H limits discretionary height, not the space GTK says the controls require. The
    // previous unconditional `.min(MAX_H)` could allocate 620px to a box whose minimum was
    // 633px (the two dock sliders plus the controls), producing a GTK critical on every layout.
    // Keep at least the natural content height whenever the window can fit it; only borrow the
    // top/bottom breathing room when necessary. If the window itself is shorter than the content,
    // use all available height rather than positioning the dock outside the window.
    let content_min = natural_h.min(h.max(0.0));
    let preferred = (h * HEIGHT_FRAC).max(natural_h).min(MAX_H).max(content_min);
    let dh = if preferred <= safe_room { preferred } else { preferred.min(h.max(0.0)) };
    let y = ((h - dh) * 0.5).max(0.0).round();
    let x = match edge {
        Edge::Right => w - MARGIN - dw,
        Edge::Left => MARGIN,
    };
    (x.round(), y, dw, dh)
}

/// How far out the dock should be when the pointer is `dist` pixels from the window edge:
/// 0 when far, rising smoothly to `PEEK_MAX` as it closes in, and 1 (fully out) when close.
pub(super) fn approach(dist: f64) -> f64 {
    if dist <= FULL_W {
        1.0
    } else if dist >= APPROACH_W {
        0.0
    } else {
        let t = 1.0 - (dist - FULL_W) / (APPROACH_W - FULL_W);
        PEEK_MAX * t * t * (3.0 - 2.0 * t)
    }
}

/// Brush size runs from 1px to the whole canvas, so the slider is logarithmic: the same
/// distance on the slider is the same *relative* change at every size (as Ctrl+scroll already is).
pub(super) fn size_to_t(px: f64, lo: f64, hi: f64) -> f64 {
    if hi <= lo {
        return 0.0;
    }
    ((px.max(lo).ln() - lo.ln()) / (hi.ln() - lo.ln())).clamp(0.0, 1.0)
}

pub(super) fn t_to_size(t: f64, lo: f64, hi: f64) -> f64 {
    (lo.ln() + t.clamp(0.0, 1.0) * (hi.ln() - lo.ln())).exp()
}

/// A brush size as the dock writes it, and as its slider sets it (so the number is the size, not
/// something near it): whole pixels, tenths below 10.
pub(super) fn shown_size(px: f64) -> f64 {
    let tenths = (px * 10.0).round() / 10.0;
    if tenths < 10.0 { tenths } else { px.round() }
}

impl Inner {
    pub(super) fn connect_pointer(self: &Rc<Self>) {
        // Where the pointer is (mouse, or a pen hovering). Capture phase: the dock sees every
        // motion over the window, whatever widget it is over, without taking anything from it.
        let motion = gtk::EventControllerMotion::new();
        motion.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        motion.connect_enter(move |c, x, y| {
            if let Some(me) = weak.upgrade()
                && me.accept_pointer(c) {
                    me.moved(x, y);
                }
        });
        let weak = Rc::downgrade(self);
        motion.connect_motion(move |c, x, y| {
            if let Some(me) = weak.upgrade()
                && me.accept_pointer(c) {
                    me.moved(x, y);
                }
        });
        let weak = Rc::downgrade(self);
        motion.connect_leave(move |c| {
            // Moving onto the dock is also a "leave" for the overlay's own area in some
            // GTK versions: only believe it when the pointer is really gone.
            if c.contains_pointer() {
                return;
            }
            if let Some(me) = weak.upgrade() {
                if !me.accept_pointer(c) {
                    return; // a mouse leaving while the pen is in use says nothing about the pen
                }
                me.pointer.set(None);
                me.evaluate();
            }
        });
        self.overlay.add_controller(motion);

        // Buttons and the pen. Only observed (always `Proceed`): a slider drag is not disturbed.
        let legacy = gtk::EventControllerLegacy::new();
        legacy.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        legacy.connect_event(move |_, ev| {
            use gdk::EventType as E;
            let Some(me) = weak.upgrade() else { return glib::Propagation::Proceed };
            // Which end of the pen is near: over the dock the canvas never hears of it, but the
            // sliders must edit the eraser while the eraser end is the one in use.
            if matches!(ev.event_type(), E::MotionNotify | E::EnterNotify | E::ProximityIn | E::ButtonPress)
                && let Some(tool) = ev.device_tool() {
                    me.canvas.set_pen_eraser(tool.tool_type() == gdk::DeviceToolType::Eraser);
                }
            match ev.event_type() {
                E::ButtonPress | E::TouchBegin => {
                    let on_panel = me.pointer.get().is_some_and(|p| me.over_panel(p));
                    // Hover counters are only hints for delayed hover-closing. GTK can miss
                    // a leave event during initial map / native-surface transitions, leaving
                    // layer_hover_count stale until the next focus change. Never let that stale
                    // counter veto an outside click: native popover surfaces are checked below,
                    // while the actual settings trigger keeps its own click-toggle behavior.
                    // The colour wheel (open on the pen, or on a colour in Settings) is not
                    // "outside" either: picking a colour must not close the panel it is for.
                    let on_popup = me.settings_hovered.get()
                        || me.settings_btn_hovered.get()
                        || me.tool_menu.popover.is_visible() && ev.position().is_some_and(|(x, y)| me.over_tool_button(x, y))
                        || me.colors.contains_event(ev);
                    // Popovers are separate GDK surfaces. Do not interpret events originating
                    // inside the layer navigator or one of its child context menus as outside
                    // clicks, even if a motion leave/enter pair was missed by the window surface.
                    let on_layer_surface = ev.surface().as_ref()
                        .is_some_and(|surface| me.is_popup_surface(surface));
                    // Dismiss when the press is outside the actual popup surfaces, including
                    // clicks on other dock controls. The trigger is tracked separately so clicking
                    // Settings (or the tool button) itself remains a proper toggle.
                    if !on_popup && !on_layer_surface {
                        me.dismiss_popovers();
                    }
                    if on_panel {
                        me.held.set(true);
                        me.cancel_timer();
                        // A drag starts at the dock's current position. Do not keep sliding the
                        // panel underneath the pointer while GTK owns the pointer grab.
                        me.set_target(me.anim.get());
                    } else if !on_popup && me.editing.get() {
                        me.canvas.grab_focus(); // a click elsewhere applies the typed value
                    }
                }
                E::ButtonRelease | E::TouchEnd | E::TouchCancel => {
                    if me.held.replace(false) {
                        // Let GtkRange finish its release handling before reconciling the model.
                        // The model stayed authoritative while the pointer owned the slider.
                        let weak = Rc::downgrade(&me);
                        glib::idle_add_local_once(move || {
                            if let Some(me) = weak.upgrade() {
                                me.sync();
                                me.evaluate();
                            }
                        });
                    }
                }
                // A pen lifted out of the tablet's range sends no more motion: it is gone.
                E::ProximityOut => {
                    me.canvas.set_pen_eraser(false);
                    me.pointer.set(None);
                    me.evaluate();
                }
                _ => {}
            }
            glib::Propagation::Proceed
        });
        self.overlay.add_controller(legacy);
    }

    /// Should the event the motion controller is handling move the dock's idea of the pointer?
    /// A pen always does. A mouse (or touchpad) does not while a pen was in use a moment ago:
    /// the mouse may be parked by the dock's edge while the pen hovers on the other side, and its
    /// jitter, or the synthetic enter it gets when the window comes back, would slide the dock
    /// out under the pen and make the cursor flicker between the dock's and the canvas's. The
    /// same rule as the canvas's (see `PEN_PRIORITY_US` there).
    pub(super) fn accept_pointer(&self, c: &gtk::EventControllerMotion) -> bool {
        let now = glib::monotonic_time();
        let pen = c.current_event().is_some_and(|ev| ev.device_tool().is_some());
        if pen {
            self.pen_seen.set(now);
            return true;
        }
        if self.held.get() {
            return true; // a slider in the mouse's hand follows the mouse
        }
        let seen = self.pen_seen.get();
        seen == 0 || now - seen >= PEN_PRIORITY_US
    }

    pub(super) fn forget_pointer(self: &Rc<Self>) {
        self.pointer.set(None);
        self.pen_seen.set(0);
        self.out.set(false);
        self.cancel_timer();
        self.evaluate();
    }

    pub(super) fn moved(self: &Rc<Self>, x: f64, y: f64) {
        self.pointer.set(Some((x, y)));
        // Over the dock the canvas hears nothing: keep its (hidden) brush cursor in step.
        if let Some(p) = self.overlay.compute_point(&self.canvas, &gtk::graphene::Point::new(x as f32, y as f32)) {
            self.canvas.track_hidden_pointer(p.x() as f64, p.y() as f64);
        }
        self.evaluate();
    }

    /// The dock's rectangle when fully out (x, y, w, h), in overlay coordinates.
    pub(super) fn full_box(&self) -> (f64, f64, f64, f64) {
        let (nat_w, natural_h) = self.dims.get();
        dock_rect(self.edge.get(), self.overlay.width() as f64, self.overlay.height() as f64, nat_w, natural_h)
    }

    /// Is `p` over the part of the dock that is on screen right now?
    pub(super) fn over_panel(&self, (px, py): (f64, f64)) -> bool {
        let a = self.anim.get();
        if a <= MIN_SHOW {
            return false;
        }
        let (x, y, w, h) = self.full_box();
        let away = (1.0 - a) * (w + MARGIN);
        let x = match self.edge.get() {
            Edge::Right => x + away,
            Edge::Left => x - away,
        };
        px >= x && px <= x + w && py >= y && py <= y + h
    }

    /// Is `p` within `pad` pixels of the fully-out dock?
    pub(super) fn near_dock(&self, (px, py): (f64, f64), pad: f64) -> bool {
        let (x, y, w, h) = self.full_box();
        px >= x - pad && px <= x + w + pad && py >= y - pad && py <= y + h + pad
    }

    /// How far out the dock should be, from where the pointer is.
    pub(super) fn want(&self) -> f64 {
        if self.held.get()
            || self.wheel_open.get()
            || self.layers_open.get()
            || self.settings_open.get()
            || self.editing.get()
            || self.brush_open.get()
        {
            return 1.0; // a slider is in hand, or the wheel hangs on the dock: never pull it away
        }
        let Some(p) = self.pointer.get() else { return 0.0 };
        if self.canvas.is_busy() {
            return 0.0; // drawing, panning or lassoing: keep out of the way
        }
        if self.over_panel(p) || (self.out.get() && self.near_dock(p, KEEP_PAD)) {
            return 1.0;
        }
        let (_, y, _, h) = self.full_box();
        if p.1 < y - BAND_PAD || p.1 > y + h + BAND_PAD {
            return 0.0;
        }
        let w = self.overlay.width() as f64;
        approach(match self.edge.get() {
            Edge::Right => w - p.0,
            Edge::Left => p.0,
        })
    }

    pub(super) fn evaluate(self: &Rc<Self>) {
        if self.held.get() {
            self.cancel_timer();
            self.set_target(self.anim.get());
            return;
        }
        let want = self.want();
        if want >= 1.0 {
            self.cancel_timer();
            self.out.set(true);
            self.set_target(1.0);
        } else if self.out.get() {
            self.arm_leave(); // leaving a fully open dock: wait a moment, it may be a slip
        } else {
            self.cancel_timer();
            self.set_target(want); // a peek follows the pointer without delay
        }
    }

    pub(super) fn arm_leave(self: &Rc<Self>) {
        if self.timer.borrow().is_some() {
            return;
        }
        let weak = Rc::downgrade(self);
        let id = glib::timeout_add_local_once(Duration::from_millis(HIDE_DELAY_MS), move || {
            if let Some(me) = weak.upgrade() {
                me.timer.borrow_mut().take(); // this timer is over; nothing left to cancel
                me.out.set(false);
                me.evaluate();
            }
        });
        *self.timer.borrow_mut() = Some(id);
    }

    pub(super) fn cancel_timer(&self) {
        let pending = self.timer.borrow_mut().take();
        if let Some(id) = pending {
            id.remove();
        }
    }

    pub(super) fn set_target(self: &Rc<Self>, t: f64) {
        self.target.set(t);
        if (self.anim.get() - t).abs() > 1e-3 {
            self.start_anim();
        }
    }

    /// Ease `anim` towards `target`, one step per frame, and stop when it gets there.
    pub(super) fn start_anim(self: &Rc<Self>) {
        if self.ticking.replace(true) {
            return;
        }
        let weak = Rc::downgrade(self);
        let last: Cell<Option<i64>> = Cell::new(None);
        let _ = self.overlay.add_tick_callback(move |_, clock| {
            let Some(me) = weak.upgrade() else { return glib::ControlFlow::Break };
            let now = inku_ui::pacing::frame_time(clock);
            let dt = last.replace(Some(now)).map_or(0.016, |prev| ((now - prev) as f64 / 1e6).clamp(0.0, 0.1));
            let (a, t) = (me.anim.get(), me.target.get());
            let rate = if t > a { RATE_IN } else { RATE_OUT };
            let mut next = a + (t - a) * (1.0 - (-rate * dt).exp());
            if (t - next).abs() < 0.004 {
                next = t;
            }
            me.anim.set(next);
            me.apply_anim();
            if next == t {
                me.ticking.set(false);
                glib::ControlFlow::Break
            } else {
                glib::ControlFlow::Continue
            }
        });
    }

    /// Put the panel where `anim` says: drawn (and fading in) when enough of it shows, else not at all.
    pub(super) fn apply_anim(&self) {
        let a = self.anim.get();
        let show = a > MIN_SHOW;
        if self.ui.panel.is_visible() != show {
            self.ui.panel.set_visible(show);
        }
        self.ui.panel.set_opacity(a.clamp(0.0, 1.0).sqrt());
        self.overlay.queue_allocate();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approach_grows_smoothly_towards_the_edge() {
        assert_eq!(approach(APPROACH_W + 1.0), 0.0);
        assert_eq!(approach(FULL_W), 1.0);
        assert_eq!(approach(0.0), 1.0);
        // Never decreases as the pointer gets closer, and peeks without opening just before FULL_W.
        let mut last = 0.0;
        let mut d = APPROACH_W;
        while d > FULL_W {
            let a = approach(d);
            assert!(a >= last - 1e-12 && a <= PEEK_MAX + 1e-12, "{d}: {a}");
            last = a;
            d -= 0.5;
        }
        assert!(approach(FULL_W + 0.01) > 0.5 * PEEK_MAX);
        // Easy to trigger: it already shows something well before the edge.
        assert!(approach(120.0) > 0.05);
    }

    #[test]
    fn size_slider_roundtrips_and_hits_both_ends() {
        let (lo, hi) = (1.0, 2252.8);
        assert!((t_to_size(0.0, lo, hi) - lo).abs() < 1e-9);
        assert!((t_to_size(1.0, lo, hi) - hi).abs() < 1e-6);
        for px in [1.0, 2.0, 8.0, 64.0, 500.0, 2252.8] {
            let t = size_to_t(px, lo, hi);
            assert!((t_to_size(t, lo, hi) - px).abs() < 1e-6 * px, "{px}");
        }
        // Logarithmic: the middle of the slider is the geometric middle of the range.
        assert!((t_to_size(0.5, lo, hi) - (lo * hi).sqrt()).abs() < 1e-6);
        // Degenerate ranges don't blow up.
        assert_eq!(size_to_t(5.0, 3.0, 3.0), 0.0);
        assert_eq!([2.54, 9.97, 24.4].map(shown_size), [2.5, 10.0, 24.0]);
    }

    /// Whatever the window size, the dock stays inside it, keeps its distance from the top and
    /// bottom edges whenever there is room, is centred, and never grows past its maximum.
    #[test]
    fn dock_always_fits_the_window() {
        for edge in [Edge::Left, Edge::Right] {
            for w in [300.0, 800.0, 1280.0, 3840.0] {
                for h in [260.0, 400.0, 600.0, 800.0, 1080.0, 2160.0] {
                    let (x, y, dw, dh) = dock_rect(edge, w, h, 68.0, 220.0);
                    assert!(x >= 0.0 && x + dw <= w, "{edge:?} {w}x{h}: x");
                    assert!(dh <= MAX_H.max(220.0));
                    assert!(y + dh <= h + 0.5, "{edge:?} {w}x{h}: dock height escapes window");
                    if h >= 2.0 * MIN_GAP + 220.0 {
                        assert!(y >= MIN_GAP && y + dh <= h - MIN_GAP, "{edge:?} {w}x{h}: gap y={y} dh={dh}");
                        assert!((y - (h - y - dh)).abs() <= 1.0, "{edge:?} {w}x{h}: centred");
                    }
                    assert!(y >= 0.0);
                }
            }
        }
        // Right edge: its far side is MARGIN from the window edge; left edge: its near side.
        let (x, _, dw, _) = dock_rect(Edge::Right, 1000.0, 800.0, 68.0, 220.0);
        assert_eq!(x + dw, 1000.0 - MARGIN);
        assert_eq!(dock_rect(Edge::Left, 1000.0, 800.0, 68.0, 220.0).0, MARGIN);
        // While it slides in (narrower), the far side stays put.
        let (x2, _, dw2, _) = dock_rect(Edge::Right, 1000.0, 800.0, 20.0, 220.0);
        assert_eq!(x2 + dw2, 1000.0 - MARGIN);
        // If natural content is taller than the preferred safe area, borrow the edge gap
        // rather than clipping the sliders/buttons while the whole dock still fits.
        let (_, y_tall, _, h_tall) = dock_rect(Edge::Right, 1000.0, 600.0, 84.0, 560.0);
        assert_eq!(h_tall, 560.0);
        assert_eq!(y_tall, 20.0);
        let (_, _, _, capped) = dock_rect(Edge::Right, 1000.0, 900.0, 84.0, MAX_H + 40.0);
        assert_eq!(capped, MAX_H + 40.0);
        // Regression: a 633px GTK minimum must not be squeezed into the old 620px cap.
        let (_, y_minimum, _, minimum_fit) = dock_rect(Edge::Right, 1280.0, 800.0, 104.0, 633.0);
        assert_eq!(minimum_fit, 633.0);
        assert!(y_minimum >= 0.0 && y_minimum + minimum_fit <= 800.0);
    }
}
