//! The GObject side of the canvas widget: its callbacks, the snapshot that draws each frame, and
//! the one event handler all input goes through.

use super::*;

pub struct InkCanvas {
    pub(crate) state: RefCell<State>,
    pub(crate) on_change: RefCell<Option<Rc<dyn Fn()>>>,
    /// Called when the active tool or a tool's size/opacity changes (the dock listens).
    pub(crate) on_tool: RefCell<Vec<Rc<dyn Fn()>>>,
    /// Called when the camera moves, zooms, rolls or mirrors (the dock navigator listens).
    pub(crate) on_view: RefCell<Vec<Rc<dyn Fn()>>>,
    /// Called while pixels are changing, so visible layer/navigator previews can refresh.
    pub(crate) on_preview: RefCell<Vec<Rc<dyn Fn()>>>,
    /// Called (from an idle, after the frame) when the canvas, i.e. the window, changed size.
    pub(crate) on_resize: RefCell<Vec<Rc<dyn Fn()>>>,
    /// A resize notification is already scheduled.
    pub(crate) resize_pending: std::cell::Cell<bool>,
    /// Called with the pointer position (widget coordinates) on a right click.
    pub(crate) on_color: RefCell<Option<Rc<dyn Fn(f64, f64)>>>,
    /// Called with the new centre (fractions of the canvas) when the effect handle is dragged.
    pub(crate) on_effect_centre: RefCell<Option<Rc<dyn Fn(f64, f64)>>>,
    /// The one-shot picker's listeners (`InkCanvas::pick_once`): the colour taken, then the end.
    pub(crate) on_pick_once: RefCell<Option<(Rc<dyn Fn((u8, u8, u8))>, Rc<dyn Fn()>)>>,
    /// A coalesced title refresh is already scheduled (see `notify_title_soon`).
    pub(crate) title_pending: std::cell::Cell<bool>,
    /// A scripted benchmark drives the canvas: real pointer events are ignored.
    pub(crate) scripted: std::cell::Cell<bool>,
    /// This window's frames (the title bar's readout, the overlay, the benchmark).
    pub(crate) frames: inku_diag::perf::Frames,
}

impl Default for InkCanvas {
    fn default() -> Self {
        Self { state: RefCell::new(State::new()), on_change: RefCell::new(None), on_tool: RefCell::new(Vec::new()), on_view: RefCell::new(Vec::new()), on_preview: RefCell::new(Vec::new()), on_resize: RefCell::new(Vec::new()), resize_pending: std::cell::Cell::new(false), on_color: RefCell::new(None), on_effect_centre: RefCell::new(None), on_pick_once: RefCell::new(None), title_pending: std::cell::Cell::new(false), scripted: std::cell::Cell::new(false), frames: Default::default() }
    }
}

#[glib::object_subclass]
impl ObjectSubclass for InkCanvas {
    const NAME: &'static str = "InkCanvas";
    type Type = super::InkCanvas;
    type ParentType = gtk::Widget;
}

impl ObjectImpl for InkCanvas {
    fn constructed(&self) {
        self.parent_constructed();
        let obj = self.obj();
        obj.set_hexpand(true);
        obj.set_vexpand(true);
        obj.set_focusable(true);
        obj.set_overflow(gtk::Overflow::Hidden);
        obj.set_cursor_from_name(Some("none"));

        // Everything pointer-related goes through one controller so pen,
        // mouse and pan can never disagree.
        let legacy = gtk::EventControllerLegacy::new();
        let weak = obj.downgrade();
        legacy.connect_event(move |_, ev| match weak.upgrade() {
            Some(w) => w.imp().handle_event(ev),
            None => glib::Propagation::Proceed,
        });
        obj.add_controller(legacy);
        obj.accept_drops(); // pictures and image files dropped from other apps

        // The dock, the colour wheel and the other panels float over the canvas, and the
        // pointer's events go to them while it is over one: the canvas hears nothing more,
        // and the brush cursor would stay frozen under the panel. Crossing tells it: the
        // brush disappears when the pointer goes onto a panel, and comes back exactly where
        // the pointer comes back onto the canvas.
        let crossing = gtk::EventControllerMotion::new();
        let weak = obj.downgrade();
        crossing.connect_leave(move |c| {
            if let Some(w) = weak.upgrade() {
                let pen = c.current_event().and_then(|e| e.device_tool()).is_some();
                w.imp().crossed(None, pen);
            }
        });
        let weak = obj.downgrade();
        crossing.connect_enter(move |c, x, y| {
            if let Some(w) = weak.upgrade() {
                let pen = c.current_event().and_then(|e| e.device_tool()).is_some();
                w.imp().crossed(Some((x, y)), pen);
            }
        });
        obj.add_controller(crossing);

        // The marching ants and the glint animate: redraw once per frame of the display (the
        // frame clock keeps it smooth), but only while there is a selection, so nothing is
        // redrawn while idle.
        // The checkerboard on transparent canvas breathes too: redrawn on the first displayed
        // frame of each new fade level (see `CHECKER_LEVELS`; on the GPU canvas only its
        // cheap finishing pass runs again, the layers' composite is kept) while the window
        // is in front or the pointer is over the canvas.
        let checker_shown = std::cell::Cell::new(u32::MAX);
        obj.add_tick_callback(move |w, clock| {
            // (the transform's marching ants and the short messages animate too)
            let now = glib::monotonic_time();
            let (animate, pumped, resized, inside, backdrop, announce, theme) = {
                let mut st = w.imp().state.borrow_mut();
                // (A stroke's end written elsewhere, taken in once it is there.)
                let pumped = st.pump_stroke() | st.pump_finishing();
                let announce = std::mem::take(&mut st.announce);
                let resized = st.pump_resize();
                // Wheel zoom / roll gliding to its destination (see `View::step`).
                let reach = (w.width() as f64).hypot(w.height() as f64);
                let gliding = st.view.step(clock.frame_time(), reach);
                st.expire_notice();
                st.expire_pulses(now);
                st.backdrop.rest(clock.frame_time());
                // (the eyedropper's overlay fades in over its first moments)
                let fading = st.picking && (st.picking_since == 0 || (now - st.picking_since) as f32 / 1_000_000.0 < PICKER_FADE_IN + 0.05);
                let animate = st.doc.selection().is_active() || st.transform.is_some() || st.notice.is_some() || !st.pulses.is_empty() || !st.edges.is_empty() || fading || st.hint.live || st.value_view.moving() || st.frame_view.moving() || matches!(st.mode, Mode::Resize | Mode::Frame);
                (animate || gliding, pumped, resized, st.inside, st.backdrop.running(), announce, (st.backdrop.theme(), st.mode != Mode::Idle))
            };
            crate::theme::follow(clock.frame_time(), theme.0, theme.1);
            if announce {
                w.notify_changed(); // (the title's unsaved mark, the layer previews)
            }
            if resized {
                w.notify_tool_changed(); // the dock's size slider follows
            }
            let level = checker_level(clock.frame_time());
            if animate || pumped {
                checker_shown.set(level);
                w.queue_draw();
            } else {
                let window = w.root().and_then(|r| r.dynamic_cast::<gtk::Window>().ok());
                let active = window.as_ref().is_none_or(|win| win.is_active());
                // (Asked to go on without the focus: not where nobody sees it, minimised or hidden.)
                let going_on = backdrop && (crate::settings::animate_unfocused() || crate::backdrop::tune::watched()) && window.is_some_and(|win| !win.is_suspended());
                // (The living background animates at the display's rate; the checker when its
                // level changes.)
                if (active || inside || going_on) && (backdrop || level != checker_shown.get()) {
                    checker_shown.set(level);
                    w.queue_draw();
                }
            }
            glib::ControlFlow::Continue
        });

        // Scroll wheel / touchpad: zoom around the pointer.
        // (Both axes: with Shift held some systems turn the wheel into a horizontal scroll.)
        let scroll = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::BOTH_AXES);
        let weak = obj.downgrade();
        scroll.connect_scroll(move |c, dx, dy| {
            let state = c.current_event_state();
            let (ctrl, shift) = (state.contains(gdk::ModifierType::CONTROL_MASK), state.contains(gdk::ModifierType::SHIFT_MASK));
            let dy = if dy != 0.0 { dy } else if shift { dx } else { 0.0 };
            if dy == 0.0 {
                return glib::Propagation::Proceed; // sideways scrolling does nothing here
            }
            if let Some(w) = weak.upgrade() {
                if ctrl && shift {
                    // Ctrl + Shift + wheel: roll the canvas around the pointer (see `roll`)
                    let at = c.current_event().and_then(|e| e.position()).map(|(sx, sy)| w.imp().to_widget(sx, sy));
                    w.roll(dy, at);
                } else if ctrl {
                    w.resize_brush(dy); // Ctrl + wheel: brush size
                } else {
                    // Zoom around where the wheel event happened, not where some earlier
                    // motion event (possibly from another device) last left the pointer.
                    let at = c.current_event().and_then(|e| e.position()).map(|(sx, sy)| w.imp().to_widget(sx, sy));
                    w.zoom(dy, at);
                }
            }
            glib::Propagation::Stop
        });
        obj.add_controller(scroll);
    }
}

impl WidgetImpl for InkCanvas {
    fn snapshot(&self, snapshot: &gtk::Snapshot) {
        let _timer = self.frames.draw_timer(); // for the title bar's "draw" time
        let obj = self.obj();
        let (w, h) = (obj.width(), obj.height());
        if w <= 0 || h <= 0 {
            return;
        }
        // Device pixels per logical pixel of the screen this window is on right now (it
        // changes when the window is dragged to another monitor): tile edges snap to these.
        let dpi = obj.native().and_then(|n| n.surface()).map_or(1.0, |s| s.scale()).max(1.0);
        let mut st = self.state.borrow_mut();
        let size_changed = st.last_size != (w, h);
        st.view.dpi = dpi;
        st.sync_size(w, h);
        let cursor = st.cursor_spec();
        if !st.picking {
            st.picking_since = 0;
        }
        st.step_hint((w, h));
        st.frame_us = obj.frame_clock().map_or_else(glib::monotonic_time, |c| c.frame_time());
        // A panic must not leave this callback (GTK calls it from C: the process would abort, the
        // drawing with it). The GPU is where the scene can fail (wgpu panics on a lost device):
        // it is given up, and the canvas goes on drawn by GSK, with a recovery copy saved.
        let scene = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| st.draw_scene_valued(snapshot, (0.0, 0.0, w as f32, h as f32))));
        if scene.is_err() {
            inku_gpu::declare_lost("a panic while drawing the canvas (see the PANIC line)");
        }
        st.draw_pulses(snapshot);
        st.draw_offscreen_hint(snapshot, (w, h));
        st.draw_effect_centre(snapshot);
        if st.frame_view.held || st.frame_view.moving() || st.frame.is_some() {
            let label = obj.create_pango_layout(None);
            st.draw_frame(snapshot, &label, (w, h));
        }
        if st.transform.is_some() {
            let hud = obj.create_pango_layout(None);
            st.draw_transform(snapshot, &hud, (w, h));
        } else if st.picking {
            // Fades in (ease in-out) instead of popping up.
            let now = glib::monotonic_time();
            if st.picking_since == 0 {
                st.picking_since = now;
            }
            let t = ((now - st.picking_since) as f32 / 1_000_000.0 / PICKER_FADE_IN).clamp(0.0, 1.0);
            let label = obj.create_pango_layout(None);
            snapshot.push_opacity((t * t * (3.0 - 2.0 * t)) as f64);
            st.draw_picker_overlay(snapshot, &label, (w, h));
            snapshot.pop();
        } else if st.selecting {
            let label = obj.create_pango_layout(Some("Lasso"));
            st.draw_lasso_overlay(snapshot, &label, (w, h));
        } else if let Some(c) = cursor {
            st.draw_cursor(snapshot, c);
            if st.mode == Mode::Resize {
                let label = obj.create_pango_layout(None);
                st.draw_resize_guide(snapshot, &label, (w, h)); // (it names the tool itself)
            } else {
                let cursor_tool = st.cursor_tool();
                if cursor_tool != Tool::Pen {
                    let label = obj.create_pango_layout(None);
                    st.draw_tool_tag(snapshot, &label, (w, h), c, cursor_tool.label());
                }
            }
        }
        if st.notice.is_some() {
            let label = obj.create_pango_layout(None);
            st.draw_notice(snapshot, &label, (w, h));
        }
        // A tile in view is still being built for this zoom level (another level stands in
        // for it): draw again as soon as it lands so the swap is not left waiting for input.
        let tiles_pending = st.tile_cache.pending_required();
        drop(st);
        if tiles_pending {
            obj.queue_draw();
        }
        if size_changed {
            // The title (zoom %) and panels sized or placed for the old window follow it.
            // Not from here: a widget changed during a snapshot ("snapshot ... without a
            // current allocation") only takes effect a frame later, with a GTK warning.
            if !self.resize_pending.replace(true) {
                let weak = obj.downgrade();
                glib::idle_add_local_once(move || {
                    let Some(obj) = weak.upgrade() else { return };
                    obj.imp().resize_pending.set(false);
                    obj.notify_view_changed();
                    let listeners = obj.imp().on_resize.borrow().clone();
                    for f in listeners {
                        f();
                    }
                });
            }
        }
    }
}

impl InkCanvas {
    /// Surface coordinates (what GdkEvent reports) -> this widget's coordinates.
    #[allow(deprecated)] // translate_coordinates: deprecated in 4.12, still correct
    fn to_widget(&self, sx: f64, sy: f64) -> (f64, f64) {
        let obj = self.obj();
        let Some(native) = obj.native() else { return (sx, sy) };
        let (nx, ny) = native.surface_transform();
        let nw: &gtk::Widget = native.upcast_ref();
        nw.translate_coordinates(&*obj, sx - nx, sy - ny).unwrap_or((sx, sy))
    }

    /// The pointer went off the canvas onto a panel over it (`None`), or came back at `at`.
    /// Only while no gesture runs: a stroke keeps its cursor wherever the pointer goes.
    fn crossed(&self, at: Option<(f64, f64)>, pen: bool) {
        if self.scripted.get() {
            return;
        }
        {
            let mut st = self.state.borrow_mut();
            if st.mode != Mode::Idle {
                return;
            }
            // A mouse beside the pen (see `handle_event`) must not move the pen's cursor.
            if !pen && st.pen_seen != 0 && glib::monotonic_time() - st.pen_seen < PEN_PRIORITY_US {
                return;
            }
            match at {
                None => st.inside = false,
                Some(p) => {
                    st.pointer = p;
                    st.inside = true;
                }
            }
        }
        self.obj().queue_draw();
    }

    fn handle_event(&self, ev: &gdk::Event) -> glib::Propagation {
        use gdk::EventType as E;
        let ty = ev.event_type();
        if !matches!(
            ty,
            E::ButtonPress | E::ButtonRelease | E::MotionNotify | E::EnterNotify | E::LeaveNotify | E::ProximityIn | E::ProximityOut
        ) || self.scripted.get()
        {
            return glib::Propagation::Proceed;
        }

        // Which end of which device is this?
        let tool = ev.device_tool();
        let pen = tool.is_some();
        let eraser = tool.as_ref().is_some_and(|t| t.tool_type() == gdk::DeviceToolType::Eraser);
        let source = Source { pen, serial: tool.as_ref().map_or(0, |t| t.serial()), eraser };

        // Surface -> widget offset, computed once per event and applied to the history too.
        let pos = ev.position().map(|(sx, sy)| {
            let (wx, wy) = self.to_widget(sx, sy);
            (sx, sy, wx, wy)
        });
        let pressure_now = || if pen { Some(ev.axis(gdk::AxisUse::Pressure).unwrap_or(0.5)) } else { None };
        let axes_now = || Axes {
            tilt: match (ev.axis(gdk::AxisUse::Xtilt), ev.axis(gdk::AxisUse::Ytilt)) {
                (Some(tx), Some(ty)) if pen && tx.is_finite() && ty.is_finite() => Some((tx, ty)),
                _ => None,
            },
            twist: ev.axis(gdk::AxisUse::Rotation).filter(|r| pen && r.is_finite()),
            time: Some(ev.time() as f64),
        };

        let mut committed = false;
        let mut cursor_changed = false;
        let mut view_changed = false;
        let mut title_changed = false;
        let mut tool_changed;
        let mut color_request = None;
        let mut right_hold_generation = None;
        let mut finish_right_pick = false;
        let resized;
        let centre_moved;
        let picked_once;
        {
            let mut st = self.state.borrow_mut();
            // (Pointer events leave a stroke's end being written alone, but for the eyedropper,
            // which reads the document; a press settles it in `press`.)
            if st.picking || st.right_picking {
                st.settle();
            }
            let now = glib::monotonic_time();
            if st.mode == Mode::Idle {
                st.owner = None;
            }
            // A gesture belongs to the device that started it. Events from anything else (a
            // touchpad touched by the palm, a mouse beside the tablet, the plain pointer events
            // some tablet drivers send alongside the pen's) would make the stroke jump to
            // that other pointer's position and back: a straight line across the canvas.
            if st.owner.is_some_and(|o| o != source) {
                let owner_alive = now - st.owner_seen < PEN_PRIORITY_US;
                if ty != E::ButtonPress || owner_alive {
                    return glib::Propagation::Proceed;
                }
                // The owner has gone quiet and someone else presses: its release was lost.
                // End its gesture so the new press works (the canvas would stay stuck).
                let b = st.button;
                if st.release(b) {
                    committed = true;
                }
                st.owner = None;
            }
            if st.owner.is_some() {
                st.owner_seen = now;
            }
            if pen {
                st.pen_seen = now;
            } else if matches!(ty, E::MotionNotify | E::EnterNotify | E::LeaveNotify)
                && st.mode == Mode::Idle
                && st.pen_seen != 0
                && now - st.pen_seen < PEN_PRIORITY_US
            {
                // A mouse (or touchpad) sharing the window with the pen, say the hand that holds
                // Ctrl and turns the wheel: its position, enter and leave must not move the
                // brush cursor away from the pen, nor switch the eraser end off.
                return glib::Propagation::Proceed;
            }
            st.hover_eraser = eraser;
            st.shift = ev.modifier_state().contains(gdk::ModifierType::SHIFT_MASK);
            st.alt = ev.modifier_state().contains(gdk::ModifierType::ALT_MASK);
            st.ctrl = ev.modifier_state().contains(gdk::ModifierType::CONTROL_MASK);
            cursor_changed |= st.view_drag_keys_changed(); // (Ctrl or Shift changed mid-drag: zoom, roll or move)
            let resize_keys = ev.modifier_state().contains(gdk::ModifierType::CONTROL_MASK | gdk::ModifierType::ALT_MASK);
            let was_resizing = st.mode == Mode::Resize;
            let before = (st.color, st.picking, st.tool, st.selecting, st.doc.layer_count(), st.hover_eraser);

            // Ctrl or Alt let go while the button is still down (or the release never reached
            // us): the resize is over. Further movement then does nothing until the next press.
            if st.mode == Mode::Resize && !resize_keys && matches!(ty, E::MotionNotify | E::EnterNotify | E::ButtonPress) {
                let b = st.button;
                st.release(b);
                cursor_changed = true;
            }
            // Pen/button released while outside the window (or lost): end the gesture now,
            // before this event can draw anything, so hovering back in leaves no mark.
            if matches!(ty, E::MotionNotify | E::EnterNotify | E::ButtonPress) && st.mode != Mode::Idle {
                let mask = if st.button == 2 { gdk::ModifierType::BUTTON2_MASK } else { gdk::ModifierType::BUTTON1_MASK };
                let held = ev.modifier_state().contains(mask);
                if st.drop_stale_gesture(pressure_now(), held) {
                    committed = true;
                }
                if st.mode == Mode::Idle {
                    cursor_changed = true;
                }
            }
            // Pen left the tablet's range: it is certainly not drawing any more.
            if ty == E::ProximityOut && st.mode != Mode::Idle {
                let b = st.button;
                if st.release(b) {
                    committed = true;
                }
                cursor_changed = true;
            }

            match ty {
                E::EnterNotify => {
                    // Come back at the pointer's real position, not where it was last seen
                    // (the cursor would flash at the old spot until the first motion).
                    st.inside = true;
                    cursor_changed = true; // re-apply the hidden/custom system cursor on re-entry
                    if let Some((_, _, wx, wy)) = pos {
                        st.pointer = (wx, wy);
                    }
                }
                E::LeaveNotify | E::ProximityOut => {
                    // A draw/pan may keep running until the matching release is observed, but
                    // the brush preview belongs only under the pointer. Leaving for a popup
                    // must not strand a second, painted cursor on the canvas under the real one.
                    st.inside = false;
                    cursor_changed = true;
                    // A right-hold is a canvas gesture. Leaving the canvas cancels it so a
                    // delayed timer cannot arm the picker after the button is released over
                    // the dock or another widget. A picker armed from the wheel is unaffected.
                    if st.right_down {
                        st.right_down = false;
                        st.right_generation = st.right_generation.wrapping_add(1);
                        if st.right_picking {
                            st.right_picking = false;
                            st.picking = false;
                            cursor_changed = true;
                        }
                    }
                    if ty == E::ProximityOut {
                        st.hover_eraser = false;
                    }
                }
                E::ProximityIn => {
                    cursor_changed = true;
                    if let Some((_, _, wx, wy)) = pos {
                        st.pointer = (wx, wy);
                        st.inside = true;
                    } else {
                        // The event has no position: hide the cursor until the first motion
                        // says where the pen really is, instead of showing it at the spot
                        // the pen was last seen.
                        st.inside = false;
                    }
                }
                E::MotionNotify => {
                    if let Some((sx, sy, wx, wy)) = pos {
                        // Motion over the canvas means the pointer is in it, even if the
                        // Enter that should have said so never came (focus changes can eat it).
                        let was_inside = st.inside;
                        st.inside = true;
                        if !was_inside {
                            cursor_changed = true; // restore the hidden cursor after a missed Enter
                        }
                        let (dx, dy) = (wx - sx, wy - sy);
                        let mut samples: Vec<Sample> = Vec::new();
                        let gesture = matches!(st.mode, Mode::Draw | Mode::Lasso);
                        if gesture {
                            // GDK's axis array is indexed by `AxisUse`: [1] = x, [2] = y,
                            // [5] = pressure, [6]/[7] = x/y tilt, [10] = rotation (surface coords). Only the axes named in `flags`
                            // hold anything: the rest are 0, and reading them as a position
                            // would put a sample in the canvas's corner (a jump there and back).
                            let xy = gdk::AxisFlags::X | gdk::AxisFlags::Y;
                            for tc in ev.history() {
                                let flags = tc.flags();
                                if !flags.contains(xy) || tc.time() < st.last_sample_ms {
                                    continue;
                                }
                                let a = tc.axes();
                                if !(a[1].is_finite() && a[2].is_finite()) {
                                    continue;
                                }
                                let p = pen.then(|| {
                                    if flags.contains(gdk::AxisFlags::PRESSURE) && a[5].is_finite() {
                                        a[5].clamp(0.0, 1.0)
                                    } else {
                                        pressure_now().unwrap_or(0.5)
                                    }
                                });
                                let tilt = (pen && flags.contains(gdk::AxisFlags::XTILT | gdk::AxisFlags::YTILT) && a[6].is_finite() && a[7].is_finite())
                                    .then(|| (a[6], a[7]))
                                    .or_else(|| axes_now().tilt);
                                let twist = (pen && flags.contains(gdk::AxisFlags::ROTATION) && a[10].is_finite())
                                    .then(|| a[10])
                                    .or_else(|| axes_now().twist);
                                st.last_sample_ms = tc.time();
                                samples.push((a[1] + dx, a[2] + dy, p, Axes { tilt, twist, time: Some(tc.time() as f64) }));
                            }
                        }
                        if gesture {
                            st.last_sample_ms = st.last_sample_ms.max(ev.time());
                        }
                        samples.push((wx, wy, pressure_now(), axes_now()));
                        let was_panning = st.mode == Mode::Pan;
                        let applying = std::time::Instant::now();
                        st.motion(&samples);
                        // Stroke latency as the overlay shows it: the whole pen batch,
                        // GPU wait included.
                        inku_diag::perf::input_event(applying.elapsed().as_micros() as u64);
                        view_changed |= was_panning;
                        title_changed = was_panning && st.view_drag != ViewDrag::Move; // (zoom and roll are in the title)
                    }
                }
                E::ButtonPress => {
                    if let (Some((_, _, wx, wy)), Some(b)) = (pos, ev.downcast_ref::<gdk::ButtonEvent>()) {
                        // The button that runs the gesture going down again means its release was
                        // lost (the window lost the focus, say): end the old gesture first, or
                        // `press` would ignore this click and the canvas would stay stuck.
                        if st.mode != Mode::Idle && b.button() == st.button {
                            let held_button = st.button;
                            if st.release(held_button) {
                                committed = true;
                            }
                        }
                        if b.button() == 1 && resize_keys && st.can_start_resize() {
                            st.begin_resize(wx, wy, eraser, pen); // Ctrl+Alt+press: lock the brush, drag to resize
                            if !pen {
                                // The mouse pointer stays put too, so it is still here after.
                                st.pointer_lock = crate::pointer_lock::PointerLock::lock(&*self.obj(), wx, wy);
                            }
                        } else {
                            st.press(b.button(), wx, wy, pressure_now(), axes_now(), eraser);
                        }
                        if st.mode != Mode::Idle && st.owner.is_none() {
                            st.owner = Some(source);
                            st.owner_seen = now;
                            st.last_sample_ms = ev.time();
                        }
                        cursor_changed = true;
                        // A short right-click opens the colour wheel on release. Holding it
                        // for the safety delay arms the temporary eyedropper instead. (Not when
                        // it just cancelled a one-shot pick.)
                        if b.button() == 3 && st.mode == Mode::Idle && st.transform.is_none() && st.picked_once.is_none() {
                            st.right_down = true;
                            st.right_generation = st.right_generation.wrapping_add(1);
                            right_hold_generation = Some(st.right_generation);
                        }
                    }
                }
                E::ButtonRelease => {
                    if let Some(b) = ev.downcast_ref::<gdk::ButtonEvent>() {
                        if let Some((_, _, wx, wy)) = pos {
                            st.pointer = (wx, wy); // the cursor stays where the pen was lifted
                            st.inside = true; // (a release over the canvas: it is in)
                        }
                        if b.button() == 3 && st.right_down {
                            st.right_down = false;
                            st.right_generation = st.right_generation.wrapping_add(1);
                            if st.picking {
                                finish_right_pick = true;
                            } else if st.inside && st.mode == Mode::Idle && st.transform.is_none() {
                                color_request = Some(st.pointer);
                            }
                        }
                        committed = st.release(b.button());
                        cursor_changed = true;
                    }
                }
                _ => {}
            }
            // Over a handle the cursor shows its arrows; over the picture, a hand.
            if st.mode == Mode::Idle
                && matches!(ty, E::MotionNotify | E::EnterNotify | E::ProximityIn)
                && st.update_hover()
            {
                cursor_changed = true;
            }
            tool_changed = before != (st.color, st.picking, st.tool, st.selecting, st.doc.layer_count(), st.hover_eraser);
            if std::mem::take(&mut st.canvas_resized) {
                tool_changed = true; // (the largest brush follows the canvas size)
                view_changed = true; // (the zoom, as a share of "fit", too)
            }
            resized = was_resizing || st.mode == Mode::Resize; // the size may have changed
            centre_moved = st.centre_moved.take();
            picked_once = st.picked_once.take();
        }
        let obj = self.obj();
        if let Some((u, v)) = centre_moved {
            let f = self.on_effect_centre.borrow().clone();
            if let Some(f) = f {
                f(u, v);
            }
        }
        if let Some(picked) = picked_once {
            obj.end_pick_once(picked);
        }
        if let Some(generation) = right_hold_generation {
            let weak = obj.downgrade();
            glib::timeout_add_local_once(std::time::Duration::from_millis(RIGHT_HOLD_MS), move || {
                if let Some(canvas) = weak.upgrade() {
                    canvas.arm_right_picker(generation);
                }
            });
        }
        if finish_right_pick {
            obj.pick_on_release();
        }
        if cursor_changed {
            obj.refresh_cursor();
        }
        obj.queue_draw();
        if committed {
            obj.notify_changed();
        }
        if view_changed {
            obj.notify_view_changed();
        }
        if title_changed {
            obj.notify_title_soon();
        }
        if tool_changed {
            obj.notify_changed(); // the title shows the tool
            obj.notify_tool_changed();
        } else if resized {
            obj.notify_tool_changed(); // the dock's size slider follows
        }
        let action = self.state.borrow_mut().xform_action.take();
        match action {
            Some(Hit::Apply) => {
                obj.commit_transform();
            }
            Some(Hit::Cancel) => {
                obj.cancel_transform();
            }
            _ => {}
        }
        if let Some((x, y)) = color_request {
            obj.request_color(x, y);
        }
        glib::Propagation::Proceed
    }
}
