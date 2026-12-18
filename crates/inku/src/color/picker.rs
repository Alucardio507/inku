//! The picker panel: the wheel, the L/C/H and opacity sliders with their numbers, the
//! recent colours and the colour field, kept in step with each other.

use super::*;

/// A round marker: filled with `fill`, with a white ring and a dark outline so it shows on anything.
/// A change of colour counts as finished this long after its last step (typing).
pub(super) const CHANGE_SETTLE_MS: u64 = 450;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Grab {
    Ring,
    /// The lightness/chroma square.
    Inner,
}

/// The three OKLCH axes, each with a slider of its own.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Axis {
    L,
    C,
    H,
    /// Opacity (alpha) of the pen. Not an OKLCH axis, but it has a slider of the same kind.
    A,
}

/// Height of a slider, and the room kept at its ends for the knob.
pub(super) const TRACK_H: i32 = 32;

pub(super) const TRACK_PAD: f64 = 13.0;

/// How much slower than the pointer a Shift-drag moves (fine control).
pub(super) const FINE: f64 = 0.1;

/// One OKLCH slider row: a letter, a track painted with the colours along that axis, and a number.
pub(super) struct Track {
    pub(super) axis: Axis,
    pub(super) area: gtk::DrawingArea,
    pub(super) entry: gtk::Entry,
    pub(super) row: gtk::Box,
}

impl Track {
    pub(super) fn new(axis: Axis) -> Track {
        let (name, tip, entry_tip) = match axis {
            Axis::L => (
                "L",
                "Lightness. Drag; hold Shift for fine control.",
                "Lightness in % (0 black - 100 white). Math works (*0.5). Enter applies.",
            ),
            Axis::C => (
                "C",
                "Chroma (colourfulness). The tick marks the most sRGB can show at this lightness and hue.\nDrag; hold Shift for fine control.",
                "Chroma, 0 - 0.33 (a % means a share of 0.4, as in CSS). Math works. Enter applies.",
            ),
            Axis::H => (
                "H",
                "Hue. Drag; hold Shift for fine control.",
                "Hue in degrees, 0 - 360. Math works (+30). Enter applies.",
            ),
            Axis::A => (
                "A",
                "Opacity of the pen (and of fills). Drag; hold Shift for fine control.",
                "Opacity in % (1 - 100). Math works (-10). Enter applies.",
            ),
        };
        let label = gtk::Label::new(Some(name));
        label.add_css_class("ink-axis");
        label.set_width_chars(1);
        let area = gtk::DrawingArea::new();
        area.set_content_height(TRACK_H);
        area.set_hexpand(true);
        area.set_valign(gtk::Align::Center);
        area.set_tooltip_text(Some(tip));
        let entry = gtk::Entry::new();
        entry.add_css_class("ink-num");
        entry.set_width_chars(6);
        entry.set_max_width_chars(6);
        gtk::prelude::EditableExt::set_alignment(&entry, 0.5);
        entry.set_tooltip_text(Some(entry_tip));
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        row.append(&label);
        row.append(&area);
        row.append(&entry);
        Track { axis, area, entry, row }
    }
}

pub struct Picker {
    pub(super) root: gtk::Box,
    pub(super) area: gtk::DrawingArea,
    pub(super) entry: gtk::Entry,
    /// The recent colours, newest first, as a row of swatches under the sliders.
    pub(super) recent_row: gtk::Box,
    pub(super) recent_btns: Vec<(gtk::Button, gtk::DrawingArea)>,
    pub(super) recent: RefCell<Vec<Rgb>>,
    /// The canvas colour when the current change began (a drag, typing), so that
    /// only where a gesture ends joins the recent colours, not every colour along the way.
    pub(super) base: Cell<Option<Rgb>>,
    /// A drag on the wheel or a slider is in progress: the change has not ended yet.
    pub(super) held: Cell<bool>,
    /// Counts changes, so a pending "the change is over" timer can tell it is stale.
    pub(super) change_gen: Cell<u64>,
    /// L, C, H and, last, the opacity slider.
    pub(super) tracks: [Track; 4],
    /// The pen's opacity 0..=1, as the wheel has it (the canvas owns the real one, as with the colour).
    pub(super) alpha: Cell<f64>,
    pub(super) canvas: InkCanvas,
    pub(super) geo: Cell<Geo>,
    /// The room the panel may use (the window), as told when it opens.
    pub(super) avail: Cell<(f64, f64)>,
    /// What is being dragged (decided where the drag started).
    pub(super) grab: Cell<Grab>,
    /// The drag's "effective" point and the last raw one: with Shift held the first moves
    /// slower than the second, which is how the wheel gets fine control.
    pub(super) drag_eff: Cell<P>,
    pub(super) drag_last: Cell<P>,
    /// A slider's Shift-drag: the value and pointer x it is relative to.
    pub(super) fine_base: Cell<Option<(f64, f64)>>,
    /// The wheel's colour (lightness, chroma, hue in turns), kept (not derived from the canvas's
    /// 8-bit colour each time) so a marker never creeps while you drag it.
    /// `ok_c` is the chroma *asked for*: what shows is `eff_c`, the part of it that fits in sRGB
    /// at that lightness and hue, so going to white and back again does not lose the chroma.
    pub(super) ok_l: Cell<f64>,
    pub(super) ok_c: Cell<f64>,
    pub(super) ok_h: Cell<f64>,
    /// The colour field has the keyboard: leave its text alone.
    pub(super) editing: Cell<bool>,
    /// A field's text is being set by us, not typed.
    pub(super) syncing: Cell<bool>,
    /// A colour change is waiting for the next frame (see `commit`).
    pub(super) pending: Cell<bool>,
    /// Prevent a colour set by this wheel from being mistaken for an external colour change.
    pub(super) committing: Cell<bool>,
    /// What the wheel edits: None = the pen (the canvas's colour and opacity).
    pub(super) target: RefCell<Option<Target>>,
    /// Beside the colour field: arms the eyedropper, lit while it waits for the click.
    pub(super) dropper: gtk::Button,
}

impl Picker {
    pub fn new(canvas: &InkCanvas) -> Rc<Picker> {
        let geo = Geo::new(WHEEL_DEFAULT, WHEEL_DEFAULT * RING_FRAC);
        let area = gtk::DrawingArea::new();
        area.set_content_width(WHEEL_DEFAULT as i32);
        area.set_content_height(WHEEL_DEFAULT as i32);
        area.set_halign(gtk::Align::Center);
        area.set_hexpand(false);

        // Recent colours: fixed slots (so the panel keeps its width), the unused ones hidden.
        let recent_row = gtk::Box::new(gtk::Orientation::Horizontal, 4);
        recent_row.add_css_class("ink-recent");
        recent_row.set_homogeneous(true);
        let recent_btns: Vec<(gtk::Button, gtk::DrawingArea)> = (0..crate::settings::RECENT_COLOURS)
            .map(|_| {
                let area = gtk::DrawingArea::new();
                area.set_content_width(18);
                area.set_content_height(18);
                let b = gtk::Button::new();
                b.set_child(Some(&area));
                b.add_css_class("ink-swatch");
                b.set_focusable(false);
                recent_row.append(&b);
                (b, area)
            })
            .collect();
        // Monospace and a fixed width: a text that sets the width made the whole panel (wheel
        // included) change size on every colour change.
        let entry = gtk::Entry::new();
        entry.add_css_class("ink-hex");
        entry.set_hexpand(true);
        entry.set_width_chars(10);
        entry.set_max_width_chars(10);
        entry.set_placeholder_text(Some("#RRGGBB or oklch(0.7 0.15 150)"));
        entry.set_tooltip_text(Some("Type or paste a colour: #RRGGBB, or oklch(L C H) with H in degrees. Enter applies."));

        let tracks = [Track::new(Axis::L), Track::new(Axis::C), Track::new(Axis::H), Track::new(Axis::A)];
        let controls = gtk::Box::new(gtk::Orientation::Vertical, 4);
        for t in &tracks[..3] {
            controls.append(&t.row);
        }

        let root = gtk::Box::new(gtk::Orientation::Vertical, 10);
        root.set_size_request(WHEEL_DEFAULT as i32 + 2 * PAD, -1); // as wide as the wheel, always
        root.set_margin_top(PAD);
        root.set_margin_bottom(PAD);
        root.set_margin_start(PAD);
        root.set_margin_end(PAD);
        root.append(&area);
        root.append(&controls);
        root.append(&tracks[3].row); // opacity: part of the colour
        root.append(&recent_row);
        let dropper_icon = gtk::DrawingArea::new();
        dropper_icon.set_content_width(18);
        dropper_icon.set_content_height(18);
        dropper_icon.set_draw_func(|area, cr, w, h| dropper_glyph(cr, w as f64, h as f64, area.color()));
        let dropper = gtk::Button::new();
        dropper.set_child(Some(&dropper_icon));
        dropper.add_css_class("ink-dropper");
        dropper.set_focusable(false);
        dropper.set_tooltip_text(Some("Pick the colour from the picture: click it on the canvas (right click gives up)"));
        let entry_row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        entry_row.append(&entry);
        entry_row.append(&dropper);
        root.append(&entry_row);

        let rgb = canvas.tool_panel().color;
        let (ok_l, ok_c, ok_h) = rgb_to_oklch(rgb);
        let me = Rc::new(Picker {
            root,
            area,
            entry,
            recent_row,
            recent_btns,
            recent: RefCell::new(crate::settings::recent_colours()),
            base: Cell::new(None),
            held: Cell::new(false),
            change_gen: Cell::new(0),
            tracks,
            alpha: Cell::new(canvas.pen_opacity()),
            canvas: canvas.clone(),
            geo: Cell::new(geo),
            avail: Cell::new((0.0, 0.0)),
            grab: Cell::new(Grab::Ring),
            drag_eff: Cell::new((0.0, 0.0)),
            drag_last: Cell::new((0.0, 0.0)),
            fine_base: Cell::new(None),
            ok_l: Cell::new(ok_l),
            ok_c: Cell::new(ok_c),
            ok_h: Cell::new(ok_h),
            editing: Cell::new(false),
            syncing: Cell::new(false),
            pending: Cell::new(false),
            committing: Cell::new(false),
            target: RefCell::new(None),
            dropper,
        });
        {
            let weak = Rc::downgrade(&me);
            me.dropper.connect_clicked(move |_| {
                if let Some(me) = weak.upgrade() {
                    me.toggle_canvas_pick();
                }
            });
        }
        me.connect_drawing();
        me.connect_drag();
        me.connect_scroll();
        me.connect_entry();
        me.connect_tracks();
        for (i, (button, area)) in me.recent_btns.iter().enumerate() {
            let weak = Rc::downgrade(&me);
            area.set_draw_func(move |_, cr, w, h| {
                if let Some(me) = weak.upgrade()
                    && let Some(&c) = me.recent.borrow().get(i) {
                        swatch(cr, w as f64, h as f64, w.min(h) as f64 * 0.5, c);
                    }
            });
            let weak = Rc::downgrade(&me);
            button.connect_clicked(move |_| {
                if let Some(me) = weak.upgrade() {
                    let c = me.recent.borrow().get(i).copied();
                    if let Some(c) = c {
                        me.jump_to(c);
                    }
                }
            });
        }
        me.refresh_swatches();
        me.sync();
        me
    }

    pub fn widget(&self) -> &gtk::Box {
        &self.root
    }

    // ---- size ----

    /// Tell the picker how much room the window gives it; the wheel takes a good share of it.
    pub fn set_available(&self, width: f64, height: f64) {
        self.avail.set((width, height));
        self.fit();
    }

    /// Size the wheel to the room there is: big when the window is big (more room to aim, and
    /// no empty window around a small wheel), never so big that the panel with its sliders and
    /// fields does not fit.
    pub(super) fn fit(&self) {
        let (ow, oh) = self.avail.get();
        if ow < 1.0 || oh < 1.0 {
            return;
        }
        let room = oh - BELOW - 2.0 * EDGE as f64;
        // WHEEL_MIN only while it fits: in a very small window the wheel shrinks further rather
        // than pushing the panel past the window's edge.
        let size = room
            .min(oh * WHEEL_FRAC)
            .min(ow * 0.6)
            .min(WHEEL_MAX)
            .max(WHEEL_MIN.min(room))
            .max(120.0)
            .round();
        self.set_size(size);
    }

    pub(super) fn set_size(&self, size: f64) {
        if (self.geo.get().size - size).abs() < 0.5 {
            return;
        }
        self.geo.set(Geo::new(size, size * RING_FRAC));
        self.area.set_content_width(size as i32);
        self.area.set_content_height(size as i32);
        self.root.set_size_request(size as i32 + 2 * PAD, -1);
        self.area.queue_draw();
    }

    // ---- colour state ----

    /// The colour being edited: the pen's, or the target's.
    pub(super) fn colour(&self) -> Rgb {
        let target = self.target.borrow().clone();
        match target {
            Some(t) => (t.get)(),
            None => self.canvas.tool_panel().color,
        }
    }

    /// Set the colour being edited (the pen keeps its opacity).
    pub(super) fn put_colour(&self, c: Rgb) {
        let target = self.target.borrow().clone();
        match target {
            Some(t) => (t.set)(c),
            None => self.canvas.set_color(c),
        }
    }

    /// Edit another colour than the pen's (None: the pen's again). A target has no opacity, so
    /// that slider goes; its colour is taken as it is (it does not join the recent colours).
    pub(super) fn set_target(&self, target: Option<Target>) {
        if self.target.borrow().as_ref().map(|t| t.id) == target.as_ref().map(|t| t.id) {
            return;
        }
        self.end_change();
        self.canvas.cancel_pick_once(); // (the eyedropper was picking for the old target)
        self.tracks[3].row.set_visible(target.is_none());
        *self.target.borrow_mut() = target;
        let rgb = self.colour();
        let (l, c, h) = rgb_to_oklch(rgb);
        if c > 1e-4 {
            self.ok_h.set(h);
        }
        self.ok_l.set(l);
        self.ok_c.set(c);
        self.base.set(None);
    }

    /// The eyedropper: arm the canvas to take the colour being edited (the pen's, or the
    /// target's) from the picture with the next click; again, give up. The wheel steps aside
    /// meanwhile so the whole picture can be reached, and comes back with the colour taken. A
    /// target's owner may show the picture as it was meanwhile (an effect hides its preview).
    pub(super) fn toggle_canvas_pick(self: &Rc<Self>) {
        if self.canvas.picking_once() {
            self.canvas.cancel_pick_once();
            return;
        }
        let target = self.target.borrow().clone();
        let id = target.as_ref().map(|t| t.id);
        let hooks = target.as_ref().and_then(|t| t.pick.clone());
        if let Some(h) = &hooks {
            (h.start)();
        }
        self.dropper.add_css_class("armed");
        if let Some(wheel) = shared() {
            wheel.step_aside(true);
        }
        let weak = Rc::downgrade(self);
        let on_pick: Rc<dyn Fn(Rgb)> = Rc::new(move |c| {
            if let Some(me) = weak.upgrade()
                && me.target.borrow().as_ref().map(|t| t.id) == id
            {
                me.jump_to(c);
            }
        });
        let weak = Rc::downgrade(self);
        let on_end: Rc<dyn Fn()> = Rc::new(move || {
            if let Some(me) = weak.upgrade() {
                me.dropper.remove_css_class("armed");
            }
            if let Some(wheel) = shared() {
                wheel.step_aside(false);
            }
            if let Some(h) = &hooks {
                (h.end)();
            }
        });
        self.canvas.pick_once(on_pick, on_end);
    }

    /// The chroma that shows: the one asked for, as far as sRGB can have it at this lightness and hue.
    pub(super) fn eff_c(&self) -> f64 {
        self.ok_c.get().min(max_chroma(self.ok_l.get(), self.ok_h.get()))
    }

    /// The colour the wheel's own state stands for.
    pub(super) fn current_rgb(&self) -> Rgb {
        oklch_to_rgb(self.ok_l.get(), self.eff_c(), self.ok_h.get())
    }

    /// Follow the canvas's colour (it may have changed by picking). The hue is kept when the
    /// colour is grey or black, which have none of their own.
    pub fn sync(&self) {
        let rgb = self.colour();
        if self.current_rgb() != rgb {
            if !self.committing.get() && self.base.get().is_none() {
                // A colour from elsewhere (the canvas picker, a shortcut) joins the recent colours.
                self.push_recent(rgb);
            }
            let (l, c, h) = rgb_to_oklch(rgb);
            if c > 1e-4 {
                self.ok_h.set(h);
            }
            self.ok_l.set(l);
            self.ok_c.set(c);
        }
        if !self.pending.get() && self.target.borrow().is_none() {
            // (A change of the wheel's own that has not reached the canvas yet must not be undone.)
            self.alpha.set(self.canvas.pen_opacity());
        }
        if !self.editing.get() {
            self.show_text();
        }
        self.refresh_swatches();
        self.refresh_controls();
        self.area.queue_draw();
    }

    /// Show the recent colours as they are now.
    pub(super) fn refresh_swatches(&self) {
        let now = self.colour();
        let recent = self.recent.borrow();
        self.recent_row.set_visible(!recent.is_empty());
        for (i, (button, area)) in self.recent_btns.iter().enumerate() {
            let colour = recent.get(i).copied();
            button.set_visible(colour.is_some());
            if let Some(c) = colour {
                button.set_tooltip_text(Some(&hex(c)));
                if c == now { button.add_css_class("current"); } else { button.remove_css_class("current"); }
            }
            area.queue_draw();
        }
    }

    /// Put `c` first in the recent colours (and remember them).
    pub(super) fn push_recent(&self, c: Rgb) {
        {
            let mut recent = self.recent.borrow_mut();
            if recent.first() == Some(&c) {
                return;
            }
            recent.retain(|&r| r != c);
            recent.insert(0, c);
            recent.truncate(crate::settings::RECENT_COLOURS);
            crate::settings::set_recent_colours(&recent);
        }
        self.refresh_swatches();
    }

    /// Change to `c` at once (a recent swatch).
    pub(super) fn jump_to(&self, c: Rgb) {
        self.end_change();
        let now = self.colour();
        if c == now {
            return;
        }
        self.committing.set(true);
        self.put_colour(c);
        self.committing.set(false);
        // (`sync` takes the new colour into the wheel's own state.)
        self.sync();
        self.push_recent(c);
    }

    /// A change of the wheel's own (drag, typing) reaches the canvas: remember where it
    /// started, if this is its first step.
    pub(super) fn begin_change(&self) {
        if self.base.get().is_none() {
            self.base.set(Some(self.colour()));
        }
    }

    /// The change is over once nothing moved for a moment and no drag is held.
    pub(super) fn end_change_later(self: &Rc<Self>) {
        let generation = self.change_gen.get().wrapping_add(1);
        self.change_gen.set(generation);
        let weak = Rc::downgrade(self);
        glib::timeout_add_local_once(std::time::Duration::from_millis(CHANGE_SETTLE_MS), move || {
            if let Some(me) = weak.upgrade()
                && me.change_gen.get() == generation && !me.held.get() && !me.pending.get() {
                    me.end_change();
                }
        });
    }

    /// Close the current change: where it ended joins the recent colours.
    pub(super) fn end_change(&self) {
        let Some(base) = self.base.take() else { return };
        let now = self.colour();
        if now != base {
            self.push_recent(now);
        }
        self.refresh_swatches();
    }

    /// The panel is going away: forget what only makes sense while it is on screen. (A frame
    /// callback that never comes because the panel was hidden must not leave the picker
    /// waiting for it, and a field that lost the keyboard by being hidden is not still being typed in.)
    pub(super) fn reset_transient(&self) {
        self.pending.set(false);
        self.editing.set(false);
        self.fine_base.set(None);
    }

    /// Put the colour in the field, as `oklch(L C H)` (a typed hex is rewritten so on Enter).
    pub(super) fn show_text(&self) {
        let text = format_oklch(self.ok_l.get(), self.eff_c(), self.ok_h.get());
        if self.entry.text().as_str() != text {
            self.syncing.set(true);
            self.entry.set_text(&text);
            self.syncing.set(false);
        }
        self.entry.remove_css_class("error");
    }

    /// Take the colour written in the field, if it is one. OKLCH colours beyond what sRGB can
    /// show keep their lightness and hue and lose the chroma that does not fit.
    pub(super) fn apply_text(self: &Rc<Self>) {
        let text = self.entry.text();
        let previous = self.colour();
        let next = match parse_color(text.as_str()) {
            Some(Parsed::Rgb(rgb)) => Some(rgb),
            Some(Parsed::Oklch(l, c, h)) => {
                self.ok_l.set(l.clamp(0.0, 1.0));
                self.ok_c.set(c.clamp(0.0, CMAX));
                self.ok_h.set(h);
                Some(self.current_rgb())
            }
            None => None,
        };
        if let Some(rgb) = next {
            if rgb != previous {
                self.begin_change();
            }
            self.committing.set(true);
            self.put_colour(rgb);
            self.committing.set(false);
        }
        self.sync();
        self.end_change_later();
    }

    // ---- the sliders ----

    pub(super) fn axis_t(&self, axis: Axis) -> f64 {
        match axis {
            Axis::L => self.ok_l.get(),
            Axis::C => self.eff_c() / CMAX,
            Axis::H => self.ok_h.get(),
            Axis::A => self.alpha.get(),
        }
    }

    pub(super) fn axis_text(&self, axis: Axis) -> String {
        match axis {
            Axis::L => format!("{:.1}", self.ok_l.get() * 100.0),
            Axis::C => format!("{:.3}", self.eff_c()),
            Axis::H => format!("{:.1}", self.ok_h.get() * 360.0),
            Axis::A => format!("{:.0}", self.alpha.get() * 100.0),
        }
    }

    /// Write an axis's real value in its field, even while the field has the keyboard.
    pub(super) fn show_axis(&self, axis: Axis) {
        let Some(t) = self.tracks.iter().find(|t| t.axis == axis) else { return };
        let text = self.axis_text(axis);
        self.syncing.set(true);
        t.entry.set_text(&text);
        t.entry.set_position(-1);
        self.syncing.set(false);
        t.entry.remove_css_class("error");
    }

    /// Repaint the sliders and their numbers (a number being typed is left alone).
    pub(super) fn refresh_controls(&self) {
        for t in &self.tracks {
            t.area.queue_draw();
            if t.entry.state_flags().contains(gtk::StateFlags::FOCUS_WITHIN) {
                continue;
            }
            let text = self.axis_text(t.axis);
            if t.entry.text().as_str() != text {
                self.syncing.set(true);
                t.entry.set_text(&text);
                self.syncing.set(false);
            }
            t.entry.remove_css_class("error");
        }
    }

    /// Set one axis from a number typed in its field. False if the text is not a number.
    pub(super) fn apply_axis_text(&self, axis: Axis, text: &str) -> bool {
        let t = text.trim();
        let (num, percent) = match t.strip_suffix('%') {
            Some(n) => (n.trim(), true),
            None => (t, false),
        };
        // Math works (`50+10`, `*0.5` = half of what is there now), as in the other number fields.
        let now = match axis {
            Axis::L => self.ok_l.get() * 100.0,
            Axis::C => self.eff_c(),
            Axis::H => self.ok_h.get() * 360.0,
            Axis::A => self.alpha.get() * 100.0,
        };
        let Some(v) = calc::eval_from(num, now) else { return false };
        match axis {
            Axis::L => self.ok_l.set((v / 100.0).clamp(0.0, 1.0)),
            Axis::C => {
                let c = if percent { v / 100.0 * 0.4 } else { v };
                self.ok_c.set(c.clamp(0.0, CMAX));
            }
            Axis::H => self.ok_h.set(v.rem_euclid(360.0) / 360.0),
            Axis::A => self.alpha.set((v / 100.0).clamp(MIN_OPACITY, 1.0)),
        }
        true
    }

    /// Put an axis at `t` (0..1 along its slider).
    pub(super) fn set_axis_t(self: &Rc<Self>, axis: Axis, t: f64) {
        let t = t.clamp(0.0, 1.0);
        match axis {
            Axis::L => self.ok_l.set(t),
            Axis::C => self.ok_c.set(t * CMAX),
            Axis::H => self.ok_h.set(t.min(0.9999)),
            Axis::A => self.alpha.set(t.clamp(MIN_OPACITY, 1.0)),
        }
        self.commit();
    }

    /// The pointer is at `x` (in the slider's own coordinates) while dragging a slider. With
    /// Shift the value moves at a tenth of the pointer's speed, from where it was.
    pub(super) fn track_drag(self: &Rc<Self>, axis: Axis, x: f64, shift: bool) {
        let Some(t) = self.tracks.iter().find(|t| t.axis == axis) else { return };
        let span = (t.area.width() as f64 - 2.0 * TRACK_PAD).max(1.0);
        let value = if shift {
            let (v0, x0) = match self.fine_base.get() {
                Some(base) => base,
                None => {
                    let base = (self.axis_t(axis), x);
                    self.fine_base.set(Some(base));
                    base
                }
            };
            v0 + (x - x0) / span * FINE
        } else {
            self.fine_base.set(None);
            (x - TRACK_PAD) / span
        };
        self.set_axis_t(axis, value);
    }

    /// One slider: its colours are the colours the axis passes through with the other two held
    /// where they are; what sRGB cannot show is dimmed, and a tick marks the chroma limit.
    pub(super) fn draw_track(&self, axis: Axis, cr: &cairo::Context, w: f64, h: f64) {
        let (l, hue, c) = (self.ok_l.get(), self.ok_h.get(), self.eff_c());
        let bar_h = 17.0;
        let r = bar_h / 2.0;
        let (cy, x0, x1) = (h / 2.0, TRACK_PAD, w - TRACK_PAD);
        let span = (x1 - x0).max(1.0);

        // The bar: a rounded rectangle, filled with stripes of its colours.
        let bar = |cr: &cairo::Context| {
            cr.new_path();
            cr.arc(x0, cy, r, PI / 2.0, 3.0 * PI / 2.0);
            cr.arc(x1, cy, r, -PI / 2.0, PI / 2.0);
            cr.close_path();
        };
        let _ = cr.save();
        bar(cr);
        cr.clip();
        let start = x0 - r;
        let n = (((x1 + r) - start) / 2.0).ceil().max(1.0) as i32;
        let step = ((x1 + r) - start) / n as f64;
        if axis == Axis::A {
            // A checkerboard, and over it a ramp from clear to the colour as it is now.
            let cell = bar_h / 3.0;
            let cols = (((x1 + r) - start) / cell).ceil() as i32;
            for i in 0..cols {
                for j in 0..3 {
                    let g = if (i + j) % 2 == 0 { 0.80 } else { 0.55 };
                    cr.set_source_rgb(g, g, g);
                    cr.rectangle(start + i as f64 * cell, cy - r + j as f64 * cell, cell, cell);
                    let _ = cr.fill();
                }
            }
            let (pr, pg, pb) = self.current_rgb();
            let (pr, pg, pb) = (pr as f64 / 255.0, pg as f64 / 255.0, pb as f64 / 255.0);
            let ramp = cairo::LinearGradient::new(x0, 0.0, x1, 0.0);
            ramp.add_color_stop_rgba(0.0, pr, pg, pb, 0.0);
            ramp.add_color_stop_rgba(1.0, pr, pg, pb, 1.0);
            let _ = cr.set_source(&ramp);
            cr.rectangle(start, cy - r, (x1 + r) - start, bar_h);
            let _ = cr.fill();
        } else {
        for i in 0..n {
            let xc = start + (i as f64 + 0.5) * step;
            let t = ((xc - x0) / span).clamp(0.0, 1.0);
            let (rgb, shown) = match axis {
                Axis::L => (oklch_to_rgb(t, c.min(max_chroma(t, hue)), hue), true),
                Axis::C => {
                    let lin = oklch_to_linear(l, t * CMAX, hue);
                    (linear_to_rgb8(lin), in_gamut(lin))
                }
                Axis::H => (oklch_to_rgb(l, c.min(max_chroma(l, t)), t), true),
                Axis::A => (self.current_rgb(), true), // (drawn above)
            };
            cr.set_source_rgba(rgb.0 as f64 / 255.0, rgb.1 as f64 / 255.0, rgb.2 as f64 / 255.0, if shown { 1.0 } else { 0.22 });
            cr.rectangle(start + i as f64 * step, cy - r, step + 0.6, bar_h);
            let _ = cr.fill();
        }
        }
        let _ = cr.restore();
        bar(cr);
        cr.set_line_width(1.0);
        cr.set_source_rgba(1.0, 1.0, 1.0, 0.22);
        let _ = cr.stroke();

        // Chroma: where the gamut ends at this lightness and hue.
        if axis == Axis::C {
            let x = x0 + (max_chroma(l, hue) / CMAX).clamp(0.0, 1.0) * span;
            cr.new_path();
            cr.move_to(x, cy - r - 3.0);
            cr.line_to(x, cy + r + 3.0);
            cr.set_line_width(1.5);
            cr.set_source_rgba(1.0, 1.0, 1.0, 0.8);
            let _ = cr.stroke();
        }

        // The knob.
        let x = x0 + self.axis_t(axis).clamp(0.0, 1.0) * span;
        marker(cr, (x, cy), 6.5, self.current_rgb());
    }

    // ---- connecting the widgets ----

    pub(super) fn connect_tracks(self: &Rc<Self>) {
        for t in &self.tracks {
            let axis = t.axis;

            let weak = Rc::downgrade(self);
            t.area.set_draw_func(move |_, cr, w, h| {
                if let Some(me) = weak.upgrade() {
                    me.draw_track(axis, cr, w as f64, h as f64);
                }
            });

            let drag = gtk::GestureDrag::new();
            drag.set_button(gdk::BUTTON_PRIMARY);
            let weak = Rc::downgrade(self);
            drag.connect_drag_begin(move |g, x, _| {
                if let Some(me) = weak.upgrade() {
                    me.held.set(true);
                    me.fine_base.set(None);
                    me.track_drag(axis, x, g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK));
                }
            });
            let weak = Rc::downgrade(self);
            drag.connect_drag_update(move |g, dx, _| {
                if let (Some(me), Some((sx, _))) = (weak.upgrade(), g.start_point()) {
                    me.track_drag(axis, sx + dx, g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK));
                }
            });
            let weak = Rc::downgrade(self);
            drag.connect_drag_end(move |_, _, _| {
                if let Some(me) = weak.upgrade() {
                    me.held.set(false);
                    me.end_change_later();
                }
            });
            t.area.add_controller(drag);

            crate::no_wheel::ignore_wheel(&t.area);

            // The number: every edit that is a number applies at once; the text is tidied when
            // the field lets go of the keyboard.
            let weak = Rc::downgrade(self);
            t.entry.connect_changed(move |e| {
                let Some(me) = weak.upgrade() else { return };
                if me.syncing.get() {
                    return;
                }
                let text = e.text();
                if me.apply_axis_text(axis, text.as_str()) {
                    e.remove_css_class("error");
                    me.commit();
                } else if text.is_empty() {
                    e.remove_css_class("error");
                } else {
                    e.add_css_class("error");
                }
            });
            let weak = Rc::downgrade(self);
            t.entry.connect_activate(move |_| {
                if let Some(me) = weak.upgrade() {
                    // Enter: what was typed (`50+10`, `*0.5`) is replaced by the number it came
                    // to, so it shows the maths ran and what the wheel really took (it may have
                    // been clamped). (`refresh_controls` leaves a field that has the keyboard alone.)
                    me.show_axis(axis);
                    me.refresh_controls();
                    me.canvas.grab_focus();
                }
            });
            let focus = gtk::EventControllerFocus::new();
            let weak = Rc::downgrade(self);
            focus.connect_leave(move |_| {
                if let Some(me) = weak.upgrade() {
                    me.refresh_controls();
                }
            });
            t.entry.add_controller(focus);
        }
    }

    pub(super) fn connect_entry(self: &Rc<Self>) {
        // Every edit that makes a whole colour applies it at once (so pasting is enough, by
        // whatever route); the text itself is left alone until the field loses the keyboard.
        let weak = Rc::downgrade(self);
        self.entry.connect_changed(move |e| {
            let Some(me) = weak.upgrade() else { return };
            if me.syncing.get() {
                return;
            }
            let text = e.text();
            if parse_color(text.as_str()).is_some() {
                e.remove_css_class("error");
                me.apply_text();
            } else if text.is_empty() {
                e.remove_css_class("error");
            } else {
                e.add_css_class("error");
            }
        });
        let weak = Rc::downgrade(self);
        self.entry.connect_activate(move |_| {
            if let Some(me) = weak.upgrade() {
                me.editing.set(false);
                me.sync(); // tidy the text (or put the colour back if it was not one)
                me.canvas.grab_focus();
            }
        });
        let focus = gtk::EventControllerFocus::new();
        let weak = Rc::downgrade(self);
        focus.connect_enter(move |_| {
            if let Some(me) = weak.upgrade() {
                me.editing.set(true);
            }
        });
        let weak = Rc::downgrade(self);
        focus.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.editing.set(false);
                me.sync();
            }
        });
        self.entry.add_controller(focus);
    }

    pub(super) fn connect_drawing(self: &Rc<Self>) {
        let me = Rc::downgrade(self);
        // The ring depends only on the display scale and the size, and the square only on the
        // hue (and those two): each is redrawn only when its own input changes.
        let cache: RefCell<Option<WheelImages>> = RefCell::new(None);
        self.area.set_draw_func(move |a, cr, _, _| {
            let Some(me) = me.upgrade() else { return };
            let sf = a.scale_factor().max(1);
            let geo = me.geo.get();
            let size = geo.size.round() as i32;
            let hue = me.ok_h.get();
            let key = (hue * 4096.0).round() as u64;
            let mut cache = cache.borrow_mut();
            if !matches!(&*cache, Some(c) if c.sf == sf && c.size == size) {
                *cache = Some(WheelImages { sf, size, ring: ring_surface(geo, sf), hue_key: u64::MAX, inner: None });
            }
            if let Some(c) = cache.as_mut() {
                if c.hue_key != key {
                    c.inner = square_surface(geo, sf, hue);
                    c.hue_key = key;
                }
                for surf in [&c.ring, &c.inner].into_iter().flatten() {
                    let _ = cr.set_source_surface(surf, 0.0, 0.0);
                    let _ = cr.paint();
                }
            }
            let k = (geo.size / 248.0).clamp(1.0, 1.7); // markers grow with the wheel
            marker(cr, geo.ring_point(hue), 7.5 * k, ring_colour(hue));
            let (l, c) = (me.ok_l.get(), me.eff_c());
            marker(cr, geo.lc_point(l, c, plane_range(hue)), 7.0 * k, oklch_to_rgb(l, c, hue));
        });
    }

    pub(super) fn connect_drag(self: &Rc<Self>) {
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        let weak = Rc::downgrade(self);
        drag.connect_drag_begin(move |_, x, y| {
            if let Some(me) = weak.upgrade() {
                me.held.set(true);
                me.grab.set(if me.geo.get().on_ring((x, y)) { Grab::Ring } else { Grab::Inner });
                me.drag_eff.set((x, y));
                me.drag_last.set((x, y));
                me.drag_to((x, y));
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_update(move |g, dx, dy| {
            if let (Some(me), Some((sx, sy))) = (weak.upgrade(), g.start_point()) {
                // Hold Shift for fine control: the marker then moves at a tenth of the
                // pointer's speed (from wherever it is, with no jump when Shift goes up or down).
                let raw = (sx + dx, sy + dy);
                let k = if g.current_event_state().contains(gdk::ModifierType::SHIFT_MASK) { FINE } else { 1.0 };
                let (last, eff) = (me.drag_last.get(), me.drag_eff.get());
                let next = (eff.0 + (raw.0 - last.0) * k, eff.1 + (raw.1 - last.1) * k);
                me.drag_last.set(raw);
                me.drag_eff.set(next);
                me.drag_to(next);
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_end(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.held.set(false);
                me.end_change_later();
            }
        });
        self.area.add_controller(drag);
    }

    /// The wheel ignores the scroll wheel (`no_wheel`).
    pub(super) fn connect_scroll(self: &Rc<Self>) {
        crate::no_wheel::ignore_wheel(&self.area);
    }

    /// Follow the pointer to `p` (a point of the wheel).
    pub(super) fn drag_to(self: &Rc<Self>, p: P) {
        let geo = self.geo.get();
        match self.grab.get() {
            // The hue changes; the chroma asked for stays (what shows is as much of it as the
            // new hue's gamut has room for).
            Grab::Ring => self.ok_h.set(geo.hue_at(p)),
            // Out of the gamut the marker goes to the gamut's nearest point (see `pick_lc`).
            Grab::Inner => {
                let (l, c) = geo.pick_lc(p, self.ok_h.get());
                self.ok_l.set(l);
                self.ok_c.set(c);
            }
        }
        self.commit();
    }

    /// The wheel and its fields redraw at once, but the colour goes to the canvas (title,
    /// dock, ...) at most once per frame, however many pointer events arrive in between.
    pub(super) fn commit(self: &Rc<Self>) {
        self.refresh_controls();
        self.area.queue_draw();
        if self.pending.replace(true) {
            return;
        }
        if !self.area.is_mapped() {
            // Not on screen, so there is no frame to wait for (and none would come).
            self.flush();
            return;
        }
        let weak = Rc::downgrade(self);
        // (The canvas will tell us it changed; `sync` then finds nothing left to do.)
        let _ = self.area.add_tick_callback(move |_, _| {
            if let Some(me) = weak.upgrade() {
                me.flush();
            }
            glib::ControlFlow::Break
        });
    }

    pub(super) fn flush(self: &Rc<Self>) {
        self.pending.set(false);
        let previous = self.colour();
        let next = self.current_rgb();
        if next != previous {
            self.begin_change();
        }
        self.committing.set(true);
        let target = self.target.borrow().clone();
        match target {
            Some(t) => (t.set)(next),
            None => self.canvas.set_pen(Some(next), Some(self.alpha.get())),
        }
        self.committing.set(false);
        if !self.editing.get() {
            self.show_text(); // (a target has no canvas to tell the wheel it changed)
        }
        self.refresh_swatches();
        self.end_change_later();
    }
}

/// The eyedropper's glyph: a pipette lying from the bottom-left (its tip) to the top-right (its
/// bulb), in the button's text colour.
fn dropper_glyph(cr: &cairo::Context, w: f64, h: f64, colour: gdk::RGBA) {
    let s = w.min(h);
    cr.translate(w / 2.0, h / 2.0);
    cr.rotate(-std::f64::consts::FRAC_PI_4);
    cr.set_source_rgba(colour.red() as f64, colour.green() as f64, colour.blue() as f64, colour.alpha() as f64);
    // Bulb, collar, then the glass down to the tip (all along +x before the turn).
    let u = s / 18.0;
    cr.arc(5.0 * u, 0.0, 2.6 * u, 0.0, 2.0 * PI);
    let _ = cr.fill();
    cr.rectangle(1.6 * u, -2.4 * u, 1.4 * u, 4.8 * u);
    let _ = cr.fill();
    cr.set_line_width(1.6 * u);
    cr.set_line_join(cairo::LineJoin::Round);
    cr.move_to(1.6 * u, -1.2 * u);
    cr.line_to(-5.0 * u, -1.2 * u);
    cr.line_to(-7.4 * u, 0.0);
    cr.line_to(-5.0 * u, 1.2 * u);
    cr.line_to(1.6 * u, 1.2 * u);
    let _ = cr.stroke();
}
