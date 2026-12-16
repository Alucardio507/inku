//! The layers popover: a row per layer (preview, name, visibility, menu), dragging rows to
//! glide them through the stack.

use super::*;

/// Layer rows are placed by hand: this is their size and spacing.
pub(super) const ROW_H: f64 = 44.0;

pub(super) const ROW_GAP: f64 = 5.0;

pub(super) const ROW_PITCH: f64 = ROW_H + ROW_GAP;

pub(super) const ROW_W: i32 = 248;

/// A layer row's thumbnail: as tall as the row inside its 3px padding.
pub(super) const PREVIEW_W: i32 = 56;

pub(super) const PREVIEW_H: i32 = ROW_H as i32 - 6;

/// How much room the dock takes up beside the canvas (its width, its padding and its gap to the
/// window's edge): other bars over the canvas stop this far from the window's sides.
pub const DOCK_RESERVE: i32 = ROW_W + 56;

/// How far (px) the pointer must move before a press on a row becomes a drag.
pub(super) const DRAG_SLOP: f64 = 5.0;

/// One layer's row in the list.
pub(super) struct LayerRow {
    pub(super) id: u64,
    pub(super) row: gtk::Box,
    pub(super) check: gtk::CheckButton,
    pub(super) delete: gtk::Button,
    pub(super) label: gtk::Label,
    /// The layer's place in the stack: 1 at the bottom, counting up to the top.
    pub(super) number: gtk::Label,
    pub(super) preview: crate::thumb::Thumb,
    pub(super) preview_data: Rc<RefCell<Option<(u32, u32, gdk::Texture)>>>,
    pub(super) preview_stamp: Cell<u64>,
    pub(super) name_button: gtk::Button,
    pub(super) rename_entry: gtk::Entry,
    pub(super) menu: gtk::Popover,
    /// The layer's index in the canvas' bottom-to-top order, kept current by `refresh_layers`.
    pub(super) index: Rc<Cell<usize>>,
    /// Where the row is drawn (top edge, px) and where it is gliding to.
    pub(super) y: Cell<f64>,
    pub(super) target: Cell<f64>,
    /// The name the row shows.
    pub(super) name: RefCell<String>,
}

/// A row held by the pointer.
pub(super) struct LayerDrag {
    pub(super) id: u64,
    /// Pointer y minus the row's top edge when it was picked up.
    pub(super) grab: f64,
    /// Pointer y when the button went down.
    pub(super) start: f64,
    /// Has the pointer moved far enough for this to be a drag rather than a click?
    pub(super) moving: bool,
}

/// Ease every row (except the one in the pointer's hand) towards its place. Runs on the frame
/// clock and stops by itself when everything has arrived.
pub(super) fn glide_layers(
    list: &gtk::Fixed,
    rows: &Rc<RefCell<Vec<LayerRow>>>,
    drag: &Rc<RefCell<Option<LayerDrag>>>,
    ticking: &Rc<Cell<bool>>,
) {
    if ticking.replace(true) {
        return;
    }
    let (rows, drag, ticking) = (rows.clone(), drag.clone(), ticking.clone());
    let last = Cell::new(0i64);
    list.add_tick_callback(move |list, clock| {
        let now = clock.frame_time();
        let dt = if last.get() == 0 { 1.0 / 60.0 } else { ((now - last.get()) as f64 / 1e6).clamp(0.0, 0.1) };
        last.set(now);
        let held = drag.borrow().as_ref().filter(|d| d.moving).map(|d| d.id);
        let k = 1.0 - (-dt * 26.0).exp(); // frame-rate independent easing
        let mut settled = true;
        for r in rows.borrow().iter() {
            if Some(r.id) == held {
                continue;
            }
            let (y, target) = (r.y.get(), r.target.get());
            if (target - y).abs() < 0.5 {
                if y != target {
                    r.y.set(target);
                    list.move_(&r.row, 0.0, target);
                }
                continue;
            }
            let next = y + (target - y) * k;
            r.y.set(next);
            list.move_(&r.row, 0.0, next);
            settled = false;
        }
        if settled && held.is_none() {
            ticking.set(false);
            glib::ControlFlow::Break
        } else {
            glib::ControlFlow::Continue
        }
    });
}

impl Inner {
    /// Show the layer list (a left click on the layers button).
    pub(super) fn open_layers(self: &Rc<Self>) {
        self.ui.settings_popover.popdown();
        self.settings_open.set(false);
        if !self.ui.layers_popover.is_visible() {
            self.close_layer_menus();
        }
        self.refresh_layers();
        self.layers_open.set(true);
        self.ui.layers_popover.set_pointing_to(self.beside_dock(self.ui.layers_btn.upcast_ref()).as_ref());
        self.ui.layers_popover.popup();
        self.evaluate();
    }

    /// Right-click on the layers button: show the layer list with the selected layer's menu
    /// open, as if that row had been right-clicked. With no layers, just the list.
    pub(super) fn open_current_layer_menu(self: &Rc<Self>) {
        self.open_layers();
        let selected = self.canvas.layers().into_iter().find(|i| i.selected).map(|i| i.id);
        let Some(id) = selected else { return };
        // As a row's own right-click: keep the navigator alive and drop a pending hover-close.
        self.layer_hover_count.set(self.layer_hover_count.get().max(1));
        self.layer_hover_gen.set(self.layer_hover_gen.get().wrapping_add(1));
        // The list has only just been asked to show: place the menu once its rows are laid out.
        let weak = Rc::downgrade(self);
        glib::idle_add_local_once(move || {
            let Some(me) = weak.upgrade() else { return };
            if !me.ui.layers_popover.is_visible() {
                return;
            }
            for row in me.layer_rows.borrow().iter() {
                if row.id == id {
                    let point = gdk::Rectangle::new(0, (ROW_H / 2.0).round() as i32, 1, 1);
                    row.menu.set_pointing_to(Some(&point));
                    row.menu.popup();
                } else if row.menu.is_visible() {
                    row.menu.popdown();
                }
            }
        });
    }

    /// Close every layer row's right-click menu.
    pub(super) fn close_layer_menus(&self) {
        for row in self.layer_rows.borrow().iter() {
            if row.menu.is_visible() {
                row.menu.popdown();
            }
        }
    }

    pub(super) fn layer_hover_enter(self: &Rc<Self>) {
        self.layer_hover_count.set(self.layer_hover_count.get().saturating_add(1));
        self.layer_hover_gen.set(self.layer_hover_gen.get().wrapping_add(1));
        if !self.ui.layers_popover.is_visible() {
            self.open_layers();
        }
    }

    pub(super) fn layer_hover_leave(self: &Rc<Self>) {
        let count = self.layer_hover_count.get().saturating_sub(1);
        self.layer_hover_count.set(count);
        if count > 0 {
            return;
        }
        let generation = self.layer_hover_gen.get().wrapping_add(1);
        self.layer_hover_gen.set(generation);
        let weak = Rc::downgrade(self);
        glib::timeout_add_local_once(Duration::from_millis(POPUP_CLOSE_MS), move || {
            let Some(me) = weak.upgrade() else { return };
            // Entering either widget increments the generation, cancelling this
            // close. This avoids GTK APIs that are not available in all supported
            // gtk4-rs versions (such as Widget::contains_pointer).
            if me.layer_hover_gen.get() != generation {
                return;
            }
            // A non-modal row context menu may briefly have no pointer motion over either
            // surface while GTK transfers the pointer between the row and its popup. Never hide
            // the parent while one of those child menus is still visible.
            if me.layer_rows.borrow().iter().any(|row| row.menu.is_visible()) {
                return;
            }
            me.ui.layers_popover.popdown();
        });
    }

    /// Bring the layer list up to date with the canvas model. The model stays authoritative and
    /// the rows never keep their own copy of layer state. Rows are *kept*, one per layer, and
    /// updated in place: tearing the list down and rebuilding it on every change (which is what
    /// this used to do) destroyed the very checkbox being clicked, so clicks were lost.
    pub(super) fn refresh_layers(self: &Rc<Self>) {
        let mut infos = self.canvas.layers();
        infos.reverse(); // frontmost layer first, as in common painting applications
        let picked = infos.iter().filter(|i| i.picked).count();
        let mut rows = self.layer_rows.borrow_mut();

        // Layers that are gone lose their row.
        rows.retain(|r| {
            let alive = infos.iter().any(|i| i.id == r.id);
            if !alive {
                r.menu.popdown();
                r.menu.unparent();
                self.ui.layer_list.remove(&r.row);
            }
            alive
        });
        {
            let mut drag = self.layer_drag.borrow_mut();
            if drag.as_ref().is_some_and(|d| rows.iter().all(|r| r.id != d.id)) {
                *drag = None;
            }
        }
        // New layers get one, already in place.
        for (pos, info) in infos.iter().enumerate() {
            if rows.iter().all(|r| r.id != info.id) {
                let row = self.build_layer_row(info);
                let y = pos as f64 * ROW_PITCH;
                row.y.set(y);
                row.target.set(y);
                self.ui.layer_list.put(&row.row, 0.0, y);
                rows.push(row);
            }
        }
        // Everything else is updated where it stands.
        for (pos, info) in infos.iter().enumerate() {
            let Some(r) = rows.iter().find(|r| r.id == info.id) else { continue };
            r.index.set(info.index);
            let preview_stamp = self.canvas.layer_preview_stamp(info.index).unwrap_or(0);
            if r.preview_stamp.get() != preview_stamp {
                *r.preview_data.borrow_mut() = self
                    .canvas
                    .layer_preview(info.index, PREVIEW_W as u32 * 2, PREVIEW_H as u32 * 2)
                    .and_then(|(iw, ih, rgba)| crate::thumb::texture(iw, ih, &rgba).map(|t| (iw, ih, t)));
                r.preview.set_visible(r.preview_data.borrow().is_some());
                r.preview_stamp.set(preview_stamp);
                r.preview.queue_draw();
            }
            let number = (info.index + 1).to_string();
            if r.number.text().as_str() != number {
                r.number.set_text(&number);
            }
            r.target.set(pos as f64 * ROW_PITCH);
            if r.check.is_active() != info.visible {
                r.check.set_active(info.visible);
            }
            r.check.set_tooltip_text(Some(if info.visible { "Hide layer" } else { "Show layer" }));
            if *r.name.borrow() != info.name {
                r.label.set_text(&info.name);
                // (While it is being typed the field already holds the name: leave it alone, or
                // the cursor would jump.)
                if r.rename_entry.text().trim() != info.name {
                    r.rename_entry.set_text(&info.name);
                }
                *r.name.borrow_mut() = info.name.clone();
            }
            if info.selected {
                r.row.add_css_class("selected");
            } else {
                r.row.remove_css_class("selected");
            }
            if info.picked && !info.selected {
                r.row.add_css_class("picked");
            } else {
                r.row.remove_css_class("picked");
            }
            let tip = match (info.selected, info.picked) {
                (true, _) => "Selected layer (Ctrl+click picks more layers, Shift+click a run of them)",
                (false, true) => "Picked layer: click to select it alone, Ctrl+click to let it go",
                _ => "Select layer (Ctrl+click to pick it too, Shift+click to pick the run up to it)",
            };
            r.name_button.set_tooltip_text(Some(tip));
            let together = if info.picked { picked } else { 1 };
            r.delete.set_tooltip_text(Some(&if together > 1 { format!("Delete {together} picked layers") } else { "Delete layer".into() }));
        }
        let height = (infos.len() as f64 * ROW_PITCH - ROW_GAP).max(0.0);
        self.ui.layer_list.set_size_request(ROW_W, height as i32);
        self.ui.layer_hint.set_visible(infos.is_empty());
        drop(rows);
        glide_layers(&self.ui.layer_list, &self.layer_rows, &self.layer_drag, &self.layer_ticking);
    }

    /// The row of one layer: a visibility box, its name (click to select) and a delete button,
    /// with the right-click menu attached. The callbacks look the layer's index up when they
    /// run, so the row stays valid when layers are reordered.
    pub(super) fn build_layer_row(self: &Rc<Self>, info: &LayerInfo) -> LayerRow {
        let index = Rc::new(Cell::new(info.index));
        let row = gtk::Box::new(gtk::Orientation::Horizontal, 5);
        row.add_css_class("ink-layer-row");
        row.set_size_request(ROW_W, ROW_H as i32);

        let check = gtk::CheckButton::new();
        check.set_active(info.visible);
        check.set_focusable(false);
        check.set_valign(gtk::Align::Center);
        {
            let canvas = self.canvas.clone();
            let index = index.clone();
            check.connect_toggled(move |button| canvas.set_layer_visible(index.get(), button.is_active()));
        }

        let number = gtk::Label::new(Some(&(info.index + 1).to_string()));
        number.set_width_chars(2);
        number.set_xalign(1.0);
        number.set_opacity(0.55);
        number.set_valign(gtk::Align::Center);
        number.set_tooltip_text(Some("Place in the stack (1 = bottom)"));

        // This thumbnail is cropped to the pixels that actually exist in this layer. It does not
        // reserve empty space for the rest of the canvas, so small marks remain easy to recognize.
        // It fills the row's whole inner height (no frame, rounded corners), and an empty layer has none at all
        // (hidden), so an empty row reads as empty at a glance.
        // Drawn by GSK (thumb.rs): the picture is a texture made when the layer changes.
        let preview_data: Rc<RefCell<Option<(u32, u32, gdk::Texture)>>> = Rc::new(RefCell::new(None));
        let preview = crate::thumb::Thumb::new(PREVIEW_W, PREVIEW_H, {
            let data = preview_data.clone();
            move |thumb, snap, w, h| {
                if let Some((iw, ih, texture)) = data.borrow().as_ref() {
                    let scale = (w / *iw as f32).min(h / *ih as f32);
                    let (dw, dh) = (*iw as f32 * scale, *ih as f32 * scale);
                    let rect = graphene::Rect::new((w - dw) * 0.5, (h - dh) * 0.5, dw, dh);
                    crate::thumb::push_rounded_clip(snap, &rect, 6.0);
                    crate::thumb::append_checker(snap, &rect, 4, thumb.scale_factor(), thumb.checker_level());
                    crate::thumb::append_picture(snap, texture, &rect);
                    snap.pop();
                }
            }
        });
        preview.set_visible(false);
        preview.set_valign(gtk::Align::Center);

        let name_button = gtk::Button::new();
        let label = gtk::Label::new(Some(&info.name));
        label.set_xalign(0.0);
        label.set_hexpand(true);
        label.set_ellipsize(gtk::pango::EllipsizeMode::End);
        name_button.set_child(Some(&label));
        name_button.add_css_class("layer-name");
        name_button.set_hexpand(true);
        name_button.set_halign(gtk::Align::Fill);
        name_button.set_focusable(false);
        name_button.set_focus_on_click(false);
        // (Pressing the row selects or picks its layer: see `layer_drag_begin`.)

        let delete = gtk::Button::with_label("×");
        delete.set_focusable(false);
        delete.set_focus_on_click(false);
        delete.add_css_class("layer-delete");
        delete.set_size_request(30, 30);
        delete.set_tooltip_text(Some("Delete layer"));
        {
            let canvas = self.canvas.clone();
            let index = index.clone();
            delete.connect_clicked(move |_| canvas.delete_layer(index.get()));
        }
        row.append(&check);
        row.append(&number);
        row.append(&preview);
        row.append(&name_button);
        row.append(&delete);

        // Right-click operations stay attached to the row.
        let menu = gtk::Popover::new();
        menu.set_parent(&row);
        menu.set_position(gtk::PositionType::Left);
        menu.set_has_arrow(false);
        // This is a child of the layer navigator. Keep it non-modal: a modal popover grabs the
        // pointer, so the release of the right-click that opened it can count as an outside click
        // and immediately dismiss both menus. Outside clicks are handled by the dock/list owners.
        menu.set_autohide(false);
        menu.set_cascade_popdown(false);
        menu.add_css_class("ink-brush");
        let menu_body = gtk::Box::new(gtk::Orientation::Vertical, 6);
        menu_body.add_css_class("ink-layer-menu");
        // The menu acts on every picked layer when its row is one of them: it says how many
        // (labels set as it opens, see `connect_show` below).
        let duplicate = gtk::Button::with_label("Duplicate layer");
        duplicate.set_focusable(false);
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            duplicate.connect_clicked(move |_| {
                menu.popdown();
                canvas.duplicate_layer(index.get());
            });
        }
        let alpha = gtk::Button::with_label("Use alpha as selection");
        alpha.set_focusable(false);
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            alpha.connect_clicked(move |_| {
                menu.popdown();
                canvas.layer_alpha_to_selection(index.get());
            });
        }
        let invert = gtk::Button::with_label("Invert layer colours");
        invert.set_focusable(false);
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            invert.connect_clicked(move |_| {
                menu.popdown();
                canvas.invert_layer(index.get());
            });
        }
        // Recolour: every pixel takes the current colour at its own opacity. The swatch shows
        // which colour that is (drawn when the menu opens, so it is always the current one).
        let recolor = gtk::Button::new();
        recolor.set_focusable(false);
        recolor.set_tooltip_text(Some("Paint every pixel of the layer in the current colour, keeping its opacity"));
        {
            let content = gtk::Box::new(gtk::Orientation::Horizontal, 8);
            content.set_halign(gtk::Align::Center);
            let swatch = gtk::DrawingArea::new();
            swatch.set_content_width(14);
            swatch.set_content_height(14);
            swatch.set_valign(gtk::Align::Center);
            let canvas = self.canvas.clone();
            swatch.set_draw_func(move |_, cr, w, h| {
                let (r, g, b) = canvas.tool_panel().color;
                let (w, h) = (w as f64, h as f64);
                let radius = 3.0;
                cr.new_sub_path();
                cr.arc(w - radius - 0.5, radius + 0.5, radius, -std::f64::consts::FRAC_PI_2, 0.0);
                cr.arc(w - radius - 0.5, h - radius - 0.5, radius, 0.0, std::f64::consts::FRAC_PI_2);
                cr.arc(radius + 0.5, h - radius - 0.5, radius, std::f64::consts::FRAC_PI_2, std::f64::consts::PI);
                cr.arc(radius + 0.5, radius + 0.5, radius, std::f64::consts::PI, 1.5 * std::f64::consts::PI);
                cr.close_path();
                cr.set_source_rgb(r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
                let _ = cr.fill_preserve();
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.35);
                cr.set_line_width(1.0);
                let _ = cr.stroke();
            });
            {
                let swatch = swatch.clone();
                menu.connect_show(move |_| swatch.queue_draw());
            }
            let text = gtk::Label::new(Some("Recolour with current colour"));
            {
                let (canvas, index, text) = (self.canvas.clone(), index.clone(), text.clone());
                menu.connect_show(move |_| {
                    let n = canvas.layer_targets(index.get());
                    text.set_text(&if n > 1 { format!("Recolour {n} layers") } else { "Recolour with current colour".into() });
                });
            }
            text.set_xalign(0.0);
            content.append(&swatch);
            content.append(&text);
            recolor.set_child(Some(&content));
        }
        {
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            recolor.connect_clicked(move |_| {
                menu.popdown();
                canvas.recolor_layer(index.get());
            });
        }
        // Merge: this layer into the one below, or it and every layer below it into one.
        let merge_row = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        merge_row.set_homogeneous(true);
        for (label, tip, all) in [
            ("Merge down", "Combine this layer with the one below it", false),
            ("Merge all down", "Combine this layer and every layer below it into one", true),
        ] {
            let button = gtk::Button::with_label(label);
            button.set_focusable(false);
            button.set_tooltip_text(Some(tip));
            let (canvas, menu, index) = (self.canvas.clone(), menu.clone(), index.clone());
            button.connect_clicked(move |_| {
                menu.popdown();
                canvas.merge_layer_down(index.get(), all);
            });
            merge_row.append(&button);
        }
        let merge_picked = gtk::Button::with_label("Merge picked layers");
        merge_picked.set_focusable(false);
        merge_picked.set_tooltip_text(Some("Combine every picked layer into one, at the lowest one's place"));
        {
            let (canvas, menu) = (self.canvas.clone(), menu.clone());
            merge_picked.connect_clicked(move |_| {
                menu.popdown();
                canvas.merge_picked_layers();
            });
        }
        {
            let (canvas, index) = (self.canvas.clone(), index.clone());
            let (duplicate, invert, merge_row, merge_picked) = (duplicate.clone(), invert.clone(), merge_row.clone(), merge_picked.clone());
            menu.connect_show(move |_| {
                let n = canvas.layer_targets(index.get());
                let many = n > 1;
                duplicate.set_label(&if many { format!("Duplicate {n} layers") } else { "Duplicate layer".into() });
                invert.set_label(&if many { format!("Invert colours of {n} layers") } else { "Invert layer colours".into() });
                merge_row.set_visible(!many);
                merge_picked.set_label(&format!("Merge {n} picked layers"));
                merge_picked.set_visible(many);
            });
        }
        // The name is changed as it is typed: no button to press.
        let rename_entry = gtk::Entry::new();
        rename_entry.set_placeholder_text(Some("Layer name"));
        rename_entry.set_max_length(48); // (the longest name a layer can have)
        rename_entry.set_text(&info.name);
        {
            let (canvas, index) = (self.canvas.clone(), index.clone());
            rename_entry.connect_changed(move |entry| {
                // (An empty name is ignored, so the layer keeps its last one until something is typed.)
                canvas.rename_layer(index.get(), entry.text().as_str());
            });
        }
        {
            let menu = menu.clone();
            rename_entry.connect_activate(move |_| menu.popdown());
        }
        {
            // The name typed while the menu was open is one undo step.
            let canvas = self.canvas.clone();
            menu.connect_closed(move |_| canvas.seal_layer_edit());
        }
        // "Effects": straight to the effect bar (see effects_ui), on the effect last used (Blur
        // at first), with the settings it was last applied with this session; the bar's name button
        // swaps it for any other effect. No second menu page to go through.
        let effects_open = gtk::Button::with_label("Effects");
        effects_open.set_focusable(false);
        effects_open.set_tooltip_text(Some("Blur, dithering, pixel sorting and more"));
        {
            let (canvas, menu, row, layer_id) = (self.canvas.clone(), menu.clone(), row.clone(), info.id);
            effects_open.connect_clicked(move |_| {
                menu.popdown();
                crate::effects_ui::open_last(&row, &canvas, layer_id);
            });
        }

        {
            let (canvas, index, effects_open, alpha) = (self.canvas.clone(), index.clone(), effects_open.clone(), alpha.clone());
            menu.connect_show(move |_| {
                let n = canvas.layer_targets(index.get());
                effects_open.set_label(&if n > 1 { format!("Effects on {n} layers") } else { "Effects".into() });
                alpha.set_label(&if n > 1 { format!("Use alpha of {n} layers as selection") } else { "Use alpha as selection".into() });
            });
        }
        menu_body.append(&duplicate);
        menu_body.append(&merge_row);
        menu_body.append(&merge_picked);
        menu_body.append(&alpha);
        menu_body.append(&invert);
        menu_body.append(&recolor);
        menu_body.append(&effects_open);
        menu_body.append(&rename_entry);
        menu.set_child(Some(&menu_body));
        let menu_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        menu_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_enter();
            }
        });
        let weak = Rc::downgrade(self);
        menu_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_leave();
            }
        });
        menu.add_controller(menu_hover);
        let weak = Rc::downgrade(self);
        menu.connect_closed(move |_| {
            if let Some(me) = weak.upgrade()
                && me.layer_hover_count.get() == 0 {
                    // The menu no longer protects the parent; resume the normal hover timeout.
                    me.layer_hover_leave();
                }
        });
        // When the context menu closes under the pointer, it is now effectively over this row.
        // Tracking the row too cancels the pending close even on GTK versions that do not emit
        // a fresh enter on the parent popover after its child popup disappears.
        let row_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        row_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_enter();
            }
        });
        let weak = Rc::downgrade(self);
        row_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.layer_hover_leave();
            }
        });
        row.add_controller(row_hover);
        let right = gtk::GestureClick::new();
        right.set_button(gdk::BUTTON_SECONDARY);
        right.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let (menu, weak) = (menu.clone(), Rc::downgrade(self));
            right.connect_pressed(move |gesture, _, x, y| {
                gesture.set_state(gtk::EventSequenceState::Claimed);
                if let Some(me) = weak.upgrade() {
                    // The click itself is a reason to keep the layer navigator alive. This also
                    // invalidates a delayed hover-close queued during a GTK surface transition.
                    me.layer_hover_count.set(me.layer_hover_count.get().max(1));
                    me.layer_hover_gen.set(me.layer_hover_gen.get().wrapping_add(1));
                }
                let point = gdk::Rectangle::new(x.round() as i32, y.round() as i32, 1, 1);
                menu.set_pointing_to(Some(&point));
                menu.popup();
            });
        }
        row.add_controller(right);

        LayerRow {
            id: info.id,
            row,
            check,
            delete,
            label,
            number,
            preview,
            preview_data,
            preview_stamp: Cell::new(0),
            name_button,
            rename_entry,
            menu,
            index,
            y: Cell::new(0.0),
            target: Cell::new(0.0),
            name: RefCell::new(info.name.clone()),
        }
    }

    /// Dragging layers: a row follows the pointer exactly and the others glide out of its way,
    /// reordering the stack live as it passes them (not a file-style drag and drop that only
    /// acts on release). One gesture on the whole list, in the capture phase, so the row under
    /// the pointer keeps its own controls: only once the pointer has moved a few pixels does
    /// the drag claim the touch and cancel the click.
    pub(super) fn connect_layer_drag(self: &Rc<Self>) {
        let drag = gtk::GestureDrag::new();
        drag.set_button(gdk::BUTTON_PRIMARY);
        drag.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        drag.connect_drag_begin(move |gesture, x, y| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_begin(x, y, gesture.current_event_state());
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_update(move |gesture, _, dy| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_update(gesture, dy);
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_drag_end(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_end();
            }
        });
        let weak = Rc::downgrade(self);
        drag.connect_cancel(move |_, _| {
            if let Some(me) = weak.upgrade() {
                me.layer_drag_end();
            }
        });
        self.ui.layer_list.add_controller(drag);
    }

    /// The pointer went down on the list: remember which row, and select it right away (on
    /// press, not on release, so choosing a layer feels instant). With Ctrl the row is picked
    /// too (or let go), with Shift the run up to it is: no drag then.
    pub(super) fn layer_drag_begin(&self, x: f64, y: f64, keys: gdk::ModifierType) {
        let hit = {
            let rows = self.layer_rows.borrow();
            rows.iter()
                .find(|r| y >= r.y.get() && y < r.y.get() + ROW_H)
                .map(|r| (r.id, r.y.get(), r.index.get(), r.check.clone(), r.delete.clone()))
        };
        let Some((id, row_y, index, check, delete)) = hit else {
            *self.layer_drag.borrow_mut() = None;
            return;
        };
        // The checkbox and the delete button do their own thing and never start a drag.
        let on_control = self.ui.layer_list.pick(x, y, gtk::PickFlags::DEFAULT).is_some_and(|w| {
            let (c, d) = (check.upcast_ref::<gtk::Widget>(), delete.upcast_ref::<gtk::Widget>());
            w == *c || w.is_ancestor(c) || w == *d || w.is_ancestor(d)
        });
        if on_control {
            *self.layer_drag.borrow_mut() = None;
            return;
        }
        let range = keys.contains(gdk::ModifierType::SHIFT_MASK);
        if range || keys.contains(gdk::ModifierType::CONTROL_MASK) {
            *self.layer_drag.borrow_mut() = None;
            self.canvas.pick_layer(index, range);
            return;
        }
        *self.layer_drag.borrow_mut() = Some(LayerDrag { id, grab: y - row_y, start: y, moving: false });
        // A picked row keeps the picks until it is let go without a drag (it might be the
        // handle of a group drag); any other row is selected alone at once.
        let layers = self.canvas.layers();
        let in_group = layers.iter().filter(|l| l.picked).count() > 1 && layers.iter().any(|l| l.id == id && l.picked);
        if in_group {
            self.canvas.focus_layer(index);
        } else {
            self.canvas.select_layer(index);
        }
    }

    pub(super) fn layer_drag_update(&self, gesture: &gtk::GestureDrag, dy: f64) {
        let (id, grab, start, moving) = match self.layer_drag.borrow().as_ref() {
            Some(d) => (d.id, d.grab, d.start, d.moving),
            None => return,
        };
        if !moving {
            if dy.abs() < DRAG_SLOP {
                return; // still a click
            }
            gesture.set_state(gtk::EventSequenceState::Claimed); // the buttons under it get no click
            if let Some(d) = self.layer_drag.borrow_mut().as_mut() {
                d.moving = true;
            }
            {
                // Lift the row above the others: it is drawn last.
                let rows = self.layer_rows.borrow();
                if let Some(r) = rows.iter().find(|r| r.id == id) {
                    r.row.add_css_class("dragging");
                    self.ui.layer_list.remove(&r.row);
                    self.ui.layer_list.put(&r.row, 0.0, r.y.get());
                }
            }
            glide_layers(&self.ui.layer_list, &self.layer_rows, &self.layer_drag, &self.layer_ticking);
            // A picked row takes the other picked layers along: they close up around it now and
            // follow it as one block (the model moves them; their rows glide after it).
            let index = self.layer_rows.borrow().iter().find(|r| r.id == id).map(|r| r.index.get());
            if let Some(index) = index {
                self.canvas.move_layer(index, index);
            }
        }
        let (index, count) = {
            let rows = self.layer_rows.borrow();
            let Some(r) = rows.iter().find(|r| r.id == id) else { return };
            let top = (rows.len().saturating_sub(1)) as f64 * ROW_PITCH;
            let y = (start + dy - grab).clamp(0.0, top);
            r.y.set(y);
            self.ui.layer_list.move_(&r.row, 0.0, y);
            (r.index.get(), rows.len())
        };
        // Which place is the row over now? (The list is front-to-back, the model back-to-front.)
        let y = {
            let rows = self.layer_rows.borrow();
            rows.iter().find(|r| r.id == id).map_or(0.0, |r| r.y.get())
        };
        let slot = (((y + ROW_H * 0.5) / ROW_PITCH).floor().max(0.0) as usize).min(count - 1);
        let wanted = count - 1 - slot;
        if wanted != index {
            self.canvas.move_layer(index, wanted); // the model changes; `refresh_layers` re-targets the rest
        }
    }

    pub(super) fn layer_drag_end(&self) {
        let Some(d) = self.layer_drag.borrow_mut().take() else { return };
        if !d.moving {
            // A click (no drag) on a picked row: now it is selected alone.
            // (The index is taken first: selecting refreshes the rows, which borrows them.)
            let index = self.layer_rows.borrow().iter().find(|r| r.id == d.id).map(|r| r.index.get());
            if let Some(index) = index {
                self.canvas.select_layer(index);
            }
            return;
        }
        self.canvas.seal_layer_edit(); // the whole drag is one undo step
        if let Some(r) = self.layer_rows.borrow().iter().find(|r| r.id == d.id) {
            r.row.remove_css_class("dragging");
        }
        // Let go: the row glides from where the pointer left it into its place.
        glide_layers(&self.ui.layer_list, &self.layer_rows, &self.layer_drag, &self.layer_ticking);
    }
}
