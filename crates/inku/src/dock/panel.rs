//! The dock's panel: its controls (tool, size, opacity, colour), wiring them to the canvas,
//! editing a value by typing, and the popovers that open from it.

use super::*;

/// The dock's thumbnails remake their picture at most this often while the drawing changes
/// (a stroke changes it every frame); their checker still breathes every displayed frame.
pub(super) const PREVIEW_REFRESH_US: i64 = 40_000;

/// The widgets, top to bottom: size label and slider, tool and colour buttons, layers, then
/// opacity label and slider. Nothing in here can take keyboard focus (the canvas keeps it).
pub(super) fn build_panel(canvas: &InkCanvas) -> Widgets {
    // GTK ranges normally increase from top to bottom when vertical; invert explicitly so
    // both dock sliders increase from bottom to top (up = more).
    let slider = |max: f64, step: f64, tip: &str| {
        let s = gtk::Scale::with_range(gtk::Orientation::Vertical, 0.0, max, step);
        s.set_draw_value(false);
        s.set_inverted(true);
        s.set_vexpand(false);
        s.set_halign(gtk::Align::Center);
        s.set_valign(gtk::Align::Center);
        s.set_size_request(40, 160);
        s.add_css_class("ink-dock-slider");
        s.set_focusable(false);
        s.set_focus_on_click(false);
        s.set_tooltip_text(Some(tip));
        crate::slider::precise(&s, step, Vec::new(), 0.0);
        s
    };
    // Size: position along the slider 0..1, shown on a logarithmic scale (see `size_to_t`).
    let size = slider(1.0, 0.0001, "Brush size   ( [  ]  or  Ctrl + scroll, also while drawing )\nFine steps: hold Shift, or pull away from the slider while dragging");
    // Opacity: whole percent.
    let opacity = slider(100.0, 1.0, "Opacity\nFine steps: hold Shift, or pull away from the slider while dragging");
    opacity.set_range(1.0, 100.0); // never 0: a stroke you can't see is never wanted

    let size_label = gtk::Label::new(None);
    let opacity_label = gtk::Label::new(None);
    for l in [&size_label, &opacity_label] {
        l.set_width_chars(5);
    }

    // The two numbers turn into a field when clicked (see `Inner::wire_edit`).
    let (size_stack, size_entry) = editable(&size_label, "Click to type a size in pixels. Math works: 24*2, or *2 to double");
    let (opacity_stack, opacity_entry) = editable(&opacity_label, "Click to type an opacity in %. Math works: 100/4, or /2 to halve");
    size_stack.set_halign(gtk::Align::Center);
    opacity_stack.set_halign(gtk::Align::Center);

    // The icon over its word: the dock is narrow.
    let dock_button = |shape, text: &str| {
        let (icon, label) = (Icon::new(shape), gtk::Label::new(Some(text)));
        let both = gtk::Box::new(gtk::Orientation::Vertical, 2);
        both.set_valign(gtk::Align::Center);
        both.append(&icon);
        both.append(&label);
        (gtk::Button::builder().child(&both).css_classes(["dock-tool"]).build(), icon, label)
    };
    let (tool, tool_icon, tool_label) = dock_button(icon::BRUSH, "Brush");
    tool.set_focusable(false);
    tool.set_focus_on_click(false);
    tool.set_tooltip_text(Some("Switch brush / eraser (E) · brush (C) · blend (B) · right-click for brush settings"));

    // Round colour button: the wheel, with the current colour in its triangle.
    let (icon, color_redraw) = color::icon(canvas);
    let color_btn = gtk::Button::new();
    color_btn.set_child(Some(&icon));
    color_btn.add_css_class("dock-color");
    color_btn.set_halign(gtk::Align::Center);
    color_btn.set_focusable(false);
    color_btn.set_focus_on_click(false);
    color_btn.set_tooltip_text(Some("Colour wheel   ( short right-click opens · hold 0.6s, then release to sample )"));

    let panel = gtk::Box::new(gtk::Orientation::Vertical, 9);
    panel.add_css_class("ink-dock");
    panel.append(&size_stack);
    panel.append(&size);
    panel.append(&tool);
    panel.append(&color_btn);

    // The navigator button is a live miniature of the whole canvas. Its outlined rectangle is
    // the current viewport; clicking it (or simply hovering) opens the individual layer list.
    let layers_btn = gtk::Button::new();
    layers_btn.add_css_class("ink-navigator");
    layers_btn.set_focusable(false);
    layers_btn.set_focus_on_click(false);
    layers_btn.set_tooltip_text(Some("Canvas navigator · hover or click to inspect layers"));
    // Keep the navigator at the same 40px control height as the old dock button. The
    // thumbnail itself is a wide, shallow area and fits the canvas aspect ratio inside it.
    // As wide as the colour button and a little taller than the old 34px, so the navigator no
    // longer sets the dock's width (at 72px it made the dock ~20px wider than everything else).
    // Like a layer row's thumbnail: the picture fills the whole thumbnail area (no backdrop, no
    // inset, no frame), the checker only under it, made at twice its size. The button has no
    // chrome of its own (dock.css): the rounded picture is the button.
    // Drawn by GSK (thumb.rs): the picture is a texture remade only when the drawing changed,
    // at most every `PREVIEW_REFRESH_US` (a stroke changes it every frame); the checker under
    // it breathes every displayed frame.
    const NAV_W: i32 = 50;
    const NAV_H: i32 = 40;
    let navigator_preview = crate::thumb::Thumb::new(NAV_W, NAV_H, {
        let canvas = canvas.clone();
        // (stamp, when made, size, picture)
        let cache: RefCell<Option<(u64, i64, u32, u32, gdk::Texture)>> = RefCell::new(None);
        move |thumb, snap, w, h| {
            let stamp = canvas.navigator_preview_stamp();
            let now = glib::monotonic_time();
            let (changed, stale) = cache.borrow().as_ref().map_or((true, true), |c| (c.0 != stamp, c.0 != stamp && now - c.1 >= PREVIEW_REFRESH_US));
            if changed && !stale {
                thumb.redraw_soon(); // too soon to remake it: look again next frame
            }
            if stale {
                *cache.borrow_mut() = canvas
                    .navigator_preview(NAV_W as u32 * 2, NAV_H as u32 * 2)
                    .and_then(|(stamp, iw, ih, rgba)| crate::thumb::texture(iw, ih, &rgba).map(|t| (stamp, now, iw, ih, t)));
            }
            let cache = cache.borrow();
            let Some((_, _, iw, ih, texture)) = cache.as_ref() else { return };
            let scale = (w / *iw as f32).min(h / *ih as f32);
            let (dw, dh) = (*iw as f32 * scale, *ih as f32 * scale);
            let (x, y) = ((w - dw) * 0.5, (h - dh) * 0.5);
            let rect = graphene::Rect::new(x, y, dw, dh);
            crate::thumb::push_rounded_clip(snap, &rect, 8.0);
            crate::thumb::append_checker(snap, &rect, 4, thumb.scale_factor(), thumb.checker_level());
            crate::thumb::append_picture(snap, texture, &rect);
            // (An edge, for a drawing of the dock's own colour.)
            let edge = crate::theme::rgba(crate::theme::now().text, 0.30);
            snap.append_border(&gtk::gsk::RoundedRect::from_rect(rect, 8.0), &[1.0; 4], &[edge; 4]);
            if let Some((vx, vy, vw, vh)) = canvas.navigator_viewport() {
                let view = graphene::Rect::new(x + vx as f32 * dw, y + vy as f32 * dh, (vw as f32 * dw).max(1.0), (vh as f32 * dh).max(1.0));
                snap.append_color(&crate::theme::rgba(crate::theme::now().lit, 0.15), &view);
                // A 1.5 px line centred on the rectangle's edge, as the cairo stroke was.
                append_outline(snap, &view, 1.5, crate::theme::rgba(crate::theme::now().lit, 1.0));
            }
            snap.pop();
        }
    });
    navigator_preview.set_hexpand(false);
    navigator_preview.set_vexpand(false);
    navigator_preview.set_halign(gtk::Align::Center);
    navigator_preview.set_valign(gtk::Align::Center);
    layers_btn.set_child(Some(&navigator_preview));
    let layer_popover = gtk::Popover::new();
    inku_ui::window::hang(&layer_popover, &layers_btn);
    layer_popover.set_position(gtk::PositionType::Left);
    layer_popover.set_has_arrow(false);
    // The navigator is a non-modal hover panel. Its lifetime is managed by explicit
    // hover/click/Escape handling so nested per-layer menus cannot dismiss it accidentally.
    layer_popover.set_autohide(false);
    // A row's right-click menu is a child popover. Closing that child (including its normal
    // outside-click dismissal) must not cascade into closing the whole layer navigator.
    layer_popover.set_cascade_popdown(false);
    layer_popover.add_css_class("ink-brush");
    let (layer_title, title_text) = icon::labelled(icon::LAYERS, "Layers");
    title_text.add_css_class("brush-title");
    let (layer_add, _) = icon::button(icon::PLUS, "Layer");
    let layer_head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
    layer_head.append(&layer_title);
    layer_head.append(&layer_add);
    // The rows are placed by hand (not by a Box) so they can follow the pointer and glide.
    let layer_list = gtk::Fixed::new();
    let layer_hint = gtk::Label::new(Some("No layers. Painting makes one."));
    layer_hint.set_xalign(0.0);
    layer_hint.set_wrap(true);
    layer_hint.set_size_request(ROW_W - 12, -1);
    layer_hint.set_visible(false);
    layer_list.put(&layer_hint, 6.0, 6.0);
    let layer_scroll = gtk::ScrolledWindow::new();
    layer_scroll.add_css_class("ink-layer-scroll");
    layer_scroll.set_policy(gtk::PolicyType::Never, gtk::PolicyType::Automatic);
    // Reserve real layout width for the scrollbar: overlay scrollbars can otherwise sit on top
    // of the delete buttons at the right edge of each layer row.
    layer_scroll.set_overlay_scrolling(false);
    layer_list.set_margin_end(8);
    layer_list.set_size_request(ROW_W, 0);
    layer_scroll.set_child(Some(&layer_list));
    let layer_body = gtk::Box::new(gtk::Orientation::Vertical, 10);
    layer_body.add_css_class("ink-layers-body");
    layer_body.append(&layer_head);
    layer_body.append(&layer_scroll);
    layer_popover.set_child(Some(&layer_body));

    panel.append(&layers_btn);

    // A compact preferences popover is attached to the dock itself. The values live in the
    // shared settings store, not in the widgets, and are written only when a switch changes.
    let (settings_btn, ..) = dock_button(icon::SETTINGS, "Settings");
    settings_btn.set_focusable(false);
    settings_btn.set_focus_on_click(false);
    settings_btn.set_tooltip_text(Some("Application settings"));

    let settings_popover = gtk::Popover::new();
    inku_ui::window::hang(&settings_popover, &settings_btn);
    settings_popover.set_position(gtk::PositionType::Left);
    settings_popover.set_has_arrow(false);
    // Keep settings non-modal: canvas input (including middle-button panning) remains live.
    // Outside clicks and Escape dismiss it explicitly.
    settings_popover.set_autohide(false);
    settings_popover.add_css_class("ink-brush");

    let (settings_title, title_text) = icon::labelled(icon::SETTINGS, "Settings");
    title_text.add_css_class("brush-title");
    let performance_title = gtk::Switch::new();
    performance_title.set_active(crate::settings::performance_in_title());
    performance_title.set_valign(gtk::Align::Center);
    let performance_overlay = gtk::Switch::new();
    performance_overlay.set_active(crate::settings::performance_overlay());
    performance_overlay.set_valign(gtk::Align::Center);
    performance_overlay.set_tooltip_text(Some("Frame graph, percentiles and GPU / mip / upload rates over the canvas"));
    let version_title = gtk::Switch::new();
    version_title.set_active(crate::settings::show_version_in_title());
    version_title.set_valign(gtk::Align::Center);
    let diagnostic_log = gtk::Switch::new();
    diagnostic_log.set_active(crate::settings::diagnostic_log());
    diagnostic_log.set_valign(gtk::Align::Center);
    diagnostic_log.set_tooltip_text(Some(
        "Writes errors, warnings and performance trouble (sizes, counts, timings, hardware; no file or layer names) to one small file per launch in ~/.cache/inku, named by its time and process id. The last 20 are kept",
    ));
    let focus_hover = gtk::Switch::new();
    focus_hover.set_active(crate::settings::focus_on_hover());
    focus_hover.set_valign(gtk::Align::Center);
    focus_hover.set_tooltip_text(Some(
        "Pen or mouse over the window takes the keyboard focus, so shortcuts work right after switching back from another app",
    ));
    let living_backdrop = gtk::Switch::new();
    living_backdrop.set_active(crate::settings::living_backdrop());
    living_backdrop.set_valign(gtk::Align::Center);
    living_backdrop.set_tooltip_text(Some("Soft, slowly drifting shapes in the drawing's colours behind the canvas (paused while you draw)"));
    living_backdrop.connect_active_notify(|s| crate::settings::set_living_backdrop(s.is_active()));
    // What new drawings and the window start as.
    let ratio_grid = gtk::Grid::builder().row_spacing(4).column_spacing(4).column_homogeneous(true).build();
    let current_ratio = crate::settings::window_ratio();
    let mut window_ratio: Vec<gtk::ToggleButton> = Vec::new();
    for (i, &(a, b)) in crate::settings::WINDOW_RATIOS.iter().enumerate() {
        let chip = gtk::ToggleButton::with_label(&format!("{a}:{b}"));
        chip.add_css_class("ink-mode");
        chip.set_focusable(false);
        chip.set_tooltip_text(Some(if a < b { "Portrait" } else if a == b { "Square" } else { "Landscape" }));
        if let Some(first) = window_ratio.first() {
            chip.set_group(Some(first));
        }
        chip.set_active((a, b) == current_ratio);
        ratio_grid.attach(&chip, (i % 4) as i32, (i / 4) as i32, 1, 1);
        window_ratio.push(chip);
    }
    let canvas_size_label = gtk::Label::new(None);
    let (cw, ch) = crate::settings::canvas_size();
    canvas_size_label.set_text(&format!("{cw} × {ch} px"));
    let canvas_size = gtk::Button::new();
    canvas_size.set_child(Some(&canvas_size_label));
    canvas_size.set_focusable(false);
    canvas_size.set_tooltip_text(Some("The size of a new canvas (Ctrl+N, and at start). Ctrl+Shift+N asks each time"));
    let paper = color::ColourButton::new(crate::settings::paper_colour(), gtk::PositionType::Left);
    paper.widget().set_tooltip_text(Some("The colour of the paper layer new drawings start with"));
    paper.set_anchor(&settings_popover); // the wheel opens beside the panel, not over it
    let section = |title: &str| {
        let l = gtk::Label::new(Some(title));
        l.set_xalign(0.0);
        l.add_css_class("ink-section");
        l
    };
    let settings_body = gtk::Box::new(gtk::Orientation::Vertical, 12);
    settings_body.set_margin_top(12);
    settings_body.set_margin_bottom(12);
    settings_body.set_margin_start(14);
    settings_body.set_margin_end(14);
    settings_body.set_size_request(250, -1);
    settings_body.add_css_class("ink-settings");
    settings_body.append(&settings_title);
    settings_body.append(&section("New drawings"));
    settings_body.append(&settings_row(icon::SIZE, "Canvas size", canvas_size.upcast_ref()));
    settings_body.append(&settings_row(icon::PAPER, "Paper colour", paper.widget().upcast_ref()));
    settings_body.append(&section("Window shape"));
    settings_body.append(&ratio_grid);
    let animate_unfocused = gtk::Switch::new();
    animate_unfocused.set_active(crate::settings::animate_unfocused());
    animate_unfocused.set_valign(gtk::Align::Center);
    animate_unfocused.set_tooltip_text(Some("The living background keeps moving, and reacting to sound, while you use another window (it still pauses while inku is minimised)"));
    animate_unfocused.connect_active_notify(|s| crate::settings::set_animate_unfocused(s.is_active()));
    let animate_row = settings_row(icon::PLAY, "Move when unfocused", animate_unfocused.upcast_ref());
    living_backdrop.bind_property("active", &animate_row, "sensitive").sync_create().build();
    settings_body.append(&section("App"));
    settings_body.append(&settings_row(icon::PACE, "Performance in title", performance_title.upcast_ref()));
    settings_body.append(&settings_row(icon::PACE_PANEL, "Performance overlay", performance_overlay.upcast_ref()));
    settings_body.append(&settings_row(icon::TAG, "App version in title", version_title.upcast_ref()));
    settings_body.append(&settings_row(icon::LIVING, "Living background", living_backdrop.upcast_ref()));
    settings_body.append(&sound::rows(&living_backdrop));
    settings_body.append(&animate_row);
    settings_body.append(&settings_row(icon::POINTER, "Focus on hover", focus_hover.upcast_ref()));
    settings_body.append(&section("Trouble"));
    settings_body.append(&settings_row(icon::LOG, "Diagnostic log", diagnostic_log.upcast_ref()));
    let (report, debug_rows) = debug::rows();
    settings_body.append(&debug_rows);
    // (Scrolls rather than run off a small screen with everything unfolded.)
    let fits = gtk::ScrolledWindow::builder().child(&settings_body).hscrollbar_policy(gtk::PolicyType::Never).propagate_natural_height(true).propagate_natural_width(true).max_content_height(820).build();
    settings_popover.set_child(Some(&fits));

    panel.append(&opacity_stack);
    panel.append(&opacity);
    panel.append(&settings_btn);
    Widgets {
        panel,
        size,
        size_label,
        size_stack,
        size_entry,
        tool,
        tool_icon,
        tool_label,
        color_btn,
        color_redraw: Box::new(color_redraw),
        layers_btn,
        navigator_preview,
        layers_popover: layer_popover,
        settings_btn,
        settings_popover,
        performance_title,
        performance_overlay,
        version_title,
        diagnostic_log,
        report,
        focus_hover,
        window_ratio,
        canvas_size,
        canvas_size_label,
        paper,
        layer_list,
        layer_hint,
        layer_add,
        opacity,
        opacity_label,
        opacity_stack,
        opacity_entry,
    }
}

/// A setting: its icon and name, and at the right what sets it.
pub(super) fn settings_row(shape: icon::Shape, label: &str, control: &gtk::Widget) -> gtk::Box {
    let row = gtk::Box::new(gtk::Orientation::Horizontal, 16);
    let (name, _) = icon::labelled(shape, label);
    name.set_hexpand(true);
    row.append(&name);
    row.append(control);
    row
}

/// A number shown as a label that becomes a small text field (the second page of the stack)
/// when clicked. Returns the stack to put in the panel and the field.
pub(super) fn editable(label: &gtk::Label, tip: &str) -> (gtk::Stack, gtk::Entry) {
    let entry = gtk::Entry::new();
    entry.add_css_class("dock-edit");
    entry.set_width_chars(4);
    entry.set_max_width_chars(6);
    gtk::prelude::EditableExt::set_alignment(&entry, 0.5);
    label.set_tooltip_text(Some(tip));
    label.set_cursor_from_name(Some("text"));
    let stack = gtk::Stack::new();
    stack.add_named(label, Some("label"));
    stack.add_named(&entry, Some("entry"));
    stack.set_visible_child_name("label");
    (stack, entry)
}

/// Move a slider only if it is really somewhere else (a slider being dragged is left alone).
pub(super) fn set_if_moved(scale: &gtk::Scale, v: f64) {
    if (scale.value() - v).abs() > 1e-6 {
        scale.set_value(v);
    }
}

impl Inner {
    pub(super) fn connect_controls(self: &Rc<Self>) {
        let weak = Rc::downgrade(self);
        self.ui.size.connect_value_changed(move |s| {
            let Some(me) = weak.upgrade() else { return };
            if me.syncing.get() {
                return;
            }
            me.close_edits(); // the slider is in hand: a field left open would show a stale number
            let p = me.canvas.tool_panel();
            me.canvas.set_brush_size(shown_size(t_to_size(s.value(), p.size_min, p.size_max)).clamp(p.size_min, p.size_max));
        });
        let weak = Rc::downgrade(self);
        self.ui.opacity.connect_value_changed(move |s| {
            let Some(me) = weak.upgrade() else { return };
            if !me.syncing.get() {
                me.close_edits();
                me.canvas.set_opacity((s.value() / 100.0).clamp(0.0, 1.0));
            }
        });
        // Size: pixels, within what the canvas allows. Opacity: percent, 1 to 100.
        self.wire_edit(
            &self.ui.size_stack,
            &self.ui.size_label,
            &self.ui.size_entry,
            |me| me.canvas.tool_panel().size,
            |me, v| {
                let p = me.canvas.tool_panel();
                me.canvas.set_brush_size(v.clamp(p.size_min, p.size_max));
            },
        );
        self.wire_edit(
            &self.ui.opacity_stack,
            &self.ui.opacity_label,
            &self.ui.opacity_entry,
            |me| (me.canvas.tool_panel().opacity * 100.0).round(),
            // Anything typed is clamped to 0..100 % (the canvas keeps a stroke at least barely visible).
            |me, v| me.canvas.set_opacity(v.clamp(0.0, 100.0) / 100.0),
        );
        let canvas = self.canvas.clone();
        self.ui.tool.connect_clicked(move |_| canvas.toggle_tool());
        // Right-click the brush button: the brush editor.
        {
            let weak = Rc::downgrade(self);
            let right = gtk::GestureClick::new();
            right.set_button(gdk::BUTTON_SECONDARY);
            right.connect_pressed(move |g, _, _, _| {
                let Some(me) = weak.upgrade() else { return };
                g.set_state(gtk::EventSequenceState::Claimed);
                me.close_edits();
                me.dismiss_popovers();
                me.brush_open.set(true);
                me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                me.brush_menu.popup(me.beside_dock(me.ui.tool.upcast_ref()));
                me.evaluate();
            });
            self.ui.tool.add_controller(right);
            // Development: `INKU_SHOW=settings` (`settings:debug` with the debug switches), `=effects` (the effect menu) or
            // `=<pen|eraser|blend>[:<page>]`, the brush editor on that tool and page, opens it once the window is up (for screenshots).
            if let Ok(spec) = std::env::var("INKU_SHOW") {
                use inku_brush::tool::Tool;
                let (tool, page) = spec.split_once(':').unwrap_or((spec.as_str(), "tip"));
                let tool = match tool {
                    "eraser" => Tool::Eraser,
                    "blend" => Tool::Blend,
                    _ => Tool::Pen,
                };
                let (settings, effects) = (spec.starts_with("settings"), spec == "effects");
                let (weak, page) = (Rc::downgrade(self), page.to_string());
                glib::timeout_add_local_once(Duration::from_millis(1200), move || {
                    let Some(me) = weak.upgrade() else { return };
                    if settings {
                        return me.ui.settings_btn.emit_clicked();
                    }
                    if effects {
                        let Some(layer) = me.canvas.layers().first().map(|l| l.id) else { return };
                        return crate::effects_ui::open_menu(&me.ui.settings_btn, &me.canvas, layer);
                    }
                    me.canvas.bench_tool(tool, tool.style().default_width);
                    me.brush_open.set(true);
                    me.brush_menu.show_page(&page);
                    me.brush_menu.popup(me.beside_dock(me.ui.tool.upcast_ref()));
                    me.evaluate();
                });
            }
            let weak = Rc::downgrade(self);
            self.brush_menu.connect_closed(move || {
                if let Some(me) = weak.upgrade() {
                    me.brush_open.set(false);
                    me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                    me.canvas.grab_focus(); // the shortcuts work again
                    me.evaluate();
                }
            });
            // Like the layer list: it stays while the pointer is over it or the brush button,
            // and goes a moment after the pointer left both.
            for widget in [self.ui.tool.upcast_ref::<gtk::Widget>(), self.brush_menu.popover().upcast_ref()] {
                let hover = gtk::EventControllerMotion::new();
                let weak = Rc::downgrade(self);
                hover.connect_enter(move |_, _, _| {
                    if let Some(me) = weak.upgrade() {
                        me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                    }
                });
                // No enter/leave counting: the mouse and the pen cross separately (a mouse
                // leaving said nothing about the pen over the editor, and closed it). Whether to
                // close is decided later by asking the device that left where it is.
                let weak = Rc::downgrade(self);
                hover.connect_leave(move |c| {
                    if let Some(me) = weak.upgrade() {
                        me.brush_hover_gen.set(me.brush_hover_gen.get().wrapping_add(1));
                        me.close_brush_later(me.brush_hover_gen.get(), c.current_event_device());
                    }
                });
                widget.add_controller(hover);
            }
        }

        // The colour button opens the wheel, growing out of the button, on the side facing the window.
        let weak = Rc::downgrade(self);
        self.ui.color_btn.connect_clicked(move |b| {
            let Some(me) = weak.upgrade() else { return };
            let side = match me.edge.get() {
                Edge::Right => gtk::PositionType::Left,
                Edge::Left => gtk::PositionType::Right,
            };
            me.dismiss_popovers();
            me.wheel_open.set(true); // keeps the dock out while the wheel is open
            me.colors.open(b, side, None);
            me.evaluate();
        });
        let weak = Rc::downgrade(self);
        self.colors.connect_closed(move || {
            if let Some(me) = weak.upgrade() {
                me.wheel_open.set(false);
                me.evaluate();
            }
        });

        let canvas = self.canvas.clone();
        self.ui.layer_add.connect_clicked(move |_| canvas.add_layer());
        let weak = Rc::downgrade(self);
        self.ui.layers_btn.connect_clicked(move |_| {
            if let Some(me) = weak.upgrade() {
                me.open_layers();
            }
        });
        // Hovering the navigator, layer list, or an individual right-click layer menu keeps
        // the hierarchy open. A short delayed close lets the pointer cross small gaps.
        let hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() { me.layer_hover_enter(); }
        });
        let weak = Rc::downgrade(self);
        hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() { me.layer_hover_leave(); }
        });
        self.ui.layers_btn.add_controller(hover);
        let popover_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        popover_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() { me.layer_hover_enter(); }
        });
        let weak = Rc::downgrade(self);
        popover_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() { me.layer_hover_leave(); }
        });
        self.ui.layers_popover.add_controller(popover_hover);
        // A context menu is intentionally non-modal (otherwise the mouse-button release that
        // opened it can be treated as an outside click). Clicking anywhere else in the layer list
        // dismisses the child menu without dismissing this parent popover. Events in a child
        // context-menu surface do not propagate through this controller.
        let close_child_menus = gtk::GestureClick::new();
        close_child_menus.set_button(0);
        close_child_menus.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        close_child_menus.connect_pressed(move |_, _, _, _| {
            if let Some(me) = weak.upgrade() {
                for row in me.layer_rows.borrow().iter() {
                    if row.menu.is_visible() {
                        row.menu.popdown();
                    }
                }
            }
        });
        self.ui.layers_popover.add_controller(close_child_menus);
        // Right-click opens the layer list with the selected layer's own menu open, as if
        // that row had been right-clicked.
        let right = gtk::GestureClick::new();
        right.set_button(gdk::BUTTON_SECONDARY);
        right.set_propagation_phase(gtk::PropagationPhase::Capture);
        let weak = Rc::downgrade(self);
        right.connect_pressed(move |gesture, _, _, _| {
            gesture.set_state(gtk::EventSequenceState::Claimed);
            if let Some(me) = weak.upgrade() {
                me.open_current_layer_menu();
            }
        });
        self.ui.layers_btn.add_controller(right);
        let weak = Rc::downgrade(self);
        self.ui.layers_popover.connect_closed(move |_| {
            if let Some(me) = weak.upgrade() {
                // A row's menu left "visible" here would come back with the panel, unplaced
                // (an empty square behind it), until something redrew it: close it with the panel.
                me.close_layer_menus();
                me.layers_open.set(false);
                me.layer_hover_count.set(0);
                me.layer_hover_gen.set(me.layer_hover_gen.get().wrapping_add(1));
                me.canvas.grab_focus();
                me.evaluate();
            }
        });

        let weak = Rc::downgrade(self);
        self.ui.settings_btn.connect_clicked(move |_| {
            if let Some(me) = weak.upgrade() {
                me.close_edits();
                if me.ui.settings_popover.is_visible() {
                    me.ui.settings_popover.popdown();
                } else {
                    me.dismiss_popovers();
                    me.settings_open.set(true);
                    me.ui.settings_popover.set_pointing_to(me.beside_dock(me.ui.settings_btn.upcast_ref()).as_ref());
                    me.ui.settings_popover.popup();
                }
                me.evaluate();
            }
        });
        // Right-click does the same as a click.
        let right = gtk::GestureClick::new();
        right.set_button(gdk::BUTTON_SECONDARY);
        right.connect_pressed(|gesture, _, _, _| {
            gesture.set_state(gtk::EventSequenceState::Claimed);
            if let Some(btn) = gesture.widget().and_downcast::<gtk::Button>() {
                btn.emit_clicked();
            }
        });
        self.ui.settings_btn.add_controller(right);
        let weak = Rc::downgrade(self);
        self.ui.settings_popover.connect_closed(move |_| {
            if let Some(me) = weak.upgrade() {
                me.settings_open.set(false);
                me.settings_hovered.set(false);
                me.canvas.grab_focus();
                me.evaluate();
            }
        });
        let settings_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        settings_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.settings_hovered.set(true);
            }
        });
        let weak = Rc::downgrade(self);
        settings_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.settings_hovered.set(false);
            }
        });
        self.ui.settings_popover.add_controller(settings_hover);
        // Treat the settings trigger as part of the panel so clicking it toggles the popup
        // instead of the overlay's outside-click handler dismissing it first.
        let settings_anchor_hover = gtk::EventControllerMotion::new();
        let weak = Rc::downgrade(self);
        settings_anchor_hover.connect_enter(move |_, _, _| {
            if let Some(me) = weak.upgrade() {
                me.settings_btn_hovered.set(true);
            }
        });
        let weak = Rc::downgrade(self);
        settings_anchor_hover.connect_leave(move |_| {
            if let Some(me) = weak.upgrade() {
                me.settings_btn_hovered.set(false);
            }
        });
        self.ui.settings_btn.add_controller(settings_anchor_hover);
        let weak = Rc::downgrade(self);
        self.ui.performance_title.connect_active_notify(move |s| {
            crate::settings::set_performance_in_title(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.performance_overlay.connect_active_notify(move |s| {
            crate::settings::set_performance_overlay(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.version_title.connect_active_notify(move |s| {
            crate::settings::set_show_version_in_title(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.focus_hover.connect_active_notify(move |s| {
            crate::settings::set_focus_on_hover(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
        for (chip, &ratio) in self.ui.window_ratio.iter().zip(crate::settings::WINDOW_RATIOS.iter()) {
            let weak = Rc::downgrade(self);
            chip.connect_toggled(move |b| {
                if b.is_active() {
                    crate::settings::set_window_ratio(ratio);
                    if let Some(me) = weak.upgrade() {
                        me.notify_settings_changed(); // (the window takes the new shape at once)
                    }
                }
            });
        }
        self.ui.paper.connect_changed(crate::settings::set_paper_colour);
        let weak = Rc::downgrade(self);
        self.ui.canvas_size.connect_clicked(move |_| {
            let Some(me) = weak.upgrade() else { return };
            let request = me.canvas_size_request.borrow().clone();
            me.dismiss_popovers(); // (the card is a window of its own: Settings would close anyway)
            if let Some(f) = request {
                f();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.report.connect_clicked(move |_| {
            let Some(me) = weak.upgrade() else { return };
            let request = me.report_request.borrow().clone();
            me.dismiss_popovers();
            if let Some(f) = request {
                f();
            }
        });
        let weak = Rc::downgrade(self);
        self.ui.diagnostic_log.connect_active_notify(move |s| {
            crate::settings::set_diagnostic_log(s.is_active());
            if let Some(me) = weak.upgrade() {
                me.notify_settings_changed();
            }
        });
    }

    pub(super) fn notify_settings_changed(&self) {
        if let Some(callback) = self.settings_changed.borrow().as_ref() {
            callback();
        }
    }

    /// Whether an event happened in a popup over the window (the layer navigator, a row's
    /// context menu, the brush editor or a list it opened) rather than in the window itself.
    /// GTK popovers own separate native surfaces, so pointer counters on the main window are not
    /// a reliable way to decide whether an event is an outside click.
    pub(super) fn is_popup_surface(&self, surface: &gdk::Surface) -> bool {
        self.overlay.native().is_some_and(|window| window.surface().as_ref() != Some(surface))
    }

    /// Close non-modal panels explicitly for clicks outside their native popup surfaces and for
    /// Escape. Layer context menus are non-modal too; clicks in the layer list close the child
    /// menu without closing the parent navigator.
    pub(super) fn dismiss_popovers(self: &Rc<Self>) -> bool {
        let mut was_open = self.ui.layers_popover.is_visible() || self.ui.settings_popover.is_visible();
        if self.brush_menu.popover().is_visible() {
            was_open = true;
            self.brush_menu.popover().popdown();
        }
        for row in self.layer_rows.borrow().iter() {
            if row.menu.is_visible() {
                was_open = true;
                row.menu.popdown();
            }
        }
        if self.ui.layers_popover.is_visible() {
            self.ui.layers_popover.popdown();
        }
        if self.ui.settings_popover.is_visible() {
            self.ui.settings_popover.popdown();
        }
        self.layers_open.set(false);
        self.settings_open.set(false);
        self.layer_hover_count.set(0);
        self.settings_hovered.set(false);
        self.layer_hover_gen.set(self.layer_hover_gen.get().wrapping_add(1));
        if was_open {
            self.canvas.grab_focus();
            self.evaluate();
        }
        was_open
    }

    /// The brush editor closes `POPUP_CLOSE_MS` after `device` (the mouse or the pen) left it
    /// and the brush button, unless the pointer came back meanwhile (`generation` moved on).
    /// Postponed while that device still holds a button (a slider dragged out of the panel), is
    /// over a popup (the editor, or a list it opened) or the brush button, or is a pen lifted out
    /// of range: putting the pen down a moment must not close the editor (it closes once the pen
    /// comes back elsewhere, or on a click outside).
    pub(super) fn close_brush_later(self: &Rc<Self>, generation: u64, device: Option<gdk::Device>) {
        let weak = Rc::downgrade(self);
        glib::timeout_add_local_once(Duration::from_millis(POPUP_CLOSE_MS), move || {
            let Some(me) = weak.upgrade() else { return };
            if me.brush_hover_gen.get() != generation || !me.brush_menu.popover().is_visible() {
                return;
            }
            let Some(device) = device.or_else(|| me.overlay.display().default_seat().and_then(|seat| seat.pointer())) else {
                me.brush_menu.popover().popdown();
                return;
            };
            let held = device.modifier_state().intersects(
                gdk::ModifierType::BUTTON1_MASK | gdk::ModifierType::BUTTON2_MASK | gdk::ModifierType::BUTTON3_MASK,
            );
            let pen = device.source() == gdk::InputSource::Pen;
            let stay = held
                || match device.surface_at_position() {
                    (None, _, _) => pen, // a pen out of range: wait for it to come back
                    (Some(surface), x, y) => me.is_popup_surface(&surface) || me.over_brush_button(x, y),
                };
            if stay {
                me.close_brush_later(generation, Some(device));
                return;
            }
            me.brush_menu.popover().popdown();
        });
    }

    /// Whether a point on the window's surface is over the brush button.
    fn over_brush_button(&self, x: f64, y: f64) -> bool {
        let tool = &self.ui.tool;
        let Some(native) = tool.native() else { return false };
        let (tx, ty) = native.surface_transform();
        tool.compute_bounds(&native)
            .is_some_and(|b| b.contains_point(&graphene::Point::new((x - tx) as f32, (y - ty) as f32)))
    }

    /// Where a popover from `anchor` (a widget in the dock) should point so that it opens fully
    /// clear of the dock: a thin rectangle `POPUP_GAP` beyond the dock's inner edge, level with
    /// the anchor, in the anchor's coordinates.
    pub(super) fn beside_dock(&self, anchor: &gtk::Widget) -> Option<gdk::Rectangle> {
        let dock = self.ui.panel.compute_bounds(anchor)?;
        let x = match self.edge.get() {
            Edge::Right => dock.x() - POPUP_GAP,
            Edge::Left => dock.x() + dock.width() + POPUP_GAP,
        };
        Some(gdk::Rectangle::new(x.round() as i32, 0, 1, anchor.height().max(1)))
    }

    /// Show what the canvas says: the one place the widgets are updated from the model.
    pub(super) fn sync(self: &Rc<Self>) {
        let p = self.canvas.tool_panel();
        self.syncing.set(true);
        // External model notifications arrive during a native Scale drag too. Writing the model
        // value back here steals the thumb from the pointer (and is especially visible on the
        // logarithmic size control). Let the active pointer interaction finish first.
        if !self.held.get() {
            set_if_moved(&self.ui.size, size_to_t(p.size, p.size_min, p.size_max));
            set_if_moved(&self.ui.opacity, (p.opacity * 100.0).round());
        }
        self.syncing.set(false);

        self.ui.size_label.set_text(&shown_size(p.size).to_string());
        self.ui.opacity_label.set_text(&format!("{}%", (p.opacity * 100.0).round() as i64));
        let (shape, name) = if p.transform {
            (icon::TRANSFORM, "Transform")
        } else if p.picking {
            (icon::PICKER, "Picker")
        } else if p.lasso {
            (icon::LASSO, "Lasso")
        } else {
            (crate::brushmenu::tool_icon(p.tool), p.tool.label())
        };
        self.ui.tool_icon.set_shape(shape);
        self.ui.tool_label.set_text(name);
        // The sliders always edit the selected drawing tool: with the lasso, picker or transform
        // out they set it up for when it is back (nothing is locked).
        (self.ui.color_redraw)();
        self.colors.sync();
        self.ui.navigator_preview.queue_draw();
        if self.layers_open.get() {
            self.refresh_layers();
        }
    }

    /// Click the number to type a new one. Enter, or clicking anywhere else, applies it when it
    /// is a number (math works; a leading `*`, `/` or `+` works on the current value; the result
    /// is clamped to what the control allows). Esc keeps the old value. Not a number: the field
    /// turns red and waits.
    ///
    /// Made so that it cannot get stuck: the field opens when the click is *over* (a press can be
    /// followed by a focus change from the click itself), asks for the keyboard again once if it
    /// did not get it and closes by itself if it still has not got it after a moment, and any
    /// slider press or move closes it.
    pub(super) fn wire_edit(
        self: &Rc<Self>,
        stack: &gtk::Stack,
        label: &gtk::Label,
        entry: &gtk::Entry,
        current: fn(&Inner) -> f64,
        apply: fn(&Inner, f64),
    ) {
        // The field has really had the keyboard since it opened.
        let armed = Rc::new(Cell::new(false));

        let click = gtk::GestureClick::new();
        click.set_button(gdk::BUTTON_PRIMARY);
        {
            let (weak, stack, label, entry, armed) =
                (Rc::downgrade(self), stack.clone(), label.clone(), entry.clone(), armed.clone());
            click.connect_released(move |_, _, _, _| {
                let Some(me) = weak.upgrade() else { return };
                if me.editing.get() {
                    me.canvas.grab_focus(); // the field that is open applies what was typed
                    me.close_edits();
                }
                let generation = me.edit_gen.get() + 1;
                me.edit_gen.set(generation);
                me.editing.set(true);
                armed.set(false);
                entry.remove_css_class("error");
                entry.set_text(label.text().trim_end_matches('%'));
                stack.set_visible_child_name("entry");
                entry.grab_focus();
                entry.select_region(0, -1);
                me.evaluate();
                // The focus may not have landed yet: ask again once the click is over...
                {
                    let (weak, entry, armed) = (weak.clone(), entry.clone(), armed.clone());
                    glib::idle_add_local_once(move || {
                        let Some(me) = weak.upgrade() else { return };
                        if me.edit_gen.get() == generation && me.editing.get() && !armed.get() {
                            entry.grab_focus();
                            entry.select_region(0, -1);
                        }
                    });
                }
                // ...and if it never does, do not leave a dead field in the dock.
                let weak = weak.clone();
                let armed = armed.clone();
                glib::timeout_add_local_once(Duration::from_millis(700), move || {
                    let Some(me) = weak.upgrade() else { return };
                    if me.edit_gen.get() == generation && me.editing.get() && !armed.get() {
                        me.close_edits();
                    }
                });
            });
        }
        label.add_controller(click);

        // The typed text as a value: false if it is not a number.
        fn take(
            me: &Rc<Inner>,
            e: &gtk::Entry,
            current: fn(&Inner) -> f64,
            apply: fn(&Inner, f64),
        ) -> bool {
            let text = e.text();
            let text = text.trim().trim_end_matches('%').trim();
            match calc::eval_from(text, current(me)).filter(|v| v.is_finite()) {
                Some(v) => {
                    apply(me, v);
                    me.sync(); // shows the value that was really set (it may have been clamped)
                    true
                }
                None => false,
            }
        }

        {
            let weak = Rc::downgrade(self);
            entry.connect_activate(move |e| {
                let Some(me) = weak.upgrade() else { return };
                if take(&me, e, current, apply) {
                    me.close_edits();
                } else {
                    e.add_css_class("error"); // not a number: stay, and say so
                }
            });
        }
        entry.connect_changed(|e| e.remove_css_class("error"));

        let keys = gtk::EventControllerKey::new();
        keys.set_propagation_phase(gtk::PropagationPhase::Capture);
        {
            let weak = Rc::downgrade(self);
            keys.connect_key_pressed(move |_, key, _, _| {
                if key == gdk::Key::Escape {
                    if let Some(me) = weak.upgrade() {
                        me.close_edits(); // (the old value stays)
                    }
                    glib::Propagation::Stop
                } else {
                    glib::Propagation::Proceed
                }
            });
        }
        entry.add_controller(keys);

        // Clicking elsewhere keeps what was typed, if it is a number.
        let focus = gtk::EventControllerFocus::new();
        {
            let armed = armed.clone();
            focus.connect_enter(move |_| armed.set(true));
        }
        {
            let (weak, entry) = (Rc::downgrade(self), entry.clone());
            focus.connect_leave(move |_| {
                let Some(me) = weak.upgrade() else { return };
                if me.editing.get() && armed.get() {
                    take(&me, &entry, current, apply);
                    me.close_edits();
                }
            });
        }
        entry.add_controller(focus);
    }

    /// Close whichever number field is open (without applying it) and give the keyboard back to
    /// the canvas. Safe to call at any time, any number of times.
    pub(super) fn close_edits(self: &Rc<Self>) {
        if !self.editing.replace(false) {
            return;
        }
        self.ui.size_stack.set_visible_child_name("label");
        self.ui.opacity_stack.set_visible_child_name("label");
        self.canvas.grab_focus();
        self.evaluate();
    }
}
