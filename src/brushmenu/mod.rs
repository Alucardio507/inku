//! The brush editor: right-click the brush button in the dock.
//!
//! A popover for the tool in hand (the pen, the eraser or the Blend tool): a live preview of the
//! brush on top (a short stroke drawn by the real engines, `brush::preview`), the preset library
//! (`presets`), and the settings on four pages:
//!   * `tip`       the footprint: shape or image, roundness, hardness, aspect, direction, spacing,
//!                 paper grain
//!   * `paint`     how paint lands: blend mode, flow, wet ink and the wet paint's settings
//!   * `dynamics`  what follows the pen: each target (size, opacity...) with its sensors and the
//!                 curve each one goes through (`curve`)
//!   * `stroke`    how the stroke follows the pen: smooth curves, the stabiliser
//!
//! Every control changes the preset through one `Edit` callback, which stores it, hands it to the
//! canvas and shows it on every page again. Rows that do not apply are dimmed, never hidden:
//! hiding resized the panel under the pointer (it is centred on the brush button), which then
//! counted as leaving it and closed it. The pages are equally tall for the same reason. Options
//! are remembered between sessions; "Reset" brings the tool back to its defaults.

mod curve;
mod dynamics;
mod paint;
mod presets;
mod stroke;
mod tip;
mod widgets;

use crate::brush::preset::BrushPreset;
use crate::canvas::InkCanvas;
use crate::tool::Tool;
use gtk4 as gtk;
use gtk::{cairo, gdk, prelude::*};
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// How a page changes the preset: `edit(&|o| o.tip.roundness = v)`.
pub(super) type Edit = Rc<dyn Fn(&dyn Fn(&mut BrushPreset))>;

/// What a page needs to know besides the preset.
#[derive(Clone, Copy)]
pub(super) struct Ctx {
    pub tool: Tool,
    /// The smallest and largest size the tool has by itself (fractions of its biggest size).
    pub default_range: (f64, f64),
    /// The tool's own pressure gamma for size (`Curve::Default` of the size target).
    pub gamma: f64,
}

/// Side margin of the editor's parts within its (narrower) padding (px).
const SIDE: i32 = 10;

/// Room the editor's own parts and its margins take from the window's height (px).
const CHROME: i32 = 230;

/// The pages, in the switcher's order: name, title.
const PAGES: [(&str, &str); 4] = [("tip", "Tip"), ("paint", "Paint"), ("dynamics", "Dynamics"), ("stroke", "Stroke")];

/// Editor styles (loaded with the dock's, after them).
pub const CSS: &str = "
.ink-brush-body.ink-editor {
    padding-left: 6px;
    padding-right: 6px;
}
.ink-brush-body label.ink-section {
    font-size: 11px;
    font-weight: 600;
    opacity: 0.55;
    margin-top: 2px;
}
.ink-brush-body .ink-pages button {
    font-size: 12px;
    padding: 0 6px;
}
.ink-brush-body button.ink-shape {
    padding: 4px 2px 2px 2px;
    min-height: 0;
    border-radius: 10px;
}
.ink-brush-body button.ink-shape label {
    font-size: 10px;
    font-weight: 500;
}
.ink-brush-body button.ink-shape:checked, .ink-brush-body button.ink-chip:checked {
    background: alpha(#4c9aff, 0.85);
    color: #14161a;
}
.ink-brush-body button.ink-chip.ink-on {
    color: #7db6ff;
    font-weight: 700;
}
.ink-brush-body button.ink-chip.ink-on:checked {
    color: #14161a;
}
.ink-brush-body button.ink-chip {
    padding: 0 8px;
    font-size: 11px;
    min-height: 24px;
    border-radius: 8px;
}
.ink-brush-body button.ink-preset {
    padding: 0 10px;
}
.ink-preset-list {
    padding: 10px;
}
.ink-preset-list button {
    min-height: 26px;
    padding: 0 10px;
    border-radius: 8px;
}
.ink-preset-list button:checked {
    background: #4c9aff;
    color: #14161a;
}
";

pub struct BrushMenu {
    popover: gtk::Popover,
    canvas: InkCanvas,
    /// The tool being edited, its options, and what the pages need besides (`Ctx`).
    tool: Cell<Tool>,
    opts: Cell<BrushPreset>,
    ctx: Cell<Ctx>,
    /// The widgets are being set from `opts` (their change handlers must not write back).
    syncing: Cell<bool>,
    title: gtk::Label,
    preview: gtk::DrawingArea,
    /// The last preview drawn, and what it was drawn for.
    preview_cache: RefCell<Option<((Tool, BrushPreset, i32, i32), cairo::ImageSurface)>>,
    pages: Vec<gtk::ToggleButton>,
    stack: gtk::Stack,
    /// The pages scroll when the window is too short for them.
    scroller: gtk::ScrolledWindow,
    tip: Rc<tip::TipPage>,
    paint: Rc<paint::PaintPage>,
    dynamics: Rc<dynamics::DynamicsPage>,
    stroke: Rc<stroke::StrokePage>,
    presets: Rc<presets::Presets>,
}

impl BrushMenu {
    /// The menu, attached to `parent` (the dock's brush button).
    pub fn new(canvas: &InkCanvas, parent: &gtk::Button) -> Rc<BrushMenu> {
        Rc::new_cyclic(|weak: &std::rc::Weak<BrushMenu>| {
            let edit: Edit = {
                let weak = weak.clone();
                Rc::new(move |change: &dyn Fn(&mut BrushPreset)| {
                    if let Some(me) = weak.upgrade() {
                        me.edit(change);
                    }
                })
            };
            let title = gtk::Label::new(None);
            title.set_xalign(0.0);
            title.add_css_class("brush-title");
            let presets = presets::Presets::new(edit.clone());
            let reset = gtk::Button::with_label("Reset");
            reset.set_focusable(false);
            reset.set_tooltip_text(Some("Back to the tool's own brush."));
            let head = gtk::Box::new(gtk::Orientation::Horizontal, 8);
            head.append(&title);
            head.append(&presets.button);
            head.append(&reset);
            presets.button.set_hexpand(true);

            let preview = gtk::DrawingArea::new();
            preview.set_content_width(300);
            preview.set_content_height(64);
            preview.set_hexpand(true);

            let switcher = gtk::Box::new(gtk::Orientation::Horizontal, 0);
            switcher.add_css_class("ink-segmented");
            switcher.add_css_class("ink-pages");
            switcher.set_homogeneous(true);
            let mut pages: Vec<gtk::ToggleButton> = Vec::new();
            for (_, label) in PAGES {
                let b = gtk::ToggleButton::with_label(label);
                b.set_focusable(false);
                if let Some(first) = pages.first() {
                    b.set_group(Some(first));
                }
                switcher.append(&b);
                pages.push(b);
            }

            let tip = tip::TipPage::new(edit.clone());
            let paint = paint::PaintPage::new(edit.clone());
            let dynamics = dynamics::DynamicsPage::new(edit.clone());
            let stroke = stroke::StrokePage::new(edit.clone());
            let stack = gtk::Stack::new();
            stack.set_vhomogeneous(true);
            stack.set_hhomogeneous(true);
            stack.set_transition_type(gtk::StackTransitionType::None);
            for ((name, _), page) in PAGES.iter().zip([&tip.root, &paint.root, &dynamics.root, &stroke.root]) {
                stack.add_named(page, Some(name));
            }

            let scroller = gtk::ScrolledWindow::new();
            scroller.set_hscrollbar_policy(gtk::PolicyType::Never);
            scroller.set_vscrollbar_policy(gtk::PolicyType::Never); // (see `popup`)
            scroller.set_propagate_natural_height(true);
            scroller.set_propagate_natural_width(true);
            scroller.set_overlay_scrolling(false); // (an overlay indicator covered the values at the right)
            scroller.set_child(Some(&stack));

            // The pages' side margins are inside the scroller, so what a row draws past its edge
            // (a slider's end labels) is not clipped; the rest has the same margins outside.
            for w in [head.upcast_ref::<gtk::Widget>(), preview.upcast_ref(), switcher.upcast_ref(), stack.upcast_ref()] {
                w.set_margin_start(SIDE);
                w.set_margin_end(SIDE);
            }
            let body = gtk::Box::new(gtk::Orientation::Vertical, 10);
            body.add_css_class("ink-brush-body");
            body.add_css_class("ink-editor");
            body.append(&head);
            body.append(&preview);
            body.append(&switcher);
            body.append(&scroller);
            body.set_size_request(320, -1);

            let popover = gtk::Popover::new();
            popover.set_parent(parent);
            popover.set_position(gtk::PositionType::Left); // the dock is on the right edge
            popover.set_has_arrow(false);
            // Like the layer list: not modal, never takes the keyboard (every shortcut keeps
            // working), and the dock closes it (pointer gone a moment, a click elsewhere, Escape).
            popover.set_autohide(false);
            popover.set_cascade_popdown(false);
            popover.add_css_class("ink-brush");
            popover.set_child(Some(&body));

            let tool = Tool::Pen;
            let me = BrushMenu {
                popover,
                canvas: canvas.clone(),
                tool: Cell::new(tool),
                opts: Cell::new(BrushPreset::default()),
                ctx: Cell::new(Ctx { tool, default_range: (0.05, 1.0), gamma: tool.style().gamma }),
                syncing: Cell::new(false),
                title,
                preview,
                preview_cache: RefCell::new(None),
                pages,
                stack,
                scroller,
                tip,
                paint,
                dynamics,
                stroke,
                presets,
            };
            me.wire(weak.clone(), &reset);
            me
        })
    }

    fn wire(&self, weak: std::rc::Weak<BrushMenu>, reset: &gtk::Button) {
        self.preview.set_draw_func({
            let weak = weak.clone();
            move |_, cr, w, h| {
                if let Some(me) = weak.upgrade() {
                    me.draw_preview(cr, w, h);
                }
            }
        });
        for (button, (name, _)) in self.pages.iter().zip(PAGES) {
            let weak = weak.clone();
            button.connect_toggled(move |b| {
                if b.is_active() {
                    if let Some(me) = weak.upgrade() {
                        me.stack.set_visible_child_name(name);
                    }
                }
            });
        }
        self.pages[0].set_active(true);
        self.popover.connect_closed({
            let weak = weak.clone();
            move |_| {
                if let Some(me) = weak.upgrade() {
                    me.paint.close_lists();
                    me.presets.close_lists();
                }
            }
        });
        // A click anywhere else in the editor closes an open list (the lists do not grab, so
        // nothing else would). Their own buttons toggle them.
        {
            let press = gtk::GestureClick::new();
            press.set_propagation_phase(gtk::PropagationPhase::Capture);
            let weak = weak.clone();
            press.connect_pressed(move |g, _, x, y| {
                let Some(me) = weak.upgrade() else { return };
                let Some(body) = g.widget() else { return };
                let Some(hit) = body.pick(x, y, gtk::PickFlags::DEFAULT) else { return };
                me.paint.close_lists_unless(&hit);
                me.presets.close_lists_unless(&hit);
            });
            if let Some(body) = self.popover.child() {
                body.add_controller(press);
            }
        }
        reset.connect_clicked(move |_| {
            if let Some(me) = weak.upgrade() {
                let defaults = crate::tool::default_settings();
                let brush = defaults[me.tool.get().index()].brush;
                me.edit(&|o| *o = brush);
            }
        });
    }

    /// Open the editor on the tool in hand, pointing at `at` (in the parent button's
    /// coordinates) when given.
    pub fn popup(&self, at: Option<gdk::Rectangle>) {
        let st = self.canvas.brush_editor_state();
        self.tool.set(st.tool);
        self.opts.set(st.opts);
        self.ctx.set(Ctx { tool: st.tool, default_range: st.default_size_range, gamma: st.tool.style().gamma });
        self.presets.set_tool(st.tool);
        self.show_options();
        // The pages get what the window has left below the header, preview and switcher (they
        // scroll beyond that; all pages are as tall as the tallest, so switching never resizes).
        // A scrollbar only when they do not fit, and then one that keeps its own room: one that
        // comes and goes with the pointer (or the size) would cover the values at the right or
        // squeeze the rows sideways.
        let window = self.canvas.root().map_or(0, |r| r.height());
        let room = if window > 0 { (window - CHROME).max(200) } else { i32::MAX };
        let (_, tall, _, _) = self.stack.measure(gtk::Orientation::Vertical, -1);
        self.scroller.set_max_content_height(if room == i32::MAX { -1 } else { room });
        self.scroller.set_vscrollbar_policy(if tall > room { gtk::PolicyType::Always } else { gtk::PolicyType::Never });
        self.popover.set_pointing_to(at.as_ref());
        self.popover.popup();
    }

    /// Show the page called `name` (`PAGES`).
    pub fn show_page(&self, name: &str) {
        if let Some(i) = PAGES.iter().position(|(n, _)| *n == name) {
            self.pages[i].set_active(true);
        }
    }

    /// The popover itself (the dock watches the pointer over it and closes it).
    pub fn popover(&self) -> &gtk::Popover {
        &self.popover
    }

    /// `f` is called when the menu closes.
    pub fn connect_closed(&self, f: impl Fn() + 'static) {
        self.popover.connect_closed(move |_| f());
    }

    fn edit(&self, change: &dyn Fn(&mut BrushPreset)) {
        if self.syncing.get() {
            return;
        }
        let mut o = self.opts.get();
        change(&mut o);
        let o = o.sanitized();
        if o == self.opts.get() {
            return;
        }
        self.opts.set(o);
        self.canvas.set_brush_options(self.tool.get(), o);
        self.show_options();
    }

    /// Set every control from the options.
    fn show_options(&self) {
        self.syncing.set(true);
        let (o, ctx) = (self.opts.get(), self.ctx.get());
        self.title.set_text(ctx.tool.label());
        self.tip.show(&o, &ctx);
        self.paint.show(&o, &ctx);
        self.dynamics.show(&o, &ctx);
        self.stroke.show(&o, &ctx);
        self.presets.show(&o);
        self.preview.queue_draw();
        self.syncing.set(false);
    }

    /// The brush drawing a short stroke (see `brush::preview`), over a checkerboard where the
    /// eraser takes everything away.
    fn draw_preview(&self, cr: &cairo::Context, w: i32, h: i32) {
        let key = (self.tool.get(), self.opts.get(), w, h);
        let mut cache = self.preview_cache.borrow_mut();
        if cache.as_ref().is_none_or(|(k, _)| *k != key) {
            let px = crate::brush::preview::render(key.0, &key.1, w, h, (h as f64 * 0.42).round());
            let Ok(mut surface) = cairo::ImageSurface::create(cairo::Format::ARgb32, w, h) else { return };
            let stride = surface.stride() as usize;
            if let Ok(mut data) = surface.data() {
                for y in 0..h as usize {
                    for x in 0..w as usize {
                        let [r, g, b, a] = px[y * w as usize + x].to_ne_bytes();
                        let argb = (a as u32) << 24 | (r as u32) << 16 | (g as u32) << 8 | b as u32;
                        let at = y * stride + x * 4;
                        data[at..at + 4].copy_from_slice(&argb.to_ne_bytes());
                    }
                }
            }
            surface.mark_dirty();
            *cache = Some((key, surface));
        }
        let Some((_, surface)) = cache.as_ref() else { return };
        let radius = 10.0;
        let (wf, hf) = (w as f64, h as f64);
        cr.new_sub_path();
        cr.arc(wf - radius, radius, radius, -std::f64::consts::FRAC_PI_2, 0.0);
        cr.arc(wf - radius, hf - radius, radius, 0.0, std::f64::consts::FRAC_PI_2);
        cr.arc(radius, hf - radius, radius, std::f64::consts::FRAC_PI_2, std::f64::consts::PI);
        cr.arc(radius, radius, radius, std::f64::consts::PI, 1.5 * std::f64::consts::PI);
        cr.close_path();
        cr.clip();
        // The checkerboard shows through what the eraser took away.
        let cell = 8.0;
        for j in 0..(h / 8 + 1) {
            for i in 0..(w / 8 + 1) {
                let light = (i + j) % 2 == 0;
                cr.set_source_rgb(if light { 0.78 } else { 0.62 }, if light { 0.78 } else { 0.62 }, if light { 0.80 } else { 0.64 });
                cr.rectangle(i as f64 * cell, j as f64 * cell, cell, cell);
                let _ = cr.fill();
            }
        }
        let _ = cr.set_source_surface(surface, 0.0, 0.0);
        let _ = cr.paint();
    }
}
