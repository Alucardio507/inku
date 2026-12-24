//! The performance overlay: a small translucent panel over the canvas, switched on in Settings.
//!
//! It exists to measure changes while developing the engine, so it shows more than the title
//! bar can, laid out to be read at a glance:
//!   * a header: the frame rate in large type, coloured against the screen's refresh budget, the
//!     share of slow frames, and a verdict (smooth / uneven / jank / idle) from the p99 frame;
//!   * a frame-time graph, one bar per presented frame: the solid part of a bar is the canvas's
//!     CPU draw time, the faint rest is the remaining interval; budget and 2× budget lines;
//!   * percentiles instead of averages (the 99th-percentile frame is what a pen stroke *feels*
//!     like) and the 1% low;
//!   * per section (CPU, GPU, I/O, mip, memory) what each part costs, with a meter against the
//!     frame budget where a cost competes for it;
//!   * a warning line, only while something went wrong in the last window (tiles with no picture,
//!     frames drawn from the CPU fallback, mips reduced on the CPU, verification mismatches).
//!
//! The panel never takes input (`can_target(false)`), and while it is hidden nothing here runs
//! except one cheap timer tick that returns at once. The counters it reads live in `perf.rs`
//! and are always on, so switching the panel on does not change what is being measured. While
//! shown it touches a widget only when what it shows changed, so an idle window stays idle.

use inku_diag::perf::{self, Totals};
use gtk::subclass::prelude::*;
use gtk::{gdk, glib, graphene};
use gtk::prelude::*;
use gtk4 as gtk;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Rates are measured over windows of this length: short enough to follow a stroke, long
/// enough not to flicker.
const WINDOW_US: i64 = 500_000;
/// Video memory is read from /proc (several small files), so not every tick.
const VRAM_EVERY_US: i64 = 2_000_000;
const GRAPH_W: i32 = 296;
const GRAPH_H: i32 = 72;

// The three grades, shared by the text (CSS classes) and the graph and meters (cairo, `Raster`).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Grade {
    Good,
    Warn,
    Bad,
}

impl Grade {
    /// A frame of `ms` against a budget of `budget` ms (the thresholds the graph colours by).
    fn frame(ms: f64, budget: f64) -> Grade {
        if ms <= budget * 1.25 {
            Grade::Good
        } else if ms <= budget * 2.2 {
            Grade::Warn
        } else {
            Grade::Bad
        }
    }

    /// A share of the frame budget spent on one part of the work.
    fn share(frac: f64) -> Grade {
        if frac < 0.5 {
            Grade::Good
        } else if frac < 0.9 {
            Grade::Warn
        } else {
            Grade::Bad
        }
    }

    fn class(self) -> &'static str {
        match self {
            Grade::Good => "good",
            Grade::Warn => "warn",
            Grade::Bad => "bad",
        }
    }

    fn rgb(self) -> crate::theme::Rgb {
        let theme = crate::theme::now();
        match self {
            Grade::Good => theme.good,
            Grade::Warn => theme.caution,
            Grade::Bad => theme.danger,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Rates {
    submits_per_s: f64,
    wait_ms_per_submit: f64,
    readback_kb_per_s: f64,
    upload_kb_per_s: f64,
    tile_uploads_per_s: f64,
    mip_tiles_per_s: f64,
    mip_ms_per_tile: f64,
    tex_per_s: f64,
    tex_kb_per_s: f64,
    input_per_s: f64,
    composites_per_s: f64,
    composite_wait_ms: f64,
    // Trouble in the window (counts, not rates): shown only when non-zero.
    hole_frames: u64,
    hole_tiles: u64,
    cpu_pictures: u64,
    mip_cpu_tiles: u64,
    verify_mismatches: u64,
    frame_tiles_wrong: u64,
}

fn rates_between(old: &Totals, new: &Totals, dt_s: f64) -> Rates {
    let n = |a: u64, b: u64| b.saturating_sub(a);
    let d = |a: u64, b: u64| n(a, b) as f64;
    let submits = d(old.gpu_submits, new.gpu_submits);
    let mip_tiles = d(old.mip_tiles, new.mip_tiles);
    let composites = d(old.composites, new.composites);
    Rates {
        submits_per_s: submits / dt_s,
        wait_ms_per_submit: if submits > 0.0 { d(old.gpu_wait_us, new.gpu_wait_us) / submits / 1000.0 } else { 0.0 },
        readback_kb_per_s: d(old.gpu_readback_bytes, new.gpu_readback_bytes) / 1024.0 / dt_s,
        upload_kb_per_s: d(old.gpu_upload_bytes, new.gpu_upload_bytes) / 1024.0 / dt_s,
        tile_uploads_per_s: d(old.gpu_tile_uploads, new.gpu_tile_uploads) / dt_s,
        mip_tiles_per_s: mip_tiles / dt_s,
        mip_ms_per_tile: if mip_tiles > 0.0 { d(old.mip_us, new.mip_us) / mip_tiles / 1000.0 } else { 0.0 },
        tex_per_s: d(old.tex_uploads, new.tex_uploads) / dt_s,
        tex_kb_per_s: d(old.tex_bytes, new.tex_bytes) / 1024.0 / dt_s,
        input_per_s: d(old.input_events, new.input_events) / dt_s,
        composites_per_s: composites / dt_s,
        composite_wait_ms: if composites > 0.0 { d(old.composite_wait_us, new.composite_wait_us) / composites / 1000.0 } else { 0.0 },
        hole_frames: n(old.hole_frames, new.hole_frames),
        hole_tiles: n(old.hole_tiles, new.hole_tiles),
        cpu_pictures: n(old.cpu_pictures, new.cpu_pictures),
        mip_cpu_tiles: n(old.mip_cpu_tiles, new.mip_cpu_tiles),
        verify_mismatches: n(old.verify_mismatches, new.verify_mismatches),
        frame_tiles_wrong: n(old.frame_tiles_wrong, new.frame_tiles_wrong),
    }
}

// ---- formatting ----------------------------------------------------------------------------

/// Milliseconds with as many decimals as are worth reading.
fn ms(v: f64) -> String {
    if v < 1.0 {
        format!("{v:.2}")
    } else if v < 100.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.0}")
    }
}

/// A transfer rate given in KB/s.
fn kbps(kb: f64) -> String {
    if kb < 0.5 {
        "0 B/s".to_string()
    } else if kb < 1024.0 {
        format!("{kb:.0} KB/s")
    } else {
        format!("{:.1} MB/s", kb / 1024.0)
    }
}

/// A unit or a key, set back from the numbers.
fn dim(s: &str) -> String {
    format!("<span foreground=\"{}\">{s}</span>", crate::theme::hex(crate::theme::now().dim))
}

/// `value unit`, the unit dimmed.
fn num(value: &str, unit: &str) -> String {
    format!("{value}<span alpha=\"90%\" size=\"small\"> {unit}</span>")
}

/// `n thing` or `n things`.
fn count(n: u64, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The warnings worth a line, joined; empty when the window was clean.
fn trouble(r: &Rates) -> String {
    let mut out = Vec::new();
    if r.hole_frames > 0 {
        out.push(format!("{} with holes ({})", count(r.hole_frames, "frame", "frames"), count(r.hole_tiles, "tile", "tiles")));
    }
    if r.cpu_pictures > 0 {
        out.push(format!("{} from the CPU picture", count(r.cpu_pictures, "frame", "frames")));
    }
    if r.mip_cpu_tiles > 0 {
        out.push(format!("{} on the CPU", count(r.mip_cpu_tiles, "mip tile", "mip tiles")));
    }
    if r.verify_mismatches > 0 {
        out.push(format!("{} differ from the document", count(r.verify_mismatches, "stroke pixel", "stroke pixels")));
    }
    if r.frame_tiles_wrong > 0 {
        out.push(format!("{} wrong", count(r.frame_tiles_wrong, "frame tile", "frame tiles")));
    }
    out.join("\n")
}

// ---- small widgets that only redraw on change ----------------------------------------------

/// A label set from markup, touched only when the markup changes.
struct Text {
    label: gtk::Label,
    last: RefCell<String>,
}

impl Text {
    fn new(classes: &[&str]) -> Text {
        let label = gtk::Label::new(None);
        label.set_xalign(0.0);
        label.set_can_target(false);
        for c in classes {
            label.add_css_class(c);
        }
        Text { label, last: RefCell::new(String::new()) }
    }

    fn set(&self, markup: &str) {
        if *self.last.borrow() != markup {
            self.label.set_markup(markup);
            *self.last.borrow_mut() = markup.to_string();
        }
    }
}

/// Swaps a widget's grade class only when the grade changes (None = no grade).
fn set_grade(w: &impl IsA<gtk::Widget>, cache: &Cell<Option<Grade>>, g: Option<Grade>) {
    if cache.get() == g {
        return;
    }
    if let Some(old) = cache.get() {
        w.remove_css_class(old.class());
    }
    if let Some(new) = g {
        w.add_css_class(new.class());
    }
    cache.set(g);
}

/// How a `Raster` draws itself: cairo, `w` x `h` logical pixels.
type RasterDraw = Box<dyn Fn(&gtk::cairo::Context, f64, f64)>;

mod raster_imp {
    use super::*;

    #[derive(Default)]
    pub struct Raster {
        pub size: Cell<(i32, i32)>,
        pub draw: RefCell<Option<RasterDraw>>,
        pub texture: RefCell<Option<gdk::Texture>>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Raster {
        const NAME: &'static str = "InkHudRaster";
        type Type = super::Raster;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for Raster {}

    impl WidgetImpl for Raster {
        fn measure(&self, orientation: gtk::Orientation, _for_size: i32) -> (i32, i32, i32, i32) {
            let (w, h) = self.size.get();
            let v = if orientation == gtk::Orientation::Horizontal { w } else { h };
            (v, v, -1, -1)
        }

        fn snapshot(&self, snap: &gtk::Snapshot) {
            if let Some(tex) = self.texture.borrow().as_ref() {
                let (w, h) = self.size.get();
                snap.append_texture(tex, &graphene::Rect::new(0.0, 0.0, w as f32, h as f32));
            }
        }
    }
}

glib::wrapper! {
    /// A small cairo drawing shown as a texture, rasterised again only by `redraw`. (A
    /// `DrawingArea`'s cairo node is rasterised on the CPU by GSK on every frame the window
    /// draws, and the canvas under the panel draws every frame: at 240 Hz the panel's graph and
    /// meters cost more than the canvas they measure, and frames missed the refresh.)
    pub struct Raster(ObjectSubclass<raster_imp::Raster>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Raster {
    fn new(w: i32, h: i32, draw: impl Fn(&gtk::cairo::Context, f64, f64) + 'static) -> Raster {
        let r: Raster = glib::Object::new();
        r.imp().size.set((w, h));
        *r.imp().draw.borrow_mut() = Some(Box::new(draw));
        r.set_can_target(false);
        r.connect_scale_factor_notify(|r| r.redraw());
        r.redraw();
        r
    }

    /// Draw the picture again (at the widget's scale factor) and show it from the next frame.
    fn redraw(&self) {
        let (w, h) = self.imp().size.get();
        let scale = self.scale_factor().max(1);
        let (pw, ph) = (w * scale, h * scale);
        let Ok(surface) = gtk::cairo::ImageSurface::create(gtk::cairo::Format::ARgb32, pw, ph) else { return };
        if let Ok(cr) = gtk::cairo::Context::new(&surface) {
            cr.scale(scale as f64, scale as f64);
            if let Some(draw) = self.imp().draw.borrow().as_ref() {
                draw(&cr, w as f64, h as f64);
            }
        }
        let Some(tex) = crate::thumb::cairo_texture(surface) else { return };
        *self.imp().texture.borrow_mut() = Some(tex);
        self.queue_draw();
    }
}

/// A thin bar: one cost as a share of the frame budget.
struct Meter {
    area: Raster,
    /// The share, quantised so a tiny change does not redraw.
    frac: Rc<Cell<f32>>,
}

impl Meter {
    fn new() -> Meter {
        let frac = Rc::new(Cell::new(0.0f32));
        let f = frac.clone();
        let area = Raster::new(44, 4, move |cr, w, h| {
            let r = h / 2.0;
            rounded(cr, 0.0, 0.0, w, h, r);
            crate::theme::set_source(cr, crate::theme::now().text, 0.10);
            let _ = cr.fill();
            let frac = f.get() as f64;
            if frac > 0.0 {
                let colour = Grade::share(frac).rgb();
                rounded(cr, 0.0, 0.0, (frac.min(1.0) * w).max(h), h, r);
                crate::theme::set_source(cr, colour, 0.95);
                let _ = cr.fill();
            }
        });
        area.set_valign(gtk::Align::Center);
        Meter { area, frac }
    }

    fn set(&self, frac: f64) {
        let q = ((frac.clamp(0.0, 1.0) * 64.0).round() / 64.0) as f32;
        if self.frac.get() != q {
            self.frac.set(q);
            self.area.redraw();
        }
    }
}

fn rounded(cr: &gtk::cairo::Context, x: f64, y: f64, w: f64, h: f64, r: f64) {
    use std::f64::consts::PI;
    let r = r.min(w / 2.0).min(h / 2.0);
    cr.new_sub_path();
    cr.arc(x + w - r, y + r, r, -PI / 2.0, 0.0);
    cr.arc(x + w - r, y + h - r, r, 0.0, PI / 2.0);
    cr.arc(x + r, y + h - r, r, PI / 2.0, PI);
    cr.arc(x + r, y + r, r, PI, 1.5 * PI);
    cr.close_path();
}

/// One line of a section: its tag (on a section's first line), the text, maybe a meter.
struct Row {
    tag: gtk::Label,
    text: Text,
    meter: Option<Meter>,
}

impl Row {
    fn set_visible(&self, on: bool) {
        self.tag.set_visible(on);
        self.text.label.set_visible(on);
        if let Some(m) = &self.meter {
            m.area.set_visible(on);
        }
    }
}

/// What the graph draws: frame intervals and the CPU draw time of each, and the budget.
#[derive(Default, PartialEq)]
struct GraphData {
    frames: Vec<f32>,
    draws: Vec<f32>,
    budget_ms: f32,
}

/// The graph's scale tops out at four budgets (at least 33 ms), so one huge hitch does not
/// flatten everything else; a bar that reaches the top is clipped.
fn graph_top(budget: f64) -> f64 {
    (budget * 4.0).max(33.4)
}

fn draw_graph(cr: &gtk::cairo::Context, w: f64, h: f64, g: &GraphData) {
    rounded(cr, 0.0, 0.0, w, h, 8.0);
    crate::theme::set_source(cr, crate::theme::now().text, 0.05);
    let _ = cr.fill_preserve();
    cr.clip();

    let budget = (g.budget_ms as f64).max(1.0);
    let top = graph_top(budget);
    let y_of = |ms: f64| h - (ms / top).min(1.0) * h;
    cr.select_font_face("Sans", gtk::cairo::FontSlant::Normal, gtk::cairo::FontWeight::Normal);
    cr.set_font_size(10.0);

    if g.frames.is_empty() {
        let text = "idle · nothing is being painted";
        if let Ok(ext) = cr.text_extents(text) {
            crate::theme::set_source(cr, crate::theme::now().dim, 1.0);
            cr.move_to((w - ext.width()) / 2.0, h / 2.0 + ext.height() / 2.0);
            let _ = cr.show_text(text);
        }
        return;
    }

    let bar = w / perf::HISTORY_LEN as f64;
    let first = perf::HISTORY_LEN.saturating_sub(g.frames.len());
    let gap = if bar >= 2.0 { 0.5 } else { 0.0 };
    for (i, &frame) in g.frames.iter().enumerate() {
        let frame = frame as f64;
        let draw = g.draws.get(i).copied().unwrap_or(0.0) as f64;
        let colour = Grade::frame(frame, budget).rgb();
        let x = (first + i) as f64 * bar;
        let bw = (bar - gap).max(1.0);
        // The whole interval, faint, then the part of it the canvas spent drawing on the CPU.
        let y = y_of(frame);
        crate::theme::set_source(cr, colour, 0.42);
        cr.rectangle(x, y, bw, h - y);
        let _ = cr.fill();
        if draw > 0.0 {
            let yd = y_of(draw.min(frame));
            crate::theme::set_source(cr, colour, 0.95);
            cr.rectangle(x, yd, bw, h - yd);
            let _ = cr.fill();
        }
    }

    // Reference lines: the budget (solid) and twice it (dashed), each with its value.
    for (ms_at, alpha, dash) in [(budget, 0.50, false), (budget * 2.0, 0.22, true)] {
        if ms_at >= top {
            continue;
        }
        let y = (y_of(ms_at)).round() + 0.5;
        crate::theme::set_source(cr, crate::theme::now().text, alpha);
        cr.set_line_width(1.0);
        if dash {
            cr.set_dash(&[3.0, 3.0], 0.0);
        }
        cr.move_to(0.0, y);
        cr.line_to(w, y);
        let _ = cr.stroke();
        cr.set_dash(&[], 0.0);
        let label = format!("{} ms", ms(ms_at));
        if let Ok(ext) = cr.text_extents(&label) {
            let (tx, ty) = (w - ext.width() - 6.0, y - 3.0);
            crate::theme::set_source(cr, crate::theme::now().ground, 0.80);
            rounded(cr, tx - 3.0, ty - ext.height() - 1.5, ext.width() + 6.0, ext.height() + 3.5, 3.0);
            let _ = cr.fill();
            crate::theme::set_source(cr, crate::theme::now().text, (alpha + 0.50).min(1.0));
            cr.move_to(tx, ty);
            let _ = cr.show_text(&label);
        }
    }
}

// ---- the panel ---------------------------------------------------------------------------

/// A stat in the row under the graph: a caption over a value.
struct Tile {
    value: Text,
    grade: Cell<Option<Grade>>,
}

pub struct PerfHud {
    pub widget: gtk::Box,
    fps: Text,
    fps_grade: Cell<Option<Grade>>,
    hz: Text,
    pill: Text,
    pill_grade: Cell<Option<Grade>>,
    frame: Text,
    graph: Raster,
    graph_data: Rc<RefCell<GraphData>>,
    tiles: [Tile; 5],
    cpu_draw: Row,
    cpu_input: Row,
    gpu_name: Row,
    gpu_brush: Row,
    gpu_canvas: Row,
    io_gpu: Row,
    io_tex: Row,
    mip: Row,
    mem: Row,
    warn: Text,
    base: Cell<(i64, Totals)>,
    rates: Cell<Rates>,
    draw_peak: Cell<f64>,
    input_peak: Cell<u64>,
    /// When video memory was last read, and what it was.
    vram: Cell<(Option<i64>, Option<u64>)>,
    /// This window's frames (the GPU and I/O counters below are the whole process's).
    frames: perf::Frames,
}

impl PerfHud {
    pub fn new(frames: perf::Frames) -> Rc<Self> {
        let widget = gtk::Box::new(gtk::Orientation::Vertical, 8);
        widget.add_css_class("ink-perf-hud");
        widget.set_halign(gtk::Align::Start);
        widget.set_valign(gtk::Align::Start);
        widget.set_can_target(false);
        widget.set_can_focus(false);
        widget.set_focusable(false);
        widget.set_visible(false);

        // Header: the rate, large, then what it is measured against; the verdict on the right.
        let header = gtk::Box::new(gtk::Orientation::Horizontal, 8);
        let fps = Text::new(&["hud-fps"]);
        fps.label.set_valign(gtk::Align::Baseline);
        let unit = gtk::Box::new(gtk::Orientation::Vertical, 0);
        unit.set_valign(gtk::Align::Center);
        let fps_unit = Text::new(&["hud-unit"]);
        fps_unit.set("FPS");
        let hz = Text::new(&["hud-dim"]);
        unit.append(&fps_unit.label);
        unit.append(&hz.label);
        let right = gtk::Box::new(gtk::Orientation::Vertical, 3);
        right.set_hexpand(true);
        right.set_halign(gtk::Align::End);
        right.set_valign(gtk::Align::Center);
        let pill = Text::new(&["hud-pill"]);
        pill.label.set_halign(gtk::Align::End);
        let frame = Text::new(&["hud-frame"]);
        frame.label.set_halign(gtk::Align::End);
        frame.label.set_xalign(1.0);
        right.append(&pill.label);
        right.append(&frame.label);
        header.append(&fps.label);
        header.append(&unit);
        header.append(&right);

        // The frame-time graph and its legend.
        let graph_data = Rc::new(RefCell::new(GraphData { budget_ms: 1000.0 / 60.0, ..GraphData::default() }));
        let graph = {
            let data = graph_data.clone();
            Raster::new(GRAPH_W, GRAPH_H, move |cr, w, h| draw_graph(cr, w, h, &data.borrow()))
        };
        let legend = Text::new(&["hud-legend"]);
        let sw = |a: &str| format!("<span alpha=\"{a}\">■</span>");
        legend.set(&format!("{} cpu draw   {} frame interval   {}", sw("95%"), sw("42%"), dim("per frame, newest right")));

        // Percentiles.
        let stats = gtk::Box::new(gtk::Orientation::Horizontal, 0);
        stats.set_homogeneous(true);
        stats.add_css_class("hud-stats");
        let tiles = ["AVG", "P95", "P99", "1% LOW", "MAX"].map(|caption| {
            let col = gtk::Box::new(gtk::Orientation::Vertical, 1);
            let cap = Text::new(&["hud-caption"]);
            cap.set(caption);
            let value = Text::new(&["hud-tile-value"]);
            col.append(&cap.label);
            col.append(&value.label);
            stats.append(&col);
            Tile { value, grade: Cell::new(None) }
        });

        // Sections: a tag column, the numbers, and a budget meter where it means something.
        let grid = gtk::Grid::new();
        grid.set_column_spacing(10);
        grid.set_row_spacing(3);
        let mut next_row = 0;
        let mut row = |tag: &str, meter: bool, section_start: bool| -> Row {
            let tag_label = gtk::Label::new(Some(tag));
            tag_label.add_css_class("hud-tag");
            tag_label.set_xalign(0.0);
            tag_label.set_valign(gtk::Align::Baseline);
            let text = Text::new(&["hud-value"]);
            text.label.set_hexpand(true);
            text.label.set_ellipsize(gtk::pango::EllipsizeMode::End);
            text.label.set_max_width_chars(34);
            text.label.set_valign(gtk::Align::Baseline);
            let meter = meter.then(Meter::new);
            if section_start && next_row > 0 {
                tag_label.set_margin_top(6);
                text.label.set_margin_top(6);
                if let Some(m) = &meter {
                    m.area.set_margin_top(6);
                }
            }
            grid.attach(&tag_label, 0, next_row, 1, 1);
            grid.attach(&text.label, 1, next_row, 1, 1);
            if let Some(m) = &meter {
                grid.attach(&m.area, 2, next_row, 1, 1);
            }
            next_row += 1;
            Row { tag: tag_label, text, meter }
        };
        let cpu_draw = row("CPU", true, true);
        let cpu_input = row("", true, false);
        let gpu_name = row("GPU", false, true);
        let gpu_brush = row("", true, false);
        let gpu_canvas = row("", true, false);
        let io_gpu = row("I/O", false, true);
        let io_tex = row("", false, false);
        let mip = row("MIP", false, true);
        let mem = row("MEM", false, true);

        let warn = Text::new(&["hud-warn"]);
        warn.label.set_wrap(true);
        warn.label.set_visible(false);

        let sep = || {
            let s = gtk::Separator::new(gtk::Orientation::Horizontal);
            s.set_can_target(false);
            s
        };
        widget.append(&header);
        widget.append(&graph);
        widget.append(&legend.label);
        widget.append(&stats);
        widget.append(&sep());
        widget.append(&grid);
        widget.append(&warn.label);

        Rc::new(PerfHud {
            widget,
            fps,
            fps_grade: Cell::new(None),
            hz,
            pill,
            pill_grade: Cell::new(None),
            frame,
            graph,
            graph_data,
            tiles,
            cpu_draw,
            cpu_input,
            gpu_name,
            gpu_brush,
            gpu_canvas,
            io_gpu,
            io_tex,
            mip,
            mem,
            warn,
            base: Cell::new((0, Totals::default())),
            rates: Cell::new(Rates::default()),
            draw_peak: Cell::new(0.0),
            input_peak: Cell::new(0),
            vram: Cell::new((None, None)),
            frames,
        })
    }

    pub fn set_visible(&self, on: bool) {
        self.widget.set_visible(on);
        if on {
            // A fresh baseline: the first window must not span the time it was hidden.
            self.base.set((glib::monotonic_time(), perf::totals()));
            self.vram.set((None, None));
        }
    }

    pub fn is_visible(&self) -> bool {
        self.widget.is_visible()
    }

    /// Refresh the panel (called by a timer about ten times a second while it is shown).
    pub fn update(&self, now_us: i64, refresh_hz: Option<f64>) {
        if !self.widget.is_visible() {
            return;
        }
        let refresh_hz = refresh_hz.filter(|hz| *hz > 1.0);
        let budget = refresh_hz.map_or(1000.0 / 60.0, |hz| 1000.0 / hz);
        let totals = perf::totals();
        let (t0, old) = self.base.get();
        if now_us - t0 >= WINDOW_US {
            self.rates.set(rates_between(&old, &totals, (now_us - t0) as f64 / 1e6));
            self.base.set((now_us, totals));
            // Peaks are held for one window, then replaced by the next window's peak.
            self.draw_peak.set(self.frames.take_draw_peak_ms());
            self.input_peak.set(perf::take_input_peak_us());
        }
        let r = self.rates.get();
        let history = self.frames.history();

        self.update_frames(&history, budget, refresh_hz);
        self.update_sections(&totals, &r, budget, now_us);

        let warn = trouble(&r);
        self.warn.label.set_visible(!warn.is_empty());
        if !warn.is_empty() {
            self.warn.set(&format!("⚠ {}", glib::markup_escape_text(&warn)));
        }

        // The graph redraws only when its frames moved on.
        let data = GraphData { draws: self.frames.draw_history(), frames: history, budget_ms: budget as f32 };
        if *self.graph_data.borrow() != data {
            *self.graph_data.borrow_mut() = data;
            self.graph.redraw();
        }
    }

    /// The header and the percentiles.
    fn update_frames(&self, history: &[f32], budget: f64, refresh_hz: Option<f64>) {
        let hz = refresh_hz.map_or("refresh unknown".to_string(), |hz| format!("of {hz:.0} Hz"));
        match perf::frame_stats(history) {
            Some(st) => {
                let last = history.last().copied().unwrap_or(0.0).max(0.001) as f64;
                self.fps.set(&format!("{:.0}", 1000.0 / last));
                set_grade(&self.fps.label, &self.fps_grade, Some(Grade::frame(last, budget)));
                let slow = history.iter().filter(|&&f| f as f64 > budget * 1.25).count();
                let slow_pct = 100.0 * slow as f64 / history.len() as f64;
                self.hz.set(&format!("{hz} · {slow_pct:.0}% slow"));
                let verdict = Grade::frame(st.p99_ms as f64, budget);
                let word = match verdict {
                    Grade::Good => "SMOOTH",
                    Grade::Warn => "UNEVEN",
                    Grade::Bad => "JANK",
                };
                self.pill.set(word);
                set_grade(&self.pill.label, &self.pill_grade, Some(verdict));
                self.frame.set(&num(&ms(last), "ms"));
                let low_fps = 1000.0 / st.p99_ms.max(0.001) as f64;
                let values = [
                    (num(&ms(st.avg_ms as f64), "ms"), Grade::frame(st.avg_ms as f64, budget)),
                    (num(&ms(st.p95_ms as f64), "ms"), Grade::frame(st.p95_ms as f64, budget)),
                    (num(&ms(st.p99_ms as f64), "ms"), verdict),
                    (num(&format!("{low_fps:.0}"), "fps"), verdict),
                    (num(&ms(st.max_ms as f64), "ms"), Grade::frame(st.max_ms as f64, budget)),
                ];
                for (tile, (text, grade)) in self.tiles.iter().zip(values) {
                    tile.value.set(&text);
                    set_grade(&tile.value.label, &tile.grade, Some(grade));
                }
            }
            None => {
                self.fps.set("–");
                set_grade(&self.fps.label, &self.fps_grade, None);
                self.hz.set(&hz);
                self.pill.set("IDLE");
                set_grade(&self.pill.label, &self.pill_grade, None);
                self.frame.set(&dim("no frames"));
                for tile in &self.tiles {
                    tile.value.set(&dim("–"));
                    set_grade(&tile.value.label, &tile.grade, None);
                }
            }
        }
    }

    /// CPU, GPU, I/O, mip and memory.
    fn update_sections(&self, totals: &Totals, r: &Rates, budget: f64, now_us: i64) {
        let draw = self.frames.last_draw_ms();
        let draw_peak = self.draw_peak.get().max(draw);
        self.cpu_draw.text.set(&format!("{} {}  {}", dim("draw"), num(&ms(draw), "ms"), dim(&format!("peak {}", ms(draw_peak)))));
        if let Some(m) = &self.cpu_draw.meter {
            m.set(draw_peak / budget);
        }
        let input = totals.input_us as f64 / 1000.0;
        let input_peak = self.input_peak.get().max(totals.input_us) as f64 / 1000.0;
        self.cpu_input.text.set(&format!(
            "{} {}  {}",
            dim("input"),
            num(&ms(input), "ms"),
            dim(&format!("peak {} · {:.0}/s", ms(input_peak), r.input_per_s))
        ));
        if let Some(m) = &self.cpu_input.meter {
            m.set(input_peak / budget);
        }

        let gpu = perf::gpu_info();
        let has_gpu = !gpu.is_empty();
        if has_gpu {
            self.gpu_name.text.set(&dim(&glib::markup_escape_text(&gpu)));
            self.gpu_name.text.label.set_tooltip_text(Some(&gpu));
            let exec = totals.gpu_exec_ns as f64 / 1e6;
            let exec_text = if totals.gpu_exec_ns > 0 { num(&ms(exec), "ms") } else { dim("n/a") };
            self.gpu_brush.text.set(&format!(
                "{} {exec_text}  {}",
                dim("brush"),
                dim(&format!("{:.0} sub/s · wait {}", r.submits_per_s, ms(r.wait_ms_per_submit)))
            ));
            if let Some(m) = &self.gpu_brush.meter {
                m.set(exec.max(r.wait_ms_per_submit) / budget);
            }
            self.gpu_canvas.text.set(&format!(
                "{} {}  {}",
                dim("canvas"),
                num(&ms(r.composite_wait_ms), "ms"),
                dim(&format!("wait · {:.0}/s", r.composites_per_s))
            ));
            if let Some(m) = &self.gpu_canvas.meter {
                m.set(r.composite_wait_ms / budget);
            }
            self.io_gpu.text.set(&format!(
                "{} {}   {} {}  {}",
                dim("↓"),
                kbps(r.readback_kb_per_s),
                dim("↑"),
                kbps(r.upload_kb_per_s),
                dim(&format!("{:.0} tiles/s", r.tile_uploads_per_s))
            ));
        } else {
            self.gpu_name.text.set(&format!("none  {}", dim("CPU brush engine")));
        }
        self.gpu_brush.set_visible(has_gpu);
        self.gpu_canvas.set_visible(has_gpu);
        self.io_gpu.set_visible(has_gpu);
        // Without a GPU the textures line opens the I/O section.
        let (tag, margin) = if has_gpu { ("", 0) } else { ("I/O", 6) };
        if self.io_tex.tag.label() != tag {
            self.io_tex.tag.set_label(tag);
            self.io_tex.tag.set_margin_top(margin);
            self.io_tex.text.label.set_margin_top(margin);
        }
        self.io_tex.text.set(&format!(
            "{} {:.0}/s  {}",
            dim("textures"),
            r.tex_per_s,
            dim(&kbps(r.tex_kb_per_s))
        ));
        self.mip.text.set(&format!(
            "{}  {}",
            num(&format!("{:.0}", r.mip_tiles_per_s), "tiles/s"),
            dim(&format!("{} ms/tile", ms(r.mip_ms_per_tile)))
        ));

        let (vram_at, mut vram) = self.vram.get();
        if vram_at.is_none_or(|t| now_us - t >= VRAM_EVERY_US) {
            vram = perf::process_vram_bytes();
            self.vram.set((Some(now_us), vram));
        }
        let mut mem = match perf::rss_bytes() {
            Some(rss) => format!("{} {}", dim("ram"), perf::format_bytes(rss)),
            None => dim("ram n/a"),
        };
        if let Some(v) = vram {
            mem.push_str(&format!("   {} {}", dim("vram"), perf::format_bytes(v)));
        }
        self.mem.text.set(&mem);
    }
}

/// The panel's look. Installed once with the other app-wide styles.
pub const CSS: &str = include_str!("perf_hud.css");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_divide_by_the_window_and_guard_zero_counts() {
        let old = Totals::default();
        let new = Totals { gpu_submits: 10, gpu_wait_us: 5_000, mip_tiles: 0, tex_uploads: 30, tex_bytes: 30 * 1024, ..Totals::default() };
        let r = rates_between(&old, &new, 0.5);
        assert!((r.submits_per_s - 20.0).abs() < 1e-9);
        assert!((r.wait_ms_per_submit - 0.5).abs() < 1e-9);
        assert_eq!(r.mip_ms_per_tile, 0.0); // no tiles: no division by zero
        assert_eq!(r.composite_wait_ms, 0.0);
        assert!((r.tex_per_s - 60.0).abs() < 1e-9);
        assert!((r.tex_kb_per_s - 60.0).abs() < 1e-9);
    }

    #[test]
    fn grades_follow_the_budget() {
        let budget = 1000.0 / 60.0;
        assert_eq!(Grade::frame(16.7, budget), Grade::Good);
        assert_eq!(Grade::frame(30.0, budget), Grade::Warn);
        assert_eq!(Grade::frame(50.0, budget), Grade::Bad);
        assert_eq!(Grade::share(0.2), Grade::Good);
        assert_eq!(Grade::share(0.95), Grade::Bad);
    }

    #[test]
    fn numbers_read_naturally() {
        assert_eq!(ms(0.123), "0.12");
        assert_eq!(ms(16.67), "16.7");
        assert_eq!(ms(250.0), "250");
        assert_eq!(kbps(0.1), "0 B/s");
        assert_eq!(kbps(300.0), "300 KB/s");
        assert_eq!(kbps(2048.0), "2.0 MB/s");
    }

    #[test]
    fn trouble_is_empty_when_clean() {
        assert_eq!(trouble(&Rates::default()), "");
        let r = Rates { hole_frames: 2, hole_tiles: 7, cpu_pictures: 1, ..Rates::default() };
        assert_eq!(trouble(&r), "2 frames with holes (7 tiles)\n1 frame from the CPU picture");
    }
}
