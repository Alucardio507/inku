//! The performance overlay: a small translucent panel over the canvas, switched on in Settings.
//!
//! It exists to measure changes while developing the engine, so it shows more than the title
//! bar can: a frame-time graph (one bar per presented frame, coloured against the screen's
//! refresh budget), percentiles instead of averages (the 99th-percentile frame is what a pen
//! stroke *feels* like), the CPU cost of drawing and of applying pen input, and what the GPU
//! brush, the zoom mip filter and the texture uploads are doing per second.
//!
//! The panel never takes input (`can_target(false)`), and while it is hidden nothing here runs
//! except one cheap timer tick that returns at once. The counters it reads live in `perf.rs`
//! and are always on, so switching the panel on does not change what is being measured.

use crate::perf::{self, Totals};
use gtk4 as gtk;
use gtk::prelude::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;

/// Rates are measured over windows of this length: short enough to follow a stroke, long
/// enough not to flicker.
const WINDOW_US: i64 = 500_000;
const GRAPH_H: i32 = 64;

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
}

fn rates_between(old: &Totals, new: &Totals, dt_s: f64) -> Rates {
    let d = |a: u64, b: u64| b.saturating_sub(a) as f64;
    let submits = d(old.gpu_submits, new.gpu_submits);
    let mip_tiles = d(old.mip_tiles, new.mip_tiles);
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
    }
}

pub struct PerfHud {
    pub widget: gtk::Box,
    text: gtk::Label,
    graph: gtk::DrawingArea,
    frames: Rc<RefCell<Vec<f32>>>,
    /// The frame budget in milliseconds (1000 / refresh rate), read by the graph.
    budget_ms: Rc<Cell<f32>>,
    base: Cell<(i64, Totals)>,
    rates: Cell<Rates>,
    draw_peak: Cell<f64>,
    input_peak: Cell<u64>,
    last_text: RefCell<String>,
}

impl PerfHud {
    pub fn new() -> Rc<Self> {
        let widget = gtk::Box::new(gtk::Orientation::Vertical, 6);
        widget.add_css_class("ink-perf-hud");
        widget.set_halign(gtk::Align::Start);
        widget.set_valign(gtk::Align::Start);
        widget.set_can_target(false);
        widget.set_can_focus(false);
        widget.set_focusable(false);
        widget.set_visible(false);

        let text = gtk::Label::new(None);
        text.set_xalign(0.0);
        text.set_yalign(0.0);
        text.set_selectable(false);
        text.set_can_target(false);
        text.set_width_chars(44);

        let frames = Rc::new(RefCell::new(Vec::<f32>::new()));
        let budget_ms: Rc<Cell<f32>> = Rc::new(Cell::new(1000.0_f32 / 60.0));
        let graph = gtk::DrawingArea::new();
        graph.set_content_height(GRAPH_H);
        graph.set_content_width(perf::HISTORY_LEN as i32);
        graph.set_can_target(false);
        {
            let frames = frames.clone();
            let budget = budget_ms.clone();
            graph.set_draw_func(move |_, cr, w, h| {
                let (w, h) = (w as f64, h as f64);
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.06);
                cr.rectangle(0.0, 0.0, w, h);
                let _ = cr.fill();
                let frames = frames.borrow();
                let budget = budget.get().max(1.0) as f64;
                // The scale tops out at four budgets (at least 33 ms), so one huge hitch does
                // not flatten everything else; a bar that reaches the top is clipped.
                let top = (budget * 4.0).max(33.4);
                let bar = w / perf::HISTORY_LEN as f64;
                let first = perf::HISTORY_LEN.saturating_sub(frames.len());
                for (i, &ms) in frames.iter().enumerate() {
                    let ms = ms as f64;
                    let (r, g, b) = if ms <= budget * 1.25 {
                        (0.47, 0.80, 0.63)
                    } else if ms <= budget * 2.2 {
                        (0.95, 0.80, 0.35)
                    } else {
                        (0.94, 0.39, 0.45)
                    };
                    let bh = (ms / top).min(1.0) * h;
                    cr.set_source_rgba(r, g, b, 0.95);
                    cr.rectangle((first + i) as f64 * bar, h - bh, bar.max(1.0), bh);
                    let _ = cr.fill();
                }
                // The budget line.
                let y = h - (budget / top).min(1.0) * h;
                cr.set_source_rgba(1.0, 1.0, 1.0, 0.45);
                cr.set_line_width(1.0);
                cr.move_to(0.0, y + 0.5);
                cr.line_to(w, y + 0.5);
                let _ = cr.stroke();
            });
        }
        widget.append(&text);
        widget.append(&graph);

        Rc::new(PerfHud {
            widget,
            text,
            graph,
            frames,
            budget_ms,
            base: Cell::new((0, Totals::default())),
            rates: Cell::new(Rates::default()),
            draw_peak: Cell::new(0.0),
            input_peak: Cell::new(0),
            last_text: RefCell::new(String::new()),
        })
    }

    pub fn set_visible(&self, on: bool) {
        self.widget.set_visible(on);
        if on {
            // A fresh baseline: the first window must not span the time it was hidden.
            self.base.set((glib_now(), perf::totals()));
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
        if let Some(hz) = refresh_hz.filter(|hz| *hz > 1.0) {
            self.budget_ms.set((1000.0 / hz) as f32);
        }
        let totals = perf::totals();
        let (t0, old) = self.base.get();
        if now_us - t0 >= WINDOW_US {
            self.rates.set(rates_between(&old, &totals, (now_us - t0) as f64 / 1e6));
            self.base.set((now_us, totals));
            // Peaks are held for one window, then replaced by the next window's peak.
            self.draw_peak.set(perf::take_draw_peak_ms());
            self.input_peak.set(perf::take_input_peak_us());
        }
        let history = perf::frame_history();
        let r = self.rates.get();
        let mut lines: Vec<String> = Vec::with_capacity(10);

        match perf::frame_stats(&history) {
            Some(st) => {
                let last = history.last().copied().unwrap_or(0.0).max(0.001);
                let hz = refresh_hz.map_or(String::new(), |hz| format!("/{hz:.0}"));
                lines.push(format!("{:>4.0}{hz} fps   frame {:>5.1} ms", 1000.0 / last, last));
                lines.push(format!("avg {:.1} · p95 {:.1} · p99 {:.1} · max {:.1} ms", st.avg_ms, st.p95_ms, st.p99_ms, st.max_ms));
                // "1% low": the rate the slowest 1% of frames ran at.
                lines.push(format!("1% low {:.0} fps", 1000.0 / st.p99_ms.max(0.001)));
            }
            None => lines.push("idle (nothing is being painted)".to_string()),
        }
        lines.push(format!(
            "draw {:.1} ms (peak {:.1}) · input {:.2} ms (peak {:.2}) · {:.0} batches/s",
            perf::last_draw_ms(),
            self.draw_peak.get().max(perf::last_draw_ms()),
            totals.input_us as f64 / 1000.0,
            self.input_peak.get().max(totals.input_us) as f64 / 1000.0,
            r.input_per_s,
        ));

        let gpu = perf::gpu_info();
        if gpu.is_empty() {
            lines.push("gpu  none (CPU brush engine)".to_string());
        } else {
            lines.push(format!("gpu  {gpu}"));
            let exec = if totals.gpu_exec_ns > 0 { format!("{:.2} ms", totals.gpu_exec_ns as f64 / 1e6) } else { "n/a".to_string() };
            lines.push(format!(
                " brush {:>3.0} sub/s · wait {:.2} ms · exec {exec}",
                r.submits_per_s, r.wait_ms_per_submit
            ));
            lines.push(format!(
                " io    ↓{:.0} KB/s · ↑{:.0} KB/s ({:.0} tiles/s)",
                r.readback_kb_per_s, r.upload_kb_per_s, r.tile_uploads_per_s
            ));
        }
        lines.push(format!(" mip   {:>4.0} tiles/s · {:.2} ms/tile", r.mip_tiles_per_s, r.mip_ms_per_tile));
        lines.push(format!(" tex   {:>4.0}/s · {:.1} MB/s", r.tex_per_s, r.tex_kb_per_s / 1024.0));
        if let Some(rss) = perf::rss_bytes() {
            lines.push(format!("mem  {}", perf::format_bytes(rss)));
        }
        // Touch the widgets only when something changed: an idle window must stay idle, or the
        // panel's own repaints would show up as frames in the very numbers it reports.
        let text = lines.join("\n");
        if *self.last_text.borrow() != text {
            self.text.set_text(&text);
            *self.last_text.borrow_mut() = text;
        }
        if *self.frames.borrow() != history {
            *self.frames.borrow_mut() = history;
            self.graph.queue_draw();
        }
    }
}

fn glib_now() -> i64 {
    gtk::glib::monotonic_time()
}

/// The panel's look. Installed once with the other app-wide styles.
pub const CSS: &str = "
.ink-perf-hud {
    background-color: alpha(#14141a, 0.80);
    color: #e8e8ee;
    border: 1px solid alpha(white, 0.12);
    border-radius: 10px;
    padding: 8px 10px 8px 10px;
    margin: 44px 0 0 12px;
}
.ink-perf-hud label { color: #e8e8ee; font-family: monospace; font-size: 11px; }
";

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
        assert!((r.tex_per_s - 60.0).abs() < 1e-9);
        assert!((r.tex_kb_per_s - 60.0).abs() < 1e-9);
    }
}
