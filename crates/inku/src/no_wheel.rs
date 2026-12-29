//! The scroll wheel never changes a value: sliders and number fields ignore it (a wheel turned
//! while the pointer passes over a panel would otherwise edit whatever lies under it).
//!
//! Over such a widget the wheel scrolls the panel around it instead, when there is one, as if
//! the widget were not there. Zooming the canvas and Ctrl+wheel brush size are the canvas's own
//! and stay.

use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use std::cell::Cell;
use std::rc::Rc;

/// Lines one wheel notch scrolls a panel, as a share of its visible height (GTK's own rule is
/// close to this for panels of a few hundred px).
const NOTCH_SHARE: f64 = 0.15;

/// How quickly a sideways notch glides to its end (the time constant, in seconds).
const GLIDE: f64 = 0.06;

/// Moves `adj` to `target` (which further notches move on) over a few frames.
fn glide(sw: &gtk::ScrolledWindow, target: &Rc<Cell<Option<f64>>>, to: f64) {
    if target.replace(Some(to)).is_some() {
        return; // (already on its way)
    }
    let (adj, target, before) = (sw.hadjustment(), target.clone(), Cell::new(None));
    sw.add_tick_callback(move |_, clock| {
        let now = inku_ui::pacing::frame_time(clock);
        let dt = before.replace(Some(now)).map_or(1.0 / 60.0, |t| (now - t) as f64 / 1e6);
        let to = target.get().unwrap_or(adj.value());
        let left = (to - adj.value()) * (-dt / GLIDE).exp();
        adj.set_value(if left.abs() < 0.5 { to } else { to - left });
        if left.abs() < 0.5 {
            target.set(None);
            return glib::ControlFlow::Break;
        }
        glib::ControlFlow::Continue
    });
}

/// Keep the wheel from changing `widget`'s value (a `Scale`, a `SpinButton`, a drawn slider).
pub fn ignore_wheel(widget: &impl IsA<gtk::Widget>) {
    let wheel = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::BOTH_AXES);
    // Capture: before the widget's own scroll handling, which then never sees the event.
    wheel.set_propagation_phase(gtk::PropagationPhase::Capture);
    let gliding = Rc::new(Cell::new(None));
    let weak = widget.upcast_ref::<gtk::Widget>().downgrade();
    wheel.connect_scroll(move |c, dx, dy| {
        let scroller = weak.upgrade().and_then(|w| w.ancestor(gtk::ScrolledWindow::static_type())).and_downcast::<gtk::ScrolledWindow>();
        if let Some(sw) = scroller {
            let smooth = c.unit() == gdk::ScrollUnit::Surface;
            // (A panel that only scrolls sideways does it with the ordinary wheel too.)
            let v = sw.vadjustment();
            let sideways = v.upper() - v.lower() <= v.page_size();
            let (dx, dy) = if sideways { (dx + dy, 0.0) } else { (dx, dy) };
            for (adj, d) in [(v, dy), (sw.hadjustment(), dx)] {
                if d != 0.0 {
                    let step = if smooth { 1.0 } else { (adj.page_size() * NOTCH_SHARE).max(1.0) };
                    let from = gliding.get().filter(|_| sideways).unwrap_or(adj.value());
                    let to = (from + d * step).clamp(adj.lower(), (adj.upper() - adj.page_size()).max(adj.lower()));
                    if sideways && !smooth {
                        glide(&sw, &gliding, to);
                    } else {
                        adj.set_value(to);
                    }
                }
            }
        }
        glib::Propagation::Stop
    });
    widget.add_controller(wheel);
}
