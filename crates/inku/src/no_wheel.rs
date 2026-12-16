//! The scroll wheel never changes a value: sliders and number fields ignore it (a wheel turned
//! while the pointer passes over a panel would otherwise edit whatever lies under it).
//!
//! Over such a widget the wheel scrolls the panel around it instead, when there is one, as if
//! the widget were not there. Zooming the canvas and Ctrl+wheel brush size are the canvas's own
//! and stay.

use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};

/// Lines one wheel notch scrolls a panel, as a share of its visible height (GTK's own rule is
/// close to this for panels of a few hundred px).
const NOTCH_SHARE: f64 = 0.15;

/// Keep the wheel from changing `widget`'s value (a `Scale`, a `SpinButton`, a drawn slider).
pub fn ignore_wheel(widget: &impl IsA<gtk::Widget>) {
    let wheel = gtk::EventControllerScroll::new(gtk::EventControllerScrollFlags::BOTH_AXES);
    // Capture: before the widget's own scroll handling, which then never sees the event.
    wheel.set_propagation_phase(gtk::PropagationPhase::Capture);
    let weak = widget.upcast_ref::<gtk::Widget>().downgrade();
    wheel.connect_scroll(move |c, dx, dy| {
        let scroller = weak.upgrade().and_then(|w| w.ancestor(gtk::ScrolledWindow::static_type())).and_downcast::<gtk::ScrolledWindow>();
        if let Some(sw) = scroller {
            let smooth = c.unit() == gdk::ScrollUnit::Surface;
            for (adj, d) in [(sw.vadjustment(), dy), (sw.hadjustment(), dx)] {
                if d != 0.0 {
                    let step = if smooth { 1.0 } else { (adj.page_size() * NOTCH_SHARE).max(1.0) };
                    adj.set_value((adj.value() + d * step).clamp(adj.lower(), (adj.upper() - adj.page_size()).max(adj.lower())));
                }
            }
        }
        glib::Propagation::Stop
    });
    widget.add_controller(wheel);
}
