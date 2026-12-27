//! The Stroke page: how the stroke follows the pen (`brush::path`). Smooth curves between the
//! pen's samples, and the stabiliser: the brush trails the pen on a string, so a shaky hand
//! draws a steady line.

use super::widgets::*;
use super::{Ctx, Edit};
use inku_brush::preset::BrushPreset;
use gtk4 as gtk;
use gtk::prelude::*;
use std::rc::Rc;

/// The stabiliser slider is quadratic up to `STABILISE_MAX` canvas pixels of string, so the
/// short strings that keep a line lively get most of its travel.
const STABILISE_MAX: f64 = 500.0;

fn stabilise_from_slider(v: f64) -> f64 {
    let t = (v / 100.0).clamp(0.0, 1.0);
    STABILISE_MAX * t * t
}

fn slider_from_stabilise(px: f64) -> f64 {
    (px / STABILISE_MAX).clamp(0.0, 1.0).sqrt() * 100.0
}

pub(super) struct StrokePage {
    pub(super) root: gtk::Box,
    curve_on: gtk::Switch,
    stabilise: gtk::Scale,
    stabilise_val: gtk::Label,
}

impl StrokePage {
    pub(super) fn new(edit: Edit) -> Rc<StrokePage> {
        let (curve_row, curve_on) = switch_row("Smooth curves");
        curve_row.set_tooltip_text(Some("Join the pen's samples with smooth curves instead of straight lines: fast round strokes stay round. The stroke trails the pen by one sample."));
        let (stabilise_row, stabilise, stabilise_val) = slider_row("Stabiliser", "Off", "Strong", CURVED, slider_from_stabilise);
        stabilise_row.set_tooltip_text(Some("The brush follows the pen on a string this long: it only moves when the pen pulls the string taut, so a shaky hand draws a steady line. Lifting the pen draws the rest of the way."));
        let note = gtk::Label::new(Some("The string is measured on the canvas: zoomed in, the same string is longer on screen."));
        note.set_wrap(true);
        note.set_max_width_chars(36); // (a wrapping label otherwise asks for its whole line)
        note.set_xalign(0.0);
        note.add_css_class("dim");
        let root = gtk::Box::new(gtk::Orientation::Vertical, 10);
        root.append(&curve_row);
        root.append(&stabilise_row);
        root.append(&note);
        {
            let edit = edit.clone();
            curve_on.connect_active_notify(move |s| {
                let on = s.is_active();
                edit(&|o| o.stroke.curve = on);
            });
        }
        stabilise.connect_value_changed(move |s| {
            let v = stabilise_from_slider(s.value());
            edit(&|o| o.stroke.stabilise = v);
        });
        Rc::new(StrokePage { root, curve_on, stabilise, stabilise_val })
    }

    pub(super) fn show(&self, o: &BrushPreset, _ctx: &Ctx) {
        set_switch(&self.curve_on, o.stroke.curve);
        set_scale(&self.stabilise, slider_from_stabilise(o.stroke.stabilise));
        self.stabilise_val.set_text(&if o.stroke.stabilise < 0.5 { "Off".to_string() } else { format!("{:.0} px", o.stroke.stabilise) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_stabiliser_slider_round_trips() {
        for v in [0.0, 7.0, 50.0, 100.0] {
            assert!((slider_from_stabilise(stabilise_from_slider(v)) - v).abs() < 1e-9);
        }
        assert_eq!(stabilise_from_slider(0.0), 0.0, "the left end is off");
    }
}
