//! The effect bar's icons: the die, and one small picture per heading of the menu, each showing on
//! a simple shape what its effects do to it. Drawn with cairo in the text's colour (so they follow the theme and the chosen
//! row), with real colours only where colour is the point.

use super::*;
use gtk::cairo::{Context, Error, LinearGradient, RadialGradient};
use inku_fx::{GROUPS, Group};
use std::f64::consts::{PI, TAU};

/// Draws in a 24 by 24 square, given the text's colour.
type Draw = fn(&Context, &gdk::RGBA) -> Result<(), Error>;

/// In the order of `GROUPS`.
const ICONS: [Draw; GROUPS.len()] = [focus, light, bands, glow, redraw, glitch, edges, fractal];

/// The icon of a heading (`None`: of all effects), `size` pixels across.
pub(super) fn icon(group: Option<&Group>, size: i32) -> gtk::DrawingArea {
    let draw = GROUPS.iter().position(|g| Some(g) == group).map_or(everything as Draw, |i| ICONS[i]);
    drawn(draw, size)
}

fn drawn(draw: Draw, size: i32) -> gtk::DrawingArea {
    let area = gtk::DrawingArea::builder().content_width(size).content_height(size).valign(gtk::Align::Center).build();
    area.set_draw_func(move |a, cr, w, h| {
        cr.scale(w as f64 / 24.0, h as f64 / 24.0);
        let _ = draw(cr, &a.color()); // (an icon that fails is only missing)
    });
    area
}

fn ink(cr: &Context, c: &gdk::RGBA, alpha: f64) {
    cr.set_source_rgba(c.red() as f64, c.green() as f64, c.blue() as f64, alpha * c.alpha() as f64);
}

/// The colour's stops along a gradient, as (place, opacity).
fn fade(gradient: &gtk::cairo::Gradient, c: &gdk::RGBA, stops: &[(f64, f64)]) {
    for &(at, alpha) in stops {
        gradient.add_color_stop_rgba(at, c.red() as f64, c.green() as f64, c.blue() as f64, alpha);
    }
}

/// Four tiles.
fn everything(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    ink(cr, c, 1.0);
    for (x, y) in [(3.0, 3.0), (13.5, 3.0), (3.0, 13.5), (13.5, 13.5)] {
        cr.rectangle(x, y, 7.5, 7.5);
    }
    cr.fill()
}

/// A disc, crisp on the left and out of focus on the right.
fn focus(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    ink(cr, c, 1.0);
    cr.arc(11.0, 12.0, 7.5, PI / 2.0, 1.5 * PI);
    cr.fill()?;
    let soft = RadialGradient::new(11.0, 12.0, 0.0, 11.0, 12.0, 12.0);
    fade(&soft, c, &[(0.0, 0.9), (0.35, 0.7), (0.7, 0.25), (1.0, 0.0)]);
    cr.set_source(&soft)?;
    cr.rectangle(11.0, 0.0, 13.0, 24.0);
    cr.fill()
}

/// A sun whose rays go round the hues.
fn light(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    ink(cr, c, 1.0);
    cr.arc(12.0, 12.0, 4.5, 0.0, TAU);
    cr.fill()?;
    cr.set_line_width(2.6);
    cr.set_line_cap(gtk::cairo::LineCap::Round);
    let hues = [(0.93, 0.26, 0.26), (0.96, 0.55, 0.14), (0.90, 0.75, 0.10), (0.27, 0.73, 0.33), (0.10, 0.70, 0.72), (0.22, 0.50, 0.95), (0.52, 0.36, 0.93), (0.90, 0.33, 0.70)];
    for (i, (r, g, b)) in hues.into_iter().enumerate() {
        let (sin, cos) = (i as f64 * TAU / 8.0).sin_cos();
        cr.set_source_rgb(r, g, b);
        cr.move_to(12.0 + 7.4 * cos, 12.0 + 7.4 * sin);
        cr.line_to(12.0 + 10.2 * cos, 12.0 + 10.2 * sin);
        cr.stroke()?;
    }
    Ok(())
}

/// A shade in four flat steps.
fn bands(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    for (i, alpha) in [1.0, 0.65, 0.38, 0.16].into_iter().enumerate() {
        ink(cr, c, alpha);
        cr.rectangle(2.0 + 5.0 * i as f64, 3.0, 5.0, 18.0);
        cr.fill()?;
    }
    Ok(())
}

/// A golden sparkle in its halo, with grain around it.
fn glow(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    let halo = RadialGradient::new(12.0, 12.0, 0.0, 12.0, 12.0, 11.5);
    fade(&halo, &gdk::RGBA::new(1.0, 0.72, 0.10, 1.0), &[(0.0, 1.0), (0.5, 0.55), (1.0, 0.0)]);
    cr.set_source(&halo)?;
    cr.paint()?;
    ink(cr, c, 1.0);
    cr.move_to(12.0, 2.5);
    for (x, y) in [(21.5, 12.0), (12.0, 21.5), (2.5, 12.0), (12.0, 2.5)] {
        let (fx, fy) = cr.current_point()?;
        let near = |v: f64| 12.0 + (v - 12.0) * 0.12;
        cr.curve_to(near(fx), near(fy), near(x), near(y), x, y);
    }
    for (x, y) in [(4.5, 5.0), (18.5, 4.0), (20.0, 18.5), (5.5, 19.5)] {
        cr.rectangle(x - 0.8, y - 0.8, 1.6, 1.6);
    }
    cr.fill()
}

/// A disc drawn again: an ink line on the left, big pixels on the right.
fn redraw(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    ink(cr, c, 1.0);
    cr.set_line_width(2.0);
    cr.arc(11.0, 12.0, 8.0, PI / 2.0, 1.5 * PI);
    cr.stroke()?;
    for (y, wide) in [(3.0, 3.0), (6.0, 6.0), (9.0, 9.0), (12.0, 9.0), (15.0, 6.0), (18.0, 3.0)] {
        cr.rectangle(12.5, y, wide, 3.0);
    }
    cr.fill()
}

/// A square cut into slices that slid apart, with split colours at their ends.
fn glitch(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    for (y, high, slide) in [(3.0, 5.0, 0.0), (8.0, 4.0, 3.0), (12.0, 4.0, -2.5), (16.0, 5.0, 0.5)] {
        for (off, colour) in [(-1.8, Some((0.95, 0.20, 0.30))), (1.8, Some((0.05, 0.72, 0.85))), (0.0, None)] {
            match colour {
                Some((r, g, b)) => cr.set_source_rgb(r, g, b),
                None => ink(cr, c, 1.0),
            }
            cr.rectangle(5.0 + slide + off, y, 14.0, high);
            cr.fill()?;
        }
    }
    Ok(())
}

/// A shape fading out, and the dashed edge it may grow to.
fn edges(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    let clear = LinearGradient::new(6.0, 0.0, 18.0, 0.0);
    fade(&clear, c, &[(0.0, 1.0), (0.4, 1.0), (1.0, 0.15)]);
    cr.set_source(&clear)?;
    cr.arc(12.0, 12.0, 5.8, 0.0, TAU);
    cr.fill()?;
    ink(cr, c, 1.0);
    cr.set_line_width(1.8);
    let dash = TAU * 9.6 / 20.0;
    cr.set_dash(&[dash, dash], 0.0);
    cr.arc(12.0, 12.0, 9.6, 0.0, TAU);
    cr.stroke()
}

/// Sierpinski's triangle, three deep.
fn fractal(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    fn part(cr: &Context, x: f64, y: f64, side: f64, deeper: u32) {
        let high = side * 0.87;
        if deeper == 0 {
            cr.move_to(x, y);
            cr.line_to(x + side / 2.0, y + high);
            cr.line_to(x - side / 2.0, y + high);
            cr.close_path();
            return;
        }
        let half = side / 2.0;
        part(cr, x, y, half, deeper - 1);
        part(cr, x - half / 2.0, y + high / 2.0, half, deeper - 1);
        part(cr, x + half / 2.0, y + high / 2.0, half, deeper - 1);
    }
    ink(cr, c, 1.0);
    part(cr, 12.0, 2.0, 23.0, 2);
    cr.fill()
}

/// The button that sets everything at random.
pub(super) fn die() -> gtk::DrawingArea {
    drawn(five, 20)
}

/// A die showing five.
fn five(cr: &Context, c: &gdk::RGBA) -> Result<(), Error> {
    ink(cr, c, 1.0);
    for (i, (x, y)) in [(17.5, 6.5), (17.5, 17.5), (6.5, 17.5), (6.5, 6.5)].into_iter().enumerate() {
        let from = (i as f64 - 1.0) * PI / 2.0;
        cr.arc(x, y, 3.5, from, from + PI / 2.0);
    }
    cr.close_path();
    cr.set_line_width(1.8);
    cr.stroke()?;
    for (x, y) in [(7.8, 7.8), (16.2, 7.8), (12.0, 12.0), (7.8, 16.2), (16.2, 16.2)] {
        cr.arc(x, y, 1.6, 0.0, TAU);
        cr.fill()?;
    }
    Ok(())
}
