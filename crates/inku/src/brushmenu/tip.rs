//! The Tip page: the footprint (the analytic shape or an image, each shown as a thumbnail of what
//! it prints), how round and hard the shape is, how flattened, which way it points, how far apart
//! the stamps are, and the paper grain.

use super::widgets::*;
use super::{Ctx, Edit};
use inku_brush::preset::{BrushDirection, BrushPreset, MIN_ASPECT, MIN_SPACING};
use inku_brush::texture::TipShape;
use inku_brush::tip::tip_at;
use inku_brush::tool::Tool;
use gtk4 as gtk;
use gtk::{cairo, prelude::*};
use std::cell::Cell;
use std::rc::Rc;

/// The footprints, in the chooser's order: what each is called and what it is.
const SHAPES: [(TipShape, &str, &str); 4] = [
    (TipShape::Shape, "Shape", "A square to a circle, hard to soft (Roundness, Hardness)."),
    (TipShape::Chalk, "Chalk", "A dry, broken-edged disc with a speckled inside."),
    (TipShape::Bristles, "Bristles", "Separate bristle tips: stamped closely they draw the streaks of a dry brush."),
    (TipShape::Spatter, "Spatter", "Scattered drops of different sizes."),
];

/// The ways the footprint can point, in the order of the switch's buttons: what each is called
/// and what it does.
const DIRECTIONS: [(BrushDirection, &str, &str); 3] = [
    (BrushDirection::Fixed, "Upright", "The footprint always points the same way (the original brush)."),
    (BrushDirection::Random, "Random", "Every stamp is turned a random way."),
    (BrushDirection::Follow, "Follow stroke", "The footprint turns to face the way the stroke is moving."),
];

/// The spacing slider is quadratic, so the useful small spacings get most of its travel:
/// 0 is the closest (2%), 100 is one brush size apart.
fn spacing_from_slider(v: f64) -> f64 {
    let t = (v / 100.0).clamp(0.0, 1.0);
    MIN_SPACING + (1.0 - MIN_SPACING) * t * t
}

fn slider_from_spacing(spacing: f64) -> f64 {
    ((spacing - MIN_SPACING) / (1.0 - MIN_SPACING)).clamp(0.0, 1.0).sqrt() * 100.0
}

/// The aspect slider: 0 is the flattest footprint, 100 not flattened.
fn aspect_from_slider(v: f64) -> f64 {
    MIN_ASPECT + (1.0 - MIN_ASPECT) * (v / 100.0).clamp(0.0, 1.0)
}

fn slider_from_aspect(aspect: f64) -> f64 {
    ((aspect - MIN_ASPECT) / (1.0 - MIN_ASPECT)).clamp(0.0, 1.0) * 100.0
}

/// The grain size slider is exponential: 0 is a quarter pixel per texel, 100 sixteen pixels.
const GRAIN_MIN: f64 = 0.25;
const GRAIN_RATIO: f64 = 64.0;

fn grain_scale_from_slider(v: f64) -> f64 {
    GRAIN_MIN * GRAIN_RATIO.powf((v / 100.0).clamp(0.0, 1.0))
}

fn slider_from_grain_scale(scale: f64) -> f64 {
    ((scale / GRAIN_MIN).ln() / GRAIN_RATIO.ln()).clamp(0.0, 1.0) * 100.0
}

pub(super) struct TipPage {
    pub(super) root: gtk::Box,
    shapes: Vec<gtk::ToggleButton>,
    thumbs: Vec<gtk::DrawingArea>,
    /// The preset the thumbnails show (each with its own footprint).
    shown: Rc<Cell<BrushPreset>>,
    round_row: gtk::Box,
    roundness: gtk::Scale,
    roundness_val: gtk::Label,
    hard_row: gtk::Box,
    hardness: gtk::Scale,
    hardness_val: gtk::Label,
    aspect: gtk::Scale,
    aspect_val: gtk::Label,
    direction_row: gtk::Box,
    direction: Vec<gtk::ToggleButton>,
    spacing: gtk::Scale,
    spacing_val: gtk::Label,
    contour_row: gtk::Box,
    contour_on: gtk::Switch,
    grain: gtk::Scale,
    grain_val: gtk::Label,
    grain_size_row: gtk::Box,
    grain_size: gtk::Scale,
    grain_size_val: gtk::Label,
}

impl TipPage {
    pub(super) fn new(edit: Edit) -> Rc<TipPage> {
        let shown = Rc::new(Cell::new(BrushPreset::default()));
        let chooser = gtk::Box::new(gtk::Orientation::Horizontal, 6);
        chooser.set_homogeneous(true);
        let mut shapes: Vec<gtk::ToggleButton> = Vec::new();
        let mut thumbs = Vec::new();
        for (shape, label, tip) in SHAPES {
            let thumb = gtk::DrawingArea::new();
            thumb.set_content_width(48);
            thumb.set_content_height(48);
            thumb.set_halign(gtk::Align::Center);
            let shown = shown.clone();
            thumb.set_draw_func(move |a, cr, w, h| draw_footprint(cr, w, h, a.color(), &shown.get().with(|p| p.tip.shape = shape)));
            let name = gtk::Label::new(Some(label));
            let inside = gtk::Box::new(gtk::Orientation::Vertical, 2);
            inside.append(&thumb);
            inside.append(&name);
            let b = gtk::ToggleButton::new();
            b.set_child(Some(&inside));
            b.add_css_class("ink-shape");
            b.set_focusable(false);
            b.set_tooltip_text(Some(tip));
            if let Some(first) = shapes.first() {
                b.set_group(Some(first));
            }
            chooser.append(&b);
            shapes.push(b);
            thumbs.push(thumb);
        }

        let (round_row, roundness, roundness_val) = slider_row("Roundness", "Square", "Round");
        let (hard_row, hardness, hardness_val) = slider_row("Hardness", "Soft", "Hard");
        let (aspect_row, aspect, aspect_val) = slider_row("Aspect", "Flat", "Full");
        aspect_row.set_tooltip_text(Some("Flattens the footprint, like a chisel nib or a flat brush. It turns with the footprint (Direction)."));
        let items: Vec<(&str, &str)> = DIRECTIONS.iter().map(|(_, l, t)| (*l, *t)).collect();
        let (direction_row, direction) = segmented("Direction", &items);
        direction_row.set_tooltip_text(Some("Which way a footprint that is not a plain circle points."));
        let (spacing_row, spacing, spacing_val) = slider_row("Spacing", "Tight", "Wide");
        spacing_row.set_tooltip_text(Some("Distance between stamps. Tight is smooth; wide leaves a trail of separate dabs."));
        let (contour_row, contour_on) = switch_row("Contour smoothing");
        contour_row.set_tooltip_text(Some(
            "On: smooth the brush outline with antialiasing. Off: test pixel centres instead, removing antialiased edge coverage from hard brushes. Feathering and opacity still work.",
        ));
        let (grain_row, grain, grain_val) = slider_row("Paper grain", "None", "Deep");
        grain_row.set_tooltip_text(Some("The paper's tooth showing through the stroke: the hollows take less paint. The texture stays put on the paper while the brush moves."));
        let (grain_size_row, grain_size, grain_size_val) = slider_row("Grain size", "Fine", "Coarse");

        let root = gtk::Box::new(gtk::Orientation::Vertical, 10);
        for w in [
            chooser.upcast_ref::<gtk::Widget>(),
            round_row.upcast_ref(),
            hard_row.upcast_ref(),
            aspect_row.upcast_ref(),
            direction_row.upcast_ref(),
            spacing_row.upcast_ref(),
            contour_row.upcast_ref(),
            grain_row.upcast_ref(),
            grain_size_row.upcast_ref(),
        ] {
            root.append(w);
        }

        for (b, (shape, _, _)) in shapes.iter().zip(SHAPES) {
            let edit = edit.clone();
            b.connect_toggled(move |b| {
                if b.is_active() {
                    edit(&|o| o.tip.shape = shape);
                }
            });
        }
        for (b, (dir, _, _)) in direction.iter().zip(DIRECTIONS) {
            let edit = edit.clone();
            b.connect_toggled(move |b| {
                if b.is_active() {
                    edit(&|o| o.tip.direction = dir);
                }
            });
        }
        let on_scale = |scale: &gtk::Scale, f: fn(&mut BrushPreset, f64)| {
            let edit = edit.clone();
            scale.connect_value_changed(move |s| {
                let v = s.value();
                edit(&|o| f(o, v));
            });
        };
        on_scale(&roundness, |o, v| o.tip.roundness = v / 100.0);
        on_scale(&hardness, |o, v| o.tip.hardness = v / 100.0);
        on_scale(&aspect, |o, v| o.tip.aspect = aspect_from_slider(v));
        on_scale(&spacing, |o, v| o.tip.spacing = spacing_from_slider(v));
        on_scale(&grain, |o, v| o.tip.grain.strength = v / 100.0);
        on_scale(&grain_size, |o, v| o.tip.grain.scale = grain_scale_from_slider(v));
        {
            let edit = edit.clone();
            contour_on.connect_active_notify(move |s| {
                let on = s.is_active();
                edit(&|o| o.tip.contour_smoothing = on);
            });
        }

        Rc::new(TipPage {
            root,
            shapes,
            thumbs,
            shown,
            round_row,
            roundness,
            roundness_val,
            hard_row,
            hardness,
            hardness_val,
            aspect,
            aspect_val,
            direction_row,
            direction,
            spacing,
            spacing_val,
            contour_row,
            contour_on,
            grain,
            grain_val,
            grain_size_row,
            grain_size,
            grain_size_val,
        })
    }

    pub(super) fn show(&self, o: &BrushPreset, ctx: &Ctx) {
        let t = &o.tip;
        self.shown.set(*o);
        for thumb in &self.thumbs {
            thumb.queue_draw();
        }
        for (b, (shape, _, _)) in self.shapes.iter().zip(SHAPES) {
            if t.shape == shape && !b.is_active() {
                b.set_active(true);
            }
        }
        let shaped = t.shape == TipShape::Shape;
        self.round_row.set_sensitive(shaped);
        self.hard_row.set_sensitive(shaped);
        set_scale(&self.roundness, (t.roundness * 100.0).round());
        self.roundness_val.set_text(&format!("{}%", (t.roundness * 100.0).round() as i64));
        set_scale(&self.hardness, (t.hardness * 100.0).round());
        self.hardness_val.set_text(&format!("{}%", (t.hardness * 100.0).round() as i64));
        set_scale(&self.aspect, slider_from_aspect(t.aspect).round());
        self.aspect_val.set_text(&format!("{}%", (t.aspect * 100.0).round() as i64));
        for (b, (dir, _, _)) in self.direction.iter().zip(DIRECTIONS) {
            if t.direction == dir && !b.is_active() {
                b.set_active(true);
            }
        }
        // A plain circle looks the same whichever way it points.
        self.direction_row.set_sensitive(!(shaped && t.roundness >= 1.0 && t.aspect >= 1.0));
        set_scale(&self.spacing, slider_from_spacing(t.spacing).round());
        self.spacing_val.set_text(&format!("{}%", (t.spacing * 100.0).round() as i64));
        self.contour_row.set_visible(ctx.tool != Tool::Blend);
        set_switch(&self.contour_on, t.contour_smoothing);
        set_scale(&self.grain, (t.grain.strength * 100.0).round());
        self.grain_val.set_text(&format!("{}%", (t.grain.strength * 100.0).round() as i64));
        set_scale(&self.grain_size, slider_from_grain_scale(t.grain.scale).round());
        self.grain_size_val.set_text(&format!("{:.1} px", t.grain.scale));
        self.grain_size_row.set_sensitive(t.grain.strength > 0.0);
    }
}

/// The footprint of `p` as it prints, upright, filling the square (`tip::tip_at`).
fn draw_footprint(cr: &cairo::Context, w: i32, h: i32, colour: gtk::gdk::RGBA, p: &BrushPreset) {
    let size = w.min(h).max(4);
    let st = Tool::Pen.style().with_preset(p);
    let Ok(mut surface) = cairo::ImageSurface::create(cairo::Format::ARgb32, size, size) else { return };
    let stride = surface.stride() as usize;
    let [red, green, blue] = [colour.red(), colour.green(), colour.blue()].map(|c| (c * 255.0).round() as u32);
    if let Ok(mut data) = surface.data() {
        let half = size as f64 * 0.5;
        for y in 0..size {
            for x in 0..size {
                let (u, v) = ((x as f64 + 0.5 - half) / half, (y as f64 + 0.5 - half) / half);
                let a = (tip_at(&st, u, v).clamp(0.0, 1.0) * 255.0).round() as u32;
                let ch = |c: u32| c * a / 255; // premultiplied
                let px = a << 24 | ch(red) << 16 | ch(green) << 8 | ch(blue);
                let at = y as usize * stride + x as usize * 4;
                data[at..at + 4].copy_from_slice(&px.to_ne_bytes());
            }
        }
    }
    surface.mark_dirty();
    let _ = cr.set_source_surface(&surface, ((w - size) / 2) as f64, ((h - size) / 2) as f64);
    let _ = cr.paint();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_spacing_slider_round_trips_and_spans_the_allowed_range() {
        assert!((spacing_from_slider(0.0) - MIN_SPACING).abs() < 1e-12);
        assert!((spacing_from_slider(100.0) - 1.0).abs() < 1e-12);
        for v in [0.0, 10.0, 25.0, 60.0, 100.0] {
            assert!((slider_from_spacing(spacing_from_slider(v)) - v).abs() < 1e-9, "{v}");
        }
        // The default spacing is somewhere the user can see, not jammed at an end.
        let at = slider_from_spacing(inku_brush::preset::DEFAULT_SPACING);
        assert!(at > 10.0 && at < 50.0, "{at}");
    }

    #[test]
    fn aspect_and_grain_sliders_round_trip_over_the_allowed_range() {
        for v in [0.0, 13.0, 50.0, 100.0] {
            assert!((slider_from_aspect(aspect_from_slider(v)) - v).abs() < 1e-9);
            assert!((slider_from_grain_scale(grain_scale_from_slider(v)) - v).abs() < 1e-9);
        }
        let p = BrushPreset::default().with(|p| {
            p.tip.aspect = aspect_from_slider(0.0);
            p.tip.grain.scale = grain_scale_from_slider(100.0);
        });
        assert_eq!(p.sanitized(), p, "the sliders' ends are values a preset may hold");
        assert!((slider_from_grain_scale(1.0) - 33.3).abs() < 0.1, "the default grain sits a third along");
    }
}
