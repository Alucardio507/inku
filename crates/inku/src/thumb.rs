//! Small thumbnails drawn by GSK on the GPU (the dock's navigator and layer previews): the
//! picture is a texture made once per change of it, and the breathing transparency checker
//! under it is a repeat of a tiny pre-dithered tile picked by the fade level. Nothing is
//! rasterised on the CPU per frame, and a thumbnail is only redrawn when the level changes
//! (see `canvas::CHECKER_LEVELS`) or its picture did.
//!
//! The checker's whole fade spans just 6-9 levels of 8-bit colour, so drawn plainly every
//! pixel steps at once, about once a second (a visible tick at any refresh rate). The tiles
//! carry a fixed ordered dither (under half a level), so neighbouring pixels cross each level
//! at different moments and the fade reads as continuous, as the canvas's finish pass does.

use gtk4 as gtk;
use gtk::subclass::prelude::*;
use gtk::{gdk, glib, graphene, gsk, prelude::*};
use std::cell::RefCell;
use std::collections::HashMap;

use crate::canvas::{level_fade, CHECKER_LEVELS};

/// Thumbnails use every second checker level: at their size the dithered fade looks the same,
/// and they redraw half as often (at most ~34 times a second, about as often as the old fixed
/// 25 fps, but in step with the canvas and without its stutter).
const LEVEL_STEP: u32 = 2;

fn checker_level(now_us: i64) -> u32 {
    crate::canvas::checker_level(now_us) / LEVEL_STEP * LEVEL_STEP
}

type Paint = Box<dyn Fn(&Thumb, &gtk::Snapshot, f32, f32)>;

mod imp {
    use super::*;

    #[derive(Default)]
    pub struct Thumb {
        pub paint: RefCell<Option<Paint>>,
        pub size: std::cell::Cell<(i32, i32)>,
        pub tick: RefCell<Option<gtk::TickCallbackId>>,
        /// The checker level last drawn (`u32::MAX`: none yet).
        pub level: std::cell::Cell<u32>,
        /// Draw again next frame though the level did not change (see `Thumb::redraw_soon`).
        pub pending: std::cell::Cell<bool>,
    }

    #[glib::object_subclass]
    impl ObjectSubclass for Thumb {
        const NAME: &'static str = "InkThumb";
        type Type = super::Thumb;
        type ParentType = gtk::Widget;
    }

    impl ObjectImpl for Thumb {}

    impl WidgetImpl for Thumb {
        fn measure(&self, orientation: gtk::Orientation, _for_size: i32) -> (i32, i32, i32, i32) {
            let (w, h) = self.size.get();
            let v = if orientation == gtk::Orientation::Horizontal { w } else { h };
            (v, v, -1, -1)
        }

        fn snapshot(&self, snap: &gtk::Snapshot) {
            let obj = self.obj();
            if let Some(paint) = self.paint.borrow().as_ref() {
                paint(&obj, snap, obj.width() as f32, obj.height() as f32);
            }
        }

        // While shown, redrawn on the first frame of each new checker level; no tick while hidden.
        fn map(&self) {
            self.parent_map();
            self.level.set(u32::MAX);
            let id = self.obj().add_tick_callback(|w, clock| {
                let imp = w.imp();
                let level = checker_level(inku_ui::pacing::frame_time(clock));
                if level != imp.level.get() || imp.pending.replace(false) {
                    w.queue_draw();
                }
                glib::ControlFlow::Continue
            });
            if let Some(old) = self.tick.replace(Some(id)) {
                old.remove();
            }
        }

        fn unmap(&self) {
            if let Some(id) = self.tick.take() {
                id.remove();
            }
            self.parent_unmap();
        }
    }
}

glib::wrapper! {
    pub struct Thumb(ObjectSubclass<imp::Thumb>)
        @extends gtk::Widget,
        @implements gtk::Accessible, gtk::Buildable, gtk::ConstraintTarget;
}

impl Thumb {
    /// A thumbnail `width` x `height` logical pixels, drawn by `paint(widget, snapshot, w, h)`.
    pub fn new(width: i32, height: i32, paint: impl Fn(&Thumb, &gtk::Snapshot, f32, f32) + 'static) -> Self {
        let thumb: Self = glib::Object::new();
        thumb.imp().size.set((width, height));
        *thumb.imp().paint.borrow_mut() = Some(Box::new(paint));
        thumb.set_overflow(gtk::Overflow::Hidden); // CSS rounded corners clip the picture
        thumb
    }

    /// The checker level for the frame being drawn (the frame clock's time, in step with the
    /// canvas). Remembered as drawn.
    pub fn checker_level(&self) -> u32 {
        let now = self.frame_clock().map_or_else(glib::monotonic_time, |c| inku_ui::pacing::frame_time(&c));
        let level = checker_level(now);
        self.imp().level.set(level);
        level
    }

    /// Ask for another draw on the next frame (a picture that could not be remade yet).
    pub fn redraw_soon(&self) {
        self.imp().pending.set(true);
    }
}

/// A texture of premultiplied RGBA8 pixels (made once per picture, then reused every frame).
pub fn texture(width: u32, height: u32, rgba: &[u8]) -> Option<gdk::Texture> {
    let len = width as usize * height as usize * 4;
    if width == 0 || height == 0 || rgba.len() < len {
        return None;
    }
    let bytes = glib::Bytes::from(&rgba[..len]);
    Some(gdk::MemoryTexture::new(width as i32, height as i32, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, width as usize * 4).upcast())
}

/// A finished cairo image surface as a texture (cairo's ARGB32: premultiplied, native-endian
/// 32-bit pixels). For pictures drawn with cairo once and then shown many times: GSK rasterises
/// a cairo or path node on the CPU again on every frame it draws it.
pub fn cairo_texture(mut surface: gtk::cairo::ImageSurface) -> Option<gdk::Texture> {
    surface.flush();
    let (w, h, stride) = (surface.width(), surface.height(), surface.stride() as usize);
    let data = surface.data().ok()?;
    let format = if cfg!(target_endian = "little") { gdk::MemoryFormat::B8g8r8a8Premultiplied } else { gdk::MemoryFormat::A8r8g8b8Premultiplied };
    Some(gdk::MemoryTexture::new(w, h, format, &glib::Bytes::from(&data[..]), stride).upcast())
}

/// The picture scaled into `rect` (linear filtering, like the cairo previews before).
pub fn append_picture(snap: &gtk::Snapshot, texture: &gdk::Texture, rect: &graphene::Rect) {
    snap.append_scaled_texture(texture, gsk::ScalingFilter::Linear, rect);
}

/// Clips what is drawn next to `rect` with rounded corners; `snap.pop()` ends it.
pub fn push_rounded_clip(snap: &gtk::Snapshot, rect: &graphene::Rect, radius: f32) {
    let r = radius.min(rect.width() * 0.5).min(rect.height() * 0.5).max(0.0);
    let corner = graphene::Size::new(r, r);
    snap.push_rounded_clip(&gsk::RoundedRect::new(*rect, corner, corner, corner, corner));
}

/// The canvas's transparent-paper tone with the breathing checker over `rect` (anchored at its
/// top-left corner), squares `cell` logical pixels wide, at a fade `level`. `scale` is the
/// widget's scale factor, so the tile's pixels are device pixels.
pub fn append_checker(snap: &gtk::Snapshot, rect: &graphene::Rect, cell: u32, scale: i32, level: u32) {
    if rect.width() <= 0.0 || rect.height() <= 0.0 {
        return;
    }
    let level = level.min(CHECKER_LEVELS - 1);
    let tile = checker_tile(cell, scale.max(1) as u32, level);
    let side = 2.0 * cell as f32;
    let child = graphene::Rect::new(rect.x(), rect.y(), side, side);
    snap.push_repeat(rect, Some(&child));
    snap.append_scaled_texture(&tile, gsk::ScalingFilter::Nearest, &child);
    snap.pop();
}

/// One 2 x 2-cell tile of the checker at a fade level, dithered; made once and kept.
fn checker_tile(cell: u32, scale: u32, level: u32) -> gdk::Texture {
    thread_local! {
        static TILES: RefCell<HashMap<(u32, u32, u32), gdk::Texture>> = RefCell::new(HashMap::new());
    }
    TILES.with(|tiles| {
        tiles
            .borrow_mut()
            .entry((cell, scale, level))
            .or_insert_with(|| {
                let pixels = checker_pixels(cell * scale, level_fade(level));
                let side = 2 * cell * scale;
                let bytes = glib::Bytes::from_owned(pixels);
                gdk::MemoryTexture::new(side as i32, side as i32, gdk::MemoryFormat::R8g8b8a8, &bytes, side as usize * 4).upcast()
            })
            .clone()
    })
}

/// The pixels (RGBA8, opaque) of a tile whose cells are `cell` pixels wide: the same blend as
/// the canvas (white over the light cells, black over the dark ones, in sRGB-encoded values),
/// plus a fixed 8 x 8 ordered dither of under half a level.
fn checker_pixels(cell: u32, fade: f32) -> Vec<u8> {
    const BAYER: [u8; 64] = [
        0, 32, 8, 40, 2, 34, 10, 42, 48, 16, 56, 24, 50, 18, 58, 26, 12, 44, 4, 36, 14, 46, 6, 38, 60, 28, 52, 20, 62, 30, 54, 22, 3, 35, 11, 43, 1,
        33, 9, 41, 51, 19, 59, 27, 49, 17, 57, 25, 15, 47, 7, 39, 13, 45, 5, 37, 63, 31, 55, 23, 61, 29, 53, 21,
    ];
    let (light, dark) = if fade < 0.004 { (0.0, 0.0) } else { (crate::canvas::CHECKER_LIGHT * fade, crate::canvas::CHECKER_DARK * fade) };
    let base = crate::canvas::TRANSPARENT;
    let side = 2 * cell;
    let mut out = Vec::with_capacity((side * side * 4) as usize);
    for y in 0..side {
        for x in 0..side {
            let dither = if light > 0.0 { (BAYER[((y & 7) * 8 + (x & 7)) as usize] as f32 + 0.5) / 64.0 - 0.5 } else { 0.0 };
            let odd = ((x / cell) + (y / cell)) & 1 == 1;
            for c in [base.0, base.1, base.2] {
                let v = if odd { c * (1.0 - dark) } else { c + (1.0 - c) * light };
                out.push((v * 255.0 + dither * 0.98).round().clamp(0.0, 255.0) as u8);
            }
            out.push(255);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::checker_pixels;

    #[test]
    fn checker_tile_is_flat_paper_when_faded_out_and_dithered_between_levels() {
        let off = checker_pixels(4, 0.0);
        assert!(off.chunks(4).all(|p| p == off[..4].to_vec().as_slice()), "no checker, no dither: one flat tone");
        // Part way, a light cell's pixels straddle two neighbouring levels (dithered, not stepped).
        let mid = checker_pixels(4, 0.37);
        let light: Vec<u8> = (0..4).flat_map(|y| (0..4).map(move |x| (y * 8 + x) * 4)).map(|i| mid[i]).collect();
        let (lo, hi) = (*light.iter().min().unwrap(), *light.iter().max().unwrap());
        assert_eq!(hi - lo, 1, "two levels mixed: {light:?}");
    }
}
