//! Drawing a document through a camera: its tiles on the GPU compositor or through GSK, the rolled
//! view (`rolled`), and what lies under them (fill, checkerboard, rounded corners). What a window
//! adds of its own (background, overlays) goes before and after; both inku and its references
//! window show pictures with this.

mod rolled;

use self::rolled::RollBuf;
use crate::{coarser_fade, coarser_share, gpu_fit_mip, prefetch_mip_factor, prefetch_ring, texture_mip_factor, TileTex, TileTextureCache};
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*};
use inku_core::geometry::Xf;
use inku_core::looking::value_matrix;
use inku_core::view::View;
use inku_doc::LayerStack;

/// Around the canvas, where there is no living background.
pub const BACKDROP: (f32, f32, f32) = (0.13, 0.13, 0.14);

/// What transparent canvas looks like (just above the backdrop, so the canvas stays visible).
pub const TRANSPARENT: (f32, f32, f32) = (0.20, 0.20, 0.215);

/// The checkerboard on transparent canvas: the size of a square (screen pixels), and how strongly
/// the light and the dark squares show at most (opacity of white / of black).
pub const CHECKER_CELL: f32 = 14.0;
pub const CHECKER_LIGHT: f32 = 0.045;
pub const CHECKER_DARK: f32 = 0.12;

/// Set by the benchmark: every GPU frame's tile slots are read back and compared with the
/// pictures the CPU builds from the document (see `TileTextureCache::gpu_verify_frame`; very
/// slow, testing only).
pub static VERIFY_FRAMES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The benchmark's check at rest (`bench::drive`, `huge6-push`): the next frame is verified
/// strictly (see `bench::drive`) and what it found left in `REST_FINDINGS`.
pub static VERIFY_REST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static REST_FINDINGS: std::sync::Mutex<Option<RestFindings>> = std::sync::Mutex::new(None);

/// What a check at rest found in a frame drawn after the view and the drawing held still.
#[derive(Clone, Copy, Debug, Default)]
pub struct RestFindings {
    /// Tiles compared, and wrong (another picture than the document's at their level).
    pub checked: u64,
    pub wrong: u64,
    /// Tiles with something to show that showed nothing.
    pub holes: u64,
    /// Tiles shown from another zoom level than the view's.
    pub other_level: u64,
}

pub static VERIFY_COMPOSITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static VERIFY_BAD_COMPOSITES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// How tile textures are reconstructed on screen. Zoomed-out textures already contain
/// GPU-generated Lanczos3 mip images, so the final GSK sampling step is linear.
#[derive(Clone, Copy, PartialEq, Default)]
pub enum FilterMode {
    /// Lanczos3 prefiltering below 100% zoom; hard pixels at 100% and above.
    #[default]
    Smooth,
    /// Hard pixels at every zoom (a future setting; the benchmark measures it already).
    Nearest,
}

/// One frame's wishes: the camera, and what is under, around and between the layers.
pub struct Shown<'a> {
    pub view: View,
    /// The part of the widget to draw (x0, y0, x1, y1).
    pub region: (f32, f32, f32, f32),
    /// Under the layers: a colour, and how much of the checkerboard shows on it (0..1).
    pub fill: (f32, f32, f32),
    pub checker: f32,
    /// Around the canvas (its rounded corners show it): a colour, or a picture over the region.
    pub behind: ((f32, f32, f32), Option<&'a gdk::Texture>),
    /// Layers that change as a whole every frame (under a floating transform, an effect's preview).
    pub live: &'a [usize],
    /// A picture floating right above the selected layer.
    pub floating: Option<Floating<'a>>,
}

/// A picture lying on the canvas as a transform put it.
pub struct Floating<'a> {
    pub texture: &'a gdk::Texture,
    pub xf: Xf,
    pub linear: bool,
}

/// What draws a document: its tiles, ready made, and what is kept from frame to frame.
#[derive(Default)]
pub struct Scene {
    pub tiles: TileTextureCache,
    pub filter: FilterMode,
    /// The rolled view, resampled once and then only slid about while the view is panned
    /// (see `draw_rolled`).
    rolled: Option<RollBuf>,
    /// The GPU canvas's last frame: what it showed (its key) and its texture. A frame with the
    /// same key re-uses the texture without walking the tiles at all.
    last_frame: Option<(Vec<u64>, gdk::Texture)>,
    /// The cross-fade into the next coarser level (`coarser_fade`), per visible layer: the layer,
    /// that level, and where its fade started (None: not yet, its tiles are missing coarser
    /// pictures).
    fade_from: Vec<(usize, u8, Option<f64>)>,
    /// Tiles in view that had nothing to show yet in the last frame drawn by the GPU canvas.
    pub holes: u64,
}

/// The canvas corners' radius on screen: 9 px at 100%, a little bigger zoomed out, smaller
/// zoomed in; never more than a sixth of the canvas's shorter side on screen.
pub fn corner_radius(view: &View, (cw, ch): (f64, f64)) -> f64 {
    let zoom = view.zoom.max(1e-6);
    (9.0 / zoom.sqrt()).min(12.0).min(cw.min(ch) * zoom / 6.0)
}

/// From here to `restore`: canvas coordinates.
pub fn enter_canvas_space(snap: &gtk::Snapshot, v: &View) {
    snap.save();
    snap.translate(&graphene::Point::new(v.ox as f32, v.oy as f32));
    snap.rotate(v.angle as f32);
    snap.scale(v.sx() as f32, v.sy() as f32);
}

/// Draw seen through the value view (held M) at `level`: a colour matrix that keeps only the brightness.
pub fn valued(snap: &gtk::Snapshot, level: f32, draw: impl FnOnce()) {
    if level <= 0.0 {
        return draw();
    }
    snap.push_color_matrix(&graphene::Matrix::from_float(value_matrix(level)), &graphene::Vec4::zero());
    draw();
    snap.pop();
}

/// Draw in a widget's snapshot. A panic must not leave that callback (GTK calls it from C: the process
/// would abort, the drawing with it). The GPU is where a scene can fail (wgpu panics on a lost device): it
/// is given up, and the document goes on drawn by GSK.
pub fn guarded(draw: impl FnOnce()) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(draw)).is_err() {
        inku_gpu::declare_lost("a panic while drawing the canvas (see the PANIC line)");
    }
}

fn rgba((r, g, b): (f32, f32, f32)) -> gdk::RGBA {
    gdk::RGBA::new(r, g, b, 1.0)
}

/// Paint the checkerboard over `rect` (anchored at its top-left corner) with squares `cell` wide.
fn draw_checker(snap: &gtk::Snapshot, rect: &graphene::Rect, cell: f32, fade: f32) {
    if fade < 0.004 || cell <= 0.0 {
        return;
    }
    let (x, y) = (rect.x(), rect.y());
    let light = gdk::RGBA::new(1.0, 1.0, 1.0, CHECKER_LIGHT * fade);
    let dark = gdk::RGBA::new(0.0, 0.0, 0.0, CHECKER_DARK * fade);
    // One 2x2 tile, repeated by the GPU over the whole rectangle.
    let tile = graphene::Rect::new(x, y, 2.0 * cell, 2.0 * cell);
    snap.push_repeat(rect, Some(&tile));
    snap.append_color(&light, &graphene::Rect::new(x, y, cell, cell));
    snap.append_color(&light, &graphene::Rect::new(x + cell, y + cell, cell, cell));
    snap.append_color(&dark, &graphene::Rect::new(x + cell, y, cell, cell));
    snap.append_color(&dark, &graphene::Rect::new(x, y + cell, cell, cell));
    snap.pop();
}

impl Shown<'_> {
    /// The picked-up pixels over the canvas, where the transform has put them. The part that
    /// hangs over the canvas edge is dimmed: applying cuts it off.
    fn draw_floating(&self, snap: &gtk::Snapshot, doc: &LayerStack) {
        let Some(f) = self.floating.as_ref() else { return };
        let (xf, v) = (f.xf, self.view);
        let filter = if f.linear { gsk::ScalingFilter::Linear } else { gsk::ScalingFilter::Nearest };
        let paint = |snap: &gtk::Snapshot| {
            let (w, h) = (xf.w() as f32, xf.h() as f32);
            snap.save();
            let (cx, cy) = xf.center();
            snap.translate(&graphene::Point::new(cx as f32, cy as f32));
            snap.rotate(xf.angle_degrees() as f32);
            snap.scale(if xf.flip_x { -1.0 } else { 1.0 }, if xf.flip_y { -1.0 } else { 1.0 });
            snap.append_scaled_texture(f.texture, filter, &graphene::Rect::new(-w * 0.5, -h * 0.5, w, h));
            snap.restore();
        };
        // The picture, cut to a canvas-space rectangle (x0, y0, x1, y1), at some opacity.
        let clipped = |snap: &gtk::Snapshot, r: (f32, f32, f32, f32), opacity: f64| {
            if r.2 <= r.0 || r.3 <= r.1 {
                return;
            }
            snap.push_clip(&graphene::Rect::new(r.0, r.1, r.2 - r.0, r.3 - r.1));
            if opacity < 1.0 {
                snap.push_opacity(opacity);
            }
            paint(snap);
            if opacity < 1.0 {
                snap.pop();
            }
            snap.pop();
        };
        let (cw, ch) = (doc.width() as f32, doc.height() as f32);
        let bounds = xf.bounds();
        let (bx0, by0, bx1, by1) = (bounds.x0 as f32, bounds.y0 as f32, bounds.x1 as f32, bounds.y1 as f32);
        enter_canvas_space(snap, &v);
        clipped(snap, (bx0.max(0.0), by0.max(0.0), bx1.min(cw), by1.min(ch)), 1.0);
        for outside in [
            (bx0, by0, bx1, by1.min(0.0)),            // above the canvas
            (bx0, by0.max(ch), bx1, by1),             // below
            (bx0, by0.max(0.0), bx1.min(0.0), by1.min(ch)), // left
            (bx0.max(cw), by0.max(0.0), bx1, by1.min(ch)),  // right
        ] {
            clipped(snap, outside, 0.4);
        }
        snap.restore();
    }
}

/// Rounded canvas corners: the backdrop covers a quarter circle's outside at each corner.
/// The radius is a fixed-ish size on screen, so the corners always read as rounded, yet the
/// canvas pixels it hides shrink as you zoom in (about 9 px at 100%, under one at 300%+).
fn draw_corners(snap: &gtk::Snapshot, doc: &LayerStack, shown: &Shown, area: &graphene::Rect) {
    let v = shown.view;
    let zoom = v.zoom.max(1e-6);
    let (cw, ch) = (doc.width() as f64, doc.height() as f64);
    let screen = corner_radius(&v, (doc.width() as f64, doc.height() as f64));
    if screen < 0.5 {
        return;
    }
    let r = (screen / zoom) as f32; // in canvas pixels
    let e = (1.5 / zoom) as f32; // a little past the canvas edge, over its antialiasing
    // The ring between the corner's circle and one big enough to reach past the corner,
    // clipped to the corner's square: exactly the square minus the quarter disc.
    let big = (r + e) * 1.5;
    let (w, h) = (cw as f32, ch as f32);
    enter_canvas_space(snap, &v);
    let flat = rgba(shown.behind.0);
    for (cx, cy, sx, sy) in [(0.0, 0.0, 1.0, 1.0), (w, 0.0, -1.0, 1.0), (0.0, h, 1.0, -1.0), (w, h, -1.0, -1.0)] {
        // The circle's centre, r in from both edges, and the corner square (plus the slack).
        let (ox, oy) = (cx + sx * r, cy + sy * r);
        let (ax, bx) = (cx - sx * e, ox);
        let (ay, by) = (cy - sy * e, oy);
        snap.push_clip(&graphene::Rect::new(ax.min(bx), ay.min(by), (ax - bx).abs(), (ay - by).abs()));
        let outline = gsk::RoundedRect::from_rect(graphene::Rect::new(ox - big, oy - big, 2.0 * big, 2.0 * big), big);
        let width = big - r;
        if let Some(living) = shown.behind.1 {
            // The living background itself, through the corner's shape: exactly the pixels
            // around it, this very frame.
            // (GSK records a mask node's mask first, then its source.)
            snap.push_mask(gsk::MaskMode::Alpha);
            snap.append_border(&outline, &[width; 4], &[gdk::RGBA::WHITE; 4]);
            snap.pop();
            snap.save();
            // (Back to screen space: `enter_canvas_space` undone.)
            snap.scale(1.0 / v.sx() as f32, 1.0 / v.sy() as f32);
            snap.rotate(-v.angle as f32);
            snap.translate(&graphene::Point::new(-v.ox as f32, -v.oy as f32));
            snap.append_scaled_texture(living, gsk::ScalingFilter::Linear, area);
            snap.restore();
            snap.pop();
        } else {
            snap.append_border(&outline, &[width; 4], &[flat; 4]);
        }
        snap.pop();
    }
    snap.restore();
}

/// The canvas under its layers, drawn by GSK (when the GPU canvas does not draw: it finishes
/// its own). No layer is special and none is required: an empty canvas is simply
/// transparent, drawn as a slightly lighter tone than the backdrop so its extent stays visible.
fn draw_base(snap: &gtk::Snapshot, doc: &LayerStack, shown: &Shown) {
    let v = shown.view;
    let (cw, ch) = (doc.width(), doc.height());
    let aligned = v.is_axis_aligned();
    let clear = rgba(shown.fill);
    let fade = shown.checker;
    // (Snapped to whole pixels only when the picture on it is: not while gliding.)
    if aligned && !v.gliding() {
        let (px0, py0, px1, py1) = v.screen_rect(0.0, 0.0, cw as f64, ch as f64);
        let rect = graphene::Rect::new(px0 as f32, py0 as f32, (px1 - px0) as f32, (py1 - py0) as f32);
        snap.append_color(&clear, &rect);
        draw_checker(snap, &rect, CHECKER_CELL, fade);
    } else {
        enter_canvas_space(snap, &v);
        let rect = graphene::Rect::new(0.0, 0.0, cw as f32, ch as f32);
        snap.append_color(&clear, &rect);
        // (In canvas space a square is `cell / zoom` canvas pixels, so it keeps its size on screen.)
        draw_checker(snap, &rect, CHECKER_CELL / (v.zoom as f32).max(1e-6), fade);
        snap.restore();
    }
}

impl Scene {
    /// Draw the document. Ask `tiles.pending_required()` afterwards whether to draw again soon: a
    /// tile in view is then still being built for this zoom (another level stands in for it).
    pub fn draw(&mut self, snap: &gtk::Snapshot, doc: &mut LayerStack, shown: &Shown) {
        let (v, region) = (shown.view, shown.region);
        let (rx0, ry0, rx1, ry1) = region;
        let (cw, ch) = (doc.width(), doc.height());
        let aligned = v.is_axis_aligned();
        let screen = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);
        // Tiles that intersect the region (1px of slack: snapped tile rects can poke out). Once
        // the view is rolled, the region is a rotated rectangle on the canvas: take its corners.
        let (mut ax, mut ay, mut bx, mut by) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (sx, sy) in [
            (rx0 as f64 - 1.0, ry0 as f64 - 1.0),
            (rx1 as f64 + 1.0, ry0 as f64 - 1.0),
            (rx0 as f64 - 1.0, ry1 as f64 + 1.0),
            (rx1 as f64 + 1.0, ry1 as f64 + 1.0),
        ] {
            let (x, y) = v.to_canvas(sx, sy);
            (ax, ay, bx, by) = (ax.min(x), ay.min(y), bx.max(x), by.max(y));
        }
        let t = inku_doc::TILE as f64;
        let (tw, th) = doc.tile_grid();
        let tx0 = ((ax / t).floor() as i32).max(0);
        let tx1 = ((bx / t).floor() as i32).min(tw - 1);
        let ty0 = ((ay / t).floor() as i32).max(0);
        let ty1 = ((by / t).floor() as i32).min(th - 1);

        // Presentation resources are cached here, outside the document's authoritative data.
        let layer_order = doc.visible_layer_indices();
        let active_layer = doc.active_index();
        // Mip textures keep zoomed-out views within the bounded per-tile byte budget. Only if the
        // visible set still exceeds that budget do we use the cached viewport compositor.
        let tile_mip = texture_mip_factor(v.zoom, v.dpi);
        let tile_smooth = self.filter == FilterMode::Smooth;
        // Build ahead, off the UI thread: the mip level the zoom is heading for, and a ring of
        // tiles around the window for panning. (Only ever extra work for the worker: what is
        // shown is still decided by `tile_mip`, so the picture is the same as without it.)
        let tile_ring = prefetch_ring(v.zoom, v.dpi);
        let tile_ahead = prefetch_mip_factor(v.zoom, v.dpi).unwrap_or(0);
        // The GPU canvas draws any view (rolled ones too), and its texture budget is video
        // memory: when even that is short, the view is drawn from a coarser level, never dropped.
        let gpu = self.tiles.gpu_active();
        // The layers merged first (exact at every zoom), the live ones on their own between them.
        self.tiles.set_live_layers(shown.live);
        let tile_mip = if gpu {
            let positions = ((tx1 - tx0 + 1).max(0) * (ty1 - ty0 + 1).max(0)) as usize;
            gpu_fit_mip(tile_mip, positions * layer_order.len())
        } else {
            tile_mip
        };
        let mut tile_aligned = (aligned || gpu)
            && self.tiles.prepare_visible_tiles(doc, tx0, ty0, tx1, ty1, tile_mip, tile_smooth, tile_ring, tile_ahead);

        let filter = self.scaling_filter(v.zoom);
        let (buf, gut) = (inku_doc::BUF as f64, inku_doc::GUTTER as f64);

        // The GPU canvas: all tiles of all layers composited by wgpu into one texture, finished
        // with the canvas's fill, checker and outline. Otherwise GSK draws those first.
        let mut gpu_drawn = false;
        if !(tile_aligned && gpu) {
            draw_base(snap, doc, shown);
        }
        if tile_aligned && gpu {
            // While the camera glides, the tiles are placed by one continuous canvas -> screen
            // map (as for a rolled view), not snapped one by one to whole pixels: snapped tiles
            // each round differently every frame and would shimmer against each other.
            let continuous = !aligned || v.gliding();
            gpu_drawn = self.draw_tiles_gpu(snap, doc, shown, (tx0, ty0, tx1, ty1), &layer_order, active_layer, continuous);
            if !gpu_drawn {
                draw_base(snap, doc, shown);
                // The compositor gave up (and switched itself off): this frame, and every later
                // one, is drawn by the GSK tile path.
                tile_aligned = aligned && self.tiles.prepare_visible_tiles(
                    doc,
                    tx0,
                    ty0,
                    tx1,
                    ty1,
                    tile_mip,
                    tile_smooth,
                    tile_ring,
                    tile_ahead,
                );
            }
        }

        if gpu_drawn {
            // (Drawn above, floating transform included.)
        } else if tile_aligned {
            // Rolled by a multiple of 90 degrees (or not at all): tile edges are snapped to whole
            // device pixels, and each texture is turned and mirrored about its own centre.
            let turned_or_mirrored = v.angle != 0.0 || v.flip_x || v.flip_y;
            let (fx, fy) = (v.sx().signum() as f32, v.sy().signum() as f32);
            let swapped = v.cos_sin().0 == 0.0; // a quarter or three quarters: x and y trade places
            // One tile position: its textures (with their opacities, bottom first) in its snapped
            // screen rectangle (see `View::snap_with_texture`).
            let draw_tile = |snap: &gtk::Snapshot, ([sx0, sy0, sx1, sy1], [qx0, qy0, qx1, qy1]): ([f64; 4], [f64; 4]), textures: &[(f64, gdk::Texture)]| {
                let (qw, qh) = (qx1 - qx0, qy1 - qy0);
                snap.push_clip(&graphene::Rect::new(sx0 as f32, sy0 as f32, (sx1 - sx0) as f32, (sy1 - sy0) as f32));
                let dest = if turned_or_mirrored {
                    snap.save();
                    snap.translate(&graphene::Point::new((qx0 + qw * 0.5) as f32, (qy0 + qh * 0.5) as f32));
                    snap.rotate(v.angle as f32);
                    snap.scale(fx, fy);
                    // The texture's own width and height: on screen they trade places when the
                    // picture lies on its side.
                    let (lw, lh) = if swapped { (qh, qw) } else { (qw, qh) };
                    graphene::Rect::new((-lw * 0.5) as f32, (-lh * 0.5) as f32, lw as f32, lh as f32)
                } else {
                    graphene::Rect::new(qx0 as f32, qy0 as f32, qw as f32, qh as f32)
                };
                for (opacity, tex) in textures {
                    if *opacity < 1.0 {
                        snap.push_opacity(*opacity);
                    }
                    snap.append_scaled_texture(tex, filter, &dest);
                    if *opacity < 1.0 {
                        snap.pop();
                    }
                }
                if turned_or_mirrored {
                    snap.restore();
                }
                snap.pop();
            };
            // Composite one complete layer at a time. This matters for rolled views where
            // neighbouring tile clips overlap slightly to hide seams.
            // The floating transform belongs to the selected layer: it is drawn right after the last
            // visible layer at or below it (before everything if there is none), so layers above
            // it still cover it. (A hidden selected layer is skipped by `layer_order`, hence `<=`.)
            let float_after = shown.floating.is_some().then(|| layer_order.iter().copied().rfind(|&i| i <= active_layer)).flatten();
            if shown.floating.is_some() && float_after.is_none() {
                shown.draw_floating(snap, doc);
            }
            // Nothing floats between the layers: draw tile position by position, every layer of a
            // position inside ONE clip, with the geometry worked out once. Snapped tile rects never
            // overlap in these views, so this is the same picture as layer by layer, with a
            // fraction of the scene nodes (a 4096 px canvas of 5 layers at 1/2 zoom is ~1,300
            // tile textures: 1 clip per position instead of 5 halves what GTK has to walk and
            // draw every frame).
            let grouped = float_after.is_none() && shown.floating.is_none();
            if grouped {
                let opacities: Vec<f64> = layer_order.iter().map(|&i| doc.layer_opacity(i)).collect();
                let mut layers_here: Vec<(f64, gdk::Texture)> = Vec::with_capacity(layer_order.len());
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        layers_here.clear();
                        for (slot, &layer_index) in layer_order.iter().enumerate() {
                            if let Some(TileTex::Gdk(tex)) = self.tiles.tile_texture(doc, layer_index, tx, ty) {
                                layers_here.push((opacities[slot], tex));
                            }
                        }
                        if layers_here.is_empty() {
                            continue;
                        }
                        let (c0x, c0y) = ((tx * inku_doc::TILE) as f64, (ty * inku_doc::TILE) as f64);
                        let (c1x, c1y) = (((tx + 1) * inku_doc::TILE).min(cw) as f64, ((ty + 1) * inku_doc::TILE).min(ch) as f64);
                        let Some(place) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else { continue };
                        draw_tile(snap, place, &layers_here);
                    }
                }
            } else {
            for &layer_index in &layer_order {
                let layer_opacity = doc.layer_opacity(layer_index);
                if layer_opacity < 1.0 {
                    snap.push_opacity(layer_opacity);
                }
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let Some(TileTex::Gdk(tex)) = self.tiles.tile_texture(doc, layer_index, tx, ty) else { continue };
                        // The tile's canvas rect, and where it lands on screen (snapped to whole
                        // *device* pixels, which on a 125% screen are not whole logical ones;
                        // neighbours share the exact same snapped edge: no gaps, no overlap, no seam).
                        let (c0x, c0y) = ((tx * inku_doc::TILE) as f64, (ty * inku_doc::TILE) as f64);
                        let (c1x, c1y) = (((tx + 1) * inku_doc::TILE).min(cw) as f64, ((ty + 1) * inku_doc::TILE).min(ch) as f64);
                        let Some(place) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else { continue };
                        draw_tile(snap, place, &[(1.0, tex)]);
                    }
                }
                if layer_opacity < 1.0 {
                    snap.pop();
                }
                if float_after == Some(layer_index) {
                    shown.draw_floating(snap, doc);
                }
            }
            }
        } else {
            // Used for arbitrary rotations and, as a last resort, when even reduced visible tile
            // textures exceed the bounded byte budget. The cached viewport image avoids tile churn.
            self.draw_rolled(snap, doc, shown);
        }
        // (The floating transform was drawn above, between the layers it belongs between.)
        if !gpu_drawn {
            draw_corners(snap, doc, shown, &screen);
        }
    }

    /// The final sampling step for tiles. Lanczos3 is already baked into zoomed-out mip textures.
    pub fn scaling_filter(&self, zoom: f64) -> gsk::ScalingFilter {
        match self.filter {
            FilterMode::Smooth if zoom < 1.0 => gsk::ScalingFilter::Linear,
            _ => gsk::ScalingFilter::Nearest,
        }
    }

    /// The tiles of the region drawn by the GPU canvas compositor (`inku_compositor`): every tile
    /// of every visible layer composited into one texture, appended as a single node. A running
    /// transform's floating picture is drawn in the same pass, between the layers it belongs
    /// between. Upright views (quarter turns and mirrors included) place tiles on whole device
    /// pixels like the GSK path; a freely rolled view draws them in canvas space through the
    /// view's matrix (shared tile edges, gutters under the filter: no seams). False if the
    /// compositor failed (it has switched itself off).
    fn draw_tiles_gpu(
        &mut self,
        snap: &gtk::Snapshot,
        doc: &mut LayerStack,
        shown: &Shown,
        (tx0, ty0, tx1, ty1): (i32, i32, i32, i32),
        layer_order: &[usize],
        active_layer: usize,
        rolled: bool,
    ) -> bool {
        use inku_compositor::{Affine, CanvasShape, Finish, FloatDraw, Frame, FrameView};
        let (v, region) = (shown.view, shown.region);
        let (cw, ch) = (doc.width(), doc.height());
        let (buf, gut) = (inku_doc::BUF as f64, inku_doc::GUTTER as f64);
        let (rx0, ry0, rx1, ry1) = region;
        let rect = graphene::Rect::new(rx0, ry0, rx1 - rx0, ry1 - ry0);

        // The floating transform: its picture goes to the GPU once per session.
        if shown.floating.is_none() {
            self.tiles.gpu_clear_float();
        }
        let float = match shown.floating.as_ref() {
            Some(f) => {
                let id = f.texture.as_ptr() as usize as u64;
                if !self.tiles.gpu_set_float(id, f.texture) {
                    return false;
                }
                let xf = f.xf;
                let (w, h) = (xf.w() as f64, xf.h() as f64);
                let (cx, cy) = xf.center();
                let (sn, cs) = xf.angle_rad().sin_cos();
                let (fx, fy) = (if xf.flip_x { -1.0 } else { 1.0 }, if xf.flip_y { -1.0 } else { 1.0 });
                // Own space: the picture centred on the origin, unturned and unmirrored.
                let to_canvas = move |x: f64, y: f64| {
                    let (x, y) = (x * fx, y * fy);
                    (cx + x * cs - y * sn, cy + x * sn + y * cs)
                };
                let to_screen = |x: f64, y: f64| {
                    let (px, py) = to_canvas(x, y);
                    let (sx, sy) = v.to_screen(px, py);
                    (sx - rx0 as f64, sy - ry0 as f64)
                };
                // (After the selected layer: in the projection, after its segment.)
                let after = match self.tiles.shown_layers() {
                    // (A hidden live layer is not drawn: not counted.)
                    Some(shown) => shown
                        .iter()
                        .filter(|(index, layers)| layers.end <= active_layer + 1 && (*index != layers.start || layer_order.contains(index)))
                        .count(),
                    None => layer_order.iter().filter(|&&i| i <= active_layer).count(),
                };
                Some((
                    after,
                    FloatDraw {
                        id,
                        rect: [(-w * 0.5) as f32, (-h * 0.5) as f32, (w * 0.5) as f32, (h * 0.5) as f32],
                        to_screen: Affine::from_fn(to_screen),
                        to_canvas: Affine::from_fn(to_canvas),
                        outside_opacity: 0.4,
                        canvas: [cw as f32, ch as f32],
                        linear: f.linear,
                    },
                ))
            }
            None => None,
        };

        // The canvas's own look (fill, fading checker) and outline, finished by the GPU too: one
        // antialiased edge for everything, in any shape, nothing of it left to GSK.
        let finish = {
            let fade = shown.checker;
            let (light, dark) = if fade < 0.004 { (0.0, 0.0) } else { (CHECKER_LIGHT * fade, CHECKER_DARK * fade) };
            let radius = corner_radius(&v, (doc.width() as f64, doc.height() as f64)) as f32;
            let fill = [shown.fill.0, shown.fill.1, shown.fill.2];
            let scale = v.dpi.max(1.0) as f32;
            if rolled {
                // Moving freely (or rolled): the outline is the canvas's, in canvas pixels.
                let zoom = v.zoom.max(1e-6) as f32;
                Finish {
                    to_shape: Affine::from_fn(|x, y| v.to_canvas(x + rx0 as f64, y + ry0 as f64)),
                    px: zoom * scale,
                    shape: CanvasShape::RoundedRect { rect: [0.0, 0.0, cw as f32, ch as f32], radius: radius / zoom },
                    snapped: false,
                    fill,
                    checker: (CHECKER_CELL / zoom, light, dark),
                }
            } else {
                // Snapped: the outline is the canvas's whole-pixel rectangle on screen.
                let (px0, py0, px1, py1) = v.screen_rect(0.0, 0.0, cw as f64, ch as f64);
                let rect = [px0 as f32 - rx0, py0 as f32 - ry0, px1 as f32 - rx0, py1 as f32 - ry0];
                Finish {
                    to_shape: Affine::IDENTITY,
                    px: scale,
                    shape: CanvasShape::RoundedRect { rect, radius },
                    snapped: true,
                    fill,
                    checker: (CHECKER_CELL, light, dark),
                }
            }
        };

        // Nothing that shapes the picture changed since the last frame (the cursor moved, an
        // overlay animates...): show the same texture again. On a huge canvas this skips walking
        // thousands of tiles every frame.
        let key = {
            let (stamp_a, stamp_b, stamp_c) = self.tiles.content_stamp();
            let mut key = vec![
                doc.document_id(),
                doc.composite_stamp(),
                doc.render_structure_stamp(),
                stamp_a,
                stamp_b,
                stamp_c as u64,
                ((tx0 as u64) << 48) ^ ((ty0 as u64) << 32) ^ ((tx1 as u64) << 16) ^ ty1 as u64,
                (self.scaling_filter(v.zoom) == gsk::ScalingFilter::Linear) as u64,
                rolled as u64,
                self.tiles.projection_shown() as u64,
            ];
            for (index, layers) in self.tiles.shown_layers().unwrap_or_default() {
                key.extend([index as u64, layers.start as u64, layers.end as u64]);
            }
            key.extend(
                [v.zoom, v.ox, v.oy, v.angle, v.dpi, v.sx(), v.sy(), rx0 as f64, ry0 as f64, rx1 as f64, ry1 as f64]
                    .map(f64::to_bits),
            );
            for &layer in layer_order {
                key.push(layer as u64);
                key.push(doc.layer_opacity(layer).to_bits());
            }
            key.extend([finish.fill[0], finish.fill[1], finish.fill[2], finish.checker.1, finish.checker.2, finish.px].map(|x| x.to_bits() as u64));
            let CanvasShape::RoundedRect { rect, radius } = finish.shape;
            key.extend(rect.iter().chain([&radius]).map(|x| x.to_bits() as u64));
            if let Some((after, f)) = &float {
                key.push(*after as u64);
                key.push(f.id);
                key.push(f.linear as u64);
                key.extend(f.to_screen.m.iter().chain(&f.to_screen.t).map(|x| x.to_bits() as u64));
            }
            key
        };
        // (A check at rest needs the frame drawn, not the last one again.)
        if let Some((last_key, texture)) = self.last_frame.as_ref()
            && *last_key == key
            && !VERIFY_REST.load(std::sync::atomic::Ordering::Relaxed)
        {
            snap.append_texture(texture, &rect);
            return true;
        }

        // What each tile position draws: in screen space (upright views) the tile's own snapped
        // rectangle and where its whole texture, gutter included, goes; in canvas space (rolled)
        // simply the tile's canvas rectangle and its texture's.
        let mut places: Vec<(i32, i32, [f32; 4], [f32; 4])> = Vec::new();
        for ty in ty0..=ty1 {
            for tx in tx0..=tx1 {
                let (c0x, c0y) = ((tx * inku_doc::TILE) as f64, (ty * inku_doc::TILE) as f64);
                let (c1x, c1y) = (((tx + 1) * inku_doc::TILE).min(cw) as f64, ((ty + 1) * inku_doc::TILE).min(ch) as f64);
                if rolled {
                    let r = [c0x as f32, c0y as f32, c1x as f32, c1y as f32];
                    let q = [(c0x - gut) as f32, (c0y - gut) as f32, buf as f32, buf as f32];
                    places.push((tx, ty, r, q));
                    continue;
                }
                let Some(([sx0, sy0, sx1, sy1], [qx0, qy0, qx1, qy1])) = v.snap_with_texture((c0x, c0y), (c1x, c1y), (c0x - gut, c0y - gut), buf) else {
                    continue;
                };
                let clip = [(sx0 as f32 - rx0), (sy0 as f32 - ry0), (sx1 as f32 - rx0), (sy1 as f32 - ry0)];
                let quad = [(qx0 as f32 - rx0), (qy0 as f32 - ry0), (qx1 - qx0) as f32, (qy1 - qy0) as f32];
                places.push((tx, ty, clip, quad));
            }
        }

        self.holes = 0;
        let mut frame = Frame {
            layers: Vec::with_capacity(layer_order.len()),
            space: rolled.then(|| {
                Affine::from_fn(|x, y| {
                    let (sx, sy) = v.to_screen(x, y);
                    (sx - rx0 as f64, sy - ry0 as f64)
                })
            }),
            float,
            finish: Some(finish),
        };
        let rest = VERIFY_REST.swap(false, std::sync::atomic::Ordering::Relaxed);
        let verify = rest || VERIFY_FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let level_exp = self.tiles.mip_factor().max(1).trailing_zeros() as u8;
        let mut other_level = 0u64;
        // Close to the switch to the next coarser level, that level is cross-faded in: per layer,
        // from the frame all its visible tiles have their coarser picture (tiles fading at
        // different times would show the tile grid), squeezed into the rest of the fade.
        let fade = coarser_fade(v.zoom, v.dpi, self.tiles.mip_factor());
        self.fade_from.retain(|&(_, factor, _)| fade.is_some_and(|(f, _)| f == factor));
        let mut drawn = Vec::new();
        // The merged layers (one picture per position; a live layer on its own, at its opacity),
        // or each layer (see `projection`).
        let pictures: Vec<(usize, f32)> = match self.tiles.shown_layers() {
            Some(shown) => shown
                .into_iter()
                .filter_map(|(index, layers)| {
                    if index != layers.start {
                        Some((index, 1.0)) // (a group)
                    } else {
                        layer_order.contains(&index).then(|| (index, doc.layer_opacity(index) as f32))
                    }
                })
                .collect(),
            None => layer_order.iter().map(|&i| (i, doc.layer_opacity(i) as f32)).collect(),
        };
        for &(layer_index, opacity) in &pictures {
            let mut tiles = Vec::with_capacity(places.len());
            let mut partners = Vec::new();
            for &(tx, ty, clip, quad) in &places {
                match self.tiles.tile_texture(doc, layer_index, tx, ty) {
                    Some(TileTex::Gpu(slot)) => {
                        if verify {
                            drawn.push((layer_index, tx, ty, slot.clone()));
                            other_level += u64::from(slot.exp() != level_exp);
                        }
                        // (Only over the tile's own level: not over a stand-in from another.)
                        if let Some((factor, _)) = fade
                            && slot.exp() + 1 == factor.trailing_zeros() as u8
                        {
                            partners.push((tiles.len(), self.tiles.coarser_slot(doc, layer_index, tx, ty, factor)));
                        }
                        tiles.push((slot, clip, quad, None))
                    }
                    // (No metadata = an empty tile: nothing to show, not a hole.)
                    _ if self.tiles.has_picture(doc, layer_index, tx, ty) => self.holes += 1,
                    _ => {}
                }
            }
            if let Some((factor, t)) = fade {
                let whole = partners.iter().all(|(_, p)| p.is_some());
                let record = self.fade_from.iter().position(|&(layer, _, _)| layer == layer_index);
                let from = match record.map(|i| &mut self.fade_from[i].2) {
                    Some(from) => {
                        if from.is_none() && whole {
                            *from = Some(t);
                        }
                        *from
                    }
                    None => {
                        let from = whole.then_some(0.0);
                        self.fade_from.push((layer_index, factor, from));
                        from
                    }
                };
                // (Once started, a fade goes on; tiles that come into view without their coarser
                // picture yet are drawn without it.)
                let share = from.map_or(0.0, |from| coarser_share(t, from));
                if share > 0.0 {
                    for (i, partner) in partners {
                        tiles[i].3 = partner.map(|p| (p, share));
                    }
                }
            }
            frame.layers.push((opacity, tiles));
        }
        if self.holes > 0 {
            inku_diag::perf::tile_holes(self.holes);
        }
        if verify && !drawn.is_empty() {
            let (checked, bad) = self.tiles.gpu_verify_frame(doc, &drawn, rest);
            inku_diag::perf::frame_tiles_verified(checked, bad);
            if rest {
                *REST_FINDINGS.lock().unwrap() = Some(RestFindings { checked, wrong: bad, holes: self.holes, other_level });
            }
        }
        let (c, s) = v.cos_sin();
        let view = FrameView {
            size: (rx1 - rx0, ry1 - ry0),
            scale: v.dpi.max(1.0) as f32,
            turn: (c.round() as f32, s.round() as f32),
            flip: (v.sx().signum() as f32, v.sy().signum() as f32),
            linear: self.scaling_filter(v.zoom) == gsk::ScalingFilter::Linear,
        };
        self.last_frame = None;
        let Some(texture) = self.tiles.gpu_render(view, &frame) else { return false };
        snap.append_texture(&texture, &rect);
        if verify && shown.floating.is_none() {
            self.verify_composite(doc, v, rx0, ry0);
        }
        // (Keyed after the tiles were walked: drawing may have uploaded prepared pictures.)
        let mut key = key;
        let (stamp_a, stamp_b, stamp_c) = self.tiles.content_stamp();
        key[3] = stamp_a;
        key[4] = stamp_b;
        key[5] = stamp_c as u64;
        self.last_frame = Some((key, texture));
        true
    }

    /// Verification: compare the composited frame with the document sampled on the CPU at the
    /// same view, in 8 x 8 device-pixel blocks (filters differ in detail; a misplaced or wrong
    /// tile differs everywhere it lies). Logs frames where blocks disagree.
    fn verify_composite(&mut self, doc: &LayerStack, v: View, rx0: f32, ry0: f32) {
        let Some((got, w, h)) = self.tiles.gpu_read_last_frame() else { return };
        let scale = v.dpi.max(1.0);
        let at = |x: f64, y: f64| v.to_canvas(rx0 as f64 + x / scale, ry0 as f64 + y / scale);
        let want = doc.sample_area(w as usize, h as usize, 2, at);
        let (bw, bh) = (w as usize / 8, h as usize / 8);
        let mut bad = 0usize;
        let mut first = None;
        for by in 0..bh {
            for bx in 0..bw {
                let mut d = [0i64; 4];
                for y in by * 8..by * 8 + 8 {
                    for x in bx * 8..bx * 8 + 8 {
                        let i = (y * w as usize + x) * 4;
                        for c in 0..4 {
                            d[c] += got[i + c] as i64 - want[i + c] as i64;
                        }
                    }
                }
                if d.iter().any(|d| d.abs() / 64 > 40) {
                    bad += 1;
                    first.get_or_insert((bx * 8, by * 8));
                }
            }
        }
        VERIFY_COMPOSITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if bad * 100 > bw * bh {
            let n = VERIFY_BAD_COMPOSITES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "composite verify: {bad} of {} blocks differ (first at {first:?}); zoom {:.4} off ({:.1},{:.1}) gliding {} angle {} mip {}; stale tiles this frame {} (longest run {}, old pictures so far {})",
                bw * bh, v.zoom, v.ox, v.oy, v.gliding(), v.angle, texture_mip_factor(v.zoom, v.dpi),
                self.tiles.verify_frame_stale, self.tiles.verify_stale_max, self.tiles.verify_ancient
            );
            if n < 4 {
                let dir = std::env::var("INKU_BENCH_SHOTS").unwrap_or_else(|_| "/tmp".into());
                let save = |name: &str, px: &[u8]| {
                    let bytes = glib::Bytes::from(px);
                    let tex = gdk::MemoryTexture::new(w as i32, h as i32, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, w as usize * 4);
                    let _ = tex.save_to_png(format!("{dir}/verify-{n}-{name}.png"));
                };
                save("gpu", &got);
                save("cpu", &want);
            }
        }
    }
}
