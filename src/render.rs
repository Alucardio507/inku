//! GTK/GDK presentation resources for document tiles.
//!
//! This cache is intentionally disposable: it owns textures derived from read-only document
//! pixels, while the document engine knows only tile contents, identity and revisions.

use crate::doc::{self, LayerStack};
use crate::raster::IRect;
use gtk4::{cairo, gdk, glib};
use gtk4::glib::object::Cast;
use std::collections::{HashMap, HashSet};

use crate::compute::par_map;

/// The tile payload cache stays bounded to the memory used by 1,024 full-resolution tile
/// textures (about 316 MiB at 288 × 288 RGBA8). At zoomed-out views, cached mip textures use
/// substantially more visible tiles to stay on the GPU path.
const MAX_TILE_CACHE_BYTES: usize = 1024 * (doc::BUF as usize) * (doc::BUF as usize) * 4;
/// Bound GSK node count independently from texture memory. Mips make individual textures
/// smaller, but thousands of tiny texture nodes still overwhelm scene construction/compositing.
const MAX_VISIBLE_TILE_NODES: usize = 8192;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct TileKey {
    document_id: u64,
    layer_id: u64,
    tile_index: usize,
    mip_factor: u8,
    smooth: bool,
}

struct CachedTexture {
    revision: u64,
    texture: gdk::Texture,
}

struct PreparedTile {
    revision: u64,
    damage: IRect,
    bytes: glib::Bytes,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ViewSignature {
    document_id: u64,
    structure_stamp: u64,
    tx0: i32,
    ty0: i32,
    tx1: i32,
    ty1: i32,
    mip_factor: u8,
    smooth: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct VisibleSignature {
    document_id: u64,
    composite_stamp: u64,
    tx0: i32,
    ty0: i32,
    tx1: i32,
    ty1: i32,
    mip_factor: u8,
    smooth: bool,
}

/// Pick a power-of-two source reduction that leaves roughly one texture pixel per device pixel.
/// The factor is capped at 16, matching the document's 16-pixel gutters and keeping the tile
/// texture dimensions integral. A higher-resolution texture is still used for magnified views.
pub(crate) fn texture_mip_factor(zoom: f64, dpi: f64) -> u8 {
    let device_scale = zoom * dpi;
    if !device_scale.is_finite() || device_scale >= 1.0 {
        return 1;
    }
    if device_scale <= 0.0 {
        return 16;
    }
    let exponent = (-device_scale.log2()).floor().clamp(0.0, 4.0) as u32;
    1u8 << exponent
}

/// Renderer-owned upload storage. Do not retain the document's Arc in a GBytes texture: doing so
/// makes every visible tile permanently shared and forces copy-on-write to clone the full tile
/// on the next brush edit. Upload bytes are prepared off the GTK thread and are disposable.
struct OwnedTilePixels(Vec<u32>);

impl AsRef<[u8]> for OwnedTilePixels {
    fn as_ref(&self) -> &[u8] {
        doc::as_bytes(self.0.as_slice())
    }
}

#[derive(Default)]
pub(crate) struct TileTextureCache {
    // Revision is stored in each value instead of the hash key. A tile edit therefore replaces
    // one slot in O(1), rather than scanning every cached texture to find its old revision.
    textures: HashMap<TileKey, CachedTexture>,
    prepared: HashMap<TileKey, PreparedTile>,
    /// A frame with the same document content and visible tile bounds needs no cache walk.
    /// A separate view signature avoids pruning cache maps on every content edit.
    signature: Option<VisibleSignature>,
    view_signature: Option<ViewSignature>,
    tile_mode: bool,
    mip_factor: u8,
    smooth: bool,
}

impl TileTextureCache {
    pub(crate) fn clear(&mut self) {
        self.textures.clear();
        self.prepared.clear();
        self.signature = None;
        self.view_signature = None;
        self.tile_mode = false;
        self.mip_factor = 1;
    }

    /// Prepare all visible tiles for the upcoming draw. Returns false only if the visible set
    /// exceeds the byte budget even after mip selection; the caller then uses its cached viewport
    /// compositor. Texture bytes stay within a 1,024-full-tile payload budget and the scene keeps
    /// a separate maximum of 8,192 visible tile nodes.
    pub(crate) fn prepare_visible_tiles(
        &mut self,
        stack: &mut LayerStack,
        tx0: i32,
        ty0: i32,
        tx1: i32,
        ty1: i32,
        mip_factor: u8,
        smooth: bool,
    ) -> bool {
        let mip_factor = if mip_factor.is_power_of_two() && mip_factor <= 16 { mip_factor } else { 1 };
        let signature = VisibleSignature {
            document_id: stack.document_id(),
            composite_stamp: stack.composite_stamp(),
            tx0,
            ty0,
            tx1,
            ty1,
            mip_factor,
            smooth,
        };
        let view_signature = ViewSignature {
            document_id: stack.document_id(),
            structure_stamp: stack.render_structure_stamp(),
            tx0,
            ty0,
            tx1,
            ty1,
            mip_factor,
            smooth,
        };
        let prune_view_cache = self.view_signature != Some(view_signature);
        if self.signature == Some(signature) {
            return self.tile_mode;
        }
        self.mip_factor = mip_factor;
        self.smooth = smooth;

        struct Source {
            key: TileKey,
            revision: u64,
            pixels: std::sync::Arc<Vec<u32>>,
            tx: i32,
            ty: i32,
            tw: i32,
            th: i32,
            cw: i32,
            ch: i32,
            damage: IRect,
        }

        let side = doc::BUF as usize / mip_factor as usize;
        let bytes_per_tile = side.saturating_mul(side).saturating_mul(4);
        let max_visible_tiles = (MAX_TILE_CACHE_BYTES / bytes_per_tile.max(1))
            .min(MAX_VISIBLE_TILE_NODES);
        let mut sources = Vec::new();
        let mut visible_count = 0usize;
        let mut visible = prune_view_cache.then(HashSet::new);
        for layer_index in 0..stack.layer_count() {
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else { continue };
                    let key = TileKey {
                        document_id: meta.document_id,
                        layer_id: meta.layer_id,
                        tile_index: meta.tile_index,
                        mip_factor,
                        smooth,
                    };
                    visible_count += 1;
                    if visible_count > max_visible_tiles {
                        self.textures.clear();
                        self.prepared.clear();
                        self.signature = Some(signature);
                        self.view_signature = Some(view_signature);
                        self.tile_mode = false;
                        return false;
                    }
                    if let Some(keys) = visible.as_mut() {
                        keys.insert(key);
                    }

                    let texture_ready = self.textures.get(&key)
                        .is_some_and(|entry| entry.revision == meta.revision);
                    let prepared_ready = self.prepared.get(&key)
                        .is_some_and(|entry| entry.revision == meta.revision);
                    if texture_ready || prepared_ready {
                        continue;
                    }
                    // Only clone pixel storage for tiles that need an upload. Cache hits inspect
                    // cheap revision metadata and leave their immutable allocations untouched.
                    let Some(tile) = stack.take_tile_render_data(layer_index, tx, ty) else { continue };
                    self.prepared.remove(&key);
                    sources.push(Source {
                        key,
                        revision: tile.revision,
                        pixels: tile.pixels,
                        tx,
                        ty,
                        tw: tile.tile_grid.0,
                        th: tile.tile_grid.1,
                        cw: tile.canvas_size.0,
                        ch: tile.canvas_size.1,
                        damage: tile.damage,
                    });
                }
            }
        }

        // Prune old view membership only when the viewport, mip/filter mode or layer structure
        // changes. A brush edit changes the content stamp but not the visible cache membership.
        if let Some(visible) = visible {
            self.textures.retain(|key, _| visible.contains(key));
            self.prepared.retain(|key, _| visible.contains(key));
        }
        self.view_signature = Some(view_signature);

        // Old textures remain in the cache until tile_texture builds the replacement, allowing
        // GTK to update only the damaged region. Stale prepared buffers were removed at collection.
        // Zoomed-out smooth views are especially expensive on the CPU: every destination texel
        // averages up to 256 source pixels. A bounded WGPU batch can perform that reduction too.
        // This path reads back synchronously, so keep it to one moderate batch; tiny, large, or
        // unsupported batches stay on the existing parallel CPU path.
        let factor = mip_factor as usize;
        let use_gpu_mips = smooth
            && factor > 1
            // One bounded dispatch avoids repeated queue synchronisation. Larger visible sets
            // stay on Rayon until tile preparation can be fully asynchronous.
            && (8..=32).contains(&sources.len())
            && crate::gpu::supports_pointwise();
        let mut prepared = Vec::with_capacity(sources.len());
        let mut gpu_mips_succeeded = false;
        if use_gpu_mips {
            let source_side = doc::BUF as usize;
            let source_tile_len = source_side * source_side;
            let output_side = source_side / factor;
            let output_tile_len = output_side * output_side;
            let mut upload = Vec::with_capacity(sources.len() * source_tile_len);
            for source in &sources {
                let on_border = source.tx == 0
                    || source.ty == 0
                    || source.tx == source.tw - 1
                    || source.ty == source.th - 1;
                if on_border {
                    let mut pixels = source.pixels.as_ref().clone();
                    clamp_outside(
                        &mut pixels,
                        source.tx,
                        source.ty,
                        source.tw,
                        source.th,
                        source.cw,
                        source.ch,
                    );
                    upload.extend_from_slice(&pixels);
                } else {
                    upload.extend_from_slice(source.pixels.as_slice());
                }
            }
            if let Some(mips) = crate::gpu::downsample_mip_batch(&upload, source_side, sources.len(), factor) {
                if mips.len() == sources.len() * output_tile_len {
                    for (source, pixels) in sources.iter().zip(mips.chunks_exact(output_tile_len)) {
                        let bytes = glib::Bytes::from_owned(OwnedTilePixels(pixels.to_vec()));
                        prepared.push((source.key, source.revision, source.damage, bytes));
                    }
                    gpu_mips_succeeded = true;
                }
            }
        }
        if !gpu_mips_succeeded {
            // A failed/unsupported GPU dispatch is not fatal: discard any partial results and
            // rebuild the complete visible set with the CPU reference implementation.
            prepared.clear();
        }
        if !gpu_mips_succeeded || !use_gpu_mips {
            prepared = par_map(&sources, |source| {
                let pixels = prepare_tile_pixels(
                    &source.pixels,
                    source.tx,
                    source.ty,
                    source.tw,
                    source.th,
                    source.cw,
                    source.ch,
                    factor,
                    smooth,
                );
                let bytes = glib::Bytes::from_owned(OwnedTilePixels(pixels));
                (source.key, source.revision, source.damage, bytes)
            });
        }
        for (key, revision, damage, bytes) in prepared {
            self.prepared.insert(key, PreparedTile { revision, damage, bytes });
        }
        self.signature = Some(signature);
        self.tile_mode = true;
        true
    }

    /// Retrieve the texture for a visible tile, rebuilding it only after that tile's revision
    /// or selected mip level changes. All GTK texture resources remain owned by this renderer.
    pub(crate) fn tile_texture(
        &mut self,
        stack: &LayerStack,
        layer_index: usize,
        tx: i32,
        ty: i32,
    ) -> Option<gdk::Texture> {
        // Check the cheap identity/revision metadata before asking the document for its Arc.
        // A cache hit is the common case during pointer motion and repeated draws; cloning the
        // pixel Arc here would add refcount traffic for every visible tile on every frame.
        let meta = stack.tile_render_metadata(layer_index, tx, ty)?;
        let key = TileKey {
            document_id: meta.document_id,
            layer_id: meta.layer_id,
            tile_index: meta.tile_index,
            mip_factor: self.mip_factor.max(1),
            smooth: self.smooth,
        };
        if let Some(entry) = self.textures.get(&key) {
            if entry.revision == meta.revision {
                return Some(entry.texture.clone());
            }
        }
        let old_texture = self.textures.remove(&key);

        let (bytes, damage) = match self.prepared.remove(&key) {
            Some(entry) if entry.revision == meta.revision => (entry.bytes, entry.damage),
            _ => {
                let tile = stack.tile_render_data(layer_index, tx, ty)?;
                let pixels = prepare_tile_pixels(
                    &tile.pixels,
                    tx,
                    ty,
                    meta.tile_grid.0,
                    meta.tile_grid.1,
                    meta.canvas_size.0,
                    meta.canvas_size.1,
                    key.mip_factor as usize,
                    key.smooth,
                );
                (glib::Bytes::from_owned(OwnedTilePixels(pixels)), meta.damage)
            }
        };
        let side = doc::BUF / key.mip_factor as i32;
        let on_border = tx == 0 || ty == 0 || tx == meta.tile_grid.0 - 1 || ty == meta.tile_grid.1 - 1;
        let mut builder = gdk::MemoryTextureBuilder::new()
            .set_bytes(Some(&bytes))
            .set_width(side)
            .set_height(side)
            .set_stride((side * 4) as usize)
            .set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);

        // GTK 4.16 can retain the previous texture and limit redraw/upload to the region that
        // changed. Border tiles are uploaded whole because edge-clamping affects their gutters.
        if !on_border {
            if let (Some(old), Some((x, y, width, height))) = (
                old_texture.as_ref(),
                mip_region_bounds(damage, key.mip_factor),
            ) {
                let region = cairo::Region::create_rectangle(&cairo::RectangleInt::new(x, y, width, height));
                builder = builder
                    .set_update_texture(Some(&old.texture))
                    .set_update_region(Some(&region));
            }
        }
        let texture = builder.build().upcast::<gdk::Texture>();
        // `meta` was read before either the prepared or fallback upload path, and both paths
        // are accepted only for that same revision. Do not depend on a branch-local TileRenderData.
        self.textures.insert(key, CachedTexture { revision: meta.revision, texture: texture.clone() });
        Some(texture)
    }
}

/// Convert source-buffer damage to mip-texel coordinates, rounding outward so every texel
/// whose filter footprint can include a changed source pixel is updated. None means unknown/full.
fn mip_region_bounds(damage: IRect, mip_factor: u8) -> Option<(i32, i32, i32, i32)> {
    if damage.x1 <= damage.x0 || damage.y1 <= damage.y0 {
        return None;
    }
    let factor = mip_factor.max(1) as i32;
    let side = doc::BUF / factor;
    let x0 = damage.x0.div_euclid(factor).clamp(0, side);
    let y0 = damage.y0.div_euclid(factor).clamp(0, side);
    let x1 = (damage.x1.saturating_add(factor - 1).div_euclid(factor)).clamp(0, side);
    let y1 = (damage.y1.saturating_add(factor - 1).div_euclid(factor)).clamp(0, side);
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
}

/// Prepare renderer-owned pixels. Full-resolution interior tiles are copied as-is; border tiles
/// are clamped, and zoomed-out tiles are reduced to a mip image before their bytes reach GDK.
fn prepare_tile_pixels(
    pixels: &std::sync::Arc<Vec<u32>>,
    tx: i32,
    ty: i32,
    tw: i32,
    th: i32,
    cw: i32,
    ch: i32,
    factor: usize,
    smooth: bool,
) -> Vec<u32> {
    let on_border = tx == 0 || ty == 0 || tx == tw - 1 || ty == th - 1;
    if factor == 1 && !on_border {
        // Renderer-owned copy prevents its lifetime from making document tiles permanently shared.
        return pixels.as_ref().clone();
    }
    if factor == 1 {
        let mut copy = pixels.as_ref().clone();
        clamp_outside(&mut copy, tx, ty, tw, th, cw, ch);
        return copy;
    }

    let mut clamped = if on_border { Some(pixels.as_ref().clone()) } else { None };
    if let Some(copy) = clamped.as_mut() {
        clamp_outside(copy, tx, ty, tw, th, cw, ch);
    }
    let source = clamped.as_deref().unwrap_or(pixels.as_slice());
    downsample_tile(source, doc::BUF as usize, factor, smooth)
}

/// Downsample premultiplied RGBA words. Smooth mode averages each factor×factor footprint;
/// nearest mode samples its centre pixel, retaining crisp hard-filter behaviour when zoomed out.
fn downsample_tile(source: &[u32], side: usize, factor: usize, smooth: bool) -> Vec<u32> {
    debug_assert!(factor > 1 && side % factor == 0);
    debug_assert_eq!(source.len(), side * side);
    let out_side = side / factor;
    let mut out = vec![0u32; out_side * out_side];
    if !smooth {
        let centre = factor / 2;
        for y in 0..out_side {
            for x in 0..out_side {
                let sx = x * factor + centre;
                let sy = y * factor + centre;
                out[y * out_side + x] = source[sy * side + sx];
            }
        }
        return out;
    }

    let count = (factor * factor) as u32;
    for y in 0..out_side {
        for x in 0..out_side {
            let mut sum = [0u32; 4];
            for sy in y * factor..(y + 1) * factor {
                for sx in x * factor..(x + 1) * factor {
                    let rgba = source[sy * side + sx].to_ne_bytes();
                    for channel in 0..4 {
                        sum[channel] += rgba[channel] as u32;
                    }
                }
            }
            let rgba = sum.map(|value| ((value + count / 2) / count) as u8);
            out[y * out_side + x] = u32::from_ne_bytes(rgba);
        }
    }
    out
}

/// Outside-canvas storage is transparent, but the texture repeats the nearest real edge pixel
/// so fractional sampling cannot expose a bright/dark fringe around the canvas boundary.
fn clamp_outside(buf: &mut [u32], tx: i32, ty: i32, tw: i32, th: i32, cw: i32, ch: i32) {
    let (b, g) = (doc::BUF as usize, doc::GUTTER as usize);
    let x_lo = if tx == 0 { g } else { 0 };
    let x_hi = if tx == tw - 1 { g + (cw - tx * doc::TILE).clamp(1, doc::TILE) as usize } else { b };
    let y_lo = if ty == 0 { g } else { 0 };
    let y_hi = if ty == th - 1 { g + (ch - ty * doc::TILE).clamp(1, doc::TILE) as usize } else { b };
    for y in 0..b {
        let row = &mut buf[y * b..(y + 1) * b];
        let (first, last) = (row[x_lo], row[x_hi - 1]);
        row[..x_lo].fill(first);
        row[x_hi..].fill(last);
    }
    for y in 0..y_lo {
        buf.copy_within(y_lo * b..(y_lo + 1) * b, y * b);
    }
    for y in y_hi..b {
        buf.copy_within((y_hi - 1) * b..y_hi * b, y * b);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_the_canvas_repeats_the_edge_pixels() {
        let at = |x: i32, y: i32| (y * doc::BUF + x) as usize;
        // Canvas 300 x 260 = 2 x 2 tiles; tile (1,1) holds canvas x 256..300 and y 256..260.
        let (rx, ry) = (doc::GUTTER + 44, doc::GUTTER + 4);
        let mut b = vec![0u32; (doc::BUF * doc::BUF) as usize];
        for y in 0..ry {
            for x in 0..rx {
                b[at(x, y)] = 1 + (y * 1000 + x) as u32;
            }
        }
        clamp_outside(&mut b, 1, 1, 2, 2, 300, 260);
        assert_eq!(b[at(rx, 5)], b[at(rx - 1, 5)]);
        assert_eq!(b[at(doc::BUF - 1, 5)], b[at(rx - 1, 5)]);
        assert_eq!(b[at(7, ry)], b[at(7, ry - 1)]);
        assert_eq!(b[at(7, doc::BUF - 1)], b[at(7, ry - 1)]);
        assert_eq!(b[at(doc::BUF - 1, doc::BUF - 1)], b[at(rx - 1, ry - 1)]);
        assert_eq!(b[at(0, 0)], 1);
        assert_eq!(b[at(3, 3)], 1 + (3 * 1000 + 3) as u32);

        let mut t = vec![0u32; (doc::BUF * doc::BUF) as usize];
        for y in doc::GUTTER..doc::BUF {
            for x in doc::GUTTER..doc::BUF {
                t[at(x, y)] = 1 + (y * 1000 + x) as u32;
            }
        }
        let keep = t[at(doc::BUF - 1, doc::BUF - 1)];
        clamp_outside(&mut t, 0, 0, 2, 2, 300, 260);
        assert_eq!(t[at(0, 40)], t[at(doc::GUTTER, 40)]);
        assert_eq!(t[at(40, 0)], t[at(40, doc::GUTTER)]);
        assert_eq!(t[at(0, 0)], t[at(doc::GUTTER, doc::GUTTER)]);
        assert_eq!(t[at(doc::BUF - 1, doc::BUF - 1)], keep);
    }

    #[test]
    fn mip_factor_tracks_device_pixel_scale_in_power_of_two_steps() {
        assert_eq!(texture_mip_factor(1.0, 1.0), 1);
        assert_eq!(texture_mip_factor(0.5, 1.0), 2);
        assert_eq!(texture_mip_factor(0.25, 1.0), 4);
        assert_eq!(texture_mip_factor(0.125, 1.0), 8);
        assert_eq!(texture_mip_factor(0.25, 2.0), 2);
        assert_eq!(texture_mip_factor(0.01, 1.0), 16);
    }

    #[test]
    fn mip_damage_rounds_outward_to_cover_filter_footprints() {
        let damage = IRect { x0: 3, y0: 5, x1: 9, y1: 10 };
        assert_eq!(mip_region_bounds(damage, 4), Some((0, 1, 3, 2)));
        assert_eq!(mip_region_bounds(IRect::EMPTY, 4), None);
        assert_eq!(mip_region_bounds(IRect { x0: 287, y0: 287, x1: 288, y1: 288 }, 16), Some((17, 17, 1, 1)));
    }

    #[test]
    fn smooth_mip_averages_premultiplied_channels() {
        let source = vec![
            u32::from_ne_bytes([0, 10, 20, 30]),
            u32::from_ne_bytes([100, 110, 120, 130]),
            u32::from_ne_bytes([200, 210, 220, 230]),
            u32::from_ne_bytes([40, 50, 60, 70]),
        ];
        let reduced = downsample_tile(&source, 2, 2, true);
        assert_eq!(reduced, vec![u32::from_ne_bytes([85, 95, 105, 115])]);
    }

    #[test]
    fn hard_mip_uses_the_centre_sample_without_blending() {
        let source = vec![
            u32::from_ne_bytes([1, 2, 3, 4]),
            u32::from_ne_bytes([5, 6, 7, 8]),
            u32::from_ne_bytes([9, 10, 11, 12]),
            u32::from_ne_bytes([13, 14, 15, 16]),
        ];
        let reduced = downsample_tile(&source, 2, 2, false);
        assert_eq!(reduced, vec![source[3]]);
    }
}
