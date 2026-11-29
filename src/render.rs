//! GTK/GDK presentation resources for document tiles.
//!
//! This cache is intentionally disposable: it owns textures derived from read-only document
//! pixels, while the document engine knows only tile contents, identity and revisions.

use crate::doc::{self, LayerStack};
use crate::raster::IRect;
use gtk4::{cairo, gdk, glib};
use gtk4::glib::object::Cast;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use crate::compute::par_map;

/// Keep the upload cache at its original budget (about 316 MiB for 1,024 288 × 288 RGBA8 tiles).
/// Nearby tiles and other mip levels stay cached inside this budget so panning/zooming back does
/// not force a fresh upload or a fresh Lanczos pass.
const MAX_TILE_CACHE_BYTES: usize = 1024 * (doc::TILE as usize + 32) * (doc::TILE as usize + 32) * 4;
/// Bound GSK node count independently from texture memory. Mips make individual textures
/// smaller, but thousands of tiny texture nodes still overwhelm scene construction/compositing.
const MAX_VISIBLE_TILE_NODES: usize = 8192;
/// Keep two canvas tiles beyond each side of the current view warm for smooth panning. This is
/// a cache working set, not a lower-quality final image: smooth mips still use full Lanczos3.
const PAN_PREFETCH_TILES: i32 = 2;

#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct TileKey {
    document_id: u64,
    layer_id: u64,
    tile_index: usize,
    mip_factor: u8,
    smooth: bool,
    gpu_mips: bool,
    /// A fast temporary placeholder, never confused with the final filtered mip.
    preview: bool,
}

struct CachedTexture {
    revision: u64,
    texture: gdk::Texture,
    bytes: usize,
    used: u64,
}

struct PreparedTile {
    revision: u64,
    damage: IRect,
    bytes: glib::Bytes,
    used: u64,
}

struct TileSource {
    key: TileKey,
    revision: u64,
    pixels: Arc<Vec<u32>>,
    tx: i32,
    ty: i32,
    tw: i32,
    th: i32,
    cw: i32,
    ch: i32,
    damage: IRect,
}

struct CompletedTile {
    key: TileKey,
    revision: u64,
    damage: IRect,
    pixels: Vec<u32>,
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
    gpu_mips: bool,
}

/// Pick a power-of-two source reduction that leaves roughly one texture pixel per device pixel.
/// The factor is capped at 16; the 64-pixel gutters provide one output-texel safety margin plus
/// the full Lanczos3 support radius at that smallest mip level, aligned at every reduction.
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
    textures: HashMap<TileKey, CachedTexture>,
    prepared: HashMap<TileKey, PreparedTile>,
    /// A frame with the same document content and visible tile bounds needs no cache walk.
    signature: Option<VisibleSignature>,
    /// Current viewport plus its small pan-prefetch border. These keys are protected during LRU
    /// eviction; tiles outside this set are still retained until the byte budget needs them.
    active: HashSet<TileKey>,
    /// Workers consult the latest viewport before starting each small batch, so a long pan does
    /// not keep spending GPU time preparing tiles that have moved far off-screen.
    active_shared: Arc<Mutex<HashSet<TileKey>>>,
    pending: HashMap<TileKey, u64>,
    completed: Arc<Mutex<Vec<(u64, Vec<CompletedTile>)>>>,
    /// Invalidates background results when the document, zoom mip, or filter changes, or when the
    /// cache is cleared. Pan-only jobs are deliberately retained for their overlapping prefetch.
    epoch: Arc<AtomicU64>,
    clock: u64,
    needs_rescan: bool,
    tile_mode: bool,
    mip_factor: u8,
    smooth: bool,
    gpu_mips: bool,
}

impl TileTextureCache {
    pub(crate) fn clear(&mut self) {
        self.epoch.fetch_add(1, Ordering::Relaxed);
        self.textures.clear();
        self.prepared.clear();
        self.pending.clear();
        self.active.clear();
        self.active_shared.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.completed.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.signature = None;
        self.needs_rescan = false;
        self.tile_mode = false;
        self.mip_factor = 1;
        self.smooth = false;
        self.gpu_mips = false;
    }

    pub(crate) fn has_pending(&self) -> bool {
        !self.pending.is_empty() || self.needs_rescan
    }

    fn next_clock(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1).max(1);
        self.clock
    }

    /// Transfer completed worker results into GTK-owned GBytes. All Lanczos filtering, GPU waits,
    /// and readback happen off-thread; GDK textures are created lazily when a tile enters the view.
    fn collect_completed(&mut self) {
        let batches = {
            let mut queue = self.completed.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *queue)
        };
        if batches.is_empty() {
            return;
        }
        let current_epoch = self.epoch.load(Ordering::Relaxed);
        for (epoch, tiles) in batches {
            if epoch != current_epoch {
                continue;
            }
            for tile in tiles {
                // A newer revision may already be queued for this tile. Never let an older
                // in-flight upload overwrite that newer result in the prepared cache.
                if self.pending.get(&tile.key).is_some_and(|revision| *revision != tile.revision) {
                    continue;
                }
                self.pending.remove(&tile.key);
                let used = self.next_clock();
                let bytes = glib::Bytes::from_owned(OwnedTilePixels(tile.pixels));
                self.prepared.insert(tile.key, PreparedTile {
                    revision: tile.revision,
                    damage: tile.damage,
                    bytes,
                    used,
                });
            }
        }
        self.trim_cache();
    }

    /// The cache is deliberately bounded across zoom levels, not just for the current view. Keep
    /// current/prefetched entries pinned and evict the least-recently-used off-screen data first.
    fn trim_cache(&mut self) {
        let mut bytes = self.textures.values().map(|entry| entry.bytes)
            .chain(self.prepared.values().map(|entry| entry.bytes.len()))
            .fold(0usize, usize::saturating_add);
        if bytes <= MAX_TILE_CACHE_BYTES {
            return;
        }
        // Sort eviction candidates once. Re-scanning both hash maps after every single eviction
        // made a large zoom-level switch quadratic in the number of cached tiles.
        let mut candidates: Vec<(u64, TileKey, bool)> = Vec::new();
        for (&key, entry) in &self.textures {
            let pinned = self.active.contains(&key)
                || (key.preview && self.active.contains(&TileKey { preview: false, ..key }));
            if !pinned {
                candidates.push((entry.used, key, true));
            }
        }
        for (&key, entry) in &self.prepared {
            if !self.active.contains(&key) {
                candidates.push((entry.used, key, false));
            }
        }
        candidates.sort_unstable_by_key(|candidate| candidate.0);
        for (_, key, is_texture) in candidates {
            if bytes <= MAX_TILE_CACHE_BYTES {
                break;
            }
            let removed = if is_texture {
                self.textures.remove(&key).map(|entry| entry.bytes)
            } else {
                self.prepared.remove(&key).map(|entry| entry.bytes.len())
            };
            if let Some(removed) = removed {
                bytes = bytes.saturating_sub(removed);
            }
        }
    }

    fn schedule_preparation(
        &mut self,
        sources: Vec<TileSource>,
        mip_factor: u8,
        smooth: bool,
        gpu_mips: bool,
    ) {
        if sources.is_empty() {
            return;
        }
        let keys: Vec<(TileKey, u64)> = sources.iter().map(|source| (source.key, source.revision)).collect();
        for (key, revision) in &keys {
            self.pending.insert(*key, *revision);
        }
        let completed = self.completed.clone();
        let active_shared = self.active_shared.clone();
        let epoch = self.epoch.load(Ordering::Relaxed);
        let epoch_source = self.epoch.clone();
        let worker = thread::Builder::new().name("inku-tile-mips".into()).spawn(move || {
            // Publish small groups as they finish. Visible tiles are collected before the prefetch
            // ring, so the portion the user sees sharpens first while the rest warms in the cache.
            const TILES_PER_BATCH: usize = 8;
            for candidates in sources.chunks(TILES_PER_BATCH) {
                if epoch_source.load(Ordering::Relaxed) != epoch {
                    break;
                }
                // A pan can move the viewport while this worker is filtering. Re-check the
                // latest visible+prefetch keys per batch, retaining overlap but dropping stale work.
                let batch: Vec<&TileSource> = {
                    let active = active_shared.lock().unwrap_or_else(|e| e.into_inner());
                    candidates.iter().filter(|source| active.contains(&source.key)).collect()
                };
                if batch.is_empty() {
                    continue;
                }
                let gpu_prepared = if gpu_mips {
                    // Interior tiles are read directly from their immutable Arc. Only document-edge
                    // tiles need a private clamped copy for their hidden filter gutters; the GPU batch
                    // then performs the one unavoidable contiguous upload copy.
                    let inputs: Vec<Cow<'_, [u32]>> = batch.iter().map(|source| {
                        let on_border = source.tx == 0 || source.ty == 0
                            || source.tx == source.tw - 1 || source.ty == source.th - 1;
                        if on_border {
                            let mut pixels = source.pixels.as_ref().clone();
                            clamp_outside(&mut pixels, source.tx, source.ty, source.tw, source.th, source.cw, source.ch);
                            Cow::Owned(pixels)
                        } else {
                            Cow::Borrowed(source.pixels.as_slice())
                        }
                    }).collect();
                    let input_slices: Vec<&[u32]> = inputs.iter().map(|pixels| pixels.as_ref()).collect();
                    crate::gpu::lanczos3_downsample_tiles(&input_slices, mip_factor as u32)
                        .map(|outputs| batch.iter().zip(outputs).map(|(source, pixels)| CompletedTile {
                            key: source.key,
                            revision: source.revision,
                            damage: source.damage,
                            pixels,
                        }).collect::<Vec<_>>())
                } else {
                    None
                };
                let prepared = gpu_prepared.unwrap_or_else(|| {
                    par_map(&batch, |source| {
                        let pixels = prepare_tile_pixels(
                            &source.pixels,
                            source.tx,
                            source.ty,
                            source.tw,
                            source.th,
                            source.cw,
                            source.ch,
                            mip_factor as usize,
                            smooth,
                        );
                        CompletedTile {
                            key: source.key,
                            revision: source.revision,
                            damage: source.damage,
                            pixels,
                        }
                    })
                });
                // Avoid retaining a large stale result after the view invalidated this job.
                if epoch_source.load(Ordering::Relaxed) == epoch {
                    completed.lock().unwrap_or_else(|e| e.into_inner()).push((epoch, prepared));
                } else {
                    break;
                }
            }
        });
        if worker.is_err() {
            for (key, revision) in keys {
                if self.pending.get(&key) == Some(&revision) {
                    self.pending.remove(&key);
                }
            }
            self.needs_rescan = true;
            self.signature = None;
        }
    }

    /// Queue visible and nearby tiles for background preparation. Returns false only if the set
    /// exceeds the byte/node budget, in which case the cached viewport compositor is used.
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
        self.collect_completed();
        if self.needs_rescan {
            self.needs_rescan = false;
            self.signature = None;
        }
        let mip_factor = if mip_factor.is_power_of_two() && mip_factor <= 16 { mip_factor } else { 1 };
        let gpu_mips = smooth && mip_factor > 1 && crate::gpu::supports_lanczos3();
        let (grid_w, grid_h) = stack.tile_grid();
        let scan_tx0 = (tx0 - PAN_PREFETCH_TILES).max(0);
        let scan_ty0 = (ty0 - PAN_PREFETCH_TILES).max(0);
        let scan_tx1 = (tx1 + PAN_PREFETCH_TILES).min(grid_w - 1);
        let scan_ty1 = (ty1 + PAN_PREFETCH_TILES).min(grid_h - 1);
        let signature = VisibleSignature {
            document_id: stack.document_id(),
            composite_stamp: stack.composite_stamp(),
            tx0: scan_tx0,
            ty0: scan_ty0,
            tx1: scan_tx1,
            ty1: scan_ty1,
            mip_factor,
            smooth,
            gpu_mips,
        };
        if self.signature == Some(signature) {
            return self.tile_mode;
        }
        // Pan-only changes reuse in-flight work because adjacent prefetch rings overlap. A zoom,
        // filter, or document change cannot reuse those jobs, so stop old batches at their next
        // boundary instead of spending GPU time building obsolete mip levels.
        let invalidates_jobs = self.signature.is_some_and(|previous| {
            previous.document_id != signature.document_id
                || previous.mip_factor != signature.mip_factor
                || previous.smooth != signature.smooth
                || previous.gpu_mips != signature.gpu_mips
        });
        if invalidates_jobs {
            self.epoch.fetch_add(1, Ordering::Relaxed);
            self.pending.clear();
            self.completed.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        self.mip_factor = mip_factor;
        self.smooth = smooth;
        self.gpu_mips = gpu_mips;
        self.active.clear();

        let side = doc::BUF as usize / mip_factor as usize;
        let bytes_per_tile = side.saturating_mul(side).saturating_mul(4);
        let max_cached_tiles = MAX_TILE_CACHE_BYTES / bytes_per_tile.max(1);
        let max_visible_tiles = max_cached_tiles.min(MAX_VISIBLE_TILE_NODES);
        let mut sources = Vec::new();
        let mut active_count = 0usize;
        let mut visible_count = 0usize;
        // First prepare exactly the visible rectangle across every layer, then the surrounding
        // pan-prefetch ring. Visible nodes alone decide whether tile mode is viable; the prefetch
        // ring is simply truncated when there is no remaining cache budget.
        let regions = [
            (tx0, ty0, tx1, ty1),
            (scan_tx0, scan_ty0, scan_tx1, scan_ty1),
        ];
        'regions: for (region_index, (region_tx0, region_ty0, region_tx1, region_ty1)) in regions.into_iter().enumerate() {
            for layer_index in 0..stack.layer_count() {
                for ty in region_ty0..=region_ty1 {
                    for tx in region_tx0..=region_tx1 {
                        let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else { continue };
                        let key = TileKey {
                            document_id: meta.document_id,
                            layer_id: meta.layer_id,
                            tile_index: meta.tile_index,
                            mip_factor,
                            smooth,
                            gpu_mips,
                            preview: false,
                        };
                        // The visible rectangle is a subset of the prefetch bounds.
                        if self.active.contains(&key) {
                            continue;
                        }
                        if region_index == 0 {
                            if visible_count >= max_visible_tiles || active_count >= max_cached_tiles {
                                self.active.clear();
                                self.active_shared.lock().unwrap_or_else(|e| e.into_inner()).clear();
                                self.epoch.fetch_add(1, Ordering::Relaxed);
                                self.pending.clear();
                                self.completed.lock().unwrap_or_else(|e| e.into_inner()).clear();
                                self.signature = Some(signature);
                                self.tile_mode = false;
                                return false;
                            }
                            visible_count += 1;
                        } else if active_count >= max_cached_tiles {
                            break 'regions;
                        }
                        self.active.insert(key);
                        active_count += 1;
                        let texture_ready = self.textures.get(&key)
                            .is_some_and(|entry| entry.revision == meta.revision);
                        let prepared_ready = self.prepared.get(&key)
                            .is_some_and(|entry| entry.revision == meta.revision);
                        let pending_ready = self.pending.get(&key).is_some_and(|revision| *revision == meta.revision);
                        if texture_ready || prepared_ready || pending_ready {
                            if self.prepared.get(&key).is_some_and(|entry| entry.revision != meta.revision) {
                                self.prepared.remove(&key);
                            }
                            continue;
                        }
                        // Prepare every new tile off the GTK snapshot thread. At 1:1 this is a
                        // straight owned copy; nearest mode is a cheap point reduction. Smooth
                        // reduced tiles still take the full Lanczos3 path below.
                        let Some(tile) = stack.take_tile_render_data(layer_index, tx, ty) else { continue };
                        self.prepared.remove(&key);
                        sources.push(TileSource {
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
        }
        *self.active_shared.lock().unwrap_or_else(|e| e.into_inner()) = self.active.clone();
        // Drop queued keys that have left the pan-prefetch ring. Their workers will skip them at
        // the next batch boundary; keeping them pending would otherwise animate the GTK tick forever.
        self.pending.retain(|key, _| self.active.contains(key));
        self.signature = Some(signature);
        self.tile_mode = true;
        self.trim_cache();
        self.schedule_preparation(sources, mip_factor, smooth, gpu_mips);
        true
    }

    /// Retrieve a ready texture, or reuse a previous mip/full-resolution texture while the exact
    /// Lanczos3 result is prepared. This keeps zoom and pan interactive without downgrading the
    /// final image or ever waiting for GPU readback in the GTK snapshot path.
    pub(crate) fn tile_texture(
        &mut self,
        stack: &LayerStack,
        layer_index: usize,
        tx: i32,
        ty: i32,
        live_drawing: bool,
    ) -> Option<gdk::Texture> {
        let meta = stack.tile_render_metadata(layer_index, tx, ty)?;
        let key = TileKey {
            document_id: meta.document_id,
            layer_id: meta.layer_id,
            tile_index: meta.tile_index,
            mip_factor: self.mip_factor.max(1),
            smooth: self.smooth,
            gpu_mips: self.gpu_mips,
            preview: false,
        };
        if self.textures.get(&key).is_some_and(|entry| entry.revision == meta.revision) {
            let used = self.next_clock();
            let texture = {
                let entry = self.textures.get_mut(&key)?;
                entry.used = used;
                entry.texture.clone()
            };
            self.prepared.remove(&key);
            self.textures.remove(&TileKey { preview: true, ..key });
            return Some(texture);
        }
        let old_texture = self.textures.remove(&key);

        let prepared = match self.prepared.remove(&key) {
            Some(entry) if entry.revision == meta.revision => Some(entry),
            Some(_) => {
                // A background job may have finished just after this tile was edited. Ask the
                // next frame to schedule the newer revision rather than displaying stale pixels.
                self.needs_rescan = true;
                None
            }
            None => None,
        };
        if let Some(entry) = prepared {
            let side = doc::BUF / key.mip_factor as i32;
            let on_border = tx == 0 || ty == 0 || tx == meta.tile_grid.0 - 1 || ty == meta.tile_grid.1 - 1;
            let mut builder = gdk::MemoryTextureBuilder::new()
                .set_bytes(Some(&entry.bytes))
                .set_width(side)
                .set_height(side)
                .set_stride((side * 4) as usize)
                .set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);
            // GTK 4.16 can retain the previous texture and limit redraw/upload to the region that
            // changed. Border tiles are uploaded whole because edge-clamping affects their gutters.
            if !on_border {
                if let (Some(old), Some((x, y, width, height))) = (
                    old_texture.as_ref(),
                    mip_region_bounds(entry.damage, key.mip_factor),
                ) {
                    let region = cairo::Region::create_rectangle(&cairo::RectangleInt::new(x, y, width, height));
                    builder = builder
                        .set_update_texture(Some(&old.texture))
                        .set_update_region(Some(&region));
                }
            }
            let texture = builder.build().upcast::<gdk::Texture>();
            self.textures.remove(&TileKey { preview: true, ..key });
            let used = self.next_clock();
            self.textures.insert(key, CachedTexture {
                revision: meta.revision,
                texture: texture.clone(),
                bytes: (side as usize).saturating_mul(side as usize).saturating_mul(4),
                used,
            });
            return Some(texture);
        }

        // Zoom changed before the high-quality mip was ready. Prefer the closest already-filtered
        // image for this exact tile/revision; it is only a transient display source, never cached
        // as the new mip level.
        // Mip levels are limited to five power-of-two values. Probe those exact keys instead
        // of scanning the entire texture HashMap once per visible tile on every zoom transition.
        let mut fallback_key = None;
        let mut fallback_distance = u8::MAX;
        {
            for factor in [1u8, 2, 4, 8, 16] {
                if factor == key.mip_factor { continue; }
                for candidate_smooth in [key.smooth, !key.smooth] {
                    for candidate_gpu in [key.gpu_mips, !key.gpu_mips] {
                        let candidate = TileKey {
                            mip_factor: factor,
                            smooth: candidate_smooth,
                            gpu_mips: candidate_gpu,
                            preview: false,
                            ..key
                        };
                        let distance = factor.abs_diff(key.mip_factor);
                        if distance < fallback_distance
                            && self.textures.get(&candidate).is_some_and(|entry| entry.revision == meta.revision)
                        {
                            fallback_key = Some(candidate);
                            fallback_distance = distance;
                        }
                    }
                }
            }
        }
        if let Some(fallback_key) = fallback_key {
            let used = self.next_clock();
            let entry = self.textures.get_mut(&fallback_key)?;
            entry.used = used;
            return Some(entry.texture.clone());
        }

        // Do not run Lanczos or wait for background preparation on the GTK snapshot thread.
        // During an active stroke, however, a reduced preview changes the apparent width and
        // coverage of the live brush line from frame to frame. Keep the live tile at native pixel
        // resolution while drawing; when idle, retain the cheaper mip-sized placeholder for zoom
        // transitions. The background-produced final texture replaces either placeholder.
        let preview_key = TileKey { preview: true, ..key };
        if self.textures.get(&preview_key).is_some_and(|entry| entry.revision == meta.revision) {
            let used = self.next_clock();
            let entry = self.textures.get_mut(&preview_key)?;
            entry.used = used;
            return Some(entry.texture.clone());
        }
        let tile = stack.tile_render_data(layer_index, tx, ty)?;
        let preview_factor = live_preview_factor(key.mip_factor, live_drawing);
        let pixels = prepare_tile_pixels(
            &tile.pixels,
            tx,
            ty,
            meta.tile_grid.0,
            meta.tile_grid.1,
            meta.canvas_size.0,
            meta.canvas_size.1,
            preview_factor as usize,
            false,
        );
        let bytes = glib::Bytes::from_owned(OwnedTilePixels(pixels));
        let side = doc::BUF / preview_factor as i32;
        let texture = gdk::MemoryTextureBuilder::new()
            .set_bytes(Some(&bytes))
            .set_width(side)
            .set_height(side)
            .set_stride((side * 4) as usize)
            .set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied)
            .build()
            .upcast::<gdk::Texture>();
        let used = self.next_clock();
        self.textures.insert(preview_key, CachedTexture {
            revision: meta.revision,
            texture: texture.clone(),
            bytes: (side as usize).saturating_mul(side as usize).saturating_mul(4),
            used,
        });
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
    let support = if factor > 1 { 3 * factor } else { 0 };
    let x0 = damage.x0.saturating_sub(support).div_euclid(factor).clamp(0, side);
    let y0 = damage.y0.saturating_sub(support).div_euclid(factor).clamp(0, side);
    let x1 = damage.x1.saturating_add(support).saturating_add(factor - 1).div_euclid(factor).clamp(0, side);
    let y1 = damage.y1.saturating_add(support).saturating_add(factor - 1).div_euclid(factor).clamp(0, side);
    (x1 > x0 && y1 > y0).then_some((x0, y0, x1 - x0, y1 - y0))
}

/// The temporary texture stays native-resolution during a stroke so the live brush line cannot
/// flicker between full and reduced pixel coverage while background tiles are being refreshed.
fn live_preview_factor(mip_factor: u8, live_drawing: bool) -> usize {
    if live_drawing { 1 } else { mip_factor.max(1) as usize }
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

/// Lanczos3 reconstruction weights for one reduced texel. The wider document gutter supplies
/// the complete support on every visible tile edge; clamping here only affects hidden gutter texels.
fn lanczos_weights(dst: usize, source_side: usize, factor: usize) -> Vec<(usize, f32)> {
    let scale = factor as f32;
    let centre = (dst as f32 + 0.5) * scale - 0.5;
    let radius = 3.0 * scale;
    let first = (centre - radius).floor() as isize;
    let last = (centre + radius).ceil() as isize;
    let mut weights = Vec::with_capacity((factor * 6 + 2).min(source_side + 1));
    let mut total = 0.0f32;
    for sample in first..=last {
        let x = (sample as f32 - centre) / scale;
        if x.abs() >= 3.0 {
            continue;
        }
        let sinc = |v: f32| {
            if v.abs() < 1e-6 { 1.0 } else {
                let p = std::f32::consts::PI * v;
                p.sin() / p
            }
        };
        let weight = sinc(x) * sinc(x / 3.0);
        let source = sample.clamp(0, source_side as isize - 1) as usize;
        weights.push((source, weight));
        total += weight;
    }
    if total.abs() > 1e-6 {
        for (_, weight) in &mut weights {
            *weight /= total;
        }
    }
    weights
}

fn pack_premultiplied(rgba: [f32; 4]) -> u32 {
    let channel = |value: f32| value.round().clamp(0.0, 255.0) as u8;
    let a = channel(rgba[3]);
    let r = channel(rgba[0]).min(a);
    let g = channel(rgba[1]).min(a);
    let b = channel(rgba[2]).min(a);
    u32::from_ne_bytes([r, g, b, a])
}

/// Downsample premultiplied RGBA words. Smooth mode uses a separable Lanczos3 windowed-sinc
/// filter; the GPU compute path uses the same kernel by default. Nearest remains available for
/// deliberately hard pixel previews and as a diagnostic fallback.
fn downsample_tile(source: &[u32], side: usize, factor: usize, smooth: bool) -> Vec<u32> {
    debug_assert!(factor > 1 && side % factor == 0);
    debug_assert_eq!(source.len(), side * side);
    let out_side = side / factor;
    let mut out = vec![0u32; out_side * out_side];
    if !smooth {
        let centre = factor / 2;
        for y in 0..out_side {
            for x in 0..out_side {
                out[y * out_side + x] = source[(y * factor + centre) * side + x * factor + centre];
            }
        }
        return out;
    }

    let weights: Vec<Vec<(usize, f32)>> = (0..out_side)
        .map(|i| lanczos_weights(i, side, factor))
        .collect();
    let mut horizontal = vec![[0.0f32; 4]; side * out_side];
    for y in 0..side {
        for x in 0..out_side {
            let mut sum = [0.0f32; 4];
            for &(sx, weight) in &weights[x] {
                let rgba = source[y * side + sx].to_ne_bytes();
                for c in 0..4 {
                    sum[c] += rgba[c] as f32 * weight;
                }
            }
            horizontal[y * out_side + x] = sum;
        }
    }
    for y in 0..out_side {
        for x in 0..out_side {
            let mut sum = [0.0f32; 4];
            for &(sy, weight) in &weights[y] {
                let rgba = horizontal[sy * out_side + x];
                for c in 0..4 {
                    sum[c] += rgba[c] * weight;
                }
            }
            out[y * out_side + x] = pack_premultiplied(sum);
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
    fn live_drawing_previews_never_reduce_the_source_resolution() {
        assert_eq!(live_preview_factor(1, true), 1);
        assert_eq!(live_preview_factor(2, true), 1);
        assert_eq!(live_preview_factor(16, true), 1);
        assert_eq!(live_preview_factor(1, false), 1);
        assert_eq!(live_preview_factor(4, false), 4);
        assert_eq!(live_preview_factor(0, false), 1);
    }

    #[test]
    fn mip_damage_rounds_outward_to_cover_filter_footprints() {
        let damage = IRect { x0: 3, y0: 5, x1: 9, y1: 10 };
        assert_eq!(mip_region_bounds(damage, 4), Some((0, 0, 6, 6)));
        assert_eq!(mip_region_bounds(IRect::EMPTY, 4), None);
        assert_eq!(mip_region_bounds(IRect { x0: 383, y0: 383, x1: 384, y1: 384 }, 16), Some((20, 20, 4, 4)));
    }

    #[test]
    fn lanczos3_mip_preserves_constant_premultiplied_colours() {
        let colour = u32::from_ne_bytes([48, 32, 16, 128]);
        let source = vec![colour; 16 * 16];
        let reduced = downsample_tile(&source, 16, 2, true);
        assert!(reduced.iter().all(|&pixel| pixel == colour));
        assert!(reduced.iter().all(|&pixel| {
            let [r, g, b, a] = pixel.to_ne_bytes();
            r <= a && g <= a && b <= a
        }));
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
