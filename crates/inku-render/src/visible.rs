//! Each frame's tiles: what the view wants, what is ready, what is built now or ahead, and
//! the texture each visible tile is drawn with (never stale, never a hole).

use super::*;

/// Every tile of the document also keeps a permanent coarsest-level (1/16) texture: a 24 x 24
/// picture of 2.3 KB. It is the stand-in that guarantees a tile is never a hole, however fast the
/// zoom outruns the level being built (tiles that were off screen a moment ago have no other
/// texture at all). Built by the worker once the content holds still, exempt from eviction.
pub(super) const STANDIN_FACTOR: u8 = 16;

/// Most stand-ins queued per pass (the scan continues on the next pass as results land).
pub(super) const STANDIN_BATCH: usize = 256;

/// Upper bound on kept stand-ins (about 28 MB): bigger documents simply keep the nearest ones.
pub(super) const MAX_STANDINS: usize = 12_000;

/// A tile the scan decided something has to be done for.
#[derive(Clone, Copy)]
pub(super) struct Want {
    pub(super) layer_index: usize,
    pub(super) tx: i32,
    pub(super) ty: i32,
    pub(super) key: TileKey,
    pub(super) revision: u64,
}

pub(super) fn key_bytes(key: &TileKey) -> usize {
    let side = doc::BUF as usize / key.mip_factor.max(1) as usize;
    side * side * 4
}

/// Drop least recently used entries that are not `protected` until the unprotected ones fit in
/// `budget` bytes. Once over budget it trims to `TRIM_TO` of it, so the calls that follow (one per
/// tile crossed while panning) find room and return after one allocation-free pass, instead of
/// sorting every cached tile each time.
/// Coarsest-level entries are never evicted: the permanent stand-ins are exactly these (see
/// `STANDIN_FACTOR`), and the few view textures of that level are the same pictures. Neither
/// are the entries `keep` says so of (the resident document under full residency).
pub(super) fn trim_lru<V>(
    map: &mut HashMap<TileKey, V>,
    protected: &HashSet<TileKey>,
    budget: usize,
    used: impl Fn(&V) -> u64,
    keep: impl Fn(&TileKey) -> bool,
) {
    const TRIM_TO: f64 = 0.85;
    let protected = |key: &TileKey| key.mip_factor == STANDIN_FACTOR || protected.contains(key) || keep(key);
    let total: usize = map.keys().filter(|key| !protected(key)).map(key_bytes).sum();
    if total <= budget {
        return;
    }
    let mut candidates: Vec<(u64, TileKey, usize)> = map
        .iter()
        .filter(|(key, _)| !protected(key))
        .map(|(key, value)| (used(value), *key, key_bytes(key)))
        .collect();
    candidates.sort_unstable_by_key(|candidate| candidate.0);
    let target = (budget as f64 * TRIM_TO) as usize;
    let mut total = total;
    for (_, key, bytes) in candidates {
        if total <= target {
            break;
        }
        map.remove(&key);
        total -= bytes;
    }
}

impl TileTextureCache {
    /// A finished coarsest-level mip as a texture (the same pixels `build_texture` would upload).
    pub(super) fn standin_texture(&mut self, pixels: Vec<u32>) -> Option<TileTex> {
        let side = doc::BUF / STANDIN_FACTOR as i32;
        if let Some(gpu) = self.gpu.as_mut() {
            let slot = gpu.alloc(STANDIN_FACTOR.trailing_zeros() as u8)?;
            gpu.upload(&slot, doc::as_bytes(&pixels), None);
            return Some(TileTex::Gpu(slot));
        }
        let bytes = glib::Bytes::from_owned(OwnedTilePixels(pixels));
        Some(TileTex::Gdk(
            gdk::MemoryTexture::new(side, side, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, (side * 4) as usize)
                .upcast::<gdk::Texture>(),
        ))
    }

    /// Find tiles of the whole document that still lack a current stand-in and queue up to
    /// `STANDIN_BATCH` of them (in `out`). Stand-ins already on their way are added to `wanted`
    /// so `submit` keeps them. Returns true while stand-ins remain to be built or are in flight.
    /// When nothing is left the scan is remembered and skipped until the document changes.
    pub(super) fn collect_standins(
        &mut self,
        stack: &LayerStack,
        smooth: bool,
        scan_stamp: (u64, u64, bool),
        wanted: &mut HashMap<TileKey, u64>,
        out: &mut Vec<Want>,
    ) -> bool {
        let (grid_w, grid_h) = stack.tile_grid();
        let gpu_mips = self.gpu_flag(smooth, STANDIN_FACTOR);
        let mut waiting = false;
        let mut truncated = false;
        // (The projection's stand-ins when it is shown, else every layer's. Split around live
        // layers, the live layers' only: the groups between them are there only meanwhile, and
        // merging their stand-ins would cost the worker every layer of every position, for
        // pictures shown from their other levels meanwhile.)
        let layers: Vec<usize> = if self.projection_on {
            self.segments.iter().map(Segment::index).filter(|&i| group_of_index(i).is_none_or(|k| k == 0)).collect()
        } else {
            (0..stack.layer_count()).collect()
        };
        'scan: for &layer_index in &layers {
            for ty in 0..grid_h {
                for tx in 0..grid_w {
                    let Some(meta) = self.render_meta(stack, layer_index, tx, ty) else { continue };
                    let key = TileKey {
                        document_id: meta.document_id,
                        layer_id: meta.layer_id,
                        tile_index: meta.tile_index,
                        mip_factor: STANDIN_FACTOR,
                        smooth,
                        gpu_mips,
                    };
                    if self.textures.get(&key).is_some_and(|entry| entry.revision == meta.revision) {
                        continue;
                    }
                    if self.inflight.get(&key) == Some(&meta.revision) {
                        wanted.insert(key, meta.revision);
                        waiting = true;
                        continue;
                    }
                    if out.len() >= STANDIN_BATCH || self.standins.len() + out.len() >= MAX_STANDINS {
                        truncated = out.len() >= STANDIN_BATCH;
                        break 'scan;
                    }
                    wanted.insert(key, meta.revision);
                    out.push(Want { layer_index, tx, ty, key, revision: meta.revision });
                }
            }
        }
        let busy = waiting || truncated || !out.is_empty();
        if !busy {
            // Complete (or the cap was reached): nothing more to do until the document changes.
            self.standin_scan = Some(scan_stamp);
        }
        busy
    }

    /// Prepare all visible tiles for the upcoming draw. Returns false only if the visible set
    /// exceeds the byte budget even after mip selection; the caller then uses its cached viewport
    /// compositor. Texture bytes stay within a 1,024-full-tile payload budget and the scene keeps
    /// a separate maximum of 8,192 visible tile nodes.
    ///
    /// Besides the tiles in view (`tx0..=tx1`, `ty0..=ty1`) this schedules, in the background,
    /// a ring of `ring` tiles around them and, if `prefetch_mip` is not 0, that neighbouring mip
    /// level for the tiles in view.
    pub fn prepare_visible_tiles(
        &mut self,
        stack: &mut LayerStack,
        tx0: i32,
        ty0: i32,
        tx1: i32,
        ty1: i32,
        mip_factor: u8,
        smooth: bool,
        ring: i32,
        prefetch_mip: u8,
    ) -> bool {
        self.tick = self.tick.wrapping_add(1);
        self.try_start_gpu();
        self.drain_finished();
        self.update_projection(stack.layer_count());
        // (Before the stroke's pictures below are keyed with it.)
        self.gpu_ok = smooth && inku_mip::supports_lanczos3();
        // (Before the early return below: a GPU stroke changes pixels the document's stamps do
        // not know about yet.)
        if mip_factor.is_power_of_two() && mip_factor <= 16 {
            if self.projection_on {
                self.merge_painted(stack, mip_factor, smooth);
            } else {
                self.reduce_painted(stack.document_id(), mip_factor, smooth);
            }
        }
        let mip_factor = if mip_factor.is_power_of_two() && mip_factor <= 16 { mip_factor } else { 1 };
        let prefetch_mip = if prefetch_mip != mip_factor && prefetch_mip.is_power_of_two() && prefetch_mip <= 16 {
            prefetch_mip
        } else {
            0
        };
        let ring = ring.clamp(0, 8);
        let gpu_mips = self.gpu_flag(smooth, mip_factor);
        self.update_residency(stack, smooth);
        let signature = VisibleSignature {
            document_id: stack.document_id(),
            composite_stamp: stack.composite_stamp(),
            tx0,
            ty0,
            tx1,
            ty1,
            ring,
            prefetch: prefetch_mip,
            mip_factor,
            smooth,
            gpu_mips,
            projection: self.projection_on,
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
            gpu_mips,
            projection: self.projection_on,
        };
        if self.projection_on {
            return self.prepare_projection(stack, (tx0, ty0, tx1, ty1), mip_factor, smooth, ring, prefetch_mip, signature, view_signature);
        }
        // Trim when the view changes, and also when many pictures were added since the last
        // trim (painting a lot without moving the view used to let them pile up for good).
        let view_moved = self.view_signature != Some(view_signature);
        let prune_view_cache = view_moved || self.textures.len() > self.trimmed_len + TRIM_EVERY;
        if self.signature == Some(signature) {
            return self.tile_mode;
        }
        self.mip_factor = mip_factor;
        self.smooth = smooth;
        self.gpu_mips = gpu_mips;

        let side = doc::BUF as usize / mip_factor as usize;
        let bytes_per_tile = side.saturating_mul(side).saturating_mul(4);
        // (The node limit is GSK's: the GPU compositor draws any number of tiles in a few calls.)
        let max_visible_tiles = if self.gpu.is_some() {
            GPU_VISIBLE_BYTES / bytes_per_tile.max(1)
        } else {
            (MAX_TILE_CACHE_BYTES / bytes_per_tile.max(1)).min(MAX_VISIBLE_TILE_NODES)
        };

        let (grid_w, grid_h) = stack.tile_grid();
        let has_view = tx0 <= tx1 && ty0 <= ty1;
        let (rx0, ry0, rx1, ry1) = if has_view {
            ((tx0 - ring).max(0), (ty0 - ring).max(0), (tx1 + ring).min(grid_w - 1), (ty1 + ring).min(grid_h - 1))
        } else {
            (tx0, ty0, tx1, ty1)
        };
        let ahead_gpu = prefetch_mip != 0 && self.gpu_flag(smooth, prefetch_mip);

        let mut visible = prune_view_cache.then(HashSet::default);
        // Everything that should exist eventually (so queued work that is still wanted stays).
        let mut wanted: HashMap<TileKey, u64> = HashMap::default();
        // In-view tiles that are drawn from another level (or not at all) until theirs is built.
        let mut required_set: HashSet<TileKey> = HashSet::default();
        let mut refresh: Vec<Want> = Vec::new(); // edited, in view: must follow the pen
        let mut cold: Vec<Want> = Vec::new(); // in view, nothing at all to show
        let mut urgent_wants: Vec<Want> = Vec::new(); // in view, shown from another level meanwhile
        let mut background_wants: Vec<Want> = Vec::new(); // ring and neighbouring level
        let mut visible_count = 0usize;

        for layer_index in 0..stack.layer_count() {
            for ty in ry0..=ry1 {
                for tx in rx0..=rx1 {
                    let in_view = (tx0..=tx1).contains(&tx) && (ty0..=ty1).contains(&ty);
                    let Some(meta) = stack.tile_render_metadata(layer_index, tx, ty) else { continue };
                    let key = TileKey {
                        document_id: meta.document_id,
                        layer_id: meta.layer_id,
                        tile_index: meta.tile_index,
                        mip_factor,
                        smooth,
                        gpu_mips,
                    };
                    if in_view {
                        visible_count += 1;
                        if visible_count > max_visible_tiles {
                            // The cause of "canvas draw on CPU" hitches on huge canvases: logged once.
                            if inku_diag::log::enabled() {
                                let needed = stack.layer_count()
                                    * (tx1 - tx0 + 1).max(0) as usize
                                    * (ty1 - ty0 + 1).max(0) as usize;
                                inku_diag::log::note(format!(
                                    "tile view over its node limit (needs {needed}, limit {max_visible_tiles} tiles at 1/{mip_factor} scale, {} layers): canvas drawing falls back to the slower path",
                                    stack.layer_count()
                                ));
                            }
                            self.textures.clear();
                            self.prepared.clear();
                            self.standins.clear();
                            self.standin_scan = None;
                            self.standin_busy = false;
                            self.reset_async();
                            self.signature = Some(signature);
                            self.view_signature = Some(view_signature);
                            self.tile_mode = false;
                            return false;
                        }
                    }
                    if let Some(keys) = visible.as_mut() {
                        keys.insert(key); // the ring is kept too: it is about to scroll in
                    }
                    let want = Want { layer_index, tx, ty, key, revision: meta.revision };
                    let texture_revision = self.textures.get(&key).map(|entry| entry.revision);
                    // Was this level's picture of the tile on screen a moment ago? Only then is it
                    // "the previous picture" a deferred refresh may keep showing. A picture this
                    // level kept from an earlier visit can be many edits old (from before an
                    // effect, or an earlier preview of it): shown next to current tiles it put
                    // old content back on the canvas, as if the picture repeated.
                    let on_screen = self.textures.get(&key).is_some_and(|entry| entry.used >= self.walk_tick);
                    let ready = texture_revision == Some(meta.revision)
                        || self.prepared.get(&key).is_some_and(|entry| entry.revision == meta.revision);
                    if !ready {
                        if !in_view {
                            // Out of view: built (or brought up to date) in the background, so
                            // a pan or zoom finds current pictures instead of old ones.
                            wanted.insert(key, meta.revision);
                            background_wants.push(want);
                        } else if texture_revision.is_some() && on_screen {
                            refresh.push(want);
                        } else if self.has_fallback(&key, meta.revision) {
                            wanted.insert(key, meta.revision);
                            required_set.insert(key);
                            urgent_wants.push(want);
                        } else {
                            cold.push(want);
                        }
                    }

                    if in_view && prefetch_mip != 0 {
                        let ahead = TileKey { mip_factor: prefetch_mip, gpu_mips: ahead_gpu, ..key };
                        let have = self.textures.get(&ahead).is_some_and(|entry| entry.revision == meta.revision)
                            || self.prepared.get(&ahead).is_some_and(|entry| entry.revision == meta.revision);
                        if let Some(keys) = visible.as_mut() {
                            keys.insert(ahead);
                        }
                        if !have {
                            wanted.insert(ahead, meta.revision);
                            background_wants.push(Want { key: ahead, ..want });
                        }
                    }
                }
            }
        }

        // Keep what is in or next to the view; trim everything else to the retained budgets.
        if let Some(mut protected) = visible {
            // The resident copies a GPU stroke paints into are the only up-to-date picture of
            // those tiles until its readbacks land: never evicted meanwhile.
            for &(layer_id, tile_index) in &self.ahead.tiles {
                protected.insert(TileKey { document_id: stack.document_id(), layer_id, tile_index, mip_factor: 1, smooth, gpu_mips: false });
            }
            // (The stand-ins are never evicted: `trim_lru` exempts their level.)
            // Under full residency the document's full-resolution copies are never evicted either.
            let retained = if self.gpu.is_some() { GPU_RETAINED_BYTES } else { RETAINED_TEXTURE_BYTES };
            let (resident, document_id) = (self.residency.on, stack.document_id());
            let keep = |key: &TileKey| resident && key.mip_factor == 1 && key.smooth == smooth && key.document_id == document_id;
            trim_lru(&mut self.textures, &protected, retained, |entry| entry.used, keep);
            trim_lru(&mut self.prepared, &protected, RETAINED_PREPARED_BYTES, |entry| entry.used, |_| false);
        }
        self.view_signature = Some(view_signature);
        if prune_view_cache {
            self.trimmed_len = self.textures.len();
        }

        // Prefetching only runs once the content has held still for a pass. If it was held back,
        // look again on the next draw (the signature is dropped at the end of this pass).
        let quiet = self.last_stamp == Some(signature.composite_stamp);
        self.last_stamp = Some(signature.composite_stamp);
        // The stand-ins of the whole document (not only the view and its ring) are built in the
        // same quiet moments: they are what a tile falls back on when the zoom outruns its level.
        let scan_stamp = (signature.composite_stamp, stack.render_structure_stamp(), smooth);
        let standins_stale = !self.worker.failed && self.standin_scan != Some(scan_stamp);
        let mut standin_wants: Vec<Want> = Vec::new();
        let mut standins_busy = false;
        if quiet && standins_stale {
            standins_busy = self.collect_standins(stack, smooth, scan_stamp, &mut wanted, &mut standin_wants);
        }
        let deferred = !quiet && (!background_wants.is_empty() || standins_stale);
        if !quiet {
            background_wants.clear();
        }
        if !standin_wants.is_empty() {
            // Cheap and valuable: ahead of the ring and the neighbouring level.
            standin_wants.append(&mut background_wants);
            background_wants = standin_wants;
        }

        // Full residency: a zoomed-out picture wanted of a tile whose full-resolution copy is
        // resident and current is reduced from it on the GPU right now (up to a cap per pass),
        // never by the worker. Quiet passes fill in the rest of the residency.
        let mut resident_waiting: Vec<TileKey> = Vec::new();
        let mut resident_busy = false;
        if self.residency.on {
            // The fill only uses idle passes: content settled, the view holding still and nothing
            // else built this pass or waited for from the worker. (Filling during a zoom right after opening, or between the
            // previews of an effect, cost those frames more than it later saved them.)
            self.residency.still = if quiet { self.residency.still.saturating_add(1) } else { 0 };
            let idle = !view_moved && refresh.is_empty() && cold.is_empty() && urgent_wants.is_empty() && self.required_keys.is_empty();
            if self.residency.still >= RESIDENT_SETTLE_PASSES && idle {
                resident_busy |= !self.fill_residency(stack, smooth, (tx0, ty0, tx1, ty1), RESIDENT_FILL_US);
            } else {
                // (Not filled for this content yet: look again next pass, once it is idle.)
                let stamp = (stack.document_id(), signature.composite_stamp, stack.render_structure_stamp(), smooth);
                resident_busy |= self.residency.complete != Some(stamp);
            }
            let (mut in_view, rest) = self.split_resident(std::mem::take(&mut cold));
            cold = rest;
            let (urgent_now, rest) = self.split_resident(std::mem::take(&mut urgent_wants));
            urgent_wants = rest;
            in_view.extend(urgent_now);
            // Ahead work for tiles not resident yet is left to the fill, which reaches them soon
            // (the worker would build pictures the GPU is about to make anyway), except stand-ins
            // until the fill is complete: zooming out before then must find them, or tiles show
            // nothing. (Sending all of it to the worker meanwhile cost a zoom right after opening
            // a big drawing 5% of its frames on time.)
            let (ahead_now, rest) = self.split_resident(std::mem::take(&mut background_wants));
            let filled = self.residency.complete
                == Some((stack.document_id(), signature.composite_stamp, stack.render_structure_stamp(), smooth));
            if !filled {
                background_wants = rest.into_iter().filter(|want| want.key.mip_factor == STANDIN_FACTOR).collect();
            }
            let (view_cap, ahead_cap) = if smooth { RESIDENT_REDUCE_SMOOTH } else { RESIDENT_REDUCE_HARD };
            resident_waiting = self.reduce_from_resident(in_view, view_cap).into_iter().map(|want| want.key).collect();
            resident_busy |= !resident_waiting.is_empty();
            resident_busy |= !self.reduce_from_resident(ahead_now, ahead_cap).is_empty();
            // (Stand-ins made here never come back from the worker, which is what would drop the
            // signature for the next scan: drop it now, while any remain.)
            resident_busy |= standins_busy;
        }

        // Work that cannot wait: tiles edited in view, and tiles with nothing to show (up to a
        // few; a big cold set is left to the worker and fills in as it lands).
        // The GPU canvas builds a missing tile with one upload (and a GPU reduction): it can
        // afford more of them per frame than the GSK path, and every one built now is a hole
        // (a layer showing what is under it) that never appears.
        let sync_cold = if self.gpu.is_some() { GPU_SYNC_COLD_TILES } else { SYNC_COLD_TILES };
        let need_async = !urgent_wants.is_empty()
            || cold.len() > sync_cold
            || !background_wants.is_empty()
            || refresh.len() > REFRESH_SYNC_TILES;
        let shared = if need_async { self.worker.shared() } else { self.worker.shared.clone() };
        let mut sync_jobs: Vec<Job> = Vec::new();
        // Edited tiles follow the pen right away: a brush touches a handful per frame. An edit of
        // a whole layer (fill, invert, undo of a transform, every preview of an effect) touches
        // every tile in view at once: none of them are built here (64 a pass cost 8 ms of
        // full-resolution uploads, and built all at once froze a 16k view for half a second).
        // They go to the worker and keep their previous picture until theirs arrives.
        let mass_edit = refresh.len() > REFRESH_SYNC_TILES;
        let mut deferred_refresh: Vec<Want> = Vec::new();
        for want in &refresh {
            if mass_edit {
                deferred_refresh.push(*want);
            } else if let Some(job) = self.make_job(stack, want, true) {
                sync_jobs.push(job);
            }
        }
        for (index, want) in cold.iter().enumerate() {
            if index < sync_cold || shared.is_none() {
                if let Some(job) = self.make_job(stack, want, false) {
                    sync_jobs.push(job);
                }
            } else {
                wanted.insert(want.key, want.revision);
                required_set.insert(want.key);
                urgent_wants.push(*want);
            }
        }
        // (After the cold tiles: a stale picture can wait, a tile with nothing to show cannot.)
        for want in deferred_refresh {
            wanted.insert(want.key, want.revision);
            required_set.insert(want.key);
            self.stale_ok.insert(want.key);
            urgent_wants.push(want);
        }

        match shared {
            Some(shared) => {
                let mut urgent_jobs = Vec::new();
                for want in &urgent_wants {
                    if self.inflight.get(&want.key) != Some(&want.revision)
                        && let Some(job) = self.make_job(stack, want, false) {
                            urgent_jobs.push(job);
                        }
                }
                let mut background_jobs = Vec::new();
                for want in &background_wants {
                    if background_jobs.len() >= MAX_QUEUED_JOBS {
                        break;
                    }
                    if self.inflight.get(&want.key) != Some(&want.revision)
                        && let Some(job) = self.make_job(stack, want, false) {
                            background_jobs.push(job);
                        }
                }
                self.required_keys = required_set;
                self.standin_busy = standins_busy;
                self.submit(&shared, urgent_jobs, background_jobs, &wanted);
                let inflight = &self.inflight;
                self.required_keys.retain(|key| inflight.contains_key(key));
            }
            None => {
                // No worker: everything that is needed is built here, as it always was.
                for want in &urgent_wants {
                    if let Some(job) = self.make_job(stack, want, false) {
                        sync_jobs.push(job);
                    }
                }
                self.required_keys.clear();
                self.inflight.clear();
                self.standin_busy = false;
            }
        }
        self.build_sync(sync_jobs);
        // (Resident tiles over this pass's cap: drawn from another level until the next pass.)
        self.required_keys.extend(resident_waiting);
        self.residency_busy = resident_busy;

        self.signature = if deferred || resident_busy { None } else { Some(signature) };
        self.tile_mode = true;
        true
    }

    /// Retrieve the texture for a visible tile. Its own level is used once built; until then the
    /// closest other level holding the same pixels stands in, so there is never a hole or an old
    /// picture. All GTK texture resources remain owned by this renderer.
    pub fn tile_texture(
        &mut self,
        stack: &LayerStack,
        layer_index: usize,
        tx: i32,
        ty: i32,
    ) -> Option<TileTex> {
        if self.walk_tick != self.tick {
            // The first tile of a frame that is drawn tile by tile.
            self.prev_walk_tick = self.walk_tick;
            self.walk_tick = self.tick;
        }
        // Check the cheap identity/revision metadata before asking the document for its Arc.
        // A cache hit is the common case during pointer motion and repeated draws; cloning the
        // pixel Arc here would add refcount traffic for every visible tile on every frame.
        if self.projection_on && self.is_held(layer_index) {
            return self.held_texture(stack, layer_index, tx, ty);
        }
        let Some(meta) = self.render_meta(stack, layer_index, tx, ty) else {
            return self.ahead_texture(stack, layer_index, tx, ty);
        };
        let key = TileKey {
            document_id: meta.document_id,
            layer_id: meta.layer_id,
            tile_index: meta.tile_index,
            mip_factor: self.mip_factor.max(1),
            smooth: self.smooth,
            gpu_mips: self.gpu_mips,
        };
        let ahead = self.is_ahead(&key);
        if let Some(entry) = self.textures.get_mut(&key) {
            // (An ahead tile's picture is newer than the document's revision says.)
            if entry.revision == meta.revision || ahead {
                entry.used = self.tick;
                let texture = entry.texture.clone();
                if !self.stale_ok.is_empty() {
                    self.stale_ok.remove(&key); // (current again)
                }
                return Some(texture);
            }
        }
        if ahead {
            // Never a picture built from the document's older pixels: the resident copy stands in.
            return self.ahead_texture(stack, layer_index, tx, ty);
        }
        if self.prepared.get(&key).is_some_and(|entry| entry.revision == meta.revision) {
            let prepared = self.prepared.remove(&key)?;
            let old = self.textures.remove(&key);
            self.stale_ok.remove(&key);
            return self.build_texture(key, &meta, tx, ty, prepared, old);
        }
        if let Some(fallback) = self.fallback_texture(&key, meta.revision) {
            return Some(fallback);
        }
        // A deferred refresh: the previous picture until the new one arrives, as long as it is
        // the picture that was on screen (it stays so while it is drawn every frame). One kept
        // from an earlier visit to this level may be many edits old: never shown.
        if self.stale_ok.contains(&key) {
            let (tick, shown) = (self.tick, self.prev_walk_tick);
            if let Some(entry) = self.textures.get_mut(&key).filter(|entry| entry.used >= shown) {
                entry.used = tick;
                return Some(entry.texture.clone());
            }
            self.stale_ok.remove(&key);
        }
        None
    }

    /// The tile's picture at `factor` (the level after the shown one, cross-faded in close to the
    /// switch to it), if it is built and current. Never builds anything: the prefetch of the level
    /// the zoom is heading for (`prefetch_mip_factor`) is what makes it ready in time.
    pub fn coarser_slot(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32, factor: u8) -> Option<std::rc::Rc<inku_compositor::GpuSlot>> {
        let meta = self.render_meta(stack, layer_index, tx, ty)?;
        let key = TileKey {
            document_id: meta.document_id,
            layer_id: meta.layer_id,
            tile_index: meta.tile_index,
            mip_factor: factor,
            smooth: self.smooth,
            gpu_mips: self.gpu_flag(self.smooth, factor),
        };
        // (A tile a stroke is painting is ahead of the document: its coarser picture is older.)
        if self.is_ahead(&key) {
            return None;
        }
        let entry = self.textures.get_mut(&key).filter(|entry| entry.revision == meta.revision)?;
        entry.used = self.tick;
        match &entry.texture {
            TileTex::Gpu(slot) => Some(slot.clone()),
            TileTex::Gdk(_) => None,
        }
    }

    /// A tile a GPU stroke is painting (possibly one the document does not have yet): its
    /// picture at the shown level if reduced, else its resident full-resolution copy.
    pub(super) fn ahead_texture(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileTex> {
        if self.ahead.tiles.is_empty() {
            return None;
        }
        let layer_id = match group_of_index(layer_index) {
            Some(k) => group_layer_id(k),
            None => stack.layer_id(layer_index)?,
        };
        let (tw, th) = stack.tile_grid();
        if tx < 0 || ty < 0 || tx >= tw || ty >= th {
            return None;
        }
        let tile_index = (ty * tw + tx) as usize;
        let key = TileKey {
            document_id: stack.document_id(),
            layer_id,
            tile_index,
            mip_factor: self.mip_factor.max(1),
            smooth: self.smooth,
            gpu_mips: self.gpu_mips,
        };
        if !self.is_ahead(&key) {
            return None;
        }
        let key0 = TileKey { mip_factor: 1, gpu_mips: false, ..key };
        for key in [key, key0] {
            if let Some(entry) = self.textures.get_mut(&key) {
                entry.used = self.tick;
                return Some(entry.texture.clone());
            }
        }
        None
    }

    pub(super) fn build_texture(
        &mut self,
        key: TileKey,
        meta: &TileRenderMetadata,
        tx: i32,
        ty: i32,
        prepared: PreparedTile,
        old: Option<CachedTexture>,
    ) -> Option<TileTex> {
        let side = doc::BUF / key.mip_factor as i32;
        let on_border = tx == 0 || ty == 0 || tx == meta.tile_grid.0 - 1 || ty == meta.tile_grid.1 - 1;
        // The damage is only trusted if this texture's pixels were the last ones built from the
        // tile: any other consumer of the document's damage (another level) makes it incomplete.
        // Border tiles are uploaded whole because edge-clamping affects their gutters.
        let patch = if on_border {
            None
        } else {
            old.as_ref()
                .filter(|old| old.serial.checked_add(1) == Some(prepared.serial))
                .and_then(|_| mip_region_bounds(prepared.damage, key.mip_factor))
        };

        let texture = if let Some(gpu) = self.gpu.as_mut() {
            // GPU canvas: the picture goes into an atlas slot; an edit patches the old slot in
            // place with just the rectangle that changed.
            let (slot, region) = match old.map(|o| o.texture) {
                Some(TileTex::Gpu(slot)) if patch.is_some() => (slot, patch),
                _ => (gpu.alloc(key.mip_factor.trailing_zeros() as u8)?, None),
            };
            gpu.upload(&slot, &prepared.bytes, region);
            TileTex::Gpu(slot)
        } else {
            let mut builder = gdk::MemoryTextureBuilder::new()
                .set_bytes(Some(&prepared.bytes))
                .set_width(side)
                .set_height(side)
                .set_stride((side * 4) as usize)
                .set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);
            // GTK 4.16 can retain the previous texture and limit redraw/upload to the region
            // that changed.
            if let (Some((x, y, width, height)), Some(TileTex::Gdk(old_texture))) = (patch, old.as_ref().map(|o| &o.texture)) {
                let region = cairo::Region::create_rectangle(&cairo::RectangleInt::new(x, y, width, height));
                builder = builder.set_update_texture(Some(old_texture)).set_update_region(Some(&region));
            }
            inku_diag::perf::texture_upload(side as u64 * side as u64 * 4);
            TileTex::Gdk(builder.build().upcast::<gdk::Texture>())
        };
        // The revision was checked against the document's before this was called, and prepared
        // bytes are only accepted for that same revision.
        self.textures.insert(
            key,
            CachedTexture { revision: prepared.revision, serial: prepared.serial, used: self.tick, texture: texture.clone() },
        );
        Some(texture)
    }

    /// The texture of the nearest other mip level that holds this revision of the tile; finer
    /// levels first at equal distance (sharper rather than blurrier). The same tile area is
    /// covered by every level, so it is drawn into the same rectangle.
    pub(super) fn fallback_texture(&mut self, key: &TileKey, revision: u64) -> Option<TileTex> {
        let target = key.mip_factor.max(1).trailing_zeros() as i32;
        for distance in 1..=MAX_MIP_EXP {
            for exp in [target - distance, target + distance] {
                if !(0..=MAX_MIP_EXP).contains(&exp) {
                    continue;
                }
                let factor = 1u8 << exp;
                let other = TileKey { mip_factor: factor, gpu_mips: self.gpu_flag(key.smooth, factor), ..*key };
                if let Some(entry) = self.textures.get_mut(&other)
                    && entry.revision == revision {
                        entry.used = self.tick;
                        return Some(entry.texture.clone());
                    }
            }
        }
        None
    }
}
