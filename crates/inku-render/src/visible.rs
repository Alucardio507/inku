//! Each frame's tiles: what the view wants, what is ready, what is built now or ahead, and
//! the picture each visible tile is drawn with (never stale, never a hole).

use super::*;

/// Every tile of the document also keeps a permanent coarsest-level (1/16) picture: 24 x 24
/// pixels, 2.3 KB. It is the stand-in that guarantees a tile is never a hole, however fast the
/// zoom outruns the level being built (tiles that were off screen a moment ago have no other
/// picture at all). Built once the content holds still, exempt from eviction.
pub(super) const STANDIN_FACTOR: u8 = 16;

/// Upper bound on kept stand-ins (about 28 MB): bigger documents simply keep the nearest ones.
const MAX_STANDINS: usize = 12_000;

/// Zoomed-out pictures reduced per pass, smooth and hard: in view, of the whole drawing's
/// stand-ins, and what else is built ahead. Sized in GPU time (the work lands before the frame's
/// composite), about a millisecond on an RX 9070 XT (smooth: 64 tiles ~0.6-1 ms, 256 tiles 2-8 ms,
/// which missed frames; hard mips are copies, 512 well under a millisecond).
const REDUCE_IN_VIEW: (usize, usize) = (64, 512);
const REDUCE_STANDINS: (usize, usize) = (64, 256);
const REDUCE_AHEAD: (usize, usize) = (16, 128);

/// Sources uploaded per pass for what is only built ahead, at most (256 KiB each).
const UPLOADS_AHEAD: usize = 32;

/// A picture something has to be done for.
#[derive(Clone, Copy)]
pub(super) struct Want {
    pub(super) layer_index: usize,
    pub(super) tx: i32,
    pub(super) ty: i32,
    pub(super) key: TileKey,
    pub(super) revision: u64,
}

/// The tiles `view` with `ring` more around them, on the grid.
fn with_ring(view: TileRect, ring: i32, grid: (i32, i32)) -> TileRect {
    let (x0, y0, x1, y1) = view;
    if x0 > x1 || y0 > y1 {
        return view; // (nothing in view)
    }
    ((x0 - ring).max(0), (y0 - ring).max(0), (x1 + ring).min(grid.0 - 1), (y1 + ring).min(grid.1 - 1))
}

pub(super) fn key_bytes(key: &TileKey) -> usize {
    let side = doc::BUF as usize / key.mip_factor.max(1) as usize;
    side * side * 4
}

/// Drop least recently used entries but those to `keep` until the others fit in
/// `budget` bytes. Once over budget it trims to `TRIM_TO` of it, so the calls that follow (one per
/// tile crossed while panning) find room and return after one allocation-free pass, instead of
/// sorting every cached tile each time.
/// Coarsest-level entries are never evicted: the permanent stand-ins are exactly these (see
/// `STANDIN_FACTOR`), and the few view textures of that level are the same pictures.
pub(super) fn trim_lru<V>(map: &mut HashMap<TileKey, V>, budget: usize, used: impl Fn(&V) -> u64, keep: impl Fn(&TileKey) -> bool) {
    const TRIM_TO: f64 = 0.85;
    let protected = |key: &TileKey| key.mip_factor == STANDIN_FACTOR || keep(key);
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
    /// Up to `cap` tiles of the whole document that lack a current stand-in. When there are none
    /// the scan is remembered and skipped until the document changes.
    fn missing_standins(&mut self, stack: &LayerStack, smooth: bool, cap: usize) -> Vec<Want> {
        let stamp = content_stamp_of(stack, smooth);
        if self.standin_scan == Some(stamp) {
            return Vec::new();
        }
        let (grid_w, grid_h) = stack.tile_grid();
        let room = MAX_STANDINS.saturating_sub(self.textures.keys().filter(|key| key.mip_factor == STANDIN_FACTOR).count());
        let mut out = Vec::new();
        // (Not of the groups between live layers: they are there only meanwhile.)
        let layers: Vec<usize> = self.segments.iter().map(Segment::index).filter(|&i| group_of_index(i).is_none_or(|k| k == 0)).collect();
        'scan: for layer_index in layers {
            for (tx, ty) in (0..grid_h).flat_map(|ty| (0..grid_w).map(move |tx| (tx, ty))) {
                let Some(Want { key, revision, .. }) = self.want(stack, layer_index, tx, ty, STANDIN_FACTOR, smooth) else { continue };
                // (Where a stroke paints: built once at its end, not every frame meanwhile.)
                if self.is_current(&key, revision) || self.is_ahead(&key) {
                    continue;
                }
                if out.len() >= cap.min(room) {
                    break 'scan;
                }
                out.push(Want { layer_index, tx, ty, key, revision });
            }
        }
        if out.is_empty() {
            self.standin_scan = Some(stamp);
        }
        out
    }

    /// The picture of a tile of a layer (or group) at a level, with the revision it should have.
    /// None where nothing is.
    fn want(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32, mip_factor: u8, smooth: bool) -> Option<Want> {
        let meta = self.render_meta(stack, layer_index, tx, ty)?;
        let key = TileKey { document_id: meta.document_id, layer_id: meta.layer_id, tile_index: meta.tile_index, mip_factor, smooth };
        Some(Want { layer_index, tx, ty, key, revision: meta.revision })
    }

    /// Is this revision of the picture there?
    pub(super) fn is_current(&self, key: &TileKey, revision: u64) -> bool {
        self.textures.get(key).is_some_and(|entry| entry.revision == revision)
    }

    /// The tile (`tx`, `ty`) of a layer (or group) at the shown level; None off the grid.
    pub(super) fn shown_key(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileKey> {
        let layer_id = match group_of_index(layer_index) {
            Some(k) => u64::MAX - k as u64,
            None => stack.layer_id(layer_index)?,
        };
        let (tw, th) = stack.tile_grid();
        (tx >= 0 && ty >= 0 && tx < tw && ty < th).then(|| TileKey {
            document_id: stack.document_id(),
            layer_id,
            tile_index: (ty * tw + tx) as usize,
            mip_factor: self.mip_factor(),
            smooth: self.smooth,
        })
    }

    /// Prepare the tiles in `view` for the upcoming draw: within this pass's budgets, what is in
    /// view first, then (once the content holds still) the stand-ins, a ring of `ring` tiles
    /// around the view, and, if `prefetch_mip` is not 0, that zoom level for the tiles in view.
    /// Ask `pending_required` whether anything is left. False without the GPU canvas.
    pub fn prepare_visible_tiles(&mut self, stack: &mut LayerStack, view: TileRect, mip_factor: u8, smooth: bool, ring: i32, prefetch_mip: u8) -> bool {
        let _part = inku_diag::part("tiles: choose");
        self.tick = self.tick.wrapping_add(1);
        self.try_start_gpu();
        if self.gpu.is_none() {
            return false;
        }
        self.update_segments(stack.layer_count());
        self.map_sources(stack);
        self.merge_painted(stack, mip_factor, smooth);
        self.update_residency(stack, smooth);
        let view_signature = ViewSignature { document_id: stack.document_id(), structure_stamp: stack.render_structure_stamp(), view, mip_factor, smooth };
        let signature = VisibleSignature { view: view_signature, composite_stamp: stack.composite_stamp(), ring, prefetch: prefetch_mip };
        if self.signature == Some(signature) {
            return true;
        }
        (self.mip_factor, self.smooth) = (mip_factor, smooth);
        let view_moved = self.view_signature != Some(view_signature);
        let prune = view_moved || self.textures.len() > self.trimmed_len + TRIM_EVERY || self.sources.len() > self.trimmed_sources + TRIM_EVERY;

        // What is out of date: in view, by how soon it has to be there, and ahead of the view.
        // `refresh`: edited, on screen a moment ago (must follow the pen); `cold`: nothing at all
        // to show; `urgent`: shown from another level meanwhile.
        let (mut refresh, mut cold, mut urgent, mut ahead) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut near: HashSet<TileKey> = HashSet::default();
        let shown: Vec<usize> = self.segments.iter().map(Segment::index).collect();
        let switching = self.shown != self.segments;
        let mut switch_checks: Vec<(TileKey, u64)> = Vec::new();
        let (rx0, ry0, rx1, ry1) = with_ring(view, ring, stack.tile_grid());
        for (tx, ty) in (ry0..=ry1).flat_map(|ty| (rx0..=rx1).map(move |tx| (tx, ty))) {
            let in_view = (view.0..=view.2).contains(&tx) && (view.1..=view.3).contains(&ty);
            for &layer_index in &shown {
                let Some(want) = self.want(stack, layer_index, tx, ty, mip_factor, smooth) else { continue };
                let Want { key, revision, .. } = want;
                if prune {
                    near.insert(key); // (the ring is kept too: it is about to scroll in)
                }
                let painted = self.is_ahead(&key);
                // (Painted where the level's picture is older: reduced again from the painted
                // full-resolution picture, which is current.)
                let ready = if painted { self.ahead_current(&key) } else { self.is_current(&key, revision) };
                if !ready && in_view {
                    switch_checks.push((key, revision));
                    // (On screen a moment ago: only then is it "the previous picture" a refresh
                    // that waits may keep showing. One kept from an earlier visit to a level can
                    // be many edits old.)
                    if self.textures.get(&key).is_some_and(|entry| entry.used >= self.walk_tick) {
                        refresh.push(want);
                    } else if self.other_level(&key, |entry| entry.revision == revision).is_some() {
                        urgent.push(want);
                    } else {
                        cold.push(want);
                    }
                } else if !ready && !painted {
                    ahead.push(want);
                }
                if in_view && prefetch_mip != 0 && !painted {
                    let key = key.at(prefetch_mip);
                    if prune {
                        near.insert(key);
                    }
                    if !self.is_current(&key, revision) {
                        ahead.push(Want { key, ..want });
                    }
                }
            }
        }
        if prune {
            self.trim(stack, &near, self.short.budget(GPU_RETAINED_BYTES));
            self.trimmed_len = self.textures.len();
        }
        self.view_signature = Some(view_signature);

        // Building ahead waits until the content held still for a pass.
        let quiet = self.last_stamp.replace(signature.composite_stamp) == Some(signature.composite_stamp);
        self.busy = !quiet;
        self.busy |= self.residency.on && !self.fill_residency(stack, view, quiet, quiet && !view_moved && switch_checks.is_empty());

        // An edit of a whole layer (every tile in view at once) keeps its previous pictures while
        // tiles with nothing to show are built first.
        let cap = |(soft, hard): (usize, usize)| if smooth { soft } else { hard };
        let mut budget = Budget::PASS;
        let in_view = if refresh.len() > REFRESH_SYNC_TILES { [cold, refresh, urgent] } else { [refresh, cold, urgent] }.concat();
        self.waiting = !self.build(stack, in_view, &mut budget, cap(REDUCE_IN_VIEW)).is_empty();
        if quiet && !self.waiting {
            budget.uploads = budget.uploads.min(UPLOADS_AHEAD);
            let standins = self.missing_standins(stack, smooth, cap(REDUCE_STANDINS));
            for (wants, cap) in [(standins, cap(REDUCE_STANDINS)), (ahead, cap(REDUCE_AHEAD))] {
                let (some, before) = (!wants.is_empty(), self.content_stamp());
                self.build(stack, wants, &mut budget, cap);
                // (Another pass while each gets somewhere: what finds no room now is let be.)
                self.busy |= some && self.content_stamp() != before;
            }
        }
        // Switching: the new segments are shown once each of their pictures in view has something
        // to show (current, built since the switch began, or from another level).
        if switching {
            let showable = |(key, revision): &(TileKey, u64)| {
                self.is_ahead(key)
                    || self.is_current(key, *revision)
                    || self.textures.get(key).is_some_and(|entry| entry.used >= self.switch_from)
                    || self.other_level(key, |entry| entry.revision == *revision).is_some()
            };
            if switch_checks.iter().all(showable) {
                for (key, _) in &switch_checks {
                    if let Some(entry) = self.textures.get_mut(key) {
                        entry.used = self.tick;
                    }
                }
                self.shown = self.segments.clone();
            } else {
                self.busy = true;
            }
        }
        self.signature = (!self.waiting && !self.busy).then_some(signature);
        true
    }

    /// Trim what is not in or next to the view (`near`) to `budget` bytes. Full residency keeps
    /// the full-resolution pictures besides, but only as they are now: those of layers gone or
    /// changed since count as the rest does.
    pub(super) fn trim(&mut self, stack: &LayerStack, near: &HashSet<TileKey>, budget: usize) {
        // (Held segments' pictures are on screen; ahead ones are the only up-to-date ones.)
        let held: Vec<u64> = self.shown.iter().filter(|s| !self.segments.contains(s)).filter_map(|s| Some(self.shown_key(stack, s.index(), 0, 0)?.layer_id)).collect();
        let (resident, smooth, shown) = (self.residency.on, self.smooth, self.mip_factor);
        let ahead = &self.ahead.positions;
        let full = |key: &TileKey| key.mip_factor == 1 && key.smooth == smooth;
        let (tw, th) = stack.tile_grid();
        let most = self.segments.len() * (tw * th) as usize + budget / (doc::BUF * doc::BUF * 4) as usize;
        // (Worked out only once there are more than can be current: this runs whenever the view moves.)
        let current: Option<HashSet<TileKey>> = (resident && self.textures.keys().filter(|key| full(key)).count() > most).then(|| {
            let all = self.segments.iter().flat_map(|s| (0..tw * th).map(move |t| (s.index(), t % tw, t / tw)));
            all.filter_map(|(i, tx, ty)| {
                let (key, meta) = (self.shown_key(stack, i, tx, ty)?.at(1), self.render_meta(stack, i, tx, ty)?);
                self.is_current(&key, meta.revision).then_some(key)
            })
            .collect()
        });
        let keep = |key: &TileKey| {
            near.contains(key)
                || (resident && full(key) && current.as_ref().is_none_or(|current| current.contains(key)))
                || held.contains(&key.layer_id)
                || ((key.mip_factor == 1 || key.mip_factor == shown) && ahead.contains(&(key.layer_id, key.tile_index)))
        };
        trim_lru(&mut self.textures, budget, |entry| entry.used, keep);
        self.trim_sources(stack, 0);
    }

    /// The picture to draw a visible tile with. Its own level is used once built; until then the
    /// closest other level holding the same pixels stands in, so there is never a hole or an old
    /// picture.
    pub fn tile_texture(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<Rc<GpuSlot>> {
        if self.walk_tick != self.tick {
            // The first tile of a frame that is drawn tile by tile.
            self.prev_walk_tick = self.walk_tick;
            self.walk_tick = self.tick;
        }
        let key = self.shown_key(stack, layer_index, tx, ty)?;
        let full = key.at(1);
        let found = if self.is_held(layer_index) {
            [key.mip_factor, STANDIN_FACTOR, 1, 2, 4, 8].map(|f| key.at(f)).into_iter().find(|key| self.textures.contains_key(key))
        } else if self.is_ahead(&key) {
            // (The level's picture if it has everything painted, else the painted one itself;
            // never one made from the document's older pixels.)
            Some(if self.ahead_current(&key) { key } else { full })
        } else {
            // Not built yet (a whole layer edited, more than a pass builds): what was on screen
            // until then, whatever its level. One kept from an earlier visit to a level may be
            // many edits old: never shown.
            let revision = self.render_meta(stack, layer_index, tx, ty)?.revision;
            let was_shown = |entry: &CachedTexture| entry.used >= self.prev_walk_tick;
            let this = |ok: &dyn Fn(&CachedTexture) -> bool| self.textures.get(&key).is_some_and(ok).then_some(key);
            this(&|entry| entry.revision == revision)
                .or_else(|| self.other_level(&key, |entry| entry.revision == revision))
                .or_else(|| this(&was_shown))
                .or_else(|| self.other_level(&key, was_shown))
        };
        let entry = self.textures.get_mut(&found?)?;
        entry.used = self.tick;
        Some(entry.slot.clone())
    }

    /// The tile's picture at `factor` (the level after the shown one, cross-faded in close to the
    /// switch to it), if it is built and current. Never builds anything: the prefetch of the level
    /// the zoom is heading for (`prefetch_mip_factor`) is what makes it ready in time.
    pub fn coarser_slot(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32, factor: u8) -> Option<Rc<GpuSlot>> {
        let Want { key, revision, .. } = self.want(stack, layer_index, tx, ty, factor, self.smooth)?;
        // (A tile a stroke is painting is ahead of the document: its coarser picture is older.)
        if self.is_ahead(&key) {
            return None;
        }
        let entry = self.textures.get_mut(&key).filter(|entry| entry.revision == revision)?;
        entry.used = self.tick;
        Some(entry.slot.clone())
    }

    /// The nearest other level's picture of the tile that is one to show (`ok`); finer levels
    /// first at equal distance (sharper rather than blurrier).
    fn other_level(&self, key: &TileKey, ok: impl Fn(&CachedTexture) -> bool) -> Option<TileKey> {
        let target = key.mip_factor.trailing_zeros() as i32;
        (1..=MAX_MIP_EXP)
            .flat_map(|distance| [target - distance, target + distance])
            .filter(|exp| (0..=MAX_MIP_EXP).contains(exp))
            .map(|exp| key.at(1 << exp))
            .find(|key| self.textures.get(key).is_some_and(&ok))
    }
}
