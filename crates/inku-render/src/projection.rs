//! The projection, what the GPU canvas shows: the visible layers merged per tile position, at
//! full resolution, and only then reduced to the zoom level shown. One picture per position
//! instead of one per layer, so a frame costs the same whatever the layer count. (Only the GSK
//! path, without the GPU canvas, still draws each layer's own levels.)
//!
//! Why merged first: a zoomed-out picture of a single layer turns the share of a screen pixel a
//! line covers into translucency, and translucent layers stack. Two copies of an opaque 1 px
//! line at 1/2 showed at 75% (darker, thicker) where the canvas has one 50% line. Reduced from
//! the merged picture, the copies are one line at every zoom (and any future way of stacking
//! layers is right at every zoom by being written once, in the merge).
//!
//! The projection is one more layer to the cache (`group_layer_id` in its keys), so the rules of
//! `visible` hold for it unchanged: levels built ahead, stand-ins, the nearest level of the same
//! picture while one is built, never a stale picture, never a hole. Its revision at a position
//! (`group_meta`) changes with any of its visible layers' picture there, a layer shown, hidden,
//! moved or given another opacity.
//!
//! How a projection picture is made:
//!
//! * On the GPU (`merge_projection`): from the layers' sources in the atlas (each layer's own
//!   tiles, no border; see `sources`), uploaded first where they are not current, with
//!   `GpuCanvas::merge_layers`; zoomed out, the merged picture is reduced like a resident tile.
//!   Everything in view goes this way, up to a budget per pass.
//! * On the CPU (the worker; `JobPixels::Stack`): merged with `doc::layer_over` and reduced, for
//!   what is built ahead (ring, the next level, stand-ins) when the document is not all
//!   resident, and what is over the pass's budget. The two are byte for byte the same merge
//!   (the compositor's tests compare them).
//! * A GPU stroke paints the layers' sources (ahead of the document); the projection of each
//!   position it touched is merged again from them right away (`merge_painted`), and a live
//!   layer's own pictures there too.
//!
//! Live layers (`set_live_layers`): while a layer changes as a whole every frame (a floating
//! transform, an effect preview), merging the stack again each frame would cost the layer count;
//! the stack is then shown in segments (`Segment`): each live layer on its own, as layer by layer,
//! and the layers between them merged into groups, which do not change meanwhile. Zoomed out, a
//! live layer is reduced alone (its coverage turns to translucency again) until it is released
//! and the whole projection is shown again.

use super::*;

/// Merged groups at most (one more than the live layers): with more live layers, every layer is
/// shown on its own.
const MAX_GROUPS: usize = 64;

/// Group numbers: those shown and those being built never share one.
const GROUP_IDS: usize = 2 * MAX_GROUPS;

/// Group `k`'s layer id in the cache's keys (no layer has one). Group 0 is the whole stack (the
/// projection when nothing is live); the groups between live layers are 1 and up.
pub(super) fn group_layer_id(k: usize) -> u64 {
    u64::MAX - k as u64
}

/// Whether a key's layer id is a group's.
pub(super) fn is_group_layer(layer_id: u64) -> bool {
    layer_id > u64::MAX - GROUP_IDS as u64
}

/// The projection as a layer index, for `tile_texture` and `coarser_slot` (group 0; group `k` is
/// `PROJECTION - k`, as `shown_layers` gives them).
pub const PROJECTION: usize = usize::MAX;

/// The group a layer index stands for, if it is one (see `PROJECTION`).
pub(super) fn group_of_index(index: usize) -> Option<usize> {
    (index > usize::MAX - GROUP_IDS).then(|| usize::MAX - index)
}

/// A part of the stack as the projection shows it, bottom to top.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Segment {
    /// Layers merged (indices `layers`), as group `k`.
    Group { k: usize, layers: std::ops::Range<usize> },
    /// A live layer, on its own.
    Layer(usize),
}

impl Segment {
    /// The layer index the segment is drawn and keyed as.
    pub(super) fn index(&self) -> usize {
        match self {
            Segment::Group { k, .. } => PROJECTION - k,
            Segment::Layer(i) => *i,
        }
    }

    /// The layers it shows.
    pub(super) fn layers(&self) -> std::ops::Range<usize> {
        match self {
            Segment::Group { layers, .. } => layers.clone(),
            Segment::Layer(i) => *i..*i + 1,
        }
    }
}

/// The segments of a stack of `count` layers with `live` ones (as many live as `MAX_GROUPS` or
/// more: every layer on its own). Its groups are numbered 1 and up (0: the whole stack, nothing
/// live); `number_groups` gives them the numbers they keep.
pub(super) fn segments(count: usize, live: &[usize]) -> Vec<Segment> {
    let mut live: Vec<usize> = live.iter().copied().filter(|&i| i < count).collect();
    live.sort_unstable();
    live.dedup();
    if live.is_empty() {
        return vec![Segment::Group { k: 0, layers: 0..count }];
    }
    if live.len() >= MAX_GROUPS {
        return (0..count).map(Segment::Layer).collect();
    }
    let mut out = Vec::new();
    let mut start = 0;
    for &i in &live {
        if start < i {
            out.push(Segment::Group { k: out.iter().filter(|s| matches!(s, Segment::Group { .. })).count() + 1, layers: start..i });
        }
        out.push(Segment::Layer(i));
        start = i + 1;
    }
    if start < count {
        out.push(Segment::Group { k: out.iter().filter(|s| matches!(s, Segment::Group { .. })).count() + 1, layers: start..count });
    }
    out
}

/// Layer pictures merged on the GPU per pass, at most (a position costs its layer count): about
/// a millisecond of GPU time on an RX 9070 XT (64 whole tiles of 16 layers measured 2.4 ms).
/// More waits for the next pass, shown meanwhile from another level.
pub(super) const MERGE_LAYERS_PER_PASS: usize = 512;

/// Layer sources uploaded per pass for the merge, at most: the bytes of `GPU_SYNC_COLD_TILES`
/// full-resolution pictures (a source is a tile, a picture a tile and its border: 2.25 times
/// that). Fewer, and a layer changed as a whole (an effect applied) was merged on the CPU
/// meanwhile, its sources waiting for their uploads.
pub(super) const INPUT_UPLOADS_PER_PASS: usize = GPU_SYNC_COLD_TILES * (doc::BUF * doc::BUF) as usize / (doc::TILE * doc::TILE) as usize;

/// Group `k`'s metadata at a tile position (it merges `layers`): None where none of its visible
/// layers shows anything.
pub(super) fn group_meta(stack: &LayerStack, k: usize, layers: std::ops::Range<usize>, tx: i32, ty: i32) -> Option<TileRenderMetadata> {
    let mut found: Option<TileRenderMetadata> = None;
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for i in layers.start..layers.end.min(stack.layer_count()) {
        let Some(meta) = stack.tile_render_metadata(i, tx, ty) else { continue };
        for v in [meta.layer_id, meta.revision, stack.layer_opacity(i).to_bits()] {
            h = (h ^ v).wrapping_mul(0x0000_0100_0000_01B3);
            h ^= h >> 29;
        }
        found.get_or_insert(meta);
    }
    let meta = found?;
    // (Never 0, never `NO_REVISION`: both mean something else.)
    let revision = h.clamp(1, NO_REVISION - 1);
    Some(TileRenderMetadata { layer_id: group_layer_id(k), revision, ..meta })
}

/// The full-resolution picture the CPU makes of a tile position: a layer's, or of the merged
/// `layers` (`merged`), the canvas edge repeated outward (verification).
pub(super) fn cpu_picture_of(stack: &LayerStack, layer_index: usize, merged: Option<std::ops::Range<usize>>, tx: i32, ty: i32) -> Option<Vec<u32>> {
    let (mut pixels, grid, canvas) = if let Some(range) = merged {
        let layers: Vec<(f64, doc::TileRenderData)> = (range.start..range.end.min(stack.layer_count()))
            .filter_map(|i| Some((stack.layer_opacity(i), stack.tile_render_data(i, tx, ty)?)))
            .collect();
        let (grid, canvas) = (layers.first()?.1.tile_grid, layers.first()?.1.canvas_size);
        let windows: Vec<(f64, doc::TileWindow)> = layers.into_iter().map(|(o, data)| (o, data.pixels)).collect();
        (merged_picture(&windows), grid, canvas)
    } else {
        let data = stack.tile_render_data(layer_index, tx, ty)?;
        (data.pixels.to_vec(), data.tile_grid, data.canvas_size)
    };
    if tx == 0 || ty == 0 || tx == grid.0 - 1 || ty == grid.1 - 1 {
        clamp_outside(&mut pixels, tx, ty, grid.0, grid.1, canvas.0, canvas.1);
    }
    Some(pixels)
}

/// Layers' tile windows (bottom to top, with their opacities) merged into one BUF x BUF picture
/// with the stack's byte maths (`doc::layer_over`): the CPU's projection picture.
pub(super) fn merged_picture(layers: &[(f64, doc::TileWindow)]) -> Vec<u32> {
    let n = (doc::BUF * doc::BUF) as usize;
    let mut out = vec![[0u32; 4]; n];
    let mut picture = vec![0u32; n];
    for (opacity, window) in layers {
        let opacity = if opacity.is_finite() { opacity.clamp(0.0, 1.0) } else { 1.0 };
        if opacity <= 0.0 {
            continue;
        }
        window.write_into(&mut picture);
        for (o, &p) in out.iter_mut().zip(&picture) {
            doc::layer_over(o, p, opacity);
        }
    }
    out.into_iter().map(|c| u32::from_ne_bytes(c.map(|c| c as u8))).collect()
}

impl TileTextureCache {
    /// The layers that change as a whole every frame (under a floating transform, an effect's
    /// preview): shown on their own between the merged groups (see the module notes).
    pub fn set_live_layers(&mut self, live: &[usize]) {
        self.live_layers.clear();
        self.live_layers.extend_from_slice(live);
    }

    /// Whether the last pass prepared the projection (draw `shown_layers`): always on the GPU
    /// canvas; the GSK path draws the layers apart.
    pub fn projection_shown(&self) -> bool {
        self.projection_on
    }

    /// What the last pass prepared to show, bottom to top, if the projection: each as the layer
    /// index to draw (a group's or a live layer's) and the layers it shows.
    pub fn shown_layers(&self) -> Option<Vec<(usize, std::ops::Range<usize>)>> {
        self.projection_on.then(|| self.shown.iter().map(|s| (s.index(), s.layers())).collect())
    }

    /// The layers group `k` merges, if it is built or shown.
    pub(super) fn group_layers(&self, k: usize) -> Option<std::ops::Range<usize>> {
        self.segments.iter().chain(&self.shown).find_map(|s| match s {
            Segment::Group { k: g, layers } if *g == k => Some(layers.clone()),
            _ => None,
        })
    }

    /// Whether a layer index is a segment still shown while the next ones are built: its last
    /// pictures are drawn as they are (`held_texture`).
    pub(super) fn is_held(&self, layer_index: usize) -> bool {
        self.shown != self.segments && self.shown.iter().any(|s| s.index() == layer_index) && !self.segments.iter().any(|s| s.index() == layer_index)
    }

    /// A held segment's last picture at a position (see `is_held`): at the shown level if it has
    /// one, else from another level.
    pub(super) fn held_texture(&mut self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileTex> {
        let layer_id = match group_of_index(layer_index) {
            Some(k) => group_layer_id(k),
            None => stack.layer_id(layer_index)?,
        };
        let (tw, th) = stack.tile_grid();
        if tx < 0 || ty < 0 || tx >= tw || ty >= th {
            return None;
        }
        let key = TileKey {
            document_id: stack.document_id(),
            layer_id,
            tile_index: (ty * tw + tx) as usize,
            mip_factor: self.mip_factor.max(1),
            smooth: self.smooth,
            gpu_mips: self.gpu_mips,
        };
        let others = [STANDIN_FACTOR, 1, 2, 4, 8, 16].map(|f| TileKey { mip_factor: f, gpu_mips: self.gpu_flag(self.smooth, f), ..key });
        let tick = self.tick;
        for key in std::iter::once(key).chain(others) {
            if let Some(entry) = self.textures.get_mut(&key) {
                entry.used = tick;
                return Some(entry.texture.clone());
            }
        }
        None
    }

    /// Give `next`'s groups their numbers: a group of the same layers keeps its number (and its
    /// pictures); a new one takes a number no shown group has (their pictures stay meanwhile).
    fn number_groups(&self, next: &mut [Segment]) {
        let mut taken: Vec<usize> = Vec::new();
        let old: Vec<(usize, std::ops::Range<usize>)> = self
            .shown
            .iter()
            .chain(&self.segments)
            .filter_map(|s| match s {
                Segment::Group { k, layers } => Some((*k, layers.clone())),
                Segment::Layer(_) => None,
            })
            .collect();
        let shown_ks: Vec<usize> = self
            .shown
            .iter()
            .filter_map(|s| match s {
                Segment::Group { k, .. } => Some(*k),
                Segment::Layer(_) => None,
            })
            .collect();
        let mut fresh = Vec::new();
        for (at, segment) in next.iter_mut().enumerate() {
            if let Segment::Group { k, layers } = segment {
                if *k == 0 {
                    continue; // (the whole stack)
                }
                match old.iter().find(|(g, range)| range == layers && *g != 0 && !taken.contains(g)) {
                    Some((g, _)) => {
                        *k = *g;
                        taken.push(*g);
                    }
                    None => fresh.push(at),
                }
            }
        }
        for at in fresh {
            let k = (1..GROUP_IDS).find(|g| !taken.contains(g) && !shown_ks.contains(g)).unwrap_or(1);
            taken.push(k);
            if let Segment::Group { k: g, .. } = &mut next[at] {
                *g = k;
            }
        }
    }

    /// A layer's metadata, or a group's (see `PROJECTION`).
    pub(super) fn render_meta(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileRenderMetadata> {
        match group_of_index(layer_index) {
            Some(k) => group_meta(stack, k, self.group_layers(k)?, tx, ty),
            None => self.layer_meta(stack, layer_index, tx, ty),
        }
    }

    /// `cpu_picture_of` for a layer or a group.
    #[cfg(test)]
    pub(super) fn cpu_picture(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<Vec<u32>> {
        let merged = match group_of_index(layer_index) {
            Some(k) => Some(self.group_layers(k)?),
            None => None,
        };
        cpu_picture_of(stack, layer_index, merged, tx, ty)
    }

    /// Whether a tile position of a layer (or of a group) has a picture: false means nothing is
    /// there, not a hole.
    pub fn has_picture(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> bool {
        self.render_meta(stack, layer_index, tx, ty).is_some()
    }

    /// Decide for this pass whether the projection is shown (the GPU canvas is on), and its
    /// segments (see `set_live_layers`).
    pub(super) fn update_projection(&mut self, layer_count: usize) {
        let on = self.gpu.is_some();
        let mut segments = if on { segments(layer_count, &self.live_layers) } else { Vec::new() };
        self.number_groups(&mut segments);
        let indices = |list: &[Segment]| list.iter().map(Segment::index).collect::<Vec<_>>();
        if on == self.projection_on && indices(&segments) == indices(&self.segments) {
            // (The same pictures: the layers a group merges changed, which its revisions follow.)
            let same_shown = indices(&self.shown) == indices(&self.segments);
            self.segments = segments;
            if same_shown {
                self.shown = self.segments.clone();
            }
            return;
        }
        {
            // Switching from what is shown: held until the new segments are built in view,
            // unless nothing was shown or it does not matter (the projection off).
            let hold = on && self.projection_on && !self.shown.is_empty();
            self.projection_on = on;
            self.segments = segments;
            if !hold {
                self.shown = self.segments.clone();
            }
            self.switch_from = self.tick;
            self.signature = None;
            self.view_signature = None;
            self.required_keys.clear();
            self.stale_ok.clear();
            self.standin_scan = None;
        }
    }

    /// The layers a group of `layers` is merged from at a position: (layer index, opacity,
    /// layer id), those with anything to show there (by the document, or a GPU stroke painting
    /// it).
    fn projection_inputs(&self, stack: &LayerStack, layers: std::ops::Range<usize>, tx: i32, ty: i32) -> Vec<(usize, f64, u64)> {
        let (tw, _) = stack.tile_grid();
        let tile_index = (ty * tw + tx) as usize;
        let mut inputs = Vec::new();
        for i in layers.start..layers.end.min(stack.layer_count()) {
            let opacity = stack.layer_opacity(i);
            if stack.layer_hidden(i) || opacity <= 0.0 {
                continue;
            }
            let Some(layer_id) = stack.layer_id(i) else { continue };
            if stack.tile_render_metadata(i, tx, ty).is_none() && !self.ahead.tiles.contains(&(layer_id, tile_index)) {
                continue;
            }
            inputs.push((i, opacity, layer_id));
        }
        inputs
    }

    /// The sources around (tx, ty) of each layer in `layers` (index, opacity), in the grid: what
    /// a merge of them there reads.
    fn sources_around(stack: &LayerStack, layers: &[usize], tx: i32, ty: i32) -> Vec<(usize, i32, i32)> {
        let (tw, th) = stack.tile_grid();
        let mut at = Vec::with_capacity(layers.len() * 9);
        for &i in layers {
            for ny in (ty - 1).max(0)..=(ty + 1).min(th - 1) {
                for nx in (tx - 1).max(0)..=(tx + 1).min(tw - 1) {
                    at.push((i, nx, ny));
                }
            }
        }
        at
    }

    /// Merge jobs' layers at (tx, ty): each layer's 3 x 3 sources (current ones), held.
    fn merge_layers_at(&mut self, stack: &LayerStack, inputs: &[(usize, f64, u64)], tx: i32, ty: i32) -> Vec<(f64, [SourceRef; 9])> {
        let (tw, th) = stack.tile_grid();
        inputs
            .iter()
            .map(|&(_, opacity, layer_id)| {
                let sources = std::array::from_fn(|k| {
                    let (nx, ny) = (tx + k as i32 % 3 - 1, ty + k as i32 / 3 - 1);
                    if nx < 0 || ny < 0 || nx >= tw || ny >= th {
                        return SourceRef::Blank;
                    }
                    self.source_for_merge(layer_id, (ny * tw + nx) as usize)
                });
                (opacity, sources)
            })
            .collect()
    }

    /// Merge group `k` at `positions` at full resolution on the GPU, bringing the layers'
    /// sources there up to date first. Stops once `budget` (layer pictures merged) or `uploads`
    /// (sources uploaded) runs out, after at least one position. Returns the positions merged;
    /// their full-resolution picture is then current. `painted`: a GPU stroke's positions with
    /// what it painted there; only that part is merged where the picture was current before.
    pub(super) fn merge_projection(
        &mut self,
        stack: &mut LayerStack,
        k: usize,
        positions: &[(i32, i32)],
        budget: &mut usize,
        uploads: &mut usize,
        painted: Option<&HashMap<usize, IRect>>,
    ) -> Vec<(i32, i32)> {
        let Some(group) = self.group_layers(k) else { return Vec::new() };
        let group_id = group_layer_id(k);
        let document_id = stack.document_id();
        let (tw, _) = stack.tile_grid();
        let full = IRect { x0: 0, y0: 0, x1: doc::BUF, y1: doc::BUF };
        type Layers = Vec<(f64, [SourceRef; 9])>;
        let mut ready: Vec<((i32, i32), Option<Rc<inku_compositor::GpuSlot>>, IRect, Layers)> = Vec::new();
        for &(tx, ty) in positions {
            let inputs = self.projection_inputs(stack, group.clone(), tx, ty);
            let around = Self::sources_around(stack, &inputs.iter().map(|i| i.0).collect::<Vec<_>>(), tx, ty);
            let missing: Vec<(usize, i32, i32)> = around.into_iter().filter(|&(i, nx, ny)| !self.source_current(stack, i, nx, ny)).collect();
            let cost = inputs.len().max(1);
            if !ready.is_empty() && (cost > *budget || missing.len() > *uploads) {
                break;
            }
            *budget = budget.saturating_sub(cost);
            if !self.update_sources(stack, &missing, uploads) {
                continue;
            }
            let layers = self.merge_layers_at(stack, &inputs, tx, ty);
            let tile_index = (ty * tw + tx) as usize;
            let key0 = TileKey { document_id, layer_id: group_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let (target, was_current) = match self.textures.get(&key0) {
                Some(CachedTexture { texture: TileTex::Gpu(slot), revision, .. }) => (
                    Some(slot.clone()),
                    self.ahead.projection_merged.contains(&(group_id, tile_index))
                        || group_meta(stack, k, group.clone(), tx, ty).is_some_and(|m| m.revision == *revision),
                ),
                _ => (None, false),
            };
            let region = match painted.and_then(|p| p.get(&tile_index)) {
                Some(&r) if was_current && r.x1 > r.x0 && r.y1 > r.y0 => r,
                _ => full,
            };
            ready.push(((tx, ty), target, region, layers));
        }
        let Some(gpu) = self.gpu.as_mut() else { return Vec::new() };
        let mut done: Vec<((i32, i32), Rc<inku_compositor::GpuSlot>, IRect, Layers)> = Vec::new();
        for (at, target, region, layers) in ready {
            let (target, region) = match target {
                Some(target) => (target, region),
                None => match gpu.alloc(0) {
                    Some(target) => (target, full),
                    None => break,
                },
            };
            done.push((at, target, region, layers));
        }
        let merges: Vec<inku_compositor::MergeJob<'_>> = done
            .iter()
            .map(|((tx, ty), target, region, layers)| inku_compositor::MergeJob {
                target,
                tile: (*tx, *ty),
                region: *region,
                layers: layers
                    .iter()
                    .map(|(opacity, sources)| inku_compositor::MergeLayer { opacity: *opacity, sources: std::array::from_fn(|k| sources[k].merge()) })
                    .collect(),
            })
            .collect();
        if merges.is_empty() || !gpu.merge_layers(&merges, (stack.width(), stack.height())) {
            return Vec::new();
        }
        drop(merges);
        let mut merged = Vec::with_capacity(done.len());
        for ((tx, ty), slot, _, _) in done {
            let tile_index = (ty * tw + tx) as usize;
            // (Only what the running stroke paints: anything else was merged from the document.)
            if painted.is_some() && self.ahead.positions.contains(&(group_id, tile_index)) {
                self.ahead.projection_merged.insert((group_id, tile_index));
            }
            let key0 = TileKey { document_id, layer_id: group_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let revision = group_meta(stack, k, group.clone(), tx, ty).map_or(NO_REVISION, |meta| meta.revision);
            self.prepared.remove(&key0);
            self.textures.insert(key0, CachedTexture { revision, serial: 0, used: self.tick, texture: TileTex::Gpu(slot) });
            merged.push((tx, ty));
        }
        merged
    }

    /// A live layer's full-resolution pictures at `positions` merged from its sources (alone,
    /// as it is shown: its opacity is applied when drawn). `painted`: a GPU stroke painted
    /// them, so they are ahead of the document like the sources (brought up to date first);
    /// otherwise only positions whose sources are all current are merged (nothing uploaded:
    /// a layer that goes live is shown at once), and they take the document's revision.
    /// Returns the positions merged.
    fn merge_live(&mut self, stack: &LayerStack, layer_index: usize, positions: &[usize], painted: bool) -> Vec<usize> {
        let Some(layer_id) = stack.layer_id(layer_index) else { return Vec::new() };
        let document_id = stack.document_id();
        let (tw, _) = stack.tile_grid();
        let full = IRect { x0: 0, y0: 0, x1: doc::BUF, y1: doc::BUF };
        let mut jobs: Vec<((i32, i32), Rc<inku_compositor::GpuSlot>, [SourceRef; 9])> = Vec::new();
        for &tile_index in positions {
            let (tx, ty) = (tile_index as i32 % tw, tile_index as i32 / tw);
            let around = Self::sources_around(stack, &[layer_index], tx, ty);
            if painted {
                let mut uploads = usize::MAX;
                if !self.update_sources(stack, &around, &mut uploads) {
                    continue;
                }
            } else if !around.iter().all(|&(i, nx, ny)| self.source_current(stack, i, nx, ny)) {
                continue;
            }
            let key0 = TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let target = match self.textures.get(&key0).map(|entry| &entry.texture) {
                Some(TileTex::Gpu(slot)) => Some(slot.clone()),
                _ => self.gpu.as_mut().and_then(|gpu| gpu.alloc(0)),
            };
            let Some(target) = target else { continue };
            let Some((_, sources)) = self.merge_layers_at(stack, &[(layer_index, 1.0, layer_id)], tx, ty).pop() else { continue };
            jobs.push(((tx, ty), target, sources));
        }
        let merges: Vec<inku_compositor::MergeJob<'_>> = jobs
            .iter()
            .map(|(tile, target, sources)| inku_compositor::MergeJob {
                target,
                tile: *tile,
                region: full,
                layers: vec![inku_compositor::MergeLayer { opacity: 1.0, sources: std::array::from_fn(|k| sources[k].merge()) }],
            })
            .collect();
        let Some(gpu) = self.gpu.as_mut() else { return Vec::new() };
        if merges.is_empty() || !gpu.merge_layers(&merges, (stack.width(), stack.height())) {
            return Vec::new();
        }
        drop(merges);
        let mut merged = Vec::with_capacity(jobs.len());
        for ((tx, ty), slot, _) in jobs {
            let tile_index = (ty * tw + tx) as usize;
            let key0 = TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let meta = self.layer_meta(stack, layer_index, tx, ty).map_or(NO_REVISION, |m| m.revision);
            let (revision, serial) = match (painted, self.textures.get(&key0)) {
                (true, Some(entry)) => (entry.revision, entry.serial),
                (true, None) => (meta, 0),
                // (Built from the document's pixels as they are: the damage so far is in it.)
                (false, _) => (meta, *self.take_serial.get(&(layer_id, tile_index)).unwrap_or(&0)),
            };
            if painted {
                self.ahead.live.insert((layer_id, tile_index));
            }
            self.prepared.remove(&key0);
            self.textures.insert(key0, CachedTexture { revision, serial, used: self.tick, texture: TileTex::Gpu(slot) });
            merged.push(tile_index);
        }
        merged
    }

    /// Build the pictures of shown segments (`wants`: groups, live layers) on the GPU: merged (a
    /// live layer: uploaded) where their full-resolution picture is not current, then reduced to
    /// their level. Returns those not built (over the budgets, no atlas room, or a filter the GPU
    /// does not reduce with).
    pub(super) fn build_projection(&mut self, stack: &mut LayerStack, wants: Vec<Want>, budget: &mut usize, uploads: &mut usize, reduce_cap: usize) -> Vec<Want> {
        if wants.is_empty() {
            return wants;
        }

        let key0_of = |want: &Want| TileKey { mip_factor: 1, gpu_mips: false, ..want.key };
        let current = |this: &Self, want: &Want| {
            let key0 = key0_of(want);
            this.is_ahead(&key0) || this.textures.get(&key0).is_some_and(|entry| entry.revision == want.revision && matches!(entry.texture, TileTex::Gpu(_)))
        };
        // A live layer whose sources are current (it just went live: a transform picked it up)
        // is merged alone from them on the GPU, nothing uploaded, within the pass's budget.
        let mut live: Vec<(usize, usize)> = wants
            .iter()
            .filter(|want| group_of_index(want.layer_index).is_none() && !current(self, want))
            .map(|want| (want.layer_index, want.key.tile_index))
            .collect();
        live.sort_unstable();
        live.dedup();
        for chunk in live.chunk_by(|a, b| a.0 == b.0) {
            let positions: Vec<usize> = chunk.iter().map(|&(_, tile_index)| tile_index).take(*budget).collect();
            if positions.is_empty() {
                break;
            }
            let merged = self.merge_live(stack, chunk[0].0, &positions, false);
            *budget = budget.saturating_sub(merged.len());
        }

        // Otherwise a live layer is built as layer by layer (on the worker, from its pixels: an
        // edit of a whole layer, as every preview of an effect, is not held back by the uploads a
        // pass allows); only its levels reduced from a current resident picture are built here.
        let (wants, mut left): (Vec<Want>, Vec<Want>) =
            wants.into_iter().partition(|want| group_of_index(want.layer_index).is_some() || current(self, want));
        let mut seen = HashSet::default();
        let mut stale: Vec<(usize, (i32, i32))> =
            wants.iter().filter(|want| !current(self, want)).map(|want| (want.layer_index, (want.tx, want.ty))).filter(|at| seen.insert(*at)).collect();
        stale.sort_by_key(|&(index, _)| index);
        for chunk in stale.chunk_by(|a, b| a.0 == b.0) {
            let positions: Vec<(i32, i32)> = chunk.iter().map(|&(_, at)| at).collect();
            if let Some(k) = group_of_index(chunk[0].0) {
                self.merge_projection(stack, k, &positions, budget, uploads, None);
            }
        }
        let mut reduce = Vec::new();
        for want in wants {
            if !current(self, &want) {
                left.push(want);
            } else if want.key.mip_factor > 1 {
                reduce.push(want);
            } else {
                // (The full-resolution projection is the picture itself.)
                self.prepared.remove(&want.key);
            }
        }
        let (reducible, other) = self.split_resident(reduce);
        left.extend(other);
        left.extend(self.reduce_from_resident(reducible, reduce_cap));
        left
    }

    /// A worker job for a segment's tile: a group's layers' windows at the position, or the live
    /// layer's own.
    pub(super) fn make_projection_job(&mut self, stack: &mut LayerStack, want: &Want) -> Option<Job> {
        let Some(k) = group_of_index(want.layer_index) else {
            let take = self.textures.contains_key(&want.key);
            return self.make_job(stack, want, take);
        };
        let range = self.group_layers(k)?;
        let layers: Vec<(f64, doc::TileRenderData)> = (range.start..range.end.min(stack.layer_count()))
            .filter_map(|i| Some((stack.layer_opacity(i), stack.tile_render_data(i, want.tx, want.ty)?)))
            .collect();
        let (grid, canvas) = (layers.first()?.1.tile_grid, layers.first()?.1.canvas_size);
        Some(Job {
            epoch: self.epoch,
            key: want.key,
            revision: want.revision,
            serial: 0,
            damage: IRect::EMPTY,
            edited: false,
            pixels: JobPixels::Stack(layers.into_iter().map(|(o, data)| (o, data.pixels)).collect()),
            tx: want.tx,
            ty: want.ty,
            tw: grid.0,
            th: grid.1,
            cw: canvas.0,
            ch: canvas.1,
        })
    }

    /// A GPU stroke painted resident layer pictures since the last pass: merge again every shown
    /// group with a painted layer at each position it touched, reduce live layers' as layer by
    /// layer, both to the level shown. They are then ahead of the document, like the pictures
    /// they are made from.
    pub(super) fn merge_painted(&mut self, stack: &mut LayerStack, mip_factor: u8, smooth: bool) {
        if self.ahead.painted.is_empty() {
            return;
        }
        let (tw, _) = stack.tile_grid();
        let painted: Vec<(u64, usize)> = self.ahead.painted.drain().collect();
        let index_of = |layer_id: u64| (0..stack.layer_count()).find(|&i| stack.layer_id(i) == Some(layer_id));
        let painted: Vec<(usize, usize)> = painted.into_iter().filter_map(|(layer_id, tile_index)| Some((index_of(layer_id)?, tile_index))).collect();
        // Live layers: as layer by layer (that keeps the regions for the groups).
        let live: Vec<(u64, usize)> = painted
            .iter()
            .filter(|(i, _)| self.segments.contains(&Segment::Layer(*i)))
            .filter_map(|&(i, tile_index)| Some((stack.layer_id(i)?, tile_index)))
            .collect();
        if !live.is_empty() {
            let mut by_layer: Vec<(usize, usize)> =
                painted.iter().filter(|(i, _)| self.segments.contains(&Segment::Layer(*i))).copied().collect();
            by_layer.sort_unstable();
            for chunk in by_layer.chunk_by(|a, b| a.0 == b.0) {
                let positions: Vec<usize> = chunk.iter().map(|&(_, tile_index)| tile_index).collect();
                self.merge_live(stack, chunk[0].0, &positions, true);
            }
            let regions = std::mem::take(&mut self.ahead.painted_region);
            self.ahead.painted.extend(live);
            self.reduce_painted(stack.document_id(), mip_factor, smooth);
            self.ahead.painted_region = regions;
        }
        let groups: Vec<(usize, std::ops::Range<usize>)> = self
            .segments
            .iter()
            .filter_map(|s| match s {
                Segment::Group { k, layers } => Some((*k, layers.clone())),
                Segment::Layer(_) => None,
            })
            .collect();
        let mut painted_regions = std::mem::take(&mut self.ahead.painted_region);
        let mut merged_all: HashSet<usize> = HashSet::default();
        let mut unmerged: HashSet<usize> = HashSet::default();
        let mut wants: Vec<Want> = Vec::new();
        let document_id = stack.document_id();
        let gpu_mips = self.gpu_flag(smooth, mip_factor);
        for (k, layers) in groups {
            let mut positions: Vec<usize> = painted.iter().filter(|(i, _)| layers.contains(i)).map(|&(_, tile_index)| tile_index).collect();
            positions.sort_unstable();
            positions.dedup();
            if positions.is_empty() {
                continue;
            }
            let at: Vec<(i32, i32)> = positions.iter().map(|&i| (i as i32 % tw, i as i32 / tw)).collect();
            // (What follows the pen is never held back by the budgets.)
            let (mut budget, mut uploads) = (usize::MAX, usize::MAX);
            let merged = self.merge_projection(stack, k, &at, &mut budget, &mut uploads, Some(&painted_regions));
            let merged_set: HashSet<usize> = merged.iter().map(|&(tx, ty)| (ty * tw + tx) as usize).collect();
            unmerged.extend(positions.iter().filter(|i| !merged_set.contains(i)));
            merged_all.extend(merged_set);
            for (tx, ty) in merged {
                let tile_index = (ty * tw + tx) as usize;
                // (Its zoomed-out pictures are older than this paint until reduced again.)
                self.ahead.projection_reduced.remove(&(group_layer_id(k), tile_index));
                let key0 = TileKey { document_id, layer_id: group_layer_id(k), tile_index, mip_factor: 1, smooth, gpu_mips: false };
                if let Some(entry) = self.textures.get(&key0) {
                    wants.push(Want { layer_index: PROJECTION - k, tx, ty, key: TileKey { mip_factor, gpu_mips, ..key0 }, revision: entry.revision });
                }
            }
        }
        // What was not merged now still needs it, with whatever is painted there next.
        painted_regions.retain(|tile_index, _| unmerged.contains(tile_index) || !merged_all.contains(tile_index));
        self.ahead.painted_region = painted_regions;
        if mip_factor <= 1 || wants.is_empty() || self.gpu.as_ref().is_none_or(|gpu| !gpu.can_reduce(smooth)) {
            return;
        }
        let reduced: Vec<(u64, usize)> = wants.iter().map(|want| (want.key.layer_id, want.key.tile_index)).collect();
        let left: HashSet<(u64, usize)> = self.reduce_from_resident(wants, usize::MAX).into_iter().map(|want| (want.key.layer_id, want.key.tile_index)).collect();
        for at in reduced {
            if !left.contains(&at) && self.ahead.positions.contains(&at) {
                self.ahead.projection_reduced.insert(at, (mip_factor, smooth));
            }
        }
    }

    /// The GPU stroke ended (see `gpu_stroke_ended`): the projection it kept merging is the
    /// document's now, so its pictures take the document's revision as they are.
    pub(super) fn projection_stroke_ended(&mut self, stack: &LayerStack) {
        let document_id = stack.document_id();
        let (tw, _) = stack.tile_grid();
        for (group_id, tile_index) in self.ahead.positions.drain().collect::<Vec<_>>() {
            // (Paint not merged there, no atlas room: left out of date, so rebuilt.)
            if self.ahead.painted_region.contains_key(&tile_index) {
                continue;
            }
            let (tx, ty) = (tile_index as i32 % tw, tile_index as i32 / tw);
            let k = (u64::MAX - group_id) as usize;
            let Some(meta) = self.group_layers(k).and_then(|layers| group_meta(stack, k, layers, tx, ty)) else { continue };
            let key0 = TileKey { document_id, layer_id: group_id, tile_index, mip_factor: 1, smooth: self.smooth, gpu_mips: false };
            let mut keys = vec![key0];
            if let Some(&(factor, smooth)) = self.ahead.projection_reduced.get(&(group_id, tile_index)) {
                keys.push(TileKey { mip_factor: factor, smooth, gpu_mips: self.gpu_flag(smooth, factor), ..key0 });
            }
            for key in keys {
                if let Some(entry) = self.textures.get_mut(&key) {
                    entry.revision = meta.revision;
                    self.prepared.remove(&key);
                }
            }
        }
        self.ahead.projection_reduced.clear();
        self.ahead.projection_merged.clear();
        self.ahead.painted_region.clear();
    }

    /// `prepare_visible_tiles` while the projection is shown: the same rules, for each shown
    /// segment's picture per position (see the module notes).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare_projection(
        &mut self,
        stack: &mut LayerStack,
        (tx0, ty0, tx1, ty1): (i32, i32, i32, i32),
        mip_factor: u8,
        smooth: bool,
        ring: i32,
        prefetch_mip: u8,
        signature: VisibleSignature,
        view_signature: ViewSignature,
    ) -> bool {
        let view_moved = self.view_signature != Some(view_signature);
        let prune_view_cache = view_moved || self.textures.len() > self.trimmed_len + TRIM_EVERY;
        let gpu_mips = signature.gpu_mips;
        self.mip_factor = mip_factor;
        self.smooth = smooth;
        self.gpu_mips = gpu_mips;
        let document_id = stack.document_id();
        let (grid_w, grid_h) = stack.tile_grid();
        let has_view = tx0 <= tx1 && ty0 <= ty1;
        let (rx0, ry0, rx1, ry1) = if has_view {
            ((tx0 - ring).max(0), (ty0 - ring).max(0), (tx1 + ring).min(grid_w - 1), (ty1 + ring).min(grid_h - 1))
        } else {
            (tx0, ty0, tx1, ty1)
        };
        let ahead_gpu = prefetch_mip != 0 && self.gpu_flag(smooth, prefetch_mip);

        let mut visible = prune_view_cache.then(HashSet::default);
        let mut wanted: HashMap<TileKey, u64> = HashMap::default();
        let mut required_set: HashSet<TileKey> = HashSet::default();
        let mut refresh: Vec<Want> = Vec::new();
        let mut cold: Vec<Want> = Vec::new();
        let mut urgent_wants: Vec<Want> = Vec::new();
        let mut background_wants: Vec<Want> = Vec::new();
        let shown: Vec<usize> = self.segments.iter().map(Segment::index).collect();
        let switching = self.shown != self.segments;
        let mut switch_checks: Vec<(TileKey, u64)> = Vec::new();
        for ty in ry0..=ry1 {
            for tx in rx0..=rx1 {
              for &layer_index in &shown {
                let in_view = (tx0..=tx1).contains(&tx) && (ty0..=ty1).contains(&ty);
                let Some(meta) = self.render_meta(stack, layer_index, tx, ty) else { continue };
                let key = TileKey { document_id, layer_id: meta.layer_id, tile_index: meta.tile_index, mip_factor, smooth, gpu_mips };
                if let Some(keys) = visible.as_mut() {
                    keys.insert(key);
                    // At full resolution, what it is merged from too. (Zoomed out, the
                    // full-resolution pictures of a whole view could be gigabytes: kept only as
                    // the retained budget allows, unless the document is resident anyway.)
                    if mip_factor == 1 {
                        for layer in 0..stack.layer_count() {
                            if let Some(layer_id) = stack.layer_id(layer) {
                                keys.insert(TileKey { layer_id, ..key });
                            }
                        }
                    }
                }
                let want = Want { layer_index, tx, ty, key, revision: meta.revision };
                let ahead = self.is_ahead(&key);
                let texture_revision = self.textures.get(&key).map(|entry| entry.revision);
                let on_screen = self.textures.get(&key).is_some_and(|entry| entry.used >= self.walk_tick);
                // (Painted where the level's picture is older: reduced again from the painted
                // full-resolution picture, which is current.)
                let ready = (ahead && self.ahead_current(&key))
                    || texture_revision == Some(meta.revision)
                    || self.prepared.get(&key).is_some_and(|entry| entry.revision == meta.revision);
                if !ready && in_view && switching {
                    switch_checks.push((key, meta.revision));
                }
                if !ready {
                    if !in_view {
                        // (Painted, out of view: the stroke's end brings it up to date; built
                        // now, from the document behind the GPU, it would be built again then.)
                        if !ahead {
                            wanted.insert(key, meta.revision);
                            background_wants.push(want);
                        }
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
                if in_view && prefetch_mip != 0 && !ahead {
                    let next = TileKey { mip_factor: prefetch_mip, gpu_mips: ahead_gpu, ..key };
                    let have = self.textures.get(&next).is_some_and(|entry| entry.revision == meta.revision)
                        || self.prepared.get(&next).is_some_and(|entry| entry.revision == meta.revision);
                    if let Some(keys) = visible.as_mut() {
                        keys.insert(next);
                    }
                    if !have {
                        wanted.insert(next, meta.revision);
                        background_wants.push(Want { key: next, ..want });
                    }
                }
              }
            }
        }

        if let Some(mut protected) = visible {
            for &(layer_id, tile_index) in &self.ahead.live {
                protected.insert(TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth, gpu_mips: false });
            }
            for &(layer_id, tile_index) in &self.ahead.positions {
                let key0 = TileKey { document_id, layer_id, tile_index, mip_factor: 1, smooth, gpu_mips: false };
                protected.insert(key0);
                protected.insert(TileKey { mip_factor, gpu_mips, ..key0 });
            }
            let resident = self.residency.on;
            // (Held segments' pictures too: they are on screen.)
            let held: Vec<u64> = if switching {
                self.shown
                    .iter()
                    .filter(|s| !self.segments.contains(s))
                    .filter_map(|s| match s {
                        Segment::Group { k, .. } => Some(group_layer_id(*k)),
                        Segment::Layer(i) => stack.layer_id(*i),
                    })
                    .collect()
            } else {
                Vec::new()
            };
            let keep = |key: &TileKey| {
                (resident && key.mip_factor == 1 && key.smooth == smooth && key.document_id == document_id) || held.contains(&key.layer_id)
            };
            trim_lru(&mut self.textures, &protected, GPU_RETAINED_BYTES, |entry| entry.used, keep);
            self.trim_sources(stack);
            trim_lru(&mut self.prepared, &protected, RETAINED_PREPARED_BYTES, |entry| entry.used, |_| false);
        }
        self.view_signature = Some(view_signature);
        if prune_view_cache {
            self.trimmed_len = self.textures.len();
        }

        // Prefetching and stand-ins wait until the content holds still for a pass (as layer by layer).
        let quiet = self.last_stamp == Some(signature.composite_stamp);
        self.last_stamp = Some(signature.composite_stamp);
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
            standin_wants.append(&mut background_wants);
            background_wants = standin_wants;
        }

        // Full residency: the layers' pictures are filled in idle passes (they are what the merge
        // reads), as layer by layer.
        let mut busy = standins_busy;
        if self.residency.on {
            self.residency.still = if quiet { self.residency.still.saturating_add(1) } else { 0 };
            let idle = !view_moved && refresh.is_empty() && cold.is_empty() && urgent_wants.is_empty() && self.required_keys.is_empty();
            if self.residency.still >= RESIDENT_SETTLE_PASSES && idle {
                busy |= !self.fill_residency(stack, smooth, (tx0, ty0, tx1, ty1), RESIDENT_FILL_US);
            } else {
                let stamp = (stack.document_id(), signature.composite_stamp, stack.render_structure_stamp(), smooth);
                busy |= self.residency.complete != Some(stamp);
            }
        }

        // In view, on the GPU: edited first (they follow the pen), then those with nothing to
        // show, then those shown from another level meanwhile.
        let (view_cap, ahead_cap) = if smooth { RESIDENT_REDUCE_SMOOTH } else { RESIDENT_REDUCE_HARD };
        let mut budget = MERGE_LAYERS_PER_PASS;
        let mut uploads = INPUT_UPLOADS_PER_PASS;
        // Live layers: tiles with nothing to show are built here (a few; not while switching to
        // them: what was shown stays until they are built). Edited ones too at full resolution
        // (the worker's picture would be uploaded here all the same, frames later); zoomed out
        // they keep their picture until the worker brings the new one: a preview lands in bands
        // of tiles, each built here cost its frame 7-10 ms (full pictures uploaded and reduced),
        // the worker's arrive reduced. (What follows the pen goes into the resident pictures.)
        let live = |want: &&Want| group_of_index(want.layer_index).is_none();
        let mut sync_jobs = Vec::new();
        if mip_factor == 1 && refresh.iter().filter(live).count() <= REFRESH_SYNC_TILES {
            for want in refresh.iter().filter(live) {
                sync_jobs.extend(self.make_job(stack, want, true));
            }
        }
        for want in cold.iter().filter(live).take(if switching { 0 } else { GPU_SYNC_COLD_TILES }) {
            sync_jobs.extend(self.make_job(stack, want, false));
        }
        if !sync_jobs.is_empty() {
            self.build_sync(sync_jobs);
            let built = |this: &Self, want: &Want| {
                this.textures.get(&want.key).is_some_and(|entry| entry.revision == want.revision)
                    || this.prepared.get(&want.key).is_some_and(|entry| entry.revision == want.revision)
            };
            refresh.retain(|want| !built(self, want));
            cold.retain(|want| !built(self, want));
        }
        let in_view: Vec<Want> = refresh.iter().chain(&cold).chain(&urgent_wants).copied().collect();
        let refreshed: HashSet<TileKey> = refresh.iter().map(|want| want.key).collect();
        let left = self.build_projection(stack, in_view, &mut budget, &mut uploads, view_cap);
        // What waits: shown from another level (or its previous picture) until it is built.
        let mut later_urgent: Vec<Want> = Vec::new();
        for want in left {
            wanted.insert(want.key, want.revision);
            required_set.insert(want.key);
            if refreshed.contains(&want.key) {
                self.stale_ok.insert(want.key);
            }
            later_urgent.push(want);
        }
        // Stand-ins: the whole drawing at its coarsest level, what shows where nothing else is
        // built yet (a big drawing just opened, zoomed out fast). Merged and reduced on the GPU,
        // as any level: the worker merging every layer on the CPU took seconds on a painted 16k
        // drawing, holes meanwhile. A pass's worth at a time; the rest are found again by the
        // next pass's scan. Only where the GPU cannot reduce with this filter, the worker.
        let gpu_standins = self.gpu.as_ref().is_some_and(|gpu| gpu.can_reduce(smooth)) && (!smooth || self.gpu_flag(smooth, STANDIN_FACTOR));
        if gpu_standins {
            let (mut standins, rest): (Vec<Want>, Vec<Want>) = std::mem::take(&mut background_wants)
                .into_iter()
                .partition(|want| want.key.mip_factor == STANDIN_FACTOR && group_of_index(want.layer_index).is_some());
            background_wants = rest;
            if !standins.is_empty() {
                let cap = if smooth { STANDINS_PER_PASS.0 } else { STANDINS_PER_PASS.1 };
                standins.truncate(cap);
                let left = self.build_projection(stack, standins, &mut budget, &mut uploads, cap);
                for want in &left {
                    wanted.remove(&want.key);
                }
                busy = true;
            }
        }
        // Ahead of the view: on the GPU too when the document is all resident (the merge only
        // reads), else the worker builds it from the document.
        if self.residency.on && !background_wants.is_empty() {
            background_wants = self.build_projection(stack, std::mem::take(&mut background_wants), &mut budget, &mut uploads, ahead_cap);
            // (Left for the next passes rather than the worker: the GPU reaches them soon. Live
            // layers' and stand-ins go to the worker.)
            let (worker, gpu): (Vec<Want>, Vec<Want>) = std::mem::take(&mut background_wants)
                .into_iter()
                .partition(|want| want.key.mip_factor == STANDIN_FACTOR || group_of_index(want.layer_index).is_none());
            busy |= !gpu.is_empty();
            background_wants = worker;
        }
        // What is in view waits for the GPU (the next pass: it uploads what the merge needs),
        // unless the GPU cannot reduce it with this filter; only that goes to the worker. (Not
        // resident, it went to the worker too: marked in flight there, the passes left it alone,
        // and a zoomed-out view of a big drawing showed its coarse stand-ins for a second or two
        // while the CPU merged it.)
        let gpu_waits = self.gpu.is_some();
        let to_worker_urgent: Vec<Want> = if gpu_waits {
            let (smooth_ok, hard_ok) = self.gpu.as_ref().map_or((false, false), |gpu| (gpu.can_reduce(true), gpu.can_reduce(false)));
            let (wait, worker): (Vec<Want>, Vec<Want>) = later_urgent.into_iter().partition(|want| {
                group_of_index(want.layer_index).is_some()
                    && (want.key.mip_factor == 1 || if want.key.smooth { want.key.gpu_mips && smooth_ok } else { hard_ok })
            });
            busy |= !wait.is_empty();
            worker
        } else {
            later_urgent
        };
        self.required_keys = required_set;
        if !to_worker_urgent.is_empty() || !background_wants.is_empty() {
            if let Some(shared) = self.worker.shared() {
                let urgent_jobs: Vec<Job> = to_worker_urgent
                    .iter()
                    .filter(|want| self.inflight.get(&want.key) != Some(&want.revision))
                    .copied()
                    .collect::<Vec<Want>>()
                    .iter()
                    .filter_map(|want| self.make_projection_job(stack, want))
                    .collect();
                let background_jobs: Vec<Job> = background_wants
                    .iter()
                    .filter(|want| self.inflight.get(&want.key) != Some(&want.revision))
                    .take(MAX_QUEUED_JOBS)
                    .copied()
                    .collect::<Vec<Want>>()
                    .iter()
                    .filter_map(|want| self.make_projection_job(stack, want))
                    .collect();
                self.submit(&shared, urgent_jobs, background_jobs, &wanted);
            } else {
                // No worker: what is in view is built here, on the CPU.
                let jobs: Vec<Job> = to_worker_urgent.iter().filter_map(|want| self.make_projection_job(stack, want)).collect();
                self.build_sync(jobs);
            }
        }
        // (Built this pass after all: not waited for. Waiting on the worker: only what it still
        // has to bring.)
        let (textures, inflight) = (&self.textures, &self.inflight);
        self.required_keys.retain(|key| {
            let built = textures.get(key).is_some_and(|entry| wanted.get(key) == Some(&entry.revision));
            !built && (gpu_waits || inflight.contains_key(key))
        });
        // Switching: once every picture in view of the new segments is built (current, or built
        // since the switch began), they are shown. Those since outdated are pictures that were
        // on screen now: shown until their refresh arrives, as any other.
        if switching {
            let since = self.switch_from;
            let showable = |this: &Self, key: &TileKey, revision: u64| {
                this.is_ahead(key)
                    || this.textures.get(key).is_some_and(|entry| entry.revision == revision || entry.used >= since)
                    || this.prepared.get(key).is_some_and(|entry| entry.revision == revision)
                    || this.has_fallback(key, revision)
            };
            if switch_checks.iter().all(|(key, revision)| showable(self, key, *revision)) {
                let tick = self.tick;
                for (key, revision) in &switch_checks {
                    if let Some(entry) = self.textures.get_mut(key) {
                        entry.used = tick;
                        if entry.revision != *revision {
                            self.stale_ok.insert(*key);
                        }
                    }
                }
                self.shown = self.segments.clone();
            } else {
                busy = true;
            }
        }
        self.standin_busy = standins_busy;
        self.residency_busy = busy;
        self.signature = if deferred || busy { None } else { Some(signature) };
        self.tile_mode = true;
        true
    }
}

