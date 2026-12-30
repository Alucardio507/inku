//! Making pictures, GPU to GPU: the layers' sources around a tile position merged at full
//! resolution (`merge`; a live layer is a merge of one), and that reduced to the level shown
//! (`reduce`). The merge is byte for byte the CPU's (`doc::layer_over`; the compositor's tests
//! compare them).

use super::*;
use inku_compositor::{MergeJob, MergeLayer};

/// Layer pictures merged per pass, at most (a position costs its layer count): about a
/// millisecond of GPU time on an RX 9070 XT (64 whole tiles of 16 layers measured 2.4 ms). More
/// waits for the next pass, shown meanwhile from another level.
pub(super) const MERGE_LAYERS_PER_PASS: usize = 512;

/// Layer sources uploaded per pass, at most (256 KiB each).
pub(super) const UPLOADS_PER_PASS: usize = 216;

/// What a pass may still spend.
pub(super) struct Budget {
    pub(super) layers: usize,
    pub(super) uploads: usize,
}

impl Budget {
    /// For what follows the pen: never held back.
    pub(super) const ALL: Budget = Budget { layers: usize::MAX, uploads: usize::MAX };
    pub(super) const PASS: Budget = Budget { layers: MERGE_LAYERS_PER_PASS, uploads: UPLOADS_PER_PASS };
}

const WHOLE: IRect = IRect { x0: 0, y0: 0, x1: doc::BUF, y1: doc::BUF };

/// A position to merge: its picture's key, slot and the part of it to merge, and each layer's
/// opacity and 3 x 3 sources.
struct Merge {
    at: (i32, i32),
    key: TileKey,
    slot: Rc<GpuSlot>,
    region: IRect,
    layers: Vec<(f64, [SourceRef; 9])>,
}

impl TileTextureCache {
    /// Merge `layer_index` (a group or a live layer) at `positions` at full resolution, bringing
    /// the sources there up to date first. Stops once the budget runs out, after at least one
    /// position. Returns the positions merged. `painted`: what a GPU stroke painted at each of
    /// them; only that part is merged where the picture was current before, and the pictures are
    /// then ahead of the document.
    pub(super) fn merge(
        &mut self,
        stack: &LayerStack,
        layer_index: usize,
        positions: &[(i32, i32)],
        budget: &mut Budget,
        painted: Option<&HashMap<usize, IRect>>,
    ) -> Vec<(i32, i32)> {
        let _part = inku_diag::part("tiles: merge");
        let (tw, th) = stack.tile_grid();
        let merged = self.merged_layers(stack, layer_index);
        let mut jobs: Vec<Merge> = Vec::new();
        for &(tx, ty) in positions {
            let Some(key) = self.shown_key(stack, layer_index, tx, ty).map(|key| key.at(1)) else { continue };
            // The layers with anything to show here (by the document, a preview, or a GPU stroke).
            let inputs: Vec<(usize, f64, u64)> = merged
                .iter()
                .filter_map(|&(i, opacity)| {
                    let id = stack.layer_id(i)?;
                    let shows = self.layer_meta(stack, i, tx, ty).is_some() || (!stack.layer_hidden(i) && self.ahead.tiles.contains(&(id, key.tile_index)));
                    (opacity > 0.0 && shows).then_some((i, opacity, id))
                })
                .collect();
            let around = |k: usize| {
                let (x, y) = (tx + k as i32 % 3 - 1, ty + k as i32 / 3 - 1);
                (x >= 0 && y >= 0 && x < tw && y < th).then_some((x, y))
            };
            let missing: Vec<(usize, i32, i32)> = inputs
                .iter()
                .flat_map(|&(i, ..)| (0..9).filter_map(around).map(move |(x, y)| (i, x, y)))
                .filter(|&(i, x, y)| !self.source_current(stack, i, x, y))
                .collect();
            let cost = inputs.len().max(1);
            if !jobs.is_empty() && (cost > budget.layers || missing.len() > budget.uploads) {
                break;
            }
            budget.layers = budget.layers.saturating_sub(cost);
            if !self.update_sources(stack, &missing, &mut budget.uploads) {
                continue;
            }
            let layers = inputs
                .iter()
                .map(|&(_, opacity, id)| {
                    (opacity, std::array::from_fn(|k| around(k).map_or(SourceRef::Blank, |(x, y)| self.source_for_merge(id, (y * tw + x) as usize))))
                })
                .collect();
            let revision = self.render_meta(stack, layer_index, tx, ty).map(|meta| meta.revision);
            let old = self.textures.get(&key).map(|entry| (entry.slot.clone(), self.is_ahead(&key) || Some(entry.revision) == revision));
            let region = match (painted.and_then(|p| p.get(&key.tile_index)), &old) {
                (Some(&region), Some((_, true))) => region,
                _ => WHOLE,
            };
            let Some(slot) = old.map(|(slot, _)| slot).or_else(|| self.gpu.as_mut()?.alloc(0)) else { break };
            jobs.push(Merge { at: (tx, ty), key, slot, region, layers });
        }
        let merges: Vec<MergeJob<'_>> = jobs
            .iter()
            .map(|job| MergeJob {
                target: &job.slot,
                tile: job.at,
                region: job.region,
                layers: job
                    .layers
                    .iter()
                    .map(|(opacity, sources)| MergeLayer { opacity: *opacity, sources: std::array::from_fn(|k| sources[k].merge()) })
                    .collect(),
            })
            .collect();
        let canvas = (stack.width(), stack.height());
        if merges.is_empty() || !self.gpu.as_mut().is_some_and(|gpu| gpu.merge_layers(&merges, canvas)) {
            return Vec::new();
        }
        drop(merges);
        jobs.into_iter()
            .map(|Merge { at, key, slot, .. }| {
                if painted.is_some() {
                    self.ahead.positions.insert((key.layer_id, key.tile_index));
                }
                let revision = self.render_meta(stack, layer_index, at.0, at.1).map_or(NO_REVISION, |meta| meta.revision);
                self.textures.insert(key, CachedTexture { revision, used: self.tick, slot });
                at
            })
            .collect()
    }

    /// Build the pictures `wants`: merged where their full-resolution one is not current, then
    /// at most `reduce_cap` reduced to their level. Returns those not built (over the budget, or
    /// no atlas room).
    pub(super) fn build(&mut self, stack: &LayerStack, wants: Vec<Want>, budget: &mut Budget, reduce_cap: usize) -> Vec<Want> {
        let current = |this: &Self, want: &Want| {
            let key = want.key.at(1);
            this.is_ahead(&key) || this.textures.get(&key).is_some_and(|entry| entry.revision == want.revision)
        };
        let mut seen = HashSet::default();
        let mut stale: Vec<(usize, (i32, i32))> =
            wants.iter().filter(|want| !current(self, want)).map(|want| (want.layer_index, (want.tx, want.ty))).filter(|at| seen.insert(*at)).collect();
        stale.sort_by_key(|&(index, _)| index); // (stable: the most urgent positions first)
        for chunk in stale.chunk_by(|a, b| a.0 == b.0) {
            let positions: Vec<(i32, i32)> = chunk.iter().map(|&(_, at)| at).collect();
            self.merge(stack, chunk[0].0, &positions, budget, None);
        }
        let (built, mut left): (Vec<Want>, Vec<Want>) = wants.into_iter().partition(|want| current(self, want));
        // (The full-resolution merge is the picture itself.)
        left.extend(self.reduce(built.into_iter().filter(|want| want.key.mip_factor > 1).collect(), reduce_cap));
        left
    }

    /// Reduce up to `cap` of `wants` from their full-resolution pictures (all there). Returns the
    /// others (or those that found no atlas room).
    pub(super) fn reduce(&mut self, mut wants: Vec<Want>, cap: usize) -> Vec<Want> {
        let _part = inku_diag::part("tiles: reduce");
        let mut left = wants.split_off(wants.len().min(cap));
        wants.sort_by_key(|want| want.key.mip_factor);
        for group in wants.chunk_by(|a, b| a.key.mip_factor == b.key.mip_factor) {
            let Some(gpu) = self.gpu.as_mut() else { return left };
            let (factor, smooth) = (group[0].key.mip_factor, group[0].key.smooth);
            let slots: Option<Vec<(Rc<GpuSlot>, Rc<GpuSlot>)>> = group
                .iter()
                .map(|want| {
                    let source = self.textures.get(&want.key.at(1))?.slot.clone();
                    let target = self.textures.get(&want.key).map(|entry| entry.slot.clone());
                    Some((source, target.or_else(|| gpu.alloc(factor.trailing_zeros() as u8))?))
                })
                .collect();
            let (sources, targets): (Vec<_>, Vec<_>) = slots.unwrap_or_default().into_iter().unzip();
            if !gpu.reduce_resident(&targets, &sources, factor as u32, smooth) {
                left.extend_from_slice(group);
                continue;
            }
            for (want, slot) in group.iter().zip(targets) {
                self.textures.insert(want.key, CachedTexture { revision: want.revision, used: self.tick, slot });
                // (Reduced from a painted picture: current until it is painted again.)
                if self.is_ahead(&want.key) {
                    self.ahead.reduced.insert((want.key.layer_id, want.key.tile_index), (factor, smooth));
                }
            }
        }
        left
    }
}
