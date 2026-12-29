//! What is merged with what. Usually the whole stack is one group (`PROJECTION`). While a layer
//! changes as a whole every frame (a floating transform, an effect preview), merging the stack
//! again each frame would cost the layer count: the stack is then shown in segments, each such
//! *live* layer on its own and the layers between them merged into groups, which do not change
//! meanwhile. Zoomed out, a live layer is reduced alone (its coverage turns to translucency) until
//! it is released and the whole projection is shown again.
//!
//! A segment is one more layer to the cache: a group has a layer index and a layer id no layer has.
//! Its revision at a position (`group_meta`) changes with any of its visible layers' picture
//! there, a layer shown, hidden, moved or given another opacity.

use super::*;
use std::ops::Range;

/// Merged groups at most (one more than the live layers): with more live layers, every layer is
/// shown on its own.
const MAX_GROUPS: usize = 64;

/// Group numbers: those shown and those being built never share one.
const GROUP_IDS: usize = 2 * MAX_GROUPS;

/// The whole stack merged, as a layer index (group 0; group `k` is `PROJECTION - k`).
pub const PROJECTION: usize = usize::MAX;

/// Group `k`'s layer id in the cache's keys.
fn group_layer_id(k: usize) -> u64 {
    u64::MAX - k as u64
}

/// The group a layer index stands for, if it is one (see `PROJECTION`).
pub(super) fn group_of_index(index: usize) -> Option<usize> {
    (index > PROJECTION - GROUP_IDS).then(|| PROJECTION - index)
}

/// The layer index of the layer or group a key's layer id is (see `group_layer_id`).
pub(super) fn index_of_id(stack: &LayerStack, layer_id: u64) -> Option<usize> {
    let k = (u64::MAX - layer_id) as usize;
    if k < GROUP_IDS { Some(PROJECTION - k) } else { (0..stack.layer_count()).find(|&i| stack.layer_id(i) == Some(layer_id)) }
}

/// A part of the stack as it is shown, bottom to top.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Segment {
    /// Layers merged (indices `layers`), as group `k`.
    Group { k: usize, layers: Range<usize> },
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
    pub(super) fn layers(&self) -> Range<usize> {
        match self {
            Segment::Group { layers, .. } => layers.clone(),
            Segment::Layer(i) => *i..*i + 1,
        }
    }
}

/// The segments of a stack of `count` layers with `live` ones. Its groups are numbered 1 and up (0:
/// the whole stack, nothing live); `number_groups` gives them the numbers they keep.
fn segments(count: usize, live: &[usize]) -> Vec<Segment> {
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
    for (n, i) in live.into_iter().map(Some).chain([None]).enumerate() {
        let end = i.unwrap_or(count);
        if start < end {
            out.push(Segment::Group { k: n + 1, layers: start..end });
        }
        out.extend(i.map(Segment::Layer));
        start = end + 1;
    }
    out
}

/// Group `k`'s metadata at a tile position (it merges `layers`): None where none of its visible
/// layers shows anything.
fn group_meta(stack: &LayerStack, k: usize, layers: Range<usize>, tx: i32, ty: i32) -> Option<TileRenderMetadata> {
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
    // (Never 0, never `NO_REVISION`: both mean something else.)
    Some(TileRenderMetadata { layer_id: group_layer_id(k), revision: h.clamp(1, NO_REVISION - 1), ..found? })
}

impl TileTextureCache {
    /// The layers that change as a whole every frame: shown on their own between the merged groups.
    pub fn set_live_layers(&mut self, live: &[usize]) {
        self.live_layers.clear();
        self.live_layers.extend_from_slice(live);
    }

    /// What the last pass prepared to show, bottom to top: each as the layer index to draw (a
    /// group's or a live layer's) and the layers it shows.
    pub fn shown_layers(&self) -> Vec<(usize, Range<usize>)> {
        self.shown.iter().map(|s| (s.index(), s.layers())).collect()
    }

    /// The layers a layer index merges, each with its opacity: a group's, or a live layer itself
    /// (whose opacity is applied when it is drawn).
    pub(super) fn merged_layers(&self, stack: &LayerStack, layer_index: usize) -> Vec<(usize, f64)> {
        match group_of_index(layer_index) {
            None => vec![(layer_index, 1.0)],
            Some(k) => {
                let layers = self.group_layers(k).unwrap_or(0..0);
                (layers.start..layers.end.min(stack.layer_count())).map(|i| (i, stack.layer_opacity(i))).collect()
            }
        }
    }

    /// The layers group `k` merges, if it is built or shown.
    pub(super) fn group_layers(&self, k: usize) -> Option<Range<usize>> {
        self.segments.iter().chain(&self.shown).find(|s| s.index() == PROJECTION - k).map(Segment::layers)
    }

    /// Whether a layer index is a segment still shown while the next ones are built: its last
    /// pictures are drawn as they are.
    pub(super) fn is_held(&self, layer_index: usize) -> bool {
        let has = |list: &[Segment]| list.iter().any(|s| s.index() == layer_index);
        has(&self.shown) && !has(&self.segments)
    }

    /// Give `next`'s groups their numbers: a group of the same layers keeps its number (and its
    /// pictures); a new one takes a number no shown group has (their pictures stay meanwhile).
    fn number_groups(&self, next: &mut [Segment]) {
        let group = |s: &Segment| match s {
            Segment::Group { k, layers } if *k != 0 => Some((*k, layers.clone())),
            _ => None,
        };
        let old: Vec<_> = self.shown.iter().chain(&self.segments).filter_map(group).collect();
        let mut taken: Vec<usize> = self.shown.iter().filter_map(group).map(|(k, _)| k).collect();
        for segment in next {
            let Segment::Group { k, layers } = segment else { continue };
            if *k == 0 {
                continue; // (the whole stack)
            }
            *k = match old.iter().find(|(_, range)| range == layers) {
                Some((k, _)) => *k,
                None => (1..GROUP_IDS).find(|k| !taken.contains(k) && !old.iter().any(|(o, _)| o == k)).unwrap_or(1),
            };
            taken.push(*k);
        }
    }

    /// A layer's metadata, or a group's.
    pub(super) fn render_meta(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> Option<TileRenderMetadata> {
        match group_of_index(layer_index) {
            Some(k) => group_meta(stack, k, self.group_layers(k)?, tx, ty),
            None => self.layer_meta(stack, layer_index, tx, ty),
        }
    }

    /// Whether a tile position of a layer (or of a group) has a picture: false means nothing is
    /// there, not a hole.
    pub fn has_picture(&self, stack: &LayerStack, layer_index: usize, tx: i32, ty: i32) -> bool {
        self.render_meta(stack, layer_index, tx, ty).is_some()
    }

    /// This pass's segments. Others than the last: those shown are held until the new ones are
    /// built in view.
    pub(super) fn update_segments(&mut self, layer_count: usize) {
        let mut segments = segments(layer_count, &self.live_layers);
        self.number_groups(&mut segments);
        let indices = |list: &[Segment]| list.iter().map(Segment::index).collect::<Vec<_>>();
        let changed = indices(&segments) != indices(&self.segments);
        // (The same pictures: the layers a group merges changed, which its revisions follow.)
        let follow = !changed && indices(&self.shown) == indices(&self.segments);
        self.segments = segments;
        if follow || self.shown.is_empty() {
            self.shown = self.segments.clone();
        }
        if changed {
            self.switch_from = self.tick;
            self.signature = None;
            self.view_signature = None;
            self.standin_scan = None;
        }
    }
}
