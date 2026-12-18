//! The layer stack: the layers of a drawing, the active one, and every layer operation (add,
//! duplicate, move, merge, delete, resize the canvas).

use super::*;

/// The UI-facing description of one layer. Indices are bottom-to-top: 0 is the bottom layer.
/// Every layer is an ordinary layer: even the white paper of a new drawing can be hidden, moved or deleted.
#[derive(Clone, Debug)]
pub struct LayerInfo {
    pub index: usize,
    /// Stays the same for the layer's whole life (it survives reordering), so the UI can keep
    /// one row per layer instead of rebuilding the list.
    pub id: u64,
    pub name: String,
    pub visible: bool,
    pub selected: bool,
    /// One of the layers picked together (Ctrl / Shift + click; see `pick.rs`): true for the
    /// selected layer too.
    pub picked: bool,
    pub locked: bool,
}

/// One premultiplied channel of a layer at `opacity` (below 1): the scaling every flattened
/// picture of the stack applies to a translucent layer (`layer_over`, the saved composite, the
/// GPU canvas's projection).
#[inline]
pub fn at_opacity(channel: u8, opacity: f64) -> u8 {
    (channel as f64 * opacity).round() as u8
}

/// Composite one layer's premultiplied pixel `px`, at `opacity`, over `out` (premultiplied
/// levels): the byte maths every flattened picture of the stack uses (`LayerStack::sample_area`,
/// the saved composite, the GPU canvas's projection, and the Blend tool's pick-up from other
/// layers, `brush::source`).
#[inline]
pub fn layer_over(out: &mut [u32; 4], px: u32, opacity: f64) {
    let mut src = px.to_ne_bytes();
    if opacity < 1.0 {
        for channel in &mut src {
            *channel = at_opacity(*channel, opacity);
        }
    }
    if src[3] == 0 {
        return;
    }
    let inv = 255u32 - src[3] as u32;
    for k in 0..4 {
        out[k] = (src[k] as u32 + (out[k] * inv + 127) / 255).min(255);
    }
}

pub(super) struct Layer {
    pub(super) id: u64,
    pub(super) name: String,
    pub(super) visible: bool,
    pub(super) opacity: f64,
    pub(super) locked: bool,
    pub(super) doc: Doc,
}

/// A premultiplied pixel at opacity `k`: the same scaling `LayerStack::pixel_at` applies to a
/// translucent layer.
pub(super) fn faded(p: u32, k: f64) -> u32 {
    if k >= 1.0 {
        return p;
    }
    let mut b = p.to_ne_bytes();
    for c in &mut b {
        *c = at_opacity(*c, k.clamp(0.0, 1.0));
    }
    u32::from_ne_bytes(b)
}

pub struct LayerStack {
    pub(super) layers: Vec<Layer>, // bottom -> top
    pub(super) active: usize,
    /// Layers picked along with the selected one (by id, never the selected one's): the layer
    /// list's operations act on all of them (see `pick.rs`). Ids of layers gone are ignored.
    pub(super) picked: Vec<u64>,
    pub(super) next_id: u64,
    pub(super) revision: u64,
    /// Unique identity for this document lifetime; guards late worker results across document swaps.
    pub(super) document_id: u64,
    /// Stands in for the selected layer while there are none. It gives the canvas its size and
    /// is never drawn or saved; `ensure_layer` makes a real layer before anything is edited.
    pub(super) empty: Doc,
    /// Global history, oldest first, across all layers: pixel steps name the layer they belong
    /// to; layer creations and deletions are steps of their own. Undo walks it backwards whichever
    /// layer is selected; `future` is the redo side.
    pub(super) history: Vec<Step>,
    pub(super) future: Vec<Step>,
    /// The layer the last undo / redo changed (its `changes` are what the ripple shows); `None`
    /// after a step that added or removed layers (no ripple).
    pub(super) last_changed: Option<u64>,
    /// The last resize, undo or redo moved the canvas's corner: where the old top-left corner
    /// went, in the new coordinates (the view moves along so the picture stays put on screen).
    /// Taken by `take_canvas_shift`.
    pub(super) canvas_shift: Option<(i32, i32)>,
    /// The layer being dragged or renamed right now: its moves (or keystrokes) grow the step
    /// on top of the history instead of making new ones, until `seal_layer_edit`.
    pub(super) open_edit: Option<OpenEdit>,
}

impl Deref for LayerStack {
    type Target = Doc;
    fn deref(&self) -> &Self::Target { self.active_doc() }
}

impl DerefMut for LayerStack {
    fn deref_mut(&mut self) -> &mut Self::Target { self.active_doc_mut() }
}

impl LayerStack {
    pub fn new(w: i32, h: i32) -> Self {
        LayerStack {
            layers: vec![Layer { id: 1, name: "Layer 1".into(), visible: true, opacity: 1.0, locked: false, doc: Doc::new(w, h) }],
            active: 0,
            picked: Vec::new(),
            next_id: 2,
            revision: 1,
            document_id: next_document_id(),
            empty: Doc::new(w, h),
            history: Vec::new(),
            future: Vec::new(),
            last_changed: None,
            canvas_shift: None,
            open_edit: None,
        }
    }

    /// What a new drawing starts as: "Background", filled with the `paper` colour, with an empty
    /// "Layer 1" above it selected, so the first strokes go on the drawing layer and not on the paper.
    pub fn with_paper(w: i32, h: i32, paper: (u8, u8, u8)) -> Self {
        let layer = |id: u64, name: &str, doc: Doc| Layer { id, name: name.into(), visible: true, opacity: 1.0, locked: false, doc };
        LayerStack {
            layers: vec![layer(1, "Background", Doc::paper(w, h, paper)), layer(2, "Layer 1", Doc::new(w, h))],
            active: 1,
            picked: Vec::new(),
            next_id: 3,
            revision: 1,
            document_id: next_document_id(),
            empty: Doc::new(w, h),
            history: Vec::new(),
            future: Vec::new(),
            last_changed: None,
            canvas_shift: None,
            open_edit: None,
        }
    }

    /// A drawing as opened from a file: its layers as they were saved.
    pub fn from_data(data: StackData) -> Self {
        let (w, h) = (data.w, data.h);
        let layers: Vec<Layer> = data
            .layers
            .into_iter()
            .enumerate()
            .map(|(i, l)| {
                let name: String = l.name.trim().chars().take(48).collect();
                Layer {
                    id: i as u64 + 1,
                    name: if name.is_empty() { format!("Layer {}", i + 1) } else { name },
                    visible: l.visible,
                    opacity: if l.opacity.is_finite() { l.opacity.clamp(0.0, 1.0) as f64 } else { 1.0 },
                    locked: l.locked,
                    doc: Doc::from_data(l.pixels),
                }
            })
            .collect();
        let next_id = layers.len() as u64 + 1;
        let active = data.active.min(layers.len().saturating_sub(1));
        LayerStack {
            layers,
            active,
            picked: Vec::new(),
            next_id,
            revision: 1,
            document_id: next_document_id(),
            empty: Doc::new(w, h),
            history: Vec::new(),
            future: Vec::new(),
            last_changed: None,
            canvas_shift: None,
            open_edit: None,
        }
    }

    #[allow(dead_code)]
    pub fn from_doc(doc: Doc) -> Self {
        let (w, h) = (doc.width(), doc.height());
        let mut stack = Self::new(w, h);
        stack.layers[0].doc = doc;
        stack
    }

    pub(super) fn active_doc(&self) -> &Doc {
        self.layers.get(self.active).map_or(&self.empty, |l| &l.doc)
    }

    pub(super) fn active_doc_mut(&mut self) -> &mut Doc {
        match self.layers.get_mut(self.active) {
            Some(layer) => &mut layer.doc,
            None => &mut self.empty,
        }
    }

    pub fn layers(&self) -> Vec<LayerInfo> {
        self.layers.iter().enumerate().map(|(index, l)| LayerInfo {
            index,
            id: l.id,
            name: l.name.clone(),
            visible: l.visible,
            selected: index == self.active,
            picked: index == self.active || self.picked.contains(&l.id),
            locked: l.locked,
        }).collect()
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Tiles the renderer pictures, over all visible layers: those `tile_render_metadata` gives
    /// (painted ones, and blank ones a neighbour's pixels show in the border of).
    pub fn tile_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.visible)
            .map(|layer| layer.doc.render.iter().filter(|meta| meta.revision != 0).count())
            .sum()
    }

    /// The tiles of visible layers the GPU canvas keeps in a slot as sources (see
    /// `LayerSource`): those with pixels, less shared one-colour ones (kept as their colour).
    pub fn source_tile_count(&self) -> usize {
        let shared = shared_addresses();
        self.layers
            .iter()
            .filter(|layer| layer.visible)
            .map(|layer| layer.doc.tiles.iter().flatten().filter(|t| !shared.contains(&Arc::as_ptr(&t.pix))).count())
            .sum()
    }

    /// Where the document's memory is, for the diagnostic log: allocated tiles, how many are
    /// also held by a snapshot or copy-on-write, and the undo history.
    pub fn memory_split(&self) -> String {
        let (mut tiles, mut shared, mut undo_bytes, mut undo_steps, mut redo_steps) = (0usize, 0usize, 0usize, 0usize, 0usize);
        for layer in &self.layers {
            for tile in layer.doc.tiles.iter().flatten() {
                tiles += 1;
                if Arc::strong_count(&tile.pix) > 1 {
                    shared += 1;
                }
            }
            undo_bytes += layer.doc.undo_bytes;
            undo_steps += layer.doc.undo.len();
            redo_steps += layer.doc.redo.len();
        }
        format!(
            "doc tiles {tiles} ({}, {shared} shared), undo {undo_steps} steps / {}, redo {redo_steps}",
            inku_diag::perf::format_bytes((tiles * TILE_PIX * 4) as u64),
            inku_diag::perf::format_bytes(undo_bytes as u64),
        )
    }

    /// Presentation opacity for one layer. Invalid metadata is treated as fully opaque, matching
    /// the decoder's conservative fallback and keeping NaNs out of GTK opacity nodes.
    pub fn layer_opacity(&self, index: usize) -> f64 {
        self.layers.get(index).map_or(1.0, |layer| {
            if layer.opacity.is_finite() { layer.opacity.clamp(0.0, 1.0) } else { 1.0 }
        })
    }

    /// Identity of this document lifetime; distinct from layer and content revisions.
    pub fn document_id(&self) -> u64 {
        self.document_id
    }

    /// The stable id of the layer at `index` (it survives reordering; renderer caches key on it).
    pub fn layer_id(&self, index: usize) -> Option<u64> {
        self.layers.get(index).map(|layer| layer.id)
    }

    /// Stable ids used by tests to verify layer identity survives reordering.
    #[cfg(test)]
    pub fn layer_ids(&self) -> Vec<u64> {
        self.layers.iter().map(|layer| layer.id).collect()
    }

    /// Call before an edit: if there is no layer, make one, so that whatever is drawn always has
    /// somewhere to go. True if a layer was made.
    pub fn ensure_layer(&mut self) -> bool {
        if self.layers.is_empty() {
            self.add_layer();
            true
        } else {
            false
        }
    }

    /// Index of the selected layer (the one a transform lifts its pixels from).
    pub fn active_index(&self) -> usize {
        self.active
    }

    /// True if the selected layer exists and is hidden: it is not drawn on (what was painted
    /// could not be seen).
    pub fn active_hidden(&self) -> bool {
        self.layer_hidden(self.active)
    }

    /// True if layer `index` exists and is hidden: nothing changes its pixels until it is shown.
    pub fn layer_hidden(&self, index: usize) -> bool {
        self.layers.get(index).is_some_and(|l| !l.visible)
    }

    /// True if some visible layer lies above the selected one.
    pub fn has_visible_above_active(&self) -> bool {
        self.layers.iter().enumerate().any(|(i, l)| l.visible && i > self.active)
    }

    pub fn visible_layer_indices(&self) -> Vec<usize> {
        self.layers.iter().enumerate().filter_map(|(i, l)| l.visible.then_some(i)).collect()
    }

    /// The visible layers composited over transparency (premultiplied RGBA). With no visible
    /// layer that is fully transparent.
    pub fn pixel_at(&self, x: i32, y: i32) -> u32 {
        let mut out = [0u8; 4];
        for layer in &self.layers {
            if !layer.visible { continue; }
            let mut src = layer.doc.pixel_at(x, y).to_ne_bytes();
            if layer.opacity < 1.0 {
                for c in &mut src { *c = (*c as f64 * layer.opacity.clamp(0.0, 1.0)).round() as u8; }
            }
            let inv = 255u32 - src[3] as u32;
            for i in 0..4 {
                out[i] = (src[i] as u32 + (out[i] as u32 * inv + 127) / 255).min(255) as u8;
            }
        }
        u32::from_ne_bytes(out)
    }

    /// Composite all visible layers to RGB8 over white (the export has no alpha channel, so
    /// transparent pixels become white).
    #[allow(dead_code)]
    pub fn flatten_rgb(&self) -> Vec<u8> {
        let (w, h) = (self.active_doc().width(), self.active_doc().height());
        let base = [255u8; 3];
        let mut out = vec![0u8; w as usize * h as usize * 3];
        for y in 0..h {
            for x in 0..w {
                let [r, g, b, a] = self.pixel_at(x, y).to_ne_bytes();
                let o = (y as usize * w as usize + x as usize) * 3;
                let inv = 255 - a;
                out[o] = r.saturating_add(((base[0] as u16 * inv as u16 + 127) / 255) as u8);
                out[o + 1] = g.saturating_add(((base[1] as u16 * inv as u16 + 127) / 255) as u8);
                out[o + 2] = b.saturating_add(((base[2] as u16 * inv as u16 + 127) / 255) as u8);
            }
        }
        out
    }

    /// Select the layer at `index`, alone: other picked layers are let go. False if nothing changed.
    pub fn select_layer(&mut self, index: usize) -> bool {
        self.sync_history(); // the steps made on the layer being left are recorded in order
        let Some(layer) = self.layers.get(index) else { return false };
        if layer.locked { return false; }
        let unpicked = !std::mem::take(&mut self.picked).is_empty();
        if self.active == index { return unpicked; }
        self.activate(index);
        // Merely choosing the layer is view state, not a document edit: do not mark the
        // drawing unsaved until its pixels or the stack structure actually changes.
        true
    }

    /// A new empty layer just above the selected one (on top if there is none), selected.
    /// An undo step.
    pub fn add_layer(&mut self) -> usize {
        self.begin_structural();
        let before = self.active_id();
        let mut n = 1usize;
        while self.layers.iter().any(|layer| layer.name == format!("Layer {n}")) {
            n += 1;
        }
        let (w, h) = (self.active_doc().width(), self.active_doc().height());
        let id = self.next_id;
        self.next_id += 1;
        let at = if self.layers.is_empty() { 0 } else { (self.active + 1).min(self.layers.len()) };
        let sel = self.take_selection();
        self.layers.insert(at, Layer {
            id,
            name: format!("Layer {n}"),
            visible: true,
            opacity: 1.0,
            locked: false,
            doc: Doc::new(w, h),
        });
        self.active = at;
        self.picked.clear();
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Exists { id, select: before });
        at
    }

    /// A copy of a layer, right above it and selected: same pixels, visibility and opacity.
    /// An undo step.
    pub fn duplicate_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() { return false; }
        self.begin_structural();
        let before = self.active_id();
        let sel = self.take_selection();
        let id = self.insert_copy(index);
        self.active = index + 1;
        self.picked.clear();
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Exists { id, select: before });
        true
    }

    /// Put a copy of the layer at `index` right above it (same pixels, name + "copy",
    /// visibility and opacity) and return its id. The caller keeps `active` right and records the step.
    pub(super) fn insert_copy(&mut self, index: usize) -> u64 {
        let src = &self.layers[index];
        let base: String = src.name.chars().take(40).collect();
        let mut name = format!("{base} copy");
        let mut n = 2;
        while self.layers.iter().any(|l| l.name == name) {
            name = format!("{base} copy {n}");
            n += 1;
        }
        let id = self.next_id;
        let copy = Layer { id, name, visible: src.visible, opacity: src.opacity, locked: false, doc: src.doc.duplicate_pixels() };
        self.next_id += 1;
        self.layers.insert(index + 1, copy);
        id
    }

    pub fn set_layer_visible(&mut self, index: usize, visible: bool) -> bool {
        let Some(layer) = self.layers.get_mut(index) else { return false };
        if layer.visible == visible { return false; }
        layer.visible = visible;
        self.revision = self.revision.wrapping_add(1);
        true
    }

    /// Removes any layer, including the last one: a stack with no layers is simply transparent.
    /// An undo step: undoing puts the layer back, with its own history.
    pub fn delete_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() { return false; }
        self.begin_structural();
        let before = self.active_id();
        let sel = self.take_selection();
        let layer = Box::new(self.layers.remove(index));
        if self.layers.is_empty() {
            self.active = 0;
        } else if index < self.active {
            self.active -= 1; // the selected layer is the same one, one place lower
        } else if index == self.active {
            self.active = index.saturating_sub(1).min(self.layers.len() - 1); // the one below
        }
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Gone { layer, at: index, select: before });
        true
    }

    /// Move the layer at `from` to `to`. One undo step per drag: further moves of the same layer
    /// before `seal_layer_edit` grow it (and a drag back to where it started leaves none).
    pub fn move_layer(&mut self, from: usize, to: usize) -> bool {
        self.sync_history();
        if from >= self.layers.len() || to >= self.layers.len() || from == to {
            return false;
        }
        let id = self.layers[from].id;
        let active_id = self.layers[self.active].id;
        let layer = self.layers.remove(from);
        self.layers.insert(to, layer);
        self.active = self.layers.iter().position(|l| l.id == active_id).unwrap_or(0);
        self.revision = self.revision.wrapping_add(1);
        match self.open_step(OpenEdit::Move(id)) {
            Some(Step::Move { at, .. }) if *at == to => {
                self.history.pop(); // back where it started: nothing to undo
                self.open_edit = None;
            }
            Some(_) => {}
            None => {
                self.begin_structural();
                self.record(Step::Move { id, at: from });
                self.open_edit = Some(OpenEdit::Move(id));
            }
        }
        true
    }

    /// Merge the layer at `index` into the one just below it: the upper layer's pixels are
    /// composited over the lower layer's (each at its own opacity, which is baked in), the lower
    /// layer keeps its name and place, becomes the selected layer, and the upper layer is gone.
    /// `Err` says why nothing happened.
    ///
    /// One undo step. The merged layer is a new layer (new id, fresh history) that takes the
    /// place of the two; undoing puts both back with their own histories. The selection is kept.
    pub fn merge_down(&mut self, index: usize) -> Result<(), &'static str> {
        if index == 0 || index >= self.layers.len() {
            return Err("There is no layer below to merge into");
        }
        if self.layers[index - 1].locked {
            return Err("The layer below is locked");
        }
        if !self.layers[index - 1].visible || !self.layers[index].visible {
            return Err("Show both layers to merge them");
        }
        self.merge_layers_at(&[index - 1, index]);
        Ok(())
    }

    /// Merge the layer at `index` and every layer below it into the bottom layer, as
    /// `merge_down` does for two (Shift in the layer menu). One undo step.
    pub fn merge_all_down(&mut self, index: usize) -> Result<(), &'static str> {
        if index == 0 || index >= self.layers.len() {
            return Err("There is no layer below to merge into");
        }
        if self.layers[0].locked {
            return Err("The bottom layer is locked");
        }
        if self.layers[..=index].iter().any(|l| !l.visible) {
            return Err("Show every layer from this one down to merge them");
        }
        self.merge_layers_at(&(0..=index).collect::<Vec<_>>());
        Ok(())
    }

    /// Composite the layers at `at` (ascending, at least two; bottom first, each at its own
    /// opacity) into one new layer that takes the bottom one's place and name; the layers between
    /// them stay where they are, above it. Checks are the caller's.
    pub(super) fn merge_layers_at(&mut self, at: &[usize]) {
        let (lo, hi) = (at[0], at[at.len() - 1]);
        let faded = faded;
        let bottom = &self.layers[lo];
        let mut merged = bottom.doc.duplicate_pixels();
        if bottom.opacity < 1.0 {
            for tile in merged.tiles.iter_mut().flatten() {
                for p in Arc::make_mut(&mut tile.pix).iter_mut() {
                    *p = faded(*p, bottom.opacity);
                }
            }
        }
        for above in at[1..].iter().map(|&i| &self.layers[i]) {
            for (slot, up) in merged.tiles.iter_mut().zip(&above.doc.tiles) {
                let Some(up) = up else { continue };
                let tile = slot.get_or_insert_with(|| Box::new(Tile::blank()));
                for (dst, &src) in Arc::make_mut(&mut tile.pix).iter_mut().zip(up.pix.iter()) {
                    *dst = over(faded(src, above.opacity), *dst);
                }
            }
        }
        // Every picture is new (and a missing tile may now show a new neighbour in its border).
        merged.render = fresh_render(&merged.tiles, merged.tw, merged.th);
        bump_pixel_gen();
        self.begin_structural();
        let before = self.active_id();
        let id = self.next_id;
        self.next_id += 1;
        let sel = self.take_selection();
        let name = self.layers[lo].name.clone();
        let joined = Layer { id, name, visible: true, opacity: 1.0, locked: false, doc: merged };
        // Undo flips a group last to first: the new layer goes, then the old ones come back
        // bottom first, the top one last (it restores the selection).
        let mut steps = Vec::with_capacity(at.len() + 1);
        for &at in at.iter().rev() {
            let layer = Box::new(self.layers.remove(at));
            steps.push(Step::Gone { layer, at, select: if at == hi { before } else { None } });
        }
        self.layers.insert(lo, joined);
        steps.push(Step::Exists { id, select: None });
        self.active = lo;
        self.picked.clear();
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Group(steps));
    }

    /// Rename the layer at `index`. One undo step per edit: renames of the same layer before
    /// `seal_layer_edit` (the name typed letter by letter) grow it.
    pub fn rename_layer(&mut self, index: usize, name: &str) -> bool {
        self.sync_history();
        let Some(layer) = self.layers.get(index) else { return false };
        let name = name.trim();
        if name.is_empty() || layer.name == name { return false; }
        let id = layer.id;
        let name: String = name.chars().take(48).collect();
        let old = std::mem::replace(&mut self.layers[index].name, name.clone());
        self.revision = self.revision.wrapping_add(1);
        match self.open_step(OpenEdit::Rename(id)) {
            Some(Step::Rename { name: first, .. }) if *first == name => {
                self.history.pop(); // typed back to the name it had: nothing to undo
                self.open_edit = None;
            }
            Some(_) => {}
            None => {
                self.begin_structural();
                self.record(Step::Rename { id, name: old });
                self.open_edit = Some(OpenEdit::Rename(id));
            }
        }
        true
    }

    /// The drag or the rename is over: the next one makes a step of its own.
    pub fn seal_layer_edit(&mut self) {
        self.open_edit = None;
    }

    /// Resize the canvas to `w` x `h` with its top-left corner at (`x0`, `y0`) of the current one
    /// (negative grows it to the left / top): every layer is cut or extended alike, the selection
    /// is dropped. One undo step. False if nothing changed or a stroke is open. With
    /// `extend_edges`, a layer whose old edge is one opaque colour (the paper) fills the new
    /// room on that side with it (`Doc::solid_edges`); otherwise new room is blank.
    pub fn resize_canvas(&mut self, x0: i32, y0: i32, w: i32, h: i32, extend_edges: bool) -> bool {
        let (ow, oh) = (self.active_doc().width(), self.active_doc().height());
        if w < 1 || h < 1 || (x0, y0, w, h) == (0, 0, ow, oh) || self.history_locked() {
            return false;
        }
        self.begin_structural();
        let sel = self.take_selection();
        let docs: Vec<(u64, Doc)> = self
            .layers
            .iter_mut()
            .map(|l| {
                let edges = if extend_edges { l.doc.solid_edges(x0, y0, w, h) } else { [None; 4] };
                let fresh = l.doc.resized(x0, y0, w, h, edges);
                (l.id, std::mem::replace(&mut l.doc, fresh))
            })
            .collect();
        let empty = std::mem::replace(&mut self.empty, Doc::new(w, h));
        // (the selection was taken out of the old active doc: the new one already has a blank one)
        let shift = (-x0, -y0);
        // Undo puts the new corner at (x0, y0) of the old canvas.
        self.record(Step::Canvas(Box::new(CanvasStep { docs, empty, sel, shift: (x0, y0) })));
        self.canvas_shift = Some(shift);
        self.document_id = next_document_id();
        self.revision = self.revision.wrapping_add(1);
        self.last_changed = None;
        true
    }

    /// Would a resize to this (see `resize_canvas`) extend any layer's solid edge?
    pub fn resize_extends_edges(&self, x0: i32, y0: i32, w: i32, h: i32) -> bool {
        self.layers.iter().any(|l| l.doc.solid_edges(x0, y0, w, h).iter().any(Option::is_some))
    }

    /// Where the old top-left corner went after the last resize / undo / redo that moved it.
    pub fn take_canvas_shift(&mut self) -> Option<(i32, i32)> {
        self.canvas_shift.take()
    }

    /// Where the layer with this id is in the stack now (ids survive reordering).
    pub fn index_of(&self, id: u64) -> Option<usize> {
        self.layers.iter().position(|l| l.id == id)
    }

    /// Cheap revision stamp for a layer thumbnail. It changes when any of its pixel tiles change.
    pub fn layer_preview_stamp(&self, index: usize) -> Option<u64> {
        self.layers.get(index).map(|layer| layer.doc.preview_stamp())
    }

    /// A small cropped layer image (premultiplied RGBA8), containing only its non-transparent
    /// bounds. Empty layers have no image (their row then shows no thumbnail).
    pub fn layer_thumbnail(&self, index: usize, max_w: u32, max_h: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.layers.get(index)?.doc.thumbnail_rgba(max_w, max_h)
    }

    /// A copy of a layer's pixels for an effect: (width, height, premultiplied pixels).
    pub fn layer_pixels(&self, index: usize) -> Result<(usize, usize, Vec<u32>), &'static str> {
        let layer = self.layers.get(index).ok_or("That layer is gone")?;
        if layer.locked {
            return Err("That layer is locked");
        }
        if !layer.visible {
            return Err("That layer is hidden: show it to change it");
        }
        Ok(layer.doc.read_pixels())
    }

    /// Shows an effect's result on a layer as an open edit (see `Doc::write_pixels_open`),
    /// replacing the previous preview if there was one.
    pub fn preview_layer_pixels(&mut self, index: usize, px: &[u32]) -> bool {
        self.sync_history();
        match self.layers.get_mut(index) {
            Some(layer) if !layer.locked => {
                layer.doc.abort_stroke();
                layer.doc.write_pixels_open(px)
            }
            _ => false,
        }
    }

    /// What an effect's previews of this layer start from (see `Doc::preview_base`).
    pub fn layer_preview_base(&self, index: usize) -> Option<PreviewBase> {
        self.layers.get(index).filter(|l| !l.locked).map(|l| l.doc.preview_base())
    }

    /// `preview_layer_pixels` for a preview already put together off the UI thread
    /// (`PreviewBase::prepare`): only tiles are swapped. False if the layer is no longer what
    /// `base` was taken from (nothing changed; use `preview_layer_pixels`).
    pub fn preview_layer_prepared(&mut self, index: usize, base: &PreviewBase, prep: PreparedPixels) -> bool {
        self.sync_history();
        match self.layers.get_mut(index) {
            Some(layer) if !layer.locked => layer.doc.show_prepared(base, prep),
            _ => false,
        }
    }

    /// The open preview of the layer at `index` (see `Doc::open_preview`).
    pub fn layer_open_preview(&self, index: usize) -> Option<PreparedPixels> {
        self.layers.get(index)?.doc.open_preview()
    }

    /// Ends the open edit of `preview_layer_pixels`: `keep` makes it one undo step (true if the
    /// picture changed), otherwise the layer is exactly as it was.
    pub fn finish_layer_preview(&mut self, index: usize, keep: bool) -> bool {
        self.sync_history();
        let Some(layer) = self.layers.get_mut(index) else { return false };
        let made = if keep {
            layer.doc.end_stroke()
        } else {
            layer.doc.abort_stroke();
            false
        };
        self.sync_history();
        made
    }

    /// Select what is drawn on the layers at `indices` (all of it, together).
    pub fn layers_alpha_to_selection(&mut self, indices: &[usize]) -> bool {
        self.sync_history();
        let sources: Vec<&Layer> = indices.iter().filter_map(|&i| self.layers.get(i)).collect();
        let Some(first) = sources.first() else { return false };
        let (w, h) = (first.doc.width(), first.doc.height());
        // Runs of opaque-ish pixels straight from the tiles: no per-pixel lookups, no w*h flags.
        // (Runs that overlap, from different layers, simply select the same pixels twice.)
        let mut rows = first.doc.alpha_runs();
        for more in &sources[1..] {
            for (row, runs) in rows.iter_mut().zip(more.doc.alpha_runs()) {
                row.extend(runs);
            }
        }
        let selection = crate::select::Selection::from_runs(w, h, &rows);
        self.active_doc_mut().set_selection_from_alpha(selection)
    }
}
