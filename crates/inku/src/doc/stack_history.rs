//! The stack's undo history: one timeline over every layer's own history plus the structural
//! steps (add, delete, move, merge, resize) between them.

use super::*;

/// One step of the global history (see `LayerStack::flip`).
pub(super) enum Step {
    /// A step in the own history of the layer with this id (a stroke, a selection change...).
    Paint(u64),
    /// The layer with this id is in the stack: flipping takes it out. `select` is the layer to
    /// select afterwards (`None`: the one below).
    Exists { id: u64, select: Option<u64> },
    /// The layer is out of the stack (with its own history): flipping puts it back at `at`.
    /// `select` as above (`None`: the layer put back).
    Gone { layer: Box<Layer>, at: usize, select: Option<u64> },
    /// Several structural steps made as one (a merge).
    Group(Vec<Step>),
    /// The canvas was resized: these are the layers (by id) as they were at the other size,
    /// with their own histories, plus the stand-in and the selection of that size. Flipping
    /// swaps them with the stack's. `shift` is where the current top-left corner lands once the
    /// step is flipped (in the coordinates of the size it flips to).
    Canvas(Box<CanvasStep>),
    /// The layer with this id was moved from `at`: flipping puts it back there.
    Move { id: u64, at: usize },
    /// The layer with this id was renamed from `name`: flipping gives it that name back.
    Rename { id: u64, name: String },
    /// Layers were reordered together (picked rows dragged as one): the order (ids, bottom to
    /// top) they were in. Flipping puts them back in it.
    Order(Vec<u64>),
}

/// A layer edit still growing its step (see `LayerStack::open_edit`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OpenEdit {
    Move(u64),
    Rename(u64),
    Order,
}

pub(super) struct CanvasStep {
    pub(super) docs: Vec<(u64, Doc)>,
    pub(super) empty: Doc,
    pub(super) sel: Selection,
    pub(super) shift: (i32, i32),
}

/// The global history keeps at most this many step ids (each layer trims its own steps anyway;
/// ids whose step is gone are skipped).
pub(super) const MAX_GLOBAL_HISTORY: usize = 1 << 16;

impl LayerStack {
    /// The selection belongs to the drawing, not to a layer: it lives in the doc being edited
    /// (every paint operation clips to its own doc's) and goes along whenever another layer is
    /// selected. The other layers hold an empty stand-in. This takes it out of the active doc...
    pub(super) fn take_selection(&mut self) -> Selection {
        let doc = self.active_doc_mut();
        let blank = Selection::new(doc.w, doc.h);
        std::mem::replace(&mut doc.sel, blank)
    }

    /// ...and this puts it into the (now) active one.
    pub(super) fn put_selection(&mut self, sel: Selection) {
        self.active_doc_mut().sel = sel;
    }

    /// Undo / redo on layer `index`, which may not be the selected one: the live selection
    /// visits it for the step (a selection step swaps it), then comes back.
    pub(super) fn step_on(&mut self, index: usize, f: impl FnOnce(&mut Doc) -> bool) -> bool {
        if index == self.active {
            return f(&mut self.layers[index].doc);
        }
        let sel = self.take_selection();
        let doc = &mut self.layers[index].doc;
        let blank = std::mem::replace(&mut doc.sel, sel);
        let done = f(doc);
        let sel = std::mem::replace(&mut doc.sel, blank);
        self.put_selection(sel);
        done
    }

    pub fn state_id(&self) -> u64 {
        // Include layer order, visibility and names as well as each layer's content id. Reverting
        // a pixel edit returns to the same id; structural edits intentionally make a new one.
        let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ self.revision;
        for layer in &self.layers {
            for byte in layer.name.as_bytes() {
                hash ^= *byte as u64;
                hash = hash.wrapping_mul(0x100_0000_01b3);
            }
            hash ^= layer.id.rotate_left(7) ^ layer.doc.state_id();
            hash = hash.wrapping_mul(0x100_0000_01b3);
            hash ^= (layer.visible as u64) | ((layer.locked as u64) << 2);
        }
        hash
    }

    /// Record, in the global history, every step the layers pushed since the last call. Edits
    /// only reach the selected layer (through `DerefMut`) or a layer named by index (whose
    /// methods call this before and after), so the order is exact. A new step anywhere ends
    /// every layer's redo branch, as it would in a single history.
    pub(super) fn sync_history(&mut self) {
        let mut fresh = false;
        for layer in &mut self.layers {
            let doc = &mut layer.doc;
            if doc.pushes > doc.logged {
                let n = (doc.pushes - doc.logged) as usize;
                let id = layer.id;
                self.history.extend((0..n).map(|_| Step::Paint(id)));
                doc.logged = doc.pushes;
                fresh = true;
            }
        }
        if fresh {
            self.end_redo_branch();
        }
    }

    /// A new step was made: nothing can be redone any more, on any layer. Also keeps the global
    /// history within its length.
    pub(super) fn end_redo_branch(&mut self) {
        self.future.clear();
        for layer in &mut self.layers {
            layer.doc.redo.clear();
        }
        if self.history.len() > MAX_GLOBAL_HISTORY {
            let extra = self.history.len() - MAX_GLOBAL_HISTORY;
            self.history.drain(..extra);
        }
    }

    /// Before a structural edit (a layer added, removed, merged): pending pixel steps are logged
    /// first, and the redo branch ends.
    pub(super) fn begin_structural(&mut self) {
        self.sync_history();
        self.end_redo_branch();
    }

    /// The step on top of the history if it is the still open `edit` (nothing came after it).
    pub(super) fn open_step(&mut self, edit: OpenEdit) -> Option<&mut Step> {
        if self.open_edit != Some(edit) || !self.future.is_empty() {
            return None;
        }
        self.history.last_mut().filter(|s| match (&**s, edit) {
            (Step::Order(_), OpenEdit::Order) => true,
            (Step::Move { id, .. }, OpenEdit::Move(e)) | (Step::Rename { id, .. }, OpenEdit::Rename(e)) => *id == e,
            _ => false,
        })
    }

    /// Log a structural step made after `begin_structural`.
    pub(super) fn record(&mut self, step: Step) {
        self.open_edit = None;
        self.history.push(step);
        if self.history.len() > MAX_GLOBAL_HISTORY {
            self.history.remove(0);
        }
    }

    pub(super) fn active_id(&self) -> Option<u64> {
        self.layers.get(self.active).map(|l| l.id)
    }

    /// Select the layer with id `id` if it is there, else the one at `fallback` (clamped).
    pub(super) fn select_after_flip(&mut self, id: Option<u64>, fallback: usize) {
        self.active = id
            .and_then(|id| self.layers.iter().position(|l| l.id == id))
            .unwrap_or_else(|| fallback.min(self.layers.len().saturating_sub(1)));
    }

    /// Undo (`redo` false) or redo one step. Returns the step that reverses it, or `None` when
    /// the step could not be applied (its layer is gone, or its own history dropped it).
    pub(super) fn flip(&mut self, step: Step, redo: bool) -> Option<Step> {
        match step {
            Step::Paint(id) => {
                let index = self.layers.iter().position(|l| l.id == id)?;
                let done = self.step_on(index, if redo { Doc::redo } else { Doc::undo });
                done.then(|| {
                    self.last_changed = Some(id);
                    Step::Paint(id)
                })
            }
            Step::Exists { id, select } => {
                let at = self.layers.iter().position(|l| l.id == id)?;
                let now = self.active_id();
                let sel = self.take_selection();
                let layer = Box::new(self.layers.remove(at));
                self.select_after_flip(select, at.saturating_sub(1));
                self.put_selection(sel);
                self.revision = self.revision.wrapping_add(1);
                self.last_changed = None;
                Some(Step::Gone { layer, at, select: now })
            }
            Step::Gone { layer, at, select } => {
                let now = self.active_id();
                let id = layer.id;
                let at = at.min(self.layers.len());
                let sel = self.take_selection();
                self.layers.insert(at, *layer);
                self.select_after_flip(select, at);
                self.put_selection(sel);
                self.revision = self.revision.wrapping_add(1);
                self.last_changed = None;
                Some(Step::Exists { id, select: now })
            }
            Step::Canvas(mut c) => {
                let sel = self.take_selection();
                for (id, doc) in &mut c.docs {
                    let Some(layer) = self.layers.iter_mut().find(|l| l.id == *id) else { continue };
                    std::mem::swap(&mut layer.doc, doc);
                }
                std::mem::swap(&mut self.empty, &mut c.empty);
                let back = std::mem::replace(&mut c.sel, sel);
                self.put_selection(back);
                self.canvas_shift = Some(c.shift);
                c.shift = (-c.shift.0, -c.shift.1); // (the way back moves it back)
                self.document_id = next_document_id(); // every tile cache is for the other size
                self.revision = self.revision.wrapping_add(1);
                self.last_changed = None;
                Some(Step::Canvas(c))
            }
            Step::Move { id, at } => {
                let from = self.layers.iter().position(|l| l.id == id)?;
                let active_id = self.active_id();
                let layer = self.layers.remove(from);
                let at = at.min(self.layers.len());
                self.layers.insert(at, layer);
                self.select_after_flip(active_id, at);
                self.revision = self.revision.wrapping_add(1);
                self.last_changed = None;
                Some(Step::Move { id, at: from })
            }
            Step::Rename { id, name } => {
                let layer = self.layers.iter_mut().find(|l| l.id == id)?;
                let old = std::mem::replace(&mut layer.name, name);
                self.revision = self.revision.wrapping_add(1);
                self.last_changed = None;
                Some(Step::Rename { id, name: old })
            }
            Step::Order(ids) => {
                let now: Vec<u64> = self.layers.iter().map(|l| l.id).collect();
                let active_id = self.active_id();
                self.reorder(&ids);
                self.select_after_flip(active_id, 0);
                self.revision = self.revision.wrapping_add(1);
                self.last_changed = None;
                Some(Step::Order(now))
            }
            Step::Group(steps) => {
                // Applied last to first; the reverse group is then stored in that order, so
                // flipping it again (also last to first) replays the original order.
                let flipped: Vec<Step> = steps.into_iter().rev().filter_map(|s| self.flip(s, redo)).collect();
                (!flipped.is_empty()).then_some(Step::Group(flipped))
            }
        }
    }

    /// Is a stroke (or an effect preview) open on any layer? The history is locked meanwhile.
    pub(super) fn history_locked(&self) -> bool {
        self.layers.iter().any(|l| l.doc.in_stroke)
    }

    /// Undo the most recent step on any layer (the selected layer stays selected).
    pub fn undo(&mut self) -> bool {
        if self.history_locked() {
            return false;
        }
        self.open_edit = None;
        self.sync_history();
        while let Some(step) = self.history.pop() {
            // A step of a layer that is gone, or one its layer already dropped, is skipped.
            if let Some(back) = self.flip(step, false) {
                self.future.push(back);
                return true;
            }
        }
        false
    }

    /// Redo the most recently undone step, on whichever layer it was.
    pub fn redo(&mut self) -> bool {
        if self.history_locked() {
            return false;
        }
        self.open_edit = None;
        self.sync_history();
        while let Some(step) = self.future.pop() {
            if let Some(back) = self.flip(step, true) {
                self.history.push(back);
                return true;
            }
        }
        false
    }

    /// Is there a step left to undo, on any layer?
    pub fn can_undo(&self) -> bool {
        self.history.iter().any(|s| !matches!(s, Step::Paint(_))) || self.layers.iter().any(|l| l.doc.can_undo())
    }

    /// True once any layer dropped its oldest history steps.
    pub fn history_trimmed(&self) -> bool {
        self.layers.iter().any(|l| l.doc.history_trimmed())
    }

    /// What the last undo / redo changed, on the layer it changed.
    pub fn changes(&self) -> &[Change] {
        let Some(id) = self.last_changed else { return &[] };
        self.layers.iter().find(|l| l.id == id).map_or(&[], |l| l.doc.changes())
    }
}
