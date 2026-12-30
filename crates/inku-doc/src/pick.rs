//! Several layers at once: Ctrl+click in the layer list picks layers beside the selected one,
//! Shift+click a run of them, and the list's operations on a picked row then act on every picked
//! layer (`targets`): show/hide, delete, duplicate, merge, invert, recolour, alpha to selection,
//! dragging (`move_picked`), effects (`finish_layer_previews`) and the transform tool
//! (`lift_picked`). The selected layer is always one of them and stays the one painted on.

use super::*;

impl LayerStack {
    /// Indices (bottom to top) of the picked layers, the selected one included. Empty with no layers.
    pub fn picked_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter(|(i, l)| *i == self.active || self.picked.contains(&l.id))
            .map(|(i, _)| i)
            .collect()
    }

    /// The layers an operation on the row at `index` acts on: every picked layer if it is one
    /// of them, else only it.
    pub fn targets(&self, index: usize) -> Vec<usize> {
        if index >= self.layers.len() {
            return Vec::new();
        }
        let picked = self.picked_indices();
        if picked.contains(&index) { picked } else { vec![index] }
    }

    /// Make the layer at `index` the selected one (the selection goes along), keeping the picks.
    pub(super) fn activate(&mut self, index: usize) {
        if self.active == index || index >= self.layers.len() {
            return;
        }
        self.sync_history();
        let sel = self.take_selection();
        self.active = index;
        self.put_selection(sel);
    }

    /// Forget picks of layers that are gone, locked or now the selected one.
    fn prune_picks(&mut self) {
        let active = self.active_id();
        let layers = &self.layers;
        self.picked.retain(|&id| Some(id) != active && layers.iter().any(|l| l.id == id && !l.locked));
    }

    /// Ctrl+click: pick the layer at `index` as well (it becomes the selected one), or let it go
    /// if it is picked. Letting the selected layer go selects the topmost one still picked; the
    /// last picked layer stays. Locked layers are never picked. False if nothing changed.
    pub fn pick_layer(&mut self, index: usize) -> bool {
        let Some(layer) = self.layers.get(index) else { return false };
        if layer.locked {
            return false;
        }
        let id = layer.id;
        self.prune_picks();
        if index == self.active {
            let Some(next) = self.picked_indices().into_iter().rev().find(|&i| i != index) else { return false };
            let next_id = self.layers[next].id;
            self.picked.retain(|&p| p != next_id);
            self.activate(next);
        } else if let Some(at) = self.picked.iter().position(|&p| p == id) {
            self.picked.remove(at);
        } else {
            self.picked.extend(self.active_id());
            self.activate(index);
        }
        true
    }

    /// Shift+click: pick every layer from the selected one to the one at `index`, which becomes
    /// the selected one; picks outside that run are let go. Locked layers are skipped.
    pub fn pick_range(&mut self, index: usize) -> bool {
        let Some(layer) = self.layers.get(index) else { return false };
        if layer.locked {
            return false;
        }
        let (lo, hi) = (self.active.min(index), self.active.max(index));
        let picked: Vec<u64> = self.layers[lo..=hi]
            .iter()
            .enumerate()
            .filter(|(i, l)| lo + i != index && !l.locked)
            .map(|(_, l)| l.id)
            .collect();
        if picked == self.picked && index == self.active {
            return false;
        }
        self.picked = picked;
        self.activate(index);
        true
    }

    /// Show or hide the layers at `indices`.
    pub fn set_layers_visible(&mut self, indices: &[usize], visible: bool) -> bool {
        let mut changed = false;
        for &i in indices {
            changed |= self.set_layer_visible(i, visible);
        }
        changed
    }

    /// Delete the layers at `indices`: one undo step that puts them all back. The selected layer
    /// stays selected if it is not among them, else the one below the lowest deleted is.
    pub fn delete_layers(&mut self, indices: &[usize]) -> bool {
        let indices = self.sorted_valid(indices);
        match indices.len() {
            0 => return false,
            1 => return self.delete_layer(indices[0]),
            _ => {}
        }
        self.begin_structural();
        let before = self.active_id();
        let sel = self.take_selection();
        // Removed top first, so each `at` holds when undo puts them back bottom first (a group
        // flips last to first); the first removed is flipped last and restores the selection.
        let mut steps = Vec::with_capacity(indices.len());
        for (n, &at) in indices.iter().rev().enumerate() {
            let layer = Box::new(self.layers.remove(at));
            steps.push(Step::Gone { layer, at, select: if n == 0 { before } else { None } });
        }
        let below = indices[0].saturating_sub(1).min(self.layers.len().saturating_sub(1));
        self.active = before.and_then(|id| self.index_of(id)).unwrap_or(below);
        self.picked.clear();
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Group(steps));
        true
    }

    /// Copy each layer at `indices`, each copy right above its layer: one undo step. The copies
    /// are picked, the topmost one selected.
    pub fn duplicate_layers(&mut self, indices: &[usize]) -> bool {
        let indices = self.sorted_valid(indices);
        match indices.len() {
            0 => return false,
            1 => return self.duplicate_layer(indices[0]),
            _ => {}
        }
        self.begin_structural();
        let before = self.active_id();
        let sel = self.take_selection();
        // Top first, so the indices below stay right.
        let mut steps = Vec::with_capacity(indices.len());
        let mut copies = Vec::with_capacity(indices.len());
        for (n, &at) in indices.iter().rev().enumerate() {
            let id = self.insert_copy(at);
            steps.push(Step::Exists { id, select: if n == 0 { before } else { None } });
            copies.push(id);
        }
        self.active = self.index_of(copies[0]).unwrap_or(0);
        self.picked = copies[1..].to_vec();
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Group(steps));
        true
    }

    /// Merge the layers at `indices` (two or more) into one at the lowest one's place, as
    /// `merge_down` does for two. One undo step. `Err` says why nothing happened.
    pub fn merge_layers(&mut self, indices: &[usize]) -> Result<(), &'static str> {
        let indices = self.sorted_valid(indices);
        if indices.len() < 2 {
            return Err("Pick two or more layers to merge them");
        }
        if self.layers[indices[0]].locked {
            return Err("The bottom layer is locked");
        }
        if indices.iter().any(|&i| !self.layers[i].visible) {
            return Err("Show every picked layer to merge them");
        }
        self.merge_layers_at(&indices);
        Ok(())
    }

    /// Invert the colours of the layers at `indices`: one undo step.
    pub fn invert_layers(&mut self, indices: &[usize]) -> bool {
        self.paint_layers(indices, Doc::invert_colors)
    }

    /// Recolour the layers at `indices` (see `Doc::recolor`): one undo step.
    pub fn recolor_layers(&mut self, indices: &[usize], rgb: (u8, u8, u8)) -> bool {
        self.paint_layers(indices, |doc| doc.recolor(rgb))
    }

    /// Run a pixel edit on each layer at `indices`; the steps they make become one undo step.
    fn paint_layers(&mut self, indices: &[usize], mut edit: impl FnMut(&mut Doc) -> bool) -> bool {
        let start = self.pushes_now();
        let mut changed = false;
        for i in self.sorted_valid(indices) {
            changed |= edit(&mut self.layers[i].doc);
        }
        self.group_since(start);
        changed
    }

    /// How many steps the layers have made so far (logged first, so the count is a mark to
    /// `group_since`).
    fn pushes_now(&mut self) -> u64 {
        self.sync_history();
        self.layers.iter().map(|l| l.doc.pushes).sum()
    }

    /// The pixel steps the layers made since `pushes_now` returned `start` become one undo step.
    fn group_since(&mut self, start: u64) {
        self.sync_history();
        let made = (self.layers.iter().map(|l| l.doc.pushes).sum::<u64>() - start) as usize;
        if made > 1 && made <= self.history.len() {
            let steps = self.history.split_off(self.history.len() - made);
            self.history.push(Step::Group(steps));
        }
    }

    /// Ends the effect previews on the layers at `indices` (see `finish_layer_preview`): kept,
    /// they are one undo step together. True if any picture changed.
    pub fn finish_layer_previews(&mut self, indices: &[usize], keep: bool) -> bool {
        let start = self.pushes_now();
        let mut made = false;
        for i in self.sorted_valid(indices) {
            made |= self.finish_layer_preview(i, keep);
        }
        self.group_since(start);
        made
    }

    /// Select the layer at `index` without letting the other picked layers go (it becomes picked).
    pub fn focus_layer(&mut self, index: usize) -> bool {
        if index >= self.layers.len() || index == self.active {
            return false;
        }
        if !self.picked_indices().contains(&index) {
            self.picked.clear();
        }
        self.picked.extend(self.active_id());
        self.activate(index);
        self.prune_picks();
        true
    }

    /// Put the layers in the order of `ids` (bottom to top); any layer not named stays, on top.
    /// The caller keeps `active` right.
    pub(super) fn reorder(&mut self, ids: &[u64]) {
        let mut old: Vec<Option<Layer>> = std::mem::take(&mut self.layers).into_iter().map(Some).collect();
        for id in ids {
            if let Some(layer) = old.iter_mut().find(|l| l.as_ref().is_some_and(|l| l.id == *id)).and_then(Option::take) {
                self.layers.push(layer);
            }
        }
        self.layers.extend(old.into_iter().flatten());
    }

    /// Drag the row at `held` to `to`. A picked row takes every picked layer along: they close up
    /// into one block around it (in their order) and the block moves so it lands at `to`, as far
    /// as the block fits. One undo step per drag, as `move_layer`.
    pub fn move_picked(&mut self, held: usize, to: usize) -> bool {
        let picked = self.picked_indices();
        let Some(k) = picked.iter().position(|&i| i == held).filter(|_| picked.len() > 1) else {
            return self.move_layer(held, to);
        };
        self.sync_history();
        if to >= self.layers.len() {
            return false;
        }
        let before: Vec<u64> = self.layers.iter().map(|l| l.id).collect();
        let block: Vec<u64> = picked.iter().map(|&i| self.layers[i].id).collect();
        let mut order: Vec<u64> = before.iter().copied().filter(|id| !block.contains(id)).collect();
        let at = to.saturating_sub(k).min(order.len());
        order.splice(at..at, block);
        if order == before {
            return false;
        }
        let active_id = self.active_id();
        self.reorder(&order);
        self.select_after_flip(active_id, 0);
        self.revision = self.revision.wrapping_add(1);
        match self.open_step(OpenEdit::Order) {
            Some(Step::Order(first)) if *first == order => {
                self.history.pop(); // back where it started: nothing to undo
                self.open_edit = None;
            }
            Some(_) => {}
            None => {
                self.begin_structural();
                self.record(Step::Order(before));
                self.open_edit = Some(OpenEdit::Order);
            }
        }
        true
    }

    /// Ctrl+T: lift the selection (or with none everything drawn) off every picked layer that
    /// is shown and not locked, all in one rectangle so one box moves them all. The topmost of
    /// them is selected meanwhile (the floating picture is drawn at its place); `end_lift_picked`
    /// selects the one that was selected before again. Returns that layer's lift, the others'
    /// (with their layer ids; they carry no selection) and the id to select afterwards. With only
    /// the selected layer to lift, this is `Doc::lift`.
    pub fn lift_picked(&mut self) -> Result<(Lifted, Vec<(u64, Lifted)>, Option<u64>), LiftError> {
        let picked: Vec<usize> = self
            .picked_indices()
            .into_iter()
            .filter(|&i| i == self.active || (self.layers[i].visible && !self.layers[i].locked))
            .collect();
        if picked.len() < 2 {
            return self.active_doc_mut().lift().map(|l| (l, Vec::new(), None));
        }
        let restore = self.active_id();
        let back = |s: &mut Self| {
            if let Some(i) = restore.and_then(|id| s.index_of(id)) {
                s.activate(i);
            }
        };
        let top = picked[picked.len() - 1];
        self.activate(top);
        let area = if self.active_doc().sel.is_active() {
            None
        } else {
            let all = picked.iter().filter_map(|&i| self.layers[i].doc.content_bounds()).fold(IRect::EMPTY, |a, r| a.union(r));
            if all.x1 <= all.x0 {
                back(self);
                return Err(LiftError::Empty);
            }
            Some(all)
        };
        let main = match self.active_doc_mut().lift_within(area) {
            Ok(l) => l,
            Err(e) => {
                back(self);
                return Err(e);
            }
        };
        let mut others = Vec::with_capacity(picked.len() - 1);
        for &i in &picked[..picked.len() - 1] {
            // The selection visits the layer for its lift (as for an undo step there).
            let sel = self.take_selection();
            let doc = &mut self.layers[i].doc;
            let blank = std::mem::replace(&mut doc.sel, sel);
            let got = doc.lift_within(area.or(Some(main.bounds)));
            let sel = std::mem::replace(&mut doc.sel, blank);
            self.put_selection(sel);
            match got {
                Ok(mut lifted) => {
                    lifted.shapes = None; // (the selection moves with the selected layer's lift)
                    lifted.before = None;
                    others.push((self.layers[i].id, lifted));
                }
                Err(e) => {
                    let ids: Vec<u64> = others.into_iter().map(|(id, _)| id).collect();
                    self.end_lift_picked(None, &ids, restore);
                    return Err(e);
                }
            }
        }
        Ok((main, others, restore))
    }

    /// What a `lift_picked` floats, as one picture: the lifts composited in stack order, each at
    /// its layer's opacity (the selected layer's is `main`).
    pub fn floating_picture(&self, main: &Lifted, others: &[(u64, Lifted)]) -> Vec<u32> {
        let _part = inku_diag::part("lift: one picture of many layers");
        let mut parts: Vec<(usize, f64, &[u32])> = others
            .iter()
            .filter_map(|(id, l)| self.index_of(*id).map(|i| (i, self.layers[i].opacity, l.pix.as_slice())))
            .collect();
        parts.push((self.active, self.layer_opacity(self.active), &main.pix));
        parts.sort_by_key(|p| p.0);
        let mut out = vec![0u32; main.pix.len()];
        const SHARE: usize = 1 << 16;
        par_chunks(&mut out, SHARE, |n, out| {
            for (_, opacity, pix) in &parts {
                for (dst, &src) in out.iter_mut().zip(&pix[n * SHARE..]) {
                    if src != 0 {
                        *dst = over(faded(src, *opacity), *dst);
                    }
                }
            }
        });
        out
    }

    /// Ends a `lift_picked`: with `commit`, the selected layer's lift and the others are put
    /// down where `xf` says (one undo step for all of them); without, every layer is as it was.
    /// Then the layer `restore` names is selected again. True if a step was made.
    pub fn end_lift_picked(&mut self, commit: Option<(Lifted, Vec<(u64, Lifted)>, Xf)>, others: &[u64], restore: Option<u64>) -> bool {
        let start = self.pushes_now();
        let mut made = false;
        match commit {
            Some((main, lifts, xf)) => {
                for (id, lifted) in lifts {
                    if let Some(i) = self.index_of(id) {
                        made |= self.layers[i].doc.commit_lifted(lifted, xf);
                    }
                }
                made |= self.active_doc_mut().commit_lifted(main, xf);
            }
            None => {
                for &id in others {
                    if let Some(i) = self.index_of(id) {
                        self.layers[i].doc.abort_stroke();
                    }
                }
                self.active_doc_mut().abort_stroke();
            }
        }
        self.group_since(start);
        if let Some(i) = restore.and_then(|id| self.index_of(id)) {
            self.activate(i);
        }
        made
    }

    /// `indices` ascending, without repeats or indices past the top.
    fn sorted_valid(&self, indices: &[usize]) -> Vec<usize> {
        let mut out: Vec<usize> = indices.iter().copied().filter(|&i| i < self.layers.len()).collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INK: u32 = 0x0101_0101;

    /// Four layers (ids 1..=4, bottom to top), the top one selected.
    fn four() -> LayerStack {
        let mut stack = LayerStack::new(32, 32);
        for _ in 0..3 {
            stack.add_layer();
        }
        stack
    }

    fn ids(stack: &LayerStack) -> Vec<u64> {
        stack.layers().iter().map(|l| l.id).collect()
    }

    #[test]
    fn ctrl_picks_and_lets_go_and_a_plain_click_picks_one() {
        let mut stack = four();
        assert_eq!(stack.picked_indices(), [3]);
        assert!(stack.pick_layer(1));
        assert_eq!(stack.picked_indices(), [1, 3]);
        assert_eq!(stack.active_index(), 1, "the layer picked last is the one painted on");
        assert_eq!(stack.targets(3), [1, 3]);
        assert_eq!(stack.targets(2), [2], "a row that is not picked acts alone");
        assert!(stack.pick_layer(1), "letting the selected layer go selects another picked one");
        assert_eq!((stack.picked_indices(), stack.active_index()), (vec![3], 3));
        assert!(!stack.pick_layer(3), "the last picked layer stays");
        assert!(stack.pick_range(0));
        assert_eq!((stack.picked_indices(), stack.active_index()), (vec![0, 1, 2, 3], 0));
        assert!(stack.layers().iter().all(|l| l.picked));
        assert!(stack.select_layer(0), "picking one alone is a change even when it is already selected");
        assert_eq!(stack.picked_indices(), [0]);
    }

    #[test]
    fn deleting_picked_layers_is_one_undo_step() {
        let mut stack = four();
        let before = ids(&stack);
        stack.pick_layer(0);
        stack.pick_layer(2); // picked: 0, 2, 3; layer 2 selected
        assert!(stack.delete_layers(&stack.picked_indices()));
        assert_eq!(ids(&stack), [before[1]]);
        assert!(stack.undo());
        assert_eq!(ids(&stack), before);
        assert_eq!(stack.active_index(), 2, "undo selects the layer that was selected");
        assert!(stack.redo());
        assert_eq!(ids(&stack), [before[1]]);
    }

    #[test]
    fn duplicating_picked_layers_picks_the_copies() {
        let mut stack = four();
        let before = ids(&stack);
        stack.pick_layer(1);
        assert!(stack.duplicate_layers(&stack.picked_indices()));
        let after = ids(&stack);
        assert_eq!(after.len(), 6);
        assert_eq!((after[0], after[1], after[3], after[4]), (before[0], before[1], before[2], before[3]));
        assert_eq!(stack.picked_indices(), [2, 5], "the copies, each right above its layer");
        assert_eq!(stack.active_index(), 5);
        assert!(stack.undo());
        assert_eq!(ids(&stack), before);
    }

    #[test]
    fn merging_picked_layers_skips_the_ones_between() {
        let mut stack = four();
        let before = ids(&stack);
        for (i, x) in [(0usize, 0), (1, 4), (3, 8)] {
            stack.select_layer(i);
            stack.begin_stroke();
            stack.fill_rect(IRect { x0: x, y0: 0, x1: x + 2, y1: 2 }, INK);
            stack.end_stroke();
        }
        stack.select_layer(3);
        stack.pick_layer(0);
        assert!(stack.merge_layers(&stack.picked_indices()).is_ok());
        let after = ids(&stack);
        assert_eq!(after.len(), 3);
        assert_eq!((after[1], after[2]), (before[1], before[2]), "the layers between stay, above the merged one");
        assert_eq!(stack.active_index(), 0);
        assert_eq!((stack.layers[0].doc.pixel_at(0, 0), stack.layers[0].doc.pixel_at(8, 0)), (INK, INK));
        assert_eq!(stack.layers[0].doc.pixel_at(4, 0), 0);
        assert!(stack.undo());
        assert_eq!(ids(&stack), before);
        assert_eq!(stack.layers[3].doc.pixel_at(8, 0), INK);
        stack.set_layer_visible(1, false);
        assert!(stack.merge_layers(&[0, 1]).is_err(), "hidden layers are not merged");
    }

    #[test]
    fn inverting_picked_layers_is_one_undo_step() {
        let mut stack = four();
        for i in [0, 2] {
            stack.select_layer(i);
            stack.begin_stroke();
            stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, inku_core::pixel::pixel(255, 0, 0, 255));
            stack.end_stroke();
        }
        assert!(stack.invert_layers(&[0, 2]));
        let cyan = inku_core::pixel::pixel(0, 255, 255, 255);
        assert_eq!((stack.layers[0].doc.pixel_at(1, 1), stack.layers[2].doc.pixel_at(1, 1)), (cyan, cyan));
        assert!(stack.undo());
        let red = inku_core::pixel::pixel(255, 0, 0, 255);
        assert_eq!((stack.layers[0].doc.pixel_at(1, 1), stack.layers[2].doc.pixel_at(1, 1)), (red, red));
        assert!(stack.redo());
        assert_eq!(stack.layers[0].doc.pixel_at(1, 1), cyan);
    }

    /// Paints a 2 x 2 dot at (x, y) on the layer at `i` (one undo step).
    fn dot(stack: &mut LayerStack, i: usize, x: i32) {
        stack.select_layer(i);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: x, y0: 0, x1: x + 2, y1: 2 }, INK);
        stack.end_stroke();
    }

    #[test]
    fn dragging_a_picked_row_moves_the_picked_layers_as_one_block() {
        let mut stack = four();
        let before = ids(&stack);
        stack.pick_layer(0); // picked: 0 and 3, layer 0 selected
        assert!(stack.move_picked(0, 0), "they close up around the held one");
        assert_eq!(ids(&stack), [before[0], before[3], before[1], before[2]]);
        assert!(stack.move_picked(0, 2), "the block goes where the held one is dragged");
        assert_eq!(ids(&stack), [before[1], before[2], before[0], before[3]]);
        assert!(!stack.move_picked(2, 3), "as far as the block fits");
        assert_eq!(stack.active_index(), 2, "the selected layer stays selected");
        stack.seal_layer_edit();
        assert!(stack.undo(), "the whole drag is one step");
        assert_eq!(ids(&stack), before);
        assert!(stack.redo());
        assert_eq!(ids(&stack), [before[1], before[2], before[0], before[3]]);
        stack.select_layer(1);
        assert!(stack.move_picked(1, 0), "a row that is not picked moves alone");
        assert_eq!(ids(&stack), [before[2], before[1], before[0], before[3]]);
    }

    #[test]
    fn transforming_picked_layers_moves_each_on_its_own_layer_in_one_step() {
        let mut stack = four();
        dot(&mut stack, 0, 0);
        dot(&mut stack, 2, 6);
        stack.select_layer(2);
        stack.pick_layer(0); // picked: 0 and 2, layer 0 selected
        let (main, others, restore) = stack.lift_picked().unwrap();
        assert_eq!(stack.active_index(), 2, "the topmost picked layer floats");
        assert_eq!(main.bounds, IRect { x0: 0, y0: 0, x1: 8, y1: 2 }, "one rectangle around both");
        assert_eq!(others.len(), 1);
        assert_eq!(others[0].1.bounds, main.bounds);
        let picture = stack.floating_picture(&main, &others);
        assert_eq!((picture[0], picture[6], picture[3]), (INK, INK, 0));
        assert_eq!((stack.layers[0].doc.pixel_at(0, 0), stack.layers[2].doc.pixel_at(6, 0)), (0, 0), "lifted off");
        let mut xf = Xf::of_bounds(main.bounds);
        xf.t += 10;
        xf.b += 10;
        assert!(stack.end_lift_picked(Some((main, others, xf)), &[], restore));
        assert_eq!(stack.active_index(), 0, "the layer selected before is selected again");
        assert_eq!((stack.layers[0].doc.pixel_at(0, 10), stack.layers[2].doc.pixel_at(6, 10)), (INK, INK));
        assert_eq!((stack.layers[0].doc.pixel_at(6, 10), stack.layers[2].doc.pixel_at(0, 10)), (0, 0), "each on its own layer");
        assert!(stack.undo());
        assert_eq!((stack.layers[0].doc.pixel_at(0, 0), stack.layers[2].doc.pixel_at(6, 0)), (INK, INK), "one step back");
        assert_eq!(stack.layers[2].doc.pixel_at(6, 10), 0);
        // Cancelled: every layer is as it was.
        let (main, others, restore) = stack.lift_picked().unwrap();
        let ids: Vec<u64> = others.iter().map(|(id, _)| *id).collect();
        drop(main);
        assert!(!stack.end_lift_picked(None, &ids, restore));
        assert_eq!((stack.layers[0].doc.pixel_at(0, 0), stack.layers[2].doc.pixel_at(6, 0)), (INK, INK));
    }

    #[test]
    fn effects_on_picked_layers_are_one_step_and_alpha_selects_them_all() {
        let mut stack = four();
        dot(&mut stack, 0, 0);
        dot(&mut stack, 2, 6);
        for i in [0, 2] {
            let base = stack.layer_preview_base(i).unwrap();
            let mut px = stack.layers[i].doc.read_pixels().2;
            px.iter_mut().for_each(|p| *p = if *p == 0 { INK } else { 0 });
            assert!(stack.preview_layer(i, &base, base.prepare(&px).unwrap()));
        }
        assert!(stack.finish_layer_previews(&[0, 2], true));
        assert_eq!((stack.layers[0].doc.pixel_at(0, 0), stack.layers[2].doc.pixel_at(0, 0)), (0, INK));
        assert!(stack.undo());
        assert_eq!((stack.layers[0].doc.pixel_at(0, 0), stack.layers[2].doc.pixel_at(0, 0)), (INK, 0));
        assert!(stack.layers_alpha_to_selection(&[0, 2]));
        let sel = &stack.active_doc().sel;
        assert!(sel.contains(0, 0) && sel.contains(6, 1) && !sel.contains(3, 0));
    }
}
