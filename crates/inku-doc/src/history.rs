//! A layer's undo history: patches (the pixels a step changed, before and after), the
//! backups a stroke takes as it first touches a tile, and stepping back and forth.

use super::*;

/// One touched tile at the end of a stroke: what it was, where it was written, what it is now.
pub(super) struct Diff<'a> {
    pub(super) idx: usize,
    pub(super) backup: &'a Backup,
    pub(super) r: IRect,
    pub(super) pix: &'a [u32],
}

/// The undo patch for a tile (None if the stroke left it unchanged).
pub(super) fn diff_patch(d: &Diff) -> Option<Patch> {
    let r = d.r;
    // An empty rectangle (`IRect::EMPTY` spans i32::MIN..MAX) changed nothing; test before
    // subtracting, which would overflow.
    if r.x1 <= r.x0 || r.y1 <= r.y0 {
        return None;
    }
    let (w, h) = ((r.x1 - r.x0) as usize, (r.y1 - r.y0) as usize);
    match d.backup {
        // It was blank: the stroke changed it if anything non-blank is in the box now.
        Backup::Blank => {
            let changed = (r.y0..r.y1).any(|y| {
                let a = (y * TILE + r.x0) as usize;
                d.pix[a..a + w].iter().any(|&p| p != 0)
            });
            changed.then_some(Patch { tile: d.idx, r, data: None })
        }
        Backup::Copy(before) => {
            let mut data = Vec::with_capacity(w * h);
            let mut same = true;
            for y in r.y0..r.y1 {
                let a = (y * TILE + r.x0) as usize;
                same &= before[a..a + w] == d.pix[a..a + w];
                data.extend_from_slice(&before[a..a + w]);
            }
            if same {
                None
            } else {
                // Painting over paper is the common case: its undo data is all blank.
                let blank = data.iter().all(|&p| p == 0);
                Some(Patch { tile: d.idx, r, data: if blank { None } else { Some(data) } })
            }
        }
        Backup::None => None,
    }
}

/// Paint `ink` on the pixels `range` of one tile buffer. A translucent ink mixes from the tile
/// as it was before the stroke (`backup`), so painting the same pixel twice leaves it as once.
pub(super) fn paint_run(pix: &mut [u32], backup: &Backup, range: std::ops::Range<usize>, ink: Ink) {
    if ink.is_solid() {
        pix[range].fill(ink.pixel);
        return;
    }
    match backup {
        Backup::Copy(before) => {
            for i in range {
                pix[i] = ink.over(before[i]);
            }
        }
        // The stroke created this tile: it was blank, so every pixel mixes from blank.
        Backup::Blank => pix[range].fill(ink.over(0)),
        // Not inside a stroke (nothing saved): mix with what is there.
        Backup::None => {
            for i in range {
                pix[i] = ink.over(pix[i]);
            }
        }
    }
}

/// Paint the rows of tile-coordinate rectangle `l` in one tile.
pub(super) fn write_rows(pix: &mut [u32], backup: &Backup, l: IRect, ink: Ink) {
    for y in l.y0..l.y1 {
        let b = (y * TILE) as usize;
        paint_run(pix, backup, b + l.x0 as usize..b + l.x1 as usize, ink);
    }
}

/// Exchange a patch with the pixels it covers in one tile buffer (undo <-> redo).
pub(super) fn swap_patch(pix: &mut [u32], p: &mut Patch) {
    let w = (p.r.x1 - p.r.x0) as usize;
    let h = (p.r.y1 - p.r.y0) as usize;
    match p.data.as_mut() {
        Some(data) => {
            for (i, y) in (p.r.y0..p.r.y1).enumerate() {
                let a = (y * TILE + p.r.x0) as usize;
                pix[a..a + w].swap_with_slice(&mut data[i * w..(i + 1) * w]);
            }
        }
        None => {
            // The patch is blank: keep what is there now, put blank pixels in.
            let mut now = Vec::with_capacity(w * h);
            for y in p.r.y0..p.r.y1 {
                let a = (y * TILE + p.r.x0) as usize;
                now.extend_from_slice(&pix[a..a + w]);
                pix[a..a + w].fill(0);
            }
            p.data = Some(now);
        }
    }
    if p.data.as_ref().is_some_and(|d| d.iter().all(|&v| v == 0)) {
        p.data = None; // what we swapped out is blank: store nothing
    }
}

/// The state of a tile before the current stroke.
pub(super) enum Backup {
    /// Not touched by this stroke (yet).
    None,
    /// The stroke created the tile: it was entirely blank, so there is nothing to copy.
    Blank,
    /// The tile's pixels before the stroke. Shared: it may be the very allocation the tile had
    /// (the first write then copies it, `Arc::make_mut`), or an effect preview's original tile.
    Copy(Arc<Vec<u32>>),
}

pub(super) struct Patch {
    pub(super) tile: usize,
    pub(super) r: IRect, // buffer coordinates
    /// The pixels of `r` to swap in; `None` = all blank (costs no memory).
    pub(super) data: Option<Vec<u32>>,
}

/// The pixels one tile changed in an undo / redo: the canvas rectangle that holds them and a
/// one-byte-per-pixel mask over it (1 = this pixel differs from before).
pub struct Change {
    pub r: IRect,
    pub mask: Vec<u8>,
}

pub(super) struct Entry {
    /// Content id *after* this entry. A selection-only entry has the id of the entry below it.
    pub(super) id: u64,
    pub(super) patches: Vec<Patch>,
    /// The selection this entry swaps in (`None` = the entry doesn't touch the selection).
    pub(super) sel: Option<Box<Selection>>,
    pub(super) bytes: usize,
}

/// What a transform session was started on (shown in its information panel).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// No selection: everything that is drawn.
    Layer,
    /// Select all.
    All,
    /// A lasso selection made of this many shapes.
    Lasso(usize),
    /// Pasted from the clipboard (nothing was lifted).
    Paste,
}

impl Doc {
    pub fn begin_stroke(&mut self) {
        self.end_stroke();
        self.in_stroke = true;
        self.strokes = self.strokes.wrapping_add(1);
    }

    /// The number of the stroke being drawn, which moves where it rounds (see `blend::threshold`).
    pub fn stroke_seed(&self) -> u32 {
        self.strokes
    }

    /// The tile at `idx` (created blank if missing), made ready to be written inside `local`
    /// (tile coordinates): undo bookkeeping for the current stroke, and its picture (and the
    /// neighbours' whose border shows `local`) marked for a new texture.
    pub(super) fn tile_for_write(&mut self, idx: usize, local: IRect) -> &mut Tile {
        mark_render(&mut self.render, self.tw, self.th, idx, local);
        let is_new = self.tiles[idx].is_none();
        let tile = self.tiles[idx].get_or_insert_with(|| Box::new(Tile::blank()));
        if self.in_stroke {
            if matches!(tile.backup, Backup::None) {
                // A tile this stroke creates was blank: no need to copy 256 KB of zeros.
                tile.backup = if is_new { Backup::Blank } else { Backup::Copy(tile.pix.clone()) };
                tile.touch = IRect::EMPTY;
                self.touched.push(idx);
            }
            tile.touch = tile.touch.union(local);
        }
        tile
    }

    /// Makes the undo copy of every existing, not yet saved tile in `idxs` at once, on all
    /// cores (it is a plain memcpy per tile, so it scales with the number of cores until
    /// memory bandwidth is the limit). Does nothing outside a stroke or for a handful of
    /// tiles: `tile_for_write` copies those itself.
    pub(super) fn prime_backups(&mut self, idxs: &[usize]) {
        if !self.in_stroke {
            return;
        }
        let todo: Vec<usize> = idxs
            .iter()
            .copied()
            .filter(|&i| self.tiles[i].as_ref().is_some_and(|t| matches!(t.backup, Backup::None)))
            .collect();
        if todo.len() < PARALLEL_MIN_ITEMS {
            return;
        }
        let copies: Vec<Vec<u32>> = {
            let srcs: Vec<&[u32]> = todo
                .iter()
                .map(|&i| self.tiles[i].as_ref().expect("checked above").pix.as_slice())
                .collect();
            par_map(&srcs, |p| p.to_vec())
        };
        for (i, copy) in todo.into_iter().zip(copies) {
            let tile = self.tiles[i].as_mut().expect("checked above");
            tile.backup = Backup::Copy(Arc::new(copy));
            tile.touch = IRect::EMPTY;
            self.touched.push(i);
        }
    }

    /// Finishes the stroke. Returns true if it changed any pixel (a history entry was made).
    pub fn end_stroke(&mut self) -> bool {
        self.finish_stroke(None)
    }

    /// `end_stroke`, and the same history entry also swaps the selection with `sel` (the
    /// selection as it was before the stroke). Even a stroke that changed no pixel is a step then.
    pub(super) fn finish_stroke(&mut self, sel: Option<Box<Selection>>) -> bool {
        if !self.in_stroke {
            return false;
        }
        self.in_stroke = false;

        // Take the saved copies out of the tiles...
        let mut saved: Vec<(usize, Backup, IRect)> = Vec::new();
        for idx in std::mem::take(&mut self.touched) {
            let Some(tile) = self.tiles[idx].as_mut() else { continue };
            let backup = std::mem::replace(&mut tile.backup, Backup::None);
            if !matches!(backup, Backup::None) {
                saved.push((idx, backup, tile.touch));
            }
        }
        // ...and find out, on all cores, what each stroke really changed.
        let mut patches: Vec<Patch> = {
            let diffs: Vec<Diff> = saved
                .iter()
                .map(|(idx, backup, r)| Diff {
                    idx: *idx,
                    backup,
                    r: *r,
                    pix: self.tiles[*idx].as_ref().expect("touched tile exists").pix.as_slice(),
                })
                .collect();
            par_map(&diffs, diff_patch).into_iter().flatten().collect()
        };
        if patches.is_empty() {
            return match sel {
                Some(sel) => {
                    let id = self.state_id(); // the pixels did not change
                    self.push_entry(id, Vec::new(), Some(sel));
                    true
                }
                None => false,
            };
        }
        // Sorted by tile: `swap` can then hand every patch its tile in one walk over the grid.
        patches.sort_unstable_by_key(|p| p.tile);
        let id = self.next_id;
        self.next_id += 1;
        self.push_entry(id, patches, sel);
        true
    }

    /// Drops the stroke in progress as if it never happened: every tile it touched gets its
    /// saved copy back, and there is no history entry (what could be redone still can).
    pub fn abort_stroke(&mut self) {
        if !self.in_stroke {
            return;
        }
        self.in_stroke = false;
        for idx in std::mem::take(&mut self.touched) {
            let Some(tile) = self.tiles[idx].as_mut() else { continue };
            let touch = std::mem::replace(&mut tile.touch, IRect::EMPTY);
            match std::mem::replace(&mut tile.backup, Backup::None) {
                Backup::Copy(before) => tile.pix = before,
                // The stroke created the tile: there was none.
                Backup::Blank => self.tiles[idx] = None,
                Backup::None => continue,
            }
            // Rollback is a new pixel generation (only what the stroke wrote changes back).
            mark_render(&mut self.render, self.tw, self.th, idx, touch);
        }
    }

    /// Appends a history entry (a new action invalidates the redo branch) and trims the oldest
    /// ones if the history got too long or too big.
    pub(super) fn push_entry(&mut self, id: u64, patches: Vec<Patch>, sel: Option<Box<Selection>>) {
        let bytes: usize = patches.iter().map(|p| p.data.as_ref().map_or(0, |d| d.len() * 4)).sum::<usize>()
            + sel.as_ref().map_or(0, |s| s.approx_bytes());
        if bytes > MAX_UNDO_BYTES && inku_diag::log::enabled() {
            // One step is always kept so undo works, even when it alone is over the budget.
            // Rounded up to a power of two so repeats merge into one log line.
            inku_diag::log::note(format!(
                "one undo step is over the history budget ({} MB > {} MB per layer); it is kept anyway",
                bytes.next_power_of_two() >> 20,
                MAX_UNDO_BYTES >> 20
            ));
        }
        self.redo.clear();
        self.pushes += 1;
        self.undo.push_back(Entry { id, patches, sel, bytes });
        self.undo_bytes += bytes;
        while self.undo.len() > MAX_UNDO_STEPS
            || (self.undo_bytes > MAX_UNDO_BYTES && self.undo.len() > 1)
        {
            if let Some(old) = self.undo.pop_front() {
                self.undo_bytes -= old.bytes;
                self.floor_id = old.id;
                self.trimmed = true;
            }
        }
    }

    pub fn undo(&mut self) -> bool {
        if self.in_stroke {
            return false;
        }
        let Some(mut e) = self.undo.pop_back() else { return false };
        self.undo_bytes -= e.bytes;
        self.swap(&mut e);
        self.redo.push(e);
        true
    }

    pub fn redo(&mut self) -> bool {
        if self.in_stroke {
            return false;
        }
        let Some(mut e) = self.redo.pop() else { return false };
        self.swap(&mut e);
        self.undo_bytes += e.bytes;
        self.undo.push_back(e);
        true
    }

    /// Remember which pixels the step being undone / redone really changes (canvas coordinates),
    /// by comparing each patch with the tile it is about to be swapped into, so the canvas can
    /// glow on exactly those pixels and not on the whole bounding box of a stroke. (Only the part
    /// on the canvas is compared: an edge tile reaches past it.) The comparison has a budget: a step over a huge area reports its remaining tiles as fully
    /// changed instead of reading every pixel.
    pub(super) fn record_changed(&mut self, patches: &[Patch]) {
        let mut budget: i64 = 16_000_000; // pixels compared
        self.changed.clear();
        for p in patches {
            let Some(tile) = self.tiles[p.tile].as_deref() else { continue };
            let (tx, ty) = (p.tile as i32 % self.tw, p.tile as i32 / self.tw);
            let (ox, oy) = (tx * TILE, ty * TILE); // tile -> canvas
            // The patch, cut to the canvas (tile coordinates).
            let (x0, x1) = (p.r.x0, p.r.x1.min(self.w - ox));
            let (y0, y1) = (p.r.y0, p.r.y1.min(self.h - oy));
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            let (w, h) = ((x1 - x0) as usize, (y1 - y0) as usize);
            let mut mask = vec![0u8; w * h];
            let mut any = false;
            if budget <= 0 {
                mask.fill(1);
                any = true;
            } else {
                budget -= (w * h) as i64;
                let pw = (p.r.x1 - p.r.x0) as usize;
                for (j, y) in (y0..y1).enumerate() {
                    let row = &tile.pix[(y * TILE + x0) as usize..(y * TILE + x1) as usize];
                    let out = &mut mask[j * w..(j + 1) * w];
                    let base = (y - p.r.y0) as usize * pw + (x0 - p.r.x0) as usize;
                    for (i, (&now, m)) in row.iter().zip(out.iter_mut()).enumerate() {
                        let other = p.data.as_ref().map_or(0, |d| d[base + i]);
                        if now != other {
                            *m = 1;
                            any = true;
                        }
                    }
                }
            }
            if any {
                let r = IRect { x0: x0 + ox, y0: y0 + oy, x1: x1 + ox, y1: y1 + oy };
                self.changed.push(Change { r, mask });
            }
        }
    }

    /// What the last `undo` / `redo` changed (empty after a selection-only step).
    pub fn changes(&self) -> &[Change] {
        &self.changed
    }

    /// Is there a step left to undo?
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// True once the oldest history steps were dropped to keep the history within its limits.
    pub fn history_trimmed(&self) -> bool {
        self.trimmed
    }

    /// Exchange each patch with the tile pixels it covers, and the entry's selection with the
    /// current one (before <-> after).
    pub(super) fn swap(&mut self, e: &mut Entry) {
        let marks: Vec<(usize, IRect)> = e.patches.iter().map(|p| (p.tile, p.r)).collect();
        self.record_changed(&e.patches); // (needs the pixels as they are before the swap)
        {
            // `end_stroke` sorts patches by tile, so one walk over the grid finds every tile.
            // The patches are independent, so a big undo (a stroke over thousands of tiles)
            // swaps them on all cores.
            let mut work: Vec<(&mut Vec<u32>, &mut Patch)> = Vec::with_capacity(e.patches.len());
            let mut tiles = self.tiles.iter_mut().enumerate();
            for p in e.patches.iter_mut() {
                let slot = tiles.by_ref().find(|(i, _)| *i == p.tile).map(|(_, s)| s);
                let tile = slot.and_then(|s| s.as_deref_mut()).expect("patched tile exists");
                work.push((Arc::make_mut(&mut tile.pix), p));
            }
            if work.len() >= PARALLEL_MIN_ITEMS {
                par_each(&mut work, |(pix, p)| swap_patch(pix, p));
            } else {
                for (pix, p) in work.iter_mut() {
                    swap_patch(pix, p);
                }
            }
        }
        let mut bytes = 0;
        for p in &e.patches {
            bytes += p.data.as_ref().map_or(0, |d| d.len() * 4);
        }
        for (idx, r) in marks {
            mark_render(&mut self.render, self.tw, self.th, idx, r);
        }
        if let Some(s) = e.sel.as_mut() {
            self.sel.swap_content(s);
            bytes += s.approx_bytes();
        }
        e.bytes = bytes; // undo/redo can change how much a patch (or snapshot) needs
    }
}
