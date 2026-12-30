//! A layer's undo history: patches (the pixels a step changed, before and after), the
//! backups a stroke takes as it first touches a tile, and stepping back and forth. Each step's
//! patches are packed (zstd) in the background once it is made.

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
            changed.then_some(Patch { tile: d.idx, r, data: None, own: 0 })
        }
        // A whole tile: the patch keeps the pixels from before as they are (no copy).
        Backup::Copy(before) if (r.x0, r.y0, r.x1, r.y1) == (0, 0, TILE, TILE) => {
            if before.as_slice() == d.pix {
                return None;
            }
            Some(Patch { tile: d.idx, r, data: PatchPixels::of_tile(before.clone()), own: 0 })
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
                Some(Patch { tile: d.idx, r, data: if blank { None } else { Some(PatchPixels::Raw(Arc::new(data))) }, own: 0 })
            }
        }
        Backup::None => None,
    }
}

/// `swap_patch` on a tile's own pixels: a whole-tile patch trades places with them (no pixel
/// moves; an undo over a whole huge layer copied a gigabyte here), a smaller one is swapped in.
/// `next`: swapping it back will be this map of the pixels, so none are kept for it.
fn swap_tile(pix: &mut Arc<Vec<u32>>, p: &mut Patch, next: Option<PixelMap>) {
    if (p.r.x0, p.r.y0, p.r.x1, p.r.y1) != (0, 0, TILE, TILE) {
        swap_patch(Arc::make_mut(pix).as_mut_slice(), p);
        return;
    }
    p.unpack();
    let next = next.map(PatchPixels::Mapped);
    let new = match p.data.take() {
        Some(PatchPixels::Raw(data)) => data,
        Some(PatchPixels::Mapped(map)) => match Arc::get_mut(pix) {
            Some(own) if next.is_some() => {
                map.over()(own);
                p.data = next;
                return;
            }
            _ => map.tile(pix),
        },
        Some(_) => unreachable!("unpacked above"),
        None => tile::shared_uniform(0),
    };
    let old = std::mem::replace(pix, new);
    p.data = next.or_else(|| PatchPixels::of_tile(old));
}

/// What swapping `p` in changes of a tile's pixels `pix` (canvas coordinates; None: nothing),
/// looking at the part `r` of it that is on the canvas. `at`: where the tile starts.
fn change_of(pix: &[u32], p: &Patch, r: IRect, (ox, oy): (i32, i32)) -> Option<Change> {
    let (w, pw) = ((r.x1 - r.x0) as usize, (p.r.x1 - p.r.x0) as usize);
    let mut mask = Vec::with_capacity(w * (r.y1 - r.y0) as usize);
    for y in r.y0..r.y1 {
        let now = &pix[(y * TILE + r.x0) as usize..][..w];
        match &p.data {
            Some(PatchPixels::Raw(then)) => mask.extend(now.iter().zip(&then[(y - p.r.y0) as usize * pw..]).map(|(a, b)| u8::from(a != b))),
            Some(PatchPixels::Mapped(map)) => mask.extend(now.iter().map(|&v| u8::from(map.apply(v) != v))),
            _ => mask.extend(now.iter().map(|&v| u8::from(v != 0))), // (blank)
        }
    }
    mask.contains(&1).then_some(Change { r: IRect { x0: r.x0 + ox, y0: r.y0 + oy, x1: r.x1 + ox, y1: r.y1 + oy }, mask: Some(mask) })
}

/// Exchange a patch with the pixels it covers in one tile buffer (undo <-> redo).
pub(super) fn swap_patch(pix: &mut [u32], p: &mut Patch) {
    let w = (p.r.x1 - p.r.x0) as usize;
    let h = (p.r.y1 - p.r.y0) as usize;
    p.unpack();
    let mut data = match p.data.take() {
        Some(PatchPixels::Raw(data)) => Arc::unwrap_or_clone(data),
        Some(_) => unreachable!("unpacked above"),
        // The patch is blank: what is there now goes into it, blank pixels into the tile.
        None => vec![0; w * h],
    };
    for (i, y) in (p.r.y0..p.r.y1).enumerate() {
        let a = (y * TILE + p.r.x0) as usize;
        pix[a..a + w].swap_with_slice(&mut data[i * w..(i + 1) * w]);
    }
    // What was swapped out is blank: store nothing.
    if data.iter().any(|&v| v != 0) {
        p.data = Some(PatchPixels::Raw(Arc::new(data)));
    }
}

/// A patch's pixels: as they were taken, or packed (zstd) by a background job once the step is
/// in the history (`Doc::pack_patches`). Undo / redo unpacks them where it swaps them.
pub(super) enum PatchPixels {
    /// Shared with the packing job while it runs.
    Raw(Arc<Vec<u32>>),
    Packed(Box<[u8]>),
    /// A whole tile of one colour.
    One(u32),
    /// A whole tile that is this map of the pixels it is swapped with: none are kept.
    Mapped(PixelMap),
}

impl PatchPixels {
    /// A whole tile's pixels as undo data, not copied (None: blank). Of one colour only that is
    /// kept: the history would be the last to hold `tile::shared_uniform`'s allocation of it.
    pub(super) fn of_tile(pix: Arc<Vec<u32>>) -> Option<PatchPixels> {
        let colour = pix[0];
        if pix.iter().any(|&p| p != colour) {
            return Some(PatchPixels::Raw(pix));
        }
        (colour != 0).then_some(PatchPixels::One(colour))
    }
}

/// A packed patch's pixels come back as compressed (level 1: the fastest that still finds
/// the long runs of drawing layers; 2-150x on drawing tiles in measurements).
const PACK_LEVEL: i32 = 1;

/// A patch is kept packed only if that saves at least this share of its bytes.
const PACK_MIN_SAVING: usize = 8; // (1/8)

impl Patch {
    /// The bytes its pixels take now.
    pub(super) fn bytes(&self) -> usize {
        match &self.data {
            None | Some(PatchPixels::One(_) | PatchPixels::Mapped(_)) => 0,
            Some(PatchPixels::Raw(d)) => d.len() * 4,
            Some(PatchPixels::Packed(b)) => b.len(),
        }
    }

    /// Its pixels as they were taken, if it has any: `Raw`.
    fn unpack(&mut self) {
        if let Some(PatchPixels::One(colour)) = self.data {
            self.data = Some(PatchPixels::Raw(tile::shared_uniform(colour)));
        } else if let Some(PatchPixels::Packed(bytes)) = &self.data {
            let n = ((self.r.x1 - self.r.x0) * (self.r.y1 - self.r.y0)) as usize;
            let mut px = vec![0u32; n];
            // SAFETY: u32 -> u8 never violates alignment or validity; length is scaled by 4.
            let out = unsafe { std::slice::from_raw_parts_mut(px.as_mut_ptr() as *mut u8, n * 4) };
            thread_local!(static UNPACKER: std::cell::RefCell<zstd::bulk::Decompressor<'static>> = std::cell::RefCell::new(zstd::bulk::Decompressor::new().expect("memory to unpack with")));
            let done = UNPACKER.with_borrow_mut(|unpacker| unpacker.decompress_to_buffer(bytes, out)).expect("an undo patch packed here unpacks");
            assert_eq!(done, n * 4, "an undo patch unpacks to its own size");
            self.data = Some(PatchPixels::Raw(Arc::new(px)));
        }
    }
}

/// Packed patches handed back by background jobs: (entry id, tile, the raw pixels the job
/// packed, the packed bytes). Taken in by `Doc::take_packed`. (The raw pixels are kept, not
/// their address: while they are alive no other patch can have their address.)
/// One-colour tiles found in the background (see `Doc::share_uniform_later`): (tile, its pixels
/// as seen, its render revision then, the colour).
pub(super) type UniformQueue = Arc<std::sync::Mutex<Vec<(usize, std::sync::Weak<Vec<u32>>, u64, u32)>>>;

pub(super) type PackedQueue = Arc<std::sync::Mutex<Vec<(u64, usize, Arc<Vec<u32>>, Box<[u8]>)>>>;

/// The state of a tile before the current stroke.
#[derive(Clone)]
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
    pub(super) data: Option<PatchPixels>,
    /// The tile's source revision (`RenderMeta::own`) with them in, which it then has again: who
    /// still holds that one needs nothing of it. (`finish_stroke_with` fills it in.)
    pub(super) own: u64,
}

/// The pixels one tile changed in an undo / redo: the canvas rectangle that holds them and a
/// one-byte-per-pixel mask over it (1 = this pixel differs from before); None = all of them
/// (past the comparison's budget, a step over a huge area is not compared).
pub struct Change {
    pub r: IRect,
    pub mask: Option<Vec<u8>>,
}

pub(super) struct Entry {
    /// Content id *after* this entry. A selection-only entry has the id of the entry below it.
    pub(super) id: u64,
    pub(super) patches: Vec<Patch>,
    /// The selection this entry swaps in (`None` = the entry doesn't touch the selection).
    pub(super) sel: Option<Box<Selection>>,
    pub(super) bytes: usize,
    /// The step is this map of every pixel it changed, and swapping it the next time (undo or
    /// redo) is this other one; None: known only by its pixels.
    pub(super) map: Option<MapStep>,
}

/// A step that is a `PixelMap` (see `Entry::map`).
#[derive(Clone, Copy)]
pub(super) struct MapStep {
    /// Doing it (redo), and undoing it when that is a map too.
    pub(super) forth: PixelMap,
    pub(super) back: Option<PixelMap>,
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
        self.owns.clear();
        self.owns.extend(self.render.iter().map(|m| m.own));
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
        self.tile_for_write_unmarked(idx, local)
    }

    /// `tile_for_write` without marking the render bookkeeping (the caller does, exactly).
    pub(super) fn tile_for_write_unmarked(&mut self, idx: usize, local: IRect) -> &mut Tile {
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

    /// Finishes the stroke. Returns true if it changed any pixel (a history entry was made).
    pub fn end_stroke(&mut self) -> bool {
        self.finish_stroke(None)
    }

    /// `end_stroke`, and the same history entry also swaps the selection with `sel` (the
    /// selection as it was before the stroke). Even a stroke that changed no pixel is a step then.
    pub(super) fn finish_stroke(&mut self, sel: Option<Box<Selection>>) -> bool {
        self.finish_stroke_with(sel, None)
    }

    /// `finish_stroke`, with the stroke's patches already worked out (`TileWrites::end_stroke`,
    /// off this thread) when `given` is some.
    pub(super) fn finish_stroke_with(&mut self, sel: Option<Box<Selection>>, given: Option<Vec<Patch>>) -> bool {
        let _part = inku_diag::part("history: what a step changed");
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
        let mut patches: Vec<Patch> = if let Some(given) = given {
            given
        } else {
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
        patches.iter_mut().for_each(|p| p.own = self.owns[p.tile]);
        drop_later(saved);
        let changed: Vec<(usize, IRect)> = patches.iter().map(|p| (p.tile, p.r)).collect();
        let id = self.next_id;
        self.next_id += 1;
        self.push_entry(id, patches, sel);
        self.share_uniform_later(&changed);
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
            self.mark_unwritten(idx, touch);
        }
    }

    /// The open stroke's writes to tile `idx`, inside `touch`, are taken back: its pictures are
    /// new again (only what the stroke wrote changes back), the tile itself is what it was.
    pub(super) fn mark_unwritten(&mut self, idx: usize, touch: IRect) {
        mark_render(&mut self.render, self.tw, self.th, idx, touch);
        self.render[idx].own = self.owns[idx];
    }

    /// Appends a history entry (a new action invalidates the redo branch) and trims the oldest
    /// ones if the history got too long or too big. What is still being packed does not count yet,
    /// nor does this entry, which is kept anyway: a whole huge layer recoloured is more than the
    /// budget for a second, and cost every step before it.
    pub(super) fn push_entry(&mut self, id: u64, patches: Vec<Patch>, sel: Option<Box<Selection>>) {
        // (Read before what is packed is taken in: too much at worst, never too little.)
        let packing = self.packing.load(AtomicOrdering::Relaxed);
        self.take_packed();
        self.take_uniform();
        let bytes: usize = patches.iter().map(Patch::bytes).sum::<usize>()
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
        // (What is given up is freed off this thread: see `drop_later`.)
        let mut dropped: Vec<Entry> = std::mem::take(&mut self.redo);
        self.pushes += 1;
        self.undo.push_back(Entry { id, patches, sel, bytes, map: None });
        self.undo_bytes += bytes;
        self.pack_patches(id);
        while self.undo.len() > MAX_UNDO_STEPS
            || (self.undo_bytes > MAX_UNDO_BYTES + bytes + packing && self.undo.len() > 1)
        {
            if let Some(old) = self.undo.pop_front() {
                self.undo_bytes -= old.bytes;
                self.floor_id = old.id;
                self.trimmed = true;
                dropped.push(old);
            }
        }
        drop_later(dropped);
    }

    pub fn undo(&mut self) -> bool {
        if self.in_stroke {
            return false;
        }
        self.take_packed();
        self.take_uniform();
        let Some(mut e) = self.undo.pop_back() else { return false };
        self.undo_bytes -= e.bytes;
        let (map, next) = e.map.map_or((None, None), |m| (m.back, Some(m.forth)));
        self.swap(&mut e, map, next);
        let id = e.id;
        self.redo.push(e);
        self.pack_patches(id);
        true
    }

    pub fn redo(&mut self) -> bool {
        if self.in_stroke {
            return false;
        }
        self.take_packed();
        self.take_uniform();
        let Some(mut e) = self.redo.pop() else { return false };
        let (map, next) = e.map.map_or((None, None), |m| (Some(m.forth), m.back));
        self.swap(&mut e, map, next);
        self.undo_bytes += e.bytes;
        let id = e.id;
        self.undo.push_back(e);
        self.pack_patches(id);
        true
    }

    /// Where tile `idx` starts on the canvas.
    fn tile_origin(&self, idx: usize) -> (i32, i32) {
        (idx as i32 % self.tw * TILE, idx as i32 / self.tw * TILE)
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
    /// current one (before <-> after). `map`: what that does to every pixel, if it is a map;
    /// `next`: what swapping it back will do.
    ///
    /// Which pixels really change is remembered (`changes`), so the canvas can glow on exactly
    /// those and not on the whole bounding box of a stroke. That comparison has a budget: a step
    /// over a huge area reports its remaining tiles as fully changed instead of reading every
    /// pixel. A tile at a time on all cores, from packed to swapped: it stays in the core's cache.
    pub(super) fn swap(&mut self, e: &mut Entry, map: Option<PixelMap>, next: Option<PixelMap>) {
        let _part = inku_diag::part("undo: swap the pixels");
        let mut budget: i64 = 16_000_000; // pixels compared
        let origins: Vec<(i32, i32)> = e.patches.iter().map(|p| self.tile_origin(p.tile)).collect();
        // (`end_stroke` sorts patches by tile, so one walk over the grid finds every tile.)
        let mut tiles = self.tiles.iter_mut().enumerate();
        let (w, h) = (self.w, self.h);
        let mut work: Vec<_> = e
            .patches
            .iter_mut()
            .zip(origins)
            .map(|(p, (ox, oy))| {
                let slot = tiles.by_ref().find(|(i, _)| *i == p.tile).map(|(_, s)| s);
                // (A tile left blank by its last step was dropped: it comes back blank.)
                let tile = slot.expect("patched tile is on the grid").get_or_insert_with(|| Box::new(Tile::of(tile::shared_uniform(0))));
                // (Only the part on the canvas is looked at: an edge tile reaches past it.)
                let r = IRect { x0: p.r.x0, y0: p.r.y0, x1: p.r.x1.min(w - ox), y1: p.r.y1.min(h - oy) };
                let compared = budget > 0;
                budget -= i64::from((r.x1 - r.x0).max(0)) * i64::from((r.y1 - r.y0).max(0));
                (&mut tile.pix, p, r, (ox, oy), compared, None)
            })
            .collect();
        let step = |(pix, p, r, at, compared, change): &mut (&mut Arc<Vec<u32>>, &mut Patch, IRect, (i32, i32), bool, Option<Change>)| {
            p.unpack();
            if r.x1 > r.x0 && r.y1 > r.y0 {
                *change = if *compared {
                    change_of(pix, p, *r, *at)
                } else {
                    Some(Change { r: IRect { x0: r.x0 + at.0, y0: r.y0 + at.1, x1: r.x1 + at.0, y1: r.y1 + at.1 }, mask: None })
                };
            }
            swap_tile(pix, p, next);
        };
        if work.len() >= PARALLEL_MIN_ITEMS { par_each(&mut work, step) } else { work.iter_mut().for_each(step) }
        self.changed = work.into_iter().filter_map(|(.., change)| change).collect();
        let mut bytes = 0;
        for p in &mut e.patches {
            bytes += p.bytes();
            let was = self.render[p.tile].own;
            mark_render(&mut self.render, self.tw, self.th, p.tile, p.r);
            let meta = &mut self.render[p.tile];
            meta.own = std::mem::replace(&mut p.own, was);
            meta.from = map.map(|map| (was, map));
        }
        self.maps += u64::from(map.is_some());
        self.share_uniform_later(&e.patches.iter().map(|p| (p.tile, p.r)).collect::<Vec<_>>());
        if let Some(s) = e.sel.as_mut() {
            self.sel.swap_content(s);
            bytes += s.approx_bytes();
        }
        e.bytes = bytes; // undo/redo can change how much a patch (or snapshot) needs
    }
}

impl Doc {
    /// Packs the raw patches of history entry `id` on the low-priority pool (see
    /// `compute::spawn_background`): the drawing never waits for it, and until the packed bytes
    /// are taken in (`take_packed`, at the next history step) the raw pixels stay in use.
    pub(super) fn pack_patches(&mut self, id: u64) {
        let _part = inku_diag::part("history: hand over to pack");
        let Some(e) = self.undo.iter().rev().chain(self.redo.iter().rev()).find(|e| e.id == id && !e.patches.is_empty()) else { return };
        let raw: Vec<(usize, Arc<Vec<u32>>)> = e
            .patches
            .iter()
            .filter_map(|p| match &p.data {
                Some(PatchPixels::Raw(d)) => Some((p.tile, d.clone())),
                _ => None,
            })
            .collect();
        if raw.is_empty() {
            return;
        }
        let (queue, packing) = (self.packed.clone(), self.packing.clone());
        packing.fetch_add(raw.iter().map(|(_, px)| px.len() * 4).sum(), AtomicOrdering::Relaxed);
        inku_core::compute::spawn_background(move || {
            for (tile, px) in raw {
                let bytes = as_bytes(&px);
                let size = bytes.len();
                if let Ok(packed) = zstd::bulk::compress(bytes, PACK_LEVEL) && packed.len() <= size - size / PACK_MIN_SAVING {
                    queue.lock().unwrap_or_else(|e| e.into_inner()).push((id, tile, px, packed.into_boxed_slice()));
                }
                packing.fetch_sub(size, AtomicOrdering::Relaxed);
            }
        });
    }

    /// Takes in the patches background jobs packed: each replaces its raw pixels if the patch
    /// still holds exactly those (an undo or redo since then swapped others in).
    pub(super) fn take_packed(&mut self) {
        let _part = inku_diag::part("history: take in packed steps");
        let done = std::mem::take(&mut *self.packed.lock().unwrap_or_else(|e| e.into_inner()));
        // (The raw pixels given up are freed off this thread: see `drop_later`.)
        let mut garbage: Vec<Arc<Vec<u32>>> = Vec::with_capacity(done.len() * 2);
        for (id, tile, px, packed) in done {
            garbage.push(px.clone());
            let in_undo = self.undo.iter().any(|e| e.id == id && !e.patches.is_empty());
            let entry = self.undo.iter_mut().rev().chain(self.redo.iter_mut().rev()).find(|e| e.id == id && !e.patches.is_empty());
            let Some(entry) = entry else { continue };
            let Ok(k) = entry.patches.binary_search_by_key(&tile, |p| p.tile) else { continue };
            let patch = &mut entry.patches[k];
            let same = matches!(&patch.data, Some(PatchPixels::Raw(d)) if Arc::ptr_eq(d, &px));
            if !same {
                continue;
            }
            let before = patch.bytes();
            if let Some(PatchPixels::Raw(raw)) = patch.data.replace(PatchPixels::Packed(packed)) {
                garbage.push(raw);
            }
            let saved = before - patch.bytes();
            entry.bytes -= saved;
            if in_undo {
                self.undo_bytes -= saved;
            }
        }
        drop_later(garbage);
    }
}
