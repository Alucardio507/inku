//! The tiles a layer is made of: their pixels, the render bookkeeping the canvas reads, and
//! the padded window (with its neighbours' borders) a tile is uploaded through, and one-colour
//! tiles sharing one allocation (blank ones dropped).

use super::*;

pub(super) struct Tile {
    /// Immutable shared tile storage (TILE x TILE, no border). Snapshots clone this Arc; an
    /// edit uses copy-on-write. Pixels are premultiplied RGBA in native-endian u32 words.
    pub(super) pix: Arc<Vec<u32>>,
    /// What the tile looked like before the current stroke touched it (for undo).
    pub(super) backup: Backup,
    /// Bounding box written during the current stroke, in tile coordinates.
    pub(super) touch: IRect,
}

impl Tile {
    pub(super) fn from_pixels(pix: Vec<u32>) -> Self {
        debug_assert_eq!(pix.len(), TILE_PIX);
        Tile { pix: Arc::new(pix), backup: Backup::None, touch: IRect::EMPTY }
    }
    pub(super) fn blank() -> Self {
        Self::from_pixels(vec![0; TILE_PIX])
    }
}

/// The colour of a tile that holds one colour everywhere (`None` if it holds several).
/// `changed`: where it was just painted (tile coordinates; `IRect::EMPTY` if unknown), looked at
/// first: a stroke's own box nearly always holds several colours, so it is rejected there in
/// a row or two instead of a scan of the whole tile.
pub(super) fn uniform_colour(pix: &[u32], changed: IRect) -> Option<u32> {
    let first = *pix.first()?;
    if pix.len() == TILE_PIX && changed.x1 > changed.x0 && changed.y1 > changed.y0 {
        let (x0, x1) = (changed.x0.clamp(0, TILE) as usize, changed.x1.clamp(0, TILE) as usize);
        for y in changed.y0.clamp(0, TILE)..changed.y1.clamp(0, TILE) {
            let row = y as usize * TILE as usize;
            if pix[row + x0..row + x1].iter().fold(0, |acc, &p| acc | (p ^ first)) != 0 {
                return None;
            }
        }
    }
    // A grid of 16 x 16 pixels first: a tile with anything drawn on it differs there nearly
    // always, so the whole scan below runs almost only for tiles that are uniform.
    if pix.len() == TILE_PIX {
        let t = TILE as usize;
        let grid = (8..t).step_by(16).flat_map(|y| (8..t).step_by(16).map(move |x| y * t + x));
        if grid.into_iter().any(|i| pix[i] != first) {
            return None;
        }
    }
    // Whole 16-pixel blocks compared at once vectorise well and stop at the first difference.
    let (blocks, rest) = pix.as_chunks::<16>();
    for block in blocks {
        if block.iter().fold(0, |acc, &p| acc | (p ^ first)) != 0 {
            return None;
        }
    }
    rest.iter().all(|&p| p == first).then_some(first)
}

/// The one allocation every tile of a single colour shares (paper, flat fills): a 16384 px
/// white page then costs 256 KiB instead of 1 GiB. Writing to such a tile copies it first
/// (`Arc::make_mut`), as for any shared tile. Kept while some tile holds it.
pub(super) fn shared_uniform(colour: u32) -> Arc<Vec<u32>> {
    shared_registry(|shared| {
        if let Some(pix) = shared.iter().find(|(c, _)| *c == colour).and_then(|(_, w)| w.upgrade()) {
            return pix;
        }
        shared.retain(|(c, w)| *c != colour && w.strong_count() > 0);
        let pix = Arc::new(vec![colour; TILE_PIX]);
        shared.push((colour, Arc::downgrade(&pix)));
        pix
    })
}

/// The addresses of every shared one-colour allocation alive (see `shared_uniform`).
pub(super) fn shared_addresses() -> Vec<*const Vec<u32>> {
    shared_registry(|shared| shared.iter().filter(|(_, w)| w.strong_count() > 0).map(|(_, w)| w.as_ptr()).collect())
}

/// The shared one-colour allocations (colour, a weak handle), locked for `f`.
fn shared_registry<R>(f: impl FnOnce(&mut Vec<(u32, std::sync::Weak<Vec<u32>>)>) -> R) -> R {
    use std::sync::{Mutex, Weak};
    static SHARED: Mutex<Vec<(u32, Weak<Vec<u32>>)>> = Mutex::new(Vec::new());
    f(&mut SHARED.lock().unwrap_or_else(|e| e.into_inner()))
}

/// The colour of `pix` if it is the one shared allocation of a one-colour tile (see
/// `shared_uniform`); a tile that merely holds one colour in its own allocation is not found.
pub(super) fn shared_colour(pix: &Arc<Vec<u32>>) -> Option<u32> {
    let colour = *pix.first()?;
    if pix.len() != TILE_PIX {
        return None;
    }
    shared_registry(|shared| shared.iter().any(|(c, w)| *c == colour && std::ptr::eq(w.as_ptr(), Arc::as_ptr(pix)))).then_some(colour)
}

impl Doc {
    /// Tiles that hold one colour everywhere, of `idxs` (each with where it was just changed,
    /// `IRect::EMPTY` if unknown; see `uniform_colour`): a blank one is dropped (a missing tile is
    /// blank), any other shares one allocation per colour (`shared_uniform`). Their pixels do
    /// not change. Only between strokes (a tile with an undo copy is left alone). The memory
    /// given up is freed off this thread.
    pub(super) fn share_uniform(&mut self, idxs: &[(usize, IRect)]) {
        let colours: Vec<Option<u32>> = {
            let tiles = &self.tiles;
            let check = |&(i, changed): &(usize, IRect)| {
                let tile = tiles[i].as_deref()?;
                if !matches!(tile.backup, history::Backup::None) {
                    return None;
                }
                uniform_colour(&tile.pix, changed)
            };
            if idxs.len() >= PARALLEL_MIN_ITEMS { par_map(idxs, check) } else { idxs.iter().map(check).collect() }
        };
        let mut garbage: Vec<Arc<Vec<u32>>> = Vec::new();
        for (&(i, _), colour) in idxs.iter().zip(colours) {
            match colour {
                None => {}
                Some(0) => {
                    if let Some(tile) = self.tiles[i].take() {
                        garbage.push(tile.pix);
                    }
                }
                Some(c) => {
                    let tile = self.tiles[i].as_mut().expect("a uniform tile exists");
                    let shared = shared_uniform(c);
                    if !Arc::ptr_eq(&tile.pix, &shared) {
                        garbage.push(std::mem::replace(&mut tile.pix, shared));
                    }
                }
            }
        }
        drop_later(garbage);
    }
    /// `share_uniform` off this thread, for tiles just changed (a whole tile under a big brush is
    /// one colour, and finding out reads all of it: ~4 µs a tile, too much for pen-up). The job
    /// holds the pixels only weakly, so a stroke starting meanwhile never copies a tile for it;
    /// its findings are taken in by `take_uniform` if the tile has not changed since.
    pub(super) fn share_uniform_later(&self, idxs: &[(usize, IRect)]) {
        let jobs: Vec<(usize, std::sync::Weak<Vec<u32>>, u64, IRect)> = idxs
            .iter()
            .filter_map(|&(i, changed)| {
                let tile = self.tiles.get(i)?.as_deref()?;
                matches!(tile.backup, history::Backup::None)
                    .then(|| (i, Arc::downgrade(&tile.pix), self.render[i].revision, changed))
            })
            .collect();
        if jobs.is_empty() {
            return;
        }
        let queue = self.uniform.clone();
        inku_core::compute::spawn_background(move || {
            let found: Vec<(usize, std::sync::Weak<Vec<u32>>, u64, u32)> = jobs
                .into_iter()
                .filter_map(|(i, weak, revision, changed)| {
                    let colour = uniform_colour(&weak.upgrade()?, changed)?;
                    Some((i, weak, revision, colour))
                })
                .collect();
            if !found.is_empty() {
                queue.lock().unwrap_or_else(|e| e.into_inner()).extend(found);
            }
        });
    }

    /// Takes in what `share_uniform_later` found, for tiles still exactly as it saw them (the
    /// same pixels, the same render revision). Only between strokes, and only where a history
    /// step is made (stroke end, undo, redo): a tile's allocation is its identity to a preview
    /// base taken since (`preview`), so it must not change under one.
    pub(super) fn take_uniform(&mut self) {
        if self.in_stroke {
            return;
        }
        let found = std::mem::take(&mut *self.uniform.lock().unwrap_or_else(|e| e.into_inner()));
        if found.is_empty() {
            return;
        }
        // (Runs of one colour: the shared allocation looked up once.)
        let mut last: Option<(u32, Arc<Vec<u32>>)> = None;
        let mut garbage: Vec<Arc<Vec<u32>>> = Vec::new();
        for (i, weak, revision, colour) in found {
            let same = self.render.get(i).is_some_and(|m| m.revision == revision)
                && self.tiles[i].as_deref().is_some_and(|t| {
                    matches!(t.backup, history::Backup::None) && std::ptr::eq(Arc::as_ptr(&t.pix), weak.as_ptr())
                });
            if !same {
                continue;
            }
            if colour == 0 {
                if let Some(tile) = self.tiles[i].take() {
                    garbage.push(tile.pix);
                }
            } else if let Some(tile) = self.tiles[i].as_mut() {
                let shared = match last.as_ref().filter(|(c, _)| *c == colour) {
                    Some((_, shared)) => shared.clone(),
                    None => last.insert((colour, shared_uniform(colour))).1.clone(),
                };
                if !Arc::ptr_eq(&tile.pix, &shared) {
                    garbage.push(std::mem::replace(&mut tile.pix, shared));
                }
            }
        }
        drop_later(garbage);
    }
}

/// Drops `garbage` on a background thread: freeing many tile-sized buffers (each its own
/// mapping) costs the UI thread tens of microseconds apiece.
pub(super) fn drop_later<T: Send + 'static>(garbage: Vec<T>) {
    if !garbage.is_empty() {
        inku_core::compute::spawn_background(move || drop(garbage));
    }
}

/// What the renderer needs to know about one grid cell's *picture*: the tile with a GUTTER-wide
/// border of its neighbours' pixels (BUF x BUF, see `TileWindow`). Kept for every cell, so a
/// missing tile whose border shows a neighbour's pixels still has a picture.
#[derive(Clone, Copy)]
pub(super) struct RenderMeta {
    /// Changes whenever any pixel of the picture does (0 = the picture is blank and was never
    /// anything else: nothing to draw).
    pub(super) revision: u64,
    /// Union of picture coordinates (0..BUF) changed since the renderer last took it.
    /// EMPTY means the region is unknown or a whole-picture update is required.
    pub(super) damage: IRect,
    /// Changes whenever a pixel of the tile itself does (not its border: a neighbour's edit
    /// leaves it): the revision of the tile as a layer source. 0 = never had any pixels.
    pub(super) own: u64,
    /// The tile at `own` is this map of what it was at that source revision (a whole-layer
    /// invert or recolour, its undo): who holds that one can work this one out (`LayerStack::tile_map`).
    pub(super) from: Option<(u64, PixelMap)>,
}

impl RenderMeta {
    pub(super) const NONE: RenderMeta = RenderMeta { revision: 0, damage: IRect::EMPTY, own: 0, from: None };
}

/// Record that tile `idx` changed inside `local` (tile coordinates): its own picture and every
/// neighbour's whose border shows those pixels get a new revision and the damage.
pub(super) fn mark_render(render: &mut [RenderMeta], tw: i32, th: i32, idx: usize, local: IRect) {
    if local.x1 <= local.x0 || local.y1 <= local.y0 {
        return;
    }
    mark_render_as(render, tw, th, idx, local, bump_pixel_gen());
}

/// `mark_render` with a given revision (one for many marks at once).
pub(super) fn mark_render_as(render: &mut [RenderMeta], tw: i32, th: i32, idx: usize, local: IRect, revision: u64) {
    render_marks(tw, th, idx, local, |picture, r, own| {
        let m = &mut render[picture];
        m.revision = revision;
        m.damage = m.damage.union(r);
        if own {
            m.own = revision;
            m.from = None;
        }
    });
}

/// The pictures a change of tile `idx` inside `local` shows in: `mark(picture, the damage in
/// it, whether it is the tile's own)`, its own and every neighbour's whose border shows it.
pub(super) fn render_marks(tw: i32, th: i32, idx: usize, local: IRect, mut mark: impl FnMut(usize, IRect, bool)) {
    if local.x1 <= local.x0 || local.y1 <= local.y0 {
        return;
    }
    let (tx, ty) = (idx as i32 % tw, idx as i32 / tw);
    let (cx0, cy0) = (tx * TILE + local.x0, ty * TILE + local.y0);
    let (cx1, cy1) = (tx * TILE + local.x1, ty * TILE + local.y1);
    for ny in fdiv(cy0 - GUTTER, TILE).max(0).max(ty - 1)..=fdiv(cy1 - 1 + GUTTER, TILE).min(th - 1).min(ty + 1) {
        let oy = ny * TILE - GUTTER;
        for nx in fdiv(cx0 - GUTTER, TILE).max(0).max(tx - 1)..=fdiv(cx1 - 1 + GUTTER, TILE).min(tw - 1).min(tx + 1) {
            let ox = nx * TILE - GUTTER;
            let r = IRect { x0: (cx0 - ox).max(0), y0: (cy0 - oy).max(0), x1: (cx1 - ox).min(BUF), y1: (cy1 - oy).min(BUF) };
            if r.x1 <= r.x0 || r.y1 <= r.y0 {
                continue;
            }
            mark((ny * tw + nx) as usize, r, (nx, ny) == (tx, ty));
        }
    }
}

/// Fresh render bookkeeping for a whole grid of tiles (a document built from pixels): every
/// tile's picture is new, and so is a missing tile's whose border shows non-blank pixels of a
/// neighbour.
pub(super) fn fresh_render(tiles: &[Option<Box<Tile>>], tw: i32, th: i32) -> Vec<RenderMeta> {
    let cells: Vec<usize> = (0..tiles.len()).collect();
    par_map(&cells, |&i| {
        let (tx, ty) = (i as i32 % tw, i as i32 / tw);
        let shows = tiles[i].is_some() || {
            let mut any = false;
            'n: for ny in (ty - 1).max(0)..=(ty + 1).min(th - 1) {
                for nx in (tx - 1).max(0)..=(tx + 1).min(tw - 1) {
                    let Some(n) = tiles[(ny * tw + nx) as usize].as_ref() else { continue };
                    // The part of the neighbour inside this cell's border (tile coordinates).
                    let (x0, x1) = match nx - tx { -1 => (TILE - GUTTER, TILE), 0 => (0, TILE), _ => (0, GUTTER) };
                    let (y0, y1) = match ny - ty { -1 => (TILE - GUTTER, TILE), 0 => (0, TILE), _ => (0, GUTTER) };
                    for y in y0..y1 {
                        let row = (y * TILE) as usize;
                        if n.pix[row + x0 as usize..row + x1 as usize].iter().any(|&p| p != 0) {
                            any = true;
                            break 'n;
                        }
                    }
                }
            }
            any
        };
        if shows {
            let revision = bump_pixel_gen();
            RenderMeta { revision, damage: IRect::EMPTY, own: if tiles[i].is_some() { revision } else { 0 }, from: None }
        } else {
            RenderMeta::NONE
        }
    })
}

/// Where the picture of tile (`tx`, `ty`) of a `grid` of tiles on a canvas of `canvas` pixels
/// repeats the canvas's edge outward (picture coordinates, 0..BUF): every texel outside the
/// returned rectangle shows the nearest one inside it. Only the canvas's own edges count, so
/// the rectangle is the whole picture for a tile inside the grid. Outside-canvas storage is
/// transparent; the repeated edge keeps a filter from pulling a fringe in at the canvas border.
pub fn picture_clamp(tx: i32, ty: i32, grid: (i32, i32), canvas: (i32, i32)) -> IRect {
    let (tw, th) = grid;
    let (cw, ch) = canvas;
    IRect {
        x0: if tx == 0 { GUTTER } else { 0 },
        y0: if ty == 0 { GUTTER } else { 0 },
        x1: if tx == tw - 1 { GUTTER + (cw - tx * TILE).clamp(1, TILE) } else { BUF },
        y1: if ty == th - 1 { GUTTER + (ch - ty * TILE).clamp(1, TILE) } else { BUF },
    }
}

/// One tile's picture as the renderer draws it: the tile and its eight neighbours (shared
/// storage, nothing copied), from which `write_into` builds the BUF x BUF picture with the
/// GUTTER-wide border of neighbour pixels. Missing tiles (and what is off the grid) are blank.
#[derive(Clone)]
pub struct TileWindow {
    /// Row by row, (-1, -1) to (1, 1) around the tile.
    pub(super) parts: [Option<Arc<Vec<u32>>>; 9],
}

impl TileWindow {
    /// The ranges of one part: (picture start, tile start, length) along an axis, for a
    /// neighbour offset of -1, 0 or 1.
    pub(super) fn axis(d: usize) -> (i32, i32, i32) {
        match d {
            0 => (0, TILE - GUTTER, GUTTER),
            1 => (GUTTER, 0, TILE),
            _ => (GUTTER + TILE, 0, GUTTER),
        }
    }

    /// Every run of picture rectangle `r` (picture coordinates, inside 0..BUF), as laid out in
    /// an `r`-sized block (`r`'s width per row): `run(offset, pixels)` with the run's first
    /// pixel's offset in that block, and its pixels (`Ok`) or, where no tile is, its length
    /// (`Err`: blank). Lets a picture be built wherever it is needed (GPU upload memory) with
    /// no intermediate copy.
    pub fn runs(&self, r: IRect, mut run: impl FnMut(usize, Result<&[u32], usize>)) {
        let w = (r.x1 - r.x0).max(0) as usize;
        debug_assert!(r.x0 >= 0 && r.y0 >= 0 && r.x1 <= BUF && r.y1 <= BUF);
        if w == 0 || r.y1 <= r.y0 {
            return;
        }
        for (k, part) in self.parts.iter().enumerate() {
            let ((bx, sx, len_x), (by, sy, len_y)) = (Self::axis(k % 3), Self::axis(k / 3));
            let (x0, x1) = (r.x0.max(bx), r.x1.min(bx + len_x));
            let (y0, y1) = (r.y0.max(by), r.y1.min(by + len_y));
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            let n = (x1 - x0) as usize;
            for y in y0..y1 {
                let dst = (y - r.y0) as usize * w + (x0 - r.x0) as usize;
                match part {
                    Some(p) => {
                        let src = ((y - by + sy) * TILE + x0 - bx + sx) as usize;
                        run(dst, Ok(&p[src..src + n]));
                    }
                    None => run(dst, Err(n)),
                }
            }
        }
    }

    /// Picture rectangle `r` (picture coordinates, inside 0..BUF) into `out`, `r`'s width per row.
    pub fn write_rect(&self, r: IRect, out: &mut [u32]) {
        self.runs(r, |at, run| match run {
            Ok(px) => out[at..at + px.len()].copy_from_slice(px),
            Err(n) => out[at..at + n].fill(0),
        });
    }

    /// The whole BUF x BUF picture into `out`.
    pub fn write_into(&self, out: &mut [u32]) {
        self.write_rect(IRect { x0: 0, y0: 0, x1: BUF, y1: BUF }, out);
    }

    /// The whole BUF x BUF picture.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = vec![0u32; (BUF * BUF) as usize];
        self.write_into(&mut out);
        out
    }
}

/// The smallest rectangle holding every non-blank pixel of one tile (canvas coordinates).
pub(super) fn tile_bounds(pix: &[u32], tx: i32, ty: i32, cw: i32, ch: i32) -> Option<IRect> {
    let (w, h) = (TILE.min(cw - tx * TILE).max(0), TILE.min(ch - ty * TILE).max(0));
    let mut b = IRect::EMPTY;
    for ly in 0..h {
        let start = (ly * TILE) as usize;
        let row = &pix[start..start + w as usize];
        let Some(first) = row.iter().position(|&v| v != 0) else { continue };
        let last = row.iter().rposition(|&v| v != 0).unwrap_or(first);
        let y = ty * TILE + ly;
        b = b.union(IRect { x0: tx * TILE + first as i32, y0: y, x1: tx * TILE + last as i32 + 1, y1: y + 1 });
    }
    (b.x1 > b.x0).then_some(b)
}

impl Doc {
    /// The picture of grid cell (tx, ty): it and its neighbours, shared (see `TileWindow`).
    pub(super) fn tile_window(&self, tx: i32, ty: i32) -> TileWindow {
        let part = |dx: i32, dy: i32| -> Option<Arc<Vec<u32>>> {
            let (x, y) = (tx + dx, ty + dy);
            if x < 0 || y < 0 || x >= self.tw || y >= self.th {
                return None;
            }
            self.tiles[(y * self.tw + x) as usize].as_ref().map(|t| t.pix.clone())
        };
        TileWindow { parts: std::array::from_fn(|k| part(k as i32 % 3 - 1, k as i32 / 3 - 1)) }
    }
}
