//! The document: a sparse grid of pixel tiles plus patch-based undo/redo.
//!
//! Tiles
//!   * TILE x TILE pixels, allocated on first write (blank areas cost nothing). The document
//!     stores only the tile's own pixels: nothing is duplicated, so a layer costs what its
//!     drawn tiles hold, and every whole-layer edit, undo copy and save moves only real pixels.
//!   * The renderer draws each tile's picture slightly larger than the tile and clips it to the
//!     tile rect, so Lanczos3 prefiltering and linear sampling near a tile edge read real
//!     neighbour pixels instead of clamping: no seams, at any zoom. Those pictures carry a
//!     GUTTER-pixel border copied from the neighbouring tiles when they are uploaded
//!     (`TileWindow`); only the renderer's copies (GPU atlas, GDK textures) hold it.
//!     (GUTTER = 64 leaves one complete output-texel safety gutter beyond the Lanczos3 support
//!     at 1/16 zoom.)
//!   * Render bookkeeping (`RenderMeta`: revision and damage of each tile's *bordered picture*)
//!     is kept for every grid cell, also for a missing tile whose border shows a neighbour's
//!     pixels: a write near a tile edge marks the neighbours' pictures as changed too.
//!   * Tile storage contains only authoritative pixel data plus renderer-neutral damage bounds.
//!     GDK textures and upload bytes live in a disposable cache outside this module; snapshots
//!     share tile allocations until a write.
//!
//! Undo / redo
//!   * While a stroke is drawn, the first write to a tile saves a copy of it (nothing at
//!     all for a tile the stroke itself creates: it was blank). When the stroke ends, each
//!     copy is cropped to the bounding box that actually changed and stored as a `Patch`
//!     (a patch of blank pixels stores no pixels). That diffing runs on all CPU cores.
//!   * Undo and redo are the same operation: swap the patch with the tile's pixels.
//!     Cost is proportional to what the stroke touched, never to the canvas size.
//!   * Selection changes (lasso, select all, select none) are history entries too, on the same
//!     timeline as the strokes, so Ctrl+Z walks back through both in the order they happened.
//!     Such an entry holds a snapshot of the selection the canvas is *not* showing; undo and
//!     redo swap it in, exactly like a patch. A selection is not part of the saved picture, so
//!     these entries keep the content id (`state_id`) unchanged: selecting never makes the
//!     drawing "unsaved".
//!   * Memory is bounded by MAX_UNDO_STEPS and MAX_UNDO_BYTES.
//!
//! Opacity
//!   * A translucent brush mixes each pixel from what the tile held *before the stroke* (the
//!     copy undo already keeps), never from what is there now. Painting a pixel again within
//!     the same stroke therefore gives the same result: a stroke has one even opacity and does
//!     not darken where it crosses itself (the way Procreate, Krita and Photoshop behave).
//!     Full opacity skips all of this and stays the plain fill it always was.

use crate::raster::IRect;
#[cfg(test)]
use crate::raster::hull_rows;
use crate::tool::{pixel, Ink};
use crate::select::Selection;
use crate::geometry::Xf;
use std::sync::Arc;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::ops::{Deref, DerefMut};

/// Counts every change to any tile's pixels (writes, undo and redo, aborted strokes, new tiles).
/// What is drawn from a copy of the pixels (see `LayerStack::sample_area`) can tell from it
/// whether its copy is stale, without comparing a single pixel.
static PIXEL_GEN: AtomicU64 = AtomicU64::new(0);
static DOCUMENT_GEN: AtomicU64 = AtomicU64::new(0);

fn next_document_id() -> u64 {
    DOCUMENT_GEN.fetch_add(1, AtomicOrdering::Relaxed).wrapping_add(1)
}

#[inline]
fn bump_pixel_gen() -> u64 {
    PIXEL_GEN.fetch_add(1, AtomicOrdering::Relaxed).wrapping_add(1)
}

pub const TILE: i32 = 256;
/// Pixels in one document tile (no border: see the module notes).
const TILE_PIX: usize = (TILE * TILE) as usize;
// The renderer's tile pictures: 256 + 2*64 = 384 = 24 * 2^4, so every mip level down to 1/16
// stays grid-aligned, with four output gutter texels at the smallest level (one linear-sampling
// texel plus Lanczos3 support).
pub const GUTTER: i32 = 64;
pub const BUF: i32 = TILE + 2 * GUTTER;

pub const MAX_UNDO_STEPS: usize = 1000;
pub const MAX_UNDO_BYTES: usize = 256 << 20;

/// Floor division (positive divisor).
fn fdiv(a: i32, b: i32) -> i32 {
    a.div_euclid(b)
}

use crate::compute::{par_chunks, par_each, par_map};
use crate::pixel_buffer::{AlphaMode, ColorSpace, PixelBuffer, PixelLayout};

const PARALLEL_MIN_PIXELS: usize = 1 << 20;
const PARALLEL_MIN_ITEMS: usize = 8;

/// One touched tile at the end of a stroke: what it was, where it was written, what it is now.
struct Diff<'a> {
    idx: usize,
    backup: &'a Backup,
    r: IRect,
    pix: &'a [u32],
}

/// The undo patch for a tile (None if the stroke left it unchanged).
fn diff_patch(d: &Diff) -> Option<Patch> {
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
            changed.then(|| Patch { tile: d.idx, r, data: None })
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
fn paint_run(pix: &mut [u32], backup: &Backup, range: std::ops::Range<usize>, ink: Ink) {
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
fn write_rows(pix: &mut [u32], backup: &Backup, l: IRect, ink: Ink) {
    for y in l.y0..l.y1 {
        let b = (y * TILE) as usize;
        paint_run(pix, backup, b + l.x0 as usize..b + l.x1 as usize, ink);
    }
}

pub(crate) fn as_bytes(p: &[u32]) -> &[u8] {
    // SAFETY: u32 -> u8 never violates alignment or validity; length is scaled by 4.
    unsafe { std::slice::from_raw_parts(p.as_ptr() as *const u8, p.len() * 4) }
}

/// Exchange a patch with the pixels it covers in one tile buffer (undo <-> redo).
fn swap_patch(pix: &mut [u32], p: &mut Patch) {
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

struct Tile {
    /// Immutable shared tile storage (TILE x TILE, no border). Snapshots clone this Arc; an
    /// edit uses copy-on-write. Pixels are premultiplied RGBA in native-endian u32 words.
    pix: Arc<Vec<u32>>,
    /// What the tile looked like before the current stroke touched it (for undo).
    backup: Backup,
    /// Bounding box written during the current stroke, in tile coordinates.
    touch: IRect,
}

impl Tile {
    fn from_pixels(pix: Vec<u32>) -> Self {
        debug_assert_eq!(pix.len(), TILE_PIX);
        Tile { pix: Arc::new(pix), backup: Backup::None, touch: IRect::EMPTY }
    }
    fn blank() -> Self {
        Self::from_pixels(vec![0; TILE_PIX])
    }
}

/// What the renderer needs to know about one grid cell's *picture*: the tile with a GUTTER-wide
/// border of its neighbours' pixels (BUF x BUF, see `TileWindow`). Kept for every cell, so a
/// missing tile whose border shows a neighbour's pixels still has a picture.
#[derive(Clone, Copy)]
struct RenderMeta {
    /// Changes whenever any pixel of the picture does (0 = the picture is blank and was never
    /// anything else: nothing to draw).
    revision: u64,
    /// Union of picture coordinates (0..BUF) changed since the renderer last took it.
    /// EMPTY means the region is unknown or a whole-picture update is required.
    damage: IRect,
}

impl RenderMeta {
    const NONE: RenderMeta = RenderMeta { revision: 0, damage: IRect::EMPTY };
}

/// Record that tile `idx` changed inside `local` (tile coordinates): its own picture and every
/// neighbour's whose border shows those pixels get a new revision and the damage.
fn mark_render(render: &mut [RenderMeta], tw: i32, th: i32, idx: usize, local: IRect) {
    if local.x1 <= local.x0 || local.y1 <= local.y0 {
        return;
    }
    let revision = bump_pixel_gen();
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
            let m = &mut render[(ny * tw + nx) as usize];
            m.revision = revision;
            m.damage = m.damage.union(r);
        }
    }
}

/// Fresh render bookkeeping for a whole grid of tiles (a document built from pixels): every
/// tile's picture is new, and so is a missing tile's whose border shows non-blank pixels of a
/// neighbour.
fn fresh_render(tiles: &[Option<Box<Tile>>], tw: i32, th: i32) -> Vec<RenderMeta> {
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
        if shows { RenderMeta { revision: bump_pixel_gen(), damage: IRect::EMPTY } } else { RenderMeta::NONE }
    })
}

/// One tile's picture as the renderer draws it: the tile and its eight neighbours (shared
/// storage, nothing copied), from which `write_into` builds the BUF x BUF picture with the
/// GUTTER-wide border of neighbour pixels. Missing tiles (and what is off the grid) are blank.
#[derive(Clone)]
pub struct TileWindow {
    /// Row by row, (-1, -1) to (1, 1) around the tile.
    parts: [Option<Arc<Vec<u32>>>; 9],
}

impl TileWindow {
    /// The ranges of one part: (picture start, tile start, length) along an axis, for a
    /// neighbour offset of -1, 0 or 1.
    fn axis(d: usize) -> (i32, i32, i32) {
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

/// One horizontal run of pixels: (row y, x start, x end exclusive), canvas coordinates.
type Span = (i32, i32, i32);

/// The state of a tile before the current stroke.
enum Backup {
    /// Not touched by this stroke (yet).
    None,
    /// The stroke created the tile: it was entirely blank, so there is nothing to copy.
    Blank,
    /// The tile's pixels before the stroke. Shared: it may be the very allocation the tile had
    /// (the first write then copies it, `Arc::make_mut`), or an effect preview's original tile.
    Copy(Arc<Vec<u32>>),
}

struct Patch {
    tile: usize,
    r: IRect, // buffer coordinates
    /// The pixels of `r` to swap in; `None` = all blank (costs no memory).
    data: Option<Vec<u32>>,
}

/// The pixels one tile changed in an undo / redo: the canvas rectangle that holds them and a
/// one-byte-per-pixel mask over it (1 = this pixel differs from before).
pub struct Change {
    pub r: IRect,
    pub mask: Vec<u8>,
}

struct Entry {
    /// Content id *after* this entry. A selection-only entry has the id of the entry below it.
    id: u64,
    patches: Vec<Patch>,
    /// The selection this entry swaps in (`None` = the entry doesn't touch the selection).
    sel: Option<Box<Selection>>,
    bytes: usize,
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

/// Why nothing was picked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiftError {
    /// Nothing is drawn (and nothing is selected).
    Empty,
    TooLarge,
}

/// More pixels than this are not picked up (the floating bitmap is stored densely, 4 bytes each).
/// This is the largest canvas there can be (16384 x 16384); what really limits a lift is the
/// free-memory check in `lift`.
const MAX_LIFT_PIXELS: i64 = 16384 * 16384;

/// Copies canvas row `y`, columns `x0 .. x0 + out.len()`, out of the tile grid in one slice copy
/// per tile. `out` must already be blank (empty tiles are skipped); the span must lie on the canvas.
fn copy_row_from_tiles(tiles: &[Option<Box<Tile>>], tw: i32, y: i32, x0: i32, out: &mut [u32]) {
    let x1 = x0 + out.len() as i32;
    let ty = y / TILE;
    let mut x = x0;
    while x < x1 {
        let tx = x / TILE;
        let end = ((tx + 1) * TILE).min(x1);
        if let Some(tile) = &tiles[(ty * tw + tx) as usize] {
            let src = ((y - ty * TILE) * TILE + (x - tx * TILE)) as usize;
            let len = (end - x) as usize;
            out[(x - x0) as usize..(end - x0) as usize].copy_from_slice(&tile.pix[src..src + len]);
        }
        x = end;
    }
}

/// The pixels a transform picked up. The canvas no longer holds them: they come back through
/// `Doc::commit_lifted` (or `Doc::abort_stroke`).
pub struct Lifted {
    /// Where they were (canvas coordinates).
    pub bounds: IRect,
    /// `bounds` wide and tall, premultiplied; blank wherever nothing was picked up.
    pub pix: Vec<u32>,
    pub what: Source,
    /// The selection's outlines (canvas coordinates) to carry along; `None` = no selection.
    pub shapes: Option<Vec<Vec<(f32, f32)>>>,
    /// The selection as it was, for the one history step this makes (`None` = there was none).
    before: Option<Box<Selection>>,
}

impl Lifted {
    pub fn size(&self) -> (i32, i32) {
        (self.bounds.x1 - self.bounds.x0, self.bounds.y1 - self.bounds.y0)
    }

    /// The same pixels (and selection outline, relative to their corner) as a clipboard entry.
    pub fn to_clip(&self) -> Clip {
        let (w, h) = self.size();
        let (ox, oy) = (self.bounds.x0 as f32, self.bounds.y0 as f32);
        let shapes = self
            .shapes
            .as_ref()
            .map(|all| all.iter().map(|poly| poly.iter().map(|&(x, y)| (x - ox, y - oy)).collect()).collect());
        Clip { x: self.bounds.x0, y: self.bounds.y0, w, h, pix: self.pix.clone(), shapes }
    }
}

/// What Ctrl+C / Ctrl+X keep: a picture, and the outline of the selection it came from
/// (relative to its top-left corner; `None` if nothing was selected).
#[derive(Clone)]
pub struct Clip {
    /// Where the picture was on the canvas (a paste goes back to the same place).
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
    pub pix: Vec<u32>,
    pub shapes: Option<Vec<Vec<(f32, f32)>>>,
}

/// Premultiplied "source over destination" for one pixel.
#[inline]
fn over(src: u32, dst: u32) -> u32 {
    let s = src.to_ne_bytes();
    match s[3] {
        255 => src,
        0 => dst,
        sa => {
            let ia = 255 - sa as u32;
            let d = dst.to_ne_bytes();
            let c = |s: u8, d: u8| {
                let t = d as u32 * ia + 128;
                (s as u32 + ((t + (t >> 8)) >> 8)).min(255) as u8
            };
            u32::from_ne_bytes([c(s[0], d[0]), c(s[1], d[1]), c(s[2], d[2]), c(s[3], d[3])])
        }
    }
}

/// The smallest rectangle holding every non-blank pixel of one tile (canvas coordinates).
fn tile_bounds(pix: &[u32], tx: i32, ty: i32, cw: i32, ch: i32) -> Option<IRect> {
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

/// Raw tile pixels, built off the main thread when opening a file.
pub struct DocData {
    pub w: i32,
    pub h: i32,
    tiles: Vec<Option<Vec<u32>>>,
}

impl DocData {
    /// A fully transparent layer (no tile costs anything until it is painted on).
    pub fn blank(w: i32, h: i32) -> DocData {
        let (tw, th) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
        DocData { w, h, tiles: (0..tw * th).map(|_| None).collect() }
    }
}

/// One layer as it goes into a file: its properties, and its pixels as straight-alpha RGBA8
/// (`None` when the layer is empty).
pub struct LayerExport {
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub opacity: f32,
    /// Straight-alpha RGBA8 pixels with explicit dimensions, stride and colour-space metadata.
    pub rgba: Option<PixelBuffer>,
}

/// Everything a save needs, copied out of the live document so a worker thread can have it:
/// the picture as it looks (straight-alpha RGBA8, transparency kept) and every layer.
pub struct Snapshot {
    pub w: u32,
    pub h: u32,
    /// Flattened straight-alpha RGBA8 buffer (transparency preserved).
    pub composite: PixelBuffer,
    /// Bottom to top.
    pub layers: Vec<LayerExport>,
    pub active: usize,
}

/// Immutable, revision-tagged document state suitable for handing to a background worker.
/// Cloning it only increments tile `Arc` counts and copies layer metadata; full-resolution
/// compositing and straight-alpha extraction happen in `prepare`, never on the GTK thread.
#[derive(Clone)]
pub struct SnapshotSource {
    w: u32,
    h: u32,
    active: usize,
    state_id: u64,
    document_id: u64,
    document_revision: u64,
    layers: Vec<LayerSnapshot>,
}

#[derive(Clone)]
struct LayerSnapshot {
    name: String,
    visible: bool,
    locked: bool,
    opacity: f64,
    tw: usize,
    tiles: Vec<Option<Arc<Vec<u32>>>>,
}

impl SnapshotSource {
    pub fn state_id(&self) -> u64 { self.state_id }
    pub fn document_id(&self) -> u64 { self.document_id }
    pub fn document_revision(&self) -> u64 { self.document_revision }
    pub fn dimensions(&self) -> (u32, u32) { (self.w, self.h) }
    pub fn layer_count(&self) -> usize { self.layers.len() }

    /// Materialise a save-ready `Snapshot` with every layer in memory at once. Real saves no
    /// longer use this (see `io::SaveInput`: one layer at a time); tests still do.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn prepare(self) -> Result<Snapshot, String> {
        let pixels = (self.w as usize)
            .checked_mul(self.h as usize)
            .ok_or_else(|| "document dimensions overflow address space".to_string())?;
        let nonempty_layers = self.layers.iter().filter(|layer| !snapshot_layer_is_blank(layer)).count();
        let layer_bytes = pixels.checked_mul(4)
            .and_then(|n| n.checked_mul(nonempty_layers))
            .ok_or_else(|| "layer export size overflows address space".to_string())?;
        let composite_bytes = pixels.checked_mul(4)
            .ok_or_else(|| "composite export size overflows address space".to_string())?;
        let estimated = layer_bytes.checked_add(composite_bytes)
            .ok_or_else(|| "snapshot memory estimate overflows address space".to_string())?;
        // The budget follows the memory the machine actually has free instead of a fixed 2 GiB:
        // a 16384x16384 canvas with two layers needs ~3 GiB to export, which a fixed cap refused
        // (the drawing could not be saved) while 17 GB were free. Half of what is available
        // leaves room for the encoder's own transient copies; never go below the old 2 GiB floor.
        // (Five eighths now: a 3-layer 16k canvas needs 4.0 GiB and was refused at a 3.9 GiB
        // budget with 8.5 GB free. The save's own conversion buffers are one layer at a time.)
        const MIN_SNAPSHOT_PREP_BYTES: usize = 2 * 1024 * 1024 * 1024;
        let max_snapshot_prep_bytes = available_memory_bytes()
            .map(|avail| (avail / 8 * 5) as usize)
            .unwrap_or(MIN_SNAPSHOT_PREP_BYTES)
            .max(MIN_SNAPSHOT_PREP_BYTES);
        if estimated > max_snapshot_prep_bytes {
            return Err(format!(
                "preparing this export needs about {:.1} GiB for composite and layer buffers; the safe preparation budget is {:.1} GiB",
                estimated as f64 / (1024.0 * 1024.0 * 1024.0),
                max_snapshot_prep_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            ));
        }

        let composite = snapshot_rgba_buffer(
            self.w,
            self.h,
            composite_snapshot_rgba(self.w, self.h, &self.layers)?,
        )?;
        let mut layers = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let rgba = if snapshot_layer_is_blank(layer) {
                None
            } else {
                Some(snapshot_rgba_buffer(
                    self.w,
                    self.h,
                    snapshot_layer_rgba(self.w, self.h, layer)?,
                )?)
            };
            layers.push(LayerExport {
                name: layer.name.clone(),
                visible: layer.visible,
                locked: layer.locked,
                opacity: layer.opacity as f32,
                rgba,
            });
        }
        Ok(Snapshot { w: self.w, h: self.h, composite, layers, active: self.active })
    }
}

/// The real save reads this directly: composite and layers are built one at a time on the worker.
impl crate::io::SaveInput for SnapshotSource {
    fn size(&self) -> (u32, u32) { (self.w, self.h) }
    fn active(&self) -> usize { self.active }
    fn layer_count(&self) -> usize { self.layers.len() }
    fn layer_props(&self, i: usize) -> (String, bool, bool, f32) {
        let l = &self.layers[i];
        (l.name.clone(), l.visible, l.locked, l.opacity as f32)
    }
    fn check(&self) -> Result<(), String> {
        if self.w == 0 || self.h == 0 || self.w > crate::io::MAX_DIM || self.h > crate::io::MAX_DIM {
            return Err(format!("image size {}x{} is not supported (maximum {}x{})", self.w, self.h, crate::io::MAX_DIM, crate::io::MAX_DIM));
        }
        if self.layers.is_empty() && self.active != 0 || !self.layers.is_empty() && self.active >= self.layers.len() {
            return Err("the selected layer index is outside the layer list".into());
        }
        if let Some(i) = self.layers.iter().position(|l| !l.opacity.is_finite() || !(0.0..=1.0).contains(&l.opacity)) {
            return Err(format!("layer {} has an invalid opacity", i + 1));
        }
        let estimated = crate::io::save_peak_bytes_estimate(self.w, self.h);
        const MIN_SNAPSHOT_PREP_BYTES: usize = 2 * 1024 * 1024 * 1024;
        let avail = available_memory_bytes();
        let budget = avail
            .map(|a| (a / 8 * 5) as usize)
            .unwrap_or(MIN_SNAPSHOT_PREP_BYTES)
            .max(MIN_SNAPSHOT_PREP_BYTES);
        if estimated > budget {
            const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
            return Err(format!(
                "saving this canvas needs about {:.1} GiB of working memory (one layer at a time); the safe budget is {:.1} GiB with {:.1} GiB free. Close other programs, or merge or delete layers, and try again",
                estimated as f64 / GIB,
                budget as f64 / GIB,
                avail.unwrap_or(0) as f64 / GIB,
            ));
        }
        Ok(())
    }
    fn composite(&self) -> Result<std::borrow::Cow<'_, [u8]>, String> {
        composite_snapshot_rgba(self.w, self.h, &self.layers).map(std::borrow::Cow::Owned)
    }
    fn layer_rgba(&self, i: usize) -> Result<Option<std::borrow::Cow<'_, [u8]>>, String> {
        let layer = &self.layers[i];
        if snapshot_layer_is_blank(layer) {
            return Ok(None);
        }
        snapshot_layer_rgba(self.w, self.h, layer).map(|v| Some(std::borrow::Cow::Owned(v)))
    }
}

/// Memory the OS says is available right now (Linux `MemAvailable`), in bytes.
fn available_memory_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

fn snapshot_rgba_buffer(w: u32, h: u32, data: Vec<u8>) -> Result<PixelBuffer, String> {
    let stride = usize::try_from(w)
        .ok()
        .and_then(|width| width.checked_mul(4))
        .ok_or_else(|| "RGBA row size overflows address space".to_string())?;
    PixelBuffer::from_u8(w, h, stride, PixelLayout::Rgba8, AlphaMode::Straight, ColorSpace::Unspecified, data)
}

fn zeroed_bytes(len: usize, purpose: &str) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len)
        .map_err(|_| format!("not enough memory to allocate {purpose} ({} bytes)", len))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

fn snapshot_layer_is_blank(layer: &LayerSnapshot) -> bool {
    layer.tiles.iter().all(|tile| tile.as_ref().map_or(true, |pixels| pixels.iter().all(|&p| p == 0)))
}

fn snapshot_layer_rgba(w: u32, h: u32, layer: &LayerSnapshot) -> Result<Vec<u8>, String> {
    let (w, h) = (w as usize, h as usize);
    let row_bytes = w.checked_mul(4).ok_or_else(|| "layer row size overflows address space".to_string())?;
    let total = row_bytes.checked_mul(h).ok_or_else(|| "layer buffer size overflows address space".to_string())?;
    let mut out = zeroed_bytes(total, "layer RGBA buffer")?;
    let pix: Vec<Option<&[u32]>> = layer.tiles.iter().map(|tile| tile.as_ref().map(|p| p.as_slice())).collect();
    let tw = layer.tw as i32;
    let mut bands: Vec<(i32, &mut [u8])> = out
        .chunks_mut(TILE as usize * row_bytes)
        .enumerate()
        .map(|(i, band)| (i as i32, band))
        .collect();
    par_each(&mut bands, |(ty, band)| {
        let y0 = *ty * TILE;
        for tx in 0..tw {
            let Some(tile) = pix[(*ty * tw + tx) as usize] else { continue };
            let x0 = tx * TILE;
            for ly in 0..TILE.min(h as i32 - y0) {
                for lx in 0..TILE.min(w as i32 - x0) {
                    let value = tile[(ly * TILE + lx) as usize];
                    if value == 0 { continue; }
                    let [r, g, b, a] = value.to_ne_bytes();
                    let offset = (ly as usize * w + (x0 + lx) as usize) * 4;
                    band[offset..offset + 4].copy_from_slice(&unpremultiply(r, g, b, a));
                }
            }
        }
    });
    Ok(out)
}

fn composite_snapshot_rgba(w: u32, h: u32, layers: &[LayerSnapshot]) -> Result<Vec<u8>, String> {
    let (w, h) = (w as usize, h as usize);
    let row_bytes = w.checked_mul(4).ok_or_else(|| "composite row size overflows address space".to_string())?;
    let total = row_bytes.checked_mul(h).ok_or_else(|| "composite buffer size overflows address space".to_string())?;
    let mut out = zeroed_bytes(total, "composite RGBA buffer")?;
    struct CompositeLayer<'a> {
        opacity: f64,
        tiles: Vec<Option<&'a [u32]>>,
    }
    let visible: Vec<CompositeLayer<'_>> = layers.iter().filter(|layer| layer.visible).map(|layer| CompositeLayer {
        opacity: layer.opacity as f64,
        tiles: layer.tiles.iter().map(|tile| tile.as_ref().map(|p| p.as_slice())).collect(),
    }).collect();
    let tw = w.div_ceil(TILE as usize) as i32;
    let th = h.div_ceil(TILE as usize) as i32;
    let mut bands: Vec<(i32, &mut [u8])> = out
        .chunks_mut(TILE as usize * row_bytes)
        .enumerate()
        .map(|(i, band)| (i as i32, band))
        .collect();
    debug_assert_eq!(bands.len() as i32, th);
    par_each(&mut bands, |(ty, band)| {
        let rows = band.len() / row_bytes;
        for tx in 0..tw {
            let tile_index = (*ty * tw + tx) as usize;
            let x0 = tx * TILE;
            let cols = TILE.min(w as i32 - x0) as usize;
            for layer in &visible {
                let Some(tile) = layer.tiles[tile_index] else { continue };
                let adjust_opacity = layer.opacity < 1.0;
                let opacity = layer.opacity.clamp(0.0, 1.0);
                for ly in 0..rows {
                    let src_row = ly * TILE as usize;
                    let dst_row = ly * row_bytes + x0 as usize * 4;
                    for lx in 0..cols {
                        let mut src = tile[src_row + lx].to_ne_bytes();
                        if adjust_opacity {
                            for channel in &mut src {
                                *channel = (*channel as f64 * opacity).round() as u8;
                            }
                        }
                        let offset = dst_row + lx * 4;
                        let inverse = 255u32 - src[3] as u32;
                        for channel in 0..4 {
                            let dst = band[offset + channel] as u32;
                            band[offset + channel] = (src[channel] as u32 + (dst * inverse + 127) / 255).min(255) as u8;
                        }
                    }
                }
            }
            for ly in 0..rows {
                let row = ly * row_bytes + x0 as usize * 4;
                for lx in 0..cols {
                    let offset = row + lx * 4;
                    let [r, g, b, a] = band[offset..offset + 4].try_into().expect("four-byte pixel");
                    if a != 0 {
                        band[offset..offset + 4].copy_from_slice(&unpremultiply(r, g, b, a));
                    }
                }
            }
        }
    });
    Ok(out)
}

/// One layer as it comes out of a file, ready to become a layer.
pub struct LayerData {
    pub name: String,
    pub visible: bool,
    pub locked: bool,
    pub opacity: f32,
    pub pixels: DocData,
}

/// A whole opened drawing: its layers (bottom to top) and which one was selected.
pub struct StackData {
    pub w: i32,
    pub h: i32,
    pub layers: Vec<LayerData>,
    pub active: usize,
}

/// Premultiplied RGBA -> straight-alpha RGBA. Turning it back (as `build_tile` does) gives
/// exactly the premultiplied pixel again, so a save and an open never change a colour.
/// Fully transparent pixels are all zero.
fn unpremultiply(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
    match a {
        255 => [r, g, b, 255],
        0 => [0, 0, 0, 0],
        _ => {
            let a32 = a as u32;
            let f = |c: u8| (((c as u32) * 255 + a32 / 2) / a32).min(255) as u8;
            [f(r), f(g), f(b), a]
        }
    }
}

pub struct Doc {
    w: i32,
    h: i32,
    tw: i32,
    th: i32,
    tiles: Vec<Option<Box<Tile>>>,
    /// Per grid cell: the renderer's view of its picture (see `RenderMeta`).
    render: Vec<RenderMeta>,
    touched: Vec<usize>,
    in_stroke: bool,
    /// Strokes begun so far: the number that moves a stroke's rounding (`blend::threshold`).
    strokes: u32,
    undo: VecDeque<Entry>,
    redo: Vec<Entry>,
    undo_bytes: usize,
    next_id: u64,
    /// State id of "nothing left to undo" (changes when old history is trimmed).
    floor_id: u64,
    /// Painting only ever changes selected pixels (when there is a selection).
    sel: Selection,
    /// What the last undo / redo changed, tile by tile (see `changes`).
    changed: Vec<Change>,
    /// The oldest history was dropped to stay within MAX_UNDO_STEPS / MAX_UNDO_BYTES.
    trimmed: bool,
    /// History entries ever pushed, and how many of them the layer stack's global history has
    /// already recorded (see `LayerStack::sync_history`).
    pushes: u64,
    logged: u64,
    run_buf: Vec<(i32, i32)>,
    clip_buf: Vec<Span>,
}

impl Doc {
    pub fn new(w: i32, h: i32) -> Self {
        let (tw, th) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
        Doc {
            w,
            h,
            tw,
            th,
            tiles: (0..tw * th).map(|_| None).collect(),
            render: vec![RenderMeta::NONE; (tw * th) as usize],
            touched: Vec::new(),
            in_stroke: false,
            strokes: 0,
            undo: VecDeque::new(),
            redo: Vec::new(),
            undo_bytes: 0,
            next_id: 1,
            floor_id: 0,
            sel: Selection::new(w, h),
            changed: Vec::new(),
            trimmed: false,
            pushes: 0,
            logged: 0,
            run_buf: Vec::new(),
            clip_buf: Vec::new(),
        }
    }

    /// A page of opaque white with no history (see `paper`).
    #[cfg(test)]
    pub fn white(w: i32, h: i32) -> Self {
        Doc::paper(w, h, (255, 255, 255))
    }

    /// A page of one opaque colour with no history: it is where a drawing starts, not an edit, so
    /// undo must never be able to take it away.
    pub fn paper(w: i32, h: i32, (r, g, b): (u8, u8, u8)) -> Self {
        let mut doc = Doc::new(w, h);
        doc.begin_stroke();
        doc.fill_rect(IRect { x0: 0, y0: 0, x1: w, y1: h }, crate::tool::pixel(r, g, b, 255));
        doc.end_stroke();
        doc.undo.clear();
        doc.redo.clear();
        doc.undo_bytes = 0;
        doc.floor_id = 0;
        doc.trimmed = false;
        doc.pushes = 0;
        doc
    }

    pub fn from_data(d: DocData) -> Self {
        let mut doc = Doc::new(d.w, d.h);
        for (slot, px) in doc.tiles.iter_mut().zip(d.tiles) {
            *slot = px.map(|p| Box::new(Tile::from_pixels(p)));
        }
        doc.render = fresh_render(&doc.tiles, doc.tw, doc.th);
        doc
    }

    pub fn selection(&self) -> &Selection {
        &self.sel
    }

    /// Adds a lasso (canvas coordinates) to the selection, as one undo step. False if it
    /// selected nothing new (then there is no step).
    pub fn add_lasso(&mut self, pts: &[(f32, f32)]) -> bool {
        self.edit_selection(|s| {
            s.add_polygon(pts);
        })
    }

    /// Selects the whole canvas, as one undo step.
    pub fn select_all(&mut self) -> bool {
        self.edit_selection(|s| s.select_all())
    }

    /// Drops the selection (painting works everywhere again), as one undo step.
    pub fn deselect(&mut self) -> bool {
        self.edit_selection(|s| s.clear())
    }

    /// Runs `f` on the selection; if it changed, records the old selection in the history.
    fn edit_selection(&mut self, f: impl FnOnce(&mut Selection)) -> bool {
        self.end_stroke(); // keep the history in the order things happened
        let before = Box::new(self.sel.clone());
        let version = self.sel.version();
        f(&mut self.sel);
        if self.sel.version() == version {
            return false;
        }
        let id = self.state_id(); // the pixels did not change
        self.push_entry(id, Vec::new(), Some(before));
        true
    }

    pub fn width(&self) -> i32 {
        self.w
    }
    pub fn height(&self) -> i32 {
        self.h
    }
    pub fn tile_grid(&self) -> (i32, i32) {
        (self.tw, self.th)
    }

    /// Identifies the current content. Equal ids = same content (undo back to a
    /// saved state is "clean" again).
    pub fn state_id(&self) -> u64 {
        self.undo.back().map_or(self.floor_id, |e| e.id)
    }

    // ---- drawing -----------------------------------------------------------

    pub fn begin_stroke(&mut self) {
        self.end_stroke();
        self.in_stroke = true;
        self.strokes = self.strokes.wrapping_add(1);
    }

    /// The number of the stroke being drawn, which moves where it rounds (see `blend::threshold`).
    pub fn stroke_seed(&self) -> u32 {
        self.strokes
    }

    /// Fill a rectangle. Walks tile by tile (not row by row), and a big one is written by all
    /// CPU cores at once: the first dab of a huge brush can be most of the canvas.
    pub fn fill_rect(&mut self, r: IRect, ink: impl Into<Ink>) {
        self.fill_rect_inner(r, ink.into(), false);
    }

    /// `fill_rect` for the transform lift: ignores the selection and only touches tiles that
    /// already exist, so blanking a huge area never allocates the empty tiles inside it.
    fn clear_existing_rect(&mut self, r: IRect) {
        self.fill_rect_inner(r, Ink::solid(0), true);
    }

    fn fill_rect_inner(&mut self, r: IRect, ink: Ink, existing_only: bool) {
        let (xa, xb, ya, yb) = (r.x0.max(0), r.x1.min(self.w), r.y0.max(0), r.y1.min(self.h));
        if xa >= xb || ya >= yb {
            return;
        }
        if !existing_only && self.sel.is_active() {
            // Clipped to the selection, and written tile by tile like everything else.
            let spans: Vec<Span> = (ya..yb).map(|y| (y, xa, xb)).collect();
            self.paint_clipped(&spans, ink);
            return;
        }
        let (tx0, tx1) = (xa / TILE, (xb - 1) / TILE);
        let (ty0, ty1) = (ya / TILE, (yb - 1) / TILE);

        // Bookkeeping (creating tiles, undo copies) first, one tile at a time...
        let mut jobs: Vec<(usize, IRect)> = Vec::new();
        let mut area = 0usize;
        for ty in ty0..=ty1 {
            let oy = ty * TILE;
            let (ly0, ly1) = (ya.max(oy) - oy, yb.min(oy + TILE) - oy);
            for tx in tx0..=tx1 {
                let ox = tx * TILE;
                let (lx0, lx1) = (xa.max(ox) - ox, xb.min(ox + TILE) - ox);
                if lx0 >= lx1 || ly0 >= ly1 {
                    continue;
                }
                let local = IRect { x0: lx0, y0: ly0, x1: lx1, y1: ly1 };
                let idx = (ty * self.tw + tx) as usize;
                if existing_only && self.tiles[idx].is_none() {
                    continue;
                }
                area += ((lx1 - lx0) * (ly1 - ly0)) as usize;
                jobs.push((idx, local));
            }
        }
        // Undo copies of existing tiles are made on all cores first (a huge dab over a drawn
        // canvas would otherwise memcpy thousands of 256 KB tiles one after another)...
        let idxs: Vec<usize> = jobs.iter().map(|j| j.0).collect();
        self.prime_backups(&idxs);
        for &(idx, local) in &jobs {
            self.tile_for_write(idx, local);
        }

        // ...then the pixels. Each tile buffer is independent, so big fills run in parallel.
        if jobs.len() >= 4 && area >= PARALLEL_MIN_PIXELS {
            let mut work: Vec<(&mut [u32], &Backup, IRect)> = Vec::with_capacity(jobs.len());
            let mut tiles = self.tiles.iter_mut().enumerate();
            for (idx, local) in &jobs {
                let slot = tiles.by_ref().find(|(i, _)| i == idx).map(|(_, s)| s);
                if let Some(t) = slot.and_then(|s| s.as_deref_mut()) {
                    let Tile { pix, backup, .. } = t;
                    let backup: &Backup = backup;
                    work.push((Arc::make_mut(pix).as_mut_slice(), backup, *local));
                }
            }
            par_each(&mut work, |(pix, backup, local)| write_rows(pix, *backup, *local, ink));
        } else {
            for (idx, local) in &jobs {
                if let Some(t) = self.tiles[*idx].as_deref_mut() {
                    write_rows(Arc::make_mut(&mut t.pix).as_mut_slice(), &t.backup, *local, ink);
                }
            }
        }
    }

    /// The tile at `idx` (created blank if missing), made ready to be written inside `local`
    /// (tile coordinates): undo bookkeeping for the current stroke, and its picture (and the
    /// neighbours' whose border shows `local`) marked for a new texture.
    fn tile_for_write(&mut self, idx: usize, local: IRect) -> &mut Tile {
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
    fn prime_backups(&mut self, idxs: &[usize]) {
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

    /// Paints `ink` on `spans` (sorted by row), but only on selected pixels when there is a
    /// selection.
    fn paint_clipped(&mut self, spans: &[Span], ink: Ink) {
        if !self.sel.is_active() {
            self.paint_spans(spans, ink);
            return;
        }
        let mut runs = std::mem::take(&mut self.clip_buf);
        runs.clear();
        for &(y, a, b) in spans {
            self.sel.runs(y, a, b, &mut |x0, x1| runs.push((y, x0, x1)));
        }
        self.paint_spans(&runs, ink);
        self.clip_buf = runs;
    }

    /// Paints `ink` on many spans at once. `spans` must be inside the canvas and sorted by row
    /// (non-decreasing y), which is what `hull_rows` and the selection runs produce.
    ///
    /// The per-pixel result is identical to calling `fill_span_raw` per span, but the
    /// bookkeeping (create the tile, undo copy, touch/damage rectangles) happens once per
    /// *tile* instead of once per row per tile. For a huge brush that is the difference
    /// between ~10^5 and ~10^2 bookkeeping calls for every single input sample.
    fn paint_spans(&mut self, spans: &[Span], ink: Ink) {
        if spans.is_empty() {
            return;
        }
        let (y_first, y_last) = (spans[0].0, spans[spans.len() - 1].0);
        let ty0 = fdiv(y_first, TILE).max(0);
        let ty1 = fdiv(y_last, TILE).min(self.th - 1);
        for ty in ty0..=ty1 {
            let oy = ty * TILE;
            // The spans whose row lies in this tile row.
            let lo = spans.partition_point(|s| s.0 < oy);
            let hi = spans.partition_point(|s| s.0 < oy + TILE);
            if lo >= hi {
                continue;
            }
            let band = &spans[lo..hi];
            let (mut xmin, mut xmax) = (i32::MAX, i32::MIN);
            for &(_, a, b) in band {
                xmin = xmin.min(a);
                xmax = xmax.max(b);
            }
            let tx0 = fdiv(xmin, TILE).max(0);
            let tx1 = fdiv(xmax - 1, TILE).min(self.tw - 1);
            if tx1 < tx0 {
                continue;
            }
            // 1. Which part of each tile of this tile row is written?
            let mut local = vec![IRect::EMPTY; (tx1 - tx0 + 1) as usize];
            for &(y, a, b) in band {
                let ly = y - oy;
                for tx in fdiv(a, TILE).max(tx0)..=fdiv(b - 1, TILE).min(tx1) {
                    let ox = tx * TILE;
                    let (lx0, lx1) = (a.max(ox) - ox, b.min(ox + TILE) - ox);
                    if lx0 < lx1 {
                        let r = &mut local[(tx - tx0) as usize];
                        *r = r.union(IRect { x0: lx0, y0: ly, x1: lx1, y1: ly + 1 });
                    }
                }
            }
            // 2. Bookkeeping, once per tile.
            let hit: Vec<usize> = (0..local.len()).filter(|&k| local[k].x1 > local[k].x0).collect();
            let tw = self.tw; // (a copy: the closure must not borrow `self` across the &mut calls below)
            let idx_of = |k: usize| (ty * tw + tx0 + k as i32) as usize;
            let idxs: Vec<usize> = hit.iter().map(|&k| idx_of(k)).collect();
            self.prime_backups(&idxs);
            for &k in &hit {
                self.tile_for_write(idx_of(k), local[k]);
            }
            // 3. The pixels.
            for &(y, a, b) in band {
                let base = ((y - oy) * TILE) as usize;
                for tx in fdiv(a, TILE).max(tx0)..=fdiv(b - 1, TILE).min(tx1) {
                    let ox = tx * TILE;
                    let (lx0, lx1) = (a.max(ox) - ox, b.min(ox + TILE) - ox);
                    if lx0 >= lx1 {
                        continue;
                    }
                    let idx = (ty * self.tw + tx) as usize;
                    if let Some(tile) = self.tiles[idx].as_deref_mut() {
                        paint_run(Arc::make_mut(&mut tile.pix).as_mut_slice(), &tile.backup, base + lx0 as usize..base + lx1 as usize, ink);
                    }
                }
            }
        }
    }

    /// Fill everything swept between squares `a` and `b`. (Strokes use `raster::square_sweep`; this is
    /// the plain version the tests compare it against.)
    #[cfg(test)]
    pub fn fill_hull(&mut self, a: IRect, b: IRect, ink: impl Into<Ink>) {
        let ink: Ink = ink.into();
        hull_rows(a, b, |y, x0, x1| self.fill_span(y, x0, x1, ink));
    }

    /// Like `fill_hull`, for a stroke whose square `a` is already painted with `ink`: only the
    /// pixels the move to `b` adds (`raster::square_sweep`, what strokes use) are written. The
    /// tests check it paints the same picture as `fill_hull`.
    #[cfg(test)]
    pub fn extend_hull(&mut self, a: IRect, b: IRect, ink: impl Into<Ink>) {
        let mut spans = Vec::new();
        crate::raster::square_sweep(Some(a), b, self.w, self.h, &mut spans);
        self.paint_clipped(&spans, ink.into());
    }

    /// Paints `ink` on pixels x in [xa, xb) of row `y`, but only the selected ones when there is
    /// a selection. Every drawing operation goes through here, so nothing can touch what is
    /// outside the selection.
    fn fill_span(&mut self, y: i32, xa: i32, xb: i32, ink: impl Into<Ink>) {
        let ink: Ink = ink.into();
        if !self.sel.is_active() {
            self.fill_span_raw(y, xa, xb, ink);
            return;
        }
        let mut runs = std::mem::take(&mut self.run_buf);
        runs.clear();
        self.sel.runs(y, xa, xb, &mut |a, b| runs.push((a, b)));
        for &(a, b) in &runs {
            self.fill_span_raw(y, a, b, ink);
        }
        self.run_buf = runs;
    }

    /// Paints `ink` on pixels x in [xa, xb) of row `y`, tile by tile.
    fn fill_span_raw(&mut self, y: i32, xa: i32, xb: i32, ink: Ink) {
        let (xa, xb) = (xa.max(0), xb.min(self.w));
        if y < 0 || y >= self.h || xa >= xb {
            return;
        }
        let ty = y / TILE;
        let ly = y - ty * TILE;
        for tx in xa / TILE..=(xb - 1) / TILE {
            let ox = tx * TILE;
            let (lx0, lx1) = (xa.max(ox) - ox, xb.min(ox + TILE) - ox);
            let idx = (ty * self.tw + tx) as usize;
            let tile = self.tile_for_write(idx, IRect { x0: lx0, y0: ly, x1: lx1, y1: ly + 1 });
            let base = (ly * TILE) as usize;
            paint_run(Arc::make_mut(&mut tile.pix).as_mut_slice(), &tile.backup, base + lx0 as usize..base + lx1 as usize, ink);
        }
    }

    /// The pixel value at canvas (x, y); 0 (blank paper) for empty tiles.
    pub fn pixel_at(&self, x: i32, y: i32) -> u32 {
        let (tx, ty) = (x / TILE, y / TILE);
        match &self.tiles[(ty * self.tw + tx) as usize] {
            Some(t) => t.pix[((y - ty * TILE) * TILE + (x - tx * TILE)) as usize],
            None => 0,
        }
    }

    /// This document alone, as RGB8 over white (premultiplied pixels, so a transparent pixel is
    /// white). The application exports through `LayerStack::flatten_rgb`; this is for unit tests.
    #[cfg(test)]
    pub fn flatten_rgb(&self) -> Vec<u8> {
        let (w, h) = (self.w, self.h);
        let mut out = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h {
            for x in 0..w {
                let [r, g, b, a] = self.pixel_at(x, y).to_ne_bytes();
                let white = 255 - a;
                out.extend([r.saturating_add(white), g.saturating_add(white), b.saturating_add(white)]);
            }
        }
        out
    }

    /// Copies the pixels of row `y`, x in `xa..xa + out.len()`, into `out`: one slice copy per
    /// tile instead of a lookup per pixel. Anything off the canvas or in an empty tile reads as
    /// blank. With `before_stroke`, a tile the current stroke has already painted on reads as it
    /// was when the stroke began, so a brush can repaint its own stroke from a fixed start
    /// instead of piling up on itself.
    pub fn read_row(&self, y: i32, xa: i32, out: &mut [u32], before_stroke: bool) {
        out.fill(0);
        let n = out.len() as i32;
        if n == 0 || y < 0 || y >= self.h {
            return;
        }
        let (x0, x1) = (xa.max(0), (xa + n).min(self.w));
        if x0 >= x1 {
            return;
        }
        let ty = y / TILE;
        let ly = y - ty * TILE;
        for tx in x0 / TILE..=(x1 - 1) / TILE {
            let Some(tile) = &self.tiles[(ty * self.tw + tx) as usize] else { continue };
            let pix: &[u32] = match (&tile.backup, before_stroke) {
                (Backup::Copy(before), true) => before.as_slice(),
                (Backup::Blank, true) => continue,
                _ => tile.pix.as_slice(),
            };
            let (seg0, seg1) = (x0.max(tx * TILE), x1.min(tx * TILE + TILE));
            let from = (ly * TILE + seg0 - tx * TILE) as usize;
            let len = (seg1 - seg0) as usize;
            let to = (seg0 - xa) as usize;
            out[to..to + len].copy_from_slice(&pix[from..from + len]);
        }
    }

    /// For every canvas row, the runs `(x0, x1)` of pixels that are not fully transparent
    /// (maximal, sorted, `x1` exclusive). Reads the tile buffers directly, a row at a time and
    /// all rows on all cores; blank tiles are skipped without looking at a pixel.
    pub fn alpha_runs(&self) -> Vec<Vec<(i32, i32)>> {
        let (w, h, tw) = (self.w, self.h, self.tw);
        let tiles: Vec<Option<&[u32]>> = self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_slice())).collect();
        let rows: Vec<i32> = (0..h).collect();
        par_map(&rows, |&y| {
            let (ty, ly) = (y / TILE, y % TILE);
            let mut runs: Vec<(i32, i32)> = Vec::new();
            let mut start: Option<i32> = None;
            for tx in 0..tw {
                let base = tx * TILE;
                match tiles[(ty * tw + tx) as usize] {
                    None => {
                        if let Some(s) = start.take() {
                            runs.push((s, base));
                        }
                    }
                    Some(pix) => {
                        let n = (TILE.min(w - base)) as usize;
                        let from = (ly * TILE) as usize;
                        for (i, p) in pix[from..from + n].iter().enumerate() {
                            let on = p.to_ne_bytes()[3] != 0;
                            match (on, start) {
                                (true, None) => start = Some(base + i as i32),
                                (false, Some(s)) => {
                                    runs.push((s, base + i as i32));
                                    start = None;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            if let Some(s) = start {
                runs.push((s, w));
            }
            runs
        })
    }

    /// Can the flood fill spread to (x, y)? Same colour as where it started, and inside the
    /// selection if there is one (what is outside is a wall).
    fn fillable(&self, x: i32, y: i32, target: u32) -> bool {
        self.pixel_at(x, y) == target && (!self.sel.is_active() || self.sel.contains(x, y))
    }

    /// Flood fill (4-connected, exact colour match) from (x, y) with `ink`, as one undo step.
    /// The brush has no anti-aliasing, so an exact match is the right test.
    /// Returns true if anything changed (a history entry was made).
    pub fn flood_fill(&mut self, x: i32, y: i32, ink: impl Into<Ink>) -> bool {
        let ink: Ink = ink.into();
        if self.in_stroke || x < 0 || y < 0 || x >= self.w || y >= self.h {
            return false;
        }
        let target = self.pixel_at(x, y);
        // Everything the fill reaches is `target`, so a translucent ink gives all of it the
        // same new colour: work that out once and fill with it as a plain colour.
        let v = ink.over(target);
        if target == v || (self.sel.is_active() && !self.sel.contains(x, y)) {
            return false;
        }
        self.begin_stroke();
        let mut stack = vec![(x, y)];
        while let Some((sx, sy)) = stack.pop() {
            if !self.fillable(sx, sy, target) {
                continue; // already filled through another seed
            }
            let mut x0 = sx;
            while x0 > 0 && self.fillable(x0 - 1, sy, target) {
                x0 -= 1;
            }
            let mut x1 = sx + 1;
            while x1 < self.w && self.fillable(x1, sy, target) {
                x1 += 1;
            }
            self.fill_span(sy, x0, x1, v);
            // One seed per run of matching pixels in the rows above and below.
            for ny in [sy - 1, sy + 1] {
                if ny < 0 || ny >= self.h {
                    continue;
                }
                let mut in_run = false;
                for xx in x0..x1 {
                    let m = self.fillable(xx, ny, target);
                    if m && !in_run {
                        stack.push((xx, ny));
                    }
                    in_run = m;
                }
            }
        }
        self.end_stroke()
    }

    /// Finishes the stroke. Returns true if it changed any pixel (a history entry was made).
    pub fn end_stroke(&mut self) -> bool {
        self.finish_stroke(None)
    }

    /// `end_stroke`, and the same history entry also swaps the selection with `sel` (the
    /// selection as it was before the stroke). Even a stroke that changed no pixel is a step then.
    fn finish_stroke(&mut self, sel: Option<Box<Selection>>) -> bool {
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

    // ---- transform ---------------------------------------------------------

    /// The smallest rectangle holding everything that is drawn (`None`: nothing is).
    fn content_bounds(&self) -> Option<IRect> {
        let (tw, cw, ch) = (self.tw, self.w, self.h);
        let items: Vec<(i32, i32, &[u32])> = self
            .tiles
            .iter()
            .enumerate()
            .filter_map(|(i, t)| t.as_ref().map(|t| (i as i32 % tw, i as i32 / tw, t.pix.as_slice())))
            .collect();
        let all = par_map(&items, |&(tx, ty, pix)| tile_bounds(pix, tx, ty, cw, ch));
        let b = all.into_iter().flatten().fold(IRect::EMPTY, |a, r| a.union(r));
        (b.x1 > b.x0).then_some(b)
    }

    /// Picks up what the transform tool works on: the selected pixels, or with no selection
    /// everything drawn. They leave the canvas (the hole is what stays) and come back as a
    /// floating bitmap. The stroke this opens stays open until `commit_lifted` (one history
    /// step for the whole session) or `abort_stroke` (nothing happened).
    pub fn lift(&mut self) -> Result<Lifted, LiftError> {
        let lift_started = std::time::Instant::now();
        self.end_stroke();
        let selected = self.sel.is_active();
        let found = if selected { self.sel.bounds() } else { self.content_bounds() };
        let bounds = found.ok_or(LiftError::Empty)?;
        let (bw, bh) = ((bounds.x1 - bounds.x0) as i64, (bounds.y1 - bounds.y0) as i64);
        if bw * bh > MAX_LIFT_PIXELS {
            return Err(LiftError::TooLarge);
        }
        // The lifted bitmap, the history copy of the hole it leaves and the copy a clipboard or
        // preview makes: refuse before allocating if the machine cannot hold about three of them.
        if available_memory_bytes().is_some_and(|free| (bw * bh) as u64 * 4 * 3 > free) {
            crate::log::note(format!("transform lift refused: {} MP needs about {} MB, not enough free memory", bw * bh / 1_000_000, bw * bh * 12 >> 20));
            return Err(LiftError::TooLarge);
        }
        let (bw, bh) = (bw as usize, bh as usize);
        let mut pix = vec![0u32; bw * bh];
        let at = |x: i32, y: i32| (y - bounds.y0) as usize * bw + (x - bounds.x0) as usize;

        self.begin_stroke();
        let mut runs: Vec<(i32, i32)> = Vec::new();
        // Everything inside the rectangle (no selection, or Select All): copy whole tile rows on
        // all cores and blank only the tiles that exist, instead of a lookup per pixel.
        let whole = !selected || self.sel.is_all();
        if whole {
            let tiles = &self.tiles;
            let tw = self.tw;
            const ROWS: usize = 16;
            par_chunks(&mut pix, bw * ROWS, |chunk, rows| {
                for (r, row) in rows.chunks_mut(bw).enumerate() {
                    let y = bounds.y0 + (chunk * ROWS + r) as i32;
                    copy_row_from_tiles(tiles, tw, y, bounds.x0, row);
                }
            });
            self.clear_existing_rect(bounds);
        }
        for y in bounds.y0..bounds.y1 {
            if whole {
                break;
            }
            runs.clear();
            if selected {
                self.sel.runs(y, bounds.x0, bounds.x1, &mut |a, b| runs.push((a, b)));
            } else {
                runs.push((bounds.x0, bounds.x1));
            }
            for &(a, b) in &runs {
                // Copy, one tile's worth of the run at a time, and blank those pixels where
                // there was anything to blank (a tile that is not there needs nothing).
                let mut x = a;
                while x < b {
                    let end = ((x / TILE + 1) * TILE).min(b);
                    let mut any = false;
                    for xx in x..end {
                        let v = self.pixel_at(xx, y);
                        pix[at(xx, y)] = v;
                        any |= v != 0;
                    }
                    if any {
                        self.fill_span_raw(y, x, end, Ink::solid(0));
                    }
                    x = end;
                }
            }
        }

        let (what, shapes, before) = if selected {
            let shapes = if self.sel.is_all() || self.sel.shapes().is_empty() {
                let (x0, y0, x1, y1) = (bounds.x0 as f32, bounds.y0 as f32, bounds.x1 as f32, bounds.y1 as f32);
                vec![vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
            } else {
                self.sel.shapes().to_vec()
            };
            let what = if self.sel.is_all() { Source::All } else { Source::Lasso(shapes.len()) };
            (what, Some(shapes), Some(Box::new(self.sel.clone())))
        } else {
            (Source::Layer, None, None)
        };
        crate::log::timed("transform: lift (pick up pixels) > 500 ms", lift_started, 500.0);
        Ok(Lifted { bounds, pix, what, shapes, before })
    }

    /// Starts a paste: the clipboard's picture floats with its top-left corner at (x, y), like a
    /// lift that took nothing off the canvas. Applying it (`commit_lifted`) draws it and selects
    /// it, as one history step; `abort_stroke` drops it.
    pub fn paste(&mut self, clip: &Clip, x: i32, y: i32) -> Lifted {
        self.end_stroke();
        self.begin_stroke();
        let bounds = IRect { x0: x, y0: y, x1: x + clip.w, y1: y + clip.h };
        let shapes = match &clip.shapes {
            Some(all) => all
                .iter()
                .map(|poly| poly.iter().map(|&(px, py)| (px + x as f32, py + y as f32)).collect())
                .collect(),
            None => {
                let (x0, y0, x1, y1) = (x as f32, y as f32, (x + clip.w) as f32, (y + clip.h) as f32);
                vec![vec![(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]
            }
        };
        Lifted { bounds, pix: clip.pix.clone(), what: Source::Paste, shapes: Some(shapes), before: Some(Box::new(self.sel.clone())) }
    }

    /// Writes the pixels of one row, starting at x = `xa`, over what the canvas holds there
    /// (premultiplied source-over).
    fn blend_row(&mut self, y: i32, xa: i32, row: &[u32]) {
        self.put_row(y, xa, row, true);
    }

    /// Replaces the pixels of one row, starting at x = `xa`, with `row` (premultiplied, no
    /// blending), but only the selected ones when there is a selection. This is how the blend
    /// tool writes its smear: every pixel gets its own value, and it can be undone like any
    /// other stroke.
    pub fn write_row(&mut self, y: i32, xa: i32, row: &[u32]) {
        if !self.sel.is_active() {
            self.put_row(y, xa, row, false);
            return;
        }
        let xb = xa + row.len() as i32;
        let mut runs = std::mem::take(&mut self.run_buf);
        runs.clear();
        self.sel.runs(y, xa, xb, &mut |a, b| runs.push((a, b)));
        for &(a, b) in &runs {
            if a >= xa && b <= xb && a < b {
                self.put_row(y, a, &row[(a - xa) as usize..(b - xa) as usize], false);
            }
        }
        self.run_buf = runs;
    }

    /// `blend_row` / `write_row` without the selection: source-over when `over_existing`,
    /// otherwise a plain copy, tile by tile.
    fn put_row(&mut self, y: i32, xa: i32, row: &[u32], over_existing: bool) {
        let xb = xa + row.len() as i32;
        if row.is_empty() || y < 0 || y >= self.h || xa < 0 || xb > self.w {
            return;
        }
        let ty = y / TILE;
        let ly = y - ty * TILE;
        for tx in xa / TILE..=(xb - 1) / TILE {
            let ox = tx * TILE;
            let (lx0, lx1) = (xa.max(ox) - ox, xb.min(ox + TILE) - ox);
            let src = &row[(ox + lx0 - xa) as usize..(ox + lx1 - xa) as usize];
            let idx = (ty * self.tw + tx) as usize;
            let tile = self.tile_for_write(idx, IRect { x0: lx0, y0: ly, x1: lx1, y1: ly + 1 });
            let base = (ly * TILE) as usize;
            let dst = &mut Arc::make_mut(&mut tile.pix)[base + lx0 as usize..base + lx1 as usize];
            if over_existing {
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = over(s, *d);
                }
            } else {
                dst.copy_from_slice(src);
            }
        }
    }

    /// Puts a lifted bitmap back, where `xf` says (nearest-neighbour resampling, over whatever
    /// is there, cut off at the canvas edge), moves the selection's outline along with it, and
    /// closes the session's stroke: ONE history step that undoes all of it, the lift included.
    /// Returns true if a history step was made.
    pub fn commit_lifted(&mut self, lifted: Lifted, xf: Xf) -> bool {
        let commit_started = std::time::Instant::now();
        let (sw, sh) = lifted.size();
        if xf.rotation_mdeg == 0 {
            // Keep the original fast path for the overwhelmingly common move / scale operation.
            let (xa, xb, ya, yb) = (xf.l.max(0), xf.r.min(self.w), xf.t.max(0), xf.b.min(self.h));
            if xa < xb && ya < yb {
                let cols = xf.src_cols(sw, xa, xb);
                let mut row = vec![0u32; (xb - xa) as usize];
                for y in ya..yb {
                    let v = xf.src_row(sh, y) as usize;
                    let src = &lifted.pix[v * sw as usize..(v + 1) * sw as usize];
                    let mut any = false;
                    for (o, &u) in row.iter_mut().zip(&cols) {
                        *o = src[u as usize];
                        any |= *o != 0;
                    }
                    if any {
                        self.blend_row(y, xa, &row);
                    }
                }
            }
        } else {
            // A rotated box is no longer axis-aligned. Sample each destination pixel centre by
            // applying the inverse transform and looking up the nearest source pixel.
            let bounds = xf.bounds();
            let (xa, xb, ya, yb) = (bounds.x0.max(0), bounds.x1.min(self.w), bounds.y0.max(0), bounds.y1.min(self.h));
            if xa < xb && ya < yb {
                let mut row = vec![0u32; (xb - xa) as usize];
                let (sin, cos) = xf.rotation_sin_cos();
                for y in ya..yb {
                    row.fill(0);
                    let mut any = false;
                    for (offset, x) in (xa..xb).enumerate() {
                        if let Some((sx, sy)) = xf.source_pixel_with_trig(sw, sh, x, y, sin, cos) {
                            let pixel = lifted.pix[sy as usize * sw as usize + sx as usize];
                            row[offset] = pixel;
                            any |= pixel != 0;
                        }
                    }
                    if any {
                        self.blend_row(y, xa, &row);
                    }
                }
            }
        }
        // The selection goes where the picture went (edit in place, so its version keeps counting up).
        if let Some(shapes) = &lifted.shapes {
            self.sel.clear();
            for poly in shapes {
                let moved: Vec<(f32, f32)> = poly.iter().map(|&p| xf.map_point(lifted.bounds, p)).collect();
                self.sel.add_polygon(&moved);
            }
        }
        let made_step = self.finish_stroke(lifted.before);
        crate::log::timed("transform: apply (resample + history step) > 500 ms", commit_started, 500.0);
        made_step
    }

    /// Appends a history entry (a new action invalidates the redo branch) and trims the oldest
    /// ones if the history got too long or too big.
    fn push_entry(&mut self, id: u64, patches: Vec<Patch>, sel: Option<Box<Selection>>) {
        let bytes: usize = patches.iter().map(|p| p.data.as_ref().map_or(0, |d| d.len() * 4)).sum::<usize>()
            + sel.as_ref().map_or(0, |s| s.approx_bytes());
        if bytes > MAX_UNDO_BYTES && crate::log::enabled() {
            // One step is always kept so undo works, even when it alone is over the budget.
            // Rounded up to a power of two so repeats merge into one log line.
            crate::log::note(format!(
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

    // ---- history -----------------------------------------------------------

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
    fn record_changed(&mut self, patches: &[Patch]) {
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
    fn swap(&mut self, e: &mut Entry) {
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

    /// Use the alpha channel of `source` as the current selection. The selection belongs to
    /// the document being edited, while the source may be any other layer in the stack.
    pub fn set_selection_from_alpha(&mut self, mut alpha: Selection) -> bool {
        // `edit_selection` detects a change by the version counter. A newly built alpha mask
        // starts at version 1, which may equal the current lasso's version, so make replacement
        // versions explicitly monotonic before handing it to the history helper.
        alpha.set_version_after(self.sel.version());
        self.edit_selection(|selection| *selection = alpha)
    }

    /// Invert the layer's colours: white becomes black, black white, every colour its opposite
    /// (blue becomes yellow, red cyan), and every pixel keeps its alpha. The tiles are
    /// premultiplied, where "255 - c" is `alpha - c`, so the inversion is exact integer maths:
    /// inverting twice gives back precisely the same picture, semi-transparent pixels included.
    /// One ordinary, undoable document edit.
    pub fn invert_colors(&mut self) -> bool {
        self.end_stroke();
        self.begin_stroke();
        let ids: Vec<usize> = self.tiles.iter().enumerate().filter_map(|(i, t)| t.as_ref().map(|_| i)).collect();
        // The undo copies on all cores first; then `tile_for_write` only does the bookkeeping
        // (damage, revision, history), and the pixels are inverted on all cores, a tile each.
        // (Serially, a 16k layer took over a second on the UI thread.)
        self.prime_backups(&ids);
        for &idx in &ids {
            self.tile_for_write(idx, IRect { x0: 0, y0: 0, x1: TILE, y1: TILE });
        }
        par_each(&mut self.tiles, |slot| {
            let Some(tile) = slot.as_mut() else { return };
            for value in Arc::make_mut(&mut tile.pix).iter_mut() {
                let [r, g, b, a] = value.to_ne_bytes();
                if a == 0 {
                    continue;
                }
                *value = u32::from_ne_bytes([a.saturating_sub(r), a.saturating_sub(g), a.saturating_sub(b), a]);
            }
        });
        self.end_stroke()
    }

    /// Every pixel becomes `rgb` at its own opacity (a black line turns exactly `rgb`, not a
    /// darkened one). Returns whether anything changed.
    pub fn recolor(&mut self, rgb: (u8, u8, u8)) -> bool {
        self.end_stroke();
        self.begin_stroke();
        let ids: Vec<usize> = self.tiles.iter().enumerate().filter_map(|(i, t)| t.as_ref().map(|_| i)).collect();
        // (As `invert_colors`: undo copies on all cores, then the pixels on all cores.)
        self.prime_backups(&ids);
        for &idx in &ids {
            self.tile_for_write(idx, IRect { x0: 0, y0: 0, x1: TILE, y1: TILE });
        }
        let (r, g, b) = rgb;
        par_each(&mut self.tiles, |slot| {
            let Some(tile) = slot.as_mut() else { return };
            for value in Arc::make_mut(&mut tile.pix).iter_mut() {
                let a = (*value >> 24) as u8;
                if a == 0 {
                    continue;
                }
                let m = |c: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
                *value = u32::from_ne_bytes([m(r), m(g), m(b), a]);
            }
        });
        self.end_stroke()
    }

    /// A cheap stamp for UI previews. It changes whenever a tile that belongs to this layer
    /// changes, without reading the pixels or allocating a full-size image.
    fn preview_stamp(&self) -> u64 {
        let mut stamp = 0xcbf2_9ce4_8422_2325u64;
        for (index, (tile, meta)) in self.tiles.iter().zip(&self.render).enumerate() {
            if tile.is_some() {
                stamp = stamp.wrapping_mul(0x0000_0100_0000_01B3)
                    ^ meta.revision.rotate_left((index % 63) as u32)
                    ^ index as u64;
            }
        }
        stamp
    }

    /// A small RGBA preview cropped to the non-transparent pixel bounds of the layer. The scan
    /// for the bounds visits only allocated tile interiors; the thumbnail itself uses a regular
    /// 4x4 area sample per output pixel, so even a 4096-square layer stays cheap to display.
    fn thumbnail_rgba(&self, max_w: u32, max_h: u32) -> Option<(u32, u32, Vec<u8>)> {
        if max_w == 0 || max_h == 0 {
            return None;
        }
        let (mut x0, mut y0, mut x1, mut y1) = (self.w, self.h, 0, 0);
        for ty in 0..self.th {
            for tx in 0..self.tw {
                let tile_index = (ty * self.tw + tx) as usize;
                let Some(tile) = self.tiles.get(tile_index).and_then(Option::as_ref) else { continue };
                let ox = tx * TILE;
                let oy = ty * TILE;
                let cols = TILE.min(self.w - ox) as usize;
                let rows = TILE.min(self.h - oy) as usize;
                let pixels = tile.pix.as_slice();
                for ly in 0..rows {
                    let start = ly * TILE as usize;
                    let row = &pixels[start..start + cols];
                    let Some(first) = row.iter().position(|p| p.to_ne_bytes()[3] != 0) else { continue };
                    let last = row.iter().rposition(|p| p.to_ne_bytes()[3] != 0).unwrap_or(first);
                    x0 = x0.min(ox + first as i32);
                    x1 = x1.max(ox + last as i32 + 1);
                    y0 = y0.min(oy + ly as i32);
                    y1 = y1.max(oy + ly as i32 + 1);
                }
            }
        }
        if x1 <= x0 || y1 <= y0 {
            return None;
        }

        let bw = (x1 - x0) as u32;
        let bh = (y1 - y0) as u32;
        let scale = (max_w as f64 / bw as f64).min(max_h as f64 / bh as f64);
        let out_w = ((bw as f64 * scale).round() as u32).clamp(1, max_w);
        let out_h = ((bh as f64 * scale).round() as u32).clamp(1, max_h);
        const SAMPLES: u32 = 4;
        let mut out = vec![0u8; out_w as usize * out_h as usize * 4];
        for py in 0..out_h {
            let sy0 = y0 as u32 + py * bh / out_h;
            let sy1 = y0 as u32 + ((py + 1) * bh / out_h).max(py * bh / out_h + 1).min(bh);
            for px in 0..out_w {
                let sx0 = x0 as u32 + px * bw / out_w;
                let sx1 = x0 as u32 + ((px + 1) * bw / out_w).max(px * bw / out_w + 1).min(bw);
                let (span_x, span_y) = (sx1 - sx0, sy1 - sy0);
                let mut sum = [0u32; 4];
                for iy in 0..SAMPLES {
                    let y = (sy0 + ((2 * iy + 1) * span_y) / (2 * SAMPLES)).min(y1 as u32 - 1) as i32;
                    for ix in 0..SAMPLES {
                        let x = (sx0 + ((2 * ix + 1) * span_x) / (2 * SAMPLES)).min(x1 as u32 - 1) as i32;
                        let channels = self.pixel_at(x, y).to_ne_bytes();
                        for k in 0..4 {
                            sum[k] += channels[k] as u32;
                        }
                    }
                }
                let dst = (py as usize * out_w as usize + px as usize) * 4;
                let count = (SAMPLES * SAMPLES) as u32;
                for k in 0..4 {
                    out[dst + k] = ((sum[k] + count / 2) / count) as u8;
                }
            }
        }
        Some((out_w, out_h, out))
    }

    /// Every pixel of the layer, premultiplied, `w * h` of them in row order (what an effect
    /// works on). Built on all cores, a band of rows per tile row; blank tiles cost nothing.
    pub fn read_pixels(&self) -> (usize, usize, Vec<u32>) {
        let (w, h) = (self.w as usize, self.h as usize);
        let mut out = vec![0u32; w * h];
        let (tw, cw, ch) = (self.tw, self.w, self.h);
        let tiles: Vec<Option<&[u32]>> = self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_slice())).collect();
        let mut bands: Vec<(i32, &mut [u32])> =
            out.chunks_mut(TILE as usize * w).enumerate().map(|(i, c)| (i as i32, c)).collect();
        par_each(&mut bands, |(ty, band)| {
            let rows = TILE.min(ch - *ty * TILE) as usize;
            for tx in 0..tw {
                let Some(p) = tiles[(*ty * tw + tx) as usize] else { continue };
                let x0 = (tx * TILE) as usize;
                let cols = TILE.min(cw - tx * TILE) as usize;
                for ly in 0..rows {
                    let from = ly * TILE as usize;
                    band[ly * w + x0..ly * w + x0 + cols].copy_from_slice(&p[from..from + cols]);
                }
            }
        });
        (w, h, out)
    }

    /// Replaces the layer's pixels with `px` (premultiplied, `w * h`, row order) as an OPEN
    /// stroke: it can be thrown away with `abort_stroke` (nothing happened, no history) or kept
    /// with `end_stroke` (one undo step). This is what an effect's preview is. Only what really
    /// differs is written, and only inside the selection when there is one. False if `px` is the
    /// wrong size.
    pub fn write_pixels_open(&mut self, px: &[u32]) -> bool {
        let (w, h) = (self.w as usize, self.h as usize);
        if px.len() != w * h {
            return false;
        }
        self.begin_stroke();
        for y in 0..h {
            let ty = y as i32 / TILE;
            for tx in 0..self.tw {
                let x0 = (tx * TILE) as usize;
                let x1 = (x0 + TILE as usize).min(w);
                let new = &px[y * w + x0..y * w + x1];
                let same = match &self.tiles[(ty * self.tw + tx) as usize] {
                    Some(t) => {
                        let base = ((y as i32 - ty * TILE) * TILE) as usize;
                        t.pix[base..base + new.len()] == *new
                    }
                    None => new.iter().all(|&v| v == 0),
                };
                if !same {
                    self.write_row(y as i32, x0 as i32, new);
                }
            }
        }
        true
    }

    /// What an effect's previews start from: this layer's tiles (shared, nothing is copied) and
    /// its selection, as they are now. See `PreviewBase::prepare` and `show_prepared`.
    pub fn preview_base(&self) -> PreviewBase {
        PreviewBase {
            w: self.w,
            h: self.h,
            tw: self.tw,
            tiles: self.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.clone())).collect(),
            sel: self.sel.clone(),
        }
    }

    /// Shows a preview worked out by `PreviewBase::prepare` as an OPEN stroke, exactly like
    /// `write_pixels_open` would (keep it with `end_stroke`, drop it with `abort_stroke`), but
    /// without touching a pixel: each changed tile gets the prepared tile, a tile the previous
    /// preview changed and this one does not gets the original back. A previous preview of the
    /// same base stays open and is replaced; only the tiles that differ from it get new
    /// pictures. False (nothing changed) if the layer is no longer what `base` was taken from:
    /// the caller then uses `write_pixels_open`.
    pub fn show_prepared(&mut self, base: &PreviewBase, prep: PreparedPixels) -> bool {
        let n = self.tiles.len();
        if (base.w, base.h, prep.w, prep.h) != (self.w, self.h, self.w, self.h) || base.tiles.len() != n || prep.cells.len() != n {
            return false;
        }
        // Every tile must be the base's, either still in place or kept as this open stroke's backup.
        let matches_base = |i: usize, t: &Option<Box<Tile>>| match (t, &base.tiles[i]) {
            (None, None) => true,
            (Some(t), b) => match (&t.backup, b) {
                (Backup::None, Some(b)) => Arc::ptr_eq(&t.pix, b),
                (Backup::Copy(c), Some(b)) => Arc::ptr_eq(c, b),
                (Backup::Blank, None) => true,
                _ => false,
            },
            (None, Some(_)) => false,
        };
        if self.tiles.iter().enumerate().any(|(i, t)| !matches_base(i, t)) {
            return false;
        }
        if !self.in_stroke {
            self.begin_stroke();
        }
        let PreparedPixels { cells, .. } = prep;
        for (idx, cell) in cells.into_iter().enumerate() {
            let tile = &mut self.tiles[idx];
            match cell {
                Some((pix, changed)) => {
                    let tile = match tile {
                        Some(t) => t,
                        None => tile.insert(Box::new(Tile { pix: Arc::new(Vec::new()), backup: Backup::Blank, touch: IRect::EMPTY })),
                    };
                    if Arc::ptr_eq(&tile.pix, &pix) {
                        continue;
                    }
                    if matches!(tile.backup, Backup::None) {
                        tile.backup = Backup::Copy(tile.pix.clone());
                        tile.touch = IRect::EMPTY;
                    }
                    if !self.touched.contains(&idx) {
                        self.touched.push(idx);
                    }
                    let damage = tile.touch.union(changed);
                    tile.pix = pix;
                    tile.touch = changed;
                    mark_render(&mut self.render, self.tw, self.th, idx, damage);
                }
                // Same as the base: undo what an earlier preview did here, if anything, and
                // take the tile out of the open stroke (as `abort_stroke` does), so keeping
                // this preview leaves it alone.
                None => {
                    let Some(t) = tile.as_mut() else { continue };
                    let damage = std::mem::replace(&mut t.touch, IRect::EMPTY);
                    match std::mem::replace(&mut t.backup, Backup::None) {
                        Backup::None => continue,
                        Backup::Copy(before) => t.pix = before,
                        Backup::Blank => *tile = None,
                    }
                    if damage.x1 > damage.x0 && damage.y1 > damage.y0 {
                        mark_render(&mut self.render, self.tw, self.th, idx, damage);
                    }
                }
            }
        }
        true
    }

    /// The picture of grid cell (tx, ty): it and its neighbours, shared (see `TileWindow`).
    fn tile_window(&self, tx: i32, ty: i32) -> TileWindow {
        let part = |dx: i32, dy: i32| -> Option<Arc<Vec<u32>>> {
            let (x, y) = (tx + dx, ty + dy);
            if x < 0 || y < 0 || x >= self.tw || y >= self.th {
                return None;
            }
            self.tiles[(y * self.tw + x) as usize].as_ref().map(|t| t.pix.clone())
        };
        TileWindow { parts: std::array::from_fn(|k| part(k as i32 % 3 - 1, k as i32 / 3 - 1)) }
    }

    /// A new document with a copy of this one's pixels: no undo history, no selection.
    /// This layer's pixels on a canvas of `w` x `h` whose top-left corner is at (`x0`, `y0`) of
    /// this one (negative = the canvas grows to the left / top). What falls outside is cut off,
    /// new room is blank. No history and no selection: it is a fresh page.
    fn resized(&self, x0: i32, y0: i32, w: i32, h: i32) -> Doc {
        let mut doc = Doc::new(w, h);
        let ntw = doc.tw;
        for (i, tile) in self.tiles.iter().enumerate() {
            let Some(tile) = tile else { continue };
            let (ox, oy) = ((i as i32 % self.tw) * TILE, (i as i32 / self.tw) * TILE);
            // The part of this tile that is on the old canvas and lands on the new one.
            let (sx0, sx1) = (ox.max(x0), (ox + TILE).min(self.w).min(x0 + w));
            let (sy0, sy1) = (oy.max(y0), (oy + TILE).min(self.h).min(y0 + h));
            if sx0 >= sx1 || sy0 >= sy1 {
                continue;
            }
            for sy in sy0..sy1 {
                let src = &tile.pix[((sy - oy) * TILE) as usize..][..TILE as usize];
                let dy = sy - y0;
                let mut sx = sx0;
                while sx < sx1 {
                    let dx = sx - x0;
                    let (dtx, lx) = (dx / TILE, dx % TILE);
                    let n = (TILE - lx).min(sx1 - sx);
                    let run = &src[(sx - ox) as usize..][..n as usize];
                    if run.iter().any(|&p| p != 0) {
                        let idx = ((dy / TILE) * ntw + dtx) as usize;
                        let t = doc.tiles[idx].get_or_insert_with(|| Box::new(Tile::blank()));
                        let pix = Arc::make_mut(&mut t.pix);
                        pix[((dy % TILE) * TILE + lx) as usize..][..n as usize].copy_from_slice(run);
                    }
                    sx += n;
                }
            }
        }
        doc.render = fresh_render(&doc.tiles, doc.tw, doc.th);
        doc
    }

    pub fn duplicate_pixels(&self) -> Doc {
        let mut doc = Doc::new(self.w, self.h);
        for (slot, tile) in doc.tiles.iter_mut().zip(&self.tiles) {
            *slot = tile.as_ref().map(|t| Box::new(Tile { pix: t.pix.clone(), backup: Backup::None, touch: IRect::EMPTY }));
        }
        doc.render = self.render.iter().map(|m| RenderMeta { revision: m.revision, damage: IRect::EMPTY }).collect();
        doc
    }

}

/// A layer as an effect found it (`Doc::preview_base`): its tiles, shared with the layer, and
/// its selection. `Send`, so a preview's tiles are put together on the effect's worker thread
/// and the UI thread only swaps them in (`Doc::show_prepared`).
pub struct PreviewBase {
    w: i32,
    h: i32,
    tw: i32,
    tiles: Vec<Option<Arc<Vec<u32>>>>,
    sel: Selection,
}

/// A whole-layer preview against a `PreviewBase`: per grid cell, `None` where it equals the
/// base, otherwise the new tile and the box (tile coordinates) of the pixels that differ.
pub struct PreparedPixels {
    w: i32,
    h: i32,
    cells: Vec<Option<(Arc<Vec<u32>>, IRect)>>,
}

impl PreviewBase {
    /// The tiles `px` (premultiplied, `w * h`, row order) gives this layer: the same picture
    /// `Doc::write_pixels_open` makes (only selected pixels change when there is a selection),
    /// built on all cores. A tile that does not change is not copied. `None` if `px` is the
    /// wrong size.
    pub fn prepare(&self, px: &[u32]) -> Option<PreparedPixels> {
        let (w, h) = (self.w as usize, self.h as usize);
        if px.len() != w * h {
            return None;
        }
        let cells: Vec<usize> = (0..self.tiles.len()).collect();
        let cells = par_map(&cells, |&idx| self.prepare_tile(px, idx));
        Some(PreparedPixels { w: self.w, h: self.h, cells })
    }

    fn prepare_tile(&self, px: &[u32], idx: usize) -> Option<(Arc<Vec<u32>>, IRect)> {
        let w = self.w as usize;
        let (tx, ty) = (idx as i32 % self.tw, idx as i32 / self.tw);
        let (x0, y0) = (tx * TILE, ty * TILE);
        let cols = TILE.min(self.w - x0);
        let rows = TILE.min(self.h - y0);
        let base = self.tiles[idx].as_deref();
        let mut out: Option<Vec<u32>> = None;
        let mut changed = IRect::EMPTY;
        let mut runs: Vec<(i32, i32)> = Vec::new();
        for ly in 0..rows {
            let y = y0 + ly;
            runs.clear();
            if self.sel.is_active() {
                self.sel.runs(y, x0, x0 + cols, &mut |a, b| runs.push((a.max(x0), b.min(x0 + cols))));
            } else {
                runs.push((x0, x0 + cols));
            }
            let row = (ly * TILE) as usize;
            for &(a, b) in &runs {
                if a >= b {
                    continue;
                }
                let (la, lb) = ((a - x0) as usize, (b - x0) as usize);
                let new = &px[y as usize * w + a as usize..y as usize * w + b as usize];
                let old = |i: usize| base.map_or(0, |p| p[row + i]);
                let Some(first) = (0..new.len()).find(|&i| new[i] != old(la + i)) else { continue };
                let last = (0..new.len()).rev().find(|&i| new[i] != old(la + i)).unwrap_or(first);
                let dst = out.get_or_insert_with(|| base.map_or_else(|| vec![0; TILE_PIX], |p| p.clone()));
                dst[row + la..row + lb].copy_from_slice(new);
                changed = changed.union(IRect { x0: (la + first) as i32, y0: ly, x1: (la + last + 1) as i32, y1: ly + 1 });
            }
        }
        out.map(|pix| (Arc::new(pix), changed))
    }
}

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
    pub locked: bool,
}

/// Composite one layer's premultiplied pixel `px`, at `opacity`, over `out` (premultiplied
/// levels): the byte maths every flattened picture of the stack uses (`LayerStack::sample_area`,
/// and the Blend tool's pick-up from other layers, `brush::source`).
#[inline]
pub(crate) fn layer_over(out: &mut [u32; 4], px: u32, opacity: f64) {
    let mut src = px.to_ne_bytes();
    if opacity < 1.0 {
        for channel in &mut src {
            *channel = (*channel as f64 * opacity).round() as u8;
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

/// The pixels of some layers as they are now, bottom to top: each visible layer's opacity and
/// its tiles (shared, so taking it copies nothing; later edits copy on write). See
/// `LayerStack::layers_around`.
pub struct LayerTiles {
    pub opacity: f64,
    pub tiles: Vec<Option<Arc<Vec<u32>>>>,
}

/// Which layers of the stack to composite (see `LayerStack::sample_area_part`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum LayerPart {
    All,
    UpToActive,
    AboveActive,
}

impl LayerPart {
    fn includes(self, index: usize, active: usize) -> bool {
        match self {
            LayerPart::All => true,
            LayerPart::UpToActive => index <= active,
            LayerPart::AboveActive => index > active,
        }
    }
}

struct Layer {
    id: u64,
    name: String,
    visible: bool,
    opacity: f64,
    locked: bool,
    doc: Doc,
}

/// A layer stack that keeps the old single-document API pointed at the selected paint layer.
/// This lets the stroke, transform, fill and undo engines continue to work unchanged while the
/// renderer composites every visible layer. The stack may hold no layers at all: it is then
/// just transparent.
/// Renderer-neutral view of a tile. Pixel storage is shared while preparing an upload; the
/// renderer owns its GBytes allocation so a displayed texture cannot force document copy-on-write.
#[derive(Clone, Copy)]
pub(crate) struct TileRenderMetadata {
    pub document_id: u64,
    pub layer_id: u64,
    pub tile_index: usize,
    pub revision: u64,
    pub tile_grid: (i32, i32),
}

pub struct TileRenderData {
    pub tile_index: usize,
    pub revision: u64,
    /// Changed part of the picture (picture coordinates, 0..BUF); EMPTY = unknown / all of it.
    pub damage: IRect,
    /// The tile and its neighbours: the BUF x BUF picture is built from them on upload.
    pub pixels: TileWindow,
    pub tile_grid: (i32, i32),
    pub canvas_size: (i32, i32),
}

pub struct LayerStack {
    layers: Vec<Layer>, // bottom -> top
    active: usize,
    next_id: u64,
    revision: u64,
    /// Unique identity for this document lifetime; guards late worker results across document swaps.
    document_id: u64,
    /// Stands in for the selected layer while there are none. It gives the canvas its size and
    /// is never drawn or saved; `ensure_layer` makes a real layer before anything is edited.
    empty: Doc,
    /// Global history, oldest first, across all layers: pixel steps name the layer they belong
    /// to; layer creations and deletions are steps of their own. Undo walks it backwards whichever
    /// layer is selected; `future` is the redo side.
    history: Vec<Step>,
    future: Vec<Step>,
    /// The layer the last undo / redo changed (its `changes` are what the ripple shows); `None`
    /// after a step that added or removed layers (no ripple).
    last_changed: Option<u64>,
    /// The last resize, undo or redo moved the canvas's corner: where the old top-left corner
    /// went, in the new coordinates (the view moves along so the picture stays put on screen).
    /// Taken by `take_canvas_shift`.
    canvas_shift: Option<(i32, i32)>,
}

/// One step of the global history (see `LayerStack::flip`).
enum Step {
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
}

struct CanvasStep {
    docs: Vec<(u64, Doc)>,
    empty: Doc,
    sel: Selection,
    shift: (i32, i32),
}

/// The global history keeps at most this many step ids (each layer trims its own steps anyway;
/// ids whose step is gone are skipped).
const MAX_GLOBAL_HISTORY: usize = 1 << 16;

impl LayerStack {
    pub fn new(w: i32, h: i32) -> Self {
        LayerStack {
            layers: vec![Layer { id: 1, name: "Layer 1".into(), visible: true, opacity: 1.0, locked: false, doc: Doc::new(w, h) }],
            active: 0,
            next_id: 2,
            revision: 1,
            document_id: next_document_id(),
            empty: Doc::new(w, h),
            history: Vec::new(),
            future: Vec::new(),
            last_changed: None,
            canvas_shift: None,
        }
    }

    /// What a new drawing starts as: "Layer 1", filled with the `paper` colour, with an empty
    /// "Layer 2" above it selected, so the first strokes go on the drawing layer and not on the paper.
    pub fn with_paper(w: i32, h: i32, paper: (u8, u8, u8)) -> Self {
        let layer = |id: u64, doc: Doc| Layer { id, name: format!("Layer {id}"), visible: true, opacity: 1.0, locked: false, doc };
        LayerStack {
            layers: vec![layer(1, Doc::paper(w, h, paper)), layer(2, Doc::new(w, h))],
            active: 1,
            next_id: 3,
            revision: 1,
            document_id: next_document_id(),
            empty: Doc::new(w, h),
            history: Vec::new(),
            future: Vec::new(),
            last_changed: None,
            canvas_shift: None,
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
            next_id,
            revision: 1,
            document_id: next_document_id(),
            empty: Doc::new(w, h),
            history: Vec::new(),
            future: Vec::new(),
            last_changed: None,
            canvas_shift: None,
        }
    }

    /// Capture an immutable, revision-tagged source for an asynchronous save. Tile data is
    /// shared by reference count; the next edit to a shared tile performs copy-on-write.
    pub fn snapshot_shared(&self) -> SnapshotSource {
        let (w, h) = (self.active_doc().width() as u32, self.active_doc().height() as u32);
        SnapshotSource {
            w,
            h,
            active: self.active,
            state_id: self.state_id(),
            document_id: self.document_id,
            document_revision: self.revision,
            layers: self.layers.iter().map(|layer| LayerSnapshot {
                name: layer.name.clone(),
                visible: layer.visible,
                locked: layer.locked,
                opacity: layer.opacity,
                tw: layer.doc.tw as usize,
                tiles: layer.doc.tiles.iter().map(|tile| tile.as_ref().map(|tile| tile.pix.clone())).collect(),
            }).collect(),
        }
    }

    /// Synchronous convenience for tests and non-UI callers. UI saves must use `snapshot_shared`
    /// and prepare the result on a worker.
    #[cfg(test)]
    pub fn snapshot(&self) -> Snapshot {
        self.snapshot_shared().prepare().expect("snapshot preparation failed")
    }

    /// The visible layers composited, as straight-alpha RGBA8: transparency stays transparent.
    ///
    /// Work a tile-row at a time rather than calling `pixel_at` for every output pixel. The
    /// latter repeatedly walks the layer list and resolves each layer's tile index; this path
    /// resolves the visible layer tiles once, skips empty tiles, and distributes independent
    /// output tile-rows across the CPU workers. It deliberately uses the same integer blend
    /// arithmetic as `pixel_at`, so this is an execution optimisation, not a colour change.
    #[cfg(test)]
    pub fn composite_rgba(&self) -> Vec<u8> {
        let (w, h) = (self.active_doc().width(), self.active_doc().height());
        let (tw, th) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
        let row_bytes = w as usize * 4;
        let mut out = vec![0u8; row_bytes * h as usize];

        // Keep only plain pixel-slice references in the worker closure. In particular, do not
        // capture Tile and its editing/history bookkeeping across worker threads.
        struct CompositeLayer<'a> {
            opacity: f64,
            tiles: Vec<Option<&'a [u32]>>,
        }
        let layers: Vec<CompositeLayer<'_>> = self
            .layers
            .iter()
            .filter(|layer| layer.visible)
            .map(|layer| CompositeLayer {
                opacity: layer.opacity,
                tiles: layer.doc.tiles.iter().map(|tile| tile.as_ref().map(|t| t.pix.as_slice())).collect(),
            })
            .collect();

        let mut bands: Vec<(i32, &mut [u8])> = out
            .chunks_mut(TILE as usize * row_bytes)
            .enumerate()
            .map(|(ty, band)| (ty as i32, band))
            .collect();
        debug_assert_eq!(bands.len() as i32, th);

        par_each(&mut bands, |(ty, band)| {
            let rows = band.len() / row_bytes;
            for tx in 0..tw {
                let tile_index = (*ty * tw + tx) as usize;
                let x0 = tx * TILE;
                let cols = TILE.min(w - x0) as usize;
                for layer in &layers {
                    let Some(pix) = layer.tiles[tile_index] else { continue };
                    let adjust_opacity = layer.opacity < 1.0;
                    let opacity = layer.opacity.clamp(0.0, 1.0);
                    for ly in 0..rows {
                        let src_row = ly * TILE as usize;
                        let dst_row = ly * row_bytes + x0 as usize * 4;
                        for lx in 0..cols {
                            let mut src = pix[src_row + lx].to_ne_bytes();
                            if adjust_opacity {
                                for channel in &mut src {
                                    *channel = (*channel as f64 * opacity).round() as u8;
                                }
                            }

                            let o = dst_row + lx * 4;
                            let inv = 255u32 - src[3] as u32;
                            for channel in 0..4 {
                                let dst = band[o + channel] as u32;
                                band[o + channel] = (src[channel] as u32 + (dst * inv + 127) / 255).min(255) as u8;
                            }
                        }
                    }
                }

                // Convert the completed tile segment from premultiplied to straight alpha.
                for ly in 0..rows {
                    let row = ly * row_bytes + x0 as usize * 4;
                    for lx in 0..cols {
                        let o = row + lx * 4;
                        let [r, g, b, a] = band[o..o + 4].try_into().expect("four-byte pixel");
                        if a != 0 {
                            band[o..o + 4].copy_from_slice(&unpremultiply(r, g, b, a));
                        }
                    }
                }
            }
        });
        out
    }

    #[allow(dead_code)]
    pub fn from_doc(doc: Doc) -> Self {
        let (w, h) = (doc.width(), doc.height());
        let mut stack = Self::new(w, h);
        stack.layers[0].doc = doc;
        stack
    }

    fn active_doc(&self) -> &Doc {
        self.layers.get(self.active).map_or(&self.empty, |l| &l.doc)
    }

    fn active_doc_mut(&mut self) -> &mut Doc {
        match self.layers.get_mut(self.active) {
            Some(layer) => &mut layer.doc,
            None => &mut self.empty,
        }
    }

    /// The selection belongs to the drawing, not to a layer: it lives in the doc being edited
    /// (every paint operation clips to its own doc's) and goes along whenever another layer is
    /// selected. The other layers hold an empty stand-in. This takes it out of the active doc...
    fn take_selection(&mut self) -> Selection {
        let doc = self.active_doc_mut();
        let blank = Selection::new(doc.w, doc.h);
        std::mem::replace(&mut doc.sel, blank)
    }

    /// ...and this puts it into the (now) active one.
    fn put_selection(&mut self, sel: Selection) {
        self.active_doc_mut().sel = sel;
    }

    /// Undo / redo on layer `index`, which may not be the selected one: the live selection
    /// visits it for the step (a selection step swaps it), then comes back.
    fn step_on(&mut self, index: usize, f: impl FnOnce(&mut Doc) -> bool) -> bool {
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

    pub fn layers(&self) -> Vec<LayerInfo> {
        self.layers.iter().enumerate().map(|(index, l)| LayerInfo {
            index,
            id: l.id,
            name: l.name.clone(),
            visible: l.visible,
            selected: index == self.active,
            locked: l.locked,
        }).collect()
    }

    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Tiles the renderer pictures, over all visible layers: those `tile_render_metadata` gives
    /// (painted ones, and blank ones a neighbour's pixels show in the border of).
    pub(crate) fn tile_count(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.visible)
            .map(|layer| layer.doc.render.iter().filter(|meta| meta.revision != 0).count())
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
            crate::perf::format_bytes((tiles * TILE_PIX * 4) as u64),
            crate::perf::format_bytes(undo_bytes as u64),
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

    /// Changes only when layer membership/order/visibility metadata changes, not when pixels are
    /// painted. The renderer uses it to decide when the visible cache membership needs pruning.
    pub(crate) fn render_structure_stamp(&self) -> u64 {
        self.revision
    }

    /// The stable id of the layer at `index` (it survives reordering; renderer caches key on it).
    pub(crate) fn layer_id(&self, index: usize) -> Option<u64> {
        self.layers.get(index).map(|layer| layer.id)
    }

    /// Stable ids used by tests to verify layer identity survives reordering.
    #[cfg(test)]
    pub fn layer_ids(&self) -> Vec<u64> {
        self.layers.iter().map(|layer| layer.id).collect()
    }



    /// Cheap revision metadata for renderer cache hits. This avoids cloning an `Arc` for every
    /// visible tile on frames where only a small subset has changed.
    pub(crate) fn tile_render_metadata(
        &self,
        layer_index: usize,
        tx: i32,
        ty: i32,
    ) -> Option<TileRenderMetadata> {
        if tx < 0 || ty < 0 {
            return None;
        }
        let layer = self.layers.get(layer_index)?;
        if !layer.visible || tx >= layer.doc.tw || ty >= layer.doc.th {
            return None;
        }
        let tile_index = (ty * layer.doc.tw + tx) as usize;
        let meta = layer.doc.render.get(tile_index)?;
        if meta.revision == 0 {
            return None; // blank, and nothing of a neighbour shows in its border
        }
        Some(TileRenderMetadata {
            document_id: self.document_id,
            layer_id: layer.id,
            tile_index,
            revision: meta.revision,
            tile_grid: (layer.doc.tw, layer.doc.th),
        })
    }

    /// Read-only pixel source for the renderer. Texture creation and caching are deliberately
    /// owned by the UI/rendering layer, not by `Doc` or `LayerStack`.
    pub fn tile_render_data(&self, layer_index: usize, tx: i32, ty: i32) -> Option<TileRenderData> {
        if tx < 0 || ty < 0 {
            return None;
        }
        let layer = self.layers.get(layer_index)?;
        if !layer.visible {
            return None;
        }
        let doc = &layer.doc;
        if tx >= doc.tw || ty >= doc.th {
            return None;
        }
        let tile_index = (ty * doc.tw + tx) as usize;
        let meta = *doc.render.get(tile_index)?;
        if meta.revision == 0 {
            return None;
        }
        Some(TileRenderData {
            tile_index,
            revision: meta.revision,
            damage: meta.damage,
            pixels: doc.tile_window(tx, ty),
            tile_grid: (doc.tw, doc.th),
            canvas_size: (doc.w, doc.h),
        })
    }

    /// Return renderer data and consume the accumulated damage rectangle. Damage is metadata
    /// only: keeping it here preserves the document/renderer boundary while allowing GTK to
    /// submit partial texture updates for small brush edits.
    pub(crate) fn take_tile_render_data(
        &mut self,
        layer_index: usize,
        tx: i32,
        ty: i32,
    ) -> Option<TileRenderData> {
        let data = self.tile_render_data(layer_index, tx, ty)?;
        let meta = self.layers.get_mut(layer_index)?.doc.render.get_mut(data.tile_index)?;
        meta.damage = IRect::EMPTY;
        Some(data)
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

    /// Changes whenever what the visible layers add up to may have: any pixel of any layer, a
    /// layer shown, hidden, added, removed or moved.
    pub fn composite_stamp(&self) -> u64 {
        let mut h = PIXEL_GEN.load(AtomicOrdering::Relaxed) ^ self.revision.rotate_left(32);
        for l in &self.layers {
            h = h.wrapping_mul(0x0000_0100_0000_01B3)
                ^ (l.id << 1 | l.visible as u64)
                ^ l.opacity.to_bits().rotate_left(17);
        }
        h
    }

    /// The visible layers composited as premultiplied RGBA8 for a `w` x `h` grid of pixels (row
    /// by row). Each pixel is the mean of `n` x `n` points spread evenly over it, and `at(x, y)`
    /// says which canvas point lies under the point (x, y) of the grid (a pixel's middle is
    /// (i, j)); each point is the canvas pixel that contains it, exactly (nearest neighbour, never
    /// blended with its neighbours). With `n` = 1 that is plain hard pixels; a bigger `n` smooths
    /// a view that shows several canvas pixels per screen pixel. What is outside the canvas is
    /// transparent. Rows are done on all cores, from the tile buffers.
    #[allow(dead_code)]
    pub fn sample_area(&self, w: usize, h: usize, n: usize, at: impl Fn(f64, f64) -> (f64, f64) + Send + Sync) -> Vec<u8> {
        self.sample_area_part(w, h, n, LayerPart::All, at)
    }

    /// `sample_area` for only part of the stack: every visible layer, those up to and including the
    /// selected one, or those above it (a floating transform is drawn between the last two).
    pub fn sample_area_part(&self, w: usize, h: usize, n: usize, part: LayerPart, at: impl Fn(f64, f64) -> (f64, f64) + Send + Sync) -> Vec<u8> {
        let (cw, ch) = (self.width(), self.height());
        let tw = self.tile_grid().0;
        let n = n.clamp(1, 8);
        let active = self.active;
        struct SampleLayer<'a> {
            opacity: f64,
            tiles: Vec<Option<&'a [u32]>>,
        }
        let layers: Vec<SampleLayer<'_>> = self
            .layers
            .iter()
            .enumerate()
            .filter(|(i, l)| l.visible && part.includes(*i, active))
            .map(|(_, l)| SampleLayer {
                opacity: l.opacity.clamp(0.0, 1.0),
                tiles: l.doc.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_slice())).collect(),
            })
            .collect();
        // The sub-samples of one pixel, as offsets from its middle (in pixels): n x n, evenly spread.
        let offsets: Vec<f64> = (0..n).map(|k| (k as f64 + 0.5) / n as f64 - 0.5).collect();
        let rows: Vec<usize> = (0..h).collect();
        let bands = par_map(&rows, |&j| {
            let mut row = vec![0u8; w * 4];
            for i in 0..w {
                // Premultiplied channels add up exactly (the mean of premultiplied colours is the
                // colour of the area), so a half-covered edge or a translucent pixel needs no
                // special case and nothing is blended twice.
                let mut sum = [0u32; 4];
                for &oy in &offsets {
                    for &ox in &offsets {
                        let (fx, fy) = at(i as f64 + ox, j as f64 + oy);
                        if !(fx >= 0.0 && fy >= 0.0) {
                            continue; // left of or above the canvas (or not a number)
                        }
                        let (x, y) = (fx as i32, fy as i32); // (not negative: truncating is flooring)
                        if x >= cw || y >= ch {
                            continue;
                        }
                        let (tx, ty) = (x / TILE, y / TILE);
                        let ti = (ty * tw + tx) as usize;
                        let px = ((y - ty * TILE) * TILE + (x - tx * TILE)) as usize;
                        let mut out = [0u32; 4];
                        for layer in &layers {
                            let Some(pix) = layer.tiles[ti] else { continue };
                            layer_over(&mut out, pix[px], layer.opacity);
                        }
                        for k in 0..4 {
                            sum[k] += out[k];
                        }
                    }
                }
                let count = (n * n) as u32;
                for k in 0..4 {
                    row[i * 4 + k] = ((sum[k] + count / 2) / count) as u8;
                }
            }
            row
        });
        bands.concat()
    }

    /// The visible layers below the selected one and those above it (bottom to top), and the
    /// selected layer's own opacity: what a brush that picks paint up from other layers sees
    /// around the layer it paints on.
    pub fn layers_around(&self) -> (Vec<LayerTiles>, Vec<LayerTiles>, f64) {
        let take = |range: &mut dyn Iterator<Item = &Layer>| -> Vec<LayerTiles> {
            range
                .filter(|l| l.visible)
                .map(|l| LayerTiles {
                    opacity: if l.opacity.is_finite() { l.opacity.clamp(0.0, 1.0) } else { 1.0 },
                    tiles: l.doc.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.clone())).collect(),
                })
                .collect()
        };
        let n = self.layers.len();
        let active = self.active.min(n);
        let below = take(&mut self.layers[..active].iter());
        let above = take(&mut self.layers[(active + 1).min(n)..].iter());
        (below, above, self.layer_opacity(self.active))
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

    pub fn select_layer(&mut self, index: usize) -> bool {
        self.sync_history(); // the steps made on the layer being left are recorded in order
        let Some(layer) = self.layers.get(index) else { return false };
        if layer.locked || self.active == index { return false; }
        let sel = self.take_selection();
        self.active = index;
        self.put_selection(sel);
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
        let sel = self.take_selection();
        self.layers.insert(index + 1, copy);
        self.active = index + 1;
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Exists { id, select: before });
        true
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

    pub fn move_layer(&mut self, from: usize, to: usize) -> bool {
        self.sync_history();
        if from >= self.layers.len() || to >= self.layers.len() || from == to {
            return false;
        }
        let active_id = self.layers[self.active].id;
        let layer = self.layers.remove(from);
        self.layers.insert(to, layer);
        self.active = self.layers.iter().position(|l| l.id == active_id).unwrap_or(0);
        self.revision = self.revision.wrapping_add(1);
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
        self.merge_range(index - 1, index);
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
        self.merge_range(0, index);
        Ok(())
    }

    /// Composite layers `lo..=hi` (bottom first, each at its own opacity) into one new layer
    /// that takes their place with the bottom layer's name. Checks are the caller's.
    fn merge_range(&mut self, lo: usize, hi: usize) {
        // The same scaling `LayerStack::pixel_at` applies to a translucent layer.
        let faded = |p: u32, k: f64| -> u32 {
            if k >= 1.0 {
                return p;
            }
            let mut b = p.to_ne_bytes();
            for c in &mut b {
                *c = (*c as f64 * k.clamp(0.0, 1.0)).round() as u8;
            }
            u32::from_ne_bytes(b)
        };
        let bottom = &self.layers[lo];
        let mut merged = bottom.doc.duplicate_pixels();
        if bottom.opacity < 1.0 {
            for tile in merged.tiles.iter_mut().flatten() {
                for p in Arc::make_mut(&mut tile.pix).iter_mut() {
                    *p = faded(*p, bottom.opacity);
                }
            }
        }
        for above in &self.layers[lo + 1..=hi] {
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
        let mut steps = Vec::with_capacity(hi - lo + 2);
        for at in (lo..=hi).rev() {
            let layer = Box::new(self.layers.remove(at));
            steps.push(Step::Gone { layer, at, select: if at == hi { before } else { None } });
        }
        self.layers.insert(lo, joined);
        steps.push(Step::Exists { id, select: None });
        self.active = lo;
        self.put_selection(sel);
        self.revision = self.revision.wrapping_add(1);
        self.record(Step::Group(steps));
    }

    pub fn rename_layer(&mut self, index: usize, name: &str) -> bool {
        let Some(layer) = self.layers.get_mut(index) else { return false };
        let name = name.trim();
        if name.is_empty() || layer.name == name { return false; }
        layer.name = name.chars().take(48).collect();
        self.revision = self.revision.wrapping_add(1);
        true
    }

    pub fn invert_layer(&mut self, index: usize) -> bool {
        self.sync_history();
        let changed = self.layers.get_mut(index).is_some_and(|l| l.doc.invert_colors());
        self.sync_history();
        changed
    }

    pub fn recolor_layer(&mut self, index: usize, rgb: (u8, u8, u8)) -> bool {
        self.sync_history();
        let changed = self.layers.get_mut(index).is_some_and(|l| l.doc.recolor(rgb));
        self.sync_history();
        changed
    }

    // ---- global history ----------------------------------------------------

    /// Record, in the global history, every step the layers pushed since the last call. Edits
    /// only reach the selected layer (through `DerefMut`) or a layer named by index (whose
    /// methods call this before and after), so the order is exact. A new step anywhere ends
    /// every layer's redo branch, as it would in a single history.
    fn sync_history(&mut self) {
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
    fn end_redo_branch(&mut self) {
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
    fn begin_structural(&mut self) {
        self.sync_history();
        self.end_redo_branch();
    }

    /// Log a structural step made after `begin_structural`.
    fn record(&mut self, step: Step) {
        self.history.push(step);
        if self.history.len() > MAX_GLOBAL_HISTORY {
            self.history.remove(0);
        }
    }

    fn active_id(&self) -> Option<u64> {
        self.layers.get(self.active).map(|l| l.id)
    }

    /// Select the layer with id `id` if it is there, else the one at `fallback` (clamped).
    fn select_after_flip(&mut self, id: Option<u64>, fallback: usize) {
        self.active = id
            .and_then(|id| self.layers.iter().position(|l| l.id == id))
            .unwrap_or_else(|| fallback.min(self.layers.len().saturating_sub(1)));
    }

    /// Undo (`redo` false) or redo one step. Returns the step that reverses it, or `None` when
    /// the step could not be applied (its layer is gone, or its own history dropped it).
    fn flip(&mut self, step: Step, redo: bool) -> Option<Step> {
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
            Step::Group(steps) => {
                // Applied last to first; the reverse group is then stored in that order, so
                // flipping it again (also last to first) replays the original order.
                let flipped: Vec<Step> = steps.into_iter().rev().filter_map(|s| self.flip(s, redo)).collect();
                (!flipped.is_empty()).then_some(Step::Group(flipped))
            }
        }
    }

    /// Resize the canvas to `w` x `h` with its top-left corner at (`x0`, `y0`) of the current one
    /// (negative grows it to the left / top): every layer is cut or extended alike, the selection
    /// is dropped. One undo step. False if nothing changed or a stroke is open.
    pub fn resize_canvas(&mut self, x0: i32, y0: i32, w: i32, h: i32) -> bool {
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
                let fresh = l.doc.resized(x0, y0, w, h);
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

    /// Where the old top-left corner went after the last resize / undo / redo that moved it.
    pub fn take_canvas_shift(&mut self) -> Option<(i32, i32)> {
        self.canvas_shift.take()
    }

    /// Is a stroke (or an effect preview) open on any layer? The history is locked meanwhile.
    fn history_locked(&self) -> bool {
        self.layers.iter().any(|l| l.doc.in_stroke)
    }

    /// Undo the most recent step on any layer (the selected layer stays selected).
    pub fn undo(&mut self) -> bool {
        if self.history_locked() {
            return false;
        }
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

    pub fn layer_alpha_to_selection(&mut self, index: usize) -> bool {
        self.sync_history();
        let Some(source) = self.layers.get(index) else { return false };
        let (w, h) = (source.doc.width(), source.doc.height());
        // Runs of opaque-ish pixels straight from the tiles: no per-pixel lookups, no w*h flags.
        let rows = source.doc.alpha_runs();
        let selection = crate::select::Selection::from_runs(w, h, &rows);
        self.active_doc_mut().set_selection_from_alpha(selection)
    }
}

impl Deref for LayerStack {
    type Target = Doc;
    fn deref(&self) -> &Self::Target { self.active_doc() }
}

impl DerefMut for LayerStack {
    fn deref_mut(&mut self) -> &mut Self::Target { self.active_doc_mut() }
}

/// Build tile data from decoded RGBA8 pixels. See `data_from_pixels`. (Only the tests decode
/// to RGBA now: the loaders hand their pixels to `data_from_pixels` as they are.)
#[cfg(test)]
pub fn data_from_rgba(w: i32, h: i32, rgba: &[u8]) -> DocData {
    data_from_pixels(w, h, 4, rgba)
}

/// Build tile data straight from decoded pixels with `ch` interleaved 8-bit channels per pixel
/// (1 = grey, 2 = grey + alpha, 3 = RGB, 4 = RGBA), so a decoder's output never has to be
/// expanded to RGBA first (that would be a serial pass over, and a copy of, the whole image).
/// Runs on a worker thread and spreads the tiles over all cores. Only fully transparent pixels
/// are "blank" (and cost nothing): white is a colour like any other.
pub fn data_from_pixels(w: i32, h: i32, ch: usize, px: &[u8]) -> DocData {
    assert!((1..=4).contains(&ch), "unsupported channel count");
    assert_eq!(px.len(), w as usize * h as usize * ch);
    let (tw, th) = ((w + TILE - 1) / TILE, (h + TILE - 1) / TILE);
    let n = (tw * th) as i32;
    let mut slots: Vec<(i32, Option<Vec<u32>>)> = (0..n).map(|i| (i, None)).collect();
    // Dynamic scheduling: all-paper tiles finish instantly, dense ones take a while.
    par_each(&mut slots, |(i, slot)| *slot = build_tile(*i % tw, *i / tw, w, h, ch, px));
    DocData { w, h, tiles: slots.into_iter().map(|(_, t)| t).collect() }
}

/// One tile, None if it is all paper.
fn build_tile(tx: i32, ty: i32, w: i32, h: i32, ch: usize, px: &[u8]) -> Option<Vec<u32>> {
    let (ox, oy) = (tx * TILE, ty * TILE);
    let (bx0, bx1) = (0, (w - ox).min(TILE));
    if bx0 >= bx1 {
        return None;
    }
    let mut buf = vec![0u32; TILE_PIX];
    let mut any = false;
    for by in 0..TILE {
        let gy = oy + by;
        if gy >= h {
            continue;
        }
        let row = gy as usize * w as usize;
        for bx in bx0..bx1 {
            let i = (row + (ox + bx) as usize) * ch;
            let (r, g, b, a) = match ch {
                1 => (px[i], px[i], px[i], 255),
                2 => (px[i], px[i], px[i], px[i + 1]),
                3 => (px[i], px[i + 1], px[i + 2], 255),
                _ => (px[i], px[i + 1], px[i + 2], px[i + 3]),
            };
            let v = match a {
                0 => 0,
                255 => pixel(r, g, b, 255),
                _ => {
                    let m = |c: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
                    pixel(m(r), m(g), m(b), a)
                }
            };
            if v != 0 {
                any = true;
                buf[(by * TILE + bx) as usize] = v;
            }
        }
    }
    any.then_some(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    const INK: u32 = 0x0101_0101;

    #[test]
    fn a_new_drawing_has_white_paper_and_a_drawing_layer() {
        let mut stack = LayerStack::with_paper(48, 48, (255, 255, 255));
        assert_eq!(stack.layer_count(), 2);
        let layers = stack.layers();
        assert_eq!((layers[0].name.as_str(), layers[1].name.as_str()), ("Layer 1", "Layer 2"));
        assert!(layers[1].selected, "drawing goes on the top layer");
        assert_eq!(stack.pixel_at(10, 10), crate::tool::pixel(255, 255, 255, 255));
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 8, y0: 8, x1: 20, y1: 20 }, INK);
        assert!(stack.end_stroke());
        assert!(stack.undo());
        assert!(!stack.undo(), "the paper is not an undo step");
        assert_eq!(stack.pixel_at(10, 10), crate::tool::pixel(255, 255, 255, 255));
        // Any paper colour, opaque.
        let tinted = LayerStack::with_paper(48, 48, (240, 230, 200));
        assert_eq!(tinted.pixel_at(47, 47), crate::tool::pixel(240, 230, 200, 255));
    }

    /// Undo and redo walk one history across all layers, whichever layer is selected.
    #[test]
    fn resizing_the_canvas_moves_every_layer_and_undoes_in_one_step() {
        let mut stack = LayerStack::new(300, 200);
        stack.add_layer();
        let mark = |stack: &mut LayerStack, x: i32, y: i32| {
            stack.begin_stroke();
            stack.fill_rect(IRect { x0: x, y0: y, x1: x + 1, y1: y + 1 }, INK);
            assert!(stack.end_stroke());
        };
        mark(&mut stack, 10, 10); // top layer
        assert!(stack.select_layer(0));
        mark(&mut stack, 299, 199); // bottom layer, the last pixel
        // Grow 40 px to the left and 300 px up (across tile borders), cut 100 px on the right.
        assert!(stack.resize_canvas(-40, -300, 240, 500));
        assert_eq!(stack.take_canvas_shift(), Some((40, 300)));
        assert_eq!((stack.width(), stack.height()), (240, 500));
        assert_eq!(stack.pixel_at(50, 310), INK, "the top layer's pixel moved with the corner");
        assert_eq!(stack.layers[1].doc.pixel_at(50, 310), INK);
        assert_eq!(stack.layers[0].doc.pixel_at(50, 310), 0);
        let others = (0..240).flat_map(|x| (0..500).map(move |y| (x, y))).filter(|&(x, y)| stack.pixel_at(x, y) != 0).count();
        assert_eq!(others, 1, "the bottom layer's pixel was cut off, nothing else appeared");
        // Painting at the new size, then undo walks back through it and the resize.
        mark(&mut stack, 0, 0);
        assert!(stack.undo());
        assert_eq!(stack.take_canvas_shift(), None);
        assert!(stack.undo());
        assert_eq!(stack.take_canvas_shift(), Some((-40, -300)));
        assert_eq!((stack.width(), stack.height()), (300, 200));
        assert_eq!(stack.pixel_at(10, 10), INK);
        assert_eq!(stack.pixel_at(299, 199), INK);
        assert!(stack.undo(), "the strokes before the resize are still there to undo");
        assert!(stack.redo() && stack.redo());
        assert_eq!(stack.take_canvas_shift(), Some((40, 300)));
        assert_eq!((stack.width(), stack.height()), (240, 500));
        assert!(stack.redo() && stack.pixel_at(0, 0) == INK, "the stroke made at the new size comes back");
        assert!(!stack.resize_canvas(0, 0, 240, 500), "the same size is no step");
    }

    #[test]
    fn undo_and_redo_are_global_across_layers() {
        let mut stack = LayerStack::new(48, 48);
        stack.add_layer(); // layer 1 (top), selected
        let mark = |stack: &mut LayerStack, x: i32| {
            stack.begin_stroke();
            stack.fill_rect(IRect { x0: x, y0: 0, x1: x + 4, y1: 4 }, INK);
            assert!(stack.end_stroke());
        };
        let painted = |stack: &LayerStack, layer: usize, x: i32| {
            let doc = &stack.layers[layer].doc;
            doc.tiles[0].as_ref().is_some_and(|t| t.pix[x as usize + 1] != 0)
        };
        mark(&mut stack, 0); // top: A
        assert!(stack.select_layer(0));
        mark(&mut stack, 10); // bottom: B
        assert!(stack.select_layer(1));
        mark(&mut stack, 20); // top: C

        // From the top layer: C, then B (on the bottom layer, not selected), then A.
        assert!(stack.undo());
        assert!(!painted(&stack, 1, 20) && painted(&stack, 0, 10));
        assert!(stack.undo());
        assert!(!painted(&stack, 0, 10), "the bottom layer's stroke is undone from the top layer");
        assert_eq!(stack.active_index(), 1, "undo leaves the selected layer selected");
        assert!(painted(&stack, 1, 0));
        assert!(stack.undo());
        assert!(!painted(&stack, 1, 0));
        assert!(stack.can_undo(), "making the top layer is a step too");

        // Redo in the same order, from the bottom layer this time.
        assert!(stack.select_layer(0));
        assert!(stack.redo() && painted(&stack, 1, 0));
        assert!(stack.redo() && painted(&stack, 0, 10));
        // A new step anywhere ends every layer's redo branch.
        mark(&mut stack, 30);
        assert!(!stack.redo(), "a new stroke ends the redo branch on every layer");
        assert!(!painted(&stack, 1, 20));
        assert!(stack.undo());
        assert!(!painted(&stack, 0, 30));
        assert!(stack.undo() && !painted(&stack, 0, 10));
    }

    /// Creating and deleting layers are undo steps; a deleted layer comes back with its history.
    #[test]
    fn layer_creation_and_deletion_are_undone() {
        let mut stack = LayerStack::new(48, 48);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, INK);
        assert!(stack.end_stroke());
        stack.add_layer();
        let top = stack.layer_ids()[1];
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 8, y0: 0, x1: 12, y1: 4 }, INK);
        assert!(stack.end_stroke());
        assert!(stack.delete_layer(1));
        assert_eq!(stack.layer_count(), 1);

        assert!(stack.undo(), "the deletion is undone");
        assert_eq!(stack.layer_ids()[1], top);
        assert_eq!(stack.active_index(), 1, "the deleted layer was selected: it is again");
        assert!(stack.layers[1].doc.tiles[0].is_some());
        assert!(stack.undo(), "then its stroke");
        assert!(stack.layers[1].doc.tiles[0].as_ref().is_none_or(|t| t.pix[9] == 0));
        assert!(stack.undo(), "then its creation");
        assert_eq!(stack.layer_count(), 1);
        assert_eq!(stack.active_index(), 0);
        assert!(stack.undo(), "then the first stroke");
        assert!(!stack.undo() && !stack.can_undo());

        assert!(stack.redo() && stack.redo(), "stroke, then the layer");
        assert_eq!(stack.layer_ids(), vec![1, top]);
        assert!(stack.redo() && stack.layers[1].doc.tiles[0].as_ref().is_some_and(|t| t.pix[9] != 0));
        assert!(stack.redo() && stack.layer_count() == 1, "and the deletion again");
        assert!(!stack.redo());

        // A new action ends the redo branch, layer steps included.
        assert!(stack.undo() && stack.layer_count() == 2);
        stack.add_layer();
        assert!(!stack.redo());
    }

    /// Duplicating and merging down undo in one step each.
    #[test]
    fn duplicate_and_merge_are_undone() {
        let mut stack = LayerStack::new(48, 48);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, INK);
        assert!(stack.end_stroke());
        assert!(stack.duplicate_layer(0));
        assert_eq!(stack.layer_count(), 2);
        let ids = stack.layer_ids();
        assert!(stack.merge_down(1).is_ok());
        assert_eq!(stack.layer_count(), 1);
        assert!(stack.undo(), "the merge is undone in one step");
        assert_eq!(stack.layer_ids(), ids);
        assert_eq!(stack.active_index(), 1);
        assert!(stack.redo() && stack.layer_count() == 1);
        assert!(stack.undo() && stack.undo(), "the merge, then the duplicate");
        assert_eq!(stack.layer_ids(), vec![ids[0]]);
        assert!(stack.layers[0].doc.tiles[0].is_some(), "the original keeps its stroke");
    }

    #[test]
    fn the_bottom_layer_is_an_ordinary_layer() {
        let mut stack = LayerStack::new(48, 48);
        assert_eq!(stack.layer_count(), 1);
        let bottom = stack.layers()[0].clone();
        assert!(bottom.selected);
        let top = stack.add_layer();
        assert_eq!(top, 1);
        assert!(stack.select_layer(0), "the bottom layer must be selectable");
        let mark = crate::tool::pixel(210, 40, 30, 255);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 8, y0: 8, x1: 20, y1: 20 }, mark);
        assert!(stack.end_stroke());
        assert_eq!(stack.pixel_at(12, 12), mark);
        // It can be renamed, hidden, moved and deleted like any other.
        assert!(stack.rename_layer(0, "Paper"));
        assert!(stack.set_layer_visible(0, false));
        assert_eq!(stack.pixel_at(12, 12), 0);
        assert!(stack.set_layer_visible(0, true));
        assert!(stack.move_layer(0, 1));
        assert_eq!(stack.layers()[1].id, bottom.id, "the layer keeps its id when it moves");
        assert!(stack.layers()[1].selected, "the selection follows the layer");
        assert!(stack.delete_layer(1));
        assert_eq!(stack.layer_count(), 1);
    }

    #[test]
    fn a_stack_without_layers_is_transparent_and_gets_one_on_demand() {
        let mut stack = LayerStack::new(48, 48);
        assert!(stack.delete_layer(0), "even the last layer can go");
        assert_eq!(stack.layer_count(), 0);
        assert!(stack.layers().is_empty());
        assert_eq!((stack.width(), stack.height()), (48, 48), "the canvas keeps its size");
        assert_eq!(stack.pixel_at(10, 10), 0, "nothing is drawn: fully transparent");
        assert!(stack.visible_layer_indices().is_empty());
        assert!(!stack.delete_layer(0));
        assert!(!stack.move_layer(0, 1));
        assert!(stack.ensure_layer());
        assert!(!stack.ensure_layer(), "only when there is none");
        assert_eq!(stack.layer_count(), 1);
        assert!(stack.layers()[0].selected);
    }

    #[test]
    fn deleting_layers_keeps_the_selection_sensible() {
        let mut stack = LayerStack::new(16, 16);
        stack.add_layer();
        stack.add_layer(); // Layer 1, Layer 2, Layer 3; the top one is selected
        let id_of = |s: &LayerStack, i: usize| s.layers()[i].id;
        let (low, mid) = (id_of(&stack, 0), id_of(&stack, 1));
        assert!(stack.delete_layer(0)); // below the selection: the same layer stays selected
        assert_eq!(stack.layers().iter().position(|l| l.selected), Some(1));
        assert!(stack.select_layer(0));
        assert_eq!(id_of(&stack, 0), mid);
        assert!(stack.delete_layer(0)); // the selected one: the layer that is left is selected
        assert_eq!(stack.layer_count(), 1);
        assert!(stack.layers()[0].selected);
        assert_ne!(id_of(&stack, 0), low);
    }

    #[test]
    fn a_new_layer_goes_above_the_selected_one() {
        let mut stack = LayerStack::new(16, 16);
        stack.add_layer();
        stack.add_layer();
        assert!(stack.select_layer(0));
        let at = stack.add_layer();
        assert_eq!(at, 1);
        assert_eq!(stack.layer_count(), 4);
        assert!(stack.layers()[1].selected);
    }

    #[test]
    fn white_pixels_are_kept_when_a_picture_is_loaded() {
        let rgba = vec![255u8; 4 * 40 * 40];
        let d = Doc::from_data(data_from_rgba(40, 40, &rgba));
        assert_eq!(d.pixel_at(5, 5), pixel(255, 255, 255, 255));
    }

    /// Every tile's picture (tile AND the border of neighbour pixels the renderer draws with)
    /// must equal the flat picture, and a picture with anything in it must be drawn (a render
    /// revision).
    fn check_gutters(d: &Doc, flat: &dyn Fn(i32, i32) -> u32) {
        for ty in 0..d.th {
            for tx in 0..d.tw {
                let picture = d.tile_window(tx, ty).to_vec();
                let mut any = false;
                for by in 0..BUF {
                    for bx in 0..BUF {
                        let (gx, gy) = (tx * TILE - GUTTER + bx, ty * TILE - GUTTER + by);
                        let want = if gx >= 0 && gy >= 0 && gx < d.w && gy < d.h { flat(gx, gy) } else { 0 };
                        let got = picture[(by * BUF + bx) as usize];
                        assert_eq!(got, want, "tile {tx},{ty} buf {bx},{by}");
                        any |= got != 0;
                    }
                }
                if any {
                    assert_ne!(d.render[(ty * d.tw + tx) as usize].revision, 0, "tile {tx},{ty} shows pixels but has no picture");
                }
            }
        }
    }

    #[test]
    fn strokes_across_tile_borders_keep_gutters_exact() {
        let mut d = Doc::new(300, 260);
        d.begin_stroke();
        let a = IRect { x0: 100, y0: 100, x1: 110, y1: 110 };
        let b = IRect { x0: 250, y0: 190, x1: 262, y1: 202 };
        d.fill_rect(a, INK);
        d.fill_hull(a, b, INK);
        assert!(d.end_stroke());
        // Rebuild the flat picture from the inner areas and compare against every gutter.
        let mut flat = std::collections::HashMap::new();
        for ty in 0..d.th {
            for tx in 0..d.tw {
                if let Some(t) = &d.tiles[(ty * d.tw + tx) as usize] {
                    for ly in 0..TILE {
                        for lx in 0..TILE {
                            let v = t.pix[(ly * TILE + lx) as usize];
                            if v != 0 {
                                flat.insert((tx * TILE + lx, ty * TILE + ly), v);
                            }
                        }
                    }
                }
            }
        }
        assert!(!flat.is_empty());
        check_gutters(&d, &|x, y| *flat.get(&(x, y)).unwrap_or(&0));
    }

    /// What the renderer does with the bookkeeping: a cached picture is patched with only the
    /// damage when its revision changes. Across strokes near tile edges, undo, redo, an aborted
    /// stroke and an invert, the patched pictures must stay equal to freshly built ones, and a
    /// cell whose revision did not change must not have changed.
    #[test]
    fn render_damage_keeps_patched_pictures_exact() {
        let mut d = Doc::new(700, 600);
        let cells = (d.tw * d.th) as usize;
        let mut cache: Vec<Option<(u64, Vec<u32>)>> = vec![None; cells];
        let mut sync = |d: &mut Doc, label: &str| {
            for i in 0..cells {
                let (tx, ty) = (i as i32 % d.tw, i as i32 / d.tw);
                let fresh = d.tile_window(tx, ty).to_vec();
                let meta = d.render[i];
                match &mut cache[i] {
                    Some((rev, pic)) if *rev == meta.revision => assert!(*pic == fresh, "{label}: cell {tx},{ty} changed without a new revision"),
                    Some((rev, pic)) => {
                        let r = meta.damage;
                        assert!(r.x1 > r.x0 && r.y1 > r.y0, "{label}: a changed picture must say where");
                        let (w, h) = ((r.x1 - r.x0) as usize, (r.y1 - r.y0) as usize);
                        let mut patch = vec![0u32; w * h];
                        d.tile_window(tx, ty).write_rect(r, &mut patch);
                        for y in 0..h {
                            let at = (r.y0 as usize + y) * BUF as usize + r.x0 as usize;
                            pic[at..at + w].copy_from_slice(&patch[y * w..(y + 1) * w]);
                        }
                        assert!(*pic == fresh, "{label}: cell {tx},{ty} patched with its damage differs");
                        *rev = meta.revision;
                    }
                    None if meta.revision != 0 => cache[i] = Some((meta.revision, fresh)),
                    None => assert!(fresh.iter().all(|&p| p == 0), "{label}: cell {tx},{ty} shows pixels but has no picture"),
                }
                d.render[i].damage = IRect::EMPTY; // taken by the renderer
            }
        };
        let strokes = [
            IRect { x0: 250, y0: 240, x1: 262, y1: 300 }, // across a vertical tile edge
            IRect { x0: 500, y0: 300, x1: 520, y1: 320 }, // near (not across) one: only borders
            IRect { x0: 0, y0: 0, x1: 700, y1: 3 },       // the whole top row
            IRect { x0: 190, y0: 190, x1: 330, y1: 330 }, // a corner of four tiles
        ];
        for (k, r) in strokes.iter().enumerate() {
            d.begin_stroke();
            d.fill_rect(*r, pixel(10 * k as u8, 40, 90, 255));
            assert!(d.end_stroke());
            sync(&mut d, &format!("stroke {k}"));
        }
        for k in 0..2 {
            assert!(d.undo());
            sync(&mut d, &format!("undo {k}"));
        }
        assert!(d.redo());
        sync(&mut d, "redo");
        d.begin_stroke();
        d.fill_rect(IRect { x0: 380, y0: 500, x1: 450, y1: 600 }, INK);
        d.abort_stroke();
        sync(&mut d, "abort");
        assert!(d.invert_colors());
        sync(&mut d, "invert");
        // A document built from pixels: only cells that show something have a picture.
        let rebuilt = Doc::from_data(DocData { w: d.w, h: d.h, tiles: d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect() });
        for i in 0..cells {
            let (tx, ty) = (i as i32 % d.tw, i as i32 / d.tw);
            let shows = rebuilt.tile_window(tx, ty).to_vec().iter().any(|&p| p != 0);
            assert_eq!(rebuilt.render[i].revision != 0, shows || rebuilt.tiles[i].is_some(), "loaded cell {tx},{ty}");
        }
    }

    #[test]
    fn extend_hull_paints_the_same_picture_as_fill_hull() {
        let moves = [
            (IRect { x0: 100, y0: 100, x1: 140, y1: 140 }, IRect { x0: 130, y0: 150, x1: 190, y1: 210 }), // grows, down-right
            (IRect { x0: 100, y0: 100, x1: 140, y1: 140 }, IRect { x0: 60, y0: 90, x1: 80, y1: 110 }),    // shrinks, up-left
            (IRect { x0: 100, y0: 100, x1: 140, y1: 140 }, IRect { x0: 101, y0: 100, x1: 141, y1: 140 }), // one pixel
            (IRect { x0: -50, y0: -50, x1: 400, y1: 400 }, IRect { x0: -40, y0: -45, x1: 410, y1: 395 }), // bigger than the canvas
        ];
        for (a, b) in moves {
            let mut full = Doc::new(300, 260);
            full.begin_stroke();
            full.fill_rect(a, INK);
            full.fill_hull(a, b, INK);
            full.end_stroke();
            let mut ext = Doc::new(300, 260);
            ext.begin_stroke();
            ext.fill_rect(a, INK);
            ext.extend_hull(a, b, INK);
            ext.end_stroke();
            assert_eq!(full.flatten_rgb(), ext.flatten_rgb());
        }
    }

    #[test]
    fn painting_never_leaves_the_selection() {
        let mut d = Doc::new(600, 400);
        assert!(d.add_lasso(&[(100.0, 100.0), (300.0, 100.0), (300.0, 200.0), (100.0, 200.0)]));
        // a huge square dab and a flood fill: both only change what is selected
        d.begin_stroke();
        d.fill_rect(IRect { x0: -10, y0: -10, x1: 700, y1: 500 }, INK);
        assert!(d.end_stroke());
        for (x, y, inside) in [(150, 150, true), (100, 100, true), (299, 199, true), (99, 150, false), (300, 150, false), (150, 99, false), (150, 200, false), (500, 300, false)] {
            assert_eq!(d.pixel_at(x, y) != 0, inside, "pixel {x},{y}");
        }
        assert!(d.undo());
        let other = 0x0202_0202;
        assert!(d.flood_fill(150, 150, other)); // blank paper again, but walled in by the selection
        assert_eq!(d.pixel_at(150, 150), other);
        assert_eq!(d.pixel_at(99, 150), 0);
        assert_eq!(d.pixel_at(300, 150), 0);
        assert!(!d.flood_fill(500, 300, other)); // starting outside the selection does nothing
        assert!(d.deselect());
        d.begin_stroke();
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 50, y1: 50 }, INK);
        assert!(d.end_stroke());
        assert_ne!(d.pixel_at(10, 10), 0); // no selection: no restriction
    }

    #[test]
    fn painting_on_blank_paper_stores_no_undo_pixels() {
        let mut d = Doc::new(600, 600);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 10, y0: 10, x1: 500, y1: 500 }, INK);
        assert!(d.end_stroke());
        assert_eq!(d.undo_bytes, 0); // everything under the stroke was blank paper
        let painted = d.flatten_rgb();
        assert!(d.undo());
        assert!(d.flatten_rgb().iter().all(|&b| b == 255));
        assert!(d.redo());
        assert_eq!(d.flatten_rgb(), painted);
        assert_eq!(d.undo_bytes, 0);
    }

    #[test]
    fn big_parallel_fill_matches_row_by_row_fill() {
        let r = IRect { x0: -5, y0: 3, x1: 1490, y1: 1450 };
        let mut a = Doc::new(1500, 1500);
        a.begin_stroke();
        a.fill_rect(r, INK); // big enough to be written by several threads
        assert!(a.end_stroke());
        let mut b = Doc::new(1500, 1500);
        b.begin_stroke();
        for y in r.y0..r.y1 {
            b.fill_span(y, r.x0, r.x1, INK);
        }
        assert!(b.end_stroke());
        assert_eq!(a.flatten_rgb(), b.flatten_rgb());
        for (ta, tb) in a.tiles.iter().zip(&b.tiles) {
            // every pixel of every tile buffer, gutters included
            assert_eq!(ta.as_ref().map(|t| &t.pix), tb.as_ref().map(|t| &t.pix));
        }
        // and undoing it all restores blank paper
        assert!(a.undo());
        assert!(a.flatten_rgb().iter().all(|&v| v == 255));
    }

    #[test]
    fn recolor_keeps_alpha_replaces_colour_and_undoes() {
        let mut d = Doc::new(600, 400);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 10, y0: 10, x1: 500, y1: 300 }, INK);
        d.fill_rect(IRect { x0: 300, y0: 100, x1: 590, y1: 390 }, u32::from_ne_bytes([0, 0, 0, 128])); // half-transparent black
        d.fill_rect(IRect { x0: 50, y0: 200, x1: 90, y1: 390 }, u32::from_ne_bytes([20, 30, 40, 255]));
        assert!(d.end_stroke());
        let before: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
        assert!(d.recolor((255, 0, 0)));
        for (old, new) in before.iter().zip(&d.tiles) {
            let (Some(old), Some(new)) = (old, new.as_ref()) else { continue };
            for (&o, &n) in old.iter().zip(new.pix.iter()) {
                let a = o.to_ne_bytes()[3];
                let want = if a == 0 { o } else { u32::from_ne_bytes([a, 0, 0, a]) };
                assert_eq!(n, want);
            }
        }
        assert!(d.undo());
        let after: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
        assert_eq!(after, before);
    }

    #[test]
    fn invert_changes_every_pixel_gutters_included_and_undo_restores_it() {
        let mut d = Doc::new(1000, 700); // several tiles, a ragged edge
        d.begin_stroke();
        d.fill_rect(IRect { x0: 100, y0: 50, x1: 900, y1: 650 }, INK);
        assert!(d.end_stroke());
        let before: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
        assert!(d.invert_colors());
        for (old, new) in before.iter().zip(&d.tiles) {
            let (Some(old), Some(new)) = (old, new.as_ref()) else {
                assert_eq!(old.is_some(), new.is_some());
                continue;
            };
            // Every pixel of every tile.
            for (&o, &n) in old.iter().zip(new.pix.iter()) {
                let [r, g, b, a] = o.to_ne_bytes();
                let want = if a == 0 { o } else { u32::from_ne_bytes([a - r.min(a), a - g.min(a), a - b.min(a), a]) };
                assert_eq!(n, want);
            }
        }
        assert!(d.undo());
        let after: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
        assert_eq!(after, before);
    }

    #[test]
    fn parallel_helpers_keep_order_and_visit_everything() {
        let v: Vec<u32> = (0..1000).collect();
        assert_eq!(par_map(&v, |x| x * 2), v.iter().map(|x| x * 2).collect::<Vec<_>>());
        let mut w = v.clone();
        par_each(&mut w, |x| *x += 1);
        assert!(w.iter().zip(&v).all(|(a, b)| *a == b + 1));
    }

    #[test]
    fn rgb_and_rgba_inputs_build_identical_tiles() {
        let (w, h) = (300usize, 260usize);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
        let rgba: Vec<u8> = rgb.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect();
        let a = data_from_pixels(w as i32, h as i32, 3, &rgb);
        let b = data_from_rgba(w as i32, h as i32, &rgba);
        assert_eq!(a.tiles, b.tiles);
    }

    #[test]
    fn spans_through_a_selection_match_row_by_row_fill_and_undo_in_parallel() {
        // Many tiles, selection active, an existing picture underneath (so undo copies exist).
        let mut a = Doc::new(1500, 1500);
        a.begin_stroke();
        a.fill_rect(IRect { x0: 0, y0: 0, x1: 1500, y1: 1500 }, 0x0303_0303u32);
        assert!(a.end_stroke());
        let mut b = Doc::new(1500, 1500);
        b.begin_stroke();
        b.fill_rect(IRect { x0: 0, y0: 0, x1: 1500, y1: 1500 }, 0x0303_0303u32);
        assert!(b.end_stroke());
        let lasso = [(100.0, 100.0), (1400.0, 150.0), (1300.0, 1350.0), (200.0, 1400.0)];
        assert!(a.add_lasso(&lasso) && b.add_lasso(&lasso));
        let (r0, r1) = (IRect { x0: 50, y0: 60, x1: 700, y1: 900 }, IRect { x0: 400, y0: 500, x1: 1450, y1: 1450 });
        a.begin_stroke();
        a.fill_rect(r0, INK);
        a.extend_hull(r0, r1, INK);
        assert!(a.end_stroke());
        b.begin_stroke();
        for y in r0.y0..r0.y1 {
            b.fill_span(y, r0.x0, r0.x1, INK);
        }
        b.fill_hull(r0, r1, INK);
        assert!(b.end_stroke());
        for (ta, tb) in a.tiles.iter().zip(&b.tiles) {
            assert_eq!(ta.as_ref().map(|t| &t.pix), tb.as_ref().map(|t| &t.pix));
        }
        let painted = a.flatten_rgb();
        assert!(a.undo() && b.undo());
        assert_eq!(a.flatten_rgb(), b.flatten_rgb());
        assert!(a.redo());
        assert_eq!(a.flatten_rgb(), painted);
    }

    #[test]
    fn the_selection_follows_the_selected_layer() {
        let mut stack = LayerStack::new(300, 260);
        let sq = [(10.0, 10.0), (100.0, 10.0), (100.0, 100.0), (10.0, 100.0)];
        assert!(stack.add_lasso(&sq)); // on layer 1
        stack.add_layer(); // layer 2, selected: the lasso came along
        assert!(stack.selection().contains(50, 50) && !stack.selection().contains(200, 200));
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 260 }, INK); // clipped to it
        assert!(stack.end_stroke());
        assert_ne!(stack.pixel_at(50, 50), 0);
        assert_eq!(stack.pixel_at(200, 200), 0);
        assert!(stack.select_layer(0));
        assert!(stack.selection().contains(50, 50), "back on layer 1, still selected");
        assert!(stack.undo()); // the stroke on layer 2
        assert!(stack.undo()); // making layer 2
        assert!(stack.selection().contains(50, 50), "removing a layer by undo keeps the selection");
        assert!(stack.undo()); // the lasso (made on layer 1): gone, wherever we are
        assert!(!stack.selection().is_active());
        assert!(stack.redo() && stack.redo());
        assert!(stack.selection().contains(50, 50));
        assert!(stack.selection().contains(50, 50));
        assert!(stack.delete_layer(1));
        assert!(stack.selection().contains(50, 50), "deleting a layer keeps the selection");
    }

    #[test]
    fn selection_changes_are_undoable_in_order_with_strokes() {
        let mut d = Doc::new(300, 260);
        let id0 = d.state_id();
        let sq = [(10.0, 10.0), (100.0, 10.0), (100.0, 100.0), (10.0, 100.0)];
        assert!(d.add_lasso(&sq));
        assert!(d.selection().contains(50, 50) && !d.selection().contains(200, 200));
        assert_eq!(d.state_id(), id0, "a selection is not drawing content");

        d.begin_stroke();
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 260 }, INK); // clipped to the lasso
        assert!(d.end_stroke());
        let id1 = d.state_id();
        assert_ne!(id1, id0);
        assert_ne!(d.pixel_at(50, 50), 0);
        assert_eq!(d.pixel_at(200, 200), 0);

        assert!(d.select_all());
        assert!(d.selection().is_all());
        assert!(d.deselect());
        assert!(!d.selection().is_active());
        assert_eq!(d.state_id(), id1);

        assert!(d.undo()); // deselect
        assert!(d.selection().is_all());
        assert!(d.undo()); // select all: the lasso is back, exactly
        assert!(d.selection().is_active() && !d.selection().is_all());
        assert!(d.selection().contains(50, 50) && !d.selection().contains(200, 200));
        assert_eq!(d.selection().shapes().len(), 1);
        assert_eq!(d.state_id(), id1);
        assert!(d.undo()); // the stroke
        assert_eq!(d.pixel_at(50, 50), 0);
        assert_eq!(d.state_id(), id0);
        assert!(d.selection().contains(50, 50), "undoing a stroke leaves the selection alone");
        assert!(d.undo()); // the lasso
        assert!(!d.selection().is_active());
        assert!(!d.undo());

        for _ in 0..4 {
            assert!(d.redo());
        }
        assert!(!d.selection().is_active()); // the last thing done was "select none"
        assert_ne!(d.pixel_at(50, 50), 0);
        assert!(!d.redo());

        // a new selection after an undo drops the redo branch, like a new stroke does
        assert!(d.undo()); // select none
        assert!(d.undo()); // select all: the lasso is back
        assert!(d.add_lasso(&[(90.0, 10.0), (150.0, 10.0), (150.0, 60.0), (90.0, 60.0)]));
        assert!(!d.redo());
    }

    #[test]
    fn selection_actions_that_change_nothing_make_no_history() {
        let mut d = Doc::new(300, 260);
        assert!(!d.deselect()); // nothing selected
        assert!(!d.add_lasso(&[(5.0, 5.0), (6.0, 6.0)]));
        assert!(!d.undo());
        assert!(d.select_all());
        assert!(!d.select_all()); // already
        assert!(!d.add_lasso(&[(5.0, 5.0), (50.0, 5.0), (50.0, 50.0)])); // select-all already covers it
        assert!(d.undo());
        assert!(!d.undo());
    }

    #[test]
    fn undo_redo_roundtrip() {
        let mut d = Doc::new(300, 260);
        let id0 = d.state_id();
        let mut states = vec![d.flatten_rgb()];
        for i in 0..6 {
            d.begin_stroke();
            let a = IRect { x0: 10 + i * 40, y0: 20, x1: 30 + i * 40, y1: 40 };
            let b = IRect { x0: 60 + i * 30, y0: 200, x1: 70 + i * 30, y1: 210 };
            d.fill_hull(a, b, if i % 3 == 2 { 0 } else { INK });
            // Only strokes that changed something make a history entry.
            if d.end_stroke() {
                states.push(d.flatten_rgb());
            }
        }
        assert!(states.len() >= 4);
        for k in (0..states.len() - 1).rev() {
            assert!(d.undo());
            assert_eq!(d.flatten_rgb(), states[k], "undo to state {k}");
        }
        assert!(!d.undo());
        assert_eq!(d.state_id(), id0);
        for k in 1..states.len() {
            assert!(d.redo());
            assert_eq!(d.flatten_rgb(), states[k], "redo to state {k}");
        }
        assert!(!d.redo());
    }

    #[test]
    fn alpha_runs_join_across_tile_borders_and_skip_blank_rows() {
        let mut d = Doc::new(600, 300);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 250, y0: 10, x1: 270, y1: 12 }, INK); // straddles the tile border at 256
        assert!(d.end_stroke());
        let runs = d.alpha_runs();
        assert_eq!(runs.len(), 300);
        assert_eq!(runs[10], vec![(250, 270)]);
        assert_eq!(runs[11], vec![(250, 270)]);
        assert!(runs[9].is_empty() && runs[12].is_empty() && runs[200].is_empty());
    }

    #[test]
    fn writes_and_undo_change_the_pixel_generation() {
        let mut d = Doc::new(300, 300);
        let g0 = PIXEL_GEN.load(AtomicOrdering::Relaxed);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
        assert!(d.end_stroke());
        let g1 = PIXEL_GEN.load(AtomicOrdering::Relaxed);
        assert!(g1 > g0);
        assert!(d.undo());
        assert!(PIXEL_GEN.load(AtomicOrdering::Relaxed) > g1);
    }

    #[test]
    fn flood_fill_stays_inside_walls_and_undoes() {
        let mut d = Doc::new(300, 260);
        // A closed 60x60 box outline, drawn as four thin bars.
        d.begin_stroke();
        // (x 230..290 straddles the tile border at 256)
        d.fill_rect(IRect { x0: 230, y0: 100, x1: 290, y1: 102 }, INK);
        d.fill_rect(IRect { x0: 230, y0: 158, x1: 290, y1: 160 }, INK);
        d.fill_rect(IRect { x0: 230, y0: 100, x1: 232, y1: 160 }, INK);
        d.fill_rect(IRect { x0: 288, y0: 100, x1: 290, y1: 160 }, INK);
        assert!(d.end_stroke());
        let before = d.flatten_rgb();
        let other = 0x0202_0202;
        assert!(d.flood_fill(260, 130, other));
        assert_eq!(d.pixel_at(260, 130), other);
        assert_eq!(d.pixel_at(250, 130), other); // both sides of the tile border
        assert_eq!(d.pixel_at(232, 102), other);
        assert_eq!(d.pixel_at(231, 130), INK); // the wall is untouched
        assert_eq!(d.pixel_at(50, 50), 0); // outside is untouched
        assert!(!d.flood_fill(260, 130, other)); // same colour: nothing to do
        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), before);
        // Filling the outside covers the rest of the canvas but not the box.
        assert!(d.flood_fill(5, 5, other));
        assert_eq!(d.pixel_at(299, 259), other);
        assert_eq!(d.pixel_at(260, 130), 0);
    }

    #[test]
    fn noop_stroke_makes_no_history() {
        let mut d = Doc::new(200, 200);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 5, y0: 5, x1: 20, y1: 20 }, 0u32); // erase blank paper
        assert!(!d.end_stroke());
        assert!(!d.undo());
    }

    /// Opacity is per stroke: where a translucent stroke crosses itself it must not get darker,
    /// and every tile buffer (gutters included) must agree on the result.
    #[test]
    fn translucent_stroke_does_not_darken_where_it_overlaps_itself() {
        let ink = Ink { pixel: pixel(20, 20, 20, 255), alpha: 128, set: false };
        let mut d = Doc::new(300, 260);
        d.begin_stroke();
        // Two overlapping squares and the sweep between them: many pixels are painted twice
        // or more, some across the tile border at x = 256.
        let a = IRect { x0: 220, y0: 100, x1: 260, y1: 140 };
        let b = IRect { x0: 240, y0: 110, x1: 280, y1: 150 };
        d.fill_rect(a, ink);
        d.extend_hull(a, b, ink);
        assert!(d.end_stroke());
        let one_coat = ink.over(0);
        for (x, y) in [(225, 105), (250, 120), (270, 145), (257, 125)] {
            assert_eq!(d.pixel_at(x, y), one_coat, "pixel {x},{y}");
        }
        assert_eq!(d.pixel_at(10, 10), 0);
        let mut flat = std::collections::HashMap::new();
        for ty in 0..d.th {
            for tx in 0..d.tw {
                if let Some(t) = &d.tiles[(ty * d.tw + tx) as usize] {
                    for ly in 0..TILE {
                        for lx in 0..TILE {
                            let v = t.pix[(ly * TILE + lx) as usize];
                            if v != 0 {
                                flat.insert((tx * TILE + lx, ty * TILE + ly), v);
                            }
                        }
                    }
                }
            }
        }
        check_gutters(&d, &|x, y| *flat.get(&(x, y)).unwrap_or(&0));
    }

    /// A second stroke does build up on the first, a translucent eraser fades ink instead of
    /// removing it, and undo puts every pixel back exactly.
    #[test]
    fn translucent_strokes_build_up_between_strokes_and_undo() {
        let ink = Ink { pixel: pixel(20, 20, 20, 255), alpha: 128, set: false };
        let r = IRect { x0: 40, y0: 40, x1: 120, y1: 90 };
        let alpha_at = |d: &Doc, x, y| d.pixel_at(x, y).to_ne_bytes()[3];
        let mut d = Doc::new(300, 260);
        let blank = d.flatten_rgb();

        d.begin_stroke();
        d.fill_rect(r, ink);
        assert!(d.end_stroke());
        let first = alpha_at(&d, 60, 60);
        assert_eq!(first, 128);

        d.begin_stroke();
        d.fill_rect(r, ink);
        assert!(d.end_stroke());
        let second = alpha_at(&d, 60, 60);
        assert!(second > first && second < 255, "{first} -> {second}");
        let two_coats = d.flatten_rgb();

        // 50% eraser, painted twice inside one stroke: still one 50% erase.
        let eraser = Ink { pixel: 0, alpha: 128, set: false };
        d.begin_stroke();
        d.fill_rect(r, eraser);
        d.fill_rect(r, eraser);
        assert!(d.end_stroke());
        let faded = alpha_at(&d, 60, 60);
        assert!(faded > 0 && faded < second, "{second} -> {faded}");

        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), two_coats);
        assert!(d.undo());
        assert_eq!(alpha_at(&d, 60, 60), first);
        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), blank);
    }

    /// A translucent stroke still only changes selected pixels.
    #[test]
    fn translucent_painting_stays_inside_the_selection() {
        let ink = Ink { pixel: pixel(20, 20, 20, 255), alpha: 100, set: false };
        let mut d = Doc::new(300, 260);
        d.add_lasso(&[(100.0, 100.0), (200.0, 100.0), (200.0, 200.0), (100.0, 200.0)]);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 260 }, ink);
        assert!(d.end_stroke());
        assert_eq!(d.pixel_at(150, 150), ink.over(0));
        assert_eq!(d.pixel_at(50, 50), 0);
        assert_eq!(d.pixel_at(250, 150), 0);
    }

    /// A translucent fill gives the whole region one new colour (the ink over the old one).
    #[test]
    fn translucent_flood_fill_mixes_the_region_once() {
        let ink = Ink { pixel: pixel(20, 20, 20, 255), alpha: 128, set: false };
        let mut d = Doc::new(300, 260);
        assert!(d.flood_fill(5, 5, ink));
        assert_eq!(d.pixel_at(5, 5), ink.over(0));
        assert_eq!(d.pixel_at(299, 259), ink.over(0));
        assert!(d.undo());
        assert_eq!(d.pixel_at(5, 5), 0);
        // Erasing blank paper, however strongly, changes nothing.
        assert!(!d.flood_fill(5, 5, Ink { pixel: 0, alpha: 128, set: false }));
    }

    #[test]
    fn rgba_roundtrip_is_exact_over_white() {
        let (w, h) = (150, 140);
        let mut rgba = vec![255u8; (w * h * 4) as usize];
        for (i, px) in rgba.chunks_mut(4).enumerate() {
            if i % 7 == 0 {
                px.copy_from_slice(&[(i % 251) as u8, 3, 200, 255]);
            }
        }
        let d = Doc::from_data(data_from_rgba(w, h, &rgba));
        let rgb = d.flatten_rgb();
        for i in 0..(w * h) as usize {
            assert_eq!(&rgb[i * 3..i * 3 + 3], &rgba[i * 4..i * 4 + 3], "pixel {i}");
        }
    }

    // ---- transform tool ----

    fn paint(d: &mut Doc, r: IRect, ink: u32) {
        d.begin_stroke();
        d.fill_rect(r, ink);
        assert!(d.end_stroke());
    }

    #[test]
    fn source_over_matches_the_plain_formula() {
        let exact = |s: u32, d: u32, a: u32| (s + (d * (255 - a) + 127) / 255).min(255);
        for a in 1..255u32 {
            for d in (0..=255u32).step_by(3) {
                for s in (0..=a).step_by(7) {
                    let got = over(u32::from_ne_bytes([s as u8, s as u8, s as u8, a as u8]), u32::from_ne_bytes([d as u8; 4]))
                        .to_ne_bytes();
                    let want = [exact(s, d, a), exact(s, d, a), exact(s, d, a), exact(a, d, a)];
                    assert_eq!(got.map(u32::from), want, "s={s} d={d} a={a}");
                }
            }
        }
        assert_eq!(over(INK, 0), INK); // onto blank paper the picture is unchanged, whatever its alpha
    }

    #[test]
    fn a_transform_moves_the_picture_and_its_selection_in_one_undo_step() {
        let mut d = Doc::new(600, 400);
        paint(&mut d, IRect { x0: 100, y0: 100, x1: 120, y1: 110 }, INK); // inside the lasso
        paint(&mut d, IRect { x0: 400, y0: 300, x1: 405, y1: 305 }, INK); // outside it
        assert!(d.add_lasso(&[(90.0, 90.0), (130.0, 90.0), (130.0, 120.0), (90.0, 120.0)]));
        let before = d.flatten_rgb();
        let steps = d.undo.len();

        let l = d.lift().expect("something is selected");
        assert_eq!(l.bounds, IRect { x0: 90, y0: 90, x1: 130, y1: 120 });
        assert_eq!(l.what, Source::Lasso(1));
        assert_eq!(d.pixel_at(105, 105), 0, "lifted off the canvas");
        assert_eq!(d.pixel_at(402, 302), INK, "what is not selected stays");

        let xf = Xf::of_bounds(l.bounds).moved(200, 50);
        assert!(d.commit_lifted(l, xf));
        assert_eq!(d.undo.len(), steps + 1, "the whole session is one history step");
        assert_eq!(d.pixel_at(105, 105), 0);
        assert_eq!(d.pixel_at(305, 155), INK);
        assert_eq!(d.pixel_at(402, 302), INK);
        assert!(d.selection().contains(300, 150) && !d.selection().contains(100, 100));
        let after = d.flatten_rgb();

        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), before);
        assert!(d.selection().contains(100, 100) && !d.selection().contains(300, 150));
        assert!(d.redo());
        assert_eq!(d.flatten_rgb(), after);
        assert!(d.selection().contains(300, 150));
    }

    #[test]
    fn cancelling_a_lift_changes_nothing_and_keeps_redo() {
        let mut d = Doc::new(600, 400);
        let a = IRect { x0: 100, y0: 100, x1: 120, y1: 110 };
        paint(&mut d, a, INK);
        paint(&mut d, IRect { x0: 300, y0: 200, x1: 310, y1: 210 }, INK);
        assert!(d.undo()); // the second painting can be redone
        let (before, id) = (d.flatten_rgb(), d.state_id());

        let l = d.lift().expect("something is drawn");
        assert_eq!(l.bounds, a, "with no selection: the bounds of what is drawn");
        assert_eq!(l.what, Source::Layer);
        assert!(l.shapes.is_none());
        assert!(d.flatten_rgb().iter().all(|&b| b == 255), "everything is off the canvas");
        d.abort_stroke();

        assert_eq!(d.flatten_rgb(), before);
        assert_eq!(d.state_id(), id);
        assert!(d.redo(), "cancelling must not throw the redo history away");
        assert_eq!(d.pixel_at(305, 205), INK);
    }

    #[test]
    fn lifting_a_whole_layer_spans_tiles_and_allocates_nothing_new() {
        let mut d = Doc::new(1000, 900);
        paint(&mut d, IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
        paint(&mut d, IRect { x0: 700, y0: 600, x1: 720, y1: 640 }, INK); // other tiles, incl. gutters
        d.end_stroke();
        let tiles_before = d.tiles.iter().flatten().count();
        let before = d.flatten_rgb();

        let l = d.lift().expect("something is drawn");
        assert_eq!(l.bounds, IRect { x0: 10, y0: 10, x1: 720, y1: 640 });
        let (w, _) = l.size();
        assert_eq!(l.pix[0], INK, "top-left corner of the drawing");
        assert_eq!(l.pix[(610 * w + 690) as usize], INK, "a pixel in a far tile");
        assert_eq!(l.pix[(300 * w + 300) as usize], 0, "blank paper between");
        assert_eq!(d.pixel_at(15, 15), 0, "lifted off the canvas");
        assert_eq!(d.pixel_at(710, 620), 0, "lifted off the canvas, far tile");
        assert_eq!(d.tiles.iter().flatten().count(), tiles_before, "blanking creates no tiles");

        d.abort_stroke();
        assert_eq!(d.flatten_rgb(), before, "cancelling restores everything");
    }

    #[test]
    fn an_empty_canvas_has_nothing_to_lift() {
        let mut d = Doc::new(300, 200);
        assert!(matches!(d.lift(), Err(LiftError::Empty)));
        assert!(!d.in_stroke, "a failed lift opens nothing");
    }

    #[test]
    fn scaling_up_repeats_pixels_and_mirroring_reverses_them() {
        let (a, b) = (pixel(10, 20, 30, 255), pixel(40, 50, 60, 255));
        let make = || {
            let mut d = Doc::new(300, 200);
            paint(&mut d, IRect { x0: 10, y0: 10, x1: 11, y1: 11 }, a);
            paint(&mut d, IRect { x0: 11, y0: 10, x1: 12, y1: 11 }, b);
            d
        };
        let big = Xf { l: 50, t: 20, r: 54, b: 22, flip_x: false, flip_y: false, rotation_mdeg: 0 }; // 2 x 1 -> 4 x 2

        let mut d = make();
        let l = d.lift().unwrap();
        assert!(d.commit_lifted(l, big));
        for y in 20..22 {
            let row: Vec<u32> = (50..54).map(|x| d.pixel_at(x, y)).collect();
            assert_eq!(row, vec![a, a, b, b], "row {y}");
        }
        assert_eq!(d.pixel_at(10, 10), 0, "the old place is empty");
        assert_eq!(d.pixel_at(54, 20), 0);

        let mut d = make();
        let l = d.lift().unwrap();
        assert!(d.commit_lifted(l, Xf { flip_x: true, ..big }));
        let row: Vec<u32> = (50..54).map(|x| d.pixel_at(x, 20)).collect();
        assert_eq!(row, vec![b, b, a, a]);
    }

    #[test]
    fn select_all_scaled_down_selects_the_smaller_picture() {
        let mut d = Doc::new(300, 200);
        paint(&mut d, IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
        assert!(d.select_all());
        let l = d.lift().unwrap();
        assert_eq!((l.bounds, l.what), (IRect { x0: 0, y0: 0, x1: 300, y1: 200 }, Source::All));
        assert!(d.commit_lifted(l, Xf { l: 0, t: 0, r: 150, b: 100, flip_x: false, flip_y: false, rotation_mdeg: 0 }));
        // dest pixel x shows source column 2x + 1: the block (10..20) lands on x = 5..=9
        assert_eq!(d.pixel_at(5, 5), INK);
        assert_eq!(d.pixel_at(9, 9), INK);
        assert_eq!(d.pixel_at(4, 5), 0);
        assert_eq!(d.pixel_at(10, 5), 0);
        assert_eq!(d.pixel_at(15, 15), 0);
        assert!(d.selection().contains(149, 99) && !d.selection().contains(150, 50));
    }

    #[test]
    fn a_picture_dragged_off_the_canvas_is_cut_off_and_undo_brings_it_back() {
        let mut d = Doc::new(300, 200);
        paint(&mut d, IRect { x0: 10, y0: 10, x1: 30, y1: 30 }, INK);
        let before = d.flatten_rgb();
        let l = d.lift().unwrap();
        let xf = Xf::of_bounds(l.bounds).moved(-20, 0); // half of it hangs over the left edge
        assert!(d.commit_lifted(l, xf));
        assert_eq!(d.pixel_at(0, 15), INK);
        assert_eq!(d.pixel_at(9, 15), INK);
        assert_eq!(d.pixel_at(10, 15), 0);
        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), before);
    }

    #[test]
    fn copy_then_paste_duplicates_and_undoes_in_one_step() {
        let mut d = Doc::new(300, 200);
        paint(&mut d, IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
        let l = d.lift().unwrap();
        let clip = l.to_clip();
        d.abort_stroke(); // a copy leaves the drawing alone
        assert_eq!(d.pixel_at(15, 15), INK);
        assert_eq!((clip.w, clip.h), (10, 10));
        assert_eq!((clip.x, clip.y), (10, 10), "it remembers where it was");

        let before = d.flatten_rgb();
        let steps = d.undo.len();
        let p = d.paste(&clip, 100, 50);
        assert_eq!(p.what, Source::Paste);
        assert_eq!(d.pixel_at(105, 55), 0, "nothing is drawn until it is applied");
        assert!(d.commit_lifted(p, Xf::of_bounds(IRect { x0: 100, y0: 50, x1: 110, y1: 60 })));
        assert_eq!(d.undo.len(), steps + 1);
        assert_eq!(d.pixel_at(15, 15), INK, "the original stays");
        assert_eq!(d.pixel_at(105, 55), INK);
        assert!(d.selection().contains(105, 55) && !d.selection().contains(15, 15));
        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), before);
    }

    /// An effect preview put together off the UI thread (`PreviewBase::prepare` +
    /// `show_prepared`) is the same edit as `write_pixels_open`: same pixels after each preview,
    /// after a preview replaces another, after cancel, and through undo / redo. Partial edge
    /// tiles, blank tiles that gain paint, painted tiles that go blank and a selection included.
    #[test]
    fn prepared_previews_match_writing_the_pixels() {
        for selected in [false, true] {
            let start = || {
                let mut d = Doc::new(600, 520);
                d.begin_stroke();
                d.fill_rect(IRect { x0: 10, y0: 10, x1: 240, y1: 200 }, INK);
                d.fill_rect(IRect { x0: 520, y0: 300, x1: 600, y1: 520 }, crate::tool::pixel(9, 80, 200, 255));
                d.end_stroke();
                if selected {
                    assert!(d.add_lasso(&[(100.0, 50.0), (560.0, 80.0), (590.0, 500.0), (60.0, 400.0)]));
                }
                d
            };
            let (w, h, original) = start().read_pixels();
            // Two "effects": one paints a band across blank and painted tiles, the other wipes
            // the bottom-right block and shifts colours elsewhere.
            let a: Vec<u32> = (0..w * h).map(|i| if (i / w) % 97 < 30 { 0xff00_80ff } else { original[i] }).collect();
            let b: Vec<u32> = (0..w * h)
                .map(|i| match (i % w, i / w) {
                    (x, y) if x >= 500 && y >= 280 => 0,
                    _ if original[i] != 0 => original[i] ^ 0x0000_ff00,
                    _ => original[i],
                })
                .collect();

            let mut want = start();
            let mut got = start();
            let base = got.preview_base();
            for px in [&a, &b, &a] {
                want.abort_stroke();
                assert!(want.write_pixels_open(px));
                assert!(got.show_prepared(&base, base.prepare(px).unwrap()));
                assert_eq!(got.read_pixels().2, want.read_pixels().2, "preview (selection {selected})");
            }
            // Cancel puts the layer back exactly.
            got.abort_stroke();
            assert_eq!(got.read_pixels().2, original);
            // Shown again after a cancel, then kept: one undo step, same as the old path.
            assert!(got.show_prepared(&base, base.prepare(&b).unwrap()));
            want.abort_stroke();
            assert!(want.write_pixels_open(&b));
            assert_eq!(got.end_stroke(), want.end_stroke());
            let kept = want.read_pixels().2;
            assert_eq!(got.read_pixels().2, kept);
            assert!(got.undo() && want.undo());
            assert_eq!(got.read_pixels().2, original);
            assert!(got.redo());
            assert_eq!(got.read_pixels().2, kept);
            // The layer has changed since the base was taken: refused, nothing touched.
            assert!(!got.show_prepared(&base, base.prepare(&a).unwrap()));
            assert_eq!(got.read_pixels().2, kept);
        }
    }

    /// A preview that leaves a tile as the base had it, after an earlier preview changed that
    /// tile, and is then kept: the tile is no part of the edit (this used to end the stroke
    /// with an empty touch rectangle, an overflow in debug builds).
    #[test]
    fn kept_preview_after_a_tile_went_back_to_the_base() {
        let start = || {
            let mut d = Doc::new(600, 300);
            d.begin_stroke();
            d.fill_rect(IRect { x0: 0, y0: 0, x1: 600, y1: 300 }, INK);
            d.end_stroke();
            d
        };
        let (w, h, original) = start().read_pixels();
        // `a` changes the left and right tiles, `b` only the left one.
        let a: Vec<u32> = (0..w * h).map(|i| if i % w < 50 || i % w > 550 { 0xff00_80ff } else { original[i] }).collect();
        let b: Vec<u32> = (0..w * h).map(|i| if i % w < 50 { 0xff00_80ff } else { original[i] }).collect();
        let mut want = start();
        assert!(want.write_pixels_open(&b));
        let mut got = start();
        let base = got.preview_base();
        assert!(got.show_prepared(&base, base.prepare(&a).unwrap()));
        assert!(got.show_prepared(&base, base.prepare(&b).unwrap()));
        assert_eq!(got.end_stroke(), want.end_stroke());
        assert_eq!(got.read_pixels().2, b);
        assert!(got.undo());
        assert_eq!(got.read_pixels().2, original);
        assert!(got.redo());
        assert_eq!(got.read_pixels().2, b);
    }
}

#[cfg(test)]
pub(crate) mod layer_file_tests {
    use super::*;

    const INK: u32 = 0x0101_0101;

    #[test]
    fn merging_down_composites_the_upper_layer_and_removes_it() {
        let (red, blue) = (crate::tool::pixel(255, 0, 0, 255), crate::tool::pixel(0, 0, 255, 255));
        let mut stack = LayerStack::new(100, 80);
        stack.layers[0].doc.fill_rect(IRect { x0: 0, y0: 0, x1: 20, y1: 20 }, red);
        stack.add_layer(); // above the first one, selected
        stack.layers[1].doc.fill_rect(IRect { x0: 10, y0: 10, x1: 30, y1: 30 }, blue);
        assert_eq!(stack.merge_down(0), Err("There is no layer below to merge into"));
        assert_eq!(stack.merge_down(1), Ok(()));
        assert_eq!(stack.layers().len(), 1);
        assert_eq!(stack.active, 0);
        assert_eq!(stack.pixel_at(5, 5), red);
        assert_eq!(stack.pixel_at(15, 15), blue, "the upper layer is over the lower one");
        assert_eq!(stack.pixel_at(25, 25), blue);
        assert_eq!(stack.pixel_at(50, 50), 0);
    }

    #[test]
    fn merging_down_refuses_hidden_or_locked_layers() {
        let mut stack = LayerStack::new(50, 50);
        stack.add_layer();
        stack.layers[1].visible = false;
        assert!(stack.merge_down(1).is_err());
        stack.layers[1].visible = true;
        stack.layers[0].locked = true;
        assert!(stack.merge_down(1).is_err());
        assert_eq!(stack.layers().len(), 2, "nothing was merged");
    }

    #[test]
    fn merging_all_down_joins_every_layer_below_in_one_step() {
        let (red, blue) = (crate::tool::pixel(255, 0, 0, 255), crate::tool::pixel(0, 0, 255, 255));
        let mut stack = LayerStack::new(100, 80);
        stack.layers[0].doc.fill_rect(IRect { x0: 0, y0: 0, x1: 20, y1: 20 }, red);
        stack.add_layer();
        stack.layers[1].doc.fill_rect(IRect { x0: 10, y0: 10, x1: 30, y1: 30 }, blue);
        stack.add_layer();
        stack.add_layer(); // the top one stays out of the merge
        let ids = stack.layer_ids();
        assert_eq!(stack.merge_all_down(2), Ok(()));
        assert_eq!(stack.layers().len(), 2);
        assert_eq!(stack.active, 0);
        assert_eq!(stack.layer_ids()[1], ids[3], "the layer above is untouched");
        assert_eq!(stack.pixel_at(5, 5), red);
        assert_eq!(stack.pixel_at(15, 15), blue);
        assert!(stack.undo(), "one undo step");
        assert_eq!(stack.layer_ids(), ids);
        assert!(stack.redo() && stack.layers().len() == 2);
    }

    /// Straight-alpha pixels of every kind: transparent, opaque and in between (also `io`'s tests).
    pub(crate) fn noise(w: usize, h: usize, mut seed: u32) -> Vec<u8> {
        let mut rgba = Vec::with_capacity(w * h * 4);
        for _ in 0..w * h {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = seed.to_be_bytes();
            let a = match v[3] % 4 {
                0 => 0,
                1 => 255,
                _ => v[3],
            };
            rgba.extend([v[0], v[1], v[2], a]);
        }
        rgba
    }

    #[test]
    fn layer_opacity_accessor_sanitizes_invalid_values() {
        let mut stack = LayerStack::new(2, 2);
        stack.layers[0].opacity = 0.25;
        assert_eq!(stack.layer_opacity(0), 0.25);
        stack.layers[0].opacity = f64::NAN;
        assert_eq!(stack.layer_opacity(0), 1.0);
        assert_eq!(stack.layer_opacity(1), 1.0);
    }

    #[test]
    fn the_layers_around_a_brush_are_flattened_as_the_canvas_shows_them() {
        let px = |r: u8, g: u8, b: u8, a: u8| u32::from_ne_bytes([r, g, b, a]);
        // Bottom: opaque red. Middle (selected): blank. Top: half-transparent blue at 50% opacity.
        let mut stack = LayerStack::new(300, 300);
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 300 }, px(255, 0, 0, 255));
        stack.add_layer();
        stack.add_layer();
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 300 }, px(0, 0, 128, 128));
        stack.layers[2].opacity = 0.5;
        stack.select_layer(1);
        let (below, above, opacity) = stack.layers_around();
        assert_eq!((below.len(), above.len(), opacity), (1, 1, 1.0));
        let src = crate::brush::source::PickupSource::new(300, 300, below, above, opacity);
        let (mut b, mut a) = (vec![0; 4], vec![0; 4]);
        src.read_row(10, 298, &mut b, &mut a);
        assert_eq!(b[0], px(255, 0, 0, 255));
        assert_eq!(a[0], px(0, 0, 64, 64), "the top layer at half opacity");
        assert_eq!((b[2], a[2]), (0, 0), "off the canvas is blank");
        // The same as the stack's own flattening (only the selected layer, blank here, between).
        let shown = stack.sample_area(1, 1, 1, |_, _| (5.0, 5.0));
        let mut over = [0u32; 4];
        layer_over(&mut over, b[0], 1.0);
        layer_over(&mut over, a[0], 1.0);
        assert_eq!(over.map(|c| c as u8).to_vec(), shown);
    }

    #[test]
    fn viewport_sampling_applies_layer_opacity_like_pixel_compositing() {
        let rgba = [200u8, 100, 50, 128].repeat(4);
        let stack = LayerStack::from_data(StackData {
            w: 2,
            h: 2,
            layers: vec![LayerData {
                name: "Translucent".into(),
                visible: true,
                locked: false,
                opacity: 0.5,
                pixels: data_from_rgba(2, 2, &rgba),
            }],
            active: 0,
        });
        let expected = stack.pixel_at(0, 0).to_ne_bytes();
        let sampled = stack.sample_area_part(1, 1, 1, LayerPart::All, |_, _| (0.0, 0.0));
        assert_eq!(&sampled[..4], &expected);
    }

    #[test]
    fn tile_parallel_composite_matches_pixel_reference() {
        let (w, h) = (620usize, 530usize);
        let layers = vec![
            LayerData {
                name: "Base".into(),
                visible: true,
                locked: false,
                opacity: 1.0,
                pixels: data_from_rgba(w as i32, h as i32, &noise(w, h, 11)),
            },
            LayerData {
                name: "Tint".into(),
                visible: true,
                locked: false,
                opacity: 0.37,
                pixels: data_from_rgba(w as i32, h as i32, &noise(w, h, 29)),
            },
            LayerData {
                name: "Hidden".into(),
                visible: false,
                locked: false,
                opacity: 0.8,
                pixels: data_from_rgba(w as i32, h as i32, &noise(w, h, 47)),
            },
        ];
        let stack = LayerStack::from_data(StackData { w: w as i32, h: h as i32, layers, active: 1 });
        let stack = &stack;

        let expected: Vec<u8> = (0..h as i32)
            .flat_map(|y| {
                (0..w as i32).flat_map(move |x| {
                    let [r, g, b, a] = stack.pixel_at(x, y).to_ne_bytes();
                    unpremultiply(r, g, b, a)
                })
            })
            .collect();
        assert_eq!(stack.composite_rgba(), expected);
    }

    #[test]
    fn tile_damage_is_consumed_by_renderer_and_republished_for_undo() {
        let mut stack = LayerStack::new(64, 64);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 4, y0: 5, x1: 12, y1: 13 }, INK);
        assert!(stack.end_stroke());

        let dirty = stack.tile_render_data(0, 0, 0).expect("painted tile").damage;
        assert!(dirty.x1 > dirty.x0 && dirty.y1 > dirty.y0);
        let _prepared = stack.take_tile_render_data(0, 0, 0).expect("renderer source");
        assert_eq!(stack.tile_render_data(0, 0, 0).expect("tile remains").damage, IRect::EMPTY);

        assert!(stack.undo());
        let undone = stack.tile_render_data(0, 0, 0).expect("undo leaves tile allocated").damage;
        assert!(undone.x1 > undone.x0 && undone.y1 > undone.y0);
    }

    #[test]
    fn shared_snapshot_is_immutable_and_copy_on_write_after_capture() {
        let mut stack = LayerStack::new(32, 32);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, INK);
        assert!(stack.end_stroke());

        let before_state = stack.state_id();
        let before_stamp = stack.composite_stamp();
        let before_tile = stack.tile_render_data(0, 0, 0).expect("painted tile");
        let before_revision = before_tile.revision;
        let snapshot = stack.snapshot_shared();
        assert_eq!(snapshot.state_id(), before_state);
        assert_eq!(snapshot.document_id(), stack.document_id());
        assert_eq!(snapshot.document_revision(), stack.revision);
        let shared_pixels = snapshot.layers[0].tiles[0].as_ref().expect("shared tile").clone();
        assert!(std::sync::Arc::ptr_eq(
            &shared_pixels,
            &stack.layers[0].doc.tiles[0].as_ref().expect("live tile").pix,
        ));

        // The live document mutates the tile; copy-on-write must preserve the captured source.
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 8, y0: 8, x1: 12, y1: 12 }, 0x0202_0202);
        assert!(stack.end_stroke());
        let after_tile = stack.tile_render_data(0, 0, 0).expect("still-painted tile");
        assert_ne!(after_tile.revision, before_revision);
        assert!(!std::sync::Arc::ptr_eq(
            &shared_pixels,
            &stack.layers[0].doc.tiles[0].as_ref().expect("updated tile").pix,
        ));
        assert_ne!(stack.composite_stamp(), before_stamp);
        assert_ne!(stack.state_id(), before_state);

        let prepared = snapshot.prepare().expect("worker-side snapshot preparation");
        assert_eq!(prepared.composite.data().len(), 32 * 32 * 4);
        let old_layer = prepared.layers[0].rgba.as_ref().expect("non-empty layer");
        assert_eq!(&old_layer.data()[0..4], &[255, 255, 255, 1]);
        assert_eq!(&old_layer.data()[(8 * 32 + 8) * 4..(8 * 32 + 8) * 4 + 4], &[0, 0, 0, 0]);
        assert_eq!(&prepared.composite.data()[(8 * 32 + 8) * 4..(8 * 32 + 8) * 4 + 4], &[0, 0, 0, 0]);
    }

    #[test]
    fn tile_revisions_change_on_write_but_layer_ids_survive_reordering() {
        let mut stack = LayerStack::new(32, 32);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 1, y0: 1, x1: 2, y1: 2 }, INK);
        assert!(stack.end_stroke());
        let layer_id = stack.layers()[0].id;
        let revision = stack.tile_render_data(0, 0, 0).unwrap().revision;
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 3, y0: 3, x1: 4, y1: 4 }, INK);
        assert!(stack.end_stroke());
        assert_ne!(stack.tile_render_data(0, 0, 0).unwrap().revision, revision);
        assert_eq!(stack.layer_ids(), vec![layer_id]);
    }

    #[test]
    fn layers_come_back_from_a_file_exactly() {
        let (w, h) = (300usize, 270usize); // more than one tile each way
        let mut stack = LayerStack::new(w as i32, h as i32);
        stack.layers[0].doc = Doc::from_data(data_from_rgba(w as i32, h as i32, &noise(w, h, 7)));
        stack.layers[0].name = "Ink".into();
        stack.add_layer(); // an empty one
        stack.add_layer();
        let top = stack.layers.len() - 1;
        stack.layers[top].doc = Doc::from_data(data_from_rgba(w as i32, h as i32, &noise(w, h, 99)));
        stack.layers[top].visible = false;
        stack.layers[top].opacity = 0.5;
        stack.layers[top].locked = true;
        stack.active = 1;

        let snap = stack.snapshot();
        assert_eq!((snap.w, snap.h, snap.layers.len(), snap.active), (w as u32, h as u32, 3, 1));
        assert!(snap.layers[1].rgba.is_none(), "an empty layer is saved as empty");
        assert_eq!(snap.composite.data().len(), w * h * 4);

        let data = StackData {
            w: w as i32,
            h: h as i32,
            layers: snap
                .layers
                .into_iter()
                .map(|l| LayerData {
                    name: l.name,
                    visible: l.visible,
                    locked: l.locked,
                    opacity: l.opacity,
                    pixels: match l.rgba {
                        Some(px) => data_from_rgba(w as i32, h as i32, px.data()),
                        None => DocData::blank(w as i32, h as i32),
                    },
                })
                .collect(),
            active: snap.active,
        };
        let back = LayerStack::from_data(data);

        let (a, b) = (stack.layers(), back.layers());
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(&b) {
            assert_eq!((&x.name, x.visible, x.locked, x.selected), (&y.name, y.visible, y.locked, y.selected));
        }
        assert_eq!(back.layers[top].opacity, 0.5);
        for i in 0..stack.layers.len() {
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    assert_eq!(stack.layers[i].doc.pixel_at(x, y), back.layers[i].doc.pixel_at(x, y), "layer {i} at {x},{y}");
                }
            }
        }
        assert_eq!(stack.composite_rgba(), back.composite_rgba());
    }
}
