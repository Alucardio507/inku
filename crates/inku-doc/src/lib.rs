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
//!
//! Files: this one holds a layer (`Doc`) and its core; `tile`, `paint`, `fill`, `pixels`, `lift` and
//! `preview` work on one layer, `history` is its undo. `stack` is the layer stack, `stack_history`
//! its one timeline, `render_data` what the canvas reads, `snapshot` the document as data,
//! `select` the selection that clips painting (`pick` is several layers at once).

pub mod select;

use inku_core::compute::{par_chunks, par_each, par_map};
use inku_core::pixel_buffer::{AlphaMode, ColorSpace, PixelBuffer, PixelLayout};
use inku_core::raster::IRect;
#[cfg(test)]
use inku_core::raster::hull_rows;
use inku_core::pixel::{pixel, Ink};
use crate::select::Selection;
use inku_core::geometry::Xf;
use std::sync::Arc;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::ops::{Deref, DerefMut};

mod tile;
mod history;
mod paint;
mod fill;
mod pixels;
mod lift;
mod preview;
mod snapshot;
mod pick;
mod stack;
mod stack_history;
mod render_data;
mod writes;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod stack_tests;

pub use self::{history::*, lift::*, pixels::PixelMap, preview::*, render_data::*, snapshot::*, stack::*, tile::*, writes::*};
use self::{paint::*, stack_history::*};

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

const PARALLEL_MIN_PIXELS: usize = 1 << 20;
const PARALLEL_MIN_ITEMS: usize = 8;

pub fn as_bytes(p: &[u32]) -> &[u8] {
    // SAFETY: u32 -> u8 never violates alignment or validity; length is scaled by 4.
    unsafe { std::slice::from_raw_parts(p.as_ptr() as *const u8, p.len() * 4) }
}

pub struct Doc {
    w: i32,
    h: i32,
    tw: i32,
    th: i32,
    tiles: Vec<Option<Box<Tile>>>,
    /// Per grid cell: the renderer's view of its picture (see `RenderMeta`).
    render: Vec<RenderMeta>,
    /// Whole-layer maps made so far (undo and redo of them too): moves when `RenderMeta::from` is set.
    maps: u64,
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
    /// Patches packed in the background, waiting to be taken in (see `Doc::pack_patches`).
    packed: PackedQueue,
    /// One-colour tiles found in the background, waiting to be shared (see `take_uniform`).
    uniform: UniformQueue,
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
            maps: 0,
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
            packed: PackedQueue::default(),
            uniform: UniformQueue::default(),
        }
    }

    /// A page of opaque white with no history (see `paper`).
    pub fn white(w: i32, h: i32) -> Self {
        Doc::paper(w, h, (255, 255, 255))
    }

    /// A page of one opaque colour with no history: it is where a drawing starts, not an edit, so
    /// undo must never be able to take it away.
    pub fn paper(w: i32, h: i32, (r, g, b): (u8, u8, u8)) -> Self {
        let mut doc = Doc::new(w, h);
        let colour = inku_core::pixel::pixel(r, g, b, 255);
        // Whole tiles share one allocation (`shared_uniform`); only the canvas's right and
        // bottom edge tiles, part paper and part outside, get pixels of their own.
        let (fw, fh) = (w / TILE, h / TILE);
        let shared = shared_uniform(colour);
        for ty in 0..fh {
            for tx in 0..fw {
                doc.tiles[(ty * doc.tw + tx) as usize] = Some(Box::new(Tile { pix: shared.clone(), backup: Backup::None, touch: IRect::EMPTY }));
            }
        }
        doc.begin_stroke();
        doc.fill_rect(IRect { x0: fw * TILE, y0: 0, x1: w, y1: h }, colour);
        doc.fill_rect(IRect { x0: 0, y0: fh * TILE, x1: fw * TILE, y1: h }, colour);
        doc.end_stroke();
        doc.render = fresh_render(&doc.tiles, doc.tw, doc.th);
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
        let all: Vec<(usize, IRect)> = (0..doc.tiles.len()).map(|i| (i, IRect::EMPTY)).collect();
        doc.share_uniform(&all);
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

    // ---- history -----------------------------------------------------------

    /// Use the alpha channel of `source` as the current selection. The selection belongs to
    /// the document being edited, while the source may be any other layer in the stack.
    pub fn set_selection_from_alpha(&mut self, mut alpha: Selection) -> bool {
        // `edit_selection` detects a change by the version counter. A newly built alpha mask
        // starts at version 1, which may equal the current lasso's version, so make replacement
        // versions explicitly monotonic before handing it to the history helper.
        alpha.set_version_after(self.sel.version());
        self.edit_selection(|selection| *selection = alpha)
    }
}

impl LayerStack {
}
