//! Lifting pixels off a layer for the transform tool and the clipboard, and putting them
//! back down (commit, paste).

use super::*;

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
pub(super) const MAX_LIFT_PIXELS: i64 = 16384 * 16384;

/// Copies canvas row `y`, columns `x0 .. x0 + out.len()`, out of the tile grid in one slice copy
/// per tile. `out` must already be blank (empty tiles are skipped); the span must lie on the canvas.
pub(super) fn copy_row_from_tiles(tiles: &[Option<Box<Tile>>], tw: i32, y: i32, x0: i32, out: &mut [u32]) {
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

/// Calls `f(row, a, b)` for every run of selected pixels in the part `local` of tile `idx` (all
/// in tile coordinates).
fn selected_rows(sel: &Selection, tw: i32, idx: usize, local: IRect, mut f: impl FnMut(i32, i32, i32)) {
    let (ox, oy) = (idx as i32 % tw * TILE, idx as i32 / tw * TILE);
    for ly in local.y0..local.y1 {
        sel.runs(oy + ly, ox + local.x0, ox + local.x1, &mut |a, b| f(ly, a - ox, b - ox));
    }
}

/// The pixels a transform picked up. The canvas no longer holds them: they come back through
/// `Doc::commit_lifted` (or `Doc::abort_stroke`).
pub struct Lifted {
    /// Where they were (canvas coordinates).
    pub bounds: IRect,
    /// `bounds` wide and tall, premultiplied; blank wherever nothing was picked up. (Shared: with
    /// the clipboard and the texture that shows it.)
    pub pix: Arc<Vec<u32>>,
    pub what: Source,
    /// The selection's outlines (canvas coordinates) to carry along; `None` = no selection.
    pub shapes: Option<Vec<Vec<(f32, f32)>>>,
    /// The selection as it was, for the one history step this makes (`None` = there was none).
    pub(super) before: Option<Box<Selection>>,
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
    pub pix: Arc<Vec<u32>>,
    pub shapes: Option<Vec<Vec<(f32, f32)>>>,
}

impl Doc {
    /// The smallest rectangle holding everything that is drawn (`None`: nothing is).
    pub(super) fn content_bounds(&self) -> Option<IRect> {
        let _part = inku_diag::part("lift: find the bounds");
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
        self.lift_within(None)
    }

    /// `lift`, but with no selection the rectangle `area` is picked up (when given) instead of
    /// this layer's own drawn bounds: layers lifted together share one rectangle.
    pub(super) fn lift_within(&mut self, area: Option<IRect>) -> Result<Lifted, LiftError> {
        let _part = inku_diag::part("lift: copy the pixels");
        let lift_started = std::time::Instant::now();
        self.end_stroke();
        let selected = self.sel.is_active();
        let found = if selected { self.sel.bounds() } else { area.or_else(|| self.content_bounds()) };
        let bounds = found.ok_or(LiftError::Empty)?;
        let (bw, bh) = ((bounds.x1 - bounds.x0) as i64, (bounds.y1 - bounds.y0) as i64);
        if bw * bh > MAX_LIFT_PIXELS {
            return Err(LiftError::TooLarge);
        }
        // The lifted bitmap, the history copy of the hole it leaves and the copy a clipboard or
        // preview makes: refuse before allocating if the machine cannot hold about three of them.
        if available_memory_bytes().is_some_and(|free| (bw * bh) as u64 * 4 * 3 > free) {
            inku_diag::log::note(format!("transform lift refused: {} MP needs about {} MB, not enough free memory", bw * bh / 1_000_000, (bw * bh * 12) >> 20));
            return Err(LiftError::TooLarge);
        }
        let (bw, bh) = (bw as usize, bh as usize);
        let mut pix = vec![0u32; bw * bh];

        self.begin_stroke();
        // Copied by whole tile rows on all cores, and only what is there is blanked (a tile that
        // is not there needs nothing).
        let whole = !selected || self.sel.is_all();
        const ROWS: usize = 16;
        let (tiles, sel, tw) = (&self.tiles, &self.sel, self.tw);
        par_chunks(&mut pix, bw * ROWS, |chunk, rows| {
            for (r, row) in rows.chunks_mut(bw).enumerate() {
                let y = bounds.y0 + (chunk * ROWS + r) as i32;
                if whole {
                    copy_row_from_tiles(tiles, tw, y, bounds.x0, row);
                } else {
                    sel.runs(y, bounds.x0, bounds.x1, &mut |a, b| {
                        copy_row_from_tiles(tiles, tw, y, a, &mut row[(a - bounds.x0) as usize..(b - bounds.x0) as usize]);
                    });
                }
            }
        });
        if whole {
            self.clear_existing_rect(bounds);
        } else {
            self.clear_selected(bounds);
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
        inku_diag::log::timed("transform: lift (pick up pixels) > 500 ms", lift_started, 500.0);
        Ok(Lifted { bounds, pix: Arc::new(pix), what, shapes, before })
    }

    /// Blanks the selected pixels inside `r`, on all cores; only in tiles that exist.
    fn clear_selected(&mut self, r: IRect) {
        let _part = inku_diag::part("lift: blank what was lifted");
        // Per tile: where there is something to blank.
        let sel = &self.sel;
        let jobs: Vec<(usize, IRect)> = par_map(&self.tiles_in(r), |&(idx, local)| {
            let tile = self.tiles[idx].as_deref()?;
            let mut hit = IRect::EMPTY;
            selected_rows(sel, self.tw, idx, local, |ly, a, b| {
                if tile.pix[(ly * TILE + a) as usize..(ly * TILE + b) as usize].iter().any(|&p| p != 0) {
                    hit = hit.union(IRect { x0: a, y0: ly, x1: b, y1: ly + 1 });
                }
            });
            (hit.x0 < hit.x1).then_some((idx, hit))
        })
        .into_iter()
        .flatten()
        .collect();
        for &(idx, local) in &jobs {
            self.tile_for_write(idx, local);
        }
        let sel = std::mem::replace(&mut self.sel, Selection::new(1, 1));
        let tw = self.tw;
        let blank = jobs.iter().any(|&(idx, _)| sel.covers_tile(idx)).then(|| tile::shared_uniform(0));
        self.write_tiles(&jobs, |pix, idx, local| {
            if let Some(blank) = blank.as_ref().filter(|_| sel.covers_tile(idx)) {
                *pix = blank.clone(); // (one allocation for all of them)
                return;
            }
            let pix = Arc::make_mut(pix);
            selected_rows(&sel, tw, idx, local, |ly, a, b| pix[(ly * TILE + a) as usize..(ly * TILE + b) as usize].fill(0));
        });
        self.sel = sel;
    }

    /// The tiles `r` covers on the canvas, in index order, each with the part covered (tile
    /// coordinates).
    pub(super) fn tiles_in(&self, r: IRect) -> Vec<(usize, IRect)> {
        let r = IRect { x0: r.x0.max(0), y0: r.y0.max(0), x1: r.x1.min(self.w), y1: r.y1.min(self.h) };
        let mut out = Vec::new();
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return out;
        }
        for ty in r.y0 / TILE..=(r.y1 - 1) / TILE {
            for tx in r.x0 / TILE..=(r.x1 - 1) / TILE {
                let (ox, oy) = (tx * TILE, ty * TILE);
                let local = IRect { x0: r.x0.max(ox) - ox, y0: r.y0.max(oy) - oy, x1: r.x1.min(ox + TILE) - ox, y1: r.y1.min(oy + TILE) - oy };
                out.push(((ty * self.tw + tx) as usize, local));
            }
        }
        out
    }

    /// Blends a picture (premultiplied source-over) onto `area` of the canvas, on all cores:
    /// `sample(y, x0, row)` gives its pixels of canvas row `y` from `x0` on. Only tiles where the
    /// picture has something are touched. (Sampled twice at most, never kept: a canvas-wide
    /// picture would be another gigabyte.)
    fn blend_sampled(&mut self, area: IRect, sample: impl Fn(i32, i32, &mut [u32]) + Send + Sync) {
        let tw = self.tw;
        let row_of = |idx: usize, local: IRect, ly: i32, buf: &mut [u32; TILE as usize]| {
            let (ox, oy) = (idx as i32 % tw * TILE, idx as i32 / tw * TILE);
            let n = (local.x1 - local.x0) as usize;
            sample(oy + ly, ox + local.x0, &mut buf[..n]);
            n
        };
        // Per tile: its first to its last row with something on it.
        let jobs: Vec<(usize, IRect)> = par_map(&self.tiles_in(area), |&(idx, local)| {
            let mut buf = [0; TILE as usize];
            let mut any = |ly: &i32| {
                let n = row_of(idx, local, *ly, &mut buf);
                buf[..n].iter().any(|&p| p != 0)
            };
            let y0 = (local.y0..local.y1).find(&mut any)?;
            let y1 = (y0..local.y1).rev().find(&mut any)? + 1;
            Some((idx, IRect { y0, y1, ..local }))
        })
        .into_iter()
        .flatten()
        .collect();
        for &(idx, local) in &jobs {
            self.tile_for_write(idx, local);
        }
        self.write_tiles(&jobs, |pix, idx, local| {
            let pix = Arc::make_mut(pix);
            let mut buf = [0; TILE as usize];
            for ly in local.y0..local.y1 {
                let n = row_of(idx, local, ly, &mut buf);
                let at = (ly * TILE + local.x0) as usize;
                for (d, &s) in pix[at..at + n].iter_mut().zip(&buf) {
                    *d = over(s, *d);
                }
            }
        });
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

    /// Puts a lifted bitmap back, where `xf` says (nearest-neighbour resampling, over whatever
    /// is there, cut off at the canvas edge), moves the selection's outline along with it, and
    /// closes the session's stroke: ONE history step that undoes all of it, the lift included.
    /// Returns true if a history step was made.
    pub fn commit_lifted(&mut self, lifted: Lifted, xf: Xf) -> bool {
        let _part = inku_diag::part("lift: put down");
        let commit_started = std::time::Instant::now();
        let (sw, sh) = lifted.size();
        if xf.rotation_mdeg == 0 {
            let area = IRect { x0: xf.l.max(0), y0: xf.t.max(0), x1: xf.r.min(self.w), y1: xf.b.min(self.h) };
            let cols = if area.x0 < area.x1 { xf.src_cols(sw, area.x0, area.x1) } else { Vec::new() };
            self.blend_sampled(area, |y, x0, row| {
                let from = xf.src_row(sh, y) as usize * sw as usize;
                let src = &lifted.pix[from..from + sw as usize];
                for (o, &u) in row.iter_mut().zip(&cols[(x0 - area.x0) as usize..]) {
                    *o = src[u as usize];
                }
            });
        } else {
            // A rotated box is no longer axis-aligned. Sample each destination pixel centre by
            // applying the inverse transform and looking up the nearest source pixel.
            let b = xf.bounds();
            let area = IRect { x0: b.x0.max(0), y0: b.y0.max(0), x1: b.x1.min(self.w), y1: b.y1.min(self.h) };
            let (sin, cos) = xf.rotation_sin_cos();
            self.blend_sampled(area, |y, x0, row| {
                for (o, x) in row.iter_mut().zip(x0..) {
                    *o = xf
                        .source_pixel_with_trig(sw, sh, x, y, sin, cos)
                        .map_or(0, |(sx, sy)| lifted.pix[sy as usize * sw as usize + sx as usize]);
                }
            });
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
        inku_diag::log::timed("transform: apply (resample + history step) > 500 ms", commit_started, 500.0);
        made_step
    }
}
