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
    pub pix: Vec<u32>,
    pub shapes: Option<Vec<Vec<(f32, f32)>>>,
}

impl Doc {
    /// The smallest rectangle holding everything that is drawn (`None`: nothing is).
    pub(super) fn content_bounds(&self) -> Option<IRect> {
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
        inku_diag::log::timed("transform: lift (pick up pixels) > 500 ms", lift_started, 500.0);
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
        inku_diag::log::timed("transform: apply (resample + history step) > 500 ms", commit_started, 500.0);
        made_step
    }
}
