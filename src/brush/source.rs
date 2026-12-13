//! What the wet engine picks paint up from when that is more than the layer it paints on
//! (`PickFrom::Below` / `PickFrom::All`): the visible layers below the selected one, and for
//! `All` those above it, each flattened into one premultiplied picture.
//!
//!   * Only the selected layer changes during a stroke, so the layers around it are fixed: they
//!     are taken when the stroke starts (`LayerStack::layers_around`, shared tiles, no copy) and
//!     flattened lazily, a tile at a time, the first time a stamp reads it.
//!   * Flattening uses the stack's own byte maths (`doc::layer_over`), so what is picked up is
//!     what the canvas shows. The live selected layer is combined with the two flattened
//!     pictures per read, in the brush's mixing space: `above + (layer * opacity + below *
//!     (1 - its alpha)) * (1 - above's alpha)`. That is `seen` below (the CPU reference, tests only);
//!     the GPU shader (`gpu_wet`, `seen_at`) computes the same.
//!   * Paint is only ever laid on the selected layer: blending with `Below` on an empty layer
//!     paints the picture under it there, smeared, and leaves the layers under it untouched.

use std::sync::{Arc, OnceLock};

use super::preset::PickFrom;
use crate::doc::{LayerStack, LayerTiles, layer_over};

const TILE: i32 = crate::doc::TILE;
const TILE_PIX: usize = (TILE * TILE) as usize;

/// The layers around the one being painted, flattened on demand.
pub struct PickupSource {
    #[cfg(test)]
    w: i32,
    h: i32,
    tiles_w: i32,
    below: Flat,
    above: Flat,
    /// The selected layer's opacity (how much of it the picture shows).
    pub opacity: f32,
}

/// Some layers, flattened one tile at a time the first time it is asked for.
struct Flat {
    layers: Vec<LayerTiles>,
    tiles: Vec<OnceLock<Option<Arc<Vec<u32>>>>>,
}

impl Flat {
    fn new(layers: Vec<LayerTiles>, n: usize) -> Self {
        Flat { layers, tiles: (0..n).map(|_| OnceLock::new()).collect() }
    }

    /// Tile `ti` flattened (`None`: nothing there).
    fn tile(&self, ti: usize) -> Option<&[u32]> {
        self.tiles[ti]
            .get_or_init(|| {
                let present: Vec<(&[u32], f64)> =
                    self.layers.iter().filter_map(|l| l.tiles.get(ti)?.as_ref().map(|t| (t.as_slice(), l.opacity))).collect();
                match present.as_slice() {
                    [] => None,
                    [(only, opacity)] if *opacity >= 1.0 => Some(Arc::new(only.to_vec())),
                    _ => {
                        let mut out = vec![0u32; TILE_PIX];
                        for (i, o) in out.iter_mut().enumerate() {
                            let mut px = [0u32; 4];
                            for &(t, opacity) in &present {
                                layer_over(&mut px, t[i], opacity);
                            }
                            *o = u32::from_ne_bytes([px[0] as u8, px[1] as u8, px[2] as u8, px[3] as u8]);
                        }
                        out.iter().any(|&p| p != 0).then(|| Arc::new(out))
                    }
                }
            })
            .as_deref()
            .map(Vec::as_slice)
    }
}

impl PickupSource {
    /// `below` and `above` as `LayerStack::layers_around` gives them (`above` empty for
    /// `PickFrom::Below`), on a `w` x `h` canvas.
    pub fn new(w: i32, h: i32, below: Vec<LayerTiles>, above: Vec<LayerTiles>, opacity: f64) -> Self {
        let tiles_w = (w + TILE - 1) / TILE;
        let n = (tiles_w * ((h + TILE - 1) / TILE)) as usize;
        PickupSource {
            #[cfg(test)]
            w,
            h,
            tiles_w,
            below: Flat::new(below, n),
            above: Flat::new(above, n),
            opacity: opacity.clamp(0.0, 1.0) as f32,
        }
    }

    /// What a brush that picks up `from` sees around the selected layer of `stack` (`None` for
    /// `PickFrom::Layer`, or when there is nothing around it to see).
    pub fn for_stack(stack: &LayerStack, from: PickFrom) -> Option<Arc<PickupSource>> {
        if from == PickFrom::Layer {
            return None;
        }
        let (below, mut above, opacity) = stack.layers_around();
        if from == PickFrom::Below {
            above.clear();
        }
        if below.is_empty() && above.is_empty() {
            return None;
        }
        Some(Arc::new(PickupSource::new(stack.width(), stack.height(), below, above, opacity)))
    }

    /// Tile (tx, ty) of the flattened layers below and above (`None`: nothing there).
    pub fn tile(&self, tx: i32, ty: i32) -> (Option<&[u32]>, Option<&[u32]>) {
        if tx < 0 || ty < 0 || tx >= self.tiles_w || ty * TILE >= self.h {
            return (None, None);
        }
        let ti = (ty * self.tiles_w + tx) as usize;
        (self.below.tile(ti), self.above.tile(ti))
    }

    /// One row of both pictures, from canvas pixel (`x0`, `y`) on (`below.len()` pixels; off the
    /// canvas reads as blank).
    #[cfg(test)]
    pub fn read_row(&self, y: i32, x0: i32, below: &mut [u32], above: &mut [u32]) {
        debug_assert_eq!(below.len(), above.len());
        below.fill(0);
        above.fill(0);
        if y < 0 || y >= self.h {
            return;
        }
        let x1 = (x0 + below.len() as i32).min(self.w);
        let mut x = x0.max(0);
        while x < x1 {
            let tx = x / TILE;
            let end = x1.min((tx + 1) * TILE);
            let (b, a) = self.tile(tx, y / TILE);
            let from = ((y % TILE) * TILE + x % TILE) as usize;
            let (i0, n) = ((x - x0) as usize, (end - x) as usize);
            if let Some(b) = b {
                below[i0..i0 + n].copy_from_slice(&b[from..from + n]);
            }
            if let Some(a) = a {
                above[i0..i0 + n].copy_from_slice(&a[from..from + n]);
            }
            x = end;
        }
    }
}

/// What the brush sees at a pixel: the live layer value `layer`, at `opacity`, over `below`, under
/// `above` (all premultiplied, in the mixing space, alpha 0..=1). `gpu_wet`'s `seen_at` matches.
#[cfg(test)]
#[inline]
pub fn seen(layer: [f32; 4], opacity: f32, below: [f32; 4], above: [f32; 4]) -> [f32; 4] {
    let keep_below = 1.0 - layer[3] * opacity;
    let keep = 1.0 - above[3];
    let mut out = [0.0f32; 4];
    for k in 0..4 {
        out[k] = above[k] + (layer[k] * opacity + below[k] * keep_below) * keep;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seen_is_the_layer_between_the_two() {
        let red = [1.0, 0.0, 0.0, 1.0];
        let half_blue = [0.0, 0.0, 0.5, 0.5];
        assert_eq!(seen([0.0; 4], 1.0, red, [0.0; 4]), red, "a blank layer shows what is below");
        assert_eq!(seen(half_blue, 1.0, red, [0.0; 4]), [0.5, 0.0, 0.5, 1.0]);
        assert_eq!(seen(half_blue, 0.0, red, [0.0; 4]), red, "at no opacity the layer is not seen");
        assert_eq!(seen(red, 1.0, [0.0; 4], half_blue), [0.5, 0.0, 0.5, 1.0], "what is above covers it");
    }
}
