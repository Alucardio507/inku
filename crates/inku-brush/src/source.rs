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
//!     (1 - its alpha)) * (1 - above's alpha)`. The GPU shader
//!     (`gpu_wet`, `seen_at`) computes it.
//!   * Paint is only ever laid on the selected layer: blending with `Below` on an empty layer
//!     paints the picture under it there, smeared, and leaves the layers under it untouched.

use std::sync::{Arc, OnceLock};

use super::preset::PickFrom;
use inku_doc::{LayerStack, LayerTiles, layer_over};

const TILE: i32 = inku_doc::TILE;
const TILE_PIX: usize = (TILE * TILE) as usize;

/// The layers around the one being painted, flattened on demand.
pub struct PickupSource {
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

}

#[cfg(test)]
mod tests {
    use super::*;
    use inku_doc::{DocData, LayerData, StackData, TILE, data_from_pixels, layer_over};

    #[test]
    fn the_layers_around_a_brush_are_flattened_as_the_canvas_shows_them() {
        let px = |r: u8, g: u8, b: u8, a: u8| u32::from_ne_bytes([r, g, b, a]);
        // Bottom: opaque red. Middle (selected): blank. Top: half-transparent blue at 50% opacity.
        // (Built as a file load builds it: layer opacity is set no other way from outside.)
        let layer = |rgba: Option<[u8; 4]>, opacity: f32| LayerData {
            name: String::new(),
            visible: true,
            locked: false,
            opacity,
            pixels: match rgba {
                Some(c) => data_from_pixels(300, 300, 4, &c.repeat(300 * 300)),
                None => DocData::blank(300, 300),
            },
        };
        let stack = LayerStack::from_data(StackData {
            w: 300,
            h: 300,
            // straight alpha: premultiplied (0, 0, 128, 128) as the file gives it
            layers: vec![layer(Some([255, 0, 0, 255]), 1.0), layer(None, 1.0), layer(Some([0, 0, 255, 128]), 0.5)],
            active: 1,
        });
        let (below, above, opacity) = stack.layers_around();
        assert_eq!((below.len(), above.len(), opacity), (1, 1, 1.0));
        let src = PickupSource::new(300, 300, below, above, opacity);
        let tile = TILE;
        let (Some(bt), Some(at)) = src.tile(298 / tile, 10 / tile) else { panic!("both pictures have the tile") };
        let at_px = (10 % tile * tile + 298 % tile) as usize;
        let (b, a) = ([bt[at_px]], [at[at_px]]);
        assert_eq!(b[0], px(255, 0, 0, 255));
        assert_eq!(a[0], px(0, 0, 64, 64), "the top layer at half opacity");
        assert_eq!(src.tile(300 / tile + 1, 0), (None, None), "off the canvas is blank");
        // The same as the stack's own flattening (only the selected layer, blank here, between).
        let shown = stack.sample_area(1, 1, 1, |_, _| (5.0, 5.0));
        let mut over = [0u32; 4];
        layer_over(&mut over, b[0], 1.0);
        layer_over(&mut over, a[0], 1.0);
        assert_eq!(over.map(|c| c as u8).to_vec(), shown);
    }
}
