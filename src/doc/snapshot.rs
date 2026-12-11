//! The document as data: snapshots for saving (taken without stopping the drawing), the
//! flattened picture, and the data a document is built from when opened.

use super::*;

/// Raw tile pixels, built off the main thread when opening a file.
pub struct DocData {
    pub w: i32,
    pub h: i32,
    pub(super) tiles: Vec<Option<Vec<u32>>>,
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
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) active: usize,
    pub(super) state_id: u64,
    pub(super) document_id: u64,
    pub(super) document_revision: u64,
    pub(super) layers: Vec<LayerSnapshot>,
}

#[derive(Clone)]
pub(super) struct LayerSnapshot {
    pub(super) name: String,
    pub(super) visible: bool,
    pub(super) locked: bool,
    pub(super) opacity: f64,
    pub(super) tw: usize,
    pub(super) tiles: Vec<Option<Arc<Vec<u32>>>>,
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
pub(super) fn available_memory_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb: u64 = text.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

pub(super) fn snapshot_rgba_buffer(w: u32, h: u32, data: Vec<u8>) -> Result<PixelBuffer, String> {
    let stride = usize::try_from(w)
        .ok()
        .and_then(|width| width.checked_mul(4))
        .ok_or_else(|| "RGBA row size overflows address space".to_string())?;
    PixelBuffer::from_u8(w, h, stride, PixelLayout::Rgba8, AlphaMode::Straight, ColorSpace::Unspecified, data)
}

pub(super) fn zeroed_bytes(len: usize, purpose: &str) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len)
        .map_err(|_| format!("not enough memory to allocate {purpose} ({} bytes)", len))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

pub(super) fn snapshot_layer_is_blank(layer: &LayerSnapshot) -> bool {
    layer.tiles.iter().all(|tile| tile.as_ref().is_none_or(|pixels| pixels.iter().all(|&p| p == 0)))
}

pub(super) fn snapshot_layer_rgba(w: u32, h: u32, layer: &LayerSnapshot) -> Result<Vec<u8>, String> {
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

pub(super) fn composite_snapshot_rgba(w: u32, h: u32, layers: &[LayerSnapshot]) -> Result<Vec<u8>, String> {
    let (w, h) = (w as usize, h as usize);
    let row_bytes = w.checked_mul(4).ok_or_else(|| "composite row size overflows address space".to_string())?;
    let total = row_bytes.checked_mul(h).ok_or_else(|| "composite buffer size overflows address space".to_string())?;
    let mut out = zeroed_bytes(total, "composite RGBA buffer")?;
    struct CompositeLayer<'a> {
        opacity: f64,
        tiles: Vec<Option<&'a [u32]>>,
    }
    let visible: Vec<CompositeLayer<'_>> = layers.iter().filter(|layer| layer.visible).map(|layer| CompositeLayer {
        opacity: layer.opacity,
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
pub(super) fn unpremultiply(r: u8, g: u8, b: u8, a: u8) -> [u8; 4] {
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
    let n = tw * th;
    let mut slots: Vec<(i32, Option<Vec<u32>>)> = (0..n).map(|i| (i, None)).collect();
    // Dynamic scheduling: all-paper tiles finish instantly, dense ones take a while.
    par_each(&mut slots, |(i, slot)| *slot = build_tile(*i % tw, *i / tw, w, h, ch, px));
    DocData { w, h, tiles: slots.into_iter().map(|(_, t)| t).collect() }
}

/// One tile, None if it is all paper.
pub(super) fn build_tile(tx: i32, ty: i32, w: i32, h: i32, ch: usize, px: &[u8]) -> Option<Vec<u32>> {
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

impl LayerStack {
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
}
