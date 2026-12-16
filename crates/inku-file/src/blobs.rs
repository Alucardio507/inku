//! The blob cache: layers whose pixels did not change since the last save reuse their
//! encoded blobs instead of being encoded again.

use super::*;

/// A layer's encoded images, as they go into the box.
pub(super) struct Blobs {
    pub(super) colours: Vec<u8>,
    pub(super) alpha: Vec<u8>,
}

/// The encoded layers of the last successful save or open. A save looks here before compressing
/// a layer: a candidate is only ever used after it has been decoded and compared pixel by pixel
/// with the layer, exactly like a freshly encoded one. So a stale or wrong entry can cost a
/// wasted decode, never a wrong file. Saving after changing one layer of many then compresses
/// only that layer.
pub(super) struct BlobCache {
    pub(super) w: u32,
    pub(super) h: u32,
    /// Per layer index: the fingerprint of the straight RGBA it was saved from (`None` when it
    /// came from opening a file: then it is tried for the layer at the same index), and its blobs.
    pub(super) layers: Vec<(Option<u64>, std::sync::Arc<Blobs>)>,
    /// The fingerprint of the flattened picture (RGB over white) and its container (signature,
    /// boxes and codestream, without the layers box), from the last save.
    pub(super) picture: Option<(u64, Vec<u8>)>,
}

pub(super) static BLOB_CACHE: Mutex<Option<BlobCache>> = Mutex::new(None);

/// Most compressed bytes kept for reuse; a bigger drawing is simply not cached.
pub(super) const BLOB_CACHE_MAX_BYTES: usize = 256 << 20;

pub(super) fn blob_cache() -> std::sync::MutexGuard<'static, Option<BlobCache>> {
    BLOB_CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Remember the blobs of a finished save or open (or forget everything if they are too big).
pub(super) fn remember_blobs(w: u32, h: u32, layers: Vec<(Option<u64>, std::sync::Arc<Blobs>)>, picture: Option<(u64, Vec<u8>)>) {
    let bytes: usize = layers.iter().map(|(_, b)| b.colours.len() + b.alpha.len()).sum::<usize>()
        + picture.as_ref().map_or(0, |(_, p)| p.len());
    *blob_cache() = (bytes <= BLOB_CACHE_MAX_BYTES).then_some(BlobCache { w, h, layers, picture });
}

/// The picture container of the last save, if it was made from a flattened picture with
/// fingerprint `fp` (still to be verified before use).
pub(super) fn cached_picture(w: u32, h: u32, fp: u64) -> Option<Vec<u8>> {
    let cache = blob_cache();
    let cache = cache.as_ref().filter(|c| (c.w, c.h) == (w, h))?;
    cache.picture.as_ref().filter(|(f, _)| *f == fp).map(|(_, p)| p.clone())
}

/// A candidate for layer `index` of a `w`x`h` drawing whose pixels have fingerprint `fp`: first
/// any layer saved from the same pixels (layers may have moved), else what was opened at `index`.
pub(super) fn cached_blobs(w: u32, h: u32, index: usize, fp: u64) -> Option<std::sync::Arc<Blobs>> {
    let cache = blob_cache();
    let cache = cache.as_ref().filter(|c| (c.w, c.h) == (w, h))?;
    cache.layers.iter().find(|(f, _)| *f == Some(fp))
        .or_else(|| cache.layers.get(index).filter(|(f, _)| f.is_none()))
        .map(|(_, b)| b.clone())
        .filter(|b| !b.colours.is_empty())
}

/// A fast 64-bit fingerprint of a pixel buffer, over all cores. It only picks a candidate to
/// verify, so collisions cost time, never correctness.
pub(super) fn fingerprint(px: &[u8]) -> u64 {
    const PART: usize = 1 << 20;
    let ranges: Vec<(usize, usize)> = (0..px.len().div_ceil(PART)).map(|c| (c * PART, ((c + 1) * PART).min(px.len()))).collect();
    let parts = inku_core::compute::par_map(&ranges, |&(a, b)| {
        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ a as u64;
        let (words, rest) = px[a..b].as_chunks::<8>();
        for w in words {
            h = (h ^ u64::from_le_bytes(*w)).wrapping_mul(0xFF51_AFD7_ED55_8CCD).rotate_left(31);
        }
        for &byte in rest {
            h = (h ^ byte as u64).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
        }
        h
    });
    parts.into_iter().fold(px.len() as u64, |acc, h| (acc.rotate_left(17) ^ h).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// Do `blob`'s images decode to exactly the straight RGBA `px` of a `w`x`h` layer?
pub(super) fn blobs_match(blob: &Blobs, px: &[u8], w: u32, h: u32) -> Result<bool, String> {
    let (c, a) = decode_pair(&blob.colours, &blob.alpha);
    let c = c?;
    let a = a.transpose()?;
    Ok((c.w, c.h) == (w, h) && a.as_ref().is_none_or(|a| (a.w, a.h) == (w, h)) && same_layer(px, &c, a.as_ref()))
}
