//! Saving a drawing: checking it, and the save itself with its progress (flatten, encode, verify,
//! container, disk).

use super::*;

/// Cheap sanity and memory check before any big buffer exists.
fn check(snap: &Snapshot) -> Result<(), String> {
    let (w, h) = snap.dimensions();
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
        return Err(format!("image size {w}x{h} is not supported (maximum {MAX_DIM}x{MAX_DIM})"));
    }
    snap.validate()?;
    let estimated = save_peak_bytes_estimate(w, h);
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

/// Encode the drawing and its layers as lossless JPEG XL, verify the result, and write it to the
/// ticket's path atomically.
///
/// The ticket should be created before dispatching the worker so generation order follows the
/// user's requests, not nondeterministic worker start order.
/// Returns the size of the file written, in bytes. `progress` follows the work as it goes.
pub fn save_jxl_shared_with_ticket(ticket: SaveTicket, source: Snapshot, progress: &Progress) -> Result<u64, String> {
    inku_diag::log::busy(inku_diag::log::BUSY_SAVE, true);
    let result = if save_is_current(&ticket) {
        let encoding = std::time::Instant::now();
        let result = save_jxl_generation(&ticket, &source, progress);
        inku_diag::log::timed("save: encode + write > 2 s", encoding, 2000.0);
        result
    } else {
        Err("this save was superseded before preparation began".into())
    };
    inku_diag::log::busy(inku_diag::log::BUSY_SAVE, false);
    if result.is_err() {
        abandon_save(&ticket);
    }
    result
}

pub(super) fn superseded() -> String {
    "a newer save for this file superseded this one; the older result was discarded".to_string()
}

/// Peak memory of one save is about 10 bytes per pixel, whatever the layer count: the picture
/// phase holds a 4-byte composite + 3-byte flat copy + 3-byte decoded copy; the layer phase holds
/// one layer at a time (4 straight RGBA + 3 colours + 1 alpha, or 4 + 3 + 1 decoded). Files from
/// before grey alpha decode their alpha as 3 bytes, which the estimate still covers.
pub(crate) fn save_peak_bytes_estimate(w: u32, h: u32) -> usize {
    (w as usize).saturating_mul(h as usize).saturating_mul(10)
}

// Relative cost of each save step, for the progress bar (measured roughly on large drawings:
// an encode costs about twice its verifying decode; writing is cheap next to both).
pub(super) const W_FLATTEN: f64 = 1.0;

pub(super) const W_ENCODE: f64 = 4.0;

pub(super) const W_VERIFY: f64 = 2.0;

pub(super) const W_CONTAINER: f64 = 2.0;

pub(super) const W_DISK: f64 = 1.0;

pub(super) fn save_jxl_generation(ticket: &SaveTicket, input: &Snapshot, progress: &Progress) -> Result<u64, String> {
    if !save_is_current(ticket) {
        return Err(superseded());
    }
    let layer_total = input.layer_count();
    let total = W_FLATTEN + W_ENCODE + W_VERIFY + layer_total as f64 * (W_ENCODE + W_VERIFY) + W_CONTAINER + 2.0 * W_DISK;
    let mut steps = Steps::new(progress, total);
    steps.begin(0.0, "Checking the drawing");
    check(input)?;
    let (w, h) = input.dimensions();
    let rgba_len = expected_len(w, h, 4).ok_or_else(|| "the image dimensions overflow the supported buffer size".to_string())?;
    steps.begin(W_FLATTEN, "Flattening the layers over white (the preview image)");
    // Stage timings (only logged past 1 s): which part of a slow save to speed up.
    let stage = std::time::Instant::now();
    let flat = {
        let composite = input.composite_rgba()?;
        if composite.len() != rgba_len {
            return Err("the composite pixel buffer has the wrong size or layout".into());
        }
        over_white(&composite)
        // the 4-byte composite is dropped here; only the 3-byte flat picture stays
    };
    inku_diag::log::timed("save stage: composite + flatten > 1 s", stage, 1000.0);
    steps.end(W_FLATTEN);
    let bad = |what: &str| format!("verification failed: {what} does not match the drawing, nothing was written");
    let picture_ok = |probe: &[u8]| decode_jxl(probe).is_ok_and(|back| (back.w, back.h) == (w, h) && same_picture(&flat, &back));
    // `probe` is the picture in a container of the same shape as the file (picture + a layers
    // box), checked pixel by pixel now so the flattened copy can be freed before the layers are
    // built. It is kept: the finished file is this very container with the empty layers box
    // replaced by the real one, so its picture is byte for byte the one verified here.
    let flat_fp = fingerprint(&flat);
    let mut reused = None;
    if let Some(old) = cached_picture(w, h, flat_fp) {
        steps.begin(W_ENCODE + W_VERIFY, "Checking the unchanged preview image");
        let probe = assemble(old, &[])?;
        if picture_ok(&probe) {
            reused = Some(probe);
        }
    }
    let mut probe = match reused {
        Some(probe) => {
            steps.end(W_ENCODE + W_VERIFY);
            probe
        }
        None => {
            steps.begin(W_ENCODE, "Compressing the preview image (lossless)");
            let stage = std::time::Instant::now();
            let picture = encode_jxl(&flat, w, h, false)?;
            inku_diag::log::timed("save stage: picture encode > 1 s", stage, 1000.0);
            steps.end(W_ENCODE);
            if !save_is_current(ticket) {
                return Err(superseded());
            }
            steps.begin(W_VERIFY, "Verifying the preview image pixel by pixel");
            let stage = std::time::Instant::now();
            let probe = assemble(picture, &[])?;
            if !picture_ok(&probe) {
                return Err(bad("the encoded picture"));
            }
            inku_diag::log::timed("save stage: picture verify decode > 1 s", stage, 1000.0);
            steps.end(W_VERIFY);
            probe
        }
    };
    let empty_box = {
        let mut b = Vec::new();
        push_box(&mut b, LAYERS_BOX, &[]);
        b
    };
    if !probe.ends_with(&empty_box) {
        return Err(bad("the container of the encoded picture"));
    }
    let picture_len = probe.len() - empty_box.len();
    probe.truncate(picture_len);
    drop(flat);
    // Encode each layer, check it against its own pixels while they are still in memory, then
    // free everything of that layer before the next one is built.
    let mut blobs: Vec<(Option<u64>, std::sync::Arc<Blobs>)> = Vec::with_capacity(layer_total);
    let mut encode_ms = 0.0f64;
    let mut verify_ms = 0.0f64;
    for i in 0..layer_total {
        let which = format!("layer {} of {layer_total} · “{}”", i + 1, input.layer_props(i).0);
        steps.begin(W_ENCODE, format!("Compressing {which}"));
        let Some(px) = input.layer_rgba(i)? else {
            // an empty layer costs nothing
            blobs.push((None, std::sync::Arc::new(Blobs { colours: Vec::new(), alpha: Vec::new() })));
            steps.end(W_ENCODE + W_VERIFY);
            continue;
        };
        if px.len() != rgba_len {
            return Err(format!("layer {} has a pixel buffer with the wrong size or layout", i + 1));
        }
        // Unchanged since the last save or open? Then its blobs only need verifying.
        let fp = fingerprint(&px);
        if let Some(old) = cached_blobs(w, h, i, fp) {
            steps.begin(W_ENCODE + W_VERIFY, format!("Checking unchanged {which}"));
            let t = std::time::Instant::now();
            let reused = blobs_match(&old, &px, w, h).unwrap_or(false);
            verify_ms += t.elapsed().as_secs_f64() * 1000.0;
            if reused {
                steps.end(W_ENCODE + W_VERIFY);
                blobs.push((Some(fp), old));
                if !save_is_current(ticket) {
                    return Err(superseded());
                }
                continue;
            }
            steps.begin(W_ENCODE, format!("Compressing {which}"));
        }
        let t = std::time::Instant::now();
        let (colours, alpha) = split_layer(&px);
        let blob = Blobs {
            colours: encode_jxl(&colours, w, h, false)?,
            alpha: match &alpha {
                Some(a) => encode_jxl(a, w, h, true)?,
                None => Vec::new(),
            },
        };
        drop(colours);
        drop(alpha);
        encode_ms += t.elapsed().as_secs_f64() * 1000.0;
        steps.end(W_ENCODE);
        steps.begin(W_VERIFY, format!("Verifying {which}"));
        let t = std::time::Instant::now();
        if !blobs_match(&blob, &px, w, h)? {
            let name = input.layer_props(i).0;
            return Err(bad(&format!("layer {} (“{}”)", i + 1, name)));
        }
        verify_ms += t.elapsed().as_secs_f64() * 1000.0;
        steps.end(W_VERIFY);
        drop(px);
        blobs.push((Some(fp), std::sync::Arc::new(blob)));
        if !save_is_current(ticket) {
            return Err(superseded());
        }
    }
    if encode_ms >= 1000.0 {
        inku_diag::log::metric("save stage: layer encodes > 1 s", encode_ms, "ms");
    }
    if verify_ms >= 1000.0 {
        inku_diag::log::metric("save stage: layer verify decodes > 1 s", verify_ms, "ms");
    }

    // The container: layer box built from the encoded blobs, then checked as an opener would.
    steps.begin(W_CONTAINER, "Checking the finished file as an opener would read it");
    let lens: Vec<(usize, usize)> = blobs.iter().map(|(_, b)| (b.colours.len(), b.alpha.len())).collect();
    let props: Vec<(String, bool, bool, f32)> = (0..layer_total).map(|i| input.layer_props(i)).collect();
    let layer_box = write_layers(input, &blobs.iter().map(|(_, b)| b.clone()).collect::<Vec<_>>());
    let stage = std::time::Instant::now();
    let mut bytes = probe;
    bytes.reserve_exact(layer_box.len() + 16);
    push_box(&mut bytes, LAYERS_BOX, &layer_box);
    let layer_box_len = layer_box.len();
    drop(layer_box);
    // The picture part was decoded and compared pixel by pixel above; the layers box is parsed
    // back below exactly as an opener reads it, and must be the very box appended last.
    let payload = find_box(&bytes, LAYERS_BOX).ok_or_else(|| bad("the layer box"))?;
    let payload_end = payload.as_ptr() as usize + payload.len();
    if payload.len() != layer_box_len || payload_end != bytes.as_ptr() as usize + bytes.len() || bytes.len() - layer_box_len < picture_len {
        return Err(bad("the layer box"));
    }
    let (bw, bh, active, records) = parse_layers(payload)?;
    if (bw, bh, active) != (w, h, input.active()) || records.len() != layer_total {
        return Err(bad("the layer list"));
    }
    for (i, (rec, (name, visible, locked, opacity))) in records.iter().zip(&props).enumerate() {
        let same_props = rec.name == name.chars().take(48).collect::<String>()
            && rec.visible == *visible
            && rec.locked == *locked
            && rec.opacity.to_bits() == opacity.to_bits();
        // The layer images were compared with their pixels above; here the container must hand
        // back blobs of exactly the lengths that went in.
        let same_image = rec.colours.len() == lens[i].0 && rec.alpha.len() == lens[i].1;
        if !same_props || !same_image {
            return Err(bad(&format!("layer {} (“{}”)", i + 1, name)));
        }
    }
    if !save_is_current(ticket) {
        return Err(superseded());
    }
    inku_diag::log::timed("save stage: container verify decode > 1 s", stage, 1000.0);
    steps.end(W_CONTAINER);
    let stage = std::time::Instant::now();
    // Keep the blobs for the next save only if they are small enough to cache at all.
    let blob_bytes: usize = lens.iter().map(|(c, a)| c + a).sum();
    let keep = (blob_bytes <= BLOB_CACHE_MAX_BYTES).then_some(blobs);
    let result = commit_latest_save_with(ticket, &bytes, &mut steps);
    inku_diag::log::timed("save stage: write + read-back + rename > 1 s", stage, 1000.0);
    if result.is_ok() {
        let picture = (picture_len + blob_bytes <= BLOB_CACHE_MAX_BYTES).then(|| (flat_fp, bytes[..picture_len].to_vec()));
        remember_blobs(w, h, keep.unwrap_or_default(), picture);
    }
    result.map(|_| bytes.len() as u64)
}
