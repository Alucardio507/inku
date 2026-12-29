//! Opening a drawing: a file saved here gets its layers back, any other JPEG XL image opens
//! as one layer.

use super::*;

/// What an open brings: the drawing, and something to tell the user if it was not whole.
pub struct Loaded {
    pub data: StackData,
    pub warning: Option<String>,
}

/// Read and decode a JPEG XL file into layers (runs on a worker thread). A file saved by ink
/// brings its layers back; any other JPEG XL image becomes a single layer.
pub fn load_jxl(path: &Path) -> Result<Loaded, String> {
    load_jxl_with(path, &Progress::default())
}

/// `load_jxl`, with `progress` following the work: reading takes the first tenth, decoding the
/// layers most of the rest; the last 5% are left for the caller to put the layers in place.
pub fn load_jxl_with(path: &Path, progress: &Progress) -> Result<Loaded, String> {
    let started = std::time::Instant::now();
    inku_diag::log::busy(inku_diag::log::BUSY_OPEN, true);
    let result = load_jxl_inner(path, progress);
    inku_diag::log::busy(inku_diag::log::BUSY_OPEN, false);
    inku_diag::log::timed("open: read + decode > 2 s", started, 2000.0);
    result
}

/// Share of an open spent reading the file, and where decoding ends (the rest is the caller's:
/// building the canvas from the layers).
pub(super) const READ_SHARE: f64 = 0.1;

pub(super) const DECODE_END: f64 = 0.95;

pub(super) fn load_jxl_inner(path: &Path, progress: &Progress) -> Result<Loaded, String> {
    let bytes = read_file(path, progress)?;
    if inku_diag::log::enabled() {
        // Size class of the compressed file: tells a heavy open from a light one without a name.
        inku_diag::log::note(format!("open: file read, about {} MB compressed (rounded up to a power of two)", (bytes.len() >> 20).max(1).next_power_of_two()));
    }
    let mut warning = None;
    if let Some(payload) = find_box(&bytes, LAYERS_BOX) {
        match read_layers(payload, progress) {
            Ok(data) => return Ok(Loaded { data, warning: None }),
            // The picture itself is fine: better to open that than nothing.
            Err(e) => warning = Some(format!("The layers in this file could not be read ({e}). Opened the picture as one layer.")),
        }
    }

    progress.step(DECODE_END, "Decoding the picture");
    let decoded = decode_jxl(&bytes);
    drop(bytes); // the compressed file is not needed while the tiles are built
    let d = decoded?;
    let (w, h) = (d.w as i32, d.h as i32);
    let layer = LayerData {
        name: "Layer 1".into(),
        visible: true,
        locked: false,
        opacity: 1.0,
        pixels: data_from_pixels(w, h, d.channels, d.pixels.data()),
    };
    progress.reach(DECODE_END);
    Ok(Loaded { data: StackData { w, h, layers: vec![layer], active: 0 }, warning })
}

/// The whole file, unless it is too large to be a picture.
fn read_file(path: &Path, progress: &Progress) -> Result<Vec<u8>, String> {
    let file = fs::File::open(path).map_err(|e| format!("cannot open the file: {e}"))?;
    let len = file.metadata().map_err(|e| format!("cannot inspect the file: {e}"))?.len();
    if len > MAX_FILE_BYTES {
        return Err("the file is too large".into());
    }
    let capacity = usize::try_from(len).map_err(|_| "the file is too large for this platform".to_string())?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(capacity).map_err(|_| "not enough memory to read this file".to_string())?;
    progress.step(READ_SHARE, format!("Reading {} from disk", human_bytes(len)));
    let mut reader = file.take(MAX_FILE_BYTES + 1);
    let mut chunk = vec![0u8; IO_CHUNK];
    loop {
        let n = reader.read(&mut chunk).map_err(|e| format!("cannot read the file: {e}"))?;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..n]);
        progress.reach(READ_SHARE * bytes.len() as f64 / len.max(1) as f64);
        if bytes.len() as u64 > MAX_FILE_BYTES {
            break;
        }
    }
    drop(chunk);
    progress.reach(READ_SHARE);
    if bytes.len() as u64 > MAX_FILE_BYTES {
        return Err("the file is too large".into());
    }
    Ok(bytes)
}

/// A JPEG XL file as one flat picture, whatever layers it has (a drawing: as it looks over white paper).
pub struct Flat {
    pub w: u32,
    pub h: u32,
    /// Straight RGBA, rows packed.
    pub rgba: Vec<u8>,
}

/// The size of a JPEG XL file's picture, from the start of the file.
pub fn size(path: &Path) -> Result<(u32, u32), String> {
    read_size(fs::File::open(path).map_err(|e| format!("cannot open the file: {e}"))?)
}

/// Read and decode only the picture of a JPEG XL file (runs on a worker thread).
pub fn load_flat(path: &Path) -> Result<Flat, String> {
    let d = decode_jxl(&read_file(path, &Progress::default())?)?;
    let mut rgba = vec![0u8; d.w as usize * d.h as usize * 4];
    inku_core::compute::par_chunks(&mut rgba, PAR_PIXELS * 4, |chunk, dst| {
        for (k, o) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (c, a) = px_at(&d, chunk * PAR_PIXELS + k);
            *o = [c[0], c[1], c[2], a];
        }
    });
    Ok(Flat { w: d.w, h: d.h, rgba })
}

pub(super) fn read_layers(payload: &[u8], progress: &Progress) -> Result<StackData, String> {
    let (w, h, active, records) = parse_layers(payload)?;
    let (wi, hi) = (w as i32, h as i32);
    let mut layers = Vec::with_capacity(records.len());
    let n = records.len().max(1) as f64;
    for (i, rec) in records.iter().enumerate() {
        let share = |k: f64| READ_SHARE + (DECODE_END - READ_SHARE) * k / n;
        progress.reach(share(i as f64));
        progress.step(share(i as f64 + 1.0), format!("Decoding layer {} of {} · “{}”", i + 1, records.len(), rec.name));
        let fail = |e: String| format!("layer {}: {e}", i + 1);
        let pixels = if rec.colours.is_empty() {
            DocData::blank(wi, hi)
        } else {
            let (c, a) = decode_pair(rec.colours, rec.alpha);
            let c = c.map_err(fail)?;
            let a = a.transpose().map_err(fail)?;
            if (c.w, c.h) != (w, h) {
                return Err(fail("it has a different size from the drawing".into()));
            }
            if let Some(a) = a {
                if (a.w, a.h) != (w, h) {
                    return Err(fail("its transparency has a different size from the drawing".into()));
                }
                let n = w as usize * h as usize;
                // Merge colours + alpha over all cores (a serial per-pixel loop was a large part
                // of the open time on a 16-megapixel two-layer file).
                let mut rgba = vec![0u8; n * 4];
                inku_core::compute::par_chunks(&mut rgba, PAR_PIXELS * 4, |chunk, dst| {
                    let first = chunk * PAR_PIXELS;
                    for (k, o) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        o[..3].copy_from_slice(&px_at(&c, first + k).0);
                        o[3] = px_at(&a, first + k).0[0];
                    }
                });
                data_from_pixels(wi, hi, 4, &rgba)
            } else {
                data_from_pixels(wi, hi, c.channels, c.pixels.data()) // opaque: the colours are the layer
            }
        };
        layers.push(LayerData { name: rec.name.clone(), visible: rec.visible, locked: rec.locked, opacity: rec.opacity, pixels });
        progress.reach(share(i as f64 + 1.0));
    }
    // The next save can reuse these blobs for every layer that is still unchanged (each is
    // verified against the layer's pixels before it is used).
    let blob_bytes: usize = records.iter().map(|r| r.colours.len() + r.alpha.len()).sum();
    remember_blobs(w, h, if blob_bytes <= BLOB_CACHE_MAX_BYTES {
        records.iter().map(|r| (None, std::sync::Arc::new(Blobs { colours: r.colours.to_vec(), alpha: r.alpha.to_vec() }))).collect()
    } else {
        Vec::new()
    }, None);
    Ok(StackData { w: wi, h: hi, layers, active })
}
