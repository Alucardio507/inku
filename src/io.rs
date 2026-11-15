//! JPEG XL (lossless) save / open, with layers, built to never leave a bad file behind.
//!
//! The file
//!   A standard JPEG XL container. Its picture (the `jxlc` box) is the drawing as it looks over
//!   white paper, so every JPEG XL viewer shows it. Next to it sits one extra box, `inkl`
//!   (readers that do not know a box skip it), holding the layers: for each layer its name,
//!   visibility, lock and opacity, its colours as a lossless JPEG XL image and, if it has any
//!   transparency, its alpha as a second lossless JPEG XL image (grey). Nothing but plain
//!   3-channel images ever goes through the encoder. Opening a file with that box brings the
//!   layers back; any other JPEG XL image opens as a single layer.
//!
//! Save pipeline (all in memory until the very last step):
//!   1. encode the picture and every layer losslessly with libjxl
//!   2. decode all of it again, from the finished bytes, and compare every pixel and property
//!   3. write to a temporary file next to the target, fsync it
//!   4. read the temporary file back and compare it byte for byte
//!   5. atomically rename it over the target (the old file stays intact until this instant)
//! Any failure removes the temporary file and reports an error; the target is untouched.

use crate::doc::{data_from_pixels, DocData, LayerData, Snapshot, StackData};
use jpegxl_rs::{encode::EncoderSpeed, ThreadsRunner};
use std::{
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

pub const MAX_DIM: u32 = 16384;
const MAX_FILE_BYTES: u64 = 1 << 30;

/// Encoder effort by image size. libjxl's default (effort 7) is excellent for a photo but takes
/// minutes on a 268-megapixel canvas, and a lossless drawing is mostly flat colour that
/// compresses well even at a lower effort. Small and medium drawings keep the default.
fn speed_for(pixels: u64) -> EncoderSpeed {
    match pixels {
        0..=16_000_000 => EncoderSpeed::Squirrel,   // effort 7 (libjxl's default)
        16_000_001..=64_000_000 => EncoderSpeed::Wombat, // effort 6
        _ => EncoderSpeed::Hare,                    // effort 5
    }
}

/// Encode losslessly: `rgb` is tightly packed RGB8, w*h*3 bytes.
fn encode_jxl(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    if rgb.len() != w as usize * h as usize * 3 {
        return Err("internal error: pixel buffer has the wrong size".into());
    }
    // libjxl's own thread pool: one worker per core (without a runner it encodes on one thread).
    let runner = ThreadsRunner::default();
    let mut enc = jpegxl_rs::encoder_builder()
        .parallel_runner(&runner)
        .lossless(true)
        .uses_original_profile(true)
        .speed(speed_for(w as u64 * h as u64))
        .build()
        .map_err(|e| format!("could not start the JPEG XL encoder: {e}"))?;
    let out = enc
        .encode::<u8, u8>(rgb, w, h)
        .map_err(|e| format!("JPEG XL encoding failed: {e}"))?;
    Ok(out.data)
}

/// Pixels as the decoder produced them: `channels` interleaved u8 values per pixel.
struct Decoded {
    w: u32,
    h: u32,
    channels: usize,
    px: Vec<u8>,
}

/// Decode, whatever channel layout the file has. The pixels are NOT expanded to RGBA: for the
/// usual RGB file that would be a serial pass over (and a 33% bigger copy of) the whole image.
fn decode_jxl(bytes: &[u8]) -> Result<Decoded, String> {
    let runner = ThreadsRunner::default();
    let dec = jpegxl_rs::decoder_builder()
        .parallel_runner(&runner)
        .build()
        .map_err(|e| format!("could not start the JPEG XL decoder: {e}"))?;
    let (meta, px) = dec
        .decode_with::<u8>(bytes)
        .map_err(|e| format!("not a readable JPEG XL image: {e}"))?;
    let (w, h) = (meta.width, meta.height);
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
        return Err(format!("image size {w}x{h} is not supported (maximum {MAX_DIM}x{MAX_DIM})"));
    }
    let n = w as usize * h as usize;
    if n == 0 || px.len() % n != 0 {
        return Err("decoded image has an unexpected layout".into());
    }
    let channels = px.len() / n;
    if !(1..=4).contains(&channels) {
        return Err(format!("unsupported channel count: {channels}"));
    }
    Ok(Decoded { w, h, channels, px })
}

/// Colour and alpha of pixel `i` of a decoded image.
fn px_at(d: &Decoded, i: usize) -> ([u8; 3], u8) {
    let p = &d.px[i * d.channels..(i + 1) * d.channels];
    match d.channels {
        1 => ([p[0]; 3], 255),
        2 => ([p[0]; 3], p[1]),
        3 => ([p[0], p[1], p[2]], 255),
        _ => ([p[0], p[1], p[2]], p[3]),
    }
}

/// Is the decoded image exactly `rgb` (opaque RGB8)?
fn same_picture(rgb: &[u8], d: &Decoded) -> bool {
    let n = rgb.len() / 3;
    if rgb.len() % 3 != 0 || d.px.len() != n * d.channels {
        return false;
    }
    if d.channels == 3 {
        return rgb == d.px.as_slice(); // one memcmp
    }
    (0..n).all(|i| {
        let (c, a) = px_at(d, i);
        a == 255 && c == [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]]
    })
}

/// Do the decoded colours and alpha (`None` = opaque) make exactly `src` (straight RGBA8)?
/// The colour under a fully transparent pixel does not count: nothing can see it.
fn same_layer(src: &[u8], colours: &Decoded, alpha: Option<&Decoded>) -> bool {
    let n = src.len() / 4;
    if src.len() % 4 != 0 || colours.px.len() != n * colours.channels {
        return false;
    }
    if alpha.is_some_and(|a| a.px.len() != n * a.channels) {
        return false;
    }
    (0..n).all(|i| {
        let s = &src[i * 4..i * 4 + 4];
        let (c, _) = px_at(colours, i);
        let a = alpha.map_or(255, |d| px_at(d, i).0[0]);
        s[3] == a && (a == 0 || [s[0], s[1], s[2]] == c)
    })
}

/// The drawing over white paper, as RGB8 (what other JPEG XL viewers will show).
fn over_white(rgba: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() / 4 * 3);
    for p in rgba.chunks_exact(4) {
        match p[3] {
            255 => out.extend_from_slice(&p[..3]),
            0 => out.extend_from_slice(&[255, 255, 255]),
            a => {
                let a = a as u32;
                for &c in &p[..3] {
                    out.push(((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8);
                }
            }
        }
    }
    out
}

/// A layer's pixels as plain RGB images: its colours (straight, zero where nothing shows) and,
/// unless it is fully opaque, its alpha as grey RGB.
fn split_layer(rgba: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    let mut rgb = Vec::with_capacity(rgba.len() / 4 * 3);
    let mut opaque = true;
    for p in rgba.chunks_exact(4) {
        if p[3] == 0 {
            rgb.extend_from_slice(&[0, 0, 0]);
        } else {
            rgb.extend_from_slice(&p[..3]);
        }
        opaque &= p[3] == 255;
    }
    if opaque {
        return (rgb, None);
    }
    let mut alpha = Vec::with_capacity(rgba.len() / 4 * 3);
    for p in rgba.chunks_exact(4) {
        alpha.extend_from_slice(&[p[3], p[3], p[3]]);
    }
    (rgb, Some(alpha))
}

// ---- the container ---------------------------------------------------------------------------

/// The 12 bytes every JPEG XL container starts with.
const SIGNATURE: [u8; 12] = [0, 0, 0, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a];
/// Our box: the layers.
const LAYERS_BOX: &[u8; 4] = b"inkl";
const LAYERS_MAGIC: &[u8; 4] = b"INKL";
const LAYERS_VERSION: u32 = 2;
/// Most layers a file may claim (a sanity limit against a damaged file).
const MAX_LAYERS: usize = 4096;

fn push_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    let total = 8 + payload.len() as u64;
    if total <= u32::MAX as u64 {
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(kind);
    } else {
        // Too big for the 32-bit size: size 1 says "the real size follows, in 64 bits".
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&(16 + payload.len() as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
}

/// The contents of the first box of type `kind`, if `bytes` is a container that has one.
fn find_box<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    if !bytes.starts_with(&SIGNATURE) {
        return None;
    }
    let mut pos = SIGNATURE.len();
    while pos + 8 <= bytes.len() {
        let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as u64;
        let ty = &bytes[pos + 4..pos + 8];
        let (header, total) = match size {
            0 => (8u64, (bytes.len() - pos) as u64), // runs to the end of the file
            1 => {
                if pos + 16 > bytes.len() {
                    return None;
                }
                (16u64, u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().ok()?))
            }
            n => (8u64, n),
        };
        if total < header || pos as u64 + total > bytes.len() as u64 {
            return None;
        }
        if ty == kind {
            return Some(&bytes[pos + header as usize..pos + total as usize]);
        }
        pos += total as usize;
    }
    None
}

/// The picture's codestream with our layers box after it, as one container.
fn assemble(picture: Vec<u8>, layers: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(picture.len() + layers.len() + 64);
    if picture.starts_with(&SIGNATURE) {
        out.extend_from_slice(&picture); // already a container: boxes may simply follow
    } else if picture.starts_with(&[0xFF, 0x0A]) {
        out.extend_from_slice(&SIGNATURE);
        push_box(&mut out, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_box(&mut out, b"jxlc", &picture);
    } else {
        return Err("the JPEG XL encoder produced something unexpected".into());
    }
    push_box(&mut out, LAYERS_BOX, layers);
    Ok(out)
}

// ---- the layers box --------------------------------------------------------------------------

/// One layer as the box holds it. Both images are empty for an empty layer; `alpha` alone is
/// empty for a layer that is fully opaque.
struct Record<'a> {
    name: String,
    visible: bool,
    locked: bool,
    opacity: f32,
    colours: &'a [u8],
    alpha: &'a [u8],
}

/// A layer's encoded images, as they go into the box.
struct Blobs {
    colours: Vec<u8>,
    alpha: Vec<u8>,
}

struct Reader<'a> {
    b: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.b.len() {
            return Err("the layer data is cut short".into());
        }
        let (head, rest) = self.b.split_at(n);
        self.b = rest;
        Ok(head)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().map_err(|_| "bad layer data")?))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "bad layer data")?))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "bad layer data")?))
    }
    /// A length (u64) and that many bytes.
    fn blob(&mut self) -> Result<&'a [u8], String> {
        let len = usize::try_from(self.u64()?).map_err(|_| "the layer data is too large")?;
        self.take(len)
    }
}

/// Layout (little endian): "INKL", version, width, height, layer count, selected layer, then per
/// layer: flags (1 = visible, 2 = locked), opacity (f32), name length (u16) and name (UTF-8),
/// then the colour image and the alpha image, each a length (u64) and a JPEG XL file.
fn write_layers(snap: &Snapshot, blobs: &[Blobs]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(LAYERS_MAGIC);
    for v in [LAYERS_VERSION, snap.w, snap.h, snap.layers.len() as u32, snap.active as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (l, b) in snap.layers.iter().zip(blobs) {
        out.push(l.visible as u8 | (l.locked as u8) << 1);
        out.extend_from_slice(&l.opacity.to_le_bytes());
        let name: String = l.name.chars().take(48).collect(); // (48 characters is the most the app allows)
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        for blob in [&b.colours, &b.alpha] {
            out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
            out.extend_from_slice(blob);
        }
    }
    out
}

/// (width, height, selected layer, layers)
type Parsed<'a> = (u32, u32, usize, Vec<Record<'a>>);

fn parse_layers(payload: &[u8]) -> Result<Parsed<'_>, String> {
    let mut r = Reader { b: payload };
    if r.take(4)? != LAYERS_MAGIC {
        return Err("not a layer list".into());
    }
    let version = r.u32()?;
    if version != LAYERS_VERSION {
        return Err(format!("the layers were saved in an unknown format ({version})"));
    }
    let (w, h, count, active) = (r.u32()?, r.u32()?, r.u32()? as usize, r.u32()? as usize);
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
        return Err(format!("image size {w}x{h} is not supported (maximum {MAX_DIM}x{MAX_DIM})"));
    }
    if count > MAX_LAYERS {
        return Err(format!("too many layers ({count})"));
    }
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let flags = r.u8()?;
        let opacity = f32::from_le_bytes(r.u32()?.to_le_bytes());
        let name_len = r.u16()? as usize;
        let name = String::from_utf8_lossy(r.take(name_len)?).into_owned();
        let colours = r.blob()?;
        let alpha = r.blob()?;
        layers.push(Record { name, visible: flags & 1 != 0, locked: flags & 2 != 0, opacity, colours, alpha });
    }
    Ok((w, h, active, layers))
}

fn temp_path(target: &Path) -> PathBuf {
    let name = target.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    target.with_file_name(format!(".{name}.ink-tmp"))
}

fn write_verified(target: &Path, bytes: &[u8]) -> Result<(), String> {
    let tmp = temp_path(target);
    let result = (|| -> Result<(), String> {
        let mut f = fs::File::create(&tmp).map_err(|e| format!("cannot create a file in that folder: {e}"))?;
        f.write_all(bytes).map_err(|e| format!("write failed: {e}"))?;
        f.sync_all().map_err(|e| format!("could not flush the file to disk: {e}"))?;
        drop(f);
        // Read it back in 4 MiB pieces and compare as we go (reading it whole would need a second
        // copy of a file that can be hundreds of MB).
        let mismatch = || "the file on disk does not match what was written (disk or filesystem problem)".to_string();
        let mut back = fs::File::open(&tmp).map_err(|e| format!("could not read the file back: {e}"))?;
        let mut chunk = vec![0u8; 4 << 20];
        let mut off = 0usize;
        loop {
            let n = back.read(&mut chunk).map_err(|e| format!("could not read the file back: {e}"))?;
            if n == 0 {
                break;
            }
            if off + n > bytes.len() || chunk[..n] != bytes[off..off + n] {
                return Err(mismatch());
            }
            off += n;
        }
        if off != bytes.len() {
            return Err(mismatch());
        }
        fs::rename(&tmp, target).map_err(|e| format!("could not move the file into place: {e}"))?;
        // Make the rename itself durable (best effort).
        if let Some(dir) = target.parent() {
            if let Ok(d) = fs::File::open(dir) {
                let _ = d.sync_all();
            }
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Encode the drawing and its layers as lossless JPEG XL, verify the result, and write it to
/// `path` atomically.
pub fn save_jxl(path: &Path, snap: &Snapshot) -> Result<(), String> {
    let (w, h) = (snap.w, snap.h);
    let flat = over_white(&snap.composite);
    let picture = encode_jxl(&flat, w, h)?;
    let mut blobs = Vec::with_capacity(snap.layers.len());
    for l in &snap.layers {
        blobs.push(match &l.rgba {
            None => Blobs { colours: Vec::new(), alpha: Vec::new() }, // an empty layer costs nothing
            Some(px) => {
                let (colours, alpha) = split_layer(px);
                Blobs {
                    colours: encode_jxl(&colours, w, h)?,
                    alpha: match alpha {
                        Some(a) => encode_jxl(&a, w, h)?,
                        None => Vec::new(),
                    },
                }
            }
        });
    }
    let bytes = assemble(picture, &write_layers(snap, &blobs))?;
    drop(blobs);

    // Read it all back from the finished bytes, as an opener would, and compare.
    let bad = |what: &str| format!("verification failed: {what} does not match the drawing, nothing was written");
    let back = decode_jxl(&bytes)?;
    if (back.w, back.h) != (w, h) || !same_picture(&flat, &back) {
        return Err(bad("the encoded picture"));
    }
    drop(back);
    let payload = find_box(&bytes, LAYERS_BOX).ok_or_else(|| bad("the layer box"))?;
    let (bw, bh, active, records) = parse_layers(payload)?;
    if (bw, bh, active) != (w, h, snap.active) || records.len() != snap.layers.len() {
        return Err(bad("the layer list"));
    }
    for (i, (rec, l)) in records.iter().zip(&snap.layers).enumerate() {
        let same_props = rec.name == l.name.chars().take(48).collect::<String>()
            && rec.visible == l.visible
            && rec.locked == l.locked
            && rec.opacity.to_bits() == l.opacity.to_bits();
        let same_image = match (&l.rgba, rec.colours.is_empty()) {
            (None, true) => rec.alpha.is_empty(),
            (Some(px), false) => {
                let c = decode_jxl(rec.colours)?;
                let a = if rec.alpha.is_empty() { None } else { Some(decode_jxl(rec.alpha)?) };
                (c.w, c.h) == (w, h)
                    && a.as_ref().map_or(true, |a| (a.w, a.h) == (w, h))
                    && same_layer(px, &c, a.as_ref())
            }
            _ => false,
        };
        if !same_props || !same_image {
            return Err(bad(&format!("layer {} (“{}”)", i + 1, l.name)));
        }
    }
    write_verified(path, &bytes)
}

/// What an open brings: the drawing, and something to tell the user if it was not whole.
pub struct Loaded {
    pub data: StackData,
    pub warning: Option<String>,
}

/// Read and decode a JPEG XL file into layers (runs on a worker thread). A file saved by ink
/// brings its layers back; any other JPEG XL image becomes a single layer.
pub fn load_jxl(path: &Path) -> Result<Loaded, String> {
    let len = fs::metadata(path).map_err(|e| format!("cannot open the file: {e}"))?.len();
    if len > MAX_FILE_BYTES {
        return Err("the file is too large".into());
    }
    let bytes = fs::read(path).map_err(|e| format!("cannot read the file: {e}"))?;

    let mut warning = None;
    if let Some(payload) = find_box(&bytes, LAYERS_BOX) {
        match read_layers(payload) {
            Ok(data) => return Ok(Loaded { data, warning: None }),
            // The picture itself is fine: better to open that than nothing.
            Err(e) => warning = Some(format!("The layers in this file could not be read ({e}). Opened the picture as one layer.")),
        }
    }

    let decoded = decode_jxl(&bytes);
    drop(bytes); // the compressed file is not needed while the tiles are built
    let d = decoded?;
    let (w, h) = (d.w as i32, d.h as i32);
    let layer = LayerData {
        name: "Layer 1".into(),
        visible: true,
        locked: false,
        opacity: 1.0,
        pixels: data_from_pixels(w, h, d.channels, &d.px),
    };
    Ok(Loaded { data: StackData { w, h, layers: vec![layer], active: 0 }, warning })
}

fn read_layers(payload: &[u8]) -> Result<StackData, String> {
    let (w, h, active, records) = parse_layers(payload)?;
    let (wi, hi) = (w as i32, h as i32);
    let mut layers = Vec::with_capacity(records.len());
    for (i, rec) in records.iter().enumerate() {
        let fail = |e: String| format!("layer {}: {e}", i + 1);
        let pixels = if rec.colours.is_empty() {
            DocData::blank(wi, hi)
        } else {
            let c = decode_jxl(rec.colours).map_err(fail)?;
            if (c.w, c.h) != (w, h) {
                return Err(fail("it has a different size from the drawing".into()));
            }
            if rec.alpha.is_empty() {
                data_from_pixels(wi, hi, c.channels, &c.px) // opaque: the colours are the layer
            } else {
                let a = decode_jxl(rec.alpha).map_err(fail)?;
                if (a.w, a.h) != (w, h) {
                    return Err(fail("its transparency has a different size from the drawing".into()));
                }
                let n = w as usize * h as usize;
                let mut rgba = Vec::with_capacity(n * 4);
                for k in 0..n {
                    rgba.extend_from_slice(&px_at(&c, k).0);
                    rgba.push(px_at(&a, k).0[0]);
                }
                data_from_pixels(wi, hi, 4, &rgba)
            }
        };
        layers.push(LayerData { name: rec.name.clone(), visible: rec.visible, locked: rec.locked, opacity: rec.opacity, pixels });
    }
    Ok(StackData { w: wi, h: hi, layers, active })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::{LayerExport, LayerStack};

    fn noise(w: usize, h: usize, mut seed: u32) -> Vec<u8> {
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

    fn stack_of(w: i32, h: i32, layers: Vec<(&str, bool, Option<Vec<u8>>)>, active: usize) -> LayerStack {
        LayerStack::from_data(StackData {
            w,
            h,
            layers: layers
                .into_iter()
                .map(|(name, visible, px)| LayerData {
                    name: name.into(),
                    visible,
                    locked: false,
                    opacity: 1.0,
                    pixels: match px {
                        Some(px) => data_from_pixels(w, h, 4, &px),
                        None => DocData::blank(w, h),
                    },
                })
                .collect(),
            active,
        })
    }

    #[test]
    fn boxes_are_found_and_foreign_ones_are_skipped() {
        let mut file = SIGNATURE.to_vec();
        push_box(&mut file, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_box(&mut file, b"xml ", b"somebody else's box");
        push_box(&mut file, LAYERS_BOX, b"ours");
        assert_eq!(find_box(&file, LAYERS_BOX), Some(&b"ours"[..]));
        assert_eq!(find_box(&file, b"xml "), Some(&b"somebody else's box"[..]));
        assert_eq!(find_box(&file, b"nope"), None);
        assert_eq!(find_box(b"\xFF\x0Anot a container", LAYERS_BOX), None);
        file.truncate(file.len() - 2); // a cut-off file must not be read past its end
        assert_eq!(find_box(&file, LAYERS_BOX), None);
    }

    #[test]
    fn the_layer_list_round_trips() {
        let snap = Snapshot {
            w: 5,
            h: 4,
            composite: vec![0; 5 * 4 * 4],
            layers: vec![
                LayerExport { name: "Sky ☁".into(), visible: true, locked: false, opacity: 1.0, rgba: None },
                LayerExport { name: "Ink".into(), visible: false, locked: true, opacity: 0.25, rgba: None },
            ],
            active: 1,
        };
        let payload = write_layers(
            &snap,
            &[Blobs { colours: Vec::new(), alpha: Vec::new() }, Blobs { colours: vec![1, 2, 3], alpha: vec![4, 5] }],
        );
        let (w, h, active, recs) = parse_layers(&payload).unwrap();
        assert_eq!((w, h, active, recs.len()), (5, 4, 1, 2));
        assert_eq!((recs[0].name.as_str(), recs[0].visible, recs[0].locked, recs[0].colours.len()), ("Sky ☁", true, false, 0));
        assert_eq!((recs[1].name.as_str(), recs[1].visible, recs[1].locked, recs[1].opacity), ("Ink", false, true, 0.25));
        assert_eq!((recs[1].colours, recs[1].alpha), (&[1u8, 2, 3][..], &[4u8, 5][..]));
        assert!(parse_layers(&payload[..payload.len() - 1]).is_err(), "a cut-off list is an error, not a panic");
        assert!(parse_layers(b"garbage").is_err());
    }

    #[test]
    fn a_layered_drawing_survives_save_and_open() {
        let (w, h) = (300, 270);
        let stack = stack_of(
            w,
            h,
            vec![
                ("Paper", true, Some(noise(w as usize, h as usize, 1))),
                ("Empty", true, None),
                ("Sketch", false, Some(noise(w as usize, h as usize, 2))),
            ],
            2,
        );
        let snap = stack.snapshot();
        let path = std::env::temp_dir().join(format!("ink-test-{}.jxl", std::process::id()));
        save_jxl(&path, &snap).expect("save");

        let loaded = load_jxl(&path).expect("open");
        let _ = fs::remove_file(&path);
        assert!(loaded.warning.is_none());
        let back = LayerStack::from_data(loaded.data);
        let again = back.snapshot();
        assert_eq!(again.layers.len(), 3);
        assert_eq!(again.active, 2);
        for (a, b) in snap.layers.iter().zip(&again.layers) {
            assert_eq!((&a.name, a.visible, a.locked, a.opacity), (&b.name, b.visible, b.locked, b.opacity));
            assert_eq!(a.rgba, b.rgba);
        }
        assert_eq!(snap.composite, again.composite);
    }

    #[test]
    fn a_plain_jpeg_xl_image_opens_as_one_layer() {
        let (w, h) = (64u32, 48u32);
        let flat = over_white(&noise(w as usize, h as usize, 3));
        let bytes = encode_jxl(&flat, w, h).unwrap();
        let path = std::env::temp_dir().join(format!("ink-test-plain-{}.jxl", std::process::id()));
        fs::write(&path, bytes).unwrap();
        let loaded = load_jxl(&path).expect("open");
        let _ = fs::remove_file(&path);
        assert!(loaded.warning.is_none());
        let snap = LayerStack::from_data(loaded.data).snapshot();
        assert_eq!(snap.layers.len(), 1);
        let expected: Vec<u8> = flat.chunks_exact(3).flat_map(|c| [c[0], c[1], c[2], 255]).collect();
        assert_eq!(snap.composite, expected);
    }
}
