//! JPEG XL (lossless) save / open, with layers, built to never leave a bad file behind.
//! Drawing-file I/O is invoked only by explicit user Open and Save commands.
//!
//! The file
//!   A standard JPEG XL container. Its picture (the `jxlc` box) is the drawing as it looks over
//!   white paper, so every JPEG XL viewer shows it. Next to it sits one extra box, `inkl`
//!   (readers that do not know a box skip it), holding the layers: for each layer its name,
//!   visibility, lock and opacity, its colours as a lossless JPEG XL image and, if it has any
//!   transparency, its alpha as a second lossless JPEG XL image (1-channel grey; files from
//!   before that stored it as 3-channel grey RGB, and both open). Only plain RGB or grey images
//!   ever go through the encoder, never an alpha channel. Opening a file with that box brings the
//!   layers back; any other JPEG XL image opens as a single layer.
//!
//! Save pipeline (all in memory until the very last step):
//!   1. encode the picture and every layer losslessly with libjxl, or reuse the blobs of the
//!      last save / open for what has not changed (found by a fingerprint of the pixels)
//!   2. decode every image again (fresh or reused alike) and compare every pixel, then parse
//!      the finished container as an opener would and compare every property
//!   3. write to a temporary file next to the target, fsync it
//!   4. read the temporary file back and compare it byte for byte
//!   5. atomically rename it over the target (the old file stays intact until this instant)
//!
//! Any failure removes the temporary file and reports an error; the target is untouched.

use crate::doc::{data_from_pixels, DocData, LayerData, Snapshot, SnapshotSource, StackData};
use crate::pixel_buffer::{AlphaMode, ColorSpace, PixelBuffer, PixelLayout};
use jpegxl_rs::{encode::EncoderSpeed, ThreadsRunner};
use std::{
    borrow::Cow,
    fs,
    fs::OpenOptions,
    io::{Read, Write},
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Mutex, OnceLock,
    },
};

pub const MAX_DIM: u32 = 16384;
const MAX_FILE_BYTES: u64 = 1 << 30;
static TEMP_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);
static SAVE_REQUEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);
static SAVE_TARGETS: OnceLock<Mutex<HashMap<PathBuf, u64>>> = OnceLock::new();

/// How far a save or an open has got, written by the worker and read by the UI (which polls it
/// on its frame clock). `done` is the share of the work finished; `next` is where the step now
/// running will end (libjxl cannot report inside one encode, so the UI may ease towards it);
/// `stage` says in words what is happening. A fresh `Progress` reads 0, 0, "".
#[derive(Default)]
pub struct Progress {
    done: AtomicU32,
    next: AtomicU32,
    stage: Mutex<String>,
}

const PROGRESS_ONE: f64 = 1_000_000.0;

impl Progress {
    /// (done, end of the running step, what is happening), fractions in 0..=1.
    pub fn read(&self) -> (f64, f64, String) {
        let done = self.done.load(Ordering::Acquire) as f64 / PROGRESS_ONE;
        let next = self.next.load(Ordering::Acquire) as f64 / PROGRESS_ONE;
        let stage = self.stage.lock().map(|s| s.clone()).unwrap_or_default();
        (done, next.max(done), stage)
    }

    /// A step begins: it runs from what is done so far up to `until`.
    pub fn step(&self, until: f64, stage: impl Into<String>) {
        if let Ok(mut s) = self.stage.lock() {
            *s = stage.into();
        }
        self.next.store((until.clamp(0.0, 1.0) * PROGRESS_ONE) as u32, Ordering::Release);
    }

    /// Never goes backwards.
    pub fn reach(&self, done: f64) {
        self.done.fetch_max((done.clamp(0.0, 1.0) * PROGRESS_ONE) as u32, Ordering::AcqRel);
    }
}

/// Splits a job into weighted units so `Progress` advances in proportion to the work.
struct Steps<'a> {
    progress: &'a Progress,
    total: f64,
    done: f64,
}

impl<'a> Steps<'a> {
    fn new(progress: &'a Progress, total: f64) -> Self {
        Self { progress, total: total.max(1e-9), done: 0.0 }
    }

    /// Announce a step of `units` that is about to run.
    fn begin(&self, units: f64, stage: impl Into<String>) {
        self.progress.step((self.done + units) / self.total, stage);
    }

    /// Part of the running step is finished (`part` of `units`, 0..=1).
    fn partial(&self, units: f64, part: f64) {
        self.progress.reach((self.done + units * part.clamp(0.0, 1.0)) / self.total);
    }

    fn end(&mut self, units: f64) {
        self.done += units;
        self.progress.reach(self.done / self.total);
    }
}

/// "812 KB", "12.4 MB", "1.2 GB".
pub fn human_bytes(n: u64) -> String {
    let n = n as f64;
    if n < 1e6 {
        format!("{:.0} KB", (n / 1e3).max(1.0))
    } else if n < 1e9 {
        format!("{:.1} MB", n / 1e6)
    } else {
        format!("{:.2} GB", n / 1e9)
    }
}

fn save_targets() -> &'static Mutex<HashMap<PathBuf, u64>> {
    SAVE_TARGETS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A save request is registered on the caller's thread, before work is queued. This preserves
/// user request order even when worker scheduling starts jobs in a different order.
pub struct SaveTicket {
    path: PathBuf,
    generation: u64,
}

impl Drop for SaveTicket {
    fn drop(&mut self) {
        let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
        if active.get(&self.path) == Some(&self.generation) {
            active.remove(&self.path);
        }
    }
}

pub fn begin_save(path: &Path) -> SaveTicket {
    let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
    let generation = SAVE_REQUEST_SEQUENCE.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    active.insert(path.to_path_buf(), generation);
    SaveTicket { path: path.to_path_buf(), generation }
}

fn save_is_current(ticket: &SaveTicket) -> bool {
    save_targets().lock().unwrap_or_else(|e| e.into_inner())
        .get(&ticket.path) == Some(&ticket.generation)
}

fn abandon_save(ticket: &SaveTicket) {
    let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
    if active.get(&ticket.path) == Some(&ticket.generation) {
        active.remove(&ticket.path);
    }
}

/// Encode, write and verify the temporary file without holding the registry lock. Only the final
/// atomic rename is serialized with new registrations, so a save cannot block the GTK thread
/// while a large file is being copied back for verification.
#[cfg(test)]
fn commit_latest_save(ticket: &SaveTicket, bytes: &[u8]) -> Result<(), String> {
    commit_latest_save_with(ticket, bytes, &mut Steps::new(&Progress::default(), 2.0))
}

/// Write, read back and move into place; `steps` gets two units (writing, reading back).
fn commit_latest_save_with(ticket: &SaveTicket, bytes: &[u8], steps: &mut Steps) -> Result<(), String> {
    if !save_is_current(ticket) {
        return Err("a newer save for this file superseded this one; the older result was discarded".into());
    }
    let tmp = write_verified_temp(&ticket.path, bytes, steps)?;
    steps.begin(0.0, "Moving the new file into place");
    let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
    if active.get(&ticket.path) != Some(&ticket.generation) {
        let _ = fs::remove_file(&tmp);
        return Err("a newer save for this file superseded this one; the older result was discarded".into());
    }
    let result = replace_with_temp(&ticket.path, &tmp);
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    active.remove(&ticket.path);
    drop(active);
    if result.is_ok() {
        sync_parent_directory(&ticket.path);
    }
    result
}

/// Checked byte count for a tightly packed image buffer.
fn expected_len(w: u32, h: u32, channels: usize) -> Option<usize> {
    usize::try_from(w).ok()?.checked_mul(usize::try_from(h).ok()?)?.checked_mul(channels)
}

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

/// Encode losslessly: `px` is tightly packed RGB8 (w*h*3 bytes) or, with `grey`, one grey byte
/// per pixel (w*h bytes; a third of the work for the encoder, the decoder and the verify).
fn encode_jxl(px: &[u8], w: u32, h: u32, grey: bool) -> Result<Vec<u8>, String> {
    use jpegxl_rs::encode::{ColorEncoding, EncoderFrame};
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
        return Err(format!("image size {w}x{h} is not supported (maximum {MAX_DIM}x{MAX_DIM})"));
    }
    let channels: u32 = if grey { 1 } else { 3 };
    if expected_len(w, h, channels as usize) != Some(px.len()) {
        return Err("internal error: pixel buffer has the wrong size".into());
    }
    // libjxl's own thread pool: one worker per core (without a runner it encodes on one thread).
    let runner = ThreadsRunner::default();
    let mut enc = jpegxl_rs::encoder_builder()
        .parallel_runner(&runner)
        .lossless(true)
        .uses_original_profile(true)
        .speed(speed_for(w as u64 * h as u64))
        .color_encoding(if grey { ColorEncoding::SrgbLuma } else { ColorEncoding::Srgb })
        .build()
        .map_err(|e| format!("could not start the JPEG XL encoder: {e}"))?;
    enc.encode_frame(&EncoderFrame::new(px).num_channels(channels), w, h)
        .map_err(|e| format!("JPEG XL encoding failed: {e}"))
}

/// Decode a layer's colours and (if it has one) its alpha side by side: the alpha decode is small
/// and libjxl does not keep every core busy on one image, so this costs no extra time or memory.
fn decode_pair(colours: &[u8], alpha: &[u8]) -> (Result<Decoded, String>, Option<Result<Decoded, String>>) {
    if alpha.is_empty() {
        return (decode_jxl(colours), None);
    }
    std::thread::scope(|s| {
        let a = s.spawn(|| decode_jxl(alpha));
        let c = decode_jxl(colours);
        let a = a.join().unwrap_or_else(|_| Err("the JPEG XL decoder failed".into()));
        (c, Some(a))
    })
}

/// Pixels as the decoder produced them: `channels` interleaved u8 values per pixel.
struct Decoded {
    w: u32,
    h: u32,
    channels: usize,
    pixels: PixelBuffer,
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
    let layout = match channels {
        1 => PixelLayout::Gray8,
        2 => PixelLayout::GrayAlpha8,
        3 => PixelLayout::Rgb8,
        4 => PixelLayout::Rgba8,
        _ => unreachable!("channel count was validated above"),
    };
    let alpha = if channels == 2 || channels == 4 { AlphaMode::Straight } else { AlphaMode::Opaque };
    let stride = (w as usize).checked_mul(channels).ok_or("decoded pixel row size overflows address space")?;
    let pixels = PixelBuffer::from_u8(w, h, stride, layout, alpha, ColorSpace::Unspecified, px)
        .map_err(|e| format!("decoder returned an invalid pixel buffer: {e}"))?;
    Ok(Decoded { w, h, channels, pixels })
}

/// Colour and alpha of pixel `i` of a decoded image.
fn px_at(d: &Decoded, i: usize) -> ([u8; 3], u8) {
    let p = &d.pixels.data()[i * d.channels..(i + 1) * d.channels];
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
    if !rgb.len().is_multiple_of(3) || d.pixels.data().len() != n * d.channels {
        return false;
    }
    if d.channels == 3 {
        return rgb == d.pixels.data(); // one memcmp
    }
    all_pixels(n, |i| {
        let (c, a) = px_at(d, i);
        a == 255 && c == [rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]]
    })
}

/// Pixels per parallel work item in the save / verify loops below.
const PAR_PIXELS: usize = 1 << 16;

/// `check(i)` for every `i < n`, spread over all cores (a serial loop over a 268-megapixel
/// canvas costs seconds). True if every one holds.
fn all_pixels(n: usize, check: impl Fn(usize) -> bool + Sync) -> bool {
    let ranges: Vec<(usize, usize)> = (0..n.div_ceil(PAR_PIXELS))
        .map(|c| (c * PAR_PIXELS, ((c + 1) * PAR_PIXELS).min(n)))
        .collect();
    crate::compute::par_map(&ranges, |&(a, b)| (a..b).all(&check)).into_iter().all(|ok| ok)
}

/// Do the decoded colours and alpha (`None` = opaque) make exactly `src` (straight RGBA8)?
/// The colour under a fully transparent pixel does not count: nothing can see it.
fn same_layer(src: &[u8], colours: &Decoded, alpha: Option<&Decoded>) -> bool {
    let n = src.len() / 4;
    if !src.len().is_multiple_of(4) || colours.pixels.data().len() != n * colours.channels {
        return false;
    }
    if alpha.is_some_and(|a| a.pixels.data().len() != n * a.channels) {
        return false;
    }
    all_pixels(n, |i| {
        let s = &src[i * 4..i * 4 + 4];
        let (c, _) = px_at(colours, i);
        let a = alpha.map_or(255, |d| px_at(d, i).0[0]);
        s[3] == a && (a == 0 || [s[0], s[1], s[2]] == c)
    })
}

/// The drawing over white paper, as RGB8 (what other JPEG XL viewers will show).
fn over_white(rgba: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; rgba.len() / 4 * 3];
    crate::compute::par_chunks(&mut out, PAR_PIXELS * 3, |chunk, dst| {
        let first = chunk * PAR_PIXELS;
        for (k, o) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let p = &rgba[(first + k) * 4..(first + k) * 4 + 4];
            match p[3] {
                255 => o.copy_from_slice(&p[..3]),
                0 => o.copy_from_slice(&[255, 255, 255]),
                a => {
                    let a = a as u32;
                    for (slot, &c) in o.iter_mut().zip(&p[..3]) {
                        *slot = ((c as u32 * a + 255 * (255 - a) + 127) / 255) as u8;
                    }
                }
            }
        }
    });
    out
}

/// A layer's pixels as plain RGB images: its colours (straight, zero where nothing shows) and,
/// unless it is fully opaque, its alpha as grey (one byte per pixel).
fn split_layer(rgba: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut rgb = vec![0u8; rgba.len() / 4 * 3];
    let all_opaque = AtomicBool::new(true);
    crate::compute::par_chunks(&mut rgb, PAR_PIXELS * 3, |chunk, dst| {
        let first = chunk * PAR_PIXELS;
        let mut opaque = true;
        for (k, o) in dst.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let p = &rgba[(first + k) * 4..(first + k) * 4 + 4];
            if p[3] != 0 {
                o.copy_from_slice(&p[..3]); // (already zero where nothing shows)
            }
            opaque &= p[3] == 255;
        }
        if !opaque {
            all_opaque.store(false, Ordering::Relaxed);
        }
    });
    if all_opaque.load(Ordering::Relaxed) {
        return (rgb, None);
    }
    let mut alpha = vec![0u8; rgba.len() / 4];
    crate::compute::par_chunks(&mut alpha, PAR_PIXELS, |chunk, dst| {
        let first = chunk * PAR_PIXELS;
        for (k, o) in dst.iter_mut().enumerate() {
            *o = rgba[(first + k) * 4 + 3];
        }
    });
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
    while bytes.len().saturating_sub(pos) >= 8 {
        let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as u64;
        let ty = &bytes[pos + 4..pos + 8];
        let (header, total) = match size {
            0 => (8u64, (bytes.len() - pos) as u64), // runs to the end of the file
            1 => {
                if bytes.len().saturating_sub(pos) < 16 {
                    return None;
                }
                (16u64, u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().ok()?))
            }
            n => (8u64, n),
        };
        // A corrupt 64-bit box length must never wrap the end offset and reach a slice panic.
        let end = (pos as u64).checked_add(total)?;
        if total < header || end > bytes.len() as u64 {
            return None;
        }
        let start = pos.checked_add(usize::try_from(header).ok()?)?;
        let end = usize::try_from(end).ok()?;
        if ty == kind {
            return Some(&bytes[start..end]);
        }
        pos = end;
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

// ---- reusing unchanged layers -------------------------------------------------------------------

/// The encoded layers of the last successful save or open. A save looks here before compressing
/// a layer: a candidate is only ever used after it has been decoded and compared pixel by pixel
/// with the layer, exactly like a freshly encoded one. So a stale or wrong entry can cost a
/// wasted decode, never a wrong file. Saving after changing one layer of many then compresses
/// only that layer.
struct BlobCache {
    w: u32,
    h: u32,
    /// Per layer index: the fingerprint of the straight RGBA it was saved from (`None` when it
    /// came from opening a file: then it is tried for the layer at the same index), and its blobs.
    layers: Vec<(Option<u64>, std::sync::Arc<Blobs>)>,
    /// The fingerprint of the flattened picture (RGB over white) and its container (signature,
    /// boxes and codestream, without the layers box), from the last save.
    picture: Option<(u64, Vec<u8>)>,
}

static BLOB_CACHE: Mutex<Option<BlobCache>> = Mutex::new(None);
/// Most compressed bytes kept for reuse; a bigger drawing is simply not cached.
const BLOB_CACHE_MAX_BYTES: usize = 256 << 20;

fn blob_cache() -> std::sync::MutexGuard<'static, Option<BlobCache>> {
    BLOB_CACHE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Remember the blobs of a finished save or open (or forget everything if they are too big).
fn remember_blobs(w: u32, h: u32, layers: Vec<(Option<u64>, std::sync::Arc<Blobs>)>, picture: Option<(u64, Vec<u8>)>) {
    let bytes: usize = layers.iter().map(|(_, b)| b.colours.len() + b.alpha.len()).sum::<usize>()
        + picture.as_ref().map_or(0, |(_, p)| p.len());
    *blob_cache() = (bytes <= BLOB_CACHE_MAX_BYTES).then_some(BlobCache { w, h, layers, picture });
}

/// The picture container of the last save, if it was made from a flattened picture with
/// fingerprint `fp` (still to be verified before use).
fn cached_picture(w: u32, h: u32, fp: u64) -> Option<Vec<u8>> {
    let cache = blob_cache();
    let cache = cache.as_ref().filter(|c| (c.w, c.h) == (w, h))?;
    cache.picture.as_ref().filter(|(f, _)| *f == fp).map(|(_, p)| p.clone())
}

/// A candidate for layer `index` of a `w`x`h` drawing whose pixels have fingerprint `fp`: first
/// any layer saved from the same pixels (layers may have moved), else what was opened at `index`.
fn cached_blobs(w: u32, h: u32, index: usize, fp: u64) -> Option<std::sync::Arc<Blobs>> {
    let cache = blob_cache();
    let cache = cache.as_ref().filter(|c| (c.w, c.h) == (w, h))?;
    cache.layers.iter().find(|(f, _)| *f == Some(fp))
        .or_else(|| cache.layers.get(index).filter(|(f, _)| f.is_none()))
        .map(|(_, b)| b.clone())
        .filter(|b| !b.colours.is_empty())
}

/// A fast 64-bit fingerprint of a pixel buffer, over all cores. It only picks a candidate to
/// verify, so collisions cost time, never correctness.
fn fingerprint(px: &[u8]) -> u64 {
    const PART: usize = 1 << 20;
    let ranges: Vec<(usize, usize)> = (0..px.len().div_ceil(PART)).map(|c| (c * PART, ((c + 1) * PART).min(px.len()))).collect();
    let parts = crate::compute::par_map(&ranges, |&(a, b)| {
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
fn blobs_match(blob: &Blobs, px: &[u8], w: u32, h: u32) -> Result<bool, String> {
    let (c, a) = decode_pair(&blob.colours, &blob.alpha);
    let c = c?;
    let a = a.transpose()?;
    Ok((c.w, c.h) == (w, h) && a.as_ref().is_none_or(|a| (a.w, a.h) == (w, h)) && same_layer(px, &c, a.as_ref()))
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
fn write_layers<S: SaveInput, B: std::borrow::Borrow<Blobs>>(snap: &S, blobs: &[B]) -> Vec<u8> {
    let (w, h) = snap.size();
    let mut out = Vec::new();
    out.extend_from_slice(LAYERS_MAGIC);
    for v in [LAYERS_VERSION, w, h, snap.layer_count() as u32, snap.active() as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (i, b) in blobs.iter().enumerate() {
        let b: &Blobs = b.borrow();
        let (name, visible, locked, opacity) = snap.layer_props(i);
        out.push(visible as u8 | (locked as u8) << 1);
        out.extend_from_slice(&opacity.to_le_bytes());
        let name: String = name.chars().take(48).collect(); // (48 characters is the most the app allows)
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
    if (count == 0 && active != 0) || (count > 0 && active >= count) {
        return Err("the selected layer index is outside the layer list".into());
    }
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let flags = r.u8()?;
        if flags & !0b11 != 0 {
            return Err("a layer contains unknown flag bits".into());
        }
        let opacity = f32::from_le_bytes(r.u32()?.to_le_bytes());
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err("a layer has an invalid opacity".into());
        }
        let name_len = r.u16()? as usize;
        let name = String::from_utf8_lossy(r.take(name_len)?).into_owned();
        let colours = r.blob()?;
        let alpha = r.blob()?;
        if colours.is_empty() && !alpha.is_empty() {
            return Err("an empty layer cannot contain an alpha image".into());
        }
        layers.push(Record { name, visible: flags & 1 != 0, locked: flags & 2 != 0, opacity, colours, alpha });
    }
    if !r.b.is_empty() {
        return Err("the layer data contains unexpected trailing bytes".into());
    }
    Ok((w, h, active, layers))
}

/// Create a unique temporary file beside the target without ever truncating an existing path.
/// Keeping it in the same directory allows the final rename to remain atomic.
fn create_temp_file(target: &Path) -> Result<(PathBuf, fs::File), String> {
    if target.file_name().is_none() {
        return Err("the target path has no file name".into());
    }

    for _ in 0..128 {
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let tmp = target.with_file_name(format!(".ink-tmp-{}-{sequence}", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(format!("cannot create a temporary file in that folder: {error}")),
        }
    }
    Err("could not reserve a unique temporary file in that folder".into())
}

/// What a save reads its pixels from. Buffers are produced ONE AT A TIME and dropped again, so a
/// 16384x16384 drawing with five layers never holds five 1 GiB layer copies plus a composite
/// (that is what pushed the process past 23 GB and made the save refuse). `Snapshot` (already
/// materialised, used by tests) borrows; `SnapshotSource` builds each buffer when asked.
pub(crate) trait SaveInput {
    fn size(&self) -> (u32, u32);
    fn active(&self) -> usize;
    fn layer_count(&self) -> usize;
    /// name, visible, locked, opacity
    fn layer_props(&self, i: usize) -> (String, bool, bool, f32);
    /// Cheap sanity / memory-budget check before any big buffer exists.
    fn check(&self) -> Result<(), String>;
    /// Straight-alpha RGBA8 composite, w*h*4 bytes.
    fn composite(&self) -> Result<Cow<'_, [u8]>, String>;
    /// Straight-alpha RGBA8 pixels of layer `i`, or `None` for an empty layer.
    fn layer_rgba(&self, i: usize) -> Result<Option<Cow<'_, [u8]>>, String>;
}

impl SaveInput for Snapshot {
    fn size(&self) -> (u32, u32) { (self.w, self.h) }
    fn active(&self) -> usize { self.active }
    fn layer_count(&self) -> usize { self.layers.len() }
    fn layer_props(&self, i: usize) -> (String, bool, bool, f32) {
        let l = &self.layers[i];
        (l.name.clone(), l.visible, l.locked, l.opacity)
    }
    fn check(&self) -> Result<(), String> { validate_snapshot(self) }
    fn composite(&self) -> Result<Cow<'_, [u8]>, String> { Ok(Cow::Borrowed(self.composite.data())) }
    fn layer_rgba(&self, i: usize) -> Result<Option<Cow<'_, [u8]>>, String> {
        Ok(self.layers[i].rgba.as_ref().map(|px| Cow::Borrowed(px.data())))
    }
}

fn validate_snapshot(snap: &Snapshot) -> Result<(), String> {
    let (w, h) = (snap.w, snap.h);
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
        return Err(format!("image size {w}x{h} is not supported (maximum {MAX_DIM}x{MAX_DIM})"));
    }
    let rgba_len = expected_len(w, h, 4).ok_or_else(|| "the image dimensions overflow the supported buffer size".to_string())?;
    if snap.composite.width() != w
        || snap.composite.height() != h
        || snap.composite.layout() != PixelLayout::Rgba8
        || snap.composite.alpha_mode() != AlphaMode::Straight
        || snap.composite.stride() != w as usize * 4
        || snap.composite.data().len() != rgba_len
    {
        return Err("the composite pixel buffer has the wrong size or layout".into());
    }
    if snap.layers.len() > MAX_LAYERS {
        return Err(format!("too many layers ({})", snap.layers.len()));
    }
    if (snap.layers.is_empty() && snap.active != 0) || (!snap.layers.is_empty() && snap.active >= snap.layers.len()) {
        return Err("the selected layer index is outside the layer list".into());
    }
    for (index, layer) in snap.layers.iter().enumerate() {
        if !layer.opacity.is_finite() || !(0.0..=1.0).contains(&layer.opacity) {
            return Err(format!("layer {} has an invalid opacity", index + 1));
        }
        if layer.rgba.as_ref().is_some_and(|pixels| {
            pixels.width() != w
                || pixels.height() != h
                || pixels.layout() != PixelLayout::Rgba8
                || pixels.alpha_mode() != AlphaMode::Straight
                || pixels.stride() != w as usize * 4
                || pixels.data().len() != rgba_len
        }) {
            return Err(format!("layer {} has a pixel buffer with the wrong size or layout", index + 1));
        }
    }
    Ok(())
}

/// Pieces the file is written and read back in (also how often the progress moves).
const IO_CHUNK: usize = 4 << 20;

fn write_verified_temp(target: &Path, bytes: &[u8], steps: &mut Steps) -> Result<PathBuf, String> {
    let (tmp, mut file) = create_temp_file(target)?;
    let size = human_bytes(bytes.len() as u64);
    steps.begin(1.0, format!("Writing {size} to a temporary file"));
    let total = bytes.len().max(1) as f64;
    let write_result = (|| -> Result<(), String> {
        let mut off = 0usize;
        for piece in bytes.chunks(IO_CHUNK) {
            file.write_all(piece).map_err(|e| format!("write failed: {e}"))?;
            off += piece.len();
            steps.partial(1.0, 0.9 * off as f64 / total);
        }
        Ok(())
    })()
    .and_then(|_| {
        steps.begin(1.0, "Flushing to disk");
        file.sync_all().map_err(|e| format!("could not flush the file to disk: {e}"))
    });
    drop(file);
    if let Err(error) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    steps.end(1.0);
    steps.begin(1.0, format!("Reading {size} back to compare byte for byte"));

    // Read it back in 4 MiB pieces and compare as we go (reading it whole would need a second
    // copy of a file that can be hundreds of MB).
    let result = (|| -> Result<(), String> {
        let mismatch = || "the file on disk does not match what was written (disk or filesystem problem)".to_string();
        let mut back = fs::File::open(&tmp).map_err(|e| format!("could not read the file back: {e}"))?;
        let mut chunk = vec![0u8; IO_CHUNK];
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
            steps.partial(1.0, off as f64 / total);
        }
        if off != bytes.len() {
            return Err(mismatch());
        }
        Ok(())
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    steps.end(1.0);
    Ok(tmp)
}

fn replace_with_temp(target: &Path, tmp: &Path) -> Result<(), String> {
    fs::rename(tmp, target).map_err(|e| format!("could not move the file into place: {e}"))
}

/// Best-effort directory sync after the generation-checked rename. Keep this potentially slower
/// filesystem operation outside the save-registry lock so a new UI request is not held up by it.
fn sync_parent_directory(target: &Path) {
    if let Some(dir) = target.parent()
        && let Ok(d) = fs::File::open(dir) {
            let _ = d.sync_all();
        }
}

/// Encode the drawing and its layers as lossless JPEG XL, verify the result, and write it to
/// `path` atomically.
#[cfg(test)]
pub fn save_jxl(path: &Path, snap: &Snapshot) -> Result<(), String> {
    let ticket = begin_save(path);
    let result = save_jxl_generation(&ticket, snap, &Progress::default()).map(|_| ());
    if result.is_err() {
        abandon_save(&ticket);
    }
    result
}

/// The ticket should be created before dispatching the worker so generation order follows the
/// user's requests, not nondeterministic worker start order.
/// Returns the size of the file written, in bytes. `progress` follows the work as it goes.
pub(crate) fn save_jxl_shared_with_ticket(ticket: SaveTicket, source: SnapshotSource, progress: &Progress) -> Result<u64, String> {
    crate::log::busy(crate::log::BUSY_SAVE, true);
    let result = if save_is_current(&ticket) {
        let encoding = std::time::Instant::now();
        let result = save_jxl_generation(&ticket, &source, progress);
        crate::log::timed("save: encode + write > 2 s", encoding, 2000.0);
        result
    } else {
        Err("this save was superseded before preparation began".into())
    };
    crate::log::busy(crate::log::BUSY_SAVE, false);
    if result.is_err() {
        abandon_save(&ticket);
    }
    result
}

fn superseded() -> String {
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
const W_FLATTEN: f64 = 1.0;
const W_ENCODE: f64 = 4.0;
const W_VERIFY: f64 = 2.0;
const W_CONTAINER: f64 = 2.0;
const W_DISK: f64 = 1.0;

fn save_jxl_generation<S: SaveInput>(ticket: &SaveTicket, input: &S, progress: &Progress) -> Result<u64, String> {
    if !save_is_current(ticket) {
        return Err(superseded());
    }
    let layer_total = input.layer_count();
    let total = W_FLATTEN + W_ENCODE + W_VERIFY + layer_total as f64 * (W_ENCODE + W_VERIFY) + W_CONTAINER + 2.0 * W_DISK;
    let mut steps = Steps::new(progress, total);
    steps.begin(0.0, "Checking the drawing");
    input.check()?;
    let (w, h) = input.size();
    let rgba_len = expected_len(w, h, 4).ok_or_else(|| "the image dimensions overflow the supported buffer size".to_string())?;
    steps.begin(W_FLATTEN, "Flattening the layers over white (the preview image)");
    // Stage timings (only logged past 1 s): which part of a slow save to speed up.
    let stage = std::time::Instant::now();
    let flat = {
        let composite = input.composite()?;
        if composite.len() != rgba_len {
            return Err("the composite pixel buffer has the wrong size or layout".into());
        }
        over_white(&composite)
        // the 4-byte composite is dropped here; only the 3-byte flat picture stays
    };
    crate::log::timed("save stage: composite + flatten > 1 s", stage, 1000.0);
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
            crate::log::timed("save stage: picture encode > 1 s", stage, 1000.0);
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
            crate::log::timed("save stage: picture verify decode > 1 s", stage, 1000.0);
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
        crate::log::metric("save stage: layer encodes > 1 s", encode_ms, "ms");
    }
    if verify_ms >= 1000.0 {
        crate::log::metric("save stage: layer verify decodes > 1 s", verify_ms, "ms");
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
    crate::log::timed("save stage: container verify decode > 1 s", stage, 1000.0);
    steps.end(W_CONTAINER);
    let stage = std::time::Instant::now();
    // Keep the blobs for the next save only if they are small enough to cache at all.
    let blob_bytes: usize = lens.iter().map(|(c, a)| c + a).sum();
    let keep = (blob_bytes <= BLOB_CACHE_MAX_BYTES).then_some(blobs);
    let result = commit_latest_save_with(ticket, &bytes, &mut steps);
    crate::log::timed("save stage: write + read-back + rename > 1 s", stage, 1000.0);
    if result.is_ok() {
        let picture = (picture_len + blob_bytes <= BLOB_CACHE_MAX_BYTES).then(|| (flat_fp, bytes[..picture_len].to_vec()));
        remember_blobs(w, h, keep.unwrap_or_default(), picture);
    }
    result.map(|_| bytes.len() as u64)
}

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
    crate::log::busy(crate::log::BUSY_OPEN, true);
    let result = load_jxl_inner(path, progress);
    crate::log::busy(crate::log::BUSY_OPEN, false);
    crate::log::timed("open: read + decode > 2 s", started, 2000.0);
    result
}

/// Share of an open spent reading the file, and where decoding ends (the rest is the caller's:
/// building the canvas from the layers).
const READ_SHARE: f64 = 0.1;
const DECODE_END: f64 = 0.95;

fn load_jxl_inner(path: &Path, progress: &Progress) -> Result<Loaded, String> {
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

    if crate::log::enabled() {
        // Size class of the compressed file: tells a heavy open from a light one without a name.
        crate::log::note(format!("open: file read, about {} MB compressed (rounded up to a power of two)", (len >> 20).max(1).next_power_of_two()));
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

fn read_layers(payload: &[u8], progress: &Progress) -> Result<StackData, String> {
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
                crate::compute::par_chunks(&mut rgba, PAR_PIXELS * 4, |chunk, dst| {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::doc::{LayerExport, LayerStack, layer_file_tests::noise};

    fn rgba_buffer(w: u32, h: u32, data: Vec<u8>) -> PixelBuffer {
        PixelBuffer::from_u8(
            w,
            h,
            w as usize * 4,
            PixelLayout::Rgba8,
            AlphaMode::Straight,
            ColorSpace::Unspecified,
            data,
        ).expect("valid RGBA pixel buffer")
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
    fn malformed_box_lengths_never_wrap_or_slice_past_the_file() {
        let mut file = SIGNATURE.to_vec();
        file.extend_from_slice(&1u32.to_be_bytes());
        file.extend_from_slice(b"free");
        file.extend_from_slice(&u64::MAX.to_be_bytes());
        assert_eq!(find_box(&file, b"free"), None);

        let mut cut_off_extended = SIGNATURE.to_vec();
        cut_off_extended.extend_from_slice(&1u32.to_be_bytes());
        cut_off_extended.extend_from_slice(b"free");
        cut_off_extended.extend_from_slice(&[0, 0, 0]);
        assert_eq!(find_box(&cut_off_extended, b"free"), None);
    }

    #[test]
    fn snapshot_validation_rejects_inconsistent_buffers_before_encoding() {
        let snap = Snapshot { w: 2, h: 2, composite: rgba_buffer(1, 1, vec![0; 4]), layers: Vec::new(), active: 0 };
        assert!(validate_snapshot(&snap).unwrap_err().contains("composite pixel buffer"));
        assert!(save_jxl(&std::env::temp_dir().join("ink-invalid-snapshot.jxl"), &snap).is_err());

        let invalid_layer = Snapshot {
            w: 1,
            h: 1,
            composite: rgba_buffer(1, 1, vec![0; 4]),
            layers: vec![LayerExport { name: "Bad".into(), visible: true, locked: false, opacity: f32::NAN, rgba: None }],
            active: 0,
        };
        assert!(validate_snapshot(&invalid_layer).unwrap_err().contains("invalid opacity"));
    }

    #[test]
    fn temporary_save_files_are_unique_and_do_not_touch_the_target() {
        let dir = std::env::temp_dir().join(format!("ink-temp-test-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("drawing.jxl");
        fs::write(&target, b"previous drawing").unwrap();

        let (first_path, first) = create_temp_file(&target).unwrap();
        let (second_path, second) = create_temp_file(&target).unwrap();
        drop(first);
        drop(second);

        assert_ne!(first_path, second_path);
        assert_eq!(fs::read(&target).unwrap(), b"previous drawing");
        assert!(first_path.exists() && second_path.exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn empty_layers_cannot_contain_only_an_alpha_image() {
        let snap = Snapshot {
            w: 1,
            h: 1,
            composite: rgba_buffer(1, 1, vec![0; 4]),
            layers: vec![LayerExport { name: "Empty".into(), visible: true, locked: false, opacity: 1.0, rgba: None }],
            active: 0,
        };
        let payload = write_layers(&snap, &[Blobs { colours: Vec::new(), alpha: vec![1, 2, 3] }]);
        assert!(parse_layers(&payload).err().expect("orphan alpha image").contains("empty layer"));
    }

    #[test]
    fn the_layer_list_rejects_an_out_of_range_active_layer() {
        let snap = Snapshot {
            w: 1,
            h: 1,
            composite: rgba_buffer(1, 1, vec![0; 4]),
            layers: vec![LayerExport { name: "Only layer".into(), visible: true, locked: false, opacity: 1.0, rgba: None }],
            active: 1,
        };
        let payload = write_layers(&snap, &[Blobs { colours: Vec::new(), alpha: Vec::new() }]);
        assert!(parse_layers(&payload).err().expect("invalid active index").contains("selected layer index"));
    }

    #[test]
    fn the_layer_list_round_trips() {
        let snap = Snapshot {
            w: 5,
            h: 4,
            composite: rgba_buffer(5, 4, vec![0; 5 * 4 * 4]),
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
    fn progress_runs_to_the_end_of_a_save_and_an_open() {
        let (w, h) = (96, 80);
        let stack = stack_of(
            w,
            h,
            vec![("Paper", true, Some(noise(w as usize, h as usize, 3))), ("Empty", true, None)],
            0,
        );
        let snap = stack.snapshot();
        let path = std::env::temp_dir().join(format!("ink-progress-test-{}.jxl", std::process::id()));
        let ticket = begin_save(&path);
        let saving = Progress::default();
        let bytes = save_jxl_generation(&ticket, &snap, &saving).expect("save");
        assert_eq!(bytes, fs::metadata(&path).expect("written").len());
        let (done, next, stage) = saving.read();
        assert!((done - 1.0).abs() < 1e-6 && (next - 1.0).abs() < 1e-6, "save ended at {done}/{next}");
        assert!(!stage.is_empty());

        let opening = Progress::default();
        load_jxl_with(&path, &opening).expect("open");
        let _ = fs::remove_file(&path);
        let (done, _, stage) = opening.read();
        assert!((done - DECODE_END).abs() < 1e-6, "open reached {done}");
        assert!(stage.starts_with("Decoding layer 2 of 2"), "{stage}");
    }

    #[test]
    fn a_plain_jpeg_xl_image_opens_as_one_layer() {
        let (w, h) = (64u32, 48u32);
        let flat = over_white(&noise(w as usize, h as usize, 3));
        let bytes = encode_jxl(&flat, w, h, false).unwrap();
        let path = std::env::temp_dir().join(format!("ink-test-plain-{}.jxl", std::process::id()));
        fs::write(&path, bytes).unwrap();
        let loaded = load_jxl(&path).expect("open");
        let _ = fs::remove_file(&path);
        assert!(loaded.warning.is_none());
        let snap = LayerStack::from_data(loaded.data).snapshot();
        assert_eq!(snap.layers.len(), 1);
        let expected: Vec<u8> = flat.as_chunks::<3>().0.iter().flat_map(|c| [c[0], c[1], c[2], 255]).collect();
        assert_eq!(snap.composite.data(), expected);
    }

    fn assert_same_drawing(a: &Snapshot, b: &Snapshot) {
        assert_eq!(a.layers.len(), b.layers.len());
        for (x, y) in a.layers.iter().zip(&b.layers) {
            assert_eq!((&x.name, x.visible, x.locked, x.opacity), (&y.name, y.visible, y.locked, y.opacity));
            assert_eq!(x.rgba, y.rgba);
        }
        assert_eq!(a.composite, b.composite);
    }

    #[test]
    fn saving_again_after_an_edit_and_after_an_open_round_trips() {
        let (w, h) = (130, 90);
        let layers = |edit: u32| vec![
            ("Paper", true, Some(over_white(&noise(w as usize, h as usize, 11)).as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect())),
            ("Ink", true, Some(noise(w as usize, h as usize, 12))),
            ("Top", true, Some(noise(w as usize, h as usize, 13 + edit))),
        ];
        let first = stack_of(w, h, layers(0), 1).snapshot();
        let edited = stack_of(w, h, layers(1), 1).snapshot();
        let path = std::env::temp_dir().join(format!("ink-resave-test-{}.jxl", std::process::id()));
        save_jxl(&path, &first).expect("first save");
        save_jxl(&path, &edited).expect("save after an edit");
        save_jxl(&path, &edited).expect("save with nothing changed");
        let opened = load_jxl(&path).expect("open");
        assert_same_drawing(&edited, &LayerStack::from_data(opened.data).snapshot());
        save_jxl(&path, &first).expect("save right after an open");
        let opened = load_jxl(&path).expect("open again");
        let _ = fs::remove_file(&path);
        assert_same_drawing(&first, &LayerStack::from_data(opened.data).snapshot());
    }

    #[test]
    fn wrong_cached_blobs_are_never_written() {
        let (w, h) = (70u32, 50u32);
        let snap = stack_of(w as i32, h as i32, vec![("Ink", true, Some(noise(w as usize, h as usize, 21)))], 0).snapshot();
        let other = stack_of(w as i32, h as i32, vec![("Ink", true, Some(noise(w as usize, h as usize, 22)))], 0).snapshot();
        let rgba = snap.layers[0].rgba.as_ref().unwrap().data();
        let (c, a) = split_layer(other.layers[0].rgba.as_ref().unwrap().data());
        let wrong = Blobs { colours: encode_jxl(&c, w, h, false).unwrap(), alpha: encode_jxl(&a.unwrap(), w, h, true).unwrap() };
        let wrong_picture = assemble(encode_jxl(&over_white(other.composite.data()), w, h, false).unwrap(), &[]).unwrap();
        let wrong_picture = wrong_picture[..wrong_picture.len() - 8].to_vec();
        let path = std::env::temp_dir().join(format!("ink-poison-test-{}.jxl", std::process::id()));
        // Saves run in parallel in tests and share the cache: poison it right before this one.
        let mut ok = false;
        for _ in 0..20 {
            remember_blobs(w, h, vec![(Some(fingerprint(rgba)), std::sync::Arc::new(Blobs { colours: wrong.colours.clone(), alpha: wrong.alpha.clone() }))],
                Some((fingerprint(&over_white(snap.composite.data())), wrong_picture.clone())));
            save_jxl(&path, &snap).expect("save");
            let opened = load_jxl(&path).expect("open");
            assert_same_drawing(&snap, &LayerStack::from_data(opened.data).snapshot());
            ok = true;
        }
        let _ = fs::remove_file(&path);
        assert!(ok);
    }

    #[test]
    fn files_with_three_channel_alpha_still_open() {
        // Before alpha was stored as 1-channel grey it was grey RGB.
        let (w, h) = (60u32, 40u32);
        let snap = stack_of(w as i32, h as i32, vec![("Ink", true, Some(noise(w as usize, h as usize, 31)))], 0).snapshot();
        let (c, a) = split_layer(snap.layers[0].rgba.as_ref().unwrap().data());
        let a3: Vec<u8> = a.unwrap().iter().flat_map(|&v| [v, v, v]).collect();
        let blobs = [Blobs { colours: encode_jxl(&c, w, h, false).unwrap(), alpha: encode_jxl(&a3, w, h, false).unwrap() }];
        let picture = encode_jxl(&over_white(snap.composite.data()), w, h, false).unwrap();
        let bytes = assemble(picture, &write_layers(&snap, &blobs)).unwrap();
        let path = std::env::temp_dir().join(format!("ink-old-alpha-test-{}.jxl", std::process::id()));
        fs::write(&path, &bytes).unwrap();
        let opened = load_jxl(&path).expect("open");
        let _ = fs::remove_file(&path);
        assert!(opened.warning.is_none());
        assert_same_drawing(&snap, &LayerStack::from_data(opened.data).snapshot());
    }
}


#[cfg(test)]
mod save_generation_tests {
    use super::*;

    #[test]
    fn older_save_request_cannot_replace_a_newer_generation() {
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let target = std::env::temp_dir().join(format!(
            "ink-save-generation-{}-{sequence}.tmp",
            std::process::id(),
        ));
        let older = begin_save(&target);
        let newer = begin_save(&target);

        let stale = commit_latest_save(&older, b"older");
        assert!(stale.is_err());
        assert!(!target.exists(), "a stale generation must not create the target");

        commit_latest_save(&newer, b"newer").expect("latest generation commits");
        assert_eq!(fs::read(&target).expect("written target"), b"newer");
        let _ = fs::remove_file(&target);
    }

    #[test]
    fn save_request_order_is_decided_before_workers_start() {
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let target = std::env::temp_dir().join(format!(
            "ink-save-queued-order-{}-{sequence}.tmp",
            std::process::id(),
        ));
        let older = begin_save(&target);
        let newer = begin_save(&target);

        // Simulate the newer worker starting and finishing before the older queued worker.
        commit_latest_save(&newer, b"newer").expect("newest request commits");
        assert!(commit_latest_save(&older, b"older").is_err());
        assert_eq!(fs::read(&target).expect("written target"), b"newer");
        let _ = fs::remove_file(&target);
    }
}
