//! JPEG XL (lossless) save / open, built to never leave a bad file behind.
//!
//! Save pipeline (all in memory until the very last step):
//!   1. encode losslessly with libjxl
//!   2. decode the encoded bytes again and compare every pixel with the source
//!   3. write to a temporary file next to the target, fsync it
//!   4. read the temporary file back and compare it byte for byte
//!   5. atomically rename it over the target (the old file stays intact until this instant)
//! Any failure removes the temporary file and reports an error; the target is untouched.

use crate::doc::{data_from_pixels, DocData};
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

/// Is the decoded image exactly `rgb` (opaque, over white paper)?
fn same_pixels(rgb: &[u8], d: &Decoded) -> bool {
    if d.channels == 3 {
        return rgb == d.px.as_slice(); // one memcmp
    }
    let (n, c) = (rgb.len() / 3, d.channels);
    if d.px.len() != n * c {
        return false;
    }
    rgb.chunks_exact(3).zip(d.px.chunks_exact(c)).all(|(a, b)| match c {
        1 => a == [b[0]; 3],
        2 => a == [b[0]; 3] && b[1] == 255,
        _ => a == &b[..3] && b[3] == 255,
    })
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

/// Encode `rgb` (w*h*3) as lossless JPEG XL, verify it, and write it to `path` atomically.
pub fn save_jxl(path: &Path, rgb: &[u8], w: u32, h: u32) -> Result<(), String> {
    let bytes = encode_jxl(rgb, w, h)?;
    let back = decode_jxl(&bytes)?;
    if (back.w, back.h) != (w, h) || !same_pixels(rgb, &back) {
        return Err("verification failed: the encoded image does not match the drawing, nothing was written".into());
    }
    write_verified(path, &bytes)
}

/// Read and decode a JPEG XL file into tile data (runs on a worker thread).
pub fn load_jxl(path: &Path) -> Result<DocData, String> {
    let len = fs::metadata(path).map_err(|e| format!("cannot open the file: {e}"))?.len();
    if len > MAX_FILE_BYTES {
        return Err("the file is too large".into());
    }
    let bytes = fs::read(path).map_err(|e| format!("cannot read the file: {e}"))?;
    let decoded = decode_jxl(&bytes);
    drop(bytes); // the compressed file is not needed while the tiles are built
    let d = decoded?;
    Ok(data_from_pixels(d.w as i32, d.h as i32, d.channels, &d.px))
}
