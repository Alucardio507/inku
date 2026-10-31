//! JPEG XL (lossless) save / open, built to never leave a bad file behind.
//!
//! Save pipeline (all in memory until the very last step):
//!   1. encode losslessly with libjxl
//!   2. decode the encoded bytes again and compare every pixel with the source
//!   3. write to a temporary file next to the target, fsync it
//!   4. read the temporary file back and compare it byte for byte
//!   5. atomically rename it over the target (the old file stays intact until this instant)
//! Any failure removes the temporary file and reports an error; the target is untouched.

use crate::doc::{data_from_rgba, DocData};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub const MAX_DIM: u32 = 16384;
const MAX_FILE_BYTES: u64 = 1 << 30;

fn encode_jxl(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    if rgb.len() != w as usize * h as usize * 3 {
        return Err("internal error: pixel buffer has the wrong size".into());
    }
    let mut enc = jpegxl_rs::encoder_builder()
        .lossless(true)
        .uses_original_profile(true)
        .build()
        .map_err(|e| format!("could not start the JPEG XL encoder: {e}"))?;
    let out = enc
        .encode::<u8, u8>(rgb, w, h)
        .map_err(|e| format!("JPEG XL encoding failed: {e}"))?;
    Ok(out.data)
}

/// Decode to tightly packed RGBA8, whatever channel layout the file has.
fn decode_jxl(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let dec = jpegxl_rs::decoder_builder()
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
    let mut rgba = Vec::with_capacity(n * 4);
    match px.len() / n {
        1 => px.iter().for_each(|&g| rgba.extend_from_slice(&[g, g, g, 255])),
        2 => px.chunks_exact(2).for_each(|c| rgba.extend_from_slice(&[c[0], c[0], c[0], c[1]])),
        3 => px.chunks_exact(3).for_each(|c| rgba.extend_from_slice(&[c[0], c[1], c[2], 255])),
        4 => rgba = px,
        c => return Err(format!("unsupported channel count: {c}")),
    }
    Ok((w, h, rgba))
}

fn same_pixels(rgb: &[u8], rgba: &[u8]) -> bool {
    rgb.len() / 3 == rgba.len() / 4
        && rgb.chunks_exact(3).zip(rgba.chunks_exact(4)).all(|(a, b)| a == &b[..3] && b[3] == 255)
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
        let back = fs::read(&tmp).map_err(|e| format!("could not read the file back: {e}"))?;
        if back != bytes {
            return Err("the file on disk does not match what was written (disk or filesystem problem)".into());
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
    let (dw, dh, back) = decode_jxl(&bytes)?;
    if (dw, dh) != (w, h) || !same_pixels(rgb, &back) {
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
    let (w, h, rgba) = decode_jxl(&bytes)?;
    Ok(data_from_rgba(w as i32, h as i32, &rgba))
}
