//! Pixels through JPEG XL: encoding and decoding one image, splitting a layer into colours
//! and alpha, and comparing a decoded picture with what was meant to be saved.

use super::*;

/// Checked byte count for a tightly packed image buffer.
pub(super) fn expected_len(w: u32, h: u32, channels: usize) -> Option<usize> {
    usize::try_from(w).ok()?.checked_mul(usize::try_from(h).ok()?)?.checked_mul(channels)
}

/// Encoder effort by image size. libjxl's default (effort 7) is excellent for a photo but takes
/// minutes on a 268-megapixel canvas, and a lossless drawing is mostly flat colour that
/// compresses well even at a lower effort. Small and medium drawings keep the default.
pub(super) fn speed_for(pixels: u64) -> EncoderSpeed {
    match pixels {
        0..=16_000_000 => EncoderSpeed::Squirrel,   // effort 7 (libjxl's default)
        16_000_001..=64_000_000 => EncoderSpeed::Wombat, // effort 6
        _ => EncoderSpeed::Hare,                    // effort 5
    }
}

/// Encode losslessly: `px` is tightly packed RGB8 (w*h*3 bytes) or, with `grey`, one grey byte
/// per pixel (w*h bytes; a third of the work for the encoder, the decoder and the verify).
pub(super) fn encode_jxl(px: &[u8], w: u32, h: u32, grey: bool) -> Result<Vec<u8>, String> {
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
pub(super) fn decode_pair(colours: &[u8], alpha: &[u8]) -> (Result<Decoded, String>, Option<Result<Decoded, String>>) {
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
pub(super) struct Decoded {
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) channels: usize,
    pub(super) pixels: PixelBuffer,
}

/// The size of a JPEG XL image, reading no more than says it; an error if it is more than inku takes.
pub(super) fn read_size(mut from: impl Read) -> Result<(u32, u32), String> {
    use jpegxl_rs::decode::{Event, Events};
    let fail = |e| format!("not a readable JPEG XL image: {e}");
    let mut dec = jpegxl_rs::decoder_builder().build().map_err(|e| format!("could not start the JPEG XL decoder: {e}"))?;
    let mut session = dec.session(Events::BASIC_INFO).map_err(fail)?;
    let mut part = [0u8; 4096];
    loop {
        let n = from.read(&mut part).map_err(|e| format!("cannot read the file: {e}"))?;
        if n == 0 {
            return Err("not a readable JPEG XL image: it is cut short".into());
        }
        match session.process(&mut &part[..n]).map_err(fail)? {
            Event::BasicInfo(info) => {
                let (w, h) = (info.xsize, info.ysize);
                if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
                    return Err(format!("image size {w}x{h} is not supported (maximum {MAX_DIM}x{MAX_DIM})"));
                }
                return Ok((w, h));
            }
            Event::NeedMoreInput => {}
            _ => return Err("not a readable JPEG XL image: it does not say its size".into()),
        }
    }
}

/// Decode, whatever channel layout the file has. The pixels are NOT expanded to RGBA: for the
/// usual RGB file that would be a serial pass over (and a 33% bigger copy of) the whole image.
pub(super) fn decode_jxl(bytes: &[u8]) -> Result<Decoded, String> {
    // (Before anything is decoded: the decoder takes memory for whatever size a file claims, and without that
    // memory the whole app ends, with the drawing in it.)
    let (w, h) = read_size(bytes)?;
    let runner = ThreadsRunner::default();
    let dec = jpegxl_rs::decoder_builder()
        .parallel_runner(&runner)
        .build()
        .map_err(|e| format!("could not start the JPEG XL decoder: {e}"))?;
    let (meta, px) = dec
        .decode_with::<u8>(bytes)
        .map_err(|e| format!("not a readable JPEG XL image: {e}"))?;
    let n = w as usize * h as usize;
    if (meta.width, meta.height) != (w, h) || px.len() % n != 0 {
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
pub(super) fn px_at(d: &Decoded, i: usize) -> ([u8; 3], u8) {
    let p = &d.pixels.data()[i * d.channels..(i + 1) * d.channels];
    match d.channels {
        1 => ([p[0]; 3], 255),
        2 => ([p[0]; 3], p[1]),
        3 => ([p[0], p[1], p[2]], 255),
        _ => ([p[0], p[1], p[2]], p[3]),
    }
}

/// Is the decoded image exactly `rgb` (opaque RGB8)?
pub(super) fn same_picture(rgb: &[u8], d: &Decoded) -> bool {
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
pub(super) const PAR_PIXELS: usize = 1 << 16;

/// `check(i)` for every `i < n`, spread over all cores (a serial loop over a 268-megapixel
/// canvas costs seconds). True if every one holds.
pub(super) fn all_pixels(n: usize, check: impl Fn(usize) -> bool + Sync) -> bool {
    let ranges: Vec<(usize, usize)> = (0..n.div_ceil(PAR_PIXELS))
        .map(|c| (c * PAR_PIXELS, ((c + 1) * PAR_PIXELS).min(n)))
        .collect();
    inku_core::compute::par_map(&ranges, |&(a, b)| (a..b).all(&check)).into_iter().all(|ok| ok)
}

/// Do the decoded colours and alpha (`None` = opaque) make exactly `src` (straight RGBA8)?
/// The colour under a fully transparent pixel does not count: nothing can see it.
pub(super) fn same_layer(src: &[u8], colours: &Decoded, alpha: Option<&Decoded>) -> bool {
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
pub(super) fn over_white(rgba: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; rgba.len() / 4 * 3];
    inku_core::compute::par_chunks(&mut out, PAR_PIXELS * 3, |chunk, dst| {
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
pub(super) fn split_layer(rgba: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let mut rgb = vec![0u8; rgba.len() / 4 * 3];
    let all_opaque = AtomicBool::new(true);
    inku_core::compute::par_chunks(&mut rgb, PAR_PIXELS * 3, |chunk, dst| {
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
    inku_core::compute::par_chunks(&mut alpha, PAR_PIXELS, |chunk, dst| {
        let first = chunk * PAR_PIXELS;
        for (k, o) in dst.iter_mut().enumerate() {
            *o = rgba[(first + k) * 4 + 3];
        }
    });
    (rgb, Some(alpha))
}
