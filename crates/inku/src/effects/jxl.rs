//! JPEG XL compression as an effect: the layer really goes through lossy libjxl and back, so
//! the artifacts (ringing, smeared blocks, colour bleeding) are its own.
//! The settings steer them: how much is thrown away (`distance`), the block size (the codec's
//! resampling), the encoder's effort, its smoothing filters (off = raw blocks), generation
//! loss (several passes, the block grid drifting between them) and whether the opacity is
//! crushed too.
//!
//! CPU only, with no GPU twin: the codec is the effect. The colours are encoded premultiplied
//! (over black), so what shows under transparent pixels never matters: every decoded colour is
//! clamped to its pixel's opacity. The grid drifts by padding the picture's top-left edge
//! (its edge pixels repeated), not by wrapping it round, so no seam appears.
//!
//! Each pass runs on the low-priority file pool (`compute::background`), as saving does:
//! libjxl starts a thread per core, and at the drawing's own priority they kept the UI thread
//! from its events (the preview button's press and release came late or not at all).
//! Cancellation is checked between passes; libjxl cannot be stopped inside one.

use super::*;
use jpegxl_rs::ThreadsRunner;
use jpegxl_rs::encode::{ColorEncoding, EncoderFrame, EncoderSpeed};
use jpegxl_sys::encoder::encode::JxlEncoderFrameSettingId as Setting;

/// The most generations a slider allows (each one is a full encode and decode).
const MAX_PASSES: f64 = 12.0;

/// The grid drift wraps at this many pixels: the largest block (8 px) times the coarsest
/// resampling (8), so every offset of the grid can be reached and the padding stays small.
const DRIFT_PERIOD: usize = 64;

pub const JXL: &[ParamDef] = &[
    slider("distance", "Damage", 0.5, 25.0, 0.5, 6.0, ""),
    choice("blocks", "Block size", &["Native", "2×", "4×", "8×"], 0),
    choice("effort", "Encoder", &["Fast", "Normal", "Careful"], 0),
    toggle("smooth", "Smoothing filters", true),
    slider("passes", "Generations", 1.0, MAX_PASSES, 1.0, 1.0, ""),
    slider("drift", "Grid drift", 0.0, 16.0, 1.0, 3.0, " px"),
    toggle("alpha", "Crush opacity", false),
];

/// The encoder as the settings want it. (No photon noise: libjxl takes it as a float option,
/// and jpegxl-rs only passes integer ones, so libjxl refuses the frame.)
struct Codec {
    distance: f32,
    speed: EncoderSpeed,
    resampling: i64,
    smooth: bool,
}

impl Codec {
    fn new(p: &Params) -> Codec {
        Codec {
            distance: p.num("distance").clamp(0.1, 25.0) as f32,
            speed: [EncoderSpeed::Falcon, EncoderSpeed::Hare, EncoderSpeed::Squirrel][p.index("effort").min(2)],
            resampling: [1, 2, 4, 8][p.index("blocks").min(3)],
            smooth: p.flag("smooth"),
        }
    }

    /// One trip through the codec: `samples` holds `channels` (1 = grey, 3 = RGB) bytes per
    /// pixel, and the decoded picture comes back the same way. `None` if libjxl refuses.
    fn round_trip(&self, runner: &ThreadsRunner, samples: &[u8], w: u32, h: u32, channels: u32) -> Option<Vec<u8>> {
        let mut enc = jpegxl_rs::encoder_builder()
            .parallel_runner(runner)
            .quality(self.distance)
            .speed(self.speed)
            .color_encoding(if channels == 1 { ColorEncoding::SrgbLuma } else { ColorEncoding::Srgb })
            .build()
            .ok()?;
        enc.set_frame_option(Setting::Resampling, self.resampling);
        if !self.smooth {
            enc.set_frame_option(Setting::Gaborish, 0);
            enc.set_frame_option(Setting::Epf, 0);
        }
        let bytes = enc.encode_frame(&EncoderFrame::new(samples).num_channels(channels), w, h).ok()?;
        let dec = jpegxl_rs::decoder_builder().parallel_runner(runner).build().ok()?;
        let (meta, out) = dec.decode_with::<u8>(&bytes).ok()?;
        let n = w as usize * h as usize;
        if meta.width != w || meta.height != h || out.is_empty() || out.len() % n != 0 {
            return None;
        }
        let got = out.len() / n;
        let want = channels as usize;
        if got == want {
            return Some(out);
        }
        // Another layout (grey decoded as RGB, an alpha added): keep the channels asked for.
        Some((0..n).flat_map(|i| (0..want).map(move |c| i * got + c.min(got - 1))).map(|k| out[k]).collect())
    }
}

pub fn run_jxl(p: &Params, w: usize, h: usize, px: Vec<u32>) -> Vec<u32> {
    if px.iter().all(|&v| v.to_ne_bytes()[3] == 0) {
        return px; // nothing shows: nothing to compress
    }
    let codec = Codec::new(p);
    let passes = p.num("passes").round().clamp(1.0, MAX_PASSES) as usize;
    let drift = p.num("drift").round().max(0.0) as usize;
    let crush = p.flag("alpha") && px.iter().any(|&v| v.to_ne_bytes()[3] != 255);
    let mut cur = px;
    for pass in 0..passes {
        // (Checked here, on the thread the effect's cancellation token is bound to.)
        if inku_core::compute::is_cancelled() {
            break;
        }
        // Each generation sees the block grid moved again, so the damage keeps adding up
        // instead of settling after the first pass.
        let pad = (pass * drift) % DRIFT_PERIOD;
        match inku_core::compute::background(|| generation(&codec, crush, &cur, w, h, pad)) {
            Some(next) => cur = next,
            None => break, // libjxl refused: keep what is there
        }
    }
    cur
}

/// One generation: the picture with `pad` copies of its first row and column before it (the
/// codec's block grid moved by that much), encoded, decoded, and the padding cut off again.
fn generation(codec: &Codec, crush: bool, px: &[u32], w: usize, h: usize, pad: usize) -> Option<Vec<u32>> {
    let (pw, ph) = (w + pad, h + pad);
    let (Ok(pw32), Ok(ph32)) = (u32::try_from(pw), u32::try_from(ph)) else { return None };
    let at = |x: usize, y: usize| px[y.saturating_sub(pad) * w + x.saturating_sub(pad)].to_ne_bytes();
    let mut rgb = vec![0u8; pw * ph * 3];
    inku_core::compute::par_chunks(&mut rgb, pw * 3, |y, row| {
        for (x, o) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            o.copy_from_slice(&at(x, y)[..3]);
        }
    });
    let alpha = crush.then(|| {
        let mut a = vec![0u8; pw * ph];
        inku_core::compute::par_chunks(&mut a, pw, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                *o = at(x, y)[3];
            }
        });
        a
    });
    // One set of libjxl threads (made here, so they inherit this thread's low priority), the
    // colours and then the opacity through it: never two sets of a thread per core at once.
    let runner = ThreadsRunner::default();
    let rgb = codec.round_trip(&runner, &rgb, pw32, ph32, 3)?;
    let alpha = match alpha {
        Some(a) => Some(codec.round_trip(&runner, &a, pw32, ph32, 1)?),
        None => None,
    };
    Some(map_rows(px, w, h, |y, src, out| {
        let first = (y + pad) * pw + pad;
        for (x, (o, s)) in out.iter_mut().zip(src).enumerate() {
            let k = first + x;
            let a = alpha.as_ref().map_or(s.to_ne_bytes()[3], |a| a[k]);
            *o = if a == 0 {
                0
            } else {
                let c = &rgb[k * 3..k * 3 + 3];
                u32::from_ne_bytes([c[0].min(a), c[1].min(a), c[2].min(a), a])
            };
        }
    }))
}
