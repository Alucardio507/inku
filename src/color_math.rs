//! UI-independent colour conversion routines shared by the document engine and colour picker.
//!
//! This module deliberately has no GTK/Cairo dependencies so pixel operations can use perceptual
//! colour transforms without pulling presentation code into the document engine.

use std::f64::consts::PI;

pub type Rgb = (u8, u8, u8);

/// Maximum chroma shown by the OKLCH controls; the sRGB gamut tops out near 0.32.
pub const CMAX: f64 = 0.33;

fn to8(x: f64) -> u8 {
    (x.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Hue 0..1 (wraps), saturation 0..1, value 0..1.
pub fn hsv_to_rgb(h: f64, s: f64, v: f64) -> Rgb {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor();
    let f = h - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match i as i32 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    (to8(r), to8(g), to8(b))
}

pub fn rgb_to_hsv((r, g, b): Rgb) -> (f64, f64, f64) {
    let (r, g, b) = (r as f64 / 255.0, g as f64 / 255.0, b as f64 / 255.0);
    let max = r.max(g).max(b);
    let d = max - r.min(g).min(b);
    let sixths = if d == 0.0 {
        0.0
    } else if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    (sixths / 6.0, if max == 0.0 { 0.0 } else { d / max }, max)
}

fn srgb_to_linear(u: f64) -> f64 {
    if u <= 0.04045 { u / 12.92 } else { ((u + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(l: f64) -> f64 {
    if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

/// sRGB -> (lightness 0..1, chroma, hue in turns).
pub fn rgb_to_oklch((r, g, b): Rgb) -> (f64, f64, f64) {
    let (r, g, b) = (srgb_to_linear(r as f64 / 255.0), srgb_to_linear(g as f64 / 255.0), srgb_to_linear(b as f64 / 255.0));
    let l = (0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b).cbrt();
    let m = (0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b).cbrt();
    let s = (0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b).cbrt();
    let lightness = 0.210_454_255_3 * l + 0.793_617_785_0 * m - 0.004_072_046_8 * s;
    let a = 1.977_998_495_1 * l - 2.428_592_205_0 * m + 0.450_593_709_9 * s;
    let bb = 0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766_0 * s;
    (lightness, a.hypot(bb), bb.atan2(a).rem_euclid(2.0 * PI) / (2.0 * PI))
}

/// OKLCH -> linear sRGB, not clamped (a channel outside 0..1 means the colour is out of gamut).
pub(crate) fn oklch_to_linear(l: f64, c: f64, h: f64) -> (f64, f64, f64) {
    oklab_to_linear(l, c * (h * 2.0 * PI).cos(), c * (h * 2.0 * PI).sin())
}

/// OKLab -> linear sRGB, not clamped.
pub(crate) fn oklab_to_linear(l: f64, a: f64, b: f64) -> (f64, f64, f64) {
    let l_ = l + 0.396_337_777_4 * a + 0.215_803_757_3 * b;
    let m_ = l - 0.105_561_345_8 * a - 0.063_854_172_8 * b;
    let s_ = l - 0.089_484_177_5 * a - 1.291_485_548_0 * b;
    let (l3, m3, s3) = (l_ * l_ * l_, m_ * m_ * m_, s_ * s_ * s_);
    (
        4.076_741_662_1 * l3 - 3.307_711_591_3 * m3 + 0.230_969_929_2 * s3,
        -1.268_438_004_6 * l3 + 2.609_757_401_1 * m3 - 0.341_319_396_5 * s3,
        -0.004_196_086_3 * l3 - 0.703_418_614_7 * m3 + 1.707_614_701_0 * s3,
    )
}

/// Is a linear colour inside the sRGB cube (give or take rounding)?
pub(crate) fn in_gamut((r, g, b): (f64, f64, f64)) -> bool {
    const EPS: f64 = 2e-4;
    [r, g, b].iter().all(|v| (-EPS..=1.0 + EPS).contains(v))
}

pub(crate) fn linear_to_rgb8((r, g, b): (f64, f64, f64)) -> Rgb {
    let enc = |v: f64| to8(linear_to_srgb(v.clamp(0.0, 1.0)));
    (enc(r), enc(g), enc(b))
}

/// OKLCH -> sRGB; a colour outside the gamut is clipped channel by channel (callers that care
/// bring the chroma into the gamut first: see `max_chroma`).
pub fn oklch_to_rgb(l: f64, c: f64, h: f64) -> Rgb {
    linear_to_rgb8(oklch_to_linear(l, c, h))
}

/// The most chroma (up to `CMAX`) that lightness `l` and hue `h` can have inside sRGB.
pub fn max_chroma(l: f64, h: f64) -> f64 {
    if in_gamut(oklch_to_linear(l, CMAX, h)) {
        return CMAX;
    }
    let (mut lo, mut hi) = (0.0, CMAX);
    for _ in 0..18 {
        let mid = 0.5 * (lo + hi);
        if in_gamut(oklch_to_linear(l, mid, h)) { lo = mid } else { hi = mid }
    }
    lo
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_space_roundtrips_remain_stable() {
        for rgb in [(0, 0, 0), (255, 255, 255), (255, 0, 0), (0, 255, 0), (0, 0, 255), (27, 128, 203)] {
            let (l, c, h) = rgb_to_oklch(rgb);
            assert_eq!(oklch_to_rgb(l, c, h), rgb);
        }
        assert_eq!(hsv_to_rgb(0.0, 1.0, 1.0), (255, 0, 0));
        assert_eq!(rgb_to_hsv((255, 0, 0)).0, 0.0);
    }
}
