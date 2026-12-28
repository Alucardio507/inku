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

fn srgb_to_linear(u: f64) -> f64 {
    if u <= 0.04045 { u / 12.92 } else { ((u + 0.055) / 1.055).powf(2.4) }
}

fn linear_to_srgb(l: f64) -> f64 {
    if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

/// The sRGB transfer curve in f32 for the pixel kernels: an encoded value (0..1) to linear light.
#[inline]
pub fn srgb_to_linear_f32(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

/// The inverse of `srgb_to_linear_f32`: linear light (0..1) to the encoded value.
#[inline]
pub fn linear_to_srgb_f32(l: f32) -> f32 {
    if l <= 0.003_130_8 { l * 12.92 } else { 1.055 * l.powf(1.0 / 2.4) - 0.055 }
}

/// Linear sRGB to OKLab (f32, the pixel kernels').
pub fn lin_to_oklab(c: [f32; 3]) -> [f32; 3] {
    let l = (0.412_221_47 * c[0] + 0.536_332_54 * c[1] + 0.051_445_995 * c[2]).cbrt();
    let m = (0.211_903_5 * c[0] + 0.680_699_5 * c[1] + 0.107_396_96 * c[2]).cbrt();
    let s = (0.088_302_46 * c[0] + 0.281_718_85 * c[1] + 0.629_978_7 * c[2]).cbrt();
    [
        0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    ]
}

/// OKLab to linear sRGB, not clamped.
pub fn oklab_to_lin(c: [f32; 3]) -> [f32; 3] {
    let l = c[0] + 0.396_337_78 * c[1] + 0.215_803_76 * c[2];
    let m = c[0] - 0.105_561_346 * c[1] - 0.063_854_17 * c[2];
    let s = c[0] - 0.089_484_18 * c[1] - 1.291_485_5 * c[2];
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_93 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ]
}

/// OKLab -> sRGB-encoded 0..1 (clamped).
pub fn oklab_to_srgb(lab: [f32; 3]) -> [f32; 3] {
    oklab_to_lin(lab).map(|c| linear_to_srgb_f32(c.clamp(0.0, 1.0)))
}

/// What the living background is made of, and the interface's colours come from (OKLab): its ground, the ink for all that is set, and a second one for `lit` where the first has no colour.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    pub ground: [f32; 3],
    pub inks: [[f32; 3]; 2],
}

/// An sRGB colour as OKLab.
pub fn oklab_u8(c: [u8; 3]) -> [f32; 3] {
    lin_to_oklab(c.map(|v| srgb_to_linear_f32(v as f32 / 255.0)))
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
pub fn oklch_to_linear(l: f64, c: f64, h: f64) -> (f64, f64, f64) {
    oklab_to_linear(l, c * (h * 2.0 * PI).cos(), c * (h * 2.0 * PI).sin())
}

/// OKLab -> linear sRGB, not clamped.
pub fn oklab_to_linear(l: f64, a: f64, b: f64) -> (f64, f64, f64) {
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
pub fn in_gamut((r, g, b): (f64, f64, f64)) -> bool {
    const EPS: f64 = 2e-4;
    [r, g, b].iter().all(|v| (-EPS..=1.0 + EPS).contains(v))
}

pub fn linear_to_rgb8((r, g, b): (f64, f64, f64)) -> Rgb {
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
    }
}
