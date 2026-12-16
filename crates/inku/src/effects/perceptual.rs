//! The colour effects worked in OKLab / OKLCH, on the GPU only (`gpu_fx/colour.wgsl`): Hue /
//! saturation (perceptual, classic HSL or colourise, with vibrance), Selective colour, Colour
//! balance (white balance and tints by tone), Levels (by hand or auto), Gradient map (up to five
//! colours, blended evenly) and Black & white (by hue filters, with toning). A hue turn keeps the
//! brightness the eye sees, and a colour pushed out of sRGB loses chroma rather than shifting hue.
//! Only their settings and the parts worked out once per run live here (tint colours as OKLab,
//! white balance gains, the auto levels range).

use super::*;
use inku_core::color_math::{linear_to_srgb_f32, srgb_to_linear_f32};

const GREY: [u8; 3] = [128, 128, 128];

pub const HUESAT: &[ParamDef] = &[
    choice("model", "Model", &["Perceptual (OKLCH)", "Classic (HSL)", "Colourise"], 0),
    shown_for(slider("hue", "Hue shift", -180.0, 180.0, 1.0, 0.0, "°"), "model", &[0, 1]),
    shown_for(colour("tint", "Colour", [214, 120, 60]), "model", &[2]),
    slider("saturation", "Saturation", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("vibrance", "Vibrance", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("lightness", "Lightness", -100.0, 100.0, 1.0, 0.0, "%"),
];

pub const SELECTIVE: &[ParamDef] = &[
    colour("target", "Colour to change", [220, 50, 40]),
    slider("range", "Hue range", 2.0, 180.0, 1.0, 25.0, "°"),
    slider("softness", "Softness", 0.0, 90.0, 1.0, 20.0, "°"),
    slider("hue", "Hue shift", -180.0, 180.0, 1.0, 0.0, "°"),
    slider("saturation", "Saturation", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("lightness", "Lightness", -100.0, 100.0, 1.0, 0.0, "%"),
    choice("rest", "Everything else", &["Stays as it is", "Turns grey"], 0),
    shown_for(slider("grey", "Grey amount", 0.0, 100.0, 1.0, 100.0, "%"), "rest", &[1]),
    toggle("mask", "Show what is picked", false),
];

pub const BALANCE: &[ParamDef] = &[
    slider("temperature", "Temperature", -100.0, 100.0, 1.0, 0.0, ""),
    slider("tint", "Green ↔ magenta", -100.0, 100.0, 1.0, 0.0, ""),
    colour("shadows", "Shadows tint", GREY),
    colour("mids", "Midtones tint", GREY),
    colour("lights", "Highlights tint", GREY),
    slider("strength", "Tint strength", 0.0, 200.0, 1.0, 100.0, "%"),
    slider("balance", "Shadows ↔ highlights", -100.0, 100.0, 1.0, 0.0, ""),
];

pub const LEVELS: &[ParamDef] = &[
    choice("channel", "Channel", &["Lightness", "RGB", "Red", "Green", "Blue"], 0),
    choice("range", "Input range", &["Set by hand", "Auto (stretch)"], 0),
    shown_for(slider("black", "Input black", 0.0, 100.0, 0.5, 0.0, "%"), "range", &[0]),
    shown_for(slider("white", "Input white", 0.0, 100.0, 0.5, 100.0, "%"), "range", &[0]),
    shown_for(slider("clip", "Ignore the extremes", 0.0, 5.0, 0.1, 0.5, "%"), "range", &[1]),
    slider("gamma", "Midtones", 0.1, 5.0, 0.01, 1.0, ""),
    slider("out_black", "Output black", 0.0, 100.0, 0.5, 0.0, "%"),
    slider("out_white", "Output white", 0.0, 100.0, 0.5, 100.0, "%"),
];

pub const GRADIENT: &[ParamDef] = &[
    choice("middle", "Colours between", &["None", "One", "Two", "Three"], 1),
    colour("shadows", "Darks", [26, 16, 51]),
    shown_for(colour("m1", "Between 1", [214, 69, 107]), "middle", &[1, 2, 3]),
    shown_for(colour("m2", "Between 2", [247, 146, 86]), "middle", &[2, 3]),
    shown_for(colour("m3", "Between 3", [250, 204, 120]), "middle", &[3]),
    colour("lights", "Lights", [255, 236, 190]),
    choice("space", "Blend in", &["OKLab (even)", "OKLCH (around the hues)", "sRGB (classic)"], 0),
    choice("by", "Map by", &["Lightness (OKLab)", "Luma"], 0),
    slider("shift", "Shift", -100.0, 100.0, 1.0, 0.0, "%"),
    toggle("reverse", "Reverse", false),
    toggle("keep", "Keep the lightness", false),
    slider("amount", "Amount", 0.0, 100.0, 1.0, 100.0, "%"),
];

pub const MONO: &[ParamDef] = &[
    slider("reds", "Reds", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("yellows", "Yellows", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("greens", "Greens", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("cyans", "Cyans", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("blues", "Blues", -100.0, 100.0, 1.0, 0.0, "%"),
    slider("magentas", "Magentas", -100.0, 100.0, 1.0, 0.0, "%"),
    colour("tone", "Toning colour", [150, 100, 60]),
    slider("toning", "Toning", 0.0, 100.0, 1.0, 0.0, "%"),
    slider("amount", "Amount", 0.0, 100.0, 1.0, 100.0, "%"),
];

/// Linear sRGB to OKLab (f32, `color_math`'s matrices).
pub(crate) fn lin_to_oklab(c: [f32; 3]) -> [f32; 3] {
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
pub(crate) fn oklab_to_lin(c: [f32; 3]) -> [f32; 3] {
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

/// An sRGB colour as OKLab.
pub(crate) fn oklab_u8(c: [u8; 3]) -> [f32; 3] {
    lin_to_oklab(c.map(|v| srgb_to_linear_f32(v as f32 / 255.0)))
}

/// An OKLab colour back to sRGB bytes (clipped).
pub(crate) fn oklab_to_u8(c: [f32; 3]) -> [u8; 3] {
    oklab_to_lin(c).map(|v| (linear_to_srgb_f32(v.clamp(0.0, 1.0)) * 255.0).round() as u8)
}

/// The OKLCH hue of an sRGB colour, in radians.
pub(crate) fn hue_of(c: [u8; 3]) -> f32 {
    let lab = oklab_u8(c);
    lab[2].atan2(lab[1])
}

/// Colour balance's white balance: gains on linear sRGB that warm (temperature > 0) or cool
/// the picture, and turn it magenta (tint > 0) or green, at the same luminance.
pub(crate) fn white_balance(temperature: f64, tint: f64) -> [f32; 3] {
    let white = oklab_to_lin([1.0, (tint / 100.0) as f32 * 0.05, (temperature / 100.0) as f32 * 0.08]);
    let luminance = 0.2126 * white[0] + 0.7152 * white[1] + 0.0722 * white[2];
    white.map(|v| (v / luminance).max(0.0))
}

/// Levels' input black and white per channel (0..1; lightness uses the first) found in the
/// picture: `clip` (%) of its opaque-ish pixels are let go at each end.
pub(crate) fn auto_levels(px: &[u32], lightness: bool, clip: f64) -> ([f32; 3], [f32; 3]) {
    let stride = (px.len() / 65_536).max(1);
    let mut hist = [[0u32; 256]; 3];
    let mut total = 0u32;
    for &p in px.iter().step_by(stride) {
        let s = straight(p);
        if s[3] < 8 {
            continue;
        }
        total += 1;
        if lightness {
            let lab = lin_to_oklab([0, 1, 2].map(|k| srgb_to_linear_f32(s[k] as f32 / 255.0)));
            hist[0][(lab[0].clamp(0.0, 1.0) * 255.0).round() as usize] += 1;
        } else {
            for k in 0..3 {
                hist[k][s[k] as usize] += 1;
            }
        }
    }
    let (mut lo, mut hi) = ([0.0f32; 3], [1.0f32; 3]);
    if total == 0 {
        return (lo, hi);
    }
    let cut = (total as f64 * clip / 100.0) as u32;
    for k in 0..if lightness { 1 } else { 3 } {
        let mut seen = 0;
        let mut a = 0;
        while a < 255 && seen + hist[k][a] <= cut {
            seen += hist[k][a];
            a += 1;
        }
        seen = 0;
        let mut b = 255;
        while b > 0 && seen + hist[k][b] <= cut {
            seen += hist[k][b];
            b -= 1;
        }
        if b > a {
            (lo[k], hi[k]) = (a as f32 / 255.0, b as f32 / 255.0);
        }
    }
    (lo, hi)
}
