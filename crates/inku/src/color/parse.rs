//! Colours as text: parsing what is typed or pasted (`#RRGGBB`, `oklch(L C H)`) and
//! writing a colour back out.

use super::*;

/// What a colour field's text means.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Parsed {
    Rgb(Rgb),
    /// Lightness, chroma, hue in turns, as written (not yet brought into the gamut).
    Oklch(f64, f64, f64),
}

/// `#RGB`, `#RRGGBB` (with or without the `#`; an alpha part is ignored) or an OKLCH colour in
/// CSS notation: `oklch(0.7 0.15 150)`, `oklch(70% 0.15 150deg)`, with commas or a `/ alpha`
/// part if you like, or just the three numbers `0.7 0.15 150`. None if it is neither.
pub fn parse_color(text: &str) -> Option<Parsed> {
    let t = text.trim().to_ascii_lowercase();
    if t.starts_with("oklch") || t.contains(|c: char| c.is_whitespace() || c == ',') {
        parse_oklch(&t)
    } else {
        parse_hex(&t)
    }
}

pub(super) fn parse_hex(t: &str) -> Option<Parsed> {
    let d = t.strip_prefix('#').unwrap_or(t);
    if !d.chars().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let byte = |s: &str| u8::from_str_radix(s, 16).ok();
    match d.len() {
        3 => {
            let nib = |i: usize| byte(&d[i..i + 1]).map(|n| n * 17);
            Some(Parsed::Rgb((nib(0)?, nib(1)?, nib(2)?)))
        }
        6 | 8 => Some(Parsed::Rgb((byte(&d[0..2])?, byte(&d[2..4])?, byte(&d[4..6])?))),
        _ => None,
    }
}

pub(super) fn parse_oklch(t: &str) -> Option<Parsed> {
    let s = t.trim();
    let s = s.strip_prefix("oklch").unwrap_or(s).trim_start();
    let s = s.strip_prefix('(').unwrap_or(s);
    let s = s.split(')').next()?; // anything after the closing bracket is ignored
    let s = s.split('/').next()?; // and so is an alpha part
    let parts: Vec<&str> = s.split(|c: char| c.is_whitespace() || c == ',').filter(|p| !p.is_empty()).collect();
    if parts.len() != 3 {
        return None;
    }
    let number = |p: &str| if p == "none" { Some(0.0) } else { p.parse::<f64>().ok().filter(|v| v.is_finite()) };
    let l = match parts[0].strip_suffix('%') {
        Some(n) => number(n)? / 100.0,
        None => number(parts[0])?,
    };
    let c = match parts[1].strip_suffix('%') {
        Some(n) => number(n)? / 100.0 * 0.4, // 100% is a chroma of 0.4, as in CSS
        None => number(parts[1])?,
    };
    // Hue: degrees by default. ("grad" before "rad": the one ends with the other.)
    let h = [("deg", 1.0), ("grad", 0.9), ("rad", 180.0 / PI), ("turn", 360.0)]
        .iter()
        .find_map(|(suffix, to_deg)| parts[2].strip_suffix(suffix).map(|n| number(n).map(|v| v * to_deg)))
        .unwrap_or_else(|| number(parts[2]))?;
    Some(Parsed::Oklch(l, c.max(0.0), h.rem_euclid(360.0) / 360.0))
}

pub(super) fn format_oklch(l: f64, c: f64, h: f64) -> String {
    format!("oklch({:.3} {:.3} {:.1})", l, c, h * 360.0)
}

/// `#RRGGBB`.
pub(super) fn hex((r, g, b): Rgb) -> String {
    format!("#{r:02X}{g:02X}{b:02X}")
}
