//! The colour spaces the Blend tool mixes in (`MixSpace`): a pixel converted to a premultiplied
//! working colour and back, and how two working colours mix (`MixSpace::mix`). Moving paint
//! between brush and canvas is a mix; spreading it over neighbouring pixels (sampling, blurring)
//! is a plain weighted average of working colours. Pure and GTK-free; the GPU kernels mirror it
//! (`gpu_wet`).

use std::sync::OnceLock;

/// The space the Blend tool mixes colours in. An average of sRGB values is a different colour
/// from a mix of lights or of paints:
///   * `Standard`: a weighted average of the stored values, like most painting apps. Mid-tones
///     come out a little dark and grey.
///   * `Light`: a weighted average in linear light, as a camera would see two lights merge. Red +
///     blue gives a vivid magenta; blends are brighter.
///   * `Paint`: as paint mixes (Kubelka-Munk, `pigment`): blue + yellow gives green, red + blue a
///     dark purple, white makes pastels and dark paints tint strongly.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MixSpace {
    #[default]
    Standard,
    Light,
    Paint,
}

static TO_LINEAR: OnceLock<Vec<f32>> = OnceLock::new();
static TO_SRGB: OnceLock<Vec<f32>> = OnceLock::new();

/// Linear interpolation in a table that samples 0..=1 evenly.
#[inline]
fn table(t: &[f32], v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0) * (t.len() - 1) as f32;
    let i = (x as usize).min(t.len() - 2);
    let f = x - i as f32;
    t[i] + (t[i + 1] - t[i]) * f
}

fn srgb_to_linear(v: f32) -> f32 {
    let t = TO_LINEAR.get_or_init(|| {
        (0..=1024)
            .map(|i| {
                let c = i as f32 / 1024.0;
                if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
            })
            .collect()
    });
    table(t, v)
}

fn linear_to_srgb(v: f32) -> f32 {
    let t = TO_SRGB.get_or_init(|| {
        (0..=4096)
            .map(|i| {
                let c = i as f32 / 4096.0;
                if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
            })
            .collect()
    });
    table(t, v)
}

impl MixSpace {
    pub const ALL: [MixSpace; 3] = [MixSpace::Standard, MixSpace::Light, MixSpace::Paint];

    pub fn label(self) -> &'static str {
        match self {
            MixSpace::Standard => "Standard",
            MixSpace::Light => "Light",
            MixSpace::Paint => "Paint",
        }
    }

    pub fn tip(self) -> &'static str {
        match self {
            MixSpace::Standard => "Mixes the colours as stored, like most painting apps.",
            MixSpace::Light => "Mixes like light: vivid, bright blends (red + blue is a bright magenta).",
            MixSpace::Paint => "Mixes like paint: blue + yellow is green, white makes pastels.",
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            MixSpace::Standard => "standard",
            MixSpace::Light => "light",
            MixSpace::Paint => "paint",
        }
    }

    pub fn from_key(key: &str) -> Option<MixSpace> {
        MixSpace::ALL.iter().copied().find(|m| m.key() == key)
    }

    pub fn index(self) -> usize {
        MixSpace::ALL.iter().position(|&m| m == self).unwrap_or(0)
    }

    /// A pixel as the premultiplied working colour `[r, g, b, a]` (alpha 0..=1). Premultiplying
    /// the *transformed* colour makes a plain weighted average of working colours the correct
    /// alpha-weighted mix in this space.
    #[inline]
    pub fn to_work(self, px: u32) -> [f32; 4] {
        let [r, g, b, a] = px.to_ne_bytes();
        self.to_work_f([r as f32, g as f32, b as f32, a as f32])
    }

    /// `to_work` for a premultiplied pixel that is not a whole number of levels (0..=255 floats):
    /// a stored byte pixel plus the rounding error the Blend tool remembers for it.
    #[inline]
    pub fn to_work_f(self, p: [f32; 4]) -> [f32; 4] {
        let [r, g, b, a] = p;
        if self == MixSpace::Standard {
            let k = 1.0 / 255.0;
            return [r * k, g * k, b * k, a * k];
        }
        if a <= 0.0 {
            return [0.0; 4];
        }
        let af = a / 255.0;
        let inv = 1.0 / a;
        let f = |c: f32| {
            let straight = (c * inv).clamp(0.0, 1.0);
            srgb_to_linear(straight) * af
        };
        [f(r), f(g), f(b), af]
    }

    /// `c + (x - c) * t` for working colours, as this space mixes: a plain lerp, or for `Paint`
    /// a mix of paints (in linear light).
    #[inline]
    pub fn mix(self, c: [f32; 4], x: [f32; 4], t: f32) -> [f32; 4] {
        match self {
            MixSpace::Paint => super::pigment::mix_premul(c, x, t),
            _ => std::array::from_fn(|k| c[k] + (x[k] - c[k]) * t),
        }
    }

    /// The working colour back as a premultiplied pixel on the 0..=255 scale (not yet rounded).
    #[inline]
    #[allow(clippy::wrong_self_convention)] // the inverse of `to_work`, on the mix space
    pub fn from_work(self, w: [f32; 4]) -> [f32; 4] {
        let a = w[3].clamp(0.0, 1.0);
        if self == MixSpace::Standard {
            let top = a * 255.0;
            return [(w[0] * 255.0).clamp(0.0, top), (w[1] * 255.0).clamp(0.0, top), (w[2] * 255.0).clamp(0.0, top), top];
        }
        if a <= 1e-6 {
            return [0.0; 4];
        }
        let inv = 1.0 / a;
        let top = a * 255.0;
        let f = |c: f32| {
            let v = c * inv;
            linear_to_srgb(v) * top
        };
        [f(w[0]), f(w[1]), f(w[2]), top]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn px(r: u8, g: u8, b: u8, a: u8) -> u32 {
        u32::from_ne_bytes([r, g, b, a])
    }

    #[test]
    fn to_work_f_agrees_with_to_work_on_whole_levels() {
        for space in MixSpace::ALL {
            let p = px(200, 90, 30, 220);
            assert_eq!(space.to_work(p), space.to_work_f([200.0, 90.0, 30.0, 220.0]));
        }
    }

    #[test]
    fn mix_spaces_round_trip_every_pixel_value() {
        for space in MixSpace::ALL {
            for a in [255u8, 200, 128, 40, 3] {
                for c in (0..=a).step_by(1) {
                    let p = px(c, a - c / 2, c / 3, a);
                    let back = space.from_work(space.to_work(p));
                    let want = p.to_ne_bytes();
                    for i in 0..4 {
                        assert!(
                            (back[i] - want[i] as f32).abs() < 0.6,
                            "{space:?} {want:?}: channel {i} came back as {}",
                            back[i]
                        );
                    }
                }
            }
            assert_eq!(space.from_work(space.to_work(0)), [0.0; 4]);
        }
    }

    #[test]
    fn mixing_spaces_give_their_different_greys_and_greens() {
        let blue = px(30, 70, 215, 255);
        let yellow = px(240, 205, 30, 255);
        let mid = |space: MixSpace| space.from_work(space.mix(space.to_work(blue), space.to_work(yellow), 0.5));
        let standard = mid(MixSpace::Standard);
        let light = mid(MixSpace::Light);
        let paint = mid(MixSpace::Paint);
        assert!((standard[1] - 137.5).abs() < 0.6);
        assert!(light[1] > standard[1] + 12.0, "light mixes brighter: {light:?} vs {standard:?}");
        assert!(paint[1] > paint[0] && paint[1] > paint[2], "pigment mix of blue and yellow is green: {paint:?}");
        assert!(paint[1] < standard[1], "and darker");
    }

    #[test]
    fn mixing_in_any_space_weighs_by_alpha() {
        // Half of a fully opaque red and half of nothing is a half-opaque, still pure, red.
        let red = px(255, 0, 0, 255);
        for space in MixSpace::ALL {
            let (a, b) = (space.to_work(red), space.to_work(0));
            let m = space.from_work(space.mix(a, b, 0.5));
            assert!((m[3] - 127.5).abs() < 0.5 && (m[0] - 127.5).abs() < 1.0, "{space:?}: {m:?}");
        }
    }

    #[test]
    fn space_keys_round_trip() {
        for space in MixSpace::ALL {
            assert_eq!(MixSpace::from_key(space.key()), Some(space));
        }
    }
}
