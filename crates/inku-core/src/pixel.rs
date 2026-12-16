//! The pixel as the document stores it: premultiplied RGBA bytes packed in a native-endian
//! `u32` (`pixel`), and ink (`Ink`): a pixel at some strength, and what painting it leaves.

/// Premultiplied RGBA pixel as stored in tiles (byte order R,G,B,A in memory,
/// whatever the CPU endianness, which is what GDK's R8G8B8A8_PREMULTIPLIED expects).
pub const fn pixel(r: u8, g: u8, b: u8, a: u8) -> u32 {
    u32::from_ne_bytes([r, g, b, a])
}

/// What a brush writes: a premultiplied pixel at some strength. Fully strong (`alpha` 255)
/// replaces what is under it; weaker mixes with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ink {
    pub pixel: u32,
    pub alpha: u8,
    /// Set the opacity directly (see `BrushOpts::direct`) instead of mixing with what is there.
    pub set: bool,
}

impl Ink {
    pub const fn solid(pixel: u32) -> Self {
        Ink { pixel, alpha: 255, set: false }
    }

    pub fn is_solid(self) -> bool {
        self.alpha == 255
    }

    /// The pixel that painting this ink over `under` leaves. The eraser's ink is the blank
    /// pixel 0, so "weak eraser" fades what is under it towards paper by the same formula.
    #[inline]
    pub fn over(self, under: u32) -> u32 {
        if self.alpha == 255 {
            self.pixel
        } else if self.set {
            self.set_over(under)
        } else {
            mix(under, self.pixel, self.alpha as u32)
        }
    }

    /// Direct opacity: a colour replaces what is under it, at exactly this strength (painting
    /// over paint does not pile up); the eraser leaves at most `255 - alpha` of the opacity
    /// (erasing again with the same strength takes no more away).
    fn set_over(self, under: u32) -> u32 {
        if self.pixel != 0 {
            return mix(0, self.pixel, self.alpha as u32);
        }
        let cap = 255 - self.alpha as u32;
        let [r, g, b, a] = under.to_ne_bytes();
        if a as u32 <= cap {
            return under;
        }
        let scale = |c: u8| ((c as u32 * cap + a as u32 / 2) / a as u32) as u8;
        u32::from_ne_bytes([scale(r), scale(g), scale(b), cap as u8])
    }
}

impl From<u32> for Ink {
    fn from(pixel: u32) -> Ink {
        Ink::solid(pixel)
    }
}

/// `(d * (255 - a) + s * a) / 255`, rounded, on all four bytes of a pixel at once (two bytes
/// per 32-bit lane, so no byte can carry into its neighbour). Exhaustively checked in the tests.
#[inline]
fn mix(d: u32, s: u32, a: u32) -> u32 {
    const LANES: u32 = 0x00FF_00FF;
    const HALF: u32 = 0x0080_0080;
    #[inline]
    fn div255(x: u32) -> u32 {
        let t = x + HALF;
        ((t + ((t >> 8) & LANES)) >> 8) & LANES
    }
    let ia = 255 - a;
    let rb = div255((d & LANES) * ia + (s & LANES) * a);
    let ga = div255(((d >> 8) & LANES) * ia + ((s >> 8) & LANES) * a);
    rb | (ga << 8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Direct opacity: paint replaces what is under it at exactly its strength (so a second
    /// coat changes nothing), and the eraser never leaves less opacity than `255 - alpha`.
    #[test]
    fn direct_opacity_sets_instead_of_piling_up() {
        let ink = pixel(20, 40, 60, 255);
        let pen = Ink { pixel: ink, alpha: 128, set: true };
        let once = pen.over(0);
        assert_eq!(pen.over(once), once);
        assert_eq!(pen.over(ink), once, "over solid paint it sets, it does not mix");
        assert_eq!(once.to_ne_bytes()[3], 128);
        let eraser = Ink { pixel: 0, alpha: 128, set: true };
        let erased = eraser.over(ink);
        assert_eq!(erased.to_ne_bytes()[3], 127);
        assert_eq!(eraser.over(erased), erased);
        // The cap is 255 - 128 = 127: a pixel at opacity 100 is already fainter, so it is untouched.
        let faint = Ink { pixel: ink, alpha: 100, set: true }.over(0);
        assert_eq!(faint.to_ne_bytes()[3], 100);
        assert_eq!(eraser.over(faint), faint, "already fainter than the cap: untouched");
        let [r, g, b, a] = erased.to_ne_bytes();
        assert!(r <= a && g <= a && b <= a, "still a valid premultiplied pixel");
    }

    /// The packed blend equals the plain per-byte formula, for every byte value, every opacity,
    /// and with different values in all four bytes (so a byte leaking into its neighbour fails).
    #[test]
    fn mix_matches_the_plain_formula_everywhere() {
        let exact = |d: u32, s: u32, a: u32| (d * (255 - a) + s * a + 127) / 255;
        for a in 0..=255u32 {
            for d in 0..=255u32 {
                for s in 0..=255u32 {
                    let dd = u32::from_ne_bytes([d as u8, s as u8, d as u8, s as u8]);
                    let ss = u32::from_ne_bytes([s as u8, d as u8, s as u8, d as u8]);
                    let got = mix(dd, ss, a).to_ne_bytes();
                    let want = [exact(d, s, a), exact(s, d, a), exact(d, s, a), exact(s, d, a)];
                    assert_eq!(got.map(u32::from), want, "d={d} s={s} a={a}");
                }
            }
        }
    }

    #[test]
    fn ink_strength_extremes() {
        let ink = pixel(18, 18, 20, 255);
        let under = pixel(200, 100, 50, 255);
        assert_eq!(Ink::solid(ink).over(under), ink);
        assert_eq!(Ink { pixel: ink, alpha: 0, set: false }.over(under), under);
        // Half-strength ink over blank paper is half-covered paper (premultiplied).
        let half = Ink { pixel: ink, alpha: 128, set: false }.over(0).to_ne_bytes();
        assert_eq!(half[3], 128);
        // Half-strength eraser over solid ink halves its coverage.
        let eased = Ink { pixel: 0, alpha: 128, set: false }.over(ink).to_ne_bytes();
        assert_eq!(eased[3], 127);
    }
}
