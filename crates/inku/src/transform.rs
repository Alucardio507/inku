//! The transform tool (Ctrl+T): move and scale the selection, or the whole drawing.
//!
//! How it works
//!   * Ctrl+T *lifts* the selected pixels (or, with no selection, everything drawn) off the
//!     canvas into a floating bitmap (`doc::Lifted`). The canvas shows the hole they left, and the
//!     bitmap is drawn over it as one GPU texture, so moving and scaling it costs nothing.
//!   * The bitmap's place is an `Xf`: a whole-pixel rectangle, mirror flags and a rotation angle.
//!     Dragging inside moves it; the box handles scale it in its local axes; the stem above the
//!     top edge rotates it around its centre (Shift snaps rotation to 15-degree increments).
//!     Dragging a scale handle past the opposite side mirrors the picture.
//!   * Every time the pen or mouse lets go, the rectangle is saved as a step. Undo / redo walk
//!     those steps while the tool is active (`Transform::undo`).
//!   * Enter applies: the bitmap is resampled with nearest neighbour into the canvas (`doc.rs`),
//!     and the selection outline is carried to the new place. The whole session is ONE step of
//!     the document's history. Escape throws everything away and the canvas is exactly as it was.
//!   * With several layers picked (Ctrl+click in the layer list), each is lifted in the same
//!     rectangle (`LayerStack::lift_picked`): one box moves them all, the floating picture is
//!     their composite, and Enter puts each back on its own layer, still one step.
//!
//! Everything in here is plain data and arithmetic (no drawing), so it is unit tested below.

use inku_doc::{as_bytes, select::Selection, Lifted, Source};
use std::cell::OnceCell;
use std::sync::Arc;
use gtk4::{gdk, glib, prelude::*};

pub use inku_core::geometry::{Drag, Handle, Hit, Xf};

/// Pixels a texture shares: no copy of them is made for it.
struct SharedPixels(Arc<Vec<u32>>);

impl AsRef<[u8]> for SharedPixels {
    fn as_ref(&self) -> &[u8] {
        as_bytes(&self.0)
    }
}

/// The tool's session: what floats, where it is, and the steps for undo / redo.
pub struct Transform {
    /// The selected layer's lift (it carries the selection's outline).
    pub src: Lifted,
    /// With several layers picked, the other picked layers' lifts (by layer id; same rectangle,
    /// same box) and the layer to select again afterwards (see `LayerStack::lift_picked`).
    pub others: Vec<(u64, Lifted)>,
    pub restore: Option<u64>,
    /// A paste made a new layer for itself: cancelling takes that layer away again.
    pub made_layer: bool,
    /// The picked-up pixels as one texture (made once; moving and scaling only change how it is drawn).
    pub tex: gdk::Texture,
    /// `glib::monotonic_time` when the session began (the info panel fades in from here).
    pub born: i64,
    pub xf: Xf,
    start: Xf,
    /// Saved positions; `steps[at]` is the one on show (when not mid-drag). Index 0 = the start.
    steps: Vec<Xf>,
    at: usize,
    /// See `outline`.
    outline: OnceCell<Selection>,
    pub drag: Option<Drag>,
    pub hover: Hit,
}

/// The floating picture is shown from a texture no wider or taller than this. A bigger lift (a
/// whole 16k layer) is box-reduced by a whole factor for display only: GPUs limit texture size,
/// and a 1 GB upload is pointless when the screen shows a fraction of it. The full-resolution
/// pixels stay in `Lifted` and are what Enter applies.
const PREVIEW_MAX_SIDE: i32 = 8192;

/// `pix` (w x h, premultiplied RGBA bytes) averaged in `f` x `f` blocks (at most 16), on all cores.
fn box_reduce(pix: &[u32], w: usize, h: usize, f: usize) -> (Vec<u32>, usize, usize) {
    const TWO: u32 = 0x00ff_00ff; // two of a pixel's channels, with room above each to add up
    let (ow, oh) = (w.div_ceil(f), h.div_ceil(f));
    // The average of `n` pixels whose channels add up to `lo` (first and third) and `hi`.
    let average = |lo: u32, hi: u32, n: u32| {
        let of = |two: u32| (((two & 0xffff) + n / 2) / n) | ((((two >> 16) + n / 2) / n) << 16);
        of(lo) | (of(hi) << 8)
    };
    let mut out = vec![0u32; ow * oh];
    inku_core::compute::par_chunks(&mut out, ow, |oy, row| {
        let lines: Vec<&[u32]> = pix[oy * f * w..((oy * f + f).min(h)) * w].chunks_exact(w).collect();
        let mut done = 0;
        // (Halved, the usual case, as whole pixels at once: four times as fast.)
        if let (2, [a, b]) = (f, &lines[..]) {
            for ((o, a), b) in row.iter_mut().zip(a.as_chunks::<2>().0).zip(b.as_chunks::<2>().0) {
                let sum = |shift: u32| ((a[0] >> shift) & TWO) + ((a[1] >> shift) & TWO) + ((b[0] >> shift) & TWO) + ((b[1] >> shift) & TWO) + 0x0002_0002;
                *o = ((sum(0) >> 2) & TWO) | (((sum(8) >> 2) & TWO) << 8);
            }
            done = w / 2;
        }
        for (ox, o) in row.iter_mut().enumerate().skip(done) {
            let (x0, x1) = (ox * f, (ox * f + f).min(w));
            let (mut lo, mut hi) = (0, 0);
            for &p in lines.iter().flat_map(|line| &line[x0..x1]) {
                lo += p & TWO;
                hi += (p >> 8) & TWO;
            }
            *o = average(lo, hi, (lines.len() * (x1 - x0)) as u32);
        }
    });
    (out, ow, oh)
}

/// `w` x `h` premultiplied pixels as a texture.
pub fn pixels_texture(pix: Arc<Vec<u32>>, w: i32, h: i32) -> gdk::Texture {
    let bytes = glib::Bytes::from_owned(SharedPixels(pix));
    gdk::MemoryTexture::new(w, h, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, w as usize * 4).upcast()
}

impl Transform {
    pub fn new(src: Lifted) -> Self {
        Self::with_layers(src, Vec::new(), None, None)
    }

    /// A transform that starts with the picture at `xf` instead of where it was lifted from
    /// (a picture from outside, fitted into the canvas). That place is the start: undo goes
    /// back to it, not to the picture's own size.
    pub fn placed(src: Lifted, xf: Xf) -> Self {
        let mut t = Self::new(src);
        t.xf = xf;
        t.start = xf;
        t.steps = vec![xf];
        t
    }

    /// A transform of several layers' lifts at once, shown as `picture` (their composite; the
    /// lifts are what is applied). See `LayerStack::lift_picked`.
    pub fn with_layers(src: Lifted, others: Vec<(u64, Lifted)>, restore: Option<u64>, picture: Option<Vec<u32>>) -> Self {
        let _part = inku_diag::part("transform: picture to show");
        let (w, h) = src.size();
        let shown = picture.map_or_else(|| src.pix.clone(), Arc::new);
        let tex = if w.max(h) > PREVIEW_MAX_SIDE {
            let f = (w.max(h) as usize).div_ceil(PREVIEW_MAX_SIDE as usize);
            let (small, ow, oh) = box_reduce(&shown, w as usize, h as usize, f);
            pixels_texture(Arc::new(small), ow as i32, oh as i32)
        } else {
            pixels_texture(shown, w, h)
        };
        let xf = Xf::of_bounds(src.bounds);
        Transform { src, others, restore, made_layer: false, tex, born: glib::monotonic_time(), xf, start: xf, steps: vec![xf], at: 0, outline: OnceCell::new(), drag: None, hover: Hit::Body }
    }

    /// The selection that floats, in the space of the picked-up area (`shapes`: `src`'s).
    pub fn outline(&self, shapes: &[Vec<(f32, f32)>]) -> &Selection {
        self.outline.get_or_init(|| {
            let ((w, h), (ox, oy)) = (self.src.size(), (self.src.bounds.x0 as f32, self.src.bounds.y0 as f32));
            let mut local = Selection::new(w, h);
            for poly in shapes {
                local.add_polygon(&poly.iter().map(|&(x, y)| (x - ox, y - oy)).collect::<Vec<_>>());
            }
            local
        })
    }

    /// Where the picture was when the session began.
    pub fn start(&self) -> Xf {
        self.start
    }

    /// Nothing changed since the start, so applying would do nothing. (Never true for a paste:
    /// that always has something to apply.)
    pub fn is_noop(&self) -> bool {
        self.xf == self.start && self.src.what != Source::Paste
    }

    /// The pen / mouse let go: remember where the picture is now (if it is somewhere new).
    /// Anything that could be redone is forgotten, as in any history.
    pub fn checkpoint(&mut self) {
        if self.steps[self.at] == self.xf {
            return;
        }
        self.steps.truncate(self.at + 1);
        self.steps.push(self.xf);
        self.at += 1;
    }

    /// Is there a saved position left to go back to?
    pub fn can_undo(&self) -> bool {
        self.at > 0
    }

    /// One saved position back. False at the start.
    pub fn undo(&mut self) -> bool {
        if self.at == 0 {
            return false;
        }
        self.at -= 1;
        self.xf = self.steps[self.at];
        true
    }

    pub fn redo(&mut self) -> bool {
        if self.at + 1 >= self.steps.len() {
            return false;
        }
        self.at += 1;
        self.xf = self.steps[self.at];
        true
    }

    /// The text of the information panel: just what changes while you work. Pango markup
    /// (no `&` or `<` of its own besides tags).
    pub fn hud(&self, free: bool) -> String {
        let (sw, sh) = self.src.size();
        let xf = self.xf;
        let pct = |a: i32, b: i32| (a as f64 * 100.0 / b.max(1) as f64).round() as i64;
        let (px, py) = (pct(xf.w(), sw), pct(xf.h(), sh));
        let scale = if px == py { format!("{px}%") } else { format!("{px}% × {py}%") };
        let what = match self.src.what {
            Source::Layer => "Layer",
            Source::All => "Everything",
            Source::Lasso(_) => "Selection",
            Source::Paste => "Pasted",
        };
        let mirrored = if xf.flip_x || xf.flip_y { "   ·   mirrored" } else { "" };
        let rotation = if xf.rotation_mdeg == 0 { String::new() } else { format!("   ·   {:.1}°", xf.angle_degrees()) };
        let theme = crate::theme::now();
        let (dim, accent) = (crate::theme::hex(theme.dim), crate::theme::hex(theme.accent));
        format!(
            "<b>Transform</b>  <span foreground=\"{dim}\">{what}</span>   <span foreground=\"{accent}\"><b>{mode}</b></span>\n\
             {w} × {h} px   ·   {scale}{rotation}{mirrored}\n\
             <span size=\"small\" foreground=\"{dim}\">Drag top arrow  rotate   Shift  free scale</span>",
            mode = if free { "Free" } else { "Uniform" },
            w = xf.w(),
            h = xf.h(),
            rotation = rotation,
        )
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    /// Every size of block, odd edges included, against each channel averaged by itself.
    #[test]
    fn a_reduced_picture_is_the_average_of_its_blocks() {
        let (w, h) = (37usize, 23usize);
        let pix: Vec<u32> = (0..(w * h) as u32).map(|i| i.wrapping_mul(0x9e37_79b9) ^ (i << 7)).collect();
        for f in [2, 3, 16] {
            let (small, ow, oh) = box_reduce(&pix, w, h, f);
            assert_eq!((ow, oh, small.len()), (w.div_ceil(f), h.div_ceil(f), ow * oh));
            for (i, got) in small.iter().enumerate() {
                let (ox, oy) = (i % ow, i / ow);
                let block: Vec<[u8; 4]> = (oy * f..(oy * f + f).min(h)).flat_map(|y| (ox * f..(ox * f + f).min(w)).map(move |x| y * w + x)).map(|i| pix[i].to_ne_bytes()).collect();
                let n = block.len() as u32;
                let wanted: [u8; 4] = std::array::from_fn(|k| ((block.iter().map(|p| p[k] as u32).sum::<u32>() + n / 2) / n) as u8);
                assert_eq!(got.to_ne_bytes(), wanted, "block {ox}, {oy} of {f}");
            }
        }
    }
}
