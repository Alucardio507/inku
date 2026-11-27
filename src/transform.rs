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
//!
//! Everything in here is plain data and arithmetic (no drawing), so it is unit tested below.

use crate::{
    doc::{as_bytes, Lifted, Source},
};
use gtk4::{gdk, glib, prelude::*};

pub use crate::geometry::{Drag, Handle, Hit, Xf};

/// The tool's session: what floats, where it is, and the steps for undo / redo.
pub struct Transform {
    pub src: Lifted,
    /// The picked-up pixels as one texture (made once; moving and scaling only change how it is drawn).
    pub tex: gdk::Texture,
    /// `glib::monotonic_time` when the session began (the info panel fades in from here).
    pub born: i64,
    pub xf: Xf,
    start: Xf,
    /// Saved positions; `steps[at]` is the one on show (when not mid-drag). Index 0 = the start.
    steps: Vec<Xf>,
    at: usize,
    pub drag: Option<Drag>,
    pub hover: Hit,
}

impl Transform {
    pub fn new(src: Lifted) -> Self {
        let (w, h) = src.size();
        let bytes = glib::Bytes::from(as_bytes(&src.pix));
        let tex = gdk::MemoryTexture::new(w, h, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, (w * 4) as usize)
            .upcast::<gdk::Texture>();
        let xf = Xf::of_bounds(src.bounds);
        Transform { src, tex, born: glib::monotonic_time(), xf, start: xf, steps: vec![xf], at: 0, drag: None, hover: Hit::Body }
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
        let dim = "#9aa0a6";
        format!(
            "<b>Transform</b>  <span foreground=\"{dim}\">{what}</span>   <span foreground=\"#8ab4f8\"><b>{mode}</b></span>\n\
             {w} × {h} px   ·   {scale}{rotation}{mirrored}\n\
             <span size=\"small\" foreground=\"{dim}\">Drag top arrow  rotate   Shift  free scale</span>",
            mode = if free { "Free" } else { "Uniform" },
            w = xf.w(),
            h = xf.h(),
            rotation = rotation,
        )
    }
}

