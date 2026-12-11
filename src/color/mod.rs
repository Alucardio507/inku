//! Colour choice: an OKLCH wheel, a hue ring with a lightness/chroma square inside it (the
//! square's chroma axis is stretched to the hue's own gamut, so it is filled with colour), and
//! under it a slider and a number for each of L, C and H. The sliders are painted with the colours
//! they pass through; Shift-drag (or Shift-scroll) on the square, the ring or a slider is the fine
//! control. A field under it all shows the colour as `oklch(L C H)` and takes that or a hex
//! colour, pasted or typed (Enter rewrites a hex as OKLCH). Under the sliders sits the pen's
//! opacity: a slider painted as a ramp from clear to the colour, over a checkerboard, and a number
//! in percent. Opacity belongs to the colour, so it is the pen's (what the canvas picker takes
//! along with the colour). Then the recent colours. The wheel's size follows the window's.
//!
//! Pieces
//!   * `oklch_to_rgb` / `rgb_to_oklch`, `parse_color` and `Geo` (where the ring and the square
//!     are, and the maths to go between a point and a colour) are plain functions, tested
//!     without a window.
//!   * the wheel is painted into cairo surfaces pixel by pixel (cairo has no conic gradient),
//!     on all CPU cores. The same ring routine draws the picker and the small icon on the dock.
//!   * `Picker` is the panel: the wheel, the sliders, the recent colours and the colour field.
//!   * `ColorPopover` shows a `Picker` in a panel inside the window (not a popover surface, which
//!     capped the frame rate). The same panel opens from the dock's colour
//!     button (growing out of it) or at the cursor (right click).
//!
//! As everywhere in the dock code, the canvas owns the colour. The picker only calls
//! `InkCanvas::set_color` and repaints itself from `InkCanvas::tool_panel()`. The one thing it
//! keeps is the hue, because a grey (or black) has no hue to get back from its RGB.
//!
//! Files: `parse` (colours as text), `geometry` (the wheel's maths), `paint` (painting it),
//! `picker` (the panel), `popover` (where it opens), `button` (the round colour button).

use crate::calc;
use crate::canvas::InkCanvas;
use crate::tool::MIN_OPACITY;
use gtk4 as gtk;
use gtk::{gdk, glib, prelude::*};
use gdk::cairo;
use std::cell::{Cell, RefCell};
use std::f64::consts::{PI, SQRT_2};
use std::rc::Rc;
use std::sync::OnceLock;

mod parse;
mod geometry;
mod paint;
mod picker;
mod popover;
mod button;
#[cfg(test)]
mod tests;

pub use self::{button::*, geometry::*, paint::*, parse::*, picker::*, popover::*};

pub(crate) use crate::color_math::{
    in_gamut, linear_to_rgb8, max_chroma, oklab_to_linear, oklch_to_linear, oklch_to_rgb,
    rgb_to_oklch, Rgb, CMAX,
};

/// The wheel's size before the window's size is known, the least and most it grows to, and the
/// share of the window's height it aims for: the bigger the window, the bigger the wheel.
const WHEEL_DEFAULT: f64 = 280.0;
const WHEEL_MIN: f64 = 230.0;
const WHEEL_MAX: f64 = 380.0;
const WHEEL_FRAC: f64 = 0.34;
const RING_FRAC: f64 = 0.115;
const PAD: i32 = 10;
/// Height of everything under the wheel (sliders, recent colours, the field).
const BELOW: f64 = 272.0;
