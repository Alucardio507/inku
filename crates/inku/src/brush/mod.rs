//! Brushes: everything between a pen sample and the pixels it changes.
//!
//!   * `preset`  what the user sets about a brush, saved as RON (tip, ink, wet paint, dynamics)
//!   * `library` named presets: the built-in brushes and the user's own (one RON file each)
//!   * `dynamics` sensors (pressure, distance, ...) through curves driving size, opacity, ...
//!   * `path`    how the stroke follows the pen: stabiliser, smooth curves between samples
//!   * `program` a preset compiled with the tool's size, opacity and colour for one stroke
//!   * `stroke`  the stroke in progress (what the canvas talks to)
//!   * `engine`  what an engine is (`Engine`: ink and wet), which one a brush uses, on which device
//!   * `texture` the built-in tip images and the paper grain
//!   * `tip`     the footprint: which pixels one stamp covers and how much (shape maths, masks)
//!   * `ink`     the ink engine: exact sweeps (hard brushes) or stamps, stroke alpha, repaint
//!   * `wet`     the wet engine (the Blend tool, wet ink): paint picked up, slid along, laid down
//!   * `source`  what it picks up from besides the layer it paints on (the layers around it)
//!   * `mix`     the colour spaces the Blend tool mixes in
//!   * `preview` a short stroke drawn with a preset, for the brush editor
//!   * `readback` GPU results coming back without stalling (both engines share it)
//!   * `gpu_ink`, `gpu_wet`  the GPU kernels of `ink` and `wet` (the CPU code is their reference)
//!   * `golden`  reference pictures every engine change is checked against (tests only)
//!
//! The pixel maths shared with the rest of the app (blend modes, quantising) is in `blend`;
//! the exact swept shapes of hard brushes in `raster.rs`.

pub(crate) mod blend;
pub(crate) mod dynamics;
pub(crate) mod gpu_ink;
pub(crate) mod gpu_wet;
mod ink;
pub(crate) mod library;
pub(crate) mod mix;
pub(crate) mod path;
pub(crate) mod pigment;
pub(crate) mod preset;
pub(crate) mod preview;
pub(crate) mod program;
pub(crate) mod readback;
pub(crate) mod source;
mod engine;
mod stroke;
pub(crate) mod texture;
pub(crate) mod tip;
mod wet;

#[cfg(test)]
mod golden;
#[cfg(test)]
mod png;

pub(crate) use stroke::Stroke;

/// Build the brush and Blend kernels on the GPU init thread (`gpu::on_ready`), so the first
/// stroke never waits for a shader compile.
pub(crate) fn warm_up(ctx: &inku_gpu::GpuContext) {
    gpu_ink::kernels(ctx);
    gpu_wet::kernels(ctx);
}
