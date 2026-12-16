//! JPEG XL (lossless) save / open, with layers, built to never leave a bad file behind.
//! Drawing-file I/O is invoked only by explicit user Open and Save commands.
//!
//! The file
//!   A standard JPEG XL container. Its picture (the `jxlc` box) is the drawing as it looks over
//!   white paper, so every JPEG XL viewer shows it. Next to it sits one extra box, `inkl`
//!   (readers that do not know a box skip it), holding the layers: for each layer its name,
//!   visibility, lock and opacity, its colours as a lossless JPEG XL image and, if it has any
//!   transparency, its alpha as a second lossless JPEG XL image (1-channel grey; files from
//!   before that stored it as 3-channel grey RGB, and both open). Only plain RGB or grey images
//!   ever go through the encoder, never an alpha channel. Opening a file with that box brings the
//!   layers back; any other JPEG XL image opens as a single layer.
//!
//! Save pipeline (all in memory until the very last step):
//!   1. encode the picture and every layer losslessly with libjxl, or reuse the blobs of the
//!      last save / open for what has not changed (found by a fingerprint of the pixels)
//!   2. decode every image again (fresh or reused alike) and compare every pixel, then parse
//!      the finished container as an opener would and compare every property
//!   3. write to a temporary file next to the target, fsync it
//!   4. read the temporary file back and compare it byte for byte
//!   5. atomically rename it over the target (the old file stays intact until this instant)
//!
//! Any failure removes the temporary file and reports an error; the target is untouched.
//!
//! Files: progress here; `save` and `load` (the two flows), `codec` (pixels through JPEG XL),
//! `container` (the file's boxes), `blobs` (reusing unchanged layers), `disk` (writing safely).

use crate::doc::{available_memory_bytes, data_from_pixels, DocData, LayerData, Snapshot, SnapshotSource, StackData};
use inku_core::pixel_buffer::{AlphaMode, ColorSpace, PixelBuffer, PixelLayout};
use jpegxl_rs::{encode::EncoderSpeed, ThreadsRunner};
use std::{
    borrow::Cow,
    fs,
    fs::OpenOptions,
    io::{Read, Write},
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering},
        Mutex, OnceLock,
    },
};

pub const MAX_DIM: u32 = 16384;
const MAX_FILE_BYTES: u64 = 1 << 30;

mod codec;
mod container;
mod blobs;
mod disk;
mod save;
mod load;
#[cfg(test)]
mod tests;

pub use self::{disk::*, load::*};
pub(crate) use self::save::*;
use self::{blobs::*, codec::*, container::*};

/// How far a save or an open has got, written by the worker and read by the UI (which polls it
/// on its frame clock). `done` is the share of the work finished; `next` is where the step now
/// running will end (libjxl cannot report inside one encode, so the UI may ease towards it);
/// `stage` says in words what is happening. A fresh `Progress` reads 0, 0, "".
#[derive(Default)]
pub struct Progress {
    done: AtomicU32,
    next: AtomicU32,
    stage: Mutex<String>,
}

const PROGRESS_ONE: f64 = 1_000_000.0;

impl Progress {
    /// (done, end of the running step, what is happening), fractions in 0..=1.
    pub fn read(&self) -> (f64, f64, String) {
        let done = self.done.load(Ordering::Acquire) as f64 / PROGRESS_ONE;
        let next = self.next.load(Ordering::Acquire) as f64 / PROGRESS_ONE;
        let stage = self.stage.lock().map(|s| s.clone()).unwrap_or_default();
        (done, next.max(done), stage)
    }

    /// A step begins: it runs from what is done so far up to `until`.
    pub fn step(&self, until: f64, stage: impl Into<String>) {
        if let Ok(mut s) = self.stage.lock() {
            *s = stage.into();
        }
        self.next.store((until.clamp(0.0, 1.0) * PROGRESS_ONE) as u32, Ordering::Release);
    }

    /// Never goes backwards.
    pub fn reach(&self, done: f64) {
        self.done.fetch_max((done.clamp(0.0, 1.0) * PROGRESS_ONE) as u32, Ordering::AcqRel);
    }
}

/// Splits a job into weighted units so `Progress` advances in proportion to the work.
struct Steps<'a> {
    progress: &'a Progress,
    total: f64,
    done: f64,
}

impl<'a> Steps<'a> {
    fn new(progress: &'a Progress, total: f64) -> Self {
        Self { progress, total: total.max(1e-9), done: 0.0 }
    }

    /// Announce a step of `units` that is about to run.
    fn begin(&self, units: f64, stage: impl Into<String>) {
        self.progress.step((self.done + units) / self.total, stage);
    }

    /// Part of the running step is finished (`part` of `units`, 0..=1).
    fn partial(&self, units: f64, part: f64) {
        self.progress.reach((self.done + units * part.clamp(0.0, 1.0)) / self.total);
    }

    fn end(&mut self, units: f64) {
        self.done += units;
        self.progress.reach(self.done / self.total);
    }
}

/// "812 KB", "12.4 MB", "1.2 GB".
pub fn human_bytes(n: u64) -> String {
    let n = n as f64;
    if n < 1e6 {
        format!("{:.0} KB", (n / 1e3).max(1.0))
    } else if n < 1e9 {
        format!("{:.1} MB", n / 1e6)
    } else {
        format!("{:.2} GB", n / 1e9)
    }
}
