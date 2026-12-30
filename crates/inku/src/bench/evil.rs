//! `Action::Monkey`: everything a user can do to a drawing, at random and much faster than anyone could, also in the middle
//! of a stroke. Each thing is timed by its name (its own time, and the drawing of the canvas after it), so the report says
//! what struggles; at the end the drawing must be sound: undone to the oldest step and redone, it is the same to the pixel,
//! and the GPU's tiles are those of the document.
//!
//! The same scenario does the same things in the same order (`INKU_BENCH_SEED` for others); uncapped also the same number of
//! them, with the same result: `inku_bench_stats::WORK` tells.

use super::*;
use inku_brush::preset::SmudgeKind;
use std::collections::BTreeMap;
use std::time::Instant;

/// Layers it keeps at most.
const LAYERS: usize = 24;

#[derive(Default)]
pub(super) struct Monkey {
    dice: u64,
    /// By name: each time's own ms, the ms of the canvas drawn after it, and the tiles missing from that.
    took: BTreeMap<&'static str, Vec<(f32, f32, f32)>>,
    /// By name: the slowest time with its drawing (ms), and what that went into.
    slowest: BTreeMap<&'static str, (f32, Parts)>,
    /// Tiles missing from all frames so far.
    holes: u64,
    /// The last thing done, until the canvas is drawn after it, and its own ms.
    last: Option<(&'static str, f32)>,
    /// Frames of the stroke under way still to come, and where it is.
    left: u32,
    /// Frames drawn; the first thing done that left wrong pixels on the GPU; the last things done.
    done: u32,
    wrong: Option<String>,
    trail: std::collections::VecDeque<&'static str>,
    at: (f64, f64),
    /// A hash of everything done and of what it left: layers, steps to undo and redo.
    work: u64,
    /// The brushes as they were.
    brushes: Vec<(Tool, inku_brush::preset::BrushPreset)>,
}

impl Monkey {
    pub(super) fn new(name: &str) -> Monkey {
        let seed = std::env::var("INKU_BENCH_SEED").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1);
        Monkey { dice: name.bytes().fold(seed, |a, b| a.wrapping_mul(31).wrapping_add(b as u64)), ..Monkey::default() }
    }

    /// 0..1 (splitmix64).
    fn roll(&mut self) -> f64 {
        self.dice = self.dice.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let z = (self.dice ^ (self.dice >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick(&mut self, n: usize) -> usize {
        ((self.roll() * n as f64) as usize).min(n.max(1) - 1)
    }

    /// The canvas was drawn after the last thing done. (`INKU_BENCH_VERIFY=1`: the GPU's tiles are compared after each, the
    /// first that leaves a wrong one is named.)
    pub(super) fn drawn(&mut self, canvas: &InkCanvas, frame: Option<&FrameRec>) {
        self.done += 1;
        self.count_work(canvas);
        if self.wrong.is_none() && self.left == 0 && crate::canvas::VERIFY_GPU_STROKES.load(std::sync::atomic::Ordering::Relaxed) {
            let (tiles, wrong) = canvas.bench_verify_resident(usize::MAX);
            if wrong > 0 {
                let said = format!("{wrong} pixels of {tiles} tiles wrong after {:?} (number {})", self.last.map(|l| l.0), self.done);
                eprintln!("evil: {said}; before it: {:?}", self.trail);
                self.wrong = Some(said);
            }
        }
        if let Some((name, _)) = self.last {
            self.trail.push_back(name);
            if self.trail.len() > 12 {
                self.trail.pop_front();
            }
        }
        if let Some((name, own)) = self.last.take() {
            let holes = inku_diag::perf::totals().hole_tiles;
            let (ms, whole) = frame.map_or((0.0, 0.0), |f| (f.canvas, f.cpu));
            let slowest = self.slowest.entry(name).or_default();
            if let Some(f) = frame && whole > slowest.0 {
                *slowest = (whole, f.parts.clone());
            }
            self.took.entry(name).or_default().push((own, ms, (holes - std::mem::replace(&mut self.holes, holes)) as f32));
        }
    }

    /// Take the last thing done into `work`. (Not at once: it waits for a stroke's end to be in the document,
    /// and the canvas is to be drawn before that, as it is for a user.)
    fn count_work(&mut self, canvas: &InkCanvas) {
        if uncapped() {
            self.work = hash(&(self.work, self.last.map(|l| l.0), canvas.layers().len(), canvas.bench_steps().0));
        }
    }

    /// One frame: go on with the stroke (with something else in the middle of it now and then), or do something.
    pub(super) fn step(&mut self, canvas: &InkCanvas) {
        if uncapped() {
            canvas.bench_pan_by(0.0, 0.0); // (ends a glide: it goes by the clock, and what is under the pointer with it)
        }
        let started = Instant::now();
        let name = if self.left > 0 && self.roll() > 0.04 { self.draw(canvas) } else { self.anything(canvas) };
        self.last = Some((name, started.elapsed().as_secs_f32() * 1e3));
        canvas.queue_draw();
    }

    fn draw(&mut self, canvas: &InkCanvas) -> &'static str {
        self.left -= 1;
        if self.left == 0 {
            canvas.bench_release();
            return "pen up";
        }
        let (w, h) = (canvas.width() as f64, canvas.height() as f64);
        // A hand that flings the pen about, also past the edges; a busy frame's worth of samples at times.
        let n = if self.roll() < 0.1 { 64 } else { 6 };
        let to = (self.at.0 + (self.roll() - 0.5) * w * 0.5, self.at.1 + (self.roll() - 0.5) * h * 0.5);
        let to = (to.0.clamp(-0.1 * w, 1.1 * w), to.1.clamp(-0.1 * h, 1.1 * h));
        let from = std::mem::replace(&mut self.at, to);
        let press = self.roll();
        let samples: Vec<_> = (1..=n).map(|i| i as f64 / n as f64).map(|s| (from.0 + (to.0 - from.0) * s, from.1 + (to.1 - from.1) * s, Some(press))).collect();
        canvas.bench_motion(&samples);
        "pen moves"
    }

    fn press(&mut self, canvas: &InkCanvas) -> &'static str {
        if self.left > 0 {
            canvas.bench_release();
        }
        let tool = [Tool::Pen, Tool::Pen, Tool::Eraser, Tool::Blend][self.pick(4)];
        // (Sizes a slider reaches: as many tiny as huge.)
        canvas.bench_tool(tool, 2f64.powf(self.roll() * 11.0));
        let (hard, dense, wet, kind) = (self.roll(), self.roll(), self.roll() < 0.3, [SmudgeKind::Smear, SmudgeKind::Mix, SmudgeKind::Soften][self.pick(3)]);
        let round = self.roll();
        let before = canvas.bench_preset(tool, |o| {
            o.tip.hardness = hard;
            o.tip.roundness = round.max(0.05);
            o.tip.spacing = 0.02 + 0.3 * dense * dense;
            o.ink.wet = wet;
            o.wet.kind = kind;
        });
        if !self.brushes.iter().any(|b| b.0 == tool) {
            self.brushes.push((tool, before));
        }
        canvas.set_color((self.pick(256) as u8, self.pick(256) as u8, self.pick(256) as u8));
        self.at = (canvas.width() as f64 * self.roll(), canvas.height() as f64 * self.roll());
        canvas.bench_press(self.at.0, self.at.1, 0.7);
        self.left = 2 + self.pick(40) as u32;
        "pen down"
    }

    fn anything(&mut self, canvas: &InkCanvas) -> &'static str {
        let layers = canvas.layers().len();
        let (any, other) = (self.pick(layers), self.pick(layers));
        let (w, h) = (canvas.width() as f64, canvas.height() as f64);
        match self.pick(34) {
            0..=6 => self.press(canvas),
            7..=9 => {
                canvas.undo();
                "undo"
            }
            10 | 11 => {
                canvas.redo();
                "redo"
            }
            12 => {
                (0..20).for_each(|_| canvas.undo());
                "undo 20 times"
            }
            13 => {
                (0..20).for_each(|_| canvas.redo());
                "redo 20 times"
            }
            14 | 15 if layers < LAYERS => {
                canvas.add_layer();
                "add a layer"
            }
            16 | 17 if layers < LAYERS => {
                canvas.duplicate_layer(any);
                "duplicate a layer"
            }
            14..=17 => {
                canvas.merge_layer_down(any, false);
                "merge a layer down"
            }
            18 => {
                canvas.delete_layer(any);
                "delete a layer"
            }
            19 => {
                canvas.move_layer(any, other);
                "move a layer"
            }
            20 => {
                canvas.set_layer_visible(any, self.roll() < 0.8);
                "show or hide a layer"
            }
            21 => {
                canvas.invert_layer(any);
                "invert a layer"
            }
            22 => {
                canvas.recolor_layer(any);
                "recolour a layer"
            }
            23 => {
                canvas.select_layer(any);
                "choose a layer"
            }
            24 => {
                canvas.bench_select_blob();
                "lasso"
            }
            25 => {
                canvas.deselect();
                "deselect"
            }
            26 => {
                canvas.layer_alpha_to_selection(any);
                "select what a layer has"
            }
            27 => {
                canvas.fill();
                "fill"
            }
            28 => {
                if canvas.is_transforming() {
                    if self.roll() < 0.5 {
                        canvas.commit_transform();
                        "keep a transform"
                    } else {
                        canvas.cancel_transform();
                        "drop a transform"
                    }
                } else {
                    canvas.begin_transform();
                    "begin a transform"
                }
            }
            29 => {
                canvas.bench_orient(self.roll() * 360.0, self.roll() < 0.5, self.roll() < 0.5);
                "turn the view"
            }
            30 => {
                canvas.layer_preview(any, 96, 96);
                canvas.navigator_preview(256, 256);
                "previews for the panels"
            }
            31 => {
                canvas.bench_wheel((self.roll() - 0.5) * 16.0, w * self.roll(), h * self.roll());
                "wheel"
            }
            _ => {
                let zoom = 2f64.powf(self.roll() * 9.0 - 3.0);
                canvas.bench_view(zoom, self.roll(), self.roll());
                "jump the view"
            }
        }
    }

    /// What it took, the worst first; what is wrong with the drawing (None: it is sound); and a
    /// number for all it did and the drawing it ended with (`inku_bench_stats::WORK`).
    pub(super) fn finish(&mut self, canvas: &InkCanvas) -> (String, Option<String>, f64) {
        self.count_work(canvas);
        if self.left > 0 {
            canvas.bench_release();
        }
        canvas.cancel_transform();
        for (tool, preset) in self.brushes.drain(..) {
            canvas.bench_preset(tool, |o| *o = preset);
        }
        let mut rows: Vec<_> = self.took.iter().map(|(name, t)| {
            let col = |f: fn(&(f32, f32, f32)) -> f32| {
                let d = stats::dist(&t.iter().map(f).collect::<Vec<_>>()).unwrap();
                (d.avg, d.max)
            };
            (*name, t.len(), col(|t| t.0), col(|t| t.1), t.iter().filter(|t| t.2 > 0.0).count(), col(|t| t.2).1)
        }).collect();
        rows.sort_by(|a, b| (b.2.1.max(b.3.1)).total_cmp(&a.2.1.max(a.3.1)));
        let mut out = format!("  {:<26} {:>5} {:>9} {:>9} {:>11} {:>9} {:>11} {:>9}\n", "did", "times", "ms", "worst", "drawing it", "worst", "with holes", "tiles");
        for (name, n, own, drawn, bare, tiles) in rows {
            let _ = writeln!(out, "  {name:<26} {n:>5} {:>9.2} {:>9.1} {:>11.2} {:>9.1} {bare:>11} {tiles:>9}", own.0, own.1, drawn.0, drawn.1);
            // (What a display of 120 Hz would miss.)
            if let Some((ms, parts)) = self.slowest.get(name).filter(|s| s.0 > 8.0) {
                let _ = writeln!(out, "      {ms:.1} ms: {}", parts.of(*ms));
            }
        }
        let started = Instant::now();
        let before = fingerprint(canvas);
        let steps = std::iter::repeat_with(|| canvas.bench_history(false)).take_while(|&did| did).count();
        (0..steps).for_each(|_| _ = canvas.bench_history(true));
        let undone = started.elapsed();
        let after = fingerprint(canvas);
        let work = f64::from(hash(&(self.work, &before)) as u32);
        // (Every tile may be another one now: drawn until some are on the GPU again.)
        let (tiles, wrong) = (0..240)
            .map(|_| {
                canvas.bench_frame_offscreen();
                canvas.bench_verify_resident(2048)
            })
            .find(|&(tiles, _)| tiles > 0)
            .unwrap_or_default();
        let _ = writeln!(out, "  {steps} steps undone and redone in {:.0} ms; {tiles} tiles on the GPU compared, {wrong} pixels wrong", undone.as_secs_f64() * 1e3);
        let fault = match (before, after) {
            (Err(e), _) | (_, Err(e)) => Some(format!("the drawing cannot be read: {e}")),
            (Ok(a), Ok(b)) if a != b => {
                let which: Vec<usize> = (0..a.len().max(b.len())).filter(|&i| a.get(i) != b.get(i)).collect();
                Some(format!("undone and redone ({steps} steps) it is another drawing: {} layers then {}, not the same: {which:?}", a.len(), b.len()))
            }
            _ if self.wrong.is_some() => self.wrong.take(),
            // (A check that looked at nothing proves nothing: the tiles were given back, or never stayed.)
            _ if tiles == 0 => Some("not one tile on the GPU was left to compare with the document (memory given back? see the log)".to_string()),
            _ if wrong > 0 => Some(format!("{wrong} pixels on the GPU are not the document's")),
            _ => None,
        };
        (out, fault, work)
    }
}

fn hash(what: &impl std::hash::Hash) -> u64 {
    use std::hash::{DefaultHasher, Hasher};
    let mut h = DefaultHasher::new();
    what.hash(&mut h);
    h.finish()
}

/// Each layer: its name, whether it is seen, its opacity, its pixels.
fn fingerprint(canvas: &InkCanvas) -> Result<Vec<(String, u64)>, String> {
    let image = canvas.export().image;
    image.validate()?;
    (0..image.layer_count()).map(|i| {
        let (name, seen, locked, opacity) = image.layer_props(i);
        Ok((name, hash(&(seen, locked, opacity.to_bits(), image.dimensions(), image.layer_rgba(i)?))))
    }).collect()
}
