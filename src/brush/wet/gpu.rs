//! The wet engine on the GPU: when a stroke goes there, planning its stamps, batching them
//! into submits and collecting the results.

use super::*;

/// The GPU engine reads back the union of a group of stamps; groups stay under this many pixels
/// (or a couple of brush areas, for brushes so big that one stamp is already over it).
pub(super) const GPU_GROUP_AREA: i64 = 4_000_000;

/// Should a Blend stroke with a brush of `size` px run on the GPU? Set `INKU_BLEND_CPU=1` to force
/// the CPU engine (for comparing, or for debugging a driver).
pub(super) fn gpu_blend_wanted(size: i32) -> bool {
    if gpu_forced() {
        return gpu_allowed();
    }
    if !gpu_allowed() {
        return false;
    }
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let off = *OFF.get_or_init(|| std::env::var_os("INKU_BLEND_CPU").is_some_and(|v| v != "0"));
    !off && size >= crate::brush::gpu_ink::min_gpu_brush_size() && crate::gpu::is_ready()
}

pub(super) fn kind_code(kind: SmudgeKind) -> u32 {
    match kind {
        SmudgeKind::Smear => 0,
        SmudgeKind::Mix => 1,
        SmudgeKind::Soften => 2,
    }
}

pub(super) fn space_code(space: MixSpace) -> u32 {
    match space {
        MixSpace::Standard => 0,
        MixSpace::Light => 1,
        MixSpace::Paint => 2,
    }
}

/// The stamps of one pointer movement are laid down together on one float working region (read
/// from the canvas once, rounded and written back once). A batch ends before its region would
/// cover more than this many pixels, or hold more than `BATCH_MAX_STAMPS` stamps.
pub(super) const BATCH_MIN_AREA: i64 = 400_000;

pub(super) const BATCH_MAX_AREA: i64 = 2_000_000;

pub(super) const BATCH_MAX_STAMPS: usize = 48;

impl Smudge {
    /// The canvas region a GPU stamp reads: the footprint plus how far the carried grid's taps (or
    /// the blur) reach, clipped. Generous on purpose: a tile that is not resident would read as blank.
    pub(super) fn gpu_read_region(&self, fp: IRect) -> IRect {
        let m = match self.kind {
            SmudgeKind::Soften => self.soften_kernel().1 as i32 + 1,
            _ => 2 * self.cell + 3,
        };
        let (w, h) = self.canvas;
        IRect { x0: (fp.x0 - m).max(0), y0: (fp.y0 - m).max(0), x1: (fp.x1 + m).min(w), y1: (fp.y1 + m).min(h) }
    }

    pub(super) fn base_stamp(&self, st: &BrushProgram, x: f64, y: f64, fp: IRect, strength: f32, e: f64) -> GpuStamp {
        let mut s = GpuStamp::zeroed();
        s.pos = [x as f32, y as f32, 0.0, 0.0];
        let (ox, oy) = grid_origin(x, y, self.g, self.cell);
        s.org = [ox as f32, oy as f32, ox as f32, oy as f32];
        s.fp = [fp.x0, fp.y0, fp.x1, fp.y1];
        s.shape = [self.size as f32, st.roundness as f32, st.hardness as f32, strength];
        s.amounts[0] = e as f32;
        s.grid = [self.cell as u32, self.g as u32, kind_code(self.kind), space_code(self.space)];
        let (sin, cos) = self.angle.sin_cos();
        s.tip = [cos as f32, sin as f32, st.aspect as f32, if st.shape.image().is_some() { 1.0 } else { 0.0 }];
        s.grain = [st.grain.strength as f32, (1.0 / st.grain.scale) as f32, if st.contour_smoothing { 1.0 } else { 0.0 }, f32::from_bits(self.seed)];
        if self.carry_angle != 0.0 || self.prev_carry_angle != 0.0 {
            let ((s0, c0), (s1, c1)) = (self.carry_angle.sin_cos(), self.prev_carry_angle.sin_cos());
            s.turn = [c0 as f32, s0 as f32, c1 as f32, s1 as f32];
            s.misc[1] |= FLAG_TURNED;
        } else {
            s.turn = [1.0, 0.0, 1.0, 0.0];
        }
        if locks_alpha(st) {
            s.misc[1] |= FLAG_ALPHA_LOCK;
        }
        s
    }

    /// The GPU version of `pick_up`: the job that fills the carried paint from the canvas under a
    /// brush centred on (x, y). Nothing is painted.
    pub(super) fn gpu_pick_up(&mut self, st: &BrushProgram, x: f64, y: f64, strength: f32, e: f64) -> Option<Job> {
        self.needs_pickup = false;
        self.pickup_travel = 0.0;
        self.last = (x, y);
        self.gpu_resample = None; // the whole grid is rebuilt
        if self.kind == SmudgeKind::Soften {
            return None;
        }
        let Some(fp) = self.footprint(x, y) else {
            self.needs_pickup = true; // not on the canvas yet: try again at the next stamp
            return None;
        };
        let mut stamp = self.base_stamp(st, x, y, fp, strength, e);
        stamp.misc[1] |= FLAG_INIT;
        // The touch-down charge (`charge`): loaded into every cell after the pick-up.
        stamp.ink = self.space.to_work(st.pixel);
        stamp.tex = [st.charge.clamp(0.0, 1.0) as f32, 0.0, 0.0, 0.0];
        let off = self.gpu_half * CARRY_HALF;
        let ops = if self.kind == SmudgeKind::Smear {
            stamp.misc[2] = off;
            stamp.misc[3] = off;
            OP_SMEAR_UPDATE
        } else {
            OP_MIX // the single carried colour lives in cell 0
        };
        Some(Job { stamp, ops, read: self.gpu_read_region(fp) })
    }

    /// The job that resamples the carried grid after pressure resized the brush.
    pub(super) fn gpu_resample_job(&mut self) -> Option<Job> {
        let (old_cell, old_g) = self.gpu_resample.take()?;
        if self.kind != SmudgeKind::Smear || self.needs_pickup {
            return None;
        }
        let mut stamp = GpuStamp::zeroed();
        stamp.grid = [self.cell as u32, self.g as u32, 0, 0];
        stamp.fp = [old_cell, old_g as i32, 0, 0];
        stamp.misc[2] = self.gpu_half * CARRY_HALF;
        self.gpu_half ^= 1;
        stamp.misc[3] = self.gpu_half * CARRY_HALF;
        Some(Job { stamp, ops: OP_RESAMPLE, read: IRect::EMPTY })
    }

    /// One stamp as a GPU job: the same bookkeeping as `stamp` (how far the brush has moved, how
    /// much paint is exchanged), none of the pixel work.
    pub(super) fn plan_stamp(&mut self, st: &BrushProgram, x: f64, y: f64, strength: f32, e: f64) -> Option<Job> {
        let Some(fp) = self.footprint(x, y) else {
            self.last = (x, y);
            return None;
        };
        let (mdx, mdy) = (x - self.last.0, y - self.last.1);
        let prev = grid_origin(self.last.0, self.last.1, self.g, self.cell);
        self.last = (x, y);
        self.turn(st, mdx, mdy);
        let (dir, share, colour) = self.exchange(st, mdx, mdy, e);
        let mut stamp = self.base_stamp(st, x, y, fp, strength, e);
        stamp.pos[2] = mdx as f32;
        stamp.pos[3] = mdy as f32;
        stamp.org[2] = prev.0 as f32;
        stamp.org[3] = prev.1 as f32;
        stamp.amounts[1] = share;
        stamp.ink = self.space.to_work(st.pixel);
        stamp.tex = [colour, 0.0, 0.0, 0.0];
        let mut ops = OP_LAY;
        let current = self.gpu_half * CARRY_HALF;
        stamp.misc[2] = current;
        stamp.misc[3] = current;
        match self.kind {
            SmudgeKind::Smear => {
                if share > 0.0 || colour > 0.0 {
                    ops |= OP_SMEAR_UPDATE;
                    self.gpu_half ^= 1;
                    stamp.misc[3] = self.gpu_half * CARRY_HALF; // the update reads the old half, writes the new
                }
            }
            SmudgeKind::Mix => {
                stamp.misc[2] = 0;
                stamp.misc[3] = 0;
                if share > 0.0 || colour > 0.0 {
                    stamp.extra = [dir.0 as f32, dir.1 as f32, share, 0.0];
                    ops |= OP_MIX;
                }
            }
            SmudgeKind::Soften => {
                let (sigma, r) = self.soften_kernel();
                let r = r as i32;
                let (w, h) = self.canvas;
                stamp.sb = [(fp.x0 - r).max(0), (fp.y0 - r).max(0), (fp.x1 + r).min(w), (fp.y1 + r).min(h)];
                stamp.extra = [dir.0 as f32, dir.1 as f32, sigma, r as f32];
                stamp.tex[1] = if self.motion { 1.0 } else { 0.0 };
                stamp.tex[2] = 1.0 / gauss_total(sigma, r as usize);
                ops |= OP_SOFTEN;
            }
        }
        Some(Job { stamp, ops, read: self.gpu_read_region(fp) })
    }

    /// Plan every stamp of a pointer movement and run them on the device, a few thousand pixels of
    /// readback at a time. If anything on the device fails the stroke carries on on the CPU
    /// (picking the paint up again from the canvas).
    pub(super) fn run_gpu(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], strength: f32, e: f64) {
        let Some(mut gpu) = self.gpu.take() else { return };
        let mut jobs = std::mem::take(&mut self.jobs);
        jobs.clear();
        self.planning_gpu = true;
        let ok = self.plan_and_run(&mut gpu, doc, st, pts, strength, e, &mut jobs);
        self.planning_gpu = false;
        self.pre_job = None;
        jobs.clear();
        self.jobs = jobs;
        if ok {
            self.gpu = Some(gpu);
        } else {
            // What the device finished before the failure goes into the document first: the CPU
            // engine picks its paint up from there.
            if gpu.collect(crate::gpu_readback::Collect::All, &mut |r, px, spans| write_spans(doc, r, px, spans)).is_err() {
                crate::log::warn("GPU blend results were lost; part of this stroke may be missing");
            }
            crate::log::warn("GPU blend failed; the rest of this stroke runs on the CPU");
            self.gpu_init = None;
            self.gpu_resample = None;
            self.needs_pickup = true;
            self.pickup_travel = 0.0;
            // The CPU engine has a smaller size cap.
            self.size = self.size.min(SMUDGE_MAX_CPU);
            self.cell = cell_for(self.size, GRID_TARGET);
            self.g = grid_dim(self.size, self.cell);
            self.reset_carry();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn plan_and_run(
        &mut self,
        gpu: &mut SmudgeGpu,
        doc: &mut Doc,
        st: &BrushProgram,
        pts: &[(f64, f64)],
        strength: f32,
        e: f64,
        jobs: &mut Vec<Job>,
    ) -> bool {
        let mut start = 0;
        let stroke_start = self.gpu_init.take();
        let init_at = if self.needs_pickup {
            // Off the canvas at the last stamp, or the kind changed: pick up at the first stamp.
            let Some(&p) = pts.first() else { return true };
            start = 1;
            Some(p)
        } else {
            stroke_start
        };
        if let Some((x, y)) = init_at {
            if let Some(job) = self.gpu_pick_up(st, x, y, strength, e) {
                jobs.push(job);
            }
        } else if let Some(job) = self.gpu_resample_job() {
            jobs.push(job);
        }
        let brush_area = (self.size as i64).saturating_mul(self.size as i64);
        let group_limit = GPU_GROUP_AREA.max(brush_area.saturating_mul(2));
        let mut group = IRect::EMPTY;
        for &(x, y) in &pts[start..] {
            let Some(job) = self.plan_stamp(st, x, y, strength, e) else { continue };
            let fp = IRect { x0: job.stamp.fp[0], y0: job.stamp.fp[1], x1: job.stamp.fp[2], y1: job.stamp.fp[3] };
            let merged = group.union(fp);
            let area = (merged.x1 - merged.x0) as i64 * (merged.y1 - merged.y0) as i64;
            if !jobs.is_empty() && group.x0 < group.x1 && area > group_limit {
                if !self.flush_gpu(gpu, doc, jobs, group) {
                    return false;
                }
                jobs.clear();
                group = IRect::EMPTY;
            }
            group = group.union(fp);
            if let Some(pre) = self.pre_job.take() {
                jobs.push(pre); // (turning the carried grid, before the stamp that needs it)
            }
            jobs.push(job);
        }
        self.flush_gpu(gpu, doc, jobs, group)
    }

    /// Run the jobs of one group and write the rows they changed back into the document.
    pub(super) fn flush_gpu(&mut self, gpu: &mut SmudgeGpu, doc: &mut Doc, jobs: &[Job], touched: IRect) -> bool {
        if jobs.is_empty() {
            return true;
        }
        let gather = if touched.x0 < touched.x1 && touched.y0 < touched.y1 { Some(touched) } else { None };
        if gpu.prepare(&*doc, jobs, gather).is_err() || gpu.execute(jobs, gather).is_err() {
            return false;
        }
        // The pixels come back asynchronously (see `SmudgeGpu::execute`): take what has arrived,
        // and wait only if the device is more than a few submits behind.
        let mode = if crate::gpu_readback::async_readback_enabled() { crate::gpu_readback::Collect::Throttle } else { crate::gpu_readback::Collect::All };
        gpu.collect(mode, &mut |r, px, spans| write_spans(doc, r, px, spans)).is_ok()
    }

    /// Write the Blend results that have arrived into the document (`Ready`: without waiting;
    /// `All`: everything, at the end of the stroke). True if pixels were written. A readback that
    /// fails loses its pixels (logged); the stroke itself goes on.
    pub(super) fn collect_gpu(&mut self, doc: &mut Doc, mode: crate::gpu_readback::Collect) -> bool {
        let Some(gpu) = self.gpu.as_mut().filter(|g| g.has_pending()) else { return false };
        let mut wrote = false;
        let result = gpu.collect(mode, &mut |r, px, spans| {
            write_spans(doc, r, px, spans);
            wrote = true;
        });
        if result.is_err() {
            crate::log::warn("GPU blend results were lost; part of this stroke may be missing");
        }
        wrote
    }

    /// One batch: read the region once, stamp every position on the float copy, write back once.
    pub(super) fn batch(&mut self, doc: &mut Doc, st: &BrushProgram, pts: &[(f64, f64)], union: IRect, strength: f32, e: f64) {
        if union.x0 >= union.x1 || union.y0 >= union.y1 {
            if let Some(&p) = pts.last() {
                self.last = p; // off the canvas: nothing to read or write
            }
            return;
        }
        let rg = self.region_for(union);
        self.load(&*doc, rg);
        for &(x, y) in pts {
            self.stamp(st, rg, x, y, strength, e);
        }
        self.flush(doc, union, rg);
    }
}
