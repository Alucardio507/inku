//! The Blend tool on the GPU.
//!
//! The CPU engine (`wet::Smudge`) reads a float working region from the document, stamps on it,
//! rounds it and writes it back, for every batch of every pointer event. This engine keeps the whole
//! stroke on the device instead:
//!
//!   * The pixels the stroke touches live in sparse, GPU-resident tile slots (`state`, three words
//!     per pixel: the stored byte pixel and the rounding error the Blend tool remembers for it, as
//!     two packed 16-bit pairs; the same idea as `wet::Leftovers`, but with 1/16384 of a level of
//!     precision so even the faintest smudge keeps building up). A tile is uploaded once per stroke,
//!     the first time a stamp reads or writes it.
//!   * The paint the brush carries (`carry`, the grid of cells) never leaves the device. Sliding it
//!     back along the brush, exchanging paint with the canvas, resampling it when pressure resizes
//!     the brush, and laying it down are compute kernels working on resident data.
//!   * Every stamp of a pointer event is encoded into ONE compute pass and ONE submit. The stamps are
//!     sequential by nature (each reads what the previous one wrote), so each is a few dispatches
//!     that wgpu orders with barriers; a tiny `advance` kernel moves a cursor through the per-stamp
//!     parameter table, so the CPU never talks to the GPU between two stamps.
//!   * One synchronisation per submit: the union rectangle the stamps touched is gathered into a
//!     linear buffer together with a per-row span of changed pixels, and only that comes back. The
//!     document stays the authoritative, undoable store: spans are written with `Doc::write_row`.
//!
//! Everything the CPU engine decides from geometry alone (stamp positions, pickup shares, slide)
//! is still decided on the CPU and uploaded as plain numbers; only what depends on pixels runs on
//! the device. The CPU engine remains the reference and the fallback.

use std::{borrow::Cow, sync::Arc};

use bytemuck::{Pod, Zeroable};

use crate::{
    doc::Doc,
    brush::gpu_ink::{BrushOutput, OutputChunk},
    gpu::GpuContext,
    gpu_readback::Collect,
    gpu_readback::Readbacks,
    gpu_util::storage_entry,
    raster::IRect,
};
use super::source::PickupSource;

/// Bytes of resident state per tile slot: 256 x 256 pixels x 3 words.
const TILE: usize = 256;
const TILE_PIXELS: usize = TILE * TILE;
const STATE_SLOT_BYTES: u64 = (TILE_PIXELS * 3 * 4) as u64;
const SEL_SLOT_WORDS: usize = TILE_PIXELS / 32;
const SEL_SLOT_BYTES: u64 = (SEL_SLOT_WORDS * 4) as u64;
/// Bytes per tile slot of the layers around (`source::PickupSource`): two words per pixel, the
/// flattened picture below and the one above.
const SRC_SLOT_BYTES: u64 = (TILE_PIXELS * 2 * 4) as u64;
const NO_SLOT: u32 = u32::MAX;
const INITIAL_SLOTS: u32 = 8;

/// Largest carried grid (cells across). `wet::cell_for` keeps GPU grids at
/// `GRID_TARGET + 1` cells or fewer (checked at compile time there).
pub(crate) const MAX_G: u32 = 388;
/// Cells in one half of the carry buffer (the grid is double-buffered: slide reads one, writes the other).
pub(crate) const CARRY_HALF: u32 = MAX_G * MAX_G;
/// Scratch layout in `vec4`s: a small head for reduction partials, then two equal regions.
const SCRATCH_HEAD: u32 = 32;
/// First word of the per-row spans in `ctl` (word 0 is the stamp cursor).
const SPAN0: u32 = 16;

// ---- operations of a job ------------------------------------------------------------------------

/// Resample the carried grid onto a new cell size (the brush was resized by pressure).
pub(crate) const OP_RESAMPLE: u32 = 1;
/// Slide the carried grid back along the brush and/or exchange paint with the canvas (Smear).
/// With `FLAG_INIT` it instead fills every cell from the canvas (the pick-up).
pub(crate) const OP_SMEAR_UPDATE: u32 = 2;
/// Move the single carried colour towards the canvas ahead of the brush (Mix).
pub(crate) const OP_MIX: u32 = 4;
/// Blur the footprint region into scratch (Soften).
pub(crate) const OP_SOFTEN: u32 = 8;
/// Lay the carried paint down through the brush.
pub(crate) const OP_LAY: u32 = 16;

/// `GpuStamp::misc[1]` bits.
pub(crate) const FLAG_SELECTION: u32 = 1;
pub(crate) const FLAG_INIT: u32 = 2;
/// Pick-ups read what is seen through the layers around (`src_px`, `seen_at`); `tex.w` is the
/// painted layer's opacity.
pub(crate) const FLAG_SOURCE: u32 = 4;
/// A resample turns the grid as well, by the angle whose cos and sin are `extra.xy`.
pub(crate) const FLAG_ROTATE: u32 = 8;
/// The carried grid is turned (`turn`: the stroke's smear follows it): cell centres and the
/// lay-down go through its frame.
pub(crate) const FLAG_TURNED: u32 = 16;
/// Alpha lock: the lay-down keeps every pixel's alpha (`wet::kernels::lock_alpha`).
pub(crate) const FLAG_ALPHA_LOCK: u32 = 32;

/// One entry of the per-stamp parameter table. The WGSL `Stamp` struct has exactly this layout.
#[repr(C, align(16))]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct GpuStamp {
    /// Stamp centre (canvas px), and how far the brush moved since the previous stamp.
    pub pos: [f32; 4],
    /// Footprint: the canvas pixels the brush touches (clipped).
    pub fp: [i32; 4],
    /// Soften: the region the blur is made for (footprint plus its radius, clipped).
    pub sb: [i32; 4],
    /// Brush size (px), roundness, hardness, strength (the opacity setting).
    pub shape: [f32; 4],
    /// Stamp spacing in brush sizes, pickup share, slide in cells (x, y).
    pub amounts: [f32; 4],
    /// Canvas px per cell, cells across, kind (0 smear, 1 mix, 2 soften), space (0 standard, 1 light, 2 paint).
    pub grid: [u32; 4],
    /// Canvas width in tiles (engine fills), flags, carry cell to read from, carry cell to write to.
    pub misc: [u32; 4],
    /// Canvas width, height, first word of this stamp's gather output, scratch region size (engine fills).
    pub canvas: [u32; 4],
    /// Mix: direction x, y of travel, mix share; Soften: direction x, y, sigma, taps either side.
    pub extra: [f32; 4],
    /// The carried grid's top-left corner (canvas px, whole cells) at this stamp and at the
    /// previous one (where Smear takes fresh paint from).
    pub org: [f32; 4],
    /// The brush colour in the mixing space (premultiplied).
    pub ink: [f32; 4],
    /// x: share of the brush colour loaded into the carried paint; y: Soften along the direction
    /// only (motion blur); z: Soften, 1 / the sum of the Gaussian's weights; w: the painted
    /// layer's opacity, with `FLAG_SOURCE` (engine fills).
    pub tex: [f32; 4],
    /// The footprint: cos and sin of the angle it is turned by, its aspect, an image tip (> 0).
    pub tip: [f32; 4],
    /// The carried grid's turn (with `FLAG_TURNED`): cos and sin of its angle now and at the
    /// previous stamp (wet.rs `carry_angle`).
    pub turn: [f32; 4],
    /// Paper grain: strength, 1 / texel size (canvas px); z: contour smoothing (> 0: four
    /// samples per pixel, else its centre, as `tip::coverage`); w: the stroke's rounding seed
    /// (`blend::threshold`), its u32 bits.
    pub grain: [f32; 4],
}

/// One stamp (or pick-up, or resample) and the dispatches it needs.
#[derive(Clone, Copy)]
pub(crate) struct Job {
    pub stamp: GpuStamp,
    pub ops: u32,
    /// The canvas region whose pixels the job reads (must be resident).
    pub read: IRect,
}

// ---- shader ---------------------------------------------------------------------------------------

const SMUDGE_WGSL: &str = include_str!("gpu_wet/smudge.wgsl");

fn shader_source() -> String {
    [crate::brush::gpu_ink::COVERAGE_WGSL, crate::brush::gpu_ink::TIP_WGSL, &crate::brush::pigment::wgsl(), crate::blend::THRESHOLD_WGSL, SMUDGE_WGSL].concat()
}

// ---- pipelines (built once, on the device-init thread) -----------------------------------------------------

const K_RESAMPLE: usize = 0;
const K_SMEAR: usize = 1;
const K_MIX_PARTIAL: usize = 2;
const K_MIX_APPLY: usize = 3;
const K_SOFT_LOAD: usize = 4;
const K_SOFT_H: usize = 5;
const K_SOFT_V: usize = 6;
const K_LAY: usize = 7;
const K_ADVANCE: usize = 8;
const K_GATHER: usize = 9;
const ENTRIES: [&str; 10] =
    ["resample", "smear_update", "mix_partial", "mix_apply", "soften_load", "soften_h", "soften_v", "lay", "advance", "gather_px"];

pub(crate) struct Pipelines {
    pipes: Vec<wgpu::ComputePipeline>,
    /// The one bind group layout every kernel shares (so a pass binds its resources once and
    /// then only switches kernels: two calls per dispatch instead of three).
    layout: wgpu::BindGroupLayout,
}

impl Pipelines {
    /// None (with a note on stderr) if the shader or pipelines do not validate on this device; the
    /// Blend tool then keeps using its CPU engine.
    pub(crate) fn new(device: &wgpu::Device) -> Option<Self> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku blend tool WGSL"),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(shader_source())),
        });
        let storage = |binding: u32, read_only: bool| storage_entry(binding, wgpu::ShaderStages::COMPUTE, read_only);
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku blend bindings"),
            entries: &[
                storage(0, false),
                storage(1, true),
                storage(2, true),
                storage(3, false),
                storage(4, true),
                storage(5, false),
                storage(6, false),
                storage(7, false),
                storage(8, true),
                storage(9, true),
                storage(10, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("inku blend pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipes: Vec<wgpu::ComputePipeline> = ENTRIES
            .iter()
            .map(|&name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: Some(&pipeline_layout),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        if let Some(error) = pollster::block_on(scope.pop()) {
            crate::log::warn(format!("GPU blend shaders failed to validate ({error}); the Blend tool stays on the CPU"));
            return None;
        }
        Some(Self { pipes, layout })
    }
}

// ---- the per-stroke engine ---------------------------------------------------------------------------------------

fn buf(device: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: size.max(16), usage, mapped_at_creation: false })
}

const STORAGE_RW: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_DST).union(wgpu::BufferUsages::COPY_SRC);

fn groups(n: u32) -> u32 {
    n.div_ceil(16)
}

pub(crate) struct SmudgeGpu {
    ctx: Arc<GpuContext>,
    w: i32,
    h: i32,
    tiles_w: u32,
    sel_active: bool,
    /// The layers around the painted one, when picking up from them (`src`, one slot per tile).
    source: Option<Arc<PickupSource>>,
    /// Canvas tile -> resident slot.
    slot_of: Vec<u32>,
    used: u32,
    cap: u32,
    max_slots: u32,
    state: wgpu::Buffer,
    sel: wgpu::Buffer,
    src: wgpu::Buffer,
    /// The stroke's tip image (`GpuContext::tip_buffer`; a stand-in for the analytic shape).
    tip: Arc<wgpu::Buffer>,
    table: wgpu::Buffer,
    carry: wgpu::Buffer,
    ctl: wgpu::Buffer,
    stamps: wgpu::Buffer,
    scratch: wgpu::Buffer,
    /// Size of each of the two scratch regions, in `vec4`s.
    scratch_cap: u32,
    out_px: wgpu::Buffer,
    /// Submits whose pixels are on their way back: each one's gathered rectangle (see `collect`).
    readbacks: Readbacks<IRect>,
    /// Keep a GPU-side copy of every submit's results for `take_outputs` (the GPU canvas writes
    /// them into its resident tiles, so a blend shows this frame, before the readback lands).
    capture: bool,
    outputs: Vec<BrushOutput>,
    /// One bind group per pipeline; empty after any buffer was replaced.
    bind_groups: Vec<wgpu::BindGroup>,
    tile_px: Vec<u32>,
    tile_words: Vec<u32>,
    sel_words: Vec<u32>,
    stamp_buf: Vec<GpuStamp>,
}

impl SmudgeGpu {
    /// A resident engine for this document, if the device and its Blend pipelines are ready.
    pub(crate) fn try_new(doc: &Doc, source: Option<Arc<PickupSource>>, shape: crate::brush::texture::TipShape) -> Option<Self> {
        let ctx = crate::gpu::shared_context()?;
        ctx.smudge.as_ref()?;
        let (w, h) = (doc.width(), doc.height());
        if w <= 0 || h <= 0 {
            return None;
        }
        let tiles_w = (w as u32).div_ceil(TILE as u32);
        let tiles_h = (h as u32).div_ceil(TILE as u32);
        let limits = ctx.device.limits();
        let max_bytes = limits.max_storage_buffer_binding_size.min(limits.max_buffer_size);
        let max_slots = (max_bytes / STATE_SLOT_BYTES).min(1 << 20) as u32;
        if max_slots < 4 {
            return None;
        }
        let sel_active = doc.selection().is_active();
        let cap = INITIAL_SLOTS.min(max_slots);
        let d = &ctx.device;
        let state = buf(d, "inku blend tiles", cap as u64 * STATE_SLOT_BYTES, STORAGE_RW);
        let sel = buf(d, "inku blend selection", if sel_active { cap as u64 * SEL_SLOT_BYTES } else { 16 }, STORAGE_RW);
        // (A slot of the layers around is smaller than one of `state`: `max_slots` holds for it.)
        let src = buf(d, "inku blend layers around", if source.is_some() { cap as u64 * SRC_SLOT_BYTES } else { 16 }, STORAGE_RW);
        let table = buf(d, "inku blend tile table", tiles_w as u64 * tiles_h as u64 * 4, STORAGE_RW);
        let carry = buf(d, "inku blend carry", 2 * CARRY_HALF as u64 * 16, STORAGE_RW);
        let ctl = buf(d, "inku blend control", (SPAN0 as u64 + 2 * h as u64) * 4, STORAGE_RW);
        let stamps = buf(d, "inku blend stamps", 4096, STORAGE_RW);
        let tip = ctx.tip_buffer(shape);
        let scratch = buf(d, "inku blend scratch", (SCRATCH_HEAD as u64 + 2) * 16, STORAGE_RW);
        let out_px = buf(d, "inku blend gather", 4096, STORAGE_RW);
        Some(Self {
            ctx,
            w,
            h,
            tiles_w,
            sel_active,
            source,
            slot_of: vec![NO_SLOT; (tiles_w * tiles_h) as usize],
            used: 0,
            cap,
            max_slots,
            state,
            sel,
            src,
            tip,
            table,
            carry,
            ctl,
            stamps,
            scratch,
            scratch_cap: 1,
            out_px,
            readbacks: Readbacks::new("inku blend readback"),
            capture: false,
            outputs: Vec::new(),
            bind_groups: Vec::new(),
            tile_px: Vec::new(),
            tile_words: Vec::new(),
            sel_words: Vec::new(),
            stamp_buf: Vec::new(),
        })
    }

    fn grow(&mut self, needed: u32) -> Result<(), ()> {
        if needed > self.max_slots {
            return Err(());
        }
        let target = self.cap.saturating_mul(2).max(needed).min(self.max_slots);
        let d = &self.ctx.device;
        let state = buf(d, "inku blend tiles", target as u64 * STATE_SLOT_BYTES, STORAGE_RW);
        let sel = if self.sel_active { buf(d, "inku blend selection", target as u64 * SEL_SLOT_BYTES, STORAGE_RW) } else { buf(d, "inku blend selection", 16, STORAGE_RW) };
        let src = buf(d, "inku blend layers around", if self.source.is_some() { target as u64 * SRC_SLOT_BYTES } else { 16 }, STORAGE_RW);
        if self.used > 0 {
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku blend tile growth") });
            enc.copy_buffer_to_buffer(&self.state, 0, &state, 0, self.used as u64 * STATE_SLOT_BYTES);
            if self.sel_active {
                enc.copy_buffer_to_buffer(&self.sel, 0, &sel, 0, self.used as u64 * SEL_SLOT_BYTES);
            }
            if self.source.is_some() {
                enc.copy_buffer_to_buffer(&self.src, 0, &src, 0, self.used as u64 * SRC_SLOT_BYTES);
            }
            self.ctx.queue.submit([enc.finish()]);
        }
        self.state = state;
        self.sel = sel;
        self.src = src;
        self.cap = target;
        self.bind_groups.clear();
        Ok(())
    }

    /// Make every canvas tile under `rect` resident: its current pixels (and, with a selection, its
    /// selection bits) go to the device, once.
    fn ensure_resident(&mut self, doc: &Doc, rect: IRect) -> Result<(), ()> {
        let r = IRect { x0: rect.x0.max(0), y0: rect.y0.max(0), x1: rect.x1.min(self.w), y1: rect.y1.min(self.h) };
        if r.x0 >= r.x1 || r.y0 >= r.y1 {
            return Ok(());
        }
        let ts = TILE as i32;
        for ty in r.y0 / ts..=(r.y1 - 1) / ts {
            for tx in r.x0 / ts..=(r.x1 - 1) / ts {
                let tile = ty as usize * self.tiles_w as usize + tx as usize;
                if self.slot_of[tile] != NO_SLOT {
                    continue;
                }
                if self.used >= self.cap {
                    self.grow(self.used + 1)?;
                }
                let slot = self.used;
                self.tile_px.resize(TILE_PIXELS, 0);
                for ly in 0..TILE {
                    let from = ly * TILE;
                    doc.read_row(ty * ts + ly as i32, tx * ts, &mut self.tile_px[from..from + TILE], false);
                }
                // Fresh device buffers read as zero, so a blank tile needs no upload at all.
                if self.tile_px.iter().any(|&p| p != 0) {
                    self.tile_words.clear();
                    self.tile_words.resize(TILE_PIXELS * 3, 0);
                    for (i, &p) in self.tile_px.iter().enumerate() {
                        self.tile_words[i * 3] = p;
                    }
                    self.ctx.queue.write_buffer(&self.state, slot as u64 * STATE_SLOT_BYTES, bytemuck::cast_slice(&self.tile_words));
                }
                if self.sel_active {
                    self.sel_words.clear();
                    self.sel_words.resize(SEL_SLOT_WORDS, 0);
                    let xa = tx * ts;
                    let xb = (xa + ts).min(self.w);
                    for ly in 0..TILE {
                        let y = ty * ts + ly as i32;
                        if y >= self.h {
                            break;
                        }
                        let words = &mut self.sel_words;
                        doc.selection().runs(y, xa, xb, &mut |a, b| {
                            for x in a..b {
                                let local = ly * TILE + (x - xa) as usize;
                                words[local >> 5] |= 1 << (local & 31);
                            }
                        });
                    }
                    self.ctx.queue.write_buffer(&self.sel, slot as u64 * SEL_SLOT_BYTES, bytemuck::cast_slice(&self.sel_words));
                }
                if let Some(src) = &self.source {
                    // The layers around, for the pick-ups (`seen_at`): below and above, interleaved.
                    if let (b, a) = src.tile(tx, ty) && (b.is_some() || a.is_some()) {
                        self.tile_words.clear();
                        self.tile_words.resize(TILE_PIXELS * 2, 0);
                        for i in 0..TILE_PIXELS {
                            self.tile_words[i * 2] = b.map_or(0, |t| t[i]);
                            self.tile_words[i * 2 + 1] = a.map_or(0, |t| t[i]);
                        }
                        self.ctx.queue.write_buffer(&self.src, slot as u64 * SRC_SLOT_BYTES, bytemuck::cast_slice(&self.tile_words));
                    }
                }
                self.ctx.queue.write_buffer(&self.table, tile as u64 * 4, bytemuck::bytes_of(&(slot + 1)));
                self.slot_of[tile] = slot;
                self.used += 1;
            }
        }
        Ok(())
    }

    /// Everything that can fail or allocate, before encoding: residency of every region the jobs
    /// read, scratch and gather capacity, bind groups.
    pub(crate) fn prepare(&mut self, doc: &Doc, jobs: &[Job], gather: Option<IRect>) -> Result<(), ()> {
        let mut soften_area = 0u64;
        for job in jobs {
            self.ensure_resident(doc, job.read)?;
            if job.ops & OP_SOFTEN != 0 {
                let (sw, sh) = ((job.stamp.sb[2] - job.stamp.sb[0]).max(0) as u64, (job.stamp.sb[3] - job.stamp.sb[1]).max(0) as u64);
                soften_area = soften_area.max(sw * sh);
            }
        }
        if let Some(r) = gather {
            self.ensure_resident(doc, r)?;
        }
        let d = &self.ctx.device;
        if soften_area > self.scratch_cap as u64 {
            let cap = soften_area.next_power_of_two().min(u32::MAX as u64 / 4);
            if (SCRATCH_HEAD as u64 + 2 * cap) * 16 > self.ctx.device.limits().max_storage_buffer_binding_size {
                return Err(());
            }
            self.scratch = buf(d, "inku blend scratch", (SCRATCH_HEAD as u64 + 2 * cap) * 16, STORAGE_RW);
            self.scratch_cap = cap as u32;
            self.bind_groups.clear();
        }
        let table_bytes = (jobs.len() as u64 + 1) * std::mem::size_of::<GpuStamp>() as u64;
        if self.stamps.size() < table_bytes {
            self.stamps = buf(d, "inku blend stamps", table_bytes.next_power_of_two(), STORAGE_RW);
            self.bind_groups.clear();
        }
        if let Some(r) = gather {
            let words = (r.x1 - r.x0).max(0) as u64 * (r.y1 - r.y0).max(0) as u64;
            if self.out_px.size() < words * 4 {
                self.out_px = buf(d, "inku blend gather", (words * 4).next_power_of_two(), STORAGE_RW);
                self.bind_groups.clear();
            }
        }
        self.ensure_bind_groups()
    }

    fn ensure_bind_groups(&mut self) -> Result<(), ()> {
        if !self.bind_groups.is_empty() {
            return Ok(());
        }
        let layout = &self.ctx.smudge.as_ref().ok_or(())?.layout;
        let mut made = Vec::with_capacity(1);
        {
            made.push(self.ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku blend bindings"),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: self.state.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: self.sel.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: self.table.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: self.carry.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: self.stamps.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: self.ctl.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: self.scratch.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: self.out_px.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: self.src.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: self.tip.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: self.ctx.grain_buffer().as_entire_binding() },
                ],
            }));
        }
        self.bind_groups = made;
        Ok(())
    }

    /// Run `jobs` in order in one compute pass and one submit. With `gather`, the pixels of that
    /// rectangle are copied back without waiting for them: `collect` hands them over once they
    /// have arrived. `prepare` must have been called with the same arguments.
    ///
    /// Nothing a later submit computes depends on a readback (the stroke's pixels and the carried
    /// paint stay on the device, and a tile is made resident from the document before the
    /// device ever writes it), so the results only feed the document and can lag behind safely.
    pub(crate) fn execute(&mut self, jobs: &[Job], gather: Option<IRect>) -> Result<(), ()> {
        if jobs.is_empty() && gather.is_none() {
            return Ok(());
        }
        let ctx = self.ctx.clone();
        let pipes = &ctx.smudge.as_ref().ok_or(())?.pipes;
        if self.bind_groups.len() != 1 {
            return Err(());
        }
        let patch = |mut s: GpuStamp, this: &Self| {
            s.misc[0] = this.tiles_w;
            if this.sel_active {
                s.misc[1] |= FLAG_SELECTION;
            }
            if let Some(src) = &this.source {
                s.misc[1] |= FLAG_SOURCE;
                s.tex[3] = src.opacity;
            }
            s.canvas = [this.w as u32, this.h as u32, 0, this.scratch_cap];
            s
        };
        self.stamp_buf.clear();
        for j in jobs {
            let s = patch(j.stamp, self);
            self.stamp_buf.push(s);
        }
        if let Some(r) = gather {
            let mut s = GpuStamp::zeroed();
            s.fp = [r.x0, r.y0, r.x1, r.y1];
            let s = patch(s, self);
            self.stamp_buf.push(s);
        }
        ctx.queue.write_buffer(&self.stamps, 0, bytemuck::cast_slice(&self.stamp_buf));

        let max_groups = ctx.device.limits().max_compute_workgroups_per_dimension;
        let mut enc = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku blend encoder") });
        enc.clear_buffer(&self.ctl, 0, Some(4));
        if let Some(r) = gather {
            enc.clear_buffer(&self.ctl, (SPAN0 as u64 + 2 * r.y0 as u64) * 4, Some((r.y1 - r.y0) as u64 * 8));
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku blend stamps"), timestamp_writes: None });
            // Every kernel shares one layout: the resources are bound once for the whole pass.
            // (Encoding is most of the CPU cost of a blend event, and a smear has several
            // dispatches per stamp.)
            pass.set_bind_group(0, &self.bind_groups[0], &[]);
            let mut bound = usize::MAX;
            let mut run = |pass: &mut wgpu::ComputePass<'_>, k: usize, x: u32, y: u32| -> bool {
                if x == 0 || y == 0 {
                    return true;
                }
                if x > max_groups || y > max_groups {
                    return false;
                }
                if bound != k {
                    pass.set_pipeline(&pipes[k]);
                    bound = k;
                }
                pass.dispatch_workgroups(x, y, 1);
                true
            };
            for job in jobs {
                let s = &job.stamp;
                let mut ok = true;
                if job.ops & OP_RESAMPLE != 0 {
                    ok &= run(&mut pass, K_RESAMPLE, groups(s.grid[1]), groups(s.grid[1]));
                }
                if job.ops & OP_SMEAR_UPDATE != 0 {
                    ok &= run(&mut pass, K_SMEAR, groups(s.grid[1]), groups(s.grid[1]));
                }
                if job.ops & OP_MIX != 0 {
                    ok &= run(&mut pass, K_MIX_PARTIAL, 16, 1);
                    ok &= run(&mut pass, K_MIX_APPLY, 1, 1);
                }
                if job.ops & OP_SOFTEN != 0 {
                    let (sw, sh) = ((s.sb[2] - s.sb[0]).max(0) as u32, (s.sb[3] - s.sb[1]).max(0) as u32);
                    ok &= run(&mut pass, K_SOFT_LOAD, groups(sw), groups(sh));
                    ok &= run(&mut pass, K_SOFT_H, groups(sw), groups(sh));
                    ok &= run(&mut pass, K_SOFT_V, groups(sw), groups(sh));
                }
                if job.ops & OP_LAY != 0 {
                    let (fw, fh) = ((s.fp[2] - s.fp[0]).max(0) as u32, (s.fp[3] - s.fp[1]).max(0) as u32);
                    ok &= run(&mut pass, K_LAY, groups(fw), groups(fh));
                }
                ok &= run(&mut pass, K_ADVANCE, 1, 1);
                if !ok {
                    return Err(());
                }
            }
            if let Some(r) = gather
                && !run(&mut pass, K_GATHER, groups((r.x1 - r.x0) as u32), groups((r.y1 - r.y0) as u32)) {
                    return Err(());
                }
        }
        let Some(r) = gather else {
            ctx.queue.submit([enc.finish()]);
            return Ok(());
        };
        let (gw, gh) = ((r.x1 - r.x0) as u64, (r.y1 - r.y0) as u64);
        let px_bytes = gw * gh * 4;
        let span_bytes = gh * 8;
        let span_at = (SPAN0 as u64 + 2 * r.y0 as u64) * 4;
        // The next submit overwrites `out_px` and the spans, which is fine: queue order runs these
        // copies first. Only the readback buffer must be this submit's own.
        let staging = self.readbacks.staging(&self.ctx.device, px_bytes + span_bytes);
        enc.copy_buffer_to_buffer(&self.out_px, 0, &staging, 0, px_bytes);
        enc.copy_buffer_to_buffer(&self.ctl, span_at, &staging, px_bytes, span_bytes);
        if self.capture {
            // The GPU-side copy for `take_outputs`: the same bytes the readback gets.
            let buffer = buf(&ctx.device, "inku captured blend results", px_bytes + span_bytes, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
            enc.copy_buffer_to_buffer(&self.out_px, 0, &buffer, 0, px_bytes);
            enc.copy_buffer_to_buffer(&self.ctl, span_at, &buffer, px_bytes, span_bytes);
            let chunk = OutputChunk { rect: r, painted_word: 0, span_word: (px_bytes / 4) as u32, span_x0: 0 };
            self.outputs.push(BrushOutput { buffer, chunks: vec![chunk] });
        }
        ctx.queue.submit([enc.finish()]);

        self.readbacks.push(staging, px_bytes + span_bytes, r);
        Ok(())
    }

    /// Whether results of earlier submits are still on their way.
    pub(crate) fn has_pending(&self) -> bool {
        !self.readbacks.is_empty()
    }

    /// Bring finished submits home: `visit` gets, oldest first, the gathered rectangle of every
    /// submit whose readback has arrived, its pixels row-major and the per-row spans
    /// `[~min_x, max_x + 1]` (canvas x; `max_x + 1 == 0` = nothing changed on that row). Applying
    /// them in submit order gives the same document as waiting for each submit in turn. `mode`
    /// says whether to wait for the device (see `crate::gpu_readback::Collect`). On error the remaining results
    /// are dropped.
    pub(crate) fn collect(&mut self, mode: Collect, visit: &mut dyn FnMut(&IRect, &[u32], &[u32])) -> Result<(), ()> {
        self.readbacks.collect(&self.ctx.instance, mode, |view, rect| {
            let words: &[u32] = bytemuck::cast_slice(view);
            let (w, h) = ((rect.x1 - rect.x0) as usize, (rect.y1 - rect.y0) as usize);
            visit(rect, &words[..w * h], &words[w * h..w * h + h * 2]);
            Ok(())
        })
    }

    /// Keep (or stop keeping) a GPU-side copy of each submit's results (see `capture`).
    pub(crate) fn set_capture(&mut self, on: bool) {
        self.capture = on;
        if !on {
            self.outputs.clear();
        }
    }

    /// The results captured since the last call, oldest first.
    pub(crate) fn take_outputs(&mut self) -> Vec<BrushOutput> {
        std::mem::take(&mut self.outputs)
    }
}
