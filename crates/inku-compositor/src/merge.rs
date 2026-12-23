//! The layer merge: the visible layers of a tile position stacked into one full-resolution
//! picture (the canvas's *projection*), GPU to GPU, with the CPU's own byte maths
//! (`doc::layer_over`): the projection is the very picture a save flattens.
//!
//! Why a projection: a zoomed-out picture of each layer turns the share of a screen pixel a
//! line covers into translucency, and translucent copies stack (two copies of an opaque 1 px
//! line at 1/2 show at 75% instead of 50%). Merged first and then reduced, two copies are one
//! line at every zoom, and any future way of stacking layers (blend modes, groups, masks) is
//! right at every zoom by being written once, here.
//!
//! Each layer is given as its *sources* around the tile position: its own tiles, without a
//! border (`SOURCE` slots), of the position and its 8 neighbours, each a slot, one colour (a
//! shared one-colour tile takes no video memory) or blank. The merge reads the canvas around
//! the tile from them, the canvas's edge repeated outward (`doc::picture_clamp`), so the merged
//! picture is the flattened canvas around the tile, gutter included, ready to be reduced like
//! any tile.
//!
//! The atlas pages are separate textures, so layers are laid on one depth at a time: for each
//! depth one dispatch per source page that depth reads from (one of them also lays the
//! one-colour sources), over a per-job accumulator (premultiplied RGBA8 in a word), then one
//! store per target page.

use super::*;

const MERGE_WGSL: &str = include_str!("merge.wgsl");

/// Accumulator bytes per submit: about 200 whole tiles (bigger batches are split).
const MERGE_BATCH_BYTES: u64 = 64 << 20;

/// One of a layer's tiles as a merge reads it.
#[derive(Clone, Copy)]
pub enum MergeSource<'a> {
    /// Nothing there.
    Blank,
    /// One colour everywhere (premultiplied RGBA8, as the document stores it).
    Colour(u32),
    /// Its pixels, in a `SOURCE` slot (current).
    Slot(&'a GpuSlot),
}

/// One layer of a merge, bottom to top.
pub struct MergeLayer<'a> {
    /// The layer's opacity (0..=1; at 1 its pixels are taken as they are).
    pub opacity: f64,
    /// Its tiles around the position, row by row: (tx - 1, ty - 1), (tx, ty - 1), ... (tx + 1,
    /// ty + 1). Those outside the grid are never read (the edge is repeated instead).
    pub sources: [MergeSource<'a>; 9],
}

/// One tile position to merge.
pub struct MergeJob<'a> {
    /// Its full-resolution projection slot (level 0).
    pub target: &'a GpuSlot,
    /// The tile position.
    pub tile: (i32, i32),
    /// The part of the picture to merge (picture coordinates, inside 0..BUF): the rest of the
    /// target is left as it is.
    pub region: inku_core::raster::IRect,
    pub layers: Vec<MergeLayer<'a>>,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct JobUniform {
    target: u32,
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    acc: u32,
    layers: u32,
    count: u32,
    tx: i32,
    ty: i32,
    canvas_w: i32,
    canvas_h: i32,
}

/// Entries per layer of a job: 9 source codes and the opacity table (see `merge.wgsl`).
const LAYER_ENTRIES: usize = 10;

/// A one-colour source's code: this bit, and where its colour is in the tables buffer.
const CONST: u32 = 0x8000_0000;

/// No source page: a step that only lays one-colour sources (bound to `Merge::empty`).
const NO_PAGE: u16 = u16::MAX;

/// The merge's pipelines and layouts, made on first use.
pub(super) struct Merge {
    merge: wgpu::ComputePipeline,
    store: wgpu::ComputePipeline,
    data_layout: wgpu::BindGroupLayout,
    source_layout: wgpu::BindGroupLayout,
    target_layout: wgpu::BindGroupLayout,
    /// Kept between calls (a stroke merges every frame; making them each time cost the UI
    /// thread a few hundred microseconds): the buffers, grown as needed, and their bind group.
    buffers: Option<MergeBuffers>,
    /// Per source page: its bind group as a source (none once released, see `forget_page`).
    sources: Vec<Option<wgpu::BindGroup>>,
    /// Per level-0 page: its bind group as a target.
    targets: Vec<Option<wgpu::BindGroup>>,
    /// A source page of one texel, bound by steps that read no page (one-colour sources only).
    empty: wgpu::BindGroup,
}

/// The merge's buffers (see `Merge::buffers`), with their sizes in bytes.
struct MergeBuffers {
    jobs: (wgpu::Buffer, u64),
    entries: (wgpu::Buffer, u64),
    luts: (wgpu::Buffer, u64),
    acc: (wgpu::Buffer, u64),
    steps: (wgpu::Buffer, u64),
    data: wgpu::BindGroup,
}

impl Merge {
    /// Buffers holding at least these many bytes (grown to the next power of two, never shrunk),
    /// and the bind group of them.
    fn ensure_buffers(&mut self, device: &wgpu::Device, need: [u64; 5]) {
        let fits = self.buffers.as_ref().is_some_and(|b| {
            [b.jobs.1, b.entries.1, b.luts.1, b.acc.1, b.steps.1].iter().zip(need).all(|(&have, need)| have >= need)
        });
        if !fits {
            let old = self.buffers.take();
            let have = old.as_ref().map_or([0; 5], |b| [b.jobs.1, b.entries.1, b.luts.1, b.acc.1, b.steps.1]);
            let size = |i: usize| need[i].max(have[i]).max(256).next_power_of_two();
            let buffer = |label: &str, size: u64, usage: wgpu::BufferUsages| {
                (device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size, usage: usage | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false }), size)
            };
            let storage = wgpu::BufferUsages::STORAGE;
            let jobs = buffer("inku layer merge jobs", size(0), storage);
            let entries = buffer("inku layer merge entries", size(1), storage);
            let luts = buffer("inku layer merge opacity tables", size(2), storage);
            let acc = buffer("inku layer merge accumulators", size(3), storage);
            let steps = buffer("inku layer merge steps", size(4), wgpu::BufferUsages::UNIFORM);
            let data = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku layer merge data"),
                layout: &self.data_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: jobs.0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: entries.0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: luts.0.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: acc.0.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &steps.0, offset: 0, size: wgpu::BufferSize::new(16) }),
                    },
                ],
            });
            self.buffers = Some(MergeBuffers { jobs, entries, luts, acc, steps, data });
        }
    }

    /// The bind groups of every source page and level-0 page, made for those new since last time.
    fn page_groups(&mut self, device: &wgpu::Device, sources: &Pages, targets: &Pages) {
        let group = |page: &Page, layout: &wgpu::BindGroupLayout, binding: u32| {
            let view = page.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku layer merge page"),
                layout,
                entries: &[wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(&view) }],
            })
        };
        for (groups, pages, layout, binding) in
            [(&mut self.sources, sources, &self.source_layout, 0), (&mut self.targets, targets, &self.target_layout, 1)]
        {
            groups.resize(pages.places(), None);
            for (i, slot) in groups.iter_mut().enumerate().filter(|(_, slot)| slot.is_none()) {
                *slot = pages.get(i).map(|page| group(page, layout, binding));
            }
        }
    }

    /// Page `page` of family `exp` was released: its bind group must not keep it alive.
    pub(super) fn forget_page(&mut self, exp: u8, page: usize) {
        let groups = match exp {
            SOURCE => &mut self.sources,
            0 => &mut self.targets,
            _ => return,
        };
        if let Some(group) = groups.get_mut(page) {
            *group = None;
        }
    }
}

impl Merge {
    fn new(device: &wgpu::Device) -> Result<Merge, String> {
        use inku_gpu::util::storage_entry;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inku layer merge"),
            source: wgpu::ShaderSource::Wgsl(format!("const TILE: i32 = {};\nconst GUTTER: i32 = {};\n{MERGE_WGSL}", inku_doc::TILE, inku_doc::GUTTER).into()),
        });
        let compute = wgpu::ShaderStages::COMPUTE;
        let data_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku layer merge data"),
            entries: &[
                storage_entry(0, compute, true),
                storage_entry(1, compute, true),
                storage_entry(2, compute, true),
                storage_entry(3, compute, false),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: compute,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(16),
                    },
                    count: None,
                },
            ],
        });
        let source_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku layer merge source page"),
            entries: &[inku_gpu::util::texture_entry(0, compute, wgpu::TextureViewDimension::D2Array, false)],
        });
        let target_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("inku layer merge target page"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: compute,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                },
                count: None,
            }],
        });
        let pipeline = |entry: &str, page_layout: &wgpu::BindGroupLayout| {
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("inku layer merge"),
                bind_group_layouts: &[Some(&data_layout), Some(page_layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("inku layer merge"),
                layout: Some(&layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let merge = pipeline("merge", &source_layout);
        let store = pipeline("store", &target_layout);
        let empty = {
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("inku layer merge empty source"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            let view = texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("inku layer merge empty source"),
                layout: &source_layout,
                entries: &[wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) }],
            })
        };
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.to_string());
        }
        Ok(Merge { merge, store, data_layout, source_layout, target_layout, buffers: None, sources: Vec::new(), targets: Vec::new(), empty })
    }
}

/// The opacity table of `opacity` (see `merge.wgsl`): `doc::at_opacity` of every channel value.
fn opacity_table(opacity: f64) -> [u32; 64] {
    let mut words = [0u32; 64];
    for c in 0..256usize {
        words[c / 4] |= (inku_doc::at_opacity(c as u8, opacity) as u32) << ((c % 4) * 8);
    }
    words
}

impl GpuCanvas {
    /// Whether `merge_layers` can be used (its pipelines are made on the first call).
    pub fn can_merge(&mut self) -> bool {
        if self.merge.is_none() && !self.merge_failed {
            match Merge::new(&self.context.device) {
                Ok(merge) => self.merge = Some(merge),
                Err(error) => {
                    inku_diag::log::warn(format!("GPU layer merge unavailable ({error})"));
                    self.merge_failed = true;
                }
            }
        }
        self.merge.is_some()
    }

    /// Merge each job's layers into its target (see the module notes), GPU to GPU, on a canvas
    /// of `canvas` pixels: queued after everything submitted so far, so a reduction or a frame
    /// that follows sees it. Targets must be of level 0, source slots of `SOURCE`. False if
    /// nothing was done.
    pub fn merge_layers(&mut self, jobs: &[MergeJob<'_>], canvas: (i32, i32)) -> bool {
        let sources_ok = |layer: &MergeLayer<'_>| layer.sources.iter().all(|s| !matches!(s, MergeSource::Slot(slot) if slot.exp != SOURCE));
        if canvas.0 <= 0 || canvas.1 <= 0 || jobs.iter().any(|job| job.target.exp != 0 || !job.layers.iter().all(sources_ok)) {
            return false;
        }
        if !self.can_merge() {
            return false;
        }
        // The sources and the targets' untouched parts must be complete.
        self.flush_uploads();
        let mut start = 0;
        while start < jobs.len() {
            let mut end = start;
            let mut bytes = 0u64;
            while end < jobs.len() {
                let r = jobs[end].region;
                let area = ((r.x1 - r.x0).max(0) as u64) * ((r.y1 - r.y0).max(0) as u64) * 4;
                if end > start && bytes + area > MERGE_BATCH_BYTES {
                    break;
                }
                bytes += area;
                end += 1;
            }
            self.merge_batch(&jobs[start..end], canvas);
            start = end;
        }
        self.lists.borrow_mut().generation += 1;
        true
    }

    fn merge_batch(&mut self, jobs: &[MergeJob<'_>], canvas: (i32, i32)) {
        if self.merge.is_none() {
            return;
        }
        // (The buffers are written below: a merge still waiting to be sent must go first.)
        if self.merge_pending {
            self.flush_pending();
        }
        let code = |slot: &GpuSlot| ((slot.page as u32) << 16) | slot.layer as u32;
        // The jobs, their layer entries, one opacity table per distinct opacity, and the
        // one-colour sources' colours (after the tables, see below).
        let mut uniforms = Vec::with_capacity(jobs.len());
        let mut entries: Vec<u32> = Vec::new();
        let mut tables: Vec<(u64, u32)> = Vec::new();
        let mut luts: Vec<u32> = Vec::new();
        let mut colours: Vec<u32> = Vec::new();
        // (Entries that name a colour, to point past the tables once they are all in.)
        let mut colour_entries: Vec<usize> = Vec::new();
        // Per depth: the source pages it reads from, and whether it lays one-colour sources.
        let mut depth_pages: Vec<(std::collections::BTreeSet<u16>, bool)> = Vec::new();
        let mut target_pages = std::collections::BTreeSet::new();
        let mut acc_words = 0u32;
        let mut max = (1i32, 1i32);
        for job in jobs {
            let r = job.region;
            let (w, h) = ((r.x1 - r.x0).max(0), (r.y1 - r.y0).max(0));
            max = (max.0.max(w), max.1.max(h));
            let layers = entries.len() as u32;
            let mut count = 0u32;
            for layer in &job.layers {
                let opacity = if layer.opacity.is_finite() { layer.opacity.clamp(0.0, 1.0) } else { 1.0 };
                if opacity <= 0.0 || layer.sources.iter().all(|s| matches!(s, MergeSource::Blank)) {
                    continue;
                }
                if depth_pages.len() <= count as usize {
                    depth_pages.push(Default::default());
                }
                let depth = &mut depth_pages[count as usize];
                for source in &layer.sources {
                    match *source {
                        MergeSource::Blank => entries.push(NO_SLOT),
                        MergeSource::Colour(colour) => {
                            let at = colours.iter().position(|&c| c == colour).unwrap_or_else(|| {
                                colours.push(colour);
                                colours.len() - 1
                            });
                            colour_entries.push(entries.len());
                            entries.push(CONST | at as u32);
                            depth.1 = true;
                        }
                        MergeSource::Slot(slot) => {
                            entries.push(code(slot));
                            depth.0.insert(slot.page);
                        }
                    }
                }
                entries.push(if opacity >= 1.0 {
                    NO_SLOT
                } else {
                    let bits = opacity.to_bits();
                    match tables.iter().find(|(b, _)| *b == bits) {
                        Some(&(_, at)) => at,
                        None => {
                            let at = luts.len() as u32;
                            luts.extend_from_slice(&opacity_table(opacity));
                            tables.push((bits, at));
                            at
                        }
                    }
                });
                count += 1;
            }
            target_pages.insert(job.target.page);
            uniforms.push(JobUniform {
                target: code(job.target),
                x0: r.x0,
                y0: r.y0,
                w,
                h,
                acc: acc_words,
                layers,
                count,
                tx: job.tile.0,
                ty: job.tile.1,
                canvas_w: canvas.0,
                canvas_h: canvas.1,
            });
            acc_words += (w * h) as u32;
        }
        if acc_words == 0 {
            return;
        }
        let colours_at = luts.len() as u32;
        for i in colour_entries {
            entries[i] += colours_at;
        }
        luts.extend_from_slice(&colours);
        // One step per (depth, page) merged (the depth's first also lays its one-colour sources;
        // a depth with nothing else gets a step of its own) and per page stored, at the uniform
        // offset alignment.
        let device = &self.context.device;
        let align = device.limits().min_uniform_buffer_offset_alignment.max(16) as usize;
        let mut steps: Vec<(Option<u32>, u16, bool)> = Vec::new();
        for (depth, (pages, consts)) in depth_pages.iter().enumerate() {
            let depth = Some(depth as u32);
            match pages.iter().next() {
                None => steps.push((depth, NO_PAGE, *consts)),
                Some(_) => steps.extend(pages.iter().enumerate().map(|(i, &page)| (depth, page, *consts && i == 0))),
            }
        }
        steps.extend(target_pages.iter().map(|&page| (None, page, false)));
        let mut step_bytes = vec![0u8; steps.len() * align];
        for (i, (depth, page, consts)) in steps.iter().enumerate() {
            let words = [depth.unwrap_or(0), *page as u32, *consts as u32, 0];
            step_bytes[i * align..i * align + 16].copy_from_slice(bytemuck::cast_slice(&words));
        }
        let Some(merge) = self.merge.as_mut() else { return };
        merge.page_groups(device, &self.pages[SOURCE as usize], &self.pages[0]);
        let job_bytes: &[u8] = bytemuck::cast_slice(&uniforms);
        let need = [job_bytes.len() as u64, entries.len() as u64 * 4, luts.len() as u64 * 4, acc_words as u64 * 4, step_bytes.len() as u64];
        let queue = &self.context.queue;
        merge.ensure_buffers(device, need);
        let merge = &*merge;
        let Some(buffers) = merge.buffers.as_ref() else { return };
        queue.write_buffer(&buffers.jobs.0, 0, job_bytes);
        if !entries.is_empty() {
            queue.write_buffer(&buffers.entries.0, 0, bytemuck::cast_slice(&entries));
        }
        if !luts.is_empty() {
            queue.write_buffer(&buffers.luts.0, 0, bytemuck::cast_slice(&luts));
        }
        queue.write_buffer(&buffers.steps.0, 0, &step_bytes);
        let groups = ((max.0 as u32).div_ceil(16), (max.1 as u32).div_ceil(16), jobs.len() as u32);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku layer merge") });
        encoder.clear_buffer(&buffers.acc.0, 0, Some(acc_words as u64 * 4));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku layer merge"), timestamp_writes: None });
            for (i, &(depth, page, _)) in steps.iter().enumerate() {
                let page_group = match (depth, page) {
                    (Some(_), NO_PAGE) => Some(&merge.empty),
                    (Some(_), page) => merge.sources.get(page as usize).and_then(Option::as_ref),
                    (None, page) => merge.targets.get(page as usize).and_then(Option::as_ref),
                };
                let Some(page_group) = page_group else { continue };
                let pipeline = if depth.is_some() { &merge.merge } else { &merge.store };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &buffers.data, &[(i * align) as u32]);
                pass.set_bind_group(1, page_group, &[]);
                pass.dispatch_workgroups(groups.0, groups.1, groups.2);
            }
        }
        // (Sent with the canvas's next submit: see `GpuCanvas::pending`.)
        inku_gpu::note_next_submit(format!(
            "layer merge: {} tiles, {} layer reads, {} MB",
            jobs.len(),
            entries.len() / LAYER_ENTRIES,
            jobs.iter().map(|j| ((j.region.x1 - j.region.x0).max(0) as u64) * ((j.region.y1 - j.region.y0).max(0) as u64) * 4).sum::<u64>() >> 20
        ));
        self.pending.push(encoder.finish());
        self.merge_pending = true;
    }
}
