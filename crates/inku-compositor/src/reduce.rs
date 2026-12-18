//! Work on resident tiles GPU to GPU: reducing a zoom level from the full-resolution
//! picture, and scattering a brush stroke's results into the tiles it changed.

use super::*;

/// Writes a brush submit's results (see `inku_brush::gpu_ink::BrushOutput`) into the resident full-resolution
/// document tiles of the atlas: every changed pixel into its own tile and into the gutter of each
/// neighbour whose picture's border shows it (the border `doc::TileWindow` builds on upload). One
/// workgroup layer per chunk; tiles whose slot is on another page are left for that page's
/// dispatch.
pub(super) const SCATTER_SHADER: &str = include_str!("scatter.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ScatterUniform {
    pub(super) tiles_w: u32,
    pub(super) tiles_h: u32,
    pub(super) page: u32,
    pub(super) tile: i32,
    pub(super) gutter: i32,
    pub(super) buf: i32,
    pub(super) canvas_w: i32,
    pub(super) canvas_h: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct ScatterChunk {
    pub(super) x0: i32,
    pub(super) y0: i32,
    pub(super) w: i32,
    pub(super) h: i32,
    pub(super) painted: u32,
    pub(super) spans: u32,
    pub(super) span_shift: i32,
    pub(super) pad: u32,
}

/// No resident slot for this tile in a scatter table.
pub const NO_SLOT: u32 = u32::MAX;

impl GpuCanvas {
    /// Whether `reduce_into` and `reduce_resident` can be used for this filter (smooth =
    /// Lanczos3, otherwise the hard centre sample): the device has the atlas mip passes.
    pub fn can_reduce(&self, smooth: bool) -> bool {
        self.mips.supports_atlas_mips(smooth) && self.mips.supports_atlas_to_atlas(smooth)
    }

    /// Reduce full-resolution tile pixels by `factor` (Lanczos3 if `smooth`, else the centre
    /// sample) straight into `slots`, on the GPU, without reading anything back. All slots must be
    /// of the matching mip level. False if nothing was done (the caller then prepares the pixels
    /// itself).
    pub fn reduce_into(&mut self, slots: &[Rc<GpuSlot>], tiles: &[inku_mip::TileSource<'_>], factor: u32, smooth: bool) -> bool {
        if slots.is_empty() || slots.len() != tiles.len() {
            return false;
        }
        // Staged uploads into these slots are older than this: they must land first.
        self.flush_uploads();
        let exp = factor.trailing_zeros() as u8;
        if slots.iter().any(|slot| slot.exp != exp) {
            return false;
        }
        // One call per atlas page (they are separate textures).
        let mut order: Vec<usize> = (0..slots.len()).collect();
        order.sort_by_key(|&i| slots[i].page);
        let mut start = 0;
        while start < order.len() {
            let page_index = slots[order[start]].page;
            let mut end = start;
            while end < order.len() && slots[order[end]].page == page_index {
                end += 1;
            }
            let Some(page) = self.pages[exp as usize].get(page_index as usize) else { return false };
            let group_tiles: Vec<inku_mip::TileSource<'_>> = order[start..end].iter().map(|&i| tiles[i]).collect();
            let group_layers: Vec<u32> = order[start..end].iter().map(|&i| slots[i].layer as u32).collect();
            if !self.mips.mip_into_atlas(&self.context, &group_tiles, factor, &page.texture, &group_layers, smooth) {
                return false;
            }
            start = end;
        }
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Reduce full-resolution tiles already in the atlas (`sources`, level 0) by `factor` into
    /// `targets` (of that level), GPU to GPU, with the filter `smooth` picks (see `reduce_into`).
    /// False if nothing was done.
    pub fn reduce_resident(&mut self, targets: &[Rc<GpuSlot>], sources: &[Rc<GpuSlot>], factor: u32, smooth: bool) -> bool {
        let exp = factor.trailing_zeros() as u8;
        if targets.is_empty()
            || targets.len() != sources.len()
            || targets.iter().any(|t| t.exp != exp)
            || sources.iter().any(|s| s.exp != 0)
        {
            return false;
        }
        // Pending uploads into the sources (the patch of this very edit) must land first.
        self.flush_uploads();
        // (And the merges waiting go with the first reduce's submit: see `pending`.)
        let mut before = self.take_pending();
        let mut ok = true;
        let mut order: Vec<usize> = (0..targets.len()).collect();
        order.sort_by_key(|&i| (sources[i].page, targets[i].page));
        let mut start = 0;
        while start < order.len() {
            let (sp, tp) = (sources[order[start]].page, targets[order[start]].page);
            let mut end = start;
            while end < order.len() && sources[order[end]].page == sp && targets[order[end]].page == tp {
                end += 1;
            }
            let (Some(src), Some(dst)) = (self.pages[0].get(sp as usize), self.pages[exp as usize].get(tp as usize)) else {
                ok = false;
                break;
            };
            let src_layers: Vec<u32> = order[start..end].iter().map(|&i| sources[i].layer as u32).collect();
            let dst_layers: Vec<u32> = order[start..end].iter().map(|&i| targets[i].layer as u32).collect();
            if !self.mips.mip_atlas_to_atlas(&self.context, &mut before, &src.texture, &src_layers, factor, &dst.texture, &dst_layers, smooth) {
                ok = false;
                break;
            }
            start = end;
        }
        if !before.is_empty() {
            self.pending = before; // (not sent: still waiting)
            self.merge_pending = true;
        }
        if !ok {
            return false;
        }
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Whether brush results can be written straight into resident tiles (`scatter_brush`).
    pub fn can_scatter(&self) -> bool {
        self.scatter.is_some()
    }

    /// The scatter-table code of a level-0 slot (see `scatter_brush`).
    pub fn slot_code(slot: &GpuSlot) -> Option<u32> {
        (slot.exp == 0).then_some(((slot.page as u32) << 16) | slot.layer as u32)
    }

    /// Write brush results into the resident full-resolution tiles: `table` maps every tile of
    /// the layer (`grid` = tiles across, down) to `slot_code` of its level-0 slot, or `NO_SLOT`
    /// (that tile is left alone). On a canvas of `canvas` pixels: a painted pixel on its edge
    /// also lands where the edge tiles' pictures repeat it (`inku_doc::picture_clamp`). Queued
    /// after everything submitted so far, so a frame composited afterwards shows it. False if
    /// the device cannot do it (nothing was queued).
    pub fn scatter_brush(&mut self, outputs: &[inku_brush::gpu_ink::BrushOutput], table: &[u32], grid: (u32, u32), canvas: (u32, u32)) -> bool {
        if self.scatter.is_none() || table.len() != (grid.0 * grid.1) as usize {
            return false;
        }
        if outputs.is_empty() {
            return true;
        }
        // The resident copies must be complete (staged uploads land first).
        self.flush_uploads();
        let Some(pipeline) = self.scatter.as_ref() else { return false };
        let device = &self.context.device;
        let pages: std::collections::BTreeSet<u32> =
            table.iter().filter(|&&code| code != NO_SLOT).map(|&code| code >> 16).collect();
        if pages.is_empty() {
            return true;
        }
        let table_buffer = {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku scatter tile table"),
                size: (table.len() * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.context.queue.write_buffer(&buffer, 0, bytemuck::cast_slice(table));
            buffer
        };
        let layout = pipeline.get_bind_group_layout(0);
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku brush scatter") });
        for &page_index in &pages {
            let Some(page) = self.pages[0].get(page_index as usize) else { continue };
            let view = page.texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            });
            let uniform = ScatterUniform {
                tiles_w: grid.0,
                tiles_h: grid.1,
                page: page_index,
                tile: inku_doc::TILE,
                gutter: inku_doc::GUTTER,
                buf: inku_doc::BUF,
                canvas_w: canvas.0 as i32,
                canvas_h: canvas.1 as i32,
            };
            let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku scatter parameters"),
                size: std::mem::size_of::<ScatterUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.context.queue.write_buffer(&uniform_buffer, 0, bytemuck::bytes_of(&uniform));
            for output in outputs {
                if output.chunks.is_empty() {
                    continue;
                }
                let chunks: Vec<ScatterChunk> = output
                    .chunks
                    .iter()
                    .map(|c| ScatterChunk {
                        x0: c.rect.x0,
                        y0: c.rect.y0,
                        w: c.rect.x1 - c.rect.x0,
                        h: c.rect.y1 - c.rect.y0,
                        painted: c.painted_word,
                        spans: c.span_word,
                        span_shift: c.rect.x0 - c.span_x0,
                        pad: 0,
                    })
                    .collect();
                let (max_w, max_h) = chunks.iter().fold((0, 0), |(w, h), c| (w.max(c.w), h.max(c.h)));
                let chunk_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("inku scatter chunks"),
                    size: (chunks.len() * std::mem::size_of::<ScatterChunk>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                self.context.queue.write_buffer(&chunk_buffer, 0, bytemuck::cast_slice(&chunks));
                let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inku scatter bindings"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: output.buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: chunk_buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: table_buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: uniform_buffer.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&view) },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku brush scatter"), timestamp_writes: None });
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups((max_w.max(1) as u32).div_ceil(16), (max_h.max(1) as u32).div_ceil(16), chunks.len() as u32);
            }
        }
        self.submit(encoder.finish());
        self.lists.borrow_mut().generation += 1;
        true
    }
}
