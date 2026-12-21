//! A layer as one flat picture on the device, for the effects (`inku_fx::run_on_device`): its
//! sources gathered into a buffer of `w * h` premultiplied pixels in row order, and such a
//! buffer put back into source slots. The pixels never leave the GPU (an effect's preview went
//! to the CPU and back twice: most of its time was moving 64 MB a way for a 4096 px layer).
//! The same two passes change source slots in place (`map_sources`): an invert or recolour of a
//! whole layer, without its tiles being uploaded again.

use super::*;
use inku_doc::PixelMap;

const FLAT_WGSL: &str = include_str!("flat.wgsl");

/// Tiles per dispatch at most (the workgroup grid's third axis is capped).
const MAX_DISPATCH_TILES: usize = 65_535;

/// Source tiles changed at a time (`map_sources`): its scratch buffer holds this many (64 MB).
const MAP_TILES: usize = 256;

pub(super) struct Flat {
    gather: wgpu::ComputePipeline,
    put: wgpu::ComputePipeline,
    /// Bound as the page when a dispatch lays only one-colour tiles.
    empty: wgpu::TextureView,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlatUniform {
    w: u32,
    h: u32,
    tile: u32,
    map: u32,
    rgb: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FlatEntry {
    tx: u32,
    ty: u32,
    layer: u32,
    colour: u32,
}

/// An entry with no page: its `colour` everywhere.
const CONST: u32 = u32::MAX;

impl Flat {
    fn new(device: &wgpu::Device) -> Result<Flat, String> {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("inku flat layer"), source: wgpu::ShaderSource::Wgsl(FLAT_WGSL.into()) });
        let pipeline = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("inku flat layer"),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let (gather, put) = (pipeline("gather"), pipeline("put"));
        let empty = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("inku flat layer empty page"),
                size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(error.to_string());
        }
        Ok(Flat { gather, put, empty })
    }
}

impl GpuCanvas {
    fn can_flat(&mut self) -> bool {
        if self.flat.is_none() && !self.flat_failed {
            match Flat::new(&self.context.device) {
                Ok(flat) => self.flat = Some(flat),
                Err(error) => {
                    inku_diag::log::warn(format!("GPU flat layers unavailable ({error})"));
                    self.flat_failed = true;
                }
            }
        }
        self.flat.is_some()
    }

    fn storage(&self, label: &'static str, bytes: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.context.device.create_buffer(&wgpu::BufferDescriptor { label: Some(label), size: bytes.max(4), usage, mapped_at_creation: false })
    }

    /// The `size` (w, h) picture of a layer whose tiles (`grid` across and down, row by row,
    /// `SOURCE` slots) are `tiles`, gathered into a new buffer of the shared device (`STORAGE |
    /// COPY_SRC | COPY_DST`, `w * h` pixels in row order). Queued after everything submitted so
    /// far. None if it cannot be done.
    pub fn gather_flat(&mut self, tiles: &[MergeSource<'_>], grid: (u32, u32), size: (u32, u32)) -> Option<wgpu::Buffer> {
        let (w, h) = size;
        if w == 0 || h == 0 || tiles.len() != (grid.0 * grid.1) as usize || tiles.iter().any(|t| matches!(t, MergeSource::Slot(s) if s.exp != SOURCE)) {
            return None;
        }
        if !self.can_flat() {
            return None;
        }
        let bytes = u64::from(w) * u64::from(h) * 4;
        let limits = self.context.device.limits();
        if bytes > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) {
            return None;
        }
        self.flush_uploads(); // (the sources must be complete)
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
        let pixels = self.storage("inku flat layer", bytes, usage);
        let mut encoder = self.context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku flat gather") });
        self.encode_gather(&mut encoder, &pixels, tiles, grid, size, None)?;
        self.submit("flat gather", format!("{w}x{h}"), encoder.finish());
        Some(pixels)
    }

    /// The commands of `gather_flat` into `pixels`, each pixel through `map`.
    fn encode_gather(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pixels: &wgpu::Buffer,
        tiles: &[MergeSource<'_>],
        grid: (u32, u32),
        size: (u32, u32),
        map: Option<PixelMap>,
    ) -> Option<()> {
        // Per page the tiles it holds; one-colour and blank tiles under `None`.
        let mut by_page: std::collections::BTreeMap<Option<u16>, Vec<FlatEntry>> = Default::default();
        for (i, tile) in tiles.iter().enumerate() {
            let (tx, ty) = (i as u32 % grid.0, i as u32 / grid.0);
            let (page, entry) = match tile {
                MergeSource::Blank => (None, FlatEntry { tx, ty, layer: CONST, colour: 0 }),
                MergeSource::Colour(c) => (None, FlatEntry { tx, ty, layer: CONST, colour: *c }),
                MergeSource::Slot(slot) => (Some(slot.page), FlatEntry { tx, ty, layer: u32::from(slot.layer), colour: 0 }),
            };
            by_page.entry(page).or_default().push(entry);
        }
        let views: Vec<(Option<u16>, Option<wgpu::TextureView>)> = by_page
            .keys()
            .map(|&page| {
                let view = page.and_then(|p| self.pages[SOURCE as usize].get(p as usize)).map(|page| {
                    page.texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() })
                });
                (page, view)
            })
            .collect();
        if views.iter().any(|(page, view)| page.is_some() && view.is_none()) {
            return None;
        }
        let uniform = self.uniform_flat(size, map);
        let flat = self.flat.as_ref()?;
        let layout = flat.gather.get_bind_group_layout(0);
        for (page, view) in &views {
            let view = view.as_ref().unwrap_or(&flat.empty);
            for part in by_page[page].chunks(MAX_DISPATCH_TILES) {
                let entries = self.storage("inku flat entries", std::mem::size_of_val(part) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
                self.context.queue.write_buffer(&entries, 0, bytemuck::cast_slice(part));
                let bind = self.context.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inku flat gather"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: entries.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(view) },
                        wgpu::BindGroupEntry { binding: 3, resource: pixels.as_entire_binding() },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku flat gather"), timestamp_writes: None });
                pass.set_pipeline(&flat.gather);
                pass.set_bind_group(0, &bind, &[]);
                let side = (inku_doc::TILE as u32).div_ceil(16);
                pass.dispatch_workgroups(side, side, part.len() as u32);
            }
        }
        Some(())
    }

    /// Put the `size` (w, h) picture in `pixels` (as `gather_flat` makes them) into `slots`, one
    /// `SOURCE` slot per tile of the `grid` (row by row; past the picture's edge blank). Queued
    /// after everything submitted so far, so a merge or frame that follows sees it. False if it
    /// cannot be done (nothing was queued).
    pub fn put_flat(&mut self, pixels: &wgpu::Buffer, slots: &[&GpuSlot], grid: (u32, u32), size: (u32, u32)) -> bool {
        let (w, h) = size;
        if w == 0 || h == 0 || slots.len() != (grid.0 * grid.1) as usize || slots.iter().any(|s| s.exp != SOURCE) {
            return false;
        }
        if pixels.size() < u64::from(w) * u64::from(h) * 4 || !self.can_flat() {
            return false;
        }
        self.flush_uploads();
        let mut encoder = self.context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku flat put") });
        if self.encode_put(&mut encoder, pixels, slots, grid, size).is_none() {
            return false;
        }
        self.submit("flat put", format!("{w}x{h}"), encoder.finish());
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// The commands of `put_flat`.
    fn encode_put(&self, encoder: &mut wgpu::CommandEncoder, pixels: &wgpu::Buffer, slots: &[&GpuSlot], grid: (u32, u32), size: (u32, u32)) -> Option<()> {
        let mut by_page: std::collections::BTreeMap<u16, Vec<FlatEntry>> = Default::default();
        for (i, slot) in slots.iter().enumerate() {
            let (tx, ty) = (i as u32 % grid.0, i as u32 / grid.0);
            by_page.entry(slot.page).or_default().push(FlatEntry { tx, ty, layer: u32::from(slot.layer), colour: 0 });
        }
        if by_page.keys().any(|&p| self.pages[SOURCE as usize].get(p as usize).is_none()) {
            return None;
        }
        let uniform = self.uniform_flat(size, None);
        let flat = self.flat.as_ref()?;
        let layout = flat.put.get_bind_group_layout(0);
        for (page, list) in &by_page {
            let Some(page) = self.pages[SOURCE as usize].get(*page as usize) else { continue };
            let view = page.texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(wgpu::TextureViewDimension::D2Array), ..Default::default() });
            for part in list.chunks(MAX_DISPATCH_TILES) {
                let entries = self.storage("inku flat entries", std::mem::size_of_val(part) as u64, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
                self.context.queue.write_buffer(&entries, 0, bytemuck::cast_slice(part));
                let bind = self.context.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("inku flat put"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: entries.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: pixels.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&view) },
                    ],
                });
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("inku flat put"), timestamp_writes: None });
                pass.set_pipeline(&flat.put);
                pass.set_bind_group(0, &bind, &[]);
                let side = (inku_doc::TILE as u32).div_ceil(16);
                pass.dispatch_workgroups(side, side, part.len() as u32);
            }
        }
        Some(())
    }

    /// Every pixel of the `SOURCE` slots `slots` becomes `map` of it, in place. Queued after
    /// everything submitted so far (merges waiting read them as they were), so a merge that
    /// follows sees it. False if it cannot be done (nothing was changed).
    pub fn map_sources(&mut self, slots: &[&GpuSlot], map: PixelMap) -> bool {
        if slots.is_empty() {
            return true;
        }
        let fits = slots.iter().all(|s| s.exp == SOURCE && self.pages[SOURCE as usize].get(s.page as usize).is_some());
        if !fits || !self.can_flat() {
            return false;
        }
        self.flush_uploads();
        let tile = inku_doc::TILE as u32;
        // (One tile after another: a picture one tile wide.)
        let room = slots.len().min(MAP_TILES) as u64 * u64::from(tile * tile) * 4;
        let scratch = self.storage("inku source map", room, wgpu::BufferUsages::STORAGE);
        let mut encoder = self.context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku source map") });
        for part in slots.chunks(MAP_TILES) {
            let n = part.len() as u32;
            let tiles: Vec<MergeSource<'_>> = part.iter().map(|&s| MergeSource::Slot(s)).collect();
            let (grid, size) = ((1, n), (tile, n * tile));
            let done = self
                .encode_gather(&mut encoder, &scratch, &tiles, grid, size, Some(map))
                .and_then(|()| self.encode_put(&mut encoder, &scratch, part, grid, size));
            if done.is_none() {
                return false;
            }
        }
        self.submit("source map", format!("{} tiles", slots.len()), encoder.finish());
        self.lists.borrow_mut().generation += 1;
        true
    }

    fn uniform_flat(&self, (w, h): (u32, u32), map: Option<PixelMap>) -> wgpu::Buffer {
        let (map, rgb) = match map {
            None => (0, [0; 4]),
            Some(PixelMap::Invert) => (1, [0; 4]),
            Some(PixelMap::Colour((r, g, b))) => (2, [r.into(), g.into(), b.into(), 0]),
        };
        let uniform = FlatUniform { w, h, tile: inku_doc::TILE as u32, map, rgb };
        let buffer = self.storage("inku flat parameters", std::mem::size_of::<FlatUniform>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        self.context.queue.write_buffer(&buffer, 0, bytemuck::bytes_of(&uniform));
        buffer
    }
}
