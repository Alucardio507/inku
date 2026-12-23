//! The tile atlases: pages of texture array layers, one family per mip level of bordered
//! pictures and one of layer sources (a tile, no border: `SOURCE`); allocating a slot,
//! uploading pixels into it (whole or a changed rectangle) and reading it back.

use super::*;

/// Uploads at least this big skip the staging batch (see `GpuCanvas::upload`).
pub(super) const DIRECT_UPLOAD_BYTES: u32 = 64 * 1024;

/// Room in the window upload buffer (see `GpuCanvas::upload_window`): this many whole tiles.
pub(super) const WINDOW_BATCH_TILES: u64 = 16;
/// Its size in bytes.
const WINDOW_CAPACITY: u64 = WINDOW_BATCH_TILES * (inku_doc::BUF * inku_doc::BUF * 4) as u64;

/// Array layers per atlas page: a full-resolution page is then just under 128 MiB (memory of its
/// own), a source page and two of the next level just under one of the allocator's 64 MiB blocks
/// (`inku_gpu`'s `MEMORY_BLOCKS`). See `atlas_pages_fit_the_allocator_blocks`.
pub(super) const PAGE_LAYERS: u32 = 227;

/// The atlas family of layer *sources*: a layer's own tile, TILE x TILE, no border (the merge
/// reads its neighbours for that). Slots of the other families (exponents 0..=4) hold pictures
/// of BUF >> exp texels a side, border included, that are drawn or reduced.
pub const SOURCE: u8 = 5;

/// Atlas families: the five mip levels of bordered pictures, and the sources.
pub(super) const FAMILIES: usize = 6;

/// The side of a slot of family `exp` (see `SOURCE`), in texels.
pub fn slot_side(exp: u8) -> u32 {
    if exp == SOURCE { inku_doc::TILE as u32 } else { (inku_doc::BUF as u32) >> exp.min(4) }
}

/// Free slots per family (mip exponent, or `SOURCE`): (page, layer), the lowest handed out
/// first. (Last freed first spread a small drawing opened after a big one over every page the
/// big one had filled, and the merge and the brush scatter dispatch once per page.)
#[derive(Default)]
pub(super) struct FreeLists {
    pub(super) free: [std::collections::BinaryHeap<std::cmp::Reverse<(u16, u16)>>; FAMILIES],
    /// Slots handed out or returned since the last composite: the picture may have changed.
    pub(super) generation: u64,
}

/// One tile picture's home in an atlas. Dropping it returns the slot.
pub struct GpuSlot {
    pub(super) exp: u8,
    pub(super) page: u16,
    pub(super) layer: u16,
    pub(super) lists: Rc<RefCell<FreeLists>>,
}

impl GpuSlot {
    /// The slot's family: the mip exponent of its level (side = BUF >> exp), or `SOURCE`.
    pub fn exp(&self) -> u8 {
        self.exp
    }
}

impl Drop for GpuSlot {
    fn drop(&mut self) {
        if let Ok(mut lists) = self.lists.try_borrow_mut() {
            lists.free[self.exp as usize].push(std::cmp::Reverse((self.page, self.layer)));
            lists.generation = lists.generation.wrapping_add(1);
        }
    }
}

/// A family's pages, by the index its slots name. A released page leaves its place empty (the
/// others keep their index) for the next one made.
#[derive(Default)]
pub(super) struct Pages(Vec<Option<Page>>);

impl Pages {
    pub(super) fn get(&self, index: usize) -> Option<&Page> {
        self.0.get(index)?.as_ref()
    }

    /// Places, empty ones included.
    pub(super) fn places(&self) -> usize {
        self.0.len()
    }

    /// Pages that hold video memory.
    pub(super) fn held(&self) -> usize {
        self.0.iter().flatten().count()
    }

    /// Put `page` in the first empty place (or a new one); None if a slot cannot name it.
    fn insert(&mut self, page: Page) -> Option<u16> {
        let at = self.0.iter().position(Option::is_none).unwrap_or(self.0.len());
        let index = u16::try_from(at).ok()?;
        if at == self.0.len() {
            self.0.push(None);
        }
        self.0[at] = Some(page);
        Some(index)
    }
}

pub(super) struct Page {
    pub(super) texture: wgpu::Texture,
    /// Bind group with the linear sampler (the shader does its own filtering).
    pub linear: wgpu::BindGroup,
}

/// The size of the device's largest device-local memory heap (its video memory; on an
/// integrated GPU the share of system memory the driver gives it). None if not Vulkan.
pub fn device_local_bytes(device: &wgpu::Device) -> Option<u64> {
    use wgpu::hal::api::Vulkan;
    // SAFETY: a read-only query of the physical device wgpu opened.
    unsafe {
        let hal_device = device.as_hal::<Vulkan>()?;
        let instance = hal_device.shared_instance().raw_instance();
        let props = instance.get_physical_device_memory_properties(hal_device.raw_physical_device());
        (0..props.memory_heap_count as usize)
            .map(|i| props.memory_heaps[i])
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|heap| heap.size)
            .max()
    }
}

/// Texels of one full-resolution tile picture, gutters included (4 bytes each).
pub fn level0_texel_bytes() -> u64 {
    let side = inku_doc::BUF as u64;
    side * side * 4
}

/// Texels of one layer source (a tile, no border; 4 bytes each).
pub fn source_texel_bytes() -> u64 {
    let side = inku_doc::TILE as u64;
    side * side * 4
}

/// What the driver asks for one layer of an atlas page of `side` texels (`layers` layers of
/// RGBA8, optimal tiling, the atlas's usages), from the memory requirements of such an image;
/// nothing is allocated. None if not Vulkan or the image cannot be made.
pub(super) fn page_layer_bytes(device: &wgpu::Device, side: u32, layers: u32) -> Option<u64> {
    use wgpu::hal::api::Vulkan;
    // SAFETY: an image is created and destroyed on the raw device wgpu opened; it is never bound
    // to memory or used.
    unsafe {
        let hal_device = device.as_hal::<Vulkan>()?;
        let raw = hal_device.raw_device();
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D { width: side, height: side, depth: 1 })
            .mip_levels(1)
            .array_layers(layers.max(1))
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = raw.create_image(&info, None).ok()?;
        let requirements = raw.get_image_memory_requirements(image);
        raw.destroy_image(image, None);
        Some(requirements.size / layers.max(1) as u64)
    }
}

/// One staged upload: the rectangle (x, y, w, h) of `slot`, whose rows start at `offset` in the
/// staging bytes (or, `window`, in the window upload buffer), `row` bytes apart. It holds the
/// slot: a slot with a copy on its way cannot be freed and handed to another tile (the copy
/// would land on that tile's picture).
pub(super) struct StagedCopy {
    pub(super) slot: Rc<GpuSlot>,
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) offset: u64,
    pub(super) row: u32,
    pub(super) window: bool,
}

/// An output image's pixels (tightly packed RGBA rows), read back from the GPU.
pub(super) fn read_image(context: &GpuContext, texture: &wgpu::Texture, width: u32, height: u32) -> Vec<u8> {
    let device = &context.device;
    let row = (width * 4).next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    context.submit("canvas read image", Some(encoder.finish()));
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    // (Nothing to read on a lost device: an empty picture.)
    if !context.wait(None, None) {
        return Vec::new();
    }
    let Ok(data) = buffer.slice(..).get_mapped_range() else { return Vec::new() };
    let mut out = Vec::with_capacity((width * height * 4) as usize);
    for y in 0..height {
        let start = (y * row) as usize;
        out.extend_from_slice(&data[start..start + (width * 4) as usize]);
    }
    out
}

impl GpuCanvas {
    /// A free slot of family `exp`: a tile picture of `side` x `side` texels (side = BUF >> exp),
    /// or a layer source (`SOURCE`, see `alloc_source`).
    pub fn alloc(&mut self, exp: u8) -> Option<Rc<GpuSlot>> {
        let exp = if exp == SOURCE { SOURCE } else { exp.min(4) };
        let free = self.lists.borrow_mut().free[exp as usize].pop().map(|std::cmp::Reverse(slot)| slot);
        let (page, layer) = match free {
            Some(slot) => slot,
            None => {
                // A new page: its first layer is handed out, the rest go to the free list.
                let side = slot_side(exp);
                let device = &self.context.device;
                let texture = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("inku canvas tile atlas"),
                    size: wgpu::Extent3d { width: side, height: side, depth_or_array_layers: self.page_layers },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    // (Storage: reduced tiles are written straight in by the GPU mip pass.)
                    usage: wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::COPY_SRC
                        | wgpu::TextureUsages::STORAGE_BINDING,
                    view_formats: &[],
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
                let bind = |sampler: &wgpu::Sampler| {
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: Some("inku canvas atlas page"),
                        layout: &self.atlas_layout,
                        entries: &[
                            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(sampler) },
                        ],
                    })
                };
                let linear = bind(&self.linear);
                let page = self.pages[exp as usize].insert(Page { texture, linear })?;
                let mut lists = self.lists.borrow_mut();
                lists.free[exp as usize].extend((1..self.page_layers as u16).map(|l| std::cmp::Reverse((page, l))));
                (page, 0)
            }
        };
        self.lists.borrow_mut().generation += 1;
        Some(Rc::new(GpuSlot { exp, page, layer, lists: self.lists.clone() }))
    }

    /// Give the video memory of every page with no slot in use back to the driver; the bytes of
    /// texels given back. (Work already sent or recorded keeps its page alive until it is done.)
    pub fn release_empty_pages(&mut self) -> u64 {
        let mut freed = 0;
        for exp in 0..FAMILIES {
            let mut unused = vec![0u32; self.pages[exp].places()];
            for std::cmp::Reverse((page, _)) in self.lists.borrow().free[exp].iter() {
                unused[*page as usize] += 1;
            }
            let empty = |page: u16| unused[page as usize] == self.page_layers;
            if !(0..unused.len()).any(|page| empty(page as u16)) {
                continue;
            }
            self.lists.borrow_mut().free[exp].retain(|std::cmp::Reverse((page, _))| !empty(*page));
            for page in (0..unused.len()).filter(|&page| empty(page as u16)) {
                self.pages[exp].0[page] = None;
                if let Some(merge) = self.merge.as_mut() {
                    merge.forget_page(exp as u8, page);
                }
                let side = slot_side(exp as u8) as u64;
                freed += side * side * 4 * self.page_layers as u64;
            }
        }
        if freed > 0 {
            self.context.poll(); // (wgpu frees what finished work let go of when polled)
        }
        freed
    }

    /// A free slot for a layer source (a tile, no border: see `SOURCE`).
    pub fn alloc_source(&mut self) -> Option<Rc<GpuSlot>> {
        self.alloc(SOURCE)
    }

    /// The part of a slot `region` (x, y, w, h in texels; None = all) covers, clipped to it.
    pub(super) fn clip_region(slot: &GpuSlot, region: Option<(i32, i32, i32, i32)>) -> (u32, u32, u32, u32) {
        let side = slot_side(slot.exp);
        let (x, y, w, h) = match region {
            Some((x, y, w, h)) => (x.max(0) as u32, y.max(0) as u32, w.max(0) as u32, h.max(0) as u32),
            None => (0, 0, side, side),
        };
        let (x, y) = (x.min(side), y.min(side));
        (x, y, w.min(side - x), h.min(side - y))
    }

    /// Write `region` (x, y, w, h in texels; None = all) of a tile picture into its slot.
    pub fn upload(&mut self, slot: &Rc<GpuSlot>, pixels: &[u8], region: Option<(i32, i32, i32, i32)>) {
        let side = slot_side(slot.exp);
        let (x, y, w, h) = Self::clip_region(slot, region);
        if w == 0 || h == 0 || pixels.len() < (side * side * 4) as usize {
            return;
        }
        // A whole layer source (many at once when the residency fill or the merge brings a
        // layer up) goes through the window upload buffer: its rows are already as the copy
        // wants them, and a burst of `write_texture` calls took a staging allocation (and a
        // flush) each. (Not pictures: the worker's come a few a frame, and straight is cheaper.)
        if slot.exp == SOURCE && (x, y, w, h) == (0, 0, side, side) && (side * 4).is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) && self.stage_window(slot, &pixels[..(side * side * 4) as usize], side) {
            return;
        }
        let start = ((y * side + x) * 4) as usize;
        self.upload_block(slot, (x, y, w, h), &pixels[start..], side * 4);
    }

    /// Write `region` (None = all) of a full-resolution tile's picture into its (level 0) slot,
    /// building just that part of the picture from the document's tiles (see `TileWindow`):
    /// the document keeps no bordered copy, so this is the one place its border is put together.
    /// A big region is put together straight in wgpu's upload memory (one pass over its bytes,
    /// as many as uploading a ready picture costs); a small one goes through the staging batch.
    pub fn upload_window(&mut self, slot: &Rc<GpuSlot>, window: &inku_doc::TileWindow, region: Option<(i32, i32, i32, i32)>) {
        if slot.exp != 0 {
            return;
        }
        let (x, y, w, h) = Self::clip_region(slot, region);
        if w == 0 || h == 0 {
            return;
        }
        let r = inku_core::raster::IRect { x0: x as i32, y0: y as i32, x1: (x + w) as i32, y1: (y + h) as i32 };
        if w * h * 4 >= DIRECT_UPLOAD_BYTES {
            let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            let bytes = row as u64 * h as u64;
            let (buffer, offset) = self.window_room(bytes);
            if let Some(mut view) = wgpu::BufferSize::new(bytes).and_then(|size| self.context.queue.write_buffer_with(&buffer, offset, size)) {
                let at = |i: usize| (i / w as usize) * row as usize + (i % w as usize) * 4;
                window.runs(r, |i, run| match run {
                    Ok(px) => view.slice(at(i)..at(i) + px.len() * 4).copy_from_slice(inku_doc::as_bytes(px)),
                    Err(n) => view.slice(at(i)..at(i) + n * 4).fill(0),
                });
                drop(view);
                self.window_used += bytes;
                self.copies.push(StagedCopy { slot: slot.clone(), x, y, w, h, offset, row, window: true });
                inku_diag::perf::texture_upload(w as u64 * h as u64 * 4);
                self.lists.borrow_mut().generation += 1;
                return;
            }
        }
        let mut block = std::mem::take(&mut self.window_scratch);
        block.resize((w * h) as usize, 0);
        window.write_rect(r, &mut block);
        self.upload_block(slot, (x, y, w, h), inku_doc::as_bytes(&block), w * 4);
        self.window_scratch = block;
    }

    /// The window upload buffer and where in it `bytes` more go (at most `WINDOW_CAPACITY`; what
    /// is in it is flushed first when they do not fit).
    fn window_room(&mut self, bytes: u64) -> (wgpu::Buffer, u64) {
        if self.window_used + bytes > WINDOW_CAPACITY {
            self.flush_uploads();
        }
        let buffer = self.window_buf.get_or_insert_with(|| {
            self.context.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku canvas window uploads"),
                size: WINDOW_CAPACITY,
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        (buffer.clone(), self.window_used)
    }

    /// Queue a whole slot's texels (`side` x `side`, rows tightly packed and already aligned for
    /// the copy) through the window upload buffer (see `upload_window`). False if it cannot.
    fn stage_window(&mut self, slot: &Rc<GpuSlot>, bytes: &[u8], side: u32) -> bool {
        let size = bytes.len() as u64;
        if size > WINDOW_CAPACITY {
            return false;
        }
        let (buffer, offset) = self.window_room(size);
        self.context.queue.write_buffer(&buffer, offset, bytes);
        self.window_used += size;
        self.copies.push(StagedCopy { slot: slot.clone(), x: 0, y: 0, w: side, h: side, offset, row: side * 4, window: true });
        inku_diag::perf::texture_upload(size);
        self.lists.borrow_mut().generation += 1;
        true
    }

    /// Write the texels (x, y, w, h) of a slot from `pixels`, which starts at the block's first
    /// texel and has `stride` bytes per row.
    pub(super) fn upload_block(&mut self, slot: &Rc<GpuSlot>, (x, y, w, h): (u32, u32, u32, u32), pixels: &[u8], stride: u32) {
        if w == 0 || h == 0 || pixels.len() < ((h - 1) * stride + w * 4) as usize {
            return;
        }
        // A big upload (a whole tile) goes straight to wgpu: one copy of its bytes. Small ones
        // (patches, stand-ins) are staged: all of a frame's go to the GPU in one buffer write
        // and one submit (`flush_uploads`); hundreds of small `write_texture` calls cost far more,
        // and copying big ones twice costs more than the call.
        if w * h * 4 >= DIRECT_UPLOAD_BYTES {
            // Staged copies and merges were queued first: they must land first (a queue write
            // runs before the command buffers of the submit it rides with).
            self.flush_uploads();
            self.flush_pending();
            let Some(page) = self.pages[slot.exp as usize].get(slot.page as usize) else { return };
            self.context.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                &pixels[..((h - 1) * stride + w * 4) as usize],
                wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(h) },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
            inku_diag::perf::texture_upload(w as u64 * h as u64 * 4);
            self.lists.borrow_mut().generation += 1;
            return;
        }
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let offset = self.staged.len() as u64;
        self.staged.resize(self.staged.len() + (row * h) as usize, 0);
        for r in 0..h {
            let src = (r * stride) as usize;
            let dst = offset as usize + (r * row) as usize;
            self.staged[dst..dst + (w * 4) as usize].copy_from_slice(&pixels[src..src + (w * 4) as usize]);
        }
        self.copies.push(StagedCopy { slot: slot.clone(), x, y, w, h, offset, row, window: false });
        inku_diag::perf::texture_upload(w as u64 * h as u64 * 4);
        self.lists.borrow_mut().generation += 1;
    }

    /// Send the staged uploads to the GPU: one buffer write, one copy per tile, one submit.
    pub(super) fn flush_uploads(&mut self) {
        if self.copies.is_empty() {
            return;
        }
        let device = &self.context.device;
        let bytes = (self.staged.len() as u64).next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        if self.staging.as_ref().is_none_or(|b| b.size() < bytes) {
            self.staging = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("inku canvas upload staging"),
                size: bytes.next_power_of_two().max(1 << 20),
                usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        let Some(staging) = self.staging.as_ref() else { return };
        if bytes > 0 {
            self.staged.resize(bytes as usize, 0);
            self.context.queue.write_buffer(staging, 0, &self.staged);
        }
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku canvas uploads") });
        // (In the order they were made: a later upload into the same slot lands on top.)
        for copy in &self.copies {
            let Some(page) = self.pages[copy.slot.exp as usize].get(copy.slot.page as usize) else { continue };
            let buffer = match (&self.window_buf, copy.window) {
                (Some(window), true) => window,
                (None, true) => continue,
                _ => staging,
            };
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset: copy.offset, bytes_per_row: Some(copy.row), rows_per_image: Some(copy.h) },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: copy.x, y: copy.y, z: copy.slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: copy.w, height: copy.h, depth_or_array_layers: 1 },
            );
        }
        self.submit("canvas uploads", format!("{} staged copies", self.staged.len()), encoder.finish());
        self.staged.clear();
        self.copies.clear();
        self.window_used = 0;
    }

    /// Size of the device's video memory (its largest device-local heap), 0 if unknown.
    pub fn device_local_bytes(&self) -> u64 {
        self.device_local
    }

    /// Video memory one full-resolution (level 0) tile picture really takes in the atlas: what
    /// the driver asks for a page, per layer. More than its texels on GPUs that pad each layer
    /// to their tiling (RDNA: a 384 x 384 layer is laid out as 512 x 512, 1 MiB, not 576 KiB).
    pub fn level0_tile_bytes(&self) -> u64 {
        self.level0_layer_bytes.max(level0_texel_bytes())
    }

    /// Video memory one layer source (`SOURCE`) really takes in its atlas (as `level0_tile_bytes`).
    pub fn source_tile_bytes(&self) -> u64 {
        self.source_layer_bytes.max(source_texel_bytes())
    }

    /// The texels of a slot, read back from the GPU (waits for the device: verification only).
    pub fn read_slot(&mut self, slot: &GpuSlot) -> Option<Vec<u8>> {
        self.flush_uploads();
        self.flush_pending();
        let side = slot_side(slot.exp);
        let page = self.pages[slot.exp as usize].get(slot.page as usize)?;
        let device = &self.context.device;
        let row = (side * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku slot readback (verification)"),
            size: row as u64 * side as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &page.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: 0, y: 0, z: slot.layer as u32 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
        );
        self.context.submit("canvas read tile", Some(encoder.finish()));
        self.context.map(buffer.slice(..), wgpu::MapMode::Read)?;
        let data = buffer.slice(..).get_mapped_range().ok()?;
        let mut out = Vec::with_capacity((side * side * 4) as usize);
        for y in 0..side {
            let start = (y * row) as usize;
            out.extend_from_slice(&data[start..start + (side * 4) as usize]);
        }
        Some(out)
    }

    /// `read_slot` for many slots with one submit and one wait (verification).
    pub fn read_slots(&mut self, slots: &[&GpuSlot]) -> Option<Vec<Vec<u8>>> {
        self.flush_uploads();
        self.flush_pending();
        let device = &self.context.device;
        let mut layout = Vec::with_capacity(slots.len());
        let mut size = 0u64;
        for slot in slots {
            let side = slot_side(slot.exp);
            let row = (side * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
            layout.push((size, side, row));
            size += (row as u64 * side as u64).next_multiple_of(256);
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("inku slots readback (verification)"),
            size: size.max(256),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        for (slot, &(offset, side, row)) in slots.iter().zip(&layout) {
            let page = self.pages[slot.exp as usize].get(slot.page as usize)?;
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset, bytes_per_row: Some(row), rows_per_image: None },
                },
                wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            );
        }
        self.context.submit_with("canvas read tiles", format!("{} tiles", slots.len()), Some(encoder.finish()));
        self.context.map(buffer.slice(..), wgpu::MapMode::Read)?;
        let data = buffer.slice(..).get_mapped_range().ok()?;
        let mut all = Vec::with_capacity(slots.len());
        for &(offset, side, row) in &layout {
            let mut out = Vec::with_capacity((side * side * 4) as usize);
            for y in 0..side as u64 {
                let start = (offset + y * row as u64) as usize;
                out.extend_from_slice(&data[start..start + (side * 4) as usize]);
            }
            all.push(out);
        }
        Some(all)
    }
}
