//! The tile atlases: pages of texture array layers, one family per mip level of bordered
//! pictures and one of layer sources (a tile, no border: `SOURCE`); allocating a slot,
//! uploading pixels into it and reading it back.

use super::*;

/// Room in the upload buffer (128 layer sources): more are sent in several goes.
const UPLOAD_CAPACITY: u64 = 32 << 20;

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
                let _part = inku_diag::part("tiles: new atlas page");
                // (The other families' empty pages first: a drawing that changed much left more
                // of them than it used itself.)
                if self.memory_bytes() >= self.keep_pages {
                    self.release_empty_pages();
                }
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
                    texture_binding_view_dimension: None,
                });
                let view = texture.create_view(&wgpu::TextureViewDescriptor {
                    dimension: Some(wgpu::TextureViewDimension::D2Array),
                    ..Default::default()
                });
                let bind = |sampler: &wgpu::Sampler| {
                    util::bind(device, "inku canvas atlas page", &self.atlas_layout, &[
                        wgpu::BindingResource::TextureView(&view),
                        wgpu::BindingResource::Sampler(sampler),
                    ])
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

    /// What a page of family `exp` takes in video memory.
    pub(super) fn page_bytes(&self, exp: u8) -> u64 {
        let layer = match exp {
            SOURCE => self.source_tile_bytes(),
            0 => self.level0_tile_bytes(),
            _ => u64::from(slot_side(exp)).pow(2) * 4,
        };
        layer * u64::from(self.page_layers)
    }

    /// Give the video memory of every page with no slot in use back to the driver; the bytes
    /// given back. (Work already sent or recorded keeps its page alive until it is done.)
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
                freed += self.page_bytes(exp as u8);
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

    /// Write a whole slot (a full-resolution picture or a layer source: rows tightly packed) with
    /// `pixels`, as they are now. They are only held here: `flush_uploads` copies all of a burst at
    /// once.
    pub fn upload(&mut self, slot: &Rc<GpuSlot>, pixels: Arc<Vec<u32>>) {
        let side = slot_side(slot.exp);
        debug_assert!((side * 4).is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) && pixels.len() == (side * side) as usize);
        inku_diag::perf::texture_upload(pixels.len() as u64 * 4);
        let held: u64 = self.uploads.iter().map(|(_, pixels)| pixels.len() as u64 * 4).sum();
        if held + pixels.len() as u64 * 4 > UPLOAD_CAPACITY {
            self.flush_uploads();
        }
        self.uploads.push((slot.clone(), pixels));
        self.lists.borrow_mut().generation += 1;
    }

    /// Send the uploads waiting to the GPU: one buffer, written on all cores, one copy per slot,
    /// one submit. (Each written by itself on the UI thread, a view over a new part of a big
    /// drawing took 10 ms.)
    pub(super) fn flush_uploads(&mut self) {
        if self.uploads.is_empty() {
            return;
        }
        let _part = inku_diag::part("tiles: send uploads");
        let uploads = std::mem::take(&mut self.uploads);
        let size = |pixels: &Arc<Vec<u32>>| pixels.len() * 4;
        let buffer = self.uploads_buf.get_or_insert_with(|| {
            let usage = wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST;
            util::buffer(&self.context.device, "inku canvas uploads", UPLOAD_CAPACITY, usage)
        });
        let parts = uploads.iter().map(|(_, pixels)| (size(pixels), pixels));
        if !util::fill_buffer(&self.context, buffer, 0, parts, |pixels, mut to| to.copy_from_slice(inku_doc::as_bytes(pixels))) {
            inku_diag::log::warn(format!("the GPU gave no memory for {} tiles: what they show is wrong until they change", uploads.len()));
            return;
        }
        let mut encoder = self.context.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("inku canvas uploads") });
        let mut offset = 0;
        // (In the order they were made: a later upload into the same slot lands on top.)
        for (slot, pixels) in &uploads {
            let at = offset;
            offset += size(pixels) as u64;
            let Some(page) = self.pages[slot.exp as usize].get(slot.page as usize) else { continue };
            let side = slot_side(slot.exp);
            encoder.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer,
                    layout: wgpu::TexelCopyBufferLayout { offset: at, bytes_per_row: Some(side * 4), rows_per_image: Some(side) },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &page.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x: 0, y: 0, z: slot.layer as u32 },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: side, height: side, depth_or_array_layers: 1 },
            );
        }
        self.submit("canvas uploads", format!("{} tiles", uploads.len()), encoder.finish());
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

    /// The texels of a slot, read back from the GPU (waits for the device: for tests).
    pub fn read_slot(&mut self, slot: &GpuSlot) -> Option<Vec<u8>> {
        self.read_slots(&[slot])?.pop()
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
        let buffer = util::buffer(device, "inku slots readback (verification)", size.max(256), wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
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
