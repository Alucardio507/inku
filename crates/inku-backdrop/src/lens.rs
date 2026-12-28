//! The passes over the finished picture of the sounding background (sound/lens.wgsl): trails, glow, depth of field, rays. They need the
//! last frame's trails, so this keeps two pictures of them and takes turns. Nothing is kept while there is no sound.

use super::FORMAT;

/// How many times the glow is made smaller.
const GLOWS: usize = 4;
/// Textures the shaders look up (`@group(2)`).
const SEEN: usize = 7 + GLOWS;

pub(super) struct Lens {
    layout: wgpu::BindGroupLayout,
    pub(super) scene: wgpu::RenderPipeline,
    trail: wgpu::RenderPipeline,
    half: wgpu::RenderPipeline,
    smaller: wgpu::RenderPipeline,
    discs: wgpu::RenderPipeline,
    streaks: wgpu::RenderPipeline,
    whole: wgpu::RenderPipeline,
    /// Shown to a pass in place of what it draws itself.
    black: wgpu::TextureView,
    sized: Option<Sized>,
}

/// All that goes with the picture's size.
struct Sized {
    size: (u32, u32),
    scene: [wgpu::TextureView; 2],
    trails: [wgpu::TextureView; 2],
    half: wgpu::TextureView,
    discs: wgpu::TextureView,
    streaks: wgpu::TextureView,
    glows: [wgpu::TextureView; GLOWS],
    /// Which of the two trails is this frame's.
    turn: usize,
}

pub(super) fn texture(device: &wgpu::Device, label: &str, (w, h): (u32, u32)) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        })
        .create_view(&Default::default())
}

impl Lens {
    /// `pipeline`: makes one for these groups, that entry point and so many targets.
    pub(super) fn new(device: &wgpu::Device, groups: [&wgpu::BindGroupLayout; 3], pipeline: impl Fn(&[Option<&wgpu::BindGroupLayout>], &str, usize) -> wgpu::RenderPipeline) -> Lens {
        let entries: [_; SEEN] = std::array::from_fn(|i| inku_gpu::util::texture_entry(i as u32, wgpu::ShaderStages::FRAGMENT, wgpu::TextureViewDimension::D2, true));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("inku backdrop lens"), entries: &entries });
        let groups = [Some(groups[0]), Some(groups[1]), Some(&layout), Some(groups[2])];
        let pass = |entry: &str, targets: usize| pipeline(&groups, entry, targets);
        Lens {
            scene: pipeline(&[groups[0], groups[1], None, groups[3]], "fs_scene", 2),
            trail: pass("fs_trail", 1),
            half: pass("fs_half", 2),
            smaller: pass("fs_smaller", 1),
            discs: pass("fs_discs", 1),
            streaks: pass("fs_streaks", 1),
            whole: pass("fs_lens", 1),
            black: texture(device, "inku backdrop nothing", (1, 1)),
            sized: None,
            layout,
        }
    }

    /// What shone in the last picture.
    pub(super) fn light(&self) -> Option<&wgpu::TextureView> {
        self.sized.as_ref().map(|s| &s.scene[1])
    }

    /// Lets go of the pictures (and of the trails in them).
    pub(super) fn rest(&mut self) {
        self.sized = None;
    }

    /// Draw it all into `view`: `begin` starts a pass into these views with all other groups bound.
    pub(super) fn draw(&mut self, device: &wgpu::Device, size: (u32, u32), view: &wgpu::TextureView, mut begin: impl FnMut(&[&wgpu::TextureView], &wgpu::RenderPipeline, Option<&wgpu::BindGroup>)) {
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            let part = |n: u32| (size.0.div_ceil(n), size.1.div_ceil(n));
            let new = |label: &str, n: u32| texture(device, label, part(n));
            self.sized = Some(Sized {
                size,
                scene: [new("inku backdrop scene", 1), new("inku backdrop light", 1)],
                trails: [new("inku backdrop trail", 2), new("inku backdrop trail", 2)],
                half: new("inku backdrop half", 2),
                discs: new("inku backdrop discs", 2),
                streaks: new("inku backdrop streaks", 2),
                glows: std::array::from_fn(|i| new("inku backdrop glow", 2 << i)),
                turn: 0,
            });
        }
        let s = self.sized.as_mut().expect("made above");
        s.turn = 1 - s.turn;
        let (now, last) = (&s.trails[s.turn], &s.trails[1 - s.turn]);
        let no = &self.black;
        let bind = |seen: [&wgpu::TextureView; SEEN]| {
            let entries: [_; SEEN] = std::array::from_fn(|i| wgpu::BindGroupEntry { binding: i as u32, resource: wgpu::BindingResource::TextureView(seen[i]) });
            device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("inku backdrop lens"), layout: &self.layout, entries: &entries })
        };
        let [scene, light] = &s.scene;
        let g = &s.glows;
        begin(&[scene, light], &self.scene, None);
        begin(&[now], &self.trail, Some(&bind([scene, light, last, no, no, no, no, no, no, no, no])));
        begin(&[&s.half, &g[0]], &self.half, Some(&bind([scene, light, now, no, no, no, no, no, no, no, no])));
        for i in 1..GLOWS {
            begin(&[&g[i]], &self.smaller, Some(&bind([scene, light, now, no, &g[i - 1], no, no, no, no, no, no])));
        }
        begin(&[&s.discs], &self.discs, Some(&bind([scene, light, now, &s.half, no, no, no, no, no, no, no])));
        begin(&[&s.streaks], &self.streaks, Some(&bind([scene, light, now, no, no, no, &g[0], &g[1], no, no, no])));
        begin(&[view], &self.whole, Some(&bind([scene, light, now, &s.half, no, &s.discs, &g[0], &g[1], &g[2], &g[3], &s.streaks])));
    }
}
