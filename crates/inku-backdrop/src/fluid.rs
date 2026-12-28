//! The fluid the sounding background is made of, worked out on the GPU (sound/fluid.wgsl): its currents in a small picture, kept from
//! being squeezed by the pressure they make, and the energy they carry in a finer one. Both are what they were in the last frame,
//! moved on. Nothing is kept while there is no sound.

/// Px of the picture per px of the currents, and of the energy; how often the pressure is evened out.
const FLOW: f32 = 6.0;
const SOUP: f32 = 2.0;
const PRESSED: usize = 20;
/// Textures the shaders look up (`@group(3)`), beside the sampler.
type Seen<'a> = [&'a wgpu::TextureView; 4];

pub(super) struct Fluid {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    stir: wgpu::RenderPipeline,
    squeezed: wgpu::RenderPipeline,
    pressed: wgpu::RenderPipeline,
    eased: wgpu::RenderPipeline,
    soup: wgpu::RenderPipeline,
    black: wgpu::TextureView,
    sized: Option<Sized>,
    /// What the picture is drawn from: none of it without sound.
    pub(super) bind: wgpu::BindGroup,
}

struct Sized {
    size: (u32, u32),
    flows: [wgpu::TextureView; 2],
    presses: [wgpu::TextureView; 2],
    soups: [wgpu::TextureView; 2],
    turn: usize,
}

impl Fluid {
    pub(super) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        use inku_gpu::util::{sampler_entry, texture_entry};
        let stage = wgpu::ShaderStages::FRAGMENT;
        let seen = |i| texture_entry(i, stage, wgpu::TextureViewDimension::D2, true);
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("inku backdrop fluid"), entries: &[seen(0), seen(1), seen(2), sampler_entry(3, stage), seen(4)] })
    }

    /// `pipeline`: makes one for that entry point, drawing one picture.
    pub(super) fn new(device: &wgpu::Device, layout: wgpu::BindGroupLayout, sampler: wgpu::Sampler, pipeline: impl Fn(&str) -> wgpu::RenderPipeline) -> Fluid {
        let black = super::lens::texture(device, "inku backdrop still fluid", (1, 1));
        let bind = bound(device, &layout, &sampler, [&black; 4]);
        Fluid { stir: pipeline("fs_flow"), squeezed: pipeline("fs_squeezed"), pressed: pipeline("fs_pressed"), eased: pipeline("fs_eased"), soup: pipeline("fs_soup"), layout, sampler, black, sized: None, bind }
    }

    pub(super) fn rest(&mut self, device: &wgpu::Device) {
        if self.sized.take().is_some() {
            self.bind = bound(device, &self.layout, &self.sampler, [&self.black; 4]);
        }
    }

    /// Move on by a frame. `size`: the picture's; `over`: how much larger these are (they reach past it); `given`: what shone in the last picture.
    pub(super) fn step(&mut self, device: &wgpu::Device, size: (u32, u32), over: f32, given: Option<&wgpu::TextureView>, mut begin: impl FnMut(&wgpu::TextureView, &wgpu::RenderPipeline, &wgpu::BindGroup)) {
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            let part = |n: f32| [size.0, size.1].map(|v| ((v as f32 * over / n).ceil() as u32).clamp(8, 1920));
            let two = |label: &str, n: f32| [0, 1].map(|_| { let [w, h] = part(n); super::lens::texture(device, label, (w, h)) });
            self.sized = Some(Sized { size, flows: two("inku backdrop currents", FLOW), presses: two("inku backdrop pressure", FLOW), soups: two("inku backdrop energy", SOUP), turn: 0 });
        }
        let s = self.sized.as_mut().expect("made above");
        s.turn = 1 - s.turn;
        let (now, was) = (s.turn, 1 - s.turn);
        let no = &self.black;
        let bind = |seen: Seen| bound(device, &self.layout, &self.sampler, seen);
        let ([flow, press, soup], given) = ([&s.flows, &s.presses, &s.soups], given.unwrap_or(no));
        // (The currents end up where they began, so that the last frame's are always in the same one.)
        begin(&flow[1], &self.stir, &bind([no, &flow[0], no, no]));
        begin(&press[0], &self.squeezed, &bind([no, &flow[1], no, no]));
        let to = [bind([no, no, &press[1], no]), bind([no, no, &press[0], no])];
        for i in 0..PRESSED {
            begin(&press[(i + 1) % 2], &self.pressed, &to[(i + 1) % 2]);
        }
        begin(&flow[0], &self.eased, &bind([no, &flow[1], &press[PRESSED % 2], no]));
        begin(&soup[now], &self.soup, &bind([&soup[was], &flow[0], no, given]));
        self.bind = bind([&soup[now], &flow[0], no, no]);
    }
}

fn bound(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, [soup, flow, press, given]: Seen) -> wgpu::BindGroup {
    let view = |binding, view| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) };
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("inku backdrop fluid"),
        layout,
        entries: &[view(0, soup), view(1, flow), view(2, press), wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) }, view(4, given)],
    })
}
