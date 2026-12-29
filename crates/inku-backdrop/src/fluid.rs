//! The fluid the sounding background is made of, worked out on the GPU (sound/fluid.wgsl): its currents in a small picture, kept from
//! being squeezed by the pressure they make, and the energy they carry in a finer one. Both are what they were in the last frame,
//! moved on. Nothing is kept while there is no sound.

/// Px of the picture per px of the currents, and of the energy; how often the pressure is evened out.
const FLOW: f32 = 6.0;
const SOUP: f32 = 2.0;
const PRESSED: usize = 4;
/// So many times in each pass.
const STEPS: usize = 5;
/// Textures the shaders look up (`@group(3)`), beside the sampler.
type Seen<'a> = [&'a wgpu::TextureView; 6];

/// `PRESSES` for fluid.wgsl: how much of the pressure so many px away there is in it after `STEPS` steps, and of what has to go out there.
pub(super) fn wgsl() -> String {
    const WIDE: usize = 2 * STEPS + 3;
    let mid = WIDE / 2;
    let mut now = [[[0.0f64; 2]; WIDE]; WIDE];
    now[mid][mid][0] = 1.0;
    for _ in 0..STEPS {
        let was = now;
        for y in 1..WIDE - 1 {
            for x in 1..WIDE - 1 {
                now[y][x] = std::array::from_fn(|i| 0.25 * (was[y - 1][x][i] + was[y + 1][x][i] + was[y][x - 1][i] + was[y][x + 1][i]));
            }
        }
        now[mid][mid][1] -= 0.25;
    }
    let all: Vec<String> = (0..=STEPS).flat_map(|y| (0..=STEPS).map(move |x| (x, y))).map(|(x, y)| format!("vec2<f32>({:e}, {:e})", now[mid + y][mid + x][0], now[mid + y][mid + x][1])).collect();
    format!("const STEPS = {STEPS};\nconst PRESSES = array<vec2<f32>, {}>({});\n", all.len(), all.join(", "))
}

pub(super) struct Fluid {
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    stir: wgpu::RenderPipeline,
    squeezed: wgpu::RenderPipeline,
    pressed: wgpu::RenderPipeline,
    eased: wgpu::RenderPipeline,
    soup: wgpu::RenderPipeline,
    soft: wgpu::RenderPipeline,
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
    /// The energy as it is seen: from near by, and deep down.
    softs: [wgpu::TextureView; 2],
    turn: usize,
    /// What the passes look up, made once: those that are the same in every frame, and by whose turn it is.
    seen: Binds,
    /// (The energy is given what shone in the last picture, which has a size of its own.)
    given: Option<wgpu::TextureView>,
}

struct Binds {
    stir: wgpu::BindGroup,
    squeezed: wgpu::BindGroup,
    pressed: [wgpu::BindGroup; 2],
    eased: wgpu::BindGroup,
    soup: [wgpu::BindGroup; 2],
    soft: [wgpu::BindGroup; 2],
    drawn: [wgpu::BindGroup; 2],
}

impl Fluid {
    pub(super) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        use inku_gpu::util::{sampler_entry, texture_entry};
        let stage = wgpu::ShaderStages::FRAGMENT;
        let seen = |i| texture_entry(i, stage, wgpu::TextureViewDimension::D2, true);
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("inku backdrop fluid"), entries: &[seen(0), seen(1), seen(2), sampler_entry(3, stage), seen(4), seen(5), seen(6)] })
    }

    /// `pipeline`: makes one for that entry point, drawing one picture; `soft`: that of `fs_soft`.
    pub(super) fn new(device: &wgpu::Device, layout: wgpu::BindGroupLayout, sampler: wgpu::Sampler, soft: wgpu::RenderPipeline, pipeline: impl Fn(&str) -> wgpu::RenderPipeline) -> Fluid {
        let black = super::lens::texture(device, "inku backdrop still fluid", (1, 1));
        let bind = bound(device, &layout, &sampler, [&black; 6]);
        Fluid { stir: pipeline("fs_flow"), squeezed: pipeline("fs_squeezed"), pressed: pipeline("fs_pressed"), eased: pipeline("fs_eased"), soup: pipeline("fs_soup"), soft, layout, sampler, black, sized: None, bind }
    }

    pub(super) fn rest(&mut self, device: &wgpu::Device) {
        if self.sized.take().is_some() {
            self.bind = bound(device, &self.layout, &self.sampler, [&self.black; 6]);
        }
    }

    /// Move on by a frame. `size`: the picture's; `over`: how much larger these are (they reach past it); `given`: what shone in the last picture.
    pub(super) fn step(&mut self, device: &wgpu::Device, size: (u32, u32), over: f32, given: Option<&wgpu::TextureView>, mut begin: impl FnMut(&wgpu::TextureView, &wgpu::RenderPipeline, &wgpu::BindGroup)) {
        if self.sized.as_ref().is_none_or(|s| s.size != size) {
            let part = |n: f32| [size.0, size.1].map(|v| ((v as f32 * over / n).ceil() as u32).clamp(8, 1920));
            let two = |label: &str, n: f32| [0, 1].map(|_| { let [w, h] = part(n); super::lens::texture(device, label, (w, h)) });
            let (flow, press, soup) = (two("inku backdrop currents", FLOW), two("inku backdrop pressure", FLOW), two("inku backdrop energy", SOUP));
            let softs = two("inku backdrop soft energy", SOUP);
            let no = &self.black;
            let bind = |seen: Seen| bound(device, &self.layout, &self.sampler, seen);
            let turns = |of: &dyn Fn(usize) -> wgpu::BindGroup| [of(0), of(1)];
            // (The currents end up where they began, so that the last frame's are always in the same one.)
            let seen = Binds {
                stir: bind([no, &flow[0], no, no, no, no]),
                squeezed: bind([no, &flow[1], no, no, no, no]),
                pressed: turns(&|i| bind([no, no, &press[i], no, no, no])),
                eased: bind([no, &flow[1], &press[PRESSED % 2], no, no, no]),
                soup: self.fed(&soup, &flow[0], no, device),
                soft: turns(&|now| bind([&soup[now], no, no, no, no, no])),
                drawn: turns(&|now| bind([&soup[now], &flow[0], no, no, &softs[0], &softs[1]])),
            };
            self.sized = Some(Sized { size, flows: flow, presses: press, soups: soup, softs, turn: 0, seen, given: None });
        }
        let mut s = self.sized.take().expect("made above");
        if s.given.as_ref() != given {
            s.given = given.cloned();
            s.seen.soup = self.fed(&s.soups, &s.flows[0], given.unwrap_or(&self.black), device);
        }
        s.turn = 1 - s.turn;
        let (flow, press, seen) = (&s.flows, &s.presses, &s.seen);
        begin(&flow[1], &self.stir, &seen.stir);
        begin(&press[0], &self.squeezed, &seen.squeezed);
        for i in 0..PRESSED {
            begin(&press[(i + 1) % 2], &self.pressed, &seen.pressed[i % 2]);
        }
        begin(&flow[0], &self.eased, &seen.eased);
        begin(&s.soups[s.turn], &self.soup, &seen.soup[s.turn]);
        self.bind = seen.drawn[s.turn].clone();
        self.sized = Some(s);
    }

    /// What this frame's energy is worked out from, by whose turn it is.
    fn fed(&self, soup: &[wgpu::TextureView; 2], flow: &wgpu::TextureView, given: &wgpu::TextureView, device: &wgpu::Device) -> [wgpu::BindGroup; 2] {
        let no = &self.black;
        [1, 0].map(|was| bound(device, &self.layout, &self.sampler, [&soup[was], flow, no, given, no, no]))
    }

    /// Spread the energy as it is seen (once the small pictures of this frame are there: it goes by the haze in them).
    pub(super) fn soften(&self, begin: impl FnOnce(&[&wgpu::TextureView], &wgpu::RenderPipeline, &wgpu::BindGroup)) {
        if let Some(s) = &self.sized {
            begin(&s.softs.each_ref(), &self.soft, &s.seen.soft[s.turn]);
        }
    }
}

fn bound(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, sampler: &wgpu::Sampler, [soup, flow, press, given, near, deep]: Seen) -> wgpu::BindGroup {
    let view = |binding, view| wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) };
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("inku backdrop fluid"),
        layout,
        entries: &[view(0, soup), view(1, flow), view(2, press), wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(sampler) }, view(4, given), view(5, near), view(6, deep)],
    })
}
