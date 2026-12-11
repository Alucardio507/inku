//! Mixing colours as paint (Kubelka-Munk): the Paint mix space of the wet engine.
//!
//! A colour is given a reflectance spectrum: a smooth curve in `BANDS` bands, the sum of three
//! fixed curves weighted by its linear-RGB channels (`BASIS`, from `scripts/pigment-basis.py`).
//! Two paints mix by their absorption (K) and scattering (S), each in proportion to how much of
//! the paint there is: K/S = (1 - R)^2 / 2R per band, and back R = 1 + K/S - sqrt((K/S)^2 + 2K/S)
//! (computed as its reciprocal conjugate, which does not cancel in f32).
//! That is why blue and yellow make green (their curves overlap in the green), red and blue a dark
//! purple, and a dark paint tints a light one far more than the reverse.
//!
//! Two touches of real paint:
//!   * nothing reflects less than `R_MIN` (black paint is a very dark grey to the model), so a
//!     drop of white in black still shows;
//!   * whites scatter strongly (`WHITE_SCATTER`: S grows with the white in a colour), so white
//!     lightens a colour as white paint does (red + white is pink) instead of barely tinting it.
//!
//! A colour mixed with itself is itself, and the ends of a mix are exactly its two colours (what
//! the spectrum cannot hold of a colour is carried along beside it: `Pigment::rest`).
//!
//! The GPU mirrors this (`wgsl()`, built from the same tables). Pure and GTK-free.

/// Bands of the reflectance spectrum (400..700 nm).
pub(crate) const BANDS: usize = 16;

/// Reflectance of the linear-sRGB primaries [r, g, b] in each band (400..700 nm).
pub(crate) const BASIS: [[f32; 3]; BANDS] = [
    [0.0783746, 0.0000022, 0.9216232],
    [0.0655357, 0.0000000, 0.9344643],
    [0.0443559, 0.0000000, 0.9556441],
    [0.0000000, 0.0382308, 0.9617692],
    [0.0000000, 0.3094374, 0.6905626],
    [0.0000000, 0.6763718, 0.3236282],
    [0.0000000, 0.9594417, 0.0405583],
    [0.0000000, 1.0000000, 0.0000000],
    [0.0000000, 1.0000000, 0.0000000],
    [0.1841122, 0.7704931, 0.0453947],
    [0.8987665, 0.1012335, 0.0000000],
    [1.0000000, 0.0000000, 0.0000000],
    [1.0000000, 0.0000000, 0.0000000],
    [1.0000000, 0.0000000, 0.0000000],
    [1.0000000, 0.0000000, 0.0000000],
    [0.9970948, 0.0029044, 0.0000008],
];
/// A reflectance spectrum to linear sRGB (rows: r, g, b; each sums to 1).
pub(crate) const PROJ: [[f32; BANDS]; 3] = [
    [0.0008019, 0.0189984, 0.0416618, -0.0012773, -0.0452702, -0.0979798, -0.1399446, -0.0868482, 0.0666324, 0.2548549, 0.3797474, 0.3403374, 0.1872056, 0.0650687, 0.0141810, 0.0018306],
    [-0.0012417, -0.0195612, -0.0473419, -0.0194145, 0.0388185, 0.1229159, 0.2487131, 0.2990283, 0.2514838, 0.146822, 0.0328836, -0.0248942, -0.0220772, -0.0065463, -0.0000991, 0.0005110],
    [0.0134123, 0.1444259, 0.3836528, 0.3674597, 0.1729767, 0.0457000, -0.0103733, -0.0326517, -0.0342110, -0.0261975, -0.0146530, -0.0059684, -0.0021774, -0.0009055, -0.0003725, -0.0001172],
];

/// The least any paint reflects.
const R_MIN: f32 = 0.04;
/// How much more a white scatters than a pure colour.
const WHITE_SCATTER: f32 = 6.0;

/// A colour as paint: K per band, S (the same in every band) and what the spectrum does not hold.
#[derive(Clone, Copy)]
struct Pigment {
    k: [f32; BANDS],
    s: f32,
    rest: [f32; 3],
}

fn reflectance(c: [f32; 3]) -> [f32; BANDS] {
    std::array::from_fn(|i| {
        let b = BASIS[i];
        let rho = (b[0] * c[0] + b[1] * c[1] + b[2] * c[2]).clamp(0.0, 1.0);
        R_MIN + (1.0 - R_MIN) * rho
    })
}

/// A reflectance spectrum (with the floor) back to linear RGB.
fn project(r: &[f32; BANDS]) -> [f32; 3] {
    let mut out = [0.0f32; 3];
    for i in 0..BANDS {
        let rho = (r[i] - R_MIN) * (1.0 / (1.0 - R_MIN));
        for k in 0..3 {
            out[k] += PROJ[k][i] * rho;
        }
    }
    out
}

fn pigment(c: [f32; 3]) -> Pigment {
    let r = reflectance(c);
    let s = 1.0 + WHITE_SCATTER * c[0].min(c[1]).min(c[2]).clamp(0.0, 1.0);
    let back = project(&r);
    Pigment {
        k: std::array::from_fn(|i| (1.0 - r[i]) * (1.0 - r[i]) / (2.0 * r[i]) * s),
        s,
        rest: [c[0] - back[0], c[1] - back[1], c[2] - back[2]],
    }
}

/// `f` of paint `b` mixed into `1 - f` of paint `a` (straight linear-RGB colours, 0..=1).
pub(crate) fn mix(a: [f32; 3], b: [f32; 3], f: f32) -> [f32; 3] {
    if f <= 0.0 {
        return a;
    }
    if f >= 1.0 {
        return b;
    }
    let (pa, pb) = (pigment(a), pigment(b));
    let s = pa.s + (pb.s - pa.s) * f;
    let r: [f32; BANDS] = std::array::from_fn(|i| {
        let q = (pa.k[i] + (pb.k[i] - pa.k[i]) * f) / s;
        // 1 + q - sqrt(q^2 + 2q), without its cancellation (the two forms multiply to 1).
        1.0 / (1.0 + q + (q * q + 2.0 * q).sqrt())
    });
    let m = project(&r);
    std::array::from_fn(|k| (m[k] + pa.rest[k] + (pb.rest[k] - pa.rest[k]) * f).clamp(0.0, 1.0))
}

/// `c + (x - c) * t` for premultiplied linear colours `[r, g, b, a]` (alpha 0..=1), mixed as
/// paint: the alpha is the plain mix, the colour is the paint mix weighted by how much paint
/// each side brings (so mixing with nothing only thins a colour).
pub(crate) fn mix_premul(c: [f32; 4], x: [f32; 4], t: f32) -> [f32; 4] {
    let (wc, wx) = ((1.0 - t) * c[3], t * x[3]);
    if t <= 0.0 || t >= 1.0 || wc <= 1e-6 || wx <= 1e-6 {
        return std::array::from_fn(|k| c[k] + (x[k] - c[k]) * t);
    }
    let a = wc + wx;
    let straight = |p: [f32; 4]| [p[0] / p[3], p[1] / p[3], p[2] / p[3]];
    let m = mix(straight(c), straight(x), wx / a);
    [m[0] * a, m[1] * a, m[2] * a, a]
}

/// The WGSL twin: `pigment_mix_premul(c, x, t)`, with the same tables and constants.
pub(crate) fn wgsl() -> String {
    let basis: Vec<String> = BASIS.iter().map(|b| format!("vec3<f32>({:?}, {:?}, {:?})", b[0], b[1], b[2])).collect();
    let proj: Vec<String> = (0..BANDS).map(|i| format!("vec3<f32>({:?}, {:?}, {:?})", PROJ[0][i], PROJ[1][i], PROJ[2][i])).collect();
    format!(
        "
// ---- mixing as paint (pigment.rs) ------------------------------------------------------------------

const PIGMENT_BANDS: u32 = {BANDS}u;
const PIGMENT_R_MIN: f32 = {R_MIN:?};
const PIGMENT_WHITE_SCATTER: f32 = {WHITE_SCATTER:?};
const PIGMENT_BASIS = array<vec3<f32>, {BANDS}>({basis});
const PIGMENT_PROJ = array<vec3<f32>, {BANDS}>({proj});

fn pigment_r(c: vec3<f32>, i: u32) -> f32 {{
    return PIGMENT_R_MIN + (1.0 - PIGMENT_R_MIN) * clamp(dot(PIGMENT_BASIS[i], c), 0.0, 1.0);
}}

fn pigment_rho(r: f32) -> f32 {{
    return (r - PIGMENT_R_MIN) * (1.0 / (1.0 - PIGMENT_R_MIN));
}}

fn pigment_mix(a: vec3<f32>, b: vec3<f32>, f: f32) -> vec3<f32> {{
    if f <= 0.0 {{
        return a;
    }}
    if f >= 1.0 {{
        return b;
    }}
    let sa = 1.0 + PIGMENT_WHITE_SCATTER * clamp(min(a.x, min(a.y, a.z)), 0.0, 1.0);
    let sb = 1.0 + PIGMENT_WHITE_SCATTER * clamp(min(b.x, min(b.y, b.z)), 0.0, 1.0);
    let s = sa + (sb - sa) * f;
    var m = vec3<f32>(0.0);
    var back_a = vec3<f32>(0.0);
    var back_b = vec3<f32>(0.0);
    for (var i = 0u; i < PIGMENT_BANDS; i = i + 1u) {{
        let ra = pigment_r(a, i);
        let rb = pigment_r(b, i);
        let ka = (1.0 - ra) * (1.0 - ra) / (2.0 * ra) * sa;
        let kb = (1.0 - rb) * (1.0 - rb) / (2.0 * rb) * sb;
        let q = (ka + (kb - ka) * f) / s;
        let r = 1.0 / (1.0 + q + sqrt(q * q + 2.0 * q));
        let p = PIGMENT_PROJ[i];
        m = m + p * pigment_rho(r);
        back_a = back_a + p * pigment_rho(ra);
        back_b = back_b + p * pigment_rho(rb);
    }}
    let rest = (a - back_a) + ((b - back_b) - (a - back_a)) * f;
    return clamp(m + rest, vec3<f32>(0.0), vec3<f32>(1.0));
}}

fn pigment_mix_premul(c: vec4<f32>, x: vec4<f32>, t: f32) -> vec4<f32> {{
    let wc = (1.0 - t) * c.w;
    let wx = t * x.w;
    if t <= 0.0 || t >= 1.0 || wc <= 1.0e-6 || wx <= 1.0e-6 {{
        return c + (x - c) * t;
    }}
    let a = wc + wx;
    let m = pigment_mix(c.xyz / c.w, x.xyz / x.w, wx / a);
    return vec4<f32>(m * a, a);
}}
",
        basis = basis.join(", "),
        proj = proj.join(", "),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lin(s: u8) -> f32 {
        let c = s as f32 / 255.0;
        if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
    }

    fn srgb(v: f32) -> f32 {
        let c = v.clamp(0.0, 1.0);
        255.0 * if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 }
    }

    /// Half and half of two sRGB colours, as sRGB.
    fn half(a: [u8; 3], b: [u8; 3]) -> [f32; 3] {
        let m = mix(a.map(lin), b.map(lin), 0.5);
        m.map(srgb)
    }

    /// The CIE 1931 observer, the analytic fit the basis was made with (Wyman, Sloan, Shirley).
    fn cmf(l: f64) -> [f64; 3] {
        let g = |mu: f64, s1: f64, s2: f64| {
            let s = if l < mu { s1 } else { s2 };
            (-0.5 * ((l - mu) / s).powi(2)).exp()
        };
        [
            1.056 * g(599.8, 37.9, 31.0) + 0.362 * g(442.0, 16.0, 26.7) - 0.065 * g(501.1, 20.4, 26.2),
            0.821 * g(568.8, 46.9, 40.5) + 0.286 * g(530.9, 16.3, 31.1),
            1.217 * g(437.0, 11.8, 36.0) + 0.681 * g(459.0, 26.0, 13.8),
        ]
    }

    #[test]
    fn the_basis_is_a_set_of_reflectances_that_project_onto_the_primaries() {
        // The projection is the observer under a white light, into linear sRGB, white to white.
        let m = [[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]];
        let mut p = [[0.0f64; BANDS]; 3];
        for i in 0..BANDS {
            let xyz = cmf(400.0 + 300.0 * i as f64 / (BANDS - 1) as f64);
            for k in 0..3 {
                p[k][i] = m[k][0] * xyz[0] + m[k][1] * xyz[1] + m[k][2] * xyz[2];
            }
        }
        for k in 0..3 {
            let sum: f64 = p[k].iter().sum();
            for i in 0..BANDS {
                assert!((p[k][i] / sum - PROJ[k][i] as f64).abs() < 1e-6, "PROJ[{k}][{i}]");
            }
        }
        for i in 0..BANDS {
            assert!(BASIS[i].iter().all(|&v| (0.0..=1.0).contains(&v)), "band {i} is a reflectance");
            assert!((BASIS[i].iter().sum::<f32>() - 1.0).abs() < 1e-5, "band {i}: white reflects everything");
        }
        for k in 0..3 {
            for j in 0..3 {
                let v: f32 = (0..BANDS).map(|i| PROJ[k][i] * BASIS[i][j]).sum();
                assert!((v - if k == j { 1.0 } else { 0.0 }).abs() < 1e-5, "primary {j} projects to {k}: {v}");
            }
        }
    }

    #[test]
    fn a_mix_ends_on_its_colours_and_a_colour_mixed_with_itself_stays() {
        let (a, b) = ([0.8, 0.1, 0.05], [0.02, 0.3, 0.9]);
        assert_eq!(mix(a, b, 0.0), a);
        assert_eq!(mix(a, b, 1.0), b);
        for c in [a, b, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]] {
            let m = mix(c, c, 0.37);
            for k in 0..3 {
                assert!((m[k] - c[k]).abs() < 1e-4, "{c:?} mixed with itself: {m:?}");
            }
        }
        // Barely moved off an end, barely changed.
        let m = mix(a, b, 1e-4);
        assert!((0..3).all(|k| (m[k] - a[k]).abs() < 1e-2), "{m:?}");
    }

    #[test]
    fn paints_mix_like_paint() {
        let green = half([30, 70, 215], [240, 205, 30]);
        assert!(green[1] > green[0] + 30.0 && green[1] > green[2], "blue + yellow is green: {green:?}");
        let pink = half([255, 0, 0], [255, 255, 255]);
        assert!(pink[0] > 250.0 && pink[1] > 90.0 && pink[1] < 170.0, "red + white is pink: {pink:?}");
        let grey = half([0, 0, 0], [255, 255, 255]);
        assert!(grey[0] > 60.0 && grey[0] < 150.0 && (grey[0] - grey[2]).abs() < 4.0, "black + white is a grey: {grey:?}");
        let purple = half([255, 0, 0], [0, 0, 255]);
        assert!(purple[0] < 120.0 && purple[2] < 120.0 && purple[1] < 40.0, "red + blue is a dark purple: {purple:?}");
        let orange = half([255, 0, 0], [255, 255, 0]);
        assert!(orange[0] > 250.0 && orange[1] > 40.0 && orange[1] < 160.0 && orange[2] < 30.0, "red + yellow is orange: {orange:?}");
        // A dark paint tints a light one more than the reverse.
        let mostly_white = half([255, 255, 255], [0, 0, 128]).iter().sum::<f32>();
        assert!(mostly_white < 3.0 * 200.0, "a quarter of the way is not most of the way: {mostly_white}");
    }

    #[test]
    fn the_gpu_mixes_paint_as_the_cpu_does() {
        crate::gpu::initialize_async();
        for _ in 0..100 {
            if crate::gpu::initialization_finished() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let Some(ctx) = crate::gpu::shared_context() else {
            eprintln!("no compute device: skipping");
            return;
        };
        // Random pairs of premultiplied colours (opaque, translucent, dark, light) and shares.
        let mut x = 0x9e37_79b9u32;
        let mut rnd = || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 10_001) as f32 / 10_000.0
        };
        let mut input: Vec<[f32; 4]> = Vec::new();
        for _ in 0..4096 {
            for _ in 0..2 {
                let a = if rnd() < 0.5 { 1.0 } else { rnd() };
                let (r, g, b) = (rnd().powi(3), rnd().powi(3), rnd().powi(3));
                input.push([r * a, g * a, b * a, a]);
            }
            input.push([rnd(), 0.0, 0.0, 0.0]);
        }
        let n = input.len() / 3;
        let src = wgsl()
            + "
@group(0) @binding(0) var<storage, read> inp: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> outp: array<vec4<f32>>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= arrayLength(&outp) {
        return;
    }
    outp[i] = pigment_mix_premul(inp[3u * i], inp[3u * i + 1u], inp[3u * i + 2u].x);
}
";
        let (device, queue) = (&ctx.device, &ctx.queue);
        let pipe = crate::gpu_util::compute_pipeline(device, "pigment test", &src, "main");
        use wgpu::util::DeviceExt;
        let inp = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(&input),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let bytes = (n * 16) as u64;
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let outp = crate::gpu::make_buffer(device, "pigment out", bytes, usage);
        let read = crate::gpu::make_buffer(device, "pigment read", bytes, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: inp.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: outp.as_entire_binding() },
            ],
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipe);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((n as u32).div_ceil(64), 1, 1);
        }
        enc.copy_buffer_to_buffer(&outp, 0, &read, 0, bytes);
        queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None });
        rx.recv().unwrap().unwrap();
        let view = read.slice(..).get_mapped_range().unwrap();
        let gpu: &[[f32; 4]] = bytemuck::cast_slice(&view);
        let mut worst = (0.0f32, 0usize);
        for i in 0..n {
            let cpu = mix_premul(input[3 * i], input[3 * i + 1], input[3 * i + 2][0]);
            for k in 0..4 {
                let d = (cpu[k] - gpu[i][k]).abs();
                if d > worst.0 {
                    worst = (d, i);
                }
            }
        }
        let i = worst.1;
        assert!(
            worst.0 < 2e-4,
            "{} apart: {:?} + {:?} at {}: cpu {:?}, gpu {:?}",
            worst.0,
            input[3 * i],
            input[3 * i + 1],
            input[3 * i + 2][0],
            mix_premul(input[3 * i], input[3 * i + 1], input[3 * i + 2][0]),
            gpu[i]
        );
    }

    #[test]
    fn premultiplied_mixing_weighs_by_the_paint_there_is() {
        let red = [0.8, 0.0, 0.0, 1.0];
        // Mixing with nothing only thins the colour.
        let m = mix_premul(red, [0.0; 4], 0.5);
        assert!((m[3] - 0.5).abs() < 1e-6 && (m[0] / m[3] - 0.8).abs() < 1e-5, "{m:?}");
        // Half of a half-transparent blue into opaque red: a third of the paint is blue.
        let blue = [0.0, 0.0, 0.45, 0.5];
        let m = mix_premul(red, blue, 0.5);
        let want = mix([0.8, 0.0, 0.0], [0.0, 0.0, 0.9], 1.0 / 3.0);
        assert!((m[3] - 0.75).abs() < 1e-6);
        for k in 0..3 {
            assert!((m[k] / m[3] - want[k]).abs() < 1e-5, "{m:?} vs {want:?}");
        }
    }
}
