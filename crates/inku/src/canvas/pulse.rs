//! The undo/redo pulse: a glow that grows out of the pixels a history step changed, and light
//! at the window's edges towards what it changed out of sight.

use super::*;

/// Undo / redo ripple: how long it lasts, how many are kept at once (holding Ctrl+Z only adds
/// more, each on its own clock), and its colours (below).
pub(super) const PULSE_US: i64 = 560_000;

pub(super) const MAX_PULSES: usize = 32;

/// Without the GPU overlay, the ripple is pre-drawn as this many frames (cross-faded while it plays).
pub(super) const PULSE_FRAMES: usize = 6;

/// Size of one texel of the ripple's field on screen, and how far the ring travels, in screen
/// pixels. (The shader's `PULSE_REACH`.)
pub(super) const PULSE_CELL_PX: f64 = 1.5;

pub(super) const PULSE_REACH_PX: f32 = 18.0;

/// The field's signed distance (screen px) as bytes: -IN..OUT -> 0..255. (The shader's
/// `PULSE_IN` / `PULSE_OUT`.)
pub(super) const PULSE_FIELD_IN: f32 = 12.0;

pub(super) const PULSE_FIELD_OUT: f32 = 40.0;

/// Names each ripple's field for the GPU overlay (uploaded once, on its first frame).
pub(super) static PULSE_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// The most texels across (before the margin) one ripple's texture gets.
pub(super) const PULSE_MAX_CELLS: f64 = 192.0;

pub(super) const UNDO_GRAD: (Rgb, Rgb) = ((1.0, 0.82, 0.28), (1.0, 0.36, 0.50));

pub(super) const REDO_GRAD: (Rgb, Rgb) = ((0.28, 0.86, 1.0), (0.60, 0.42, 1.0));

/// A ripple around what one undo or redo just changed: a bright flash and a sheen on the changed
/// pixels, and a ring (and its echo) that leaves their outline, travels outwards and fades, over
/// a faint halo. All the tiles of a step are one shape, so a stroke across tiles gets one outline
/// and no seams. The signed distance to that outline is worked out once, when the step is
/// undone; the GPU overlay's shader animates it every frame (`gpu_canvas/selection.rs`).
/// Without it, the frames are drawn once into one small texture (side by side) the first time
/// it is shown and cross-faded. Each ripple has its own clock.
pub(super) struct Pulse {
    pub(super) id: u64,
    /// Signed distance, screen px (positive outside), per texel, and as bytes for the GPU.
    pub(super) sd: Vec<f32>,
    pub(super) field: Arc<Vec<u8>>,
    /// Texels across and down, the margin round the changed area, the area's span (texels).
    pub(super) size: (usize, usize),
    pub(super) margin: usize,
    pub(super) span: f32,
    /// Screen px per texel when it was made.
    pub(super) cs: f32,
    pub(super) grad: (Rgb, Rgb),
    /// The field's place on the canvas: x, y, width, height.
    pub(super) r: (f32, f32, f32, f32),
    /// `glib::monotonic_time` when it started.
    pub(super) at: i64,
    /// The pre-drawn frames, for the GSK path (made the first time they are needed).
    pub(super) baked: std::cell::OnceCell<gdk::Texture>,
}

/// How long the edge light towards out-of-sight changes lasts, how long it takes to come up,
/// and when it starts to fade.
pub(super) const EDGE_US: i64 = 1_500_000;

pub(super) const EDGE_IN_US: i64 = 70_000;

pub(super) const EDGE_HOLD_US: i64 = 350_000;

/// What one undo / redo changed, kept for the edge light while it lasts: the changed areas
/// (canvas px: x0, y0, x1, y1), its colours, when it happened. The light is worked out from
/// them afresh every frame, so it follows the view while it pans.
pub(super) struct EdgeFlash {
    pub(super) rects: Vec<(f64, f64, f64, f64)>,
    pub(super) grad: (Rgb, Rgb),
    pub(super) at: i64,
}

impl EdgeFlash {
    /// Strength now: quickly up, a moment held, then a slow fade.
    fn envelope(&self, now: i64) -> f32 {
        let age = now - self.at;
        let rise = smoothstep(age as f32 / EDGE_IN_US as f32);
        let fall = 1.0 - smoothstep((age - EDGE_HOLD_US) as f32 / (EDGE_US - EDGE_HOLD_US) as f32);
        rise * fall
    }
}

/// "No source here" for `edt` (a squared distance bigger than any in a ripple's texture).
pub(super) const EDT_FAR: f32 = 1.0e6;

/// Squared Euclidean distance from every cell of a `w` x `h` grid to the nearest cell that holds
/// 0 (`f` is 0 at sources, `EDT_FAR` elsewhere): the exact linear-time transform of Felzenszwalb
/// and Huttenlocher, one sweep down the columns and one along the rows.
pub(super) fn edt(f: &[f32], w: usize, h: usize) -> Vec<f32> {
    fn line(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
        let n = f.len();
        let mut k = 0usize;
        v[0] = 0;
        z[0] = f32::NEG_INFINITY;
        z[1] = f32::INFINITY;
        for q in 1..n {
            loop {
                let p = v[k];
                let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
                if k > 0 && s <= z[k] {
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        k = 0;
        for (q, o) in out.iter_mut().enumerate() {
            while z[k + 1] < q as f32 {
                k += 1;
            }
            let dq = q as f32 - v[k] as f32;
            *o = dq * dq + f[v[k]];
        }
    }
    let n = w.max(h);
    let (mut v, mut z) = (vec![0usize; n], vec![0f32; n + 1]);
    let mut tmp = vec![0f32; n];
    let mut col = vec![0f32; h];
    let mut res = f.to_vec();
    for x in 0..w {
        for y in 0..h {
            col[y] = res[y * w + x];
        }
        line(&col, &mut tmp[..h], &mut v, &mut z);
        for y in 0..h {
            res[y * w + x] = tmp[y];
        }
    }
    for y in 0..h {
        let row: Vec<f32> = res[y * w..(y + 1) * w].to_vec();
        line(&row, &mut tmp[..w], &mut v, &mut z);
        res[y * w..(y + 1) * w].copy_from_slice(&tmp[..w]);
    }
    res
}

/// Draws the ripple of one step (see `Pulse`). `vis` is the part of the canvas on screen: only that
/// is drawn, so undoing a stroke much bigger than the window still gets fine detail where you
/// look. The changed pixels are put on a grid of small cells (finer than a canvas pixel when
/// zoomed in, never much under `PULSE_CELL_PX` on screen), every cell gets its distance to the
/// nearest changed one, and each frame turns that distance into the flash, the ring and the halo.
pub(super) fn make_pulse(changes: &[doc::Change], zoom: f64, vis: (f64, f64, f64, f64), grad: (Rgb, Rgb)) -> Option<Pulse> {
    // The area to draw: what changed, cut to what is on screen.
    let (mut x0, mut y0, mut x1, mut y1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for ch in changes {
        x0 = x0.min(ch.r.x0);
        y0 = y0.min(ch.r.y0);
        x1 = x1.max(ch.r.x1);
        y1 = y1.max(ch.r.y1);
    }
    let (x0, y0) = (x0.max(vis.0.floor() as i32), y0.max(vis.1.floor() as i32));
    let (x1, y1) = (x1.min(vis.2.ceil() as i32), y1.min(vis.3.ceil() as i32));
    if x1 <= x0 || y1 <= y0 {
        return None; // off screen: nothing to show
    }
    let (rw, rh) = ((x1 - x0) as f64, (y1 - y0) as f64);
    let c = (PULSE_CELL_PX / zoom.max(1e-6)).max(rw.max(rh) / PULSE_MAX_CELLS) as f32; // canvas px per texel
    let cs = c * zoom as f32; // screen px per texel
    let (gw, gh) = ((rw as f32 / c).ceil() as usize, (rh as f32 / c).ceil() as usize);
    let reach = (((PULSE_REACH_PX + 10.0) / cs).ceil() as usize).clamp(1, 24); // margin for the ring and its tail
    let (tw, th) = (gw + 2 * reach, gh + 2 * reach);

    // 1. Which texels hold changed pixels.
    let mut inside = vec![false; tw * th];
    let mut any = false;
    for ch in changes {
        let (cx0, cy0, cx1, cy1) = (ch.r.x0.max(x0), ch.r.y0.max(y0), ch.r.x1.min(x1), ch.r.y1.min(y1));
        if cx1 <= cx0 || cy1 <= cy0 {
            continue;
        }
        let cw = (ch.r.x1 - ch.r.x0) as usize;
        let Some(mask) = ch.mask.as_deref() else {
            // All of it changed: every texel it covers.
            let gx0 = (((cx0 - x0) as f32 / c) as usize).min(gw - 1) + reach;
            let gx1 = ((((cx1 - 1 - x0) as f32 / c) as usize).min(gw - 1)) + reach + 1;
            for gy in (((cy0 - y0) as f32 / c) as usize).min(gh - 1)..=(((cy1 - 1 - y0) as f32 / c) as usize).min(gh - 1) {
                inside[(gy + reach) * tw + gx0..(gy + reach) * tw + gx1].fill(true);
            }
            any = true;
            continue;
        };
        if c <= 1.0 {
            // Finer than pixels: each texel looks at the pixel under its middle.
            let gx0 = (((cx0 - x0) as f32 / c).floor() as usize).min(gw);
            let gx1 = (((cx1 - x0) as f32 / c).ceil() as usize).min(gw);
            let gy0 = (((cy0 - y0) as f32 / c).floor() as usize).min(gh);
            let gy1 = (((cy1 - y0) as f32 / c).ceil() as usize).min(gh);
            for gy in gy0..gy1 {
                let py = y0 + ((gy as f32 + 0.5) * c) as i32;
                if py < cy0 || py >= cy1 {
                    continue;
                }
                let row = (py - ch.r.y0) as usize * cw;
                for gx in gx0..gx1 {
                    let px = x0 + ((gx as f32 + 0.5) * c) as i32;
                    if px >= cx0 && px < cx1 && mask[row + (px - ch.r.x0) as usize] != 0 {
                        inside[(gy + reach) * tw + gx + reach] = true;
                        any = true;
                    }
                }
            }
        } else {
            // Coarser than pixels: a texel is lit if any pixel in it changed.
            for y in cy0..cy1 {
                let gy = (((y - y0) as f32 / c) as usize).min(gh - 1) + reach;
                let row = (y - ch.r.y0) as usize * cw;
                for x in cx0..cx1 {
                    if mask[row + (x - ch.r.x0) as usize] != 0 {
                        inside[gy * tw + (((x - x0) as f32 / c) as usize).min(gw - 1) + reach] = true;
                        any = true;
                    }
                }
            }
        }
    }
    if !any {
        return None;
    }

    // 2. Signed distance to the edge of the changed shape, in texels (positive outside): the
    // exact Euclidean distance to the nearest changed texel outside, to the nearest unchanged
    // one inside. Unlike a chamfer sweep it gives perfectly round rings with no octagon corners.
    let outside_d = edt(&inside.iter().map(|&i| if i { 0.0 } else { EDT_FAR }).collect::<Vec<_>>(), tw, th);
    let inside_d = edt(&inside.iter().map(|&i| if i { EDT_FAR } else { 0.0 }).collect::<Vec<_>>(), tw, th);
    let sd: Vec<f32> = (0..tw * th)
        .map(|i| if inside[i] { 0.5 - inside_d[i].sqrt() } else { outside_d[i].sqrt() - 0.5 })
        .collect();

    // In screen px from here on, and as bytes for the GPU's field.
    let sd: Vec<f32> = sd.into_iter().map(|d| d * cs).collect();
    let field: Vec<u8> = sd
        .iter()
        .map(|&d| (((d + PULSE_FIELD_IN) / (PULSE_FIELD_IN + PULSE_FIELD_OUT)).clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect();
    let r = (x0 as f32 - reach as f32 * c, y0 as f32 - reach as f32 * c, tw as f32 * c, th as f32 * c);
    Some(Pulse {
        id: PULSE_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        sd,
        field: Arc::new(field),
        size: (tw, th),
        margin: reach,
        span: (gw + gh).max(1) as f32,
        cs,
        grad,
        r,
        at: glib::monotonic_time(),
        baked: std::cell::OnceCell::new(),
    })
}

impl Pulse {
    /// The frames side by side, for the GSK path. Everything is a smooth function of the signed
    /// distance in screen pixels, so the texture holds no hard edges for the stretching to show.
    pub(super) fn bake(&self) -> gdk::Texture {
        let (tw, th) = self.size;
        let (reach, cs, grad) = (self.margin, self.cs, self.grad);
        let sigma = 1.4_f32.max(0.7 * cs); // ring half-thickness
        let feather = 1.2_f32.max(0.8 * cs); // softness of the flash's edge
        let aw = tw * PULSE_FRAMES;
        let mut bytes = vec![0u8; aw * th * 4];
        let span = self.span;
        for k in 0..PULSE_FRAMES {
            let u = k as f32 / (PULSE_FRAMES - 1) as f32;
            let rho = 1.2 + (PULSE_REACH_PX - 1.2) * (1.0 - (1.0 - u).powi(3)); // the ring travels out, easing off
            let ring_amp = 0.9 * (1.0 - u).powf(1.6);
            let core_amp = 0.5 * (1.0 - u / 0.35).max(0.0).powi(2); // the flash is gone in a third of the time
            let halo_amp = 0.16 * (1.0 - u) * (1.0 - u);
            for y in 0..th {
                for x in 0..tw {
                    let ds = self.sd[y * tw + x];
                    let t = (ds - rho) / sigma;
                    let f = (0.5 - ds / (2.0 * feather)).clamp(0.0, 1.0);
                    let core = core_amp * f * f * (3.0 - 2.0 * f);
                    let ring = ring_amp * (-0.5 * t * t).exp() + halo_amp * (-ds.max(0.0) / 7.0).exp();
                    // Hue: near -> far colour with the distance from the shape, shifted a little
                    // along the picture's diagonal.
                    let diag = ((x as f32 - reach as f32) + (y as f32 - reach as f32)) / span;
                    let m = (0.65 * (ds / (PULSE_REACH_PX + 4.0)).clamp(0.0, 1.0) + 0.35 * diag.clamp(0.0, 1.0)).clamp(0.0, 1.0);
                    let base = mix_rgb(grad.0, grad.1, m);
                    let (rc, cc) = (mix_rgb(base, (1.0, 1.0, 1.0), 0.2), mix_rgb(base, (1.0, 1.0, 1.0), 0.55));
                    let a = (core + ring).min(1.0);
                    let o = (y * aw + k * tw + x) * 4;
                    if a > 0.0 {
                        let w = core / (core + ring); // share of the flash in this texel's colour
                        let col = mix_rgb(rc, cc, w);
                        bytes[o] = (col.0 * a * 255.0 + 0.5) as u8;
                        bytes[o + 1] = (col.1 * a * 255.0 + 0.5) as u8;
                        bytes[o + 2] = (col.2 * a * 255.0 + 0.5) as u8;
                        bytes[o + 3] = (a * 255.0 + 0.5) as u8;
                    }
                }
            }
        }
        gdk::MemoryTexture::new(
            aw as i32,
            th as i32,
            gdk::MemoryFormat::R8g8b8a8Premultiplied,
            &glib::Bytes::from_owned(bytes),
            aw * 4,
        )
        .upcast::<gdk::Texture>()
    }

    /// 0..1 through the ripple, and its fade-in (it appears at once, without a pop).
    pub(super) fn moment(&self, now: i64) -> (f32, f32) {
        let age = now - self.at;
        ((age as f32 / PULSE_US as f32).clamp(0.0, 1.0), (age as f32 / 25_000.0).clamp(0.0, 1.0))
    }
}

impl State {
    /// Ripple over what the last undo / redo changed.
    pub(super) fn pulse_changes(&mut self, redo: bool) {
        let changes = self.doc.changes();
        if changes.is_empty() {
            return;
        }
        // The part of the canvas on screen, with a little room for the ring.
        let (w, h) = (self.framing.size.0 as f64, self.framing.size.1 as f64);
        let m = 20.0;
        let (mut ax, mut ay, mut bx, mut by) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (sx, sy) in [(-m, -m), (w + m, -m), (-m, h + m), (w + m, h + m)] {
            let (x, y) = self.view.to_canvas(sx, sy);
            (ax, ay, bx, by) = (ax.min(x), ay.min(y), bx.max(x), by.max(y));
        }
        let grad = if redo { REDO_GRAD } else { UNDO_GRAD };
        self.edges.push(EdgeFlash {
            rects: changes.iter().map(|c| (c.r.x0 as f64, c.r.y0 as f64, c.r.x1 as f64, c.r.y1 as f64)).collect(),
            grad,
            at: glib::monotonic_time(),
        });
        if self.edges.len() > MAX_PULSES {
            self.edges.remove(0);
        }
        if let Some(p) = make_pulse(changes, self.view.zoom, (ax, ay, bx, by), grad) {
            self.pulses.push(p);
            if self.pulses.len() > MAX_PULSES {
                self.pulses.remove(0);
            }
        }
    }

    pub(super) fn expire_pulses(&mut self, now: i64) {
        if !self.pulses.is_empty() {
            self.pulses.retain(|p| now - p.at < PULSE_US);
        }
        self.edges.retain(|e| now - e.at < EDGE_US);
    }

    /// The edge light for the GPU overlay: for every change still lit that reaches out of the
    /// window, the stretch of the window's edge it lies beyond (its projection onto the edge:
    /// a corner, for a change off past one), widened a little and softened round the window.
    pub(super) fn edge_draw(&self) -> inku_compositor::EdgeDraw {
        use inku_compositor::{EDGE_BINS, EdgeDraw};
        if self.edges.is_empty() {
            return EdgeDraw::OFF;
        }
        let now = glib::monotonic_time();
        let (w, h) = (self.framing.size.0 as f64, self.framing.size.1 as f64);
        if w < 1.0 || h < 1.0 {
            return EdgeDraw::OFF;
        }
        let mut bins = [0f32; 4 * EDGE_BINS];
        let pad = 36.0; // how far each stretch is widened along the edge (screen px)
        let mut latest = None;
        for e in &self.edges {
            let env = e.envelope(now);
            if env <= 0.0 {
                continue;
            }
            latest = Some(e);
            for &(cx0, cy0, cx1, cy1) in &e.rects {
                let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
                for (cx, cy) in [(cx0, cy0), (cx1, cy0), (cx0, cy1), (cx1, cy1)] {
                    let (x, y) = self.view.to_screen(cx, cy);
                    (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
                }
                if x0 >= 0.0 && y0 >= 0.0 && x1 <= w && y1 <= h {
                    continue; // all in sight: the ripple shows it
                }
                // Per side (clockwise): is it beyond, and the stretch along it (0..1, clockwise).
                let (cxa, cxb) = (x0.clamp(0.0, w), x1.clamp(0.0, w));
                let (cya, cyb) = (y0.clamp(0.0, h), y1.clamp(0.0, h));
                let sides = [
                    (y0 < 0.0, (cxa - pad) / w, (cxb + pad) / w),
                    (x1 > w, (cya - pad) / h, (cyb + pad) / h),
                    (y1 > h, 1.0 - (cxb + pad) / w, 1.0 - (cxa - pad) / w),
                    (x0 < 0.0, 1.0 - (cyb + pad) / h, 1.0 - (cya - pad) / h),
                ];
                for (side, &(beyond, a, b)) in sides.iter().enumerate() {
                    if !beyond {
                        continue;
                    }
                    let n = EDGE_BINS as f64;
                    let i0 = ((a * n).floor().max(0.0)) as usize;
                    let i1 = ((b * n).ceil().min(n)) as usize;
                    for bin in &mut bins[side * EDGE_BINS + i0..side * EDGE_BINS + i1.max(i0)] {
                        *bin = bin.max(env);
                    }
                }
            }
        }
        let Some(latest) = latest else { return EdgeDraw::OFF };
        // Soften the ends of each stretch (round the window, across the corners).
        let n = bins.len();
        let soft: [f32; 4 * EDGE_BINS] =
            std::array::from_fn(|i| (bins[(i + n - 1) % n] + 2.0 * bins[i] + bins[(i + 1) % n]) * 0.25);
        let bins: [f32; 4 * EDGE_BINS] = std::array::from_fn(|i| soft[i].max(bins[i] * 0.85));
        let (near, far) = latest.grad;
        EdgeDraw {
            bins,
            near: [near.0, near.1, near.2],
            far: [far.0, far.1, far.2],
            spread: (0.14 * w.min(h)).clamp(80.0, 180.0) as f32,
        }
    }

    /// The ripples the GSK way (when the GPU overlay did not draw them with the selection).
    pub(super) fn draw_pulses(&self, snap: &gtk::Snapshot) {
        if self.pulses.is_empty() || self.pulses_on_gpu {
            return;
        }
        let now = glib::monotonic_time();
        enter_canvas_space(snap, &self.view);
        for p in &self.pulses {
            let (t, fade_in) = p.moment(now);
            let tex = p.baked.get_or_init(|| p.bake());
            let pos = t * (PULSE_FRAMES - 1) as f32;
            let k = (pos.floor() as usize).min(PULSE_FRAMES - 1);
            let f = pos - k as f32;
            let (x, y, w, h) = p.r;
            // The two frames around this moment, cross-faded.
            for (frame, weight) in [(k, 1.0 - f), (k + 1, f)] {
                if frame >= PULSE_FRAMES || weight * fade_in < 0.01 {
                    continue;
                }
                snap.push_opacity((weight * fade_in) as f64);
                snap.push_clip(&graphene::Rect::new(x, y, w, h));
                snap.append_scaled_texture(
                    tex,
                    gsk::ScalingFilter::Linear,
                    &graphene::Rect::new(x - frame as f32 * w, y, w * PULSE_FRAMES as f32, h),
                );
                snap.pop();
                snap.pop();
            }
        }
        snap.restore();
    }
}
