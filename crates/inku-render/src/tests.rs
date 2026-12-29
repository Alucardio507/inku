//! Tests of the tile cache: mips, residency, the worker and the GPU path against the CPU.

use super::*;

#[test]
fn outside_the_canvas_repeats_the_edge_pixels() {
    let at = |x: i32, y: i32| (y * doc::BUF + x) as usize;
    // Canvas 300 x 260 = 2 x 2 tiles; tile (1,1) holds canvas x 256..300 and y 256..260.
    let (rx, ry) = (doc::GUTTER + 44, doc::GUTTER + 4);
    let mut b = vec![0u32; (doc::BUF * doc::BUF) as usize];
    for y in 0..ry {
        for x in 0..rx {
            b[at(x, y)] = 1 + (y * 1000 + x) as u32;
        }
    }
    clamp_outside(&mut b, 1, 1, 2, 2, 300, 260);
    assert_eq!(b[at(rx, 5)], b[at(rx - 1, 5)]);
    assert_eq!(b[at(doc::BUF - 1, 5)], b[at(rx - 1, 5)]);
    assert_eq!(b[at(7, ry)], b[at(7, ry - 1)]);
    assert_eq!(b[at(7, doc::BUF - 1)], b[at(7, ry - 1)]);
    assert_eq!(b[at(doc::BUF - 1, doc::BUF - 1)], b[at(rx - 1, ry - 1)]);
    assert_eq!(b[at(0, 0)], 1);
    assert_eq!(b[at(3, 3)], 1 + (3 * 1000 + 3) as u32);

    let mut t = vec![0u32; (doc::BUF * doc::BUF) as usize];
    for y in doc::GUTTER..doc::BUF {
        for x in doc::GUTTER..doc::BUF {
            t[at(x, y)] = 1 + (y * 1000 + x) as u32;
        }
    }
    let keep = t[at(doc::BUF - 1, doc::BUF - 1)];
    clamp_outside(&mut t, 0, 0, 2, 2, 300, 260);
    assert_eq!(t[at(0, 40)], t[at(doc::GUTTER, 40)]);
    assert_eq!(t[at(40, 0)], t[at(40, doc::GUTTER)]);
    assert_eq!(t[at(0, 0)], t[at(doc::GUTTER, doc::GUTTER)]);
    assert_eq!(t[at(doc::BUF - 1, doc::BUF - 1)], keep);
}

#[test]
fn mip_factor_tracks_device_pixel_scale_in_power_of_two_steps() {
    assert_eq!(texture_mip_factor(1.0, 1.0), 1);
    assert_eq!(texture_mip_factor(0.5, 1.0), 2);
    assert_eq!(texture_mip_factor(0.25, 1.0), 4);
    assert_eq!(texture_mip_factor(0.125, 1.0), 8);
    assert_eq!(texture_mip_factor(0.25, 2.0), 2);
    assert_eq!(texture_mip_factor(0.01, 1.0), 16);
}

#[test]
fn mip_damage_rounds_outward_to_cover_filter_footprints() {
    let damage = IRect { x0: 3, y0: 5, x1: 9, y1: 10 };
    assert_eq!(mip_region_bounds(damage, 4), Some((0, 0, 6, 6)));
    assert_eq!(mip_region_bounds(IRect::EMPTY, 4), None);
    assert_eq!(mip_region_bounds(IRect { x0: 383, y0: 383, x1: 384, y1: 384 }, 16), Some((20, 20, 4, 4)));
}

#[test]
fn the_coarser_level_fades_in_before_the_switch_to_it() {
    // Level 2 is shown from device scale 0.5 down to 0.25; its last 0.3 octave fades level 4 in.
    assert_eq!(coarser_fade(0.45, 1.0, 2), None);
    let (factor, t) = coarser_fade(0.25 * 2f64.powf(0.15), 1.0, 2).unwrap();
    assert_eq!(factor, 4);
    assert!((t - 0.5).abs() < 1e-9 && (coarser_share(t, 0.0) - 0.5).abs() < 1e-6, "{t}");
    // All of it at the switch, and rising all the way (no step anywhere), also for a fade that
    // could only start late.
    for from in [0.0, 0.6] {
        let mut last = 0.0;
        for i in 0..=100 {
            let scale = 0.25 * 2f64.powf(COARSER_FADE * (1.0 - i as f64 / 100.0)) + 1e-12;
            let share = coarser_fade(scale, 1.0, 2).map_or(0.0, |(_, t)| coarser_share(t, from));
            assert!(share >= last && share - last < 0.06, "{share} after {last}");
            last = share;
        }
        assert!(last > 0.999);
    }
    assert_eq!(coarser_share(0.5, 0.6), 0.0);
    // Never past the coarsest level, at or above full size, or over a level drawn coarser than
    // the zoom picks (to fit video memory).
    assert_eq!(coarser_fade(0.02, 1.0, 16), None);
    assert_eq!(coarser_fade(1.0, 1.0, 1), None);
    assert_eq!(coarser_fade(0.27, 1.0, 4), None);
    // The device scale counts, not the zoom alone.
    assert_eq!(coarser_fade(0.13, 2.0, 2).map(|(f, _)| f), Some(4));
}

#[test]
fn prefetch_targets_the_level_the_zoom_is_heading_for() {
    // Going out, late in the octave: the next coarser level.
    assert_eq!(prefetch_mip_factor(0.55, 1.0), Some(2));
    assert_eq!(prefetch_mip_factor(0.3, 1.0), Some(4));
    // Going in, early in the octave: the next finer level.
    assert_eq!(prefetch_mip_factor(0.45, 1.0), Some(1));
    assert_eq!(prefetch_mip_factor(0.2, 1.0), Some(2));
    // Mid-octave, at or above 1:1, and far beyond the coarsest level: nothing to cross.
    assert_eq!(prefetch_mip_factor(0.73, 1.0), None);
    // (Going out, from half way: 0.7 is 0.51 octave in.)
    assert_eq!(prefetch_mip_factor(0.7, 1.0), Some(2));
    assert_eq!(prefetch_mip_factor(1.5, 1.0), None);
    assert_eq!(prefetch_mip_factor(0.01, 1.0), None);
    // It never changes the level that is shown.
    assert_eq!(texture_mip_factor(0.55, 1.0), 1);
    assert_eq!(texture_mip_factor(0.3, 1.0), 2);
}

#[test]
fn prefetch_ring_grows_as_tiles_shrink_on_screen() {
    assert_eq!(prefetch_ring(1.0, 1.0), 1);
    assert_eq!(prefetch_ring(0.25, 1.0), 4);
    assert_eq!(prefetch_ring(0.01, 1.0), 4);
}

#[test]
fn eviction_keeps_protected_and_recent_entries() {
    let key = |i: usize| TileKey { document_id: 1, layer_id: 1, tile_index: i, mip_factor: 8, smooth: true, gpu_mips: false };
    let standin = TileKey { mip_factor: STANDIN_FACTOR, ..key(99) };
    let mut map: HashMap<TileKey, u64> = HashMap::default();
    for i in 0..4 {
        map.insert(key(i), i as u64); // used stamp = index: 0 is the oldest
    }
    map.insert(standin, 0); // the oldest of all, but a stand-in
    let protected: HashSet<TileKey> = [key(0)].into_iter().collect();
    // Room for two unprotected entries, trimmed with headroom (to 85%: 1.7 entries): of 1, 2
    // and 3 the two oldest go and the newest stays; 0 is protected.
    trim_lru(&mut map, &protected, key_bytes(&key(0)) * 2, |used| *used, |_| false);
    assert!(map.contains_key(&key(0)));
    assert!(!map.contains_key(&key(1)) && !map.contains_key(&key(2)));
    assert!(map.contains_key(&key(3)));
    assert!(map.contains_key(&standin));
    // Under budget: nothing is touched.
    let before = map.len();
    trim_lru(&mut map, &protected, key_bytes(&key(0)) * 2, |used| *used, |_| false);
    assert_eq!(map.len(), before);
}

// ---- the cache end to end, on the GPU canvas ------------------------------------------

/// A tile cache drawing into a GPU canvas, or None where this machine has none (skips).
fn gpu_cache() -> Option<(TileTextureCache, std::sync::MutexGuard<'static, ()>)> {
    let (canvas, guard) = inku_compositor::testing::test_canvas()?;
    let cache = TileTextureCache { gpu: Some(canvas), gpu_tried: true, ..Default::default() };
    Some((cache, guard))
}

/// A busy document: every pixel different, alpha over its whole range, a second layer that
/// covers only part of the canvas (so some tiles are missing).
fn busy_stack(w: i32, h: i32, seed: u32) -> LayerStack {
    LayerStack::from_data(doc::StackData { w, h, layers: vec![busy_layer(w, h, seed, "base", false), busy_layer(w, h, seed, "part", true)], active: 0 })
}

/// A layer of `busy_stack` (`part`: only its top-left corner).
fn busy_layer(w: i32, h: i32, seed: u32, name: &str, part: bool) -> doc::LayerData {
    {
        let rgba: Vec<u8> = (0..(w * h) as u32)
            .flat_map(|i| {
                let (x, y) = (i % w as u32, i / w as u32);
                if part && (x > 500 || y > 400) {
                    return [0, 0, 0, 0];
                }
                let a = ((x * 13 + y * 7 + seed) % 256) as u8;
                let c = |k: u32| (((x * k) ^ (y * (k + 2)) ^ seed) % 256) as u8;
                [c(5).min(a), c(11).min(a), c(17).min(a), a]
            })
            .collect();
        doc::LayerData { name: name.into(), visible: true, locked: false, opacity: 1.0, pixels: doc::data_from_pixels(w, h, 4, &rgba) }
    }
}

/// What the canvas draws: the projection's segments, or every layer.
fn shown_layers(cache: &TileTextureCache, stack: &LayerStack) -> Vec<usize> {
    match cache.shown_layers() {
        Some(shown) => shown.into_iter().map(|(index, _)| index).collect(),
        None => (0..stack.layer_count()).collect(),
    }
}

/// Passes over the whole canvas at `factor` until nothing in view waits for its level.
fn settle(cache: &mut TileTextureCache, stack: &mut LayerStack, factor: u8, smooth: bool) {
    let (tw, th) = stack.tile_grid();
    for _ in 0..4000 {
        cache.prepare_visible_tiles(stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
        for layer in shown_layers(cache, stack) {
            for ty in 0..th {
                for tx in 0..tw {
                    let _ = cache.tile_texture(stack, layer, tx, ty);
                }
            }
        }
        if !cache.pending_required() {
            return;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    panic!(
        "tiles never settled at 1/{factor} (smooth {smooth}): resident {} (complete {}), busy {}, required {}, stand-ins busy {}, in flight {}",
        cache.residency.on,
        cache.residency.complete.is_some(),
        cache.residency_busy,
        cache.required_keys.len(),
        cache.standin_busy,
        cache.inflight.len()
    );
}

/// Every tile the cache hands out is a slot of its own level whose texels are the CPU
/// reference picture (`prepare_tile_pixels`). Hard mips and full resolution: exact. Smooth:
/// the GPU and CPU Lanczos3 round apart by at most `SMOOTH_TOLERANCE` per channel.
fn check(cache: &mut TileTextureCache, stack: &mut LayerStack, factor: u8, smooth: bool, what: &str) {
    const SMOOTH_TOLERANCE: u32 = 2;
    let tolerance = if smooth && factor > 1 { SMOOTH_TOLERANCE } else { 0 };
    let (tw, th) = stack.tile_grid();
    let mut tiles = 0;
    for layer in shown_layers(cache, stack) {
        for ty in 0..th {
            for tx in 0..tw {
                let Some(picture) = cache.cpu_picture(stack, layer, tx, ty) else { continue };
                let Some(TileTex::Gpu(slot)) = cache.tile_texture(stack, layer, tx, ty) else {
                    panic!("{what}: layer {layer} tile ({tx},{ty}) has no GPU picture at 1/{factor}");
                };
                assert_eq!(1u8 << slot.exp(), factor, "{what}: layer {layer} tile ({tx},{ty}) shown from another level");
                let want = prepare_tile_pixels(picture, factor as usize, smooth);
                let got = cache.gpu.as_mut().unwrap().read_slot(&slot).expect("read back");
                let worst = want
                    .iter()
                    .zip(got.as_chunks::<4>().0)
                    .flat_map(|(w, g)| (0..4).map(move |c| (w.to_ne_bytes()[c] as i32 - g[c] as i32).unsigned_abs()))
                    .max()
                    .unwrap_or(0);
                assert!(
                    worst <= tolerance,
                    "{what} (smooth {smooth}): layer {layer} tile ({tx},{ty}) at 1/{factor} differs from the CPU by {worst} (tolerance {tolerance})"
                );
                tiles += 1;
            }
        }
    }
    assert!(tiles > 0, "{what}: nothing was checked");
}

/// A GPU stroke's output: `colour` over every pixel of `rect` (one chunk, full spans).
fn brush_output(rect: IRect, colour: u32) -> inku_brush::gpu_ink::BrushOutput {
    let context = inku_gpu::shared_context().expect("a GPU");
    let (w, h) = (rect.x1 - rect.x0, rect.y1 - rect.y0);
    let mut words = vec![colour; (w * h) as usize];
    let span_word = words.len() as u32;
    for _ in 0..h {
        words.extend([!0u32, w as u32]);
    }
    let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test brush output"),
        size: (words.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.queue.write_buffer(&buffer, 0, doc::as_bytes(&words));
    inku_brush::gpu_ink::BrushOutput {
        buffer,
        chunks: vec![inku_brush::gpu_ink::OutputChunk { rect, painted_word: 0, span_word, span_x0: rect.x0 }],
    }
}

/// A GPU stroke as the canvas runs one: results into the resident tiles first, a pass at the
/// view's level, then the readback lands in the document, the ahead tiles are verified, the
/// stroke ends and the view settles.
fn gpu_stroke(cache: &mut TileTextureCache, stack: &mut LayerStack, factor: u8, smooth: bool, rect: IRect, what: &str) {
    let colour = u32::from_ne_bytes([200, 40, 90, 255]);
    let (tw, th) = stack.tile_grid();
    let active = stack.active_index();
    cache.gpu_apply_brush(stack, active, vec![brush_output(rect, colour)], smooth);
    cache.prepare_visible_tiles(stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
    stack.begin_stroke();
    stack.fill_rect(rect, inku_core::pixel::Ink::solid(colour));
    stack.end_stroke();
    cache.prepare_visible_tiles(stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
    let (compared, differing) = cache.gpu_verify_ahead(stack);
    assert!(compared > 0, "{what}: the stroke made no tile resident");
    assert_eq!(differing, 0, "{what}: resident tiles differ from the document");
    // While the stroke runs, the view's picture of a painted tile is the one reduced from
    // its resident copy: it must already be what the document now holds.
    settle(cache, stack, factor, smooth);
    check(cache, stack, factor, smooth, &format!("{what}, during the stroke"));
    cache.gpu_stroke_ended(stack);
    settle(cache, stack, factor, smooth);
    check(cache, stack, factor, smooth, &format!("{what}, after the stroke"));
}

/// Paper (one colour everywhere: its whole tiles are kept as that colour, no slot) under a
/// translucent layer: merged like any source, a stroke on the paper gives the tiles it touches
/// a slot holding the paper first, and an undo of the stroke brings the paper back. Live or
/// not, resident or not.
#[test]
fn paper_is_kept_as_its_colour_and_painted_like_any_tile() {
    for live in [false, true] {
        for (budget_tiles, resident) in [(1u64 << 20, true), (10, false)] {
            let Some((mut cache, _gtk)) = gpu_cache() else { return };
            cache.set_live_layers(if live { &[0] } else { &[] });
            cache.residency.device_local_override = Some(vram_for(&cache, budget_tiles));
            let mut stack = LayerStack::with_paper(1100, 800, (240, 236, 228));
            stack.begin_stroke();
            stack.fill_rect(IRect { x0: 100, y0: 100, x1: 700, y1: 500 }, inku_core::pixel::Ink::solid(u32::from_ne_bytes([20, 40, 60, 128])));
            stack.end_stroke();
            stack.select_layer(0);
            settle(&mut cache, &mut stack, 1, false);
            assert_eq!(cache.residency.on, resident);
            check(&mut cache, &mut stack, 1, false, "paper");
            let colours = cache.sources.values().filter(|s| matches!(s.pixels, SourcePixels::Colour(_))).count();
            // (A live paper is shown from its own pictures: its sources wait until it is merged.)
            if resident && !live {
                assert!(colours >= 6, "whole paper tiles kept as their colour ({colours})");
            }
            gpu_stroke(&mut cache, &mut stack, 2, false, IRect { x0: 200, y0: 240, x1: 900, y1: 300 }, "stroke over the paper");
            stack.undo();
            settle(&mut cache, &mut stack, 1, false);
            check(&mut cache, &mut stack, 1, false, "paper, the stroke undone");
        }
    }
}

/// Every level, in both filters, through the paths that pick tile keys: first view, zooming
/// through every level, opening another drawing, creating a blank one and painting into it
/// with a GPU stroke at once (before any pass: the path where a reset filter once filed
/// strokes under the wrong key), and an edit while zoomed out.
#[test]
fn gpu_cache_matches_the_cpu_through_open_create_and_strokes() {
    // A budget of plenty, and of 10 tiles (the busy drawings have ~40 tiles; the blank one
    // with a stroke a handful, so it is resident in both).
    // (Live: the stroked layer shown on its own, reduced as a layer, as under a preview.)
    for live in [false, true] {
        for (budget_tiles, resident) in [(1u64 << 20, true), (10, false)] {
            for smooth in [false, true] {
                open_create_and_strokes(smooth, budget_tiles, resident, live);
            }
        }
    }
}

/// Memory running short ends full residency and drops what the document can rebuild; every
/// picture shown then, zoomed, painted and after full residency is back, is still exact.
#[test]
fn pictures_stay_exact_when_memory_runs_short() {
    let gib = 1u64 << 30;
    let (low, plenty) = (Some((gib / 4, 16 * gib)), Some((12 * gib, 16 * gib)));
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        cache.residency.device_local_override = Some(vram_for(&cache, 1 << 20));
        let mut stack = busy_stack(1000, 900, 5);
        settle(&mut cache, &mut stack, 1, smooth);
        assert!(cache.residency.on);
        assert!(!cache.relieve(&stack, plenty, plenty), "nothing to do");
        assert!(cache.residency.on && !cache.sources.is_empty());
        assert!(cache.relieve(&stack, low, plenty), "draw again");
        assert!(!cache.residency.on);
        assert!(!cache.sources.values().any(|s| matches!(s.pixels, SourcePixels::Slot(_))), "sources given back");
        check(&mut cache, &mut stack, 1, smooth, "short, before the next pass");
        for factor in [1u8, 2, 16, 4, 1] {
            settle(&mut cache, &mut stack, factor, smooth);
            check(&mut cache, &mut stack, factor, smooth, "short");
            cache.relieve(&stack, low, plenty);
        }
        gpu_stroke(&mut cache, &mut stack, 2, smooth, IRect { x0: 200, y0: 240, x1: 900, y1: 300 }, "stroke while short");
        assert!(!cache.residency.on, "stays off while short");
        cache.short = Default::default();
        settle(&mut cache, &mut stack, 1, smooth);
        assert!(cache.residency.on, "back with the memory");
        check(&mut cache, &mut stack, 1, smooth, "full residency again");
    }
}

/// Video memory that gives a residency budget of `tiles` tiles on this cache's device.
fn vram_for(cache: &TileTextureCache, tiles: u64) -> u64 {
    let tile_bytes = cache.gpu.as_ref().map_or(0, |g| g.level0_tile_bytes());
    ((tiles * tile_bytes + RESIDENT_HEADROOM) as f64 / RESIDENT_SHARE).ceil() as u64 + 2
}

fn open_create_and_strokes(smooth: bool, budget_tiles: u64, resident: bool, live: bool) {
    {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        cache.set_live_layers(if live { &[0] } else { &[] });
        let vram = vram_for(&cache, budget_tiles);
        cache.residency.device_local_override = Some(vram);
        let mut stack = busy_stack(1000, 900, 0);
        settle(&mut cache, &mut stack, 1, smooth);
        assert!(cache.projection_shown());
        assert_eq!(cache.residency.on, resident, "residency with {vram} bytes of video memory (live {live})");
        for factor in [1u8, 2, 4, 8, 16, 4, 1] {
            settle(&mut cache, &mut stack, factor, smooth);
            check(&mut cache, &mut stack, factor, smooth, "zooming");
        }
        // Opening another drawing.
        cache.clear();
        let mut stack = busy_stack(1100, 800, 77);
        for factor in [4u8, 1, 8] {
            settle(&mut cache, &mut stack, factor, smooth);
            check(&mut cache, &mut stack, factor, smooth, "opened");
        }
        gpu_stroke(&mut cache, &mut stack, 8, smooth, IRect { x0: 300, y0: 280, x1: 620, y1: 330 }, "opened, stroke at 1/8");
        // On the canvas's edges and corners (1100 x 800: the last tiles are partly off the
        // canvas): the scatter writes the edge repeated outward, as the CPU pictures have it.
        gpu_stroke(&mut cache, &mut stack, 2, smooth, IRect { x0: 1000, y0: 700, x1: 1100, y1: 800 }, "stroke into the bottom-right corner");
        gpu_stroke(&mut cache, &mut stack, 4, smooth, IRect { x0: 0, y0: 0, x1: 90, y1: 40 }, "stroke into the top-left corner");
        gpu_stroke(&mut cache, &mut stack, 1, smooth, IRect { x0: 1080, y0: 300, x1: 1100, y1: 520 }, "stroke along the right edge");
        gpu_stroke(&mut cache, &mut stack, 16, smooth, IRect { x0: 400, y0: 790, x1: 700, y1: 800 }, "stroke along the bottom edge");
        // Creating a blank drawing and painting at once.
        cache.clear();
        let mut stack = LayerStack::new(1000, 900);
        gpu_stroke(&mut cache, &mut stack, 4, smooth, IRect { x0: 260, y0: 300, x1: 700, y1: 340 }, "created, stroke at 1/4");
        for factor in [2u8, 16, 1] {
            settle(&mut cache, &mut stack, factor, smooth);
            check(&mut cache, &mut stack, factor, smooth, "created, zooming");
        }
        // A CPU edit while zoomed out (the resident copy is patched and reduced again).
        settle(&mut cache, &mut stack, 2, smooth);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 400, y0: 500, x1: 450, y1: 700 }, inku_core::pixel::Ink::solid(u32::from_ne_bytes([10, 20, 30, 255])));
        stack.end_stroke();
        settle(&mut cache, &mut stack, 2, smooth);
        check(&mut cache, &mut stack, 2, smooth, "edited at 1/2");
        // The filter switched, and a stroke begins before any pass has run with it, while
        // full-resolution copies under both filters exist (the view was shown 1:1 in each).
        settle(&mut cache, &mut stack, 1, !smooth);
        settle(&mut cache, &mut stack, 1, smooth);
        gpu_stroke(&mut cache, &mut stack, 4, !smooth, IRect { x0: 300, y0: 600, x1: 640, y1: 650 }, "filter switched, stroke at once");
    }
}

/// An edit of a whole layer (an effect preview, a fill) while zoomed out: no tile is rebuilt on
/// the spot, every tile keeps showing its previous picture (never a hole), and once the worker
/// is done every tile shows the edit.
#[test]
fn a_whole_layer_edit_keeps_old_pictures_until_the_worker_rebuilds_them() {
    // (Live: the edited layer shown on its own, as under an effect's preview.)
    for (smooth, live) in [(false, false), (true, false), (false, true), (true, true)] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        cache.set_live_layers(if live { &[0] } else { &[] });
        // 9 x 9 tiles: more than `REFRESH_SYNC_TILES` change at once.
        let side = 9 * doc::TILE;
        let mut stack = LayerStack::new(side, side);
        let fill = |stack: &mut LayerStack, rgba: [u8; 4]| {
            stack.begin_stroke();
            stack.fill_rect(IRect { x0: 0, y0: 0, x1: side, y1: side }, inku_core::pixel::Ink::solid(u32::from_ne_bytes(rgba)));
            stack.end_stroke();
        };
        fill(&mut stack, [30, 60, 90, 255]);
        settle(&mut cache, &mut stack, 4, smooth);
        check(&mut cache, &mut stack, 4, smooth, "before the edit");

        fill(&mut stack, [200, 40, 90, 255]);
        let (tw, th) = stack.tile_grid();
        assert!((tw * th) as usize > REFRESH_SYNC_TILES);
        cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, 4, smooth, 0, 0);
        // (The projection of one layer is merged on the GPU, as many as fit a pass: what does not
        // waits there.)
        assert!(!live || cache.pending_required(), "smooth {smooth}: the edited tiles were not left to the worker");
        let layer = if live { 0 } else { PROJECTION };
        for ty in 0..th {
            for tx in 0..tw {
                assert!(cache.tile_texture(&stack, layer, tx, ty).is_some(), "smooth {smooth}, live {live}: tile ({tx},{ty}) is a hole during the edit");
            }
        }
        settle(&mut cache, &mut stack, 4, smooth);
        check(&mut cache, &mut stack, 4, smooth, "after the edit");
    }
}

/// The budget follows the device's video memory, leaves headroom, and does not flap.
#[test]
fn residency_budget_follows_device_memory() {
    let gib = 1u64 << 30;
    let share = |bytes: u64| (bytes as f64 * RESIDENT_SHARE) as u64;
    assert_eq!(resident_budget(16 * gib), share(16 * gib) - RESIDENT_HEADROOM);
    assert_eq!(resident_budget(8 * gib), share(8 * gib) - RESIDENT_HEADROOM);
    assert!(resident_budget(16 * gib) >= 12 * gib, "most of a big card");
    assert_eq!(resident_budget(gib), 0, "small cards keep the tiled residency");
    assert_eq!(resident_budget(0), 0, "unknown memory: never fully resident");
    let tile = 1000u64;
    assert!(resident_fits(100, tile, 100_000, false));
    assert!(!resident_fits(101, tile, 100_000, false), "over budget: not entered");
    assert!(resident_fits(104, tile, 100_000, true), "a little over: kept");
    assert!(!resident_fits(106, tile, 100_000, true), "well over: left");
    assert!(resident_fits(0, tile, 0, false), "an empty drawing fits anything");
}

/// Fully resident: once filled, every zoomed-out level of every tile is built in one pass on
/// the GPU (no worker job) and is the CPU reference picture. Over budget: the tiled path,
/// which builds them on the worker, still gives the same pictures.
#[test]
fn full_residency_builds_every_level_on_the_gpu_in_one_pass() {
    for smooth in [false, true] {
        for (budget_tiles, resident) in [(1u64 << 20, true), (10, false)] {
            let Some((mut cache, _gtk)) = gpu_cache() else { return };
            cache.residency.device_local_override = Some(vram_for(&cache, budget_tiles));
            let mut stack = busy_stack(1000, 900, 5);
            // A view of one corner only: the fill must make the rest resident by itself.
            for _ in 0..4000 {
                cache.prepare_visible_tiles(&mut stack, 0, 0, 0, 0, 1, smooth, 0, 0);
                let _ = cache.tile_texture(&stack, PROJECTION, 0, 0);
                if !cache.pending_required() {
                    break;
                }
            }
            assert_eq!(cache.residency.on, resident);
            let tile_bytes = cache.gpu.as_ref().map_or(0, |g| g.source_tile_bytes());
            assert!(tile_bytes >= inku_compositor::source_texel_bytes(), "a resident source costs at least its texels");
            // (Every tile of the busy drawing has pixels of several colours: each in a slot.)
            let held = cache.sources.values().filter(|s| matches!(s.pixels, SourcePixels::Slot(_))).count();
            if resident {
                assert_eq!(held, stack.source_tile_count(), "every tile resident");
            } else {
                assert!(held < stack.source_tile_count(), "over budget: not filled ({held} of {})", stack.source_tile_count());
            }
            let (tw, th) = stack.tile_grid();
            for factor in [2u8, 4, 8, 16] {
                cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
                if resident {
                    // (Stand-ins asked for while the fill ran may still be on their way.)
                    assert!(cache.inflight.keys().all(|key| key.mip_factor == STANDIN_FACTOR && factor != STANDIN_FACTOR), "1/{factor}: nothing for the worker");
                    assert!(cache.required_keys.is_empty(), "1/{factor}: every tile at its own level at once");
                } else {
                    settle(&mut cache, &mut stack, factor, smooth);
                }
                check(&mut cache, &mut stack, factor, smooth, if resident { "resident" } else { "over budget" });
            }
        }
    }
}

/// The bug the projection exists for: a layer duplicated over itself (opaque thin lines, the
/// rest transparent) looks exactly like the layer alone at every zoom, where reduced layer by
/// layer the copies stacked darker. Also: the projection follows a layer hidden, its opacity,
/// and a stroke on the GPU.
#[test]
fn a_duplicated_layer_looks_the_same_at_every_zoom() {
    let (w, h) = (900, 700);
    let lines = |opacity: f32| {
        let rgba: Vec<u8> = (0..(w * h) as u32)
            .flat_map(|i| {
                let (x, y) = (i % w as u32, i / w as u32);
                if x % 7 == 0 || (x + y) % 11 == 0 { [20, 20, 30, 255] } else { [0, 0, 0, 0] }
            })
            .collect();
        doc::LayerData { name: "sketch".into(), visible: true, locked: false, opacity, pixels: doc::data_from_pixels(w, h, 4, &rgba) }
    };
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        cache.set_live_layers(&[]);
        let one = LayerStack::from_data(doc::StackData { w, h, layers: vec![lines(1.0)], active: 0 });
        let mut two = LayerStack::from_data(doc::StackData { w, h, layers: vec![lines(1.0), lines(1.0)], active: 1 });
        let (tw, th) = two.tile_grid();
        for factor in [1u8, 2, 4, 16] {
            settle(&mut cache, &mut two, factor, smooth);
            assert!(cache.projection_shown());
            check(&mut cache, &mut two, factor, smooth, "duplicated");
            let mut differing = 0usize;
            for ty in 0..th {
                for tx in 0..tw {
                    let Some(TileTex::Gpu(slot)) = cache.tile_texture(&two, PROJECTION, tx, ty) else { panic!("no picture at ({tx},{ty})") };
                    let got = cache.gpu.as_mut().unwrap().read_slot(&slot).unwrap();
                    let alone = prepare_tile_pixels(cpu_picture_of(&one, 0, None, tx, ty).unwrap(), factor as usize, smooth);
                    let tolerance = if smooth && factor > 1 { 2 } else { 0 };
                    differing += alone
                        .iter()
                        .zip(got.as_chunks::<4>().0)
                        .filter(|(a, g)| (0..4).any(|c| (a.to_ne_bytes()[c] as i32 - g[c] as i32).abs() > tolerance))
                        .count();
                }
            }
            assert_eq!(differing, 0, "smooth {smooth}, 1/{factor}: the duplicate changed the picture");
        }
        // Hidden, at half opacity, shown again: the projection follows.
        two.set_layer_visible(1, false);
        settle(&mut cache, &mut two, 4, smooth);
        check(&mut cache, &mut two, 4, smooth, "the copy hidden");
        two.set_layer_visible(1, true);
        settle(&mut cache, &mut two, 4, smooth);
        check(&mut cache, &mut two, 4, smooth, "the copy shown again");
        gpu_stroke(&mut cache, &mut two, 2, smooth, IRect { x0: 100, y0: 200, x1: 600, y1: 260 }, "a stroke on the copy");
        let mut half = LayerStack::from_data(doc::StackData { w, h, layers: vec![lines(0.5), lines(1.0)], active: 1 });
        for factor in [1u8, 4] {
            settle(&mut cache, &mut half, factor, smooth);
            check(&mut cache, &mut half, factor, smooth, "half opacity below");
        }
    }
}

/// Live layers (a floating transform, an effect preview) show on their own between the merged
/// groups of the layers around them, each segment the CPU's picture of what it shows, through
/// strokes on a live layer and on a merged one; released, the whole projection again.
#[test]
fn live_layers_show_apart_between_merged_groups() {
    let (w, h) = (900, 700);
    let lines = || {
        let rgba: Vec<u8> = (0..(w * h) as u32)
            .flat_map(|i| {
                let (x, y) = (i % w as u32, i / w as u32);
                if x % 5 == 0 || (x + 2 * y) % 13 == 0 { [180, 30, 60, 255] } else { [0, 0, 0, 0] }
            })
            .collect();
        doc::LayerData { name: "lines".into(), visible: true, locked: false, opacity: 0.8, pixels: doc::data_from_pixels(w, h, 4, &rgba) }
    };
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        let layers = vec![busy_layer(w, h, 9, "base", false), lines(), busy_layer(w, h, 9, "part", true), lines()];
        let mut stack = LayerStack::from_data(doc::StackData { w, h, layers, active: 1 });
        settle(&mut cache, &mut stack, 4, smooth);
        for live in [&[1usize][..], &[0], &[3], &[1, 2], &[]] {
            cache.set_live_layers(live);
            // Switching: no hole on the first pass, the last segments held meanwhile.
            let (tw, th) = stack.tile_grid();
            cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, 4, smooth, 0, 0);
            for layer in shown_layers(&cache, &stack) {
                for ty in 0..th {
                    for tx in 0..tw {
                        if cache.has_picture(&stack, layer, tx, ty) {
                            assert!(cache.tile_texture(&stack, layer, tx, ty).is_some(), "live {live:?}: a hole at ({tx},{ty}) of {layer}");
                        }
                    }
                }
            }
            for factor in [4u8, 1] {
                settle(&mut cache, &mut stack, factor, smooth);
                check(&mut cache, &mut stack, factor, smooth, &format!("live {live:?}"));
            }
        }
        cache.set_live_layers(&[1]);
        settle(&mut cache, &mut stack, 2, smooth);
        let shown = cache.shown_layers().expect("the projection");
        assert_eq!(shown, vec![(PROJECTION - 1, 0..1), (1, 1..2), (PROJECTION - 2, 2..4)], "below, the live layer, above");
        gpu_stroke(&mut cache, &mut stack, 2, smooth, IRect { x0: 150, y0: 100, x1: 640, y1: 170 }, "a stroke on the live layer");
        stack.select_layer(2);
        gpu_stroke(&mut cache, &mut stack, 4, smooth, IRect { x0: 0, y0: 300, x1: 500, y1: 360 }, "a stroke on a merged layer");
        cache.set_live_layers(&[]);
        for factor in [2u8, 1] {
            settle(&mut cache, &mut stack, factor, smooth);
            check(&mut cache, &mut stack, factor, smooth, "released");
        }
        assert_eq!(cache.shown_layers(), Some(vec![(PROJECTION, 0..4)]));
    }
}

/// 8 x 8 positions of 10 layers: more than a pass merges (`MERGE_LAYERS_PER_PASS`).
fn deep_stack() -> LayerStack {
    let (w, h) = (2048, 2048);
    let layer = |shade: u8| {
        let rgba: Vec<u8> = (0..(w * h) as u32)
            .flat_map(|i| if (i % w as u32 + shade as u32) % 9 < 4 { [shade, 40, 90, 255] } else { [0, 0, 0, 0] })
            .collect();
        doc::LayerData { name: "l".into(), visible: true, locked: false, opacity: 1.0, pixels: doc::data_from_pixels(w, h, 4, &rgba) }
    };
    LayerStack::from_data(doc::StackData { w, h, layers: (0..10).map(|i| layer(i * 25)).collect(), active: 1 })
}

/// A whole layer edited again and again while the zoom goes on: the view still shows other
/// levels, and what was on screen stays there until its new picture is built, never a hole.
#[test]
fn edits_while_a_zoom_is_built_never_show_holes() {
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        let mut stack = deep_stack();
        let (tw, th) = stack.tile_grid();
        settle(&mut cache, &mut stack, 4, smooth);
        for (n, factor) in [1u8, 1, 2, 2, 8, 1].into_iter().enumerate() {
            stack.invert_layers(&[n]);
            cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
            for (tx, ty) in (0..th).flat_map(|ty| (0..tw).map(move |tx| (tx, ty))) {
                assert!(cache.tile_texture(&stack, PROJECTION, tx, ty).is_some(), "edit {n} at 1/{factor}: a hole at ({tx},{ty})");
            }
        }
        settle(&mut cache, &mut stack, 1, smooth);
        check(&mut cache, &mut stack, 1, smooth, "edits while zooming");
    }
}

/// A change of live layers over more pictures than a pass merges: what was shown stays until the
/// new segments are built in view, never a hole meanwhile; then the new ones, exact.
#[test]
fn switching_live_layers_never_shows_holes() {
    let Some((mut cache, _gtk)) = gpu_cache() else { return };
    let mut stack = deep_stack();
    let (tw, th) = stack.tile_grid();
    cache.set_live_layers(&[]);
    settle(&mut cache, &mut stack, 4, true);
    let mut held = 0;
    for live in [&[5usize][..], &[], &[0]] {
        cache.set_live_layers(live);
        for _ in 0..3 {
            cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, 4, true, 0, 0);
            held += (cache.shown != cache.segments) as usize;
            for layer in shown_layers(&cache, &stack) {
                for ty in 0..th {
                    for tx in 0..tw {
                        if cache.has_picture(&stack, layer, tx, ty) {
                            assert!(cache.tile_texture(&stack, layer, tx, ty).is_some(), "live {live:?}: a hole at ({tx},{ty}) of {layer}");
                        }
                    }
                }
            }
        }
        settle(&mut cache, &mut stack, 4, true);
        check(&mut cache, &mut stack, 4, true, &format!("live {live:?}"));
    }
    assert!(held > 0, "every switch was built in one pass: the test shows nothing");
}

/// Strokes as the canvas ends them (the last dabs applied, then the stroke ended, with no pass
/// between), undone and redone, while zooming in and out: every level stays the document's.
#[test]
fn strokes_undo_and_redo_while_zooming_stay_exact() {
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        let mut stack = busy_stack(1100, 900, 3);
        let (tw, th) = stack.tile_grid();
        settle(&mut cache, &mut stack, 2, smooth);
        let colour = u32::from_ne_bytes([30, 160, 90, 255]);
        let strokes = [
            (2u8, IRect { x0: 100, y0: 120, x1: 700, y1: 160 }),
            (4, IRect { x0: 300, y0: 50, x1: 340, y1: 850 }),
            (1, IRect { x0: 600, y0: 400, x1: 1100, y1: 430 }),
            (8, IRect { x0: 0, y0: 700, x1: 900, y1: 760 }),
        ];
        for (n, &(factor, rect)) in strokes.iter().enumerate() {
            settle(&mut cache, &mut stack, factor, smooth);
            // The stroke's first dabs, a pass, then its last dabs and its end at once.
            let first = IRect { x1: (rect.x0 + rect.x1) / 2, ..rect };
            cache.gpu_apply_brush(&mut stack, 0, vec![brush_output(first, colour)], smooth);
            cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, factor, smooth, 0, 0);
            cache.gpu_apply_brush(&mut stack, 0, vec![brush_output(rect, colour)], smooth);
            stack.begin_stroke();
            stack.fill_rect(rect, inku_core::pixel::Ink::solid(colour));
            stack.end_stroke();
            cache.gpu_stroke_ended(&mut stack);
            for f in [factor, 1, 16, 2, factor] {
                settle(&mut cache, &mut stack, f, smooth);
                check(&mut cache, &mut stack, f, smooth, &format!("smooth {smooth}: stroke {n}, then 1/{f}"));
            }
        }
        for step in 0..6 {
            let undo = step % 3 != 2;
            assert!(if undo { stack.undo() } else { stack.redo() });
            for f in [4u8, 1, 8] {
                settle(&mut cache, &mut stack, f, smooth);
                check(&mut cache, &mut stack, f, smooth, &format!("smooth {smooth}: {} {step}, then 1/{f}", if undo { "undo" } else { "redo" }));
            }
        }
    }
}

/// A stroke where its layer had no tiles yet (over another layer's), seen at several levels
/// while it runs, then undone: the pictures made while it ran were the stack's old revision
/// with the stroke in them, and the undo brings that revision back. Never shown again.
#[test]
fn a_stroke_into_empty_tiles_undone_leaves_nothing_behind() {
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        // (Layer 1, "part", is empty right of x = 500 and below y = 400.)
        let mut stack = busy_stack(1100, 900, 4);
        stack.select_layer(1);
        let (tw, th) = stack.tile_grid();
        for f in [1u8, 2, 4, 8] {
            settle(&mut cache, &mut stack, f, smooth);
        }
        let colour = u32::from_ne_bytes([20, 40, 200, 255]);
        let rect = IRect { x0: 560, y0: 450, x1: 1000, y1: 520 };
        assert!(stack.tile_render_metadata(1, 3, 2).is_none(), "layer 1 has a tile at (3, 2)");
        // Painted while the view goes through the levels (each reduced from what it holds).
        for (i, f) in [4u8, 2, 8, 1].into_iter().enumerate() {
            let part = IRect { x1: rect.x0 + (rect.x1 - rect.x0) * (i as i32 + 1) / 4, ..rect };
            cache.gpu_apply_brush(&mut stack, 1, vec![brush_output(part, colour)], smooth);
            cache.prepare_visible_tiles(&mut stack, 0, 0, tw - 1, th - 1, f, smooth, 0, 0);
            for layer in shown_layers(&cache, &stack) {
                for ty in 0..th {
                    for tx in 0..tw {
                        let _ = cache.tile_texture(&stack, layer, tx, ty);
                    }
                }
            }
        }
        stack.begin_stroke();
        stack.fill_rect(rect, inku_core::pixel::Ink::solid(colour));
        stack.end_stroke();
        cache.gpu_stroke_ended(&mut stack);
        settle(&mut cache, &mut stack, 1, smooth);
        assert!(stack.undo());
        for f in [1u8, 4, 2, 8, 16, 1] {
            settle(&mut cache, &mut stack, f, smooth);
            check(&mut cache, &mut stack, f, smooth, &format!("smooth {smooth}: undone, then 1/{f}"));
        }
        assert!(stack.redo());
        for f in [8u8, 2, 1] {
            settle(&mut cache, &mut stack, f, smooth);
            check(&mut cache, &mut stack, f, smooth, &format!("smooth {smooth}: redone, then 1/{f}"));
        }
    }
}

/// A stroke ended as the canvas ends it (its last dabs merged by the next pass), undone while
/// out of view, then a stroke through the same tiles: its merge must not start from the
/// pictures of before the undo (they still hold the undone stroke).
#[test]
fn a_stroke_over_an_undone_one_out_of_view_shows_no_remains() {
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        let mut stack = busy_stack(1100, 900, 6);
        let (tw, th) = stack.tile_grid();
        let pass = |cache: &mut TileTextureCache, stack: &mut LayerStack, view: (i32, i32, i32, i32), f: u8| {
            for _ in 0..50 {
                cache.prepare_visible_tiles(stack, view.0, view.1, view.2, view.3, f, smooth, 0, 0);
                for layer in shown_layers(cache, stack) {
                    for ty in view.1..=view.3 {
                        for tx in view.0..=view.2 {
                            let _ = cache.tile_texture(stack, layer, tx, ty);
                        }
                    }
                }
                if !cache.pending_required() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        let whole = (0, 0, tw - 1, th - 1);
        settle(&mut cache, &mut stack, 1, smooth);
        let stroke = |cache: &mut TileTextureCache, stack: &mut LayerStack, rect: IRect, colour: u32| {
            cache.gpu_apply_brush(stack, 0, vec![brush_output(rect, colour)], smooth);
            stack.begin_stroke();
            stack.fill_rect(rect, inku_core::pixel::Ink::solid(colour));
            stack.end_stroke();
            cache.gpu_stroke_ended(stack);
        };
        // Stroke 1 over tiles (1..=2, 1), ended with no pass between.
        stroke(&mut cache, &mut stack, IRect { x0: 300, y0: 300, x1: 700, y1: 340 }, u32::from_ne_bytes([200, 0, 0, 255]));
        pass(&mut cache, &mut stack, whole, 1);
        // (Nothing of the stroke's bookkeeping outlives it: it would vouch for pictures later.)
        assert!(cache.ahead.projection_merged.is_empty() && cache.ahead.projection_reduced.is_empty(), "smooth {smooth}: the ended stroke left merges marked current");
        assert!(cache.ahead.painted.is_empty() && cache.ahead.painted_region.is_empty(), "smooth {smooth}: the ended stroke left paint to merge");
        // Undone while the view is elsewhere (the bottom-right corner only).
        assert!(stack.undo());
        pass(&mut cache, &mut stack, (3, 3, tw - 1, th - 1), 1);
        // Stroke 2 crossing the same tiles, a pass during it, then the whole view.
        cache.gpu_apply_brush(&mut stack, 0, vec![brush_output(IRect { x0: 600, y0: 100, x1: 640, y1: 600 }, u32::from_ne_bytes([0, 0, 200, 255]))], smooth);
        pass(&mut cache, &mut stack, (3, 3, tw - 1, th - 1), 1);
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: 600, y0: 100, x1: 640, y1: 600 }, inku_core::pixel::Ink::solid(u32::from_ne_bytes([0, 0, 200, 255])));
        stack.end_stroke();
        cache.gpu_stroke_ended(&mut stack);
        for f in [1u8, 4, 2, 1] {
            settle(&mut cache, &mut stack, f, smooth);
            check(&mut cache, &mut stack, f, smooth, &format!("smooth {smooth}: after the second stroke, 1/{f}"));
        }
    }
}

/// The measured budget leaves the rest of the system, the headroom, a stroke over a whole layer
/// and the zoomed-out levels their room: a 16384 px drawing (4096 tile positions) on a 16 GB
/// card with 1.2 GB used elsewhere gets about 8 GB of full-resolution tiles, not 12.
#[test]
fn measured_budget_leaves_room_for_a_stroke_and_the_levels() {
    let gib = 1u64 << 30;
    let reserve = stroke_reserve(4096);
    assert_eq!(reserve, 2304 << 20, "alpha (128 KiB) and pre-stroke copy (256 KiB) of 4096 tiles, half again while growing");
    let budget = measured_budget(16 * gib, gib + gib / 5, 4096);
    assert_eq!(budget, (16 * gib - (gib + gib / 5) - MEASURED_HEADROOM - reserve) / 4 * 3);
    assert!(budget < 9 * gib && budget > 7 * gib);
    assert_eq!(measured_budget(4 * gib, 3 * gib, 4096), 0, "a busy small card: tiled residency");
}


/// A device buffer of `px` (as `effect_input` makes them), and one read back.
fn device_pixels(px: &[u32]) -> wgpu::Buffer {
    let context = inku_gpu::shared_context().unwrap();
    let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (px.len() * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    context.queue.write_buffer(&buffer, 0, doc::as_bytes(px));
    buffer
}

fn read_device(buffer: &wgpu::Buffer) -> Vec<u32> {
    let context = inku_gpu::shared_context().unwrap();
    let readback = context.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: buffer.size(), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &readback, 0, buffer.size());
    context.submit("test", [encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    assert!(context.wait(None, None));
    readback.slice(..).get_mapped_range().unwrap().as_chunks::<4>().0.iter().map(|b| u32::from_ne_bytes(*b)).collect()
}

/// An effect previewed on the GPU: the layer gathered into one picture is its pixels; a result
/// shown in its place is drawn at every zoom as a document whose layer is that result would be,
/// tiles the layer had nothing in included, and the layer is itself again once it is cleared.
#[test]
fn an_effect_preview_on_the_gpu_shows_like_its_result() {
    let (w, h) = (900, 700);
    for smooth in [false, true] {
        let Some((mut cache, _gtk)) = gpu_cache() else { return };
        let mut stack = busy_stack(w, h, 5);
        settle(&mut cache, &mut stack, 1, smooth);
        cache.set_live_layers(&[1]);
        settle(&mut cache, &mut stack, 1, smooth);
        let input = cache.effect_input(&stack, 1).expect("the layer gathered");
        let (_, _, own) = stack.layer_pixels(1).unwrap();
        assert!(read_device(&input) == own, "the gathered layer is its pixels");
        // A result over the whole canvas (the layer covers its top-left corner only).
        let result = busy_layer(w, h, 77, "result", false);
        let reference = LayerStack::from_data(doc::StackData { w, h, layers: vec![busy_layer(w, h, 5, "base", false), result], active: 0 });
        let (_, _, px) = reference.layer_pixels(1).unwrap();
        assert!(cache.show_effect(&stack, 1, &device_pixels(&px)));
        assert!(cache.shows_effect(stack.layer_id(1).unwrap()));
        let (tw, th) = stack.tile_grid();
        let mut reference_cache = TileTextureCache::default();
        reference_cache.set_live_layers(&[1]);
        for factor in [1u8, 4, 2] {
            settle(&mut cache, &mut stack, factor, smooth);
            let tolerance = if smooth && factor > 1 { 2 } else { 0 };
            for ty in 0..th {
                for tx in 0..tw {
                    let want = reference_cache.cpu_picture(&reference, 1, tx, ty).expect("the result has every tile");
                    let want = prepare_tile_pixels(want, factor as usize, smooth);
                    let Some(TileTex::Gpu(slot)) = cache.tile_texture(&stack, 1, tx, ty) else { panic!("no preview picture at ({tx},{ty}) 1/{factor}") };
                    assert_eq!(1u8 << slot.exp(), factor, "({tx},{ty}) shown from another level");
                    let got = cache.gpu.as_mut().unwrap().read_slot(&slot).unwrap();
                    let worst = want.iter().zip(got.as_chunks::<4>().0).flat_map(|(w, g)| (0..4).map(move |c| (w.to_ne_bytes()[c] as i32 - g[c] as i32).unsigned_abs())).max().unwrap_or(0);
                    assert!(worst <= tolerance, "preview ({tx},{ty}) 1/{factor} smooth {smooth}: off by {worst}");
                }
            }
        }
        // A second preview replaces the first.
        let (_, _, again) = busy_stack(w, h, 3).layer_pixels(0).unwrap();
        assert!(cache.show_effect(&stack, 1, &device_pixels(&again)));
        settle(&mut cache, &mut stack, 1, smooth);
        let Some(TileTex::Gpu(slot)) = cache.tile_texture(&stack, 1, 1, 1) else { panic!("no second preview") };
        let got = cache.gpu.as_mut().unwrap().read_slot(&slot).unwrap();
        let second = LayerStack::from_data(doc::StackData { w, h, layers: vec![busy_layer(w, h, 5, "base", false), busy_layer(w, h, 3, "base", false)], active: 0 });
        let want = reference_cache.cpu_picture(&second, 1, 1, 1).unwrap();
        assert!(inku_doc::as_bytes(&want) == &got[..], "the second preview is shown");
        cache.clear_effect(stack.layer_id(1).unwrap());
        for factor in [1u8, 4] {
            settle(&mut cache, &mut stack, factor, smooth);
            check(&mut cache, &mut stack, factor, smooth, "the preview cleared");
        }
    }
}

/// Inverting or recolouring a whole layer, and undoing an invert, is done on the GPU to the
/// sources kept there: every one is current with nothing uploaded, and what is shown is the
/// document's. Several edits between two passes, and one that can only be uploaded, end right too.
#[test]
fn a_whole_layer_map_is_done_on_the_gpu() {
    let Some((mut cache, _gtk)) = gpu_cache() else { return };
    let mut stack = busy_stack(900, 700, 5);
    // A tile kept as its colour, too.
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 256, y1: 256 }, inku_core::pixel::Ink::solid(u32::from_ne_bytes([20, 90, 200, 255])));
    stack.end_stroke();
    let (tw, th) = stack.tile_grid();
    settle(&mut cache, &mut stack, 1, true);
    type Edit = fn(&mut LayerStack) -> bool;
    let steps: [(&str, Edit, bool); 8] = [
        ("invert", |s| s.invert_layers(&[0, 1]), true),
        ("undo", |s| s.undo(), true),
        ("redo", |s| s.redo(), true),
        ("invert and undo at once", |s| s.invert_layers(&[0]) && s.undo(), false),
        ("recolour", |s| s.recolor_layers(&[0], (9, 180, 60)), true),
        ("undo of the recolour", |s| s.undo(), false),
        ("redo of the recolour", |s| s.redo(), true),
        ("invert of the recolour", |s| s.invert_layers(&[0]), true),
    ];
    for (what, edit, mapped) in steps {
        assert!(edit(&mut stack), "{what}");
        cache.map_sources(&stack);
        let current = (0..stack.layer_count()).all(|i| (0..th).all(|ty| (0..tw).all(|tx| cache.source_current(&stack, i, tx, ty))));
        assert_eq!(current, mapped, "{what}: the sources followed on the GPU");
        for factor in [1, 4] {
            settle(&mut cache, &mut stack, factor, true);
            check(&mut cache, &mut stack, factor, true, what);
        }
        let (tiles, differing) = cache.gpu_verify_resident(&stack, usize::MAX);
        assert!(tiles > 0 && differing == 0, "{what}: {differing} pixels of {tiles} sources differ from the document");
    }
}
