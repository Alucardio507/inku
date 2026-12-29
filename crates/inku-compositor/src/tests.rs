//! Tests of the GPU canvas, and the shared test canvas other modules' tests draw with.

use super::*;
use crate::testing::test_canvas;

#[test]
fn upright_view_maps_the_quad_straight_onto_the_texture() {
    let v = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
    assert_eq!(v.uv_basis(), ([0.0, 0.0], [1.0, 0.0], [0.0, 1.0]));
}

#[test]
fn mirrored_and_turned_views_map_corners_like_gsk() {
    // Mirrored left-right: the quad's left edge shows the texture's right edge.
    let m = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (1.0, 0.0), flip: (-1.0, 1.0), linear: false };
    assert_eq!(m.uv_basis(), ([1.0, 0.0], [-1.0, 0.0], [0.0, 1.0]));
    // A quarter turn clockwise (GSK rotate 90): the quad's top-left shows the texture's bottom-left.
    let q = FrameView { size: (1.0, 1.0), scale: 1.0, turn: (0.0, 1.0), flip: (1.0, 1.0), linear: false };
    assert_eq!(q.uv_basis(), ([0.0, 1.0], [0.0, -1.0], [1.0, 0.0]));
}

/// A 64x64 window showing a 64x64 canvas 1:1, ants in two plain bands, nothing else drawn.
fn test_overlay(coverage: Coverage) -> Overlay {
    let band = Band { dir: (1.0, 0.0), period: 100.0, speed: 10.0, rgb: (1.0, 1.0, 1.0), peak: 0.0 };
    Overlay {
        size: (64.0, 64.0),
        scale: 1.0,
        to_canvas: Affine::IDENTITY,
        canvas: (64.0, 64.0),
        to_mask: Affine::IDENTITY,
        mask_extent: (64.0, 64.0),
        coverage,
        time: 0.0,
        fade: 1.0,
        tint: (0.0, 0.0, 0.0, 0.0),
        bands: [band, band],
        origin: (0.0, 0.0),
        accent: (0.2, 0.55, 1.0),
        glow: (0.0, 0.0, 0.0, 0.0),
        glow_colours: ([1.0; 3], [1.0; 3], 0.0, 0.3),
        lasso: Vec::new(),
        pulses: Vec::new(),
        edge: EdgeDraw::OFF,
    }
}

/// The selection overlay builds, draws a mask and a lasso, and puts the ants on the edge:
/// opaque-ish right at the selection's border, nothing far outside it.
#[test]
fn selection_overlay_draws_ants_on_the_edge() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let Some(overlay) = canvas.selection_overlay() else { panic!("the selection overlay failed to build") };
    // A 64x64 canvas, its middle 32x32 selected, shown 1:1 in a 64x64 window.
    let mut mask = vec![0u8; 64 * 64];
    for y in 16..48 {
        mask[y * 64 + 16..y * 64 + 48].fill(255);
    }
    overlay.set_mask(7, 64, 64, &mask);
    let o = Overlay {
        lasso: vec![(2.0, 60.0), (30.0, 60.0), (60.0, 60.0)],
        ..test_overlay(Coverage::Mask(7))
    };
    let _texture = overlay.render(&o).expect("the overlay renders");
    let bytes = overlay.read_newest();
    let alpha = |x: usize, y: usize| bytes[(y * 64 + x) * 4 + 3];
    assert!(alpha(16, 32) > 100, "ants on the left edge: {}", alpha(16, 32));
    assert!(alpha(32, 16) > 100, "ants on the top edge: {}", alpha(32, 16));
    assert!(alpha(32, 32) < 10, "nothing in the middle: {}", alpha(32, 32));
    assert!(alpha(4, 4) < 10, "nothing far outside: {}", alpha(4, 4));
    assert!(alpha(20, 60) > 100, "the lasso line: {}", alpha(20, 60));
}

/// A floating transform's selection: the mask has its own space, carried by the box. Here the
/// box halves it (screen -> mask is x2), so the square 16..48 of the mask shows at 8..24.
#[test]
fn transform_mask_follows_its_box() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let Some(overlay) = canvas.selection_overlay() else { panic!("the selection overlay failed to build") };
    let mut mask = vec![0u8; 64 * 64];
    for y in 16..48 {
        mask[y * 64 + 16..y * 64 + 48].fill(255);
    }
    overlay.set_mask(9, 64, 64, &mask);
    let o = Overlay {
        to_mask: Affine { m: [2.0, 0.0, 0.0, 2.0], t: [0.0, 0.0] },
        ..test_overlay(Coverage::Mask(9))
    };
    let _texture = overlay.render(&o).expect("the overlay renders");
    let bytes = overlay.read_newest();
    let alpha = |x: usize, y: usize| bytes[(y * 64 + x) * 4 + 3];
    assert!(alpha(8, 16) > 100, "ants on the moved left edge: {}", alpha(8, 16));
    assert!(alpha(16, 16) < 10, "nothing in the moved middle: {}", alpha(16, 16));
    assert!(alpha(16, 24) > 100, "ants on the moved bottom edge: {}", alpha(16, 24));
    assert!(alpha(32, 32) < 10, "nothing where the mask is unmoved: {}", alpha(32, 32));
}

/// An undo ripple just started: a flash on the changed square, nothing far from it.
#[test]
fn undo_ripple_flashes_what_changed() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let Some(overlay) = canvas.selection_overlay() else { panic!("the selection overlay failed to build") };
    // Distance to the square 16..48 (screen px = texels here), encoded as the shader reads it.
    let mut field = vec![0u8; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let out = ((16.0 - fx).max(fx - 48.0).max(0.0)).hypot((16.0 - fy).max(fy - 48.0).max(0.0));
            let inn = (fx - 16.0).min(48.0 - fx).min(fy - 16.0).min(48.0 - fy);
            let d = if out > 0.0 { out } else { -inn };
            field[y * 64 + x] = (((d + 12.0) / 52.0).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    let o = Overlay {
        pulses: vec![PulseDraw {
            id: 1,
            field: std::sync::Arc::new(field),
            size: (64, 64),
            rect: (0.0, 0.0, 64.0, 64.0),
            margin: 16.0,
            span: 64.0,
            t: 0.01,
            fade: 1.0,
            near: (1.0, 0.8, 0.3),
            far: (1.0, 0.4, 0.5),
        }],
        ..test_overlay(Coverage::Nothing)
    };
    let _texture = overlay.render(&o).expect("the overlay renders");
    let bytes = overlay.read_newest();
    let alpha = |x: usize, y: usize| bytes[(y * 64 + x) * 4 + 3];
    assert!(alpha(32, 32) > 60, "the flash on the changed square: {}", alpha(32, 32));
    assert!(alpha(1, 1) < alpha(32, 32) / 2, "fainter far away: {} vs {}", alpha(1, 1), alpha(32, 32));
}

/// Mips reduced straight into the atlas are the very texels the read-back GPU path makes.
#[test]
fn atlas_mips_match_the_read_back_gpu_filter() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    if !canvas.can_reduce(true) {
        inku_diag::skip_test("no atlas mip pass");
        return;
    }
    let side = inku_doc::BUF as usize;
    // A busy, premultiplied test picture.
    let tile: Vec<u32> = (0..side * side)
        .map(|i| {
            let (x, y) = ((i % side) as u32, (i / side) as u32);
            let a = ((x * 7 + y * 3) % 256) as u8;
            let c = |k: u32| (((x ^ y) * k) % 256) as u8;
            u32::from_ne_bytes([c(5).min(a), c(11).min(a), c(17).min(a), a])
        })
        .collect();
    for factor in [2u32, 4, 16] {
        let expected = inku_mip::lanczos3_downsample_tiles(&[inku_mip::TileSource::Pixels(&tile[..])], factor)
            .expect("read-back path")
            .remove(0);
        // From uploaded pixels, and from a resident full-resolution copy: the same texels.
        let resident = canvas.alloc(0).unwrap();
        canvas.upload(&resident, inku_doc::as_bytes(&tile), None);
        let from_resident = canvas.alloc(factor.trailing_zeros() as u8).unwrap();
        assert!(canvas.reduce_resident(std::slice::from_ref(&from_resident), std::slice::from_ref(&resident), factor, true));
        let slot = canvas.alloc(factor.trailing_zeros() as u8).unwrap();
        assert!(canvas.reduce_into(std::slice::from_ref(&slot), &[inku_mip::TileSource::Pixels(&tile[..])], factor, true));
        let dst = side / factor as usize;
        let edge = dst as f32;
        let frame = Frame {
            layers: vec![(1.0, vec![(slot.clone(), [0.0, 0.0, edge, edge], [0.0, 0.0, edge, edge], None)])],
            space: None,
            float: None,
            finish: None,
        };
        let view = FrameView { size: (edge, edge), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let got = canvas.read_target(index);
        let want: Vec<u8> = expected.iter().flat_map(|p| p.to_ne_bytes()).collect();
        assert_eq!(got.len(), want.len());
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "factor {factor}: {differing} bytes differ");
        let frame = Frame {
            layers: vec![(1.0, vec![(from_resident.clone(), [0.0, 0.0, edge, edge], [0.0, 0.0, edge, edge], None)])],
            space: None,
            float: None,
            finish: None,
        };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let got = canvas.read_target(index);
        let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(differing, 0, "factor {factor}, from the resident copy: {differing} bytes differ");
    }
}

/// The allocator places what is smaller than its 64 MiB blocks in them: a page just over half a
/// block would waste the rest. A full-resolution page is within 128 MiB, so two of the next
/// level's (a quarter each) share a block, and so on down; a source page fits one.
#[test]
fn atlas_pages_fit_the_allocator_blocks() {
    assert!(PAGE_LAYERS as u64 * source_texel_bytes() <= 64 << 20);
    assert!(PAGE_LAYERS as u64 * level0_texel_bytes() <= 128 << 20);
    assert!((PAGE_LAYERS as u64 + 1) * level0_texel_bytes() > 128 << 20, "no layer of the block left unused");
}

/// Pages with no slot in use give their memory back, the others keep their slots and pixels,
/// and the places left are used again.
#[test]
fn empty_pages_are_released_and_made_again() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    canvas.release_empty_pages();
    let before = canvas.memory_bytes();
    let bytes = |v: u8| vec![v; source_texel_bytes() as usize];
    let page = canvas.page_layers as usize;
    let mut slots: Vec<_> = (0..page * 3).map(|_| canvas.alloc_source().unwrap()).collect();
    let kept = slots.pop().unwrap();
    canvas.upload(&kept, &bytes(77), None);
    let full = canvas.memory_bytes();
    assert_eq!(canvas.release_empty_pages(), 0, "every page is in use");
    slots.clear();
    let freed = canvas.release_empty_pages();
    assert_eq!(freed, 2 * page as u64 * source_texel_bytes());
    assert_eq!(canvas.memory_bytes(), full - freed);
    assert!(canvas.read_slot(&kept).unwrap() == bytes(77), "a kept slot lost its pixels");
    let again: Vec<_> = (0..page * 2).map(|_| canvas.alloc_source().unwrap()).collect();
    assert_eq!(canvas.memory_bytes(), full, "the places are used again");
    assert!(again.iter().all(|s| (s.page, s.layer) != (kept.page, kept.layer)));
    canvas.upload(&again[0], &bytes(5), None);
    assert!(canvas.read_slot(&again[0]).unwrap() == bytes(5));
    assert!(canvas.read_slot(&kept).unwrap() == bytes(77));
    drop((again, kept));
    canvas.release_empty_pages();
    assert_eq!(canvas.memory_bytes(), before);
}

/// What the kernel says this process holds before, with and after 2 GB of pages: released ones
/// must really leave the card (run alone: `cargo test -p inku-compositor -- --ignored released_pages`).
#[test]
#[ignore]
fn released_pages_leave_the_card() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let own = || inku_gpu::video_memory().map(|v| (v.used - v.others) >> 20);
    let Some(before) = own() else { return };
    let pages = (2 << 30) / (canvas.page_layers as u64 * source_texel_bytes());
    let slots: Vec<_> = (0..pages * canvas.page_layers as u64).map(|_| canvas.alloc_source().unwrap()).collect();
    canvas.upload(&slots[0], &vec![9; source_texel_bytes() as usize], None);
    canvas.read_slot(&slots[0]);
    let full = own().unwrap();
    drop(slots);
    canvas.release_empty_pages();
    canvas.context.wait(None, None);
    let after = own().unwrap();
    eprintln!("this process's video memory: {before} MiB, {full} MiB with the pages, {after} MiB released");
    assert!(full > before + 1500 && after < before + 400);
}

/// Hard mips on the GPU (the centre sample, uploaded pictures, document windows and resident
/// copies alike) are bit-identical to the CPU reference (`inku_mip::cpu::downsample_tile`).
/// Tolerance: zero; nothing is filtered, every texel is a copy of one source texel.
#[test]
fn hard_atlas_mips_match_the_cpu_centre_sample() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    if !canvas.can_reduce(false) {
        inku_diag::skip_test("no nearest atlas mip pass");
        return;
    }
    // Every texel different (a wrong offset shows), alpha over its whole range, premultiplied.
    let (w, h) = (900, 700);
    let rgba: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = ((i % w) as u32, (i / w) as u32);
            let a = ((x * 13 + y * 7) % 256) as u8;
            let c = |k: u32| (((x * k) ^ (y * (k + 2))) % 256) as u8;
            [c(5).min(a), c(11).min(a), c(17).min(a), a]
        })
        .collect();
    let stack = inku_doc::LayerStack::from_data(inku_doc::StackData {
        w,
        h,
        layers: vec![inku_doc::LayerData {
            name: "test".into(),
            visible: true,
            locked: false,
            opacity: 1.0,
            pixels: inku_doc::data_from_pixels(w, h, 4, &rgba),
        }],
        active: 0,
    });
    let side = inku_doc::BUF as usize;
    let window = stack.tile_render_data(0, 1, 1).expect("a picture").pixels;
    let picture = window.to_vec();
    let resident = canvas.alloc(0).unwrap();
    canvas.upload(&resident, inku_doc::as_bytes(&picture), None);
    for factor in [2u32, 4, 8, 16] {
        let want: Vec<u8> = inku_mip::cpu::downsample_tile(&picture, side, factor as usize, false)
            .iter()
            .flat_map(|p| p.to_ne_bytes())
            .collect();
        let exp = factor.trailing_zeros() as u8;
        let (a, b, c) = (canvas.alloc(exp).unwrap(), canvas.alloc(exp).unwrap(), canvas.alloc(exp).unwrap());
        assert!(canvas.reduce_into(std::slice::from_ref(&a), &[inku_mip::TileSource::Pixels(&picture)], factor, false));
        assert!(canvas.reduce_into(std::slice::from_ref(&b), &[inku_mip::TileSource::Window(&window)], factor, false));
        assert!(canvas.reduce_resident(std::slice::from_ref(&c), std::slice::from_ref(&resident), factor, false));
        for (name, slot) in [("uploaded picture", &a), ("document window", &b), ("resident copy", &c)] {
            let got = canvas.read_slot(slot).expect("read back");
            assert_eq!(got.len(), want.len());
            let differing = got.iter().zip(&want).filter(|(g, w)| g != w).count();
            assert_eq!(differing, 0, "1/{factor} from the {name}: {differing} bytes differ from the CPU");
        }
    }
}

/// A tile picture put together from the document's tiles (`upload_window`: whole, a big
/// region straight in wgpu's upload memory, a small one through the staging batch; and the
/// atlas mip pass fed from the window) gives exactly the texels of the ready-made picture.
#[test]
fn window_uploads_match_the_assembled_picture() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    // Busy pixels with gaps: some neighbours of the tiles below are missing.
    let (w, h) = (900, 700);
    let rgba: Vec<u8> = (0..w * h)
        .flat_map(|i| {
            let (x, y) = ((i % w) as u32, (i / w) as u32);
            let gap = (300..560).contains(&x) && y < 250;
            let a = if gap { 0 } else { ((x * 13 + y * 7) % 251) as u8 };
            [(x * 5 % 256) as u8, (y * 3 % 256) as u8, ((x ^ y) % 256) as u8, a]
        })
        .collect();
    let stack = inku_doc::LayerStack::from_data(inku_doc::StackData {
        w,
        h,
        layers: vec![inku_doc::LayerData {
            name: "test".into(),
            visible: true,
            locked: false,
            opacity: 1.0,
            pixels: inku_doc::data_from_pixels(w, h, 4, &rgba),
        }],
        active: 0,
    });
    for (tx, ty) in [(1, 1), (2, 0), (1, 0)] {
        let window = stack.tile_render_data(0, tx, ty).expect("a picture").pixels;
        let picture = window.to_vec();
        let regions = [None, Some((10, 20, 300, 200)), Some((70, 3, 9, 5))];
        let reference = canvas.alloc(0).unwrap();
        canvas.upload(&reference, inku_doc::as_bytes(&picture), None);
        let want = canvas.read_slot(&reference).expect("read back");
        for region in regions {
            let slot = canvas.alloc(0).unwrap();
            // Start from the picture with one region wrong, then upload just that region.
            let mut stale = picture.clone();
            if let Some((x, y, rw, rh)) = region {
                for yy in y..y + rh {
                    for xx in x..x + rw {
                        stale[(yy * inku_doc::BUF + xx) as usize] = 0xdead_beef;
                    }
                }
                canvas.upload(&slot, inku_doc::as_bytes(&stale), None);
            }
            canvas.upload_window(&slot, &window, region);
            let got = canvas.read_slot(&slot).expect("read back");
            assert!(got == want, "tile {tx},{ty} region {region:?} differs");
        }
        if canvas.can_reduce(true) {
            for factor in [2u32, 8] {
                let exp = factor.trailing_zeros() as u8;
                let (a, b) = (canvas.alloc(exp).unwrap(), canvas.alloc(exp).unwrap());
                assert!(canvas.reduce_into(std::slice::from_ref(&a), &[inku_mip::TileSource::Pixels(&picture)], factor, true));
                assert!(canvas.reduce_into(std::slice::from_ref(&b), &[inku_mip::TileSource::Window(&window)], factor, true));
                assert!(canvas.read_slot(&a) == canvas.read_slot(&b), "tile {tx},{ty} mip 1/{factor} differs");
            }
            let read_back = inku_mip::lanczos3_downsample_tiles(&[inku_mip::TileSource::Window(&window)], 4);
            let expected = inku_mip::lanczos3_downsample_tiles(&[inku_mip::TileSource::Pixels(&picture)], 4);
            assert!(read_back == expected, "tile {tx},{ty}: read-back mips differ");
        }
    }
}

/// The floating picture is full strength inside the canvas and faded outside it; tiles in
/// canvas space go through the frame's affine map (here: a quarter turn).
#[test]
fn floating_picture_and_rolled_tiles() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let side = inku_doc::BUF as usize;
    // A tile whose left half is red and right half blue (opaque).
    let tile: Vec<u8> = (0..side * side)
        .flat_map(|i| if i % side < side / 2 { [255, 0, 0, 255] } else { [0, 0, 255, 255] })
        .collect();
    let slot = canvas.alloc(0).unwrap();
    canvas.upload(&slot, &tile, None);
    let s = side as f32;
    // Canvas space = the tile's own pixels; screen = turned a quarter clockwise, then moved
    // right by the tile's height: canvas (x, y) -> screen (s - y, x).
    let space = Affine { m: [0.0, 1.0, -1.0, 0.0], t: [s, 0.0] };
    let frame = Frame { layers: vec![(1.0, vec![(slot.clone(), [0.0, 0.0, s, s], [0.0, 0.0, s, s], None)])], space: Some(space), float: None, finish: None };
    let view = FrameView { size: (s, s), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
    canvas.render(view, &frame).expect("composite");
    let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
    let px = canvas.read_target(index);
    let at = |x: usize, y: usize| px[(y * side + x) * 4..(y * side + x) * 4 + 4].to_vec();
    // The red left half of the tile is now the top half of the screen.
    assert_eq!(at(side / 2, 10), vec![255, 0, 0, 255]);
    assert_eq!(at(side / 2, side - 10), vec![0, 0, 255, 255]);

    // A white 40 x 20 floating picture centred at screen (32, 24), canvas 32 x 48 wide.
    let white = gdk::MemoryTexture::new(
        40,
        20,
        gdk::MemoryFormat::R8g8b8a8Premultiplied,
        &glib::Bytes::from_owned(vec![255u8; 40 * 20 * 4]),
        160,
    )
    .upcast::<gdk::Texture>();
    assert!(canvas.set_float(7, &white));
    let place = Affine { m: [1.0, 0.0, 0.0, 1.0], t: [32.0, 24.0] };
    let float = FloatDraw {
        id: 7,
        rect: [-20.0, -10.0, 20.0, 10.0],
        to_screen: place,
        to_canvas: place,
        outside_opacity: 0.4,
        canvas: [32.0, 48.0],
        linear: false,
    };
    let frame = Frame { layers: Vec::new(), space: None, float: Some((0, float)), finish: None };
    let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
    canvas.render(view, &frame).expect("composite");
    let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
    let px = canvas.read_target(index);
    let at = |x: usize, y: usize| px[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4].to_vec();
    assert_eq!(at(20, 24), vec![255, 255, 255, 255]); // inside the canvas: full strength
    let faded = at(40, 24);
    assert!((faded[3] as i32 - 102).abs() <= 1, "{faded:?}"); // outside: 0.4
    assert_eq!(at(2, 2), vec![0, 0, 0, 0]); // outside the picture
}

/// Zoomed out, smooth tiles go through the footprint filter (Catmull-Rom stretched over the
/// texels a pixel covers): checked against the same filter on the CPU, at two zooms between
/// levels and at sub-pixel offsets (where one bilinear tap would blur differently each time).
#[test]
fn zoomed_out_tiles_follow_the_footprint_filter() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let side = inku_doc::BUF as usize;
    // Columns of grey: fine lines, edges and a ramp (opaque, so nothing is premultiplied away).
    let column = |x: usize| -> u8 {
        match x % 48 {
            0..=1 => 255,
            2..=15 => 30,
            16..=31 => 200,
            n => (n * 5) as u8,
        }
    };
    let tile: Vec<u8> = (0..side * side).flat_map(|i| { let v = column(i % side); [v, v, v, 255] }).collect();
    let slot = canvas.alloc(0).unwrap();
    canvas.upload(&slot, &tile, None);
    let catmull_rom = |v: f64| {
        let x = v.abs();
        if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 } else { 0.0 }
    };
    let (w, h) = (200usize, 8usize);
    for (scale, offset) in [(0.7f32, 0.0f32), (0.7, 0.3), (0.55, 0.45), (0.95, 0.2)] {
        // The tile's picture lies at screen x = offset - 40, `scale` screen pixels per texel.
        let tex = [offset - 40.0, -40.0, side as f32 * scale, side as f32 * scale];
        let frame = Frame { layers: vec![(1.0, vec![(slot.clone(), [0.0, 0.0, w as f32, h as f32], tex, None)])], space: None, float: None, finish: None };
        let view = FrameView { size: (w as f32, h as f32), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: true };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        let px = canvas.read_target(index);
        let k = (1.0 / scale as f64).clamp(1.0, 2.0);
        for x in 0..w {
            let t = (x as f64 + 0.5 - tex[0] as f64) / scale as f64; // texel coordinate
            let (mut sum, mut total) = (0.0, 0.0);
            for j in (t - 2.0 * k - 1.0).floor() as i64..=(t + 2.0 * k + 1.0).ceil() as i64 {
                let weight = catmull_rom((j as f64 + 0.5 - t) / k);
                sum += weight * column(j.clamp(0, side as i64 - 1) as usize) as f64;
                total += weight;
            }
            let want = (sum / total).clamp(0.0, 255.0);
            let got = px[(4 * w + x) * 4] as f64;
            assert!((got - want).abs() <= 3.0, "scale {scale} offset {offset} x {x}: {got} != {want:.1}");
        }
    }
}

/// Faded all the way in, the coarser level is the whole picture: the switch to it (the next
/// frame draws that level alone) changes nothing on screen.
#[test]
fn a_level_switch_after_the_fade_changes_nothing() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let side = inku_doc::BUF as usize;
    let tile: Vec<u32> = (0..side * side)
        .map(|i| {
            let (x, y) = (i % side, i / side);
            let v = (((x * 7) ^ (y * 13)) % 251) as u8;
            u32::from_ne_bytes([v, v / 2, 255 - v, 255])
        })
        .collect();
    let mut level = |factor: u32| {
        let slot = canvas.alloc(factor.trailing_zeros() as u8).unwrap();
        assert!(canvas.reduce_into(std::slice::from_ref(&slot), &[inku_mip::TileSource::Pixels(&tile[..])], factor, true));
        slot
    };
    let (fine, coarse) = (level(2), level(4));
    // Just past the switch: 1.01 texels of the coarse level per pixel, 2.02 of the fine one.
    let edge = side as f32 / 4.0 / 1.01;
    let (w, h) = (120usize, 120usize);
    let rect = [0.0, 0.0, w as f32, h as f32];
    let tex = [-10.3, -20.6, edge, edge];
    let view = FrameView { size: (w as f32, h as f32), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: true };
    let mut draw = |tiles| {
        let frame = Frame { layers: vec![(1.0, tiles)], space: None, float: None, finish: None };
        canvas.render(view, &frame).expect("composite");
        let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
        canvas.read_target(index)
    };
    let faded = draw(vec![(fine.clone(), rect, tex, Some((coarse.clone(), 1.0)))]);
    let switched = draw(vec![(coarse.clone(), rect, tex, None)]);
    let worst = faded.iter().zip(&switched).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
    assert!(worst <= 1, "the switch changed a channel by {worst}");
    // Half way: between the two (and not the fine level alone).
    let half = draw(vec![(fine.clone(), rect, tex, Some((coarse.clone(), 0.5)))]);
    let alone = draw(vec![(fine.clone(), rect, tex, None)]);
    let between = half.iter().zip(alone.iter().zip(&switched)).all(|(m, (a, b))| *m as i32 >= (*a).min(*b) as i32 - 1 && *m as i32 <= (*a).max(*b) as i32 + 1);
    assert!(between && half != alone);
}

/// A slot with a staged (not yet sent) upload is not handed to another tile when its own
/// tile lets go of it: the late copy must never land on someone else's picture.
#[test]
fn a_pending_upload_keeps_its_slot_from_being_reused() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let side = inku_doc::BUF as usize;
    let red: Vec<u8> = (0..side * side).flat_map(|_| [255u8, 0, 0, 255]).collect();
    let blue: Vec<u8> = (0..side * side).flat_map(|_| [0u8, 0, 255, 255]).collect();
    let a = canvas.alloc(0).unwrap();
    // A small patch (staged), then tile A is evicted before anything is flushed.
    canvas.upload(&a, &red, Some((10, 10, 8, 8)));
    let a_place = (a.page, a.layer);
    drop(a);
    let b = canvas.alloc(0).unwrap();
    assert_ne!((b.page, b.layer), a_place, "a slot with a staged copy was reused");
    canvas.upload(&b, &blue, None);
    let s = side as f32;
    let frame = Frame { layers: vec![(1.0, vec![(b.clone(), [0.0, 0.0, s, s], [0.0, 0.0, s, s], None)])], space: None, float: None, finish: None };
    let view = FrameView { size: (s, s), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
    canvas.render(view, &frame).expect("composite");
    let index = canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
    let px = canvas.read_target(index);
    let at = |x: usize, y: usize| px[(y * side + x) * 4..(y * side + x) * 4 + 4].to_vec();
    assert_eq!(at(12, 12), vec![0, 0, 255, 255]);
}

/// The composite matches premultiplied "over" with layer opacity, pixel for pixel.
/// The finish: layers over the canvas's fill, cut to its shape (round corners gone, one
/// antialiased edge), and a change of the checker alone does not composite the layers again.
#[test]
fn finish_cuts_the_shape_and_fills_under_the_layers() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let side = inku_doc::BUF as usize;
    let red = canvas.alloc(0).unwrap();
    canvas.upload(&red, &(0..side * side).flat_map(|_| [200u8, 0, 0, 255]).collect::<Vec<u8>>(), None);
    let quad = [0.0, 0.0, side as f32, side as f32];
    let fill = [0.2, 0.2, 0.2];
    let finish = |light: f32| Finish {
        to_shape: Affine::IDENTITY,
        px: 1.0,
        shape: CanvasShape::RoundedRect { rect: [0.0, 0.0, 64.0, 48.0], radius: 12.0 },
        snapped: true,
        fill,
        checker: (8.0, light, 0.0),
    };
    // Red on the left half; nothing on the right.
    let frame = |light: f32| Frame {
        layers: vec![(1.0, vec![(red.clone(), [0.0, 0.0, 32.0, 48.0], quad, None)])],
        space: None,
        float: None,
        finish: Some(finish(light)),
    };
    let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
    canvas.render(view, &frame(0.0)).expect("finished frame");
    let newest = |canvas: &GpuCanvas| canvas.targets.iter().enumerate().max_by_key(|(_, t)| t.age).unwrap().0;
    let px = canvas.read_target(newest(&canvas));
    let at = |px: &[u8], x: usize, y: usize| <[u8; 4]>::try_from(&px[(y * 64 + x) * 4..][..4]).unwrap();
    assert_eq!(at(&px, 0, 0), [0, 0, 0, 0], "a round corner is cut away");
    assert_eq!(at(&px, 63, 47), [0, 0, 0, 0], "every corner");
    assert_eq!(at(&px, 10, 24), [200, 0, 0, 255], "the layers inside");
    assert_eq!(at(&px, 50, 24), [51, 51, 51, 255], "the fill where no layer is");
    assert_eq!(at(&px, 0, 24)[3], 255, "straight snapped edges are whole pixels");
    let edge = at(&px, 3, 3)[3]; // (centre 3.5: right on the corner's arc, 12 px about (12, 12))
    assert!(edge > 0 && edge < 255, "the arc is antialiased: {edge}");
    // Only the checker changes: same layers, a new image, the composite kept.
    let layers_before = canvas.read_last_frame().unwrap().0;
    let before = canvas.last.as_ref().unwrap().texture.clone();
    let after = canvas.render(view, &frame(0.5)).expect("finished again");
    assert_ne!(before, after, "a new finish, a new image");
    assert_eq!(canvas.read_last_frame().unwrap().0, layers_before);
    let px = canvas.read_target(newest(&canvas));
    assert!(at(&px, 52, 20)[0] > 51, "a light checker cell shows: {:?}", at(&px, 52, 20)); // (cell (6, 2))
    // And the very same frame again is the very same image.
    let again = canvas.render(view, &frame(0.5)).expect("same");
    assert_eq!(after, again);
}

/// A half-float image's texels, as f32.
fn read_image_f16(context: &GpuContext, texture: &wgpu::Texture, width: u32, height: u32) -> Vec<f32> {
    let device = &context.device;
    let row = (width * 8).next_multiple_of(256);
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: row as u64 * height as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None } },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    context.queue.submit(Some(encoder.finish()));
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = buffer.slice(..).get_mapped_range().expect("mapped");
    let half = |b: &[u8; 2]| {
        let h = u16::from_le_bytes(*b) as u32;
        let (exp, man) = ((h >> 10) & 0x1f, h & 0x3ff);
        // (Normal numbers are all these hold.)
        if exp == 0 { 0.0 } else { f32::from_bits(((h >> 15) << 31) | ((exp + 112) << 23) | (man << 13)) }
    };
    (0..height as usize).flat_map(|y| data[y * row as usize..][..width as usize * 8].as_chunks::<2>().0.iter().map(half).collect::<Vec<_>>()).collect()
}

/// A half-float shared image (the living background's) goes to GTK and comes back intact:
/// with more than 8 bits of precision, in this very frame.
#[test]
fn half_float_images_reach_gtk() {
    let Some((canvas, _gtk)) = test_canvas() else { return };
    if !SharedFormat::RGBA16F.importable(&canvas.display) {
        inku_diag::skip_test("GTK cannot import half-float dmabufs here");
        return;
    }
    let device = &canvas.context.device;
    let mut targets = Vec::new();
    let index = acquire_target(&mut targets, device, 8, 4, SharedFormat::RGBA16F, 4).expect("a half-float image");
    // A value between two 8-bit steps: only a deeper format keeps it.
    let v = 100.25 / 255.0;
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &targets[index].view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color { r: v, g: 0.5, b: 0.0, a: 1.0 }), store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let submission = canvas.context.queue.submit(Some(encoder.finish()));
    device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: None }).unwrap();
    // (Not downloaded through GDK: a dmabuf download is finished on GTK's main thread, which
    // no test runs, and waits for it forever.)
    let texture = targets[index].hand_to_gtk(&canvas.display, 1).expect("GTK takes the image");
    assert_eq!((texture.width(), texture.height()), (8, 4));
    let px = read_image_f16(&canvas.context, &targets[index].texture, 8, 4);
    assert!((px[0] - v as f32).abs() < 1e-3, "red {} (wanted {v}): finer than 8 bits", px[0]);
    assert!((px[1] - 0.5).abs() < 1e-3 && px[3] > 0.999, "{:?}", &px[..4]);
}

#[test]
fn composite_matches_the_cpu_over_operator() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let side = inku_doc::BUF as usize;
    let solid = |rgba: [u8; 4]| -> Vec<u8> { (0..side * side).flat_map(|_| rgba).collect() };
    let bottom = canvas.alloc(0).unwrap();
    let top = canvas.alloc(0).unwrap();
    canvas.upload(&bottom, &solid([200, 40, 20, 255]), None);
    canvas.upload(&top, &solid([0, 60, 100, 128]), None); // premultiplied: half-transparent
    let quad = [0.0, 0.0, side as f32, side as f32];
    let clip = [10.0, 10.0, 50.0, 40.0];
    let frame = Frame {
        layers: vec![(1.0, vec![(bottom.clone(), clip, quad, None)]), (0.5, vec![(top.clone(), clip, quad, None)])],
        space: None,
        float: None,
        finish: None,
    };
    let view = FrameView { size: (64.0, 48.0), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
    let texture = canvas.render(view, &frame).expect("composite");
    assert_eq!((texture.width(), texture.height()), (64, 48));
    let index = canvas.targets.iter().position(|t| t.busy.load(Ordering::Acquire)).unwrap();
    let pixels = canvas.read_target(index);
    let at = |x: usize, y: usize| &pixels[(y * 64 + x) * 4..(y * 64 + x) * 4 + 4];
    // Outside the clip: transparent. Inside: top (x0.5 opacity) over bottom.
    assert_eq!(at(2, 2), &[0, 0, 0, 0]);
    let expect = |b: f32, t: f32| (t * 0.5 + b * (1.0 - 128.0 / 255.0 * 0.5)).round();
    let got = at(30, 20);
    for (c, (&b, &t)) in [200u8, 40, 20].iter().zip(&[0u8, 60, 100]).enumerate() {
        assert!((got[c] as f32 - expect(b as f32, t as f32)).abs() <= 1.0, "channel {c}: {got:?}");
    }
    assert_eq!(got[3], 255);
    // Nothing changed: the same texture comes back without drawing again.
    let again = canvas.render(view, &frame).unwrap();
    assert_eq!(again, texture);
}

/// The frame's image carries a write fence (what GTK waits for before reading it) that
/// fires only once the frame's GPU work is done, and the pixels are complete by then.
#[test]
fn frames_are_fenced_on_the_shared_image() {
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    if !canvas.fence.on() {
        assert!(!canvas.context.sync_fd || std::env::var("INKU_GPU_FENCE").is_ok_and(|v| v == "0"), "the device can fence but the canvas does not");
        inku_diag::skip_test("no sync_file semaphores here: frames are waited for on the CPU");
        return;
    }
    let side = inku_doc::BUF as usize;
    let tile = canvas.alloc(0).unwrap();
    canvas.upload(&tile, &(0..side * side).flat_map(|_| [10u8, 200, 30, 255]).collect::<Vec<u8>>(), None);
    let quad = [0.0, 0.0, 2048.0, 2048.0];
    let clip = [0.0, 0.0, 2048.0, 2048.0];
    for round in 0..3 {
        // Many layers over a big image: GPU work that takes a while.
        let layers = (0..24).map(|_| (0.9, vec![(tile.clone(), clip, quad, None)])).collect();
        let frame = Frame { layers, space: None, float: None, finish: None };
        let size = 2048.0 + round as f32;
        let view = FrameView { size: (size, size), scale: 1.0, turn: (1.0, 0.0), flip: (1.0, 1.0), linear: false };
        let texture = canvas.render(view, &frame).expect("composite");
        // This frame's own submission: other tests share the queue, so "all work submitted so far"
        // (`on_submitted_work_done`) may include theirs, which the frame's fence rightly ignores.
        let submission = canvas.fence.previous.clone().expect("a fenced frame keeps its submission");
        let index = canvas.targets.iter().position(|t| t.busy.load(Ordering::Acquire) && t.width == texture.width() as u32).unwrap();
        // What a reader gets from the dmabuf: its write fences.
        #[repr(C)]
        struct ExportSyncFile {
            flags: u32,
            fd: i32,
        }
        let mut request = ExportSyncFile { flags: 1 /* DMA_BUF_SYNC_READ */, fd: -1 };
        let result = unsafe { libc::ioctl(canvas.targets[index].fd.as_raw_fd(), 0xC008_6202 as libc::c_ulong as _, &mut request) };
        assert!(result == 0 && request.fd >= 0, "no fence to export from the frame's dmabuf");
        let sync = unsafe { OwnedFd::from_raw_fd(request.fd) };
        let mut poll = libc::pollfd { fd: sync.as_raw_fd(), events: libc::POLLIN, revents: 0 };
        assert!(unsafe { libc::poll(&mut poll, 1, 2000) } > 0, "the frame's fence never fired");
        // Fired: the frame's submission is complete (wgpu sees it done without waiting).
        let done = canvas.context.device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(std::time::Duration::ZERO) });
        assert!(done.is_ok(), "the fence fired before the frame's GPU work was done");
        let pixels = canvas.read_target(index);
        let at = |x: usize, y: usize| &pixels[(y * size as usize + x) * 4..(y * size as usize + x) * 4 + 4];
        assert_eq!(at(1000, 1000), &[10, 200, 30, 255]);
    }
}

/// Measurement, not a check (`cargo test error_scope_cost -- --ignored --nocapture`): what
/// the per-frame validation scope costs the UI thread, alone and around a frame-sized encode.
#[test]
#[ignore]
fn error_scope_cost() {
    let Some((canvas, _gtk)) = test_canvas() else { return };
    let device = &canvas.context.device;
    let n = 200_000;
    for round in 0..3 {
        let t = std::time::Instant::now();
        for _ in 0..n {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            assert!(pollster::block_on(scope.pop()).is_none());
        }
        let scope_ns = t.elapsed().as_nanos() as f64 / n as f64;
        // A frame-like encode (an encoder and an empty render-free pass), with and without the scope.
        let m = 20_000;
        let encode = |scoped: bool| {
            let t = std::time::Instant::now();
            for _ in 0..m {
                let scope = scoped.then(|| device.push_error_scope(wgpu::ErrorFilter::Validation));
                let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                drop(encoder.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None }));
                drop(encoder.finish());
                if let Some(scope) = scope {
                    assert!(pollster::block_on(scope.pop()).is_none());
                }
            }
            t.elapsed().as_nanos() as f64 / m as f64
        };
        let (bare, scoped) = (encode(false), encode(true));
        eprintln!("round {round}: push+pop {scope_ns:.0} ns; encode {bare:.0} ns bare, {scoped:.0} ns scoped (+{:.0} ns)", scoped - bare);
    }
}

/// The layer merge is the CPU's flattening, byte for byte, read from the layers' sources: tiles
/// in slots, one-colour tiles and blank ones, translucent layers at several opacities, the
/// canvas's edge repeated outward (a canvas that ends inside its last tiles), over whole
/// pictures and over part of one (the rest left as it was).
#[test]
fn layer_merge_matches_the_cpu_flattening() {
    use inku_core::raster::IRect;
    use inku_doc::{BUF, GUTTER, TILE};
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    assert!(canvas.can_merge(), "the layer merge's pipelines failed (see the log)");
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut pixel = |opaque: bool| {
        let r = next();
        let a = if opaque { 255 } else { (r & 255) as u32 };
        let c = |k: u32| ((r >> (8 + 8 * k)) & 255) as u32 * a / 255;
        c(0) | c(1) << 8 | c(2) << 16 | a << 24
    };
    // A 3 x 2 grid, the canvas ending inside its last column and row.
    let (gw, gh) = (3i32, 2i32);
    let size = (2 * TILE + 90, TILE + 30);
    let n = (TILE * TILE) as usize;
    // Per layer (bottom to top): its opacity, and per tile what it holds.
    enum Held {
        Blank,
        Colour(u32),
        Pixels(Vec<u32>),
    }
    let kinds = [(1.0, true), (0.6, false), (1.0, false), (0.37, false)];
    let layers: Vec<(f64, Vec<Held>)> = kinds
        .iter()
        .enumerate()
        .map(|(l, &(opacity, opaque))| {
            let tiles = (0..gw * gh)
                .map(|t| match (l + t as usize) % 4 {
                    0 if l > 0 => Held::Blank,
                    1 => Held::Colour(pixel(opaque)),
                    _ => Held::Pixels((0..n).map(|_| pixel(opaque)).collect()),
                })
                .collect();
            (opacity, tiles)
        })
        .collect();
    let slots: Vec<Vec<Option<Rc<GpuSlot>>>> = layers
        .iter()
        .map(|(_, tiles)| {
            tiles
                .iter()
                .map(|held| match held {
                    Held::Pixels(p) => {
                        let slot = canvas.alloc_source().unwrap();
                        canvas.upload(&slot, inku_doc::as_bytes(p), None);
                        Some(slot)
                    }
                    _ => None,
                })
                .collect()
        })
        .collect();
    // The pixel of a layer the picture of tile (tx, ty) shows at canvas (x, y): an edge tile's
    // picture repeats the canvas's edge outward (`doc::picture_clamp`), the others show what
    // is there.
    let at = |held: &[Held], (tx, ty): (i32, i32), x: i32, y: i32| {
        let x = if tx == 0 { x.max(0) } else { x };
        let y = if ty == 0 { y.max(0) } else { y };
        let x = if tx == gw - 1 { x.min(size.0 - 1) } else { x };
        let y = if ty == gh - 1 { y.min(size.1 - 1) } else { y };
        match &held[((y / TILE) * gw + x / TILE) as usize] {
            Held::Blank => 0,
            Held::Colour(c) => *c,
            Held::Pixels(p) => p[((y % TILE) * TILE + x % TILE) as usize],
        }
    };
    let whole = IRect { x0: 0, y0: 0, x1: BUF, y1: BUF };
    let part = IRect { x0: 40, y0: 100, x1: 230, y1: 300 };
    let mut cases: Vec<((i32, i32), IRect)> = (0..gh).flat_map(|ty| (0..gw).map(move |tx| ((tx, ty), whole))).collect();
    cases.push(((1, 1), part));
    let junk: Vec<u32> = vec![0x8040_2010; (BUF * BUF) as usize];
    let targets: Vec<Rc<GpuSlot>> = cases
        .iter()
        .map(|_| {
            let slot = canvas.alloc(0).unwrap();
            canvas.upload(&slot, inku_doc::as_bytes(&junk), None);
            slot
        })
        .collect();
    let jobs: Vec<MergeJob<'_>> = cases
        .iter()
        .zip(&targets)
        .map(|(&((tx, ty), region), target)| MergeJob {
            target,
            tile: (tx, ty),
            region,
            layers: layers
                .iter()
                .zip(&slots)
                .map(|((opacity, held), slots)| MergeLayer {
                    opacity: *opacity,
                    sources: std::array::from_fn(|k| {
                        let (nx, ny) = (tx + k as i32 % 3 - 1, ty + k as i32 / 3 - 1);
                        if nx < 0 || ny < 0 || nx >= gw || ny >= gh {
                            return MergeSource::Blank;
                        }
                        let i = (ny * gw + nx) as usize;
                        match (&held[i], &slots[i]) {
                            (Held::Colour(c), _) => MergeSource::Colour(*c),
                            (_, Some(slot)) => MergeSource::Slot(slot),
                            _ => MergeSource::Blank,
                        }
                    }),
                })
                .collect(),
        })
        .collect();
    assert!(canvas.merge_layers(&jobs, size));
    for (&((tx, ty), region), target) in cases.iter().zip(&targets) {
        let got = canvas.read_slot(target).unwrap();
        let mut bad = 0;
        let mut first = None;
        for y in 0..BUF {
            for x in 0..BUF {
                let i = (y * BUF + x) as usize;
                let inside = x >= region.x0 && x < region.x1 && y >= region.y0 && y < region.y1;
                let expect = if inside {
                    let mut sum = [0u32; 4];
                    for (opacity, held) in &layers {
                        inku_doc::layer_over(&mut sum, at(held, (tx, ty), tx * TILE - GUTTER + x, ty * TILE - GUTTER + y), *opacity);
                    }
                    u32::from_ne_bytes(sum.map(|c| c as u8))
                } else {
                    junk[i]
                };
                let have = u32::from_ne_bytes(got[i * 4..i * 4 + 4].try_into().unwrap());
                if have != expect {
                    bad += 1;
                    first.get_or_insert((x, y, have.to_ne_bytes(), expect.to_ne_bytes()));
                }
            }
        }
        assert_eq!(bad, 0, "position {tx},{ty} {region:?}: {bad} texels differ, first {first:?}");
    }
}

/// Measurement, not a check (`cargo test layer_merge_cost -- --ignored --nocapture`): what
/// merging whole tiles costs, by layer count, with and without a smooth reduction after it
/// (GPU time, the submit waited for), and a stroke-sized region.
#[test]
#[ignore]
fn layer_merge_cost() {
    use inku_core::raster::IRect;
    use inku_doc::BUF;
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    assert!(canvas.can_merge());
    let picture: Vec<u32> = (0..(inku_doc::TILE * inku_doc::TILE) as u32).map(|i| (i.wrapping_mul(2654435761) & 0x7F7F_7F7F) | 0x8000_0000).collect();
    let tiles = 64;
    let sources: Vec<Rc<GpuSlot>> = (0..32)
        .map(|_| {
            let slot = canvas.alloc_source().unwrap();
            canvas.upload(&slot, inku_doc::as_bytes(&picture), None);
            slot
        })
        .collect();
    let targets: Vec<Rc<GpuSlot>> = (0..tiles).map(|_| canvas.alloc(0).unwrap()).collect();
    let reduced: Vec<Rc<GpuSlot>> = (0..tiles).map(|_| canvas.alloc(2).unwrap()).collect();
    let wait = |canvas: &GpuCanvas| {
        canvas.context.device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    };
    let whole = IRect { x0: 0, y0: 0, x1: BUF, y1: BUF };
    let stroke = IRect { x0: 100, y0: 100, x1: 220, y1: 220 };
    for (label, region, count) in [("whole tiles", whole, tiles), ("120 px region", stroke, 8)] {
        for layers in [1usize, 4, 16, 32] {
            let jobs: Vec<MergeJob<'_>> = targets[..count]
                .iter()
                .map(|target| MergeJob {
                    target,
                    tile: (1, 1),
                    region,
                    layers: (0..layers)
                        .map(|l| MergeLayer { opacity: if l % 3 == 1 { 0.5 } else { 1.0 }, sources: [MergeSource::Slot(&sources[l]); 9] })
                        .collect(),
                })
                .collect();
            canvas.merge_layers(&jobs, (4096, 4096));
            wait(&canvas);
            let runs = 10;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                canvas.merge_layers(&jobs, (4096, 4096));
            }
            wait(&canvas);
            let merge_ms = t.elapsed().as_secs_f64() * 1e3 / runs as f64;
            let t = std::time::Instant::now();
            for _ in 0..runs {
                canvas.merge_layers(&jobs, (4096, 4096));
                canvas.reduce_resident(&reduced[..count], &targets[..count], 4, true);
            }
            wait(&canvas);
            let both_ms = t.elapsed().as_secs_f64() * 1e3 / runs as f64;
            eprintln!("{count} x {label}, {layers:>2} layers: merge {merge_ms:.3} ms, merge + 1/4 Lanczos {both_ms:.3} ms");
        }
    }
}

/// Brush scatter: each page gets every pixel of its tiles once, and nothing else, with the
/// piece's offsets into its chunk's buffer.
#[test]
fn scatter_pieces_cover_each_page_exactly_once() {
    use crate::reduce::{NO_SLOT, scatter_pieces};
    use inku_doc::TILE;
    let grid = (6u32, 5u32);
    let mut table: Vec<u32> = (0..30u32).map(|i| (((i % 6 + i / 6) % 3) << 16) | i).collect();
    table[8] = NO_SLOT;
    let rect = inku_core::raster::IRect { x0: 100, y0: 50, x1: 1100, y1: 900 };
    let chunk = inku_brush::gpu_ink::OutputChunk { rect, painted_word: 7, span_word: 1000, span_x0: 100 };
    let pieces = scatter_pieces(&[chunk], &table, grid);
    let (w, h) = ((rect.x1 - rect.x0) as usize, (rect.y1 - rect.y0) as usize);
    for page in 0..3u32 {
        let mut covered = vec![0u8; w * h];
        for p in pieces.iter().filter(|(pg, _)| *pg == page).flat_map(|(_, list)| list) {
            assert_eq!(p.stride, w as u32);
            assert_eq!(p.painted, 7 + (p.y0 - rect.y0) as u32 * w as u32 + (p.x0 - rect.x0) as u32);
            assert_eq!(p.spans, 1000 + (p.y0 - rect.y0) as u32 * 2);
            assert_eq!(p.span_shift, p.x0 - 100);
            for y in p.y0..p.y0 + p.h {
                for x in p.x0..p.x0 + p.w {
                    covered[(y - rect.y0) as usize * w + (x - rect.x0) as usize] += 1;
                }
            }
        }
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                let code = table[((y / TILE) * 6 + x / TILE) as usize];
                let mine = code != NO_SLOT && code >> 16 == page;
                assert_eq!(covered[(y - rect.y0) as usize * w + (x - rect.x0) as usize], u8::from(mine), "page {page} at {x},{y}");
            }
        }
    }
}

/// Overlapping chunks (dabs of one submit) are written in paint order: never in one dispatch,
/// the later one after. Chunks apart share one.
#[test]
fn scatter_pieces_that_overlap_take_turns() {
    let at = |x: i32| inku_brush::gpu_ink::OutputChunk {
        rect: inku_core::raster::IRect { x0: x, y0: 10, x1: x + 40, y1: 50 },
        painted_word: x as u32,
        span_word: 0,
        span_x0: x,
    };
    let turns = crate::reduce::scatter_pieces(&[at(0), at(20), at(100), at(30)], &[0], (1, 1));
    let painted: Vec<Vec<i32>> = turns.iter().map(|(_, list)| list.iter().map(|p| p.x0).collect()).collect();
    assert_eq!(painted, [vec![0, 100], vec![20], vec![30]]);
}

/// A layer gathered into a flat picture is its tiles' pixels inside the picture, and put back
/// into slots gives the tiles again (blank past the picture's edge).
#[test]
fn a_layer_goes_flat_and_back() {
    use inku_doc::TILE;
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let (gw, gh) = (3u32, 2u32);
    let (w, h) = (2 * TILE as u32 + 90, TILE as u32 + 30);
    let n = (TILE * TILE) as usize;
    let pixel = |t: u32, i: usize| {
        let a = ((i * 7 + t as usize * 31) % 256) as u32;
        let c = |k: u32| ((i as u32).wrapping_mul(2_654_435_761) >> (8 * k) & 255) * a / 255;
        c(0) | c(1) << 8 | c(2) << 16 | a << 24
    };
    // Tile 1 blank, tile 4 one colour, the rest pixels.
    let tiles: Vec<Option<Vec<u32>>> = (0..gw * gh).map(|t| (t != 1 && t != 4).then(|| (0..n).map(|i| pixel(t, i)).collect())).collect();
    let colour = 0x8040_2010u32;
    let slots: Vec<Option<Rc<GpuSlot>>> = tiles
        .iter()
        .map(|t| {
            t.as_ref().map(|p| {
                let slot = canvas.alloc_source().unwrap();
                canvas.upload(&slot, inku_doc::as_bytes(p), None);
                slot
            })
        })
        .collect();
    let sources: Vec<MergeSource<'_>> = (0..(gw * gh) as usize)
        .map(|t| match (&slots[t], t) {
            (Some(slot), _) => MergeSource::Slot(slot),
            (None, 4) => MergeSource::Colour(colour),
            _ => MergeSource::Blank,
        })
        .collect();
    let flat = canvas.gather_flat(&sources, (gw, gh), (w, h)).expect("gather");
    let expect = |x: u32, y: u32| -> u32 {
        let (t, lx, ly) = ((y / TILE as u32) * gw + x / TILE as u32, x % TILE as u32, y % TILE as u32);
        match (&tiles[t as usize], t) {
            (Some(p), _) => p[(ly * TILE as u32 + lx) as usize],
            (None, 4) => colour,
            _ => 0,
        }
    };
    let context = inku_gpu::shared_context().unwrap();
    let bytes = u64::from(w * h * 4);
    let readback = context.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: bytes, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&flat, 0, &readback, 0, bytes);
    context.submit("test", [encoder.finish()]);
    readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    assert!(context.wait(None, None));
    let got: Vec<u32> = bytemuck::cast_slice(&readback.slice(..).get_mapped_range().unwrap()).to_vec();
    for y in 0..h {
        for x in 0..w {
            assert_eq!(got[(y * w + x) as usize], expect(x, y), "gathered pixel ({x}, {y})");
        }
    }
    let back: Vec<Rc<GpuSlot>> = (0..gw * gh).map(|_| canvas.alloc_source().unwrap()).collect();
    let refs: Vec<&GpuSlot> = back.iter().map(|s| &**s).collect();
    assert!(canvas.put_flat(&flat, &refs, (gw, gh), (w, h)));
    let read = canvas.read_slots(&refs).expect("read back");
    for (t, tile) in read.iter().enumerate() {
        let px: &[u32] = bytemuck::cast_slice(tile);
        for ly in 0..TILE as u32 {
            for lx in 0..TILE as u32 {
                let (x, y) = ((t as u32 % gw) * TILE as u32 + lx, (t as u32 / gw) * TILE as u32 + ly);
                let want = if x < w && y < h { expect(x, y) } else { 0 };
                assert_eq!(px[(ly * TILE as u32 + lx) as usize], want, "put pixel ({x}, {y})");
            }
        }
    }
}

/// `map_sources` does to slots exactly what the document's `PixelMap` does to its tiles, over
/// several pages and more tiles than its scratch buffer takes at once.
#[test]
fn sources_are_mapped_in_place_like_the_document() {
    use inku_doc::{PixelMap, TILE};
    let Some((mut canvas, _gtk)) = test_canvas() else { return };
    let n = (TILE * TILE) as usize;
    // (Any bits: colours over their alpha too.)
    let tile = |t: usize| -> Vec<u32> { (0..n).map(|i| ((i + t * n) as u32).wrapping_mul(2_654_435_761).rotate_left(t as u32 % 32)).collect() };
    let mut want: Vec<Vec<u32>> = (0..258).map(tile).collect();
    let slots: Vec<Rc<GpuSlot>> = want
        .iter()
        .map(|px| {
            let slot = canvas.alloc_source().unwrap();
            canvas.upload(&slot, inku_doc::as_bytes(px), None);
            slot
        })
        .collect();
    // (The last one is left alone.)
    let refs: Vec<&GpuSlot> = slots.iter().map(|s| &**s).collect();
    for map in [PixelMap::Invert, PixelMap::Colour((200, 3, 91)), PixelMap::Invert] {
        assert!(canvas.map_sources(&refs[..257], map));
        for px in &mut want[..257] {
            px.iter_mut().for_each(|v| *v = map.apply(*v));
        }
        for t in [0, 1, 100, 255, 256, 257] {
            let got = canvas.read_slot(refs[t]).expect("read back");
            assert!(bytemuck::cast_slice::<u8, u32>(&got) == want[t].as_slice(), "{map:?}: tile {t} differs from the document's");
        }
    }
}
