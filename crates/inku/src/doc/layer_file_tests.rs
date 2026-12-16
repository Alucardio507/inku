//! Layer stacks built for the file tests (`crate::io`), and their own tests.

use super::*;

const INK: u32 = 0x0101_0101;

#[test]
fn merging_down_composites_the_upper_layer_and_removes_it() {
    let (red, blue) = (inku_core::pixel::pixel(255, 0, 0, 255), inku_core::pixel::pixel(0, 0, 255, 255));
    let mut stack = LayerStack::new(100, 80);
    stack.layers[0].doc.fill_rect(IRect { x0: 0, y0: 0, x1: 20, y1: 20 }, red);
    stack.add_layer(); // above the first one, selected
    stack.layers[1].doc.fill_rect(IRect { x0: 10, y0: 10, x1: 30, y1: 30 }, blue);
    assert_eq!(stack.merge_down(0), Err("There is no layer below to merge into"));
    assert_eq!(stack.merge_down(1), Ok(()));
    assert_eq!(stack.layers().len(), 1);
    assert_eq!(stack.active, 0);
    assert_eq!(stack.pixel_at(5, 5), red);
    assert_eq!(stack.pixel_at(15, 15), blue, "the upper layer is over the lower one");
    assert_eq!(stack.pixel_at(25, 25), blue);
    assert_eq!(stack.pixel_at(50, 50), 0);
}

#[test]
fn merging_down_refuses_hidden_or_locked_layers() {
    let mut stack = LayerStack::new(50, 50);
    stack.add_layer();
    stack.layers[1].visible = false;
    assert!(stack.merge_down(1).is_err());
    stack.layers[1].visible = true;
    stack.layers[0].locked = true;
    assert!(stack.merge_down(1).is_err());
    assert_eq!(stack.layers().len(), 2, "nothing was merged");
}

#[test]
fn merging_all_down_joins_every_layer_below_in_one_step() {
    let (red, blue) = (inku_core::pixel::pixel(255, 0, 0, 255), inku_core::pixel::pixel(0, 0, 255, 255));
    let mut stack = LayerStack::new(100, 80);
    stack.layers[0].doc.fill_rect(IRect { x0: 0, y0: 0, x1: 20, y1: 20 }, red);
    stack.add_layer();
    stack.layers[1].doc.fill_rect(IRect { x0: 10, y0: 10, x1: 30, y1: 30 }, blue);
    stack.add_layer();
    stack.add_layer(); // the top one stays out of the merge
    let ids = stack.layer_ids();
    assert_eq!(stack.merge_all_down(2), Ok(()));
    assert_eq!(stack.layers().len(), 2);
    assert_eq!(stack.active, 0);
    assert_eq!(stack.layer_ids()[1], ids[3], "the layer above is untouched");
    assert_eq!(stack.pixel_at(5, 5), red);
    assert_eq!(stack.pixel_at(15, 15), blue);
    assert!(stack.undo(), "one undo step");
    assert_eq!(stack.layer_ids(), ids);
    assert!(stack.redo() && stack.layers().len() == 2);
}

/// Straight-alpha pixels of every kind: transparent, opaque and in between (also `io`'s tests).
pub(crate) fn noise(w: usize, h: usize, mut seed: u32) -> Vec<u8> {
    let mut rgba = Vec::with_capacity(w * h * 4);
    for _ in 0..w * h {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let v = seed.to_be_bytes();
        let a = match v[3] % 4 {
            0 => 0,
            1 => 255,
            _ => v[3],
        };
        rgba.extend([v[0], v[1], v[2], a]);
    }
    rgba
}

#[test]
fn layer_opacity_accessor_sanitizes_invalid_values() {
    let mut stack = LayerStack::new(2, 2);
    stack.layers[0].opacity = 0.25;
    assert_eq!(stack.layer_opacity(0), 0.25);
    stack.layers[0].opacity = f64::NAN;
    assert_eq!(stack.layer_opacity(0), 1.0);
    assert_eq!(stack.layer_opacity(1), 1.0);
}

#[test]
fn the_layers_around_a_brush_are_flattened_as_the_canvas_shows_them() {
    let px = |r: u8, g: u8, b: u8, a: u8| u32::from_ne_bytes([r, g, b, a]);
    // Bottom: opaque red. Middle (selected): blank. Top: half-transparent blue at 50% opacity.
    let mut stack = LayerStack::new(300, 300);
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 300 }, px(255, 0, 0, 255));
    stack.add_layer();
    stack.add_layer();
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 300 }, px(0, 0, 128, 128));
    stack.layers[2].opacity = 0.5;
    stack.select_layer(1);
    let (below, above, opacity) = stack.layers_around();
    assert_eq!((below.len(), above.len(), opacity), (1, 1, 1.0));
    let src = crate::brush::source::PickupSource::new(300, 300, below, above, opacity);
    let tile = crate::doc::TILE;
    let (Some(bt), Some(at)) = src.tile(298 / tile, 10 / tile) else { panic!("both pictures have the tile") };
    let at_px = (10 % tile * tile + 298 % tile) as usize;
    let (b, a) = ([bt[at_px]], [at[at_px]]);
    assert_eq!(b[0], px(255, 0, 0, 255));
    assert_eq!(a[0], px(0, 0, 64, 64), "the top layer at half opacity");
    assert_eq!(src.tile(300 / tile + 1, 0), (None, None), "off the canvas is blank");
    // The same as the stack's own flattening (only the selected layer, blank here, between).
    let shown = stack.sample_area(1, 1, 1, |_, _| (5.0, 5.0));
    let mut over = [0u32; 4];
    layer_over(&mut over, b[0], 1.0);
    layer_over(&mut over, a[0], 1.0);
    assert_eq!(over.map(|c| c as u8).to_vec(), shown);
}

#[test]
fn viewport_sampling_applies_layer_opacity_like_pixel_compositing() {
    let rgba = [200u8, 100, 50, 128].repeat(4);
    let stack = LayerStack::from_data(StackData {
        w: 2,
        h: 2,
        layers: vec![LayerData {
            name: "Translucent".into(),
            visible: true,
            locked: false,
            opacity: 0.5,
            pixels: data_from_rgba(2, 2, &rgba),
        }],
        active: 0,
    });
    let expected = stack.pixel_at(0, 0).to_ne_bytes();
    let sampled = stack.sample_area_part(1, 1, 1, LayerPart::All, |_, _| (0.0, 0.0));
    assert_eq!(&sampled[..4], &expected);
}

#[test]
fn tile_parallel_composite_matches_pixel_reference() {
    let (w, h) = (620usize, 530usize);
    let layers = vec![
        LayerData {
            name: "Base".into(),
            visible: true,
            locked: false,
            opacity: 1.0,
            pixels: data_from_rgba(w as i32, h as i32, &noise(w, h, 11)),
        },
        LayerData {
            name: "Tint".into(),
            visible: true,
            locked: false,
            opacity: 0.37,
            pixels: data_from_rgba(w as i32, h as i32, &noise(w, h, 29)),
        },
        LayerData {
            name: "Hidden".into(),
            visible: false,
            locked: false,
            opacity: 0.8,
            pixels: data_from_rgba(w as i32, h as i32, &noise(w, h, 47)),
        },
    ];
    let stack = LayerStack::from_data(StackData { w: w as i32, h: h as i32, layers, active: 1 });
    let stack = &stack;

    let expected: Vec<u8> = (0..h as i32)
        .flat_map(|y| {
            (0..w as i32).flat_map(move |x| {
                let [r, g, b, a] = stack.pixel_at(x, y).to_ne_bytes();
                unpremultiply(r, g, b, a)
            })
        })
        .collect();
    assert_eq!(stack.composite_rgba(), expected);
}

#[test]
fn tile_damage_is_consumed_by_renderer_and_republished_for_undo() {
    let mut stack = LayerStack::new(64, 64);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 4, y0: 5, x1: 12, y1: 13 }, INK);
    assert!(stack.end_stroke());

    let dirty = stack.tile_render_data(0, 0, 0).expect("painted tile").damage;
    assert!(dirty.x1 > dirty.x0 && dirty.y1 > dirty.y0);
    let _prepared = stack.take_tile_render_data(0, 0, 0).expect("renderer source");
    assert_eq!(stack.tile_render_data(0, 0, 0).expect("tile remains").damage, IRect::EMPTY);

    assert!(stack.undo());
    let undone = stack.tile_render_data(0, 0, 0).expect("undo leaves tile allocated").damage;
    assert!(undone.x1 > undone.x0 && undone.y1 > undone.y0);
}

#[test]
fn shared_snapshot_is_immutable_and_copy_on_write_after_capture() {
    let mut stack = LayerStack::new(32, 32);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, INK);
    assert!(stack.end_stroke());

    let before_state = stack.state_id();
    let before_stamp = stack.composite_stamp();
    let before_tile = stack.tile_render_data(0, 0, 0).expect("painted tile");
    let before_revision = before_tile.revision;
    let snapshot = stack.snapshot_shared();
    assert_eq!(snapshot.state_id(), before_state);
    assert_eq!(snapshot.document_id(), stack.document_id());
    assert_eq!(snapshot.document_revision(), stack.revision);
    let shared_pixels = snapshot.layers[0].tiles[0].as_ref().expect("shared tile").clone();
    assert!(std::sync::Arc::ptr_eq(
        &shared_pixels,
        &stack.layers[0].doc.tiles[0].as_ref().expect("live tile").pix,
    ));

    // The live document mutates the tile; copy-on-write must preserve the captured source.
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 8, y0: 8, x1: 12, y1: 12 }, 0x0202_0202);
    assert!(stack.end_stroke());
    let after_tile = stack.tile_render_data(0, 0, 0).expect("still-painted tile");
    assert_ne!(after_tile.revision, before_revision);
    assert!(!std::sync::Arc::ptr_eq(
        &shared_pixels,
        &stack.layers[0].doc.tiles[0].as_ref().expect("updated tile").pix,
    ));
    assert_ne!(stack.composite_stamp(), before_stamp);
    assert_ne!(stack.state_id(), before_state);

    let prepared = snapshot.prepare().expect("worker-side snapshot preparation");
    assert_eq!(prepared.composite.data().len(), 32 * 32 * 4);
    let old_layer = prepared.layers[0].rgba.as_ref().expect("non-empty layer");
    assert_eq!(&old_layer.data()[0..4], &[255, 255, 255, 1]);
    assert_eq!(&old_layer.data()[(8 * 32 + 8) * 4..(8 * 32 + 8) * 4 + 4], &[0, 0, 0, 0]);
    assert_eq!(&prepared.composite.data()[(8 * 32 + 8) * 4..(8 * 32 + 8) * 4 + 4], &[0, 0, 0, 0]);
}

#[test]
fn tile_revisions_change_on_write_but_layer_ids_survive_reordering() {
    let mut stack = LayerStack::new(32, 32);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 1, y0: 1, x1: 2, y1: 2 }, INK);
    assert!(stack.end_stroke());
    let layer_id = stack.layers()[0].id;
    let revision = stack.tile_render_data(0, 0, 0).unwrap().revision;
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 3, y0: 3, x1: 4, y1: 4 }, INK);
    assert!(stack.end_stroke());
    assert_ne!(stack.tile_render_data(0, 0, 0).unwrap().revision, revision);
    assert_eq!(stack.layer_ids(), vec![layer_id]);
}

#[test]
fn layers_come_back_from_a_file_exactly() {
    let (w, h) = (300usize, 270usize); // more than one tile each way
    let mut stack = LayerStack::new(w as i32, h as i32);
    stack.layers[0].doc = Doc::from_data(data_from_rgba(w as i32, h as i32, &noise(w, h, 7)));
    stack.layers[0].name = "Ink".into();
    stack.add_layer(); // an empty one
    stack.add_layer();
    let top = stack.layers.len() - 1;
    stack.layers[top].doc = Doc::from_data(data_from_rgba(w as i32, h as i32, &noise(w, h, 99)));
    stack.layers[top].visible = false;
    stack.layers[top].opacity = 0.5;
    stack.layers[top].locked = true;
    stack.active = 1;

    let snap = stack.snapshot();
    assert_eq!((snap.w, snap.h, snap.layers.len(), snap.active), (w as u32, h as u32, 3, 1));
    assert!(snap.layers[1].rgba.is_none(), "an empty layer is saved as empty");
    assert_eq!(snap.composite.data().len(), w * h * 4);

    let data = StackData {
        w: w as i32,
        h: h as i32,
        layers: snap
            .layers
            .into_iter()
            .map(|l| LayerData {
                name: l.name,
                visible: l.visible,
                locked: l.locked,
                opacity: l.opacity,
                pixels: match l.rgba {
                    Some(px) => data_from_rgba(w as i32, h as i32, px.data()),
                    None => DocData::blank(w as i32, h as i32),
                },
            })
            .collect(),
        active: snap.active,
    };
    let back = LayerStack::from_data(data);

    let (a, b) = (stack.layers(), back.layers());
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!((&x.name, x.visible, x.locked, x.selected), (&y.name, y.visible, y.locked, y.selected));
    }
    assert_eq!(back.layers[top].opacity, 0.5);
    for i in 0..stack.layers.len() {
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                assert_eq!(stack.layers[i].doc.pixel_at(x, y), back.layers[i].doc.pixel_at(x, y), "layer {i} at {x},{y}");
            }
        }
    }
    assert_eq!(stack.composite_rgba(), back.composite_rgba());
}
