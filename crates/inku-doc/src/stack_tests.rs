//! Tests of whole layer stacks: merging, opacity, compositing, snapshots and the round
//! trip through the data a file holds.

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

/// Straight-alpha pixels of every kind: transparent, opaque and in between.
fn noise(w: usize, h: usize, mut seed: u32) -> Vec<u8> {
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
            pixels: data_from_pixels(2, 2, 4, &rgba),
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
            pixels: data_from_pixels(w as i32, h as i32, 4, &noise(w, h, 11)),
        },
        LayerData {
            name: "Tint".into(),
            visible: true,
            locked: false,
            opacity: 0.37,
            pixels: data_from_pixels(w as i32, h as i32, 4, &noise(w, h, 29)),
        },
        LayerData {
            name: "Hidden".into(),
            visible: false,
            locked: false,
            opacity: 0.8,
            pixels: data_from_pixels(w as i32, h as i32, 4, &noise(w, h, 47)),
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
fn shared_snapshot_is_immutable_and_copy_on_write_after_capture() {
    let mut stack = LayerStack::new(32, 32);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, INK);
    assert!(stack.end_stroke());

    let before_state = stack.state_id();
    let before_stamp = stack.composite_stamp();
    let before_tile = stack.tile_render_metadata(0, 0, 0).expect("painted tile");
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
    let after_tile = stack.tile_render_metadata(0, 0, 0).expect("still-painted tile");
    assert_ne!(after_tile.revision, before_revision);
    assert!(!std::sync::Arc::ptr_eq(
        &shared_pixels,
        &stack.layers[0].doc.tiles[0].as_ref().expect("updated tile").pix,
    ));
    assert_ne!(stack.composite_stamp(), before_stamp);
    assert_ne!(stack.state_id(), before_state);

    let (old_layer, composite) = (snapshot.layer_rgba(0).unwrap().expect("non-empty layer"), snapshot.composite_rgba().unwrap());
    assert_eq!(composite.len(), 32 * 32 * 4);
    assert_eq!(&old_layer[0..4], &[255, 255, 255, 1]);
    let at = (8 * 32 + 8) * 4;
    assert_eq!((&old_layer[at..at + 4], &composite[at..at + 4]), (&[0u8; 4][..], &[0u8; 4][..]));
}

#[test]
fn tile_revisions_change_on_write_but_layer_ids_survive_reordering() {
    let mut stack = LayerStack::new(32, 32);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 1, y0: 1, x1: 2, y1: 2 }, INK);
    assert!(stack.end_stroke());
    let layer_id = stack.layers()[0].id;
    let revision = stack.tile_render_metadata(0, 0, 0).unwrap().revision;
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 3, y0: 3, x1: 4, y1: 4 }, INK);
    assert!(stack.end_stroke());
    assert_ne!(stack.tile_render_metadata(0, 0, 0).unwrap().revision, revision);
    assert_eq!(stack.layer_ids(), vec![layer_id]);
}

#[test]
fn layers_come_back_from_a_file_exactly() {
    let (w, h) = (300usize, 270usize); // more than one tile each way
    let mut stack = LayerStack::new(w as i32, h as i32);
    stack.layers[0].doc = Doc::from_data(data_from_pixels(w as i32, h as i32, 4, &noise(w, h, 7)));
    stack.layers[0].name = "Ink".into();
    stack.add_layer(); // an empty one
    stack.add_layer();
    let top = stack.layers.len() - 1;
    stack.layers[top].doc = Doc::from_data(data_from_pixels(w as i32, h as i32, 4, &noise(w, h, 99)));
    stack.layers[top].visible = false;
    stack.layers[top].opacity = 0.5;
    stack.layers[top].locked = true;
    stack.active = 1;

    let mut snap = stack.snapshot_shared();
    assert_eq!((snap.dimensions(), snap.layer_count(), snap.active()), ((w as u32, h as u32), 3, 1));
    assert!(snap.layer_rgba(1).unwrap().is_none(), "an empty layer is saved as empty");
    assert!(snap.validate().is_ok());

    let layer = |i: usize| {
        let (name, visible, locked, opacity) = snap.layer_props(i);
        let pixels = snap.layer_rgba(i).unwrap().map_or_else(|| DocData::blank(w as i32, h as i32), |px| data_from_pixels(w as i32, h as i32, 4, &px));
        LayerData { name, visible, locked, opacity, pixels }
    };
    let data = StackData { w: w as i32, h: h as i32, layers: (0..3).map(layer).collect(), active: snap.active() };
    snap.layers[2].opacity = f64::NAN;
    assert!(snap.validate().unwrap_err().contains("layer 3 has an invalid opacity"));
    (snap.layers[2].opacity, snap.active) = (0.5, 3);
    assert!(snap.validate().unwrap_err().contains("selected layer index"));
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
