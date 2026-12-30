//! Tests of the document: painting, undo, layers, lifting, snapshots.

use super::*;

const INK: u32 = 0x0101_0101;

#[test]
fn a_new_drawing_has_white_paper_and_a_drawing_layer() {
    let mut stack = LayerStack::with_paper(48, 48, (255, 255, 255));
    assert_eq!(stack.layer_count(), 2);
    let layers = stack.layers();
    assert_eq!((layers[0].name.as_str(), layers[1].name.as_str()), ("Background", "Layer 1"));
    assert!(layers[1].selected, "drawing goes on the top layer");
    assert_eq!(stack.pixel_at(10, 10), inku_core::pixel::pixel(255, 255, 255, 255));
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 8, y0: 8, x1: 20, y1: 20 }, INK);
    assert!(stack.end_stroke());
    assert!(stack.undo());
    assert!(!stack.undo(), "the paper is not an undo step");
    assert_eq!(stack.pixel_at(10, 10), inku_core::pixel::pixel(255, 255, 255, 255));
    // Any paper colour, opaque.
    let tinted = LayerStack::with_paper(48, 48, (240, 230, 200));
    assert_eq!(tinted.pixel_at(47, 47), inku_core::pixel::pixel(240, 230, 200, 255));
}

/// Undo and redo walk one history across all layers, whichever layer is selected.
#[test]
fn resizing_the_canvas_moves_every_layer_and_undoes_in_one_step() {
    let mut stack = LayerStack::new(300, 200);
    stack.add_layer();
    let mark = |stack: &mut LayerStack, x: i32, y: i32| {
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: x, y0: y, x1: x + 1, y1: y + 1 }, INK);
        assert!(stack.end_stroke());
    };
    mark(&mut stack, 10, 10); // top layer
    assert!(stack.select_layer(0));
    mark(&mut stack, 299, 199); // bottom layer, the last pixel
    // Grow 40 px to the left and 300 px up (across tile borders), cut 100 px on the right.
    assert!(stack.resize_canvas(-40, -300, 240, 500, true));
    assert_eq!(stack.take_canvas_shift(), Some((40, 300)));
    assert_eq!((stack.width(), stack.height()), (240, 500));
    assert_eq!(stack.pixel_at(50, 310), INK, "the top layer's pixel moved with the corner");
    assert_eq!(stack.layers[1].doc.pixel_at(50, 310), INK);
    assert_eq!(stack.layers[0].doc.pixel_at(50, 310), 0);
    let others = (0..240).flat_map(|x| (0..500).map(move |y| (x, y))).filter(|&(x, y)| stack.pixel_at(x, y) != 0).count();
    assert_eq!(others, 1, "the bottom layer's pixel was cut off, nothing else appeared");
    // Painting at the new size, then undo walks back through it and the resize.
    mark(&mut stack, 0, 0);
    assert!(stack.undo());
    assert_eq!(stack.take_canvas_shift(), None);
    assert!(stack.undo());
    assert_eq!(stack.take_canvas_shift(), Some((-40, -300)));
    assert_eq!((stack.width(), stack.height()), (300, 200));
    assert_eq!(stack.pixel_at(10, 10), INK);
    assert_eq!(stack.pixel_at(299, 199), INK);
    assert!(stack.undo(), "the strokes before the resize are still there to undo");
    assert!(stack.redo() && stack.redo());
    assert_eq!(stack.take_canvas_shift(), Some((40, 300)));
    assert_eq!((stack.width(), stack.height()), (240, 500));
    assert!(stack.redo() && stack.pixel_at(0, 0) == INK, "the stroke made at the new size comes back");
    assert!(!stack.resize_canvas(0, 0, 240, 500, true), "the same size is no step");
}

/// Growing the canvas extends a solid edge (the paper) into the new room; an edge with drawing
/// on it stays blank, and so does everything when edges are not to extend (Alt).
#[test]
fn resizing_extends_solid_edges() {
    let paper = inku_core::pixel::pixel(240, 230, 200, 255);
    let mut stack = LayerStack::with_paper(300, 200, (240, 230, 200));
    // A dark opaque mark on the paper's right edge: that edge no longer extends.
    assert!(stack.select_layer(0));
    stack.begin_stroke();
    let dark = inku_core::pixel::pixel(0, 0, 0, 255);
    stack.fill_rect(IRect { x0: 299, y0: 50, x1: 300, y1: 60 }, dark);
    assert!(stack.end_stroke());
    assert!(stack.resize_extends_edges(-40, -300, 400, 600));
    // Grow every side: 40 left, 300 up (across tiles), 60 right, 100 down.
    assert!(stack.resize_canvas(-40, -300, 400, 600, true));
    let p = |x, y| stack.layers[0].doc.pixel_at(x, y);
    assert_eq!(p(0, 400), paper, "the left side extends");
    assert_eq!(p(200, 0), paper, "the top extends");
    assert_eq!(p(0, 0), paper, "a corner between two extended sides too");
    assert_eq!(p(200, 599), paper, "the bottom extends");
    assert_eq!(p(399, 400), 0, "the right edge had drawing on it: blank");
    assert_eq!(p(399, 599), 0, "and so are its corners");
    assert_eq!(p(339, 355), dark, "the mark moved with the picture");
    assert_eq!(stack.layers[1].doc.pixel_at(0, 0), 0, "the empty drawing layer stays empty");
    assert!(stack.undo());
    assert!(stack.resize_canvas(-40, 0, 340, 200, false));
    assert_eq!(stack.layers[0].doc.pixel_at(0, 100), 0, "Alt: the new room is blank");
    assert!(!stack.resize_extends_edges(10, 10, 100, 100), "a crop extends nothing");
}

#[test]
fn undo_and_redo_are_global_across_layers() {
    let mut stack = LayerStack::new(48, 48);
    stack.add_layer(); // layer 1 (top), selected
    let mark = |stack: &mut LayerStack, x: i32| {
        stack.begin_stroke();
        stack.fill_rect(IRect { x0: x, y0: 0, x1: x + 4, y1: 4 }, INK);
        assert!(stack.end_stroke());
    };
    let painted = |stack: &LayerStack, layer: usize, x: i32| {
        let doc = &stack.layers[layer].doc;
        doc.tiles[0].as_ref().is_some_and(|t| t.pix[x as usize + 1] != 0)
    };
    mark(&mut stack, 0); // top: A
    assert!(stack.select_layer(0));
    mark(&mut stack, 10); // bottom: B
    assert!(stack.select_layer(1));
    mark(&mut stack, 20); // top: C

    // From the top layer: C, then B (on the bottom layer, not selected), then A.
    assert!(stack.undo());
    assert!(!painted(&stack, 1, 20) && painted(&stack, 0, 10));
    assert!(stack.undo());
    assert!(!painted(&stack, 0, 10), "the bottom layer's stroke is undone from the top layer");
    assert_eq!(stack.active_index(), 1, "undo leaves the selected layer selected");
    assert!(painted(&stack, 1, 0));
    assert!(stack.undo());
    assert!(!painted(&stack, 1, 0));
    assert!(stack.can_undo(), "making the top layer is a step too");

    // Redo in the same order, from the bottom layer this time.
    assert!(stack.select_layer(0));
    assert!(stack.redo() && painted(&stack, 1, 0));
    assert!(stack.redo() && painted(&stack, 0, 10));
    // A new step anywhere ends every layer's redo branch.
    mark(&mut stack, 30);
    assert!(!stack.redo(), "a new stroke ends the redo branch on every layer");
    assert!(!painted(&stack, 1, 20));
    assert!(stack.undo());
    assert!(!painted(&stack, 0, 30));
    assert!(stack.undo() && !painted(&stack, 0, 10));
}

/// Creating and deleting layers are undo steps; a deleted layer comes back with its history.
#[test]
fn layer_creation_and_deletion_are_undone() {
    let mut stack = LayerStack::new(48, 48);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, INK);
    assert!(stack.end_stroke());
    stack.add_layer();
    let top = stack.layer_ids()[1];
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 8, y0: 0, x1: 12, y1: 4 }, INK);
    assert!(stack.end_stroke());
    assert!(stack.delete_layer(1));
    assert_eq!(stack.layer_count(), 1);

    assert!(stack.undo(), "the deletion is undone");
    assert_eq!(stack.layer_ids()[1], top);
    assert_eq!(stack.active_index(), 1, "the deleted layer was selected: it is again");
    assert!(stack.layers[1].doc.tiles[0].is_some());
    assert!(stack.undo(), "then its stroke");
    assert!(stack.layers[1].doc.tiles[0].as_ref().is_none_or(|t| t.pix[9] == 0));
    assert!(stack.undo(), "then its creation");
    assert_eq!(stack.layer_count(), 1);
    assert_eq!(stack.active_index(), 0);
    assert!(stack.undo(), "then the first stroke");
    assert!(!stack.undo() && !stack.can_undo());

    assert!(stack.redo() && stack.redo(), "stroke, then the layer");
    assert_eq!(stack.layer_ids(), vec![1, top]);
    assert!(stack.redo() && stack.layers[1].doc.tiles[0].as_ref().is_some_and(|t| t.pix[9] != 0));
    assert!(stack.redo() && stack.layer_count() == 1, "and the deletion again");
    assert!(!stack.redo());

    // A new action ends the redo branch, layer steps included.
    assert!(stack.undo() && stack.layer_count() == 2);
    stack.add_layer();
    assert!(!stack.redo());
}

/// Duplicating and merging down undo in one step each.
#[test]
fn duplicate_and_merge_are_undone() {
    let mut stack = LayerStack::new(48, 48);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, INK);
    assert!(stack.end_stroke());
    assert!(stack.duplicate_layer(0));
    assert_eq!(stack.layer_count(), 2);
    let ids = stack.layer_ids();
    assert!(stack.merge_down(1).is_ok());
    assert_eq!(stack.layer_count(), 1);
    assert!(stack.undo(), "the merge is undone in one step");
    assert_eq!(stack.layer_ids(), ids);
    assert_eq!(stack.active_index(), 1);
    assert!(stack.redo() && stack.layer_count() == 1);
    assert!(stack.undo() && stack.undo(), "the merge, then the duplicate");
    assert_eq!(stack.layer_ids(), vec![ids[0]]);
    assert!(stack.layers[0].doc.tiles[0].is_some(), "the original keeps its stroke");
}

#[test]
fn the_bottom_layer_is_an_ordinary_layer() {
    let mut stack = LayerStack::new(48, 48);
    assert_eq!(stack.layer_count(), 1);
    let bottom = stack.layers()[0].clone();
    assert!(bottom.selected);
    let top = stack.add_layer();
    assert_eq!(top, 1);
    assert!(stack.select_layer(0), "the bottom layer must be selectable");
    let mark = inku_core::pixel::pixel(210, 40, 30, 255);
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 8, y0: 8, x1: 20, y1: 20 }, mark);
    assert!(stack.end_stroke());
    assert_eq!(stack.pixel_at(12, 12), mark);
    // It can be renamed, hidden, moved and deleted like any other.
    assert!(stack.rename_layer(0, "Paper"));
    assert!(stack.set_layer_visible(0, false));
    assert_eq!(stack.pixel_at(12, 12), 0);
    assert!(stack.set_layer_visible(0, true));
    assert!(stack.move_layer(0, 1));
    assert_eq!(stack.layers()[1].id, bottom.id, "the layer keeps its id when it moves");
    assert!(stack.layers()[1].selected, "the selection follows the layer");
    assert!(stack.delete_layer(1));
    assert_eq!(stack.layer_count(), 1);
}

#[test]
fn a_stack_without_layers_is_transparent_and_gets_one_on_demand() {
    let mut stack = LayerStack::new(48, 48);
    assert!(stack.delete_layer(0), "even the last layer can go");
    assert_eq!(stack.layer_count(), 0);
    assert!(stack.layers().is_empty());
    assert_eq!((stack.width(), stack.height()), (48, 48), "the canvas keeps its size");
    assert_eq!(stack.pixel_at(10, 10), 0, "nothing is drawn: fully transparent");
    assert!(stack.visible_layer_indices().is_empty());
    assert!(!stack.delete_layer(0));
    assert!(!stack.move_layer(0, 1));
    assert!(stack.ensure_layer());
    assert!(!stack.ensure_layer(), "only when there is none");
    assert_eq!(stack.layer_count(), 1);
    assert!(stack.layers()[0].selected);
}

#[test]
fn moving_and_renaming_layers_are_undone_one_edit_at_a_time() {
    let mut stack = LayerStack::new(16, 16);
    stack.add_layer();
    stack.add_layer(); // Layer 1, Layer 2, Layer 3
    let ids = |s: &LayerStack| s.layers().iter().map(|l| l.id).collect::<Vec<_>>();
    let start = ids(&stack);
    // A drag passing two rows is one step.
    assert!(stack.move_layer(2, 1));
    assert!(stack.move_layer(1, 0));
    stack.seal_layer_edit();
    let moved = ids(&stack);
    assert_eq!(moved, vec![start[2], start[0], start[1]]);
    // A name typed letter by letter is one step too.
    assert!(stack.rename_layer(0, "P"));
    assert!(stack.rename_layer(0, "Pa"));
    assert!(stack.rename_layer(0, "Paper"));
    stack.seal_layer_edit();
    assert!(stack.undo());
    assert_eq!(stack.layers()[0].name, "Layer 3");
    assert_eq!(ids(&stack), moved);
    assert!(stack.undo());
    assert_eq!(ids(&stack), start);
    assert!(stack.layers()[2].selected, "the selection follows the layer back");
    assert!(stack.redo());
    assert_eq!(ids(&stack), moved);
    assert!(stack.redo());
    assert_eq!(stack.layers()[0].name, "Paper");
    // Two drags are two steps; a drag back to where it started leaves none.
    assert!(stack.move_layer(0, 2));
    stack.seal_layer_edit();
    assert!(stack.move_layer(2, 1));
    assert!(stack.move_layer(1, 2));
    stack.seal_layer_edit();
    assert!(stack.undo());
    assert_eq!(ids(&stack), moved);
}

#[test]
fn deleting_layers_keeps_the_selection_sensible() {
    let mut stack = LayerStack::new(16, 16);
    stack.add_layer();
    stack.add_layer(); // Layer 1, Layer 2, Layer 3; the top one is selected
    let id_of = |s: &LayerStack, i: usize| s.layers()[i].id;
    let (low, mid) = (id_of(&stack, 0), id_of(&stack, 1));
    assert!(stack.delete_layer(0)); // below the selection: the same layer stays selected
    assert_eq!(stack.layers().iter().position(|l| l.selected), Some(1));
    assert!(stack.select_layer(0));
    assert_eq!(id_of(&stack, 0), mid);
    assert!(stack.delete_layer(0)); // the selected one: the layer that is left is selected
    assert_eq!(stack.layer_count(), 1);
    assert!(stack.layers()[0].selected);
    assert_ne!(id_of(&stack, 0), low);
}

#[test]
fn a_new_layer_goes_above_the_selected_one() {
    let mut stack = LayerStack::new(16, 16);
    stack.add_layer();
    stack.add_layer();
    assert!(stack.select_layer(0));
    let at = stack.add_layer();
    assert_eq!(at, 1);
    assert_eq!(stack.layer_count(), 4);
    assert!(stack.layers()[1].selected);
}

#[test]
fn white_pixels_are_kept_when_a_picture_is_loaded() {
    let rgba = vec![255u8; 4 * 40 * 40];
    let d = Doc::from_data(data_from_pixels(40, 40, 4, &rgba));
    assert_eq!(d.pixel_at(5, 5), pixel(255, 255, 255, 255));
}

/// Every tile's picture (tile AND the border of neighbour pixels the renderer draws with)
/// must equal the flat picture, and a picture with anything in it must be drawn (a render
/// revision).
fn check_gutters(d: &Doc, flat: &dyn Fn(i32, i32) -> u32) {
    for ty in 0..d.th {
        for tx in 0..d.tw {
            let picture = d.tile_picture(tx, ty);
            let mut any = false;
            for by in 0..BUF {
                for bx in 0..BUF {
                    let (gx, gy) = (tx * TILE - GUTTER + bx, ty * TILE - GUTTER + by);
                    let want = if gx >= 0 && gy >= 0 && gx < d.w && gy < d.h { flat(gx, gy) } else { 0 };
                    let got = picture[(by * BUF + bx) as usize];
                    assert_eq!(got, want, "tile {tx},{ty} buf {bx},{by}");
                    any |= got != 0;
                }
            }
            if any {
                assert_ne!(d.render[(ty * d.tw + tx) as usize].revision, 0, "tile {tx},{ty} shows pixels but has no picture");
            }
        }
    }
}

#[test]
fn strokes_across_tile_borders_keep_gutters_exact() {
    let mut d = Doc::new(300, 260);
    d.begin_stroke();
    let a = IRect { x0: 100, y0: 100, x1: 110, y1: 110 };
    let b = IRect { x0: 250, y0: 190, x1: 262, y1: 202 };
    d.fill_rect(a, INK);
    d.fill_rect(b, INK);
    d.fill_rect(IRect { x0: 240, y0: 250, x1: 270, y1: 259 }, INK); // (over both borders)
    assert!(d.end_stroke());
    // Rebuild the flat picture from the inner areas and compare against every gutter.
    let mut flat = std::collections::HashMap::new();
    for ty in 0..d.th {
        for tx in 0..d.tw {
            if let Some(t) = &d.tiles[(ty * d.tw + tx) as usize] {
                for ly in 0..TILE {
                    for lx in 0..TILE {
                        let v = t.pix[(ly * TILE + lx) as usize];
                        if v != 0 {
                            flat.insert((tx * TILE + lx, ty * TILE + ly), v);
                        }
                    }
                }
            }
        }
    }
    assert!(!flat.is_empty());
    check_gutters(&d, &|x, y| *flat.get(&(x, y)).unwrap_or(&0));
}

/// The canvas keeps a tile's picture until its revision changes: across strokes near tile edges,
/// undo, redo, an aborted stroke and an invert, a picture whose revision did not change must not
/// have changed.
#[test]
fn a_changed_picture_has_a_new_revision() {
    let mut d = Doc::new(700, 600);
    let cells = (d.tw * d.th) as usize;
    let mut cache: Vec<(u64, Vec<u32>)> = vec![(0, vec![0; (BUF * BUF) as usize]); cells];
    let mut sync = |d: &mut Doc, label: &str| {
        for (i, (rev, pic)) in cache.iter_mut().enumerate() {
            let (tx, ty) = (i as i32 % d.tw, i as i32 / d.tw);
            let fresh = d.tile_picture(tx, ty);
            assert!(*rev != d.render[i].revision || *pic == fresh, "{label}: cell {tx},{ty} changed without a new revision");
            (*rev, *pic) = (d.render[i].revision, fresh);
        }
    };
    let strokes = [
        IRect { x0: 250, y0: 240, x1: 262, y1: 300 }, // across a vertical tile edge
        IRect { x0: 500, y0: 300, x1: 520, y1: 320 }, // near (not across) one: only borders
        IRect { x0: 0, y0: 0, x1: 700, y1: 3 },       // the whole top row
        IRect { x0: 190, y0: 190, x1: 330, y1: 330 }, // a corner of four tiles
    ];
    for (k, r) in strokes.iter().enumerate() {
        d.begin_stroke();
        d.fill_rect(*r, pixel(10 * k as u8, 40, 90, 255));
        assert!(d.end_stroke());
        sync(&mut d, &format!("stroke {k}"));
    }
    for k in 0..2 {
        assert!(d.undo());
        sync(&mut d, &format!("undo {k}"));
    }
    assert!(d.redo());
    sync(&mut d, "redo");
    d.begin_stroke();
    d.fill_rect(IRect { x0: 380, y0: 500, x1: 450, y1: 600 }, INK);
    d.abort_stroke();
    sync(&mut d, "abort");
    assert!(d.invert_colors());
    sync(&mut d, "invert");
    // A document built from pixels: only cells that show something have a picture.
    let rebuilt = Doc::from_data(DocData { w: d.w, h: d.h, tiles: d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect() });
    for i in 0..cells {
        let (tx, ty) = (i as i32 % d.tw, i as i32 / d.tw);
        let shows = rebuilt.tile_picture(tx, ty).iter().any(|&p| p != 0);
        assert_eq!(rebuilt.render[i].revision != 0, shows || rebuilt.tiles[i].is_some(), "loaded cell {tx},{ty}");
    }
}

#[test]
fn painting_never_leaves_the_selection() {
    let mut d = Doc::new(600, 400);
    assert!(d.add_lasso(&[(100.0, 100.0), (300.0, 100.0), (300.0, 200.0), (100.0, 200.0)]));
    // a huge square dab and a flood fill: both only change what is selected
    d.begin_stroke();
    d.fill_rect(IRect { x0: -10, y0: -10, x1: 700, y1: 500 }, INK);
    assert!(d.end_stroke());
    for (x, y, inside) in [(150, 150, true), (100, 100, true), (299, 199, true), (99, 150, false), (300, 150, false), (150, 99, false), (150, 200, false), (500, 300, false)] {
        assert_eq!(d.pixel_at(x, y) != 0, inside, "pixel {x},{y}");
    }
    assert!(d.undo());
    let other = 0x0202_0202;
    assert!(d.flood_fill(150, 150, other)); // blank paper again, but walled in by the selection
    assert_eq!(d.pixel_at(150, 150), other);
    assert_eq!(d.pixel_at(99, 150), 0);
    assert_eq!(d.pixel_at(300, 150), 0);
    assert!(!d.flood_fill(500, 300, other)); // starting outside the selection does nothing
    assert!(d.deselect());
    d.begin_stroke();
    d.fill_rect(IRect { x0: 0, y0: 0, x1: 50, y1: 50 }, INK);
    assert!(d.end_stroke());
    assert_ne!(d.pixel_at(10, 10), 0); // no selection: no restriction
}

/// A rectangle partly or wholly off the canvas writes only what is on it, with a selection or not.
#[test]
fn a_rectangle_is_clipped_to_the_canvas() {
    for selected in [false, true] {
        let mut d = Doc::new(600, 300);
        if selected {
            d.select_all();
        }
        d.begin_stroke();
        for (x, y) in [(-400, 10), (700, 10), (10, -400), (10, 700)] {
            d.fill_rect(IRect { x0: x, y0: y, x1: x + 300, y1: y + 200 }, INK);
        }
        assert!(!d.end_stroke(), "nothing of these is on the canvas");
        d.begin_stroke();
        d.fill_rect(IRect { x0: -50, y0: -50, x1: 20, y1: 30 }, INK);
        d.fill_rect(IRect { x0: 590, y0: 280, x1: 5000, y1: 5000 }, INK);
        assert!(d.end_stroke());
        for y in 0..300 {
            for x in 0..600 {
                assert_eq!(d.pixel_at(x, y) != 0, (x < 20 && y < 30) || (x >= 590 && y >= 280), "pixel {x},{y}");
            }
        }
        assert!(d.tiles.iter().flatten().all(|t| t.pix.len() == TILE_PIX));
        assert!(d.tiles[1].is_none(), "no tile where nothing was written");
    }
}

#[test]
fn painting_on_blank_paper_stores_no_undo_pixels() {
    let mut d = Doc::new(600, 600);
    d.begin_stroke();
    d.fill_rect(IRect { x0: 10, y0: 10, x1: 500, y1: 500 }, INK);
    assert!(d.end_stroke());
    assert_eq!(d.undo_bytes, 0); // everything under the stroke was blank paper
    let painted = d.flatten_rgb();
    assert!(d.undo());
    assert!(d.flatten_rgb().iter().all(|&b| b == 255));
    assert!(d.redo());
    assert_eq!(d.flatten_rgb(), painted);
    assert_eq!(d.undo_bytes, 0);
}

#[test]
fn big_parallel_fill_matches_row_by_row_fill() {
    let r = IRect { x0: -5, y0: 3, x1: 1490, y1: 1450 };
    let mut a = Doc::new(1500, 1500);
    a.begin_stroke();
    a.fill_rect(r, INK); // big enough to be written by several threads
    assert!(a.end_stroke());
    let mut b = Doc::new(1500, 1500);
    b.begin_stroke();
    for y in r.y0..r.y1 {
        b.write_row(y, 0, &[INK; 1490]);
    }
    assert!(b.end_stroke());
    assert_eq!(a.flatten_rgb(), b.flatten_rgb());
    for (ta, tb) in a.tiles.iter().zip(&b.tiles) {
        // every pixel of every tile buffer, gutters included
        assert_eq!(ta.as_ref().map(|t| &t.pix), tb.as_ref().map(|t| &t.pix));
    }
    // and undoing it all restores blank paper
    assert!(a.undo());
    assert!(a.flatten_rgb().iter().all(|&v| v == 255));
}

#[test]
fn recolor_keeps_alpha_replaces_colour_and_undoes() {
    let mut d = Doc::new(600, 400);
    d.begin_stroke();
    d.fill_rect(IRect { x0: 10, y0: 10, x1: 500, y1: 300 }, INK);
    d.fill_rect(IRect { x0: 300, y0: 100, x1: 590, y1: 390 }, u32::from_ne_bytes([0, 0, 0, 128])); // half-transparent black
    d.fill_rect(IRect { x0: 50, y0: 200, x1: 90, y1: 390 }, u32::from_ne_bytes([20, 30, 40, 255]));
    assert!(d.end_stroke());
    let before: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
    assert!(d.recolor((255, 0, 0)));
    for (old, new) in before.iter().zip(&d.tiles) {
        let (Some(old), Some(new)) = (old, new.as_ref()) else { continue };
        for (&o, &n) in old.iter().zip(new.pix.iter()) {
            let a = o.to_ne_bytes()[3];
            let want = if a == 0 { o } else { u32::from_ne_bytes([a, 0, 0, a]) };
            assert_eq!(n, want);
        }
    }
    assert!(d.undo());
    let after: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
    assert_eq!(after, before);
}

#[test]
fn invert_changes_every_pixel_gutters_included_and_undo_restores_it() {
    let mut d = Doc::new(1000, 700); // several tiles, a ragged edge
    d.begin_stroke();
    d.fill_rect(IRect { x0: 100, y0: 50, x1: 900, y1: 650 }, INK);
    assert!(d.end_stroke());
    let before: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
    assert!(d.invert_colors());
    for (old, new) in before.iter().zip(&d.tiles) {
        let (Some(old), Some(new)) = (old, new.as_ref()) else {
            assert_eq!(old.is_some(), new.is_some());
            continue;
        };
        // Every pixel of every tile.
        for (&o, &n) in old.iter().zip(new.pix.iter()) {
            let [r, g, b, a] = o.to_ne_bytes();
            let want = if a == 0 { o } else { u32::from_ne_bytes([a - r.min(a), a - g.min(a), a - b.min(a), a]) };
            assert_eq!(n, want);
        }
    }
    assert!(d.undo());
    let after: Vec<Option<Vec<u32>>> = d.tiles.iter().map(|t| t.as_ref().map(|t| t.pix.as_ref().clone())).collect();
    assert_eq!(after, before);
}

#[test]
fn parallel_helpers_keep_order_and_visit_everything() {
    let v: Vec<u32> = (0..1000).collect();
    assert_eq!(par_map(&v, |x| x * 2), v.iter().map(|x| x * 2).collect::<Vec<_>>());
    let mut w = v.clone();
    par_each(&mut w, |x| *x += 1);
    assert!(w.iter().zip(&v).all(|(a, b)| *a == b + 1));
}

#[test]
fn rgb_and_rgba_inputs_build_identical_tiles() {
    let (w, h) = (300usize, 260usize);
    let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i * 7 % 251) as u8).collect();
    let rgba: Vec<u8> = rgb.as_chunks::<3>().0.iter().flat_map(|c| [c[0], c[1], c[2], 255]).collect();
    let a = data_from_pixels(w as i32, h as i32, 3, &rgb);
    let b = data_from_pixels(w as i32, h as i32, 4, &rgba);
    assert_eq!(a.tiles, b.tiles);
}

#[test]
fn the_selection_follows_the_selected_layer() {
    let mut stack = LayerStack::new(300, 260);
    let sq = [(10.0, 10.0), (100.0, 10.0), (100.0, 100.0), (10.0, 100.0)];
    assert!(stack.add_lasso(&sq)); // on layer 1
    stack.add_layer(); // layer 2, selected: the lasso came along
    assert!(stack.selection().contains(50, 50) && !stack.selection().contains(200, 200));
    stack.begin_stroke();
    stack.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 260 }, INK); // clipped to it
    assert!(stack.end_stroke());
    assert_ne!(stack.pixel_at(50, 50), 0);
    assert_eq!(stack.pixel_at(200, 200), 0);
    assert!(stack.select_layer(0));
    assert!(stack.selection().contains(50, 50), "back on layer 1, still selected");
    assert!(stack.undo()); // the stroke on layer 2
    assert!(stack.undo()); // making layer 2
    assert!(stack.selection().contains(50, 50), "removing a layer by undo keeps the selection");
    assert!(stack.undo()); // the lasso (made on layer 1): gone, wherever we are
    assert!(!stack.selection().is_active());
    assert!(stack.redo() && stack.redo());
    assert!(stack.selection().contains(50, 50));
    assert!(stack.selection().contains(50, 50));
    assert!(stack.delete_layer(1));
    assert!(stack.selection().contains(50, 50), "deleting a layer keeps the selection");
}

#[test]
fn selection_changes_are_undoable_in_order_with_strokes() {
    let mut d = Doc::new(300, 260);
    let id0 = d.state_id();
    let sq = [(10.0, 10.0), (100.0, 10.0), (100.0, 100.0), (10.0, 100.0)];
    assert!(d.add_lasso(&sq));
    assert!(d.selection().contains(50, 50) && !d.selection().contains(200, 200));
    assert_eq!(d.state_id(), id0, "a selection is not drawing content");

    d.begin_stroke();
    d.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 260 }, INK); // clipped to the lasso
    assert!(d.end_stroke());
    let id1 = d.state_id();
    assert_ne!(id1, id0);
    assert_ne!(d.pixel_at(50, 50), 0);
    assert_eq!(d.pixel_at(200, 200), 0);

    assert!(d.select_all());
    assert!(d.selection().is_all());
    assert!(d.deselect());
    assert!(!d.selection().is_active());
    assert_eq!(d.state_id(), id1);

    assert!(d.undo()); // deselect
    assert!(d.selection().is_all());
    assert!(d.undo()); // select all: the lasso is back, exactly
    assert!(d.selection().is_active() && !d.selection().is_all());
    assert!(d.selection().contains(50, 50) && !d.selection().contains(200, 200));
    assert_eq!(d.selection().shapes().len(), 1);
    assert_eq!(d.state_id(), id1);
    assert!(d.undo()); // the stroke
    assert_eq!(d.pixel_at(50, 50), 0);
    assert_eq!(d.state_id(), id0);
    assert!(d.selection().contains(50, 50), "undoing a stroke leaves the selection alone");
    assert!(d.undo()); // the lasso
    assert!(!d.selection().is_active());
    assert!(!d.undo());

    for _ in 0..4 {
        assert!(d.redo());
    }
    assert!(!d.selection().is_active()); // the last thing done was "select none"
    assert_ne!(d.pixel_at(50, 50), 0);
    assert!(!d.redo());

    // a new selection after an undo drops the redo branch, like a new stroke does
    assert!(d.undo()); // select none
    assert!(d.undo()); // select all: the lasso is back
    assert!(d.add_lasso(&[(90.0, 10.0), (150.0, 10.0), (150.0, 60.0), (90.0, 60.0)]));
    assert!(!d.redo());
}

#[test]
fn selection_actions_that_change_nothing_make_no_history() {
    let mut d = Doc::new(300, 260);
    assert!(!d.deselect()); // nothing selected
    assert!(!d.add_lasso(&[(5.0, 5.0), (6.0, 6.0)]));
    assert!(!d.undo());
    assert!(d.select_all());
    assert!(!d.select_all()); // already
    assert!(!d.add_lasso(&[(5.0, 5.0), (50.0, 5.0), (50.0, 50.0)])); // select-all already covers it
    assert!(d.undo());
    assert!(!d.undo());
}

#[test]
fn undo_redo_roundtrip() {
    let mut d = Doc::new(300, 260);
    let id0 = d.state_id();
    let mut states = vec![d.flatten_rgb()];
    for i in 0..6 {
        d.begin_stroke();
        let a = IRect { x0: 10 + i * 40, y0: 20, x1: 30 + i * 40, y1: 40 };
        let b = IRect { x0: 60 + i * 30, y0: 200, x1: 70 + i * 30, y1: 210 };
        let ink = if i % 3 == 2 { 0 } else { INK };
        d.fill_rect(a, ink);
        d.fill_rect(b, ink);
        // Only strokes that changed something make a history entry.
        if d.end_stroke() {
            states.push(d.flatten_rgb());
        }
    }
    assert!(states.len() >= 4);
    for k in (0..states.len() - 1).rev() {
        assert!(d.undo());
        assert_eq!(d.flatten_rgb(), states[k], "undo to state {k}");
    }
    assert!(!d.undo());
    assert_eq!(d.state_id(), id0);
    for k in 1..states.len() {
        assert!(d.redo());
        assert_eq!(d.flatten_rgb(), states[k], "redo to state {k}");
    }
    assert!(!d.redo());
}

/// Whole tiles lifted or filled share one allocation: writing to one of them later must not show
/// in the others, and undo gives every pixel back.
#[test]
fn whole_tiles_blanked_and_filled_share_pixels_and_stay_apart() {
    let mut d = Doc::new(1024, 1024);
    d.begin_stroke();
    for y in 0..1024 {
        let row: Vec<u32> = (0..1024).map(|x| 0xff00_0000 | (x * 7 + y * 13) as u32 & 0xff).collect();
        d.write_row(y, 0, &row);
    }
    assert!(d.end_stroke());
    let drawn = d.flatten_rgb();
    d.edit_selection(|s| *s = Selection::new(1024, 1024));
    d.edit_selection(|s| { s.add_polygon(&[(100.0, 100.0), (900.0, 100.0), (900.0, 900.0), (100.0, 900.0)]); });
    let Ok(lifted) = d.lift() else { panic!("there is something to lift") };
    assert_eq!((d.pixel_at(300, 300), d.pixel_at(600, 600), d.pixel_at(120, 120)), (0, 0, 0));
    assert_ne!((d.pixel_at(99, 300), d.pixel_at(900, 300)), (0, 0));
    let xf = Xf::of_bounds(lifted.bounds);
    d.commit_lifted(lifted, xf);
    assert_eq!(d.flatten_rgb(), drawn, "put down where it was");
    d.edit_selection(|s| { s.clear(); });
    d.begin_stroke();
    d.fill_rect(IRect { x0: 0, y0: 0, x1: 1024, y1: 1024 }, INK);
    d.fill_rect(IRect { x0: 300, y0: 300, x1: 301, y1: 301 }, 0xff00_00ff);
    assert!(d.end_stroke());
    assert_eq!((d.pixel_at(300, 300), d.pixel_at(556, 300), d.pixel_at(44, 44)), (0xff00_00ff, INK, INK));
    // A step over them costs the history nothing, and it holds no pixels that it does not count:
    // only the tile with the dot has any of its own.
    assert!(d.recolor((255, 0, 0)));
    let step = d.undo.back().unwrap();
    let with_pixels = step.patches.iter().filter(|p| !matches!(p.data, None | Some(PatchPixels::One(_)))).count();
    assert_eq!((step.bytes, with_pixels), ((TILE * TILE * 4) as usize, 1));
    assert!(d.undo());
    assert_eq!((d.pixel_at(300, 300), d.pixel_at(556, 300)), (0xff00_00ff, INK));
    while d.undo() && d.flatten_rgb() != drawn {}
    assert_eq!(d.flatten_rgb(), drawn);
}

#[test]
fn writes_and_undo_change_the_pixel_generation() {
    let mut d = Doc::new(300, 300);
    let g0 = PIXEL_GEN.load(AtomicOrdering::Relaxed);
    d.begin_stroke();
    d.fill_rect(IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
    assert!(d.end_stroke());
    let g1 = PIXEL_GEN.load(AtomicOrdering::Relaxed);
    assert!(g1 > g0);
    assert!(d.undo());
    assert!(PIXEL_GEN.load(AtomicOrdering::Relaxed) > g1);
}

#[test]
fn flood_fill_stays_inside_walls_and_undoes() {
    let mut d = Doc::new(300, 260);
    // A closed 60x60 box outline, drawn as four thin bars.
    d.begin_stroke();
    // (x 230..290 straddles the tile border at 256)
    d.fill_rect(IRect { x0: 230, y0: 100, x1: 290, y1: 102 }, INK);
    d.fill_rect(IRect { x0: 230, y0: 158, x1: 290, y1: 160 }, INK);
    d.fill_rect(IRect { x0: 230, y0: 100, x1: 232, y1: 160 }, INK);
    d.fill_rect(IRect { x0: 288, y0: 100, x1: 290, y1: 160 }, INK);
    assert!(d.end_stroke());
    let before = d.flatten_rgb();
    let other = 0x0202_0202;
    assert!(d.flood_fill(260, 130, other));
    assert_eq!(d.pixel_at(260, 130), other);
    assert_eq!(d.pixel_at(250, 130), other); // both sides of the tile border
    assert_eq!(d.pixel_at(232, 102), other);
    assert_eq!(d.pixel_at(231, 130), INK); // the wall is untouched
    assert_eq!(d.pixel_at(50, 50), 0); // outside is untouched
    assert!(!d.flood_fill(260, 130, other)); // same colour: nothing to do
    assert!(d.undo());
    assert_eq!(d.flatten_rgb(), before);
    // Filling the outside covers the rest of the canvas but not the box.
    assert!(d.flood_fill(5, 5, other));
    assert_eq!(d.pixel_at(299, 259), other);
    assert_eq!(d.pixel_at(260, 130), 0);
}

#[test]
fn noop_stroke_makes_no_history() {
    let mut d = Doc::new(200, 200);
    d.begin_stroke();
    d.fill_rect(IRect { x0: 5, y0: 5, x1: 20, y1: 20 }, 0u32); // erase blank paper
    assert!(!d.end_stroke());
    assert!(!d.undo());
}

/// A translucent fill gives the whole region one new colour (the ink over the old one).
#[test]
fn translucent_flood_fill_mixes_the_region_once() {
    let ink = Ink { pixel: pixel(20, 20, 20, 255), alpha: 128, set: false };
    let mut d = Doc::new(300, 260);
    assert!(d.flood_fill(5, 5, ink));
    assert_eq!(d.pixel_at(5, 5), ink.over(0));
    assert_eq!(d.pixel_at(299, 259), ink.over(0));
    assert!(d.undo());
    assert_eq!(d.pixel_at(5, 5), 0);
    // Erasing blank paper, however strongly, changes nothing.
    assert!(!d.flood_fill(5, 5, Ink { pixel: 0, alpha: 128, set: false }));
}

#[test]
fn rgba_roundtrip_is_exact_over_white() {
    let (w, h) = (150, 140);
    let mut rgba = vec![255u8; (w * h * 4) as usize];
    for (i, px) in rgba.chunks_mut(4).enumerate() {
        if i % 7 == 0 {
            px.copy_from_slice(&[(i % 251) as u8, 3, 200, 255]);
        }
    }
    let d = Doc::from_data(data_from_pixels(w, h, 4, &rgba));
    let rgb = d.flatten_rgb();
    for i in 0..(w * h) as usize {
        assert_eq!(&rgb[i * 3..i * 3 + 3], &rgba[i * 4..i * 4 + 3], "pixel {i}");
    }
}

// ---- transform tool ----

fn paint(d: &mut Doc, r: IRect, ink: u32) {
    d.begin_stroke();
    d.fill_rect(r, ink);
    assert!(d.end_stroke());
}

#[test]
fn source_over_matches_the_plain_formula() {
    let exact = |s: u32, d: u32, a: u32| (s + (d * (255 - a) + 127) / 255).min(255);
    for a in 1..255u32 {
        for d in (0..=255u32).step_by(3) {
            for s in (0..=a).step_by(7) {
                let got = over(u32::from_ne_bytes([s as u8, s as u8, s as u8, a as u8]), u32::from_ne_bytes([d as u8; 4]))
                    .to_ne_bytes();
                let want = [exact(s, d, a), exact(s, d, a), exact(s, d, a), exact(a, d, a)];
                assert_eq!(got.map(u32::from), want, "s={s} d={d} a={a}");
            }
        }
    }
    assert_eq!(over(INK, 0), INK); // onto blank paper the picture is unchanged, whatever its alpha
}

#[test]
fn a_transform_moves_the_picture_and_its_selection_in_one_undo_step() {
    let mut d = Doc::new(600, 400);
    paint(&mut d, IRect { x0: 100, y0: 100, x1: 120, y1: 110 }, INK); // inside the lasso
    paint(&mut d, IRect { x0: 400, y0: 300, x1: 405, y1: 305 }, INK); // outside it
    assert!(d.add_lasso(&[(90.0, 90.0), (130.0, 90.0), (130.0, 120.0), (90.0, 120.0)]));
    let before = d.flatten_rgb();
    let steps = d.undo.len();

    let l = d.lift().expect("something is selected");
    assert_eq!(l.bounds, IRect { x0: 90, y0: 90, x1: 130, y1: 120 });
    assert_eq!(l.what, Source::Lasso(1));
    assert_eq!(d.pixel_at(105, 105), 0, "lifted off the canvas");
    assert_eq!(d.pixel_at(402, 302), INK, "what is not selected stays");

    let xf = Xf::of_bounds(l.bounds).moved(200, 50);
    assert!(d.commit_lifted(l, xf));
    assert_eq!(d.undo.len(), steps + 1, "the whole session is one history step");
    assert_eq!(d.pixel_at(105, 105), 0);
    assert_eq!(d.pixel_at(305, 155), INK);
    assert_eq!(d.pixel_at(402, 302), INK);
    assert!(d.selection().contains(300, 150) && !d.selection().contains(100, 100));
    let after = d.flatten_rgb();

    assert!(d.undo());
    assert_eq!(d.flatten_rgb(), before);
    assert!(d.selection().contains(100, 100) && !d.selection().contains(300, 150));
    assert!(d.redo());
    assert_eq!(d.flatten_rgb(), after);
    assert!(d.selection().contains(300, 150));
}

#[test]
fn cancelling_a_lift_changes_nothing_and_keeps_redo() {
    let mut d = Doc::new(600, 400);
    let a = IRect { x0: 100, y0: 100, x1: 120, y1: 110 };
    paint(&mut d, a, INK);
    paint(&mut d, IRect { x0: 300, y0: 200, x1: 310, y1: 210 }, INK);
    assert!(d.undo()); // the second painting can be redone
    let (before, id) = (d.flatten_rgb(), d.state_id());

    let l = d.lift().expect("something is drawn");
    assert_eq!(l.bounds, a, "with no selection: the bounds of what is drawn");
    assert_eq!(l.what, Source::Layer);
    assert!(l.shapes.is_none());
    assert!(d.flatten_rgb().iter().all(|&b| b == 255), "everything is off the canvas");
    d.abort_stroke();

    assert_eq!(d.flatten_rgb(), before);
    assert_eq!(d.state_id(), id);
    assert!(d.redo(), "cancelling must not throw the redo history away");
    assert_eq!(d.pixel_at(305, 205), INK);
}

#[test]
fn lifting_a_whole_layer_spans_tiles_and_allocates_nothing_new() {
    let mut d = Doc::new(1000, 900);
    paint(&mut d, IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
    paint(&mut d, IRect { x0: 700, y0: 600, x1: 720, y1: 640 }, INK); // other tiles, incl. gutters
    d.end_stroke();
    let tiles_before = d.tiles.iter().flatten().count();
    let before = d.flatten_rgb();

    let l = d.lift().expect("something is drawn");
    assert_eq!(l.bounds, IRect { x0: 10, y0: 10, x1: 720, y1: 640 });
    let (w, _) = l.size();
    assert_eq!(l.pix[0], INK, "top-left corner of the drawing");
    assert_eq!(l.pix[(610 * w + 690) as usize], INK, "a pixel in a far tile");
    assert_eq!(l.pix[(300 * w + 300) as usize], 0, "blank paper between");
    assert_eq!(d.pixel_at(15, 15), 0, "lifted off the canvas");
    assert_eq!(d.pixel_at(710, 620), 0, "lifted off the canvas, far tile");
    assert_eq!(d.tiles.iter().flatten().count(), tiles_before, "blanking creates no tiles");

    d.abort_stroke();
    assert_eq!(d.flatten_rgb(), before, "cancelling restores everything");
}

#[test]
fn an_empty_canvas_has_nothing_to_lift() {
    let mut d = Doc::new(300, 200);
    assert!(matches!(d.lift(), Err(LiftError::Empty)));
    assert!(!d.in_stroke, "a failed lift opens nothing");
}

#[test]
fn scaling_up_repeats_pixels_and_mirroring_reverses_them() {
    let (a, b) = (pixel(10, 20, 30, 255), pixel(40, 50, 60, 255));
    let make = || {
        let mut d = Doc::new(300, 200);
        paint(&mut d, IRect { x0: 10, y0: 10, x1: 11, y1: 11 }, a);
        paint(&mut d, IRect { x0: 11, y0: 10, x1: 12, y1: 11 }, b);
        d
    };
    let big = Xf { l: 50, t: 20, r: 54, b: 22, flip_x: false, flip_y: false, rotation_mdeg: 0 }; // 2 x 1 -> 4 x 2

    let mut d = make();
    let l = d.lift().unwrap();
    assert!(d.commit_lifted(l, big));
    for y in 20..22 {
        let row: Vec<u32> = (50..54).map(|x| d.pixel_at(x, y)).collect();
        assert_eq!(row, vec![a, a, b, b], "row {y}");
    }
    assert_eq!(d.pixel_at(10, 10), 0, "the old place is empty");
    assert_eq!(d.pixel_at(54, 20), 0);

    let mut d = make();
    let l = d.lift().unwrap();
    assert!(d.commit_lifted(l, Xf { flip_x: true, ..big }));
    let row: Vec<u32> = (50..54).map(|x| d.pixel_at(x, 20)).collect();
    assert_eq!(row, vec![b, b, a, a]);
}

#[test]
fn select_all_scaled_down_selects_the_smaller_picture() {
    let mut d = Doc::new(300, 200);
    paint(&mut d, IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
    assert!(d.select_all());
    let l = d.lift().unwrap();
    assert_eq!((l.bounds, l.what), (IRect { x0: 0, y0: 0, x1: 300, y1: 200 }, Source::All));
    assert!(d.commit_lifted(l, Xf { l: 0, t: 0, r: 150, b: 100, flip_x: false, flip_y: false, rotation_mdeg: 0 }));
    // dest pixel x shows source column 2x + 1: the block (10..20) lands on x = 5..=9
    assert_eq!(d.pixel_at(5, 5), INK);
    assert_eq!(d.pixel_at(9, 9), INK);
    assert_eq!(d.pixel_at(4, 5), 0);
    assert_eq!(d.pixel_at(10, 5), 0);
    assert_eq!(d.pixel_at(15, 15), 0);
    assert!(d.selection().contains(149, 99) && !d.selection().contains(150, 50));
}

#[test]
fn a_picture_dragged_off_the_canvas_is_cut_off_and_undo_brings_it_back() {
    let mut d = Doc::new(300, 200);
    paint(&mut d, IRect { x0: 10, y0: 10, x1: 30, y1: 30 }, INK);
    let before = d.flatten_rgb();
    let l = d.lift().unwrap();
    let xf = Xf::of_bounds(l.bounds).moved(-20, 0); // half of it hangs over the left edge
    assert!(d.commit_lifted(l, xf));
    assert_eq!(d.pixel_at(0, 15), INK);
    assert_eq!(d.pixel_at(9, 15), INK);
    assert_eq!(d.pixel_at(10, 15), 0);
    assert!(d.undo());
    assert_eq!(d.flatten_rgb(), before);
}

#[test]
fn copy_then_paste_duplicates_and_undoes_in_one_step() {
    let mut d = Doc::new(300, 200);
    paint(&mut d, IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
    let l = d.lift().unwrap();
    let clip = l.to_clip();
    d.abort_stroke(); // a copy leaves the drawing alone
    assert_eq!(d.pixel_at(15, 15), INK);
    assert_eq!((clip.w, clip.h), (10, 10));
    assert_eq!((clip.x, clip.y), (10, 10), "it remembers where it was");

    let before = d.flatten_rgb();
    let steps = d.undo.len();
    let p = d.paste(&clip, 100, 50);
    assert_eq!(p.what, Source::Paste);
    assert_eq!(d.pixel_at(105, 55), 0, "nothing is drawn until it is applied");
    assert!(d.commit_lifted(p, Xf::of_bounds(IRect { x0: 100, y0: 50, x1: 110, y1: 60 })));
    assert_eq!(d.undo.len(), steps + 1);
    assert_eq!(d.pixel_at(15, 15), INK, "the original stays");
    assert_eq!(d.pixel_at(105, 55), INK);
    assert!(d.selection().contains(105, 55) && !d.selection().contains(15, 15));
    assert!(d.undo());
    assert_eq!(d.flatten_rgb(), before);
}

impl Doc {
    /// The layer's width, height and pixels.
    pub(crate) fn read_pixels(&self) -> (usize, usize, Vec<u32>) {
        let base = self.preview_base();
        let (w, h) = base.size();
        let mut px = vec![0xdead_beef; w * h]; // (every one must be overwritten)
        base.read_into(&mut px);
        (w, h, px)
    }

    /// What a preview must be the same edit as: the rows of `px` that differ, painted.
    fn write_pixels_open(&mut self, px: &[u32]) -> bool {
        let (w, _, own) = self.read_pixels();
        self.begin_stroke();
        for (y, (new, old)) in px.chunks(w).zip(own.chunks(w)).enumerate() {
            for (k, (new, old)) in new.chunks(TILE as usize).zip(old.chunks(TILE as usize)).enumerate() {
                if new != old {
                    self.write_row(y as i32, k as i32 * TILE, new);
                }
            }
        }
        px.len() == own.len()
    }
}

/// An effect preview put together off the UI thread (`PreviewBase::prepare` +
/// `show_prepared`) is the same edit as `write_pixels_open`: same pixels after each preview,
/// after a preview replaces another, after cancel, and through undo / redo. Partial edge
/// tiles, blank tiles that gain paint, painted tiles that go blank and a selection included.
#[test]
fn prepared_previews_match_writing_the_pixels() {
    for selected in [false, true] {
        let start = || {
            let mut d = Doc::new(600, 520);
            d.begin_stroke();
            d.fill_rect(IRect { x0: 10, y0: 10, x1: 240, y1: 200 }, INK);
            d.fill_rect(IRect { x0: 520, y0: 300, x1: 600, y1: 520 }, inku_core::pixel::pixel(9, 80, 200, 255));
            d.end_stroke();
            if selected {
                assert!(d.add_lasso(&[(100.0, 50.0), (560.0, 80.0), (590.0, 500.0), (60.0, 400.0)]));
            }
            d
        };
        let (w, h, original) = start().read_pixels();
        // Two "effects": one paints a band across blank and painted tiles, the other wipes
        // the bottom-right block and shifts colours elsewhere.
        let a: Vec<u32> = (0..w * h).map(|i| if (i / w) % 97 < 30 { 0xff00_80ff } else { original[i] }).collect();
        let b: Vec<u32> = (0..w * h)
            .map(|i| match (i % w, i / w) {
                (x, y) if x >= 500 && y >= 280 => 0,
                _ if original[i] != 0 => original[i] ^ 0x0000_ff00,
                _ => original[i],
            })
            .collect();

        let mut want = start();
        let mut got = start();
        let base = got.preview_base();
        for px in [&a, &b, &a] {
            want.abort_stroke();
            assert!(want.write_pixels_open(px));
            assert!(got.show_prepared(&base, base.prepare(px).unwrap()));
            assert_eq!(got.read_pixels().2, want.read_pixels().2, "preview (selection {selected})");
        }
        // Held (the effect bar's preview button): put aside, the original shows, and it comes
        // back unchanged, whichever way it was shown.
        let shown = got.read_pixels().2;
        for doc in [&mut got, &mut want] {
            let aside = doc.open_preview().unwrap();
            doc.abort_stroke();
            assert_eq!(doc.read_pixels().2, original);
            assert!(doc.open_preview().is_none(), "nothing open while held");
            let base = doc.preview_base();
            assert!(doc.show_prepared(&base, aside));
            assert_eq!(doc.read_pixels().2, shown, "back after the hold (selection {selected})");
        }
        // Cancel puts the layer back exactly.
        got.abort_stroke();
        assert_eq!(got.read_pixels().2, original);
        // Shown again after a cancel, then kept: one undo step, same as the old path.
        assert!(got.show_prepared(&base, base.prepare(&b).unwrap()));
        want.abort_stroke();
        assert!(want.write_pixels_open(&b));
        assert_eq!(got.end_stroke(), want.end_stroke());
        let kept = want.read_pixels().2;
        assert_eq!(got.read_pixels().2, kept);
        assert!(got.undo() && want.undo());
        assert_eq!(got.read_pixels().2, original);
        assert!(got.redo());
        assert_eq!(got.read_pixels().2, kept);
        // The layer has changed since the base was taken: refused, nothing touched.
        assert!(!got.show_prepared(&base, base.prepare(&a).unwrap()));
        assert_eq!(got.read_pixels().2, kept);
    }
}

/// A preview that leaves a tile as the base had it, after an earlier preview changed that
/// tile, and is then kept: the tile is no part of the edit (this used to end the stroke
/// with an empty touch rectangle, an overflow in debug builds).
#[test]
fn kept_preview_after_a_tile_went_back_to_the_base() {
    let start = || {
        let mut d = Doc::new(600, 300);
        d.begin_stroke();
        d.fill_rect(IRect { x0: 0, y0: 0, x1: 600, y1: 300 }, INK);
        d.end_stroke();
        d
    };
    let (w, h, original) = start().read_pixels();
    // `a` changes the left and right tiles, `b` only the left one.
    let a: Vec<u32> = (0..w * h).map(|i| if i % w < 50 || i % w > 550 { 0xff00_80ff } else { original[i] }).collect();
    let b: Vec<u32> = (0..w * h).map(|i| if i % w < 50 { 0xff00_80ff } else { original[i] }).collect();
    let mut want = start();
    assert!(want.write_pixels_open(&b));
    let mut got = start();
    let base = got.preview_base();
    assert!(got.show_prepared(&base, base.prepare(&a).unwrap()));
    assert!(got.show_prepared(&base, base.prepare(&b).unwrap()));
    assert_eq!(got.end_stroke(), want.end_stroke());
    assert_eq!(got.read_pixels().2, b);
    assert!(got.undo());
    assert_eq!(got.read_pixels().2, original);
    assert!(got.redo());
    assert_eq!(got.read_pixels().2, b);
}

/// Tiles of one colour share one allocation, and a tile left blank is dropped; neither
/// changes a pixel, and undo / redo bring back exactly what was there.
#[test]
fn one_colour_tiles_share_their_pixels_and_blank_ones_are_dropped() {
    let white = inku_core::pixel::pixel(255, 255, 255, 255);
    // 600 px: 2 x 2 whole tiles share, the edge tiles (part outside) have their own.
    let paper = Doc::white(600, 600);
    let whole = |d: &Doc, i: usize| d.tiles[i].as_ref().map(|t| t.pix.clone());
    let (a, b) = (whole(&paper, 0).unwrap(), whole(&paper, 4).unwrap());
    assert!(Arc::ptr_eq(&a, &b), "whole paper tiles share one allocation");
    assert!(!Arc::ptr_eq(&a, &whole(&paper, 2).unwrap()), "an edge tile has its own");
    assert_eq!(paper.pixel_at(599, 599), white);

    // Painting copies the shared tile first: the others keep the paper.
    let mut doc = Doc::white(600, 600);
    doc.begin_stroke();
    doc.fill_rect(IRect { x0: 10, y0: 10, x1: 20, y1: 20 }, INK);
    assert!(doc.end_stroke());
    assert_eq!(doc.pixel_at(10, 10), INK);
    assert_eq!(doc.pixel_at(300, 300), white);
    assert!(!Arc::ptr_eq(&whole(&doc, 0).unwrap(), &whole(&doc, 4).unwrap()));

    // A flat fill over a whole tile shares again (found in the background, taken in between
    // strokes); erasing it all drops it.
    let settle = |doc: &mut Doc, done: &dyn Fn(&Doc) -> bool| {
        let started = std::time::Instant::now();
        while !done(doc) {
            assert!(started.elapsed() < std::time::Duration::from_secs(10), "the background check never came back");
            std::thread::sleep(std::time::Duration::from_millis(1));
            doc.take_uniform();
        }
    };
    let mut doc = Doc::new(512, 512);
    doc.begin_stroke();
    doc.fill_rect(IRect { x0: 0, y0: 0, x1: 512, y1: 512 }, INK);
    assert!(doc.end_stroke());
    settle(&mut doc, &|d| Arc::ptr_eq(&whole(d, 0).unwrap(), &whole(d, 3).unwrap()));
    doc.begin_stroke();
    doc.fill_rect(IRect { x0: 0, y0: 0, x1: 256, y1: 256 }, 0u32);
    assert!(doc.end_stroke());
    settle(&mut doc, &|d| d.tiles[0].is_none());
    assert_eq!(doc.pixel_at(5, 5), 0);
    assert!(doc.undo());
    assert_eq!(doc.pixel_at(5, 5), INK, "undo brings the dropped tile back");
    assert!(!doc.changes().is_empty(), "and reports what it changed");
    assert!(doc.redo());
    settle(&mut doc, &|d| d.tiles[0].is_none());
    assert!(doc.undo() && doc.undo());
    settle(&mut doc, &|d| (0..4).all(|i| d.tiles[i].is_none()));

    // A tile painted again before the check comes back keeps its new pixels.
    let mut doc = Doc::new(256, 256);
    doc.begin_stroke();
    doc.fill_rect(IRect { x0: 0, y0: 0, x1: 256, y1: 256 }, INK);
    assert!(doc.end_stroke());
    doc.begin_stroke();
    doc.fill_rect(IRect { x0: 0, y0: 0, x1: 4, y1: 4 }, 0u32);
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert!(doc.end_stroke());
    doc.take_uniform();
    assert_eq!(doc.pixel_at(1, 1), 0);
    assert_eq!(doc.pixel_at(100, 100), INK);
}

/// Undo steps are packed in the background; undo and redo give back exactly the same pixels,
/// and the history then counts the packed size.
#[test]
fn undo_steps_are_packed_and_unpack_exactly() {
    // A drawn tile with a pattern (packs well), then a stroke over it.
    let mut doc = Doc::new(512, 512);
    doc.begin_stroke();
    for y in 0..512 {
        let row: Vec<u32> = (0..512).map(|x| inku_core::pixel::pixel((x / 7) as u8, (y / 5) as u8, 90, 255)).collect();
        doc.write_row(y, 0, &row);
    }
    assert!(doc.end_stroke());
    let before = doc.read_pixels();
    doc.begin_stroke();
    doc.fill_rect(IRect { x0: 0, y0: 0, x1: 400, y1: 400 }, INK);
    assert!(doc.end_stroke());
    let after = doc.read_pixels();
    let raw = doc.undo_bytes;
    // Wait for the background job (the first step painted blank tiles: nothing to pack).
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while doc.packed.lock().unwrap().len() < 4 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    doc.take_packed();
    assert!(doc.undo_bytes * 4 < raw, "packed history {} vs raw {raw}", doc.undo_bytes);
    assert!(doc.undo.iter().flat_map(|e| &e.patches).any(|p| matches!(p.data, Some(PatchPixels::Packed(_)))));
    assert!(doc.undo());
    assert_eq!(doc.read_pixels(), before, "undo unpacks exactly");
    assert!(!doc.changes().is_empty());
    assert!(doc.redo());
    assert_eq!(doc.read_pixels(), after, "redo too");
    assert!(doc.undo() && doc.undo());
    assert!(doc.read_pixels().2.iter().all(|&p| p == 0));
    assert!(doc.redo() && doc.redo());
    assert_eq!(doc.read_pixels(), after);
}

/// A step over the whole of a layer that is more than the history may take as it is, but not once
/// it is packed: the steps before it stay, also when the next one follows before that is done.
#[test]
fn a_step_over_a_whole_huge_layer_keeps_the_steps_before_it() {
    let (w, h) = (32 * TILE, 33 * TILE);
    const { assert!((32 * 33 * TILE * TILE * 4) as usize > MAX_UNDO_BYTES) };
    let mut doc = Doc::new(w, h);
    let dot = |doc: &mut Doc, at: i32| {
        doc.begin_stroke();
        doc.fill_rect(IRect { x0: at, y0: at, x1: at + 9, y1: at + 9 }, INK);
        assert!(doc.end_stroke());
    };
    doc.begin_stroke();
    for y in 0..h {
        let row: Vec<u32> = (0..w).map(|x| inku_core::pixel::pixel((x / 7) as u8, (y / 5) as u8, 90, 255)).collect();
        doc.write_row(y, 0, &row);
    }
    assert!(doc.end_stroke());
    dot(&mut doc, 100);
    dot(&mut doc, 200);
    let before = doc.pixel_at(205, 205);
    assert!(doc.recolor((255, 0, 0)));
    dot(&mut doc, 300); // (at once: the recolouring is not packed yet)
    assert_eq!(doc.undo.len(), 5);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
    while doc.packing.load(AtomicOrdering::Relaxed) > 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    dot(&mut doc, 400);
    assert_eq!(doc.undo.len(), 6);
    assert!(doc.undo_bytes < MAX_UNDO_BYTES / 4, "packed: {}", doc.undo_bytes);
    assert!(doc.undo() && doc.undo() && doc.undo());
    assert_eq!(doc.pixel_at(205, 205), before);
    assert!(doc.undo() && doc.undo() && doc.undo() && !doc.undo());
    assert!(!doc.history_trimmed());
}

/// Which pictures changed since `before` (their revisions, then their tiles' own).
fn changed_since(doc: &Doc, before: &[RenderMeta]) -> Vec<(bool, bool)> {
    doc.render.iter().zip(before).map(|(now, was)| (now.revision != was.revision, now.own != was.own)).collect()
}

/// `write_spans` (a brush readback, tile by tile) leaves the same pixels, the same undo step and
/// the same pictures marked changed as writing its rows one by one.
#[test]
fn spans_write_like_rows_one_by_one() {
    let (w, h) = (700, 600);
    let rect = IRect { x0: 37, y0: 20, x1: 650, y1: 590 };
    let bw = (rect.x1 - rect.x0) as usize;
    let px: Vec<u32> = (0..bw * (rect.y1 - rect.y0) as usize).map(|i| inku_core::pixel::pixel((i % 251) as u8, (i / 997) as u8, 40, 255)).collect();
    // Spans of every shape: empty rows, single pixels, across tile borders, past the rectangle.
    let spans: Vec<(i32, i32)> = (0..(rect.y1 - rect.y0))
        .map(|ry| match ry % 7 {
            0 => (0, 0),
            1 => (rect.x0 + ry, rect.x0 + ry + 1),
            2 => (rect.x0, rect.x1),
            3 => (250, 270),
            4 => (rect.x0 - 30, 300),
            5 => (600, rect.x1 + 40),
            _ => (rect.x0 + (ry * 13) % 500, rect.x0 + (ry * 13) % 500 + 90),
        })
        .collect();
    let base = |doc: &mut Doc| {
        doc.begin_stroke();
        doc.fill_rect(IRect { x0: 0, y0: 0, x1: 300, y1: 300 }, INK);
        assert!(doc.end_stroke());
    };
    let (mut by_rows, mut by_spans) = (Doc::new(w, h), Doc::new(w, h));
    base(&mut by_rows);
    base(&mut by_spans);
    let (rows_before, spans_before) = (by_rows.render.clone(), by_spans.render.clone());
    by_rows.begin_stroke();
    for (ry, &(xa, xb)) in spans.iter().enumerate() {
        let (xa, xb) = (xa.max(rect.x0), xb.min(rect.x1));
        if xa < xb {
            let from = ry * bw + (xa - rect.x0) as usize;
            by_rows.write_row(rect.y0 + ry as i32, xa, &px[from..from + (xb - xa) as usize]);
        }
    }
    by_spans.begin_stroke();
    let mut writes = by_spans.take_writes().unwrap();
    writes.write_spans(rect, &px, &spans);
    assert!(by_rows.end_stroke() && by_spans.put_writes(writes));
    assert_eq!(changed_since(&by_rows, &rows_before), changed_since(&by_spans, &spans_before));
    assert_eq!(by_rows.read_pixels(), by_spans.read_pixels());
    assert!(by_rows.undo() && by_spans.undo());
    assert_eq!(by_rows.read_pixels(), by_spans.read_pixels());
    assert!(by_rows.redo() && by_spans.redo());
    assert_eq!(by_rows.read_pixels(), by_spans.read_pixels());
}

/// A readback that covers whole tiles (written into fresh buffers, not copies) undoes and redoes
/// exactly, written here and elsewhere alike.
#[test]
fn whole_tile_writes_undo_exactly() {
    let rect = IRect { x0: 0, y0: 0, x1: 768, y1: 512 };
    let px: Vec<u32> = (0..768 * 512).map(|i| inku_core::pixel::pixel((i % 253) as u8, 7, (i / 3001) as u8, 255)).collect();
    for elsewhere in [false, true] {
        let mut doc = Doc::new(900, 600);
        doc.begin_stroke();
        doc.fill_rect(IRect { x0: 100, y0: 100, x1: 850, y1: 500 }, INK);
        assert!(doc.end_stroke());
        let before = doc.read_pixels();
        doc.begin_stroke();
        let spans = vec![(rect.x0, rect.x1); 512];
        if elsewhere {
            let mut writes = doc.take_writes().unwrap();
            writes.write_spans(rect, &px, &spans);
            assert!(doc.put_writes(writes));
        } else {
            doc.write_spans(rect, &px, &spans);
            assert!(doc.end_stroke());
        }
        let after = doc.read_pixels();
        assert_eq!(doc.pixel_at(300, 300), px[300 * 768 + 300]);
        assert_eq!(doc.pixel_at(800, 300), INK, "outside the write");
        assert!(doc.undo());
        assert_eq!(doc.read_pixels(), before);
        assert!(doc.redo());
        assert_eq!(doc.read_pixels(), after);
    }
}

/// The end of a stroke written elsewhere (`TileWrites`, on another thread, with its undo patches
/// worked out there) and put back gives the document, the pictures marked changed and the undo step that writing
/// it here does: over tiles the stroke touched before, untouched ones, blank ones, whole tiles, and
/// with a selection only what it selects.
#[test]
fn writes_made_elsewhere_end_the_stroke_like_writes_here() {
    let (w, h) = (900, 700);
    let rect = IRect { x0: 0, y0: 0, x1: 768, y1: 512 };
    let px: Vec<u32> = (0..768 * 512).map(|i| inku_core::pixel::pixel((i % 253) as u8, (i / 4099) as u8, 3, 255)).collect();
    let spans: Vec<(i32, i32)> = (0..512).map(|y| if y % 5 == 0 { (0, 0) } else { (y / 2, 768 - y / 3) }).collect();
    for lasso in [false, true] {
        let start = |doc: &mut Doc| {
            doc.begin_stroke();
            doc.fill_rect(IRect { x0: 100, y0: 100, x1: 850, y1: 650 }, INK);
            assert!(doc.end_stroke());
            if lasso {
                // (Whole tiles, cut ones, and tiles written but not selected.)
                doc.sel.add_polygon(&[(120.5, 40.0), (700.0, 90.0), (560.0, 400.0), (300.0, 330.0)]);
            }
            doc.begin_stroke();
            // Earlier in the stroke (written here, as mid-stroke readbacks are).
            doc.fill_rect(IRect { x0: 200, y0: 300, x1: 600, y1: 690 }, 0x8040_2010);
        };
        let (mut here, mut elsewhere) = (Doc::new(w, h), Doc::new(w, h));
        start(&mut here);
        start(&mut elsewhere);
        let (here_was, elsewhere_was) = (here.render.clone(), elsewhere.render.clone());
        here.write_spans(IRect { x0: 0, y0: 0, x1: 256, y1: 256 }, &px[..256 * 256], &[(0, 256); 256]);
        here.write_spans(rect, &px, &spans);
        let mut writes = elsewhere.take_writes().expect("in a stroke");
        let writes = std::thread::scope(|scope| scope.spawn(|| {
            writes.write_spans(IRect { x0: 0, y0: 0, x1: 256, y1: 256 }, &px[..256 * 256], &[(0, 256); 256]);
            writes.write_spans(rect, &px, &spans);
            writes.end_stroke();
            writes
        }).join().unwrap());
        assert!(here.end_stroke());
        assert!(elsewhere.put_writes(writes));
        assert_eq!(changed_since(&elsewhere, &elsewhere_was), changed_since(&here, &here_was));
        assert_eq!(elsewhere.read_pixels(), here.read_pixels());
        assert_eq!(elsewhere.undo_bytes, here.undo_bytes);
        for _ in 0..2 {
            assert!(here.undo() && elsewhere.undo());
            assert_eq!(elsewhere.read_pixels(), here.read_pixels());
        }
        for _ in 0..2 {
            assert!(here.redo() && elsewhere.redo());
            assert_eq!(elsewhere.read_pixels(), here.read_pixels());
        }
    }
}

/// A whole-layer edit makes whole-tile patches: they keep the tiles' own pixels (no copy) and
/// trade places with them on undo and redo. Back and forth, packed or not, every state comes
/// back exactly; a tile that is there but blank too.
#[test]
fn whole_tile_steps_undo_and_redo_exactly() {
    let mut d = Doc::new(4 * TILE, 2 * TILE);
    d.begin_stroke();
    d.fill_rect(IRect { x0: 0, y0: 0, x1: 3 * TILE, y1: 2 * TILE }, INK);
    d.fill_rect(IRect { x0: 10, y0: 20, x1: 300, y1: 200 }, u32::from_ne_bytes([10, 200, 30, 255]));
    assert!(d.end_stroke());
    // (A tile that exists but holds nothing: written, then cleared.)
    d.begin_stroke();
    d.fill_rect(IRect { x0: 3 * TILE, y0: 0, x1: 4 * TILE, y1: TILE }, INK);
    assert!(d.end_stroke());
    d.begin_stroke();
    d.fill_rect(IRect { x0: 3 * TILE, y0: 0, x1: 4 * TILE, y1: TILE }, 0);
    d.end_stroke();
    for recolour in [false, true] {
        let before = d.read_pixels();
        assert!(if recolour { d.recolor((9, 80, 200)) } else { d.invert_colors() });
        let edited = d.read_pixels();
        assert_ne!(before, edited);
        // An invert undoes itself: the history keeps no pixels for it.
        assert_eq!(d.undo.back().unwrap().bytes > 0, recolour);
        for round in 0..2 {
            assert!(d.undo());
            assert_eq!(d.read_pixels(), before, "undo, recolour {recolour}, round {round}");
            assert_eq!(d.redo.last().unwrap().bytes, 0, "either is done again from the pixels before it");
            assert!(d.redo());
            assert_eq!(d.read_pixels(), edited, "redo, recolour {recolour}, round {round}");
            // Let the background packing finish and take it in before the next round.
            while d.packing.load(AtomicOrdering::Relaxed) > 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            d.take_packed();
        }
    }
}

/// A tile's source revision stands for its pixels (`RenderMeta::own`): whatever is done to the
/// layers, undone, redone, previewed or copied, the same one at the same place of the grid never
/// means other pixels, and a step undone and redone brings back those it had.
#[test]
fn a_source_revision_always_means_the_same_pixels() {
    type Tiles = Vec<(u64, u64)>;
    let tiles = |s: &LayerStack| -> Vec<Tiles> {
        let hash = |t: &Option<Box<Tile>>| {
            use std::hash::{DefaultHasher, Hash, Hasher};
            let mut h = DefaultHasher::new();
            t.as_deref().map(|t| &t.pix).filter(|pix| pix.iter().any(|&p| p != 0)).hash(&mut h);
            h.finish()
        };
        s.layers.iter().map(|l| l.doc.tiles.iter().zip(&l.doc.render).map(|(t, m)| (m.own, hash(t))).collect()).collect()
    };
    let mut known = std::collections::HashMap::<(usize, u64), u64>::new();
    let mut check = |s: &LayerStack, what: &str| {
        for (idx, (own, pixels)) in tiles(s).iter().flat_map(|layer| layer.iter().copied().enumerate()) {
            assert_eq!(*known.entry((idx, own)).or_insert(pixels), pixels, "tile {idx} at {own} after {what}");
        }
    };
    let mut s = LayerStack::new(700, 600);
    let mut seed = 7u64;
    let mut pick = |n: u64| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    for turn in 0..600 {
        let layer = pick(s.layer_count().max(1) as u64) as usize;
        let what = match pick(16) {
            0..=3 => {
                let (x, y) = (pick(700) as i32, pick(600) as i32);
                let colour = [0, INK, 0x8040_2010, 0x20ff_ffff][pick(4) as usize]; // (the last: not premultiplied)
                s.ensure_layer();
                s.begin_stroke();
                s.fill_rect(IRect { x0: x, y0: y, x1: x + 20 + pick(500) as i32, y1: y + 20 + pick(400) as i32 }, colour);
                if pick(4) == 0 { s.abort_stroke(); "a stroke dropped" } else { s.end_stroke(); "a stroke" }
            }
            4 => { s.invert_layers(&[layer]); "an invert" }
            5 => { s.recolor_layers(&[layer], (200, 10, pick(256) as u8)); "a recolour" }
            6 if s.layer_count() < 5 => { s.duplicate_layer(layer); "a copy of a layer" }
            7 => { s.delete_layer(layer); "a layer deleted" }
            8 => { let _ = s.merge_down(layer); "a merge" }
            9 => { s.select_layer(layer); "another layer" }
            10 if s.layer_count() > 0 => {
                let base = s.preview_base();
                let (_, _, mut px) = s.read_pixels();
                px.iter_mut().skip(pick(9000) as usize).step_by(700).for_each(|p| *p = INK);
                assert!(s.show_prepared(&base, base.prepare(&px).unwrap()));
                check(&s, "a preview shown");
                if pick(2) == 0 { s.abort_stroke(); "a preview dropped" } else { s.end_stroke(); "a preview kept" }
            }
            11 | 12 => {
                let (now, undone) = (tiles(&s), s.undo());
                check(&s, "undo");
                if undone {
                    assert!(s.redo());
                    assert_eq!(tiles(&s), now, "undone and redone, turn {turn}");
                    s.undo();
                }
                "undo"
            }
            _ => { s.redo(); "redo" }
        };
        check(&s, what);
    }
}

/// Writes made elsewhere shown in the document while the stroke goes on (`show_writes`): the
/// document has them as they were when shown (later writes copy the tile first, never change
/// what it shows), and the stroke ends with the same pixels, pictures marked changed and undo step as written
/// here.
#[test]
fn writes_shown_mid_stroke_end_like_writes_here() {
    let (w, h) = (900, 700);
    let px: Vec<u32> = (0..768 * 512).map(|i| inku_core::pixel::pixel((i % 253) as u8, (i / 4099) as u8, 3, 255)).collect();
    let first = IRect { x0: 0, y0: 0, x1: 300, y1: 256 };
    let second = IRect { x0: 0, y0: 0, x1: 768, y1: 512 };
    let start = |doc: &mut Doc| {
        doc.begin_stroke();
        doc.fill_rect(IRect { x0: 100, y0: 100, x1: 850, y1: 650 }, INK);
        assert!(doc.end_stroke());
        doc.begin_stroke();
    };
    let (mut here, mut elsewhere) = (Doc::new(w, h), Doc::new(w, h));
    start(&mut here);
    start(&mut elsewhere);
    let (here_was, elsewhere_was) = (here.render.clone(), elsewhere.render.clone());
    let mut writes = elsewhere.take_writes().unwrap();
    here.write_spans(first, &px[..300 * 256], &[(0, 300); 256]);
    writes.write_spans(first, &px[..300 * 256], &[(0, 300); 256]);
    assert!(elsewhere.show_writes(&mut writes));
    assert!(!elsewhere.show_writes(&mut writes), "nothing new");
    let shown = here.read_pixels();
    assert_eq!(elsewhere.read_pixels(), shown);
    assert_eq!(changed_since(&elsewhere, &elsewhere_was), changed_since(&here, &here_was));
    here.write_spans(second, &px, &[(0, 768); 512]);
    writes.write_spans(second, &px, &[(0, 768); 512]);
    assert_eq!(elsewhere.read_pixels(), shown, "not shown yet: the document keeps what it had");
    let mut writes = std::thread::spawn(move || {
        writes.end_stroke();
        writes
    })
    .join()
    .unwrap();
    let _ = &mut writes;
    assert!(here.end_stroke());
    assert!(elsewhere.put_writes(writes));
    assert_eq!(elsewhere.read_pixels(), here.read_pixels());
    assert_eq!(changed_since(&elsewhere, &elsewhere_was), changed_since(&here, &here_was));
    assert_eq!(elsewhere.undo_bytes, here.undo_bytes);
    assert!(here.undo() && elsewhere.undo());
    assert_eq!(elsewhere.read_pixels(), here.read_pixels());
    assert!(here.redo() && elsewhere.redo());
    assert_eq!(elsewhere.read_pixels(), here.read_pixels());
}

/// A lasso lifted and put down again, moved and rotated, on a canvas big enough for every core:
/// each pixel is what the transform says, blended over what stayed.
#[test]
fn a_big_transform_matches_its_pixels_one_by_one() {
    let (w, h) = (1500, 1400);
    let at = |x: i32, y: i32| pixel((x % 251) as u8, (y % 241) as u8, 40, if (x / 40 + y / 60) % 3 == 0 { 0 } else { 255 });
    for turn in [0.0, 0.4] {
        let mut d = Doc::new(w, h);
        d.begin_stroke();
        for y in 0..h {
            let row: Vec<u32> = (0..w).map(|x| if at(x, y).to_ne_bytes()[3] == 0 { 0 } else { at(x, y) }).collect();
            d.write_row(y, 0, &row);
        }
        d.end_stroke();
        let before = d.read_pixels().2;
        assert!(d.add_lasso(&[(30.0, 20.0), (1450.0, 90.0), (1300.0, 1380.0), (700.0, 600.0), (60.0, 1300.0)]));
        let sel = d.sel.clone();
        let lifted = d.lift().ok().unwrap();
        let (b, (sw, sh)) = (lifted.bounds, lifted.size());
        let hole = d.read_pixels().2;
        for (i, (&was, &is)) in before.iter().zip(&hole).enumerate() {
            let (x, y) = (i as i32 % w, i as i32 / w);
            let inside = sel.contains(x, y);
            assert_eq!(is, if inside { 0 } else { was }, "hole at {x},{y}");
            if x >= b.x0 && x < b.x1 && y >= b.y0 && y < b.y1 {
                assert_eq!(lifted.pix[((y - b.y0) * sw + x - b.x0) as usize], if inside { was } else { 0 }, "lifted at {x},{y}");
            }
        }
        let xf = Xf::of_bounds(b).moved(37, -11).rotated_by(turn);
        let pix = lifted.pix.clone();
        let (sin, cos) = xf.rotation_sin_cos();
        assert!(d.commit_lifted(lifted, xf));
        for (i, (&under, &is)) in hole.iter().zip(&d.read_pixels().2).enumerate() {
            let (x, y) = (i as i32 % w, i as i32 / w);
            let from = xf.source_pixel_with_trig(sw, sh, x, y, sin, cos).map_or(0, |(sx, sy)| pix[(sy * sw + sx) as usize]);
            assert_eq!(is, crate::paint::over(from, under), "turned {turn}, at {x},{y}");
        }
        assert!(d.undo());
        assert!(d.read_pixels().2 == before, "undo");
    }
}

/// Every tile that says it is a map of what it was (`LayerStack::tile_map`) is exactly that:
/// after an invert or recolour, its undo and its redo. A stroke since takes the claim back.
#[test]
fn tiles_know_the_map_that_made_them() {
    let tiles = |s: &LayerStack| -> Vec<(u64, Option<Vec<u32>>)> {
        s.layers[0].doc.tiles.iter().zip(&s.layers[0].doc.render).map(|(t, m)| (m.own, t.as_ref().map(|t| t.pix.to_vec()))).collect()
    };
    // Whether every tile changed since `before` is claimed, each claim checked.
    let claimed = |s: &LayerStack, before: &[(u64, Option<Vec<u32>>)]| -> bool {
        let mut all = true;
        for (i, ((was_own, was), (own, now))) in before.iter().zip(tiles(s)).enumerate() {
            match s.tile_map(0, i) {
                Some((at, from, map)) if from == *was_own => {
                    assert_eq!(at, own);
                    let want: Vec<u32> = was.as_ref().unwrap().iter().map(|&v| map.apply(v)).collect();
                    assert!(now.as_ref() == Some(&want), "tile {i} is not {map:?} of what it was");
                }
                _ => all &= *was_own == own,
            }
        }
        all
    };
    for (odd, colour) in [(false, false), (false, true), (true, false)] {
        let mut s = LayerStack::new(1000, 700);
        s.begin_stroke();
        s.fill_rect(IRect { x0: 100, y0: 50, x1: 900, y1: 400 }, u32::from_ne_bytes([90, 20, 0, 90]));
        // (`odd`: a colour over its alpha. Inverting it twice does not give it back.)
        s.fill_rect(IRect { x0: 300, y0: 100, x1: 500, y1: 390 }, u32::from_ne_bytes([if odd { 255 } else { 7 }, 0, 5, 40]));
        s.end_stroke();
        let edit = |s: &mut LayerStack| if colour { s.recolor_layers(&[0], (10, 200, 77)) } else { s.invert_layers(&[0]) };
        let (first, maps) = (tiles(&s), s.layer_maps(0));
        assert!(edit(&mut s));
        assert!(claimed(&s, &first) && s.layer_maps(0) != maps);
        let edited = tiles(&s);
        assert!(s.undo());
        assert_eq!(claimed(&s, &edited), !colour && !odd, "undo (colour {colour}, odd {odd})");
        let undone = tiles(&s);
        assert!(s.redo());
        assert!(claimed(&s, &undone));
        s.begin_stroke();
        s.fill_rect(IRect { x0: 0, y0: 0, x1: 1000, y1: 700 }, INK);
        s.end_stroke();
        assert!((0..s.layers[0].doc.tiles.len()).all(|i| s.tile_map(0, i).is_none()));
    }
}
