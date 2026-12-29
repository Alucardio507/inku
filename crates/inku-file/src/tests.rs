//! Tests of saving and opening: round trips, foreign files, damaged files, limits.

use super::*;
use inku_doc::{LayerExport, LayerStack};

fn rgba_buffer(w: u32, h: u32, data: Vec<u8>) -> PixelBuffer {
    PixelBuffer::from_u8(
        w,
        h,
        w as usize * 4,
        PixelLayout::Rgba8,
        AlphaMode::Straight,
        ColorSpace::Unspecified,
        data,
    ).expect("valid RGBA pixel buffer")
}

fn stack_of(w: i32, h: i32, layers: Vec<(&str, bool, Option<Vec<u8>>)>, active: usize) -> LayerStack {
    LayerStack::from_data(StackData {
        w,
        h,
        layers: layers
            .into_iter()
            .map(|(name, visible, px)| LayerData {
                name: name.into(),
                visible,
                locked: false,
                opacity: 1.0,
                pixels: match px {
                    Some(px) => data_from_pixels(w, h, 4, &px),
                    None => DocData::blank(w, h),
                },
            })
            .collect(),
        active,
    })
}

#[test]
fn boxes_are_found_and_foreign_ones_are_skipped() {
    let mut file = SIGNATURE.to_vec();
    push_box(&mut file, b"ftyp", b"jxl \0\0\0\0jxl ");
    push_box(&mut file, b"xml ", b"somebody else's box");
    push_box(&mut file, LAYERS_BOX, b"ours");
    assert_eq!(find_box(&file, LAYERS_BOX), Some(&b"ours"[..]));
    assert_eq!(find_box(&file, b"xml "), Some(&b"somebody else's box"[..]));
    assert_eq!(find_box(&file, b"nope"), None);
    assert_eq!(find_box(b"\xFF\x0Anot a container", LAYERS_BOX), None);
    file.truncate(file.len() - 2); // a cut-off file must not be read past its end
    assert_eq!(find_box(&file, LAYERS_BOX), None);
}

#[test]
fn malformed_box_lengths_never_wrap_or_slice_past_the_file() {
    let mut file = SIGNATURE.to_vec();
    file.extend_from_slice(&1u32.to_be_bytes());
    file.extend_from_slice(b"free");
    file.extend_from_slice(&u64::MAX.to_be_bytes());
    assert_eq!(find_box(&file, b"free"), None);

    let mut cut_off_extended = SIGNATURE.to_vec();
    cut_off_extended.extend_from_slice(&1u32.to_be_bytes());
    cut_off_extended.extend_from_slice(b"free");
    cut_off_extended.extend_from_slice(&[0, 0, 0]);
    assert_eq!(find_box(&cut_off_extended, b"free"), None);
}

#[test]
fn snapshot_validation_rejects_inconsistent_buffers_before_encoding() {
    let snap = Snapshot { w: 2, h: 2, composite: rgba_buffer(1, 1, vec![0; 4]), layers: Vec::new(), active: 0 };
    assert!(validate_snapshot(&snap).unwrap_err().contains("composite pixel buffer"));
    assert!(save_jxl(&std::env::temp_dir().join("ink-invalid-snapshot.jxl"), &snap).is_err());

    let invalid_layer = Snapshot {
        w: 1,
        h: 1,
        composite: rgba_buffer(1, 1, vec![0; 4]),
        layers: vec![LayerExport { name: "Bad".into(), visible: true, locked: false, opacity: f32::NAN, rgba: None }],
        active: 0,
    };
    assert!(validate_snapshot(&invalid_layer).unwrap_err().contains("invalid opacity"));
}

#[test]
fn temporary_save_files_are_unique_and_do_not_touch_the_target() {
    let dir = std::env::temp_dir().join(format!("ink-temp-test-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let target = dir.join("drawing.jxl");
    fs::write(&target, b"previous drawing").unwrap();

    let (first_path, first) = create_temp_file(&target).unwrap();
    let (second_path, second) = create_temp_file(&target).unwrap();
    drop(first);
    drop(second);

    assert_ne!(first_path, second_path);
    assert_eq!(fs::read(&target).unwrap(), b"previous drawing");
    assert!(first_path.exists() && second_path.exists());
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn empty_layers_cannot_contain_only_an_alpha_image() {
    let snap = Snapshot {
        w: 1,
        h: 1,
        composite: rgba_buffer(1, 1, vec![0; 4]),
        layers: vec![LayerExport { name: "Empty".into(), visible: true, locked: false, opacity: 1.0, rgba: None }],
        active: 0,
    };
    let payload = write_layers(&snap, &[Blobs { colours: Vec::new(), alpha: vec![1, 2, 3] }]);
    assert!(parse_layers(&payload).err().expect("orphan alpha image").contains("empty layer"));
}

#[test]
fn the_layer_list_rejects_an_out_of_range_active_layer() {
    let snap = Snapshot {
        w: 1,
        h: 1,
        composite: rgba_buffer(1, 1, vec![0; 4]),
        layers: vec![LayerExport { name: "Only layer".into(), visible: true, locked: false, opacity: 1.0, rgba: None }],
        active: 1,
    };
    let payload = write_layers(&snap, &[Blobs { colours: Vec::new(), alpha: Vec::new() }]);
    assert!(parse_layers(&payload).err().expect("invalid active index").contains("selected layer index"));
}

#[test]
fn the_layer_list_round_trips() {
    let snap = Snapshot {
        w: 5,
        h: 4,
        composite: rgba_buffer(5, 4, vec![0; 5 * 4 * 4]),
        layers: vec![
            LayerExport { name: "Sky ☁".into(), visible: true, locked: false, opacity: 1.0, rgba: None },
            LayerExport { name: "Ink".into(), visible: false, locked: true, opacity: 0.25, rgba: None },
        ],
        active: 1,
    };
    let payload = write_layers(
        &snap,
        &[Blobs { colours: Vec::new(), alpha: Vec::new() }, Blobs { colours: vec![1, 2, 3], alpha: vec![4, 5] }],
    );
    let (w, h, active, recs) = parse_layers(&payload).unwrap();
    assert_eq!((w, h, active, recs.len()), (5, 4, 1, 2));
    assert_eq!((recs[0].name.as_str(), recs[0].visible, recs[0].locked, recs[0].colours.len()), ("Sky ☁", true, false, 0));
    assert_eq!((recs[1].name.as_str(), recs[1].visible, recs[1].locked, recs[1].opacity), ("Ink", false, true, 0.25));
    assert_eq!((recs[1].colours, recs[1].alpha), (&[1u8, 2, 3][..], &[4u8, 5][..]));
    assert!(parse_layers(&payload[..payload.len() - 1]).is_err(), "a cut-off list is an error, not a panic");
    assert!(parse_layers(b"garbage").is_err());
}

#[test]
fn a_layered_drawing_survives_save_and_open() {
    let (w, h) = (300, 270);
    let stack = stack_of(
        w,
        h,
        vec![
            ("Paper", true, Some(noise(w as usize, h as usize, 1))),
            ("Empty", true, None),
            ("Sketch", false, Some(noise(w as usize, h as usize, 2))),
        ],
        2,
    );
    let snap = stack.snapshot_shared().prepare().unwrap();
    let path = std::env::temp_dir().join(format!("ink-test-{}.jxl", std::process::id()));
    save_jxl(&path, &snap).expect("save");

    let loaded = load_jxl(&path).expect("open");
    let flat = load_flat(&path).expect("open as one picture");
    let _ = fs::remove_file(&path);
    assert_eq!((flat.w, flat.h), (w as u32, h as u32));
    assert!(flat.rgba.as_chunks::<4>().0.iter().zip(over_white(snap.composite.data()).as_chunks::<3>().0).all(|(f, p)| f[..3] == p[..] && f[3] == 255));
    assert!(loaded.warning.is_none());
    let back = LayerStack::from_data(loaded.data);
    let again = back.snapshot_shared().prepare().unwrap();
    assert_eq!(again.layers.len(), 3);
    assert_eq!(again.active, 2);
    for (a, b) in snap.layers.iter().zip(&again.layers) {
        assert_eq!((&a.name, a.visible, a.locked, a.opacity), (&b.name, b.visible, b.locked, b.opacity));
        assert_eq!(a.rgba, b.rgba);
    }
    assert_eq!(snap.composite, again.composite);
}

#[test]
fn progress_runs_to_the_end_of_a_save_and_an_open() {
    let (w, h) = (96, 80);
    let stack = stack_of(
        w,
        h,
        vec![("Paper", true, Some(noise(w as usize, h as usize, 3))), ("Empty", true, None)],
        0,
    );
    let snap = stack.snapshot_shared().prepare().unwrap();
    let path = std::env::temp_dir().join(format!("ink-progress-test-{}.jxl", std::process::id()));
    let ticket = begin_save(&path);
    let saving = Progress::default();
    let bytes = save_jxl_generation(&ticket, &snap, &saving).expect("save");
    assert_eq!(bytes, fs::metadata(&path).expect("written").len());
    let (done, next, stage) = saving.read();
    assert!((done - 1.0).abs() < 1e-6 && (next - 1.0).abs() < 1e-6, "save ended at {done}/{next}");
    assert!(!stage.is_empty());

    let opening = Progress::default();
    load_jxl_with(&path, &opening).expect("open");
    let _ = fs::remove_file(&path);
    let (done, _, stage) = opening.read();
    assert!((done - DECODE_END).abs() < 1e-6, "open reached {done}");
    assert!(stage.starts_with("Decoding layer 2 of 2"), "{stage}");
}

#[test]
fn a_plain_jpeg_xl_image_opens_as_one_layer() {
    let (w, h) = (64u32, 48u32);
    let flat = over_white(&noise(w as usize, h as usize, 3));
    let bytes = encode_jxl(&flat, w, h, false).unwrap();
    let path = std::env::temp_dir().join(format!("ink-test-plain-{}.jxl", std::process::id()));
    fs::write(&path, bytes).unwrap();
    let loaded = load_jxl(&path).expect("open");
    let _ = fs::remove_file(&path);
    assert!(loaded.warning.is_none());
    let snap = LayerStack::from_data(loaded.data).snapshot_shared().prepare().unwrap();
    assert_eq!(snap.layers.len(), 1);
    let expected: Vec<u8> = flat.as_chunks::<3>().0.iter().flat_map(|c| [c[0], c[1], c[2], 255]).collect();
    assert_eq!(snap.composite.data(), expected);
}

/// A few bytes can claim any size: it is refused before memory is taken for it.
#[test]
fn an_image_that_claims_a_giant_size_is_refused_before_it_is_decoded() {
    // The start of a codestream, lowest bit first: not small, the height - 1 in 30 bits, as wide as high, all else usual.
    let side = 1u64 << 19;
    let bits = 0b110 | (side - 1) << 3 | 1 << 33 | 0b11 << 36;
    let mut bytes = vec![0xFF, 0x0A];
    bytes.extend_from_slice(&bits.to_le_bytes());
    bytes.extend_from_slice(&[0; 64]);
    for file in [bytes.clone(), assemble(bytes, &[]).unwrap()] {
        let error = decode_jxl(&file).err().expect("too large");
        assert!(error.contains("524288x524288 is not supported"), "{error}");
    }
    assert!(decode_jxl(&[0xFF, 0x0A]).is_err_and(|e| e.contains("cut short")));
}

fn assert_same_drawing(a: &Snapshot, b: &Snapshot) {
    assert_eq!(a.layers.len(), b.layers.len());
    for (x, y) in a.layers.iter().zip(&b.layers) {
        assert_eq!((&x.name, x.visible, x.locked, x.opacity), (&y.name, y.visible, y.locked, y.opacity));
        assert_eq!(x.rgba, y.rgba);
    }
    assert_eq!(a.composite, b.composite);
}

#[test]
fn saving_again_after_an_edit_and_after_an_open_round_trips() {
    let (w, h) = (130, 90);
    let layers = |edit: u32| vec![
        ("Paper", true, Some(over_white(&noise(w as usize, h as usize, 11)).as_chunks::<3>().0.iter().flat_map(|p| [p[0], p[1], p[2], 255]).collect())),
        ("Ink", true, Some(noise(w as usize, h as usize, 12))),
        ("Top", true, Some(noise(w as usize, h as usize, 13 + edit))),
    ];
    let first = stack_of(w, h, layers(0), 1).snapshot_shared().prepare().unwrap();
    let edited = stack_of(w, h, layers(1), 1).snapshot_shared().prepare().unwrap();
    let path = std::env::temp_dir().join(format!("ink-resave-test-{}.jxl", std::process::id()));
    save_jxl(&path, &first).expect("first save");
    save_jxl(&path, &edited).expect("save after an edit");
    save_jxl(&path, &edited).expect("save with nothing changed");
    let opened = load_jxl(&path).expect("open");
    assert_same_drawing(&edited, &LayerStack::from_data(opened.data).snapshot_shared().prepare().unwrap());
    save_jxl(&path, &first).expect("save right after an open");
    let opened = load_jxl(&path).expect("open again");
    let _ = fs::remove_file(&path);
    assert_same_drawing(&first, &LayerStack::from_data(opened.data).snapshot_shared().prepare().unwrap());
}

#[test]
fn wrong_cached_blobs_are_never_written() {
    let (w, h) = (70u32, 50u32);
    let snap = stack_of(w as i32, h as i32, vec![("Ink", true, Some(noise(w as usize, h as usize, 21)))], 0).snapshot_shared().prepare().unwrap();
    let other = stack_of(w as i32, h as i32, vec![("Ink", true, Some(noise(w as usize, h as usize, 22)))], 0).snapshot_shared().prepare().unwrap();
    let rgba = snap.layers[0].rgba.as_ref().unwrap().data();
    let (c, a) = split_layer(other.layers[0].rgba.as_ref().unwrap().data());
    let wrong = Blobs { colours: encode_jxl(&c, w, h, false).unwrap(), alpha: encode_jxl(&a.unwrap(), w, h, true).unwrap() };
    let wrong_picture = assemble(encode_jxl(&over_white(other.composite.data()), w, h, false).unwrap(), &[]).unwrap();
    let wrong_picture = wrong_picture[..wrong_picture.len() - 8].to_vec();
    let path = std::env::temp_dir().join(format!("ink-poison-test-{}.jxl", std::process::id()));
    // Saves run in parallel in tests and share the cache: poison it right before this one.
    let mut ok = false;
    for _ in 0..20 {
        remember_blobs(w, h, vec![(Some(fingerprint(rgba)), std::sync::Arc::new(Blobs { colours: wrong.colours.clone(), alpha: wrong.alpha.clone() }))],
            Some((fingerprint(&over_white(snap.composite.data())), wrong_picture.clone())));
        save_jxl(&path, &snap).expect("save");
        let opened = load_jxl(&path).expect("open");
        assert_same_drawing(&snap, &LayerStack::from_data(opened.data).snapshot_shared().prepare().unwrap());
        ok = true;
    }
    let _ = fs::remove_file(&path);
    assert!(ok);
}

#[test]
fn files_with_three_channel_alpha_still_open() {
    // Before alpha was stored as 1-channel grey it was grey RGB.
    let (w, h) = (60u32, 40u32);
    let snap = stack_of(w as i32, h as i32, vec![("Ink", true, Some(noise(w as usize, h as usize, 31)))], 0).snapshot_shared().prepare().unwrap();
    let (c, a) = split_layer(snap.layers[0].rgba.as_ref().unwrap().data());
    let a3: Vec<u8> = a.unwrap().iter().flat_map(|&v| [v, v, v]).collect();
    let blobs = [Blobs { colours: encode_jxl(&c, w, h, false).unwrap(), alpha: encode_jxl(&a3, w, h, false).unwrap() }];
    let picture = encode_jxl(&over_white(snap.composite.data()), w, h, false).unwrap();
    let bytes = assemble(picture, &write_layers(&snap, &blobs)).unwrap();
    let path = std::env::temp_dir().join(format!("ink-old-alpha-test-{}.jxl", std::process::id()));
    fs::write(&path, &bytes).unwrap();
    let opened = load_jxl(&path).expect("open");
    let _ = fs::remove_file(&path);
    assert!(opened.warning.is_none());
    assert_same_drawing(&snap, &LayerStack::from_data(opened.data).snapshot_shared().prepare().unwrap());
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
