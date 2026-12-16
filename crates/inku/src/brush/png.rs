//! Pictures written for a person to look at (the tests' `INKU_GOLDEN_PNG` and showcase output):
//! premultiplied pixels as a plain PNG, stored without compression. Tests only.

/// Write premultiplied RGBA bytes (`w` x `h`, rows packed) as a straight-alpha PNG at `path`.
pub(crate) fn write(path: impl AsRef<std::path::Path>, w: u32, h: u32, premultiplied: &[u8]) -> std::io::Result<()> {
    assert_eq!(premultiplied.len(), (w * h * 4) as usize);
    // Scanlines, each led by filter type 0 (none); colours back to straight alpha.
    let mut raw = Vec::with_capacity((w * 4 + 1) as usize * h as usize);
    for row in premultiplied.chunks_exact(w as usize * 4) {
        raw.push(0);
        for &[r, g, b, a] in row.as_chunks::<4>().0 {
            let straight = |c: u8| (c as u32 * 255 + a as u32 / 2).checked_div(a as u32).map_or(0, |v| v.min(255) as u8);
            raw.extend([straight(r), straight(g), straight(b), a]);
        }
    }
    // zlib stream of stored deflate blocks (at most 65535 bytes each), then Adler-32.
    let mut z = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        let len = block.len() as u16;
        z.push((i + 1 == blocks.len()) as u8);
        z.extend(len.to_le_bytes());
        z.extend((!len).to_le_bytes());
        z.extend_from_slice(block);
    }
    let (a, b) = raw.iter().fold((1u32, 0u32), |(a, b), &x| ((a + x as u32) % 65_521, (b + a + x as u32) % 65_521));
    z.extend(((b << 16) | a).to_be_bytes());

    let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut header = Vec::with_capacity(13);
    header.extend(w.to_be_bytes());
    header.extend(h.to_be_bytes());
    header.extend([8, 6, 0, 0, 0]); // 8 bits, RGBA, deflate, no filter method, no interlace
    chunk(&mut png, b"IHDR", &header);
    chunk(&mut png, b"IDAT", &z);
    chunk(&mut png, b"IEND", &[]);
    std::fs::write(path, png)
}

fn chunk(png: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    png.extend((data.len() as u32).to_be_bytes());
    png.extend(kind);
    png.extend(data);
    let crc = kind.iter().chain(data).fold(!0u32, |mut c, &byte| {
        c ^= byte as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
        c
    });
    png.extend((!crc).to_be_bytes());
}
