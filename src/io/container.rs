//! The file's boxes: the JPEG XL container, the `inkl` box with the layers (records and
//! their blobs), building it and reading it back.

use super::*;

/// The 12 bytes every JPEG XL container starts with.
pub(super) const SIGNATURE: [u8; 12] = [0, 0, 0, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a];

/// Our box: the layers.
pub(super) const LAYERS_BOX: &[u8; 4] = b"inkl";

pub(super) const LAYERS_MAGIC: &[u8; 4] = b"INKL";

pub(super) const LAYERS_VERSION: u32 = 2;

/// Most layers a file may claim (a sanity limit against a damaged file).
pub(super) const MAX_LAYERS: usize = 4096;

pub(super) fn push_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    let total = 8 + payload.len() as u64;
    if total <= u32::MAX as u64 {
        out.extend_from_slice(&(total as u32).to_be_bytes());
        out.extend_from_slice(kind);
    } else {
        // Too big for the 32-bit size: size 1 says "the real size follows, in 64 bits".
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(kind);
        out.extend_from_slice(&(16 + payload.len() as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
}

/// The contents of the first box of type `kind`, if `bytes` is a container that has one.
pub(super) fn find_box<'a>(bytes: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    if !bytes.starts_with(&SIGNATURE) {
        return None;
    }
    let mut pos = SIGNATURE.len();
    while bytes.len().saturating_sub(pos) >= 8 {
        let size = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as u64;
        let ty = &bytes[pos + 4..pos + 8];
        let (header, total) = match size {
            0 => (8u64, (bytes.len() - pos) as u64), // runs to the end of the file
            1 => {
                if bytes.len().saturating_sub(pos) < 16 {
                    return None;
                }
                (16u64, u64::from_be_bytes(bytes[pos + 8..pos + 16].try_into().ok()?))
            }
            n => (8u64, n),
        };
        // A corrupt 64-bit box length must never wrap the end offset and reach a slice panic.
        let end = (pos as u64).checked_add(total)?;
        if total < header || end > bytes.len() as u64 {
            return None;
        }
        let start = pos.checked_add(usize::try_from(header).ok()?)?;
        let end = usize::try_from(end).ok()?;
        if ty == kind {
            return Some(&bytes[start..end]);
        }
        pos = end;
    }
    None
}

/// The picture's codestream with our layers box after it, as one container.
pub(super) fn assemble(picture: Vec<u8>, layers: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(picture.len() + layers.len() + 64);
    if picture.starts_with(&SIGNATURE) {
        out.extend_from_slice(&picture); // already a container: boxes may simply follow
    } else if picture.starts_with(&[0xFF, 0x0A]) {
        out.extend_from_slice(&SIGNATURE);
        push_box(&mut out, b"ftyp", b"jxl \0\0\0\0jxl ");
        push_box(&mut out, b"jxlc", &picture);
    } else {
        return Err("the JPEG XL encoder produced something unexpected".into());
    }
    push_box(&mut out, LAYERS_BOX, layers);
    Ok(out)
}

/// One layer as the box holds it. Both images are empty for an empty layer; `alpha` alone is
/// empty for a layer that is fully opaque.
pub(super) struct Record<'a> {
    pub(super) name: String,
    pub(super) visible: bool,
    pub(super) locked: bool,
    pub(super) opacity: f32,
    pub(super) colours: &'a [u8],
    pub(super) alpha: &'a [u8],
}

pub(super) struct Reader<'a> {
    pub(super) b: &'a [u8],
}

impl<'a> Reader<'a> {
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.b.len() {
            return Err("the layer data is cut short".into());
        }
        let (head, rest) = self.b.split_at(n);
        self.b = rest;
        Ok(head)
    }
    pub(super) fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    pub(super) fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().map_err(|_| "bad layer data")?))
    }
    pub(super) fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().map_err(|_| "bad layer data")?))
    }
    pub(super) fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().map_err(|_| "bad layer data")?))
    }
    /// A length (u64) and that many bytes.
    pub(super) fn blob(&mut self) -> Result<&'a [u8], String> {
        let len = usize::try_from(self.u64()?).map_err(|_| "the layer data is too large")?;
        self.take(len)
    }
}

/// Layout (little endian): "INKL", version, width, height, layer count, selected layer, then per
/// layer: flags (1 = visible, 2 = locked), opacity (f32), name length (u16) and name (UTF-8),
/// then the colour image and the alpha image, each a length (u64) and a JPEG XL file.
pub(super) fn write_layers<S: SaveInput, B: std::borrow::Borrow<Blobs>>(snap: &S, blobs: &[B]) -> Vec<u8> {
    let (w, h) = snap.size();
    let mut out = Vec::new();
    out.extend_from_slice(LAYERS_MAGIC);
    for v in [LAYERS_VERSION, w, h, snap.layer_count() as u32, snap.active() as u32] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for (i, b) in blobs.iter().enumerate() {
        let b: &Blobs = b.borrow();
        let (name, visible, locked, opacity) = snap.layer_props(i);
        out.push(visible as u8 | (locked as u8) << 1);
        out.extend_from_slice(&opacity.to_le_bytes());
        let name: String = name.chars().take(48).collect(); // (48 characters is the most the app allows)
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        for blob in [&b.colours, &b.alpha] {
            out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
            out.extend_from_slice(blob);
        }
    }
    out
}

/// (width, height, selected layer, layers)
pub(super) type Parsed<'a> = (u32, u32, usize, Vec<Record<'a>>);

pub(super) fn parse_layers(payload: &[u8]) -> Result<Parsed<'_>, String> {
    let mut r = Reader { b: payload };
    if r.take(4)? != LAYERS_MAGIC {
        return Err("not a layer list".into());
    }
    let version = r.u32()?;
    if version != LAYERS_VERSION {
        return Err(format!("the layers were saved in an unknown format ({version})"));
    }
    let (w, h, count, active) = (r.u32()?, r.u32()?, r.u32()? as usize, r.u32()? as usize);
    if w == 0 || h == 0 || w > MAX_DIM || h > MAX_DIM {
        return Err(format!("image size {w}x{h} is not supported (maximum {MAX_DIM}x{MAX_DIM})"));
    }
    if count > MAX_LAYERS {
        return Err(format!("too many layers ({count})"));
    }
    if (count == 0 && active != 0) || (count > 0 && active >= count) {
        return Err("the selected layer index is outside the layer list".into());
    }
    let mut layers = Vec::with_capacity(count);
    for _ in 0..count {
        let flags = r.u8()?;
        if flags & !0b11 != 0 {
            return Err("a layer contains unknown flag bits".into());
        }
        let opacity = f32::from_le_bytes(r.u32()?.to_le_bytes());
        if !opacity.is_finite() || !(0.0..=1.0).contains(&opacity) {
            return Err("a layer has an invalid opacity".into());
        }
        let name_len = r.u16()? as usize;
        let name = String::from_utf8_lossy(r.take(name_len)?).into_owned();
        let colours = r.blob()?;
        let alpha = r.blob()?;
        if colours.is_empty() && !alpha.is_empty() {
            return Err("an empty layer cannot contain an alpha image".into());
        }
        layers.push(Record { name, visible: flags & 1 != 0, locked: flags & 2 != 0, opacity, colours, alpha });
    }
    if !r.b.is_empty() {
        return Err("the layer data contains unexpected trailing bytes".into());
    }
    Ok((w, h, active, layers))
}
