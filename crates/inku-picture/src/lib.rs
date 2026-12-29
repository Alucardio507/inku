//! Picture files as textures to show, whole (`load`) or small (`thumbnail`), or as a drawing to go on with
//! (`load_drawing`), and only their `shape`. All take their time and are for worker threads.
//!
//! A file is read as what its first bytes say it is: pictures saved from the web often have the wrong
//! ending. JPEG XL goes through `inku_file`, WebP through `image-webp`, HEIC and AVIF through libheif, the rest
//! (PNG, JPEG, GIF, BMP, TIFF...) through gdk-pixbuf, turned upright as the camera noted it.

use gtk4 as gtk;
use gtk::gdk_pixbuf::{Colorspace, Pixbuf, PixbufLoader};
use gtk::{gdk, glib, prelude::*};
use inku_doc::{LayerData, StackData};
use inku_file::{Loaded, Progress, MAX_DIM};
use libheif_rs::{ColorSpace, HeifContext, ImageHandle, LibHeif, RgbChroma};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::sync::{Condvar, Mutex, PoisonError};

/// Endings of the files worth trying.
pub const ENDINGS: [&str; 14] = ["jxl", "png", "jpg", "jpeg", "jpe", "jfif", "webp", "heic", "heif", "avif", "gif", "bmp", "tif", "tiff"];
/// The most pixels a picture may have, as in a drawing (a 16384 x 16384 square, 1 GB).
const MAX_PIXELS: u64 = 16384 * 16384;

/// Bytes of pixels thumbnails are made from at once, about: many giants together would fill the memory.
const AT_ONCE: u64 = 1 << 30;
static DECODING: (Mutex<u64>, Condvar) = (Mutex::new(0), Condvar::new());

/// Room for the pixels of one picture, until it is dropped.
struct Room(u64);

impl Room {
    /// Waits until there is some; a picture larger than all of it is made alone.
    fn wait(w: u32, h: u32) -> Room {
        let need = w as u64 * h as u64 * 4;
        let used = DECODING.0.lock().unwrap_or_else(PoisonError::into_inner);
        let mut used = DECODING.1.wait_while(used, |used| *used > 0 && *used + need > AT_ONCE).unwrap_or_else(PoisonError::into_inner);
        *used += need;
        Room(need)
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        *DECODING.0.lock().unwrap_or_else(PoisonError::into_inner) -= self.0;
        DECODING.1.notify_all();
    }
}

/// Does this file's name say it is a picture we can read?
pub fn is_picture(path: &Path) -> bool {
    path.extension().and_then(|x| x.to_str()).is_some_and(|x| ENDINGS.iter().any(|e| x.eq_ignore_ascii_case(e)))
}

/// The whole picture.
pub fn load(path: &Path) -> Result<gdk::Texture, String> {
    read(path, None).map(|p| texture(&p))
}

/// One size of a thumbnail: opaque R, G, B, 255, rows packed (the bytes the GPU takes as they are).
pub struct Small {
    pub w: u32,
    pub h: u32,
    pub pixels: Vec<u8>,
}

impl Small {
    pub fn texture(self) -> gdk::Texture {
        let (w, h) = (self.w as i32, self.h as i32);
        gdk::MemoryTexture::new(w, h, gdk::MemoryFormat::R8g8b8x8, &glib::Bytes::from_owned(self.pixels), self.w as usize * 4).upcast()
    }
}

/// The picture fitted into a square of `side` pixels (never enlarged), on white where it is see-through; then
/// the same at half that size, a quarter..., to show it smaller still without false patterns.
pub fn thumbnail(path: &Path, side: i32) -> Result<Vec<Small>, String> {
    let mut p = read(path, Some(side))?;
    let small = |p: &Pixbuf, k: f64| {
        let to = |n: i32| ((n as f64 * k).round() as i32).max(1);
        p.scale_simple(to(p.width()), to(p.height()), gtk::gdk_pixbuf::InterpType::Bilinear).ok_or("not enough memory for its thumbnail")
    };
    let k = side as f64 / p.width().max(p.height()) as f64;
    if k < 1.0 {
        p = small(&p, k)?;
    }
    let mut sizes = vec![opaque(&p)];
    while p.width().max(p.height()) > 32 {
        p = small(&p, 0.5)?;
        sizes.push(opaque(&p));
    }
    Ok(sizes)
}

/// The picture's width / height, from the start of its file.
pub fn shape(path: &Path) -> Result<f32, String> {
    let head = head(path)?;
    if is_jxl(&head) {
        return inku_file::size(path).map(|(w, h)| w as f32 / h as f32);
    }
    let mut file = File::open(path).map_err(|e| format!("cannot open the file: {e}"))?;
    if head.starts_with(b"\x89PNG") {
        // (It is there at once; the decoder says it only with the first rows.)
        let mut start = [0; 24];
        file.read_exact(&mut start).map_err(|e| format!("cannot read the file: {e}"))?;
        let [w, h] = [16, 20].map(|i| u32::from_be_bytes([start[i], start[i + 1], start[i + 2], start[i + 3]]));
        return check_size(w, h).map(|()| w as f32 / h as f32);
    }
    if head.starts_with(b"RIFF") && head.ends_with(b"WEBP") {
        let decoder = image_webp::WebPDecoder::new(BufReader::new(file)).map_err(|e| format!("not a readable WebP picture: {e}"))?;
        let (w, h) = decoder.dimensions();
        return check_size(w, h).map(|()| w as f32 / h as f32);
    }
    if is_heif(&head) {
        return heif(path, |p| Ok(p.width() as f32 / p.height() as f32));
    }
    // Read until the size is known, and for a photo whether it lies on its side (known with its first pixels).
    let loader = PixbufLoader::new();
    let size = std::rc::Rc::new(std::cell::Cell::new((0, 0)));
    let found = size.clone();
    loader.connect_size_prepared(move |loader, w, h| {
        found.set((w, h));
        let k = 64.0 / w.max(h).max(64) as f64; // (no need for its pixels)
        loader.set_size(((w as f64 * k) as i32).max(1), ((h as f64 * k) as i32).max(1));
    });
    let (photo, mut part) = (head.starts_with(b"\xff\xd8"), vec![0; 1 << 16]);
    while size.get() == (0, 0) || (photo && loader.pixbuf().is_none()) {
        let n = file.read(&mut part).map_err(|e| format!("cannot read the file: {e}"))?;
        if n == 0 || loader.write(&part[..n]).is_err() {
            break;
        }
    }
    let _ = loader.close(); // (an error: it has not had the whole file)
    let (w, h) = size.get();
    check_size(w.max(0) as u32, h.max(0) as u32)?;
    let turned = loader.pixbuf().and_then(|p| p.option("orientation")).is_some_and(|o| matches!(o.as_str(), "5" | "6" | "7" | "8"));
    Ok(if turned { h as f32 / w as f32 } else { w as f32 / h as f32 })
}

/// The file as a drawing: a JPEG XL file with the layers it has, any other picture as one layer.
/// `progress` as in `inku_file::load_jxl_with`.
pub fn load_drawing(path: &Path, progress: &Progress) -> Result<Loaded, String> {
    if is_jxl(&head(path)?) {
        return inku_file::load_jxl_with(path, progress);
    }
    let started = std::time::Instant::now();
    progress.step(0.95, "Reading the picture");
    let p = read(path, None)?;
    let (w, h) = (p.width(), p.height());
    // (It could be shown, but never saved.)
    if w.max(h) as u32 > MAX_DIM {
        return Err(format!("the picture is {w} x {h} pixels; a drawing has at most {MAX_DIM} each way"));
    }
    let (row, stride) = (w as usize * p.n_channels() as usize, p.rowstride() as usize);
    let bytes = p.read_pixel_bytes();
    let packed: Vec<u8>;
    let pixels = if row == stride {
        &bytes[..row * h as usize]
    } else {
        packed = bytes.chunks(stride).flat_map(|r| &r[..row]).copied().collect();
        &packed
    };
    let pixels = inku_doc::data_from_pixels(w, h, p.n_channels() as usize, pixels);
    let layer = LayerData { name: "Layer 1".into(), visible: true, locked: false, opacity: 1.0, pixels };
    progress.reach(0.95);
    inku_diag::log::timed("open: read + decode a picture > 2 s", started, 2000.0);
    Ok(Loaded { data: StackData { w, h, layers: vec![layer], active: 0 }, warning: None })
}

/// The file's first bytes, which say what it is.
fn head(path: &Path) -> Result<Vec<u8>, String> {
    let mut head = Vec::new();
    let file = File::open(path).map_err(|e| format!("cannot open the file: {e}"))?;
    file.take(12).read_to_end(&mut head).map_err(|e| format!("cannot read the file: {e}"))?;
    Ok(head)
}

fn is_jxl(head: &[u8]) -> bool {
    head.starts_with(&[0xff, 0x0a]) || head.starts_with(b"\0\0\0\x0cJXL ")
}

/// HEIC, AVIF and their like: the box at the start of the file says which.
fn is_heif(head: &[u8]) -> bool {
    let kind = head.get(8..12).filter(|_| &head[4..8] == b"ftyp");
    kind.is_some_and(|k| [b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1", b"avif", b"avis"].iter().any(|b| k == *b))
}

/// `f` of the main picture of a HEIC or AVIF file, not decoded yet. (Its size and pixels are upright.) Only in
/// there is it valid: libheif goes on reading the file's bytes, which are let go after.
fn heif<T>(path: &Path, f: impl FnOnce(ImageHandle) -> Result<T, String>) -> Result<T, String> {
    let file = std::fs::read(path).map_err(|e| format!("cannot read the file: {e}"))?;
    let fail = |e| format!("not a readable HEIC or AVIF picture: {e}");
    let context = HeifContext::read_from_bytes(&file).map_err(fail)?;
    let picture = context.primary_image_handle().map_err(fail)?;
    check_size(picture.width(), picture.height())?;
    f(picture)
}

/// Its pixels; with `side`, those of the small copy cameras put into the file, if that is large enough.
fn heif_pixels(whole: ImageHandle, side: Option<i32>) -> Result<Pixbuf, String> {
    let mut ids = vec![0; whole.number_of_thumbnails()];
    whole.thumbnail_ids(&mut ids);
    let shape = |p: &ImageHandle| p.width() as f32 / p.height() as f32;
    let copy = side.and_then(|side| {
        let copies = ids.iter().filter_map(|&id| whole.thumbnail(id).ok());
        copies.filter(|c| c.width().max(c.height()) >= side as u32 && (shape(c) / shape(&whole) - 1.0).abs() < 0.02).min_by_key(|c| c.width())
    });
    let picture = copy.unwrap_or(whole);
    let _room = side.map(|_| Room::wait(picture.width(), picture.height()));
    let alpha = picture.has_alpha_channel();
    let kind = ColorSpace::Rgb(if alpha { RgbChroma::Rgba } else { RgbChroma::Rgb });
    let decoded = LibHeif::new().decode(&picture, kind, None).map_err(|e| format!("not a readable HEIC or AVIF picture: {e}"))?;
    let planes = decoded.planes();
    let plane = planes.interleaved.ok_or("a HEIC or AVIF picture without colours")?;
    let row = plane.width as usize * if alpha { 4 } else { 3 };
    let pixels = plane.data.chunks(plane.stride).take(plane.height as usize).flat_map(|r| &r[..row]).copied().collect();
    Ok(pixbuf(pixels, plane.width, plane.height, alpha))
}

/// The picture's pixels; with `side`, already about that small where the format can (a JPEG then
/// decodes many times faster).
fn read(path: &Path, side: Option<i32>) -> Result<Pixbuf, String> {
    let head = head(path)?;
    if is_jxl(&head) {
        let (w, h) = inku_file::size(path)?;
        let _room = side.map(|_| Room::wait(w, h));
        let f = inku_file::load_flat(path)?;
        return Ok(pixbuf(f.rgba, f.w, f.h, true));
    }
    if head.starts_with(b"RIFF") && head.ends_with(b"WEBP") {
        return webp(path, side);
    }
    if is_heif(&head) {
        return heif(path, |picture| heif_pixels(picture, side));
    }
    let (_, w, h) = Pixbuf::file_info(path).ok_or("not a picture inku can read")?;
    check_size(w as u32, h as u32)?;
    // (A JPEG is decoded small.)
    let _room = side.filter(|_| !head.starts_with(b"\xff\xd8")).map(|_| Room::wait(w as u32, h as u32));
    if head.starts_with(b"GIF8") {
        return gif(path);
    }
    let read = match side {
        Some(side) if w.max(h) > side => Pixbuf::from_file_at_scale(path, side, side, true),
        _ => Pixbuf::from_file(path),
    };
    let p = read.map_err(|e| e.message().to_string())?;
    Ok(p.apply_embedded_orientation().unwrap_or(p))
}

/// A GIF picture's first frame. Only that is given to the decoder: an animation takes long, and one with a
/// fault in a later frame would not be read at all.
fn gif(path: &Path) -> Result<Pixbuf, String> {
    let mut file = std::fs::read(path).map_err(|e| format!("cannot read the file: {e}"))?;
    if let Some(end) = gif_first_frame(&file) {
        file.truncate(end);
        file.push(0x3b); // (the end of a GIF file)
    }
    let loader = PixbufLoader::new();
    let read = loader.write(&file);
    let read = loader.close().and(read);
    // (With a fault in this frame too, what there is of it.)
    loader.pixbuf().ok_or_else(|| read.err().map_or("an empty GIF picture".into(), |e| e.message().to_string()))
}

/// Where a GIF file's first frame ends.
fn gif_first_frame(file: &[u8]) -> Option<usize> {
    let colours = |flags: u8| if flags & 0x80 != 0 { 3 << ((flags & 7) + 1) } else { 0 };
    let mut at = 13 + colours(*file.get(10)?);
    loop {
        let frame = match file.get(at)? {
            0x21 => false, // an extension: its kind, then blocks
            0x2c => true,  // a frame: its place, its colours, the code size, then blocks
            _ => return None,
        };
        at += if frame { 11 + colours(*file.get(at + 9)?) } else { 2 };
        loop {
            let block = *file.get(at)? as usize;
            at += 1 + block;
            if block == 0 {
                break;
            }
        }
        if frame {
            return (at <= file.len()).then_some(at);
        }
    }
}

/// A WebP picture (of an animation, its first frame).
fn webp(path: &Path, side: Option<i32>) -> Result<Pixbuf, String> {
    let fail = |e: image_webp::DecodingError| format!("not a readable WebP picture: {e}");
    let file = File::open(path).map_err(|e| format!("cannot open the file: {e}"))?;
    let mut decoder = image_webp::WebPDecoder::new(BufReader::new(file)).map_err(fail)?;
    let (w, h) = decoder.dimensions();
    check_size(w, h)?;
    let _room = side.map(|_| Room::wait(w, h));
    let mut pixels = vec![0; decoder.output_buffer_size().ok_or("the picture is too large")?];
    decoder.read_image(&mut pixels).map_err(fail)?;
    Ok(pixbuf(pixels, w, h, decoder.has_alpha()))
}

fn check_size(w: u32, h: u32) -> Result<(), String> {
    if w == 0 || h == 0 || w as u64 * h as u64 > MAX_PIXELS {
        return Err(format!("a picture of {w} x {h} pixels cannot be shown"));
    }
    Ok(())
}

/// Straight RGB(A) bytes, rows packed.
fn pixbuf(pixels: Vec<u8>, w: u32, h: u32, alpha: bool) -> Pixbuf {
    let stride = w as i32 * if alpha { 4 } else { 3 };
    Pixbuf::from_bytes(&glib::Bytes::from_owned(pixels), Colorspace::Rgb, alpha, 8, w as i32, h as i32, stride)
}

fn texture(p: &Pixbuf) -> gdk::Texture {
    let format = if p.has_alpha() { gdk::MemoryFormat::R8g8b8a8 } else { gdk::MemoryFormat::R8g8b8 };
    gdk::MemoryTexture::new(p.width(), p.height(), format, &p.read_pixel_bytes(), p.rowstride() as usize).upcast()
}

/// On white.
fn opaque(p: &Pixbuf) -> Small {
    let (w, n, bytes) = (p.width() as usize, p.n_channels() as usize, p.read_pixel_bytes());
    let mut out = Vec::with_capacity(w * p.height() as usize * 4);
    for row in bytes.chunks(p.rowstride() as usize) {
        for c in row[..w * n].chunks_exact(n) {
            let on_white = |v: u8| if n == 4 { 255 - ((255 - v as u32) * c[3] as u32 / 255) as u8 } else { v };
            out.extend_from_slice(&[on_white(c[0]), on_white(c[1]), on_white(c[2]), 255]);
        }
    }
    Small { w: w as u32, h: p.height() as u32, pixels: out }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inku_core::testing::Folder;

    /// 40 x 20: left half red, right half blue.
    fn halves() -> Pixbuf {
        let pixels = (0..20 * 40).flat_map(|i| if i % 40 < 20 { [255, 0, 0] } else { [0, 0, 255] }).collect();
        pixbuf(pixels, 40, 20, false)
    }

    /// The texture's pixel, as red / blue / neither.
    fn colour(t: &gdk::Texture, x: usize, y: usize) -> &'static str {
        let mut down = gdk::TextureDownloader::new(t);
        down.set_format(gdk::MemoryFormat::R8g8b8a8);
        let (bytes, stride) = down.download_bytes();
        match &bytes[y * stride + x * 4..][..3] {
            [200..=255, _, 0..60] => "red",
            [0..60, _, 200..=255] => "blue",
            _ => "neither",
        }
    }

    #[test]
    fn a_png_is_read_whole_and_small_whatever_its_name() {
        let folder = Folder::new("png");
        let path = folder.0.join("really a png.jpg");
        halves().savev(&path, "png", &[]).unwrap();
        let whole = load(&path).unwrap();
        assert_eq!((whole.width(), whole.height()), (40, 20));
        assert_eq!((colour(&whole, 1, 1), colour(&whole, 38, 18)), ("red", "blue"));
        let small = thumbnail(&path, 10).unwrap().remove(0).texture();
        assert_eq!((small.width(), small.height()), (10, 5));
        let sizes: Vec<_> = thumbnail(&path, 100).unwrap().into_iter().map(Small::texture).map(|t| (t.width(), t.height(), colour(&t, 1, 1))).collect();
        assert_eq!(sizes, [(40, 20, "red"), (20, 10, "red")], "never enlarged, and half as large");
        assert_eq!(shape(&path), Ok(2.0));
    }

    #[test]
    fn giants_are_decoded_one_after_the_other() {
        let first = Room::wait(16384, 16000);
        let (say, said) = std::sync::mpsc::channel();
        let second = std::thread::spawn(move || {
            let _room = Room::wait(16384, 16384);
            say.send(()).unwrap();
        });
        assert!(said.recv_timeout(std::time::Duration::from_millis(50)).is_err(), "it waits");
        drop(first);
        assert!(said.recv_timeout(std::time::Duration::from_secs(20)).is_ok(), "and has its turn");
        second.join().unwrap();
    }

    /// A phone's portrait photo is stored lying down, with a note to turn it.
    #[test]
    fn a_turned_photo_stands_upright_whole_and_small() {
        let folder = Folder::new("turned");
        let path = folder.0.join("photo.jpg");
        halves().savev(&path, "jpeg", &[("quality", "100")]).unwrap();
        // An Exif block with only the orientation: 6, "turn it a quarter clockwise".
        let mut exif = b"\xff\xe1\x00\x22Exif\0\0MM\0*\0\0\0\x08\0\x01\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0".to_vec();
        let jpeg = std::fs::read(&path).unwrap();
        let mut file = jpeg[..2].to_vec();
        file.append(&mut exif);
        file.extend_from_slice(&jpeg[2..]);
        std::fs::write(&path, file).unwrap();
        for (t, k) in [(load(&path).unwrap(), 1), (thumbnail(&path, 20).unwrap().remove(0).texture(), 2)] {
            assert_eq!((t.width(), t.height()), (20 / k, 40 / k));
            let (x, bottom) = (10 / k as usize, 38 / k as usize);
            assert_eq!((colour(&t, x, 1), colour(&t, x, bottom)), ("red", "blue"));
        }
        assert_eq!(shape(&path), Ok(0.5));
    }

    /// Two pixels, red and blue, a second frame cut off in the middle; and the same see-through.
    #[test]
    fn a_gif_shows_its_first_frame_whatever_comes_after_it() {
        let folder = Folder::new("gif");
        let path = folder.0.join("a.gif");
        let frame = b"\x2c\0\0\0\0\x02\0\x01\0\0\x02\x02\x44\x0a\0";
        for see_through in [false, true] {
            let mut file = b"GIF89a\x02\0\x01\0\x91\0\0\xff\0\0\0\0\xff\0\0\0\0\0\0".to_vec();
            file.extend_from_slice(b"\x21\xff\x03abc\0"); // (an extension to step over)
            file.extend_from_slice(&[0x21, 0xf9, 4, see_through as u8, 5, 0, 0, 0]); // (its colour 0, the red)
            file.extend_from_slice(frame);
            file.extend_from_slice(&frame[..12]);
            std::fs::write(&path, &file).unwrap();
            let t = thumbnail(&path, 100).unwrap().remove(0).texture();
            assert_eq!((t.width(), t.height(), colour(&t, 1, 0)), (2, 1, "blue"));
            assert_eq!(colour(&t, 0, 0), if see_through { "neither" } else { "red" });
            assert_eq!(load_drawing(&path, &Progress::default()).unwrap().data.w, 2);
        }
    }

    #[test]
    fn a_webp_is_read() {
        let folder = Folder::new("webp");
        let path = folder.0.join("a.webp");
        let mut file = Vec::new();
        let rgb = halves().read_pixel_bytes();
        image_webp::WebPEncoder::new(&mut file).encode(&rgb, 40, 20, image_webp::ColorType::Rgb8).unwrap();
        std::fs::write(&path, file).unwrap();
        let t = load(&path).unwrap();
        assert_eq!((t.width(), t.height(), colour(&t, 1, 1), colour(&t, 38, 1)), (40, 20, "red", "blue"));
        assert_eq!(shape(&path), Ok(2.0));
    }

    /// (`halves`, 256 x 128: as a phone's HEIC photo, turned a quarter clockwise by a note in the file, and as AVIF.)
    #[test]
    fn heic_and_avif_pictures_are_read_upright() {
        let folder = Folder::new("heif");
        let files: [(&str, &[u8], _, _); 2] = [("a.heic", include_bytes!("test.heic"), (128, 256), (100, 200)), ("a.avif", include_bytes!("test.avif"), (256, 128), (200, 100))];
        for (name, bytes, (w, h), end) in files {
            let path = folder.0.join(name);
            assert!(is_picture(&path));
            std::fs::write(&path, bytes).unwrap();
            assert_eq!(shape(&path), Ok(w as f32 / h as f32), "{name}");
            let t = load(&path).unwrap();
            assert_eq!((t.width(), t.height()), (w, h), "{name}");
            assert_eq!((colour(&t, 20, 20), colour(&t, end.0, end.1)), ("red", "blue"), "{name}");
            let small = thumbnail(&path, 32).unwrap().remove(0);
            assert_eq!(small.w.max(small.h), 32);
            std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
            assert!(load(&path).is_err(), "{name} cut short");
        }
    }

    /// 5 pixels of RGB a row: gdk-pixbuf pads its rows, a drawing's have no gaps.
    #[test]
    fn a_picture_opens_as_a_drawing_of_one_layer_and_saves_as_jpeg_xl() {
        let folder = Folder::new("drawing");
        let path = folder.0.join("odd.png");
        let pixels: Vec<u8> = (0..5 * 3 * 3).map(|i| i as u8 * 5).collect();
        pixbuf(pixels.clone(), 5, 3, false).savev(&path, "png", &[]).unwrap();
        let before = std::fs::read(&path).unwrap();
        let opened = load_drawing(&path, &Progress::default()).unwrap();
        assert_eq!((opened.data.w, opened.data.h, opened.data.layers.len()), (5, 3, 1));
        let snap = inku_doc::LayerStack::from_data(opened.data).snapshot_shared();
        let saved = folder.0.join("odd.jxl");
        inku_file::save_jxl_shared_with_ticket(inku_file::begin_save(&saved), snap, &Progress::default()).unwrap();
        assert_eq!(shape(&saved), Ok(5.0 / 3.0));
        let flat = inku_file::load_flat(&saved).unwrap();
        assert!(flat.rgba.chunks(4).zip(pixels.chunks(3)).all(|(a, b)| a[..3] == *b), "the same colours, in place");
        assert_eq!(load_drawing(&saved, &Progress::default()).unwrap().data.layers.len(), 1);
        assert_eq!(std::fs::read(&path).unwrap(), before, "the picture itself is untouched");
    }

    /// Shown it can be; as a drawing it could never be saved.
    #[test]
    fn a_picture_too_long_for_a_drawing_is_refused() {
        let folder = Folder::new("long");
        let path = folder.0.join("long.png");
        let w = MAX_DIM + 1;
        pixbuf(vec![9; w as usize * 3], w, 1, false).savev(&path, "png", &[]).unwrap();
        assert!(load(&path).is_ok());
        assert!(load_drawing(&path, &Progress::default()).is_err_and(|e| e.contains("at most")));
    }

    #[test]
    fn what_is_no_picture_is_an_error() {
        let folder = Folder::new("bad");
        for (name, bytes) in [("empty.png", &b""[..]), ("text.jpg", b"not a picture at all"), ("cut.webp", b"RIFF\x10\0\0\0WEBPVP8 "), ("cut.jxl", b"\xff\x0a")] {
            let path = folder.0.join(name);
            std::fs::write(&path, bytes).unwrap();
            assert!(load(&path).is_err() && thumbnail(&path, 10).is_err(), "{name}");
        }
        assert!(load(&folder.0.join("missing.png")).is_err());
    }

    #[test]
    fn pictures_are_known_by_their_ending() {
        assert!(["a.PNG", "b.jpeg", "c.d.webp", "e.jxl"].iter().all(|n| is_picture(Path::new(n))));
        assert!(!["a.txt", "png", "b.mp4", ""].iter().any(|n| is_picture(Path::new(n))));
    }
}
