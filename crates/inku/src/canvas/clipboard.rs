//! Paste and pictures from outside: Ctrl+V pastes inku's own copy, or what another app copied
//! (an image, or an image file); Ctrl+Shift+V does the same onto a new layer; a picture or
//! image file dropped on the canvas lands on a new layer where it was dropped. Ctrl+C / Ctrl+X
//! also put their picture on the system clipboard (`clip_texture`), so other apps can paste it.
//!
//! Which copy a paste takes: inku's own while the system clipboard is still ours (nothing was
//! copied elsewhere since), else the outside picture. A picture from outside starts as a
//! transform centred on the cursor when it is over the canvas, else on the canvas's middle
//! (a dropped one: on the drop point), scaled down if needed so it fits inside
//! the canvas and nothing is cut off; it keeps its full resolution until Enter applies it.
//! Decoding and converting run off the main thread.

use super::*;
use gtk::gio;

/// The largest picture taken from outside: as many pixels as a 16384 x 16384 square (1 GB).
const MAX_OUTSIDE_PIXELS: u64 = 16384 * 16384;

/// A clip's pixels as a texture, for the system clipboard.
pub(super) fn clip_texture(clip: &Clip) -> gdk::Texture {
    let bytes = glib::Bytes::from(doc::as_bytes(&clip.pix));
    gdk::MemoryTexture::new(clip.w, clip.h, gdk::MemoryFormat::R8g8b8a8Premultiplied, &bytes, clip.w as usize * 4).upcast()
}

/// A texture's pixels as a clip (premultiplied RGBA, sRGB). Runs on any thread.
fn texture_clip(tex: &gdk::Texture) -> Result<Clip, String> {
    let (w, h) = (tex.width(), tex.height());
    if w <= 0 || h <= 0 {
        return Err("The picture is empty".into());
    }
    if w as u64 * h as u64 > MAX_OUTSIDE_PIXELS {
        return Err(format!("Too large to paste: {w} × {h} px"));
    }
    let mut down = gdk::TextureDownloader::new(tex);
    down.set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);
    let (bytes, stride) = down.download_bytes();
    let mut pix: Vec<u32> = Vec::new();
    pix.try_reserve_exact(w as usize * h as usize).map_err(|_| "Too large to paste: not enough free memory".to_string())?;
    for y in 0..h as usize {
        let row = &bytes[y * stride..y * stride + w as usize * 4];
        pix.extend(row.as_chunks::<4>().0.iter().map(|&c| u32::from_ne_bytes(c)));
    }
    Ok(Clip { x: 0, y: 0, w, h, pix, shapes: None })
}

/// Where a paste starts.
#[derive(Clone, Copy)]
enum Place {
    /// Where it was copied from (inku's own copy).
    AsCopied,
    /// Centred on the cursor if it is over the canvas, else on the canvas's middle; fitted.
    Cursor,
    /// Centred on this point of the widget (a drop); fitted.
    At(f64, f64),
}

/// A picture from outside, still to be read and decoded.
enum Outside {
    Texture(gdk::Texture),
    File(gio::File),
}

/// Reads and converts it, decoding off the main thread.
async fn outside_clip(what: Outside) -> Result<Clip, String> {
    let tex = match what {
        Outside::Texture(tex) => tex,
        // (Of this computer: every format Open takes. Elsewhere, what GDK reads from its bytes.)
        Outside::File(file) if file.path().is_some() => {
            let path = file.path().unwrap_or_default();
            gio::spawn_blocking(move || inku_picture::load(&path)).await.map_err(|_| "Could not open the picture".to_string())??
        }
        Outside::File(file) => {
            let (bytes, _) = file.load_bytes_future().await.map_err(|e| format!("Could not read the file: {}", e.message()))?;
            gio::spawn_blocking(move || gdk::Texture::from_bytes(&bytes))
                .await
                .map_err(|_| "Could not open the picture".to_string())?
                .map_err(|_| "Not a picture inku can open".to_string())?
        }
    };
    gio::spawn_blocking(move || texture_clip(&tex)).await.map_err(|_| "Could not read the picture".to_string())?
}

/// Where a picture of `w` x `h` starts on a `cw` x `ch` canvas: centred on `at` (canvas
/// coordinates), scaled down (keeping its shape) to fit inside the canvas, and moved in from
/// the edges so none of it is outside.
pub(super) fn fit_place(w: i32, h: i32, cw: i32, ch: i32, at: (f64, f64)) -> Xf {
    let s = (cw as f64 / w as f64).min(ch as f64 / h as f64).min(1.0);
    let nw = ((w as f64 * s).round() as i32).clamp(1, cw.max(1));
    let nh = ((h as f64 * s).round() as i32).clamp(1, ch.max(1));
    let l = ((at.0 - nw as f64 / 2.0).round() as i32).clamp(0, (cw - nw).max(0));
    let t = ((at.1 - nh as f64 / 2.0).round() as i32).clamp(0, (ch - nh).max(0));
    Xf::of_bounds(IRect { x0: l, y0: t, x1: l + nw, y1: t + nh })
}

impl InkCanvas {
    /// Ctrl+V (`new_layer`: Ctrl+Shift+V): inku's own copy while the system clipboard is still
    /// ours, else the picture (or image file) another app copied.
    pub fn paste(&self, new_layer: bool) {
        inku_diag::actions::did("paste");
        let board = self.clipboard();
        let formats = board.formats();
        let outside = if board.is_local() {
            None
        } else if formats.contains_type(gdk::Texture::static_type()) {
            Some(false)
        } else if formats.contains_type(gdk::FileList::static_type()) {
            Some(true)
        } else {
            None
        };
        let Some(files) = outside else {
            let clip = self.state_ref().clip.clone();
            match clip {
                Some(clip) => self.start_paste(&clip, Place::AsCopied, new_layer), // right where it was copied from
                None => self.notice("Nothing to paste yet: copy (Ctrl+C) or cut (Ctrl+X) something first"),
            }
            return;
        };
        let weak = self.downgrade();
        glib::spawn_future_local(async move {
            let read = if files {
                match board.read_value_future(gdk::FileList::static_type(), glib::Priority::DEFAULT).await {
                    Ok(v) => v.get::<gdk::FileList>().ok().and_then(|l| l.files().into_iter().next()).map(Outside::File),
                    Err(_) => None,
                }
            } else {
                board.read_texture_future().await.ok().flatten().map(Outside::Texture)
            };
            let Some(canvas) = weak.upgrade() else { return };
            match read {
                Some(what) => canvas.paste_outside(what, Place::Cursor, new_layer).await,
                None => canvas.notice("Could not read the clipboard's picture"),
            }
        });
    }

    /// Lets pictures and image files be dropped on the canvas: each lands on a new layer,
    /// centred where it was dropped.
    pub(super) fn accept_drops(&self) {
        let target = gtk::DropTarget::new(glib::Type::INVALID, gdk::DragAction::COPY);
        target.set_types(&[gdk::FileList::static_type(), gdk::Texture::static_type()]);
        let weak = self.downgrade();
        target.connect_drop(move |_, value, x, y| {
            let Some(canvas) = weak.upgrade() else { return false };
            let what = if let Ok(tex) = value.get::<gdk::Texture>() {
                Outside::Texture(tex)
            } else if let Some(file) = value.get::<gdk::FileList>().ok().and_then(|l| l.files().into_iter().next()) {
                Outside::File(file)
            } else {
                return false;
            };
            glib::spawn_future_local(async move { canvas.paste_outside(what, Place::At(x, y), true).await });
            true
        });
        self.add_controller(target);
    }

    /// A picture from outside, read and converted, then pasted at `place`.
    async fn paste_outside(&self, what: Outside, place: Place, new_layer: bool) {
        match outside_clip(what).await {
            Ok(clip) => self.start_paste(&clip, place, new_layer),
            Err(text) => self.notice(&text),
        }
    }

    /// Starts a paste of `clip` as a transform at `place`. With `new_layer`, on a new layer
    /// above the selected one (cancelling takes the layer away again).
    fn start_paste(&self, clip: &Clip, place: Place, new_layer: bool) {
        if self.is_effect_active() {
            self.notice("Apply or cancel the effect first");
            return;
        }
        if self.is_transforming() {
            self.commit_transform(); // finish the one in hand first
        }
        {
            let mut st = self.state();
            if st.mode != Mode::Idle {
                return;
            }
            if new_layer {
                st.doc.add_layer();
            } else if st.doc.active_hidden() {
                st.notice.say(HIDDEN_LAYER);
                drop(st);
                self.queue_draw();
                return;
            }
            st.doc.ensure_layer();
            st.sel_cache = None;
            st.notice = Notice::default();
            let (cw, ch) = (st.doc.width() as f64, st.doc.height() as f64);
            let on_canvas = |(x, y): (f64, f64)| (0.0..cw).contains(&x) && (0.0..ch).contains(&y);
            let centre = match place {
                Place::AsCopied => None,
                Place::At(px, py) => Some(st.view.to_canvas(px, py)),
                Place::Cursor => Some(
                    Some(st.view.to_canvas(st.pointer.0, st.pointer.1))
                        .filter(|&p| st.inside && on_canvas(p))
                        .unwrap_or((cw / 2.0, ch / 2.0)),
                ),
            };
            let mut t = match centre {
                None => Transform::new(st.doc.paste(clip, clip.x, clip.y)),
                Some(centre) => {
                    let xf = fit_place(clip.w, clip.h, st.doc.width(), st.doc.height(), centre);
                    let shown = (xf.w() as f64 * 100.0 / clip.w as f64).round();
                    let lifted = st.doc.paste(clip, xf.l, xf.t);
                    if xf.w() < clip.w {
                        st.notice.say(&format!("Pasted {} × {} px at {shown}% to fit the canvas  ·  Enter applies", clip.w, clip.h));
                    }
                    Transform::placed(lifted, xf)
                }
            };
            t.made_layer = new_layer;
            st.picking = false;
            st.transform = Some(t);
            st.update_hover();
        }
        self.after_transform(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_that_fits_keeps_its_size_and_is_centred() {
        let xf = fit_place(200, 100, 1000, 800, (500.0, 400.0));
        assert_eq!((xf.l, xf.t, xf.w(), xf.h()), (400, 350, 200, 100));
    }

    #[test]
    fn a_picture_too_big_is_scaled_down_to_fit_keeping_its_shape() {
        let xf = fit_place(4000, 1000, 1000, 800, (500.0, 400.0));
        assert_eq!((xf.l, xf.t, xf.w(), xf.h()), (0, 275, 1000, 250));
        let xf = fit_place(3000, 6000, 1000, 800, (10.0, 10.0));
        assert_eq!((xf.l, xf.t, xf.w(), xf.h()), (0, 0, 400, 800));
    }

    #[test]
    fn a_picture_near_the_edge_is_moved_inside() {
        let xf = fit_place(200, 100, 1000, 800, (990.0, -50.0));
        assert_eq!((xf.l, xf.t, xf.r, xf.b), (800, 0, 1000, 100));
    }
}
