//! Short messages over a picture (`Notice`), and the card they and every floating panel are drawn on

use crate::theme;
use gtk4 as gtk;
use gtk::{gdk, glib, graphene, gsk, prelude::*};

/// How long a short message stays on screen, in microseconds.
const NOTICE_US: i64 = 2_200_000;

/// The last part of that time is a slow fade-out (and it fades in over a moment).
const NOTICE_FADE_US: i64 = 800_000;

pub const NOTICE_IN_US: i64 = 110_000;

/// Saying the same message again makes it hop this high (screen pixels) for this long.
const NOTICE_HOP_PX: f32 = 7.0;

const NOTICE_HOP_US: i64 = 160_000;

/// How opaque a notice is: `since` = microseconds since it appeared, `idle` = since it was last said.
fn notice_alpha(since: i64, idle: i64) -> f32 {
    let appear = smoothstep(since as f32 / NOTICE_IN_US as f32);
    let vanish = 1.0 - smoothstep((idle - (NOTICE_US - NOTICE_FADE_US)) as f32 / NOTICE_FADE_US as f32);
    appear * vanish
}

/// The notice's text as Pango markup, with the word "undo" or "redo" in a colour of its own.
fn notice_markup(text: &str) -> String {
    let esc = glib::markup_escape_text(text).to_string();
    let found = [("undo", theme::now().undo), ("redo", theme::now().redo)]
        .into_iter()
        .filter_map(|(w, c)| esc.find(w).map(|i| (i, w, c)))
        .min_by_key(|&(i, _, _)| i);
    match found {
        Some((i, w, c)) => format!(
            "{}<span foreground=\"{}\" weight=\"bold\">{}</span>{}",
            &esc[..i],
            theme::hex(c),
            w,
            &esc[i + w.len()..]
        ),
        None => esc,
    }
}

/// Ease in-out, 0..1 to 0..1.
pub fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The inverse of `smoothstep`.
pub fn unsmooth(y: f32) -> f32 {
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..24 {
        let mid = 0.5 * (lo + hi);
        if smoothstep(mid) < y { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
}

pub fn rounded(snap: &gtk::Snapshot, r: graphene::Rect, radius: f32, fill: &gdk::RGBA) {
    snap.push_rounded_clip(&gsk::RoundedRect::from_rect(r, radius));
    snap.append_color(fill, &r);
    snap.pop();
}

/// The look of every floating panel: the interface's ground, rounded, a soft shadow and a hairline edge.
pub fn card(snap: &gtk::Snapshot, r: graphene::Rect, radius: f32) {
    let rr = gsk::RoundedRect::from_rect(r, radius);
    snap.append_outset_shadow(&rr, &gdk::RGBA::new(0.0, 0.0, 0.0, 0.35), 0.0, 4.0, 0.0, 14.0);
    let theme = theme::now();
    rounded(snap, r, radius, &theme::rgba(theme.ground, 1.0));
    let edge = || theme::rgba(theme.text, 0.10);
    snap.append_border(&rr, &[1.0; 4], &[edge(), edge(), edge(), edge()]);
}

/// The message showing now, if any: (text, since when, when it was last said, when it last hopped).
#[derive(Default)]
pub struct Notice(Option<(String, i64, i64, i64)>);

impl Notice {
    /// There is one: the frame clock should keep redrawing.
    pub fn showing(&self) -> bool {
        self.0.is_some()
    }

    /// Shows `text` for a moment, in a small panel near the top of the window.
    pub fn say(&mut self, text: &str) {
        let now = glib::monotonic_time();
        // The same message again while it is still up (holding Ctrl+Z at the end of the history):
        // it stays, and keeps its opacity, instead of starting its fade-in over every time.
        if let Some((t, since, last, hop)) = self.0.as_mut()
            && t.as_str() == text && now - *last <= NOTICE_US {
                let shown = notice_alpha(now - *since, now - *last);
                *since = now - (NOTICE_IN_US as f32 * unsmooth(shown)) as i64; // carry on from where it is
                *last = now;
                *hop = now;
                return;
            }
        self.0 = Some((text.to_string(), now, now, i64::MIN / 2));
    }

    /// Gone once its time is over.
    pub fn expire(&mut self) {
        if self.0.as_ref().is_some_and(|(_, _, last, _)| glib::monotonic_time() - *last > NOTICE_US) {
            self.0 = None;
        }
    }

    /// A short message (see `say`), bottom centre. It rises in quickly and fades out slowly.
    pub fn draw(&self, snap: &gtk::Snapshot, label: &gtk::pango::Layout, widget: (i32, i32)) {
        let Some((text, since, last, hop)) = self.0.as_ref() else { return };
        let now = glib::monotonic_time();
        let appear = smoothstep((now - *since) as f32 / NOTICE_IN_US as f32);
        let alpha = notice_alpha(now - *since, now - *last);
        if alpha <= 0.003 {
            return;
        }
        label.set_markup(&notice_markup(text));
        let (tw, th) = label.pixel_size();
        let (tw, th, pad) = (tw as f32, th as f32, 12.0_f32);
        // Slides up a few pixels as it appears; each repeat of the message hops it up and back
        // (opacity is left alone: the hop alone shows that the input was taken).
        let u = ((now - *hop) as f32 / NOTICE_HOP_US as f32).clamp(0.0, 1.0);
        let rise = (1.0 - appear) * 8.0 - 4.0 * NOTICE_HOP_PX * u * (1.0 - u);
        let r = graphene::Rect::new(
            ((widget.0 as f32 - tw - 2.0 * pad) * 0.5).max(4.0),
            widget.1 as f32 - (th + 2.0 * pad) - 28.0 + rise,
            tw + 2.0 * pad,
            th + 2.0 * pad,
        );
        snap.push_opacity(alpha as f64);
        card(snap, r, r.height() * 0.5);
        snap.save();
        snap.translate(&graphene::Point::new(r.x() + pad, r.y() + pad));
        snap.append_layout(label, &theme::rgba(theme::now().text, 1.0));
        snap.restore();
        snap.pop();
    }
}
