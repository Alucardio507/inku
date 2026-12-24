//! The colours of what is playing: the picture of the song or album that the player shows the
//! desktop (MPRIS, the same as KDE's media controls use), asked for every other second while the
//! background listens; and whether it is still the same song (a number made of its name). Only pictures on this computer are read (`file:`): nothing is downloaded,
//! and what is playing is never logged.

use super::colours::Swatch;
use gtk4::prelude::*;
use gtk4::{gdk, gio, glib};
use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::rc::Rc;

const EVERY_US: i64 = 2_000_000;
/// No picture of an album is larger than this (bytes); how long a player may take to answer (ms).
const LARGEST: i64 = 30_000_000;
const PATIENCE: i32 = 1000;
/// The picture is looked at in this many places each way.
const SPOTS: usize = 40;

#[derive(Default)]
struct State {
    /// Where the picture is, and how often it could not be read.
    from: String,
    failed: u32,
    colours: Vec<Swatch>,
    /// The song, 0 = not known.
    song: u64,
    asking: bool,
}

#[derive(Default)]
pub(super) struct Cover {
    state: Rc<RefCell<State>>,
    asked_us: Option<i64>,
}

impl Cover {
    /// The colours of the picture, none while nothing is playing or it has none.
    pub(super) fn colours(&self) -> Vec<Swatch> {
        self.state.borrow().colours.clone()
    }

    /// A number that is another one for another song; 0: not known.
    pub(super) fn song(&self) -> u64 {
        self.state.borrow().song
    }

    /// Asks again if it is time to. Never waits.
    pub(super) fn look(&mut self, now_us: i64) {
        if self.asked_us.is_some_and(|t| now_us - t < EVERY_US) || self.state.borrow().asking {
            return;
        }
        self.asked_us = Some(now_us);
        self.state.borrow_mut().asking = true;
        let state = self.state.clone();
        glib::spawn_future_local(async move {
            let (song, from) = playing().await.unwrap_or_default();
            state.borrow_mut().song = song;
            let known = { let s = state.borrow(); s.from == from && (s.failed == 0 || s.failed > 3) };
            if !known {
                let read = if from.is_empty() { Some(Vec::new()) } else { read(&from).await };
                let mut s = state.borrow_mut();
                s.failed = if read.is_some() { 0 } else if s.from == from { s.failed + 1 } else { 1 };
                if s.failed == 1 {
                    inku_diag::log::note("background: the cover of what is playing cannot be read");
                }
                s.from = from;
                s.colours = read.unwrap_or_default();
            }
            state.borrow_mut().asking = false;
        });
    }
}

async fn ask(bus: &gio::DBusConnection, name: &str, path: &str, interface: &str, method: &str, with: Option<&glib::Variant>) -> Option<glib::Variant> {
    // (Without starting a player that is not running.)
    bus.call_future(Some(name), path, interface, method, with, None, gio::DBusCallFlags::NO_AUTO_START, PATIENCE).await.ok()
}

/// Which song is playing and where its picture is (empty: it has none here); None: nothing is.
async fn playing() -> Option<(u64, String)> {
    let bus = gio::bus_get_future(gio::BusType::Session).await.ok()?;
    let names = ask(&bus, "org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus", "ListNames", None).await?;
    let (names,) = names.get::<(Vec<String>,)>()?;
    for name in names.iter().filter(|n| n.starts_with("org.mpris.MediaPlayer2.")) {
        let which = ("org.mpris.MediaPlayer2.Player",).to_variant();
        let Some(all) = ask(&bus, name, "/org/mpris/MediaPlayer2", "org.freedesktop.DBus.Properties", "GetAll", Some(&which)).await else { continue };
        if let Some(song) = song_in(&all) {
            return Some(song);
        }
    }
    None
}

/// The song in a player's properties (`(a{sv})`) and its picture, if it is playing.
fn song_in(all: &glib::Variant) -> Option<(u64, String)> {
    // (Whatever a player answers: another kind of value than this would be a panic.)
    let entries = |v: glib::Variant| v.is_type(glib::VariantTy::VARDICT).then(|| glib::VariantDict::new(Some(&v)));
    if !all.is_container() {
        return None;
    }
    let all = entries(all.try_child_value(0)?)?;
    if all.lookup::<String>("PlaybackStatus").ok()?? != "Playing" {
        return None;
    }
    let song = entries(all.lookup_value("Metadata", None)?)?;
    let text = |key: &str| song.lookup::<String>(key).ok().flatten().unwrap_or_default();
    let title = text("xesam:title");
    // (Not by its picture: a whole album has one.)
    let number = if title.is_empty() { 0 } else {
        let mut hash = std::hash::DefaultHasher::new();
        (title, text("xesam:album")).hash(&mut hash);
        hash.finish().max(1)
    };
    Some((number, Some(text("mpris:artUrl")).filter(|url| url.starts_with("file:///")).unwrap_or_default()))
}

async fn read(from: &str) -> Option<Vec<Swatch>> {
    let file = gio::File::for_uri(from);
    let about = file.query_info_future("standard::size,standard::type", gio::FileQueryInfoFlags::NONE, glib::Priority::LOW).await.ok()?;
    if about.file_type() != gio::FileType::Regular || about.size() > LARGEST {
        return None;
    }
    let (bytes, _) = file.load_bytes_future().await.ok()?;
    gio::spawn_blocking(move || colours_of(&bytes)).await.ok()?
}

fn colours_of(bytes: &glib::Bytes) -> Option<Vec<Swatch>> {
    let picture = gdk::Texture::from_bytes(bytes).ok()?;
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    let mut loader = gdk::TextureDownloader::new(&picture);
    loader.set_format(gdk::MemoryFormat::R8g8b8a8Premultiplied);
    let (px, row) = loader.download_bytes();
    let spots: Vec<u8> = (0..SPOTS * SPOTS)
        .flat_map(|i| {
            let (x, y) = ((2 * (i % SPOTS) + 1) * w / (2 * SPOTS), (2 * (i / SPOTS) + 1) * h / (2 * SPOTS));
            let at = y * row + x * 4;
            [px[at], px[at + 1], px[at + 2], px[at + 3]]
        })
        .collect();
    Some(super::super::swatches(&spots))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_playing_song_counts_and_only_a_picture_here() {
        let player = |title: &str, status: &str, url: &str| {
            let song = glib::VariantDict::new(None);
            song.insert("xesam:title", title);
            song.insert("mpris:artUrl", url);
            let all = glib::VariantDict::new(None);
            all.insert("PlaybackStatus", status);
            all.insert_value("Metadata", &song.end());
            glib::Variant::tuple_from_iter([all.end()])
        };
        let one = song_in(&player("One", "Playing", "file:///tmp/a.png")).unwrap();
        let two = song_in(&player("Two", "Playing", "https://example.com/a.png")).unwrap();
        assert!(one.1 == "file:///tmp/a.png" && two.1.is_empty() && one.0 != two.0 && one.0 != 0);
        assert_eq!(song_in(&player("", "Playing", "")), Some((0, String::new())));
        assert_eq!(song_in(&player("One", "Paused", "file:///tmp/a.png")), None);
        assert_eq!(song_in(&("nothing",).to_variant()), None);
        assert_eq!(song_in(&7.to_variant()), None);
    }

    /// Not a test: what the player on this desktop gives now (`cargo test -p inku cover_now -- --ignored --nocapture`).
    #[test]
    #[ignore = "asks the desktop's players"]
    fn cover_now() {
        let context = glib::MainContext::new();
        let found = context.with_thread_default(|| context.block_on(async { match playing().await { Some((_, from)) => read(&from).await, None => None } })).unwrap();
        println!("COVER {found:?}");
    }

    #[test]
    fn a_picture_gives_its_colours() {
        let px: Vec<u8> = (0..64 * 64).flat_map(|i| if i % 64 < 40 { [200, 40, 60, 255] } else { [20, 90, 200, 255] }).collect();
        let picture = gdk::MemoryTexture::new(64, 64, gdk::MemoryFormat::R8g8b8a8, &glib::Bytes::from_owned(px), 256);
        let found = colours_of(&picture.save_to_png_bytes()).unwrap();
        assert!(found.len() == 2 && found.iter().any(|c| c.weight > 0.55 && c.lab[1] > 0.1) && found.iter().any(|c| c.lab[2] < -0.1), "{found:?}");
        assert!(colours_of(&glib::Bytes::from_static(b"no picture")).is_none());
    }
}
