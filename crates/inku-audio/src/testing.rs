//! For tests in the crates above (the `testing` feature): sound worked out without waiting for it.

pub use crate::tour::{Hit, PASSAGES, Tour, counted, judged, tour};

pub use crate::songs::{KINDS, Kind, song};
use crate::Sound;
use crate::analysis::{Analyser, HOP, RATE};

/// Seconds between two of `heard`'s results.
pub const EVERY: f64 = HOP as f64 / RATE as f64;

/// What is heard while `frames` (left, right, 48 kHz) play, one result every `EVERY` seconds.
pub fn heard(frames: impl IntoIterator<Item = (f32, f32)>) -> Vec<Sound> {
    let mut analyser = Analyser::new();
    frames.into_iter().filter_map(|f| analyser.push([f])).collect()
}

/// `seconds` of the made-up beat.
pub fn demo(seconds: f64) -> impl Iterator<Item = (f32, f32)> {
    crate::demo::beat().take((seconds * RATE as f64) as usize)
}

/// Real songs, for tests run by hand: `INKU_SONGS=dir`, in it `tags.tsv` (a line a song: name, beats a minute or 0, genre,
/// how it feels) and `raw/name.f32` (stereo, 48 kHz, 32-bit floats). All worked on at once, as many as there are cores for.
pub struct Real {
    pub name: String,
    pub bpm: f32,
    pub genre: String,
    pub feel: String,
    pub frames: Vec<(f32, f32)>,
}

pub fn each_real<T: Send>(work: impl Fn(Real) -> T + Sync) -> Vec<T> {
    let dir = std::path::PathBuf::from(std::env::var("INKU_SONGS").expect("INKU_SONGS=dir"));
    let tags = std::fs::read_to_string(dir.join("tags.tsv")).expect("tags.tsv");
    let lines: Vec<&str> = tags.lines().collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let done = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|on| {
        for _ in 0..8 {
            on.spawn(|| {
                while let Some(line) = lines.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let of: Vec<&str> = line.split('\t').collect();
                    let bytes = std::fs::read(dir.join("raw").join(format!("{}.f32", of[0]))).expect("the song");
                    let f = |b: &[u8]| f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                    let frames = bytes.as_chunks::<8>().0.iter().map(|b| (f(&b[..4]), f(&b[4..]))).collect();
                    let out = work(Real { name: of[0].into(), bpm: of[1].parse().expect("beats a minute"), genre: of[2].into(), feel: of[3].into(), frames });
                    done.lock().expect("a list").push((*line, out));
                }
            });
        }
    });
    let mut done = done.into_inner().expect("a list");
    done.sort_by_key(|(line, _)| lines.iter().position(|l| l == line));
    done.into_iter().map(|(_, out)| out).collect()
}
