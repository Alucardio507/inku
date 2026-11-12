//! The performance readout for the title bar: raw per-frame numbers, nothing averaged.
//!
//! What is shown
//!   * "fps" is the rate of the last frame alone (1 / the time since the frame before it), so a
//!     hitch shows up the moment it happens instead of being smeared over a second.
//!   * "worst" is the longest single frame of the last second (a peak hold, so a hitch stays
//!     readable for a moment). It is a maximum, not a mean.
//!   * "draw" is the CPU time of the canvas's last frame (building the scene and uploading
//!     changed tiles), unsmoothed.
//!   * Frames are counted when GTK has actually painted one (`FrameClock::after-paint`). An idle
//!     window paints nothing, so the readout says "idle" rather than pretending.
//!   * Memory is the resident set of the process (`VmRSS`).
//!
//! Nothing is written to a file. Switched on by default; `INK_PERF=0` turns it off.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::time::Instant;

/// A pause between two frames longer than this is the app resting, not a slow frame.
const REST_US: i64 = 250_000;
/// How long the "worst" frame is held.
const HOLD_US: i64 = 1_000_000;

#[derive(Default)]
struct Stats {
    /// When the last frame was painted (microseconds, the frame clock's own timeline).
    last: Option<i64>,
    /// Recent frame intervals as (when painted, interval), for the peak hold.
    gaps: VecDeque<(i64, i64)>,
    /// CPU time of the canvas's last frame, in milliseconds.
    draw_ms: f64,
}

thread_local! {
    static STATS: RefCell<Stats> = RefCell::new(Stats::default());
}

pub fn enabled() -> bool {
    !matches!(std::env::var("INK_PERF").as_deref(), Ok("0") | Ok("off") | Ok("false"))
}

/// A frame was painted at `now_us` (the frame clock's time).
pub fn frame(now_us: i64) {
    STATS.with(|s| {
        let mut s = s.borrow_mut();
        if let Some(prev) = s.last {
            let gap = now_us - prev;
            if gap > 0 && gap < REST_US {
                s.gaps.push_back((now_us, gap));
            }
        }
        s.last = Some(now_us);
        while s.gaps.front().is_some_and(|&(t, _)| t < now_us - HOLD_US) {
            s.gaps.pop_front();
        }
    });
}

/// Times a stretch of canvas drawing: create one at the top of the draw, let it drop at the end.
pub struct DrawTimer(Instant);

impl DrawTimer {
    pub fn start() -> DrawTimer {
        DrawTimer(Instant::now())
    }
}

impl Drop for DrawTimer {
    fn drop(&mut self) {
        let ms = self.0.elapsed().as_secs_f64() * 1000.0;
        STATS.with(|s| s.borrow_mut().draw_ms = ms);
    }
}

/// The last frame's rate and the longest frame interval (ms) held since `now_us - HOLD_US`,
/// from the paint time of the last frame, the recent (time, interval) pairs and the present
/// time. None when the window is resting.
fn readout(last: Option<i64>, gaps: &[(i64, i64)], now_us: i64) -> Option<(f64, f64)> {
    let last = last?;
    if now_us - last > REST_US {
        return None;
    }
    let (_, last_gap) = *gaps.last().filter(|&&(t, _)| t == last)?;
    let worst = gaps.iter().filter(|&&(t, _)| t >= now_us - HOLD_US).map(|&(_, g)| g).max().unwrap_or(last_gap);
    Some((1e6 / last_gap as f64, worst as f64 / 1000.0))
}

/// Hands freed memory back to the OS. Dropping a huge drawing frees thousands of 330 KB tile
/// buffers, but glibc keeps freed blocks in its arenas (one per worker thread too, and the
/// parallel code allocates from several threads), so the process size would stay at its peak.
/// `malloc_trim` returns every free page of every arena. No-op where it does not exist.
pub fn trim_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // Edition 2024: foreign blocks are `unsafe extern`.
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's malloc_trim takes no pointers and is safe to call at any time.
        unsafe {
            malloc_trim(0);
        }
    }
}

/// Trim now, and again shortly after: GTK releases the old textures (and the render node that
/// still shows them) only once it has painted a frame without them.
pub fn trim_memory_soon() {
    use std::time::Duration;
    trim_memory();
    gtk4::glib::timeout_add_local_once(Duration::from_millis(400), trim_memory);
    gtk4::glib::timeout_add_local_once(Duration::from_millis(2500), trim_memory);
}

/// Resident memory of this process, in bytes (Linux).
pub fn rss_bytes() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status.lines().find_map(|l| l.strip_prefix("VmRSS:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

fn format_bytes(b: u64) -> String {
    const MB: f64 = 1024.0 * 1024.0;
    let mb = b as f64 / MB;
    if mb >= 1024.0 { format!("{:.1} GB", mb / 1024.0) } else { format!("{mb:.0} MB") }
}

/// The text for the title bar. `now_us` is the frame clock's present time and `refresh_hz` the
/// refresh rate of the screen the window is on, if known.
pub fn summary(now_us: i64, refresh_hz: Option<f64>) -> String {
    let (last, gaps, draw_ms) = STATS.with(|s| {
        let s = s.borrow();
        (s.last, s.gaps.iter().copied().collect::<Vec<_>>(), s.draw_ms)
    });
    let mut parts = Vec::new();
    match readout(last, &gaps, now_us) {
        Some((fps, worst_ms)) => {
            let hz = refresh_hz.map_or(String::new(), |hz| format!("/{hz:.0}"));
            parts.push(format!("{fps:.0}{hz} fps"));
            parts.push(format!("worst {worst_ms:.1} ms"));
            parts.push(format!("draw {draw_ms:.1} ms"));
        }
        None => parts.push("idle".to_string()),
    }
    if let Some(rss) = rss_bytes() {
        parts.push(format_bytes(rss));
    }
    parts.join(" · ")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Frames `interval_us` apart, ending at `end`, as (time, interval) pairs.
    fn steady(n: usize, interval_us: i64, end: i64) -> Vec<(i64, i64)> {
        (0..n as i64).map(|i| (end - (n as i64 - 1 - i) * interval_us, interval_us)).collect()
    }

    #[test]
    fn steady_240hz_reads_240() {
        let end = 10_000_000;
        let gaps = steady(300, 4167, end);
        let (fps, worst) = readout(Some(end), &gaps, end).unwrap();
        assert!((fps - 240.0).abs() < 1.0, "{fps}");
        assert!((worst - 4.167).abs() < 0.01, "{worst}");
    }

    #[test]
    fn one_slow_frame_shows_at_once_and_is_held() {
        let end = 10_000_000;
        let mut gaps = steady(300, 4167, end);
        gaps.last_mut().unwrap().1 = 25_000; // the latest frame took 25 ms
        let (fps, worst) = readout(Some(end), &gaps, end).unwrap();
        assert!((fps - 40.0).abs() < 0.1, "{fps}"); // not averaged with the fast ones
        assert!((worst - 25.0).abs() < 0.01, "{worst}");
        // A later fast frame: the rate is back up at once, the hitch is still held.
        gaps.push((end + 4167, 4167));
        let (fps, worst) = readout(Some(end + 4167), &gaps, end + 4167).unwrap();
        assert!((fps - 240.0).abs() < 1.0 && (worst - 25.0).abs() < 0.01, "{fps} {worst}");
    }

    #[test]
    fn resting_is_idle() {
        let gaps = steady(120, 16_667, 2_000_000);
        assert_eq!(readout(Some(2_000_000), &gaps, 6_000_000), None);
    }

    #[test]
    fn sizes_read_naturally() {
        assert_eq!(format_bytes(412 * 1024 * 1024), "412 MB");
        assert_eq!(format_bytes(1536 * 1024 * 1024), "1.5 GB");
    }
}
