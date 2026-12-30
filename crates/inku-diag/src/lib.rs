//! Diagnostics every crate reports to: the diagnostic log (`log`, written for another AI or
//! a human to read), what the user did last (`actions`), the switches to find a fault with (`flags`), the performance counters behind the title bar readout and the overlay
//! (`perf`) and what the time went into (`parts`). No GTK: the app installs the GLib capture and the memory-trim timers itself.

pub mod actions;
pub mod flags;
pub mod log;
pub mod parts;
pub mod perf;

pub use parts::part;

/// A test that cannot run here (no GPU, no display) says so and returns. Printed past the test
/// harness, which hides what a passing test prints; `INKU_TEST_STRICT=1` makes it a failure.
/// `scripts/dev.sh check` counts these: a skipped test must never look like one that passed.
pub fn skip_test(why: &str) {
    use std::io::Write;
    let thread = std::thread::current();
    let test = thread.name().unwrap_or("?");
    if std::env::var("INKU_TEST_STRICT").is_ok_and(|v| v == "1") {
        panic!("skipped, which INKU_TEST_STRICT forbids: {why}");
    }
    // (One write: the harness prints other tests' lines meanwhile.)
    let _ = std::io::stderr().write_all(format!("\nSKIPPED {test}: {why}\n").as_bytes());
}
