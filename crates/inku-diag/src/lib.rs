//! Diagnostics every crate reports to: the opt-in diagnostic log (`log`, written for another AI or
//! a human to read) and the performance counters behind the title bar readout and the overlay
//! (`perf`). No GTK: the app installs the GLib capture and the memory-trim timers itself.

pub mod log;
pub mod perf;
