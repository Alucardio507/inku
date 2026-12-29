//! The diagnostic log, written for another AI (or a human) to read and fix problems from.
//!
//! What goes in must help to find a fault: say what happened, what it means for the user and with what
//! numbers. Nothing may flood it (or the terminal): the same message again only counts up.
//!
//! Design (keep it simple):
//!   * Problems (warnings, errors, panics) are always kept: the first one makes this run's file,
//!     `inku-<launch time>-<process id>.log` in `$XDG_CACHE_HOME/inku` (default `~/.cache/inku`). A run
//!     without problems leaves no file. Settings > "Diagnostic log" (`enabled`) adds the
//!     detail: performance hitches, notes, memory; while it is off those calls are one atomic load.
//!   * Starting a file deletes the oldest beyond `KEEP_FILES`, but never one in use: an inku holds
//!     a lock on its log while it logs (the system drops it when the process ends, however it
//!     ends). GPU reports, in the same folder, are kept to the same number.
//!   * Messages that differ only in their numbers are one message (`shape`): one line with its count, the
//!     first text and the latest. Performance hitches are merged per kind into count / average /
//!     worst, with the state of the app at the worst one so the cause is visible.
//!   * Entries live in memory and the whole (small, bounded) file is rewritten only at
//!     meaningful moments: a new warning/error (at once, in case the app dies next),
//!     other new entries (at most once per `MIN_WRITE_GAP`), repeat counters (only when a
//!     count reaches a power of two), and a clean exit. A steady-state run writes nothing.
//!   * The file reads top down: the run and the machine, problems, slowness, events, last actions.
//!   * Privacy: no file names, layer names or paths. Home dirs become `~` and anything that
//!     looks like a path becomes `<path>`. Only sizes, counts, timings and hardware facts.
//!   * Not being able to write the log ends it; it can never break the app.

use std::collections::HashMap;
use std::fmt::{Display, Write as _};
use std::fs::File;
use std::io::{Seek, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, TryLockError};
use std::time::{Duration, Instant};

use crate::actions::START;

/// Logs kept, and GPU reports kept (well under 100 kB each).
const KEEP_FILES: usize = 20;
/// Distinct entries kept; further new kinds are only counted (`dropped`). Bounds the file size.
const MAX_ENTRIES: usize = 250;
/// Of them, events that are no problem: they never take the room of one that is.
const MAX_INFO: usize = 100;
const MAX_CHARS: usize = 300;
const MAX_CHARS_PANIC: usize = 900;
/// Non-urgent changes reach the disk at most this often.
const MIN_WRITE_GAP: Duration = Duration::from_secs(10);
/// `tick` runs once a second; memory is sampled every this many ticks.
const SAMPLE_EVERY: u32 = 5;
const GB: u64 = 1024 * 1024 * 1024;

/// The detail too, not only problems (Settings > "Diagnostic log").
static DETAILED: AtomicBool = AtomicBool::new(false);
static LOG: Mutex<Option<Log>> = Mutex::new(None);
static LAUNCHED: OnceLock<String> = OnceLock::new();
static BUILD: OnceLock<String> = OnceLock::new();
/// Long background operations running right now (bit flags). Printed with every slow-frame /
/// slow-draw "worst at" line, so a hitch can be told apart from a save or an open running
/// alongside it. One relaxed atomic: free whether or not logging is on.
static BUSY: AtomicU8 = AtomicU8::new(0);
pub const BUSY_SAVE: u8 = 1;
pub const BUSY_OPEN: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    Info,
    Warn,
    Error,
    Perf,
}

impl Level {
    fn label(self) -> &'static str {
        match self {
            Level::Info => "INFO",
            Level::Warn => "WARN",
            Level::Error => "ERROR",
            Level::Perf => "PERF",
        }
    }
}

/// Aggregate of a repeated measurement (a slow frame, a slow draw, ...).
struct Stat {
    unit: &'static str,
    sum: f64,
    max: f64,
    /// What the app looked like at the worst one.
    at_max: String,
}

struct Entry {
    level: Level,
    text: String,
    /// The last one's text, when its numbers were others.
    latest: Option<String>,
    count: u32,
    first_ms: u64,
    last_ms: u64,
    stat: Option<Stat>,
}

struct Log {
    /// The log file, locked while it is open so no other inku tidies it away. None until there
    /// is something worth a file.
    file: Option<File>,
    /// Writing failed (or this is a test): no file any more.
    no_file: bool,
    /// Hardware / session / document facts, in insertion order. Updating one never writes.
    facts: Vec<(&'static str, String)>,
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
    dropped: u32,
    dirty: bool,
    last_write: Option<Instant>,
    ticks: u32,
    peak_rss: u64,
    /// Canvas + memory breakdown captured when process memory last set a new high (by 0.5 GB or
    /// more). The exit-time breakdown is of a calmer moment; this one shows what the peak was made of.
    peak_context: String,
    peak_context_rss: u64,
    rss_marks: u32,
    low_mem_reported: bool,
    ended: Option<String>,
}

// ---- public API ---------------------------------------------------------------------------

/// Whether the detail is wanted: check it before building a `note` that costs something.
pub fn enabled() -> bool {
    DETAILED.load(Relaxed)
}

/// Mark a long operation as running (`on`) or finished. See `BUSY`.
pub fn busy(flag: u8, on: bool) {
    if on {
        BUSY.fetch_or(flag, Relaxed);
    } else {
        BUSY.fetch_and(!flag, Relaxed);
    }
}

/// The folder of the logs and the GPU reports.
pub fn log_dir() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| {
            std::env::var_os("HOME").filter(|h| !h.is_empty()).map(|h| PathBuf::from(h).join(".cache"))
        })?;
    Some(base.join("inku"))
}

/// Set once at launch: its time, as this run's log is to be named by it (`2026-12-21_14-05-09`).
pub fn set_launch_time(stamp: String) {
    let _ = LAUNCHED.set(stamp);
}

/// Set once at launch: which code this is (`0.3.13, commit 4cb5e3c-dirty, release`).
pub fn set_build(text: String) {
    let _ = BUILD.set(text);
}

/// This run's log in `dir`, locked until it is closed; then tidies the older ones.
fn open_log(dir: &Path) -> std::io::Result<File> {
    std::fs::create_dir_all(dir)?;
    let launched = LAUNCHED.get().map_or("unknown-time", String::as_str);
    let path = dir.join(format!("inku-{launched}-{}.log", std::process::id()));
    let file = File::options().create(true).truncate(false).write(true).open(path)?;
    match file.try_lock() {
        Err(std::fs::TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Unsupported => {}
        locked => locked?,
    }
    keep_newest(dir, "inku-", ".log");
    Ok(file)
}

/// Delete the files of `dir` named `prefix`...`suffix` beyond the `KEEP_FILES` last written,
/// except those another inku has locked (its log, in use).
pub fn keep_newest(dir: &Path, prefix: &str, suffix: &str) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<_> = entries
        .flatten()
        .filter(|e| e.file_name().to_str().is_some_and(|n| n.starts_with(prefix) && n.ends_with(suffix)))
        .filter_map(|e| {
            let meta = e.metadata().ok().filter(|m| m.is_file())?;
            Some((meta.modified().ok()?, e.path()))
        })
        .collect();
    files.sort();
    let extra = files.len().saturating_sub(KEEP_FILES);
    for (_, path) in &files[..extra] {
        // (Opened for writing: some systems lock only those.)
        if let Ok(file) = File::options().write(true).open(path)
            && file.try_lock().is_ok()
        {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Start keeping problems (once, at launch, before any thread that may have one).
pub fn start() {
    std::sync::LazyLock::force(&START);
    let mut log = Log::new();
    log.collect_system_facts();
    *LOG.lock().unwrap_or_else(|e| e.into_inner()) = Some(log);
}

/// Log the detail too (writes the file at once), or problems only.
pub fn set_enabled(on: bool) {
    if DETAILED.swap(on, Relaxed) == on {
        return;
    }
    with(|l| {
        l.add(Level::Info, format!("detail switched {}", if on { "on" } else { "off" }));
        l.write();
    });
}

/// Echoed to stderr (the first time); in the log with the detail.
pub fn info(msg: impl Display) {
    echo_and_record(Level::Info, msg.to_string());
}

/// Like `info` but only recorded in the log file: no stderr echo, nothing at all without
/// the detail. For messages that can repeat from hot paths (merged into one `xN` line). Callers
/// should still wrap the `format!` in `if log::enabled()` to skip building the text.
pub fn note(msg: impl Display) {
    if !enabled() {
        return;
    }
    let text = msg.to_string();
    with(|l| l.record(Level::Info, text, MAX_CHARS));
}

pub fn warn(msg: impl Display) {
    echo_and_record(Level::Warn, msg.to_string());
}

pub fn error(msg: impl Display) {
    echo_and_record(Level::Error, msg.to_string());
}

/// One measurement of something that was slower than it should be. Call it only past your
/// threshold; it merges all calls with the same `label` into count / average / worst.
pub fn metric(label: &str, value: f64, unit: &'static str) {
    metric_because(label, value, unit, "");
}

/// `metric`, with what is known of the cause: kept for the worst one.
pub fn metric_because(label: &str, value: f64, unit: &'static str, why: &str) {
    if !enabled() {
        return;
    }
    with(|l| l.metric(label, value, unit, why));
}

/// Record or update a fact shown in the header (e.g. "canvas"). Never triggers a write.
pub fn fact(key: &'static str, value: String) {
    with(|l| l.set_fact(key, value));
}

pub fn has_fact(key: &str) -> bool {
    with(|l| l.facts.iter().any(|(k, _)| *k == key)).unwrap_or(false)
}

/// Call about once a second from the UI thread: samples memory now and then, and writes
/// pending changes if the last write is old enough. Without the detail it only keeps the counts of a
/// file there already is up to date.
pub fn tick() {
    with(|l| {
        l.ticks = l.ticks.wrapping_add(1);
        if enabled() && l.ticks % SAMPLE_EVERY == 0 {
            l.sample_memory();
        }
        if l.dirty && (l.file.is_some() || enabled()) && l.last_write.is_none_or(|t| t.elapsed() >= MIN_WRITE_GAP) {
            l.write();
        }
    });
}

/// This run's log as it is now, whether or not there is a file.
pub fn text() -> String {
    with(|l| l.render()).unwrap_or_default()
}

/// Write `text` to `state.txt` in the log's folder, whole or not at all: asked for from outside
/// (SIGUSR1, see `inku_ui::start`), and proof that the UI thread still answers.
pub fn write_state() {
    let Some(dir) = log_dir() else { return };
    let new = dir.join("state.new");
    let done = std::fs::create_dir_all(&dir).and_then(|()| std::fs::write(&new, text())).and_then(|()| std::fs::rename(&new, dir.join("state.txt")));
    if let Err(error) = done {
        warn(format!("the state asked for could not be written: {error}"));
    }
}

/// Clean exit: write everything, including the summary that tells a crash from a quit.
pub fn shutdown() {
    with(|l| {
        if l.file.is_none() && !enabled() {
            return; // (nothing went wrong: no file)
        }
        l.sample_memory();
        l.ended = Some(format!(
            "clean exit after {}, peak process memory {}",
            fmt_secs(START.elapsed().as_secs_f64()),
            crate::perf::format_bytes(l.peak_rss)
        ));
        l.write();
        l.no_file = true; // (what closing the window stirs up is no news)
        l.file = None;
    });
}

/// Milliseconds since `started`, recorded as a slow-operation metric only if it passed the
/// threshold (so quick saves / opens cost nothing and add nothing to the file).
pub fn timed(label: &str, started: Instant, threshold_ms: f64) {
    if !enabled() {
        return;
    }
    let ms = started.elapsed().as_secs_f64() * 1000.0;
    if ms >= threshold_ms {
        with(|l| l.metric(label, ms, "ms", ""));
    }
}

/// Record a message another library reported (GLib, for one) without echoing it. True when it is new:
/// only then is it worth printing.
pub fn record(level: Level, text: impl Display) -> bool {
    with(|l| l.record(level, text.to_string(), MAX_CHARS)).unwrap_or(true)
}

/// Forward warnings and errors that wgpu, naga and the graphics driver layers report through
/// the Rust `log` facade (nothing listened to them before).
pub fn install_rust_log_capture() {
    struct Forward;
    impl rlog::Log for Forward {
        fn enabled(&self, metadata: &rlog::Metadata) -> bool {
            metadata.level() <= rlog::Level::Warn
        }
        fn log(&self, record: &rlog::Record) {
            let kind = match record.level() {
                rlog::Level::Error => Level::Error,
                rlog::Level::Warn => Level::Warn,
                _ => return,
            };
            let text = format!("{}: {}", record.target(), record.args());
            // The Vulkan loader telling which layers it found twice: about the machine's setup, no problem.
            if kind == Level::Warn && (text.contains("[Loader Message") || text.contains("objects: (type: INSTANCE")) {
                return;
            }
            // (Not `with`: the message may come from inside a call that holds the log.)
            if let Ok(mut guard) = LOG.try_lock()
                && let Some(l) = guard.as_mut()
            {
                l.record(kind, text, MAX_CHARS);
            }
        }
        fn flush(&self) {}
    }
    static FORWARD: Forward = Forward;
    if rlog::set_logger(&FORWARD).is_ok() {
        rlog::set_max_level(rlog::LevelFilter::Warn);
    }
}

/// Record panics (message, source location, short call trace) and write them immediately.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("unnamed");
        let place = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
        let payload = info.payload();
        let message = payload
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| payload.downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "(non-text panic payload)".to_string());
        let text = format!("PANIC in thread '{name}' at {place}: {message}{}", short_backtrace());
        // try_lock: the panic may have happened while the log itself was locked.
        let mut guard = match LOG.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(e)) => e.into_inner(),
            Err(TryLockError::WouldBlock) => return previous(info),
        };
        if let Some(l) = guard.as_mut() {
            l.record(Level::Error, text, MAX_CHARS_PANIC);
        }
        previous(info);
    }));
}

// ---- internals ----------------------------------------------------------------------------

fn with<R>(f: impl FnOnce(&mut Log) -> R) -> Option<R> {
    let mut guard = LOG.lock().unwrap_or_else(|e| e.into_inner());
    guard.as_mut().map(f)
}

fn echo_and_record(level: Level, text: String) {
    if level == Level::Info && !enabled() {
        return eprintln!("[inku] {text}");
    }
    if record(level, &text) {
        eprintln!("[inku] {text}");
    }
}

/// Only the app's own frames, innermost first, e.g. ` | trace: a < b < c`.
fn short_backtrace() -> String {
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    let frames: Vec<&str> = trace
        .lines()
        .map(str::trim)
        .filter(|l| (l.contains("inku::") || l.contains("inku_")) && l.contains(": ") && !l.contains("inku_diag::log"))
        .map(|l| l.split_once(": ").map_or(l, |(_, symbol)| symbol))
        .take(12)
        .collect();
    if frames.is_empty() { String::new() } else { format!(" | trace: {}", frames.join(" < ")) }
}

/// Strip what must never reach the log: line breaks, home directories, anything path-like.
fn clean(text: &str, limit: usize) -> String {
    let text = text.replace(['\n', '\r'], " | ");
    let home = std::env::var("HOME").ok().filter(|h| h.len() > 1);
    let mut out = String::with_capacity(text.len());
    for (i, word) in text.split(' ').enumerate() {
        if i > 0 {
            out.push(' ');
        }
        let bare = word.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | '(' | ')' | ',' | ';' | ':'));
        let path_like = (bare.starts_with('/') && bare.len() > 1 && bare[1..].contains('/')) || bare.starts_with("~/");
        let home_path = home.as_deref().is_some_and(|h| bare.starts_with(h));
        if path_like || home_path {
            out.push_str("<path>");
        } else if bare.starts_with("0x") && bare.len() > 4 {
            out.push_str("0x…"); // addresses differ every run and would defeat the de-duplication
        } else {
            out.push_str(word);
        }
    }
    if out.chars().count() > limit {
        out = out.chars().take(limit).collect::<String>() + "…";
    }
    out
}

/// A message without its numbers: two of the same shape are one message. (Kept: digits that belong to a
/// name, `RGBA16F`, and a source line, `file.rs:12`, which tell different things apart.)
fn shape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_number = false;
    for c in text.chars() {
        let digit = c.is_ascii_digit();
        if in_number && (digit || c == '.') {
            continue;
        }
        let in_name = out.ends_with(|p: char| p.is_alphanumeric() || p == '_') || out.ends_with(".rs:");
        in_number = digit && !in_name;
        out.push(if in_number { '#' } else { c });
    }
    out
}

fn fmt_secs(s: f64) -> String {
    if s < 100.0 {
        format!("{s:.1}s")
    } else if s < 6000.0 {
        format!("{}m{:02}s", (s / 60.0) as u64, (s % 60.0) as u64)
    } else {
        format!("{}h{:02}m", (s / 3600.0) as u64, ((s % 3600.0) / 60.0) as u64)
    }
}

pub(crate) fn read_meminfo_kb(field: &str) -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    text.lines().find_map(|l| l.strip_prefix(field))?.trim_start_matches(':').split_whitespace().next()?.parse().ok()
}

impl Log {
    fn new() -> Self {
        Log {
            file: None,
            no_file: false,
            facts: Vec::new(),
            entries: Vec::new(),
            index: HashMap::new(),
            dropped: 0,
            dirty: false,
            last_write: None,
            ticks: 0,
            peak_rss: 0,
            peak_context: String::new(),
            peak_context_rss: 0,
            rss_marks: 0,
            low_mem_reported: false,
            ended: None,
        }
    }

    fn ms(&self) -> u64 {
        START.elapsed().as_millis() as u64
    }

    fn set_fact(&mut self, key: &'static str, value: String) {
        let value = clean(&value, MAX_CHARS);
        match self.facts.iter_mut().find(|(k, _)| *k == key) {
            Some((_, v)) => *v = value,
            None => self.facts.push((key, value)),
        }
    }

    fn collect_system_facts(&mut self) {
        self.set_fact("build", format!("inku {}", BUILD.get().map_or(env!("CARGO_PKG_VERSION"), String::as_str)));
        let os = std::fs::read_to_string("/etc/os-release")
            .ok()
            .and_then(|t| {
                t.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=")).map(|v| v.trim_matches('"').to_string())
            })
            .unwrap_or_else(|| std::env::consts::OS.to_string());
        let kernel = std::fs::read_to_string("/proc/sys/kernel/osrelease").unwrap_or_default();
        self.set_fact("os", format!("{os}, kernel {}, {}", kernel.trim(), std::env::consts::ARCH));
        let session = std::env::var("XDG_SESSION_TYPE").unwrap_or_else(|_| "unknown".into());
        let desktop = std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_default();
        self.set_fact("session", format!("{session} {desktop}").trim().to_string());
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        let model = cpuinfo
            .lines()
            .find(|l| l.starts_with("model name"))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_string())
            .unwrap_or_else(|| "unknown".into());
        let threads = std::thread::available_parallelism().map_or(0, |n| n.get());
        self.set_fact("cpu", format!("{model}, {threads} threads"));
        if let Some(kb) = read_meminfo_kb("MemTotal") {
            let swap = read_meminfo_kb("SwapTotal").unwrap_or(0);
            self.set_fact("ram", format!("{} total, swap {}", crate::perf::format_bytes(kb * 1024), crate::perf::format_bytes(swap * 1024)));
        }
    }

    /// What the app looked like just now: attached to the worst hitch of each kind.
    fn context(&self) -> String {
        let mut parts = Vec::new();
        if let Some((_, canvas)) = self.facts.iter().find(|(k, _)| *k == "canvas") {
            parts.push(canvas.clone());
        }
        if let Some(rss) = crate::perf::rss_bytes() {
            parts.push(format!("process {}", crate::perf::format_bytes(rss)));
        }
        if let Some(kb) = read_meminfo_kb("MemAvailable") {
            parts.push(format!("system free {}", crate::perf::format_bytes(kb * 1024)));
        }
        parts.push(if crate::perf::gpu_info().is_empty() { "gpu: off".to_string() } else { "gpu: on".to_string() });
        let busy = BUSY.load(Relaxed);
        if busy != 0 {
            let mut what = Vec::new();
            if busy & BUSY_SAVE != 0 {
                what.push("saving");
            }
            if busy & BUSY_OPEN != 0 {
                what.push("opening");
            }
            parts.push(format!("during: {}", what.join("+")));
        }
        parts.join(", ")
    }

    /// `context` plus where the memory is (document tiles, undo, texture caches), for the memory
    /// milestones: this is what tells an AI which part to shrink.
    fn context_with_memory(&self) -> String {
        let mut text = self.context();
        if let Some((_, split)) = self.facts.iter().find(|(k, _)| *k == "memory_split") {
            text.push_str("; ");
            text.push_str(split);
        }
        text
    }

    /// Add a message, or count it again when the same one (but for its numbers) is already there.
    /// Returns true when it is new (and fits).
    fn add(&mut self, level: Level, text: String) -> bool {
        let key = format!("{}|{}", level.label(), shape(&text));
        let now = self.ms();
        if let Some(&i) = self.index.get(&key) {
            let e = &mut self.entries[i];
            e.count = e.count.saturating_add(1);
            e.last_ms = now;
            e.latest = (text != e.text).then_some(text);
            if e.count.is_power_of_two() {
                self.dirty = true; // 2, 4, 8, ...: the counter on disk stays roughly right
            }
            return false;
        }
        let infos = || self.entries.iter().filter(|e| e.level == Level::Info).count();
        if self.entries.len() >= MAX_ENTRIES || (level == Level::Info && infos() >= MAX_INFO) {
            self.dropped += 1;
            self.dirty = true;
            return false;
        }
        self.index.insert(key, self.entries.len());
        self.entries.push(Entry { level, text, latest: None, count: 1, first_ms: now, last_ms: now, stat: None });
        self.dirty = true;
        true
    }

    /// `add`, on disk at once if it is a new problem.
    fn record(&mut self, level: Level, text: String, limit: usize) -> bool {
        let new = self.add(level, clean(&text, limit));
        // Problems reach the disk immediately (the app may be about to die); the rest waits.
        if new && matches!(level, Level::Warn | Level::Error) {
            self.write();
        }
        new
    }

    fn context_because(&self, why: &str) -> String {
        let context = self.context_with_memory();
        if why.is_empty() { context } else { format!("{why}; {context}") }
    }

    fn metric(&mut self, label: &str, value: f64, unit: &'static str, why: &str) {
        let key = format!("PERF|{label}");
        let now = self.ms();
        if let Some(&i) = self.index.get(&key) {
            let worse = self.entries[i].stat.as_ref().is_some_and(|s| value > s.max);
            let context = worse.then(|| self.context_because(why));
            let e = &mut self.entries[i];
            e.count = e.count.saturating_add(1);
            e.last_ms = now;
            if let Some(s) = e.stat.as_mut() {
                s.sum += value;
                if let Some(context) = context {
                    s.max = value;
                    s.at_max = context;
                    self.dirty = true;
                }
            }
            if e.count.is_power_of_two() {
                self.dirty = true;
            }
            return;
        }
        if self.entries.len() >= MAX_ENTRIES {
            self.dropped += 1;
            return;
        }
        let at_max = self.context_because(why);
        self.index.insert(key, self.entries.len());
        self.entries.push(Entry {
            level: Level::Perf,
            text: label.to_string(),
            latest: None,
            count: 1,
            first_ms: now,
            last_ms: now,
            stat: Some(Stat { unit, sum: value, max: value, at_max }),
        });
        self.dirty = true;
    }

    fn sample_memory(&mut self) {
        if let Some(rss) = crate::perf::rss_bytes() {
            self.peak_rss = crate::perf::peak_rss_bytes().unwrap_or(rss).max(self.peak_rss);
            if rss >= self.peak_context_rss + GB / 2 {
                self.peak_context_rss = rss;
                self.peak_context = self.context_with_memory();
                self.dirty = true;
            }
            // Report each doubling once: 1, 2, 4, 8, 16 GB.
            for bit in 0..5u32 {
                let mark = 1u32 << bit;
                if rss >= GB * mark as u64 && self.rss_marks & mark == 0 {
                    self.rss_marks |= mark;
                    let context = self.context_with_memory();
                    self.add(Level::Info, format!("process memory passed {mark} GB ({context})"));
                }
            }
        }
        if let (Some(avail), Some(total)) = (read_meminfo_kb("MemAvailable"), read_meminfo_kb("MemTotal")) {
            let (avail, total) = (avail * 1024, total * 1024);
            if !self.low_mem_reported && avail < (total / 12).max(512 * 1024 * 1024) {
                self.low_mem_reported = true;
                let context = self.context_with_memory();
                self.record(
                    Level::Warn,
                    format!("system memory low: {} free of {} ({context})", crate::perf::format_bytes(avail), crate::perf::format_bytes(total)),
                    MAX_CHARS,
                );
            }
        }
    }

    fn render(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("# inku diagnostic log of one run. Times are since launch; messages that differ only in numbers are one line (xN).\n");
        let count = |level| self.entries.iter().filter(|e| e.level == level).count();
        let _ = writeln!(
            out,
            "summary: {} kinds of error, {} of warning, {} of slowness{}",
            count(Level::Error),
            count(Level::Warn),
            count(Level::Perf),
            if enabled() { "" } else { " (slowness and events are only logged with Settings > Diagnostic log on)" }
        );
        for (key, value) in &self.facts {
            let _ = writeln!(out, "{key}: {value}");
        }
        let gpu = crate::perf::gpu_info();
        let _ = writeln!(out, "gpu: {}", if gpu.is_empty() { "none (CPU engines) or still starting" } else { gpu.as_str() });
        let _ = writeln!(out, "peak process memory: {}", crate::perf::format_bytes(self.peak_rss));
        if !self.peak_context.is_empty() {
            let _ = writeln!(out, "peak memory state (last new high): {}", self.peak_context);
        }
        let _ = writeln!(
            out,
            "end: {}",
            self.ended.as_deref().unwrap_or("not recorded (still running, or the app crashed / was killed)")
        );
        if self.dropped > 0 {
            let _ = writeln!(out, "note: {} further distinct entries were dropped (log full)", self.dropped);
        }
        for (title, levels) in [
            ("problems", &[Level::Error, Level::Warn][..]),
            ("slow (count, average, worst, and what was going on at the worst one)", &[Level::Perf]),
            ("events", &[Level::Info]),
        ] {
            let mut entries = self.entries.iter().filter(|e| levels.contains(&e.level)).peekable();
            if entries.peek().is_none() {
                continue;
            }
            let _ = writeln!(out, "\n== {title} ==");
            for e in entries {
                let _ = write!(out, "+{:.1}s {:<5} ", e.first_ms as f64 / 1000.0, e.level.label());
                match &e.stat {
                    Some(s) => {
                        let _ = write!(
                            out,
                            "{}: x{} avg {:.1}{u} worst {:.1}{u} | worst at: {}",
                            e.text,
                            e.count,
                            s.sum / e.count as f64,
                            s.max,
                            s.at_max,
                            u = s.unit
                        );
                    }
                    None if e.count > 1 => {
                        let _ = write!(out, "x{} (last +{:.1}s) {}", e.count, e.last_ms as f64 / 1000.0, e.text);
                        if let Some(latest) = &e.latest {
                            let _ = write!(out, "  [the last: {latest}]");
                        }
                    }
                    None => out.push_str(&e.text),
                }
                out.push('\n');
            }
        }
        let actions = crate::actions::list();
        if !actions.is_empty() {
            let _ = write!(out, "\n== what the user did last ==\n{actions}");
        }
        out
    }

    /// Rewrite the whole (small) file. A failure turns logging off instead of nagging.
    fn write(&mut self) {
        self.dirty = false;
        self.last_write = Some(Instant::now());
        if self.no_file {
            return;
        }
        if self.file.is_none() {
            match log_dir().ok_or_else(|| std::io::Error::other("no cache folder")).and_then(|dir| open_log(&dir)) {
                Ok(file) => self.file = Some(file),
                Err(error) => {
                    eprintln!("[inku] no diagnostic log, cannot open it: {error}");
                    self.no_file = true;
                    return;
                }
            }
        }
        let text = self.render();
        let Some(file) = self.file.as_mut() else { return };
        let result = (|| -> std::io::Result<()> {
            file.set_len(0)?;
            file.rewind()?;
            file.write_all(text.as_bytes())
        })();
        if let Err(error) = result {
            eprintln!("[inku] diagnostic log disabled, cannot write it: {error}");
            self.file = None;
            self.no_file = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn log() -> Log {
        Log { no_file: true, ..Log::new() }
    }

    #[test]
    fn old_logs_go_but_never_one_in_use() {
        let dir = std::env::temp_dir().join(format!("inku-log-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let day = |n: usize| std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(86_400 * n as u64);
        let old = |n: usize| {
            let file = File::create(dir.join(format!("inku-day{n:02}-1.log"))).unwrap();
            file.set_modified(day(n)).unwrap();
            file
        };
        let in_use = old(1); // the oldest, still open in another inku
        in_use.lock().unwrap();
        for n in 2..=KEEP_FILES + 3 {
            old(n);
        }
        std::fs::write(dir.join("else.txt"), "").unwrap();

        let mut l = Log { file: Some(open_log(&dir).unwrap()), ..Log::new() };
        l.add(Level::Info, "this run".into());
        l.write();

        let left = |n: usize| dir.join(format!("inku-day{n:02}-1.log")).exists();
        assert!(left(1), "in use");
        assert!(!left(2) && !left(3) && !left(4), "the oldest go");
        assert!((5..=KEEP_FILES + 3).all(left), "the newest stay");
        assert!(dir.join("else.txt").exists());
        let own = dir.join(format!("inku-unknown-time-{}.log", std::process::id()));
        assert!(std::fs::read_to_string(own).unwrap().contains("this run"));

        // Closed, it goes like any other.
        drop(in_use);
        keep_newest(&dir, "inku-", ".log");
        assert!(!left(1));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn identical_messages_are_merged() {
        let mut l = log();
        assert!(l.add(Level::Warn, "gpu lost".into()));
        assert!(!l.add(Level::Warn, "gpu lost".into()));
        assert!(!l.add(Level::Warn, "gpu lost".into()));
        assert!(l.add(Level::Error, "gpu lost".into())); // a different level is a different entry
        assert_eq!(l.entries.len(), 2);
        assert_eq!(l.entries[0].count, 3);
        assert!(l.render().contains("x3 (last"));
    }

    #[test]
    fn repeats_only_dirty_at_powers_of_two() {
        let mut l = log();
        l.add(Level::Info, "x".into());
        l.dirty = false;
        l.add(Level::Info, "x".into()); // count 2
        assert!(l.dirty);
        l.dirty = false;
        l.add(Level::Info, "x".into()); // count 3
        assert!(!l.dirty);
    }

    #[test]
    fn metrics_merge_into_one_line_with_worst() {
        let mut l = log();
        l.metric("canvas draw >33ms", 40.0, "ms", "");
        l.metric("canvas draw >33ms", 120.0, "ms", "uploading");
        l.metric("canvas draw >33ms", 50.0, "ms", "");
        assert_eq!(l.entries.len(), 1);
        let text = l.render();
        assert!(text.contains("x3 avg 70.0ms worst 120.0ms | worst at: uploading; "), "{text}");
    }

    #[test]
    fn events_that_differ_in_numbers_are_one_line_with_the_first_and_the_last() {
        let mut l = log();
        for tiles in [37, 40, 202] {
            l.add(Level::Info, format!("residency complete: {tiles} tiles, 1.{tiles} GB"));
        }
        let text = l.render();
        assert_eq!(l.entries.len(), 1);
        assert!(text.contains("37 tiles, 1.37 GB  [the last: residency complete: 202 tiles, 1.202 GB]"), "{text}");
        assert_ne!(shape("panicked at a.rs:10: x"), shape("panicked at a.rs:20: x"));
        assert_ne!(shape("no RGBA16F"), shape("no RGBA8F"));
    }

    #[test]
    fn events_are_bounded_and_leave_room_for_problems() {
        let mut l = log();
        let name = |i: usize| "x".repeat(i + 1);
        for i in 0..MAX_INFO + 20 {
            l.add(Level::Info, name(i));
        }
        assert_eq!((l.entries.len(), l.dropped), (MAX_INFO, 20));
        assert!(l.add(Level::Error, "the real problem".into()));
        for i in 0..MAX_ENTRIES {
            l.add(Level::Warn, name(i));
        }
        assert_eq!(l.entries.len(), MAX_ENTRIES);
        let text = l.render();
        assert!(text.find("the real problem") < text.find("== events"), "problems come first");
    }

    #[test]
    fn paths_and_newlines_are_scrubbed() {
        let text = clean("cannot open /home/me/art/secret.ink: denied\nretry", 300);
        assert!(!text.contains("secret") && !text.contains('\n'), "{text}");
        assert!(text.contains("<path>"));
        assert_eq!(clean(&"a".repeat(500), 10).chars().count(), 11);
    }
}
