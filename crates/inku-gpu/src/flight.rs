//! The GPU flight recorder: every submit to the shared queue goes through `GpuContext::submit`
//! with a name (and optional detail), so that when the GPU hangs or the device is lost we know
//! what was running. Kept: the last submits with when each was sent and finished, and (while the
//! diagnostic log is on) GPU memory once a second, from the kernel's per-client figures
//! (`/proc/self/fdinfo`: VRAM, GTT, evicted VRAM, GPU busy time) and the card's totals (sysfs).
//!
//! While submits are timed (`timed`: the log is on, or a benchmark runs), a thread polls the
//! device every few ms while work is in flight, so each submit's finish time is known within that
//! (another thread, which never touches the device, takes the results in: a poll can block behind
//! a wait on a hung GPU); its GPU time is estimated as finish minus the later of its send and the
//! previous submit's finish (one queue: they run in order). A long wait is then named after the
//! submit that took most of it (`waited_for`).
//! - A submit over `SLOW_MS` is a log metric per name; over `VERY_SLOW_MS` a warning with its
//!   detail and the memory.
//! - Work in flight for over `STUCK_MS` (the kernel kills a job after a few seconds) writes a
//!   report file beside the log (`gpu-report-*.txt`): in flight, recent, memory history. So does
//!   the first finished submit over it (once per run).
//! - A lost device (`set_device_lost_callback`, see `lost`) writes the same report and stops the
//!   threads.

use std::{
    collections::{HashMap, VecDeque},
    fmt::Write as _,
    path::PathBuf,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use crate::GpuContext;

/// Submits kept for the report.
const KEEP: usize = 400;
/// A submit slower than this is a log metric (per name).
const SLOW_MS: f64 = 100.0;
/// A submit slower than this is a warning with its detail and the memory.
const VERY_SLOW_MS: f64 = 500.0;
/// Work in flight this long writes a report (once per stuck submit).
const STUCK_MS: u64 = 1000;
/// Memory samples kept (one a second).
const MEMORY_HISTORY: usize = 60;

struct Entry {
    seq: u64,
    label: &'static str,
    detail: String,
    thread: String,
    commands: usize,
    sent: Instant,
    done: Option<Instant>,
    /// Estimated GPU time (see the module notes), once done.
    gpu_ms: Option<f64>,
}

struct Recorder {
    entries: VecDeque<Entry>,
    next: u64,
    /// When the last finished submit finished (the next one starts no earlier).
    last_done: Option<Instant>,
    /// The stuck submit already reported (one report each).
    reported_stuck: Option<u64>,
    memory: VecDeque<(Instant, String)>,
    started: Instant,
}

static RECORDER: Mutex<Option<Recorder>> = Mutex::new(None);
/// Finished submits, by the completion callbacks (apart from `RECORDER`: a callback may fire
/// inside `queue.submit`, while `RECORDER` is held).
static DONE: Mutex<VecDeque<(u64, Instant)>> = Mutex::new(VecDeque::new());
/// Submits are timed without the log too (`time_submits`).
static TIMED: AtomicBool = AtomicBool::new(false);
/// A finished submit over `STUCK_MS` was reported (once per run).
static SLOW_REPORTED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// Work built on this thread since its last submit (`note_next_submit`).
    static NOTES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Time every submit from now on, log or not: for a benchmark, whose waits then say what for.
pub fn time_submits() {
    TIMED.store(true, Relaxed);
}

/// Whether the finish times are real. (Without the poller a submit counts as finished when the
/// next one is sent: a pause between two looked like seconds of GPU work.)
fn timed() -> bool {
    TIMED.load(Relaxed) || inku_diag::log::enabled()
}

/// Note work that is queued now and sent with a later submit from this thread (commands held
/// back to ride along with others): that submit's report line carries it.
pub fn note_next_submit(note: String) {
    NOTES.with_borrow_mut(|notes| {
        if notes.len() < 16 {
            notes.push(note);
        }
    });
}

fn with<R>(f: impl FnOnce(&mut Recorder) -> R) -> R {
    let mut guard = RECORDER.lock().unwrap_or_else(|e| e.into_inner());
    let recorder = guard.get_or_insert_with(|| Recorder {
        entries: VecDeque::with_capacity(KEEP),
        next: 0,
        last_done: None,
        reported_stuck: None,
        memory: VecDeque::with_capacity(MEMORY_HISTORY),
        started: Instant::now(),
    });
    f(recorder)
}

use crate::lost::{declare_lost, device_lost};

/// How long the GPU has been on the oldest unfinished submit (zero when none is in flight).
pub(crate) fn stalled_for() -> Duration {
    settle();
    with(|r| {
        let Some(oldest) = r.entries.iter().find(|e| e.done.is_none()) else { return Duration::ZERO };
        r.last_done.map_or(oldest.sent, |d| d.max(oldest.sent)).elapsed()
    })
}

/// What a wait since `since`, just over, was for, as the name of a part (see `inku_diag::part`):
/// "wait for the GPU: " and the submits' label that took most of it. None if submits are not
/// `timed`. (A name is kept for good, there is one per label.)
pub(crate) fn waited_for(since: Instant) -> Option<&'static str> {
    static NAMES: Mutex<Vec<(&'static str, &'static str)>> = Mutex::new(Vec::new());
    if !timed() {
        return None;
    }
    settle();
    let mut by_label: HashMap<&'static str, f64> = HashMap::new();
    with(|r| {
        for (e, done) in r.entries.iter().filter_map(|e| Some((e, e.done.filter(|&done| done >= since)?))) {
            let within = (done - since).as_secs_f64() * 1000.0;
            *by_label.entry(e.label).or_default() += e.gpu_ms.unwrap_or(0.0).min(within);
        }
    });
    let label = by_label.into_iter().max_by(|a, b| a.1.total_cmp(&b.1))?.0;
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, name)) = names.iter().find(|(l, _)| *l == label) {
        return Some(name);
    }
    let name: &'static str = Box::leak(format!("wait for the GPU: {label}").into_boxed_str());
    names.push((label, name));
    Some(name)
}

impl GpuContext {
    /// Submit `commands` to the shared queue, recorded under `label` (see the module notes). None: it never reached the driver.
    pub fn submit(&self, label: &'static str, commands: impl IntoIterator<Item = wgpu::CommandBuffer>) -> Option<wgpu::SubmissionIndex> {
        self.submit_with(label, String::new(), commands)
    }

    /// `submit`, with a detail for the report (sizes, counts: build it only when cheap).
    pub fn submit_with(&self, label: &'static str, detail: String, commands: impl IntoIterator<Item = wgpu::CommandBuffer>) -> Option<wgpu::SubmissionIndex> {
        let _part = inku_diag::part("GPU submit");
        let commands: Vec<wgpu::CommandBuffer> = commands.into_iter().collect();
        let thread = std::thread::current().name().unwrap_or("unnamed").to_string();
        let notes = NOTES.with_borrow_mut(std::mem::take);
        let detail = if notes.is_empty() { detail } else { format!("{detail} [built since this thread's last submit: {}]", notes.join("; ")) };
        // (Held across the submit: the queue's order is the recorder's.)
        with(|r| {
            let seq = r.next;
            r.next += 1;
            let count = commands.len();
            let index = self.queue.submit(commands);
            self.queue.on_submitted_work_done(move || {
                let mut done = DONE.lock().unwrap_or_else(|e| e.into_inner());
                if done.len() >= KEEP {
                    done.pop_front(); // (nobody takes them in while nothing is timed)
                }
                done.push_back((seq, Instant::now()));
            });
            if r.entries.len() >= KEEP {
                r.entries.pop_front();
            }
            r.entries.push_back(Entry { seq, label, detail, thread, commands: count, sent: Instant::now(), done: None, gpu_ms: None });
            index
        })
    }
}

/// Install the device-lost report and start the watcher (once, at device creation).
pub(crate) fn install(context: &Arc<GpuContext>) {
    context.device.set_device_lost_callback(|reason, message| {
        if reason == wgpu::DeviceLostReason::Unknown {
            declare_lost(&message);
        }
    });
    let weak = Arc::downgrade(context);
    let _ = std::thread::Builder::new().name("inku-gpu-poll".into()).spawn(move || poll(weak));
    let _ = std::thread::Builder::new().name("inku-gpu-watch".into()).spawn(watch);
}

/// Polls the device while work is in flight, so the completion callbacks fire on time. (It can
/// block behind another thread's wait on a hung GPU: `watch` never touches the device.)
fn poll(context: Weak<GpuContext>) {
    loop {
        if device_lost() {
            return;
        }
        let in_flight = timed() && with(|r| r.entries.iter().any(|e| e.done.is_none()));
        if in_flight {
            let Some(context) = context.upgrade() else { return };
            if !context.poll() {
                return;
            }
        }
        std::thread::sleep(Duration::from_millis(if in_flight { 3 } else { 50 }));
    }
}

/// Takes the completions in, samples the memory, reports work stuck on the GPU.
fn watch() {
    let mut last_memory: Option<Instant> = None;
    loop {
        if !inku_diag::log::enabled() {
            std::thread::sleep(Duration::from_millis(250));
            continue;
        }
        settle();
        if last_memory.is_none_or(|t| t.elapsed() >= Duration::from_secs(1)) {
            last_memory = Some(Instant::now());
            let sample = memory_line();
            with(|r| {
                if r.memory.len() >= MEMORY_HISTORY {
                    r.memory.pop_front();
                }
                r.memory.push_back((Instant::now(), sample));
            });
        }
        let stuck = with(|r| {
            let oldest = r.entries.iter().find(|e| e.done.is_none())?;
            let busy_since = r.last_done.map_or(oldest.sent, |d| d.max(oldest.sent));
            (busy_since.elapsed() >= Duration::from_millis(STUCK_MS) && r.reported_stuck != Some(oldest.seq)).then(|| {
                r.reported_stuck = Some(oldest.seq);
                (oldest.label, oldest.detail.clone(), busy_since.elapsed())
            })
        });
        if let Some((label, detail, busy)) = stuck {
            let path = write_report(&format!("GPU busy for {} ms on one submit: {label} {detail}", busy.as_millis()));
            inku_diag::log::warn(format!(
                "GPU busy for over {STUCK_MS} ms on one submit: {label} {detail}; report: {}",
                beside_log(path)
            ));
        }
        if device_lost() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Take the finished submits in, estimate their GPU time, log the slow ones.
fn settle() {
    let done = std::mem::take(&mut *DONE.lock().unwrap_or_else(|e| e.into_inner()));
    if done.is_empty() {
        return;
    }
    let mut slow: Vec<(&'static str, String, f64)> = Vec::new();
    with(|r| {
        for (seq, at) in done {
            // (A callback fires once everything sent before it finished: earlier ones too.)
            let mut last = r.last_done;
            for e in r.entries.iter_mut().filter(|e| e.seq <= seq && e.done.is_none()) {
                let start = last.map_or(e.sent, |d| d.max(e.sent));
                let ms = at.saturating_duration_since(start).as_secs_f64() * 1000.0;
                e.done = Some(at);
                e.gpu_ms = Some(ms);
                last = Some(at);
                if ms >= SLOW_MS && timed() {
                    slow.push((e.label, e.detail.clone(), ms));
                }
            }
            r.last_done = Some(r.last_done.map_or(at, |d| d.max(at)));
        }
    });
    let worst = slow.iter().map(|s| s.2).fold(0.0, f64::max);
    if worst >= STUCK_MS as f64 && !SLOW_REPORTED.swap(true, Relaxed) {
        let (label, detail, ms) = slow.iter().find(|s| s.2 == worst).cloned().unwrap_or_default();
        if let Some(path) = write_report(&format!("one submit took {ms:.0} ms on the GPU: {label} {detail}")) {
            inku_diag::log::warn(format!("GPU submit over {STUCK_MS} ms; report: {}", beside_log(Some(path))));
        }
    }
    for (label, detail, ms) in slow {
        inku_diag::log::metric(&format!("GPU submit > {SLOW_MS} ms: {label}"), ms, "ms");
        if ms >= VERY_SLOW_MS {
            inku_diag::log::warn(format!("GPU submit took {ms:.0} ms: {label} {detail}; {}", memory_line()));
        }
    }
}

/// A report as the log names it: its folder is the log's own (and the log keeps no paths).
pub(crate) fn beside_log(report: Option<PathBuf>) -> String {
    report.as_ref().and_then(|p| p.file_name()).map_or("(not written)".into(), |name| format!("{} beside this log", name.display()))
}

/// The report: what was in flight, the last submits, the memory history.
pub(crate) fn write_report(headline: &str) -> Option<PathBuf> {
    settle();
    let now = Instant::now();
    let mut out = String::new();
    let _ = writeln!(out, "inku GPU report: {headline}\n");
    let _ = writeln!(out, "memory now: {}\n", memory_line());
    with(|r| {
        let at = |t: Instant| format!("+{:.3}s", t.saturating_duration_since(r.started).as_secs_f64());
        let _ = writeln!(out, "now {}", at(now));
        let _ = writeln!(out, "\n== in flight (oldest first: the first one is what the GPU was running) ==");
        for e in r.entries.iter().filter(|e| e.done.is_none()) {
            let _ = writeln!(
                out,
                "#{} sent {} ({} ms ago) [{}] {} ({} cmd) {}",
                e.seq,
                at(e.sent),
                now.saturating_duration_since(e.sent).as_millis(),
                e.thread,
                e.label,
                e.commands,
                e.detail
            );
        }
        let _ = writeln!(out, "\n== finished, newest last (gpu ms = estimate) ==");
        for e in r.entries.iter().filter(|e| e.done.is_some()) {
            let _ = writeln!(
                out,
                "#{} sent {} gpu {:.1} ms [{}] {} ({} cmd) {}",
                e.seq,
                at(e.sent),
                e.gpu_ms.unwrap_or(0.0),
                e.thread,
                e.label,
                e.commands,
                e.detail
            );
        }
        let _ = writeln!(out, "\n== memory, once a second (inku's clients, then the card) ==");
        for (t, line) in &r.memory {
            let _ = writeln!(out, "{} {line}", at(*t));
        }
    });
    let dir = inku_diag::log::log_dir()?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    // (The process too: a driver reset hits every open inku in the same second.)
    let path = dir.join(format!("gpu-report-{stamp}-{}.txt", std::process::id()));
    std::fs::create_dir_all(&dir).ok()?;
    std::fs::write(&path, out).ok()?;
    inku_diag::log::keep_newest(&dir, "gpu-report-", ".txt");
    eprintln!("[inku] GPU report written: {}", path.display());
    Some(path)
}

// ---- memory (Linux) ---------------------------------------------------------------------------

/// One line: each of this process's DRM clients (VRAM resident / requested, evicted, GTT, GPU
/// busy time), then the card's VRAM and GTT in use. Empty where the kernel does not say.
pub fn memory_line() -> String {
    let mut parts = Vec::new();
    for client in drm_clients() {
        parts.push(client);
    }
    if let Some(card) = card_memory() {
        parts.push(card);
    }
    if parts.is_empty() { "memory: unknown".into() } else { parts.join(" | ") }
}

impl GpuContext {
    /// What holds this device's memory (of both kinds, video and the machine's), by label: the
    /// biggest few, and what is reserved but empty. Empty where the backend does not say.
    pub fn memory_holders(&self) -> String {
        let Some(report) = self.device.generate_allocator_report() else { return String::new() };
        let mut by_name: HashMap<&str, (u64, u32)> = HashMap::new();
        for a in &report.allocations {
            let held = by_name.entry(&a.name).or_default();
            *held = (held.0 + a.size, held.1 + 1);
        }
        let mut held: Vec<_> = by_name.into_iter().collect();
        held.sort_unstable_by_key(|(_, (bytes, _))| std::cmp::Reverse(*bytes));
        let mut parts: Vec<String> = held.iter().take(6).map(|(name, (bytes, n))| format!("{name} {} MB in {n}", bytes >> 20)).collect();
        parts.push(format!("reserved and empty {} MB", report.total_reserved_bytes.saturating_sub(report.total_allocated_bytes) >> 20));
        parts.join(", ")
    }
}

fn kib(value: &str) -> Option<u64> {
    let mut it = value.split_whitespace();
    let n: u64 = it.next()?.parse().ok()?;
    Some(match it.next() {
        Some("KiB") => n,
        Some("MiB") => n << 10,
        Some("GiB") => n << 20,
        _ => n >> 10,
    })
}

fn mib(kib: u64) -> String {
    format!("{} MiB", kib >> 10)
}

/// This process's DRM clients (one per opened device file, deduplicated by client id).
fn drm_clients() -> Vec<String> {
    let Ok(dir) = std::fs::read_dir("/proc/self/fdinfo") else { return Vec::new() };
    let mut seen = Vec::new();
    let mut out = Vec::new();
    for entry in dir.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
        if !text.contains("drm-driver:") {
            continue;
        }
        let field = |key: &str| text.lines().find_map(|l| l.strip_prefix(key).map(|v| v.trim().to_string()));
        let Some(id) = field("drm-client-id:") else { continue };
        if seen.contains(&id) {
            continue;
        }
        seen.push(id.clone());
        let k = |key: &str| field(key).and_then(|v| kib(&v)).unwrap_or(0);
        let busy_ms = field("drm-engine-gfx:").and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok()).unwrap_or(0) / 1_000_000;
        out.push(format!(
            "client {id}: vram {} (requested {}, evicted {}), gtt {}, gfx busy {busy_ms} ms",
            mib(k("drm-resident-vram:")),
            mib(k("amd-requested-vram:")),
            mib(k("amd-evicted-vram:")),
            mib(k("drm-resident-gtt:")),
        ));
    }
    out
}

/// A card's video memory in bytes (see `video_memory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoMemory {
    pub total: u64,
    /// In use, by every program.
    pub used: u64,
    /// What the rest of the system uses: `used` less this process's own.
    pub others: u64,
}

/// Video memory now, from the kernel (Linux, amdgpu and others that report it); every client of
/// this process counts as its own: wgpu and GTK's renderer. None where the kernel does not say.
pub fn video_memory() -> Option<VideoMemory> {
    let read = |dir: &PathBuf, name: &str| std::fs::read_to_string(dir.join(name)).ok()?.trim().parse::<u64>().ok();
    let (total, card) = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .flatten()
        .map(|e| e.path().join("device"))
        .filter_map(|dir| Some((read(&dir, "mem_info_vram_total")?, dir)))
        .max_by_key(|(total, _)| *total)?;
    let used = read(&card, "mem_info_vram_used")?;
    let mut seen = Vec::new();
    let mut own_kib = 0u64;
    for entry in std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten() {
        let Ok(text) = std::fs::read_to_string(entry.path()) else { continue };
        let field = |key: &str| text.lines().find_map(|l| l.strip_prefix(key).map(|v| v.trim().to_string()));
        let Some(id) = field("drm-client-id:") else { continue };
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        own_kib += field("drm-resident-vram:").and_then(|v| kib(&v)).unwrap_or(0);
    }
    Some(VideoMemory { total, used, others: used.saturating_sub(own_kib << 10) })
}

/// How old `video_memory_lately`'s figures may be before they are read again.
const LATELY: Duration = Duration::from_secs(2);

/// `video_memory` as last read. Old figures are read again on a thread, for the next who asks: it takes 3 ms, most of a
/// frame at 240 Hz. (Only the very first are waited for.)
pub fn video_memory_lately() -> Option<VideoMemory> {
    static READ: Mutex<Option<(Instant, Option<VideoMemory>)>> = Mutex::new(None);
    let lock = || READ.lock().unwrap_or_else(|e| e.into_inner());
    let mut read = lock();
    let (at, memory) = read.get_or_insert_with(|| (Instant::now(), video_memory()));
    if at.elapsed() >= LATELY {
        *at = Instant::now(); // (nobody else starts a thread meanwhile)
        std::thread::spawn(move || {
            let now = video_memory();
            *lock() = Some((Instant::now(), now));
        });
    }
    *memory
}

/// The card with the most VRAM: VRAM and GTT in use over their totals.
fn card_memory() -> Option<String> {
    let read = |dir: &PathBuf, name: &str| std::fs::read_to_string(dir.join(name)).ok()?.trim().parse::<u64>().ok();
    let card = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .flatten()
        .map(|e| e.path().join("device"))
        .filter_map(|dir| Some((read(&dir, "mem_info_vram_total")?, dir)))
        .max_by_key(|(total, _)| *total)?
        .1;
    let gib = |b: u64| format!("{:.2}", b as f64 / (1u64 << 30) as f64);
    Some(format!(
        "card: vram {}/{} GiB, gtt {}/{} GiB",
        gib(read(&card, "mem_info_vram_used")?),
        gib(read(&card, "mem_info_vram_total")?),
        gib(read(&card, "mem_info_gtt_used").unwrap_or(0)),
        gib(read(&card, "mem_info_gtt_total").unwrap_or(0)),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_parse_as_the_kernel_writes_them() {
        assert_eq!(kib("4104 KiB"), Some(4104));
        assert_eq!(kib("21 MiB"), Some(21 << 10));
        assert_eq!(kib("0"), Some(0));
        assert_eq!(kib(""), None);
    }

    #[test]
    fn submits_are_recorded_and_finish() {
        let Some(context) = crate::test_context() else { return };
        let before = Instant::now();
        let encoder = context.device.create_command_encoder(&Default::default());
        let index = context.submit_with("test submit", "detail".into(), [encoder.finish()]);
        let _ = context.device.poll(wgpu::PollType::Wait { submission_index: index, timeout: None });
        settle();
        assert!(with(|r| r.entries.iter().any(|e| e.label == "test submit" && e.done.is_some())));
        assert!(timed() || waited_for(before).is_none(), "no guess without real times");
        time_submits();
        // (Another test's submit may have taken longer meanwhile: some name there is.)
        assert!(waited_for(before).is_some_and(|name| name.starts_with("wait for the GPU: ")));
        assert!(waited_for(Instant::now()).is_none(), "nothing finished since");
    }
}
