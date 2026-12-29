//! The machine and its environment: the settings a run is pinned to, where output goes,
//! CPU lists, memory, the renderer, and the context block every report starts with.

use super::*;

/// `INKU_BENCH_UNCAPPED=1`: frames are rendered back to back, never presented (see the header).
pub(super) fn uncapped() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("INKU_BENCH_UNCAPPED").is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0"))
}

/// `INKU_BENCH_HZ=N`: capped runs paced by the app at N Hz, whatever monitor the window is on
/// (see the header; None: unset, or uncapped).
pub(super) fn cap_hz() -> Option<f64> {
    let v = std::env::var("INKU_BENCH_HZ").ok()?;
    let v = v.trim();
    if v.is_empty() || uncapped() {
        return None;
    }
    match v.parse::<f64>() {
        Ok(hz) if hz > 0.0 => Some(hz),
        _ => {
            eprintln!("inku bench: INKU_BENCH_HZ={v} is not a refresh rate in Hz");
            std::process::exit(2);
        }
    }
}

/// `INKU_BENCH_SIZE=WxH`: the window size of paced runs, in device pixels (default 2560x1440).
pub(super) fn bench_size() -> (i32, i32) {
    let Ok(v) = std::env::var("INKU_BENCH_SIZE") else { return (2560, 1440) };
    let parsed = v.trim().split_once('x').and_then(|(w, h)| Some((w.trim().parse::<i32>().ok()?, h.trim().parse::<i32>().ok()?)));
    match parsed {
        Some((w, h)) if w >= 320 && h >= 240 => (w, h),
        _ => {
            eprintln!("inku bench: INKU_BENCH_SIZE={v} is not a size like 2560x1440");
            std::process::exit(2);
        }
    }
}

/// While a benchmark runs, the window ignores the person at the computer: pointer, pen, touch,
/// scroll and keyboard input never reach a widget (the scripted run drives the canvas and the
/// panels directly, not through events). Closing the window (the compositor's close) still quits.
///
/// A capture-phase controller on the window sees every event before any widget inside it. Other
/// controllers on the window itself may run before or after it, so this is installed both
/// before the window gets any (right after it is made) and after it has all of them.
pub fn lock_input(window: &impl IsA<gtk::Widget>) {
    use gdk::EventType as E;
    let block = gtk::EventControllerLegacy::new();
    block.set_propagation_phase(gtk::PropagationPhase::Capture);
    block.connect_event(|_, ev| match ev.event_type() {
        E::ButtonPress
        | E::ButtonRelease
        | E::MotionNotify
        | E::Scroll
        | E::KeyPress
        | E::KeyRelease
        | E::TouchBegin
        | E::TouchUpdate
        | E::TouchEnd
        | E::TouchCancel
        | E::TouchpadSwipe
        | E::TouchpadPinch
        | E::TouchpadHold
        | E::PadButtonPress
        | E::PadButtonRelease
        | E::PadRing
        | E::PadStrip
        | E::PadGroupMode
        | E::ProximityIn
        | E::ProximityOut => glib::Propagation::Stop,
        _ => glib::Propagation::Proceed,
    });
    window.add_controller(block);
}

/// Whether the run keeps the user's settings (`INKU_BENCH_SETTINGS=user`); otherwise defaults.
pub fn user_settings() -> bool {
    std::env::var("INKU_BENCH_SETTINGS").is_ok_and(|v| v.trim() == "user")
}

/// A flag variable that is set, not empty and not "0".
pub(super) fn env_on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

/// Peak resident memory since the last `reset_peak` (Linux `VmHWM`), in bytes.
pub(super) fn peak_rss() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: u64 = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?.split_whitespace().next()?.parse().ok()?;
    Some(kb * 1024)
}

/// Start measuring peak memory afresh (writing 5 to clear_refs resets `VmHWM`).
pub(super) fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

pub(super) fn renderer_name(window: &gtk::Window) -> String {
    window
        .renderer()
        .map_or_else(|| "unknown".to_string(), |r| r.type_().name().to_string())
}

pub(super) fn path_var(name: &str) -> Option<std::path::PathBuf> {
    std::env::var_os(name).filter(|v| !v.is_empty()).map(std::path::PathBuf::from)
}

/// `INKU_BENCH_DIR`: one directory for everything a run writes (report.txt, results.tsv,
/// shots/, frames/).
pub(super) fn bench_dir() -> Option<std::path::PathBuf> {
    path_var("INKU_BENCH_DIR")
}

/// Where screenshots go: `INKU_BENCH_SHOTS`, else `INKU_BENCH_DIR/shots`; None = not taken.
pub(super) fn shots_dir() -> Option<std::path::PathBuf> {
    path_var("INKU_BENCH_SHOTS").or_else(|| bench_dir().map(|d| d.join("shots")))
}

/// `INKU_BENCH_FRAMES=1`: per-frame tables, beside the report.
pub(super) fn frames_dir() -> Option<std::path::PathBuf> {
    if !env_on("INKU_BENCH_FRAMES") {
        return None;
    }
    let out = out_path();
    Some(bench_dir().map_or_else(|| out.with_extension("frames"), |d| d.join("frames")))
}

/// The text report: `INKU_BENCH_OUT`, else `INKU_BENCH_DIR/report.txt`, else
/// `~/.cache/inku/bench-<unix time>.txt` (the time fixed once per process).
pub(super) fn out_path() -> std::path::PathBuf {
    static STAMP: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    if let Some(p) = path_var("INKU_BENCH_OUT") {
        return p;
    }
    if let Some(d) = bench_dir() {
        return d.join("report.txt");
    }
    let secs = *STAMP.get_or_init(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs()));
    glib::user_cache_dir().join("inku").join(format!("bench-{secs}.txt"))
}

/// The results as data: `INKU_BENCH_DIR/results.tsv`, else the report's name with `.tsv`.
pub(super) fn tsv_path() -> std::path::PathBuf {
    bench_dir().map_or_else(|| out_path().with_extension("tsv"), |d| d.join("results.tsv"))
}

/// Every environment variable the app or the benchmark reads; others named INKU_* are typos.
pub(super) const KNOWN_VARS: &[&str] = &[
    "INKU_BENCH",
    "INKU_BENCH_BRIEF",
    "INKU_BENCH_COMPARE",
    "INKU_BENCH_DIR",
    "INKU_BENCH_FRAMES",
    "INKU_BENCH_HZ",
    "INKU_BENCH_IMAGE",
    "INKU_BENCH_OUT",
    "INKU_BENCH_PLAN",
    "INKU_BENCH_REPEAT",
    "INKU_BENCH_SETTINGS",
    "INKU_BENCH_SHOTS",
    "INKU_BENCH_SIZE",
    "INKU_BENCH_SEED",
    "INKU_BENCH_STRETCH",
    "INKU_BENCH_TIMEOUT",
    "INKU_BENCH_UNCAPPED",
    "INKU_BENCH_VERIFY",
    "INKU_BENCH_VERIFY_FRAMES",
    "INKU_ASYNC_READBACK",
    "INKU_FREE_FRAMES",
    "INKU_FULL_RESIDENCY",
    "INKU_GPU_CANVAS",
    "INKU_GPU_FENCE",
    "INKU_GPU_LOSE",
    "INKU_GPU_STROKES",
    "INKU_SOUND",
    "INKU_SOUND_TRACE",
    "INKU_SHOWCASE",
];

/// "0-3,8,10-11" -> [0, 1, 2, 3, 8, 10, 11] (Linux CPU lists).
pub(super) fn parse_cpu_list(s: &str) -> Vec<usize> {
    s.trim()
        .split(',')
        .filter_map(|part| {
            let (a, b) = part.split_once('-').unwrap_or((part, part));
            Some(a.trim().parse::<usize>().ok()?..=b.trim().parse::<usize>().ok()?)
        })
        .flatten()
        .collect()
}

/// [0, 1, 2, 3, 8] -> "0-3,8".
pub(super) fn cpu_list(cpus: &[usize]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut i = 0;
    while i < cpus.len() {
        let mut j = i;
        while j + 1 < cpus.len() && cpus[j + 1] == cpus[j] + 1 {
            j += 1;
        }
        out.push(if i == j { cpus[i].to_string() } else { format!("{}-{}", cpus[i], cpus[j]) });
        i = j + 1;
    }
    out.join(",")
}

pub(super) fn read_trim(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string())
}

/// The run's context as meta (build, machine, display, environment) and what in it makes the
/// numbers less trustworthy (warnings).
pub(super) fn context(window: &gtk::ApplicationWindow, canvas: &InkCanvas, hz: f64) -> (Vec<(&'static str, String)>, Vec<String>) {
    let mut meta: Vec<(&'static str, String)> = Vec::new();
    let mut warn: Vec<String> = Vec::new();
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    meta.push(("version", env!("CARGO_PKG_VERSION").into()));
    meta.push(("commit", env!("INKU_GIT").into()));
    meta.push(("build", if cfg!(debug_assertions) { "debug" } else { "release" }.into()));
    meta.push(("started_unix", secs.to_string()));
    meta.push(("mode", if uncapped() { "uncapped" } else { "capped" }.into()));
    meta.push(("settings", if user_settings() { "user" } else { "defaults" }.into()));
    meta.push(("stretch", stats::num(stretch())));
    meta.push(("verify", format!("strokes={} frames={}", env_on("INKU_BENCH_VERIFY") as u8, env_on("INKU_BENCH_VERIFY_FRAMES") as u8)));
    if cfg!(debug_assertions) {
        warn.push("debug build: numbers are not comparable with release builds (use --release)".into());
    }

    // Machine.
    if let Some(model) = std::fs::read_to_string("/proc/cpuinfo").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("model name")).map(|m| m.trim_start_matches([' ', '\t', ':']).to_string())) {
        meta.push(("cpu", model));
    }
    meta.push(("kernel", read_trim("/proc/sys/kernel/osrelease").unwrap_or_else(|| "?".into())));
    let allowed = std::fs::read_to_string("/proc/self/status").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("Cpus_allowed_list:")).map(parse_cpu_list)).unwrap_or_default();
    meta.push(("cpus_allowed", cpu_list(&allowed)));
    // Hybrid CPUs (performance + efficiency cores): capped runs on the slow cores are noise.
    let max_freq: Vec<(usize, u64)> = (0..1024)
        .map_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists().then_some(c))
        .filter_map(|c| Some((c, read_trim(&format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"))?.parse().ok()?)))
        .collect();
    if let Some(top) = max_freq.iter().map(|f| f.1).max() {
        let fast: Vec<usize> = max_freq.iter().filter(|f| f.1 == top).map(|f| f.0).collect();
        if fast.len() < max_freq.len() {
            meta.push(("fast_cpus", cpu_list(&fast)));
            if allowed.iter().any(|c| !fast.contains(c)) {
                warn.push(format!("not pinned to the fastest cores: capped numbers swing with scheduling (run under `taskset -c {}`)", cpu_list(&fast)));
            }
        }
    }
    if let Some(g) = read_trim("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") {
        meta.push(("governor", g));
    }
    if let Some(p) = read_trim("/sys/firmware/acpi/platform_profile") {
        meta.push(("platform_profile", p));
    }
    if let Some(load) = read_trim("/proc/loadavg").and_then(|l| l.split_whitespace().next().and_then(|v| v.parse::<f64>().ok())) {
        meta.push(("load1", stats::num(load)));
        let n = std::thread::available_parallelism().map_or(4, |n| n.get()) as f64;
        if load > (n * 0.25).max(2.0) {
            warn.push(format!("busy machine at the start (load {load:.1}): other work skews the numbers"));
        }
    }
    meta.push(("gpu", inku_diag::perf::gpu_info()));

    // Display.
    meta.push(("display_hz", format!("{hz:.0}")));
    meta.push(("renderer", renderer_name(window.upcast_ref())));
    meta.push(("gtk", format!("{}.{}.{}", gtk::major_version(), gtk::minor_version(), gtk::micro_version())));
    meta.push(("window", format!("{}x{}", window.width(), window.height())));
    meta.push(("canvas_widget", format!("{}x{}", canvas.width(), canvas.height())));
    meta.push(("scale", canvas.scale_factor().to_string()));
    let display = WidgetExt::display(window);
    let monitors = display.monitors();
    let mut fastest: Option<(f64, String)> = None;
    let mut list = Vec::new();
    for m in (0..monitors.n_items()).filter_map(|i| monitors.item(i)?.downcast::<gdk::Monitor>().ok()) {
        let mhz = m.refresh_rate() as f64 / 1000.0;
        let name = m.connector().map_or("?".to_string(), |c| c.to_string());
        list.push(format!("{name} {mhz:.0} Hz"));
        if fastest.as_ref().is_none_or(|f| mhz > f.0) {
            fastest = Some((mhz, name));
        }
    }
    meta.push(("monitors", list.join(", ")));
    if let Some(cap) = cap_hz() {
        meta.push(("cap_hz", format!("{cap:.0}")));
        let (w, h) = bench_size();
        meta.push(("bench_size", format!("{w}x{h}")));
    }
    if !uncapped()
        && cap_hz().is_none()
        && let Some((top, name)) = fastest
        && top > hz + 1.0
    {
        warn.push(format!("the window is on a {hz:.0} Hz monitor, not the fastest ({name}, {top:.0} Hz): capped numbers only compare with runs on the same monitor"));
    }

    // Environment that changes what runs.
    let mut env: Vec<String> = std::env::vars()
        // (Not GDK_PIXBUF_*: Nix store paths that differ between shells and change nothing measured.)
        .filter(|(k, _)| (k.starts_with("INKU_") && !k.starts_with("INKU_BENCH")) || k.starts_with("GSK_") || (k.starts_with("GDK_") && !k.starts_with("GDK_PIXBUF")))
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    env.sort();
    meta.push(("env", if env.is_empty() { "none".into() } else { env.join(" ") }));
    for (k, _) in std::env::vars() {
        if k.starts_with("INKU_") && !KNOWN_VARS.contains(&k.as_str()) {
            warn.push(format!("unknown variable {k} (a typo? it changes nothing)"));
        }
    }
    if user_settings() {
        warn.push("INKU_BENCH_SETTINGS=user: measured with your own settings, not the defaults".into());
    }
    if let Some(d) = shots_dir() {
        meta.push(("shots_dir", d.display().to_string()));
    }
    (meta, warn)
}

/// CPU time the whole process has used so far (every thread: the UI, the workers, the
/// drivers'), in ms, from `/proc/self/stat` (10 ms steps). None off Linux.
pub(super) fn process_cpu_ms() -> Option<f64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // (After the command name, which may hold spaces: state is field 3, utime 14, stime 15.)
    let rest = stat.rsplit_once(')')?.1;
    let fields: Vec<&str> = rest.split_whitespace().collect();
    let ticks = fields.get(11)?.parse::<f64>().ok()? + fields.get(12)?.parse::<f64>().ok()?;
    Some(ticks * 10.0) // (USER_HZ is 100 on Linux)
}

/// The monitor paced runs go to for a canvas of `size` device pixels: one of exactly that size
/// (true: fullscreen there), else the smallest bigger one, else the biggest (false).
pub(super) fn bench_monitor(display: &gdk::Display, size: (i32, i32)) -> Option<(gdk::Monitor, bool)> {
    let monitors = display.monitors();
    let all: Vec<gdk::Monitor> = (0..monitors.n_items()).filter_map(|i| monitors.item(i)?.downcast().ok()).collect();
    let px = |m: &gdk::Monitor| {
        let g = m.geometry();
        (g.width() * m.scale_factor(), g.height() * m.scale_factor())
    };
    if let Some(m) = all.iter().find(|m| px(m) == size) {
        return Some((m.clone(), true));
    }
    let area = |m: &gdk::Monitor| px(m).0 as i64 * px(m).1 as i64;
    let bigger = all.iter().filter(|m| px(m).0 >= size.0 && px(m).1 >= size.1).min_by_key(|m| area(m));
    bigger.or_else(|| all.iter().max_by_key(|m| area(m))).map(|m| (m.clone(), false))
}
