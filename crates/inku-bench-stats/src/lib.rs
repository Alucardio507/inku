//! Benchmark results as data (GTK-free): the `results.tsv` the scripted benchmark writes,
//! percentiles, and comparing runs: one side gives each scenario's median and spread, two sides
//! (base, new) give a noise-aware verdict per metric. Also pixel diffs of screenshots that leave
//! out the pixels that differ between runs of the same build (the living background).
//!
//! `results.tsv` (one per process; grep- and awk-friendly, one number per line):
//!   # inku-bench-results 1
//!   #meta <TAB> key <TAB> value          (build, machine, display, env, warnings; repeatable keys)
//!   scenario <TAB> run <TAB> metric <TAB> value
//! Metric names end in their unit (`_ms`, `_pct`, `_mb`, `_gb`, `_s`); `better()` says which way
//! is good. `run` counts in-process repeats (`INKU_BENCH_REPEAT`) from 1.
//!
//! Comparison input is a directory per side: either one run (`results.tsv` in it) or several
//! (`*/results.tsv`, as `scripts/bench.sh` lays them out); a `.tsv` file also works.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub const FORMAT: &str = "inku-bench-results 1";
/// A change smaller than this share of the base median is noise (tails: `TAIL_NOISE`).
pub const REL_NOISE: f64 = 0.05;
pub const TAIL_NOISE: f64 = 0.10;
/// Runs a side before a change counts as certain. With no real change, two sets of n runs fail
/// to overlap by chance 2/C(2n, n) of the time: 33% at 2, 10% at 3, 3% at 4, 0.8% at 5.
pub const CONFIDENT_RUNS: usize = 3;

pub struct Row {
    pub scenario: String,
    pub run: u32,
    pub metric: String,
    pub value: f64,
}

#[derive(Default)]
pub struct Results {
    pub meta: Vec<(String, String)>,
    pub rows: Vec<Row>,
    /// The file it was read from (empty when made in memory).
    pub source: PathBuf,
}

/// A number as short as it can be without losing what matters (3 decimals at most).
pub fn num(v: f64) -> String {
    if !v.is_finite() {
        return "nan".into();
    }
    let s = format!("{v:.3}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.to_string() }
}

/// Tabs and newlines would break the format: a value keeps them as spaces.
fn clean(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

impl Results {
    pub fn meta(&self, key: &str) -> Option<&str> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    pub fn meta_all<'a>(&'a self, key: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.meta.iter().filter(move |(k, _)| k == key).map(|(_, v)| v.as_str())
    }
    pub fn add_meta(&mut self, key: &str, value: impl AsRef<str>) {
        self.meta.push((key.to_string(), clean(value.as_ref())));
    }
    pub fn add(&mut self, scenario: &str, run: u32, metric: &str, value: f64) {
        self.rows.push(Row { scenario: scenario.to_string(), run, metric: metric.to_string(), value });
    }
    #[cfg(test)]
    pub fn value(&self, scenario: &str, run: u32, metric: &str) -> Option<f64> {
        self.rows.iter().find(|r| r.scenario == scenario && r.run == run && r.metric == metric).map(|r| r.value)
    }

    pub fn to_tsv(&self) -> String {
        let mut out = format!("# {FORMAT}\n");
        for (k, v) in &self.meta {
            let _ = writeln!(out, "#meta\t{}\t{}", clean(k), clean(v));
        }
        out.push_str("scenario\trun\tmetric\tvalue\n");
        for r in &self.rows {
            let _ = writeln!(out, "{}\t{}\t{}\t{}", r.scenario, r.run, r.metric, num(r.value));
        }
        out
    }

    pub fn parse(text: &str, source: &Path) -> Result<Results, String> {
        let mut lines = text.lines();
        let first = lines.next().unwrap_or("");
        if first.trim_start_matches("# ").trim() != FORMAT {
            return Err(format!("{}: not an inku bench results file (first line {first:?})", source.display()));
        }
        let mut res = Results { source: source.to_path_buf(), ..Default::default() };
        for (i, line) in lines.enumerate() {
            if line.is_empty() || line == "scenario\trun\tmetric\tvalue" || (line.starts_with('#') && !line.starts_with("#meta\t")) {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f[0] == "#meta" {
                if f.len() >= 3 {
                    res.meta.push((f[1].to_string(), f[2..].join(" ")));
                }
                continue;
            }
            let bad = || format!("{}:{}: bad row {line:?}", source.display(), i + 2);
            if f.len() != 4 {
                return Err(bad());
            }
            let run = f[1].parse().map_err(|_| bad())?;
            let value = if f[3] == "nan" { f64::NAN } else { f[3].parse().map_err(|_| bad())? };
            res.rows.push(Row { scenario: f[0].to_string(), run, metric: f[2].to_string(), value });
        }
        Ok(res)
    }

    pub fn read(path: &Path) -> Result<Results, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if path.extension().is_some_and(|e| e == "txt") {
            return Ok(Results::parse_report(&text, path));
        }
        Results::parse(&text, path)
    }

    /// Reads the text report of a build older than `results.tsv` (so A/B runs against old
    /// commits work): fps / on-time, the timing distributions, holes and verification.
    pub fn parse_report(text: &str, source: &Path) -> Results {
        let mut res = Results { source: source.to_path_buf(), ..Default::default() };
        res.add_meta("commit", "unknown (text report)");
        res.add_meta("mode", if text.contains("frames: uncapped") { "uncapped" } else { "capped" });
        let mut runs: Vec<(String, u32)> = Vec::new();
        let mut cur: Option<(String, u32)> = None;
        let words = |l: &str| l.split_whitespace().map(str::to_string).collect::<Vec<_>>();
        let after = |w: &[String], key: &str| w.iter().position(|x| x == key).and_then(|i| w.get(i + 1)).and_then(|v| v.trim_end_matches('%').parse::<f64>().ok());
        for line in text.lines() {
            let w = words(line);
            if let Some(i) = line.find("display ")
                && res.meta("display_hz").is_none()
                && let Some(hz) = line[i + 8..].split_whitespace().next()
            {
                res.add_meta("display_hz", hz);
            }
            if let Some(g) = line.strip_prefix("gpu: ") {
                res.add_meta("gpu", g);
            }
            if let Some(rest) = line.strip_prefix('[')
                && let Some((name, tail)) = rest.split_once(']')
            {
                if tail.contains("screenshot") {
                    cur = None;
                    continue;
                }
                let n = match runs.iter_mut().find(|r| r.0 == name) {
                    Some(r) => {
                        r.1 += 1;
                        r.1
                    }
                    None => {
                        runs.push((name.to_string(), 1));
                        1
                    }
                };
                cur = Some((name.to_string(), n));
                continue;
            }
            let Some((sc, run)) = cur.clone() else { continue };
            let t = line.trim_start();
            if t.starts_with("fps ") {
                if let Some(v) = after(&w, "fps") {
                    res.add(&sc, run, "fps", v);
                }
                if let Some(v) = after(&w, "time").or_else(|| w.iter().position(|x| x == "Hz").and_then(|i| w.get(i + 1)?.trim_end_matches('%').parse().ok())) {
                    res.add(&sc, run, "on_time_pct", v);
                }
                if let Some(v) = after(&w, "vblank").or_else(|| after(&w, "refreshes")) {
                    res.add(&sc, run, "missed_vblank", v);
                }
                if let Some(v) = after(&w, "worst") {
                    res.add(&sc, run, "warmup_worst_ms", v);
                }
                continue;
            }
            if let Some(rest) = t.strip_prefix("holes: ") {
                let n: Vec<f64> = rest.split(|c: char| !c.is_ascii_digit()).filter_map(|x| x.parse().ok()).collect();
                if n.len() >= 3 {
                    res.add(&sc, run, "holes_frames", n[0]);
                    res.add(&sc, run, "holes_tiles", n[1]);
                    res.add(&sc, run, "cpu_pictures", n[2]);
                }
                continue;
            }
            if let Some(i) = t.find("frames verified: ") {
                let n: Vec<f64> = t[i..].split(|c: char| !c.is_ascii_digit()).filter_map(|x| x.parse().ok()).collect();
                if n.len() >= 2 {
                    res.add(&sc, run, "frame_wrong_tiles", n[1]);
                }
            }
            // "<label>  avg A  p50 B  p95 C  p99 D  max E ms  (n=N)"
            let Some(avg_at) = t.find(" avg ") else { continue };
            let name = match t[..avg_at].trim() {
                "frame interval" | "frame work" => "frame",
                "presented" => "presented",
                "frame CPU" => "cpu",
                "before canvas" | "script step" => "before",
                "canvas snapshot" | "canvas render" => "canvas",
                "after (GSK)" => "after",
                "input event" => "input",
                "stroke release" => "release",
                "effect compute" => "effect",
                _ => continue,
            };
            for stat in ["avg", "p50", "p95", "p99", "max"] {
                if let Some(v) = after(&w, stat) {
                    res.add(&sc, run, &format!("{name}_{stat}_ms"), v);
                }
            }
            if let Some(n) = t.rsplit_once("(n=").and_then(|(_, n)| n.trim_end_matches(')').parse::<f64>().ok()) {
                res.add(&sc, run, &format!("{name}_n"), n);
            }
        }
        res
    }
}

pub fn percentile(sorted: &[f32], q: f32) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let i = ((sorted.len() as f32 - 1.0) * q).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

/// The usual summary of a set of samples.
#[derive(Clone, Copy, Debug)]
pub struct Dist {
    pub n: usize,
    pub avg: f32,
    pub p50: f32,
    pub p95: f32,
    pub p99: f32,
    pub max: f32,
}

pub fn dist(values: &[f32]) -> Option<Dist> {
    let mut v: Vec<f32> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    Some(Dist {
        n: v.len(),
        avg: v.iter().sum::<f32>() / v.len() as f32,
        p50: percentile(&v, 0.5),
        p95: percentile(&v, 0.95),
        p99: percentile(&v, 0.99),
        max: v[v.len() - 1],
    })
}

/// Which way a metric is good.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Better {
    Lower,
    Higher,
    /// Informative only (amounts of work, sample counts, where the worst frames fell).
    Neither,
}

pub fn better(metric: &str) -> Better {
    let m = metric;
    if m == "fps" || m == "on_time_pct" {
        return Better::Higher;
    }
    // (Maxima are one sample each: too noisy to judge, kept as information.)
    if m.starts_with("worst") || m.ends_with("_max_ms") || m == "warmup_worst_ms" || m.ends_with("_n") || m.ends_with("_s") || m == "uncapped" || m == "paced" {
        return Better::Neither;
    }
    if m.ends_with("_ms") || m.ends_with("_mb") || m.ends_with("_gb") {
        return Better::Lower;
    }
    match m {
        "missed_vblank" | "holes_frames" | "holes_tiles" | "cpu_pictures" | "verify_mismatch_px" | "frame_wrong_tiles" | "failed" => Better::Lower,
        _ => Better::Neither,
    }
}

/// Correctness metrics: any non-zero value is a failure, whatever the base had.
pub fn is_correctness(metric: &str) -> bool {
    matches!(metric, "verify_mismatch_px" | "frame_wrong_tiles" | "failed")
}

/// Differences smaller than this (in the metric's unit) are noise whatever their share.
fn floor(metric: &str) -> f64 {
    if metric.ends_with("_pct") {
        1.0
    } else if metric.ends_with("_ms") {
        0.05
    } else if metric.ends_with("_mb") {
        2.0
    } else if metric.ends_with("_gb") {
        0.02
    } else if metric == "fps" {
        2.0
    } else {
        1.0
    }
}

/// Median and range of one metric over runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    pub median: f64,
    pub min: f64,
    pub max: f64,
    pub n: usize,
}

pub fn spread(values: &[f64]) -> Option<Spread> {
    let mut v: Vec<f64> = values.iter().copied().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    // (An even count averages the middle two: never the better of two runs.)
    let median = if n.is_multiple_of(2) { (v[n / 2 - 1] + v[n / 2]) * 0.5 } else { v[n / 2] };
    Some(Spread { median, min: v[0], max: v[n - 1], n })
}

impl Spread {
    fn show(&self) -> String {
        if self.n > 1 && self.min != self.max {
            format!("{} [{}..{}]", num(self.median), num(self.min), num(self.max))
        } else {
            num(self.median)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum Verdict {
    /// A correctness metric is non-zero on the new side.
    Fail,
    /// Beyond the noise limits and the run ranges do not overlap (2+ runs a side).
    Worse,
    Better,
    /// Beyond the noise limits, but the ranges overlap or there are too few runs to tell.
    MaybeWorse,
    MaybeBetter,
    Same,
    /// No direction (informative metric) or nothing to compare with.
    Info,
}

impl Verdict {
    pub fn label(self) -> &'static str {
        match self {
            Verdict::Fail => "FAIL",
            Verdict::Worse => "WORSE",
            Verdict::Better => "better",
            Verdict::MaybeWorse => "worse?",
            Verdict::MaybeBetter => "better?",
            Verdict::Same => "same",
            Verdict::Info => "",
        }
    }
}

pub fn verdict(metric: &str, base: Option<Spread>, new: Spread) -> Verdict {
    if is_correctness(metric) && new.max > 0.0 {
        return Verdict::Fail;
    }
    let dir = better(metric);
    let Some(base) = base else { return Verdict::Info };
    if dir == Better::Neither {
        return Verdict::Info;
    }
    let d = new.median - base.median;
    let rel = if metric.contains("_p95_") || metric.contains("_p99_") { TAIL_NOISE } else { REL_NOISE };
    let beyond = d.abs() > floor(metric) && (metric.ends_with("_pct") || d.abs() > base.median.abs() * rel);
    if !beyond {
        return Verdict::Same;
    }
    let up_is_good = dir == Better::Higher;
    let good = (d > 0.0) == up_is_good;
    let apart = base.n >= CONFIDENT_RUNS && new.n >= CONFIDENT_RUNS && (new.min > base.max || new.max < base.min);
    match (good, apart) {
        (true, true) => Verdict::Better,
        (false, true) => Verdict::Worse,
        (true, false) => Verdict::MaybeBetter,
        (false, false) => Verdict::MaybeWorse,
    }
}

/// One side of a comparison: every run found under a path.
pub struct Side {
    pub path: PathBuf,
    pub files: Vec<Results>,
}

impl Side {
    pub fn load(path: &Path) -> Result<Side, String> {
        let mut found = Vec::new();
        if path.is_file() {
            found.push(path.to_path_buf());
        } else {
            // (A run's results.tsv, or the text report of a build older than it.)
            let run_file = |dir: &Path| [dir.join("results.tsv"), dir.join("report.txt")].into_iter().find(|p| p.is_file());
            found.extend(run_file(path));
            let mut subs: Vec<PathBuf> = std::fs::read_dir(path)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .filter_map(|e| e.ok().and_then(|e| run_file(&e.path())))
                .collect();
            subs.sort();
            found.extend(subs);
        }
        if found.is_empty() {
            return Err(format!("{}: no results.tsv (or report.txt) here or one level down", path.display()));
        }
        let files = found.iter().map(|p| Results::read(p)).collect::<Result<Vec<_>, _>>()?;
        Ok(Side { path: path.to_path_buf(), files })
    }

    /// Scenario names in first-seen order.
    pub fn scenarios(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for r in self.files.iter().flat_map(|f| &f.rows) {
            if !out.contains(&r.scenario) {
                out.push(r.scenario.clone());
            }
        }
        out
    }

    /// Metric names of a scenario in first-seen order.
    fn metrics(&self, scenario: &str) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for r in self.files.iter().flat_map(|f| &f.rows).filter(|r| r.scenario == scenario) {
            if !out.contains(&r.metric) {
                out.push(r.metric.clone());
            }
        }
        out
    }

    /// One value per run (file x in-process repeat).
    fn values(&self, scenario: &str, metric: &str) -> Vec<f64> {
        self.files.iter().flat_map(|f| &f.rows).filter(|r| r.scenario == scenario && r.metric == metric).map(|r| r.value).collect()
    }

    fn runs(&self) -> usize {
        self.files
            .iter()
            .map(|f| {
                let mut runs: Vec<u32> = f.rows.iter().map(|r| r.run).collect();
                runs.sort();
                runs.dedup();
                runs.len().max(1)
            })
            .sum()
    }

    /// The value of a meta key on every run, deduplicated ("a | b" when they disagree).
    pub fn meta(&self, key: &str) -> String {
        let mut vals: Vec<&str> = Vec::new();
        for f in &self.files {
            if let Some(v) = f.meta(key)
                && !vals.contains(&v)
            {
                vals.push(v);
            }
        }
        if vals.is_empty() { "?".into() } else { vals.join(" | ") }
    }

    fn warnings(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for w in self.files.iter().flat_map(|f| f.meta_all("warning")) {
            if !out.iter().any(|o| o == w) {
                out.push(w.to_string());
            }
        }
        out
    }

    fn label(&self) -> String {
        format!("{} ({} run{})", self.meta("commit"), self.runs(), if self.runs() == 1 { "" } else { "s" })
    }
}

/// The few numbers that say how a scenario went, in the order shown.
fn headline(metric: &str, uncapped: bool) -> bool {
    let common = matches!(metric, "input_p99_ms" | "effect_p50_ms" | "save_ms" | "open_ms" | "save_peak_gb" | "open_peak_gb");
    common
        || if uncapped {
            matches!(metric, "fps" | "frame_p50_ms" | "frame_p99_ms")
        } else {
            matches!(metric, "on_time_pct" | "frame_p99_ms" | "cpu_p99_ms")
        }
}

pub struct Line {
    pub scenario: String,
    pub metric: String,
    pub base: Option<Spread>,
    pub new: Spread,
    pub verdict: Verdict,
}

impl Line {
    fn delta(&self) -> String {
        let Some(b) = self.base else { return String::new() };
        let d = self.new.median - b.median;
        if self.metric.ends_with("_pct") {
            format!("{d:+.1} pt")
        } else if b.median.abs() > 1e-9 {
            format!("{:+.1}%", d / b.median.abs() * 100.0)
        } else {
            format!("{d:+.3}")
        }
    }
}

/// Every (scenario, metric) of `new`, against `base` when there is one.
pub fn compare(base: Option<&Side>, new: &Side) -> Vec<Line> {
    let mut lines = Vec::new();
    for sc in new.scenarios() {
        for metric in new.metrics(&sc) {
            let Some(n) = spread(&new.values(&sc, &metric)) else { continue };
            let b = base.and_then(|b| spread(&b.values(&sc, &metric)));
            let verdict = verdict(&metric, b, n);
            lines.push(Line { scenario: sc.clone(), metric, base: b, new: n, verdict });
        }
    }
    lines
}

/// Meta keys whose values must match for numbers to be comparable.
const COMPARABLE: &[(&str, &str)] = &[
    ("mode", "frame mode"),
    ("display_hz", "display refresh"),
    ("window", "window size"),
    ("gpu", "GPU"),
    ("renderer", "GSK renderer"),
    ("build", "build profile"),
    ("cpus_allowed", "CPU pinning"),
    ("settings", "settings"),
    ("env", "INKU_*/GSK_* environment"),
    ("stretch", "INKU_BENCH_STRETCH"),
];

/// Writes the full comparison (`compare.tsv`) and returns the short text for the terminal: the
/// context, what changed beyond noise, failures and warnings. Nothing else.
pub fn report(base: Option<&Side>, new: &Side, lines: &[Line], max_lines: usize) -> (String, String) {
    let mut short = String::new();
    let uncapped = new.meta("mode") == "uncapped";
    match base {
        Some(b) => {
            let _ = writeln!(short, "inku bench compare — base {} vs new {}; {} @ {} Hz", b.label(), new.label(), new.meta("mode"), new.meta("display_hz"));
        }
        None => {
            let _ = writeln!(short, "inku bench summary — {}; {} @ {} Hz", new.label(), new.meta("mode"), new.meta("display_hz"));
        }
    }
    // Context that would make the numbers misleading.
    let mut warnings = new.warnings();
    if let Some(b) = base {
        for w in b.warnings() {
            if !warnings.contains(&w) {
                warnings.push(format!("(base) {w}"));
            }
        }
        for (key, what) in COMPARABLE {
            let (bv, nv) = (b.meta(key), new.meta(key));
            if bv != nv {
                warnings.push(format!("sides differ in {what}: base {bv:?}, new {nv:?}"));
            }
        }
    }
    for side in base.into_iter().chain(Some(new)) {
        if side.meta("display_hz").contains('|') {
            warnings.push(format!("{}: runs were on different displays ({} Hz)", side.path.display(), side.meta("display_hz")));
        }
    }
    for w in &warnings {
        let _ = writeln!(short, "! {w}");
    }

    let count = |v: Verdict| lines.iter().filter(|l| l.verdict == v).count();
    if base.is_some() {
        let _ = writeln!(
            short,
            "verdict: {} FAIL, {} WORSE, {} better, {} worse?, {} better?, {} same  (WORSE/better: past {:.0}% ({:.0}% for p95/p99) and run ranges apart with {CONFIDENT_RUNS}+ runs a side; \"?\": past it, not certain)",
            count(Verdict::Fail),
            count(Verdict::Worse),
            count(Verdict::Better),
            count(Verdict::MaybeWorse),
            count(Verdict::MaybeBetter),
            count(Verdict::Same),
            REL_NOISE * 100.0,
            TAIL_NOISE * 100.0
        );
        // Certain changes of any metric; uncertain ones only of the headline metrics.
        let mut changed: Vec<&Line> = lines
            .iter()
            .filter(|l| match l.verdict {
                Verdict::Fail | Verdict::Worse | Verdict::Better => true,
                Verdict::MaybeWorse | Verdict::MaybeBetter => headline(&l.metric, uncapped),
                Verdict::Same | Verdict::Info => false,
            })
            .collect();
        // Most important first: failures, confident changes, then the rest; headline metrics first.
        changed.sort_by_key(|l| (l.verdict, !headline(&l.metric, uncapped)));
        if !changed.is_empty() {
            let _ = writeln!(short, "{:<24} {:<20} {:>24} {:>24} {:>9}  verdict", "scenario", "metric", "base median [range]", "new median [range]", "change");
        }
        for l in changed.iter().take(max_lines) {
            let _ = writeln!(
                short,
                "{:<24} {:<20} {:>24} {:>24} {:>9}  {}",
                l.scenario,
                l.metric,
                l.base.map_or("-".into(), |b| b.show()),
                l.new.show(),
                l.delta(),
                l.verdict.label()
            );
        }
        if changed.len() > max_lines {
            let _ = writeln!(short, "... {} more in compare.tsv", changed.len() - max_lines);
        }
        let missing: Vec<String> = base.map_or(Vec::new(), |b| b.scenarios().into_iter().filter(|s| !new.scenarios().contains(s)).collect());
        if !missing.is_empty() {
            let _ = writeln!(short, "only in base: {}", missing.join(", "));
        }
    } else {
        // One side: each scenario's headline numbers.
        let _ = writeln!(short, "median [min..max] over runs; full table in compare.tsv");
        for sc in new.scenarios() {
            let mut parts = Vec::new();
            for l in lines.iter().filter(|l| l.scenario == sc && headline(&l.metric, uncapped)) {
                parts.push(format!("{} {}", l.metric, l.new.show()));
            }
            for l in lines.iter().filter(|l| l.scenario == sc && l.verdict == Verdict::Fail) {
                parts.push(format!("FAIL {} {}", l.metric, l.new.show()));
            }
            if !parts.is_empty() {
                let _ = writeln!(short, "{sc:<24} {}", parts.join("  "));
            }
        }
    }

    let mut full = String::from("scenario\tmetric\tbase_median\tbase_min\tbase_max\tbase_n\tnew_median\tnew_min\tnew_max\tnew_n\tchange\tverdict\n");
    for l in lines {
        let b = l.base.map_or(["".into(), "".into(), "".into(), "".into()], |b| [num(b.median), num(b.min), num(b.max), b.n.to_string()]);
        let _ = writeln!(
            full,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            l.scenario,
            l.metric,
            b[0],
            b[1],
            b[2],
            b[3],
            num(l.new.median),
            num(l.new.min),
            num(l.new.max),
            l.new.n,
            l.delta(),
            l.verdict.label()
        );
    }
    (short, full)
}

// ---------------------------------------------------------------------------------------------
// Screenshots

/// 8-bit RGBA pixels, rows tightly packed.
pub struct Shot {
    pub w: usize,
    pub h: usize,
    pub rgba: Vec<u8>,
}

/// The canvas's four corners on screen, from the `.canvas` file beside a screenshot.
pub fn read_corners(path: &Path) -> Option<[(f64, f64); 4]> {
    let text = std::fs::read_to_string(path).ok()?;
    let pts: Vec<(f64, f64)> = text
        .lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace().map(|v| v.parse::<f64>());
            Some((it.next()?.ok()?, it.next()?.ok()?))
        })
        .collect();
    (pts.len() == 4).then(|| [pts[0], pts[1], pts[2], pts[3]])
}

/// Whether (x, y) is inside the convex quad, at least `inset` px from every edge (either winding).
pub fn inside_quad(q: &[(f64, f64); 4], inset: f64, x: f64, y: f64) -> bool {
    let mut sign = 0.0;
    for i in 0..4 {
        let (a, b) = (q[i], q[(i + 1) % 4]);
        let (ex, ey) = (b.0 - a.0, b.1 - a.1);
        let len = (ex * ex + ey * ey).sqrt();
        if len < 1e-9 {
            return false;
        }
        let d = (ex * (y - a.1) - ey * (x - a.0)) / len; // signed distance from the edge
        if sign == 0.0 {
            sign = d.signum();
        }
        if d * sign < inset {
            return false;
        }
    }
    true
}

pub struct ShotDiff {
    /// Pixels compared: inside the canvas (inset) and identical across every run of each side.
    pub compared: usize,
    /// Inside the canvas but not the same from run to run (left out).
    pub unstable: usize,
    pub differing: usize,
    /// Largest channel difference among the differing pixels.
    pub max_delta: u8,
    /// Bounding box of the differing pixels (x0, y0, x1, y1), inclusive.
    pub bbox: Option<(usize, usize, usize, usize)>,
    /// Per pixel: 0 not compared, 1 same, 2 different (for a diff picture).
    pub map: Vec<u8>,
}

/// Compares the stable canvas pixels of two sets of runs of one screenshot.
/// `corners` (in screenshot pixels) limits it to the canvas; None compares everything.
pub fn diff_shots(base: &[Shot], new: &[Shot], corners: Option<&[(f64, f64); 4]>) -> Result<ShotDiff, String> {
    let first = base.first().ok_or("no base screenshot")?;
    let (w, h) = (first.w, first.h);
    if let Some(s) = base.iter().chain(new).find(|s| s.w != w || s.h != h) {
        return Err(format!("sizes differ: {w}x{h} vs {}x{}", s.w, s.h));
    }
    let new0 = new.first().ok_or("no new screenshot")?;
    let mut d = ShotDiff { compared: 0, unstable: 0, differing: 0, max_delta: 0, bbox: None, map: vec![0; w * h] };
    for y in 0..h {
        for x in 0..w {
            if let Some(q) = corners
                && !inside_quad(q, 3.0, x as f64 + 0.5, y as f64 + 0.5)
            {
                continue;
            }
            let o = (y * w + x) * 4;
            fn px(s: &Shot, o: usize) -> &[u8] {
                &s.rgba[o..o + 4]
            }
            let stable = |side: &[Shot]| side.iter().all(|s| px(s, o) == px(&side[0], o));
            if !stable(base) || !stable(new) {
                d.unstable += 1;
                continue;
            }
            d.compared += 1;
            let (a, b) = (px(first, o), px(new0, o));
            if a == b {
                d.map[y * w + x] = 1;
                continue;
            }
            d.map[y * w + x] = 2;
            d.differing += 1;
            d.max_delta = d.max_delta.max((0..4).map(|c| a[c].abs_diff(b[c])).max().unwrap_or(0));
            d.bbox = Some(match d.bbox {
                None => (x, y, x, y),
                Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
            });
        }
    }
    Ok(d)
}

/// A picture of a diff: the new screenshot faded to grey, left-out pixels darker, differing
/// pixels magenta.
pub fn diff_picture(new: &Shot, d: &ShotDiff) -> Shot {
    let mut rgba = vec![0u8; new.w * new.h * 4];
    for (i, m) in d.map.iter().enumerate() {
        let p = &new.rgba[i * 4..i * 4 + 4];
        let grey = ((p[0] as u32 * 3 + p[1] as u32 * 6 + p[2] as u32) / 10) as u8;
        let out = match m {
            2 => [255, 0, 255, 255],
            1 => [grey / 3 + 120, grey / 3 + 120, grey / 3 + 120, 255],
            _ => [grey / 5, grey / 5, grey / 5, 255],
        };
        rgba[i * 4..i * 4 + 4].copy_from_slice(&out);
    }
    Shot { w: new.w, h: new.h, rgba }
}

/// Run directories of a side: where each results.tsv is, with its shots directory.
pub fn shot_dirs(side: &Side) -> Vec<PathBuf> {
    side.files
        .iter()
        .filter_map(|f| {
            let dir = f.meta("shots_dir").map(PathBuf::from).or_else(|| f.source.parent().map(|p| p.join("shots")))?;
            dir.is_dir().then_some(dir)
        })
        .collect()
}

/// Decodes a PNG, writes one (the app's: this crate reads no pictures itself).
pub type LoadShot<'a> = dyn Fn(&Path) -> Result<Shot, String> + 'a;
pub type SaveShot<'a> = dyn Fn(&Path, &Shot) -> Result<(), String> + 'a;

/// Compares every screenshot both sides have. `load` decodes a PNG, `save` writes one.
pub fn compare_shots(
    base: &Side,
    new: &Side,
    out_dir: &Path,
    load: &LoadShot,
    save: &SaveShot,
) -> String {
    let (bdirs, ndirs) = (shot_dirs(base), shot_dirs(new));
    if bdirs.is_empty() || ndirs.is_empty() {
        return String::new();
    }
    let mut names: Vec<String> = std::fs::read_dir(&ndirs[0])
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter_map(|e| e.file_name().to_str().and_then(|n| n.strip_suffix(".png")).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    names.sort();
    let mut out = String::new();
    let (mut same, mut total) = (0, 0);
    for name in names {
        let file = format!("{name}.png");
        let load_all = |dirs: &[PathBuf]| -> Result<Vec<Shot>, String> { dirs.iter().filter(|d| d.join(&file).is_file()).map(|d| load(&d.join(&file))).collect() };
        let (b, n) = match (load_all(&bdirs), load_all(&ndirs)) {
            (Ok(b), Ok(n)) if !b.is_empty() && !n.is_empty() => (b, n),
            (Err(e), _) | (_, Err(e)) => {
                let _ = writeln!(out, "  {name}: could not read: {e}");
                continue;
            }
            _ => continue, // (only on one side)
        };
        total += 1;
        // Canvas corners are in widget pixels; screenshots can be bigger by the scale factor.
        let corner_file = ndirs[0].join(format!("{name}.canvas"));
        let scale = new.files[0].meta("canvas_widget").and_then(|wh| wh.split('x').next()?.parse::<f64>().ok()).map_or(1.0, |cw| n[0].w as f64 / cw.max(1.0));
        let corners = read_corners(&corner_file).map(|c| c.map(|(x, y)| (x * scale, y * scale)));
        let moved = match (read_corners(&bdirs[0].join(format!("{name}.canvas"))), read_corners(&corner_file)) {
            (Some(a), Some(b)) => a.iter().zip(b.iter()).map(|(p, q)| (p.0 - q.0).abs().max((p.1 - q.1).abs())).fold(0.0, f64::max),
            _ => 0.0,
        };
        match diff_shots(&b, &n, corners.as_ref()) {
            Ok(d) => {
                let runs = format!("{}+{} runs", b.len(), n.len());
                if d.differing == 0 && moved < 0.01 {
                    same += 1;
                    if b.len() < 2 || n.len() < 2 {
                        let _ = writeln!(out, "  {name}: same ({runs}; {} px compared)", d.compared);
                    }
                    continue;
                }
                let pic = out_dir.join(format!("{name}-diff.png"));
                let saved = save(&pic, &diff_picture(&n[0], &d)).map_or_else(|e| format!("(diff picture failed: {e})"), |()| pic.display().to_string());
                let bbox = d.bbox.map_or(String::new(), |(x0, y0, x1, y1)| format!(", box {x0},{y0}..{x1},{y1}"));
                let moved = if moved >= 0.01 { format!(", canvas corners moved {moved:.2} px") } else { String::new() };
                // (With few runs, pixels that merely vary between runs still look like a change.)
                let word = if b.len() >= CONFIDENT_RUNS && n.len() >= CONFIDENT_RUNS { "DIFFER" } else { "differ? (few runs)" };
                let _ = writeln!(
                    out,
                    "  {name}: {} px {word} of {} compared (max channel delta {}{bbox}{moved}; {} unstable px left out; {runs}) -> {saved}",
                    d.differing, d.compared, d.max_delta, d.unstable
                );
            }
            Err(e) => {
                let _ = writeln!(out, "  {name}: {e}");
            }
        }
    }
    if total == 0 {
        return String::new();
    }
    let few = bdirs.len().min(ndirs.len()) < CONFIDENT_RUNS + 1;
    format!(
        "shots: {total} compared, {same} identical on stable canvas pixels{}\n{out}",
        if few { " (under 4 runs a side: pixels that vary from run to run can still show up as a difference)" } else { "" }
    )
}

/// Compare result directories (or results.tsv files): `[base,] new`. Prints only what matters (context
/// warnings, changes beyond noise, failures, screenshot differences); writes everything to
/// `<new>/compare.tsv` and, given how to read and write pictures, their diffs to `<new>/diff/`.
/// The exit code: 0, 1 if anything FAILED or got WORSE, 2 on bad input.
pub fn run(sides: &[&str], pictures: Option<(&LoadShot, &SaveShot)>) -> u8 {
    let (base, new) = match sides {
        [new] => (None, *new),
        [base, new] => (Some(*base), *new),
        _ => {
            eprintln!("inku bench: compare takes `new` or `base new` (directories or results.tsv files)");
            return 2;
        }
    };
    let load = |p: &str| Side::load(Path::new(p));
    let (base, new) = match (base.map(load).transpose(), load(new)) {
        (Ok(b), Ok(n)) => (b, n),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("inku bench: {e}");
            return 2;
        }
    };
    let out_dir = if new.path.is_dir() { new.path.clone() } else { new.path.parent().map_or_else(|| ".".into(), |p| p.to_path_buf()) };
    let max_lines = std::env::var("INKU_BENCH_COMPARE_LINES").ok().and_then(|v| v.parse().ok()).unwrap_or(40);
    let lines = compare(base.as_ref(), &new);
    let (mut short, full) = report(base.as_ref(), &new, &lines, max_lines);
    if let (Some(b), Some((load, save))) = (&base, pictures) {
        short.push_str(&compare_shots(b, &new, &out_dir.join("diff"), load, save));
    }
    let tsv = out_dir.join("compare.tsv");
    match std::fs::write(&tsv, full) {
        Ok(()) => {
            let _ = writeln!(short, "all metrics: {}", tsv.display());
        }
        Err(e) => eprintln!("inku bench: could not write {}: {e}", tsv.display()),
    }
    print!("{short}");
    let bad = lines.iter().any(|l| matches!(l.verdict, Verdict::Fail | Verdict::Worse)) || short.contains(" DIFFER ");
    bad as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn res(rows: &[(&str, u32, &str, f64)]) -> Results {
        let mut r = Results::default();
        r.add_meta("commit", "abc");
        for &(s, run, m, v) in rows {
            r.add(s, run, m, v);
        }
        r
    }

    #[test]
    fn tsv_round_trips() {
        let mut r = res(&[("pan", 1, "fps", 239.876_54), ("pan", 1, "frame_p99_ms", 4.2), ("pan", 2, "x", f64::NAN)]);
        r.add_meta("warning", "tab\there");
        let back = Results::parse(&r.to_tsv(), Path::new("t")).unwrap();
        assert_eq!(back.meta("commit"), Some("abc"));
        assert_eq!(back.meta("warning"), Some("tab here"));
        assert_eq!(back.value("pan", 1, "fps"), Some(239.877));
        assert!(back.value("pan", 2, "x").unwrap().is_nan());
        assert!(Results::parse("hello\n", Path::new("t")).is_err());
    }

    #[test]
    fn numbers_print_short() {
        assert_eq!(num(4.0), "4");
        assert_eq!(num(4.25), "4.25");
        assert_eq!(num(-0.0001), "0");
        assert_eq!(num(1.23456), "1.235");
    }

    #[test]
    fn direction_of_metrics() {
        assert_eq!(better("fps"), Better::Higher);
        assert_eq!(better("on_time_pct"), Better::Higher);
        assert_eq!(better("frame_p99_ms"), Better::Lower);
        assert_eq!(better("worst1_ms"), Better::Neither);
        assert_eq!(better("frame_n"), Better::Neither);
        assert_eq!(better("gpu_submits"), Better::Neither);
        assert_eq!(better("frame_wrong_tiles"), Better::Lower);
    }

    fn s(v: &[f64]) -> Spread {
        spread(v).unwrap()
    }

    #[test]
    fn verdicts_respect_noise_and_overlap() {
        // Two runs a side can be apart by chance: not certain.
        assert_eq!(verdict("frame_p50_ms", Some(s(&[4.0, 4.1])), s(&[6.0, 6.1])), Verdict::MaybeWorse);
        assert_eq!(better("frame_max_ms"), Better::Neither);
        // Clearly apart, 3 runs a side.
        assert_eq!(verdict("frame_p99_ms", Some(s(&[4.0, 4.1, 4.2])), s(&[6.0, 6.1, 6.3])), Verdict::Worse);
        assert_eq!(verdict("fps", Some(s(&[200.0, 205.0, 210.0])), s(&[260.0, 262.0, 270.0])), Verdict::Better);
        // Past the noise band but the ranges overlap.
        assert_eq!(verdict("frame_p99_ms", Some(s(&[4.0, 4.5, 6.0])), s(&[4.4, 5.0, 5.5])), Verdict::MaybeWorse);
        // Tails get a wider band: 8% on a p99 is noise, on a p50 it is not.
        assert_eq!(verdict("frame_p99_ms", Some(s(&[4.0, 4.0, 4.0])), s(&[4.32, 4.32, 4.32])), Verdict::Same);
        assert_eq!(verdict("frame_p50_ms", Some(s(&[4.0, 4.0, 4.0])), s(&[4.32, 4.32, 4.32])), Verdict::Worse);
        // One run a side can never be confident.
        assert_eq!(verdict("frame_p99_ms", Some(s(&[4.0])), s(&[8.0])), Verdict::MaybeWorse);
        // Within noise: relative and absolute floors.
        assert_eq!(verdict("frame_p99_ms", Some(s(&[4.0, 4.0])), s(&[4.1, 4.1])), Verdict::Same);
        assert_eq!(verdict("input_p50_ms", Some(s(&[0.01, 0.01])), s(&[0.04, 0.04])), Verdict::Same);
        assert_eq!(verdict("on_time_pct", Some(s(&[99.0, 99.2])), s(&[98.5, 98.6])), Verdict::Same);
        assert_eq!(verdict("on_time_pct", Some(s(&[99.0, 99.2, 99.1])), s(&[90.0, 91.0, 90.5])), Verdict::Worse);
        // Correctness fails on any non-zero, informative metrics have no verdict.
        assert_eq!(verdict("frame_wrong_tiles", Some(s(&[0.0])), s(&[0.0, 3.0])), Verdict::Fail);
        assert_eq!(verdict("gpu_submits", Some(s(&[1.0, 1.0])), s(&[9.0, 9.0])), Verdict::Info);
        assert_eq!(verdict("fps", None, s(&[1.0])), Verdict::Info);
    }

    #[test]
    fn even_median_averages_the_middle() {
        assert_eq!(s(&[1.0, 9.0, 3.0, 5.0]).median, 4.0);
        assert_eq!(s(&[2.0, f64::NAN]).n, 1);
    }

    #[test]
    fn compare_finds_runs_and_changes() {
        let side = |files: Vec<Results>| Side { path: PathBuf::from("x"), files };
        let base = side(vec![
            res(&[("pan", 1, "frame_p99_ms", 4.0), ("old", 1, "fps", 1.0)]),
            res(&[("pan", 1, "frame_p99_ms", 4.1), ("pan", 2, "frame_p99_ms", 4.2)]),
        ]);
        let new = side(vec![res(&[("pan", 1, "frame_p99_ms", 8.0), ("pan", 2, "frame_p99_ms", 8.2), ("pan", 3, "frame_p99_ms", 8.1)])]);
        assert_eq!(new.runs(), 3);
        let lines = compare(Some(&base), &new);
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].verdict, Verdict::Worse);
        assert_eq!(lines[0].delta(), "+97.6%");
        let (short, full) = report(Some(&base), &new, &lines, 10);
        assert!(short.contains("1 WORSE"), "{short}");
        assert!(short.contains("only in base: old"), "{short}");
        assert_eq!(full.lines().count(), 2);
    }

    #[test]
    fn old_text_reports_read_as_results() {
        let text = "inku 0.3.5 benchmark — release build
renderer GskVulkanRenderer (GSK_RENDERER=default), gtk 4.24.1, display 240 Hz, window 1280x800
gpu: AMD Radeon RX 9070 XT (RADV GFX1201) · Vulkan
settings: defaults (yours ignored, nothing saved); frames: at the display refresh; input from the window: ignored

[static] 4096x4096 px, 2 layers, zoom 1.00x fit, static redraw
  fps  239.2 / 240 Hz   on time  99.7%   missed vblank 0   warm-up worst 37.4 ms
  frame interval     avg    4.18  p50    4.17  p95    4.18  p99    4.23  max    8.34 ms  (n=717)
    canvas snapshot  avg    0.66  p50    0.70  p95    0.90  p99    1.04  max    1.96 ms  (n=717)
  input event        -
  holes: 2 frames had visible tiles with nothing to show (7 tiles); 0 frames fell back to the CPU picture
  GPU strokes verified: 0 resident tiles, 0 pixels differ from the document; frames verified: 4 tiles, 1 wrong

[shot-fit] screenshot saved to /x/shot-fit.png

[static] 4096x4096 px, 2 layers, zoom 1.00x fit, static redraw
  fps  120.0 UNCAPPED (offscreen)   fits 240 Hz  50.5%   over 2 refreshes 3   warm-up worst 1.0 ms
";
        let r = Results::parse_report(text, Path::new("report.txt"));
        assert_eq!(r.meta("display_hz"), Some("240"));
        assert_eq!(r.value("static", 1, "fps"), Some(239.2));
        assert_eq!(r.value("static", 1, "on_time_pct"), Some(99.7));
        assert_eq!(r.value("static", 1, "missed_vblank"), Some(0.0));
        assert_eq!(r.value("static", 1, "frame_p99_ms"), Some(4.23));
        assert_eq!(r.value("static", 1, "canvas_max_ms"), Some(1.96));
        assert_eq!(r.value("static", 1, "frame_n"), Some(717.0));
        assert_eq!(r.value("static", 1, "holes_tiles"), Some(7.0));
        assert_eq!(r.value("static", 1, "frame_wrong_tiles"), Some(1.0));
        assert_eq!(r.value("static", 2, "fps"), Some(120.0));
        assert_eq!(r.value("static", 2, "on_time_pct"), Some(50.5));
        assert_eq!(r.value("static", 2, "missed_vblank"), Some(3.0));
        assert!(r.rows.iter().all(|row| row.scenario != "shot-fit"));
    }

    #[test]
    fn quad_inset_either_winding() {
        let q = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        let r = [q[3], q[2], q[1], q[0]];
        for quad in [q, r] {
            assert!(inside_quad(&quad, 3.0, 5.0, 5.0));
            assert!(!inside_quad(&quad, 3.0, 2.0, 5.0));
            assert!(inside_quad(&quad, 0.0, 0.5, 9.5));
            assert!(!inside_quad(&quad, 0.0, 11.0, 5.0));
        }
    }

    #[test]
    fn shot_diff_ignores_unstable_pixels() {
        let shot = |px: &[[u8; 4]]| Shot { w: px.len(), h: 1, rgba: px.iter().flatten().copied().collect() };
        let (a, b, c) = ([1, 1, 1, 255], [2, 2, 2, 255], [9, 9, 9, 255]);
        // Pixel 0: stable and equal; 1: unstable on the base side; 2: stable, different.
        let base = [shot(&[a, a, a]), shot(&[a, b, a])];
        let new = [shot(&[a, a, c]), shot(&[a, a, c])];
        let d = diff_shots(&base, &new, None).unwrap();
        assert_eq!((d.compared, d.unstable, d.differing, d.max_delta), (2, 1, 1, 8));
        assert_eq!(d.bbox, Some((2, 0, 2, 0)));
        assert_eq!(d.map, vec![1, 0, 2]);
        assert!(diff_shots(&base, &[shot(&[a])], None).is_err());
    }
}
