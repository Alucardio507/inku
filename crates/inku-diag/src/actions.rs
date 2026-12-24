//! What the user did last ("undo", "stroke x12"), kept in memory: the log, a problem report and a slow
//! frame's line name it, so whoever reads them knows what led up to the trouble. Never what was
//! drawn, named or opened.

use std::collections::VecDeque;
use std::fmt::{Display, Write as _};
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Instant;

/// Different actions in a row kept (the same one again only counts up).
const KEEP: usize = 30;

struct Action {
    what: String,
    count: u32,
    first: Instant,
    last: Instant,
}

static RECENT: Mutex<VecDeque<Action>> = Mutex::new(VecDeque::new());
/// The process's start, near enough: what the log's times count from too.
pub(crate) static START: LazyLock<Instant> = LazyLock::new(Instant::now);

fn recent() -> MutexGuard<'static, VecDeque<Action>> {
    RECENT.lock().unwrap_or_else(|e| e.into_inner())
}

/// The user did `what`: a few words, no names, no paths.
pub fn did(what: impl Display) {
    add(&mut recent(), what.to_string());
}

fn add(list: &mut VecDeque<Action>, what: String) {
    let now = Instant::now();
    if let Some(a) = list.back_mut().filter(|a| a.what == what) {
        a.count += 1;
        a.last = now;
        return;
    }
    if list.len() >= KEEP {
        list.pop_front();
    }
    list.push_back(Action { what, count: 1, first: now, last: now });
}

/// The last action and how long ago it was: `undo 40 ms before`.
pub fn last() -> Option<String> {
    recent().back().map(|a| format!("{} {} ms before", a.what, a.last.elapsed().as_millis()))
}

/// All of them, oldest first, one a line.
pub fn list() -> String {
    let since = |t: Instant| t.saturating_duration_since(*START).as_secs_f64();
    let mut out = String::new();
    for a in recent().iter() {
        let _ = write!(out, "+{:.1}s {}", since(a.first), a.what);
        if a.count > 1 {
            let _ = write!(out, " x{} (last +{:.1}s)", a.count, since(a.last));
        }
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_again_counts_up_and_the_oldest_go() {
        let mut list = VecDeque::new();
        for _ in 0..5 {
            add(&mut list, "stroke".into());
        }
        assert_eq!((list.len(), list[0].count), (1, 5));
        for i in 0..KEEP {
            add(&mut list, format!("action {i}"));
        }
        assert_eq!(list.len(), KEEP);
        assert_eq!(list[0].what, "action 0");
    }
}
