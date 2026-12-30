//! What a slow frame was slow with: named parts of the work (`let _part = part("undo: unpack");`), each with its own time, less
//! that of the parts inside it, so together they add up to what was worked. The benchmark names the parts of its worst frames and
//! of all of a scenario, the log those of a slow frame.
//!
//! For steps of a frame or of something the user did, never per tile or pixel: one costs about 50 ns. Counted for each thread
//! by itself (work spread over the pool belongs to the part that waits for it); only the UI thread's are read.

use std::cell::RefCell;
use std::time::{Duration, Instant};

#[derive(Default)]
struct Thread {
    /// For each part under way, the outermost first: the time of the parts inside it that are over.
    open: Vec<Duration>,
    done: Parts,
}

thread_local!(static HERE: RefCell<Thread> = RefCell::default());

/// The time of each part so far (`parts`), or between two moments (`since`).
#[derive(Clone, Default, Debug)]
pub struct Parts(Vec<(&'static str, Duration)>);

/// A part under way: it lasts until this is dropped.
#[must_use = "the part lasts as long as this is held"]
pub struct Part(&'static str, Instant);

/// Times what follows as the part `name` ("what is done: which step of it"), until the end of the block.
pub fn part(name: &'static str) -> Part {
    HERE.with_borrow_mut(|t| t.open.push(Duration::ZERO));
    Part(name, Instant::now())
}

impl Part {
    /// It is only known at the end what the time went into: time it as `name` instead.
    pub fn turned_out(&mut self, name: &'static str) {
        self.0 = name;
    }
}

impl Drop for Part {
    fn drop(&mut self) {
        let took = self.1.elapsed();
        HERE.with_borrow_mut(|t| {
            let inside = t.open.pop().unwrap_or_default();
            if let Some(outer) = t.open.last_mut() {
                *outer += took;
            }
            t.done.add(self.0, took.saturating_sub(inside));
        });
    }
}

/// This thread's parts so far.
pub fn parts() -> Parts {
    HERE.with_borrow(|t| t.done.clone())
}

impl Parts {
    pub fn add(&mut self, name: &'static str, time: Duration) {
        match self.0.iter_mut().find(|(n, _)| *n == name) {
            Some((_, sum)) => *sum += time,
            None => self.0.push((name, time)),
        }
    }

    /// Those of the time since `before`.
    pub fn since(&self, before: &Parts) -> Parts {
        let was = |name| before.0.iter().find(|(n, _)| *n == name).map_or(Duration::ZERO, |b| b.1);
        Parts(self.0.iter().map(|&(name, sum)| (name, sum.saturating_sub(was(name)))).filter(|(_, d)| !d.is_zero()).collect())
    }

    pub fn iter(&self) -> impl Iterator<Item = (&'static str, Duration)> + '_ {
        self.0.iter().copied()
    }

    /// The mean of `n` such.
    pub fn over(&self, n: usize) -> Parts {
        Parts(self.iter().map(|(name, d)| (name, d / n.max(1) as u32)).collect())
    }

    /// Each with its ms, the longest first.
    pub fn longest(&self) -> Vec<(&'static str, f32)> {
        let mut all: Vec<_> = self.iter().map(|(name, d)| (name, d.as_secs_f32() * 1e3)).collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        all
    }

    /// What `whole_ms` went into, for a line of text: the parts worth naming, and what no part covers.
    pub fn of(&self, whole_ms: f32) -> String {
        let mut all = self.longest();
        all.push(("in no part", whole_ms - all.iter().map(|p| p.1).sum::<f32>()));
        all.sort_by(|a, b| b.1.total_cmp(&a.1));
        let said: Vec<_> = all.iter().filter(|p| p.1 >= whole_ms * 0.04).map(|(name, ms)| format!("{name} {ms:.1}")).collect();
        said.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_part_has_its_own_time_and_not_that_of_those_inside() {
        let work = |ms| std::thread::sleep(Duration::from_millis(ms));
        let before = parts();
        let whole = Instant::now();
        {
            let _outer = part("outer");
            work(20);
            for _ in 0..2 {
                let _inner = part("inner");
                work(30);
            }
        }
        let whole = whole.elapsed().as_secs_f32() * 1e3;
        let since = parts().since(&before);
        let [(first, inner), (second, outer)] = since.longest()[..] else { panic!("{since:?}") };
        assert_eq!((first, second), ("inner", "outer"));
        assert!(inner >= 60.0 && outer >= 20.0 && (inner + outer - whole).abs() < 1.0, "{inner} + {outer} of {whole}");
        assert!(since.of(whole + 100.0).starts_with("in no part 10"), "{}", since.of(whole + 100.0));
        assert!(parts().since(&parts()).longest().is_empty());
    }
}
