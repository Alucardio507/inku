//! The application's single bounded CPU execution pool.
//!
//! GTK-facing code schedules work elsewhere (for example with `gio::spawn_blocking`); this
//! module is only for synchronous CPU kernels.  Rayon owns one process-wide worker pool, so
//! nested document/effect operations share the same bounded set of workers instead of each
//! building a fresh collection of scoped threads.

use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::{Arc, Once, atomic::{AtomicBool, Ordering}};

const MAX_WORKERS: usize = 32;
static INIT: Once = Once::new();

/// Cooperative cancellation for an application-level CPU job. Kernels check this between
/// independent chunks; callers still validate the document revision before applying results.
#[derive(Clone, Debug)]
pub(crate) struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub(crate) fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }

    pub(crate) fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }

    pub(crate) fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

thread_local! {
    static ACTIVE_CANCELLATION: RefCell<Option<CancellationToken>> = const { RefCell::new(None) };
}

struct RestoreCancellation(Option<CancellationToken>);

impl Drop for RestoreCancellation {
    fn drop(&mut self) {
        ACTIVE_CANCELLATION.with(|slot| {
            slot.replace(self.0.take());
        });
    }
}

/// Bind a cancellation token to a synchronous kernel invocation. Parallel helpers capture it
/// before dispatch, so worker threads cooperatively stop taking new chunks after cancellation.
pub(crate) fn with_cancellation<R>(token: &CancellationToken, f: impl FnOnce() -> R) -> R {
    let previous = ACTIVE_CANCELLATION.with(|slot| slot.replace(Some(token.clone())));
    let _restore = RestoreCancellation(previous);
    f()
}

fn current_cancellation() -> Option<CancellationToken> {
    ACTIVE_CANCELLATION.with(|slot| slot.borrow().clone())
}


fn ensure_pool() {
    INIT.call_once(|| {
        let workers = std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .clamp(1, MAX_WORKERS);
        // Another library may have initialised Rayon's global pool first.  In that case its
        // pool is still the one shared pool and we deliberately keep using it.
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .thread_name(|i| format!("ink-cpu-{i}"))
            .build_global();
    });
}

/// Apply an independent mutable operation to each item, in place.
pub(crate) fn par_each<T: Send>(items: &mut [T], f: impl Fn(&mut T) + Send + Sync) {
    let cancel = current_cancellation();
    let run = |item: &mut T| {
        if !cancel.as_ref().is_some_and(CancellationToken::is_cancelled) {
            f(item);
        }
    };
    if items.len() < 4 {
        for item in items.iter_mut() {
            if cancel.as_ref().is_some_and(CancellationToken::is_cancelled) { break; }
            run(item);
        }
        return;
    }
    ensure_pool();
    items.par_iter_mut().for_each(run);
}

/// Map an indexed slice in parallel while preserving input order in the result.
pub(crate) fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Send + Sync) -> Vec<R> {
    if items.len() < 4 {
        return items.iter().map(f).collect();
    }
    ensure_pool();
    items.par_iter().map(f).collect()
}

/// Process mutable chunks in parallel. The callback receives the stable chunk index.
pub(crate) fn par_chunks<T: Send>(
    data: &mut [T],
    chunk_len: usize,
    f: impl Fn(usize, &mut [T]) + Send + Sync,
) {
    if data.is_empty() || chunk_len == 0 {
        return;
    }
    let cancel = current_cancellation();
    let chunks = data.len().div_ceil(chunk_len);
    let run = |index, chunk: &mut [T]| {
        if !cancel.as_ref().is_some_and(CancellationToken::is_cancelled) {
            f(index, chunk);
        }
    };
    if chunks < 4 {
        for (index, chunk) in data.chunks_mut(chunk_len).enumerate() {
            if cancel.as_ref().is_some_and(CancellationToken::is_cancelled) { break; }
            run(index, chunk);
        }
        return;
    }
    ensure_pool();
    data.par_chunks_mut(chunk_len)
        .enumerate()
        .for_each(|(index, chunk)| run(index, chunk));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn cancellation_stops_serial_chunk_dispatch_after_the_current_chunk() {
        let token = CancellationToken::new();
        let mut values = vec![0usize; 3];
        with_cancellation(&token, || {
            par_chunks(&mut values, 1, |index, chunk| {
                chunk[0] = index + 1;
                token.cancel();
            });
        });
        assert_eq!(values, vec![1, 0, 0]);
    }

    #[test]
    fn parallel_helpers_preserve_order_and_cover_every_item_once() {
        let input: Vec<usize> = (0..100).collect();
        let mapped = par_map(&input, |n| n * n);
        assert_eq!(mapped, input.iter().map(|n| n * n).collect::<Vec<_>>());

        let mut values = vec![0usize; 100];
        par_each(&mut values, |n| *n = 7);
        assert!(values.iter().all(|&n| n == 7));

        let mut chunks = vec![0usize; 100];
        let visits = AtomicUsize::new(0);
        par_chunks(&mut chunks, 5, |index, chunk| {
            visits.fetch_add(1, Ordering::Relaxed);
            chunk.fill(index + 1);
        });
        assert_eq!(visits.load(Ordering::Relaxed), 20);
        for (index, chunk) in chunks.chunks(5).enumerate() {
            assert!(chunk.iter().all(|&n| n == index + 1));
        }
    }
}
