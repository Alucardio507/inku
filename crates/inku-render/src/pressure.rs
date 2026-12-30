//! Giving memory back when the card or the machine runs short of it, whatever took it: full
//! residency ends, what can be rebuilt from the document is dropped down to a small rest, and
//! the atlas pages that empties go back to the driver. The document itself is never touched.

use super::*;
use std::time::{Duration, Instant};

/// Video memory is short with less than this free (a sixteenth of a smaller card)...
const VRAM_LOW: u64 = 1 << 30;
/// ...and the machine's memory with less than this available (a tenth of a smaller machine).
const RAM_LOW: u64 = 2 << 30;
/// Once short, it stays so until this many times as much is free...
const ENOUGH: u64 = 2;
/// ...and this long at least: refilled at once, two programs could take it from each other in turns.
const HOLD: Duration = Duration::from_secs(30);
/// Below how much free video memory a card with `total` is short of it.
pub(super) fn vram_low(total: u64) -> u64 {
    VRAM_LOW.min(total / 16)
}

/// How often `relieve_memory` looks.
const LOOK_EVERY: Duration = Duration::from_secs(2);
/// While short, the caches keep this part of what they usually may.
const SHORT_SHARE: usize = 4;

/// Whether memory is short, and since when at the latest.
#[derive(Default)]
pub(super) struct Short {
    last_low: Option<Instant>,
    /// When `relieve_memory` last looked.
    measured_at: Option<Instant>,
    /// The last look gave empty pages back: the card's figure the next one gets can be from before.
    gave_empty: bool,
}

impl Short {
    pub(super) fn is_short(&self) -> bool {
        self.last_low.is_some()
    }

    /// What a cache that usually keeps `bytes` may keep now.
    pub(super) fn budget(&self, bytes: usize) -> usize {
        if self.is_short() { bytes / SHORT_SHARE } else { bytes }
    }

    /// The card's figure, if it can tell that memory gets short: not after empty pages went (see
    /// `gave_empty`). Once it is short the figure counts all the same: without one that would end.
    fn judged(&mut self, vram: Option<(u64, u64)>) -> Option<(u64, u64)> {
        let old = std::mem::take(&mut self.gave_empty);
        vram.filter(|_| !old || self.is_short())
    }

    /// Follow the figures read at `now` (see `is_low`).
    fn follow(&mut self, vram: Option<(u64, u64)>, ram: Option<(u64, u64)>, now: Instant) {
        if is_low(vram, ram, self.is_short()) {
            self.last_low = Some(now);
        } else if self.last_low.is_some_and(|t| now.duration_since(t) >= HOLD) {
            self.last_low = None;
        }
    }
}

/// Whether the card's or the machine's memory, each (free, total) where known, is low;
/// `short`: it was until now (more must then be free, see `ENOUGH`).
fn is_low(vram: Option<(u64, u64)>, ram: Option<(u64, u64)>, short: bool) -> bool {
    let times = if short { ENOUGH } else { 1 };
    vram.is_some_and(|(free, total)| free < vram_low(total) * times)
        || ram.is_some_and(|(free, total)| free < RAM_LOW.min(total / 10) * times)
}

impl TileTextureCache {
    /// Look at the memory there is (every `LOOK_EVERY` at most) and give back what this cache
    /// can when it is short, or when other programs leave no room for full residency any more.
    /// To be called now and then, also while nothing is drawn. True if the canvas should draw again.
    pub fn relieve_memory(&mut self, stack: &LayerStack) -> bool {
        if self.gpu.is_none() || self.short.measured_at.is_some_and(|t| t.elapsed() < LOOK_EVERY) {
            return false;
        }
        self.short.measured_at = Some(Instant::now());
        let vram = inku_gpu::video_memory_lately().map(|v| (v.total.saturating_sub(v.used), v.total));
        self.relieve(stack, vram, inku_diag::perf::system_memory())
    }

    /// `relieve_memory` with the figures given: (free, total) of the card and of the machine.
    pub(super) fn relieve(&mut self, stack: &LayerStack, vram: Option<(u64, u64)>, ram: Option<(u64, u64)>) -> bool {
        // (What a stroke or an effect's preview shows is newer than the document: not now.)
        let ahead = &self.ahead;
        if !(ahead.sources.is_empty() && ahead.tiles.is_empty() && self.previews.is_empty()) {
            return false;
        }
        let vram = self.short.judged(vram);
        // Sources no layer shows and atlas pages nothing is in go first, before it is short: that
        // costs nothing shown. (A drawing that no longer fits leaves gigabytes of empty pages, and
        // all it had was given back.)
        let empty = if is_low(vram, None, true) {
            self.residency.spare = 0;
            self.trim_sources(stack, 0);
            self.gpu.as_mut().map_or(0, |gpu| gpu.release_empty_pages())
        } else {
            0
        };
        self.short.gave_empty = empty > 0;
        if empty > 0 {
            inku_diag::log::info(format!("video memory gets short: gave back {} nothing was in", inku_diag::perf::format_bytes(empty)));
        }
        let vram = vram.map(|(free, total)| (free + empty, total));
        let (was_short, was_resident) = (self.short.is_short(), self.residency.on);
        self.short.follow(vram, ram, Instant::now());
        self.update_residency(stack, self.smooth);
        let short = self.short.is_short();
        if short != was_short {
            let figure = |m: Option<(u64, u64)>| m.map_or("?".into(), |(free, _)| inku_diag::perf::format_bytes(free));
            let held = if short { inku_gpu::shared_context().map_or(String::new(), |gpu| format!("; held: {}", gpu.memory_holders())) } else { String::new() };
            inku_diag::log::info(format!(
                "memory {}: {} of video memory free, {} of the machine's{held}",
                if short { "short, giving back what can be rebuilt" } else { "no longer short" },
                figure(vram),
                figure(ram),
            ));
        }
        let left_residency = was_resident && !self.residency.on;
        if !short && !left_residency {
            // (No longer short: a pass brings full residency back.)
            return was_short;
        }
        let held = (self.textures.len(), self.sources.len());
        // What the last frames showed stays: nothing blinks.
        let shown: HashSet<TileKey> = self.textures.iter().filter(|(_, t)| t.used >= self.prev_walk_tick).map(|(key, _)| *key).collect();
        trim_lru(&mut self.textures, self.short.budget(GPU_RETAINED_BYTES), |entry| entry.used, |key| shown.contains(key));
        if left_residency || !was_short {
            // (All of them at once, so their pages empty; a merge uploads again what it reads.)
            self.sources.retain(|_, source| !matches!(source.pixels, SourceRef::Slot(_)));
        } else {
            self.trim_sources(stack, 0);
        }
        let freed = self.gpu.as_mut().map_or(0, |gpu| gpu.release_empty_pages());
        let dropped = held != (self.textures.len(), self.sources.len());
        if dropped {
            self.signature = None; // (the next pass looks at every tile it wants again)
        }
        if freed > 0 {
            inku_diag::log::info(format!("gave back {} of video memory", inku_diag::perf::format_bytes(freed)));
        }
        if short && !was_short {
            inku_diag::perf::trim_memory();
        }
        dropped || left_residency
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn short_starts_low_and_ends_with_room_after_a_while() {
        let start = Instant::now();
        let at = |secs| start + Duration::from_secs(secs);
        let card = |free| Some((free, 16 * GIB));
        let mut short = Short::default();
        short.follow(card(GIB), Some((3 * GIB, 32 * GIB)), at(0));
        assert!(!short.is_short(), "just enough of both");
        short.follow(card(GIB - 1), None, at(2));
        assert!(short.is_short() && short.budget(400) == 100);
        short.follow(card(GIB + GIB / 2), None, at(40));
        assert!(short.is_short(), "more must be free to end it");
        short.follow(card(3 * GIB), None, at(60));
        assert!(short.is_short(), "not at once");
        short.follow(card(3 * GIB), None, at(71));
        assert!(!short.is_short() && short.budget(400) == 400);
        short.follow(None, Some((GIB, 32 * GIB)), at(80));
        assert!(short.is_short(), "the machine's memory counts too");
        assert!(!is_low(Some((GIB / 4, 2 * GIB)), None, false), "a small card is measured by its size");
        assert!(!is_low(None, None, true), "unknown: never short");
        // The look after one that gave empty pages back, long after the last (a transform was held).
        (short.gave_empty, short.last_low) = (true, Some(at(80)));
        let figure = short.judged(card(GIB / 2));
        short.follow(figure, None, at(200));
        assert!(short.is_short(), "an old figure does not end it");
        (short.gave_empty, short.last_low) = (true, None);
        assert!(short.judged(card(GIB / 2)).is_none() && short.judged(card(GIB / 2)).is_some(), "nor start it, that once");
    }
}
