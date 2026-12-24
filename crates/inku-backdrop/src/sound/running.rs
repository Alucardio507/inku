//! How the background's listening really goes, for whoever works on it: numbers only, never the
//! sound. While the diagnostic log is on, a summary in it now and then; with
//! `INKU_SOUND_TRACE=file.tsv`, a line every tenth of a second (what is heard, how old it is as
//! it is drawn, the scene).

use inku_audio::Sound;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Duration;

/// Times (s of sound heard) at which the log gets a summary; from then on every `REST`.
const FIRST: [f32; 3] = [10.0, 60.0, 300.0];
const REST: f32 = 1200.0;
/// The log keeps a limited number of lines: these take no more than so many of them.
const MOST: usize = 24;
/// Sound this old (s) when it is drawn is a gap: something stopped it on its way.
const LATE: f32 = 0.05;

pub(super) struct Running {
    trace: Option<BufWriter<File>>,
    began_us: i64,
    last_us: i64,
    traced_us: i64,
    told: usize,
    now: Counts,
    before: Sound,
}

/// Since the last summary.
#[derive(Clone, Copy, Default)]
struct Counts {
    seconds: f32,
    frames: u32,
    age: f32,
    oldest: f32,
    gaps: u32,
    looks: u32,
    hits: [u32; 4],
    volume: f32,
}

impl Running {
    pub(super) fn new() -> Running {
        let trace = std::env::var_os("INKU_SOUND_TRACE").and_then(|path| match File::create(path) {
            Ok(file) => Some(BufWriter::new(file)),
            Err(error) => {
                inku_diag::log::warn(format!("INKU_SOUND_TRACE: cannot write ({error})"));
                None
            }
        });
        let mut new = Running { trace, began_us: 0, last_us: 0, traced_us: 0, told: 0, now: Counts::default(), before: Sound::default() };
        new.write("s\tage_ms\tlooks\tkicks\tsnares\thats\tnotes\tvolume\tlevel\tperiod\tsteady\ttension\tdrops\tpart\tscale\tscale_sure\twide\ttail\techo\techo_after\trough\tbright\tscene\n");
        new
    }

    fn write(&mut self, line: &str) {
        if self.trace.as_mut().is_some_and(|t| t.write_all(line.as_bytes()).and_then(|()| t.flush()).is_err()) {
            self.trace = None;
        }
    }

    /// Once a picture. `age`: how long ago the sound was heard, None = silence.
    pub(super) fn frame(&mut self, now_us: i64, age: Option<Duration>, sound: &Sound, scene: impl Fn() -> String) {
        let dt = (now_us - self.last_us) as f32 / 1e6;
        self.last_us = now_us;
        let before = std::mem::replace(&mut self.before, *sound);
        if self.trace.is_none() && !inku_diag::log::enabled() {
            return;
        }
        if self.began_us == 0 {
            self.began_us = now_us;
        }
        let Some(age) = age.map(|a| a.as_secs_f32()) else { return };
        // (A pause in drawing is no slow picture.)
        if !(0.0..1.0).contains(&dt) {
            return;
        }
        let c = &mut self.now;
        c.seconds += dt;
        c.frames += 1;
        c.age += age;
        c.oldest = c.oldest.max(age);
        c.gaps += (age > LATE) as u32;
        c.volume += sound.volume;
        c.looks += sound.looks.saturating_sub(before.looks);
        let of = |s: &Sound| [s.beats, s.snaps, s.ticks, s.notes];
        for ((many, now), then) in c.hits.iter_mut().zip(of(sound)).zip(of(&before)) {
            *many += now.saturating_sub(then);
        }
        if self.trace.is_some() && now_us - self.traced_us >= 100_000 {
            self.traced_us = now_us;
            let s = sound;
            self.write(&format!(
                "{:.2}\t{:.1}\t{}\t{}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.3}\t{:.2}\t{:.2}\t{}\t{}\t{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{:.3}\t{:.2}\t{:.2}\t{}\n",
                (now_us - self.began_us) as f64 / 1e6, age * 1000.0, s.looks, s.beats, s.snaps, s.ticks, s.notes, s.volume, s.level, s.period, s.steady, s.tension, s.drops, s.part, s.scale, s.scale_sure, s.wide, s.tail, s.echo, s.echo_after, s.rough, s.bright, scene()
            ));
        }
        if self.now.seconds >= FIRST.get(self.told).copied().unwrap_or(REST) && self.told < MOST {
            self.told += 1;
            let line = summary(&self.now, sound, &scene());
            inku_diag::log::note(line);
            self.now = Counts::default();
        }
    }
}

fn summary(c: &Counts, s: &Sound, scene: &str) -> String {
    let (n, a_second) = (c.frames.max(1) as f32, 1.0 / c.seconds.max(1e-3));
    let hits = c.hits.map(|h| format!("{:.1}", h as f32 * a_second)).join("/");
    format!(
        "background sound, {:.0} s: {:.0} pictures/s, sound {:.0} ms old when drawn (oldest {:.0}, over 50 ms in {}), {:.0} looks/s of 94, kick/snare/hat/note a second {hits}, volume {:.2}, beat {:.2} s, wide {:.2}, reverb {:.2}, echo {:.2}, scene {scene}",
        c.seconds, n * a_second, c.age / n * 1000.0, c.oldest * 1000.0, c.gaps, c.looks as f32 * a_second, c.volume / n, s.period, s.wide, s.tail, s.echo
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_summary_fits_a_line_of_the_log() {
        let c = Counts { seconds: 1200.0, frames: 288_000, age: 2000.0, oldest: 0.149, gaps: 28_800, looks: 112_000, hits: [9999; 4], volume: 200_000.0 };
        let line = summary(&c, &Sound::default(), "Stream");
        assert!(line.len() <= 300 && line.contains("240 pictures/s") && line.contains("93 looks/s"), "{} {line}", line.len());
    }
}
