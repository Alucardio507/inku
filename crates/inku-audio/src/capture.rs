//! Listening: PipeWire's own `pw-record`, run as a child whose samples come through a pipe and
//! are worked out on a thread of their own. A child rather than a library: inku needs nothing
//! more to start, and where the tool is missing there is simply silence.

use crate::analysis::{Analyser, HOP, RATE};
use crate::{Sound, Source};
use std::io::Read;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// Nothing new for this long is silence (an output nothing plays on sends nothing).
const STALE: Duration = Duration::from_millis(150);
/// Wait before starting again when the recording ended by itself (PipeWire restarted).
const RETRY: Duration = Duration::from_secs(2);
/// Bytes of a frame: two 32-bit floats.
const FRAME: usize = 8;

/// Marked so the desktop treats it as what it is, a look at an output:
/// * `stream.capture.sink`: what an output plays, never a microphone.
/// * `stream.monitor`: a Bluetooth headset keeps its music quality (WirePlumber puts it into
///   headset mode for anything else that records).
/// * `node.passive`: an output nothing plays on may still go to sleep.
const PROPERTIES: &str = "{ stream.capture.sink=true stream.monitor=true node.passive=true \
    application.name=inku node.name=inku-listener media.name=\"inku background\" }";

#[derive(Default)]
struct State {
    stopped: bool,
    child: Option<Child>,
    heard: Option<(Instant, Sound)>,
}

type Shared = Arc<Mutex<State>>;

fn lock(state: &Shared) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Listens from `start` until it is dropped.
pub struct Listener {
    state: Shared,
    thread: Option<thread::Thread>,
}

impl Listener {
    pub fn start(source: &Source) -> Listener {
        let state = Shared::default();
        let (theirs, source) = (state.clone(), source.clone());
        let thread = thread::Builder::new().name("inku-audio".into()).spawn(move || match source {
            Source::Auto => listen(&theirs, None),
            Source::Output(name) => listen(&theirs, Some(&name)),
            Source::Demo => play_demo(&theirs),
        });
        if let Err(error) = &thread {
            inku_diag::log::warn(format!("listening to sound: no thread ({error})"));
        }
        Listener { state, thread: thread.ok().map(|t| t.thread().clone()) }
    }

    /// What is heard now, and how long ago that was worked out: silence and None if nothing is.
    pub fn sound(&self) -> (Sound, Option<Duration>) {
        lock(&self.state).heard.map(|(at, s)| (s, at.elapsed())).filter(|(_, age)| *age < STALE).map_or((Sound::default(), None), |(s, age)| (s, Some(age)))
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        let mut state = lock(&self.state);
        state.stopped = true;
        if let Some(child) = &mut state.child {
            let _ = child.kill(); // (its thread sees the pipe end, and collects it)
        }
        drop(state);
        if let Some(thread) = &self.thread {
            thread.unpark();
        }
    }
}

fn recorder(output: Option<&str>) -> Command {
    let mut command = Command::new("pw-record");
    command.args(["--raw", "--format", "f32", "--channels", "2", "--rate"]).arg(RATE.to_string());
    // (One hop: asking for less would make the whole desktop's audio work in smaller steps.)
    command.arg("--latency").arg(HOP.to_string()).args(["--properties", PROPERTIES]);
    if let Some(name) = output {
        command.arg("--target").arg(name);
    }
    command.arg("-").stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
    // SAFETY: prctl is async-signal-safe and touches only the new process: it ends with the
    // thread that started it, even if inku is killed.
    unsafe {
        command.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
            Ok(())
        });
    }
    command
}

fn listen(state: &Shared, output: Option<&str>) {
    loop {
        let mut pipe = {
            let mut state = lock(state);
            if state.stopped {
                return;
            }
            match recorder(output).spawn() {
                Ok(mut child) => {
                    let pipe = child.stdout.take().expect("piped above");
                    state.child = Some(child);
                    pipe
                }
                Err(error) => {
                    inku_diag::log::warn(format!("listening to sound: pw-record did not start ({error})"));
                    return;
                }
            }
        };
        let mut analyser = Analyser::new();
        let (mut bytes, mut have) = ([0u8; HOP * FRAME], 0);
        while let Ok(n @ 1..) = pipe.read(&mut bytes[have..]) {
            have += n;
            let whole = have / FRAME * FRAME;
            let frames = bytes[..whole].as_chunks::<FRAME>().0.iter().map(|&[a, b, c, d, e, f, g, h]| (f32::from_le_bytes([a, b, c, d]), f32::from_le_bytes([e, f, g, h])));
            if let Some(sound) = analyser.push(frames) {
                lock(state).heard = Some((Instant::now(), sound));
            }
            bytes.copy_within(whole..have, 0);
            have -= whole;
        }
        let child = lock(state).child.take();
        if let Some(mut child) = child {
            let _ = child.kill();
            let _ = child.wait();
        }
        if lock(state).stopped {
            return;
        }
        inku_diag::log::note("listening to sound: the recording ended, starting it again");
        thread::park_timeout(RETRY);
    }
}

fn play_demo(state: &Shared) {
    let mut analyser = Analyser::new();
    let mut beat = crate::demo::beat();
    let hop = Duration::from_secs_f64(HOP as f64 / RATE as f64);
    let mut next = Instant::now();
    while !lock(state).stopped {
        if let Some(sound) = analyser.push(beat.by_ref().take(HOP)) {
            lock(state).heard = Some((Instant::now(), sound));
        }
        next += hop;
        thread::sleep(next.saturating_duration_since(Instant::now()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_demo_is_heard_until_it_is_dropped() {
        let listener = Listener::start(&Source::Demo);
        let started = Instant::now();
        while listener.sound().0.beats < 2 {
            assert!(started.elapsed().as_secs() < 10, "no beat heard");
            thread::sleep(Duration::from_millis(5));
        }
        assert!(listener.sound().0.bands.iter().any(|&b| b > 0.0));
        let state = Arc::downgrade(&listener.state);
        drop(listener);
        while state.strong_count() > 0 {
            assert!(started.elapsed().as_secs() < 20, "the thread did not stop");
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// `INKU_SOUND_NODE=name cargo test -p inku-audio -- --ignored`: what a real output plays.
    #[test]
    #[ignore = "needs PipeWire and something playing"]
    fn a_real_output_is_heard() {
        let source = std::env::var("INKU_SOUND_NODE").map_or(Source::Auto, Source::Output);
        let listener = Listener::start(&source);
        let mut most = Sound::default();
        for _ in 0..400 {
            thread::sleep(Duration::from_millis(10));
            let (s, _) = listener.sound();
            most.beats = most.beats.max(s.beats);
            most.bands.iter_mut().zip(&s.bands).for_each(|(m, b)| *m = m.max(*b));
        }
        println!("{source:?}: {most:?}");
        assert!(most.bands.iter().any(|&b| b > 0.1));
    }
}
