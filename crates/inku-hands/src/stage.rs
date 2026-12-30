//! Tests of a window as a user has it: the test program runs itself again, one ignored test of it, on a compositor of its own
//! out of sight (`scripts/headless.sh`). `Stage::run` is the outside; `inside` begins the test that has the window.

use std::path::{Path, PathBuf};
use std::process::Command;

/// Exit code of the shell part: nothing here to show a window on.
const NO_SCREEN: i32 = 77;

/// The folder of a run, for its config, log and pictures, in the one for temporary files (in memory, by the Nix shell and `scripts/dev.sh check`).
pub fn home(app: &str, part: &str) -> PathBuf {
    std::env::temp_dir().join(format!("{app}-trial")).join(format!("home-{part}"))
}

pub struct Stage<'a> {
    /// The ignored test that has the window, by its whole name, and which part of it to do.
    pub test: &'a str,
    pub part: &'a str,
    pub home: &'a Path,
    /// The screen's size.
    pub size: (u32, u32),
    /// More `K=V` for its environment.
    pub env: &'a str,
    /// Only on the fastest CPUs, to measure.
    pub fast: bool,
}

impl Stage<'_> {
    /// Ok(true): all went well, and its folder is gone. Ok(false): there can be no window here. Err: what went wrong; the folder stays.
    pub fn run(&self) -> Result<bool, String> {
        let Stage { test, part, home, size: (w, h), env, fast } = self;
        let script = format!(
            r#". scripts/headless.sh; headless_start 240 || exit {NO_SCREEN}
            "${{headless_msg[@]}}" 'output * mode --custom {w}x{h}@240Hz; default_border none' >/dev/null
            fast=$({fast} && fast_cores)
            ${{fast:+taskset -c "$fast"}} env "${{headless_env[@]}}" GDK_BACKEND=wayland GDK_DEBUG=no-portals XDG_CONFIG_HOME="$1/config" XDG_CACHE_HOME="$1/cache" XDG_DATA_HOME="$1/data" \
                TRIAL_INSIDE={part} {env} SWAYMSG="${{headless_msg[0]}}" SWAYSOCK="${{headless_msg[2]}}" timeout 100 "$0" --ignored --exact {test} --nocapture"#
        );
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let run = Command::new("bash").arg("-c").arg(script).arg(std::env::current_exe().unwrap()).arg(home).current_dir(root).output().unwrap();
        let said = format!("{}{}", String::from_utf8_lossy(&run.stdout), String::from_utf8_lossy(&run.stderr));
        if run.status.code() == Some(NO_SCREEN) {
            inku_diag::skip_test("no compositor out of sight on this machine (sway and a GPU's render node)");
            return Ok(false);
        }
        // (A panic says why on the lines after its place.)
        let mut said: Vec<&str> = said.lines().collect();
        let near = |i: usize| said[i.saturating_sub(2)..=i].iter().any(|l| l.contains("panicked"));
        let keep: Vec<bool> = (0..said.len()).map(|i| said[i].starts_with("trial:") || near(i)).collect();
        let mut keep = keep.into_iter();
        said.retain(|_| keep.next().unwrap());
        println!("{}", said.join("\n"));
        if run.status.success() {
            _ = std::fs::remove_dir_all(home);
            return Ok(true);
        }
        said.retain(|l| !l.starts_with("trial: ok"));
        Err(format!("{}\n(ended with {}; its log and pictures of it: {})", said.join("\n"), run.status, home.display()))
    }
}

/// Which part the test with the window is to do; None: it was not started by `Stage::run`. From here on a panic ends the program
/// (it would leave the window open, waited for until the time is up).
pub fn inside() -> Option<String> {
    let part = std::env::var("TRIAL_INSIDE").ok()?;
    let say = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |why| {
        say(why);
        inku_diag::log::write_state(); // (what the app knew, for `scripts/dev.sh check` to keep)
        std::process::exit(101);
    }));
    Some(part)
}
