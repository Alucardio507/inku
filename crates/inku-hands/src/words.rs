//! What the hands are told in words, a line each (`scripts/dev.sh live`, tests of a window). It waits as it goes: never on a
//! window's own thread. Places are pixels of the screen, as in its picture:
//!   key:ctrl+z   text:words   hold:ctrl+shift (hold: lets go)   move:x,y   wheel:3 (up: wheel:-3)   wait:ms
//!   click:x,y   rclick:x,y   drag:x,y,x,y[,x,y..]   mdrag:.. (the middle button)
//!   down:n   down:x,y   up:n   up:x,y (a key, or the left button there, held between lines: to look during a drag)

use crate::{Hands, LEFT, MIDDLE, RIGHT, keys};
use std::thread::sleep;
use std::time::Duration;

/// Longest `wait:`.
const MOST_WAIT: u64 = 10_000;

fn pause(ms: u64) {
    sleep(Duration::from_millis(ms));
}

fn places(text: &str, least: usize) -> Result<Vec<(f64, f64)>, String> {
    let numbers = text.split(',').map(|n| n.trim().parse::<f64>().ok().filter(|n| *n >= 0.0)).collect::<Option<Vec<_>>>().filter(|n| n.len() % 2 == 0 && n.len() >= least * 2);
    Ok(numbers.ok_or(format!("{text}: expected at least {least} x,y"))?.chunks(2).map(|p| (p[0], p[1])).collect())
}

fn press(hands: &Hands, key: u32, mods: u32, held: u32) {
    hands.hold(held | mods);
    hands.key(key, true);
    pause(20);
    hands.key(key, false);
    hands.hold(held);
    pause(20);
}

/// Do one line; `held`: the modifiers held down between lines.
pub fn act(hands: &Hands, line: &str, held: &mut u32) -> Result<(), String> {
    let (what, how) = line.split_once(':').ok_or("expected what:how")?;
    match what {
        "key" => {
            let (key, mods) = keys::combination(how)?;
            press(hands, key.ok_or("only modifiers: hold them with hold:")?, mods, *held);
        }
        "text" => {
            let typed = how.chars().map(|c| keys::typing(c).ok_or(format!("no key types {c}"))).collect::<Result<Vec<_>, _>>()?;
            typed.into_iter().for_each(|(key, shift)| press(hands, key, if shift { keys::SHIFT } else { 0 }, *held));
        }
        "hold" => {
            let (None, mods) = keys::combination(how)? else { return Err("only ctrl, shift and alt can be held".into()) };
            *held = mods;
            hands.hold(mods);
        }
        "down" | "up" => {
            let down = what == "down";
            if let Ok(at) = places(how, 1) {
                hands.go(at[0].0, at[0].1);
                pause(40);
                hands.button(LEFT, down);
            } else {
                hands.key(keys::combination(how)?.0.ok_or("only modifiers: hold them with hold:")?, down);
            }
            pause(40);
        }
        "move" => places(how, 1)?.into_iter().for_each(|(x, y)| {
            hands.go(x, y);
            pause(30);
        }),
        "wheel" => {
            let notches: i32 = how.parse().map_err(|_| "expected a number of notches")?;
            for _ in 0..notches.abs().min(100) {
                hands.wheel(notches.signum());
                pause(16);
            }
        }
        "wait" => pause(how.parse::<u64>().map_err(|_| "expected milliseconds")?.min(MOST_WAIT)),
        "click" | "rclick" => {
            let button = if what == "click" { LEFT } else { RIGHT };
            for (x, y) in places(how, 1)? {
                hands.go(x, y);
                pause(40);
                hands.button(button, true);
                pause(30);
                hands.button(button, false);
                pause(30);
            }
        }
        "drag" | "mdrag" => {
            let button = if what == "drag" { LEFT } else { MIDDLE };
            let all = places(how, 2)?;
            hands.go(all[0].0, all[0].1);
            pause(40);
            hands.button(button, true);
            for leg in all.windows(2) {
                let ((x, y), (to_x, to_y)) = (leg[0], leg[1]);
                let steps = ((to_x - x).hypot(to_y - y) / 12.0).clamp(4.0, 80.0) as u32;
                for i in 1..=steps {
                    let part = i as f64 / steps as f64;
                    hands.go(x + (to_x - x) * part, y + (to_y - y) * part);
                    pause(8);
                }
            }
            hands.button(button, false);
        }
        _ => return Err(format!("no action called {what}")),
    }
    Ok(())
}
