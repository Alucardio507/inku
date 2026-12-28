//! Does what it is told, a line each on its input, and answers `ok` or why not (`scripts/dev.sh live`).
//! Places are pixels of the screen, as in its picture:
//!   key:ctrl+z   text:words   hold:ctrl+shift (hold: lets go)   move:x,y   wheel:3 (up: wheel:-3)   wait:ms
//!   click:x,y   rclick:x,y   drag:x,y,x,y[,x,y..]   mdrag:.. (the middle button)

use inku_hands::{Hands, LEFT, MIDDLE, RIGHT, keys};
use std::io::BufRead;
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

fn act(hands: &Hands, line: &str, held: &mut u32) -> Result<(), String> {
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

fn main() {
    let size = std::env::args().nth(1).and_then(|s| s.split_once('x').and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))).expect("the screen's size, as 2560x1440");
    let hands = Hands::new(size).expect("a compositor with virtual input");
    hands.go(size.0 as f64 * 0.5, size.1 as f64 * 0.5);
    println!("ready");
    let mut held = 0;
    for line in std::io::stdin().lock().lines().map_while(Result::ok) {
        match act(&hands, &line, &mut held) {
            Ok(()) => println!("ok {line}"),
            Err(why) => println!("cannot {line}: {why}"),
        }
    }
}
