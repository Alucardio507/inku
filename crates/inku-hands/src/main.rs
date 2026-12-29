//! Does what it is told, a line each on its input (`words`), and answers `ok` or why not (`scripts/dev.sh live`)

use inku_hands::{Hands, words::act};
use std::io::BufRead;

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
