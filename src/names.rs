//! Random three-word drawing names ("quiet-amber-fox"), so a drawing is recognisable in a
//! folder without anybody having to name it.
//!
//! The words come from `assets/words.txt` (one word per line, blank lines ignored), which is
//! compiled into the binary: edit the .txt before building to change the vocabulary.
//! Anything that is not a letter or digit is dropped from a word and it is lower-cased, so the
//! name is always safe in a file name and `-` / `_` stay unambiguous separators.
//!
//! The name travels in the saved file's name, `drawing_<three-word-name>_<date>_<time>.jxl`,
//! and is read back from there when a file is opened.

use gtk4::glib;

const WORDS: &str = include_str!("../assets/words.txt");

/// What a drawing is called when the word list is unusable.
const FALLBACK: [&str; 3] = ["blank", "paper", "sheet"];

fn clean(w: &str) -> Option<String> {
    let w: String = w.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
    (!w.is_empty()).then_some(w)
}

fn vocabulary() -> Vec<String> {
    let mut v: Vec<String> = WORDS.lines().filter_map(clean).collect();
    v.sort();
    v.dedup();
    v
}

/// Three different words (repeats only if the list has fewer than three), joined with `-`.
fn pick(words: &[String], mut rnd: impl FnMut(usize) -> usize) -> String {
    if words.is_empty() {
        return FALLBACK.join("-");
    }
    let mut chosen: Vec<&str> = Vec::with_capacity(3);
    while chosen.len() < 3 {
        let w = words[rnd(words.len()) % words.len()].as_str();
        if words.len() < 3 || !chosen.contains(&w) {
            chosen.push(w);
        }
    }
    chosen.join("-")
}

pub fn random_name() -> String {
    pick(&vocabulary(), |n| glib::random_int_range(0, n as i32) as usize)
}

/// The name stored in a file name written by `file_name`; None for any other file name.
pub fn from_file_name(file: &str) -> Option<String> {
    let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
    let name = stem.strip_prefix("drawing_")?.split('_').next()?;
    let parts: Vec<&str> = name.split('-').collect();
    let ok = parts.len() == 3
        && parts.iter().all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()));
    ok.then(|| name.to_string())
}

/// The suggested file name: `drawing_quiet-amber-fox_2026-11-01_12-00-00.jxl`.
pub fn file_name(name: &str, stamp: &str) -> String {
    format!("drawing_{name}_{stamp}.jxl")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn word_list_is_usable() {
        assert!(vocabulary().len() >= 50);
    }

    #[test]
    fn picks_three_distinct_words_and_survives_a_bad_rng() {
        let words: Vec<String> = ["a", "b", "c", "d"].iter().map(|s| s.to_string()).collect();
        let mut i = 0;
        let n = pick(&words, |_| {
            i += 1;
            i / 4 // repeats a lot before moving on
        });
        let parts: Vec<&str> = n.split('-').collect();
        assert_eq!(parts.len(), 3);
        assert!(parts[0] != parts[1] && parts[0] != parts[2] && parts[1] != parts[2]);
        assert_eq!(pick(&[], |_| 0), "blank-paper-sheet");
    }

    #[test]
    fn name_round_trips_through_the_file_name() {
        let f = file_name("quiet-amber-fox", "2026-11-01_12-00-00");
        assert_eq!(f, "drawing_quiet-amber-fox_2026-11-01_12-00-00.jxl");
        assert_eq!(from_file_name(&f).as_deref(), Some("quiet-amber-fox"));
        assert_eq!(from_file_name("holiday.jxl"), None);
        assert_eq!(from_file_name("drawing_2026-11-01_12-00-00.jxl"), None); // old style: no words
        assert_eq!(from_file_name("drawing_two-words_x.jxl"), None);
    }
}
