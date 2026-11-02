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

/// What a drawing is called.
#[derive(Clone, Debug, PartialEq)]
pub enum DrawingName {
    /// Our own three-word name: saved as `drawing_<name>_<date>_<time>.jxl`.
    Words(String),
    /// A file that doesn't follow our naming (old style, renamed, from elsewhere) simply
    /// keeps the name it has: no guessing, no renaming.
    Plain(String),
}

impl DrawingName {
    pub fn random() -> Self {
        DrawingName::Words(random_name())
    }

    /// From the name of a file that was just opened.
    pub fn from_file_name(file: &str) -> Self {
        let stem = file.rsplit_once('.').map_or(file, |(s, _)| s);
        match words_in(stem) {
            Some(w) => DrawingName::Words(w),
            None if stem.trim().is_empty() => DrawingName::random(),
            None => DrawingName::Plain(stem.to_string()),
        }
    }

    /// Shown in the title bar.
    pub fn title(&self) -> &str {
        match self {
            DrawingName::Words(w) | DrawingName::Plain(w) => w,
        }
    }

    /// The suggested file name when saving. `stamp` is the date and time.
    pub fn file_name(&self, stamp: &str) -> String {
        match self {
            DrawingName::Words(w) => format!("drawing_{w}_{stamp}.jxl"),
            DrawingName::Plain(p) => format!("{p}.jxl"),
        }
    }
}

/// `drawing_<three-word-name>_...` -> the three-word name. Each word needs a letter in it, so a
/// date (`drawing_2026-11-01_...`) is never mistaken for a name.
fn words_in(stem: &str) -> Option<String> {
    let name = stem.strip_prefix("drawing_")?.split('_').next()?;
    let parts: Vec<&str> = name.split('-').collect();
    let ok = parts.len() == 3
        && parts.iter().all(|p| {
            p.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit()) && p.chars().any(|c| c.is_ascii_lowercase())
        });
    ok.then(|| name.to_string())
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
        let n = DrawingName::Words("quiet-amber-fox".into());
        let f = n.file_name("2026-11-01_12-00-00");
        assert_eq!(f, "drawing_quiet-amber-fox_2026-11-01_12-00-00.jxl");
        assert_eq!(DrawingName::from_file_name(&f), n);
        assert_eq!(n.title(), "quiet-amber-fox");
    }

    #[test]
    fn other_files_keep_their_own_name() {
        // an old-style dated name must not be taken for a word name
        let old = DrawingName::from_file_name("drawing_2026-11-01_12-00-00.jxl");
        assert_eq!(old, DrawingName::Plain("drawing_2026-11-01_12-00-00".into()));
        assert_eq!(old.file_name("ignored"), "drawing_2026-11-01_12-00-00.jxl");
        assert_eq!(DrawingName::from_file_name("holiday.jxl"), DrawingName::Plain("holiday".into()));
        assert_eq!(DrawingName::from_file_name("drawing_two-words_x.jxl"), DrawingName::Plain("drawing_two-words_x".into()));
        assert!(matches!(DrawingName::from_file_name(".jxl"), DrawingName::Words(_)));
    }
}
