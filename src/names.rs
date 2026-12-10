//! Random three-word drawing names ("quiet-amber-fox"), so a drawing is recognisable in a
//! folder without anybody having to name it.
//!
//! A name is always mood + colour + thing, in natural English order, so it reads as a phrase:
//! one word each from `assets/adjectives.txt`, `assets/colors.txt` and `assets/nouns.txt`
//! (one word per line, blank lines ignored), compiled into the binary: edit the .txt files
//! before building to change the vocabulary. Anything that is not a letter or digit is dropped
//! from a word and it is lower-cased, so the name is always safe in a file name and `-` / `_`
//! stay unambiguous separators.
//!
//! The name travels in the saved file's name, `art_<three-word-name>_<date>_<time>.jxl`, and is
//! read back from there when a file is opened (older `drawing_` files are still recognised).

use gtk4::glib;

const ADJECTIVES: &str = include_str!("../assets/adjectives.txt");
const COLORS: &str = include_str!("../assets/colors.txt");
const NOUNS: &str = include_str!("../assets/nouns.txt");

/// What a drawing is called when a word list is unusable.
const FALLBACK: [&str; 3] = ["blank", "white", "paper"];

/// The file-name prefix of a drawing with a word name; `drawing_` is the old one, still read.
const PREFIX: &str = "art_";
const OLD_PREFIX: &str = "drawing_";

fn clean(w: &str) -> Option<String> {
    let w: String = w.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
    (!w.is_empty()).then_some(w)
}

fn vocabulary(list: &str) -> Vec<String> {
    let mut v: Vec<String> = list.lines().filter_map(clean).collect();
    v.sort();
    v.dedup();
    v
}

/// One word from each list (adjective, colour, noun), joined with `-`.
fn pick(lists: [&[String]; 3], mut rnd: impl FnMut(usize) -> usize) -> String {
    if lists.iter().any(|l| l.is_empty()) {
        return FALLBACK.join("-");
    }
    lists.map(|l| l[rnd(l.len()) % l.len()].as_str()).join("-")
}

pub fn random_name() -> String {
    let (a, c, n) = (vocabulary(ADJECTIVES), vocabulary(COLORS), vocabulary(NOUNS));
    pick([&a, &c, &n], |n| glib::random_int_range(0, n as i32) as usize)
}

/// What a drawing is called.
#[derive(Clone, Debug, PartialEq)]
pub enum DrawingName {
    /// Our own three-word name: saved as `art_<name>_<date>_<time>.jxl`.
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
    /// The file name for a save made at `stamp`. Every save gets a name of its own (older
    /// copies are kept): a plain name gets the stamp too, in place of a stamp it already ends in.
    pub fn file_name(&self, stamp: &str) -> String {
        match self {
            DrawingName::Words(w) => format!("{PREFIX}{w}_{stamp}.jxl"),
            DrawingName::Plain(p) => {
                let base = without_stamp(p);
                if base.is_empty() { format!("{PREFIX}{stamp}.jxl") } else { format!("{base}_{stamp}.jxl") }
            }
        }
    }
}

/// `holiday_2026-11-01_12-00-00` -> `holiday`: a trailing `_<date>_<time>` stamp (as
/// `file_name` writes it) taken off, so saving again does not pile stamps up.
fn without_stamp(stem: &str) -> &str {
    const SHAPE: &[u8] = b"_dddd-dd-dd_dd-dd-dd";
    let b = stem.as_bytes();
    if b.len() < SHAPE.len() {
        return stem;
    }
    let tail = &b[b.len() - SHAPE.len()..];
    let fits = tail.iter().zip(SHAPE).all(|(&c, &want)| if want == b'd' { c.is_ascii_digit() } else { c == want });
    if fits { &stem[..stem.len() - SHAPE.len()] } else { stem }
}

/// `art_<three-word-name>_...` (or the old `drawing_...`) -> the three-word name. Each word
/// needs a letter in it, so a date (`art_2026-11-01_...`) is never mistaken for a name.
fn words_in(stem: &str) -> Option<String> {
    let name = stem.strip_prefix(PREFIX).or_else(|| stem.strip_prefix(OLD_PREFIX))?.split('_').next()?;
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
    fn word_lists_are_usable() {
        for list in [ADJECTIVES, COLORS, NOUNS] {
            assert!(vocabulary(list).len() >= 40);
        }
    }

    #[test]
    fn picks_adjective_colour_noun_and_survives_a_bad_rng() {
        let l = |w: &[&str]| w.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let (a, c, n) = (l(&["quiet"]), l(&["amber", "teal"]), l(&["fox"]));
        assert_eq!(pick([&a, &c, &n], |_| 7), "quiet-teal-fox");
        assert_eq!(pick([&a, &[], &n], |_| 0), "blank-white-paper");
        let real = random_name();
        assert_eq!(real.split('-').count(), 3);
    }

    #[test]
    fn name_round_trips_through_the_file_name() {
        let n = DrawingName::Words("quiet-amber-fox".into());
        let f = n.file_name("2026-11-01_12-00-00");
        assert_eq!(f, "art_quiet-amber-fox_2026-11-01_12-00-00.jxl");
        assert_eq!(DrawingName::from_file_name(&f), n);
        assert_eq!(DrawingName::from_file_name("drawing_quiet-amber-fox_2026-11-01_12-00-00.jxl"), n);
        assert_eq!(n.title(), "quiet-amber-fox");
    }

    #[test]
    fn other_files_keep_their_own_name() {
        // an old-style dated name must not be taken for a word name
        let old = DrawingName::from_file_name("drawing_2026-11-01_12-00-00.jxl");
        assert_eq!(old, DrawingName::Plain("drawing_2026-11-01_12-00-00".into()));
        assert_eq!(old.file_name("2026-12-10_09-30-00"), "drawing_2026-12-10_09-30-00.jxl");
        let holiday = DrawingName::from_file_name("holiday.jxl");
        assert_eq!(holiday.file_name("2026-12-10_09-30-00"), "holiday_2026-12-10_09-30-00.jxl");
        let again = DrawingName::from_file_name("holiday_2026-12-10_09-30-00.jxl");
        assert_eq!(again.file_name("2026-12-11_10-00-00"), "holiday_2026-12-11_10-00-00.jxl");
        assert_eq!(DrawingName::from_file_name("holiday.jxl"), DrawingName::Plain("holiday".into()));
        assert_eq!(DrawingName::from_file_name("drawing_two-words_x.jxl"), DrawingName::Plain("drawing_two-words_x".into()));
        assert!(matches!(DrawingName::from_file_name(".jxl"), DrawingName::Words(_)));
    }
}
