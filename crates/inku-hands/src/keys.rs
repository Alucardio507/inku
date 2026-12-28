//! Keys by their names, as Linux key codes on a US keyboard

pub const SHIFT: u32 = 1;
pub const CTRL: u32 = 4;
pub const ALT: u32 = 8;

const ROWS: [(u32, &str, &str); 4] = [(2, "1234567890-=", "!@#$%^&*()_+"), (16, "qwertyuiop[]", "QWERTYUIOP{}"), (30, "asdfghjkl;'`", "ASDFGHJKL:\"~"), (43, "\\zxcvbnm,./", "|ZXCVBNM<>?")];
const NAMED: [(&str, u32); 19] = [
    ("escape", 1), ("backspace", 14), ("tab", 15), ("return", 28), ("enter", 28), ("space", 57), ("home", 102), ("up", 103), ("page_up", 104), ("left", 105),
    ("right", 106), ("end", 107), ("down", 108), ("page_down", 109), ("insert", 110), ("delete", 111), ("f11", 87), ("f12", 88), ("plus", 78),
];

/// The key that types this character, and whether with Shift.
pub fn typing(c: char) -> Option<(u32, bool)> {
    if c == ' ' {
        return Some((57, false));
    }
    ROWS.iter().find_map(|(first, plain, shifted)| {
        let at = |row: &str| row.chars().position(|k| k == c).map(|i| first + i as u32);
        at(plain).map(|key| (key, false)).or_else(|| at(shifted).map(|key| (key, true)))
    })
}

/// `ctrl+shift+z`, `F12`, `Return`: the key (none: only modifiers) and the modifiers' bits.
pub fn combination(text: &str) -> Result<(Option<u32>, u32), String> {
    let (mut key, mut mods) = (None, 0);
    for part in text.split('+').filter(|p| !p.is_empty()) {
        let name = part.to_lowercase();
        match name.as_str() {
            "shift" => mods |= SHIFT,
            "ctrl" => mods |= CTRL,
            "alt" => mods |= ALT,
            _ if key.is_some() => return Err(format!("more than one key in {text}")),
            _ => {
                let one = name.chars().next().filter(|_| name.chars().count() == 1).and_then(typing);
                let function = name.strip_prefix('f').and_then(|n| n.parse::<u32>().ok()).filter(|n| (1..=10).contains(n)).map(|n| 58 + n);
                let named = NAMED.iter().find(|(n, _)| *n == name).map(|(_, code)| *code);
                let found = named.or(function).or(one.map(|(code, _)| code));
                mods |= if one.is_some_and(|(_, shift)| shift) { SHIFT } else { 0 };
                key = Some(found.ok_or_else(|| format!("no key called {part}"))?);
            }
        }
    }
    Ok((key, mods))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_found_by_name_and_by_what_they_type() {
        assert_eq!(combination("ctrl+shift+z"), Ok((Some(44), CTRL | SHIFT)));
        assert_eq!(combination("F1"), Ok((Some(59), 0)));
        assert_eq!(combination("F12"), Ok((Some(88), 0)));
        assert_eq!(combination("f"), Ok((Some(33), 0)));
        assert_eq!(combination("ctrl+alt"), Ok((None, CTRL | ALT)));
        assert_eq!(combination(""), Ok((None, 0)));
        assert!(combination("ctrl+nothing").is_err() && combination("a+b").is_err());
        assert_eq!((typing('m'), typing('M'), typing('/'), typing('é')), (Some((50, false)), Some((50, true)), Some((53, false)), None));
    }
}
