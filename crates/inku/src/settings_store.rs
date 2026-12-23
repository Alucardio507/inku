//! A file of the user's values, one `key = value` a line (the settings, the background's tuning). Only what differs
//! from the code's defaults is in it.
//!
//! * A write is atomic (a temporary file, synced, renamed), and follows a link: a config kept elsewhere stays there.
//! * It changes only what was changed here, on top of the file as it is then: several inkus open at once do not undo
//!   each other's, and what an older or newer inku knows is kept.
//! * A file that is no text is set aside as `.damaged` and never written over; the defaults are used.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

pub(crate) type Values = BTreeMap<String, String>;

pub(crate) struct Store {
    path: Option<PathBuf>,
    /// The first line of the file, after `# `.
    title: &'static str,
    values: Values,
    /// The values changed here since the last write: the only ones a write touches.
    changed: BTreeSet<String>,
}

impl Store {
    /// `path`: None = in memory only.
    pub(crate) fn load(path: Option<PathBuf>, title: &'static str) -> Store {
        let values = path.as_deref().and_then(read).as_deref().map(parse).unwrap_or_default();
        Store { path, title, values, changed: BTreeSet::new() }
    }

    pub(crate) fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub(crate) fn get(&self, key: &str) -> Option<&str> {
        self.values.get(key).map(String::as_str)
    }

    #[cfg(test)]
    pub(crate) fn values(&self) -> &Values {
        &self.values
    }

    /// Add or change a value, or remove it when `None`. Returns true only for a real change.
    pub(crate) fn set(&mut self, key: &str, value: Option<String>) -> bool {
        // (One line a value: nothing else could be read back.)
        let value = value.filter(|v| !v.trim().is_empty() && !v.contains(['\n', '\r']));
        if self.values.get(key) == value.as_ref() {
            return false;
        }
        match value {
            Some(value) => self.values.insert(key.to_string(), value),
            None => self.values.remove(key),
        };
        self.changed.insert(key.to_string());
        true
    }

    /// Take over what the file says now, if someone else wrote it. Returns whether anything is different. (Not while something
    /// changed here has yet to be written.)
    pub(crate) fn reread(&mut self) -> bool {
        let Some(path) = self.path.as_deref().filter(|_| self.changed.is_empty()) else { return false };
        let new = read(path).as_deref().map(parse).unwrap_or_default();
        let other = new != self.values;
        self.values = new;
        other
    }

    /// What to store: the values in the file now, with the ones changed here put in.
    fn merged(&self, on_disk: &str) -> Values {
        let mut merged = parse(on_disk);
        for key in &self.changed {
            match self.values.get(key) {
                Some(value) => merged.insert(key.clone(), value.clone()),
                None => merged.remove(key),
            };
        }
        merged
    }

    fn text(&self, values: &Values) -> String {
        let lines: String = values.iter().map(|(key, value)| format!("{key} = {value}\n")).collect();
        format!("# {}\nformat_version = 1\n{lines}", self.title)
    }

    /// Write what was changed. With nothing left that differs from the defaults the file goes.
    pub(crate) fn save(&mut self) {
        let Some(path) = self.path.as_deref().filter(|_| !self.changed.is_empty()) else { return };
        match self.write(path) {
            Ok(()) => self.changed.clear(),
            Err(error) => inku_diag::log::warn(format!("could not save {}: {error}", self.title)),
        }
    }

    fn write(&self, path: &Path) -> std::io::Result<()> {
        // (A rename would put a file in the place of a link.)
        let path = &fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let on_disk = match fs::read_to_string(path) {
            Ok(text) => Some(text),
            Err(error) if error.kind() == ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let merged = self.merged(on_disk.as_deref().unwrap_or_default());
        if merged.is_empty() {
            return match fs::remove_file(path) {
                Err(error) if error.kind() != ErrorKind::NotFound => Err(error),
                _ => Ok(()),
            };
        }
        let contents = self.text(&merged);
        if on_disk.as_deref() == Some(contents.as_str()) {
            return Ok(());
        }
        let parent = path.parent().ok_or(ErrorKind::InvalidInput)?;
        fs::create_dir_all(parent)?;
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        let temp = parent.join(format!(".{name}.tmp-{}", std::process::id()));
        let written = (|| {
            let mut file = OpenOptions::new().create(true).truncate(true).write(true).open(&temp)?;
            file.write_all(contents.as_bytes())?;
            file.sync_all()?;
            fs::rename(&temp, path)
        })();
        if written.is_err() {
            let _ = fs::remove_file(&temp);
        }
        written
    }
}

fn read(path: &Path) -> Option<String> {
    match fs::read_to_string(path) {
        Ok(text) => Some(text),
        Err(error) if error.kind() == ErrorKind::InvalidData => {
            let mut aside = path.as_os_str().to_owned();
            aside.push(".damaged");
            inku_diag::log::warn(format!("{} is no text; set aside as {}", path.display(), Path::new(&aside).display()));
            let _ = fs::rename(path, aside);
            None
        }
        Err(_) => None,
    }
}

/// The values in a text (`# ...` lines and what cannot be read are left out).
pub(crate) fn parse(contents: &str) -> Values {
    let lines = contents.lines().map(str::trim).filter(|line| !line.starts_with('#'));
    let pairs = lines.filter_map(|line| line.split_once('=')).map(|(key, value)| (key.trim(), value.trim()));
    pairs.filter(|(key, value)| !key.is_empty() && !value.is_empty() && *key != "format_version").map(|(key, value)| (key.to_string(), value.to_string())).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own for a test, gone afterwards.
    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let folder = std::env::temp_dir().join(format!("inku-store-{name}-{}", std::process::id()));
            fs::create_dir_all(&folder).expect("a folder");
            Folder(folder)
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn unknown_keys_are_kept_and_comments_ignored() {
        let parsed = parse("# comment\nformat_version = 1\nfuture.setting = 12\ninvalid\n");
        assert_eq!(parsed.into_iter().collect::<Vec<_>>(), [("future.setting".to_string(), "12".to_string())]);
    }

    #[test]
    fn a_write_keeps_what_another_inku_stored() {
        let folder = Folder::new("two");
        let path = folder.0.join("values");
        fs::write(&path, "a = 1\nb = 1\nc = 1\n").unwrap();
        let mut store = Store::load(Some(path.clone()), "test");
        assert!(store.set("a", Some("2".into())) && store.set("c", None) && !store.set("b", Some("1".into())));
        // Meanwhile another one changed b and added d.
        fs::write(&path, "a = 1\nb = 5\nc = 1\nd = 7\n").unwrap();
        assert!(!store.reread(), "not over what is not yet written");
        store.save();
        assert_eq!(parse(&fs::read_to_string(&path).unwrap()), parse("a = 2\nb = 5\nd = 7\n"));
        assert!(store.reread() && !store.reread() && store.get("d") == Some("7"));
    }

    #[test]
    fn back_at_the_defaults_there_is_no_file() {
        let folder = Folder::new("none");
        let path = folder.0.join("deeper/values");
        let mut store = Store::load(Some(path.clone()), "test");
        store.set("a", Some("2".into()));
        store.save();
        assert!(path.exists());
        store.set("a", None);
        store.save();
        assert!(!path.exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_link_stays_one_and_a_damaged_file_is_set_aside() {
        let folder = Folder::new("link");
        let (real, link) = (folder.0.join("real"), folder.0.join("link"));
        fs::write(&real, "a = 1\n").unwrap();
        std::os::unix::fs::symlink(&real, &link).unwrap();
        let mut store = Store::load(Some(link.clone()), "test");
        store.set("b", Some("2".into()));
        store.save();
        assert!(fs::symlink_metadata(&link).unwrap().is_symlink());
        assert_eq!(parse(&fs::read_to_string(&real).unwrap()).len(), 2);
        let broken = folder.0.join("broken");
        fs::write(&broken, [0xff, 0xfe, 0x00]).unwrap();
        let mut store = Store::load(Some(broken.clone()), "test");
        store.set("a", Some("1".into()));
        store.save();
        assert_eq!(fs::read(folder.0.join("broken.damaged")).unwrap(), [0xff, 0xfe, 0x00]);
        assert_eq!(store.get("a"), Some("1"));
        assert!(broken.exists());
    }
}
