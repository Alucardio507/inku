//! Pictures from a folder of this computer: which there are, word of it when that changes, and which have been
//! drawn (their names say so: `pose_drawn.jpg`). All that is about files is here; the window knows only `Entry`s.

use gtk4 as gtk;
use gtk::{gio, glib, prelude::*};
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::{Duration, SystemTime};

/// What a drawn picture's name ends in, before the file ending.
const DRAWN: &str = "_drawn";

/// One picture. The same file written anew is another one (its `modified` differs).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Entry {
    pub path: PathBuf,
    modified: Option<SystemTime>,
}

impl Entry {
    /// What to call it on screen.
    pub fn name(&self) -> String {
        self.path.file_name().unwrap_or_default().to_string_lossy().into_owned()
    }

    /// Its name as a title: without the drawn mark.
    pub fn title(&self) -> String {
        let (name, ending) = (self.name(), self.path.extension().map_or(String::new(), |e| format!(".{}", e.to_string_lossy())));
        let marked = self.is_drawn().then(|| name.strip_suffix(&ending)?.strip_suffix(DRAWN)).flatten();
        marked.map(|stem| format!("{stem}{ending}")).unwrap_or(name)
    }

    pub fn is_drawn(&self) -> bool {
        self.path.file_stem().is_some_and(|s| s.len() > DRAWN.len() && s.as_encoded_bytes().ends_with(DRAWN.as_bytes()))
    }

    /// Mark the picture as drawn, or take the mark off: its file gets the name that says so, unless another
    /// file has that name. Touches the disk: for a worker thread. The picture as it is called then.
    pub fn mark(&self, drawn: bool) -> Result<Entry, glib::Error> {
        if drawn == self.is_drawn() {
            return Ok(self.clone());
        }
        let stem = self.path.file_stem().unwrap_or_default();
        let mut name = if drawn {
            let mut name = stem.to_owned();
            name.push(DRAWN);
            name
        } else {
            stem.to_str().and_then(|s| s.strip_suffix(DRAWN)).ok_or_else(|| glib::Error::new(gio::IOErrorEnum::InvalidFilename, "its name cannot be read as text"))?.into()
        };
        if let Some(ending) = self.path.extension() {
            name.push(".");
            name.push(ending);
        }
        let path = self.path.with_file_name(name);
        // (Without `OVERWRITE` a file of that name makes this an error; a copy is no way to rename.)
        let flags = gio::FileCopyFlags::NOFOLLOW_SYMLINKS | gio::FileCopyFlags::NO_FALLBACK_FOR_MOVE;
        gio::File::for_path(&self.path).move_(&gio::File::for_path(&path), flags, gio::Cancellable::NONE, None).map_err(|e| {
            if e.matches(gio::IOErrorEnum::Exists) {
                glib::Error::new(gio::IOErrorEnum::Exists, &format!("there already is a {}", path.file_name().unwrap_or_default().to_string_lossy()))
            } else {
                e
            }
        })?;
        Ok(Entry { path, modified: self.modified })
    }
}

/// The pictures right in `dir` (not in folders inside it, no hidden files), in the order a file manager
/// shows their names: "2" before "10". Reads the disk: for a worker thread.
pub fn list(dir: &Path) -> Result<Vec<Entry>, String> {
    let files = std::fs::read_dir(dir).map_err(|e| e.to_string())?;
    let mut found: Vec<_> = files
        .filter_map(|f| {
            let path = f.ok()?.path();
            let name = path.file_name()?.to_string_lossy().into_owned();
            if name.starts_with('.') || !inku_picture::is_picture(&path) {
                return None;
            }
            let about = std::fs::metadata(&path).ok().filter(|m| m.is_file())?; // (a link counts as what it leads to)
            Some((glib::FilenameCollationKey::from(name), Entry { path, modified: about.modified().ok() }))
        })
        .collect();
    found.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.path.cmp(&b.1.path)));
    Ok(found.into_iter().map(|(_, entry)| entry).collect())
}

/// Calls `changed` a moment after anything in `dir` did (once for many files). Lasts as long as the monitor.
pub fn watch(dir: &Path, changed: impl Fn() + 'static) -> Option<gio::FileMonitor> {
    const QUIET: Duration = Duration::from_millis(300);
    let monitor = gio::File::for_path(dir).monitor_directory(gio::FileMonitorFlags::WATCH_MOVES, gio::Cancellable::NONE);
    let monitor = monitor.map_err(|_| inku_diag::log::warn("a folder cannot be watched: new pictures show only when it is opened again")).ok()?;
    let (changed, waiting) = (Rc::new(changed), Rc::new(RefCell::new(None::<glib::SourceId>)));
    monitor.connect_changed(move |_, _, _, _| {
        if waiting.borrow().is_some() {
            return;
        }
        let (changed, done) = (changed.clone(), waiting.clone());
        *waiting.borrow_mut() = Some(glib::timeout_add_local_once(QUIET, move || {
            done.borrow_mut().take();
            changed();
        }));
    });
    Some(monitor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use inku_core::testing::Folder;

    fn names(dir: &Folder) -> Vec<String> {
        list(&dir.0).unwrap().iter().map(Entry::name).collect()
    }

    fn with(name: &str, files: &[&str]) -> Folder {
        let dir = Folder::new(name);
        files.iter().for_each(|f| std::fs::write(dir.join(f), f).unwrap());
        dir
    }

    #[test]
    fn a_folder_lists_its_pictures_in_the_order_of_their_names() {
        let dir = with("refs-list", &["pose 10.png", "pose 2.JPG", "notes.txt", ".hidden.png", "pose 1.webp"]);
        std::fs::create_dir_all(dir.join("folder.png")).unwrap();
        assert_eq!(names(&dir), ["pose 1.webp", "pose 2.JPG", "pose 10.png"]);
        let before = list(&dir.0).unwrap();
        std::fs::File::options().write(true).open(dir.join("pose 2.JPG")).unwrap().set_modified(SystemTime::UNIX_EPOCH).unwrap();
        let after = list(&dir.0).unwrap();
        assert!(before[0] == after[0] && before[1] != after[1], "a file written anew is another picture");
        assert!(list(&dir.join("missing")).is_err());
    }

    #[test]
    fn a_mark_is_a_name_and_comes_off_again() {
        let files = ["a.b.JPG", "Zoë ☁ 100%.png", "drawn.png", "_drawn.png", "x_drawn_drawn.png"];
        let dir = with("refs-mark", &files);
        for entry in list(&dir.0).unwrap() {
            let was = entry.is_drawn();
            assert_eq!(was, entry.name() == "x_drawn_drawn.png", "{}", entry.name());
            let other = entry.mark(!was).unwrap();
            assert!(!entry.path.exists() && other.path.exists());
            assert!(entry.name() == "x_drawn_drawn.png" || entry.title() == entry.name() && other.title() == entry.name(), "called the same, with its ending: {}", other.title());
            assert_eq!(list(&dir.0).unwrap().iter().filter(|e| **e == other).count(), 1, "the same picture under another name");
            // (`x_drawn` still ends in the mark: only one is taken off.)
            assert!(other.is_drawn() != was || other.name() == "x_drawn.png");
        }
        for name in ["a.b_drawn.JPG", "Zoë ☁ 100%_drawn.png", "drawn_drawn.png", "_drawn_drawn.png", "x_drawn.png"] {
            let entry = list(&dir.0).unwrap().into_iter().find(|e| e.name() == name).expect(name);
            assert!(entry.mark(true).unwrap() == entry, "marked already: nothing to do");
        }
        let back = list(&dir.0).unwrap().into_iter().find(|e| e.name() == "a.b_drawn.JPG").unwrap().mark(false).unwrap();
        assert_eq!((back.name().as_str(), std::fs::read_to_string(&back.path).unwrap().as_str()), ("a.b.JPG", "a.b.JPG"));
    }

    #[test]
    fn a_mark_never_replaces_a_file() {
        let dir = with("refs-clash", &["a.png", "a_drawn.png"]);
        let all = list(&dir.0).unwrap();
        for entry in &all {
            assert!(entry.mark(!entry.is_drawn()).is_err_and(|e| e.matches(gio::IOErrorEnum::Exists)));
        }
        assert_eq!(names(&dir).len(), 2);
        assert!(all.iter().all(|e| std::fs::read_to_string(&e.path).unwrap() == e.name()), "both whole, under their own names");
        std::fs::remove_file(&all[0].path).unwrap();
        assert!(all[0].mark(!all[0].is_drawn()).is_err(), "gone meanwhile");
    }
}
