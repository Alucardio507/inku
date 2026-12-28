//! For tests, here and in the crates above (the `testing` feature): a folder of a test's own

use std::path::{Path, PathBuf};

/// A new folder in the system's temporary one, gone with everything in it afterwards.
pub struct Folder(pub PathBuf);

impl Folder {
    /// `name`: of the test, told apart from any other.
    pub fn new(name: &str) -> Folder {
        let folder = std::env::temp_dir().join(format!("inku-test-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).expect("a folder");
        Folder(folder)
    }

    pub fn join(&self, name: impl AsRef<Path>) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
