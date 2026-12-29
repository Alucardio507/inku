//! Small text files kept whole: the new text is there, or the old one is, whatever happens meanwhile
//! (a drawing is written by `inku_file`, which also reads it back)

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::Path;

/// Put `text` in the file at `path`, in place of what it held, making its folder if need be. A link there is replaced by a file.
pub fn write_whole(path: &Path, text: &str) -> std::io::Result<()> {
    let (Some(folder), Some(name)) = (path.parent(), path.file_name()) else { return Err(ErrorKind::InvalidInput.into()) };
    fs::create_dir_all(folder)?;
    let temp = folder.join(format!(".{}.tmp-{}", name.to_string_lossy(), std::process::id()));
    let written = (|| {
        let mut file = fs::File::create(&temp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?; // (else a crash could leave the new name on an empty file)
        fs::rename(&temp, path)
    })();
    if written.is_err() {
        let _ = fs::remove_file(&temp);
    }
    written
}

#[cfg(all(test, feature = "testing"))]
mod tests {
    use super::*;

    #[test]
    fn a_failed_write_leaves_the_old_file_and_nothing_else() {
        let folder = crate::testing::Folder::new("write-whole");
        write_whole(&folder.join("new/a.conf"), "one").unwrap();
        write_whole(&folder.join("new/a.conf"), "two").unwrap();
        assert_eq!(fs::read_to_string(folder.join("new/a.conf")).unwrap(), "two");
        // (A folder cannot be replaced by a file.)
        fs::create_dir_all(folder.join("new/taken/x")).unwrap();
        assert!(write_whole(&folder.join("new/taken"), "three").is_err());
        assert_eq!(fs::read_dir(folder.join("new")).unwrap().count(), 2, "a temporary file is left");
    }
}
