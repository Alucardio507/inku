//! Writing to disk safely: a temporary file written and read back byte for byte, renamed
//! over the target atomically, and save tickets so an older save never replaces a newer one.

use super::*;

pub(super) static TEMP_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(super) static SAVE_REQUEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

pub(super) static SAVE_TARGETS: OnceLock<Mutex<HashMap<PathBuf, u64>>> = OnceLock::new();

pub(super) fn save_targets() -> &'static Mutex<HashMap<PathBuf, u64>> {
    SAVE_TARGETS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// A save request is registered on the caller's thread, before work is queued. This preserves
/// user request order even when worker scheduling starts jobs in a different order.
pub struct SaveTicket {
    pub(super) path: PathBuf,
    pub(super) generation: u64,
}

impl Drop for SaveTicket {
    fn drop(&mut self) {
        let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
        if active.get(&self.path) == Some(&self.generation) {
            active.remove(&self.path);
        }
    }
}

pub fn begin_save(path: &Path) -> SaveTicket {
    let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
    let generation = SAVE_REQUEST_SEQUENCE.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    active.insert(path.to_path_buf(), generation);
    SaveTicket { path: path.to_path_buf(), generation }
}

pub(super) fn save_is_current(ticket: &SaveTicket) -> bool {
    save_targets().lock().unwrap_or_else(|e| e.into_inner())
        .get(&ticket.path) == Some(&ticket.generation)
}

pub(super) fn abandon_save(ticket: &SaveTicket) {
    let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
    if active.get(&ticket.path) == Some(&ticket.generation) {
        active.remove(&ticket.path);
    }
}

/// Encode, write and verify the temporary file without holding the registry lock. Only the final
/// atomic rename is serialized with new registrations, so a save cannot block the GTK thread
/// while a large file is being copied back for verification.
#[cfg(test)]
pub(super) fn commit_latest_save(ticket: &SaveTicket, bytes: &[u8]) -> Result<(), String> {
    commit_latest_save_with(ticket, bytes, &mut Steps::new(&Progress::default(), 2.0))
}

/// Write, read back and move into place; `steps` gets two units (writing, reading back).
pub(super) fn commit_latest_save_with(ticket: &SaveTicket, bytes: &[u8], steps: &mut Steps) -> Result<(), String> {
    if !save_is_current(ticket) {
        return Err("a newer save for this file superseded this one; the older result was discarded".into());
    }
    let tmp = write_verified_temp(&ticket.path, bytes, steps)?;
    steps.begin(0.0, "Moving the new file into place");
    let mut active = save_targets().lock().unwrap_or_else(|e| e.into_inner());
    if active.get(&ticket.path) != Some(&ticket.generation) {
        let _ = fs::remove_file(&tmp);
        return Err("a newer save for this file superseded this one; the older result was discarded".into());
    }
    let result = replace_with_temp(&ticket.path, &tmp);
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    active.remove(&ticket.path);
    drop(active);
    if result.is_ok() {
        sync_parent_directory(&ticket.path);
    }
    result
}

/// `what` failed, said with the likely cause: a full disk, a read-only or vanished drive (a USB
/// stick unplugged mid-save shows up as a missing folder or an I/O error) read better than errno.
pub(super) fn io_failure(what: &str, error: &std::io::Error) -> String {
    use std::io::ErrorKind as K;
    let cause = match error.kind() {
        K::StorageFull | K::QuotaExceeded => "the disk is full",
        K::ReadOnlyFilesystem => "the drive is read-only",
        K::PermissionDenied => "permission denied for that folder",
        K::NotFound => "the folder is gone (a drive unplugged?)",
        // EIO, ENODEV, ENXIO: the device stopped answering.
        _ if matches!(error.raw_os_error(), Some(5 | 6 | 19)) => "the drive stopped responding (unplugged?)",
        _ => return format!("{what}: {error}"),
    };
    format!("{what}: {cause} ({error})")
}

/// Create a unique temporary file beside the target without ever truncating an existing path.
/// Keeping it in the same directory allows the final rename to remain atomic.
pub(super) fn create_temp_file(target: &Path) -> Result<(PathBuf, fs::File), String> {
    if target.file_name().is_none() {
        return Err("the target path has no file name".into());
    }

    for _ in 0..128 {
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let tmp = target.with_file_name(format!(".ink-tmp-{}-{sequence}", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&tmp) {
            Ok(file) => return Ok((tmp, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(io_failure("cannot create a temporary file in that folder", &error)),
        }
    }
    Err("could not reserve a unique temporary file in that folder".into())
}

/// Pieces the file is written and read back in (also how often the progress moves).
pub(super) const IO_CHUNK: usize = 4 << 20;

pub(super) fn write_verified_temp(target: &Path, bytes: &[u8], steps: &mut Steps) -> Result<PathBuf, String> {
    let (tmp, mut file) = create_temp_file(target)?;
    let size = human_bytes(bytes.len() as u64);
    steps.begin(1.0, format!("Writing {size} to a temporary file"));
    let total = bytes.len().max(1) as f64;
    let write_result = (|| -> Result<(), String> {
        let mut off = 0usize;
        for piece in bytes.chunks(IO_CHUNK) {
            file.write_all(piece).map_err(|e| io_failure("writing the file failed", &e))?;
            off += piece.len();
            steps.partial(1.0, 0.9 * off as f64 / total);
        }
        Ok(())
    })()
    .and_then(|_| {
        steps.begin(1.0, "Flushing to disk");
        file.sync_all().map_err(|e| io_failure("could not flush the file to disk", &e))
    });
    drop(file);
    if let Err(error) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    steps.end(1.0);
    steps.begin(1.0, format!("Reading {size} back to compare byte for byte"));

    // Read it back in 4 MiB pieces and compare as we go (reading it whole would need a second
    // copy of a file that can be hundreds of MB).
    let result = (|| -> Result<(), String> {
        let mismatch = || "the file on disk does not match what was written (disk or filesystem problem)".to_string();
        let mut back = fs::File::open(&tmp).map_err(|e| io_failure("could not read the file back", &e))?;
        let mut chunk = vec![0u8; IO_CHUNK];
        let mut off = 0usize;
        loop {
            let n = back.read(&mut chunk).map_err(|e| io_failure("could not read the file back", &e))?;
            if n == 0 {
                break;
            }
            if off + n > bytes.len() || chunk[..n] != bytes[off..off + n] {
                return Err(mismatch());
            }
            off += n;
            steps.partial(1.0, off as f64 / total);
        }
        if off != bytes.len() {
            return Err(mismatch());
        }
        Ok(())
    })();
    if let Err(error) = result {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    steps.end(1.0);
    Ok(tmp)
}

pub(super) fn replace_with_temp(target: &Path, tmp: &Path) -> Result<(), String> {
    fs::rename(tmp, target).map_err(|e| io_failure("could not move the file into place", &e))
}

/// Best-effort directory sync after the generation-checked rename. Keep this potentially slower
/// filesystem operation outside the save-registry lock so a new UI request is not held up by it.
pub(super) fn sync_parent_directory(target: &Path) {
    if let Some(dir) = target.parent()
        && let Ok(d) = fs::File::open(dir) {
            let _ = d.sync_all();
        }
}

#[cfg(test)]
mod save_generation_tests {
    use super::*;

    #[test]
    fn io_failures_name_the_cause() {
        use std::io::{Error, ErrorKind};
        assert!(io_failure("w", &Error::from(ErrorKind::StorageFull)).contains("disk is full"));
        assert!(io_failure("w", &Error::from_raw_os_error(5)).contains("stopped responding"));
        assert!(io_failure("w", &Error::from(ErrorKind::NotFound)).contains("folder is gone"));
        assert_eq!(io_failure("w", &Error::other("odd")), "w: odd");
    }

    #[test]
    fn a_vanished_folder_fails_cleanly() {
        let target = std::env::temp_dir().join(format!("ink-gone-{}/drawing.jxl", std::process::id()));
        let ticket = begin_save(&target);
        let err = commit_latest_save(&ticket, b"x").expect_err("no folder, no file");
        assert!(err.contains("folder is gone"), "{err}");
        assert!(!target.exists());
    }

    #[test]
    fn older_save_request_cannot_replace_a_newer_generation() {
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let target = std::env::temp_dir().join(format!(
            "ink-save-generation-{}-{sequence}.tmp",
            std::process::id(),
        ));
        let older = begin_save(&target);
        let newer = begin_save(&target);

        let stale = commit_latest_save(&older, b"older");
        assert!(stale.is_err());
        assert!(!target.exists(), "a stale generation must not create the target");

        commit_latest_save(&newer, b"newer").expect("latest generation commits");
        assert_eq!(fs::read(&target).expect("written target"), b"newer");
        let _ = fs::remove_file(&target);
    }

    #[test]
    fn save_request_order_is_decided_before_workers_start() {
        let sequence = TEMP_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let target = std::env::temp_dir().join(format!(
            "ink-save-queued-order-{}-{sequence}.tmp",
            std::process::id(),
        ));
        let older = begin_save(&target);
        let newer = begin_save(&target);

        // Simulate the newer worker starting and finishing before the older queued worker.
        commit_latest_save(&newer, b"newer").expect("newest request commits");
        assert!(commit_latest_save(&older, b"older").is_err());
        assert_eq!(fs::read(&target).expect("written target"), b"newer");
        let _ = fs::remove_file(&target);
    }
}
