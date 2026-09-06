//! Atomic replacement of small owner-only files.

use std::{
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::OpenOptionsExt,
    path::Path,
};

use anyhow::{Context, Result};
use tracing::warn;

/// Replaces `path` with `contents`, mode 0600, so a reader sees either the old or the new file.
///
/// The parent directory must exist. Contents are written to a temporary sibling and renamed over
/// the target; a failure removes the temporary file and reports both errors when cleanup fails
/// too.
pub(crate) fn replace(path: &Path, contents: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .with_context(|| format!("{} has no parent", path.display()))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("{} has no file name", path.display()))?;
    let temp = parent.join(format!(".{name}.{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temp)
            .with_context(|| format!("could not create {}", temp.display()))?;
        file.write_all(contents)
            .with_context(|| format!("could not write {name}"))?;
        file.sync_all()
            .with_context(|| format!("could not sync {name}"))?;
        fs::rename(&temp, path).with_context(|| format!("could not replace {name}"))?;
        Ok(())
    })();
    if let Err(error) = result {
        return Err(write_failure_error(error, &temp, fs::remove_file(&temp)));
    }
    sync_directory(parent);
    Ok(())
}

/// Combines a failed write with the outcome of removing its temporary file.
///
/// A temporary file that was never created reports `NotFound`, which is nothing to clean up; any
/// other cleanup failure is folded into the returned error so an orphaned file is never dropped
/// silently.
fn write_failure_error(
    error: anyhow::Error,
    temp: &Path,
    cleanup: std::io::Result<()>,
) -> anyhow::Error {
    match cleanup {
        Ok(()) => error,
        Err(cleanup) if cleanup.kind() == std::io::ErrorKind::NotFound => error,
        Err(cleanup) => {
            anyhow::anyhow!("{error}; could not clean up {}: {cleanup}", temp.display())
        }
    }
}

/// Persists a completed rename, so a power failure cannot lose the contents the write returned.
///
/// A filesystem that refuses to sync a directory still holds the renamed file, so the write has
/// already succeeded and only its durability is reduced.
fn sync_directory(path: &Path) {
    match File::open(path).and_then(|directory| directory.sync_all()) {
        Ok(()) => {}
        Err(error) => {
            warn!(path = %path.display(), %error, "could not sync directory")
        }
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::PermissionsExt;

    use super::*;
    use crate::test_support::test_dir;

    #[test]
    fn replace_creates_and_overwrites_with_private_mode() {
        let directory = test_dir();
        let path = directory.join("file");
        let cases: [(&[u8], &[u8]); 2] = [(b"first\n", b"first\n"), (b"second\n", b"second\n")];
        for (contents, expected) in cases {
            replace(&path, contents).unwrap();
            assert_eq!(fs::read(&path).unwrap(), expected);
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
        }
        assert_eq!(fs::read_dir(&*directory).unwrap().count(), 1);
    }

    #[test]
    fn replace_reports_a_missing_parent() {
        let directory = test_dir();
        let error = replace(&directory.join("missing").join("file"), b"x").unwrap_err();
        assert!(error.to_string().contains("could not create"), "{error}");
    }
}
