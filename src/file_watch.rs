use std::{
    collections::hash_map::DefaultHasher,
    fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    sync::{
        RwLock, RwLockReadGuard, RwLockWriteGuard,
        atomic::{AtomicU64, Ordering},
    },
    time::SystemTime,
};

use anyhow::{Context, Result};
use tracing::warn;

const MAX_RELOAD_RETRIES: usize = 2;

/// Configuration value derived from one live-reloaded file.
pub(crate) trait WatchedValue: Clone + Sized {
    /// Reads the file on every reload instead of trusting unchanged metadata.
    ///
    /// A coarse-mtime filesystem reports identical metadata for a same-second, same-size rewrite,
    /// which hides an edit until the next one. Values whose file is tiny and whose staleness is
    /// visible to users opt in and pay a read per reload.
    const VERIFY_CONTENT: bool = false;

    /// Parses file contents, rejecting invalid configuration.
    fn parse(contents: &[u8]) -> Result<Self>;

    /// Returns the value in effect while the file does not exist.
    fn missing() -> Self;
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FileMetadata {
    modified: SystemTime,
    length: u64,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FileFingerprint {
    modified: SystemTime,
    length: u64,
    hash: u64,
}

impl FileFingerprint {
    fn metadata(&self) -> FileMetadata {
        FileMetadata {
            modified: self.modified,
            length: self.length,
        }
    }

    fn from_contents(metadata: FileMetadata, contents: &[u8]) -> Self {
        let mut hasher = DefaultHasher::new();
        contents.hash(&mut hasher);
        Self {
            modified: metadata.modified,
            length: metadata.length,
            hash: hasher.finish(),
        }
    }
}

/// Caches a configuration file and preserves the last valid value when an update is invalid.
#[derive(Clone)]
pub(crate) struct WatchedFile<T> {
    path: PathBuf,
    value: T,
    fingerprint: Option<FileFingerprint>,
}

/// Contains an optional replacement value and its source fingerprint.
pub(crate) struct WatchedUpdate<T> {
    value: Option<T>,
    fingerprint: Option<FileFingerprint>,
}

impl<T> WatchedUpdate<T> {
    /// Returns the replacement value, or `None` when the file content did not change.
    #[cfg(test)]
    pub(crate) fn value(&self) -> Option<&T> {
        self.value.as_ref()
    }
}

impl<T: WatchedValue> WatchedFile<T> {
    /// Loads `path` at startup, rejecting malformed or invalid contents.
    pub(crate) fn load_from_path(path: PathBuf) -> Result<Self> {
        let mut file = Self::unfingerprinted(path, T::missing());
        let Some(update) = file.prepare_reload()? else {
            return Ok(file);
        };
        file.install(update);
        Ok(file)
    }

    /// Creates a snapshot holding a known value whose file has not been read.
    ///
    /// The absent fingerprint makes the next reload read the file again.
    pub(crate) fn unfingerprinted(path: PathBuf, value: T) -> Self {
        Self {
            path,
            value,
            fingerprint: None,
        }
    }

    /// Prepares a validated update without changing this snapshot.
    ///
    /// Metadata avoids reading unchanged files unless `T::VERIFY_CONTENT` asks for a read on every
    /// reload. Either way the content hash decides whether the value is reparsed.
    pub(crate) fn prepare_reload(&self) -> Result<Option<WatchedUpdate<T>>> {
        let metadata = file_metadata(&self.path)?;
        let known = self.fingerprint.as_ref().map(FileFingerprint::metadata);
        let metadata_unchanged = metadata.as_ref() == known.as_ref();
        let must_verify = T::VERIFY_CONTENT && metadata.is_some();
        if metadata_unchanged && !must_verify {
            return Ok(None);
        }

        // The equality check above returned for a file that was already absent, so this is a
        // deletion of a file this snapshot had read.
        let Some(metadata) = metadata else {
            return Ok(Some(WatchedUpdate {
                value: Some(T::missing()),
                fingerprint: None,
            }));
        };
        let contents = fs::read(&self.path)
            .with_context(|| format!("could not read {}", self.path.display()))?;
        let fingerprint = FileFingerprint::from_contents(metadata, &contents);
        if self.fingerprint.as_ref() == Some(&fingerprint) {
            return Ok(None);
        }
        let value = (self.fingerprint.as_ref().map(|previous| previous.hash)
            != Some(fingerprint.hash))
        .then(|| T::parse(&contents))
        .transpose()?;
        Ok(Some(WatchedUpdate {
            value,
            fingerprint: Some(fingerprint),
        }))
    }

    /// Installs an update prepared from this snapshot.
    pub(crate) fn install(&mut self, update: WatchedUpdate<T>) {
        if let Some(value) = update.value {
            self.value = value;
        }
        self.fingerprint = update.fingerprint;
    }

    /// Reports whether another snapshot was installed since this one was read.
    pub(crate) fn has_same_fingerprint(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint
    }

    /// Returns the last valid value.
    pub(crate) fn value(&self) -> &T {
        &self.value
    }

    /// Ages the recorded metadata so the next reload rereads the file.
    #[cfg(test)]
    pub(crate) fn stale_fingerprint(&mut self) {
        self.fingerprint = self.fingerprint.take().map(|fingerprint| FileFingerprint {
            modified: std::time::UNIX_EPOCH,
            ..fingerprint
        });
    }
}

fn file_metadata(path: &Path) -> Result<Option<FileMetadata>> {
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("could not stat {}", path.display()));
        }
    };
    Ok(Some(FileMetadata {
        modified: metadata
            .modified()
            .with_context(|| format!("could not read mtime for {}", path.display()))?,
        length: metadata.len(),
    }))
}

/// Outcome of one reload attempt.
pub(crate) struct Reload<T> {
    value: T,
    installed: Option<u64>,
}

impl<T> Reload<T> {
    /// Returns the install sequence when this call installed a value.
    ///
    /// Sequences follow install order, so a caller applying an effect after releasing the lock can
    /// discard an effect that a later install already superseded.
    pub(crate) fn installed(&self) -> Option<u64> {
        self.installed
    }

    /// Returns the value in effect.
    pub(crate) fn value(&self) -> &T {
        &self.value
    }

    /// Consumes the outcome and returns the value in effect.
    pub(crate) fn into_value(self) -> T {
        self.value
    }
}

/// Shares one watched file across request threads.
pub(crate) struct SharedWatchedFile<T> {
    inner: RwLock<WatchedFile<T>>,
    installs: AtomicU64,
}

impl<T: WatchedValue> SharedWatchedFile<T> {
    pub(crate) fn new(file: WatchedFile<T>) -> Self {
        Self {
            inner: RwLock::new(file),
            installs: AtomicU64::new(0),
        }
    }

    /// Returns the value in effect without consulting the file.
    fn value(&self) -> T {
        self.read().value.clone()
    }

    /// Returns a copy of the current snapshot.
    pub(crate) fn snapshot(&self) -> WatchedFile<T> {
        self.read().clone()
    }

    /// Reloads the file when its fingerprint changed and reports the value in effect.
    ///
    /// Work is prepared from a read snapshot and installed only while that snapshot is still
    /// current, so a racing installer causes a retry instead of a stale overwrite. No lock is held
    /// when this returns, so a caller's install effects never run under it. Reload failures are
    /// logged and retain the last valid value.
    pub(crate) fn reload(&self) -> Reload<T> {
        for _ in 0..=MAX_RELOAD_RETRIES {
            let snapshot = self.snapshot();
            match snapshot.prepare_reload() {
                Ok(Some(update)) => {
                    let mut file = self.write();
                    if !file.has_same_fingerprint(&snapshot) {
                        continue;
                    }
                    file.install(update);
                    // Sequences are handed out under the write lock, so they order installs.
                    let installed = self.installs.fetch_add(1, Ordering::Relaxed) + 1;
                    let value = file.value.clone();
                    drop(file);
                    return Reload {
                        value,
                        installed: Some(installed),
                    };
                }
                Ok(None) => {
                    return Reload {
                        value: snapshot.value,
                        installed: None,
                    };
                }
                Err(error) => {
                    warn!(path = %snapshot.path.display(), %error, "could not reload watched file; retaining last valid value");
                    return Reload {
                        value: snapshot.value,
                        installed: None,
                    };
                }
            }
        }
        // Every attempt lost its race, so the value in effect comes from the installer that won.
        Reload {
            value: self.value(),
            installed: None,
        }
    }

    fn read(&self) -> RwLockReadGuard<'_, WatchedFile<T>> {
        self.inner.read().unwrap_or_else(|poisoned| {
            warn!("watched file lock poisoned; recovering last valid value");
            poisoned.into_inner()
        })
    }

    fn write(&self) -> RwLockWriteGuard<'_, WatchedFile<T>> {
        self.inner.write().unwrap_or_else(|poisoned| {
            warn!("watched file lock poisoned; recovering last valid value");
            poisoned.into_inner()
        })
    }
}

#[cfg(test)]
mod tests {
    use std::{cell::RefCell, sync::Arc};

    use super::*;
    use crate::test_support::test_dir;

    thread_local! {
        /// Runs while a reload parses file contents, before it takes the write lock.
        static ON_PARSE: RefCell<Option<Box<dyn Fn()>>> = const { RefCell::new(None) };
    }

    #[derive(Clone, Debug, Eq, PartialEq)]
    struct Watched(String);

    impl WatchedValue for Watched {
        fn parse(contents: &[u8]) -> Result<Self> {
            ON_PARSE.with(|hook| {
                if let Some(hook) = hook.borrow().as_ref() {
                    hook();
                }
            });
            let value = std::str::from_utf8(contents).context("not UTF-8")?.trim();
            if value == "invalid" {
                anyhow::bail!("invalid watched value");
            }
            Ok(Self(value.to_owned()))
        }

        fn missing() -> Self {
            Self("missing".to_owned())
        }
    }

    fn shared_with(path: &Path, contents: &[u8]) -> SharedWatchedFile<Watched> {
        fs::write(path, contents).unwrap();
        SharedWatchedFile::new(WatchedFile::load_from_path(path.to_path_buf()).unwrap())
    }

    #[test]
    fn reload_returns_before_a_caller_applies_install_effects() {
        let root = test_dir();
        let path = root.join("watched");
        let shared = shared_with(&path, b"first");
        fs::write(&path, b"second value").unwrap();

        let reload = shared.reload();

        assert_eq!(reload.installed(), Some(1));
        assert_eq!(reload.value().0, "second value");
        assert!(
            shared.inner.try_write().is_ok(),
            "reload returned while still holding the write lock"
        );
    }

    #[test]
    fn install_sequences_follow_install_order_and_skip_unchanged_files() {
        let root = test_dir();
        let path = root.join("watched");
        let shared = shared_with(&path, b"first");

        assert_eq!(shared.reload().installed(), None);
        fs::write(&path, b"second value").unwrap();
        assert_eq!(shared.reload().installed(), Some(1));
        fs::write(&path, b"third longer value").unwrap();
        assert_eq!(shared.reload().installed(), Some(2));
        assert_eq!(shared.reload().installed(), None);
    }

    #[test]
    fn retry_exhaustion_returns_the_last_installed_value() {
        let root = test_dir();
        let path = root.join("watched");
        let shared = Arc::new(shared_with(&path, b"first"));
        fs::write(&path, b"second value").unwrap();

        let parses = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        ON_PARSE.with(|hook| {
            let shared = Arc::clone(&shared);
            let parses = Arc::clone(&parses);
            *hook.borrow_mut() = Some(Box::new(move || {
                let install = parses.fetch_add(1, std::sync::atomic::Ordering::SeqCst) as u64;
                // A racing installer between the prepared snapshot and the write lock, whose
                // fingerprint differs from every snapshot the reload prepared from.
                shared.write().fingerprint = Some(FileFingerprint {
                    modified: std::time::UNIX_EPOCH + std::time::Duration::from_secs(install),
                    length: install,
                    hash: install,
                });
            }));
        });
        let reload = shared.reload();
        ON_PARSE.with(|hook| *hook.borrow_mut() = None);

        assert_eq!(reload.installed(), None);
        assert_eq!(reload.value().0, "first");
        assert_eq!(
            parses.load(std::sync::atomic::Ordering::SeqCst),
            MAX_RELOAD_RETRIES + 1
        );
    }

    #[test]
    fn poisoned_lock_recovers_the_last_valid_value() {
        let root = test_dir();
        let path = root.join("watched");
        let shared = Arc::new(shared_with(&path, b"first"));

        let _hook = crate::test_support::lock_panic_hook();
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let poisoner = {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || {
                let _guard = shared.write();
                panic!("poisoning the watched file lock");
            })
        };
        assert!(poisoner.join().is_err());
        std::panic::set_hook(previous_hook);

        assert!(shared.inner.is_poisoned());
        assert_eq!(shared.value().0, "first");
        assert_eq!(shared.snapshot().value().0, "first");
        fs::write(&path, b"second value").unwrap();
        assert_eq!(shared.reload().value().0, "second value");
    }

    #[test]
    fn stat_failures_are_reported_and_retain_the_last_valid_value() {
        let root = test_dir();
        let file = root.join("watched");
        fs::write(&file, b"first").unwrap();
        let cases: [(PathBuf, Option<bool>); 3] = [
            (file.clone(), Some(true)),
            (root.join("missing"), Some(false)),
            // A path below a regular file cannot be stat'ed, and is not a missing file.
            (file.join("child"), None),
        ];
        for (path, expected) in cases {
            let metadata = file_metadata(&path);
            match expected {
                Some(exists) => assert_eq!(metadata.unwrap().is_some(), exists, "{path:?}"),
                None => assert!(metadata.is_err(), "{path:?}"),
            }
        }

        let shared = SharedWatchedFile::new(WatchedFile::<Watched>::unfingerprinted(
            file.join("child"),
            Watched("kept".to_owned()),
        ));
        let reload = shared.reload();

        assert_eq!(reload.installed(), None);
        assert_eq!(reload.value().0, "kept");
    }
}
