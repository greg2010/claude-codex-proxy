use std::{
    fs,
    ops::Deref,
    path::{Path, PathBuf},
    sync::{Mutex, MutexGuard},
};

/// Serializes tests that replace the process-global panic hook.
///
/// The hook is one slot shared by every test thread, so two tests swapping it concurrently make one
/// of them restore the other's temporary hook. Production code never takes this lock.
pub(crate) fn lock_panic_hook() -> MutexGuard<'static, ()> {
    static PANIC_HOOK_LOCK: Mutex<()> = Mutex::new(());
    // A test that panics while holding the lock poisons it without corrupting the unit it guards.
    PANIC_HOOK_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

/// Creates an empty directory no other test shares, for a test that writes files.
pub(crate) fn test_dir() -> TestDir {
    let path =
        std::env::temp_dir().join(format!("claude-codex-proxy-test-{}", uuid::Uuid::new_v4()));
    fs::create_dir_all(&path).unwrap();
    TestDir(path)
}

/// A temporary directory removed when the test that created it ends, including on panic.
pub(crate) struct TestDir(PathBuf);

impl Deref for TestDir {
    type Target = Path;

    fn deref(&self) -> &Path {
        &self.0
    }
}

impl Drop for TestDir {
    /// Reports a cleanup failure without failing the test, which may already be unwinding.
    fn drop(&mut self) {
        if let Err(error) = fs::remove_dir_all(&self.0) {
            eprintln!("could not clean up {}: {error}", self.0.display());
        }
    }
}
