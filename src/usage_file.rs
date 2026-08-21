use std::{
    ffi::OsString,
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::PathBuf,
    sync::{Arc, Condvar, Mutex},
};

use claude_code_proxy::providers::codex::{CodexProvider, RateLimitSnapshot, RateLimitWindow};
use serde::Serialize;
use tracing::warn;

/// Coordinates sidecar updates for a dedicated blocking writer thread.
pub(crate) struct UsageFileHandle {
    state: Arc<(Mutex<UsageFileState>, Condvar)>,
}

struct UsageFileState {
    generation: u64,
    enabled: bool,
    latest_snapshot: Option<RateLimitSnapshot>,
    snapshot_provider: Option<Arc<CodexProvider>>,
    version: u64,
    completed_version: u64,
}

impl UsageFileHandle {
    /// Starts the writer and applies the initial sidecar setting before returning.
    pub(crate) fn new(enabled: bool) -> Self {
        Self::with_writer(enabled, UsageFileWriter::new())
    }

    /// Starts a writer using an isolated sidecar path for tests.
    #[cfg(test)]
    pub(crate) fn for_path(enabled: bool, path: PathBuf) -> Self {
        Self::with_writer(enabled, UsageFileWriter::for_path(path))
    }

    fn with_writer(enabled: bool, writer: UsageFileWriter) -> Self {
        let state = Arc::new((
            Mutex::new(UsageFileState {
                generation: 0,
                enabled,
                latest_snapshot: None,
                snapshot_provider: None,
                version: 1,
                completed_version: 0,
            }),
            Condvar::new(),
        ));
        let writer_state = Arc::clone(&state);
        match std::thread::Builder::new()
            .name("usage-file-writer".to_owned())
            .spawn(move || writer_loop(writer_state, writer))
        {
            Ok(_) => {
                let handle = Self { state };
                handle.flush();
                handle
            }
            Err(error) => {
                warn!(%error, "could not start usage file writer");
                Self { state }
            }
        }
    }

    /// Records a routing transition for the writer thread.
    pub(crate) fn set_enabled(&self, enabled: bool) {
        self.update(|state| {
            state.generation = state.generation.wrapping_add(1);
            state.enabled = enabled;
        });
    }

    /// Captures a snapshot outside response body polling and records it for writing.
    pub(crate) fn capture_snapshot(&self, codex: &CodexProvider) {
        let Some(snapshot) = codex.rate_limit_snapshot() else {
            return;
        };
        self.update(|state| state.latest_snapshot = Some(snapshot));
    }

    /// Requests a final snapshot read by the writer without blocking body completion.
    pub(crate) fn refresh_snapshot(&self, codex: Arc<CodexProvider>) {
        self.update(|state| state.snapshot_provider = Some(codex));
    }

    #[cfg(test)]
    /// Records a snapshot directly for writer coordination tests.
    pub(crate) fn record_snapshot(&self, snapshot: RateLimitSnapshot) {
        self.update(|state| state.latest_snapshot = Some(snapshot));
    }

    /// Waits for the writer to apply all updates recorded before this call.
    pub(crate) fn flush(&self) {
        let (lock, wake) = &*self.state;
        let state = match lock.lock() {
            Ok(state) => state,
            Err(error) => {
                warn!(%error, "usage file state lock is poisoned; recovering state");
                error.into_inner()
            }
        };
        let version = state.version;
        let result = wake.wait_while(state, |state| state.completed_version < version);
        if let Err(error) = result {
            warn!(%error, "usage file state lock is poisoned while waiting for writer");
        }
    }

    fn update(&self, update: impl FnOnce(&mut UsageFileState)) {
        let (lock, wake) = &*self.state;
        let mut state = match lock.lock() {
            Ok(state) => state,
            Err(error) => {
                warn!(%error, "usage file state lock is poisoned; recovering state");
                error.into_inner()
            }
        };
        update(&mut state);
        state.version = state.version.wrapping_add(1);
        wake.notify_one();
    }
}

fn writer_loop(state: Arc<(Mutex<UsageFileState>, Condvar)>, mut writer: UsageFileWriter) {
    loop {
        let (enabled, snapshot, provider, generation, version) = {
            let (lock, wake) = &*state;
            let state = match lock.lock() {
                Ok(state) => state,
                Err(error) => {
                    warn!(%error, "usage file state lock is poisoned; recovering state");
                    error.into_inner()
                }
            };
            let mut state = match wake
                .wait_while(state, |state| state.completed_version >= state.version)
            {
                Ok(state) => state,
                Err(error) => {
                    warn!(%error, "usage file state lock is poisoned while waiting for updates");
                    error.into_inner()
                }
            };
            (
                state.enabled,
                state.latest_snapshot.take(),
                state.snapshot_provider.take(),
                state.generation,
                state.version,
            )
        };

        writer.set_enabled(enabled);
        if enabled
            && let Some(snapshot) = provider
                .and_then(|provider| provider.rate_limit_snapshot())
                .or(snapshot)
        {
            writer.write_snapshot(&snapshot);
        }

        let (lock, wake) = &*state;
        let mut state = match lock.lock() {
            Ok(state) => state,
            Err(error) => {
                warn!(%error, "usage file state lock is poisoned; recovering state");
                error.into_inner()
            }
        };
        if !state.enabled && (state.generation != generation || enabled) {
            writer.set_enabled(false);
        }
        state.completed_version = state.completed_version.max(version);
        wake.notify_all();
    }
}

/// Writes Codex subscription usage for local statusline consumers.
pub(crate) struct UsageFileWriter {
    path: Option<PathBuf>,
    enabled: bool,
    last_snapshot: Option<RateLimitSnapshot>,
}

impl UsageFileWriter {
    /// Creates a writer using the configured runtime directory.
    pub(crate) fn new() -> Self {
        Self::for_optional_path(usage_file_path())
    }

    /// Provides an isolated sidecar path for tests.
    #[cfg(test)]
    pub(crate) fn for_path(path: PathBuf) -> Self {
        Self::for_optional_path(Some(path))
    }

    fn for_optional_path(path: Option<PathBuf>) -> Self {
        Self {
            path,
            enabled: true,
            last_snapshot: None,
        }
    }

    /// Applies the current routing setting and removes stale usage on disable.
    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        if self.enabled && !enabled {
            if let Some(path) = &self.path {
                match fs::remove_file(path) {
                    Ok(()) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                    Err(error) => {
                        warn!(path = %path.display(), %error, "could not delete usage file")
                    }
                }
            }
            self.last_snapshot = None;
        }
        self.enabled = enabled;
    }

    /// Writes a newly captured snapshot, avoiding redundant file replacements.
    pub(crate) fn write_snapshot(&mut self, snapshot: &RateLimitSnapshot) {
        if !self.enabled {
            return;
        }

        let contents = match serde_json::to_vec(&UsageFile::from(snapshot)) {
            Ok(contents) => contents,
            Err(error) => {
                warn!(%error, "could not serialize Codex usage snapshot");
                return;
            }
        };
        if self
            .last_snapshot
            .as_ref()
            .is_some_and(|last_snapshot| same_snapshot(last_snapshot, snapshot))
        {
            return;
        }
        let Some(path) = &self.path else {
            return;
        };
        if let Err(error) = self.atomic_write(path, &contents) {
            warn!(path = %path.display(), %error, "could not write usage file");
            return;
        }
        self.last_snapshot = Some(snapshot.clone());
    }

    fn atomic_write(&self, path: &PathBuf, contents: &[u8]) -> std::io::Result<()> {
        if let Some(directory) = path.parent() {
            match fs::metadata(directory) {
                Ok(_) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    fs::create_dir_all(directory)?;
                }
                Err(error) => return Err(error),
            }
            if let Err(error) = fs::set_permissions(directory, fs::Permissions::from_mode(0o700)) {
                warn!(path = %directory.display(), %error, "could not restrict usage file directory permissions");
            }
        }

        let temporary = path.with_file_name(format!(
            ".{}.{}.tmp",
            path.file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("usage"),
            uuid::Uuid::new_v4()
        ));
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&temporary)?;
            file.write_all(contents)?;
            file.sync_all()?;
            fs::rename(&temporary, path)
        })();
        if result.is_err() {
            match fs::remove_file(&temporary) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    warn!(path = %temporary.display(), %error, "could not remove temporary usage file")
                }
            }
        }
        result
    }
}

fn usage_file_path() -> Option<PathBuf> {
    usage_file_path_for(std::env::var_os("XDG_RUNTIME_DIR"))
}

fn usage_file_path_for(runtime_dir: Option<OsString>) -> Option<PathBuf> {
    if let Some(runtime_dir) = runtime_dir {
        let runtime_dir = PathBuf::from(runtime_dir);
        if runtime_dir.is_absolute() && !runtime_dir.as_os_str().to_string_lossy().trim().is_empty()
        {
            return Some(runtime_dir.join("claude-codex-proxy").join("usage.json"));
        }
    }

    let uid = match fs::metadata("/proc/self") {
        Ok(metadata) => metadata.uid(),
        Err(error) => {
            warn!(%error, "could not determine uid for usage file path; skipping usage file");
            return None;
        }
    };
    Some(PathBuf::from(format!("/tmp/claude-codex-proxy-{uid}.json")))
}

fn same_snapshot(left: &RateLimitSnapshot, right: &RateLimitSnapshot) -> bool {
    left.allowed == right.allowed
        && left.limit_reached == right.limit_reached
        && same_window(left.primary.as_ref(), right.primary.as_ref())
        && same_window(left.secondary.as_ref(), right.secondary.as_ref())
        && left.has_credits == right.has_credits
        && left.unlimited == right.unlimited
        && same_f64(left.balance, right.balance)
        && left.captured_at == right.captured_at
}

fn same_window(left: Option<&RateLimitWindow>, right: Option<&RateLimitWindow>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => {
            same_f64(Some(left.used_percent), Some(right.used_percent))
                && left.window_minutes == right.window_minutes
                && left.resets_at == right.resets_at
        }
        (None, None) => true,
        _ => false,
    }
}

fn same_f64(left: Option<f64>, right: Option<f64>) -> bool {
    match (left, right) {
        (Some(left), Some(right)) => left.to_bits() == right.to_bits(),
        (None, None) => true,
        _ => false,
    }
}

#[derive(Serialize)]
struct UsageFile {
    windows: Vec<UsageWindow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    credits: Option<Credits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit_reached: Option<bool>,
    captured_at: u64,
}

impl From<&RateLimitSnapshot> for UsageFile {
    fn from(snapshot: &RateLimitSnapshot) -> Self {
        let windows = [snapshot.primary.as_ref(), snapshot.secondary.as_ref()]
            .into_iter()
            .flatten()
            .map(UsageWindow::from)
            .collect();
        let credits = Credits::from(snapshot)
            .has_fields()
            .then(|| Credits::from(snapshot));
        Self {
            windows,
            credits,
            limit_reached: snapshot.limit_reached,
            captured_at: snapshot.captured_at,
        }
    }
}

#[derive(Serialize)]
struct UsageWindow {
    label: String,
    used_percentage: f64,
    resets_at: Option<u64>,
    window_minutes: Option<u64>,
}

impl From<&RateLimitWindow> for UsageWindow {
    fn from(window: &RateLimitWindow) -> Self {
        Self {
            label: window_label(window.window_minutes),
            used_percentage: window.used_percent,
            resets_at: window.resets_at,
            window_minutes: window.window_minutes,
        }
    }
}

#[derive(Serialize)]
struct Credits {
    #[serde(skip_serializing_if = "Option::is_none")]
    has_credits: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    unlimited: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    balance: Option<f64>,
}

impl From<&RateLimitSnapshot> for Credits {
    fn from(snapshot: &RateLimitSnapshot) -> Self {
        Self {
            has_credits: snapshot.has_credits,
            unlimited: snapshot.unlimited,
            balance: snapshot.balance,
        }
    }
}

impl Credits {
    fn has_fields(&self) -> bool {
        self.has_credits.is_some() || self.unlimited.is_some() || self.balance.is_some()
    }
}

fn window_label(window_minutes: Option<u64>) -> String {
    match window_minutes {
        Some(300) => "5h".to_owned(),
        Some(10_080) => "weekly".to_owned(),
        Some(minutes) => format!("{minutes}m"),
        None => "unknown".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    fn snapshot(window_minutes: Option<u64>) -> RateLimitSnapshot {
        RateLimitSnapshot {
            allowed: Some(true),
            limit_reached: Some(false),
            primary: Some(RateLimitWindow {
                used_percent: 42.0,
                window_minutes,
                resets_at: Some(1_755_763_200),
            }),
            secondary: None,
            has_credits: Some(true),
            unlimited: None,
            balance: Some(12.5),
            captured_at: 1_755_760_000,
        }
    }

    fn test_path() -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir()
            .join(format!("claude-codex-proxy-usage-{unique}"))
            .join("usage.json")
    }

    #[test]
    fn writes_snapshot_json_with_window_labels() {
        let cases = [
            (Some(300), "5h"),
            (Some(10_080), "weekly"),
            (Some(60), "60m"),
            (None, "unknown"),
        ];
        for (minutes, label) in cases {
            let path = test_path();
            let mut writer = UsageFileWriter::for_path(path.clone());
            writer.write_snapshot(&snapshot(minutes));
            let value: serde_json::Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            assert_eq!(value["windows"][0]["label"], label);
            assert_eq!(value["windows"][0]["used_percentage"], 42.0);
            assert_eq!(value["credits"]["has_credits"], true);
            assert!(value["credits"].get("unlimited").is_none());
            assert_eq!(value["captured_at"], 1_755_760_000);
            fs::remove_dir_all(path.parent().unwrap()).unwrap();
        }
    }

    #[test]
    fn unchanged_snapshot_does_not_rewrite_file() {
        let path = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        let snapshot = snapshot(Some(300));
        writer.write_snapshot(&snapshot);
        fs::write(&path, b"unchanged").unwrap();
        writer.write_snapshot(&snapshot);
        assert_eq!(fs::read(&path).unwrap(), b"unchanged");
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn distinct_same_second_snapshots_are_written() {
        let path = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        let first = snapshot(Some(300));
        let mut second = first.clone();
        second.primary.as_mut().unwrap().used_percent = 43.0;

        writer.write_snapshot(&first);
        writer.write_snapshot(&second);

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["windows"][0]["used_percentage"], 43.0);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn rapid_snapshots_coalesce_to_the_latest_value() {
        let path = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        for percentage in 0..100 {
            let mut snapshot = snapshot(Some(300));
            snapshot.primary.as_mut().unwrap().used_percent = f64::from(percentage);
            handle.record_snapshot(snapshot);
        }

        handle.flush();

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["windows"][0]["used_percentage"], 99.0);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn disable_after_write_removes_the_sidecar() {
        let path = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        handle.record_snapshot(snapshot(Some(300)));
        handle.flush();
        assert!(path.exists());

        handle.set_enabled(false);
        handle.flush();

        assert!(!path.exists());
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn existing_directory_is_restricted_after_write() {
        let path = test_path();
        let directory = path.parent().unwrap();
        fs::create_dir_all(directory).unwrap();
        fs::set_permissions(directory, fs::Permissions::from_mode(0o755)).unwrap();

        UsageFileWriter::for_path(path.clone()).write_snapshot(&snapshot(Some(300)));

        assert_eq!(
            fs::metadata(directory).unwrap().permissions().mode() & 0o777,
            0o700
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn invalid_runtime_directory_uses_temporary_file() {
        let cases = [
            Some(OsString::new()),
            Some(OsString::from("  ")),
            Some(OsString::from("relative")),
        ];
        let expected_uid = fs::metadata("/proc/self").unwrap().uid();

        for runtime_dir in cases {
            assert_eq!(
                usage_file_path_for(runtime_dir),
                Some(PathBuf::from(format!(
                    "/tmp/claude-codex-proxy-{expected_uid}.json"
                )))
            );
        }
    }

    #[test]
    fn atomic_write_removes_temporary_file() {
        let path = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        writer.write_snapshot(&snapshot(Some(300)));
        let files: Vec<_> = fs::read_dir(path.parent().unwrap()).unwrap().collect();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].as_ref().unwrap().path(), path);
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn disabling_deletes_usage_file() {
        let path = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        writer.write_snapshot(&snapshot(Some(300)));
        writer.set_enabled(false);
        assert!(!path.exists());
        fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }
}
