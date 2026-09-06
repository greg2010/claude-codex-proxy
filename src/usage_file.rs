use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::{self, OpenOptions},
    io::Write,
    os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt},
    path::PathBuf,
    sync::{Arc, Condvar, Mutex},
};

use claude_code_proxy::providers::codex::{CodexProvider, RateLimitSnapshot, RateLimitWindow};
use serde::{Deserialize, Serialize};

use crate::accounts::AccountAlias;
use tracing::warn;

type SharedState = Arc<(Mutex<UsageFileState>, Condvar)>;

/// Bounds waits on the writer thread so a caller cannot block forever when it is gone.
const FLUSH_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Coordinates sidecar updates for a dedicated blocking writer thread.
pub(crate) struct UsageFileHandle {
    state: SharedState,
}

struct UsageFileState {
    generation: u64,
    enabled: bool,
    applied_sequence: u64,
    pending_transitions: BTreeMap<u64, bool>,
    latest_snapshots: BTreeMap<String, (u64, RateLimitSnapshot)>,
    snapshot_providers: BTreeMap<String, (u64, Arc<CodexProvider>)>,
    version: u64,
    completed_version: u64,
    #[cfg(test)]
    refreshed_aliases: Vec<String>,
}

impl UsageFileState {
    /// Stamps a pending snapshot with the generation in effect when it was recorded.
    ///
    /// The writer drops updates whose stamp predates a purge it replayed, so a snapshot taken
    /// before a disable is not written back once the following re-enable is applied.
    fn record_snapshot(&mut self, alias: &str, snapshot: RateLimitSnapshot) {
        let generation = self.generation;
        self.latest_snapshots
            .insert(alias.to_owned(), (generation, snapshot));
    }

    /// Stamps a pending completion refresh the same way `record_snapshot` stamps a snapshot.
    fn record_provider(&mut self, alias: &str, codex: Arc<CodexProvider>) {
        let generation = self.generation;
        self.snapshot_providers
            .insert(alias.to_owned(), (generation, codex));
    }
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
        Self::spawn(enabled, move |state| {
            writer_loop(
                state,
                writer,
                #[cfg(test)]
                |_| {},
            )
        })
    }

    /// Starts a writer that runs `after_write` on the writer thread between writing a batch and
    /// reconciling routing changes, so tests can interleave a routing change with a write.
    #[cfg(test)]
    fn with_writer_hook(
        enabled: bool,
        writer: UsageFileWriter,
        after_write: impl FnMut(&SharedState) + Send + 'static,
    ) -> Self {
        Self::spawn(enabled, move |state| {
            writer_loop(state, writer, after_write)
        })
    }

    /// Starts `run` on the writer thread and waits for it to apply the initial setting.
    fn spawn(enabled: bool, run: impl FnOnce(SharedState) + Send + 'static) -> Self {
        let state = Arc::new((
            Mutex::new(UsageFileState {
                generation: 0,
                enabled,
                applied_sequence: 0,
                pending_transitions: BTreeMap::new(),
                latest_snapshots: BTreeMap::new(),
                snapshot_providers: BTreeMap::new(),
                version: 1,
                completed_version: 0,
                #[cfg(test)]
                refreshed_aliases: Vec::new(),
            }),
            Condvar::new(),
        ));
        let writer_state = Arc::clone(&state);
        match std::thread::Builder::new()
            .name("usage-file-writer".to_owned())
            .spawn(move || run(writer_state))
        {
            Ok(_) => {
                let handle = Self { state };
                if !handle.wait_for_writer(FLUSH_TIMEOUT) {
                    warn!("usage file writer did not apply the initial setting");
                }
                handle
            }
            Err(error) => {
                warn!(%error, "could not start usage file writer");
                Self { state }
            }
        }
    }

    /// Records a routing transition for the writer thread.
    ///
    /// Installs may arrive here out of order after releasing the routing lock. A transition waits
    /// for every earlier sequence, and only a real enabled-state change advances the generation.
    pub(crate) fn set_enabled(&self, sequence: u64, enabled: bool) {
        let (_, wake) = &*self.state;
        let mut state = lock_state(&self.state);
        if sequence <= state.applied_sequence || state.pending_transitions.contains_key(&sequence) {
            return;
        }
        state.pending_transitions.insert(sequence, enabled);

        let mut applied = false;
        while let Some(next_sequence) = state.applied_sequence.checked_add(1)
            && let Some(next_enabled) = state.pending_transitions.remove(&next_sequence)
        {
            state.applied_sequence = next_sequence;
            if state.enabled != next_enabled {
                state.generation = state.generation.wrapping_add(1);
                state.enabled = next_enabled;
            }
            applied = true;
        }
        if applied {
            state.version = state.version.wrapping_add(1);
            wake.notify_one();
        }
    }

    /// Captures a snapshot outside response body polling and records it for writing.
    pub(crate) fn capture_snapshot(&self, alias: &AccountAlias, codex: &CodexProvider) {
        let Some(snapshot) = codex.rate_limit_snapshot() else {
            return;
        };
        self.update(|state| state.record_snapshot(alias.as_str(), snapshot));
    }

    /// Requests a final snapshot read by the writer without blocking body completion.
    pub(crate) fn refresh_snapshot(&self, alias: &AccountAlias, codex: Arc<CodexProvider>) {
        self.update(|state| {
            state.record_provider(alias.as_str(), codex);
            #[cfg(test)]
            state.refreshed_aliases.push(alias.as_str().to_owned());
        });
    }

    /// Returns the aliases completion refreshes were recorded under, in call order.
    ///
    /// The writer drains the pending providers themselves, and a provider that never observed
    /// upstream telemetry writes no sidecar entry, so this is the only durable record of which
    /// account a completed response was attributed to.
    #[cfg(test)]
    pub(crate) fn refreshed_aliases(&self) -> Vec<String> {
        lock_state(&self.state).refreshed_aliases.clone()
    }

    /// Records a snapshot directly for writer coordination tests.
    #[cfg(test)]
    pub(crate) fn record_snapshot(&self, alias: &AccountAlias, snapshot: RateLimitSnapshot) {
        self.update(|state| state.record_snapshot(alias.as_str(), snapshot));
    }

    /// Waits for the writer to apply all updates recorded before this call.
    ///
    /// Expiry means the writer thread is gone and the updates will never be applied, so the
    /// wait fails the test rather than reporting a flush that did not happen.
    #[cfg(test)]
    pub(crate) fn flush(&self) {
        assert!(
            self.wait_for_writer(FLUSH_TIMEOUT),
            "usage file writer applied no updates within {FLUSH_TIMEOUT:?}"
        );
    }

    /// Waits up to `timeout` for the writer to apply all updates recorded before this call,
    /// reporting whether it did.
    fn wait_for_writer(&self, timeout: std::time::Duration) -> bool {
        let (_, wake) = &*self.state;
        let state = lock_state(&self.state);
        let version = state.version;
        let (_state, outcome) = recover_poison(
            wake.wait_timeout_while(state, timeout, |state| state.completed_version < version),
        );
        !outcome.timed_out()
    }

    fn update(&self, update: impl FnOnce(&mut UsageFileState)) {
        self.update_if(|state| {
            update(state);
            true
        });
    }

    /// Applies an update that may decline to record anything, reporting whether it did.
    ///
    /// A declined update leaves the version untouched under the same lock the decision was made
    /// under, so it neither wakes the writer nor makes a concurrent `flush` wait for a pass that
    /// has nothing to apply.
    fn update_if(&self, update: impl FnOnce(&mut UsageFileState) -> bool) {
        let (_, wake) = &*self.state;
        let mut state = lock_state(&self.state);
        if !update(&mut state) {
            return;
        }
        state.version = state.version.wrapping_add(1);
        wake.notify_one();
    }
}

fn writer_loop(
    state: SharedState,
    mut writer: UsageFileWriter,
    #[cfg(test)] mut after_write: impl FnMut(&SharedState),
) {
    // The generation the writer last reconciled against, carried across passes: a disable
    // absorbed before the writer woke is only visible as an advance over this value, because the
    // pass that wakes reads the setting the following re-enable left behind.
    let mut applied_generation = 0;
    loop {
        let (enabled, mut snapshots, providers, generation, version) = {
            let (_, wake) = &*state;
            let guard = lock_state(&state);
            let mut state = recover_poison(
                wake.wait_while(guard, |state| state.completed_version >= state.version),
            );
            (
                state.enabled,
                std::mem::take(&mut state.latest_snapshots),
                std::mem::take(&mut state.snapshot_providers),
                state.generation,
                state.version,
            )
        };

        // Every observed generation advance replays as a full disable cycle, so usage recorded
        // before a disable is purged even when a re-enable followed it.
        if generation != applied_generation {
            writer.set_enabled(false);
            applied_generation = generation;
        }
        writer.set_enabled(enabled);
        if enabled {
            // Pending updates stamped with a purged generation were recorded before a disable this
            // pass replayed, so writing them back would resurrect usage the disable removed. An
            // update recorded after the re-enable carries the generation in effect and is kept.
            snapshots.retain(|_, (stamp, _)| *stamp == applied_generation);
            writer.import_existing();
            for (alias, (stamp, provider)) in providers {
                if stamp != applied_generation {
                    continue;
                }
                if let Some(snapshot) = provider.rate_limit_snapshot() {
                    snapshots.insert(alias, (stamp, snapshot));
                }
            }
            for (alias, (_, snapshot)) in snapshots {
                writer.write_snapshot(&alias, &snapshot);
            }
        }

        #[cfg(test)]
        after_write(&state);

        let raced = {
            let current = lock_state(&state);
            (current.generation != applied_generation)
                .then_some((current.generation, current.enabled))
        };
        // A routing change that raced this write is replayed the same way, so a disable purges
        // state the write recreated. The lock is released first because the disable deletes the
        // sidecar.
        if let Some((generation, enabled)) = raced {
            writer.set_enabled(false);
            writer.set_enabled(enabled);
            applied_generation = generation;
        }

        let (_, wake) = &*state;
        let mut current = lock_state(&state);
        current.completed_version = current.completed_version.max(version);
        wake.notify_all();
    }
}

fn lock_state(state: &SharedState) -> std::sync::MutexGuard<'_, UsageFileState> {
    let (lock, _) = &**state;
    recover_poison(lock.lock())
}

/// Keeps sidecar updates running after a panic poisoned the state lock: the state it guards is
/// reconciled on every writer pass, so a partially applied update is corrected rather than fatal.
fn recover_poison<T>(result: Result<T, std::sync::PoisonError<T>>) -> T {
    result.unwrap_or_else(|error| {
        warn!(%error, "usage file state lock is poisoned; recovering state");
        error.into_inner()
    })
}

/// Writes Codex subscription usage for local statusline consumers.
pub(crate) struct UsageFileWriter {
    path: Option<PathBuf>,
    owns_directory: bool,
    enabled: bool,
    entries: BTreeMap<String, UsageEntry>,
    last_snapshots: BTreeMap<String, RateLimitSnapshot>,
    imported: bool,
}

impl UsageFileWriter {
    /// Creates a writer using the configured runtime directory.
    pub(crate) fn new() -> Self {
        Self::for_sidecar(usage_file_path())
    }

    /// Provides an isolated sidecar path for tests.
    #[cfg(test)]
    pub(crate) fn for_path(path: PathBuf) -> Self {
        Self::for_sidecar(Some(SidecarPath {
            path,
            owns_directory: true,
        }))
    }

    /// Constructs the writer without touching the filesystem, so the caller does not block.
    fn for_sidecar(sidecar: Option<SidecarPath>) -> Self {
        let (path, owns_directory) = match sidecar {
            Some(sidecar) => (Some(sidecar.path), sidecar.owns_directory),
            None => (None, false),
        };
        Self {
            path,
            owns_directory,
            enabled: true,
            entries: BTreeMap::new(),
            last_snapshots: BTreeMap::new(),
            imported: false,
        }
    }

    /// Adopts the sidecar left by a previous process, rewriting the legacy flat schema.
    ///
    /// Runs once, on the writer thread, which calls it only while the sidecar is enabled. A
    /// disable marks the import done, so a re-enable starts from empty state rather than adopting
    /// the sidecar the disable removed.
    fn import_existing(&mut self) {
        if self.imported {
            return;
        }
        self.imported = true;
        let Some(path) = self.path.clone() else {
            return;
        };
        let mut rewrite_legacy = false;
        match fs::read(&path) {
            Ok(bytes) => {
                if let Ok(map) = serde_json::from_slice::<BTreeMap<String, UsageEntry>>(&bytes) {
                    for (alias, entry) in map {
                        if AccountAlias::new(&alias).is_ok() {
                            self.entries.insert(alias, entry);
                        } else {
                            warn!(alias, "discarding invalid usage alias");
                        }
                    }
                } else if let Ok(entry) = serde_json::from_slice::<UsageEntry>(&bytes) {
                    self.entries
                        .insert(AccountAlias::default_account().as_str().to_owned(), entry);
                    rewrite_legacy = true;
                } else {
                    warn!(path = %path.display(), "could not parse usage file");
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                warn!(path = %path.display(), %error, "could not read usage file");
            }
        }
        if !rewrite_legacy {
            return;
        }
        match serde_json::to_vec(&self.entries) {
            Ok(contents) => {
                if let Err(error) = self.atomic_write(&path, &contents) {
                    warn!(path = %path.display(), %error, "could not rewrite legacy usage file");
                }
            }
            Err(error) => warn!(%error, "could not serialize legacy usage file"),
        }
    }

    /// Applies the current routing setting and removes stale usage on disable.
    ///
    /// A disable also cancels a pending import so re-enabling starts from empty state.
    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        if !enabled {
            self.imported = true;
        }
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
            self.entries.clear();
            self.last_snapshots.clear();
        }
        self.enabled = enabled;
    }

    /// Writes a newly captured snapshot, avoiding redundant file replacements.
    pub(crate) fn write_snapshot(&mut self, alias: &str, snapshot: &RateLimitSnapshot) {
        if !self.enabled {
            return;
        }
        if self
            .last_snapshots
            .get(alias)
            .is_some_and(|last_snapshot| same_snapshot(last_snapshot, snapshot))
        {
            return;
        }

        let Some(path) = self.path.clone() else {
            return;
        };
        self.entries
            .insert(alias.to_owned(), UsageEntry::from(snapshot));
        let contents = match serde_json::to_vec(&self.entries) {
            Ok(contents) => contents,
            Err(error) => {
                warn!(%error, "could not serialize usage file");
                return;
            }
        };
        if let Err(error) = self.atomic_write(&path, &contents) {
            warn!(path = %path.display(), alias, %error, "could not write usage file");
            return;
        }
        self.last_snapshots
            .insert(alias.to_owned(), snapshot.clone());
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
            // A shared directory such as /tmp belongs to the system, not to this writer, so its
            // mode is left alone; the sidecar itself is still created 0o600.
            if self.owns_directory
                && let Err(error) =
                    fs::set_permissions(directory, fs::Permissions::from_mode(0o700))
            {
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

/// Where the sidecar lives, and whether the writer owns the directory holding it.
///
/// Only a directory the writer creates for itself may have its permissions tightened.
#[derive(Debug, Eq, PartialEq)]
struct SidecarPath {
    path: PathBuf,
    owns_directory: bool,
}

fn usage_file_path() -> Option<SidecarPath> {
    usage_file_path_for(std::env::var_os("XDG_RUNTIME_DIR"))
}

fn usage_file_path_for(runtime_dir: Option<OsString>) -> Option<SidecarPath> {
    if let Some(runtime_dir) = runtime_dir {
        let runtime_dir = PathBuf::from(runtime_dir);
        if runtime_dir.is_absolute() && !runtime_dir.as_os_str().to_string_lossy().trim().is_empty()
        {
            return Some(SidecarPath {
                path: runtime_dir.join("claude-codex-proxy").join("usage.json"),
                owns_directory: true,
            });
        }
    }

    let uid = match fs::metadata("/proc/self") {
        Ok(metadata) => metadata.uid(),
        Err(error) => {
            warn!(%error, "could not determine uid for usage file path; skipping usage file");
            return None;
        }
    };
    Some(SidecarPath {
        path: PathBuf::from(format!("/tmp/claude-codex-proxy-{uid}.json")),
        owns_directory: false,
    })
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

#[derive(Clone, Deserialize, Serialize)]
struct UsageEntry {
    windows: Vec<UsageWindow>,
    #[serde(skip_serializing_if = "Option::is_none")]
    credits: Option<Credits>,
    #[serde(skip_serializing_if = "Option::is_none")]
    limit_reached: Option<bool>,
    captured_at: u64,
}

impl From<&RateLimitSnapshot> for UsageEntry {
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

#[derive(Clone, Deserialize, Serialize)]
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

#[derive(Clone, Deserialize, Serialize)]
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
        sync::atomic::{AtomicBool, Ordering},
    };

    use super::*;
    use crate::test_support::{TestDir, test_dir};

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

    fn alias(name: &str) -> AccountAlias {
        AccountAlias::new(name).unwrap()
    }

    /// Returns an isolated sidecar path, and the guard that removes its directory.
    fn test_path() -> (TestDir, PathBuf) {
        let directory = test_dir();
        let path = directory.join("usage.json");
        (directory, path)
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
            let (_directory, path) = test_path();
            let mut writer = UsageFileWriter::for_path(path.clone());
            writer.write_snapshot("default", &snapshot(minutes));
            let value: serde_json::Value =
                serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            assert_eq!(value["default"]["windows"][0]["label"], label);
            assert_eq!(value["default"]["windows"][0]["used_percentage"], 42.0);
            assert_eq!(value["default"]["credits"]["has_credits"], true);
            assert!(value["default"]["credits"].get("unlimited").is_none());
            assert_eq!(value["default"]["captured_at"], 1_755_760_000);
        }
    }

    #[test]
    fn unchanged_snapshot_does_not_rewrite_file() {
        let (_directory, path) = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        let snapshot = snapshot(Some(300));
        writer.write_snapshot("default", &snapshot);
        fs::write(&path, b"unchanged").unwrap();
        writer.write_snapshot("default", &snapshot);
        assert_eq!(fs::read(&path).unwrap(), b"unchanged");
    }

    #[test]
    fn distinct_same_second_snapshots_are_written() {
        let (_directory, path) = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        let first = snapshot(Some(300));
        let mut second = first.clone();
        second.primary.as_mut().unwrap().used_percent = 43.0;

        writer.write_snapshot("default", &first);
        writer.write_snapshot("default", &second);

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["default"]["windows"][0]["used_percentage"], 43.0);
    }

    #[test]
    fn flat_legacy_input_is_imported_as_default_and_rewritten_as_a_map() {
        let (_directory, path) = test_path();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            br#"{"windows":[{"label":"5h","used_percentage":7.0,"resets_at":1,"window_minutes":300}],"limit_reached":true,"captured_at":9}"#,
        )
        .unwrap();

        let mut writer = UsageFileWriter::for_path(path.clone());
        writer.import_existing();

        assert_eq!(writer.entries.keys().collect::<Vec<_>>(), ["default"]);
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["default"]["windows"][0]["used_percentage"], 7.0);
        assert_eq!(value["default"]["limit_reached"], true);
        assert_eq!(value["default"]["captured_at"], 9);
    }

    #[test]
    fn two_alias_map_is_written_as_exact_canonical_bytes() {
        let (_directory, path) = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        let mut work = snapshot(Some(10_080));
        work.primary.as_mut().unwrap().used_percent = 7.5;
        work.has_credits = None;
        work.unlimited = None;
        work.balance = None;
        work.limit_reached = None;
        work.captured_at = 1_755_760_100;

        writer.write_snapshot("work", &work);
        writer.write_snapshot("default", &snapshot(Some(300)));

        assert_eq!(
            String::from_utf8(fs::read(&path).unwrap()).unwrap(),
            r#"{"default":{"windows":[{"label":"5h","used_percentage":42.0,"resets_at":1755763200,"window_minutes":300}],"credits":{"has_credits":true,"balance":12.5},"limit_reached":false,"captured_at":1755760000},"work":{"windows":[{"label":"weekly","used_percentage":7.5,"resets_at":1755763200,"window_minutes":10080}],"captured_at":1755760100}}"#
        );
    }

    #[test]
    fn startup_merges_existing_entries_and_discards_invalid_aliases() {
        let (_directory, path) = test_path();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            br#"{"work":{"windows":[],"captured_at":1},"WORK":{"windows":[],"captured_at":2},"team":{"windows":[],"captured_at":3}}"#,
        )
        .unwrap();
        let mut writer = UsageFileWriter::for_path(path.clone());
        writer.import_existing();

        writer.write_snapshot("default", &snapshot(Some(300)));

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            value
                .as_object()
                .unwrap()
                .keys()
                .map(String::as_str)
                .collect::<std::collections::BTreeSet<_>>(),
            std::collections::BTreeSet::from(["default", "team", "work"])
        );
        assert_eq!(value["work"]["captured_at"], 1);
        assert_eq!(value["team"]["captured_at"], 3);
    }

    #[test]
    fn malformed_input_is_treated_as_empty_state() {
        let (_directory, path) = test_path();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"not json").unwrap();

        let mut writer = UsageFileWriter::for_path(path.clone());
        writer.import_existing();

        assert!(writer.entries.is_empty());
        assert_eq!(fs::read(&path).unwrap(), b"not json");
        writer.write_snapshot("default", &snapshot(Some(300)));
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            value.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["default"]
        );
    }

    #[test]
    fn aliases_coalesce_independently() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        let mut default_snapshot = snapshot(Some(300));
        default_snapshot.primary.as_mut().unwrap().used_percent = 5.0;
        handle.record_snapshot(&alias("default"), default_snapshot);
        for percentage in 0..50 {
            let mut work = snapshot(Some(300));
            work.primary.as_mut().unwrap().used_percent = f64::from(percentage);
            handle.record_snapshot(&alias("work"), work);
        }

        handle.flush();

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["default"]["windows"][0]["used_percentage"], 5.0);
        assert_eq!(value["work"]["windows"][0]["used_percentage"], 49.0);
    }

    #[test]
    fn rapid_snapshots_coalesce_to_the_latest_value() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        for percentage in 0..100 {
            let mut snapshot = snapshot(Some(300));
            snapshot.primary.as_mut().unwrap().used_percent = f64::from(percentage);
            handle.record_snapshot(&alias("default"), snapshot);
        }

        handle.flush();

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value["default"]["windows"][0]["used_percentage"], 99.0);
    }

    #[test]
    fn disable_after_write_removes_the_sidecar() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        handle.record_snapshot(&alias("default"), snapshot(Some(300)));
        handle.flush();
        assert!(path.exists());

        handle.set_enabled(1, false);
        handle.flush();

        assert!(!path.exists());
    }

    #[test]
    fn re_enabling_starts_from_empty_state() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        handle.record_snapshot(&alias("default"), snapshot(Some(300)));
        handle.flush();
        assert!(path.exists());

        handle.set_enabled(1, false);
        handle.flush();
        assert!(!path.exists());

        handle.set_enabled(2, true);
        handle.flush();

        assert!(
            !path.exists(),
            "re-enabling replayed usage recorded before the disable"
        );
    }

    #[test]
    fn disable_and_re_enable_during_a_write_purges_earlier_usage() {
        let (_directory, path) = test_path();
        let armed = Arc::new(AtomicBool::new(false));
        let raced = Arc::new(AtomicBool::new(false));
        let handle = {
            let armed = Arc::clone(&armed);
            let raced = Arc::clone(&raced);
            UsageFileHandle::with_writer_hook(
                true,
                UsageFileWriter::for_path(path.clone()),
                move |state| {
                    if !armed.load(Ordering::SeqCst) || raced.swap(true, Ordering::SeqCst) {
                        return;
                    }
                    racing_set_enabled(state, false);
                    racing_set_enabled(state, true);
                },
            )
        };
        handle.record_snapshot(&alias("work"), snapshot(Some(300)));
        handle.flush();

        armed.store(true, Ordering::SeqCst);
        handle.record_snapshot(&alias("default"), snapshot(Some(10_080)));
        handle.flush();

        assert!(raced.load(Ordering::SeqCst));
        assert!(
            !path.exists(),
            "a disable racing an in-flight write left the sidecar on disk"
        );

        handle.record_snapshot(&alias("work"), snapshot(Some(300)));
        handle.flush();
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            value.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["work"]
        );
    }

    #[test]
    fn out_of_order_disable_and_re_enable_purges_earlier_usage() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        handle.record_snapshot(&alias("default"), snapshot(Some(300)));
        handle.flush();
        assert!(path.exists());

        handle.set_enabled(2, true);
        handle.set_enabled(1, false);
        handle.flush();

        assert!(
            !path.exists(),
            "an out-of-order disable and re-enable kept earlier usage"
        );

        handle.record_snapshot(&alias("work"), snapshot(Some(10_080)));
        handle.flush();
        handle.set_enabled(2, true);
        handle.set_enabled(1, false);
        handle.flush();

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            value.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["work"]
        );
    }

    #[test]
    fn routing_transitions_apply_in_install_order() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        handle.record_snapshot(&alias("default"), snapshot(Some(300)));
        handle.flush();
        assert!(path.exists());

        handle.set_enabled(2, false);
        handle.flush();
        assert!(path.exists(), "a transition skipped a missing sequence");

        handle.set_enabled(1, true);
        handle.flush();
        assert!(!path.exists());

        handle.set_enabled(3, true);
        handle.record_snapshot(&alias("default"), snapshot(Some(300)));
        handle.flush();
        assert!(path.exists());

        handle.set_enabled(4, true);
        handle.flush();
        assert!(
            path.exists(),
            "repeating the setting in effect purged the sidecar"
        );
    }

    #[test]
    fn disable_and_re_enable_before_the_writer_wakes_purges_earlier_usage() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        handle.record_snapshot(&alias("work"), snapshot(Some(300)));
        handle.flush();
        assert!(path.exists());

        parked_disable_and_re_enable(&handle.state);
        handle.flush();

        assert!(
            !path.exists(),
            "a disable and re-enable absorbed while the writer was parked kept the sidecar"
        );

        handle.record_snapshot(&alias("default"), snapshot(Some(10_080)));
        handle.flush();
        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            value.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["default"]
        );
    }

    #[test]
    fn usage_recorded_before_an_absorbed_disable_is_not_written_back() {
        let (_directory, path) = test_path();
        let handle = UsageFileHandle::for_path(true, path.clone());
        handle.flush();

        parked_record_around_disable_and_re_enable(
            &handle.state,
            snapshot(Some(300)),
            snapshot(Some(10_080)),
        );
        handle.flush();

        let value: serde_json::Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(
            value.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["default"],
            "a snapshot recorded before an absorbed disable was written back after the re-enable"
        );
    }

    /// Records a snapshot, absorbs a disable and re-enable, then records another snapshot, all in
    /// one lock acquisition.
    ///
    /// The writer needs the same lock, so it observes the whole sequence at once: one pending
    /// snapshot belonging to the purged generation and one belonging to the generation in effect.
    fn parked_record_around_disable_and_re_enable(
        state: &SharedState,
        before: RateLimitSnapshot,
        after: RateLimitSnapshot,
    ) {
        let (lock, wake) = &**state;
        let mut guard = lock.lock().unwrap();
        guard.record_snapshot("work", before);
        guard.generation = guard.generation.wrapping_add(2);
        guard.enabled = true;
        guard.record_snapshot("default", after);
        guard.version = guard.version.wrapping_add(1);
        wake.notify_one();
    }

    /// Applies a disable followed by a re-enable in one lock acquisition.
    ///
    /// The writer needs the same lock to read state, so it observes both transitions at once,
    /// which is what happens when a routing file flips twice while the writer is parked.
    fn parked_disable_and_re_enable(state: &SharedState) {
        let (lock, wake) = &**state;
        let mut guard = lock.lock().unwrap();
        guard.generation = guard.generation.wrapping_add(2);
        guard.enabled = true;
        guard.version = guard.version.wrapping_add(1);
        wake.notify_one();
    }

    /// Applies a routing change the way `set_enabled` does, from a thread racing the writer.
    fn racing_set_enabled(state: &SharedState, enabled: bool) {
        let (lock, wake) = &**state;
        let mut guard = lock.lock().unwrap();
        guard.generation = guard.generation.wrapping_add(1);
        guard.enabled = enabled;
        guard.version = guard.version.wrapping_add(1);
        wake.notify_one();
    }

    #[test]
    fn existing_directory_is_restricted_after_write() {
        let (_directory, path) = test_path();
        let directory = path.parent().unwrap();
        fs::create_dir_all(directory).unwrap();
        fs::set_permissions(directory, fs::Permissions::from_mode(0o755)).unwrap();

        UsageFileWriter::for_path(path.clone()).write_snapshot("default", &snapshot(Some(300)));

        assert_eq!(
            fs::metadata(directory).unwrap().permissions().mode() & 0o777,
            0o700
        );
    }

    #[test]
    fn invalid_runtime_directory_uses_an_unowned_temporary_file() {
        let cases = [
            Some(OsString::new()),
            Some(OsString::from("  ")),
            Some(OsString::from("relative")),
        ];
        let expected_uid = fs::metadata("/proc/self").unwrap().uid();

        for runtime_dir in cases {
            assert_eq!(
                usage_file_path_for(runtime_dir),
                Some(SidecarPath {
                    path: PathBuf::from(format!("/tmp/claude-codex-proxy-{expected_uid}.json")),
                    owns_directory: false,
                })
            );
        }

        assert_eq!(
            usage_file_path_for(Some(OsString::from("/run/user/1000"))),
            Some(SidecarPath {
                path: PathBuf::from("/run/user/1000/claude-codex-proxy/usage.json"),
                owns_directory: true,
            })
        );
    }

    #[test]
    fn an_unowned_directory_keeps_its_permissions() {
        let (_directory, path) = test_path();
        let directory = path.parent().unwrap();
        fs::set_permissions(directory, fs::Permissions::from_mode(0o755)).unwrap();

        UsageFileWriter::for_sidecar(Some(SidecarPath {
            path: path.clone(),
            owns_directory: false,
        }))
        .write_snapshot("default", &snapshot(Some(300)));

        assert!(path.exists());
        assert_eq!(
            fs::metadata(directory).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }

    #[test]
    fn atomic_write_removes_temporary_file() {
        let (_directory, path) = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        writer.write_snapshot("default", &snapshot(Some(300)));
        let files: Vec<_> = fs::read_dir(path.parent().unwrap()).unwrap().collect();
        assert_eq!(files.len(), 1);
        assert_eq!(files[0].as_ref().unwrap().path(), path);
    }

    #[test]
    fn construction_does_not_read_the_sidecar() {
        let (_directory, path) = test_path();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, br#"{"work":{"windows":[],"captured_at":1}}"#).unwrap();

        let mut writer = UsageFileWriter::for_path(path.clone());
        assert!(writer.entries.is_empty());

        writer.import_existing();

        assert_eq!(writer.entries.keys().collect::<Vec<_>>(), ["work"]);
    }

    #[test]
    fn disabling_cancels_a_pending_import() {
        let (_directory, path) = test_path();
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            &path,
            br#"{"windows":[],"limit_reached":true,"captured_at":9}"#,
        )
        .unwrap();
        let mut writer = UsageFileWriter::for_path(path.clone());

        writer.set_enabled(false);
        writer.import_existing();

        assert!(writer.entries.is_empty());
        assert!(!path.exists());
        assert_eq!(fs::read_dir(path.parent().unwrap()).unwrap().count(), 0);
    }

    #[test]
    fn pathless_writer_records_nothing() {
        let mut writer = UsageFileWriter::for_sidecar(None);

        writer.write_snapshot("default", &snapshot(Some(300)));

        assert!(writer.entries.is_empty());
        assert!(writer.last_snapshots.is_empty());
    }

    #[test]
    fn disabling_deletes_usage_file() {
        let (_directory, path) = test_path();
        let mut writer = UsageFileWriter::for_path(path.clone());
        writer.write_snapshot("default", &snapshot(Some(300)));
        writer.set_enabled(false);
        assert!(!path.exists());
    }
}
