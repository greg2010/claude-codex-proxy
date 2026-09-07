use std::{
    collections::{BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use anyhow::{Context, Result, bail};
use claude_code_proxy::providers::codex::{CodexAuthStatus, CodexProvider};
use tracing::warn;

use crate::{
    file_watch::{SharedWatchedFile, WatchedFile, WatchedValue},
    private_file,
};

const DEFAULT_ALIAS: &str = "default";
const MAX_ALIAS_LEN: usize = 32;

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct AccountAlias(String);

impl AccountAlias {
    pub(crate) fn new(value: &str) -> Result<Self> {
        let bytes = value.as_bytes();
        if !(1..=MAX_ALIAS_LEN).contains(&bytes.len())
            || (!bytes[0].is_ascii_lowercase() && !bytes[0].is_ascii_digit())
            || bytes[1..].iter().any(|byte| {
                !byte.is_ascii_lowercase()
                    && !byte.is_ascii_digit()
                    && *byte != b'_'
                    && *byte != b'-'
            })
        {
            bail!("invalid account alias {value:?}");
        }
        Ok(Self(value.to_owned()))
    }

    pub(crate) fn default_account() -> Self {
        Self(DEFAULT_ALIAS.to_owned())
    }

    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    /// Returns the credential file backing this alias, or `None` for `default`.
    ///
    /// `default` has no single authoritative path: the process-global Codex store resolves it
    /// through an upstream legacy-path fallback and, on macOS, the keychain.
    pub(crate) fn credential_path(&self, config_dir: &Path) -> Option<PathBuf> {
        (self.as_str() != DEFAULT_ALIAS)
            .then(|| accounts_dir(config_dir).join(format!("{}.json", self.0)))
    }
}

impl WatchedValue for AccountAlias {
    // A switch between two same-length aliases can leave metadata unchanged, which would keep
    // attributing requests to the account the user just left. The file holds at most 33 bytes and
    // every Codex request already reads a credential file, so reading it unconditionally is cheap.
    const VERIFY_CONTENT: bool = true;

    fn parse(contents: &[u8]) -> Result<Self> {
        parse_active(contents)
    }

    fn missing() -> Self {
        Self::default_account()
    }
}

pub(crate) struct SelectedAccount {
    alias: AccountAlias,
    provider: Arc<CodexProvider>,
}

impl SelectedAccount {
    pub(crate) fn alias(&self) -> &AccountAlias {
        &self.alias
    }
    pub(crate) fn provider(&self) -> &Arc<CodexProvider> {
        &self.provider
    }
}

/// Configured accounts and the alias active when they were listed.
///
/// A plain result carrier, unlike [`SelectedAccount`]: its fields are public to the crate because
/// nothing about them has to be upheld, while a `SelectedAccount` keeps its fields private so an
/// alias can only be paired with the provider bound to it.
pub(crate) struct AccountListing {
    pub(crate) active: AccountAlias,
    pub(crate) aliases: BTreeSet<AccountAlias>,
}

pub(crate) struct AccountManager {
    config_dir: PathBuf,
    /// Auth file backing the `default` account, or `None` to resolve it through the
    /// process-global Codex store.
    ///
    /// The process-global store keeps the upstream legacy-path fallback and macOS keychain
    /// lookup in effect, which an exact auth file deliberately lacks. `load` and
    /// `without_selection` always leave this `None`; only `with_default_auth_file` fills it in,
    /// so a test resolves `default` inside its own directory and reads no credential outside it.
    ///
    /// The `None` arm is covered by `tests/cli_smoke.rs`, which runs the real binary through
    /// `load`; covering it here would require process-global environment mutation.
    default_auth_file: Option<PathBuf>,
    /// Native compaction checkpoints for every account, under the proxy cache root: losing them
    /// only costs native replay, and it keeps conversation content out of the configuration tree.
    compaction_dir: PathBuf,
    active: SharedWatchedFile<AccountAlias>,
    providers: Mutex<HashMap<AccountAlias, Arc<CodexProvider>>>,
}

impl AccountManager {
    /// Loads the manager together with the active selection, failing on a malformed
    /// active-account file.
    pub(crate) fn load(config_dir: PathBuf) -> Result<Self> {
        let active = WatchedFile::load_from_path(active_path(&config_dir))?;
        Ok(Self::with_active(config_dir, None, active))
    }

    /// Builds a manager that has not read the active-account file.
    ///
    /// A command naming its own alias must not fail because the selection is corrupt: `use` and
    /// `login <alias>` are how a user repairs it. Any later resolution of the active alias reads
    /// the file then, logs a malformed one, and falls back to `default`.
    pub(crate) fn without_selection(config_dir: PathBuf) -> Self {
        let active =
            WatchedFile::unfingerprinted(active_path(&config_dir), AccountAlias::default_account());
        Self::with_active(config_dir, None, active)
    }

    /// Redirects the `default` account to an exact auth file, keeping a test off the
    /// process-global Codex store.
    #[cfg(test)]
    pub(crate) fn with_default_auth_file(mut self, path: PathBuf) -> Self {
        self.default_auth_file = Some(path);
        self
    }

    /// Stores compaction checkpoints under `directory`, keeping a test off the real cache
    /// root.
    #[cfg(test)]
    pub(crate) fn with_compaction_dir(mut self, directory: PathBuf) -> Self {
        self.compaction_dir = directory;
        self
    }

    fn with_active(
        config_dir: PathBuf,
        default_auth_file: Option<PathBuf>,
        active: WatchedFile<AccountAlias>,
    ) -> Self {
        Self {
            config_dir,
            default_auth_file,
            compaction_dir: claude_code_proxy::paths::compaction_cache_dir(),
            active: SharedWatchedFile::new(active),
            providers: Mutex::new(HashMap::new()),
        }
    }

    /// Reloads the active-account file when its fingerprint changed and returns the alias in
    /// effect, without constructing that account's provider.
    pub(crate) fn active_alias(&self) -> AccountAlias {
        self.active.reload().into_value()
    }

    /// Reloads the active-account file when its fingerprint changed and returns the
    /// selection bound to one request. Reload failures retain the last valid selection.
    pub(crate) fn resolve_selected(&self) -> SelectedAccount {
        let alias = self.active.reload().into_value();
        let provider = self.provider_for(&alias);
        SelectedAccount { alias, provider }
    }

    /// Reports how many providers the cache holds, which is zero until an account is resolved.
    #[cfg(test)]
    pub(crate) fn cached_provider_count(&self) -> usize {
        self.providers.lock().unwrap().len()
    }

    pub(crate) fn auth_status_for(&self, alias: &AccountAlias) -> Result<Option<CodexAuthStatus>> {
        self.provider_for(alias).auth_status()
    }

    pub(crate) fn use_alias(&self, alias: &AccountAlias) -> Result<()> {
        let status = self.auth_status_for(alias)?;
        if status.is_none() {
            bail!("account {:?} has no valid credentials", alias.as_str());
        }
        let path = active_path(&self.config_dir);
        let parent = path.parent().context("active-account has no parent")?;
        fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
        // A filesystem that cannot express the mode (exfat, vfat, some NFS mounts) still holds a
        // usable directory, so hardening it is best effort and the switch proceeds unhardened.
        if let Err(error) = set_private_dir(parent) {
            warn!(path = %parent.display(), %error, "could not restrict account directory permissions");
        }
        private_file::replace(&path, format!("{}\n", alias.as_str()).as_bytes())?;
        Ok(())
    }

    /// Lists the configured accounts, including the active one even when it has no credential
    /// file.
    ///
    /// The active alias is resolved once and returned with the listing, so a switch racing this
    /// call cannot produce a listing that omits the alias it reports as active.
    pub(crate) fn accounts(&self) -> Result<AccountListing> {
        let active = self.active_alias();
        let mut accounts = BTreeSet::new();
        accounts.insert(AccountAlias::default_account());
        accounts.insert(active.clone());
        let dir = accounts_dir(&self.config_dir);
        let entries = match fs::read_dir(&dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Ok(AccountListing {
                    active,
                    aliases: accounts,
                });
            }
            Err(error) => {
                return Err(error).with_context(|| format!("could not read {}", dir.display()));
            }
        };
        for entry in entries {
            let entry = match entry {
                Ok(entry) => entry,
                Err(error) => {
                    warn!(path = %dir.display(), error = %error, "could not inspect account entry");
                    continue;
                }
            };
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                warn!(path = %dir.display(), name = %name.to_string_lossy(), "skipping non-UTF-8 account entry name");
                continue;
            };
            let Some(stem) = name.strip_suffix(".json") else {
                continue;
            };
            let Ok(alias) = AccountAlias::new(stem) else {
                continue;
            };
            // Metadata follows symlinks, so a credential file linked into the directory counts as
            // an account, matching what `use`, `login`, and `status` accept.
            match fs::metadata(entry.path()) {
                Ok(metadata) if metadata.is_file() => {}
                Ok(_) => continue,
                // A symlink whose target is gone is an ordinary directory state, not a fault, so
                // it is skipped as quietly as a non-credential file.
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => {
                    warn!(path = %entry.path().display(), error = %error, "could not read account entry type");
                    continue;
                }
            }
            accounts.insert(alias);
        }
        Ok(AccountListing {
            active,
            aliases: accounts,
        })
    }

    /// Returns the cached provider for `alias`, constructing it at most once per process.
    pub(crate) fn provider_for(&self, alias: &AccountAlias) -> Arc<CodexProvider> {
        let mut providers = self.providers.lock().unwrap_or_else(|poisoned| {
            warn!("account provider cache lock poisoned");
            poisoned.into_inner()
        });
        Arc::clone(providers.entry(alias.clone()).or_insert_with(|| {
            let auth_file = alias
                .credential_path(&self.config_dir)
                .or_else(|| self.default_auth_file.clone());
            Arc::new(
                auth_file
                    .map_or_else(CodexProvider::new, CodexProvider::with_auth_file)
                    .with_compaction_cache(self.compaction_dir.clone()),
            )
        }))
    }
}

/// Confines the `default` account to `config_dir` so a test never reads the real Codex store.
///
/// Mirrors upstream `paths::provider_auth_file("codex")` under an explicit directory; it does not
/// track a later upstream move of that path.
#[cfg(test)]
pub(crate) fn test_default_auth_file(config_dir: &Path) -> PathBuf {
    codex_dir(config_dir).join("auth.json")
}

fn codex_dir(config_dir: &Path) -> PathBuf {
    config_dir.join("codex")
}

fn accounts_dir(config_dir: &Path) -> PathBuf {
    codex_dir(config_dir).join("accounts")
}

fn active_path(config_dir: &Path) -> PathBuf {
    codex_dir(config_dir).join("active-account")
}

fn parse_active(contents: &[u8]) -> Result<AccountAlias> {
    let contents = contents.strip_suffix(b"\n").unwrap_or(contents);
    if contents.is_empty()
        || contents
            .iter()
            .any(|byte| *byte == b'\n' || *byte == b'\r' || byte.is_ascii_whitespace())
    {
        bail!("invalid active-account contents");
    }
    AccountAlias::new(std::str::from_utf8(contents).context("active-account is not UTF-8")?)
}

fn set_private_dir(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .context("could not set account directory permissions")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::test_dir;

    fn auth_json(account_id: &str) -> String {
        format!(r#"{{"access":"a","refresh":"r","expires":1000,"accountId":"{account_id}"}}"#)
    }

    fn seed_auth(root: &Path, alias: &str, contents: impl AsRef<[u8]>) {
        let path = AccountAlias::new(alias)
            .unwrap()
            .credential_path(root)
            .unwrap_or_else(|| test_default_auth_file(root));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, contents).unwrap();
    }

    #[test]
    fn alias_validation_is_strict_and_paths_are_exact() {
        let thirty_two = "a".repeat(32);
        let thirty_three = "a".repeat(33);
        let cases = [
            ("a", true),
            ("z9", true),
            ("9z", true),
            ("a_", true),
            ("a-", true),
            (thirty_two.as_str(), true),
            ("default", true),
            ("", false),
            (thirty_three.as_str(), false),
            ("A", false),
            ("é", false),
            ("a/b", false),
            ("..", false),
            ("_a", false),
            ("-a", false),
        ];
        for (value, valid) in cases {
            assert_eq!(AccountAlias::new(value).is_ok(), valid, "{value:?}");
        }
        let dir = Path::new("/cfg");
        assert_eq!(AccountAlias::default_account().credential_path(dir), None);
        assert_eq!(
            AccountAlias::new("work").unwrap().credential_path(dir),
            Some(PathBuf::from("/cfg/codex/accounts/work.json"))
        );
        assert_eq!(
            test_default_auth_file(dir),
            Path::new("/cfg/codex/auth.json")
        );
    }

    #[test]
    fn active_file_accepts_only_canonical_alias_bytes() {
        let cases = [
            (b"work".as_slice(), true),
            (b"work\n".as_slice(), true),
            (b"work\n\n".as_slice(), false),
            (b" work".as_slice(), false),
            (b"work\r\n".as_slice(), false),
            (b"".as_slice(), false),
            (b"WORK".as_slice(), false),
        ];
        for (contents, valid) in cases {
            assert_eq!(parse_active(contents).is_ok(), valid, "{contents:?}");
        }
    }

    #[test]
    fn active_file_missing_defaults_and_malformed_startup_fails() {
        let root = test_dir();
        let path = root.join("codex/active-account");
        assert_eq!(
            WatchedFile::<AccountAlias>::load_from_path(path.clone())
                .unwrap()
                .value()
                .as_str(),
            "default"
        );
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"work\n\n").unwrap();
        assert!(WatchedFile::<AccountAlias>::load_from_path(path).is_err());
    }

    #[test]
    fn active_reload_retains_valid_selection_on_invalid_update_and_defaults_on_deletion() {
        let root = test_dir();
        let path = root.join("codex/active-account");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"work\n").unwrap();
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        assert_eq!(manager.resolve_selected().alias().as_str(), "work");
        fs::write(&path, b"WORK").unwrap();
        assert_eq!(manager.resolve_selected().alias().as_str(), "work");
        fs::remove_file(path).unwrap();
        assert_eq!(manager.resolve_selected().alias().as_str(), "default");
    }

    #[test]
    fn same_length_switch_under_an_unchanged_mtime_is_observed() {
        let root = test_dir();
        let path = root.join("codex/active-account");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"work\n").unwrap();
        let pinned = fs::metadata(&path).unwrap().modified().unwrap();
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        assert_eq!(manager.resolve_selected().alias().as_str(), "work");

        fs::write(&path, b"wall\n").unwrap();
        // Restoring the timestamp reproduces what a coarse-mtime filesystem reports for a
        // same-length rewrite: metadata identical to the selection already in effect.
        fs::OpenOptions::new()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(pinned)
            .unwrap();

        assert_eq!(manager.resolve_selected().alias().as_str(), "wall");
    }

    #[test]
    fn reload_uses_metadata_then_hash() {
        let root = test_dir();
        let path = root.join("active-account");
        fs::write(&path, b"work\n").unwrap();
        let mut config = WatchedFile::<AccountAlias>::load_from_path(path.clone()).unwrap();
        assert!(config.prepare_reload().unwrap().is_none());

        fs::write(&path, b"work\n").unwrap();
        config.stale_fingerprint();
        let update = config.prepare_reload().unwrap().unwrap();
        assert!(update.value().is_none());
        config.install(update);
        assert_eq!(config.value().as_str(), "work");

        config.stale_fingerprint();
        fs::write(&path, b"team\n").unwrap();
        let update = config.prepare_reload().unwrap().unwrap();
        assert_eq!(update.value().unwrap().as_str(), "team");
        config.install(update);
        assert_eq!(config.value().as_str(), "team");
    }

    #[test]
    fn concurrent_switches_only_ever_observe_written_aliases() {
        let root = test_dir();
        let path = root.join("codex/active-account");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, b"work\n").unwrap();
        let manager = Arc::new(
            AccountManager::load(root.to_path_buf())
                .unwrap()
                .with_default_auth_file(test_default_auth_file(&root)),
        );
        let before_switching = manager.active.snapshot();

        let switcher = {
            let path = path.clone();
            std::thread::spawn(move || {
                for index in 0..200 {
                    let contents: &[u8] = if index % 2 == 0 { b"work\n" } else { b"team\n" };
                    fs::write(&path, contents)?;
                }
                std::io::Result::Ok(())
            })
        };
        let resolvers: Vec<_> = (0..4)
            .map(|_| {
                let manager = Arc::clone(&manager);
                std::thread::spawn(move || {
                    (0..200)
                        .map(|_| manager.resolve_selected().alias().as_str().to_owned())
                        .collect::<BTreeSet<_>>()
                })
            })
            .collect();

        let switched = switcher.join();
        let observed: BTreeSet<_> = resolvers
            .into_iter()
            .filter_map(|resolver| resolver.join().ok())
            .flatten()
            .collect();

        assert!(matches!(switched, Ok(Ok(()))));
        assert!(
            observed
                .iter()
                .all(|alias| alias == "work" || alias == "team"),
            "{observed:?}"
        );

        fs::write(&path, b"default\n").unwrap();
        assert_eq!(manager.resolve_selected().alias().as_str(), "default");
        assert!(
            !manager
                .active
                .snapshot()
                .has_same_fingerprint(&before_switching)
        );
    }

    #[test]
    fn concurrent_resolution_constructs_one_provider_per_alias() {
        let root = test_dir();
        let manager = Arc::new(
            AccountManager::load(root.to_path_buf())
                .unwrap()
                .with_default_auth_file(test_default_auth_file(&root)),
        );
        let alias = AccountAlias::new("work").unwrap();
        let barrier = Arc::new(std::sync::Barrier::new(8));
        let providers: Vec<_> = (0..8)
            .map(|_| {
                let manager = Arc::clone(&manager);
                let alias = alias.clone();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    barrier.wait();
                    manager.provider_for(&alias)
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .filter_map(|handle| handle.join().ok())
            .collect();

        assert_eq!(providers.len(), 8);
        assert!(
            providers
                .windows(2)
                .all(|pair| Arc::ptr_eq(&pair[0], &pair[1]))
        );
        assert_eq!(manager.cached_provider_count(), 1);
    }

    #[test]
    fn account_providers_leave_compaction_storage_untouched_until_requests() {
        use std::os::unix::fs::PermissionsExt;

        let cases = [
            ("missing", false, false),
            ("blocked by file", true, false),
            ("read-only directory", false, true),
        ];
        for (name, blocked, read_only) in cases {
            let root = test_dir();
            for alias in ["default", "work"] {
                seed_auth(&root, alias, auth_json(alias));
            }
            let cache = root.join("cache/compactions");
            fs::create_dir_all(cache.parent().unwrap()).unwrap();
            if blocked {
                fs::write(&cache, b"not a directory").unwrap();
            }
            if read_only {
                fs::create_dir(&cache).unwrap();
                fs::set_permissions(&cache, fs::Permissions::from_mode(0o500)).unwrap();
            }
            for manager in [
                AccountManager::load(root.to_path_buf()).unwrap(),
                AccountManager::without_selection(root.to_path_buf()),
            ] {
                let manager = manager
                    .with_default_auth_file(test_default_auth_file(&root))
                    .with_compaction_dir(cache.clone());
                for alias in ["default", "work"] {
                    let alias = AccountAlias::new(alias).unwrap();
                    let provider = manager.provider_for(&alias);
                    assert!(
                        provider.auth_status().unwrap().is_some(),
                        "{name}, {alias:?}"
                    );
                    manager.use_alias(&alias).unwrap();
                    assert!(
                        Arc::ptr_eq(&provider, manager.resolve_selected().provider()),
                        "{name}, {alias:?}"
                    );
                }
                assert_eq!(manager.cached_provider_count(), 2, "{name}");
            }
            if blocked {
                assert_eq!(fs::read(&cache).unwrap(), b"not a directory", "{name}");
            } else if read_only {
                assert_eq!(fs::read_dir(&cache).unwrap().count(), 0, "{name}");
                assert_eq!(
                    fs::metadata(&cache).unwrap().permissions().mode() & 0o777,
                    0o500,
                    "{name}"
                );
            } else {
                assert!(!cache.exists(), "{name}");
            }
        }
    }

    #[test]
    fn use_alias_writes_private_canonical_file_and_cleans_temporary_files() {
        let root = test_dir();
        seed_auth(&root, "work", auth_json("acc"));
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        manager
            .use_alias(&AccountAlias::new("work").unwrap())
            .unwrap();
        let active = root.join("codex/active-account");
        assert_eq!(fs::read(&active).unwrap(), b"work\n");
        let leftovers: Vec<_> = fs::read_dir(root.join("codex"))
            .unwrap()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.starts_with(".active-account.") && name.ends_with(".tmp"))
            .collect();
        assert!(
            leftovers.is_empty(),
            "leftover temporary files: {leftovers:?}"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&active).unwrap().permissions().mode() & 0o777,
                0o600
            );
            assert_eq!(
                fs::metadata(active.parent().unwrap())
                    .unwrap()
                    .permissions()
                    .mode()
                    & 0o777,
                0o700
            );
        }
        let before = fs::read(&active).unwrap();
        assert!(
            manager
                .use_alias(&AccountAlias::new("missing").unwrap())
                .is_err()
        );
        assert_eq!(fs::read(&active).unwrap(), before);
        assert_eq!(manager.resolve_selected().alias().as_str(), "work");
    }

    #[test]
    fn use_alias_rejects_malformed_credentials_and_preserves_selection() {
        let root = test_dir();
        seed_auth(&root, "work", b"not json");
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        assert!(
            manager
                .auth_status_for(&AccountAlias::new("work").unwrap())
                .is_err()
        );
        assert!(
            manager
                .use_alias(&AccountAlias::new("work").unwrap())
                .is_err()
        );
        assert!(!root.join("codex/active-account").exists());
        assert_eq!(manager.resolve_selected().alias().as_str(), "default");
    }

    #[test]
    fn named_alias_commands_repair_a_malformed_selection() {
        let root = test_dir();
        seed_auth(&root, "work", auth_json("acc"));
        let active = root.join("codex/active-account");
        fs::write(&active, b"WORK\n").unwrap();
        assert!(AccountManager::load(root.to_path_buf()).is_err());

        let manager = AccountManager::without_selection(root.to_path_buf())
            .with_default_auth_file(test_default_auth_file(&root));
        let work = AccountAlias::new("work").unwrap();
        // The store `login work` authenticates into is the one `use work` validates.
        assert!(manager.auth_status_for(&work).unwrap().is_some());
        manager.use_alias(&work).unwrap();

        assert_eq!(fs::read(&active).unwrap(), b"work\n");
        assert!(AccountManager::load(root.to_path_buf()).is_ok());
    }

    #[test]
    fn provider_cache_reuses_only_same_alias() {
        let root = test_dir();
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        let first = manager.resolve_selected().provider().clone();
        let second = manager.resolve_selected().provider().clone();
        assert!(Arc::ptr_eq(&first, &second));
        let work = manager.provider_for(&AccountAlias::new("work").unwrap());
        assert!(!Arc::ptr_eq(&first, &work));
        assert!(Arc::ptr_eq(
            &work,
            &manager.provider_for(&AccountAlias::new("work").unwrap())
        ));
    }

    #[test]
    fn accounts_are_sorted_and_include_valid_files_and_active_marker() {
        let root = test_dir();
        seed_auth(&root, "work", auth_json("acc"));
        let accounts = root.join("codex/accounts");
        fs::create_dir_all(accounts.join("nested")).unwrap();
        fs::write(accounts.join("zeta.json"), b"{}").unwrap();
        fs::write(accounts.join("alpha.json"), b"{}").unwrap();
        fs::write(accounts.join("default.json"), b"{}").unwrap();
        fs::write(accounts.join("bad name.json"), b"{}").unwrap();
        fs::write(accounts.join("notes.txt"), b"{}").unwrap();
        fs::write(root.join("linked-credential.json"), b"{}").unwrap();
        std::os::unix::fs::symlink(
            root.join("linked-credential.json"),
            accounts.join("linked.json"),
        )
        .unwrap();
        std::os::unix::fs::symlink(root.join("gone.json"), accounts.join("broken.json")).unwrap();
        fs::write(accounts.join("nested/inside.json"), b"{}").unwrap();
        fs::write(root.join("codex/active-account"), b"ghost\n").unwrap();
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        let listing = manager.accounts().unwrap();
        let names: Vec<_> = listing
            .aliases
            .iter()
            .map(|alias| alias.as_str().to_owned())
            .collect();
        assert_eq!(
            names,
            ["alpha", "default", "ghost", "linked", "work", "zeta"]
        );
        assert_eq!(listing.active.as_str(), "ghost");
    }

    #[test]
    fn auth_status_accepts_expired_parseable_auth_and_rejects_malformed_auth() {
        let root = test_dir();
        seed_auth(&root, "work", auth_json("acc"));
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        let alias = AccountAlias::new("work").unwrap();
        assert!(manager.auth_status_for(&alias).unwrap().is_some());
        fs::write(alias.credential_path(&root).unwrap(), b"malformed").unwrap();
        assert!(manager.auth_status_for(&alias).is_err());
        assert!(manager.use_alias(&alias).is_err());
    }

    #[test]
    fn explicit_config_dir_resolves_default_credentials_inside_it() {
        let root = test_dir();
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        let default_alias = AccountAlias::default_account();
        assert!(manager.auth_status_for(&default_alias).unwrap().is_none());

        let path = test_default_auth_file(&root);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, auth_json("acc")).unwrap();
        let status = manager.auth_status_for(&default_alias).unwrap().unwrap();

        assert_eq!(status.account_id.as_deref(), Some("acc"));
        assert_eq!(status.storage, path.to_string_lossy());
    }

    #[test]
    fn cached_provider_observes_durable_credential_changes() {
        let root = test_dir();
        seed_auth(&root, "work", auth_json("acc"));
        let manager = AccountManager::load(root.to_path_buf())
            .unwrap()
            .with_default_auth_file(test_default_auth_file(&root));
        let alias = AccountAlias::new("work").unwrap();
        assert_eq!(
            manager
                .auth_status_for(&alias)
                .unwrap()
                .unwrap()
                .account_id
                .as_deref(),
            Some("acc")
        );
        fs::write(alias.credential_path(&root).unwrap(), auth_json("new")).unwrap();
        assert_eq!(
            manager
                .auth_status_for(&alias)
                .unwrap()
                .unwrap()
                .account_id
                .as_deref(),
            Some("new")
        );
    }
}
