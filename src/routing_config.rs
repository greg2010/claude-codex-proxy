use std::{
    collections::{HashMap, hash_map::DefaultHasher},
    fs,
    hash::{Hash, Hasher},
    path::{Path, PathBuf},
    time::SystemTime,
};

use anyhow::{Context, Result, bail};
use claude_code_proxy::providers::codex::translate::model_allowlist::ALLOWED_MODELS;
use serde::Deserialize;

const DEFAULT_MODELS: [(Tier, &str); 3] = [
    (Tier::Opus, "gpt-5.6-sol"),
    (Tier::Sonnet, "gpt-5.6-terra"),
    (Tier::Haiku, "gpt-5.6-luna"),
];

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Tier {
    Opus,
    Sonnet,
    Haiku,
}

impl Tier {
    fn from_model(model: &str) -> Option<Self> {
        [
            ("opus", Self::Opus),
            ("sonnet", Self::Sonnet),
            ("haiku", Self::Haiku),
        ]
        .into_iter()
        .find_map(|(name, tier)| model.contains(name).then_some(tier))
    }
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ModelRouting {
    models: HashMap<Tier, Option<String>>,
    from_file: bool,
    usage_file: bool,
}

impl ModelRouting {
    /// Returns the configured Codex model for a Claude family, if it is routed to Codex.
    pub(crate) fn model_for(&self, requested_model: &str) -> Option<&str> {
        Tier::from_model(requested_model)
            .and_then(|tier| self.models.get(&tier))
            .and_then(Option::as_deref)
    }

    /// Indicates whether a routed model is controlled by routing.json.
    pub(crate) fn comes_from_file(&self) -> bool {
        self.from_file
    }

    /// Reports whether Codex usage snapshots are written to the sidecar file.
    pub(crate) fn usage_file(&self) -> bool {
        self.usage_file
    }

    /// Provides the built-in Codex mapping when no routing file exists.
    pub(crate) fn defaults() -> Self {
        Self {
            models: DEFAULT_MODELS
                .into_iter()
                .map(|(tier, model)| (tier, Some(model.to_owned())))
                .collect(),
            from_file: false,
            usage_file: true,
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    models: HashMap<String, String>,
    #[serde(default = "default_usage_file")]
    usage_file: bool,
}

fn default_usage_file() -> bool {
    true
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct FileFingerprint {
    modified: SystemTime,
    length: u64,
    hash: u64,
}

/// Caches routing.json and preserves the last valid routing when a live update is invalid.
#[derive(Clone)]
pub(crate) struct RoutingConfig {
    path: PathBuf,
    routing: ModelRouting,
    fingerprint: Option<FileFingerprint>,
}

/// Contains an optional replacement mapping and its source fingerprint.
pub(crate) struct RoutingUpdate {
    routing: Option<ModelRouting>,
    fingerprint: Option<FileFingerprint>,
}

impl RoutingConfig {
    /// Loads routing.json at startup, rejecting malformed or invalid configuration.
    pub(crate) fn load() -> Result<Self> {
        Self::load_from_path(claude_code_proxy::paths::config_dir().join("routing.json"))
    }

    /// Loads and validates the configuration at `path`.
    pub(crate) fn load_from_path(path: PathBuf) -> Result<Self> {
        let config = Self {
            path,
            routing: ModelRouting::defaults(),
            fingerprint: None,
        };
        let Some(update) = config.prepare_reload()? else {
            return Ok(config);
        };
        let mut config = config;
        config.install(update);
        Ok(config)
    }

    /// Prepares a validated update without changing this snapshot.
    ///
    /// Metadata avoids reading unchanged files. A same-second, same-size rewrite is not detected
    /// until the metadata changes; when it does, the content hash distinguishes unchanged content.
    pub(crate) fn prepare_reload(&self) -> Result<Option<RoutingUpdate>> {
        let metadata = file_metadata(&self.path)?;
        if metadata.as_ref()
            == self
                .fingerprint
                .as_ref()
                .map(FileFingerprint::metadata)
                .as_ref()
        {
            return Ok(None);
        }

        let Some(metadata) = metadata else {
            return Ok(self.fingerprint.is_some().then_some(RoutingUpdate {
                routing: Some(ModelRouting::defaults()),
                fingerprint: None,
            }));
        };
        let contents = fs::read(&self.path)
            .with_context(|| format!("could not read {}", self.path.display()))?;
        let fingerprint = FileFingerprint::from_contents(metadata, &contents);
        let routing = (self
            .fingerprint
            .as_ref()
            .map(|fingerprint| fingerprint.hash)
            != Some(fingerprint.hash))
        .then(|| parse_config(&contents))
        .transpose()?;
        Ok(Some(RoutingUpdate {
            routing,
            fingerprint: Some(fingerprint),
        }))
    }

    /// Installs an update prepared from this routing snapshot.
    pub(crate) fn install(&mut self, update: RoutingUpdate) {
        if let Some(routing) = update.routing {
            self.routing = routing;
        }
        self.fingerprint = update.fingerprint;
    }

    /// Returns the last valid routing snapshot for a request.
    pub(crate) fn routing(&self) -> ModelRouting {
        self.routing.clone()
    }

    /// Reports whether another snapshot was installed since this one was read.
    pub(crate) fn has_same_fingerprint(&self, other: &Self) -> bool {
        self.fingerprint == other.fingerprint
    }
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

#[derive(Clone, Debug, Eq, PartialEq)]
struct FileMetadata {
    modified: SystemTime,
    length: u64,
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

/// Parses the routing file format into a request-routing snapshot.
pub(crate) fn parse_config(contents: &[u8]) -> Result<ModelRouting> {
    let config: FileConfig = serde_json::from_slice(contents).context("invalid routing.json")?;
    let mut models = HashMap::new();
    for (tier, model) in config.models {
        let tier = match tier.as_str() {
            "opus" => Tier::Opus,
            "sonnet" => Tier::Sonnet,
            "haiku" => Tier::Haiku,
            _ => bail!("invalid routing.json: unknown model tier {tier:?}"),
        };
        let model = match model.as_str() {
            "anthropic" => None,
            model if ALLOWED_MODELS.contains(&model) => Some(model.to_owned()),
            _ => bail!(
                "invalid routing.json: model for {tier:?} must be an allowed gpt-* id or \"anthropic\""
            ),
        };
        models.insert(tier, model);
    }
    Ok(ModelRouting {
        models,
        from_file: true,
        usage_file: config.usage_file,
    })
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::*;

    fn test_path() -> PathBuf {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("claude-codex-proxy-routing-{unique}"));
        fs::create_dir_all(&path).unwrap();
        path.join("routing.json")
    }

    #[test]
    fn parses_and_validates_routing_files() {
        let cases: [(&[u8], bool); 5] = [
            (
                br#"{"models":{"sonnet":"gpt-5.6-terra","haiku":"anthropic"}}"#,
                true,
            ),
            (br#"{"models":{"other":"gpt-5.6-terra"}}"#, false),
            (br#"{"models":{"sonnet":"claude-sonnet"}}"#, false),
            (br#""#, false),
            (br#"{not json}"#, false),
        ];
        for (contents, valid) in cases {
            assert_eq!(parse_config(contents).is_ok(), valid, "{contents:?}");
        }
    }

    #[test]
    fn routing_mapping_uses_defaults_only_without_a_file() {
        let defaults = ModelRouting::defaults();
        let configured =
            parse_config(br#"{"models":{"sonnet":"gpt-5.4","haiku":"anthropic"}}"#).unwrap();
        let cases = [
            (
                "claude-opus-5",
                defaults.model_for("claude-opus-5"),
                Some("gpt-5.6-sol"),
            ),
            ("claude-opus-5", configured.model_for("claude-opus-5"), None),
            (
                "claude-sonnet-4",
                configured.model_for("claude-sonnet-4"),
                Some("gpt-5.4"),
            ),
            (
                "claude-haiku-4",
                configured.model_for("claude-haiku-4"),
                None,
            ),
        ];
        for (model, actual, expected) in cases {
            assert_eq!(actual, expected, "{model}");
        }
    }

    #[test]
    fn usage_file_defaults_to_enabled_and_rejects_invalid_values() {
        let cases = [
            (br#"{"models":{}}"#.as_slice(), Ok(true)),
            (br#"{"models":{},"usage_file":false}"#.as_slice(), Ok(false)),
            (br#"{"models":{},"usage_file":true}"#.as_slice(), Ok(true)),
            (br#"{"models":{},"usage_file":"false"}"#.as_slice(), Err(())),
        ];
        for (contents, expected) in cases {
            assert_eq!(
                parse_config(contents)
                    .map(|config| config.usage_file())
                    .map_err(|_| ()),
                expected
            );
        }
        assert!(ModelRouting::defaults().usage_file());
    }

    #[test]
    fn reload_refreshes_metadata_without_reinstalling_unchanged_content() {
        let path = test_path();
        let contents = br#"{"models":{"sonnet":"gpt-5.4"}}"#;
        fs::write(&path, contents).unwrap();
        let metadata = file_metadata(&path).unwrap().unwrap();
        let mut config = RoutingConfig {
            path: path.clone(),
            routing: parse_config(contents).unwrap(),
            fingerprint: Some(FileFingerprint::from_contents(
                FileMetadata {
                    modified: UNIX_EPOCH,
                    length: metadata.length,
                },
                contents,
            )),
        };

        let update = config.prepare_reload().unwrap().unwrap();
        assert!(update.routing.is_none());
        config.install(update);
        assert_eq!(config.routing().model_for("sonnet"), Some("gpt-5.4"));
        assert!(config.prepare_reload().unwrap().is_none());
        fs::remove_file(&path).unwrap();
        fs::remove_dir(path.parent().unwrap()).unwrap();
    }

    #[test]
    fn reload_retains_last_good_routing_and_deletion_restores_defaults() {
        let path = test_path();
        fs::write(&path, br#"{"models":{"sonnet":"gpt-5.4"}}"#).unwrap();
        let mut config = RoutingConfig::load_from_path(path.clone()).unwrap();
        assert_eq!(config.routing().model_for("sonnet"), Some("gpt-5.4"));

        fs::write(&path, br#"{"models":{"bad":"gpt-5.6-terra"}}"#).unwrap();
        assert!(config.prepare_reload().is_err());
        assert_eq!(config.routing().model_for("sonnet"), Some("gpt-5.4"));

        fs::remove_file(&path).unwrap();
        let update = config.prepare_reload().unwrap().unwrap();
        config.install(update);
        assert_eq!(config.routing().model_for("sonnet"), Some("gpt-5.6-terra"));
        fs::remove_dir(path.parent().unwrap()).unwrap();
    }
}
