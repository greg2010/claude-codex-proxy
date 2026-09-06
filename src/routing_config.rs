use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use claude_code_proxy::providers::codex::translate::model_allowlist::ALLOWED_MODELS;
use serde::Deserialize;

use crate::file_watch::{WatchedFile, WatchedValue};

const DEFAULT_MODELS: [(Tier, &str); 3] = [
    (Tier::Opus, "gpt-6-astra"),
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

#[derive(Clone, Debug)]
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

/// Caches routing.json and preserves the last valid routing when a live update is invalid.
pub(crate) type RoutingConfig = WatchedFile<ModelRouting>;

impl WatchedValue for ModelRouting {
    fn parse(contents: &[u8]) -> Result<Self> {
        parse_config(contents)
    }

    fn missing() -> Self {
        Self::defaults()
    }
}

/// Loads routing.json at startup, rejecting malformed or invalid configuration.
pub(crate) fn load() -> Result<RoutingConfig> {
    RoutingConfig::load_from_path(claude_code_proxy::paths::config_dir().join("routing.json"))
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
    use std::{fs, path::PathBuf};

    use super::*;
    use crate::test_support::{TestDir, test_dir};

    /// Returns an isolated routing.json path, and the guard that removes its directory.
    fn test_path() -> (TestDir, PathBuf) {
        let directory = test_dir();
        let path = directory.join("routing.json");
        (directory, path)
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
                Some("gpt-6-astra"),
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
        let (_directory, path) = test_path();
        let contents = br#"{"models":{"sonnet":"gpt-5.4"}}"#;
        fs::write(&path, contents).unwrap();
        let mut config = RoutingConfig::load_from_path(path.clone()).unwrap();
        config.stale_fingerprint();

        let update = config.prepare_reload().unwrap().unwrap();
        assert!(update.value().is_none());
        config.install(update);
        assert_eq!(config.value().model_for("sonnet"), Some("gpt-5.4"));
        assert!(config.prepare_reload().unwrap().is_none());
    }

    #[test]
    fn reload_retains_last_good_routing_and_deletion_restores_defaults() {
        let (_directory, path) = test_path();
        fs::write(&path, br#"{"models":{"sonnet":"gpt-5.4"}}"#).unwrap();
        let mut config = RoutingConfig::load_from_path(path.clone()).unwrap();
        assert_eq!(config.value().model_for("sonnet"), Some("gpt-5.4"));

        fs::write(&path, br#"{"models":{"bad":"gpt-5.6-terra"}}"#).unwrap();
        assert!(config.prepare_reload().is_err());
        assert_eq!(config.value().model_for("sonnet"), Some("gpt-5.4"));

        fs::remove_file(&path).unwrap();
        let update = config.prepare_reload().unwrap().unwrap();
        config.install(update);
        assert_eq!(config.value().model_for("sonnet"), Some("gpt-5.6-terra"));
    }
}
