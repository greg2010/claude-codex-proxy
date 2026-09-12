use std::{
    collections::HashMap,
    fmt,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail};
use claude_code_proxy::providers::codex::translate::model_allowlist::ALLOWED_MODELS;
use serde::Deserialize;

use crate::{
    file_watch::{WatchedFile, WatchedValue},
    private_file,
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Tier {
    Fable,
    Opus,
    Sonnet,
    Haiku,
}

impl Tier {
    const ALL: [Self; 4] = [Self::Fable, Self::Opus, Self::Sonnet, Self::Haiku];

    fn name(self) -> &'static str {
        match self {
            Self::Fable => "fable",
            Self::Opus => "opus",
            Self::Sonnet => "sonnet",
            Self::Haiku => "haiku",
        }
    }

    /// Returns this tier's Codex model id.
    fn codex_model(self) -> &'static str {
        match self {
            Self::Fable => "gpt-6-astra",
            Self::Opus => "gpt-5.6-sol",
            Self::Sonnet => "gpt-5.6-terra",
            Self::Haiku => "gpt-5.6-luna",
        }
    }

    /// Returns the Codex model this tier relays to without a routing file, or `None` to relay to
    /// Anthropic.
    fn default_target(self) -> Option<&'static str> {
        match self {
            Self::Fable => None,
            _ => Some(self.codex_model()),
        }
    }

    fn from_model(model: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|tier| model.contains(tier.name()))
    }

    fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|tier| tier.name() == name)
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
            models: Tier::ALL
                .into_iter()
                .filter_map(|tier| {
                    tier.default_target()
                        .map(|model| (tier, Some(model.to_owned())))
                })
                .collect(),
            from_file: false,
            usage_file: true,
        }
    }
}

/// Renders every family as `tier=model`, with `anthropic` for families the mapping relays.
impl fmt::Display for ModelRouting {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (index, tier) in Tier::ALL.into_iter().enumerate() {
            let model = self
                .models
                .get(&tier)
                .and_then(Option::as_deref)
                .unwrap_or("anthropic");
            write!(
                f,
                "{}{}={model}",
                if index == 0 { "" } else { " " },
                tier.name()
            )?;
        }
        if !self.from_file {
            f.write_str(" (built-in defaults)")?;
        }
        Ok(())
    }
}

/// The complete `models` map a `routing` command writes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RoutingTable {
    /// Every family on its built-in Codex model.
    Gpt,
    /// Every family relayed to Anthropic.
    Anthropic,
}

impl RoutingTable {
    fn model_for(self, tier: Tier) -> &'static str {
        match self {
            Self::Gpt => tier.codex_model(),
            Self::Anthropic => "anthropic",
        }
    }
}

/// Locates routing.json under the proxy configuration directory.
pub(crate) fn path(config_dir: &Path) -> PathBuf {
    config_dir.join("routing.json")
}

/// Sets every family in routing.json to `table`, keeping the file's other keys.
///
/// Omitted families relay to Anthropic once the file exists, so every family is always written.
/// A file that is not a JSON object is left untouched and reported, and the result is validated
/// with the same parser the proxy uses before it replaces the file.
pub(crate) fn write_table(path: &Path, table: RoutingTable) -> Result<()> {
    let mut document = match std::fs::read(path) {
        Ok(contents) => match serde_json::from_slice(&contents).context("invalid routing.json")? {
            serde_json::Value::Object(document) => document,
            _ => bail!("invalid routing.json: not a JSON object"),
        },
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => serde_json::Map::new(),
        Err(error) => {
            return Err(error).with_context(|| format!("could not read {}", path.display()));
        }
    };
    let models = Tier::ALL
        .into_iter()
        .map(|tier| (tier.name().to_owned(), table.model_for(tier).into()))
        .collect();
    document.insert("models".to_owned(), serde_json::Value::Object(models));
    let mut contents =
        serde_json::to_vec_pretty(&document).context("could not encode routing.json")?;
    contents.push(b'\n');
    parse_config(&contents)?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("could not create {}", parent.display()))?;
    }
    private_file::replace(path, &contents)
}

/// Reads the mapping in effect for `path`, the built-in defaults when the file is missing.
pub(crate) fn describe(path: &Path) -> Result<ModelRouting> {
    Ok(RoutingConfig::load_from_path(path.to_owned())?
        .value()
        .clone())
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
    RoutingConfig::load_from_path(path(&claude_code_proxy::paths::config_dir()))
}

/// Parses the routing file format into a request-routing snapshot.
pub(crate) fn parse_config(contents: &[u8]) -> Result<ModelRouting> {
    let config: FileConfig = serde_json::from_slice(contents).context("invalid routing.json")?;
    let mut models = HashMap::new();
    for (tier, model) in config.models {
        let tier = match Tier::from_name(&tier) {
            Some(tier) => tier,
            None => bail!("invalid routing.json: unknown model tier {tier:?}"),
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
        let cases: [(&[u8], bool); 7] = [
            (
                br#"{"models":{"sonnet":"gpt-5.6-terra","haiku":"anthropic"}}"#,
                true,
            ),
            (br#"{"models":{"fable":"gpt-6-astra"}}"#, true),
            (br#"{"models":{"fable":"anthropic"}}"#, true),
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
            (
                "claude-fable-5-1",
                defaults.model_for("claude-fable-5-1"),
                None,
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
    fn write_table_writes_every_family_and_keeps_other_keys() {
        let (_directory, path) = test_path();
        struct Case {
            existing: Option<&'static [u8]>,
            table: RoutingTable,
            expected: &'static str,
            usage_file: Option<bool>,
        }
        let cases = [
            Case {
                existing: None,
                table: RoutingTable::Anthropic,
                expected: "fable=anthropic opus=anthropic sonnet=anthropic haiku=anthropic",
                usage_file: None,
            },
            Case {
                existing: Some(br#"{"models":{"opus":"anthropic"},"usage_file":false}"#),
                table: RoutingTable::Gpt,
                expected: "fable=gpt-6-astra opus=gpt-5.6-sol sonnet=gpt-5.6-terra haiku=gpt-5.6-luna",
                usage_file: Some(false),
            },
            Case {
                existing: Some(br#"{"models":{"sonnet":"gpt-5.4"},"usage_file":true}"#),
                table: RoutingTable::Anthropic,
                expected: "fable=anthropic opus=anthropic sonnet=anthropic haiku=anthropic",
                usage_file: Some(true),
            },
            Case {
                existing: Some(br#"{"models":{"bad":"x"}}"#),
                table: RoutingTable::Gpt,
                expected: "fable=gpt-6-astra opus=gpt-5.6-sol sonnet=gpt-5.6-terra haiku=gpt-5.6-luna",
                usage_file: None,
            },
        ];
        for Case {
            existing,
            table,
            expected,
            usage_file,
        } in cases
        {
            match existing {
                Some(contents) => fs::write(&path, contents).unwrap(),
                None => {
                    let _ = fs::remove_file(&path);
                }
            }
            write_table(&path, table).unwrap();
            let contents = fs::read(&path).unwrap();
            assert_eq!(describe(&path).unwrap().to_string(), expected, "{table:?}");
            let document: serde_json::Value = serde_json::from_slice(&contents).unwrap();
            assert_eq!(
                document
                    .get("usage_file")
                    .and_then(serde_json::Value::as_bool),
                usage_file,
                "{table:?}"
            );
            assert_eq!(
                document["models"]["fable"],
                match table {
                    RoutingTable::Gpt => "gpt-6-astra",
                    RoutingTable::Anthropic => "anthropic",
                },
                "{table:?}"
            );
            assert!(contents.ends_with(b"\n"));
        }
    }

    #[test]
    fn write_table_leaves_a_non_object_file_untouched() {
        let (_directory, path) = test_path();
        for contents in [b"[]".as_slice(), b"{not json}", b""] {
            fs::write(&path, contents).unwrap();
            let error = write_table(&path, RoutingTable::Gpt).unwrap_err();
            assert!(
                error.to_string().contains("invalid routing.json"),
                "{error}"
            );
            assert_eq!(fs::read(&path).unwrap(), contents);
        }
    }

    #[test]
    fn describe_reports_defaults_without_a_file_and_the_file_otherwise() {
        let (_directory, path) = test_path();
        assert_eq!(
            describe(&path).unwrap().to_string(),
            "fable=anthropic opus=gpt-5.6-sol sonnet=gpt-5.6-terra haiku=gpt-5.6-luna (built-in defaults)"
        );
        fs::write(&path, br#"{"models":{"haiku":"gpt-5.6-luna"}}"#).unwrap();
        assert_eq!(
            describe(&path).unwrap().to_string(),
            "fable=anthropic opus=anthropic sonnet=anthropic haiku=gpt-5.6-luna"
        );
        fs::write(&path, b"{").unwrap();
        assert!(describe(&path).is_err());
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
